"""A conservative, non-driving mBot demo of SSOL versus an independent beam model.

Works with /scan only. Captured scan templates provide two controlled candidate
scene hypotheses. The robot must remain stationary throughout capture and test.
This is NOT the project's moving-robot 500-particle MCL; for that experiment,
use the team's original Twin Wings map and mcl_node.py after map calibration.
"""
from __future__ import annotations

import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Float32MultiArray, String
from std_srvs.srv import Trigger

from .comparison import TwoReferenceExperiment, reference_from_scans, sample_scan

TEAL = (205, 178, 40)       # BGR
ORANGE = (20, 140, 245)
MAROON = (75, 35, 130)
WHITE = (245, 245, 245)
GRAY = (155, 165, 170)


class SsolDemo(Node):
    def __init__(self):
        super().__init__('ssol_demo')
        p = self.declare_parameter
        self.scan_topic = str(p('scan_topic', '/scan').value)
        self.n_beams = int(p('n_beams', 60).value)
        self.capture_frames = max(3, int(p('capture_frames', 8).value))
        self.tau = float(p('tau_c', 0.95).value)
        self.scale = float(p('likelihood_scale', 1.0).value)
        self.max_hz = float(p('max_processing_hz', 5.0).value)
        if self.max_hz <= 0:
            raise ValueError('max_processing_hz must be positive')
        self.save_folder = Path(str(p('save_folder', '~/ssol_demo_runs').value)).expanduser()
        self.save_folder.mkdir(parents=True, exist_ok=True)
        self.ref_file = self.save_folder / f'references_{self.n_beams}_beams.npz'
        self.experiment = TwoReferenceExperiment(self.n_beams, self.tau, self.scale)
        self.references_from_this_session = [False, False]
        self.capture_target = None
        self.capture_scans = []
        self.running = False
        self.current_image = None
        self.bridge = CvBridge()
        self.last_processed = 0.0
        self.start_time = None
        self.csv_file = None
        self.csv_writer = None
        self.last_result = None
        self.last_z = None
        self.last_scan = None
        self.last_status = 'Waiting for /scan and clean references A and B.'
        self.log_path = None

        if bool(p('load_saved_references', False).value) and self.ref_file.exists():
            with np.load(self.ref_file, allow_pickle=False) as data:
                self.experiment.set_reference(0, data['ref_a'])
                self.experiment.set_reference(1, data['ref_b'])
            self.get_logger().warn('Loaded SAVED reference scans. Only use if classroom geometry has not changed!')

        scan_qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                              reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(LaserScan, self.scan_topic, self.on_scan, scan_qos)
        self.pub_status = self.create_publisher(String, '/ssol_demo/status', 10)
        self.pub_masses = self.create_publisher(Float32MultiArray, '/ssol_demo/masses', 10)
        self.pub_image = self.create_publisher(Image, '/ssol_demo/image', 10)
        for service, callback in (
            ('capture_a', self.capture_a), ('capture_b', self.capture_b),
            ('start', self.start_demo), ('reset', self.reset_demo), ('save', self.save_demo)):
            self.create_service(Trigger, '/ssol_demo/' + service, callback)
        self.get_logger().info(
            f'Listening to {self.scan_topic}; {self.n_beams} beams; ' 
            'SERVICES: /ssol_demo/capture_a, /capture_b, /start, /reset, /save. ' 
            'No /cmd_vel is ever published.')

    @staticmethod
    def service_response(response, ok, message):
        response.success = bool(ok)
        response.message = message
        return response

    def _capture(self, idx, response):
        if self.running:
            return self.service_response(response, False, 'Reset/pause demo before capturing references.')
        if self.last_scan is None:
            return self.service_response(response, False, 'Waiting for /scan. Check mBot bringup.')
        self.capture_target = idx
        self.capture_scans = []
        label = ('A (recess/open feature)' if idx == 0 else 'B (flat wall)')
        self.last_status = f'Capturing CLEAN reference {label}: {self.capture_frames} scans, robot stationary.'
        self.get_logger().info(self.last_status)
        return self.service_response(response, True, self.last_status)

    def capture_a(self, request, response):
        return self._capture(0, response)

    def capture_b(self, request, response):
        return self._capture(1, response)

    def _save_references(self):
        if self.experiment.ready():
            np.savez(self.ref_file, ref_a=self.experiment.references[0],
                     ref_b=self.experiment.references[1])

    def _stop_csv(self):
        if self.csv_file is not None:
            self.csv_file.flush()
            self.csv_file.close()
            self.csv_file = None
            self.csv_writer = None

    def start_demo(self, request, response):
        if self.capture_target is not None:
            return self.service_response(response, False, 'Still capturing reference. Finish first.')
        if not self.experiment.ready():
            return self.service_response(response, False, 'Capture clean reference A and reference B first.')
        if self.last_scan is None:
            return self.service_response(response, False, 'No LiDAR scan received.')
        self._stop_csv()
        self.experiment.reset()
        self.start_time = time.monotonic()
        self.running = True
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.log_path = self.save_folder / f'trial_{timestamp}.csv'
        self.csv_file = self.log_path.open('w', newline='', encoding='utf-8')
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(['elapsed_s', 'scan_index', 'model', 'posterior_A', 'posterior_B',
                                  'log_likelihood_A', 'log_likelihood_B', 'initial_commit',
                                  'first_commit_scan', 'shorter_than_A_beams',
                                  'ssol_occlusion_prob_A', 'processing_ms'])
        self.last_result = None
        self.last_status = 'RUNNING: real-time scan comparison, assumed true scene A.'
        self.get_logger().warn('RUNNING. Keep mBot stationary. Scene A must be restored; place/remove BOX now.')
        return self.service_response(response, True, self.last_status + f' CSV: {self.log_path}')

    def reset_demo(self, request, response):
        self.running = False
        self.capture_target = None
        self.capture_scans = []
        self._stop_csv()
        self.experiment.reset()
        self.last_result = None
        self.last_status = 'PAUSED/RESET. References retained. Configure next trial and call /start.'
        self.get_logger().info(self.last_status)
        return self.service_response(response, True, self.last_status)

    def save_demo(self, request, response):
        self._save_references()
        if self.csv_file is not None:
            self.csv_file.flush()
        msg = f'References (if both present): {self.ref_file}; trial CSV: {self.log_path or "none"}'
        return self.service_response(response, True, msg)

    def on_scan(self, msg):
        self.last_scan = msg
        try:
            z = sample_scan(msg.ranges, msg.angle_min, msg.angle_increment,
                            msg.range_min, msg.range_max, self.n_beams)
        except ValueError as e:
            # Avoid pretending a partial-FOV or malformed scan supports a cyclic mask.
            if time.monotonic() - self.last_processed > 3:
                self.get_logger().warn(f'Cannot process scan: {e}')
                self.last_processed = time.monotonic()
            return
        self.last_z = z
        if self.capture_target is not None:
            self.capture_scans.append(z)
            if len(self.capture_scans) >= self.capture_frames:
                idx = self.capture_target
                try:
                    ref = reference_from_scans(self.capture_scans)
                    self.experiment.set_reference(idx, ref)
                    self.references_from_this_session[idx] = True
                    self._save_references()
                    label = 'A' if idx == 0 else 'B'
                    self.last_status = f'Reference {label} captured: {int(np.isfinite(ref).sum())}/{self.n_beams} returns.'
                    self.get_logger().info(self.last_status)
                    if self.experiment.ready():
                        a_ref, b_ref = self.experiment.references
                        both = np.isfinite(a_ref) & np.isfinite(b_ref)
                        n_changed = int(np.count_nonzero(both & (np.abs(a_ref - b_ref) > 0.15)))
                        self.get_logger().info(f'A/B clean references differ by >15 cm on {n_changed}/{self.n_beams} beams.')
                        if n_changed > self.n_beams // 4:
                            self.get_logger().warn('References differ on many beams: scene may not be aliased enough for this experiment.')
                        if n_changed == 0:
                            self.get_logger().warn('References almost indistinguishable: results may be uninformative.')
                except ValueError as e:
                    self.last_status = f'REFERENCE CAPTURE FAILED: {e}'
                    self.get_logger().error(self.last_status)
                self.capture_scans = []
                self.capture_target = None
            else:
                self.last_status = f'Collecting reference {"A" if self.capture_target == 0 else "B"}: {len(self.capture_scans)}/{self.capture_frames}'
        now = time.monotonic()
        if now - self.last_processed < 1.0 / self.max_hz:
            return
        self.last_processed = now
        if self.running:
            t0 = time.perf_counter()
            try:
                result = self.experiment.step(z)
            except Exception as exc:
                self.get_logger().error(f'Likelihood update error: {exc}')
                self.last_status = 'ERROR during measurement update; see terminal.'
                self.running = False
                self._stop_csv()
                return
            ms = 1e3 * (time.perf_counter() - t0)
            self.last_result = result
            self.last_status = (f'#{result.update_index} | baseline A={result.baseline_mass[0]:.3f} '
                                f'| SSOL A={result.ssol_mass[0]:.3f} '
                                f'| SSOL P(occlusion | A)={result.occlusion_probability_a:.2f} '
                                f'| shorter beams={result.n_shorter_than_a}')
            elapsed = now - self.start_time
            for name, mass, ll, first_commit in (
                ('baseline', result.baseline_mass, result.baseline_loglik, result.first_commit_baseline),
                ('ssol', result.ssol_mass, result.ssol_loglik, result.first_commit_ssol)):
                commit_label = ('none' if first_commit is None else 'A' if first_commit[0] == 0 else 'B')
                self.csv_writer.writerow([f'{elapsed:.3f}', result.update_index, name,
                                          f'{mass[0]:.8f}', f'{mass[1]:.8f}',
                                          f'{ll[0]:.6f}', f'{ll[1]:.6f}',
                                          commit_label, '' if first_commit is None else first_commit[1],
                                          result.n_shorter_than_a, f'{result.occlusion_probability_a:.6f}',
                                          f'{ms:.2f}'])
            self.csv_file.flush()
            self.pub_masses.publish(Float32MultiArray(data=[float(result.baseline_mass[0]),
                                                         float(result.baseline_mass[1]),
                                                         float(result.ssol_mass[0]),
                                                         float(result.ssol_mass[1])]))
        self.pub_status.publish(String(data=self.last_status))
        try:
            frame = self.render(z)
            image = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
            image.header = msg.header
            self.pub_image.publish(image)
        except Exception as exc:
            self.get_logger().error(f'Image rendering error: {exc}')

    def render(self, z):
        # Sensor-frame, overhead visualization. No TF, camera or external display is required.
        img = np.full((680, 1120, 3), (249, 249, 249), dtype=np.uint8)
        cv2.putText(img, 'ONE OCCLUDER, MANY BEAMS - LIVE mBOT', (40, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, MAROON, 2, cv2.LINE_AA)
        cv2.line(img, (40, 66), (1080, 66), ORANGE, 4)
        ready = self.experiment.ready()
        title = 'RUNNING' if self.running else ('READY - press /start' if ready else 'CAPTURE REFERENCES A + B')
        cv2.putText(img, title, (40, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (55, 55, 55), 2)
        cv2.putText(img, f'{self.n_beams} selected beams   |   stationary robot   |   no driving',
                    (540, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.48, GRAY, 1)
        if self.capture_target is not None:
            cv2.putText(img, self.last_status[:85], (45, 130), cv2.FONT_HERSHEY_SIMPLEX, .55, ORANGE, 2)
        elif self.last_result is None:
            cv2.putText(img, 'A = recess/open feature; B = flat wall reference',
                        (45, 130), cv2.FONT_HERSHEY_SIMPLEX, .55, (65, 65, 65), 1)

        def draw_scan(center, ref, label):
            x0, y0 = center
            cv2.putText(img, label, (x0-215, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.67, MAROON, 2)
            cv2.circle(img, center, 205, (222, 222, 222), 1)
            cv2.circle(img, center, 103, (225, 225, 225), 1)
            cv2.line(img, (x0 - 208, y0), (x0 + 208, y0), (230, 230, 230))
            cv2.line(img, (x0, y0-208), (x0, y0+208), (230, 230, 230))
            cv2.circle(img, center, 6, MAROON, -1)
            bearings = 2 * np.pi * np.arange(self.n_beams) / self.n_beams
            m = self.last_result.occluded_beam_probability_a if self.last_result and label.startswith('A') else None
            if ref is not None:
                for i, b in enumerate(bearings):
                    r = ref[i]
                    if not np.isfinite(r):
                        continue
                    rr = min(r, 6.0) * (205 / 6.0)
                    pt = (int(x0 + rr * np.cos(b)), int(y0 - rr * np.sin(b)))
                    cv2.circle(img, pt, 3, (160, 160, 160), -1)
            for i, b in enumerate(bearings):
                r = z[i]
                if not np.isfinite(r):
                    continue
                rr = min(r, 6.0) * (205 / 6.0)
                pt = (int(x0 + rr * np.cos(b)), int(y0 - rr * np.sin(b)))
                color = ORANGE if m is not None and m[i] >= 0.5 else TEAL
                if m is not None and m[i] >= 0.5:
                    cv2.line(img, center, pt, ORANGE, 2, cv2.LINE_AA)
                cv2.circle(img, pt, 4, color, -1)
            cv2.putText(img, 'Gray: clean reference   Teal: live LiDAR', (x0 - 204, y0 + 240),
                        cv2.FONT_HERSHEY_SIMPLEX, .46, (90, 90, 90), 1)

        ref_a = self.experiment.references[0] if self.experiment.references is not None and self.experiment.ref_ready[0] else None
        ref_b = self.experiment.references[1] if self.experiment.references is not None and self.experiment.ref_ready[1] else None
        draw_scan((285, 366), ref_a, 'A: actual scene / recess')
        draw_scan((840, 366), ref_b, 'B: alternative / flat wall')
        r = self.last_result
        if r is not None:
            def commit_label(c):
                if c is None:
                    return 'NONE'
                return f'{"A" if c[0] == 0 else "B"} at scan {c[1]}'
            cv2.putText(img, f'First commitment (threshold {self.tau:.2f}): baseline {commit_label(r.first_commit_baseline)}  |  SSOL {commit_label(r.first_commit_ssol)}',
                        (55, 600), cv2.FONT_HERSHEY_SIMPLEX, .54, MAROON, 1)
            def bar(y, label, p):
                cv2.putText(img, label, (60, y), cv2.FONT_HERSHEY_SIMPLEX, .57, (35, 35, 35), 1)
                cv2.rectangle(img, (290, y-18), (770, y+4), (225,225,225), -1)
                cv2.rectangle(img, (290, y-18), (290 + int(round(480*p)), y+4), MAROON, -1)
                cv2.putText(img, f'P(A)={p:.3f}    P(B)={1-p:.3f}', (790,y),
                            cv2.FONT_HERSHEY_SIMPLEX, .54, (35,35,35), 1)
            bar(630, 'Beam baseline', float(r.baseline_mass[0]))
            bar(658, 'SSOL', float(r.ssol_mass[0]))
            cv2.putText(img, f'SSOL P(occlusion | A) = {r.occlusion_probability_a:.2f}',
                        (560, 130), cv2.FONT_HERSHEY_SIMPLEX, .52, ORANGE, 1)
        else:
            cv2.putText(img, self.last_status[:102], (52, 625),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (75, 75, 75), 1)
        return img

    def destroy_node(self):
        self._stop_csv()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = SsolDemo()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

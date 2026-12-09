"""A conservative, non-driving mBot demo of SSOL versus an independent beam model.

Works with /scan only. Captured scan templates provide two controlled candidate
scene hypotheses. The robot must remain stationary throughout capture and test.
This is NOT the project's moving-robot 500-particle MCL; for that experiment,
use the team's original Twin Wings map and mcl_node.py after map calibration.
"""
from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Float32MultiArray, String
from std_srvs.srv import Trigger

from .comparison import TwoReferenceExperiment, reference_from_scans, sample_scan
from .visualization import render_dashboard

class SsolDemo(Node):
    def __init__(self):
        super().__init__('ssol_demo')
        p = self.declare_parameter
        self.scan_topic = str(p('scan_topic', '/scan').value)
        self.n_beams = int(p('n_beams', 60).value)
        self.capture_frames = max(3, int(p('capture_frames', 8).value))
        self.tau = float(p('tau_c', 0.95).value)
        self.scale = float(p('likelihood_scale', 1.0).value)
        self.live_scale = float(p('live_likelihood_scale', 0.70).value)
        self.live_alpha = float(p('live_smoothing_alpha', 0.75).value)
        self.focus_enabled = bool(p('focus_enabled', True).value)
        self.focus_min = int(p('focus_min_distinct_beams', 3).value)
        self.focus_context = int(p('focus_context_beams', 2).value)
        self.max_hz = float(p('max_processing_hz', 5.0).value)
        if self.max_hz <= 0:
            raise ValueError('max_processing_hz must be positive')
        self.save_folder = Path(str(p('save_folder', '~/ssol_demo_runs').value)).expanduser()
        self.save_folder.mkdir(parents=True, exist_ok=True)
        self.ref_file = self.save_folder / f'references_{self.n_beams}_beams.npz'
        self.experiment = TwoReferenceExperiment(
            self.n_beams, self.tau, self.scale,
            live_likelihood_scale=self.live_scale,
            live_smoothing_alpha=self.live_alpha,
            focus_enabled=self.focus_enabled,
            focus_min_distinct_beams=self.focus_min,
            focus_context_beams=self.focus_context)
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
        self.last_scan_time = None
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
        # Detect a frozen LiDAR and update the visual status even without scans.
        self.create_timer(1.0, self.scan_watchdog)
        self.pub_status = self.create_publisher(String, '/ssol_demo/status', 10)
        # Keep historical /masses semantics for existing subscribers; new live
        # four-value stream powers alternate dashboards and independent checks.
        self.pub_masses = self.create_publisher(Float32MultiArray, '/ssol_demo/masses', 10)
        self.pub_live_masses = self.create_publisher(Float32MultiArray, '/ssol_demo/live_masses', 10)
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
        if idx == 0:
            # Start an entirely new reference PAIR; never combine a new A with
            # a B left over from a previous room/setup.
            self.experiment.clear_references()
            self.references_from_this_session = [False, False]
            self.last_result = None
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
        if self.last_scan is None or (self.last_scan_time is not None and
                                      time.monotonic() - self.last_scan_time > 2.0):
            return self.service_response(response, False, 'No fresh LiDAR scan. Check /scan before starting.')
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
                                  'ssol_occlusion_prob_A', 'processing_ms',
                                  'live_posterior_A', 'live_posterior_B',
                                  'scan_posterior_A', 'scan_posterior_B',
                                  'reference_distinct_beams',
                                  'roi_distinct_beams', 'roi_span_beams',
                                  'roi_A_like', 'roi_B_like', 'roi_other',
                                  'roi_live_posterior_A', 'roi_live_posterior_B',
                                  'roi_log_likelihood_A', 'roi_log_likelihood_B'])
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
        self.last_scan_time = time.monotonic()
        if self.last_status.startswith('STALE /scan'):
            self.last_status = 'LiDAR resumed. Receiving /scan.'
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
                        n_changed = int(np.count_nonzero(self.experiment.distinct_mask()))
                        self.get_logger().info(f'A/B clean references differ by >15 cm on {n_changed}/{self.n_beams} beams.')
                        self.get_logger().info(f'Auto ROI selects {self.experiment.focus_n_distinct} informative beams '
                                               f'from {self.experiment.focus_span_beams} contiguous bearings '
                                               f'(green-ringed on /ssol_demo/image).')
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
            self.last_status = (f'#{result.update_index} | LIVE baseline A={result.baseline_live_mass[0]:.3f} '
                                f'| LIVE SSOL A={result.ssol_live_mass[0]:.3f} '
                                f'| cumulative baseline A={result.baseline_mass[0]:.3f} '
                                f'| cumulative SSOL A={result.ssol_mass[0]:.3f} '
                                f'| SSOL P(occlusion | A)={result.occlusion_probability_a:.2f} '
                                f'| shorter beams={result.n_shorter_than_a}')
            elapsed = now - self.start_time
            for name, mass, live, scan, ll, first_commit in (
                ('baseline', result.baseline_mass, result.baseline_live_mass,
                 result.baseline_scan_mass, result.baseline_loglik, result.first_commit_baseline),
                ('ssol', result.ssol_mass, result.ssol_live_mass,
                 result.ssol_scan_mass, result.ssol_loglik, result.first_commit_ssol)):
                commit_label = ('none' if first_commit is None else 'A' if first_commit[0] == 0 else 'B')
                self.csv_writer.writerow([f'{elapsed:.3f}', result.update_index, name,
                                          f'{mass[0]:.8f}', f'{mass[1]:.8f}',
                                          f'{ll[0]:.6f}', f'{ll[1]:.6f}',
                                          commit_label, '' if first_commit is None else first_commit[1],
                                          result.n_shorter_than_a, f'{result.occlusion_probability_a:.6f}',
                                          f'{ms:.2f}', f'{live[0]:.8f}', f'{live[1]:.8f}',
                                          f'{scan[0]:.8f}', f'{scan[1]:.8f}', result.distinct_beams,
                                          result.focus_n_distinct, result.focus_span_beams,
                                          result.focus_a_like, result.focus_b_like, result.focus_other,
                                          f'{(result.focus_baseline_live_mass if name == "baseline" else result.focus_ssol_live_mass)[0]:.8f}',
                                          f'{(result.focus_baseline_live_mass if name == "baseline" else result.focus_ssol_live_mass)[1]:.8f}',
                                          f'{(result.focus_baseline_loglik if name == "baseline" else result.focus_ssol_loglik)[0]:.6f}',
                                          f'{(result.focus_baseline_loglik if name == "baseline" else result.focus_ssol_loglik)[1]:.6f}'])
            self.csv_file.flush()
            self.pub_masses.publish(Float32MultiArray(data=[float(result.baseline_mass[0]),
                                                         float(result.baseline_mass[1]),
                                                         float(result.ssol_mass[0]),
                                                         float(result.ssol_mass[1])]))
            self.pub_live_masses.publish(Float32MultiArray(data=[float(result.baseline_live_mass[0]),
                                                              float(result.baseline_live_mass[1]),
                                                              float(result.ssol_live_mass[0]),
                                                              float(result.ssol_live_mass[1])]))
        self.pub_status.publish(String(data=self.last_status))
        try:
            frame = self.render(z)
            image = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
            image.header = msg.header
            self.pub_image.publish(image)
        except Exception as exc:
            self.get_logger().error(f'Image rendering error: {exc}')

    def scan_watchdog(self):
        """Show an explicit warning when the underlying /scan display freezes."""
        if self.last_scan_time is None or self.last_z is None:
            return
        stale = time.monotonic() - self.last_scan_time > 2.0
        if not stale:
            return
        self.last_status = 'STALE /scan: no new LiDAR scan for >2 seconds. Check sensor.'
        self.pub_status.publish(String(data=self.last_status))
        try:
            frame = self.render(self.last_z, stale=True)
            image = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
            if self.last_scan is not None:
                image.header = self.last_scan.header
            self.pub_image.publish(image)
        except Exception as exc:
            self.get_logger().error(f'Watchdog image error: {exc}')

    def render(self, z, stale=False):
        ref_a = (self.experiment.references[0] if self.experiment.references is not None
                 and self.experiment.ref_ready[0] else None)
        ref_b = (self.experiment.references[1] if self.experiment.references is not None
                 and self.experiment.ref_ready[1] else None)
        return render_dashboard(
            z, n_beams=self.n_beams, ref_a=ref_a, ref_b=ref_b,
            result=self.last_result, running=self.running, status=self.last_status,
            capture_target=self.capture_target, tau=self.tau,
            live_scale=self.live_scale, live_alpha=self.live_alpha,
            stale=stale,
            focus_mask=self.experiment.focus_mask,
            focus_n_distinct=self.experiment.focus_n_distinct,
            focus_span_beams=self.experiment.focus_span_beams)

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

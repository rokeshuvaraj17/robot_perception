"""SYNTHETIC DIAGNOSTIC replay of a manifest episode (NOT an Isaac Sim recording; never a formal result).

Same manifest trajectory, occluder path, proprioception synthesis (identical code and seeds as the Isaac recorder) and evaluation geometry; the LiDAR is replaced by the analytic 2D ray cast of the layout walls and the
occluder primitives at each firing's own time (spinning-scan model, no render hold), with range noise
sigma = max(0.005 r, 0.005) m and 4% random no-returns (the Isaac recordings show 3.8%, mostly grazing).
Output uses the recording format under data/synthetic/<manifest>/<episode>/ with record["synthetic"] = True.

    scripts/venv_python.sh -m sim.synthetic.replay_episode --episodes all --workers 12
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sim.recording.episode_io import sha256, write_episode
from sim.recording.eval_geometry import episode_geometry
from sim.robot.diff_drive import build_trajectory, draw_episode_errors, load_robot_config, simulate_gyro, simulate_wheel_encoders
from sim.scenes import occluders as occ
from sim.scenes.twin_wings_layout import build_layout, raycast_rects
from sim.sensors.lidar_config import firing_azimuths_deg, firing_period_s, load_lidar_config

ROOT = Path(__file__).resolve().parents[2]


def episode_rngs(ep):
    ss = np.random.SeedSequence(int(ep["seed_entropy"]), spawn_key=tuple(ep["seed_spawn_key"]))
    s_err, s_enc, s_gyro, s_lidar = ss.spawn(4)
    return (np.random.default_rng(s_err), np.random.default_rng(s_enc), np.random.default_rng(s_gyro),
            np.random.default_rng(s_lidar))


def replay(job):
    man_path, ep_id, out_root = job
    man = json.loads(Path(man_path).read_text())
    ep = next(e for e in man["episodes"] if e["episode_id"] == ep_id)
    ts = next(t for t in man["trajectories"] if t["traj_id"] == ep["traj_id"])
    lcfg, rcfg = load_lidar_config(), load_robot_config()
    traj = build_trajectory(ts["start_pose"], [tuple(s) for s in ts["segments_world"]], rcfg, duration=ep["duration_s"])
    o = ep["occluder"]
    path = occ.KinematicPath(np.array(o["waypoints"]), speed=o["speed_mps"], dwell=o["dwell_s"])
    oc = occ.Occluder(o["kind"], path)
    F = int(lcfg["firings_per_rev"])
    az = firing_azimuths_deg(lcfg)
    tof = np.arange(F) * firing_period_s(lcfg)
    rev_s = 1.0 / float(lcfg["scan_rate_hz"])
    duration = float(ep["duration_s"])
    stamps = np.arange(0.0, duration - rev_s + 1e-9, rev_s)
    near, far = float(lcfg["near_range_m"]), float(lcfg["far_range_m"])
    mount = np.asarray(lcfg["mount_xyz_m"][:2], float)
    W = build_layout(ep["delta_m"], ep["cue_mode"]).wall_array()
    rng_err, rng_enc, rng_gyro, rng_lidar = episode_rngs(ep)
    ranges = np.full((len(stamps), F), np.nan)
    azr = np.radians(az)
    for r, t0 in enumerate(stamps):
        times = t0 + tof
        poses = traj.pose_at(times)
        for k in range(F):
            x, y, th = poses[k]
            c, s = math.cos(th), math.sin(th)
            sp = np.array([x + c * mount[0] - s * mount[1], y + s * mount[0] + c * mount[1]])
            a = th + azr[k]
            rw = raycast_rects(W, sp, np.array([a]), far + 1)[0]
            op, prims = oc.pose_and_prims(float(times[k]))
            ro = occ.raycast_prims(prims, op, sp, np.array([a]))[0]
            rr = min(rw, ro)
            if near <= rr <= far:
                ranges[r, k] = rr
    hit = ~np.isnan(ranges)
    ranges[hit] += rng_lidar.normal(0, 1, hit.sum()) * np.maximum(0.005 * ranges[hit], 0.005)
    ranges[hit & (rng_lidar.random(ranges.shape) < 0.04)] = np.nan
    err = draw_episode_errors(rcfg, rng_err)
    t_od, tl, tr = simulate_wheel_encoders(traj, rcfg, err, rng_enc)
    t_gy, wz = simulate_gyro(traj, rcfg, err, rng_gyro)
    keep_od, keep_gy = t_od <= duration + 1e-9, t_gy <= duration + 1e-9
    geo = episode_geometry(ep, traj, az, tof, stamps=stamps, mount_xy=tuple(mount), far=far)
    t_occ = np.arange(0.0, duration + 1e-9, 0.05)
    sens_meta = {
        "episode_id": ep["episode_id"], "manifest": man["manifest"], "map_yaml": ep["map_yaml"], "duration_s": duration,
        "synthetic": True,
        "units": {"time": "s (episode clock)", "range": "m", "angle": "rad unless *_deg", "ticks": "counts"},
        "frames": {"scan": "sensor frame: x forward, z up; azimuth CCW positive; firing k at -k*360/F deg (CW sweep)",
                   "lidar_mount_xyz_m": lcfg["mount_xyz_m"], "lidar_mount_yaw_rad": lcfg.get("mount_yaw_rad", 0.0)},
        "lidar": {k: lcfg[k] for k in ("scan_rate_hz", "firings_per_rev", "near_range_m", "far_range_m")},
        "robot_nominal": {"wheel_radius_m": rcfg["wheel_radius_m"], "track_width_m": rcfg["track_width_m"],
                          "ticks_per_rev": rcfg["odometry"]["ticks_per_rev"], "odom_rate_hz": rcfg["odometry"]["rate_hz"],
                          "gyro_rate_hz": rcfg["gyro"]["rate_hz"]},
    }
    gt_meta = {"episode_id": ep["episode_id"], "true_wing": ep["true_wing"], "delta_m": ep["delta_m"],
               "category": ep["category"], "set": ep["set"], "split": ep["split"], "cluster_id": ep["cluster_id"],
               "start_pose": ts["start_pose"], "sensor_errors": err.__dict__, "synthetic": True}
    record = {"status": "complete", "synthetic": True, "episode_id": ep["episode_id"], "manifest": str(man_path),
              "manifest_sha256": man["sha256"], "revolutions": len(stamps), "revolutions_expected": len(stamps),
              "gaps": 0, "format_errors": 0, "map_sha256": sha256(ROOT / ep["map_yaml"].replace(".yaml", ".pgm"))}
    out = Path(out_root) / man["manifest"] / ep["episode_id"]
    write_episode(out, scans=dict(stamp_s=stamps, range_m=ranges.astype(np.float32), tof_s=tof, az_deg=az,
                                  gap_before=np.zeros(len(stamps), bool)),
                  odom=dict(t=t_od[keep_od], ticks_l=tl[keep_od], ticks_r=tr[keep_od]), gyro=dict(t=t_gy[keep_gy], wz=wz[keep_gy]),
                  sensor_meta=sens_meta,
                  gt=dict(traj_t=traj.t, traj_pose=traj.pose, traj_v=traj.v, traj_w=traj.w, occ_t=t_occ,
                          occ_pose=np.array([path.state(t)[0] for t in t_occ]), rev_stamp_s=stamps,
                          rev_pose_mid=traj.pose_at(stamps + 0.5 * rev_s), occ_mask=geo["occ_mask"],
                          cue_clear=geo["cue_clear"], cue_blocked=geo["cue_blocked"]),
                  gt_meta=gt_meta, record=record)
    return ep_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="manifests/s1_phase0.json")
    ap.add_argument("--episodes", nargs="+", default=["all"])
    ap.add_argument("--out", default=str(ROOT / "data/synthetic"))
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    man = json.loads(Path(a.manifest).read_text())
    ids = [e["episode_id"] for e in man["episodes"]] if a.episodes == ["all"] else a.episodes
    with ProcessPoolExecutor(a.workers) as ex:
        for i in ex.map(replay, [(a.manifest, i, a.out) for i in ids]):
            print("[SYNTH]", i, flush=True)


if __name__ == "__main__":
    main()

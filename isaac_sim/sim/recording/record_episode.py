"""Record one manifest episode in Isaac Sim. Run with Isaac Sim's Python, one episode per process:

    ~/isaacsim/python.sh sim/recording/record_episode.py --manifest manifests/s1_phase0.json \
        --episode s1p0_dev_t00_chair_d000 [--out data/recordings] [--duration 60]

Output (``<out>/<manifest>/<episode_id>/``):
  sensors/scans.npz    LiDAR revolutions: stamp_s (R,) episode time of firing 0, range_m (R, F) with NaN =
                       no return, tof_s (F,), az_deg (F,) sensor-frame azimuth, gap_before (R,)
  sensors/odom.npz     cumulative wheel-encoder ticks: t (M,), ticks_l, ticks_r
  sensors/gyro.npz     yaw rate: t (M,), wz (M,) [rad/s], sample m covers (t[m] - 1/rate, t[m]]
  sensors/meta.json    what localization may know: map, nominal robot/LiDAR parameters, units, frames
  eval_gt/gt.npz       EVALUATION ONLY: GT trajectory (200 Hz), occluder states, per-revolution occ_mask,
                       cue_clear, cue_blocked (hold-model firing times), revolution GT robot poses
  eval_gt/meta.json    EVALUATION ONLY: true wing, Delta, start pose, drawn sensor errors, cue statistics
  record.json          provenance: SHA-256 of every file, versions, git commit, manifest hash, timing, status

Localization code must load episodes only through ``ssol.data.recording.load_sensor_episode``, which never
opens ``eval_gt/``.

Episode clock: episode time te = sim time - WARMUP_S. During warm-up the robot holds its start pose and
the occluder its initial state; revolutions are kept if they lie entirely in [0, duration].
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default=str(ROOT / "manifests/s1_phase0.json"))
ap.add_argument("--episode", required=True)
ap.add_argument("--out", default=str(ROOT / "data/recordings"))
ap.add_argument("--duration", type=float, default=None, help="override (smoke tests only; marked in record.json)")
ap.add_argument("--overwrite", action="store_true")
args, _ = ap.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402

from sim.recording.episode_io import sha256, write_episode  # noqa: E402
from sim.recording.eval_geometry import episode_geometry  # noqa: E402
from sim.recording.isaac_runtime import IsaacScene, isaac_version  # noqa: E402
from sim.robot.diff_drive import (build_trajectory, draw_episode_errors, load_robot_config,  # noqa: E402
                                  simulate_gyro, simulate_wheel_encoders)
from sim.scenes import occluders as occ  # noqa: E402
from sim.sensors.lidar_config import firing_azimuths_deg, firing_period_s, load_lidar_config  # noqa: E402

WARMUP_S = 1.0


def git_commit() -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return rev + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def episode_rngs(ep: dict):
    """Independent streams for sensor-error draws, encoders and gyro, from the episode's seed."""
    ss = np.random.SeedSequence(int(ep["seed_entropy"]), spawn_key=tuple(ep["seed_spawn_key"]))
    s_err, s_enc, s_gyro = ss.spawn(3)
    return np.random.default_rng(s_err), np.random.default_rng(s_enc), np.random.default_rng(s_gyro)


def main():
    man_path = Path(args.manifest)
    man = json.loads(man_path.read_text())
    ep = next((e for e in man["episodes"] if e["episode_id"] == args.episode), None)
    if ep is None:
        raise SystemExit(f"episode {args.episode} not in {man_path}")
    traj_spec = next(t for t in man["trajectories"] if t["traj_id"] == ep["traj_id"])
    duration = float(args.duration or ep["duration_s"])
    out = Path(args.out) / man["manifest"] / ep["episode_id"]
    if (out / "record.json").exists() and not args.overwrite:
        rec = json.loads((out / "record.json").read_text())
        if rec.get("status") == "complete":
            print(f"[RECORD] {ep['episode_id']}: already complete, skipping", flush=True)
            return 0

    lcfg, rcfg = load_lidar_config(), load_robot_config()
    traj = build_trajectory(traj_spec["start_pose"], [tuple(s) for s in traj_spec["segments_world"]], rcfg,
                            duration=ep["duration_s"])
    o = ep["occluder"]
    path = occ.KinematicPath(np.array(o["waypoints"]), speed=o["speed_mps"], dwell=o["dwell_s"])
    occluder = occ.Occluder(o["kind"], path)
    F = int(lcfg["firings_per_rev"])
    az = firing_azimuths_deg(lcfg)
    tof = np.arange(F) * firing_period_s(lcfg)
    rev_s = 1.0 / float(lcfg["scan_rate_hz"])

    # ---- Isaac recording of the LiDAR ------------------------------------------------------
    t_wall0 = time.time()
    scene = IsaacScene(app, ROOT / ep["scene_usd"], lcfg, rcfg, render_hz=int(lcfg.get("render_hz", 60)), lidar_noise=True)
    scene.add_occluder_prims("occ0", o["kind"])
    scene.play()
    revs, n_steps, n_format_errors = [], 0, 0
    max_steps = int((WARMUP_S + duration + 2.0) * scene.render_hz)
    while n_steps < max_steps:
        ts = scene.scene_time() - WARMUP_S  # episode time of the state rendered by the next update
        scene.set_robot_pose(traj.pose_at(np.array([max(ts, 0.0)]))[0])
        op, prims = occluder.pose_and_prims(max(ts, 0.0))
        scene.set_occluder_state("occ0", op, prims)
        try:
            rev = scene.step()
        except Exception as exc:  # noqa: BLE001  (ScanFormatError: incomplete/inconsistent revolution)
            n_format_errors += 1
            print(f"[RECORD] format error: {exc}", flush=True)
            rev = None
        n_steps += 1
        if rev is not None:
            te0 = rev["stamp_ns"] / 1e9 - WARMUP_S
            if te0 >= -1e-9 and te0 + rev_s <= duration + 1e-9:
                rev["te0"] = te0
                revs.append(rev)
            if te0 + 2 * rev_s > duration + 1e-9 and te0 >= 0:
                break
    scene.stop()
    wall_s = time.time() - t_wall0

    stamps = np.array([r["te0"] for r in revs])
    ranges = np.stack([r["range_m"] for r in revs]) if revs else np.zeros((0, F))
    gaps = np.array([bool(r["gap_before"]) for r in revs])
    if len(stamps) > 1:
        gaps[1:] |= np.abs(np.diff(stamps) - rev_s) > 1e-6
    hold_dt = 1.0 / scene.render_hz

    # ---- proprioception (synthesised from the GT motion) -------------------------------
    rng_err, rng_enc, rng_gyro = episode_rngs(ep)
    err = draw_episode_errors(rcfg, rng_err)
    t_od, tl, tr = simulate_wheel_encoders(traj, rcfg, err, rng_enc)
    t_gy, wz = simulate_gyro(traj, rcfg, err, rng_gyro)
    keep_od, keep_gy = t_od <= duration + 1e-9, t_gy <= duration + 1e-9

    # ---- evaluation-only geometry at the hold-model firing times ----------------------------
    geo = episode_geometry(ep, traj, az, tof, stamps=stamps, hold_dt=hold_dt, mount_xy=tuple(lcfg["mount_xyz_m"][:2]),
                           far=float(lcfg["far_range_m"]))
    t_occ = np.arange(0.0, duration + 1e-9, 0.05)
    occ_states = np.array([path.state(t)[0] for t in t_occ])
    rev_pose = traj.pose_at(stamps + 0.5 * rev_s) if len(stamps) else np.zeros((0, 3))

    # ---- write -------------------------------------------------------------------------------
    sens_meta = {
        "episode_id": ep["episode_id"], "manifest": man["manifest"],
        "map_yaml": ep["map_yaml"], "duration_s": duration,
        "units": {"time": "s (episode clock)", "range": "m", "angle": "rad unless *_deg", "ticks": "counts"},
        "frames": {"scan": "sensor frame: x forward, z up; azimuth CCW positive; firing k at -k*360/F deg (CW sweep)",
                   "lidar_mount_xyz_m": lcfg["mount_xyz_m"], "lidar_mount_yaw_rad": lcfg.get("mount_yaw_rad", 0.0)},
        "lidar": {k: lcfg[k] for k in ("scan_rate_hz", "firings_per_rev", "near_range_m", "far_range_m")},
        "robot_nominal": {"wheel_radius_m": rcfg["wheel_radius_m"], "track_width_m": rcfg["track_width_m"],
                          "ticks_per_rev": rcfg["odometry"]["ticks_per_rev"], "odom_rate_hz": rcfg["odometry"]["rate_hz"],
                          "gyro_rate_hz": rcfg["gyro"]["rate_hz"]},
    }
    sel = {b: np.arange(0, F, F // b) for b in (60, 120)}
    cue_stats = {}
    for b, s in sel.items():
        cc, cb = geo["cue_clear"][:, s], geo["cue_blocked"][:, s]
        vis = cc.any(1)
        cue_stats[f"b{b}"] = {"cue_visible_revs": int(vis.sum()),
                              "cue_fully_hidden_revs": int((vis & ((cc & ~cb).sum(1) == 0)).sum()),
                              "cue_partly_blocked_revs": int((cb.any(1)).sum()),
                              "mean_beams_covered": float(geo["occ_mask"][:, s].sum(1).mean()) if len(stamps) else 0.0}
    gt_meta = {"episode_id": ep["episode_id"], "true_wing": ep["true_wing"], "delta_m": ep["delta_m"],
               "category": ep["category"], "set": ep["set"], "split": ep["split"], "cluster_id": ep["cluster_id"],
               "start_pose": traj_spec["start_pose"], "sensor_errors": err.__dict__, "cue_stats": cue_stats,
               "hold_dt_s": hold_dt, "warmup_s": WARMUP_S}

    n_expected = int(round(duration / rev_s))
    status = "complete" if (len(stamps) == n_expected and not gaps.any() and n_format_errors == 0) else "incomplete"
    record = {
        "status": status, "episode_id": ep["episode_id"],
        "manifest": str(man_path.relative_to(ROOT) if man_path.is_absolute() else man_path),
        "manifest_sha256": man["sha256"], "smoke_test_duration_override": args.duration is not None,
        "revolutions": int(len(stamps)), "revolutions_expected": n_expected, "gaps": int(gaps.sum()),
        "format_errors": n_format_errors, "render_steps": n_steps, "wall_s": wall_s,
        "wall_per_sim_s": wall_s / (WARMUP_S + duration),
        "versions": {"isaac_sim": isaac_version(), "git_commit": git_commit(), "python": sys.version.split()[0]},
        "scene_geometry_hash": scene.scene_metadata.get("ssol:geometry_hash"),
        "config_sha256": {"lidar": sha256(ROOT / "configs/lidar/rplidar_a1_like.yaml"),
                          "robot": sha256(ROOT / "configs/robot/diff_drive.yaml")},
        "map_sha256": sha256(ROOT / ep["map_yaml"].replace(".yaml", ".pgm")),
    }
    write_episode(out,
                  scans=dict(stamp_s=stamps, range_m=ranges.astype(np.float32), tof_s=tof, az_deg=az, gap_before=gaps),
                  odom=dict(t=t_od[keep_od], ticks_l=tl[keep_od], ticks_r=tr[keep_od]),
                  gyro=dict(t=t_gy[keep_gy], wz=wz[keep_gy]),
                  sensor_meta=sens_meta,
                  gt=dict(traj_t=traj.t, traj_pose=traj.pose, traj_v=traj.v, traj_w=traj.w, occ_t=t_occ,
                          occ_pose=occ_states, rev_stamp_s=geo["stamp_s"], rev_pose_mid=rev_pose,
                          occ_mask=geo["occ_mask"], cue_clear=geo["cue_clear"], cue_blocked=geo["cue_blocked"]),
                  gt_meta=gt_meta, record=record)
    print(f"[RECORD] {ep['episode_id']}: {status} revs={len(stamps)}/{n_expected} gaps={int(gaps.sum())} "
          f"format_errors={n_format_errors} wall={wall_s:.0f}s ({record['wall_per_sim_s']:.1f}x)", flush=True)
    return 0 if status == "complete" else 2


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    finally:
        app.close()
    sys.exit(code)

"""Isaac Sim validation of the A1-like RTX LiDAR on the kinematic robot in S1.

Phase "geometry" (sensor noise off):
  1. static range accuracy at random free poses vs the exact layout ray cast (incl. no-return agreement);
  2. revolution timing: 200 ms stamps, per-firing time offsets k * 555.6 us (format check);
  3. rotation skew: robot spinning at 1 rad/s; RTX vs the per-firing reference (pose at each firing time)
     vs frozen-pose references; estimates the effective pose lag of the frame-sampled renderer;
  4. moving-occluder skew: a person walking across the beam fan at 1 m/s; RTX vs per-firing vs frozen.
Phase "noise" (sensor noise on): residual mean and std at a static pose vs the configured std.

Run:
  ~/isaacsim/python.sh sim/sensors/validate_sensors.py --phase geometry --out logs/sensors/sensors_geometry.json
  ~/isaacsim/python.sh sim/sensors/validate_sensors.py --phase noise    --out logs/sensors/sensors_noise.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--phase", choices=["geometry", "noise"], default="geometry")
ap.add_argument("--out", default=None)
ap.add_argument("--render-hz", type=int, default=60)
ap.add_argument("--pose-offset-frames", type=float, default=0.0,
                help="EXTRA offset (frames) on top of the configured latency compensation (diagnostics only)")
ap.add_argument("--static-poses", type=int, default=15)
ap.add_argument("--tick-hz", type=float, default=None, help="LiDAR tick rate (default: render rate)")
args, _ = ap.parse_known_args()
args.out = args.out or str(ROOT / f"logs/sensors/sensors_{args.phase}.json")

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402

from sim.recording.isaac_runtime import IsaacScene, isaac_version  # noqa: E402
from sim.robot.diff_drive import load_robot_config  # noqa: E402
from sim.scenes import occluders as occ  # noqa: E402
from sim.scenes.twin_wings_layout import build_layout  # noqa: E402
from sim.sensors.lidar_config import firing_azimuths_deg, firing_period_s, load_lidar_config  # noqa: E402
from sim.sensors.reference_scan import reference_scan  # noqa: E402

RES = {"phase": args.phase, "render_hz": args.render_hz, "pose_offset_frames": args.pose_offset_frames, "checks": {}}
LCFG = load_lidar_config()
RCFG = load_robot_config()
LAYOUT = build_layout(0.30, "jamb_shift")
SCENE = ROOT / "assets/scenes/s1_twin_wings_jamb_shift_d030.usda"
AZ = firing_azimuths_deg(LCFG)
TOF_S = np.arange(LCFG["firings_per_rev"]) * firing_period_s(LCFG)
MOUNT = LCFG["mount_xyz_m"][:2]


def record(name, ok, **info):
    RES["checks"][name] = {"pass": bool(ok), **info}
    print(f"[SENSORS] {name}: {'PASS' if ok else 'FAIL'} {info}", flush=True)


def compare(rtx, ref):
    """Per-beam comparison. Returns dict with no-return agreement and errors on beams finite in both."""
    fr, fe = np.isfinite(rtx), np.isfinite(ref)
    both = fr & fe
    e = np.abs(rtx[both] - ref[both])
    drop = fe & ~fr  # RTX no-return where geometry predicts a hit
    extra = fr & ~fe
    return {"none_mismatch": int((fr != fe).sum()), "n_both": int(both.sum()),
            "rtx_none_ref_hit": int(drop.sum()), "rtx_hit_ref_none": int(extra.sum()),
            "ref_range_at_drops": [float(ref[drop].min()), float(ref[drop].max())] if drop.any() else None,
            "max_err": float(e.max()) if e.size else 0.0, "median_err": float(np.median(e)) if e.size else 0.0,
            "frac_err_gt_5cm": float((e > 0.05).mean()) if e.size else 0.0}


def run_motion(scene, pose_fn, occ_list, n_revs, warmup_revs=1):
    """Step the sim with kinematic robot/occluders; return the list of revolutions after warm-up."""
    dt = 1.0 / scene.render_hz
    revs = []
    t_wall = time.time()
    n_steps = 0
    while len(revs) < n_revs + warmup_revs:
        t = scene.scene_time(args.pose_offset_frames)
        scene.set_robot_pose(pose_fn(np.array([t]))[0])
        for name, o in occ_list:
            p, prims = o.pose_and_prims(t)
            scene.set_occluder_state(name, p, prims)
        rev = scene.step()
        n_steps += 1
        if rev is not None:
            revs.append(rev)
        if n_steps > (n_revs + warmup_revs + 5) * scene.render_hz:
            raise RuntimeError("revolutions not arriving")
    RES.setdefault("wall_s_per_sim_s", []).append((time.time() - t_wall) / (n_steps * dt))
    return revs[warmup_revs:]


def occluder_mask(o, robot_pose, t0):
    """Firings whose ray hits occluder ``o`` (at its pose at the firing time) within range, walls ignored."""
    sp = robot_pose[:2]
    on = np.zeros(len(AZ), bool)
    for k, (a, tof) in enumerate(zip(np.radians(AZ), TOF_S)):
        opose, prims = o.pose_and_prims(t0 + tof)
        r = occ.raycast_prims(prims, opose, sp, np.array([robot_pose[2] + a]))[0]
        on[k] = r <= min(LAYOUT.raycast(sp, np.array([robot_pose[2] + a]))[0], LCFG["far_range_m"])
    return on


def static_fn(pose):
    pose = np.asarray(pose, float)
    return lambda tq: np.repeat(pose[None], len(np.atleast_1d(tq)), axis=0)


def free_poses(n, rng):
    out = []
    while len(out) < n:
        p = np.array([rng.uniform(-10.9, 10.9), rng.uniform(-3.9, 3.9), rng.uniform(-np.pi, np.pi)])
        if LAYOUT.is_free(p[None, :2])[0] and LAYOUT.raycast(p[:2], np.linspace(0, 2 * np.pi, 24, endpoint=False)).min() > 0.3:
            out.append(p)
    return out


try:
    scene = IsaacScene(app, SCENE, LCFG, RCFG, render_hz=args.render_hz, lidar_noise=(args.phase == "noise"),
                        tick_rate_hz=args.tick_hz)
    RES["tick_rate_hz"] = scene.tick_rate_hz
    RES["isaac_version"] = isaac_version()
    RES["scene_hash"] = scene.scene_metadata.get("ssol:geometry_hash")
    rng = np.random.default_rng(20261206)
    scene.play()
    if args.phase == "geometry":
        # 1. static accuracy ------------------------------------------------------------------
        stats = []
        stamps = []
        dump = {"poses": [], "rtx": [], "ref": []}
        for pose in free_poses(args.static_poses, rng):
            revs = run_motion(scene, static_fn(pose), [], n_revs=1, warmup_revs=1)
            stamps += [r["stamp_ns"] for r in revs]
            ref = reference_scan(LAYOUT, [], static_fn(pose), 0.0, AZ, TOF_S, mount_xy=MOUNT)
            stats.append(compare(revs[-1]["range_m"], ref))
            dump["poses"].append(pose); dump["rtx"].append(revs[-1]["range_m"]); dump["ref"].append(ref)
        np.savez(Path(args.out).with_suffix(".static.npz"), **{k: np.array(v) for k, v in dump.items()})
        mx = max(s["max_err"] for s in stats)
        nm = sum(s["none_mismatch"] for s in stats)
        RES["static_detail"] = stats
        extra = sum(s["rtx_hit_ref_none"] for s in stats)
        drops = sum(s["rtx_none_ref_hit"] for s in stats)
        record("static_range_vs_layout", mx < 0.005 and extra == 0 and drops / sum(s["n_both"] + s["rtx_none_ref_hit"] for s in stats) < 0.08,
               spurious_hits=extra, dropouts=drops, poses=len(stats), max_err_m=mx,
               median_err_m=float(np.median([s["median_err"] for s in stats])), none_mismatch=nm,
               beams=int(sum(s["n_both"] for s in stats)))
        # 2. timing ---------------------------------------------------------------------------
        revs = run_motion(scene, static_fn(free_poses(1, rng)[0]), [], n_revs=30)
        d = np.diff([r["stamp_ns"] for r in revs]) / 1e6
        span = float((revs[-1]["tof_ns"].max() - revs[-1]["tof_ns"].min()) / 1e6)
        record("revolution_timing", np.allclose(d, 200.0, atol=0.01) and abs(span - 199.444) < 0.01,
               stamp_spacing_ms=sorted(set(np.round(d, 3).tolist())), revolutions=len(revs), tof_span_ms=span,
               firing_period_us=firing_period_s(LCFG) * 1e6)
        # 3. rotation skew --------------------------------------------------------------------
        w = 1.0
        p0 = np.array([-7.0, 0.0, 0.0])
        spin = lambda tq: np.stack([np.full(len(np.atleast_1d(tq)), p0[0]), np.full(len(np.atleast_1d(tq)), p0[1]),  # noqa: E731
                                    p0[2] + w * np.atleast_1d(tq)], axis=1)
        revs = run_motion(scene, spin, [], n_revs=4)
        dt = 1.0 / args.render_hz
        lags = np.arange(-6.0, 6.01, 0.5) * dt
        lag_err = []
        for lag in lags:
            errs = []
            for r in revs:
                t0 = r["stamp_ns"] / 1e9
                ref = reference_scan(LAYOUT, [], lambda tq, l=lag: spin(np.atleast_1d(tq) + l), t0, AZ, TOF_S, mount_xy=MOUNT)
                c = compare(r["range_m"], ref)
                errs.append(c["frac_err_gt_5cm"])
            lag_err.append(float(np.mean(errs)))
        best = int(np.argmin(lag_err))
        hold = []
        for r in revs:
            t0 = r["stamp_ns"] / 1e9
            hold.append(compare(r["range_m"], reference_scan(LAYOUT, [], spin, t0, AZ, TOF_S, mount_xy=MOUNT, hold_dt=dt)))
        frozen = []
        for r in revs:
            t0 = r["stamp_ns"] / 1e9
            frozen.append(compare(r["range_m"], reference_scan(LAYOUT, [], spin, t0, AZ, TOF_S, mount_xy=MOUNT,
                                                               frozen_time=t0 + 0.1))["frac_err_gt_5cm"])
        RES["rotation_lag_curve"] = {"lag_s": lags.tolist(), "frac_err_gt_5cm": lag_err}
        hold_frac = float(np.mean([h["frac_err_gt_5cm"] for h in hold]))
        record("rotation_skew_per_firing_model", hold_frac < 0.01 and lag_err[best] < 0.1
               and lag_err[best] < 0.25 * np.mean(frozen) and abs(lags[best]) <= 0.5 * dt + 1e-9,
               frac_gt_5cm_hold_model=hold_frac, hold_none_mismatch=int(sum(h["none_mismatch"] for h in hold)),
               best_lag_s=float(lags[best]), best_lag_frames=float(lags[best] / dt),
               frac_gt_5cm_per_firing_best=lag_err[best], frac_gt_5cm_per_firing_lag0=lag_err[int(np.argmin(np.abs(lags)))],
               frac_gt_5cm_frozen_midscan=float(np.mean(frozen)), omega_radps=w)
        # 4. walking person -------------------------------------------------------------------
        scene.add_occluder_prims("walker", "person")
        robot = np.array([-8.0, -0.5, 0.0])
        # Crosses at positive azimuths, which fire late in the CW sweep (~150-190 ms after the revolution stamp),
        # so per-firing and frozen-at-scan-start models differ by ~0.2 m and the test discriminates.
        walker = occ.Occluder("person", occ.KinematicPath([[-6.6, 0.3], [-6.6, 3.5]], speed=1.2,
                                                   t_start=scene.now() + 0.25))
        revs = run_motion(scene, static_fn(robot), [("walker", walker)], n_revs=6)
        lag = RES["checks"]["rotation_skew_per_firing_model"]["best_lag_s"]
        res_pf, res_fz, res_hd = [], [], []
        for r in revs:
            t0 = r["stamp_ns"] / 1e9
            on = occluder_mask(walker, robot, t0)
            if on.sum() == 0:
                continue
            ref_pf = reference_scan(LAYOUT, [walker], static_fn(robot), t0, AZ, TOF_S, mount_xy=MOUNT)
            ref_fz = reference_scan(LAYOUT, [walker], static_fn(robot), t0, AZ, TOF_S, mount_xy=MOUNT, frozen_time=t0)
            ref_hd = reference_scan(LAYOUT, [walker], static_fn(robot), t0, AZ, TOF_S, mount_xy=MOUNT,
                                    hold_dt=1.0 / args.render_hz)
            res_hd.append(float((np.abs(r["range_m"] - ref_hd)[on] < 0.03).mean()))
            res_pf.append(float((np.abs(r["range_m"] - ref_pf)[on] < 0.03).mean()))
            res_fz.append(float((np.abs(r["range_m"] - ref_fz)[on] < 0.03).mean()))
        record("moving_person_skew", len(res_pf) >= 3 and np.mean(res_hd) > 0.9 and np.mean(res_fz) < 0.5,
               frac_person_beams_match_hold_model=float(np.mean(res_hd)) if res_hd else None,
               scans_with_person=len(res_pf), frac_person_beams_match_per_firing=float(np.mean(res_pf)) if res_pf else None,
               frac_person_beams_match_frozen_scan_start=float(np.mean(res_fz)) if res_fz else None)
    else:
        pose = np.array([-8.0, -0.5, 0.4])
        revs = run_motion(scene, static_fn(pose), [], n_revs=25)
        ref = reference_scan(LAYOUT, [], static_fn(pose), 0.0, AZ, TOF_S, mount_xy=MOUNT)
        R = np.array([r["range_m"] for r in revs])
        res = R - ref[None]
        fin = np.isfinite(res)
        e = res[fin]
        per_beam_std = np.nanstd(np.where(fin, res, np.nan), axis=0)
        dist = np.repeat(ref[None], len(revs), 0)[fin]
        target = LCFG["range_noise_target_frac"]
        bins = [(0.15, 2), (2, 4), (4, 8), (8, 12)]
        frac = {}
        for lo, hi in bins:
            m = (dist >= lo) & (dist < hi)
            if m.sum() > 100:
                frac[f"{lo}-{hi}"] = {"n": int(m.sum()), "std_m": float(e[m].std()),
                                       "std_over_range": float(e[m].std() / dist[m].mean()),
                                       "mean_m": float(e[m].mean())}
        RES["noise_by_range"] = frac
        ok = all(0.5 * target <= v["std_over_range"] <= 1.6 * target for v in frac.values()) and \
            abs(e.mean()) < 0.1 * target * float(dist.mean())
        record("range_noise_statistics", ok and len(frac) >= 3, target_std_over_range=target,
               std_over_range_by_bin={k: round(v["std_over_range"], 5) for k, v in frac.items()},
               measured_mean_m=float(e.mean()), samples=int(e.size),
               none_rate=float((~np.isfinite(R)).mean()), none_rate_ref=float((~np.isfinite(ref)).mean()))
    scene.stop()
except Exception:  # noqa: BLE001
    RES["fatal"] = traceback.format_exc()
    print(RES["fatal"], flush=True)

RES["all_pass"] = "fatal" not in RES and all(c["pass"] for c in RES["checks"].values())
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(RES, indent=1, default=str))
print(f"[SENSORS] ALL_PASS={RES['all_pass']} -> {args.out}", flush=True)
app.close()
os._exit(0 if RES["all_pass"] else 1)

"""Post-recording QA (EVALUATION ONLY; reads ground truth). Analysis venv:

    scripts/venv_python.sh -m sim.recording.verify_recording data/recordings/s1_phase0 [--manifest ...] [--out ...]

Per episode:
  * provenance: record status complete, every file hash matches, manifest hash matches;
  * timing: revolution count == duration * scan rate, stamps exactly periodic, no gaps;
  * LiDAR vs the analytic hold-model reference (layout at the episode's Delta + the occluder at its
    rendered state): agreement on beams finite in both (|err| <= 5 cm + 3 % of range, about 4 sigma of the
    range-proportional noise), spurious hits (RTX return where the reference has none), dropouts;
  * proprioception integrity: encoder ticks and gyro samples vs the noise-free prediction from the GT motion and the
    episode's drawn errors; dead-reckoning drift (nominal parameters) is reported for information.
Thresholds (acceptance): agreement >= 98 %, spurious == 0, dropouts < 8 % (grazing incidence), interior occluder beams agree >= 95 % and silhouette-edge occluder beams return the occluder, nothing or the background (edge mixing) >= 98 % with >= 85 % returning the occluder,
encoder and gyro streams consistent with the episode's GT motion and drawn errors (dead-reckoning drift is reported, not judged).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sim.recording.episode_io import sha256
from sim.robot.diff_drive import (EpisodeErrors, build_trajectory, dead_reckon, load_robot_config, odometry_increments,
                                  simulate_gyro, simulate_wheel_encoders, wrap)
from sim.scenes import occluders as occ
from sim.scenes.twin_wings_layout import build_layout
from sim.sensors.reference_scan import reference_scan

ROOT = Path(__file__).resolve().parents[2]


def verify_episode(ep_dir: Path, man: dict, rcfg: dict) -> dict:
    rec = json.loads((ep_dir / "record.json").read_text())
    res = {"episode_id": ep_dir.name, "status": rec.get("status")}
    bad = [k for k, h in rec["files_sha256"].items() if sha256(ep_dir / k) != h]
    res["hash_ok"] = not bad
    res["manifest_ok"] = rec.get("manifest_sha256") == man["sha256"]
    ep = next(e for e in man["episodes"] if e["episode_id"] == ep_dir.name)
    tspec = next(t for t in man["trajectories"] if t["traj_id"] == ep["traj_id"])
    s = np.load(ep_dir / "sensors/scans.npz")
    gtm = json.loads((ep_dir / "eval_gt/meta.json").read_text())
    smeta = json.loads((ep_dir / "sensors/meta.json").read_text())
    dur = float(smeta["duration_s"])
    rev_s = 1.0 / smeta["lidar"]["scan_rate_hz"]
    st = s["stamp_s"]
    res["revolutions"] = int(len(st))
    res["timing_ok"] = bool(len(st) == round(dur / rev_s) and np.allclose(np.diff(st), rev_s, atol=1e-6)
                            and not s["gap_before"].any())
    # LiDAR vs reference.
    traj = build_trajectory(tspec["start_pose"], [tuple(g) for g in tspec["segments_world"]], rcfg, duration=ep["duration_s"])
    o = ep["occluder"]
    oc = occ.Occluder(o["kind"], occ.KinematicPath(np.array(o["waypoints"]), speed=o["speed_mps"], dwell=o["dwell_s"]))
    L = build_layout(ep["delta_m"], ep["cue_mode"])
    lid = smeta["lidar"]
    mount = smeta["frames"]["lidar_mount_xyz_m"][:2]
    n_both = n_agree = n_spur = n_drop = n_ref = 0
    occ_n = {"interior": 0, "interior_ok": 0, "edge": 0, "edge_agree": 0, "edge_none": 0, "edge_bg": 0}
    errs = []
    for t0, z in zip(st, s["range_m"].astype(float)):
        ref = reference_scan(L, [oc], traj.pose_at, float(t0), s["az_deg"], s["tof_s"], near=lid["near_range_m"],
                             far=lid["far_range_m"], mount_xy=mount, hold_dt=gtm["hold_dt_s"])
        ref_static = reference_scan(L, [], traj.pose_at, float(t0), s["az_deg"], s["tof_s"], near=lid["near_range_m"],
                                    far=lid["far_range_m"], mount_xy=mount, hold_dt=gtm["hold_dt_s"])
        on_occ = np.isfinite(ref) & (ref < ref_static - 0.05)  # beams the occluder intercepts
        zz = np.where(np.isfinite(z), z, -1.0)
        agree = np.isfinite(z) & (np.abs(zz - np.where(np.isfinite(ref), ref, 0)) <= 0.05 + 0.03 * np.nan_to_num(ref, posinf=0))
        bg = np.isfinite(z) & (np.abs(zz - np.where(np.isfinite(ref_static), ref_static, 0)) <= 0.05 + 0.03 * np.nan_to_num(ref_static, posinf=0))
        rf = np.nan_to_num(ref, posinf=1e3)
        smooth = (np.abs(rf - np.roll(rf, 1)) < 0.1) & (np.abs(rf - np.roll(rf, -1)) < 0.1)
        # Silhouette edge: a neighbour misses the occluder or lies across a depth jump (e.g. leg behind leg).
        edge = on_occ & ~(np.roll(on_occ, 1) & np.roll(on_occ, -1) & smooth)
        inter = on_occ & ~edge
        occ_n["interior"] += int(inter.sum())
        occ_n["interior_ok"] += int((inter & agree).sum())
        occ_n["edge"] += int(edge.sum())
        occ_n["edge_agree"] += int((edge & agree).sum())
        occ_n["edge_none"] += int((edge & ~np.isfinite(z)).sum())
        occ_n["edge_bg"] += int((edge & bg & ~agree).sum())
        fz, fr = np.isfinite(z), np.isfinite(ref)
        both = fz & fr
        e = np.abs(z[both] - ref[both])
        n_both += int(both.sum())
        n_agree += int((e <= 0.05 + 0.03 * ref[both]).sum())
        n_spur += int((fz & ~fr).sum())
        n_drop += int((fr & ~fz).sum())
        n_ref += int(fr.sum())
        errs.append(e)
    e = np.concatenate(errs) if errs else np.zeros(0)
    res["lidar"] = {"agree_frac": n_agree / max(n_both, 1), "median_err_m": float(np.median(e)) if e.size else None,
                    "p99_err_m": float(np.quantile(e, 0.99)) if e.size else None, "spurious": n_spur,
                    "dropout_frac": n_drop / max(n_ref, 1), "occluder": occ_n,
                    "occ_interior_agree_frac": occ_n["interior_ok"] / occ_n["interior"] if occ_n["interior"] else None,
                    "occ_edge_agree_frac": occ_n["edge_agree"] / occ_n["edge"] if occ_n["edge"] else None,
                    "occ_edge_explained_frac": ((occ_n["edge_agree"] + occ_n["edge_none"] + occ_n["edge_bg"]) / occ_n["edge"]
                                                if occ_n["edge"] else None)}
    # Proprioception.
    od = np.load(ep_dir / "sensors/odom.npz")
    ds, dth = odometry_increments(od["ticks_l"], od["ticks_r"], rcfg)
    dr = dead_reckon(traj.pose_at([0.0])[0], ds, dth)
    gtp = traj.pose_at(od["t"])
    path_len = float(np.sum(np.hypot(*np.diff(gtp[:, :2], axis=0).T)))
    pos_err = float(np.hypot(*(dr[-1, :2] - gtp[-1, :2])))
    gy = np.load(ep_dir / "sensors/gyro.npz")
    yaw_gy = traj.pose_at([0.0])[0][2] + np.cumsum(gy["wz"]) / rcfg["gyro"]["rate_hz"]
    yaw_err = float(np.abs(wrap(yaw_gy[-1] - traj.pose_at([gy["t"][-1]])[0][2])))
    # Integrity: the recorded streams must match THIS episode's GT motion under its drawn errors. Encoders: the
    # final cumulative tick difference to the noise-free prediction within 5 sigma of the slip random walk (+2
    # ticks quantisation). Gyro: residual mean within 5 sigma of bias + walk, residual std within 20 % of white.
    err = EpisodeErrors(**gtm["sensor_errors"])
    o_cfg, g_cfg = rcfg["odometry"], rcfg["gyro"]
    _, el, er = simulate_wheel_encoders(traj, rcfg, err, None, noise=False)
    n = len(od["t"])
    kk = o_cfg["ticks_per_rev"] / (2 * np.pi)
    enc_ok = True
    enc_z = []
    for rec_t, exp_t in ((od["ticks_l"], el[:n]), (od["ticks_r"], er[:n])):
        dphi = np.diff(exp_t) / kk
        sig = kk * np.sqrt(np.sum((o_cfg["slip_noise_frac"] * np.abs(dphi) + o_cfg["slip_noise_floor_rad"] * (np.abs(dphi) > 0)) ** 2))
        dz = abs(int(rec_t[-1]) - int(exp_t[-1]))
        enc_z.append(dz / max(sig, 1e-9))
        enc_ok &= dz <= 5 * sig + 2
    tg, wz_true = simulate_gyro(traj, rcfg, err, None, noise=False)
    r = gy["wz"] - wz_true[: len(gy["wz"])]  # = bias + walk + white noise
    white = g_cfg["noise_density_radps_rthz"] * np.sqrt(g_cfg["rate_hz"])
    walk = g_cfg["bias_walk_radps_rthz"] * np.sqrt(dur)
    gyro_ok = bool(abs(r.mean() - err.gyro_bias) <= 5 * (walk + white / np.sqrt(len(r))) and abs(r.std() / white - 1) < 0.2)
    res["proprio"] = {"path_len_m": path_len, "odom_final_pos_err_m": pos_err, "gyro_final_yaw_err_rad": yaw_err,
                      "encoder_final_tick_z": enc_z, "encoder_ok": bool(enc_ok),
                      "gyro_residual_mean": float(r.mean()), "gyro_bias": err.gyro_bias,
                      "gyro_residual_std_over_white": float(r.std() / white), "gyro_ok": gyro_ok}
    res["cue_stats"] = gtm["cue_stats"]
    res["pass"] = bool(res["status"] == "complete" and res["hash_ok"] and res["manifest_ok"] and res["timing_ok"]
                       and res["lidar"]["agree_frac"] >= 0.98 and n_spur == 0
                       and (not occ_n["interior"] or occ_n["interior_ok"] / occ_n["interior"] >= 0.95)
                       and (not occ_n["edge"] or (res["lidar"]["occ_edge_explained_frac"] >= 0.98
                                                  and res["lidar"]["occ_edge_agree_frac"] >= 0.85)) and res["lidar"]["dropout_frac"] < 0.08
                       and enc_ok and gyro_ok)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="directory containing episode directories")
    ap.add_argument("--manifest", default=str(ROOT / "manifests/s1_phase0.json"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    man = json.loads(Path(a.manifest).read_text())
    rcfg = load_robot_config()
    eps = sorted(p for p in Path(a.root).iterdir() if (p / "record.json").exists())
    results = []
    for p in eps:
        r = verify_episode(p, man, rcfg)
        results.append(r)
        li = r["lidar"]
        print(f"[VERIFY] {r['episode_id']}: {'PASS' if r['pass'] else 'FAIL'} revs={r['revolutions']} "
              f"agree={li['agree_frac']:.4f} med={li['median_err_m']:.4f} spur={li['spurious']} "
              f"drop={li['dropout_frac']:.3f} occ_int={li['occ_interior_agree_frac']}/{li['occluder']['interior']} occ_edge_agree={li['occ_edge_agree_frac']} expl={li['occ_edge_explained_frac']}/{li['occluder']['edge']} odom={r['proprio']['odom_final_pos_err_m']:.3f}/"
              f"{r['proprio']['path_len_m']:.1f}m enc_z={np.round(r['proprio']['encoder_final_tick_z'], 2).tolist()} "
              f"gyro_ok={r['proprio']['gyro_ok']}", flush=True)
    summary = {"n": len(results), "n_pass": sum(r["pass"] for r in results), "manifest_sha256": man["sha256"],
               "episodes": results}
    print(f"[VERIFY] {summary['n_pass']}/{summary['n']} PASS")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

"""Runtime benchmark: complete filter update (motion + ray cast + scan likelihood + resampling) per arm,
on a recorded episode, single process, numba threads fixed. Reports the standard single-cloud update (the proposal's
criterion: <= 100 ms at 500 particles, 60 beams) and the coupled update (two hypotheses).

    NUMBA_NUM_THREADS=1 scripts/venv_python.sh -m experiments.bench_update --episode <dir> [--particles 500] [--beams 60 120]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path

import numpy as np

from experiments.run_mcl import ARM_NAMES, ROOT, make_arm
from ssol.data.recording import load_sensor_episode
from ssol.likelihoods.sector_prior import select_beams
from ssol.mcl.coupled import init_cloud, run_coupled_filter
from ssol.mcl.filter import FilterConfig, run_filter
from ssol.mcl.motion import MotionNoise
from ssol.mcl.occupancy_map import load_map


def stats(x):
    x = np.asarray(x[5:]) * 1e3  # drop JIT warm-up scans
    return {"median_ms": float(np.median(x)), "p95_ms": float(np.quantile(x, 0.95)), "max_ms": float(x.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs/mcl/phase0_dev_defaults.json"))
    ap.add_argument("--init", default=str(ROOT / "manifests/s1_phase0_init.json"))
    ap.add_argument("--particles", type=int, nargs="+", default=[500])
    ap.add_argument("--beams", type=int, nargs="+", default=[60, 120])
    ap.add_argument("--arms", type=int, nargs="+", default=[0, 1, 2, 4, 8, 9, 10])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    ep = load_sensor_episode(a.episode)
    occ = load_map(ROOT / ep.map_yaml)
    start = np.array(json.loads(Path(a.init).read_text())["canonical_start_pose"][ep.episode_id])
    res = {"episode": ep.episode_id, "cpu": platform.processor() or platform.machine(),
           "numba_threads": os.environ.get("NUMBA_NUM_THREADS", "default"), "rows": []}
    for n in a.particles:
        for b in a.beams:
            beams = select_beams(ep.scan_range_m.shape[1], b)
            fc = FilterConfig(n_particles=n, beams=beams, motion=MotionNoise(**cfg["motion"]),
                              max_range=ep.meta["lidar"]["far_range_m"], seed=0)
            for arm in a.arms:
                cloud = init_cloud(start, n, 0.25, np.radians(5.0), np.random.default_rng(0))
                mk = lambda: make_arm(arm, cfg, ep.scan_az_deg[beams], occ, ep.meta)  # noqa: E731
                tr_s, _ = run_filter(ep, occ, mk(), fc, init_particles=cloud)
                tr_c = run_coupled_filter(ep, occ, mk(), mk(), fc, cloud)
                row = {"arm": arm, "name": ARM_NAMES[arm], "particles": n, "beams": b,
                       "standard": stats(tr_s.update_s), "coupled": stats(tr_c.update_s)}
                res["rows"].append(row)
                print(f"N={n} B={b} arm={arm:2d} {ARM_NAMES[arm]:18s} standard {row['standard']['median_ms']:6.1f}/"
                      f"{row['standard']['p95_ms']:6.1f}/{row['standard']['max_ms']:6.1f}  coupled "
                      f"{row['coupled']['median_ms']:6.1f}/{row['coupled']['p95_ms']:6.1f}/{row['coupled']['max_ms']:6.1f} ms", flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

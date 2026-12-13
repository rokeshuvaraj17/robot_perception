"""Run localization arms on recorded episodes (GT-free; analysis venv).

    scripts/venv_python.sh -m experiments.run_mcl --config configs/mcl/phase0_dev_defaults.json \
        --episodes data/recordings/s1_phase0/s1p0_dev_* --out runs/<run_id> [--arms 0 1 2 4 8 9 10] [--beams 60 120]

For every (episode, arm, beam count, seed) the filter output trace is written to
``<out>/<arm name>/b<beams>/s<seed>/<episode_id>.npz`` and the resolved configuration, code version and the
hashes of every input to ``<out>/run.json``. Only ``ssol.data.recording.load_sensor_episode`` touches the
recordings, so no ground truth can reach the filter. Evaluation joins traces with GT afterwards.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ssol.data.recording import load_sensor_episode  # noqa: E402
from ssol.likelihoods.alphabet import Alphabet  # noqa: E402
from ssol.likelihoods.amcl_lf import AmclLikelihoodFieldProb, AmclParams  # noqa: E402
from ssol.likelihoods.arms import (SSOL, ChainParams, IndependentClasses, IndependentMixture, MixtureParams,  # noqa: E402
                                   MLSector, TwoStateChain)
from ssol.likelihoods.emissions import EmissionParams  # noqa: E402
from ssol.likelihoods.sector_prior import SectorPrior, select_beams  # noqa: E402
from ssol.mcl.coupled import init_cloud, run_coupled_filter  # noqa: E402
from ssol.mcl.filter import FilterConfig, run_filter  # noqa: E402
from ssol.mcl.motion import MotionNoise  # noqa: E402
from ssol.mcl.occupancy_map import load_map  # noqa: E402

ARM_NAMES = {0: "ssol", 1: "indep_mixture", 2: "indep_classes", 4: "chain", 8: "amcl_lf", 9: "amcl_lf_beamskip",
             10: "ml_sector"}


def make_arm(arm: int, cfg: dict, bearings_deg, occ_map, meta):
    A = Alphabet(**cfg["alphabet"])
    em = EmissionParams(**cfg["emissions"])
    pr = SectorPrior(**cfg["sector_prior"])
    if arm == 0:
        return SSOL(bearings_deg, A, em, pr)
    if arm == 10:
        return MLSector(bearings_deg, A, em, pr)
    if arm == 2:
        return IndependentClasses(bearings_deg, A, em, pr)
    if arm == 4:
        return TwoStateChain(bearings_deg, A, em, pr, ChainParams(**cfg["chain"]))
    if arm == 1:
        return IndependentMixture(bearings_deg, A, EmissionParams(**cfg.get("arm1_emissions", cfg["emissions"])),
                                  MixtureParams(**cfg["mixture"]))
    if arm in (8, 9):
        key = "amcl_beamskip" if arm == 9 else "amcl"
        fr = meta["frames"]
        opts = cfg.get("amcl_options", {})
        return AmclLikelihoodFieldProb(bearings_deg, occ_map, AmclParams(**cfg[key]), do_beamskip=(arm == 9),
                                       mount_xy=fr["lidar_mount_xyz_m"][:2], mount_yaw=fr["lidar_mount_yaw_rad"],
                                       fallback_quirk=opts.get("fallback_quirk", True),
                                       half_cell_origin_shift=opts.get("half_cell_origin_shift", False))
    raise ValueError(f"arm {arm} not implemented")


def run_one(job):
    ep_dir, arm, n_beams, seed, cfg, out, init_poses = job
    ep = load_sensor_episode(ep_dir)
    occ_map = load_map(ROOT / ep.map_yaml)
    beams = select_beams(ep.scan_range_m.shape[1], n_beams)
    fc = FilterConfig(n_particles=cfg["n_particles"], beams=beams, motion=MotionNoise(**cfg["motion"]),
                      max_range=ep.meta["lidar"]["far_range_m"], seed=seed)
    t0 = time.perf_counter()
    if cfg.get("filter", "coupled") == "coupled":
        ini = cfg["init"]
        cloud = init_cloud(init_poses[ep.episode_id], cfg["n_particles"], ini["sigma_xy"], np.radians(ini["sigma_th_deg"]),
                           np.random.default_rng([seed, 1]))
        ma = make_arm(arm, cfg, ep.scan_az_deg[beams], occ_map, ep.meta)
        mb = make_arm(arm, cfg, ep.scan_az_deg[beams], occ_map, ep.meta)
        tr = run_coupled_filter(ep, occ_map, ma, mb, fc, cloud)
    else:  # standard MCL with uniform initialization (diagnostics only)
        tr, _ = run_filter(ep, occ_map, make_arm(arm, cfg, ep.scan_az_deg[beams], occ_map, ep.meta), fc)
    wall = time.perf_counter() - t0
    path = Path(out) / ARM_NAMES[arm] / f"b{n_beams}" / f"s{seed}" / f"{ep.episode_id}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: getattr(tr, k) for k in tr.__dataclass_fields__})
    return {"episode_id": ep.episode_id, "arm": arm, "beams": n_beams, "seed": seed, "wall_s": wall,
            "update_ms_median": float(np.median(tr.update_s) * 1e3), "update_ms_p95": float(np.quantile(tr.update_s, 0.95) * 1e3),
            "final_mass": tr.mass[-1].tolist(), "trace": str(path.relative_to(out))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--episodes", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", nargs="+", type=int, default=[0, 1, 2, 4, 8, 9, 10])
    ap.add_argument("--beams", nargs="+", type=int, default=[60])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--init", default=str(ROOT / "manifests/s1_phase0_init.json"))
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    eps = sorted(str(Path(e)) for e in a.episodes if (Path(e) / "record.json").exists())
    init = json.loads(Path(a.init).read_text())
    init_poses = {k: np.array(v) for k, v in init["canonical_start_pose"].items()}
    jobs = [(e, arm, b, s, cfg, str(out), init_poses) for e in eps for arm in a.arms for b in a.beams for s in a.seeds]
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    recs = {Path(e).name: json.loads((Path(e) / "record.json").read_text())["files_sha256"] for e in eps}
    sensor_hashes = {k: {f: h for f, h in v.items() if f.startswith("sensors/")} for k, v in recs.items()}
    meta = {"config": cfg, "config_file": a.config, "git_commit": rev, "init_file": a.init, "init_sha256": init["sha256"], "arms": a.arms, "beams": a.beams,
            "seeds": a.seeds, "episodes": [Path(e).name for e in eps], "sensor_sha256": sensor_hashes,
            "threads": {"workers": a.workers, "numba": "default"}, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    results = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(run_one, jobs):
            results.append(r)
            print(f"[RUN] {r['episode_id']} arm={r['arm']} b={r['beams']} s={r['seed']} final={np.round(r['final_mass'], 3)} "
                  f"upd={r['update_ms_median']:.1f}/{r['update_ms_p95']:.1f} ms", flush=True)
    meta["results"] = results
    (out / "run.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

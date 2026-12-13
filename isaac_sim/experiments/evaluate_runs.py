"""Score a run directory (experiments/run_mcl.py output) against evaluation-only ground truth.

    scripts/venv_python.sh -m experiments.evaluate_runs --run <out_dir> --recordings data/recordings/s1_phase0 \
        [--taus 0.50:0.99:0.01] [--report-tau 0.99]

Writes <out_dir>/eval.json: per (arm, beams, seed) and episode set (all / delta0 / hypothesis), WC/CR/abstain counts
and rates, capped time to commit, the risk-coverage curve over the tau grid and its area, and pre-commit calibration
pairs (binned). Reads eval_gt only here; no output is fed back into localization.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ssol.eval.commit import area_under_rc, calibration_pairs, commit, rates, true_mode_from_gt


def parse_taus(s: str) -> np.ndarray:
    a, b, step = (float(v) for v in s.split(":"))
    return np.round(np.arange(a, b + step / 2, step), 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--recordings", default="data/recordings/s1_phase0")
    ap.add_argument("--taus", default="0.50:0.99:0.01")
    ap.add_argument("--report-tau", type=float, default=0.99)
    ap.add_argument("--cap", type=float, default=60.0)
    a = ap.parse_args()
    run = Path(a.run)
    meta = json.loads((run / "run.json").read_text())
    taus = parse_taus(a.taus)
    gt = {}
    for e in meta["episodes"]:
        d = Path(a.recordings) / e / "eval_gt"
        gm = json.loads((d / "meta.json").read_text())
        gt[e] = {"true_mode": true_mode_from_gt(np.load(d / "gt.npz")["rev_pose_mid"]), "delta": gm["delta_m"],
                 "category": gm["category"], "cluster": gm["cluster_id"], "split": gm["split"]}
    groups = defaultdict(list)
    for r in meta["results"]:
        groups[(r["arm"], r["beams"], r["seed"])].append(r)
    out = {"run": str(run), "taus": taus.tolist(), "report_tau": a.report_tau, "cap_s": a.cap, "results": []}
    bins = np.linspace(0.5, 1.0, 11)
    for (arm, beams, seed), rs in sorted(groups.items()):
        per_ep = {}
        for r in rs:
            tr = np.load(run / r["trace"])
            g = gt[r["episode_id"]]
            per_ep[r["episode_id"]] = (tr["t"], tr["mass"], g["true_mode"])
        for set_name, sel in (("all", lambda g: True), ("delta0", lambda g: g["delta"] == 0),
                              ("hypothesis", lambda g: g["delta"] > 0)):
            eps = [e for e in per_ep if sel(gt[e])]
            if not eps:
                continue
            by_tau = [[commit(*per_ep[e], tau, a.cap) for e in eps] for tau in taus]
            cr = np.array([rates(o)["cr"] for o in by_tau])
            wc = np.array([rates(o)["wc"] for o in by_tau])
            rep = [commit(*per_ep[e], a.report_tau, a.cap) for e in eps]
            lead, ok = (np.concatenate(v) for v in zip(*(calibration_pairs(*per_ep[e], a.report_tau, a.cap) for e in eps)))
            idx = np.clip(np.digitize(lead, bins) - 1, 0, len(bins) - 2)
            calib = [{"bin": [float(bins[i]), float(bins[i + 1])], "n": int((idx == i).sum()),
                      "acc": float(ok[idx == i].mean()) if (idx == i).any() else None} for i in range(len(bins) - 1)]
            out["results"].append({
                "arm": arm, "beams": beams, "seed": seed, "set": set_name, "episodes": eps,
                "at_report_tau": rates(rep), "per_episode": {e: o.__dict__ for e, o in zip(eps, rep)},
                "rc_cr": cr.tolist(), "rc_wc": wc.tolist(), "aurc": area_under_rc(cr, wc), "calibration": calib})
            rr = rates(rep)
            print(f"arm={arm:2d} b={beams} s={seed} {set_name:10s} n={rr['n']:2d} WC={rr['n_wc']} CR={rr['n_cr']} "
                  f"AB={rr['n_abstain']} capped_t={rr['capped_t_mean']:.1f}s AURC={out['results'][-1]['aurc']:.3f}")
    (run / "eval.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()

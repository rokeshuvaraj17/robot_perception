"""Preliminary Phase 0 figures and tables from a run directory (development episodes only; uncalibrated defaults).

    scripts/venv_python.sh -m experiments.make_prelim_figures --run results/prelim/<name> --recordings <dir> --label "..."

Outputs <run>/figs/: risk_coverage_b{60,120}.png, mass_traces.png, summary.md. Threshold grid: tau = 1 - 10^-k,
k in [0.30, 12] (log spacing), because masses saturate within a few scans when the cue is visible.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ssol.eval.commit import area_under_rc, commit, rates, true_mode_from_gt  # noqa: E402

NAMES = {0: "SSOL (0)", 1: "Indep. mixture (1)", 2: "Indep. classes (2)", 4: "Two-state chain (4)",
         8: "AMCL LF (8)", 9: "AMCL beam skip (9)", 10: "ML sector (10)"}
COLORS = {0: "#257de0", 1: "#f47230", 2: "#00b894", 4: "#f2a600", 8: "#ee7fac", 9: "#008a17", 10: "#6a4ce2"}
STYLES = {0: "-", 1: "--", 2: "-.", 4: ":", 8: "--", 9: "-.", 10: ":"}
TAUS = 1.0 - 10.0 ** -np.linspace(0.30103, 12, 120)
REPORT_TAUS = (0.99, 1 - 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--recordings", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--examples", nargs="*", default=[])
    a = ap.parse_args()
    run = Path(a.run)
    figs = run / "figs"
    figs.mkdir(exist_ok=True)
    meta = json.loads((run / "run.json").read_text())
    gt, gtm = {}, {}
    for e in meta["episodes"]:
        d = Path(a.recordings) / e / "eval_gt"
        g = np.load(d / "gt.npz")
        gm = json.loads((d / "meta.json").read_text())
        gt[e] = {"tm": true_mode_from_gt(g["rev_pose_mid"]), "hidden": None}
        cc, cb = g["cue_clear"][:, ::6], g["cue_blocked"][:, ::6]  # 60-beam subset
        gt[e]["vis"] = cc.any(1) & ((cc & ~cb).sum(1) > 0)
        gt[e]["hidden"] = cc.any(1) & ((cc & ~cb).sum(1) == 0)
        gt[e]["covered60"] = g["occ_mask"][:, ::6].sum(1)
        gtm[e] = gm
    traces = defaultdict(dict)
    for r in meta["results"]:
        tr = np.load(run / r["trace"])
        traces[(r["arm"], r["beams"])][r["episode_id"]] = (tr["t"], tr["mass"])
    hyp = [e for e in meta["episodes"] if gtm[e]["delta_m"] > 0]
    d0 = [e for e in meta["episodes"] if gtm[e]["delta_m"] == 0]
    lines = [f"# {a.label}", "", f"Episodes: {len(meta['episodes'])} ({len(hyp)} with Δ > 0, {len(d0)} with Δ = 0). "
             f"Config `{meta['config_file']}` (pre-calibration defaults), git {meta['git_commit'][:8]}.", ""]
    for b in sorted({k[1] for k in traces}):
        fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
        lines += [f"## {b} beams", "", "| Arm | " + " | ".join(
            f"τ={t:g}: WC / CR / abstain (Δ>0, n={len(hyp)}) | capped t [s] | Δ=0 abstain (n={len(d0)})" for t in REPORT_TAUS) + " |",
                  "|---|" + "---|---|---|" * len(REPORT_TAUS)]
        for arm in [k[0] for k in sorted(traces) if k[1] == b]:
            T = traces[(arm, b)]
            cr, wc = [], []
            for tau in TAUS:
                rr = rates([commit(*T[e], gt[e]["tm"], tau) for e in hyp])
                cr.append(rr["cr"]); wc.append(rr["wc"])
            cr, wc = np.array(cr), np.array(wc)
            ax.plot(cr, wc, STYLES[arm], color=COLORS[arm], lw=2, label=NAMES[arm])
            row = f"| {NAMES[arm]} |"
            for tau in REPORT_TAUS:
                rr = rates([commit(*T[e], gt[e]["tm"], tau) for e in hyp])
                r0 = rates([commit(*T[e], gt[e]["tm"], tau) for e in d0])
                row += f" {rr['n_wc']} / {rr['n_cr']} / {rr['n_abstain']} | {rr['capped_t_mean']:.1f} | {r0['n_abstain']}/{r0['n']} |"
            lines.append(row)
        ax.set_xlabel("Correct recovery (coverage)")
        ax.set_ylabel("Wrong-mode commitment")
        ax.set_xlim(0, 1.02); ax.set_ylim(-0.01, max(0.3, ax.get_ylim()[1]))
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(f"Risk–coverage, {b} beams, Δ>0 episodes (n={len(hyp)})\n{a.label}", fontsize=9)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
        fig.tight_layout(); fig.savefig(figs / f"risk_coverage_b{b}.png"); plt.close(fig)
        lines.append("")
    # H2 preview: per-episode cue-hidden scans and beams covered
    lines += ["## Episode covariates (evaluation-only geometry, 60 beams)", "",
              "| Episode | Δ [m] | occluder | true wing | cue-visible scans | cue-fully-hidden scans | mean beams covered |", "|---|---|---|---|---|---|---|"]
    for e in meta["episodes"]:
        lines.append(f"| {e} | {gtm[e]['delta_m']} | {gtm[e]['category']} | {gtm[e]['true_wing']} | {int(gt[e]['vis'].sum())} | "
                     f"{int(gt[e]['hidden'].sum())} | {gt[e]['covered60'].mean():.2f} |")
    (figs / "summary.md").write_text("\n".join(lines) + "\n")
    # mass traces for example episodes
    ex = a.examples or sorted(hyp, key=lambda e: -gt[e]["hidden"].sum())[:3]
    fig, axs = plt.subplots(len(ex), 1, figsize=(7.5, 2.3 * len(ex)), dpi=150, sharex=True, squeeze=False)
    for ax, e in zip(axs[:, 0], ex):
        tm = gt[e]["tm"]
        for arm in [k[0] for k in sorted(traces) if k[1] == 60]:
            t, m = traces[(arm, 60)][e]
            p_true = m[np.arange(len(tm)), tm]
            ax.plot(t, np.log10(np.clip(1 - p_true, 1e-12, 1)), STYLES[arm], color=COLORS[arm], lw=1.6, label=NAMES[arm])
        t = traces[(0, 60)][e][0]
        h = gt[e]["hidden"]
        for i in np.flatnonzero(h):
            ax.axvspan(t[i] - 0.1, t[i] + 0.1, color="#9c9c9c", alpha=0.25, lw=0)
        ax.set_ylabel("log10 P(wrong wing)", fontsize=8)
        ax.set_ylim(-12.5, 0.2)
        ax.set_title(f"{e} ({gtm[e]['category']}, Δ={gtm[e]['delta_m']} m; grey = cue fully hidden)", fontsize=8)
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0, 0].legend(fontsize=6, frameon=False, ncol=4, loc="lower left")
    axs[-1, 0].set_xlabel("time [s]")
    fig.suptitle(a.label, fontsize=9); fig.tight_layout(); fig.savefig(figs / "mass_traces.png"); plt.close(fig)
    print((figs / "summary.md").read_text()[:3000])


if __name__ == "__main__":
    main()

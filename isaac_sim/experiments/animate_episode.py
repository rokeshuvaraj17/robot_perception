"""Top-down animation of one episode for presentation (evaluation view: uses GT for drawing only).

Left: S1 map, true robot pose, occluder footprint, LiDAR returns (60 selected beams, drawn at the true pose),
the cue region; right: P(true wing) per arm over time on a log scale.

    scripts/venv_python.sh -m experiments.animate_episode --run <run> --recordings <dir> --episode <id> --out x.gif
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from experiments.make_prelim_figures import COLORS, NAMES, STYLES  # noqa: E402
from sim.recording.manifest import cue_rect_wing_a  # noqa: E402
from sim.scenes import occluders as occ  # noqa: E402
from sim.scenes.twin_wings_layout import build_layout  # noqa: E402
from ssol.eval.commit import true_mode_from_gt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--recordings", required=True)
    ap.add_argument("--episode", required=True)
    ap.add_argument("--manifest", default="manifests/s1_phase0.json")
    ap.add_argument("--arms", nargs="+", type=int, default=[0, 1, 2, 4, 9])
    ap.add_argument("--beams", type=int, default=60)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    man = json.loads(Path(a.manifest).read_text())
    ep = next(e for e in man["episodes"] if e["episode_id"] == a.episode)
    d = Path(a.recordings) / a.episode
    sc = np.load(d / "sensors/scans.npz")
    g = np.load(d / "eval_gt/gt.npz")
    tm = true_mode_from_gt(g["rev_pose_mid"])
    hidden = g["cue_clear"][:, ::360 // a.beams].any(1) & ((g["cue_clear"] & ~g["cue_blocked"])[:, ::360 // a.beams].sum(1) == 0)
    W = build_layout(ep["delta_m"], ep["cue_mode"]).wall_array()
    o = ep["occluder"]
    oc = occ.Occluder(o["kind"], occ.KinematicPath(np.array(o["waypoints"]), speed=o["speed_mps"], dwell=o["dwell_s"]))
    traces = {}
    for arm in a.arms:
        name = {0: "ssol", 1: "indep_mixture", 2: "indep_classes", 4: "chain", 8: "amcl_lf", 9: "amcl_lf_beamskip", 10: "ml_sector"}[arm]
        tr = np.load(Path(a.run) / name / f"b{a.beams}" / "s0" / f"{a.episode}.npz")
        traces[arm] = (tr["t"], np.log10(np.clip(tr["mass"][np.arange(len(tm)), 1 - tm], 1e-12, 1)))
    sel = np.arange(0, 360, 360 // a.beams)
    fig = plt.figure(figsize=(11, 4.6), dpi=100)
    axm = fig.add_axes([0.02, 0.08, 0.50, 0.84])
    axp = fig.add_axes([0.60, 0.14, 0.38, 0.72])
    for x0, y0, x1, y1 in W:
        axm.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#3a3a3a", lw=0))
    cr = cue_rect_wing_a()
    if ep["true_wing"] == "B":
        cr = (-cr[2], -cr[3], -cr[0], -cr[1])
    axm.add_patch(Rectangle((cr[0], cr[1]), cr[2] - cr[0], cr[3] - cr[1], fill=False, ec="#ec4647", lw=1.2, ls="--"))
    axm.set_aspect("equal"); axm.set_xlim(W[:, [0, 2]].min() - .3, W[:, [0, 2]].max() + .3)
    axm.set_ylim(W[:, [1, 3]].min() - .3, W[:, [1, 3]].max() + .3); axm.axis("off")
    pts, = axm.plot([], [], ".", ms=3, color="#257de0")
    robot, = axm.plot([], [], "o", ms=7, color="#008a17")
    head, = axm.plot([], [], "-", lw=2, color="#008a17")
    occl, = axm.plot([], [], "-", lw=1.5, color="#f47230")
    txt = axm.text(0.01, 0.99, "", transform=axm.transAxes, va="top", fontsize=8)
    lines = {}
    for arm in a.arms:
        lines[arm], = axp.plot([], [], STYLES[arm], color=COLORS[arm], lw=1.8, label=NAMES[arm])
    t_all = traces[a.arms[0]][0]
    for i in np.flatnonzero(hidden):
        axp.axvspan(t_all[i] - 0.1, t_all[i] + 0.1, color="#9c9c9c", alpha=0.25, lw=0)
    axp.set_xlim(0, 60); axp.set_ylim(-12.5, 0.3)
    axp.set_xlabel("time [s]"); axp.set_ylabel("log10 P(wrong wing)")
    axp.set_title("Wing belief per likelihood (grey: cue fully hidden)", fontsize=9)
    axp.legend(fontsize=7, frameon=False, loc="lower left"); axp.grid(alpha=.25, lw=.6)
    for s in ("top", "right"):
        axp.spines[s].set_visible(False)
    fig.suptitle(f"{a.label}  {a.episode}: {ep['category']}, Δ = {ep['delta_m']} m, true wing {ep['true_wing']}", fontsize=10)

    def frame(k):
        r = k * a.step
        x, y, th = g["rev_pose_mid"][r]
        rng = sc["range_m"][r, sel]
        ang = th + np.radians(sc["az_deg"][sel])
        ok = ~np.isnan(rng)
        pts.set_data(x + rng[ok] * np.cos(ang[ok]), y + rng[ok] * np.sin(ang[ok]))
        robot.set_data([x], [y]); head.set_data([x, x + .4 * np.cos(th)], [y, y + .4 * np.sin(th)])
        op, prims = oc.pose_and_prims(float(g["rev_stamp_s"][r] + 0.1))
        fp = occ.footprint_points(prims, op)
        occl.set_data(np.r_[fp[:, 0], fp[:1, 0]], np.r_[fp[:, 1], fp[:1, 1]])
        txt.set_text(f"t = {t_all[r]:.1f} s" + ("   CUE HIDDEN" if hidden[r] else ""))
        for arm in a.arms:
            t, lp = traces[arm]
            lines[arm].set_data(t[:r + 1], lp[:r + 1])
        return [pts, robot, head, occl, txt, *lines.values()]

    anim = FuncAnimation(fig, frame, frames=len(tm) // a.step, blit=False)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    anim.save(a.out, writer=PillowWriter(fps=a.fps))
    print(a.out)


if __name__ == "__main__":
    main()

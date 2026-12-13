"""Scene review figures (analysis venv): map vs geometry overlay, cue detail per Delta, occluder footprints.

Run: scripts/venv_python.sh -m sim.scenes.plot_scene --mode jamb_shift --out figures/scene
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sim.scenes import occluders as occ  # noqa: E402
from sim.scenes.export_map import FREE, OCC, load_map, map_stem  # noqa: E402
from sim.scenes.twin_wings_layout import DELTA_LEVELS, build_layout  # noqa: E402


def _imshow_map(ax, grid, origin, res):
    img = np.full(grid.shape + (3,), 0.80)
    img[grid == FREE] = 1.0
    img[grid == OCC] = 0.15
    ny, nx = grid.shape
    ax.imshow(img, origin="lower", extent=(origin[0], origin[0] + nx * res, origin[1], origin[1] + ny * res),
              interpolation="nearest")


def overlay(mode: str, maps: Path, out: Path):
    fig, axes = plt.subplots(len(DELTA_LEVELS), 1, figsize=(12, 4.4 * len(DELTA_LEVELS)))
    for ax, d in zip(axes, DELTA_LEVELS):
        L = build_layout(d, mode)
        grid, origin, res = load_map(maps / f"{map_stem(d, mode)}.yaml")
        _imshow_map(ax, grid, origin, res)
        for w in L.walls:
            ax.add_patch(mp.Rectangle((w.x0, w.y0), w.x1 - w.x0, w.y1 - w.y0, fill=False, ec="tab:cyan", lw=0.6))
        for c in L.cue_regions():
            ax.add_patch(mp.Rectangle((c[0], c[1]), c[2] - c[0], c[3] - c[1], fc="tab:red", ec="tab:red", lw=1.5))
        da, db = L.door_a, L.door_b
        ax.annotate("D (wing A)", ((da[0] + da[2]) / 2, da[3]), (da[0] - 0.4, da[3] + 1.4), fontsize=8,
                    arrowprops=dict(arrowstyle="->", lw=0.7))
        ax.annotate("D' (wing B)", ((db[0] + db[2]) / 2, db[1]), (db[0] - 0.6, db[1] - 1.6), fontsize=8,
                    arrowprops=dict(arrowstyle="->", lw=0.7))
        ax.plot(0, 0, "k+", ms=10)
        ax.set_title(f"S1 Twin Wings, {mode}, Δ = {d:.2f} m: map (grey) vs USD wall rectangles (cyan); "
                     f"red = asymmetry; + = C2 centre", fontsize=9)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    fig.tight_layout()
    p = out / f"m2_map_overlay_{mode}.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def cue_detail(mode: str, out: Path):
    fig, axes = plt.subplots(1, len(DELTA_LEVELS), figsize=(13, 3.6))
    for ax, d in zip(axes, DELTA_LEVELS):
        L = build_layout(d, mode)
        # Wing A doorway, and wing B doorway rotated back into wing-A coordinates for direct comparison.
        for w in L.walls:
            if w.name.startswith("A_room_south"):
                ax.add_patch(mp.Rectangle((w.x0, w.y0), w.x1 - w.x0, w.y1 - w.y0, fc="0.3", alpha=0.6))
            if w.name.startswith("B_room_south"):
                r = w.rot180()
                ax.add_patch(mp.Rectangle((r.x0, r.y0 - 0.35), r.x1 - r.x0, r.y1 - r.y0, fc="tab:red", alpha=0.6))
        ax.text(-10.3, 1.72, "wing A: D", fontsize=8)
        ax.text(-10.3, 1.37 - 0.35, "wing B: D' (rotated 180°)", fontsize=8, color="tab:red")
        ax.set_xlim(-10.4, -7.9)
        ax.set_ylim(0.9, 2.0)
        ax.set_aspect("equal")
        ax.set_title(f"Δ = {d:.2f} m: D width {L.door_a[2] - L.door_a[0]:.2f} m, "
                     f"D' width {L.door_b[2] - L.door_b[0]:.2f} m", fontsize=9)
        ax.set_xlabel("x (m, wing-A frame)")
    fig.suptitle(f"Doorway asymmetry, cue mode = {mode}", fontsize=10)
    fig.tight_layout()
    p = out / f"m2_cue_detail_{mode}.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def footprints(out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    beams60 = np.radians(np.arange(0, 360, 6.0))
    beams120 = np.radians(np.arange(0, 360, 3.0))
    for ax, kind in zip(axes, occ.KINDS):
        phases = np.linspace(0, 2 * np.pi, 9) if kind == "person" else [0.0]
        for ph in phases:
            pts = occ.footprint_points(occ.prims_for(kind, ph, 1.0), (0, 0, 0))
            ax.plot(pts[:, 0], pts[:, 1], ".", ms=1.2, color="tab:orange" if ph else "k")
        ax.add_patch(mp.Circle((0, 0), occ.R_MAX, fill=False, ls="--", ec="tab:blue"))
        # Beams hitting the occluder from 2 m (front), 60 and 120 beams, best-aligned phase.
        prims = occ.prims_for(kind)
        for beams, lab in ((beams60, "60"), (beams120, "120")):
            r = occ.raycast_prims(prims, (0, 0, 0), (-2.0, 0.0), beams)
            ax.text(-0.3, 0.33 if lab == "60" else 0.29, f"{lab} beams @2 m: {np.isfinite(r).sum()} hit", fontsize=8)
        span = occ.angular_span_deg(prims, (1.0, 0.0, 0.0), (0.0, 0.0))
        ax.set_title(f"{kind} at scan height {occ.SCAN_HEIGHT:.2f} m\nspan at 1 m (front) {span:.1f}°; "
                     f"R = {occ.circumscribed_radius(prims):.3f} m", fontsize=9)
        ax.set_xlim(-0.35, 0.35)
        ax.set_ylim(-0.35, 0.37)
        ax.set_aspect("equal")
        ax.set_xlabel("body x (m)")
    axes[0].text(-0.33, -0.33, "orange: gait phases while walking", fontsize=7, color="tab:orange")
    fig.suptitle("Primary occluder footprints (dashed: 0.25 m bound, 30° cap from 1 m)", fontsize=10)
    fig.tight_layout()
    p = out / "m2_occluder_footprints.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="jamb_shift")
    ap.add_argument("--maps", default="maps")
    ap.add_argument("--out", default="figures/scene")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for m in ("jamb_shift",) if a.mode == "all" else (a.mode,):
        print(overlay(m, Path(a.maps), out))
        print(cue_detail(m, out))
    print(footprints(out))


if __name__ == "__main__":
    main()

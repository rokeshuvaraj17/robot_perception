"""Export the static occupancy map of S1 Twin Wings (no occluders) in Nav2 map_server format.

The map is rasterised directly from the layout's wall rectangles. Because every wall coordinate
is a multiple of the 0.05 m resolution and the grid origin is grid-aligned, a cell is occupied
exactly when its centre lies inside a wall. Cells inside the building envelope that are not wall
are free; cells outside are unknown.

Outputs per Delta level (maps/):
  s1_twin_wings_<mode>_d<DDD>.pgm   trinary image (0 occupied, 254 free, 205 unknown), row 0 = top (max y)
  s1_twin_wings_<mode>_d<DDD>.yaml  map_server metadata (resolution, origin, thresholds)
  s1_twin_wings_<mode>_d<DDD>.json  layout geometry + hashes (provenance)

Run (analysis venv or Isaac python; numpy only):
  scripts/venv_python.sh -m sim.scenes.export_map --out maps
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from sim.scenes.twin_wings_layout import CUE_MODES, DELTA_LEVELS, GRID_RES, TwinWingsLayout, build_layout, interior_mask

MARGIN = 0.5  # m of unknown border around the building
OCC, FREE, UNKNOWN = 100, 0, -1


def rasterize(layout: TwinWingsLayout, res: float = GRID_RES, margin: float = MARGIN):
    """Return (grid int8 [rows=y, cols=x], origin_xy). grid[0, 0] is the cell at the minimum x and y."""
    if abs(res - GRID_RES) > 1e-12:
        raise ValueError("exact rasterisation requires res == GRID_RES")
    bx0, by0, bx1, by1 = layout.bounds
    ox = np.floor((bx0 - margin) / res + 1e-9) * res
    oy = np.floor((by0 - margin) / res + 1e-9) * res
    nx = int(round((np.ceil((bx1 + margin) / res - 1e-9) * res - ox) / res))
    ny = int(round((np.ceil((by1 + margin) / res - 1e-9) * res - oy) / res))
    xc = ox + (np.arange(nx) + 0.5) * res
    yc = oy + (np.arange(ny) + 0.5) * res
    X, Y = np.meshgrid(xc, yc)  # (ny, nx)
    pts = np.stack([X.ravel(), Y.ravel()], axis=1)
    occ = np.zeros(pts.shape[0], dtype=bool)
    for x0, y0, x1, y1 in layout.wall_array():
        occ |= (pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1)
    inside = interior_mask(pts)
    grid = np.full(pts.shape[0], UNKNOWN, dtype=np.int8)
    grid[inside] = FREE
    grid[occ] = OCC
    return grid.reshape(ny, nx), (round(float(ox), 6), round(float(oy), 6))


def grid_raycast(grid: np.ndarray, origin_xy, res: float, pose_xy, angles: np.ndarray,
                 max_range: float = 12.0) -> np.ndarray:
    """Exact ray cast on the occupancy grid by cell traversal (Amanatides-Woo DDA).

    Returns the distance at which the ray enters the first occupied cell (0 if it starts in one;
    inf if none within max_range or the ray leaves the grid). On a grid-aligned exact rasterisation
    this equals the analytic distance to the walls.
    """
    ny, nx = grid.shape
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    px, py = float(pose_xy[0]), float(pose_xy[1])
    out = np.full(len(angles), np.inf)
    for i, a in enumerate(angles):
        dx, dy = np.cos(a), np.sin(a)
        cx = int(np.floor((px - ox) / res))
        cy = int(np.floor((py - oy) / res))
        sx = 1 if dx > 0 else -1
        sy = 1 if dy > 0 else -1
        tdx = res / abs(dx) if dx != 0 else np.inf
        tdy = res / abs(dy) if dy != 0 else np.inf
        nxb = ox + (cx + (sx > 0)) * res
        nyb = oy + (cy + (sy > 0)) * res
        tmx = (nxb - px) / dx if dx != 0 else np.inf
        tmy = (nyb - py) / dy if dy != 0 else np.inf
        t = 0.0
        while t <= max_range:
            if not (0 <= cx < nx and 0 <= cy < ny):
                break
            if grid[cy, cx] == OCC:
                out[i] = t
                break
            if tmx < tmy:
                t, cx, tmx = tmx, cx + sx, tmx + tdx
            else:
                t, cy, tmy = tmy, cy + sy, tmy + tdy
    out[out > max_range] = np.inf
    return out


def write_map(layout: TwinWingsLayout, out_dir: Path, stem: str) -> dict:
    grid, origin = rasterize(layout)
    img = np.full(grid.shape, 205, dtype=np.uint8)
    img[grid == FREE] = 254
    img[grid == OCC] = 0
    img = np.flipud(img)  # PGM row 0 is the top of the map (max y), as map_server expects
    out_dir.mkdir(parents=True, exist_ok=True)
    pgm = out_dir / f"{stem}.pgm"
    with open(pgm, "wb") as fh:
        fh.write(f"P5\n# {stem} res={GRID_RES}\n{img.shape[1]} {img.shape[0]}\n255\n".encode())
        fh.write(img.tobytes())
    yaml_txt = (
        f"image: {pgm.name}\nmode: trinary\nresolution: {GRID_RES}\n"
        f"origin: [{origin[0]}, {origin[1]}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n"  # 205 -> (255-205)/255 = 0.196, not < 0.196 -> unknown

    )
    (out_dir / f"{stem}.yaml").write_text(yaml_txt)
    meta = layout.to_dict()
    meta.update({
        "map_stem": stem,
        "map_origin_xy": list(origin),
        "map_shape_rows_cols": list(grid.shape),
        "geometry_hash": layout.geometry_hash(),
        "pgm_sha256": hashlib.sha256(pgm.read_bytes()).hexdigest(),
        "cells": {"occupied": int((grid == OCC).sum()), "free": int((grid == FREE).sum()),
                  "unknown": int((grid == UNKNOWN).sum())},
    })
    (out_dir / f"{stem}.json").write_text(json.dumps(meta, indent=1))
    return meta


def map_stem(delta: float, cue_mode: str) -> str:
    return f"s1_twin_wings_{cue_mode}_d{int(round(delta * 100)):03d}"


def load_map(yaml_path: Path):
    """Load a map written by write_map. Returns (grid int8 [y, x] with grid[0,0] at min x,y, origin, res)."""
    meta = {}
    for line in Path(yaml_path).read_text().splitlines():
        k, _, v = line.partition(":")
        meta[k.strip()] = v.strip()
    res = float(meta["resolution"])
    origin = [float(t) for t in meta["origin"].strip("[]").split(",")][:2]
    raw = (Path(yaml_path).parent / meta["image"]).read_bytes()
    # Parse P5 header (magic, optional comment, width height, maxval).
    toks, pos = [], 0
    while len(toks) < 4:
        end = raw.index(b"\n", pos)
        line = raw[pos:end]
        pos = end + 1
        if line.startswith(b"#"):
            continue
        toks += line.split()
    w, h = int(toks[1]), int(toks[2])
    img = np.frombuffer(raw[pos:pos + w * h], dtype=np.uint8).reshape(h, w)
    img = np.flipud(img)
    grid = np.full(img.shape, UNKNOWN, dtype=np.int8)
    grid[img == 254] = FREE
    grid[img == 0] = OCC
    return grid, origin, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="maps")
    ap.add_argument("--modes", nargs="+", default=list(CUE_MODES))
    args = ap.parse_args()
    for mode in args.modes:
        for d in DELTA_LEVELS:
            meta = write_map(build_layout(d, mode), Path(args.out), map_stem(d, mode))
            print(meta["map_stem"], meta["map_shape_rows_cols"], meta["cells"], meta["geometry_hash"])


if __name__ == "__main__":
    main()

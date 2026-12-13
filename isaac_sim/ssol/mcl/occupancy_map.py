"""Static occupancy map for localization (shared by every arm): Nav2 trinary map loading, exact grid ray
casting (Amanatides-Woo DDA, numba) and uniform free-space sampling (initialization).

Map semantics follow Nav2 map_server (trinary, negate 0): occupancy p = (255 - v) / 255; occupied if
p > occupied_thresh, free if p < free_thresh, otherwise unknown. Rays stop at the first OCCUPIED cell
(the building is closed, so they never reach the unknown exterior) and return inf beyond ``max_range``
or when leaving the grid. On the grid-aligned exact rasterisation of S1 this equals the analytic wall
distance (cross-checked against the scene ray caster in sim/scenes/twin_wings_layout.py).
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numba
import numpy as np

OCC, FREE, UNKNOWN = 1, 0, -1


@dataclasses.dataclass(frozen=True)
class OccupancyMap:
    grid: np.ndarray  # int8 [iy, ix], row 0 at min y
    origin: tuple[float, float]
    res: float
    source: str = ""

    @property
    def occ(self) -> np.ndarray:
        return self.grid == OCC

    def cell_of(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xy = np.asarray(xy, float)
        ix = np.floor((xy[..., 0] - self.origin[0]) / self.res).astype(np.int64)
        iy = np.floor((xy[..., 1] - self.origin[1]) / self.res).astype(np.int64)
        return ix, iy

    def is_free(self, xy: np.ndarray) -> np.ndarray:
        ix, iy = self.cell_of(xy)
        ny, nx = self.grid.shape
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        out = np.zeros(ok.shape, bool)
        out[ok] = self.grid[iy[ok], ix[ok]] == FREE
        return out

    def raycast(self, xy: np.ndarray, angles: np.ndarray, max_range: float = 12.0) -> np.ndarray:
        """Ranges for rays from points xy (N, 2) at angles (N, B) (world frame, rad) -> (N, B)."""
        xy = np.ascontiguousarray(np.atleast_2d(xy), dtype=np.float64)
        angles = np.ascontiguousarray(np.atleast_2d(angles), dtype=np.float64)
        return _raycast(self.occ, self.origin[0], self.origin[1], self.res, xy, angles, float(max_range))

    def sample_free(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """n poses uniform over free space (uniform cell, uniform position in the cell, uniform heading)."""
        iy, ix = np.nonzero(self.grid == FREE)
        k = rng.integers(0, len(ix), n)
        x = self.origin[0] + (ix[k] + rng.random(n)) * self.res
        y = self.origin[1] + (iy[k] + rng.random(n)) * self.res
        return np.stack([x, y, rng.uniform(-math.pi, math.pi, n)], axis=1)


@numba.njit(cache=True, parallel=True, fastmath=False)
def _raycast(occ, ox, oy, res, xy, angles, max_range):
    ny, nx = occ.shape
    N, B = angles.shape
    out = np.full((N, B), np.inf)
    for n in numba.prange(N):
        px, py = xy[n, 0], xy[n, 1]
        for b in range(B):
            a = angles[n, b]
            dx, dy = math.cos(a), math.sin(a)
            cx = int(math.floor((px - ox) / res))
            cy = int(math.floor((py - oy) / res))
            sx = 1 if dx > 0 else -1
            sy = 1 if dy > 0 else -1
            tdx = res / abs(dx) if dx != 0 else np.inf
            tdy = res / abs(dy) if dy != 0 else np.inf
            nxb = ox + (cx + (1 if sx > 0 else 0)) * res
            nyb = oy + (cy + (1 if sy > 0 else 0)) * res
            tmx = (nxb - px) / dx if dx != 0 else np.inf
            tmy = (nyb - py) / dy if dy != 0 else np.inf
            t = 0.0
            while t <= max_range:
                if cx < 0 or cx >= nx or cy < 0 or cy >= ny:
                    break
                if occ[cy, cx]:
                    out[n, b] = t
                    break
                if tmx < tmy:
                    t = tmx
                    cx += sx
                    tmx += tdx
                else:
                    t = tmy
                    cy += sy
                    tmy += tdy
            if out[n, b] > max_range:
                out[n, b] = np.inf
    return out


def load_map(yaml_path: str | Path) -> OccupancyMap:
    yaml_path = Path(yaml_path)
    meta = {}
    for line in yaml_path.read_text().splitlines():
        k, _, v = line.partition(":")
        meta[k.strip()] = v.strip()
    if meta.get("mode", "trinary") != "trinary" or int(meta.get("negate", 0)) != 0:
        raise ValueError("only trinary, non-negated maps are supported")
    res = float(meta["resolution"])
    origin = tuple(float(t) for t in meta["origin"].strip("[]").split(",")[:2])
    raw = (yaml_path.parent / meta["image"]).read_bytes()
    toks, pos = [], 0
    while len(toks) < 4:
        end = raw.index(b"\n", pos)
        line = raw[pos:end]
        pos = end + 1
        if not line.startswith(b"#"):
            toks += line.split()
    if toks[0] != b"P5" or int(toks[3]) != 255:
        raise ValueError("expected an 8-bit binary PGM")
    w, h = int(toks[1]), int(toks[2])
    img = np.flipud(np.frombuffer(raw[pos:pos + w * h], dtype=np.uint8).reshape(h, w)).astype(float)
    p = (255.0 - img) / 255.0
    grid = np.full(img.shape, UNKNOWN, dtype=np.int8)
    grid[p > float(meta["occupied_thresh"])] = OCC
    grid[p < float(meta["free_thresh"])] = FREE
    return OccupancyMap(grid=grid, origin=origin, res=res, source=str(yaml_path))

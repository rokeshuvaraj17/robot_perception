"""S1 Twin Wings: parametric 2D layout (single source of truth for USD, map and evaluation geometry).

Pure numpy, no Isaac dependency, so the same geometry is used by
  * the Isaac Sim USD builder (``sim/scenes/build_twin_wings_usd.py``),
  * the occupancy-map exporter (``sim/scenes/export_map.py``),
  * evaluation-only ray casting (beams covered, cue hidden) and mode regions.

Geometry (metres, z-up, origin at the building centre)
------------------------------------------------------
* Wing A occupies x in [-11, -3], y in [-4, 4]; a 6 m x 2 m corridor joins it to wing B.
* Wing B is the image of wing A under the 180-degree rotation R(x, y) = (-x, -y) about the origin.
  "Mirror-image wings" are realised as point (C2) symmetry, not as a reflection: a planar range
  scanner can tell a map from its reflection (the scan comes back reversed in bearing order), so
  a reflected wing would not be aliased. Under R, a pose (x, y, theta) in wing A and
  (-x, -y, theta + pi) in wing B see identical scans everywhere except near the cue doorway D.
* Each wing is internally asymmetric (side room, partition stub, pillar), so the C2 pair is the
  only large-scale alias.
* Cue (doorway asymmetry Delta): wing A's side-room doorway D is 0.90 m wide. In wing B the
  corresponding doorway is narrowed by Delta at one jamb (``cue_mode="jamb_shift"``), so Delta = 0
  gives identical wings. (The "offset" mode was dropped. A corner-cue redesign was tried and
  reverted: cue-independent occluders almost never hid the cue there.)

All coordinates are multiples of 0.05 m, so the occupancy grid at 0.05 m is an exact rasterisation.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Iterable

import numpy as np

GRID_RES = 0.05  # metres; every wall coordinate is a multiple of this
WALL_T = 0.15  # wall thickness (m)
WALL_H = 2.5  # wall height (m)
DOOR_W = 0.90  # nominal doorway width (m)
DELTA_LEVELS = (0.0, 0.15, 0.30)  # proposal Sec. V-A
CUE_MODES = ("jamb_shift",)

# Wing A extent and corridor.
WING_X0, WING_X1 = -11.0, -3.0
WING_Y0, WING_Y1 = -4.0, 4.0
CORR_HALF_W = 1.0  # corridor half-width (inner free space y in [-1, 1])

# Side room in wing A's north-west corner and its doorway D (in the room's south wall y = ROOM_Y).
ROOM_X1 = -7.5  # room east wall (inner face side)
ROOM_Y = 1.5  # room south wall centre-line... see _wing_a_walls for exact faces
DOOR_X0 = -9.60  # west jamb face of doorway D in wing A (opening is x in [DOOR_X0, DOOR_X0 + DOOR_W])


@dataclasses.dataclass(frozen=True)
class Rect:
    """Axis-aligned wall rectangle [x0, x1] x [y0, y1] with a label."""

    x0: float
    y0: float
    x1: float
    y1: float
    name: str

    def __post_init__(self):
        if not (self.x1 > self.x0 and self.y1 > self.y0):
            raise ValueError(f"degenerate rect {self}")

    def rot180(self, name: str | None = None) -> "Rect":
        return Rect(-self.x1, -self.y1, -self.x0, -self.y0, name or self.name)

    @property
    def center(self) -> tuple[float, float]:
        return (0.5 * (self.x0 + self.x1), 0.5 * (self.y0 + self.y1))

    @property
    def size(self) -> tuple[float, float]:
        return (self.x1 - self.x0, self.y1 - self.y0)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)


def _r(v: float) -> float:
    """Round to the grid to kill float noise (all inputs are grid multiples)."""
    return round(round(v / GRID_RES) * GRID_RES, 6)


def _rect(x0, y0, x1, y1, name) -> Rect:
    return Rect(_r(x0), _r(y0), _r(x1), _r(y1), name)


def _wing_a_walls(door_x0: float, door_x1: float, prefix: str) -> list[Rect]:
    """Walls of wing A (plus the north corridor wall), with D = [door_x0, door_x1] in the room wall.

    Wall rectangles lie outside or on the boundary of the free space; inner faces are at the
    nominal coordinates (e.g. the west wall's inner face is x = -11).
    """
    t = WALL_T
    w = []
    # Outer shell of the wing (inner faces at the nominal extents).
    w.append(_rect(WING_X0 - t, WING_Y0 - t, WING_X0, WING_Y1 + t, f"{prefix}outer_west"))
    w.append(_rect(WING_X0, WING_Y1, WING_X1 + t, WING_Y1 + t, f"{prefix}outer_north"))
    w.append(_rect(WING_X0, WING_Y0 - t, WING_X1 + t, WING_Y0, f"{prefix}outer_south"))
    # East wall of the wing, split by the corridor opening y in [-1, 1].
    w.append(_rect(WING_X1, CORR_HALF_W, WING_X1 + t, WING_Y1, f"{prefix}outer_east_n"))
    w.append(_rect(WING_X1, WING_Y0, WING_X1 + t, -CORR_HALF_W, f"{prefix}outer_east_s"))
    # Side room (NW corner): south wall at y in [1.5, 1.65] with doorway D, east wall at x in [-7.65, -7.5].
    ry0, ry1 = ROOM_Y, ROOM_Y + t
    rx0, rx1 = ROOM_X1 - t, ROOM_X1
    w.append(_rect(WING_X0, ry0, door_x0, ry1, f"{prefix}room_south_w"))
    w.append(_rect(door_x1, ry0, rx1, ry1, f"{prefix}room_south_e"))
    w.append(_rect(rx0, ry1, rx1, WING_Y1, f"{prefix}room_east"))
    # Partition stub from the south wall (creates an alcove), off the wing's mid-line.
    w.append(_rect(-6.0, WING_Y0, -6.0 + t, -1.8, f"{prefix}partition_stub"))
    # Free-standing pillar.
    w.append(_rect(-9.2, -1.7, -8.8, -1.3, f"{prefix}pillar"))
    # A short wall segment near the corridor mouth on the north side (breaks wing-internal symmetry).
    w.append(_rect(-4.6, 2.4, -3.0, 2.55, f"{prefix}nook_wall"))
    return w


def _corridor_walls() -> list[Rect]:
    """Corridor walls x in [-3, 3]; the pair is mapped onto itself by the 180-degree rotation."""
    t = WALL_T
    n = _rect(WING_X1 + t, CORR_HALF_W, -WING_X1 - t, CORR_HALF_W + t, "corridor_north")
    return [n, n.rot180("corridor_south")]


def doorway_b_interval(delta: float, cue_mode: str = "jamb_shift") -> tuple[float, float]:
    """Doorway D' of wing B expressed in WING A coordinates (pre-rotation), as [x0, x1].

    jamb_shift: the east jamb (wing-A frame) moves into the opening by Delta: [x0, x1 - Delta].
    """
    if cue_mode not in CUE_MODES:
        raise ValueError(f"cue_mode must be one of {CUE_MODES}")
    if delta < 0 or delta >= DOOR_W - 0.3:
        raise ValueError("delta out of range")
    x0, x1 = DOOR_X0, DOOR_X0 + DOOR_W
    return (_r(x0), _r(x1 - delta))


@dataclasses.dataclass(frozen=True)
class TwinWingsLayout:
    delta: float
    cue_mode: str
    walls: tuple[Rect, ...]
    door_a: tuple[float, float, float, float]  # doorway D opening (x0, y0, x1, y1), wing A
    door_b: tuple[float, float, float, float]  # doorway D' opening, wing B (world coordinates)
    bounds: tuple[float, float, float, float]  # outer bounding box incl. walls

    # ---- derived geometry --------------------------------------------------------------------
    def wall_array(self) -> np.ndarray:
        """(n, 4) array of (x0, y0, x1, y1)."""
        return np.array([w.as_tuple() for w in self.walls], dtype=float)

    def cue_regions(self) -> list[tuple[float, float, float, float]]:
        """World-frame rectangles in wing B whose occupancy differs from the C2 image of wing A.

        These are the symmetric difference of the doorway intervals (same y band). Empty at Delta = 0.
        jamb_shift: one Delta-wide strip (wall in B, open in A's image).
        """
        ra = Rect(*self.door_a, "a").rot180()
        a0, a1 = ra.x0, ra.x1
        b0, b1 = self.door_b[0], self.door_b[2]
        y0, y1 = self.door_b[1], self.door_b[3]
        out = []
        for lo, hi in ((min(a0, b0), max(a0, b0)), (min(a1, b1), max(a1, b1))):
            if hi - lo > 1e-9:
                out.append((lo, y0, hi, y1))
        return out

    def is_free(self, pts: np.ndarray) -> np.ndarray:
        """True for points (N, 2) inside the building interior and not inside any wall."""
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        inside = interior_mask(pts)
        W = self.wall_array()
        x, y = pts[:, 0:1], pts[:, 1:2]
        in_wall = ((x >= W[:, 0]) & (x <= W[:, 2]) & (y >= W[:, 1]) & (y <= W[:, 3])).any(axis=1)
        return inside & ~in_wall

    def raycast(self, origin: Iterable[float], angles: np.ndarray, max_range: float = 12.0) -> np.ndarray:
        """Exact 2D ray cast against the wall rectangles (slab method). inf where nothing within max_range."""
        return raycast_rects(self.wall_array(), np.asarray(origin, float), np.asarray(angles, float), max_range)

    def to_dict(self) -> dict:
        return {
            "scene": "S1_twin_wings",
            "delta_m": self.delta,
            "cue_mode": self.cue_mode,
            "grid_res_m": GRID_RES,
            "wall_thickness_m": WALL_T,
            "wall_height_m": WALL_H,
            "door_width_m": DOOR_W,
            "door_a": list(self.door_a),
            "door_b": list(self.door_b),
            "bounds": list(self.bounds),
            "walls": [dataclasses.asdict(w) for w in self.walls],
        }

    def geometry_hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


def interior_mask(pts: np.ndarray) -> np.ndarray:
    """Points inside the building envelope (two wings + corridor), ignoring interior walls."""
    x, y = pts[:, 0], pts[:, 1]
    wing_a = (x > WING_X0) & (x < WING_X1) & (y > WING_Y0) & (y < WING_Y1)
    wing_b = (x > -WING_X1) & (x < -WING_X0) & (y > -WING_Y1) & (y < -WING_Y0)
    corr = (x >= WING_X1) & (x <= -WING_X1) & (np.abs(y) < CORR_HALF_W)
    return wing_a | wing_b | corr


def build_layout(delta: float = 0.30, cue_mode: str = "jamb_shift") -> TwinWingsLayout:
    """Build S1 Twin Wings with doorway asymmetry ``delta`` (m)."""
    delta = _r(delta)
    door_a = (_r(DOOR_X0), _r(DOOR_X0 + DOOR_W))
    door_b_wingframe = doorway_b_interval(delta, cue_mode)
    walls_a = _wing_a_walls(*door_a, prefix="A_")
    walls_b = [w.rot180("B_" + w.name[2:]) for w in _wing_a_walls(*door_b_wingframe, prefix="A_")]
    walls = tuple(walls_a + walls_b + _corridor_walls())
    ry0, ry1 = ROOM_Y, ROOM_Y + WALL_T
    door_a_rect = (door_a[0], _r(ry0), door_a[1], _r(ry1))
    db = Rect(door_b_wingframe[0], _r(ry0), door_b_wingframe[1], _r(ry1), "d").rot180()
    W = np.array([w.as_tuple() for w in walls])
    bounds = (float(W[:, 0].min()), float(W[:, 1].min()), float(W[:, 2].max()), float(W[:, 3].max()))
    return TwinWingsLayout(delta, cue_mode, walls, door_a_rect, db.as_tuple(), bounds)


def raycast_rects(W: np.ndarray, origin: np.ndarray, angles: np.ndarray, max_range: float) -> np.ndarray:
    """Vectorised slab ray cast of rays from ``origin`` at ``angles`` against rectangles ``W`` (n, 4).

    Returns the first-hit distance per ray (inf if none within max_range). A ray starting inside a
    rectangle returns 0.
    """
    d = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # (m, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d  # inf where component is 0
        t1x = (W[None, :, 0] - origin[0]) * inv[:, 0:1]
        t2x = (W[None, :, 2] - origin[0]) * inv[:, 0:1]
        t1y = (W[None, :, 1] - origin[1]) * inv[:, 1:2]
        t2y = (W[None, :, 3] - origin[1]) * inv[:, 1:2]
    # Rays parallel to an axis: slab is (-inf, inf) if origin within it, else empty.
    par_x = d[:, 0:1] == 0
    in_x = (origin[0] >= W[None, :, 0]) & (origin[0] <= W[None, :, 2])
    t1x = np.where(par_x, np.where(in_x, -np.inf, np.inf), t1x)
    t2x = np.where(par_x, np.where(in_x, np.inf, np.inf), t2x)
    par_y = d[:, 1:2] == 0
    in_y = (origin[1] >= W[None, :, 1]) & (origin[1] <= W[None, :, 3])
    t1y = np.where(par_y, np.where(in_y, -np.inf, np.inf), t1y)
    t2y = np.where(par_y, np.where(in_y, np.inf, np.inf), t2y)
    tmin = np.maximum(np.minimum(t1x, t2x), np.minimum(t1y, t2y))
    tmax = np.minimum(np.maximum(t1x, t2x), np.maximum(t1y, t2y))
    hit = (tmax >= np.maximum(tmin, 0.0)) & np.isfinite(tmin)
    t = np.where(hit, np.maximum(tmin, 0.0), np.inf)
    r = t.min(axis=1)
    r[r > max_range] = np.inf
    return r


def rot180_pose(pose: np.ndarray) -> np.ndarray:
    """C2 image of poses (..., 3): (x, y, th) -> (-x, -y, th + pi), angle wrapped to (-pi, pi]."""
    p = np.array(pose, dtype=float, copy=True)
    p[..., 0] *= -1.0
    p[..., 1] *= -1.0
    p[..., 2] = (p[..., 2] + 2.0 * np.pi) % (2.0 * np.pi) - np.pi
    return p

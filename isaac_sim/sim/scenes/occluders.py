"""Primary occluders (person, chair, box) as kinematic geometric primitives.

Pure numpy. Each occluder is defined in its body frame (x forward, y left, z up, origin on the floor
at the footprint centre) by 3D primitives (vertical cylinders and boxes, each with a z-range). The
same definition is used to
  * author the USD prims (``sim/scenes/build_twin_wings_usd.py``), and
  * compute the exact scan-height footprint for evaluation-only ray casting (beams covered,
    cue hidden). This geometry is never given to the localization arms.

Scan-height footprints (z = SCAN_HEIGHT, default 0.20 m):
  person: two leg cylinders (r = 0.055 m, centres 0.24 m apart laterally), so two separate arcs.
          While walking, the legs scissor fore-aft by up to +/-0.15 m at scan height (gait phase
          driven by distance walked). Torso 0.45 m wide x 0.25 m deep at 0.90-1.50 m (above scan height).
  chair:  four legs (r = 0.02 m) at (+/-0.16, +/-0.16) m, so several small returns. Seat 0.40 m at 0.43-0.46 m.
  box:    0.45 m x 0.20 m x 0.60 m, so one contiguous run.

Every footprint (including the person's full gait range) lies inside a circle of radius
R_MAX = 0.25 m about the occluder origin, so at a centre distance >= 1 m it spans at most
2 asin(0.25) = 28.96 deg <= the 30 deg sector cap (proposal Sec. IV-A), for any orientation.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Sequence

import numpy as np

SCAN_HEIGHT = 0.20  # m, LiDAR scan plane above the floor (fixed by the robot model)
R_MAX = 0.25  # m, circumscribed radius bound for all scan-height footprints
SECTOR_CAP_DEG = 30.0

# Person parameters
LEG_R = 0.055
LEG_HALF_SEP = 0.12
LEG_H = 0.90
GAIT_AMP = 0.15  # fore-aft leg offset amplitude at scan height (m)
STEP_LEN = 0.60  # m walked per half gait cycle
TORSO = (0.25, 0.45, 0.60)  # depth x width x height
TORSO_Z0 = 0.90

CHAIR_LEG_R = 0.02
CHAIR_LEG_OFF = 0.16
BOX_SIZE = (0.20, 0.45, 0.60)  # depth (x) x width (y) x height (z)


@dataclasses.dataclass(frozen=True)
class Cyl:
    cx: float
    cy: float
    r: float
    z0: float
    z1: float
    name: str


@dataclasses.dataclass(frozen=True)
class Cuboid:
    cx: float
    cy: float
    sx: float  # full size along body x
    sy: float
    z0: float
    z1: float
    name: str


Prim = Cyl | Cuboid


def person_prims(gait_phase: float = 0.0, moving_frac: float = 0.0) -> list[Prim]:
    """Person in its body frame. ``gait_phase`` in radians; ``moving_frac`` in [0, 1] scales the swing."""
    s = GAIT_AMP * float(np.clip(moving_frac, 0.0, 1.0)) * math.sin(gait_phase)
    tx, ty, tz = TORSO
    return [
        Cyl(+s, +LEG_HALF_SEP, LEG_R, 0.0, LEG_H, "leg_left"),
        Cyl(-s, -LEG_HALF_SEP, LEG_R, 0.0, LEG_H, "leg_right"),
        Cuboid(0.0, 0.0, tx, ty, TORSO_Z0, TORSO_Z0 + tz, "torso"),
        Cyl(0.0, 0.0, 0.10, TORSO_Z0 + tz, TORSO_Z0 + tz + 0.22, "head"),
    ]


def chair_prims() -> list[Prim]:
    o, r = CHAIR_LEG_OFF, CHAIR_LEG_R
    legs = [Cyl(sx * o, sy * o, r, 0.0, 0.43, f"leg_{i}")
            for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, -1), (-1, 1)))]
    return legs + [
        Cuboid(0.0, 0.0, 0.40, 0.40, 0.43, 0.46, "seat"),
        Cuboid(-0.18, 0.0, 0.03, 0.40, 0.46, 0.90, "backrest"),
    ]


def box_prims() -> list[Prim]:
    sx, sy, sz = BOX_SIZE
    return [Cuboid(0.0, 0.0, sx, sy, 0.0, sz, "box")]


KINDS = ("person", "chair", "box")


def prims_for(kind: str, gait_phase: float = 0.0, moving_frac: float = 0.0) -> list[Prim]:
    if kind == "person":
        return person_prims(gait_phase, moving_frac)
    if kind == "chair":
        return chair_prims()
    if kind == "box":
        return box_prims()
    raise ValueError(kind)


# ---------------------------------------------------------------------------------------------
# Scan-height footprint and exact ray casting (evaluation-only geometry)
# ---------------------------------------------------------------------------------------------
def scan_slice(prims: Sequence[Prim], z: float = SCAN_HEIGHT) -> list[Prim]:
    return [p for p in prims if p.z0 <= z <= p.z1]


def _to_world(px, py, pose):
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    return x + c * px - s * py, y + s * px + c * py


def raycast_prims(prims: Sequence[Prim], pose, origin, angles: np.ndarray, z: float = SCAN_HEIGHT) -> np.ndarray:
    """Exact first-hit distance of 2D rays against the occluder's scan-height slice at world ``pose``.

    Cylinders: ray-circle intersection. Cuboids: slab test in the box frame. inf where missed.
    """
    angles = np.asarray(angles, float)
    ox, oy = float(origin[0]), float(origin[1])
    dx, dy = np.cos(angles), np.sin(angles)
    best = np.full(angles.shape, np.inf)
    th = pose[2]
    for p in scan_slice(prims, z):
        cx, cy = _to_world(p.cx, p.cy, pose)
        if isinstance(p, Cyl):
            fx, fy = ox - cx, oy - cy
            b = fx * dx + fy * dy
            c = fx * fx + fy * fy - p.r * p.r
            disc = b * b - c
            ok = disc >= 0
            sq = np.sqrt(np.where(ok, disc, 0.0))
            t0 = -b - sq
            t1 = -b + sq
            t = np.where(t0 >= 0, t0, np.where(t1 >= 0, 0.0, np.inf))  # inside circle -> 0
            best = np.minimum(best, np.where(ok, t, np.inf))
        else:
            # Transform ray into the cuboid frame.
            c_, s_ = math.cos(-th), math.sin(-th)
            lx = c_ * (ox - cx) - s_ * (oy - cy)
            ly = s_ * (ox - cx) + c_ * (oy - cy)
            ldx = c_ * dx - s_ * dy
            ldy = s_ * dx + c_ * dy
            hx, hy = p.sx / 2.0, p.sy / 2.0
            with np.errstate(divide="ignore", invalid="ignore"):
                tx1, tx2 = (-hx - lx) / ldx, (hx - lx) / ldx
                ty1, ty2 = (-hy - ly) / ldy, (hy - ly) / ldy
            tx1 = np.where(ldx == 0, np.where(abs(lx) <= hx, -np.inf, np.inf), tx1)
            tx2 = np.where(ldx == 0, np.inf, tx2)
            ty1 = np.where(ldy == 0, np.where(abs(ly) <= hy, -np.inf, np.inf), ty1)
            ty2 = np.where(ldy == 0, np.inf, ty2)
            tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
            tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
            hit = (tmax >= np.maximum(tmin, 0.0)) & np.isfinite(tmin)
            best = np.minimum(best, np.where(hit, np.maximum(tmin, 0.0), np.inf))
    return best


def footprint_points(prims: Sequence[Prim], pose=(0.0, 0.0, 0.0), z: float = SCAN_HEIGHT, n: int = 64) -> np.ndarray:
    """Boundary points (M, 2) of the scan-height slice, in world coordinates (for plots and spans)."""
    pts = []
    for p in scan_slice(prims, z):
        if isinstance(p, Cyl):
            a = np.linspace(0, 2 * np.pi, n, endpoint=False)
            bx, by = p.cx + p.r * np.cos(a), p.cy + p.r * np.sin(a)
        else:
            hx, hy = p.sx / 2, p.sy / 2
            u = np.linspace(-1, 1, n // 4, endpoint=False)
            bx = np.concatenate([p.cx + hx * u, p.cx + hx * np.ones_like(u), p.cx - hx * u, p.cx - hx * np.ones_like(u)])
            by = np.concatenate([p.cy - hy * np.ones_like(u), p.cy + hy * u, p.cy + hy * np.ones_like(u), p.cy - hy * u])
        wx, wy = _to_world(bx, by, pose)
        pts.append(np.stack([wx, wy], axis=1))
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def circumscribed_radius(prims: Sequence[Prim], z: float = SCAN_HEIGHT) -> float:
    """Exact max distance from the body origin to the scan-height slice."""
    r = 0.0
    for p in scan_slice(prims, z):
        if isinstance(p, Cyl):
            r = max(r, math.hypot(p.cx, p.cy) + p.r)
        else:
            for sx in (-1, 1):
                for sy in (-1, 1):
                    r = max(r, math.hypot(p.cx + sx * p.sx / 2, p.cy + sy * p.sy / 2))
    return r


def angular_span_deg(prims: Sequence[Prim], pose, viewer_xy, z: float = SCAN_HEIGHT) -> float:
    """Angular extent (deg) of the slice seen from ``viewer_xy`` (outer envelope, gaps included)."""
    pts = footprint_points(prims, pose, z, n=256)
    ang = np.arctan2(pts[:, 1] - viewer_xy[1], pts[:, 0] - viewer_xy[0])
    c = math.atan2(pose[1] - viewer_xy[1], pose[0] - viewer_xy[0])
    rel = (ang - c + np.pi) % (2 * np.pi) - np.pi
    return float(np.degrees(rel.max() - rel.min()))


# ---------------------------------------------------------------------------------------------
# Kinematic trajectories
# ---------------------------------------------------------------------------------------------
@dataclasses.dataclass
class KinematicPath:
    """Piecewise-linear path through waypoints at constant speed, with dwell at each waypoint.

    The heading follows the direction of travel (held during dwell; ``yaw0`` before the first move).
    The person's gait phase advances with distance walked (one full cycle per 2 * STEP_LEN).
    """

    waypoints: np.ndarray  # (K, 2)
    speed: float = 0.8  # m/s
    dwell: Sequence[float] | float = 0.0  # s at each waypoint (scalar or K values)
    yaw0: float | None = None
    t_start: float = 0.0

    def __post_init__(self):
        self.waypoints = np.atleast_2d(np.asarray(self.waypoints, float))
        k = len(self.waypoints)
        self.dwell = np.full(k, float(self.dwell)) if np.isscalar(self.dwell) else np.asarray(self.dwell, float)
        if len(self.dwell) != k or self.speed <= 0:
            raise ValueError("bad path spec")
        seg = np.diff(self.waypoints, axis=0)
        self._len = np.hypot(seg[:, 0], seg[:, 1])
        self._yaw = np.arctan2(seg[:, 1], seg[:, 0]) if len(seg) else np.zeros(0)
        # Timeline: dwell_0, move_0, dwell_1, move_1, ..., dwell_{K-1}
        ev = []
        t = self.t_start
        for i in range(k):
            ev.append(("dwell", i, t, t + self.dwell[i]))
            t += self.dwell[i]
            if i < k - 1:
                ev.append(("move", i, t, t + self._len[i] / self.speed))
                t += self._len[i] / self.speed
        self._events = ev
        self.t_end = t

    def state(self, t: float):
        """Return (pose (x, y, yaw), moving: bool, distance_walked)."""
        default_yaw = self.yaw0 if self.yaw0 is not None else (float(self._yaw[0]) if len(self._yaw) else 0.0)
        yaw, dist = default_yaw, 0.0
        if t <= self.t_start:
            x, y = self.waypoints[0]
            return np.array([x, y, yaw]), False, 0.0
        for kind, i, ta, tb in self._events:
            if kind == "move":
                if t < tb:
                    f = (t - ta) / (tb - ta)
                    p = self.waypoints[i] + f * (self.waypoints[i + 1] - self.waypoints[i])
                    return np.array([p[0], p[1], self._yaw[i]]), True, dist + f * self._len[i]
                yaw = float(self._yaw[i])
                dist += self._len[i]
            elif t < tb:
                x, y = self.waypoints[i]
                return np.array([x, y, yaw]), False, dist
        x, y = self.waypoints[-1]
        return np.array([x, y, yaw]), False, dist


@dataclasses.dataclass
class Occluder:
    kind: str
    path: KinematicPath

    def pose_and_prims(self, t: float):
        pose, moving, dist = self.path.state(t)
        phase = math.pi * dist / STEP_LEN
        return pose, prims_for(self.kind, phase, 1.0 if moving else 0.0)

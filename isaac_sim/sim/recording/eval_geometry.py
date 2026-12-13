"""Evaluation-only geometry per LiDAR revolution. NEVER an input to localization.

For each revolution (5 Hz) of an episode, from the ground-truth robot trajectory and the occluder's
kinematic path, at each firing's own time:
  * occ_mask (F,): firing k's ray hits the occluder before any wall (the occluder "covers" it).
    "Beams covered" for a beam subset B is occ_mask[B].sum().
  * cue_clear (F,): firing k's ray segment (to its first WALL hit, occluder ignored) crosses the cue strip
    of the true wing, i.e. the cue would be observed by that firing without the occluder.
  * cue_blocked (F,): cue_clear and the occluder intercepts the ray before the cue strip.

The cue strip is the region whose occupancy differs between the wings (Delta = 0.30 extent); in wing A it
is open doorway, in wing B (Delta > 0) a jamb strip of width Delta. At Delta = 0 the same strip
region is evaluated for reference (no cue exists).
"""

from __future__ import annotations

import math

import numpy as np

from sim.recording.manifest import _segment_hits_rect, cue_rect_wing_a
from sim.scenes import occluders as occ
from sim.scenes.twin_wings_layout import build_layout, raycast_rects


def _entry_dist(o, ang, rect):
    d = (math.cos(ang), math.sin(ang))
    tmin, tmax = 0.0, np.inf
    for k in range(2):
        lo, hi = rect[k], rect[k + 2]
        if abs(d[k]) < 1e-12:
            if not (lo <= o[k] <= hi):
                return np.inf
        else:
            t1, t2 = (lo - o[k]) / d[k], (hi - o[k]) / d[k]
            tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
    return tmin if tmin <= tmax else np.inf


def episode_geometry(ep: dict, traj, az_deg: np.ndarray, tof_s: np.ndarray, rev_period: float = 0.2,
                     mount_xy=(0.0, 0.0), far: float = 12.0, stamps=None, hold_dt: float | None = None):
    """Return dict of arrays (R revolutions x F firings): occ_mask, cue_clear, cue_blocked, and stamps.

    stamps: episode times of firing 0 of each revolution (default: every rev_period from 0).
    hold_dt: if given, firing k is evaluated at the scene state actually rendered for it, i.e. the
    render-frame sample-and-hold time t0 + (floor(tof/hold_dt) + 0.5) * hold_dt; else at t0 + tof.
    """
    L = build_layout(ep["delta_m"], ep["cue_mode"])
    W = L.wall_array()
    rect = cue_rect_wing_a()
    if ep["true_wing"] == "B":
        rect = (-rect[2], -rect[3], -rect[0], -rect[1])
    o = ep["occluder"]
    path = occ.KinematicPath(np.array(o["waypoints"]), speed=o["speed_mps"], dwell=o["dwell_s"])
    oc = occ.Occluder(o["kind"], path)
    if stamps is None:
        stamps = np.arange(0.0, ep["duration_s"] - rev_period + 1e-9, rev_period)
    stamps = np.asarray(stamps, float)
    t_off = np.asarray(tof_s, float)
    if hold_dt:
        t_off = (np.floor(t_off / hold_dt + 1e-9) + 0.5) * hold_dt
    F = len(az_deg)
    occ_mask = np.zeros((len(stamps), F), bool)
    cue_clear = np.zeros_like(occ_mask)
    cue_blocked = np.zeros_like(occ_mask)
    az = np.radians(az_deg)
    for r, t0 in enumerate(stamps):
        times = t0 + t_off
        poses = traj.pose_at(times)
        for k in range(F):
            x, y, th = poses[k]
            c, s = math.cos(th), math.sin(th)
            sp = (x + c * mount_xy[0] - s * mount_xy[1], y + s * mount_xy[0] + c * mount_xy[1])
            a = th + az[k]
            rw = raycast_rects(W, np.array(sp), np.array([a]), far + 1)[0]
            rw = min(rw, far)
            op, prims = oc.pose_and_prims(float(times[k]))
            ro = occ.raycast_prims(prims, op, sp, np.array([a]))[0]
            occ_mask[r, k] = ro < rw and ro <= far
            if _segment_hits_rect(sp, a, rw + 1e-6, rect):
                cue_clear[r, k] = True
                cue_blocked[r, k] = ro < _entry_dist(sp, a, rect) + 1e-9
    return {"stamp_s": stamps, "occ_mask": occ_mask, "cue_clear": cue_clear, "cue_blocked": cue_blocked}

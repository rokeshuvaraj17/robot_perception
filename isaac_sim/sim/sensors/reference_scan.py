"""Analytic per-firing reference scan (SYNTHETIC DIAGNOSTIC, never formal data).

Given the static layout, kinematic occluders and the robot trajectory, compute the exact range each
firing of the spinning scanner would measure at its own firing time:
    firing i of the scan starting at t0 fires at t0 + tof_i, at sensor-frame azimuth az_i,
    from the sensor pose at that instant, against the occluders' poses at that instant.
Used to validate the RTX LiDAR's geometry and spinning-scan timing (sim/sensors/validate_sensors.py) and
for evaluation-only quantities (beams covered, cue hidden). Returns inf for no return within range.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from sim.scenes import occluders as occ


def sensor_pose(robot_pose: np.ndarray, mount_xy=(0.0, 0.0), mount_yaw: float = 0.0) -> np.ndarray:
    x, y, th = robot_pose
    c, s = math.cos(th), math.sin(th)
    return np.array([x + c * mount_xy[0] - s * mount_xy[1], y + s * mount_xy[0] + c * mount_xy[1], th + mount_yaw])


def reference_scan(layout, occluder_list: Sequence["occ.Occluder"], pose_fn, t0: float, az_deg: np.ndarray,
                   tof_s: np.ndarray, near: float = 0.15, far: float = 12.0, mount_xy=(0.0, 0.0),
                   mount_yaw: float = 0.0, frozen_time: float | None = None, z: float = occ.SCAN_HEIGHT,
                   hold_dt: float | None = None) -> np.ndarray:
    """Per-firing ranges. ``pose_fn(t) -> (N, 3)`` gives robot poses.

    ``frozen_time``: evaluate every firing at one instant (the no-skew model, for contrast).
    ``hold_dt``: sample-and-hold model of a frame-rendered scanner; a firing at time t sees the scene at the
    midpoint of its render frame, t0 + (floor(tof / hold_dt) + 0.5) * hold_dt.
    """
    az = np.radians(np.asarray(az_deg, float))
    tof = np.asarray(tof_s, float)
    if frozen_time is not None:
        times = np.full(az.shape, frozen_time)
    elif hold_dt is not None:
        times = t0 + (np.floor(tof / hold_dt + 1e-9) + 0.5) * hold_dt
    else:
        times = t0 + tof
    out = np.full(az.shape, np.inf)
    poses = pose_fn(times)
    W = layout.wall_array()
    from sim.scenes.twin_wings_layout import raycast_rects

    for i, (a, t) in enumerate(zip(az, times)):
        sp = sensor_pose(poses[i], mount_xy, mount_yaw)
        ang = np.array([sp[2] + a])
        r = raycast_rects(W, sp[:2], ang, far + 1.0)[0]
        for o in occluder_list:
            opose, prims = o.pose_and_prims(float(t))
            r = min(r, occ.raycast_prims(prims, opose, sp[:2], ang, z)[0])
        out[i] = r
    out[(out < near) | (out > far)] = np.inf
    return out

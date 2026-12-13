"""Low-cost differential-drive robot: ground-truth trajectories, wheel-encoder odometry and gyro.

Pure numpy. The robot is kinematic in Isaac Sim: its ground-truth pose stream (computed here at
``gt_rate_hz``) drives the LiDAR prim. The proprioceptive sensors are simulated from the same motion
with physically motivated noise. They are the ONLY ego-motion input the localization arms receive
(proposal Sec. V-B); ground truth goes to evaluation-only files.

Error model (per episode, seeded):
  * wheel radius errors e_l, e_r ~ N(0, scale_error_std): the true radius is r_nom (1 + e). The encoders
    count true wheel rotation, but odometry converts with r_nom, giving a systematic scale/curvature error;
  * effective track error e_b ~ N(0, track_error_std): b_true = b_nom (1 + e_b) (systematic heading-rate error);
  * per-sample slip noise on each wheel increment: std = slip_noise_frac * |dphi| + slip_noise_floor_rad;
  * encoder quantisation to ticks_per_rev (cumulative integer counts are published);
  * gyro: w_meas = mean true yaw rate over the sample + bias (turn-on bias + random walk) + white noise.

Trajectory segments (each starts and ends at rest, trapezoidal velocity profile):
  ("rotate_to", yaw) | ("spin", dyaw) | ("drive_to", x, y) | ("wait", seconds)
``drive_to`` first rotates in place to face the target, then drives straight.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_robot_config(path: str | Path = ROOT / "configs/robot/diff_drive.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def _trapezoid(dist: float, vmax: float, amax: float, dt: float) -> np.ndarray:
    """Rest-to-rest speed samples on the dt grid (sample k covers [k dt, (k+1) dt)) covering signed ``dist``.

    The minimum-time trapezoid (or triangle) of duration T is time-stretched to T' = ceil(T/dt) dt, which
    scales speeds by T/T' <= 1 and accelerations by (T/T')^2 <= 1, then sampled at interval midpoints and
    renormalised so the samples integrate exactly to ``dist``.
    """
    d = abs(dist)
    if d < 1e-12:
        return np.zeros(0)
    t_acc = vmax / amax
    if amax * t_acc ** 2 >= d:  # triangular profile
        t_acc = math.sqrt(d / amax)
        vpk, T = amax * t_acc, 2 * t_acc
    else:
        vpk, T = vmax, 2 * t_acc + (d - amax * t_acc ** 2) / vmax
    n = max(2, int(math.ceil(T / dt - 1e-9)))
    sc = T / (n * dt)
    u = (np.arange(n) + 0.5) * dt * sc  # stretched time mapped back onto the original profile
    v = sc * np.minimum.reduce([amax * u, np.full(n, vpk), amax * (T - u)])
    v *= d / (v.sum() * dt)
    return math.copysign(1.0, dist) * v


@dataclasses.dataclass
class Trajectory:
    """Ground truth sampled at a uniform rate. Poses are base_link in the world frame."""

    t: np.ndarray  # (K,) s
    pose: np.ndarray  # (K, 3) x, y, yaw
    v: np.ndarray  # (K,) linear velocity over [t_k, t_k+1)
    w: np.ndarray  # (K,) angular velocity over [t_k, t_k+1)

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0])

    def pose_at(self, tq) -> np.ndarray:
        """Linear interpolation of x, y and unwrapped yaw at query times (clamped to the ends)."""
        tq = np.atleast_1d(np.asarray(tq, float))
        yaw_u = np.unwrap(self.pose[:, 2])
        out = np.stack([np.interp(tq, self.t, self.pose[:, 0]), np.interp(tq, self.t, self.pose[:, 1]),
                        wrap(np.interp(tq, self.t, yaw_u))], axis=1)
        return out


def build_trajectory(start_pose, segments, cfg: dict, duration: float | None = None) -> Trajectory:
    """Integrate a rest-to-rest segment plan at ``cfg['gt_rate_hz']``. Pads with rest to ``duration`` if given."""
    dt = 1.0 / cfg["gt_rate_hz"]
    x, y, th = (float(v) for v in start_pose)
    vs, ws = [], []

    def emit_rotation(dyaw):
        if abs(dyaw) < 1e-9:
            return
        prof = _trapezoid(dyaw, cfg["max_angular_radps"], cfg["max_angular_accel"], dt)
        ws.extend(prof)
        vs.extend(np.zeros(len(prof)))

    def emit_drive(dist):
        if abs(dist) < 1e-9:
            return
        prof = _trapezoid(dist, cfg["max_linear_mps"], cfg["max_linear_accel"], dt)
        vs.extend(prof)
        ws.extend(np.zeros(len(prof)))

    cur = [x, y, th]
    for seg in segments:
        kind = seg[0]
        if kind == "wait":
            n = int(round(seg[1] / dt))
            vs.extend(np.zeros(n))
            ws.extend(np.zeros(n))
        elif kind == "rotate_to":
            emit_rotation(float(wrap(seg[1] - cur[2])))
            cur[2] = float(seg[1])
        elif kind == "spin":
            emit_rotation(float(seg[1]))
            cur[2] = float(wrap(cur[2] + seg[1]))
        elif kind == "drive_to":
            tx, ty = float(seg[1]), float(seg[2])
            hd = math.atan2(ty - cur[1], tx - cur[0])
            emit_rotation(float(wrap(hd - cur[2])))
            emit_drive(math.hypot(tx - cur[0], ty - cur[1]))
            cur = [tx, ty, hd]
        else:
            raise ValueError(f"unknown segment {seg}")
    v = np.asarray(vs, float)
    w = np.asarray(ws, float)
    if duration is not None:
        n_tot = int(round(duration / dt))
        if len(v) > n_tot:
            raise ValueError(f"plan needs {len(v) * dt:.1f} s > duration {duration} s")
        v = np.concatenate([v, np.zeros(n_tot - len(v))])
        w = np.concatenate([w, np.zeros(n_tot - len(w))])
    # Exact integration for piecewise-constant (v, w) (arc segments).
    K = len(v)
    pose = np.zeros((K + 1, 3))
    pose[0] = (x, y, th)
    for k in range(K):
        px, py, pth = pose[k]
        if abs(w[k]) < 1e-12:
            pose[k + 1] = (px + v[k] * dt * math.cos(pth), py + v[k] * dt * math.sin(pth), pth)
        else:
            nth = pth + w[k] * dt
            R = v[k] / w[k]
            pose[k + 1] = (px + R * (math.sin(nth) - math.sin(pth)), py - R * (math.cos(nth) - math.cos(pth)), nth)
    pose[:, 2] = wrap(pose[:, 2])
    t = np.arange(K + 1) * dt
    return Trajectory(t, pose, np.append(v, 0.0), np.append(w, 0.0))


# ---------------------------------------------------------------------------------------------
# Proprioceptive sensors
# ---------------------------------------------------------------------------------------------
@dataclasses.dataclass
class EpisodeErrors:
    """Per-episode systematic errors (recorded in evaluation-only metadata, never given to localization)."""

    scale_l: float
    scale_r: float
    track: float
    gyro_bias: float


def draw_episode_errors(cfg: dict, rng: np.random.Generator) -> EpisodeErrors:
    o, g = cfg["odometry"], cfg["gyro"]
    return EpisodeErrors(float(rng.normal(0, o["scale_error_std"])), float(rng.normal(0, o["scale_error_std"])),
                         float(rng.normal(0, o["track_error_std"])), float(rng.normal(0, g["bias_std_radps"])))


def simulate_wheel_encoders(traj: Trajectory, cfg: dict, err: EpisodeErrors, rng: np.random.Generator,
                            noise: bool = True):
    """Cumulative encoder tick counts (int64) per wheel at ``odometry.rate_hz``.

    Returns (t_odom (M,), ticks_l (M,), ticks_r (M,)). Times are sample instants; ticks[0] = 0.
    """
    o = cfg["odometry"]
    r_nom, b_nom = cfg["wheel_radius_m"], cfg["track_width_m"]
    dt_gt = traj.t[1] - traj.t[0]
    b_true = b_nom * (1.0 + err.track)
    # True wheel arc lengths per GT step, then true wheel rotation using the TRUE radii.
    ds_l = (traj.v[:-1] - traj.w[:-1] * b_true / 2) * dt_gt
    ds_r = (traj.v[:-1] + traj.w[:-1] * b_true / 2) * dt_gt
    phi_l = np.concatenate([[0.0], np.cumsum(ds_l / (r_nom * (1.0 + err.scale_l)))])
    phi_r = np.concatenate([[0.0], np.cumsum(ds_r / (r_nom * (1.0 + err.scale_r)))])
    t_od = np.arange(0.0, traj.t[-1] + 1e-9, 1.0 / o["rate_hz"])
    pl = np.interp(t_od, traj.t, phi_l)
    pr = np.interp(t_od, traj.t, phi_r)
    if noise:
        dl, dr = np.diff(pl), np.diff(pr)
        dl = dl + rng.normal(0, 1, dl.shape) * (o["slip_noise_frac"] * np.abs(dl) + o["slip_noise_floor_rad"] * (np.abs(dl) > 0))
        dr = dr + rng.normal(0, 1, dr.shape) * (o["slip_noise_frac"] * np.abs(dr) + o["slip_noise_floor_rad"] * (np.abs(dr) > 0))
        pl = np.concatenate([[0.0], np.cumsum(dl)])
        pr = np.concatenate([[0.0], np.cumsum(dr)])
    k = o["ticks_per_rev"] / (2 * np.pi)
    return t_od, np.floor(pl * k).astype(np.int64), np.floor(pr * k).astype(np.int64)


def simulate_gyro(traj: Trajectory, cfg: dict, err: EpisodeErrors, rng: np.random.Generator, noise: bool = True):
    """Yaw-rate samples at ``gyro.rate_hz``: the mean true rate over each sample interval plus errors.

    Returns (t (M,), wz (M,)), where sample m covers (t[m] - 1/rate, t[m]].
    """
    g = cfg["gyro"]
    dt = 1.0 / g["rate_hz"]
    yaw_u = np.unwrap(traj.pose[:, 2])
    t = np.arange(dt, traj.t[-1] + 1e-9, dt)
    y1 = np.interp(t, traj.t, yaw_u)
    y0 = np.interp(t - dt, traj.t, yaw_u)
    wz = (y1 - y0) / dt
    if noise:
        walk = np.cumsum(rng.normal(0, g["bias_walk_radps_rthz"] * math.sqrt(dt), t.shape))
        wz = wz + err.gyro_bias + walk + rng.normal(0, g["noise_density_radps_rthz"] * math.sqrt(g["rate_hz"]), t.shape)
    return t, wz


def odometry_increments(ticks_l: np.ndarray, ticks_r: np.ndarray, cfg: dict):
    """Localization-side conversion with NOMINAL parameters: per-interval (ds, dtheta) from tick counts."""
    k = 2 * np.pi * cfg["wheel_radius_m"] / cfg["odometry"]["ticks_per_rev"]
    sl = np.diff(ticks_l) * k
    sr = np.diff(ticks_r) * k
    return 0.5 * (sl + sr), (sr - sl) / cfg["track_width_m"]


def dead_reckon(start_pose, ds: np.ndarray, dth: np.ndarray) -> np.ndarray:
    """Midpoint-heading integration of odometry increments (for tests and diagnostics)."""
    out = np.zeros((len(ds) + 1, 3))
    out[0] = start_pose
    for i in range(len(ds)):
        x, y, th = out[i]
        hm = th + dth[i] / 2
        out[i + 1] = (x + ds[i] * math.cos(hm), y + ds[i] * math.sin(hm), th + dth[i])
    out[:, 2] = wrap(out[:, 2])
    return out

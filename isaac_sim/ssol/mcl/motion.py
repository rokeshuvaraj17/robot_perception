"""Shared motion model (identical for every arm): noise-injected wheel odometry + gyro.

Increments between two filter times t_a < t_b from the recorded streams only:
  * translation ds from the cumulative encoder ticks (linearly interpolated at t_a, t_b) with NOMINAL
    wheel radius (the localization side never knows the drawn calibration errors);
  * rotation dtheta from the gyro: sample m is the mean rate over (t_m - 1/rate, t_m], integrated over its
    overlap with [t_a, t_b].
Each particle receives perturbed increments (odometry-model style, parameters fitted on development data):
  ds'  = ds + N(0, (a_ss |ds| + a_sr |dth|)^2)
  dth' = dth + N(0, (a_rr |dth| + a_rs |ds|)^2 + a_rt^2 dt)
and is moved with midpoint-heading integration.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np


@dataclasses.dataclass(frozen=True)
class MotionNoise:
    a_ss: float = 0.05  # translation noise per metre travelled
    a_sr: float = 0.005  # translation noise (m) per radian turned
    a_rr: float = 0.05  # rotation noise per radian turned
    a_rs: float = 0.05  # rotation noise (rad) per metre travelled
    a_rt: float = 0.01  # rotation diffusion (rad / sqrt(s)): gyro bias / random walk


@dataclasses.dataclass(frozen=True)
class Proprioception:
    odom_t: np.ndarray
    ticks_l: np.ndarray
    ticks_r: np.ndarray
    gyro_t: np.ndarray
    gyro_wz: np.ndarray
    wheel_radius_m: float
    ticks_per_rev: int
    gyro_rate_hz: float

    @classmethod
    def from_episode(cls, ep) -> "Proprioception":
        rn = ep.meta["robot_nominal"]
        return cls(ep.odom_t, ep.odom_ticks_l.astype(float), ep.odom_ticks_r.astype(float), ep.gyro_t, ep.gyro_wz,
                   rn["wheel_radius_m"], rn["ticks_per_rev"], rn["gyro_rate_hz"])

    def increments(self, t_a: float, t_b: float) -> tuple[float, float]:
        k = 2.0 * math.pi * self.wheel_radius_m / self.ticks_per_rev
        tl = np.interp([t_a, t_b], self.odom_t, self.ticks_l)
        tr = np.interp([t_a, t_b], self.odom_t, self.ticks_r)
        ds = 0.5 * k * ((tl[1] - tl[0]) + (tr[1] - tr[0]))
        dt = 1.0 / self.gyro_rate_hz
        lo = np.maximum(self.gyro_t - dt, t_a)
        hi = np.minimum(self.gyro_t, t_b)
        dth = float(np.sum(self.gyro_wz * np.clip(hi - lo, 0.0, None)))
        return float(ds), dth


def propagate(particles: np.ndarray, ds: float, dth: float, dt: float, noise: MotionNoise,
              rng: np.random.Generator) -> np.ndarray:
    """New (N, 3) particle array after one noisy increment."""
    n = len(particles)
    s_ds = noise.a_ss * abs(ds) + noise.a_sr * abs(dth)
    s_th = math.sqrt((noise.a_rr * abs(dth) + noise.a_rs * abs(ds)) ** 2 + noise.a_rt ** 2 * max(dt, 0.0))
    dsn = ds + rng.normal(0.0, 1.0, n) * s_ds
    dthn = dth + rng.normal(0.0, 1.0, n) * s_th
    out = particles.copy()
    hm = out[:, 2] + 0.5 * dthn
    out[:, 0] += dsn * np.cos(hm)
    out[:, 1] += dsn * np.sin(hm)
    out[:, 2] = (out[:, 2] + dthn + math.pi) % (2.0 * math.pi) - math.pi
    return out

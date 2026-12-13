"""Common Monte Carlo localization loop (proposal Sec. III-A, Fig. 3). Only the scan
likelihood block differs between arms; everything here is shared.

Per LiDAR revolution r (filter time t_r = stamp + half a revolution):
  1. propagate particles with the motion model from the previous filter time;
  2. expected ranges r_b(x) by exact map ray casting for the selected beams (sensor-frame bearings);
  3. log-likelihood from the arm's scan model (exponent 1); particles outside free space get weight 0
     (shared map constraint);
  4. normalise (log domain) and resample (systematic) every update;
  5. mode masses after resampling: map halves (mode A: x < 0, mode B: x > 0).
The commit rule (first time a mode's mass exceeds tau_c) does not feed back into the filter, so the full
mass trace is recorded and commitment is evaluated offline for every tau_c (risk-coverage).
No ground truth is used anywhere in this module.
"""

from __future__ import annotations

import dataclasses
import math
import time

import numpy as np
from scipy.special import logsumexp

from ssol.mcl.motion import MotionNoise, Proprioception, propagate
from ssol.mcl.occupancy_map import OccupancyMap

MODE_NAMES = ("A", "B")


def mode_of(particles: np.ndarray) -> np.ndarray:
    """Map half: 0 for x < 0 (wing A half), 1 otherwise."""
    return (particles[:, 0] >= 0.0).astype(np.int64)


def systematic_resample(w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(w)
    c = np.cumsum(w)
    c[-1] = 1.0
    u = (rng.random() + np.arange(n)) / n
    return np.searchsorted(c, u, side="left")


@dataclasses.dataclass
class FilterConfig:
    n_particles: int = 500
    beams: np.ndarray | None = None  # selected firing indices
    motion: MotionNoise = dataclasses.field(default_factory=MotionNoise)
    max_range: float = 12.0
    seed: int = 0


@dataclasses.dataclass
class Trace:
    t: np.ndarray  # (R,) filter times
    mass: np.ndarray  # (R, K) mode masses after resampling
    ess: np.ndarray  # (R,) effective sample size before resampling
    loglik_max: np.ndarray  # (R,)
    n_outside: np.ndarray  # (R,) particles outside free space
    update_s: np.ndarray  # (R,) wall time of the complete update (propagate + likelihood + resample)
    mean_pose: np.ndarray  # (R, K, 3) circular-mean pose of each mode's particles (NaN if empty)
    all_zero: np.ndarray  # (R,) all weights were zero (update skipped)


def _mode_means(p: np.ndarray, modes: np.ndarray, K: int) -> np.ndarray:
    out = np.full((K, 3), np.nan)
    for k in range(K):
        q = p[modes == k]
        if len(q):
            out[k] = (q[:, 0].mean(), q[:, 1].mean(), math.atan2(np.sin(q[:, 2]).mean(), np.cos(q[:, 2]).mean()))
    return out


def run_filter(ep, occ_map: OccupancyMap, scan_model, cfg: FilterConfig, keep_particles_every: int = 0,
               init_particles: np.ndarray | None = None):
    """Run one arm on one recorded episode (a SensorEpisode). Returns (Trace, optional particle snapshots).

    ``init_particles`` overrides the uniform free-space initialization. ORACLE DIAGNOSTICS ONLY (e.g. tracking tests
    started at the true pose); never used by experiments, which always start uniform over free space.
    """
    rng = np.random.default_rng(cfg.seed)
    prop = Proprioception.from_episode(ep)
    beams = np.asarray(cfg.beams)
    bearing = np.radians(ep.scan_az_deg[beams])
    rev_s = 1.0 / ep.meta["lidar"]["scan_rate_hz"]
    mount = np.asarray(ep.meta["frames"]["lidar_mount_xyz_m"][:2], float)
    mount_yaw = float(ep.meta["frames"]["lidar_mount_yaw_rad"])
    K = len(MODE_NAMES)
    p = occ_map.sample_free(cfg.n_particles, rng) if init_particles is None else np.array(init_particles, float)
    R = len(ep.scan_stamp_s)
    tr = Trace(t=np.zeros(R), mass=np.zeros((R, K)), ess=np.zeros(R), loglik_max=np.zeros(R),
               n_outside=np.zeros(R, np.int64), update_s=np.zeros(R), mean_pose=np.zeros((R, K, 3)),
               all_zero=np.zeros(R, bool))
    snaps = []
    t_prev = None
    for r in range(R):
        t_r = float(ep.scan_stamp_s[r]) + 0.5 * rev_s
        t0 = time.perf_counter()
        if t_prev is not None:
            ds, dth = prop.increments(t_prev, t_r)
            p = propagate(p, ds, dth, t_r - t_prev, cfg.motion, rng)
        t_prev = t_r
        c, s = np.cos(p[:, 2]), np.sin(p[:, 2])
        sxy = np.stack([p[:, 0] + c * mount[0] - s * mount[1], p[:, 1] + s * mount[0] + c * mount[1]], axis=1)
        ang = p[:, 2:3] + mount_yaw + bearing[None, :]
        expected = occ_map.raycast(sxy, ang, cfg.max_range)
        z = ep.scan_range_m[r, beams]
        ll = scan_model.log_likelihood(expected, z, p)
        inside = occ_map.is_free(p[:, :2])
        ll = np.where(inside, ll, -np.inf)
        if np.isfinite(ll).any():
            lw = ll - logsumexp(ll)
            w = np.exp(lw)
            ess = 1.0 / np.sum(w ** 2)
            p = p[systematic_resample(w, rng)]
        else:
            ess = 0.0
            tr.all_zero[r] = True
        modes = mode_of(p)
        tr.update_s[r] = time.perf_counter() - t0
        tr.t[r] = t_r
        tr.mass[r] = np.bincount(modes, minlength=K) / len(p)
        tr.ess[r] = ess
        tr.loglik_max[r] = np.max(ll) if np.isfinite(ll).any() else -np.inf
        tr.n_outside[r] = int((~inside).sum())
        tr.mean_pose[r] = _mode_means(p, modes, K)
        if keep_particles_every and r % keep_particles_every == 0:
            snaps.append((t_r, p.copy()))
    return tr, snaps

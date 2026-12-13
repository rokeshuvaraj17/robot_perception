"""Mirror-coupled particle filter. Shared by every arm in Phase 0.

S1's two wings are exact C2 images of each other except the cue doorway, so the posterior over (wing, pose)
is represented by ONE particle cloud x_i in wing-A coordinates and two hypotheses:
    A: the robot is at x_i,        B: the robot is at R(x_i) = (-x, -y, theta + pi).
Both hypotheses share the cloud, the motion noise and the resampling (C2 commutes with body-frame motion), so
Monte Carlo noise cancels in the wing contrast and the wing weights move only on evidence that differs
between a pose and its mirror, i.e. how each arm scores the cue (including when it is occluded).

Per scan, with uniform particle weights after the previous resampling:
    L_ih = arm likelihood of the scan at hypothesis h of particle i   (0 outside free space)
    pi_h <- pi_h * sum_i L_ih / normaliser                          (exact marginal over the shared cloud)
    resample i with probability proportional to sum_h pi_h L_ih
The shared-shape assumption p(x | A, z) = R^{-1} p(x | B, z) is exact away from the cue and an approximation
near it (the cue affects a few beams). Mode masses are the map halves from the weighted hypotheses.
Initialization: Gaussian around the canonical start pose (the twin-ambiguity premise of Sec. III-B;
the canonical pose carries no information about the wing). Separate arm instances score the two hypotheses,
so stateful arms (AMCL beam skipping) keep independent state per hypothesis. No ground truth is used here.
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.special import logsumexp

from ssol.mcl.filter import FilterConfig, Trace, systematic_resample
from ssol.mcl.motion import Proprioception, propagate
from ssol.mcl.occupancy_map import OccupancyMap


def mirror(p: np.ndarray) -> np.ndarray:
    q = np.array(p, float, copy=True)
    q[..., :2] *= -1.0
    q[..., 2] = (q[..., 2] + 2.0 * math.pi) % (2.0 * math.pi) - math.pi
    return q


def canonical(pose) -> np.ndarray:
    """Wing-A representative of a pose (its mirror if it lies in the x > 0 half)."""
    pose = np.asarray(pose, float)
    return pose.copy() if pose[0] < 0 else mirror(pose[None])[0]


def init_cloud(canonical_start, n: int, sigma_xy: float, sigma_th: float, rng: np.random.Generator) -> np.ndarray:
    c = np.asarray(canonical_start, float)
    if c[0] >= 0:
        raise ValueError("start pose must be canonical (wing-A half)")
    p = c + rng.normal(0.0, 1.0, (n, 3)) * np.array([sigma_xy, sigma_xy, sigma_th])
    p[:, 2] = (p[:, 2] + math.pi) % (2.0 * math.pi) - math.pi
    return p


def _scan_loglik(occ_map, model, q, mount, mount_yaw, bearing, z, max_range):
    c, s = np.cos(q[:, 2]), np.sin(q[:, 2])
    sxy = np.stack([q[:, 0] + c * mount[0] - s * mount[1], q[:, 1] + s * mount[0] + c * mount[1]], axis=1)
    expected = occ_map.raycast(sxy, q[:, 2:3] + mount_yaw + bearing[None, :], max_range)
    ll = model.log_likelihood(expected, z, q)
    inside = occ_map.is_free(q[:, :2])
    return np.where(inside, ll, -np.inf), inside


def run_coupled_filter(ep, occ_map: OccupancyMap, model_a, model_b, cfg: FilterConfig, init_particles: np.ndarray):
    """Run one arm (two instances, one per hypothesis) on a SensorEpisode. Returns a Trace (map-half masses)."""
    rng = np.random.default_rng(cfg.seed)
    prop = Proprioception.from_episode(ep)
    beams = np.asarray(cfg.beams)
    bearing = np.radians(ep.scan_az_deg[beams])
    rev_s = 1.0 / ep.meta["lidar"]["scan_rate_hz"]
    mount = np.asarray(ep.meta["frames"]["lidar_mount_xyz_m"][:2], float)
    mount_yaw = float(ep.meta["frames"]["lidar_mount_yaw_rad"])
    p = np.array(init_particles, float)
    if np.any(p[:, 0] >= 0):
        raise ValueError("coupled-filter particles must be in the wing-A half")
    log_pi = np.log(np.array([0.5, 0.5]))
    R = len(ep.scan_stamp_s)
    tr = Trace(t=np.zeros(R), mass=np.zeros((R, 2)), ess=np.zeros(R), loglik_max=np.zeros(R),
               n_outside=np.zeros(R, np.int64), update_s=np.zeros(R), mean_pose=np.zeros((R, 2, 3)),
               all_zero=np.zeros(R, bool))
    t_prev = None
    for r in range(R):
        t_r = float(ep.scan_stamp_s[r]) + 0.5 * rev_s
        t0 = time.perf_counter()
        if t_prev is not None:
            ds, dth = prop.increments(t_prev, t_r)
            p = propagate(p, ds, dth, t_r - t_prev, cfg.motion, rng)
        t_prev = t_r
        z = ep.scan_range_m[r, beams]
        ll_a, in_a = _scan_loglik(occ_map, model_a, p, mount, mount_yaw, bearing, z, cfg.max_range)
        ll_b, in_b = _scan_loglik(occ_map, model_b, mirror(p), mount, mount_yaw, bearing, z, cfg.max_range)
        L = np.stack([ll_a, ll_b], axis=1)  # (N, 2)
        joint = log_pi[None, :] + L
        marg = logsumexp(joint, axis=1)
        if np.isfinite(marg).any():
            log_pi = logsumexp(joint, axis=0)
            log_pi = log_pi - logsumexp(log_pi)
            w = np.exp(marg - logsumexp(marg))
            ess = 1.0 / np.sum(w ** 2)
            p = p[systematic_resample(w, rng)]
        else:
            ess = 0.0
            tr.all_zero[r] = True
        pi = np.exp(log_pi)
        tr.update_s[r] = time.perf_counter() - t0
        # Map halves: hypothesis A places particle i at p_i, hypothesis B at its mirror.
        in_left_a = (p[:, 0] < 0).mean()
        tr.t[r] = t_r
        tr.mass[r] = [pi[0] * in_left_a + pi[1] * (1 - in_left_a), pi[0] * (1 - in_left_a) + pi[1] * in_left_a]
        tr.ess[r] = ess
        tr.loglik_max[r] = float(np.max(L)) if np.isfinite(L).any() else -np.inf
        tr.n_outside[r] = int((~in_a).sum() + (~in_b).sum())
        mp = np.array([p[:, 0].mean(), p[:, 1].mean(), math.atan2(np.sin(p[:, 2]).mean(), np.cos(p[:, 2]).mean())])
        tr.mean_pose[r] = [mp, mirror(mp[None])[0]]
    return tr

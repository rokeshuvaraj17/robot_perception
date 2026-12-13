"""Arms 8 and 9: source-derived Python port of Nav2 AMCL's ``LikelihoodFieldModelProb`` sensor model
(nav2_amcl/src/sensors/laser/likelihood_field_model_prob.cpp), used inside the shared filter.

Ported behaviour:
  * likelihood field: occ_dist = Euclidean distance from a cell centre to the nearest OCCUPIED cell centre,
    capped at ``max_occ_dist`` (laser_likelihood_max_dist); computed once per map;
  * per beam: skip readings with range >= range_max or NaN; endpoint from the laser pose; off-map
    endpoints score z_hit * exp(-max_occ_dist^2 / (2 sigma^2)); otherwise
    pz = z_hit * exp(-d^2 / (2 sigma^2)) + z_rand / range_max; log p = sum log pz (the "_prob" variant);
  * beam skipping (arm 9): only if the sample set has CONVERGED (pf_update_converged: every sample within
    dist_threshold = 0.5 m of the unweighted mean in x and y). A beam is integrated if the fraction of
    particles whose endpoint lies within beam_skip_distance of an obstacle exceeds beam_skip_threshold;
    if the number of skipped beams is >= beam_skip_error_threshold * (number of beams), all beams are
    integrated ("pf may have converged to wrong pose"). Beams with invalid readings count as skipped.
  * native fallback quirk (reproduced): with beam skipping active the per-beam values go to a persistent
    buffer temp_obs[particle slot][beam], zero-initialised and written only for VALID readings. The fallback
    integrates every beam from that buffer, so an invalid reading in the current scan contributes a stale value
    from an earlier converged scan (for whatever particle then occupied the slot) or log(0) = -inf. If every
    weight is then zero, pf_update_sensor resets the weights to uniform. ``fallback_quirk=False`` gives the
    corrected variant (only valid readings integrated) for diagnostics.
Not ported (the shared filter replaces them for every arm): AMCL's motion model, KLD sampling,
random-particle recovery, update_min_d/a gating and its own resampling schedule. A native Nav2 cross-check
of the sensor model (libsensors_lib) is a separate fidelity test.
Beam selection: AMCL's step = ceil(range_count / max_beams) over the scan gives firings 0, 6, 12, ... at
60 beams, the same subset the filter passes in.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from scipy.ndimage import distance_transform_edt

from ssol.mcl.occupancy_map import OCC, OccupancyMap


@dataclasses.dataclass(frozen=True)
class AmclParams:  # Nav2 defaults; tuned on development data (proposal Sec. V-B)
    z_hit: float = 0.5
    z_rand: float = 0.5
    sigma_hit: float = 0.2
    max_occ_dist: float = 2.0  # laser_likelihood_max_dist
    range_max: float = 12.0
    beam_skip_distance: float = 0.5
    beam_skip_threshold: float = 0.3
    beam_skip_error_threshold: float = 0.9
    dist_threshold: float = 0.5  # pf->dist_threshold (convergence test)


def occ_dist_field(m: OccupancyMap, max_occ_dist: float) -> np.ndarray:
    d = distance_transform_edt(m.grid != OCC, sampling=m.res)
    return np.minimum(d, max_occ_dist)


def converged(particles: np.ndarray, dist_threshold: float) -> bool:
    mx, my = particles[:, 0].mean(), particles[:, 1].mean()
    return bool(np.all(np.abs(particles[:, 0] - mx) <= dist_threshold) and
                np.all(np.abs(particles[:, 1] - my) <= dist_threshold))


class AmclLikelihoodFieldProb:
    def __init__(self, bearings_deg, occ_map: OccupancyMap, params: AmclParams = AmclParams(), do_beamskip=False,
                 mount_xy=(0.0, 0.0), mount_yaw=0.0, fallback_quirk: bool = True, half_cell_origin_shift: bool = False):
        self.arm = 9 if do_beamskip else 8
        self.name = "amcl_lf_beamskip" if do_beamskip else "amcl_lf"
        self.bearing = np.radians(np.asarray(bearings_deg, float))
        self.m, self.p, self.do_beamskip = occ_map, params, do_beamskip
        self.mount = np.asarray(mount_xy, float)
        self.mount_yaw = float(mount_yaw)
        self.field = occ_dist_field(occ_map, params.max_occ_dist)
        self.fallback_quirk = fallback_quirk
        # Native MAP_GXWX rounding centres cell i at origin + i * res. Publishing the map origin shifted by
        # +res/2 (a map_server configuration, native code unchanged) restores true cell centres; without it the
        # field is offset by half a cell, which is NOT invariant under S1's C2 symmetry.
        self.origin = (np.asarray(occ_map.origin, float) + (0.5 * occ_map.res if half_cell_origin_shift else 0.0))
        self.temp_obs = None  # native persistent per-(particle slot, beam) buffer
        self.last = {}  # diagnostics of the last call (beam skipping active, fallback, skipped count)

    def log_likelihood(self, expected, z, particles):
        p = self.p
        z = np.asarray(z, float)
        valid = np.isfinite(z) & (z < p.range_max)
        c, s = np.cos(particles[:, 2]), np.sin(particles[:, 2])
        lx = particles[:, 0] + c * self.mount[0] - s * self.mount[1]
        ly = particles[:, 1] + s * self.mount[0] + c * self.mount[1]
        lth = particles[:, 2] + self.mount_yaw
        zz = np.where(valid, z, 0.0)
        hx = lx[:, None] + zz[None] * np.cos(lth[:, None] + self.bearing[None])
        hy = ly[:, None] + zz[None] * np.sin(lth[:, None] + self.bearing[None])
        # AMCL's MAP_GXWX rounds (floor(u + 0.5)): it treats cell i as centred at origin + i * res, half a cell
        # off the map's own convention. Reproduced for fidelity (verified against the native library).
        ix = np.floor((hx - self.origin[0]) / self.m.res + 0.5).astype(np.int64)
        iy = np.floor((hy - self.origin[1]) / self.m.res + 0.5).astype(np.int64)
        ny, nx = self.field.shape
        onmap = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        d = np.full(hx.shape, np.nan)
        d[onmap] = self.field[iy[onmap], ix[onmap]]
        denom = 2.0 * p.sigma_hit ** 2
        max_dist_prob = math.exp(-(p.max_occ_dist ** 2) / denom)
        # Off-map endpoints are scored as the maximum distance; z_rand / range_max is added in both cases.
        pz = p.z_hit * np.where(onmap, np.exp(-np.nan_to_num(d) ** 2 / denom), max_dist_prob) + p.z_rand / p.range_max
        logpz = np.where(valid[None], np.log(pz), 0.0)
        self.last = {"beamskip_active": False, "fallback": False, "skipped": 0, "weights_reset": False}
        if not (self.do_beamskip and converged(particles, p.dist_threshold)):
            return logpz.sum(axis=1)
        N, B = pz.shape
        if self.temp_obs is None or self.temp_obs.shape[0] < N or self.temp_obs.shape[1] < B:
            self.temp_obs = np.zeros((max(N, 0 if self.temp_obs is None else self.temp_obs.shape[0]), B))
        self.temp_obs[:N, :B][:, valid] = pz[:, valid]
        agree = onmap & (np.nan_to_num(d, nan=np.inf) < p.beam_skip_distance) & valid[None]
        frac = agree.sum(axis=0) / N
        mask = frac > p.beam_skip_threshold
        skipped = int((~mask).sum())
        fallback = skipped >= B * p.beam_skip_error_threshold
        self.last.update(beamskip_active=True, fallback=bool(fallback), skipped=skipped)
        if not fallback:
            return np.where(mask[None], logpz, 0.0).sum(axis=1)
        if not self.fallback_quirk:
            return logpz.sum(axis=1)
        with np.errstate(divide="ignore"):
            ll = np.log(self.temp_obs[:N, :B]).sum(axis=1)
        if not np.isfinite(ll).any():  # all weights zero -> pf_update_sensor resets to uniform
            self.last["weights_reset"] = True
            return np.zeros(N)
        return ll

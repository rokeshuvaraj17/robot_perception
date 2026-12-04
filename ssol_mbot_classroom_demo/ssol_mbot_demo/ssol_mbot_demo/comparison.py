"""ROS-free core of a stationary two-hypothesis LiDAR localization demonstration.

The model classes are copied UNMODIFIED from the team's twinwings/likelihoods.py.
This is a controlled comparison of measurement models on two *reference scans*.
It is NOT the 500-particle, moving-robot MCL experiment from the project report.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .likelihoods import BeamMixture, SSOL


def sample_scan(ranges, angle_min: float, angle_increment: float,
                range_min: float, range_max: float, n_beams: int = 60,
                effective_min: float = 0.15, effective_max: float = 12.0):
    """Sample 60/120 evenly spaced ROBOT-frame bearings from full 360deg scans.

    0 degrees is the LiDAR frame's +x axis, regardless of scan start angle.
    Ignore invalid/max-range readings using nan (the team's no-return code).
    Only use scans covering almost a full revolution: SSOL sectors are cyclic.
    """
    rr = np.asarray(ranges, dtype=float)
    if n_beams <= 0 or not len(rr):
        raise ValueError("Empty scan or invalid n_beams")
    if angle_increment <= 0:
        raise ValueError("Expected LaserScan angle_increment > 0")
    coverage = len(rr) * angle_increment
    if coverage < 2 * np.pi - max(0.15, 2 * angle_increment):
        raise ValueError(f"SSOL requires a ~360-degree scan, got {np.degrees(coverage):.1f} degrees")
    targets = 2 * np.pi * np.arange(n_beams) / n_beams
    indices = np.rint(((targets - angle_min) % (2 * np.pi)) / angle_increment).astype(int) % len(rr)
    z = rr[indices].copy()
    invalid = (~np.isfinite(z)) | (z < max(range_min, effective_min)) | \
              (z >= min(range_max, effective_max))
    z[invalid] = np.nan
    return z


def reference_from_scans(scans, min_valid_beams: int = 12):
    """Median per beam over stationary clean scans, inf where no return."""
    a = np.asarray(scans, dtype=float)
    if a.ndim != 2 or not len(a):
        raise ValueError("Need a non-empty (frames, beams) array")
    valid = np.isfinite(a)
    count = valid.sum(axis=0)
    # Keep invalid beams out of the median instead of emitting empty-slice warnings.
    reference = np.full(a.shape[1], np.inf, dtype=float)
    for b in np.flatnonzero(count):
        reference[b] = np.median(a[valid[:, b], b])
    if int(np.isfinite(reference).sum()) < min_valid_beams:
        raise ValueError("Too few finite LiDAR returns for a useful reference")
    return reference


def _normalized(log_scores: np.ndarray) -> np.ndarray:
    m = float(log_scores.max())
    unnorm = np.exp(log_scores - m)
    return unnorm / unnorm.sum()


@dataclass
class ComparisonResult:
    baseline_mass: np.ndarray
    ssol_mass: np.ndarray
    baseline_loglik: np.ndarray
    ssol_loglik: np.ndarray
    occlusion_probability_a: float
    occluded_beam_probability_a: np.ndarray
    n_shorter_than_a: int
    update_index: int
    first_commit_baseline: Optional[tuple[int, int]]
    first_commit_ssol: Optional[tuple[int, int]]


class TwoReferenceExperiment:
    """Two fixed scene hypotheses, equal priors, identical scan sequence.

    Designed to isolate observation-model effects with a stationary robot.
    This is NOT Monte Carlo Localization, odometry integration, or a physical
    'Twin Wings' map. References approximate the ideal map raycast distances.
    """
    def __init__(self, n_beams: int = 60, tau: float = 0.95, likelihood_scale: float = 1.0):
        if n_beams not in (60, 120):
            raise ValueError("n_beams must be 60 or 120 to match planned study")
        if not 0.5 < tau < 1.0 or not 0 < likelihood_scale <= 1.0:
            raise ValueError("Require 0.5 < tau < 1 and 0 < likelihood_scale <= 1")
        self.n_beams = n_beams
        self.tau = tau
        self.likelihood_scale = likelihood_scale
        self.baseline = BeamMixture()
        self.ssol = SSOL()
        self.references: Optional[np.ndarray] = None
        self.reset()

    def set_reference(self, idx: int, ref):
        ref = np.asarray(ref, dtype=float)
        if idx not in (0, 1) or ref.shape != (self.n_beams,):
            raise ValueError("Bad reference index or shape")
        if np.isnan(ref).any() or (ref < 0).any():
            raise ValueError("References must be finite ranges or +inf for no return")
        if self.references is None:
            self.references = np.full((2, self.n_beams), np.inf)
            self.ref_ready = [False, False]
        self.references[idx] = ref.copy()
        self.ref_ready[idx] = True
        self.reset()

    def ready(self) -> bool:
        return self.references is not None and all(self.ref_ready)

    def reset(self):
        self.log_masses = {"baseline": np.log(np.array([0.5, 0.5])),
                           "ssol": np.log(np.array([0.5, 0.5]))}
        self.first_commit = {"baseline": None, "ssol": None}
        self.step_number = 0

    def step(self, z: np.ndarray) -> ComparisonResult:
        if not self.ready():
            raise RuntimeError("Capture A and B before starting")
        z = np.asarray(z, float)
        if z.shape != (self.n_beams,):
            raise ValueError("Wrong scan length")
        # Both arms receive the same z and the same two reference hypotheses.
        ll_baseline = self.baseline.log_likelihood(z, self.references)
        ll_ssol = self.ssol.log_likelihood(z, self.references)
        self.step_number += 1
        for name, ll in (("baseline", ll_baseline), ("ssol", ll_ssol)):
            self.log_masses[name] += self.likelihood_scale * ll
            self.log_masses[name] -= np.logaddexp.reduce(self.log_masses[name])
            p = _normalized(self.log_masses[name])
            if self.first_commit[name] is None and float(p.max()) >= self.tau:
                self.first_commit[name] = (int(np.argmax(p)), self.step_number)
        occlusion_beams, occlusion_any = self.ssol.occlusion_posterior(z, self.references[0:1])
        count = int(np.count_nonzero(np.isfinite(z) & np.isfinite(self.references[0]) &
                                     (z < self.references[0] - 0.1)))
        return ComparisonResult(
            baseline_mass=_normalized(self.log_masses["baseline"]).copy(),
            ssol_mass=_normalized(self.log_masses["ssol"]).copy(),
            baseline_loglik=ll_baseline.copy(), ssol_loglik=ll_ssol.copy(),
            occlusion_probability_a=float(occlusion_any[0]),
            occluded_beam_probability_a=occlusion_beams[0].copy(),
            n_shorter_than_a=count, update_index=self.step_number,
            first_commit_baseline=self.first_commit["baseline"],
            first_commit_ssol=self.first_commit["ssol"])

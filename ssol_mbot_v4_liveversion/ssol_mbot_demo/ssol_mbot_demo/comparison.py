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


def informative_clusters(distinct: np.ndarray, max_bridge_gap: int = 1):
    """Circular clusters of A/B-distinguishing beams, selected from REFERENCES only.

    A one-beam interior hole may be bridged to keep a corner/door edge together.
    The original distinction mask is never altered, and bridging does NOT
    invent a distinguishing measurement. Return clusters of original beam
    indices plus bridged supporting indices, largest informative run first.
    """
    mask = np.asarray(distinct, dtype=bool)
    n = len(mask)
    if n == 0 or not np.any(mask):
        return []
    joined = mask.copy()
    if max_bridge_gap >= 1:
        # Only bridge an isolated false beam between two truly different beams.
        holes = ~mask & np.roll(mask, 1) & np.roll(mask, -1)
        joined[holes] = True
    if joined.all():
        return [np.arange(n, dtype=int)]
    starts = np.flatnonzero(joined & ~np.roll(joined, 1))
    clusters = []
    for start in starts:
        members = []
        k = int(start)
        while joined[k]:
            members.append(k)
            k = (k + 1) % n
        clusters.append(np.array(members, dtype=int))
    # No data leakage: score from reference differences only, not live scan.
    clusters.sort(key=lambda a: (-int(mask[a].sum()), -len(a), int(a[0])))
    return clusters


def best_informative_region(ref_a: np.ndarray, ref_b: np.ndarray,
                            distinction_threshold_m: float = 0.15,
                            min_distinct: int = 3,
                            context_beams: int = 2):
    """Select most informative contiguous reference region (no scan peeking).

    Returns (context_mask, distinct_count, angular_span_in_beams).
    Context includes nearby beams, which can show intact wall/door geometry.
    The raw full-scan likelihood is *not* changed by this selection.
    """
    a, b = np.asarray(ref_a, float), np.asarray(ref_b, float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError('Expected two 1-D reference scans of equal length')
    finite = np.isfinite(a) & np.isfinite(b)
    delta = np.zeros(len(a))
    delta[finite] = np.abs(a[finite] - b[finite])
    mask = (np.isfinite(a) ^ np.isfinite(b)) | (finite & (delta > distinction_threshold_m))
    # Silence invalid inf-inf arithmetic by calculating only finite entries.
    clusters = informative_clusters(mask)
    if not clusters or int(mask[clusters[0]].sum()) < min_distinct:
        return np.zeros(len(a), bool), 0, 0
    selected = clusters[0]
    result = np.zeros(len(a), dtype=bool)
    margin = max(0, int(context_beams))
    for offset in range(-margin, len(selected) + margin):
        result[(int(selected[0]) + offset) % len(a)] = True
    return result, int(np.count_nonzero(mask & result)), len(selected)


@dataclass
class ComparisonResult:
    baseline_mass: np.ndarray
    ssol_mass: np.ndarray
    # LIVE display: the newest scan with brief exponential smoothing.
    baseline_live_mass: np.ndarray
    ssol_live_mass: np.ndarray
    # Raw single-scan, tempered two-hypothesis scores before smoothing.
    baseline_scan_mass: np.ndarray
    ssol_scan_mass: np.ndarray
    distinct_beams: int
    distinct_a_like: int
    distinct_b_like: int
    distinct_other: int
    baseline_loglik: np.ndarray
    ssol_loglik: np.ndarray
    occlusion_probability_a: float
    occluded_beam_probability_a: np.ndarray
    n_shorter_than_a: int
    update_index: int
    first_commit_baseline: Optional[tuple[int, int]]
    first_commit_ssol: Optional[tuple[int, int]]
    # Reference-selected local region: SECONDARY, explicitly diagnostic only.
    focus_mask: np.ndarray
    focus_n_distinct: int
    focus_span_beams: int
    focus_a_like: int
    focus_b_like: int
    focus_other: int
    focus_baseline_live_mass: np.ndarray
    focus_ssol_live_mass: np.ndarray
    focus_baseline_loglik: np.ndarray
    focus_ssol_loglik: np.ndarray


class TwoReferenceExperiment:
    """Two fixed scene hypotheses, equal priors, identical scan sequence.

    Designed to isolate observation-model effects with a stationary robot.
    This is NOT Monte Carlo Localization, odometry integration, or a physical
    'Twin Wings' map. References approximate the ideal map raycast distances.
    """
    def __init__(self, n_beams: int = 60, tau: float = 0.95,
                 likelihood_scale: float = 1.0,
                 live_likelihood_scale: float = 0.35,
                 live_smoothing_alpha: float = 0.75,
                 distinction_threshold_m: float = 0.15,
                 focus_enabled: bool = True,
                 focus_min_distinct_beams: int = 3,
                 focus_context_beams: int = 2):
        if n_beams not in (60, 120):
            raise ValueError("n_beams must be 60 or 120 to match planned study")
        if not 0.5 < tau < 1.0 or not 0 < likelihood_scale <= 1.0:
            raise ValueError("Require 0.5 < tau < 1 and 0 < likelihood_scale <= 1")
        if not 0 < live_likelihood_scale <= 5:
            raise ValueError('live_likelihood_scale must be in (0,5]')
        if not 0 < live_smoothing_alpha <= 1:
            raise ValueError('live_smoothing_alpha must be in (0,1]')
        if not 0 < distinction_threshold_m < 12:
            raise ValueError('distinction_threshold_m must be in (0,12)')
        if focus_min_distinct_beams < 2 or focus_context_beams < 0:
            raise ValueError('Invalid focus-region settings')
        self.focus_enabled = bool(focus_enabled)
        self.focus_min_distinct_beams = int(focus_min_distinct_beams)
        self.focus_context_beams = int(focus_context_beams)
        self.live_likelihood_scale = live_likelihood_scale
        self.live_smoothing_alpha = live_smoothing_alpha
        self.distinction_threshold_m = distinction_threshold_m
        self.n_beams = n_beams
        self.tau = tau
        self.likelihood_scale = likelihood_scale
        self.baseline = BeamMixture()
        self.ssol = SSOL()
        self.references: Optional[np.ndarray] = None
        self.ref_ready = [False, False]
        self._refresh_focus()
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
        self._refresh_focus()
        self.reset()

    def ready(self) -> bool:
        return self.references is not None and all(self.ref_ready)

    def clear_references(self):
        """Start a completely new A/B setup; do not mix old B with new A."""
        self.references = None
        self.ref_ready = [False, False]
        self._refresh_focus()
        self.reset()

    def distinct_mask(self) -> np.ndarray:
        if not self.ready():
            return np.zeros(self.n_beams, dtype=bool)
        a, b = self.references
        fa, fb = np.isfinite(a), np.isfinite(b)
        return (fa ^ fb) | (fa & fb & (np.abs(np.where(fa, a, 0) - np.where(fb, b, 0))
                                             > self.distinction_threshold_m))

    def _refresh_focus(self):
        self.focus_mask = np.zeros(self.n_beams, dtype=bool)
        self.focus_n_distinct = 0
        self.focus_span_beams = 0
        self.focus_refs = None
        if not self.focus_enabled or not self.ready():
            return
        sel, n_diff, span = best_informative_region(
            self.references[0], self.references[1],
            distinction_threshold_m=self.distinction_threshold_m,
            min_distinct=self.focus_min_distinct_beams,
            context_beams=self.focus_context_beams)
        self.focus_mask = sel
        self.focus_n_distinct = n_diff
        self.focus_span_beams = span
        if n_diff:
            # SECONDARY controlled counterfactual: both hypotheses are made
            # identical outside the reference-selected region. Their in-region
            # reference values and the actual measured scan remain unchanged.
            self.focus_refs = self.references.copy()
            self.focus_refs[1, ~sel] = self.focus_refs[0, ~sel]

    def reset(self):
        self.log_masses = {"baseline": np.log(np.array([0.5, 0.5])),
                           "ssol": np.log(np.array([0.5, 0.5]))}
        self.first_commit = {"baseline": None, "ssol": None}
        self.live_masses = {"baseline": np.array([0.5, 0.5]),
                            "ssol": np.array([0.5, 0.5])}
        self.focus_live_masses = {'baseline': np.array([0.5, 0.5]),
                                  'ssol': np.array([0.5, 0.5])}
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
        # Explain why a partly blocked doorway can distinguish the hypotheses.
        # These are simple template-matching diagnostics ONLY (not SSOL labels,
        # ground-truth blocked rays, or an extra factor in either likelihood).
        dmask = self.distinct_mask()
        n_distinct = int(np.count_nonzero(dmask))
        ra, rb = self.references
        comparable = dmask & np.isfinite(z) & np.isfinite(ra) & np.isfinite(rb)
        # Avoid invalid floating-point operations on no-return nan/+inf rays.
        ea = np.full(self.n_beams, np.inf, dtype=float)
        eb = np.full(self.n_beams, np.inf, dtype=float)
        ea[comparable] = np.abs(z[comparable] - ra[comparable])
        eb[comparable] = np.abs(z[comparable] - rb[comparable])
        a_like = comparable & (ea < 0.12) & (ea + 0.03 < eb)
        b_like = comparable & (eb < 0.12) & (eb + 0.03 < ea)
        n_a_like = int(np.count_nonzero(a_like))
        n_b_like = int(np.count_nonzero(b_like))
        n_other = n_distinct - n_a_like - n_b_like
        scan_masses = {}
        for name, ll in (("baseline", ll_baseline), ("ssol", ll_ssol)):
            # A scan-level display is deliberately NOT multiplied into historical
            # belief. Normalizing evidence by distinguishing beams prevents an
            # overly-sharp 60-beam likelihood product from immediately saturating
            # the display. This is a tempered MODEL PREFERENCE, not calibrated P.
            if n_distinct == 0:
                single_scan = np.array([0.5, 0.5])
            else:
                single_scan = _normalized(ll * (self.live_likelihood_scale / n_distinct))
            scan_masses[name] = single_scan
            alpha = self.live_smoothing_alpha
            self.live_masses[name] = alpha * single_scan + (1.0 - alpha) * self.live_masses[name]
            self.live_masses[name] /= self.live_masses[name].sum()
            # Preserve the original unmodified cumulative update for research.

            self.log_masses[name] += self.likelihood_scale * ll
            self.log_masses[name] -= np.logaddexp.reduce(self.log_masses[name])
            p = _normalized(self.log_masses[name])
            if self.first_commit[name] is None and float(p.max()) >= self.tau:
                self.first_commit[name] = (int(np.argmax(p)), self.step_number)
        focus_ll_baseline = np.zeros(2, dtype=float)
        focus_ll_ssol = np.zeros(2, dtype=float)
        f_a_like = f_b_like = 0
        if self.focus_refs is not None:
            # Exactly the same two unchanged likelihood classes as the whole
            # scan, with only the alternative reference equalized outside ROI.
            focus_ll_baseline = self.baseline.log_likelihood(z, self.focus_refs)
            focus_ll_ssol = self.ssol.log_likelihood(z, self.focus_refs)
            f_a_like = int(np.count_nonzero(a_like & self.focus_mask))
            f_b_like = int(np.count_nonzero(b_like & self.focus_mask))
            for name, ll in (('baseline', focus_ll_baseline), ('ssol', focus_ll_ssol)):
                local = _normalized(ll * (self.live_likelihood_scale / self.focus_n_distinct))
                alpha = self.live_smoothing_alpha
                self.focus_live_masses[name] = (alpha * local
                                                + (1-alpha) * self.focus_live_masses[name])
                self.focus_live_masses[name] /= self.focus_live_masses[name].sum()
        occlusion_beams, occlusion_any = self.ssol.occlusion_posterior(z, self.references[0:1])
        count = int(np.count_nonzero(np.isfinite(z) & np.isfinite(self.references[0]) &
                                     (z < self.references[0] - 0.1)))
        return ComparisonResult(
            baseline_mass=_normalized(self.log_masses["baseline"]).copy(),
            ssol_mass=_normalized(self.log_masses["ssol"]).copy(),
            baseline_live_mass=self.live_masses['baseline'].copy(),
            ssol_live_mass=self.live_masses['ssol'].copy(),
            baseline_scan_mass=scan_masses['baseline'].copy(),
            ssol_scan_mass=scan_masses['ssol'].copy(),
            distinct_beams=n_distinct,
            distinct_a_like=n_a_like,
            distinct_b_like=n_b_like,
            distinct_other=n_other,
            baseline_loglik=ll_baseline.copy(), ssol_loglik=ll_ssol.copy(),
            occlusion_probability_a=float(occlusion_any[0]),
            occluded_beam_probability_a=occlusion_beams[0].copy(),
            n_shorter_than_a=count, update_index=self.step_number,
            first_commit_baseline=self.first_commit["baseline"],
            first_commit_ssol=self.first_commit["ssol"],
            focus_mask=self.focus_mask.copy(),
            focus_n_distinct=self.focus_n_distinct,
            focus_span_beams=self.focus_span_beams,
            focus_a_like=f_a_like, focus_b_like=f_b_like,
            focus_other=self.focus_n_distinct-f_a_like-f_b_like,
            focus_baseline_live_mass=self.focus_live_masses['baseline'].copy(),
            focus_ssol_live_mass=self.focus_live_masses['ssol'].copy(),
            focus_baseline_loglik=focus_ll_baseline.copy(),
            focus_ssol_loglik=focus_ll_ssol.copy())

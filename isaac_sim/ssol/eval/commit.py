"""Commit rule and episode-level metrics (proposal Sec. III-B, V-D).

Evaluation-only: consumes filter mass traces plus the evaluation ground truth (true half per scan). Nothing here
feeds back into localization.

Commit rule: the filter commits at the first scan whose leading map-half mode mass strictly exceeds tau_c (checked after
the update/resampling of that scan), within cap_s of the first scan. Correct iff the committed half contains the
true pose at that scan; otherwise wrong. No commit within the cap -> abstain.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WC, CR, AB = "wrong", "correct", "abstain"


@dataclass(frozen=True)
class Outcome:
    result: str
    t_commit: float  # seconds from the first scan; nan when abstaining
    capped_t: float  # min(t_commit, cap)
    mode: int  # committed mode or -1


def true_mode_from_gt(rev_pose_mid: np.ndarray) -> np.ndarray:
    """Map halves: mode 0 = x < 0 (wing A), mode 1 = x >= 0."""
    return (np.asarray(rev_pose_mid)[:, 0] >= 0).astype(int)


def commit(t: np.ndarray, mass: np.ndarray, true_mode: np.ndarray, tau: float, cap_s: float = 60.0) -> Outcome:
    t = np.asarray(t, float)
    rel = t - t[0]
    lead = mass.max(axis=1)
    hit = np.flatnonzero((lead > tau) & (rel <= cap_s))
    if hit.size == 0:
        return Outcome(AB, float("nan"), cap_s, -1)
    r = int(hit[0])
    m = int(np.argmax(mass[r]))
    return Outcome(CR if m == int(true_mode[r]) else WC, float(rel[r]), min(float(rel[r]), cap_s), m)


def first_crossing_tables(t, mass, true_mode, taus, cap_s=60.0):
    """Outcome per tau for one episode (vectorized over the tau grid)."""
    return [commit(t, mass, true_mode, float(tau), cap_s) for tau in taus]


def rates(outcomes) -> dict:
    n = len(outcomes)
    k_wc = sum(o.result == WC for o in outcomes)
    k_cr = sum(o.result == CR for o in outcomes)
    return {"n": n, "n_wc": k_wc, "n_cr": k_cr, "n_abstain": n - k_wc - k_cr, "wc": k_wc / n if n else np.nan,
            "cr": k_cr / n if n else np.nan, "capped_t_mean": float(np.mean([o.capped_t for o in outcomes])) if n else np.nan}


def risk_coverage(per_episode_outcomes_by_tau) -> tuple[np.ndarray, np.ndarray]:
    """per_episode_outcomes_by_tau[tau_index] = list of outcomes over episodes. Returns (CR, WC) arrays (Fig. 5)."""
    cr = np.array([rates(o)["cr"] for o in per_episode_outcomes_by_tau])
    wc = np.array([rates(o)["wc"] for o in per_episode_outcomes_by_tau])
    return cr, wc


def area_under_rc(cr: np.ndarray, wc: np.ndarray) -> float:
    """Area under the WC-vs-CR curve [50]; the curve is closed at (0, 0). Lower is better.
    Points are sorted by coverage; ties in CR keep the lowest WC (the attainable frontier at that coverage)."""
    pts = {}
    for c, w in zip(np.r_[0.0, cr], np.r_[0.0, wc]):
        pts[c] = min(w, pts.get(c, np.inf))
    xs = np.array(sorted(pts))
    ys = np.array([pts[x] for x in xs])
    return float(np.sum(np.diff(xs) * 0.5 * (ys[1:] + ys[:-1])))


def matched_threshold(taus, cr_ref: float, cr_k: np.ndarray, wc_k: np.ndarray) -> int:
    """Index of the comparator threshold whose dev CR is closest to SSOL's dev CR; ties -> lower comparator WC
    (then the higher tau, the more conservative). Never uses test data."""
    d = np.abs(np.asarray(cr_k) - cr_ref)
    best = np.flatnonzero(np.isclose(d, d.min(), atol=1e-12))
    best = best[np.isclose(np.asarray(wc_k)[best], np.min(np.asarray(wc_k)[best]), atol=1e-12)]
    return int(best[np.argmax(np.asarray(taus)[best])])


def calibration_pairs(t, mass, true_mode, tau, cap_s=60.0):
    """(leading-mode mass, leading mode contains the true pose) over every scan before commitment."""
    o = commit(t, mass, true_mode, tau, cap_s)
    rel = np.asarray(t) - t[0]
    end = len(t) if o.result == AB else int(np.searchsorted(rel, o.t_commit))
    sel = slice(0, end)
    lead = mass[sel].max(axis=1)
    ok = np.argmax(mass[sel], axis=1) == np.asarray(true_mode)[sel]
    return lead, ok

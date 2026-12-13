"""SSOL scan likelihood, optimized log-domain evaluation (proposal Eq. 5, Sec. IV-C).

    L_SSOL(z_B | x) = sum_mu pi_B(mu) prod_{b in mu} g_b(z_b | x) prod_{b not in mu} f_b(z_b | x)

log L = sum_b log f_b + logsumexp_mu [ log pi_B(mu) + sum_{b in mu} (log g_b - log f_b) ].
Each non-empty mask is a contiguous circular run of the bearing-sorted beams, so its inner sum is a
difference of prefix sums: cost O(|B| + |M_B|) per particle. Exponent 1 (no tempering).
``log_likelihood_max`` replaces the sum by a maximum (comparator arm 10).
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from ssol.likelihoods.sector_prior import MaskSet


def _mask_terms(log_f: np.ndarray, log_g: np.ndarray, masks: MaskSet) -> tuple[np.ndarray, np.ndarray]:
    """(sum_b log f_b (N,), per-mask terms log pi + run sums (N, M))."""
    d = (log_g - log_f)[..., masks.order]  # (N, B) in bearing order
    P = np.concatenate([np.zeros(d.shape[:-1] + (1,)), np.cumsum(np.concatenate([d, d], axis=-1), axis=-1)], axis=-1)
    runs = P[..., masks.start + masks.length] - P[..., masks.start]  # empty mask: length 0 -> 0
    return log_f.sum(axis=-1), runs + masks.log_pi


def log_likelihood(log_f: np.ndarray, log_g: np.ndarray, masks: MaskSet) -> np.ndarray:
    """log L_SSOL for each particle. log_f, log_g: (N, B) in selected-beam order."""
    base, terms = _mask_terms(log_f, log_g, masks)
    return base + logsumexp(terms, axis=-1)


def log_likelihood_max(log_f: np.ndarray, log_g: np.ndarray, masks: MaskSet) -> np.ndarray:
    """Comparator arm 10: maximum-likelihood sector with the same masks, prior and emissions."""
    base, terms = _mask_terms(log_f, log_g, masks)
    return base + terms.max(axis=-1)


def posterior_masks(log_f: np.ndarray, log_g: np.ndarray, masks: MaskSet) -> np.ndarray:
    """Posterior over masks given the scan, per particle (N, M) (diagnostics)."""
    _, terms = _mask_terms(log_f, log_g, masks)
    return np.exp(terms - logsumexp(terms, axis=-1, keepdims=True))

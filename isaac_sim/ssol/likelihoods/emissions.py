"""Per-beam emission distributions on the alphabet A (proposal Sec. IV-A, Eqs. 3-4).

For a ray-cast (expected) range r = r_b(x):
  h(.|r)  discretized hit mass around r plus no-return mass:
          h(k) = (1 - nu) * [Phi((e_{k+1} - r)/sigma) - Phi((e_k - r)/sigma)] / Z,  Z = 1 - Phi((near - r)/sigma)
          h(none) = nu + (1 - nu) * [1 - Phi((far - r)/sigma)] / Z
          (Gaussian mass beyond ``far`` is a no-return; mass below ``near`` is renormalised away.)
          r = inf (no surface within range) gives h(none) = 1.
  u       uniform on A.
  t(.|r)  exponential short-return mass (rate lam) on the bins strictly below the bin containing r,
          normalised over those bins; t = u if there are none (r in the first bin).
  f = (1 - eps) h + eps u,   g = (1 - eta) t + eta u.        (Eqs. 3, 4)
Every distribution sums to one over A (tested exhaustively).

Only the probabilities of the OBSERVED symbols are needed by the filter: ``log_f_g`` evaluates
log f_b(z_b | x) and log g_b(z_b | x) for arrays of expected ranges (N, B) and observed symbols (B,).
``full_distributions`` returns whole distributions (for tests and the brute-force reference).
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy.special import ndtr

from ssol.likelihoods.alphabet import Alphabet


@dataclasses.dataclass(frozen=True)
class EmissionParams:
    sigma_hit: float = 0.05  # m, hit spread (fitted on development data)
    nu: float = 0.03  # no-return mass inside h (dropouts)
    lam_short: float = 1.0  # 1/m, short-return rate
    eps: float = 0.05  # random mass in f (Eq. 3)
    eta: float = 0.05  # random mass in g (Eq. 4)


def _prep(r: np.ndarray, A: Alphabet, sigma: float) -> np.ndarray:
    r = np.asarray(r, float)
    return np.where(np.isfinite(r), r, A.far + 50.0 * sigma)  # far beyond range -> all mass to "none"


def hit_probs(r, sym, A: Alphabet, p: EmissionParams) -> np.ndarray:
    """h(sym | r) elementwise (broadcast r and sym)."""
    r = _prep(r, A, p.sigma_hit)
    sym = np.asarray(sym)
    e = A.edges
    s = p.sigma_hit
    z = 1.0 - ndtr((A.near - r) / s)
    k = np.clip(sym, 0, A.n_bins - 1)
    in_bin = ndtr((e[k + 1] - r) / s) - ndtr((e[k] - r) / s)
    none = p.nu + (1.0 - p.nu) * (1.0 - ndtr((A.far - r) / s)) / z
    return np.where(sym == A.none, none, (1.0 - p.nu) * in_bin / z)


def short_probs(r, sym, A: Alphabet, p: EmissionParams) -> np.ndarray:
    """t(sym | r) elementwise."""
    r = _prep(r, A, p.sigma_hit)
    sym = np.asarray(sym)
    e = A.edges
    kr = np.floor((r - A.near) / A.width).astype(np.int64)  # bin containing r (may be < 0 or >= n_bins)
    kr = np.clip(kr, 0, A.n_bins)  # number of bins strictly below r's bin
    lam = p.lam_short
    k = np.clip(sym, 0, A.n_bins - 1)
    mass = np.exp(-lam * (e[k] - A.near)) - np.exp(-lam * (e[k + 1] - A.near))
    ztot = 1.0 - np.exp(-lam * (e[kr] - A.near))
    below = (sym != A.none) & (sym < kr)
    val = np.where(below, mass / np.where(ztot > 0, ztot, 1.0), 0.0)
    return np.where(kr == 0, 1.0 / A.size, val)


def log_f_g(r, sym, A: Alphabet, p: EmissionParams):
    """(log f, log g) for expected ranges r (..., B) and observed symbols sym (B,)."""
    u = 1.0 / A.size
    f = (1.0 - p.eps) * hit_probs(r, sym, A, p) + p.eps * u
    g = (1.0 - p.eta) * short_probs(r, sym, A, p) + p.eta * u
    return np.log(f), np.log(g)


def full_distributions(r: float, A: Alphabet, p: EmissionParams):
    """Whole distributions over A for one expected range: dict of h, u, t, f, g arrays (|A|,)."""
    sym = np.arange(A.size)
    h = hit_probs(np.full(A.size, r), sym, A, p)
    t = short_probs(np.full(A.size, r), sym, A, p)
    u = np.full(A.size, 1.0 / A.size)
    return {"h": h, "u": u, "t": t, "f": (1 - p.eps) * h + p.eps * u, "g": (1 - p.eta) * t + p.eta * u}


__all__ = ["EmissionParams", "hit_probs", "short_probs", "log_f_g", "full_distributions"]

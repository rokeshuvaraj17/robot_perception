"""Scan-likelihood blocks: one class per arm, all with ``log_likelihood(expected (N, B), z (B,), particles)``.
Everything else (beams, motion, initialization, particle count, resampling, commit rule) is shared.

Arm 0  SSOL (Eq. 5).
Arm 1  Independent beam mixture [3]: p_b = w_hit h_b + w_short t_b + w_rand u, product over beams.
Arm 2  Independent classes with SSOL's emissions and SSOL's marginal occupancy [7]:
       p_b = (1 - q_b) f_b + q_b g_b, q_b = sum of pi_B over masks containing b (nothing shared).
Arm 4  Two-state chain over bearing-ordered beams with the same f_b, g_b (forward algorithm) [27].
Arm 10 Maximum-likelihood sector: the same masks, prior and emissions; max instead of sum.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy.special import logsumexp

from ssol.likelihoods.alphabet import Alphabet
from ssol.likelihoods.emissions import EmissionParams, hit_probs, log_f_g, short_probs
from ssol.likelihoods.sector_prior import MaskSet, SectorPrior, build_masks
from ssol.likelihoods import ssol as ssol_lik


class SSOL:
    arm = 0
    name = "ssol"

    def __init__(self, bearings_deg, alphabet: Alphabet, emis: EmissionParams, prior: SectorPrior):
        self.A, self.p, self.prior = alphabet, emis, prior
        self.masks: MaskSet = build_masks(bearings_deg, prior)

    def log_likelihood(self, expected, z, particles=None):
        lf, lg = log_f_g(expected, self.A.quantize(z), self.A, self.p)
        return ssol_lik.log_likelihood(lf, lg, self.masks)


class MLSector(SSOL):
    arm = 10
    name = "ml_sector"

    def log_likelihood(self, expected, z, particles=None):
        lf, lg = log_f_g(expected, self.A.quantize(z), self.A, self.p)
        return ssol_lik.log_likelihood_max(lf, lg, self.masks)


class IndependentClasses(SSOL):
    """Arm 2: per-beam two-class mixture with SSOL's f_b, g_b and SSOL's marginal occlusion probability."""

    arm = 2
    name = "indep_classes"

    def __init__(self, bearings_deg, alphabet, emis, prior):
        super().__init__(bearings_deg, alphabet, emis, prior)
        self.q = self.masks.marginal_occlusion()  # (B,) in selected-beam order

    def log_likelihood(self, expected, z, particles=None):
        lf, lg = log_f_g(expected, self.A.quantize(z), self.A, self.p)
        return np.logaddexp(np.log1p(-self.q) + lf, np.log(self.q) + lg).sum(axis=-1)


@dataclasses.dataclass(frozen=True)
class ChainParams:
    p_enter: float = 0.02  # P(occluded | previous beam clean)
    p_stay: float = 0.6  # P(occluded | previous beam occluded)


class TwoStateChain(SSOL):
    """Arm 4: hidden clean/occluded state along the bearing-ordered beams (open chain starting at the first
    beam with the stationary distribution), same f_b, g_b; exact forward algorithm in the log domain."""

    arm = 4
    name = "chain"

    def __init__(self, bearings_deg, alphabet, emis, prior, chain: ChainParams = ChainParams()):
        super().__init__(bearings_deg, alphabet, emis, prior)
        self.c = chain
        a, s = chain.p_enter, chain.p_stay
        self.logT = np.log(np.array([[1 - a, a], [1 - s, s]]))
        pi1 = a / (a + 1 - s)
        self.log_init = np.log(np.array([1 - pi1, pi1]))

    def log_likelihood(self, expected, z, particles=None):
        lf, lg = log_f_g(expected, self.A.quantize(z), self.A, self.p)
        o = self.masks.order
        e = np.stack([lf[..., o], lg[..., o]], axis=-1)  # (N, B, 2)
        alpha = self.log_init + e[:, 0]
        for b in range(1, e.shape[1]):
            alpha = logsumexp(alpha[:, :, None] + self.logT[None], axis=1) + e[:, b]
        return logsumexp(alpha, axis=-1)


@dataclasses.dataclass(frozen=True)
class MixtureParams:
    w_hit: float = 0.85
    w_short: float = 0.10
    w_rand: float = 0.05


class IndependentMixture:
    """Arm 1: the classic per-beam mixture of hit, short and random terms [3], [10] on the same alphabet
    (the no-return symbol is handled inside h exactly as for SSOL, so only the coupling differs)."""

    arm = 1
    name = "indep_mixture"

    def __init__(self, bearings_deg, alphabet: Alphabet, emis: EmissionParams, mix: MixtureParams = MixtureParams()):
        self.A, self.p, self.m = alphabet, emis, mix

    def log_likelihood(self, expected, z, particles=None):
        sym = self.A.quantize(z)
        h = hit_probs(expected, sym, self.A, self.p)
        t = short_probs(expected, sym, self.A, self.p)
        pb = self.m.w_hit * h + self.m.w_short * t + self.m.w_rand / self.A.size
        return np.log(pb).sum(axis=-1)

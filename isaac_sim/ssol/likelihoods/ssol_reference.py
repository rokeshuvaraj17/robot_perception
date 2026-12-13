"""Brute-force SSOL reference: sums over EVERY sector of the full angular grid, no pushforward, no
prefix sums, no mask bookkeeping. Independent of ``sector_prior.build_masks`` and ``ssol._mask_terms`` so it
checks both. Slow (n_cells * l_max terms per particle); for tests only.

    L(z | x) = rho * prod_b f_b + sum_{s, l} pi(s, l) prod_{b in sector(s, l)} g_b prod_{b not in it} f_b
"""

from __future__ import annotations

import numpy as np

from ssol.likelihoods.sector_prior import SectorPrior, beam_cells


def log_likelihood_reference(log_f: np.ndarray, log_g: np.ndarray, bearings_deg: np.ndarray,
                             prior: SectorPrior) -> np.ndarray:
    log_f = np.atleast_2d(log_f)
    log_g = np.atleast_2d(log_g)
    cells = beam_cells(bearings_deg, prior.n_cells)
    probs = prior.sector_probs()
    out = np.empty(log_f.shape[0])
    for i in range(log_f.shape[0]):
        terms = [np.log(prior.rho) + log_f[i].sum()]
        for s in range(prior.n_cells):
            for li in range(prior.l_max):
                inside = ((cells - s) % prior.n_cells) <= li
                terms.append(np.log(probs[s, li]) + np.where(inside, log_g[i], log_f[i]).sum())
        t = np.array(terms)
        m = t.max()
        out[i] = m + np.log(np.exp(t - m).sum())
    return out

"""Sector prior and unique-mask pushforward (proposal Sec. IV-A).

Sector grid: ``n_cells`` equal cells around the sensor (wraparound; default 1 deg = 360 cells),
in the SENSOR frame, so the prior is pose-independent. A sector is (start cell, length l) covering cells
start ... start + l - 1 (mod n_cells), 1 <= l <= l_max (the 30 deg cap), or the empty sector.
Prior: pi(empty) = rho; otherwise start uniform and l truncated-geometric,
    q(l) = (1 - p) ** (l - 1) * p / Z,   l = 1 .. l_max,   Z = 1 - (1 - p) ** l_max.
(p is the per-cell termination probability; the "decay" (1 - p) is fitted on development data.)

A sector s induces the mask of selected beams whose bearing cell lies inside it. The pushforward
    pi_B(mu) = sum_{s : mask_B(s) = mu} pi(s)
is computed EXACTLY by enumerating all n_cells * l_max sectors. Because beams are sorted by bearing, every
non-empty mask is a contiguous circular run of the sorted beams, stored as (start index, run length);
the enumeration verifies this. A sector containing no selected beam pushes its mass onto the empty mask.
"""

from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class SectorPrior:
    rho: float = 0.5  # empty-sector mass
    p_len: float = 0.15  # truncated-geometric termination probability per cell
    n_cells: int = 360
    l_max: int = 30  # cells (30 deg at 1 deg cells)

    def length_pmf(self) -> np.ndarray:
        l = np.arange(1, self.l_max + 1)
        q = (1.0 - self.p_len) ** (l - 1) * self.p_len
        return q / q.sum()

    def sector_probs(self) -> np.ndarray:
        """(n_cells, l_max) prior mass of each non-empty sector; with rho they sum to one."""
        return np.tile((1.0 - self.rho) / self.n_cells * self.length_pmf(), (self.n_cells, 1))


@dataclasses.dataclass(frozen=True)
class MaskSet:
    """Unique masks on the selected beams. Index 0 is the empty mask."""

    order: np.ndarray  # (B,) indices of the selected beams sorted by bearing (CCW)
    start: np.ndarray  # (M,) run start position in ``order`` (unused for the empty mask)
    length: np.ndarray  # (M,) run length in beams; 0 for the empty mask
    log_pi: np.ndarray  # (M,) log pushforward prior
    n_beams: int

    @property
    def n_masks(self) -> int:
        return len(self.length)

    def members(self, m: int) -> np.ndarray:
        """Indices (into the selected-beam array) of the beams in mask m."""
        pos = (self.start[m] + np.arange(self.length[m])) % self.n_beams
        return self.order[pos]

    def marginal_occlusion(self) -> np.ndarray:
        """q_b = sum over masks containing beam b of pi_B (used by comparator arm 2)."""
        q = np.zeros(self.n_beams)
        pi = np.exp(self.log_pi)
        for m in range(1, self.n_masks):
            q[self.members(m)] += pi[m]
        return q


def beam_cells(bearings_deg: np.ndarray, n_cells: int) -> np.ndarray:
    """Sector-grid cell of each beam bearing (sensor frame, degrees)."""
    b = np.mod(np.asarray(bearings_deg, float), 360.0)
    return np.floor(b / (360.0 / n_cells) + 1e-9).astype(np.int64) % n_cells


def build_masks(bearings_deg: np.ndarray, prior: SectorPrior) -> MaskSet:
    """Exact pushforward of ``prior`` onto the masks of the selected beams with these bearings."""
    bearings_deg = np.asarray(bearings_deg, float)
    B = len(bearings_deg)
    cells = beam_cells(bearings_deg, prior.n_cells)
    if len(np.unique(cells)) != B:
        raise ValueError("two selected beams share a sector-grid cell")
    order = np.argsort(np.mod(bearings_deg, 360.0), kind="stable")
    pos_of_cell = -np.ones(prior.n_cells, np.int64)
    pos_of_cell[cells[order]] = np.arange(B)
    probs = prior.sector_probs()
    acc: dict[tuple[int, int], float] = {(0, 0): prior.rho}
    for s in range(prior.n_cells):
        for li in range(prior.l_max):
            covered = (s + np.arange(li + 1)) % prior.n_cells
            pos = pos_of_cell[covered]
            pos = pos[pos >= 0]
            if pos.size == 0:
                key = (0, 0)
            else:
                # Covered cells are contiguous and visited in CCW order, so positions form a circular run
                # starting at the first one encountered.
                run = (pos[0] + np.arange(pos.size)) % B
                if not np.array_equal(run, pos):
                    raise AssertionError("mask is not a contiguous run of sorted beams")
                key = (int(pos[0]), int(pos.size)) if pos.size < B else (0, B)  # the full run is one mask
            acc[key] = acc.get(key, 0.0) + probs[s, li]
    keys = [(0, 0)] + sorted(k for k in acc if k != (0, 0))
    start = np.array([k[0] for k in keys], np.int64)
    length = np.array([k[1] for k in keys], np.int64)
    pi = np.array([acc[k] for k in keys])
    return MaskSet(order=order, start=start, length=length, log_pi=np.log(pi), n_beams=B)


def select_beams(n_firings: int, n_select: int) -> np.ndarray:
    """Evenly spaced firing indices: k = 0, F/n, 2F/n, ... (same subset for every arm)."""
    if n_firings % n_select:
        raise ValueError("n_select must divide the number of firings")
    return np.arange(0, n_firings, n_firings // n_select)

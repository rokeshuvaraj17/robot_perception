"""Observation alphabet A (proposal Sec. IV-A): valid range bins plus the no-return symbol.

Bin k covers [near + k*w, near + (k+1)*w); the last valid bin ends at or beyond ``far``. A measured range
z (NaN = no return) maps to its bin index; NaN maps to the no-return symbol, index ``n_bins``.
Default bin width: 0.05 m.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np


@dataclasses.dataclass(frozen=True)
class Alphabet:
    near: float = 0.15
    far: float = 12.0
    width: float = 0.05

    @property
    def n_bins(self) -> int:
        return int(math.ceil((self.far - self.near) / self.width - 1e-9))

    @property
    def none(self) -> int:
        """Index of the no-return symbol."""
        return self.n_bins

    @property
    def size(self) -> int:
        """|A| = valid bins + the no-return symbol."""
        return self.n_bins + 1

    @property
    def edges(self) -> np.ndarray:
        """Bin edges (n_bins + 1,); the top edge is clipped to ``far``."""
        e = self.near + self.width * np.arange(self.n_bins + 1)
        e[-1] = min(e[-1], self.far)
        return e

    def quantize(self, z) -> np.ndarray:
        """Symbols (int) for ranges z; NaN, inf or values outside [near, far] are no-return."""
        z = np.asarray(z, float)
        valid = np.isfinite(z) & (z >= self.near) & (z <= self.far)
        k = np.floor((np.where(valid, z, self.near) - self.near) / self.width).astype(np.int64)
        k = np.clip(k, 0, self.n_bins - 1)
        return np.where(valid, k, self.none)

"""Convert one RTX generic-model-output revolution into a fixed-length firing array (pure numpy).

Firing k (0..F-1) is the k-th firing of the revolution: sensor-frame azimuth -k * 360/F deg (CW sweep),
time offset k * firing_period from the revolution timestamp. No-return firings (RTX range 0 with
skipDroppingInvalidPoints) become NaN, which the localization alphabet maps to the symbol "none".
"""

from __future__ import annotations

import numpy as np


class ScanFormatError(ValueError):
    pass


def firing_index(az_deg: np.ndarray, firings_per_rev: int) -> np.ndarray:
    step = 360.0 / firings_per_rev
    return np.round((-np.asarray(az_deg, float)) / step).astype(int) % firings_per_rev


def format_revolution(az_deg, range_m, tof_ns, firings_per_rev: int, firing_period_ns: float,
                      near: float, far: float, tol_ns: float = 2000.0) -> dict:
    """Return dict(range_m (F,) float with NaN = no return, tof_ns (F,) int64, az_deg (F,)).

    Raises ScanFormatError if the revolution is incomplete, has duplicate firings, or if time offsets
    are inconsistent with the firing index (spinning-scan timing check).
    """
    az = np.asarray(az_deg, float)
    r = np.asarray(range_m, float)
    tof = np.asarray(tof_ns, np.int64)
    if not (az.size == r.size == tof.size == firings_per_rev):
        raise ScanFormatError(f"expected {firings_per_rev} firings, got {az.size}")
    k = firing_index(az, firings_per_rev)
    if np.unique(k).size != firings_per_rev:
        raise ScanFormatError("duplicate firing azimuths")
    order = np.argsort(k)
    k, az, r, tof = k[order], az[order], r[order], tof[order]
    if np.max(np.abs(tof - k * firing_period_ns)) > tol_ns:
        raise ScanFormatError("time offsets inconsistent with firing order")
    rr = r.copy()
    rr[(r <= 0) | (r < near) | (r > far)] = np.nan
    return {"range_m": rr, "tof_ns": tof, "az_deg": az}

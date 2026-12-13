"""Localization-side loader for recorded episodes.

``load_sensor_episode`` is the ONLY entry point localization code may use to read a recording. It opens
files under ``<episode>/sensors/`` and the sensor hashes in ``record.json`` (provenance only), and it never
opens the ground-truth directory ``GT_DIR`` (evaluation and oracle diagnostics only). The
returned object carries no ground-truth fields.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np

SENSOR_DIR = "sensors"
GT_DIR = "eval_gt"
SENSOR_FILES = ("scans.npz", "odom.npz", "gyro.npz", "meta.json")


class RecordingError(RuntimeError):
    pass


@dataclasses.dataclass(frozen=True)
class SensorEpisode:
    episode_id: str
    map_yaml: str
    duration_s: float
    scan_stamp_s: np.ndarray  # (R,) episode time of firing 0
    scan_range_m: np.ndarray  # (R, F) float, NaN = no return
    scan_tof_s: np.ndarray  # (F,) firing time offsets within a revolution
    scan_az_deg: np.ndarray  # (F,) sensor-frame azimuths
    scan_gap_before: np.ndarray  # (R,) bool
    odom_t: np.ndarray
    odom_ticks_l: np.ndarray
    odom_ticks_r: np.ndarray
    gyro_t: np.ndarray
    gyro_wz: np.ndarray
    meta: dict  # sensors/meta.json (nominal parameters, frames, units)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sensor_episode(ep_dir: str | Path, verify_hashes: bool = True) -> SensorEpisode:
    ep_dir = Path(ep_dir).resolve()
    if GT_DIR in ep_dir.parts:
        raise RecordingError("refusing to load from an evaluation-only ground-truth directory")
    sens = ep_dir / SENSOR_DIR
    if verify_hashes:
        rec = json.loads((ep_dir / "record.json").read_text())
        if rec.get("status") != "complete":
            raise RecordingError(f"{ep_dir.name}: recording status is {rec.get('status')!r}")
        hashes = rec["files_sha256"]
        for name in SENSOR_FILES:
            key = f"{SENSOR_DIR}/{name}"
            if key not in hashes or _sha256(sens / name) != hashes[key]:
                raise RecordingError(f"{ep_dir.name}: hash mismatch for {key}")
    meta = json.loads((sens / "meta.json").read_text())
    with np.load(sens / "scans.npz") as s, np.load(sens / "odom.npz") as o, np.load(sens / "gyro.npz") as g:
        return SensorEpisode(
            episode_id=meta["episode_id"], map_yaml=meta["map_yaml"], duration_s=float(meta["duration_s"]),
            scan_stamp_s=s["stamp_s"], scan_range_m=s["range_m"].astype(float), scan_tof_s=s["tof_s"],
            scan_az_deg=s["az_deg"], scan_gap_before=s["gap_before"], odom_t=o["t"], odom_ticks_l=o["ticks_l"],
            odom_ticks_r=o["ticks_r"], gyro_t=g["t"], gyro_wz=g["wz"], meta=meta)

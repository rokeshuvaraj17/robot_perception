"""On-disk episode format (writer side; pure numpy). Reader for localization: ssol.data.recording.

Layout of ``<episode_dir>``: ``sensors/{scans,odom,gyro}.npz`` + ``sensors/meta.json``;
``eval_gt/gt.npz`` + ``eval_gt/meta.json`` (evaluation only); ``record.json`` with SHA-256 of every file.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_episode(out: str | Path, scans: dict, odom: dict, gyro: dict, sensor_meta: dict, gt: dict, gt_meta: dict,
                  record: dict) -> dict:
    """Write one episode; returns the record (with status, format_version and files_sha256 added)."""
    out = Path(out)
    sens, gtd = out / "sensors", out / "eval_gt"
    sens.mkdir(parents=True, exist_ok=True)
    gtd.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(sens / "scans.npz", **scans)
    np.savez_compressed(sens / "odom.npz", **odom)
    np.savez_compressed(sens / "gyro.npz", **gyro)
    (sens / "meta.json").write_text(json.dumps({"format_version": FORMAT_VERSION, **sensor_meta}, indent=1))
    np.savez_compressed(gtd / "gt.npz", **gt)
    (gtd / "meta.json").write_text(json.dumps(gt_meta, indent=1))
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "record.json")
    rec = {"format_version": FORMAT_VERSION, **record,
           "files_sha256": {str(p.relative_to(out)): sha256(p) for p in files}}
    (out / "record.json").write_text(json.dumps(rec, indent=1))
    return rec

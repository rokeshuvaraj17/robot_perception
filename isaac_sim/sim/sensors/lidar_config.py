"""A1-like LiDAR configuration -> RTX OmniLidar attributes (pure; see configs/lidar/rplidar_a1_like.yaml)."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_lidar_config(path: str | Path = ROOT / "configs/lidar/rplidar_a1_like.yaml") -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    if int(cfg["scan_rate_hz"]) != cfg["scan_rate_hz"]:
        raise ValueError("RTX scanRateBaseHz is an unsigned integer in this Isaac build")
    return cfg


def firing_period_s(cfg: dict) -> float:
    return 1.0 / (cfg["scan_rate_hz"] * cfg["firings_per_rev"])


def firing_azimuths_deg(cfg: dict):
    """Sensor-frame azimuth of firing k (CW sweep starting at 0): 0, -1, -2, ..., wrapped to (-180, 180]."""
    import numpy as np

    step = 360.0 / cfg["firings_per_rev"]
    a = -np.arange(cfg["firings_per_rev"]) * step
    return (a + 180.0) % 360.0 - 180.0 + np.where(((a + 180.0) % 360.0) == 0, 360.0, 0.0)


def lidar_attributes(cfg: dict, noise: bool = True) -> dict:
    hz, nf = int(cfg["scan_rate_hz"]), int(cfg["firings_per_rev"])
    return {
        "omni:sensor:Core:scanType": "ROTARY",
        "omni:sensor:Core:rotationDirection": cfg.get("rotation", "CW"),
        "omni:sensor:Core:scanRateBaseHz": hz,
        "omni:sensor:Core:patternFiringRateHz": hz * nf,
        "omni:sensor:Core:numberOfEmitters": 1,
        "omni:sensor:Core:numberOfChannels": 1,
        "omni:sensor:Core:maxReturns": 1,
        "omni:sensor:Core:nearRangeM": float(cfg["near_range_m"]),
        "omni:sensor:Core:farRangeM": float(cfg["far_range_m"]),
        "omni:sensor:Core:minReflectionRangeM": float(cfg["far_range_m"]),
        "omni:sensor:Core:rangeAccuracyM": float(cfg["range_noise_std_m"]) if noise else 0.0,
        "omni:sensor:Core:azimuthErrorStd": float(cfg["azimuth_noise_std_deg"]) if noise else 0.0,
        "omni:sensor:Core:elevationErrorStd": 0.0,
        "omni:sensor:Core:skipDroppingInvalidPoints": bool(cfg["keep_no_return"]),
        "omni:sensor:Core:emitterState:s001:azimuthDeg": [0.0],
        "omni:sensor:Core:emitterState:s001:elevationDeg": [0.0],
        "omni:sensor:Core:emitterState:s001:fireTimeNs": [0],
        "omni:sensor:Core:emitterState:s001:channelId": [1],
    }

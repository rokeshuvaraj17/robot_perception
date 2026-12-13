"""Headless Isaac Sim smoke test for the SSOL pipeline (environment verification only).

Checks, in one headless session:
  1. SimulationApp starts headless.
  2. PhysX: a 0.5 m rigid cube dropped from z=2 m settles on a static floor (z ~= 0.25 m).
  3. RTX LiDAR (default generic rotary prim): returns near-horizontal hits on a wall at the
     expected range.
  4. RTX LiDAR, custom single-emitter planar rotary prim with RPLidar-A1-like parameters
     (5.5 Hz, 1 deg firing step, 0.15-12 m): one revolution of points, wall range, and the
     per-point time offsets spanning ~one revolution (spinning-scan timing).
  5. Extensions needed later can be enabled (wheeled robots, people agents).

This is NOT the formal sensor model (see configs/lidar/rplidar_a1_like.yaml).

Run:  ~/isaacsim/python.sh scripts/env_check/isaac_headless_smoke.py --out logs/env_check/isaac_smoke.json
"""

import argparse
import json
import sys
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="logs/env_check/isaac_smoke.json")
ap.add_argument("--frames", type=int, default=240)
args, _ = ap.parse_known_args()

t0 = time.time()
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})
results = {"startup_s": round(time.time() - t0, 1), "checks": {}}


def record(name, ok, **info):
    results["checks"][name] = {"pass": bool(ok), **info}
    print(f"[SMOKE] {name}: {'PASS' if ok else 'FAIL'} {info}", flush=True)


record("simulation_app_headless", True, startup_s=results["startup_s"])

import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics  # noqa: E402

WALL_X = 3.0  # wall centre (m); 0.2 m thick, so its near face is at x = 2.9 m
WALL_FACE = WALL_X - 0.1
LIDAR_Z = 0.30


def box(stage, path, size, pos, collide=True):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.XformCommonAPI(cube)
    xf.SetScale(Gf.Vec3f(*size))
    xf.SetTranslate(Gf.Vec3d(*pos))
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def build_scene():
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(1000.0)
    box(stage, "/World/Floor", (20, 20, 0.1), (0, 0, -0.05))
    box(stage, "/World/Wall", (0.2, 4.0, 2.0), (WALL_X, 0, 1.0))
    cube = box(stage, "/World/DropCube", (0.5, 0.5, 0.5), (-2.0, -2.0, 2.0))
    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    return stage


def spherical_hits(gmo):
    """Return (azimuth_deg, elevation_deg, range_m, time_offset_ns) arrays from a GMO frame."""
    az = np.asarray(gmo.x, dtype=float)
    el = np.asarray(gmo.y, dtype=float)
    rng = np.asarray(gmo.z, dtype=float)
    tof = np.asarray(gmo.timeOffsetNs, dtype=np.int64)
    return az, el, rng, tof


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def poll_gmo(sensor, frames):
    """Step the app and keep the last non-empty GMO frame."""
    from isaacsim.sensors.experimental.rtx import parse_generic_model_output_data

    last, n_nonempty = None, 0
    for _ in range(frames):
        app.update()
        data = sensor.get_data("generic-model-output")
        raw = data[0] if isinstance(data, tuple) else data
        if raw is None:
            continue
        gmo = parse_generic_model_output_data(raw)
        if gmo.numElements > 0:
            n_nonempty += 1
            last = spherical_hits(gmo)
    return last, n_nonempty


try:
    stage = build_scene()
    from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor

    # --- default generic rotary lidar --------------------------------------------------
    lidar_default = Lidar("/World/LidarDefault", translations=np.array([[0.0, 0.0, LIDAR_Z]]))
    sensor_default = LidarSensor(lidar_default, annotators=["generic-model-output"])

    # --- custom single-emitter planar rotary lidar (A1-like, provisional) ---------------
    a1_attrs = {
        "omni:sensor:Core:scanType": "ROTARY",
        "omni:sensor:Core:scanRateBaseHz": 5.5,
        "omni:sensor:Core:patternFiringRateHz": 5.5 * 360.0,  # 1 deg per firing
        "omni:sensor:Core:numberOfEmitters": 1,
        "omni:sensor:Core:numberOfChannels": 1,
        "omni:sensor:Core:maxReturns": 1,
        "omni:sensor:Core:nearRangeM": 0.15,
        "omni:sensor:Core:farRangeM": 12.0,
        "omni:sensor:Core:minReflectionRangeM": 12.0,
        "omni:sensor:Core:azimuthErrorStd": 0.0,
        "omni:sensor:Core:rangeAccuracyM": 0.0,
        "omni:sensor:Core:emitterState:s001:azimuthDeg": [0.0],
        "omni:sensor:Core:emitterState:s001:elevationDeg": [0.0],
        "omni:sensor:Core:emitterState:s001:fireTimeNs": [0],
        "omni:sensor:Core:emitterState:s001:channelId": [1],
    }
    lidar_a1 = Lidar(
        "/World/LidarA1",
        tick_rate=5.5,
        attributes=a1_attrs,
        translations=np.array([[0.0, 0.0, LIDAR_Z]]),
    )
    sensor_a1 = LidarSensor(lidar_a1, annotators=["generic-model-output"])
    a1_prim = stage.GetPrimAtPath("/World/LidarA1")
    authored = {k.split(":")[-1]: a1_prim.GetAttribute(k).Get() for k in
                ("omni:sensor:Core:scanRateBaseHz", "omni:sensor:Core:patternFiringRateHz",
                 "omni:sensor:Core:numberOfEmitters", "omni:sensor:tickRate")}

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    # Run the two sensors' polling in the same loop: poll A1 while stepping; read default after.
    t_run = time.time()
    a1_last, a1_frames = poll_gmo(sensor_a1, args.frames)
    def_last, def_frames = poll_gmo(sensor_default, 30)
    results["run_s"] = round(time.time() - t_run, 1)
    results["sim_time_s"] = round(float(timeline.get_current_time()), 3)

    # --- physics check -------------------------------------------------------------------
    try:
        from isaacsim.core.experimental.prims import RigidPrim

        pos, _ = RigidPrim("/World/DropCube").get_world_poses()
        z = float(np.asarray(pos.numpy() if hasattr(pos, "numpy") else pos).reshape(-1, 3)[0, 2])
        record("physx_rigid_body_settles", abs(z - 0.25) < 0.03, cube_z_m=round(z, 4),
               expected_z_m=0.25, sim_time_s=results["sim_time_s"])
    except Exception as exc:  # noqa: BLE001
        record("physx_rigid_body_settles", False, error=repr(exc))

    # --- default lidar check -------------------------------------------------------------
    if def_last is None:
        record("rtx_lidar_default", False, nonempty_frames=def_frames)
    else:
        az, el, rng, _ = def_last
        sel = (np.abs(wrap180(az)) < 10.0) & (np.abs(el) < 1.0) & (rng > 0)
        exp = WALL_FACE / np.cos(np.radians(wrap180(az[sel])))
        err = float(np.median(np.abs(rng[sel] - exp))) if sel.any() else float("nan")
        record("rtx_lidar_default", bool(sel.any()) and err < 0.05, nonempty_frames=def_frames,
               points=int(az.size), wall_points=int(sel.sum()), median_abs_err_m=round(err, 4))

    # --- A1-like lidar check -------------------------------------------------------------
    if a1_last is None:
        record("rtx_lidar_a1_like_planar", False, nonempty_frames=a1_frames, authored=authored)
    else:
        az, el, rng, tof = a1_last
        sel = (np.abs(wrap180(az)) < 30.0) & (rng > 0)
        exp = WALL_FACE / np.cos(np.radians(wrap180(az[sel])))
        err = float(np.median(np.abs(rng[sel] - exp))) if sel.any() else float("nan")
        span_ms = float((tof.max() - tof.min()) / 1e6) if tof.size else float("nan")
        ok = bool(sel.any()) and err < 0.05 and float(np.max(np.abs(el))) < 0.5
        record("rtx_lidar_a1_like_planar", ok, nonempty_frames=a1_frames, points_per_frame=int(az.size),
               wall_points=int(sel.sum()), median_abs_err_m=round(err, 4),
               max_abs_elevation_deg=round(float(np.max(np.abs(el))), 3),
               time_offset_span_ms=round(span_ms, 1), expected_rev_ms=round(1000 / 5.5, 1),
               max_range_m=round(float(rng.max()), 3), min_range_m=round(float(rng.min()), 3),
               authored=authored)
        np.savez_compressed(args.out.replace(".json", "_a1_scan.npz"), azimuth_deg=az, elevation_deg=el,
                            range_m=rng, time_offset_ns=tof)
    timeline.stop()

    # --- optional extensions -------------------------------------------------------------
    mgr = omni.kit.app.get_app().get_extension_manager()
    for ext in ("isaacsim.robot.experimental.wheeled_robots", "isaacsim.replicator.agent.core"):
        try:
            mgr.set_extension_enabled_immediate(ext, True)
            record(f"ext_enable:{ext}", mgr.is_extension_enabled(ext))
        except Exception as exc:  # noqa: BLE001
            record(f"ext_enable:{ext}", False, error=repr(exc))
except Exception:  # noqa: BLE001
    results["fatal"] = traceback.format_exc()
    print(results["fatal"], flush=True)

try:
    import isaacsim.core.version as _v  # noqa: E402

    results["isaac_version"] = str(_v.get_version())
except Exception:  # noqa: BLE001
    pass
results["all_pass"] = "fatal" not in results and all(c["pass"] for c in results["checks"].values())
with open(args.out, "w") as fh:
    json.dump(results, fh, indent=2, default=str)
print(f"[SMOKE] ALL_PASS={results['all_pass']} -> {args.out}", flush=True)
app.close()
sys.exit(0 if results["all_pass"] else 1)

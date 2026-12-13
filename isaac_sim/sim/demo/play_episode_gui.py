"""Isaac Sim GUI replay of a recorded episode, for screen-recording demonstrations (visualization only).

Opens the episode's S1 scene in the Isaac Sim window, drives the robot and the occluder along their manifest
paths in real time, and draws the LiDAR returns that were RECORDED in Isaac Sim for that episode (cyan: all 360
firings; yellow, larger: the 60 beams the filter uses). The cue doorway of the true wing is outlined in red.
The RTX LiDAR is not re-rendered (that runs ~8x slower than real time); the points shown are the recorded data.

    ~/isaacsim/python.sh sim/demo/play_episode_gui.py                                  # default stress episode
    ~/isaacsim/python.sh sim/demo/play_episode_gui.py --manifest manifests/s1_phase0.json \
        --episode s1p0_dev_t03_box_d015 --camera top --speed 1.0 --loop

Keys: close the window to quit. Use any screen recorder (e.g. OBS, or GNOME's Ctrl+Shift+Alt+R).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default=str(ROOT / "manifests/s1_stress.json"))
ap.add_argument("--episode", default="s1st_stress_t01_box_d030")
ap.add_argument("--recordings", default=str(ROOT / "data/recordings"))
ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1.0 = real time)")
ap.add_argument("--camera", choices=["top", "persp"], default="top")
ap.add_argument("--loop", action="store_true")
ap.add_argument("--hold-start", type=float, default=2.0, help="seconds to hold the start pose before playing")
ap.add_argument("--headless-test", type=int, default=0, help="(dev) run N frames headless and exit")
ap.add_argument("--screenshot", default="", help="(dev) save a viewport capture at the end of --headless-test")
args, _ = ap.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": bool(args.headless_test), "width": 1920, "height": 1080})

import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.util.debug_draw", True)
from isaacsim.util.debug_draw import _debug_draw  # noqa: E402

from sim.recording.manifest import cue_rect_wing_a  # noqa: E402
from sim.robot.diff_drive import build_trajectory, load_robot_config  # noqa: E402
from sim.scenes import occluders as occ  # noqa: E402

COLORS = {"person": (0.95, 0.55, 0.15), "chair": (0.25, 0.45, 0.85), "box": (0.6, 0.42, 0.25)}


def main():
    man = json.loads(Path(args.manifest).read_text())
    ep = next((e for e in man["episodes"] if e["episode_id"] == args.episode), None)
    if ep is None:
        raise SystemExit(f"episode {args.episode} not in {args.manifest}")
    ts_spec = next(t for t in man["trajectories"] if t["traj_id"] == ep["traj_id"])
    rcfg = load_robot_config()
    traj = build_trajectory(ts_spec["start_pose"], [tuple(s) for s in ts_spec["segments_world"]], rcfg,
                            duration=ep["duration_s"])
    o = ep["occluder"]
    occluder = occ.Occluder(o["kind"], occ.KinematicPath(np.array(o["waypoints"]), speed=o["speed_mps"],
                                                         dwell=o["dwell_s"]))
    rec_dir = Path(args.recordings) / man["manifest"] / ep["episode_id"] / "sensors"
    scans = np.load(rec_dir / "scans.npz") if (rec_dir / "scans.npz").exists() else None
    if scans is None:
        print(f"[DEMO] no recording at {rec_dir}; showing motion only", flush=True)
    meta = json.loads((rec_dir / "meta.json").read_text()) if scans is not None else None
    mount_z = float(meta["frames"]["lidar_mount_xyz_m"][2]) if meta else 0.2

    # ---- stage --------------------------------------------------------------------------------
    ctx = omni.usd.get_context()
    if not ctx.open_stage(str(ROOT / ep["scene_usd"])):
        raise SystemExit(f"cannot open {ep['scene_usd']}")
    for _ in range(10):
        app.update()
    stage = ctx.get_stage()
    # robot: bright green chassis + heading nose (visual only)
    UsdGeom.Xform.Define(stage, "/World/DemoRobot")
    body = UsdGeom.Cylinder.Define(stage, "/World/DemoRobot/chassis")
    body.CreateRadiusAttr(rcfg["footprint_radius_m"])
    body.CreateHeightAttr(0.12)
    body.CreateAxisAttr("Z")
    UsdGeom.XformCommonAPI(body).SetTranslate(Gf.Vec3d(0, 0, 0.07))
    body.CreateDisplayColorAttr([Gf.Vec3f(0.1, 0.75, 0.25)])
    nose = UsdGeom.Cube.Define(stage, "/World/DemoRobot/nose")
    nose.CreateSizeAttr(1.0)
    nx = UsdGeom.XformCommonAPI(nose)
    nx.SetTranslate(Gf.Vec3d(rcfg["footprint_radius_m"], 0, 0.14))
    nx.SetScale(Gf.Vec3f(0.12, 0.05, 0.05))
    nose.CreateDisplayColorAttr([Gf.Vec3f(0.1, 0.4, 0.1)])
    lid = UsdGeom.Cylinder.Define(stage, "/World/DemoRobot/lidar")
    lid.CreateRadiusAttr(0.035)
    lid.CreateHeightAttr(0.06)
    lid.CreateAxisAttr("Z")
    UsdGeom.XformCommonAPI(lid).SetTranslate(Gf.Vec3d(0, 0, mount_z))
    lid.CreateDisplayColorAttr([Gf.Vec3f(0.1, 0.1, 0.1)])
    robot_xf = UsdGeom.XformCommonAPI(stage.GetPrimAtPath("/World/DemoRobot"))
    # occluder from the same primitives as the recorder
    root = "/World/DemoOccluder"
    UsdGeom.Xform.Define(stage, root)
    for p in occ.prims_for(o["kind"]):
        h = p.z1 - p.z0
        path = f"{root}/{p.name}"
        if isinstance(p, occ.Cyl):
            g = UsdGeom.Cylinder.Define(stage, path)
            g.CreateRadiusAttr(p.r)
            g.CreateHeightAttr(h)
            g.CreateAxisAttr("Z")
            UsdGeom.XformCommonAPI(g).SetTranslate(Gf.Vec3d(p.cx, p.cy, p.z0 + h / 2))
        else:
            g = UsdGeom.Cube.Define(stage, path)
            g.CreateSizeAttr(1.0)
            xf = UsdGeom.XformCommonAPI(g)
            xf.SetTranslate(Gf.Vec3d(p.cx, p.cy, p.z0 + h / 2))
            xf.SetScale(Gf.Vec3f(p.sx, p.sy, h))
        g.CreateDisplayColorAttr([Gf.Vec3f(*COLORS[o["kind"]])])
    occ_xf = UsdGeom.XformCommonAPI(stage.GetPrimAtPath(root))

    # ---- camera over the true wing --------------------------------------------------------------
    cx = -7.0 if ep["true_wing"] == "A" else 7.0
    cam = UsdGeom.Camera.Define(stage, "/World/DemoCam")
    cam.CreateFocalLengthAttr(18.0)
    cxf = UsdGeom.XformCommonAPI(cam)
    if args.camera == "top":
        cxf.SetTranslate(Gf.Vec3d(cx, 0.0, 17.0))
        cxf.SetRotate(Gf.Vec3f(0.0, 0.0, 0.0 if ep["true_wing"] == "A" else 180.0))
    else:
        tilt = 32.0
        h = 15.0
        if ep["true_wing"] == "A":
            cxf.SetTranslate(Gf.Vec3d(cx, -h * math.tan(math.radians(tilt)) + 0.5, h))
            cxf.SetRotate(Gf.Vec3f(tilt, 0.0, 0.0))
        else:
            cxf.SetTranslate(Gf.Vec3d(cx, h * math.tan(math.radians(tilt)) - 0.5, h))
            cxf.SetRotate(Gf.Vec3f(tilt, 0.0, 180.0))
    try:
        from omni.kit.viewport.utility import get_active_viewport

        vp = get_active_viewport()
        if vp is not None:
            vp.camera_path = "/World/DemoCam"
    except Exception as exc:  # noqa: BLE001
        print(f"[DEMO] could not switch the viewport camera ({exc}); select /World/DemoCam manually", flush=True)

    draw = _debug_draw.acquire_debug_draw_interface()
    rect = cue_rect_wing_a()
    if ep["true_wing"] == "B":
        rect = (-rect[2], -rect[3], -rect[0], -rect[1])
    x0, y0, x1, y1 = rect[0] - 0.25, rect[1] - 0.25, rect[2] + 0.25, rect[3] + 0.25  # padded for visibility
    corners = [(x0, y0, 1.3), (x1, y0, 1.3), (x1, y1, 1.3), (x0, y1, 1.3)]

    def draw_static():
        draw.clear_lines()
        draw.draw_lines(corners, corners[1:] + corners[:1], [(1.0, 0.1, 0.1, 1.0)] * 4, [8.0] * 4)

    print(f"[DEMO] {ep['episode_id']}: {ep['category']}, Delta = {ep['delta_m']} m, true wing {ep['true_wing']}; "
          f"recorded scans: {'yes' if scans is not None else 'no'}", flush=True)
    sel = np.arange(0, 360, 6)
    duration = float(ep["duration_s"])
    t0 = time.time()
    last_rev = -1
    frames = 0
    while app.is_running():
        te = (time.time() - t0) * args.speed - args.hold_start
        if te > duration + 1.0:
            if args.loop:
                t0 = time.time()
                last_rev = -1
                continue
            te = duration
        tc = min(max(te, 0.0), duration)
        pose = traj.pose_at(np.array([tc]))[0]
        robot_xf.SetTranslate(Gf.Vec3d(float(pose[0]), float(pose[1]), 0.0))
        robot_xf.SetRotate(Gf.Vec3f(0.0, 0.0, float(math.degrees(pose[2]))))
        op, prims = occluder.pose_and_prims(tc)
        occ_xf.SetTranslate(Gf.Vec3d(float(op[0]), float(op[1]), 0.0))
        occ_xf.SetRotate(Gf.Vec3f(0.0, 0.0, float(math.degrees(op[2]))))
        if o["kind"] == "person":
            for p in prims:
                if p.name.startswith("leg"):
                    UsdGeom.XformCommonAPI(stage.GetPrimAtPath(f"{root}/{p.name}")).SetTranslate(
                        Gf.Vec3d(p.cx, p.cy, p.z0 + (p.z1 - p.z0) / 2))
        if scans is not None and te >= 0:
            r = int(np.searchsorted(scans["stamp_s"], tc, side="right") - 1)
            if 0 <= r < len(scans["stamp_s"]) and r != last_rev:
                last_rev = r
                rp = traj.pose_at(np.array([scans["stamp_s"][r] + 0.1]))[0]
                rng = scans["range_m"][r]
                ang = rp[2] + np.radians(scans["az_deg"])
                ok = ~np.isnan(rng)
                pts = [(float(rp[0] + d * math.cos(a)), float(rp[1] + d * math.sin(a)), mount_z)
                       for d, a in zip(rng[ok], ang[ok])]
                big = [(float(rp[0] + rng[k] * math.cos(ang[k])), float(rp[1] + rng[k] * math.sin(ang[k])), mount_z + 0.01)
                       for k in sel if ok[k]]
                draw.clear_points()
                draw.draw_points(pts, [(0.2, 0.85, 1.0, 1.0)] * len(pts), [6.0] * len(pts))
                draw.draw_points(big, [(1.0, 0.9, 0.1, 1.0)] * len(big), [14.0] * len(big))
                draw.draw_points([(float(rp[0]), float(rp[1]), 0.3)], [(0.1, 1.0, 0.3, 1.0)], [34.0])
        if frames % 120 == 0:
            draw_static()
        app.update()
        frames += 1
        if args.headless_test and frames >= args.headless_test:
            if args.screenshot:
                from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

                capture_viewport_to_file(get_active_viewport(), args.screenshot)
                for _ in range(30):
                    app.update()
            break
    print(f"[DEMO] done ({frames} frames)", flush=True)


try:
    main()
finally:
    app.close()

"""Validate the authored S1 USD against the shared layout and occluder geometry, and render views.

In Isaac Sim (headless), for each scene:
  1. Check customLayerData (geometry hash, Delta, mode) against the layout rebuilt from code.
  2. PhysX ray casts at scan height from random free poses vs the exact 2D ray cast of the layout.
  3. Reference the occluder assets at test poses and compare PhysX hits on them with the exact
     scan-height ray cast of sim/scenes/occluders.py.
  4. Render a top-down orthographic view and a perspective view of doorway D with a person in it.

Run:
  ~/isaacsim/python.sh sim/scenes/validate_twin_wings_usd.py --out logs/scene/usd_validation.json --figdir figures/scene
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "logs/scene/usd_validation.json"))
ap.add_argument("--figdir", default=str(ROOT / "figures/scene"))
ap.add_argument("--modes", nargs="+", default=["jamb_shift"])
ap.add_argument("--poses", type=int, default=40)
ap.add_argument("--no-render", action="store_true")
args, _ = ap.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": 1600, "height": 900})

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402

from sim.scenes import occluders as occ  # noqa: E402
from sim.scenes.export_map import map_stem  # noqa: E402
from sim.scenes.twin_wings_layout import DELTA_LEVELS, build_layout  # noqa: E402

TOL_WALL = 2e-3  # m; box colliders are exact
TOL_OCC = 6e-3  # m; PhysX cylinder colliders may be slightly approximated
RES = {"checks": {}, "scenes": {}}


def record(name, ok, **info):
    RES["checks"][name] = {"pass": bool(ok), **info}
    print(f"[VALIDATE] {name}: {'PASS' if ok else 'FAIL'} {info}", flush=True)


def step(n=3):
    for _ in range(n):
        app.update()


def physx_scan(origin_xy, angles, z, max_range=12.0):
    from omni.physx import get_physx_scene_query_interface

    sqi = get_physx_scene_query_interface()
    out = np.full(len(angles), np.inf)
    paths = [None] * len(angles)
    for i, a in enumerate(angles):
        h = sqi.raycast_closest((float(origin_xy[0]), float(origin_xy[1]), float(z)),
                                (math.cos(a), math.sin(a), 0.0), max_range)
        if h["hit"]:
            out[i] = h["distance"]
            paths[i] = h.get("collision") or h.get("rigidBody")
    return out, paths


def free_poses(L, n, rng):
    pts = []
    while len(pts) < n:
        p = np.array([rng.uniform(-10.9, 10.9), rng.uniform(-3.9, 3.9)])
        if L.is_free(p[None])[0] and L.raycast(p, np.linspace(0, 2 * np.pi, 24, endpoint=False)).min() > 0.25:
            pts.append(p)
    return np.array(pts)


def place_occluder(stage, kind, name, pose):
    path = f"/World/Occluders/{name}"
    xf = UsdGeom.Xform.Define(stage, path)
    xf.GetPrim().GetReferences().AddReference(str(ROOT / "assets/occluders" / f"{kind}.usda"))
    api = UsdGeom.XformCommonAPI(xf)
    api.SetTranslate(Gf.Vec3d(float(pose[0]), float(pose[1]), 0.0))
    api.SetRotate(Gf.Vec3f(0.0, 0.0, float(math.degrees(pose[2]))))
    return path


def render_views(stage, figdir: Path, tag: str, L):
    import omni.replicator.core as rep
    from PIL import Image

    figdir.mkdir(parents=True, exist_ok=True)
    # Orthographic top-down camera.
    cam = UsdGeom.Camera.Define(stage, "/World/Cams/top")
    cam.CreateProjectionAttr("orthographic")
    bx0, by0, bx1, by1 = L.bounds
    w = (bx1 - bx0) + 1.0
    cam.CreateHorizontalApertureAttr(w * 10.0)  # orthographic aperture in tenths of a scene unit
    cam.CreateVerticalApertureAttr(w * 10.0 * 900 / 1600)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 100.0))
    UsdGeom.XformCommonAPI(cam).SetTranslate(Gf.Vec3d(0.0, 0.0, 30.0))
    # Perspective view looking at doorway D in wing A from the hall.
    pcam = UsdGeom.Camera.Define(stage, "/World/Cams/door")
    pcam.CreateFocalLengthAttr(14.0)
    pcam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100.0))
    dcx = 0.5 * (L.door_a[0] + L.door_a[2])
    eye = Gf.Vec3d(dcx + 1.5, -2.6, 1.7)
    target = Gf.Vec3d(dcx, 1.6, 0.6)
    m = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse()
    UsdGeom.Xformable(pcam).AddTransformOp().Set(m)
    step(5)
    outs = {}
    for cname, res in (("top", (1600, 900)), ("door", (1280, 800))):
        rp = rep.create.render_product(f"/World/Cams/{cname}", res)
        ann = rep.AnnotatorRegistry.get_annotator("rgb")
        ann.attach(rp)
        data = None
        for _ in range(30):
            rep.orchestrator.step(rt_subframes=4, pause_timeline=False)
            data = ann.get_data()
            if data is not None and np.asarray(data).size and np.asarray(data)[..., :3].max() > 0:
                break
        arr = np.asarray(data)
        p = figdir / f"{tag}_{cname}.png"
        Image.fromarray(arr[..., :3].astype(np.uint8)).save(p)
        outs[cname] = str(p.relative_to(ROOT))
        ann.detach()
        rp.destroy()
    return outs


try:
    rng = np.random.default_rng(20261206)
    ctx = omni.usd.get_context()
    timeline = omni.timeline.get_timeline_interface()
    ang = np.radians(np.arange(0.0, 360.0, 2.0))
    for mode in args.modes:
        for d in DELTA_LEVELS:
            stem = map_stem(d, mode)
            L = build_layout(d, mode)
            ok_open = ctx.open_stage(str(ROOT / "assets/scenes" / f"{stem}.usda"))
            step(10)
            stage = ctx.get_stage()
            cld = dict(stage.GetRootLayer().customLayerData)
            record(f"{stem}:metadata", ok_open and cld.get("ssol:geometry_hash") == L.geometry_hash()
                   and abs(cld.get("ssol:delta_m", -1) - d) < 1e-9 and cld.get("ssol:cue_mode") == mode,
                   hash=cld.get("ssol:geometry_hash"))
            timeline.play()
            step(10)
            # --- walls ---------------------------------------------------------------------
            errs, mism = [], 0
            for p in free_poses(L, args.poses, rng):
                ref = L.raycast(p, ang)
                got, _ = physx_scan(p, ang, occ.SCAN_HEIGHT)
                fin = np.isfinite(ref)
                mism += int((fin != np.isfinite(got)).sum())
                both = fin & np.isfinite(got)
                errs.append(np.abs(ref[both] - got[both]))
            e = np.concatenate(errs)
            record(f"{stem}:walls_physx_vs_layout", mism == 0 and e.max() < TOL_WALL, rays=int(e.size),
                   max_abs_err_m=float(e.max()), median_abs_err_m=float(np.median(e)), finite_mismatch=mism)
            timeline.stop()
            # --- occluders (only once per mode, at Delta = 0.30) ------------------------------
            if d == DELTA_LEVELS[-1]:
                dcx = 0.5 * (L.door_a[0] + L.door_a[2])
                tests = [("person", (dcx, 1.25, -math.pi / 2)), ("chair", (-5.0, 0.0, 0.7)), ("box", (-7.0, -2.5, -0.4))]
                for i, (kind, pose) in enumerate(tests):
                    place_occluder(stage, kind, f"{kind}_{i}", pose)
                timeline.play()
                step(10)
                for kind, pose in tests:
                    for vx, vy in ((pose[0] + 1.6, pose[1] - 1.2), (pose[0] - 2.0, pose[1] + 0.3)):
                        if not L.is_free(np.array([[vx, vy]]))[0]:
                            continue
                        c = math.atan2(pose[1] - vy, pose[0] - vx)
                        a = c + np.radians(np.linspace(-20, 20, 401))
                        ref = np.minimum(occ.raycast_prims(occ.prims_for(kind), pose, (vx, vy), a), L.raycast((vx, vy), a))
                        got, _ = physx_scan((vx, vy), a, occ.SCAN_HEIGHT)
                        on = np.isfinite(occ.raycast_prims(occ.prims_for(kind), pose, (vx, vy), a))
                        # Compare away from silhouette edges (grazing rays are ill-conditioned).
                        interior = on & np.roll(on, 1) & np.roll(on, -1)
                        err = np.abs(ref[interior] - got[interior])
                        n_hit_physx = int((np.abs(got - ref) < TOL_OCC)[on].sum())
                        record(f"{stem}:{kind}_physx_vs_footprint@({vx:.1f},{vy:.1f})",
                               interior.sum() > 0 and err.max() < TOL_OCC, rays_on_occluder=int(on.sum()),
                               max_abs_err_m=float(err.max()) if err.size else None, agree=n_hit_physx)
                timeline.stop()
                if not args.no_render:
                    try:
                        RES["scenes"][stem] = {"renders": render_views(stage, Path(args.figdir), stem, L)}
                        record(f"{stem}:render", True, **RES["scenes"][stem]["renders"])
                    except Exception as exc:  # noqa: BLE001
                        record(f"{stem}:render", False, error=repr(exc))
                        traceback.print_exc()
except Exception:  # noqa: BLE001
    RES["fatal"] = traceback.format_exc()
    print(RES["fatal"], flush=True)

RES["all_pass"] = "fatal" not in RES and all(c["pass"] for c in RES["checks"].values())
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(RES, indent=1, default=str))
print(f"[VALIDATE] ALL_PASS={RES['all_pass']} -> {args.out}", flush=True)
app.close()
os._exit(0 if RES["all_pass"] else 1)

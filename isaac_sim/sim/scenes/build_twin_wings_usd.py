"""Author S1 Twin Wings USD stages (one per Delta level) and the occluder assets from the shared layout.

Run with Isaac Sim's Python (pxr comes from the Kit runtime):
  ~/isaacsim/python.sh sim/scenes/build_twin_wings_usd.py --out assets

Outputs:
  assets/scenes/s1_twin_wings_<mode>_d<DDD>.usda   floor, walls (static colliders), lights, empty /World/Occluders
  assets/occluders/{person,chair,box}.usda          primitives from sim/scenes/occluders.py (body frame)

Each scene stores its layout geometry hash, Delta and cue mode in customLayerData, so recordings can
verify that the USD they ran on matches the map they are localised against.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "assets"))
ap.add_argument("--modes", nargs="+", default=["jamb_shift"])
args, _ = ap.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402

from sim.scenes import occluders as occ  # noqa: E402
from sim.scenes.export_map import map_stem  # noqa: E402
from sim.scenes.twin_wings_layout import DELTA_LEVELS, WALL_H, build_layout  # noqa: E402

COLORS = {
    "wall": (0.72, 0.72, 0.70),
    "cue_wall": (0.85, 0.45, 0.20),  # walls adjacent to doorway D/D' (visual aid only)
    "floor": (0.35, 0.36, 0.38),
    "person": (0.95, 0.55, 0.15),
    "chair": (0.25, 0.45, 0.85),
    "box": (0.60, 0.42, 0.25),
}


def _material(stage, path, rgb):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _cube(stage, path, center, size, rgb, mat=None, collide=True):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    xf = UsdGeom.XformCommonAPI(c)
    xf.SetTranslate(Gf.Vec3d(*center))
    xf.SetScale(Gf.Vec3f(*size))
    c.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
    if mat is not None:
        UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    return c


def _cyl(stage, path, center, radius, height, rgb, mat=None, collide=True):
    c = UsdGeom.Cylinder.Define(stage, path)
    c.CreateRadiusAttr(radius)
    c.CreateHeightAttr(height)
    c.CreateAxisAttr("Z")
    UsdGeom.XformCommonAPI(c).SetTranslate(Gf.Vec3d(*center))
    c.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
    if mat is not None:
        UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    return c


def _new_stage(path: Path):
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    return stage


def author_prims(stage, root: str, prims, rgb, mat):
    """Author occluder primitives under ``root`` (body frame). Prim names match occluders.py."""
    UsdGeom.Xform.Define(stage, root)
    for p in prims:
        h = p.z1 - p.z0
        if isinstance(p, occ.Cyl):
            _cyl(stage, f"{root}/{p.name}", (p.cx, p.cy, p.z0 + h / 2), p.r, h, rgb, mat)
        else:
            _cube(stage, f"{root}/{p.name}", (p.cx, p.cy, p.z0 + h / 2), (p.sx, p.sy, h), rgb, mat)


def build_scene(delta: float, mode: str, out: Path) -> Path:
    L = build_layout(delta, mode)
    path = out / "scenes" / f"{map_stem(delta, mode)}.usda"
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = _new_stage(path)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    stage.GetRootLayer().customLayerData = {
        "ssol:scene": "S1_twin_wings",
        "ssol:delta_m": float(delta),
        "ssol:cue_mode": mode,
        "ssol:geometry_hash": L.geometry_hash(),
        "ssol:map_stem": map_stem(delta, mode),
        "ssol:generator": "sim/scenes/build_twin_wings_usd.py",
    }
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    mats = {k: _material(stage, f"/World/Looks/{k}", v) for k, v in COLORS.items()}
    bx0, by0, bx1, by1 = L.bounds
    _cube(stage, "/World/Floor", ((bx0 + bx1) / 2, (by0 + by1) / 2, -0.05), (bx1 - bx0 + 2, by1 - by0 + 2, 0.1),
          COLORS["floor"], mats["floor"])
    UsdGeom.Scope.Define(stage, "/World/Walls")
    for w in L.walls:
        (cx, cy), (sx, sy) = w.center, w.size
        key = "cue_wall" if "room_south" in w.name else "wall"
        _cube(stage, f"/World/Walls/{w.name}", (cx, cy, WALL_H / 2), (sx, sy, WALL_H), COLORS[key], mats[key])
    UsdLux.DomeLight.Define(stage, "/World/Lights/Dome").CreateIntensityAttr(250.0)
    d = UsdLux.DistantLight.Define(stage, "/World/Lights/Sun")
    d.CreateIntensityAttr(600.0)
    UsdGeom.XformCommonAPI(d).SetRotate(Gf.Vec3f(25.0, 15.0, 0.0))
    UsdGeom.Scope.Define(stage, "/World/Occluders")  # populated per episode
    stage.GetRootLayer().Save()
    return path


def build_occluder_assets(out: Path) -> list[Path]:
    paths = []
    for kind in occ.KINDS:
        path = out / "occluders" / f"{kind}.usda"
        path.parent.mkdir(parents=True, exist_ok=True)
        stage = _new_stage(path)
        root = UsdGeom.Xform.Define(stage, f"/{kind}")
        stage.SetDefaultPrim(root.GetPrim())
        mat = _material(stage, f"/{kind}/Looks/mat", COLORS[kind])
        author_prims(stage, f"/{kind}/geom", occ.prims_for(kind), COLORS[kind], mat)
        stage.GetRootLayer().customLayerData = {"ssol:occluder": kind, "ssol:source": "sim/scenes/occluders.py",
                                                "ssol:scan_height_m": occ.SCAN_HEIGHT}
        stage.GetRootLayer().Save()
        paths.append(path)
    return paths


try:
    out = Path(args.out)
    for mode in args.modes:
        for d in DELTA_LEVELS:
            print("[BUILD]", build_scene(d, mode, out), flush=True)
    for p in build_occluder_assets(out):
        print("[BUILD]", p, flush=True)
    code = 0
except Exception:  # noqa: BLE001
    import traceback

    traceback.print_exc()
    code = 1
app.close()
os._exit(code)

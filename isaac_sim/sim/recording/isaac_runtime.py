"""Isaac Sim runtime helpers shared by sensor validation and the episode recorder.

Must be imported after SimulationApp has started. Responsibilities:
  * deterministic fixed time stepping at ``render_hz`` (the timeline advances exactly 1/render_hz per update);
  * a kinematic robot (visual-only chassis + A1-like RTX LiDAR at the mount) posed every frame;
  * kinematic occluders (person legs follow the gait) posed every frame;
  * collection of complete LiDAR revolutions (deduplicated by revolution timestamp).
"""

from __future__ import annotations

import math
from pathlib import Path

import carb
import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, UsdGeom

from sim.recording.scan_format import format_revolution
from sim.scenes import occluders as occ
from sim.sensors.lidar_config import firing_period_s, lidar_attributes

ROOT = Path(__file__).resolve().parents[2]
ROBOT_PATH = "/World/Robot"
LIDAR_PATH = ROBOT_PATH + "/Lidar"


class IsaacScene:
    def __init__(self, app, scene_usd: str | Path, lidar_cfg: dict, robot_cfg: dict, render_hz: int = 60,
                 lidar_noise: bool = True, tick_rate_hz: float | None = None):
        self.app = app
        self.lidar_cfg = lidar_cfg
        self.robot_cfg = robot_cfg
        self.render_hz = int(render_hz)
        ctx = omni.usd.get_context()
        if not ctx.open_stage(str(scene_usd)):
            raise RuntimeError(f"cannot open {scene_usd}")
        for _ in range(5):
            app.update()
        self.stage = ctx.get_stage()
        self.scene_metadata = dict(self.stage.GetRootLayer().customLayerData)
        self.stage.SetTimeCodesPerSecond(self.render_hz)
        self.stage.SetStartTimeCode(0)
        self.stage.SetEndTimeCode(self.render_hz * 24 * 3600)
        s = carb.settings.get_settings()
        s.set("/app/player/useFixedTimeStepping", True)
        s.set("/app/runLoops/main/rateLimitEnabled", False)
        s.set("/app/runLoops/main/rateLimitFrequency", self.render_hz)
        # The RTX LiDAR renders the scene once per tick. Ticking at the render rate makes each frame render
        # only the firings of that frame (spinning-scan skew); ticking at the scan rate freezes the whole
        # revolution at one instant (found in sensor validation).
        self.tick_rate_hz = float(tick_rate_hz or self.render_hz)
        self._build_robot(lidar_noise)
        self.occluders: dict[str, tuple[str, str]] = {}
        self.timeline = omni.timeline.get_timeline_interface()
        self.timeline.set_looping(False)
        self._last_ts = None
        self._prev_ts = None
        self._rev_ns = int(round(1e9 / float(lidar_cfg["scan_rate_hz"])))
        if self.render_hz % int(lidar_cfg["scan_rate_hz"]):
            raise ValueError("render_hz must be a multiple of the scan rate")

    # ---- robot ------------------------------------------------------------------------------
    def _build_robot(self, noise: bool):
        from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor

        UsdGeom.Xform.Define(self.stage, ROBOT_PATH)
        body = UsdGeom.Cylinder.Define(self.stage, ROBOT_PATH + "/chassis")  # visual only, below scan plane
        body.CreateRadiusAttr(self.robot_cfg["footprint_radius_m"])
        body.CreateHeightAttr(0.10)
        body.CreateAxisAttr("Z")
        UsdGeom.XformCommonAPI(body).SetTranslate(Gf.Vec3d(0, 0, 0.06))
        body.CreateDisplayColorAttr([Gf.Vec3f(0.2, 0.2, 0.25)])
        mx, my, mz = self.lidar_cfg["mount_xyz_m"]
        yaw = self.lidar_cfg.get("mount_yaw_rad", 0.0)
        q = Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(yaw)).GetQuat()
        self.lidar = Lidar(LIDAR_PATH, tick_rate=self.tick_rate_hz,
                           attributes=lidar_attributes(self.lidar_cfg, noise=noise),
                           translations=np.array([[mx, my, mz]]),
                           orientations=np.array([[q.GetReal(), *q.GetImaginary()]]))
        self.sensor = LidarSensor(self.lidar, annotators=["generic-model-output"])
        self._robot_xf = UsdGeom.XformCommonAPI(self.stage.GetPrimAtPath(ROBOT_PATH))

    def set_robot_pose(self, pose):
        self._robot_xf.SetTranslate(Gf.Vec3d(float(pose[0]), float(pose[1]), 0.0))
        self._robot_xf.SetRotate(Gf.Vec3f(0.0, 0.0, float(math.degrees(pose[2]))))

    # ---- occluders --------------------------------------------------------------------------
    def add_occluder_prims(self, name: str, kind: str):
        """Author an occluder from occluders.py primitives, with per-primitive xforms so the legs can move."""
        root = f"/World/Occluders/{name}"
        UsdGeom.Xform.Define(self.stage, root)
        color = {"person": (0.95, 0.55, 0.15), "chair": (0.25, 0.45, 0.85), "box": (0.6, 0.42, 0.25)}[kind]
        for p in occ.prims_for(kind):
            h = p.z1 - p.z0
            path = f"{root}/{p.name}"
            if isinstance(p, occ.Cyl):
                g = UsdGeom.Cylinder.Define(self.stage, path)
                g.CreateRadiusAttr(p.r)
                g.CreateHeightAttr(h)
                g.CreateAxisAttr("Z")
                UsdGeom.XformCommonAPI(g).SetTranslate(Gf.Vec3d(p.cx, p.cy, p.z0 + h / 2))
            else:
                g = UsdGeom.Cube.Define(self.stage, path)
                g.CreateSizeAttr(1.0)
                xf = UsdGeom.XformCommonAPI(g)
                xf.SetTranslate(Gf.Vec3d(p.cx, p.cy, p.z0 + h / 2))
                xf.SetScale(Gf.Vec3f(p.sx, p.sy, h))
            g.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        self.occluders[name] = (kind, root)

    def set_occluder_state(self, name: str, pose, prims):
        kind, root = self.occluders[name]
        xf = UsdGeom.XformCommonAPI(self.stage.GetPrimAtPath(root))
        xf.SetTranslate(Gf.Vec3d(float(pose[0]), float(pose[1]), 0.0))
        xf.SetRotate(Gf.Vec3f(0.0, 0.0, float(math.degrees(pose[2]))))
        if kind == "person":  # legs move with the gait
            for p in prims:
                if p.name.startswith("leg"):
                    UsdGeom.XformCommonAPI(self.stage.GetPrimAtPath(f"{root}/{p.name}")).SetTranslate(
                        Gf.Vec3d(p.cx, p.cy, p.z0 + (p.z1 - p.z0) / 2))

    def hide_occluder(self, name: str):
        UsdGeom.Imageable(self.stage.GetPrimAtPath(self.occluders[name][1])).MakeInvisible()

    # ---- stepping ---------------------------------------------------------------------------
    def play(self):
        self.timeline.play()

    def stop(self):
        self.timeline.stop()

    def now(self) -> float:
        return float(self.timeline.get_current_time())

    def scene_time(self, extra_frames: float = 0.0) -> float:
        """Time for which the kinematic scene state must be set before the next update (latency-compensated)."""
        lat = float(self.lidar_cfg.get("render_latency_frames", 0))
        return self.now() + (lat + 0.5 + extra_frames) / self.render_hz

    def step(self):
        """Advance one render frame; return a formatted revolution dict if a NEW one completed, else None.

        Stepping goes through the Replicator orchestrator, which waits for the annotator output of every
        frame. Plain app.update() lost ~2% of slices / ~5-8% of revolutions in sensor validation.
        """
        import omni.replicator.core as rep
        from isaacsim.sensors.experimental.rtx import parse_generic_model_output_data

        rep.orchestrator.step(rt_subframes=1, pause_timeline=False)
        raw = self.sensor.get_data("generic-model-output")
        raw = raw[0] if isinstance(raw, tuple) else raw
        if raw is None:
            return None
        g = parse_generic_model_output_data(raw)
        if not g.numElements:
            return None
        ts = int(g.timestampNs)
        if ts == self._last_ts:
            return None
        self._last_ts = ts
        cfg = self.lidar_cfg
        rev = format_revolution(np.asarray(g.x, float), np.asarray(g.z, float), np.asarray(g.timeOffsetNs, np.int64),
                                int(cfg["firings_per_rev"]), firing_period_s(cfg) * 1e9,
                                float(cfg["near_range_m"]), float(cfg["far_range_m"]))
        rev["stamp_ns"] = ts
        rev["gap_before"] = (self._prev_ts is not None and ts - self._prev_ts != self._rev_ns)
        self._prev_ts = ts
        rev["frame_id"] = int(getattr(g, "frameId", -1))
        return rev


def isaac_version() -> str:
    try:
        import isaacsim.core.version as v

        return str(v.get_version())
    except Exception:  # noqa: BLE001
        return omni.kit.app.get_app().get_build_version()

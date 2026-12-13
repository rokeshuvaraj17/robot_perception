"""Phase 0 episode manifest for S1 Twin Wings. Pure numpy.

Structure
---------
* Test: 12 trajectories (6 per true wing) x 3 occluder categories = 36 primary episodes, Latin square
  Delta = levels[(j + c) mod 3]; each trajectory is a bootstrap cluster.
* Development: 20 episodes on 7 separate development trajectories, categories and Delta balanced.
* Trajectory = start pose + 2-4 random waypoints in the true wing's main hall (rest-to-rest, 60 s padded
  with waiting). Each path must give the cue a geometric line of sight for >= 1 s; the
  first-visibility time is recorded. Generated in wing-A coordinates; wing-B trajectories are mapped by
  the C2 rotation, so the two wings see statistically identical geometry except the cue.
* Occluder: category and kinematic path whose goal waypoints are drawn relative to the robot (bearing
  uniform, 1.2-4 m, line of sight), never consulting the cue. Between goals the occluder
  walks free-space routes (grid shortest path, string-pulled). Rejected only if it comes within 1 m of
  the robot's sensor or violates wall clearance. Neither robot nor occluders enter the side room,
  and doorway D is treated as closed for clearance (the same rule in both wings and at every Delta, so
  the jamb shift can never intersect a footprint). The legacy wing-uniform placement is kept for audits.
* Seeds: one master seed, spawned per trajectory / episode with numpy SeedSequence.

Run: scripts/venv_python.sh -m sim.recording.manifest --out manifests/s1_phase0.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from sim.robot.diff_drive import build_trajectory, load_robot_config
from sim.scenes import occluders as occ
from sim.scenes.twin_wings_layout import DELTA_LEVELS, ROOM_X1, ROOM_Y, build_layout, rot180_pose

MASTER_SEED = 20261206
EPISODE_S = 60.0
PLAN_MAX_S = 56.0
ROBOT_CLEAR = 0.35  # m wall clearance along robot paths
OCC_CLEAR = 0.30  # m wall clearance of occluder centres (footprint radius 0.25)
MIN_OCC_ROBOT = 1.0  # m, sensor-to-occluder-centre
CATEGORIES = ("person", "chair", "box")
SPEED = {"person": (0.6, 1.2), "chair": (0.2, 0.4), "box": (0.2, 0.4)}
DWELL_MAX = 10.0
N_TEST_TRAJ, N_DEV_TRAJ, N_DEV_EP = 12, 7, 20

# Geometry is always taken from the Delta = 0 layout in wing-A coordinates (identical in both wings
# except the cue); the cue box is used ONLY for the trajectory visibility requirement, never for
# occluder placement.
_L0 = build_layout(0.0)
_LCUE = build_layout(0.30)
_DIRS = np.linspace(0, 2 * np.pi, 24, endpoint=False)


def _clearance(p) -> float:
    return float(_L0.raycast(np.asarray(p, float), _DIRS).min())


# Doorway D (wing A), treated as a closed wall for clearance; the side room is never entered.
_DOOR_RECT = tuple(_L0.door_a)


def _rect_dist(p, r) -> float:
    dx = max(r[0] - p[0], 0.0, p[0] - r[2])
    dy = max(r[1] - p[1], 0.0, p[1] - r[3])
    return math.hypot(dx, dy)


def _in_wing_a_free(p, clear: float) -> bool:
    """Free with wall clearance in wing A's main hall: outside the side room and >= clear from doorway D
    (treated as closed)."""
    x, y = p
    if not (-11.0 < x < -3.0 and -4.0 < y < 4.0):
        return False
    if x < ROOM_X1 and y > ROOM_Y:
        return False
    if _rect_dist(p, _DOOR_RECT) < clear:
        return False
    return bool(_L0.is_free(np.array([[x, y]]))[0]) and _clearance(p) >= clear


def _segment_ok(a, b, clear: float) -> bool:
    n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.05) + 1)
    for f in np.linspace(0, 1, n):
        q = (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))
        if not _in_wing_a_free(q, clear):
            return False
    return True


def _sample_point(rng, clear):
    for _ in range(10000):
        p = (rng.uniform(-11.0, -3.0), rng.uniform(-4.0, 4.0))
        if _in_wing_a_free(p, clear):
            return p
    raise RuntimeError("no free point")


def cue_rect_wing_a():
    """The doorway strip whose occupancy differs between the wings, in wing-A coordinates (Delta = 0.30 extent)."""
    x0, y0, x1, y1 = _LCUE.cue_regions()[0]
    return (-x1, -y1, -x0, -y0)


def _segment_hits_rect(o, ang, dist, rect):
    """Does the ray segment from o at angle ang, length dist, intersect rect? (slab test)"""
    d = (math.cos(ang), math.sin(ang))
    tmin, tmax = 0.0, dist
    for k in range(2):
        lo, hi = rect[k], rect[k + 2]
        if abs(d[k]) < 1e-12:
            if not (lo <= o[k] <= hi):
                return False
        else:
            t1, t2 = (lo - o[k]) / d[k], (hi - o[k]) / d[k]
            tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
            if tmin > tmax:
                return False
    return True


def cue_visibility(traj, every_s: float = 0.2, max_range: float = 12.0):
    """Per scan time: number of 1-deg rays (no occluders) whose segment to the first wall hit crosses the cue
    strip, wing-A coordinates. Uses the Delta = 0 map, where the strip region is open doorway."""
    rect = cue_rect_wing_a()
    ts = np.arange(0.0, traj.t[-1] + 1e-9, every_s)
    poses = traj.pose_at(ts)
    ang = np.radians(np.arange(0, 360, 1.0))
    out = np.zeros(len(ts), int)
    for i, p in enumerate(poses):
        r = _L0.raycast(p[:2], p[2] + ang, max_range)
        r = np.where(np.isfinite(r), r, max_range)
        out[i] = sum(_segment_hits_rect(p[:2], p[2] + a, d, rect) for a, d in zip(ang, r))
    return ts, out


def make_trajectory(rng, cfg):
    """Start pose + 2-4 waypoints in wing A's main hall, cue visible for >= 1 s, plan <= PLAN_MAX_S."""
    for attempt in range(5000):
        start = _sample_point(rng, ROBOT_CLEAR + 0.1)
        yaw = float(rng.uniform(-np.pi, np.pi))
        wps, cur = [], start
        for _ in range(int(rng.integers(2, 5))):
            for _ in range(200):
                q = _sample_point(rng, ROBOT_CLEAR)
                if 1.0 < math.hypot(q[0] - cur[0], q[1] - cur[1]) < 6.0 and _segment_ok(cur, q, ROBOT_CLEAR):
                    wps.append(q)
                    cur = q
                    break
        if len(wps) < 2:
            continue
        segs = [("drive_to", float(x), float(y)) for x, y in wps]
        try:
            tr = build_trajectory((start[0], start[1], yaw), segs, cfg, duration=EPISODE_S)
        except ValueError:
            continue
        plan_end = float(tr.t[np.flatnonzero((np.abs(tr.v) > 1e-9) | (np.abs(tr.w) > 1e-9))[-1]])
        if plan_end > PLAN_MAX_S:
            continue
        ts, vis = cue_visibility(tr)
        if (vis > 0).sum() < 5:  # at least 1 s of scans with a line of sight to the cue
            continue
        return {"start_pose_wingA": [float(start[0]), float(start[1]), yaw], "segments": segs,
                "first_cue_visible_s": float(ts[np.argmax(vis > 0)]), "cue_visible_scans": int((vis > 0).sum()),
                "plan_end_s": plan_end, "attempts": attempt + 1}
    raise RuntimeError("trajectory generation failed")


def make_occluder(rng, kind, traj_wing_a, cfg):
    """Occluder path in wing-A coordinates (legacy wing-uniform placement; cue-agnostic)."""
    ts = np.arange(0.0, EPISODE_S + 1e-9, 0.05)
    robot = traj_wing_a.pose_at(ts)[:, :2]
    for attempt in range(5000):
        k = int(rng.integers(3, 6))
        wps = [_sample_point(rng, OCC_CLEAR)]
        ok = True
        for _ in range(k - 1):
            for _ in range(200):
                q = _sample_point(rng, OCC_CLEAR)
                if _segment_ok(wps[-1], q, OCC_CLEAR):
                    wps.append(q)
                    break
            else:
                ok = False
        if not ok:
            continue
        speed = float(rng.uniform(*SPEED[kind]))
        dwell = [float(v) for v in rng.uniform(0.0, DWELL_MAX, len(wps))]
        path = occ.KinematicPath(np.array(wps), speed=speed, dwell=dwell)
        pos = np.array([path.state(t)[0][:2] for t in ts])
        if np.min(np.hypot(*(pos - robot).T)) < MIN_OCC_ROBOT:
            continue
        return {"kind": kind, "waypoints_wingA": [[float(x), float(y)] for x, y in wps], "speed_mps": speed,
                "dwell_s": dwell, "min_dist_to_robot_m": float(np.min(np.hypot(*(pos - robot).T))),
                "attempts": attempt + 1}
    raise RuntimeError(f"occluder placement failed for {kind}")


# ---- Occluder routing: shortest free-space path on a grid, then string-pulled (cue-agnostic). ----
_RG = 0.05
_RX = np.arange(-11.0 + _RG / 2, -3.0, _RG)
_RY = np.arange(-4.0 + _RG / 2, 4.0, _RG)
_ROUTE_CACHE: dict = {}


def _route_grid(clear: float):
    if clear not in _ROUTE_CACHE:
        free = np.array([[_in_wing_a_free((x, y), clear) for x in _RX] for y in _RY])  # [iy, ix]
        _ROUTE_CACHE[clear] = free
    return _ROUTE_CACHE[clear]


def _cell(p):
    return int(np.clip(round((p[1] - _RY[0]) / _RG), 0, len(_RY) - 1)), int(np.clip(round((p[0] - _RX[0]) / _RG), 0, len(_RX) - 1))


def route(a, b, clear: float = OCC_CLEAR):
    """Free-space route a -> b (list of points incl. a and b) or None. 8-connected Dijkstra on the
    clearance grid, then greedy string pulling with the exact segment check."""
    import heapq

    if _segment_ok(a, b, clear):
        return [tuple(a), tuple(b)]
    free = _route_grid(clear)
    s0, g0 = _cell(a), _cell(b)
    if not (free[s0] and free[g0]):
        return None
    ny, nx = free.shape
    dist = {s0: 0.0}
    prev = {}
    pq = [(0.0, s0)]
    nb = [(dy, dx, math.hypot(dy, dx)) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    while pq:
        d, c = heapq.heappop(pq)
        if c == g0:
            break
        if d > dist.get(c, np.inf):
            continue
        for dy, dx, w in nb:
            q = (c[0] + dy, c[1] + dx)
            if 0 <= q[0] < ny and 0 <= q[1] < nx and free[q] and d + w < dist.get(q, np.inf):
                dist[q] = d + w
                prev[q] = c
                heapq.heappush(pq, (d + w, q))
    if g0 not in dist:
        return None
    cells = [g0]
    while cells[-1] != s0:
        cells.append(prev[cells[-1]])
    pts = [tuple(a)] + [(float(_RX[c[1]]), float(_RY[c[0]])) for c in reversed(cells[1:-1])] + [tuple(b)]
    out, k = [pts[0]], 0
    while k < len(pts) - 1:
        m = len(pts) - 1
        while m > k + 1 and not _segment_ok(pts[k], pts[m], clear):
            m -= 1
        if not _segment_ok(pts[k], pts[m], clear):  # grid-adjacent cells must be straight-line connected
            return None
        out.append(pts[m])
        k = m
    return out


def _path_len(pts):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


def make_occluder_robot_view(rng, kind, traj_wing_a, cfg):
    """Default placement: goal waypoints drawn relative to the ROBOT's planned position at
    the occluder's arrival time, uniformly in bearing and in distance 1.2-4 m, with line of sight from the
    robot. The occluder walks between goals along free-space routes (``route``). The cue is never
    consulted. Rejected if the occluder centre comes within 1 m of the robot at any time."""
    ts = np.arange(0.0, EPISODE_S + 1e-9, 0.05)
    robot_all = traj_wing_a.pose_at(ts)
    for attempt in range(5000):
        speed = float(rng.uniform(*SPEED[kind]))
        k = int(rng.integers(4, 8))
        pts, dwell, goals, t = [], [], [], 0.0
        ok = True
        for i in range(k):
            rp = traj_wing_a.pose_at([min(t, EPISODE_S)])[0]
            for _ in range(300):
                b = rng.uniform(-np.pi, np.pi)
                d = rng.uniform(1.2, 4.0)
                q = (rp[0] + d * math.cos(b), rp[1] + d * math.sin(b))
                if not _in_wing_a_free(q, OCC_CLEAR):
                    continue
                if _L0.raycast(rp[:2], np.array([b]))[0] < d:  # no line of sight
                    continue
                r = route(pts[-1], q) if pts else [q]
                if r is None:
                    continue
                break
            else:
                ok = False
                break
            if pts:
                t += _path_len(r) / speed
                for via in r[1:-1]:
                    pts.append(via)
                    dwell.append(0.0)
            pts.append(q)
            goals.append(len(pts) - 1)
            dw = float(rng.uniform(0.0, DWELL_MAX))
            dwell.append(dw)
            t += dw
            if t > EPISODE_S:
                break
        if not ok or len(goals) < 2:
            continue
        path = occ.KinematicPath(np.array(pts), speed=speed, dwell=dwell)
        pos = np.array([path.state(tt)[0][:2] for tt in ts])
        md = float(np.min(np.hypot(*(pos - robot_all[:, :2]).T)))
        if md < MIN_OCC_ROBOT:
            continue
        return {"kind": kind, "waypoints_wingA": [[float(x), float(y)] for x, y in pts], "speed_mps": speed,
                "dwell_s": dwell, "goal_indices": goals, "min_dist_to_robot_m": md, "attempts": attempt + 1,
                "placement": "robot_view"}
    raise RuntimeError(f"robot-view occluder placement failed for {kind}")


def to_world(traj_spec, wing):
    """World-frame start pose and segments (C2-rotated for wing B)."""
    s = np.array(traj_spec["start_pose_wingA"])
    segs = traj_spec["segments"]
    if wing == "B":
        s = rot180_pose(s)
        segs = [("drive_to", -x, -y) for _, x, y in segs]
    return [float(v) for v in s], [list(g) for g in segs]


def occluder_to_world(o, wing):
    w = np.array(o["waypoints_wingA"])
    if wing == "B":
        w = -w
    return w.tolist()


def latin_delta(j: int, c: int) -> float:
    return DELTA_LEVELS[(j + c) % 3]


def generate(master_seed: int = MASTER_SEED, placement: str = "robot_view") -> dict:
    cfg = load_robot_config()
    ss = np.random.SeedSequence(master_seed)
    traj_seeds = ss.spawn(N_TEST_TRAJ + N_DEV_TRAJ)
    trajs = []
    for i, sd in enumerate(traj_seeds):
        split = "test" if i < N_TEST_TRAJ else "dev"
        j = i if split == "test" else i - N_TEST_TRAJ
        wing = "A" if j % 2 == 0 else "B"
        rng = np.random.default_rng(sd)
        spec = make_trajectory(rng, cfg)
        spec.update({"traj_id": f"{split}_t{j:02d}", "split": split, "wing": wing,
                     "seed_entropy": str(sd.entropy), "seed_spawn_key": list(sd.spawn_key)})
        spec["start_pose"], spec["segments_world"] = to_world(spec, wing)
        trajs.append(spec)
    # Episode cells.
    cells = []
    test = [t for t in trajs if t["split"] == "test"]
    for j, t in enumerate(test):
        for c, kind in enumerate(CATEGORIES):
            cells.append((t, kind, latin_delta(j, c)))
    dev = [t for t in trajs if t["split"] == "dev"]
    for e in range(N_DEV_EP):
        t = dev[e % N_DEV_TRAJ]
        cells.append((t, CATEGORIES[e % 3], DELTA_LEVELS[(e // 3 + e) % 3]))
    ep_seeds = ss.spawn(len(cells) + 1)[1:]  # independent of trajectory seeds
    episodes = []
    for (t, kind, delta), sd in zip(cells, ep_seeds):
        rng = np.random.default_rng(sd)
        tr_a = build_trajectory(t["start_pose_wingA"], t["segments"], cfg, duration=EPISODE_S)
        if placement == "wing_uniform":
            o = make_occluder(rng, kind, tr_a, cfg)
        else:
            o = make_occluder_robot_view(rng, kind, tr_a, cfg)
        o.setdefault("placement", placement)
        o["waypoints"] = occluder_to_world(o, t["wing"])
        eid = f"s1p0_{t['traj_id']}_{kind}_d{int(round(delta * 100)):03d}"
        if any(e["episode_id"] == eid for e in episodes):
            eid += f"_r{sum(e['episode_id'].startswith(eid) for e in episodes)}"
        episodes.append({
            "episode_id": eid, "split": t["split"], "traj_id": t["traj_id"], "cluster_id": t["traj_id"],
            "true_wing": t["wing"], "delta_m": delta, "cue_mode": "jamb_shift", "category": kind,
            "set": ("development" if t["split"] == "dev" else ("abstention" if delta == 0 else "hypothesis")),
            "scene_usd": f"assets/scenes/s1_twin_wings_jamb_shift_d{int(round(delta * 100)):03d}.usda",
            "map_yaml": f"maps/s1_twin_wings_jamb_shift_d{int(round(delta * 100)):03d}.yaml",
            "duration_s": EPISODE_S, "occluder": o,
            "seed_entropy": str(sd.entropy), "seed_spawn_key": list(sd.spawn_key),
        })
    man = {"manifest": "s1_phase0", "master_seed": master_seed, "episode_s": EPISODE_S,
           "design": "Latin square (test) + 20 dev episodes on 7 dev trajectories; robot-relative occluders; cue line of sight >= 1 s; open layout",
           "trajectories": trajs, "episodes": episodes}
    blob = json.dumps(man, sort_keys=True).encode()
    man["sha256"] = hashlib.sha256(blob).hexdigest()
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="manifests/s1_phase0.json")
    ap.add_argument("--seed", type=int, default=MASTER_SEED)
    ap.add_argument("--placement", choices=["wing_uniform", "robot_view"], default="robot_view")
    a = ap.parse_args()
    man = generate(a.seed, a.placement)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(man, indent=1))
    n = {}
    for e in man["episodes"]:
        n[(e["split"], e["set"])] = n.get((e["split"], e["set"]), 0) + 1
    print(a.out, man["sha256"][:16], n)


if __name__ == "__main__":
    main()

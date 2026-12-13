"""Targeted CUE-OCCLUSION STRESS manifest (diagnostic; not the formal Phase 0 set).

Deliberately departs from the cue-independent occluder placement to create the condition SSOL targets, which the
cue-independent design rarely produces: the occluder stands in front of doorway D (the cue) from t = 0, on the
line between the cue and the robot's position when the cue first enters view, and leaves 8-20 s after that.
Trajectories are new (separate seed, disjoint from dev and test) and chosen so the cue is out of view for
>= 3 s at the start (pose converges on walls first). The scene proposal's scenario: "a person who stays in the
doorway adds evidence for the wrong wing" (Sec. VI-A).

    scripts/venv_python.sh -m sim.recording.stress_manifest --out manifests/s1_stress.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math

import numpy as np

from sim.recording.manifest import (EPISODE_S, MIN_OCC_ROBOT, OCC_CLEAR, SPEED, _in_wing_a_free, _path_len,
                                    cue_rect_wing_a, make_trajectory, occluder_to_world, route, to_world)
from sim.recording.eval_geometry import _entry_dist
from sim.recording.manifest import _L0, _segment_hits_rect
from sim.robot.diff_drive import build_trajectory, load_robot_config
from sim.scenes import occluders as occ

AZ60 = np.radians(-np.arange(0, 360, 6.0))


def hidden_score(kind, q, tr, t1, horizon=12.0):
    """Scans in [t1, t1 + horizon] whose 60-beam cue rays (no occluder: segment to first wall crosses the cue
    strip on the Delta = 0 map) are ALL intercepted by a static occluder at q before the strip."""
    rect = cue_rect_wing_a()
    prims = occ.prims_for(kind)
    n = 0
    for t in np.arange(t1, min(t1 + horizon, EPISODE_S), 0.2):
        x, y, th = tr.pose_at([t])[0]
        ang = th + AZ60
        rw = _L0.raycast(np.array([x, y]), ang, 12.0)
        rw = np.where(np.isfinite(rw), rw, 12.0)
        cue = [k for k in range(len(ang)) if _segment_hits_rect((x, y), ang[k], rw[k], rect)]
        if not cue:
            continue
        ro = occ.raycast_prims(prims, (q[0], q[1], 0.0), (x, y), ang[cue])
        if all(ro[i] < _entry_dist((x, y), ang[k], rect) for i, k in enumerate(cue)):
            n += 1
    return n

MASTER_SEED = 20261207
N_TRAJ = 8
DELTAS = (0.15, 0.30)
KINDS = ("person", "box", "chair")
MIN_HIDDEN_START_S = 3.0


def stress_occluder(rng, kind, tr, t1):
    c = np.array(cue_rect_wing_a()).reshape(2, 2).mean(0)
    p = tr.pose_at([t1])[0][:2]
    u = (p - c) / np.linalg.norm(p - c)
    ts = np.arange(0.0, EPISODE_S + 1e-9, 0.05)
    robot = tr.pose_at(ts)[:, :2]
    cands = []
    for _ in range(4000):
        d = rng.uniform(0.3, 2.0)
        q = c + d * u + rng.normal(0, 0.25, 2)
        if _in_wing_a_free(tuple(q), OCC_CLEAR) and np.min(np.hypot(*(q - robot).T)) >= MIN_OCC_ROBOT + 0.1:
            cands.append(q)
        if len(cands) >= 60:
            break
    scored = sorted(((hidden_score(kind, q, tr, t1), -np.linalg.norm(q - c), i) for i, q in enumerate(cands)), reverse=True)
    for attempt, (sc, _, i) in enumerate(scored):
        q = cands[i]
        for _ in range(100):
            g = q + rng.uniform(3.0, 6.0) * np.array([math.cos(b := rng.uniform(-np.pi, np.pi)), math.sin(b)])
            if _in_wing_a_free(tuple(g), OCC_CLEAR):
                r = route(tuple(q), tuple(g))
                if r is not None:
                    break
        else:
            continue
        speed = float(rng.uniform(*SPEED[kind]))
        hold = float(t1 + rng.uniform(8.0, 20.0))
        pts = [tuple(map(float, q))] + [tuple(map(float, v)) for v in r[1:]]
        dwell = [hold] + [0.0] * (len(pts) - 1)
        path = occ.KinematicPath(np.array(pts), speed=speed, dwell=dwell)
        pos = np.array([path.state(t)[0][:2] for t in ts])
        md = float(np.min(np.hypot(*(pos - robot).T)))
        if md < MIN_OCC_ROBOT:
            continue
        return {"kind": kind, "waypoints_wingA": [list(v) for v in pts], "speed_mps": speed, "dwell_s": dwell,
                "goal_indices": [0, len(pts) - 1], "min_dist_to_robot_m": md, "attempts": attempt + 1,
                "placement": "cue_stress", "hold_until_s": hold, "planned_hidden_scans_12s": int(sc), "dist_from_cue_m": float(np.linalg.norm(q - c))}
    return None


def generate():
    cfg = load_robot_config()
    ss = np.random.SeedSequence(MASTER_SEED)
    trajs, episodes = [], []
    tseeds = iter(ss.spawn(400))
    j = 0
    while len(trajs) < N_TRAJ:
        sd = next(tseeds)
        rng = np.random.default_rng(sd)
        spec = make_trajectory(rng, cfg)
        if spec["first_cue_visible_s"] < MIN_HIDDEN_START_S:
            continue
        wing = "A" if j % 2 == 0 else "B"
        tr = build_trajectory(spec["start_pose_wingA"], spec["segments"], cfg, duration=EPISODE_S)
        occs = {}
        for kind in KINDS:
            o = stress_occluder(np.random.default_rng([sd.entropy, *sd.spawn_key, KINDS.index(kind)]), kind, tr,
                                spec["first_cue_visible_s"])
            if o is None:
                break
            occs[kind] = o
        if len(occs) < len(KINDS):
            continue
        spec.update({"traj_id": f"stress_t{j:02d}", "split": "stress", "wing": wing, "seed_entropy": str(sd.entropy),
                     "seed_spawn_key": list(sd.spawn_key)})
        spec["start_pose"], spec["segments_world"] = to_world(spec, wing)
        trajs.append(spec)
        for kind, o in occs.items():
            for delta in DELTAS:
                oo = dict(o)
                oo["waypoints"] = occluder_to_world(o, wing)
                esd = np.random.SeedSequence(MASTER_SEED + 1, spawn_key=(j, KINDS.index(kind), int(delta * 100)))
                did = f"d{int(round(delta * 100)):03d}"
                episodes.append({
                    "episode_id": f"s1st_{spec['traj_id']}_{kind}_{did}", "split": "stress", "traj_id": spec["traj_id"],
                    "cluster_id": spec["traj_id"], "true_wing": wing, "delta_m": delta, "cue_mode": "jamb_shift",
                    "category": kind, "set": "stress",
                    "scene_usd": f"assets/scenes/s1_twin_wings_jamb_shift_{did}.usda",
                    "map_yaml": f"maps/s1_twin_wings_jamb_shift_{did}.yaml", "duration_s": EPISODE_S, "occluder": oo,
                    "seed_entropy": str(esd.entropy), "seed_spawn_key": list(esd.spawn_key)})
        j += 1
    man = {"manifest": "s1_stress", "master_seed": MASTER_SEED, "episode_s": EPISODE_S,
           "design": "DIAGNOSTIC cue-occlusion stress set: occluder holds in front of doorway D (cue-referenced); new trajectories with cue out of view >= 3 s at start",
           "trajectories": trajs, "episodes": episodes}
    man["sha256"] = hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest()
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="manifests/s1_stress.json")
    a = ap.parse_args()
    man = generate()
    open(a.out, "w").write(json.dumps(man, indent=1))
    print(a.out, man["sha256"][:16], len(man["trajectories"]), len(man["episodes"]))
    for t in man["trajectories"]:
        print(t["traj_id"], t["wing"], "first cue visible", t["first_cue_visible_s"], "s")


if __name__ == "__main__":
    main()

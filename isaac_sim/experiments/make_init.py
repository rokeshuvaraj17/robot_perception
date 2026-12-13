"""Write the start premise for the mirror-coupled filter: per episode, the CANONICAL start pose
(wing-A representative; no wing label). This is the only manifest information the filter receives.

    scripts/venv_python.sh -m experiments.make_init --manifest manifests/s1_phase0.json --out manifests/s1_phase0_init.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ssol.mcl.coupled import canonical


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="manifests/s1_phase0.json")
    ap.add_argument("--out", default="manifests/s1_phase0_init.json")
    a = ap.parse_args()
    man = json.loads(Path(a.manifest).read_text())
    traj = {t["traj_id"]: t for t in man["trajectories"]}
    starts = {e["episode_id"]: [float(v) for v in canonical(np.array(traj[e["traj_id"]]["start_pose"]))]
              for e in man["episodes"]}
    out = {"manifest_sha256": man["sha256"], "frame": "canonical wing-A half (x < 0); no wing information",
           "canonical_start_pose": starts}
    out["sha256"] = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(a.out, out["sha256"][:16], len(starts))


if __name__ == "__main__":
    main()

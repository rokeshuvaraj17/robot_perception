# Isaac Sim: Twin Wings scene, recording and evaluation

Isaac Sim 6.2 setup for the SSOL relocalization study. Two mirror-image wings (C2 symmetric) that differ only
in one doorway width (Delta = 0, 0.15, 0.30 m). A diff-drive robot with an RPLidar-A1-like RTX LiDAR drives
through the scene while a person, chair or box occluder moves around it. The recorded scans are used to compare
scan likelihoods inside the same particle filter.

All commands are run from this folder. `~/isaacsim/python.sh` is Isaac Sim's Python. `scripts/venv_python.sh`
runs the analysis venv in `.venv` (Python 3.12 with numpy, scipy, numba, matplotlib, pandas, pyyaml and pillow).

## Layout

| Folder | Contents |
|---|---|
| `sim/scenes` | Twin Wings layout, USD scene builder, occluders, occupancy map export, scene checks |
| `sim/robot` | Diff-drive kinematics, wheel odometry and gyro |
| `sim/sensors` | LiDAR config to RTX attributes, analytic reference scan, sensor validation |
| `sim/recording` | Episode manifests, Isaac Sim recorder, recording QA, evaluation-only geometry |
| `sim/synthetic` | Analytic ray-cast replay of manifest episodes (diagnostic, no Isaac Sim) |
| `sim/demo` | Isaac Sim GUI replay of recorded episodes |
| `ssol` | Scan likelihoods, particle filter (standard and mirror-coupled), commit rule and metrics |
| `experiments` | Filter runs, evaluation, figures, animation, runtime benchmark |
| `tools/native` | Native Nav2 AMCL likelihood harness used to check the Python port |
| `scripts` | Environment checks and batch recording |
| `assets`, `maps`, `manifests`, `configs` | Generated USD scenes, Nav2 maps, episode manifests, sensor/robot/filter config |

## Pipeline

1. Build the scene and maps
   ```
   ~/isaacsim/python.sh sim/scenes/build_twin_wings_usd.py --out assets
   scripts/venv_python.sh -m sim.scenes.export_map --out maps
   ~/isaacsim/python.sh sim/scenes/validate_twin_wings_usd.py
   python3 sim/scenes/check_nav2_map.py maps/s1_twin_wings_*.yaml     # ROS 2 Jazzy map_server
   ```
2. Validate the LiDAR
   ```
   ~/isaacsim/python.sh sim/sensors/validate_sensors.py --phase geometry
   ~/isaacsim/python.sh sim/sensors/validate_sensors.py --phase noise
   ```
3. Generate the manifests (56 episodes: 20 dev, 36 test, plus a 48-episode cue-occlusion stress set)
   ```
   scripts/venv_python.sh -m sim.recording.manifest
   scripts/venv_python.sh -m sim.recording.stress_manifest
   scripts/venv_python.sh -m experiments.make_init
   ```
4. Record in Isaac Sim (one process per episode) and check the recordings
   ```
   bash scripts/record_phase0.sh manifests/s1_phase0.json dev
   scripts/venv_python.sh -m sim.recording.verify_recording data/recordings/s1_phase0
   ```
5. Run the filters and score them
   ```
   scripts/venv_python.sh -m experiments.run_mcl --config configs/mcl/phase0_dev_defaults.json \
       --episodes data/recordings/s1_phase0/s1p0_dev_* --out runs/dev
   scripts/venv_python.sh -m experiments.evaluate_runs --run runs/dev --recordings data/recordings/s1_phase0
   scripts/venv_python.sh -m experiments.make_prelim_figures --run runs/dev --recordings data/recordings/s1_phase0 --label dev
   ```

Recordings, runs and figures are written locally and are not part of the repo.

## Compared methods (`--arms`)

| Arm | Likelihood |
|---|---|
| 0 | SSOL (shared sector occluder likelihood) |
| 1 | Independent per-beam mixture |
| 2 | Independent per-beam classes |
| 4 | Two-state chain over beams |
| 8 | Nav2 AMCL likelihood field |
| 9 | Nav2 AMCL likelihood field with beam skipping |
| 10 | Max-likelihood single sector |

All arms use the same motion model, beam subset, mirror-coupled filter and commit rule. Only the scan
likelihood changes. The AMCL port is checked against the native Nav2 code (`tools/native/build.sh`).

## Other scripts

- `sim/synthetic/replay_episode.py`: replays manifest episodes with an analytic ray cast, without Isaac Sim.
- `sim/demo/play_episode_gui.py`: replays a recorded episode in the Isaac Sim window.
- `experiments/animate_episode.py`: top-down GIF of one episode.
- `experiments/bench_update.py`: time per filter update for each arm.
- `scripts/env_check/`: checks the Isaac Sim install, extensions and Python packages.

# One Occluder, Many Beams

**A Shared-Sector Scan Likelihood for Aliased Relocalization**
AOE 4984 Robot Perception, Fall 2026, Team 2: Robert Lombardi, Shyam Kaitha, Rokeshuvaraj Nagarajan

A robot localizes with a 2D LiDAR in a building with two mirror-image wings that differ only
at doorway D. When a box or a person stands in D, the only distinguishing cue is hidden.
Standard Monte Carlo localization (MCL) scores every beam independently, so an object that
blocks k beams is penalized k times in the true wing, while the wrong wing explains the same
short readings as ordinary wall hits, and the filter commits to the wrong wing.

The **Shared-Sector Occlusion Likelihood (SSOL)** replaces the per-beam occlusion switch with
one shared latent sector: at most one contiguous run of beams is occluded per scan, and the
likelihood sums over every such run, so an occluder is paid for once instead of once per beam.

```
L_SSOL(z | x) = sum_mu  pi(mu) * prod_{b in mu} g_b(z_b | x) * prod_{b not in mu} f_b(z_b | x)
```

- `f_b`: clean emission, a sharp hit at the ray-cast range plus a small uniform floor
- `g_b`: occluded emission, any range shorter than the ray-cast plus a uniform floor
- `pi(mu)`: no occluder with probability 0.5, otherwise one contiguous sector of at most 30 degrees
  (301 masks at 60 beams), evaluated with log-sum-exp and prefix sums

## Repository layout

| Path | Contents |
|---|---|
| `twinwings/` | Python core: Twin Wings map, ray casting, LiDAR model, `BeamMixture` and `SSOL` likelihoods, paired mixture particle filter, episode runner |
| `tests/` | Unit tests (normalization, prior, map, sensor, filter, runtime budget) |
| `scripts/run_demo.py` | One episode per occluder; prints outcomes and saves figures to `out/` |
| `scripts/report_numbers.py` | Recomputes every number quoted in the progress report |
| `ros/` | The same filter as a ROS 2 Jazzy node with a Gazebo world and an RViz view |
| `ssol_mbot_classroom_demo/` | First stationary MBot demo (ROS 2 package `ssol_mbot_demo`) |
| `ssol_mbot_v4_liveversion/` | Latest MBot demo (version 4): live scan preferences and a reference-region diagnostic; see its `START_HERE_V4.md` |
| `docs/` | Project reports (see below) |
| `robot_perception-main/` | Snapshot of the first version of this code, as uploaded by the team (the MBot demos' likelihoods were copied from it) |

### Python core (`twinwings/`)

| File | What it does |
|---|---|
| `world.py` | Twin Wings map (two identical 7 x 5 m wings; doorway D recess of depth `asym` only in Wing A), free-space check, aliasing, person / chair / box occluders that stand in D and then walk away |
| `geometry.py` | Vectorized ray casting against segments and circles |
| `sensor.py` | RPLidar A1-like scan: 60 beams, 0.15-12 m, 5.5 Hz, range noise, no-return = `nan` |
| `likelihoods.py` | Swappable scan likelihoods: `BeamMixture` (independent-beam baseline) and `SSOL` |
| `mcl.py` | Paired mixture particle filter: odometry + gyro motion model, scan update, within-wing resampling, wing masses |
| `episode.py` | 60 s episode (robot path, occluder, scans, filter) and the commit rule (`tau_c`, abstain at 60 s) |

A new likelihood only needs a `name` and `log_likelihood(z, r_exp) -> (N,)`; pass it to
`run_episode` and nothing else changes.

## Setup and run (Python core)

```bash
python3 -m venv .venv                                # Python >= 3.10
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests                  # unit tests
.venv/bin/python scripts/run_demo.py --asym 0.3      # plots -> out/
.venv/bin/python scripts/run_demo.py --asym 0.3 --likelihood ssol
.venv/bin/python scripts/report_numbers.py           # numbers in the progress report (a few minutes)
```

No GPU and no ROS are needed for the core.

## ROS 2 / Gazebo demo

Inside a ROS 2 Jazzy environment with `turtlebot3_gazebo` installed:

```bash
python3 ros/make_world.py --asym 0.3          # world + robot model -> ros/generated/
ros/restart.sh likelihood:=ssol               # or likelihood:=beam_mixture; drive:=false for teleop
```

RViz shows the particles in both wings, each wing's posterior mass, the commit decision, the
beams SSOL attributes to the shared occluder (orange) and, in simulation only, where the box
really is (red). The node only needs `/scan` and `/odom`, so it runs unchanged on a robot.

## MBot demo

`ssol_mbot_v4_liveversion/ssol_mbot_demo` is a ROS 2 package for a stationary MBot with an
RPLidar A1. It captures two reference scans (scene A with the recess, scene B with a flat
panel), then compares the baseline and SSOL live on `/scan` while a box is placed in front of
the recess. Installation and the classroom procedure are in `START_HERE_V4.md`; synthetic
checks of the box geometry are in `BOX_TEST_RESULTS.md`.

## Design choices

1. **Asymmetry** is the depth of doorway D's recess (0 / 0.15 / 0.30 m). At 0 the wings are
   identical and the correct answer is to abstain.
2. **Mixture particle filter with paired particles.** Each wing has a fixed block of N/K
   particles; blocks start as aliased copies, share motion-noise draws and are resampled within
   the block. Without this, particle-sampling luck (median ~30, up to ~100 nats) outweighs the
   occluder effect (~20 nats per scan) and the zero-asymmetry control commits at random.
   A wing's particles never die, so the filter can recover after a wrong commit (the commit
   itself is still recorded).
3. **Commit rule applied after the run** (first time a wing's mass reaches `tau_c`), so one run
   serves every threshold of a risk-coverage sweep.
4. The two wings are not connected by a corridor (pure relocalization within one wing).

## Results (2D simulator, seeds 0-4)

- Every zero-asymmetry control episode abstains (40 / 40).
- With the box in D, both the baseline and SSOL commit to the wrong wing (5 / 5 at 60 beams,
  asym 0.30 m) and recover together after the box leaves (about 36 s).
- SSOL and the baseline give identical commit outcomes at 60 and 120 beams.
- p95 update time: 9.3 ms (baseline) vs 11.3 ms (SSOL), budget 100 ms.

**Why SSOL does not change the decision.** For one hidden beam (z = 3.24 m; the true wing
expects 3.50 m, the wrong wing 3.20 m):

| Term | Log value |
|---|---|
| true wing, beam scored clean (f_A) | -8.47 |
| true wing, beam scored occluded (g_A) | -6.00 |
| wrong wing, wall hit (f_B) | -1.14 |
| prior: empty mask / one 3-beam mask | -0.61 / -6.40 |

SSOL finds the occluder (P = 0.84 on exactly the three hidden beams in the true wing, 0.003 in
the wrong wing), and sharing it saves ~2.5 nats per hidden beam at a one-time prior cost of
~5.8 nats. But the wrong wing explains the same reading as a sharp wall hit, ~4.9 nats per beam
better than the best occluded explanation. The per-scan gap is -19.05 nats (baseline) vs
-19.12 nats (SSOL). The dominant cost is emission sharpness, not the number of per-beam
occlusion events.

## Future work

- Occluders 0.5-1 m in front of the doorway, where both wings must explain an occlusion
- A likelihood temperature fitted on development data, and the wing tracked as an exact
  discrete variable
- A shared occluder depth and temporal coupling across scans
- A held-out test with all comparators and bootstrap intervals; moving-robot MBot trials

## Reports (`docs/`)

| File | Contents |
|---|---|
| `01_project_proposal.pdf` | Project proposal |
| `02_related_work_and_problem_statement.pdf` | Related work and problem statement |
| `03_related_work_and_formal_problem_statement.pdf` | Related work and formal problem statement (revised) |
| `04_progress_report.pdf` | Progress report (2D simulator results and the emission-sharpness analysis) |

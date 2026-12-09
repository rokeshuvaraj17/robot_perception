# Version 3: Partial-doorway demonstration

**Main correction:** The original box-validation simulation mostly blocked **all** doorway beams. That is not an effective test of SSOL's proposed advantage. The revised tests explicitly leave some beams able to see the recess behind the box. Original `BeamMixture` and `SSOL` code is unchanged and cannot guarantee a win.

## Why the geometry matters

- A: the open recess / doorway. Capture with no obstacle.
- B: the alternative flat wall. Capture with a flat board close to the front wall plane.
- Partial-occlusion trial: remove the board, restore A and put the box **to one side of the recess**, not centered in front of the whole opening. Some selected beams must hit the *front face of the box* near the B reference distance, and at least 2-3 other selected beams should reach the *back surface of the recess* near the A reference distance.
- Keep the mBot stationary. If the box covers every distinguishing beam, SSOL cannot magically infer what is behind the box: the live scan could be consistent with B.

## What the offline test actually established

Test coordinates (synthetic, not a measurement from your classroom): 1.2m-wide recess; 3.2m front wall plane; 3.5m rear surface; 120 selected LiDAR beams; box front at 3.2m; box width 1.6m with one edge near doorway midline and most of its width extending to one side. Four of seven distinguishing beams are box-hit; three still observe the recess.

After four identical simulated scans under the current live display smoothing:

| Model | Display preference B | Decision |
|---|---:|---|
| Independent beam | 0.557 | Slightly favors incorrect B |
| SSOL | 0.469 | Slightly favors correct A |

SSOL also estimates a high probability of an occlusion **conditioned on A**. Results were robust to 15mm Gaussian range noise in a 100-realization offline test. They are not performance guarantees for actual LiDAR data.

A narrower 60-beam test with 2 blocked and 1 visible doorway beams yielded baseline P(B)=0.667 and SSOL P(B)=0.588: SSOL was less wrong, but both still favored B. That is why default `n_beams` is now 120 (the source 360-degree scan is sampled every 3 degrees, instead of 6). It costs a little more CPU. The experiment refresh limit remains 5Hz.

## On-screen diagnostics

- Two **LIVE SCAN PREFERENCE** bars: baseline P(B), SSOL P(B), updated from each processed scan, with smoothing.
- `Current matching rays: A-like N, B-like M, other K`: compares the *current scan* with the saved A and B ranges **only on the rays where references differ by more than 15cm**. This is a simple range-template match, **not SSOL's occluder mask** and not ground truth. A-like ray must be within 12cm of A and at least 3cm closer to A than B, analogous for B-like.
- `Baseline P(B) - SSOL P(B)`: **positive means SSOL assigns less confidence to B** at that moment; negative means SSOL assigns more. A positive number is not proof of superior localization over multiple trials.
- Orange rays: SSOL's estimated occluded beams, **conditional on A**.

## Classroom procedure and controls

1. In Terminal 1 keep `/scan` running; verify with `ros2 topic echo /scan --once`.
2. In Terminal 2 start `ssol_mbot_demo`; in Terminal 4 select `/ssol_demo/image` in `rqt_image_view`.
3. Place the stationary mBot where the recess occupies several selected rays. Capture A (door/recess visible), B (flat panel in front of recess). Do not rotate the robot.
4. Validate *positive controls*: reset/start with **the exact B panel** to check baseline B preference. Reset/start with **recess visible** to check baseline A preference. If these do not work, do not proceed to box experiment yet.
5. Reset, remove the panel, place a box partly across one side of the recess at roughly the board's distance. Start, then slide/remove box while the two bars and A-like/B-like counts update.
6. For independent runs, reset and start with box already in place. When changing the actual room/robot position, capture a brand new A and B. `/reset` retains the old references; `/capture_a` clears both.
7. Save the CSV and interpret the results. Do **not** assert SSOL won if P(B) remains higher for SSOL, or if neither model shows a useful difference.

## 120-beam default and fallback

The YAML file `config/demo.yaml` now defaults to `n_beams: 120`; this must be installed and the ROS node restarted (not merely replacing test scripts). Reference captures are freshly performed at 120 beams. If mBot CPU causes visible delays or errors, set `n_beams: 60`, rebuild/restart as necessary, and redo both captures.

## Reproduce the offline physics-free comparison

```bash
PYTHONPATH=. python tools/partial_doorway_check.py
PYTHONPATH=. python -m pytest -q test
```

For package install/relaunch steps see `START_HERE_LIVE_V2.md`. Test software cannot establish real mBot performance, because no physical sensors/ROS2 hardware were used.

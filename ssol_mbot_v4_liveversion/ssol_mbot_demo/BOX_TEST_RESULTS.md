# Classroom doorway/box validation for V2

**Status:** synthetic verification, not physical mBot measurements. No production code modifications were needed in this update.

This package includes extra regression tests in `test/test_doorway_box.py` and a parameter sweep in `tools/doorway_box_sweep.py`.

## Reproduce

From the `ssol_mbot_demo` folder, with Python, NumPy, and pytest available:

```bash
PYTHONPATH=. python -m pytest -q test/test_comparison.py test/test_doorway_box.py
PYTHONPATH=. python tools/doorway_box_sweep.py
```

## What the controlled geometry represents

- 60 equally spaced rays around 360 degrees (6-degree resolution)
- 1.2-meter-wide recessed doorway
- Scene A has the rear recess surface at x=3.5m; Scene B has the flat wall at x=3.2m
- The rest of the scan is identical in A and B
- A box replaces the range measurements on rays it blocks, at its specified position
- Live preferences reported after four identical synthetic scans, using V2's standard smoothing and likelihood temperature

| Condition | Baseline live P(B) | SSOL live P(B) |
| --- | ---: | ---: |
| A unobstructed | 0.073 | 0.071 |
| Exact B panel / box 1.0m wide at x=3.2m | 0.909 | 0.912 |
| Box 0.5m wide at x=3.2m | 0.282 | 0.293 |
| Box 1.0m wide at x=2.8m | 0.501 | 0.501 |
| Box 1.0m wide at x=3.2m, lateral offset 0.5m | 0.666 | 0.653 |

With 100 independently generated Gaussian noise realizations (standard deviation 0.015m), the aligned box's baseline live P(B) ranged from 0.902 to 0.909.

### Interpretation

The independent-beam baseline is expected to prefer B when a box recreates the *same distances and angular span* as B's reference panel. A box that blocks fewer rays, sits significantly closer, or is off-center may not favor B. Real LiDAR results may differ due to occlusion edges, geometry, noise, reflectance and reference capture variability.

SSOL's posterior for the **presence of an occluder conditioned on A** is not the same as P(A). In this geometry SSOL can infer occlusion while *also* favoring B. The supplied code does **not** guarantee that SSOL will favor the correct scene more than the baseline. That is an experimental question; preserve negative results.

## Live demo checklist

1. Capture A from the clean recess and B with a flat panel, without moving the robot.
2. Verify that the references are distinct on at least a few selected rays (dashboard reports count).
3. Reset and start while the exact B panel is present. This is the positive control: baseline live P(B) should increase.
4. Reset, restore A, and place a wide box with the front face at roughly the B panel distance and spanning the distinguishing rays. Start another trial.
5. Move/remove the box while observing the **LIVE SCAN PREFERENCE** bars and active LiDAR points. The original accumulated belief may stay saturated.
6. Save and report both successes and failures honestly.

For a physical experiment, the preferred outcome (baseline favors B; SSOL correctly favors A) is **not guaranteed**, even with correct hardware and working code. If both models favor B, discuss why occlusion evidence may not outweigh the sharp fit to B's flat wall.

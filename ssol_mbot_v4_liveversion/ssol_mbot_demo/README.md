# VERSION 4 (latest): Adaptive reference-cluster diagnostic

**Read `START_HERE_V4.md` before running.** Changes from Version 3: stronger
live display sensitivity (0.70 instead of 0.35), and an optional SECONDARY
region-of-interest (ROI) analysis selected automatically from the captured A/B
references. The original whole-scan baseline, SSOL likelihoods, history-based
results, /scan capture services, and robot safety behavior are unchanged.

**The ROI is not a retuned SSOL or a new particle filter.** It compares the same
models using a controlled *counterfactual*, setting hypothesis B's expected ranges
equal to A's OUTSIDE the selected reference region. This isolates the
hypotheses' contrast near the most contiguous A/B reference difference, while
preserving cyclic 120-beam geometry and using all live scan readings. Those
ROI preference bars are labeled SECONDARY / diagnostic, and must not be
reported as whole-scan localization results. In particular this selection
cannot guarantee that SSOL will beat the baseline.

---

# One Occluder, Many Beams — classroom mBot demo

**ROS 2 Jazzy / stationary RPLidar A1 / no motor commands**

> **Version 2 (live UI): Start with [START_HERE_LIVE_V2.md](START_HERE_LIVE_V2.md).**
> The large probability bars now show **live, smoothed scan preferences**, while the original
> cumulative beliefs are shown separately and kept in CSV. The A/B captures and ROS
> services are unchanged. Opening `/ssol_demo/image` in rqt shows the updated dashboard.


This package uses the team's actual `BeamMixture` and `SSOL` likelihood implementations from `robot_perception-main/twinwings/likelihoods.py` (copied unmodified into `ssol_mbot_demo/likelihoods.py`). It borrows the mBot class exercise's ROS 2 package structure, `/scan` best-effort subscription, launch style, and `rqt_image_view` workflow.

**What this does:** It compares the two scan likelihoods live against two *captured, unobstructed* LiDAR reference scans: scene A (the true scene, with a recess or distinguishing feature) and B (a similar alternative scene with a flat wall). Both use equal initial priors and receive identical scan updates. The dashboard displays responsive, **tempered scan-level two-hypothesis preferences** as its main bars and retains the original accumulated probabilities as a smaller diagnostic. SSOL's posterior over occluded beams is also visualized. Each trial generates a CSV log.

**What this is *not*:** The project team's full moving-robot, 500-particle MCL with a physically surveyed Twin Wings map. Static reference scans approximate the two map raycasts, and **the robot must not move** during captures or the trial. The demonstration isolates the observation-model question, but it is not a quantitative validation of the MCL claims. For the full MCL test, adapt your existing `ros/mcl_node.py` to an accurately measured physical map and verify odometry/TF alignment before moving the robot.

## Physical layout (plan before class)

Use a **single stationary position** for the mBot, marked with tape. Point it toward a **recessed doorway or wall feature** that is visible to its 2D LiDAR. Prepare a movable lightweight **flat panel** that can turn the feature into a more uniform wall at roughly the depth of the near face of a cardboard box.

- **A (reference / real condition):** recessed/open feature, no occluder; capture reference A.
- **B (alternative hypothesis):** without moving or rotating the mBot, put the flat panel where the alternative wall would be; capture reference B. Remove the panel.
- **Test:** restore A and put the cardboard box directly in front of the distinguishing feature, near the B-wall line. Start test with the box already in place, wait a few seconds, then remove it and see how both models change.

You are physically switching scene geometry to simulate two aliased map hypotheses while keeping the mBot stationary. This is safer and easier than building two nearly identical rooms. **Do not claim it is the full Twin Wings experiment.** The box may make *both* approaches choose the wrong hypothesis, consistent with the project's preliminary finding. A failure to outperform the baseline is legitimate evidence, not a software error.

### Notes for reliable results

- Use a box broad enough to cover several selected 6-degree beams (60-beam mode), ideally at a few meters' distance. A thin chair leg may not intersect any selected beams.
- **Do not move the robot** between A and B captures, or during the live trial. Even a small yaw change breaks range alignment. Keep spectators clear of the LiDAR plane and the reference scenes during capture.
- Place the occluding box where the wrong-scene reference predicts a wall; otherwise both models may correctly favor A, which is also informative.
- Choose two mostly identical scenes. If the panel changes half the scan rather than a narrow sector, the reference hypotheses are not properly aliased and the demo answers a different question.
- Full 360-degree `/scan` is required. All other ROS nodes (camera and YOLO) are optional for this demonstration.

## 1. Install onto the robot

On your computer, unzip `ssol_mbot_demo.zip` next to your shell, then run:

```bash
ssh mbot@192.168.3.1
# In a different terminal on your own computer, within the unzip location:
scp -r ./ssol_mbot_demo mbot@192.168.3.1:~/team_ws/src/
```

On the **mBot SSH terminal**:

```bash
source /opt/ros/jazzy/setup.bash
cd ~/team_ws
colcon build --packages-select ssol_mbot_demo --symlink-install
source ~/team_ws/install/setup.bash
ros2 pkg prefix ssol_mbot_demo
```

Your ROS install already needs `rclpy`, `numpy`, OpenCV, `cv_bridge`, `sensor_msgs`, `std_msgs`, and `std_srvs`, which are present or used in the class LiDAR/YOLO practice environment. If a dependency is missing, ask the TA to install the matching ROS Jazzy package rather than using unverified pip packages on the robot.

## 2. Start the sensor and demo (three terminals on mBot)

**Terminal 1 — LiDAR bringup:**

```bash
source ~/mbot_ws/install/setup.bash
ros2 launch mbot_bringup mbot_bringup.launch.py
```

**Terminal 2 — Comparison node:**

```bash
source /opt/ros/jazzy/setup.bash
source ~/team_ws/install/setup.bash
ros2 launch ssol_mbot_demo demo.launch.py
```

**Terminal 3 — Operator service commands:**

```bash
source /opt/ros/jazzy/setup.bash
source ~/team_ws/install/setup.bash
ros2 topic echo /scan --once
ros2 service list | grep ssol_demo
```

**NoMachine terminal — Display:**

```bash
source ~/team_ws/install/setup.bash
ros2 run rqt_image_view rqt_image_view
```

Refresh the dropdown and select `/ssol_demo/image`. The live image is an overhead display of LiDAR points: **teal = live scan**, **gray = clean reference**, **orange = rays SSOL associates with an occlusion under hypothesis A**. The large **LIVE** bars display normalized, tempered, smoothed `P(A)` and `P(B)` from recent scans; the historical, potentially overconfident probabilities appear separately below. If NoMachine cannot display the image, watch the status stream:

```bash
ros2 topic echo /ssol_demo/status
```

## 3. Run a trial (Terminal 3)

**A. Capture CLEAN scene A, with no box:**

```bash
ros2 service call /ssol_demo/capture_a std_srvs/srv/Trigger '{}'
```

Wait until Terminal 2 says `Reference A captured` (8 LiDAR scans by default).

**B. With the robot still stationary, insert the FLAT PANEL; capture scene B:**

```bash
ros2 service call /ssol_demo/capture_b std_srvs/srv/Trigger '{}'
```

Wait until `Reference B captured`. Then remove the panel and **restore scene A**.

**C. Put the BOX in front of scene A's identifying feature before starting.** Now call:

```bash
ros2 service call /ssol_demo/start std_srvs/srv/Trigger '{}'
```

Hold the box for 5–10 seconds; then remove it and leave the robot stationary. Compare the two bars and watch whether the correct hypothesis A recovers. The script logs the **first commitment at 0.95** even if posterior probabilities later flip (the report's distinction between commitment and recovery).

**D. To pause and reset while retaining the two reference scans:**

```bash
ros2 service call /ssol_demo/reset std_srvs/srv/Trigger '{}'
```

Then prepare a new scene (box, chair, no obstacle), call `/start` again, and collect a new run. `reset` does not re-capture A/B.

**E. Save references and flush data:**

```bash
ros2 service call /ssol_demo/save std_srvs/srv/Trigger '{}'
```

Results are in `~/ssol_demo_runs/trial_*.csv`; the clean reference scans are in `~/ssol_demo_runs/references_60_beams.npz`. Transfer them to your computer:

```bash
# On your own computer:
scp -r mbot@192.168.3.1:~/ssol_demo_runs ./
```

## 4. What you should explain to the class

> We captured two clean LiDAR reference hypotheses, A with an identifying recess and B with a flat wall. Both likelihood models observed the same mBot scan. We then placed a box in front of the feature to create a correlated occlusion. The SSOL likelihood estimates which adjacent beams share an occluder, while the independent-beam model scores each beam individually. We compare the two hypotheses' probabilities and whether either model chooses the wrong scene. In our progress report SSOL correctly recognized the box's occlusion but often still chose the wrong wing, because the box happened to match the wrong wing's wall. This live demo tests the same *mechanism*, not the full moving-robot MCL experiment.

**Metric interpretation:** LIVE `P(A)=0.9` is a deliberately tempered and smoothed score comparing **the two hypothesized reference scenes under the models' assumptions**, not a calibrated 90% chance that the real robot is physically in Wing A. The original accumulated posterior is preserved separately and can become overconfident. P(occlusion | A) is the occlusion-mask posterior within the SSOL model, not a ground-truth obstacle-detector score. With a two-reference model, measurements are treated as independent across time; probabilities can become overly confident. `likelihood_scale` is **1.0 by default**, matching the report's exponent-one comparisons.

**Fairness:** both models get the same scan, the same references, the same prior and commitment threshold. The only difference is the likelihood function. There is no supervised object recognition or YOLO involved.

## 5. If you run into trouble

| Symptom | What to check |
|---|---|
| `Waiting for /scan` | Is `mbot_bringup` still running? `ros2 topic echo /scan --once` |
| `Cannot process scan: SSOL requires ~360-degree scan` | `/scan` is partial-FOV; a cyclic sector prior is not appropriate. Ask TA about full-scan data. |
| Image not in dropdown | `rqt_image_view` refresh; verify `ros2 topic list | grep ssol_demo`; ensure NoMachine desktop terminal shares the sourced ROS environment. |
| Both methods instantly pick B | This is an expected possible outcome for a box flush with B's wall line, as in the progress report. Check two clean references and avoid accidental pose change. |
| SSOL seems slow | Reduce image output rate: edit `max_processing_hz` in `config/demo.yaml` to 2.0; keep 60 selected beams. |
| `capture_a/b` returns a message immediately | It **starts** collection; wait for the node to log the completed 8-scan capture before changing the scene. |
| Wrong classroom references after restart | `load_saved_references: false` by default. Re-capture for each setup, even if an older `.npz` exists. |
| File already exists in workspace | Delete only the old `~/team_ws/src/ssol_mbot_demo` package folder, not the workspace or other packages. |

## 6. Scope and reproducibility

This package has **no autonomous movement** and never publishes `/cmd_vel`. Keep the mBot stable. Log file names contain local timestamps. The source `likelihoods.py` is a byte-identical copy of the team's uploaded implementation. The model was smoke-tested without ROS. It has **not** been tested on your real mBot hardware or its exact ROS image/scan configuration; validate topic names, dependency availability, and image display before the class.

**Optional further research:** compare the full original `MCL` and paired particle filter on a physical Twin Wings layout. That requires a measured map and a reliable `map`/`odom`/`laser` transform. Do not reuse the simulated 7×5 m room geometry on an unmatched real classroom and interpret the resulting posterior as localization accuracy.

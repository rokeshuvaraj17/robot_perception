> **Version 3 update:** The YAML default is now 120 beams and the live graphic adds A-like/B-like reference-beam counts and the live B-preference gap. See `PARTIAL_OCCLUSION_CLASSROOM.md`. Original likelihood functions remain unchanged.

# One Occluder, Many Beams — Live v2

**Same classroom A/B experiment. New live probabilities and continuously updating graphic.**

## What changed (compared with the original ZIP)

- The main bars in `/ssol_demo/image` now display **LIVE** two-hypothesis model preferences from the latest processed LiDAR scan, with light smoothing so a new obstruction can change the bars within a few scans. Both bar segments and the numeric `P(A)`/`P(B)` labels update whenever a new processed `/scan` arrives (up to **5 times per second** by default). Orange/teal LiDAR points also update.
- A small **ORIGINAL ACCUMULATED BELIEF** line retains the previous algorithm for comparison. This is the one that tended to get stuck at P(A)=1.000.
- `Reference difference: N/60 beams >15 cm` helps diagnose whether your stored A and B are distinct enough. Orange rings mark reference beams that differ.
- A `/scan` pause longer than two seconds now visibly flags **STALE /scan** rather than leaving a frozen view that looks live.
- CSV rows record historical, live-smoothed, and single-scan probabilities plus raw per-hypothesis log-likelihoods. `/ssol_demo/live_masses` publishes the four live values (baseline A/B, SSOL A/B). The existing `/ssol_demo/masses` remains the **historical** values for backward compatibility.
- Starting a **new capture A** now clears the previous A/B pair to prevent accidentally combining a new A with an old B. `/reset` still keeps the current complete pair and simply starts a new trial.
- The `BeamMixture` and `SSOL` likelihood classes in `likelihoods.py` are unchanged.

**Caution:** LIVE P(A)/P(B) are *tempered, normalized, lightly smoothed model preferences*, not calibrated probabilities that the robot is physically in one wing. The original cumulative probabilities and likelihoods remain in the CSV for your research. This is a stationary two-reference experiment, not moving-robot MCL. Improvements over the baseline are **not guaranteed**.

## Upgrade on the same mBot

Your working LiDAR in **Terminal 1** can remain running. **Stop the old SSOL demo in Terminal 2 with Ctrl+C**, then copy this ZIP's `ssol_mbot_demo` directory onto the same robot's `~/team_ws/src/ssol_mbot_demo` directory.

**On Windows PowerShell, from the directory containing the newly extracted `ssol_mbot_demo` folder:**

```powershell
scp -r .\ssol_mbot_demo mbot@192.168.3.1:~/team_ws/src/
```

**On the mBot in Terminal 2:**

```bash
source /opt/ros/jazzy/setup.bash
cd ~/team_ws
colcon build --packages-select ssol_mbot_demo --symlink-install
source ~/team_ws/install/setup.bash
ros2 launch ssol_mbot_demo demo.launch.py
```

If your robot has a different IP, substitute it. Confirm the new dashboard says **LIVE SCAN PREFERENCE**. The old version says only **Beam baseline / SSOL** bars at the bottom.

**In Terminal 3:**

```bash
source /opt/ros/jazzy/setup.bash
source ~/team_ws/install/setup.bash
ros2 topic echo /scan --once
ros2 topic echo /ssol_demo/live_masses --once
```

`/ssol_demo/live_masses` only begins publishing after the experiment starts; the second command will wait until then. You can skip it during reference capture.

**In Terminal 4:**

```bash
source ~/team_ws/install/setup.bash
ros2 run rqt_image_view rqt_image_view
```

In rqt, choose `/ssol_demo/image` (refresh the topic menu or reopen rqt if an old view stays blank). Maximize the viewer so the two plots and updated bars are easy to see. No new display software is required.

## Best in-class demonstration (5–7 minutes)

1. Keep the mBot stationary. Find a recessed feature aligned with its **LiDAR scanning plane** and a lightweight flat panel. Arrange for only **3–10 of the 60 sampled beams** to differ between A and B; this is a target, not a hard requirement.
2. Clear the area. With **Scene A exposed**, call:
   ```bash
   ros2 service call /ssol_demo/capture_a std_srvs/srv/Trigger '{}'
   ```
   Wait for **`Reference A captured`** (eight scans). This starts a new clean A/B pair.
3. Without moving the mBot, put the **flat B panel** exactly where you want the alternative wall. Call:
   ```bash
   ros2 service call /ssol_demo/capture_b std_srvs/srv/Trigger '{}'
   ```
   Wait for **`Reference B captured`**. The dashboard should report nonzero distinguishing beams. Remove the panel.
4. **Rehearse the easy control before using the box:** reset, put the B panel back in its captured position, then start:
   ```bash
   ros2 service call /ssol_demo/reset std_srvs/srv/Trigger '{}'
   ros2 service call /ssol_demo/start std_srvs/srv/Trigger '{}'
   ```
   With the panel present, LIVE P(B) should rise after several scans. Remove the panel; LIVE P(A) should rise. This verifies that A/B references are meaningful.
5. Reset, restore open A, and put the **box** whose leading surface is near the previously recorded B-panel line. Start the trial with the box already present:
   ```bash
   ros2 service call /ssol_demo/reset std_srvs/srv/Trigger '{}'
   ros2 service call /ssol_demo/start std_srvs/srv/Trigger '{}'
   ```
   Hold for 5–10 seconds, then remove it. Watch both **LIVE** bars react and the orange SSOL occlusion rays. It is valid for both models to prefer B.
6. Stop and save:
   ```bash
   ros2 service call /ssol_demo/reset std_srvs/srv/Trigger '{}'
   ros2 service call /ssol_demo/save std_srvs/srv/Trigger '{}'
   ls -lh ~/ssol_demo_runs/
   ```

A `/reset` retains captured A/B so you can rerun the box experiment. To create a **completely different** reference pair, call `/capture_a`, then `/capture_b` again.

## How to read the new screen

- Teal dots: **latest LiDAR points**, updated on each processed `/scan`.
- Gray dots: A or B clean saved reference; **orange rings** identify beams with a reference difference >15 cm.
- Orange rays, left A plot: beams SSOL currently marks as occluded (conditional on hypothesis A).
- Maroon bar segment: LIVE preference for A; orange bar segment: LIVE preference for B.
- `SSOL P(occlusion | A)`: whether a shared occluder is supported **if A were true**. It can be high even if SSOL's live P(B) is higher.
- `ORIGINAL ACCUMULATED BELIEF`: historical probability from the original demo, retained to illustrate overconfidence. It may remain P(A)=1.000 while the live bars correctly shift to B and back.
- A strong baseline preference for B is **not guaranteed** merely because the box moves closer to the robot. B predicts very specific range distances and angles.

## Tuning (only if needed during rehearsal)

In `~/team_ws/src/ssol_mbot_demo/config/demo.yaml`:

- `max_processing_hz: 5.0` — maximum LiDAR visualization and inference rate. Try `3.0` if the mBot desktop lags; try `6.0` only if it handles the workload.
- `live_likelihood_scale: 0.35` — adjusts contrast of LIVE bars (applied to one scan and divided by how many beams distinguish A/B). Try **0.15** if LIVE results are always extreme. Try **0.6** if they are always near 0.5 despite visibly distinct references.
- `live_smoothing_alpha: 0.75` — larger means faster reaction, smaller means smoother response. Try **0.9** for near-immediate changes or **0.5** to reduce rapid jitter.

After editing the installed package's YAML, stop Terminal 2, rebuild with `colcon build --packages-select ssol_mbot_demo --symlink-install`, source `~/team_ws/install/setup.bash`, and relaunch it. Capture new references afterward; don't assume old references will load.

**If B panel fails the control test:** Don't tune the probability display first. Check that the view says `Reference difference: N/60` where N>0, place the *same* panel in the *same* location, keep robot motionless, and make sure `/scan` keeps publishing. If panel control works but the box test doesn't, the box likely doesn't resemble reference B.

## Actual test status

Unit/integration tests run without ROS using the real original likelihood models and the new OpenCV renderer. The preview files in this package are **synthetic illustrations generated by the actual visualization code**; they are not mBot recordings or verified classroom results. The ROS node must still be rebuilt and run on a Jazzy mBot with `/scan`, OpenCV, and `cv_bridge` to validate real-world behavior.

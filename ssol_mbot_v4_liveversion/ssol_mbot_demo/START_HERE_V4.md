# SSOL mBot Version 4: NoMachine setup and in-class procedure

## What changed

- Default `live_likelihood_scale` is **0.70**, versus 0.35 in V3. This makes both
  live display preferences more visually responsive but does **not** change
  either underlying measurement model or make either more accurate.
- The image adds **SECONDARY: AUTO-SELECTED ROI** bars. Once A and B have been
  captured, a reproducible algorithm selects the longest cluster of neighboring
  beams whose saved ranges differ by more than 15 cm. It bridges isolated
  one-beam gaps and includes two neighboring beams either side for context.
  If fewer than three distinguishing beams occur together, ROI turns off.
- ROI markers are green/olive circles on BOTH polar plots. This region is chosen
  solely from the *saved references*, never selected to maximize any result from
  the live box trial. When you capture a new A/B pair, it is recalculated.
- ROI model scores are separate diagnostics. In the ROI analysis only, we make
  hypotheses A and B identical **outside** that region, preserving the original
  360-degree beam order and SSOL mask model. Same live LiDAR scan is given to
  both models. Interpret these as local model preference, NOT calibrated P(A).
- Whole-scan LIVE preference, original cumulative belief, /scan subscription,
  existing services, CSV, and original `BeamMixture`/`SSOL` likelihoods remain.
- ROI values and likelihoods are appended to the trial CSV for analysis.

## New robot: transfer and install

On your **Windows PC** in Downloads (adjust path and robot IP as appropriate):

```powershell
Expand-Archive .\ssol_mbot_v4_auto_region.zip -DestinationPath .\ssol_v4 -Force
scp -r .\ssol_v4\ssol_mbot_demo mbot@192.168.3.1:~/team_ws/src/
```

Important: if `~/team_ws/src/ssol_mbot_demo` exists on the robot, this
`scp` merges/replaces matching source files. The existing ROS2 package name
stays `ssol_mbot_demo`, so you do NOT need to change topic/service names.

On mBot NoMachine, **Terminal 2** (stop older demo with Ctrl+C first):

```bash
cd ~/team_ws
source /opt/ros/jazzy/setup.bash
colcon build --packages-select ssol_mbot_demo --symlink-install
source ~/team_ws/install/setup.bash
ros2 launch ssol_mbot_demo demo.launch.py
```

Keep the already-working LiDAR process running in **Terminal 1**, or first
verify `/scan` in another terminal:

```bash
ros2 topic echo /scan --once
```

The **Terminal 3** control shell also needs `source ~/team_ws/install/setup.bash`.
In **Terminal 4**:

```bash
source ~/team_ws/install/setup.bash
ros2 run rqt_image_view rqt_image_view
```

Choose `/ssol_demo/image`; maximize this window and use the viewer's Zoom
controls to see the entire taller V4 dashboard (1120 x 1015 pixels).

## A/B setup, control trials, and the box experiment

Your exact test is about 5 feet from an approximately 2-foot doorway:

1. Keep the mBot completely stationary. Expose the doorway/recess.
   Capture **A**:

   ```bash
   ros2 service call /ssol_demo/capture_a std_srvs/srv/Trigger '{}'
   ```

   Wait for confirmation that eight scans were captured.
2. Place the corkboard across the whole doorway at the LiDAR's measurement
   height. Capture **B**:

   ```bash
   ros2 service call /ssol_demo/capture_b std_srvs/srv/Trigger '{}'
   ```

   Wait for the complete reference. The terminal logs reference difference
   count and selected ROI size. Look for olive/green rings on the plots.
3. **Positive control B:** Keep corkboard in exactly the captured position.
   Start and verify the *WHOLE SCAN* baseline favors B:

   ```bash
   ros2 service call /ssol_demo/start std_srvs/srv/Trigger '{}'
   ```

   Stop this control trial:

   ```bash
   ros2 service call /ssol_demo/reset std_srvs/srv/Trigger '{}'
   ```

4. **Positive control A:** Remove corkboard, leave doorway completely open.
   Start again; the whole-scan baseline should favor A, then reset.
5. **Box trial:** Restore A and place a 1–1.5-foot wide box so it blocks SOME
   but not all doorway beams. Start with box in place; shift or rotate it slowly.
   Compare the WHOLE SCAN bars and the SECONDARY ROI bars separately, and
   count A-like versus B-like beams. Remove box and observe recovery.
6. Reset to close the trial CSV and save references:

   ```bash
   ros2 service call /ssol_demo/reset std_srvs/srv/Trigger '{}'
   ros2 service call /ssol_demo/save std_srvs/srv/Trigger '{}'
   ls -lh ~/ssol_demo_runs/
   ```

7. To change to a different corner or move the robot, reset then recapture
   **both** A and B. `reset` alone keeps the old reference pair; `capture_a`
   clears the old pair and starts a fresh setup.

## Reading the graphic

- **LIVE SCAN PREFERENCE** = all 120 beams; original baseline and SSOL
  likelihoods, with a tempered normalized score and smoothing. This is the
  primary *whole-scan* comparison.
- **Baseline P(B) − SSOL P(B)** = advantage in the WHOLE-SCAN live display.
  Positive means SSOL assigned a lower preference to B in that scan.
- **SECONDARY: AUTO-SELECTED ROI** = controlled, reference-driven local
  diagnostic. It is intentionally not equivalent to the full-scan hypothesis
  likelihood: outside-region B reference is replaced with A to isolate local
  A/B contrast. BOTH models get the same altered hypothesis pair.
- **SSOL P(occlusion | A)** = estimated probability of a sector occlusion
  conditional on A; can be high even if SSOL prefers B overall.
- **Original accumulated belief** = historical mass that can saturate quickly.
  Do not confuse this with the responsive live bars.

**Do not claim the algorithm worked because the ROI gap is larger or the display
scale was increased.** A real result requires comparisons over repeated trials
and reporting the original whole-scan likelihoods/commitments, ideally along
with the data from `~/ssol_demo_runs/`.

## Configuration (optional)

In `~/team_ws/src/ssol_mbot_demo/config/demo.yaml`:

```yaml
n_beams: 120
live_likelihood_scale: 0.70
live_smoothing_alpha: 0.75
focus_enabled: true
focus_min_distinct_beams: 3
focus_context_beams: 2
max_processing_hz: 5.0
```

Restart/rebuild to apply a changed config. If your LiDAR/CPU freezes, check
`/scan` and the terminal before lowering `n_beams` to 60. If preferences
saturate with 0.70, reduce `live_likelihood_scale` to 0.35. Always report
which settings were used when interpreting the displayed values.

## Verification on non-ROS computer

```bash
PYTHONPATH=. python -m pytest -q test/
PYTHONPATH=. python tools/offline_node_smoke.py
```

Physical ROS2/mBot performance cannot be verified from these offline checks.

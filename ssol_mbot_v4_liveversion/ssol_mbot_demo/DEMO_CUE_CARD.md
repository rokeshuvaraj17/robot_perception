# # 5-minute live-demo cue card (v2)

**Say:** "This is a controlled test of our observation models, not full moving-robot localization. A and B are two clean map hypotheses. Our challenge is that a single box can make the true scene look like the wrong one."

1. `mbot_bringup` must be publishing `/scan` (robot **stationary**).
2. Start `ros2 launch ssol_mbot_demo demo.launch.py`, show `/ssol_demo/image` in `rqt_image_view`.
3. Clean recessed Scene A -> `/ssol_demo/capture_a` -> wait for 8 scans.
4. Put a flat panel where the alternative wall would be -> `/capture_b` -> wait for 8 scans -> remove flat panel.
5. Return to scene A; put **cardboard box** in front of recess, close to B-wall line -> `/ssol_demo/start`.
6. Hold box 5-10s -> remove it. Observe **LIVE** baseline vs SSOL P(A) and P(B) bars (they should change after a few scans); show orange SSOL suspected occlusion rays. Compare the old cumulative readouts for historical overconfidence.
7. `/ssol_demo/reset` (pause and preserve captures). `/ssol_demo/save` writes metadata and flushes latest CSV.

**Interpret carefully:**
- SSOL identifying occluded beams is different from the filter selecting the true scene.
- A wrong commitment can happen immediately and a correct belief can return later.
- Equal (or worse) scores for SSOL are valid observations and are consistent with your progress report.
- Two reference scans are not a surveyed map, and this demo is not a physical MCL experiment.

**Most useful oral explanation:** "Our progress report found that SSOL identifies the box occlusion but the wrong wall is a sharper range match. We are testing that failure mechanism on real LiDAR without moving the robot."

**Rehearsal:** do a flat-panel B trial first: reset, position B panel, /start, confirm LIVE P(B) rises; remove B panel, confirm LIVE P(A) rises. Then reset and do the cardboard box trial. Large live bars are **tempered + smoothed preferences**, not calibrated localization probabilities.

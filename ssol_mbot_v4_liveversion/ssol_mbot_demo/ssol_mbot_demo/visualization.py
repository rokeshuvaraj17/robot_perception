"""ROS-independent OpenCV dashboard for the live mBot comparison.

Kept separate from the ROS node so the actual image can be generated and tested
without an mBot, rclpy or cv_bridge. Color tuples are BGR, not RGB.
"""
from __future__ import annotations

import cv2
import numpy as np

TEAL = (205, 178, 40)
ORANGE = (20, 140, 245)
MAROON = (75, 35, 130)
DARK = (57, 51, 50)
GRAY = (145, 147, 150)
LIGHT = (229, 228, 225)
FOCUS = (114, 124, 24)  # high-contrast olive marker for reference-selected region


def _txt(img, text, x, y, size=0.5, color=DARK, thick=1):
    cv2.putText(img, str(text), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                size, color, thick, cv2.LINE_AA)


def _polar(img, x0: int, y0: int, z, reference, title: str, n_beams: int,
           occluded=None, differences=None, focus=None):
    center = (x0, y0)
    _txt(img, title, x0 - 213, 168, 0.68, MAROON, 2)
    for r in (90, 180):
        cv2.circle(img, center, r, LIGHT, 1, cv2.LINE_AA)
    cv2.line(img, (x0-180, y0), (x0+180, y0), LIGHT, 1, cv2.LINE_AA)
    cv2.line(img, (x0, y0-180), (x0, y0+180), LIGHT, 1, cv2.LINE_AA)
    cv2.circle(img, center, 6, MAROON, -1, cv2.LINE_AA)
    angles = 2.0 * np.pi * np.arange(n_beams, dtype=float) / n_beams

    if reference is not None:
        for i, theta in enumerate(angles):
            r = float(reference[i])
            if not np.isfinite(r):
                continue
            scaled = min(r, 6.0) * 30.0
            xy = (int(x0 + scaled*np.cos(theta)), int(y0 - scaled*np.sin(theta)))
            cv2.circle(img, xy, 3, (162, 161, 163), -1, cv2.LINE_AA)
            if differences is not None and bool(differences[i]):
                cv2.circle(img, xy, 6, ORANGE, 1, cv2.LINE_AA)
            if focus is not None and bool(focus[i]):
                cv2.circle(img, xy, 8, FOCUS, 1, cv2.LINE_AA)

    for i, theta in enumerate(angles):
        r = float(z[i])
        if not np.isfinite(r):
            continue
        scaled = min(r, 6.0)*30.0
        xy = (int(x0 + scaled*np.cos(theta)), int(y0-scaled*np.sin(theta)))
        flagged = occluded is not None and float(occluded[i]) >= 0.5
        if flagged:
            cv2.line(img, center, xy, ORANGE, 2, cv2.LINE_AA)
        cv2.circle(img, xy, 4, ORANGE if flagged else TEAL, -1, cv2.LINE_AA)


def _bar(img, y: int, label: str, mass: np.ndarray):
    p_a = float(np.clip(mass[0], 0, 1))
    p_b = float(np.clip(mass[1], 0, 1))
    x1, x2 = 240, 722
    _txt(img, label, 44, y+1, 0.62, DARK, 2)
    cv2.rectangle(img, (x1,y-19), (x2,y+7), (229,229,229), -1)
    split = int(round(x1 + (x2-x1)*p_a))
    if split > x1:
        cv2.rectangle(img, (x1,y-19), (split,y+7), MAROON, -1)
    if split < x2:
        cv2.rectangle(img, (split,y-19), (x2,y+7), ORANGE, -1)
    _txt(img, f'P(A)={p_a:.3f}', 746, y, 0.56, MAROON, 2)
    _txt(img, f'P(B)={p_b:.3f}', 927, y, 0.56, DARK, 1)


def render_dashboard(z, n_beams: int, ref_a=None, ref_b=None, result=None,
                     running=False, status='', capture_target=None, tau=0.95,
                     live_scale=0.70, live_alpha=0.75, stale=False,
                     focus_mask=None, focus_n_distinct=0, focus_span_beams=0):
    """Render one dashboard frame. Updated data gives updated bars and points."""
    img = np.full((1015, 1120, 3), 249, dtype=np.uint8)
    _txt(img, 'ONE OCCLUDER, MANY BEAMS - LIVE mBOT', 42, 47, .92, MAROON, 2)
    cv2.line(img, (43,65), (1077,65), ORANGE, 4, cv2.LINE_AA)
    ready = ref_a is not None and ref_b is not None
    if stale:
        mode = 'STALE /scan - check LiDAR'
    elif capture_target is not None:
        mode = 'CAPTURING REFERENCE A' if capture_target == 0 else 'CAPTURING REFERENCE B'
    elif running:
        mode = 'RUNNING - LIVE UPDATES'
    else:
        mode = 'READY - call /start' if ready else 'CAPTURE REFERENCES A + B'
    _txt(img, mode, 42, 100, .65, ORANGE if stale else DARK, 2)
    _txt(img, f'{n_beams} selected beams   |   stationary robot   |   no driving', 554, 99, .48, GRAY)

    count = 0
    diff_mask = np.zeros(n_beams, dtype=bool)
    if ready:
        fa, fb = np.isfinite(ref_a), np.isfinite(ref_b)
        diff_mask = (fa ^ fb) | (fa & fb & (np.abs(np.where(fa, ref_a, 0) - np.where(fb, ref_b, 0)) > 0.15))
        count = int(diff_mask.sum())
        if count == 0:
            _txt(img, 'WARNING: A and B look identical to the selected LiDAR beams.', 44, 131, .55, ORANGE, 2)
        else:
            if result is not None:
                explanation = (f'Ref difference: {count}/{n_beams} | Current matching rays: '
                               f'A-like {result.distinct_a_like}, B-like {result.distinct_b_like}, '
                               f'other {result.distinct_other}')
                _txt(img, explanation, 44, 131, .53, DARK)
            else:
                _txt(img, f'Reference difference: {count}/{n_beams} beams >15 cm (orange rings)', 44, 131, .55, DARK)
    else:
        _txt(img, status[:99] if status else 'Capture A (open feature), then B (flat panel).', 44, 131, .53, DARK)

    selected_focus = result.focus_mask if result is not None else focus_mask
    n_focus = result.focus_n_distinct if result is not None else focus_n_distinct
    span = result.focus_span_beams if result is not None else focus_span_beams
    focus = selected_focus if n_focus else None
    if n_focus:
        _txt(img, f'Auto ROI: {n_focus} differing beams | '
             f'{span * 360. / n_beams:.0f} deg reference cluster',
             44, 152, .47, FOCUS, 1)
    occluded = result.occluded_beam_probability_a if result is not None else None
    _polar(img, 279, 376, z, ref_a, 'A: actual scene / recess', n_beams,
           occluded=occluded, differences=diff_mask if ready else None, focus=focus)
    _polar(img, 829, 376, z, ref_b, 'B: alternative / flat wall', n_beams,
           differences=diff_mask if ready else None, focus=focus)

    # Visible legend directly under each plot.
    cv2.circle(img, (53,585), 5, TEAL, -1)
    _txt(img, 'Live /scan', 65, 589, .45, DARK)
    cv2.circle(img, (183,585), 5, (162,161,163), -1)
    _txt(img, 'Saved reference', 196, 589, .45, DARK)
    cv2.circle(img, (390,585), 5, ORANGE, -1)
    _txt(img, 'SSOL suspected occlusion (A only)', 404, 589, .45, DARK)
    cv2.circle(img, (782,585), 7, FOCUS, 1)
    _txt(img, 'Auto-selected ROI', 797, 589, .43, DARK)

    if result is None:
        _txt(img, 'Waiting for both clean reference captures, then /start.', 46, 640, .65, MAROON, 2)
        _txt(img, status[:115], 46, 677, .50, DARK)
        _txt(img, 'Gray = reference points; teal = current scan; keep robot stationary.', 46, 728, .52, GRAY)
        return img

    _txt(img, 'LIVE SCAN PREFERENCE (tempered + smoothed; resets quickly when box moves)',
         42, 625, .57, MAROON, 2)
    _bar(img, 668, 'Beam baseline', result.baseline_live_mass)
    _bar(img, 708, 'SSOL', result.ssol_live_mass)

    _txt(img, f'SSOL P(occlusion | A) = {result.occlusion_probability_a:.2f}', 45, 748, .51, ORANGE, 2)
    b_gap = result.baseline_live_mass[1] - result.ssol_live_mass[1]
    _txt(img, f'Baseline P(B) - SSOL P(B) = {b_gap:+.3f}', 420, 748, .48, MAROON, 2)
    _txt(img, f'Latest scan #{result.update_index}', 884, 748, .45, GRAY)

    cv2.line(img, (42,776), (1074,776), LIGHT, 1, cv2.LINE_AA)
    _txt(img, 'SECONDARY: AUTO-SELECTED ROI (reference-based, diagnostic only)',
         42, 805, .54, FOCUS, 2)
    if result.focus_n_distinct:
        _txt(img, f'ROI: {result.focus_n_distinct} informative beams | current: '
             f'A-like {result.focus_a_like}, B-like {result.focus_b_like}, other {result.focus_other}',
             44, 829, .47, DARK)
        _bar(img, 866, 'ROI baseline', result.focus_baseline_live_mass)
        _bar(img, 903, 'ROI SSOL', result.focus_ssol_live_mass)
    else:
        _txt(img, 'No contiguous cluster of >=3 distinguishing beams; ROI analysis off.',
             44, 853, .53, ORANGE, 2)

    _txt(img, 'ORIGINAL ACCUMULATED BELIEF (can become overconfident):', 44, 941, .47, MAROON, 1)
    _txt(img, f'Baseline P(A)={result.baseline_mass[0]:.3f}     SSOL P(A)={result.ssol_mass[0]:.3f}',
         615, 941, .46, DARK)

    def _commit(c):
        return 'none' if c is None else ('A' if c[0] == 0 else 'B') + f' / scan {c[1]}'
    _txt(img, f'Original first commit at {tau:.2f}: baseline {_commit(result.first_commit_baseline)}  |  '
         f'SSOL {_commit(result.first_commit_ssol)}', 44, 977, .46, DARK)
    _txt(img, f'Live settings: evidence={live_scale:g}, smoothing={live_alpha:g}', 772, 1001, .40, GRAY)
    return img

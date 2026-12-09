#!/usr/bin/env python3
"""Recreate the actual GUI with synthetic scans, without ROS/hardware."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from ssol_mbot_demo.comparison import TwoReferenceExperiment
from ssol_mbot_demo.visualization import render_dashboard

out = Path(__file__).resolve().parents[1] / 'preview_outputs'
out.mkdir(exist_ok=True)
exp = TwoReferenceExperiment()
a = np.full(60, 4.0)
b = a.copy()
a[:5] = 3.5
b[:5] = 3.2
exp.set_reference(0, a)
exp.set_reference(1, b)
for title, z, iterations in [
        ('01_A_open', a, 8),
        ('02_B_panel_or_box', b, 5),
        ('03_A_restored', a, 5)]:
    for _ in range(iterations):
        result = exp.step(z)
    img = render_dashboard(z, 60, a, b, result, running=True)
    path = out / (title + '.png')
    if not cv2.imwrite(str(path), img):
        raise RuntimeError(f'Failed to write {path}')
    print(f'{title}: baseline LIVE P(A)={result.baseline_live_mass[0]:.3f}, '
          f'SSOL LIVE P(A)={result.ssol_live_mass[0]:.3f}, saved {path}')
print('PREVIEW IS SYNTHETIC, NOT RECORDED MBOT DATA.')

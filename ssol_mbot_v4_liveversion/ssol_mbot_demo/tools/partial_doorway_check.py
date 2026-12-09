#!/usr/bin/env python3
"""Transparent offline demonstration of the partial-occlusion hypothesis.

Synthetic template scenes, not measured mBot data. 120-beam scan = 3-deg spacing.
A: rear recess at x=3.5m over 1.2m wide doorway.
B: flat panel at x=3.2m over same opening.
Box: front at x=3.2m, spans from doorway center to 1.6m on one side.
Thus four of seven doorway beams hit the box; three still reach the recess.
Two real likelihood models are unchanged; both use the same observations.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from ssol_mbot_demo.comparison import TwoReferenceExperiment


def make_case(n=120, box_width=1.6, box_center=0.8, box_x=3.2,
              doorway_width=1.2, flat_x=3.2, recess_x=3.5):
    theta = np.linspace(0, 2*np.pi, n, endpoint=False)
    signed_angle = np.arctan2(np.sin(theta),np.cos(theta))
    cos = np.cos(signed_angle)
    front = cos > 1e-8
    a = np.full(n,4.0)
    b = a.copy()
    door = front & (np.abs(flat_x*np.tan(signed_angle)) <= doorway_width/2)
    a[door] = recess_x/cos[door]
    b[door] = flat_x/cos[door]
    blocked = front & (np.abs(box_x*np.tan(signed_angle)-box_center) <= box_width/2)
    z = a.copy()
    z[blocked] = np.minimum(z[blocked],box_x/cos[blocked])
    return a, b, z, door, blocked


def run(n=120, noisy=False):
    a,b,z,door,blocked = make_case(n)
    if noisy:
        z=z+np.random.default_rng(39).normal(0,.015,n)
    ex=TwoReferenceExperiment(n_beams=n)
    ex.set_reference(0,a)
    ex.set_reference(1,b)
    for _ in range(4):result=ex.step(z)
    return result,door,blocked

if __name__=='__main__':
    for n in (60,120):
        r,door,blocked=run(n)
        print(f'{n} beams | doorway={door.sum()} | blocked={np.sum(door & blocked)} | '
              f'still visible={np.sum(door & ~blocked)}')
        print(f'  baseline P(B)={r.baseline_live_mass[1]:.3f} | '
              f'SSOL P(B)={r.ssol_live_mass[1]:.3f} | '
              f'P(occlusion|A)={r.occlusion_probability_a:.3f}')
        print(f'  A-like={r.distinct_a_like} B-like={r.distinct_b_like} '
              f'other={r.distinct_other}')

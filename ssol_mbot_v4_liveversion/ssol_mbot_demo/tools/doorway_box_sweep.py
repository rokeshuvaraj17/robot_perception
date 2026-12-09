#!/usr/bin/env python3
"""ROS-free geometry sanity check: a physical-looking box obscures a recessed wall.

All ranges synthetic: no assertion of real-world performance.
Use: python tools/doorway_box_sweep.py
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from ssol_mbot_demo.comparison import TwoReferenceExperiment

N=60
ANGLES = np.arctan2(np.sin(2*np.pi*np.arange(N)/N),np.cos(2*np.pi*np.arange(N)/N))
DOOR_HALF_WIDTH=0.60
X_FLAT=3.20
X_RECESS=3.50

def references():
    # All irrelevant directions are identical in A/B.
    a=np.full(N,4.0)
    b=a.copy()
    in_door=(np.cos(ANGLES)>0) & (np.abs(X_FLAT*np.tan(ANGLES))<=DOOR_HALF_WIDTH)
    a[in_door]=X_RECESS/np.cos(ANGLES[in_door])
    b[in_door]=X_FLAT/np.cos(ANGLES[in_door])
    return a,b,in_door

def box_scan(a, box_x, box_width, box_center_y=0.0):
    z=a.copy()
    in_box=np.abs(box_x*np.tan(ANGLES)-box_center_y)<=box_width/2
    in_forward=np.cos(ANGLES)>0
    hits=in_box & in_forward
    box_ranges=box_x/np.maximum(np.cos(ANGLES[hits]),1.e-8)
    z[hits]=np.minimum(z[hits],box_ranges)
    return z

def evaluate(z,a,b):
    ex=TwoReferenceExperiment(n_beams=N)
    ex.set_reference(0,a);ex.set_reference(1,b)
    for _ in range(4): r=ex.step(z)
    return r

if __name__=='__main__':
    a,b,door=references()
    print('60 rays @ 6 degrees; doorway width=1.2m; doorway beams=',np.flatnonzero(door).tolist())
    print(f'{"Situation":38} {"Baseline B":>12} {"SSOL B":>10} {"Occlusion|A":>12}')
    cases=[('Clean A',a),('Flat panel B',b),
            ('Box width 1.0m at 3.2m',box_scan(a,3.2,1.0)),
            ('Box width 0.5m at 3.2m',box_scan(a,3.2,0.5)),
            ('Box width 1.0m at 2.8m',box_scan(a,2.8,1.0)),
            ('Box width 1.0m at 3.2m, offset 0.5m',box_scan(a,3.2,1.0,0.5))]
    for name,z in cases:
        r=evaluate(z,a,b)
        print(f'{name:38} {r.baseline_live_mass[1]:12.3f} {r.ssol_live_mass[1]:10.3f} {r.occlusion_probability_a:12.3f}')
    rng=np.random.default_rng(13)
    results=[]
    for rep in range(100):
        z=box_scan(a,3.2,1.0)+rng.normal(0,0.015,N)
        rr=evaluate(z,a,b)
        results.append([rr.baseline_live_mass[1],rr.ssol_live_mass[1]])
    arr=np.array(results)
    print('100 trials, 15mm noise on all beams: baseline B',
          f'median={np.median(arr[:,0]):.3f}, range=[{np.min(arr[:,0]):.3f},{np.max(arr[:,0]):.3f}]')
    print('100 trials, 15mm noise on all beams: SSOL B',
          f'median={np.median(arr[:,1]):.3f}, range=[{np.min(arr[:,1]):.3f},{np.max(arr[:,1]):.3f}]')

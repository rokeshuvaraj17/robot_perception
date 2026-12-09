"""Regression tests for the box-at-doorway expectation (all synthetic)."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import numpy as np
from doorway_box_sweep import references,box_scan,evaluate


def test_exact_b_like_box_pushes_baseline_toward_b():
    a,b,door=references()
    assert int(door.sum())==3
    z=box_scan(a,3.2,1.0)
    assert np.allclose(z,b)
    r=evaluate(z,a,b)
    assert r.baseline_live_mass[1] > 0.75
    assert r.baseline_loglik[1] > r.baseline_loglik[0]


def test_clean_a_pushes_baseline_toward_a():
    a,b,_=references()
    r=evaluate(a,a,b)
    assert r.baseline_live_mass[0] > 0.75


def test_a_narrow_box_may_not_favor_b():
    a,b,_=references()
    z=box_scan(a,3.2,0.5)
    r=evaluate(z,a,b)
    assert r.baseline_live_mass[1] < 0.5


def test_a_too_close_box_is_not_the_flat_wall():
    a,b,_=references()
    z=box_scan(a,2.8,1.0)
    r=evaluate(z,a,b)
    assert r.baseline_live_mass[1] < 0.65


def test_noisy_box_still_favors_b_in_ideal_geometry():
    a,b,_=references()
    rng=np.random.default_rng(13)
    for _ in range(10):
        z=box_scan(a,3.2,1.0)+rng.normal(0,.015,len(a))
        r=evaluate(z,a,b)
        assert r.baseline_live_mass[1] > .70
        assert r.baseline_loglik[1] > r.baseline_loglik[0]

"""New tests for the *partial* occlusion the student actually wants to show."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import numpy as np
from partial_doorway_check import make_case,run
from ssol_mbot_demo.comparison import TwoReferenceExperiment
from ssol_mbot_demo.visualization import render_dashboard


def test_120_partial_occlusion_baseline_wrong_ssol_favors_a():
    r,door,blocked=run(120)
    assert door.sum()==7
    assert np.count_nonzero(door&blocked)==4
    assert np.count_nonzero(door&~blocked)==3
    assert .54 < r.baseline_live_mass[1] < .58
    assert .45 < r.ssol_live_mass[1] < .49
    assert r.baseline_live_mass[1] > .5 > r.ssol_live_mass[1]
    assert r.occlusion_probability_a > .98
    assert (r.distinct_a_like,r.distinct_b_like,r.distinct_other)==(3,4,0)


def test_60_partial_occlusion_gap_without_guaranteeing_right_choice():
    # One obstructed example at 60 beams, showing the gap can be small.
    a,b,z,door,blocked=make_case(60,box_width=1.8,box_center=0.6)
    ex=TwoReferenceExperiment(n_beams=60)
    ex.set_reference(0,a);ex.set_reference(1,b)
    for _ in range(4):r=ex.step(z)
    assert np.count_nonzero(door&blocked)==2
    assert np.count_nonzero(door&~blocked)==1
    assert r.baseline_live_mass[1] > r.ssol_live_mass[1]
    assert r.baseline_live_mass[1] > .6
    assert r.ssol_live_mass[1] > .5  # SSOL still wrong here: honest negative case


def test_all_door_beams_blocked_is_not_proof_of_ssol_improvement():
    a,b,z,door,blocked=make_case(120,box_width=3.,box_center=0.)
    assert np.all(blocked[door])
    ex=TwoReferenceExperiment(n_beams=120)
    ex.set_reference(0,a);ex.set_reference(1,b)
    for _ in range(4):r=ex.step(z)
    # No remaining clean doorway evidence: both can reasonably favor B.
    assert r.baseline_live_mass[1]>.5
    assert r.ssol_live_mass[1]>.5


def test_noise_in_partial_case_must_not_force_equal_probs():
    a,b,z,_,_=make_case(120)
    rng=np.random.default_rng(23)
    for _ in range(20):
        zz=z+rng.normal(0,0.015,120)
        ex=TwoReferenceExperiment(n_beams=120)
        ex.set_reference(0,a);ex.set_reference(1,b)
        for _ in range(4):r=ex.step(zz)
        assert r.baseline_live_mass[1]>.5
        assert r.ssol_live_mass[1]<.5
        assert r.baseline_live_mass[1]-r.ssol_live_mass[1]>.06


def test_live_graphic_mentions_matching_beams_and_advantage(monkeypatch):
    r,door,_=run(120)
    a,b,z,_,_=make_case(120)
    import ssol_mbot_demo.visualization as vis
    text=[]
    original=vis._txt
    def capture(img,s,x,y,*args,**kwargs):
        text.append(str(s))
        return original(img,s,x,y,*args,**kwargs)
    monkeypatch.setattr(vis,'_txt',capture)
    frame=render_dashboard(z,120,ref_a=a,ref_b=b,result=r,running=True)
    assert frame.shape==(1015,1120,3)
    assert any('A-like 3, B-like 4' in s for s in text)
    assert any('Baseline P(B) - SSOL P(B)' in s for s in text)
    assert any('P(A)=' in s for s in text)

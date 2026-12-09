"""V4 regression checks: region chosen from references, no performance cherry-picking."""
import numpy as np
from ssol_mbot_demo.comparison import (best_informative_region, informative_clusters,
                                       TwoReferenceExperiment)
from ssol_mbot_demo.visualization import render_dashboard


def reference_scene(n=120):
    a = np.full(n, 4.)
    b = a.copy()
    a[30:39] = 3.5
    b[30:39] = 3.2
    a[70:73] = 2.2
    b[70:73] = 2.5
    return a, b


def test_selects_longest_reference_cluster_ignores_unrelated_beams():
    a,b = reference_scene()
    region, count, span = best_informative_region(a,b)
    assert count == 9
    assert span == 9
    assert region[30:39].all()
    assert region[28:41].all()
    assert not region[70:73].any()
    assert region.sum() == 13


def test_clusters_wrap_around_zero_bearing():
    mask = np.zeros(120, dtype=bool)
    mask[[118,119,0,1,3,40,41]] = True
    cluster = informative_clusters(mask)[0]
    assert set([118,119,0,1]).issubset(set(cluster))
    assert len(cluster) == 6  # includes one-beam bridge between 1 and 3


def test_bridges_single_missing_reference_ray_without_inventing_difference():
    a = np.full(120, 3.)
    b = a.copy()
    b[9] = b[10] = b[12] = b[13] = 2.7
    region, count, span = best_informative_region(a,b)
    assert count == 4
    assert span == 5
    assert region[11]


def test_no_roi_if_reference_difference_not_clustered():
    a = np.full(120, 3.)
    b = a.copy()
    b[[0,25,50]] = 3.4
    region, count, span = best_informative_region(a,b)
    assert count == span == 0
    assert not region.any()


def test_focus_stays_fixed_when_scan_changes_and_preserves_whole_scan_models():
    a,b = reference_scene()
    exp = TwoReferenceExperiment(120, live_likelihood_scale=.70)
    baseline = TwoReferenceExperiment(120, live_likelihood_scale=.70,
                                       focus_enabled=False)
    for e in (exp,baseline):
        e.set_reference(0,a); e.set_reference(1,b)
    focus_original = exp.focus_mask.copy()
    for z in (a,b,np.full(120,2.8),a):
        r = exp.step(z)
        ctrl = baseline.step(z)
        assert np.array_equal(exp.focus_mask,focus_original)
        assert np.allclose(r.baseline_loglik,ctrl.baseline_loglik)
        assert np.allclose(r.ssol_loglik,ctrl.ssol_loglik)
        assert np.allclose(r.baseline_live_mass,ctrl.baseline_live_mass)
        assert np.allclose(r.ssol_live_mass,ctrl.ssol_live_mass)
        assert np.allclose(r.baseline_mass,ctrl.baseline_mass)
        assert np.allclose(r.ssol_mass,ctrl.ssol_mass)
        assert np.isclose(r.focus_ssol_live_mass.sum(),1.0)
        assert np.isclose(r.focus_baseline_live_mass.sum(),1.0)


def test_roi_updates_when_references_recaptured():
    a,b = reference_scene()
    exp = TwoReferenceExperiment(120)
    exp.set_reference(0,a);exp.set_reference(1,b)
    region = exp.focus_mask.copy()
    assert exp.focus_n_distinct == 9
    exp.clear_references()
    a2 = np.full(120, 2.5)
    b2 = a2.copy()
    b2[80:85] = 2.8
    exp.set_reference(0,a2);exp.set_reference(1,b2)
    assert exp.focus_n_distinct == 5
    assert not np.array_equal(exp.focus_mask,region)


def test_visualization_uses_selected_region_and_displays_separate_bars(monkeypatch):
    a,b=reference_scene()
    exp = TwoReferenceExperiment(120, live_likelihood_scale=.7)
    exp.set_reference(0,a);exp.set_reference(1,b)
    r = exp.step(b)
    import ssol_mbot_demo.visualization as vis
    seen=[]
    real=vis._txt
    def capture(img, text, *args, **kwargs):
        seen.append(str(text))
        return real(img,text,*args,**kwargs)
    monkeypatch.setattr(vis,'_txt',capture)
    image = render_dashboard(b,120,a,b,r, running=True, live_scale=.7)
    assert image.shape == (1015,1120,3)
    assert any('SECONDARY: AUTO-SELECTED ROI' in s for s in seen)
    assert any('ROI baseline' in s for s in seen)
    assert any('ROI SSOL' in s for s in seen)
    assert any('Baseline P(B) - SSOL P(B)' in s for s in seen)
    assert any('Auto ROI:' in s for s in seen)


def test_live_scale_increases_contrast_but_keeps_model_ranking():
    a,b = reference_scene()
    low=TwoReferenceExperiment(120,live_likelihood_scale=.35,live_smoothing_alpha=1)
    high=TwoReferenceExperiment(120,live_likelihood_scale=.70,live_smoothing_alpha=1)
    for ex in (low,high):
        ex.set_reference(0,a);ex.set_reference(1,b)
    l=low.step(b)
    h=high.step(b)
    for label in ('baseline_live_mass','ssol_live_mass'):
        lp = getattr(l,label)[1]
        hp = getattr(h,label)[1]
        assert hp > lp > .5
    assert np.allclose(h.baseline_loglik,l.baseline_loglik)
    assert np.allclose(h.ssol_loglik,l.ssol_loglik)

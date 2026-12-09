import numpy as np
import pytest

from ssol_mbot_demo.comparison import (TwoReferenceExperiment,
                                       reference_from_scans, sample_scan)


def test_uniform_scanner_angles():
    arr = np.arange(360, dtype=float)
    z = sample_scan(arr, -np.pi, 2*np.pi/360, 0.0, 400.0, n_beams=60,
                    effective_min=0, effective_max=400)
    assert len(z) == 60
    assert z[0] == 180
    assert z[15] == 270
    assert z[30] == 0


def test_reject_partial_scan():
    with pytest.raises(ValueError, match='360-degree'):
        sample_scan([1.0] * 180, -np.pi/2, np.pi/180, 0.1, 12.0)


def test_reference_median_and_missing():
    scans = np.stack([np.full(60, 3.0), np.full(60, 3.2), np.full(60, 3.1)])
    scans[:, 0] = np.nan
    ref = reference_from_scans(scans)
    assert np.isinf(ref[0])
    assert np.allclose(ref[1:], 3.1)


def test_no_references_requires_setup():
    exp = TwoReferenceExperiment()
    with pytest.raises(RuntimeError):
        exp.step(np.ones(60))


def test_equal_hypotheses_keep_half_mass():
    exp = TwoReferenceExperiment()
    exp.set_reference(0, np.full(60, 4.0))
    exp.set_reference(1, np.full(60, 4.0))
    for _ in range(3):
        result = exp.step(np.full(60, 3.8))
        assert np.allclose(result.baseline_mass, [0.5, 0.5], atol=1e-8)
        assert np.allclose(result.ssol_mass, [0.5, 0.5], atol=1e-8)
        assert result.first_commit_baseline is None
        assert result.first_commit_ssol is None


def test_two_models_respond_to_same_measurement():
    exp = TwoReferenceExperiment()
    a, b = np.full(60, 4.0), np.full(60, 4.0)
    a[0:4] = 3.5
    b[0:4] = 3.2
    exp.set_reference(0, a)
    exp.set_reference(1, b)
    z = a.copy()
    z[0:4] = 3.2  # Box makes A look like flat-wall B.
    result = exp.step(z)
    assert result.ssol_mass.shape == (2,)
    assert result.baseline_mass.shape == (2,)
    assert abs(result.baseline_mass.sum() - 1.0) < 1e-9
    assert abs(result.ssol_mass.sum() - 1.0) < 1e-9
    assert 0 <= result.occlusion_probability_a <= 1
    assert result.n_shorter_than_a == 4
    assert np.isfinite(result.baseline_loglik).all()
    assert np.isfinite(result.ssol_loglik).all()


def test_live_updates_after_old_accumulated_belief_is_locked():
    """Moving box changes LIVE bars even if old historical belief stays at A."""
    exp = TwoReferenceExperiment(live_likelihood_scale=0.35, live_smoothing_alpha=0.75)
    a, b = np.full(60, 4.), np.full(60, 4.)
    a[:5] = 3.5
    b[:5] = 3.2
    exp.set_reference(0, a)
    exp.set_reference(1, b)
    for _ in range(25):
        result = exp.step(a)
    assert result.baseline_mass[0] > .9999  # Historical saturation recreated
    assert result.baseline_live_mass[0] > .80
    assert result.distinct_beams == 5
    for _ in range(4):
        result = exp.step(b)
    assert result.baseline_live_mass[1] > .75
    assert result.ssol_live_mass[1] > .70
    # Old accumulated belief can STILL be close to A: explains prior screen.
    assert result.baseline_mass[0] > .95
    for _ in range(4):
        result = exp.step(a)
    assert result.baseline_live_mass[0] > .75
    assert result.ssol_live_mass[0] > .70
    assert np.allclose(result.baseline_live_mass.sum(), 1)
    assert np.allclose(result.ssol_live_mass.sum(), 1)


def test_references_differing_by_validity_are_counted():
    exp = TwoReferenceExperiment()
    a, b = np.full(60, 4.), np.full(60, 4.)
    a[5] = np.inf
    b[7] = np.inf
    exp.set_reference(0, a)
    exp.set_reference(1, b)
    assert exp.distinct_mask().sum() == 2


def test_new_capture_pair_clears_old_b():
    exp = TwoReferenceExperiment()
    exp.set_reference(0, np.full(60, 3.))
    exp.set_reference(1, np.full(60, 2.))
    exp.clear_references()
    assert not exp.ready()
    exp.set_reference(0, np.full(60, 4.))
    assert not exp.ready()
    exp.set_reference(1, np.full(60, 5.))
    assert exp.ready()


def test_live_0_5_for_non_distinguishable_references():
    exp = TwoReferenceExperiment()
    a = np.full(60, 4.)
    exp.set_reference(0, a)
    exp.set_reference(1, a.copy())
    for _ in range(10):
        r = exp.step(np.full(60, 2.0))
    assert r.distinct_beams == 0
    assert np.allclose(r.baseline_live_mass, [0.5, 0.5])
    assert np.allclose(r.ssol_live_mass, [0.5, 0.5])


def test_gui_renders_different_live_probabilities_from_different_scans():
    from ssol_mbot_demo.visualization import render_dashboard
    exp = TwoReferenceExperiment()
    a, b = np.full(60, 4.), np.full(60, 4.)
    a[:5], b[:5] = 3.5, 3.2
    exp.set_reference(0, a)
    exp.set_reference(1, b)
    result_a = exp.step(a)
    frame_a = render_dashboard(a, 60, a, b, result_a, running=True)
    for _ in range(4):
        result_b = exp.step(b)
    frame_b = render_dashboard(b, 60, a, b, result_b, running=True)
    assert frame_a.shape == (1015, 1120, 3)
    assert frame_a.dtype == np.uint8
    # Our LIVE bar is drawn at x=240..722, y=649..675.
    assert not np.array_equal(frame_a[658, 350:700], frame_b[658, 350:700])
    # Changing scan also updates the polar plot.
    assert not np.array_equal(frame_a[200:555, 45:510], frame_b[200:555, 45:510])

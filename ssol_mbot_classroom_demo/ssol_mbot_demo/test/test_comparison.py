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

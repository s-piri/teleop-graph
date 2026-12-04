import numpy as np
import pytest
from teleop_analysis.timing import estimate_lag_s, period_stats, still_noise_rms


def test_period_stats_reports_the_one_long_gap():
    stamps = np.concatenate([np.arange(0, 1, 0.005), 1.045 + np.arange(0, 1, 0.005)])
    s = period_stats(stamps)
    assert s.count == 399
    assert s.max_s == pytest.approx(0.05)
    assert s.mean_s == pytest.approx(0.005, abs=2e-4)


def test_period_stats_needs_two_stamps():
    with pytest.raises(ValueError):
        period_stats(np.array([1.0]))


def test_lag_of_a_delayed_sine_is_recovered():
    t = np.arange(0, 10, 0.005)
    ref = np.sin(2 * np.pi * 0.5 * t)
    resp = np.sin(2 * np.pi * 0.5 * (t - 0.080))
    assert estimate_lag_s(t, ref, t, resp) == pytest.approx(0.080, abs=0.002)


def test_lag_works_across_different_sample_rates():
    t_ref = np.arange(0, 10, 0.01)
    t_resp = np.arange(0, 10, 0.005)
    ref = np.sin(2 * np.pi * 0.5 * t_ref)
    resp = np.sin(2 * np.pi * 0.5 * (t_resp - 0.080))
    assert estimate_lag_s(t_ref, ref, t_resp, resp) == pytest.approx(0.080, abs=0.002)


def test_a_response_that_leads_has_a_negative_lag():
    t = np.arange(0, 10, 0.005)
    ref = np.sin(2 * np.pi * 0.5 * t)
    resp = np.sin(2 * np.pi * 0.5 * (t + 0.050))
    assert estimate_lag_s(t, ref, t, resp) == pytest.approx(-0.050, abs=0.002)


def test_lag_rejects_too_short_an_overlap():
    t = np.arange(0, 1.5, 0.005)
    with pytest.raises(ValueError):
        estimate_lag_s(t, np.sin(t), t, np.sin(t), max_lag_s=1.0)


def test_lag_needs_two_samples():
    with pytest.raises(ValueError):
        estimate_lag_s(np.array([0.0]), np.array([0.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0]))


def test_still_noise_rms_ignores_the_offset():
    assert still_noise_rms(np.array([1.0, 1.2, 0.8, 1.0])) == pytest.approx(0.1414, abs=1e-3)


def test_a_flat_response_has_no_lag():
    t = np.arange(0, 10, 0.005)
    with pytest.raises(ValueError, match="vary"):
        estimate_lag_s(t, np.sin(t), t, np.full_like(t, 0.3))


def test_a_flat_reference_has_no_lag():
    t = np.arange(0, 10, 0.005)
    with pytest.raises(ValueError, match="vary"):
        estimate_lag_s(t, np.full_like(t, 0.3), t, np.sin(t))


def test_reference_motion_outside_the_overlap_has_no_lag():
    t_ref = np.arange(0, 10, 0.005)
    ref = np.where(t_ref < 3.0, np.sin(t_ref), 0.0)
    t_resp = np.arange(4.0, 10, 0.005)
    with pytest.raises(ValueError):
        estimate_lag_s(t_ref, ref, t_resp, np.sin(t_resp), max_lag_s=1.0)

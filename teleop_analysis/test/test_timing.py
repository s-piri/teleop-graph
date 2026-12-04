import math

import numpy as np
import pytest
from teleop_analysis.timing import (
    LagOutOfRangeError,
    estimate_lag,
    estimate_lag_s,
    period_stats,
    still_noise_rms,
)
from teleop_contract.arm_config import load_arm_config, packaged_config_path
from teleop_gate.limiter import JointLimiter

RESOLUTION = 0.001  # estimate_lag_s's default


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


@pytest.mark.parametrize("which", ["reference", "response"])
@pytest.mark.parametrize("problem", ["steps back", "repeats"])
def test_stamps_that_are_not_strictly_increasing_are_an_error(which, problem):
    t = np.arange(0, 10, 0.005)
    ref = 0.15 * np.sin(2 * np.pi * 0.25 * t)
    resp = 0.15 * np.sin(2 * np.pi * 0.25 * (t - 0.080))
    bad = t.copy()
    if problem == "steps back":
        bad[1000:] -= 0.3  # a clock stepped back by 0.3 s
    else:
        bad[1000] = bad[999]
    args = (bad, ref, t, resp) if which == "reference" else (t, ref, bad, resp)
    with pytest.raises(ValueError, match=f"{which}.*increasing"):
        estimate_lag_s(*args)
    named = {"reference": "/nero/gate/joint_command", "response": "/nero/feedback/joint_states"}
    with pytest.raises(ValueError, match=f"^the {named[which]} stamps are not strictly increasing"):
        estimate_lag_s(*args, ref_name=named["reference"], resp_name=named["response"])


def delayed_sine(frequency_hz, noise_rms=0.0, seed=0):
    t = np.arange(0, 10, 0.005)
    ref = 0.15 * np.sin(2 * np.pi * frequency_hz * t)
    resp = 0.15 * np.sin(2 * np.pi * frequency_hz * (t - 0.080))
    resp = resp + np.random.default_rng(seed).normal(0.0, noise_rms, t.size)
    return t, ref, t, resp


# Faster than 0.5 Hz a sine has more than one correlation peak within +-1 s, all about as good.
@pytest.mark.parametrize("frequency_hz", [1.0, 2.0])
def test_a_periodic_signal_reads_the_peak_nearest_zero_lag(frequency_hz):
    lag = estimate_lag_s(*delayed_sine(frequency_hz))
    assert lag == pytest.approx(0.080, abs=RESOLUTION)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("frequency_hz", [1.0, 2.0])
def test_a_noisy_periodic_signal_reads_the_peak_nearest_zero_lag(frequency_hz, seed):
    lag = estimate_lag_s(*delayed_sine(frequency_hz, noise_rms=1e-4, seed=seed))
    assert lag == pytest.approx(0.080, abs=RESOLUTION)


@pytest.mark.parametrize("noise_rms", [0.0, 1e-4])
@pytest.mark.parametrize(("frequency_hz", "period_s"), [(1.0, 1.0), (2.0, 0.5), (3.0, 1 / 3)])
def test_a_motion_that_repeats_within_the_search_range_says_how_often(
    frequency_hz, period_s, noise_rms
):
    estimate = estimate_lag(*delayed_sine(frequency_hz, noise_rms=noise_rms))
    assert estimate.lag_s == pytest.approx(0.080, abs=RESOLUTION)
    assert estimate.repeats_every_s == pytest.approx(period_s, abs=0.005)


def test_the_cut_off_end_of_the_search_range_does_not_measure_the_period():
    # 1 Hz, 20 ms lag: the next match, at 1.02 s, lies past the range, so the score is
    # still rising at +1 s; the period comes from the match at -0.98 s.
    t = np.arange(0, 10, 0.005)
    ref = 0.15 * np.sin(2 * np.pi * t)
    resp = 0.15 * np.sin(2 * np.pi * (t - 0.020))
    estimate = estimate_lag(t, ref, t, resp)
    assert estimate.lag_s == pytest.approx(0.020, abs=RESOLUTION)
    assert estimate.repeats_every_s == pytest.approx(1.0, abs=0.005)


@pytest.mark.parametrize("noise_rms", [0.0, 1e-4])
def test_a_motion_that_does_not_repeat_within_the_search_range_has_no_period(noise_rms):
    # 0.25 Hz, as in the README's example: it repeats every 4 s, outside +-1 s
    estimate = estimate_lag(*delayed_sine(0.25, noise_rms=noise_rms))
    assert estimate.lag_s == pytest.approx(0.080, abs=RESOLUTION)
    assert estimate.repeats_every_s is None
    t, target, command = step_through_the_limiter(0.2)
    assert estimate_lag(t, target, t, command).repeats_every_s is None


def test_a_first_order_arm_driven_at_2_hz_reads_its_phase_delay():
    t = np.arange(0, 10, 0.005)
    command = 0.15 * np.sin(2 * np.pi * 2.0 * t)
    measured = np.zeros_like(command)
    fraction = 1 - math.exp(-0.005 / 0.08)
    for i in range(1, t.size):
        measured[i] = measured[i - 1] + (command[i] - measured[i - 1]) * fraction
    w = 2 * np.pi * 2.0
    phase_delay = math.atan(w * 0.08) / w  # about 0.063 s
    assert estimate_lag_s(t, command, t, measured) == pytest.approx(phase_delay, abs=0.01)


def test_jittered_stamps_on_both_signals_still_read_the_true_lag():
    rng = np.random.default_rng(3)
    t_ref = np.arange(0, 10, 0.01) + rng.uniform(-0.002, 0.002, 1000)
    t_resp = np.arange(0, 10, 0.005) + rng.uniform(-0.001, 0.001, 2000)
    ref = 0.15 * np.sin(2 * np.pi * 0.5 * t_ref)
    resp = 0.15 * np.sin(2 * np.pi * 0.5 * (t_resp - 0.080))
    assert estimate_lag_s(t_ref, ref, t_resp, resp) == pytest.approx(0.080, abs=RESOLUTION)


def step_through_the_limiter(size):
    """A target step at 2 s and the command the limiter makes of it at the starting limits."""
    nero = load_arm_config(packaged_config_path("nero"))
    limiter = JointLimiter([-3.0], [3.0], [nero.max_speed[0]], [nero.max_accel[0]])
    limiter.reset([0.0])
    t = np.arange(0, 10, 0.005)
    target = np.where(t >= 2.0, size, 0.0)
    command = np.array([limiter.step([x], 0.005)[0] for x in target])
    return t, target, command


def test_a_lag_at_the_edge_of_the_search_range_is_not_a_number():
    t, target, command = step_through_the_limiter(0.8)  # half the step takes about 1.4 s
    with pytest.raises(LagOutOfRangeError, match="at least 1 s"):
        estimate_lag_s(t, target, t, command, max_lag_s=1.0)


def test_a_lead_at_the_edge_of_the_search_range_is_not_a_number():
    t, target, command = step_through_the_limiter(0.8)
    with pytest.raises(LagOutOfRangeError, match="leads by at least 1 s"):
        estimate_lag_s(t, command, t, target, max_lag_s=1.0)


def test_a_short_step_through_the_limiter_reads_a_lag_inside_the_range():
    t, target, command = step_through_the_limiter(0.2)
    assert 0.0 < estimate_lag_s(t, target, t, command) < 1.0

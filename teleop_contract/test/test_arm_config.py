import math

import pytest
import yaml
from teleop_contract.arm_config import (
    load_arm_config,
    match_positions,
    order_positions,
    packaged_config_path,
)
from teleop_contract.names import (
    ARM_SERVICE,
    CLEAR_SERVICE,
    COMMAND_TOPIC,
    DEADMAN_TOPIC,
    DISARM_SERVICE,
    GATE_STATE_TOPIC,
    MEASURED_TOPIC,
    STOP_SERVICE,
    TARGET_TOPIC,
)

NERO = packaged_config_path("nero")


def test_topic_names():
    assert TARGET_TOPIC == "teleop/joint_target"
    assert DEADMAN_TOPIC == "teleop/deadman"
    assert COMMAND_TOPIC == "gate/joint_command"
    assert GATE_STATE_TOPIC == "gate/state"
    assert MEASURED_TOPIC == "feedback/joint_states"


def test_service_names():
    assert ARM_SERVICE == "gate/arm"
    assert DISARM_SERVICE == "gate/disarm"
    assert STOP_SERVICE == "gate/stop"
    assert CLEAR_SERVICE == "gate/clear"


def test_nero_config_matches_the_urdf():
    cfg = load_arm_config(NERO)
    assert cfg.name == "nero"
    assert cfg.joint_names == (
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
        "joint7",
        "gripper",
    )
    assert cfg.lower == (-2.70526, -1.74, -2.75, -1.01, -2.75, -0.7330383, -1.5707963, 0.0)
    assert cfg.upper == (2.70526, 1.74, 2.75, 2.14, 2.75, 0.8726646, 1.5707963, 0.1)
    assert cfg.max_speed == (0.3,) * 7 + (0.05,)
    assert cfg.max_accel == (1.5,) * 7 + (0.25,)
    assert cfg.max_lead == (0.1,) * 7 + (None,)


def _write_edited(tmp_path, edit):
    data = yaml.safe_load(NERO.read_text())
    data.update(edit)
    path = tmp_path / "nero.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.mark.parametrize(
    "edit, field",
    [
        ({"lower": [0.0]}, "lower"),  # wrong length
        ({"max_speed": [0.0] * 8}, "max_speed"),  # not positive
        ({"upper": [float("nan")] * 8}, "upper"),  # not finite
        ({"joint_names": ["a"] * 8}, "joint_names"),  # duplicates
        ({"max_lead": [0.1] * 7}, "max_lead"),  # wrong length
        ({"max_lead": [0.0] * 8}, "max_lead"),  # zero
        ({"max_lead": [0.1] * 7 + [-0.1]}, "max_lead"),  # negative
        ({"max_lead": [0.1] * 7 + [float("inf")]}, "max_lead"),  # not finite
        ({"max_lead": [float("nan")] + [0.1] * 7}, "max_lead"),  # not finite
        ({"max_lead": [0.1] * 7 + [True]}, "max_lead"),  # not a number
    ],
)
def test_bad_config_is_rejected_naming_the_field(tmp_path, edit, field):
    path = _write_edited(tmp_path, edit)
    with pytest.raises(ValueError, match=field):
        load_arm_config(path)


def test_a_null_lead_bound_means_no_bound_for_that_joint(tmp_path):
    path = _write_edited(tmp_path, {"max_lead": [None, 0.25] + [0.1] * 5 + [None]})
    assert load_arm_config(path).max_lead == (None, 0.25) + (0.1,) * 5 + (None,)


def test_lower_must_be_below_upper(tmp_path):
    data = yaml.safe_load(NERO.read_text())
    swapped = {"lower": data["upper"], "upper": data["lower"]}
    path = _write_edited(tmp_path, swapped)
    with pytest.raises(ValueError, match="lower"):
        load_arm_config(path)


@pytest.mark.parametrize("field", ["max_accel", "max_lead"])
def test_missing_field_is_rejected_naming_it(tmp_path, field):
    data = yaml.safe_load(NERO.read_text())
    del data[field]
    path = tmp_path / "nero.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=field):
        load_arm_config(path)


def test_nero_limits_are_finite():
    cfg = load_arm_config(NERO)
    assert all(math.isfinite(x) for x in cfg.lower + cfg.upper)


def test_order_positions_matches_by_name():
    assert order_positions(["b", "a"], [2.0, 1.0], ["a", "b"]) == (1.0, 2.0)


def test_order_positions_ignores_extra_names():
    assert order_positions(["a", "x", "b"], [1.0, 9.0, 2.0], ["a", "b"]) == (1.0, 2.0)


def test_order_positions_refuses_a_missing_joint():
    assert order_positions(["a"], [1.0], ["a", "b"]) is None


def test_order_positions_refuses_mismatched_lengths_and_duplicates():
    assert order_positions(["a", "b"], [1.0], ["a", "b"]) is None
    assert order_positions(["a", "a"], [1.0, 2.0], ["a"]) is None


def test_match_positions_orders_by_name_with_no_problem():
    assert match_positions(["b", "x", "a"], [2.0, 9.0, 1.0], ["a", "b"]) == ((1.0, 2.0), "")


@pytest.mark.parametrize(
    "names, positions, problem",
    [
        (["joint1", "joint2"], [1.0], "it has 1 positions for 2 names"),
        (["joint1", "joint1", "joint2"], [1.0, 2.0, 3.0], "it names joint1 more than once"),
        (["joint1"], [1.0], "it lacks joint2, joint3"),
    ],
)
def test_match_positions_says_why_a_message_cannot_be_matched(names, positions, problem):
    assert match_positions(names, positions, ["joint1", "joint2", "joint3"]) == (None, problem)

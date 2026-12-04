import json

import numpy as np
import pytest
from rosbags.rosbag2 import StoragePlugin, Writer
from rosbags.typesys import Stores, get_typestore
from teleop_analysis.__main__ import _lag_and_note, main, period_plot_x
from teleop_analysis.bag import JointSeries, read_joint_topic

STORE = get_typestore(Stores.ROS2_HUMBLE)
JOINT_STATE = "sensor_msgs/msg/JointState"
TARGET, COMMAND, MEASURED = (
    "/nero/teleop/joint_target",
    "/nero/gate/joint_command",
    "/nero/feedback/joint_states",
)
PAIRS = ("target_to_command", "command_to_measured")


def _write_bag(path, topics):
    """topics maps a topic to (stamps_s, names, positions rows[, receive times_s]).

    Without receive times a message is received 7 ns after its stamp, so the two differ.
    """
    JointState = STORE.types[JOINT_STATE]
    Header = STORE.types["std_msgs/msg/Header"]
    Time = STORE.types["builtin_interfaces/msg/Time"]
    with Writer(path, version=9, storage_plugin=StoragePlugin.MCAP) as writer:
        conns = {t: writer.add_connection(t, JOINT_STATE, typestore=STORE) for t in topics}
        events = []
        for topic, (stamps, names, rows, *received) in topics.items():
            received_s = received[0] if received else stamps
            for stamp, at, row in zip(stamps, received_s, rows):
                events.append((at, stamp, topic, names, row))
        for at, stamp, topic, names, row in sorted(events, key=lambda e: e[0]):
            ns = round(stamp * 1e9)
            msg = JointState(
                header=Header(stamp=Time(sec=ns // 10**9, nanosec=ns % 10**9), frame_id=""),
                name=list(names),
                position=np.asarray(row, dtype=np.float64),
                velocity=np.array([], dtype=np.float64),
                effort=np.array([], dtype=np.float64),
            )
            writer.write(conns[topic], round(at * 1e9) + 7, STORE.serialize_cdr(msg, JOINT_STATE))


def test_read_joint_topic_round_trips(tmp_path):
    stamps = 100.0 + np.arange(50) * 0.005
    rows = np.column_stack([np.linspace(0, 1, 50), np.linspace(0.04, 0, 50)])
    bag = tmp_path / "bag"
    _write_bag(bag, {"/nero/gate/joint_command": (stamps, ("joint1", "gripper"), rows)})
    series = read_joint_topic(bag, "/nero/gate/joint_command")
    assert series.names == ("joint1", "gripper")
    np.testing.assert_allclose(series.stamps_s, stamps, atol=1e-9)
    np.testing.assert_allclose(series.positions, rows)


def test_missing_topic_is_an_error(tmp_path):
    bag = tmp_path / "bag"
    _write_bag(bag, {"/a": (np.arange(3) * 0.1, ("joint1",), np.zeros((3, 1)))})
    with pytest.raises(ValueError, match="/nope"):
        read_joint_topic(bag, "/nope")


def test_changing_joint_names_is_an_error(tmp_path):
    bag = tmp_path / "bag"
    JointState = STORE.types[JOINT_STATE]
    Header = STORE.types["std_msgs/msg/Header"]
    Time = STORE.types["builtin_interfaces/msg/Time"]
    with Writer(bag, version=9, storage_plugin=StoragePlugin.MCAP) as writer:
        conn = writer.add_connection("/t", JOINT_STATE, typestore=STORE)
        for i, names in enumerate((["a"], ["b"])):
            msg = JointState(
                header=Header(stamp=Time(sec=1, nanosec=i), frame_id=""),
                name=names,
                position=np.array([0.0]),
                velocity=np.array([], dtype=np.float64),
                effort=np.array([], dtype=np.float64),
            )
            writer.write(conn, i, STORE.serialize_cdr(msg, JOINT_STATE))
    with pytest.raises(ValueError, match="joint names"):
        read_joint_topic(bag, "/t")


T100 = np.arange(0, 10, 0.01)
T200 = np.arange(0, 10, 0.005)
NAMES = ("joint1", "gripper")


def wave(t, delay, frequency_hz=0.5):
    return 0.2 * np.sin(2 * np.pi * frequency_hz * (t - delay))


def rows(t, delay, names=NAMES, frequency_hz=0.5):
    """joint1 follows the wave, the gripper holds 0.03 and any other joint holds 9.0."""
    columns = {"joint1": wave(t, delay, frequency_hz), "gripper": np.full_like(t, 0.03)}
    return np.column_stack([columns.get(name, np.full_like(t, 9.0)) for name in names])


def cli_topics():
    """Target at 100 Hz, command 20 ms behind it at 200 Hz, measured 80 ms behind that."""
    return {
        TARGET: (T100, NAMES, rows(T100, 0.0)),
        COMMAND: (T200, NAMES, rows(T200, 0.02)),
        MEASURED: (T200, NAMES, rows(T200, 0.10)),
    }


def run_cli(tmp_path, topics):
    bag, out = tmp_path / "bag", tmp_path / "out"
    _write_bag(bag, topics)
    assert main([str(bag), "--namespace", "/nero", "--out", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert list(summary["periods"]) == ["target", "command", "measured"]  # never lost
    for joint, lags in summary["lag_s"].items():
        for pair in PAIRS:
            if lags[pair] is None:
                assert lags[f"{pair}_note"], (joint, pair)  # every null says why
            elif f"{pair}_note" in lags:  # a note beside a number says the motion repeats
                assert "cannot be told apart" in lags[f"{pair}_note"], (joint, pair)
    return summary, out


def test_cli_writes_summary_and_plots(tmp_path):
    summary, out = run_cli(tmp_path, cli_topics())
    lag = summary["lag_s"]["joint1"]
    assert lag["command_to_measured"] == pytest.approx(0.08, abs=0.005)
    assert lag["target_to_command"] == pytest.approx(0.02, abs=0.005)
    gripper = summary["lag_s"]["gripper"]
    assert all(gripper[pair] is None for pair in PAIRS)
    assert all("moved less than" in gripper[f"{pair}_note"] for pair in PAIRS)
    assert summary["periods"]["command"]["mean_s"] == pytest.approx(0.005, abs=2e-4)
    assert (out / "periods.png").is_file()
    assert (out / "tracking_joint1.png").is_file()
    assert (out / "tracking_gripper.png").is_file()


def test_cli_with_a_missing_topic_fails_cleanly(tmp_path, capsys):
    bag, out = tmp_path / "bag", tmp_path / "out"
    topics = cli_topics()
    del topics[MEASURED]
    _write_bag(bag, topics)
    assert main([str(bag), "--namespace", "/nero", "--out", str(out)]) == 2
    assert MEASURED in capsys.readouterr().err
    assert not out.exists()


def test_a_command_that_never_moves_has_no_lags(tmp_path):
    names = ("joint1",)
    topics = {
        TARGET: (T100, names, 0.2 * np.sin(T100)[:, None]),
        COMMAND: (T200, names, np.zeros((T200.size, 1))),
        MEASURED: (T200, names, np.zeros((T200.size, 1))),
    }
    summary, _ = run_cli(tmp_path, topics)
    lag = summary["lag_s"]["joint1"]
    assert lag["target_to_command"] is None and lag["command_to_measured"] is None


def test_joints_in_another_order_or_with_extra_names_are_matched_by_name(tmp_path):
    target_names = ("extra", "gripper", "joint1")
    measured_names = ("gripper", "camera_tilt", "joint1")
    topics = cli_topics()
    topics[TARGET] = (T100, target_names, rows(T100, 0.0, target_names))
    topics[MEASURED] = (T200, measured_names, rows(T200, 0.10, measured_names))
    summary, _ = run_cli(tmp_path, topics)
    assert list(summary["lag_s"]) == ["joint1", "gripper"]  # the command's joints
    lag = summary["lag_s"]["joint1"]
    assert lag["command_to_measured"] == pytest.approx(0.08, abs=0.005)
    assert lag["target_to_command"] == pytest.approx(0.02, abs=0.005)


def test_a_joint_missing_from_a_topic_is_named(tmp_path):
    topics = cli_topics()
    topics[MEASURED] = (T200, ("gripper",), rows(T200, 0.10, ("gripper",)))
    summary, out = run_cli(tmp_path, topics)
    lag = summary["lag_s"]["joint1"]
    assert lag["command_to_measured"] is None
    assert lag["command_to_measured_note"] == f"joint1 is not in {MEASURED}"
    assert lag["target_to_command"] == pytest.approx(0.02, abs=0.005)
    assert (out / "tracking_joint1.png").is_file()


CLI_LAGS = {"target_to_command": 0.02, "command_to_measured": 0.08}  # as cli_topics makes them


@pytest.mark.parametrize(
    ("label", "topic", "delay", "nulls"),
    [
        ("target", TARGET, 0.0, ["target_to_command"]),
        ("command", COMMAND, 0.02, ["target_to_command", "command_to_measured"]),
        ("measured", MEASURED, 0.10, ["command_to_measured"]),
    ],
)
def test_a_joint_named_twice_in_a_topic_has_null_lags_and_the_run_carries_on(
    tmp_path, label, topic, delay, nulls
):
    topics = cli_topics()
    stamps = topics[topic][0]
    twice = ("joint1", "gripper", "joint1")
    topics[topic] = (stamps, twice, rows(stamps, delay, twice))
    summary, _ = run_cli(tmp_path, topics)
    assert list(summary["lag_s"]) == ["joint1", "gripper"]
    lag = summary["lag_s"]["joint1"]
    for pair, expected in CLI_LAGS.items():
        if pair in nulls:
            assert lag[pair] is None
            assert lag[f"{pair}_note"] == f"joint1 appears more than once in {topic}"
        else:
            assert lag[pair] == pytest.approx(expected, abs=0.005)
    assert summary["periods"][label]["count"] == stamps.size - 1  # periods are kept


def test_a_motion_that_repeats_within_the_search_range_has_a_note_beside_its_lag(tmp_path):
    topics = {
        TARGET: (T100, NAMES, rows(T100, 0.0, frequency_hz=1.0)),
        COMMAND: (T200, NAMES, rows(T200, 0.02, frequency_hz=1.0)),
        MEASURED: (T200, NAMES, rows(T200, 0.10, frequency_hz=1.0)),
    }
    summary, _ = run_cli(tmp_path, topics)
    lag = summary["lag_s"]["joint1"]
    assert lag["command_to_measured"] == pytest.approx(0.08, abs=0.005)
    assert lag["target_to_command"] == pytest.approx(0.02, abs=0.005)
    for pair in PAIRS:
        assert lag[f"{pair}_note"] == (
            "the motion repeats every 1.00 s; lags that differ by a whole period cannot be"
            " told apart"
        )


def test_a_lag_with_too_little_overlap_is_null_and_the_run_carries_on(tmp_path):
    topics = cli_topics()
    late = T100 >= 8.5  # the target overlaps the command for 1.5 s only
    topics[TARGET] = (T100[late], NAMES, rows(T100[late], 0.0))
    summary, _ = run_cli(tmp_path, topics)
    lag = summary["lag_s"]["joint1"]
    assert lag["target_to_command"] is None
    assert "overlap" in lag["target_to_command_note"]
    assert lag["command_to_measured"] == pytest.approx(0.08, abs=0.005)
    assert summary["periods"]["target"]["count"] == late.sum() - 1


def test_a_lag_beyond_the_search_range_is_null(tmp_path):
    topics = cli_topics()
    slow = np.column_stack([wave(T200, 1.5, frequency_hz=0.1), np.full_like(T200, 0.03)])
    late = np.column_stack([wave(T200, 3.0, frequency_hz=0.1), np.full_like(T200, 0.03)])
    topics[COMMAND] = (T200, NAMES, slow)
    topics[MEASURED] = (T200, NAMES, late)  # 1.5 s behind the command
    summary, _ = run_cli(tmp_path, topics)
    lag = summary["lag_s"]["joint1"]
    assert lag["command_to_measured"] is None
    assert "at least 1 s" in lag["command_to_measured_note"]


def test_stamps_that_step_back_give_a_null_lag_and_the_run_carries_on(tmp_path):
    topics = cli_topics()
    stamps = T200.copy()
    stamps[T200.size // 2 :] -= 0.3  # the arm's clock stepped back; receipt order is unchanged
    topics[MEASURED] = (stamps, NAMES, rows(T200, 0.10), T200)
    summary, _ = run_cli(tmp_path, topics)
    lag = summary["lag_s"]["joint1"]
    assert lag["command_to_measured"] is None
    assert lag["command_to_measured_note"].startswith(
        f"the {MEASURED} stamps are not strictly increasing"
    )
    assert lag["target_to_command"] == pytest.approx(0.02, abs=0.005)


def test_a_signal_flat_over_the_overlap_has_no_lag_and_says_why():
    t_resp = np.arange(0, 10, 0.01)
    moved_early = np.where(t_resp < 2.0, np.sin(3 * t_resp), 0.0)
    t_ref = np.arange(3, 10, 0.01)
    moving = np.sin(t_ref)
    for args in ((t_ref, moving, t_resp, moved_early), (t_resp, moved_early, t_ref, moving)):
        lag, note = _lag_and_note(*args)
        assert lag is None
        assert "moved less than" in note


def test_period_plots_share_one_time_origin():
    def series(start):
        return JointSeries(np.arange(start, start + 1, 0.1), ("j",), np.zeros((10, 1)))

    xs = period_plot_x({"target": series(100.0), "command": series(106.0)})
    assert xs["target"][0] == pytest.approx(0.1)
    assert xs["command"][0] == pytest.approx(6.1)

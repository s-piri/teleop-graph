import json

import numpy as np
import pytest
from rosbags.rosbag2 import StoragePlugin, Writer
from rosbags.typesys import Stores, get_typestore
from teleop_analysis.__main__ import _lag_or_none, main, period_plot_x
from teleop_analysis.bag import JointSeries, read_joint_topic

STORE = get_typestore(Stores.ROS2_HUMBLE)
JOINT_STATE = "sensor_msgs/msg/JointState"


def _write_bag(path, topics):
    """topics maps a topic to (stamps_s, names, positions rows)."""
    JointState = STORE.types[JOINT_STATE]
    Header = STORE.types["std_msgs/msg/Header"]
    Time = STORE.types["builtin_interfaces/msg/Time"]
    with Writer(path, version=9, storage_plugin=StoragePlugin.MCAP) as writer:
        conns = {t: writer.add_connection(t, JOINT_STATE, typestore=STORE) for t in topics}
        events = []
        for topic, (stamps, names, rows) in topics.items():
            for stamp, row in zip(stamps, rows):
                events.append((stamp, topic, names, row))
        for stamp, topic, names, row in sorted(events, key=lambda e: e[0]):
            ns = round(stamp * 1e9)
            msg = JointState(
                header=Header(stamp=Time(sec=ns // 10**9, nanosec=ns % 10**9), frame_id=""),
                name=list(names),
                position=np.asarray(row, dtype=np.float64),
                velocity=np.array([], dtype=np.float64),
                effort=np.array([], dtype=np.float64),
            )
            writer.write(
                conns[topic], ns + 7, STORE.serialize_cdr(msg, JOINT_STATE)
            )  # receive time differs from the stamp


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


def _cli_bag(path, with_measured=True):
    t100 = np.arange(0, 10, 0.01)
    t200 = np.arange(0, 10, 0.005)

    def wave(t, delay):
        return 0.2 * np.sin(2 * np.pi * 0.5 * (t - delay))

    names = ("joint1", "gripper")

    def rows(t, delay):
        return np.column_stack([wave(t, delay), np.full_like(t, 0.03)])

    topics = {
        "/nero/teleop/joint_target": (t100, names, rows(t100, 0.0)),
        "/nero/gate/joint_command": (t200, names, rows(t200, 0.02)),
    }
    if with_measured:
        topics["/nero/feedback/joint_states"] = (t200, names, rows(t200, 0.10))
    _write_bag(path, topics)


def test_cli_writes_summary_and_plots(tmp_path):
    bag, out = tmp_path / "bag", tmp_path / "out"
    _cli_bag(bag)
    assert main([str(bag), "--namespace", "/nero", "--out", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert list(summary["periods"]) == ["target", "command", "measured"]
    lag = summary["lag_s"]["joint1"]
    assert lag["command_to_measured"] == pytest.approx(0.08, abs=0.005)
    assert lag["target_to_command"] == pytest.approx(0.02, abs=0.005)
    assert summary["lag_s"]["gripper"] == {"target_to_command": None, "command_to_measured": None}
    assert summary["periods"]["command"]["mean_s"] == pytest.approx(0.005, abs=2e-4)
    assert (out / "periods.png").is_file()
    assert (out / "tracking_joint1.png").is_file()
    assert (out / "tracking_gripper.png").is_file()


def test_cli_with_a_missing_topic_fails_cleanly(tmp_path, capsys):
    bag, out = tmp_path / "bag", tmp_path / "out"
    _cli_bag(bag, with_measured=False)
    assert main([str(bag), "--namespace", "/nero", "--out", str(out)]) == 2
    assert "/nero/feedback/joint_states" in capsys.readouterr().err
    assert not out.exists()


def test_a_command_that_never_moves_has_no_lags(tmp_path):
    bag, out = tmp_path / "bag", tmp_path / "out"
    t100, t200 = np.arange(0, 10, 0.01), np.arange(0, 10, 0.005)
    names = ("joint1",)
    topics = {
        "/nero/teleop/joint_target": (t100, names, 0.2 * np.sin(t100)[:, None]),
        "/nero/gate/joint_command": (t200, names, np.zeros((t200.size, 1))),
        "/nero/feedback/joint_states": (t200, names, np.zeros((t200.size, 1))),
    }
    _write_bag(bag, topics)
    assert main([str(bag), "--namespace", "/nero", "--out", str(out)]) == 0
    lag = json.loads((out / "summary.json").read_text())["lag_s"]["joint1"]
    assert lag == {"target_to_command": None, "command_to_measured": None}


def test_lag_is_none_when_the_response_is_flat_over_the_overlap():
    t_resp = np.arange(0, 10, 0.01)
    moved_early = np.where(t_resp < 2.0, np.sin(3 * t_resp), 0.0)
    t_ref = np.arange(3, 10, 0.01)
    assert _lag_or_none(t_ref, np.sin(t_ref), t_resp, moved_early) is None
    assert _lag_or_none(t_resp, moved_early, t_ref, np.sin(t_ref)) is None


def test_period_plots_share_one_time_origin():
    def series(start):
        return JointSeries(np.arange(start, start + 1, 0.1), ("j",), np.zeros((10, 1)))

    xs = period_plot_x({"target": series(100.0), "command": series(106.0)})
    assert xs["target"][0] == pytest.approx(0.1)
    assert xs["command"][0] == pytest.approx(6.1)

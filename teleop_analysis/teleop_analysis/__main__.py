"""python -m teleop_analysis <bag> --namespace /nero --out <dir>"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from teleop_analysis.bag import JointSeries, read_joint_topic
from teleop_analysis.timing import estimate_lag, period_stats
from teleop_contract import names as topic_names

MIN_MOTION = 0.01  # a lag is meaningless when either signal moves less than this (peak to peak)
DID_NOT_MOVE = (
    f"one of the two topics moved less than {MIN_MOTION} peak to peak while both were"
    " recording, so there is no lag to measure"
)
REPEATS = (
    "the motion repeats every {period:.2f} s; lags that differ by a whole period cannot be"
    " told apart"
)
PAIRS = {"target_to_command": ("target", "command"), "command_to_measured": ("command", "measured")}


def _moves(t, x, start, stop) -> bool:
    inside = x[(t >= start) & (t <= stop)]
    return inside.size > 0 and float(np.ptp(inside)) >= MIN_MOTION


def _lag_and_note(
    ref_t, ref_x, resp_t, resp_x, ref_name="reference", resp_name="response"
) -> tuple[float | None, str | None]:
    """The lag, or None, and a note: why there is no number, or that the motion repeats
    so a lag a whole period longer would read the same. The note is None otherwise."""
    start, stop = max(ref_t[0], resp_t[0]), min(ref_t[-1], resp_t[-1])
    both_move = _moves(ref_t, ref_x, start, stop) and _moves(resp_t, resp_x, start, stop)
    # With no overlap at all nothing can be said about motion; the estimate says why.
    if stop > start and not both_move:
        return None, DID_NOT_MOVE
    try:
        estimate = estimate_lag(
            ref_t, ref_x, resp_t, resp_x, ref_name=ref_name, resp_name=resp_name
        )
    except ValueError as err:
        return None, str(err)
    if estimate.repeats_every_s is None:
        return estimate.lag_s, None
    return estimate.lag_s, REPEATS.format(period=estimate.repeats_every_s)


def joint_columns(series: JointSeries, joints: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Each joint's positions in this topic, matched by name.

    The order may differ and extra names are ignored, as for the gate. A joint the topic
    lacks, or names more than once, has no column.
    """
    return {
        joint: series.positions[:, series.names.index(joint)]
        for joint in joints
        if series.names.count(joint) == 1
    }


def period_plot_x(series: dict[str, JointSeries]) -> dict[str, np.ndarray]:
    """Time of each period (the later stamp of its pair), on one origin shared by all series."""
    t0 = min(s.stamps_s[0] for s in series.values())
    return {label: s.stamps_s[1:] - t0 for label, s in series.items()}


def _plot_periods(series: dict[str, JointSeries], path: Path) -> None:
    fig, axes = plt.subplots(len(series), 1, sharex=True, figsize=(9, 7))
    xs = period_plot_x(series)
    for ax, (label, s) in zip(axes, series.items()):
        ax.plot(xs[label], np.diff(s.stamps_s) * 1000, ".", markersize=2)
        ax.set_ylabel(f"{label} period (ms)")
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _plot_tracking(
    series: dict[str, JointSeries], columns: dict[str, dict], joint: str, path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    t0 = min(s.stamps_s[0] for s in series.values())
    for label, s in series.items():
        if joint in columns[label]:
            ax.plot(s.stamps_s - t0, columns[label][joint], label=label)
    ax.set_xlabel("time (s)")
    ax.set_ylabel(joint)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _lags(
    series: dict[str, JointSeries],
    columns: dict[str, dict],
    topics: dict[str, str],
    joint: str,
) -> dict:
    """Both lags of one joint. A null has a ``<pair>_note`` sibling saying why; so does a
    number for a motion that repeats within the search range."""
    out: dict = {}
    for pair, (ref, resp) in PAIRS.items():
        unusable = [label for label in (ref, resp) if joint not in columns[label]]
        if unusable:
            label = unusable[0]
            if series[label].names.count(joint) > 1:
                lag, note = None, f"{joint} appears more than once in {topics[label]}"
            else:
                lag, note = None, f"{joint} is not in {topics[label]}"
        else:
            lag, note = _lag_and_note(
                series[ref].stamps_s,
                columns[ref][joint],
                series[resp].stamps_s,
                columns[resp][joint],
                ref_name=topics[ref],
                resp_name=topics[resp],
            )
        out[pair] = lag
        if note is not None:
            out[f"{pair}_note"] = note
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="teleop_analysis")
    parser.add_argument("bag")
    parser.add_argument("--namespace", default="/nero")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    ns = args.namespace.rstrip("/")
    topics = {
        "target": f"{ns}/{topic_names.TARGET_TOPIC}",
        "command": f"{ns}/{topic_names.COMMAND_TOPIC}",
        "measured": f"{ns}/{topic_names.MEASURED_TOPIC}",
    }
    try:
        series = {label: read_joint_topic(args.bag, topic) for label, topic in topics.items()}
        joints = tuple(dict.fromkeys(series["command"].names))  # each name once
        columns = {label: joint_columns(s, joints) for label, s in series.items()}
        summary = {
            "periods": {
                label: vars(period_stats(s.stamps_s)).copy() for label, s in series.items()
            },
            # A lag that cannot be estimated is null with a note; the rest carry on.
            "lag_s": {joint: _lags(series, columns, topics, joint) for joint in joints},
        }
    except ValueError as err:
        print(f"teleop_analysis: {err}", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    _plot_periods(series, out / "periods.png")
    for joint in joints:
        _plot_tracking(series, columns, joint, out / f"tracking_{joint}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())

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
from teleop_analysis.timing import estimate_lag_s, period_stats
from teleop_contract import names as topic_names

MIN_MOTION = 0.01  # a lag is meaningless when either signal moves less than this (peak to peak)


def _moves(t, x, start, stop) -> bool:
    inside = x[(t >= start) & (t <= stop)]
    return inside.size > 0 and float(np.ptp(inside)) >= MIN_MOTION


def _lag_or_none(ref_t, ref_x, resp_t, resp_x):
    """The lag, or None when either signal does not move over the time both cover."""
    start, stop = max(ref_t[0], resp_t[0]), min(ref_t[-1], resp_t[-1])
    if not (_moves(ref_t, ref_x, start, stop) and _moves(resp_t, resp_x, start, stop)):
        return None
    return estimate_lag_s(ref_t, ref_x, resp_t, resp_x)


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


def _plot_tracking(series: dict[str, JointSeries], index: int, joint: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    t0 = min(s.stamps_s[0] for s in series.values())
    for label, s in series.items():
        ax.plot(s.stamps_s - t0, s.positions[:, index], label=label)
    ax.set_xlabel("time (s)")
    ax.set_ylabel(joint)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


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
        joints = series["command"].names
        for label in ("target", "measured"):
            if series[label].names != joints:
                raise ValueError(
                    f"{topics[label]} has joints {series[label].names}, expected {joints}"
                )
        summary = {
            "periods": {
                label: vars(period_stats(s.stamps_s)).copy() for label, s in series.items()
            },
            "lag_s": {},
        }
        for i, joint in enumerate(joints):
            tgt, cmd, mea = (series[k] for k in ("target", "command", "measured"))
            summary["lag_s"][joint] = {
                "target_to_command": _lag_or_none(
                    tgt.stamps_s, tgt.positions[:, i], cmd.stamps_s, cmd.positions[:, i]
                ),
                "command_to_measured": _lag_or_none(
                    cmd.stamps_s, cmd.positions[:, i], mea.stamps_s, mea.positions[:, i]
                ),
            }
    except ValueError as err:
        print(f"teleop_analysis: {err}", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    _plot_periods(series, out / "periods.png")
    for i, joint in enumerate(joints):
        _plot_tracking(series, i, joint, out / f"tracking_{joint}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())

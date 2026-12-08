"""用手套把 Wuji 手摆成一个姿态并存下来, 或让手回到存下来的姿态。

  python tools/hand_pose.py capture --seconds 15   # 手套带动 15 秒, 到时间定住, 把 20 个关节角存进 hand_pose.json
  python tools/hand_pose.py goto                   # 慢慢走到 hand_pose.json 里的姿态(约 3 秒)

存的是机械手实际的关节角(不是手套的), 所以之后每次都能回到同一个姿态。
手同一时间只能被一个程序使用: 机械臂程序或录制在跑时不能用。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
POSE_FILE = ROOT / "hand_pose.json"


def connect(hcfg):
    from hand import parse_disabled_joints, setup_hand
    try:
        return setup_hand(hcfg.get("side", "right"), hcfg.get("hand_sn", ""), hcfg.get("lowpass_hz", 5.0),
                          parse_disabled_joints(hcfg.get("disable_joints", "")),
                          enable_upstream=True, effort_limit=hcfg.get("effort_limit"))
    except Exception as e:
        print(f"❌ 连不上 Wuji 灵巧手({type(e).__name__}): USB 没插好/没上电, 或正被别的程序占用", flush=True)
        sys.exit(1)


def actual(controller):
    return np.asarray(controller.get_joint_actual_position(), dtype=float).reshape(5, 4)


def capture(hcfg, seconds):
    from hand import DEFAULT_WUJI_ROOT, HandLoop, make_glove, make_retargeter
    side = hcfg.get("side", "right")
    wuji_root = Path(hcfg.get("wuji_root") or DEFAULT_WUJI_ROOT).resolve()
    retargeter = make_retargeter(wuji_root, side, hcfg.get("retarget_config", ""))
    try:
        glove = make_glove(wuji_root, side, hcfg.get("glove_sn", ""))
    except Exception as e:
        print(f"❌ {str(e).splitlines()[0]}", flush=True)
        sys.exit(1)
    hand, controller = connect(hcfg)
    time.sleep(0.3)
    controller.set_joint_target_position(actual(controller))     # 手套数据到之前先停在原地
    key = f"{side}_fingers"
    loop = HandLoop(side, lambda: glove.get_fingers_data().get(key), retargeter, controller, hcfg.get("hz", 60.0))
    loop.start()
    t_end = time.monotonic() + seconds
    try:
        while time.monotonic() < t_end:
            time.sleep(0.2)
    finally:
        loop.stop()
        loop.join(timeout=1.0)
        time.sleep(0.6)                                          # 等低通滤波走完
        pos = actual(controller)
        controller.set_joint_target_position(pos)                # 目标 = 实际位置: 被挡住的关节不再继续顶
        time.sleep(0.3)
        glove.cleanup()
    if not loop.frames:
        print("❌ 没收到手套数据, 姿态没有保存(手套没开机, 或没在动作范围内)", flush=True)
        sys.exit(2)
    pos = actual(controller)
    data = {"saved": time.strftime("%Y-%m-%d %H:%M:%S"), "side": side, "source": "glove",
            "position": pos.round(4).tolist()}
    POSE_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("@@POSE " + json.dumps(data, ensure_ascii=False), flush=True)


def goto(hcfg, seconds):
    if not POSE_FILE.exists():
        print("❌ 还没有保存过姿态", flush=True)
        sys.exit(2)
    data = json.loads(POSE_FILE.read_text(encoding="utf-8"))
    goal = np.asarray(data["position"], dtype=float).reshape(5, 4)
    hand, controller = connect(hcfg)
    time.sleep(0.3)
    start = actual(controller)
    lo = np.asarray(hand.read_joint_lower_limit(), dtype=float).reshape(5, 4)
    hi = np.asarray(hand.read_joint_upper_limit(), dtype=float).reshape(5, 4)
    goal = np.clip(goal, lo + 0.02, hi - 0.02)
    n = max(1, int(max(1.0, seconds) * 100))
    for i in range(1, n + 1):
        s = 0.5 - 0.5 * np.cos(np.pi * i / n)                    # 起止都慢
        controller.set_joint_target_position(start + (goal - start) * s)
        time.sleep(0.01)
    time.sleep(1.0)
    pos = actual(controller)
    err = float(np.abs(pos - goal).max())
    if err > 0.15:
        controller.set_joint_target_position(pos)                # 被挡住了: 不继续顶
        time.sleep(0.2)
    print("@@POSE " + json.dumps(dict(data, position=pos.round(4).tolist(), max_error=round(err, 3)),
                                 ensure_ascii=False), flush=True)
    if err > 0.15:
        sys.exit(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["capture", "goto"])
    ap.add_argument("--seconds", type=float, default=None)
    args = ap.parse_args()
    hcfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))["hand"]
    if args.action == "capture":
        capture(hcfg, min(60.0, max(5.0, args.seconds or 15.0)))
    else:
        goto(hcfg, min(10.0, max(1.0, args.seconds or 3.0)))


if __name__ == "__main__":
    main()

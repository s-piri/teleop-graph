"""让 Wuji 手慢慢全张开(所有关节回 0), 作为录制前的 home 姿态。

  python tools/hand_home.py            # 约 3 秒走到位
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=3.0, help="走到位用多久")
    args = ap.parse_args()
    from hand import parse_disabled_joints, setup_hand
    hcfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))["hand"]
    try:
        hand, controller = setup_hand(hcfg.get("side", "right"), hcfg.get("hand_sn", ""),
                                      hcfg.get("lowpass_hz", 5.0),
                                      parse_disabled_joints(hcfg.get("disable_joints", "")),
                                      enable_upstream=True, effort_limit=hcfg.get("effort_limit"))
    except Exception as e:
        print(f"❌ 连不上 Wuji 灵巧手({type(e).__name__}): USB 没插好/没上电, 或正被别的程序占用", flush=True)
        sys.exit(1)
    time.sleep(0.3)
    start = np.asarray(controller.get_joint_actual_position(), dtype=float).reshape(5, 4)
    lo = np.asarray(hand.read_joint_lower_limit(), dtype=float).reshape(5, 4)
    hi = np.asarray(hand.read_joint_upper_limit(), dtype=float).reshape(5, 4)
    goal = np.clip(np.zeros((5, 4)), lo + 0.02, hi - 0.02)       # 0 = 全张开; 夹在限位内
    n = max(1, int(max(1.0, args.seconds) * 100))
    for i in range(1, n + 1):
        s = 0.5 - 0.5 * np.cos(np.pi * i / n)                    # 起止都慢
        controller.set_joint_target_position(start + (goal - start) * s)
        time.sleep(0.01)
    time.sleep(1.0)                                              # 等低通滤波走完
    err = float(np.abs(np.asarray(controller.get_joint_actual_position(), dtype=float).reshape(5, 4) - goal).max())
    if err > 0.15:
        print(f"⚠ 手没有完全张开: 最大还差 {err:.2f} rad(被东西挡住, 或有关节故障)", flush=True)
        sys.exit(2)
    print(f"✅ 手已张开到 home(最大偏差 {err:.2f} rad)", flush=True)


if __name__ == "__main__":
    main()

"""让一根手指的一个关节小幅动一下(默认 +0.1 rad), 用来确认关节的运动方向。其余关节保持不动。

  python tools/hand_jog.py --finger 0 --joint 3 --delta 0.1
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
MAX_STEP = 0.3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--finger", type=int, required=True)
    ap.add_argument("--joint", type=int, required=True)
    ap.add_argument("--delta", type=float, default=0.1)
    args = ap.parse_args()
    if not (0 <= args.finger <= 4 and 0 <= args.joint <= 3) or not (0 < abs(args.delta) <= MAX_STEP):
        print(f"❌ 手指 0–4, 关节 0–3, 每次最多动 {MAX_STEP} rad", flush=True)
        sys.exit(2)
    from hand import parse_disabled_joints, setup_hand
    hcfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))["hand"]
    try:
        hand, controller = setup_hand(hcfg.get("side", "right"), hcfg.get("hand_sn", ""),
                                      hcfg.get("lowpass_hz", 5.0),
                                      parse_disabled_joints(hcfg.get("disable_joints", "")),
                                      enable_upstream=True, effort_limit=hcfg.get("effort_limit"))
    except Exception as e:
        print(f"❌ 连不上 Wuji 灵巧手({type(e).__name__}): 没接好, 或正被别的程序占用", flush=True)
        sys.exit(1)
    time.sleep(0.3)
    f, j = args.finger, args.joint
    start = np.asarray(controller.get_joint_actual_position(), dtype=float).reshape(5, 4)
    lo = float(np.asarray(hand.read_joint_lower_limit(), dtype=float).reshape(5, 4)[f, j])
    hi = float(np.asarray(hand.read_joint_upper_limit(), dtype=float).reshape(5, 4)[f, j])
    goal = float(np.clip(start[f, j] + args.delta, lo + 0.02, hi - 0.02))
    n = 120
    for i in range(1, n + 1):
        q = start.copy()
        q[f, j] = start[f, j] + (goal - start[f, j]) * (0.5 - 0.5 * np.cos(np.pi * i / n))
        controller.set_joint_target_position(q)
        time.sleep(0.01)
    time.sleep(0.8)
    now = float(np.asarray(controller.get_joint_actual_position(), dtype=float).reshape(5, 4)[f, j])
    print("@@JOG " + json.dumps({"finger": f, "joint": j, "from": round(float(start[f, j]), 3), "to": round(now, 3),
                                 "target": round(goal, 3), "lower": round(lo, 3), "upper": round(hi, 3),
                                 "clipped": abs(goal - (start[f, j] + args.delta)) > 1e-6}), flush=True)


if __name__ == "__main__":
    main()

"""只读地盯着 Wuji 手的关节温度, 每 2 秒向 stdout 打一行 '@@TEMP {json}'(网页面板在手空闲时用)。

不使能、不下发任何指令。手被别的程序占用时连不上, 直接退出。
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np


def main():
    import wujihandpy
    try:
        hand = wujihandpy.Hand()
    except Exception as e:
        print(f"连不上手: {type(e).__name__}", flush=True)
        sys.exit(1)
    fails = 0
    while True:
        try:
            temps = np.asarray(hand.read_joint_temperature(), dtype=float).reshape(5, 4)
            err = np.asarray(hand.read_joint_error_code()).reshape(5, 4)
            print("@@TEMP " + json.dumps({"temps": temps.round(1).tolist(), "errors": err.astype(int).tolist()}), flush=True)
            fails = 0
        except Exception as e:
            fails += 1
            if fails >= 3:
                print(f"读温度失败: {type(e).__name__}: {e}", flush=True)
                sys.exit(1)
        time.sleep(2.0)


if __name__ == "__main__":
    main()

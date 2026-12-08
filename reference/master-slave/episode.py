"""示教数据: 一条示教 = runs/demo_日期_时间/ 一个文件夹。

  <相机名>.mp4            每路相机一个视频(mp4v), 每一帧都是采集到的原帧(已按配置裁剪/旋转)
  <相机名>_frames.csv     视频第 N 帧的采集时刻(t_mono: V4L2 驱动打的单调钟; t_unix = t_mono + 偏移)
  state.csv               STATE_HZ 次/秒: 臂和手的指令、实测、手套输入(由 teleop.py 写, 见 COLUMNS)
  meta.json               任务名、时长、各路帧数/丢帧、配置快照

所有时刻都是同一台电脑的 CLOCK_MONOTONIC, 所以视频帧和 state.csv 可以直接按 t_mono 对齐。
这是不绑定训练框架的原始格式: 动作 = cmd_q*(臂) + hand_tgt_*(手), 观测 = meas_q* + hand_pos_* + hand_eff_* + 三路画面。
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

STATE_HZ = 50.0
ARM_DOF, HAND_DOF, KP = 7, 20, 21


def columns():
    hand = [f"f{f}j{j}" for f in range(5) for j in range(4)]
    return (["t_mono", "t_unix", "arm_state", "arm_enabled"]
            + [f"lead_q{i}" for i in range(ARM_DOF)]          # 主臂关节角(rad)
            + [f"cmd_q{i}" for i in range(ARM_DOF)]           # 这一拍下发给从臂的关节角; 没在跟随时为空
            + [f"meas_q{i}" for i in range(ARM_DOF)]          # 从臂实测关节角
            + [f"hand_tgt_{h}" for h in hand]                 # 下发给手的目标角(重定向输出)
            + ["hand_tgt_age"]                                # 这个目标是多少秒前下发的
            + [f"hand_pos_{h}" for h in hand]                 # 手的实测关节角
            + [f"hand_eff_{h}" for h in hand]                 # 手的 effort(A, 滤波后的电流域驱动量)
            + [f"kp{i}_{a}" for i in range(KP) for a in "xyz"])   # 手套 21 个关键点(m)


def _fmt(values, n, digits=5):
    if values is None:
        return [""] * n
    v = np.asarray(values, dtype=float).reshape(-1)
    if v.shape != (n,):
        return [""] * n
    return [f"{x:.{digits}f}" if np.isfinite(x) else "" for x in v]


class StateLogger(threading.Thread):
    """在 teleop 进程里按固定频率把当前状态写成一行。只读各个环已有的最近值, 不碰硬件指令。"""

    def __init__(self, out_dir, arm_loop=None, follower=None, hand_loop=None, hz=STATE_HZ):
        super().__init__(name="state-logger", daemon=True)
        self.dir = Path(out_dir)
        self.arm, self.follower, self.hand = arm_loop, follower, hand_loop
        self.period = 1.0 / hz
        self.t_off = time.time() - time.monotonic()
        self.rows, self.errors, self.t0 = 0, 0, None
        self._stop_evt = threading.Event()
        self.file = open(self.dir / "state.csv", "w", encoding="utf-8")
        self.file.write(",".join(columns()) + "\n")

    def _row(self, t):
        arm, hand = self.arm, self.hand
        row = [f"{t:.6f}", f"{t + self.t_off:.6f}"]
        if arm is not None:
            row += [arm.ctl.state, str(int(bool(self.follower.is_enabled())))]
            row += _fmt(arm.lead_q, ARM_DOF) + _fmt(getattr(arm, "cmd_q", None), ARM_DOF) + _fmt(arm.meas_q, ARM_DOF)
        else:
            row += ["", ""] + [""] * (3 * ARM_DOF)
        if hand is not None:
            row += _fmt(hand.last_q, HAND_DOF)
            row += ["" if hand.last_q is None else f"{t - hand.last_ok:.3f}"]
            pos = eff = None
            c = hand.controller
            if hasattr(c, "get_joint_actual_position"):
                try:
                    pos, eff = c.get_joint_actual_position(), c.get_joint_actual_effort()
                except Exception:
                    self.errors += 1
            row += _fmt(pos, HAND_DOF) + _fmt(eff, HAND_DOF) + _fmt(hand.last_kp, 3 * KP)
        else:
            row += [""] * (3 * HAND_DOF + 1 + 3 * KP)
        return row

    def run(self):
        next_tick = self.t0 = time.monotonic()
        while not self._stop_evt.is_set():
            self.file.write(",".join(self._row(time.monotonic())) + "\n")
            self.rows += 1
            next_tick += self.period
            dt = next_tick - time.monotonic()
            if dt > 0:
                self._stop_evt.wait(dt)
            else:
                next_tick = time.monotonic()

    def stop(self):
        """返回摘要 {rows, hz, errors}。"""
        self._stop_evt.set()
        self.join(timeout=1.0)
        self.file.close()
        dur = (time.monotonic() - self.t0) if self.t0 else 0.0
        return {"dir": str(self.dir), "rows": self.rows, "errors": self.errors,
                "hz": round(self.rows / dur, 1) if dur > 0.2 else None}

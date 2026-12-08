"""夹持演示的状态机(纯逻辑, 不连硬件): 合拢到档 → 停住 → 看到滑动就加一档 → 还滑再加, 到最高档为止。
物体掉了或要重来: regrasp() 张开到开始姿态 → ready 等人把臂对准 → go() 用更高一档重新合拢。

握力只加不减: 加一档 = 从现在的位置继续往里合, 不松开、不退回(退回时力和档位对不上)。
"到档"的判断和标定时(autopress effort 档位)一样: 指根关节的 |effort| 取最近两次 15 Hz 采样里较小的那个。
"""
from __future__ import annotations

from collections import deque

import numpy as np

EFFORT_SUM_HARD = 8.0        # 用户定的整手红线, 只能低不能高
LEVEL_FRACTION = 0.9         # 最高档不超过单关节上限的这个比例
DEFAULTS = {
    "fingers": [1], "joints": [0, 2, 3], "levels": [0.4, 0.7, 1.0, 1.3], "start_level": 0.4,
    "close_rate": 0.03, "press_rate": 0.01, "contact_effort": 0.2, "release_rate": 0.1,
    "max_travel": 0.8, "ramp_timeout_s": 25.0, "settle_s": 1.0, "max_effort_sum": EFFORT_SUM_HARD,
    "max_temp": 80.0, "hard_temp": 83.0, "hard_temp_s": 5.0, "effort_limit": 1.5, "feedback_timeout_s": 0.5,
}


class GripDemo:
    def __init__(self, cfg, start_pos, upper, log=print):
        c = dict(DEFAULTS, **{k: v for k, v in (cfg or {}).items() if v is not None})
        c["levels"] = sorted(float(x) for x in c["levels"])
        if not 0 < c["max_effort_sum"] <= EFFORT_SUM_HARD:
            raise ValueError(f"整手 effort 上限必须在 0 到 {EFFORT_SUM_HARD:g} 之间")
        if not c["levels"] or c["levels"][0] < 0.2 or c["levels"][-1] > LEVEL_FRACTION * c["effort_limit"] + 1e-9:
            raise ValueError(f"档位要在 0.2 到 {LEVEL_FRACTION * c['effort_limit']:g} A 之间")
        if c["start_level"] not in c["levels"]:
            raise ValueError("start_level 必须是 levels 里的一个")
        if c["max_temp"] > 80 or c["hard_temp"] > 83 or c["max_temp"] >= c["hard_temp"]:
            raise ValueError("温度: 停止加力不超过 80 °C, 立刻松开不超过 83 °C")
        if not c["fingers"] or any(f not in (1, 2, 3, 4) for f in c["fingers"]):
            raise ValueError("出力手指只能是食指到小指(1–4); 拇指当固定的砧座, 不出力")
        self.c, self.log = c, log
        self.start = np.asarray(start_pos, dtype=float).reshape(5, 4).copy()
        up = np.asarray(upper, dtype=float).reshape(5, 4)
        self.room = {f: float(min(c["max_travel"], (up[f, c["joints"]] - 0.03 - self.start[f, c["joints"]]).min()))
                     for f in c["fingers"]}
        self.off = {f: 0.0 for f in c["fingers"]}
        self.level = c["levels"].index(c["start_level"])
        self.reached = {f: False for f in c["fingers"]}
        self.touch = {f: False for f in c["fingers"]}
        self.hist = {f: deque(maxlen=2) for f in c["fingers"]}
        self.state, self.why, self.adds = "close", "", 0
        self.t_state = self.t_prev = self.t_dec = None
        self.hot_since, self.t_fb = None, None
        self.released = False

    def target(self):
        q = self.start.copy()
        for f, o in self.off.items():
            q[f, self.c["joints"]] += o
        return q

    def _go(self, s, t, why=""):
        self.state, self.t_state = s, t
        if why:
            self.why = why
            self.log(f"[夹持] {why}")

    def release(self, t, why):
        if self.state not in ("open", "done"):
            self._go("open", t, why)

    def regrasp(self, t, up=True):
        """张开, 等重新对准。up: 重新合拢时用高一档(已是最高档就还用最高档)。"""
        if self.state in ("open", "done", "reopen", "ready"):
            return False
        if up:
            self.level = min(self.level + 1, len(self.c["levels"]) - 1)
        self._go("reopen", t, f"张开, 准备用 {self.c['levels'][self.level]:g} A 重新抓")
        return True

    def go(self, t):
        """ready 状态下开始重新合拢。"""
        if self.state != "ready":
            return False
        self.reached = {f: False for f in self.c["fingers"]}
        self.touch = {f: False for f in self.c["fingers"]}
        for h in self.hist.values():
            h.clear()
        self._go("close", t, "重新合拢")
        return True

    def on_slip(self, t):
        """外部(相机)报滑动时调用。只有停稳后才算, 加力期间物体在手里的小移动不算。"""
        c = self.c
        if self.state != "hold" or t - self.t_state < c["settle_s"]:
            return False
        if self.level + 1 >= len(c["levels"]):
            self.why = "已经是最高档, 还在滑"
            return False
        if getattr(self, "no_more", ""):
            self.why = self.no_more
            return False
        self.level += 1
        self.adds += 1
        self.reached = {f: False for f in c["fingers"]}
        self._go("add", t, f"滑动 → 加到 {c['levels'][self.level]:g} A")
        return True

    def step(self, t, effort, temp=None):
        """effort: 20 个关节(或 5×4)的电流; temp: 最高关节温度。返回 True 表示已经完全松开。"""
        c = self.c
        if self.t_prev is None:
            self.t_prev = self.t_state = self.t_dec = t
        dt = min(0.1, max(0.0, t - self.t_prev))
        self.t_prev = t
        if effort is None:
            if self.t_fb is not None and t - self.t_fb > c["feedback_timeout_s"]:
                self.release(t, "手的反馈断了, 松开")
            e = None
        else:
            self.t_fb = t
            e = np.abs(np.asarray(effort, dtype=float).reshape(5, 4))
        total = float(e.sum()) if e is not None else 0.0
        self.no_more = ""
        if e is not None and total > c["max_effort_sum"]:
            self.release(t, f"整手 effort 总和 {total:.2f} 超过 {c['max_effort_sum']:g}, 松开")
        elif total >= 0.95 * c["max_effort_sum"]:
            self.no_more = "整手 effort 接近上限, 不再加"
        if temp is not None:
            if temp >= c["hard_temp"]:
                self.hot_since = t if self.hot_since is None else self.hot_since
                if t - self.hot_since >= c["hard_temp_s"]:
                    self.release(t, f"温度 ≥{c['hard_temp']:g} °C 持续 {c['hard_temp_s']:g} 秒, 松开")
            else:
                self.hot_since = None
            if temp >= c["max_temp"]:
                self.no_more = self.no_more or f"温度 ≥{c['max_temp']:g} °C, 不再加力"
        if e is not None and t - self.t_dec >= 1 / 15 - 1e-6:       # 和标定一样的 15 Hz 采样
            self.t_dec = t
            for f in c["fingers"]:
                self.hist[f].append(float(e[f, min(c["joints"])]))
        if self.state in ("close", "add"):
            if self.no_more:
                self._go("hold", t, self.no_more)
            elif t - self.t_state > c["ramp_timeout_s"]:
                self._go("hold", t, "超时没到档, 停在现在的力")
            else:
                for f in c["fingers"]:
                    h = self.hist[f]
                    got = min(h) if len(h) == 2 else 0.0
                    if self.reached[f]:
                        continue
                    if got >= c["levels"][self.level]:
                        self.reached[f] = True
                        continue
                    self.touch[f] = self.touch[f] or got >= c["contact_effort"]
                    rate = c["press_rate"] if (self.touch[f] or self.state == "add") else c["close_rate"]
                    if self.off[f] + rate * dt > self.room[f]:
                        self._go("hold", t, "行程到头还没到档")
                        break
                    self.off[f] += rate * dt
                if self.state in ("close", "add") and all(self.reached.values()):
                    self._go("hold", t, f"到 {c['levels'][self.level]:g} A, 停住")
        elif self.state in ("open", "reopen"):
            for f in c["fingers"]:
                self.off[f] = max(0.0, self.off[f] - c["release_rate"] * dt)
            if all(o <= 0 for o in self.off.values()) and t - self.t_state > 0.5:
                if self.state == "open":
                    self._go("done", t)
                    self.released = True
                else:
                    self._go("ready", t, "已张开, 把臂对准后按 g 重新抓")
        return self.state == "done"

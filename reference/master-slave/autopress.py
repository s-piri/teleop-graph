"""程序自动下压: 让一根手指的一个关节按"加载→卸载"的台阶去压秤, 每个台阶稳住后自动标记稳定段。

不直接碰硬件: 由 tools/grip_bench.py 每帧调用 step(), 通过回调下发关节目标、发标记。
其余关节全程保持录制开始时的姿态。任何异常/结束都回到开始姿态。

流程(每个循环):
  基线(悬空标一段) → 慢慢下压直到秤有读数(接触) → 逐级加载: 压到读数 ≥ 该级, 停住, 等读数稳, 标 hold_s 秒
  → 顶到上限(effort 到顶 / 行程到头 / 读数到 max_force)时标最后一级 → 逐级卸载 → 回到开始姿态。
"""
from __future__ import annotations

from collections import deque

import numpy as np

DEFAULTS = {
    "finger": 1,                 # 0 拇指 1 食指 2 中指 3 无名指 4 小指
    "joints": [0, 2, 3],         # 一起转的关节: 0 指根屈曲, 2/3 两个指节屈曲(1 是侧摆, 只有拇指可以选)
    "effort_limit": 0.0,         # 本次录制的单关节 effort 上限(A); 0 = 用 config.json 里的 effort_limit_auto
    "mode": "ramp",              # effort: 按 effort 档位停住读秤(加载+卸载); ramp: 连续慢加力到顶再松开; steps: 按读数分级
    "effort_levels": [0.4, 0.7, 1.0, 1.3, 1.6],   # effort 模式的各档(A): 指根关节 effort 到这个值就停住
    "direction": 1,              # +1: 关节角增大是往下压
    "levels": [200, 500, 800, 1100, 1400],   # 各级目标读数(仪表单位, 已减无接触读数)
    "cycles": 3,                 # 用于拟合的循环数
    "val_cycles": 1,             # 用于独立验证的循环数
    "hold_s": 3.0,               # 每级标记多久
    "contact": 15.0,             # 读数超过这个算碰到秤
    "max_force": 1600.0,         # 读数到这个就不再加力
    "max_travel": 0.8,           # 关节最多离开始姿态多远(rad)
    "approach_rate": 0.02,       # 接触前的下压速度(rad/s)
    "press_rate": 0.01,          # 接触后的加/卸力速度(rad/s)
    "settle_tol": 20.0,          # 最近 1 秒读数峰峰值小于这个算稳(仪表单位)
    "settle_timeout": 5.0,
    "stale_abort_s": 8.0,        # 这么久读不到秤就中止
    "max_effort_sum": 8.0,       # 整只手 20 个关节 |effort| 之和的上限(A): 接近就不再加力, 超过就中止
    "plateau_rad": 0.05,         # 关节又走了这么多而读数没再涨 → 认为到顶
    "sat_time_s": 3.0,           # 任一出力关节顶在上限累计这么久 → 到顶, 立刻松开(不在高出力下逗留)
    "ramp_timeout_s": 25.0,      # 一次加力最长这么久
    "return_rate": 0.1,          # 松开的速度(rad/s)
    "max_temp": 80.0,            # 任一关节到这个温度 → 不打断当前按压, 但做完这个循环后不再开始新的
    "hard_temp": 83.0,           # 按压途中最高温度 ≥ 这个值并持续 hard_temp_s 秒 → 立刻松开, 收尾后结束
    "hard_temp_s": 5.0,
    "start_temp": 0.0,           # >0 时: 每个循环开始前最高温度要低于这个, 否则先等降温; 0 = 不等(默认)
    "cool_timeout_s": 300.0,     # 等降温最多等这么久
}


EFFORT_SUM_HARD_LIMIT = 8.0      # 用户定的最后一道安全线, 页面上只能往下调
EFFORT_LIMIT_HARD = 2.0          # 自动录制的单关节 effort 上限最高只能到这里(用户定的)
TEMP_HARD_LIMIT = 80.0           # "停新循环"的温度最高只能设到这里
LEVEL_FRACTION = 0.9             # effort 档位最高只能到单关节上限的这个比例
HARD_TEMP_LIMIT = 83.0           # "立刻松开"的温度最高只能设到这里(固件 85 °C 开始降额)


def config(data=None):
    cfg = dict(DEFAULTS)
    for k, v in (data or {}).items():
        if k in cfg and v not in (None, ""):
            cfg[k] = v
    if isinstance(cfg["levels"], str):
        cfg["levels"] = [float(x) for x in cfg["levels"].replace("，", ",").split(",") if x.strip()]
    cfg["levels"] = sorted(float(x) for x in cfg["levels"])
    if isinstance(cfg["effort_levels"], str):
        cfg["effort_levels"] = [float(x) for x in cfg["effort_levels"].replace("，", ",").split(",") if x.strip()]
    cfg["effort_levels"] = sorted({round(float(x), 3) for x in cfg["effort_levels"]})
    for k in ("finger", "cycles", "val_cycles"):
        cfg[k] = int(cfg[k])
    if isinstance(cfg["joints"], str):
        cfg["joints"] = [int(x) for x in cfg["joints"].replace("，", ",").split(",") if x.strip()]
    cfg["joints"] = sorted({int(j) for j in cfg["joints"]})
    if cfg["mode"] not in ("ramp", "steps", "effort"):
        raise ValueError("mode 只能是 effort、ramp 或 steps")
    if cfg["mode"] == "effort":
        for k, v in (("hold_s", 5.0), ("cycles", 5), ("val_cycles", 0)):     # 档位模式的默认值
            if (data or {}).get(k) in (None, ""):
                cfg[k] = v
    for k in ("hold_s", "contact", "max_force", "max_travel", "approach_rate", "press_rate",
              "settle_tol", "settle_timeout", "stale_abort_s", "max_effort_sum", "plateau_rad",
              "sat_time_s", "ramp_timeout_s", "return_rate", "max_temp", "start_temp", "cool_timeout_s",
              "hard_temp", "hard_temp_s"):
        cfg[k] = float(cfg[k])
    cfg["direction"] = 1 if float(cfg["direction"]) >= 0 else -1
    if not (0 <= cfg["finger"] <= 4) or not cfg["joints"] or not set(cfg["joints"]) <= {0, 1, 2, 3}:
        raise ValueError("手指编号 0–4; 关节编号 0–3")
    if 1 in cfg["joints"] and cfg["finger"] != 0:
        raise ValueError("1 号关节是侧摆, 只有拇指可以选它来出力")
    cfg["effort_limit"] = float(cfg["effort_limit"] or 0)
    if cfg["effort_limit"] and not (0.3 <= cfg["effort_limit"] <= EFFORT_LIMIT_HARD):
        raise ValueError(f"单关节 effort 上限要在 0.3–{EFFORT_LIMIT_HARD:g} A 之间")
    if cfg["mode"] == "effort":
        top = LEVEL_FRACTION * (cfg["effort_limit"] or EFFORT_LIMIT_HARD)
        if not cfg["effort_levels"] or len(cfg["effort_levels"]) > 8:
            raise ValueError("effort 档位要填 1–8 个")
        if cfg["effort_levels"][0] < 0.2 or cfg["effort_levels"][-1] > top + 1e-9:
            raise ValueError(f"effort 档位要在 0.2 到 {top:g} A 之间(最高档不超过单关节上限的 {LEVEL_FRACTION:.0%}, 上限只当保护)")
        if cfg["hold_s"] > 10:
            raise ValueError("每档最多停 10 秒")
    if not cfg["levels"] or cfg["levels"][0] <= cfg["contact"]:
        raise ValueError("力级不能为空, 且最小一级要大于接触阈值")
    if cfg["levels"][-1] > cfg["max_force"]:
        raise ValueError("最大一级超过了读数上限 max_force")
    if cfg["cycles"] < 1 or cfg["val_cycles"] < 0 or cfg["cycles"] + cfg["val_cycles"] > 20:
        raise ValueError("循环数不合理")
    if not (0 < cfg["max_travel"] <= 1.5 and 0 < cfg["press_rate"] <= 0.05 and 0 < cfg["approach_rate"] <= 0.2):
        raise ValueError("行程或速度超出允许范围")
    if not (0 < cfg["max_effort_sum"] <= EFFORT_SUM_HARD_LIMIT):
        raise ValueError(f"整手 effort 总和上限必须在 0 到 {EFFORT_SUM_HARD_LIMIT:g} 之间")
    if not (0.01 <= cfg["plateau_rad"] <= 0.2):
        raise ValueError("plateau_rad 超出允许范围")
    if not (0.2 <= cfg["sat_time_s"] <= 5 and 5 <= cfg["ramp_timeout_s"] <= 60 and 0.02 <= cfg["return_rate"] <= 0.3):
        raise ValueError("到顶停留时间、加力时限或松开速度超出允许范围")
    if not (cfg["max_temp"] < cfg["hard_temp"] <= HARD_TEMP_LIMIT and 1 <= cfg["hard_temp_s"] <= 10):
        raise ValueError(f"立刻松开的温度要高于停新循环的温度、且不超过 {HARD_TEMP_LIMIT:g} °C; 持续时间 1–10 秒")
    if not (50 <= cfg["max_temp"] <= TEMP_HARD_LIMIT) or not (cfg["start_temp"] == 0 or 40 <= cfg["start_temp"] < cfg["max_temp"]):
        raise ValueError(f"温度设置不合理: 中止温度要在 50–{TEMP_HARD_LIMIT:g} °C; 开始温度填 0(不等)或低于中止温度")
    if cfg["hold_s"] < 2.0:
        raise ValueError("每级至少保持 2 秒")
    return cfg


class AutoPress:
    def __init__(self, cfg, start_pos, lower, upper, effort_limit, zero, send, mark, log=print):
        self.c = config(cfg)
        self.start = np.asarray(start_pos, dtype=float).reshape(5, 4).copy()
        f, js = self.c["finger"], self.c["joints"]
        lo, hi = np.asarray(lower, dtype=float).reshape(5, 4)[f, js], np.asarray(upper, dtype=float).reshape(5, 4)[f, js]
        room = (hi - 0.03 - self.start[f, js]) if self.c["direction"] > 0 else (self.start[f, js] - lo - 0.03)
        self.max_offset = max(0.0, min(self.c["max_travel"], float(room.min())))
        self.levels = {"steps": self.c["levels"], "effort": self.c["effort_levels"]}.get(
            self.c["mode"], self.c["levels"][-1:])
        self.stops = {}                  # effort 模式: 这个循环里 {档位: 到档时的关节偏移}, 卸载时退回这些位置
        self.table = []                  # effort 模式: 每次停住的记录(给日志看)
        self.eff_lim = None if effort_limit is None else np.asarray(effort_limit, dtype=float).reshape(5, 4)[f, js]
        self.bad = ""
        if self.c["mode"] == "effort" and self.eff_lim is not None \
                and self.levels[-1] > LEVEL_FRACTION * float(self.eff_lim[0]) + 1e-9:
            self.bad = (f"最高档 {self.levels[-1]:g} A 超过了当前单关节上限 {float(self.eff_lim[0]):g} A 的 "
                        f"{LEVEL_FRACTION:.0%}, 把档位调低")
        self.effhist = deque()           # (t, 出力关节的 |effort|) 最近 1 秒
        self.eff_sum = 0.0
        self.best_v, self.best_offset = -np.inf, 0.0
        self.sat_t, self.temp, self.peaks = 0.0, None, []
        self.hot_since, self.stop_after = None, ""
        self.zero, self.send, self.mark, self.log = float(zero), send, mark, log
        self.offset = 0.0
        self.cycle = 0
        self.state, self.t_state, self.t_prev = "wait", None, None
        self.hist = deque()              # (t, 读数) 最近 1 秒
        self.t_valid = None
        self.v = None
        self.queue = []                  # 本循环还要做的 (阶段, 目标读数)
        self.phase, self.level, self.top = "baseline", None, False
        self.reached = []
        self.done, self.error = False, ""
        self.total = self.c["cycles"] + self.c["val_cycles"]

    # ---- 小工具 ----
    def _go(self, state, t):
        self.state, self.t_state = state, t

    def _cmd(self):
        q = self.start.copy()
        q[self.c["finger"], self.c["joints"]] += self.c["direction"] * self.offset
        self.send(q)

    def _fresh(self, t):
        return self.t_valid is not None and t - self.t_valid < 1.0

    def _feed(self, t, feedback):
        if feedback is None:
            return
        eff = np.abs(np.asarray(feedback[1], dtype=float).reshape(5, 4))
        self.eff_sum = float(eff.sum())
        self.effhist.append((t, eff[self.c["finger"], self.c["joints"]]))
        while self.effhist and t - self.effhist[0][0] > 1.0:
            self.effhist.popleft()

    def _trigger(self):
        """判断"到档"用的 effort: 指根(编号最小的出力关节)最近两帧里较小的那个, 单帧毛刺不算。"""
        if len(self.effhist) < 2:
            return 0.0
        return float(min(self.effhist[-1][1][0], self.effhist[-2][1][0]))

    def _saturated(self, every=True):
        """出力关节最近 1 秒内顶到过上限: every=True 要全部都到, False 只要有一个到。"""
        if not self.effhist or self.eff_lim is None:
            return False
        hit = np.max([e for _, e in self.effhist], axis=0) >= 0.97 * self.eff_lim
        return bool(np.all(hit) if every else np.any(hit))

    def _plateau(self, fresh):
        """关节继续走了 plateau_rad 而读数没有再涨 5 以上: 力已经加不上去了。"""
        if fresh and self.v > self.best_v + 5.0:
            self.best_v, self.best_offset = self.v, self.offset
        return self.offset - self.best_offset >= self.c["plateau_rad"]

    def _abort(self, t, why):
        self.error = why
        self.log(f"[自动] ⚠ 中止: {why}; 手指回到开始姿态")
        if self.state == "hold":
            self._mark("end")
        self.cycle = self.total          # 不再做后面的循环
        self._go("return", t)

    def _mark(self, action):
        split = "fit" if self.cycle < self.c["cycles"] else "validation"
        self.mark({"type": "segment", "action": action, "cycle": str(self.cycle + 1),
                   "phase": self.phase, "split": split, "level": "" if self.level is None else f"{self.level:g}"})

    def row(self):
        """每帧记一行(给拟合脚本用): 循环、用途、状态、阶段、关节偏移。"""
        split = "fit" if self.cycle < self.c["cycles"] else "validation"
        return [min(self.cycle + 1, self.total), split, self.state, self.phase, f"{self.offset:.5f}",
                "" if self.level is None else f"{self.level:g}"]

    def status(self):
        names = {"wait": "准备", "approach": "下压找接触", "ramp": "加力", "settle": "等读数稳定",
                 "hold": "标记中", "return": "松开", "done": "完成"}
        if self.state == "wait" and self.c["start_temp"] > 0 and self.temp is not None and self.temp > self.c["start_temp"]:
            names["wait"] = f"等手降温(现在 {self.temp:.0f} °C, 低于 {self.c['start_temp']:g} 才开始)"
        s = f"循环 {min(self.cycle + 1, self.total)}/{self.total} · {names.get(self.state, self.state)}"
        if self.state in ("ramp", "settle", "hold") and self.level is not None:
            s += f" · {'加载' if self.phase == 'loading' else '卸载'}到 {self.level:g}" + (" A 档" if self.c["mode"] == "effort" else "")
        return s + (f" · 已中止: {self.error}" if self.error else "")

    def status_en(self):
        """status() 的英文版, 给面板英文界面用(中止原因 self.error 仍是中文)。"""
        names = {"wait": "ready", "approach": "pressing down to find contact", "ramp": "loading",
                 "settle": "waiting for the reading to settle", "hold": "marking", "return": "releasing", "done": "done"}
        if self.state == "wait" and self.c["start_temp"] > 0 and self.temp is not None and self.temp > self.c["start_temp"]:
            names["wait"] = f"waiting for the hand to cool (now {self.temp:.0f} °C, starts below {self.c['start_temp']:g})"
        s = f"cycle {min(self.cycle + 1, self.total)}/{self.total} · {names.get(self.state, self.state)}"
        if self.state in ("ramp", "settle", "hold") and self.level is not None:
            s += f" · {'loading' if self.phase == 'loading' else 'unloading'} to {self.level:g}" + (" A level" if self.c["mode"] == "effort" else "")
        return s + (f" · aborted: {self.error}" if self.error else "")

    # ---- 每帧调用 ----
    def step(self, t, value, feedback, temp=None):
        """value: 这一帧的秤读数(认不出为 None); temp: 当前最高关节温度。返回 True 表示全部做完。"""
        if temp is not None:
            self.temp = float(temp)
        if self.done:
            return True
        if self.t_state is None:
            self.t_state = self.t_prev = t
        dt = min(0.2, max(0.0, t - self.t_prev))
        self.t_prev = t
        if value is not None:
            self.v, self.t_valid = float(value) - self.zero, t
            self.hist.append((t, self.v))
        while self.hist and t - self.hist[0][0] > 1.0:
            self.hist.popleft()
        c, fresh, el = self.c, self._fresh(t), t - self.t_state
        self._feed(t, feedback)
        if self.state in ("ramp", "settle", "hold") and self._saturated(every=False):
            self.sat_t += dt                          # 这个循环里顶在上限的累计时间
        if self.temp is not None and self.state != "done":
            if self.temp >= c["max_temp"] and not self.stop_after and not self.error:
                self.stop_after = f"关节温度到了 {self.temp:.0f} °C(≥{c['max_temp']:g}), 做完这个循环后不再继续"
                self.log(f"[自动] ⚠ {self.stop_after}")
            self.hot_since = (self.hot_since if self.hot_since is not None else t) if self.temp >= c["hard_temp"] else None
            if (self.hot_since is not None and t - self.hot_since >= c["hard_temp_s"]
                    and (self.state in ("approach", "ramp", "settle") or (self.state == "hold" and self.phase != "baseline"))):
                self._abort(t, f"关节温度 ≥{c['hard_temp']:g} °C 已持续 {c['hard_temp_s']:g} 秒(现在 {self.temp:.0f} °C), 立刻松开")
        if self.stop_after and not self.error and (self.state == "wait" or
                                                   (self.state == "hold" and self.phase == "baseline")):
            self._abort(t, self.stop_after.replace("做完这个循环后不再继续", "不再开始新的按压"))
        if self.state not in ("return", "done") and self.eff_sum > c["max_effort_sum"]:
            self._abort(t, f"整手 effort 总和 {self.eff_sum:.2f} 超过上限 {c['max_effort_sum']:g}")

        if self.state in ("approach", "ramp", "settle", "hold") and self.t_valid is not None \
                and t - self.t_valid > c["stale_abort_s"]:
            self._abort(t, f"{c['stale_abort_s']:g} 秒读不到秤读数(屏幕熄了、被挡住, 或数字认不清: 看秤上有没有数字, 有的话重新训练识别)")
        elif self.state not in ("return", "done") and fresh and self.v > c["max_force"] * 1.15:
            self._abort(t, f"读数 {self.v:g} 超过上限")

        if self.state == "wait":                      # 悬空: 先标基线
            if c["start_temp"] > 0 and self.temp is not None and self.temp > c["start_temp"]:
                if el >= c["cool_timeout_s"]:
                    self._abort(t, f"等了 {c['cool_timeout_s']:g} 秒手还没降到 {c['start_temp']:g} °C(现在 {self.temp:.0f} °C)")
            elif el >= 1.5:
                if self.bad:
                    self._abort(t, self.bad)
                elif self.t_valid is None:
                    self._abort(t, "读不到秤读数, 请先点亮秤并确认识别正常")
                elif abs(self.v) > c["contact"]:
                    self._abort(t, f"开始时秤上已有读数 {self.v:g}: 手指要悬空、秤要归零")
                else:
                    self.phase, self.level, self.top = "baseline", None, False
                    self._mark("start")
                    self._go("hold", t)
        elif self.state == "approach":
            if fresh and self.v >= c["contact"]:
                self.log(f"[自动] 循环 {self.cycle + 1}: 碰到秤(关节走了 {self.offset:.3f} rad)")
                self._next_level(t)
            elif self.offset >= self.max_offset:
                self._abort(t, "走到行程上限还没碰到秤: 检查开始姿态(指腹应在秤面上方很近处)和下压方向")
            elif fresh:
                self.offset = min(self.max_offset, self.offset + c["approach_rate"] * dt)
        elif self.state == "ramp":
            up = self.phase == "loading"
            reached = fresh and ((up and self.v >= self.level) or (not up and self.v <= self.level))
            top = up and (self._saturated() or self.sat_t >= c["sat_time_s"] or self._plateau(fresh)
                          or el >= c["ramp_timeout_s"] or self.offset >= self.max_offset
                          or self.eff_sum >= 0.95 * c["max_effort_sum"]
                          or (fresh and self.v >= c["max_force"]))
            if c["mode"] == "effort":
                self._ramp_effort(t, up, top, fresh, dt)
            elif up and c["mode"] == "ramp" and (top or reached):
                # 连续加力: 到顶/到目标就立刻松开, 不在最大出力下停留
                self.peaks.append(self.v)
                self.log(f"[自动] 循环 {self.cycle + 1}: 到顶 {self.v if self.v is not None else float('nan'):.0f}, "
                         f"加力 {el:.1f} 秒, 其中顶在上限 {self.sat_t:.1f} 秒 → 松开")
                self.queue = []
                self._go("return", t)
            elif top:
                self.top = True                       # 分级模式: 就在这里标最后一级
                self._go("settle", t)
            elif reached:
                self._go("settle", t)
            elif not up and self.offset <= 0.0:
                self.queue = []                       # 已经退回开始姿态, 卸载结束
                self._go("return", t)
            elif fresh:
                self.offset = float(np.clip(self.offset + (1 if up else -1) * c["press_rate"] * dt,
                                            0.0, self.max_offset))
        elif self.state == "settle":
            vals = [v for _, v in self.hist]
            steady = len(vals) >= 5 and max(vals) - min(vals) <= c["settle_tol"]
            if el >= 1.0 and (steady or el >= c["settle_timeout"]):
                if self.phase == "unloading" and self.v is not None and self.v < c["contact"]:
                    self.queue = []                   # 已经离开秤面, 这一级没有意义
                    self._go("return", t)
                else:
                    self._mark("start")
                    self._go("hold", t)
        elif self.state == "hold":
            if el >= c["hold_s"] + 0.15:
                self._mark("end")
                if self.phase == "baseline":
                    self.queue = [("loading", lv) for lv in self.levels]
                    self.reached, self.sat_t, self.stops = [], 0.0, {}
                    self._go("approach", t)
                else:
                    if c["mode"] == "effort":
                        self.table.append((self.cycle + 1, self.phase, self.level, self.v))
                        self.log(f"[自动] 循环 {self.cycle + 1} {'加载' if self.phase == 'loading' else '卸载'} "
                                 f"{self.level:g} A 档: 停住 {c['hold_s']:g} 秒后读数 "
                                 + ("读不出" if not fresh else f"{self.v:.0f}"))
                        if self.phase == "loading" and not self.queue:
                            self._unload_queue()
                    elif self.phase == "loading":
                        self.reached.append(self.v if self.v is not None else self.level)
                        if self.top or not any(p == "loading" for p, _ in self.queue):
                            peak = max(self.reached)
                            self.queue = [("unloading", lv) for lv in reversed(self.levels)
                                          if lv < peak - 30 and c["mode"] == "steps"]
                    self._next_level(t)
        elif self.state == "return":
            self.offset = max(0.0, self.offset - c["return_rate"] * dt)
            if self.offset <= 0.0 and el >= 1.5:
                if self.stop_after and not self.error:
                    self.error, self.cycle = self.stop_after.replace("做完这个循环后不再继续", "已做完当时的循环并结束"), self.total
                self.cycle += 1
                if self.cycle >= self.total:
                    self.done = True
                    self._go("done", t)
                    self.log("[自动] 全部循环完成" if not self.error else "[自动] 已中止并回到开始姿态")
                else:
                    self._go("wait", t)
        self._cmd()
        return self.done

    def _next_level(self, t):
        if not self.queue:
            self._go("return", t)
            return
        self.phase, self.level = self.queue.pop(0)
        # 读数已经越过后面的级(压过头了)就跳过去, 免得在同一个力上重复标几段
        while (self.c["mode"] != "effort" and self.phase == "loading" and self.queue and self.queue[0][0] == "loading"
               and self.v is not None and self.v >= self.queue[0][1]):
            self.phase, self.level = self.queue.pop(0)
        self.top = False
        self.best_v, self.best_offset = (self.v if self.v is not None else -np.inf), self.offset
        self._go("ramp", t)

    # ---- effort 档位模式 ----
    def _unload_queue(self, skip_top=True):
        """卸载: 退回加载时各档停住的位置, 从高到低。刚在最高一档停过就不重复它。"""
        done = sorted(self.stops)
        self.queue = [("unloading", lv) for lv in reversed(done[:-1] if skip_top else done)]

    def _ramp_effort(self, t, up, top, fresh, dt):
        c = self.c
        if up:
            if self._trigger() >= self.level:             # 到档: 停住, 等 hold_s 秒, 这段时间里读秤
                self.stops[self.level] = self.offset
                self._mark("start")
                self._go("hold", t)
            elif top:                                     # 这一档到不了(到顶/行程/时限/总和): 不硬顶, 直接开始卸载
                self.log(f"[自动] 循环 {self.cycle + 1}: {self.level:g} A 档没到(指根 effort {self._trigger():.2f} A, "
                         f"读数 {self.v if self.v is not None else float('nan'):.0f}), 不再加力, 开始卸载")
                self._unload_queue(skip_top=False)
                self._next_level(t)
            elif fresh:
                self.offset = min(self.max_offset, self.offset + c["press_rate"] * dt)
        else:
            if self.offset <= self.stops[self.level] + 1e-9:
                if fresh and self.v < c["contact"]:       # 退到这里已经离开秤面, 更低的档也一样
                    self.log(f"[自动] 循环 {self.cycle + 1}: 卸载退到 {self.level:g} A 档的位置时读数已回零, 卸载结束")
                    self.queue = []
                    self._go("return", t)
                else:
                    self._mark("start")
                    self._go("hold", t)
            elif fresh:
                self.offset = max(self.stops[self.level], self.offset - c["press_rate"] * dt)

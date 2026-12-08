"""程序自动下压的离线测试(模拟手指+秤, 不需要硬件)。  python tests/test_autopress.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from autopress import AutoPress, config  # noqa: E402

LO, HI = np.full((5, 4), -0.2), np.full((5, 4), 1.6)


class Plant:
    """手指离秤面 gap rad; 压进去后力 = k × 压入量, effort 随力线性, 到 eff_lim 封顶。秤显示滞后 lag 秒。"""

    def __init__(self, gap=0.15, k=10000.0, eff_per_g=0.0005, eff_lim=1.0, lag=0.4, blank_every=3):
        self.gap, self.k, self.eff_per_g, self.eff_lim, self.lag = gap, k, eff_per_g, eff_lim, lag
        self.blank_every, self.start = blank_every, np.zeros((5, 4))
        self.target, self.hist, self.n, self.max_force = self.start.copy(), [], 0, 0.0

    def send(self, q):
        self.target = np.asarray(q).copy()

    def read(self, t):
        pen = self.target[1, 0] - self.gap
        force = min(max(0.0, pen) * self.k, self.eff_lim / self.eff_per_g)
        self.max_force = max(self.max_force, force)
        self.hist.append((t, force))
        shown = next((f for tt, f in reversed(self.hist) if tt <= t - self.lag), 0.0)
        self.n += 1
        eff = np.zeros((5, 4))
        eff[1, 0] = force * self.eff_per_g
        value = None if self.blank_every and self.n % self.blank_every == 0 else round(shown, 1)
        return value, (t, eff.reshape(-1).tolist(), self.target.reshape(-1).tolist())


def run(plant, cfg, eff_limit=1.0, seconds=900):
    marks = []
    auto = AutoPress(cfg, plant.start, LO, HI, np.full((5, 4), eff_limit), 0.0, plant.send, marks.append,
                     log=lambda s: None)
    t = 0.0
    while t < seconds:
        value, fb = plant.read(t)
        if auto.step(t, value, fb):
            break
        t += 1 / 15
    return auto, marks, t


def test_full_run_marks_every_level():
    plant = Plant()
    auto, marks, _ = run(plant, {"cycles": 2, "val_cycles": 1, "mode": "steps", "joints": [0]})
    assert auto.done and not auto.error, auto.error
    assert np.allclose(plant.target, plant.start)                     # 回到开始姿态
    assert [m["action"] for m in marks] == ["start", "end"] * (len(marks) // 2)
    starts = [m for m in marks if m["action"] == "start"]
    for cyc, split in (("1", "fit"), ("2", "fit"), ("3", "validation")):
        ph = [m["phase"] for m in starts if m["cycle"] == cyc]
        n_un = ph.count("unloading")              # 最高一级压过头一点时, 卸载会多出 1400 这一级
        assert n_un in (4, 5) and ph == ["baseline"] + ["loading"] * 5 + ["unloading"] * n_un, ph
        assert {m["split"] for m in starts if m["cycle"] == cyc} == {split}
    assert plant.max_force < 1600 * 1.1


def test_effort_saturation_stops_loading_early():
    plant = Plant(eff_per_g=0.001)                # 1000 g 时 effort 就到 1.0
    auto, marks, _ = run(plant, {"cycles": 1, "val_cycles": 0, "mode": "steps"})
    assert auto.done and not auto.error, auto.error
    ph = [m["phase"] for m in marks if m["action"] == "start"]
    assert ph.count("loading") == 4 and ph.count("unloading") == 3, ph    # 200/500/800 + 顶(1000)
    assert plant.target[1, 0] < 0.15 + 0.10 + 0.06   # 读数不再涨之后最多再走 plateau_rad 就停


def test_no_contact_aborts_and_returns():
    plant = Plant(gap=5.0)
    auto, marks, _ = run(plant, {"cycles": 2, "max_travel": 0.3})
    assert auto.done and "没碰到秤" in auto.error
    assert np.allclose(plant.target, plant.start)
    assert len(marks) == 2                         # 只有基线那一段


def test_scale_goes_dark_aborts():
    plant = Plant()
    marks = []
    auto = AutoPress({"cycles": 1}, plant.start, LO, HI, None, 0.0, plant.send, marks.append, log=lambda s: None)
    t = 0.0
    while t < 200 and not auto.done:
        value, fb = plant.read(t)
        auto.step(t, None if t > 12 else value, fb)
        t += 1 / 15
    assert auto.done and "读不到" in auto.error
    assert np.allclose(plant.target, plant.start)
    assert [m["action"] for m in marks].count("start") == [m["action"] for m in marks].count("end")


def test_nonzero_start_reading_refuses():
    plant = Plant(gap=-0.01)                       # 一开始就压着秤
    auto, marks, _ = run(plant, {"cycles": 1})
    assert auto.done and "悬空" in auto.error and not marks


def test_ramp_mode_one_continuous_ramp_per_cycle():
    """ramp 模式: 每个循环 = 基线 + 一次连续加力到最大一级(到顶标一段); 多个关节一起转。"""
    plant = Plant()
    auto, marks, _ = run(plant, {"cycles": 2, "val_cycles": 1})
    assert auto.done and not auto.error, auto.error
    starts = [m for m in marks if m["action"] == "start"]
    assert [m["phase"] for m in starts] == ["baseline"] * 3, starts      # 到顶立刻松开, 不在顶上停留标记
    assert [m["split"] for m in starts] == ["fit"] * 2 + ["validation"]
    assert len(auto.peaks) == 3
    assert 1350 < plant.max_force < 1600
    assert np.allclose(plant.target, plant.start)
    assert auto.row()[:2] == [3, "validation"]


def test_multi_joint_moves_together_and_respects_limits():
    plant = Plant(gap=5.0)
    sent = []
    hi = HI.copy()
    hi[1, 3] = 0.25                                # 指尖关节只剩 0.22 的余量
    auto = AutoPress({"cycles": 1}, plant.start, LO, hi, None, 0.0, sent.append, lambda m: None, log=lambda s: None)
    t = 0.0
    while t < 200 and not auto.step(t, 0.0, None):
        t += 1 / 15
    q = np.array(sent)
    assert abs(q[:, 1, [0, 2, 3]].max() - 0.22) < 1e-6 and np.allclose(q[:, 1, 0], q[:, 1, 3])
    assert np.all(q[:, 1, 1] == 0) and np.all(q[:, [0, 2, 3, 4]] == 0)     # 侧摆和其他手指不动
    assert "没碰到秤" in auto.error


def test_stops_only_when_all_driven_joints_saturate():
    """只有指根到顶不算到顶(人操作时整根手指都在发力); 三个出力关节都到顶才停。"""
    class P(Plant):
        def read(self, t):
            value, (tt, eff, pos) = super().read(t)
            e = np.array(eff).reshape(5, 4)
            f = e[1, 0] / self.eff_per_g
            e[1, 0], e[1, 2], e[1, 3] = min(1.0, f / 400), min(1.0, f / 900), min(1.0, f / 900)
            return value, (tt, e.reshape(-1).tolist(), pos)
    plant = P(eff_lim=10.0)
    auto, marks, _ = run(plant, {"cycles": 1, "val_cycles": 0, "sat_time_s": 5})
    assert auto.done and not auto.error, auto.error
    assert 850 < plant.max_force < 1050, plant.max_force      # 放宽停留时限时: 停在三个关节都到顶(900 附近)
    # 默认设置: 指根到顶后最多再顶 3 秒就松开, 不会一直顶着往上爬
    plant = P(eff_lim=10.0)
    auto, marks, t_end = run(plant, {"cycles": 1, "val_cycles": 0})
    assert auto.done and not auto.error
    assert 400 < plant.max_force < 750, plant.max_force
    hot = [t for t, f in plant.hist if f >= 400]
    assert hot[-1] - hot[0] < 8.0, hot[-1] - hot[0]            # 高出力总共只持续几秒(含秤显示滞后和松开)


def test_total_effort_limit_is_enforced():
    class P(Plant):
        def read(self, t):
            value, (tt, eff, pos) = super().read(t)
            e = np.array(eff).reshape(5, 4)
            e[2:] = e[1, 0]                        # 其余手指也跟着出力: 总和 = 13 × 指根
            return value, (tt, e.reshape(-1).tolist(), pos)
    plant = P()
    auto, marks, _ = run(plant, {"cycles": 1, "val_cycles": 0})
    assert auto.done and not auto.error
    assert plant.max_force * plant.eff_per_g * 13 <= 8.0, plant.max_force      # 总和没超过 8
    for bad in (8.5, 0):
        try:
            config({"max_effort_sum": bad})
        except ValueError:
            continue
        raise AssertionError(bad)


def test_temperature_gate_and_abort():
    def go(temps, cfg):
        plant, marks = Plant(), []
        auto = AutoPress(dict(cfg, cycles=1, val_cycles=0), plant.start, LO, HI, np.ones((5, 4)), 0.0,
                         plant.send, marks.append, log=lambda s: None)
        t = 0.0
        while t < 400 and not auto.done:
            value, fb = plant.read(t)
            auto.step(t, value, fb, temps(t))
            t += 1 / 15
        return auto, plant, t
    # 开始时太热: 一直等, 不下压; 等不到就中止
    auto, plant, _ = go(lambda t: 70.0, {"cool_timeout_s": 20, "start_temp": 60})
    assert "还没降到" in auto.error and plant.max_force == 0
    # 降温后才开始, 并能正常做完
    auto, plant, t_end = go(lambda t: 70.0 if t < 30 else 55.0, {"start_temp": 60})
    assert not auto.error and plant.max_force > 1000 and t_end > 30
    # 默认不等降温: 70 °C 也直接开始
    auto, plant, t_end = go(lambda t: 70.0, {})
    assert not auto.error and plant.max_force > 1000
    # 按压途中到 80: 不打断这次按压, 做完这个循环就结束(本来要做 3 个循环)
    def go3(temps):
        plant, marks = Plant(), []
        auto = AutoPress({"cycles": 3, "val_cycles": 0}, plant.start, LO, HI, np.ones((5, 4)), 0.0,
                         plant.send, marks.append, log=lambda s: None)
        t = 0.0
        while t < 600 and not auto.done:
            value, fb = plant.read(t)
            auto.step(t, value, fb, temps(t))
            t += 1 / 15
        return auto, plant
    auto, plant = go3(lambda t: 55.0 if t < 20 else 81.0)
    assert "已做完当时的循环并结束" in auto.error and len(auto.peaks) == 1 and plant.max_force > 1300
    assert np.allclose(plant.target, plant.start)
    # 按压途中 ≥83 持续 5 秒: 立刻松开(没压到顶), 不再做后面的循环
    auto, plant = go3(lambda t: 55.0 if t < 20 else 84.0)
    assert "立刻松开" in auto.error and len(auto.peaks) == 0 and plant.max_force < 1350, (auto.error, plant.max_force)
    assert np.allclose(plant.target, plant.start)
    # 83 只闪了 3 秒就回落: 不触发立刻松开
    auto, plant = go3(lambda t: 84.0 if 20 < t < 23 else 55.0)
    assert "立刻松开" not in auto.error and len(auto.peaks) == 1
    # 还没开始按压就已经 ≥80: 不开始
    auto, plant = go3(lambda t: 81.0)
    assert "不再开始新的按压" in auto.error and plant.max_force == 0


def test_config_validation():
    assert config({"levels": "500, 200，800"})["levels"] == [200, 500, 800]
    assert config({"finger": 0, "joints": "0,1,3", "effort_limit": "1"})["joints"] == [0, 1, 3]
    for bad in ({"levels": "5"}, {"joints": [1]}, {"effort_limit": 2.5}, {"finger": 2, "joints": [0, 1]}, {"mode": "x"}, {"max_temp": 90}, {"sat_time_s": 30}, {"levels": "200,5000"}, {"finger": 7}, {"press_rate": 1}, {"hold_s": 1}):
        try:
            config(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_effort_levels_load_and_unload():
    """档位模式: 指根 effort 到档就停住标一段, 加载完按原位置逐档卸载; 最高档不重复。"""
    plant = Plant(eff_lim=2.0)
    auto, marks, _ = run(plant, {"mode": "effort", "effort_levels": "0.2,0.4,0.6", "cycles": 2, "joints": [0]},
                         eff_limit=2.0)
    assert auto.done and not auto.error, auto.error
    assert auto.c["hold_s"] == 5.0 and auto.c["val_cycles"] == 0
    assert np.allclose(plant.target, plant.start)
    starts = [m for m in marks if m["action"] == "start"]
    for cyc in ("1", "2"):
        got = [(m["phase"], m["level"]) for m in starts if m["cycle"] == cyc]
        assert got == [("baseline", ""), ("loading", "0.2"), ("loading", "0.4"), ("loading", "0.6"),
                       ("unloading", "0.4"), ("unloading", "0.2")], got
    # 停住时的读数就是该档对应的力(模型里 0.0005 A/g), 加载档略过头不超过一两帧的行程
    load = {lv: v for cyc, ph, lv, v in auto.table if ph == "loading" and cyc == 1}
    for lv, v in load.items():
        assert lv / 0.0005 <= v <= lv / 0.0005 + 40, (lv, v)
    assert plant.max_force < 0.6 / 0.0005 + 40           # 没有压过最高档


def test_effort_level_out_of_reach_unloads_through_all_stops():
    plant = Plant(eff_lim=0.5)                    # effort 最多到 0.5, 0.6 A 档到不了
    auto, marks, _ = run(plant, {"mode": "effort", "effort_levels": [0.2, 0.4, 0.6], "cycles": 1, "joints": [0]},
                         eff_limit=2.0)
    assert auto.done and not auto.error, auto.error
    got = [(m["phase"], m["level"]) for m in marks if m["action"] == "start"]
    assert got == [("baseline", ""), ("loading", "0.2"), ("loading", "0.4"),
                   ("unloading", "0.4"), ("unloading", "0.2")], got


def test_effort_levels_must_stay_below_limit():
    for bad in ({"effort_levels": [0.5, 1.9]}, {"effort_levels": [0.5, 1.4], "effort_limit": 1.5},
                {"effort_levels": [0.1]}, {"effort_levels": []}):
        try:
            config(dict(bad, mode="effort"))
        except ValueError:
            continue
        raise AssertionError(bad)
    config({"mode": "effort", "effort_levels": [0.5, 1.8]})
    # 实际写进手里的上限比档位低: 开始前就中止, 不下压
    plant = Plant()
    auto, marks, _ = run(plant, {"mode": "effort", "effort_levels": [0.5, 1.6], "joints": [0]}, eff_limit=1.5)
    assert auto.done and "上限" in auto.error and plant.max_force == 0 and not marks


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} passed")

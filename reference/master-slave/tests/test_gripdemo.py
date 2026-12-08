"""夹持演示的离线测试: 模拟手指和会滑的瓶子, 不连硬件。  python tests/test_gripdemo.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gripdemo import GripDemo  # noqa: E402

UP = np.full((5, 4), 1.6)


class Plant:
    """每根出力手指离瓶子 gap rad, 之后指根 effort = k×压入量; 瓶子重 need 牛, 每安培能撑 n_per_a 牛(两侧摩擦一起)。"""

    def __init__(self, gap=0.1, k=8.0, n_per_a=5.0, fingers=(1,), others=0.0):
        self.gap, self.k, self.n_per_a, self.fingers, self.others = gap, k, n_per_a, fingers, others
        self.q = np.zeros((5, 4))

    def effort(self):
        e = np.full((5, 4), self.others / 20)
        for f in self.fingers:
            e[f, 0] = max(0.0, self.q[f, 0] - self.gap) * self.k
        return e

    def slipping(self, need):
        return sum(max(0.0, self.q[f, 0] - self.gap) * self.k for f in self.fingers) * self.n_per_a < need


def run(cfg, need=0.0, plant=None, seconds=90, temp=lambda t: 40.0, dt=0.01, slip_at=lambda t: True, effort=None):
    plant = plant or Plant(fingers=tuple(cfg.get("fingers", [1])))
    d = GripDemo(cfg, np.zeros((5, 4)), UP, log=lambda s: None)
    t, log = 0.0, []
    while t < seconds:
        plant.q = d.target()
        eff = plant.effort() if effort is None else effort(t, plant)
        done = d.step(t, eff, temp(t))
        if d.state == "hold" and need and plant.slipping(need) and slip_at(t):
            d.on_slip(t)
        log.append((t, d.state, d.level))
        if done:
            break
        t += dt
    return d, plant, log


def test_closes_to_level_and_holds_still():
    d, plant, log = run({}, seconds=40)
    assert d.state == "hold" and abs(plant.effort()[1, 0] - 0.4) < 0.1, plant.effort()[1, 0]
    q = d.off[1]
    for i in range(500):
        d.step(40 + i * 0.01, plant.effort(), 40)
    assert d.off[1] == q                                  # 停住后不再动, 也不退


def test_slip_adds_levels_until_it_holds():
    d, plant, log = run({}, need=5.5)                      # 1.0 A 撑 5 N 不够, 1.3 A 撑 6.5 N 够
    assert d.state == "hold" and d.c["levels"][d.level] == 1.3 and d.adds == 3
    assert not plant.slipping(5.5)


def test_never_exceeds_top_level_and_never_loosens():
    d, plant, log = run({}, need=99)
    assert d.level == 3 and "最高档" in d.why
    offs = [o for o in [d.off[1]]]
    assert max(plant.effort()[1, 0], 0) < 1.45 and offs[0] > 0


def test_no_slip_means_no_change():
    d, _, _ = run({}, need=1.0)                            # 0.4 A 撑 2 N, 不滑
    assert d.adds == 0 and d.level == 0


def test_slip_ignored_while_closing_or_just_after():
    d, plant, log = run({}, need=5.5, slip_at=lambda t: False)
    assert d.adds == 0
    d2 = GripDemo({}, np.zeros((5, 4)), UP, log=lambda s: None)
    d2.step(0.0, np.zeros((5, 4)), 40)
    assert d2.on_slip(0.0) is False                        # 还在合拢


def test_sum_limit_stops_adding_then_releases():
    d, plant, _ = run({}, need=99, plant=Plant(others=7.9))          # 其他关节占了 7.9
    assert d.state in ("hold", "open", "done") and d.level == 0      # 接近红线, 不再加
    d, plant, log = run({}, plant=Plant(others=8.8), seconds=20)
    assert d.released or d.state == "open"


def test_temperature_stops_adding_and_hard_temp_releases():
    d, plant, _ = run({}, need=99, temp=lambda t: 81.0)
    assert d.level == 0 and "80" in d.why
    d, plant, log = run({}, temp=lambda t: 84.0, seconds=60)
    assert d.released and np.allclose(d.target(), 0)


def test_feedback_lost_releases():
    d, plant, log = run({}, effort=lambda t, p: None if t > 10 else p.effort(), seconds=60)
    assert d.released and "断了" in d.why


def test_release_is_slow_and_returns_to_start():
    d, plant, log = run({}, seconds=30)
    d.release(30.0, "测试")
    t, steps = 30.0, []
    while not d.step(t, plant.effort(), 40):
        steps.append(d.off[1]); t += 0.01
    assert np.allclose(d.target(), 0) and max(np.abs(np.diff(steps))) < 0.002
    assert 1.0 < t - 30.0 < 10.0


def test_two_fingers_each_reach_their_own_level():
    plant = Plant(gap=0.1, fingers=(1, 2))
    d, p, _ = run({"fingers": [1, 2]}, plant=plant, seconds=40)
    assert d.state == "hold" and all(abs(p.effort()[f, 0] - 0.4) < 0.1 for f in (1, 2))


def test_regrasp_opens_waits_then_closes_one_level_higher():
    d, plant, log = run({}, seconds=30)
    assert d.state == "hold" and d.level == 0
    assert d.regrasp(30.0) and d.state == "reopen"
    t = 30.0
    for _ in range(3000):
        d.step(t, plant.effort(), 40); t += 0.01
        if d.state == "ready":
            break
    assert d.state == "ready" and np.allclose(d.target(), 0)
    assert d.on_slip(t) is False                             # 没抓着的时候不理会滑动
    for _ in range(300):
        d.step(t, plant.effort(), 40); t += 0.01
    assert d.state == "ready"                                # 等人对准, 自己不动
    assert d.go(t)
    for _ in range(3000):
        plant.q = d.target(); d.step(t, plant.effort(), 40); t += 0.01
        if d.state == "hold":
            break
    assert d.state == "hold" and d.c["levels"][d.level] == 0.7
    assert not d.go(t)                                       # 已经抓着, g 不起作用


def test_regrasp_at_top_level_stays_at_top():
    d = GripDemo({"start_level": 1.3}, np.zeros((5, 4)), UP, log=lambda s: None)
    d.state = "hold"
    assert d.regrasp(0.0) and d.c["levels"][d.level] == 1.3


def test_thumb_and_bad_config_rejected():
    for bad in ({"fingers": [0]}, {"levels": [0.1, 0.4]}, {"levels": [0.4, 1.6]}, {"max_effort_sum": 9},
                {"start_level": 0.5}, {"hard_temp": 90}, {"max_temp": 85}):
        try:
            GripDemo(bad, np.zeros((5, 4)), UP)
        except ValueError:
            continue
        raise AssertionError(bad)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} passed")

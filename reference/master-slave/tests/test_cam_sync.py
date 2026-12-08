"""相机同步算法的离线测试(合成数据, 不需要相机)。  python tests/test_cam_sync.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cameras import motion_lag, pair_offsets  # noqa: E402


def energy(t):
    """几段"动一下停一下"的运动量包络。"""
    e = np.zeros_like(t)
    for c, w in ((1.0, 0.25), (2.3, 0.4), (3.1, 0.15), (4.6, 0.3)):
        e += 4.0 * np.exp(-0.5 * ((t - c) / w) ** 2)
    return e


def make(now, lag, fps=30.0, phase=0.0, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(now - 7.5, now, 1.0 / fps) + phase
    return list(zip(t, energy(t - (now - 6.0) - lag) + rng.normal(0, noise, len(t))))


def test_lag_recovered():
    now = 100.0
    for true in (0.0, 0.05, -0.08, 0.15):
        lag, peak, why = motion_lag(make(now, true, phase=0.011, seed=1), make(now, 0.0, seed=2), now)
        assert lag is not None, why
        assert abs(lag - true) < 0.012, (true, lag)
        assert peak > 0.8


def test_no_motion_is_not_measured():
    now = 100.0
    t = np.arange(now - 7.5, now, 1 / 30)
    flat = list(zip(t, np.random.default_rng(0).normal(0.3, 0.03, len(t))))
    lag, _, why = motion_lag(flat, flat, now)
    assert lag is None and "运动" in why


def test_unrelated_motion_is_not_measured():
    now = 100.0
    a = make(now, 0.0, seed=1)
    t = np.array([x for x, _ in a])
    b = list(zip(t, 4.0 * np.exp(-0.5 * ((t - (now - 0.7)) / 0.2) ** 2)))
    lag, peak, _ = motion_lag(a, b, now)
    assert lag is None, (lag, peak)


def test_pair_offsets():
    b = np.arange(0, 3, 1 / 30)
    off = pair_offsets(b[5:60] + 0.010, b)
    assert np.allclose(off, 0.010)
    off = pair_offsets(b[5:60] + 0.020, b)        # 超过半周期就配到下一帧
    assert np.allclose(off, 0.020 - 1 / 30)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} passed")

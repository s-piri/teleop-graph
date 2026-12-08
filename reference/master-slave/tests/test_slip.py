"""滑动检测的离线测试: 用合成画面(有纹理的物体、静止的手、在动的背景)。  python tests/test_slip.py"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from slip import SlipDetector  # noqa: E402

rng = np.random.default_rng(0)
TEX = cv2.GaussianBlur(rng.integers(0, 255, (800, 800)).astype(np.uint8), (0, 0), 2)
BG = cv2.GaussianBlur(rng.integers(0, 255, (900, 900)).astype(np.uint8), (0, 0), 3)
ROI = (150, 200, 120, 160)


def frame(dy=0.0, bg=0.0, gain=1.0, noise=2.0, texture=True, obj_x=0.0):
    img = np.roll(BG, int(bg), axis=1)[:600, :480].copy()
    obj = TEX if texture else np.full_like(TEX, 120)
    M = np.float32([[1, 0, obj_x], [0, 1, dy]])
    patch = cv2.warpAffine(obj, M, (480, 600))
    img[180:420, 120:320] = patch[180:420, 120:320]
    img[300:420, 120:150] = 40                                # 手指(静止)
    return np.clip(img * gain + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)


def test_static_object_with_moving_background_is_not_slip():
    s = SlipDetector(ROI)
    assert s.arm(frame())
    assert all(s.update(frame(bg=i * 4)) == "ok" for i in range(40))
    assert s.mag < 1.0


def test_slow_slip_detected_before_4_px_travel():
    s = SlipDetector(ROI)
    s.arm(frame())
    when = next(i for i in range(60) if s.update(frame(dy=0.4 * i, bg=i * 3)) == "slip")
    assert 0.4 * when < 8.0, when
    assert s.d[1] > 0                                         # 往下(画面正 y)


def test_fast_slip_and_slip_the_other_way():
    s = SlipDetector(ROI)
    s.arm(frame())
    assert any(s.update(frame(dy=-2.0 * i)) == "slip" for i in range(1, 12))


def test_small_jitter_and_light_change_do_not_trigger():
    s = SlipDetector(ROI)
    s.arm(frame())
    for i in range(60):
        st = s.update(frame(dy=0.6 * np.sin(i), gain=1.0 + 0.15 * np.sin(i / 6), noise=4))
        assert st == "ok", (i, st, s.mag)


def test_plain_object_says_no_texture():
    s = SlipDetector((170, 210, 90, 120))
    assert not s.arm(frame(texture=False, noise=0.0)) and s.state == "no_texture"


def test_lost_tracking_is_not_silent():
    s = SlipDetector(ROI)
    s.arm(frame())
    s.update(frame(dy=0.0))
    assert s.update(np.full((600, 480), 128, np.uint8)) == "lost"


def test_rearm_clears_old_displacement():
    s = SlipDetector(ROI)
    s.arm(frame())
    for i in range(1, 15):
        s.update(frame(dy=1.0 * i))
    assert s.state == "slip"
    s.arm(frame(dy=14.0))
    assert s.mag == 0 and s.update(frame(dy=14.0)) == "ok"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} passed")

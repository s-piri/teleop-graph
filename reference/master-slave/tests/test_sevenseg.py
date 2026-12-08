"""七段数码识别的离线测试(合成图, 不需要相机)。  python tests/test_sevenseg.py"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sevenseg import decode  # noqa: E402

SEGS = {"0": "abcdef", "1": "bc", "2": "abdeg", "3": "abcdg", "4": "bcfg", "5": "acdfg",
        "6": "acdefg", "7": "abc", "8": "abcdefg", "9": "abcdfg", "-": "g"}


def render(text, lcd=False, h=60, slant=0.0, noise=6, blur=1, seed=0):
    """画一行七段数字。lcd=True: 暗字亮底; 否则红色亮字暗底。"""
    w, t, gap = int(h * 0.5), max(3, h // 9), int(h * 0.22)
    fg, bg = ((30, 40, 30), (150, 170, 150)) if lcd else ((40, 40, 255), (15, 10, 10))
    img = np.full((h + 24, 24 + len(text) * (w + gap), 3), bg, np.uint8)
    x = 12
    for ch in text:
        if ch == ".":
            cv2.rectangle(img, (x - gap + 3, 12 + h - t), (x - gap + 3 + t, 12 + h), fg, -1)
            x += t + 2
            continue
        y, m = 12, 12 + h // 2
        rect = {"a": (x + t, y, x + w - t, y + t), "d": (x + t, y + h - t, x + w - t, y + h),
                "g": (x + t, m - t // 2, x + w - t, m + t // 2),
                "f": (x, y + t, x + t, m - 2), "b": (x + w - t, y + t, x + w, m - 2),
                "e": (x, m + 2, x + t, y + h - t), "c": (x + w - t, m + 2, x + w, y + h - t)}
        for s in SEGS[ch]:
            x0, y0, x1, y1 = rect[s]
            cv2.rectangle(img, (x0, y0), (x1, y1), fg, -1)
        x += w + gap
    if slant:
        M = np.float32([[1, -slant, slant * img.shape[0] / 2], [0, 1, 0]])
        img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderValue=bg)
    if blur:
        img = cv2.GaussianBlur(img, (2 * blur + 1, 2 * blur + 1), 0)
    rng = np.random.default_rng(seed)
    return np.clip(img.astype(np.int16) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)


CASES = ["0", "8", "17", "123.4", "905.6", "0.0", "1234", "56.78", "-5.0", "11.1", "4096", "270.3"]


def test_led_and_lcd():
    for lcd in (False, True):
        for text in CASES:
            got, val = decode(render(text, lcd=lcd))
            assert got == text, (lcd, text, got)
            assert val == float(text)


def test_small_blurry_and_slanted():
    for text in CASES:
        got, _ = decode(render(text, h=32, blur=1, noise=8, seed=3))       # 数字只有 32px 高(支持的下限)
        assert got == text, ("small", text, got)
        got, _ = decode(render(text, slant=0.12, seed=4))                  # 斜体数字
        assert got == text, ("slant", text, got)


def test_fixed_slots():
    """已知位数/小数位: 小数点位置由参数给定; 框切到数字时判认不出。"""
    from sevenseg import decode_fixed
    h, w, gap = 60, 30, 13
    for lcd in (False, True):
        for text in ["0000", "1234", "5678", "9012", "0907", "4321", "1111", "8888", "7654", "0001"]:
            for blur in (1, 2, 3):
                im = render(text, lcd=lcd, blur=blur, h=h, seed=blur)
                got, val = decode_fixed(im, len(text), 1)
                assert val == int(text) / 10, (lcd, blur, text, got)
                # 框切到数字(上下贴边)时不给数值, 而不是给一个错的
                crop = im[14:10 + h, 12 - gap // 2:12 + len(text) * (w + gap) - gap // 2]
                assert decode_fixed(crop, len(text), 1)[1] is None, (lcd, blur, text)


def test_more_digits_than_expected_still_uses_decimals():
    """位数填少了(填 4, 实际亮了 5 位)也按"最后一位是小数"算, 不整个判掉。"""
    from sevenseg import decode_fixed
    got, val = decode_fixed(render("15095", lcd=True), 4, 1)
    assert (got, val) == ("1509.5", 1509.5), got


def test_layout_learned_from_frames():
    """版面模式: 从一批截图学出每位的位置, 之后逐帧读; 两个数叠在一起(换数瞬间)要判认不出。"""
    from sevenseg import decode_layout, learn_layout
    rng = np.random.default_rng(0)
    nums = [f"{int(v):04d}" for v in rng.integers(0, 10000, 80)]
    frames = [render(t, lcd=True, seed=i) for i, t in enumerate(nums)]
    layout = learn_layout(frames)
    assert layout is not None and len(layout["cells"]) == 4, layout
    for t, f in zip(nums, frames):
        got, val = decode_layout(f, layout, 1)
        assert val == int(t) / 10, (t, got)
    # 没参与训练的数也要读对(包括整屏都是 1、带 7 的)
    for t in ("1111", "7777", "1717", "0000", "8888"):
        assert decode_layout(render(t, lcd=True, seed=99), layout, 1)[1] == int(t) / 10, t
    # 叠影: 两帧各占一半亮度
    a, b = render("1234", lcd=True, noise=0), render("5678", lcd=True, noise=0)
    blend = ((a.astype(np.float32) + b.astype(np.float32)) / 2).astype(np.uint8)
    got, val = decode_layout(blend, layout, 1)
    assert val is None and "~" in got, got


def test_stable_mask():
    """同一读数连续 ≥3 帧才算稳定; 闪现一两帧的(换数瞬间的鬼影)和认不出的都不算。"""
    from sevenseg import stable_mask
    v = [1, 1, 1, None, 2, 2, 3, 3, 3, 3, 5, None, None, 7, 7, 7]
    assert stable_mask(v, 15).astype(int).tolist() == [1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1]
    assert stable_mask([4] * 8 + [5] * 12, 60).astype(int).tolist() == [0] * 8 + [1] * 12   # 60 帧时要 11 帧


def test_coarse_value_only_when_integer_part_is_clean():
    from sevenseg import coarse_value
    assert coarse_value("1237~", 1) == 1237.0
    assert coarse_value("_237?", 1) == 237.0
    for bad in ("125~~", "12~~~", "~2375", "1~37~", "", "~", "-12~"):
        assert coarse_value(bad, 1) is None, bad
    assert coarse_value("1237~", 0) is None          # 没有小数位时不能丢最后一位


def test_blank_screen_gives_none():
    blank = np.full((60, 200, 3), 20, np.uint8)
    assert decode(blank) == ("", None)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} passed")

"""七段数码管读数识别(电子秤显示屏)。纯 OpenCV/numpy, 单帧约 2-3ms。

输入: 透视拉正后的显示屏小图(BGR), 框住数字即可, 松一点、带进单位符号都行。
输出: (文本, 数值)。有认不出的位时文本里带 '?', 数值为 None。

流程:
  1. 背景相减得到"笔画强度图": 背光渐变、反光、边框都被减掉, 只剩细笔画。
     暗字亮底(LCD)和亮字暗底(LED)两种极性都算, 取提出来的线条更细的那种。
  2. 斜体校正 → 按笔画之间的空隙切开每一位 → 每位用自己的外接框。
  3. 每位量七个笔画位置的填充率, 和 0-9 的笔画模板逐个打分, 取最高分;
     最高分太低或和第二名太接近就记 '?', 不硬猜。

已知位数/小数位时用 decode_fixed: 小数点位置按参数算, 不靠识别(小数点太小, 常拍不出来)。
"""
from __future__ import annotations

import cv2
import numpy as np

H_NORM = 80          # 归一化高度(px)
_PAD = 13            # 形态学补边
_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))

#            a(上) b(右上) c(右下) d(下) e(左下) f(左上) g(中)
_PATTERNS = {
    "0": (1, 1, 1, 1, 1, 1, 0), "1": (0, 1, 1, 0, 0, 0, 0), "2": (1, 1, 0, 1, 1, 0, 1),
    "3": (1, 1, 1, 1, 0, 0, 1), "4": (0, 1, 1, 0, 0, 1, 1), "5": (1, 0, 1, 1, 0, 1, 1),
    "6": (1, 0, 1, 1, 1, 1, 1), "7": (1, 1, 1, 0, 0, 0, 0), "8": (1, 1, 1, 1, 1, 1, 1),
    "9": (1, 1, 1, 1, 0, 1, 1),
}
_VARIANTS = [("6", (0, 0, 1, 1, 1, 1, 1)), ("7", (1, 1, 1, 0, 0, 1, 0)), ("9", (1, 1, 1, 0, 0, 1, 1))]
_TEMPLATES = [(ch, np.asarray(p, np.float32)) for ch, p in list(_PATTERNS.items()) + _VARIANTS]
# 各段在一位数字外接框内的采样区 (x0, x1, y0, y1), 相对坐标; 只取笔画中段, 避开拐角
_SEG_BOX = [
    (0.28, 0.72, 0.00, 0.15),   # a
    (0.72, 1.00, 0.17, 0.42),   # b
    (0.72, 1.00, 0.58, 0.83),   # c
    (0.28, 0.72, 0.85, 1.00),   # d
    (0.00, 0.28, 0.58, 0.83),   # e
    (0.00, 0.28, 0.17, 0.42),   # f
    (0.28, 0.72, 0.43, 0.57),   # g
]
MIN_SCORE = 0.45     # 最高分低于此 → '?'
MIN_MARGIN = 0.10    # 和第二名差距小于此 → '?'


def stroke_maps(roi_bgr):
    """返回 (暗字强度图, 亮字强度图), float32, 高度归一化到 H_NORM; 图太小返回 None。"""
    h, w = roi_bgr.shape[:2]
    if h < 8 or w < 8:
        return None
    scale = H_NORM / h
    img = cv2.resize(roi_bgr, (max(8, int(round(w * scale))), H_NORM),
                     interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    if img.ndim == 3:        # 取对比度最大的通道(琥珀色背光屏的蓝通道几乎全黑)
        spread = [np.percentile(img[:, :, c], 98) - np.percentile(img[:, :, c], 2) for c in range(3)]
        g = img[:, :, int(np.argmax(spread))]
    else:
        g = img
    g = cv2.GaussianBlur(g, (3, 3), 0)
    # 镜像补边: 贴着 ROI 边缘的笔画补边后只是变粗一倍, 仍比结构元小, 不会被当成背景减掉
    g = cv2.copyMakeBorder(g, _PAD, _PAD, _PAD, _PAD, cv2.BORDER_REFLECT)
    dark = cv2.subtract(cv2.morphologyEx(g, cv2.MORPH_CLOSE, _KERNEL), g)[_PAD:-_PAD, _PAD:-_PAD]
    lite = cv2.subtract(g, cv2.morphologyEx(g, cv2.MORPH_OPEN, _KERNEL))[_PAD:-_PAD, _PAD:-_PAD]
    return dark.astype(np.float32), lite.astype(np.float32)


def _mask(d):
    peak = float(np.percentile(d, 99.5))
    if peak < 15:            # 没对比度: 屏幕灭了/全糊
        return None
    return d > 0.45 * peak


def _deskew(fg):
    """斜体数字校正: 试几个水平剪切量, 取列投影最"尖锐"(竖笔画最竖直)的那个。"""
    u8 = fg.astype(np.uint8)
    h, w = u8.shape
    best, best_score = u8, -1.0
    for sh in np.linspace(-0.3, 0.3, 13):
        if abs(sh) < 1e-6:
            cand = u8
        else:
            M = np.float32([[1, sh, -sh * h / 2], [0, 1, 0]])
            cand = cv2.warpAffine(u8, M, (w, h), flags=cv2.INTER_NEAREST)
        col = cand.sum(axis=0).astype(np.float64)
        score = float((col ** 2).sum())
        if score > best_score * 1.001:
            best, best_score = cand, score
    return best > 0


def _runs(mask_1d, min_len=1):
    idx = np.flatnonzero(mask_1d)
    if len(idx) == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[cuts + 1]]
    ends = np.r_[idx[cuts], idx[-1]] + 1
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s >= min_len]


def _classify(box):
    """一位数字的布尔图 → (字符, 把握)。"""
    bh, bw = box.shape
    fill = np.zeros(7, np.float32)
    for s, (sx0, sx1, sy0, sy1) in enumerate(_SEG_BOX):
        cell = box[int(sy0 * bh):max(int(sy1 * bh), int(sy0 * bh) + 1),
                   int(sx0 * bw):max(int(sx1 * bw), int(sx0 * bw) + 1)]
        fill[s] = min(1.0, float(cell.mean()) / 0.5)      # 采样区比笔画宽, 填满一半就算亮
    scores = {}
    for ch, p in _TEMPLATES:
        on = float(fill[p > 0].mean())
        off = float(fill[p == 0].mean()) if (p == 0).any() else 0.0
        scores[ch] = max(scores.get(ch, -9.0), on - off - (0.0 if (p == 0).any() else 0.2))
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    best_ch, best = ranked[0]
    margin = best - ranked[1][1]
    if best < MIN_SCORE or margin < MIN_MARGIN:
        return "?", 0.0
    return best_ch, margin


def _decode_mask(fg):
    """布尔笔画图 → (文本, 把握)。把握 = 各位里最没把握的那一位。"""
    fg = _deskew(fg)
    # 数字所在的行带: 由"高"的连通块(数字的竖笔画/整个数字)定出, 再向上下各放宽一点把
    # 横笔画收进来。带外的东西(屏幕边框的亮线、提示小字、噪点)一律不看 —— 否则一条贴边的
    # 边框线就会把行高撑大, 让所有数字都"不够高"而被丢掉。
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    if n <= 1:
        return "", 0.0
    tops, hs = stats[1:, cv2.CC_STAT_TOP], stats[1:, cv2.CC_STAT_HEIGHT]
    tall = (hs >= 0.5 * hs.max()) & (hs >= 0.2 * fg.shape[0])
    if not tall.any():
        return "", 0.0
    b0, b1 = int(tops[tall].min()), int((tops + hs)[tall].max())
    slack = 0.2 * (b1 - b0)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        cy = stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] / 2.0
        keep[i] = (b0 - slack <= cy <= b1 + slack) and stats[i, cv2.CC_STAT_AREA] >= 4   # 1-3px 的是噪点
    fg = keep[lab]
    rows = np.flatnonzero(fg.any(axis=1))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    H = y1 - y0
    if H < H_NORM * 0.2:
        return "", 0.0
    clipped = y0 == 0 or y1 == fg.shape[0]             # 数字顶到了框的上下边: 框切到数字了
    body = fg[y0:y1].copy()
    # 小数点按连通域先摘出来: 它常紧贴前一位数字, 按列分割会和数字粘在一起
    dots = []
    n, lab, stats, _ = cv2.connectedComponentsWithStats(body.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        cx, cy, cw, ch, area = stats[i]
        if ch < 0.3 * H and cw < 0.3 * H and cy > 0.7 * H and area >= 4:
            dots.append(cx + cw / 2.0)
            body[lab == i] = False

    items = []
    for x0, x1 in _runs(body.any(axis=0), min_len=2):
        r = np.flatnonzero(body[:, x0:x1].any(axis=1))
        ry0, ry1 = int(r[0]), int(r[-1]) + 1
        if ry1 - ry0 < 0.3 * H:
            if 0.3 * H < (ry0 + ry1) / 2 < 0.7 * H and x1 - x0 > 0.2 * H:
                items.append(("-", x0, x1, ry0, ry1))
            continue                                   # 其他矮碎块(单位符号、噪点)丢掉
        if ry1 - ry0 < 0.6 * H:
            continue                                   # 数字都占满整行高; 半高的是别的东西
        items.append(("d", x0, x1, ry0, ry1))          # 每位用自己的上下沿(透视下各位高低不一)
    widths = [it[2] - it[1] for it in items if it[0] == "d"]
    if not widths:
        return "", 0.0
    wide = max(max(widths), 0.35 * H)                  # 正常数字的宽度
    for dx in dots:
        items.append((".", dx, dx, 0, 0))
    items.sort(key=lambda it: (it[1] + it[2]) / 2.0)

    digit_x = [(it[1], it[2]) for it in items if it[0] == "d"]
    if digit_x[0][0] <= 0 or digit_x[-1][1] >= fg.shape[1]:
        clipped = True                                 # 左右边切到数字
    out, conf = [], 1.0
    for kind, x0, x1, dy0, dy1 in items:
        if kind != "d":
            out.append(kind)
            continue
        x0, x1 = int(x0), int(x1)
        if x1 - x0 < max(0.45 * wide, 0.3 * H):        # 只有右侧两竖: 1
            out.append("1")
            conf = min(conf, 0.5)
            continue
        ch, c = _classify(body[dy0:dy1, x0:x1])
        out.append(ch)
        conf = min(conf, c)
    text = "".join(out).strip(".")
    if clipped:      # 被框切掉一部分的数字会被读成别的数(5→1、8→6), 宁可判认不出
        return text + "?", 0.0
    return text, conf


def _to_value(text):
    if not text or "?" in text or not any(c.isdigit() for c in text):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def decode(roi_bgr):
    """通用识别(自动找位数和小数点)。返回 (文本, 数值)。"""
    text, _ = _decode_best(roi_bgr)
    return text, _to_value(text)


def _thickness(fg):
    """笔画图的平均线宽(px): 面积 ÷ 半周长。"""
    u8 = fg.astype(np.uint8)
    cs, _ = cv2.findContours(u8, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    per = sum(len(c) for c in cs)
    return float(u8.sum()) / max(per / 2.0, 1.0)


def _decode_best(roi_bgr):
    """定极性再识别。极性(暗字 or 亮字)取提出来的东西更"细"的那种: 笔画是细线, 而反极性
    提出来的是笔画围出的洞和反光, 是粗块。
    (不能靠"哪种极性识别得更有把握": 洞的形状也会被很有把握地读成 8 和 1。)"""
    maps = stroke_maps(roi_bgr)
    if maps is None:
        return "", 0.0
    cands = sorted((fg for fg in (_mask(d) for d in maps) if fg is not None), key=_thickness)
    if not cands:
        return "", 0.0
    first = _decode_mask(cands[0])
    if first[0] or len(cands) == 1:
        return first
    # 细的那种里根本没有像数字的东西(如整屏都是 1、笔画很粗的 LED): 才换另一种
    return _decode_mask(cands[1])


def decode_fixed(roi_bgr, digits: int, decimals: int = 0):
    """已知其中 decimals 位是小数。返回 (文本, 数值)。

    小数点位置按 decimals 算(忽略识别到的小数点): 最后 decimals 位是小数, 不管一共认出几位。
    digits 只是"通常几位"的提示, 不作上限 —— 秤过了 1000 克会多亮一位(实测 15095 = 1509.5),
    按 4 位卡死会把它整个判掉。有认不出的位时数值为 None, 宁可这一帧空着也不给错的数。
    """
    text, _ = _decode_best(roi_bgr)
    core = text.replace(".", "")
    body = core.lstrip("-")
    if not body.isdigit() or not (1 <= len(body) <= max(digits, 6)):
        return text, None
    val = int(body) / (10 ** decimals)
    if core.startswith("-"):
        val = -val
    return (f"{val:.{decimals}f}" if decimals else str(int(val))), val


# ---------------------------------------------------------------------------
# 版面模式("训练"出来的识别): 相机和秤固定时, 每一位数字在截图里的位置、倾斜都是固定的。
# 从一段录制里把这个版面学出来(learn_layout), 之后每帧直接在固定的七个笔画位置上量亮度:
#   亮度 ≥ on  → 这一笔亮;  ≤ off → 灭;  介于两者之间 → LCD 正在换数(新旧数字叠影), 这一帧不给数。
# 不做二值化、不切分数字, 所以不会把 7 的横笔画漏掉读成 1, 也能把换数瞬间的鬼影帧识别出来丢掉。
# 实测(2026-11-27, 619 帧): 笔画亮度呈清晰的双峰(灭 <0.1, 亮 >0.8), 中间是换数的过渡帧。
# ---------------------------------------------------------------------------
_HORIZ, _VERT = [0, 3, 6], [1, 2, 4, 5]
_EXACT = {tuple(p): ch for ch, p in _PATTERNS.items()}
_EXACT.update({p: ch for ch, p in _VARIANTS})
_EXACT[(0, 0, 0, 0, 0, 0, 1)] = "-"


def _shear(img, sh, interp=cv2.INTER_LINEAR):
    if abs(sh) < 1e-6:
        return img
    h, w = img.shape[:2]
    return cv2.warpAffine(img, np.float32([[1, sh, -sh * h / 2], [0, 1, 0]]), (w, h), flags=interp)


def _best_shear(fg):
    u8 = fg.astype(np.uint8)
    best, best_sh = -1.0, 0.0
    for sh in np.linspace(-0.3, 0.3, 13):
        col = _shear(u8, sh, cv2.INTER_NEAREST).sum(axis=0).astype(np.float64)
        score = float((col ** 2).sum())
        if score > best * 1.001:
            best, best_sh = score, float(sh)
    return best_sh


def _segment_levels(d, cells):
    """每一位、每一笔的原始亮度(未归一化)。取采样区里最亮的两行/两列的平均, 对笔画的小偏移不敏感。"""
    r = np.zeros((len(cells), 7), np.float32)
    H, W = d.shape
    for i, (x0, x1, y0, y1) in enumerate(cells):
        bw, bh = x1 - x0, y1 - y0
        for s, (sx0, sx1, sy0, sy1) in enumerate(_SEG_BOX):
            ya, yb = int(round(y0 + sy0 * bh)), int(round(y0 + sy1 * bh)) + 1
            xa, xb = int(round(x0 + sx0 * bw)), int(round(x0 + sx1 * bw)) + 1
            c = d[max(0, ya):min(H, yb), max(0, xa):min(W, xb)]
            if c.size == 0:
                continue
            prof = c.mean(axis=1) if s in _HORIZ else c.mean(axis=0)
            r[i, s] = float(np.sort(prof)[-2:].mean())
    return r


def learn_layout(rois):
    """从一段录制的显示屏截图(BGR 列表)学出版面。返回 dict, 学不出来返回 None。

    需要这段录制里每一位上都出现过"宽"的数字(除 1 以外的任何数字)足够多次; 没出现过的
    高位按位间距向左外推补上。
    """
    maps = [m for m in (stroke_maps(r) for r in rois) if m is not None]
    if len(maps) < 30:
        return None
    width = maps[0][0].shape[1]
    # 极性: 整段里线条更细的那种
    votes = 0
    for dark, lite in maps[::5]:
        fd, fl = _mask(dark), _mask(lite)
        if fd is not None and fl is not None:
            votes += 1 if _thickness(fd) <= _thickness(fl) else -1
    pol = 0 if votes >= 0 else 1
    ds = [m[pol] for m in maps]
    shears = [_best_shear(fg) for fg in (_mask(d) for d in ds[::3]) if fg is not None]
    if not shears:
        return None
    sh = float(np.median(shears))
    boxes = []
    for d in ds:
        d = _shear(d, sh)
        peak = float(np.percentile(d, 99.5))
        if peak < 15:
            continue
        n, _, st, _ = cv2.connectedComponentsWithStats((d > 0.4 * peak).astype(np.uint8), connectivity=8)
        for i in range(1, n):
            x, y, w, h, _a = st[i]
            if h >= 0.35 * H_NORM and 0.3 * h <= w <= 0.7 * h:      # 一个完整的宽数字
                boxes.append((x, x + w, y, y + h))
    if len(boxes) < 30:
        return None
    b = np.array(boxes, dtype=np.float32)
    cx = (b[:, 0] + b[:, 1]) / 2
    order = np.argsort(cx)
    gap = 0.4 * float(np.median(b[:, 1] - b[:, 0]))
    groups = [[order[0]]]
    for i in order[1:]:
        (groups[-1].append(i) if cx[i] - cx[groups[-1][-1]] <= gap else groups.append([i]))
    need = max(8, 0.02 * len(b))
    cells = [np.median(b[g], axis=0).tolist() for g in groups if len(g) >= need]
    if not cells:
        return None
    if len(cells) >= 2:                                   # 向左外推没学到的高位
        pitch = float(np.median(np.diff([c[0] for c in cells])))
        while cells[0][0] - pitch >= -1 and len(cells) < 8:
            c = cells[0]
            cells.insert(0, [c[0] - pitch, c[1] - pitch, c[2], c[3]])
    raw = np.array([_segment_levels(_shear(d, sh), cells) for d in ds])
    ref_h = float(np.median(np.sort(raw[:, :, _HORIZ].reshape(len(raw), -1), axis=1)[:, -2]))
    ref_v = float(np.median(np.sort(raw[:, :, _VERT].reshape(len(raw), -1), axis=1)[:, -2]))
    return {"width": int(width), "polarity": pol, "shear": sh,
            "cells": [[round(float(v), 1) for v in c] for c in cells],
            "ref_h": round(ref_h, 1), "ref_v": round(ref_v, 1), "on": 0.7, "off": 0.3}


def decode_layout(roi_bgr, layout, decimals: int = 0):
    """按学到的版面读数。返回 (文本, 数值)。文本里 '~' = 这一位正在换数(叠影), '?' = 笔画组合不是数字。"""
    maps = stroke_maps(roi_bgr)
    if maps is None:
        return "", None
    d = maps[layout["polarity"]]
    if d.shape[1] != layout["width"]:                     # 截图尺寸和训练时不一致(换了框)
        return "", None
    raw = _segment_levels(_shear(d, layout["shear"]), layout["cells"])
    rh = float(np.sort(raw[:, _HORIZ].reshape(-1))[-2])
    rv = float(np.sort(raw[:, _VERT].reshape(-1))[-2])
    if max(rh / layout["ref_h"], rv / layout["ref_v"]) < 0.5:
        return "", None                                   # 屏幕没亮/太暗
    lv = raw.copy()
    lv[:, _HORIZ] /= max(rh, 0.5 * layout["ref_h"])
    lv[:, _VERT] /= max(rv, 0.5 * layout["ref_v"])
    on, off = layout["on"], layout["off"]
    out = []
    for cell in lv:
        if (cell <= off).all():
            out.append(" ")
        elif ((cell > off) & (cell < on)).any():
            out.append("~")
        else:
            out.append(_EXACT.get(tuple(int(v) for v in (cell >= on)), "?"))
    text = "".join(out).lstrip(" ")
    body = text.lstrip("-")
    if not body.isdigit():
        return text.replace(" ", "_"), None
    val = int(body) / (10 ** decimals)
    if text.startswith("-"):
        val = -val
    return (f"{val:.{decimals}f}" if decimals else str(int(val))), val


def coarse_value(text, decimals: int):
    """版面模式认不全、但整数位每一位都清楚、只有小数位认不清时, 返回整数值; 否则 None。
    只给自动按压判断"秤还活着、大概多少"用(误差 < 1 个整数单位), 不写进 scale.csv, 不参与任何拟合。"""
    t = text.replace("_", " ").lstrip(" ")
    if decimals <= 0 or len(t) <= decimals or not all(c in "0123456789~?" for c in t[-decimals:]):
        return None
    body = t[:-decimals]
    return float(int(body)) if body.isdigit() else None


def stable_mask(values, fps: float, min_secs: float = 0.18):
    """哪些帧的读数是"稳定"的: 同一个读数连续出现至少 min_secs(且不少于 3 帧)。

    为什么需要: LCD 换数字时旧笔画不会立刻消失, 相机曝光又跨过换数的瞬间, 所以换数前后的
    1-2 帧拍到的是新旧数字叠在一起的"鬼影", 能被读成一个像模像样但不存在的数。真实读数
    会保持到秤下一次刷新(实测约 0.25-0.6 秒), 鬼影帧只出现一两帧 —— 按连续帧数就能分开。
    values: 每帧的数值, 认不出的用 None/NaN。返回 bool 数组。
    """
    vals = np.array([np.nan if v is None else v for v in values], dtype=float)
    n = len(vals)
    need = max(3, int(round(min_secs * fps)))
    out = np.zeros(n, bool)
    i = 0
    while i < n:
        j = i + 1
        if np.isfinite(vals[i]):
            while j < n and vals[j] == vals[i]:
                j += 1
            if j - i >= need:
                out[i:j] = True
        i = j
    return out


def order_corners(corners):
    """把任意顺序点的四个角排成 左上、右上、右下、左下(假设数字在画面里大致是正着的)。"""
    pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])     # 图像坐标 y 向下: 角度递增 = 顺时针
    pts = pts[np.argsort(ang)]
    start = int(np.argmin(pts.sum(axis=1)))                   # x+y 最小的是左上
    return np.roll(pts, -start, axis=0)


def warp(frame, corners, out_h=H_NORM):
    """按四个角点把显示屏拉正成小图。角点顺序随意, 内部会重排。"""
    pts = order_corners(corners)
    w_px = (np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[3])) / 2
    h_px = (np.linalg.norm(pts[3] - pts[0]) + np.linalg.norm(pts[2] - pts[1])) / 2
    out_w = max(16, int(round(out_h * w_px / max(h_px, 1.0))))
    dst = np.array([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], dtype=np.float32)
    return cv2.warpPerspective(frame, cv2.getPerspectiveTransform(pts, dst), (out_w, out_h))

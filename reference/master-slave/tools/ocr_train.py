"""用一段录制"训练"秤读数识别: 学出显示屏上每一位数字的固定位置(版面), 存进标定文件。

  python tools/ocr_train.py                      # 用最新的一段 runs/grip_*
  python tools/ocr_train.py runs/grip_2026..._   # 指定某一段

训练之后, 录制和网页上的识别都改用"版面模式"(见 sevenseg.decode_layout): 在固定的笔画位置上量亮度,
比通用识别准(不会把 7 读成 1), 还能认出并丢掉 LCD 换数瞬间新旧数字叠在一起的帧。

要求:
  * 这段录制用的标定框就是当前的标定框(重新点过四个角就要重新录一段再训练);
  * 录制时读数变化要多, 让每一位上都出现过 1 以外的数字。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sevenseg import decode_layout, learn_layout  # noqa: E402

ROI_FILE = ROOT / "grip_bench_roi.json"


def latest_run():
    runs = sorted((ROOT / "runs").glob("grip_*"))
    return runs[-1] if runs else None


def train(run: Path):
    """返回 (是否成功, 说明, 摘要 dict)。成功时把版面写进标定文件。"""
    if not ROI_FILE.exists():
        return False, "还没有标定文件", {}
    roi = json.loads(ROI_FILE.read_text())
    meta = json.loads((run / "meta.json").read_text())
    used = (meta.get("ocr") or {}).get("roi") or {}
    if not used.get("corners") or not np.allclose(used["corners"], roi["corners"], atol=0.01):
        return False, "这段录制用的标定框和当前的不一样(重新点过四个角?), 请用当前的框再录一段", {}
    files = sorted((run / "frames").glob("*.jpg"))
    rois = [cv2.imread(str(f)) for f in files]
    if rois and rois[0].shape[0] > 200:
        return False, "这段录制存的是整幅画面(--save full), 训练需要显示屏截图", {}
    layout = learn_layout(rois)
    if layout is None:
        return False, "学不出版面: 录制太短, 或画面里几乎没有清楚的数字", {}
    want = int(roi.get("digits") or 0)
    if want and len(layout["cells"]) < want:
        return False, (f"只学到 {len(layout['cells'])} 位, 但显示屏设的是 {want} 位, 没有保存: 左边那一位会被漏掉(1112.6 读成 112.6)。"
                       f"点四个角时左边给最高位留出空, 录 40 秒以上并多次按到 1000 g 以上、每处停几秒, 再训练"), {}
    dec = int(roi.get("decimals", 0))
    res = [decode_layout(r, layout, dec) for r in rois]
    n = len(res)
    ok = sum(v is not None for _, v in res)
    ghost = sum("~" in t for t, _ in res)
    if ok < 0.15 * n:
        return False, f"学到的版面只能读出 {ok}/{n} 帧, 不可用, 没有保存", {}
    roi["layout"] = layout
    roi["layout_from"] = run.name
    ROI_FILE.write_text(json.dumps(roi))
    summary = {"run": run.name, "frames": n, "cells": len(layout["cells"]), "valid": ok, "ghost": ghost,
               "other": n - ok - ghost}
    msg = (f"已训练: 学到 {len(layout['cells'])} 位数字的版面。这段 {n} 帧里读出 {ok} 帧 "
           f"({100 * ok / n:.0f}%), 换数叠影 {ghost} 帧, 其他认不出 {n - ok - ghost} 帧")
    return True, msg, summary


def main():
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_run()
    if run is None:
        sys.exit("runs/ 下还没有录制")
    ok, msg, _ = train(run)
    print(("✅ " if ok else "❌ ") + msg)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

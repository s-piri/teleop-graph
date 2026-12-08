"""复核一段握力台架录制里的秤读数识别。

  python tools/ocr_eval.py                      # 复核最新的一段 runs/grip_*
  python tools/ocr_eval.py runs/grip_2026..._   # 指定某一段

用当前的识别算法把 frames/ 里每帧的显示屏截图重新识别一遍(不需要相机), 输出:
  scale_redecoded.csv            每帧: 原读数、新读数、是否稳定(同一读数连续出现)
  ocr_review/distinct.jpg        每个稳定读数各一张样例截图(核对"读成这个数的图长什么样")
  ocr_review/failed.jpg          认不出的帧(抽样)
  ocr_review/suspect.jpg         可疑帧: 认出了但只闪现一两帧(多半是换数瞬间新旧数字叠在一起)
识别算法改动后重新跑这个脚本, 就能在同一批真实画面上比较前后效果。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sevenseg import decode, decode_fixed, decode_layout, stable_mask  # noqa: E402


def sheet(items, path: Path, cols=6, cell_h=90):
    """items: [(标题, 图)] → 拼成一张带标题的总览图。"""
    if not items:
        return
    cells = []
    for title, img in items:
        h, w = img.shape[:2]
        img = cv2.resize(img, (max(1, int(w * cell_h / h)), cell_h))
        cells.append((title, img))
    cw = max(c.shape[1] for _, c in cells) + 8
    rows = []
    for i in range(0, len(cells), cols):
        row = np.full((cell_h + 26, cw * cols, 3), 32, np.uint8)
        for j, (title, c) in enumerate(cells[i:i + cols]):
            row[26:26 + cell_h, j * cw + 4:j * cw + 4 + c.shape[1]] = c
            cv2.putText(row, title, (j * cw + 4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 255, 140), 1,
                        cv2.LINE_AA)
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows))


def main():
    if len(sys.argv) > 1:
        run = Path(sys.argv[1])
    else:
        runs = sorted((ROOT / "runs").glob("grip_*"))
        if not runs:
            sys.exit("runs/ 下还没有录制")
        run = runs[-1]
    meta = json.loads((run / "meta.json").read_text())
    roi = meta["ocr"].get("roi") or {}
    digits, decimals = int(roi.get("digits", 0)), int(roi.get("decimals", 0))
    # 当前标定文件里有训练好的版面、且框和这段录制一致 → 用版面模式复核
    layout = None
    cur_file = ROOT / "grip_bench_roi.json"
    if cur_file.exists():
        cur = json.loads(cur_file.read_text())
        if cur.get("layout") and roi.get("corners") and np.allclose(cur["corners"], roi["corners"], atol=0.01):
            layout = cur["layout"]
    old = {int(r["frame"]): r for r in csv.DictReader(open(run / "scale.csv"))}
    files = sorted((run / "frames").glob("*.jpg"))
    if not files:
        sys.exit(f"{run}/frames 里没有截图")

    idx, texts, vals, imgs = [], [], [], {}
    for f in files:
        img = cv2.imread(str(f))
        if layout is not None:
            text, val = decode_layout(img, layout, decimals)
        else:
            text, val = decode_fixed(img, digits, decimals) if digits > 0 else decode(img)
        i = int(f.stem)
        idx.append(i)
        texts.append(text)
        vals.append(np.nan if val is None else val)
        imgs[i] = f
    vals = np.array(vals)
    n = len(vals)
    ok = np.isfinite(vals)

    # 稳定 = 同一读数连续出现(见 sevenseg.stable_mask); 可疑 = 认出了但只闪现一两帧(多半是换数瞬间的鬼影)
    fps = float(meta["zed"].get("fps_actual") or meta["zed"]["fps_nominal"])
    stable = ok.copy() if layout is not None else stable_mask(vals, fps)
    suspect = ok & ~stable

    with open(run / "scale_redecoded.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t_mono", "old_text", "new_text", "new_value", "stable"])
        for k, i in enumerate(idx):
            o = old.get(i, {})
            w.writerow([i, o.get("t_mono", ""), o.get("text", ""), texts[k],
                        "" if not ok[k] else vals[k], int(stable[k])])

    load = lambda i: cv2.imread(str(imgs[i]))
    seen, distinct = set(), []
    for k, i in enumerate(idx):
        if stable[k] and texts[k] not in seen:
            seen.add(texts[k])
            distinct.append((vals[k], texts[k], i))
    distinct.sort()
    step = max(1, len(distinct) // 90)
    sheet([(f"{t}  #{i}", load(i)) for _, t, i in distinct[::step]], run / "ocr_review" / "distinct.jpg")
    bad = [k for k in range(n) if not ok[k]]
    step = max(1, len(bad) // 60)
    sheet([(f"{texts[k] or '(none)'}  #{idx[k]}", load(idx[k])) for k in bad[::step]],
          run / "ocr_review" / "failed.jpg")
    sus = np.flatnonzero(suspect)
    step = max(1, len(sus) // 60)
    sheet([(f"{texts[k]}  #{idx[k]}", load(idx[k])) for k in sus[::step]], run / "ocr_review" / "suspect.jpg")

    old_ok = sum(1 for i in idx if old.get(i, {}).get("value", "") != "")
    print(f"{run.name}: {n} 帧, 小数位 {decimals}, 识别方式: "
          + ("版面模式(已训练)" if layout is not None else "通用(未训练)"))
    print(f"  认出: 录制时 {old_ok} 帧 ({100 * old_ok / n:.1f}%) → 现在 {int(ok.sum())} 帧 ({100 * ok.mean():.1f}%)")
    print(f"  可信 {int(stable.sum())} 帧 ({100 * stable.mean():.1f}%), "
          f"只闪现一两帧的可疑读数 {int(suspect.sum())} 帧, 认不出(含换数叠影) {n - int(ok.sum())} 帧")
    print(f"  稳定读数共 {len(seen)} 个不同的值")
    if ok.any():
        print(f"  读数范围 {np.nanmin(vals):g} ~ {np.nanmax(vals):g}")
    print(f"  总览图: {run / 'ocr_review'}")


if __name__ == "__main__":
    main()

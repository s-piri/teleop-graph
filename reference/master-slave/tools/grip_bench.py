"""握力台架: 同步记录 Wuji 手指 effort 和 ZED 拍到的电子秤读数。

  手指 effort(20 个关节) ── 200Hz 轮询 ──┐
                                          ├─ 同一个时钟(CLOCK_MONOTONIC)打时间戳 → CSV
  ZED 左眼逐帧 → 截显示屏 → 七段数码识别 ────┘
  (ZED 三档: 2k15 = 单眼 2208x1242 @15, 最清晰;  1080p30 = 单眼 1920x1080 @30;  720p60 = 单眼 1280x720 @60)

用法(conda activate wuji; 先在网页面板里【关闭摄像头】并停掉 teleop, ZED 和手同一时间只能被一个程序占用):
  python tools/grip_bench.py --calibrate          # 第一次: 在画面里点显示屏数字区域的四个角
  python tools/grip_bench.py                      # 录制, 手由手套带动, Ctrl-C 结束
  python tools/grip_bench.py --drive hold         # 录制, 手保持当前姿态(人手去掰/压)
  python tools/grip_bench.py --no-hand            # 只录秤读数(调相机/验证识别用)

每次录制写到 runs/grip_<时间>/ :
  effort.csv   每行一次 effort 采样: t_mono, t_unix, effort×20, position×20
  scale.csv    每行一帧: frame, t_mono, t_unix, text(识别出的字符), value(数值, 认不出为空)
  merged.csv   每帧一行: 帧时间 + 读数 + 插值到该帧时刻的 effort(分析直接用这个)。
               scale = 逐帧原始读数; scale_stable = 只保留连续出现的读数(换数瞬间的鬼影帧留空), 分析用这一列
  frames/      每帧的显示屏截图(识别错了可以事后人工核对/重新识别)
  meta.json    参数、电流上限、丢帧统计

时间戳: 帧用 V4L2 驱动给的采集时刻, effort 用读取时刻, 两者都是本机单调钟;
t_unix = t_mono + 启动时测的固定偏移, 方便和别的日志对。
effort 单位为 A，但它是滤波后的电流空间驱动量，不是实测电流。
"""
from __future__ import annotations

import argparse
import csv
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from sevenseg import coarse_value, decode, decode_fixed, decode_layout, order_corners, stable_mask, warp  # noqa: E402
from calibration import FACTORS, Segments, settings, force_n  # noqa: E402
from autopress import AutoPress, config as auto_config  # noqa: E402

ROI_FILE = ROOT / "grip_bench_roi.json"
JOINTS = [f"f{f}j{j}" for f in range(5) for j in range(4)]
# ZED 可选档位(双眼并排宽, 高, 帧率)。两档视野不同, 标定和录制必须用同一档。
MODES = {"2k15": (4416, 1242, 15), "1080p30": (3840, 1080, 30), "720p60": (2560, 720, 60)}
MIN_ROI_PX = 36        # 标定框在画面里的最小高度(px)
ZED_SHARPNESS = 8      # ZED 出厂锐度是 0(最软); 8 时笔画边缘清楚得多


def load_roi():
    """读标定文件; 没有返回 None。digits=0 表示用通用识别(自动找位数和小数点)。"""
    if not ROI_FILE.exists():
        return None
    roi = json.loads(ROI_FILE.read_text())
    roi.setdefault("mode", "720p60")
    roi.setdefault("digits", 0)
    roi.setdefault("decimals", 0)
    return roi


def read_scale(img, roi, out_h=120):
    """返回 (显示屏截图, 文本, 数值)。"""
    if roi.get("layout"):
        out_h = 120                      # 版面是在 120px 高的截图上学的, 尺寸必须一致
    crop = warp(img, roi["corners"], out_h=out_h)
    pts = order_corners(roi["corners"])
    if min(np.linalg.norm(pts[3] - pts[0]), np.linalg.norm(pts[2] - pts[1])) < MIN_ROI_PX:
        return crop, "", None            # 框太矮: 数字不到 ~30px 高时识别不可靠, 干脆不给数
    if roi.get("layout"):                # 训练过(tools/ocr_train.py): 按学到的版面读, 最准
        text, val = decode_layout(crop, roi["layout"], roi["decimals"])
    elif roi["digits"] > 0:
        text, val = decode_fixed(crop, roi["digits"], roi["decimals"])
    else:
        text, val = decode(crop)
    return crop, text, val


# ------------------------------- ZED -------------------------------------
def open_zed(device, width, height, fps):
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"打不开 ZED({device}): 没接上, 或被别的程序占用(先在网页面板里关闭摄像头)")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    cap.set(cv2.CAP_PROP_SHARPNESS, ZED_SHARPNESS)
    got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
           cap.get(cv2.CAP_PROP_FPS))
    if got[0] != width or got[1] != height or abs(got[2] - fps) > 1:
        raise RuntimeError(f"ZED 不支持 {width}x{height}@{fps}, 实际给的是 {got}")
    return cap


def read_frame(cap):
    """返回 (采集时刻 t_mono, 左眼 BGR) 或 None。"""
    if not cap.grab():
        return None
    ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    now = time.monotonic()
    if not (now - 1.0 < ts <= now + 0.05):     # 驱动时间戳不可信就退回到达时刻
        ts = now
    ok, img = cap.retrieve()
    if not ok or img is None:
        return None
    return ts, img[:, : img.shape[1] // 2]


# ------------------------------ 标定 --------------------------------------
def calibrate(cap, mode, digits, decimals):
    """点四个角 → 实时看拉正后的小图和识别结果 → s 保存。"""
    pts = []
    win = "ZED: click 4 corners of the digits (TL, TR, BR, BL) | r=redo  s=save  q=quit"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    print("在画面里依次点【数字区域】的 左上、右上、右下、左下 四个角(只框数字, 不要框进单位和边框)。\n"
          "r=重点  s=保存  q=不保存退出", flush=True)
    while True:
        got = read_frame(cap)
        if got is None:
            continue
        _, img = got
        view = img.copy()
        for i, p in enumerate(pts):
            cv2.circle(view, p, 4, (0, 255, 0), -1)
            cv2.line(view, p, pts[(i + 1) % len(pts)], (0, 255, 0), 1)
        if len(pts) == 4:
            roi, text, val = read_scale(img, {"corners": pts, "digits": digits, "decimals": decimals},
                                        out_h=160)
            cv2.putText(view, f"read: {text or '(none)'}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (0, 255, 0) if val is not None else (0, 0, 255), 2)
            cv2.imshow("display (rectified)", roi)
        cv2.imshow(win, view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("r"):
            pts.clear()
        elif key == ord("q"):
            print("未保存。")
            return
        elif key == ord("s") and len(pts) == 4:
            ROI_FILE.write_text(json.dumps({"corners": pts, "mode": mode,
                                            "digits": digits, "decimals": decimals}))
            print(f"已保存: {ROI_FILE}")
            return


# ------------------------------ 手 ---------------------------------------
class EffortLogger(threading.Thread):
    def __init__(self, controller, path: Path, hz: float, t_off: float):
        super().__init__(name="effort", daemon=True)
        self.controller, self.period, self.t_off = controller, 1.0 / hz, t_off
        self.file = open(path, "w", newline="")
        self.w = csv.writer(self.file)
        self.w.writerow(["t_mono", "t_unix"] + [f"eff_{j}" for j in JOINTS] + [f"pos_{j}" for j in JOINTS])
        self.rows = []                    # (t, effort[20]) 留在内存里给 merged.csv 插值
        self.last = None
        self.snapshot = None
        self.errors = 0
        self._stop_evt = threading.Event()

    def run(self):
        nxt = time.monotonic()
        while not self._stop_evt.is_set():
            try:
                t = time.monotonic()
                eff = np.asarray(self.controller.get_joint_actual_effort(), dtype=float).reshape(-1)
                pos = np.asarray(self.controller.get_joint_actual_position(), dtype=float).reshape(-1)
                self.w.writerow([f"{t:.6f}", f"{t + self.t_off:.6f}"]
                                + [f"{v:.5f}" for v in eff] + [f"{v:.5f}" for v in pos])
                self.rows.append((t, eff))
                self.last = eff
                self.snapshot = (t, eff.tolist(), pos.tolist())
            except Exception as e:
                self.errors += 1
                if self.errors in (1, 100):
                    print(f"[effort] 读取失败: {type(e).__name__}: {e}", flush=True)
            nxt += self.period
            dt = nxt - time.monotonic()
            if dt > 0:
                time.sleep(dt)
            else:
                nxt = time.monotonic()

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=1.0)
        self.file.close()


TEMPS = None                          # 录制时的温度读取线程(hand.TempReader)


def start_hand(hcfg, drive, temp_csv=None, t_off=0.0, auto_limit=0.0):
    """连手(开 effort 上行)。drive='glove': 手套带动; 'hold': 保持当前姿态。"""
    from hand import (DEFAULT_WUJI_ROOT, HandLoop, TempReader, make_glove, make_retargeter,
                      parse_disabled_joints, setup_hand)
    global TEMPS
    side = hcfg.get("side", "right")
    cap = hcfg.get("effort_limit_auto") or hcfg.get("effort_limit")     # 自动录制的上限; 页面上只能往下调
    try:
        hand, controller = setup_hand(side, hcfg.get("hand_sn", ""), hcfg.get("lowpass_hz", 5.0),
                                      parse_disabled_joints(hcfg.get("disable_joints", "")),
                                      enable_upstream=True,
                                      effort_limit=(min(auto_limit, cap) if auto_limit else cap)
                                      if drive == "auto" else hcfg.get("effort_limit"))
    except ConnectionError as e:
        raise RuntimeError("连不上 Wuji 灵巧手: USB 没插好/没上电, 或正被别的程序(teleop)占用") from e
    limits = {}
    for name in ("read_joint_current_limit", "read_joint_effort_limit",
                 "read_joint_lower_limit", "read_joint_upper_limit"):
        try:
            limits[name[5:]] = np.asarray(getattr(hand, name)()).round(4).tolist()
        except Exception:
            pass
    TEMPS = TempReader(hand, 1.0, temp_csv, t_off)
    TEMPS.start()
    time.sleep(0.3)                       # 等上行数据到
    cleanup = lambda: None
    if drive in ("hold", "auto"):
        controller.set_joint_target_position(np.asarray(controller.get_joint_actual_position()))
        print(f"[hand-{side}] " + ("保持当前姿态" if drive == "hold" else "程序自动下压(其余关节保持当前姿态)"), flush=True)
    else:
        wuji_root = Path(hcfg.get("wuji_root") or DEFAULT_WUJI_ROOT).resolve()
        retargeter = make_retargeter(wuji_root, side, hcfg.get("retarget_config", ""))
        glove = make_glove(wuji_root, side, hcfg.get("glove_sn", ""))
        key = f"{side}_fingers"
        loop = HandLoop(side, lambda: glove.get_fingers_data().get(key), retargeter, controller,
                        hcfg.get("hz", 60.0))
        loop.start()
        print(f"[hand-{side}] 由手套带动", flush=True)

        def cleanup():
            loop.stop()
            loop.join(timeout=1.0)
            glove.cleanup()
    if drive == "auto" and hcfg.get("effort_limit_auto") and hcfg.get("effort_limit"):
        from hand import apply_effort_limit
        inner = cleanup

        def cleanup():                    # 自动录制用的是更高的上限: 结束时改回平时的值
            inner()
            try:
                apply_effort_limit(hand, side, hcfg["effort_limit"])
            except Exception as e:
                print(f"[hand-{side}] ⚠ 上限没能改回 {hcfg['effort_limit']} A: {type(e).__name__}: {e}", flush=True)
    return controller, limits, cleanup


# ------------------------------ 录制 --------------------------------------
def frame_writer(q: queue.Queue, out_dir: Path):
    while True:
        item = q.get()
        if item is None:
            return
        idx, img = item
        cv2.imwrite(str(out_dir / f"{idx:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def record(args, cfg):
    roi_cfg = load_roi()
    if roi_cfg is None:
        raise RuntimeError("还没标定秤的显示屏位置: 先在网页上标定, 或运行 python tools/grip_bench.py --calibrate")
    if roi_cfg["mode"] not in MODES:
        raise RuntimeError(f"标定文件里的档位 {roi_cfg['mode']} 不认识, 请重新标定")
    args.width, args.height, args.fps = MODES[roi_cfg["mode"]]     # 录制必须和标定同一档(视野不同)
    corners = roi_cfg["corners"]
    cells, want = len((roi_cfg.get("layout") or {}).get("cells", [])), int(roi_cfg.get("digits") or 0)
    if getattr(args, "drive", None) == "auto" and not args.no_hand and cells and cells < want:
        raise RuntimeError(f"识别只学到 {cells} 位, 显示屏设的是 {want} 位: 1000 g 以上会读错(1112.6 读成 112.6)。"
                           f"重新点四个角(左边给最高位留出空)、重新录一段按到 1000 g 以上的, 再训练")
    out = Path(args.out) if args.out else ROOT / "runs" / time.strftime("grip_%Y%m%d_%H%M%S")
    (out / "frames").mkdir(parents=True, exist_ok=True)
    t_off = time.time() - time.monotonic()
    segments = Segments(out, json.loads(args.calibration_json), t_off)
    marker_queue = queue.Queue()
    auto, auto_cfg, start_pos = None, None, None
    if args.drive == "auto" and not args.no_hand:
        auto_cfg = auto_config(json.loads(args.auto_json))
        if segments.config["unit"] not in FACTORS:
            raise RuntimeError("程序自动录制要先选仪表单位")
        if not roi_cfg.get("layout"):
            raise RuntimeError("程序自动录制要先训练识别(B 区), 否则读数可能读错, 不能用来控制下压")

    cap = open_zed(cfg["cameras"]["global"]["device"], args.width, args.height, args.fps)
    effort, limits, hand_cleanup = None, {}, (lambda: None)
    if not args.no_hand:
        controller, limits, hand_cleanup = start_hand(cfg["hand"], args.drive, out / "temps.csv", t_off,
                                                      auto_cfg["effort_limit"] if auto_cfg else 0.0)
        effort = EffortLogger(controller, out / "effort.csv", args.effort_hz, t_off)
        effort.start()
        if auto_cfg is not None:
            if "joint_lower_limit" not in limits or "joint_upper_limit" not in limits:
                hand_cleanup()
                raise RuntimeError("读不到关节限位, 不做自动下压")
            start_pos = np.asarray(controller.get_joint_actual_position(), dtype=float).reshape(5, 4)
            auto = AutoPress(auto_cfg, start_pos, limits["joint_lower_limit"], limits["joint_upper_limit"],
                             limits.get("joint_effort_limit"), segments.config["zero"],
                             controller.set_joint_target_position,
                             lambda m: marker_queue.put((time.monotonic(), m)),
                             log=lambda s: print(s, flush=True))
            auto_file = open(out / "auto.csv", "w", newline="")
            auto_w = csv.writer(auto_file)
            auto_w.writerow(["frame", "t_mono", "cycle", "split", "state", "phase", "offset", "level"])
            print(f"[自动] 手指 {auto_cfg['finger']} 关节 {auto_cfg['joints']}, "
                  + {"ramp": "连续加力到 " + str(auto_cfg['levels'][-1]),
                     "effort": f"effort 档位 {auto_cfg['effort_levels']} A, 每档停 {auto_cfg['hold_s']:g} 秒, 加载后逐档卸载"}
                  .get(auto_cfg['mode'], f"分级 {auto_cfg['levels']}") + ", "
                  f"{auto_cfg['cycles']} + 验证 {auto_cfg['val_cycles']} 个循环, "
                  f"最大行程 {auto.max_offset:.2f} rad", flush=True)

    wq = queue.Queue(maxsize=600)
    wt = threading.Thread(target=frame_writer, args=(wq, out / "frames"), daemon=True)
    wt.start()
    sf = open(out / "scale.csv", "w", newline="")
    sw = csv.writer(sf)
    sw.writerow(["frame", "t_mono", "t_unix", "text", "value"])

    frames = []                          # (t, value|nan)
    period = 1.0 / args.fps
    dropped = unsaved = bad = 0
    print(f"录制中 → {out}\nCtrl-C 结束。", flush=True)
    t_start = t_print = t_status = time.monotonic()
    last_ts = None
    stop_evt = threading.Event()
    if args.stdin_control:               # 网页面板经管道发 q 来结束(这样才会走到写 merged.csv)
        def _stdin():
            for line in sys.stdin:
                if line.strip().lower() in ("q", "quit", "exit"):
                    stop_evt.set()
                    return
                try:
                    marker = json.loads(line)
                    if isinstance(marker, dict) and marker.get("type") == "segment":
                        marker_queue.put((time.monotonic(), marker))
                except ValueError:
                    pass
        threading.Thread(target=_stdin, daemon=True).start()
    try:
        while True:
            got = read_frame(cap)
            if got is None:
                bad += 1
                if bad > 100:
                    raise RuntimeError("ZED 连续读帧失败(线松了?)")
                continue
            bad = 0
            ts, img = got
            while not marker_queue.empty():
                marker_t, marker = marker_queue.get_nowait()
                try:
                    segments.event(marker, marker_t)
                except ValueError as exc:
                    print(f"[标定] {exc}", flush=True)
            if last_ts is not None:
                dropped += max(0, int(round((ts - last_ts) / period)) - 1)
            last_ts = ts
            roi, text, val = read_scale(img, roi_cfg, out_h=args.roi_height)
            idx = len(frames)
            frames.append((ts, np.nan if val is None else val))
            sw.writerow([idx, f"{ts:.6f}", f"{ts + t_off:.6f}", text, "" if val is None else val])
            segments.sample(ts, val, effort.snapshot if effort is not None else None)
            try:
                wq.put_nowait((idx, img if args.save == "full" else roi))
            except queue.Full:
                unsaved += 1
            now = time.monotonic()
            if stop_evt.is_set():
                break
            if auto is not None:
                auto_w.writerow([idx, f"{ts:.6f}"] + auto.row())
            tsnap = TEMPS.snapshot() if TEMPS is not None else None
            tmax = None if not tsnap or tsnap["age"] > 15 else float(np.max(tsnap["temps"]))
            ctrl = val                                   # 给自动按压用: 只差小数位认不清时用整数值, 免得误判成熄屏
            if ctrl is None and roi_cfg.get("layout"):
                ctrl = coarse_value(text, roi_cfg.get("decimals", 0))
            if auto is not None and auto.step(now, ctrl, effort.snapshot, tmax):
                while not marker_queue.empty():          # 收尾的标记别丢
                    marker_t, marker = marker_queue.get_nowait()
                    try:
                        segments.event(marker, marker_t)
                    except ValueError as exc:
                        print(f"[标定] {exc}", flush=True)
                break
            if args.status_json and now - t_status >= 0.25:
                t_status = now
                el = None if effort is None or effort.last is None else np.abs(effort.last)
                print("@@STATUS " + json.dumps({
                    "elapsed": round(now - t_start, 1), "frames": idx + 1, "dropped": dropped,
                    "text": text, "value": val,
                    "force_n": force_n(val, segments.config), "scale_unit": segments.config["unit"],
                    "calibration": segments.state(),
                    "auto": None if auto is None else auto.status(),
                    "auto_en": None if auto is None else auto.status_en(),
                    "hand_temp": None if TEMPS is None else TEMPS.snapshot(),
                    "effort_limit": (limits.get("joint_effort_limit") or [[None]])[0][0],
                    "effort_sum": None if el is None else round(float(el.sum()), 3),
                    "effort_max": None if el is None else round(float(el.max()), 3),
                    "effort": None if el is None else [round(float(v), 3) for v in effort.last],
                    "duration": args.duration or None}), flush=True)
            elif not args.status_json and now - t_print >= 1.0:
                t_print = now
                e = "" if effort is None or effort.last is None else \
                    f" | effort 和 {np.abs(effort.last).sum():6.3f} 最大 {np.abs(effort.last).max():.3f}"
                print(f"  {now - t_start:6.1f}s  帧 {idx + 1}  丢 {dropped}  "
                      f"秤 {text or '(认不出)':>8}{e}", flush=True)
            if args.duration and now - t_start >= args.duration:
                break
    except KeyboardInterrupt:
        print("\n结束录制, 写文件…", flush=True)
    finally:
        segments.finish(time.monotonic(), incomplete=True)
        if start_pos is not None:                 # 不管怎么结束的, 手指都回到开始姿态
            try:
                controller.set_joint_target_position(start_pos)
                time.sleep(1.5)
            except Exception as e:
                print(f"[自动] 回开始姿态失败: {type(e).__name__}: {e}", flush=True)
        cap.release()
        sf.close()
        if auto is not None:
            auto_file.close()
        if effort is not None:
            effort.stop()
        if TEMPS is not None:
            TEMPS.stop()
        hand_cleanup()
        wq.put(None)
        wt.join(timeout=30.0)

    # ---- 合并: 每帧一行, effort 插值到帧时刻 ----
    n = len(frames)
    ft = np.array([t for t, _ in frames])
    fv = np.array([v for _, v in frames])
    ok = int(np.isfinite(fv).sum())
    if roi_cfg.get("layout"):                   # 版面模式自己就会把换数的叠影帧判掉, 读出来的都可信
        stable = np.isfinite(fv)
    else:                                       # 通用识别会把叠影帧读成不存在的数, 只信连续出现的读数
        stable = stable_mask(fv, args.fps)
    n_stable = int(stable.sum())
    with open(out / "merged.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t_mono", "t_unix", "scale", "scale_stable", "effort_abs_sum"]
                   + [f"eff_{j}" for j in JOINTS])
        if effort is not None and len(effort.rows) >= 2:
            et = np.array([t for t, _ in effort.rows])
            ee = np.stack([e for _, e in effort.rows])
            interp = np.stack([np.interp(ft, et, ee[:, k]) for k in range(ee.shape[1])], axis=1)
            interp[(ft < et[0]) | (ft > et[-1])] = np.nan      # 不外推
        else:
            interp = np.full((n, len(JOINTS)), np.nan)
        for i in range(n):
            w.writerow([i, f"{ft[i]:.6f}", f"{ft[i] + t_off:.6f}",
                        "" if np.isnan(fv[i]) else fv[i],
                        fv[i] if stable[i] else "",
                        "" if np.isnan(interp[i]).any() else f"{np.abs(interp[i]).sum():.5f}"]
                       + ["" if np.isnan(v) else f"{v:.5f}" for v in interp[i]])

    dur = (ft[-1] - ft[0]) if n > 1 else 0.0
    meta = {
        "started_unix": t_start + t_off, "duration_s": round(dur, 3),
        "zed": {"width": args.width, "height": args.height, "fps_nominal": args.fps,
                "frames": n, "fps_actual": round((n - 1) / dur, 2) if dur else None,
                "dropped_frames": dropped, "frames_not_saved": unsaved},
        "ocr": {"read_ok": ok, "read_failed": n - ok, "read_stable": n_stable, "roi": roi_cfg},
        "effort": None if effort is None else {
            "samples": len(effort.rows), "hz_nominal": args.effort_hz,
            "hz_actual": round((len(effort.rows) - 1) / (effort.rows[-1][0] - effort.rows[0][0]), 1)
            if len(effort.rows) > 1 else None,
            "read_errors": effort.errors, "drive": args.drive, "limits": limits,
            "auto": None if auto is None else dict(auto_cfg, error=auto.error, finished=auto.done)},
        "clock": "t_mono = CLOCK_MONOTONIC(帧: V4L2 采集时刻; effort: 读取时刻); t_unix = t_mono + offset",
        "t_unix_minus_t_mono": t_off,
        "calibration": segments.config,
        "segments": segments.state(),
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{n} 帧, 实际 {meta['zed']['fps_actual']} 帧/秒, 丢帧 {dropped}, 未存图 {unsaved}")
    print(f"秤读数: 认出 {ok} 帧, 其中可信 {n_stable} 帧; 认不出 {n - ok} 帧"
          + ("" if roi_cfg.get("layout") else "  (还没训练识别: 录完后可运行 tools/ocr_train.py)"))
    if effort is not None:
        print(f"effort: {len(effort.rows)} 次采样, 实际 {meta['effort']['hz_actual']} Hz, 读取失败 {effort.errors}")
    print(f"输出: {out}")
    if args.status_json:
        print("@@DONE " + json.dumps({"out": str(out), "frames": n, "fps": meta["zed"]["fps_actual"],
                                      "dropped": dropped, "read_ok": ok, "read_stable": n_stable,
                                      "effort_hz": None if effort is None else meta["effort"]["hz_actual"],
                                      "duration": round(dur, 1), "calibration": segments.state()}), flush=True)


def main():
    ap = argparse.ArgumentParser(description="握力台架: 同步记录手指 effort 和电子秤读数")
    ap.add_argument("--calibrate", action="store_true", help="标定显示屏位置(点四个角)")
    ap.add_argument("--drive", choices=["glove", "hold", "auto"], default="glove",
                    help="手怎么动: glove=手套带动(默认)  hold=保持当前姿态  auto=程序自动逐级下压并标记")
    ap.add_argument("--auto-json", default="{}", help="auto 模式的参数(见 autopress.DEFAULTS)")
    ap.add_argument("--no-hand", action="store_true", help="不连手, 只录秤读数")
    ap.add_argument("--duration", type=float, default=0.0, help="录 N 秒后自动结束(默认一直录到 Ctrl-C)")
    ap.add_argument("--mode", choices=list(MODES), default="1080p30",
                    help="标定用的 ZED 档位: 2k15=单眼 2208x1242@15(最清晰)  1080p30=单眼 1920x1080@30  "
                         "720p60=单眼 1280x720@60(快)。"
                         "录制自动沿用标定时的档位")
    ap.add_argument("--digits", type=int, default=0,
                    help="标定: 显示屏数字的位数(含高位空位); 0=自动找位数(只适合很清晰的屏)")
    ap.add_argument("--decimals", type=int, default=0, help="标定: 小数位数(配合 --digits)")
    ap.add_argument("--effort-hz", type=float, default=200.0)
    ap.add_argument("--save", choices=["roi", "full"], default="roi",
                    help="每帧存什么图: roi=只存显示屏截图(默认)  full=存整幅左眼画面")
    ap.add_argument("--roi-height", type=int, default=120, help="显示屏截图拉正后的高度(px)")
    ap.add_argument("--out", default="", help="输出目录(默认 runs/grip_<时间>)")
    ap.add_argument("--stdin-control", action="store_true", help="从 stdin 读 q 结束(网页面板用)")
    ap.add_argument("--status-json", action="store_true", help="向 stdout 打 '@@STATUS {json}'(网页面板用)")
    ap.add_argument("--calibration-json", default="{}", help="力单位、零点、姿态和稳定段质量阈值")
    args = ap.parse_args()
    try:
        settings(json.loads(args.calibration_json))
        auto_config(json.loads(args.auto_json))
    except (ValueError, TypeError) as exc:
        ap.error(str(exc))
    cv2.setNumThreads(1)
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    if args.calibrate:
        cap = open_zed(cfg["cameras"]["global"]["device"], *MODES[args.mode])
        try:
            calibrate(cap, args.mode, args.digits, args.decimals)
        finally:
            cap.release()
            cv2.destroyAllWindows()
    else:
        try:
            record(args, cfg)
        except RuntimeError as e:
            print(f"❌ {e}", flush=True)
            sys.exit(1)


if __name__ == "__main__":
    main()

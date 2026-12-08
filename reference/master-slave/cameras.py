"""腕部 + 全局(可以多路)摄像头采集与【同步检测】(OpenCV / V4L2, 供网页面板用)。

两台相机(D405 腕部、ZED 全局)各自自由运行, 没有硬件同步线, 所以"同步"在这里指:
  1. 两路都按标称帧率稳定出帧(无掉帧/卡顿);
  2. 时间戳配对偏差: 每帧腕部画面配最近的全局画面, 采集时间戳之差。两台 30fps 自由运行
     相机的理论下限是 0~半个帧周期(≈17ms)内随机, 所以判据是不超过一个帧周期;
  3. 画面内容延迟: 时间戳是内核收帧时刻, 不含相机内部曝光/处理延迟。用两路的
     "运动量"(相邻帧差)时间序列做互相关, 估计真实画面内容谁比谁晚多少 ms。
     只有两个画面里同时有运动(例如动一下从臂)时才测得出。

时间戳用 V4L2 驱动给每帧打的单调钟时间(CAP_PROP_POS_MSEC), 不是 Python 收到帧的时刻。
"""
from __future__ import annotations

import collections
import queue
import threading
import time

import numpy as np

from i18n import Msg, en

HISTORY_S = 8.0          # 保留多长的时间戳/运动量历史
LAG_WINDOW_S = 6.0       # 互相关用的窗口
LAG_MAX_S = 0.4          # 搜索的最大延迟
LAG_GRID_S = 0.005       # 重采样栅格
LAG_MIN_CORR = 0.6       # 互相关峰值低于此视为"测不出"


class Camera(threading.Thread):
    _ROT = {90: "ROTATE_90_CLOCKWISE", 180: "ROTATE_180", 270: "ROTATE_90_COUNTERCLOCKWISE"}

    def __init__(self, name: str, cfg: dict):
        super().__init__(name=f"cam-{name}", daemon=True)
        self.cam_name, self.cfg = name, cfg
        self.fps_nominal = float(cfg.get("fps", 30))
        self.lock = threading.Lock()
        self.frame = None            # 最新一帧 BGR(已裁剪)
        self.frame_seq = 0
        self.hist = collections.deque()   # (ts, motion_energy)
        self.error = None
        self.shape = None
        self._prev_small = None
        self.rec = None              # 正在录像时是一个 CamRecorder
        self._undist = None          # (画幅, map1, map2): 畸变校正用的查找表, 第一帧时算好
        self._stop_evt = threading.Event()
        self._cond = threading.Condition(self.lock)

    def stop(self):
        self._stop_evt.set()

    def _open(self, cv2):
        c = self.cfg
        cap = cv2.VideoCapture(c["device"], cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(Msg(f"打不开 {c['device']}(没接上, 或被别的程序占用)",
                                       f"Can't open {c['device']} (not connected, or in use by another program)"))
        if c.get("fourcc"):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*c["fourcc"]))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, c["width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c["height"])
        cap.set(cv2.CAP_PROP_FPS, self.fps_nominal)
        if "sharpness" in c:               # ZED 出厂锐度是 0(最软), 调到 8 边缘清楚得多
            cap.set(cv2.CAP_PROP_SHARPNESS, c["sharpness"])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)   # 1 个缓冲在大画幅下会隔帧丢(实测 30→15 帧)
        return cap

    def _undistort(self, cv2, img):
        """镜头畸变校正(广角镜头把直线拍弯): 配置里有 undistort = {f, k1, k2?, cx?, cy?} 才做。
        f 是焦距(像素), cx/cy 是光心(默认画面正中), k1/k2 是径向畸变系数。校正后只保留有效区域并放大回原画幅。"""
        u = self.cfg.get("undistort")
        if not u:
            return img
        h, w = img.shape[:2]
        if self._undist is None or self._undist[0] != (w, h):
            K = np.array([[u["f"], 0, u.get("cx", w / 2)], [0, u["f"], u.get("cy", h / 2)], [0, 0, 1.0]])
            D = np.array([u.get("k1", 0.0), u.get("k2", 0.0), 0, 0, 0.0])
            newK, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 0)
            m1, m2 = cv2.initUndistortRectifyMap(K, D, None, newK, (w, h), cv2.CV_16SC2)
            self._undist = ((w, h), m1, m2)
        return cv2.remap(img, self._undist[1], self._undist[2], cv2.INTER_LINEAR)

    def run(self):
        import cv2
        cv2.setNumThreads(1)     # OpenCV 线程池空转很吃 CPU(实测 180% → 25%), 这点活单线程足够
        cap = None
        while not self._stop_evt.is_set():
            try:
                if cap is None:
                    cap = self._open(cv2)
                if not cap.grab():
                    raise RuntimeError(Msg("读帧失败(线松了/被拔掉?)", "Failed to read a frame (cable loose or unplugged?)"))
                ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                now = time.monotonic()
                if not (now - 1.0 < ts <= now + 0.05):    # 驱动时间戳不可信就退回到达时刻
                    ts = now
                ok, img = cap.retrieve()
                if not ok or img is None:
                    raise RuntimeError(Msg("解码帧失败", "Failed to decode a frame"))
                crop = self.cfg.get("crop", "none")
                if crop == "left":                         # ZED 是左右眼并排, 只取左眼
                    img = img[:, : img.shape[1] // 2]
                elif crop == "right":
                    img = img[:, img.shape[1] // 2:]
                img = self._undistort(cv2, img)
                rot = int(self.cfg.get("rotate", 0)) % 360     # 顺时针旋转角度: 0/90/180/270
                if rot in self._ROT:
                    img = cv2.rotate(img, getattr(cv2, self._ROT[rot]))
                trim = self.cfg.get("trim")                    # 裁边: [左, 上, 右, 下] 各切掉画面的几分之几
                if trim and any(trim):
                    h, w = img.shape[:2]
                    x0, y0 = int(trim[0] * w), int(trim[1] * h)
                    x1, y1 = w - int(trim[2] * w), h - int(trim[3] * h)
                    x1, y1 = x1 - (x1 - x0) % 2, y1 - (y1 - y0) % 2      # 宽高取偶数(视频编码要求)
                    img = np.ascontiguousarray(img[y0:y1, x0:x1])
                zoom = float(self.cfg.get("zoom", 1) or 1)     # 拉近: 只保留画面的 1/zoom, 中心在 zoom_center(0–1)
                if zoom > 1.001:
                    h, w = img.shape[:2]
                    cw, ch = int(w / zoom) // 2 * 2, int(h / zoom) // 2 * 2
                    cx, cy = self.cfg.get("zoom_center") or (0.5, 0.5)
                    x0 = int(np.clip(float(cx) * w - cw / 2, 0, w - cw))
                    y0 = int(np.clip(float(cy) * h - ch / 2, 0, h - ch))
                    img = np.ascontiguousarray(img[y0:y0 + ch, x0:x0 + cw])
                rec = self.rec
                if rec is not None:
                    rec.put(ts, img)
                # 运动量只需要一张很小的灰度图: 先按步长抽点再缩, 高分辨率下比直接 INTER_AREA 快一个量级
                step = max(1, min(img.shape[0] // 72, img.shape[1] // 96))
                small = cv2.cvtColor(cv2.resize(img[::step, ::step], (96, 72),
                                                interpolation=cv2.INTER_LINEAR),
                                     cv2.COLOR_BGR2GRAY).astype(np.int16)
                energy = 0.0 if self._prev_small is None else float(
                    np.abs(small - self._prev_small).mean())
                self._prev_small = small
                with self._cond:
                    self.frame, self.shape, self.error = img, img.shape, None
                    self.frame_seq += 1
                    self.hist.append((ts, energy))
                    while self.hist and ts - self.hist[0][0] > HISTORY_S:
                        self.hist.popleft()
                    self._cond.notify_all()
            except Exception as e:
                with self.lock:
                    self.error = e.args[0] if e.args and isinstance(e.args[0], Msg) else str(e)   # 保留英文版
                    self.frame = None
                if cap is not None:
                    cap.release()
                    cap = None
                self._prev_small = None
                self._stop_evt.wait(1.0)                   # 1s 后重连
        if cap is not None:
            cap.release()

    def jpeg(self, last_seq: int, timeout: float = 1.0):
        """等一帧比 last_seq 新的画面, 返回 (seq, jpeg bytes) 或 None。"""
        import cv2
        with self._cond:
            if self.frame_seq == last_seq:
                self._cond.wait(timeout)
            if self.frame is None or self.frame_seq == last_seq:
                return None
            img, seq = self.frame, self.frame_seq
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])   # 预览给全分辨率
        return (seq, buf.tobytes()) if ok else None

    def series(self):
        with self.lock:
            return list(self.hist), self.error, self.shape

    def stats(self, now: float):
        hist, error, shape = self.series()
        out = {"name": self.cam_name, "label": self.cfg.get("label", self.cam_name),
               "label_en": self.cfg.get("label_en") or self.cfg.get("label", self.cam_name),
               "fps_nominal": self.fps_nominal, "error": error, "ok": False,
               "zoom": float(self.cfg.get("zoom", 1) or 1),
               "zoom_center": list(self.cfg.get("zoom_center") or (0.5, 0.5)),
               "trim": list(self.cfg.get("trim") or (0, 0, 0, 0))}
        ts = [t for t, _ in hist if now - t <= 3.0]
        if len(ts) < 3:
            out["error"] = error or Msg("没有画面", "no image")
            return out
        d = np.diff(ts)
        period = 1.0 / self.fps_nominal
        out.update({
            "ok": True,
            "width": int(shape[1]), "height": int(shape[0]),
            "fps": round((len(ts) - 1) / (ts[-1] - ts[0]), 1),
            "age_ms": round((now - ts[-1]) * 1000, 0),
            "jitter_ms": round(float(d.std()) * 1000, 1),
            "drops": int(np.sum(np.round(d / period) - 1).clip(min=0)),   # 3s 内丢的帧数
        })
        return out


class CamRecorder(threading.Thread):
    """把一路相机的每一帧写进 <名字>.mp4, 并在 <名字>_frames.csv 记下每帧的采集时刻。
    编码在自己的线程里做, 不拖慢采集; 来不及写时丢帧并计数(csv 里只有真正写进视频的帧)。"""

    def __init__(self, name: str, out_dir, fps: float, t_off: float):
        super().__init__(name=f"rec-{name}", daemon=True)
        self.cam_name, self.dir, self.fps, self.t_off = name, out_dir, fps, t_off
        self.q = queue.Queue(maxsize=90)
        self.frames = self.dropped = 0
        self.size, self.t_first, self.t_last, self.error = None, None, None, None

    def put(self, ts, img):
        try:
            self.q.put_nowait((ts, img))
        except queue.Full:
            self.dropped += 1

    def run(self):
        import cv2
        writer, csv_file = None, open(self.dir / f"{self.cam_name}_frames.csv", "w", encoding="utf-8")
        csv_file.write("frame,t_mono,t_unix\n")
        try:
            while True:
                item = self.q.get()
                if item is None:
                    break
                ts, img = item
                if writer is None:
                    self.size = (img.shape[1], img.shape[0])
                    writer = cv2.VideoWriter(str(self.dir / f"{self.cam_name}.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size)
                    if not writer.isOpened():
                        raise RuntimeError("打不开视频编码器(mp4v)")
                if (img.shape[1], img.shape[0]) != self.size:
                    self.dropped += 1                      # 中途画幅变了(重连后?): 这帧不要
                    continue
                writer.write(img)
                csv_file.write(f"{self.frames},{ts:.6f},{ts + self.t_off:.6f}\n")
                self.frames += 1
                self.t_first = ts if self.t_first is None else self.t_first
                self.t_last = ts
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
        finally:
            if writer is not None:
                writer.release()
            csv_file.close()

    def finish(self):
        self.q.put(None)
        self.join(timeout=20.0)
        span = (self.t_last - self.t_first) if self.frames > 1 else 0.0
        return {"name": self.cam_name, "frames": self.frames, "dropped": self.dropped, "error": self.error,
                "width": self.size and self.size[0], "height": self.size and self.size[1],
                "fps_nominal": self.fps, "fps_actual": round((self.frames - 1) / span, 2) if span > 0 else None,
                "t_first": self.t_first, "t_last": self.t_last}


def pair_offsets(ts_a, ts_b):
    """a 的每一帧配 b 里最近的一帧, 返回带符号偏差数组(a - b, 秒)。"""
    a, b = np.asarray(ts_a), np.asarray(ts_b)
    if len(a) == 0 or len(b) < 2:
        return np.array([])
    idx = np.clip(np.searchsorted(b, a), 1, len(b) - 1)
    left, right = b[idx - 1], b[idx]
    nearest = np.where(np.abs(a - left) <= np.abs(right - a), left, right)
    return a - nearest


def motion_lag(hist_a, hist_b, now):
    """互相关估计 a 的画面内容比 b 晚多少秒(正 = a 晚)。
    返回 (lag_s | None, 峰值相关系数, 原因)。"""
    t0, t1 = now - LAG_WINDOW_S, now - 0.1
    grid = np.arange(t0, t1, LAG_GRID_S)
    sig = []
    for hist in (hist_a, hist_b):
        h = [(t, e) for t, e in hist if t >= t0 - 0.5]
        if len(h) < 30 or h[0][0] > t0 + 1.0:
            return None, 0.0, Msg("数据还不够(开启后等几秒)", "not enough data yet (wait a few seconds after turning on)")
        t, e = np.array(h).T
        s = np.interp(grid, t, e)
        s = s - np.median(s)
        if s.std() < 0.15 or (s > 3 * 0.15).mean() < 0.02:
            return None, 0.0, Msg("画面里没有足够的运动", "not enough motion in view")
        sig.append((s - s.mean()) / s.std())
    a, b = sig
    max_k = int(LAG_MAX_S / LAG_GRID_S)
    n = len(grid)
    lags = np.arange(-max_k, max_k + 1)
    corr = np.empty(len(lags))
    for i, k in enumerate(lags):         # corr[k] = mean(a[t+k] * b[t])
        if k >= 0:
            corr[i] = float(np.mean(a[k:] * b[: n - k]))
        else:
            corr[i] = float(np.mean(a[: n + k] * b[-k:]))
    i = int(np.argmax(corr))
    peak = float(corr[i])
    if peak < LAG_MIN_CORR:
        return None, peak, Msg("两个画面的运动对不上(需要两边同时看得到的运动)", "the motion in the two views doesn't match (needs motion both cameras can see)")
    frac = 0.0
    if 0 < i < len(lags) - 1:            # 抛物线插值求亚栅格峰位
        y0, y1, y2 = corr[i - 1], corr[i], corr[i + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            frac = 0.5 * (y0 - y2) / den
    return float((lags[i] + frac) * LAG_GRID_S), peak, ""


class CameraHub:
    """管理配置里的所有相机(腕部 + 若干全局)。start/stop 由面板按钮触发; 不开时不占用设备。"""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        # 容差不小于一个帧周期(自由运行的相机, 配对偏差本来就在半个周期内随机)
        # 相机 = 配置里所有带 device 的条目; 腕部排第一(其余每一路都和它比), 然后按配置里的顺序
        self.names = sorted((n for n, v in cfg.items() if isinstance(v, dict) and v.get("device")),
                            key=lambda n: n != "wrist")
        slow = min(float(cfg[n].get("fps", 30)) for n in self.names)
        self.tol_ms = max(float(cfg.get("sync_tol_ms", 33)), 1000.0 / slow)
        self.cams = {}
        self.started = 0.0
        self.lock = threading.Lock()

    def running(self):
        return bool(self.cams)

    def start(self):
        with self.lock:
            if self.cams:
                return True, Msg("已开启", "On")
            try:
                import cv2  # noqa: F401
            except ImportError:
                return False, Msg("当前 Python 环境没有 OpenCV(pip install opencv-python)", "OpenCV isn't available in this Python environment (pip install opencv-python)")
            for name in self.names:
                cam = Camera(name, self.cfg[name])
                cam.start()
                self.cams[name] = cam
            self.started = time.monotonic()
        return True, Msg("已开启", "On")

    def stop(self):
        if any(c.rec is not None for c in self.cams.values()):
            return False, Msg("正在录示教, 先停止录制", "A demo is recording — stop the recording first")
        with self.lock:
            cams, self.cams = self.cams, {}
        for c in cams.values():
            c.stop()
        for c in cams.values():
            c.join(timeout=2.0)
        return True, Msg("已关闭", "Off")

    def get(self, name):
        return self.cams.get(name)

    def set_view(self, name, zoom, cx, cy, trim=None):
        """改一路相机的裁边、拉近倍数和中心(立刻生效)。返回 (ok, msg)。"""
        if name not in self.names:
            return False, Msg("没有这路相机", "No such camera")
        if any(c.rec is not None for c in self.cams.values()):
            return False, Msg("正在录示教, 录完再调(中途改画幅会让视频出错)", "A demo is recording — adjust after it finishes (changing the framing mid-recording corrupts the video)")
        try:
            zoom, cx, cy = float(zoom), float(cx), float(cy)
        except (TypeError, ValueError):
            return False, Msg("参数不是数字", "Parameters must be numbers")
        if not (1.0 <= zoom <= 4.0 and 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
            return False, Msg("倍数要在 1–4, 中心要在 0–1", "Zoom must be 1–4 and the center 0–1")
        if trim is not None:
            try:
                trim = [round(float(v), 4) for v in trim]
            except (TypeError, ValueError):
                return False, Msg("裁边不是数字", "Trim values must be numbers")
            if len(trim) != 4 or min(trim) < 0 or trim[0] + trim[2] > 0.8 or trim[1] + trim[3] > 0.8:
                return False, Msg("裁边: 左右合计、上下合计都不能超过 80%", "Trim: left + right and top + bottom must each be at most 80%")
            self.cfg[name]["trim"] = trim
        self.cfg[name]["zoom"], self.cfg[name]["zoom_center"] = round(zoom, 2), [round(cx, 3), round(cy, 3)]
        return True, Msg("已应用", "Applied")

    def record_start(self, out_dir):
        """让每一路相机开始把帧写进 out_dir。相机必须已开启。"""
        cams = dict(self.cams)
        if not cams:
            return False, Msg("摄像头未开启", "Cameras are off")
        if any(c.rec is not None for c in cams.values()):
            return False, Msg("已经在录像", "Already recording video")
        t_off = time.time() - time.monotonic()
        for name, c in cams.items():
            r = CamRecorder(name, out_dir, c.fps_nominal, t_off)
            r.start()
            c.rec = r
        return True, Msg("开始录像", "Video recording started")

    def record_stop(self):
        """停止录像, 返回每一路的摘要列表。"""
        recs = []
        for c in dict(self.cams).values():
            r, c.rec = c.rec, None
            if r is not None:
                recs.append(r)
        return [r.finish() for r in recs]

    def record_counts(self):
        return {n: {"frames": c.rec.frames, "dropped": c.rec.dropped}
                for n, c in dict(self.cams).items() if c.rec is not None}

    def state(self):
        cams = dict(self.cams)
        if not cams:
            return {"running": False}
        now = time.monotonic()
        st = {n: c.stats(now) for n, c in cams.items()}
        out = {"running": True, "cams": [st[n] for n in self.names if n in st], "tol_ms": self.tol_ms,
               "pair": None, "lag": None, "pairs": []}
        bad = [s for s in st.values() if not s["ok"]]
        if bad:
            out["verdict"] = "unknown"
            out["reason"] = Msg("；".join(f"{s['label']}：{s['error']}" for s in bad),
                                "; ".join(f"{s['label_en']}: {en(s['error'])}" for s in bad))
            return out

        if now - self.started < 6.0:      # 刚开启: 自动曝光收敛/首帧间隔会造成假的丢帧和运动
            out["verdict"], out["reason"] = "warmup", Msg("刚开启，正在采集数据…", "Just turned on, collecting data…")
            return out

        ref = self.names[0]                # 基准(腕部); 其余每一路都和它配对
        href, _, _ = cams[ref].series()
        problems, unmeasured = [], ""
        for s in st.values():
            if s["fps"] < 0.9 * s["fps_nominal"]:
                problems.append((f"{s['label']}帧率只有 {s['fps']}（标称 {s['fps_nominal']:.0f}）",
                                 f"{s['label_en']} frame rate is only {s['fps']} (nominal {s['fps_nominal']:.0f})"))
            elif s["drops"] > 0:
                problems.append((f"{s['label']}最近 3 秒丢了 {s['drops']} 帧",
                                 f"{s['label_en']} dropped {s['drops']} frames in the last 3 s"))
        lag = None
        for n in self.names[1:]:
            ho, _, _ = cams[n].series()
            la, lb = st[ref]["label"], st[n]["label"]
            ea, eb = st[ref]["label_en"], st[n]["label_en"]
            item = {"a": Msg(la, ea), "b": Msg(lb, eb), "pair": None, "lag": None}
            off = pair_offsets([t for t, _ in href if now - t <= 3.0], [t for t, _ in ho])
            if len(off):
                p95 = float(np.percentile(np.abs(off), 95)) * 1000
                item["pair"] = {"mean_ms": round(float(off.mean()) * 1000, 1),
                                "p95_ms": round(p95, 1),
                                "max_ms": round(float(np.abs(off).max()) * 1000, 1)}
                if p95 > self.tol_ms:
                    problems.append((f"{la}与{lb}的时间戳配对偏差 {p95:.0f} ms 超过 {self.tol_ms:.0f} ms",
                                     f"{ea}–{eb} timestamp pairing offset {p95:.0f} ms exceeds {self.tol_ms:.0f} ms"))
            lag, peak, why = motion_lag(href, ho, now)
            item["lag"] = {"ms": None if lag is None else round(lag * 1000, 0),
                           "corr": round(peak, 2), "why": why}
            if lag is None:
                unmeasured = unmeasured or why
            elif abs(lag) * 1000 > self.tol_ms:
                problems.append((f"画面内容上{la if lag > 0 else lb}相机比{lb if lag > 0 else la}晚了约 {abs(lag) * 1000:.0f} ms",
                                 f"by image content, the {ea if lag > 0 else eb} camera lags {eb if lag > 0 else ea} by about {abs(lag) * 1000:.0f} ms"))
            out["pairs"].append(item)
        if out["pairs"]:
            out["pair"], out["lag"] = out["pairs"][0]["pair"], out["pairs"][0]["lag"]
        lag, why = (None, unmeasured) if unmeasured else (0.0, "")

        if problems:
            out["verdict"], out["reason"] = "bad", Msg("；".join(z for z, _ in problems), "; ".join(e for _, e in problems))
        elif lag is None:
            out["verdict"] = "partial"
            out["reason"] = Msg(f"帧率和时间戳正常；画面内容延迟还没测出（{why}）",
                                f"Frame rate and timestamps OK; image content lag not measured yet ({en(why)})")
        else:
            out["verdict"] = "ok"
            out["reason"] = Msg("帧率、时间戳、画面内容延迟都在容差内", "Frame rate, timestamps and image content lag are all within tolerance")
        return out

"""Wuji 数据手套 → wuji-retargeting → Wuji 灵巧手(20 DOF), 同机单线程管线。

  手套(wuji_sdk, 21 个关键点) → Retargeter(20 关节角) → wujihandpy 实时控制器

与臂的跟随环互相独立: 手套/手出问题只影响手, 不拖臂。
安全: 手套断流(设备层 0.3s 判过期)时停发, 手保持最后目标; active() 为 False(暂停)时也停发。
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
DEFAULT_WUJI_ROOT = _THIS_DIR / "third_party" / "wuji-retargeting"
GLOVE_CONFIG = "config/adaptive_analytical_wuji_glove_{side}.yaml"
HAND_DOF = 20


def _ensure_on_path(*dirs):
    for d in dirs:
        s = str(d)
        if Path(d).is_dir() and s not in sys.path:
            sys.path.append(s)


def make_retargeter(wuji_root: Path, side: str, config: str = ""):
    _ensure_on_path(wuji_root, wuji_root / "example")
    from wuji_retargeting import Retargeter
    cfg = (wuji_root / "example" / (config or GLOVE_CONFIG.format(side=side))).resolve()
    if not cfg.exists():
        raise FileNotFoundError(f"重定向配置不存在: {cfg}")
    return Retargeter.from_yaml(str(cfg), side)


def make_glove(wuji_root: Path, side: str, sn: str = ""):
    _ensure_on_path(wuji_root, wuji_root / "example")
    from input_devices.wuji_glove_device import WujiGloveDevice
    try:
        return WujiGloveDevice(hand_side=side, device_name=f"glove_{side}", sn=(sn or None))
    except Exception as e:
        raise RuntimeError(
            f"连不上手套(sn={sn or 'auto'}): {e}\n"
            "   手套走有线网口, 固定 IP 192.168.1.100 —— 主机有线网卡必须有一个 192.168.1.x 的地址。\n"
            "   检查:  ping 192.168.1.100    没有地址就加:  "
            "sudo ip addr add 192.168.1.10/24 dev enp0s31f6") from e


def parse_disabled_joints(spec):
    """'1,3;0,2' → [(1,3),(0,2)]  (finger,joint) 0 基下标, 用于屏蔽坏关节。"""
    out = []
    for group in (spec or "").split(";"):
        nums = [int(x) for x in group.replace(",", " ").split()]
        out.extend((nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2))
    return out


def apply_effort_limit(hand, side: str, limit):
    """把每个关节的 effort 上限(A)写进手里并读回核对。limit 为空则不改。写不进去就报错, 不带着未知上限继续。"""
    if limit in (None, ""):
        return None
    limit = float(limit)
    if not 0.1 <= limit <= 3.5:
        raise ValueError(f"config.json 里 hand.effort_limit={limit} 不合理(固件允许 0–3.5 A)")
    hand.write_joint_effort_limit(limit)
    back = np.asarray(hand.read_joint_effort_limit(), dtype=float)
    if not np.allclose(back, limit, atol=0.01):
        raise RuntimeError(f"effort 上限没写进去: 想设 {limit} A, 读回 {np.round(back, 2).tolist()}")
    print(f"[hand-{side}] 每个关节 effort 上限 = {limit:g} A", flush=True)
    return limit


def setup_hand(side: str, sn: str = "", lowpass_hz: float = 5.0, disabled=(),
               enable_upstream: bool = False, effort_limit=None):
    """连接 Wuji 手并建实时控制器。返回 (hand, controller)。"""
    import wujihandpy
    hand = wujihandpy.Hand(serial_number=sn) if sn else wujihandpy.Hand()
    hand.disable_thread_safe_check()      # 由 HandLoop 单线程驱动
    apply_effort_limit(hand, side, effort_limit)          # 使能之前先把上限定好
    try:
        ec = np.asarray(hand.read_joint_error_code())
        bad = [tuple(int(x) for x in idx) for idx in np.argwhere(ec != 0)]
        if bad:
            print(f"[hand-{side}] ⚠ 故障关节(finger,joint)={bad} "
                  f"错误码={[int(v) for v in ec[ec != 0]]}", flush=True)
    except Exception as e:
        print(f"[hand-{side}] 读故障码失败(可忽略): {type(e).__name__}", flush=True)
    mask = np.ones((5, 4), dtype=bool)
    for f, j in disabled:
        if 0 <= f < 5 and 0 <= j < 4:
            mask[f, j] = False
    hand.write_joint_enabled(True if mask.all() else mask)
    controller = hand.realtime_controller(
        enable_upstream=enable_upstream,   # True 时可读 get_joint_actual_effort / position
        filter=wujihandpy.filter.LowPass(cutoff_freq=lowpass_hz),
    )
    if not mask.all():
        hand.write_joint_enabled(mask)    # 控制器建好后再压一次, 确保坏关节保持禁用
        print(f"[hand-{side}] 已禁用关节(finger,joint)={list(disabled)}", flush=True)
    print(f"[hand-{side}] 已上线 (sn={sn or 'auto'})", flush=True)
    return hand, controller


class TempReader(threading.Thread):
    """每隔几秒读一次 20 个关节的温度(只读)。last = (时刻, 5x4 列表) | None。可选写 csv。"""

    def __init__(self, hand, period: float = 3.0, csv_path=None, t_off: float = 0.0):
        super().__init__(name="hand-temp", daemon=True)
        self.hand, self.period, self.t_off = hand, period, t_off
        self.last, self.errors = None, 0
        self.file = open(csv_path, "w") if csv_path else None
        if self.file:
            self.file.write("t_mono,t_unix," + ",".join(f"temp_f{f}j{j}" for f in range(5) for j in range(4)) + "\n")
        self._stop_evt = threading.Event()

    def run(self):
        while not self._stop_evt.is_set():
            try:
                t = time.monotonic()
                temps = np.asarray(self.hand.read_joint_temperature(), dtype=float).reshape(5, 4)
                self.last = (t, temps.round(1).tolist())
                if self.file:
                    self.file.write(f"{t:.3f},{t + self.t_off:.3f}," + ",".join(f"{v:.1f}" for v in temps.reshape(-1)) + "\n")
                    self.file.flush()
            except Exception as e:
                self.errors += 1
                if self.errors == 1:
                    print(f"[hand] 读关节温度失败(不影响控制): {type(e).__name__}: {e}", flush=True)
            self._stop_evt.wait(self.period)

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=1.0)
        if self.file:
            self.file.close()

    def snapshot(self):
        if self.last is None:
            return None
        return {"temps": self.last[1], "age": round(time.monotonic() - self.last[0], 1)}


class MockController:
    def __init__(self):
        self.last = None

    def set_joint_target_position(self, q):
        self.last = q


class HandLoop(threading.Thread):
    """source() → (21,3) 关键点 | None;  每拍重定向并下发到 controller。"""

    def __init__(self, side, source, retargeter, controller, hz=60.0, active=lambda: True):
        super().__init__(name=f"hand-{side}", daemon=True)
        self.side, self.source = side, source
        self.retargeter, self.controller = retargeter, controller
        self.period = 1.0 / max(1.0, min(200.0, hz))
        self.active = active
        self._stop_evt = threading.Event()   # 不能叫 _stop(会遮蔽 Thread._stop)
        self.frames = 0
        self.last_ok = 0.0
        self.last_kp = self.last_q = None    # 最近一次用到的手套关键点 / 下发的目标角(示教录制用)

    def run(self):
        next_tick = time.monotonic()
        while not self._stop_evt.is_set():
            try:
                kp = self.source() if self.active() else None
                if kp is not None and not np.allclose(kp, 0):
                    q = np.asarray(self.retargeter.retarget(kp), dtype=np.float64)
                    if q.shape == (HAND_DOF,) and np.all(np.isfinite(q)):
                        self.controller.set_joint_target_position(q.reshape(5, 4))
                        self.last_kp, self.last_q = np.asarray(kp, dtype=float), q
                        self.frames += 1
                        self.last_ok = time.monotonic()
            except Exception as e:
                print(f"[hand-{self.side}] 错误: {type(e).__name__}: {e}", flush=True)
                time.sleep(0.05)
            next_tick += self.period
            dt = next_tick - time.monotonic()
            if dt > 0:
                time.sleep(dt)
            else:
                next_tick = time.monotonic()

    def stop(self):
        self._stop_evt.set()

    def status(self):
        if not self.frames:
            return "等待手套数据"
        age = time.monotonic() - self.last_ok
        return "OK" if age < 0.5 else f"停更 {age:.1f}s"


def start_hand(cfg: dict, active, mock: bool = False):
    """按配置起手部管线。返回 (HandLoop, cleanup)。"""
    side = cfg.get("side", "right")
    wuji_root = Path(cfg.get("wuji_root") or DEFAULT_WUJI_ROOT).resolve()
    retargeter = make_retargeter(wuji_root, side, cfg.get("retarget_config", ""))
    if mock:
        open_hand = _mock_keypoints()
        source, controller, glove = (lambda: open_hand), MockController(), None
        print(f"[hand-{side}] MOCK 手套 + MOCK 手(无硬件)", flush=True)
    else:
        hand_dev, controller = setup_hand(side, cfg.get("hand_sn", ""), cfg.get("lowpass_hz", 5.0),
                                          parse_disabled_joints(cfg.get("disable_joints", "")),
                                          enable_upstream=True,      # 示教录制要读手的实测角和 effort
                                          effort_limit=cfg.get("effort_limit"))
        temps = TempReader(hand_dev)
        temps.start()
        glove = make_glove(wuji_root, side, cfg.get("glove_sn", ""))
        key = f"{side}_fingers"
        source = lambda: glove.get_fingers_data().get(key)
    loop = HandLoop(side, source, retargeter, controller, cfg.get("hz", 60.0), active)
    loop.temps = None if mock else temps
    loop.start()

    def cleanup():
        if loop.temps is not None:
            loop.temps.stop()
        loop.stop()
        loop.join(timeout=1.0)
        if glove is not None:
            glove.cleanup()
    return loop, cleanup


def _mock_keypoints():
    """一只摊开的手的 21 个 MediaPipe 关键点(米), 只用于离线自检。"""
    kp = np.zeros((21, 3), dtype=np.float32)
    bases = [(-0.03, 0.02), (-0.02, 0.09), (0.0, 0.095), (0.02, 0.09), (0.04, 0.08)]
    dirs = [(-0.7, 0.7), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]
    for f in range(5):
        for j in range(4):
            r = 0.03 * j
            kp[1 + 4 * f + j] = (bases[f][0] + dirs[f][0] * r, bases[f][1] + dirs[f][1] * r, 0.0)
    return kp

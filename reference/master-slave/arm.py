"""Nero 机械臂硬件封装: 主臂(零力拖动, 只读) / 从臂(受控)。

真机走 pyAgxArm + SocketCAN; MockArm 是无硬件的替身(--mock), 用来离线跑通整条链路。
"""
from __future__ import annotations

import importlib.util
import math
import sys
import time
from pathlib import Path
from platform import system

_THIS_DIR = Path(__file__).resolve().parent

# 反馈缓存时间戳超过该年龄判失联(正常时数百 Hz 刷新)
FB_STALE_S = 0.5


def _import_pyagx():
    """优先用环境里已装的 pyAgxArm, 否则用 third_party/ 下的源码。"""
    if importlib.util.find_spec("pyAgxArm") is None:
        vp = _THIS_DIR / "third_party" / "pyAgxArm"
        if vp.is_dir():
            sys.path.insert(0, str(vp))
    import pyAgxArm
    print(f"[arm] pyAgxArm 加载自: {Path(pyAgxArm.__file__).parent}", flush=True)
    return pyAgxArm


def _parse_version(text) -> tuple:
    parts = []
    for chunk in str(text).split("."):
        digits = "".join(c for c in chunk if c.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def _build_config(pa, channel: str, firmware: str):
    if system() != "Linux":
        raise RuntimeError("真机控制需要 Linux SocketCAN")
    return pa.create_agx_arm_config(
        robot=pa.ArmModel.NERO, firmeware_version=firmware,
        interface="socketcan", channel=channel,
    )


def detect_firmware(pa, channel: str):
    """读固件版本选驱动。返回 (驱动常量, 版本字符串|None)。
    读不到时回退 DEFAULT —— 对 1.11+ 的臂是错的, 所以调用方要把结果打印出来。"""
    probe = pa.AgxArmFactory.create_arm(_build_config(pa, channel, pa.NeroFW.DEFAULT))
    probe.connect()
    try:
        info = None
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            info = probe.get_firmware(timeout=1.0, min_interval=0.0)
            if info is not None:
                break
            time.sleep(0.1)
        if info is None:
            return pa.NeroFW.DEFAULT, None
        text = info.get("software_version", "")
        ver = _parse_version(text)
        if ver >= (1, 12):
            return pa.NeroFW.V112, text
        if ver >= (1, 11):
            return pa.NeroFW.V111, text
        return pa.NeroFW.DEFAULT, text
    finally:
        probe.disconnect()


class NeroArm:
    """一台 Nero。role 只用于日志; 主/从的差别在调用哪些方法。"""

    def __init__(self, channel: str, role: str, firmware: str = "auto"):
        self.channel, self.role = channel, role
        pa = _import_pyagx()
        if firmware == "auto":
            firmware, text = detect_firmware(pa, channel)
            note = f"固件 {text}" if text else "⚠ 读不到固件版本(臂没上电/CAN 不通?), 回退"
            print(f"[{role}] {channel}: {note} → 驱动 {firmware}", flush=True)
            if text is None:
                # 已处于主臂(拖动)模式的臂不应答固件查询, 但会持续广播主臂关节帧。
                # 固件 ≥1.12 的主臂帧是 0x155/156/157/170, 只有 v112 驱动能解析 —— 试一下。
                robot = pa.AgxArmFactory.create_arm(_build_config(pa, channel, pa.NeroFW.V112))
                robot.connect()
                time.sleep(0.5)
                m = robot.get_leader_joint_angles()
                if m is not None and m.timestamp and time.time() - m.timestamp < 0.5:
                    print(f"[{role}] {channel}: 收到 v112 主臂关节帧(臂已在主臂模式) "
                          f"→ 改用驱动 v112", flush=True)
                    self.firmware, self.robot = pa.NeroFW.V112, robot
                    return
                robot.disconnect()
        self.firmware = firmware
        self.robot = pa.AgxArmFactory.create_arm(_build_config(pa, channel, firmware))
        self.robot.connect()

    # ---- 状态 ----
    def enable(self, timeout: float = 10.0):
        deadline = time.monotonic() + timeout
        while not self.robot.enable():
            self.robot.set_normal_mode()
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"{self.role}({self.channel}) 使能超时: 检查 CAN 接口名、波特率、臂是否上电")
            time.sleep(0.05)

    def is_enabled(self):
        """7 个关节是否全部使能(读状态反馈缓存, 不发报文)。"""
        try:
            return bool(all(self.robot.get_joints_enable_status_list()))
        except Exception:
            return False

    def disable(self, timeout: float = 3.0):
        """断使能: 关节不再出力, 臂会在重力下下落。返回是否确认已失能。"""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.robot.disable():
                return True
            time.sleep(0.05)
        return not self.is_enabled()

    def enter_leader_mode(self):
        """主臂: 使能后切零力拖动。模式指令只在使能状态下生效。
        已经在主臂模式(正在广播主臂关节帧)就什么都不发。"""
        if self._leader_frames_fresh():
            print(f"[{self.role}] 已在主臂拖动模式, 跳过切换", flush=True)
            return
        self.enable()
        self.robot.set_leader_mode()

    def _leader_frames_fresh(self):
        try:
            m = self.robot.get_leader_joint_angles()
        except Exception:
            return False
        return m is not None and bool(m.timestamp) and time.time() - m.timestamp < 0.3

    def prepare_follower(self):
        """从臂: 使能。若这台臂还停在主臂拖动模式(固件层面, 之前被设成过主臂),
        先把它切出来 —— 判据是: 主臂关节帧停播 且 常规关节反馈恢复。
        固件 ≥1.12 上 SDK 的 set_normal_mode 是空操作, 所以依次尝试几种切法。"""
        if not self._leader_frames_fresh():
            self.enable()
            return
        print(f"[{self.role}] ⚠ 这台臂当前处于【主臂拖动模式】, 尝试切回受控模式...", flush=True)

        def raw_normal():
            # 旧固件 set_normal_mode 的原始报文(v112 驱动把它屏蔽成了空操作)
            for cls in type(self.robot).__mro__:
                fn = cls.__dict__.get("set_normal_mode")
                if fn is not None and "_set_leader_follower_config" in fn.__code__.co_names:
                    fn(self.robot)
                    return
        steps = [("set_follower_mode", self.robot.set_follower_mode),
                 ("原始 normal 模式报文", raw_normal)]
        for name, fn in steps:
            try:
                fn()
            except Exception as e:
                print(f"[{self.role}]   {name}: {type(e).__name__}: {e}", flush=True)
                continue
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                self.robot.enable()
                time.sleep(0.1)
                if not self._leader_frames_fresh() and self.read_measured() is not None:
                    print(f"[{self.role}]   已切回受控模式(方法: {name})", flush=True)
                    self.enable()
                    return
        raise RuntimeError(
            f"{self.role}({self.channel}) 退不出主臂拖动模式。请给这台臂断电重启后再试; "
            "若上电后仍自动进入主臂模式, 需要用厂家工具把它的主从角色改回从臂/普通。")

    def exit_to_normal(self):
        """切回普通模式(臂在当前位置保位)。固件 ≥1.12 上 SDK 的 set_normal_mode 是空操作。"""
        self.robot.set_normal_mode()

    def set_speed_percent(self, pct: int):
        self.robot.set_speed_percent(int(pct))

    # ---- 读 ----
    def read(self):
        """返回 (q[7], 源时间戳, age_s) 或 None。
        主臂模式下角度走 leader 专用帧, 普通模式走常规反馈帧 —— 两路都读, 取最新的。"""
        best = None
        for fn in (self.robot.get_leader_joint_angles, self.robot.get_joint_angles):
            try:
                m = fn()
            except Exception:
                m = None
            if m is not None and m.timestamp and (best is None or m.timestamp > best.timestamp):
                best = m
        if best is None:
            return None
        return list(best.msg)[:7], best.timestamp, time.time() - best.timestamp

    def read_measured(self):
        """从臂实测关节角(仅常规反馈帧), 过期返回 None。"""
        try:
            m = self.robot.get_joint_angles()
        except Exception:
            return None
        if m is None or not m.timestamp or time.time() - m.timestamp > FB_STALE_S:
            return None
        return list(m.msg)[:7]

    # ---- 写 ----
    def command(self, q, mode: str = "j"):
        """mode='j': move_j(固件内部有小规划, 较柔);  'js': MIT 透传(更跟手, 冲击风险高)。"""
        if mode == "js":
            self.robot.move_js(list(q))
        else:
            self.robot.move_j(list(q))

    def close(self):
        try:
            self.robot.disconnect()
        except Exception:
            pass


class MockArm:
    """无硬件替身。主臂: 各关节做小幅正弦; 从臂: 一阶滞后跟随收到的指令。"""

    def __init__(self, channel: str, role: str, firmware: str = "auto"):
        self.channel, self.role, self.firmware = channel, role, "mock"
        self._t0 = time.time()
        self._q = [0.0, 0.3, 0.0, 1.0, 0.0, 0.0, 0.0] if role == "leader" else [0.0] * 7
        self._cmd = list(self._q)
        self._t_last = time.time()
        self.frozen = False          # 测试用: 模拟主臂反馈断流
        self._enabled = False
        self._ts = time.time()
        print(f"[{role}] {channel}: MOCK 臂(无硬件)", flush=True)

    def enable(self, timeout: float = 10.0): self._enabled = True
    def enter_leader_mode(self): self._enabled = True
    def prepare_follower(self): self._enabled = True
    def is_enabled(self): return self._enabled

    def disable(self, timeout: float = 3.0):
        self._enabled = False
        return True

    def exit_to_normal(self): pass
    def set_speed_percent(self, pct: int): pass
    def close(self): pass

    def read(self):
        now = time.time()
        if self.role == "leader":
            if not self.frozen:
                t = now - self._t0
                self._q = [0.0 + 0.4 * math.sin(0.6 * t), 0.3 + 0.2 * math.sin(0.4 * t), 0.0,
                           1.0 + 0.3 * math.sin(0.5 * t), 0.0, 0.1 * math.sin(0.8 * t), 0.0]
                self._ts = now
        else:
            self._advance(now)
            self._ts = now
        return list(self._q), self._ts, now - self._ts

    def read_measured(self):
        self._advance(time.time())
        return list(self._q)

    def command(self, q, mode: str = "j"):
        self._advance(time.time())
        self._cmd = list(q)

    def _advance(self, now):
        a = 1.0 - math.exp(-(now - self._t_last) / 0.03)
        self._q = [c + (1 - a) * (q - c) for q, c in zip(self._q, self._cmd)]
        self._t_last = now


def make_arm(channel: str, role: str, firmware: str = "auto", mock: bool = False):
    return (MockArm if mock else NeroArm)(channel, role, firmware)

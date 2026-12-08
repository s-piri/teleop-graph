"""Input device for Wuji Glove via wuji_sdk.

Connects to a Wuji Glove via wuji_sdk's SdkManager and subscribes to
HandSkeleton data (21 MediaPipe joints). Returns (21, 3) position arrays
compatible with the existing retargeting pipeline.

Usage:
    device = WujiGloveDevice(hand_side="right", device_name="glove")
    data = device.get_fingers_data()
    # data["right_fingers"] -> np.ndarray (21, 3)
"""

import time
from typing import Dict, Optional

import numpy as np

from .base import InputDeviceBase

try:
    from wuji_sdk import SdkManager
    WUJI_SDK_AVAILABLE = True
except ImportError:
    WUJI_SDK_AVAILABLE = False


# 断流自愈: 数据停更超过 _RECONNECT_AFTER_S 后, 销毁并重建 SDK 连接+订阅。
# 场景(2026-07-08 实测): HELLO 被僵尸会话拒绝后 SDK 静默降级蹭另一进程的桥,
# 宿主进程一死 Bridge down, takeover 再被拒后 SDK 不再重试 → 该手永久断流。
# SDK 无重连接口, 只能整体重建 connect+subscribe。
_RECONNECT_AFTER_S = 1.0
_RECONNECT_BACKOFF_S = (2.0, 4.0, 8.0, 10.0)   # 相邻两次重建尝试的最小间隔(逐次退避)


class WujiGloveDevice(InputDeviceBase):
    """Input device that reads Wuji Glove MediaPipe data via ``wuji_sdk``."""

    def __init__(
        self,
        hand_side: Optional[str] = "right",
        device_name: str = "glove",
        sn: Optional[str] = None,
    ):
        """Initialize the Wuji Glove input device.

        Args:
            hand_side: Hand side, ``"left"`` or ``"right"``. If ``None``,
                infer the side from the SDK ``frame_id``.
            device_name: SDK device name used for routing and handle management.
            sn: Device serial number. Required in multi-device setups; may be
                ``None`` when auto-connecting a single glove.
        """
        if not WUJI_SDK_AVAILABLE:
            raise ImportError(
                "wuji_sdk is not installed. "
                "Please install wuji_sdk to use WujiGloveDevice."
            )

        if hand_side is None:
            normalized_hand_side = None
        else:
            normalized_hand_side = hand_side.lower()
            if normalized_hand_side not in {"left", "right"}:
                raise ValueError(
                    f"hand_side must be 'left', 'right', or None, got {hand_side!r}"
                )

        self._hand_side = normalized_hand_side
        self._device_name = device_name
        self._sn = sn
        self._last_data: Dict[str, Optional[np.ndarray]] = {
            "left_fingers": None,
            "right_fingers": None,
        }
        self._last_fresh_ts = 0.0    # 最近一次收到新帧的时刻(缓存过期用)
        self._stale_warn_ts = 0.0    # 断流告警限流
        self._reconnect_at = 0.0     # 下一次允许重建连接的时刻(退避)
        self._reconnect_fails = 0    # 连续重建失败次数(决定退避档位)
        self._closed = False         # cleanup 后禁止重连(关停竞态保护)

        self._connect()

    def _connect(self):
        """Establish the SDK connection and hand_skeleton subscription."""
        manager = SdkManager.instance()
        if self._sn:
            self._device = manager.connect(sn=self._sn, device_name=self._device_name)
        else:
            self._device = manager.auto_connect(device_name=self._device_name)
        self._sub = self._device.hand_skeleton().subscribe()
        # 从连接成功起算观察窗: 订阅后 >_RECONNECT_AFTER_S 仍无首帧同样触发重建。
        self._last_fresh_ts = time.monotonic()

    def _maybe_reconnect(self, now: float):
        """断流超阈值时重建连接, 带退避; 失败静默等待下一档重试."""
        if self._closed or now - self._last_fresh_ts <= _RECONNECT_AFTER_S:
            return
        if now < self._reconnect_at:
            return
        idx = min(self._reconnect_fails, len(_RECONNECT_BACKOFF_S) - 1)
        self._reconnect_at = now + _RECONNECT_BACKOFF_S[idx]
        print(f"[{self._device_name}] 断流 {now - self._last_fresh_ts:.1f}s, "
              f"重建 SDK 连接 (第 {self._reconnect_fails + 1} 次尝试)...", flush=True)
        try:
            self._sub = None
            self._device = None
            self._connect()
        except Exception as e:
            self._reconnect_fails += 1
            print(f"[{self._device_name}] 重连失败: {e} "
                  f"({_RECONNECT_BACKOFF_S[idx]:.0f}s 后重试; 若持续失败, "
                  f"给手套断电重启清僵尸会话)", flush=True)
            return
        self._reconnect_fails = 0
        self._reconnect_at = now + _RECONNECT_BACKOFF_S[0]
        # 丢弃断流前的旧帧缓存: 重连后上层继续停发, 直到收到新帧。
        self._last_data = {"left_fingers": None, "right_fingers": None}
        print(f"[{self._device_name}] 重连成功, 等待新数据...", flush=True)

    def get_fingers_data(self) -> Dict[str, Optional[np.ndarray]]:
        """Return the latest non-blocking ``(21, 3)`` skeleton frame.

        Returns:
            {"left_fingers": np.ndarray | None, "right_fingers": np.ndarray | None}
            Returns the cached previous frame when no new data is available.
        """
        try:
            skeleton = self._sub.recv() if self._sub is not None else None
        except Exception as e:
            # 断连等 SDK 异常不再向上抛(上层只会打印后无限重试),
            # 按"无数据"处理, 交给下面的 staleness+自动重连逻辑自愈。
            now = time.monotonic()
            if now - self._stale_warn_ts > 1.0:
                print(f"[{self._device_name}] recv 异常: {e}", flush=True)
                self._stale_warn_ts = now
            skeleton = None
        if skeleton is None:
            # 缓存过期: >0.3s 无新帧(僵尸会话/订阅被挂起时, SDK 不报错但流停了)。
            # 返回 None 让上层停发该侧并可见(否则旧帧被 60Hz 无声重发, 机械手看似
            # 健康实则冻结, 全链路零告警 —— 2026-07-07 实测发生过 16 分钟)。
            now = time.monotonic()
            if self._last_fresh_ts and now - self._last_fresh_ts > 0.3:
                if now - self._stale_warn_ts > 1.0:
                    print(f"[{self._device_name}] 手套数据流停更 "
                          f"{now - self._last_fresh_ts:.1f}s (会话可能被挂起)", flush=True)
                    self._stale_warn_ts = now
                self._maybe_reconnect(now)
                return {"left_fingers": None, "right_fingers": None}
            return self._last_data

        # Drain queue to keep only the latest frame,
        # preventing lag buildup when SDK pushes faster than we consume.
        while True:
            try:
                newer = self._sub.recv()
            except Exception:
                break
            if newer is None:
                break
            skeleton = newer

        # Extract 21 joint positions as (x, y, z) coordinates.
        keypoints = np.array(
            [j.pose.position for j in skeleton.joints],
            dtype=np.float32,
        )
        if keypoints.shape != (21, 3):
            print(f"Warning: unexpected skeleton shape {keypoints.shape}, skipping frame")
            return self._last_data

        # Infer the active hand side when it is not fixed by the caller.
        hand_side = self._hand_side
        if hand_side is None:
            hand_side = self._detect_hand_side(skeleton)

        result: Dict[str, Optional[np.ndarray]] = {
            "left_fingers": None,
            "right_fingers": None,
        }
        result[f"{hand_side}_fingers"] = keypoints
        self._last_data = result
        self._last_fresh_ts = time.monotonic()
        return result

    def cleanup(self):
        """Release SDK resources."""
        self._closed = True
        self._sub = None
        self._device = None

    @staticmethod
    def _detect_hand_side(skeleton) -> str:
        """Infer the hand side from ``skeleton.header.frame_id``.

        Returns ``"left"`` for ``"l_wrist"`` and ``"right"`` for
        ``"r_wrist"``. Falls back to ``"right"`` when the frame cannot be
        identified.
        """
        frame_id = skeleton.header.frame_id
        if frame_id.startswith("l"):
            return "left"
        return "right"

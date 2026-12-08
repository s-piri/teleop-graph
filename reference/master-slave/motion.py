"""主从跟随的纯逻辑部分(无硬件依赖, 可离线测试)。

  JointMap          主臂关节角 → 从臂目标: 逐关节 符号/零偏 + 软限位钳位
  MotionComp        目标前推 + 临界阻尼二阶跟踪(移植自 v3 teleop_receiver, 实机验证过)
  FollowController  状态机 PAUSED / ALIGN / FOLLOW / LOST, 每拍吃(主臂读数, 从臂实测)
                    吐(从臂指令 | None)

安全设计要点(都在 FollowController 里):
  * 永不跳变: 进入跟随前先 ALIGN —— 从【从臂实测位】出发, 以 align_vel 慢速并拢到主臂;
    误差 < align_tol 才切 FOLLOW(全速 + 前推)。
  * FOLLOW 中目标与指令落差 > realign_tol(主臂读数毛刺/突跳/丢帧后大位移) → 退回 ALIGN,
    单拍毛刺最多造成 vmax*dt 的位移。
  * 主臂反馈断流 > leader_stale_s → LOST: 停发新指令(固件保位)。短断流自动重新 ALIGN,
    断流 > relatch_s 则落到 PAUSED, 必须人工恢复。
"""
from __future__ import annotations

import math
import time

# Nero 关节软限位(rad), 取自 pyAgxArm ROBOT_JOINT_LIMIT_PRESET_RAD["nero"]
NERO_JOINT_LIMITS = [
    (-2.705261, 2.705261),
    (-1.745330, 1.745330),
    (-2.757621, 2.757621),
    (-1.012291, 2.146755),
    (-2.757621, 2.757621),
    (-0.733039, 0.959932),
    (-1.570797, 1.570797),
]
NJ = 7


class JointMap:
    """q_follower = sign * q_leader + offset, 再钳到 (限位 - margin)。

    同构同向安装时 sign 全 1、offset 全 0。主从镜像安装(如面对面)时把对应关节 sign 设 -1。
    """

    def __init__(self, sign=None, offset=None, limits=None, margin=0.03):
        self.sign = [float(s) for s in (sign or [1.0] * NJ)]
        self.offset = [float(o) for o in (offset or [0.0] * NJ)]
        limits = limits or NERO_JOINT_LIMITS
        if not (len(self.sign) == len(self.offset) == len(limits) == NJ):
            raise ValueError("sign / offset / limits 必须都是 7 个元素")
        if any(abs(s) != 1.0 for s in self.sign):
            raise ValueError("sign 只能是 1 或 -1")
        self.lo = [lo + margin for lo, _ in limits]
        self.hi = [hi - margin for _, hi in limits]

    def __call__(self, q_leader):
        out = []
        for i in range(NJ):
            v = self.sign[i] * float(q_leader[i]) + self.offset[i]
            out.append(min(self.hi[i], max(self.lo[i], v)))
        return out


class MotionComp:
    """运动补偿(UR servoj lookahead 等价): 目标前推 + 每关节临界阻尼二阶跟踪。

    每拍都输出(指令流连续) → 二阶跟踪平滑(自带 2/ω 滞后) → 按目标流速度把目标前推
    lookahead 秒抵消该滞后。vmax/amax 是硬限: 任何目标落差都被化成限速斜坡。
    """

    def __init__(self, q0, fc=8.0, lookahead=0.04, vmax=3.0, amax=60.0,
                 dt=0.01, vel_lpf_hz=5.0):
        self.w = 2.0 * math.pi * fc
        self.lookahead = lookahead
        self.vmax, self.amax, self.dt = vmax, amax, dt
        self._vtau = 1.0 / (2.0 * math.pi * vel_lpf_hz)
        self.reset(q0)

    def reset(self, q):
        """状态钉到 q(速度清零): 接管/保位恢复时调用, 恢复即 bumpless。"""
        self.q = [float(v) for v in q]
        self.v = [0.0] * len(self.q)
        self.tgt = None
        self.tgt_vel = [0.0] * len(self.q)
        self._tgt_prev = None
        self._t_prev = None
        self._ts_prev = None
        self._t_step = None

    @property
    def has_target(self):
        return self.tgt is not None

    def update_target(self, q_des, now=None, t_src=None):
        """新目标到达时调用。t_src = 该样本的源时间戳(CAN 帧时间), 用它差分估速,
        避免本地循环节拍抖动经前推项变成目标纹波。"""
        if now is None:
            now = time.monotonic()
        q_des = [float(v) for v in q_des]
        if self._tgt_prev is not None and self._t_prev is not None:
            dtp = max(1e-3, now - self._t_prev)
            if t_src and self._ts_prev:
                dts = t_src - self._ts_prev
                if 5e-4 < dts < 0.25:
                    dtp = dts
            a = dtp / (dtp + self._vtau)
            for i in range(len(q_des)):
                raw = (q_des[i] - self._tgt_prev[i]) / dtp
                self.tgt_vel[i] += a * (raw - self.tgt_vel[i])
        self._tgt_prev = q_des
        self._t_prev = now
        self._ts_prev = t_src
        self.tgt = q_des

    def step(self, now=None):
        """每拍调用: 向前推后的目标做一步临界阻尼跟踪, 返回本拍指令。"""
        if now is None:
            now = time.monotonic()
        # 无新目标 50ms 起前推线性衰减, 100ms 归零(否则断流时追着假目标多走)
        stale = (now - self._t_prev) if self._t_prev is not None else 1.0
        k_push = 1.0 if stale <= 0.05 else max(0.0, 1.0 - (stale - 0.05) / 0.05)
        dt = self.dt
        if self._t_step is not None:
            dt = max(0.5 * self.dt, min(2.0 * self.dt, now - self._t_step))
        self._t_step = now
        # 大 dt 拆子步, 保持半隐式 Euler 在稳定域内
        n_sub = max(1, int(math.ceil(dt / self.dt - 1e-9)))
        h = dt / n_sub
        out = []
        for i, t in enumerate(self.tgt):
            push = self.tgt_vel[i] * self.lookahead * k_push
            push = max(-0.08, min(0.08, push))
            ti = t + push
            for _ in range(n_sub):
                acc = self.w * self.w * (ti - self.q[i]) - 2.0 * self.w * self.v[i]
                acc = max(-self.amax, min(self.amax, acc))
                v = max(-self.vmax, min(self.vmax, self.v[i] + acc * h))
                # 刹车可行速度钳位: 目标突然冻结时也零过冲
                brake = math.sqrt(2.0 * self.amax * abs(ti - self.q[i]))
                v = max(-brake, min(brake, v))
                self.v[i] = v
                self.q[i] += v * h
            out.append(self.q[i])
        return out


PAUSED, ALIGN, FOLLOW, LOST = "PAUSED", "ALIGN", "FOLLOW", "LOST"


class FollowController:
    """主从跟随状态机。所有时间由调用方传入(now, 单调钟), 便于仿真测试。"""

    def __init__(self, joint_map: JointMap, hz=100.0, max_vel=3.0, align_vel=0.5,
                 align_tol=0.03, realign_tol=0.5, track_fc=8.0, lookahead=0.04,
                 leader_stale_s=0.1, relatch_s=1.0, log=print):
        self.map = joint_map
        self.dt = 1.0 / hz
        self.max_vel, self.align_vel = max_vel, align_vel
        self.align_tol, self.realign_tol = align_tol, realign_tol
        self.lookahead = lookahead
        self.leader_stale_s, self.relatch_s = leader_stale_s, relatch_s
        self.log = log
        self.mc = MotionComp([0.0] * NJ, fc=track_fc, lookahead=0.0,
                             vmax=align_vel, dt=self.dt)
        self.state = PAUSED
        self.target = None          # 最近一次映射后的从臂目标(显示/诊断用)
        self._last_ts = None        # 最近消费的主臂样本时间戳
        self._lost_since = None
        self.err = 0.0              # 当前 max|目标 - 指令|

    # ---- 人工指令 ----
    def pause(self):
        if self.state != PAUSED:
            self._set(PAUSED, "人工暂停")

    def resume(self, q_follower_meas):
        """从从臂【实测位】开始慢速并拢。没有实测位就拒绝(不知道从哪起步 = 可能跳变)。"""
        if q_follower_meas is None:
            self.log("[follow] 拒绝恢复: 读不到从臂实测关节角")
            return False
        self._enter_align(q_follower_meas, "开始并拢")
        return True

    # ---- 每拍 ----
    def step(self, now, leader, q_follower_meas):
        """leader = (q[7], 源时间戳, age_s) 或 None。返回从臂指令 list[7] 或 None(本拍不发)。"""
        fresh = leader is not None and leader[2] <= self.leader_stale_s

        if self.state == PAUSED:
            return None

        if self.state == LOST:
            if not fresh:
                if now - self._lost_since > self.relatch_s:
                    self._set(PAUSED, f"主臂断流 >{self.relatch_s:.1f}s, 需人工恢复(回车)")
                return None
            if q_follower_meas is None:
                return None
            self._enter_align(q_follower_meas, "主臂反馈恢复, 重新并拢")

        if not fresh:
            self._lost_since = now
            self._set(LOST, "主臂反馈断流, 从臂保位")
            return None

        q_l, ts, _ = leader
        tgt = self.map(q_l)
        self.target = tgt
        if ts != self._last_ts:     # 只有新样本才更新目标(否则估速被重复样本拉向 0)
            self.mc.update_target(tgt, now=now, t_src=ts)
            self._last_ts = ts
        if not self.mc.has_target:
            return None

        self.err = max(abs(a - b) for a, b in zip(tgt, self.mc.q))
        if self.state == ALIGN:
            if self.err < self.align_tol:
                self.mc.vmax = self.max_vel
                self.mc.lookahead = self.lookahead
                self._set(FOLLOW, "并拢完成, 进入跟随")
        elif self.state == FOLLOW and self.err > self.realign_tol:
            self._to_align_speed()
            self._set(ALIGN, f"目标落差 {self.err:.2f}rad 过大, 退回慢速并拢")
        return self.mc.step(now=now)

    def resync(self, q_follower_meas, why):
        """下发卡顿等异常后调用: 从实测位重新并拢。"""
        if self.state in (ALIGN, FOLLOW) and q_follower_meas is not None:
            self._enter_align(q_follower_meas, why)

    # ---- 内部 ----
    def _to_align_speed(self):
        self.mc.vmax = self.align_vel
        self.mc.lookahead = 0.0
        self.mc.tgt_vel = [0.0] * NJ

    def _enter_align(self, q_meas, why):
        self.mc.reset(q_meas)
        self._to_align_speed()
        self._last_ts = None
        self._set(ALIGN, why)

    def _set(self, state, why):
        if state != self.state:
            self.log(f"[follow] {self.state} -> {state}  ({why})")
        self.state = state

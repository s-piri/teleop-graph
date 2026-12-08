"""7 轴 Nero 主从遥操 + Wuji 灵巧手 —— 单机单进程入口。

  主臂 Nero(零力拖动) ──CAN──┐
                              ├─ 本进程: 读主臂关节角 → 映射/限位 → 慢速并拢 → 运动补偿跟随 ──CAN──> 从臂 Nero
  Wuji 手套 ──wuji_sdk────────┘          手套 21 点 → 重定向 20 DOF ──USB──> Wuji 灵巧手(装在从臂法兰)

用法:
  python teleop.py                 # 按 config.json 启动, 启动后处于 PAUSED, 回车开始
  python teleop.py --no-hand       # 只跑臂
  python teleop.py --hand-only     # 只跑手套→灵巧手(不连臂)
  python teleop.py --mock          # 无硬件自检(假臂/假手套/假手)

运行中:  回车 = 暂停/恢复    e/d + 回车 = 使能/失能    q + 回车 = 退出    Ctrl-C = 退出
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path

from arm import make_arm
from motion import ALIGN, FOLLOW, PAUSED, FollowController, JointMap

_THIS_DIR = Path(__file__).resolve().parent


def fmt(q):
    return "[" + " ".join(f"{v:+.2f}" for v in q) + "]"


class ArmLoop(threading.Thread):
    """100Hz 跟随环: 读主臂 → 状态机 → 下发从臂。键盘指令经队列在本线程内执行(无竞态)。"""

    def __init__(self, leader, follower, ctl: FollowController, hz, cmd_mode, follow_err_tol,
                 speed_percent=100):
        super().__init__(name="arm-loop", daemon=True)
        self.leader, self.follower, self.ctl = leader, follower, ctl
        self.period = 1.0 / hz
        self.cmd_mode = cmd_mode
        self.follow_err_tol = follow_err_tol
        self.requests = queue.Queue()
        self._stop_evt = threading.Event()
        self.ticks = 0
        self.lead_age = float("inf")
        self.lag = 0.0                  # max|指令 - 从臂实测|
        self.lead_q = self.tgt_q = self.meas_q = None   # 最近一拍读数(面板显示用)
        self.cmd_q = None               # 这一拍下发给从臂的关节角(没在跟随时为 None; 示教录制用)
        self._meas_lost_since = None
        self._lag_since = None
        self.speed_percent = speed_percent
        self.busy = None                # 正在执行的阻塞操作("使能中"/"失能中"), 面板显示用
        self.enable_done = threading.Event()

    def toggle(self):
        self.requests.put("toggle")

    def request(self, kind):
        """kind: 'toggle' | 'enable' | 'disable'。在跟随线程内串行执行。"""
        if kind == "enable":
            self.enable_done.clear()
        self.requests.put(kind)

    def _do_enable(self):
        """从臂: (必要时退出主臂模式后)使能保位;  主臂: 使能并切零力拖动。"""
        self.busy = "使能中"
        try:
            print("[follower] 使能中(臂会在当前位置上力保位)...", flush=True)
            self.follower.prepare_follower()
            self.follower.set_speed_percent(self.speed_percent)
            print("[leader] 使能并切零力拖动 —— 请扶住主臂...", flush=True)
            self.leader.enter_leader_mode()
            print("[arm] 使能完成: 从臂保位, 主臂可拖动", flush=True)
        except Exception as e:
            print(f"❌ 使能失败: {type(e).__name__}: {e}", flush=True)
        finally:
            self.busy = None
            self.enable_done.set()

    def _do_disable(self):
        """先停跟随, 再断从臂使能(从臂会下落)。主臂不动它: 拖动模式下固件不接受失能。"""
        self.busy = "失能中"
        try:
            self.ctl.pause()
            ok = self.follower.disable()
            print("[follower] 已失能(关节不出力)" if ok
                  else "[follower] ⚠ 失能指令已发, 但未确认到失能状态", flush=True)
        except Exception as e:
            print(f"❌ 失能失败: {type(e).__name__}: {e}", flush=True)
        finally:
            self.busy = None

    def stop(self):
        self._stop_evt.set()

    def run(self):
        ctl = self.ctl
        next_tick = time.monotonic()
        while not self._stop_evt.is_set():
            now = time.monotonic()
            lead = self.leader.read()
            meas = self.follower.read_measured()
            self.lead_age = lead[2] if lead else float("inf")
            self.lead_q = lead[0] if lead else None
            self.tgt_q = ctl.map(lead[0]) if lead else None
            self.meas_q = meas

            blocked = False
            while not self.requests.empty():
                kind = self.requests.get_nowait()
                if kind == "enable":
                    self._do_enable()
                    blocked = True
                elif kind == "disable":
                    self._do_disable()
                    blocked = True
                elif ctl.state == PAUSED:
                    if not self.follower.is_enabled():
                        print("[follow] 拒绝开始: 从臂未使能, 请先使能", flush=True)
                    elif lead is None or lead[2] > ctl.leader_stale_s:
                        print("[follow] 拒绝恢复: 主臂没有新鲜反馈", flush=True)
                    else:
                        ctl.resume(meas)
                else:
                    ctl.pause()

            if blocked:             # 使能/失能是阻塞操作: 本拍读数已过期, 重新来
                next_tick = time.monotonic()
                continue

            cmd = ctl.step(now, lead, meas)
            self.cmd_q = cmd
            if cmd is not None:
                t0 = time.monotonic()
                try:
                    self.follower.command(cmd, self.cmd_mode)
                except Exception as e:
                    print(f"[arm] 下发错误: {type(e).__name__}: {e}", flush=True)
                took = time.monotonic() - t0
                if took > 0.1:
                    ctl.resync(self.follower.read_measured(),
                               f"CAN 下发卡顿 {took * 1000:.0f}ms, 从实测位重新并拢")
                self._watch_follower(now, cmd, meas)
            else:
                self._meas_lost_since = self._lag_since = None

            self.ticks += 1
            next_tick += self.period
            dt = next_tick - time.monotonic()
            if dt > 0:
                time.sleep(dt)
            else:
                next_tick = time.monotonic()

    def _watch_follower(self, now, cmd, meas):
        """从臂看护: 反馈失联 1s, 或实测位持续 0.5s 跟不上指令(未使能/被卡住/碰撞) → 暂停。"""
        if meas is None:
            self._meas_lost_since = self._meas_lost_since or now
            if now - self._meas_lost_since > 1.0:
                print("[follow] ⚠ 从臂反馈失联 >1s", flush=True)
                self.ctl.pause()
            return
        self._meas_lost_since = None
        self.lag = max(abs(a - b) for a, b in zip(cmd, meas))
        if self.lag > self.follow_err_tol:
            self._lag_since = self._lag_since or now
            if now - self._lag_since > 0.5:
                print(f"[follow] ⚠ 从臂实测位落后指令 {self.lag:.2f}rad 持续 0.5s"
                      f"(未使能/被卡住/碰撞?)", flush=True)
                self.ctl.pause()
        else:
            self._lag_since = None


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description="Nero 主从遥操 + Wuji 灵巧手")
    ap.add_argument("--config", default=str(_THIS_DIR / "config.json"))
    ap.add_argument("--mock", action="store_true", help="无硬件自检(假臂/假手套/假手)")
    ap.add_argument("--no-hand", action="store_true", help="不起手部管线")
    ap.add_argument("--hand-only", action="store_true", help="只跑手套→灵巧手, 不连臂")
    ap.add_argument("--auto-start", action="store_true", help="启动后不等回车, 直接开始并拢")
    ap.add_argument("--no-enable", action="store_true",
                    help="启动时只连接不使能; 之后用 e / d 指令(面板的使能/失能按钮)控制")
    ap.add_argument("--stdin-control", action="store_true",
                    help="stdin 不是终端时也读指令行(网页面板经管道控制用)")
    ap.add_argument("--status-json", action="store_true",
                    help="每 0.2s 向 stdout 打一行 '@@STATUS {json}'(网页面板用), 不打人读状态行")
    ap.add_argument("--duration", type=float, default=0.0, help="运行 N 秒后自动退出(自检用)")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    acfg, hcfg = cfg["arm"], cfg["hand"]
    use_arm = not args.hand_only
    use_hand = hcfg.get("enabled", True) and not args.no_hand

    leader = follower = loop = None
    hand_loop, hand_cleanup = None, (lambda: None)
    paused_for_hand = threading.Event()      # hand-only 模式下回车暂停手
    exit_code = 0

    try:
        # ---------------- 臂 ----------------
        if use_arm:
            jmap = JointMap(acfg.get("joint_sign"), acfg.get("joint_offset"),
                            margin=acfg.get("limit_margin", 0.03))
            ctl = FollowController(
                jmap, hz=acfg["hz"], max_vel=acfg["max_joint_vel"],
                align_vel=acfg["align_vel"], align_tol=acfg["align_tol"],
                realign_tol=acfg["realign_tol"], track_fc=acfg["track_fc"],
                lookahead=acfg["lookahead"],
                log=lambda s: print(s, flush=True))
            follower = make_arm(acfg["follower_channel"], "follower", acfg["firmware"], args.mock)
            leader = make_arm(acfg["leader_channel"], "leader", acfg["firmware"], args.mock)

            loop = ArmLoop(leader, follower, ctl, acfg["hz"], acfg.get("follower_cmd", "j"),
                           acfg.get("follow_err_tol", 0.6), acfg.get("speed_percent", 100))
            loop.start()

            if args.no_enable:
                print("已连接, 未使能。e+回车=使能, d+回车=失能。", flush=True)
            else:
                loop.request("enable")
                loop.enable_done.wait(timeout=30.0)
                # 等两臂都有新鲜反馈
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if loop.lead_q is not None and loop.lead_age < 0.2 and loop.meas_q is not None:
                        break
                    time.sleep(0.05)
                lead_q, meas = loop.lead_q, loop.meas_q
                if lead_q is None or loop.lead_age >= 0.2:
                    raise RuntimeError("主臂没有关节角反馈: 检查主臂 CAN 通道/上电/是否进入了拖动模式")
                if meas is None:
                    raise RuntimeError("从臂没有关节角反馈: 检查从臂 CAN 通道/上电")
                tgt = jmap(lead_q)
                gap = max(abs(a - b) for a, b in zip(tgt, meas))
                print(f"  主臂      {fmt(lead_q)}")
                print(f"  从臂目标  {fmt(tgt)}")
                print(f"  从臂实测  {fmt(meas)}")
                print(f"  最大落差 {gap:.2f} rad → 并拢约需 {gap / acfg['align_vel']:.1f}s "
                      f"(限速 {acfg['align_vel']} rad/s)", flush=True)

        # ---------------- 手 ----------------
        if use_hand:
            from hand import start_hand
            if use_arm:
                active = lambda: loop.ctl.state != PAUSED
            else:
                active = lambda: not paused_for_hand.is_set()
            hand_loop, hand_cleanup = start_hand(hcfg, active, mock=args.mock)

        # ---------------- 键盘 ----------------
        quit_evt = threading.Event()

        def toggle():
            if loop is not None:
                loop.toggle()
            elif paused_for_hand.is_set():
                paused_for_hand.clear()
            else:
                paused_for_hand.set()

        rec = {"log": None, "last": None}

        def rec_stop():
            if rec["log"] is not None:
                rec["last"], rec["log"] = rec["log"].stop(), None
                print("@@REC " + json.dumps(rec["last"]), flush=True)

        def rec_start(path):
            from episode import StateLogger
            rec_stop()
            try:
                rec["log"] = StateLogger(path, loop, follower, hand_loop)
                rec["log"].start()
                print(f"[示教] 开始记录状态 → {path}", flush=True)
            except OSError as e:
                print(f"[示教] ❌ 写不了 {path}: {e}", flush=True)

        def keyboard():
            for line in sys.stdin:
                if line.startswith("rec "):          # 面板: 开始记一条示教(路径区分大小写, 不能走下面的 lower)
                    rec_start(line[4:].strip())
                    continue
                if line.strip() == "recstop":
                    rec_stop()
                    continue
                word = line.strip().lower()
                if word in ("q", "quit", "exit"):
                    quit_evt.set()
                    return
                if word in ("e", "enable", "d", "disable"):
                    if loop is not None:
                        loop.request("enable" if word[0] == "e" else "disable")
                    continue
                toggle()

        if sys.stdin and (sys.stdin.isatty() or args.stdin_control):
            threading.Thread(target=keyboard, name="keyboard", daemon=True).start()
        if args.auto_start and loop is not None:
            loop.toggle()
        elif loop is not None:
            print("\n就绪(PAUSED)。确认从臂并拢路径上无障碍后按【回车】开始; "
                  "运行中回车=暂停/恢复, q+回车=退出。", flush=True)

        # ---------------- 状态行 ----------------
        t_start = time.monotonic()
        last_ticks, hz, n = 0, 0, 0
        while not quit_evt.is_set():
            time.sleep(0.2)
            n += 1
            if loop is not None and not loop.is_alive():
                raise RuntimeError("臂跟随线程异常退出")
            if n % 5 == 0 and loop is not None:
                hz, last_ticks = loop.ticks - last_ticks, loop.ticks
            if args.status_json:
                st = {"t": time.time(), "rec": None if rec["log"] is None else rec["log"].rows}
                if loop is not None:
                    age = loop.lead_age
                    st["arm"] = {
                        "state": loop.ctl.state, "hz": hz,
                        "enabled": follower.is_enabled(), "busy": loop.busy,
                        "lead_age_ms": None if age == float("inf") else round(age * 1000, 1),
                        "err": round(loop.ctl.err, 4), "lag": round(loop.lag, 4),
                        "leader": loop.lead_q, "target": loop.tgt_q, "follower": loop.meas_q,
                        "align_vel": acfg["align_vel"],
                    }
                if hand_loop is not None:
                    st["hand_temp"] = None if getattr(hand_loop, "temps", None) is None else hand_loop.temps.snapshot()
                    st["hand"] = {"side": hand_loop.side, "status": hand_loop.status(),
                                  "frames": hand_loop.frames,
                                  "paused": bool(loop is None and paused_for_hand.is_set())}
                print("@@STATUS " + json.dumps(st), flush=True)
            elif n % 5 == 0:
                parts = []
                if loop is not None:
                    st = loop.ctl.state
                    parts.append(f"臂 {st:<6} 环 {hz:3d}Hz 主臂反馈 {loop.lead_age * 1000:4.0f}ms")
                    if st in (ALIGN, FOLLOW):
                        parts.append(f"目标差 {loop.ctl.err:.3f} 跟随差 {loop.lag:.3f} rad")
                if hand_loop is not None:
                    parts.append(f"手 {hand_loop.status()} ({hand_loop.frames} 帧)")
                print("  " + " | ".join(parts), flush=True)
            if args.duration and time.monotonic() - t_start >= args.duration:
                break
    except KeyboardInterrupt:
        print("\n收到 Ctrl-C, 停止中…", flush=True)
    except (ValueError, OSError, RuntimeError, TimeoutError) as e:
        print(f"\n❌ {type(e).__name__}: {e}", flush=True)
        if "does not exist" in str(e) or "Network is down" in str(e):
            print("   CAN 接口没拉起: 先运行  bash tools/can_up.sh", flush=True)
        exit_code = 1
    finally:
        try:
            rec_stop()
        except NameError:                 # 还没走到键盘那一步就出错了
            pass
        if loop is not None:
            loop.stop()
            loop.join(timeout=1.0)
        hand_cleanup()
        if leader is not None:
            if acfg.get("leader_exit", "stay") == "normal":
                leader.exit_to_normal()
                print("[leader] 已切回普通模式(保位)", flush=True)
            else:
                print("[leader] 保持零力拖动模式(未断使能, 不会掉臂)", flush=True)
            leader.close()
        if follower is not None:
            print("[follower] 保持使能、停在最后位置" if follower.is_enabled()
                  else "[follower] 未使能", flush=True)
            follower.close()
        print("已停止。", flush=True)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

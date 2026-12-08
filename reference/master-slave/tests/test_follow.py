"""FollowController / JointMap 的离线仿真测试(无硬件)。  python tests/test_follow.py"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from motion import ALIGN, FOLLOW, LOST, PAUSED, FollowController, JointMap, NERO_JOINT_LIMITS  # noqa: E402

DT = 0.01
HOME = [0.0, 0.3, 0.0, 1.0, 0.0, 0.0, 0.0]


def make(**kw):
    logs = []
    ctl = FollowController(JointMap(), hz=100, log=logs.append, **kw)
    return ctl, logs


def run(ctl, leader_fn, t0, secs, meas, stale_fn=lambda t: False):
    """跑 secs 秒; 返回 [(t, cmd)]。从臂实测位用上一拍指令近似。"""
    out, t, last_ts = [], t0, None
    for _ in range(int(secs / DT)):
        if stale_fn(t):
            lead = (leader_fn(last_ts), last_ts, t - last_ts) if last_ts else None
        else:
            last_ts = t
            lead = (leader_fn(t), t, 0.0)
        cmd = ctl.step(t, lead, meas[0])
        if cmd is not None:
            meas[0] = list(cmd)
            out.append((t, list(cmd)))
        t += DT
    return out, t


def max_step(cmds):
    return max(max(abs(a - b) for a, b in zip(c1, c0))
               for (_, c0), (_, c1) in zip(cmds, cmds[1:]))


def test_paused_sends_nothing():
    ctl, _ = make()
    cmds, _ = run(ctl, lambda t: HOME, 0.0, 0.5, [[0.0] * 7])
    assert ctl.state == PAUSED and not cmds


def test_align_is_slow_then_follows():
    ctl, _ = make(align_vel=0.5, max_vel=3.0)
    meas = [[0.0] * 7]                       # 从臂在零位, 主臂在 HOME: 落差 1.0 rad
    assert ctl.resume(meas[0])
    cmds, t = run(ctl, lambda t: HOME, 0.0, 4.0, meas)
    assert cmds[0][1] != HOME                # 第一拍不跳到目标
    assert max(abs(v) for v in cmds[0][1]) < 0.01
    assert max_step(cmds) <= 0.5 * DT * 2 + 1e-9     # 限速 0.5 rad/s(子步上限 2*dt)
    assert ctl.state == FOLLOW
    assert max(abs(a - b) for a, b in zip(cmds[-1][1], HOME)) < 0.01
    # 并拢 1.0 rad @0.5rad/s ≈ 2s, 不会更快
    t_done = next(tt for tt, c in cmds if abs(c[3] - 1.0) < 0.03)
    assert t_done > 1.8, t_done


def test_follow_tracks_moving_leader():
    ctl, _ = make()
    meas = [list(HOME)]
    ctl.resume(meas[0])
    leader = lambda t: [0.5 * math.sin(2 * math.pi * 0.5 * t)] + HOME[1:]   # 峰值 1.57 rad/s
    cmds, _ = run(ctl, leader, 0.0, 6.0, meas)
    assert ctl.state == FOLLOW
    err = max(abs(c[0] - leader(t)[0]) for t, c in cmds if t > 2.0)
    assert err < 0.03, err                    # 前推抵消跟踪滞后


def test_glitch_and_jump_fall_back_to_align():
    ctl, logs = make()
    meas = [list(HOME)]
    ctl.resume(meas[0])
    _, t = run(ctl, lambda t: HOME, 0.0, 0.5, meas)
    assert ctl.state == FOLLOW
    jumped = [1.5] + HOME[1:]                 # 主臂读数突跳 1.5 rad
    cmds, _ = run(ctl, lambda t: jumped, t, 1.0, meas)
    assert ctl.state == ALIGN                 # 还没并拢完(1.5rad @0.5rad/s 要 3s)
    assert max_step(cmds) <= 3.0 * DT * 2 + 1e-9      # 任何一拍都不超 vmax
    assert cmds[-1][1][0] < 0.6               # 1s 内只走了 ~0.5 rad
    assert any("退回慢速并拢" in s for s in logs)


def test_leader_stale_short_auto_realign():
    ctl, _ = make()
    meas = [list(HOME)]
    ctl.resume(meas[0])
    _, t = run(ctl, lambda t: HOME, 0.0, 0.5, meas)
    t_end = t + 0.5
    cmds, t = run(ctl, lambda t: HOME, t, 0.5, meas, stale_fn=lambda tt: True)
    assert ctl.state == LOST and not cmds         # 断流期间不发指令
    run(ctl, lambda t: HOME, t_end, 0.5, meas)
    assert ctl.state == FOLLOW


def test_leader_stale_long_requires_manual_resume():
    ctl, _ = make()
    meas = [list(HOME)]
    ctl.resume(meas[0])
    _, t = run(ctl, lambda t: HOME, 0.0, 0.5, meas)
    _, t = run(ctl, lambda t: HOME, t, 2.0, meas, stale_fn=lambda tt: True)
    assert ctl.state == PAUSED
    cmds, _ = run(ctl, lambda t: HOME, t, 0.5, meas)
    assert ctl.state == PAUSED and not cmds


def test_resume_refused_without_follower_feedback():
    ctl, _ = make()
    assert not ctl.resume(None)
    assert ctl.state == PAUSED


def test_joint_map_clamps_and_mirrors():
    m = JointMap(margin=0.03)
    out = m([9.0, -9.0, 0, 0, 0, 0, 0])
    assert out[0] == NERO_JOINT_LIMITS[0][1] - 0.03
    assert out[1] == NERO_JOINT_LIMITS[1][0] + 0.03
    m2 = JointMap(sign=[-1, 1, 1, 1, 1, 1, 1], offset=[0.1, 0, 0, 0, 0, 0, 0])
    assert abs(m2([0.5, 0, 0, 0, 0, 0, 0])[0] - (-0.4)) < 1e-9


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} passed")

"""挂重物实验: 记录从臂 7 个关节的力矩, 看臂能不能称出手上的重量。

  python tools/arm_weigh.py record                   # 按打乱的顺序提示挂重物, 每次记 5 秒
  python tools/arm_weigh.py record --masses 0,100,200,300,500 --blocks 5
  python tools/arm_weigh.py fit [runs/weigh_...]     # 算误差(默认最新一段)
  python tools/arm_weigh.py log --hours 3            # 录手指标定时在旁边一直记臂力矩(50 ms 一行), 事后和秤读数对照

只监听 CAN(SocketCAN 原始套接字), 不发任何帧、不使能、不动臂, 可以和面板同时开。
臂要已经上力保位(面板里"使能"之后), 记录期间人不要碰臂和重物。
力矩 = 高速反馈帧 0x251-0x257 里的电流 × SDK 里的系数, 是驱动估算的关节侧力矩, 不是力矩传感器。

算法: 每一组(block)里都有 0 g, 组内减去自己的 0 g, 抵消臂自重和慢漂移;
Δτ ≈ 每克力矩 × 重量, 用其他组标定"每克力矩", 再估这一组的重量(留一组验证, 标定数据不参与评估)。
"""
from __future__ import annotations

import argparse
import json
import random
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# 与 third_party/pyAgxArm .../nero/default/feedback/arm_feedback_high_spd.py 一致: 力矩 = 系数 × 电流 / 减速系数
SLOPE = np.array([1.6540046234412886, 1.6549424877215086, 2.101634469945503, 2.0986548798072384,
                  2.6357843505164102, 2.6357843505164102, 2.6357843505164102])
GEAR = np.array([0.35, 0.35, 0.5, 0.5, 1.5, 1.5, 1.61])
VEL_MAX = 0.005          # rad/s, 平均速度比这大就不算静止(单帧速度有 ±0.04 的毛刺, 不能用最大值判断)
Q_DRIFT = 0.003          # rad, 记录期间关节角的变化超过这个也不算静止
POSE_MAX = 0.02          # rad, 一组里关节角相差超过这个 → 臂动过, 这次不能用
PASS_MAE_G, PASS_HYST_G = 100.0, 50.0      # 事先定的合格线


def decode(can_id, data):
    """高速反馈帧 → (关节 0-6, 速度 rad/s, 电流 A, 位置 rad); 不是这种帧返回 None。"""
    if not 0x251 <= can_id <= 0x257 or len(data) != 8:
        return None
    vel, cur, pos = struct.unpack(">hhi", data)
    return can_id - 0x251, vel * 1e-3, cur * 1e-3, pos * 1e-3


def listen(channel, secs):
    """听 secs 秒, 返回每个关节的 [(t, vel, cur, pos)]。只收不发。"""
    s = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    s.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                 b"".join(struct.pack("=II", i, 0x7FF) for i in range(0x251, 0x258)))
    s.bind((channel,))
    s.settimeout(0.5)
    out, t0 = [[] for _ in range(7)], time.monotonic()
    try:
        while time.monotonic() - t0 < secs:
            try:
                frame = s.recv(16)
            except socket.timeout:
                continue
            can_id, n = struct.unpack("=IB3x", frame[:8])
            d = decode(can_id & 0x7FF, frame[8:8 + n])
            if d:
                out[d[0]].append((time.monotonic(), *d[1:]))
    finally:
        s.close()
    return out


def summarise(raw):
    """7 个关节的平均力矩/角度; 反馈不全返回 None。"""
    if any(len(r) < 20 for r in raw):
        return None
    cur = np.array([np.mean([x[2] for x in r]) for r in raw])
    return {"tau": (SLOPE * cur / GEAR).tolist(),
            "tau_std": [float(SLOPE[j] / GEAR[j] * np.std([x[2] for x in raw[j]])) for j in range(7)],
            "q": [float(np.mean([x[3] for x in r])) for r in raw],
            "vel_mean": float(max(abs(np.mean([x[1] for x in r])) for r in raw)),
            "q_drift": float(max(np.ptp([x[3] for x in r]) for r in raw)),
            "frames": [len(r) for r in raw]}


def plan(masses, blocks, seed):
    rng, out = random.Random(seed), []
    for b in range(blocks):
        order = list(masses)
        rng.shuffle(order)
        out += [(b, m) for m in order]
    return out


def analyse(rows):
    """rows: [{block, mass, prev, tau, q}] → 误差。每组减自己的 0 g, 留一组做验证。"""
    rows = [r for r in rows if r.get("ok", True)]
    blocks = sorted({r["block"] for r in rows})
    zero = {b: np.mean([r["tau"] for r in rows if r["block"] == b and r["mass"] == 0], axis=0)
            for b in blocks if any(r["block"] == b and r["mass"] == 0 for r in rows)}
    use = [r for r in rows if r["block"] in zero and r["mass"] > 0]
    if len(zero) < 2 or len(use) < 4:
        raise ValueError("数据不够: 至少要两组, 每组都有 0 g 和别的重量")
    est = []
    for b in zero:
        tr = [r for r in use if r["block"] != b]
        m = np.array([r["mass"] for r in tr], float)
        D = np.array([np.array(r["tau"]) - zero[r["block"]] for r in tr])
        c = (m @ D) / (m @ m)                                  # 每克力矩(7 个关节)
        w = 1.0 / np.maximum(np.var(D - np.outer(m, c), axis=0), 1e-4)   # 残差大的关节少信
        for r in (r for r in use if r["block"] == b):
            d = np.array(r["tau"]) - zero[b]
            est.append((r["mass"], float((w * c) @ d / ((w * c) @ c)), r.get("prev")))
    e = np.array([[a, b] for a, b, _ in est])
    err = e[:, 1] - e[:, 0]
    up = {m: [x for a, x, p in est if a == m and p is not None and p < m] for m in {a for a, _, _ in est}}
    dn = {m: [x for a, x, p in est if a == m and p is not None and p > m] for m in up}
    hyst = [abs(np.mean(up[m]) - np.mean(dn[m])) for m in up if up[m] and dn[m]]
    return {"n": len(est), "mae_g": float(np.abs(err).mean()), "max_g": float(np.abs(err).max()),
            "bias_g": float(err.mean()), "hysteresis_g": float(max(hyst)) if hyst else None,
            "by_mass": {str(int(m)): {"mean": float(e[e[:, 0] == m, 1].mean()),
                                      "std": float(e[e[:, 0] == m, 1].std())} for m in sorted(set(e[:, 0]))},
            "estimates": est}


def record(a):
    masses = [float(x) for x in a.masses.replace("，", ",").split(",")]
    if 0 not in masses or len(masses) < 2 or max(masses) > a.max_mass:
        sys.exit(f"重量里要有 0, 至少两种, 最重不超过 {a.max_mass:g} g")
    if summarise(listen(a.channel, 1.0)) is None:
        sys.exit(f"{a.channel} 上没有完整的高速反馈: 臂上电了吗? CAN 拉起来了吗?")
    out = ROOT / "runs" / time.strftime("weigh_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    seed = int(time.time())
    (out / "meta.json").write_text(json.dumps(dict(vars(a), seed=seed, hang_point=a.hang), ensure_ascii=False, indent=1))
    prev, q_ref, todo = None, None, plan(masses, a.blocks, seed)
    print(f"存到 {out}\n一共 {len(todo)} 次。每次挂好、等不晃了再按回车; 输入 s 跳过, q 结束。\n")
    with open(out / "samples.jsonl", "w", encoding="utf-8") as f:
        for i, (b, m) in enumerate(todo):
            k = input(f"[{i + 1}/{len(todo)}] 第 {b + 1} 组: 现在挂 {m:g} g  → ").strip().lower()
            if k == "q":
                break
            if k == "s":
                continue
            time.sleep(a.settle)
            s = summarise(listen(a.channel, a.secs))
            if s is None:
                print("   反馈不全, 这次没记")
                continue
            q_ref = s["q"] if q_ref is None else q_ref
            dq = float(np.max(np.abs(np.array(s["q"]) - q_ref)))
            s.update(block=b, mass=m, prev=prev, dq=dq, t=time.time(), 
                     ok=s["vel_mean"] <= VEL_MAX and s["q_drift"] <= Q_DRIFT and dq <= POSE_MAX)
            f.write(json.dumps(s) + "\n")
            f.flush()
            prev = m
            print(f"   力矩 {np.round(s['tau'], 2).tolist()} N·m" + ("" if s["ok"] else
                  f"   ⚠ 臂没停稳或动过(速度 {s['vel_mean']:.3f} rad/s, 记录中漂 {s['q_drift']:.3f}, 和第一次差 {dq:.3f} rad), 不计入"))
    report(out)


def report(out):
    rows = [json.loads(x) for x in open(out / "samples.jsonl", encoding="utf-8")]
    try:
        r = analyse(rows)
    except ValueError as e:
        print(e)
        return
    (out / "result.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
    print(f"\n{out.name}: 可用 {sum(x.get('ok', True) for x in rows)}/{len(rows)} 次, 验证 {r['n']} 次")
    for m, v in r["by_mass"].items():
        print(f"  {m:>4} g → 估计 {v['mean']:6.0f} ± {v['std']:.0f} g")
    h = r["hysteresis_g"]
    print(f"平均误差 {r['mae_g']:.0f} g(合格线 {PASS_MAE_G:g}), 最大 {r['max_g']:.0f} g, "
          f"加重/减重差 {'没测到' if h is None else f'{h:.0f} g'}(合格线 {PASS_HYST_G:g})")
    print("→ 合格" if r["mae_g"] < PASS_MAE_G and h is not None and h < PASS_HYST_G else "→ 不合格或数据不够")


def log(a):
    """一直听, 每 50 ms 存一行各关节平均力矩和角度。t_mono 和 grip_bench 的 t_mono 是同一个钟。"""
    out = Path(a.out) if a.out else ROOT / "runs" / time.strftime("arm_log_%Y%m%d_%H%M%S.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    s = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    s.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                 b"".join(struct.pack("=II", i, 0x7FF) for i in range(0x251, 0x258)))
    s.bind((a.channel,))
    s.settimeout(0.5)
    end = time.monotonic() + a.hours * 3600
    print(f"记到 {out}", flush=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("t_mono,t_unix," + ",".join(f"tau{j + 1}" for j in range(7)) + "," + ",".join(f"q{j + 1}" for j in range(7)) + "\n")
        acc, t_row = [[[], []] for _ in range(7)], time.monotonic()
        while time.monotonic() < end:
            try:
                fr = s.recv(16)
            except socket.timeout:
                continue
            cid, n = struct.unpack("=IB3x", fr[:8])
            d = decode(cid & 0x7FF, fr[8:8 + n])
            if d:
                acc[d[0]][0].append(d[2])
                acc[d[0]][1].append(d[3])
            if time.monotonic() - t_row >= 0.05:
                if all(x[0] for x in acc):
                    tau = [SLOPE[j] * np.mean(acc[j][0]) / GEAR[j] for j in range(7)]
                    q = [np.mean(acc[j][1]) for j in range(7)]
                    f.write(f"{time.monotonic():.4f},{time.time():.4f}," + ",".join(f"{x:.4f}" for x in (*tau, *q)) + "\n")
                    f.flush()
                acc, t_row = [[[], []] for _ in range(7)], time.monotonic()
    s.close()


def main():
    ap = argparse.ArgumentParser(description="挂重物实验: 臂称重(只听 CAN)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--channel", default="can_follower")
    r.add_argument("--masses", default="0,100,200,300,500", help="克")
    r.add_argument("--blocks", type=int, default=5)
    r.add_argument("--secs", type=float, default=5.0)
    r.add_argument("--settle", type=float, default=3.0, help="按回车后再等几秒")
    r.add_argument("--max-mass", type=float, default=500.0)
    r.add_argument("--hang", default="手掌", help="挂在哪里(只作记录)")
    g = sub.add_parser("log")
    g.add_argument("--channel", default="can_follower")
    g.add_argument("--hours", type=float, default=3.0)
    g.add_argument("--out")
    f = sub.add_parser("fit")
    f.add_argument("run", nargs="?")
    a = ap.parse_args()
    if a.cmd == "record":
        record(a)
    elif a.cmd == "log":
        log(a)
    else:
        runs = sorted((ROOT / "runs").glob("weigh_*"))
        if not a.run and not runs:
            sys.exit("还没有录过")
        report(Path(a.run) if a.run else runs[-1])


if __name__ == "__main__":
    main()

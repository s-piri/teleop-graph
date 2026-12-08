"""把一段「effort 档位」录制整理成一张表: 第几档(A) 对应多少力, 每次相差多少。

  python tools/level_table.py                      # 最新一段档位模式的 runs/grip_*
  python tools/level_table.py runs/grip_2026..._

做法: 每次停住(auto.csv 里 state=hold 的一段)只取停稳之后的读数 —— 去掉开头 SKIP_S 秒(秤显示有延迟),
取剩下各帧读数的中位数。effort 只用来判断"到档", 这里不做 effort→力 的直线拟合。
输出: RUN/levels.json, RUN/levels.png(装了 matplotlib 才有), 并打印表格。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
G = 0.00980665
FACTORS = {"N": 1.0, "g": G, "kg": 1000 * G, "kgf": 1000 * G}
SKIP_S = 1.5          # 每次停住后, 开头这么久的读数不用
MIN_FRAMES = 5        # 一次停住至少要有这么多帧读得出, 否则这次不算


def holds(run: Path):
    """[(循环, 阶段, 档位, 开始时刻, 结束时刻, 关节偏移)]: 每次非基线的停住。"""
    out, cur = [], None
    for r in csv.DictReader(open(run / "auto.csv")):
        on = r["state"] == "hold" and r["phase"] != "baseline" and r.get("level")
        key = (int(r["cycle"]), r["phase"], float(r["level"])) if on else None
        t = float(r["t_mono"])
        if cur is not None and key == tuple(cur[:3]):
            cur[4] = t
        else:
            if cur is not None:
                out.append(tuple(cur))
            cur = None if key is None else [*key, t, t, float(r["offset"])]
    if cur is not None:
        out.append(tuple(cur))
    return out


def analyse(run: Path):
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    auto = (meta.get("effort") or {}).get("auto") or {}
    if auto.get("mode") != "effort":
        sys.exit("这段不是「effort 档位」模式录的")
    cal = meta.get("calibration") or {}
    unit, zero = cal.get("unit", "g"), float(cal.get("zero", 0))
    if unit not in FACTORS:
        sys.exit("这段录制没设仪表单位")
    finger, root = int(auto["finger"]), min(int(j) for j in auto["joints"])
    s = list(csv.DictReader(open(run / "scale.csv")))
    st = np.array([float(r["t_mono"]) for r in s])
    sv = np.array([float(r["value"]) - zero if r["value"] != "" else np.nan for r in s])
    e = list(csv.DictReader(open(run / "effort.csv")))
    et = np.array([float(r["t_mono"]) for r in e])
    ee = np.array([abs(float(r[f"eff_f{finger}j{root}"])) for r in e])

    rows = []
    for cyc, phase, level, t0, t1, off in holds(run):
        m = (st >= t0 + SKIP_S) & (st <= t1)
        v = sv[m][np.isfinite(sv[m])]
        early = sv[(st >= t0 + SKIP_S) & (st <= t0 + SKIP_S + 1.0)]
        late = sv[(st >= t1 - 1.0) & (st <= t1)]
        at_stop = ee[(et >= t0 - 0.15) & (et <= t0)]
        in_hold = ee[(et >= t0 + SKIP_S) & (et <= t1)]
        ok = len(v) >= MIN_FRAMES
        creep = (float(np.nanmedian(late) - np.nanmedian(early))
                 if ok and np.isfinite(early).any() and np.isfinite(late).any() else None)
        rows.append({"cycle": cyc, "phase": phase, "level": level, "offset_rad": round(off, 4),
                     "reading": float(np.median(v)) if ok else None, "frames": int(m.sum()), "frames_read": int(len(v)),
                     "creep": creep,
                     "effort_at_stop": float(at_stop.mean()) if len(at_stop) else None,
                     "effort_in_hold": float(in_hold.mean()) if len(in_hold) else None})

    table = []
    for phase in ("loading", "unloading"):
        for level in sorted({r["level"] for r in rows if r["phase"] == phase}):
            g = [r for r in rows if r["phase"] == phase and r["level"] == level]
            v = np.array([r["reading"] for r in g if r["reading"] is not None])
            if not len(v):
                table.append({"phase": phase, "level": level, "n": 0, "attempts": len(g)})
                continue
            sd = float(v.std(ddof=1)) if len(v) > 1 else None
            cr = [r["creep"] for r in g if r["creep"] is not None]
            table.append({"phase": phase, "level": level, "n": int(len(v)), "attempts": len(g),
                          "mean": float(v.mean()), "std": sd, "min": float(v.min()), "max": float(v.max()),
                          "mean_N": float(v.mean() * FACTORS[unit]),
                          "std_N": None if sd is None else sd * FACTORS[unit],
                          "spread_N": float((v.max() - v.min()) * FACTORS[unit]),
                          "creep_mean": float(np.mean(cr)) if cr else None,
                          "effort_in_hold": float(np.mean([r["effort_in_hold"] for r in g
                                                           if r["effort_in_hold"] is not None] or [np.nan]))})
    # 相邻两档分不分得开: 两档均值之差 对比 两档里较大的"最大−最小"
    load = [t for t in table if t["phase"] == "loading" and t["n"]]
    for a, b in zip(load, load[1:]):
        b["gap_to_lower_N"] = b["mean_N"] - a["mean_N"]
        b["separated"] = bool(b["min"] > a["max"])
    cycles = sorted({r["cycle"] for r in rows})
    return {"run": run.name, "finger": finger, "joints": auto["joints"], "trigger_joint": root, "unit": unit,
            "levels_A": auto.get("effort_levels"), "hold_s": auto.get("hold_s"), "skip_s": SKIP_S,
            "effort_limit": auto.get("effort_limit") or None, "cycles": cycles,
            "error": auto.get("error") or "", "table": table, "holds": rows}


def plot(res, path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(8, 5), dpi=110)
    styles = {"loading": ("#1f6feb", "o", "loading (stop when effort reaches level)"),
              "unloading": ("#d1242f", "s", "unloading (back to the same joint position)")}
    for phase, (color, marker, label) in styles.items():
        pts = [(r["level"], r["reading"]) for r in res["holds"] if r["phase"] == phase and r["reading"] is not None]
        if pts:
            x, y = zip(*pts)
            ax.scatter(np.array(x) + (0.012 if phase == "unloading" else -0.012), y, s=22, color=color,
                       marker=marker, alpha=0.55, label=label)
        mean = [(t["level"], t["mean"]) for t in res["table"] if t["phase"] == phase and t["n"]]
        if mean:
            ax.plot(*zip(*mean), color=color, lw=1.5)
    ax.set_xlabel(f"effort level, joint {res['trigger_joint']} (A)")
    ax.set_ylabel(f"scale reading after hold ({res['unit']})")
    ax.set_title(f"{res['run']}  finger {res['finger']}  {len(res['cycles'])} cycles")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)


def main():
    if len(sys.argv) > 1:
        run = Path(sys.argv[1])
    else:
        runs = []
        for r in sorted((ROOT / "runs").glob("grip_*")):
            try:
                if json.loads((r / "meta.json").read_text(encoding="utf-8"))["effort"]["auto"]["mode"] == "effort":
                    runs.append(r)
            except (OSError, ValueError, KeyError, TypeError):
                pass
        if not runs:
            sys.exit("runs/ 下没有「effort 档位」模式录的数据")
        run = runs[-1]
    res = analyse(run)
    if not res["holds"]:
        sys.exit("这段录制里没有一次停住(可能一开始就中止了)")
    (run / "levels.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    plot(res, run / "levels.png")
    u = res["unit"]
    print(f"{run.name}: 手指 {res['finger']}, 以 {res['trigger_joint']} 号关节 effort 判断到档, {len(res['cycles'])} 个循环")
    print(f"{'阶段':<4}{'档位A':>7}{'次数':>5}{'均值' + u:>10}{'标准差':>8}{'最小':>8}{'最大':>8}{'均值N':>8}{'最大差N':>8}")
    for t in res["table"]:
        name = "加载" if t["phase"] == "loading" else "卸载"
        if not t["n"]:
            print(f"{name:<4}{t['level']:>7g}{0:>5}   (停了 {t['attempts']} 次, 都读不出)")
            continue
        sd = "-" if t["std"] is None else f"{t['std']:.1f}"
        print(f"{name:<4}{t['level']:>7g}{t['n']:>5}{t['mean']:>10.1f}{sd:>8}{t['min']:>8.1f}{t['max']:>8.1f}"
              f"{t['mean_N']:>8.2f}{t['spread_N']:>8.2f}")


if __name__ == "__main__":
    main()

"""用"程序自动"录制的一段数据, 拟合 effort → 指尖力。

  python tools/fit_effort.py                      # 最新一段 runs/grip_*
  python tools/fit_effort.py runs/grip_2026..._
  python tools/fit_effort.py RUN --window 16,31 --finger 1 --joints 0    # 没有 auto.csv 的旧录制: 手工给加力时间段

方法(为什么不用"稳住几秒取平均"):
  这只手的关节自锁, 手指停住后电机不再出力, effort 掉回 0 而力还在。effort 只在"正在加力"时反映力。
  所以对每次加力过程, 取每个关节"到当前为止出现过的最大 |effort|"(包络), 和同一时刻的秤读数配对。
  秤的显示比实际受力晚零点几秒, 这个延迟在拟合循环上搜索得到, 再用到验证循环上。
输出: RUN/fit.json, RUN/fit.png(装了 matplotlib 才有), 并打印误差。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
G = 0.00980665
FACTORS = {"N": 1.0, "g": G, "kg": 1000 * G, "kgf": 1000 * G}


def load(run: Path):
    e = list(csv.DictReader(open(run / "effort.csv")))
    et = np.array([float(r["t_mono"]) for r in e])
    eff = np.array([[abs(float(r[f"eff_f{f}j{j}"])) for j in range(4)] for r in e for f in range(5)]).reshape(len(e), 5, 4)
    s = list(csv.DictReader(open(run / "scale.csv")))
    st = np.array([float(r["t_mono"]) for r in s])
    sv = np.array([float(r["value"]) if r["value"] != "" else np.nan for r in s])
    return et, eff, st, sv


def cycles_from_auto(run: Path):
    """[(循环号, 用途, 加力开始时刻, 加力结束时刻)]: 从开始下压到最高一级标记结束。"""
    rows = list(csv.DictReader(open(run / "auto.csv")))
    out = {}
    for r in rows:
        if r["state"] == "approach" or (r["phase"] == "loading" and r["state"] in ("ramp", "settle", "hold")):
            c = out.setdefault(int(r["cycle"]), [r["split"], float(r["t_mono"]), float(r["t_mono"])])
            c[2] = float(r["t_mono"])
    return [(k, v[0], v[1], v[2]) for k, v in sorted(out.items())]


def features(et, eff, st, sv, cyc, finger, joints, lag, zero, min_reading):
    """每个循环: X = 各关节 effort 包络(在 帧时刻-lag 处取值), y = 读数-零点。"""
    data = []
    for k, split, t0, t1 in cyc:
        m = (et >= t0) & (et <= t1)
        if m.sum() < 10:
            continue
        env = np.maximum.accumulate(eff[m][:, finger, joints], axis=0)
        f = (st >= t0 + lag) & (st <= t1) & np.isfinite(sv) & (sv - zero >= min_reading)
        if f.sum() < 3:
            continue
        X = np.stack([np.interp(st[f] - lag, et[m], env[:, i]) for i in range(len(joints))], axis=1)
        data.append((k, split, X, sv[f] - zero))
    return data


def lstsq(X, y):
    A = np.c_[X, np.ones(len(y))]
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    return coef, lambda Z: np.c_[Z, np.ones(len(Z))] @ coef


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--window", default="", help="没有 auto.csv 时: 加力时间段 '起,止'(秒, 从录制开始算)")
    ap.add_argument("--finger", type=int, default=None)
    ap.add_argument("--joints", default="")
    ap.add_argument("--min-reading", type=float, default=30.0, help="读数小于这个的帧不参与(接触瞬间不可靠)")
    args = ap.parse_args()
    if args.run:
        run = Path(args.run)
    else:
        runs = [r for r in sorted((ROOT / "runs").glob("grip_*")) if (r / "auto.csv").exists()]
        if not runs:
            sys.exit("runs/ 下没有「程序自动」录的数据")
        run = runs[-1]
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    cal = meta.get("calibration") or {}
    unit, zero = cal.get("unit", "g"), float(cal.get("zero", 0))
    if unit not in FACTORS:
        sys.exit("这段录制没设仪表单位")
    k_n = FACTORS[unit]
    auto = (meta.get("effort") or {}).get("auto") or {}
    finger = args.finger if args.finger is not None else int(auto.get("finger", 1))
    joints = [int(x) for x in args.joints.split(",")] if args.joints else list(auto.get("joints") or [auto.get("joint", 0)])
    et, eff, st, sv = load(run)
    if (run / "auto.csv").exists() and not args.window:
        cyc = cycles_from_auto(run)
    elif args.window:
        a, b = (float(x) for x in args.window.split(","))
        cyc = [(1, "fit", et[0] + a, et[0] + b)]
    else:
        sys.exit("这段不是「程序自动」录的: 用 --window 起,止 指定加力时间段")
    if not any(c[1] == "fit" for c in cyc):
        sys.exit("没有用于拟合的循环")

    def fit_at(lag):
        d = features(et, eff, st, sv, cyc, finger, joints, lag, zero, args.min_reading)
        fit = [x for x in d if x[1] == "fit"]
        if not fit:
            return None
        Xs, y = np.vstack([x[2] for x in fit]).sum(axis=1, keepdims=True), np.concatenate([x[3] for x in fit])
        _, pred = lstsq(Xs, y)
        return rmse(pred(Xs), y), d

    best = min(((fit_at(l), l) for l in np.arange(0.0, 1.21, 0.05)), key=lambda r: np.inf if r[0] is None else r[0][0])
    if best[0] is None:
        sys.exit("加力过程里没有足够的有效读数")
    (_, data), lag = best
    fit = [x for x in data if x[1] == "fit"]
    val = [x for x in data if x[1] == "validation"]
    Xf, yf = np.vstack([x[2] for x in fit]), np.concatenate([x[3] for x in fit])
    models = {"sum": lambda X: X.sum(axis=1, keepdims=True)}
    if len(joints) > 1:
        models["per_joint"] = lambda X: X
    result = {"run": run.name, "finger": finger, "joints": joints, "unit": unit, "display_lag_s": round(float(lag), 2),
              "cycles_fit": [x[0] for x in fit], "cycles_validation": [x[0] for x in val],
              "samples_fit": int(len(yf)), "reading_range": [float(yf.min()), float(yf.max())],
              "effort_limit": ((meta.get("effort") or {}).get("limits") or {}).get("joint_effort_limit", [[None] * 4] * 5)[finger],
              "method": "peak |effort| so far during each loading ramp vs. scale reading", "models": {}}
    print(f"{run.name}: 手指 {finger} 关节 {joints}, 拟合循环 {result['cycles_fit']}, 验证循环 {result['cycles_validation']}")
    print(f"  秤显示延迟(搜索得到) {lag:.2f} 秒; 拟合样本 {len(yf)} 帧, 读数 {yf.min():.0f} ~ {yf.max():.0f} {unit}")
    # 相关性: 每个出力关节的 effort 包络、以及它们的和, 与读数的相关系数(只用拟合循环)
    corr = {f"j{jn}": float(np.corrcoef(Xf[:, i], yf)[0, 1]) if Xf[:, i].std() > 0 else 0.0
            for i, jn in enumerate(joints)}
    corr["sum"] = float(np.corrcoef(Xf.sum(axis=1), yf)[0, 1])
    result["pearson_r"] = corr
    print("  相关系数 r: " + ", ".join(f"{k} {v:+.3f}" for k, v in corr.items()))
    preds = {}
    for name, tf in models.items():
        coef, pred = lstsq(tf(Xf), yf)
        preds[name] = (coef, pred, tf)
        r_fit = rmse(pred(tf(Xf)), yf)
        per = [(x[0], rmse(pred(tf(x[2])), x[3])) for x in val]
        r_val = rmse(np.concatenate([pred(tf(x[2])) for x in val]), np.concatenate([x[3] for x in val])) if val else None
        r2 = 1 - float(np.sum((pred(tf(Xf)) - yf) ** 2) / np.sum((yf - yf.mean()) ** 2))
        result["models"][name] = {"coef_per_A": [float(c) for c in coef[:-1]], "intercept": float(coef[-1]),
                                  "unit": unit, "r2_fit": r2, "rmse_fit": r_fit, "rmse_validation": r_val,
                                  "rmse_fit_N": r_fit * k_n, "rmse_validation_N": None if r_val is None else r_val * k_n}
        terms = " + ".join(f"{c:.0f}×E{j}" for c, j in zip(coef[:-1], joints if name == "per_joint" else ["和"]))
        print(f"  [{'各关节 effort 之和' if name == 'sum' else '各关节分别加权'}]  读数 ≈ {terms} {coef[-1]:+.0f}  ({unit}, E 单位 A)  R² {r2:.3f}")
        print(f"      拟合误差 {r_fit:.1f} {unit} = {r_fit * k_n:.3f} N"
              + (f";  独立验证误差 {r_val:.1f} {unit} = {r_val * k_n:.3f} N  (各循环: "
                 + ", ".join(f"#{k} {v:.1f}" for k, v in per) + ")" if val else ";  没有验证循环"))
    best = min(result["models"], key=lambda n: result["models"][n]["rmse_validation"]
               if result["models"][n]["rmse_validation"] is not None else result["models"][n]["rmse_fit"])
    result["best_model"] = best
    (run / "fit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        coef, pred, tf = preds[best]
        fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(9, 11), gridspec_kw={"height_ratios": [1, 1, 1.5]})
        t0 = et[0]
        ok = np.isfinite(sv)
        # 1) 时间曲线: 秤测到的力 vs 用 effort 算出来的力
        a1.plot(st[ok] - t0, (sv[ok] - zero) * k_n, color="#1f4e79", lw=1.4, label="measured force (scale)")
        first = True
        for k, split, t_a, t_b in cyc:
            m = (et >= t_a) & (et <= t_b)
            if m.sum() < 10:
                continue
            env = np.maximum.accumulate(eff[m][:, finger, joints], axis=0)
            a1.plot(et[m] - t0 + lag, np.clip(pred(tf(env)), 0, None) * k_n, color="#d1495b", lw=1.2,
                    ls="-" if split == "fit" else "--", label="predicted from effort (dashed = validation)" if first else None)
            first = False
        a1.set_ylabel("force (N)")
        a1.set_title(f"{run.name}  finger {finger} joints {joints}   display lag {lag:.2f} s", fontsize=10)
        a1.set_ylim(top=a1.get_ylim()[1] * 1.22)
        a1.legend(fontsize=8, loc="upper center", ncol=2)
        a1.grid(alpha=0.3)
        # 2) 时间曲线: 各关节原始 |effort|
        colors = ["#1f4e79", "#e09f3e", "#2a9d8f", "#9b5de5"]
        for i, jn in enumerate(joints):
            a2.plot(et - t0, eff[:, finger, jn], lw=0.6, color=colors[i % 4], label=f"|effort| joint {jn}")
        a2.plot(et - t0, eff.reshape(len(et), -1).sum(axis=1), lw=0.6, color="#999999", label="whole-hand sum")
        a2.set_ylabel("effort (A)")
        a2.set_xlabel("time (s)")
        a2.set_ylim(top=a2.get_ylim()[1] * 1.2)
        a2.legend(fontsize=8, loc="upper center", ncol=4)
        a2.grid(alpha=0.3)
        # 3) 散点: 用 effort 算出的力 vs 秤测到的力
        hi = 0.0
        for k, split, X, y in data:
            p_ = pred(tf(X)) * k_n
            a3.scatter(p_, y * k_n, s=12, alpha=0.7, marker="o" if split == "fit" else "x",
                       color="#1f4e79" if split == "fit" else "#d1495b",
                       label=("fit cycles" if split == "fit" else f"validation cycle {k}") if split != "fit" or k == fit[0][0] else None)
            hi = max(hi, float(p_.max()), float(y.max() * k_n))
        a3.plot([0, hi], [0, hi], "k-", lw=0.8, label="perfect agreement")
        mdl = result["models"][best]
        a3.set_xlabel("force predicted from effort (N)")
        a3.set_ylabel("force measured by scale (N)")
        a3.set_title(f"R² {mdl['r2_fit']:.3f}   fit RMSE {mdl['rmse_fit_N']:.3f} N"
                     + ("" if mdl["rmse_validation_N"] is None else f"   validation RMSE {mdl['rmse_validation_N']:.3f} N"),
                     fontsize=10)
        a3.legend(fontsize=8, loc="upper left")
        a3.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(run / "fit.png", dpi=110)
        plt.close(fig)
        print(f"  图: {run / 'fit.png'}")
    except ImportError:
        print("  (没装 matplotlib, 不出图)")
    print(f"  结果: {run / 'fit.json'}")


if __name__ == "__main__":
    main()

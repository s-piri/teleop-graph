"""Static force calibration annotations; no device access or motion commands."""
import csv
import json
import math
import statistics
from pathlib import Path

JOINTS = [f"f{f}j{j}" for f in range(5) for j in range(4)]
# 每段至少要有这么多帧读得出读数。之前是"有效率 >= 0.8", 但 LCD 换数瞬间的叠影帧会被主动丢掉(约 1/3),
# 读数稳定的段有效率也只有 0.5-0.8; ocr_ratio 仍照常写进 segments.csv 供查看。
MIN_VALID_FRAMES = 30
FACTORS = {"N": 1.0, "g": 0.00980665, "kg": 9.80665, "kgf": 9.80665}


def finite(value):
    try:
        return math.isfinite(float(value))
    except (ValueError, TypeError):
        return False


def settings(data):
    data = data or {}
    unit = data.get("unit", "unknown")
    if unit not in (*FACTORS, "unknown"):
        raise ValueError("请选择 N、g、kg 或 kgf")
    result = {"unit": unit}
    for key, default in (("zero", 0), ("force_range_n", 0.5), ("position_range_rad", 0.03)):
        value = data.get(key, default)
        if not finite(value) or (key != "zero" and float(value) <= 0):
            raise ValueError("零点和稳定阈值必须是有效数值，阈值必须大于零")
        result[key] = float(value)
    for key in ("pose", "contact"):
        result[key] = str(data.get(key, "")).strip()[:160]
    for key in ("hand_pitch_deg", "hand_roll_deg"):     # 手背的俯仰/侧倾, 只作记录; 没量就是 None
        value = data.get(key)
        if value in (None, ""):
            result[key] = None
        elif finite(value) and abs(float(value)) <= 90:
            result[key] = float(value)
        else:
            raise ValueError("俯仰角和侧倾角要填 -90 到 90 之间的数，没量就留空")
    result.update(min_duration_s=2.0, min_valid_frames=MIN_VALID_FRAMES, min_feedback_ratio=0.9,
                  max_feedback_age_s=0.1, effort_definition="filtered current-space actuation, not measured current",
                  timing_note="Host timestamps do not compensate display refresh or effort filter delay.")
    return result


def force_n(value, config):
    if not finite(value) or config["unit"] not in FACTORS:
        return None
    return (float(value) - config["zero"]) * FACTORS[config["unit"]]


class Segments:
    def __init__(self, out, config, offset):
        self.out, self.config, self.offset = Path(out), settings(config), offset
        self.active, self.rows, self.results = None, [], []
        (self.out / "calibration.json").write_text(json.dumps(self.config, ensure_ascii=False, indent=2), encoding="utf-8")

    def event(self, data, t):
        action = data.get("action")
        if action == "start":
            if self.active:
                raise ValueError("已有稳定段正在记录，请先结束")
            if self.config["unit"] == "unknown":
                raise ValueError("尚未设置测力单位，下次录制前请选择")
            phase = data.get("phase", "loading")
            if phase not in ("baseline", "loading", "unloading"):
                raise ValueError("未知加载阶段")
            cycle = str(data.get("cycle", "")).strip()
            if not cycle or len(cycle) > 40:
                raise ValueError("请填写循环编号（最多 40 字）")
            split = data.get("split", "fit")
            if split not in ("fit", "validation"):
                raise ValueError("未知数据用途")
            if any(r["cycle"] == cycle and r["split"] != split for r in self.results):
                raise ValueError("同一循环不能同时用于拟合和独立验证，请更换循环编号")
            self.active = dict(id=len(self.results) + 1, cycle=cycle, phase=phase, split=split,
                               t_start=t, t_start_unix=t + self.offset)
            self.rows = []
        elif action == "end":
            if not self.active:
                raise ValueError("当前没有正在记录的稳定段")
            self.finish(t)
        else:
            raise ValueError("未知标记操作")
        with (self.out / "markers.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(data, t_mono=t, t_unix=t + self.offset), ensure_ascii=False) + "\n")

    def sample(self, t, value, feedback):
        if self.active and t >= self.active["t_start"]:
            # feedback is one immutable (read_time, effort, positions) snapshot.
            valid = feedback is not None and abs(t - feedback[0]) <= self.config["max_feedback_age_s"]
            if valid:
                valid = (len(feedback[1]) == 20 and len(feedback[2]) == 20
                         and all(finite(v) for v in (*feedback[1], *feedback[2])))
            self.rows.append((t, force_n(value, self.config), feedback if valid else None))

    def finish(self, t, incomplete=False):
        if not self.active:
            return
        result = dict(self.active, t_end=t, duration_s=t - self.active["t_start"],
                      pose=self.config["pose"], contact=self.config["contact"],
                      hand_pitch_deg=self.config["hand_pitch_deg"], hand_roll_deg=self.config["hand_roll_deg"])
        # A frame captured after the end marker must not enter the segment.
        rows = [r for r in self.rows if r[0] <= t]
        forces = [r[1] for r in rows if r[1] is not None]
        paired = [r for r in rows if r[1] is not None and r[2] is not None]
        result.update(frames=len(rows), valid_force_frames=len(forces), paired_frames=len(paired),
                      ocr_ratio=len(forces) / len(rows) if rows else 0,
                      feedback_ratio=len(paired) / len(forces) if forces else 0,
                      force_mean_n=statistics.mean(forces) if forces else None,
                      force_std_n=statistics.pstdev(forces) if forces else None,
                      force_range_n=max(forces) - min(forces) if forces else None,
                      paired_force_mean_n=statistics.mean(r[1] for r in paired) if paired else None)
        ranges = []
        for j, name in enumerate(JOINTS):
            eff = [float(r[2][1][j]) for r in paired]
            pos = [float(r[2][2][j]) for r in paired]
            result[f"eff_{name}"] = statistics.mean(eff) if eff else None
            result[f"pos_{name}"] = statistics.mean(pos) if pos else None
            if pos:
                ranges.append(max(pos) - min(pos))
        result["position_max_range_rad"] = max(ranges) if ranges else None
        reasons = []
        if incomplete:
            reasons.append("录制结束前未手动结束稳定段")
        if result["duration_s"] < self.config["min_duration_s"]:
            reasons.append("稳定段不足2秒")
        if len(forces) < self.config["min_valid_frames"]:
            reasons.append("有效读数不足")
        times = [self.active["t_start"]] + [r[0] for r in rows] + [t]
        if max(b - a for a, b in zip(times, times[1:])) > 0.3:
            reasons.append("采样存在超过0.3秒的空缺")
        if result["feedback_ratio"] < self.config["min_feedback_ratio"]:
            reasons.append("缺少同步且完整的手反馈")
        if forces and result["force_range_n"] > self.config["force_range_n"]:
            reasons.append("力读数波动超阈值")
        if ranges and max(ranges) > self.config["position_range_rad"]:
            reasons.append("关节角变化超阈值")
        if not self.config["pose"] or not self.config["contact"]:
            reasons.append("缺少姿态或接触方向说明")
        result.update(quality="review" if reasons else "candidate", reasons="；".join(reasons))
        self.results.append(result)
        with (self.out / "segments.csv").open("a", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(result))
            if f.tell() == 0:
                w.writeheader()
            w.writerow(result)
        self.active, self.rows = None, []

    def state(self):
        return {"active": self.active, "count": len(self.results),
                "candidates": sum(r["quality"] == "candidate" for r in self.results),
                "recent": [{k: r[k] for k in ("id", "cycle", "phase", "split", "quality", "reasons",
                            "force_mean_n", "duration_s")} for r in self.results[-5:]]}

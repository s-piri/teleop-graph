"""主从遥操网页面板(只用标准库)。

  python server.py                 # http://127.0.0.1:8800
  python server.py --host 0.0.0.0  # 局域网可访问(⚠ 任何能访问的人都能启停机械臂)

面板把 teleop.py 当子进程管理: 启动/停止、经 stdin 发 开始/暂停、解析它的
'@@STATUS {json}' 行显示状态, 其余输出进日志窗。面板自身不碰 CAN / 不碰机械臂。
"""
from __future__ import annotations

import argparse
import collections
import json
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from calibration import settings
from i18n import Msg, en, with_en

_HOME_LOCK = threading.Lock()

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
MODES = {"all": [], "arm": ["--no-hand"], "hand": ["--hand-only"]}
HAND_BUSY = Msg("机械臂程序正在占用灵巧手: 先在第 2 步点「停止并退出」",
                "The arm program is using the hand: click \"Stop and exit\" in step 2 first")
NO_CAMS = Msg("config.json 里没有 cameras 配置", "There is no cameras section in config.json")


class Runner:
    """teleop.py 子进程 + 最新状态 + 日志环。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.mode = None
        self.mock = False
        self.status = None
        self.status_t = 0.0
        self.exit_code = None
        self.log = collections.deque(maxlen=400)
        self.log_seq = 0
        self.rec_done = None         # teleop 停止记一条示教时打的 '@@REC {json}'
        self.done = None             # 子进程收尾时打的 '@@DONE {json}'(台架录制的结果摘要)
        self.stop_timeout = 3.0

    def _add_log(self, line: str):
        with self.lock:
            self.log_seq += 1
            self.log.append((self.log_seq, time.strftime("%H:%M:%S"), line))

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, mode: str, mock: bool):
        if mode not in MODES:
            return False, Msg(f"未知模式 {mode}", f"Unknown mode {mode}")
        if self.running():
            return False, Msg("已在运行", "Already running")
        cmd = [sys.executable, "-u", str(ROOT / "teleop.py"),
               "--stdin-control", "--status-json", *MODES[mode]]
        if mock:
            cmd.append("--mock")
        self.mode, self.mock = mode, mock
        if not mock and mode != "arm":
            TEMP.release()
        return self._spawn(cmd)

    def _spawn(self, cmd):
        self.status, self.exit_code, self.done = None, None, None
        self._add_log(f"▶ 启动: {Path(cmd[2]).name} {' '.join(cmd[3:])}")
        self.proc = subprocess.Popen(
            cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1)
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()
        return True, Msg("已启动", "Started")

    def _pump(self, proc):
        for line in proc.stdout:
            line = line.rstrip("\n")
            if line.startswith("@@REC "):
                try:
                    self.rec_done = json.loads(line[6:])
                except ValueError:
                    pass
            elif line.startswith("@@DONE "):
                try:
                    self.done = json.loads(line[7:])
                except ValueError:
                    pass
            elif line.startswith("@@STATUS "):
                try:
                    self.status = json.loads(line[9:])
                    self.status_t = time.time()
                except ValueError:
                    pass
            elif line.strip():
                self._add_log(line)
        code = proc.wait()
        if proc is self.proc:
            self.exit_code = code
            self.status = None
        self._add_log(f"■ 进程已退出 (exit={code})")

    def send(self, text: str):
        if not self.running():
            return False, Msg("未运行", "Not running")
        try:
            self.proc.stdin.write(text)
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            return False, Msg(f"发送失败: {e}", f"Send failed: {e}")
        return True, "ok"

    def stop(self):
        """先让 teleop 自己收尾(q), 3s 不退再 terminate。从臂由固件保位。"""
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return True, Msg("未运行", "Not running")
        self.send("q\n")
        try:
            proc.wait(timeout=self.stop_timeout)
        except subprocess.TimeoutExpired:
            self._add_log(f"⚠ {self.stop_timeout:.0f}s 未退出, 强制结束")
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        return True, Msg("已停止", "Stopped")

    def snapshot(self, since: int):
        with self.lock:
            logs = [{"seq": s, "t": t, "line": ln} for s, t, ln in self.log if s > since]
        fresh = self.status is not None and time.time() - self.status_t < 1.5
        return {
            "running": self.running(), "mode": self.mode, "mock": self.mock,
            "exit_code": self.exit_code,
            "status": self.status if fresh else None,
            "status_stale": self.status is not None and not fresh,
            "log": logs,
        }


def can_state():
    """读 can_leader / can_follower 的 operstate(无需 root)。"""
    acfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))["arm"]
    out = []
    for role in ("leader", "follower"):
        name = acfg[f"{role}_channel"]
        p = Path("/sys/class/net") / name / "operstate"
        try:
            state = p.read_text().strip()
        except OSError:
            state = "missing"
        out.append({"role": role, "name": name, "up": state in ("up", "unknown"), "state": state})
    return out


def can_up(password: str):
    """跑 tools/can_up.sh。密码只经 stdin 传给 sudo, 不落盘不进日志。"""
    script = str(ROOT / "tools" / "can_up.sh")
    try:
        if password:
            r = subprocess.run(["sudo", "-S", "-p", "", "bash", script],
                               input=password + "\n", capture_output=True, text=True, timeout=30)
        else:
            r = subprocess.run(["sudo", "-n", "bash", script],
                               capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return False, Msg("can_up.sh 超时", "can_up.sh timed out")
    text = (r.stdout + r.stderr).strip()
    if r.returncode != 0 and ("password" in text.lower() or "密码" in text):
        return False, Msg("需要 sudo 密码(或密码不对)", "sudo password required (or it was wrong)")
    return r.returncode == 0, text[-800:]


RUNNER = Runner()


class TempMonitor:
    """手空闲时(没有机械臂程序、没有录制)用一个只读子进程盯关节温度; 别的程序要用手时先让开。"""

    def __init__(self):
        self.proc, self.last, self.last_t, self.blocked_until = None, None, 0.0, 0.0
        threading.Thread(target=self._loop, daemon=True).start()

    def _busy(self):
        return RUNNER.running() or BENCH.running() or _HOME_LOCK.locked() or time.monotonic() < self.blocked_until

    def _loop(self):
        time.sleep(2.0)
        while True:
            try:
                if self._busy():
                    self._kill()
                elif self.proc is None or self.proc.poll() is not None:
                    self.proc = subprocess.Popen([sys.executable, "-u", str(ROOT / "tools" / "hand_monitor.py")],
                                                 cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                                 text=True, bufsize=1)
                    threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()
                    self.blocked_until = time.monotonic() + 8.0      # 连不上(手没接)时别狂重试
            except Exception:
                pass
            time.sleep(1.0)

    def _pump(self, proc):
        for line in proc.stdout:
            if line.startswith("@@TEMP "):
                try:
                    self.last, self.last_t = json.loads(line[7:]), time.monotonic()
                    self.blocked_until = 0.0
                except ValueError:
                    pass

    def _kill(self):
        p, self.proc = self.proc, None
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()

    def release(self):
        """别的程序马上要连手: 立刻让开, 并在几秒内不抢。"""
        self.blocked_until = time.monotonic() + 6.0
        self._kill()
        time.sleep(0.3)

    def lend(self, seconds):
        """借出灵巧手给面板以外的程序(tools/grip_demo.py): 这么久之内不连手、不读温度。seconds<=0 = 收回。"""
        self.blocked_until = time.monotonic() + max(0.0, min(1800.0, float(seconds)))
        self._kill()
        time.sleep(0.3)

    def state(self):
        src = None
        if BENCH.running() and BENCH.status and BENCH.status.get("hand_temp"):
            src = dict(BENCH.status["hand_temp"], source=Msg("录制中", "recording"))
        elif RUNNER.running() and RUNNER.status and RUNNER.status.get("hand_temp"):
            src = dict(RUNNER.status["hand_temp"], source=Msg("机械臂程序", "arm program"))
        elif self.last is not None and time.monotonic() - self.last_t < 10:
            src = dict(self.last, age=round(time.monotonic() - self.last_t, 1), source=Msg("空闲", "idle"))
        return src


# ------------------------------ 握力台架 ----------------------------------
class Bench(Runner):
    """tools/grip_bench.py 子进程。日志并进主日志窗。"""

    def __init__(self):
        super().__init__()
        self.stop_timeout = 60.0         # 收尾要写 merged.csv、把排队的截图写完
        self.snap = None                 # 最近一次标定用的 ZED 左眼画面(BGR)
        self.snap_mode = None            # 拍它时用的档位
        self.snap_lock = threading.Lock()

    def _add_log(self, line: str):
        RUNNER._add_log("[台架] " + line)

    def start_record(self, drive: str, duration: float, calibration=None, auto=None):
        if self.running():
            return False, Msg("已在录制", "Already recording")
        try:
            calibration = settings(calibration)
        except (ValueError, TypeError) as exc:
            return False, str(exc)
        if drive not in ("glove", "hold", "auto", "none"):
            return False, Msg(f"未知模式 {drive}", f"Unknown mode {drive}")
        if drive == "auto":
            from autopress import config as auto_config
            try:
                auto = auto_config(auto)
            except (ValueError, TypeError) as exc:
                return False, Msg(f"自动参数不对: {exc}", f"Invalid automatic parameters: {exc}")
            if calibration["unit"] == "unknown":
                return False, Msg("程序自动录制要先选仪表单位", "Automatic recording needs the scale unit selected first")
            if not self.state().get("trained"):
                return False, Msg("程序自动录制要先训练识别（B 区）", "Automatic recording needs digit recognition trained first (section B)")
        if drive != "none" and RUNNER.running():
            return False, Msg("机械臂程序正在占用灵巧手: 先在第 2 步点「停止并退出」, 或选「不连手」",
                              "The arm program is using the hand: click \"Stop and exit\" in step 2 first, or choose \"No hand\"")
        if _gb().ROI_FILE.exists() is False:
            return False, Msg("还没标定秤的显示屏位置", "The scale display hasn't been located yet (section A)")
        if DEMO.active():
            return False, Msg("正在录示教(三路相机被占用): 先停止示教录制", "A demo is recording (the cameras are in use): stop the demo recording first")
        if HUB and HUB.running():
            HUB.stop()                   # ZED 同一时间只能被一个程序打开
            RUNNER._add_log("[台架] 已自动关闭摄像头预览(ZED 让给录制)")
        cmd = [sys.executable, "-u", str(ROOT / "tools" / "grip_bench.py"),
               "--stdin-control", "--status-json"]
        cmd += ["--no-hand"] if drive == "none" else ["--drive", drive]
        cmd += ["--calibration-json", json.dumps(calibration, ensure_ascii=False)]
        if drive == "auto":
            cmd += ["--auto-json", json.dumps(auto)]
        if duration and duration > 0:
            cmd += ["--duration", str(float(duration))]
        self.mode = drive
        if drive != "none":
            TEMP.release()
        return self._spawn(cmd)

    def snapshot_zed(self, mode="2k15"):
        """按录制用的分辨率拍一张 ZED 左眼画面, 供网页上点四个角; 已有 ROI 时顺带识别一次。"""
        if self.running():
            return {"ok": False, "msg": Msg("正在录制, 不能拍标定画面", "Recording in progress — can't take a calibration snapshot")}
        if DEMO.active():
            return {"ok": False, "msg": Msg("正在录示教, 不能拍标定画面", "A demo is recording — can't take a calibration snapshot")}
        with self.snap_lock:
            gb = _gb()
            was_on = bool(HUB and HUB.running())
            if was_on:
                HUB.stop()
            try:
                if mode not in gb.MODES:
                    return {"ok": False, "msg": Msg(f"未知档位 {mode}", f"Unknown mode {mode}")}
                cap = gb.open_zed(CAM_CFG["global"]["device"], *gb.MODES[mode])
                try:
                    img = None
                    for _ in range(25):                  # 等自动曝光稳定
                        got = gb.read_frame(cap)
                        if got is not None:
                            img = got[1]
                finally:
                    cap.release()
            except Exception as e:
                return {"ok": False, "msg": str(e)}
            finally:
                if was_on:
                    HUB.start()
            if img is None:
                return {"ok": False, "msg": Msg("ZED 没有出图", "The ZED returned no image")}
            self.snap, self.snap_mode = img, mode
        return {"ok": True, "msg": "ok", **self.read_roi()}

    def read_roi(self):
        """用已保存的 ROI 在最近一张画面上识别。"""
        gb = _gb()
        out = {"w": None, "h": None, "corners": None, "text": None, "value": None,
               "mode": self.snap_mode, "roi_mode": None, "digits": 0, "decimals": 0}
        if self.snap is not None:
            out["h"], out["w"] = self.snap.shape[:2]
        roi = gb.load_roi()
        if roi is not None:
            out.update(roi_mode=roi["mode"], digits=roi["digits"], decimals=roi["decimals"])
            if self.snap is not None and roi["mode"] == self.snap_mode:   # 换了档位, 旧角点不适用
                out["corners"] = roi["corners"]
                _, out["text"], out["value"] = gb.read_scale(self.snap, roi)
        return out

    def save_roi(self, corners, digits=0, decimals=0):
        gb = _gb()
        try:
            pts = [(float(x), float(y)) for x, y in corners]
        except (TypeError, ValueError):
            return {"ok": False, "msg": Msg("角点格式不对", "Invalid corner format")}
        if len(pts) != 4:
            return {"ok": False, "msg": Msg("需要正好 4 个角点", "Exactly 4 corners are needed")}
        if self.snap is None:
            return {"ok": False, "msg": Msg("先拍一张 ZED 画面", "Take a ZED snapshot first")}
        try:
            digits, decimals = max(0, int(digits or 0)), max(0, int(decimals or 0))
        except (TypeError, ValueError):
            return {"ok": False, "msg": Msg("位数要填整数", "Digit counts must be whole numbers")}
        gb.ROI_FILE.write_text(json.dumps({"corners": pts, "mode": self.snap_mode,
                                           "digits": digits, "decimals": decimals}))
        return {"ok": True, "msg": Msg("已保存", "Saved"), **self.read_roi()}

    def jpeg(self, which):
        import cv2
        if self.snap is None:
            return None
        img = self.snap
        if which == "roi":
            gb = _gb()
            roi = gb.load_roi()
            if roi is None or roi["mode"] != self.snap_mode:
                return None
            img = gb.warp(img, roi["corners"], out_h=120)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes() if ok else None

    def state(self):
        fresh = self.status is not None and time.time() - self.status_t < 1.5
        roi_file = ROOT / "grip_bench_roi.json"
        trained = None
        if roi_file.exists():
            try:
                r = json.loads(roi_file.read_text())
                if r.get("layout"):
                    trained = {"cells": len(r["layout"]["cells"]), "from": r.get("layout_from")}
            except ValueError:
                pass
        return {"running": self.running(), "drive": self.mode, "exit_code": self.exit_code,
                "status": self.status if fresh else None, "done": self.done,
                "roi_set": roi_file.exists(), "trained": trained,
                "has_run": any((ROOT / "runs").glob("grip_*")) if (ROOT / "runs").exists() else False}

    def hand_home(self):
        """让手慢慢全张开。手被机械臂程序或录制占用时不做。"""
        if self.running():
            return False, Msg("正在录制, 不能回 home", "Recording in progress — can't home the hand")
        if RUNNER.running():
            return False, HAND_BUSY
        if not _HOME_LOCK.acquire(blocking=False):
            return False, Msg("正在回 home, 请稍等", "Already homing — please wait")
        try:
            TEMP.release()
            r = subprocess.run([sys.executable, "-u", str(ROOT / "tools" / "hand_home.py")],
                               capture_output=True, text=True, timeout=30, cwd=str(ROOT))
            lines = [x for x in (r.stdout + r.stderr).splitlines() if x.strip()]
            for x in lines:
                if "[info]" not in x:
                    RUNNER._add_log("[回home] " + x)
            return r.returncode == 0, (lines[-1] if lines else Msg(f"退出码 {r.returncode}", f"exit code {r.returncode}"))
        except subprocess.TimeoutExpired:
            return False, Msg("回 home 超时", "Homing timed out")
        finally:
            _HOME_LOCK.release()

    def review(self):
        """人工复核: 对最近一段「程序自动」录制画 effort–力 曲线并拟合, 同时出一张读数核对图。"""
        if self.running():
            return {"ok": False, "msg": Msg("正在录制, 录完再复核", "Recording in progress — review after it finishes")}
        runs = [r for r in sorted((ROOT / "runs").glob("grip_*")) if (r / "auto.csv").exists()]
        if not runs:
            return {"ok": False, "msg": Msg("还没有「程序自动」录的数据(手套带动的录制没有加力过程记录, 画不了)",
                                         "No \"Automatic\" recording yet (glove-driven recordings have no loading record, so they can't be plotted)")}
        run = runs[-1]
        for f in ("fit.json", "fit.png", "levels.json", "levels.png"):
            (run / f).unlink(missing_ok=True)
        try:
            mode = json.loads((run / "meta.json").read_text(encoding="utf-8"))["effort"]["auto"]["mode"]
        except (OSError, ValueError, KeyError, TypeError):
            mode = "ramp"
        out = []
        for tool in (("level_table.py" if mode == "effort" else "fit_effort.py"), "ocr_eval.py"):
            try:
                r = subprocess.run([sys.executable, str(ROOT / "tools" / tool), str(run)],
                                   capture_output=True, text=True, timeout=180, cwd=str(ROOT))
            except subprocess.TimeoutExpired:
                return {"ok": False, "msg": Msg(f"{tool} 超时", f"{tool} timed out")}
            out.append((r.stdout + r.stderr).strip())
            if tool != "ocr_eval.py" and not (run / ("levels.json" if mode == "effort" else "fit.json")).exists():
                tail = (out[-1].splitlines() or ["未知错误"])[-1]
                return {"ok": False, "msg": Msg("画不出来: " + tail, "Couldn't plot: " + tail)}
        self.review_run = run
        if mode == "effort":
            lv = json.loads((run / "levels.json").read_text(encoding="utf-8"))
            load = [t for t in lv["table"] if t["phase"] == "loading" and t["n"]]
            few = [t for t in lv["table"] if t["n"] < 3]
            mixed = [t for t in load if t.get("separated") is False]
            if lv["error"]:
                verdict = Msg("这段录制中途中止了(" + lv["error"] + "), 表里只有中止前的数据",
                              "This recording was aborted partway (" + lv["error"] + "); the table only has data from before the abort")
            elif few:
                verdict = Msg("有的档不足 3 次有效读数, 重复性还下不了结论",
                              "Some levels have fewer than 3 valid readings — too few to judge repeatability")
            elif mixed:
                verdict = Msg("相邻档的读数有重叠(" + "、".join(f"{t['level']:g} A" for t in mixed) + " 和它下面一档分不开)",
                              "Adjacent levels overlap (" + ", ".join(f"{t['level']:g} A" for t in mixed)
                              + " can't be separated from the level below)")
            else:
                verdict = Msg("各档读数互不重叠: effort 档位能区分出不同的力, 每档的重复性看「最大差」一列",
                              "No two levels overlap: the effort levels produce distinguishable forces; "
                              "see the \"Max spread\" column for each level's repeatability")
            return {"ok": True, "kind": "levels", "msg": verdict, "run": run.name, "levels": lv,
                    "has_png": (run / "levels.png").exists(),
                    "has_ocr": (run / "ocr_review" / "distinct.jpg").exists(), "log": out[0]}
        fit = json.loads((run / "fit.json").read_text(encoding="utf-8"))
        m = fit["models"][fit["best_model"]]
        span = fit["reading_range"][1] - fit["reading_range"][0]
        err = m["rmse_validation"] if m["rmse_validation"] is not None else m["rmse_fit"]
        if not fit["cycles_validation"]:
            verdict = Msg("没有验证循环, 只能看拟合本身", "No validation cycles — only the fit itself can be judged")
        elif m["r2_fit"] >= 0.95 and err <= 0.08 * span:
            verdict = Msg("相关性好: effort 能解释力的变化, 验证循环也对得上", "Good correlation: effort explains the force changes, and the validation cycles agree")
        elif m["r2_fit"] >= 0.8:
            verdict = Msg("相关但误差偏大: 看下面的图, 注意验证循环(叉)是否整体偏离", "Correlated but the error is large: check the plots below, especially whether the validation cycles (crosses) are offset as a whole")
        else:
            verdict = Msg("相关性差: 这段数据不适合用来拟合, 先看读数核对图有没有读错", "Poor correlation: this data isn't suitable for fitting — check the reading-check sheet for misreads first")
        return {"ok": True, "msg": verdict, "run": run.name, "fit": fit, "best": m,
                "has_png": (run / "fit.png").exists(),
                "has_ocr": (run / "ocr_review" / "distinct.jpg").exists(), "log": out[0]}

    def hand_jog(self, finger, joint, delta):
        """让一个关节小幅动一下, 用来确认运动方向。"""
        if self.running():
            return {"ok": False, "msg": Msg("正在录制, 不能试动", "Recording in progress — can't jog")}
        if RUNNER.running():
            return {"ok": False, "msg": HAND_BUSY}
        if not _HOME_LOCK.acquire(blocking=False):
            return {"ok": False, "msg": Msg("手正在动, 请稍等", "The hand is moving — please wait")}
        try:
            TEMP.release()
            r = subprocess.run([sys.executable, "-u", str(ROOT / "tools" / "hand_jog.py"), "--finger", str(int(finger)),
                                "--joint", str(int(joint)), "--delta", str(float(delta))],
                               capture_output=True, text=True, timeout=30, cwd=str(ROOT))
            lines = [x for x in (r.stdout + r.stderr).splitlines() if x.strip()]
            for x in lines:
                if x.startswith("@@JOG "):
                    j = json.loads(x[6:])
                    RUNNER._add_log(f"[试动] 手指 {j['finger']} 关节 {j['joint']}: {j['from']} → {j['to']} rad")
                    return {"ok": True, "jog": j, "msg": Msg(
                        f"关节角 {j['from']} → {j['to']} rad（限位 {j['lower']} ~ {j['upper']}）" + ("，已到限位附近" if j["clipped"] else ""),
                        f"Joint angle {j['from']} → {j['to']} rad (limits {j['lower']} to {j['upper']})" + (", near the limit" if j["clipped"] else ""))}
            return {"ok": False, "msg": (lines[-1] if lines else Msg(f"退出码 {r.returncode}", f"exit code {r.returncode}"))}
        except (subprocess.TimeoutExpired, ValueError, TypeError) as e:
            return {"ok": False, "msg": Msg(f"试动失败: {type(e).__name__}", f"Jog failed: {type(e).__name__}")}
        finally:
            _HOME_LOCK.release()

    def hand_pose(self, action, seconds=15):
        """capture: 手套带动几秒后定住并保存姿态; goto: 回到保存的姿态。"""
        if action not in ("capture", "goto"):
            return {"ok": False, "msg": Msg("未知操作", "Unknown action")}
        if self.running():
            return {"ok": False, "msg": Msg("正在录制, 不能摆姿态", "Recording in progress — can't set a pose")}
        if RUNNER.running():
            return {"ok": False, "msg": HAND_BUSY}
        if not _HOME_LOCK.acquire(blocking=False):
            return {"ok": False, "msg": Msg("手正在动, 请稍等", "The hand is moving — please wait")}
        try:
            seconds = min(60.0, max(5.0, float(seconds or 15)))
            TEMP.release()
            cmd = [sys.executable, "-u", str(ROOT / "tools" / "hand_pose.py"), action]
            r = subprocess.run(cmd + (["--seconds", str(seconds)] if action == "capture" else []),
                               capture_output=True, text=True, timeout=seconds + 40, cwd=str(ROOT))
            lines = [x for x in (r.stdout + r.stderr).splitlines() if x.strip()]
            for x in lines:
                if x.startswith("@@POSE "):
                    p = json.loads(x[7:])
                    rows = "；".join(f"{n} " + " ".join(f"{v:.2f}" for v in q)
                                    for n, q in zip(("拇指", "食指", "中指", "无名指", "小指"), p["position"]))
                    rows_en = "; ".join(f"{n} " + " ".join(f"{v:.2f}" for v in q)
                                        for n, q in zip(("thumb", "index", "middle", "ring", "little"), p["position"]))
                    if action == "capture":
                        msg = Msg(f"姿态已保存（rad，指根/侧摆/第一指节/指尖）：{rows}", f"Pose saved (rad; base/side/mid/tip): {rows_en}")
                    elif r.returncode == 0:
                        msg = Msg(f"已回到 {p['saved']} 保存的姿态（最大偏差 {p['max_error']:.2f} rad）",
                              f"Back at the pose saved {p['saved']} (max deviation {p['max_error']:.2f} rad)")
                    else:
                        msg = Msg(f"没有完全到位（最大还差 {p['max_error']:.2f} rad）：手指被东西挡住，或有关节故障",
                              f"Didn't fully reach the pose (still up to {p['max_error']:.2f} rad off): a finger is blocked, or a joint has a fault")
                    RUNNER._add_log(f"[姿态] {msg}")
                    return {"ok": r.returncode == 0, "msg": msg, "pose": p}
            return {"ok": False, "msg": next((x for x in reversed(lines) if "❌" in x),
                                             lines[-1] if lines else Msg(f"退出码 {r.returncode}", f"exit code {r.returncode}"))}
        except (subprocess.TimeoutExpired, ValueError, TypeError) as e:
            return {"ok": False, "msg": Msg(f"摆姿态失败: {type(e).__name__}", f"Setting the pose failed: {type(e).__name__}")}
        finally:
            _HOME_LOCK.release()

    def train(self):
        """用最新一段录制训练识别(学版面), 写进标定文件。"""
        if self.running():
            return False, Msg("正在录制, 等录完再训练", "Recording in progress — train after it finishes")
        _gb()                                    # 确保 tools/ 在 sys.path 上
        import ocr_train
        run = ocr_train.latest_run()
        if run is None:
            return False, Msg("还没有录制: 先用当前的标定框「不连手」录一段(30 秒以上, 读数多变化)",
                              "No recording yet: first record with \"No hand\" using the current box (30 s or more, with the reading changing a lot)")
        ok, msg, _ = ocr_train.train(run)
        RUNNER._add_log(f"[台架] 训练识别({run.name}): {msg}")
        return ok, msg


_GB = None


def _gb():
    """懒加载 tools/grip_bench.py(它会 import cv2)。"""
    global _GB
    if _GB is None:
        sys.path.insert(0, str(ROOT / "tools"))
        import grip_bench
        _GB = grip_bench
    return _GB


CAM_CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8")).get("cameras") or {}
BENCH = Bench()


def _make_hub():
    from cameras import CameraHub
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8")).get("cameras")
    return CameraHub(cfg) if cfg else None


HUB = _make_hub()
TEMP = TempMonitor()


class Demo:
    """示教录制: 三路相机录像(本进程) + 臂/手/手套状态(teleop 子进程写 state.csv), 存到 runs/demo_*/。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.dir, self.task, self.t0, self.started_unix = None, "", 0.0, 0.0
        self.last = None                 # 上一条的摘要
        self.note = ""

    def active(self):
        return self.dir is not None

    def start(self, task):
        task = str(task or "").strip()[:80]
        with self.lock:
            if self.dir is not None:
                return False, Msg("已经在录", "Already recording")
            if BENCH.running():
                return False, Msg("握力台架正在录制, 先停掉", "The grip bench is recording — stop it first")
            if not RUNNER.running():
                return False, Msg("遥操作没在运行: 先在第 2 步启动(示教数据要同时记臂和手)",
                                  "Teleop isn't running: start it in step 2 first (a demo records the arm and hand together)")
            if HUB is None:
                return False, NO_CAMS
            if not HUB.running():
                ok, msg = HUB.start()
                if not ok:
                    return False, msg
            deadline = time.monotonic() + 6.0        # 等每一路都出画面再开始, 免得视频开头缺帧
            while time.monotonic() < deadline:
                st = HUB.state()
                if all(c.get("ok") for c in st.get("cams", [])):
                    break
                time.sleep(0.2)
            else:
                bad = [c for c in HUB.state().get("cams", []) if not c.get("ok")]
                return False, Msg("有相机没出画面, 没开始录: " + "；".join(f"{c['label']}：{c.get('error') or '没有画面'}" for c in bad),
                                  "Some cameras have no image, recording not started: "
                                  + "; ".join(f"{c.get('label_en', c['label'])}: {en(c.get('error') or 'no image')}" for c in bad))
            out = ROOT / "runs" / time.strftime("demo_%Y%m%d_%H%M%S")
            out.mkdir(parents=True, exist_ok=False)
            RUNNER.rec_done = None
            ok, msg = RUNNER.send(f"rec {out}\n")
            if ok:
                ok, msg = HUB.record_start(out)
            if not ok:
                RUNNER.send("recstop\n")
                shutil.rmtree(out, ignore_errors=True)
                return False, msg
            self.dir, self.task, self.t0, self.started_unix, self.note = out, task, time.monotonic(), time.time(), ""
            RUNNER._add_log(f"[示教] 开始录制 → {out.name}" + (f"（{task}）" if task else ""))
            threading.Thread(target=self._watch, args=(out,), daemon=True).start()
        return True, Msg("开始录制", "Recording started")

    def _watch(self, out):
        """teleop 中途退出就自动收尾, 不留一个只有画面的半截录制在跑。"""
        while self.dir == out:
            if not RUNNER.running():
                self.stop(Msg("遥操作中途退出, 录制已自动停止", "Teleop exited mid-recording; the recording was stopped automatically"))
                return
            time.sleep(0.5)

    def stop(self, note=""):
        with self.lock:
            out = self.dir
            if out is None:
                return False, Msg("没有在录", "Not recording")
            dur = time.monotonic() - self.t0
            cams = HUB.record_stop()
            RUNNER.send("recstop\n")              # teleop 已退出时发不出去也没关系: 它退出前自己会收尾并报 @@REC
            deadline = time.monotonic() + 3.0
            while RUNNER.rec_done is None and time.monotonic() < deadline:
                time.sleep(0.05)
            state = RUNNER.rec_done
            cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
            arm = ((RUNNER.status or {}).get("arm") or {})
            meta = {"task": self.task, "started_unix": self.started_unix, "duration_s": round(dur, 2),
                    "note": note, "teleop_mode": RUNNER.mode, "arm_state_at_stop": arm.get("state"),
                    "cameras": [dict(c, label=cfg["cameras"].get(c["name"], {}).get("label", c["name"])) for c in cams],
                    "state": state or {"rows": None, "note": "teleop 已退出, state.csv 可能不完整"},
                    "clock": "所有 t_mono 是本机 CLOCK_MONOTONIC(帧: V4L2 采集时刻; state: 写这一行的时刻); t_unix = t_mono + 偏移",
                    "format": "见 episode.py 顶部说明", "config": {k: cfg.get(k) for k in ("arm", "hand", "cameras")}}
            (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
            size = sum(f.stat().st_size for f in out.iterdir() if f.is_file())
            self.last = {"name": out.name, "task": self.task, "duration_s": round(dur, 1), "note": note,
                         "cameras": [dict(c, label_en=cfg["cameras"].get(c["name"], {}).get("label_en") or c["label"])
                                     for c in meta["cameras"]],
                         "state_rows": (state or {}).get("rows"),
                         "state_hz": (state or {}).get("hz"), "size_mb": round(size / 1e6, 1)}
            self.dir, self.note = None, note
            RUNNER._add_log(f"[示教] 录完 {out.name}: {dur:.1f} 秒, "
                            + "，".join(f"{c['label']} {c['frames']} 帧" for c in meta["cameras"])
                            + f", 状态 {(state or {}).get('rows')} 行" + (f"; {note}" if note else ""))
        return True, Msg("已保存 " + out.name, "Saved " + out.name)

    def discard(self, name):
        """删除刚录完的那一条(只能删 last, 名字要对得上, 防止误删)。"""
        with self.lock:
            if self.dir is not None:
                return False, Msg("正在录, 先停止", "Recording in progress — stop it first")
            if not self.last or self.last["name"] != name or not name.startswith("demo_"):
                return False, Msg("只能删除刚录完的这一条", "Only the recording that just finished can be deleted")
            shutil.rmtree(ROOT / "runs" / name, ignore_errors=True)
            RUNNER._add_log(f"[示教] 已删除 {name}")
            self.last = None
        return True, Msg("已删除 " + name, "Deleted " + name)

    def episodes(self, limit=30):
        """最近的示教(新的在前), 给回看用。"""
        out = []
        for d in sorted((ROOT / "runs").glob("demo_*"), reverse=True)[:limit]:
            if d == self.dir or not (d / "meta.json").exists():
                continue
            try:
                m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            except ValueError:
                continue
            out.append({"name": d.name, "task": m.get("task", ""), "duration_s": m.get("duration_s"),
                        "cameras": [c.get("label", c["name"]) for c in m.get("cameras", []) if c.get("frames")]})
        return out

    def preview(self, name):
        """把一条示教的几路视频按高 480 并排拼成一个浏览器能放的 H.264 文件(preview.mp4), 只做一次。
        原始视频不动。几路按帧序并排(各路同为 15 帧/秒, 起始时刻相差不到 0.1 秒)。"""
        d = ROOT / "runs" / name
        if not name.startswith("demo_") or "/" in name or not (d / "meta.json").exists():
            return {"ok": False, "msg": Msg("没有这条示教", "No such demo")}
        if d == self.dir:
            return {"ok": False, "msg": Msg("这条还在录", "This one is still recording")}
        m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        cams = [c for c in m.get("cameras", []) if c.get("frames") and (d / f"{c['name']}.mp4").exists()]
        if not cams:
            return {"ok": False, "msg": Msg("这条里没有视频", "This recording has no video")}
        out = d / "preview.mp4"
        if not out.exists():
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
            for c in cams:
                cmd += ["-i", str(d / f"{c['name']}.mp4")]
            scale = "".join(f"[{i}:v]scale=-2:480[v{i}];" for i in range(len(cams)))
            join = ("".join(f"[v{i}]" for i in range(len(cams))) + f"hstack=inputs={len(cams)}:shortest=1,"
                    if len(cams) > 1 else "[v0]")
            tmp = d / "preview.tmp.mp4"
            cmd += ["-filter_complex", scale + join + "pad=ceil(iw/2)*2:ih[v]", "-map", "[v]",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(tmp)]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            except FileNotFoundError:
                return {"ok": False, "msg": Msg("这台电脑没装 ffmpeg, 做不了回看视频", "ffmpeg isn't installed on this computer, so the review video can't be made")}
            except subprocess.TimeoutExpired:
                tmp.unlink(missing_ok=True)
                return {"ok": False, "msg": Msg("生成回看视频超时", "Making the review video timed out")}
            if r.returncode != 0 or not tmp.exists():
                tmp.unlink(missing_ok=True)
                tail = (r.stderr.strip().splitlines() or ["未知错误"])[-1]
                return {"ok": False, "msg": Msg("生成回看视频失败: " + tail, "Making the review video failed: " + tail)}
            tmp.replace(out)
        return {"ok": True, "msg": "", "name": name, "task": m.get("task", ""), "duration_s": m.get("duration_s"),
                "labels": [c.get("label", c["name"]) for c in cams],
                "labels_en": [CAM_CFG.get(c["name"], {}).get("label_en") or c.get("label", c["name"]) for c in cams],
                "url": f"/demo/video/{name}.mp4"}

    def state(self):
        out = self.dir
        n = len(list((ROOT / "runs").glob("demo_*")))
        if out is None:
            return {"recording": False, "last": self.last, "note": self.note, "count": n}
        return {"recording": True, "name": out.name, "task": self.task, "count": n,
                "elapsed": round(time.monotonic() - self.t0, 1), "cams": HUB.record_counts(),
                "state_rows": (RUNNER.status or {}).get("rec")}


DEMO = Demo()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):      # 静默访问日志
        pass

    def _file_range(self, f, ctype, ok=True):
        """发一个文件, 支持 Range(视频拖动进度条要用)。"""
        if not ok or not f.exists():
            return self._json({"ok": False, "msg": "not found"}, 404)
        size, start, end = f.stat().st_size, 0, None
        rng = self.headers.get("Range", "")
        if rng.startswith("bytes="):
            a, _, b = rng[6:].split(",")[0].partition("-")
            try:
                if a:
                    start, end = int(a), (int(b) if b else None)
                elif b:
                    start = max(0, size - int(b))
            except ValueError:
                start, end = 0, None
        end = size - 1 if end is None or end >= size else end
        if start > end:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return
        self.send_response(206 if rng else 200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            with open(f, "rb") as fh:
                fh.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = fh.read(min(1 << 16, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _json(self, obj, code=200):
        body = json.dumps(with_en(obj), ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/state":
            since = 0
            if "since=" in self.path:
                try:
                    since = int(self.path.split("since=")[1].split("&")[0])
                except ValueError:
                    pass
            snap = RUNNER.snapshot(since)
            snap["can"] = can_state()
            snap["cam"] = HUB.state() if HUB else {"running": False, "missing": True}
            snap["bench"] = BENCH.state()
            snap["demo"] = DEMO.state()
            snap["hand_temp"] = TEMP.state()
            return self._json(snap)
        if path in ("/bench/snapshot.jpg", "/bench/roi.jpg"):
            data = BENCH.jpeg("roi" if "roi" in path else "full")
            if data is None:
                return self._json({"ok": False, "msg": "还没有画面"}, 404)
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        if path == "/api/demo/list":
            return self._json({"ok": True, "episodes": DEMO.episodes()})
        if path.startswith("/demo/video/") and path.endswith(".mp4"):
            return self._file_range(ROOT / "runs" / path[12:-4] / "preview.mp4", "video/mp4",
                                    ok=path[12:-4].startswith("demo_") and "/" not in path[12:-4])
        if path in ("/bench/review/fit.png", "/bench/review/ocr.jpg"):
            run = getattr(BENCH, "review_run", None)
            f = None if run is None else ((run / "levels.png" if (run / "levels.png").exists() else run / "fit.png") if path.endswith(".png") else run / "ocr_review" / "distinct.jpg")
            if f is None or not f.exists():
                return self._json({"ok": False, "msg": "还没有复核结果"}, 404)
            data = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png" if path.endswith(".png") else "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        if path.startswith("/cam/") and path.endswith(".mjpg"):
            return self._mjpeg(path[5:-5])
        if path in ("/", "/index.html"):
            body = (STATIC / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        self._json({"ok": False, "msg": "not found"}, 404)

    def _mjpeg(self, name):
        """multipart MJPEG 预览流(限 15fps 省 CPU; 同步检测用的是全帧率数据, 不受此限)。"""
        cam = HUB.get(name) if HUB else None
        if cam is None:
            return self._json({"ok": False, "msg": "摄像头未开启"}, 404)
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        seq = 0
        try:
            while HUB.get(name) is cam:
                got = cam.jpeg(seq)
                if got is None:
                    continue
                seq, data = got
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
                time.sleep(1 / 15)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            data = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self._json({"ok": False, "msg": "bad json"}, 400)
        if self.path == "/api/start":
            if (BENCH.running() and BENCH.mode != "none" and data.get("mode", "all") != "arm"
                    and not data.get("mock")):
                ok, msg = False, Msg("握力台架正在占用灵巧手: 先停止录制, 或选「仅臂」",
                                      "The grip bench is using the hand: stop the recording first, or choose \"Arm only\"")
            else:
                ok, msg = RUNNER.start(data.get("mode", "all"), bool(data.get("mock")))
        elif self.path == "/api/toggle":
            ok, msg = RUNNER.send("\n")
        elif self.path == "/api/enable":
            ok, msg = RUNNER.send("e\n")
        elif self.path == "/api/disable":
            ok, msg = RUNNER.send("d\n")
        elif self.path == "/api/stop":
            ok, msg = RUNNER.stop()
        elif self.path == "/api/bench/snapshot":
            return self._json(BENCH.snapshot_zed(str(data.get("mode", "2k15"))))
        elif self.path == "/api/bench/roi":
            return self._json(BENCH.save_roi(data.get("corners"), data.get("digits"), data.get("decimals")))
        elif self.path == "/api/bench/start":
            try:
                dur = float(data.get("duration") or 0)
            except (TypeError, ValueError):
                dur = 0.0
            ok, msg = BENCH.start_record(str(data.get("drive", "glove")), dur, data.get("calibration"), data.get("auto"))
        elif self.path == "/api/bench/segment":
            if data.get("action") not in ("start", "end"):
                ok, msg = False, Msg("未知标记操作", "Unknown mark action")
            else:
                ok, msg = BENCH.send(json.dumps(dict(data, type="segment"), ensure_ascii=False) + "\n")
        elif self.path == "/api/bench/train":
            ok, msg = BENCH.train()
        elif self.path == "/api/bench/review":
            return self._json(BENCH.review())
        elif self.path == "/api/hand/jog":
            return self._json(BENCH.hand_jog(data.get("finger", 0), data.get("joint", 0), data.get("delta", 0.1)))
        elif self.path == "/api/hand/lend":
            if BENCH.running() or (RUNNER.running() and RUNNER.mode != "arm"):     # "仅臂"不用手, 可以借
                return self._json({"ok": False, "msg": Msg("手正被录制或机械臂程序占用", "The hand is in use by a recording or the arm program")})
            try:
                TEMP.lend(data.get("seconds", 600))
            except (TypeError, ValueError):
                return self._json({"ok": False, "msg": Msg("seconds 不是数", "seconds is not a number")})
            return self._json({"ok": True, "msg": Msg("面板已让出灵巧手", "The panel has released the hand")})
        elif self.path == "/api/hand/pose":
            return self._json(BENCH.hand_pose(data.get("action"), data.get("seconds", 15)))
        elif self.path == "/api/hand/home":
            ok, msg = BENCH.hand_home()
        elif self.path == "/api/bench/stop":
            ok, msg = BENCH.stop()
        elif self.path == "/api/cam_start":
            if BENCH.running():
                ok, msg = False, Msg("正在录制握力数据, ZED 被占用", "Grip data is being recorded; the ZED is in use")
            else:
                ok, msg = HUB.start() if HUB else (False, NO_CAMS)
        elif self.path == "/api/demo/start":
            ok, msg = DEMO.start(data.get("task"))
        elif self.path == "/api/demo/stop":
            ok, msg = DEMO.stop()
        elif self.path == "/api/demo/preview":
            return self._json(DEMO.preview(str(data.get("name", ""))))
        elif self.path == "/api/demo/discard":
            ok, msg = DEMO.discard(str(data.get("name", "")))
        elif self.path == "/api/cam_view":
            if not HUB:
                ok, msg = False, NO_CAMS
            else:
                name = str(data.get("name", ""))
                ok, msg = HUB.set_view(name, data.get("zoom"), data.get("cx"), data.get("cy"), data.get("trim"))
                if ok:                       # 写回 config.json(只改这两项), 下次启动还是这个视角
                    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
                    cfg["cameras"][name]["zoom"] = HUB.cfg[name]["zoom"]
                    cfg["cameras"][name]["zoom_center"] = HUB.cfg[name]["zoom_center"]
                    if HUB.cfg[name].get("trim") is not None:
                        cfg["cameras"][name]["trim"] = HUB.cfg[name]["trim"]
                    (ROOT / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        elif self.path == "/api/cam_stop":
            ok, msg = HUB.stop() if HUB else (True, Msg("未开启", "Not on"))
        elif self.path == "/api/can_up":
            ok, msg = can_up(str(data.get("password", "")))
        else:
            return self._json({"ok": False, "msg": "not found"}, 404)
        self._json({"ok": ok, "msg": msg})


def main():
    ap = argparse.ArgumentParser(description="主从遥操网页面板")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8800)
    args = ap.parse_args()
    ThreadingHTTPServer.daemon_threads = True      # 预览流连接不阻塞退出
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"面板: http://{args.host}:{args.port}   (Ctrl-C 退出, 会一并停止 teleop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if DEMO.active():
            DEMO.stop(Msg("面板退出, 录制已自动停止", "The panel exited; the recording was stopped automatically"))
        BENCH.stop()
        RUNNER.stop()
        if HUB:
            HUB.stop()
        srv.server_close()


if __name__ == "__main__":
    main()

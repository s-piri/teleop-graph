"""夹持演示: 合拢到档 → 停住 → 腕部相机看到物体在手里滑, 就加一档。

  python tools/grip_demo.py snap                       # 拍一张腕部画面(存图), 用来定框
  python tools/grip_demo.py run --roi 200,400,160,220  # 真机运行(手会动!)
  python tools/grip_demo.py run --mock --no-camera     # 不连硬件, 走一遍流程

运行前: ① 手先"回到已保存的姿态"或摆好夹的姿态, 拇指摆到固定位置; ② 手没被别的程序占用(面板空闲时
会占着读温度: 先在面板里启动"仅臂", 或停掉面板); ③ 人站在旁边, 物体下面垫软垫。
按键(回车确认): s = 手动当作滑动, 加一档; r = 张开(物体掉了), 对准后 g = 用高一档重新抓; o / q = 慢慢松开并结束。
Ctrl-C 也会松开。程序不会自己判断"掉了"就张开, 免得误判把好好夹着的东西放开。
限制: 单关节上限用 config.json 的 hand.effort_limit; 整手总和 8; 80 °C 停加力, 83 °C 持续 5 秒松开。
"""
from __future__ import annotations

import argparse
import csv
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gripdemo import GripDemo  # noqa: E402
from slip import SlipDetector  # noqa: E402

LOOP_HZ = 100.0


def open_wrist(cfg):
    from cameras import Camera
    cam = Camera("wrist", dict(cfg["cameras"]["wrist"], fps=cfg["cameras"]["wrist"].get("fps", 15)))
    cam.start()
    return cam


def snap(cfg, out):
    import cv2
    cam = open_wrist(cfg)
    t0 = time.monotonic()
    while cam.frame is None and time.monotonic() - t0 < 8:
        time.sleep(0.1)
    time.sleep(1.0)
    img = None if cam.frame is None else cam.frame.copy()
    cam.stop(); cam.join(timeout=2)
    if img is None:
        sys.exit("腕部相机没有画面(没接上, 或被面板占用: 先关面板的摄像头预览)")
    cv2.imwrite(str(out), img)
    print(f"已保存 {out}  大小 {img.shape[1]}×{img.shape[0]}; 框写成 x,y,w,h")


def lend_from_panel(seconds):
    """面板开着时, 请它在这段时间里别占用灵巧手; seconds=0 收回。面板没开就算了。"""
    import urllib.request
    try:
        req = urllib.request.Request("http://127.0.0.1:8800/api/hand/lend", method="POST",
                                     data=json.dumps({"seconds": seconds}).encode(), headers={"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=8).read())
        if not r.get("ok"):
            sys.exit(f"面板不肯让出灵巧手: {r.get('msg')}")
        return True
    except OSError:
        return False                                        # 面板没开


class MockHand:
    def __init__(self):
        self.q, self.load = np.zeros((5, 4)), 0.0

    def send(self, q):
        self.q = np.asarray(q, dtype=float).reshape(5, 4)

    def effort(self):
        e = np.zeros((5, 4))
        e[1, 0] = max(0.0, self.q[1, 0] - 0.1) * 8
        return e

    temp = staticmethod(lambda: 40.0)


def connect(hcfg):
    from hand import TempReader, parse_disabled_joints, setup_hand
    hand, ctl = setup_hand(hcfg.get("side", "right"), hcfg.get("hand_sn", ""), hcfg.get("lowpass_hz", 5.0),
                           parse_disabled_joints(hcfg.get("disable_joints", "")), enable_upstream=True,
                           effort_limit=hcfg["effort_limit"])
    temps = TempReader(hand, 1.0)
    temps.start()
    time.sleep(0.5)
    pos = np.asarray(ctl.get_joint_actual_position(), dtype=float).reshape(5, 4)
    ctl.set_joint_target_position(pos)
    up = np.asarray(hand.read_joint_upper_limit(), dtype=float).reshape(5, 4)

    class H:
        start = pos
        upper = up
        send = staticmethod(lambda q: ctl.set_joint_target_position(q))
        effort = staticmethod(lambda: np.asarray(ctl.get_joint_actual_effort(), dtype=float).reshape(5, 4))
        pos = staticmethod(lambda: np.asarray(ctl.get_joint_actual_position(), dtype=float).reshape(5, 4))
        close = staticmethod(temps.stop)

        @staticmethod
        def temp():
            s = temps.snapshot()
            return None if s is None or s["age"] > 5 else float(np.max(s["temps"]))
    return H


def run(a, cfg):
    hcfg = cfg["hand"]
    if not a.mock and lend_from_panel(a.max_seconds + 120):
        print("面板已让出灵巧手", flush=True)
    if a.mock:
        mh = MockHand()
        hand = argparse.Namespace(start=np.zeros((5, 4)), upper=np.full((5, 4), 1.6), send=mh.send,
                                  effort=mh.effort, temp=mh.temp, pos=lambda: mh.q, close=lambda: None)
    else:
        hand = connect(hcfg)
    levels = [float(x) for x in a.levels.split(",")]
    demo = GripDemo({"fingers": [int(x) for x in a.fingers.split(",")], "levels": levels,
                     "start_level": a.start or levels[0], "effort_limit": float(hcfg["effort_limit"])},
                    hand.start, hand.upper)
    if not a.mock:
        input("手会动。物体放好、人站开、软垫铺好了吗? 回车开始, Ctrl-C 取消: ")
    out = ROOT / "runs" / time.strftime("demo_%Y%m%d_%H%M%S")
    (out / "frames").mkdir(parents=True)
    (out / "meta.json").write_text(json.dumps({"args": vars(a), "cfg": demo.c,
                                               "note": "脚本夹持, 不是自主策略"}, ensure_ascii=False, indent=1))
    keys = queue.Queue()
    threading.Thread(target=lambda: [keys.put(x.strip().lower()) for x in sys.stdin], daemon=True).start()
    cam = det = None
    if not a.no_camera:
        cam = open_wrist(cfg)
        roi = [int(v) for v in a.roi.split(",")]
        det = SlipDetector(roi, thr_px=a.thr)
    f = open(out / "log.csv", "w", newline="")
    w = csv.writer(f)
    w.writerow(["t_mono", "state", "level_A", "adds", "slip_state", "slip_px", "temp"]
               + [f"off_f{x}" for x in demo.c["fingers"]] + [f"eff_f{i}j{j}" for i in range(5) for j in range(4)]
               + [f"pos_f{i}j{j}" for i in range(5) for j in range(4)])
    import cv2
    seq, armed_for, save_t, n, warned, t_end = 0, None, 0.0, 0, False, time.monotonic() + a.max_seconds
    print(f"存到 {out}\n合拢中(手会动)。 s=手动加一档  r=张开  g=重新抓  o=松开并结束", flush=True)
    try:
        while time.monotonic() < t_end:
            t = time.monotonic()
            try:
                eff, pos = hand.effort(), hand.pos()
            except Exception:
                eff = pos = None
            done = demo.step(t, eff, hand.temp())
            hand.send(demo.target())
            while not keys.empty():
                k = keys.get_nowait()
                if k == "s":
                    demo.on_slip(t)
                elif k == "r":
                    demo.regrasp(t)
                elif k == "g":
                    demo.go(t)
                elif k in ("o", "q"):
                    demo.release(t, "用户松开")
            if det is not None and cam.frame is not None and cam.frame_seq != seq:
                with cam.lock:
                    img, seq = cam.frame.copy(), cam.frame_seq
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                if demo.state == "hold" and t - demo.t_state >= demo.c["settle_s"]:
                    if armed_for != (demo.level, demo.t_state):
                        armed_for = (demo.level, demo.t_state)
                        if not det.arm(gray):
                            print("⚠ 框里没有足够纹理, 滑动检测不可用(贴花纹, 或换框)", flush=True)
                    elif det.update(gray) == "slip":
                        demo.on_slip(t)
                    elif det.state == "lost" and not warned:
                        warned = True
                        print("⚠ 跟丢了物体", flush=True)
                if t - save_t >= 0.2:
                    save_t = t
                    cv2.imwrite(str(out / "frames" / f"{n:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    n += 1
            e = np.zeros(20) if eff is None else np.asarray(eff).reshape(-1)
            w.writerow([f"{t:.4f}", demo.state, demo.c["levels"][demo.level], demo.adds,
                        "" if det is None else det.state, "" if det is None else f"{det.mag:.2f}", hand.temp()]
                       + [f"{demo.off[x]:.4f}" for x in demo.c["fingers"]] + [f"{v:.4f}" for v in e]
                       + [f"{v:.4f}" for v in (np.zeros(20) if pos is None else np.asarray(pos).reshape(-1))])
            if done:
                break
            time.sleep(max(0.0, 1 / LOOP_HZ - (time.monotonic() - t)))
        else:
            print("到时间上限, 松开", flush=True)
    except KeyboardInterrupt:
        print("\nCtrl-C: 松开", flush=True)
    finally:
        t = time.monotonic()
        demo.release(t, "结束")
        try:
            while not demo.step(time.monotonic(), hand.effort(), None):
                hand.send(demo.target())
                time.sleep(1 / LOOP_HZ)
            hand.send(demo.target())
        except Exception as e:
            print(f"松开时出错: {type(e).__name__}: {e}", flush=True)
        f.close()
        if cam is not None:
            cam.stop()
        hand.close()
        if not a.mock:
            time.sleep(1.0)                                  # 等手的连接真正放开
            lend_from_panel(0)
        print(f"结束: 加了 {demo.adds} 档, 最后 {demo.c['levels'][demo.level]:g} A。{demo.why}", flush=True)


def main():
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser(description="夹持演示(脚本, 不是自主策略)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snap")
    s.add_argument("--out", default=str(ROOT / "runs" / "wrist_snap.png"))
    r = sub.add_parser("run")
    r.add_argument("--roi", default="", help="腕部画面(已旋转)里物体上的框: x,y,w,h")
    r.add_argument("--fingers", default="1", help="出力手指 1-4, 例如 1 或 1,2; 拇指不出力")
    r.add_argument("--levels", default="0.4,0.7,1.0,1.3")
    r.add_argument("--start", type=float, default=0.0)
    r.add_argument("--thr", type=float, default=3.0, help="滑动判定的像素数")
    r.add_argument("--max-seconds", type=float, default=120.0)
    r.add_argument("--no-camera", action="store_true")
    r.add_argument("--mock", action="store_true", help="不连手, 只走流程")
    a = ap.parse_args()
    if a.cmd == "snap":
        snap(cfg, Path(a.out))
    else:
        if not a.no_camera and len(a.roi.split(",")) != 4:
            sys.exit("需要 --roi x,y,w,h, 或加 --no-camera(只能手动按 s 加档)")
        run(a, cfg)


if __name__ == "__main__":
    main()

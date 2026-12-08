# master-slave: Nero leader–follower teleoperation + Wuji dexterous hand

English guide. The code (and its comments and messages) is in Chinese. Where this guide and the code disagree, trust the code. `README.md` is the older Chinese guide.

---

## 1. What it is

This is a single-arm teleoperation rig with one leader, one follower, and the same joint mapping on both arms. It runs on one PC as one process.

- **Arm:** You move a leader **AgileX Nero 7-axis arm** by hand while it is in zero-force drag mode. A follower Nero copies its joint angles over CAN at 100 Hz.
- **Hand:** A **Wuji data glove** drives a **Wuji 20-DOF dexterous hand** mounted on the follower's flange. The glove's 21 keypoints go through `wuji-retargeting` to produce 20 joint targets at 60 Hz.
- **Web panel:** `server.py` (stdlib only) serves `static/index.html` at <http://127.0.0.1:8800>. It runs `teleop.py` as a child process and also handles the cameras, demo recording, the grip-force bench and the hand utilities.
- **Demo recording:** Records multi-camera MP4 plus a 50 Hz state CSV (arm, hand and glove) into `runs/demo_*`.
- **Grip-force bench:** A ZED camera films a scale's 7-segment display and the program reads it with OCR. It is recorded in sync with the hand's 20 joint efforts, so effort can be calibrated against force. The program can also press the scale by itself ("program auto").

The arm and the hand run in separate threads. A glove or hand failure does not stop the arm.

```
 Leader Nero (zero-force drag,                       Follower Nero (position-controlled)
 moved by hand)                                                  ▲
      │ CAN can_leader @ 1 Mbps                                  │ CAN can_follower @ 1 Mbps
      ▼                                                          │
 ┌───────────────────────────── teleop.py (one process) ─────────────────────────────┐
 │ arm thread  100 Hz: leader q → JointMap (sign / offset / soft limits)             │
 │                     → FollowController PAUSED/ALIGN/FOLLOW/LOST → move_j ─────────┘
 │ hand thread  60 Hz: glove 21 keypoints → wuji-retargeting → 20 joint targets ──┐
 │ StateLogger  50 Hz (only while a demo is recording) → runs/demo_*/state.csv     │
 └─────────────────────────────────────────────────────────────────────────────────│─┘
      ▲ wuji_sdk (wired Ethernet, glove at 192.168.1.100)                         │ USB (wujihandpy)
 Wuji data glove                                                                  ▼
                                                              Wuji 20-DOF hand (on follower flange)

 Browser ──HTTP──► server.py :8800 ──stdin/stdout──► teleop.py            (start/stop, '@@STATUS' JSON)
                      │  ├─ CameraHub (cameras.py): wrist D405 + ZED left eye + 2nd global camera
                      │  │     → MJPEG preview, sync check, MP4 recording
                      │  ├─ tools/grip_bench.py      (ZED → scale OCR + hand effort logging)
                      │  └─ tools/hand_monitor.py / hand_home.py / hand_jog.py / hand_pose.py
```

---

## 2. Hardware and environment

| Item | Details |
|---|---|
| Python env | conda env **`wuji`** at `/home/chang/miniconda3/envs/wuji` (Python 3.12). It contains `pyAgxArm`, `wujihandpy`, `wuji_sdk`, OpenCV, numpy, pinocchio and matplotlib. matplotlib is optional and only used for review plots. `ffmpeg` (system) is needed for demo playback. |
| Arms | Two AgileX **Nero** 7-axis arms on SocketCAN. `arm.py` reads the firmware version and picks the matching pyAgxArm driver: ≤1.10 → default, 1.11 → v111, ≥1.12 → v112 (`arm.py:48-71`). |
| USB-CAN | Two `gs_usb` adapters. `tools/can_up.sh` maps them by **USB serial number** to fixed names `can_leader` / `can_follower`, sets 1 Mbps and txqueuelen 1000, and brings them up. It needs sudo. The serial → name table is the `MAP` at the top of the script. |
| Cameras (`config.json` → `cameras`) | `wrist` ("腕部"): Intel RealSense **D405**, UYVY 1280×720 @ 15 fps, rotated 270°. `global` ("全局 1"): **ZED** stereo, YUYV 4416×1242 @ 15 fps, left eye only (2208×1242), sharpness 8, lens undistortion. `global2` ("全局 2"): a third UVC camera identified by its USB port path (model not recorded), 1920×1080 @ 15 fps, edge trim. All are opened by V4L2 path. |
| Glove | Wuji data glove, read through `wuji_sdk`. It uses a wired network port with fixed IP **192.168.1.100**, so the PC's wired NIC needs a 192.168.1.x address (`hand.py:45-49`). Its serial number is in `hand.glove_sn`. |
| Hand | Wuji 20-DOF hand over USB (`wujihandpy`). It is configured as `"side": "left"`. Joints are indexed `(finger, joint)`. Fingers: 0 thumb, 1 index, 2 middle, 3 ring, 4 little. Joints: 0 root flexion, 1 side swing (abduction), 2 first knuckle, 3 tip. |

Vendored code:
- `third_party/wuji-retargeting` is always loaded from this folder. It is not installed in the env. `hand.py:18,30-44` imports both the retargeter and the glove device class from it. You can override the location with `hand.wuji_root`.
- `third_party/pyAgxArm` is only a fallback. `arm.py:20-28` uses the env's `pyAgxArm` if it is installed (it currently is) and prints which copy it loaded.

---

## 3. Quick start

```bash
conda activate wuji
cd /home/chang/Desktop/master-slave
```

### 3.1 Bring up CAN (once per boot / replug)

```bash
bash tools/can_up.sh --list     # list adapters + serials; changes nothing, no sudo
bash tools/can_up.sh            # rename + bring up can_leader / can_follower @ 1 Mbps (sudo)
python tools/check_arms.py      # read-only: firmware + joint angles, never enables or moves
```

`can_up.sh` exits with an error unless it finds exactly 2 adapters. To find out which adapter is which, unplug one and run `--list` again. To swap leader and follower, swap the two serials in `MAP`. The panel's "拉起 CAN" button runs the same script.

### 3.2 Web panel (normal use)

```bash
python server.py                       # http://127.0.0.1:8800  (use the wuji python: children inherit it)
python server.py --host 0.0.0.0        # LAN access — anyone who can open the page can start/stop/disable the arms
python server.py --port 8801
```

Ctrl-C stops the server. It also stops any demo recording, bench recording, `teleop.py` and the cameras.

> **Language:** the panel is bilingual. Use the **中文 / EN** switch in the header. The choice is remembered per browser, and `?lang=en` / `?lang=zh` in the URL (e.g. `http://127.0.0.1:8800/?lang=en`) sets it. Chinese is the default.
> - Page text and the messages `server.py` / `cameras.py` return are translated (see `i18n.py`).
> - The **log window** shows the child programs' raw output, so it stays in Chinese. So do a few values passed through from them: bench segment-check reasons, and failure text from the hand tools and OCR training.
> - The page itself is reloaded from disk on every request, but the English server messages need a server restart to take effect. Until then they fall back to Chinese.

### 3.3 Command line (`teleop.py`)

The panel only runs `teleop.py` as a child process, so the CLI works the same way. **Run only one `teleop.py` at a time.** The panel stops you from starting a second copy from the panel, but it can't stop a second copy started from a terminal, and both would send commands on the same CAN bus.

```bash
python teleop.py --mock --auto-start --duration 6   # no hardware: fake arms/glove/hand, self-test, exits after 6 s
python teleop.py --no-hand                          # arms only
python teleop.py --hand-only                        # glove → hand only, no CAN
python teleop.py                                    # arms + hand (per config.json)
python teleop.py --no-enable                        # connect but don't enable; use e/d later
```

| Flag | Effect (`teleop.py:184-196`) |
|---|---|
| `--config PATH` | Config file (default `config.json`). |
| `--mock` | Mock arms (`MockArm`), mock glove and mock hand. No hardware is used. |
| `--no-hand` | Don't start the hand pipeline. |
| `--hand-only` | Hand pipeline only. No arms or CAN. |
| `--auto-start` | Start aligning right away instead of waiting for Enter. Arms only. |
| `--no-enable` | Connect without enabling. Enable later with `e` / disable with `d`. |
| `--stdin-control` | Read commands from stdin even when it isn't a TTY. The panel uses this. |
| `--status-json` | Print `@@STATUS {json}` every 0.2 s instead of human-readable status lines. The panel uses this. |
| `--duration N` | Exit after N seconds. For self-tests. |

Startup without `--no-enable`:
1. The arms are enabled (see §4.3). The **follower** powers up and holds its current pose. The **leader** switches to **zero-force drag mode**, so support it with your hand.
2. The program prints the leader pose, the follower target, the follower's measured pose, the largest gap and the estimated align time. It then waits in **PAUSED**.

Keys while running (each followed by Enter):

| Key | Action |
|---|---|
| Enter | Pause / resume. Resume starts a slow ALIGN. |
| `e` / `d` | Enable / disable. **Disable cuts follower torque and the arm drops.** |
| `q` | Quit (Ctrl-C works too). |

The panel also sends `rec <dir>` / `recstop` lines to start and stop demo state logging.

On exit, neither arm is disabled. The follower stays enabled and holds its last pose. The leader stays in drag mode by default (`teleop.py:366-380`).

### 3.4 Follow state machine (`motion.py`)

| State | Behaviour |
|---|---|
| PAUSED | No commands are sent. The follower firmware holds position. In arm+hand mode the hand also stops following. |
| ALIGN | Moves from the follower's **measured** pose toward the leader at `align_vel` (0.5 rad/s). Switches to FOLLOW once the error is below `align_tol` (0.03 rad). |
| FOLLOW | Full-speed tracking: hard cap `max_joint_vel` (3 rad/s), critically damped 2nd-order tracking (`track_fc` 8 Hz) and `lookahead` (0.04 s) to cancel lag. |
| LOST | The leader feedback is older than 0.1 s. Sending stops and the follower holds. If feedback returns within 1 s the controller re-ALIGNs; after that it drops to PAUSED and needs a manual resume. |

Extra guards:
- A target-to-command gap over `realign_tol` (0.5 rad) sends FOLLOW back to ALIGN (`motion.py:216-218`). The follower never jumps.
- The follower watchdog pauses if the measured pose lags the command by more than `follow_err_tol` (0.6 rad) for 0.5 s, or if follower feedback is lost for more than 1 s (`teleop.py:158-175`).
- A CAN send that takes longer than 100 ms triggers a re-ALIGN from the measured pose (`teleop.py:142-145`).
- Targets are clamped to the Nero joint limits shrunk by `limit_margin` (`motion.py:22-56`).
- Resume is refused if the follower is not enabled or the leader feedback is not fresh (`teleop.py:120-126`).

---

## 4. Using the web panel

The page polls `GET /api/state` every 400 ms. The header shows whether the process is running and whether the panel is connected. The cards are listed in page order.

### 4.1 ① CAN 总线 (CAN bus)
- Shows a chip for `can_leader` and `can_follower`: already up (已拉起), not up (未拉起) or not found (未找到). The state is read from `/sys/class/net/*/operstate`.
- **拉起 CAN** runs `tools/can_up.sh` through `sudo -n` first. If sudo needs a password, a password field appears. The password is sent to `sudo -S` on stdin only and is never saved or logged (`server.py:160-175`).

### 4.2 ② 启动程序 (Start)
- **Mode:** 臂 + 手 (arm + hand), 仅臂 (arm only, `--no-hand`) or 仅手 (hand only, `--hand-only`). **模拟模式** (simulation) adds `--mock`.
- **Start** is disabled until both CAN interfaces are up, unless you chose mock or hand-only.
- **Starting auto-enables the arms.** The follower holds its pose in place, and the leader goes into zero-force drag mode, so hold the leader first. Following does **not** start automatically.
- **停止并退出** (stop and exit) sends `q`. If `teleop.py` hasn't exited after 3 s, the server terminates it (`server.py:115-130`). The arms are not disabled.
- The start is refused while a bench recording is using the hand, unless you choose arm only or mock.

### 4.3 ③ 使能 (Enable / Disable)
- **使能 (Enable):**
  - **Follower:** `prepare_follower()` enables it in place. If it is still in leader drag mode at firmware level, the code first tries to switch it out; if that fails, it asks for a power cycle (`arm.py:143-177`). The follower's speed is then set to `speed_percent`.
  - **Leader:** `enter_leader_mode()` enables it and switches it to zero-force drag. This step is skipped if the leader is already broadcasting leader frames.
- **失能 (Disable):** pauses following, then disables the **follower only**. A confirm dialog asks you to support the arm first. **Disabling cuts follower joint torque and the arm drops under gravity** (`arm.py:118-125`, `teleop.py:83-94`, `static/index.html:895`). The leader is left alone, because the firmware refuses to disable while in drag mode.

### 4.4 ④ 跟随 (Follow)
- **开始跟随 (Start following):** ALIGN, then FOLLOW. The hint estimates the align time as gap ÷ `align_vel`. Check that the follower's path is clear first. **暂停 (Pause)** goes to PAUSED and the follower holds in place.
- In arm+hand mode the hand follows the glove only while the arm is not PAUSED (`teleop.py:254-255`).
- In hand-only mode the button becomes 暂停/恢复灵巧手 (pause/resume the hand). The hand starts following the glove as soon as the program starts.

### 4.5 机械臂 (Arm status)
- The state shown is one of PAUSED (已暂停), ALIGN (并拢中), FOLLOW (跟随中) or LOST (主臂失联). Below it are the control-loop rate (Hz), the age of the leader feedback (ms), the maximum gap between leader and follower pose (target − measured), and the follower tracking error (max |command − measured|, shown only in ALIGN/FOLLOW).

### 4.6 关节角 (Joint angles)
- For J1–J7 the table shows the leader angle, the follower target, the follower's measured angle and the gap, with a bar. The bar is yellow above 0.1 rad and red above 0.5 rad.

### 4.7 摄像头同步 (Camera sync)
- **开启/关闭摄像头** opens or closes every camera that has a `device` in `config.json`. Each shows a live MJPEG tile with its fps, jitter and dropped frames.
- **Verdict:**
  - 同步 = sync OK.
  - 基本同步 = partial: fps and timestamps are OK but the content lag has not been measured yet.
  - 不同步 = not in sync.
  - 无法判断 = can't tell.
  - 检测中 = warming up, which takes the first 6 s.
- The wrist camera is the reference, and every other camera is compared with it. There are two metrics:
  - **Timestamp pairing offset (p95):** the gap between each wrist frame and the nearest frame from the other camera.
  - **Content lag:** a cross-correlation of the motion in the two images. It can only be measured when both views show the same movement. A positive value means the wrist image is later.
- The tolerance is max(`sync_tol_ms`, one frame period of the slowest camera). That is ≈67 ms with all cameras at 15 fps (`cameras.py:309-310`).
- **Zoom/trim controls** (拉近 zoom, 倍数 factor, 左↔右 / 上↔下 position, 裁边 % trim) apply immediately and are **written back to `config.json`** (`server.py:952-964`). They are refused while a demo is recording.
- The cameras can't be closed while a demo is recording.

### 4.8 示教录制 (Demo recording)
- This needs `teleop.py` to be running in any mode. The cameras open automatically, and the recording starts only once every camera shows an image (6 s timeout).
- Enter an optional task name (up to 80 characters), then click 开始录一条 (record one). Click 停止并保存 (stop and save) to finish. Output goes to `runs/demo_YYYYmmdd_HHMMSS/` (see §5.2).
- If `teleop.py` exits during a recording, the recording stops and is saved automatically.
- While recording you can't close the cameras or use the grip bench.
- **这条不要了，删除** (discard this one) deletes the recording you just made, and only that one.
- **回看** (playback) lists the latest 30 recordings. The first playback builds `preview.mp4`, which shows all cameras side by side at 480 px tall (needs `ffmpeg`). You can play at 0.25×–2×.

### 4.9 握力台架 (Grip-force bench), steps A–E
The bench records the hand's 20 joint efforts, joint angles and the scale reading read from the ZED. Effort is in A but it is a *filtered current-space drive value*, **not a measured current** (`calibration.py:44`). The ZED and the hand can each be used by only one program at a time. Starting a recording closes the camera preview automatically.

- **A. Calibrate the display (标定秤的显示屏)**
  1. Pick the ZED mode: 2208×1242 @ 15, 1920×1080 @ 30 or 1280×720 @ 60 (per eye). The recording later uses the same mode.
  2. Set the number of digits and decimals. This scale is 5 digits, 1 decimal.
  3. **拍一张 ZED 画面** (take a ZED snapshot) briefly stops the camera preview, grabs a frame, then restarts the preview.
  4. Click the 4 corners of the digit area, leaving room on the left for the highest digit. The ROI is saved to `grip_bench_roi.json` and the recognition result is shown.
  5. Saving new corners **removes any trained layout** (`server.py:365-366`), so you must re-record and re-train (step B).
- **B. Train recognition (训练识别)**
  1. First record at least 30 s with the drive set to 不连手 (no hand) while the reading changes a lot.
  2. Then click 用最近一段录制训练 (train on the latest recording). It learns where each digit sits from the newest `runs/grip_*` and writes `layout` into `grip_bench_roi.json` (`tools/ocr_train.py`).
  3. Training is refused in these cases:
     - The recording used different corners.
     - It was recorded with `--save full`.
     - Fewer digits were learned than the configured count.
  4. Once trained, recognition uses "layout mode". It is more accurate and throws away the ghost frames that appear while the LCD changes digits.
- **C. Record (录制)**
  - **Calibration metadata:** unit (N / g / kg / kgf), the no-contact reading, pose ID, contact point and direction, and optionally the hand pitch and roll. The pitch/roll help explains how to measure them; the values are only recorded. There are also thresholds for the stable-segment check. Everything is saved to `calibration.json`.
  - **Drive** (how the hand moves):
    - 手套带动: the glove drives the hand.
    - 保持当前姿态: the hand holds its current pose.
    - 程序自动 (program auto): the program presses the scale, see below.
    - 不连手: no hand, scale only.
  - **Hand ownership:** any drive other than 不连手 is refused while `teleop.py` is running in any mode, even arm only (`server.py:281-282`).
  - **Program auto** (`autopress.py`) moves only the chosen finger's joints. Every other joint holds the pose it had when the recording started. Its parameters are finger, joints, mode, levels, hold time, cycles, validation cycles, direction, the total-effort cap (≤ 8), the per-joint effort limit (0.3–2 A) and the stop-new-cycles temperature (50–80 °C). It needs a unit to be selected and step B done. The modes are:
    - **effort levels:** stop at each level of root-joint effort, read the scale, and unload through the same positions.
    - **ramp:** one slow continuous ramp per cycle, released at the top.
    - **steps:** stop at target scale readings.
  - Before an auto run, bend the finger into the grasp pose with the pad about 1 cm above the zeroed, lit scale. It aborts and returns to the start pose in these cases:
    - The finger reaches full travel without contact.
    - There is no scale reading for 8 s.
    - The reading is not zero at the start.
    - The total effort is over the cap.
    - The temperature rules trip (§4.11).
  - In program-auto mode, stopping a recording in any way (button, duration or an error) sends the finger back to its start pose (`tools/grip_bench.py:423-428`).
  - **手张开回 home** (open the hand to home) runs `tools/hand_home.py`. All joints go to 0, fully open, in about 3 s.
  - The metrics show elapsed time, frames and drops, the scale reading converted to N, and the effort sum and max.
- **D. Mark stable segments (标记稳定受力段)**
  - Set the cycle number, the phase (baseline, loading or unloading) and the use (拟合 fit or 独立验证 validation). The start/end buttons only mark data; they don't move anything.
  - Each segment is checked and labelled `candidate` or `review` with reasons (`calibration.py:126-144`). The checks are:
    - It lasts at least 2 s.
    - At least 30 frames have a valid reading.
    - There is no sampling gap over 0.3 s.
    - At least 90 % of the frames have fresh, complete hand feedback.
    - The force and joint-angle ranges stay under the thresholds.
    - The pose and contact fields are filled in.
  - Results go to `segments.csv`. In program-auto mode the segments are marked automatically.
- **E. Review (人工复核)**
  - Uses the latest `runs/grip_*` that has `auto.csv`.
    - For effort-levels mode it runs `tools/level_table.py`, which gives a level → force table.
    - For ramp or steps it runs `tools/fit_effort.py`, which gives an effort → force fit with validation RMSE.
  - Both also run `tools/ocr_eval.py`, which produces a sheet for checking the readings.
  - The panel then shows a verdict and the plots.

### 4.10 灵巧手 (Dexterous hand)
- **Status badge:** the hand state and the number of frames sent.
- **Joint temperatures (关节温度):** a 5×4 table that turns yellow at ≥ 70 °C and red at ≥ 80 °C. The source label shows where the data comes from:
  - **机械臂程序** = teleop.
  - **录制中** = bench recording.
  - **空闲** = idle. A read-only `tools/hand_monitor.py` reads the hand every 2 s, and it steps aside whenever another program needs the hand.
- **Glove pose capture (戴手套摆姿态)** for the auto-press start pose:
  - **开始** (start): the glove drives the hand for 10, 15 or 30 s, then the hand freezes. The hand's actual joint angles are saved to `hand_pose.json`, overwriting the previous save.
  - **回到已保存的姿态** (go to saved pose): moves back to that pose in about 3 s. If any joint ends more than 0.15 rad off, it reports that the hand is blocked.
- **Joint jog (关节试动):** moves one joint ±0.05, 0.1 or 0.2 rad while the others hold. Each jog is capped at 0.3 rad and clipped to 0.02 rad inside the joint limits. Use it to check which way a joint moves.
- **Joint effort (关节 effort):** the live signed effort per joint, shown only during a bench recording with the hand connected. A joint turns yellow at 80 % and red at 97 % of the per-joint limit. The badge shows *sum / red line 8*. The badge is for display only; see §4.11 for what is actually enforced.
- Home, jog and pose are refused while `teleop.py` (any mode) or a bench recording is running.

### 4.11 Hand safety limits (verified in code)

| Limit | Value | What happens | Where |
|---|---|---|---|
| Per-joint effort limit (teleop; bench glove or hold drive; home, jog, pose; grip demo) | **1.5 A** (`config.json` `hand.effort_limit`) | Written to the hand and read back **before the joints are enabled**. A mismatch is an error, and values outside 0.1–3.5 A are refused. | `hand.py:61-73`, `hand.py:82`, `config.json:46` |
| Per-joint limit during **program-auto** bench runs | min(page value, `hand.effort_limit_auto` = **2.0 A**). The page allows 0.3–2.0 A. | Raised for the run and set back to `effort_limit` afterwards. | `tools/grip_bench.py:211-217, 248-257`, `autopress.py:49, 87-89` |
| Total effort red line | **8** (sum of abs(effort) over the 20 joints). It can only be lowered. | Auto-press stops adding force at 95 % and aborts (returning to the start pose) above 8. The grip demo stops adding at 95 % and releases above 8. | `autopress.py:35, 48, 106-107, 257-258, 294`, `gripdemo.py:13, 27-28, 121-124` |
| Stop starting new cycles | **80 °C** max (settable 50–80) | Auto-press finishes the current cycle and then ends; if it is waiting or at baseline it ends right away. The grip demo stops adding force. | `autopress.py:40, 50, 114, 246-249, 254-256`, `gripdemo.py:19, 33, 132-133` |
| Release | **≥ 83 °C held for 5 s** | Auto-press aborts at once and returns to the start pose. The grip demo releases. | `autopress.py:41-42, 52, 112-113, 250-253`, `gripdemo.py:126-129` |
| Firmware derating | 85 °C → 70 % output, 93 °C → 40 % | This is firmware behaviour, quoted from the panel text. The code doesn't enforce it. | `static/index.html:475` |

> **The red line of 8 and the temperature rules are enforced only by the programmatic force controllers** (`autopress.py` in program-auto bench runs and `gripdemo.py`). During teleop and glove- or hold-driven bench recordings, the hand is limited only by the per-joint firmware limit. Temperatures are shown and logged, but nothing acts on them automatically.

### 4.12 日志 (Log)
- One combined log holding the last 400 lines. It includes teleop output and lines tagged `[台架]` (bench), `[回home]` (home), `[试动]` (jog), `[姿态]` (pose) and `[示教]` (demo). Lines containing ❌, ⚠, `Error`, `Traceback` or `错误` are highlighted.

---

## 5. Project structure

### 5.1 Files

| Path | Purpose |
|---|---|
| `teleop.py` | Entry point. Runs the 100 Hz `ArmLoop` thread, the hand pipeline, keyboard/stdin commands, the `@@STATUS` JSON and demo state logging (`rec` / `recstop`). |
| `motion.py` | Pure logic with no hardware: `JointMap` (sign, offset, soft limits), `MotionComp` (lookahead plus critically damped tracking) and `FollowController` (the PAUSED/ALIGN/FOLLOW/LOST state machine). |
| `arm.py` | `NeroArm` wraps pyAgxArm over SocketCAN: firmware auto-detection, enable/disable, leader/follower mode switching, reads and `move_j`/`move_js` commands. Also contains `MockArm`. |
| `hand.py` | Glove → retargeting → Wuji hand pipeline (`HandLoop`). Also the effort-limit write and verify, the `TempReader` temperature thread and the mock glove/hand. |
| `server.py` | The web panel server (stdlib `http.server`). It manages the `teleop.py` and `grip_bench.py` child processes, the cameras, demo recording, the hand utilities and the idle temperature monitor. |
| `static/index.html` | The single-page panel UI, bilingual (中文 / EN switch). Static text carries `data-en` attributes (or paired `lang="zh-CN"` / `lang="en"` blocks for formatted paragraphs); dynamic text uses `L(中文, English)`, and server messages are picked with `M(r)`. |
| `i18n.py` | `Msg(zh, en)`: a `str` (the Chinese text) that also carries `.en`. When `server.py` sends JSON, `with_en()` adds a `<key>_en` field next to every `Msg` value (`msg_en`, `reason_en`, `source_en`, …). Older clients just ignore the extra fields. |
| `cameras.py` | OpenCV/V4L2 capture with crop → undistort → rotate → trim → zoom, sync metrics (pairing offset, motion cross-correlation) and the per-camera MP4 recorder. |
| `episode.py` | `StateLogger`, which writes `state.csv` at 50 Hz, and the column definitions. |
| `calibration.py` | Bench calibration settings, unit → N conversion, stable-segment marking and quality checks (`segments.csv`). |
| `autopress.py` | The program-auto press state machine for the bench, including its safety limits. |
| `sevenseg.py` | 7-segment OCR in three modes (generic, fixed digit count, learned layout), plus `stable_mask` and the perspective `warp`. |
| `gripdemo.py` | Grasp-demo state machine: close to an effort level, hold, and add a level when the object slips. |
| `slip.py` | Optical-flow slip detector for the wrist camera. |
| `config.json` | All runtime configuration (§6). |
| `hand_pose.json` | The saved hand pose (§6.2). |
| `grip_bench_roi.json` | Scale-display ROI and the learned OCR layout (§6.3). |
| `tools/can_up.sh` | Brings up `can_leader` / `can_follower` by adapter serial (`--list` only lists). |
| `tools/check_arms.py` | Read-only check: firmware version and joint angles of both arms. Never enables. Takes optional `LEADER FOLLOWER` channel names. |
| `tools/grip_bench.py` | Bench recorder. CLI: `--calibrate [--mode 2k15\|1080p30\|720p60 --digits N --decimals N]`, `--drive glove\|hold\|auto --auto-json '{…}'`, `--no-hand`, `--duration`, `--save roi\|full`, `--effort-hz` (default 200), `--calibration-json '{"unit":"g",…}'`, `--out`. |
| `tools/ocr_train.py` | Learns the digit layout from a grip run: `[runs/grip_…]`, default the latest. |
| `tools/ocr_eval.py` | Re-reads a run's saved frames with the current OCR and writes `scale_redecoded.csv` and `ocr_review/`. |
| `tools/fit_effort.py` | Effort → force fit for ramp/steps auto runs (`fit.json`, `fit.png`). Older runs need `--window/--finger/--joints`. |
| `tools/level_table.py` | Level → force table for effort-levels auto runs (`levels.json`, `levels.png`). |
| `tools/hand_monitor.py` | Read-only temperature and error-code monitor that prints `@@TEMP` every 2 s. The panel uses it while the hand is idle. |
| `tools/hand_home.py` | Opens the hand fully (all joints → 0) in about 3 s. |
| `tools/hand_jog.py` | `--finger F --joint J --delta D`: moves one joint a small step (\|D\| ≤ 0.3 rad). |
| `tools/hand_pose.py` | `capture --seconds S` (the glove drives the hand, then the pose is saved) / `goto`. |
| `tools/grip_demo.py` | Scripted grasp demo. `snap` saves a wrist image for choosing the ROI. `run --roi x,y,w,h` runs on the real hand (**the hand moves**). `run --mock --no-camera` runs without hardware. Keys: `s` add a level, `r` reopen, `g` regrasp, `o`/`q` release. If the panel is open, the script asks it to lend the hand (`/api/hand/lend`). |
| `tools/arm_weigh.py` | Experiment to see whether the follower's joint torques can weigh a held mass. It **only listens** on CAN (feedback frames 0x251–0x257). Subcommands: `record`, `fit`, and `log --hours H` (writes `arm_log_*.csv`). |
| `tests/` | Offline tests (§8). |
| `third_party/pyAgxArm` | Vendored AgileX SDK, used only if the env lacks it. |
| `third_party/wuji-retargeting` | Vendored retargeter, glove YAML configs (`example/config/adaptive_analytical_wuji_glove_{left,right}.yaml`) and the glove device class (`example/input_devices/wuji_glove_device.py`). |
| `runs/` | Recorded data. Gitignored (about 1.3 GB). |
| `backups/` | Manual snapshots from before git. Gitignored. |

### 5.2 Run-folder layouts (`runs/`, gitignored)

**`runs/demo_YYYYmmdd_HHMMSS/`**, a demo recorded from the panel (`server.py:582-743`, `cameras.py:192-247`, `episode.py`):

| File | Content |
|---|---|
| `<cam>.mp4` | One per camera (`wrist`, `global`, `global2`), mp4v, at the processed frame size. |
| `<cam>_frames.csv` | `frame,t_mono,t_unix`: capture time of each video frame. |
| `state.csv` | 50 Hz rows: `t_mono,t_unix,arm_state,arm_enabled`, `lead_q0..6`, `cmd_q0..6` (empty when not following), `meas_q0..6`, `hand_tgt_f{f}j{j}` ×20, `hand_tgt_age`, `hand_pos_*` ×20, `hand_eff_*` ×20, `kp{i}_{x,y,z}` (21 glove keypoints, m). |
| `meta.json` | Task, duration, per-camera frames, drops and actual fps, state rows and Hz, and a snapshot of `arm`/`hand`/`cameras` config. |
| `preview.mp4` | Created on first playback: the cameras side by side, H.264. |

All `t_mono` values use the host's CLOCK_MONOTONIC (V4L2 capture time for frames), so the videos and `state.csv` line up by `t_mono`.

**`runs/demo_*` from `tools/grip_demo.py run`** uses the **same prefix** but contains `meta.json`, `log.csv` (state, level, slip, temperature, finger offsets, effort and positions) and `frames/` (wrist JPEGs every 0.2 s). These runs also appear in the panel's playback list, but they have no video.

**`runs/grip_YYYYmmdd_HHMMSS/`** (`tools/grip_bench.py`):

| File | Content |
|---|---|
| `effort.csv` | About 200 Hz: `t_mono,t_unix,eff_f{f}j{j}` ×20, `pos_f{f}j{j}` ×20. |
| `scale.csv` | Per ZED frame: `frame,t_mono,t_unix,text,value` (`value` is empty when unreadable). |
| `merged.csv` | Per frame: `scale`, `scale_stable` and effort interpolated to the frame time. **Use `scale_stable` for analysis.** It drops LCD ghost frames: in layout mode it keeps every frame that was read; otherwise only readings held for at least 0.18 s and 3 frames. |
| `frames/NNNNNN.jpg` | Rectified display crop per frame, or the full left eye with `--save full`. |
| `meta.json` | ZED and OCR stats, the ROI used, effort Hz, the hand limits read back, auto config and result, and calibration. |
| `calibration.json` | Calibration settings for this run. |
| `markers.jsonl`, `segments.csv` | Segment markers and the per-segment results. Present only if segments were marked. |
| `temps.csv` | Joint temperatures every 1 s, when the hand is connected. |
| `auto.csv` | Program-auto only: `frame,t_mono,cycle,split,state,phase,offset,level`. |
| `fit.json/png`, `levels.json/png`, `scale_redecoded.csv`, `ocr_review/` | Written later by the review and analysis tools. |

**`runs/arm_log_YYYYmmdd_HHMMSS.csv`** (`tools/arm_weigh.py log`): one row every 50 ms with `t_mono,t_unix,tau1..tau7,q1..q7`. The torques are estimated by the drives from current, not measured by a sensor. `t_mono` is the same clock as the grip bench.

Also created: `runs/weigh_*/` (`meta.json`, `samples.jsonl`, `result.json` from `arm_weigh.py record`) and `runs/wrist_snap.png` (`grip_demo.py snap`).

---

## 6. Configuration

### 6.1 `config.json`

`teleop.py` reads it each time it starts. `server.py` reads the `cameras` section **once at startup**, so restart the panel after changing camera devices or sizes. The panel's zoom/trim controls rewrite this file.

**`arm`**

| Key | Default | Meaning |
|---|---|---|
| `leader_channel` / `follower_channel` | `can_leader` / `can_follower` | SocketCAN interface names. |
| `firmware` | `"auto"` | `auto` reads the firmware version to pick the driver. Any other value is passed straight to pyAgxArm as the driver ID. |
| `hz` | 100 | Rate of the follow loop. |
| `follower_cmd` | `"j"` | `j` = `move_j` (gentler, the default). `js` = MIT pass-through: more responsive but with a higher risk of impact, and the Chinese README says not to use it yet. |
| `speed_percent` | 100 | Follower speed percent, set at enable. |
| `max_joint_vel` | 3.0 rad/s | Hard velocity cap in FOLLOW. |
| `align_vel` / `align_tol` | 0.5 rad/s / 0.03 rad | ALIGN speed and the error at which FOLLOW starts. |
| `realign_tol` | 0.5 rad | A gap in FOLLOW larger than this sends the controller back to ALIGN. |
| `follow_err_tol` | 0.6 rad | Follower lag held this long (0.5 s) → PAUSED. |
| `track_fc` / `lookahead` | 8 Hz / 0.04 s | Tracking bandwidth and lag compensation. |
| `joint_sign` / `joint_offset` | all 1 / all 0 | Per joint: `follower = sign·leader + offset`. Set a joint's sign to −1 for mirrored mounting. The sign must be ±1. |
| `limit_margin` | 0.03 rad | How far inside the Nero joint limits the targets are clamped. |
| `leader_exit` | `"stay"` | `stay` leaves the leader in drag mode on exit. `normal` calls `set_normal_mode()` to hold position, but on firmware ≥ 1.12 that SDK call does nothing (`arm.py:179-181`). |

Hard-coded rather than configurable: leader stale at 0.1 s and relatch at 1 s (`motion.py:150`), and max acceleration 60 rad/s² (`motion.py:66`).

**`hand`**

| Key | Default | Meaning |
|---|---|---|
| `enabled` | true | `false` is the same as `--no-hand`. |
| `side` | `"left"` | Picks the retarget YAML and the glove data key. |
| `glove_sn` / `hand_sn` | set / `""` | An empty value means connect to the only device found. |
| `retarget_config` | `""` | YAML path relative to `third_party/wuji-retargeting/example/`. Default: `config/adaptive_analytical_wuji_glove_{side}.yaml`. |
| `lowpass_hz` | 5 | Cut-off of the hand controller's low-pass filter. |
| `hz` | 60 | Hand loop rate, clamped to 1–200. |
| `disable_joints` | `""` | Joints to disable, written as `"f,j;f,j"` with 0-based indices. Use it to mask a broken joint. |
| `effort_limit` | 1.5 A | Per-joint limit written to the hand at every connection (§4.11). |
| `effort_limit_auto` | 2.0 A | Upper bound used for program-auto bench runs only. |
| `wuji_root` | (absent) | Optional override for the `wuji-retargeting` folder. |

**`cameras`**: `sync_tol_ms` plus one object per camera. Every entry with a `device` is a camera, and `wrist` is the sync reference. **The ZED entry must be named `global`**, because the grip bench opens `cameras.global.device` (`tools/grip_bench.py:296`, `server.py:317`). Per-camera keys:

| Key | Meaning |
|---|---|
| `label` | Name shown in the panel and in `meta.json`. |
| `label_en` | English name shown when the panel is in English (falls back to `label`). |
| `device` | V4L2 path. Use the stable `/dev/v4l/by-id/...` or `by-path/...` links. |
| `fourcc` | Pixel format, e.g. `YUYV`. |
| `width` / `height` / `fps` | Requested capture mode. |
| `crop` | `none`, `left` or `right`. Takes one half of a side-by-side stereo frame (ZED). |
| `undistort` | `{f, k1, k2?, cx?, cy?}`: simple radial undistortion. |
| `rotate` | Clockwise rotation: 0, 90, 180 or 270. |
| `trim` | `[left, top, right, bottom]` fractions to cut off. Left+right and top+bottom must each be ≤ 0.8. |
| `zoom` / `zoom_center` | 1–4×, centre given as 0–1 fractions. |
| `sharpness` | V4L2 sharpness. |

### 6.2 `hand_pose.json`

This file is written by `tools/hand_pose.py capture` (the panel's 戴手套摆姿态). It contains `saved` (timestamp), `side`, `source: "glove"` and `position`: 5×4 joint angles in rad, measured on the **robot hand**, in the order root flexion / side swing / first knuckle / tip for each finger. `goto` clips the pose to 0.02 rad inside the joint limits.

### 6.3 `grip_bench_roi.json`

| Key | Meaning |
|---|---|
| `corners` | 4 pixel points around the digits in the ZED left-eye image. |
| `mode` | ZED mode used at calibration (`2k15`, `1080p30` or `720p60`). Recordings use the same mode. |
| `digits` / `decimals` | Total digit count including blank high digits, and the number of decimals. `digits: 0` means generic auto-detection. |
| `layout` / `layout_from` | Added by OCR training: digit cells, shear, polarity and thresholds, plus the run they were learned from. When present, recognition uses layout mode. |

Saving new corners (panel step A or `grip_bench.py --calibrate`) rewrites the file without `layout`, so you have to train again.

---

## 7. HTTP API (`server.py`)

Every response is JSON (`{ok, msg, …}`) unless noted otherwise. `msg` is Chinese; most messages also have an English `msg_en`, and translated state fields work the same way (`reason_en`, `source_en`, `label_en`, …). **There is no authentication**, so keep the default `127.0.0.1` bind.

| Method | Path | Body / query | Purpose |
|---|---|---|---|
| GET | `/`, `/index.html` | | Panel page. |
| GET | `/api/state` | `?since=<log seq>` | Snapshot: teleop process and `status`, new log lines, `can`, `cam`, `bench`, `demo`, `hand_temp`. |
| GET | `/cam/<name>.mjpg` | | MJPEG preview stream, capped at 15 fps. |
| GET | `/api/demo/list` | | The latest 30 demos. |
| GET | `/demo/video/<demo_name>.mp4` | | `preview.mp4`, with HTTP Range support. |
| GET | `/bench/snapshot.jpg`, `/bench/roi.jpg` | | The latest ZED snapshot and the rectified display crop. |
| GET | `/bench/review/fit.png`, `/bench/review/ocr.jpg` | | Review plot and the reading-check sheet. |
| POST | `/api/can_up` | `{password}` | Run `tools/can_up.sh` through sudo. |
| POST | `/api/start` | `{mode: all\|arm\|hand, mock}` | Start `teleop.py`. **This auto-enables the arms.** |
| POST | `/api/toggle` | | Pause/resume (sends Enter). |
| POST | `/api/enable` / `/api/disable` | | Sends `e` / `d`. **Disable drops the follower.** There is no server-side confirmation. |
| POST | `/api/stop` | | Sends `q`, then terminates after 3 s. |
| POST | `/api/cam_start` / `/api/cam_stop` | | Open or close the cameras. Stop is refused while a demo is recording. |
| POST | `/api/cam_view` | `{name, zoom, cx, cy, trim}` | Change a camera's zoom and trim. Writes `config.json`. |
| POST | `/api/demo/start` / `/api/demo/stop` | `{task}` / – | Start or stop a demo recording. |
| POST | `/api/demo/preview` | `{name}` | Build `preview.mp4` if needed and return its URL. |
| POST | `/api/demo/discard` | `{name}` | Delete the recording just made (only that one). |
| POST | `/api/bench/snapshot` | `{mode}` | Grab a ZED frame for calibration. |
| POST | `/api/bench/roi` | `{corners, digits, decimals}` | Save the ROI. |
| POST | `/api/bench/start` / `/api/bench/stop` | `{drive, duration, calibration, auto}` / – | Start or stop a bench recording. |
| POST | `/api/bench/segment` | `{action: start\|end, cycle, phase, split}` | Mark a stable segment. |
| POST | `/api/bench/train` | | Train OCR on the latest grip run. |
| POST | `/api/bench/review` | | Run the review tools on the latest auto run. |
| POST | `/api/hand/home` | | `tools/hand_home.py` |
| POST | `/api/hand/jog` | `{finger, joint, delta}` | `tools/hand_jog.py` |
| POST | `/api/hand/pose` | `{action: capture\|goto, seconds}` | `tools/hand_pose.py` |
| POST | `/api/hand/lend` | `{seconds}` | The panel stays off the hand for N s (max 1800); 0 takes it back. `tools/grip_demo.py` uses this. |

---

## 8. Testing

The tests are offline. They use synthetic data or fakes and never open CAN, cameras, USB devices or the network. The `wuji` env has **no pytest**, but every test file can be run directly:

```bash
cd /home/chang/Desktop/master-slave
for f in tests/test_*.py; do PYTHONPATH=. python "$f" || break; done
```

`PYTHONPATH=.` is needed because `tests/test_calibration.py` imports `calibration` without adding the project root to the path.

| File | Covers | Tests |
|---|---|---|
| `test_follow.py` | Follow state machine, joint map | 8 |
| `test_autopress.py` | Auto-press levels, aborts, effort-sum and temperature limits, config validation | 14 |
| `test_gripdemo.py` | Grasp demo levels, slip handling, limits, release, regrasp | 13 |
| `test_calibration.py` | Units, tare, segment quality rules | 10 |
| `test_calibration_record.py` | End-to-end `grip_bench.record()` with a fake camera and hand, writing to a temp dir | 1 |
| `test_sevenseg.py` | OCR (LED and LCD, blur, fixed digits, learned layout, stable mask) | 8 |
| `test_slip.py` | Slip detector | 7 |
| `test_cam_sync.py` | Pairing offsets, motion-lag estimate | 4 |
| `test_arm_weigh.py` | CAN frame decoding, weighing analysis (no socket) | 5 |

All 70 pass with the `wuji` env. If pytest is installed, the files are written to be collected by `python -m pytest tests -q` from the repo root (plain `test_*` functions and `unittest` classes), but that hasn't been run here.

For a no-hardware run of the whole teleop chain, use `python teleop.py --mock --auto-start --duration 6`.

---

## 9. Troubleshooting

Each item matches a message in the code.

| Message (abridged) | Where | Meaning and fix |
|---|---|---|
| `CAN 接口没拉起: 先运行 bash tools/can_up.sh` | `teleop.py:358-359` | The interface is missing or down. Run `can_up.sh` or use the panel's CAN button. |
| `❌ 应为 2 个(主臂+从臂)` / `不在 MAP 表, 跳过` | `tools/can_up.sh` | An adapter is unplugged, or its serial isn't in `MAP`. Check with `--list` and edit `MAP`. |
| `需要 sudo 密码(或密码不对)` | `server.py:174` | Enter the sudo password in the panel's password field. |
| `使能超时: 检查 CAN 接口名、波特率、臂是否上电` | `arm.py:107-108` | No enable acknowledgement. Check the interface name, 1 Mbps and arm power. |
| `⚠ 读不到固件版本(臂没上电/CAN 不通?), 回退` | `arm.py:82` | Firmware query got no answer, so the default driver was used. Check power and CAN. A leader that is already in drag mode doesn't answer this query; `arm.py` then tries the v112 leader frames. |
| `主臂没有关节角反馈: …是否进入了拖动模式` / `从臂没有关节角反馈` | `teleop.py:240, 242` | No fresh joint feedback within 5 s of enabling. |
| `退不出主臂拖动模式。请给这台臂断电重启后再试` | `arm.py:175-177` | The follower arm is stuck in leader (drag) mode. Power-cycle it. If it boots back into leader mode, the vendor tool has to reset its role. |
| `[follow] 拒绝开始: 从臂未使能` / `拒绝恢复: 主臂没有新鲜反馈` | `teleop.py:122, 124` | Enable first, or check the leader's feedback. |
| `从臂实测位落后指令 … 持续 0.5s(未使能/被卡住/碰撞?)` | `teleop.py:171` | Watchdog → PAUSED. Check for a collision, a blocked arm or lost enable. |
| `主臂断流 >1.0s, 需人工恢复(回车)` | `motion.py:190` | The leader feedback was lost too long. Fix it, then resume. |
| `CAN 下发卡顿 …ms, 从实测位重新并拢` | `teleop.py:145` | A CAN send stalled. Following re-aligns by itself. |
| `连不上手套 … 固定 IP 192.168.1.100 … sudo ip addr add 192.168.1.10/24 dev enp0s31f6` | `hand.py:45-49` | The PC's wired NIC needs a 192.168.1.x address; `ping 192.168.1.100`. |
| `连不上 Wuji 灵巧手: USB 没插好/没上电, 或正被别的程序…占用` | `tools/grip_bench.py:219`, `tools/hand_*.py` | Only one program can hold the hand. An idle panel holds it for temperature reads. Stop teleop, stop the panel, or start 仅臂 (arm only) in the panel. `grip_demo.py` borrows the hand automatically. |
| `hand.effort_limit=… 不合理(固件允许 0–3.5 A)` / `effort 上限没写进去` | `hand.py:67, 71` | Invalid limit, or the read-back doesn't match. The hand is not enabled. |
| `重定向配置不存在` | `hand.py:35` | Bad `hand.retarget_config` or `hand.side`. |
| `打不开 <device>(没接上, 或被别的程序占用)` / `读帧失败(线松了/被拔掉?)` | `cameras.py:55, 90` | The camera is missing or busy. The tile retries every 1 s. |
| `打不开 ZED(...)…(先在网页面板里关闭摄像头)` / `ZED 不支持 WxH@fps` | `tools/grip_bench.py:88, 98` | Close the camera preview before using the bench CLI, or recalibrate in a supported mode. |
| `机械臂程序正在占用灵巧手: 先在第 2 步点「停止并退出」, 或选「不连手」` | `server.py:282` | Bench recording with the hand needs `teleop.py` stopped (any mode). |
| `程序自动录制要先训练识别（B 区）` / `…要先选仪表单位` | `server.py:277-280` | Do step B and select a unit. |
| `识别只学到 N 位, 显示屏设的是 M 位` | `tools/grip_bench.py:281`, `tools/ocr_train.py:53` | The ROI cuts off the highest digit. Redo the corners with room on the left, record readings above 1000, and retrain. |
| `这段录制用的标定框和当前的不一样` | `tools/ocr_train.py:43` | The corners changed after that recording. Record again with the current ROI. |
| `走到行程上限还没碰到秤` / `N 秒读不到秤读数` / `开始时秤上已有读数` | `autopress.py:286, 262, 276` | Auto-press aborted. Check the start pose, the press direction, whether the scale is lit and zeroed, and the OCR. |
| `遥操作没在运行: 先在第 2 步启动` / `有相机没出画面, 没开始录` | `server.py:602, 617` | A demo needs teleop running and every camera producing images. |
| `这台电脑没装 ffmpeg, 做不了回看视频` | `server.py:725` | Install `ffmpeg` to enable demo playback. |
| `没收到手套数据, 姿态没有保存` | `tools/hand_pose.py:68` | The glove is off or out of range during capture. |

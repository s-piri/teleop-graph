# Handover: adapting master-slave into the graph

Date: 2026-12-08. Status: research done, nothing implemented yet. This branch
adds a copy of master-slave and this note.

## What was asked

- Turn parts of master-slave, the lab's working teleop, into nodes in this
  graph, cameras included. The work will use the lab PC and its cameras.
  Dual arms come later.
- The framework is not GELLO-only. Any input node may publish
  `teleop/joint_target`: a Nero leader arm, a GELLO, VR or the fake leader.
  The gate and the arm driver never know which one is in use.

## master-slave

`reference/master-slave/` is a verbatim copy of every tracked file of
`~/Desktop/master-slave` on the lab PC at commit `f7f8ab2`. Its `runs/`
(recordings, about 1.3 GB) and `backups/` were not copied and stay on the lab
PC. The copy is reference only: do not edit it. Colcon skips it
(`reference/COLCON_IGNORE`), ruff excludes it, and pytest does not collect it.
`reference/master-slave/README.en.md` is the full guide.

The user ran a teleop test with its web panel on 2026-12-08, and it works.

What it is: one Python process with no ROS, built on pyAgxArm, in the conda
env `wuji` (Python 3.12).

- **Leader:** a second Nero arm in zero-force drag mode, moved by hand.
- **Follower:** `move_j` at 100 Hz. `motion.py` first moves the follower
  slowly from its measured pose to the leader (0.5 rad/s), then follows with a
  critically damped tracker plus 40 ms lookahead.
- **End effector:** a Wuji 20-DOF hand, driven by a Wuji glove through
  `wuji-retargeting` at 60 Hz. There is no gripper.
- **Cameras** (`cameras.py`, `config.json`): a D405 on the wrist (UYVY
  1280×720, rotated 270°); a ZED (left eye cropped from 4416×1242, with lens
  undistortion); and a third UVC camera (1920×1080, edges trimmed). All run
  at 15 fps and are opened by V4L2 path. Frames are stamped with the V4L2
  capture time, and fall back to arrival time if that is implausible.
- **Web panel:** `server.py` and `static/index.html`.

## Measured from its one recorded teleop demo

The demo is `runs/demo_20261130_202657` on the lab PC: "PUT BOTTLE ON BOX",
28 s, arm and hand, FOLLOW throughout. These are rough numbers from one demo.

| | Value |
|---|---|
| Leader peak speed | 1.76 rad/s (J7); 95th percentile 0.9 |
| Leader → command lag | about 0 (the lookahead cancels the tracker's lag) |
| Leader → measured lag (J4) | about 95 ms |
| Command − measured | max 0.21 rad (J4), 95th percentile 0.09; over 0.1 rad in 8.5% of samples |

Against `nero.yaml`: a `max_speed` of 0.3 rad/s is about a sixth of what the
operator used. With the arm about 0.095 s behind, a `max_lead` of 0.1 rad
caps a healthy arm at about 1.05 rad/s even with unlimited `max_accel`, and
at 0.42 rad/s at 1.5 rad/s². This demo would have shown `waiting for the arm`.

## Where it differs from this repository's design

- **Leader:** a full Nero arm, not a GELLO.
- **End effector:** the Wuji hand. The contract's one gripper entry in metres
  does not fit it, and the gate rejects a message that lacks a joint from the
  config. So a real-arm config needs either no gripper entry or a hand topic
  of its own.
- **J6 upper limit:** pyAgxArm's preset is 0.960 rad (55°); the URDF value in
  `nero.yaml` is 0.873 rad (50°). Week-1 item 13 settles which one the
  firmware enforces.
- **Safety choices this repository rejects:**
  - Its Disable button, `d` key and `POST /api/disable` call the SDK's
    `disable()`, and the arm drops.
  - Pause just stops sending, so the firmware finishes the last `move_j`
    target. That is the gap `max_lead` bounds here.
  - It has no deadman.
  - Feedback age is judged with `time.time()` against SDK stamps, not by
    monotonic receipt time.

## Lab PC facts (hostname chang-OptiPlex-SFF-Plus-7010)

- Ubuntu 22.04.5, with ROS 2 Humble desktop at `/opt/ros/humble`. `~/teleop_ws`
  does not exist yet.
- Conda's base env is active in shells, so `python3` is Miniconda's 3.13.
  ROS needs `/usr/bin/python3` (3.10). Use `conda deactivate` before
  `scripts/wsl_test.sh`, or call `/usr/bin/python3` explicitly.
- `/usr/bin/python3` has pytest 6.2.5 (this repository needs 8.1 or later),
  numpy, PyYAML, matplotlib, OpenCV 4.5.4 and tkinter. It has no pip, ruff,
  rosbags, python-can or pyAgxArm.
- `python3-pip` is not installed. Installing it takes `sudo apt install
  python3-pip`. Then:
  `python3 -m pip install --user "pytest>=8.1" ruff==0.17.6 rosbags==0.11.11 python-can==4.6.1 reference/master-slave/third_party/pyAgxArm`.
  The apt `python3-can` (3.3.2) is older than pyAgxArm's minimum of 3.3.4.
- There are two `gs_usb` CAN adapters, `can0` and `can1`, both down. master-slave's
  `tools/can_up.sh` renames them `can_leader` and `can_follower` by USB serial
  number, at 1 Mbps.
- This machine's SSH key logs in to GitHub as AmperZDH, not s-piri. HTTPS has
  no saved credentials.
- The pure tests pass in a venv built from `requirements-dev.txt`.

## pyAgxArm notes for the nodes

- The Nero driver is chosen by firmware version: up to 1.10 the default
  driver, 1.11 v111, 1.12 and later v112. `arm.py:detect_firmware` has the
  logic.
- An arm already in drag mode does not answer the firmware query. It
  broadcasts leader frames that only the v112 driver parses.
- On 1.12 and later, `set_normal_mode()` does nothing. `enable()` calls
  `set_normal_mode()` whenever enabling fails.
- `get_joint_angles()` and `get_leader_joint_angles()` assemble 7 angles from
  4 CAN frames. The stamp is that of the joint-7 frame, which is python-can's
  `Message.timestamp` (receive time). master-slave treats it as wall-clock
  seconds.
- `move_j` first sends a mode frame if needed, then the joint frames.
  `move_js` (MIT) is marked by the SDK as extremely high risk.
- The vendored copy differs from the one installed in `wuji` only in
  `can_comm.py`, where it counts and logs dropped transmit frames. That is
  useful for the jitter work.
- Never call `disable()` (see `AGENTS.md`).

## Proposed design (not started)

**`teleop_nero`**

- `nero_sdk.py`: a ROS-free wrapper adapted from `arm.py`. It covers firmware
  detection, leader-frame detection, enabling in place (including getting
  out of leader mode), and reading the newest sample with its stamp. It
  imports pyAgxArm lazily and never disables.
- `joint_map.py`: per-joint sign and offset from leader to follower joint
  names. No clamping: the gate owns the limits.
- `leader_node`: publishes `teleop/joint_target` only for new, fresh leader
  samples, so a dead leader goes stale at the gate instead of being repeated.
  The stamp is the CAN receive time. It offers a Trigger service to enter
  drag mode; this is a deliberate action, and the operator holds the arm.
- `driver_node`:
  - Subscribes to `gate/joint_command` (depth 1).
  - Sends the newest command by `move_j` at `command_rate_hz` (100, as
    master-slave does), only while that command is under 200 ms old and the
    arm reports itself enabled.
  - Publishes `feedback/joint_states` for each new sample.
  - Offers a Trigger service to enable the arm.
  - Never disables, and leaves the arm enabled on exit.

**`teleop_cameras`**

- A config loader and validator, taken from the `cameras` section of
  master-slave's `config.json`.
- The processing chain from `cameras.py`: crop, undistort, rotate, trim,
  zoom.
- A V4L2 capture thread: buffer size 2, `cv2.setNumThreads(1)`, and V4L2
  timestamps with the fallback.
- One node per camera. It publishes `sensor_msgs/CompressedImage` (JPEG) on
  `/cameras/<name>/image_raw/compressed`. The stamp is the capture time,
  converted from the monotonic clock to ROS time.

**Config and launch**

- A real-arm config with 7 joints and no gripper (for example
  `nero_no_gripper.yaml`), with the same low starting limits.
- A per-arm launch (namespace, CAN channels, config), included twice for
  dual arms; a cameras launch.
- The sync checks in `cameras.py` (`pair_offsets`, `motion_lag`) could move
  into `teleop_analysis` as an offline check on bags.

## Open decisions

1. **Deadman on this rig.** It has none, and nothing moves without one.
   Holding the leader takes both hands, so a foot pedal fits best. Until
   there is one, a small Tk window could serve that counts as pressed only
   while a key or the mouse button is held (tkinter is installed).
2. **The Wuji hand:** now or later. It needs a contract change (20 joints, or
   its own topic). Its SDKs (`wujihandpy`, `wuji_sdk`) live in the Python 3.12
   conda env, while Humble is 3.10, so it needs a bridge or a rebuild.
   Recommended: later.
3. **Starting limits on the real arm,** against the demo numbers above. This
   is a bench and supervisor decision.
4. **Update `docs/design.md`:**
   - our own pyAgxArm driver instead of the vendor node;
   - inputs are not GELLO-only;
   - the end effector is a Wuji hand, not a gripper;
   - camera nodes are our own, not standard drivers.

## Next steps

1. On the lab PC, install `python3-pip`, then the packages above. Build with
   `scripts/wsl_build.sh` (with conda deactivated).
2. Write `teleop_nero` with fake-SDK tests. No test may open CAN.
3. Write `teleop_cameras` with tests on synthetic frames.
4. Write the real-rig launch files, then try it at the bench under
   supervision at low limits, with the arm supported.

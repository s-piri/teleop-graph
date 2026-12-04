# GELLO teleoperation and episode recording for the AgileX Nero, on ROS 2

Date: 2026-12-04, revised 2026-12-05
Status: approved by the author on 2026-12-05.
Context: a University of Sydney Vacation Research Internship (VRI) project.
Deadline: presentation and poster on Monday 15 February 2027. No live
demonstration is required.

This document lives in the `quest-lerobot` repository only until the new
repository exists. It describes a separate project and moves there once
approved.

## Purpose

The lab needs a way to teleoperate its arms and record episodes for training
VLA/VLM models. It asked for a GELLO: a small, hand-moved copy of the robot
arm whose joint angles are read and sent to the real arm. The lab had one
working before and reports that the arm jittered.

Two arms are in scope. The AgileX Nero (seven joints) is on the bench now and
is the main target. A Flexiv Rizon arrives around mid-December.

A GELLO has two costs: a new one must be built for each arm, and the operator
must stand next to the robot. A VR controller has neither, so VR is a second
input for the same job, added if time allows. The system is therefore built
so the input device, the processing and the arm can each be swapped without
touching the others.

The work is a fresh build, not a repair of the lab's old GELLO software. A
rebuild leaves documentation behind and lets the jitter be measured stage by
stage. The result may be moved into the lab's repository later.

## Goals

By 15 February:

1. One Nero follows a new seven-joint GELLO smoothly and safely.
2. Episodes are recorded with cameras and converted to a LeRobot dataset that
   loads with the LeRobot library.
3. The jitter is measured and its cause is shown with plots, whether or not
   it is fully removed.
4. Someone else in the lab can set the system up from the documentation.

"Smoothly" in goal 1 is judged three ways: how far the arm's measured
position lags the target during a steady move, how much the arm vibrates
while the leader is held still, and whether the lab's supervisor accepts a
pick-and-place done with it. The two numbers are fixed after the week 2
baseline, when it is known what the arm can do.

Goal 3 is about this new system on the Nero. The old leader has six joints
and so drove a different arm. If the old setup can still be run, one
recording of it for comparison is a bonus, not a goal.

The four goals fill the available hours (see Constraints). Two further
pieces are designed for but not scheduled:

- The Flexiv Rizon as a second output.
- A Quest VR controller as a second input.

One of them is started only if the Nero is following the leader by the end
of week 4. Otherwise both appear on the poster as next steps, with the fake
leader and fake arm as the evidence that inputs and outputs swap.

## Non-goals

- A drag-and-drop graph editor in the style of ComfyUI. The system is a graph
  of separate nodes, and launch files do the wiring. An editor can be added
  on top later without rework.
- Training a model. The deliverable is a dataset that training code can read.
- Two arms at once. Names are namespaced per arm so it can be added.
- Force feedback to the operator's hand.
- A real-time kernel. Timing is measured first; a real-time kernel is a
  response to a measured problem, not a starting point.

## Anti-goals

These would make the project a failure even if it runs:

- The arm jumps when the operator takes control.
- Jitter is hidden by heavy filtering that adds lag, with no measurement of
  what caused it.
- Recorded "state" contains commands, or recorded "action" contains
  measurements.
- Only the author can install or calibrate it.

## Constraints

- **Time.** 16 to 20 hours a week for about eight working weeks: roughly
  145 hours in total. There are ten calendar weeks from 7 December to
  12 February; two are assumed lost to the university's end-of-year closure
  and slack. The closure dates are to be confirmed.
- **Experience.** The author used ROS 1 about ten years ago and has not used
  ROS 2. The ideas carry over; a few days are budgeted for the differences.
- **ROS release.** ROS 2 Humble. AgileX's driver lists Humble and Jazzy as
  passing, and Flexiv's driver supports Humble.
- **Robot-side computer.** A working Ubuntu PC in the lab is the first
  choice, because it is what the lab will keep using and it avoids two
  Jetson problems described below. Its Ubuntu version is not yet known.
  Humble installs directly on Ubuntu 22.04. On any other version it runs in
  a container, which also leaves the lab's machine unchanged and makes the
  setup repeatable. The author's Jetson Orin Nano (JetPack 6, Ubuntu 22.04,
  250 GB NVMe drive) is the fallback.
- **Development computer.** Windows 10. ROS work happens over SSH on the
  robot-side computer, and in WSL2 with Ubuntu 22.04 for anything that needs
  no hardware.
- **Leader hardware.** The lab's old six-joint GELLO exists. A seven-joint
  one must be designed and 3D printed. The supervisor orders parts and has
  asked that the lab's existing Dynamixel servos be used. Their model and
  number are not yet known. The author also owns some Feetech STS3215
  servos.
- **Flexiv licence.** Streaming joint commands to the Rizon needs Flexiv's
  Professional RDK licence. Which licence the lab bought is not yet known.
- **Lab repository.** Access is requested but not yet granted. Nothing here
  depends on it.

## Approaches considered

1. **LeRobot plugins.** A Nero driver and a GELLO input written as LeRobot
   plugins, recorded with LeRobot's recorder. This gives the training format
   directly and LeRobot already reads Dynamixel leader arms. Its control loop
   ticks at camera rate, so the Nero driver would need its own faster thread,
   and swapping or branching stages means writing code.
2. **Extend the GELLO project's own software.** Quickest to first motion. It
   is probably what the lab ran when it saw jitter, it has its own recording
   format, and VR has nowhere to plug in.
3. **ROS 2 node graph. Chosen.** Each stage is a node and each connection is
   a topic. Inputs and outputs are swapped by starting different nodes. Both
   arm vendors ship ROS 2 drivers. Live plotting and 3D viewing come with the
   ecosystem and are what the jitter work needs. The costs are that recording
   goes through ROS bags and a conversion step, that it runs on Linux only,
   and that ROS 2 does not remove jitter merely by being used.

The author chose ROS 2 for the swappable graph. The graph editor was dropped
from scope for the reason given under non-goals.

## The graph

```text
[GELLO leader] ──┐
[fake leader]  ──┼─> joint_target ─> [gate] ─> joint_command ─> [Nero driver | fake arm | later: Flexiv]
[later: VR+IK] ──┘                      ▲                              │
                                        └────── joint_states ◄─────────┘
[cameras] ──────────┐
                    ├─> [episode recorder] ─> bag per episode ─> [converter] ─> LeRobot dataset
all topics ─────────┴─> [live plots and 3D view]
```

### The three joint topics

Swapping only works if every input and every arm agrees on these. All three
are `sensor_msgs/JointState`, in a namespace per arm (for example `/nero`).
Joint names and sign conventions are those of the follower arm's URDF. Arm
joints are in radians. The gripper is one extra entry, as jaw opening in
metres.

| Topic | Meaning | Published by | Stamp |
|---|---|---|---|
| `teleop/joint_target` | Where the operator asks the arm to be | any input node | when the input was read |
| `gate/joint_command` | What is actually sent to the arm | the gate | when it was sent |
| `feedback/joint_states` | Where the arm measures itself to be | the arm driver | when it was measured |

Target, command and measurement are never merged or substituted for each
other. This rule is carried over from the `quest-lerobot` project, where it
is the basis of trustworthy recordings.

An input node is responsible for converting its device into follower joint
angles. The GELLO node does this with a per-joint sign and offset. A later VR
node does it with inverse kinematics. Nothing after the input node knows
which device is in use.

### Nodes

**GELLO leader node.** Reads all eight servos (seven joints and the gripper
trigger) in one bus transaction at a steady 100 Hz or better, applies the
calibration, and publishes `joint_target`. The USB adapter's latency timer
and the servo baud rate are set explicitly, because their defaults are a
known source of slow, uneven reads.

**Fake leader node.** Publishes scripted targets: holds, slow sine waves,
steps, or a replayed recording. It exists so that the arm's response can be
measured without a human hand in the loop, and so that the whole graph runs
before the leader is printed.

**Gate.** The only node allowed to command the arm. It runs at a fixed rate,
200 Hz to begin with, independent of how fast targets arrive. Its rules:

- It starts disarmed and sends nothing until the operator arms it by a
  deliberate action.
- While armed, the arm follows only while the operator holds a deadman
  control. Releasing it holds the arm in place. The deadman's state arrives
  as its own topic with the same 200 ms staleness rule as targets, so a
  dead pedal or a lost connection counts as released.
- The first command after arming, and after each new press of the deadman,
  equals the arm's measured position.
- The command then approaches the target under per-joint speed and
  acceleration limits. If the leader and the arm disagree when control is
  taken, the arm catches up at limited speed; it never jumps.
- Joint limits refuse motion further out. They never pull the arm inward on
  their own.
- If targets stop arriving for 200 ms, the gate holds the last command. If
  measurements stop arriving, it stops and stays stopped until cleared.
- A stop is latched: it is cleared only by a deliberate action while
  disarmed.
- It publishes its state (disarmed, catching up, following, holding,
  stopped, and why) so that the operator and the recording both have it.

The gate's logic is a plain Python module with no ROS imports, tested with a
fake arm that lags and stalls. The ROS node is a thin wrapper around it.
Smoothing lives in the gate so that there is exactly one place where the
command is shaped.

**Nero driver.** Start with AgileX's own ROS 2 node, `agx_arm_ctrl` from
`agx_arm_ros`, with topics remapped to the contract above. It accepts joint
commands on `/control/joint_states`, publishes measured joints at 200 Hz by
default, and offers enable, control-gate, emergency-stop and home services.
Write a replacement on the `pyAgxArm` SDK only if measurement shows the
vendor node is the bottleneck.

The vendor node has two command paths, and choosing between them is part of
the jitter work:

- The default path uses the SDK's `move_j`, in which the arm's firmware
  moves toward the newest target under its own speed setting.
- `fast_mode` uses `move_js`, which the SDK describes as having no smoothing
  and no trajectory planning, and marks as high risk. On this path all
  smoothing is the gate's responsibility.

**Fake arm.** Subscribes to `joint_command` and publishes `joint_states`
from a simple lagging model. It lets the full graph, the recorder and the
tests run on any Linux machine with no robot.

**Cameras.** Standard ROS 2 camera drivers publishing compressed images.

**Episode recorder.** Starts and stops one ROS bag per episode on an operator
action, and stores the task description, the input device, the operator and
a success mark with it. It records the three joint topics, the gate state
and the compressed images.

**Converter.** An offline program, run after recording and not while the
arm is being driven, that turns bags into a LeRobot dataset at a fixed frame rate. In the
dataset, `observation.state` is the measured joints and gripper, and
`action` is the command that was sent. The operator's target is kept as an
extra column. An existing converter (for example `rosetta`) is used if it
passes a check on real bags; otherwise a small one is written.

**Live view.** Foxglove or RViz, showing the arm's measured pose and the
target pose from the URDF, with time plots of any topic.

**Timing analysis.** A program that reads a bag and produces the jitter
plots described below.

## Safety

The Nero's URDF gives each joint an effort limit of 100 N·m. It can injure.

- No automated test connects to or moves the real arm. Tests use the fake
  arm.
- The lab has few safety rules of its own, and most of its robots have no
  emergency stop button in the power circuit. This project therefore sets
  its own rules, listed here, and treats them as part of what it delivers.
- An emergency stop switch in the Nero's power supply has been requested
  from the supervisor, with a parts list. Whether it is safe to rely on
  depends on the power-cut check below.
- Until it is fitted, the working stop is in software: a deadman control
  the operator must keep held for the arm to follow. Releasing it makes
  the gate hold the arm in place at once. A separate stop action latches,
  as described under the gate.
- The gate holds its command, and an arm that trails the command keeps
  moving toward it. So the gate refuses motion that would take the command
  further than a per-joint bound (`max_lead`, 0.1 rad to begin with) from
  the arm's newest measured position: releasing the deadman or a stop
  leaves the arm at most that far to travel, even when the arm is slower
  than the gate's limits or not moving at all. Like the joint limits, the
  bound never moves the command toward the measurement on its own, so a
  wrong or sagging measurement cannot move the arm. The gripper has no
  bound, because a jaw stalled on an object is normal.
- A software stop cannot act if the computer or the driver hangs. So while
  there is no switch in the power circuit, the plug or the supply's own
  switch stays within the operator's reach, and speed limits stay low.
  They are raised only once the hardware switch is fitted.
- A second person is present for first motions and whenever a speed limit
  is raised.
- First motions use low speed limits, raised only after a supervised check.
- The SDK's `disable` lets a raised arm drop. Nothing in this system calls
  it on a fault. Faults hold position.
- The vendor's emergency stop holds the current position; the SDK's
  electronic emergency stop lets the arm descend slowly with damping. Which
  is used for which fault is decided at the bench and written down.
- The vendor notes that exiting its node does not disable the arm. Shutdown
  therefore closes the vendor's control gate first, and the procedure for
  powering down is documented.
- The software watchdog cannot act if the computer stops. That case is
  covered by the physical power cut, and is stated in the operator
  documentation.
- What the Nero does when power is removed is established before anything
  else: whether its joints are braked or the arm falls. If it falls, the
  power cut is itself a hazard, and early motion is kept low over a padded
  surface with the workspace restricted until a better stop is arranged.

## Finding the jitter

The reported jitter is treated as a question to answer with measurements.
Every message carries a time stamp from the stage that produced it, so one
recorded bag shows where unevenness enters.

Candidate causes, each with the test that separates it:

| Candidate | Test |
|---|---|
| Leader read slowly or unevenly over USB | Histogram of the gap between leader reads, before and after setting the latency timer and baud rate |
| Servo encoder steps (0.088° per count) passed through unfiltered | Hold the leader still and look at the target's noise |
| Coarse targets sent on the unsmoothed `move_js` path | Fake leader sine wave on `fast_mode`, with and without gate smoothing |
| Firmware stop-and-go on the `move_j` path at a low speed setting | Same sine wave on the default path at several speed settings |
| Uneven Python loop timing | Histogram of the gate's tick period under load |
| CAN adapter or bus delays | Gap between command sent and the arm's measured response |
| Camera recording stealing CPU | All of the above with cameras and recording on and off |
| Leader friction or play amplifying hand tremor | Compare a hand-moved target with a fake-leader target of similar speed |

The fake leader makes most of these tests possible before the new leader
exists, and without an operator's hand as a variable. The output is a short
written report with plots, which is goal 3.

## The seven-joint leader

AgileX publishes the Nero's URDF in its `agx_arm_urdf` repository. The arm
is a plain shoulder–elbow–wrist chain with no sideways offsets:

| Joint | Role | Range |
|---|---|---|
| 1 | shoulder turn | ±155° |
| 2 | shoulder lift | ±99.7° |
| 3 | upper-arm roll | ±157.6° |
| 4 | elbow | −57.9° to 122.6° |
| 5 | forearm roll | ±157.6° |
| 6 | wrist bend | −42° to 50° |
| 7 | wrist side bend | ±90° |

The wrist is roll, bend, side bend, like a human wrist. Worked out from the
URDF, the axes of joints 5, 6 and 7 are at right angles to one another at
the zero pose, so joint 7 is not a roll about the tool. This matters twice.
The GELLO project's seven-joint Franka leader ends in a roll, so its wrist
cannot be copied; joints 1 to 5 follow the same pattern and can be. And the
Rizon is believed to end in a roll as well, which would mean one leader
cannot serve both arms.

The upper arm is 0.310 m and the forearm 0.270 m, which gives 0.58 m from
shoulder to wrist. A reseller's page lists different ranges for joint 2, so
the ranges above are checked against the arm's own firmware limits before
the leader's end stops are designed.

Design intent:

- Same joint order and axis directions as the Nero, scaled down. Half scale
  is the starting point: links of about 155 mm and 135 mm.
- Printed on the lab's Bambu Lab P2S, with the author's Creality Ender-3
  V3 SE at home for trial parts. Every part fits the smaller of the two
  beds, 220 mm square, so either printer can make any part.
- The lab's existing Dynamixel servos as joint sensors, reusing the GELLO
  project's printed joint parts where they fit. Eight are needed: seven
  joints and the gripper trigger. If the old leader is the only source, it
  has to be taken apart, so the leader node is written and timed against it
  first, while it still works. If it yields only seven, one more is
  requested, or the gripper trigger is added last.
- The printed parts are designed for one servo model only. The author's
  STS3215 servos are a different size and speak a different protocol, so
  they are not designed in. They are a fallback for trying a single printed
  joint if the Dynamixels are delayed.
- End stops no wider than the follower's ranges. Joint 6 is narrow and is
  the one most likely to be over-driven by hand.
- Some support against gravity at the shoulder lift and elbow, as GELLO
  does with springs, so the leader stays where it is left.
- A calibration procedure using a reference pose that both leader and
  follower can be put in, giving each joint's sign and offset. The result
  is stored in a file tied to that leader. A fitted calibration is checked
  under supervision at low speed before it is trusted.

Whether one leader can serve both the Nero and the Rizon is decided by
comparing the two URDFs. If the joint order and axis directions match, the
same leader works with a different calibration file even though the
proportions differ. The wrist finding above suggests they do not match, in
which case the Rizon needs its own leader or at least its own wrist. That
is the cost VR avoids, and is worth stating on the poster.

## Recording and storage

The lab wants a general data collection platform, not data for one named
model. The bag of each episode is therefore the master record and is kept:
it holds every topic at its own rate with its own time stamps. The LeRobot
dataset is one export from it, and the converter's frame rate, camera
choice and action definition are settings, so a different training setup
later means converting again, not recording again.

Images are recorded compressed. Three cameras at 640×480 and 30 frames a
second would write about 5 GB a minute uncompressed, which fills the drive
in roughly 40 minutes. As JPEG the same streams are a few hundred megabytes
a minute. Episodes are moved off the Jetson regularly.

Camera compression costs CPU. If timing measurements show that recording
disturbs the control loop, cameras and the recorder move to a second
computer on the same network. ROS 2 allows this with no code change.

If the Jetson is used instead of the lab PC, two things change. The Orin
Nano has no hardware video encoder as far as is known, so this risk is
higher. And JetPack 6 does not ship the `gs_usb` driver that many USB-CAN
adapters need, so that driver may have to be built.

## Repository

A new repository, separate from `quest-lerobot`, laid out as a ROS 2
workspace. One package per stage: the leader node, the gate, the arm
bring-up and fake arm, the recorder and converter, the timing analysis, and
the launch files that wire each graph. Hardware files (CAD, bill of
materials, assembly and calibration instructions) and documentation sit
beside them.

Logic that can be tested without ROS or hardware is kept in plain Python
modules, and the nodes wrap it.

Setup of the robot-side computer is scripted so the lab can reproduce it.

## Milestones

Eight working weeks of about 18 hours each. Hardware printing and software
run in parallel, which is why the fake leader and fake arm come first. The
leader is the critical path: its design, printing and revision cannot be
hurried the way software can.

| Week | Outcome |
|---|---|
| 1 | ROS 2 Humble running on the lab PC and in WSL2. CAN link to the Nero working. What the arm does on a power cut is known. The vendor node moves the arm under supervision. The lab's servos identified and counted. Leader CAD started from the URDF. |
| 2 | Fake leader, fake arm and gate running as a graph, with tests. Time stamps and the first timing plots. First jitter measurements on the real Nero with scripted targets. |
| 3 | Leader node reading the old leader's servos at a steady rate, before it is taken apart. Leader CAD complete and the first print started. |
| 4 | First leader assembled and calibrated. The Nero follows it at low speed. |
| 5 | Leader revised from what the first print showed. Jitter measured with the real leader, and the command path chosen. |
| 6 | Cameras, per-episode recording and conversion. A recorded dataset loads with the LeRobot library. |
| 7 | A small real dataset of one task collected. Jitter report written. Setup documentation tried by someone else. |
| 8 | Poster, a recorded video of the system working, and slack. |

Plots, photographs and video clips are kept from week 1 onward, since the
poster is built from them.

## What the unscheduled pieces would add

**Flexiv Rizon.** A bring-up for Flexiv's ROS 2 driver that maps the same
three topics onto it, with its own limits in the gate. It depends on the
Professional licence and on the leader question above.

**Quest VR input.** A node that takes the headset controller's pose,
solves inverse kinematics for the seven-joint arm, and publishes
`joint_target`. A controller fixes the hand but not the elbow, so the solver
needs a rule that places the elbow consistently. AgileX publishes an
arm-angle solver for the Nero that may serve. The WebSocket listener, the
headset page and the grip rules from `quest-lerobot` are the starting
point. That system has not yet driven a real arm or run on a headset, so
this goal carries the most risk.

## Decisions made by the designer, open to correction

These were not chosen by the author and are stated so they can be rejected:

- The success definition under "Goals", including how "smoothly" is judged
  and that goal 3 concerns the new system only.
- The default export uses absolute joint positions as actions, at 30
  frames a second, in the LeRobot dataset format current at the version
  pinned by the converter. These are converter settings, not fixed.
- The project sets its own safety rules and asks for an emergency stop
  switch in the Nero's power supply.
- Standard `JointState` messages for all three joint topics, with the
  gripper as one extra entry in metres.
- The gate at 200 Hz in Python, moved to C++ only if its measured timing is
  too uneven.
- Starting with the vendor's ROS node instead of writing a driver.
- Recording to bags and converting offline, instead of writing LeRobot
  format live.
- `action` in the dataset is the command sent, with the operator's target
  kept beside it.
- The lab PC as the robot-side computer, with Humble in a container if its
  Ubuntu is not 22.04, and the Jetson as fallback.
- Not designing the leader around the author's STS3215 servos.
- Flexiv and VR left unscheduled unless the Nero follows the leader by the
  end of week 4.
- WSL2 for development without hardware.

## Left to the builder

- Package and repository names.
- What the deadman control physically is (a foot pedal is the natural
  choice, since both hands may later be on leaders), and how the operator
  arms, stops, clears, and starts and ends an episode.
- The form of the gate's state message.
- The speed and acceleration limit values, set from bench measurement.
- The leader's exact scale, servo models, joint part design and gravity
  support.
- The smoothing method inside the gate.
- Which camera drivers, and the image size and rate.

## To find out

None of these blocks starting; each changes a detail when answered.

- The lab PC's Ubuntu version and any ROS already on it (`lsb_release -a`
  and `ls /opt/ros`). The second also hints at what the old GELLO ran on.
- The model and number of the lab's Dynamixel servos.
- The university's closure dates, which are not yet published, and when
  someone else is in the lab.
- Which USB-CAN adapter came with the Nero. AgileX supports only its own
  module.
- Whether the Nero's joints have brakes, and what the arm does when power
  is cut. This comes before any motion.
- The Nero's firmware version. Some SDK functions need 1.12 or later.
- Which gripper is fitted, and whether AgileX's gripper commands apply to
  it on the Nero. The SDK's gripper examples are written for a different
  arm.
- Which cameras the lab has and how they connect.
- Which Flexiv RDK licence was bought.
- What the lab's old GELLO was built for and what software drove it, once
  the lab repository is readable. This narrows the jitter candidates.
- Whether Flexiv's RDK runs on the Jetson. Its manual lists Ubuntu 22.04 on
  aarch64, which matches, but does not name Jetson.

## Sources read

- AgileX ROS 2 driver: https://github.com/agilexrobotics/agx_arm_ros/tree/ros2
- AgileX Python SDK: https://github.com/agilexrobotics/pyAgxArm
- Nero URDF: https://github.com/agilexrobotics/agx_arm_urdf/tree/main/nero
- GELLO software: https://github.com/wuphilipp/gello_software
- GELLO paper: https://arxiv.org/abs/2309.13037
- Flexiv RDK manual: https://rdk.flexiv.com/manual/overview.html
- Flexiv RDK compatibility: https://www.flexiv.com/software/rdk/manual/environment_compatibility.html
- JetPack 6 and `gs_usb`: https://forums.developer.nvidia.com/t/does-jetpack-6-0-not-support-gs-usb-usb-to-can/328702
- rosetta, a ROS 2 and LeRobot bridge: https://discourse.openrobotics.org/t/announcing-rosetta-a-ros-2-lerobot-bridge/50657

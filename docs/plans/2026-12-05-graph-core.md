# Teleop Graph Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A new repository in which a scripted fake leader drives a fake arm through the safety gate as a ROS 2 graph, with timing plots from a recorded bag, and no robot hardware involved.

**Architecture:** Each stage is a ROS 2 Humble node joined by three `sensor_msgs/JointState` topics (target, command, measured). All logic lives in ROS-free Python modules tested with plain pytest; each node is a thin wrapper. The gate is the only node that publishes commands.

**Tech Stack:** ROS 2 Humble (`rclpy`, `ament_python`, `colcon`), Python 3.10 syntax, pytest, ruff, numpy, matplotlib, PyYAML, `rosbags`.

**Spec:** `docs/superpowers/specs/2026-12-04-gello-ros2-teleop-design.md` in `quest-lerobot` until Task 1 moves it to `docs/design.md` in the new repository.

**This plan is the first of three.** It covers weeks 1–2 of the spec's software: everything that runs without hardware. Later plans, written once the bench facts in `docs/bench/week1.md` are known: (2) the GELLO leader node, the deadman pedal and the Nero bring-up; (3) episode recording and the LeRobot converter. The leader's CAD is hand work and has no software plan.

## Global Constraints

- New repository at `C:\development\teleop-graph`, branch `main`. Nothing is added to `quest-lerobot`.
- ROS 2 Humble. Code uses Python 3.10 syntax only (Humble's interpreter); pure tests also pass on Windows Python 3.12.
- The three joint topics are `sensor_msgs/JointState`, relative names inside a per-arm namespace (`/nero`): `teleop/joint_target`, `gate/joint_command`, `feedback/joint_states`.
- Arm joints are in radians. The gripper is one extra entry, jaw opening in metres. Joint names are the follower URDF's.
- Target, command and measurement are never merged or substituted for each other.
- Only the gate publishes `gate/joint_command`.
- The gate ticks at 200 Hz. Target, deadman and feedback staleness limit: 200 ms, judged by the gate's own monotonic receipt time, never by message stamps.
- Every published joint message carries a header stamp from the node that produced it.
- No automated test connects to or moves a real arm. Nothing in the code calls an SDK or vendor "disable"; faults hold position.
- Logic lives in modules that import no `rclpy`; nodes wrap them.
- Bags, plots and datasets are never committed. Shell scripts are LF line endings.
- Verification for every task: `python -m pytest` and `python -m ruff check .` and `python -m ruff format --check .` on Windows; from Task 6 on, also `scripts/wsl_test.sh` inside WSL.

## Review Focus

Conditions the spec implies that are most likely to bite an operator. Each has a test in the task named.

1. A `JointState` arrives with joints in a different order, or with one missing. Expected: values are matched by name; a missing joint makes the message invalid, never a positional guess. (Task 1, Task 6)
2. A target or measurement contains NaN or infinity. Expected: a bad target is ignored and then goes stale; a bad measurement stops the gate. (Task 4)
3. The deadman is already held when the operator arms, or is held through a stop and clear. Expected: no motion until it is released and pressed again. (Task 4)
4. A gate tick arrives late, for example 0.5 s after the previous one. Expected: the step is capped as if 50 ms had passed; the command does not jump. (Task 3)
5. The arm starts outside a joint limit, for example after being positioned by hand. Expected: taking control does not pull it inward; motion further out is refused; motion inward is allowed. (Task 3)

---

## File Structure

```text
C:\development\teleop-graph\
  README.md  AGENTS.md  pyproject.toml  requirements-dev.txt  .gitignore  .gitattributes
  docs/design.md                         the spec, moved here
  docs/plans/2026-12-05-graph-core.md    this plan, moved here
  docs/bench/week1.md                    bench checklist for the human
  scripts/setup_wsl_humble.sh            installs ROS 2 Humble and tools in WSL Ubuntu 22.04
  scripts/wsl_build.sh  scripts/wsl_test.sh
  teleop_contract/                       ament_python package
    teleop_contract/names.py             topic names
    teleop_contract/arm_config.py        ArmConfig, load_arm_config, order_positions
    teleop_contract/config/nero.yaml     joint names and limits
    test/test_arm_config.py
  teleop_fakes/
    teleop_fakes/arm_model.py            LaggingArm
    teleop_fakes/scripts.py              scripted leader motions
    teleop_fakes/fake_arm_node.py  teleop_fakes/fake_leader_node.py
    test/test_arm_model.py  test/test_scripts.py
  teleop_gate/
    teleop_gate/limiter.py               JointLimiter
    teleop_gate/gate.py                  Gate state machine
    teleop_gate/node.py                  gate_node
    test/test_limiter.py  test/test_gate.py
  teleop_analysis/
    teleop_analysis/timing.py  teleop_analysis/bag.py  teleop_analysis/__main__.py
    test/test_timing.py  test/test_bag.py
  teleop_bringup/
    launch/sim.launch.py
    test/test_sim_graph.py               needs ROS
```

Each `ament_python` package has the usual `package.xml`, `setup.py`, `setup.cfg` and `resource/<name>` marker. Test file names are unique across the repository.

---

### Task 1: Repository, environment scripts and the contract package

**Files:**
- Create: everything at the repository root listed above, `docs/`, `scripts/`, and the `teleop_contract` package.
- Move: the spec and this plan out of `quest-lerobot/docs/superpowers/` into `docs/design.md` and `docs/plans/2026-12-05-graph-core.md`.
- Test: `teleop_contract/test/test_arm_config.py`

**Interfaces:**
- Produces, in `teleop_contract.names`: `TARGET_TOPIC = "teleop/joint_target"`, `DEADMAN_TOPIC = "teleop/deadman"`, `COMMAND_TOPIC = "gate/joint_command"`, `GATE_STATE_TOPIC = "gate/state"`, `MEASURED_TOPIC = "feedback/joint_states"`.
- Produces, in `teleop_contract.arm_config`:
  - `ArmConfig` frozen dataclass: `name: str`, `joint_names: tuple[str, ...]`, `lower`, `upper`, `max_speed`, `max_accel` (each `tuple[float, ...]`, same length as `joint_names`).
  - `load_arm_config(path: str | Path) -> ArmConfig`, raising `ValueError` naming the bad field.
  - `packaged_config_path(arm: str) -> Path`.
  - `order_positions(names: Sequence[str], positions: Sequence[float], wanted: Sequence[str]) -> tuple[float, ...] | None`.

- [ ] **Step 1: Create the repository and root files**

`git init -b main` in `C:\development\teleop-graph`.

`pyproject.toml` holds tool configuration only (it is not a package):

```toml
[tool.pytest.ini_options]
addopts = "--import-mode=importlib"
testpaths = ["teleop_contract/test", "teleop_fakes/test", "teleop_gate/test", "teleop_analysis/test", "teleop_bringup/test"]
pythonpath = ["teleop_contract", "teleop_fakes", "teleop_gate", "teleop_analysis"]

[tool.ruff]
line-length = 100
target-version = "py310"
```

`requirements-dev.txt`: `pytest`, `ruff`, `numpy`, `matplotlib`, `pyyaml`, `rosbags` (pin `rosbags` to the exact version installed when Task 7 passes).
`.gitignore`: `build/`, `install/`, `log/`, `bags/`, `out/`, `__pycache__/`, `*.mcap`, `*.db3`.
`.gitattributes`: `*.sh text eol=lf`.
`AGENTS.md`: the Global Constraints above, verbatim, plus the three verification commands.
`README.md`: what the project is, its status (simulation only), and how to run the tests.

- [ ] **Step 2: Write the environment scripts**

`scripts/setup_wsl_humble.sh`: installs ROS 2 Humble from the official apt repository following https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html, then `ros-humble-ros-base`, `ros-humble-rosbag2-storage-mcap`, `ros-humble-diagnostic-msgs`, `python3-colcon-common-extensions`, `python3-pytest`, `python3-numpy`, `python3-yaml`, `python3-matplotlib`, and `pip install rosbags`. It refuses to run unless `lsb_release -rs` prints `22.04`.

`scripts/wsl_build.sh`:

```bash
#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/humble/setup.bash
REPO="$(cd "$(dirname "$0")/.." && pwd)"
WS="$HOME/teleop_ws"
mkdir -p "$WS" && cd "$WS"
colcon build --base-paths "$REPO" --build-base "$WS/build" --install-base "$WS/install"
```

`scripts/wsl_test.sh`: runs `wsl_build.sh`, sources `$HOME/teleop_ws/install/setup.bash`, then `cd "$REPO" && TELEOP_REQUIRE_ROS=1 python3 -m pytest -q`.

(`set -u` is left out on purpose: ROS setup scripts read unset variables.)

- [ ] **Step 3: Human step — create the WSL distribution**

The machine's existing WSL distribution is Ubuntu 24.04, which cannot install Humble. The operator runs `wsl --install -d Ubuntu-22.04` in PowerShell, creates the Linux user when asked, then runs:

`wsl.exe -d Ubuntu-22.04 -- bash -lc "/mnt/c/development/teleop-graph/scripts/setup_wsl_humble.sh"`

Expected: the script exits 0, `ls /opt/ros` prints `humble`, and `source /opt/ros/humble/setup.bash && ros2 pkg list` prints a package list. Tasks 1–5 do not need this; Tasks 6 and 7 do.

- [ ] **Step 4: Write `docs/bench/week1.md`**

A checklist for the human, each item with a blank for the answer. Items, from the spec's "To find out" and "Safety" sections: lab PC Ubuntu version (`lsb_release -a`) and existing ROS (`ls /opt/ros`); whether the Nero's joints are braked and what the arm does on a power cut, checked before any motion; the emergency-stop switch status; which USB-CAN adapter is fitted and whether `can0` comes up at 1000000 bit/s; Nero firmware version; which gripper is fitted; the joint names and order the vendor node publishes on `/feedback/joint_states`; whether the vendor node accepts repeated `/control/joint_states` messages as a stream; Dynamixel model and count on the old leader; camera models and connections; Flexiv RDK licence tier.

- [ ] **Step 5: Write the failing tests for the contract package**

```python
# teleop_contract/test/test_arm_config.py
NERO = packaged_config_path("nero")

def test_nero_config_matches_the_urdf():
    cfg = load_arm_config(NERO)
    assert cfg.name == "nero"
    assert cfg.joint_names == ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7", "gripper")
    assert cfg.lower == (-2.70526, -1.74, -2.75, -1.01, -2.75, -0.7330383, -1.5707963, 0.0)
    assert cfg.upper == (2.70526, 1.74, 2.75, 2.14, 2.75, 0.8726646, 1.5707963, 0.1)
    assert cfg.max_speed == (0.3,) * 7 + (0.05,)
    assert cfg.max_accel == (1.5,) * 7 + (0.25,)

@pytest.mark.parametrize("edit, field", [
    ({"lower": [0.0]}, "lower"),                      # wrong length
    ({"max_speed": [0.0] * 8}, "max_speed"),          # not positive
    ({"upper": [float("nan")] * 8}, "upper"),         # not finite
    ({"joint_names": ["a"] * 8}, "joint_names"),      # duplicates
])
def test_bad_config_is_rejected_naming_the_field(tmp_path, edit, field): ...
    # write nero.yaml with the edit applied; pytest.raises(ValueError, match=field)

def test_lower_must_be_below_upper(tmp_path): ...     # ValueError, match "lower"

def test_order_positions_matches_by_name():
    assert order_positions(["b", "a"], [2.0, 1.0], ["a", "b"]) == (1.0, 2.0)

def test_order_positions_ignores_extra_names():
    assert order_positions(["a", "x", "b"], [1.0, 9.0, 2.0], ["a", "b"]) == (1.0, 2.0)

def test_order_positions_refuses_a_missing_joint():
    assert order_positions(["a"], [1.0], ["a", "b"]) is None

def test_order_positions_refuses_mismatched_lengths_and_duplicates():
    assert order_positions(["a", "b"], [1.0], ["a", "b"]) is None
    assert order_positions(["a", "a"], [1.0, 2.0], ["a"]) is None
```

- [ ] **Step 6: Run the tests and see them fail**

Run: `python -m pytest teleop_contract -q`
Expected: collection error, `teleop_contract.arm_config` not found.

- [ ] **Step 7: Implement `names.py`, `arm_config.py` and `config/nero.yaml`**

`nero.yaml` keys: `name`, `joint_names`, `lower`, `upper`, `max_speed`, `max_accel`, with the values asserted above. A comment in the file says the limits are copied from `agx_arm_urdf/nero/urdf/nero_description.urdf` and that speed and acceleration are deliberately low starting values to be raised only at the bench. `setup.py` installs the YAML as package data; `packaged_config_path` finds it with `importlib.resources`.

- [ ] **Step 8: Run all checks**

Run: `python -m pytest -q; python -m ruff check .; python -m ruff format --check .`
Expected: all pass.

- [ ] **Step 9: Move the spec and plan, then commit**

Move the two documents into `docs/` here and delete them from `quest-lerobot` (they are untracked there). Commit: `chore: start the repository with the contract package`.

---

### Task 2: Fake arm model

**Files:**
- Create: `teleop_fakes/` package skeleton, `teleop_fakes/teleop_fakes/arm_model.py`
- Test: `teleop_fakes/test/test_arm_model.py`

**Interfaces:**
- Produces: `LaggingArm(initial: Sequence[float], *, time_constant_s: float = 0.08, stalled: Iterable[int] = ())` with property `positions -> tuple[float, ...]` and `step(command: Sequence[float] | None, dt: float) -> tuple[float, ...]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_moves_63_percent_of_the_way_in_one_time_constant():
    arm = LaggingArm([0.0], time_constant_s=0.08)
    for _ in range(80):
        arm.step([1.0], 0.001)
    assert arm.positions[0] == pytest.approx(1 - math.exp(-1), abs=1e-3)

def test_a_stalled_joint_does_not_move():
    arm = LaggingArm([0.0, 0.0], stalled=[1])
    for _ in range(1000):
        arm.step([1.0, 1.0], 0.005)
    assert arm.positions[0] == pytest.approx(1.0, abs=1e-6)
    assert arm.positions[1] == 0.0

def test_no_command_means_no_motion():
    arm = LaggingArm([0.3]); arm.step(None, 0.005); assert arm.positions == (0.3,)

def test_zero_or_negative_dt_changes_nothing(): ...   # dt=0.0 and dt=-1.0
def test_wrong_length_command_is_an_error(): ...      # pytest.raises(ValueError)
```

- [ ] **Step 2: Run and see them fail** — `python -m pytest teleop_fakes -q`, expected: module not found.

- [ ] **Step 3: Implement `LaggingArm`**

First-order lag per joint: `position += (command - position) * (1 - exp(-dt / time_constant_s))`.

- [ ] **Step 4: Run all checks** — as Task 1 Step 8. Expected: pass.

- [ ] **Step 5: Commit** — `feat: add a lagging fake arm model`.

---

### Task 3: Joint limiter

**Files:**
- Create: `teleop_gate/` package skeleton, `teleop_gate/teleop_gate/limiter.py`
- Test: `teleop_gate/test/test_limiter.py`

**Interfaces:**
- Produces: `JointLimiter(lower, upper, max_speed, max_accel)` (four equal-length sequences) with `reset(positions: Sequence[float]) -> None`, `step(target: Sequence[float], dt: float) -> tuple[float, ...]`, property `command -> tuple[float, ...]`, and module constant `MAX_DT_S = 0.05`.

- [ ] **Step 1: Write the failing tests**

All tests use one joint with `lower=-1.0, upper=1.0, max_speed=0.3, max_accel=1.5` and `dt=0.005` unless stated.

```python
def run(lim, target, ticks, dt=0.005):            # helper: returns list of commands
    return [lim.step([target], dt)[0] for _ in range(ticks)]

def test_reset_sets_the_command_exactly():
    lim.reset([0.25]); assert lim.command == (0.25,)

def test_speed_never_exceeds_the_limit():
    lim.reset([0.0]); cmds = [0.0] + run(lim, 0.9, 1000)
    assert max(abs(b - a) for a, b in zip(cmds, cmds[1:])) <= 0.3 * 0.005 + 1e-12

def test_acceleration_never_exceeds_the_limit_before_arrival():
    # velocities from successive differences; for every tick before the command first equals 0.9:
    # abs(v[k] - v[k-1]) <= 1.5 * 0.005 + 1e-9

def test_never_overshoots_and_arrives():
    lim.reset([0.0]); cmds = run(lim, 0.9, 1000)
    assert all(c <= 0.9 for c in cmds) and cmds == sorted(cmds) and cmds[-1] == 0.9

def test_a_late_tick_is_capped():                  # Review Focus 4
    lim.reset([0.0]); run(lim, 0.9, 200)           # reach cruising speed
    before = lim.command[0]; after = lim.step([0.9], 0.5)[0]
    assert after - before <= 0.3 * MAX_DT_S + 1e-12

def test_zero_or_negative_dt_does_not_move(): ...  # dt=0.0, dt=-0.1 -> command unchanged

def test_motion_past_a_limit_is_refused():
    lim.reset([0.9]); assert run(lim, 5.0, 2000)[-1] == 1.0

def test_starting_outside_a_limit_is_not_pulled_inward():      # Review Focus 5
    lim.reset([1.2]); assert run(lim, 1.5, 400)[-1] == 1.2     # further out: refused
    lim.reset([1.2]); assert run(lim, 1.2, 400)[-1] == 1.2     # stay: no inward pull

def test_starting_outside_a_limit_may_move_inward():           # Review Focus 5
    lim.reset([1.2]); assert run(lim, 0.5, 4000)[-1] == 0.5

def test_wrong_length_or_non_finite_target_is_an_error(): ...  # ValueError; command unchanged
```

- [ ] **Step 2: Run and see them fail** — `python -m pytest teleop_gate -q`.

- [ ] **Step 3: Implement `JointLimiter.step`**

Per joint, with velocity `v` kept between calls and reset to 0 by `reset`:

Revised after review of Task 3: the original block snapped to the goal on target reversals, breaking the acceleration limit.

```python
# before touching state: bad target -> ValueError; non-finite dt -> ValueError;
# dt <= 0.0 -> return the command unchanged (velocities too)
dt = min(dt, MAX_DT_S)
lo = min(lower, cmd)
hi = max(upper, cmd)                      # limits never pull inward
goal = min(max(target, lo), hi)
err = goal - cmd
k = 0.5 * max_accel * dt
# discrete-time braking speed: after moving v*dt there is still room to stop at max_accel
v_want = math.copysign(min(max_speed, -k + math.sqrt(k * k + 2.0 * max_accel * abs(err))), err)
v += min(max(v_want - v, -max_accel * dt), max_accel * dt)
step = v * dt
if v * err > 0.0 and abs(step) >= abs(err) and abs(v) <= max_accel * dt:
    cmd, v = goal, 0.0                    # slow final approach: land exactly on the goal
else:
    cmd += step
    if cmd > hi:
        cmd, v = hi, 0.0                  # a position limit wins over the acceleration limit
    elif cmd < lo:
        cmd, v = lo, 0.0
```

- [ ] **Step 4: Run all checks.** Expected: pass.

- [ ] **Step 5: Commit** — `feat: add the speed, acceleration and joint limiter`.

---

### Task 4: Gate state machine

**Files:**
- Create: `teleop_gate/teleop_gate/gate.py`
- Test: `teleop_gate/test/test_gate.py`

**Interfaces:**
- Consumes: `JointLimiter` (Task 3), `ArmConfig` (Task 1), `LaggingArm` (Task 2, tests only).
- Produces:
  - `GateState(str, Enum)`: `DISARMED = "disarmed"`, `HOLDING = "holding"`, `CATCHING_UP = "catching up"`, `FOLLOWING = "following"`, `STOPPED = "stopped"`.
  - `GateOutput` frozen dataclass: `command: tuple[float, ...] | None`, `state: GateState`, `reason: str`.
  - `Gate(config: ArmConfig, *, timeout_s: float = 0.2, follow_tolerance: float = 0.02)` with methods, where every `now` is monotonic seconds:
    `arm(now) -> bool`, `disarm() -> None`, `stop(reason: str) -> None`, `clear() -> bool`,
    `on_target(positions, now) -> None`, `on_measured(positions, now) -> None`, `on_deadman(pressed: bool, now) -> None`, `tick(now) -> GateOutput`.
  - Reason strings, as module constants: `""`, `"waiting for the deadman"`, `"release the deadman first"`, `"deadman released"`, `"deadman stale"`, `"target stale"`, `"target invalid"`, `"feedback stale"`, `"feedback invalid"`.

**Behaviour the tests pin:**

- Disarmed: `tick` returns `command=None`. `arm` returns `False` when stopped or when no valid measurement arrived within `timeout_s`.
- Armed, not engaged (`HOLDING`): the command is the last command sent since arming, repeated unchanged, or `None` if none was sent yet.
- Engaging needs all of: a deadman release seen since arming (or since the last stale input), then a fresh press, a fresh valid target, a fresh measurement. On the engaging tick the limiter is reset to the measurement and the command equals the measurement exactly.
- Engaged: each tick steps the limiter toward the newest target using the time since the previous tick. State is `FOLLOWING` when every joint's target is within `follow_tolerance` of the command, else `CATCHING_UP`.
- Deadman released: `HOLDING`, reason `"deadman released"`. Deadman messages older than `timeout_s`: `HOLDING`, reason `"deadman stale"`, and a release must be seen again.
- Target older than `timeout_s`: `HOLDING`, reason `"target stale"`, and a release must be seen again.
- Measurement older than `timeout_s` while armed: `STOPPED`, reason `"feedback stale"`. While armed and stopped the command is the last command repeated; it never progresses.
- `stop(reason)` latches from any state. `disarm()` does not clear it. `clear()` returns `False` while armed and clears only while disarmed.
- A target of the wrong length or with a non-finite value is ignored (reason `"target invalid"` is reported while holding). A measurement like that while armed stops the gate with `"feedback invalid"`.

**Added after the final review:** holding repeated a command that could lead a slow or stalled arm without limit, so the arm kept moving after a release or a stop. The arm config now has a required per-joint `max_lead` (`null` for no bound, as on the gripper). On every engaged tick after the engaging one, a bounded joint's target is clamped to `[min(measured - max_lead, command), max(measured + max_lead, command)]` before the limiter: motion further than `max_lead` from the newest measurement is refused, so the command brakes to wait for the arm. Like the joint limits, the bound never pulls the command toward the measurement, so a wrong or sagging measurement cannot move the arm (a first, two-sided clamp did, and was replaced). A joint is held back when its bounded goal differs from the leader's and the limiter may use less speed toward it (`JointLimiter.speeds_toward`); then the state is `CATCHING_UP` with reason `"waiting for the arm: <joints>"`, never `FOLLOWING`, and the reason stays at least 0.5 s once shown. `test_a_stalled_joint_is_not_a_fault` became two tests: a stalled bounded joint waits within its bound, and a stalled gripper without a bound is still followed; neither is a fault.

- [ ] **Step 1: Write the failing tests**

Helpers: `cfg` is a two-joint `ArmConfig` (`lower=(-1,-1)`, `upper=(1,1)`, `max_speed=(0.3,0.3)`, `max_accel=(1.5,1.5)`); `engage(gate, t)` feeds a measurement, arms, feeds release then press and a target, and ticks; a `drive(gate, arm, target, seconds, start)` loop at 200 Hz feeds `arm.positions` as the measurement, a pressed deadman and the target every tick, steps the `LaggingArm` with each command, and returns the outputs.

```python
def test_starts_disarmed_and_sends_nothing(): ...               # tick -> (None, DISARMED)
def test_arming_needs_a_fresh_measurement(): ...                # arm(0.0) False; after on_measured -> True; measurement 0.3 s old -> False
def test_arming_sends_nothing_until_the_deadman_is_pressed(): ...  # (None, HOLDING, "waiting for the deadman")
def test_deadman_held_at_arming_does_not_engage():              # Review Focus 3
    # pressed before and after arm(): stays HOLDING, command None, reason "release the deadman first"
def test_first_command_equals_the_measurement():
    # measurement (0.10, -0.20), target (0.50, 0.50): engaging tick command == (0.10, -0.20), state CATCHING_UP
def test_catches_up_within_the_speed_limit_then_follows():
    # drive 5 s toward (0.5, 0.5) from (0, 0): every per-tick command change <= 0.3*0.005 + 1e-9;
    # final state FOLLOWING; LaggingArm ends within 0.01 of the target
def test_releasing_the_deadman_holds_at_once():
    # mid-motion release: command identical on every later tick, state HOLDING, reason "deadman released"
def test_pressing_again_restarts_from_the_measurement(): ...    # command on re-engaging tick == measurement then
def test_a_silent_deadman_counts_as_released_and_needs_a_new_release():
    # no deadman messages for 0.25 s: HOLDING "deadman stale"; a pressed message alone does not re-engage
def test_a_stale_target_holds_and_needs_a_new_release(): ...    # "target stale"
def test_stale_feedback_stops_and_latches():
    # no measurement for 0.25 s while following: STOPPED "feedback stale"; command repeats; fresh data does not resume
def test_stop_survives_disarm_and_clear_only_works_disarmed():
    # stop("operator stop") -> STOPPED; clear() False while armed; disarm(); arm() False; clear() True; arm() True
def test_deadman_held_through_stop_and_clear_does_not_engage(): ...   # Review Focus 3
def test_nan_target_is_ignored(): ...                           # Review Focus 2: command unchanged, later "target stale"
def test_nan_or_short_measurement_stops_the_gate(): ...         # Review Focus 2: STOPPED "feedback invalid"
def test_a_stalled_joint_is_not_a_fault():
    # LaggingArm(stalled=[1]): after 5 s state is FOLLOWING, command[1] reached target, measurement[1] still 0.0
```

- [ ] **Step 2: Run and see them fail** — `python -m pytest teleop_gate/test/test_gate.py -q`.

- [ ] **Step 3: Implement `Gate`** per the behaviour list. Keep the stop latch as a flag separate from the armed flag.

- [ ] **Step 4: Run all checks.** Expected: pass.

- [ ] **Step 5: Commit** — `feat: add the gate state machine`.

---

### Task 5: Scripted leader motions

**Files:**
- Create: `teleop_fakes/teleop_fakes/scripts.py`
- Test: `teleop_fakes/test/test_scripts.py`

**Interfaces:**
- Produces:
  - `Sample` frozen dataclass: `positions: tuple[float, ...]`, `deadman: bool`.
  - `from_spec(spec: Mapping[str, Any], base: Sequence[float]) -> Callable[[float], Sample]`, raising `ValueError` on an unknown `kind` or a joint index out of range.
  - Spec keys: `kind` in `"hold" | "sine" | "step"`; for `sine`: `joint`, `amplitude`, `frequency_hz`; for `step`: `joint`, `size`, `at_s`; for all: optional `press_at_s` (default `1.0`) and `release_at_s` (default none). The deadman is `False` before `press_at_s` and from `release_at_s` on.

- [ ] **Step 1: Write the failing tests**

```python
BASE = (0.0, 0.1, 0.2)
def test_hold_returns_the_base_pose(): ...                      # at t=0 and t=100
def test_sine_moves_one_joint_about_the_base():
    f = from_spec({"kind": "sine", "joint": 1, "amplitude": 0.2, "frequency_hz": 0.25}, BASE)
    assert f(1.0).positions == pytest.approx((0.0, 0.3, 0.2))   # quarter period
    assert f(2.0).positions == pytest.approx(BASE)
def test_step_changes_at_the_given_time(): ...                  # size 0.4 at_s 2.0: base before, base+0.4 from 2.0 on
def test_deadman_is_released_first_then_pressed():
    f = from_spec({"kind": "hold"}, BASE); assert not f(0.5).deadman and f(1.0).deadman
def test_deadman_release_time(): ...                            # release_at_s=3.0 -> True at 2.9, False at 3.0
def test_unknown_kind_and_bad_joint_are_errors(): ...
```

- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement `from_spec`.**
- [ ] **Step 4: Run all checks.** Expected: pass.
- [ ] **Step 5: Commit** — `feat: add scripted leader motions`.

---

### Task 6: The three nodes and the simulation graph

**Files:**
- Create: `teleop_gate/teleop_gate/node.py`, `teleop_fakes/teleop_fakes/fake_arm_node.py`, `teleop_fakes/teleop_fakes/fake_leader_node.py`, `teleop_bringup/` package with `launch/sim.launch.py`
- Modify: the three packages' `setup.py` (console scripts) and `package.xml` (dependencies: `rclpy`, `sensor_msgs`, `std_msgs`, `std_srvs`, `diagnostic_msgs`, `teleop_contract`)
- Test: `teleop_bringup/test/test_sim_graph.py`

**Interfaces:**
- Consumes: everything from Tasks 1–5.
- Produces three executables, all run inside the arm's namespace and all taking parameter `arm_config` (path; default `packaged_config_path("nero")`):
  - `ros2 run teleop_gate gate_node` — class `GateNode`. Parameter `rate_hz` (200.0). Subscribes `teleop/joint_target`, `teleop/deadman` (`std_msgs/Bool`), `feedback/joint_states`. Publishes `gate/joint_command` every tick the gate returns a command, and `gate/state` (`diagnostic_msgs/DiagnosticArray`, one status named `gate`, `message` = the state's value, key `reason`) at 10 Hz and on every change. Services `gate/arm`, `gate/disarm`, `gate/stop`, `gate/clear` (`std_srvs/Trigger`; `success` mirrors the gate's return value, `message` is the state after the call).
  - `ros2 run teleop_fakes fake_arm_node` — class `FakeArmNode`. Parameters `rate_hz` (200.0), `time_constant_s` (0.08), `initial_positions` (default all zeros). Subscribes `gate/joint_command`, publishes `feedback/joint_states`.
  - `ros2 run teleop_fakes fake_leader_node` — class `FakeLeaderNode`. Parameters `rate_hz` (100.0), `script` (a JSON string for `from_spec`; default `{"kind": "hold"}`), `base_positions` (default all zeros). Publishes `teleop/joint_target` and `teleop/deadman`.
  - `ros2 launch teleop_bringup sim.launch.py script:='<json>' record:=false` — starts all three in namespace `nero`; with `record:=true` also runs `ros2 bag record -s mcap -o bags/<timestamp>` on the five topics.

Decisions the wrappers must follow:

- Subscriptions and publishers for target, deadman and command use QoS depth 1, so an old message is never delivered late. State uses depth 10.
- Incoming `JointState` values go through `order_positions` with the config's joint names; `None` is passed to the gate as an invalid message (an empty tuple), never dropped silently. (Review Focus 1)
- The gate is fed `time.monotonic()` at each callback and tick. Message stamps are for analysis only.
- Every outgoing `JointState` has `header.stamp` from the node's clock and `name` set to the config's joint names.
- The gate node has no code path that publishes a command other than the tick.

- [ ] **Step 1: Write the failing graph test**

The test module starts with:

```python
import os, pytest
if os.environ.get("TELEOP_REQUIRE_ROS") == "1":
    import rclpy
else:
    rclpy = pytest.importorskip("rclpy")
```

A fixture builds the three node classes in-process with their parameters, spins them in a `MultiThreadedExecutor` on a background thread, and adds a probe node that records every message on the five topics with its receipt time and can call the gate's services. Each test runs for a fixed wall-clock time.

```python
def test_nothing_is_commanded_before_arming():
    # leader script {"kind": "hold"}; run 1.5 s without calling gate/arm
    # -> zero messages on gate/joint_command; latest gate/state message == "disarmed"

def test_the_arm_follows_a_scripted_step_within_the_speed_limit():
    # script {"kind": "step", "joint": 0, "size": 0.4, "at_s": 2.0}; call gate/arm at 0.5 s; run 6 s
    # -> final feedback joint1 within 0.03 of 0.4
    # -> measured joint1 speed over any 100 ms window <= 0.3 * 1.2 rad/s
    # -> final gate/state message == "following"

def test_releasing_the_deadman_holds():
    # same step with "release_at_s": 3.0; arm at 0.5 s; run 5 s
    # -> all gate/joint_command joint1 values received after 3.3 s are identical
    # -> final gate/state message == "holding", reason "deadman released"

def test_reordered_joint_names_are_matched_by_name():           # Review Focus 1
    # probe publishes feedback with names reversed and positions reversed to match, no fake arm;
    # arm the gate, press deadman, target = hold pose
    # -> first gate/joint_command equals the config-ordered measurement

def test_a_missing_joint_in_feedback_stops_the_gate():          # Review Focus 1
    # probe publishes feedback lacking "joint7" while armed -> gate/state "stopped", reason "feedback invalid"
```

- [ ] **Step 2: Run in WSL and see it fail**

Run: `wsl.exe -d Ubuntu-22.04 -- bash -lc "/mnt/c/development/teleop-graph/scripts/wsl_test.sh"`
Expected: build succeeds, `test_sim_graph.py` fails importing `teleop_gate.node`.

- [ ] **Step 3: Implement the three nodes and the launch file.**

- [ ] **Step 4: Run all checks, on Windows and in WSL**

Windows: `python -m pytest -q` — expected: pass, with `test_sim_graph.py` reported as skipped (no `rclpy`).
WSL: the Step 2 command — expected: every test passes and none is skipped.

- [ ] **Step 5: Smoke-run the launch file in WSL**

Run `ros2 launch teleop_bringup sim.launch.py` in one WSL shell; in another, `ros2 service call /nero/gate/arm std_srvs/srv/Trigger` then `ros2 topic hz /nero/gate/joint_command`.
Expected: `success: True`, and a rate close to 200 Hz once the scripted deadman presses.
(When arming by hand, give the script a later `press_at_s`, for example `script:='{"kind": "hold", "press_at_s": 6.0}'`: the default presses the deadman at 1.0 s, and the gate rightly waits for a new release.)

- [ ] **Step 6: Commit** — `feat: run the fake leader, gate and fake arm as a graph`.

---

### Task 7: Timing analysis

**Files:**
- Create: `teleop_analysis/` package skeleton, `teleop_analysis/teleop_analysis/timing.py`, `bag.py`, `__main__.py`
- Test: `teleop_analysis/test/test_timing.py`, `teleop_analysis/test/test_bag.py`

**Interfaces:**
- Consumes: topic names from `teleop_contract.names`.
- Produces:
  - `PeriodStats` frozen dataclass: `count: int`, `mean_s`, `std_s`, `p99_s`, `max_s` (floats).
  - `period_stats(stamps_s: np.ndarray) -> PeriodStats` (`ValueError` with fewer than two stamps).
  - `estimate_lag_s(t_ref, x_ref, t_resp, x_resp, *, max_lag_s: float = 1.0, resolution_s: float = 0.001) -> float`, positive when the response trails the reference.
  - `still_noise_rms(x: np.ndarray) -> float`, the RMS about the mean.
  - `JointSeries` frozen dataclass: `stamps_s: np.ndarray` (header stamps), `names: tuple[str, ...]`, `positions: np.ndarray` (rows × joints).
  - `read_joint_topic(bag_path: str | Path, topic: str) -> JointSeries` (`ValueError` if the topic is absent or empty).
  - `python -m teleop_analysis <bag> --namespace /nero --out <dir>` writing `summary.json`, `periods.png` and one `tracking_<joint>.png` per joint.
  - `summary.json` shape: `{"periods": {"target": {...PeriodStats}, "command": {...}, "measured": {...}}, "lag_s": {"<joint>": {"target_to_command": float | null, "command_to_measured": float | null}}}`. A lag is `null` when that joint's reference moves less than 0.01 over the bag.

- [ ] **Step 1: Write the failing tests**

```python
def test_period_stats_reports_the_one_long_gap():
    stamps = np.concatenate([np.arange(0, 1, 0.005), 1.045 + np.arange(0, 1, 0.005)])
    s = period_stats(stamps)
    assert s.count == 399 and s.max_s == pytest.approx(0.05) and s.mean_s == pytest.approx(0.005, abs=2e-4)

def test_period_stats_needs_two_stamps(): ...                  # ValueError

def test_lag_of_a_delayed_sine_is_recovered():
    t = np.arange(0, 10, 0.005); ref = np.sin(2 * np.pi * 0.5 * t); resp = np.sin(2 * np.pi * 0.5 * (t - 0.080))
    assert estimate_lag_s(t, ref, t, resp) == pytest.approx(0.080, abs=0.002)

def test_lag_works_across_different_sample_rates(): ...        # ref at 100 Hz, resp at 200 Hz, same 0.080 s

def test_still_noise_rms_ignores_the_offset():
    assert still_noise_rms(np.array([1.0, 1.2, 0.8, 1.0])) == pytest.approx(0.1414, abs=1e-3)

# test_bag.py — writes a small rosbag2 with the rosbags Writer, no ROS needed
def test_read_joint_topic_round_trips(tmp_path):
    # write 50 JointState messages on /nero/gate/joint_command with names ("joint1", "gripper")
    # -> stamps, names and positions read back equal what was written
def test_missing_topic_is_an_error(tmp_path): ...              # ValueError naming the topic
def test_cli_writes_summary_and_plots(tmp_path):
    # bag with target = 0.2*sin at 100 Hz, command = same delayed 0.02 s at 200 Hz, measured = delayed 0.10 s at 200 Hz
    # run main([...]); summary["lag_s"]["joint1"]["command_to_measured"] == approx(0.08, abs=0.005)
    # summary["periods"]["command"]["mean_s"] == approx(0.005, abs=2e-4); periods.png and tracking_joint1.png exist
```

- [ ] **Step 2: Run and see them fail** — `python -m pytest teleop_analysis -q`.

- [ ] **Step 3: Implement `timing.py`, `bag.py` and `__main__.py`**

`estimate_lag_s`: resample both signals onto one grid at `resolution_s` over their overlap, remove each mean, and return the shift within ±`max_lag_s` that maximises their cross-correlation. `bag.py` reads with `rosbags`' `AnyReader`; check the installed version's documentation for the reader and writer calls, then pin that version in `requirements-dev.txt`. Plots use matplotlib's `Agg` backend.

- [ ] **Step 4: Run all checks.** Expected: pass on Windows; in WSL every test passes with none skipped.

- [ ] **Step 5: End-to-end check in WSL**

Run `ros2 launch teleop_bringup sim.launch.py record:=true script:='{"kind": "sine", "joint": 0, "amplitude": 0.15, "frequency_hz": 0.25}'`, arm the gate with the service call, stop after 20 s, then `python3 -m teleop_analysis bags/<name> --namespace /nero --out out/sim`. (At this amplitude the sine's peak speed is 0.24 rad/s, under the 0.3 rad/s limit, so the gate is not clipping it.)
When arming by hand the script needs a later `press_at_s` (add `"press_at_s": 6.0` to the JSON above, then call the arm service about 3 s after launch): the default presses the deadman at 1.0 s, before anyone can arm, and the gate rightly waits for a new release.
Expected: `summary.json` shows `periods.command.mean_s` within 0.001 of 0.005 and a positive `command_to_measured` lag for `joint1` near the fake arm's 0.08 s time constant. Open `periods.png`; these are the first timing plots of the project.

- [ ] **Step 6: Commit** — `feat: add timing analysis from recorded bags`.

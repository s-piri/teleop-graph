# Week 1 bench checklist

This is for a person at the lab bench. Fill in each answer as you find it.
Do the power-cut check (item 2) before any motion of the arm at all.

## Before any motion

1. Is the emergency-stop switch fitted and working? Say where it is and what it cuts.

   Answer:

2. Are the Nero's joints braked, and what does the arm do when power is cut? Check this first, by hand and with the arm supported, before any motion command is sent.

   Answer:

## The lab PC

3. Which Ubuntu version is the lab PC running? Run `lsb_release -a`.

   Answer:

4. Is ROS already installed? Run `ls /opt/ros`.

   Answer:

## The Nero

5. Which USB-CAN adapter is fitted?

   Answer:

6. Does `can0` come up at 1000000 bit/s?

   Answer:

7. What is the Nero firmware version?

   Answer:

8. Which gripper is fitted?

   Answer:

9. Which joint names, and in what order, does the vendor node publish on `/feedback/joint_states`?

   Answer:

10. Does the vendor node accept repeated `/control/joint_states` messages as a stream?

    Answer:

11. What QoS and rate does the vendor node publish its feedback with? Run `ros2 topic info -v /feedback/joint_states` and `ros2 topic hz /feedback/joint_states`. The gate subscribes reliable, depth 1; a best-effort publisher never reaches it.

    Answer:

12. Is the gripper in the same feedback message as the joints? If so, under what name and in what unit?

    Answer:

13. What joint limits does the firmware enforce? Compare them with `teleop_contract/teleop_contract/config/nero.yaml`.

    Answer:

14. On the default (`move_j`) path, what is the firmware's speed setting, and can it be changed?

    Answer:

15. What does the arm do when the vendor's control gate opens while the command differs from where the arm is? Check at low speed, with the arm supported and a small difference first.

    Answer:

## The leader and the rest

16. What Dynamixel model and how many are on the old leader?

    Answer:

17. Which camera models are there, and how are they connected?

    Answer:

18. Which Flexiv RDK licence tier do we have?

    Answer:

19. Is there ever a second publisher on `/nero/teleop/joint_target` or `/nero/teleop/deadman`, for example a fake leader left running? Run `ros2 topic info /nero/teleop/joint_target` and `ros2 topic info /nero/teleop/deadman` with the leader running; each should show one publisher.

    Answer:

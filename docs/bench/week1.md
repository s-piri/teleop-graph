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

## The leader and the rest

11. What Dynamixel model and how many are on the old leader?

    Answer:

12. Which camera models are there, and how are they connected?

    Answer:

13. Which Flexiv RDK licence tier do we have?

    Answer:

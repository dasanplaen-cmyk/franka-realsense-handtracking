# Franka Hand Tracking

Teleoperation of the **Franka FR3** robot with your hand, using an **Intel RealSense** camera (or a normal webcam), **MediaPipe** and **ROS 2**.

> **Only tested in simulation.** The controller and the latest changes ran in Gazebo, in RViz and with simulated hardware, **not on a physical FR3**. Read [First run on the real robot](#first-run-on-the-real-robot) before using one.

## Which ROS 2 version?

| ROS 2 | Ubuntu | Gazebo | Which code to use |
|---|---|---|---|
| **Jazzy** | 24.04 | Harmonic | `main`: this README. Latest changes built and tested here |
| **Humble** | 22.04 | Fortress | The [last Humble version](https://github.com/dasanplaen-cmyk/franka-realsense-handtracking/tree/fc4e3a9) (commit `fc4e3a9`), with its own README. See [Humble](#humble-ubuntu-2204) |
| Others (Kilted, Rolling...) | - | - | Not tested |

`main` does not work on Humble because Franka reorganised its packages (`franka_ros2`, `franka_description`) for Jazzy, and the launch files use the new ones. Not sure which version you have? `ls /opt/ros` prints it.

You do not need the robot or the RealSense to try it: start with the [simulation in RViz](#simulation-in-rviz-no-robot) and `camera_type:=mono`.

The camera detects the hand (3D position and gesture). The hand position is turned into **Cartesian velocity commands (twists)** for a **Cartesian impedance controller** running in `ros2_control` on the torque interface of `franka_ros2`. There is no inverse kinematics and no MoveIt: the robot behaves as if its end effector were attached by a spring-damper to a reference pose that moves with the hand.

```
 RealSense ──► handcv ──────────────► cv_franka_bridge ─────────────► cartesian_impedance_twist_controller ──► FR3
 color+depth   /hand_pose (m, 3D)     <ctrl>/cmd_twist (TwistStamped)  (ros2_control, 1 kHz, effort interface)
               /right_gesture         ◄── <ctrl>/reference_pose
               One Euro filter        state machine + gripper          twist → reference pose → impedance → torque
```

## Packages

| Package | Language | What it does |
|---|---|---|
| `cartesian_impedance_twist_controller` | C++ | `ros2_control` controller: Cartesian impedance commanded by twists. |
| `handcv` | Python | Hand tracking: MediaPipe + depth → filtered 3D position in metres, and gesture. |
| `cv_franka_bridge` | Python | Turns hand position + gestures into twists and gripper actions. Launch files and configuration. |
| `hand_interfaces` | msgs | Messages (inherited from the original project, plus `TeleopStatus`). |

Adapted from [gjcliff/FrankaTeleop](https://github.com/gjcliff/FrankaTeleop).

## Installation

### Jazzy (Ubuntu 24.04)

Install ROS 2 with the [official guide](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html) if you do not have it yet. Then:

1. Install [franka_ros2](https://github.com/frankaemika/franka_ros2) (`jazzy` branch, tested with **v3.6.1** + `franka_description` 2.9.0) following its README. The rest of this guide expects its workspace in `~/franka_ros2_ws`.
2. Install the camera drivers ([RealSense](https://github.com/IntelRealSense/realsense-ros/tree/ros2-development) and normal webcam):
   ```sh
   sudo apt install ros-jazzy-realsense2-camera ros-jazzy-usb-cam
   ```
3. Install MediaPipe:
   ```sh
   PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install --user mediapipe
   ```
   Ubuntu 24.04 refuses to install Python packages with `pip` without that variable. It goes to your user folder (`~/.local`), not to the system. `handcv` does not use `cv_bridge`, so it works with NumPy 2 and OpenCV 5.
4. Clone and build, with the `franka_ros2` workspace sourced:
   ```sh
   source /opt/ros/jazzy/setup.bash
   source ~/franka_ros2_ws/install/setup.bash
   git clone https://github.com/dasanplaen-cmyk/franka-realsense-handtracking.git ~/franka-realsense-handtracking
   cd ~/franka-realsense-handtracking
   colcon build --symlink-install
   source install/setup.bash
   ```

Every new terminal needs the three `source` lines: ROS, `franka_ros2` and this repo.

### Humble (Ubuntu 22.04)

Use the last version written for Humble. It needs `franka_ros2` **v2.2.0** and `franka_description` 1.3.0, and does not have the later fixes (gripper requests, `arm_id` and `load_gripper` in Gazebo):

```sh
source /opt/ros/humble/setup.bash
source ~/franka_ros2_ws/install/setup.bash
git clone https://github.com/dasanplaen-cmyk/franka-realsense-handtracking.git ~/franka-realsense-handtracking
cd ~/franka-realsense-handtracking
git checkout fc4e3a9
colcon build --symlink-install
source install/setup.bash
```

Then follow [the README of that version](https://github.com/dasanplaen-cmyk/franka-realsense-handtracking/blob/fc4e3a9/README.md), not this one: it explains a patch that the gripper needs in Gazebo.

### Common problems

| Symptom | Fix |
|---|---|
| `ros2: command not found` or `Package 'cv_franka_bridge' not found` | One of the three `source` lines is missing in this terminal |
| `package 'franka_bringup' not found` | `source ~/franka_ros2_ws/install/setup.bash`, then source this repo again |
| `error: externally-managed-environment` | Use the `pip` command of step 3, with its variable |
| `No module named 'mediapipe'` when launching | MediaPipe was installed inside a virtual environment: `deactivate` and install it again with step 3 |
| Errors after changing ROS version | Delete `build`, `install` and `log`, and build again |

The controller only depends on `ros2_control`, KDL and Eigen (not on libfranka), so it does not depend on the version of `franka_ros2`. The launch files do: they use the packages and arguments of its `jazzy` branch.

## Usage

### Simulation in RViz (no robot)

```sh
ros2 launch cv_franka_bridge teleop.launch.py use_fake_hardware:=true
```

Simulated hardware (`mock_components`) has no dynamics, so the controller follows the same reference **kinematically** (position interface, no compliance). Useful to test the whole camera → hand → twist → robot chain.

### Simulation in Gazebo (with physics)

```sh
ros2 launch cv_franka_bridge teleop_gazebo.launch.py
```

Here the controller runs in **torque mode, as on the real robot**: Franka's Gazebo hardware (`franka_gazebo_hardware/FrankaGazeboHardwareInterface`, loaded by `gz_ros2_control`) compensates gravity like the Franka controller does, and our controller adds the impedance. It is the closest test to the real robot (compliance, gain stability, blocked robot...). The gripper opens and closes by applying a force to both fingers, so it can grasp objects.

**Scene** (`scene`):

- `table` (default): the FR3 on a table with a red, a green and a blue cube (4.5 cm, 50 g) with physics (`cv_franka_bridge/worlds/table_cubes.sdf`). The table surface is z = 0 in the robot base frame and the cubes are in front of the robot at x = 0.5 m, y = −0.15 / 0 / 0.15 m. In this scene the workspace goes down to the table so the cubes can be picked up.
- `empty`: the robot on the ground of an empty world.

**Second finger:** the second finger of the Franka Hand has a `<mimic>` tag, which is not enforced on effort-driven joints. The launch file adds that joint to the `ros2_control` block of the generated URDF with `mimic="false"` (required by ros2_control in Jazzy for a mimic joint with command interfaces), so the gripper controller (`gripper_effort_controller`) drives both fingers.

Requirements: `franka_ros2` (`jazzy` branch) built with `franka_gazebo_bringup`, `franka_gazebo_hardware` and `gz_ros2_control` (all in its `dependency.repos`), and Gazebo Harmonic (`gz sim`). `ros_gz` is **not** needed: Gazebo is started directly and the robot is spawned with Gazebo's `create` service.

Arguments: `camera_type` (see [Camera](#camera-stereo-x-y-z-or-normal-x-y)), `gz_gui:=false` (no Gazebo window), `scene`, `use_camera`, `use_teleop`, `use_rviz`, `load_gripper`, `arm_id`, `ee_link`, `controllers_file` (gains, default `cv_franka_bridge/config/teleop_controllers_gazebo.yaml`).

Limits of the simulation:

- `arm_id`: `fr3` and `fp3` work; Gazebo rejects the `fer` model of `franka_description` (invalid inertia of `fer_link4`). The RViz simulation works with the three of them.
- `load_gripper:=false`: the bare last link has almost no inertia, so the launch file limits `damping_ratio.rotation` to 0.1; with the usual 0.7 joint 7 vibrates and shakes the arm.

Test the controller in Gazebo without a camera:

```sh
ros2 launch cv_franka_bridge teleop_gazebo.launch.py use_camera:=false use_teleop:=false
ros2 topic pub -r 50 /cartesian_impedance_twist_controller/cmd_twist geometry_msgs/msg/TwistStamped \
  "{header: {frame_id: fr3_link0}, twist: {linear: {y: 0.05}}}"
```

RViz opens with the fixed frame `fr3_link0`: the RViz configuration of `franka_description` uses `base`, a link that does not exist in the Gazebo URDF (its root is `world`), and with it RViz cannot transform anything and does not draw the robot.

Details: the robot is generated from `franka_gazebo_bringup/urdf/franka_arm.gazebo.xacro` (in Jazzy, `franka_description` no longer contains the ros2_control/Gazebo blocks). That xacro hardcodes the controller YAML of the Gazebo plugin in the URDF (`franka_gazebo_bringup/config/franka_gazebo_controllers.yaml`); the launch file replaces it in the generated URDF with a copy of `controllers_file` adapted to `arm_id`, `load_gripper` and `ee_link`, without modifying `franka_ros2`. The generated URDF and YAML are `/tmp/<arm_id>_teleop_gazebo.{urdf,yaml}`, so run only one Gazebo teleoperation at a time. The `joint_state_broadcaster` (inside Gazebo) stamps its messages with simulation time; `joint_state_publisher` republishes them on `/joint_states` with the system time, so RViz and TF work without a `/clock` bridge.

> If Gazebo prints `Failed to load system plugin [gz_ros2_control-system]` or `libpinocchio_*.so.3.x: cannot open shared object file`, apt upgraded `ros-jazzy-pinocchio` after `franka_ros2` was built. Rebuild it: `cd ~/franka_ros2_ws && colcon build --symlink-install --packages-above libfranka`. (The same problem also breaks `franka_hardware`, used for the real robot.)

### Real robot

```sh
ros2 launch cv_franka_bridge teleop.launch.py use_fake_hardware:=false robot_ip:=192.168.1.11
```

Here the controller uses the **torque** interface (real Cartesian impedance). Before the first run, read [First run on the real robot](#first-run-on-the-real-robot).

Useful arguments: `camera_type`, `video_device`, `use_rviz`, `use_camera`, `use_teleop`, `load_gripper`, `arm_id`, `ee_link`, `controllers_file`, `teleop_file` (`ros2 launch cv_franka_bridge teleop.launch.py --show-args`).

### Camera: stereo (x, y, z) or normal (x, y)

Both launch files (`teleop.launch.py` and `teleop_gazebo.launch.py`) accept:

| Argument | Values | |
|---|---|---|
| `camera_type` | `stereo` (default) | RealSense: colour + aligned depth. The hand is tracked in **x, y, z**. |
| | `mono` | Normal camera, e.g. the laptop webcam (`usb_cam`). No depth: the hand is tracked in **x, y** only. |
| `video_device` | `/dev/video0` | Device of the normal camera. |
| `video_pixel_format` | `mjpeg2rgb` | `usb_cam` pixel format; `yuyv2rgb` for webcams without MJPEG. |

Test the controller in Gazebo with the webcam:

```sh
ros2 launch cv_franka_bridge teleop_gazebo.launch.py camera_type:=mono
```

In `mono` mode (`handcv` `tracking_mode: xy`) the palm is always placed at the fixed distance `fixed_depth` (0.5 m): **z does not change**, and x, y are the motion in the image scaled to that distance (with the hand ~0.5 m from the camera, the robot moves as much as the hand). With the default mapping, hand left/right → robot y, hand up/down → robot z; the robot x axis (depth) stays still. The webcam is not calibrated (`usb_cam` publishes K = 0), so the intrinsics are computed from `fallback_hfov_deg` (60°); this only affects the scale of the motion. Both parameters are in `handcv/config/handcv.yaml`.

### Gestures

Each gesture has to be **held for 1 s** to trigger (`gesture_hold_time` in `teleop.yaml`). Single-frame recogniser glitches (< 0.2 s) do not reset the count. Lowering the thumb to start following only takes 0.3 s (`release_hold_time`).

- **Thumb up (Thumb_Up)** – Arms the teleoperation and acts as a *clutch*: while the thumb is up the robot **does not move** and you can reposition your hand in the frame. When you lower the thumb the robot starts following the hand from wherever both are (relative motion, it never jumps).
- **Thumb down (Thumb_Down)** – Stops following until the next thumb up.
- **Closed fist (Closed_Fist)** – Closes the gripper.
- **Open palm (Open_Palm)** – Opens the gripper.

Lower the thumb into a relaxed hand: a fist or an open palm that is held for 1 s also moves the gripper.

If the hand leaves the frame the robot stops and holds its position (`HOLD`); when the hand comes back it continues without jumping. The state is published on `/teleop_state` (`DISARMED`, `CLUTCH`, `TRACKING`, `HOLD`) and, in more detail, on `/teleop_status` (`hand_interfaces/TeleopStatus`: state, moving/stopped, held gesture, the action it will trigger and its progress, gripper).

### Annotated image and RViz

On top of the hand landmarks, `/cv_image` shows a minimal status in the top left corner:

```
● TRACKING   MOVING 0.12 m/s
CLOSE GRIPPER  60%
```

- first line: the state (`DISARMED` / `CLUTCH` / `TRACKING` / `HOLD`, colour coded) and **STOPPED** or **MOVING** with the commanded speed (plus a small `2D` tag in `mono` mode);
- second line, only while a gesture is held: the action it will trigger (`ARM`, `STOP`, `CLOSE GRIPPER`, `OPEN GRIPPER`, `FOLLOW HAND`) and the hold **percentage**; it fires at 100 %.

The text size scales with the image resolution.

The launch files open RViz with `cv_franka_bridge/config/teleop.rviz`, which already shows the `/cv_image` image docked large on the right, the robot and the controller reference pose (red axes).

By default: moving the hand away from the camera moves the robot forward (+x), hand to the right of the image → robot to its right (−y), hand up → robot up (+z), with a 1:1 scale. Change it with `hand_to_base_axes` and `position_scale` in `cv_franka_bridge/config/teleop.yaml`.

> **Note on handedness:** MediaPipe labels hands assuming a mirrored (selfie) image. With the non-mirrored RealSense image the labels may be swapped. Check `/cv_image`: if your right hand shows up as `Left`, set `hand_label: Left` in `handcv/config/handcv.yaml`.

## The controller: `cartesian_impedance_twist_controller`

Plugin: `cartesian_impedance_twist_controller/CartesianImpedanceTwistController`.

| Topic | Type | |
|---|---|---|
| `~/cmd_twist` (input) | `geometry_msgs/TwistStamped` | Desired end-effector velocity. `frame_id` = base (`fr3_link0`, or empty) or the end effector (`fr3_hand_tcp`). |
| `~/reference_pose` | `geometry_msgs/PoseStamped` | Pose the virtual spring pulls towards. |
| `~/current_pose` | `geometry_msgs/PoseStamped` | Actual end-effector pose. |
| `~/commanded_wrench` | `geometry_msgs/WrenchStamped` | Commanded task-space force/torque. |

In every cycle (1 kHz):

1. **Twist → reference.** The twist is limited in velocity and acceleration and integrated into the reference pose. If commands stop arriving (`twist.command_timeout`, 0.2 s) the reference brakes by itself.
2. **Impedance.** `F = K (x_ref − x) + D (v_ref − J q̇)`, `τ = Jᵀ F + null space + Coriolis`. Gravity is compensated by the robot itself.
3. **Safety.**
   - *Leash*: the reference is never more than `reference.max_position_lead` (6 cm) ahead of the actual end effector, so if the robot is blocked the force is bounded (`K × 0.06 m` = 30 N with the default values).
   - Workspace box (`reference.workspace_min/max`), task force saturation, per-joint torque limit and rate limit, soft spring near the joint limits.
   - On activation the reference is the current pose: nothing moves until a twist arrives.

The parameters are documented in `cartesian_impedance_twist_controller/config/cartesian_impedance_twist_controller.yaml`; the ones used by the launch files are in `cv_franka_bridge/config/teleop_controllers.yaml`. Stiffness, damping and twist limits can be changed at runtime (the change is applied smoothly):

```sh
ros2 param set /cartesian_impedance_twist_controller stiffness.translation "[800.0, 800.0, 800.0]"
ros2 param set /cartesian_impedance_twist_controller twist.max_linear_velocity 0.15
```

More stiffness = follows the hand more closely but is less "soft" on contact. Remember that the maximum force with the robot blocked is `stiffness × max_position_lead`.

Test the controller without a camera:

```sh
ros2 launch cv_franka_bridge teleop.launch.py use_fake_hardware:=true use_camera:=false use_teleop:=false
ros2 topic pub -r 50 /cartesian_impedance_twist_controller/cmd_twist geometry_msgs/msg/TwistStamped \
  "{header: {frame_id: fr3_link0}, twist: {linear: {y: 0.05}}}"
```

To use it with another bringup (e.g. a newer `franka_ros2`), add the controller type to its controllers YAML and start it with the `spawner`.

## Hand tracking: `handcv`

- MediaPipe in **VIDEO** mode (tracks the hand between frames instead of re-detecting it in every frame).
- Always processes the most recent frame (queue of 1, no latency build-up).
- The palm centre is computed from the wrist and the knuckles, which barely move when the hand opens/closes (gripper gestures do not drag the robot).
- Depth = **median** over a window of the depth image **aligned to colour**; jumps are rejected and short gaps are filled.
- Deprojected with the camera intrinsics to a 3D point **in metres** (`/hand_pose`, camera optical frame).
- **One Euro filter**: heavy smoothing when the hand is still, little lag when it moves fast.

Live filter tuning (`handcv/config/handcv.yaml`):

```sh
ros2 param set /handcv filter.min_cutoff 0.8   # jitters with the hand still -> lower it
ros2 param set /handcv filter.beta 20.0        # lags when moving fast -> raise it
```

Every 10 s the node prints the frame rate and the processing time. `/cv_image` (annotated image) is only computed when someone is subscribed.

## Bridge: `cv_franka_bridge`

`v = feedforward_gain · v_hand + kp · (target − reference)`

The hand velocity term removes the lag of a pure proportional control; dead bands keep noise from moving the robot. All parameters (gains, scale, axes, workspace box, gripper) are commented in `cv_franka_bridge/config/teleop.yaml`.

On the real robot the gripper uses the `/franka_gripper/grasp` and `/franka_gripper/move` actions of `franka_gripper` (parameter `gripper_namespace`).

## First run on the real robot

The controller commands **torque** directly. It has been tested in simulation and in `ros2_control` with simulated hardware, **but not on a physical FR3**; the first time, go step by step and keep the emergency stop at hand:

1. Move the robot to a comfortable posture (for example `ros2 launch franka_bringup example.launch.py controller_names:=move_to_start_example_controller`, with your `robot_ip` in `franka_bringup/config/franka.config.yaml`) and stop that launch before continuing.
2. Start only the controller: `ros2 launch cv_franka_bridge teleop.launch.py use_fake_hardware:=false robot_ip:=<ip> use_camera:=false use_teleop:=false`. The robot must stay still; push it by hand: it should give way like a spring and come back.
3. Send a small twist with `ros2 topic pub` (see above, 0.02–0.05 m/s) and check the direction, and that it stops when the command stops.
4. If it vibrates, lower `damping_ratio.rotation` (or the stiffness). If it follows the reference with too much error, raise the stiffness gradually.
5. Now start it with the camera and the teleoperation.

If the robot goes into a reflex/error: `ros2 action send_goal /action_server/error_recovery franka_msgs/action/ErrorRecovery {}` and launch again.

## Tests

```sh
colcon test --packages-select cartesian_impedance_twist_controller && colcon test-result --verbose
(cd src/handcv && python3 -m pytest -p no:anyio test)
(cd src/cv_franka_bridge && python3 -m pytest -p no:anyio test)
```

The controller tests include a closed-loop dynamic simulation of the FR3 (twist tracking, watchdog, blocked robot, compliance to external forces, joint limits) and a test that loads the plugin in a real `controller_manager` with simulated hardware.

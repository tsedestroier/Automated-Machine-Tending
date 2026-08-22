# UR5e Automated Machine Tending — Final Code Submission

## 1. Project overview

This package contains the Python source code, configuration references, validation results, and sample outputs used to validate an automated machine-tending motion with a UR5e manipulator in ROS 2.

The analyzed task is an A-to-B transfer of a modeled 2 kg workpiece from a supply/pick-up configuration to a CNC loading configuration. The workflow covers:

1. Quintic joint-space trajectory generation.
2. Inverse-kinematics branch search with MoveIt 2.
3. Jacobian and singularity analysis.
4. Collision/state-validity checking.
5. ROS 2 trajectory execution and controller tracking.
6. Rigid-body inverse dynamics with Pinocchio RNEA.
7. Payload center-of-mass and trajectory-duration sensitivity studies.

## 2. Minimum requirements

The project was executed with the following environment:

- Ubuntu 24.04 LTS (VMware virtual machine)
- ROS 2 Jazzy
- Python 3.12
- MoveIt 2
- Universal Robots ROS 2 Driver / UR Description / UR MoveIt configuration
- NumPy
- Matplotlib
- Pinocchio 4.x (`import pinocchio`)
- ROS 2 Python packages used by the scripts: `rclpy`, `sensor_msgs`, `trajectory_msgs`, `control_msgs`, `moveit_msgs`, `std_msgs`

The UR5e ROS workspace must be built before running scripts that depend on ROS topics, services, actions, or the runtime robot description.

See `DEPENDENCIES.md` for the dependency list and `docs/VALIDATION_RESULTS.md` for the principal numerical results.

## 3. Package structure

```text
UR5e_Final_Code_Submission/
├── README.md
├── DEPENDENCIES.md
├── scripts/
│   ├── quintic_trajectory.py
│   ├── search_ik_branches.py
│   ├── jacobian_analysis.py
│   ├── check_quintic_collision.py
│   ├── execute_quintic_ros.py
│   ├── execute_quintic_controller_state.py
│   ├── inverse_dynamics_ur5e.py
│   ├── payload_com_sensitivity.py
│   └── torque_time_comparison.py
├── config/
│   ├── ur5e_runtime_robot_description.urdf
│   ├── joint_limits.yaml
│   ├── kinematics.yaml
│   └── moveit_controllers.yaml
├── results/
│   ├── trajectory/
│   ├── jacobian/
│   ├── collision/
│   ├── controller_tracking/
│   ├── dynamics/
│   ├── frame_check/
│   └── rosbag/
├── sample_output/
└── docs/
    └── VALIDATION_RESULTS.md
```

`build/`, `install/`, `log/`, `.git/`, `__pycache__/`, and third-party source repositories are intentionally not included because they are generated or externally maintained dependencies rather than project source code.

## 4. Workspace setup

Create or use a ROS 2 workspace containing the Universal Robots ROS 2 packages and build it with `colcon`.

Before every ROS-related terminal:

```bash
cd ~/ur5e_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
```

The scripts in this submission were originally executed from:

```text
~/ur5e_ws/scripts/
```

If reproducing the project exactly, copy the contents of this package's `scripts/` directory into `~/ur5e_ws/scripts/` and the preserved result/config files into the corresponding project folders as needed.

## 5. Start the UR5e mock-hardware environment

### Terminal 1 — UR driver / controller

```bash
cd ~/ur5e_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash

ros2 launch ur_robot_driver ur_control.launch.py \
  ur_type:=ur5e \
  robot_ip:=192.168.1.100 \
  use_mock_hardware:=true \
  launch_rviz:=false
```

Keep this terminal running.

### Terminal 2 — MoveIt 2 and RViz

```bash
cd ~/ur5e_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash

ros2 launch ur_moveit_config ur_moveit.launch.py \
  ur_type:=ur5e \
  use_mock_hardware:=true \
  launch_rviz:=true
```

Keep this terminal running. RViz should display the UR5e and the MoveIt MotionPlanning panel.

### Terminal 3 — Project scripts

```bash
cd ~/ur5e_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
```

Check that the trajectory controller is active:

```bash
ros2 control list_controllers
```

The expected active controller is `scaled_joint_trajectory_controller`.

## 6. Reproduce the main workflow

### 6.1 Generate the quintic trajectory

```bash
python3 ~/ur5e_ws/scripts/quintic_trajectory.py
```

This generates the A-to-B quintic joint-space trajectory and checks velocity and acceleration constraints.

### 6.2 Search / verify IK branches

With MoveIt running:

```bash
python3 ~/ur5e_ws/scripts/search_ik_branches.py
```

This uses MoveIt inverse kinematics to evaluate alternative joint configurations for the same Cartesian target.

### 6.3 Jacobian and singularity analysis

```bash
python3 ~/ur5e_ws/scripts/jacobian_analysis.py
```

The final branch was selected to avoid the detected elbow singularity and improve Jacobian conditioning.

### 6.4 Collision/state-validity check

With MoveIt running:

```bash
python3 ~/ur5e_ws/scripts/check_quintic_collision.py
```

The script samples the planned trajectory and calls MoveIt state validity.

### 6.5 Execute and record controller tracking

The execution script performs a start-position check. The robot must first be moved close to Point A.

Expected Point A joint vector in radians:

```text
[ 1.40283854, -0.08432502, -0.75000950,
 -0.76438173, -1.56578189, -0.16770762 ]
```

Approximate values in degrees for convenient RViz entry:

```text
shoulder_pan_joint   80.38 deg
shoulder_lift_joint  -4.83 deg
elbow_joint          -42.97 deg
wrist_1_joint        -43.80 deg
wrist_2_joint        -89.71 deg
wrist_3_joint         -9.61 deg
```

After moving the robot to A in RViz using **Plan & Execute**, run:

```bash
python3 ~/ur5e_ws/scripts/execute_quintic_controller_state.py
```

This sends the trajectory through `FollowJointTrajectory`, records controller reference and feedback, and generates tracking plots/CSV data.

`execute_quintic_ros.py` is an earlier execution implementation retained for traceability; `execute_quintic_controller_state.py` is the principal final tracking script.

### 6.6 Inverse dynamics

With `/robot_description` available from the running ROS environment:

```bash
python3 ~/ur5e_ws/scripts/inverse_dynamics_ur5e.py
```

The script loads the runtime URDF into Pinocchio and evaluates theoretical joint torque using RNEA along the trajectory.

### 6.7 Payload COM sensitivity

```bash
python3 ~/ur5e_ws/scripts/payload_com_sensitivity.py
```

This repeats the dynamics calculation for a 2 kg payload with center-of-mass offsets of 0, 50, and 100 mm along the tool-frame Z direction.

### 6.8 Torque vs time and shorter-duration sensitivity

```bash
python3 ~/ur5e_ws/scripts/torque_time_comparison.py
```

This produces full torque histories for:

- T = 1.60 s and 1.50 s
- COM = 0, 50, and 100 mm

It also checks the velocity and acceleration constraints for both durations and creates comparison plots.

## 7. Expected validation results

The principal final results included in `results/` are:

- Final selected trajectory duration: 1.60 s
- Maximum velocity: 2.1225 rad/s < 3.1416 rad/s
- Maximum acceleration: 4.0847 rad/s² < 5.0 rad/s²
- Revised minimum singular value: approximately 0.02757
- Revised Jacobian condition number: approximately 73.28
- Collision check: 401 sampled configurations, 0 invalid states
- Controller tracking: overall RMSE approximately 0.0364° in the mock-hardware run represented by the preserved plots/results
- Nominal 2 kg inverse-dynamics critical joint: shoulder_lift_joint (J2)
- J2 nominal COM peak: approximately 77.73 Nm of a 150 Nm modeled effort limit
- J2 at 100 mm COM offset and T = 1.60 s: approximately 78.47 Nm (52.31%)
- J2 at 100 mm COM offset and T = 1.50 s: approximately 79.55 Nm (53.03%)
- T = 1.50 s remains within the tested velocity and acceleration limits

See `docs/VALIDATION_RESULTS.md` and the CSV/PNG files in `results/` for traceable evidence.

## 8. Sample output

The `sample_output/` folder includes representative generated plots for:

- Controller reference vs feedback
- Jacobian minimum singular value
- Peak torque vs effort limits
- J2 torque vs payload COM offset
- J2 torque comparison for 1.60 s vs 1.50 s

These files are provided as quick visual evidence that the project scripts generated meaningful validation outputs.

## 9. Important scope limitations

- Controller execution was validated with ROS 2 mock hardware, not a physical UR5e.
- Mock hardware does not provide meaningful physical motor torque measurements.
- Dynamic torque is therefore a theoretical rigid-body inverse-dynamics calculation based on the runtime URDF and Pinocchio RNEA.
- Collision results apply to the geometry loaded in the MoveIt planning scene; they are not a claim about every possible physical CNC-cell obstacle.
- The 2 kg workpiece is represented as a simplified rigid payload for dynamics analysis.

## 10. Authors

Domenica Romero  
Stefano Peñaloza

Course: MCTG1021 — Mobile and Articulated Robots

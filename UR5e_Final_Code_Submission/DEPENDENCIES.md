# Dependency List

## Verified software environment

- Ubuntu 24.04 LTS
- ROS 2 Jazzy
- Python 3.12
- MoveIt 2
- Universal Robots ROS 2 Driver
- Universal Robots ROS 2 Description
- UR MoveIt configuration
- Pinocchio 4.x

## Python modules imported by the project

- `numpy`
- `matplotlib`
- `pinocchio`
- `csv` (Python standard library)
- `pathlib` (Python standard library)
- `sys` (Python standard library)

## ROS 2 Python interfaces used

- `rclpy`
- `sensor_msgs`
- `trajectory_msgs`
- `control_msgs`
- `moveit_msgs`
- `std_msgs`

## ROS runtime capabilities required

Depending on the script, the following ROS resources are required:

- `/joint_states`
- `/robot_description`
- MoveIt `GetPositionIK` service
- MoveIt `GetStateValidity` service
- `FollowJointTrajectory` action
- `scaled_joint_trajectory_controller`

## Notes

ROS/MoveIt/Universal Robots packages are intentionally not vendored inside this submission. They should be installed or built in the ROS 2 Jazzy workspace. The `config/` directory contains the configuration/reference files preserved from the environment used for the final project.

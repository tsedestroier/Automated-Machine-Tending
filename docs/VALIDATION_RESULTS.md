# Validation Results Summary

This document gives a concise index of the principal numerical validation results contained in the package.

## Kinematics and reference frames

The analytical DH implementation was compared using the consistent `base -> tool0` frame convention after identifying the `base_link -> base` rotation. The preserved frame check is in:

- `results/frame_check/base_link_to_base.txt`

## Singularity analysis

The initial IK branch crossed the detected elbow singularity. The revised branch retained the Cartesian target while selecting a different joint-space solution.

Representative final values:

- Revised minimum singular value: approximately 0.02757356
- Revised condition number: approximately 73.2765

Evidence:

- `results/jacobian/jacobian_analysis.csv`
- `results/jacobian/minimum_singular_value.png`
- `results/jacobian/elbow_joint_q3.png`

## Quintic trajectory

Final nominal duration:

- T = 1.60 s
- Maximum velocity = 2.122483 rad/s
- Velocity limit = 3.141593 rad/s — PASS
- Maximum acceleration = 4.084713 rad/s²
- Acceleration limit = 5.0 rad/s² — PASS

Evidence:

- `results/trajectory/revised/quintic_trajectory_A_to_B.csv`
- position, velocity, and acceleration plots in the same folder

## Collision/state-validity test

- 401 sampled configurations
- 0 invalid states in the loaded MoveIt planning scene

Evidence:

- `results/collision/collision_validity_A_to_B.csv`

## Controller tracking

The final trajectory was sent through the ROS 2 trajectory controller in mock hardware. Representative tracking evidence is preserved in:

- `results/controller_tracking/controller_tracking_A_to_B.csv`
- `results/controller_tracking/reference_vs_feedback.png`
- `results/controller_tracking/joint_tracking_error.png`
- `results/controller_tracking/speed_scaling.png`

The preserved project run reported approximately:

- Overall RMSE = 0.0364°
- Maximum tracking error = 0.4287°
- Final error ≈ 0°
- Speed scaling = 1.0

These are mock-hardware controller-tracking results, not physical-robot accuracy measurements.

## Inverse dynamics — nominal 2 kg payload

The runtime URDF was loaded into Pinocchio and evaluated with RNEA.

Critical nominal result:

- Most highly loaded joint: `shoulder_lift_joint` (J2)
- Peak torque ≈ 77.73 Nm
- Modeled J2 effort limit = 150 Nm
- Utilization ≈ 51.82%

Evidence:

- `results/dynamics/inverse_dynamics_A_to_B.csv`
- `results/dynamics/peak_torque_vs_limits.png`

## Payload center-of-mass sensitivity

For a fixed payload mass of 2 kg, the payload COM was displaced along tool0 Z by 0, 50, and 100 mm.

At T = 1.60 s:

- J2, COM 0 mm: 77.72540 Nm
- J2, COM 50 mm: 78.06800 Nm
- J2, COM 100 mm: 78.46960 Nm = 52.31% utilization
- Most COM-sensitive joint by absolute peak change from 0 to 100 mm: elbow_joint (J3), increase ≈ 1.03274 Nm

Evidence:

- `results/dynamics/payload_com_sensitivity.csv`
- `results/dynamics/payload_com_sensitivity.png`
- `results/dynamics/torque_time/`

## Shorter trajectory-duration test

The dynamic study was repeated with T = 1.50 s.

Motion constraints:

- Maximum velocity = 2.263982 rad/s < 3.141593 rad/s — PASS
- Maximum acceleration = 4.647495 rad/s² < 5.0 rad/s² — PASS

Worst analyzed J2 case at COM = 100 mm:

- T = 1.60 s: 78.46960 Nm (52.31%)
- T = 1.50 s: 79.55087 Nm (53.03%)

This demonstrates that reducing motion duration increases dynamic demand while the tested 1.50 s case remains within the selected kinematic and modeled effort constraints.

Evidence:

- `results/dynamics/torque_time/torque_time_summary.csv`
- full torque-history CSV files
- torque-time comparison plots

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint"
]

# Measured configuration at Point A - Supply / Pick-up
q_A = np.array([
    1.4028385405757973,
    -0.08432502433033358,
    -0.7500095038919511,
    -0.7643817298022922,
    -1.5657818921777924,
    -0.16770761903766324
])

# Measured configuration at Point B - CNC Loading
q_B = np.array([
    0.2635602515643113,
    -0.7849413815595495,
    -0.1680459044576313,
    -2.143166933069318,
    -1.9588325266404143,
    1.6434778204107083
])

# ============================================================
# UR5e / MOVEIT LIMITS
# ============================================================

# Position limits [rad]
q_min = np.array([
    -2*np.pi,
    -2*np.pi,
    -np.pi,
    -2*np.pi,
    -2*np.pi,
    -2*np.pi
])

q_max = np.array([
    2*np.pi,
    2*np.pi,
    np.pi,
    2*np.pi,
    2*np.pi,
    2*np.pi
])

# UR5e joint velocity limit
MAX_VELOCITY = np.pi       # rad/s = 180 deg/s

# Conservative acceleration limit used by MoveIt
MAX_ACCELERATION = 5.0     # rad/s^2

# ============================================================
# QUINTIC TRAJECTORY CONSTANTS
# ============================================================

delta_q = q_B - q_A

# For h(s) = 10s^3 - 15s^4 + 6s^5:
#
# max |dh/ds|   = 1.875
# max |d2h/ds2| = 10/sqrt(3)

C_V = 1.875
C_A = 10.0 / np.sqrt(3.0)

# Minimum duration imposed by velocity
T_velocity = (
    C_V * np.abs(delta_q) / MAX_VELOCITY
)

# Minimum duration imposed by acceleration
T_acceleration = np.sqrt(
    C_A * np.abs(delta_q) / MAX_ACCELERATION
)

T_min_velocity = np.max(T_velocity)
T_min_acceleration = np.max(T_acceleration)

T_min = max(
    T_min_velocity,
    T_min_acceleration
)

# Add 10% safety margin and round upward to 0.1 s
T = np.ceil((1.10 * T_min) * 10.0) / 10.0

# ============================================================
# TRAJECTORY GENERATION
# ============================================================

N = 1001

t = np.linspace(0.0, T, N)
s = t / T

# Quintic blending function
h = (
    10*s**3
    - 15*s**4
    + 6*s**5
)

# First derivative with respect to time
h_dot = (
    30*s**2
    - 60*s**3
    + 30*s**4
) / T

# Second derivative with respect to time
h_ddot = (
    60*s
    - 180*s**2
    + 120*s**3
) / T**2

# Joint trajectories
q = q_A + np.outer(h, delta_q)

q_dot = np.outer(h_dot, delta_q)

q_ddot = np.outer(h_ddot, delta_q)

# ============================================================
# VALIDATION
# ============================================================

max_velocity_measured = np.max(
    np.abs(q_dot),
    axis=0
)

max_acceleration_measured = np.max(
    np.abs(q_ddot),
    axis=0
)

position_ok = np.all(
    (q >= q_min) &
    (q <= q_max),
    axis=0
)

velocity_ok = (
    max_velocity_measured <= MAX_VELOCITY
)

acceleration_ok = (
    max_acceleration_measured <= MAX_ACCELERATION
)

# ============================================================
# PRINT RESULTS
# ============================================================

print("\n==============================================")
print(" UR5e QUINTIC JOINT-SPACE TRAJECTORY")
print("==============================================")

print("\nPoint A:")
print(q_A)

print("\nPoint B:")
print(q_B)

print("\nDelta q:")
print(delta_q)

print("\n----------------------------------------------")
print("TRAJECTORY DURATION")
print("----------------------------------------------")

print(
    f"Minimum from velocity     : "
    f"{T_min_velocity:.4f} s"
)

print(
    f"Minimum from acceleration : "
    f"{T_min_acceleration:.4f} s"
)

print(
    f"Minimum required duration : "
    f"{T_min:.4f} s"
)

print(
    f"Selected duration (+10%)  : "
    f"{T:.4f} s"
)

print("\n----------------------------------------------")
print("JOINT CONSTRAINT CHECK")
print("----------------------------------------------")

for i, name in enumerate(JOINT_NAMES):

    print(f"\n{name}")

    print(
        f"  Max velocity     : "
        f"{max_velocity_measured[i]:.4f} rad/s"
    )

    print(
        f"  Velocity limit   : "
        f"{MAX_VELOCITY:.4f} rad/s"
    )

    print(
        f"  Max acceleration : "
        f"{max_acceleration_measured[i]:.4f} rad/s^2"
    )

    print(
        f"  Accel. limit     : "
        f"{MAX_ACCELERATION:.4f} rad/s^2"
    )

    print(
        f"  Position limit   : "
        f"{'PASS' if position_ok[i] else 'FAIL'}"
    )

    print(
        f"  Velocity limit   : "
        f"{'PASS' if velocity_ok[i] else 'FAIL'}"
    )

    print(
        f"  Accel. limit     : "
        f"{'PASS' if acceleration_ok[i] else 'FAIL'}"
    )

# ============================================================
# BOUNDARY CONDITIONS
# ============================================================

print("\n----------------------------------------------")
print("BOUNDARY CONDITIONS")
print("----------------------------------------------")

print("\nq(0):")
print(q[0])

print("\nq(T):")
print(q[-1])

print("\nq_dot(0):")
print(q_dot[0])

print("\nq_dot(T):")
print(q_dot[-1])

print("\nq_ddot(0):")
print(q_ddot[0])

print("\nq_ddot(T):")
print(q_ddot[-1])

# ============================================================
# SAVE RESULTS
# ============================================================

output_dir = Path.home() / "ur5e_ws/results/trajectory"
output_dir.mkdir(parents=True, exist_ok=True)

columns = [t]

headers = ["time_s"]

for i, name in enumerate(JOINT_NAMES):
    columns.append(q[:, i])
    headers.append(f"{name}_position_rad")

for i, name in enumerate(JOINT_NAMES):
    columns.append(q_dot[:, i])
    headers.append(f"{name}_velocity_rad_s")

for i, name in enumerate(JOINT_NAMES):
    columns.append(q_ddot[:, i])
    headers.append(f"{name}_acceleration_rad_s2")

data = np.column_stack(columns)

csv_file = output_dir / "quintic_trajectory_A_to_B.csv"

np.savetxt(
    csv_file,
    data,
    delimiter=",",
    header=",".join(headers),
    comments=""
)

# ============================================================
# POSITION PLOT
# ============================================================

plt.figure(figsize=(10, 6))

for i, name in enumerate(JOINT_NAMES):
    plt.plot(
        t,
        q[:, i],
        label=name
    )

plt.xlabel("Time [s]")
plt.ylabel("Joint position [rad]")
plt.title("UR5e Quintic Trajectory - Joint Position")
plt.grid(True)
plt.legend()
plt.tight_layout()

position_plot = (
    output_dir /
    "quintic_joint_position.png"
)

plt.savefig(
    position_plot,
    dpi=300
)

plt.close()

# ============================================================
# VELOCITY PLOT
# ============================================================

plt.figure(figsize=(10, 6))

for i, name in enumerate(JOINT_NAMES):
    plt.plot(
        t,
        q_dot[:, i],
        label=name
    )

plt.axhline(
    MAX_VELOCITY,
    linestyle="--",
    label="Velocity limit"
)

plt.axhline(
    -MAX_VELOCITY,
    linestyle="--"
)

plt.xlabel("Time [s]")
plt.ylabel("Joint velocity [rad/s]")
plt.title("UR5e Quintic Trajectory - Joint Velocity")
plt.grid(True)
plt.legend()
plt.tight_layout()

velocity_plot = (
    output_dir /
    "quintic_joint_velocity.png"
)

plt.savefig(
    velocity_plot,
    dpi=300
)

plt.close()

# ============================================================
# ACCELERATION PLOT
# ============================================================

plt.figure(figsize=(10, 6))

for i, name in enumerate(JOINT_NAMES):
    plt.plot(
        t,
        q_ddot[:, i],
        label=name
    )

plt.axhline(
    MAX_ACCELERATION,
    linestyle="--",
    label="Acceleration limit"
)

plt.axhline(
    -MAX_ACCELERATION,
    linestyle="--"
)

plt.xlabel("Time [s]")
plt.ylabel("Joint acceleration [rad/s²]")
plt.title("UR5e Quintic Trajectory - Joint Acceleration")
plt.grid(True)
plt.legend()
plt.tight_layout()

acceleration_plot = (
    output_dir /
    "quintic_joint_acceleration.png"
)

plt.savefig(
    acceleration_plot,
    dpi=300
)

plt.close()

# ============================================================
# FINAL STATUS
# ============================================================

overall_ok = (
    np.all(position_ok)
    and np.all(velocity_ok)
    and np.all(acceleration_ok)
)

print("\n==============================================")

if overall_ok:
    print("FINAL RESULT: ALL CONSTRAINTS SATISFIED")
else:
    print("FINAL RESULT: TRAJECTORY VIOLATES CONSTRAINTS")

print("==============================================")

print("\nSaved files:")

print(csv_file)
print(position_plot)
print(velocity_plot)
print(acceleration_plot)

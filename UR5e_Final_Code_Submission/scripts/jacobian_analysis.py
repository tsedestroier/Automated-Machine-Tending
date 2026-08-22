import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# UR5e DH PARAMETERS
# ============================================================

a = np.array([
    0.0,
    -0.4250,
    -0.3922,
    0.0,
    0.0,
    0.0
])

alpha = np.array([
    np.pi/2,
    0.0,
    0.0,
    np.pi/2,
    -np.pi/2,
    0.0
])

d = np.array([
    0.1625,
    0.0,
    0.0,
    0.1333,
    0.0997,
    0.0996
])

# ============================================================
# TRAJECTORY ENDPOINTS
# ============================================================

q_A = np.array([
    1.4028385405757973,
    -0.08432502433033358,
    -0.7500095038919511,
    -0.7643817298022922,
    -1.5657818921777924,
    -0.16770761903766324
])

q_B = np.array([
    0.2635602515643113,
    -0.7849413815595495,
    -0.1680459044576313,
    -2.143166933069318,
    -1.9588325266404143,
    1.6434778204107083
])

T_TOTAL = 1.6
N = 1001

# ============================================================
# DH TRANSFORMATION
# ============================================================

def dh_matrix(a_i, alpha_i, d_i, theta_i):

    c = np.cos(theta_i)
    s = np.sin(theta_i)

    ca = np.cos(alpha_i)
    sa = np.sin(alpha_i)

    return np.array([
        [
            c,
            -s * ca,
            s * sa,
            a_i * c
        ],
        [
            s,
            c * ca,
            -c * sa,
            a_i * s
        ],
        [
            0.0,
            sa,
            ca,
            d_i
        ],
        [
            0.0,
            0.0,
            0.0,
            1.0
        ]
    ])

# ============================================================
# FORWARD KINEMATICS + GEOMETRIC JACOBIAN
# ============================================================

def forward_kinematics_and_jacobian(q):

    T = np.eye(4)

    origins = [T[:3, 3].copy()]
    z_axes = [T[:3, 2].copy()]

    for i in range(6):

        T = T @ dh_matrix(
            a[i],
            alpha[i],
            d[i],
            q[i]
        )

        origins.append(
            T[:3, 3].copy()
        )

        z_axes.append(
            T[:3, 2].copy()
        )

    o_n = origins[-1]

    J = np.zeros((6, 6))

    for i in range(6):

        z = z_axes[i]
        o = origins[i]

        # Linear velocity component
        J[0:3, i] = np.cross(
            z,
            o_n - o
        )

        # Angular velocity component
        J[3:6, i] = z

    return T, J

# ============================================================
# QUINTIC TRAJECTORY
# ============================================================

t = np.linspace(
    0.0,
    T_TOTAL,
    N
)

s = t / T_TOTAL

h = (
    10*s**3
    - 15*s**4
    + 6*s**5
)

delta_q = q_B - q_A

q_trajectory = (
    q_A
    + np.outer(
        h,
        delta_q
    )
)

# ============================================================
# JACOBIAN ANALYSIS
# ============================================================

sigma_min = np.zeros(N)
sigma_max = np.zeros(N)
condition_number = np.zeros(N)
reciprocal_condition = np.zeros(N)
determinant = np.zeros(N)

cartesian_position = np.zeros((N, 3))

for k in range(N):

    q = q_trajectory[k]

    T_fk, J = (
        forward_kinematics_and_jacobian(q)
    )

    cartesian_position[k] = (
        T_fk[0:3, 3]
    )

    singular_values = (
        np.linalg.svd(
            J,
            compute_uv=False
        )
    )

    sigma_max[k] = singular_values[0]
    sigma_min[k] = singular_values[-1]

    determinant[k] = np.linalg.det(J)

    if sigma_min[k] > 1e-12:

        condition_number[k] = (
            sigma_max[k]
            /
            sigma_min[k]
        )

        reciprocal_condition[k] = (
            sigma_min[k]
            /
            sigma_max[k]
        )

    else:

        condition_number[k] = np.inf
        reciprocal_condition[k] = 0.0

# ============================================================
# FIND MOST CRITICAL POINT
# ============================================================

critical_index = np.argmin(
    sigma_min
)

critical_time = t[critical_index]

critical_q = (
    q_trajectory[critical_index]
)

critical_sigma = (
    sigma_min[critical_index]
)

critical_condition = (
    condition_number[critical_index]
)

print("\n==============================================")
print(" UR5e JACOBIAN / SINGULARITY ANALYSIS")
print("==============================================")

print(
    f"\nMinimum singular value: "
    f"{critical_sigma:.8f}"
)

print(
    f"Critical time: "
    f"{critical_time:.4f} s"
)

print(
    f"Condition number: "
    f"{critical_condition:.4f}"
)

print("\nCritical joint configuration:")

for i, value in enumerate(critical_q):
    print(
        f"q{i+1} = "
        f"{value:.8f} rad "
        f"({np.degrees(value):.4f} deg)"
    )

print("\nDeterminant at critical point:")

print(
    f"{determinant[critical_index]:.10e}"
)

# ============================================================
# CHECK q3 ZERO CROSSING
# ============================================================

q3 = q_trajectory[:, 2]

crossing_indices = np.where(
    np.sign(q3[:-1])
    !=
    np.sign(q3[1:])
)[0]

if len(crossing_indices) > 0:

    idx = crossing_indices[0]

    print("\n----------------------------------------------")
    print("ELBOW SINGULARITY INDICATOR")
    print("----------------------------------------------")

    print(
        "q3 changes sign between:"
    )

    print(
        f"t = {t[idx]:.4f} s"
        f" -> q3 = {q3[idx]:.6f} rad"
    )

    print(
        f"t = {t[idx+1]:.4f} s"
        f" -> q3 = {q3[idx+1]:.6f} rad"
    )

    print(
        "\nThe trajectory crosses q3 = 0 rad."
    )

# ============================================================
# SAVE OUTPUT
# ============================================================

output_dir = (
    Path.home()
    /
    "ur5e_ws/results/jacobian"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# CSV
# ============================================================

data = np.column_stack([
    t,
    q_trajectory,
    sigma_min,
    sigma_max,
    reciprocal_condition,
    determinant,
    cartesian_position
])

header = (
    "time_s,"
    "q1,q2,q3,q4,q5,q6,"
    "sigma_min,"
    "sigma_max,"
    "reciprocal_condition,"
    "det_J,"
    "x,y,z"
)

csv_file = (
    output_dir
    /
    "jacobian_analysis.csv"
)

np.savetxt(
    csv_file,
    data,
    delimiter=",",
    header=header,
    comments=""
)

# ============================================================
# PLOT 1 - MINIMUM SINGULAR VALUE
# ============================================================

plt.figure(figsize=(10,6))

plt.plot(
    t,
    sigma_min
)

plt.axvline(
    critical_time,
    linestyle="--",
    label=f"Critical point = {critical_time:.3f} s"
)

plt.xlabel("Time [s]")
plt.ylabel("Minimum singular value")
plt.title(
    "UR5e Jacobian - Minimum Singular Value"
)

plt.grid(True)
plt.legend()
plt.tight_layout()

sigma_plot = (
    output_dir
    /
    "minimum_singular_value.png"
)

plt.savefig(
    sigma_plot,
    dpi=300
)

plt.close()

# ============================================================
# PLOT 2 - RECIPROCAL CONDITION INDEX
# ============================================================

plt.figure(figsize=(10,6))

plt.plot(
    t,
    reciprocal_condition
)

plt.axvline(
    critical_time,
    linestyle="--",
    label=f"Critical point = {critical_time:.3f} s"
)

plt.xlabel("Time [s]")
plt.ylabel(
    r"$\sigma_{min}/\sigma_{max}$"
)

plt.title(
    "UR5e Jacobian - Reciprocal Condition Index"
)

plt.grid(True)
plt.legend()
plt.tight_layout()

condition_plot = (
    output_dir
    /
    "reciprocal_condition_index.png"
)

plt.savefig(
    condition_plot,
    dpi=300
)

plt.close()

# ============================================================
# PLOT 3 - q3
# ============================================================

plt.figure(figsize=(10,6))

plt.plot(
    t,
    q3
)

plt.axhline(
    0.0,
    linestyle="--",
    label="q3 = 0"
)

plt.xlabel("Time [s]")
plt.ylabel("Elbow joint q3 [rad]")

plt.title(
    "Elbow Joint During A-to-B Trajectory"
)

plt.grid(True)
plt.legend()
plt.tight_layout()

q3_plot = (
    output_dir
    /
    "elbow_joint_q3.png"
)

plt.savefig(
    q3_plot,
    dpi=300
)

plt.close()

# ============================================================
# PLOT 4 - CARTESIAN PATH
# ============================================================

fig = plt.figure(
    figsize=(8,7)
)

ax = fig.add_subplot(
    111,
    projection="3d"
)

ax.plot(
    cartesian_position[:,0],
    cartesian_position[:,1],
    cartesian_position[:,2]
)

ax.scatter(
    cartesian_position[0,0],
    cartesian_position[0,1],
    cartesian_position[0,2],
    label="Point A"
)

ax.scatter(
    cartesian_position[-1,0],
    cartesian_position[-1,1],
    cartesian_position[-1,2],
    label="Point B"
)

ax.set_xlabel("X [m]")
ax.set_ylabel("Y [m]")
ax.set_zlabel("Z [m]")

ax.set_title(
    "UR5e End-Effector Path A to B"
)

ax.legend()

plt.tight_layout()

path_plot = (
    output_dir
    /
    "cartesian_path_A_to_B.png"
)

plt.savefig(
    path_plot,
    dpi=300
)

plt.close()

print("\nSaved files:")
print(csv_file)
print(sigma_plot)
print(condition_plot)
print(q3_plot)
print(path_plot)

print("\n==============================================")

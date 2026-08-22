import rclpy
from rclpy.node import Node

from std_msgs.msg import String
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy
)

import pinocchio as pin
import numpy as np
import matplotlib.pyplot as plt
import csv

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

PAYLOAD_MASS = 2.0  # kg

TRAJECTORY_DURATION = 1.6

N_SAMPLES = 1001


# Point A - Supply / Pick-up
q_A = np.array([
    1.4028385405757973,
    -0.08432502433033358,
    -0.7500095038919511,
    -0.7643817298022922,
    -1.5657818921777924,
    -0.16770761903766324
])


# Point B - revised IK branch
q_B = np.array([
    0.2635602515643113,
    -0.7849413815595495,
    -0.1680459044576313,
    -2.143166933069318,
    -1.9588325266404143,
    1.6434778204107083
])


# ============================================================
# GET ROBOT DESCRIPTION FROM ROS
# ============================================================

class RobotDescriptionReceiver(Node):

    def __init__(self):

        super().__init__("ur5e_dynamics_description_receiver")

        qos = QoSProfile(depth=1)

        qos.reliability = (
            ReliabilityPolicy.RELIABLE
        )

        qos.durability = (
            DurabilityPolicy.TRANSIENT_LOCAL
        )

        self.robot_description = None

        self.subscription = self.create_subscription(
            String,
            "/robot_description",
            self.callback,
            qos
        )

    def callback(self, msg):

        if self.robot_description is None:

            self.robot_description = msg.data

            self.get_logger().info(
                "Robot description received."
            )


def get_robot_description():

    rclpy.init()

    node = RobotDescriptionReceiver()

    print(
        "\nWaiting for /robot_description..."
    )

    start_time = (
        node.get_clock().now().nanoseconds
    )

    timeout = 10.0

    while (
        rclpy.ok()
        and node.robot_description is None
    ):

        rclpy.spin_once(
            node,
            timeout_sec=0.1
        )

        elapsed = (
            node.get_clock().now().nanoseconds
            -
            start_time
        ) / 1e9

        if elapsed > timeout:

            break

    description = (
        node.robot_description
    )

    node.destroy_node()

    rclpy.shutdown()

    if description is None:

        raise RuntimeError(
            "Could not receive /robot_description. "
            "Make sure the UR5e ROS launch files are running."
        )

    return description


# ============================================================
# TRAJECTORY
# ============================================================

def quintic_trajectory(t, T):

    s = t / T

    h = (
        10.0 * s**3
        - 15.0 * s**4
        + 6.0 * s**5
    )

    h_dot = (
        30.0 * s**2
        - 60.0 * s**3
        + 30.0 * s**4
    ) / T

    h_ddot = (
        60.0 * s
        - 180.0 * s**2
        + 120.0 * s**3
    ) / (T**2)

    delta_q = (
        q_B - q_A
    )

    q = (
        q_A
        +
        delta_q * h
    )

    q_dot = (
        delta_q * h_dot
    )

    q_ddot = (
        delta_q * h_ddot
    )

    return (
        q,
        q_dot,
        q_ddot
    )


# ============================================================
# MODEL UTILITIES
# ============================================================

def total_model_mass(model):

    return sum(
        float(inertia.mass)
        for inertia in model.inertias
    )


def find_tool_frame(model):

    # Standard UR name
    if model.existFrame("tool0"):

        return "tool0"

    # Prefix-safe fallback
    candidates = [
        frame.name
        for frame in model.frames
        if frame.name.endswith("tool0")
    ]

    if len(candidates) == 1:

        return candidates[0]

    raise RuntimeError(
        "Could not uniquely identify tool0 frame. "
        f"Candidates found: {candidates}"
    )


def check_required_joints(model):

    print(
        "\nModel joints:"
    )

    for joint_name in model.names[1:]:

        print(
            "  ",
            joint_name
        )

    for name in JOINT_NAMES:

        if not model.existJointName(name):

            raise RuntimeError(
                f"Joint {name} not found in Pinocchio model."
            )

        jid = model.getJointId(
            name
        )

        if (
            model.nqs[jid] != 1
            or
            model.nvs[jid] != 1
        ):

            raise RuntimeError(
                f"Unexpected joint dimension for {name}."
            )


def build_state_vectors(
    model,
    q_named,
    v_named,
    a_named
):

    q_model = np.zeros(
        model.nq
    )

    v_model = np.zeros(
        model.nv
    )

    a_model = np.zeros(
        model.nv
    )

    for i, name in enumerate(
        JOINT_NAMES
    ):

        jid = model.getJointId(
            name
        )

        q_index = (
            model.idx_qs[jid]
        )

        v_index = (
            model.idx_vs[jid]
        )

        q_model[q_index] = (
            q_named[i]
        )

        v_model[v_index] = (
            v_named[i]
        )

        a_model[v_index] = (
            a_named[i]
        )

    return (
        q_model,
        v_model,
        a_model
    )


def extract_joint_values(
    model,
    vector
):

    result = np.zeros(6)

    for i, name in enumerate(
        JOINT_NAMES
    ):

        jid = model.getJointId(
            name
        )

        index = (
            model.idx_vs[jid]
        )

        result[i] = (
            vector[index]
        )

    return result


# ============================================================
# BUILD ROBOT AND PAYLOAD MODELS
# ============================================================

def build_models(
    robot_description
):

    if not hasattr(
        pin,
        "buildModelFromXML"
    ):

        raise RuntimeError(
            "This Pinocchio installation "
            "does not expose buildModelFromXML."
        )

    # --------------------------------------------------------
    # Robot only
    # --------------------------------------------------------

    model_robot = (
        pin.buildModelFromXML(
            robot_description
        )
    )

    # --------------------------------------------------------
    # Robot + payload
    # --------------------------------------------------------

    model_payload = (
        pin.buildModelFromXML(
            robot_description
        )
    )

    check_required_joints(
        model_robot
    )

    tool_frame_name = (
        find_tool_frame(
            model_payload
        )
    )

    tool_frame_id = (
        model_payload.getFrameId(
            tool_frame_name
        )
    )

    tool_frame = (
        model_payload.frames[
            tool_frame_id
        ]
    )

    parent_joint = (
        tool_frame.parentJoint
    )

    tool_placement = (
        tool_frame.placement
    )

    # --------------------------------------------------------
    # Payload assumption:
    #
    # 2 kg point mass located exactly at tool0.
    #
    # COM relative to tool0 = [0, 0, 0]
    # Rotational inertia around its own COM neglected.
    # --------------------------------------------------------

    payload_inertia = pin.Inertia(
        PAYLOAD_MASS,
        np.zeros(3),
        np.zeros((3, 3))
    )

    model_payload.appendBodyToJoint(
        parent_joint,
        payload_inertia,
        tool_placement
    )

    return (
        model_robot,
        model_payload,
        tool_frame_name
    )


# ============================================================
# INVERSE DYNAMICS
# ============================================================

def inverse_dynamics_components(
    model,
    data,
    q_named,
    v_named,
    a_named
):

    (
        q_model,
        v_model,
        a_model
    ) = build_state_vectors(
        model,
        q_named,
        v_named,
        a_named
    )

    zero_v = np.zeros(
        model.nv
    )

    zero_a = np.zeros(
        model.nv
    )

    # --------------------------------------------------------
    # Complete rigid-body inverse dynamics
    #
    # M(q) qddot + C(q,qdot) + g(q)
    # --------------------------------------------------------

    tau_total_model = (
        pin.rnea(
            model,
            data,
            q_model,
            v_model,
            a_model
        ).copy()
    )

    # --------------------------------------------------------
    # Gravity only
    # --------------------------------------------------------

    tau_gravity_model = (
        pin.rnea(
            model,
            data,
            q_model,
            zero_v,
            zero_a
        ).copy()
    )

    # --------------------------------------------------------
    # Gravity + velocity-dependent terms
    # --------------------------------------------------------

    tau_velocity_plus_gravity = (
        pin.rnea(
            model,
            data,
            q_model,
            v_model,
            zero_a
        ).copy()
    )

    # Coriolis + centrifugal contribution
    tau_velocity_model = (
        tau_velocity_plus_gravity
        -
        tau_gravity_model
    )

    # Inertial acceleration contribution
    tau_inertia_model = (
        tau_total_model
        -
        tau_velocity_plus_gravity
    )

    tau_total = (
        extract_joint_values(
            model,
            tau_total_model
        )
    )

    tau_gravity = (
        extract_joint_values(
            model,
            tau_gravity_model
        )
    )

    tau_velocity = (
        extract_joint_values(
            model,
            tau_velocity_model
        )
    )

    tau_inertia = (
        extract_joint_values(
            model,
            tau_inertia_model
        )
    )

    return (
        tau_total,
        tau_gravity,
        tau_velocity,
        tau_inertia
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=============================================="
    )

    print(
        " UR5e INVERSE DYNAMICS ANALYSIS"
    )

    print(
        "=============================================="
    )

    print(
        f"\nPinocchio version: "
        f"{pin.__version__}"
    )

    print(
        f"Payload mass: "
        f"{PAYLOAD_MASS:.3f} kg"
    )

    print(
        f"Trajectory duration: "
        f"{TRAJECTORY_DURATION:.3f} s"
    )

    # --------------------------------------------------------
    # Get the exact runtime URDF from ROS
    # --------------------------------------------------------

    robot_description = (
        get_robot_description()
    )

    print(
        "\nRobot URDF received successfully."
    )

    # --------------------------------------------------------
    # Build both models
    # --------------------------------------------------------

    (
        model_robot,
        model_payload,
        tool_frame_name
    ) = build_models(
        robot_description
    )

    print(
        f"\nPinocchio model:"
    )

    print(
        f"  nq = {model_robot.nq}"
    )

    print(
        f"  nv = {model_robot.nv}"
    )

    print(
        f"  joints = "
        f"{model_robot.njoints - 1}"
    )

    print(
        f"  tool frame = "
        f"{tool_frame_name}"
    )

    # --------------------------------------------------------
    # Gravity
    # --------------------------------------------------------

    print(
        "\nGravity vector:"
    )

    print(
        model_robot.gravity.linear
    )

    # --------------------------------------------------------
    # Mass verification
    # --------------------------------------------------------

    mass_robot = (
        total_model_mass(
            model_robot
        )
    )

    mass_with_payload = (
        total_model_mass(
            model_payload
        )
    )

    added_mass = (
        mass_with_payload
        -
        mass_robot
    )

    print(
        "\n----------------------------------------------"
    )

    print(
        "MODEL MASS CHECK"
    )

    print(
        "----------------------------------------------"
    )

    print(
        f"Robot model mass: "
        f"{mass_robot:.6f} kg"
    )

    print(
        f"Robot + payload mass: "
        f"{mass_with_payload:.6f} kg"
    )

    print(
        f"Added mass: "
        f"{added_mass:.6f} kg"
    )

    if abs(
        added_mass
        -
        PAYLOAD_MASS
    ) < 1e-6:

        print(
            "Payload mass insertion: PASS"
        )

    else:

        print(
            "Payload mass insertion: CHECK REQUIRED"
        )

    # --------------------------------------------------------
    # Torque limits from URDF
    # --------------------------------------------------------

    effort_limits = (
        extract_joint_values(
            model_robot,
            model_robot.effortLimit
        )
    )

    print(
        "\n----------------------------------------------"
    )

    print(
        "URDF JOINT EFFORT LIMITS"
    )

    print(
        "----------------------------------------------"
    )

    for i, name in enumerate(
        JOINT_NAMES
    ):

        print(
            f"{name:22s}: "
            f"{effort_limits[i]:.4f} Nm"
        )

    # --------------------------------------------------------
    # Create trajectory arrays
    # --------------------------------------------------------

    time = np.linspace(
        0.0,
        TRAJECTORY_DURATION,
        N_SAMPLES
    )

    q_array = np.zeros(
        (
            N_SAMPLES,
            6
        )
    )

    v_array = np.zeros_like(
        q_array
    )

    a_array = np.zeros_like(
        q_array
    )

    # Robot only
    tau_robot = np.zeros_like(
        q_array
    )

    gravity_robot = np.zeros_like(
        q_array
    )

    velocity_robot = np.zeros_like(
        q_array
    )

    inertia_robot = np.zeros_like(
        q_array
    )

    # Robot + payload
    tau_payload = np.zeros_like(
        q_array
    )

    gravity_payload = np.zeros_like(
        q_array
    )

    velocity_payload = np.zeros_like(
        q_array
    )

    inertia_payload = np.zeros_like(
        q_array
    )

    data_robot = (
        model_robot.createData()
    )

    data_payload = (
        model_payload.createData()
    )

    # --------------------------------------------------------
    # Inverse dynamics along complete trajectory
    # --------------------------------------------------------

    for k, t in enumerate(
        time
    ):

        (
            q,
            q_dot,
            q_ddot
        ) = quintic_trajectory(
            t,
            TRAJECTORY_DURATION
        )

        q_array[k] = q
        v_array[k] = q_dot
        a_array[k] = q_ddot

        (
            tau_robot[k],
            gravity_robot[k],
            velocity_robot[k],
            inertia_robot[k]
        ) = inverse_dynamics_components(
            model_robot,
            data_robot,
            q,
            q_dot,
            q_ddot
        )

        (
            tau_payload[k],
            gravity_payload[k],
            velocity_payload[k],
            inertia_payload[k]
        ) = inverse_dynamics_components(
            model_payload,
            data_payload,
            q,
            q_dot,
            q_ddot
        )

    # --------------------------------------------------------
    # Payload contribution
    # --------------------------------------------------------

    delta_tau = (
        tau_payload
        -
        tau_robot
    )

    # --------------------------------------------------------
    # Peak torques
    # --------------------------------------------------------

    peak_robot = np.max(
        np.abs(
            tau_robot
        ),
        axis=0
    )

    peak_payload = np.max(
        np.abs(
            tau_payload
        ),
        axis=0
    )

    peak_delta = np.max(
        np.abs(
            delta_tau
        ),
        axis=0
    )

    peak_gravity_payload = np.max(
        np.abs(
            gravity_payload
        ),
        axis=0
    )

    peak_velocity_payload = np.max(
        np.abs(
            velocity_payload
        ),
        axis=0
    )

    peak_inertia_payload = np.max(
        np.abs(
            inertia_payload
        ),
        axis=0
    )

    # Time where payload scenario reaches peak absolute torque
    peak_indices = np.argmax(
        np.abs(
            tau_payload
        ),
        axis=0
    )

    peak_times = (
        time[
            peak_indices
        ]
    )

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    output_dir = (
        Path.home()
        /
        "ur5e_ws/results/dynamics"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print(
        "\n=============================================="
    )

    print(
        " INVERSE DYNAMICS RESULTS"
    )

    print(
        "=============================================="
    )

    for i, name in enumerate(
        JOINT_NAMES
    ):

        limit = (
            effort_limits[i]
        )

        valid_limit = (
            np.isfinite(limit)
            and
            limit > 0
        )

        if valid_limit:

            utilization = (
                100.0
                *
                peak_payload[i]
                /
                limit
            )

            status = (
                "PASS"
                if peak_payload[i]
                <= limit
                else "FAIL"
            )

        else:

            utilization = (
                float("nan")
            )

            status = "N/A"

        print(
            f"\n{name}"
        )

        print(
            f"  Peak torque robot only : "
            f"{peak_robot[i]:.6f} Nm"
        )

        print(
            f"  Peak torque + 2 kg     : "
            f"{peak_payload[i]:.6f} Nm"
        )

        print(
            f"  Max payload increment  : "
            f"{peak_delta[i]:.6f} Nm"
        )

        print(
            f"  Peak gravity component : "
            f"{peak_gravity_payload[i]:.6f} Nm"
        )

        print(
            f"  Peak velocity component: "
            f"{peak_velocity_payload[i]:.6f} Nm"
        )

        print(
            f"  Peak inertia component : "
            f"{peak_inertia_payload[i]:.6f} Nm"
        )

        print(
            f"  Peak torque time       : "
            f"{peak_times[i]:.4f} s"
        )

        print(
            f"  Effort limit           : "
            f"{limit:.6f} Nm"
        )

        if valid_limit:

            print(
                f"  Limit utilization      : "
                f"{utilization:.2f} %"
            )

        print(
            f"  Result                 : "
            f"{status}"
        )

    # ========================================================
    # CSV
    # ========================================================

    csv_path = (
        output_dir
        /
        "inverse_dynamics_A_to_B.csv"
    )

    with open(
        csv_path,
        "w",
        newline=""
    ) as file:

        writer = csv.writer(
            file
        )

        header = [
            "time_s"
        ]

        for name in JOINT_NAMES:

            header.append(
                f"{name}_q_rad"
            )

        for name in JOINT_NAMES:

            header.append(
                f"{name}_velocity_rad_s"
            )

        for name in JOINT_NAMES:

            header.append(
                f"{name}_acceleration_rad_s2"
            )

        for name in JOINT_NAMES:

            header.append(
                f"{name}_torque_robot_Nm"
            )

        for name in JOINT_NAMES:

            header.append(
                f"{name}_torque_2kg_Nm"
            )

        for name in JOINT_NAMES:

            header.append(
                f"{name}_payload_increment_Nm"
            )

        for name in JOINT_NAMES:

            header.append(
                f"{name}_gravity_2kg_Nm"
            )

        for name in JOINT_NAMES:

            header.append(
                f"{name}_velocity_component_2kg_Nm"
            )

        for name in JOINT_NAMES:

            header.append(
                f"{name}_inertia_component_2kg_Nm"
            )

        writer.writerow(
            header
        )

        for k in range(
            N_SAMPLES
        ):

            writer.writerow(
                [time[k]]
                +
                q_array[k].tolist()
                +
                v_array[k].tolist()
                +
                a_array[k].tolist()
                +
                tau_robot[k].tolist()
                +
                tau_payload[k].tolist()
                +
                delta_tau[k].tolist()
                +
                gravity_payload[k].tolist()
                +
                velocity_payload[k].tolist()
                +
                inertia_payload[k].tolist()
            )

    # ========================================================
    # PLOT 1
    # ROBOT WITHOUT PAYLOAD
    # ========================================================

    plt.figure(
        figsize=(11, 7)
    )

    for i, name in enumerate(
        JOINT_NAMES
    ):

        plt.plot(
            time,
            tau_robot[:, i],
            label=name
        )

    plt.xlabel(
        "Time [s]"
    )

    plt.ylabel(
        "Joint torque [Nm]"
    )

    plt.title(
        "UR5e Inverse Dynamics - No Payload"
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    no_payload_plot = (
        output_dir
        /
        "torque_no_payload.png"
    )

    plt.savefig(
        no_payload_plot,
        dpi=300
    )

    plt.close()

    # ========================================================
    # PLOT 2
    # ROBOT + 2 KG
    # ========================================================

    plt.figure(
        figsize=(11, 7)
    )

    for i, name in enumerate(
        JOINT_NAMES
    ):

        plt.plot(
            time,
            tau_payload[:, i],
            label=name
        )

    plt.xlabel(
        "Time [s]"
    )

    plt.ylabel(
        "Joint torque [Nm]"
    )

    plt.title(
        "UR5e Inverse Dynamics - 2 kg Payload"
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    payload_plot = (
        output_dir
        /
        "torque_with_2kg_payload.png"
    )

    plt.savefig(
        payload_plot,
        dpi=300
    )

    plt.close()

    # ========================================================
    # PLOT 3
    # PAYLOAD EFFECT
    # ========================================================

    plt.figure(
        figsize=(11, 7)
    )

    for i, name in enumerate(
        JOINT_NAMES
    ):

        plt.plot(
            time,
            delta_tau[:, i],
            label=name
        )

    plt.xlabel(
        "Time [s]"
    )

    plt.ylabel(
        "Payload torque contribution [Nm]"
    )

    plt.title(
        "Effect of 2 kg Payload on Joint Torque"
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    delta_plot = (
        output_dir
        /
        "payload_torque_increment.png"
    )

    plt.savefig(
        delta_plot,
        dpi=300
    )

    plt.close()

    # ========================================================
    # PLOT 4
    # PEAK TORQUE VS LIMIT
    # ========================================================

    x = np.arange(
        len(
            JOINT_NAMES
        )
    )

    width = 0.25

    plt.figure(
        figsize=(11, 6)
    )

    plt.bar(
        x - width,
        peak_robot,
        width,
        label="Robot only"
    )

    plt.bar(
        x,
        peak_payload,
        width,
        label="Robot + 2 kg"
    )

    plt.bar(
        x + width,
        effort_limits,
        width,
        label="Effort limit"
    )

    plt.xticks(
        x,
        [
            "J1",
            "J2",
            "J3",
            "J4",
            "J5",
            "J6"
        ]
    )

    plt.ylabel(
        "Peak absolute torque [Nm]"
    )

    plt.title(
        "Peak Joint Torque vs URDF Effort Limits"
    )

    plt.grid(
        True,
        axis="y"
    )

    plt.legend()

    plt.tight_layout()

    limit_plot = (
        output_dir
        /
        "peak_torque_vs_limits.png"
    )

    plt.savefig(
        limit_plot,
        dpi=300
    )

    plt.close()

    # ========================================================
    # OUTPUT FILES
    # ========================================================

    print(
        "\n=============================================="
    )

    print(
        " SAVED FILES"
    )

    print(
        "=============================================="
    )

    print(
        csv_path
    )

    print(
        no_payload_plot
    )

    print(
        payload_plot
    )

    print(
        delta_plot
    )

    print(
        limit_plot
    )


if __name__ == "__main__":

    main()

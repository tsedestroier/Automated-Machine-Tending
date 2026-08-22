import sys
from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt
import pinocchio as pin


# ============================================================
# IMPORT PROJECT DYNAMICS FUNCTIONS
# ============================================================

sys.path.append(
    str(Path.home() / "ur5e_ws/scripts")
)

import inverse_dynamics_ur5e as dyn


# ============================================================
# CONFIGURATION
# ============================================================

PAYLOAD_MASS = 2.0

# Center of mass positions along tool0 Z
COM_OFFSETS = [
    0.00,
    0.05,
    0.10
]

# Original trajectory and shorter trajectory
DURATIONS = [
    1.60,
    1.50
]

N_SAMPLES = 1001

JOINT_NAMES = dyn.JOINT_NAMES

# Limits already used in the project
VELOCITY_LIMIT = np.pi
ACCELERATION_LIMIT = 5.0


# ============================================================
# BUILD ROBOT MODEL WITH PAYLOAD
# ============================================================

def build_payload_model(
    robot_description,
    offset_z
):

    model = pin.buildModelFromXML(
        robot_description
    )

    if not model.existFrame("tool0"):

        raise RuntimeError(
            "tool0 frame not found."
        )

    tool_frame_id = (
        model.getFrameId("tool0")
    )

    tool_frame = (
        model.frames[tool_frame_id]
    )

    parent_joint = (
        tool_frame.parentJoint
    )

    tool_placement = (
        tool_frame.placement
    )

    # 2 kg point mass
    # COM displaced along tool0 Z axis
    payload_inertia = pin.Inertia(
        PAYLOAD_MASS,
        np.array([
            0.0,
            0.0,
            offset_z
        ]),
        np.zeros((3, 3))
    )

    model.appendBodyToJoint(
        parent_joint,
        payload_inertia,
        tool_placement
    )

    return model


# ============================================================
# RUN ONE DYNAMIC CASE
# ============================================================

def run_case(
    robot_description,
    duration,
    offset
):

    model = build_payload_model(
        robot_description,
        offset
    )

    data = model.createData()

    time = np.linspace(
        0.0,
        duration,
        N_SAMPLES
    )

    tau = np.zeros(
        (
            N_SAMPLES,
            6
        )
    )

    q_dot_all = np.zeros(
        (
            N_SAMPLES,
            6
        )
    )

    q_ddot_all = np.zeros(
        (
            N_SAMPLES,
            6
        )
    )

    for k, t in enumerate(time):

        (
            q,
            q_dot,
            q_ddot
        ) = dyn.quintic_trajectory(
            t,
            duration
        )

        (
            tau_total,
            _,
            _,
            _
        ) = dyn.inverse_dynamics_components(
            model,
            data,
            q,
            q_dot,
            q_ddot
        )

        tau[k] = tau_total

        q_dot_all[k] = q_dot

        q_ddot_all[k] = q_ddot


    # Maximum absolute torque for every joint
    peak = np.max(
        np.abs(tau),
        axis=0
    )

    # Index where the peak occurs
    peak_index = np.argmax(
        np.abs(tau),
        axis=0
    )

    # Time when the peak occurs
    peak_time = time[
        peak_index
    ]

    max_velocity = np.max(
        np.abs(q_dot_all),
        axis=0
    )

    max_acceleration = np.max(
        np.abs(q_ddot_all),
        axis=0
    )


    return {
        "time": time,
        "tau": tau,
        "peak": peak,
        "peak_index": peak_index,
        "peak_time": peak_time,
        "max_velocity": max_velocity,
        "max_acceleration": max_acceleration
    }


# ============================================================
# FUNCTION TO SAVE TORQUE-vs-TIME COMPARISON
# ============================================================

def save_torque_vs_com_plot(
    results,
    duration,
    joint_idx,
    effort_limit,
    output_path,
    title
):

    plt.figure(
        figsize=(10, 6)
    )

    for offset in COM_OFFSETS:

        time = (
            results[duration][offset]["time"]
        )

        torque = (
            results[duration][offset]["tau"][
                :,
                joint_idx
            ]
        )

        plt.plot(
            time,
            torque,
            label=(
                f"COM = "
                f"{offset*1000:.0f} mm"
            )
        )


    # Positive effort limit
    plt.axhline(
        effort_limit,
        linestyle="--",
        label=(
            f"+ effort limit = "
            f"{effort_limit:.0f} Nm"
        )
    )

    # Negative effort limit
    plt.axhline(
        -effort_limit,
        linestyle="--",
        label=(
            f"- effort limit = "
            f"{-effort_limit:.0f} Nm"
        )
    )


    plt.xlabel(
        "Time [s]"
    )

    plt.ylabel(
        "Joint torque [Nm]"
    )

    plt.title(
        title
    )

    plt.grid(
        True
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300
    )

    plt.close()


# ============================================================
# HELPER FOR FILE NAMES
# ============================================================

def duration_label(T):

    return str(T).replace(
        ".",
        "p"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "===================================================="
    )

    print(
        " UR5e TORQUE vs TIME - COM AND DURATION ANALYSIS"
    )

    print(
        "===================================================="
    )

    print(
        f"\nPayload mass: "
        f"{PAYLOAD_MASS:.2f} kg"
    )

    print(
        "\nCOM offsets:"
    )

    for offset in COM_OFFSETS:

        print(
            f"  {offset*1000:.0f} mm"
        )


    print(
        "\nTrajectory durations:"
    )

    for duration in DURATIONS:

        print(
            f"  {duration:.2f} s"
        )


    # ========================================================
    # GET EXACT URDF RUNNING IN ROS
    # ========================================================

    print(
        "\nGetting robot description from ROS..."
    )

    robot_description = (
        dyn.get_robot_description()
    )

    print(
        "Robot description received."
    )


    # ========================================================
    # GET JOINT EFFORT LIMITS
    # ========================================================

    base_model = (
        pin.buildModelFromXML(
            robot_description
        )
    )

    effort_limits = (
        dyn.extract_joint_values(
            base_model,
            base_model.effortLimit
        )
    )


    # ========================================================
    # RUN ALL DYNAMIC CASES
    # ========================================================

    results = {}


    for duration in DURATIONS:

        results[duration] = {}

        print(
            "\n===================================================="
        )

        print(
            f"Calculating dynamics for "
            f"T = {duration:.2f} s"
        )

        print(
            "===================================================="
        )


        for offset in COM_OFFSETS:

            print(
                f"COM offset = "
                f"{offset*1000:.0f} mm"
            )

            results[duration][offset] = (
                run_case(
                    robot_description,
                    duration,
                    offset
                )
            )


    # ========================================================
    # CHECK VELOCITY AND ACCELERATION
    # ========================================================

    print(
        "\n===================================================="
    )

    print(
        " MOTION CONSTRAINT CHECK"
    )

    print(
        "===================================================="
    )


    for duration in DURATIONS:

        # Velocity and acceleration do not depend on COM,
        # therefore we use the 0 mm result.
        max_v_joint = (
            results[duration][0.00][
                "max_velocity"
            ]
        )

        max_a_joint = (
            results[duration][0.00][
                "max_acceleration"
            ]
        )

        max_v = np.max(
            max_v_joint
        )

        max_a = np.max(
            max_a_joint
        )


        vel_status = (
            "PASS"
            if max_v <= VELOCITY_LIMIT
            else "FAIL"
        )

        acc_status = (
            "PASS"
            if max_a <= ACCELERATION_LIMIT
            else "FAIL"
        )


        print(
            f"\nT = {duration:.2f} s"
        )

        print(
            f"Maximum velocity: "
            f"{max_v:.6f} rad/s"
        )

        print(
            f"Velocity limit: "
            f"{VELOCITY_LIMIT:.6f} rad/s"
        )

        print(
            f"Velocity result: "
            f"{vel_status}"
        )

        print(
            f"Maximum acceleration: "
            f"{max_a:.6f} rad/s^2"
        )

        print(
            f"Acceleration limit: "
            f"{ACCELERATION_LIMIT:.2f} rad/s^2"
        )

        print(
            f"Acceleration result: "
            f"{acc_status}"
        )


    # ========================================================
    # IDENTIFY MOST IMPORTANT JOINTS
    # ========================================================

    nominal_T = 1.60

    short_T = 1.50


    peak_0 = (
        results[nominal_T][0.00][
            "peak"
        ]
    )

    peak_100 = (
        results[nominal_T][0.10][
            "peak"
        ]
    )


    # --------------------------------------------------------
    # Joint most affected by moving COM from 0 to 100 mm
    # --------------------------------------------------------

    com_change = np.abs(
        peak_100
        -
        peak_0
    )

    sensitive_idx = int(
        np.argmax(
            com_change
        )
    )


    # --------------------------------------------------------
    # Joint with greatest effort-limit utilization
    # --------------------------------------------------------

    utilization_100 = (
        100.0
        *
        peak_100
        /
        effort_limits
    )

    critical_idx = int(
        np.argmax(
            utilization_100
        )
    )


    print(
        "\n===================================================="
    )

    print(
        " MOST COM-SENSITIVE JOINT"
    )

    print(
        "===================================================="
    )

    print(
        f"Joint: "
        f"{JOINT_NAMES[sensitive_idx]}"
    )

    print(
        f"Peak torque at COM 0 mm: "
        f"{peak_0[sensitive_idx]:.6f} Nm"
    )

    print(
        f"Peak torque at COM 100 mm: "
        f"{peak_100[sensitive_idx]:.6f} Nm"
    )

    print(
        f"Absolute increase: "
        f"{com_change[sensitive_idx]:.6f} Nm"
    )


    print(
        "\n===================================================="
    )

    print(
        " MOST HIGHLY LOADED JOINT"
    )

    print(
        "===================================================="
    )

    print(
        f"Joint: "
        f"{JOINT_NAMES[critical_idx]}"
    )

    print(
        f"Peak torque: "
        f"{peak_100[critical_idx]:.6f} Nm"
    )

    print(
        f"Effort limit: "
        f"{effort_limits[critical_idx]:.2f} Nm"
    )

    print(
        f"Utilization: "
        f"{utilization_100[critical_idx]:.2f} %"
    )


    # ========================================================
    # PRINT ALL PEAK TORQUES AND TIMES
    # ========================================================

    print(
        "\n===================================================="
    )

    print(
        " PEAK TORQUES AND PEAK TIMES"
    )

    print(
        "===================================================="
    )


    for duration in DURATIONS:

        print(
            f"\nT = {duration:.2f} s"
        )

        for offset in COM_OFFSETS:

            print(
                f"\nCOM = "
                f"{offset*1000:.0f} mm"
            )

            for i, name in enumerate(
                JOINT_NAMES
            ):

                peak = (
                    results[duration][offset][
                        "peak"
                    ][i]
                )

                peak_time = (
                    results[duration][offset][
                        "peak_time"
                    ][i]
                )

                utilization = (
                    100.0
                    *
                    peak
                    /
                    effort_limits[i]
                )

                print(
                    f"{name}: "
                    f"{peak:.5f} Nm "
                    f"at t = "
                    f"{peak_time:.4f} s "
                    f"({utilization:.2f} %)"
                )


    # ========================================================
    # CREATE OUTPUT DIRECTORY
    # ========================================================

    output_dir = (
        Path.home()
        /
        "ur5e_ws/results/dynamics/torque_time"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # ========================================================
    # SAVE SUMMARY CSV
    # ========================================================

    summary_csv = (
        output_dir
        /
        "torque_time_summary.csv"
    )


    with open(
        summary_csv,
        "w",
        newline=""
    ) as f:

        writer = csv.writer(
            f
        )

        writer.writerow([
            "duration_s",
            "com_offset_mm",
            "joint",
            "peak_abs_torque_Nm",
            "peak_time_s",
            "effort_limit_Nm",
            "utilization_percent"
        ])


        for duration in DURATIONS:

            for offset in COM_OFFSETS:

                for i, name in enumerate(
                    JOINT_NAMES
                ):

                    peak = (
                        results[duration][offset][
                            "peak"
                        ][i]
                    )

                    peak_time = (
                        results[duration][offset][
                            "peak_time"
                        ][i]
                    )

                    utilization = (
                        100.0
                        *
                        peak
                        /
                        effort_limits[i]
                    )


                    writer.writerow([
                        duration,
                        offset * 1000.0,
                        name,
                        peak,
                        peak_time,
                        effort_limits[i],
                        utilization
                    ])


    # ========================================================
    # SAVE FULL TORQUE HISTORY CSV FILES
    # ========================================================

    for duration in DURATIONS:

        for offset in COM_OFFSETS:

            csv_path = (
                output_dir
                /
                (
                    f"torque_history_"
                    f"T{duration_label(duration)}_"
                    f"COM{offset*1000:.0f}mm.csv"
                )
            )


            time = (
                results[duration][offset][
                    "time"
                ]
            )

            tau = (
                results[duration][offset][
                    "tau"
                ]
            )


            with open(
                csv_path,
                "w",
                newline=""
            ) as f:

                writer = csv.writer(
                    f
                )

                writer.writerow(
                    [
                        "time_s"
                    ]
                    +
                    JOINT_NAMES
                )


                for k in range(
                    N_SAMPLES
                ):

                    writer.writerow(
                        [
                            time[k]
                        ]
                        +
                        list(
                            tau[k]
                        )
                    )


    # ========================================================
    # GRAPH 1
    # Most highly loaded joint
    # COM comparison at T = 1.6 s
    # ========================================================

    graph_1 = (
        output_dir
        /
        "01_critical_joint_COM_T1p60.png"
    )


    save_torque_vs_com_plot(
        results,
        nominal_T,
        critical_idx,
        effort_limits[critical_idx],
        graph_1,
        (
            f"{JOINT_NAMES[critical_idx]} "
            f"Torque vs Time - "
            f"COM Sensitivity "
            f"(T = {nominal_T:.2f} s)"
        )
    )


    # ========================================================
    # GRAPH 2
    # Joint whose torque changes most with COM
    # ========================================================

    graph_2 = (
        output_dir
        /
        "02_most_COM_sensitive_joint_T1p60.png"
    )


    save_torque_vs_com_plot(
        results,
        nominal_T,
        sensitive_idx,
        effort_limits[sensitive_idx],
        graph_2,
        (
            f"{JOINT_NAMES[sensitive_idx]} "
            f"Torque vs Time - "
            f"Payload COM Sensitivity "
            f"(T = {nominal_T:.2f} s)"
        )
    )


    # ========================================================
    # GRAPH 3
    # Critical joint at shorter trajectory T = 1.5 s
    # ========================================================

    graph_3 = (
        output_dir
        /
        "03_critical_joint_COM_T1p50.png"
    )


    save_torque_vs_com_plot(
        results,
        short_T,
        critical_idx,
        effort_limits[critical_idx],
        graph_3,
        (
            f"{JOINT_NAMES[critical_idx]} "
            f"Torque vs Time - "
            f"COM Sensitivity "
            f"(T = {short_T:.2f} s)"
        )
    )


    # ========================================================
    # GRAPH 4
    # Compare T = 1.6 vs T = 1.5
    # Worst COM = 100 mm
    # ========================================================

    graph_4 = (
        output_dir
        /
        "04_critical_joint_duration_COM100.png"
    )


    plt.figure(
        figsize=(10, 6)
    )


    for duration in DURATIONS:

        time = (
            results[duration][0.10][
                "time"
            ]
        )

        torque = (
            results[duration][0.10][
                "tau"
            ][
                :,
                critical_idx
            ]
        )


        plt.plot(
            time,
            torque,
            label=(
                f"T = "
                f"{duration:.2f} s"
            )
        )


    plt.axhline(
        effort_limits[critical_idx],
        linestyle="--",
        label=(
            f"+ effort limit = "
            f"{effort_limits[critical_idx]:.0f} Nm"
        )
    )

    plt.axhline(
        -effort_limits[critical_idx],
        linestyle="--",
        label=(
            f"- effort limit = "
            f"{-effort_limits[critical_idx]:.0f} Nm"
        )
    )


    plt.xlabel(
        "Time [s]"
    )

    plt.ylabel(
        "Joint torque [Nm]"
    )

    plt.title(
        (
            f"{JOINT_NAMES[critical_idx]} "
            f"Torque vs Time - "
            f"Effect of Shorter Motion "
            f"(COM = 100 mm)"
        )
    )

    plt.grid(
        True
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        graph_4,
        dpi=300
    )

    plt.close()


    # ========================================================
    # GRAPH 5
    # Peak torque vs COM
    # T = 1.6 vs T = 1.5
    # ========================================================

    graph_5 = (
        output_dir
        /
        "05_peak_torque_vs_COM_critical_joint.png"
    )


    x_mm = (
        np.array(
            COM_OFFSETS
        )
        *
        1000.0
    )


    plt.figure(
        figsize=(9, 6)
    )


    for duration in DURATIONS:

        y = np.array([
            results[duration][offset][
                "peak"
            ][critical_idx]
            for offset in COM_OFFSETS
        ])


        plt.plot(
            x_mm,
            y,
            marker="o",
            label=(
                f"T = "
                f"{duration:.2f} s"
            )
        )


    plt.axhline(
        effort_limits[critical_idx],
        linestyle="--",
        label=(
            f"Effort limit = "
            f"{effort_limits[critical_idx]:.0f} Nm"
        )
    )


    plt.xlabel(
        "Payload COM offset along tool0 z [mm]"
    )

    plt.ylabel(
        "Peak absolute joint torque [Nm]"
    )

    plt.title(
        (
            f"Peak Torque vs Payload COM Offset - "
            f"{JOINT_NAMES[critical_idx]}"
        )
    )

    plt.grid(
        True
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        graph_5,
        dpi=300
    )

    plt.close()


    # ========================================================
    # GRAPH 6
    # Compare COM sensitivity for all joints
    # ========================================================

    graph_6 = (
        output_dir
        /
        "06_all_joints_peak_vs_COM_T1p60.png"
    )


    plt.figure(
        figsize=(10, 6)
    )


    for i, name in enumerate(
        JOINT_NAMES
    ):

        y = np.array([
            results[nominal_T][offset][
                "peak"
            ][i]
            for offset in COM_OFFSETS
        ])


        plt.plot(
            x_mm,
            y,
            marker="o",
            label=name
        )


    plt.xlabel(
        "Payload COM offset along tool0 z [mm]"
    )

    plt.ylabel(
        "Peak absolute torque [Nm]"
    )

    plt.title(
        (
            "Peak Joint Torque vs Payload COM Offset "
            f"(T = {nominal_T:.2f} s)"
        )
    )

    plt.grid(
        True
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        graph_6,
        dpi=300
    )

    plt.close()


    # ========================================================
    # FINAL OUTPUT
    # ========================================================

    print(
        "\n===================================================="
    )

    print(
        " FILES SAVED"
    )

    print(
        "===================================================="
    )

    print(
        summary_csv
    )

    print(
        graph_1
    )

    print(
        graph_2
    )

    print(
        graph_3
    )

    print(
        graph_4
    )

    print(
        graph_5
    )

    print(
        graph_6
    )

    print(
        "\nFull torque history CSV files saved in:"
    )

    print(
        output_dir
    )


if __name__ == "__main__":

    main()


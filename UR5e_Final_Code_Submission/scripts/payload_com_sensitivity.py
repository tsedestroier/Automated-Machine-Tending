import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pinocchio as pin

# Reuse the functions already validated
sys.path.append(
    str(Path.home() / "ur5e_ws/scripts")
)

import inverse_dynamics_ur5e as dyn


# ============================================================
# CONFIGURATION
# ============================================================

PAYLOAD_MASS = 2.0

COM_OFFSETS = [
    0.00,
    0.05,
    0.10
]

N_SAMPLES = 1001

T = dyn.TRAJECTORY_DURATION

JOINT_NAMES = dyn.JOINT_NAMES


# ============================================================
# BUILD MODEL WITH PAYLOAD COM OFFSET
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

    # Point mass whose COM is displaced along tool0 z-axis.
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
# MAIN
# ============================================================

def main():

    print(
        "=============================================="
    )
    print(
        " UR5e PAYLOAD COM SENSITIVITY ANALYSIS"
    )
    print(
        "=============================================="
    )

    print(
        f"\nPayload mass: {PAYLOAD_MASS:.2f} kg"
    )

    print(
        "COM offsets along tool0 z-axis:"
    )

    for d in COM_OFFSETS:
        print(
            f"  {d*1000:.0f} mm"
        )

    # --------------------------------------------------------
    # Exact URDF currently running in ROS
    # --------------------------------------------------------

    robot_description = (
        dyn.get_robot_description()
    )

    print(
        "\nRobot description received."
    )

    time = np.linspace(
        0.0,
        T,
        N_SAMPLES
    )

    results = {}

    # --------------------------------------------------------
    # Analyze every COM offset
    # --------------------------------------------------------

    for offset in COM_OFFSETS:

        model = build_payload_model(
            robot_description,
            offset
        )

        data = model.createData()

        tau = np.zeros(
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
                T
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

        peak = np.max(
            np.abs(tau),
            axis=0
        )

        peak_index = np.argmax(
            np.abs(tau),
            axis=0
        )

        peak_time = time[
            peak_index
        ]

        results[offset] = {
            "tau": tau,
            "peak": peak,
            "peak_time": peak_time
        }


    # --------------------------------------------------------
    # Effort limits from URDF
    # --------------------------------------------------------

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
    # PRINT RESULTS
    # ========================================================

    print(
        "\n=============================================="
    )
    print(
        " PEAK TORQUE VS PAYLOAD COM OFFSET"
    )
    print(
        "=============================================="
    )

    for i, name in enumerate(
        JOINT_NAMES
    ):

        print(
            f"\n{name}"
        )

        for offset in COM_OFFSETS:

            peak = (
                results[offset]["peak"][i]
            )

            utilization = (
                100.0
                * peak
                / effort_limits[i]
            )

            print(
                f"  COM {offset*1000:3.0f} mm:"
                f" {peak:9.5f} Nm"
                f"   ({utilization:6.2f} %)"
            )

        worst_peak = max(
            results[offset]["peak"][i]
            for offset in COM_OFFSETS
        )

        status = (
            "PASS"
            if worst_peak
            <= effort_limits[i]
            else "FAIL"
        )

        print(
            f"  Limit: {effort_limits[i]:.2f} Nm"
        )

        print(
            f"  Worst-case result: {status}"
        )


    # ========================================================
    # GLOBAL WORST CASE
    # ========================================================

    print(
        "\n----------------------------------------------"
    )
    print(
        "GLOBAL WORST-CASE UTILIZATION"
    )
    print(
        "----------------------------------------------"
    )

    max_utilization = 0.0

    max_joint = None
    max_offset = None
    max_torque = None

    for offset in COM_OFFSETS:

        peak = results[offset]["peak"]

        utilization = (
            100.0
            * peak
            / effort_limits
        )

        idx = np.argmax(
            utilization
        )

        if (
            utilization[idx]
            > max_utilization
        ):

            max_utilization = (
                utilization[idx]
            )

            max_joint = (
                JOINT_NAMES[idx]
            )

            max_offset = offset

            max_torque = peak[idx]

    print(
        f"Joint: {max_joint}"
    )

    print(
        f"COM offset: "
        f"{max_offset*1000:.0f} mm"
    )

    print(
        f"Peak torque: "
        f"{max_torque:.6f} Nm"
    )

    print(
        f"Limit utilization: "
        f"{max_utilization:.2f} %"
    )


    # ========================================================
    # SAVE RESULTS
    # ========================================================

    output_dir = (
        Path.home()
        / "ur5e_ws/results/dynamics"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # --------------------------------------------------------
    # CSV summary
    # --------------------------------------------------------

    csv_path = (
        output_dir
        / "payload_com_sensitivity.csv"
    )

    with open(
        csv_path,
        "w"
    ) as f:

        f.write(
            "joint,"
            "limit_Nm,"
            "peak_0mm_Nm,"
            "peak_50mm_Nm,"
            "peak_100mm_Nm\n"
        )

        for i, name in enumerate(
            JOINT_NAMES
        ):

            f.write(
                f"{name},"
                f"{effort_limits[i]},"
                f"{results[0.00]['peak'][i]},"
                f"{results[0.05]['peak'][i]},"
                f"{results[0.10]['peak'][i]}\n"
            )


    # --------------------------------------------------------
    # Bar plot
    # --------------------------------------------------------

    x = np.arange(6)

    width = 0.22

    plt.figure(
        figsize=(11, 6)
    )

    for j, offset in enumerate(
        COM_OFFSETS
    ):

        plt.bar(
            x
            + (j - 1) * width,
            results[offset]["peak"],
            width,
            label=(
                f"COM offset "
                f"{offset*1000:.0f} mm"
            )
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

    plt.xlabel(
        "Joint"
    )

    plt.ylabel(
        "Peak absolute torque [Nm]"
    )

    plt.title(
        "Effect of Payload COM Offset "
        "on UR5e Peak Joint Torque"
    )

    plt.grid(
        True,
        axis="y"
    )

    plt.legend()

    plt.tight_layout()

    plot_path = (
        output_dir
        / "payload_com_sensitivity.png"
    )

    plt.savefig(
        plot_path,
        dpi=300
    )

    plt.close()


    print(
        "\nSaved:"
    )

    print(
        csv_path
    )

    print(
        plot_path
    )


if __name__ == "__main__":
    main()

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient

import numpy as np
import csv
from pathlib import Path

import matplotlib.pyplot as plt

from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTrajectoryControllerState
from trajectory_msgs.msg import JointTrajectoryPoint
from sensor_msgs.msg import JointState


# ============================================================
# CONFIGURATION
# ============================================================

ACTION_NAME = (
    "/scaled_joint_trajectory_controller/"
    "follow_joint_trajectory"
)

CONTROLLER_STATE_TOPIC = (
    "/scaled_joint_trajectory_controller/"
    "controller_state"
)

JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint"
]


# ============================================================
# POINT A - SUPPLY / PICK-UP
# ============================================================

q_A = np.array([
    1.4028385405757973,
    -0.08432502433033358,
    -0.7500095038919511,
    -0.7643817298022922,
    -1.5657818921777924,
    -0.16770761903766324
])


# ============================================================
# POINT B - REVISED IK BRANCH
# Avoids elbow singularity
# ============================================================

q_B = np.array([
    0.2635602515643113,
    -0.7849413815595495,
    -0.1680459044576313,
    -2.143166933069318,
    -1.9588325266404143,
    1.6434778204107083
])


TRAJECTORY_DURATION = 1.6

# 50 Hz trajectory waypoints
DT = 0.02

# Initial position tolerance
START_TOLERANCE = 0.05


# ============================================================
# QUINTIC FUNCTIONS
# ============================================================

def quintic_position(t, T):

    s = t / T

    h = (
        10.0 * s**3
        - 15.0 * s**4
        + 6.0 * s**5
    )

    return q_A + (q_B - q_A) * h


def quintic_velocity(t, T):

    s = t / T

    h_dot = (
        30.0 * s**2
        - 60.0 * s**3
        + 30.0 * s**4
    ) / T

    return (q_B - q_A) * h_dot


def quintic_acceleration(t, T):

    s = t / T

    h_ddot = (
        60.0 * s
        - 180.0 * s**2
        + 120.0 * s**3
    ) / (T**2)

    return (q_B - q_A) * h_ddot


# ============================================================
# NODE
# ============================================================

class QuinticControllerStateExecutor(Node):

    def __init__(self):

        super().__init__(
            "ur5e_quintic_controller_state_executor"
        )

        # ----------------------------------------------------
        # FollowJointTrajectory action
        # ----------------------------------------------------

        self.action_client = ActionClient(
            self,
            FollowJointTrajectory,
            ACTION_NAME
        )

        # ----------------------------------------------------
        # Current joint state - used only to verify Point A
        # ----------------------------------------------------

        self.joint_state_sub = (
            self.create_subscription(
                JointState,
                "/joint_states",
                self.joint_state_callback,
                50
            )
        )

        # ----------------------------------------------------
        # Controller internal state
        # ----------------------------------------------------

        self.controller_state_sub = (
            self.create_subscription(
                JointTrajectoryControllerState,
                CONTROLLER_STATE_TOPIC,
                self.controller_state_callback,
                100
            )
        )

        self.latest_q = None

        self.recording = False

        self.controller_samples = []


    # ========================================================
    # JOINT STATE
    # ========================================================

    def joint_state_callback(self, msg):

        index_map = {
            name: i
            for i, name in enumerate(msg.name)
        }

        if not all(
            name in index_map
            for name in JOINT_NAMES
        ):
            return

        self.latest_q = np.array([
            msg.position[index_map[name]]
            for name in JOINT_NAMES
        ])


    # ========================================================
    # CONTROLLER STATE
    # ========================================================

    def controller_state_callback(self, msg):

        if not self.recording:
            return

        if len(msg.reference.positions) != 6:
            return

        if len(msg.feedback.positions) != 6:
            return

        if len(msg.error.positions) != 6:
            return

        # ----------------------------------------------------
        # Use the controller timestamp
        # ----------------------------------------------------

        timestamp = (
            msg.header.stamp.sec
            +
            msg.header.stamp.nanosec * 1e-9
        )

        reference = np.array(
            msg.reference.positions,
            dtype=float
        )

        feedback = np.array(
            msg.feedback.positions,
            dtype=float
        )

        error = np.array(
            msg.error.positions,
            dtype=float
        )

        speed_scaling = float(
            msg.speed_scaling_factor
        )

        self.controller_samples.append({
            "timestamp": timestamp,
            "reference": reference,
            "feedback": feedback,
            "error": error,
            "speed_scaling": speed_scaling
        })


    # ========================================================
    # WAIT FOR JOINT STATE
    # ========================================================

    def wait_for_joint_state(self):

        self.get_logger().info(
            "Waiting for /joint_states..."
        )

        while (
            rclpy.ok()
            and self.latest_q is None
        ):

            rclpy.spin_once(
                self,
                timeout_sec=0.1
            )


    # ========================================================
    # CHECK START POSITION
    # ========================================================

    def check_start_position(self):

        error = (
            self.latest_q
            -
            q_A
        )

        max_error = np.max(
            np.abs(error)
        )

        print(
            "\n=============================================="
        )

        print(
            " START POSITION CHECK"
        )

        print(
            "=============================================="
        )

        print(
            "\nCurrent configuration:"
        )

        print(
            self.latest_q
        )

        print(
            "\nExpected Point A:"
        )

        print(
            q_A
        )

        print(
            f"\nMaximum initial error: "
            f"{max_error:.6f} rad"
        )

        print(
            f"Maximum initial error: "
            f"{np.degrees(max_error):.4f} deg"
        )

        if max_error > START_TOLERANCE:

            print(
                "\nSTART POSITION: FAIL"
            )

            print(
                "Move the robot closer to Point A."
            )

            return False

        print(
            "\nSTART POSITION: PASS"
        )

        return True


    # ========================================================
    # BUILD TRAJECTORY
    # ========================================================

    def build_goal(self):

        goal = (
            FollowJointTrajectory.Goal()
        )

        goal.trajectory.joint_names = (
            JOINT_NAMES
        )

        times = np.arange(
            DT,
            TRAJECTORY_DURATION
            + 0.5 * DT,
            DT
        )

        for t in times:

            point = JointTrajectoryPoint()

            q = quintic_position(
                t,
                TRAJECTORY_DURATION
            )

            q_dot = quintic_velocity(
                t,
                TRAJECTORY_DURATION
            )

            q_ddot = quintic_acceleration(
                t,
                TRAJECTORY_DURATION
            )

            point.positions = (
                q.tolist()
            )

            point.velocities = (
                q_dot.tolist()
            )

            point.accelerations = (
                q_ddot.tolist()
            )

            sec = int(t)

            nanosec = int(
                round(
                    (t - sec)
                    * 1e9
                )
            )

            if nanosec >= 1_000_000_000:

                sec += 1
                nanosec -= 1_000_000_000

            point.time_from_start.sec = sec
            point.time_from_start.nanosec = nanosec

            goal.trajectory.points.append(
                point
            )

        return goal


    # ========================================================
    # EXECUTE
    # ========================================================

    def execute(self):

        print(
            "\nWaiting for trajectory action server..."
        )

        self.action_client.wait_for_server()

        print(
            "Action server available."
        )

        goal = self.build_goal()

        print(
            f"\nTrajectory points: "
            f"{len(goal.trajectory.points)}"
        )

        print(
            f"Requested duration: "
            f"{TRAJECTORY_DURATION:.4f} s"
        )

        send_future = (
            self.action_client
            .send_goal_async(goal)
        )

        rclpy.spin_until_future_complete(
            self,
            send_future
        )

        goal_handle = (
            send_future.result()
        )

        if (
            goal_handle is None
            or not goal_handle.accepted
        ):

            print(
                "\nGOAL REJECTED"
            )

            return False

        print(
            "\nGOAL ACCEPTED"
        )

        # Clear old measurements
        self.controller_samples = []

        # Start recording controller reference/feedback/error
        self.recording = True

        result_future = (
            goal_handle
            .get_result_async()
        )

        rclpy.spin_until_future_complete(
            self,
            result_future
        )

        self.recording = False

        result = result_future.result()

        if result is None:

            print(
                "\nNo action result received."
            )

            return False

        print(
            "\nTrajectory action finished."
        )

        print(
            "Action result code:",
            result.result.error_code
        )

        print(
            "Action error string:",
            result.result.error_string
        )

        return True


    # ========================================================
    # ANALYSIS
    # ========================================================

    def analyze(self):

        if len(self.controller_samples) < 2:

            print(
                "\nInsufficient controller state samples."
            )

            return

        # ----------------------------------------------------
        # Convert recorded data
        # ----------------------------------------------------

        timestamps = np.array([
            sample["timestamp"]
            for sample in self.controller_samples
        ])

        time = (
            timestamps
            -
            timestamps[0]
        )

        reference = np.array([
            sample["reference"]
            for sample in self.controller_samples
        ])

        feedback = np.array([
            sample["feedback"]
            for sample in self.controller_samples
        ])

        controller_error = np.array([
            sample["error"]
            for sample in self.controller_samples
        ])

        speed_scaling = np.array([
            sample["speed_scaling"]
            for sample in self.controller_samples
        ])

        # ----------------------------------------------------
        # Independent check
        #
        # Depending on sign convention of controller error,
        # magnitude is what matters for RMSE and max error.
        # ----------------------------------------------------

        calculated_error = (
            reference
            -
            feedback
        )

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        rmse = np.sqrt(
            np.mean(
                controller_error**2,
                axis=0
            )
        )

        max_abs_error = np.max(
            np.abs(controller_error),
            axis=0
        )

        mean_abs_error = np.mean(
            np.abs(controller_error),
            axis=0
        )

        final_error = (
            feedback[-1]
            -
            q_B
        )

        overall_rmse = np.sqrt(
            np.mean(
                controller_error**2
            )
        )

        max_global_error = np.max(
            np.abs(controller_error)
        )

        # ----------------------------------------------------
        # Output folder
        # ----------------------------------------------------

        output_dir = (
            Path.home()
            /
            "ur5e_ws/results/controller_tracking"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # ====================================================
        # CSV
        # ====================================================

        csv_path = (
            output_dir
            /
            "controller_tracking_A_to_B.csv"
        )

        with open(
            csv_path,
            "w",
            newline=""
        ) as file:

            writer = csv.writer(file)

            header = [
                "time_s",
                "speed_scaling_factor"
            ]

            for name in JOINT_NAMES:

                header.append(
                    f"{name}_reference_rad"
                )

            for name in JOINT_NAMES:

                header.append(
                    f"{name}_feedback_rad"
                )

            for name in JOINT_NAMES:

                header.append(
                    f"{name}_controller_error_rad"
                )

            writer.writerow(
                header
            )

            for k in range(
                len(time)
            ):

                writer.writerow(
                    [
                        time[k],
                        speed_scaling[k]
                    ]
                    +
                    reference[k].tolist()
                    +
                    feedback[k].tolist()
                    +
                    controller_error[k].tolist()
                )

        # ====================================================
        # PRINT RESULTS
        # ====================================================

        print(
            "\n=============================================="
        )

        print(
            " CONTROLLER-STATE TRACKING RESULTS"
        )

        print(
            "=============================================="
        )

        print(
            f"\nSamples recorded: "
            f"{len(time)}"
        )

        print(
            f"Recorded controller-state duration: "
            f"{time[-1]:.6f} s"
        )

        print(
            f"\nMean speed scaling factor: "
            f"{np.mean(speed_scaling):.6f}"
        )

        print(
            f"Minimum speed scaling factor: "
            f"{np.min(speed_scaling):.6f}"
        )

        print(
            f"Maximum speed scaling factor: "
            f"{np.max(speed_scaling):.6f}"
        )

        print(
            f"\nOverall joint RMSE: "
            f"{overall_rmse:.8f} rad"
        )

        print(
            f"Overall joint RMSE: "
            f"{np.degrees(overall_rmse):.6f} deg"
        )

        print(
            f"\nMaximum global tracking error: "
            f"{max_global_error:.8f} rad"
        )

        print(
            f"Maximum global tracking error: "
            f"{np.degrees(max_global_error):.6f} deg"
        )

        print(
            "\n----------------------------------------------"
        )

        print(
            "JOINT-BY-JOINT RESULTS"
        )

        print(
            "----------------------------------------------"
        )

        for i, name in enumerate(
            JOINT_NAMES
        ):

            print(
                f"\n{name}"
            )

            print(
                f"  RMSE: "
                f"{rmse[i]:.8f} rad "
                f"({np.degrees(rmse[i]):.6f} deg)"
            )

            print(
                f"  Mean abs error: "
                f"{mean_abs_error[i]:.8f} rad "
                f"({np.degrees(mean_abs_error[i]):.6f} deg)"
            )

            print(
                f"  Max abs error: "
                f"{max_abs_error[i]:.8f} rad "
                f"({np.degrees(max_abs_error[i]):.6f} deg)"
            )

            print(
                f"  Final error: "
                f"{final_error[i]:.8f} rad "
                f"({np.degrees(final_error[i]):.6f} deg)"
            )

        # ====================================================
        # PLOT 1 - REFERENCE VS FEEDBACK
        # ====================================================

        plt.figure(
            figsize=(11, 7)
        )

        for i, name in enumerate(
            JOINT_NAMES
        ):

            plt.plot(
                time,
                reference[:, i],
                label=f"{name} reference"
            )

            plt.plot(
                time,
                feedback[:, i],
                "--",
                label=f"{name} feedback"
            )

        plt.xlabel(
            "Time [s]"
        )

        plt.ylabel(
            "Joint position [rad]"
        )

        plt.title(
            "UR5e Controller Reference vs Feedback"
        )

        plt.grid(True)

        plt.legend(
            fontsize=7,
            ncol=2
        )

        plt.tight_layout()

        tracking_plot = (
            output_dir
            /
            "reference_vs_feedback.png"
        )

        plt.savefig(
            tracking_plot,
            dpi=300
        )

        plt.close()

        # ====================================================
        # PLOT 2 - TRACKING ERROR
        # ====================================================

        plt.figure(
            figsize=(11, 7)
        )

        for i, name in enumerate(
            JOINT_NAMES
        ):

            plt.plot(
                time,
                controller_error[:, i],
                label=name
            )

        plt.axhline(
            0.0,
            linestyle="--"
        )

        plt.xlabel(
            "Time [s]"
        )

        plt.ylabel(
            "Controller tracking error [rad]"
        )

        plt.title(
            "UR5e Joint Tracking Error"
        )

        plt.grid(True)

        plt.legend()

        plt.tight_layout()

        error_plot = (
            output_dir
            /
            "joint_tracking_error.png"
        )

        plt.savefig(
            error_plot,
            dpi=300
        )

        plt.close()

        # ====================================================
        # PLOT 3 - SPEED SCALING
        # ====================================================

        plt.figure(
            figsize=(10, 5)
        )

        plt.plot(
            time,
            speed_scaling
        )

        plt.xlabel(
            "Time [s]"
        )

        plt.ylabel(
            "Speed scaling factor"
        )

        plt.title(
            "UR5e Speed Scaling During Trajectory"
        )

        plt.grid(True)

        plt.tight_layout()

        scaling_plot = (
            output_dir
            /
            "speed_scaling.png"
        )

        plt.savefig(
            scaling_plot,
            dpi=300
        )

        plt.close()

        # ====================================================
        # OUTPUT
        # ====================================================

        print(
            "\nSaved:"
        )

        print(
            csv_path
        )

        print(
            tracking_plot
        )

        print(
            error_plot
        )

        print(
            scaling_plot
        )

        print(
            "\n=============================================="
        )


# ============================================================
# MAIN
# ============================================================

def main():

    rclpy.init()

    node = (
        QuinticControllerStateExecutor()
    )

    node.wait_for_joint_state()

    if not node.check_start_position():

        node.destroy_node()
        rclpy.shutdown()

        return

    success = node.execute()

    if success:

        node.analyze()

    node.destroy_node()

    rclpy.shutdown()


if __name__ == "__main__":

    main()

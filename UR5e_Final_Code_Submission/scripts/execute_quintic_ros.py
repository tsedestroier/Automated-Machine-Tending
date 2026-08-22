import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient

import numpy as np
import csv
from pathlib import Path

from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from sensor_msgs.msg import JointState


# ============================================================
# CONFIGURATION
# ============================================================

ACTION_NAME = (
    "/scaled_joint_trajectory_controller/"
    "follow_joint_trajectory"
)

JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint"
]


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


TRAJECTORY_DURATION = 1.6

# 50 Hz waypoint generation
DT = 0.02

# Maximum allowed difference from Point A before execution
START_TOLERANCE = 0.05  # rad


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
# ROS NODE
# ============================================================

class QuinticExecutor(Node):

    def __init__(self):

        super().__init__(
            "ur5e_quintic_executor"
        )

        self.action_client = ActionClient(
            self,
            FollowJointTrajectory,
            ACTION_NAME
        )

        self.joint_subscription = (
            self.create_subscription(
                JointState,
                "/joint_states",
                self.joint_state_callback,
                50
            )
        )

        self.latest_q = None

        self.execution_started = False

        self.start_time_ns = None

        self.actual_samples = []

        self.joint_name_map = None


    # --------------------------------------------------------
    # Joint state callback
    # --------------------------------------------------------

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

        q = np.array([
            msg.position[
                index_map[name]
            ]
            for name in JOINT_NAMES
        ])

        self.latest_q = q

        if self.execution_started:

            now_ns = (
                self.get_clock()
                .now()
                .nanoseconds
            )

            elapsed = (
                now_ns
                - self.start_time_ns
            ) / 1e9

            self.actual_samples.append(
                (
                    elapsed,
                    q.copy()
                )
            )


    # --------------------------------------------------------
    # Wait for first joint state
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Check starting position
    # --------------------------------------------------------

    def check_start_position(self):

        error = (
            self.latest_q - q_A
        )

        max_error = np.max(
            np.abs(error)
        )

        print(
            "\nCurrent joint configuration:"
        )

        print(self.latest_q)

        print(
            "\nExpected Point A:"
        )

        print(q_A)

        print(
            "\nMaximum initial error:"
            f" {max_error:.6f} rad"
        )

        if max_error > START_TOLERANCE:

            print(
                "\nERROR:"
                " Robot is not sufficiently"
                " close to Point A."
            )

            print(
                "Move the robot to Point A"
                " in RViz before executing"
                " this script."
            )

            return False

        print(
            "\nStart configuration: PASS"
        )

        return True


    # --------------------------------------------------------
    # Build trajectory goal
    # --------------------------------------------------------

    def build_goal(self):

        goal = (
            FollowJointTrajectory.Goal()
        )

        goal.trajectory.joint_names = (
            JOINT_NAMES
        )

        # We omit t = 0.
        # Current robot state acts as initial state.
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

            q_ddot = (
                quintic_acceleration(
                    t,
                    TRAJECTORY_DURATION
                )
            )

            point.positions = (
                q.tolist()
            )

            # Keep the theoretical derivatives
            # in the trajectory message.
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

            # Handle numerical rounding
            if nanosec >= 1_000_000_000:

                sec += 1
                nanosec -= 1_000_000_000

            point.time_from_start.sec = sec
            point.time_from_start.nanosec = nanosec

            goal.trajectory.points.append(
                point
            )

        return goal


    # --------------------------------------------------------
    # Execute
    # --------------------------------------------------------

    def execute(self):

        print(
            "\nWaiting for trajectory"
            " action server..."
        )

        self.action_client.wait_for_server()

        print(
            "Action server available."
        )

        goal = self.build_goal()

        print(
            f"\nSending "
            f"{len(goal.trajectory.points)} "
            f"trajectory points..."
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
                "\nERROR: Goal rejected."
            )

            return False

        print(
            "\nGoal accepted."
        )

        self.start_time_ns = (
            self.get_clock()
            .now()
            .nanoseconds
        )

        self.execution_started = True

        result_future = (
            goal_handle.get_result_async()
        )

        rclpy.spin_until_future_complete(
            self,
            result_future
        )

        self.execution_started = False

        result = result_future.result()

        if result is None:

            print(
                "\nERROR:"
                " No action result received."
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


    # --------------------------------------------------------
    # Save and evaluate
    # --------------------------------------------------------

    def evaluate(self):

        if len(
            self.actual_samples
        ) == 0:

            print(
                "\nNo /joint_states samples"
                " were recorded."
            )

            return

        output_dir = (
            Path.home()
            /
            "ur5e_ws/results/ros_execution"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        elapsed = np.array([
            sample[0]
            for sample in self.actual_samples
        ])

        q_actual = np.array([
            sample[1]
            for sample in self.actual_samples
        ])

        # ----------------------------------------------------
        # Theoretical position at actual timestamps
        # ----------------------------------------------------

        theoretical_time = np.clip(
            elapsed,
            0.0,
            TRAJECTORY_DURATION
        )

        q_theoretical = np.array([
            quintic_position(
                t,
                TRAJECTORY_DURATION
            )
            for t in theoretical_time
        ])

        error = (
            q_actual
            - q_theoretical
        )

        rmse = np.sqrt(
            np.mean(
                error**2,
                axis=0
            )
        )

        max_abs_error = np.max(
            np.abs(error),
            axis=0
        )

        # ----------------------------------------------------
        # Save CSV
        # ----------------------------------------------------

        csv_path = (
            output_dir
            /
            "ros_quintic_tracking.csv"
        )

        with open(
            csv_path,
            "w",
            newline=""
        ) as file:

            writer = csv.writer(file)

            header = ["time_s"]

            for name in JOINT_NAMES:
                header.append(
                    f"{name}_theoretical"
                )

            for name in JOINT_NAMES:
                header.append(
                    f"{name}_actual"
                )

            for name in JOINT_NAMES:
                header.append(
                    f"{name}_error"
                )

            writer.writerow(header)

            for i in range(
                len(elapsed)
            ):

                writer.writerow(
                    [elapsed[i]]
                    + q_theoretical[i].tolist()
                    + q_actual[i].tolist()
                    + error[i].tolist()
                )

        # ----------------------------------------------------
        # Results
        # ----------------------------------------------------

        print(
            "\n=============================================="
        )

        print(
            " ROS QUINTIC TRACKING RESULTS"
        )

        print(
            "=============================================="
        )

        print(
            f"\nRecorded samples: "
            f"{len(elapsed)}"
        )

        print(
            f"Measured execution time: "
            f"{elapsed[-1]:.4f} s"
        )

        print(
            "\nJoint tracking errors:"
        )

        for i, name in enumerate(
            JOINT_NAMES
        ):

            print(
                f"\n{name}"
            )

            print(
                f"  RMSE:"
                f" {rmse[i]:.6f} rad"
            )

            print(
                f"  RMSE:"
                f" {np.degrees(rmse[i]):.4f} deg"
            )

            print(
                f"  Max abs error:"
                f" {max_abs_error[i]:.6f} rad"
            )

            print(
                f"  Max abs error:"
                f" {np.degrees(max_abs_error[i]):.4f} deg"
            )

        final_error = (
            q_actual[-1]
            - q_B
        )

        print(
            "\nFinal position error:"
        )

        for i, name in enumerate(
            JOINT_NAMES
        ):

            print(
                f"{name:22s}: "
                f"{final_error[i]: .6f} rad "
                f"({np.degrees(final_error[i]): .4f} deg)"
            )

        print(
            f"\nCSV saved to:\n{csv_path}"
        )

        print(
            "\n=============================================="
        )


# ============================================================
# MAIN
# ============================================================

def main():

    rclpy.init()

    node = QuinticExecutor()

    node.wait_for_joint_state()

    if not node.check_start_position():

        node.destroy_node()
        rclpy.shutdown()
        return

    success = node.execute()

    if success:

        node.evaluate()

    node.destroy_node()

    rclpy.shutdown()


if __name__ == "__main__":
    main()

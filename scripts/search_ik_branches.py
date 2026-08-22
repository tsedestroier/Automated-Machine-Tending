import rclpy
from rclpy.node import Node

import numpy as np

from moveit_msgs.srv import GetPositionIK


JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint"
]


# ------------------------------------------------------------
# Point B pose
# ------------------------------------------------------------

POSITION_B = [
    -0.578,
    -0.255,
    0.878
]

QUATERNION_B = [
    0.719,
    -0.065,
    -0.692,
    -0.024
]


# ------------------------------------------------------------
# Joint limits used for random seeds
# ------------------------------------------------------------

LOWER = np.array([
    -2*np.pi,
    -2*np.pi,
    -np.pi,
    -2*np.pi,
    -2*np.pi,
    -2*np.pi
])

UPPER = np.array([
    2*np.pi,
    2*np.pi,
    np.pi,
    2*np.pi,
    2*np.pi,
    2*np.pi
])


class IKBranchSearcher(Node):

    def __init__(self):

        super().__init__("ik_branch_searcher")

        self.client = self.create_client(
            GetPositionIK,
            "/compute_ik"
        )

        while not self.client.wait_for_service(
            timeout_sec=1.0
        ):
            self.get_logger().info(
                "Waiting for /compute_ik..."
            )


    def solve(self, seed):

        request = GetPositionIK.Request()

        ik = request.ik_request

        ik.group_name = "ur_manipulator"

        ik.avoid_collisions = True

        ik.ik_link_name = "tool0"

        # ----------------------------------------------------
        # Seed state
        # ----------------------------------------------------

        ik.robot_state.joint_state.name = (
            JOINT_NAMES
        )

        ik.robot_state.joint_state.position = (
            seed.tolist()
        )

        ik.robot_state.is_diff = False

        # ----------------------------------------------------
        # Cartesian target
        # ----------------------------------------------------

        ik.pose_stamped.header.frame_id = "base"

        ik.pose_stamped.pose.position.x = (
            POSITION_B[0]
        )

        ik.pose_stamped.pose.position.y = (
            POSITION_B[1]
        )

        ik.pose_stamped.pose.position.z = (
            POSITION_B[2]
        )

        ik.pose_stamped.pose.orientation.x = (
            QUATERNION_B[0]
        )

        ik.pose_stamped.pose.orientation.y = (
            QUATERNION_B[1]
        )

        ik.pose_stamped.pose.orientation.z = (
            QUATERNION_B[2]
        )

        ik.pose_stamped.pose.orientation.w = (
            QUATERNION_B[3]
        )

        ik.timeout.sec = 1
        ik.timeout.nanosec = 0

        future = self.client.call_async(
            request
        )

        rclpy.spin_until_future_complete(
            self,
            future
        )

        if future.result() is None:
            return None

        response = future.result()

        if response.error_code.val != 1:
            return None

        solution = np.array(
            response.solution
            .joint_state
            .position,
            dtype=float
        )

        return solution


def wrap_to_pi(q):

    return (
        q + np.pi
    ) % (
        2*np.pi
    ) - np.pi


def same_solution(q1, q2, tol=0.05):

    dq = wrap_to_pi(
        q1 - q2
    )

    return (
        np.linalg.norm(dq)
        < tol
    )


def main():

    rclpy.init()

    node = IKBranchSearcher()

    rng = np.random.default_rng(42)

    solutions = []

    # --------------------------------------------------------
    # Include useful deterministic seeds first
    # --------------------------------------------------------

    seeds = []

    q_A = np.array([
        1.4028385405757973,
        -0.08432502433033358,
        -0.7500095038919511,
        -0.7643817298022922,
        -1.5657818921777924,
        -0.16770761903766324
    ])

    q_B_measured = np.array([
        0.26341993820765197,
        -0.9511068183840973,
        0.1773390491272635,
        -2.3219723554253644,
        -1.95944964789503,
        1.6440216500845557
    ])

    seeds.append(q_A)

    # Same B configuration but force elbow seed negative
    for q3_seed in [
        -0.25,
        -0.50,
        -0.75,
        -1.00,
        -1.50,
        -2.00,
        -2.50
    ]:

        seed = q_B_measured.copy()

        seed[2] = q3_seed

        seeds.append(seed)

    # --------------------------------------------------------
    # Random seeds, explicitly preferring negative elbow
    # --------------------------------------------------------

    for _ in range(80):

        seed = rng.uniform(
            LOWER,
            UPPER
        )

        seed[2] = rng.uniform(
            -np.pi + 0.1,
            -0.15
        )

        seeds.append(seed)

    print("\n==============================================")
    print(" SEARCHING IK BRANCHES FOR POINT B")
    print("==============================================")

    for index, seed in enumerate(seeds):

        solution = node.solve(seed)

        if solution is None:
            continue

        # Ignore duplicates modulo 2*pi
        duplicate = any(
            same_solution(
                solution,
                existing
            )
            for existing in solutions
        )

        if duplicate:
            continue

        solutions.append(
            solution
        )

        print(
            f"\nUnique solution {len(solutions)}"
        )

        for i, value in enumerate(solution):

            print(
                f"{JOINT_NAMES[i]:22s}: "
                f"{value: .6f} rad "
                f"({np.degrees(value): .2f} deg)"
            )

        print(
            f"ELBOW q3 = "
            f"{solution[2]:.6f} rad"
        )

        if solution[2] < -0.1:

            print("\n==============================================")
            print("FOUND NEGATIVE-ELBOW IK BRANCH")
            print("==============================================")

            print("\nUse this q_B_new:")

            print(
                solution.tolist()
            )

            node.destroy_node()

            rclpy.shutdown()

            return

    print("\n==============================================")
    print("SEARCH COMPLETE")
    print("==============================================")

    print(
        f"Unique solutions found: "
        f"{len(solutions)}"
    )

    negative = [
        q
        for q in solutions
        if q[2] < -0.1
    ]

    if len(negative) == 0:

        print(
            "No collision-valid negative-elbow "
            "solution found."
        )

    node.destroy_node()

    rclpy.shutdown()


if __name__ == "__main__":
    main()

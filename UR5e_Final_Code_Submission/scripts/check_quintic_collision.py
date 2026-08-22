import rclpy
from rclpy.node import Node

import numpy as np
import csv
from pathlib import Path

from moveit_msgs.srv import GetStateValidity


JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint"
]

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

T = 1.6

# Dense sampling of the complete trajectory
N_SAMPLES = 401


def quintic_position(t):

    s = t / T

    h = (
        10.0 * s**3
        - 15.0 * s**4
        + 6.0 * s**5
    )

    return q_A + (q_B - q_A) * h


class CollisionChecker(Node):

    def __init__(self):

        super().__init__(
            "ur5e_quintic_collision_checker"
        )

        self.client = self.create_client(
            GetStateValidity,
            "/check_state_validity"
        )


    def wait_for_service(self):

        print(
            "Waiting for /check_state_validity..."
        )

        available = self.client.wait_for_service(
            timeout_sec=10.0
        )

        if not available:

            raise RuntimeError(
                "/check_state_validity service "
                "is not available."
            )


    def check_state(self, q):

        request = (
            GetStateValidity.Request()
        )

        request.group_name = (
            "ur_manipulator"
        )

        request.robot_state.joint_state.name = (
            JOINT_NAMES
        )

        request.robot_state.joint_state.position = (
            q.tolist()
        )

        request.robot_state.is_diff = False

        future = self.client.call_async(
            request
        )

        rclpy.spin_until_future_complete(
            self,
            future
        )

        response = future.result()

        if response is None:

            raise RuntimeError(
                "No response from "
                "/check_state_validity."
            )

        return response


def main():

    print(
        "=============================================="
    )
    print(
        " UR5e QUINTIC COLLISION VALIDATION"
    )
    print(
        "=============================================="
    )

    rclpy.init()

    node = CollisionChecker()

    node.wait_for_service()

    time = np.linspace(
        0.0,
        T,
        N_SAMPLES
    )

    results = []

    invalid_states = []

    for k, t in enumerate(time):

        q = quintic_position(t)

        response = (
            node.check_state(q)
        )

        valid = bool(
            response.valid
        )

        results.append(
            (
                t,
                valid
            )
        )

        if not valid:

            contacts = []

            for contact in response.contacts:

                contacts.append(
                    (
                        contact.contact_body_1,
                        contact.contact_body_2
                    )
                )

            invalid_states.append({
                "index": k,
                "time": t,
                "q": q.copy(),
                "contacts": contacts
            })

        if (
            k % 50 == 0
            or
            k == N_SAMPLES - 1
        ):

            print(
                f"Checked {k + 1}/"
                f"{N_SAMPLES} states"
            )


    output_dir = (
        Path.home()
        /
        "ur5e_ws/results/collision"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = (
        output_dir
        /
        "collision_validity_A_to_B.csv"
    )

    with open(
        csv_path,
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "time_s",
            "valid"
        ])

        for t, valid in results:

            writer.writerow([
                t,
                int(valid)
            ])


    print(
        "\n=============================================="
    )
    print(
        " COLLISION VALIDATION RESULTS"
    )
    print(
        "=============================================="
    )

    print(
        f"\nStates checked: "
        f"{N_SAMPLES}"
    )

    print(
        f"Valid states: "
        f"{N_SAMPLES - len(invalid_states)}"
    )

    print(
        f"Invalid states: "
        f"{len(invalid_states)}"
    )

    if len(invalid_states) == 0:

        print(
            "\nFINAL RESULT: "
            "ALL SAMPLED STATES VALID"
        )

        print(
            "No collision was detected "
            "along the sampled trajectory."
        )

    else:

        print(
            "\nFINAL RESULT: "
            "COLLISION DETECTED"
        )

        print(
            "\nFirst invalid states:"
        )

        for state in invalid_states[:10]:

            print(
                f"\nt = "
                f"{state['time']:.6f} s"
            )

            print(
                "q =",
                state["q"]
            )

            if state["contacts"]:

                print(
                    "Contacts:"
                )

                for c1, c2 in state[
                    "contacts"
                ]:

                    print(
                        f"  {c1} <-> {c2}"
                    )

    print(
        f"\nCSV saved to:\n"
        f"{csv_path}"
    )

    node.destroy_node()

    rclpy.shutdown()


if __name__ == "__main__":

    main()

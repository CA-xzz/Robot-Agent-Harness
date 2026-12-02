import unittest

import numpy as np

from embodied_agent_harness.baselines.groot_client import (
    actions_to_native, observation_to_groot,
)


class GrootContractTest(unittest.TestCase):
    def test_official_panda_omron_action_order_and_binary_thresholds(self):
        values = {
            "action.base_motion": np.tile([0.1, 0.2, 0.3, 0.4], (16, 1)),
            "action.control_mode": np.full((16, 1), 0.5),
            "action.end_effector_position": np.tile([0.6, 0.7, 0.8], (16, 1)),
            "action.end_effector_rotation": np.tile([-0.1, -0.2, -0.3], (16, 1)),
            "action.gripper_close": np.full((16, 1), 0.49),
        }
        expected = np.array([0.1, 0.2, 0.3, 0.4, 1, 0.6, 0.7, 0.8, -0.1, -0.2, -0.3, -1])
        np.testing.assert_allclose(actions_to_native(values)[0], expected, atol=1e-6)

    def test_camera_state_and_language_contract(self):
        arrays = {"state": np.arange(16, dtype=np.float32)}
        for i, name in enumerate(("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")):
            arrays[name] = np.full((256, 256, 3), i, dtype=np.uint8)
        output = observation_to_groot(arrays, "Prepare a cup of coffee.")
        np.testing.assert_equal(output["state.base_rotation"], [[3, 4, 5, 6]])
        np.testing.assert_equal(output["state.end_effector_rotation_relative"], [[10, 11, 12, 13]])
        np.testing.assert_equal(output["state.gripper_qpos"], [[14, 15]])
        self.assertEqual(output["annotation.human.task_description"], ["Prepare a cup of coffee."])
        self.assertEqual(output["video.robot0_eye_in_hand"].shape, (1, 256, 256, 3))


if __name__ == "__main__":
    unittest.main()

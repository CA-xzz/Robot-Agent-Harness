import unittest
import numpy as np
from embodied_agent_harness.environments.robocasa_env import action_to_parts, canonical_scene, STATE_KEYS, CAMERAS


class ActionContractTests(unittest.TestCase):
    def test_base_first_checkpoint_to_controller(self):
        action = np.arange(12, dtype=float) / 12
        parts = action_to_parts(action)
        np.testing.assert_array_equal(parts["base"], action[:3])
        np.testing.assert_array_equal(parts["torso"], action[3:4])
        np.testing.assert_array_equal(parts["right"], action[5:11])
        self.assertEqual(parts["base_mode"], -1)
        self.assertEqual(parts["right_gripper"].item(), 1)

    def test_invalid_action_rejected(self):
        for a in (np.zeros(7), np.full(12, np.nan), np.full(12, np.inf)):
            with self.assertRaises(ValueError):
                action_to_parts(a)

    def test_official_state_camera_order(self):
        self.assertEqual(STATE_KEYS, ("robot0_base_pos", "robot0_base_quat", "robot0_base_to_eef_pos", "robot0_base_to_eef_quat", "robot0_gripper_qpos"))
        self.assertEqual(CAMERAS[-1], "robot0_eye_in_hand")

    def test_scene_tag_order_does_not_change_pair_identity(self):
        a = {"info": {"groups_containing_sampled_obj": ["cup", "receptacle"]}, "position": [1, 2, 3]}
        b = {"info": {"groups_containing_sampled_obj": ["receptacle", "cup"]}, "position": [1, 2, 3]}
        self.assertEqual(canonical_scene(a), canonical_scene(b))
        b["position"] = [3, 2, 1]
        self.assertNotEqual(canonical_scene(a), canonical_scene(b))


if __name__ == "__main__":
    unittest.main()

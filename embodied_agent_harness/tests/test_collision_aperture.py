import unittest
from types import SimpleNamespace
import numpy as np
import mujoco
from embodied_agent_harness.skills.grasp_geometry import collision_pairs


class CollisionApertureTests(unittest.TestCase):
    def test_held_width_is_not_replaced_with_open_fingers(self):
        arm = ''.join(f'<body><inertial pos="0 0 0" mass=".1" diaginertia=".01 .01 .01"/><joint name="robot0_joint{i}" range="-2 2"/>' for i in range(1,8)) + '</body>' * 7
        xml = f'''<mujoco><worldbody>{arm}
          <geom name="fixture" type="box" pos=".04 0 0" size=".004 .01 .01"/>
          <body><joint name="gripper0_right_finger_joint1" type="slide" axis="1 0 0" range="0 .04"/>
            <geom name="gripper0_right_finger1_collision" type="sphere" size=".004" mass=".1"/></body>
          <body><joint name="gripper0_right_finger_joint2" type="slide" axis="1 0 0" range="-.04 0"/>
            <geom name="gripper0_right_finger2_collision" type="sphere" size=".004" mass=".1"/></body>
        </worldbody></mujoco>'''
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        data.qpos[-2:] = [.01,-.01]
        original = data.qpos.copy()
        environment = SimpleNamespace(env=SimpleNamespace(sim=SimpleNamespace(
            model=SimpleNamespace(_model=model),data=SimpleNamespace(qpos=data.qpos))))
        self.assertTrue(collision_pairs(environment,np.zeros(7)))
        self.assertEqual(collision_pairs(environment,np.zeros(7),gripper_open=None),[])
        self.assertEqual(collision_pairs(environment,np.zeros(7),gripper_width=.02),[])
        self.assertTrue(collision_pairs(environment,np.zeros(7),gripper_width=.08))
        np.testing.assert_array_equal(data.qpos,original)


if __name__ == '__main__':
    unittest.main()

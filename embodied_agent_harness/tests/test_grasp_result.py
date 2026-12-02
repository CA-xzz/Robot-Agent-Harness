import unittest
from types import SimpleNamespace
import numpy as np
from embodied_agent_harness.skills.robot_skills import RobotSkills


class GraspResultTests(unittest.TestCase):
    def verify(self, height, contact=True, budget=40, creep=0.):
        state={'steps':0}
        def step(action): state['steps']+=1
        environment = SimpleNamespace(
            env=SimpleNamespace(get_obj_lang=lambda name: "vegetable"),
            remaining=lambda: 100,
            idle_action=lambda: np.zeros(12),
            step=step,
            grasped=lambda name: contact,
            position=lambda name: np.array([state['steps']*creep,0.,height]),
        )
        skills = RobotSkills(environment,None)
        skills._pose = lambda: (np.array([0.,0.,1.2]),np.eye(3))
        return skills._verify_lift("vegetable",1.,budget)

    def test_contact_on_support_does_not_count_as_success(self):
        self.assertFalse(self.verify(1.)["ok"])

    def test_stable_lift_with_opposing_contact_counts_as_success(self):
        self.assertTrue(self.verify(1.1)["ok"])

    def test_lift_without_finger_contact_fails(self):
        self.assertFalse(self.verify(1.1,contact=False)["ok"])

    def test_slow_slip_is_not_reported_as_stable_grasp(self):
        response=self.verify(1.1,creep=.0001)
        self.assertFalse(response['ok'])
        self.assertGreater(response['data']['drift_speed'],.0005)

    def test_insufficient_stability_observations_fail(self):
        self.assertFalse(self.verify(1.1,budget=4)["ok"])

    def test_rigid_motion_with_the_hand_is_not_object_slip(self):
        from scipy.spatial.transform import Rotation
        state={'steps':0}
        def step(action): state['steps']+=1
        def pose():
            return np.array([0.,0.,1.2]),Rotation.from_euler('z',state['steps']*.02).as_matrix()
        def position(name):
            p,r=pose()
            return p+r@np.array([.08,0.,-.1])
        environment=SimpleNamespace(env=SimpleNamespace(get_obj_lang=lambda name:'vegetable'),
            remaining=lambda:100,idle_action=lambda:np.zeros(12),step=step,
            grasped=lambda name:True,position=position)
        skills=RobotSkills(environment,None)
        skills._pose=pose
        self.assertTrue(skills._verify_lift('vegetable',1.,40)['ok'])

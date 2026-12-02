import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from embodied_agent_harness.environments.robocasa_env import RoboCasaEnvironment
from embodied_agent_harness.skills.robot_skills import RobotSkills


class SkillPreconditionTests(unittest.TestCase):
    def test_selected_door_does_not_claim_whole_fixture_closed(self):
        names = ["left_hinge", "right_hinge"]
        model = SimpleNamespace(joint_name2id=names.index,jnt_type=np.array([3,3]),
            jnt_qposadr=np.array([0,1]),jnt_range=np.array([[0.,1.57],[0.,1.57]]))
        env = SimpleNamespace(steps=0,fixtures={"cab":SimpleNamespace(door_joint_names=names)},
            env=SimpleNamespace(objects={},sim=SimpleNamespace(model=model,
                data=SimpleNamespace(qpos=np.array([1.2,0.])))),condition=lambda name:False)
        skills = RobotSkills(env, None)
        response = skills.close("cab",joint_name="right_hinge")
        self.assertTrue(response["ok"])
        self.assertFalse(response["data"]["predicate_satisfied"])
        self.assertEqual(response["data"]["joint"],"right_hinge")
        with self.assertRaisesRegex(ValueError,"joint_name"):
            skills.close("cab",joint_name="unrelated_hinge")

    def test_recovery_opens_fingers_before_short_arm_waypoints(self):
        arm=SimpleNamespace(joint_pos=np.array([0.,0.,0.,-1.,0.,0.,0.]))
        env=SimpleNamespace(steps=0,last_gripper=1,remaining=lambda:1000,
            idle_action=lambda:np.zeros(12),
            env=SimpleNamespace(objects={},sim=SimpleNamespace(data=SimpleNamespace(ncon=0,contact=[])),
                robots=[SimpleNamespace(composite_controller=SimpleNamespace(part_controllers={'right':arm}))]))
        def step(action):
            env.steps+=1
            env.last_gripper=action[11]
        env.step=step
        skills=RobotSkills(env,None)
        observed=[]
        def servo(*args,**kwargs):
            observed.append((env.steps,env.last_gripper))
            return {'ok':True}
        skills._servo=servo
        with patch('embodied_agent_harness.skills.kinematics.home_path',return_value=[
                {'position':np.zeros(3),'rotation':np.eye(3)} for _ in range(8)]):
            self.assertTrue(skills.recover(max_steps=120)['ok'])
        self.assertEqual(observed[0],(20,-1))

    def test_grasp_does_not_release_another_held_object(self):
        env = SimpleNamespace(env=SimpleNamespace(objects={'receptacle': object(), 'food': object()}),
                              grasped=lambda name: name == 'receptacle')
        response = RobotSkills(env, None).grasp('food')
        self.assertFalse(response['ok'])
        self.assertEqual(response['data']['held_objects'], ['receptacle'])

    def test_finger_contact_cannot_override_failed_grasp_validation_for_transport(self):
        env=SimpleNamespace(env=SimpleNamespace(objects={'receptacle':object()}),
                            grasped=lambda name:True)
        skills=RobotSkills(env,None)
        with patch.object(skills,'_grasp_geometry',return_value={
                'ok':False,'message':'No stable lift','data':{}}):
            self.assertFalse(skills.grasp('receptacle')['ok'])
        with patch.object(skills,'_navigation_target') as navigation, \
                patch.object(skills,'_base_servo') as servo:
            for target in ('fridge',{'base_position':[0.,0.]}):
                response=skills.move(target)
                self.assertFalse(response['ok'])
                self.assertEqual(response['data']['reason'],'unverified_grasp')
            navigation.assert_not_called()
            servo.assert_not_called()

    def test_unreachable_explicit_move_rejected_before_action(self):
        env = SimpleNamespace(env=SimpleNamespace(objects={}))
        skills = RobotSkills(env, None)
        skills._pose = lambda: (np.zeros(3), np.eye(3))
        with patch('embodied_agent_harness.skills.kinematics.pose_ik', return_value={
                'position_error': .13, 'orientation_error': .2, 'joint_margin': .001}), \
                patch.object(skills, '_servo') as servo:
            response = skills.move({'position': [1., 0., 2.]})
        self.assertFalse(response['ok'])
        self.assertEqual(response['data']['backend'], 'pose_ik')
        servo.assert_not_called()

    def test_wait_holds_loaded_goal_but_brakes_unloaded_motion(self):
        for held in (False, True):
            with self.subTest(held=held):
                actions = []
                env = SimpleNamespace(
                    condition=lambda name: False, remaining=lambda: 3,
                    summary=lambda: {'predicates': {'grasped:receptacle': held}},
                    idle_action=lambda: np.zeros(12), step=lambda action: actions.append(action))
                skills = RobotSkills(env, SimpleNamespace(policy=SimpleNamespace(reset=lambda: None)))
                self.assertFalse(skills.wait_until('task_success', max_steps=3)['ok'])
                self.assertEqual([a[4] for a in actions], [1 if held else -1, 1, 1])
                self.assertTrue(all(np.all(a[5:11] == 0) for a in actions))

    def test_cabinet_state_is_not_called_as_an_appliance_state(self):
        def unexpected_state(sim):
            raise AssertionError("A cabinet has no powered state")
        env=RoboCasaEnvironment.__new__(RoboCasaEnvironment)
        self.assertFalse(env._on(SimpleNamespace(get_state=unexpected_state)))

    def test_finished_toaster_distinguishes_never_started_from_resetting(self):
        class Toaster:
            _turned_on = False
            lever = .4
            def get_state(self, *args):
                return {'slot': {'turned_on': False, 'lever': self.lever}}
        toaster = Toaster()
        env = RoboCasaEnvironment.__new__(RoboCasaEnvironment)
        env.env = SimpleNamespace(fixture_refs={'toaster': toaster})
        env._ever_on = set()
        self.assertFalse(env.condition('started:toaster'))
        self.assertFalse(env.condition('finished:toaster'))
        env._ever_on.add('toaster')
        self.assertTrue(env.condition('started:toaster'))
        self.assertFalse(env.condition('on:toaster'))
        self.assertFalse(env.condition('finished:toaster'))
        toaster.lever = .05
        self.assertTrue(env.condition('finished:toaster'))


if __name__ == '__main__':
    unittest.main()

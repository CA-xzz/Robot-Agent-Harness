import unittest
from types import SimpleNamespace
import numpy as np
from embodied_agent_harness.skills.robot_skills import RobotSkills


class LearnedGraspTests(unittest.TestCase):
    def execute(self,lifts):
        env=SimpleNamespace(task='PrepareCoffee',steps=0,env=SimpleNamespace(objects={'food':object()},
            get_obj_lang=lambda name:'vegetable'))
        env.position=lambda name:np.array([0.,0.,1.+(min(env.steps*.01,.1) if lifts else 0.)])
        env.remaining=lambda:1000-env.steps
        env.grasped=lambda name:True
        env.observe=lambda:{}
        env.idle_action=lambda:np.zeros(12)
        def step(action): env.steps+=1
        env.step=step
        instructions=[]
        def action(observation,instruction):
            instructions.append(instruction)
            return np.zeros(12)
        policy=SimpleNamespace(reset=lambda:None,next_action=action)
        skills=RobotSkills(env,SimpleNamespace(policy=policy))
        skills._pose=lambda:(np.array([0.,0.,1.2]),np.eye(3))
        return skills.grasp('food',max_steps=60,backend='vla'),env.steps,instructions

    def test_contact_without_lift_is_failure(self):
        result,steps,instructions=self.execute(False)
        self.assertFalse(result['ok'])
        self.assertLessEqual(steps,60)
        self.assertTrue(instructions)

    def test_learned_controller_requires_stable_lift(self):
        result,steps,instructions=self.execute(True)
        self.assertTrue(result['ok'])
        self.assertEqual(result['data']['backend'],'smolvla')
        self.assertLessEqual(steps,60)
        self.assertEqual(set(instructions),{'PrepareCoffee'})
        self.assertEqual(result['data']['model_task_label'],'PrepareCoffee')


if __name__=='__main__':
    unittest.main()

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from embodied_agent_harness.evaluation.direct_vla import run_direct
from embodied_agent_harness.harness.context import TaskContext
from embodied_agent_harness.skills.vla_skill import VLASkill


class VLAConditioningTests(unittest.TestCase):
    def setup_pair(self):
        env=SimpleNamespace(task='RecycleBottlesByType',steps=0,success=False)
        env.observe=lambda:{}
        env.remaining=lambda:1-env.steps
        env.condition=lambda name:False
        env.summary=lambda:{}
        env.save_images=lambda *args:{}
        def step(action): env.steps+=1
        env.step=step
        inputs=[]
        def action(observation,instruction):
            inputs.append(instruction)
            return np.zeros(12)
        policy=SimpleNamespace(next_action=action,seconds=0.,n_action_steps=50,
                               reset=lambda *args,**kwargs:None)
        return env,policy,inputs

    def test_direct_and_default_skill_use_the_same_checkpoint_label(self):
        env,policy,inputs=self.setup_pair()
        with tempfile.TemporaryDirectory() as directory:
            context=TaskContext(env.task,'Sort the bottles by type',1,Path(directory))
            run_direct(env,policy,context)
        env.steps=0
        response=VLASkill(env,policy,None).call_vla('Move the bottle',max_steps=1)
        self.assertEqual(inputs,['RecycleBottlesByType','RecycleBottlesByType'])
        self.assertEqual(response['data']['instruction'],'Move the bottle')
        self.assertEqual(response['data']['model_task_label'],'RecycleBottlesByType')
        self.assertEqual(response['data']['vla_actions'],1)
        self.assertFalse(response['data']['predicate_before'])
        self.assertFalse(response['data']['predicate_after'])

    def test_already_satisfied_predicate_does_not_count_as_vla_execution(self):
        env,policy,inputs=self.setup_pair()
        env.condition=lambda name:True
        response=VLASkill(env,policy,None).call_vla('Move the bottle',max_steps=1)
        self.assertTrue(response['ok'])
        self.assertEqual(response['data']['vla_actions'],0)
        self.assertEqual(inputs,[])
        with tempfile.TemporaryDirectory() as directory:
            context=TaskContext(env.task,'Sort the bottles by type',1,Path(directory))
            context.record(dict(kind='skill',skill='call_vla',args=[],kwargs={},
                                result=dict(response,steps=0)))
            self.assertEqual(context.planner_context()['vla_execution']['calls'],0)

    def test_vla_execution_survives_recent_history_truncation(self):
        env,policy,inputs=self.setup_pair()
        response=VLASkill(env,policy,None).call_vla('Move the bottle',max_steps=1)
        with tempfile.TemporaryDirectory() as directory:
            context=TaskContext(env.task,'Sort the bottles by type',1,Path(directory))
            context.record(dict(kind='skill',skill='call_vla',args=[],kwargs={},
                                result=dict(response,steps=1)))
            for i in range(20):
                context.record(dict(kind='execution_error',message=str(i)))
            planner_context=context.planner_context()
            self.assertEqual(planner_context['vla_execution'],
                             dict(calls=1,actions=1,successful_calls=0))
            self.assertFalse(any(e.get('skill')=='call_vla' for e in planner_context['recent_history']))

    def test_planner_can_select_a_supported_controller_label(self):
        env,policy,inputs=self.setup_pair()
        VLASkill(env,policy,None).call_vla('Close the refrigerator',max_steps=1,
                                         task_label='CloseFridge')
        self.assertEqual(inputs,['CloseFridge'])

    def test_unknown_label_is_rejected_before_actions(self):
        env,policy,inputs=self.setup_pair()
        with self.assertRaises(ValueError):
            VLASkill(env,policy,None).call_vla('Move bottle',task_label='PickUpBottle')
        self.assertEqual(env.steps,0)
        self.assertEqual(inputs,[])

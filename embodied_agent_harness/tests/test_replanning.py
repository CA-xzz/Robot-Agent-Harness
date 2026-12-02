import tempfile
import unittest
from pathlib import Path
import numpy as np
from embodied_agent_harness.harness.context import TaskContext
from embodied_agent_harness.evaluation.agent_harness import run_harness
from embodied_agent_harness.skills.robot_skills import RobotSkills
from embodied_agent_harness.skills.vla_skill import VLASkill


class Environment:
    task = 'PrepareCoffee'
    steps = 0
    success = False

    def remaining(self):
        return 10 - self.steps

    def observe(self):
        return {"images": {}, "state": np.zeros(16)}

    def summary(self):
        return {"steps": self.steps, "success": False}

    def save_images(self, *args):
        return {}

    def condition(self, name):
        return False

    def idle_action(self):
        return np.zeros(12)

    def step(self, action):
        self.steps += 1


class Policy:
    def reset(self, *args, **kwargs):
        pass


class Planner:
    def __init__(self):
        self.seen = []

    def plan(self, context, observation, schema):
        self.seen.append(context.observation["steps"])
        return "r = wait_until('task_success', max_steps=1)\nif not r['ok']:\n    observe()"


class ReplanningTests(unittest.TestCase):
    def test_observations_preserve_actionable_recovery_feedback(self):
        with tempfile.TemporaryDirectory() as folder:
            context = TaskContext("test", "test", 0, Path(folder))
            recovery = dict(reason="base_adjustment_needed", base_position=[1.2, -.4], yaw=.3,
                            staging_targets=[dict(fixture="counter", position=[1.6, -.4])],
                            predicate_satisfied=True, target_position_satisfied=False,
                            actual_position=[1.6, -.5, .95], position_error=.1)
            context.record(dict(kind="skill", skill="place", args=["cup", "machine"], kwargs={},
                result=dict(ok=False, message="Placement needs adjustment", steps=20, data=recovery)))
            for _ in range(15):
                context.record(dict(kind="skill", skill="observe", args=[], kwargs={},
                    result=dict(ok=True, message="", steps=0, data=dict(images={}, state=[]))))
            history = context.planner_context()["recent_history"]
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0]["skill"], "place")
            self.assertEqual(history[0]["data"], recovery)

    def test_physical_failure_reason_reaches_planner(self):
        with tempfile.TemporaryDirectory() as folder:
            context = TaskContext("test", "test", 0, Path(folder))
            context.record(dict(kind="skill",skill="open",args=["fridge"],kwargs={},
                result=dict(ok=False,message="Door target not reached",steps=20,
                            data=dict(reason="Lost handle contact",joint_position=.2))))
            feedback=context.planner_context()["recent_history"][0]
            self.assertEqual(feedback["data"]["reason"],"Lost handle contact")
            self.assertFalse(feedback["ok"])

    def test_diagnostic_samples_do_not_hide_failure_feedback(self):
        with tempfile.TemporaryDirectory() as folder:
            context = TaskContext("test", "test", 0, Path(folder))
            context.record(dict(kind="execution_error", message="Door remains open"))
            for step in range(30):
                context.record(dict(kind="carry_sample", step=step))
            self.assertEqual(context.planner_context()["recent_history"],
                             [dict(kind="execution_error", message="Door remains open")])

    def test_completed_task_does_not_satisfy_unreached_door_condition(self):
        class LocalPolicy(Policy):
            seconds = 0.0
            def next_action(self, observation, instruction):
                return np.zeros(12)
        env = Environment()
        env.steps = 0
        env.success = True
        vla = VLASkill(env, LocalPolicy(), None)
        self.assertFalse(vla.call_vla("Close the door", max_steps=1, until="closed:microwave")["ok"])
        self.assertFalse(RobotSkills(env, vla).wait_until("closed:microwave",max_steps=1)["ok"])
        self.assertEqual(env.steps, 2)

    def test_failure_reobserved_before_replan(self):
        with tempfile.TemporaryDirectory() as folder:
            env = Environment()
            context = TaskContext("test", "test", 0, Path(folder))
            planner = Planner()
            run_harness(env, Policy(), context, planner, max_replans=1)
            self.assertEqual(planner.seen, [0, 1])
            self.assertEqual(context.replans, 1)
            self.assertEqual(env.steps, 2)
            self.assertFalse(env.success)


if __name__ == "__main__":
    unittest.main()

import tempfile
import sys
import unittest
from pathlib import Path
from embodied_agent_harness.harness.context import TaskContext, result
from embodied_agent_harness.harness.registry import SkillRegistry
from embodied_agent_harness.harness.runtime import ExecutionRuntime, PolicyError


class FakeEnvironment:
    steps = 0

    def summary(self):
        return {"steps": self.steps}


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.context = TaskContext("test", "test", 0, Path(self.temp.name))
        self.environment = FakeEnvironment()
        self.registry = SkillRegistry(self.context, self.environment)
        self.registry.register("observe", lambda: result(True, data=self.environment.summary()))

        def move(target):
            if not isinstance(target, list) or len(target) != 3:
                raise ValueError("xyz required")
            self.environment.steps += 1
            return result(True)
        self.registry.register("move", move)
        self.runtime = ExecutionRuntime(self.registry, max_operations=100)

    def tearDown(self):
        self.temp.cleanup()

    def test_policy_composition_and_logging(self):
        self.runtime.execute("for i in range(3):\n    r = move([0, 0, 1])\n    if not r['ok']:\n        break\nobserve()")
        self.assertEqual(self.environment.steps, 3)
        self.assertEqual(len(self.context.history), 4)
        self.assertEqual(self.context.observation["steps"], 3)

    def test_reject_arbitrary_code(self):
        for code in ("import os", "observe.__globals__", "f = observe\nf()", "move = 3", "__builtins__"):
            with self.subTest(code=code), self.assertRaises(PolicyError):
                self.runtime.execute(code)

    def test_loop_budget(self):
        with self.assertRaises(PolicyError):
            self.runtime.execute("while True:\n    x = 1")

    def test_skill_trace_exclusion_preserves_policy_budget(self):
        traces = []
        self.registry.register("probe", lambda: (traces.append(sys.gettrace()), result(True))[1])
        with self.assertRaises(PolicyError):
            self.runtime.execute("probe()\nwhile True:\n    x = 1")
        self.assertEqual(traces, [None])
        self.assertIsNone(sys.gettrace())

    def test_bad_arguments_are_logged(self):
        self.runtime.execute("r = move(bad=True)")
        self.assertFalse(self.context.history[-1]["result"]["ok"])
        self.assertEqual(self.environment.steps, 0)

    def test_numeric_distance_and_wrapped_angle(self):
        self.runtime.execute("dx = 0.2\ndy = 0.3\nif dx*dx + dy*dy < 0.88*0.88:\n    move([dx*2, dy*2, (7.0 % 6.0)])")
        self.assertEqual(self.environment.steps, 1)
        self.assertEqual(self.context.history[0]["args"], [[0.4, 0.6, 1.0]])

    def test_numeric_operator_resource_bounds(self):
        for source in ("x = 'x' * 1000000", "x = [1] * 1000000", "x = '%s' % 1",
                       "x = 'x'\nx *= 1000000", "x = '%s'\nx %= 1",
                       "x = 1000000\nfor i in range(8):\n    x = x*x"):
            with self.subTest(source=source), self.assertRaises(PolicyError):
                self.runtime.execute(source)

    def test_physical_failure_is_not_success(self):
        self.registry.register("grasp", lambda name: result(False, "No contact"))
        self.runtime.execute("r = grasp('receptacle')\nif not r['ok']:\n    observe()")
        self.assertFalse(self.context.history[-2]["result"]["ok"])
        self.assertEqual(self.context.history[-1]["skill"], "observe")


if __name__ == "__main__":
    unittest.main()

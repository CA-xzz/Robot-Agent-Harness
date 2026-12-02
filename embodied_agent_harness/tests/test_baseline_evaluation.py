import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from embodied_agent_harness.evaluation.evaluate_baseline import run_episode, stage_pair


class BaselineEvaluationTests(unittest.TestCase):
    def test_reference_scene_is_copied_and_conflicting_snapshot_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "reference/task_runs/PrepareCoffee/PrepareCoffee/1000"
            snapshot = source / "initial_snapshot"
            snapshot.mkdir(parents=True)
            pair = dict(seed=1000, initial_hash="abc", horizon=1800, instruction="Prepare coffee")
            (source / "pair.json").write_text(json.dumps(pair))
            for name in ("scene.json", "scene.xml", "state.npz"):
                (snapshot / name).write_bytes(name.encode())
            copied, actual = stage_pair(root / "reference", root / "new", "PrepareCoffee", 1000)
            self.assertEqual(actual, pair)
            self.assertEqual((copied / "state.npz").read_bytes(), b"state.npz")
            (copied / "state.npz").write_bytes(b"different scene")
            with self.assertRaisesRegex(ValueError, "snapshot changed"):
                stage_pair(root / "reference", root / "new", "PrepareCoffee", 1000)
            self.assertEqual((snapshot / "state.npz").read_bytes(), b"state.npz")

    def run_fake(self, conditioning, *, expected_hash="abc", method=None):
        inputs = []
        env = SimpleNamespace(task="PrepareCoffee", initial_hash="abc", max_steps=1800,
                              instruction="Put the mug in the coffee machine", steps=0,
                              success=False, timed_out=False)
        env.reset = lambda **kwargs: None
        env.save_images = lambda name: {}
        env.remaining = lambda: 1-env.steps
        env.summary = lambda: {}
        env.close = lambda: None
        env.observe = lambda: {}
        def step(action):
            env.steps += 1
        env.step = step
        def action(observation, instruction):
            inputs.append(instruction)
            return []
        policy = SimpleNamespace(metadata={"conditioning": conditioning}, seconds=0.,
                                 calls=0, actions=0, n_action_steps=1, next_action=action,
                                 reset=lambda *args, **kwargs: None)
        config = dict(episode_timeout=1800, split="target", obj_registries=["objaverse"])
        pair = dict(seed=1000, initial_hash=expected_hash, horizon=1800, instruction=env.instruction)
        with tempfile.TemporaryDirectory() as temporary, patch(
                "embodied_agent_harness.evaluation.evaluate_baseline.RoboCasaEnvironment",
                return_value=env):
            row = run_episode(policy, config, env.task, 1000, Path(temporary),
                              Path(temporary)/"snapshot", pair, record_video=False,
                              **({"method":method} if method else {}))
        return row, inputs

    def test_language_contract_uses_the_checkpoint_native_instruction(self):
        row, inputs = self.run_fake("natural_language")
        self.assertEqual(row["status"], "completed")
        self.assertEqual(inputs, ["Put the mug in the coffee machine"])
        row, inputs = self.run_fake("checkpoint_task_label")
        self.assertEqual(inputs, ["PrepareCoffee"])

    def test_scene_mismatch_never_runs_policy_or_becomes_task_failure(self):
        row, inputs = self.run_fake("natural_language", expected_hash="different")
        self.assertEqual(inputs, [])
        self.assertEqual(row["status"], "error")
        self.assertEqual(row["environment_steps"], 0)

    def test_unknown_language_contract_rejects_before_inference(self):
        row, inputs = self.run_fake("unknown")
        self.assertEqual(inputs, [])
        self.assertEqual(row["status"], "error")

    def test_pi05_result_retains_its_method_identity(self):
        row, inputs = self.run_fake("natural_language", method="direct_pi05_human300")
        self.assertEqual(row["status"], "completed")
        self.assertEqual(row["method"], "direct_pi05_human300")
        self.assertEqual(len(inputs), 1)


if __name__ == "__main__":
    unittest.main()

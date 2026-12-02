"""Official LeRobot SmolVLA inference and checkpoint-defined processors."""
import json
from pathlib import Path
import time
import numpy as np
from ..harness.context import result
from .vla_tasks import resolve_task_label


class SmolVLA:
    def __init__(self, checkpoint, backbone, device="cuda"):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.smolvla import processor_smolvla  # registers checkpoint processor
        from lerobot.processor import PolicyProcessorPipeline
        from lerobot.processor.converters import (batch_to_transition, transition_to_batch,
                                                  policy_action_to_transition, transition_to_policy_action)
        self.torch = torch
        self.device = device
        checkpoint, backbone = Path(checkpoint).resolve(), Path(backbone).resolve()
        self.checkpoint = str(checkpoint)
        train = json.loads((checkpoint / "train_config.json").read_text())
        expected = {f"observation.images.{a}": f"observation.images.{b}" for a, b in (
            ("robot0_agentview_left", "camera1"), ("robot0_agentview_right", "camera2"),
            ("robot0_eye_in_hand", "camera3"))}
        if train["rename_map"] != expected:
            raise ValueError("Checkpoint camera mapping does not match the environment")
        config = PreTrainedConfig.from_pretrained(checkpoint)
        if tuple(config.input_features["observation.state"].shape) != (16,):
            raise ValueError("Checkpoint must accept 16-D state")
        if tuple(config.output_features["action"].shape) != (12,):
            raise ValueError("Checkpoint must produce 12-D actions")
        config.device = device
        config.vlm_model_name = str(backbone)
        # The complete checkpoint includes backbone weights. Load its architecture
        # from the existing local cache, then load all checkpoint weights strictly.
        config.load_vlm_weights = False
        self.policy = SmolVLAPolicy.from_pretrained(checkpoint, config=config, strict=True)
        self.policy.to(device).eval()
        self.preprocessor = PolicyProcessorPipeline.from_pretrained(
            checkpoint, config_filename="policy_preprocessor.json", local_files_only=True,
            overrides={"device_processor": {"device": device},
                       "tokenizer_processor": {"tokenizer_name": str(backbone)}},
            to_transition=batch_to_transition, to_output=transition_to_batch)
        self.postprocessor = PolicyProcessorPipeline.from_pretrained(
            checkpoint, config_filename="policy_postprocessor.json", local_files_only=True,
            to_transition=policy_action_to_transition, to_output=transition_to_policy_action)
        self.chunk_size = config.chunk_size
        self.n_action_steps = config.n_action_steps
        self.seconds = 0.0
        self.calls = 0
        self.actions = 0
        self.last_instruction = None

    def reset(self, seed=None, reset_metrics=False):
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()
        self.last_instruction = None
        if seed is not None:
            self.torch.manual_seed(seed)
            if self.torch.cuda.is_available():
                self.torch.cuda.manual_seed_all(seed)
        if reset_metrics:
            self.seconds = 0.0
            self.calls = 0
            self.actions = 0

    def next_action(self, observation, instruction):
        if instruction != self.last_instruction:
            self.policy.reset()
            self.last_instruction = instruction
        batch = {"observation.state": self.torch.from_numpy(observation["state"]), "task": instruction}
        for name, arr in observation["images"].items():
            batch[f"observation.images.{name}"] = self.torch.from_numpy(arr.copy()).permute(2, 0, 1).float() / 255
        is_chunk = self.policy._check_get_actions_condition()
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize()
        started = time.perf_counter()
        with self.torch.inference_mode():
            processed = self.preprocessor(batch)
            normalized = self.policy.select_action(processed)
            action = self.postprocessor(normalized).squeeze(0).detach().cpu().numpy()
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize()
        self.seconds += time.perf_counter() - started
        self.calls += int(is_chunk)
        self.actions += 1
        if action.shape != (12,) or not np.isfinite(action).all():
            raise ValueError("SmolVLA produced an invalid action")
        return action


class VLASkill:
    def __init__(self, environment, policy, context):
        self.environment, self.policy, self.context = environment, policy, context

    def call_vla(self, instruction: str, max_steps: int = 300, until: str = "task_success", task_label: str = ""):
        """Run SmolVLA with a trained task label; log the requested instruction and check until."""
        if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 2000:
            raise ValueError("instruction must be nonempty text of at most 2000 characters")
        if type(max_steps) is not int or not 1 <= max_steps <= 3000:
            raise ValueError("max_steps must be an integer in [1, 3000]")
        conditioning=resolve_task_label(self.environment.task,task_label)
        predicate_before = self.environment.condition(until)
        executed = 0
        before = self.policy.seconds
        for _ in range(min(max_steps, self.environment.remaining())):
            if self.environment.condition(until):
                break
            action = self.policy.next_action(self.environment.observe(), conditioning)
            self.environment.step(action)
            executed += 1
        achieved = self.environment.condition(until)
        return result(achieved, "Predicate reached" if achieved else "VLA step budget ended before predicate",
                      dict(predicate=until, predicate_before=predicate_before,
                           predicate_after=achieved, vla_actions=executed,
                           vla_seconds=self.policy.seconds - before,
                           backend="smolvla", instruction=instruction, model_task_label=conditioning,
                           images=self.environment.save_images("vla")))

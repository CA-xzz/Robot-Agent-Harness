"""Dependency-light client for the isolated official RoboCasa GR00T policy."""
import base64
from collections import deque
import io
import json
import urllib.error
import urllib.request

import numpy as np


CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
TASK_GROUPS = {"PrepareCoffee": "composite_seen", "GetToastedBread": "composite_seen",
               "RecycleBottlesByType": "composite_unseen"}


def encode_observation(observation):
    state = np.asarray(observation["state"], dtype=np.float32)
    if state.shape != (16,) or not np.isfinite(state).all():
        raise ValueError("GR00T requires finite 16-D PandaOmron state")
    arrays = {"state": state}
    for name in CAMERAS:
        value = np.asarray(observation["images"][name])
        if value.shape != (256, 256, 3) or value.dtype != np.uint8:
            raise ValueError(f"Invalid RGB camera {name}: {value.shape}, {value.dtype}")
        arrays[name] = value
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def observation_to_groot(arrays, instruction):
    """Same semantic keys as RoboCasa PandaOmronKeyConverter.map_obs."""
    state = arrays["state"]
    return {
        "state.base_position": state[None, 0:3],
        "state.base_rotation": state[None, 3:7],
        "state.end_effector_position_relative": state[None, 7:10],
        "state.end_effector_rotation_relative": state[None, 10:14],
        "state.gripper_qpos": state[None, 14:16],
        **{f"video.{name}": arrays[name][None] for name in CAMERAS},
        "annotation.human.task_description": [instruction],
    }


def actions_to_native(actions, horizon=16):
    """Reorder official named actions to RUA's robot control-vector ordering."""
    sizes = {"action.base_motion": 4, "action.control_mode": 1,
             "action.end_effector_position": 3, "action.end_effector_rotation": 3,
             "action.gripper_close": 1}
    pieces = {}
    for key, width in sizes.items():
        a = np.asarray(actions[key], dtype=np.float32)
        if a.shape != (horizon, width) or not np.isfinite(a).all():
            raise ValueError(f"Invalid GR00T action {key}: {a.shape}")
        pieces[key] = a
    # This threshold is exactly PandaOmronKeyConverter.map_action's convention.
    mode = np.where(pieces["action.control_mode"] < 0.5, -1.0, 1.0)
    grip = np.where(pieces["action.gripper_close"] < 0.5, -1.0, 1.0)
    return np.concatenate((pieces["action.base_motion"], mode,
                           pieces["action.end_effector_position"],
                           pieces["action.end_effector_rotation"], grip), axis=-1).astype(np.float32)


class GR00TClient:
    def __init__(self, endpoint="http://127.0.0.1:8765", task="PrepareCoffee", timeout=180):
        self.endpoint = endpoint.rstrip("/")
        self.task = task
        self.timeout = timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.metadata = self._request("/metadata")
        if TASK_GROUPS.get(task) != self.metadata["group"]:
            raise ValueError(f"Checkpoint group {self.metadata['group']} does not support {task}")
        if self.metadata["conditioning"] != "natural_language":
            raise ValueError("Unexpected GR00T language contract")
        self.n_action_steps = self.metadata["n_action_steps"]
        self.chunk_size = self.metadata["action_horizon"]
        self.checkpoint = self.metadata["checkpoint"]
        self.seconds = 0.0
        self.calls = 0
        self.actions = 0
        self.queue = deque()
        self.last_instruction = None

    def _request(self, path, payload=None):
        request = urllib.request.Request(self.endpoint + path,
                  data=json.dumps(payload).encode() if payload is not None else None,
                  headers={"Content-Type": "application/json"})
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                body = json.load(response)
        except urllib.error.HTTPError as exc:
            try:
                details = json.load(exc)
            except (ValueError, OSError):
                details = {"error": f"GR00T service returned HTTP {exc.code}"}
            raise RuntimeError(details.get("error", str(exc))) from exc
        if "error" in body:
            raise RuntimeError(body["error"])
        return body

    def reset(self, seed=None, reset_metrics=False):
        self.queue.clear()
        self.last_instruction = None
        self._request("/reset", {"seed": seed})
        if reset_metrics:
            self.seconds, self.calls, self.actions = 0.0, 0, 0

    def next_action(self, observation, instruction):
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("GR00T requires the episode's natural-language instruction")
        if instruction != self.last_instruction:
            self.queue.clear()
            self.last_instruction = instruction
        if not self.queue:
            reply = self._request("/action", {"instruction": instruction,
                       "observation_npz": encode_observation(observation)})
            chunk = np.asarray(reply["actions"], dtype=np.float32)
            if chunk.shape != (self.n_action_steps, 12) or not np.isfinite(chunk).all():
                raise ValueError("Server returned an invalid GR00T action chunk")
            self.queue.extend(chunk)
            self.seconds += float(reply["inference_seconds"])
            self.calls += 1
        self.actions += 1
        return self.queue.popleft().copy()

    def close(self):
        self.queue.clear()

"""RoboCasa OpenPI observation and action adapter with a local HTTP client."""
from collections import deque
import numpy as np

from .groot_client import CAMERAS, GR00TClient, encode_observation


def observation_to_pi05(arrays, instruction, resize):
    state = np.asarray(arrays['state'], dtype=np.float32)
    if state.shape != (16,) or not np.isfinite(state).all():
        raise ValueError('pi0.5 requires finite 16-D PandaOmron state')
    # Official examples/robocasa/main.py: EEF position/quaternion, base pose, grip.
    return {
        'observation/state': np.concatenate((state[7:14], state[:7], state[14:16])),
        'observation/image': resize(arrays[CAMERAS[0]], 224, 224),
        'observation/right_image': resize(arrays[CAMERAS[1]], 224, 224),
        'observation/wrist_image': resize(arrays[CAMERAS[2]], 224, 224),
        'prompt': instruction,
    }


def actions_to_native(actions):
    a = np.asarray(actions, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != 12 or not np.isfinite(a).all():
        raise ValueError('Invalid pi0.5 action chunk')
    # convert_action followed by PandaOmronKeyConverter.map_action.
    mode = np.where(a[:, 11:12] < 0.5, -1., 1.)
    grip = np.where(a[:, 6:7] < 0.5, -1., 1.)
    return np.concatenate((a[:, 7:11], mode, a[:, :6], grip), axis=-1).astype(np.float32)


class Pi05Client(GR00TClient):
    """Reuse the existing localhost transport; enforce the pi0.5 contract."""
    def __init__(self, endpoint='http://127.0.0.1:8766', task='PrepareCoffee', timeout=300):
        import urllib.request
        self.endpoint, self.task, self.timeout = endpoint.rstrip('/'), task, timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.metadata = self._request('/metadata')
        if task not in self.metadata['supported_tasks'] or self.metadata['model'] != 'pi0.5':
            raise ValueError('pi0.5 checkpoint does not support this task')
        if self.metadata['conditioning'] != 'natural_language':
            raise ValueError('Unexpected pi0.5 language contract')
        self.n_action_steps = self.metadata['n_action_steps']
        self.chunk_size = self.metadata['action_horizon']
        self.checkpoint = self.metadata['checkpoint']
        self.seconds, self.calls, self.actions = 0., 0, 0
        self.queue = deque()
        self.last_instruction = None

    def next_action(self, observation, instruction):
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError('pi0.5 requires the original task instruction')
        if instruction != self.last_instruction:
            self.queue.clear()
            self.last_instruction = instruction
        if not self.queue:
            reply = self._request('/action', {'instruction':instruction,
                                  'observation_npz':encode_observation(observation)})
            actions = np.asarray(reply['actions'], dtype=np.float32)
            if actions.shape != (self.n_action_steps,12) or not np.isfinite(actions).all():
                raise ValueError('Server returned invalid pi0.5 actions')
            self.queue.extend(actions)
            self.seconds += float(reply['inference_seconds'])
            self.calls += 1
        self.actions += 1
        return self.queue.popleft().copy()

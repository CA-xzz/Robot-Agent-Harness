from types import SimpleNamespace

import numpy as np
import pytest

from embodied_agent_harness.skills.robot_skills import RobotSkills


@pytest.mark.parametrize('landed', [True, False])
def test_lost_contact_at_final_pose_checks_placement_before_withdrawal(landed):
    env = SimpleNamespace(env=SimpleNamespace(objects={'cup': object(), 'bin': SimpleNamespace(size=np.ones(3))}),
                          fixtures={}, steps=0, in_bin=False, held=True,
                          raw={'robot0_base_pos': np.zeros(3)},
                          position=lambda name: np.ones(3), remaining=lambda: 1000,
                          idle_action=lambda: np.zeros(12))
    env.condition = lambda condition: env.in_bin
    env.grasped = lambda name: env.held
    commands = []

    def step(action):
        env.steps += 1
        commands.append(action.copy())

    env.step = step
    skill = RobotSkills(env, SimpleNamespace(context=None))
    skill._pose = lambda: (np.ones(3), np.eye(3))
    grips = []

    def servo(*args, **kwargs):
        grips.append(kwargs.get('gripper'))
        if len(grips) == 2:
            env.held, env.in_bin = False, landed
            return dict(ok=False, message='Lost held object during Cartesian motion', data={})
        return dict(ok=True, message='', data={})

    skill._servo = servo
    outcome = skill.place('cup', 'bin', max_steps=200)
    assert outcome['ok'] is landed
    if landed:
        assert grips == [None, None, -1]
        assert commands[0][11] == -1
        assert outcome['data']['predicate_satisfied']
    else:
        assert outcome['message'] == 'Lost held object during Cartesian motion'
        assert grips == [None, None]
        assert not commands

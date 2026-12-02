from types import SimpleNamespace

import numpy as np

from embodied_agent_harness.skills import grasp_geometry, kinematics


def environment():
    robot = SimpleNamespace(eef_site_id={'right': 0})
    data = SimpleNamespace(site_xpos=np.zeros((1, 3)))
    return SimpleNamespace(env=SimpleNamespace(robots=[robot], sim=SimpleNamespace(data=data)))


def candidate(x, width=.04):
    position = np.array([x, 0., 1.])
    return dict(position=position, rotation=np.eye(3), approach=position + [0., 0., .12],
                entry_axis=np.array([0., 0., -1.]), side=False, width=width, gravity_moment=0.)


def test_expansion_stops_at_deadline_set_before_first_stage(monkeypatch):
    elapsed = [0.]
    stages = []
    attempted = []

    def generate(env, name, angled, features, deadline):
        stages.append((angled, features))
        return [candidate(1.), candidate(2.)] if angled else [candidate(1.)]

    def unreachable(env, position, rotation):
        attempted.append(position[0])
        elapsed[0] += 150.
        return dict(position_error=1., orientation_error=0., joint_margin=.3)

    monkeypatch.setattr(grasp_geometry.time, 'monotonic', lambda: elapsed[0])
    monkeypatch.setattr(grasp_geometry, 'candidates', generate)
    monkeypatch.setattr(grasp_geometry, 'preshape_width', lambda env, width: width)
    monkeypatch.setattr(kinematics, 'pose_ik', unreachable)
    result = grasp_geometry.plan_grasp(environment(), 'cup')

    assert stages == [(False, False), (True, False)]
    assert attempted == [1., 1.]
    assert result['search_limited']
    assert result['evaluated_candidates'] == 2
    assert result['candidates'] == 3


def test_feature_expansion_checks_only_new_poses_and_widths(monkeypatch):
    checks = []

    def generate(env, name, angled, features, deadline):
        options = [candidate(1.)]
        if features:
            options.extend([candidate(1., .05), candidate(2.)])
        return options

    def reachable(env, position, rotation):
        return dict(position_error=0., orientation_error=0., joint_margin=.3,
                    joints=position)

    def collision(env, joints, *args, gripper_width):
        if joints[0] == 1.:
            checks.append((joints[0], gripper_width))
            return [['wrist', 'counter']]
        return []

    monkeypatch.setattr(grasp_geometry, 'candidates', generate)
    monkeypatch.setattr(grasp_geometry, 'preshape_width', lambda env, width: width)
    monkeypatch.setattr(kinematics, 'pose_ik', reachable)
    monkeypatch.setattr(grasp_geometry, 'collision_pairs', collision)
    result = grasp_geometry.plan_grasp(environment(), 'cup')

    assert result['ok']
    assert result['position'][0] == 2.
    assert checks == [(1., None), (1., .04), (1., .05)]
    assert result['candidates'] == result['evaluated_candidates'] == 4
    assert result['extraction_candidates'] == 1

from types import SimpleNamespace
import numpy as np
from embodied_agent_harness.skills.robot_skills import RobotSkills


def hold(slip):
    env = SimpleNamespace(steps=0, env=SimpleNamespace(control_freq=20))
    env.remaining = lambda: 1000-env.steps
    env.grasped = lambda name: True
    env.position = lambda name: np.array([slip(env.steps / 20), 0., 1.1])
    env.idle_action = lambda: np.zeros(12)
    def step(action):
        assert action[4] == 1 and action[11] == 1
        env.steps += 1
    env.step = step
    skills = RobotSkills(env, None)
    skills._pose = lambda: (np.array([0., 0., 1.2]), np.eye(3))
    return skills._verify_lift('object', 1., 180), env.steps


def test_settling_waits_for_original_velocity_threshold():
    result, steps = hold(lambda t: .008*np.exp(-t/2))
    assert result['ok'] and 60 < steps <= 180
    assert result['data']['drift_speed'] < .0005


def test_persistent_slip_still_fails_within_budget():
    result, steps = hold(lambda t: .001*t)
    assert not result['ok'] and steps == 180
    assert result['data']['drift_speed'] > .0005


def pivoting_hold(slip_speed):
    contact_point = np.array([0., 0., 1.1])
    local_anchor = np.array([.04, 0., 0.])
    data = SimpleNamespace(body_xmat=np.eye(3).reshape(1, 9), ncon=2,
        contact=[SimpleNamespace(geom1=i, geom2=2, pos=contact_point.copy()) for i in (0, 1)])
    names = ['gripper0_finger1_collision', 'gripper0_finger2_collision', 'object_geom']
    sim = SimpleNamespace(data=data, model=SimpleNamespace(geom_id2name=lambda i: names[i]))
    env = SimpleNamespace(steps=0, env=SimpleNamespace(control_freq=20, sim=sim,
        objects={'object': SimpleNamespace(contact_geoms=['object_geom'])}, obj_body_id={'object': 0}))
    env.remaining = lambda: 1000-env.steps
    env.grasped = lambda name: True
    env.position = lambda name: (contact_point-data.body_xmat[0].reshape(3, 3)@local_anchor
                                 + np.array([0., slip_speed*env.steps/20, 0.]))
    env.idle_action = lambda: np.zeros(12)
    def step(action):
        env.steps += 1
        angle = .04*env.steps/20
        c, s = np.cos(angle), np.sin(angle)
        data.body_xmat[0] = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]).ravel()
    env.step = step
    skills = RobotSkills(env, None)
    skills._pose = lambda: (np.array([0., 0., 1.2]), np.eye(3))
    return skills._verify_lift('object', 1., 180)


def test_rotation_about_fixed_contact_is_not_translational_slip():
    result = pivoting_hold(0.)
    assert result['ok']
    assert result['data']['object_origin_speed'] > .0005
    assert result['data']['drift_speed'] < 1e-8


def test_contact_anchor_still_detects_translation_during_rotation():
    result = pivoting_hold(.001)
    assert not result['ok']
    assert result['data']['drift_speed'] > .0005

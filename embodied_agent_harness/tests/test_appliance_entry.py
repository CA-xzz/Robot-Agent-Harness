from types import SimpleNamespace

import numpy as np
import pytest

from embodied_agent_harness.skills import grasp_geometry, kinematics
from embodied_agent_harness.skills.placement import reachable_placement_approach
from embodied_agent_harness.skills.robot_skills import RobotSkills


def test_entry_height_respects_collision_halfway_through_insertion(monkeypatch):
    model_data = SimpleNamespace(site_xpos=np.zeros((1, 3)), body_xmat=np.eye(3).reshape(1, 9))
    robot = SimpleNamespace(eef_site_id={'right': 0})
    offset = np.array([.02, 0., .015])
    env = SimpleNamespace(env=SimpleNamespace(sim=SimpleNamespace(data=model_data),
                          robots=[robot], obj_body_id={'cup': 0}), position=lambda name: offset)
    contacts = []

    def ik(env, point, rotation):
        return dict(joints=point, position_error=0., orientation_error=0., joint_margin=.2)

    def collisions(env, joints, *, object_pose, **kwargs):
        np.testing.assert_allclose(object_pose[0], joints + offset)
        if np.isclose(joints[0], .04) and joints[2] > .0125:
            contacts.append(joints.copy())
            return [['machine', 'cup']]
        return []

    monkeypatch.setattr(kinematics, 'pose_ik', ik)
    monkeypatch.setattr(grasp_geometry, 'collision_pairs', collisions)
    final = np.array([.12, 0., 0.])
    entry = reachable_placement_approach(env, 'cup', final, np.eye(3), -final)
    np.testing.assert_allclose(entry, [0., 0., .018])
    assert len(contacts) == 1
    np.testing.assert_array_equal(final, [.12, 0., 0.])


@pytest.mark.parametrize('held, expected', [(True, [.032, .008, -.08]), (False, [.08, .08, -.08])])
def test_servo_translation_limit_for_loaded_and_unloaded_motion(held, expected):
    controller = SimpleNamespace(input_ref_frame='world', goal_pos=np.zeros(3), goal_ori=np.eye(3),
                                 output_max=np.full(6, .05), joint_pos=np.zeros(7))
    model = SimpleNamespace(njnt=1, joint_id2name=lambda j: 'joint_torso_height',
                            jnt_qposadr=[0], jnt_range=[[-1., 1.]])
    data = SimpleNamespace(qpos=[0.], body_xmat=np.eye(3).reshape(1, 9))
    robot = SimpleNamespace(composite_controller=SimpleNamespace(part_controllers={'right': controller}))
    sim_env = SimpleNamespace(sim=SimpleNamespace(model=model, data=data), robots=[robot],
                              objects={'cup': object()}, obj_body_id={'cup': 0})
    env = SimpleNamespace(env=sim_env, steps=0, raw={'robot0_base_pos': np.zeros(3)},
                          last_gripper=1., remaining=lambda: 10, summary=lambda: {},
                          idle_action=lambda: np.zeros(12), grasped=lambda name: held,
                          position=lambda name: np.zeros(3))
    actions = []

    def step(action):
        actions.append(action.copy())
        env.steps += 1

    env.step = step
    skills = RobotSkills(env, SimpleNamespace(policy=SimpleNamespace(reset=lambda: None)))
    skills._pose = lambda: (np.zeros(3), np.eye(3))
    target = np.array([.2, .05, -.5])
    skills._servo(target, np.eye(3), max_steps=2, adjust_torso=False, linear_step=.08,
                  held_pose=('cup', target, np.eye(3)) if held else None)
    np.testing.assert_allclose(actions[-1][5:8], expected)
    np.testing.assert_allclose(actions[-1][8:11], np.zeros(3))

from types import SimpleNamespace

import numpy as np
import pytest

from embodied_agent_harness.skills import grasp_geometry, kinematics
from embodied_agent_harness.skills.placement import appliance_landing_goal
from embodied_agent_harness.skills.robot_skills import RobotSkills


@pytest.mark.parametrize("blocked", ["none", "halfway", "end", "joint_limit"])
def test_landing_checks_the_held_object_and_arm_at_both_heights(monkeypatch, blocked):
    obj = SimpleNamespace(size=np.array([.08, .08, .10]), bottom_offset=np.array([0., 0., -.05]),
                          top_offset=np.array([0., 0., .05]))
    body = np.eye(3).reshape(1, 9)
    hand = np.array([[.17, .29, 1.08]])
    data = SimpleNamespace(body_xmat=body.copy(), site_xmat=body.copy(), site_xpos=hand.copy())
    env = SimpleNamespace(env=SimpleNamespace(objects={"cup": obj}, obj_body_id={"cup": 0},
                                              sim=SimpleNamespace(data=data),
                                              robots=[SimpleNamespace(eef_site_id={"right": 0})]),
                          position=lambda name: np.array([.2, .3, 1.07]))
    checks = []

    def ik(env, position, rotation):
        return dict(position_error=0., orientation_error=0., joint_margin=.01 if blocked == "joint_limit" else .2,
                    joints=position)

    def contacts(env, wrist, *, ignore_object, gripper_open, object_pose):
        assert ignore_object == "cup" and gripper_open is None
        np.testing.assert_allclose(object_pose[0] - wrist, [.03, .01, -.01])
        np.testing.assert_array_equal(object_pose[1], np.eye(3))
        checks.append(wrist.copy())
        if (blocked == "halfway" and len(checks) == 1) or (blocked == "end" and len(checks) == 2):
            return [["finger", "tray"]]
        return []

    monkeypatch.setattr(kinematics, "pose_ik", ik)
    monkeypatch.setattr(grasp_geometry, "collision_pairs", contacts)
    result = appliance_landing_goal(env, "cup", [0., 0., 1.])
    if blocked == "none":
        np.testing.assert_allclose([point[2] for point in checks], [1.0715, 1.063])
        np.testing.assert_allclose(result[1], [.2, .3, 1.053])
    else:
        assert result is None
    np.testing.assert_array_equal(data.site_xpos, hand)
    assert appliance_landing_goal(env, "cup", [0., 0., 1.018]) is None
    assert appliance_landing_goal(env, "cup", [0., 0., .90]) is None


@pytest.mark.parametrize("inside, expected_motions", [(True, 4), (False, 3)])
def test_pressed_button_withdraws_past_the_loaded_cup(monkeypatch, inside, expected_motions):
    from robocasa.utils import object_utils
    from embodied_agent_harness.skills import contact_geometry

    fixture = SimpleNamespace(_start_button_names=["button"], naming_prefix="fx_",
                              check_receptacle_placement_for_pouring=lambda env, name: inside)
    model = SimpleNamespace(geom_name2id=lambda name: 0, geom_size=np.array([[.001, .02, .02]]))
    data = SimpleNamespace(geom_xpos=np.array([[.8, 0., 1.]]), geom_xmat=np.eye(3).reshape(1, 9))
    sim_env = SimpleNamespace(sim=SimpleNamespace(model=model, data=data), objects={"cup": object()})
    cup = np.array([.7, 0., .9])
    env = SimpleNamespace(env=sim_env, steps=0, raw={"robot0_base_pos": np.zeros(3)}, fixtures={"fx": fixture},
                          position=lambda name: cup, grasped=lambda name: False, remaining=lambda: 300,
                          condition=lambda condition: True if condition == "on:fx" else inside)
    hand = [np.array([.45, 0., 1.])]
    skill = RobotSkills(env, SimpleNamespace(context=None))
    skill._pose = lambda: (hand[0].copy(), np.eye(3))
    plan = dict(goal=data.geom_xpos[0], approach=np.array([.74, 0., 1.]), direction=np.array([1., 0., 0.]),
                rotation=np.eye(3))
    monkeypatch.setattr(contact_geometry, "button_press_plan", lambda env, gids: plan)
    monkeypatch.setattr(kinematics, "pose_ik", lambda env, pos, rot: {"joint_path": [{"position": pos, "rotation": rot}]})
    monkeypatch.setattr(object_utils, "gripper_obj_far", lambda env, name: np.linalg.norm(hand[0] - cup) > .25)
    motions = []

    def servo(position, rotation, steps, **kwargs):
        motions.append(position.copy())
        env.steps += 1
        hand[0] = position.copy()
        return dict(ok=True, data={})

    skill._servo = servo
    outcome = skill.press("fx", max_steps=100)
    assert outcome["ok"]
    assert len(motions) == expected_motions
    if inside:
        assert np.linalg.norm(hand[0] - cup) == pytest.approx(.28)

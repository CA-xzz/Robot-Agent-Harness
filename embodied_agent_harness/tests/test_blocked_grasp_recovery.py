from types import SimpleNamespace

import numpy as np
import pytest

from embodied_agent_harness.skills import grasp_geometry
from embodied_agent_harness.skills.robot_skills import RobotSkills


@pytest.mark.parametrize("home_blocked,current_blocked,expected", [
    (True, False, "plan"), (True, True, "obstructed"), (False, False, "recover"),
])
def test_grasp_uses_clear_start_when_nominal_posture_is_blocked(monkeypatch, home_blocked, current_blocked, expected):
    initial = np.zeros(7)
    current = np.ones(7)
    arm = SimpleNamespace(initial_joint=initial, joint_pos=current)
    robot = SimpleNamespace(composite_controller=SimpleNamespace(part_controllers={"right": arm}))
    obj = SimpleNamespace(bottom_offset=np.zeros(3), top_offset=np.array([0., 0., .08]))
    sim = SimpleNamespace(data=SimpleNamespace(body_xmat=np.eye(3).reshape(1, 9)))
    scene = SimpleNamespace(robots=[robot], objects={"cup": obj}, obj_body_id={"cup": 0},
                            sim=sim, get_obj_lang=lambda name: "cup")
    env = SimpleNamespace(env=scene, steps=0, fixtures={}, grasped=lambda name: False,
                          position=lambda name: np.array([.5, .1, .95]))
    skills = RobotSkills(env, None)
    calls = []
    pair = [["door", "robot0_link5_collision"]]

    def contacts(env, joints, gripper_open=True):
        if np.array_equal(joints, initial):
            return pair if home_blocked else []
        assert gripper_open is None
        return pair if current_blocked else []

    def plan(*args, **kwargs):
        calls.append("plan")
        return {"ok": False, "candidates": 0}

    def recover(**kwargs):
        calls.append("recover")
        return {"ok": False, "message": "unreachable"}

    monkeypatch.setattr(grasp_geometry, "collision_pairs", contacts)
    monkeypatch.setattr(grasp_geometry, "plan_grasp", plan)
    monkeypatch.setattr(skills, "recover", recover)
    result = skills.grasp("cup", max_steps=300)
    if expected == "obstructed":
        assert result["data"]["reason"] == "arm_obstructed"
        assert result["data"]["recovery_contacts"] == pair
        assert not calls
    else:
        assert calls == [expected]

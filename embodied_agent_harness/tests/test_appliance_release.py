from types import SimpleNamespace

import numpy as np
import pytest

from embodied_agent_harness.skills.placement import near_appliance_release


@pytest.mark.parametrize(("offset", "tray_height", "angle", "aligned", "ready"), [
    ([.001, .005, -.003], 1., .007, True, True),
    ([.014, 0., 0.], 1., .007, True, False),
    ([0., 0., .009], 1., .007, True, False),
    ([0., 0., 0.], .95, .007, True, False),
    ([0., 0., 0.], 1., .04, True, False),
    ([0., 0., 0.], 1., .007, False, False),
])
def test_release_requires_close_pose_tray_and_fixture_alignment(offset, tray_height, angle, aligned, ready):
    obj = SimpleNamespace(size=np.array([.08, .08, .10]), bottom_offset=np.array([0., 0., -.05]),
                          top_offset=np.array([0., 0., .05]))
    target = np.array([.2, .3, 1.053])
    env = SimpleNamespace(env=SimpleNamespace(objects={"cup": obj}, obj_body_id={"cup": 0},
                                              sim=SimpleNamespace(data=SimpleNamespace(body_xmat=np.eye(3).reshape(1, 9)))),
                          position=lambda name: target + offset)
    tray = SimpleNamespace(check_receptacle_placement_for_pouring=lambda env, name: aligned)
    assert bool(near_appliance_release(env, "cup", tray, [0., 0., tray_height], target, angle)) is ready

from types import SimpleNamespace

import numpy as np
import pytest

from embodied_agent_harness.skills import grasp_geometry, kinematics
from embodied_agent_harness.skills.placement import reachable_placement_approach


@pytest.mark.parametrize('side_open', [True, False])
def test_entry_with_no_frontal_standoff_checks_an_oblique_path_for_the_load(monkeypatch, side_open):
    start = np.array([.12, -.30, .25])
    final = np.array([.50, 0., 0.])
    offset = np.array([0., 0., .02])
    data = SimpleNamespace(site_xpos=np.array([start]), body_xmat=np.eye(3).reshape(1, 9))
    env = SimpleNamespace(env=SimpleNamespace(sim=SimpleNamespace(data=data),
                          robots=[SimpleNamespace(eef_site_id={'right': 0})], obj_body_id={'cup': 0},
                          objects={'cup': SimpleNamespace(size=np.array([.08, .08, .1]))}),
                          position=lambda name: start + offset)
    visited = []

    def ik(env, point, rotation):
        return dict(joints=point, position_error=0., orientation_error=0., joint_margin=.2)

    def collisions(env, point, *, object_pose, **kwargs):
        np.testing.assert_allclose(object_pose[0], point + offset)
        visited.append(point.copy())
        blocked = point[0] <= .41 and (abs(point[1]) < .02 or not side_open)
        return [['housing', 'cup']] if blocked else []

    monkeypatch.setattr(kinematics, 'pose_ik', ik)
    monkeypatch.setattr(grasp_geometry, 'collision_pairs', collisions)
    entry = reachable_placement_approach(env, 'cup', final, np.eye(3), np.array([-.2, 0., 0.]),
                                         front=np.array([-1., 0., 0.]))
    if side_open:
        assert abs(entry[1]) >= .04
        assert entry[0] < .41 and entry[2] > final[2]
        assert any(p[0] < entry[0] and p[2] > entry[2] for p in visited)
    else:
        assert entry is None

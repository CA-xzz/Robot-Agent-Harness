"""Reject a side-entry pose at a joint stop before commanding the arm."""
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from embodied_agent_harness.skills.grasp_geometry import plan_grasp


def fixture():
    environment = SimpleNamespace(env=SimpleNamespace(
        robots=[SimpleNamespace(eef_site_id={'right': 0})],
        sim=SimpleNamespace(data=SimpleNamespace(site_xpos=np.array([[.2, 0., 1.]])))))
    pose = dict(position=np.array([.6, 0., 1.]), rotation=np.eye(3),
                approach=np.array([.54, 0., 1.1]), entry_axis=np.array([1., 0., 0.]),
                width=.03, side=True, gravity_moment=0.)
    return environment, pose


def test_rejects_joint_limited_entry_even_when_grasp_is_reachable():
    environment, pose = fixture()

    def ik(env, position, rotation):
        margin = .005 if position[0] < .5 else .2
        return dict(position_error=0., orientation_error=0., joint_margin=margin, joints=[0.] * 7)

    with patch('embodied_agent_harness.skills.grasp_geometry.preshape_width', return_value=.044), \
         patch('embodied_agent_harness.skills.grasp_geometry.candidates', return_value=[pose]), \
         patch('embodied_agent_harness.skills.kinematics.pose_ik', side_effect=ik), \
         patch('embodied_agent_harness.skills.grasp_geometry.collision_pairs', return_value=[]):
        response = plan_grasp(environment, 'object', expanded=True)
    assert not response['ok']


def test_shorter_entry_can_avoid_the_joint_stop():
    environment, pose = fixture()

    def ik(env, position, rotation):
        margin = .005 if position[0] < .4 else .3
        return dict(position_error=0., orientation_error=0., joint_margin=margin, joints=[0.] * 7)

    with patch('embodied_agent_harness.skills.grasp_geometry.preshape_width', return_value=.044), \
         patch('embodied_agent_harness.skills.grasp_geometry.candidates', return_value=[pose]), \
         patch('embodied_agent_harness.skills.kinematics.pose_ik', side_effect=ik), \
         patch('embodied_agent_harness.skills.grasp_geometry.collision_pairs', return_value=[]):
        response = plan_grasp(environment, 'object', expanded=True)
    assert response['ok']
    assert response['withdrawal_distance'] == .18
    np.testing.assert_allclose(response['preapproach'], [.42, 0., 1.1])

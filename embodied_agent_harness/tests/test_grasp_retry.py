from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from embodied_agent_harness.skills.grasp_geometry import rejected_pose
from embodied_agent_harness.skills.robot_skills import RobotSkills


def test_rejected_pinch_follows_the_object_when_relocated():
    local_position=np.array([.02,0.,.04])
    local_rotation=Rotation.from_euler('y',.4).as_matrix()
    rejected=[dict(position=local_position,rotation=local_rotation)]
    origin=np.array([3.,-2.,1.])
    orientation=Rotation.from_euler('xyz',[.2,.4,.8]).as_matrix()
    assert rejected_pose(origin+orientation@local_position,orientation@local_rotation,
                         origin,orientation,rejected)
    assert not rejected_pose(origin+orientation@(local_position+[.02,0.,0.]),
                             orientation@local_rotation,origin,orientation,rejected)
    assert not rejected_pose(origin+orientation@local_position,
                             orientation@local_rotation@np.diag([-1.,-1.,1.]),origin,orientation,rejected)


def test_failed_grasp_is_rejected_once_and_memory_is_episode_local():
    skills=RobotSkills(None,SimpleNamespace(context=None))
    pose=dict(position=[0.,0.,0.],rotation=np.eye(3).tolist(),key=(0,))
    skills._last_grasp_plans['object']=pose
    for _ in range(2):
        skills._record_grasp_outcome('object',dict(ok=False,message='No stable lift'))
    assert skills._rejected_grasps=={'object':[pose]}
    assert RobotSkills(None,None)._rejected_grasps=={}


def test_motion_budget_failure_does_not_reject_a_pinch():
    skills=RobotSkills(None,None)
    skills._last_grasp_plans['object']=dict(key=(0,))
    skills._record_grasp_outcome('object',dict(ok=False,message='Cartesian target not reached'))
    assert not skills._rejected_grasps

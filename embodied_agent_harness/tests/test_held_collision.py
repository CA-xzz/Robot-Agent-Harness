"""Check the transported object's geometry without changing live simulator state."""
from types import SimpleNamespace
import mujoco
import numpy as np
from embodied_agent_harness.skills.grasp_geometry import collision_pairs


def test_held_object_fixture_collision_is_checked_at_proposed_pose():
    arms=''.join(f'<body pos="{10+i*2} 0 1"><joint name="robot0_joint{i}" type="hinge"/><geom type="sphere" size=".05" mass="1"/></body>' for i in range(1,8))
    model=mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>{arms}
      <geom name="fixture" type="box" pos="0 0 1" size=".1 .1 .1"/>
      <body pos="0 0 2"><freejoint name="obj_joint"/><geom name="obj_geom" type="sphere" size=".04" mass=".2"/></body>
      </worldbody></mujoco>''')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    env=SimpleNamespace(env=SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(_model=model),data=data),
        objects={'obj':SimpleNamespace(joints=['obj_joint'],contact_geoms=['obj_geom'])}))
    original=data.qpos.copy()
    assert collision_pairs(env,np.zeros(7),ignore_object='obj',gripper_open=None)==[]
    blocked=collision_pairs(env,np.zeros(7),ignore_object='obj',gripper_open=None,
                            object_pose=(np.array([0.,0.,1.]),np.eye(3)))
    assert any(set(pair)=={'fixture','obj_geom'} for pair in blocked)
    assert collision_pairs(env,np.zeros(7),ignore_object='obj',gripper_open=None,
                            object_pose=(np.array([0.,0.,1.3]),np.eye(3)))==[]
    np.testing.assert_array_equal(data.qpos,original)

from itertools import product
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from embodied_agent_harness.skills.contact_geometry import closed_finger_vertices, finger_contact_offset


def test_leading_face_keeps_lateral_offset_for_oblique_wrist():
    corners = np.array(list(product((-.005, .005), repeat=3)))
    fingers = [corners + [.03, .014, .01], corners + [-.02, .014, .01]]
    hand = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    np.testing.assert_allclose(finger_contact_offset(fingers, hand, np.array([0., 1., 0.])),
                               hand @ [.035, .014, .01])


def test_finger_measurement_closes_scratch_joints_and_preserves_live_pose():
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody><body><site name="eef" pos="0 0 0"/>
          <body pos=".01 0 0"><joint name="finger_joint" type="slide" axis="1 0 0"/>
          <geom name="finger" type="box" size=".008 .005 .02"/></body>
        </body></worldbody></mujoco>""")
    data = mujoco.MjData(model)
    data.qpos[0] = .04
    mujoco.mj_forward(model, data)
    sim = SimpleNamespace(model=SimpleNamespace(_model=model, geom_name2id=lambda name: model.geom(name).id),
                          data=data)
    gripper = SimpleNamespace(joints=["finger_joint"], contact_geoms=["finger"])
    robot = SimpleNamespace(eef_site_id={"right": 0}, gripper={"right": gripper})
    env = SimpleNamespace(env=SimpleNamespace(sim=sim, robots=[robot]))
    clouds = closed_finger_vertices(env)
    np.testing.assert_allclose(finger_contact_offset(clouds, np.eye(3), np.array([1., 0., 0.])), [.018, 0., 0.])
    np.testing.assert_array_equal(data.qpos, [.04])
    np.testing.assert_allclose(data.geom_xpos[0], [.05, 0., 0.])

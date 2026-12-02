from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from embodied_agent_harness.skills.placement import appliance_support_point


@pytest.mark.parametrize("tray_height", [.993, 1.007])
def test_tray_surface_can_be_above_or_below_the_marker(tray_height):
    scene = f"""
      <mujoco><worldbody>
        <site name="machine_receptacle_place_site" pos=".1 -.2 1"/>
        <geom name="tray" type="box" size=".1 .1 .01" pos=".1 -.2 {tray_height-.01}"/>
        <geom name="dispenser" type="box" size=".1 .1 .02" pos=".1 -.2 1.12"/>
        <geom name="decor" type="box" size=".1 .1 .002" pos=".1 -.2 1.015"
              contype="0" conaffinity="0"/>
        <geom name="other_object" type="box" size=".1 .1 .001" pos=".1 -.2 1.02"/>
      </worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(scene)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    sim = SimpleNamespace(model=SimpleNamespace(
        site_name2id=lambda name: model.site(name).id,
        geom_name2id=lambda name: model.geom(name).id,
        geom_type=model.geom_type, geom_size=model.geom_size,
        geom_contype=model.geom_contype, geom_conaffinity=model.geom_conaffinity),
        data=data)
    env = SimpleNamespace(env=SimpleNamespace(sim=sim))
    fixture = SimpleNamespace(naming_prefix="machine_", contact_geoms=["tray", "dispenser", "decor"])
    np.testing.assert_allclose(appliance_support_point(env, fixture), [.1, -.2, tray_height])
    fixture.contact_geoms = ["dispenser"]
    np.testing.assert_allclose(appliance_support_point(env, fixture), [.1, -.2, 1.])
    np.testing.assert_allclose(data.site_xpos[0], [.1, -.2, 1.])

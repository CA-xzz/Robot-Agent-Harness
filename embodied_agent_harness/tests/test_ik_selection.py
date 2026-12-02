import numpy as np
from embodied_agent_harness.skills.kinematics import ik_rank


def test_micrometre_precision_does_not_outweigh_a_joint_stop():
    clear=dict(position_error=1.35e-6,orientation_error=4.81e-6,joint_margin=.18,joints=[.3]*7)
    limited=dict(position_error=.71e-6,orientation_error=7.15e-6,joint_margin=.021,joints=[.1]*7)
    assert ik_rank(clear,np.zeros(7))<ik_rank(limited,np.zeros(7))


def test_clearance_does_not_hide_an_inaccurate_solution():
    inaccurate=dict(position_error=.04,orientation_error=.2,joint_margin=.3,joints=[0.]*7)
    accurate=dict(position_error=.001,orientation_error=.001,joint_margin=.1,joints=[.5]*7)
    assert ik_rank(accurate,np.zeros(7))<ik_rank(inaccurate,np.zeros(7))

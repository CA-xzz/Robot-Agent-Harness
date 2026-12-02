"""Select button contact poses using the closed fingers' collision geometry."""
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from .grasp_geometry import collision_pairs
from .kinematics import pose_ik


def closed_finger_vertices(environment):
    """Measure each finger in the hand frame with a closed grasp in scratch data."""
    import mujoco

    env = environment.env
    robot = env.robots[0]
    model = env.sim.model._model
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = env.sim.data.qpos
    for name in robot.gripper["right"].joints:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        scratch.qpos[model.jnt_qposadr[jid]] = 0.
    mujoco.mj_kinematics(model, scratch)
    site = robot.eef_site_id["right"]
    hand = scratch.site_xmat[site].reshape(3, 3)
    result = []
    for name in robot.gripper["right"].contact_geoms:
        if "finger" not in name:
            continue
        gid = env.sim.model.geom_name2id(name)
        if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[gid]
            start = model.mesh_vertadr[mid]
            vertices = model.mesh_vert[start:start + model.mesh_vertnum[mid]]
        elif model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
            vertices = np.array(list(product((-1, 1), repeat=3))) * model.geom_size[gid]
        else:
            continue
        world = vertices @ scratch.geom_xmat[gid].reshape(3, 3).T + scratch.geom_xpos[gid]
        result.append((world - scratch.site_xpos[site]) @ hand)
    return result


def finger_contact_offset(fingers, rotation, direction):
    """Find the centre of the leading finger face along the press direction."""
    projection = [cloud @ (rotation.T @ direction) for cloud in fingers]
    index = np.argmax([distances.max() for distances in projection])
    distances = projection[index]
    face = fingers[index][distances >= distances.max() - .0005]
    return rotation @ face.mean(axis=0)


def button_press_plan(environment, geoms):
    sim = environment.env.sim
    robot = environment.env.robots[0]
    hand = sim.data.site_xmat[robot.eef_site_id["right"]].reshape(3, 3)
    current = robot.composite_controller.part_controllers["right"].joint_pos.copy()
    fingers = closed_finger_vertices(environment)
    if not fingers:
        return None
    options = []

    def checked_pose(point, rotation, allowed=()):
        plan = pose_ik(environment, point, rotation)
        if plan["position_error"] > .008 or plan["orientation_error"] > .08 or plan["joint_margin"] < .03:
            return None
        if collision_pairs(environment, plan["joints"], gripper_open=False, allow_geoms=allowed):
            return None
        return plan

    for gid in geoms:
        point = sim.data.geom_xpos[gid].copy()
        normal = sim.data.geom_xmat[gid].reshape(3, 3)[:, np.argmin(sim.model.geom_size[gid])].copy()
        normal *= 1 if np.dot(normal, np.asarray(environment.raw["robot0_base_pos"]) - point) > 0 else -1
        direction = -normal
        horizontal = np.cross(direction, [0., 0., 1.])
        if np.linalg.norm(horizontal) < .1:
            horizontal = np.cross(direction, [0., 1., 0.])
        horizontal /= np.linalg.norm(horizontal)
        vertical = np.cross(direction, horizontal)
        name = sim.model.geom_id2name(gid)
        rotations = [hand]
        for angle in (-.4, .4, -.8, .8):
            for tangent in (horizontal, vertical):
                rotations.append(Rotation.from_rotvec(tangent * angle).as_matrix() @ hand)
        for slope in (1., 0., -.5):
            axis = direction + vertical * slope
            axis /= np.linalg.norm(axis)
            for roll in (0., np.pi / 2, np.pi, -np.pi / 2):
                closing = horizontal * np.cos(roll) + np.cross(axis, horizontal) * np.sin(roll)
                rotations.append(np.column_stack((closing, np.cross(axis, closing), axis)))
        for rotation in rotations:
            goal = point - finger_contact_offset(fingers, rotation, direction) + direction * .001
            contact = checked_pose(goal, rotation, (name,))
            if contact is None:
                continue
            for distance in (.09, .06):
                approach = goal - direction * distance
                plans = [checked_pose(goal - direction * distance * fraction, rotation) for fraction in (1., .5)]
                if any(plan is None for plan in plans):
                    continue
                plans.append(contact)
                margin = min(plan["joint_margin"] for plan in plans)
                travel = max(np.linalg.norm(np.asarray(plan["joints"]) - current) for plan in plans)
                angle = np.linalg.norm(Rotation.from_matrix(rotation @ hand.T).as_rotvec())
                options.append(dict(goal=goal, approach=approach, rotation=rotation, direction=direction,
                                    margin=margin, cost=travel + 2 * max(0., .15 - margin) + angle))
                break
    return min(options, key=lambda plan: plan["cost"]) if options else None

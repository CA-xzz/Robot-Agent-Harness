"""Read-only pose feasibility checks using independent MuJoCo scratch data."""
import numpy as np


def ik_rank(candidate,current):
    """Among accurate solutions prefer joint clearance, then continuity."""
    if candidate['position_error']<.002 and candidate['orientation_error']<.01:
        return (0,max(0.,.08-candidate['joint_margin']),
                float(np.linalg.norm(np.asarray(candidate['joints'])-current)))
    return (1,candidate['position_error']*4+candidate['orientation_error'],0.)


def home_path(environment):
    """Forward-kinematic waypoints toward the controller's nominal arm posture."""
    import mujoco
    env = environment.env
    model = env.sim.model._model
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = env.sim.data.qpos
    joints = [mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,f"robot0_joint{i}") for i in range(1,8)]
    indices = model.jnt_qposadr[joints]
    current = scratch.qpos[indices].copy()
    target = env.robots[0].composite_controller.part_controllers["right"].initial_joint
    site = env.robots[0].eef_site_id["right"]
    poses = []
    for fraction in np.linspace(1/8,1,8):
        scratch.qpos[indices] = current+(target-current)*fraction
        mujoco.mj_kinematics(model,scratch)
        poses.append(dict(position=scratch.site_xpos[site].copy(),rotation=scratch.site_xmat[site].reshape(3,3).copy()))
    return poses


def pose_ik(environment, position, rotation):
    import mujoco
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    env = environment.env
    model = env.sim.model._model
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = env.sim.data.qpos
    joints = [mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,f"robot0_joint{i}") for i in range(1,8)]
    indices = model.jnt_qposadr[joints]
    limits = model.jnt_range[joints]
    site = env.robots[0].eef_site_id["right"]
    controller = env.robots[0].composite_controller.part_controllers["right"]
    current = scratch.qpos[indices].copy()
    def residual(q):
        scratch.qpos[indices] = q
        mujoco.mj_kinematics(model,scratch)
        angular = Rotation.from_matrix(rotation @ scratch.site_xmat[site].reshape(3,3).T).as_rotvec()
        return np.r_[(scratch.site_xpos[site]-position)*4,angular,(q-current)*.001]
    best = None
    for initial in (current,controller.initial_joint):
        fit = least_squares(residual,np.clip(initial,limits[:,0]+.002,limits[:,1]-.002),
                            bounds=(limits[:,0]+.001,limits[:,1]-.001),max_nfev=120)
        residual(fit.x)
        position_error = float(np.linalg.norm(scratch.site_xpos[site]-position))
        orientation_error = float(np.linalg.norm(Rotation.from_matrix(rotation @ scratch.site_xmat[site].reshape(3,3).T).as_rotvec()))
        candidate = dict(position_error=position_error,orientation_error=orientation_error,joints=fit.x.tolist(),
                         joint_margin=float(np.min(np.minimum(fit.x-limits[:,0],limits[:,1]-fit.x))))
        if best is None or ik_rank(candidate,current)<ik_rank(best,current):
            best = candidate
    best["joint_path"] = []
    for fraction in (.25,.5,.75,1.):
        scratch.qpos[indices] = current+(np.array(best["joints"])-current)*fraction
        mujoco.mj_kinematics(model,scratch)
        best["joint_path"].append(dict(position=scratch.site_xpos[site].tolist(),
            rotation=scratch.site_xmat[site].reshape(3,3).tolist()))
    return best

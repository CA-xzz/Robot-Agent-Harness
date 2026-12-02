"""Read-only robot, geometry and contact inspection for manual control."""
import numpy as np
from embodied_agent_harness.harness.context import jsonable


def inspect_scene(environment, target=None):
    include_base = isinstance(target,str) and target.endswith(":base")
    if include_base:
        target = target[:-5]
    include_navigation = isinstance(target,str) and target.endswith(":navigation")
    if include_navigation:
        target = target[:-11]
    include_home = isinstance(target,str) and target.endswith(":home")
    if include_home:
        target = target[:-5]
    include_ik = isinstance(target,str) and target.endswith(":ik")
    if include_ik:
        target = target[:-3]
    env = environment.env
    sim, robot = env.sim, env.robots[0]
    model, data = sim.model, sim.data
    site = robot.eef_site_id["right"]
    controller = robot.composite_controller.part_controllers["right"]
    robot_joints = []
    for jid in range(model.njnt):
        name = model.joint_id2name(jid)
        if name and name.startswith("robot0"):
            robot_joints.append(dict(name=name, type=int(model.jnt_type[jid]),
                value=float(data.qpos[model.jnt_qposadr[jid]]), range=model.jnt_range[jid]))
    out = dict(eef_position=data.site_xpos[site], eef_rotation=data.site_xmat[site].reshape(3, 3),
        base_position=environment.raw["robot0_base_pos"], robot_joints=robot_joints,
        controller={name: getattr(controller, name, None) for name in
                    ("input_type", "input_ref_frame", "_goal_update_mode", "output_max", "output_min",
                     "origin_pos", "origin_ori", "ref_pos", "goal_pos", "goal_ori", "kp", "initial_joint")})
    if target in env.objects:
        obj = env.objects[target]
        bid = env.obj_body_id[target]
        names = obj.contact_geoms
        out["object"] = dict(name=target, position=data.body_xpos[bid],
            rotation=data.body_xmat[bid].reshape(3, 3), size=obj.size,
            bottom_offset=obj.bottom_offset, top_offset=obj.top_offset,
            mass=float(model.body_subtreemass[bid]))
    elif target in environment.fixtures:
        fx = environment.fixtures[target]
        names = [model.geom_id2name(i) for i in range(model.ngeom)
                 if (model.geom_id2name(i) or "").startswith(fx.name)]
        names = [n for n in names if any(k in n.lower() for k in ("handle", "door", "lever", "button", "switch"))]
        out["fixture"] = dict(name=fx.name, position=fx.pos, size=fx.size,
                              rotation=float(fx.rot),joints=getattr(fx, "door_joint_names", []))
        if hasattr(fx,"get_reset_regions"):
            out["placement_regions"] = fx.get_reset_regions(env)
    else:
        names = []
    selected = []
    for name in names[:100]:
        gid = model.geom_name2id(name)
        selected.append(dict(name=name, type=int(model.geom_type[gid]), position=data.geom_xpos[gid],
                             rotation=data.geom_xmat[gid].reshape(3, 3), size=model.geom_size[gid],
                             collision=bool(model.geom_contype[gid] or model.geom_conaffinity[gid])))
    out["geoms"] = selected
    out["contacts"] = []
    for i in range(data.ncon):
        c = data.contact[i]
        a, b = model.geom_id2name(c.geom1), model.geom_id2name(c.geom2)
        if (a and a.startswith("gripper")) or (b and b.startswith("gripper")) or (target and any(target in (n or "") for n in (a,b))):
            import mujoco
            wrench = np.zeros(6)
            mujoco.mj_contactForce(getattr(model,"_model",model),getattr(data,"_data",data),i,wrench)
            out["contacts"].append(dict(geoms=[a,b], distance=float(c.dist), position=c.pos,
                                        normal=c.frame[:3],wrench=wrench,friction=c.friction))
    out["gripper_geoms"] = [dict(name=model.geom_id2name(g), position=data.geom_xpos[g])
        for g in range(model.ngeom) if "finger" in (model.geom_id2name(g) or "") and "collision" in model.geom_id2name(g)]
    out["fixture_joints"] = [dict(name=model.joint_id2name(j), position=data.xanchor[j], axis=data.xaxis[j],
        value=float(data.qpos[model.jnt_qposadr[j]]), range=model.jnt_range[j])
        for j in range(model.njnt) if target in environment.fixtures
        and (model.joint_id2name(j) or "").startswith(environment.fixtures[target].name)]
    if include_ik and target in environment.fixtures:
        import importlib
        from scipy.spatial.transform import Rotation
        from embodied_agent_harness.skills import kinematics
        importlib.reload(kinematics)
        fx = environment.fixtures[target]
        joint = getattr(fx,"_fridge_door_joint_names",fx.door_joint_names)[0]
        jid = model.joint_name2id(joint)
        candidates = [g for g in selected if "handle_main" in g["name"] and "freezer" not in g["name"]]
        out["handle_ik"] = []
        for geom in candidates:
            p = np.array(geom["position"]).copy()
            p[2] = min(p[2]+max(geom["size"])-.06,environment.raw["robot0_base_pos"][2]+.60)
            normal = np.cross(data.xaxis[jid],p-data.xanchor[jid]); normal /= np.linalg.norm(normal)
            normal *= 1 if np.dot(normal,p-fx.pos)>0 else -1
            z = -normal; x = np.cross(data.xaxis[jid],z); x /= np.linalg.norm(x)
            r = np.column_stack((x,np.cross(z,x),z))
            alt = r@np.diag([-1.,-1.,1.])
            if np.trace(out["eef_rotation"].T@alt)>np.trace(out["eef_rotation"].T@r): r=alt
            for angle in (0.,-.5,.5):
                rotation = Rotation.from_rotvec(r[:,0]*angle).as_matrix()@r
                for distance in (0.,.08,.13):
                    point = p+normal*distance
                    ik = kinematics.pose_ik(environment,point,rotation)
                    out["handle_ik"].append(dict(angle=angle,distance=distance,position=point,rotation=rotation,
                        **{k:v for k,v in ik.items() if k!="joint_path"}))
    if include_home:
        import importlib
        from embodied_agent_harness.skills import kinematics
        importlib.reload(kinematics)
        out["home_path"] = kinematics.home_path(environment)
    if include_base:
        out["robot_collision_bounds"] = []
        for gid in range(model.ngeom):
            name = model.geom_id2name(gid) or ""
            if not name.startswith(("robot0_","mobilebase0_")) or not (model.geom_contype[gid] or model.geom_conaffinity[gid]):
                continue
            box = model.geom_aabb[gid]; rotation = data.geom_xmat[gid].reshape(3,3)
            centre = data.geom_xpos[gid]+rotation@box[:3]; extent = abs(rotation)@box[3:]
            out["robot_collision_bounds"].append(dict(name=name,centre=centre,extent=extent))
    if include_navigation:
        import importlib
        from embodied_agent_harness.skills import navigation
        importlib.reload(navigation)
        if target == "robot":
            return jsonable(out)
        out["fixture_bounds"] = []
        excluded = ("robot0_","mobilebase0_","gripper0_",*(n+"_" for n in env.objects))
        for gid in range(model.ngeom):
            name = model.geom_id2name(gid) or ""
            if name.startswith(excluded) or not (model.geom_contype[gid] or model.geom_conaffinity[gid]):
                continue
            box = model.geom_aabb[gid]
            rotation = data.geom_xmat[gid].reshape(3,3)
            centre = data.geom_xpos[gid]+rotation@box[:3]
            extent = abs(rotation)@box[3:]
            lower,upper = centre-extent,centre+extent
            if upper[2]<.05 or lower[2]>1.1 or max(extent[:2])>20:
                continue
            out["fixture_bounds"].append(dict(name=name,lower=lower,upper=upper))
    return jsonable(out)

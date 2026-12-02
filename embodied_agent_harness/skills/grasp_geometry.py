"""Geometry-derived parallel-jaw grasp candidates and read-only collision checks."""
import time
import numpy as np


def candidates(environment, name, angled=False, features=False, deadline=None):
    import mujoco
    env=environment.env; sim=env.sim; obj=env.objects[name]
    body=env.obj_body_id[name]
    orientation=sim.data.body_xmat[body].reshape(3,3)
    centre=environment.position(name)+orientation@((obj.bottom_offset+obj.top_offset)*.5)
    extent=np.abs(orientation)@np.asarray(obj.size)
    radial=centre-np.asarray(environment.raw['robot0_base_pos']);radial[2]=0
    radial/=max(np.linalg.norm(radial),1e-9)
    lateral=np.cross([0.,0.,1.],radial)
    centre_of_mass=sim.data._data.xipos[body]
    directions=[(np.array([0.,0.,-1.]),radial),(np.array([0.,0.,-1.]),lateral),
                (radial,lateral),(radial,np.array([0.,0.,1.])),
                (radial,(lateral+np.array([0.,0.,1.]))/np.sqrt(2)),
                (radial,(lateral-np.array([0.,0.,1.]))/np.sqrt(2))]
    if angled and features:
        directions.extend((np.array([0.,0.,-1.]),radial*np.cos(yaw)+lateral*np.sin(yaw))
                          for yaw in np.linspace(0.,np.pi,12,endpoint=False)[1:])
    for angle in ((np.pi/6,np.pi/4,np.pi/3) if angled else ()):
        tool=radial*np.cos(angle)-np.array([0.,0.,1.])*np.sin(angle)
        across=np.cross(tool,lateral)
        directions.extend((tool,closing) for closing in (lateral,across,(lateral+across)/np.sqrt(2),(lateral-across)/np.sqrt(2)))
    if angled:
        for azimuth in (-np.pi/12,np.pi/12,-np.pi/6,np.pi/6,-np.pi/4,np.pi/4,-np.pi/2,np.pi/2,np.pi):
            forward=radial*np.cos(azimuth)+lateral*np.sin(azimuth)
            side=np.cross([0.,0.,1.],forward)
            for pitch in (0.,np.pi/6,np.pi/3):
                tool=forward*np.cos(pitch)-np.array([0.,0.,1.])*np.sin(pitch)
                across=np.cross(tool,side)
                directions.extend((tool,closing) for closing in
                    (side,across,side*np.sqrt(.75)+across*.5,side*np.sqrt(.75)-across*.5))
    gids=[sim.model.geom_name2id(n) for n in obj.contact_geoms]
    mesh=[g for g in gids if sim.model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH]
    if not mesh:return []
    # Cast short opposing rays through the object. Their first intersections
    # locate a pinchable local feature, including a handle or narrow upper body.
    poses=[]; seen=set()
    heights=(.95,.75,.55,.35) if angled else (.95,.75,.55)
    points=[centre+np.array([extent[0]*a,extent[1]*b,extent[2]*(height-.5)])
            for height in heights for a in (0.,-.35,.35,-.45,.45) for b in (0.,-.35,.35,-.45,.45)]
    for g in (mesh if features else []):
        mid=sim.model.geom_dataid[g];start=sim.model.mesh_vertadr[mid];count=sim.model.mesh_vertnum[mid]
        vertices=sim.model.mesh_vert[start:start+count]
        local=(vertices.min(axis=0)+vertices.max(axis=0))*.5
        points.append(sim.data.geom_xpos[g]+sim.data.geom_xmat[g].reshape(3,3)@local)
    for z,x in directions:
        r=np.column_stack((x,np.cross(z,x),z))
        for p in points:
            if deadline is not None and time.monotonic() >= deadline:
                return poses
            for span in ((.045,.025,.015,.010) if features else (.045,)):
                ray_limit=2*span-.001 if features else .085
                hits=[];normals=[]
                for sign in (-1.,1.):
                    start=p+sign*x*span;direction=-sign*x
                    distances=[(mujoco.mj_rayMesh(sim.model._model,sim.data._data,g,start,direction),g) for g in mesh]
                    distances=[(d,g) for d,g in distances if 0<=d<ray_limit]
                    if distances:
                        distance,g=min(distances);hit=start+direction*distance
                        tangent=np.cross(direction,[0.,0.,1.])
                        if np.linalg.norm(tangent)<.1:tangent=np.cross(direction,[0.,1.,0.])
                        tangent/=np.linalg.norm(tangent);other=np.cross(direction,tangent)
                        adjacent=[]
                        for offset in (tangent,other):
                            shifted=start+offset*.0001
                            d=mujoco.mj_rayMesh(sim.model._model,sim.data._data,g,shifted,direction)
                            if 0<=d<ray_limit:adjacent.append(shifted+direction*d-hit)
                        if len(adjacent)!=2:continue
                        normal=np.cross(*adjacent);normal/=max(np.linalg.norm(normal),1e-10)
                        normal*=(-1 if np.dot(normal,direction)>0 else 1)
                        hits.append(hit);normals.append(normal)
                if len(hits)!=2:continue
                if np.dot(normals[0],normals[1])>-.85 or min(abs(np.dot(n,x)) for n in normals)<.85:continue
                width=float(np.dot(hits[1]-hits[0],x))
                if not .004<width<.073:continue
                target=(hits[0]+hits[1])*.5+z*.0036
                key=tuple(np.round(np.r_[target,r.ravel()],3))
                if key in seen:continue
                seen.add(key)
                poses.append(dict(position=target,rotation=r,approach=target-z*.12,width=width,
                                  entry_axis=z,side=bool(abs(z[2])<.99),
                                  gravity_moment=float(abs(np.dot(np.cross(centre_of_mass-target,[0.,0.,-1.]),x)))))
    if angled:
        # Swapping parallel fingers preserves the pinch but changes the wrist
        # configuration and can keep the forearm above a low support surface.
        poses.extend(dict(p,rotation=p['rotation']@np.diag([-1.,-1.,1.])) for p in list(poses))
    return poses


def collision_pairs(environment,joints,allow_object=None,ignore_object=None,gripper_open=True,allow_geoms=(),gripper_width=None,object_pose=None):
    """Check an arm configuration in scratch data; never alter the live state."""
    import mujoco
    env=environment.env; model=env.sim.model._model;data=mujoco.MjData(model)
    data.qpos[:]=env.sim.data.qpos
    joint_ids=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,f'robot0_joint{i}') for i in range(1,8)]
    data.qpos[model.jnt_qposadr[joint_ids]]=joints
    if object_pose is not None:
        if ignore_object is None:raise ValueError("A transported object pose requires an object name")
        jid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,env.objects[ignore_object].joints[0])
        if model.jnt_type[jid]!=mujoco.mjtJoint.mjJNT_FREE:raise ValueError("Transported object requires a free joint")
        address=model.jnt_qposadr[jid]
        data.qpos[address:address+3]=object_pose[0]
        mujoco.mju_mat2Quat(data.qpos[address+3:address+7],np.asarray(object_pose[1]).ravel())
    for name in ('gripper0_right_finger_joint1','gripper0_right_finger_joint2'):
        jid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,name)
        if jid>=0:
            limit=model.jnt_range[jid,np.argmax(abs(model.jnt_range[jid]))]
            if gripper_width is not None:
                data.qpos[model.jnt_qposadr[jid]]=np.copysign(min(abs(limit),gripper_width*.5),limit)
            elif gripper_open is not None:
                data.qpos[model.jnt_qposadr[jid]]=limit if gripper_open else 0.
    mujoco.mj_forward(model,data)
    target=set(env.objects[allow_object].contact_geoms) if allow_object else set()
    ignored=set(env.objects[ignore_object].contact_geoms) if ignore_object else set()
    pairs=[]
    for c in data.contact[:data.ncon]:
        names=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,int(g)) or '' for g in (c.geom1,c.geom2)]
        if ignored.intersection(names):
            others=set(names)-ignored
            if (object_pose is not None and others and c.dist<-.001 and
                    not any(n.startswith(('robot0_','gripper0_','mobilebase0_')) for n in others)):
                pairs.append(names)
            continue
        if set(allow_geoms).intersection(names) and any(n.startswith('gripper0_') for n in names):continue
        moving=[n.startswith('gripper0_') or n.startswith(tuple(f'robot0_link{i}_' for i in range(2,8))) for n in names]
        if not any(moving) or all(n.startswith('gripper0_') for n in names):continue
        if c.dist>=-.001:continue
        if target.intersection(names) and any('finger' in n for n in names) and c.dist>-.003:continue
        pairs.append(names)
    if allow_object:
        hands=[g for g in range(model.ngeom) if (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,g) or '').endswith('hand_collision')]
        for hand in hands:
            for name in target:
                gid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,name)
                if mujoco.mj_geomDistance(model,data,hand,gid,.008,None)<.008:
                    pairs.append(['palm_clearance',name])
                    break
    return pairs


def preshape_width(environment,feature_width):
    """Choose a mean aperture between adjacent binary gripper command levels."""
    robot=environment.env.robots[0]
    controller=robot.composite_controller.part_controllers['right_gripper']
    full=float(np.sum(controller.actuator_max-controller.actuator_min))
    increment=full*robot.gripper['right'].speed*.5
    return min(full,float(np.ceil((feature_width+increment)/increment)*increment+increment*.5))


def rejected_pose(position,rotation,object_position,object_rotation,rejected):
    """Match a failed pinch in object coordinates, even after the object moves."""
    local_position=object_rotation.T@(position-object_position)
    local_rotation=object_rotation.T@rotation
    return any(np.linalg.norm(local_position-np.asarray(p['position']))<.008 and
               np.trace(local_rotation@np.asarray(p['rotation']).T)>1+2*np.cos(np.deg2rad(10))
               for p in rejected)


def plan_grasp(environment,name,placement_target=None,expanded=False,feature_search=False,rejected=()):
    deadline = time.monotonic() + 300
    precise=placement_target is not None or expanded or feature_search
    stages = [(precise, feature_search)]
    if placement_target is None and not expanded:
        stages.append((True, False))
    if (True, True) not in stages:
        stages.append((True, True))
    seen = set()
    stats = dict(candidates=0, evaluated_candidates=0, extraction_candidates=0)
    failures = []
    for precise, features in stages:
        if time.monotonic() >= deadline:
            break
        options = candidates(environment, name, angled=precise, features=features, deadline=deadline)
        if rejected:
            body=environment.env.sim.data.body_xmat[environment.env.obj_body_id[name]].reshape(3,3)
            origin=environment.position(name)
            options=[p for p in options if not rejected_pose(p['position'],p['rotation'],origin,body,rejected)]
        fresh = []
        for p in options:
            # Keep each physical pose and width once per checking mode. The
            # approach and entry axis are determined by position and rotation.
            key = (precise, p['width'], *p['position'], *p['rotation'].flat)
            if key not in seen:
                seen.add(key)
                fresh.append(p)
        stats['candidates'] += len(fresh)
        selected = _select_grasp(environment, name, placement_target, precise, fresh,
                                 deadline, stats, failures)
        if selected is not None:
            return dict(ok=True, **selected, **stats)
    return dict(ok=False, collisions=failures, placement_target=placement_target,
                search_limited=time.monotonic() >= deadline, **stats)


def _select_grasp(environment, name, placement_target, precise, options, deadline, stats, failures):
    from .kinematics import pose_ik
    # Prefer reachable poses close to the current hand; collision tests decide
    # whether overhead or side access is feasible in the current scene.
    site=environment.env.robots[0].eef_site_id['right']
    current=environment.env.sim.data.site_xpos[site]
    options.sort(key=lambda p:np.linalg.norm(p['approach']-current)+
                 (.15 if p['side'] and abs(p['rotation'][2,0])<.8 else .015 if p['side'] else 0))
    if placement_target is not None:
        # A wider feature develops more closing force under the unchanged
        # position-controlled fingers; thin rim pinches can rotate under load.
        options.sort(key=lambda p:(p['width']<.025,
                     p['side'] and abs(p['rotation'][2,0])<.25,p['gravity_moment']))
    feasible=[]
    for p in options:
        if time.monotonic() >= deadline:
            break
        stats['evaluated_candidates'] += 1
        p['opening_width']=preshape_width(environment,p['width']) if precise else None
        plan=pose_ik(environment,p['position'],p['rotation'])
        if plan['position_error']>.012 or plan['orientation_error']>.12 or plan['joint_margin']<.02:continue
        contacts=collision_pairs(environment,plan['joints'],name,gripper_width=p['opening_width'])
        if contacts:
            if len(failures) < 8:
                failures.append(dict(position=p['position'].tolist(),side=p['side'],contacts=contacts[:3]))
            continue
        if time.monotonic() >= deadline:
            break
        approach=pose_ik(environment,p['approach'],p['rotation'])
        if approach['position_error']>.012 or approach['orientation_error']>.12 or approach['joint_margin']<.02:continue
        if collision_pairs(environment,approach['joints'],gripper_width=p['opening_width']):continue
        if precise:
            blocked=False
            for fraction in (.25,.5,.75):
                if time.monotonic() >= deadline:
                    blocked=True
                    break
                point=p['approach']*(1-fraction)+p['position']*fraction
                check=pose_ik(environment,point,p['rotation'])
                if (check['position_error']>.012 or check['orientation_error']>.12 or check['joint_margin']<.02
                        or collision_pairs(environment,check['joints'],name,gripper_width=p['opening_width'])):
                    blocked=True;break
            if blocked:continue
        if p['side']:
            outward=p['entry_axis'].copy();outward[2]=0.;outward/=np.linalg.norm(outward)
            entries=[]
            for distance in (.24,.18,.12):
                if time.monotonic() >= deadline:
                    break
                entry=p['position']-outward*distance;entry[2]=p['approach'][2]
                check=pose_ik(environment,entry,p['rotation'])
                if (check['position_error']>.015 or check['orientation_error']>.12
                        or check['joint_margin']<.08 or collision_pairs(environment,check['joints'],gripper_width=p['opening_width'])):
                    continue
                entries.append((check['joint_margin'],entry,check,distance))
                if distance==.24 and check['joint_margin']>.20:break
            if not entries:continue
            _,p['preapproach'],p['preapproach_ik'],p['withdrawal_distance']=max(entries,key=lambda item:item[0])
        stats['extraction_candidates'] += 1
        if placement_target is not None:
            if time.monotonic() >= deadline:
                break
            from .placement import appliance_placement_goals
            goals=appliance_placement_goals(environment,name,environment.fixtures[placement_target],p['position'],p['rotation'],gripper_width=p['width'])
            if not goals:continue
            p['placement_goal']=goals[0]
        feasible.append(dict(**p,ik=plan,approach_ik=approach))
        if len(feasible)>=(1 if placement_target else 4):break
    if not feasible:
        return None
    return min(feasible,key=lambda p:((p['width']<.025,round(p['gravity_moment']/.005)) if placement_target else (p['side'] and abs(p['rotation'][2,0])<.8,),
                 -min(p['ik']['joint_margin'],p['approach_ik']['joint_margin'])))

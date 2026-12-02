"""Read-only selection of a clear support point near a named object."""
import numpy as np

APPLIANCE_RELEASE_HEIGHT = .003
APPLIANCE_SUPPORT_MARGIN = .002


def near_appliance_release(environment, name, fixture, support, target, orientation_error):
    """Allow opening a loaded hand only near the planned pose and physical tray."""
    env = environment.env
    obj = env.objects[name]
    position = environment.position(name)
    rotation = env.sim.data.body_xmat[env.obj_body_id[name]].reshape(3, 3)
    centre = position + rotation @ ((obj.bottom_offset + obj.top_offset) * .5)
    bottom = centre[2] - np.dot(abs(rotation[2]), obj.size) * .5
    delta = position - target
    return (np.linalg.norm(delta[:2]) < .012 and abs(delta[2]) < .007
            and orientation_error < .025 and abs(bottom - support[2]) < .012
            and fixture.check_receptacle_placement_for_pouring(env, name))


def appliance_landing_goal(environment, name, support):
    """Check a short descent to the measured tray under the current grasp."""
    from .grasp_geometry import collision_pairs
    from .kinematics import pose_ik

    env = environment.env
    obj = env.objects[name]
    data = env.sim.data
    site = env.robots[0].eef_site_id["right"]
    hand = data.site_xpos[site]
    rotation = data.site_xmat[site].reshape(3, 3)
    body = data.body_xmat[env.obj_body_id[name]].reshape(3, 3).copy()
    position = environment.position(name)
    centre = position + body @ ((obj.bottom_offset + obj.top_offset) * .5)
    bottom = centre[2] - np.dot(abs(body[2]), obj.size) * .5
    distance = bottom - support[2] - APPLIANCE_RELEASE_HEIGHT
    if not .006 < distance < .04:
        return None
    for fraction in (.5, 1.):
        descent = np.array([0., 0., distance * fraction])
        wrist, target = hand - descent, position - descent
        plan = pose_ik(environment, wrist, rotation)
        if plan["position_error"] > .008 or plan["orientation_error"] > .08 or plan["joint_margin"] < .025:
            return None
        if collision_pairs(environment, plan["joints"], ignore_object=name, gripper_open=None,
                           object_pose=(target, body)):
            return None
    return wrist, target, body


def held_tool_goal(hand_position,hand_rotation,object_position,object_rotation,target_position,target_rotation):
    """Correct the measured object pose through the current hand-object transform."""
    correction=np.asarray(target_rotation)@np.asarray(object_rotation).T
    return (np.asarray(target_position)+correction@(np.asarray(hand_position)-object_position),
            correction@np.asarray(hand_rotation))


def carry_clearance(environment, names, hand_position, destination):
    """Raise the carried object's bottom above objects along the retraction path."""
    env=environment.env
    def bounds(name):
        obj=env.objects[name]
        rotation=env.sim.data.body_xmat[env.obj_body_id[name]].reshape(3,3)
        centre=environment.position(name)+rotation@((obj.bottom_offset+obj.top_offset)*.5)
        half=np.abs(rotation)@np.asarray(obj.size)*.5
        return centre,half
    height=max(float(hand_position[2]),float(destination[2]))
    for name in names:
        centre,half=bounds(name)
        delta=destination[:2]-hand_position[:2]
        for other in env.objects:
            if other in names:continue
            position,extent=bounds(other)
            fraction=np.clip(np.dot(position[:2]-centre[:2],delta)/max(np.dot(delta,delta),1e-9),0.,1.)
            nearest=centre[:2]+fraction*delta
            if np.linalg.norm(position[:2]-nearest)>np.linalg.norm(half[:2])+np.linalg.norm(extent[:2])+.06:continue
            height=max(height,float(position[2]+extent[2]+.06-(centre[2]-half[2]-hand_position[2])))
    return height


def nearby_support_point(environment, object_name, fixture, reference, radius=.25):
    if reference not in environment.env.objects or reference == object_name:
        raise ValueError("near must identify a different scene object")
    if not isinstance(radius, (int, float)) or not .10 <= radius <= .50:
        raise ValueError("radius must be in [0.10,0.50] metres")
    from scipy.spatial.transform import Rotation
    rotation = Rotation.from_euler('z', fixture.rot).as_matrix()
    origin = np.asarray(fixture.pos)
    anchor = environment.position(reference)
    obj = environment.env.objects[object_name]
    footprint = np.linalg.norm(np.asarray(obj.size)[:2]) * .5
    regions = fixture.get_reset_regions(environment.env)
    candidates = []
    for region in regions.values():
        offset, size = np.asarray(region['offset']), np.asarray(region['size'])
        clearance = size*.5-footprint-.015
        if np.any(clearance <= 0):
            continue
        for distance in np.linspace(.10, radius, 4):
            for angle in np.linspace(0, 2*np.pi, 32, endpoint=False):
                point = anchor + np.array([distance*np.cos(angle),distance*np.sin(angle),0.])
                local = rotation.T @ (point-origin)
                if np.any(np.abs(local[:2]-offset[:2]) > clearance):
                    continue
                local[2] = offset[2]
                floor = origin + rotation @ local
                blocked = False
                for name, other in environment.env.objects.items():
                    if name == object_name:
                        continue
                    p = environment.position(name)
                    if abs(p[2]-anchor[2]) > max(obj.size[2],other.size[2])+.10:
                        continue
                    separation = footprint+np.linalg.norm(np.asarray(other.size)[:2])*.5+.025
                    if np.linalg.norm(p[:2]-floor[:2]) < separation:
                        blocked = True
                        break
                if not blocked:
                    score = np.linalg.norm(floor[:2]-environment.raw['robot0_base_pos'][:2])
                    candidates.append((score, floor))
    if not candidates:
        raise ValueError("No clear support point near the reference object")
    return min(candidates, key=lambda item: item[0])[1].copy()


def upright_tool_rotation(tool_rotation, object_rotation):
    """Tool orientation that brings a rigidly held object's up axis vertical."""
    from scipy.spatial.transform import Rotation
    up=np.asarray(object_rotation)[:,2]
    axis=np.cross(up,[0.,0.,1.]);sine=np.linalg.norm(axis)
    angle=float(np.arctan2(sine,up[2]))
    if sine<1e-9:
        axis=np.array([1.,0.,0.])
    else:axis/=sine
    return Rotation.from_rotvec(axis*angle).as_matrix()@tool_rotation


def upright_alignment_pose(environment, name, hand_position, hand_rotation, desired_rotation=None):
    """Select a reachable wrist pose for upright placement, allowing free yaw."""
    from scipy.spatial.transform import Rotation
    from .kinematics import pose_ik
    env=environment.env
    body_rotation=env.sim.data.body_xmat[env.obj_body_id[name]].reshape(3,3)
    upright=upright_tool_rotation(hand_rotation,body_rotation) if desired_rotation is None else desired_rotation
    arm=env.robots[0].composite_controller.part_controllers['right']
    base=np.asarray(environment.raw['robot0_base_pos'])
    positions=([np.asarray(hand_position)] if body_rotation[2,2]>.98 and np.linalg.norm(upright-hand_rotation)<.2 else [])
    positions.extend(base+arm.origin_ori@np.array([forward,0.,height])
                     for height in (.7,.55,.4) for forward in (.25,.4,.55))
    for position in positions:
        for yaw in ((0.,np.pi/2,-np.pi/2,np.pi) if desired_rotation is None else (0.,)):
            rotation=Rotation.from_euler('z',yaw).as_matrix()@upright
            plan=pose_ik(environment,position,rotation)
            if plan['position_error']>.015 or plan['orientation_error']>.10 or plan['joint_margin']<.04:continue
            transfer=pose_ik(environment,position,hand_rotation)
            if transfer['position_error']>.015 or transfer['orientation_error']>.10 or transfer['joint_margin']<.04:continue
            return dict(position=position,rotation=rotation)
    return None


def support_clearance(environment, destination, floor, rotation=None, gripper_width=None, margin=.008):
    """Extra release height needed to keep gripper geometry above a support."""
    import mujoco
    env=environment.env;model=env.sim.model;data=env.sim.data
    site=env.robots[0].eef_site_id['right'];lowest=float('inf')
    if gripper_width is not None:
        data=mujoco.MjData(model._model);data.qpos[:]=env.sim.data.qpos
        for name in ('gripper0_right_finger_joint1','gripper0_right_finger_joint2'):
            jid=model.joint_name2id(name)
            limit=model.jnt_range[jid,np.argmax(abs(model.jnt_range[jid]))]
            data.qpos[model.jnt_qposadr[jid]]=np.copysign(min(abs(limit),gripper_width*.5),limit)
        mujoco.mj_forward(model._model,data)
    transform=np.eye(3) if rotation is None else np.asarray(rotation)@data.site_xmat[site].reshape(3,3).T
    for name in env.robots[0].gripper['right'].contact_geoms:
        gid=model.geom_name2id(name);frame=transform@data.geom_xmat[gid].reshape(3,3)
        centre=transform@(data.geom_xpos[gid]-data.site_xpos[site])
        if model.geom_type[gid]==mujoco.mjtGeom.mjGEOM_MESH:
            mid=model.geom_dataid[gid];start=model.mesh_vertadr[mid];count=model.mesh_vertnum[mid]
            vertices=model.mesh_vert[start:start+count]
            z=float(np.min(vertices@frame[2])+centre[2])
        else:
            z=float(centre[2]-np.dot(abs(frame[2]),model.geom_size[gid]))
        lowest=min(lowest,z)
    return max(0.,float(floor[2])+margin-(float(destination[2])+lowest))


def reachable_placement_approach(environment,name,destination,rotation,offset,front=None):
    from .kinematics import pose_ik
    from .grasp_geometry import collision_pairs
    env=environment.env;site=env.robots[0].eef_site_id['right']
    object_rotation=env.sim.data.body_xmat[env.obj_body_id[name]].reshape(3,3)
    object_offset=environment.position(name)-env.sim.data.site_xpos[site]
    def clear(point):
        plan = pose_ik(environment, point, rotation)
        if plan['position_error'] > .015 or plan['orientation_error'] > .12 or plan['joint_margin'] < .03:
            return False
        return not collision_pairs(environment, plan['joints'], ignore_object=name, gripper_open=None,
                                   object_pose=(point + object_offset, object_rotation))

    def alternative_entry(fallback):
        # A reachable release point can still be behind the machine housing.
        # Try entering the opening at an angle with the same rigid grasp.
        start = env.sim.data.site_xpos[site].copy()
        lateral = np.cross([0., 0., 1.], front)
        cache = {}

        def checked(point):
            key = tuple(point)
            if key not in cache:
                cache[key] = clear(point)
            return cache[key]

        def segment(a, b):
            count = max(3, 1 + int(np.ceil(np.linalg.norm(b - a) / .026)))
            return all(checked(point) for point in np.linspace(a, b, count)[1:])

        for depth in (.18, .14, .12, .10, .22, .08):
            for sideways in (0., -.04, .04, -.08, .08, -.12, .12):
                for height in (.025, .05, .08, .11, .015, .008):
                    point = destination + front * depth + lateral * sideways + [0., 0., height]
                    if checked(point) and segment(point, destination) and segment(start, point):
                        return point
        return fallback if segment(start, fallback) else None

    if not clear(destination):
        return None
    for displacement in (offset, offset*.5, np.zeros(3), np.array([0., 0., .06])):
        point = destination + displacement
        if not clear(point):
            continue
        # Keep the load above the tray while entering and descend toward the
        # release point. The machine and the held object's shape limit clearance.
        for lift in (.025, .018, .012, .008, 0.):
            entry = point + [0., 0., lift]
            if all(clear(probe) for probe in np.linspace(entry, destination, 7)[:-1]):
                if front is not None and np.linalg.norm((entry - destination)[:2]) < min(env.objects[name].size[:2]) * .5:
                    return alternative_entry(entry)
                return entry
    return None


def support_point(environment, object_name, fixture, xy):
    from scipy.spatial.transform import Rotation
    xy=np.asarray(xy,dtype=float)
    if xy.shape!=(2,) or not np.isfinite(xy).all():raise ValueError("position must contain finite world x,y")
    rotation=Rotation.from_euler('z',fixture.rot).as_matrix()
    local=rotation.T@(np.r_[xy,fixture.pos[2]]-fixture.pos)
    radius=np.linalg.norm(np.asarray(environment.env.objects[object_name].size)[:2])*.5
    for region in fixture.get_reset_regions(environment.env).values():
        offset=np.asarray(region['offset']);clearance=np.asarray(region['size'])*.5-radius-.01
        if np.all(abs(local[:2]-offset[:2])<=clearance):
            local[2]=offset[2]
            return np.asarray(fixture.pos)+rotation@local
    raise ValueError("Requested position is outside the support's usable area")


def staging_targets(environment,name):
    """Nearby counter points clear of objects and fixtures, with reachable hand poses."""
    from scipy.spatial.transform import Rotation
    from robocasa.models.fixtures import Counter
    from .kinematics import pose_ik
    from .grasp_geometry import collision_pairs
    env=environment.env;obj=env.objects[name];base=np.asarray(environment.raw['robot0_base_pos'])
    site=env.robots[0].eef_site_id['right'];hand=env.sim.data.site_xpos[site]
    rotation=env.sim.data.site_xmat[site].reshape(3,3)
    body=env.sim.data.body_xmat[env.obj_body_id[name]].reshape(3,3)
    half=np.abs(body)@np.asarray(obj.size)*.5
    bottom=float((body@((obj.bottom_offset+obj.top_offset)*.5))[2]-half[2])
    offset=hand-environment.position(name);radius=np.linalg.norm(obj.size[:2])*.5
    candidates=[]
    for key,fixture in environment.fixtures.items():
        if not isinstance(fixture,Counter):continue
        frame=Rotation.from_euler('z',fixture.rot).as_matrix()
        local_base=frame.T@(base-fixture.pos)
        for region in fixture.get_reset_regions(env).values():
            centre=np.asarray(region['offset']);clearance=np.asarray(region['size'])*.5-radius-.10
            if min(clearance)<=0:continue
            nearest=np.clip(local_base[:2]-centre[:2],-clearance,clearance)+centre[:2]
            for axis in (0,1):
                for displacement in np.linspace(-.48,.48,25):
                    local=centre.copy();local[:2]=nearest;local[axis]+=displacement
                    if np.any(abs(local[:2]-centre[:2])>clearance):continue
                    floor=fixture.pos+frame@local
                    distance=np.linalg.norm(floor[:2]-base[:2])
                    if not .35<distance<.65:continue
                    blocked=False
                    for other_key,other in environment.fixtures.items():
                        if isinstance(other,Counter):continue
                        if other.pos[2]-other.size[2]*.5>floor[2]+2*half[2]+.15 or other.pos[2]+other.size[2]*.5<floor[2]:continue
                        relative=Rotation.from_euler('z',other.rot).as_matrix().T@(floor-other.pos)
                        if np.all(abs(relative[:2])<np.asarray(other.size[:2])*.5+radius+.025):blocked=True;break
                    for other,model in env.objects.items():
                        if other==name:continue
                        point=environment.position(other)
                        if abs(point[2]-floor[2])<model.size[2]+.15 and np.linalg.norm(point[:2]-floor[:2])<radius+np.linalg.norm(model.size[:2])*.5+.04:blocked=True;break
                    if not blocked:candidates.append((distance,key,floor))
    targets=[]
    for _,key,floor in sorted(candidates,key=lambda item:item[0]):
        if any(np.linalg.norm(floor[:2]-t['position'])<.12 for t in targets):continue
        destination=floor+offset;destination[2]+=-bottom+.015
        backward=base[:2]-destination[:2];backward/=np.linalg.norm(backward)
        poses=(destination,destination+[0.,0.,.14],destination+np.r_[backward*.22,.24])
        checks=[pose_ik(environment,point,rotation) for point in poses]
        if any(p['position_error']>.015 or p['orientation_error']>.12 or p['joint_margin']<.03 or
               collision_pairs(environment,p['joints'],ignore_object=name,gripper_open=None) for p in checks):continue
        targets.append(dict(fixture=key,position=floor[:2].tolist()))
        if len(targets)==2:break
    return targets


def appliance_support_point(environment, fixture):
    """Locate the physical support near the dispenser's placement marker."""
    sim = environment.env.sim
    site = sim.model.site_name2id(fixture.naming_prefix + 'receptacle_place_site')
    point = sim.data.site_xpos[site].copy()
    geoms = getattr(fixture, 'contact_geoms', ())
    if not geoms:
        return point
    import mujoco

    # Probe the local tray without selecting the dispenser overhead.
    radius = .03
    origin = point + np.array([0., 0., radius])
    down = np.array([0., 0., -1.])
    distances = []
    for name in geoms:
        gid = sim.model.geom_name2id(name)
        if not (sim.model.geom_contype[gid] or sim.model.geom_conaffinity[gid]):
            continue
        kind = sim.model.geom_type[gid]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            distance = mujoco.mj_rayMesh(sim.model._model, sim.data._data, gid, origin, down)
        elif kind == mujoco.mjtGeom.mjGEOM_HFIELD:
            distance = mujoco.mj_rayHfield(sim.model._model, sim.data._data, gid, origin, down)
        else:
            distance = mujoco.mju_rayGeom(sim.data.geom_xpos[gid], sim.data.geom_xmat[gid],
                                          sim.model.geom_size[gid], origin, down, kind)
        if 0 <= distance <= 2 * radius:
            distances.append(distance)
    if distances:
        point[2] = origin[2] - min(distances)
    return point


def appliance_placement_goals(environment, name, fixture, hand_position, hand_rotation, allow_settling=False, gripper_width=None):
    from scipy.spatial.transform import Rotation
    from .kinematics import pose_ik
    from .grasp_geometry import collision_pairs
    env=environment.env;obj=env.objects[name]
    floor=appliance_support_point(environment, fixture)
    centre=floor.copy();centre[2]+=-obj.bottom_offset[2]+APPLIANCE_RELEASE_HEIGHT
    body=env.sim.data.body_xmat[env.obj_body_id[name]].reshape(3,3)
    upright=upright_tool_rotation(hand_rotation,body)
    offset=hand_rotation.T@(environment.position(name)-hand_position)
    goals=[]
    if allow_settling:
        bottom=float((body@((obj.bottom_offset+obj.top_offset)*.5))[2]-.5*np.dot(abs(body[2]),obj.size))
        target=floor+np.array([0.,0.,-bottom+APPLIANCE_RELEASE_HEIGHT])-hand_rotation@offset
        clearance=support_clearance(environment,target,floor,rotation=hand_rotation,gripper_width=gripper_width,margin=APPLIANCE_SUPPORT_MARGIN)
        target[2]+=clearance
        plan=pose_ik(environment,target,hand_rotation)
        if (clearance<=.12 and plan['position_error']<.015 and plan['orientation_error']<.12 and plan['joint_margin']>.03
                and not collision_pairs(environment,plan['joints'],ignore_object=name,gripper_open=None,gripper_width=gripper_width,
                                        object_pose=(target+hand_rotation@offset,body))):
            return [dict(position=target,rotation=hand_rotation,settling=True)]
    front=Rotation.from_euler('z',fixture.rot).apply([0.,-1.,0.])
    hand_offset=-upright@offset
    yaws=[]
    for vector,direction in ((hand_offset,front),(upright[:,2],-front)):
        if np.linalg.norm(vector[:2])>.005:
            angle=np.arctan2(direction[1],direction[0])-np.arctan2(vector[1],vector[0])
            yaws.extend(angle+delta for delta in (0.,-np.pi/12,np.pi/12))
    yaws.extend((0.,np.pi/2,-np.pi/2,np.pi))
    if allow_settling:
        # The object can settle a few millimetres within the fingers after
        # lifting. Recheck the full yaw range for the measured rigid grasp.
        yaws.extend(np.linspace(-np.pi,np.pi,48,endpoint=False))
    yaws.sort(key=lambda yaw:np.linalg.norm(Rotation.from_matrix(
        Rotation.from_euler('z',yaw).as_matrix()@upright@hand_rotation.T).as_rotvec()))
    for yaw in yaws:
        rotation=Rotation.from_euler('z',yaw).as_matrix()@upright
        target=centre-rotation@offset
        clearance=support_clearance(environment,target,floor,rotation=rotation,gripper_width=gripper_width,margin=APPLIANCE_SUPPORT_MARGIN)
        if clearance>.12:continue
        target[2]+=clearance
        plan=pose_ik(environment,target,rotation)
        if plan['position_error']>.015 or plan['orientation_error']>.12 or plan['joint_margin']<.03:continue
        if collision_pairs(environment,plan['joints'],ignore_object=name,gripper_open=None,gripper_width=gripper_width,
                           object_pose=(target+rotation@offset,rotation@hand_rotation.T@body)):continue
        goals.append(dict(position=target,rotation=rotation))
        break
    return goals

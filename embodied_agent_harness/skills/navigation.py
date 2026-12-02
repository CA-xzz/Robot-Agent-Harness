"""Plan base translations around measured fixture collision bounds."""
import heapq
import numpy as np


def grid_route(start, goal, rectangles, resolution=.07):
    start, goal = np.asarray(start), np.asarray(goal)
    origin = np.minimum(start,goal)-2.
    shape = np.ceil((np.maximum(start,goal)+2.-origin)/resolution).astype(int)+1
    if np.prod(shape)>100000:
        raise ValueError("Navigation region exceeds grid budget")
    occupied = np.zeros(shape,dtype=bool)
    for obstacle in rectangles:
        if isinstance(obstacle,dict):
            lower,upper = obstacle["centre"]-obstacle["extent"],obstacle["centre"]+obstacle["extent"]
        else:
            lower,upper = obstacle
        lo = np.maximum(0,np.floor((lower-origin)/resolution).astype(int))
        hi = np.minimum(shape-1,np.ceil((upper-origin)/resolution).astype(int))
        if np.all(hi>=lo):
            if isinstance(obstacle,dict):
                x=origin[0]+np.arange(lo[0],hi[0]+1)*resolution-obstacle["centre"][0]
                y=origin[1]+np.arange(lo[1],hi[1]+1)*resolution-obstacle["centre"][1]
                inside=np.ones((len(x),len(y)),dtype=bool)
                for axis,radius in zip(obstacle["axes"],obstacle["radii"]):
                    margin=resolution*.5*np.sum(abs(axis))
                    inside &= abs(axis[0]*x[:,None]+axis[1]*y[None,:]) <= radius+margin
                occupied[lo[0]:hi[0]+1,lo[1]:hi[1]+1] |= inside
            else:
                occupied[lo[0]:hi[0]+1,lo[1]:hi[1]+1] = True
    def cell(p):
        return tuple(np.rint((p-origin)/resolution).astype(int))
    def nearest_free(p):
        c = cell(p)
        if not occupied[c]:
            return c
        free = np.argwhere(~occupied)
        if not len(free):
            raise ValueError("No free navigation cells")
        distances = np.linalg.norm(origin+free*resolution-p,axis=1)
        index = int(np.argmin(distances))
        if distances[index]>.30:
            raise ValueError(f"Base pose {np.round(p,3).tolist()} is inside an obstacle; "
                             f"nearest free centre is {np.round(origin+free[index]*resolution,3).tolist()} "
                             f"({distances[index]:.3f} m away)")
        return tuple(free[index])
    first,last = nearest_free(start),nearest_free(goal)
    costs,parents = {first:0.},{}
    frontier = [(0.,first)]
    moves = [(x,y) for x in (-1,0,1) for y in (-1,0,1) if x or y]
    while frontier:
        _,current = heapq.heappop(frontier)
        if current == last:
            break
        for dx,dy in moves:
            nxt = (current[0]+dx,current[1]+dy)
            if not (0<=nxt[0]<shape[0] and 0<=nxt[1]<shape[1]) or occupied[nxt]:
                continue
            if dx and dy and (occupied[current[0]+dx,current[1]] or occupied[current[0],current[1]+dy]):
                continue
            cost = costs[current]+np.hypot(dx,dy)
            if cost < costs.get(nxt,float("inf")):
                costs[nxt],parents[nxt] = cost,current
                heapq.heappush(frontier,(cost+np.hypot(nxt[0]-last[0],nxt[1]-last[1]),nxt))
    if last not in costs:
        raise ValueError("No collision-free base route found")
    path = [last]
    while path[-1] != first:
        path.append(parents[path[-1]])
    path.reverse()
    def visible(a,b):
        count = max(2,int(np.linalg.norm(np.asarray(b)-a)*3)+1)
        samples = np.rint(np.linspace(a,b,count)).astype(int)
        return not occupied[samples[:,0],samples[:,1]].any()
    reduced = [path[0]]
    i = 0
    while i<len(path)-1:
        j = len(path)-1
        while j>i+1 and not visible(path[i],path[j]):
            j -= 1
        reduced.append(path[j]); i = j
    points = [origin+np.asarray(p)*resolution for p in reduced]
    if not occupied[cell(goal)]:
        points[-1] = goal.copy()
    return points


def expanded_obstacles(fixtures, robot_parts, padding=.015):
    """Expand obstacles only by robot parts that overlap their height."""
    rectangles = []
    for centre,extent in fixtures:
        for offset,half in robot_parts:
            if abs(centre[2]-offset[2]) > extent[2]+half[2]+padding:
                continue
            rectangles.append((centre[:2]-extent[:2]-offset[:2]-half[:2]-padding,
                               centre[:2]+extent[:2]-offset[:2]+half[:2]+padding))
    return rectangles


def oriented_obstacle(centre,fixture_generators,robot_generators,padding=.015):
    """Configuration-space footprint of two projected oriented boxes."""
    generators=np.column_stack((fixture_generators,robot_generators,np.eye(2)*padding))
    lengths=np.linalg.norm(generators,axis=0)
    edges=generators[:,lengths>1e-9]
    axes=np.column_stack((-edges[1],edges[0]))/np.linalg.norm(edges,axis=0)[:,None]
    axes *= np.where((axes[:,0]<-1e-9)|((abs(axes[:,0])<1e-9)&(axes[:,1]<0)),-1.,1.)[:,None]
    axes=np.unique(np.round(axes,8),axis=0)
    return dict(centre=np.asarray(centre),extent=np.sum(abs(generators),axis=1),
                axes=axes,radii=np.sum(abs(axes@generators),axis=1))


def plan_route(environment,target_xy,yaw,*,goal_only=False):
    env = environment.env
    sim = env.sim
    c,s = np.cos(yaw),np.sin(yaw)
    rotation = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    arm = env.robots[0].composite_controller.part_controllers["right"]
    current_rotation = arm.origin_ori
    base = np.asarray(environment.raw["robot0_base_pos"])
    robot_parts = []
    seen = set()
    for gid in range(sim.model.ngeom):
        name = sim.model.geom_id2name(gid) or ""
        if not (name.startswith("mobilebase0_") or name=="robot0_link0_collision"):
            continue
        if not (sim.model.geom_contype[gid] or sim.model.geom_conaffinity[gid]):
            continue
        box = sim.model.geom_aabb[gid]
        actual_rotation = sim.data.geom_xmat[gid].reshape(3,3)
        centre = sim.data.geom_xpos[gid]+actual_rotation@box[:3]
        offset = rotation@current_rotation.T@(centre-base)
        offset[2] = centre[2]
        projected = (rotation@current_rotation.T@actual_rotation)*box[3:]
        half = np.sum(abs(projected),axis=1)
        key = tuple(np.round(np.r_[offset,projected.flatten()],6))
        if key not in seen:
            seen.add(key)
            robot_parts.append((offset,half,projected[:2]))
    if not robot_parts:
        raise ValueError("No mobile base collision geometry found")
    excluded = ("robot0_","mobilebase0_","gripper0_",*(n+"_" for n in env.objects))
    fixtures = []
    for gid in range(sim.model.ngeom):
        name = sim.model.geom_id2name(gid) or ""
        if name.startswith(excluded) or not (sim.model.geom_contype[gid] or sim.model.geom_conaffinity[gid]):
            continue
        box = sim.model.geom_aabb[gid]
        r = sim.data.geom_xmat[gid].reshape(3,3)
        centre = sim.data.geom_xpos[gid]+r@box[:3]
        extent = abs(r)@box[3:]
        lower,upper = centre-extent,centre+extent
        if upper[2]<.05 or max(extent[:2])>20:
            continue
        fixtures.append((centre,extent,r[:2]*box[3:]))
    obstacles=[]
    for centre,extent,generators in fixtures:
        for offset,half,robot_generators in robot_parts:
            if abs(centre[2]-offset[2]) <= extent[2]+half[2]+.015:
                obstacles.append(oriented_obstacle(centre[:2]-offset[:2],generators,robot_generators))
    start = np.asarray(target_xy) if goal_only else base[:2]
    return grid_route(start,np.asarray(target_xy),obstacles,resolution=.04)

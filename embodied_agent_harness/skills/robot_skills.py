"""Reusable Cartesian feedback control, grasp/place, and physical appliance skills."""
import numpy as np
from ..harness.context import result


class RobotSkills:
    def __init__(self, environment, vla):
        self.environment, self.vla = environment, vla
        self._unstable_grasps = set()
        self._last_grasp_plans = {}
        self._rejected_grasps = {}

    def _reject_current_grasp(self,name):
        pose=self._last_grasp_plans.get(name)
        if pose is None:return
        rejected=self._rejected_grasps.setdefault(name,[])
        if all(previous['key']!=pose['key'] for previous in rejected):
            rejected.append(pose)
            context=getattr(self.vla,'context',None)
            if context is not None:
                context.record(dict(kind='rejected_grasp',object=name,pose=pose))

    def observe(self):
        """Return robot state, named objects, fixture states, predicates and current RGB paths."""
        return result(True, data={**self.environment.summary(),
                                  "images": self.environment.save_images()})

    def _pose(self):
        env = self.environment.env
        site = env.robots[0].eef_site_id["right"]
        return env.sim.data.site_xpos[site].copy(), env.sim.data.site_xmat[site].reshape(3, 3).copy()

    def _servo(self, position, rotation=None, max_steps=100, tolerance=.018, gripper=None,
               base_target=None, base_yaw=None, linear_step=.5, tracking_object=None, adjust_torso=True,
               base_speed=.2,base_turn_speed=.35,held_geoms=None,angular_step=.4,relative_height=.55,gripper_width=None,
               orientation_tolerance=None,held_pose=None,stop_when=None):
        from scipy.spatial.transform import Rotation
        position = np.asarray(position, dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all() or np.max(np.abs(position)) > 20:
            raise ValueError("Target must contain three finite world coordinates")
        tracking_offset = (position-self.environment.position(tracking_object)
                           if tracking_object is not None else None)
        self.vla.policy.reset()
        grip = self.environment.last_gripper if gripper is None else float(gripper)
        def aperture_command():
            robot=self.environment.env.robots[0]
            control=robot.composite_controller.part_controllers['right_gripper']
            command=(control.actuator_min+control.actuator_max)*.5+(control.actuator_max-control.actuator_min)*.5*robot.gripper['right'].current_action
            return 1. if float(np.sum(abs(command)))>gripper_width else -1.
        if gripper_width is not None:grip=aperture_command()
        started = self.environment.steps
        grip_settle_steps = 20 if grip != self.environment.last_gripper else 0
        held_objects = [obj for obj in self.environment.env.objects
                        if grip > 0 and self.environment.grasped(obj)]
        start_position,start_rotation=self._pose()
        held_offsets={obj:start_rotation.T@(self.environment.position(obj)-start_position) for obj in held_objects}
        controller = self.environment.env.robots[0].composite_controller.part_controllers["right"]
        sim = self.environment.env.sim
        torso_jid = next(j for j in range(sim.model.njnt)
                         if "joint_torso_height" in (sim.model.joint_id2name(j) or ""))
        torso_qid = sim.model.jnt_qposadr[torso_jid]
        if rotation is None:
            origin = controller.origin_ori if controller.input_ref_frame == "base" else np.eye(3)
            rotation = self._pose()[1]
        else:
            rotation = np.asarray(rotation,dtype=float)
        if rotation.shape != (3,3) or not np.isfinite(rotation).all() or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4) or np.linalg.det(rotation) < .99:
            raise ValueError("rotation must be a finite right-handed orthonormal 3x3 matrix")
        # Seed an achieved-frame arm target through the ordinary action interface.
        # Subsequent base-mode actions retain that target while the base stays still.
        if max_steps and self.environment.remaining():
            a = self.environment.idle_action()
            a[11] = grip
            self.environment.step(a)
        position_bias = np.zeros(3)
        lost_object = 0
        lost_handle = 0
        for _ in range(min(max(0,max_steps-1), self.environment.remaining())):
            if gripper_width is not None:grip=aperture_command()
            if tracking_object is not None:
                position = self.environment.position(tracking_object) + tracking_offset
            current, orientation = self._pose()
            if stop_when is not None and stop_when():
                return result(True, data=dict(position=current, backend="cartesian_servo"))
            if held_pose is not None:
                from .placement import held_tool_goal
                name,object_target,object_rotation_target=held_pose
                object_rotation=sim.data.body_xmat[self.environment.env.obj_body_id[name]].reshape(3,3)
                position,rotation=held_tool_goal(current,orientation,self.environment.position(name),
                    object_rotation,object_target,object_rotation_target)
            if held_objects:
                missing = [obj for obj in held_objects if not self.environment.grasped(obj)]
                lost_object = lost_object+1 if missing else 0
                separated=any(np.linalg.norm(orientation.T@(self.environment.position(obj)-current)-held_offsets[obj])>.03 for obj in missing)
                if lost_object >= 10 or lost_object >= 3 and separated:
                    return result(False,"Lost held object during Cartesian motion",dict(held_objects=missing))
            if held_geoms is not None:
                hand = self.environment.env.robots[0].gripper["right"]
                groups = [hand.important_geoms[side] for side in ("left_finger","right_finger")]
                lost_handle = lost_handle+1 if not self.environment.env._check_grasp(groups,held_geoms) else 0
                if lost_handle >= 3:
                    return result(False,"Lost handle contact during motion")
            error = float(np.linalg.norm(position-current))
            orientation_error = float(np.linalg.norm(Rotation.from_matrix(rotation @ orientation.T).as_rotvec()))
            base_action, base_distance, base_angle = (self._base_command(base_target, base_yaw,base_speed,base_turn_speed)
                if base_target is not None else (np.zeros(3), 0., 0.))
            angle_tolerance=orientation_tolerance if orientation_tolerance is not None else (.03 if gripper_width is not None else .15)
            if (error < tolerance and orientation_error < angle_tolerance
                    and base_distance < .04 and abs(base_angle) < .05
                    and self.environment.steps-started >= grip_settle_steps):
                return result(True, data=dict(position=current, error=error, orientation_error=orientation_error, backend="cartesian_servo"))
            origin = controller.origin_ori if controller.input_ref_frame == "base" else np.eye(3)
            origin_pos = controller.origin_pos if controller.input_ref_frame == "base" else np.zeros(3)
            desired_position = origin_pos + origin @ controller.goal_pos
            desired_rotation = origin @ controller.goal_ori
            position_error = position-current
            # The OSC leaves millimetre-scale steady error under gravity and
            # contact loads. A bounded integral term supplies that load through
            # ordinary Cartesian actions while preserving the requested pose.
            if error < .04:
                position_bias += position_error*.06
                position_bias *= min(1.,.025/max(np.linalg.norm(position_bias),1e-9))
            else:
                position_bias *= .9
            corrected_error = position_error+position_bias
            bounded_position = current + corrected_error * min(1., .10/max(np.linalg.norm(corrected_error),1e-9))
            angular_error = Rotation.from_matrix(rotation @ orientation.T).as_rotvec()
            bounded_rotation = Rotation.from_rotvec(angular_error*min(1.,.30/max(np.linalg.norm(angular_error),1e-9))).as_matrix() @ orientation
            goal_delta = origin.T @ (bounded_position-desired_position)
            rotation_delta = origin.T @ Rotation.from_matrix(bounded_rotation @ desired_rotation.T).as_rotvec()
            scale = np.asarray(controller.output_max)
            a = self.environment.idle_action()
            a[:3] = base_action
            a[4] = 1
            translation = goal_delta / scale[:3]
            if held_pose is not None:
                # Preserve the Cartesian line checked for the carried object.
                peak = np.max(np.abs(translation))
                if peak > linear_step:
                    translation *= linear_step / peak
            a[5:8] = np.clip(translation, -linear_step, linear_step)
            a[8:11] = np.clip(rotation_delta / scale[3:6], -angular_step, angular_step)
            torso_q = sim.data.qpos[torso_qid]
            chassis_height = self.environment.raw["robot0_base_pos"][2] - torso_q
            torso_target = np.clip(position[2] - relative_height - chassis_height,
                                   *sim.model.jnt_range[torso_jid])
            height_error = torso_target - torso_q
            if adjust_torso and abs(height_error) > .02:
                a[3] = np.clip(height_error / .05, -.3, .3)
            a[11] = grip
            self.environment.step(a)
        current, orientation = self._pose()
        return result(False, "Cartesian target not reached", dict(error=float(np.linalg.norm(position-current)),
                      orientation_error=float(np.linalg.norm(Rotation.from_matrix(rotation @ orientation.T).as_rotvec())),
                      target=position, position=current, backend="cartesian_servo",
                      robot_contacts=self.environment.summary().get("robot_contacts",[]),
                      arm_joints=controller.joint_pos.copy()))

    def _base_command(self, target_xy, yaw=None,speed=.2,turn_speed=.35):
        """Map a world-space base velocity to the installed base controller."""
        from scipy.spatial.transform import Rotation
        env = self.environment
        robot = env.env.robots[0]
        controller = robot.composite_controller.part_controllers["base"]
        _, orientation = controller.get_base_pose()
        heading = Rotation.from_matrix(orientation).as_euler("xyz")[2]
        init_heading = Rotation.from_matrix(controller.init_ori).as_euler("xyz")[2]
        delta = np.asarray(target_xy) - env.raw["robot0_base_pos"][:2]
        distance = float(np.linalg.norm(delta))
        yaw_error = 0. if yaw is None else float((yaw-heading+np.pi) % (2*np.pi)-np.pi)
        reversed_axes = controller._check_forward_joint_reversed()
        angle = (heading-init_heading) * (-1 if reversed_axes else 1)
        rot = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        mapping = np.eye(3)
        mapping[:2,:2] = rot @ (np.array([[0.,1.],[1.,0.]]) if reversed_axes else np.eye(2))
        sim = env.env.sim
        site = controller.naming_prefix + "center"
        jp = sim.data.get_site_jacp(site).reshape(3,-1)[:2,controller.qvel_index]
        jr = sim.data.get_site_jacr(site).reshape(3,-1)[2:3,controller.qvel_index]
        # Slow simultaneous motion keeps a grasped handle within the arm workspace.
        velocity = np.r_[np.clip(delta*2,-speed,speed),np.clip(yaw_error*1.5,-turn_speed,turn_speed)]
        joint_velocity = np.linalg.solve(np.vstack((jp,jr)) @ mapping, velocity)
        actuator_ids = robot._ref_actuators_indexes_dict["base"]
        gains = sim.model.actuator_gainprm[actuator_ids,0]
        friction = sim.model.dof_frictionloss[controller.qvel_index]
        control_range = sim.model.actuator_ctrlrange[actuator_ids]
        compensation = np.where(np.abs(joint_velocity)>.015,np.sign(joint_velocity)*friction/gains,0.)
        action = np.clip((joint_velocity+compensation)/((control_range[:,1]-control_range[:,0])/2),-.8,.8)
        return action, distance, yaw_error

    def _base_servo(self, target_xy, yaw=None, max_steps=350):
        from scipy.spatial.transform import Rotation
        target_xy = np.asarray(target_xy, dtype=float)
        if target_xy.shape != (2,) or not np.isfinite(target_xy).all():
            raise ValueError("base_position must contain finite world x,y")
        env = self.environment
        self.vla.policy.reset()
        controller = env.env.robots[0].composite_controller.part_controllers["base"]
        site = controller.naming_prefix + "center"
        actuator_ids = env.env.robots[0]._ref_actuators_indexes_dict["base"]
        gains = env.env.sim.model.actuator_gainprm[actuator_ids, 0]
        friction = env.env.sim.model.dof_frictionloss[controller.qvel_index]
        control_range = env.env.sim.model.actuator_ctrlrange[actuator_ids]
        scale = (control_range[:, 1] - control_range[:, 0]) / 2
        best, stagnant = float("inf"), 0
        held = [obj for obj in env.env.objects if env.grasped(obj)]
        start_position,start_rotation=self._pose()
        held_offsets={obj:start_rotation.T@(env.position(obj)-start_position) for obj in held}
        lost, arm_stall = 0, 0
        for _ in range(min(max_steps, env.remaining())):
            current = np.asarray(env.raw["robot0_base_pos"][:2])
            _, orientation = controller.get_base_pose()
            heading = Rotation.from_matrix(orientation).as_euler("xyz")[2]
            init_heading = Rotation.from_matrix(controller.init_ori).as_euler("xyz")[2]
            delta = target_xy - current
            distance = float(np.linalg.norm(delta))
            yaw_error = 0. if yaw is None else float((yaw - heading + np.pi) % (2 * np.pi) - np.pi)
            if distance < .05 and abs(yaw_error) < .05:
                return result(True, "Base pose reached", dict(backend="base_servo", distance=distance))
            # Controller input is expressed in the moving base frame. The legacy
            # controller also swaps forward/lateral axes for newer robot assets.
            theta = heading - init_heading
            reversed_axes = controller._check_forward_joint_reversed()
            angle = -theta if reversed_axes else theta
            rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            action_map = np.eye(3)
            action_map[:2, :2] = rot @ (np.array([[0., 1.], [1., 0.]]) if reversed_axes else np.eye(2))
            jp = env.env.sim.data.get_site_jacp(site).reshape(3, -1)[:2, controller.qvel_index]
            jr = env.env.sim.data.get_site_jacr(site).reshape(3, -1)[2:3, controller.qvel_index]
            mapping = np.vstack((jp, jr)) @ action_map
            speed, turn_speed = .4, .6
            velocity = np.r_[np.clip(delta * 2, -speed, speed), np.clip(yaw_error * 1.5, -turn_speed, turn_speed)]
            joint_velocity = np.linalg.solve(mapping, velocity)
            # Velocity actuators must overcome the model's joint friction.
            # Without this term, proportional control stalls before the goal.
            compensation = np.where(np.abs(joint_velocity) > .015,
                                    np.sign(joint_velocity) * friction / gains, 0.)
            a = env.idle_action()
            a[:3] = np.clip((joint_velocity + compensation) / scale, -.8, .8)
            a[4] = 1
            env.step(a)
            lost = lost+1 if any(not env.grasped(obj) for obj in held) else 0
            hand_position,hand_rotation=self._pose()
            separated=any(not env.grasped(obj) and np.linalg.norm(hand_rotation.T@(env.position(obj)-hand_position)-held_offsets[obj])>.03 for obj in held)
            arm = env.env.robots[0].composite_controller.part_controllers["right"]
            arm_error = np.linalg.norm(arm.origin_pos + arm.origin_ori @ arm.goal_pos - self._pose()[0])
            arm_stall = arm_stall+1 if arm_error > .15 else 0
            if lost >= 10 or lost >= 3 and separated or arm_stall >= 10:
                brake = env.idle_action(); brake[4] = 1
                env.step(brake)
                return result(False,"Lost held object during navigation" if lost >= 3 else "Arm obstructed during navigation",
                              dict(backend="base_servo",held_objects=held,arm_error=float(arm_error)))
            score = distance + abs(yaw_error) * .1
            if score < best - .004:
                best, stagnant = score, 0
            else:
                stagnant += 1
            if stagnant > 90:
                return result(False, "Base motion stalled; choose an intermediate waypoint", dict(backend="base_servo", distance=distance))
        return result(False, "Base motion budget ended", dict(backend="base_servo", distance=float(np.linalg.norm(target_xy - env.raw["robot0_base_pos"][:2]))))

    def _navigation_target(self, name):
        from robocasa.utils.env_utils import compute_robot_base_placement_pose
        env = self.environment
        if name in env.fixtures:
            fixture, ref_object = env.fixtures[name], None
        elif name in env.env.objects:
            config = next(c for c in env.env.object_cfgs if c["name"] == name)
            for _ in range(4):
                if "fixture" in config["placement"]:
                    break
                parent = config["placement"].get("sample_args", {}).get("reference")
                if parent is None:
                    raise ValueError(f"No fixture approach is defined for {name}")
                config = next(c for c in env.env.object_cfgs if c["name"] == parent)
            fixture = env.measured_fixture(env.env.get_fixture(config["placement"]["fixture"]))
            ref_object = config["name"]
        else:
            raise ValueError(f"Unknown navigation target: {name}")
        position, orientation = compute_robot_base_placement_pose(env.env, fixture, ref_object=ref_object)
        if name in env.env.objects:
            forward = np.array([np.cos(orientation[2]), np.sin(orientation[2])])
            live = env.position(name)[:2]
            # Ground the approach in the live object position. Thin container
            # rims must remain outside the arm's folded-joint singularity.
            standoff = .58
            distance = max(standoff, float(np.dot(live-position[:2], forward)))
            position[:2] = live - forward * distance
        return position[:2], orientation[2]

    def recover(self, max_steps: int = 250):
        """Return an empty arm toward its nominal posture using Cartesian waypoints."""
        if type(max_steps) is not int or not 30 <= max_steps <= 1000:
            raise ValueError("max_steps must be in [30,1000]")
        env = self.environment
        if any(env.grasped(obj) for obj in env.env.objects):
            return result(False,"Release the held object before arm recovery")
        from .kinematics import home_path
        started = env.steps
        if env.last_gripper>0:
            # Opening once avoids imposing a fresh 20-step finger-settling
            # requirement on a shorter first recovery waypoint.
            for _ in range(min(20,max_steps,env.remaining())):
                a=env.idle_action(); a[11]=-1
                env.step(a)
        arm = env.env.robots[0].composite_controller.part_controllers["right"]
        sim = env.env.sim
        fixture_contact = False
        for contact in sim.data.contact[:sim.data.ncon]:
            names = [sim.model.geom_id2name(g) or "" for g in (contact.geom1,contact.geom2)]
            if any(n.startswith("gripper") for n in names) and any(
                    n.startswith(tuple(fx.name for fx in env.env.fixtures.values())) for n in names):
                fixture_contact = True
                break
        if fixture_contact:
            position,rotation = self._pose()
            withdrawn = self._servo(position-rotation[:,2]*.06,rotation,min(80,max_steps),
                tolerance=.01,gripper=-1,linear_step=.10,adjust_torso=False)
            if not withdrawn["ok"]:
                return withdrawn
        # Panda's link offsets put its straight-elbow singularity below the
        # upper joint-4 limit. A short outward motion crosses back to the
        # folding branch before attempting to retract the arm.
        for attempt in range(2):
            if arm.joint_pos[3] > -.55:
                position, rotation = self._pose()
                if position[2]-env.raw["robot0_base_pos"][2] > .60:
                    lower = position.copy()
                    lower[2] = env.raw["robot0_base_pos"][2]+.55
                    self._servo(lower,rotation,min(60,max_steps-(env.steps-started)),
                        tolerance=.015,gripper=-1,linear_step=.15,adjust_torso=False)
                    position,rotation = self._pose()
                escape_started = env.steps
                for segment in range(3):
                    position,rotation = self._pose()
                    outward = position[:2]-env.raw["robot0_base_pos"][:2]
                    outward /= max(np.linalg.norm(outward),1e-6)
                    escape = position+np.r_[outward*.03,0.]
                    allowance = min(90-(env.steps-escape_started),max_steps-(env.steps-started))
                    if allowance <= 0:
                        break
                    r = self._servo(escape,rotation,allowance,tolerance=.003,
                                    gripper=-1,linear_step=.06,adjust_torso=False)
                    if arm.joint_pos[3] <= -.55:
                        break
                if arm.joint_pos[3] > -.55:
                    return result(False,"Elbow recovery did not reach the folding branch",dict(
                        backend="cartesian_servo",elbow_position=float(arm.joint_pos[3])))
            waypoints = home_path(env)
            for index, waypoint in enumerate(waypoints):
                remaining = max_steps-(env.steps-started)
                if remaining <= 0:
                    return result(False,"Arm recovery budget ended")
                allowance = max(1,remaining//(len(waypoints)-index))
                r = self._servo(waypoint["position"],waypoint["rotation"],allowance,
                    tolerance=.018 if index==len(waypoints)-1 else .025,gripper=-1,
                    linear_step=.25,adjust_torso=False)
                if not r["ok"]:
                    if attempt == 0 and arm.joint_pos[3] > -.55 and max_steps-(env.steps-started) >= 60:
                        break
                    return r
            else:
                return result(True,"Empty arm posture recovered",dict(backend="cartesian_servo"))
        return result(False,"Arm recovery budget ended")

    def move(self, target, max_steps: int = 900):
        """Cartesian world xyz or {object,offset}; a name navigates the base; {base_position:[x,y],yaw:rad} sets a waypoint."""
        if type(max_steps) is not int or not 1 <= max_steps <= 1000:
            raise ValueError("max_steps must be in [1, 1000]")
        if isinstance(target, str) or isinstance(target, dict) and "base_position" in target:
            unverified=[name for name in self._unstable_grasps if self.environment.grasped(name)]
            if unverified:
                return result(False,"Held grasp failed validation; regrasp or set it down before navigation",
                              dict(held_objects=unverified,reason="unverified_grasp"))
            position, yaw = (self._navigation_target(target) if isinstance(target, str)
                             else (np.asarray(target["base_position"]), target.get("yaw")))
            before = self.environment.steps
            held_before = [obj for obj in self.environment.env.objects if self.environment.grasped(obj)]
            from scipy.spatial.transform import Rotation
            arm = self.environment.env.robots[0].composite_controller.part_controllers["right"]
            heading = Rotation.from_matrix(arm.origin_ori).as_euler("xyz")[2]
            turn_needed = yaw is not None and abs((yaw-heading+np.pi)%(2*np.pi)-np.pi) > .5
            # Keep the arm inside the mobile base's workspace during travel.
            # This carry pose is shared by all tasks and all targets.
            if np.linalg.norm(position - self.environment.raw["robot0_base_pos"][:2]) > .12 or turn_needed:
                arm = self.environment.env.robots[0].composite_controller.part_controllers["right"]
                carry = np.asarray(self.environment.raw["robot0_base_pos"]) + arm.origin_ori @ np.array([.3, 0., .55])
                if any(self.environment.grasped(obj) for obj in self.environment.env.objects):
                    carry[2] = max(carry[2], 1.4)
                if not held_before:
                    if max_steps < 30:
                        return result(False,"Insufficient budget to recover the empty arm")
                    tuck = self.recover(max_steps=min(200,max_steps))
                    if not tuck["ok"]:
                        return tuck
                else:
                    from .placement import carry_clearance
                    current=self._pose()[0]
                    carry[2]=carry_clearance(self.environment,held_before,current,carry)
                    raised=current.copy();raised[2]=carry[2]
                    if raised[2]-current[2]>.025:
                        lift=self._servo(raised,max_steps=min(100,max_steps),linear_step=.25)
                        if not lift["ok"]:return lift
                    tuck = self._servo(carry,max_steps=min(150,max_steps-(self.environment.steps-before)),linear_step=.5)
                current = self._pose()[0]
                adequate_carry = np.linalg.norm(current[:2] - carry[:2]) < .18 and abs(current[2] - carry[2]) < .04
                if not tuck["ok"] and not adequate_carry:
                    return tuck
                if any(not self.environment.grasped(obj) for obj in held_before):
                    return result(False,"Lost held object while preparing to travel",dict(held_objects=held_before))
            # Turn in clear space before approaching a fixture. A simultaneous
            # half-turn can sweep the carried object through an open door.
            from scipy.spatial.transform import Rotation
            arm = self.environment.env.robots[0].composite_controller.part_controllers["right"]
            heading = Rotation.from_matrix(arm.origin_ori).as_euler("xyz")[2]
            yaw_error = 0 if yaw is None else (yaw-heading+np.pi)%(2*np.pi)-np.pi
            if abs(yaw_error) > .5:
                current_xy = np.asarray(self.environment.raw["robot0_base_pos"][:2])
                if held_before:
                    retreat = current_xy - arm.origin_ori[:2,0]*.30
                    remaining = max(0,max_steps-(self.environment.steps-before))
                    r = self._base_servo(retreat,heading,min(90,remaining))
                    if not r["ok"]:
                        return r
                remaining = max(0,max_steps-(self.environment.steps-before))
                turn_budget = int(abs(yaw_error)/.6*20)+50
                r = self._base_servo(self.environment.raw["robot0_base_pos"][:2],yaw,min(turn_budget,remaining))
                if not r["ok"]:
                    return r
            remaining = max(0, max_steps - (self.environment.steps - before))
            from .navigation import plan_route
            route = plan_route(self.environment,position,heading if yaw is None else yaw)
            if self.vla.context is not None:
                self.vla.context.record(dict(kind="navigation_plan",target=target,waypoints=route))
            r = result(True,"Base already at target")
            for point in route:
                remaining = max(0,max_steps-(self.environment.steps-before))
                r = self._base_servo(point,yaw,remaining)
                if not r["ok"]:
                    return r
            r["data"]["waypoints"] = [p.tolist() for p in route]
            actual = np.asarray(self.environment.raw["robot0_base_pos"][:2])
            requested_error = float(np.linalg.norm(actual-position))
            r["data"].update(requested_position=np.asarray(position).tolist(),
                              position=actual.tolist(),requested_error=requested_error)
            if not isinstance(target,str) and requested_error > .07:
                r["data"]["reason"] = "alternative_approach"
                return result(False,"Requested base waypoint is blocked; reached an alternative approach",r["data"])
            return r
        if isinstance(target, dict):
            if "position" in target:
                position = target["position"]
            else:
                position = self.environment.position(target["object"]) + np.asarray(target.get("offset", [0, 0, .15]))
        else:
            position = target
        rotation = target.get("rotation") if isinstance(target, dict) else None
        speed = target.get("speed",.5) if isinstance(target,dict) else .5
        if not isinstance(speed,(int,float)) or not .02 <= speed <= .5:
            raise ValueError("speed must be in [0.02,0.5] metres per second")
        tolerance = target.get("tolerance",.018) if isinstance(target,dict) else .018
        if not isinstance(tolerance,(int,float)) or not .001 <= tolerance <= .03:
            raise ValueError("tolerance must be in [0.001,0.03] metres")
        gripper = target.get("gripper") if isinstance(target,dict) else None
        if gripper is not None and gripper not in (-1,1):
            raise ValueError("gripper must be -1 (open) or 1 (close)")
        adjust_torso = target.get("adjust_torso",False) if isinstance(target,dict) else False
        if type(adjust_torso) is not bool:
            raise ValueError("adjust_torso must be boolean")
        if not adjust_torso:
            from .kinematics import pose_ik
            target_rotation=self._pose()[1] if rotation is None else np.asarray(rotation)
            if rotation is None and any(self.environment.grasped(obj) for obj in self.environment.env.objects):
                arm=self.environment.env.robots[0].composite_controller.part_controllers["right"]
                target_rotation=(arm.origin_ori if arm.input_ref_frame=="base" else np.eye(3))@arm.goal_ori
            plan=pose_ik(self.environment,np.asarray(position),target_rotation)
            if plan["position_error"]>.02 or plan["orientation_error"]>.12 or plan["joint_margin"]<.015:
                return result(False,"Cartesian target is unreachable or too close to a joint limit",dict(
                    backend="pose_ik",target=position,error=plan["position_error"],
                    orientation_error=plan["orientation_error"],joint_margin=plan["joint_margin"]))
        return self._servo(position, rotation=rotation, max_steps=max_steps, linear_step=speed,
                           tolerance=tolerance,gripper=gripper,adjust_torso=adjust_torso)

    def _verify_lift(self, object_name, initial_height, max_steps):
        env = self.environment
        contacts, relative_positions, origin_positions = [], [], []
        anchor=None
        if hasattr(env.env,"sim") and hasattr(env.env,"obj_body_id"):
            sim=env.env.sim;geoms=set(env.env.objects[object_name].contact_geoms)
            points=[]
            for contact in sim.data.contact[:sim.data.ncon]:
                names=[sim.model.geom_id2name(g) or "" for g in (contact.geom1,contact.geom2)]
                if geoms.intersection(names) and any(n.startswith("gripper") and "finger" in n for n in names):
                    points.append(contact.pos.copy())
            if points:
                body_rotation=sim.data.body_xmat[env.env.obj_body_id[object_name]].reshape(3,3)
                anchor=body_rotation.T@(np.mean(points,axis=0)-env.position(object_name))
        def measured():
            drift, speed = None, None
            if len(relative_positions)>=20:
                tail=np.asarray(relative_positions[-20:])
                times=np.arange(len(tail))/getattr(env.env,"control_freq",20)
                times-=times.mean()
                drift=float(np.max(np.ptp(tail,axis=0)))
                speed=float(np.linalg.norm(times@tail/(times@times)))
            stable=(len(relative_positions)>=40 and drift<.003 and speed<.0005)
            rise=float(env.position(object_name)[2]-initial_height)
            held=env.grasped(object_name) and stable and all(contacts[-20:]) and rise>.06
            return held,rise,drift,speed
        # Keep the same drift and contact thresholds while allowing a loaded
        # grasp to settle. Stop as soon as it passes, within the skill budget.
        for _ in range(min(180, env.remaining(), max(0,max_steps))):
            a = env.idle_action(); a[4] = 1; a[11] = 1
            env.step(a)
            contacts.append(env.grasped(object_name))
            hand_position,hand_rotation=self._pose()
            origin=env.position(object_name)
            origin_positions.append(hand_rotation.T@(origin-hand_position))
            if anchor is not None:
                body_rotation=env.env.sim.data.body_xmat[env.env.obj_body_id[object_name]].reshape(3,3)
                origin=origin+body_rotation@anchor
            relative_positions.append(hand_rotation.T@(origin-hand_position))
            if len(contacts)>=10 and not any(contacts[-10:]):break
            if len(contacts)>=60 and len(contacts)%10==0:
                held,rise,_,_=measured()
                if held or rise<=.06:break
        held,rise,drift,speed=measured()
        origin_speed=None
        if len(origin_positions)>=20:
            tail=np.asarray(origin_positions[-20:]);times=np.arange(len(tail))/getattr(env.env,"control_freq",20)
            times-=times.mean();origin_speed=float(np.linalg.norm(times@tail/(times@times)))
        return result(held,"Stable lift verified" if held else "No stable lift",
                      dict(backend="cartesian_servo",object=object_name,lift_height=rise,
                           hold_samples=len(relative_positions),relative_drift=drift,
                           drift_speed=speed,contact_anchor=anchor,object_origin_speed=origin_speed))

    def grasp(self, object_name: str, max_steps: int = 400, backend: str = "geometry", placement_target=None):
        """Grasp and verify a stable lift using geometry or the pretrained VLA controller."""
        if backend not in ("geometry","vla"):
            raise ValueError("backend must be geometry or vla")
        if type(max_steps) is not int or not 60 <= max_steps <= 1000:
            raise ValueError("max_steps must be in [60,1000]")
        if placement_target is not None and (backend!="geometry" or placement_target not in self.environment.fixtures or
                not hasattr(self.environment.fixtures[placement_target],"check_receptacle_placement_for_pouring")):
            raise ValueError("placement_target must name an appliance placement site and use geometry")
        other=[name for name in self.environment.env.objects
               if name!=object_name and self.environment.grasped(name)]
        if other:
            return result(False,"Release the held object before grasping another",dict(held_objects=other))
        if backend=="geometry":
            return self._record_grasp_outcome(object_name,self._grasp_geometry(object_name,max_steps,placement_target))
        self._last_grasp_plans.pop(object_name,None)
        env=self.environment
        other=[name for name in env.env.objects if name!=object_name and env.grasped(name)]
        if other:
            return result(False,"Release the held object before grasping another",dict(held_objects=other))
        initial_height=float(env.position(object_name)[2])
        label=env.env.get_obj_lang(object_name)
        instruction=f"Pick up the {label} and hold it."
        from .vla_tasks import resolve_task_label
        conditioning=resolve_task_label(env.task)
        self.vla.policy.reset()
        started=env.steps
        recent=[]
        generated_actions=0
        for _ in range(min(max_steps-40,env.remaining())):
            action=self.vla.policy.next_action(env.observe(),conditioning)
            env.step(action)
            generated_actions+=1
            hand_position,hand_rotation=self._pose()
            recent.append(hand_rotation.T@(env.position(object_name)-hand_position))
            recent=recent[-5:]
            if (env.grasped(object_name) and
                    env.position(object_name)[2]-initial_height>.08 and len(recent)==5 and
                    np.max(np.ptp(recent,axis=0))<.006):
                verified=self._verify_lift(object_name,initial_height,max_steps-(env.steps-started))
                verified["data"].update(backend="smolvla",instruction=instruction,model_task_label=conditioning,
                                        vla_actions=generated_actions)
                return self._record_grasp_outcome(object_name,verified)
        return self._record_grasp_outcome(object_name,result(False,"VLA grasp did not reach a stable lift",dict(
            backend="smolvla",object=object_name,instruction=instruction,model_task_label=conditioning,
            vla_actions=generated_actions,
            lift_height=float(env.position(object_name)[2]-initial_height))))

    def _record_grasp_outcome(self, name, outcome):
        if outcome["ok"]:
            self._unstable_grasps.discard(name)
        else:
            self._unstable_grasps.add(name)
            if outcome.get('message') in ('No stable lift','Finger closure made no opposing contact','Lost held object during Cartesian motion'):
                self._reject_current_grasp(name)
        return outcome

    def _grasp_geometry(self, object_name: str, max_steps: int = 400, placement_target=None):
        """Use object geometry to approach, close and lift; verify a stable physical grasp."""
        if type(max_steps) is not int or not 60 <= max_steps <= 1000:
            raise ValueError("max_steps must be in [60, 1000]")
        env = self.environment
        if env.grasped(object_name):
            started = env.steps
            initial_height = float(env.position(object_name)[2])
            lifted = self._servo(self._pose()[0]+[0,0,.10],max_steps=min(150,max_steps-40),
                gripper=1,linear_step=.25)
            if not lifted["ok"]:
                return lifted
            return self._verify_lift(object_name,initial_height,max_steps-(env.steps-started))
        start_steps = env.steps
        arm = env.env.robots[0].composite_controller.part_controllers["right"]
        if np.max(abs(arm.joint_pos-arm.initial_joint)) > .35:
            from .grasp_geometry import collision_pairs
            home_contacts = collision_pairs(env, arm.initial_joint)
            if home_contacts:
                current_contacts = collision_pairs(env, arm.joint_pos, gripper_open=None)
                if current_contacts:
                    return result(False, "The arm and its recovery pose are obstructed",
                                  dict(reason="arm_obstructed", robot_contacts=current_contacts,
                                       recovery_contacts=home_contacts))
                # The current pose is clear. Plan the grasp from here.
            else:
                if max_steps < 100:
                    return result(False,"Grasp needs arm recovery and a larger action budget")
                recovered = self.recover(max_steps=min(200,max_steps-80))
                if not recovered["ok"]:
                    return recovered
        initial_object_height = float(env.position(object_name)[2])
        obj = env.env.objects[object_name]
        body = env.env.obj_body_id[object_name]
        orientation = env.env.sim.data.body_xmat[body].reshape(3, 3)
        center = (obj.bottom_offset + obj.top_offset) / 2
        target = env.position(object_name) + orientation @ center
        label = env.env.get_obj_lang(object_name)
        extraction_front = None
        for fixture in env.fixtures.values():
            if type(fixture).__name__ == "Toaster" and fixture.check_slot_contact(env.env, object_name):
                top = target[2] + float(np.dot(abs(orientation[2]),obj.size))*.5
                rim = fixture.pos[2] + fixture.size[2]*.5
                target[2] = max(target[2],(top+rim)*.5)
                extraction_front = np.r_[env.raw["robot0_base_pos"][:2]-target[:2],0.]
                extraction_front /= np.linalg.norm(extraction_front)
                extent = float(np.dot(abs(orientation.T @ extraction_front),obj.size))
                target += extraction_front*extent*.35
        side_grasp = False
        opening_width = None
        if extraction_front is None:
            from .grasp_geometry import plan_grasp
            plan = plan_grasp(env, object_name, placement_target,rejected=self._rejected_grasps.get(object_name,()))
            if not plan["ok"]:
                if plan.get("search_limited"):
                    return result(False,"Grasp search reached its time budget before finding a feasible pose",dict(
                        plan,reason="grasp_search_limit"))
                if placement_target and plan.get("extraction_candidates",0):
                    return result(False,"Extraction is reachable, but no grasp also fits the destination. Use grasp without placement_target, set down on a clear support, then regrasp for the destination.",plan)
                return result(False,"No collision-free grasp from this base pose",plan)
            target,down,approach = plan["position"],plan["rotation"],plan["approach"]
            down_axis = plan["entry_axis"]
            side_grasp = plan["side"]
            opening_width = plan["opening_width"]
            local_position=orientation.T@(target-env.position(object_name))
            local_rotation=orientation.T@down
            self._last_grasp_plans[object_name]=dict(position=local_position.tolist(),rotation=local_rotation.tolist(),
                key=tuple(np.round(np.r_[local_position,local_rotation.ravel()],3)))
            if self.vla.context is not None:
                self.vla.context.record(dict(kind="grasp_plan",object=object_name,
                    position=target,rotation=down,width=plan["width"],side=side_grasp))
        else:
            axes = [(obj.size[i],orientation[:,i].copy()) for i in range(3) if abs(orientation[2,i]) < .5]
            x_axis = min(axes,key=lambda item:item[0])[1] if axes else self._pose()[1][:,0].copy()
            x_axis[2] = 0
            x_axis /= max(np.linalg.norm(x_axis), 1e-6)
            down_axis = (-extraction_front*np.sqrt(.75) + np.array([0.,0.,-.5])
                         if extraction_front is not None else np.array([0., 0., -1.]))
            x_axis -= down_axis*np.dot(x_axis,down_axis)
            x_axis /= max(np.linalg.norm(x_axis),1e-6)
            if extraction_front is None:
                target[2] += float(np.dot(abs(orientation[2]),obj.size))*.15
            down = np.column_stack((x_axis, np.cross(down_axis, x_axis), down_axis))
            alternate = down @ np.diag([-1., -1., 1.])
            current_rotation = self._pose()[1]
            if np.trace(current_rotation.T @ alternate) > np.trace(current_rotation.T @ down):
                down = alternate
            approach = target-down_axis*.10
        def motion_budget(reserve=80):
            # Each waypoint can use unused time from earlier waypoints. Keep
            # closure and hold verification inside the caller's total budget.
            return max(0,min(100,max_steps-(env.steps-start_steps)-reserve))
        if side_grasp:
            # Rotate and rise outside the object before entering confined space.
            outward=down_axis.copy();outward[2]=0.;outward/=np.linalg.norm(outward)
            preapproach=plan['preapproach']
            r=self._servo(preapproach,down,motion_budget(),tolerance=.004 if opening_width else .015,
                gripper=-1,adjust_torso=False,gripper_width=opening_width)
            if not r["ok"]:return r
        if not side_grasp and extraction_front is None:
            # Establish the grasp orientation above neighboring objects before
            # descending; simultaneous sideways travel and rotation can hit them.
            clearance=max(self._pose()[0][2],approach[2])
            for name,neighbor in env.env.objects.items():
                p=env.position(name)
                if np.linalg.norm(p[:2]-target[:2])<.30:
                    rmat=env.env.sim.data.body_xmat[env.env.obj_body_id[name]].reshape(3,3)
                    centre=p+rmat@((neighbor.bottom_offset+neighbor.top_offset)*.5)
                    top=centre[2]+float(np.dot(abs(rmat[2]),neighbor.size))*.5
                    clearance=max(clearance,top+.12)
            waypoint=approach.copy();waypoint[2]=clearance
            r=self._servo(waypoint,down,motion_budget(),tolerance=.004 if opening_width else .018,
                gripper=-1,adjust_torso=False,gripper_width=opening_width)
            if not r["ok"]:return r
        r = self._servo(approach, down, motion_budget(), tolerance=.003 if opening_width else .012,
                        gripper=-1,adjust_torso=False,gripper_width=opening_width)
        if not r["ok"]:
            return r
        r = self._servo(target, down, motion_budget(), tolerance=.004 if opening_width else .015,
                        linear_step=.10 if opening_width else .5,gripper=-1,
                        tracking_object=None if opening_width else object_name,
                        adjust_torso=False,gripper_width=opening_width)
        if not r["ok"]:
            return r
        target = self._pose()[0].copy()
        for _ in range(min(20, env.remaining(), max_steps - (env.steps - start_steps))):
            a = env.idle_action()
            a[4] = 1
            a[11] = 1
            env.step(a)
        target = self._pose()[0].copy()
        if not env.grasped(object_name):
            return result(False, "Finger closure made no opposing contact", dict(
                target=target, position=self._pose()[0], object=object_name, backend="cartesian_servo"))
        if self.vla.context is not None:
            import mujoco
            contact_data = []
            sim = env.env.sim
            for i in range(sim.data.ncon):
                contact = sim.data.contact[i]
                names = [sim.model.geom_id2name(g) or "" for g in (contact.geom1,contact.geom2)]
                if any(n.startswith("gripper") for n in names) and any(n in obj.contact_geoms for n in names):
                    wrench = np.zeros(6)
                    mujoco.mj_contactForce(sim.model._model,sim.data._data,i,wrench)
                    contact_data.append(dict(geoms=names,position=contact.pos.copy(),normal=contact.frame[:3].copy(),wrench=wrench))
            self.vla.context.record(dict(kind="grasp_contact",object=object_name,step=env.steps,
                eef=self._pose()[0],object_position=env.position(object_name),contacts=contact_data))
        if side_grasp:
            # Withdraw at the height checked for the entry pose. A tilted
            # approach can be reachable while a lower horizontal exit is not.
            withdrawal_height=max(.018,float(approach[2]-plan["position"][2]))
            r=self._servo(target+[0,0,withdrawal_height],down,motion_budget(60),tolerance=.008,gripper=1,adjust_torso=False)
            if not r["ok"]:return r
            r=self._servo(target-outward*plan['withdrawal_distance']+[0,0,withdrawal_height],down,motion_budget(60),gripper=1,adjust_torso=False)
            if not r["ok"]:return r
            target=self._pose()[0].copy()
        lift = target + [0, 0, .16]
        if extraction_front is not None:
            r = self._servo(target+[0,0,.095], down, motion_budget(60),
                            gripper=1, linear_step=.15)
            if not r["ok"]:
                return r
            lift += extraction_front*.14
        from robocasa.utils import object_utils as OU
        for fixture in env.fixtures.values():
            if type(fixture).__name__ == "Sink" and OU.point_in_fixture(target, fixture, only_2d=True):
                lift[2] = max(lift[2], fixture.pos[2] + .12)
        lifted = self._servo(lift, down, motion_budget(60), gripper=1)
        if not lifted["ok"]:
            return lifted
        return self._verify_lift(object_name,initial_object_height,max_steps-(env.steps-start_steps))

    def place(self, object_name: str, target, max_steps: int = 400):
        """Place into a named receptacle/fixture, or on {fixture, near, radius} beside an object."""
        if type(max_steps) is not int or not 30 <= max_steps <= 1000:
            raise ValueError("max_steps must be in [30, 1000]")
        env = self.environment
        start_steps = env.steps
        xy = target.get("position") if isinstance(target,dict) else None
        near = target.get("near") if isinstance(target, dict) else None
        radius = target.get("radius", .25) if isinstance(target, dict) else .25
        if isinstance(target, dict):
            if set(target)-{"fixture", "near", "radius", "position"} or (near is None)==(xy is None):
                raise ValueError("Placement dictionary requires fixture and either near or position [world_x,world_y]")
            target = target["fixture"]
            if target not in env.fixtures:
                raise ValueError("Unknown placement fixture")
        from robocasa.models.fixtures import Counter
        on_surface=target in env.fixtures and isinstance(env.fixtures[target],Counter)
        predicate = (f"on:{object_name}:{target}" if near or xy is not None or on_surface else
            f"in:{object_name}:{target}" if target in env.env.objects else f"inside:{object_name}:{target}")
        def placed():
            return env.condition(predicate) and (near is None or
                np.linalg.norm(env.position(object_name)[:2]-env.position(near)[:2]) <= radius+.02) and (xy is None or
                np.linalg.norm(env.position(object_name)[:2]-np.asarray(xy))<.06)
        if placed():
            return result(True, "Already placed", dict(backend="cartesian_servo"))
        if not env.grasped(object_name):
            return result(False, "Object is not held", dict(object=object_name))
        placement_height=.55
        release_height=.015
        placement_angle_tolerance=None
        support_margin=.008
        if target in env.fixtures:
            fixture = env.fixtures[target]
            if getattr(fixture, "door_joint_names", []) and env.condition(f"closed:{target}"):
                return result(False, "Open the fixture before placement", dict(predicate=f"open:{target}"))
            if hasattr(fixture, "check_receptacle_placement_for_pouring"):
                from .placement import upright_alignment_pose, appliance_placement_goals, APPLIANCE_RELEASE_HEIGHT, APPLIANCE_SUPPORT_MARGIN
                release_height=APPLIANCE_RELEASE_HEIGHT
                placement_angle_tolerance=.008
                support_margin=APPLIANCE_SUPPORT_MARGIN
                position,rotation=self._pose()
                initial_object_rotation=env.env.sim.data.body_xmat[env.env.obj_body_id[object_name]].reshape(3,3).copy()
                goals=appliance_placement_goals(env,object_name,fixture,position,rotation,allow_settling=True)
                if not goals:
                    site=env.env.sim.model.site_name2id(fixture.naming_prefix+"receptacle_place_site")
                    floor=env.env.sim.data.site_xpos[site]
                    outward=np.asarray(env.raw["robot0_base_pos"][:2])-floor[:2]
                    distance=np.linalg.norm(outward)
                    if .1<distance<.55:
                        outward/=distance
                        return result(False,"Low placement is obstructed from this close base pose; retreat before retrying",dict(
                            reason="base_adjustment_needed",base_position=floor[:2]+outward*.60,
                            yaw=float(np.arctan2(-outward[1],-outward[0]))))
                    from .placement import staging_targets
                    self._reject_current_grasp(object_name)
                    return result(False,"This grasp cannot reach upright appliance placement; set it on a clear counter and regrasp",dict(
                        reason="regrasp_needed",support_surfaces=[name for name,fx in env.fixtures.items() if isinstance(fx,Counter)],
                        staging_targets=staging_targets(env,object_name)))
                alignment=(dict(position=position,rotation=rotation) if goals[0].get("settling") else
                           upright_alignment_pose(env,object_name,position,rotation,goals[0]["rotation"]))
                if alignment is None:
                    return result(False,"Placement orientation requires a different base position",dict(
                        reason="orientation_unreachable",position=position))
                if np.linalg.norm(alignment["position"]-position)>.015:
                    shifted=self._servo(alignment["position"],rotation,min(80,max_steps-60),
                        gripper=1,adjust_torso=False,linear_step=.15,orientation_tolerance=placement_angle_tolerance)
                    if not shifted["ok"]:return shifted
                from .kinematics import pose_ik
                alignment_path=pose_ik(env,alignment["position"],alignment["rotation"])["joint_path"]
                alignment_started=env.steps
                for index,waypoint in enumerate(alignment_path):
                    allowance=min(140-(env.steps-alignment_started),max_steps-(env.steps-start_steps)-60)
                    allowance=max(1,allowance//(len(alignment_path)-index))
                    aligned=self._servo(waypoint["position"],waypoint["rotation"],allowance,
                        gripper=1,adjust_torso=False,angular_step=.10,tolerance=.008,
                        orientation_tolerance=placement_angle_tolerance)
                    if not aligned["ok"]:return aligned
                # Finger contact can retain the object while allowing a small
                # pivot. Correct its measured pose before entering tight space.
                intended_object_rotation=np.asarray(goals[0]['rotation'])@rotation.T@initial_object_rotation
                measured_target=env.position(object_name).copy()
                corrected=self._servo(self._pose()[0],self._pose()[1],
                    max(0,min(90,max_steps-(env.steps-start_steps)-120)),gripper=1,
                    adjust_torso=False,linear_step=.08,angular_step=.10,tolerance=.002,
                    orientation_tolerance=placement_angle_tolerance,
                    held_pose=(object_name,measured_target,intended_object_rotation))
                if not corrected['ok']:return corrected
                placement_height=float(self._pose()[0][2]-env.raw["robot0_base_pos"][2])
            obj = env.env.objects[object_name]
            if xy is not None:
                from .placement import support_point
                floor=support_point(env,object_name,fixture,xy)
            elif near:
                from .placement import nearby_support_point
                floor = nearby_support_point(env, object_name, fixture, near, radius)
            elif hasattr(fixture, "check_receptacle_placement_for_pouring"):
                from .placement import appliance_support_point
                floor = appliance_support_point(env, fixture)
            else:
                regions = fixture.get_reset_regions(env.env)
                regions = [r for r in regions.values() if min(r["size"]) > max(obj.size[:2]) + .02]
                if not regions:
                    return result(False, "No sufficiently large placement region")
                from robocasa.utils.object_utils import get_pos_after_rel_offset
                from scipy.spatial.transform import Rotation
                fixture_rotation = Rotation.from_euler("z",fixture.rot).as_matrix()
                relative_base = fixture_rotation.T @ (np.asarray(env.raw["robot0_base_pos"])-fixture.pos)
                candidates = []
                for region in regions:
                    offset = np.asarray(region["offset"]).copy()
                    clearance = np.maximum(0.,(np.asarray(region["size"])-max(obj.size[:2]))*.5-.02)
                    offset[:2] += np.clip(relative_base[:2]-offset[:2],-clearance,clearance)
                    candidates.append(get_pos_after_rel_offset(fixture,offset))
                floor = min(candidates, key=lambda p: abs(p[2] - 1.0))
            destination = floor.copy()
            object_rotation=env.env.sim.data.body_xmat[env.env.obj_body_id[object_name]].reshape(3,3)
            centre=(obj.bottom_offset+obj.top_offset)*.5
            bottom=float((object_rotation@centre)[2]-.5*np.dot(abs(object_rotation[2]),obj.size))
            destination[2] += -bottom + release_height
            approach_offset = np.r_[env.raw["robot0_base_pos"][:2] - destination[:2], 0.]
            approach_offset /= max(np.linalg.norm(approach_offset), 1e-6)
            from scipy.spatial.transform import Rotation
            fixture_rotation=Rotation.from_euler("z",fixture.rot).as_matrix()
            boundary=float(np.dot(fixture.pos-floor,approach_offset)+
                np.dot(abs(fixture_rotation.T@approach_offset),fixture.size)*.5)
            approach_offset *= np.clip(boundary+.08,.12,.4)
            if near or xy is not None or on_surface:
                approach_offset = np.array([0., 0., .14])
        else:
            destination = env.position(target)
            destination[2] += float(env.env.objects[target].size[2]) * .5 + .07
            approach_offset = np.array([0., 0., .12])
        offset = self._pose()[0] - env.position(object_name)
        destination += offset
        if target in env.fixtures:
            from .placement import support_clearance
            extra=support_clearance(env,destination,floor,margin=support_margin)
            if extra>.12:
                return result(False,"Gripper blocks the support; choose another grasp",dict(clearance=extra))
            destination[2]+=extra
        if target in env.fixtures and near is None and xy is None and not on_surface:
            # Avoid retracting a low, loaded wrist into the mobile base.
            horizontal=destination[:2]-np.asarray(env.raw["robot0_base_pos"][:2])
            available=max(0.,float(np.linalg.norm(horizontal))-.30)
            length=float(np.linalg.norm(approach_offset))
            if length>available and length>0:
                approach_offset*=available/length
        placement_rotation=self._pose()[1]
        if target in env.fixtures and hasattr(env.fixtures[target],"check_receptacle_placement_for_pouring"):
            from .placement import reachable_placement_approach
            approach=reachable_placement_approach(env,object_name,destination,placement_rotation,approach_offset,
                                                 front=-fixture_rotation[:,1])
            if approach is None:
                from .placement import staging_targets
                self._reject_current_grasp(object_name)
                return result(False,"The measured grasp no longer fits the placement; set down and choose another pinch",dict(
                    reason="regrasp_needed",failure_stage="placement_approach",staging_targets=staging_targets(env,object_name),
                    rejected_grasps=len(self._rejected_grasps.get(object_name,()))))
            approach_offset=approach-destination
        if self.vla.context is not None:
            self.vla.context.record(dict(kind="placement_plan",object=object_name,target=target,
                position=destination,approach=destination+approach_offset,relative_height=placement_height))
        def placement_budget(reserve):
            remaining=max(0,max_steps-(env.steps-start_steps))
            reserve=min(reserve,remaining//2) if reserve>3 else min(reserve,remaining)
            return min(160,remaining-reserve)
        speed = .08 if placement_angle_tolerance else .5
        def object_goal(point):
            if placement_angle_tolerance is None:return None
            return (object_name,point+env.position(object_name)-self._pose()[0],
                    env.env.sim.data.body_xmat[env.env.obj_body_id[object_name]].reshape(3,3).copy())
        final_object_goal=object_goal(destination)
        approach_object_goal=object_goal(destination+approach_offset)
        r = self._servo(destination + approach_offset, placement_rotation,max_steps=placement_budget(120),linear_step=speed,relative_height=placement_height,
                        tolerance=.022 if placement_angle_tolerance else .018,
                        adjust_torso=placement_angle_tolerance is None,orientation_tolerance=.05 if placement_angle_tolerance else None,held_pose=approach_object_goal)
        if not r["ok"]:
            if r.get('message')=="Lost held object during Cartesian motion":self._reject_current_grasp(object_name)
            return r
        r = self._servo(destination, placement_rotation,max_steps=placement_budget(85),linear_step=speed,
                        relative_height=placement_height,tolerance=.002 if placement_angle_tolerance else .006,
                        adjust_torso=placement_angle_tolerance is None,orientation_tolerance=placement_angle_tolerance,held_pose=final_object_goal)
        if not r["ok"]:
            lost = r.get('message') == "Lost held object during Cartesian motion"
            if lost:
                self._reject_current_grasp(object_name)
            ready_to_release = False
            if (final_object_goal is not None and r.get("message") == "Cartesian target not reached"
                    and env.grasped(object_name)):
                from .placement import near_appliance_release
                ready_to_release = near_appliance_release(
                    env, object_name, fixture, floor, final_object_goal[1], r["data"]["orientation_error"])
            if not (ready_to_release or lost and placed()):
                return r
        landing_attempted = False
        if final_object_goal is not None and env.grasped(object_name):
            from .placement import appliance_landing_goal
            landing = appliance_landing_goal(env, object_name, floor)
            allowance = min(55, env.remaining(), max_steps - (env.steps - start_steps) - 40)
            if landing is not None and allowance > 0:
                wrist, object_target, object_rotation = landing
                landing_attempted = True
                lowered = self._servo(wrist, self._pose()[1], allowance, gripper=1, adjust_torso=False,
                                      linear_step=.05, tolerance=.003, orientation_tolerance=.025,
                                      held_pose=(object_name, object_target, object_rotation))
                if not lowered["ok"] and not (placed() and env.condition(f"on:{object_name}:{target}")):
                    return lowered
        for release_step in range(min(20, env.remaining(), max_steps-(env.steps-start_steps))):
            a = env.idle_action()
            a[4] = 1 if release_step else -1
            a[11] = -1
            env.step(a)
        retreat_offset = approach_offset * max(1., .30/max(np.linalg.norm(approach_offset),1e-6))
        if target in env.fixtures and hasattr(env.fixtures[target],"check_receptacle_placement_for_pouring"):
            backward=env.raw["robot0_base_pos"][:2]-destination[:2]
            backward/=max(np.linalg.norm(backward),1e-6)
            retreat_offset=np.r_[backward*.18,.16]
        if target in env.env.objects or near or xy is not None or on_surface:
            backward = env.raw["robot0_base_pos"][:2]-destination[:2]
            backward /= max(np.linalg.norm(backward),1e-6)
            retreat_offset = np.r_[backward*.22,.24]
        withdrawn = self._servo(destination + retreat_offset, placement_rotation,max_steps=placement_budget(3), gripper=-1,relative_height=placement_height,
                                adjust_torso=placement_angle_tolerance is None)
        stable = 0
        for _ in range(min(20, env.remaining(), max_steps - (env.steps - start_steps))):
            a = env.idle_action(); a[4] = 1
            env.step(a)
            stable = stable + 1 if placed() else 0
            if stable >= 3:
                break
        achieved = placed()
        if landing_attempted and stable >= 3 and achieved and not withdrawn["ok"]:
            from robocasa.utils.object_utils import gripper_obj_far
            if (env.condition(f"on:{object_name}:{target}") and gripper_obj_far(env.env, object_name)
                    and not env.summary()["robot_contacts"]):
                withdrawn = result(True, "Arm cleared the supported object", dict(motion=withdrawn))
        return result(achieved and withdrawn["ok"],
                      "Placement verified" if achieved and withdrawn["ok"] else
                      ("Object placed but arm withdrawal failed" if achieved else "Placement not reached"),
                      dict(predicate=predicate, predicate_satisfied=env.condition(predicate),
                           target_position_satisfied=achieved,actual_position=env.position(object_name),
                           position_error=None if xy is None else float(np.linalg.norm(env.position(object_name)[:2]-xy)),
                           withdrawal=withdrawn, backend="cartesian_servo"))

    def _door(self, target, opening, max_steps, joint_name=None):
        from scipy.spatial.transform import Rotation
        if type(max_steps) is not int or not 30 <= max_steps <= 1200:
            raise ValueError("max_steps must be in [30,1200]")
        env = self.environment
        fixture = env.fixtures[target]
        names = list(getattr(fixture, "_fridge_door_joint_names", fixture.door_joint_names))
        if joint_name is not None:
            if joint_name not in names:
                raise ValueError("joint_name must identify a door joint of the requested fixture")
            names = [joint_name]
        predicate = f"{'open' if opening else 'closed'}:{target}"
        if env.condition(predicate):
            return result(True, "Door already in requested state", dict(predicate=predicate))
        if any(env.grasped(obj) for obj in env.env.objects):
            return result(False, "Release the held object before operating a door")
        sim = env.env.sim
        started = env.steps
        def budget(n):
            return max(0, min(n, max_steps-(env.steps-started), env.remaining()))
        for name in names:
            jid = sim.model.joint_name2id(name)
            if sim.model.jnt_type[jid] != 3:
                return result(False, "Door skill requires a hinge joint")
            qid = sim.model.jnt_qposadr[jid]
            limits = sim.model.jnt_range[jid]
            closed = float(limits[np.argmin(abs(limits))])
            opened = float(limits[np.argmax(abs(limits))])
            destination = opened*.96 if opening else closed
            q = float(sim.data.qpos[qid])
            normalized = (q-closed)/(opened-closed)
            if normalized >= .9 if opening else normalized <= .005:
                continue
            door_body = sim.model.jnt_bodyid[jid]
            handles = []
            for gid in range(sim.model.ngeom):
                gn = sim.model.geom_id2name(gid) or ""
                if "handle" not in gn.lower() or not (sim.model.geom_contype[gid] or sim.model.geom_conaffinity[gid]):
                    continue
                body = sim.model.geom_bodyid[gid]
                while body and body != door_body:
                    body = sim.model.body_parentid[body]
                if body == door_body:
                    handles.append(gid)
            if not handles:
                return result(False, "No physical handle geometry found", dict(joint=name))
            gid = max(handles, key=lambda g: np.max(sim.model.geom_size[g]))
            def handle_position():
                point = sim.data.geom_xpos[gid].copy()
                long_axis = int(np.argmax(sim.model.geom_size[gid]))
                direction = sim.data.geom_xmat[gid].reshape(3,3)[:,long_axis]
                half_length = float(sim.model.geom_size[gid,long_axis])
                if abs(direction[2]) > .7 and half_length > .10:
                    height = env.raw["robot0_base_pos"][2]+.60
                    distance = np.clip((height-point[2])/direction[2],
                                       -half_length+.06,half_length-.06)
                    point += direction*distance
                return point
            axis = sim.data.xaxis[jid].copy()
            anchor = sim.data.xanchor[jid].copy()
            handle = handle_position()
            radial = handle-anchor
            outward = np.cross(axis,radial)
            outward /= np.linalg.norm(outward)
            outward *= 1 if np.dot(outward,handle-fixture.pos)>0 else -1
            front = Rotation.from_rotvec(-axis*q).apply(outward)
            z_axis = -outward
            x_axis = np.cross(axis,z_axis)
            x_axis /= np.linalg.norm(x_axis)
            rotation = np.column_stack((x_axis,np.cross(z_axis,x_axis),z_axis))
            from .navigation import plan_route
            route_error = None
            hinge_side = anchor[:2]-handle[:2]
            hinge_side /= max(np.linalg.norm(hinge_side),1e-6)
            for distance in (.45,.55,.65,.35):
                base = handle[:2]+outward[:2]*distance
                if opening:
                    base += hinge_side*.20
                yaw = float(np.arctan2(handle[1]-base[1],handle[0]-base[0]))
                try:
                    route = plan_route(env,base,yaw,goal_only=True)
                    base = route[-1]
                    yaw = float(np.arctan2(handle[1]-base[1],handle[0]-base[0]))
                    route_error = None
                    break
                except ValueError as exc:
                    route_error = str(exc)
            if route_error is not None:
                return result(False,route_error,dict(backend="navigation"))
            moved = self.move(dict(base_position=base,yaw=yaw), max_steps=max(1,budget(450)))
            if not moved["ok"] and moved["data"].get("reason") != "alternative_approach":
                return moved
            arm = env.env.robots[0].composite_controller.part_controllers["right"]
            if np.max(abs(arm.joint_pos-arm.initial_joint)) > .35:
                if budget(180) < 30:
                    return result(False,"Insufficient budget to recover before handle approach")
                recovered = self.recover(max_steps=budget(180))
                if not recovered["ok"]:
                    return recovered
            live_q = float(sim.data.qpos[qid])
            turn = Rotation.from_rotvec(axis*(live_q-q)).as_matrix()
            rotation = turn @ rotation
            outward = turn @ outward
            handle = handle_position()
            alternate = rotation @ np.diag([-1.,-1.,1.])
            if np.trace(self._pose()[1].T @ alternate) > np.trace(self._pose()[1].T @ rotation):
                rotation = alternate
            from .kinematics import pose_ik
            candidates = []
            for angle in (0.,-.5,.5):
                candidate = Rotation.from_rotvec(rotation[:,0]*angle).as_matrix()@rotation
                checks = [pose_ik(env,p,candidate) for p in (handle+outward*.13,handle)]
                if all(check["position_error"]<.01 and check["orientation_error"]<.08 for check in checks):
                    candidates.append((min(check["joint_margin"] for check in checks),candidate))
            if not candidates:
                return result(False,"No reachable handle grasp orientation",dict(backend="pose_ik",joint=name))
            rotation = max(candidates,key=lambda candidate:candidate[0])[1]
            # Offset the open gripper away from a neighboring handle. Closing
            # while centering on the selected handle leaves room for the outer
            # finger in the gap between the two handles.
            grasp_offset = np.zeros(3)
            for other in range(sim.model.ngeom):
                other_name = sim.model.geom_id2name(other) or ""
                if other in handles or "handle" not in other_name or not sim.model.geom_contype[other]:
                    continue
                long_axis = int(np.argmax(sim.model.geom_size[other]))
                direction = sim.data.geom_xmat[other].reshape(3,3)[:,long_axis]
                if abs(direction[2]) < .7:
                    continue
                centre = sim.data.geom_xpos[other]
                half_length = sim.model.geom_size[other,long_axis]
                nearest = centre+direction*np.clip(np.dot(handle-centre,direction),-half_length,half_length)
                if np.linalg.norm(nearest-handle)<.10:
                    grasp_offset = -np.sign(np.dot(nearest-handle,rotation[:,0]))*rotation[:,0]*.005
                    break
            reached = self._servo(handle+outward*.13+grasp_offset,rotation,budget(80),
                                  tolerance=.01,gripper=-1,adjust_torso=False)
            if not reached["ok"]:
                return reached
            # Contact during navigation can move a passive door. Update the
            # grasp frame immediately before insertion into the handle gap.
            current_q = float(sim.data.qpos[qid])
            turn = Rotation.from_rotvec(axis*(current_q-live_q)).as_matrix()
            rotation, outward, grasp_offset = turn@rotation,turn@outward,turn@grasp_offset
            handle = handle_position()
            thickness = np.dot(abs(sim.data.geom_xmat[gid].reshape(3,3).T@outward),sim.model.geom_size[gid])
            grasp_position = handle-outward*min(.008,thickness)+grasp_offset
            reached = self._servo(grasp_position,rotation,budget(90),tolerance=.008,
                                  gripper=-1,adjust_torso=False,linear_step=.08)
            if not reached["ok"]:
                return reached
            if budget(1):
                brake = env.idle_action(); brake[11] = -1
                env.step(brake)
            for _ in range(budget(20)):
                a = env.idle_action(); a[4] = 1; a[11] = 1
                env.step(a)
            gripper = env.env.robots[0].gripper["right"]
            groups = [gripper.important_geoms[s] for s in ("left_finger","right_finger")]
            if opening and not env.env._check_grasp(groups,[sim.model.geom_id2name(g) for g in handles]):
                return result(False,"Handle grasp not established",dict(joint=name))
            initial_q = float(sim.data.qpos[qid])
            handle = sim.data.geom_xpos[gid].copy()
            radial = self._pose()[0]-anchor
            rotation = self._pose()[1]
            initial_base = np.asarray(env.raw["robot0_base_pos"]).copy()
            arm = env.env.robots[0].composite_controller.part_controllers["right"]
            initial_yaw = Rotation.from_matrix(arm.origin_ori).as_euler("xyz")[2]
            outward = Rotation.from_rotvec(axis*initial_q).apply(front)
            stagnant = 0
            failure_reason = None
            for _ in range(24):
                if budget(51) < 51:
                    break
                current_q = float(sim.data.qpos[qid])
                if self.vla.context is not None:
                    self.vla.context.record(dict(kind="door_progress",joint=name,opening=opening,
                        joint_position=current_q,step=env.steps,eef=self._pose()[0],
                        base=env.raw["robot0_base_pos"],
                        handle_grasped=env.env._check_grasp(groups,[sim.model.geom_id2name(g) for g in handles]),
                        robot_contacts=env.summary().get("robot_contacts",[]),
                        arm_joints=env.env.robots[0].composite_controller.part_controllers["right"].joint_pos.copy()))
                normalized = (current_q-closed)/(opened-closed)
                if normalized >= .92 if opening else normalized <= .004:
                    break
                increment = .10 if opening else .15
                next_q = current_q + np.clip(destination-current_q,-increment,increment)
                if not opening and abs(next_q-closed) < .02:
                    next_q = closed-np.sign(opened-closed)*.02
                turn = Rotation.from_rotvec(axis*(next_q-initial_q)).as_matrix()
                p = anchor + turn @ radial
                normal = turn @ outward
                desired_yaw = initial_yaw+axis[2]*(next_q-initial_q)
                desired_base = (anchor+turn@(initial_base-anchor))[:2]
                try:
                    desired_base = plan_route(env,desired_base,desired_yaw,goal_only=True)[-1]
                except ValueError as exc:
                    failure_reason = f"Door arc has no free base pose: {exc}"
                    break
                motion = self._servo(p,turn@rotation,budget(40 if opening else 24),tolerance=.012,gripper=1,
                            base_target=desired_base,base_yaw=desired_yaw,adjust_torso=False,
                            linear_step=.08 if opening else .5,base_speed=.08 if opening else .2,
                            base_turn_speed=.15 if opening else .35,
                            held_geoms=[sim.model.geom_id2name(g) for g in handles] if opening else None)
                if motion["message"] == "Lost handle contact during motion":
                    failure_reason = motion["message"]
                    break
                base_contacts = [pair for pair in env.summary().get("robot_contacts",[]) if
                    any(n.startswith("mobilebase0_") or n=="robot0_link0_collision" for n in pair)
                    and not all(n.startswith(("robot0_","mobilebase0_","gripper0_")) for n in pair)]
                if base_contacts:
                    failure_reason = f"Base contact: {base_contacts}"
                    break
                progress = abs(float(sim.data.qpos[qid])-current_q)
                stagnant = stagnant+1 if progress < .006 else 0
                if stagnant >= 3:
                    failure_reason = "Door stopped moving"
                    break
            for _ in range(budget(10)):
                a = env.idle_action(); a[4] = 1; a[11] = -1
                env.step(a)
            normal = Rotation.from_rotvec(axis*float(sim.data.qpos[qid])).apply(front)
            self._servo(self._pose()[0]+normal*.12,max_steps=budget(40),gripper=-1)
            normalized = (float(sim.data.qpos[qid])-closed)/(opened-closed)
            reached_joint = normalized >= .90 if opening else normalized <= .005
            if not reached_joint:
                return result(False,"Door joint target not reached",dict(predicate=predicate,joint=name,
                              joint_position=float(sim.data.qpos[qid]),reason=failure_reason))
        whole_fixture = env.condition(predicate)
        return result(True if joint_name is not None else whole_fixture,"Door joint state checked",
                      dict(predicate=predicate,predicate_satisfied=whole_fixture,joint=joint_name,backend="hinge_servo"))

    def open(self, target: str, max_steps: int = 600, joint_name=None):
        """Open all fixture doors or one observed door joint, following its hinge physically."""
        return self._door(target,True,max_steps,joint_name)

    def close(self, target: str, max_steps: int = 600, joint_name=None):
        """Close all fixture doors or one observed door joint, following its hinge physically."""
        return self._door(target,False,max_steps,joint_name)

    def press(self, target: str, control: str = "start", max_steps: int = 250):
        """Physically press an appliance start/stop button or lever; check its state."""
        if type(max_steps) is not int or not 30 <= max_steps <= 1000:
            raise ValueError("max_steps must be in [30,1000]")
        if control not in ("start","stop","lever"):
            raise ValueError("control must be start, stop, or lever")
        env = self.environment
        if any(env.grasped(obj) for obj in env.env.objects):
            return result(False,"Release the held object before pressing a control")
        fixture = env.fixtures[target]
        sim = env.env.sim
        start = env.steps
        def budget(n):
            return max(0,min(n,max_steps-(env.steps-start),env.remaining()))
        if control == "lever":
            joints = [v for k,v in getattr(fixture,"_joint_names",{}).items() if k.startswith("lever_")]
            if not joints:
                return result(False,"No lever joint found")
            jid = sim.model.joint_name2id(joints[0])
            body = sim.model.jnt_bodyid[jid]
            geoms = [g for g in range(sim.model.ngeom) if sim.model.geom_bodyid[g] == body
                     and (sim.model.geom_contype[g] or sim.model.geom_conaffinity[g])
                     and "lever" in (sim.model.geom_id2name(g) or "").lower()]
            if not geoms:
                return result(False,"No physical lever geometry found")
            gid = max(geoms,key=lambda g: np.prod(sim.model.geom_size[g]))
            limits = sim.model.jnt_range[jid]
            final_q = limits[np.argmax(abs(limits))]
            q = sim.data.qpos[sim.model.jnt_qposadr[jid]]
            direction = sim.data.xaxis[jid]*np.sign(final_q-q)
            p = sim.data.geom_xpos[gid].copy()
            goal = p + sim.data.xaxis[jid]*(final_q-q) - direction*.005
        else:
            names = getattr(fixture, "_"+control+"_button_names", [])
            candidates = ([fixture.naming_prefix+name for name in names] if names else
                          [f"{fixture.name}_{control}_button"])
            try:
                gids = [sim.model.geom_name2id(name) for name in candidates]
            except ValueError:
                return result(False,"No physical button geometry found",dict(control=control))
            gid = min(gids,key=lambda g: np.linalg.norm(sim.data.geom_xpos[g]-self._pose()[0]))
            p = sim.data.geom_xpos[gid].copy()
            normal = sim.data.geom_xmat[gid].reshape(3,3)[:,np.argmin(sim.model.geom_size[gid])].copy()
            front = np.asarray(env.raw["robot0_base_pos"])-p
            normal *= 1 if np.dot(normal,front)>0 else -1
            direction = -normal
            goal = p - direction*.005
        tool_axis = direction.copy()
        if control == "lever":
            forward = np.r_[p[:2]-env.raw["robot0_base_pos"][:2],0.]
            forward /= np.linalg.norm(forward)
            tool_axis = direction*np.sqrt(.75) + forward*.5
        x_axis = self._pose()[1][:,0].copy()
        x_axis -= tool_axis*np.dot(x_axis,tool_axis)
        if np.linalg.norm(x_axis)<.1:
            x_axis = np.cross([0,0,1],tool_axis)
        x_axis /= np.linalg.norm(x_axis)
        rotation = np.column_stack((x_axis,np.cross(tool_axis,x_axis),tool_axis))
        approach_distance = .03 if control == "lever" else .12
        approach=p-direction*approach_distance
        if control!="lever":
            from .contact_geometry import button_press_plan
            plan=button_press_plan(env,gids)
            if plan is None:
                return result(False,"No reachable button contact pose; face the control from its front",dict(
                    reason="base_adjustment_needed",base_position=(p-direction*.60)[:2],
                    yaw=float(np.arctan2(direction[1],direction[0]))))
            goal,approach,rotation,direction=(plan[k] for k in ("goal","approach","rotation","direction"))
            if self.vla.context is not None:
                self.vla.context.record(dict(kind="button_plan",target=target,goal=goal,approach=approach,rotation=rotation))
        if control == "lever":
            approached = self._servo(approach, rotation, budget(90), gripper=1, adjust_torso=True)
        else:
            from .kinematics import pose_ik
            waypoints = pose_ik(env, approach, rotation)["joint_path"]
            approach_budget = min(145, max_steps - min(50, max_steps // 2))
            for index, waypoint in enumerate(waypoints):
                allowance = budget(approach_budget - (env.steps - start)) // (len(waypoints) - index)
                approached = self._servo(waypoint["position"], waypoint["rotation"], allowance,
                                         tolerance=.02, gripper=1, adjust_torso=False, linear_step=.30)
                if not approached["ok"]:
                    break
        if not approached["ok"]:
            if control!="lever":
                approached["data"].update(reason="base_adjustment_needed",
                    base_position=(goal-direction*.60)[:2],
                    yaw=float(np.arctan2(direction[1],direction[0])))
            return approached
        def activated():
            return env.condition(f"on:{target}") == (control != "stop")

        pressed = self._servo(goal,rotation,budget(100),tolerance=.003 if control=="lever" else .001,
                              gripper=1,adjust_torso=control=="lever",stop_when=activated if control!="lever" else None)
        achieved = activated()
        withdrawal_distance = .12 if control == "lever" else .20
        withdrawn = self._servo(self._pose()[0]-direction*withdrawal_distance,rotation,budget(50),gripper=-1)
        if achieved and control != "lever" and hasattr(fixture, "check_receptacle_placement_for_pouring"):
            from robocasa.utils.object_utils import gripper_obj_far
            for name in env.env.objects:
                if env.condition(f"inside:{name}:{target}") and not gripper_obj_far(env.env, name):
                    position, frame = self._pose()
                    delta = position - env.position(name)
                    goal = env.position(name) + delta * (.28 / max(np.linalg.norm(delta), 1e-9))
                    withdrawn = self._servo(goal, frame, budget(35), gripper=-1, adjust_torso=False)
                    break
        return result(achieved and withdrawn["ok"],
                      ("Appliance state checked" if achieved else "Appliance state did not change")
                      if withdrawn["ok"] else "Arm withdrawal failed after pressing",
                      dict(backend="contact_servo",predicate=f"on:{target}",
                           predicate_satisfied=achieved,motion=pressed,withdrawal=withdrawn))

    def wait_until(self, condition: str, max_steps: int = 1000):
        """Advance simulation with zero motion until a predicate holds or the step limit expires."""
        if type(max_steps) is not int or not 0 <= max_steps <= 3000:
            raise ValueError("max_steps must be in [0, 3000]")
        self.environment.condition(condition)
        self.vla.policy.reset()
        held=any(value for key,value in self.environment.summary().get("predicates",{}).items()
                 if key.startswith("grasped:"))
        for step in range(min(max_steps, self.environment.remaining())):
            if self.environment.condition(condition):
                break
            a = self.environment.idle_action(); a[4] = 1 if held or step else -1
            self.environment.step(a)
        achieved = self.environment.condition(condition)
        return result(achieved, "Condition reached" if achieved else "Wait limit reached",
                      dict(predicate=condition, backend="idle_control"))

    def register(self, registry):
        for name in ("observe", "move", "grasp", "place", "open", "close", "press", "recover", "wait_until"):
            registry.register(name, getattr(self, name))
        registry.register("call_vla", self.vla.call_vla)

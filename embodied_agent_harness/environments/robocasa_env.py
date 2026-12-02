"""Official RoboCasa tasks and the released SmolVLA observation/action contract."""
import hashlib
import json
import os
from pathlib import Path
import random
import time
import numpy as np

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
TASKS = ("GetToastedBread", "PrepareCoffee", "RecycleBottlesByType")
STATE_KEYS = ("robot0_base_pos", "robot0_base_quat", "robot0_base_to_eef_pos",
              "robot0_base_to_eef_quat", "robot0_gripper_qpos")


class EpisodeLimit(RuntimeError):
    pass


def canonical_scene(value, key=None):
    """Category tags are set-like in upstream metadata; their order is not scene state."""
    if isinstance(value, dict):
        return {k: canonical_scene(v, k) for k, v in value.items()}
    if isinstance(value, list):
        if key == "groups_containing_sampled_obj":
            return sorted(value)
        return [canonical_scene(v) for v in value]
    return value


def action_to_parts(action):
    """Checkpoint order: base(4), mode(1), eef xyz(3), eef rotation(3), grip(1)."""
    a = np.asarray(action, dtype=np.float64)
    if a.shape != (12,) or not np.isfinite(a).all():
        raise ValueError("Expected a finite 12-dimensional action")
    a = np.clip(a, -1, 1)
    return dict(base=a[:3], torso=a[3:4], base_mode=1 if a[4] >= .5 else -1,
                right=a[5:11], right_gripper=np.array([1 if a[11] >= .5 else -1]))


class RoboCasaEnvironment:
    def __init__(self, task, seed, *, max_steps=None, output=None,
                 episode_timeout=1800, split="target", obj_registries=("lightwheel",), record_video=False):
        if task not in TASKS:
            raise ValueError(f"Unsupported task: {task}")
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        import robocasa
        from robocasa.utils.env_utils import create_env
        from robocasa.utils.dataset_registry import COMPOSITE_TASK_DATASETS
        random.seed(seed)
        np.random.seed(seed)
        self.task, self.seed = task, int(seed)
        self.max_steps = max_steps or COMPOSITE_TASK_DATASETS[task]["horizon"]
        self.output = Path(output) if output else None
        self.episode_timeout = episode_timeout
        self.env = create_env(task, robots="PandaOmron", seed=seed, split=split,
                              obj_registries=tuple(obj_registries), camera_names=list(CAMERAS),
                              camera_widths=256, camera_heights=256,
                              render_onscreen=False, control_freq=20)
        self.steps = 0
        self.success = False
        self.started = time.monotonic()
        self.last_gripper = -1.0
        self._ever_on = set()
        self._frame_counter = 0
        self.raw = None
        self.actions = []
        self.record_video = record_video
        self.video_writer = None

    def reset(self, pair_snapshot=None):
        self.raw = self.env.reset()
        if pair_snapshot is not None:
            folder = Path(pair_snapshot)
            folder.mkdir(parents=True, exist_ok=True)
            if not (folder / "state.npz").exists():
                (folder / "scene.json").write_text(json.dumps(self.env.get_ep_meta(), indent=2))
                (folder / "scene.xml").write_text(self.env.sim.model.get_xml())
                np.savez_compressed(folder / "state.npz", state=self.env.sim.get_state().flatten())
            # Follow RoboCasa's official dataset playback reset sequence. Both
            # methods, including the first, replay this identical saved scene.
            meta = json.loads((folder / "scene.json").read_text())
            self.env.set_ep_meta(meta)
            self.env.reset()
            xml = self.env.edit_model_xml((folder / "scene.xml").read_text())
            self.env.reset_from_xml_string(xml)
            self.env.sim.reset()
            with np.load(folder / "state.npz") as saved:
                self.env.sim.set_state_from_flattened(saved["state"])
            self.env.sim.forward()
            self.env.update_state()
            for controller in self.env.robots[0].composite_controller.part_controllers.values():
                controller.update(force=True)
                controller.reset_goal()
                if getattr(controller, "input_ref_frame", None) == "base" and getattr(controller, "input_type", None) == "delta":
                    # Upstream reset_goal stores world values even for base-frame OSC.
                    # A zero achieved-frame command initializes the retained goal in
                    # the frame used by the controller, without changing simulation state.
                    controller.set_goal(np.zeros(controller.control_dim))
                    world_goal = controller.origin_pos + controller.origin_ori @ controller.goal_pos
                    if not np.allclose(world_goal, controller.ref_pos, atol=1e-6):
                        raise RuntimeError("Arm controller goal is not initialized in its configured frame")
            self.env.rng = np.random.default_rng(self.seed)
            for fixture in self.env.fixtures.values():
                fixture.rng = self.env.rng
            self.raw = self.env._get_observations(force_update=True)
        self.steps = 0
        self.success = bool(self.env._check_success())
        self.started = time.monotonic()
        self.last_gripper = -1.0
        self._ever_on.clear()
        self.actions = []
        self.meta = self.env.get_ep_meta()
        self.instruction = self.meta["lang"]
        self.initial_state = np.concatenate((self.env.sim.data.qpos.copy(), self.env.sim.data.qvel.copy()))
        payload = self.initial_state.tobytes() + json.dumps(canonical_scene(self.meta), sort_keys=True).encode()
        self.initial_hash = hashlib.sha256(payload).hexdigest()
        if self.output:
            self.output.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.output / "initial_state.npz", qpos=self.env.sim.data.qpos,
                                qvel=self.env.sim.data.qvel)
            (self.output / "scene.json").write_text(json.dumps(self.meta, indent=2))
        if self.record_video and self.output:
            import imageio.v2 as imageio
            self.video_writer = imageio.get_writer(str(self.output / "execution.mp4"), fps=20,
                                                  codec="libx264", quality=8, macro_block_size=1)
            self._record_video_frame()
        return self.observe()

    def _record_video_frame(self):
        if self.video_writer is not None:
            self.video_writer.append_data(np.concatenate(list(self.observe()["images"].values()), axis=1))

    def observe(self):
        state = np.concatenate([self.raw[k] for k in STATE_KEYS]).astype(np.float32)
        if state.shape != (16,) or not np.isfinite(state).all():
            raise ValueError(f"Invalid proprioception: {state.shape}")
        images = {name: np.ascontiguousarray(self.raw[name + "_image"][::-1]) for name in CAMERAS}
        return dict(state=state, images=images)

    def remaining(self):
        return 0 if self.timed_out else max(0, self.max_steps - self.steps)

    @property
    def timed_out(self):
        return time.monotonic()-self.started >= self.episode_timeout

    @property
    def fixtures(self):
        # New RoboCasa stores (fixture, full_depth_region) for registered refs.
        refs = {name: value[0] if isinstance(value, tuple) else value
                for name, value in self.env.fixture_refs.items()}
        # Expose existing support surfaces for planner-selected staging/regrasping.
        # This adds aliases only; the official scene and task are unchanged.
        from robocasa.models.fixtures import Counter
        registered = {id(value) for value in refs.values()}
        for name, fixture in getattr(self.env, "fixtures", {}).items():
            if isinstance(fixture, Counter) and id(fixture) not in registered:
                refs[name] = fixture
        return {name:self.measured_fixture(fixture) for name,fixture in refs.items()}

    def measured_fixture(self, fixture):
        """Read-only fixture view grounded in the loaded MuJoCo model."""
        import copy
        from scipy.spatial.transform import Rotation
        sim=getattr(self.env,"sim",None)
        if sim is None or not hasattr(sim.model,"body_name2id"):
            return fixture
        body=sim.model.body_name2id(fixture.root_body)
        position=sim.data.body_xpos[body]
        yaw=Rotation.from_matrix(sim.data.body_xmat[body].reshape(3,3)).as_euler("xyz")[2]
        angle=(yaw-fixture.rot+np.pi)%(2*np.pi)-np.pi
        if np.linalg.norm(position-fixture.pos)<1e-4 and abs(angle)<1e-4:
            return fixture
        view=copy.copy(fixture)
        view._obj=copy.deepcopy(fixture._obj)
        view._obj.set("pos"," ".join(map(str,position)))
        view._obj.attrib.pop("quat",None)
        view._obj.set("euler",f"0 0 {yaw}")
        return view

    def step(self, action):
        if self.steps >= self.max_steps:
            raise EpisodeLimit("Environment step budget exhausted")
        if self.timed_out:
            raise EpisodeLimit("Episode wall-clock timeout")
        parts = action_to_parts(action)
        actual = self.env.robots[0].composite_controller.create_action_vector(parts)
        self.raw, _, _, _ = self.env.step(actual)
        self.steps += 1
        self.actions.append(np.asarray(action, dtype=np.float32).copy())
        self.last_gripper = float(parts["right_gripper"][0])
        self.success = self.success or bool(self.env._check_success())
        for name, fx in self.fixtures.items():
            if self._on(fx):
                self._ever_on.add(name)
        self._record_video_frame()
        return self.observe()

    def idle_action(self):
        a = np.zeros(12, dtype=np.float32)
        a[4] = -1
        a[11] = self.last_gripper
        return a

    def _on(self, fx):
        if not hasattr(fx, "_turned_on") or not hasattr(fx, "get_state"):
            return False
        try:
            state = fx.get_state(self.env)
        except TypeError:
            state = fx.get_state()
        if not isinstance(state, dict):
            return False
        if "turned_on" in state:
            return bool(state["turned_on"])
        return any(isinstance(v, dict) and v.get("turned_on", False) for v in state.values())

    def position(self, name):
        if name in self.env.obj_body_id:
            return self.env.sim.data.body_xpos[self.env.obj_body_id[name]].copy()
        if name in self.fixtures:
            return np.array(self.fixtures[name].pos, dtype=float)
        raise ValueError(f"Unknown object or fixture: {name}")

    def grasped(self, name):
        if name not in self.env.objects:
            raise ValueError(f"Unknown object: {name}")
        gripper = self.env.robots[0].gripper["right"]
        groups = [gripper.important_geoms[side] for side in ("left_finger", "right_finger")]
        return bool(self.last_gripper > 0 and self.env._check_grasp(
            gripper=groups, object_geoms=self.env.objects[name].contact_geoms))

    def condition(self, condition):
        from robocasa.utils import object_utils as OU
        if condition == "task_success":
            return bool(self.success)
        if not isinstance(condition, str):
            raise TypeError("Condition must be a named predicate string")
        parts = condition.split(":")
        if len(parts) == 2:
            kind, name = parts
            if kind == "grasped":
                return self.grasped(name)
            if kind == "near":
                return bool(np.linalg.norm(self.raw["robot0_base_pos"][:2] - self.position(name)[:2]) < 1.1)
            if name not in self.fixtures:
                raise ValueError(f"Unknown fixture: {name}")
            fx = self.fixtures[name]
            if kind == "started":
                return name in self._ever_on
            if kind in ("open", "closed"):
                if not getattr(fx, "door_joint_names", []):
                    raise ValueError(f"Fixture has no door: {name}")
                return bool(getattr(fx, "is_" + kind)(self.env))
            if kind == "on":
                return self._on(fx)
            if kind == "finished":
                if name not in self._ever_on or self._on(fx):
                    return False
                if type(fx).__name__ == "Toaster":
                    states = fx.get_state(self.env)
                    return all(v.get("lever",0.) < .10 for v in states.values())
                return True
        if len(parts) == 3:
            kind, obj, target = parts
            if kind == "in" and target in self.env.objects:
                return bool(OU.check_obj_in_receptacle(self.env, obj, target)
                            and not self.grasped(obj))
            if kind == "on" and target in self.fixtures:
                return bool(OU.check_obj_fixture_contact(self.env, obj, self.fixtures[target])
                            and not self.grasped(obj))
            if kind == "beside" and target in self.env.objects:
                return bool(np.linalg.norm(self.position(obj)-self.position(target)) < .30
                            and not self.grasped(obj))
            if kind == "inside" and target in self.fixtures:
                fx = self.fixtures[target]
                if hasattr(fx, "check_receptacle_placement_for_pouring"):
                    return bool(fx.check_receptacle_placement_for_pouring(self.env, obj)
                                and not self.grasped(obj))
                if hasattr(fx, "check_rack_contact"):
                    return bool(fx.check_rack_contact(self.env, obj) and not self.grasped(obj))
                return bool(OU.obj_inside_of(self.env, obj, fx) and not self.grasped(obj))
        raise ValueError(f"Unsupported condition: {condition}")

    def summary(self):
        if self.raw is None:
            return {}
        from robocasa.models.fixtures import Microwave, Fridge, Counter
        objects = {}
        categories = {cfg["name"]: cfg.get("info",{}).get("groups_containing_sampled_obj",[])
                      for cfg in self.env.object_cfgs}
        predicates = {"task_success": bool(self.success)}
        for name in self.env.objects:
            held = self.grasped(name)
            objects[name] = dict(label=self.env.get_obj_lang(name), position=self.position(name).tolist(),
                                 size=list(self.env.objects[name].size), grasped=held,
                                 categories=sorted(categories.get(name,[])),
                                 up=self.env.sim.data.body_xmat[self.env.obj_body_id[name]].reshape(3,3)[:,2].tolist())
            predicates[f"grasped:{name}"] = held
            predicates[f"near:{name}"] = self.condition(f"near:{name}")
        fixtures = {}
        for name, fx in self.fixtures.items():
            entry = dict(type=type(fx).__name__, position=self.position(name).tolist())
            predicates[f"near:{name}"] = self.condition(f"near:{name}")
            for kind in ("open", "closed", "on", "started", "finished"):
                if kind in ("open", "closed") and not getattr(fx, "door_joint_names", []):
                    continue
                if kind in ("on", "started", "finished") and not hasattr(fx, "_turned_on"):
                    continue
                try:
                    entry[kind] = self.condition(f"{kind}:{name}")
                    predicates[f"{kind}:{name}"] = entry[kind]
                except (AttributeError, TypeError):
                    pass
            door_joints=getattr(fx,"_fridge_door_joint_names",getattr(fx,"door_joint_names",[]))
            if door_joints:
                fractions=[]
                entry["door_joints"]={}
                sim=self.env.sim
                for joint in door_joints:
                    jid=sim.model.joint_name2id(joint)
                    limits=sim.model.jnt_range[jid]
                    closed,opened=limits[np.argmin(abs(limits))],limits[np.argmax(abs(limits))]
                    if abs(opened-closed)>1e-6:
                        q=sim.data.qpos[sim.model.jnt_qposadr[jid]]
                        fraction=float(np.clip((q-closed)/(opened-closed),0.,1.))
                        fractions.append(fraction)
                        entry["door_joints"][joint]=dict(openness=fraction,position=float(q))
                if fractions:
                    entry["door_openness"]=min(fractions)
            if isinstance(fx, Counter):
                entry["placement_regions"] = {key:{"offset":list(region["offset"]),"size":list(region["size"])}
                    for key,region in fx.get_reset_regions(self.env).items()}
                entry["rotation"] = float(fx.rot)
            fixtures[name] = entry
        for obj in objects:
            for target in objects:
                if obj != target and "receptacle" in categories.get(target,[]):
                    predicates[f"in:{obj}:{target}"] = self.condition(f"in:{obj}:{target}")
                if obj != target:
                    predicates[f"beside:{obj}:{target}"] = self.condition(f"beside:{obj}:{target}")
            for target, fx in self.fixtures.items():
                if isinstance(fx, Counter):
                    predicates[f"on:{obj}:{target}"] = self.condition(f"on:{obj}:{target}")
                if isinstance(fx, (Microwave, Fridge)) or hasattr(fx, "check_receptacle_placement_for_pouring"):
                    predicates[f"inside:{obj}:{target}"] = self.condition(f"inside:{obj}:{target}")
        eef_site = self.env.robots[0].eef_site_id["right"]
        contacts = set()
        for i in range(self.env.sim.data.ncon):
            contact = self.env.sim.data.contact[i]
            names = tuple(self.env.sim.model.geom_id2name(g) or "" for g in (contact.geom1,contact.geom2))
            robot = [n.startswith(("robot0_","mobilebase0_","gripper0_")) for n in names]
            if any(robot):
                contacts.add(tuple(sorted(names)))
        return dict(state=self.observe()["state"].tolist(),
                    end_effector_world=self.env.sim.data.site_xpos[eef_site].tolist(),
                    robot_contacts=sorted(contacts),
                    objects=objects, fixtures=fixtures,
                    predicates=predicates, steps=self.steps, remaining_steps=self.remaining(),
                    success=bool(self.success), instruction=self.instruction)

    def save_images(self, label="observation"):
        if not self.output:
            return {}
        from PIL import Image
        paths = {}
        folder = self.output / "frames"
        folder.mkdir(exist_ok=True)
        for name, arr in self.observe()["images"].items():
            path = folder / f"{self._frame_counter:04d}_{label}_{name}.jpg"
            Image.fromarray(arr).save(path, quality=90)
            paths[name] = str(path)
        self._frame_counter += 1
        return paths

    def close(self):
        if self.video_writer is not None:
            self.video_writer.close()
            self.video_writer = None
        if self.output and self.actions:
            np.savez_compressed(self.output / "actions.npz", actions=np.asarray(self.actions))
        self.env.close()

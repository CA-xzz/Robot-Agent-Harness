"""Measure grasp forces while replaying actions and holding, without changing physics."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from embodied_agent_harness.environments.robocasa_env import RoboCasaEnvironment
from embodied_agent_harness.harness.context import jsonable


def measure(env, name):
    import mujoco
    sim = env.env.sim
    model, data = sim.model._model, sim.data._data
    body = env.env.obj_body_id[name]
    site = env.env.robots[0].eef_site_id['right']
    rotation = data.site_xmat[site].reshape(3, 3)
    contacts = []
    geoms = set(env.env.objects[name].contact_geoms)
    for i in range(data.ncon):
        c = data.contact[i]
        names = [sim.model.geom_id2name(int(g)) for g in (c.geom1, c.geom2)]
        if not (any(n in geoms for n in names) and any(n.startswith('gripper') for n in names)):
            continue
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, force)
        contacts.append(dict(geoms=names, position=c.pos.copy(), normal=c.frame[:3].copy(),
                             wrench=force, dimension=int(c.dim), friction=c.friction.copy()))
    motors = []
    for i in range(model.nu):
        n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ''
        if 'gripper' in n:
            j = int(model.actuator_trnid[i, 0])
            motors.append(dict(name=n, command=float(data.ctrl[i]), force=float(data.actuator_force[i]),
                               limit=model.actuator_forcerange[i].copy(),
                               position=float(data.qpos[model.jnt_qposadr[j]])))
    return dict(step=env.steps, held=env.grasped(name), eef=data.site_xpos[site].copy(),
                position=env.position(name), upright=float(data.xmat[body].reshape(3,3)[2,2]),
                relative_position=rotation.T@(env.position(name)-data.site_xpos[site]),
                relative_rotation=rotation.T@data.xmat[body].reshape(3,3),
                motors=motors, contacts=contacts)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--episode', type=Path, required=True)
    p.add_argument('--prefix-steps', type=int, required=True)
    p.add_argument('--hold-steps', type=int, default=200)
    p.add_argument('--object', required=True)
    p.add_argument('--output', type=Path, required=True)
    a=p.parse_args()
    row=json.loads((a.episode/'episode.json').read_text())
    a.output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__,a.output/'diagnose_grasp.py')
    env=RoboCasaEnvironment(row['task'],row['seed'],output=a.output,
                           obj_registries=('objaverse','lightwheel'))
    samples=[]
    try:
        env.reset(pair_snapshot=a.episode.parent/'initial_snapshot')
        if env.initial_hash!=row['initial_hash']:
            raise RuntimeError('Replay initial state differs')
        with np.load(a.episode/'actions.npz') as z: prefix=z['actions'][:a.prefix_steps]
        if len(prefix)!=a.prefix_steps: raise ValueError('Prefix exceeds recorded actions')
        for action in prefix: env.step(action)
        masses={n:float(env.env.sim.model.body_mass[b]) for n,b in env.env.obj_body_id.items()}
        print(json.dumps(dict(stage='prefix_replayed',steps=env.steps,masses=masses)),flush=True)
        env.save_images('before_hold')
        for i in range(min(a.hold_steps,env.remaining())+1):
            if i%5==0: samples.append(measure(env,a.object))
            if i==a.hold_steps: break
            action=env.idle_action();action[4]=1;action[11]=1
            env.step(action)
        env.save_images('after_hold')
        report=dict(source_episode=str(a.episode),prefix_steps=len(prefix),hold_steps=env.steps-len(prefix),
                    object=a.object,masses=masses,samples=samples,planner_requests=0,
                    initial_hash=env.initial_hash)
        (a.output/'forces.json').write_text(json.dumps(jsonable(report),indent=2))
        print(json.dumps(jsonable(dict(stage='complete',first=samples[0],last=samples[-1]))),flush=True)
    finally:
        env.close()


if __name__=='__main__':
    main()

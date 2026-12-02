"""Replay saved actions and check a selected control skill without planner requests."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from embodied_agent_harness.environments.robocasa_env import RoboCasaEnvironment
from embodied_agent_harness.harness.context import TaskContext, jsonable
from embodied_agent_harness.skills.robot_skills import RobotSkills


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--episode',type=Path,required=True)
    parser.add_argument('--prefix-steps',type=int,required=True)
    parser.add_argument('--object',required=True)
    parser.add_argument('--skill',choices=('grasp','move','place'),default='grasp')
    parser.add_argument('--target')
    parser.add_argument('--backend',choices=('geometry','vla'),default='geometry')
    parser.add_argument('--placement-target')
    parser.add_argument('--max-steps',type=int,default=400)
    parser.add_argument('--carry-to',help='Optionally check transport after a verified grasp')
    parser.add_argument('--config')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.target and args.target.startswith('{'):
        args.target=json.loads(args.target)
    row=json.loads((args.episode/'episode.json').read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[1]
    from embodied_agent_harness.evaluation.evaluate import implementation_fingerprint
    files=implementation_fingerprint()
    files[str(Path(__file__).relative_to(root))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for name in files:
        destination=args.output/'source_snapshot'/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(root/name,destination)
    policy=SimpleNamespace(reset=lambda:None, calls=0, seconds=0.)
    if args.backend=='vla':
        from embodied_agent_harness.config import load_config
        from embodied_agent_harness.skills.vla_skill import SmolVLA
        config=load_config(args.config)
        policy=SmolVLA(config['checkpoint'],config['backbone'],config['device'])
        policy.reset(row['seed'],reset_metrics=True)
    context=TaskContext(row['task'],row['instruction'],row['seed'],args.output)
    env=RoboCasaEnvironment(row['task'],row['seed'],output=args.output,
                           obj_registries=('objaverse','lightwheel'))
    try:
        env.reset(pair_snapshot=args.episode.parent/'initial_snapshot')
        if env.initial_hash!=row['initial_hash']:
            raise RuntimeError('Replay initial state differs')
        with np.load(args.episode/'actions.npz') as saved:
            prefix=saved['actions'][:args.prefix_steps]
        if len(prefix)!=args.prefix_steps:
            raise ValueError('Requested prefix exceeds saved actions')
        for action in prefix:
            env.step(action)
        context.record(dict(kind='replay_prefix',source=str(args.episode),steps=len(prefix)))
        env.save_images('before_skill')
        before_skill_observation=env.summary()
        print(json.dumps(dict(stage='prefix_replayed',steps=env.steps,backend=args.backend)),flush=True)
        skills=RobotSkills(env,SimpleNamespace(policy=policy,context=context))
        before=env.steps
        response=(skills.grasp(args.object,max_steps=args.max_steps,backend=args.backend,placement_target=args.placement_target)
                  if args.skill=='grasp' else skills.place(args.object,args.target,max_steps=args.max_steps) if args.skill=='place'
                  else skills.move(args.target,max_steps=args.max_steps))
        context.record(dict(kind='skill_check',skill=args.skill,result=response,steps=env.steps-before))
        print(json.dumps(jsonable(dict(stage='skill_finished',steps=env.steps-before,result=response))),flush=True)
        env.save_images('after_skill')
        carry=None
        if response['ok'] and args.carry_to:
            before=env.steps
            carry=skills.move(args.carry_to)
            context.record(dict(kind='skill_check',skill='move',target=args.carry_to,
                                result=carry,steps=env.steps-before))
            env.save_images('after_carry')
        hold=[]
        if args.skill!='place' and response['ok'] and (carry is None or carry['ok']):
            body=env.env.obj_body_id[args.object]
            for _ in range(min(40,env.remaining())):
                action=env.idle_action(); action[4]=1
                env.step(action)
                hold.append(dict(held=env.grasped(args.object),
                                 upright=float(env.env.sim.data.body_xmat[body].reshape(3,3)[2,2])))
        final_observation=env.summary()
        contents=[f'in:{name}:{args.object}' for name in env.env.objects if name!=args.object
                  and before_skill_observation['predicates'].get(f'in:{name}:{args.object}',False)]
        contents_retained=all(final_observation['predicates'].get(key,False) for key in contents)
        report=dict(method='replay_skill_check',source_episode=str(args.episode),
                    skill=args.skill,target=args.target or args.object,backend=args.backend,
                    max_steps=args.max_steps,carry_to=args.carry_to,carry_result=carry,
                    prefix_steps=len(prefix),initial_hash=env.initial_hash,
                    result=response,hold=hold,before_skill_observation=before_skill_observation,
                    final_observation=final_observation,initial_contents=contents,
                    contents_retained=contents_retained,
                    passed=bool(response['ok'] if args.skill=='place' else response['ok'] and contents_retained and (carry is None or carry['ok']) and len(hold)==40
                       and all(x['held'] and x['upright']>.90 for x in hold)),
                    planner_requests=0,vla_chunk_calls=policy.calls,vla_seconds=policy.seconds,
                    implementation=files)
        (args.output/'probe.json').write_text(json.dumps(jsonable(report),indent=2))
        print(json.dumps(jsonable(report)),flush=True)
    finally:
        env.close()


if __name__=='__main__':
    main()

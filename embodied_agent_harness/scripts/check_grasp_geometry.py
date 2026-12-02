"""Inspect geometric grasp feasibility from an official paired initial scene."""
import argparse,json
import numpy as np
from pathlib import Path
from embodied_agent_harness.environments.robocasa_env import RoboCasaEnvironment
from embodied_agent_harness.skills.grasp_geometry import plan_grasp
from embodied_agent_harness.harness.context import jsonable
p=argparse.ArgumentParser();p.add_argument('--episode',type=Path,required=True);p.add_argument('--object',required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
row=json.loads((args.episode/'episode.json').read_text());env=RoboCasaEnvironment(row['task'],row['seed'],obj_registries=('objaverse','lightwheel'))
try:
 env.reset(pair_snapshot=args.episode.parent/'initial_snapshot')
 state=env.env.sim.data.qpos.copy();velocity=env.env.sim.data.qvel.copy();control=env.env.sim.data.ctrl.copy()
 forces=env.env.sim.model.actuator_forcerange.copy()
 result=plan_grasp(env,args.object)
 for before,after in [(state,env.env.sim.data.qpos),(velocity,env.env.sim.data.qvel),(control,env.env.sim.data.ctrl),(forces,env.env.sim.model.actuator_forcerange)]:
  np.testing.assert_array_equal(before,after)
 result['live_state_unchanged']=True
 args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(jsonable(result),indent=2));print(json.dumps(jsonable(result)),flush=True)
finally:env.close()

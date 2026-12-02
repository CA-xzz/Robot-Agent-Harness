"""Compare pi0.5 adapter semantics with the installed official RoboCasa wrapper."""
import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from openpi_client import image_tools
from robocasa.utils.env_utils import convert_action
from robocasa.wrappers.gym_wrapper import PandaOmronKeyConverter, RoboCasaGymEnv

from .pi05_client import observation_to_pi05, actions_to_native
from ..environments.robocasa_env import CAMERAS, STATE_KEYS, RoboCasaEnvironment, action_to_parts


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rng=np.random.default_rng(17)
    raw={key:rng.normal(size=width) for key,width in zip(STATE_KEYS,(3,4,3,4,2))}
    raw.update({name+'_image':rng.integers(0,256,(256,256,3),dtype=np.uint8) for name in CAMERAS})
    wrapper=SimpleNamespace(enable_render=True,env=SimpleNamespace(get_ep_meta=lambda:{'lang':'Prepare coffee'}),
                            camera_names=CAMERAS,key_converter=PandaOmronKeyConverter,
                            render_obs_key=CAMERAS[0]+'_image')
    wrapper.get_basic_observation=lambda obs:RoboCasaGymEnv.get_basic_observation(wrapper,obs)
    official=RoboCasaGymEnv.get_observation(wrapper,copy.deepcopy(raw))
    rua=RoboCasaEnvironment.observe(SimpleNamespace(raw=raw))
    ours=observation_to_pi05({'state':rua['state'],**rua['images']},'Prepare coffee',image_tools.resize_with_pad)
    expected=np.concatenate([official[k] for k in ('state.end_effector_position_relative',
        'state.end_effector_rotation_relative','state.base_position','state.base_rotation','state.gripper_qpos')])
    np.testing.assert_array_equal(ours['observation/state'],expected)
    for key,cam in zip(('observation/image','observation/right_image','observation/wrist_image'),CAMERAS):
        np.testing.assert_array_equal(ours[key],image_tools.resize_with_pad(official['video.'+cam],224,224))
    actions=rng.uniform(-1,1,(100,12)).astype(np.float32)
    actions[:3,6]=actions[:3,11]=[0.49999,0.5,0.50001]
    for action,native in zip(actions,actions_to_native(actions)):
        expected=PandaOmronKeyConverter.unmap_action(convert_action(action))
        actual=action_to_parts(native)
        for key,value in actual.items():
            np.testing.assert_array_equal(np.asarray(value).reshape(-1),np.asarray(expected['robot0_'+key]).reshape(-1))
    report=dict(passed=True,state_order_matches=True,three_camera_inputs_match=True,
                action_cases=100,mode_and_gripper_thresholds_match=True,
                reference='RoboCasaGymEnv + PandaOmronKeyConverter + convert_action')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()

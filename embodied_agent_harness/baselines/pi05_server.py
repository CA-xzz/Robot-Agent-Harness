"""Serve the pinned, unmodified RoboCasa OpenPI model with official transforms."""
import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.metadata
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from .download_groot import sha256
from .pi05_client import actions_to_native, observation_to_pi05


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    source, checkpoint = args.source_root.resolve(), args.checkpoint.resolve()
    sys.path[:0] = [str(source/'src'), str(source/'packages/openpi-client/src')]
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import jax
    import jax.numpy as jnp
    from openpi.models import model as model_module, pi0_config, tokenizer
    from openpi.policies import policy as policy_module, robocasa_policy
    from openpi.shared import normalize
    from openpi import transforms
    from openpi_client import image_tools

    manifest = json.loads((checkpoint/'download_manifest.json').read_text())
    for item in manifest['files']:
        path = checkpoint/item['path']
        if path.stat().st_size != item['size'] or sha256(path) != item['sha256']:
            raise ValueError(f'Checkpoint checksum mismatch: {path}')
    official = manifest['repo'] == 'robocasa/robocasa365_checkpoints'
    method = 'direct_pi05_human300' if official else 'direct_pi05_bottle_finetuned'
    supported = ['GetToastedBread','PrepareCoffee','RecycleBottlesByType']
    config = pi0_config.Pi0Config(pi05=True,max_token_len=200)
    print('Loading verified pi0.5 parameters',flush=True)
    model = config.load(model_module.restore_params(checkpoint/'params',dtype=jnp.bfloat16))
    stats = normalize.load(checkpoint/'assets')
    # Identical to pi05_pretrain_human300 / create_trained_policy. Training-only
    # dataset imports are omitted; the checkpoint supplies normalization statistics.
    policy = policy_module.Policy(model, transforms=[
        transforms.InjectDefaultPrompt(None),
        robocasa_policy.RobocasaInputs(action_dim=32,model_type=config.model_type),
        transforms.Normalize(stats,use_quantiles=False),
        transforms.InjectDefaultPrompt(None),
        transforms.ResizeImages(224,224),
        transforms.TokenizePrompt(tokenizer.PaligemmaTokenizer(200),discrete_state_input=True),
        transforms.PadStatesAndActions(32),
    ], output_transforms=[
        transforms.Unnormalize(stats,use_quantiles=False),robocasa_policy.RobocasaOutputs(),
    ], sample_kwargs={'num_steps':10})
    metadata = dict(model='pi0.5',method=method,checkpoint=str(checkpoint),
        revision=manifest['revision'],checkpoint_prefix=manifest['checkpoint_prefix'],
        download_manifest=manifest,checkpoint_files_verified=True,
        supported_tasks=supported,conditioning='natural_language',
        posttraining_tasks=[] if official else ['RecycleBottlesByType'],
        action_horizon=50,n_action_steps=5,denoising_steps=10,max_token_len=200,
        use_quantile_norm=False,inference_dtype='bfloat16',
        conversion_protocol='robocasa_openpi_pandaomron_v1',
        source_provenance=json.loads((source/'source_provenance.json').read_text()),
        source_fingerprint={str(p.relative_to(source)):sha256(p) for p in sorted((source/'src/openpi').rglob('*.py'))},
        adapter_fingerprint={name:sha256(Path(__file__).parent/name) for name in
                             ('pi05_server.py','pi05_client.py','groot_client.py','download_groot.py')},
        runtime={n:importlib.metadata.version(n) for n in ('jax','jaxlib','flax','orbax-checkpoint','numpy')})
    # Compile before an episode starts so compilation does not consume its budget.
    dummy={'state':np.zeros(16,dtype=np.float32), **{name:np.zeros((256,256,3),dtype=np.uint8)
           for name in ('robot0_agentview_left','robot0_agentview_right','robot0_eye_in_hand')}}
    warm=policy.infer(observation_to_pi05(dummy,'Warmup',image_tools.resize_with_pad))['actions']
    assert warm.shape==(50,12) and np.isfinite(warm).all()
    print(json.dumps({'ready':True,'port':args.port,'method':method}),flush=True)

    class Handler(BaseHTTPRequestHandler):
        def reply(self,value,status=200):
            payload=json.dumps(value,allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(payload)))
            self.end_headers();self.wfile.write(payload)

        def do_GET(self):
            if self.path=='/metadata':self.reply(metadata)
            elif self.path=='/health':self.reply({'ready':True})
            else:self.reply({'error':'Unknown endpoint'},404)

        def do_POST(self):
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=4*1024*1024:raise ValueError('Invalid request size')
                payload=json.loads(self.rfile.read(size))
                if self.path=='/reset':
                    policy._rng=jax.random.key(int(payload.get('seed') or 0))
                    self.reply({'reset':True})
                elif self.path=='/action':
                    with np.load(io.BytesIO(base64.b64decode(payload['observation_npz'])),allow_pickle=False) as arrays:
                        obs=observation_to_pi05(arrays,payload['instruction'],image_tools.resize_with_pad)
                    start=time.perf_counter()
                    result=policy.infer(obs)['actions']
                    elapsed=time.perf_counter()-start
                    self.reply({'actions':actions_to_native(result[:5]).tolist(),'inference_seconds':elapsed})
                else:self.reply({'error':'Unknown endpoint'},404)
            except Exception as exc:
                traceback.print_exc();self.reply({'error':f'{type(exc).__name__}: {exc}'},500)

        def log_message(self,*args):pass
    HTTPServer(('127.0.0.1',args.port),Handler).serve_forever()


if __name__=='__main__':main()

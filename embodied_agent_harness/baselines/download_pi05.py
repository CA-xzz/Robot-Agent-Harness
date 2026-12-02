"""Download the final pi0.5 checkpoints and tokenizer at fixed versions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import requests

from .download_groot import MIRROR, OPENER, read_json, sha256

VARIANTS = {
    "human300": ("robocasa/robocasa365_checkpoints", "c484448aba1a9b60a04c9b0ca117241518ea69f3",
                 "pi05_pretrain_human300/multitask_learning/75000"),
    "bottle": ("singhh5050/steer-ablation-20261113-pi05", "a2ee789b776e3274116711f8eaf0f010dd3ce6cc",
               "action_only/checkpoint_4000"),
}
TOKENIZER_SHA256 = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=VARIANTS, default='human300')
    parser.add_argument('--tokenizer-cache', type=Path, default=Path('.cache/openpi/big_vision'))
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.repo, args.revision, args.prefix = VARIANTS[args.variant]
    mirror = MIRROR
    args.tokenizer_cache.mkdir(parents=True, exist_ok=True)
    tokenizer = args.tokenizer_cache / 'paligemma_tokenizer.model'
    if not tokenizer.exists():
        partial = tokenizer.with_suffix('.partial')
        with OPENER.open('https://storage.googleapis.com/big_vision/paligemma_tokenizer.model', timeout=120) as response:
            partial.write_bytes(response.read())
        if sha256(partial) != TOKENIZER_SHA256:
            raise ValueError('Tokenizer checksum mismatch')
        partial.replace(tokenizer)
    if sha256(tokenizer) != TOKENIZER_SHA256:
        raise ValueError('Tokenizer checksum mismatch')
    url = f'{mirror}/api/models/{args.repo}/tree/{args.revision}/{args.prefix}?recursive=true'
    entries = read_json(url)
    entries = [e for e in entries if e['type'] == 'file' and
               (e['path'].startswith(args.prefix+'/params/') or
                e['path'].startswith(args.prefix+'/assets/') or
                e['path'] == args.prefix+'/_CHECKPOINT_METADATA')]
    if not entries or not any('/params/manifest.ocdbt' in e['path'] for e in entries):
        raise ValueError('No complete OpenPI inference checkpoint found')
    args.output.mkdir(parents=True, exist_ok=True)
    print(json.dumps({'files':len(entries), 'bytes':sum(e['size'] for e in entries)}), flush=True)

    def fetch(entry):
        session = requests.Session()
        session.trust_env = False
        relative = entry['path'][len(args.prefix)+1:]
        target = args.output/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        expected = entry.get('lfs', {}).get('oid')
        route = 'resolve' if expected else 'raw'
        url = f'{mirror}/{args.repo}/{route}/{args.revision}/{entry["path"]}'
        for attempt in range(8):
            try:
                if not target.exists() or target.stat().st_size != entry['size']:
                    partial = target.with_name(target.name+'.partial')
                    offset = partial.stat().st_size if partial.exists() else 0
                    headers = {'Range':f'bytes={offset}-'} if offset else {}
                    with session.get(url, headers=headers, stream=True, timeout=(20,120)) as response:
                        response.raise_for_status()
                        if offset and response.status_code != 206:
                            offset = 0
                        with partial.open('ab' if offset else 'wb') as out:
                            for block in response.iter_content(8<<20):
                                out.write(block)
                    if partial.stat().st_size != entry['size']:
                        raise IOError('Incomplete checkpoint artifact')
                    partial.replace(target)
                digest = sha256(target)
                if expected:
                    valid = digest == expected
                else:
                    content = target.read_bytes()
                    valid = hashlib.sha1(f'blob {len(content)}\0'.encode()+content).hexdigest() == entry['oid']
                if not valid:
                    target.unlink()
                    raise ValueError('Upstream checksum mismatch')
                row = dict(path=relative,size=entry['size'],sha256=digest,
                           upstream_lfs_sha256=expected,upstream_git_oid=entry['oid'],
                           url=url,proxy_used=False)
                print(json.dumps({'downloaded':relative,'bytes':entry['size']}), flush=True)
                return row
            except Exception as exc:
                print(json.dumps({'file':relative,'attempt':attempt,'error':str(exc)}),flush=True)
                if attempt == 7:
                    raise
                time.sleep(min(20,2**attempt))
    with ThreadPoolExecutor(3) as pool:
        files = list(pool.map(fetch,entries))
    manifest = dict(repo=args.repo,revision=args.revision,checkpoint_prefix=args.prefix,
                    mirror=mirror,weight_proxy_used=False,files=files)
    (args.output/'download_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__ == '__main__':
    main()

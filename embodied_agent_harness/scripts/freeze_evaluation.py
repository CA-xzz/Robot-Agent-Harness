"""Prepare an immutable import directory and resolved configuration for a run."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import yaml

from embodied_agent_harness.config import load_config, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--source-package', type=Path,
                        help='Prepared embodied_agent_harness package; leaves live runs unchanged')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    package = (args.source_package or Path(__file__).resolve().parents[1]).resolve()
    frozen = output / 'frozen_package' / 'embodied_agent_harness'
    if frozen.exists() or (output / 'source_snapshot').exists():
        raise FileExistsError('A frozen implementation already exists; use a new output directory')
    frozen.mkdir(parents=True)
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc', '.env', '*.tmp')
    for folder in ('environments', 'skills', 'harness', 'planner', 'evaluation', 'scripts', 'configs'):
        shutil.copytree(package / folder, frozen / folder, ignore=ignore)
    if (package / 'baselines').exists():
        shutil.copytree(package / 'baselines', frozen / 'baselines', ignore=ignore)
    for name in ('__init__.py', 'config.py'):
        shutil.copy2(package / name, frozen / name)
    config = load_config(args.config)
    resolved = yaml.safe_dump(config, sort_keys=False)
    (frozen / 'configs/config.yaml').write_text(resolved)
    (output / 'config_frozen.yaml').write_text(resolved)
    implementation = {str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
                      for folder in ('environments', 'skills', 'harness', 'planner', 'evaluation')
                      for path in sorted((package / folder).glob('*.py'))}
    for name, digest in implementation.items():
        if hashlib.sha256((frozen / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Source changed while freezing: {name}')
        target = output / 'source_snapshot' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(frozen / name, target)
    metadata = dict(project_root=str(ROOT), source_root=str(frozen.parent),
                    config=str(output / 'config_frozen.yaml'),
                    implementation=implementation)
    (output / 'frozen_source.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps({k: v for k, v in metadata.items() if k != 'implementation'}))


if __name__ == '__main__':
    main()

"""Record the executed source and prepare a fixed package for campaign workers."""
import hashlib
import json
from pathlib import Path
import shutil

import yaml

from ..config import load_config

PACKAGE = Path(__file__).resolve().parents[1]
RUNTIME_DIRS = ("environments", "skills", "harness", "planner", "evaluation", "scripts", "baselines")


def implementation_fingerprint(package=PACKAGE):
    paths = [package / "__init__.py", package / "config.py"]
    paths += [p for folder in RUNTIME_DIRS for p in sorted((package / folder).glob("*.py"))]
    return {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def save_source_snapshot(output, package=PACKAGE):
    files = implementation_fingerprint(package)
    snapshot = Path(output) / "source_snapshot"
    for name, digest in files.items():
        target = snapshot / name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source differs from this run: {name}; use a new output directory")
    for name in files:
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(package / name, target)
    return files


def freeze_source(output, config_path=None):
    output = Path(output).resolve()
    config = load_config(config_path)
    frozen = output / "frozen_package" / "embodied_agent_harness"
    record = output / "frozen_source.json"
    implementation = implementation_fingerprint()
    if record.exists():
        previous = json.loads(record.read_text())
        if previous["implementation"] != implementation or previous["settings"] != config:
            raise ValueError("Source or configuration changed; use a new output directory")
        if implementation_fingerprint(frozen) != implementation:
            raise ValueError("Frozen source was modified")
        if yaml.safe_load((output / "config_frozen.yaml").read_text()) != config:
            raise ValueError("Frozen configuration was modified")
        save_source_snapshot(output)
        return previous
    if frozen.exists():
        raise ValueError("An incomplete frozen package exists; use a new output directory")
    files = save_source_snapshot(output)
    frozen.mkdir(parents=True)
    for folder in (*RUNTIME_DIRS, "configs"):
        target = frozen / folder
        target.mkdir()
        for source in (PACKAGE / folder).iterdir():
            if source.is_file() and source.suffix in (".py", ".sh", ".yaml"):
                shutil.copy2(source, target / source.name)
    for name in ("__init__.py", "config.py"):
        shutil.copy2(PACKAGE / name, frozen / name)
    resolved = yaml.safe_dump(config, sort_keys=False)
    (frozen / "configs/config.yaml").write_text(resolved)
    (output / "config_frozen.yaml").write_text(resolved)
    if implementation_fingerprint(frozen) != files:
        raise ValueError("Source changed while preparing the run")
    metadata = dict(source_root=str(frozen.parent), config=str(output / "config_frozen.yaml"),
                    implementation=files, settings=config)
    record.write_text(json.dumps(metadata, indent=2))
    return metadata

import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None):
    path = Path(path) if path else Path(__file__).parent / "configs/config.yaml"
    config = yaml.safe_load(path.read_text())
    for key in ("checkpoint", "backbone", "results"):
        p = Path(os.path.expandvars(config[key])).expanduser()
        config[key] = str(p if p.is_absolute() else ROOT / p)
    return config

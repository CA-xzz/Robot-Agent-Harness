"""Report active import versions and declared dependency conflicts, including shared packages."""
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
from packaging.requirements import Requirement


def main():
    names = ["torch", "torchvision", "mujoco", "robosuite", "robocasa", "lerobot",
             "transformers", "numpy", "scipy", "numba", "gymnasium", "huggingface_hub",
             "safetensors", "qpsolvers", "quadprog", "pygame", "hidapi", "pillow",
             "h5py", "opencv-python-headless"]
    versions = {name: metadata.version(name) for name in names}
    conflicts = []
    for package in ("robocasa", "robosuite", "lerobot"):
        for spec in metadata.requires(package) or []:
            req = Requirement(spec)
            if req.marker and not req.marker.evaluate({"extra": ""}):
                continue
            try:
                actual = metadata.version(req.name)
            except metadata.PackageNotFoundError:
                actual = None
            if actual is None or (req.specifier and actual not in req.specifier):
                conflicts.append(dict(package=package, requirement=str(req), installed=actual))
    import torch
    result = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                  packages=versions, cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                  declared_conflicts=conflicts,
                  source_commits={p: subprocess.check_output(["git", "-C", "vendor/" + p, "rev-parse", "HEAD"], text=True).strip()
                                  for p in ("robocasa", "robosuite")})
    output = Path("embodied_agent_harness/results/environment.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

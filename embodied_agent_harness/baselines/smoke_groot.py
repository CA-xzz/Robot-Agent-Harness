"""Validate real GR00T inference on an unchanged, saved RoboCasa scene."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from ..config import load_config
from ..environments.robocasa_env import RoboCasaEnvironment
from .groot_client import GR00TClient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--reference-run", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    reference = Path(args.reference_run) / "task_runs" / args.task / args.task / str(args.seed)
    snapshot = output / "initial_snapshot"
    snapshot.mkdir(exist_ok=True)
    for name in ("scene.json", "scene.xml", "state.npz"):
        shutil.copy2(reference / "initial_snapshot" / name, snapshot / name)
    environment = RoboCasaEnvironment(args.task, args.seed, output=output / "environment",
                    episode_timeout=config["episode_timeout"], split=config["split"],
                    obj_registries=config["obj_registries"])
    try:
        environment.reset(pair_snapshot=snapshot)
        pair = json.loads((reference / "pair.json").read_text())
        assert environment.initial_hash == pair["initial_hash"]
        policy = GR00TClient(endpoint=args.endpoint, task=args.task)
        observation = environment.observe()
        chunks = []
        for _ in range(2):
            policy.reset(seed=args.seed, reset_metrics=True)
            chunks.append(np.stack([policy.next_action(observation, environment.instruction)
                                    for _ in range(16)]))
            assert policy.calls == 1 and policy.actions == 16
        assert chunks[0].shape == (16, 12) and np.isfinite(chunks).all()
        error = float(np.max(np.abs(chunks[0] - chunks[1])))
        assert error < 1e-5, f"Seeded inference differs by {error}"
        np.save(output / "action_chunk.npy", chunks[0])
        result = dict(task=args.task, seed=args.seed, initial_hash=environment.initial_hash,
                      instruction=environment.instruction, environment_steps=environment.steps,
                      action_shape=list(chunks[0].shape), finite=True,
                      action_min=float(chunks[0].min()), action_max=float(chunks[0].max()),
                      seeded_repeat_max_error=error, calls=policy.calls,
                      inference_seconds=policy.seconds,
                      action_sha256=hashlib.sha256(chunks[0].tobytes()).hexdigest(),
                      download_manifest_sha256=policy.metadata["download_manifest_sha256"])
        (output / "smoke_result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    finally:
        environment.close()


if __name__ == "__main__":
    main()

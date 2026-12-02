"""Verify saved-scene replay across task order and several identical actions."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from embodied_agent_harness.config import load_config
from embodied_agent_harness.environments.robocasa_env import RoboCasaEnvironment, TASKS


def fingerprint(env):
    obs = env.observe()
    return dict(state=hashlib.sha256(env.env.sim.get_state().flatten().tobytes()).hexdigest(),
                images={k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in obs["images"].items()},
                proprioception=obs["state"].tolist())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, default=Path("embodied_agent_harness/results/pairing_check"))
    args = p.parse_args()
    c = load_config()
    records = {}
    args.output.mkdir(parents=True, exist_ok=True)
    for run, tasks in enumerate((TASKS, tuple(reversed(TASKS)))):
        for task in tasks:
            env = RoboCasaEnvironment(task, args.seed, obj_registries=c["obj_registries"], split=c["split"])
            try:
                env.reset(pair_snapshot=args.output / task / "snapshot")
                initial_hash = env.initial_hash
                trajectory = [fingerprint(env)]
                for _ in range(3):
                    action = env.idle_action()
                    action[5:8] = [.05, -.05, .1]
                    env.step(action)
                    trajectory.append(fingerprint(env))
                records.setdefault(task, []).append(dict(initial_hash=initial_hash, trajectory=trajectory))
                print(json.dumps(dict(task=task, run=run, initial_hash=initial_hash,
                                      matched=records[task][0] == records[task][-1])), flush=True)
            finally:
                env.close()
    report = dict(seed=args.seed, tasks=records,
                  passed=all(len(r) == 2 and r[0] == r[1] for r in records.values()))
    (args.output / "verification.json").write_text(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit("Scene replay verification failed")


if __name__ == "__main__":
    main()

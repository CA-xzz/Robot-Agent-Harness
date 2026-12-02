"""Check official task reset, RGB/proprioception, action conversion and success API."""
import argparse
import json
from pathlib import Path
import time
import traceback
from embodied_agent_harness.config import load_config
from embodied_agent_harness.environments.robocasa_env import RoboCasaEnvironment, TASKS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config")
    p.add_argument("--task", choices=TASKS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--vla", action="store_true")
    p.add_argument("--output", default="embodied_agent_harness/results/smoke")
    args = p.parse_args()
    config = load_config(args.config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    policy = None
    if args.vla:
        from embodied_agent_harness.skills.vla_skill import SmolVLA
        policy = SmolVLA(config["checkpoint"], config["backbone"], config["device"])
    results = []
    for task in ([args.task] if args.task else TASKS):
        env = None
        started = time.perf_counter()
        row = dict(task=task, seed=args.seed, ok=False)
        try:
            env = RoboCasaEnvironment(task, args.seed, output=output / task,
                                     obj_registries=config["obj_registries"], split=config["split"])
            obs = env.reset()
            row.update(state_shape=list(obs["state"].shape),
                       images={k: dict(shape=list(v.shape), std=float(v.std())) for k, v in obs["images"].items()},
                       initial_hash=env.initial_hash, official_horizon=env.max_steps,
                       instruction=env.instruction)
            assert all(v.std() > 0 and v.shape == (256, 256, 3) for v in obs["images"].values())
            if policy:
                policy.reset(args.seed, reset_metrics=True)
            for _ in range(args.steps):
                action = policy.next_action(env.observe(), env.task) if policy else env.idle_action()
                env.step(action)
            row.update(ok=True, steps=env.steps, success=env.success,
                       feedback=env.summary(), images_saved=env.save_images("smoke"),
                       vla_seconds=policy.seconds if policy else 0,
                       vla_chunk_calls=policy.calls if policy else 0)
        except Exception as exc:
            row.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        finally:
            if env:
                env.close()
        row["elapsed_seconds"] = time.perf_counter() - started
        results.append(row)
        (output / f"{task}.json").write_text(json.dumps(row, indent=2))
        print(json.dumps({k: v for k, v in row.items() if k not in ("feedback", "traceback")}), flush=True)
        if not row["ok"]:
            print(row["traceback"], flush=True)
    (output / "summary.json").write_text(json.dumps(results, indent=2))
    raise SystemExit(0 if all(r["ok"] for r in results) else 1)


if __name__ == "__main__":
    main()

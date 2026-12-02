"""JSON-lines console for Codex/local skill rehearsal, without a paid planner API."""
import argparse
import json
from pathlib import Path
import sys
import traceback
import importlib
from embodied_agent_harness.config import load_config
from embodied_agent_harness.environments.robocasa_env import RoboCasaEnvironment, TASKS
from embodied_agent_harness.harness.context import TaskContext
from embodied_agent_harness.evaluation.agent_harness import build_runtime
from embodied_agent_harness.evaluation.evaluate import implementation_fingerprint
from embodied_agent_harness.skills.vla_skill import SmolVLA


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config")
    p.add_argument("--task", choices=TASKS, default=TASKS[0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default="embodied_agent_harness/results/control")
    p.add_argument("--episode-timeout", type=float, default=7200)
    args = p.parse_args()
    c = load_config(args.config)
    policy = SmolVLA(c["checkpoint"], c["backbone"], c["device"])
    environment = None
    trial = 0
    source_start = None
    reloads = []

    def finish():
        if environment is not None:
            official_success = bool(environment.env._check_success())
            environment.close()
            (environment.output / "trial.json").write_text(json.dumps(dict(
                task=environment.task, seed=environment.seed, method="codex_manual",
                success=bool(environment.success), official_success=official_success,
                steps=environment.steps, initial_hash=environment.initial_hash, planner_requests=0,
                source_start=source_start, source_finish=implementation_fingerprint(),
                reloads=reloads), indent=2))

    def reset(task, seed):
        nonlocal environment, trial, source_start, reloads
        from embodied_agent_harness.environments import robocasa_env
        importlib.reload(robocasa_env)
        if environment:
            finish()
        directory = Path(args.output) / f"{trial:03d}_{task}_{seed}"
        trial += 1
        source_start, reloads = implementation_fingerprint(), []
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "implementation.json").write_text(json.dumps(source_start, indent=2))
        environment = robocasa_env.RoboCasaEnvironment(task, seed, output=directory,
                                           obj_registries=c["obj_registries"], split=c["split"],
                                           episode_timeout=args.episode_timeout)
        environment.reset(pair_snapshot=directory / "initial_snapshot")
        policy.reset(seed, reset_metrics=True)
        context = TaskContext(task, environment.instruction, seed, directory)
        registry, runtime = build_runtime(environment, policy, context)
        print(json.dumps(dict(event="ready", initial_hash=environment.initial_hash,
                              observation=registry.call("observe"))), flush=True)
        return registry, runtime

    registry, runtime = reset(args.task, args.seed)
    try:
        for line in sys.stdin:
            try:
                command = json.loads(line)
                if command.get("command") == "quit":
                    break
                if command.get("command") == "reset":
                    registry, runtime = reset(command["task"], command.get("seed", 0))
                    continue
                if command.get("command") == "reload":
                    from embodied_agent_harness.environments import robocasa_env
                    from embodied_agent_harness.skills import robot_skills
                    from embodied_agent_harness.evaluation import agent_harness
                    importlib.reload(robocasa_env)
                    importlib.reload(robot_skills)
                    importlib.reload(agent_harness)
                    environment.__class__ = robocasa_env.RoboCasaEnvironment
                    registry, runtime = agent_harness.build_runtime(environment, policy, registry.context)
                    reloads.append(dict(step=environment.steps,implementation=implementation_fingerprint()))
                    print(json.dumps(dict(event="reloaded")), flush=True)
                    continue
                if command.get("command") == "policy":
                    response = runtime.execute(command["source"])
                elif command.get("command") == "inspect":
                    from embodied_agent_harness.scripts import diagnostics
                    importlib.reload(diagnostics)
                    inspection = diagnostics.inspect_scene(environment, command.get("target"))
                    path = environment.output / f"inspection_{environment.steps:04d}_{command.get('target','robot')}.json"
                    path.write_text(json.dumps(inspection, indent=2))
                    print(json.dumps(dict(event="inspection", path=str(path), data=inspection)), flush=True)
                    continue
                elif command.get("command") == "action":
                    before = environment.steps
                    repeats = command.get("repeat",1)
                    if type(repeats) is not int or not 1 <= repeats <= 100:
                        raise ValueError("repeat must be in [1,100]")
                    for _ in range(min(repeats, environment.remaining())):
                        environment.step(command["action"])
                    response = dict(ok=True, steps=environment.steps-before)
                    registry.context.record(dict(kind="manual_action", action=command["action"], result=response))
                else:
                    response = registry.call(command["skill"], *command.get("args", []), **command.get("kwargs", {}))
                entry = dict(event="result", command=command, result=response, steps=environment.steps,
                             success=environment.success, vla_seconds=policy.seconds,
                             observation=environment.summary(), images=environment.save_images("manual"))
                with (environment.output / "control_trace.jsonl").open("a") as trace:
                    trace.write(json.dumps(entry) + "\n")
                print(json.dumps(entry), flush=True)
            except Exception as exc:
                print(json.dumps(dict(event="error", message=f"{type(exc).__name__}: {exc}")), flush=True)
    finally:
        finish()


if __name__ == "__main__":
    main()

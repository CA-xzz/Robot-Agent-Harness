"""Run a declared seed set on separate workers using one frozen implementation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from embodied_agent_harness.environments.robocasa_env import TASKS
from embodied_agent_harness.evaluation.evaluate import summarize
from embodied_agent_harness.evaluation.evaluate_baseline import atomic_json, stage_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    parser.add_argument("--task", choices=TASKS, default="PrepareCoffee")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--planner", choices=("api", "subagent"), default="subagent")
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.episodes < 1 or len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        raise ValueError("Use positive episode count and distinct nonnegative GPU IDs")
    output = args.output.resolve()
    source = output / "frozen_package"
    config = output / "config_frozen.yaml"
    if not (source / "embodied_agent_harness/evaluation/evaluate.py").exists() or not config.exists():
        raise ValueError("Freeze the implementation and configuration before starting workers")
    project_root = json.loads((output / "frozen_source.json").read_text())["project_root"]
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    workers = [dict(gpu=gpu, seeds=seeds[index::len(args.gpus)],
                    directory=str(output / "task_runs" / f"{args.task}_worker{index}"))
               for index, gpu in enumerate(args.gpus) if seeds[index::len(args.gpus)]]
    settings = dict(task=args.task, seeds=seeds, workers=workers, planner=args.planner,
                    record_video=args.record_video, reference_run=str(args.reference_run.resolve()),
                    source_root=str(source), project_root=project_root, config=str(config))
    campaign = output / "campaign.json"
    if campaign.exists() and json.loads(campaign.read_text()) != settings:
        raise ValueError("Worker assignment changed; choose another output directory")
    atomic_json(campaign, settings)
    for worker in workers:
        for seed in worker["seeds"]:
            snapshot, pair = stage_pair(args.reference_run, worker["directory"], args.task, seed)
            path = snapshot.parent / "pair.json"
            if path.exists() and json.loads(path.read_text()) != pair:
                raise ValueError("Paired scene metadata changed")
            atomic_json(path, pair)
    processes = []
    failures = []
    runner = source / "embodied_agent_harness/scripts/run_evaluation.sh"
    try:
        for worker in workers:
            directory = Path(worker["directory"])
            log = (directory / "runner.log").open("a")
            command = ["bash", str(runner), "--config", str(config), "--tasks", args.task,
                       "--methods", "harness", "--episodes", str(args.episodes),
                       "--seed-start", str(args.seed_start), "--worker-seeds",
                       *map(str, worker["seeds"]), "--planner", args.planner,
                       "--output", str(directory)]
            if args.record_video:
                command.append("--record-video")
            environment = dict(os.environ, RUA_GPU=str(worker["gpu"]), RUA_SOURCE_ROOT=str(source),
                               RUA_PROJECT_ROOT=project_root)
            process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
            processes.append((worker, process, log))
            print(json.dumps(dict(event="worker_started", **worker, pid=process.pid)), flush=True)
        while processes:
            for worker, process, log in list(processes):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                processes.remove((worker, process, log))
                if code:
                    failures.append(dict(worker=worker, exit_code=code))
                print(json.dumps(dict(event="worker_finished", **worker, exit_code=code)), flush=True)
            time.sleep(1)
    finally:
        for _, process, log in processes:
            process.terminate()
            process.wait()
            log.close()
    summarize(output)
    if failures:
        raise RuntimeError(json.dumps(failures))


if __name__ == "__main__":
    main()

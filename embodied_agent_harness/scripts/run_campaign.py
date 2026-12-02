"""Run task-level paired evaluations on explicitly selected GPUs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from embodied_agent_harness.environments.robocasa_env import TASKS
from embodied_agent_harness.evaluation.evaluate import summarize
from embodied_agent_harness.evaluation.provenance import freeze_source


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config")
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--methods", nargs="+", choices=("direct", "harness"), default=["direct", "harness"])
    p.add_argument("--gpus", type=int, nargs="+", default=[0])
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed-start", type=int, default=1000)
    p.add_argument("--planner", choices=("api", "subagent"), default="api")
    p.add_argument("--subagent-timeout", type=float, default=900)
    p.add_argument("--record-video", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.episodes < 1 or len(set(args.tasks)) != len(args.tasks) or len(set(args.methods)) != len(args.methods):
        p.error("Use positive episode counts and distinct tasks and methods")
    if len(set(args.gpus)) != len(args.gpus) or any(g < 0 for g in args.gpus):
        raise ValueError("Choose distinct nonnegative GPU IDs")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    frozen = freeze_source(args.output, args.config)
    settings = dict(gpus=args.gpus, episodes=args.episodes, seed_start=args.seed_start, tasks=args.tasks,
                    methods=args.methods, planner=args.planner, record_video=args.record_video,
                    subagent_timeout=args.subagent_timeout)
    manifest = args.output / "campaign.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError("Campaign settings changed; choose another output directory")
    manifest.write_text(json.dumps(settings, indent=2))
    pending, active, failures = list(args.tasks), {}, []
    runner = Path(__file__).with_name("run_evaluation.sh")
    try:
        while pending or active:
            for gpu in args.gpus:
                if gpu in active or not pending or failures:
                    continue
                task = pending.pop(0)
                folder = args.output / "task_runs" / task
                folder.mkdir(parents=True, exist_ok=True)
                log = (folder / "runner.log").open("a")
                env = dict(os.environ, RUA_GPU=str(gpu), RUA_SOURCE_ROOT=frozen["source_root"])
                command = ["bash", str(runner), "--tasks", task, "--episodes", str(args.episodes),
                           "--seed-start", str(args.seed_start), "--output", str(folder),
                           "--planner", args.planner, "--config", frozen["config"],
                           "--subagent-timeout", str(args.subagent_timeout), "--methods", *args.methods]
                if args.record_video:
                    command.append("--record-video")
                process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                active[gpu] = (task, process, log)
                print(json.dumps(dict(event="started", task=task, gpu=gpu, pid=process.pid)), flush=True)
            for gpu, (task, process, log) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                del active[gpu]
                if code:
                    failures.append(dict(task=task, exit_code=code))
                print(json.dumps(dict(event="finished", task=task, gpu=gpu, exit_code=code)), flush=True)
                summarize(args.output)
            if failures and not active:
                break
            if pending or active:
                time.sleep(5)
    finally:
        for task, process, log in active.values():
            process.terminate()
            process.wait()
            log.close()
    summarize(args.output)
    if failures:
        raise SystemExit(json.dumps(dict(failures=failures, unstarted=pending)))
    import sys
    labels = ["harness_subagent" if method == "harness" and args.planner == "subagent" else method
              for method in args.methods]
    subprocess.run([sys.executable, "-m", "embodied_agent_harness.scripts.verify_results",
                    "--output", str(args.output), "--episodes", str(args.episodes),
                    "--seed-start", str(args.seed_start), "--tasks", *args.tasks,
                    "--methods", *labels], check=True)
    if "harness" in args.methods:
        subprocess.run([sys.executable, "-m", "embodied_agent_harness.scripts.summarize_vla",
                        "--output", str(args.output)], check=True)


if __name__ == "__main__":
    main()

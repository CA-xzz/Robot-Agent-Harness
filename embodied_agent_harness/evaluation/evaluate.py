"""Paired-seed evaluation, resumable episode records, CSV/JSON aggregates."""
import argparse
import csv
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time
import traceback
from ..config import load_config
from ..environments.robocasa_env import RoboCasaEnvironment, TASKS
from ..harness.context import TaskContext
from ..planner.vlm_planner import VLMPlanner, FilePlanner
from ..planner.subagent_planner import SubagentPlanner
from ..skills.vla_skill import SmolVLA
from .direct_vla import run_direct
from .agent_harness import run_harness


def evaluation_seeds(seed_start, episodes, worker_seeds=None):
    declared = list(range(seed_start, seed_start + episodes))
    if worker_seeds is None:
        return declared
    if not worker_seeds or len(set(worker_seeds)) != len(worker_seeds):
        raise ValueError("Worker seeds must be nonempty and unique")
    if not set(worker_seeds).issubset(declared):
        raise ValueError("Worker seeds must belong to the declared episode range")
    return sorted(worker_seeds)


def implementation_fingerprint():
    root = Path(__file__).resolve().parents[1]
    files = {}
    for folder in ("environments", "skills", "harness", "planner", "evaluation"):
        for path in sorted((root / folder).glob("*.py")):
            files[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def summarize(output):
    output = Path(output)
    rows = [json.loads(p.read_text()) for p in sorted(output.rglob("episode.json"))
            if p.parent.name in ("direct", "harness", "harness_manual", "harness_subagent")]
    summaries = []
    for task in TASKS:
        for method in sorted({r["method"] for r in rows}):
            group = [r for r in rows if r["task"] == task and r["method"] == method]
            if not group:
                continue
            valid = [r for r in group if r["status"] == "completed"]
            row = dict(task=task, method=method, episodes=len(group), completed=len(valid),
                       errors=len(group) - len(valid), successes=sum(r["success"] for r in valid),
                       success_rate=sum(r["success"] for r in valid) / len(valid) if valid else None)
            for field in ("execution_seconds", "planner_seconds", "vla_seconds", "environment_steps",
                          "skill_calls", "replans", "planner_input_tokens", "planner_output_tokens"):
                row["average_" + field] = statistics.mean(r[field] for r in valid) if valid else None
            successful = [r["execution_seconds"] for r in valid if r["success"]]
            row["average_success_execution_seconds"] = statistics.mean(successful) if successful else None
            summaries.append(row)
    for name, data in (("episodes", rows), ("summary", summaries)):
        (output / f"{name}.json").write_text(json.dumps(data, indent=2))
        if data:
            keys = list(dict.fromkeys(k for row in data for k in row if k != "traceback"))
            with (output / f"{name}.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(data)
    return summaries


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config")
    p.add_argument("--tasks", nargs="+", choices=TASKS)
    p.add_argument("--methods", nargs="+", choices=("direct", "harness"), default=["direct", "harness"])
    p.add_argument("--episodes", type=int)
    p.add_argument("--seed-start", type=int)
    p.add_argument("--worker-seeds", type=int, nargs="+",
                   help="Fixed worker subset of the declared seed range; use separate worker outputs")
    p.add_argument("--planner", choices=("api", "manual", "subagent"), default="api")
    p.add_argument("--subagent-timeout", type=float, default=900)
    p.add_argument("--record-video", action="store_true")
    p.add_argument("--policy-dir", default="embodied_agent_harness/configs/manual_policies")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--output", required=True)
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        print(json.dumps(summarize(output), indent=2))
        return
    c = load_config(args.config)
    tasks = args.tasks or c["tasks"]
    episodes = args.episodes or c["episodes"]
    seed_start = c["seed_start"] if args.seed_start is None else args.seed_start
    if episodes < 1:
        raise ValueError("episodes must be positive")
    seeds = evaluation_seeds(seed_start, episodes, args.worker_seeds)
    planner = None
    if "harness" in args.methods:
        if args.planner == "api":
            planner = VLMPlanner(c["planner_timeout"], c["planner_max_output_tokens"])
        elif args.planner == "subagent":
            planner = SubagentPlanner(args.subagent_timeout)
        else:
            planner = FilePlanner(args.policy_dir)
    signature = dict(config=c, tasks=tasks, methods=args.methods, episodes=episodes,
                     vla_conditioning="checkpoint_task_label",
                     reset_protocol="official_scene_replay_v1",
                     implementation=implementation_fingerprint(),
                     seed_start=seed_start, max_steps=args.max_steps, planner=args.planner,
                     record_video=args.record_video,
                     subagent_timeout=args.subagent_timeout if args.planner == "subagent" else None,
                     planner_model=planner.model if planner else None,
                     planner_options=({"base_url": planner.base_url, "api_style": planner.api_style,
                                       "reasoning_effort": planner.reasoning_effort}
                                      if isinstance(planner, VLMPlanner) else None),
                     checkpoint=json.loads((Path(c["checkpoint"]) / "download_manifest.json").read_text()))
    if args.worker_seeds is not None:
        signature["worker_seeds"] = seeds
    manifest = output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["settings"] != signature:
        raise ValueError("Run configuration changed; use a new output directory")
    if not manifest.exists():
        manifest.write_text(json.dumps(dict(created_at=datetime.now(timezone.utc).isoformat(), settings=signature), indent=2))
    policy = SmolVLA(c["checkpoint"], c["backbone"], c["device"])
    for task in tasks:
        for seed in seeds:
            i = seed - seed_start
            methods = args.methods if i % 2 == 0 else list(reversed(args.methods))
            for method in methods:
                label = f"harness_{args.planner}" if method == "harness" and args.planner != "api" else method
                directory = output / task / str(seed) / label
                if (directory / "episode.json").exists():
                    previous = json.loads((directory / "episode.json").read_text())
                    if previous["status"] != "completed":
                        raise RuntimeError(f"Unresolved infrastructure error at {directory}; inspect it before resuming")
                    continue
                env = None
                row = dict(task=task, seed=seed, method=label, status="error", success=False,
                           planner_transport=args.planner if method == "harness" else None,
                           planner_token_usage_available=args.planner != "subagent" if method == "harness" else True,
                           vla_conditioning="checkpoint_task_label",
                           execution_seconds=0., planner_seconds=0., vla_seconds=0.,
                           environment_steps=0, skill_calls=0, replans=0,
                           planner_input_tokens=0, planner_output_tokens=0)
                directory.mkdir(parents=True, exist_ok=True)
                context = None
                started = None
                try:
                    env = RoboCasaEnvironment(task, seed, max_steps=args.max_steps, output=directory,
                                               episode_timeout=c["episode_timeout"], split=c["split"],
                                               obj_registries=c["obj_registries"], record_video=args.record_video)
                    env.reset(pair_snapshot=output / task / str(seed) / "initial_snapshot")
                    pair_path = output / task / str(seed) / "pair.json"
                    pair = dict(seed=seed, initial_hash=env.initial_hash, horizon=env.max_steps,
                                instruction=env.instruction)
                    if pair_path.exists() and json.loads(pair_path.read_text()) != pair:
                        raise RuntimeError("Paired initial scene/state mismatch; evaluation aborted")
                    pair_path.write_text(json.dumps(pair, indent=2))
                    row.update(initial_hash=env.initial_hash, horizon=env.max_steps, instruction=env.instruction)
                    context = TaskContext(task, env.instruction, seed, directory)
                    env.save_images("initial")
                    started = time.perf_counter()
                    if method == "direct":
                        run_direct(env, policy, context)
                    else:
                        run_harness(env, policy, context, planner, c["max_replans"], c["policy_timeout"])
                    row.update(status="completed", success=bool(env.success),
                               stop_reason="success" if env.success else
                               ("episode_timeout" if env.timed_out else
                                ("step_limit" if not env.remaining() else "replan_limit")))
                except Exception as exc:
                    row.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
                finally:
                    if started is not None:
                        row["execution_seconds"] = time.perf_counter() - started
                    if env:
                        row.update(environment_steps=env.steps, vla_seconds=policy.seconds,
                                   vla_chunk_calls=policy.calls, vla_actions=policy.actions)
                        env.close()
                    if context:
                        row.update(planner_seconds=context.planner_seconds,
                                   planner_input_tokens=context.planner_input_tokens,
                                   planner_output_tokens=context.planner_output_tokens,
                                   skill_calls=sum(r["kind"] == "skill" for r in context.history),
                                   replans=context.replans)
                        row['vla_execution'] = context.planner_context()['vla_execution']
                (directory / "episode.json").write_text(json.dumps(row, indent=2))
                summarize(output)
                print(json.dumps({k: v for k, v in row.items() if k != "traceback"}), flush=True)
                if row["status"] == "error":
                    print(row["traceback"], flush=True)
                    raise SystemExit(1)


if __name__ == "__main__":
    main()

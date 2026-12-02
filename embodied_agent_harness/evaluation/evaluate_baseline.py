"""Evaluate a checkpoint-backed VLA on saved, paired RoboCasa scenes."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import time
import traceback
import uuid

from ..config import load_config
from ..environments.robocasa_env import EpisodeLimit, RoboCasaEnvironment, TASKS
from ..harness.context import TaskContext


METHOD = "direct_groot_n15_posttrained"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_text(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(value)
    temporary.replace(path)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def stage_pair(reference_run, output, task, seed):
    """Copy the previously evaluated scene without changing the reference run."""
    source = Path(reference_run) / "task_runs" / task / task / str(seed)
    pair = json.loads((source / "pair.json").read_text())
    target = Path(output) / task / str(seed)
    snapshot = target / "initial_snapshot"
    snapshot.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name in ("scene.json", "scene.xml", "state.npz"):
        original = source / "initial_snapshot" / name
        copied = snapshot / name
        digest = sha256(original)
        if copied.exists() and sha256(copied) != digest:
            raise ValueError(f"Paired snapshot changed: {copied}")
        if not copied.exists():
            shutil.copy2(original, copied)
        digests[name] = digest
    provenance = dict(reference_directory=str(source.resolve()), files=digests, **pair)
    record = target / "reference_pair.json"
    if record.exists() and json.loads(record.read_text()) != provenance:
        raise ValueError("Reference pair metadata changed")
    atomic_json(record, provenance)
    return snapshot, pair


def summarize(output, method=METHOD):
    rows = [json.loads(path.read_text()) for path in
            sorted(Path(output).glob(f"*/*/{method}/episode.json"))]
    summary = []
    for task in TASKS:
        group = [row for row in rows if row["task"] == task]
        if not group:
            continue
        completed = [row for row in group if row["status"] == "completed"]
        successes = sum(row["success"] for row in completed)
        summary.append(dict(task=task, method=method, episodes=len(group),
                            completed=len(completed), errors=len(group)-len(completed),
                            successes=successes,
                            success_rate=successes/len(completed) if completed else None))
    for name, values in (("episodes", rows), ("summary", summary)):
        atomic_json(Path(output) / f"{name}.json", values)
        if values:
            keys = list(dict.fromkeys(key for row in values for key in row if key != "traceback"))
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(values)
            atomic_text(Path(output) / f"{name}.csv", stream.getvalue())
    return summary


def source_fingerprint(output):
    root = Path(__file__).resolve().parents[1]
    files = {}
    for folder in ("environments", "harness", "evaluation", "baselines"):
        for path in sorted((root / folder).rglob("*.py")):
            relative = path.relative_to(root)
            files[str(relative)] = sha256(path)
            target = Path(output) / "source_snapshot" / relative
            if target.exists() and sha256(target) != files[str(relative)]:
                raise ValueError(f"Implementation changed: {relative}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".tmp")
                shutil.copy2(path, temporary)
                temporary.replace(target)
    return files


def run_episode(policy, config, task, seed, directory, snapshot, pair, *, record_video, method=METHOD):
    row = dict(task=task, seed=seed, method=method, status="error", success=False,
               planner_transport=None, planner_input_tokens=0, planner_output_tokens=0,
               planner_seconds=0.0, skill_calls=0, replans=0, execution_seconds=0.0,
               environment_steps=0, vla_seconds=0.0, vla_chunk_calls=0, vla_actions=0)
    directory.mkdir(parents=True, exist_ok=True)
    env = None
    started = None
    try:
        env = RoboCasaEnvironment(task, seed, output=directory,
                                   episode_timeout=config["episode_timeout"],
                                   split=config["split"], obj_registries=config["obj_registries"],
                                   record_video=record_video)
        env.reset(pair_snapshot=snapshot)
        actual_pair = dict(seed=seed, initial_hash=env.initial_hash, horizon=env.max_steps,
                           instruction=env.instruction)
        if actual_pair != pair:
            raise ValueError("Initial scene, instruction, or official horizon differs from reference")
        row.update(actual_pair)
        context = TaskContext(task, env.instruction, seed, directory)
        env.save_images("initial")
        policy.reset(seed, reset_metrics=True)
        # Language preprocessing is checkpoint-specific and documented by the adapter.
        if policy.metadata["conditioning"] not in ("natural_language", "checkpoint_task_label"):
            raise ValueError("Unknown checkpoint language contract")
        conditioning = env.instruction if policy.metadata["conditioning"] == "natural_language" else task
        context.record(dict(kind="vla_conditioning", instruction=env.instruction,
                            model_instruction=conditioning, metadata=policy.metadata))
        row["vla_conditioning"] = policy.metadata["conditioning"]
        started = time.perf_counter()
        while env.remaining() and not env.success:
            try:
                env.step(policy.next_action(env.observe(), conditioning))
            except EpisodeLimit as exc:
                context.record(dict(kind="episode_limit", message=str(exc)))
                break
            if env.steps % policy.n_action_steps == 0:
                context.record(dict(kind="action_chunk", steps=env.steps,
                                    vla_seconds=policy.seconds, success=env.success))
        context.record(dict(kind="final_observation", observation=env.summary(),
                            images=env.save_images("final")))
        row.update(status="completed", success=bool(env.success),
                   stop_reason="success" if env.success else
                   ("episode_timeout" if env.timed_out else "step_limit"))
    except Exception as exc:
        row.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    finally:
        if started is not None:
            row["execution_seconds"] = time.perf_counter() - started
        if env:
            row.update(environment_steps=env.steps, vla_seconds=policy.seconds,
                       vla_chunk_calls=policy.calls, vla_actions=policy.actions)
            env.close()
    atomic_json(directory / "episode.json", row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8765")
    parser.add_argument("--backend", choices=("groot", "pi05"), default="groot")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, required=True)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--worker-seeds", type=int, nargs="+",
                        help="Disjoint subset of the declared seed range for this worker")
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--record-video", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    worker_seeds = args.worker_seeds if args.worker_seeds is not None else seeds
    if len(worker_seeds) != len(set(worker_seeds)) or not set(worker_seeds).issubset(seeds):
        parser.error("--worker-seeds must be distinct members of the declared seed range")
    if args.backend == "pi05":
        from ..baselines.pi05_client import Pi05Client as Client
    else:
        from ..baselines.groot_client import GR00TClient as Client
    config = load_config(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    implementation = source_fingerprint(args.output)
    for task in args.tasks:
        policy = Client(endpoint=args.endpoint, task=task)
        method = policy.metadata["method"]
        try:
            settings = dict(method=method, task=task, seeds=seeds, model=policy.metadata,
                            simulation={key: config[key] for key in
                                        ("split", "obj_registries", "episode_timeout")},
                            implementation=implementation, record_video=args.record_video,
                            reference_run=str(args.reference_run.resolve()))
            manifest = args.output / f"manifest_{task}.json"
            if manifest.exists() and json.loads(manifest.read_text())["settings"] != settings:
                raise ValueError("Run settings changed; use a new output directory")
            if not manifest.exists():
                atomic_json(manifest, dict(created_at=datetime.now(timezone.utc).isoformat(),
                                           settings=settings))
            for seed in worker_seeds:
                directory = args.output / task / str(seed) / method
                if (directory / "episode.json").exists():
                    previous = json.loads((directory / "episode.json").read_text())
                    if previous["status"] != "completed":
                        raise RuntimeError(f"Unresolved infrastructure error: {directory}")
                    continue
                snapshot, pair = stage_pair(args.reference_run, args.output, task, seed)
                row = run_episode(policy, config, task, seed, directory, snapshot, pair,
                                  record_video=args.record_video, method=method)
                summarize(args.output, method)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                if row["status"] != "completed":
                    raise RuntimeError(f"Infrastructure error: {row['error']}")
        finally:
            if hasattr(policy, "close"):
                policy.close()


if __name__ == "__main__":
    main()

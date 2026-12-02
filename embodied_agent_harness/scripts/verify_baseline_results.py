"""Check coverage, saved scene pairing, model contracts, actions and outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from embodied_agent_harness.environments.robocasa_env import TASKS, canonical_scene
from embodied_agent_harness.evaluation.evaluate_baseline import METHOD, sha256, summarize


def verify(output, tasks, seeds, method=METHOD):
    output = Path(output)
    expected = {(task, seed) for task in tasks for seed in seeds}
    problems, found = [], set()
    for path in sorted(output.glob(f"*/*/{method}/episode.json")):
        row = json.loads(path.read_text())
        key = (row["task"], row["seed"])
        if key in found:
            problems.append(f"Duplicate episode: {key}")
        found.add(key)
        if row["status"] != "completed":
            problems.append(f"Incomplete episode: {key}")
            continue
        if row["method"] != method or row["planner_transport"] is not None:
            problems.append(f"Wrong method: {key}")
        pair = json.loads((path.parent.parent / "reference_pair.json").read_text())
        for field in ("seed", "initial_hash", "horizon", "instruction"):
            if row[field] != pair[field]:
                problems.append(f"Reference pair differs: {key} {field}")
        for name, digest in pair["files"].items():
            if sha256(path.parent.parent / "initial_snapshot" / name) != digest:
                problems.append(f"Snapshot digest differs: {key} {name}")
        with np.load(path.with_name("initial_state.npz")) as state:
            physical = np.concatenate((state["qpos"], state["qvel"]))
        scene = json.loads(path.with_name("scene.json").read_text())
        digest = hashlib.sha256(physical.tobytes() +
                                json.dumps(canonical_scene(scene), sort_keys=True).encode()).hexdigest()
        if digest != row["initial_hash"]:
            problems.append(f"Initial state hash differs: {key}")
        with np.load(path.with_name("actions.npz")) as data:
            actions = data["actions"]
        steps = row["environment_steps"]
        if actions.shape != (steps, 12) or not np.isfinite(actions).all():
            problems.append(f"Invalid action log: {key}")
        if not 0 <= steps <= row["horizon"] or row["vla_actions"] < steps:
            problems.append(f"Action count differs: {key}")
        events = [json.loads(line) for line in path.with_name("events.jsonl").read_text().splitlines()]
        final = [event for event in events if event["kind"] == "final_observation"]
        if len(final) != 1 or bool(final[0]["observation"]["success"]) != row["success"]:
            problems.append(f"Outcome differs: {key}")
        if any(event["kind"] in ("planner", "skill") for event in events):
            problems.append(f"Unexpected planner or skill in direct model run: {key}")
        manifest = json.loads((output / f"manifest_{row['task']}.json").read_text())["settings"]
        conditioning = [event for event in events if event["kind"] == "vla_conditioning"]
        if len(conditioning) != 1 or conditioning[0]["metadata"] != manifest["model"]:
            problems.append(f"Checkpoint metadata differs: {key}")
        else:
            contract = manifest["model"]["conditioning"]
            instruction = row["instruction"] if contract == "natural_language" else row["task"]
            if contract not in ("natural_language", "checkpoint_task_label") or \
                    conditioning[0]["model_instruction"] != instruction:
                problems.append(f"Model conditioning differs: {key}")
    if found != expected:
        problems.append(f"Coverage differs: missing={sorted(expected-found)}, extra={sorted(found-expected)}")
    implementations = []
    for task in tasks:
        path = output / f"manifest_{task}.json"
        if not path.exists():
            problems.append(f"Missing manifest: {task}")
            continue
        settings = json.loads(path.read_text())["settings"]
        if settings["task"] != task or settings["seeds"] != list(seeds):
            problems.append(f"Manifest coverage differs: {task}")
        implementations.append(settings["implementation"])
        for name, digest in settings["model"].get("adapter_fingerprint", {}).items():
            if settings["implementation"].get("baselines/" + name) != digest:
                problems.append(f"Running model adapter differs from saved source: {task} {name}")
        required_adapter = ({"pi05_server.py", "pi05_client.py", "groot_client.py", "download_groot.py"}
                            if method.startswith("direct_pi05_") else {"groot_server.py", "groot_client.py"})
        if set(settings["model"].get("adapter_fingerprint", {})) != required_adapter:
            problems.append(f"Model adapter provenance missing: {task}")
        for name, digest in settings["implementation"].items():
            source = output / "source_snapshot" / name
            if not source.exists() or sha256(source) != digest:
                problems.append(f"Implementation differs: {task} {name}")
    if implementations and any(value != implementations[0] for value in implementations):
        problems.append("Implementation changed across tasks")
    return dict(passed=not problems, expected_episodes=len(expected), observed_episodes=len(found),
                paired_scenes=len(found), problems=problems)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--method", default=METHOD)
    args = parser.parse_args()
    report = verify(args.output, args.tasks, range(args.seed_start, args.seed_start+args.episodes), args.method)
    (args.output / "verification.json").write_text(json.dumps(report, indent=2))
    summarize(args.output, args.method)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

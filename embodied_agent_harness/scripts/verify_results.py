"""Check episode coverage, paired states, action logs, official outcomes and usage."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from embodied_agent_harness.environments.robocasa_env import TASKS, canonical_scene
from embodied_agent_harness.evaluation.evaluate import summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed-start", type=int, default=1000)
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--methods", nargs="+", choices=("direct","harness","harness_subagent"), default=["direct","harness"])
    args = p.parse_args()
    expected = {(t, s, m) for t in args.tasks for s in range(args.seed_start, args.seed_start + args.episodes)
                for m in args.methods}
    rows, problems, pairs = {}, [], {}
    subagent_tasks, planner_models = [], set()
    usage = dict(requests=0, api_requests=0, subagent_requests=0, input_tokens=0, output_tokens=0)
    for path in sorted(args.output.rglob("episode.json")):
        if path.parent.name not in ("direct", "harness", "harness_subagent"):
            continue
        row = json.loads(path.read_text())
        key = (row["task"], row["seed"], row["method"])
        if key in rows:
            problems.append(f"Duplicate episode: {key}")
        rows[key] = row
        if row["status"] != "completed":
            problems.append(f"Incomplete episode: {key}")
            continue
        with np.load(path.with_name("initial_state.npz")) as state:
            physical = np.concatenate((state["qpos"], state["qvel"]))
        meta = json.loads(path.with_name("scene.json").read_text())
        digest = hashlib.sha256(physical.tobytes() + json.dumps(canonical_scene(meta), sort_keys=True).encode()).hexdigest()
        if digest != row["initial_hash"]:
            problems.append(f"Initial hash mismatch: {key}")
        pairs.setdefault(key[:2], []).append((digest, row["instruction"], row["horizon"]))
        if row["environment_steps"]:
            with np.load(path.with_name("actions.npz")) as data:
                actions = data["actions"]
            if actions.shape != (row["environment_steps"], 12) or not np.isfinite(actions).all():
                problems.append(f"Invalid action log: {key}")
        events = [json.loads(line) for line in path.with_name("events.jsonl").read_text().splitlines()]
        planner_events=[x for x in events if x['kind']=='planner']
        for key_name,usage_name in (('planner_input_tokens','input_tokens'),('planner_output_tokens','output_tokens')):
            if row[key_name]!=sum(x['usage'].get(usage_name,0) for x in planner_events):
                problems.append(f"Planner token count mismatch: {key} {key_name}")
        if row.get('vla_conditioning')=='checkpoint_task_label':
            if key[2]=='direct':
                labels=[x.get('model_task_label') for x in events if x['kind']=='vla_conditioning']
                if labels!=[row['task']]:
                    problems.append(f"Direct VLA conditioning mismatch: {key}")
            for event in events:
                if event['kind']=='skill':
                    data=event['result'].get('data',{})
                    if data.get('backend')=='smolvla' and not data.get('model_task_label'):
                        problems.append(f"VLA skill conditioning is not logged: {key}")
        observations = [x["observation"] for x in events if x["kind"] in ("feedback", "final_observation")]
        if not observations or bool(observations[-1]["success"]) != row["success"]:
            problems.append(f"Outcome log mismatch: {key}")
        if key[2] in ("harness", "harness_subagent"):
            skills = [x for x in events if x["kind"] == "skill"]
            if sum(x["result"]["steps"] for x in skills) != row["environment_steps"]:
                problems.append(f"Skill step count mismatch: {key}")
            if len(skills) != row["skill_calls"]:
                problems.append(f"Skill call count mismatch: {key}")
        for event in events:
            if event["kind"] == "planner":
                usage["requests"] += 1
                transport = event.get("transport", "api")
                usage["subagent_requests" if transport == "subagent" else "api_requests"] += 1
                if key[2] == "harness_subagent":
                    planner_models.add(event["model"])
                    subagent_tasks.append(event.get("agent_task"))
                    if transport != "subagent" or not event.get("agent_task") or event.get("token_usage_available") is not False:
                        problems.append(f"Subagent provenance missing: {key}")
                    request_dir = path.parent / "planner_requests"
                    matches = [p for p in request_dir.glob("*/request.json")
                               if json.loads(p.read_text()).get("request_id") == event["response_id"]]
                    if len(matches) != 1 or hashlib.sha256(matches[0].read_bytes()).hexdigest() != event["request_sha256"]:
                        problems.append(f"Subagent request mismatch: {key}")
                    elif not matches[0].with_name("response.json").exists():
                        problems.append(f"Subagent response missing: {key}")
                    else:
                        response = json.loads(matches[0].with_name("response.json").read_text())
                        request = json.loads(matches[0].read_text())
                        if any(response.get(k) != v for k, v in {
                                "request_id": event["response_id"],
                                "request_sha256": event["request_sha256"],
                                "model": event["model"], "agent_task": event["agent_task"]}.items()):
                            problems.append(f"Subagent response provenance mismatch: {key}")
                        from embodied_agent_harness.planner.vlm_planner import extract_policy
                        policy = path.parent / f"policy_{request['input']['context']['replans']}.py"
                        if not policy.exists() or policy.read_text() != extract_policy(response["policy"]):
                            problems.append(f"Subagent executed policy mismatch: {key}")
                usage["input_tokens"] += event["usage"].get("input_tokens", 0)
                usage["output_tokens"] += event["usage"].get("output_tokens", 0)
    for key, pair in pairs.items():
        if len(pair) != len(args.methods) or any(item!=pair[0] for item in pair):
            problems.append(f"Unmatched pair: {key}")
    if set(rows) != expected:
        problems.append(f"Episode coverage differs: missing={sorted(expected-set(rows))}, extra={sorted(set(rows)-expected)}")
    if len(subagent_tasks) != len(set(subagent_tasks)):
        problems.append("A planning subagent was reused across requests")
    manifest_records = [(p, json.loads(p.read_text())["settings"])
                        for p in args.output.rglob("manifest.json")]
    manifests = [settings for _, settings in manifest_records]
    if not manifests:
        problems.append("Run manifests are missing")
    else:
        if planner_models and planner_models != {manifests[0]["planner_model"]}:
            problems.append("Recorded planner model differs from manifest")
        for field in ("implementation", "checkpoint", "config", "methods", "episodes", "seed_start",
                      "max_steps", "record_video", "subagent_timeout", "planner", "planner_model", "planner_options", "reset_protocol", "vla_conditioning"):
            if any(m.get(field) != manifests[0].get(field) for m in manifests):
                problems.append(f"Run setting differs across tasks: {field}")
        if set(t for m in manifests for t in m["tasks"]) != set(args.tasks):
            problems.append("Manifest task coverage differs")
        if any(m["episodes"] != args.episodes or m["seed_start"] != args.seed_start for m in manifests):
            problems.append("Manifest episode range differs")
        declared_episodes = []
        for path, settings in manifest_records:
            full_range = list(range(settings["seed_start"], settings["seed_start"] + settings["episodes"]))
            seeds = settings.get("worker_seeds", full_range)
            if not seeds or len(seeds) != len(set(seeds)) or not set(seeds).issubset(full_range):
                problems.append(f"Invalid worker seed assignment: {path}")
            labels = [(f"harness_{settings['planner']}" if method == "harness" and
                       settings["planner"] != "api" else method) for method in settings["methods"]]
            declared = {(task, seed, method) for task in settings["tasks"] for seed in seeds for method in labels}
            actual = set()
            for episode in path.parent.rglob("episode.json"):
                if episode.parent.name in args.methods:
                    value = json.loads(episode.read_text())
                    actual.add((value["task"], value["seed"], value["method"]))
            if actual != declared:
                problems.append(f"Worker episode coverage differs: {path}")
            declared_episodes.extend(declared)
        if len(declared_episodes) != len(set(declared_episodes)) or set(declared_episodes) != expected:
            problems.append("Worker assignments do not cover the declared evaluation exactly once")
        for name,digest in manifests[0]['implementation'].items():
            source=args.output/'source_snapshot'/name
            if not source.exists() or hashlib.sha256(source.read_bytes()).hexdigest()!=digest:
                problems.append(f"Saved implementation differs from manifest: {name}")
    report = dict(passed=not problems, expected_episodes=len(expected), observed_episodes=len(rows),
                  pairs=len(pairs), planner_usage=usage,
                  unique_subagents=len(set(subagent_tasks)), subagent_models=sorted(planner_models),
                  problems=problems)
    (args.output / "verification.json").write_text(json.dumps(report, indent=2))
    summarize(args.output)
    print(json.dumps(report, indent=2))
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Summarize real VLA actions and validate them against recorded skill events."""
import argparse
import json
from pathlib import Path


def summarize_vla(output):
    groups, details, problems = {}, [], []
    for path in sorted(output.rglob("episode.json")):
        if path.parent.name not in ("harness", "harness_subagent"):
            continue
        row = json.loads(path.read_text())
        if row["status"] != "completed":
            continue
        events = [json.loads(line) for line in path.with_name("events.jsonl").read_text().splitlines()]
        results = [event["result"] for event in events if event["kind"] == "skill"
                   and event["result"].get("data", {}).get("backend") == "smolvla"]
        if any("vla_actions" not in result["data"] for result in results):
            problems.append(f"Missing VLA action count: {row['task']}/{row['seed']}")
        counts = [result["data"].get("vla_actions", 0) for result in results]
        observed = dict(calls=sum(count > 0 for count in counts), actions=sum(counts),
                        successful_calls=sum(result["ok"] and count > 0
                                             for result, count in zip(results, counts)))
        if row.get("vla_execution") != observed or row.get("vla_actions") != observed["actions"]:
            problems.append(f"VLA metric mismatch: {row['task']}/{row['seed']}")
        detail = dict(task=row["task"], seed=row["seed"], method=row["method"],
                      task_success=row["success"], stop_reason=row["stop_reason"],
                      environment_steps=row["environment_steps"], **observed)
        details.append(detail)
        key = (row["task"], row["method"])
        group = groups.setdefault(key, dict(episodes=0, task_successes=0, episodes_with_vla=0,
                                           calls=0, actions=0, successful_calls=0,
                                           zero_action_seeds=[], successful_vla_seeds=[]))
        group["episodes"] += 1
        group["task_successes"] += bool(row["success"])
        group["episodes_with_vla"] += observed["actions"] > 0
        for field in ("calls", "actions", "successful_calls"):
            group[field] += observed[field]
        if not observed["actions"]:
            group["zero_action_seeds"].append(row["seed"])
        if observed["successful_calls"]:
            group["successful_vla_seeds"].append(row["seed"])
    return dict(metric_validation_passed=not problems,
                completed_harness_episodes=len(details),
                definitions={
                    "calls": "Skill calls with at least one real VLA action; zero-action calls are excluded.",
                    "successful_calls": "Positive-action VLA skills whose recorded stopping condition succeeded.",
                    "task_successes": "Official task success, including any subsequent Harness recovery.",
                },
                groups=[dict(task=task, method=method, **values)
                        for (task, method), values in sorted(groups.items())],
                episodes=details, problems=problems)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize_vla(args.output)
    target = args.output / "vla_summary.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(report=str(target),
                          metric_validation_passed=report["metric_validation_passed"],
                          completed_harness_episodes=report["completed_harness_episodes"],
                          groups=report["groups"], problems=report["problems"]), indent=2))
    if report["problems"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

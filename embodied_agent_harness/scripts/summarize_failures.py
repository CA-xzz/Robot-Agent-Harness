"""Summarize recorded termination reasons and skill failures without rerunning episodes."""
import argparse
from collections import Counter
import json
from pathlib import Path


def summarize(output):
    groups = {}
    for path in sorted(output.rglob("episode.json")):
        if path.parent.name not in ("direct", "harness", "harness_subagent"):
            continue
        row = json.loads(path.read_text())
        key = (row["task"], row["method"])
        group = groups.setdefault(key, dict(episodes=0, completed=0, successes=0,
                                            stop_reasons=Counter(), skills={},
                                            execution_errors=Counter(), infrastructure_errors=Counter()))
        group["episodes"] += 1
        group["completed"] += row["status"] == "completed"
        group["successes"] += bool(row["success"])
        group["stop_reasons"][row.get("stop_reason", "error")] += 1
        if row.get("error"):
            group["infrastructure_errors"][row["error"]] += 1
        events_path = path.with_name("events.jsonl")
        if not events_path.exists():
            continue
        for line in events_path.read_text().splitlines():
            event = json.loads(line)
            if event["kind"] == "skill":
                skill = group["skills"].setdefault(event["skill"], dict(calls=0, successful=0,
                                                                        failed=0, failure_messages=Counter()))
                result = event["result"]
                skill["calls"] += 1
                skill["successful"] += bool(result["ok"])
                skill["failed"] += not result["ok"]
                if not result["ok"]:
                    skill["failure_messages"][result["message"]] += 1
            elif event["kind"] == "execution_error":
                group["execution_errors"][event["message"]] += 1
    return [dict(task=task, method=method, **data)
            for (task, method), data in sorted(groups.items())]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.output)
    target = args.output / "failure_summary.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(target)


if __name__ == "__main__":
    main()

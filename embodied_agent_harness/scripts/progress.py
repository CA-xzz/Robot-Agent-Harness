"""Compact, read-only progress for a paired evaluation directory."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows, active = [], []
    for file in sorted(args.output.rglob("episode.json")):
        if file.parent.name in ("direct", "harness", "harness_subagent"):
            rows.append(json.loads(file.read_text()))
    for file in sorted(args.output.rglob("events.jsonl")):
        if file.parent.name not in ("direct", "harness", "harness_subagent") or file.with_name("episode.json").exists():
            continue
        events = []
        for line in file.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        if not events:
            continue
        steps = (sum(x["result"]["steps"] for x in events if x["kind"] == "skill")
                 if file.parent.name in ("harness", "harness_subagent") else max(x.get("steps", 0) for x in events))
        active.append(dict(task=file.parents[2].name, seed=int(file.parents[1].name),
                           method=file.parent.name, steps=steps, last_event=events[-1]["kind"]))
    groups = []
    for task, method in sorted({(r["task"], r["method"]) for r in rows}):
        g = [r for r in rows if r["task"] == task and r["method"] == method]
        groups.append(dict(task=task, method=method, completed=sum(r["status"] == "completed" for r in g),
                           successes=sum(r["success"] for r in g), errors=sum(r["status"] != "completed" for r in g)))
    print(json.dumps(dict(completed=sum(r["status"] == "completed" for r in rows),
                          errors=sum(r["status"] != "completed" for r in rows), groups=groups, active=active)))


if __name__ == "__main__":
    main()

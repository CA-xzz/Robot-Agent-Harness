"""Combine verified original, repaired Harness and additional VLA evaluations."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


def verified_rows(root, methods, tasks):
    verification = json.loads((root / "verification.json").read_text())
    if not verification["passed"]:
        raise ValueError(f"Result verification failed: {root}")
    rows = []
    for path in root.rglob("episode.json"):
        if path.parent.name in methods:
            rows.append(json.loads(path.read_text()))
    expected = {(task, seed, method) for task in tasks for seed in range(1000, 1010)
                for method in methods}
    actual = [(row["task"], row["seed"], row["method"]) for row in rows]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError(f"Coverage differs: {root}")
    if any(row["status"] != "completed" for row in rows):
        raise ValueError(f"Incomplete episodes: {root}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--coffee-repair", type=Path, required=True)
    parser.add_argument("--repair-version", default="v5")
    parser.add_argument("--repair-tasks", nargs="+", default=["PrepareCoffee"])
    parser.add_argument("--groot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tasks = ["GetToastedBread", "RecycleBottlesByType", "PrepareCoffee"]
    original = verified_rows(args.reference, ["direct", "harness_subagent"], tasks)
    if "PrepareCoffee" not in args.repair_tasks or not set(args.repair_tasks).issubset(tasks):
        raise ValueError("Repair tasks must include PrepareCoffee and use supported tasks")
    repaired = verified_rows(args.coffee_repair, ["harness_subagent"], args.repair_tasks)
    additional = verified_rows(args.groot, ["direct_groot_n15_posttrained"], tasks)
    references = {(row["task"], row["seed"]): row for row in original}
    for row in repaired + additional:
        reference = references[row["task"], row["seed"]]
        if any(row[key] != reference[key] for key in ("initial_hash", "horizon", "instruction")):
            raise ValueError(f"Unpaired comparison: {row['task']}/{row['seed']}")
    summaries = []
    for version, rows in (("v4_original", original), (args.repair_version + "_coffee_repair", repaired),
                          ("groot_n15_posttrained_v1", additional)):
        for task in tasks:
            for method in sorted({row["method"] for row in rows}):
                group = [row for row in rows if row["task"] == task and row["method"] == method]
                if not group:
                    continue
                successes = sum(row["success"] for row in group)
                summaries.append(dict(version=version, method=method, task=task, episodes=len(group),
                                      successes=successes, success_rate=successes/len(group),
                                      episodes_with_vla=sum(row.get("vla_actions", 0) > 0 for row in group),
                                      vla_skill_calls=sum(row.get("vla_execution", {}).get("calls", 0) for row in group),
                                      vla_subgoal_successes=sum(row.get("vla_execution", {}).get("successful_calls", 0)
                                                               for row in group),
                                      vla_actions=sum(row.get("vla_actions", 0) for row in group),
                                      environment_steps=sum(row["environment_steps"] for row in group)))
    coffee_successes = sum(row["success"] for row in repaired if row["task"] == "PrepareCoffee")
    original_harness = {(row["task"], row["seed"]): row for row in original
                        if row["method"] == "harness_subagent"}
    paired_changes = {}
    for task in args.repair_tasks:
        outcomes = dict(new_success=[], lost_success=[], both_success=[], both_failure=[])
        for row in sorted((row for row in repaired if row["task"] == task), key=lambda row: row["seed"]):
            before = original_harness[task, row["seed"]]["success"]
            after = row["success"]
            label = ("both_success" if before else "new_success") if after else \
                    ("lost_success" if before else "both_failure")
            outcomes[label].append(row["seed"])
        paired_changes[task] = outcomes
    direct_components = ("environments/robocasa_env.py", "evaluation/direct_vla.py",
                         "skills/vla_skill.py", "skills/vla_tasks.py", "harness/context.py")
    original_settings = json.loads(next(args.reference.rglob("manifest.json")).read_text())["settings"]
    repaired_settings = json.loads(next(args.coffee_repair.rglob("manifest.json")).read_text())["settings"]
    if original_settings["checkpoint"] != repaired_settings["checkpoint"]:
        raise ValueError("SmolVLA checkpoint metadata changed")
    direct_config_keys = ("checkpoint", "backbone", "device", "split", "obj_registries", "episode_timeout")
    if any(original_settings["config"].get(key) != repaired_settings["config"].get(key)
           for key in direct_config_keys):
        raise ValueError("Direct baseline configuration changed")
    reused_direct = {}
    for name in direct_components:
        old = hashlib.sha256((args.reference / "source_snapshot" / name).read_bytes()).hexdigest()
        new = hashlib.sha256((args.coffee_repair / "source_snapshot" / name).read_bytes()).hexdigest()
        if old != new:
            raise ValueError(f"Direct baseline implementation changed: {name}")
        reused_direct[name] = old
    episode_paths = {}
    for path in args.coffee_repair.rglob("episode.json"):
        if path.parent.name == "harness_subagent":
            row = json.loads(path.read_text())
            episode_paths[row["task"], row["seed"]] = path.parent
    replay_checks = []
    for row in repaired:
        if not row["success"]:
            continue
        replay_name = str(row["seed"]) if row["task"] == "PrepareCoffee" else f"{row['task']}_{row['seed']}"
        replay = json.loads((args.coffee_repair / "success_replays" / replay_name / "replay.json").read_text())
        actions_digest = hashlib.sha256((episode_paths[row["task"], row["seed"]] / "actions.npz").read_bytes()).hexdigest()
        if not (replay["official_final_success"] and replay["predicates_match"] and
                replay["initial_hash"] == row["initial_hash"] and
                replay["steps"] == row["environment_steps"] and replay["actions_sha256"] == actions_digest):
            raise ValueError(f"Success replay differs: {row['task']}/{row['seed']}")
        if row["task"] == "PrepareCoffee" and (replay["max_final_state_difference"] > 1e-7 or
                                                replay["max_object_position_difference"] > 1e-7):
            raise ValueError(f"Coffee replay state differs: {row['seed']}")
        replay_checks.append(dict(task=row["task"], seed=row["seed"], **replay))
    report = dict(seeds=list(range(1000, 1010)), paired_initial_scenes=True,
                  success_criterion="Unmodified official RoboCasa task predicate",
                  coffee_repair=dict(version=args.repair_version, successes=coffee_successes, episodes=10,
                                     target_at_least_three_met=coffee_successes >= 3,
                                     evaluation_scope="Previously inspected repair seeds, not a held-out estimate"),
                  additional_vla=dict(model="GR00T N1.5", training="Official target posttraining",
                                      routing={"GetToastedBread": "composite_seen",
                                               "PrepareCoffee": "composite_seen",
                                               "RecycleBottlesByType": "composite_unseen"}),
                  repaired_harness_tasks=args.repair_tasks,
                  paired_harness_changes=paired_changes,
                  repair_changes=[
                      "Use measured cup-bottom height and a collision-checked physical descent before release",
                      "Validate support and withdraw the gripper after release",
                      "Compute button contact from finger collision geometry and physically withdraw after pressing",
                      "Start grasp search from a clear current arm pose when the home pose is obstructed",
                  ],
                  repaired_stop_reasons={task: dict(Counter(row["stop_reason"] for row in repaired
                                                            if row["task"] == task))
                                         for task in args.repair_tasks},
                  verification={"original": json.loads((args.reference / "verification.json").read_text()),
                                "repaired": json.loads((args.coffee_repair / "verification.json").read_text()),
                                "groot": json.loads((args.groot / "verification.json").read_text())},
                  vla_skill_metrics_scope="VLA skill calls and subgoal successes apply to Harness only; direct methods execute the model continuously",
                  reused_smolvla_direct=dict(source_run=str(args.reference.resolve()),
                                            checkpoint=original_settings["checkpoint"],
                                            unchanged_config={key: original_settings["config"].get(key)
                                                              for key in direct_config_keys},
                                            unchanged_components=reused_direct),
                  successful_coffee_replays=[check for check in replay_checks if check["task"] == "PrepareCoffee"],
                  successful_harness_replays=replay_checks,
                  results=summaries,
                  source_runs={"v4": str(args.reference.resolve()),
                               args.repair_version: str(args.coffee_repair.resolve()),
                               "groot": str(args.groot.resolve())})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "comparison_report.json").write_text(json.dumps(report, indent=2))
    with (args.output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

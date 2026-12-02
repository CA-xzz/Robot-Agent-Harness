"""Episode context and append-only execution records."""
from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any


def jsonable(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


@dataclass
class TaskContext:
    task: str
    instruction: str
    seed: int
    output: Path
    observation: dict = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    policies: list[str] = field(default_factory=list)
    planner_seconds: float = 0.0
    planner_input_tokens: int = 0
    planner_output_tokens: int = 0
    replans: int = 0

    def __post_init__(self):
        self.output = Path(self.output)
        self.output.mkdir(parents=True, exist_ok=True)

    def record(self, event: dict):
        entry = jsonable({"time": time.time(), **event})
        self.history.append(entry)
        with (self.output / "events.jsonl").open("a") as f:
            f.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")

    def planner_context(self):
        recent = []
        relevant = [event for event in self.history if event["kind"] in
                    ("execution_error", "planner_error", "no_progress") or
                    event["kind"] == "skill" and event["skill"] != "observe"]
        for event in relevant[-12:]:
            kind = event["kind"]
            if kind == "skill":
                r = event["result"]
                recent.append(dict(kind=kind, skill=event["skill"], args=event["args"],
                                   kwargs=event["kwargs"], ok=r["ok"], message=r["message"],
                                   steps=r["steps"], data=r["data"]))
            elif kind in ("execution_error", "planner_error", "no_progress"):
                recent.append({k: v for k, v in event.items() if k != "time"})
        vla_results = [event['result'] for event in self.history
                       if event['kind'] == 'skill' and
                       event['result'].get('data', {}).get('backend') == 'smolvla']
        vla_execution = dict(calls=sum(r.get('data', {}).get('vla_actions', r['steps']) > 0
                                       for r in vla_results),
                             actions=sum(r.get('data', {}).get('vla_actions', r['steps'])
                                         for r in vla_results),
                             successful_calls=sum(r['ok'] and r.get('data', {}).get('vla_actions', r['steps']) > 0
                                                  for r in vla_results))
        return dict(task=self.task, instruction=self.instruction, seed=self.seed,
                    observation=self.observation, recent_history=recent,
                    replans=self.replans, vla_execution=vla_execution)


def result(ok: bool, message: str = "", data: Any = None):
    return dict(ok=bool(ok), status="success" if ok else "failed",
                message=message, data={} if data is None else jsonable(data))

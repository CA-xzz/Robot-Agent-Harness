import hashlib
import json
from pathlib import Path
import threading
import time

import pytest

from embodied_agent_harness.harness.context import TaskContext
from embodied_agent_harness.planner.subagent_planner import SubagentPlanner


def respond(folder, mutate=None):
    def worker():
        request_path = folder / "planner_requests/00/request.json"
        deadline = time.monotonic() + 5
        while not request_path.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        payload = request_path.read_bytes()
        request = json.loads(payload)
        response = dict(request_id=request["request_id"],
                        request_sha256=hashlib.sha256(payload).hexdigest(),
                        model=request["model"], agent_task="test_subagent",
                        policy="observe()")
        if mutate:
            mutate(response)
        temporary = request_path.with_name("response.json.tmp")
        temporary.write_text(json.dumps(response))
        temporary.replace(request_path.with_name("response.json"))
    thread = threading.Thread(target=worker)
    thread.start()
    return thread


def test_live_response_records_provenance_without_inventing_api_usage(tmp_path):
    context = TaskContext("PrepareCoffee", "test", 1, tmp_path)
    thread = respond(tmp_path)
    source = SubagentPlanner(timeout=5).plan(context, {"images": {}}, {})
    thread.join()
    assert source == "observe()\n"
    assert context.history[-1]["transport"] == "subagent"
    assert context.history[-1]["token_usage_available"] is False
    assert context.history[-1]["usage"] == {}
    assert context.planner_seconds > 0


def test_stale_response_is_rejected(tmp_path):
    context = TaskContext("PrepareCoffee", "test", 1, tmp_path)
    thread = respond(tmp_path, lambda r: r.update(request_id="stale"))
    with pytest.raises(ValueError, match="request_id"):
        SubagentPlanner(timeout=5).plan(context, {"images": {}}, {})
    thread.join()
    assert all(event["kind"] != "planner" for event in context.history)


def test_missing_subagent_does_not_become_a_completed_plan(tmp_path):
    context = TaskContext("PrepareCoffee", "test", 1, tmp_path)
    with pytest.raises(TimeoutError):
        SubagentPlanner(timeout=.01).plan(context, {"images": {}}, {})
    assert all(event["kind"] != "planner" for event in context.history)

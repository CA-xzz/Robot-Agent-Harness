"""Auditable file transport for a live Codex subagent planning request."""
import hashlib
import json
from pathlib import Path
import time
import uuid

from .prompt_templates import SYSTEM_PROMPT
from .vlm_planner import extract_policy


class SubagentPlanner:
    mode = "subagent"
    model = "gpt-6.2-astra"
    reasoning_effort = "low"

    def __init__(self, timeout=900):
        self.timeout = timeout

    def plan(self, context, observation, schema):
        from PIL import Image
        folder = context.output / "planner_requests" / f"{context.replans:02d}"
        folder.mkdir(parents=True, exist_ok=False)
        images = []
        for name, array in observation["images"].items():
            path = folder / f"{name}.jpg"
            Image.fromarray(array).save(path, format="JPEG", quality=80)
            images.append(dict(name=name, path=path.name, detail="low"))
        request = dict(protocol="rua_subagent_v1", request_id=uuid.uuid4().hex,
                       model=self.model, reasoning_effort=self.reasoning_effort,
                       instructions=SYSTEM_PROMPT,
                       input=dict(context=context.planner_context(), skill_api=schema,
                                  previous_policy=context.policies[-1] if context.policies else None),
                       images=images)
        payload = json.dumps(request, ensure_ascii=False, indent=2)
        digest = hashlib.sha256(payload.encode()).hexdigest()
        (folder / "request.json.tmp").write_text(payload)
        (folder / "request.json.tmp").replace(folder / "request.json")
        context.record(dict(kind="planner_request", transport=self.mode,
                            request_id=request["request_id"], request_sha256=digest,
                            path=str(folder), model=self.model))
        print(json.dumps(dict(event="subagent_request", path=str(folder),
                              task=context.task, seed=context.seed, attempt=context.replans)), flush=True)
        started = time.perf_counter()
        try:
            response_path = folder / "response.json"
            while not response_path.exists():
                if time.perf_counter() - started >= self.timeout:
                    raise TimeoutError(f"Subagent response not received: {folder}")
                time.sleep(.25)
            response = json.loads(response_path.read_text())
            for key, expected in (("request_id", request["request_id"]),
                                  ("request_sha256", digest), ("model", self.model)):
                if response.get(key) != expected:
                    raise ValueError(f"Subagent response {key} does not match request")
            if not response.get("agent_task"):
                raise ValueError("Subagent response must identify its Codex agent task")
            source = extract_policy(response["policy"])
            context.record(dict(kind="planner", transport=self.mode, model=self.model,
                                returned_model=response["model"], response_id=request["request_id"],
                                request_sha256=digest, agent_task=response["agent_task"],
                                usage={}, token_usage_available=False,
                                reasoning_effort=self.reasoning_effort))
            return source
        finally:
            context.planner_seconds += time.perf_counter() - started

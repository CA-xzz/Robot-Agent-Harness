"""Configurable vision planner; no credentials or model service are embedded."""
import base64
import io
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request
from .prompt_templates import SYSTEM_PROMPT


def extract_policy(text):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    source = blocks[0] if blocks else text
    if not source.strip():
        raise ValueError("Planner returned no Python policy")
    return source.strip() + "\n"


class VLMPlanner:
    mode = "api"

    @staticmethod
    def check_pause():
        marker = Path(__file__).resolve().parents[1] / "configs" / "planner_api_pause.json"
        if marker.exists():
            reason = json.loads(marker.read_text()).get("reason","Local pause marker is present")
            raise RuntimeError(f"Planner API is paused: {reason}")

    def __init__(self, timeout=120, max_output_tokens=2200):
        self.check_pause()
        self.base_url = os.environ.get("VLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = os.environ.get("VLM_MODEL", "gpt-6.2-astra")
        self.api_style = os.environ.get("VLM_API_STYLE", "responses")
        self.reasoning_effort = os.environ.get("VLM_REASONING_EFFORT", "low")
        self.api_key = os.environ.get("VLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("Set VLM_API_KEY or OPENAI_API_KEY")
        self.timeout, self.max_output_tokens = timeout, max_output_tokens

    def plan(self, context, observation, schema):
        self.check_pause()
        from PIL import Image
        text = json.dumps({"context": context.planner_context(), "skill_api": schema,
                           "previous_policy": context.policies[-1] if context.policies else None}, ensure_ascii=False)
        urls = []
        for name, arr in observation["images"].items():
            buffer = io.BytesIO()
            Image.fromarray(arr).save(buffer, format="JPEG", quality=80)
            urls.append((name, "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()))
        if self.api_style == "responses":
            content = [{"type": "input_text", "text": text}]
            for name, url in urls:
                content.extend([{"type": "input_text", "text": name},
                                {"type": "input_image", "image_url": url, "detail": "low"}])
            body = dict(model=self.model, instructions=SYSTEM_PROMPT,
                        input=[{"role": "user", "content": content}],
                        max_output_tokens=self.max_output_tokens, store=False)
            effort = self.reasoning_effort
            if effort:
                body["reasoning"] = {"effort": effort}
            endpoint = "/responses"
        elif self.api_style == "chat_completions":
            content = [{"type": "text", "text": text}]
            for name, url in urls:
                content.extend([{"type": "text", "text": name},
                                {"type": "image_url", "image_url": {"url": url, "detail": "low"}}])
            body = dict(model=self.model, messages=[{"role": "system", "content": SYSTEM_PROMPT},
                                                     {"role": "user", "content": content}],
                        max_tokens=self.max_output_tokens)
            endpoint = "/chat/completions"
        else:
            raise ValueError(f"Unsupported VLM_API_STYLE: {self.api_style}")
        request = urllib.request.Request(self.base_url + endpoint, data=json.dumps(body).encode(),
                                         headers={"Authorization": f"Bearer {self.api_key}",
                                                  "Content-Type": "application/json"})
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace").replace(self.api_key, "[redacted]")[:1200]
            raise RuntimeError(f"Planner HTTP {exc.code}: {detail}") from None
        finally:
            context.planner_seconds += time.perf_counter() - started
        usage = data.get("usage", {})
        context.planner_input_tokens += usage.get("input_tokens", usage.get("prompt_tokens", 0))
        context.planner_output_tokens += usage.get("output_tokens", usage.get("completion_tokens", 0))
        context.record(dict(kind="planner", model=self.model, returned_model=data.get("model"),
                            response_id=data.get("id"), usage=usage))
        if self.api_style == "responses":
            if data.get("status") == "incomplete":
                raise RuntimeError(f"Planner output incomplete: {data.get('incomplete_details')}")
            answer = "\n".join(part["text"] for item in data.get("output", [])
                               for part in item.get("content", []) if part.get("type") == "output_text")
        else:
            choice = data["choices"][0]
            if choice.get("finish_reason") == "length":
                raise RuntimeError("Planner output exceeded token budget")
            answer = choice["message"]["content"]
        return extract_policy(answer)


class FilePlanner:
    """Explicitly labelled local/Codex policy input for unpaid integration rehearsals."""
    mode = "manual"

    def __init__(self, directory):
        self.directory = Path(directory)
        self.model = "codex_manual_policy"

    def plan(self, context, observation, schema):
        specific = self.directory / f"{context.task}_{context.replans}.py"
        path = specific if specific.exists() else self.directory / f"{context.task}.py"
        return path.read_text()

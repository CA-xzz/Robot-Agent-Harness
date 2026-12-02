"""Typed skill registration, argument binding, timing and failure recording."""
import inspect
import time
from .context import result


class SkillRegistry:
    def __init__(self, context, environment):
        self.context = context
        self.environment = environment
        self.skills = {}

    def register(self, name, function):
        if name in self.skills or name.startswith("_"):
            raise ValueError(f"Invalid or duplicate skill: {name}")
        self.skills[name] = function

    def schema(self):
        from ..skills.contracts import CONTRACTS
        return {name: {"signature": str(inspect.signature(fn)),
                       "description": inspect.getdoc(fn) or "",
                       "contract": CONTRACTS.get(name,{})}
                for name, fn in self.skills.items()}

    def call(self, name, *args, **kwargs):
        started = time.perf_counter()
        before = self.environment.steps
        try:
            fn = self.skills[name]
            inspect.signature(fn).bind(*args, **kwargs)
            response = fn(*args, **kwargs)
            if not isinstance(response, dict) or not isinstance(response.get("ok"), bool):
                raise TypeError(f"{name} did not return a SkillResult")
        except Exception as exc:
            response = result(False, f"{type(exc).__name__}: {exc}")
        response = {**response, "steps": self.environment.steps - before,
                    "elapsed_seconds": time.perf_counter() - started}
        self.context.observation = self.environment.summary()
        self.context.record(dict(kind="skill", skill=name, args=args,
                                 kwargs=kwargs, result=response))
        return response

    def namespace(self):
        return {name: (lambda *a, _name=name, **k: self.call(_name, *a, **k))
                for name in self.skills}

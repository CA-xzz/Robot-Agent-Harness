"""Observe -> vision planning -> Python policy -> skill feedback -> bounded replan."""
from ..harness.registry import SkillRegistry
from ..harness.runtime import ExecutionRuntime
from ..skills.robot_skills import RobotSkills
from ..skills.vla_skill import VLASkill


def build_runtime(environment, policy, context, timeout=900):
    registry = SkillRegistry(context, environment)
    skills = RobotSkills(environment, VLASkill(environment, policy, context))
    skills.register(registry)
    return registry, ExecutionRuntime(registry, timeout_seconds=timeout)


def run_harness(environment, policy, context, planner, max_replans=2, policy_timeout=900):
    policy.reset(context.seed, reset_metrics=True)
    registry, runtime = build_runtime(environment, policy, context, policy_timeout)
    for attempt in range(max_replans + 1):
        if environment.success or not environment.remaining():
            break
        context.replans = attempt
        registry.call("observe")
        before = environment.steps
        try:
            source = planner.plan(context, environment.observe(), registry.schema())
        except Exception as exc:
            context.record(dict(kind="planner_error", message=f"{type(exc).__name__}: {exc}"))
            raise
        try:
            context.policies.append(source)
            (context.output / f"policy_{attempt}.py").write_text(source)
            runtime.execute(source)
        except Exception as exc:
            context.record(dict(kind="execution_error", attempt=attempt,
                                message=f"{type(exc).__name__}: {exc}"))
        context.observation = environment.summary()
        context.record(dict(kind="feedback", attempt=attempt, observation=context.observation,
                            images=environment.save_images(f"feedback_{attempt}")))
        if environment.steps == before and attempt >= max_replans:
            context.record(dict(kind="no_progress", message="Replan limit reached without further environment steps"))
    return registry

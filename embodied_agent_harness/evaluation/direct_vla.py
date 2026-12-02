"""Direct task execution using the checkpoint's documented language labels."""
from ..environments.robocasa_env import EpisodeLimit
from ..skills.vla_tasks import resolve_task_label


def run_direct(environment, policy, context):
    policy.reset(context.seed, reset_metrics=True)
    conditioning=resolve_task_label(environment.task)
    context.record(dict(kind="vla_conditioning",instruction=context.instruction,
                        model_task_label=conditioning))
    while environment.remaining() and not environment.success:
        try:
            action = policy.next_action(environment.observe(), conditioning)
            environment.step(action)
        except EpisodeLimit as exc:
            context.record(dict(kind="episode_limit", message=str(exc)))
            break
        if environment.steps % policy.n_action_steps == 0:
            context.record(dict(kind="action_chunk", steps=environment.steps,
                                vla_seconds=policy.seconds, success=environment.success))
    context.observation = environment.summary()
    context.record(dict(kind="final_observation", observation=context.observation,
                        images=environment.save_images("final")))

from unittest.mock import patch
from embodied_agent_harness.environments.robocasa_env import RoboCasaEnvironment


def test_expired_episode_has_no_budget_for_another_planner_request():
    env=RoboCasaEnvironment.__new__(RoboCasaEnvironment)
    env.started=100.;env.episode_timeout=30.;env.max_steps=1800;env.steps=200
    with patch('embodied_agent_harness.environments.robocasa_env.time.monotonic',return_value=129.):
        assert not env.timed_out
        assert env.remaining()==1600
    with patch('embodied_agent_harness.environments.robocasa_env.time.monotonic',return_value=130.):
        assert env.timed_out
        assert env.remaining()==0

import pytest

from collections.abc import Mapping
import gymnasium as gym

import torch

from skrl.envs.loaders.torch import load_playground_env
from skrl.envs.wrappers.torch import wrap_env
from skrl.envs.wrappers.torch.playground_envs import PlaygroundWrapper

from ....utilities import is_running_on_github_actions


@pytest.mark.parametrize("task_name", ["CartpoleBalance", "SO101PickCube"])
def test_env(capsys: pytest.CaptureFixture, task_name: str):
    num_envs = 10
    num_observations = 5 if task_name == "CartpoleBalance" else 24
    num_states = 5 if task_name == "CartpoleBalance" else 24
    num_actions = 1 if task_name == "CartpoleBalance" else 6
    episode_length = 3  # control steps

    # check wrapper definition
    with pytest.raises(AttributeError):
        assert isinstance(wrap_env(None, "playground"), PlaygroundWrapper)

    # load wrap the environment
    try:
        from mujoco_playground.rl import env_registry
    except ImportError as e:
        if is_running_on_github_actions():
            raise e
        else:
            pytest.skip(f"Unable to import MuJoCo Playground environment: {e}")

    # load and wrap the environment
    control_timestep = env_registry.get(task_name).env_cfg_fn().sim.control_timestep
    original_env = load_playground_env(
        task_name=task_name,
        num_envs=num_envs,
        cfg_overrides={"episode_length_secs": (episode_length - 0.5) * control_timestep},
    )
    env = wrap_env(original_env, "auto")
    assert isinstance(env, PlaygroundWrapper)
    env = wrap_env(original_env, "playground")
    assert isinstance(env, PlaygroundWrapper)
    action = torch.zeros((num_envs, num_actions), device=env.device)

    # check properties
    assert isinstance(env.state_space, gym.Space) and env.state_space.shape == (num_states,)
    assert isinstance(env.observation_space, gym.Space) and env.observation_space.shape == (num_observations,)
    assert isinstance(env.action_space, gym.Space) and env.action_space.shape == (num_actions,)
    assert isinstance(env.num_envs, int) and env.num_envs == num_envs
    assert isinstance(env.num_agents, int) and env.num_agents == 1
    assert isinstance(env.device, torch.device)
    # check internal properties
    assert env._env is original_env
    assert env._unwrapped is original_env
    # check methods
    for _ in range(2):
        observation, info = env.reset()
        state = env.state()
        observation, info = env.reset()  # edge case: parallel environments are autoreset
        state = env.state()
        final_observation, final_state = env.final()
        assert isinstance(observation, torch.Tensor) and observation.shape == torch.Size([num_envs, num_observations])
        assert isinstance(info, Mapping)
        assert isinstance(state, torch.Tensor) and state.shape == torch.Size([num_envs, num_states])
        assert final_observation is observation and final_state is state
        for _ in range(episode_length):
            observation, reward, terminated, truncated, info = env.step(action)
            state = env.state()
            final_observation, final_state = env.final()
            env.render()
            assert isinstance(observation, torch.Tensor) and observation.shape == torch.Size(
                [num_envs, num_observations]
            )
            assert isinstance(reward, torch.Tensor) and reward.shape == torch.Size([num_envs, 1])
            assert isinstance(terminated, torch.Tensor) and terminated.shape == torch.Size([num_envs, 1])
            assert isinstance(truncated, torch.Tensor) and truncated.shape == torch.Size([num_envs, 1])
            assert isinstance(info, Mapping)
            assert isinstance(state, torch.Tensor) and state.shape == torch.Size([num_envs, num_states])
            assert observation.dtype == torch.float32 and reward.dtype == torch.float32
            assert terminated.dtype == torch.bool and truncated.dtype == torch.bool
            assert observation.device == env.device
            assert isinstance(final_observation, torch.Tensor) and final_observation.shape == torch.Size(
                [num_envs, num_observations]
            )
            assert isinstance(final_state, torch.Tensor) and final_state.shape == torch.Size([num_envs, num_states])
            if bool((terminated | truncated).any()):
                # the final observations/states are the ones before the wrapper resets the environments
                assert final_observation is not observation and final_state is not state
            else:
                assert final_observation is observation and final_state is state
        # episodes are truncated (time limit) at the last step
        assert bool(truncated.all())

    env.close()

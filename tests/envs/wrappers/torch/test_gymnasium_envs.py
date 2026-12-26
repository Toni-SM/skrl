import pytest

from collections.abc import Mapping
import gymnasium as gym
from packaging import version

import torch

from skrl.envs.wrappers.torch import wrap_env
from skrl.envs.wrappers.torch.gymnasium_envs import GymnasiumWrapper


def test_env(capsys: pytest.CaptureFixture):
    num_envs = 1
    action = torch.ones((num_envs, 1))

    # check wrapper definition
    assert isinstance(wrap_env(None, "gymnasium"), GymnasiumWrapper)

    # load wrap the environment
    original_env = gym.make("Pendulum-v1")
    env = wrap_env(original_env, "auto")
    assert isinstance(env, GymnasiumWrapper)
    env = wrap_env(original_env, "gymnasium")
    assert isinstance(env, GymnasiumWrapper)

    # check properties
    assert env.state_space is None
    assert isinstance(env.observation_space, gym.Space) and env.observation_space.shape == (3,)
    assert isinstance(env.action_space, gym.Space) and env.action_space.shape == (1,)
    assert isinstance(env.num_envs, int) and env.num_envs == num_envs
    assert isinstance(env.num_agents, int) and env.num_agents == 1
    assert isinstance(env.device, torch.device)
    # check internal properties
    assert env._env is original_env
    assert env._unwrapped is original_env.unwrapped
    # check methods
    for _ in range(2):
        observation, info = env.reset()
        state = env.state()
        final_observation, final_state = env.final()
        assert isinstance(observation, torch.Tensor) and observation.shape == torch.Size([num_envs, 3])
        assert isinstance(info, Mapping)
        assert state is None
        assert final_observation is observation and final_state is None
        for _ in range(3):
            observation, reward, terminated, truncated, info = env.step(action)
            state = env.state()
            final_observation, final_state = env.final()
            env.render()
            assert isinstance(observation, torch.Tensor) and observation.shape == torch.Size([num_envs, 3])
            assert isinstance(reward, torch.Tensor) and reward.shape == torch.Size([num_envs, 1])
            assert isinstance(terminated, torch.Tensor) and terminated.shape == torch.Size([num_envs, 1])
            assert isinstance(truncated, torch.Tensor) and truncated.shape == torch.Size([num_envs, 1])
            assert isinstance(info, Mapping)
            assert state is None
            # no episode ended: the final observations/states are the current ones
            assert final_observation is observation and final_state is None

    env.close()


@pytest.mark.parametrize("vectorization_mode", ["async", "sync"])
def test_vectorized_env(capsys: pytest.CaptureFixture, vectorization_mode: str):
    num_envs = 10
    action = torch.ones((num_envs, 1))

    # check wrapper definition
    assert isinstance(wrap_env(None, "gymnasium"), GymnasiumWrapper)

    # load wrap the environment
    # the episodes end (time limit) after 2 or 3 steps, depending on the sub-environment
    env_fns = [lambda i=i: gym.make("Pendulum-v1", max_episode_steps=2 + i % 2) for i in range(num_envs)]
    vector_env_class = gym.vector.AsyncVectorEnv if vectorization_mode == "async" else gym.vector.SyncVectorEnv
    # vectorized environments are auto-reset in the same step in which their episodes end for gymnasium < 1.0 and
    # gymnasium >= 1.1 (configurable), and in the next step for gymnasium 1.0
    if hasattr(gym.vector, "AutoresetMode"):
        original_env = vector_env_class(env_fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    else:
        original_env = vector_env_class(env_fns)
    same_step = hasattr(gym.vector, "AutoresetMode") or version.parse(gym.__version__) < version.parse("1.0.0")
    env = wrap_env(original_env, "auto")
    assert isinstance(env, GymnasiumWrapper)
    env = wrap_env(original_env, "gymnasium")
    assert isinstance(env, GymnasiumWrapper)

    # check properties
    assert env.state_space is None
    assert isinstance(env.observation_space, gym.Space) and env.observation_space.shape == (3,)
    assert isinstance(env.action_space, gym.Space) and env.action_space.shape == (1,)
    assert isinstance(env.num_envs, int) and env.num_envs == num_envs
    assert isinstance(env.num_agents, int) and env.num_agents == 1
    assert isinstance(env.device, torch.device)
    # check internal properties
    assert env._env is original_env
    assert env._unwrapped is original_env.unwrapped
    assert env._vectorized is True
    # check methods
    for _ in range(2):
        observation, info = env.reset()
        state = env.state()
        observation, info = env.reset()  # edge case: vectorized environments are autoreset
        state = env.state()
        final_observation, final_state = env.final()
        assert isinstance(observation, torch.Tensor) and observation.shape == torch.Size([num_envs, 3])
        assert isinstance(info, Mapping)
        assert state is None
        assert final_observation is observation and final_state is None
        for _ in range(3):
            observation, reward, terminated, truncated, info = env.step(action)
            state = env.state()
            final_observation, final_state = env.final()
            env.render()
            assert isinstance(observation, torch.Tensor) and observation.shape == torch.Size([num_envs, 3])
            assert isinstance(reward, torch.Tensor) and reward.shape == torch.Size([num_envs, 1])
            assert isinstance(terminated, torch.Tensor) and terminated.shape == torch.Size([num_envs, 1])
            assert isinstance(truncated, torch.Tensor) and truncated.shape == torch.Size([num_envs, 1])
            assert isinstance(info, Mapping)
            assert state is None
            # the final observations of the environments whose episodes ended (time limit) are not the reset ones
            # for same-step auto-reset, and the current ones for next-step auto-reset
            dones = (terminated | truncated).view(-1)
            if same_step and dones.any():
                assert isinstance(final_observation, torch.Tensor) and final_observation.shape == torch.Size(
                    [num_envs, 3]
                )
                assert (final_observation[dones] != observation[dones]).any(dim=-1).all()
                assert torch.equal(final_observation[~dones], observation[~dones])
            else:
                assert final_observation is observation
            assert final_state is None

    env.close()


@pytest.mark.parametrize("num_envs", [1, 2])
def test_vectorized_composite_actions(num_envs: int) -> None:
    class MoveEnv(gym.Env):
        observation_space = gym.spaces.Discrete(1)
        action_space = gym.spaces.Dict(
            move=gym.spaces.Discrete(3),
            speed=gym.spaces.Tuple((gym.spaces.Box(0, 1, (1,)), gym.spaces.Discrete(2))),
        )

        def reset(self, *, seed=None, options=None):
            return 0, {}

        def step(self, action):
            assert self.action_space.contains(action)
            speed, reverse = action["speed"]
            return 0, float(action["move"] + speed[0] * (-1 if reverse else 1)), False, False, {}

    env = wrap_env(gym.vector.SyncVectorEnv([MoveEnv] * num_envs), wrapper="gymnasium")
    try:
        env.reset()
        actions = torch.tensor([[1, 0.25, 0], [2, 0.5, 1]])[:num_envs]
        _, rewards, _, _, _ = env.step(actions)
        assert rewards.flatten().tolist() == [1.25, 1.5][:num_envs]
    finally:
        env.close()

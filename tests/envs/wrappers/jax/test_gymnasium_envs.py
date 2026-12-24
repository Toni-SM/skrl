import pytest

from collections.abc import Mapping
import gymnasium as gym
from packaging import version

import jax
import jax.numpy as jnp
import numpy as np

from skrl.envs.wrappers.jax import wrap_env
from skrl.envs.wrappers.jax.gymnasium_envs import GymnasiumWrapper


def test_env(capsys: pytest.CaptureFixture):
    num_envs = 1
    action = jnp.ones((num_envs, 1))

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
    assert isinstance(env.device, jax.Device)
    # check internal properties
    assert env._env is original_env
    assert env._unwrapped is original_env.unwrapped
    # check methods
    for _ in range(2):
        observation, info = env.reset()
        state = env.state()
        final_observation, final_state = env.final()
        assert isinstance(observation, jax.Array) and observation.shape == (num_envs, 3)
        assert isinstance(info, Mapping)
        assert state is None
        assert final_observation is observation and final_state is None
        for _ in range(3):
            observation, reward, terminated, truncated, info = env.step(action)
            state = env.state()
            final_observation, final_state = env.final()
            env.render()
            assert isinstance(observation, jax.Array) and observation.shape == (num_envs, 3)
            assert isinstance(reward, jax.Array) and reward.shape == (num_envs, 1)
            assert isinstance(terminated, jax.Array) and terminated.shape == (num_envs, 1)
            assert isinstance(truncated, jax.Array) and truncated.shape == (num_envs, 1)
            assert isinstance(info, Mapping)
            assert state is None
            # no episode ended: the final observations/states are the current ones
            assert final_observation is observation and final_state is None

    env.close()


@pytest.mark.parametrize("vectorization_mode", ["async", "sync"])
def test_vectorized_env(capsys: pytest.CaptureFixture, vectorization_mode: str):
    num_envs = 10
    action = jnp.ones((num_envs, 1))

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
    assert isinstance(env.device, jax.Device)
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
        assert isinstance(observation, jax.Array) and observation.shape == (num_envs, 3)
        assert isinstance(info, Mapping)
        assert state is None
        assert final_observation is observation and final_state is None
        for _ in range(3):
            observation, reward, terminated, truncated, info = env.step(action)
            state = env.state()
            final_observation, final_state = env.final()
            env.render()
            assert isinstance(observation, jax.Array) and observation.shape == (num_envs, 3)
            assert isinstance(reward, jax.Array) and reward.shape == (num_envs, 1)
            assert isinstance(terminated, jax.Array) and terminated.shape == (num_envs, 1)
            assert isinstance(truncated, jax.Array) and truncated.shape == (num_envs, 1)
            assert isinstance(info, Mapping)
            assert state is None
            # the final observations of the environments whose episodes ended (time limit) are not the reset ones
            # for same-step auto-reset, and the current ones for next-step auto-reset
            dones = np.asarray(terminated | truncated).reshape(-1).astype(bool)
            if same_step and dones.any():
                assert isinstance(final_observation, jax.Array) and final_observation.shape == (num_envs, 3)
                final, current = np.asarray(final_observation), np.asarray(observation)
                assert (final[dones] != current[dones]).any(axis=-1).all()
                assert np.array_equal(final[~dones], current[~dones])
            else:
                assert final_observation is observation
            assert final_state is None

    env.close()

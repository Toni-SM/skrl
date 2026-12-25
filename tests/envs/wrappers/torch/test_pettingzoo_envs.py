import pytest

import math
from collections.abc import Mapping
import gymnasium as gym
from pettingzoo.butterfly import pistonball_v6

import numpy as np
import torch

from skrl.envs.wrappers.torch import wrap_env
from skrl.envs.wrappers.torch.pettingzoo_envs import PettingZooWrapper


def test_env(capsys: pytest.CaptureFixture):
    num_envs = 1
    num_agents = 20
    possible_agents = [f"piston_{i}" for i in range(num_agents)]
    action = {f"piston_{i}": torch.ones((num_envs, 1)) for i in range(num_agents)}

    # check wrapper definition
    assert isinstance(wrap_env(None, "pettingzoo"), PettingZooWrapper)

    # load wrap the environment
    original_env = pistonball_v6.parallel_env(n_pistons=num_agents, continuous=True, max_cycles=125)
    env = wrap_env(original_env, "auto")
    assert isinstance(env, PettingZooWrapper)
    env = wrap_env(original_env, "pettingzoo")
    assert isinstance(env, PettingZooWrapper)

    # check properties
    with capsys.disabled():
        pass
    assert isinstance(env.state_spaces, Mapping) and len(env.state_spaces) == num_agents
    assert isinstance(env.observation_spaces, Mapping) and len(env.observation_spaces) == num_agents
    assert isinstance(env.action_spaces, Mapping) and len(env.action_spaces) == num_agents
    for agent in possible_agents:
        assert isinstance(env.state_space(agent), gym.Space) and env.state_space(agent).shape == (560, 880, 3)
        assert isinstance(env.observation_space(agent), gym.Space) and env.observation_space(agent).shape == (
            457,
            120,
            3,
        )
        assert isinstance(env.action_space(agent), gym.Space) and env.action_space(agent).shape == (1,)
    assert isinstance(env.possible_agents, list) and sorted(env.possible_agents) == sorted(possible_agents)
    assert isinstance(env.num_envs, int) and env.num_envs == num_envs
    assert isinstance(env.num_agents, int) and env.num_agents == num_agents
    assert isinstance(env.max_num_agents, int) and env.max_num_agents == num_agents
    assert isinstance(env.device, torch.device)
    # check internal properties
    assert env._env is original_env
    assert env._unwrapped is original_env.unwrapped
    # check methods
    for _ in range(2):
        observation, info = env.reset()
        state = env.state()
        final_observation, final_state = env.final()
        assert isinstance(observation, Mapping)
        assert isinstance(state, Mapping)
        assert isinstance(info, Mapping)
        for agent in possible_agents:
            assert isinstance(observation[agent], torch.Tensor) and observation[agent].shape == torch.Size(
                [num_envs, math.prod((457, 120, 3))]
            )
            assert isinstance(state[agent], torch.Tensor) and state[agent].shape == torch.Size(
                [num_envs, math.prod((560, 880, 3))]
            )
            assert final_observation[agent] is observation[agent] and final_state[agent] is state[agent]
        for _ in range(3):
            observation, reward, terminated, truncated, info = env.step(action)
            state = env.state()
            final_observation, final_state = env.final()
            env.render()
            assert isinstance(observation, Mapping)
            assert isinstance(state, Mapping)
            assert isinstance(reward, Mapping)
            assert isinstance(terminated, Mapping)
            assert isinstance(truncated, Mapping)
            assert isinstance(info, Mapping)
            for agent in possible_agents:
                assert isinstance(observation[agent], torch.Tensor) and observation[agent].shape == torch.Size(
                    [num_envs, math.prod((457, 120, 3))]
                )
                assert isinstance(state[agent], torch.Tensor) and state[agent].shape == torch.Size(
                    [num_envs, math.prod((560, 880, 3))]
                )
                assert isinstance(reward[agent], torch.Tensor) and reward[agent].shape == torch.Size([num_envs, 1])
                assert isinstance(terminated[agent], torch.Tensor) and terminated[agent].shape == torch.Size(
                    [num_envs, 1]
                )
                assert isinstance(truncated[agent], torch.Tensor) and truncated[agent].shape == torch.Size(
                    [num_envs, 1]
                )
                # no episode ended: the final observations/states are the current ones
                assert final_observation[agent] is observation[agent] and final_state[agent] is state[agent]

    env.close()


class _AutoResetEnv:
    """Vectorized environment whose second sub-environment is truncated and auto-reset at every step."""

    num_envs = 2
    possible_agents = agents = ["agent_0", "agent_1"]
    observation_spaces = {uid: gym.spaces.Box(low=-100, high=100, shape=(1,)) for uid in possible_agents}
    action_spaces = {uid: gym.spaces.Box(low=-1, high=1, shape=(1,)) for uid in possible_agents}
    state_space = gym.spaces.Box(low=-100, high=100, shape=(1,))

    def _values(self, value):
        return {uid: np.full((2, 1), value + i, dtype=np.float32) for i, uid in enumerate(self.possible_agents)}

    def reset(self, seed=None, options=None):
        return self._values(0), {}

    def step(self, actions):
        infos = {"final_observations": self._values(10), "final_states": np.full((2, 1), 20, dtype=np.float32)}
        flags = {uid: np.array([False, True]) for uid in self.possible_agents}
        zeros = {uid: np.zeros(2) for uid in self.possible_agents}
        return self._values(0), zeros, {uid: np.zeros(2, dtype=bool) for uid in self.possible_agents}, flags, infos

    def state(self):
        return np.zeros((2, 1), dtype=np.float32)


def test_final_values_from_infos():
    env = PettingZooWrapper(_AutoResetEnv())
    env.reset()
    env.step({uid: torch.zeros((2, 1), device=env.device) for uid in env.possible_agents})
    final_observations, final_states = env.final()
    # the final values are only used for the sub-environment whose episode ended
    for i, uid in enumerate(env.possible_agents):
        assert final_observations[uid].flatten().tolist() == [i, 10 + i]
        assert final_states[uid].flatten().tolist() == [0, 20]

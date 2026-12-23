import pytest

from collections.abc import Mapping
import gymnasium as gym

import numpy as np
import torch

from skrl.envs.wrappers.torch import wrap_env
from skrl.envs.wrappers.torch.isaaclab_envs import IsaacLabMultiAgentWrapper, IsaacLabWrapper


class IsaacLabEnv(gym.Env):
    def __init__(self, num_states):
        self.num_actions = 1
        self.num_observations = 4
        self.num_states = num_states
        self.num_envs = 10
        self.extras = {}
        self.device = "cpu"
        self.step_count = 0

        self._configure_gym_env_spaces()

    # https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/envs/direct_rl_env.py
    def _configure_gym_env_spaces(self):
        # set up spaces
        self.single_observation_space = gym.spaces.Dict()
        self.single_observation_space["policy"] = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.num_observations,)
        )
        self.single_action_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.num_actions,))

        # batch the spaces for vectorized environments
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space["policy"], self.num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, self.num_envs)

        # optional state space for asymmetric actor-critic architectures
        self.state_space = None
        if self.num_states > 0:
            self.single_observation_space["critic"] = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.num_states,))
            self.state_space = gym.vector.utils.batch_space(self.single_observation_space["critic"], self.num_envs)

    def reset(self, seed=None, options=None):
        self.extras.pop("final_obs", None)
        observations = {"policy": torch.ones((self.num_envs, self.num_observations), device=self.device)}
        if self.num_states > 0:
            observations["critic"] = torch.ones((self.num_envs, self.num_states), device=self.device)
        return observations, self.extras

    def step(self, action):
        assert action.clone().shape == torch.Size([self.num_envs, 1])
        observations = {
            "policy": torch.ones((self.num_envs, self.num_observations), device=self.device, dtype=torch.float32)
        }
        rewards = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        # every 3 steps: no episode ends in the first step, and the episodes of the first environments end
        # (terminated or truncated, and they are auto-reset) in the next two steps. The observations before the reset
        # (zeros) are provided in the extras only in the second step (compute_final_obs=True), but not in the third one
        self.step_count += 1
        self.extras.pop("final_obs", None)
        terminated = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        truncated = torch.zeros_like(terminated)
        if self.step_count % 3 != 1:
            terminated[:2] = True
            truncated[2:4] = True
        if self.step_count % 3 == 2:
            self.extras["final_obs"] = {"policy": torch.zeros_like(observations["policy"])}
        if self.num_states > 0:
            observations["critic"] = torch.ones(
                (self.num_envs, self.num_states), device=self.device, dtype=torch.float32
            )
            if "final_obs" in self.extras:
                self.extras["final_obs"]["critic"] = torch.zeros_like(observations["critic"])
        return observations, rewards, terminated, truncated, self.extras

    def render(self, recompute=False):
        return None

    def close(self):
        pass


class IsaacLabMultiAgentEnv:
    def __init__(self, num_states):
        self.possible_agents = [f"agent_{i}" for i in range(3)]
        self.agents = self.possible_agents
        self.num_actions = {f"agent_{i}": i + 10 for i in range(len(self.possible_agents))}
        self.num_observations = {f"agent_{i}": i + 20 for i in range(len(self.possible_agents))}
        self.num_states = num_states
        self.num_envs = 10
        self.extras = {agent: {} for agent in self.possible_agents}
        self.device = "cpu"
        self.step_count = 0

        self._configure_env_spaces()

    # https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/envs/direct_marl_env.py
    def _configure_env_spaces(self):
        # set up observation and action spaces
        self.observation_spaces = {
            agent: gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.num_observations[agent],))
            for agent in self.possible_agents
        }
        self.action_spaces = {
            agent: gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.num_actions[agent],))
            for agent in self.possible_agents
        }
        # set up state space
        if not self.num_states:
            self.state_space = None
        if self.num_states < 0:
            self.state_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(sum(self.num_observations.values()),))
        else:
            self.state_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.num_states,))

    @property
    def unwrapped(self):
        return self

    def reset(self, seed=None, options=None):
        for agent in self.possible_agents:
            self.extras[agent].pop("final_obs", None)
        observations = {
            agent: torch.ones((self.num_envs, self.num_observations[agent]), device=self.device)
            for agent in self.possible_agents
        }
        return observations, self.extras

    def step(self, action):
        for agent in self.possible_agents:
            assert action[agent].clone().shape == torch.Size([self.num_envs, self.num_actions[agent]])
        observations = {
            agent: torch.ones((self.num_envs, self.num_observations[agent]), device=self.device)
            for agent in self.possible_agents
        }
        rewards = {
            agent: torch.zeros(self.num_envs, device=self.device, dtype=torch.float32) for agent in self.possible_agents
        }
        # every 3 steps: no episode ends in the first step, and the episodes of the first environments end
        # (all agents terminated, or all agents truncated, and they are auto-reset) in the next two steps.
        # The episodes of the fifth and sixth environments never end (only the first agent is terminated, or the
        # first agent is terminated and the rest are truncated). The observations before the reset (zeros) are
        # provided in each agent's extras only in the second step (compute_final_obs=True), but not in the third one
        self.step_count += 1
        terminated = {
            agent: torch.zeros(self.num_envs, device=self.device, dtype=torch.bool) for agent in self.possible_agents
        }
        truncated = {agent: torch.zeros_like(terminated[agent]) for agent in self.possible_agents}
        for agent in self.possible_agents:
            self.extras[agent].pop("final_obs", None)
            if self.step_count % 3 != 1:
                terminated[agent][:2] = True
                truncated[agent][2:4] = True
                truncated[agent][5] = agent != self.possible_agents[0]
            if self.step_count % 3 == 2:
                self.extras[agent]["final_obs"] = torch.zeros_like(observations[agent])
        terminated[self.possible_agents[0]][4:6] = True
        return observations, rewards, terminated, truncated, self.extras

    def state(self):
        if not self.num_states:
            return None
        return torch.ones((self.num_envs, self.num_states), device=self.device)

    def render(self, recompute=False):
        return None

    def close(self):
        pass


@pytest.mark.parametrize("num_states", [0, 5])
def test_env(capsys: pytest.CaptureFixture, num_states: int):
    num_envs = 10
    action = torch.ones((num_envs, 1))

    # check wrapper definition
    assert isinstance(wrap_env(None, "isaaclab-single-agent"), IsaacLabWrapper)

    # load wrap the environment
    original_env = IsaacLabEnv(num_states)
    env = wrap_env(original_env, "auto")
    # TODO: assert isinstance(env, IsaacLabWrapper)
    env = wrap_env(original_env, "isaaclab")
    assert isinstance(env, IsaacLabWrapper)

    # check properties
    if num_states:
        assert isinstance(env.state_space, gym.Space) and env.state_space.shape == (num_states,)
    else:
        assert env.state_space is None
    assert isinstance(env.observation_space, gym.Space) and env.observation_space.shape == (4,)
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
        observation, info = env.reset()  # edge case: parallel environments are autoreset
        state = env.state()
        final_observation, final_state = env.final()
        assert isinstance(observation, torch.Tensor) and observation.shape == torch.Size([num_envs, 4])
        assert isinstance(info, Mapping)
        if num_states:
            assert isinstance(state, torch.Tensor) and state.shape == torch.Size([num_envs, num_states])
        else:
            assert state is None
        assert final_observation is observation and final_state is state
        for _ in range(3):
            observation, reward, terminated, truncated, info = env.step(action)
            state = env.state()
            final_observation, final_state = env.final()
            env.render()
            assert isinstance(observation, torch.Tensor) and observation.shape == torch.Size([num_envs, 4])
            assert isinstance(reward, torch.Tensor) and reward.shape == torch.Size([num_envs, 1])
            assert isinstance(terminated, torch.Tensor) and terminated.shape == torch.Size([num_envs, 1])
            assert isinstance(truncated, torch.Tensor) and truncated.shape == torch.Size([num_envs, 1])
            assert isinstance(info, Mapping)
            if num_states:
                assert isinstance(state, torch.Tensor) and state.shape == torch.Size([num_envs, num_states])
            else:
                assert state is None
            dones = (terminated | truncated).view(-1)
            if dones.any() and "final_obs" in info:
                # the final observations/states of the environments whose episodes ended are the ones before the reset
                # (zeros), and the current ones (ones) for the rest of the environments
                assert isinstance(final_observation, torch.Tensor) and final_observation.shape == torch.Size(
                    [num_envs, 4]
                )
                final, current = final_observation, observation
                assert not final[dones].any() and torch.equal(final[~dones], current[~dones])
                if num_states:
                    assert isinstance(final_state, torch.Tensor) and final_state.shape == torch.Size(
                        [num_envs, num_states]
                    )
                    final, current = final_state, state
                    assert not final[dones].any() and torch.equal(final[~dones], current[~dones])
                else:
                    assert final_state is None
            else:
                # no episode ended, or the environment does not provide the final observations/states
                assert final_observation is observation and final_state is state

    env.close()


@pytest.mark.parametrize("num_states", [0, 5])
def test_multi_agent_env(capsys: pytest.CaptureFixture, num_states: int):
    num_envs = 10
    num_agents = 3
    possible_agents = [f"agent_{i}" for i in range(num_agents)]
    action = {f"agent_{i}": torch.ones((num_envs, i + 10)) for i in range(num_agents)}

    # check wrapper definition
    assert isinstance(wrap_env(None, "isaaclab-multi-agent"), IsaacLabMultiAgentWrapper)

    # load wrap the environment
    original_env = IsaacLabMultiAgentEnv(num_states)
    # TODO: env = wrap_env(original_env, "auto")
    # TODO: assert isinstance(env, IsaacLabMultiAgentWrapper)
    env = wrap_env(original_env, "isaaclab-multi-agent")
    assert isinstance(env, IsaacLabMultiAgentWrapper)

    # check properties
    assert isinstance(env.state_spaces, Mapping) and len(env.state_spaces) == num_agents
    assert isinstance(env.observation_spaces, Mapping) and len(env.observation_spaces) == num_agents
    assert isinstance(env.action_spaces, Mapping) and len(env.action_spaces) == num_agents
    for i, agent in enumerate(possible_agents):
        assert isinstance(env.state_space(agent), gym.Space) and env.state_space(agent).shape == (num_states,)
        assert isinstance(env.observation_space(agent), gym.Space) and env.observation_space(agent).shape == (i + 20,)
        assert isinstance(env.action_space(agent), gym.Space) and env.action_space(agent).shape == (i + 10,)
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
        observation, info = env.reset()  # edge case: parallel environments are autoreset
        state = env.state()
        final_observation, final_state = env.final()
        assert isinstance(observation, Mapping)
        assert isinstance(state, Mapping)
        assert isinstance(info, Mapping)
        for i, agent in enumerate(possible_agents):
            assert isinstance(observation[agent], torch.Tensor) and observation[agent].shape == torch.Size(
                [num_envs, i + 20]
            )
            if num_states:
                assert isinstance(state[agent], torch.Tensor) and state[agent].shape == torch.Size(
                    [num_envs, num_states]
                )
            else:
                assert state[agent] is None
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
            # the episodes end when all agents are terminated or all agents are truncated
            dones = torch.stack([v.view(-1) for v in terminated.values()]).all(dim=0) | torch.stack(
                [v.view(-1) for v in truncated.values()]
            ).all(dim=0)
            for i, agent in enumerate(possible_agents):
                assert isinstance(observation[agent], torch.Tensor) and observation[agent].shape == torch.Size(
                    [num_envs, i + 20]
                )
                if num_states:
                    assert isinstance(state[agent], torch.Tensor) and state[agent].shape == torch.Size(
                        [num_envs, num_states]
                    )
                else:
                    assert state[agent] is None
                assert isinstance(reward[agent], torch.Tensor) and reward[agent].shape == torch.Size([num_envs, 1])
                assert isinstance(terminated[agent], torch.Tensor) and terminated[agent].shape == torch.Size(
                    [num_envs, 1]
                )
                assert isinstance(truncated[agent], torch.Tensor) and truncated[agent].shape == torch.Size(
                    [num_envs, 1]
                )
                if dones.any() and "final_obs" in info[agent]:
                    # the final observations of the environments whose episodes ended are the ones before the
                    # reset (zeros), and the current ones (ones) for the rest of the environments
                    assert isinstance(final_observation[agent], torch.Tensor) and final_observation[
                        agent
                    ].shape == torch.Size([num_envs, i + 20])
                    final, current = final_observation[agent], observation[agent]
                    assert not final[dones].any() and torch.equal(final[~dones], current[~dones])
                else:
                    # no episode ended, or the environment does not provide the final observations
                    assert final_observation[agent] is observation[agent]
                # the environment does not provide the final states: they are the current ones
                assert final_state[agent] is state[agent]

    env.close()

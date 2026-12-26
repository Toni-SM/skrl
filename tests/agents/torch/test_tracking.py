import pytest

import numpy as np
import torch

from skrl.agents.torch.base import Agent, AgentCfg, ExperimentCfg


class _Writer:
    def __init__(self):
        self.data = {}

    def add_scalar(self, tag, value, timestep):
        self.data.setdefault(tag, []).append(float(value))


class _Agent(Agent):
    def act(self, *args, **kwargs):
        pass

    def pre_interaction(self, **kwargs):
        pass

    def post_interaction(self, **kwargs):
        super().post_interaction(**kwargs)

    def update(self, **kwargs):
        pass


# Environment 0 ends an episode of length 1 and return 0 at every step of the first write interval.
# Environment 1 ends an episode of length 10 and return 10 at the last step of every write interval.
# The 11 episodes of the first interval have a mean return of 10 / 11 and a mean length of 20 / 11.
# The only episode of the second interval has a return of 10 and a length of 10.
TIMESTEPS = 10


def _run(tmp_path, checkpoint_interval, intervals=1):
    cfg = AgentCfg()
    cfg.experiment = ExperimentCfg(
        directory=str(tmp_path), write_interval=TIMESTEPS, checkpoint_interval=checkpoint_interval
    )
    agent = _Agent(cfg=cfg, models={})
    agent.init()
    agent.writer = _Writer()
    steps = intervals * TIMESTEPS
    for timestep in range(steps):
        rewards = torch.tensor([[0.0], [1.0]], dtype=torch.float32)
        terminated = torch.tensor([[timestep < TIMESTEPS], [timestep % TIMESTEPS == TIMESTEPS - 1]], dtype=torch.bool)
        truncated = torch.tensor([[False], [False]], dtype=torch.bool)
        agent.record_transition(
            observations=None,
            states=None,
            actions=None,
            rewards=rewards,
            terminated=terminated,
            truncated=truncated,
            next_observations=None,
            next_states=None,
            final_observations=None,
            final_states=None,
            infos={},
            timestep=timestep,
            timesteps=steps,
        )
        agent.post_interaction(timestep=timestep, timesteps=steps)
    return agent


def test_total_tracking_data_is_per_episode(tmp_path):
    agent = _run(tmp_path, checkpoint_interval=0, intervals=2)
    data = agent.writer.data
    assert data["Reward / Total reward (mean)"] == pytest.approx([10 / 11, 10.0], abs=1e-6)
    assert data["Episode / Total timesteps (mean)"] == pytest.approx([20 / 11, 10.0], abs=1e-6)
    assert data["Reward / Total reward (min)"] == [0.0, 10.0]
    assert data["Reward / Total reward (max)"] == [10.0, 10.0]
    assert data["Episode / Total timesteps (min)"] == [1.0, 10.0]
    assert data["Episode / Total timesteps (max)"] == [10.0, 10.0]


def test_best_checkpoint_reward_is_per_episode(tmp_path):
    agent = _run(tmp_path, checkpoint_interval=TIMESTEPS)
    assert agent.checkpoint_best_modules["reward"] == pytest.approx(10 / 11, abs=1e-6)


def test_more_than_100_episodes_in_one_step(tmp_path):
    # 128 environments end an episode at the first step with returns 0 to 127.
    num_envs = 128
    cfg = AgentCfg()
    cfg.experiment = ExperimentCfg(directory=str(tmp_path), write_interval=2, checkpoint_interval=0)
    agent = _Agent(cfg=cfg, models={})
    agent.init()
    agent.writer = _Writer()
    for timestep in range(2):
        first = timestep == 0
        rewards = torch.arange(num_envs, dtype=torch.float32).reshape(-1, 1) * first
        terminated = torch.full((num_envs, 1), first, dtype=torch.bool)
        agent.record_transition(
            observations=None,
            states=None,
            actions=None,
            rewards=rewards,
            terminated=terminated,
            truncated=torch.zeros_like(terminated),
            next_observations=None,
            next_states=None,
            final_observations=None,
            final_states=None,
            infos={},
            timestep=timestep,
            timesteps=2,
        )
        agent.post_interaction(timestep=timestep, timesteps=2)
    data = agent.writer.data
    assert data["Reward / Total reward (max)"] == [127.0]
    assert data["Reward / Total reward (min)"] == [0.0]
    assert data["Reward / Total reward (mean)"] == pytest.approx([63.5], abs=1e-6)


def test_aggregates_match_direct_computation(tmp_path):
    # Random episodes in 3 write intervals. The reference keeps every finished episode.
    num_envs, intervals = 6, 3
    rng = np.random.default_rng(0)
    all_rewards = rng.integers(0, 8, size=(intervals * TIMESTEPS, num_envs)) / 4  # exact in float32
    all_done = rng.random((intervals * TIMESTEPS, num_envs)) < 0.3
    cfg = AgentCfg()
    cfg.experiment = ExperimentCfg(directory=str(tmp_path), write_interval=TIMESTEPS, checkpoint_interval=0)
    agent = _Agent(cfg=cfg, models={})
    agent.init()
    agent.writer = _Writer()
    returns, lengths = np.zeros(num_envs), np.zeros(num_envs)
    expected = {"returns": [], "lengths": []}
    for timestep in range(intervals * TIMESTEPS):
        if timestep % TIMESTEPS == 0:
            expected["returns"].append([])
            expected["lengths"].append([])
        returns += all_rewards[timestep]
        lengths += 1
        for env in np.flatnonzero(all_done[timestep]):
            expected["returns"][-1].append(returns[env])
            expected["lengths"][-1].append(lengths[env])
            returns[env] = lengths[env] = 0
        r = all_rewards[timestep].reshape(-1, 1)
        d = all_done[timestep].reshape(-1, 1)
        agent.record_transition(
            observations=None,
            states=None,
            actions=None,
            rewards=torch.tensor(r, dtype=torch.float32),
            terminated=torch.tensor(d, dtype=torch.bool),
            truncated=torch.tensor(np.zeros_like(d), dtype=torch.bool),
            next_observations=None,
            next_states=None,
            final_observations=None,
            final_states=None,
            infos={},
            timestep=timestep,
            timesteps=intervals * TIMESTEPS,
        )
        agent.post_interaction(timestep=timestep, timesteps=intervals * TIMESTEPS)
    data = agent.writer.data
    for tag, key in (("Reward / Total reward", "returns"), ("Episode / Total timesteps", "lengths")):
        assert all(len(values) for values in expected[key])
        assert data[f"{tag} (mean)"] == pytest.approx([np.mean(v) for v in expected[key]], abs=1e-6)
        assert data[f"{tag} (min)"] == [np.min(v) for v in expected[key]]
        assert data[f"{tag} (max)"] == [np.max(v) for v in expected[key]]

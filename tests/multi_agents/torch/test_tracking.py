import pytest

import torch

from skrl.multi_agents.torch.base import ExperimentCfg, MultiAgent, MultiAgentCfg


class _Writer:
    def __init__(self):
        self.data = {}

    def add_scalar(self, tag, value, timestep):
        self.data.setdefault(tag, []).append(float(value))


class _MultiAgent(MultiAgent):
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
    cfg = MultiAgentCfg()
    cfg.experiment = ExperimentCfg(
        directory=str(tmp_path), write_interval=TIMESTEPS, checkpoint_interval=checkpoint_interval
    )
    agent = _MultiAgent(cfg=cfg, possible_agents=["a"], models={"a": {}})
    agent.init()
    agent.writer = _Writer()
    steps = intervals * TIMESTEPS
    for timestep in range(steps):
        rewards = {"a": torch.tensor([[0.0], [1.0]], dtype=torch.float32)}
        terminated = {
            "a": torch.tensor([[timestep < TIMESTEPS], [timestep % TIMESTEPS == TIMESTEPS - 1]], dtype=torch.bool)
        }
        truncated = {"a": torch.tensor([[False], [False]], dtype=torch.bool)}
        agent.record_transition(
            observations=None,
            states=None,
            actions=None,
            rewards=rewards,
            terminated=terminated,
            truncated=truncated,
            next_observations=None,
            next_states=None,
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

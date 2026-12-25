import pytest

from unittest.mock import Mock
import gymnasium

import torch

from skrl.agents.torch.ddpg import DDPG
from skrl.agents.torch.ddqn import DDQN
from skrl.agents.torch.dqn import DQN
from skrl.agents.torch.sac import SAC
from skrl.agents.torch.td3 import TD3


@pytest.mark.parametrize("agent_cls", [DQN, DDQN])
def test_eval_is_greedy_even_during_warmup(agent_cls: type) -> None:
    scheduler = Mock(return_value=1.0)
    agent = agent_cls(models={}, device="cpu", cfg={"random_timesteps": 1, "exploration_scheduler": scheduler})
    agent.init()
    agent.q_network = Mock()
    agent.q_network.act.return_value = torch.tensor([[0.0, 1.0], [2.0, 0.0]]), {}
    agent.q_network.random_act.return_value = torch.zeros(2, 1, dtype=torch.long), {}

    agent.enable_training_mode(False)
    for timestep in (0, 1):
        actions, _ = agent.act(torch.zeros(2, 1), None, timestep=timestep, timesteps=2)
        assert actions.tolist() == [[1], [0]]
    agent.q_network.random_act.assert_not_called()
    scheduler.assert_not_called()

    agent.enable_training_mode(True)
    actions, _ = agent.act(torch.zeros(2, 1), None, timestep=1, timesteps=2)
    assert actions.tolist() == [[0], [0]]
    scheduler.assert_called_once_with(1, 2)


@pytest.mark.parametrize("agent_cls", [DDPG, TD3])
def test_eval_skips_warmup_and_noise(agent_cls: type) -> None:
    noise = Mock()
    noise.sample.return_value = torch.tensor([[0.25]])
    agent = agent_cls(
        models={},
        action_space=gymnasium.spaces.Box(-1.0, 1.0, (1,)),
        device="cpu",
        cfg={"random_timesteps": 1, "exploration_noise": lambda: noise},
    )
    agent.init()
    agent.policy = Mock()
    agent.policy.act.side_effect = lambda *args, **kwargs: (torch.tensor([[0.5]]), {})
    agent.policy.random_act.return_value = torch.tensor([[-1.0]]), {}

    agent.enable_training_mode(False)
    for timestep in (0, 1):
        actions, _ = agent.act(torch.zeros(1, 1), None, timestep=timestep, timesteps=2)
        assert actions.item() == 0.5
    agent.policy.random_act.assert_not_called()
    noise.sample.assert_not_called()

    agent.enable_training_mode(True)
    for timestep, expected in enumerate([-1.0, 0.75]):
        actions, _ = agent.act(torch.zeros(1, 1), None, timestep=timestep, timesteps=2)
        assert actions.item() == expected


def test_eval_preserves_sample_and_mean_actions() -> None:
    agent = SAC(models={}, device="cpu", cfg={"random_timesteps": 1, "learn_entropy": False})
    agent.init()
    agent.policy = Mock()
    agent.policy.act.return_value = torch.tensor([[0.5]]), {"mean_actions": torch.tensor([[0.25]])}
    agent.policy.random_act.return_value = torch.tensor([[-1.0]]), {}

    agent.enable_training_mode(False)
    actions, outputs = agent.act(torch.zeros(1, 1), None, timestep=0, timesteps=2)
    assert actions.item() == 0.5
    assert outputs["mean_actions"].item() == 0.25

import importlib

import pytest
import torch


@pytest.mark.parametrize(
    "module",
    [
        "skrl.agents.torch.a2c.a2c",
        "skrl.agents.torch.a2c.a2c_rnn",
        "skrl.agents.torch.amp.amp",
        "skrl.agents.torch.ppo.ppo",
        "skrl.agents.torch.ppo.ppo_rnn",
        "skrl.agents.torch.rpo.rpo",
        "skrl.agents.torch.rpo.rpo_rnn",
        "skrl.agents.torch.trpo.trpo",
        "skrl.agents.torch.trpo.trpo_rnn",
        "skrl.multi_agents.torch.haa2c.haa2c",
        "skrl.multi_agents.torch.happo.happo",
        "skrl.multi_agents.torch.hatrpo.hatrpo",
        "skrl.multi_agents.torch.ippo.ippo",
        "skrl.multi_agents.torch.mappo.mappo",
    ],
)
@pytest.mark.parametrize("count", [1, 2])
def test_advantage_normalization(module, count):
    compute_gae = importlib.import_module(module).compute_gae
    rewards = torch.arange(2.0, 2.0 + count).reshape(1, count, 1)
    values = torch.ones_like(rewards)
    if module.endswith("_rnn"):
        bootstrap = {"next_values": values}
    else:
        bootstrap = {"last_values": values[-1], "truncated": torch.zeros_like(rewards, dtype=torch.bool)}
    returns, advantages = compute_gae(
        rewards=rewards,
        values=values,
        terminated=torch.ones_like(rewards, dtype=torch.bool),
        **bootstrap,
    )
    expected = rewards - values
    if count > 1:
        expected = (expected - expected.mean()) / expected.std()
    torch.testing.assert_close(returns, rewards)
    torch.testing.assert_close(advantages, expected)

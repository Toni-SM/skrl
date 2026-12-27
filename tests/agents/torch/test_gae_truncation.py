import pytest

from types import ModuleType

import torch

from skrl.agents.torch.a2c import a2c
from skrl.agents.torch.amp import amp
from skrl.agents.torch.ppo import ppo
from skrl.agents.torch.rpo import rpo
from skrl.agents.torch.trpo import trpo
from skrl.multi_agents.torch.haa2c import haa2c
from skrl.multi_agents.torch.happo import happo
from skrl.multi_agents.torch.hatrpo import hatrpo
from skrl.multi_agents.torch.ippo import ippo
from skrl.multi_agents.torch.mappo import mappo


@pytest.mark.parametrize("agent", [a2c, amp, ppo, rpo, trpo, haa2c, happo, hatrpo, ippo, mappo])
@pytest.mark.parametrize("time_limit_bootstrap", [False, True])
def test_gae_stops_at_truncation(agent: ModuleType, time_limit_bootstrap: bool) -> None:
    # Only the first environment resets after step 1. Its next episode ends at step 2.
    rewards = torch.tensor([[1.0, 1.0], [2.0, 2.0], [10.0, 10.0]])
    if time_limit_bootstrap:
        # record_transition already adds the discounted timeout value to the reward.
        rewards[1, 0] += 0.5 * 6.0
    returns, _ = agent.compute_gae(
        rewards=rewards,
        terminated=torch.tensor([[False, False], [False, False], [True, False]]),
        truncated=torch.tensor([[False, False], [True, False], [False, False]]),
        values=torch.tensor([[0.0, 0.0], [4.0, 4.0], [8.0, 8.0]]),
        last_values=torch.tensor([12.0, 12.0]),
        discount_factor=0.5,
        lambda_coefficient=0.5,
        time_limit_bootstrap=time_limit_bootstrap,
    )
    # The second environment continues through the rollout and bootstraps from last_values.
    expected = [3.25, 5.0, 10.0] if time_limit_bootstrap else [2.5, 2.0, 10.0]
    torch.testing.assert_close(returns[:, 0], torch.tensor(expected))
    torch.testing.assert_close(returns[:, 1], torch.tensor([4.0, 8.0, 16.0]))

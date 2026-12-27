import pytest

from types import ModuleType

import jax.numpy as jnp
import numpy as np

from skrl.agents.jax.a2c import a2c
from skrl.agents.jax.ppo import ppo
from skrl.agents.jax.rpo import rpo
from skrl.multi_agents.jax.ippo import ippo
from skrl.multi_agents.jax.mappo import mappo


@pytest.mark.parametrize("agent", [a2c, ppo, rpo, ippo, mappo])
def test_gae_stops_at_truncation(agent: ModuleType) -> None:
    # Only the first environment resets after step 1. Its next episode ends at step 2.
    returns, _ = agent._compute_gae(
        rewards=jnp.array([[1.0, 1.0], [2.0, 2.0], [10.0, 10.0]]),
        terminated=jnp.array([[False, False], [False, False], [True, False]]),
        truncated=jnp.array([[False, False], [True, False], [False, False]]),
        values=jnp.array([[0.0, 0.0], [4.0, 4.0], [8.0, 8.0]]),
        last_values=jnp.array([12.0, 12.0]),
        discount_factor=0.5,
        lambda_coefficient=0.5,
    )
    np.testing.assert_allclose(returns, [[2.5, 4.0], [2.0, 8.0], [10.0, 16.0]])

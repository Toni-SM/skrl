import numpy as np
import warp as wp

from skrl.agents.warp.ppo.ppo import _compute_gae


def test_gae_stops_at_truncation() -> None:
    # Only the first environment resets after step 1. Its next episode ends at step 2.
    with wp.ScopedDevice("cpu"):
        rewards = wp.array(np.array([[1, 1], [2, 2], [10, 10]])[..., None], dtype=wp.float32)
        terminated = wp.array(np.array([[0, 0], [0, 0], [1, 0]])[..., None], dtype=wp.int8)
        truncated = wp.array(np.array([[0, 0], [1, 0], [0, 0]])[..., None], dtype=wp.int8)
        values = wp.array(np.array([[0, 0], [4, 4], [8, 8]])[..., None], dtype=wp.float32)
        last_values = wp.full((2, 1), 12.0, dtype=wp.float32)
        returns = wp.empty_like(values)
        advantages = wp.empty_like(values)
        wp.launch(
            _compute_gae,
            dim=2,
            inputs=[rewards, terminated, truncated, values, returns, advantages, last_values, 0.5, 0.5, 3],
        )
        np.testing.assert_allclose(returns.numpy()[..., 0], [[2.5, 4.0], [2.0, 8.0], [10.0, 16.0]])

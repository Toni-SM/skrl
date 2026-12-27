from __future__ import annotations

from typing import Any

from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np

from skrl import config
from skrl.envs.wrappers.jax.base import MultiAgentEnvWrapper
from skrl.utils.framework.jax.types import Tensor
from skrl.utils.spaces.jax import (
    flatten_tensorized_space,
    tensorize_space,
    unflatten_tensorized_space,
    untensorize_space,
)


class PettingZooWrapper(MultiAgentEnvWrapper):
    def __init__(self, env: Any) -> None:
        """PettingZoo (Parallel API) environment wrapper.

        :param env: The environment instance to wrap.
        """
        super().__init__(env)

        self._seed = np.asarray(jax.device_get(config.jax.key)).sum().item()
        self._observations = {}
        self._states = {}
        self._final_observations = {}
        self._final_states = {}

    def _get_state(self) -> Any | None:
        """Get the (raw) state from the environment.

        In PettingZoo, the state is a global view of the environment, so it is the same for all agents.

        :return: State, or ``None`` if the environment does not provide it.
        """
        if next(iter(self.state_spaces.values()), None) is None:
            return None
        try:
            return self._env.state()
        except NotImplementedError:  # environment without state
            return None

    def _parse_group(
        self, *, observations: dict[str, Any], states: Any | None
    ) -> tuple[dict[str, Tensor], dict[str, Tensor | None]]:
        """Parse the observations and states from the environment's output.

        :param observations: Observations returned by the environment.
        :param states: State returned by the environment (see :py:meth:`_get_state`). It is shared by all agents.

        :return: Observation, state.
        """
        observations = {
            uid: flatten_tensorized_space(tensorize_space(self.observation_spaces[uid], value, device=self.device))
            for uid, value in observations.items()
        }
        if states is not None:
            states = flatten_tensorized_space(
                tensorize_space(next(iter(self.state_spaces.values())), states, device=self.device)
            )
        return observations, {uid: states for uid in self.possible_agents}

    def _parse_final_group(
        self,
        *,
        observations: dict[str, Tensor],
        states: dict[str, Tensor | None],
        terminated: dict[str, Tensor],
        truncated: dict[str, Tensor],
        info: Any,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor | None]]:
        """Parse the final observations and states from the environment's output.

        The final observation/state of each agent is read from the infos (see :py:meth:`_get_final_info`), and it is
        used for the (sub-)environments whose agent's episode ended (terminated or truncated). The current
        observations/states are used for the rest of the (sub-)environments, or if the final values are not available.

        The final values must be batched for all the (sub-)environments (e.g.: arrays of shape ``(num_envs, ...)``).
        Per-environment lists with ``None`` for the (sub-)environments whose episodes did not end are not supported.

        :param observations: Current observations (already parsed, see :py:meth:`_parse_group`).
        :param states: Current states (already parsed, see :py:meth:`_parse_group`).
        :param terminated: Terminated flags (already converted).
        :param truncated: Truncated flags (already converted).
        :param info: Infos returned by the environment.

        :return: Final observation, state.
        """
        final_observations, final_states = dict(observations), dict(states)
        final_observation_values, final_state_values = self._get_final_info(info)
        for uid in self.possible_agents:
            # agents not in the environment's output (e.g.: removed agents) keep their current values
            if uid not in final_observations or uid not in terminated:
                continue
            dones = jnp.logical_or(terminated[uid], truncated[uid])
            if not dones.any():
                continue
            final_observation, final_state = final_observation_values[uid], final_state_values[uid]
            if final_observation is not None:
                final_observation = flatten_tensorized_space(
                    tensorize_space(self.observation_spaces[uid], final_observation, device=self.device)
                )
                final_observations[uid] = jnp.where(dones, final_observation, observations[uid])
            if final_state is not None and states[uid] is not None:
                final_state = flatten_tensorized_space(
                    tensorize_space(self.state_spaces[uid], final_state, device=self.device)
                )
                final_states[uid] = jnp.where(dones, final_state, states[uid])
        return final_observations, final_states

    def step(
        self, actions: dict[str, Tensor]
    ) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor], dict[str, Tensor], dict[str, Any]]:
        """Perform a step in the environment.

        :param actions: The actions to perform.

        :return: Observation, reward, terminated, truncated, info.
        """
        actions = jax.device_get(actions)
        actions = {
            uid: untensorize_space(self.action_spaces[uid], unflatten_tensorized_space(self.action_spaces[uid], action))
            for uid, action in actions.items()
        }
        observations, rewards, terminated, truncated, infos = self._env.step(actions)

        # convert response to jax
        self._observations, self._states = self._parse_group(observations=observations, states=self._get_state())
        rewards = {
            uid: jax.device_put(np.array(value, dtype=np.float32).reshape(self.num_envs, -1), device=self.device)
            for uid, value in rewards.items()
        }
        terminated = {
            uid: jax.device_put(np.array(value, dtype=np.int8).reshape(self.num_envs, -1), device=self.device)
            for uid, value in terminated.items()
        }
        truncated = {
            uid: jax.device_put(np.array(value, dtype=np.int8).reshape(self.num_envs, -1), device=self.device)
            for uid, value in truncated.items()
        }
        self._final_observations, self._final_states = self._parse_final_group(
            observations=self._observations, states=self._states, terminated=terminated, truncated=truncated, info=infos
        )
        return self._observations, rewards, terminated, truncated, infos

    def state(self) -> dict[str, Tensor | None]:
        """Get the environment state.

        In PettingZoo, the state is a global view of the environment, so it is the same for all agents.
        The state is computed at the last :py:meth:`reset`/:py:meth:`step` call.

        :return: State.
        """
        return self._states

    def reset(self) -> tuple[dict[str, Tensor], dict[str, Any]]:
        """Reset the environment.

        :return: Observation, info.
        """
        outputs = self._env.reset(seed=self._seed)
        if isinstance(outputs, Mapping):
            observations = outputs
            infos = {uid: {} for uid in self.possible_agents}
        else:
            observations, infos = outputs
        self._seed = None

        self._observations, self._states = self._parse_group(observations=observations, states=self._get_state())
        self._final_observations, self._final_states = self._observations, self._states
        return self._observations, infos

    def final(self) -> tuple[dict[str, Tensor], dict[str, Tensor | None]]:
        """Get the observations and states with which the last transitions ended.

        The final observation/state of each agent is read from the agent's info (or from the top-level info) under
        the first available info key: ``"final_obs"``, ``"final_observation"`` or ``"final_observations"`` for
        observations, and ``"final_state"`` or ``"final_states"`` for states. It is used for the (sub-)environments
        whose agent's episode ended. Otherwise, the values returned by :py:meth:`step`/:py:meth:`state` are used.

        See :py:meth:`~skrl.envs.wrappers.jax.base.MultiAgentEnvWrapper.final` for more details.

        :return: Final observation, state.
        """
        return self._final_observations, self._final_states

    def render(self, *args, **kwargs) -> Any:
        """Render the environment."""
        return self._env.render(*args, **kwargs)

    def close(self) -> None:
        """Close the environment."""
        self._env.close()

from __future__ import annotations

from typing import Any

import flax
import jax.numpy as jnp
import numpy as np

from skrl.utils.framework.jax.types import Tensor
from skrl.utils.spaces.jax import compute_space_limits


class DeterministicMixin:
    def __init__(self, *, clip_actions: bool = False, role: str = "") -> None:
        """Deterministic mixin model (deterministic model).

        :param clip_actions: Flag to indicate whether the actions should be clipped to the action space.
        :param role: Role played by the model.
        """
        self._d_clip_actions = clip_actions
        self._d_min_actions, self._d_max_actions = compute_space_limits(
            self.action_space, device=self.device, none_if_unbounded="any"
        )

        # https://flax.readthedocs.io/en/latest/api_reference/flax.errors.html#flax.errors.IncorrectPostInitOverrideError
        flax.linen.Module.__post_init__(self)

    def act(
        self, inputs: dict[str, Any], *, role: str = "", params: Tensor | None = None
    ) -> tuple[Tensor, dict[str, Any]]:
        """Act deterministically in response to the observations/states of the environment.

        :param inputs: Model inputs. The most common keys are:

            - ``"observations"``: observation of the environment used to make the decision.
            - ``"states"``: state of the environment used to make the decision.
            - ``"taken_actions"``: actions taken by the policy for the given observations/states.
            - ``"key"``: pseudo-random number generator (PRNG) key. It is not generated if not provided: models that
              generate random numbers (e.g.: dropout) require it to be given (e.g.: ``config.jax.generate_key()``).
        :param role: Role played by the model.
        :param params: Parameters used to compute the output. If not provided, internal parameters will be used.

        :return: Model output. The first component is the expected action/value returned by the model.
            The second component is a dictionary containing extra output values according to the model.
        """
        # map from observations/states to actions
        actions, outputs = self.apply(self.state_dict.params if params is None else params, inputs, role)

        # clip actions
        if self._d_clip_actions:
            actions = jnp.clip(actions, min=self._d_min_actions, max=self._d_max_actions)

        return actions, outputs

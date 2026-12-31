from __future__ import annotations

from typing import Any

import gymnasium

from skrl.agents.torch import Agent
from skrl.memories.torch import Memory
from skrl.models.torch import Model
from skrl.utils import ScopedTimer
from skrl.utils.framework.torch.types import Device, Tensor

from .sarsa_cfg import SARSA_CFG


class SARSA(Agent):
    def __init__(
        self,
        *,
        models: dict[str, Model],
        memory: Memory | None = None,
        observation_space: gymnasium.Space | None = None,
        state_space: gymnasium.Space | None = None,
        action_space: gymnasium.Space | None = None,
        device: Device = None,
        cfg: SARSA_CFG | dict = {},
    ) -> None:
        """State Action Reward State Action (SARSA).

        https://scholar.google.com/scholar?q=On-line+Q-learning+using+connectionist+system

        :param models: Agent's models.
        :param memory: Memory to storage agent's data and environment transitions.
        :param observation_space: Observation space.
        :param state_space: State space.
        :param action_space: Action space.
        :param device: Data allocation and computation device. If not specified, the default device will be used.
        :param cfg: Agent's configuration.

        :raises KeyError: If a configuration key is missing.
        """
        self.cfg: SARSA_CFG
        super().__init__(
            models=models,
            memory=memory,
            observation_space=observation_space,
            state_space=state_space,
            action_space=action_space,
            device=device,
            cfg=SARSA_CFG(**cfg) if isinstance(cfg, dict) else cfg,
        )

        # models
        self.policy = self.models.get("policy")

        # checkpoint models
        self.checkpoint_modules["policy"] = self.policy

        # create temporary variables needed for storage and computation
        self._current_observations = None
        self._current_states = None
        self._current_actions = None
        self._current_rewards = None
        self._current_next_observations = None
        self._current_next_states = None
        self._current_terminated = None

    def init(self, *, trainer_cfg: dict[str, Any] | None = None) -> None:
        """Initialize the agent.

        :param trainer_cfg: Trainer configuration.
        """
        super().init(trainer_cfg=trainer_cfg)
        self.enable_models_training_mode(False)

    def act(
        self, observations: Tensor, states: Tensor | None, *, timestep: int, timesteps: int
    ) -> tuple[Tensor, dict[str, Any]]:
        """Process the environment's observations/states to make a decision (actions) using the main policy.

        :param observations: Environment observations.
        :param states: Environment states.
        :param timestep: Current timestep.
        :param timesteps: Number of timesteps.

        :return: Agent output. The first component is the expected action/value returned by the agent.
            The second component is a dictionary containing extra output values according to the model.
        """
        inputs = {"observations": observations, "states": states}
        # sample random actions
        if self.training and timestep < self.cfg.random_timesteps:
            return self.policy.random_act(inputs, role="policy")

        # sample actions
        return self.policy.act(inputs, role="policy")

    def record_transition(
        self,
        *,
        observations: Tensor,
        states: Tensor | None,
        actions: Tensor,
        rewards: Tensor,
        next_observations: Tensor,
        next_states: Tensor | None,
        final_observations: Tensor,
        final_states: Tensor | None,
        terminated: Tensor,
        truncated: Tensor,
        infos: Any,
        timestep: int,
        timesteps: int,
    ) -> None:
        """Record an environment transition in memory.

        :param observations: Environment observations.
        :param states: Environment states.
        :param actions: Actions taken by the agent.
        :param rewards: Instant rewards achieved by the current actions.
        :param next_observations: Next environment observations.
        :param next_states: Next environment states.
        :param final_observations: Environment observations with which the transitions ended
            (before the auto-reset of environments, if any).
        :param final_states: Environment states with which the transitions ended
            (before the auto-reset of environments, if any).
        :param terminated: Signals that indicate episodes have terminated.
        :param truncated: Signals that indicate episodes have been truncated.
        :param infos: Additional information about the environment.
        :param timestep: Current timestep.
        :param timesteps: Number of timesteps.
        """
        super().record_transition(
            observations=observations,
            states=states,
            actions=actions,
            rewards=rewards,
            next_observations=next_observations,
            next_states=next_states,
            final_observations=final_observations,
            final_states=final_states,
            terminated=terminated,
            truncated=truncated,
            infos=infos,
            timestep=timestep,
            timesteps=timesteps,
        )

        if self.training:
            # reward shaping
            if self.cfg.rewards_shaper is not None:
                rewards = self.cfg.rewards_shaper(rewards, timestep, timesteps)

            self._current_observations = observations
            self._current_states = states
            self._current_actions = actions
            self._current_rewards = rewards
            self._current_next_observations = next_observations
            self._current_next_states = next_states
            self._current_terminated = terminated

    def pre_interaction(self, *, timestep: int, timesteps: int) -> None:
        """Method called before the interaction with the environment.

        :param timestep: Current timestep.
        :param timesteps: Number of timesteps.
        """
        pass

    def post_interaction(self, *, timestep: int, timesteps: int) -> None:
        """Method called after the interaction with the environment.

        :param timestep: Current timestep.
        :param timesteps: Number of timesteps.
        """
        if self.training:
            if timestep >= self.cfg.learning_starts:
                with ScopedTimer() as timer:
                    self.enable_models_training_mode(True)
                    self.update(timestep=timestep, timesteps=timesteps)
                    self.enable_models_training_mode(False)
                    self.track_data("Stats / Algorithm update time (ms)", timer.elapsed_time_ms)

        # write tracking data and checkpoints
        super().post_interaction(timestep=timestep, timesteps=timesteps)

    def update(self, *, timestep: int, timesteps: int) -> None:
        """Algorithm's main update step.

        :param timestep: Current timestep.
        :param timesteps: Number of timesteps.
        """
        q_table = next(iter(self.policy.tables().values()))

        # compute next actions
        inputs = {"observations": self._current_next_observations, "states": self._current_next_states}
        next_actions, _ = self.policy.act(inputs, role="policy")

        # update Q-table
        q_table[self._current_observations, self._current_actions] += self.cfg.learning_rate * (
            self._current_rewards
            + self.cfg.discount_factor
            * self._current_terminated.logical_not()
            * q_table[self._current_next_observations, next_actions]
            - q_table[self._current_observations, self._current_actions]
        )

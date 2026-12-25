# pyright: reportIndexIssue=false, reportOptionalSubscript=false, reportCallIssue=false, reportOptionalCall=false
from __future__ import annotations

from typing import Any

import itertools
import gymnasium
from packaging import version

import torch
import torch.nn as nn
import torch.nn.functional as F

from skrl import config, logger
from skrl.memories.torch import Memory
from skrl.models.torch import Model
from skrl.multi_agents.torch import MultiAgent
from skrl.resources.schedulers.torch import KLAdaptiveLR
from skrl.utils import ScopedTimer
from skrl.utils.framework.torch.types import Device, Tensor

from .mappo_cfg import MAPPO_CFG


def compute_gae(
    *,
    rewards: Tensor,
    terminated: Tensor,
    truncated: Tensor,
    values: Tensor,
    last_values: Tensor,
    discount_factor: float = 0.99,
    lambda_coefficient: float = 0.95,
    time_limit_bootstrap: bool = False,
) -> Tensor:
    """Compute the Generalized Advantage Estimator (GAE).

    :param rewards: Rewards obtained by the agent.
    :param terminated: Signals to indicate that episodes have ended.
    :param truncated: Signals to indicate that episodes have been truncated.
    :param values: Values obtained by the agent.
    :param last_values: Last values obtained by the agent.
    :param discount_factor: Discount factor.
    :param lambda_coefficient: Lambda coefficient.
    :param time_limit_bootstrap: Whether to use time-limit (truncation) bootstrapping.

    :return: Generalized Advantage Estimator.
    """
    advantage = 0
    advantages = torch.zeros_like(rewards)
    not_done = ((terminated | truncated) if time_limit_bootstrap else terminated).logical_not()
    memory_size = rewards.shape[0]

    # advantages computation
    for i in reversed(range(memory_size)):
        next_values = values[i + 1] if i < memory_size - 1 else last_values
        advantage = (
            rewards[i] - values[i] + discount_factor * not_done[i] * (next_values + lambda_coefficient * advantage)
        )
        advantages[i] = advantage
    # returns computation
    returns = advantages + values
    # normalize advantages
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    return returns, advantages


class MAPPO(MultiAgent):
    def __init__(
        self,
        *,
        possible_agents: list[str],
        models: dict[str, dict[str, Model]],
        memories: dict[str, Memory] | None = None,
        observation_spaces: dict[str, gymnasium.Space] | None = None,
        state_spaces: dict[str, gymnasium.Space] | None = None,
        action_spaces: dict[str, gymnasium.Space] | None = None,
        device: Device = None,
        cfg: MAPPO_CFG | dict = {},
    ) -> None:
        """Multi-Agent Proximal Policy Optimization (MAPPO).

        https://arxiv.org/abs/2103.01955

        The policy and the value model can each be either specific to each agent (a distinct model instance is given to
        every agent) or shared by all the agents (the same model instance is given to every agent). If any of them is
        shared, the policies and the values are updated separately (each one with its own optimizer): a shared policy is
        trained on the pooled transitions of all the agents, and a shared value model is trained once per update on
        the team reward (mean of the agents' rewards).

        :param possible_agents: Name of all possible agents the environment could generate.
        :param models: Agents' models.
        :param memories: Memories to storage agents' data and environment transitions.
        :param observation_spaces: Observation spaces.
        :param state_spaces: State spaces.
        :param action_spaces: Action spaces.
        :param device: Data allocation and computation device. If not specified, the default device will be used.
        :param cfg: Multi-agent's configuration.

        :raises KeyError: If a configuration key is missing.
        :raises ValueError: If a model is defined for or shared by only some of the agents, if the spaces or the configuration related to
            a shared model differ between agents, or if an agent's policy and value are the same model when sharing.
        """
        self.cfg: MAPPO_CFG
        super().__init__(
            possible_agents=possible_agents,
            models=models,
            memories=memories,
            observation_spaces=observation_spaces,
            state_spaces=state_spaces,
            action_spaces=action_spaces,
            device=device,
            cfg=MAPPO_CFG(**cfg) if isinstance(cfg, dict) else cfg,
        )

        # models
        self.policies = {uid: self.models[uid].get("policy") for uid in self.possible_agents}
        self.values = {uid: self.models[uid].get("value") for uid in self.possible_agents}

        # models shared by all the agents or specific to each agent
        self._shared_policy = self.num_agents > 1 and self._resolve_shared_models(["policy"])
        self._shared_value = self.num_agents > 1 and self._resolve_shared_models(["value"])
        # - team of agents whose transitions train each model (keyed by the agent that owns the model).
        #   A shared model is owned by the first agent and trained on the transitions of all the agents
        shared_team = {self.possible_agents[0]: self.possible_agents}
        specific_teams = {uid: [uid] for uid in self.possible_agents}
        self._policy_agents = shared_team if self._shared_policy else specific_teams
        self._value_agents = shared_team if self._shared_value else specific_teams
        self._check_shared_models()

        # checkpoint models
        for uid in self.possible_agents:
            self.checkpoint_modules[uid]["policy"] = self.policies[uid]
            self.checkpoint_modules[uid]["value"] = self.values[uid]

        # broadcast models' parameters in distributed runs
        for uid in self.possible_agents:
            if config.torch.is_distributed:
                logger.info(f"Broadcasting models' parameters")
                if self.policies[uid] is not None:
                    self.policies[uid].broadcast_parameters()
                    if self.values[uid] is not None and self.policies[uid] is not self.values[uid]:
                        self.values[uid].broadcast_parameters()

        # set up automatic mixed precision
        self._device_type = torch.device(self.device).type
        if version.parse(torch.__version__) >= version.parse("2.4"):
            self.scaler = torch.amp.GradScaler(device=self._device_type, enabled=self.cfg.mixed_precision)
        else:
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.cfg.mixed_precision)

        # set up optimizers and learning rate schedulers
        self.optimizers = {}
        self.schedulers = {}
        # - separate for the policy and the value, if any of them is shared by the agents
        if self._shared_policy or self._shared_value:
            self.policy_optimizers, self.policy_schedulers = self._setup_optimizers(
                "policy", self.policies, self._policy_agents, index=0
            )
            self.value_optimizers, self.value_schedulers = self._setup_optimizers(
                "value", self.values, self._value_agents, index=1
            )
        # - joint for the policy and the value of each agent, otherwise
        else:
            for uid in self.possible_agents:
                if self.policies[uid] is not None and self.values[uid] is not None:
                    # - optimizers
                    if self.policies[uid] is self.values[uid]:
                        self.optimizers[uid] = torch.optim.Adam(
                            self.policies[uid].parameters(), lr=self.cfg.learning_rate[uid][0]
                        )
                    else:
                        self.optimizers[uid] = torch.optim.Adam(
                            itertools.chain(self.policies[uid].parameters(), self.values[uid].parameters()),
                            lr=self.cfg.learning_rate[uid][0],
                        )
                    self.checkpoint_modules[uid]["optimizer"] = self.optimizers[uid]
                    # - learning rate schedulers
                    self.schedulers[uid] = self.cfg.learning_rate_scheduler[uid][0]
                    if self.schedulers[uid] is not None:
                        self.schedulers[uid] = self.cfg.learning_rate_scheduler[uid][0](
                            self.optimizers[uid], **self.cfg.learning_rate_scheduler_kwargs[uid][0]
                        )

        # set up preprocessors
        self._observation_preprocessor = {}
        self._state_preprocessor = {}
        self._value_preprocessor = {}
        for uid in self.possible_agents:
            # - observations (a shared policy has a single observation preprocessor)
            if uid not in self._policy_agents:
                self._observation_preprocessor[uid] = self._observation_preprocessor[self.possible_agents[0]]
            elif self.cfg.observation_preprocessor[uid]:
                self._observation_preprocessor[uid] = self.cfg.observation_preprocessor[uid](
                    **self.cfg.observation_preprocessor_kwargs[uid]
                )
            else:
                self._observation_preprocessor[uid] = self._empty_preprocessor
            if self.cfg.observation_preprocessor[uid]:
                self.checkpoint_modules[uid]["observation_preprocessor"] = self._observation_preprocessor[uid]
            # - states (there is a single state preprocessor if any model is shared, since both can use the states)
            if uid not in self._policy_agents or uid not in self._value_agents:
                self._state_preprocessor[uid] = self._state_preprocessor[self.possible_agents[0]]
            elif self.cfg.state_preprocessor[uid]:
                self._state_preprocessor[uid] = self.cfg.state_preprocessor[uid](
                    **self.cfg.state_preprocessor_kwargs[uid]
                )
            else:
                self._state_preprocessor[uid] = self._empty_preprocessor
            if self.cfg.state_preprocessor[uid]:
                self.checkpoint_modules[uid]["state_preprocessor"] = self._state_preprocessor[uid]
            # - values (a shared value model has a single value preprocessor)
            if uid not in self._value_agents:
                self._value_preprocessor[uid] = self._value_preprocessor[self.possible_agents[0]]
            elif self.cfg.value_preprocessor[uid]:
                self._value_preprocessor[uid] = self.cfg.value_preprocessor[uid](
                    **self.cfg.value_preprocessor_kwargs[uid]
                )
            else:
                self._value_preprocessor[uid] = self._empty_preprocessor
            if self.cfg.value_preprocessor[uid]:
                self.checkpoint_modules[uid]["value_preprocessor"] = self._value_preprocessor[uid]

    def _check_shared_models(self) -> None:
        """Check that the agents are compatible with the models they share, if any.

        :raises ValueError: If the spaces or the configuration related to a shared model differ between agents,
            or if an agent's policy and value are the same model.
        """
        if not self._shared_policy and not self._shared_value:
            return

        for uid in self.possible_agents:
            if self.policies[uid] is not None and self.policies[uid] is self.values[uid]:
                raise ValueError(
                    f"The policy and value of agent '{uid}' must be different models when any of them is shared "
                    "by the agents, since they are updated separately"
                )

        # spaces
        spaces = {"state": self.state_spaces}
        if self._shared_policy:
            spaces.update({"observation": self.observation_spaces, "action": self.action_spaces})
        first_uid, *other_uids = self.possible_agents
        for name, agent_spaces in spaces.items():
            for uid in other_uids:
                if agent_spaces and agent_spaces[uid] != agent_spaces[first_uid]:
                    raise ValueError(
                        f"The agents' {name} spaces must be equal when the model is shared, "
                        f"got {agent_spaces[first_uid]} ('{first_uid}') and {agent_spaces[uid]} ('{uid}')"
                    )

        if self._shared_value and not (self.state_spaces and self.state_spaces[first_uid]):
            logger.warning(
                "The value model is shared by the agents, but there is no state space. "
                f"It will be trained only on the observations of the agent '{first_uid}'"
            )

        # configuration
        optimizer_settings = ["learning_rate", "learning_rate_scheduler", "learning_rate_scheduler_kwargs"]
        self._check_shared_settings(
            ["learning_epochs", "mini_batches", "grad_norm_clip", "state_preprocessor", "state_preprocessor_kwargs"]
        )
        if self._shared_policy:
            self._check_shared_settings(
                [
                    "ratio_clip",
                    "entropy_loss_scale",
                    "kl_threshold",
                    "observation_preprocessor",
                    "observation_preprocessor_kwargs",
                ]
            )
            self._check_shared_settings(optimizer_settings, index=0)
        if self._shared_value:
            self._check_shared_settings(
                [
                    "discount_factor",
                    "gae_lambda",
                    "value_clip",
                    "value_loss_scale",
                    "value_loss_type",
                    "huber_delta",
                    "time_limit_bootstrap",
                    "value_preprocessor",
                    "value_preprocessor_kwargs",
                ]
            )
            self._check_shared_settings(optimizer_settings, index=1)

    def _setup_optimizers(
        self,
        role: str,
        models: dict[str, Model],
        teams: dict[str, list[str]],
        *,
        index: int,
    ) -> tuple[dict[str, torch.optim.Optimizer], dict[str, Any]]:
        """Set up the optimizer and learning rate scheduler of each model (a single one for a shared model).

        :param role: Name of the model role.
        :param models: Agents' models.
        :param teams: Agents whose transitions train each model, keyed by the agent that owns the model.
        :param index: Index of the model in the learning rate related configuration.

        :return: Agents' optimizers and learning rate schedulers.
        """
        optimizers = {}
        schedulers = {}
        for owner_uid, team in teams.items():
            if models[owner_uid] is None:
                continue
            optimizer = torch.optim.Adam(models[owner_uid].parameters(), lr=self.cfg.learning_rate[owner_uid][index])
            scheduler = self.cfg.learning_rate_scheduler[owner_uid][index]
            if scheduler is not None:
                scheduler = scheduler(optimizer, **self.cfg.learning_rate_scheduler_kwargs[owner_uid][index])
            for uid in team:
                optimizers[uid] = optimizer
                schedulers[uid] = scheduler
                self.checkpoint_modules[uid][f"{role}_optimizer"] = optimizer
        return optimizers, schedulers

    def init(self, *, trainer_cfg: dict[str, Any] | None = None) -> None:
        """Initialize the agent.

        :param trainer_cfg: Trainer configuration.
        """
        super().init(trainer_cfg=trainer_cfg)
        self.enable_models_training_mode(False)

        # create tensors in memories
        if self.memories:
            for uid in self.possible_agents:
                self.memories[uid].create_tensor(
                    name="observations", size=self.observation_spaces[uid], dtype=torch.float32
                )
                self.memories[uid].create_tensor(name="states", size=self.state_spaces[uid], dtype=torch.float32)
                self.memories[uid].create_tensor(name="actions", size=self.action_spaces[uid], dtype=torch.float32)
                self.memories[uid].create_tensor(name="rewards", size=1, dtype=torch.float32)
                self.memories[uid].create_tensor(name="terminated", size=1, dtype=torch.bool)
                self.memories[uid].create_tensor(name="truncated", size=1, dtype=torch.bool)
                self.memories[uid].create_tensor(name="log_prob", size=1, dtype=torch.float32)
                self.memories[uid].create_tensor(name="values", size=1, dtype=torch.float32)
                self.memories[uid].create_tensor(name="returns", size=1, dtype=torch.float32)
                self.memories[uid].create_tensor(name="advantages", size=1, dtype=torch.float32)

            self._tensors_names = ["observations", "states", "actions", "log_prob", "values", "returns", "advantages"]
            # - separate updates (if any model is shared by the agents)
            self._policy_tensors_names = ["observations", "states", "actions", "log_prob", "advantages"]
            self._value_tensors_names = ["observations", "states", "values", "returns"]

        # create temporary variables needed for storage and computation
        self._current_next_observations = {}
        self._current_next_states = {}
        self._current_log_prob = {}
        self._current_values = {}
        self._rollout = 0

    def act(
        self,
        observations: dict[str, Tensor],
        states: dict[str, Tensor | None],
        *,
        timestep: int,
        timesteps: int,
    ) -> tuple[dict[str, Tensor], dict[str, Any]]:
        """Process the environment's observations/states to make a decision (actions) using the main policy.

        :param observations: Environment observations.
        :param states: Environment states.
        :param timestep: Current timestep.
        :param timesteps: Number of timesteps.

        :return: Agent output. The first component is the expected action/value returned by the agent.
            The second component is a dictionary containing extra output values according to the model.
        """
        actions = {}
        log_prob = {}
        outputs = {}
        current_values = {}

        for uid in self.possible_agents:
            inputs = {
                "observations": self._observation_preprocessor[uid](observations[uid]),
                "states": self._state_preprocessor[uid](states[uid]),
            }
            # sample stochastic actions
            with torch.autocast(device_type=self._device_type, enabled=self.cfg.mixed_precision):
                actions[uid], outputs[uid] = self.policies[uid].act(inputs, role="policy")
                log_prob[uid] = outputs[uid]["log_prob"]

                # compute values
                if self.training:
                    values, _ = self.values[uid].act(inputs, role="value")
                    current_values[uid] = self._value_preprocessor[uid](values, inverse=True)

        self._current_log_prob = log_prob
        self._current_values = current_values
        return actions, outputs

    def record_transition(
        self,
        *,
        observations: dict[str, Tensor],
        states: dict[str, Tensor | None],
        actions: dict[str, Tensor],
        rewards: dict[str, Tensor],
        next_observations: dict[str, Tensor],
        next_states: dict[str, Tensor | None],
        final_observations: dict[str, Tensor],
        final_states: dict[str, Tensor | None],
        terminated: dict[str, Tensor],
        truncated: dict[str, Tensor],
        infos: dict[str, Any],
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
            self._current_next_observations = next_observations
            self._current_next_states = next_states

            # time-limit bootstrapping signals
            # (a shared value model is only bootstrapped when the team's episode ends, i.e. when each agent has either
            # terminated or truncated. Otherwise, the team's returns already include the value of the next states)
            bootstrap = truncated
            if self._shared_value:
                ended = torch.stack([terminated[uid] | truncated[uid] for uid in self.possible_agents]).all(dim=0)
                bootstrap = {uid: truncated[uid] & ended for uid in self.possible_agents}

            for uid in self.possible_agents:
                # reward shaping
                if self.cfg.rewards_shaper is not None:
                    rewards[uid] = self.cfg.rewards_shaper(rewards[uid], timestep, timesteps)

                # time-limit (truncation) bootstrapping
                if self.cfg.time_limit_bootstrap[uid] and bootstrap[uid].any():
                    with torch.no_grad():
                        inputs = {
                            "observations": self._observation_preprocessor[uid](final_observations[uid]),
                            "states": self._state_preprocessor[uid](final_states[uid]),
                        }
                        next_values, _ = self.values[uid].act(inputs, role="value")
                        next_values = self._value_preprocessor[uid](next_values, inverse=True)

                    # (out-of-place operation, since the agents may share the same reward tensor)
                    rewards[uid] = rewards[uid] + self.cfg.discount_factor[uid] * next_values * bootstrap[uid]

                # storage transition in memory
                self.memories[uid].add_samples(
                    observations=observations[uid],
                    states=states[uid],
                    actions=actions[uid],
                    rewards=rewards[uid],
                    terminated=terminated[uid],
                    truncated=truncated[uid],
                    log_prob=self._current_log_prob[uid],
                    values=self._current_values[uid],
                )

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
            self._rollout += 1
            if not self._rollout % self.cfg.rollouts:
                with ScopedTimer() as timer:
                    self.enable_models_training_mode(True)
                    if self._shared_policy or self._shared_value:
                        self._update_shared()
                    else:
                        for uid in self.possible_agents:
                            self.update(timestep=timestep, timesteps=timesteps, uid=uid)
                    self.enable_models_training_mode(False)
                    self.track_data("Stats / Algorithm update time (ms)", timer.elapsed_time_ms)

        # write tracking data and checkpoints
        super().post_interaction(timestep=timestep, timesteps=timesteps)

    def update(self, *, timestep: int, timesteps: int, uid: str) -> None:
        """Algorithm's main update step (if no model is shared by the agents).

        :param timestep: Current timestep.
        :param timesteps: Number of timesteps.
        :param uid: Agent ID.
        """
        policy = self.policies[uid]
        value = self.values[uid]
        memory = self.memories[uid]

        # compute returns and advantages
        with torch.no_grad(), torch.autocast(device_type=self._device_type, enabled=self.cfg.mixed_precision):
            inputs = {
                "observations": self._observation_preprocessor[uid](self._current_next_observations[uid]),
                "states": self._state_preprocessor[uid](self._current_next_states[uid]),
            }
            value.enable_training_mode(False)
            last_values, _ = value.act(inputs, role="value")
            value.enable_training_mode(True)
            last_values = self._value_preprocessor[uid](last_values, inverse=True)

        values = memory.get_tensor_by_name("values")
        returns, advantages = compute_gae(
            rewards=memory.get_tensor_by_name("rewards"),
            terminated=memory.get_tensor_by_name("terminated"),
            truncated=memory.get_tensor_by_name("truncated"),
            values=values,
            last_values=last_values,
            discount_factor=self.cfg.discount_factor[uid],
            lambda_coefficient=self.cfg.gae_lambda[uid],
            time_limit_bootstrap=self.cfg.time_limit_bootstrap[uid],
        )

        memory.set_tensor_by_name("values", self._value_preprocessor[uid](values, train=True))
        memory.set_tensor_by_name("returns", self._value_preprocessor[uid](returns, train=True))
        memory.set_tensor_by_name("advantages", advantages)

        cumulative_policy_loss = 0
        cumulative_entropy_loss = 0
        cumulative_value_loss = 0

        # learning epochs
        for epoch in range(self.cfg.learning_epochs[uid]):
            kl_divergences = []

            # mini-batches loop
            for (
                sampled_observations,
                sampled_states,
                sampled_actions,
                sampled_log_prob,
                sampled_values,
                sampled_returns,
                sampled_advantages,
            ) in memory.sample(
                names=self._tensors_names, batch_size=len(memory), mini_batches=self.cfg.mini_batches[uid]
            ):

                with torch.autocast(device_type=self._device_type, enabled=self.cfg.mixed_precision):
                    inputs = {
                        "observations": self._observation_preprocessor[uid](sampled_observations, train=not epoch),
                        "states": self._state_preprocessor[uid](sampled_states, train=not epoch),
                    }

                    _, outputs = policy.act({**inputs, "taken_actions": sampled_actions}, role="policy")
                    next_log_prob = outputs["log_prob"]

                    # compute approximate KL divergence
                    with torch.no_grad():
                        ratio = next_log_prob - sampled_log_prob
                        kl_divergence = ((torch.exp(ratio) - 1) - ratio).mean()
                        kl_divergences.append(kl_divergence)

                    # early stopping with KL divergence
                    if self.cfg.kl_threshold[uid] and kl_divergence > self.cfg.kl_threshold[uid]:
                        break

                    # compute entropy loss
                    if self.cfg.entropy_loss_scale[uid]:
                        entropy_loss = -self.cfg.entropy_loss_scale[uid] * policy.get_entropy(role="policy").mean()
                    else:
                        entropy_loss = 0

                    # compute policy loss
                    ratio = torch.exp(next_log_prob - sampled_log_prob)
                    surrogate = sampled_advantages * ratio
                    surrogate_clipped = sampled_advantages * torch.clip(
                        ratio, 1.0 - self.cfg.ratio_clip[uid], 1.0 + self.cfg.ratio_clip[uid]
                    )

                    policy_loss = -torch.min(surrogate, surrogate_clipped).mean()

                    # compute value loss
                    predicted_values, _ = value.act(inputs, role="value")

                    if self.cfg.value_clip[uid] > 0:
                        predicted_values = sampled_values + torch.clip(
                            predicted_values - sampled_values,
                            min=-self.cfg.value_clip[uid],
                            max=self.cfg.value_clip[uid],
                        )
                    value_loss = self.cfg.value_loss_scale[uid] * (
                        F.huber_loss(predicted_values, sampled_returns, delta=self.cfg.huber_delta[uid])
                        if self.cfg.value_loss_type[uid] == "huber"
                        else F.mse_loss(sampled_returns, predicted_values)
                    )

                # optimization step
                self.optimizers[uid].zero_grad()
                self.scaler.scale(policy_loss + entropy_loss + value_loss).backward()

                if config.torch.is_distributed:
                    policy.reduce_parameters()
                    if policy is not value:
                        value.reduce_parameters()

                if self.cfg.grad_norm_clip[uid] > 0:
                    self.scaler.unscale_(self.optimizers[uid])
                    if policy is value:
                        nn.utils.clip_grad_norm_(policy.parameters(), self.cfg.grad_norm_clip[uid])
                    else:
                        nn.utils.clip_grad_norm_(
                            itertools.chain(policy.parameters(), value.parameters()), self.cfg.grad_norm_clip[uid]
                        )

                self.scaler.step(self.optimizers[uid])
                self.scaler.update()

                # update cumulative losses
                cumulative_policy_loss += policy_loss.item()
                cumulative_value_loss += value_loss.item()
                if self.cfg.entropy_loss_scale[uid]:
                    cumulative_entropy_loss += entropy_loss.item()

            # update learning rate
            if self.schedulers[uid]:
                if isinstance(self.schedulers[uid], KLAdaptiveLR):
                    kl = torch.tensor(kl_divergences, device=self.device).mean()
                    # reduce (collect from all workers/processes) KL in distributed runs
                    if config.torch.is_distributed:
                        torch.distributed.all_reduce(kl, op=torch.distributed.ReduceOp.SUM)
                        kl /= config.torch.world_size
                    self.schedulers[uid].step(kl.item())
                else:
                    self.schedulers[uid].step()

        # record data
        self.track_data(
            f"Loss / Policy loss ({uid})",
            cumulative_policy_loss / (self.cfg.learning_epochs[uid] * self.cfg.mini_batches[uid]),
        )
        self.track_data(
            f"Loss / Value loss ({uid})",
            cumulative_value_loss / (self.cfg.learning_epochs[uid] * self.cfg.mini_batches[uid]),
        )
        if self.cfg.entropy_loss_scale[uid]:
            self.track_data(
                f"Loss / Entropy loss ({uid})",
                cumulative_entropy_loss / (self.cfg.learning_epochs[uid] * self.cfg.mini_batches[uid]),
            )

        self.track_data(f"Policy / Standard deviation ({uid})", policy.distribution(role="policy").stddev.mean().item())

        if self.schedulers[uid]:
            self.track_data(f"Learning / Learning rate ({uid})", self.schedulers[uid].get_last_lr()[0])

    def _update_shared(self) -> None:
        """Algorithm's main update step (if the policy and/or the value model is shared by all the agents).

        The policies are updated first and then the value models, each one with its own optimizer.
        """
        # compute returns and advantages
        # (a shared value model computes them once, from the team reward, for all the agents)
        for uid, team in self._value_agents.items():
            value = self.values[uid]
            memory = self.memories[uid]

            with torch.no_grad(), torch.autocast(device_type=self._device_type, enabled=self.cfg.mixed_precision):
                inputs = {
                    "observations": self._observation_preprocessor[uid](self._current_next_observations[uid]),
                    "states": self._state_preprocessor[uid](self._current_next_states[uid]),
                }
                value.enable_training_mode(False)
                last_values, _ = value.act(inputs, role="value")
                value.enable_training_mode(True)
                last_values = self._value_preprocessor[uid](last_values, inverse=True)

            # team reward (mean of the agents' rewards) and episode end (each agent has either terminated or truncated).
            # The team episode is terminated if all the agents have terminated, and truncated if it ended otherwise.
            # In the latter case, only the truncated agents' rewards include the time-limit bootstrapping
            # (the terminated agents have no future rewards)
            team_memories = [self.memories[team_uid] for team_uid in team]
            rewards = torch.stack([m.get_tensor_by_name("rewards") for m in team_memories]).mean(dim=0)
            terminated = torch.stack([m.get_tensor_by_name("terminated") for m in team_memories]).all(dim=0)
            ended = torch.stack(
                [m.get_tensor_by_name("terminated") | m.get_tensor_by_name("truncated") for m in team_memories]
            ).all(dim=0)
            truncated = ended & ~terminated

            values = memory.get_tensor_by_name("values")
            returns, advantages = compute_gae(
                rewards=rewards,
                terminated=terminated,
                truncated=truncated,
                values=values,
                last_values=last_values,
                discount_factor=self.cfg.discount_factor[uid],
                lambda_coefficient=self.cfg.gae_lambda[uid],
                time_limit_bootstrap=self.cfg.time_limit_bootstrap[uid],
            )

            values = self._value_preprocessor[uid](values, train=True)
            returns = self._value_preprocessor[uid](returns, train=True)
            for team_memory in team_memories:
                team_memory.set_tensor_by_name("values", values)
                team_memory.set_tensor_by_name("returns", returns)
                team_memory.set_tensor_by_name("advantages", advantages)

        # policy updates (a shared policy is updated once)
        kl_divergences = {}
        for uid, team in self._policy_agents.items():
            kl_divergences.update(dict.fromkeys(team, self._update_policy(uid)))

        # value updates (a shared value model is updated once)
        for uid, team in self._value_agents.items():
            # KL divergence of each learning epoch, averaged over the policies of the team
            team_kl_divergences = [kl_divergences[team_uid] for team_uid in team]
            self._update_value(uid, kl_divergences=[sum(kl) / len(kl) for kl in zip(*team_kl_divergences)])

    def _sample_policy_batches(self, uid: str) -> list[list[Tensor | None]]:
        """Sample the mini-batches to update the policy owned by the agent.

        :param uid: Agent ID.

        :return: Mini-batches. Each one contains the samples of all the agents that share the policy (if shared).
        """
        batches = [
            self.memories[team_uid].sample(
                names=self._policy_tensors_names,
                batch_size=len(self.memories[team_uid]),
                mini_batches=self.cfg.mini_batches[team_uid],
            )
            for team_uid in self._policy_agents[uid]
        ]
        return [
            [None if tensors[0] is None else torch.cat(tensors) for tensors in zip(*agent_batches)]
            for agent_batches in zip(*batches)
        ]

    def _update_policy(self, uid: str) -> list[float]:
        """Update the policy owned by the agent (the first agent for a shared policy).

        A shared policy is updated on the pooled transitions of all the agents.

        :param uid: Agent ID.

        :return: Mean KL divergence (between the policy before and after the update) of each learning epoch.
        """
        policy = self.policies[uid]

        cumulative_policy_loss = 0
        cumulative_entropy_loss = 0
        epoch_kl_divergences = []

        # learning epochs
        for epoch in range(self.cfg.learning_epochs[uid]):
            kl_divergences = []

            # mini-batches loop
            for (
                sampled_observations,
                sampled_states,
                sampled_actions,
                sampled_log_prob,
                sampled_advantages,
            ) in self._sample_policy_batches(uid):

                with torch.autocast(device_type=self._device_type, enabled=self.cfg.mixed_precision):
                    inputs = {
                        "observations": self._observation_preprocessor[uid](sampled_observations, train=not epoch),
                        "states": self._state_preprocessor[uid](sampled_states),
                    }

                    _, outputs = policy.act({**inputs, "taken_actions": sampled_actions}, role="policy")
                    next_log_prob = outputs["log_prob"]

                    # compute approximate KL divergence
                    with torch.no_grad():
                        ratio = next_log_prob - sampled_log_prob
                        kl_divergence = ((torch.exp(ratio) - 1) - ratio).mean()
                        kl_divergences.append(kl_divergence)

                    # early stopping with KL divergence
                    if self.cfg.kl_threshold[uid] and kl_divergence > self.cfg.kl_threshold[uid]:
                        break

                    # compute entropy loss
                    if self.cfg.entropy_loss_scale[uid]:
                        entropy_loss = -self.cfg.entropy_loss_scale[uid] * policy.get_entropy(role="policy").mean()
                    else:
                        entropy_loss = 0

                    # compute policy loss
                    ratio = torch.exp(next_log_prob - sampled_log_prob)
                    surrogate = sampled_advantages * ratio
                    surrogate_clipped = sampled_advantages * torch.clip(
                        ratio, 1.0 - self.cfg.ratio_clip[uid], 1.0 + self.cfg.ratio_clip[uid]
                    )

                    policy_loss = -torch.min(surrogate, surrogate_clipped).mean()

                # optimization step
                self.policy_optimizers[uid].zero_grad()
                self.scaler.scale(policy_loss + entropy_loss).backward()

                if config.torch.is_distributed:
                    policy.reduce_parameters()

                if self.cfg.grad_norm_clip[uid] > 0:
                    self.scaler.unscale_(self.policy_optimizers[uid])
                    nn.utils.clip_grad_norm_(policy.parameters(), self.cfg.grad_norm_clip[uid])

                self.scaler.step(self.policy_optimizers[uid])
                self.scaler.update()

                # update cumulative losses
                cumulative_policy_loss += policy_loss.item()
                if self.cfg.entropy_loss_scale[uid]:
                    cumulative_entropy_loss += entropy_loss.item()

            # compute the epoch's KL divergence (also used by the value's learning rate scheduler)
            kl = torch.tensor(kl_divergences, device=self.device).mean()
            # reduce (collect from all workers/processes) KL in distributed runs
            if config.torch.is_distributed:
                torch.distributed.all_reduce(kl, op=torch.distributed.ReduceOp.SUM)
                kl /= config.torch.world_size
            epoch_kl_divergences.append(kl.item())

            # update learning rate
            if self.policy_schedulers[uid]:
                if isinstance(self.policy_schedulers[uid], KLAdaptiveLR):
                    self.policy_schedulers[uid].step(epoch_kl_divergences[-1])
                else:
                    self.policy_schedulers[uid].step()

        # record data (the agent ID is omitted for a shared policy)
        suffix = "" if self._shared_policy else f" ({uid})"
        self.track_data(
            f"Loss / Policy loss{suffix}",
            cumulative_policy_loss / (self.cfg.learning_epochs[uid] * self.cfg.mini_batches[uid]),
        )
        if self.cfg.entropy_loss_scale[uid]:
            self.track_data(
                f"Loss / Entropy loss{suffix}",
                cumulative_entropy_loss / (self.cfg.learning_epochs[uid] * self.cfg.mini_batches[uid]),
            )

        self.track_data(f"Policy / Standard deviation{suffix}", policy.distribution(role="policy").stddev.mean().item())

        if self.policy_schedulers[uid]:
            self.track_data(f"Learning / Policy learning rate{suffix}", self.policy_schedulers[uid].get_last_lr()[0])

        return epoch_kl_divergences

    def _update_value(self, uid: str, *, kl_divergences: list[float]) -> None:
        """Update the value model owned by the agent (the first agent for a shared value model).

        :param uid: Agent ID.
        :param kl_divergences: Policy KL divergence of each learning epoch (used by a KL adaptive scheduler).
        """
        value = self.values[uid]
        memory = self.memories[uid]

        cumulative_value_loss = 0

        # learning epochs
        for epoch in range(self.cfg.learning_epochs[uid]):

            # mini-batches loop
            for sampled_observations, sampled_states, sampled_values, sampled_returns in memory.sample(
                names=self._value_tensors_names, batch_size=len(memory), mini_batches=self.cfg.mini_batches[uid]
            ):

                with torch.autocast(device_type=self._device_type, enabled=self.cfg.mixed_precision):
                    inputs = {
                        "observations": self._observation_preprocessor[uid](sampled_observations),
                        "states": self._state_preprocessor[uid](sampled_states, train=not epoch),
                    }

                    # compute value loss
                    predicted_values, _ = value.act(inputs, role="value")

                    if self.cfg.value_clip[uid] > 0:
                        predicted_values = sampled_values + torch.clip(
                            predicted_values - sampled_values,
                            min=-self.cfg.value_clip[uid],
                            max=self.cfg.value_clip[uid],
                        )
                    value_loss = self.cfg.value_loss_scale[uid] * (
                        F.huber_loss(predicted_values, sampled_returns, delta=self.cfg.huber_delta[uid])
                        if self.cfg.value_loss_type[uid] == "huber"
                        else F.mse_loss(sampled_returns, predicted_values)
                    )

                # optimization step
                self.value_optimizers[uid].zero_grad()
                self.scaler.scale(value_loss).backward()

                if config.torch.is_distributed:
                    value.reduce_parameters()

                if self.cfg.grad_norm_clip[uid] > 0:
                    self.scaler.unscale_(self.value_optimizers[uid])
                    nn.utils.clip_grad_norm_(value.parameters(), self.cfg.grad_norm_clip[uid])

                self.scaler.step(self.value_optimizers[uid])
                self.scaler.update()

                # update cumulative losses
                cumulative_value_loss += value_loss.item()

            # update learning rate
            if self.value_schedulers[uid]:
                if isinstance(self.value_schedulers[uid], KLAdaptiveLR):
                    self.value_schedulers[uid].step(kl_divergences[epoch])
                else:
                    self.value_schedulers[uid].step()

        # record data (the agent ID is omitted for a shared value model)
        suffix = "" if self._shared_value else f" ({uid})"
        self.track_data(
            f"Loss / Value loss{suffix}",
            cumulative_value_loss / (self.cfg.learning_epochs[uid] * self.cfg.mini_batches[uid]),
        )

        if self.value_schedulers[uid]:
            self.track_data(f"Learning / Value learning rate{suffix}", self.value_schedulers[uid].get_last_lr()[0])

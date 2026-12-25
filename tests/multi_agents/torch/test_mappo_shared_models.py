import pytest

import copy
import gymnasium

import torch
import torch.nn as nn

from skrl.memories.torch import RandomMemory
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.multi_agents.torch.mappo import MAPPO
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.resources.schedulers.torch import KLAdaptiveLR


ROLLOUTS = 8
NUM_ENVS = 4
AGENTS = ["agent_0", "agent_1", "agent_2"]
OBSERVATION_SPACE = gymnasium.spaces.Box(low=-1, high=1, shape=(3,))
STATE_SPACE = gymnasium.spaces.Box(low=-1, high=1, shape=(5,))
ACTION_SPACE = gymnasium.spaces.Box(low=-1, high=1, shape=(2,))

SHARING = pytest.mark.parametrize("shared_policy, shared_value", [(True, False), (False, True), (True, True)])


class _Policy(GaussianMixin, Model):
    def __init__(self):
        Model.__init__(
            self,
            observation_space=OBSERVATION_SPACE,
            state_space=STATE_SPACE,
            action_space=ACTION_SPACE,
            device="cpu",
        )
        GaussianMixin.__init__(self)
        self.net = nn.Linear(self.num_observations, self.num_actions)
        self.log_std = nn.Parameter(torch.zeros(self.num_actions))

    def compute(self, inputs, role):
        return self.net(inputs["observations"]), {"log_std": self.log_std}


class _Value(DeterministicMixin, Model):
    def __init__(self):
        Model.__init__(
            self,
            observation_space=OBSERVATION_SPACE,
            state_space=STATE_SPACE,
            action_space=ACTION_SPACE,
            device="cpu",
        )
        DeterministicMixin.__init__(self)
        self.net = nn.Linear(self.num_states, 1)

    def compute(self, inputs, role):
        return self.net(inputs["states"]), {}


def _create_models(shared_policy, shared_value):
    policies = [_Policy()] * len(AGENTS) if shared_policy else [_Policy() for _ in AGENTS]
    values = [_Value()] * len(AGENTS) if shared_value else [_Value() for _ in AGENTS]
    return {uid: {"policy": policy, "value": value} for uid, policy, value in zip(AGENTS, policies, values)}


def _create_agent(models, cfg={}, **spaces):
    agent = MAPPO(
        possible_agents=AGENTS,
        models=models,
        memories={uid: RandomMemory(memory_size=ROLLOUTS, num_envs=NUM_ENVS, device="cpu") for uid in AGENTS},
        cfg={
            "rollouts": ROLLOUTS,
            "learning_epochs": 2,
            "mini_batches": 1,
            "learning_rate": (1e-2, 2e-2),
            **cfg,
            "experiment": {"write_interval": 0, "checkpoint_interval": 0},
        },
        observation_spaces=spaces.get("observation_spaces", {uid: OBSERVATION_SPACE for uid in AGENTS}),
        state_spaces=spaces.get("state_spaces", {uid: STATE_SPACE for uid in AGENTS}),
        action_spaces=spaces.get("action_spaces", {uid: ACTION_SPACE for uid in AGENTS}),
        device="cpu",
    )
    agent.init()
    agent.enable_training_mode(True)
    return agent


def _train(agent):
    """Collect a rollout (common state, and different observations and rewards for each agent) and update the agent."""
    generator = torch.Generator().manual_seed(0)
    state = torch.randn(NUM_ENVS, 5, generator=generator)
    observations = {uid: torch.randn(NUM_ENVS, 3, generator=generator) for uid in AGENTS}
    for timestep in range(ROLLOUTS):
        states = {uid: state for uid in AGENTS}
        next_state = torch.randn(NUM_ENVS, 5, generator=generator)
        next_observations = {uid: torch.randn(NUM_ENVS, 3, generator=generator) for uid in AGENTS}
        terminated = torch.rand(NUM_ENVS, 1, generator=generator) < 0.1
        with torch.no_grad():
            actions, _ = agent.act(observations, states, timestep=timestep, timesteps=ROLLOUTS)
            agent.record_transition(
                observations=observations,
                states=states,
                actions=actions,
                rewards={uid: i + torch.randn(NUM_ENVS, 1, generator=generator) for i, uid in enumerate(AGENTS)},
                next_observations=next_observations,
                next_states={uid: next_state for uid in AGENTS},
                final_observations=next_observations,
                final_states={uid: next_state for uid in AGENTS},
                terminated={uid: terminated for uid in AGENTS},
                truncated={uid: torch.zeros_like(terminated) for uid in AGENTS},
                infos={},
                timestep=timestep,
                timesteps=ROLLOUTS,
            )
        agent.post_interaction(timestep=timestep, timesteps=ROLLOUTS)
        observations, state = next_observations, next_state


def _tensors(agent, uid, *names):
    return [agent.memories[uid].get_tensor_by_name(name).flatten(0, 1) for name in names]


def _assert_parameters(model, expected):
    for parameter, expected_parameter in zip(model.parameters(), expected.parameters(), strict=True):
        torch.testing.assert_close(parameter, expected_parameter, rtol=0, atol=1e-5)


@SHARING
def test_update(shared_policy, shared_value):
    """Compare the update with a reference implementation (written from scratch)."""
    models = _create_models(shared_policy, shared_value)
    references = copy.deepcopy(models)  # (keeps the shared instances)
    agent = _create_agent(models, {"value_clip": 0, "value_loss_scale": 0.5, "entropy_loss_scale": 0.1})
    _train(agent)

    # returns and advantages
    # (rewards and values are not overwritten by the update, since there is no value preprocessor)
    rewards = {uid: agent.memories[uid].get_tensor_by_name("rewards") for uid in AGENTS}
    if shared_value:
        rewards = {uid: sum(rewards.values()) / len(AGENTS) for uid in AGENTS}
    returns, advantages = {}, {}
    for uid in AGENTS:
        memory = agent.memories[uid]
        not_done = ~memory.get_tensor_by_name("terminated")
        with torch.no_grad():
            last_values = references[uid]["value"].net(agent._current_next_states[uid])
        values = torch.cat([memory.get_tensor_by_name("values"), last_values.unsqueeze(0)])
        deltas = rewards[uid] + 0.99 * not_done * values[1:] - values[:-1]
        advantage = torch.zeros(ROLLOUTS + 1, NUM_ENVS, 1)
        for i in reversed(range(ROLLOUTS)):
            advantage[i] = deltas[i] + 0.99 * 0.95 * not_done[i] * advantage[i + 1]
        advantage = advantage[:-1]
        returns[uid] = (advantage + values[:-1]).view(-1, 1)
        advantages[uid] = ((advantage - advantage.mean()) / advantage.std()).view(-1, 1)

    # policies (shared: a single optimization step on the transitions of all the agents)
    for team in [AGENTS] if shared_policy else [[uid] for uid in AGENTS]:
        policy = references[team[0]]["policy"]
        optimizer = torch.optim.Adam(policy.parameters(), lr=1e-2)
        data = [_tensors(agent, uid, "observations", "actions", "log_prob") for uid in team]
        observations, actions, log_prob = [torch.cat(tensors) for tensors in zip(*data)]
        advantage = torch.cat([advantages[uid] for uid in team])
        for _ in range(2):
            distribution = torch.distributions.Normal(policy.net(observations), policy.log_std.exp())
            ratio = (distribution.log_prob(actions).sum(dim=-1, keepdim=True) - log_prob).exp()
            loss = -torch.min(advantage * ratio, advantage * ratio.clip(0.8, 1.2)).mean()
            optimizer.zero_grad()
            (loss - 0.1 * distribution.entropy().sum(dim=-1).mean()).backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()

    # values (shared: a single optimization step on the team's returns)
    for uid in AGENTS[:1] if shared_value else AGENTS:
        value = references[uid]["value"]
        optimizer = torch.optim.Adam(value.parameters(), lr=2e-2)
        (states,) = _tensors(agent, uid, "states")
        for _ in range(2):
            loss = 0.5 * (value.net(states) - returns[uid]).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(value.parameters(), 0.5)
            optimizer.step()

    for uid in AGENTS:
        _assert_parameters(agent.policies[uid], references[uid]["policy"])
        _assert_parameters(agent.values[uid], references[uid]["value"])


@SHARING
@pytest.mark.parametrize("scheduler", [None, KLAdaptiveLR, torch.optim.lr_scheduler.ConstantLR])
def test_shared_instances(tmp_path, shared_policy, shared_value, scheduler):
    """Check that the agents share the optimizers, schedulers and preprocessors only for the shared models."""
    cfg = {
        "mini_batches": 2,
        "learning_rate_scheduler": scheduler,
        "observation_preprocessor": RunningStandardScaler,
        "observation_preprocessor_kwargs": {"size": OBSERVATION_SPACE, "device": "cpu"},
        "state_preprocessor": RunningStandardScaler,
        "state_preprocessor_kwargs": {"size": STATE_SPACE, "device": "cpu"},
        "value_preprocessor": RunningStandardScaler,
        "value_preprocessor_kwargs": {"size": 1, "device": "cpu"},
    }
    agent = _create_agent(_create_models(shared_policy, shared_value), cfg)
    policy_instances = [agent.policy_optimizers, agent._observation_preprocessor]
    value_instances = [agent.value_optimizers, agent._value_preprocessor]
    assert len({id(agent._state_preprocessor[uid]) for uid in AGENTS}) == 1
    if scheduler is not None:
        policy_instances.append(agent.policy_schedulers)
        value_instances.append(agent.value_schedulers)
    for shared, instances in [(shared_policy, policy_instances), (shared_value, value_instances)]:
        for instance in instances:
            assert len({id(instance[uid]) for uid in AGENTS}) == (1 if shared else len(AGENTS))

    _train(agent)
    # - a shared policy's observation preprocessor is trained on the observations of all the agents
    count = ROLLOUTS * NUM_ENVS * (len(AGENTS) if shared_policy else 1)
    for uid in AGENTS:
        assert agent._observation_preprocessor[uid].current_count.item() == 1 + count
    # - tracked data
    assert ("Loss / Policy loss" in agent.tracking_data) == shared_policy
    assert ("Loss / Policy loss (agent_0)" in agent.tracking_data) != shared_policy
    assert ("Loss / Value loss" in agent.tracking_data) == shared_value
    assert ("Loss / Value loss (agent_0)" in agent.tracking_data) != shared_value

    # checkpoint
    path = str(tmp_path / "agent.pt")
    agent.save(path)
    other_agent = _create_agent(_create_models(shared_policy, shared_value), cfg)
    other_agent.load(path)
    for uid in AGENTS:
        assert "optimizer" not in agent.checkpoint_modules[uid]
        _assert_parameters(other_agent.policies[uid], agent.policies[uid])
        _assert_parameters(other_agent.values[uid], agent.values[uid])
        assert other_agent.policy_optimizers[uid].state_dict()["state"]
        assert other_agent.value_optimizers[uid].state_dict()["state"]


def test_kl_early_stopping():
    agent = _create_agent(_create_models(True, True), {"mini_batches": 4, "kl_threshold": 1e-6})
    _train(agent)
    # the policy is updated only with the first mini-batch, while the value is updated with all of them
    for optimizer, steps in [(agent.policy_optimizers["agent_0"], 1), (agent.value_optimizers["agent_0"], 2 * 4)]:
        assert all(state["step"].item() == steps for state in optimizer.state.values())


def test_specific_models():
    """Check that the policy and value of each agent keep being updated jointly if no model is shared."""
    agent = _create_agent(_create_models(False, False))
    _train(agent)
    assert set(agent.optimizers) == set(AGENTS)
    for uid in AGENTS:
        assert "optimizer" in agent.checkpoint_modules[uid]
        assert f"Loss / Policy loss ({uid})" in agent.tracking_data


@pytest.mark.parametrize("role", ["policy", "value"])
def test_partially_shared_model(role):
    models = _create_models(False, False)
    models["agent_1"][role] = models["agent_0"][role]
    with pytest.raises(ValueError, match=f"Model '{role}' must be either the same instance"):
        _create_agent(models)


def test_same_policy_and_value():
    model = _Policy()
    with pytest.raises(ValueError, match="must be different models"):
        _create_agent({uid: {"policy": model, "value": model} for uid in AGENTS})


@pytest.mark.parametrize(
    "name, shared_policy, shared_value",
    [
        ("observation_spaces", True, False),
        ("action_spaces", True, False),
        ("state_spaces", True, False),
        ("state_spaces", False, True),
    ],
)
def test_different_spaces(name, shared_policy, shared_value):
    space = {"observation_spaces": OBSERVATION_SPACE, "action_spaces": ACTION_SPACE, "state_spaces": STATE_SPACE}[name]
    spaces = {uid: space for uid in AGENTS}
    spaces["agent_2"] = gymnasium.spaces.Box(low=-1, high=1, shape=(7,))
    with pytest.raises(ValueError, match="spaces must be equal"):
        _create_agent(_create_models(shared_policy, shared_value), **{name: spaces})
    # the spaces can be different if they are not related to a shared model
    _create_agent(_create_models(False, name != "state_spaces"), **{name: spaces})


@pytest.mark.parametrize(
    "name, value, other_value, shared_policy",
    [
        ("ratio_clip", 0.2, 0.1, True),
        ("learning_rate", (1e-3, 1e-3), (1e-4, 1e-3), True),
        ("discount_factor", 0.99, 0.9, False),
        ("learning_rate", (1e-3, 1e-3), (1e-3, 1e-4), False),
    ],
)
def test_different_settings(name, value, other_value, shared_policy):
    cfg = {name: {"agent_0": value, "agent_1": value, "agent_2": other_value}}
    with pytest.raises(ValueError, match="must have the same value for all the agents"):
        _create_agent(_create_models(shared_policy, not shared_policy), cfg)
    # only the settings related to the shared model must be equal
    _create_agent(_create_models(not shared_policy, shared_policy), cfg)


@pytest.mark.parametrize(
    "terminated, truncated, bootstrapped, ended",
    [
        # all the agents end at the same time
        ([1, 1, 1], [0, 0, 0], [0, 0, 0], True),
        ([0, 0, 0], [1, 1, 1], [1, 1, 1], True),
        # some agents terminate and the others truncate
        ([1, 0, 0], [0, 1, 1], [0, 1, 1], True),
        # the episode continues for some agents
        ([1, 0, 0], [0, 0, 0], [0, 0, 0], False),
        ([0, 0, 0], [1, 1, 0], [0, 0, 0], False),
    ],
)
def test_shared_value_episode_end(terminated, truncated, bootstrapped, ended):
    """Check the returns (with constant values and rewards) when the agents end their episodes at the first step."""
    models = _create_models(True, True)
    value = models["agent_0"]["value"]
    nn.init.zeros_(value.net.weight)
    nn.init.constant_(value.net.bias, 2.0)
    cfg = {"time_limit_bootstrap": True, "discount_factor": 0.5, "gae_lambda": 1.0}
    agent = _create_agent(models, cfg)
    observations = {uid: torch.zeros(NUM_ENVS, 3) for uid in AGENTS}
    states = {uid: torch.zeros(NUM_ENVS, 5) for uid in AGENTS}
    returns = {}
    agent._update_value = lambda uid, **kwargs: returns.update(
        {uid: agent.memories[uid].get_tensor_by_name("returns").clone() for uid in AGENTS}
    )
    for timestep in range(ROLLOUTS):
        flags = [
            {uid: torch.full((NUM_ENVS, 1), bool(flag) and not timestep) for uid, flag in zip(AGENTS, values)}
            for values in (terminated, truncated)
        ]
        with torch.no_grad():
            actions, _ = agent.act(observations, states, timestep=timestep, timesteps=ROLLOUTS)
            agent.record_transition(
                observations=observations,
                states=states,
                actions=actions,
                rewards={uid: torch.ones(NUM_ENVS, 1) for uid in AGENTS},
                next_observations=observations,
                next_states=states,
                final_observations=observations,
                final_states=states,
                terminated=flags[0],
                truncated=flags[1],
                infos={},
                timestep=timestep,
                timesteps=ROLLOUTS,
            )
        agent.post_interaction(timestep=timestep, timesteps=ROLLOUTS)
    second_return = returns["agent_0"][1, 0, 0].item()
    expected = 1 + (0.5 * 2 * sum(bootstrapped) / len(AGENTS) if ended else 0.5 * second_return)
    for uid in AGENTS:
        torch.testing.assert_close(returns[uid][0], torch.full((NUM_ENVS, 1), expected))


def test_value_scheduler_kl_divergence():
    """Check that a shared value model's scheduler gets the KL divergence averaged over the agents' policies."""
    agent = _create_agent(_create_models(False, True))
    received = {}
    agent._update_policy = lambda uid: [1.0 + AGENTS.index(uid), 10.0 * AGENTS.index(uid)]
    agent._update_value = lambda uid, *, kl_divergences: received.update({uid: kl_divergences})
    _train(agent)
    assert received == {"agent_0": [2.0, 10.0]}


def test_shared_policy_preprocessed_states():
    """Check that a shared policy that uses the states gets the same inputs when acting and when being updated."""
    models = _create_models(True, False)
    policy = models["agent_0"]["policy"]
    policy.net = nn.Linear(policy.num_states, policy.num_actions)
    policy.compute = lambda inputs, role: (policy.net(inputs["states"]), {"log_std": policy.log_std})
    cfg = {
        "learning_rate": 0.0,
        "state_preprocessor": RunningStandardScaler,
        "state_preprocessor_kwargs": {"size": STATE_SPACE, "device": "cpu"},
    }
    agent = _create_agent(models, cfg)
    update_policy = agent._update_policy
    kl_divergences = []
    agent._update_policy = lambda uid: kl_divergences.append(update_policy(uid)) or kl_divergences[-1]
    for _ in range(3):
        _train(agent)
    assert max(sum(kl_divergences, [])) < 1e-6


def test_shared_value_without_states(monkeypatch):
    messages = []
    monkeypatch.setattr("skrl.multi_agents.torch.mappo.mappo.logger.warning", messages.append)
    _create_agent(_create_models(False, True), state_spaces={uid: None for uid in AGENTS})
    assert len(messages) == 1 and "there is no state space" in messages[0]


def test_model_defined_for_some_agents():
    models = _create_models(False, False)
    del models["agent_2"]["value"]
    with pytest.raises(ValueError, match="is not defined for the agents"):
        _create_agent(models)

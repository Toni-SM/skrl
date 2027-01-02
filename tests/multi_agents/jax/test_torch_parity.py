"""Check that the JAX multi-agents compute the same updates as the PyTorch ones (same parameters and transitions)."""

import pytest

import importlib
import gymnasium

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

import skrl.models.jax as jax_models
from skrl.memories.jax import RandomMemory as JaxMemory
from skrl.resources.preprocessors.jax import RunningStandardScaler as JaxScaler
from skrl.resources.schedulers.jax import KLAdaptiveLR as JaxScheduler


torch = pytest.importorskip("torch")

import skrl.models.torch as torch_models  # noqa: E402
from skrl.memories.torch import RandomMemory as TorchMemory  # noqa: E402
from skrl.resources.preprocessors.torch import RunningStandardScaler as TorchScaler  # noqa: E402
from skrl.resources.schedulers.torch import KLAdaptiveLR as TorchScheduler  # noqa: E402


MEMORY_SIZE = 8
NUM_ENVS = 4
AGENTS = ["agent_0", "agent_1", "agent_2"]
ON_POLICY = ["happo", "haa2c"]


def _box(size):
    return gymnasium.spaces.Box(low=-1, high=1, shape=(size,))


OBSERVATION_SPACES = {uid: _box(2 + i) for i, uid in enumerate(AGENTS)}
STATE_SPACES = {uid: _box(4) for uid in AGENTS}
ACTION_SPACES = {uid: _box(1 + i) for i, uid in enumerate(AGENTS)}
DISCRETE_ACTION_SPACES = {uid: gymnasium.spaces.Discrete(2 + i) for i, uid in enumerate(AGENTS)}


def _features(inputs, key, concatenate):
    if key == "states" and "taken_actions" in inputs:
        return concatenate([inputs["states"], inputs["taken_actions"]])
    return inputs[key]


def _create_torch_model(spaces, *, key, input_size, output_size, kind):
    mixin = torch_models.GaussianMixin if kind == "gaussian" else torch_models.DeterministicMixin

    class _Model(mixin, torch_models.Model):
        def __init__(self):
            torch_models.Model.__init__(self, **spaces, device="cpu")
            mixin.__init__(self)
            self.hidden = torch.nn.Linear(input_size, 8)
            self.out = torch.nn.Linear(8, output_size)
            if kind == "gaussian":
                self.log_std = torch.nn.Parameter(torch.zeros(output_size))

        def compute(self, inputs, role):
            x = self.out(torch.tanh(self.hidden(_features(inputs, key, lambda x: torch.cat(x, dim=-1)))))
            return x, {"log_std": self.log_std} if kind == "gaussian" else {}

        def act(self, inputs, *, role=""):
            actions, outputs = super().act(inputs, role=role)
            # deterministic replacement of a stochastic policy, since the frameworks sample different values
            if kind == "pseudo-stochastic":
                actions = torch.tanh(actions)
                outputs["log_prob"] = -(actions**2).sum(dim=-1, keepdim=True)
            return actions, outputs

    return _Model()


def _create_jax_model(spaces, torch_model, *, key, input_size, output_size, kind):
    mixin = jax_models.GaussianMixin if kind == "gaussian" else jax_models.DeterministicMixin

    class _Model(mixin, jax_models.Model):
        def __init__(self, observation_space, state_space, action_space, device=None, **kwargs):
            jax_models.Model.__init__(
                self,
                observation_space=observation_space,
                state_space=state_space,
                action_space=action_space,
                device=device,
                **kwargs,
            )
            mixin.__init__(self)

        @nn.compact
        def __call__(self, inputs, role):
            x = nn.Dense(8, name="hidden")(_features(inputs, key, lambda x: jnp.concatenate(x, axis=-1)))
            x = nn.Dense(output_size, name="out")(nn.tanh(x))
            if kind == "gaussian":
                return x, {"log_std": self.param("log_std", lambda _: jnp.zeros(output_size))}
            return x, {}

        def act(self, inputs, *, role="", params=None):
            actions, outputs = super().act(inputs, role=role, params=params)
            if kind == "pseudo-stochastic":
                actions = jnp.tanh(actions)
                outputs["log_prob"] = -(actions**2).sum(axis=-1, keepdims=True)
            return actions, outputs

    model = _Model(**spaces, device="cpu")
    model.init_state_dict(role="", inputs={key: jnp.zeros((1, input_size))})
    model.state_dict = model.state_dict.replace(params=jax.tree.map(jnp.asarray, _torch_params(torch_model)))
    return model


def _torch_params(model):
    """Get the PyTorch model's parameters with the structure of the JAX model's parameters."""
    data = {name: value.detach().numpy().copy() for name, value in model.state_dict().items()}
    params = {name: {"kernel": data[f"{name}.weight"].T, "bias": data[f"{name}.bias"]} for name in ["hidden", "out"]}
    if "log_std" in data:
        params["log_std"] = data["log_std"]
    return {"params": params}


def _create_models(name, shared):
    discrete = name == "had3qn"
    twin = name in ["hatd3", "matd3", "hasac"]
    policy_roles = {"had3qn": ["q_network", "target_q_network"]}.get(name, ["policy", "target_policy"])
    critic_roles = (
        ["critic_1", "critic_2", "target_critic_1", "target_critic_2"] if twin else ["critic", "target_critic"]
    )
    policy_kind = "deterministic"
    if name in ON_POLICY:
        policy_roles, critic_roles, policy_kind = ["policy"], ["value"], "gaussian"
    elif name == "hasac":
        policy_roles, policy_kind = ["policy"], "pseudo-stochastic"

    torch.manual_seed(3)
    models = {"torch": {uid: {} for uid in AGENTS}, "jax": {uid: {} for uid in AGENTS}}
    for i, uid in enumerate(AGENTS):
        spaces = {
            "observation_space": OBSERVATION_SPACES[uid],
            "state_space": STATE_SPACES[uid],
            "action_space": DISCRETE_ACTION_SPACES[uid] if discrete else ACTION_SPACES[uid],
        }
        for role in policy_roles:
            kwargs = {
                "key": "observations",
                "input_size": 2 + i,
                "output_size": 2 + i if discrete else 1 + i,
                "kind": policy_kind,
            }
            models["torch"][uid][role] = _create_torch_model(spaces, **kwargs)
            models["jax"][uid][role] = _create_jax_model(spaces, models["torch"][uid][role], **kwargs)
        for role in critic_roles:
            if shared and i:
                for framework in models:
                    models[framework][uid][role] = models[framework][AGENTS[0]][role]
                continue
            # joint action space: product (2 * 3 * 4) or concatenation (1 + 2 + 3) of the agents' action spaces
            critic_spaces = dict(spaces)
            if name not in ON_POLICY:
                critic_spaces["action_space"] = gymnasium.spaces.Discrete(24) if discrete else _box(6)
            kwargs = {
                "key": "states",
                "input_size": 4 if discrete or name in ON_POLICY else 4 + 6,
                "output_size": 24 if discrete else 1,
                "kind": "deterministic",
            }
            models["torch"][uid][role] = _create_torch_model(critic_spaces, **kwargs)
            models["jax"][uid][role] = _create_jax_model(critic_spaces, models["torch"][uid][role], **kwargs)
    return models


def _create_agent(framework, name, models):
    module = importlib.import_module(f"skrl.multi_agents.{framework}.{name}")
    scaler = JaxScaler if framework == "jax" else TorchScaler
    memory_class = JaxMemory if framework == "jax" else TorchMemory
    cfg = {
        "discount_factor": 0.9,
        "learning_rate": 1e-2,
        "observation_preprocessor": scaler,
        "observation_preprocessor_kwargs": {uid: {"size": OBSERVATION_SPACES[uid], "device": "cpu"} for uid in AGENTS},
        "state_preprocessor": scaler,
        "state_preprocessor_kwargs": {"size": STATE_SPACES[AGENTS[0]], "device": "cpu"},
        "experiment": {"write_interval": 0, "checkpoint_interval": 0},
    }
    if name in ON_POLICY:
        cfg.update(
            rollouts=MEMORY_SIZE,
            mini_batches=1,
            learning_epochs=3,
            entropy_loss_scale=0.01,
            value_preprocessor=scaler,
            value_preprocessor_kwargs={"size": 1, "device": "cpu"},
            learning_rate_scheduler=JaxScheduler if framework == "jax" else TorchScheduler,
            learning_rate_scheduler_kwargs={"kl_threshold": 1e-4},
            time_limit_bootstrap=True,
        )
    else:
        cfg.update(batch_size=16, polyak=0.1, gradient_steps=4)
    if name not in ["maddpg", "matd3"]:
        cfg["fixed_order"] = True
    if name != "had3qn":
        cfg["grad_norm_clip"] = 0.1
    if name in ["hatd3", "matd3"]:
        cfg["policy_delay"] = 2
    if name == "hasac":
        cfg.update(learn_entropy=True, initial_entropy_value=0.3)
    agent = getattr(module, name.upper())(
        possible_agents=AGENTS,
        models=models,
        memories={uid: memory_class(memory_size=MEMORY_SIZE, num_envs=NUM_ENVS, device="cpu") for uid in AGENTS},
        cfg=cfg,
        observation_spaces=OBSERVATION_SPACES,
        state_spaces=STATE_SPACES,
        action_spaces=DISCRETE_ACTION_SPACES if name == "had3qn" else ACTION_SPACES,
        device="cpu",
    )
    agent.init()
    agent.enable_training_mode(True)
    return agent


def _create_transitions(rng, discrete):
    def _sample(sizes):
        return {uid: rng.normal(size=(NUM_ENVS, size)).astype(np.float32) for uid, size in zip(AGENTS, sizes)}

    def _states():
        return dict.fromkeys(AGENTS, rng.normal(size=(NUM_ENVS, 4)).astype(np.float32))

    def _flags():  # different for each agent
        return {uid: rng.random((NUM_ENVS, 1)) < 0.4 for uid in AGENTS}

    transitions = []
    for _ in range(MEMORY_SIZE):
        actions = _sample([1, 2, 3])
        if discrete:
            actions = {uid: rng.integers(0, 2 + i, (NUM_ENVS, 1)) for i, uid in enumerate(AGENTS)}
        transitions.append(
            {
                "observations": _sample([2, 3, 4]),
                "states": _states(),
                "actions": actions,
                "rewards": _sample([1, 1, 1]),
                "next_observations": _sample([2, 3, 4]),
                "next_states": _states(),
                "final_observations": _sample([2, 3, 4]),
                "final_states": _states(),
                "terminated": _flags(),
                "truncated": _flags(),
            }
        )
    return transitions


def _record(agent, transitions, convert, *, on_policy):
    for timestep, transition in enumerate(transitions):
        data = {key: {uid: convert(x) for uid, x in values.items()} for key, values in transition.items()}
        if on_policy:
            agent.act(data["observations"], data["states"], timestep=timestep, timesteps=100)
            # use the same actions in both frameworks
            for uid in AGENTS:
                inputs = {
                    "observations": agent._observation_preprocessor[uid](data["observations"][uid]),
                    "states": agent._state_preprocessor[uid](data["states"][uid]),
                    "taken_actions": data["actions"][uid],
                }
                agent._current_log_prob[uid] = agent.policies[uid].act(inputs, role="policy")[1]["log_prob"]
        agent.record_transition(**data, infos={}, timestep=timestep, timesteps=100)


def _fix_sampling(agent, convert, seed, monkeypatch):
    """Sample the same transitions in both frameworks."""
    rng = np.random.default_rng(seed)
    memory = agent.memories[AGENTS[0]]
    indexes = []

    def _sample(names, *, batch_size, **kwargs):
        indexes.append(convert(rng.integers(0, MEMORY_SIZE * NUM_ENVS, batch_size)))
        return memory.sample_by_index(names, indexes=indexes[-1])

    monkeypatch.setattr(memory, "sample", _sample)
    monkeypatch.setattr(memory, "get_sampling_indexes", lambda: indexes[-1])


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("name", ["haa2c", "had3qn", "haddpg", "happo", "hasac", "hatd3", "maddpg", "matd3"])
def test_update(name, shared, monkeypatch):
    if name == "had3qn" and not shared:
        pytest.skip("HAD3QN only supports a shared critic")

    # the advantages are normalized by the biased standard deviation in JAX, and by the unbiased one in PyTorch
    std = torch.Tensor.std
    monkeypatch.setattr(torch.Tensor, "std", lambda x: std(x, unbiased=False))

    on_policy = name in ON_POLICY
    converters = {"torch": torch.tensor, "jax": jnp.asarray}
    models = _create_models(name, shared)
    initial_params = {(uid, role): _torch_params(m) for uid in AGENTS for role, m in models["torch"][uid].items()}
    agents = {framework: _create_agent(framework, name, models[framework]) for framework in models}

    rng = np.random.default_rng(0)
    for iteration in range(2):
        transitions = _create_transitions(rng, discrete=name == "had3qn")
        for framework, agent in agents.items():
            with torch.no_grad():
                _record(agent, transitions, converters[framework], on_policy=on_policy)
            if not on_policy:
                _fix_sampling(agent, converters[framework], iteration, monkeypatch)
            agent.update(timestep=iteration, timesteps=100)

    for uid in AGENTS:
        for role, torch_model in models["torch"][uid].items():
            expected = _torch_params(torch_model)
            params = jax.tree.map(np.asarray, dict(models["jax"][uid][role].state_dict.params))
            assert jax.tree.structure(params) == jax.tree.structure(expected)
            jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, atol=2e-5), params, expected)
            # the parameters have been updated well beyond the tolerance
            changes = jax.tree.map(lambda x, y: np.abs(x - y).max(), expected, initial_params[uid, role])
            assert max(jax.tree.leaves(changes)) > 1e-3
        if name == "hasac":
            np.testing.assert_allclose(
                agents["jax"]._entropy_coefficients[uid].item(),
                agents["torch"]._entropy_coefficients[uid].item(),
                atol=2e-5,
            )

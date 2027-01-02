import pytest

import glob
import os
import gymnasium

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from skrl import config
from skrl.memories.jax import RandomMemory
from skrl.models.jax import CategoricalMixin, DeterministicMixin, GaussianMixin, Model
from skrl.multi_agents.jax.haa2c import HAA2C
from skrl.multi_agents.jax.had3qn import HAD3QN
from skrl.multi_agents.jax.had3qn.had3qn import get_joint_action_indexes, individual_to_joint_actions
from skrl.multi_agents.jax.haddpg import HADDPG
from skrl.multi_agents.jax.happo import HAPPO
from skrl.multi_agents.jax.hasac import HASAC
from skrl.multi_agents.jax.hatd3 import HATD3, HATD3_CFG
from skrl.multi_agents.jax.ippo import IPPO
from skrl.multi_agents.jax.maddpg import MADDPG
from skrl.multi_agents.jax.mappo import MAPPO
from skrl.multi_agents.jax.matd3 import MATD3, MATD3_CFG
from skrl.resources.preprocessors.jax import RunningStandardScaler
from skrl.utils.spaces.jax import compute_joint_space


NUM_ENVS = 4
MEMORY_SIZE = 4
AGENTS = ["agent_0", "agent_1"]
OBSERVATION_SPACE = gymnasium.spaces.Box(low=-1, high=1, shape=(3,))
STATE_SPACE = gymnasium.spaces.Box(low=-1, high=1, shape=(4,))
ACTION_SPACES = {
    "agent_0": gymnasium.spaces.Box(low=-1, high=1, shape=(1,)),
    "agent_1": gymnasium.spaces.Box(low=-1, high=1, shape=(2,)),
}
DISCRETE_ACTION_SPACES = {"agent_0": gymnasium.spaces.Discrete(2), "agent_1": gymnasium.spaces.Discrete(3)}

ON_POLICY = [HAPPO, HAA2C]
TWIN_CRITICS = [HATD3, MATD3, HASAC]
OFF_POLICY = [HADDPG, MADDPG, HAD3QN, *TWIN_CRITICS]


def _model(mixin, action_space, output_size, key):
    class _Model(mixin, Model):
        def __init__(self, observation_space, state_space, action_space, device=None, **kwargs):
            Model.__init__(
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
            x = inputs[key]
            if key == "states" and "taken_actions" in inputs:
                x = jnp.concatenate([x, inputs["taken_actions"]], axis=-1)
            x = nn.Dense(output_size)(nn.tanh(nn.Dense(8)(x)))
            if mixin is GaussianMixin:
                return x, {"log_std": self.param("log_std", lambda _: jnp.zeros(output_size))}
            return x, {}

    return _Model(observation_space=OBSERVATION_SPACE, state_space=STATE_SPACE, action_space=action_space, device="cpu")


def _critic_roles(cls):
    if cls in ON_POLICY:
        return ["value"]
    if cls in TWIN_CRITICS:
        return ["critic_1", "critic_2", "target_critic_1", "target_critic_2"]
    return ["critic", "target_critic"]


def _policy_roles(cls):
    if cls in [*ON_POLICY, HASAC]:
        return ["policy"]
    return ["q_network", "target_q_network"] if cls is HAD3QN else ["policy", "target_policy"]


def _create_models(cls, *, shared=True, discrete=False):
    spaces = DISCRETE_ACTION_SPACES if discrete else ACTION_SPACES
    joint_space = compute_joint_space(list(spaces.values()), mode="product" if discrete else "concatenate")
    models = {}
    for uid in AGENTS:
        size = int(spaces[uid].n) if discrete else spaces[uid].shape[0]
        mixin = DeterministicMixin
        if cls in [*ON_POLICY, HASAC]:
            mixin = CategoricalMixin if discrete else GaussianMixin
        models[uid] = {role: _model(mixin, spaces[uid], size, "observations") for role in _policy_roles(cls)}
        for role in _critic_roles(cls):
            if shared and uid != AGENTS[0]:
                models[uid][role] = models[AGENTS[0]][role]
            elif cls in ON_POLICY:
                models[uid][role] = _model(DeterministicMixin, spaces[uid], 1, "states")
            else:
                models[uid][role] = _model(DeterministicMixin, joint_space, 6 if discrete else 1, "states")
    initialized = set()
    for uid in AGENTS:
        for role, model in models[uid].items():
            if id(model) not in initialized:
                inputs = None
                if cls is HAD3QN or role == "value":
                    inputs = {"observations": jnp.zeros((1, 3)), "states": jnp.zeros((1, 4))}
                model.init_state_dict(role=role, inputs=inputs)
                initialized.add(id(model))
    return models


def _create(cls, *, models=None, discrete=False, experiment=None, memories=None, **cfg):
    discrete = discrete or cls is HAD3QN
    if cls in ON_POLICY:
        cfg = {"rollouts": MEMORY_SIZE, "mini_batches": 1, "learning_epochs": 2, **cfg}
    else:
        cfg = {"batch_size": 8, "learning_starts": 0, **cfg}
        if cls in [HATD3, MATD3]:
            cfg["policy_delay"] = 1
    if memories is None:
        memories = {uid: RandomMemory(memory_size=MEMORY_SIZE, num_envs=NUM_ENVS, device="cpu") for uid in AGENTS}
    agent = cls(
        possible_agents=AGENTS,
        models=_create_models(cls, discrete=discrete) if models is None else models,
        memories=memories,
        cfg={
            "learning_rate": 1e-2,
            "observation_preprocessor": RunningStandardScaler,
            "observation_preprocessor_kwargs": {"size": OBSERVATION_SPACE, "device": "cpu"},
            "experiment": experiment or {"write_interval": 0, "checkpoint_interval": 0},
            **cfg,
        },
        observation_spaces={uid: OBSERVATION_SPACE for uid in AGENTS},
        state_spaces={uid: STATE_SPACE for uid in AGENTS},
        action_spaces=DISCRETE_ACTION_SPACES if discrete else ACTION_SPACES,
        device="cpu",
    )
    agent.init()
    agent.enable_training_mode(True)
    return agent


def _interact(agent, *, timesteps=MEMORY_SIZE):
    """Interact with random observations/states (updating the agent)."""
    rng = np.random.default_rng(0)

    def _sample(size):
        value = rng.normal(size=(NUM_ENVS, size)).astype(np.float32)
        return {uid: jnp.asarray(value) for uid in AGENTS}

    # the episode of the first environment ends at each timestep
    terminated = {uid: jnp.zeros((NUM_ENVS, 1), dtype=jnp.int8).at[0].set(1) for uid in AGENTS}
    truncated = {uid: jnp.zeros((NUM_ENVS, 1), dtype=jnp.int8) for uid in AGENTS}
    observations, states = _sample(3), _sample(4)
    for timestep in range(timesteps):
        agent.pre_interaction(timestep=timestep, timesteps=timesteps)
        actions, _ = agent.act(observations, states, timestep=timestep, timesteps=timesteps)
        next_observations, next_states = _sample(3), _sample(4)
        agent.record_transition(
            observations=observations,
            states=states,
            actions=actions,
            rewards=_sample(1),
            next_observations=next_observations,
            next_states=next_states,
            final_observations=next_observations,
            final_states=next_states,
            terminated=terminated,
            truncated=truncated,
            infos={},
            timestep=timestep,
            timesteps=timesteps,
        )
        agent.post_interaction(timestep=timestep, timesteps=timesteps)
        observations, states = next_observations, next_states


def _params(agent, *, targets=True):
    return {
        uid: {
            role: jax.tree.map(np.array, model.state_dict.params)
            for role, model in models.items()
            if targets or not role.startswith("target_")
        }
        for uid, models in agent.models.items()
    }


def _equal(tree, other):
    return all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(tree), jax.tree.leaves(other), strict=True))


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("cls", [*ON_POLICY, *OFF_POLICY])
def test_update_all_models(cls, shared):
    if cls is HAD3QN and not shared:
        pytest.skip("HAD3QN only supports a shared critic")
    models = _create_models(cls, shared=shared, discrete=cls is HAD3QN)
    kwargs = {"target_update_interval": 1} if cls is HAD3QN else {}
    agent = _create(cls, models=models, **kwargs)
    before = _params(agent)
    _interact(agent)
    after = _params(agent)
    for uid in AGENTS:
        for role in before[uid]:
            assert all(np.isfinite(x).all() for x in jax.tree.leaves(after[uid][role]))
            assert not _equal(before[uid][role], after[uid][role]), f"{uid}: {role} has not been updated"


@pytest.mark.parametrize("scheduler", [False, True])
@pytest.mark.parametrize("cls", [*ON_POLICY, *OFF_POLICY])
def test_learning_rate_scheduler(cls, scheduler):
    kwargs = {}
    if scheduler:
        # optax schedules scale the learning rate at each update
        kwargs = {
            "learning_rate_scheduler": optax.schedules.constant_schedule,
            "learning_rate_scheduler_kwargs": {"value": 0.0},
        }
    agent = _create(cls, **kwargs)
    _interact(agent)
    # (the target networks are updated regardless of the learning rate)
    before = _params(agent, targets=False)
    _interact(agent)
    assert _equal(before, _params(agent, targets=False)) == scheduler


@pytest.mark.parametrize("cls", [*ON_POLICY, *OFF_POLICY])
def test_save_and_load(cls, tmp_path):
    agent = _create(cls)
    _interact(agent)
    agent.save(str(tmp_path / "agent.pickle"))
    other = _create(cls)
    assert not _equal(_params(agent), _params(other))
    other.load(str(tmp_path / "agent.pickle"))
    assert _equal(_params(agent), _params(other))
    for uid in AGENTS:
        name = "observation_preprocessor"
        assert _equal(
            agent.checkpoint_modules[uid][name].state_dict.params, other.checkpoint_modules[uid][name].state_dict.params
        )
        if cls is HASAC:
            np.testing.assert_allclose(agent._entropy_coefficients[uid], other._entropy_coefficients[uid])
            assert other._entropy_coefficients[uid] != other.cfg.initial_entropy_value[uid]


@pytest.mark.parametrize("cls", [*ON_POLICY, *OFF_POLICY])
def test_checkpoint_optimizers_are_up_to_date(cls):
    # optimizers are immutable: the checkpoint must reference the ones after the last update
    agent = _create(cls)
    before = {uid: {k: v for k, v in agent.checkpoint_modules[uid].items() if "optimizer" in k} for uid in AGENTS}
    _interact(agent)
    for uid in AGENTS:
        assert before[uid]
        for name, optimizer in before[uid].items():
            assert flax.serialization.to_bytes(agent.checkpoint_modules[uid][name]) != flax.serialization.to_bytes(
                optimizer
            ), f"{uid}: {name}"


@pytest.mark.parametrize("store_separately", [True, False])
@pytest.mark.parametrize("cls", [HAPPO, HASAC])
def test_write_checkpoints_and_tracking_data(cls, store_separately, tmp_path):
    experiment = {
        "directory": str(tmp_path),
        "experiment_name": "test",
        "write_interval": 2,
        "checkpoint_interval": 2,
        "store_separately": store_separately,
    }
    agent = _create(cls, experiment=experiment)
    _interact(agent)
    files = {os.path.basename(path) for path in glob.glob(str(tmp_path / "test" / "checkpoints" / "*"))}
    if store_separately:
        for uid in AGENTS:
            for name in agent.checkpoint_modules[uid]:
                assert {f"best_{uid}_{name}.pickle", f"{uid}_{name}_{MEMORY_SIZE}.pickle"} <= files
    else:
        assert {"best_agent.pickle", f"agent_{MEMORY_SIZE}.pickle"} <= files


@pytest.mark.parametrize("cls", ON_POLICY)
def test_discrete_entropy_loss(cls):
    # the entropy loss must take effect for discrete policies (whose standard deviation is NaN)
    state_dicts, params = None, []
    for entropy_loss_scale in [0.0, 0.0, 1.0]:
        config.jax.key = 42
        np.random.seed(42)
        models = _create_models(cls, discrete=True)
        # same initial parameters
        if state_dicts is None:
            state_dicts = {uid: {role: model.state_dict for role, model in models[uid].items()} for uid in AGENTS}
        for uid in AGENTS:
            for role, model in models[uid].items():
                model.state_dict = state_dicts[uid][role]
        agent = _create(cls, models=models, discrete=True, entropy_loss_scale=entropy_loss_scale)
        _interact(agent)
        params.append({uid: _params(agent)[uid]["policy"] for uid in AGENTS})
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(params))
    assert _equal(params[0], params[1])
    assert not _equal(params[0], params[2])


@pytest.mark.parametrize("cls", [*ON_POLICY, *OFF_POLICY])
def test_invalid_shared_instances(cls):
    # policies must be distinct instances
    role = _policy_roles(cls)[0]
    models = _create_models(cls, discrete=cls is HAD3QN)
    models["agent_1"][role] = models["agent_0"][role]
    with pytest.raises(ValueError, match="distinct instance"):
        _create(cls, models=models)
    # memories must be distinct instances
    if cls in OFF_POLICY:
        memory = RandomMemory(memory_size=MEMORY_SIZE, num_envs=NUM_ENVS, device="cpu")
        with pytest.raises(ValueError, match="distinct instance"):
            _create(cls, memories={uid: memory for uid in AGENTS})
    # critics/values must be defined for all the agents (or for none of them)
    models = _create_models(cls, discrete=cls is HAD3QN)
    del models["agent_1"][_critic_roles(cls)[0]]
    with pytest.raises(ValueError, match="is not defined for the agents"):
        _create(cls, models=models)


@pytest.mark.parametrize("cls", TWIN_CRITICS)
def test_invalid_mixed_shared_critics(cls):
    models = _create_models(cls, shared=True)
    models["agent_1"]["critic_2"] = _create_models(cls, shared=False)["agent_1"]["critic_2"]
    with pytest.raises(ValueError, match="shared"):
        _create(cls, models=models)


@pytest.mark.parametrize("cls", [*ON_POLICY, *OFF_POLICY])
def test_invalid_shared_settings(cls):
    # the settings of a shared model must be the same for all the agents
    with pytest.raises(ValueError, match="must have the same value for all the agents"):
        _create(
            cls,
            learning_rate=(
                {"agent_0": (1e-3, 1e-3), "agent_1": (1e-3, 1e-4)}
                if cls is not HASAC
                else {"agent_0": (1e-3, 1e-3, 1e-3), "agent_1": (1e-3, 1e-4, 1e-3)}
            ),
        )


def test_invalid_action_spaces():
    for space in [gymnasium.spaces.Discrete(2, start=1), gymnasium.spaces.Box(low=-1, high=1, shape=(1,))]:
        with pytest.raises(ValueError, match="only supports Discrete"):
            _create_unit(HAD3QN, {uid: {} for uid in AGENTS}, {}, action_space=space)


def test_invalid_specific_critic():
    with pytest.raises(ValueError, match="requires a critic shared by all the agents"):
        _create(HAD3QN, models=_create_models(HAD3QN, shared=False, discrete=True))


@pytest.mark.parametrize("cls", OFF_POLICY)
def test_invalid_critic_action_space(cls):
    discrete = cls is HAD3QN
    space = (DISCRETE_ACTION_SPACES if discrete else ACTION_SPACES)["agent_0"]
    models = _create_models(cls, discrete=discrete)
    critic = _model(DeterministicMixin, space, 1, "states")
    for uid in AGENTS:
        models[uid][_critic_roles(cls)[0]] = critic
    with pytest.raises(ValueError, match="must be built with the joint action space"):
        _create(cls, models=models)


@pytest.mark.parametrize("cls", OFF_POLICY)
def test_invalid_memories(cls):
    memories = {
        uid: RandomMemory(memory_size=MEMORY_SIZE + i, num_envs=NUM_ENVS, device="cpu") for i, uid in enumerate(AGENTS)
    }
    with pytest.raises(ValueError, match="must have the same 'memory_size' and 'num_envs'"):
        _create(cls, memories=memories)


@pytest.mark.parametrize("cls", OFF_POLICY)
def test_missing_sampling_indexes(cls, monkeypatch):
    agent = _create(cls)
    monkeypatch.setattr(agent.memories["agent_0"], "get_sampling_indexes", lambda: None)
    with pytest.raises(ValueError, match="does not provide the indexes"):
        _interact(agent)


@pytest.mark.parametrize("cls", [*ON_POLICY, *OFF_POLICY])
def test_invalid_state_spaces(cls):
    discrete = cls is HAD3QN
    with pytest.raises(ValueError, match="state spaces must be equal"):
        cls(
            possible_agents=AGENTS,
            models=_create_models(cls, discrete=discrete),
            observation_spaces={uid: OBSERVATION_SPACE for uid in AGENTS},
            state_spaces={"agent_0": STATE_SPACE, "agent_1": OBSERVATION_SPACE},
            action_spaces=DISCRETE_ACTION_SPACES if discrete else ACTION_SPACES,
            device="cpu",
        )


@pytest.mark.parametrize("cls", ON_POLICY)
def test_invalid_shared_policy_and_value(cls):
    models = _create_models(cls, shared=False)
    for uid in AGENTS:
        models[uid]["value"] = models[uid]["policy"]
    with pytest.raises(ValueError, match="must be different models"):
        _create(cls, models=models)


@pytest.mark.parametrize("cfg_class", [HATD3_CFG, MATD3_CFG])
def test_invalid_policy_delay(cfg_class):
    with pytest.raises(ValueError, match="policy_delay"):
        cfg_class(policy_delay=0).validate()


def test_joint_action_indexes():
    num_actions = (4, 3, 2)
    grid = np.array([(a, b, c) for c in range(2) for b in range(3) for a in range(4)])
    actions = [jnp.asarray(grid[:, i : i + 1]) for i in range(3)]
    # each combination of individual actions maps to a different joint action (in order: little-endian)
    joint_actions = individual_to_joint_actions(actions, num_actions)
    np.testing.assert_array_equal(joint_actions, np.arange(24).reshape(-1, 1))
    for index, n in enumerate(num_actions):
        indexes = get_joint_action_indexes(actions, num_actions, index)
        assert indexes.shape == (24, n)
        for j in range(n):
            other = list(actions)
            other[index] = jnp.full_like(actions[index], j)
            np.testing.assert_array_equal(indexes[:, j : j + 1], individual_to_joint_actions(other, num_actions))


def _values(value):
    """Create a different value for each agent (offset by the agent's index), to detect mix-ups between agents."""
    return {uid: jnp.full((NUM_ENVS, 1), float(value + i)) for i, uid in enumerate(AGENTS)}


def _record(agent):
    """Record a transition whose final observations/states differ from the next ones (first environment truncated)."""
    truncated = jnp.zeros((NUM_ENVS, 1), dtype=jnp.int8).at[0].set(1)
    agent.record_transition(
        observations=_values(0),
        states=_values(0),
        actions=_values(0),
        rewards=_values(1),
        next_observations=_values(10),
        next_states=_values(20),
        final_observations=_values(3),
        final_states=_values(4),
        terminated={uid: jnp.zeros((NUM_ENVS, 1), dtype=jnp.int8) for uid in AGENTS},
        truncated={uid: truncated for uid in AGENTS},
        infos={},
        timestep=0,
        timesteps=1,
    )


class _Value(DeterministicMixin, Model):
    """Value model whose output is the sum of the observation and the state."""

    def __init__(self, observation_space, state_space, action_space, device=None, **kwargs):
        Model.__init__(
            self,
            observation_space=observation_space,
            state_space=state_space,
            action_space=action_space,
            device=device,
            **kwargs,
        )
        DeterministicMixin.__init__(self)

    @nn.compact
    def __call__(self, inputs, role):
        return self.param("scale", lambda _: jnp.ones(1)) * (inputs["observations"] + inputs["states"]), {}


def _create_unit(cls, models, cfg, *, action_space):
    space = gymnasium.spaces.Box(low=-1, high=1, shape=(1,))
    agent = cls(
        possible_agents=AGENTS,
        models=models,
        memories={uid: RandomMemory(memory_size=2, num_envs=NUM_ENVS, device="cpu") for uid in AGENTS},
        cfg={**cfg, "experiment": {"write_interval": 0, "checkpoint_interval": 0}},
        observation_spaces={uid: space for uid in AGENTS},
        state_spaces={uid: space for uid in AGENTS},
        action_spaces={uid: action_space for uid in AGENTS},
        device="cpu",
    )
    agent.init()
    agent.enable_training_mode(True)
    return agent


@pytest.mark.parametrize("cls", [IPPO, MAPPO, *ON_POLICY])
def test_on_policy_bootstrap_from_final_values(cls):
    space = gymnasium.spaces.Box(low=-1, high=1, shape=(1,))
    models = {}
    for uid in AGENTS:
        models[uid] = {
            "policy": _model(GaussianMixin, space, 1, "observations"),
            "value": _Value(observation_space=space, state_space=space, action_space=space, device="cpu"),
        }
        for role, model in models[uid].items():
            model.init_state_dict(role=role, inputs={"observations": jnp.zeros((1, 1)), "states": jnp.zeros((1, 1))})
    cfg = {"rollouts": 2, "time_limit_bootstrap": True, "discount_factor": 0.5}
    agent = _create_unit(cls, models, cfg, action_space=space)
    agent.act(_values(0), _values(0), timestep=0, timesteps=1)
    _record(agent)
    for uid in AGENTS:
        # reward + discount_factor * (final_observation + final_state), only for the truncated environment
        expected = np.array(_values(1)[uid])
        expected[0] += 0.5 * np.array(_values(3)[uid] + _values(4)[uid])[0]
        np.testing.assert_allclose(agent.memories[uid].get_tensor_by_name("rewards")[0], expected)


@pytest.mark.parametrize("cls", OFF_POLICY)
def test_off_policy_store_final_values(cls):
    space = gymnasium.spaces.Discrete(2) if cls is HAD3QN else gymnasium.spaces.Box(low=-1, high=1, shape=(1,))
    agent = _create_unit(cls, {uid: {} for uid in AGENTS}, {}, action_space=space)
    _record(agent)
    for uid in AGENTS:
        memory = agent.memories[uid]
        np.testing.assert_allclose(memory.get_tensor_by_name("next_observations")[0], _values(3)[uid])
        np.testing.assert_allclose(memory.get_tensor_by_name("next_states")[0], _values(4)[uid])

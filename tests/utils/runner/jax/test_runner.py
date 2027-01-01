import pytest

import copy
import gymnasium

import jax
import numpy as np

from skrl.utils.runner.jax import Runner
from skrl.utils.spaces.jax import compute_joint_space, compute_space_size

from ....utilities import MultiAgentEnv, SingleAgentEnv, is_device_available


ON_POLICY = ["ippo", "mappo", "haa2c", "happo"]
DETERMINISTIC_OFF_POLICY = ["haddpg", "hatd3", "maddpg", "matd3"]
TWIN_CRITICS = ["hasac", "hatd3", "matd3"]
OFF_POLICY = ["had3qn", "hasac", *DETERMINISTIC_OFF_POLICY]


def _get_multi_agent_env(*, device="cpu", discrete=False):
    # heterogeneous observation and action spaces, common state space
    uids = ["agent_0", "agent_1"]
    return MultiAgentEnv(
        observation_spaces={uid: gymnasium.spaces.Box(low=-1, high=1, shape=(2 + i,)) for i, uid in enumerate(uids)},
        state_spaces={uid: gymnasium.spaces.Box(low=-1, high=1, shape=(6,)) for uid in uids},
        action_spaces={
            uid: gymnasium.spaces.Discrete(2 + i) if discrete else gymnasium.spaces.Box(low=-1, high=1, shape=(1 + i,))
            for i, uid in enumerate(uids)
        },
        num_envs=2,
        device=device,
        ml_framework="jax",
    )


def _get_env():
    return SingleAgentEnv(
        observation_space=gymnasium.spaces.Box(low=-1, high=1, shape=(3,)),
        state_space=gymnasium.spaces.Box(low=-1, high=1, shape=(6,)),
        action_space=gymnasium.spaces.Box(low=-1, high=1, shape=(2,)),
        num_envs=2,
        device="cpu",
        ml_framework="jax",
    )


def _get_critic_roles(algorithm):
    if algorithm in TWIN_CRITICS:
        return ["critic_1", "critic_2", "target_critic_1", "target_critic_2"]
    if algorithm in OFF_POLICY:
        return ["critic", "target_critic"]
    return ["value"]


def _model(model_class, inputs, output):
    return {
        "class": model_class,
        "network": [{"name": "net", "input": inputs, "layers": [5], "activations": "elu"}],
        "output": output,
    }


def _get_cfg(algorithm, tmp_path, *, preprocessor_kwargs=None, shared=None):
    # models
    if algorithm == "had3qn":
        models = {
            role: _model("DeterministicMixin", "OBSERVATIONS", "ACTIONS") for role in ["q_network", "target_q_network"]
        }
        critic = _model("DeterministicMixin", "STATES", "ACTIONS")
    elif algorithm in DETERMINISTIC_OFF_POLICY:
        models = {role: _model("DeterministicMixin", "OBSERVATIONS", "ACTIONS") for role in ["policy", "target_policy"]}
        critic = _model("DeterministicMixin", "concatenate([STATES, ACTIONS])", "ONE")
    else:
        models = {"policy": _model("GaussianMixin", "OBSERVATIONS", "ACTIONS")}
        critic = _model(
            "DeterministicMixin", "concatenate([STATES, ACTIONS])" if algorithm in OFF_POLICY else "STATES", "ONE"
        )
    models.update({role: copy.deepcopy(critic) for role in _get_critic_roles(algorithm)})
    if shared is not None:
        models["shared"] = shared
    # agent
    agent = {
        "class": algorithm.upper(),
        "experiment": {"directory": str(tmp_path), "write_interval": 0, "checkpoint_interval": 0},
    }
    preprocessors = ["observation_preprocessor", "state_preprocessor"]
    if algorithm in OFF_POLICY:
        agent.update({"batch_size": 4, "random_timesteps": 0, "learning_starts": 2})
    else:
        agent.update({"rollouts": 4, "learning_epochs": 1, "mini_batches": 1})
        preprocessors.append("value_preprocessor")
    for name in preprocessors:
        agent[name] = "RunningStandardScaler"
        agent[f"{name}_kwargs"] = copy.deepcopy(preprocessor_kwargs)
    if algorithm in DETERMINISTIC_OFF_POLICY:
        agent["exploration_noise"] = "GaussianNoise"
        agent["exploration_noise_kwargs"] = {"mean": 0, "std": 0.1}
    if algorithm in ["hatd3", "matd3"]:
        agent["smooth_regularization_noise"] = "GaussianNoise"
        agent["smooth_regularization_noise_kwargs"] = {"mean": 0, "std": 0.1}
    return {
        "seed": 42,
        "models": models,
        "memory": {"class": "RandomMemory", "memory_size": 20 if algorithm in OFF_POLICY else -1},
        "agent": agent,
        "trainer": {
            "class": "SequentialTrainer",
            "timesteps": 5,
            "headless": True,
            "disable_progressbar": True,
            "close_environment_at_exit": False,
        },
    }


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("shared_critic", [True, False])
@pytest.mark.parametrize("algorithm", [*ON_POLICY, *OFF_POLICY])
def test_multi_agent(tmp_path, algorithm, shared_critic, device):
    # check device availability
    if not is_device_available(device, backend="jax"):
        pytest.skip(f"Device {device} not available")
    if algorithm == "had3qn" and not shared_critic:
        pytest.skip("HAD3QN requires a shared critic")

    env = _get_multi_agent_env(device=device, discrete=algorithm == "had3qn")
    critic_roles = _get_critic_roles(algorithm)
    cfg = _get_cfg(
        algorithm,
        tmp_path,
        preprocessor_kwargs={"epsilon": 1.0e-5},
        shared={"agents": critic_roles} if shared_critic else None,
    )
    initial_cfg = copy.deepcopy(cfg)

    runner = Runner(env, cfg)
    assert cfg == initial_cfg
    assert type(runner.agent).__name__ == algorithm.upper()

    # models
    models = runner.agent.models
    for role in models["agent_0"]:
        num_instances = len({id(models[uid][role]) for uid in env.possible_agents})
        assert num_instances == (1 if shared_critic and role in critic_roles else 2), role
    # - distinct roles are distinct instances
    for uid in env.possible_agents:
        assert len({id(model) for model in models[uid].values()}) == len(models[uid])
    # - centralized critics are built with the joint action space
    if algorithm in OFF_POLICY:
        joint_action_space = compute_joint_space(
            [env.action_space(uid) for uid in env.possible_agents],
            mode="product" if algorithm == "had3qn" else "concatenate",
        )
        for uid in env.possible_agents:
            for role in models[uid]:
                space = joint_action_space if role in critic_roles else env.action_space(uid)
                assert models[uid][role].num_actions == compute_space_size(space)

    # preprocessors' and noises' kwargs keep the values specified by the user
    for uid in env.possible_agents:
        kwargs = runner.agent.cfg.observation_preprocessor_kwargs[uid]
        assert kwargs == {"epsilon": 1.0e-5, "size": env.observation_space(uid), "device": env.device}
        if algorithm in DETERMINISTIC_OFF_POLICY:
            kwargs = runner.agent.cfg.exploration_noise_kwargs[uid]
            assert kwargs == {"mean": 0, "std": 0.1, "device": env.device}

    # training/evaluation
    def get_parameters():
        params = models["agent_0"][critic_roles[0]].state_dict.params
        return [np.array(leaf) for leaf in jax.tree_util.tree_leaves(params)]

    parameters = get_parameters()
    runner.run("train")
    assert any(not np.array_equal(new, old) for new, old in zip(get_parameters(), parameters))
    runner.run("eval")


def test_had3qn_requires_shared_critic(tmp_path):
    with pytest.raises(ValueError, match="requires a critic shared by all the agents"):
        Runner(_get_multi_agent_env(discrete=True), _get_cfg("had3qn", tmp_path))


@pytest.mark.parametrize("algorithm", ["haa2c", "happo"])
def test_on_policy_unsupported_fields(tmp_path, algorithm):
    cfg = _get_cfg(algorithm, tmp_path)
    cfg["agent"].update({"random_timesteps": 0, "learning_starts": 0})
    Runner(_get_multi_agent_env(), cfg)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize(
    "preprocessor_kwargs, expected_kwargs",
    [
        (None, {"agent_0": {}, "agent_1": {}}),
        ({"epsilon": 1.0e-5}, {"agent_0": {"epsilon": 1.0e-5}, "agent_1": {"epsilon": 1.0e-5}}),
        (
            {"agent_0": {"epsilon": 1.0e-3}, "agent_1": {"epsilon": 1.0e-4}},
            {"agent_0": {"epsilon": 1.0e-3}, "agent_1": {"epsilon": 1.0e-4}},
        ),
    ],
)
@pytest.mark.parametrize("algorithm", ["ippo", "mappo"])
def test_multi_agent_preprocessor_kwargs(tmp_path, algorithm, preprocessor_kwargs, expected_kwargs, device):
    # check device availability
    if not is_device_available(device, backend="jax"):
        pytest.skip(f"Device {device} not available")

    env = _get_multi_agent_env(device=device)
    runner = Runner(env, _get_cfg(algorithm, tmp_path, preprocessor_kwargs=preprocessor_kwargs))
    cfg = runner.agent.cfg
    for uid, expected in expected_kwargs.items():
        expected = {**expected, "device": env.device}
        assert cfg.observation_preprocessor_kwargs[uid] == {**expected, "size": env.observation_space(uid)}
        assert cfg.state_preprocessor_kwargs[uid] == {**expected, "size": env.state_space(uid)}
        assert cfg.value_preprocessor_kwargs[uid] == {**expected, "size": 1}
    runner.run("train")


@pytest.mark.parametrize(
    "definition", [{}, {"shared": {}}, {"shared": {"roles": [], "agents": []}}, {"separate": True}]
)
def test_non_shared(tmp_path, definition):
    cfg = _get_cfg("mappo", tmp_path)
    cfg["models"].update(definition)
    models = Runner(_get_multi_agent_env(), cfg).agent.models
    assert len({id(model) for uid in models for model in models[uid].values()}) == 4


@pytest.mark.parametrize("definition", [{"shared": {"roles": [["policy", "value"]]}}, {"separate": False}])
def test_shared_roles(tmp_path, definition):
    # shared models are not supported in JAX: separate models are used instead
    cfg = _get_cfg("mappo", tmp_path)
    cfg["models"].update(definition)
    models = Runner(_get_multi_agent_env(), cfg).agent.models
    assert len({id(model) for uid in models for model in models[uid].values()}) == 4


@pytest.mark.parametrize("algorithm", ["cem", "ppo", "ddpg"])
def test_single_agent_with_separate(tmp_path, algorithm):
    # `separate: False` is ignored in JAX, regardless of the number of roles
    cfg = _get_cfg("ppo", tmp_path)
    cfg["agent"]["class"] = algorithm.upper()
    if algorithm != "ppo":
        policy = _model("DeterministicMixin", "OBSERVATIONS", "ACTIONS")
        critic = _model("DeterministicMixin", "concatenate([STATES, ACTIONS])", "ONE")
        cfg["models"] = {"policy": policy, "target_policy": policy, "critic": critic, "target_critic": critic}
        cfg["agent"] = {
            "class": "DDPG",
            "batch_size": 4,
            "learning_starts": 2,
            "experiment": cfg["agent"]["experiment"],
        }
        cfg["memory"]["memory_size"] = 20
    if algorithm == "cem":
        cfg["models"] = {"policy": _model("CategoricalMixin", "OBSERVATIONS", "ACTIONS")}
        cfg["agent"].update({"class": "CEM", "rollouts": 4})
        del cfg["agent"]["batch_size"], cfg["agent"]["learning_starts"]
    cfg["models"]["separate"] = False
    env = _get_env()
    if algorithm == "cem":
        env.action_space = gymnasium.spaces.Discrete(2)
    runner = Runner(env, cfg)
    models = runner.agent.models
    assert len({id(model) for model in models.values()}) == len(cfg["models"]) - 1
    runner.run("train")


def test_shared_agents_with_different_spaces(tmp_path):
    cfg = _get_cfg("mappo", tmp_path)
    cfg["models"]["shared"] = {"agents": ["policy"]}
    with pytest.raises(ValueError, match="'policy' model cannot be shared by all the agents"):
        Runner(_get_multi_agent_env(), cfg)


@pytest.mark.parametrize(
    "shared, message",
    [
        (True, "must be a mapping"),
        ({"unknown": []}, "unknown"),
        ({"agents": "value"}, "must be a list"),
        ({"agents": False}, "must be a list"),
        ({"roles": False}, "must be a list"),
        ({"agents": ["critic"]}, "critic"),
        ({"roles": ["policy", "value"]}, "must be a list"),
        ({"roles": [["policy"]]}, "exactly two"),
        ({"roles": [["policy", "value"], ["value", "policy"]]}, "more than one group"),
        ({"roles": [["policy", "value"]], "agents": ["value"]}, "all or none"),
    ],
)
def test_invalid_shared(shared, message):
    with pytest.raises(ValueError, match=message):
        Runner._parse_shared_models(shared=shared, roles=["policy", "value"])


def test_shared_and_separate(tmp_path):
    cfg = _get_cfg("mappo", tmp_path)
    cfg["models"].update({"shared": {}, "separate": True})
    with pytest.raises(ValueError, match="separate"):
        Runner(_get_multi_agent_env(), cfg)


def test_unsupported_multi_agent(tmp_path):
    cfg = _get_cfg("mappo", tmp_path)
    cfg["agent"]["class"] = "HATRPO"
    with pytest.raises(ValueError, match="not supported in the runner cfg"):
        Runner(_get_multi_agent_env(), cfg)

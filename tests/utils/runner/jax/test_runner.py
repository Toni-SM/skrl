import pytest

import gymnasium

from skrl.utils.runner.jax import Runner
from skrl.utils.spaces.jax import compute_joint_space, compute_space_size

from ....utilities import MultiAgentEnv, SingleAgentEnv, is_device_available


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


def _model(model_class, inputs, output):
    return {
        "class": model_class,
        "network": [{"name": "net", "input": inputs, "layers": [5], "activations": "elu"}],
        "output": output,
    }


def _get_cfg(algorithm, tmp_path, *, preprocessor_kwargs):
    agent = {
        "class": algorithm.upper(),
        "rollouts": 4,
        "learning_epochs": 1,
        "mini_batches": 1,
        "experiment": {"directory": str(tmp_path), "write_interval": 0, "checkpoint_interval": 0},
    }
    for name in ["observation_preprocessor", "state_preprocessor", "value_preprocessor"]:
        agent[name] = "RunningStandardScaler"
        agent[f"{name}_kwargs"] = preprocessor_kwargs
    return {
        "seed": 42,
        "models": {
            "policy": _model("GaussianMixin", "OBSERVATIONS", "ACTIONS"),
            "value": _model("DeterministicMixin", "STATES", "ONE"),
        },
        "memory": {"class": "RandomMemory", "memory_size": -1},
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
    cfg = _get_cfg("mappo", tmp_path, preprocessor_kwargs=None)
    cfg["models"].update(definition)
    models = Runner(_get_multi_agent_env(), cfg).agent.models
    assert len({id(model) for uid in models for model in models[uid].values()}) == 4


@pytest.mark.parametrize("definition", [{"shared": {"roles": [["policy", "value"]]}}, {"separate": False}])
def test_shared_roles(tmp_path, definition):
    # shared models are not supported in JAX: separate models are used instead
    cfg = _get_cfg("mappo", tmp_path, preprocessor_kwargs=None)
    cfg["models"].update(definition)
    models = Runner(_get_multi_agent_env(), cfg).agent.models
    assert len({id(model) for uid in models for model in models[uid].values()}) == 4


@pytest.mark.parametrize("algorithm", ["cem", "ppo", "ddpg"])
def test_single_agent_with_separate(tmp_path, algorithm):
    # `separate: False` is ignored in JAX, regardless of the number of roles
    cfg = _get_cfg("ppo", tmp_path, preprocessor_kwargs=None)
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


@pytest.mark.parametrize("algorithm", ["ippo", "mappo"])
def test_shared_agents(tmp_path, algorithm):
    cfg = _get_cfg(algorithm, tmp_path, preprocessor_kwargs=None)
    cfg["models"]["shared"] = {"agents": ["value"]}
    runner = Runner(_get_multi_agent_env(), cfg)
    models = runner.agent.models
    assert models["agent_0"]["value"] is models["agent_1"]["value"]
    assert models["agent_0"]["policy"] is not models["agent_1"]["policy"]
    runner.run("train")


def test_shared_agents_with_different_spaces(tmp_path):
    cfg = _get_cfg("mappo", tmp_path, preprocessor_kwargs=None)
    cfg["models"]["shared"] = {"agents": ["policy"]}
    with pytest.raises(ValueError, match="'policy' model cannot be shared by all the agents"):
        Runner(_get_multi_agent_env(), cfg)


@pytest.mark.parametrize("algorithm, mode", [("maddpg", "concatenate"), ("had3qn", "product")])
def test_centralized_critic_models(algorithm, mode):
    env = _get_multi_agent_env(discrete=algorithm == "had3qn")
    policy = "q_network" if algorithm == "had3qn" else "policy"
    critic_inputs = "STATES" if algorithm == "had3qn" else "concatenate([STATES, ACTIONS])"
    cfg = {
        "agent": {"class": algorithm},
        "models": {
            "shared": {"agents": ["critic"]},
            policy: _model("DeterministicMixin", "OBSERVATIONS", "ACTIONS"),
            "critic": _model("DeterministicMixin", critic_inputs, "ACTIONS" if algorithm == "had3qn" else "ONE"),
        },
    }
    # only generate the models (the algorithms are not implemented)
    runner = Runner.__new__(Runner)
    runner._verbose = False
    models = runner._generate_models(env, cfg)
    joint_action_space = compute_joint_space([env.action_space(uid) for uid in env.possible_agents], mode=mode)
    assert models["agent_0"]["critic"] is models["agent_1"]["critic"]
    assert models["agent_0"]["critic"].num_actions == compute_space_size(joint_action_space)
    assert models["agent_0"][policy] is not models["agent_1"][policy]
    for uid in env.possible_agents:
        assert models[uid][policy].num_actions == compute_space_size(env.action_space(uid))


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
    cfg = _get_cfg("mappo", tmp_path, preprocessor_kwargs=None)
    cfg["models"].update({"shared": {}, "separate": True})
    with pytest.raises(ValueError, match="separate"):
        Runner(_get_multi_agent_env(), cfg)


def test_unsupported_multi_agent(tmp_path):
    cfg = _get_cfg("mappo", tmp_path, preprocessor_kwargs=None)
    cfg["agent"]["class"] = "HAPPO"
    with pytest.raises(ValueError, match="not supported in the runner cfg"):
        Runner(_get_multi_agent_env(), cfg)

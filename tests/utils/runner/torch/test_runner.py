import pytest

import copy
import gymnasium

import torch

from skrl.utils.runner.torch import Runner
from skrl.utils.spaces.torch import compute_joint_space, compute_space_size

from ....utilities import MultiAgentEnv, SingleAgentEnv, is_device_available


ON_POLICY = ["ippo", "mappo", "haa2c", "happo", "hatrpo"]
DETERMINISTIC_OFF_POLICY = ["haddpg", "hatd3", "maddpg", "matd3"]
TWIN_CRITICS = ["hasac", "hatd3", "matd3"]
OFF_POLICY = ["had3qn", "hasac", *DETERMINISTIC_OFF_POLICY]
HETEROGENEOUS = ["haa2c", "happo", "hatrpo", *OFF_POLICY]


def _get_env(*, device="cpu", discrete=False):
    # heterogeneous observation and action spaces, common state space
    uids = ["agent_0", "agent_1", "agent_2"]
    return MultiAgentEnv(
        observation_spaces={uid: gymnasium.spaces.Box(low=-1, high=1, shape=(2 + i,)) for i, uid in enumerate(uids)},
        state_spaces={uid: gymnasium.spaces.Box(low=-1, high=1, shape=(6,)) for uid in uids},
        action_spaces={
            uid: gymnasium.spaces.Discrete(2 + i) if discrete else gymnasium.spaces.Box(low=-1, high=1, shape=(1 + i,))
            for i, uid in enumerate(uids)
        },
        num_envs=2,
        device=device,
        ml_framework="torch",
    )


def _get_single_agent_env():
    return SingleAgentEnv(
        observation_space=gymnasium.spaces.Box(low=-1, high=1, shape=(3,)),
        state_space=gymnasium.spaces.Box(low=-1, high=1, shape=(6,)),
        action_space=gymnasium.spaces.Box(low=-1, high=1, shape=(2,)),
        num_envs=2,
        device="cpu",
        ml_framework="torch",
    )


def _get_critic_roles(algorithm):
    if algorithm in ON_POLICY:
        return ["value"]
    if algorithm in TWIN_CRITICS:
        return ["critic_1", "critic_2", "target_critic_1", "target_critic_2"]
    return ["critic", "target_critic"]


def _model(model_class, inputs, output):
    return {
        "class": model_class,
        "network": [{"name": "net", "input": inputs, "layers": [5], "activations": "elu"}],
        "output": output,
    }


def _get_cfg(algorithm, tmp_path, *, shared=None):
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
            "DeterministicMixin", "STATES" if algorithm in ON_POLICY else "concatenate([STATES, ACTIONS])", "ONE"
        )
    models.update({role: copy.deepcopy(critic) for role in _get_critic_roles(algorithm)})
    if shared is not None:
        models["shared"] = shared
    # agent
    agent = {
        "class": algorithm.upper(),
        "observation_preprocessor": "RunningStandardScaler",
        "observation_preprocessor_kwargs": {"epsilon": 1.0e-5},
        "state_preprocessor": "RunningStandardScaler",
        "state_preprocessor_kwargs": None,
        "experiment": {"directory": str(tmp_path), "write_interval": 0, "checkpoint_interval": 0},
    }
    if algorithm in ON_POLICY:
        agent.update(
            {
                "rollouts": 4,
                "learning_epochs": 1,
                "mini_batches": 1,
                "value_preprocessor": "RunningStandardScaler",
                "value_preprocessor_kwargs": None,
            }
        )
    else:
        agent.update({"batch_size": 4, "random_timesteps": 0, "learning_starts": 2})
    if algorithm in DETERMINISTIC_OFF_POLICY:
        agent["exploration_noise"] = "GaussianNoise"
        agent["exploration_noise_kwargs"] = {"mean": 0, "std": 0.1}
    if algorithm in ["hatd3", "matd3"]:
        agent["smooth_regularization_noise"] = "GaussianNoise"
        agent["smooth_regularization_noise_kwargs"] = {"mean": 0, "std": 0.1}
    return {
        "seed": 42,
        "models": models,
        "memory": {"class": "RandomMemory", "memory_size": -1 if algorithm in ON_POLICY else 20},
        "agent": agent,
        "trainer": {
            "class": "SequentialTrainer",
            "timesteps": 10,
            "headless": True,
            "disable_progressbar": True,
            "close_environment_at_exit": False,
        },
    }


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("shared_critic", [True, False])
@pytest.mark.parametrize("algorithm", ["ippo", "mappo", *HETEROGENEOUS])
def test_multi_agent(tmp_path, algorithm, shared_critic, device):
    # check device availability
    if not is_device_available(device, backend="torch"):
        pytest.skip(f"Device {device} not available")
    if algorithm == "had3qn" and not shared_critic:
        pytest.skip("HAD3QN requires a shared critic")

    env = _get_env(device=device, discrete=algorithm == "had3qn")
    critic_roles = _get_critic_roles(algorithm)
    cfg = _get_cfg(algorithm, tmp_path, shared={"agents": critic_roles} if shared_critic else None)
    initial_cfg = copy.deepcopy(cfg)

    runner = Runner(env, cfg)
    assert cfg == initial_cfg
    assert type(runner.agent).__name__ == algorithm.upper()

    # models
    models = runner.agent.models
    for role in models["agent_0"]:
        num_instances = len({id(models[uid][role]) for uid in env.possible_agents})
        assert num_instances == (1 if shared_critic and role in critic_roles else 3), role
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
    parameters = copy.deepcopy(models["agent_0"][critic_roles[0]].state_dict())
    runner.run("train")
    assert any(
        not torch.equal(value, parameters[name])
        for name, value in models["agent_0"][critic_roles[0]].state_dict().items()
    )
    runner.run("eval")


def test_multi_agent_per_agent_kwargs(tmp_path):
    env = _get_env()
    cfg = _get_cfg("happo", tmp_path)
    epsilons = {"agent_0": 1.0e-3, "agent_1": 1.0e-4, "agent_2": 1.0e-5}
    for name in ["observation_preprocessor_kwargs", "value_preprocessor_kwargs"]:
        cfg["agent"][name] = {uid: {"epsilon": epsilon} for uid, epsilon in epsilons.items()}

    runner = Runner(env, cfg)
    for uid, epsilon in epsilons.items():
        assert runner.agent.cfg.observation_preprocessor_kwargs[uid] == {
            "epsilon": epsilon,
            "size": env.observation_space(uid),
            "device": env.device,
        }
        assert runner.agent.cfg.value_preprocessor_kwargs[uid] == {"epsilon": epsilon, "size": 1, "device": env.device}


def test_multi_agent_null_kwargs(tmp_path):
    env = _get_env()
    cfg = _get_cfg("happo", tmp_path)
    cfg["agent"]["state_preprocessor_kwargs"] = {uid: None for uid in env.possible_agents}
    kwargs = Runner(env, cfg).agent.cfg.state_preprocessor_kwargs
    assert kwargs == {uid: {"size": env.state_space(uid), "device": env.device} for uid in env.possible_agents}


def test_had3qn_requires_shared_critic(tmp_path):
    with pytest.raises(ValueError, match="requires a critic shared by all the agents"):
        Runner(_get_env(discrete=True), _get_cfg("had3qn", tmp_path))


@pytest.mark.parametrize("algorithm", ["haa2c", "happo", "hatrpo"])
def test_on_policy_unsupported_fields(tmp_path, algorithm):
    cfg = _get_cfg(algorithm, tmp_path)
    cfg["agent"].update({"random_timesteps": 0, "learning_starts": 0})
    Runner(_get_env(), cfg)


@pytest.mark.parametrize(
    "definition",
    [
        {"shared": {"roles": [["policy", "value"]]}},
        {"shared": {"roles": [["value", "policy"]]}},
        {"separate": False},
    ],
)
@pytest.mark.parametrize("policy_first", [True, False])
def test_shared_roles(tmp_path, definition, policy_first):
    # - multi-agent
    cfg = _get_cfg("mappo", tmp_path)
    if not policy_first:
        cfg["models"] = {role: cfg["models"][role] for role in ["value", "policy"]}
    cfg["models"]["value"]["network"][0]["input"] = "OBSERVATIONS"
    cfg["models"].update(definition)
    runner = Runner(_get_env(), cfg)
    models = runner.agent.models
    assert all(models[uid]["policy"] is models[uid]["value"] for uid in models)
    assert len({id(models[uid]["policy"]) for uid in models}) == 3
    # - the policy must not use the shared layers' output of a previous value's forward pass
    model = models["agent_0"]["policy"]
    inputs = [{"observations": torch.rand(2, 2)} for _ in range(2)]
    model.act(inputs[0], role="policy")
    model.act(inputs[0], role="value")
    mean_actions = model.act(inputs[1], role="policy")[1]["mean_actions"]
    torch.testing.assert_close(mean_actions, model.act(inputs[1], role="policy")[1]["mean_actions"])
    model.act(inputs[1], role="value")
    runner.run("train")
    # - single-agent
    cfg["agent"]["class"] = "PPO"
    runner = Runner(_get_single_agent_env(), cfg)
    assert runner.agent.models["policy"] is runner.agent.models["value"]
    runner.run("train")


@pytest.mark.parametrize("roles", [["policy", "value"], ["value", "policy"]])
def test_shared_roles_network(tmp_path, roles):
    # the policy's network is used regardless of the order in which the roles are defined
    cfg = _get_cfg("mappo", tmp_path)
    cfg["models"]["policy"]["network"][0]["layers"] = [7]
    cfg["models"] = {**{role: cfg["models"][role] for role in roles}, "shared": {"roles": [roles]}}
    model = Runner(_get_env(), cfg).agent.models["agent_0"]["policy"]
    shapes = [tuple(parameter.shape) for parameter in model.parameters()]
    assert (7, 2) in shapes
    assert not any(5 in shape for shape in shapes)


@pytest.mark.parametrize(
    "roles, group, expected",
    [
        (["policy", "value"], ["value", "policy"], ["policy", "value"]),
        (["value", "policy"], ["value", "policy"], ["policy", "value"]),
        (["policy", "a", "b"], ["b", "a"], ["a", "b"]),
        (["policy", "b", "a"], ["b", "a"], ["b", "a"]),
    ],
)
def test_shared_roles_order(roles, group, expected):
    assert Runner._parse_shared_models(shared={"roles": [group]}, roles=roles) == ([expected], [])


@pytest.mark.parametrize("definition", [{}, {"shared": None}, {"shared": {}}, {"separate": True}])
def test_non_shared(tmp_path, definition):
    cfg = _get_cfg("mappo", tmp_path)
    cfg["models"].update(definition)
    models = Runner(_get_env(), cfg).agent.models
    assert len({id(model) for uid in models for model in models[uid].values()}) == 6


@pytest.mark.parametrize("algorithm", ["ippo", "mappo"])
def test_shared_roles_and_agents(tmp_path, algorithm):
    env = _get_env()
    env.observation_spaces = {uid: env.observation_spaces["agent_0"] for uid in env.possible_agents}
    env.action_spaces = {uid: env.action_spaces["agent_0"] for uid in env.possible_agents}
    cfg = _get_cfg(algorithm, tmp_path, shared={"roles": [["policy", "value"]], "agents": ["policy", "value"]})
    cfg["models"]["value"]["network"][0]["input"] = "OBSERVATIONS"
    # stop the policy/value updates early
    cfg["agent"].update({"kl_threshold": 1.0e-10, "learning_epochs": 4, "mini_batches": 2, "learning_rate": 1.0e-2})
    runner = Runner(env, cfg)
    models = runner.agent.models
    assert len({id(model) for uid in models for model in models[uid].values()}) == 1
    # the values must not depend on the forward passes of the other agents
    model = models["agent_0"]["value"]
    inputs = [{"observations": torch.rand(2, 2)} for _ in range(2)]
    values = model.act(inputs[1], role="value")[0]
    model.act(inputs[0], role="policy")
    torch.testing.assert_close(model.act(inputs[1], role="value")[0], values)
    runner.run("train")


@pytest.mark.parametrize("role", ["policy", "value"])
def test_shared_agents_with_different_spaces(tmp_path, role):
    cfg = _get_cfg("mappo", tmp_path, shared={"agents": [role]})
    cfg["models"]["value"]["network"][0]["input"] = "OBSERVATIONS"
    with pytest.raises(ValueError, match=f"'{role}' model cannot be shared by all the agents"):
        Runner(_get_env(), cfg)


@pytest.mark.parametrize("shared", [None, {"roles": [["policy", "value"]]}])
def test_verbose(capsys, tmp_path, shared):
    cfg = _get_cfg("mappo", tmp_path, shared=shared)
    Runner(_get_env(), cfg, verbose=True)
    output = capsys.readouterr().out
    assert ("Shared model (roles): ['policy', 'value']" if shared else "Model (role): policy") in output
    assert "def compute(" in output


def test_missing_model_class(tmp_path):
    cfg = _get_cfg("mappo", tmp_path)
    del cfg["models"]["value"]["class"]
    with pytest.raises(ValueError, match="models.value.class"):
        Runner(_get_env(), cfg)


def test_aliased_models(tmp_path):
    # YAML aliases are loaded as references to the same object
    cfg = _get_cfg("maddpg", tmp_path)
    cfg["models"]["target_policy"] = cfg["models"]["policy"]
    cfg["models"]["target_critic"] = cfg["models"]["critic"]
    Runner(_get_env(), cfg)


def test_separate_with_unsupported_number_of_roles(tmp_path):
    cfg = _get_cfg("maddpg", tmp_path)
    cfg["models"]["separate"] = False
    with pytest.raises(ValueError, match="exactly two.*models.shared.roles"):
        Runner(_get_env(), cfg)


@pytest.mark.parametrize(
    "shared, message",
    [
        (True, "must be a mapping"),
        ({"unknown": []}, "unknown"),
        ({"agents": "value"}, "must be a list"),
        ({"agents": ["critic"]}, "critic"),
        ({"roles": ["policy", "value"]}, "must be a list"),
        ({"roles": [["policy", "critic"]]}, "critic"),
        ({"roles": [[["value"], "policy"]]}, "not defined"),
        ({"roles": [["policy"]]}, "exactly two"),
        ({"roles": [["policy", "policy"]]}, "exactly two"),
        ({"roles": [["policy", "value"], ["value", "policy"]]}, "more than one group"),
        ({"roles": [["policy", "value"]], "agents": ["value"]}, "all or none"),
    ],
)
def test_invalid_shared(tmp_path, shared, message):
    with pytest.raises(ValueError, match=message):
        Runner(_get_env(), _get_cfg("mappo", tmp_path, shared=shared))


def test_shared_roles_with_different_action_spaces(tmp_path):
    cfg = _get_cfg("maddpg", tmp_path, shared={"roles": [["policy", "critic"]]})
    with pytest.raises(ValueError, match="joint action space"):
        Runner(_get_env(), cfg)


def test_shared_roles_with_same_class(tmp_path):
    cfg = _get_cfg("hasac", tmp_path, shared={"roles": [["critic_1", "critic_2"]]})
    with pytest.raises(ValueError, match="same class"):
        Runner(_get_env(), cfg)


@pytest.mark.parametrize("amp_space_defined", [True, False])
def test_amp_models(tmp_path, amp_space_defined):
    env = _get_single_agent_env()
    if amp_space_defined:
        env.amp_observation_space = gymnasium.spaces.Box(low=-1, high=1, shape=(7,))
    cfg = _get_cfg("mappo", tmp_path, shared={"roles": [["policy", "value"]]})
    cfg["agent"]["class"] = "AMP"
    cfg["models"]["value"]["network"][0]["input"] = "OBSERVATIONS"
    cfg["models"]["discriminator"] = _model("DeterministicMixin", "OBSERVATIONS", "ONE")
    # only generate the models (the agent requires a motion dataset)
    runner = Runner.__new__(Runner)
    runner._verbose = False
    models = runner._generate_models(env, cfg)["agent"]
    assert models["policy"] is models["value"]
    assert models["policy"].num_observations == 3
    assert models["discriminator"].num_observations == (7 if amp_space_defined else 3)


def test_shared_and_separate(tmp_path):
    cfg = _get_cfg("mappo", tmp_path, shared={})
    cfg["models"]["separate"] = True
    with pytest.raises(ValueError, match="separate"):
        Runner(_get_env(), cfg)

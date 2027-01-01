import pytest

import gymnasium

from skrl.utils.runner.warp import Runner
from skrl.utils.spaces.warp import compute_joint_space, compute_space_size

from ....utilities import MultiAgentEnv, SingleAgentEnv, is_device_available


def _get_env(*, device="cpu"):
    return SingleAgentEnv(
        observation_space=gymnasium.spaces.Box(low=-1, high=1, shape=(3,)),
        state_space=None,
        action_space=gymnasium.spaces.Box(low=-1, high=1, shape=(2,)),
        num_envs=2,
        device=device,
        ml_framework="warp",
    )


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
        ml_framework="warp",
    )


def _model(model_class, inputs, output):
    return {
        "class": model_class,
        "network": [{"name": "net", "input": inputs, "layers": [5], "activations": "elu"}],
        "output": output,
    }


def _get_cfg(tmp_path):
    return {
        "seed": 42,
        "models": {
            "policy": _model("GaussianMixin", "OBSERVATIONS", "ACTIONS"),
            "value": _model("DeterministicMixin", "OBSERVATIONS", "ONE"),
        },
        "memory": {"class": "RandomMemory", "memory_size": -1},
        "agent": {
            "class": "PPO",
            "rollouts": 4,
            "learning_epochs": 2,
            "mini_batches": 1,
            "experiment": {"directory": str(tmp_path), "write_interval": 0, "checkpoint_interval": 0},
        },
        "trainer": {
            "class": "SequentialTrainer",
            "timesteps": 5,
            "headless": True,
            "disable_progressbar": True,
            "close_environment_at_exit": False,
        },
    }


@pytest.mark.parametrize(
    "definition", [{}, {"shared": {}}, {"shared": {"roles": [], "agents": []}}, {"separate": True}]
)
def test_non_shared(tmp_path, definition):
    cfg = _get_cfg(tmp_path)
    cfg["models"].update(definition)
    models = Runner(_get_env(), cfg).agent.models
    assert models["policy"] is not models["value"]


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("definition", [{"shared": {"roles": [["policy", "value"]]}}, {"separate": False}])
@pytest.mark.parametrize("roles", [["policy", "value"], ["value", "policy"]])
def test_shared_roles(tmp_path, definition, roles, device):
    # check device availability
    if not is_device_available(device, backend="warp"):
        pytest.skip(f"Device {device} not available")

    cfg = _get_cfg(tmp_path)
    cfg["models"] = {**{role: cfg["models"][role] for role in roles}, **definition}
    runner = Runner(_get_env(device=device), cfg)
    assert runner.agent.models["policy"] is runner.agent.models["value"]
    runner.run("train")


def test_shared_roles_and_agents():
    env = _get_multi_agent_env()
    env.observation_spaces = {uid: env.observation_spaces["agent_0"] for uid in env.possible_agents}
    env.action_spaces = {uid: env.action_spaces["agent_0"] for uid in env.possible_agents}
    cfg = {"agent": {"class": "MAPPO"}, "models": _get_cfg("")["models"]}
    cfg["models"]["shared"] = {"roles": [["policy", "value"]], "agents": ["policy", "value"]}
    # only generate the models (the algorithm is not implemented)
    runner = Runner.__new__(Runner)
    runner._verbose = False
    models = runner._generate_models(env, cfg)
    assert len({id(model) for uid in models for model in models[uid].values()}) == 1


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
    cfg = _get_cfg(tmp_path)
    cfg["models"].update({"shared": {}, "separate": True})
    with pytest.raises(ValueError, match="separate"):
        Runner(_get_env(), cfg)


def test_unsupported_multi_agent(tmp_path):
    cfg = _get_cfg(tmp_path)
    cfg["agent"]["class"] = "HAPPO"
    with pytest.raises(ValueError, match="not supported in the runner cfg"):
        Runner(_get_multi_agent_env(), cfg)

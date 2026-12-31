import hypothesis
import hypothesis.strategies as st
import pytest

import dataclasses
import gymnasium

import torch

from skrl.agents.torch.trpo import TRPO as Agent
from skrl.agents.torch.trpo import TRPO_CFG as AgentCfg
from skrl.agents.torch.trpo import TRPO_RNN
from skrl.memories.torch import RandomMemory
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.resources.schedulers.torch import KLAdaptiveLR
from skrl.trainers.torch import SequentialTrainer
from skrl.utils.model_instantiators.torch import deterministic_model, gaussian_model, multivariate_gaussian_model

from ...utilities import SingleAgentEnv, check_config_keys, get_test_mixed_precision, is_device_available


@hypothesis.given(
    num_envs=st.integers(min_value=1, max_value=5),
    # agent config
    rollouts=st.integers(min_value=1, max_value=5),
    learning_epochs=st.integers(min_value=1, max_value=5),
    mini_batches=st.integers(min_value=1, max_value=5),
    discount_factor=st.floats(min_value=0, max_value=1),
    gae_lambda=st.floats(min_value=0, max_value=1),
    learning_rate=st.floats(min_value=1.0e-10, max_value=1),
    learning_rate_scheduler=st.one_of(st.none(), st.just(KLAdaptiveLR), st.just(torch.optim.lr_scheduler.ConstantLR)),
    learning_rate_scheduler_kwargs_value=st.floats(min_value=0.1, max_value=1),
    observation_preprocessor=st.one_of(st.none(), st.just(RunningStandardScaler)),
    state_preprocessor=st.one_of(st.none(), st.just(RunningStandardScaler)),
    value_preprocessor=st.one_of(st.none(), st.just(RunningStandardScaler)),
    grad_norm_clip=st.floats(min_value=0, max_value=1),
    value_loss_scale=st.floats(min_value=0, max_value=1),
    damping=st.floats(min_value=0, max_value=1),
    max_kl_divergence=st.floats(min_value=0, max_value=1),
    conjugate_gradient_steps=st.integers(min_value=1, max_value=5),
    max_backtrack_steps=st.integers(min_value=1, max_value=5),
    accept_ratio=st.floats(min_value=0, max_value=1),
    step_fraction=st.floats(min_value=0, max_value=1),
    rewards_shaper=st.one_of(st.none(), st.just(lambda rewards, *args, **kwargs: 0.5 * rewards)),
    time_limit_bootstrap=st.booleans(),
)
@hypothesis.settings(
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
    deadline=None,
    max_examples=15,
    phases=[hypothesis.Phase.explicit, hypothesis.Phase.reuse, hypothesis.Phase.generate],
)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("asymmetric", [True, False])
@pytest.mark.parametrize("policy_structure", ["GaussianMixin", "MultivariateGaussianMixin"])
def test_agent(
    capsys,
    device,
    num_envs,
    asymmetric,
    # model config
    policy_structure,
    # agent config
    rollouts,
    learning_epochs,
    mini_batches,
    discount_factor,
    gae_lambda,
    learning_rate,
    learning_rate_scheduler,
    learning_rate_scheduler_kwargs_value,
    observation_preprocessor,
    state_preprocessor,
    value_preprocessor,
    grad_norm_clip,
    value_loss_scale,
    damping,
    max_kl_divergence,
    conjugate_gradient_steps,
    max_backtrack_steps,
    accept_ratio,
    step_fraction,
    rewards_shaper,
    time_limit_bootstrap,
):
    # check device availability
    if not is_device_available(device, backend="torch"):
        pytest.skip(f"Device {device} not available")

    # spaces
    observation_space = gymnasium.spaces.Box(low=-1, high=1, shape=(4,))
    state_space = gymnasium.spaces.Box(low=-1, high=1, shape=(5,)) if asymmetric else None
    action_space = gymnasium.spaces.Box(low=-1, high=1, shape=(3,))

    # env
    env = SingleAgentEnv(
        observation_space=observation_space,
        state_space=state_space,
        action_space=action_space,
        num_envs=num_envs,
        device=device,
        ml_framework="torch",
    )

    # models
    network = {
        "policy": [
            {
                "name": "net",
                "input": "OBSERVATIONS",
                "layers": [5],
                "activations": "relu",
            }
        ],
        "value": [
            {
                "name": "net",
                "input": "STATES" if asymmetric else "OBSERVATIONS",
                "layers": [5],
                "activations": "relu",
            }
        ],
    }
    models = {}
    if policy_structure == "GaussianMixin":
        models["policy"] = gaussian_model(
            observation_space=env.observation_space,
            state_space=env.state_space,
            action_space=env.action_space,
            device=env.device,
            network=network["policy"],
            output="ACTIONS",
        )
    elif policy_structure == "MultivariateGaussianMixin":
        models["policy"] = multivariate_gaussian_model(
            observation_space=env.observation_space,
            state_space=env.state_space,
            action_space=env.action_space,
            device=env.device,
            network=network["policy"],
            output="ACTIONS",
        )
    models["value"] = deterministic_model(
        observation_space=env.observation_space,
        state_space=env.state_space,
        action_space=env.action_space,
        device=env.device,
        network=network["value"],
        output="ONE",
    )
    for role, model in models.items():
        model.init_state_dict(role=role)

    # memory
    memory = RandomMemory(memory_size=rollouts, num_envs=env.num_envs, device=env.device)

    # agent
    cfg = {
        "rollouts": rollouts,
        "learning_epochs": learning_epochs,
        "mini_batches": mini_batches,
        "discount_factor": discount_factor,
        "gae_lambda": gae_lambda,
        "learning_rate": learning_rate,
        "learning_rate_scheduler": learning_rate_scheduler,
        "learning_rate_scheduler_kwargs": {},
        "observation_preprocessor": observation_preprocessor,
        "observation_preprocessor_kwargs": {"size": env.observation_space, "device": env.device},
        "state_preprocessor": state_preprocessor,
        "state_preprocessor_kwargs": {"size": env.state_space, "device": env.device},
        "value_preprocessor": value_preprocessor,
        "value_preprocessor_kwargs": {"size": 1, "device": env.device},
        "grad_norm_clip": grad_norm_clip,
        "value_loss_scale": value_loss_scale,
        "damping": damping,
        "max_kl_divergence": max_kl_divergence,
        "conjugate_gradient_steps": conjugate_gradient_steps,
        "max_backtrack_steps": max_backtrack_steps,
        "accept_ratio": accept_ratio,
        "step_fraction": step_fraction,
        "rewards_shaper": rewards_shaper,
        "time_limit_bootstrap": time_limit_bootstrap,
        "experiment": {
            "directory": "",
            "experiment_name": "",
            "write_interval": 0,
            "checkpoint_interval": 0,
            "store_separately": False,
            "wandb": False,
            "wandb_kwargs": {},
        },
    }
    cfg["learning_rate_scheduler_kwargs"][
        "kl_threshold" if learning_rate_scheduler is KLAdaptiveLR else "factor"
    ] = learning_rate_scheduler_kwargs_value
    check_config_keys(cfg, dataclasses.asdict(AgentCfg()))
    check_config_keys(cfg["experiment"], dataclasses.asdict(AgentCfg().experiment))
    agent = Agent(
        models=models,
        memory=memory,
        cfg=cfg,
        observation_space=env.observation_space,
        state_space=env.state_space,
        action_space=env.action_space,
        device=env.device,
    )

    # trainer
    cfg_trainer = {
        "timesteps": int(5 * rollouts),
        "headless": True,
        "disable_progressbar": True,
        "close_environment_at_exit": False,
    }
    trainer = SequentialTrainer(cfg=cfg_trainer, env=env, agents=agent)

    trainer.train()


@pytest.mark.parametrize("agent_cls", [Agent, TRPO_RNN])
def test_equal_advantages_keep_policy_and_train_value(monkeypatch, agent_cls):
    obs_space = gymnasium.spaces.Box(low=-1, high=1, shape=(2,))
    act_space = gymnasium.spaces.Box(low=-1, high=1, shape=(1,))
    network = [{"name": "net", "input": "OBSERVATIONS", "layers": [4], "activations": "tanh"}]
    policy = gaussian_model(
        observation_space=obs_space, action_space=act_space, device="cpu", network=network, output="ACTIONS"
    )
    value = deterministic_model(
        observation_space=obs_space, action_space=act_space, device="cpu", network=network, output="ONE"
    )
    policy.init_state_dict(role="policy")
    value.init_state_dict(role="value")
    memory = RandomMemory(memory_size=1, num_envs=2, device="cpu")
    agent = agent_cls(
        models={"policy": policy, "value": value},
        memory=memory,
        cfg={
            "rollouts": 1,
            "learning_epochs": 1,
            "mini_batches": 1,
            "experiment": {"write_interval": 0, "checkpoint_interval": 0},
        },
        observation_space=obs_space,
        action_space=act_space,
        device="cpu",
    )
    agent.init()
    obs = torch.zeros(2, 2)
    agent._current_next_observations = obs
    agent._current_next_states = None
    with torch.no_grad():
        actions, outputs = policy.act({"observations": obs}, role="policy")
        values, _ = value.act({"observations": obs}, role="value")
        memory.add_samples(
            observations=obs,
            actions=actions,
            log_prob=outputs["log_prob"],
            values=values,
            rewards=values + 1,
            terminated=torch.ones(2, 1, dtype=torch.bool),
            truncated=torch.zeros(2, 1, dtype=torch.bool),
        )
    before = torch.nn.utils.parameters_to_vector(policy.parameters()).detach().clone()
    critic = torch.nn.utils.parameters_to_vector(value.parameters()).detach().clone()
    # A rejected trial can restore the original parameters and hide a NaN.
    act = policy.act

    def checked_act(*args, **kwargs):
        assert torch.isfinite(torch.nn.utils.parameters_to_vector(policy.parameters())).all()
        return act(*args, **kwargs)

    monkeypatch.setattr(policy, "act", checked_act)
    agent.update(timestep=0, timesteps=1)
    torch.testing.assert_close(torch.nn.utils.parameters_to_vector(policy.parameters()), before)
    assert not torch.equal(torch.nn.utils.parameters_to_vector(value.parameters()), critic)

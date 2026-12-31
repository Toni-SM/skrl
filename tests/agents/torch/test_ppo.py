import hypothesis
import hypothesis.strategies as st
import pytest

import dataclasses
import gymnasium

import torch

from skrl.agents.torch.ppo import PPO as Agent
from skrl.agents.torch.ppo import PPO_CFG as AgentCfg
from skrl.agents.torch.ppo import PPO_RNN
from skrl.memories.torch import RandomMemory
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.resources.schedulers.torch import KLAdaptiveLR
from skrl.trainers.torch import SequentialTrainer
from skrl.utils.model_instantiators.torch import (
    categorical_model,
    deterministic_model,
    gaussian_model,
    multivariate_gaussian_model,
    shared_model,
)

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
    ratio_clip=st.floats(min_value=0, max_value=1),
    value_clip=st.floats(min_value=0, max_value=1),
    entropy_loss_scale=st.floats(min_value=0, max_value=1),
    value_loss_scale=st.floats(min_value=0, max_value=1),
    kl_threshold=st.floats(min_value=0, max_value=1),
    rewards_shaper=st.one_of(st.none(), st.just(lambda rewards, *args, **kwargs: 0.5 * rewards)),
    time_limit_bootstrap=st.booleans(),
    mixed_precision=st.booleans(),
)
@hypothesis.settings(
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
    deadline=None,
    max_examples=15,
    phases=[hypothesis.Phase.explicit, hypothesis.Phase.reuse, hypothesis.Phase.generate],
)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("separate", [True, False])
@pytest.mark.parametrize("asymmetric", [True, False])
@pytest.mark.parametrize("policy_structure", ["GaussianMixin", "MultivariateGaussianMixin", "CategoricalMixin"])
def test_agent(
    capsys,
    device,
    num_envs,
    asymmetric,
    # model config
    separate,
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
    ratio_clip,
    value_clip,
    entropy_loss_scale,
    value_loss_scale,
    kl_threshold,
    rewards_shaper,
    time_limit_bootstrap,
    mixed_precision,
):
    # check device availability
    if not is_device_available(device, backend="torch"):
        pytest.skip(f"Device {device} not available")

    # spaces
    observation_space = gymnasium.spaces.Box(low=-1, high=1, shape=(4,))
    state_space = gymnasium.spaces.Box(low=-1, high=1, shape=(5,)) if asymmetric else None
    if policy_structure in ["GaussianMixin", "MultivariateGaussianMixin"]:
        action_space = gymnasium.spaces.Box(low=-1, high=1, shape=(3,))
    elif policy_structure == "CategoricalMixin":
        action_space = gymnasium.spaces.Discrete(3)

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
    if separate:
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
        elif policy_structure == "CategoricalMixin":
            models["policy"] = categorical_model(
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
    else:
        models["policy"] = shared_model(
            observation_space=env.observation_space,
            state_space=env.state_space,
            action_space=env.action_space,
            device=env.device,
            structure=[policy_structure, "DeterministicMixin"],
            parameters=[
                {
                    "network": network["policy"],
                    "output": "ACTIONS",
                },
                {
                    "network": network["value"],
                    "output": "ONE",
                },
            ],
            roles=["policy", "value"],
        )
        models["value"] = models["policy"]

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
        "ratio_clip": ratio_clip,
        "value_clip": value_clip,
        "entropy_loss_scale": entropy_loss_scale,
        "value_loss_scale": value_loss_scale,
        "kl_threshold": kl_threshold,
        "rewards_shaper": rewards_shaper,
        "time_limit_bootstrap": time_limit_bootstrap,
        "mixed_precision": get_test_mixed_precision(mixed_precision),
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

    if policy_structure == "CategoricalMixin":
        try:
            trainer.train()
        except RuntimeError as e:
            error_messages = [
                "probability tensor contains either",
                "invalid multinomial distribution",
            ]
            if not any(message in str(e) for message in error_messages):
                raise e
    else:
        trainer.train()


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("separate", [True, False])
def test_recurrent_state_reset(device: str, separate: bool) -> None:
    """Reset only the environments that ended, including time-limit truncations."""
    if not is_device_available(device, backend="torch"):
        pytest.skip(f"Device {device} not available")

    network = [{"name": "net", "input": "OBSERVATIONS", "layers": [5], "activations": "relu"}]
    policy = deterministic_model(observation_space=2, action_space=1, device=device, network=network, output="ONE")
    value = (
        deterministic_model(observation_space=2, action_space=1, device=device, network=network, output="ONE")
        if separate
        else policy
    )
    agent = PPO_RNN(models={"policy": policy, "value": value}, device=device)
    agent.init()
    agent.training = False
    agent._rnn = True
    agent._rnn_final_states["policy"] = [torch.full((2, 3, 4), i, device=device) for i in (1.0, 2.0)]
    agent._rnn_initial_states["value"] = [torch.full((1, 3, 5), 3.0, device=device)]

    observations = torch.zeros((3, 2), device=device)
    agent.record_transition(
        observations=observations,
        states=None,
        actions=observations[:, :1],
        rewards=observations[:, :1],
        next_observations=observations,
        next_states=None,
        final_observations=observations,
        final_states=None,
        terminated=torch.tensor([[True], [False], [False]], device=device),
        truncated=torch.tensor([[False], [False], [True]], device=device),
        infos={},
        timestep=0,
        timesteps=1,
    )

    expected = torch.tensor([0.0, 1.0, 0.0], device=device).view(1, 3, 1)
    for i, state in enumerate(agent._rnn_initial_states["policy"], start=1):
        torch.testing.assert_close(state, (i * expected).expand(2, 3, 4))
    if separate:
        torch.testing.assert_close(agent._rnn_initial_states["value"][0], (3 * expected).expand(1, 3, 5))
    else:
        assert agent._rnn_initial_states["value"] is agent._rnn_initial_states["policy"]

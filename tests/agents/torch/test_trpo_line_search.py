from typing import Any

import pytest

import importlib
import gymnasium

import torch
from torch.nn.utils import parameters_to_vector

from skrl.agents.torch.trpo import TRPO, TRPO_RNN
from skrl.memories.torch import RandomMemory
from skrl.models.torch import Model
from skrl.utils.model_instantiators.torch import deterministic_model, gaussian_model


@pytest.mark.parametrize("agent_type", [TRPO, TRPO_RNN])
@pytest.mark.parametrize(
    "step_fraction, max_backtrack_steps, expected_restore, expected_steps",
    [
        (1.0, 10, False, 4),
        (1.0, 3, True, 3),
        (0.5, 10, False, 3),
        (0.5, 2, True, 2),
        (0.25, 1, True, 1),
        (0.125, 1, False, 1),
    ],
)
def test_line_search_improvement(
    monkeypatch: pytest.MonkeyPatch,
    agent_type: type[TRPO] | type[TRPO_RNN],
    step_fraction: float,
    max_backtrack_steps: int,
    expected_restore: bool,
    expected_steps: int,
) -> None:
    """Check acceptance against the predicted improvement of each actual candidate step."""
    torch.manual_seed(30)
    observation_space = gymnasium.spaces.Box(-1, 1, shape=(3,))
    action_space = gymnasium.spaces.Box(-1, 1, shape=(2,))
    network = [{"name": "net", "input": "OBSERVATIONS", "layers": [4], "activations": "tanh"}]
    models = {
        "policy": gaussian_model(
            observation_space=observation_space,
            action_space=action_space,
            device="cpu",
            network=network,
            output="ACTIONS",
        ),
        "value": deterministic_model(
            observation_space=observation_space, action_space=action_space, device="cpu", network=network, output="ONE"
        ),
    }
    for role, model in models.items():
        model.init_state_dict(role=role)
    agent = agent_type(
        models=models,
        memory=RandomMemory(memory_size=16, device="cpu"),
        cfg={
            "rollouts": 16,
            "learning_epochs": 1,
            "mini_batches": 1,
            "max_kl_divergence": 1.0,
            "step_fraction": step_fraction,
            "max_backtrack_steps": max_backtrack_steps,
            "accept_ratio": 0.5,
            "experiment": {"write_interval": 0, "checkpoint_interval": 0},
        },
        observation_space=observation_space,
        action_space=action_space,
        device="cpu",
    )
    agent.init()
    agent.enable_training_mode(True)
    observations = torch.randn(1, 3)
    with torch.no_grad():
        for timestep in range(16):
            actions, _ = agent.act(observations, None, timestep=timestep, timesteps=16)
            next_observations = torch.randn(1, 3)
            agent.record_transition(
                observations=observations,
                states=None,
                actions=actions,
                rewards=torch.randn(1, 1),
                next_observations=next_observations,
                next_states=None,
                terminated=torch.zeros(1, 1, dtype=torch.bool),
                truncated=torch.zeros(1, 1, dtype=torch.bool),
                infos={},
                timestep=timestep,
                timesteps=16,
            )
            observations = next_observations

    module = importlib.import_module(agent_type.__module__)
    original_loss = module.surrogate_loss
    initial: dict[str, torch.Tensor] = {}
    ratios: list[float] = []

    def observe_loss(*, policy: Model, **kwargs: Any) -> torch.Tensor:
        loss = original_loss(policy=policy, **kwargs)
        parameters = parameters_to_vector(policy.parameters()).detach().clone()
        if not initial:
            gradients = torch.autograd.grad(loss, policy.parameters(), retain_graph=True)
            initial.update(
                loss=loss.detach().clone(),
                parameters=parameters,
                gradient=torch.cat([gradient.flatten() for gradient in gradients]).detach(),
            )
        else:
            predicted = torch.dot(initial["gradient"], parameters - initial["parameters"])
            ratios.append(((loss.detach() - initial["loss"]) / predicted).item())
        return loss

    monkeypatch.setattr(module, "surrogate_loss", observe_loss)
    agent.update(timestep=16, timesteps=16)
    assert len(ratios) == expected_steps
    parameters = parameters_to_vector(agent.policy.parameters()).detach()
    if expected_restore:
        torch.testing.assert_close(parameters, initial["parameters"], rtol=0, atol=0)
        assert all(ratio < agent.cfg.accept_ratio for ratio in ratios)
    else:
        assert not torch.equal(parameters, initial["parameters"])
        assert ratios[-1] > agent.cfg.accept_ratio

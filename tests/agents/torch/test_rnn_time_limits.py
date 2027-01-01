import pytest

import gymnasium

import torch
import torch.nn as nn

from skrl.agents.torch.a2c import A2C_RNN
from skrl.agents.torch.ppo import PPO_RNN
from skrl.agents.torch.rpo import RPO_RNN
from skrl.agents.torch.trpo import TRPO_RNN
from skrl.memories.torch import RandomMemory
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model


NUM_ENVS = 3


class Policy(GaussianMixin, Model):
    def __init__(self, **kwargs):
        Model.__init__(self, **kwargs)
        GaussianMixin.__init__(self)
        self.gru = nn.GRU(self.num_observations, 4, batch_first=True)
        self.layer = nn.Linear(4, self.num_actions)
        self.log_std = nn.Parameter(torch.zeros(self.num_actions))

    def get_specification(self):
        return {"rnn": {"sequence_length": 1, "sizes": [(1, NUM_ENVS, 4)]}}

    def compute(self, inputs, role):
        output, hidden = self.gru(inputs["observations"].unsqueeze(1), inputs["rnn"][0].contiguous())
        return self.layer(output.squeeze(1)), {"log_std": self.log_std, "rnn": [hidden]}


class Value(DeterministicMixin, Model):
    def __init__(self, **kwargs):
        Model.__init__(self, **kwargs)
        DeterministicMixin.__init__(self)
        self.gru = nn.GRU(self.num_observations, 4, batch_first=True)
        self.layer = nn.Linear(4, 1)
        # constant value function: V(s) = 8
        nn.init.zeros_(self.layer.weight)
        nn.init.constant_(self.layer.bias, 8.0)

    def get_specification(self):
        return {"rnn": {"sequence_length": 1, "sizes": [(1, NUM_ENVS, 4)]}}

    def compute(self, inputs, role):
        output, hidden = self.gru(inputs["observations"].unsqueeze(1), inputs["rnn"][0].contiguous())
        return self.layer(output.squeeze(1)), {"rnn": [hidden]}


@pytest.mark.parametrize("agent_class", [A2C_RNN, PPO_RNN, RPO_RNN, TRPO_RNN])
def test_time_limit_bootstrap(agent_class):
    rollouts = 4
    space = gymnasium.spaces.Box(low=-1, high=1, shape=(2,))
    kwargs = {"observation_space": space, "action_space": space, "device": "cpu"}

    memory = RandomMemory(memory_size=rollouts, num_envs=NUM_ENVS, device="cpu")
    agent = agent_class(
        models={"policy": Policy(**kwargs), "value": Value(**kwargs)},
        memory=memory,
        cfg={
            "rollouts": rollouts,
            "mini_batches": 1,
            "discount_factor": 0.5,
            "gae_lambda": 1.0,
            "time_limit_bootstrap": True,
            "experiment": {"write_interval": 0, "checkpoint_interval": 0},
        },
        **kwargs,
    )
    agent.init()
    agent.enable_training_mode(True)

    # at the second step: the first environment is truncated, the second one is terminated and the third one continues
    for timestep in range(rollouts):
        observations, next_observations = torch.rand(2, NUM_ENVS, 2).unbind()
        with torch.no_grad():
            actions, _ = agent.act(observations, None, timestep=timestep, timesteps=rollouts)
            agent.record_transition(
                observations=observations,
                states=None,
                actions=actions,
                rewards=torch.ones(NUM_ENVS, 1),
                next_observations=next_observations,
                next_states=None,
                final_observations=next_observations,
                final_states=None,
                terminated=torch.tensor([[False], [timestep == 1], [False]]),
                truncated=torch.tensor([[timestep == 1], [False], [False]]),
                infos={},
                timestep=timestep,
                timesteps=rollouts,
            )
        agent.post_interaction(timestep=timestep, timesteps=rollouts)

    # R = 1 + 0.5 * R', where R' is 8 if the episode is truncated (or the rollout ends) and 0 if it is terminated
    returns = torch.tensor(
        [
            [3.5, 1.5, 2.375],
            [5.0, 1.0, 2.75],
            [3.5, 3.5, 3.5],
            [5.0, 5.0, 5.0],
        ]
    )
    torch.testing.assert_close(memory.get_tensor_by_name("returns").squeeze(-1), returns)

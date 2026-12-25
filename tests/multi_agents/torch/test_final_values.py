import pytest

import gymnasium

import torch
import torch.nn as nn

from skrl.memories.torch import RandomMemory
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.multi_agents.torch.haa2c import HAA2C
from skrl.multi_agents.torch.had3qn import HAD3QN
from skrl.multi_agents.torch.haddpg import HADDPG
from skrl.multi_agents.torch.happo import HAPPO
from skrl.multi_agents.torch.hasac import HASAC
from skrl.multi_agents.torch.hatd3 import HATD3
from skrl.multi_agents.torch.hatrpo import HATRPO
from skrl.multi_agents.torch.ippo import IPPO
from skrl.multi_agents.torch.maddpg import MADDPG
from skrl.multi_agents.torch.mappo import MAPPO
from skrl.multi_agents.torch.matd3 import MATD3


NUM_ENVS = 2
AGENTS = ["agent_0", "agent_1"]
SPACE = gymnasium.spaces.Box(low=-1, high=1, shape=(1,))
EXPERIMENT = {"write_interval": 0, "checkpoint_interval": 0}


class _Policy(GaussianMixin, Model):
    def __init__(self):
        Model.__init__(self, observation_space=SPACE, state_space=SPACE, action_space=SPACE, device="cpu")
        GaussianMixin.__init__(self)
        self.net = nn.Linear(1, 1)
        self.log_std = nn.Parameter(torch.zeros(1))

    def compute(self, inputs, role):
        return self.net(inputs["observations"]), {"log_std": self.log_std}


class _Value(DeterministicMixin, Model):
    """Value model whose output is the sum of the observation and the state."""

    def __init__(self):
        Model.__init__(self, observation_space=SPACE, state_space=SPACE, action_space=SPACE, device="cpu")
        DeterministicMixin.__init__(self)
        self.scale = nn.Parameter(torch.ones(1))

    def compute(self, inputs, role):
        return self.scale * (inputs["observations"] + inputs["states"]), {}


def _values(value):
    """Create a different value for each agent (offset by the agent's index), to detect mix-ups between agents."""
    return {uid: torch.full((NUM_ENVS, 1), float(value + i)) for i, uid in enumerate(AGENTS)}


def _record(agent, *, truncated):
    """Record a transition whose final observations/states differ from the next ones."""
    flags = torch.tensor(truncated).view(-1, 1)
    agent.record_transition(
        observations=_values(0),
        states=_values(0),
        actions=_values(0),
        rewards=_values(1),
        next_observations=_values(10),
        next_states=_values(20),
        final_observations=_values(3),
        final_states=_values(4),
        terminated={uid: torch.zeros(NUM_ENVS, 1, dtype=torch.bool) for uid in AGENTS},
        truncated={uid: flags for uid in AGENTS},
        infos={},
        timestep=0,
        timesteps=1,
    )


def _create(cls, models, cfg, *, action_space=SPACE):
    spaces = {uid: SPACE for uid in AGENTS}
    agent = cls(
        possible_agents=AGENTS,
        models=models,
        memories={uid: RandomMemory(memory_size=2, num_envs=NUM_ENVS, device="cpu") for uid in AGENTS},
        cfg={**cfg, "experiment": EXPERIMENT},
        observation_spaces=spaces,
        state_spaces=spaces,
        action_spaces={uid: action_space for uid in AGENTS},
        device="cpu",
    )
    agent.init()
    agent.enable_training_mode(True)
    return agent


@pytest.mark.parametrize("cls", [IPPO, MAPPO, HAPPO, HAA2C, HATRPO])
def test_on_policy_bootstrap_from_final_values(cls):
    models = {uid: {"policy": _Policy(), "value": _Value()} for uid in AGENTS}
    agent = _create(cls, models, {"rollouts": 2, "time_limit_bootstrap": True, "discount_factor": 0.5})
    agent.act(_values(0), _values(0), timestep=0, timesteps=1)
    _record(agent, truncated=[True, False])
    for uid in AGENTS:
        # reward + discount_factor * (final_observation + final_state), only for the truncated environment
        expected = _values(1)[uid]
        expected[0] += 0.5 * (_values(3)[uid] + _values(4)[uid])[0]
        torch.testing.assert_close(agent.memories[uid].get_tensor_by_name("rewards")[0], expected)


@pytest.mark.parametrize("cls", [HADDPG, MADDPG, HATD3, MATD3, HASAC, HAD3QN])
def test_off_policy_store_final_values(cls):
    action_space = gymnasium.spaces.Discrete(2) if cls is HAD3QN else SPACE
    agent = _create(cls, {uid: {} for uid in AGENTS}, {}, action_space=action_space)
    _record(agent, truncated=[True, False])
    for uid in AGENTS:
        memory = agent.memories[uid]
        torch.testing.assert_close(memory.get_tensor_by_name("next_observations")[0], _values(3)[uid])
        torch.testing.assert_close(memory.get_tensor_by_name("next_states")[0], _values(4)[uid])

from unittest.mock import Mock

import torch

from skrl.multi_agents.torch.had3qn import HAD3QN


def test_eval_skips_warmup_and_per_agent_exploration() -> None:
    agents = ["a", "b"]
    agent = HAD3QN(
        possible_agents=agents,
        models={uid: {} for uid in agents},
        device="cpu",
        cfg={"random_timesteps": 1, "exploration_scheduler": {"a": None, "b": lambda *_: 1.0}},
    )
    agent.init()
    for uid in agents:
        agent.q_networks[uid] = Mock()
        agent.q_networks[uid].act.return_value = torch.tensor([[0.0, 1.0]]), {}
        agent.q_networks[uid].random_act.return_value = torch.tensor([[0]]), {}

    observations = {uid: torch.zeros(1, 1) for uid in agents}
    states = {uid: None for uid in agents}
    agent.enable_training_mode(False)
    for timestep in (0, 1):
        actions, _ = agent.act(observations, states, timestep=timestep, timesteps=2)
        assert [actions[uid].item() for uid in agents] == [1, 1]

    agent.enable_training_mode(True)
    for timestep, expected in enumerate([[0, 0], [1, 0]]):
        actions, _ = agent.act(observations, states, timestep=timestep, timesteps=2)
        assert [actions[uid].item() for uid in agents] == expected

from datetime import timedelta
from pathlib import Path

import pytest
from gymnasium import spaces

import torch
import torch.multiprocessing as mp

from skrl import config
from skrl.agents.torch.ppo import PPO
from skrl.memories.torch import RandomMemory
from skrl.utils.model_instantiators.torch import deterministic_model, gaussian_model


def _run_ppo(rank: int, rendezvous: str) -> None:
    torch.distributed.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15)
    )
    try:
        torch.manual_seed(0)
        space = spaces.Box(-1, 1, shape=(1,))
        network = [{"name": "net", "input": "OBSERVATIONS", "layers": [4], "activations": "relu"}]
        kwargs = dict(observation_space=space, action_space=space, device="cpu")
        policy = gaussian_model(**kwargs, network=network, output="ACTIONS")
        value = deterministic_model(**kwargs, network=network, output="ONE")
        policy.init_state_dict(role="policy")
        value.init_state_dict(role="value")
        memory = RandomMemory(memory_size=1, num_envs=2, device="cpu")
        agent = PPO(
            **kwargs,
            models={"policy": policy, "value": value},
            memory=memory,
            cfg={"rollouts": 1, "learning_epochs": 1, "mini_batches": 1, "kl_threshold": 0.1},
        )
        agent.init()
        agent.enable_training_mode()
        observations = torch.tensor([[0.0], [1.0]])
        done = torch.zeros_like(observations, dtype=torch.bool)
        with torch.no_grad():
            actions, _ = agent.act(observations, None, timestep=0, timesteps=1)
            agent.record_transition(
                observations=observations,
                states=None,
                actions=actions,
                rewards=observations,
                next_observations=observations,
                next_states=None,
                final_observations=observations,
                final_states=None,
                terminated=done,
                truncated=done,
                infos={},
                timestep=0,
                timesteps=1,
            )
        # Only rank 1 exceeds the local threshold. The global KL is about 0.184.
        memory.get_tensor_by_name("log_prob").add_(rank)
        config.torch._is_distributed = True
        config.torch._world_size = 2
        before = [p.detach().clone() for p in value.parameters()]
        agent.update(timestep=0, timesteps=1)
        for p, original in zip(value.parameters(), before):
            torch.testing.assert_close(p, original)
        # With a threshold above the global mean both ranks must take the step.
        agent.cfg.kl_threshold = 0.25
        agent.update(timestep=0, timesteps=1)
        assert any(not torch.equal(p, original) for p, original in zip(value.parameters(), before))
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(), reason="Gloo is required"
)
def test_ppo_distributed_kl_stopping(tmp_path: Path) -> None:
    mp.spawn(_run_ppo, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)

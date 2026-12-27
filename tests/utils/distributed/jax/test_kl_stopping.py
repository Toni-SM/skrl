import pytest

import multiprocessing as mp
import os
import socket
from unittest.mock import patch
import gymnasium

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import multihost_utils


_GLOO_UNAVAILABLE = 77


def _update_ppo() -> None:
    """Check both sides of the mean KL threshold on this worker."""
    # Set the CPU collective before importing skrl, which initializes distributed JAX.
    jax.config.update("jax_cpu_collectives_implementation", "gloo")
    from skrl import config
    from skrl.agents.jax.ppo import PPO
    from skrl.memories.jax import RandomMemory
    from skrl.models.jax import Model
    from skrl.utils.model_instantiators.jax import deterministic_model, gaussian_model

    try:
        jax.local_devices()
    except RuntimeError as error:
        if "make_gloo_tcp_collectives only implemented for linux" in str(error):
            raise SystemExit(_GLOO_UNAVAILABLE) from error
        raise

    space = gymnasium.spaces.Box(-1, 1, shape=(1,))
    spaces = {"observation_space": space, "action_space": space, "device": "cpu"}
    network = [{"name": "net", "input": "OBSERVATIONS", "layers": [2], "activations": "tanh"}]
    models = {
        "policy": gaussian_model(**spaces, network=network, output="ACTIONS"),
        "value": deterministic_model(**spaces, network=network, output="ONE"),
    }
    for role, model in models.items():
        model.init_state_dict(role=role)
    memory = RandomMemory(memory_size=1, num_envs=2, device="cpu", replacement=False)
    agent = PPO(
        **spaces,
        models=models,
        memory=memory,
        cfg={
            "rollouts": 1,
            "learning_epochs": 1,
            "mini_batches": 1,
            "kl_threshold": 0.08,
            "experiment": {"write_interval": 0, "checkpoint_interval": 0},
        },
    )
    agent.init()
    agent.enable_training_mode()

    observations = jnp.ones((2, 1))
    actions, _ = agent.act(observations, None, timestep=0, timesteps=1)
    agent.record_transition(
        observations=observations,
        states=None,
        actions=actions,
        rewards=jnp.array([[1.0], [2.0]]),
        next_observations=observations,
        next_states=None,
        final_observations=observations,
        final_states=None,
        terminated=jnp.ones_like(observations, dtype=bool),
        truncated=jnp.zeros_like(observations, dtype=bool),
        infos={},
        timestep=0,
        timesteps=1,
    )
    # Log ratios of 0 and -0.75 give local KL estimates of 0 and 0.222, with a mean of 0.111.
    memory.set_tensor_by_name("log_prob", memory.get_tensor_by_name("log_prob") + 0.75 * config.jax.rank)
    optimizer = agent.value_optimizer

    # Fail immediately if a worker enters an unmatched gradient reduction.
    with patch.object(Model, "reduce_parameters", side_effect=AssertionError("Expected both workers to stop")):
        agent.update(timestep=0, timesteps=1)
    assert agent.value_optimizer is optimizer

    # The second threshold exceeds the mean but not the maximum. Both workers must update.
    agent.cfg.kl_threshold = 0.15
    agent.update(timestep=0, timesteps=1)
    assert agent.value_optimizer is not optimizer
    parameters = multihost_utils.process_allgather(agent.value.state_dict.params)
    for leaf in jax.tree.leaves(parameters):
        assert np.isfinite(leaf).all()
        np.testing.assert_array_equal(leaf[0], leaf[1])


def test_distributed_kl_stopping() -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    ctx = mp.get_context("spawn")
    workers = []
    try:
        for rank in range(2):
            # skrl initializes distributed JAX at import time in the spawned process.
            with patch.dict(
                os.environ,
                JAX_PLATFORMS="cpu",
                JAX_NUM_CPU_DEVICES="1",
                JAX_COORDINATOR_ADDR="127.0.0.1",
                JAX_COORDINATOR_BIND_ADDRESS=f"127.0.0.1:{port}",
                JAX_COORDINATOR_PORT=str(port),
                JAX_WORLD_SIZE="2",
                JAX_RANK=str(rank),
                JAX_LOCAL_RANK=str(rank),
            ):
                worker = ctx.Process(target=_update_ppo)
                worker.start()
                workers.append(worker)
        for worker in workers:
            worker.join(timeout=60)
        if all(worker.exitcode == _GLOO_UNAVAILABLE for worker in workers):
            pytest.skip("This jaxlib build only supports Gloo on Linux")
        assert [worker.exitcode for worker in workers] == [0, 0]
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
            worker.join()

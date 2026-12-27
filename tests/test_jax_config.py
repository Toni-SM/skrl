import hypothesis
import hypothesis.strategies as st
import pytest

import os

import jax
import jax.numpy as jnp
import numpy as np

from skrl import _Config, config, logger


@pytest.mark.parametrize("device", [None, "cpu", "cuda", "cuda:0", "cuda:10", "edge-case"])
def test_parse_device(capsys, device):
    target_device = None
    if device in [None, "edge-case"]:
        target_device = jax.devices()[0]
    elif device.startswith("cuda"):
        try:
            index = int(f"{device}:0".split(":")[1])
            target_device = jax.devices("cuda")[index]
        except Exception as e:
            target_device = jax.devices()[0]
    if not target_device:
        target_device = jax.devices(device)[0]

    runtime_device = config.jax.parse_device(device)
    assert runtime_device == target_device


@pytest.mark.parametrize("device", [None, "cpu", "cuda", "cuda:0", "cuda:10", "edge-case"])
def test_device(capsys, device):
    target_device = None
    if device in [None, "edge-case"]:
        target_device = jax.devices()[0]
    elif device.startswith("cuda"):
        try:
            index = int(f"{device}:0".split(":")[1])
            target_device = jax.devices("cuda")[index]
        except Exception as e:
            target_device = jax.devices()[0]
    if not target_device:
        target_device = jax.devices(device)[0]

    # check setter/getter
    config.jax.device = device
    assert config.jax.device == target_device


@hypothesis.given(
    local_rank=st.integers(),
    rank=st.integers(),
    world_size=st.integers(min_value=-1, max_value=1),  # world_size > 1 initializes distributed run
)
@hypothesis.settings(
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
    deadline=None,
    phases=[hypothesis.Phase.explicit, hypothesis.Phase.reuse, hypothesis.Phase.generate],
)
def test_distributed(capsys, local_rank: int, rank: int, world_size: int):
    os.environ["JAX_LOCAL_RANK"] = str(local_rank)
    os.environ["JAX_RANK"] = str(rank)
    os.environ["JAX_WORLD_SIZE"] = str(world_size)
    is_distributed = world_size > 1

    config = _Config()
    assert config.jax.local_rank == local_rank
    assert config.jax.rank == rank
    assert config.jax.world_size == world_size
    assert config.jax.is_distributed == is_distributed
    assert config.jax._device == f"cuda:{local_rank}"


@hypothesis.given(
    key0=st.integers(min_value=0, max_value=2**32 - 1), key1=st.integers(min_value=0, max_value=2**32 - 1)
)
@hypothesis.settings(
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
    deadline=None,
    phases=[hypothesis.Phase.explicit, hypothesis.Phase.reuse, hypothesis.Phase.generate],
)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_key(capsys, device: str, key0: int, key1: int):
    config.jax.device = device
    assert isinstance(config.jax.key, jax.Array)
    assert config.jax.key.device == config.jax.device

    # integer
    config.jax.key = key0
    assert isinstance(config.jax.key, jax.Array)
    assert config.jax.key.device == config.jax.device
    assert (config.jax.key == jnp.array([0, key0], dtype=jnp.uint32, device=config.jax.device)).all()

    # NumPy array
    config.jax.key = np.array([key0, key1], dtype=np.uint32)
    assert isinstance(config.jax.key, jax.Array)
    assert config.jax.key.device == config.jax.device
    assert (config.jax.key == jnp.array([0, key1], dtype=jnp.uint32, device=config.jax.device)).all()

    # JAX array
    config.jax.key = jnp.array([key0, key1], dtype=jnp.uint32, device=config.jax.device)
    assert isinstance(config.jax.key, jax.Array)
    assert config.jax.key.device == config.jax.device
    assert (config.jax.key == jnp.array([key0, key1], dtype=jnp.uint32, device=config.jax.device)).all()


@pytest.fixture
def reset_config(monkeypatch):
    # isolate the test from the global configuration (and vice versa)
    monkeypatch.setattr(config.jax, "_key", np.array([0, 0], dtype=np.uint32))
    monkeypatch.setattr(config.jax, "_key_count", 0)
    monkeypatch.setattr(config.jax, "_uncommitted_key", None)
    monkeypatch.setattr(config.jax, "_device", config.jax._device)


@pytest.mark.parametrize("make_key", [np.int64, jax.random.PRNGKey, jax.random.key])
def test_generate_key(monkeypatch, reset_config, make_key):
    def get_keys(seed):
        config.jax.key = make_key(seed)
        return [
            jax.random.key_data(key).tolist()
            for key in (config.jax.key, *[config.jax.generate_key() for _ in range(3)])
        ]

    # different keys, in a sequence that is restarted when setting the key
    keys = get_keys(42)
    assert len(np.unique(keys + get_keys(43), axis=0)) == 8
    assert get_keys(42) == keys

    # calling it under JIT logs a warning, since the key is constant for the compiled function
    warnings = []
    monkeypatch.setattr(logger, "warning", warnings.append)
    jax.jit(lambda x: x + jax.random.normal(config.jax.generate_key()))(1.0)
    assert len(warnings) == 1 and "PRNG" in warnings[0]
    assert not isinstance(config.jax.generate_key(), jax.core.Tracer)


@pytest.mark.parametrize("make_key", [np.int64, jax.random.PRNGKey, jax.random.key])
def test_key_device(reset_config, make_key):
    @jax.jit
    def read_key_and_set_device(x):
        config.jax.key
        config.jax.device = "cpu"
        return x

    for key_device in jax.devices("cpu") + jax.devices():
        with jax.default_device(key_device):
            key = make_key(42)
        config.jax.key = key if isinstance(key, np.integer) else jax.device_put(key, key_device)
        previous_key = config.jax.generate_key()
        read_key_and_set_device.clear_cache()
        read_key_and_set_device(1)
        # the key's value is preserved, and it can be used along with data in any device
        assert jax.random.key_data(config.jax.key).tolist() == [0, 42]
        next_key = config.jax.generate_key()
        assert config.jax.key.device == next_key.device == config.jax.device
        # setting the device does not restart the sequence
        assert jax.random.key_data(next_key).tolist() != jax.random.key_data(previous_key).tolist()
        for key in (config.jax.key, previous_key, next_key):
            for data_device in jax.devices("cpu") + jax.devices():
                jax.random.normal(key) + jax.device_put(np.ones(3), data_device)

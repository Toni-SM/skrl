import pytest

import jax

from skrl.utils.framework.jax.ops import split_key


@pytest.mark.parametrize("under_jit", [False, True])
@pytest.mark.parametrize("make_key", [jax.random.PRNGKey, jax.random.key])
def test_split_key(make_key, under_jit):
    key = make_key(42)
    for kwargs in [{}, {"num": 1}, {"num": 5}]:
        split = lambda key: split_key(key, **kwargs)
        keys = (jax.jit(split) if under_jit else split)(key)
        # same result as JAX, but as a tuple
        assert isinstance(keys, tuple)
        assert all(k.dtype == key.dtype for k in keys)
        target = jax.random.key_data(jax.random.split(key, **kwargs)).tolist()
        assert [jax.random.key_data(k).tolist() for k in keys] == target

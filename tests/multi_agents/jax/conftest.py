import pytest

import gc

import jax


@pytest.fixture(autouse=True)
def clear_jax_caches():
    """Release compiled XLA executables after each test.

    Hypothesis generates many different shapes/configurations per test, each of which triggers new JIT compilations.
    Accumulating them in a single process crashed (segmentation fault in XLA backend compilation) on CI runners.
    """
    yield
    jax.clear_caches()
    gc.collect()

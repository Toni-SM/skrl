import functools

import jax

from skrl.utils.framework.jax.types import Tensor


__all__ = ["split_key"]


@functools.partial(jax.jit, static_argnames=("num",))
def split_key(key: Tensor, num: int = 2) -> tuple[Tensor, ...]:
    """Split a pseudo-random number generator (PRNG) key into independent keys.

    This function is a JIT-compiled version of :py:func:`jax.random.split` that returns the keys as a tuple.

    :param key: PRNG key (raw or typed). It should not be used again after splitting it.
    :param num: Number of keys to generate.

    :return: PRNG keys.

    Example::

        >>> network_key, sampling_key = split_key(config.jax.generate_key())
    """
    return tuple(jax.random.split(key, num))

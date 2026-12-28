from __future__ import annotations

from typing import TYPE_CHECKING, Any

import logging
import os
import sys

import numpy as np


if TYPE_CHECKING:
    import jax
    import torch
    import warp


__all__ = ["__version__", "logger", "config"]


# read library version from metadata
try:
    import importlib.metadata

    __version__ = importlib.metadata.version("skrl")
except ImportError:
    __version__ = "unknown"


# logger with format
class _Formatter(logging.Formatter):
    _format = "[%(name)s:%(levelname)s] %(message)s"
    _formats = {
        logging.DEBUG: f"\x1b[38;20m{_format}\x1b[0m",
        logging.INFO: f"\x1b[38;20m{_format}\x1b[0m",
        logging.WARNING: f"\x1b[33;20m{_format}\x1b[0m",
        logging.ERROR: f"\x1b[31;20m{_format}\x1b[0m",
        logging.CRITICAL: f"\x1b[31;1m{_format}\x1b[0m",
    }

    def format(self, record):
        return logging.Formatter(self._formats.get(record.levelno)).format(record)


_handler = logging.StreamHandler()
_handler.setLevel(logging.DEBUG)
_handler.setFormatter(_Formatter())

logger = logging.getLogger("skrl")
logger.setLevel(logging.DEBUG)
logger.addHandler(_handler)


# machine learning framework configuration
class _Config(object):
    def __init__(self) -> None:
        """Machine learning framework specific configuration."""

        class PyTorch(object):
            def __init__(self) -> None:
                """PyTorch configuration."""
                self._key = 0
                # torch.distributed config
                self._local_rank = int(os.getenv("LOCAL_RANK", "0"))
                self._rank = int(os.getenv("RANK", "0"))
                self._world_size = int(os.getenv("WORLD_SIZE", "1"))
                self._is_distributed = self._world_size > 1
                # device
                self._device = f"cuda:{self._local_rank}"

                # set up distributed runs
                if self._is_distributed:
                    import torch

                    logger.info(
                        f"Distributed (rank: {self._rank}, local rank: {self._local_rank}, world size: {self._world_size})"
                    )
                    torch.distributed.init_process_group("nccl", rank=self._rank, world_size=self._world_size)
                    torch.cuda.set_device(self._local_rank)

            @staticmethod
            def parse_device(device: str | torch.device | None, validate: bool = True) -> torch.device:
                """Parse the input device and return a :py:class:`~torch.device` instance.

                :param device: Device specification. If the specified device is ``None`` or it cannot be resolved,
                    the default available device will be returned instead.
                :param validate: Whether to check that the specified device is valid. Since PyTorch does not check if
                    the specified device index is valid, a tensor is created for the verification.

                :return: PyTorch device.
                """
                import torch

                _device = None
                if isinstance(device, torch.device):
                    _device = device
                elif isinstance(device, str):
                    try:
                        _device = torch.device(device)
                    except RuntimeError as e:
                        logger.warning(f"Invalid device specification ({device}): {e}")
                if _device is None:
                    _device = torch.device(
                        "cuda:0" if torch.cuda.is_available() else "cpu"
                    )  # torch.get_default_device() was introduced in version 2.3.0
                # validate device
                if validate:
                    try:
                        torch.zeros((1,), device=_device)
                    except Exception as e:
                        logger.warning(f"Invalid device specification ({device}): {e}")
                        _device = PyTorch.parse_device(None)
                return _device

            @property
            def device(self) -> torch.device:
                """Default device.

                The default device, unless specified, is ``cuda:0`` (or ``cuda:LOCAL_RANK`` in a distributed environment)
                if CUDA is available, ``cpu`` otherwise.
                """
                self._device = self.parse_device(self._device, validate=False)
                return self._device

            @device.setter
            def device(self, device: str | torch.device) -> None:
                self._device = device

            @property
            def key(self) -> int:
                """Pseudo-random number generator (PRNG) key."""
                return self._key

            @key.setter
            def key(self, value: int) -> None:
                self._key = value

            @property
            def local_rank(self) -> int:
                """The rank of the worker/process (e.g.: GPU) within a local worker group (e.g.: node).

                This property reads from the ``LOCAL_RANK`` environment variable (``0`` if it doesn't exist).

                Read-only attribute.
                """
                return self._local_rank

            @property
            def rank(self) -> int:
                """The rank of the worker/process (e.g.: GPU) within a worker group (e.g.: across all nodes).

                This property reads from the ``RANK`` environment variable (``0`` if it doesn't exist).

                Read-only attribute.
                """
                return self._rank

            @property
            def world_size(self) -> int:
                """The total number of workers/process (e.g.: GPUs) in a worker group (e.g.: across all nodes).

                This property reads from the ``WORLD_SIZE`` environment variable (``1`` if it doesn't exist).

                Read-only attribute.
                """
                return self._world_size

            @property
            def is_distributed(self) -> bool:
                """Whether if running in a distributed environment.

                This property is ``True`` when the PyTorch's distributed environment variable ``WORLD_SIZE > 1``.

                Read-only attribute.
                """
                return self._is_distributed

        class JAX(object):
            def __init__(self) -> None:
                """JAX configuration."""
                self._key: int | np.ndarray | jax.Array = 0
                self._key_count = 0  # number of keys generated from the current key (see `generate_key`)
                self._uncommitted_key: jax.Array | None = None  # uncommitted copy of the key (see `generate_key`)
                self._fold_in: Any = None  # compiled function (see `generate_key`)
                # distributed config (based on torch.distributed, since JAX doesn't implement it)
                # JAX doesn't automatically start multiple processes from a single program invocation
                # https://jax.readthedocs.io/en/latest/multi_process.html#launching-jax-processes
                self._local_rank = int(os.getenv("JAX_LOCAL_RANK", "0"))
                self._rank = int(os.getenv("JAX_RANK", "0"))
                self._world_size = int(os.getenv("JAX_WORLD_SIZE", "1"))
                self._coordinator_address = (
                    os.getenv("JAX_COORDINATOR_ADDR", "127.0.0.1") + ":" + os.getenv("JAX_COORDINATOR_PORT", "1234")
                )
                self._is_distributed = self._world_size > 1
                # device
                self._device = f"cuda:{self._local_rank}"

                # set up distributed runs
                if self._is_distributed:
                    import jax

                    logger.info(
                        f"Distributed (rank: {self._rank}, local rank: {self._local_rank}, world size: {self._world_size})"
                    )
                    jax.distributed.initialize(
                        coordinator_address=self._coordinator_address,
                        num_processes=self._world_size,
                        process_id=self._rank,
                        local_device_ids=self._local_rank,
                    )
                    # get the device local to process
                    try:
                        self._device = jax.local_devices(process_index=self._rank)[0]
                        logger.info(f"Using device local to process with index/rank {self._rank} ({self._device})")
                    except Exception as e:
                        logger.warning(f"Failed to get the device local to process with index/rank {self._rank}: {e}")

            def _uncommit_key(self, key: jax.Array) -> jax.Array:
                """Get a copy of the PRNG key, in the default device, that is not committed to any device.

                Committed keys can only be used along with data (e.g.: models' parameters) in the same device.

                :param key: PRNG key (raw or typed).

                :return: PRNG key.
                """
                import jax

                # evaluate eagerly to avoid returning a tracer if called under JIT
                with jax.ensure_compile_time_eval(), jax.default_device(self.device):
                    if jax.numpy.issubdtype(key.dtype, jax.dtypes.prng_key):
                        data = jax.numpy.asarray(jax.device_get(jax.random.key_data(key)))
                        return jax.random.wrap_key_data(data, impl=jax.random.key_impl(key))
                    return jax.numpy.asarray(jax.device_get(key))

            @staticmethod
            def parse_device(device: str | jax.Device | None) -> jax.Device:
                """Parse the input device and return a :py:class:`~jax.Device` instance.

                .. hint::

                    This function supports the PyTorch-like ``"type:ordinal"`` string specification (e.g.: ``"cuda:0"``).

                .. warning::

                    This method returns (forces to use) the device local to process in a distributed environment.

                :param device: Device specification. If the specified device is ``None`` or it cannot be resolved,
                    the default available device will be returned instead.

                :return: JAX Device.
                """
                import jax

                # force the use of the device local to process in distributed runs
                if config.jax.is_distributed:
                    try:
                        return jax.local_devices(process_index=config.jax.rank)[0]
                    except Exception as e:
                        logger.warning(
                            f"Failed to get the device local to process with index/rank {config.jax.rank}: {e}"
                        )

                if isinstance(device, jax.Device):
                    return device
                elif isinstance(device, str):
                    device_type, device_index = f"{device}:0".split(":")[:2]
                    try:
                        return jax.devices(device_type)[int(device_index)]
                    except (RuntimeError, IndexError) as e:
                        logger.warning(f"Invalid device specification ({device}): {e}")
                return jax.devices()[0]

            @property
            def device(self) -> jax.Device:
                """Default device.

                The default device, unless specified, is ``cuda:0`` if CUDA is available, ``cpu`` otherwise.
                However, in a distributed environment, it is the device local to process with index ``JAX_RANK``.
                """
                self._device = self.parse_device(self._device)
                return self._device

            @device.setter
            def device(self, device: str | jax.Device) -> None:
                self._device = device
                if not isinstance(self._key, (int, np.ndarray)):
                    self._key = self._uncommit_key(self._key)
                self._uncommitted_key = None

            @property
            def key(self) -> jax.Array:
                """Pseudo-random number generator (PRNG) key.

                Numeric seeds use the configured random implementation. Arrays retain their full key data.

                .. note::

                    Do not use this key directly to generate random numbers, use :py:meth:`generate_key` instead.
                    Setting this property restarts the sequence of keys returned by :py:meth:`generate_key`. Therefore,
                    set it (e.g.: seed) once, before creating the models and noises.
                """
                if isinstance(self._key, (int, np.ndarray)):
                    try:
                        import jax

                        # evaluate eagerly to avoid storing a tracer if the key is first read under JIT
                        with jax.ensure_compile_time_eval(), jax.default_device(self.device):
                            if isinstance(self._key, int):
                                self._key = jax.random.PRNGKey(self._key)
                            else:
                                self._key = jax.numpy.asarray(self._key)
                    except ImportError:
                        pass
                return self._key

            @key.setter
            def key(self, value: int | float | np.ndarray | jax.Array) -> None:
                if isinstance(value, (np.integer, np.floating)):
                    value = value.item()  # out-of-range Python scalars raise an exception instead of wrapping around
                if isinstance(value, (int, float)):
                    value = np.asarray(value, dtype=np.uint32).item()
                self._key = value
                self._uncommitted_key = None
                self._key_count = 0

            def generate_key(self) -> jax.Array:
                """Generate a new pseudo-random number generator (PRNG) key.

                A different key, derived from :py:attr:`key`, is returned on each call.
                The sequence of keys is the same for a given :py:attr:`key`, and it is restarted when the latter is set.

                .. warning::

                    This method must be called outside JIT-compiled functions. Otherwise, the key will be a constant
                    for the compiled function, and the same random numbers will be generated on each call.
                    Pass the key as an argument to the compiled function instead.

                :return: PRNG key.

                Example::

                    >>> # sample different actions on each call of a JIT-compiled function
                    >>> compiled_function(model.state_dict, {**inputs, "key": config.jax.generate_key()})
                """
                import jax

                if self._uncommitted_key is None:
                    self._uncommitted_key = self._uncommit_key(self.key)
                if self._fold_in is None:
                    self._fold_in = jax.jit(jax.random.fold_in)
                self._key_count += 1
                with jax.default_device(self.device):
                    key = self._fold_in(self._uncommitted_key, self._key_count)
                # the key only depends on constants: it is a tracer only if generated within a compiled function
                if isinstance(key, jax.core.Tracer):
                    logger.warning(
                        "PRNG key generated within a JIT-compiled function: the same random numbers will be generated "
                        "on each call. Pass a different key (`config.jax.generate_key()`) as an argument instead"
                    )
                return key

            @property
            def local_rank(self) -> int:
                """The rank of the worker/process (e.g.: GPU) within a local worker group (e.g.: node).

                This property reads from the ``JAX_LOCAL_RANK`` environment variable (``0`` if it doesn't exist).

                Read-only attribute.
                """
                return self._local_rank

            @property
            def rank(self) -> int:
                """The rank of the worker/process (e.g.: GPU) within a worker group (e.g.: across all nodes).

                This property reads from the ``JAX_RANK`` environment variable (``0`` if it doesn't exist).

                Read-only attribute.
                """
                return self._rank

            @property
            def world_size(self) -> int:
                """The total number of workers/process (e.g.: GPUs) in a worker group (e.g.: across all nodes).

                This property reads from the ``JAX_WORLD_SIZE`` environment variable (``1`` if it doesn't exist).

                Read-only attribute.
                """
                return self._world_size

            @property
            def coordinator_address(self) -> str:
                """IP address and port where process 0 will start a JAX service.

                This property reads from the ``JAX_COORDINATOR_ADDR:JAX_COORDINATOR_PORT`` environment variables
                (``127.0.0.1:1234`` if they don't exist).

                Read-only attribute.
                """
                return self._coordinator_address

            @property
            def is_distributed(self) -> bool:
                """Whether if running in a distributed environment.

                This property is ``True`` when the JAX's distributed environment variable ``JAX_WORLD_SIZE > 1``.

                Read-only attribute.
                """
                return self._is_distributed

        class Warp(object):
            def __init__(self) -> None:
                """Warp configuration."""
                self._key = 0
                # device
                self._device = "cuda:0"
                # kernel-related config
                self.tiled = True
                self.block_dim = 128
                self.tile_dim_0 = 32
                self.tile_dim_1 = 32
                self.tile_dim_2 = 32

                # init Warp (don't import if it hasn't been imported)
                if "warp" in sys.modules:
                    import warp as wp

                    wp.init()

            @staticmethod
            def parse_device(device: str | warp.Device | None) -> warp.Device:
                """Parse the input device and return a :py:class:`~warp.Device` instance.

                :param device: Device specification. If the specified device is ``None`` or it cannot be resolved,
                    the default available device will be returned instead.

                :return: Warp Device.
                """
                import warp as wp

                if isinstance(device, wp.Device):
                    return device
                elif isinstance(device, str):
                    try:
                        return wp.get_device(device)
                    except ValueError as e:
                        logger.warning(f"Invalid device specification ({device}): {e}")
                return wp.get_device()

            @property
            def device(self) -> warp.Device:
                """Default device.

                The default device, unless specified, is ``cuda`` if CUDA is available, ``cpu`` otherwise.
                """
                self._device = self.parse_device(self._device)
                return self._device

            @device.setter
            def device(self, device: str | warp.Device) -> None:
                self._device = device

            @property
            def key(self) -> int:
                """Pseudo-random number generator (PRNG) key."""
                return self._key

            @key.setter
            def key(self, value: int) -> None:
                self._key = value

        self.jax = JAX()
        self.warp = Warp()
        self.torch = PyTorch()


config = _Config()

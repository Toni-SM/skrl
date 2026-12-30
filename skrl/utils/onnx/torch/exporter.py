from __future__ import annotations

from typing import Any

import copy
import os
import gymnasium
from packaging import version

import numpy as np
import torch

from skrl import config, logger
from skrl.models.torch import CategoricalMixin, DeterministicMixin, Model, MultiCategoricalMixin
from skrl.utils.framework.torch.types import Device, Tensor
from skrl.utils.spaces.torch import flatten_tensorized_space, sample_space, tensorize_space


def export_policy_to_onnx(
    policy: Model,
    *,
    path: str,
    filename: str = "policy.onnx",
    inputs: dict[str, Any] | None = None,
    observation_preprocessor: torch.nn.Module | None = None,
    state_preprocessor: torch.nn.Module | None = None,
    stochastic_evaluation: bool = False,
    device: Device = "cpu",
    **kwargs: Any,
) -> None:
    """Export a policy, together with its preprocessors, to an ONNX file.

    The exported model maps a batch of (flattened) ``observations``, and ``states`` if the policy defines a state space,
    to ``actions``. For recurrent policies, the RNN states are both inputs (``rnn_0_in``, ``rnn_1_in``, ...)
    and outputs (``rnn_0_out``, ``rnn_1_out``, ...) of the exported model.
    The given policy and preprocessors are not modified.

    .. note::

        This function requires PyTorch 2.8 or later, since previous versions may use TorchScript to export the model.

    :param policy: Policy to be exported.
    :param path: Directory where the file will be saved. It will be created if it does not exist.
    :param filename: Name of the file.
    :param inputs: Example of the policy inputs used to trace the policy. The most common keys are:

        - ``"observations"``: flattened (and non-preprocessed) observations of the environment,
          with shape ``(batch size, size of the space)``.
          If not specified, they are created according to the policy's observation space.
        - ``"states"``: flattened (and non-preprocessed) states of the environment,
          with shape ``(batch size, size of the space)``.
          If not specified, they are created according to the policy's state space (if any).
        - ``"rnn"``: list of RNN states, with shape ``(number of layers, batch size, number of features)``.
          If not specified, they are created according to the policy's specification (if any).

        For any other key, tensors (whose first dimension must be the batch size) are inputs of the exported model,
        while the remaining values, including containers of tensors, are constants (used as they are).
        NumPy arrays are not supported. The ``"taken_actions"`` key is ignored.
    :param observation_preprocessor: Observation preprocessor. If not specified, the observations are not preprocessed.
    :param state_preprocessor: State preprocessor. If not specified, the states are not preprocessed.
    :param stochastic_evaluation: Whether to export the (sampled) actions rather than the mean actions
        for stochastic policies.
    :param device: Device on which the policy is exported.
    :param kwargs: Additional keyword arguments for :py:func:`torch.onnx.export`
        (e.g. ``opset_version``, 18 by default).
        The ``dynamo`` argument cannot be specified, since it is always enabled.

    :raises RuntimeError: If the installed PyTorch version is not supported.
    :raises ValueError: If the policy is not supported, or if the example inputs are not valid or cannot be created.

    Example::

        # export a policy given a sample of its (e.g. composite) observation space
        >>> from skrl.utils.onnx.torch import export_policy_to_onnx
        >>> from skrl.utils.spaces.torch import flatten_tensorized_space, tensorize_space
        >>>
        >>> space = policy.observation_space
        >>> observations = flatten_tensorized_space(tensorize_space(space, space.sample(), device="cpu"))
        >>> export_policy_to_onnx(policy, path="exported", inputs={"observations": observations})
    """
    # compare the release segment only, to support pre-release versions (e.g. 2.8.0a0)
    if version.parse(torch.__version__).release < (2, 8):
        raise RuntimeError(f"Unsupported PyTorch version ({torch.__version__}): PyTorch 2.8 or later is required")

    # split the inputs into the ones of the exported model (tensors) and constants
    tensors, constants = {}, {}
    for name, value in (inputs or {}).items():
        if name == "taken_actions":
            continue
        if isinstance(value, np.ndarray):
            raise ValueError(f"Invalid example input ({name}): NumPy arrays are not supported, use tensors instead")
        is_constant = name not in ("observations", "states", "rnn") and not isinstance(value, torch.Tensor)
        (constants if is_constant else tensors)[name] = value
    exporter = _PolicyExporter(
        policy=policy,
        observation_preprocessor=observation_preprocessor,
        state_preprocessor=state_preprocessor,
        constants=constants,
        stochastic_evaluation=stochastic_evaluation,
        device=device,
    )
    example_inputs = exporter.get_example_inputs(tensors)

    batch_size = torch.export.Dim("batch_size")
    input_names, output_names, dynamic_shapes = [], ["actions"], {}
    input_axes, output_axes = [], [0]  # batch dimensions
    for name, value in example_inputs.items():
        if name == "rnn":
            input_names += [f"rnn_{i}_in" for i in range(len(value))]
            output_names += [f"rnn_{i}_out" for i in range(len(value))]
            dynamic_shapes[name] = [{1: batch_size} for _ in value]
            input_axes += [1] * len(value)
            output_axes += [1] * len(value)
        else:
            input_names.append(name)
            dynamic_shapes[name] = {0: batch_size}
            input_axes.append(0)
    names = input_names + output_names
    duplicated_names = sorted({name for name in names if names.count(name) > 1})
    if duplicated_names:
        raise ValueError(f"Invalid example inputs: reserved names are used ({', '.join(duplicated_names)})")

    # save file
    os.makedirs(path, exist_ok=True)
    options = {
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_shapes": {"inputs": dynamic_shapes},
        "opset_version": 18,
        "external_data": False,
        **kwargs,
    }
    program = torch.onnx.export(
        exporter,
        # specify the inputs by keyword, since PyTorch unpacks a dictionary given as the last positional argument
        kwargs={"inputs": example_inputs},
        f=os.path.join(path, filename),
        dynamo=True,
        **options,
    )

    # PyTorch does not raise an error if the policy forces a batch size
    if program is not None and "dynamic_shapes" not in kwargs:
        graph = program.model.graph
        items = [*zip(graph.inputs, input_axes), *zip(graph.outputs, output_axes)]
        if any(item.shape is not None and isinstance(item.shape[axis], int) for item, axis in items):
            logger.warning(
                f"The exported policy ({type(policy).__name__}) does not support an arbitrary batch size. "
                "Check that the policy does not have operations that depend on a fixed batch size"
            )


class _PolicyExporter(torch.nn.Module):
    def __init__(
        self,
        *,
        policy: Model,
        observation_preprocessor: torch.nn.Module | None,
        state_preprocessor: torch.nn.Module | None,
        constants: dict[str, Any],
        stochastic_evaluation: bool,
        device: Device,
    ) -> None:
        """Self-contained copy of a policy and its preprocessors for inference.

        :param policy: Policy to be exported.
        :param observation_preprocessor: Observation preprocessor.
        :param state_preprocessor: State preprocessor.
        :param constants: Policy inputs with a constant value.
        :param stochastic_evaluation: Whether to return the (sampled) actions rather than the mean actions
            for stochastic policies.
        :param device: Device on which the policy is exported.

        :raises ValueError: If the policy is not supported.
        """
        super().__init__()

        policy = _unwrap_module(policy)
        if isinstance(policy, (CategoricalMixin, MultiCategoricalMixin)):
            if not stochastic_evaluation:
                raise ValueError(
                    f"Unsupported policy ({type(policy).__name__}): categorical policies have no mean actions. "
                    "Enable stochastic evaluation to export the sampled actions"
                )
        elif isinstance(policy, DeterministicMixin) and isinstance(policy.action_space, gymnasium.spaces.Discrete):
            raise ValueError(
                f"Unsupported policy ({type(policy).__name__}): the output of deterministic models "
                "with discrete action spaces (e.g. Q-networks) are not actions"
            )

        self._device = config.torch.parse_device(device)
        self._constants = constants
        self._stochastic_evaluation = stochastic_evaluation

        self._policy = _copy_module(policy, device=self._device)
        self._observation_preprocessor = _copy_module(observation_preprocessor, device=self._device)
        self._state_preprocessor = _copy_module(state_preprocessor, device=self._device)

        self.eval()
        self.requires_grad_(False)

    def get_example_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Get the inputs used to trace the policy.

        :param inputs: Example inputs. The missing observations, states and RNN states are created
            according to the policy's spaces and specification.

        :return: Example inputs. The observations, states and RNN states (if any) are, in that order, the first ones.

        :raises ValueError: If the example inputs are not valid or cannot be created.
        """

        def prepare(value: Tensor, *, dim: int) -> Tensor:
            # ensure a batch size greater than 1, since PyTorch may treat dimensions of size 1 as constants
            value = value.to(self._device)
            return torch.cat([value, value], dim=dim) if batch_size == 1 else value

        inputs = {k: v for k, v in inputs.items() if v is not None}
        self._check_example_inputs(inputs)

        # get batch size
        rnn = inputs.pop("rnn", None)
        batch_sizes = {v.shape[0] for v in inputs.values()} | {v.shape[1] for v in rnn or []}
        if len(batch_sizes) > 1:
            raise ValueError(f"The example inputs have different batch sizes: {sorted(batch_sizes)}")
        batch_size = batch_sizes.pop() if batch_sizes else 2

        # create missing inputs
        observations, states = inputs.pop("observations", None), inputs.pop("states", None)
        if observations is None:
            if not self._policy.num_observations:
                raise ValueError(
                    f"Unsupported observation space ({self._policy.observation_space}): specify example observations"
                )
            observations = self._sample(self._policy.observation_space, batch_size=batch_size)
        if states is None and self._policy.num_states:
            states = self._sample(self._policy.state_space, batch_size=batch_size)
        if rnn is None:
            rnn = [torch.zeros((size[0], batch_size, *size[2:])) for size in self._get_rnn_sizes()]

        example_inputs = {"observations": prepare(observations, dim=0)}
        if states is not None:
            example_inputs["states"] = prepare(states, dim=0)
        if rnn:
            example_inputs["rnn"] = [prepare(item, dim=1) for item in rnn]
        example_inputs.update({k: prepare(v, dim=0) for k, v in inputs.items()})
        return example_inputs

    def _sample(self, space: gymnasium.Space, *, batch_size: int) -> Tensor:
        """Sample a space, processing the samples as the environment wrappers do.

        :param space: Space to sample.
        :param batch_size: Batch size.

        :return: Flattened samples, with the same shape and data type as the ones returned by the environment wrappers.
        """
        samples = sample_space(space, batch_size=batch_size, backend="numpy")
        return flatten_tensorized_space(tensorize_space(space, samples, device=self._device))

    def _get_rnn_sizes(self) -> list[tuple[int, ...]]:
        """Get the size of the RNN states from the policy's specification.

        :return: Size of the RNN states, or an empty list if the policy is not recurrent.
        """
        return self._policy.get_specification().get("rnn", {}).get("sizes", [])

    def _check_example_inputs(self, inputs: dict[str, Any]) -> None:
        """Check the type and shape of the example inputs.

        :param inputs: Example inputs.

        :raises ValueError: If the example inputs are not valid.
        """
        for name, value in inputs.items():
            if name != "rnn" and (not isinstance(value, torch.Tensor) or not value.dim()):
                raise ValueError(f"Invalid example input ({name}): a tensor with a batch dimension is expected")

        # observations and states
        for name, space in (
            ("observations", self._policy.observation_space),
            ("states", self._policy.state_space),
        ):
            if name not in inputs:
                continue
            shape = tuple(inputs[name].shape)
            size = None if space is None else self._sample(space, batch_size=1).shape[1]
            if len(shape) != 2 or (size and shape[1] != size):
                raise ValueError(
                    f"Invalid example input ({name}): a flattened tensor with shape "
                    f"(batch size, {size or 'size of the space'}) is expected. Got shape {shape}"
                )

        # RNN states
        if "rnn" in inputs:
            rnn = inputs["rnn"]
            if not isinstance(rnn, (list, tuple)) or not all(
                isinstance(item, torch.Tensor) and item.dim() == 3 for item in rnn
            ):
                raise ValueError(
                    "Invalid example input (rnn): a list of tensors with shape "
                    "(number of layers, batch size, number of features) is expected"
                )
            # the batch size may differ from the number of environments in the specification
            sizes = [(size[0], size[2]) for size in self._get_rnn_sizes()]
            shapes = [(item.shape[0], item.shape[2]) for item in rnn]
            if sizes and shapes != sizes:
                raise ValueError(
                    "Invalid example input (rnn): the (number of layers, number of features) of the RNN states "
                    f"must be {sizes}, according to the policy's specification. Got {shapes}"
                )

        # PyTorch may export the policy, without errors, to a file that cannot be loaded if the data types are mixed
        dtypes = {parameter.dtype for parameter in self._policy.parameters() if parameter.is_floating_point()}
        for name, value in inputs.items():
            for item in value if name == "rnn" else [value]:
                if dtypes and item.is_floating_point() and item.dtype not in dtypes:
                    logger.warning(
                        f"The data type of the example input ({name}: {item.dtype}) differs from the policy's one "
                        f"({', '.join(sorted(map(str, dtypes)))}). The exported file may not be valid"
                    )

    def forward(self, inputs: dict[str, Any]) -> tuple[Tensor, ...]:
        """Compute the actions for the given inputs.

        :param inputs: Policy inputs (with non-preprocessed observations/states).

        :return: Actions, followed by the RNN states (if any).

        :raises ValueError: If the policy does not return as many RNN states as it receives.
        """
        rnn = inputs.get("rnn", [])
        inputs = {
            **self._constants,
            **inputs,
            "observations": self._observation_preprocessor(inputs["observations"]),
            "states": self._state_preprocessor(inputs.get("states")),
        }
        actions, outputs = self._policy.act(inputs, role="policy")
        if not self._stochastic_evaluation:
            actions = outputs.get("mean_actions", actions)
        if not rnn:
            return (actions,)
        rnn_outputs = outputs.get("rnn", [])
        if len(rnn_outputs) != len(rnn):
            raise ValueError(f"The policy returned {len(rnn_outputs)} RNN states, but {len(rnn)} are expected")
        return (actions, *rnn_outputs)


def _unwrap_module(module: torch.nn.Module) -> torch.nn.Module:
    """Get the original module of a compiled module (:py:func:`torch.compile`).

    :param module: Module to unwrap.

    :return: Original module, or the given one if it is not compiled.
    """
    return getattr(module, "_orig_mod", module)


def _copy_module(module: torch.nn.Module | None, *, device: torch.device) -> torch.nn.Module:
    """Copy a module to the given device.

    Models have tensors that are neither parameters nor buffers (e.g. action limits, last computed distribution).
    Such tensors are not moved by PyTorch and, if they belong to a computational graph, they cannot be deep-copied.

    :param module: Module to copy. If not specified, an identity module is returned.
    :param device: Device to which the module will be copied.

    :return: Copied module.
    """
    if module is None:
        return torch.nn.Identity()

    module = _unwrap_module(module)
    memo = {}

    def copy_tensors(value: Any) -> None:
        if isinstance(value, torch.nn.Parameter):
            return
        if isinstance(value, torch.Tensor):
            memo[id(value)] = value.detach().to(device, copy=True)
        elif isinstance(value, (torch.distributions.Distribution, torch.distributions.transforms.Transform)):
            copy_tensors(vars(value))
        elif isinstance(value, dict):
            copy_tensors(list(value.values()))
        elif isinstance(value, (list, tuple)):
            for item in value:
                copy_tensors(item)

    for submodule in module.modules():
        copy_tensors([v for k, v in vars(submodule).items() if k not in ("_parameters", "_buffers", "_modules")])

    module = copy.deepcopy(module, memo).to(device)
    for submodule in module.modules():
        if "device" in vars(submodule):
            submodule.device = device
    return module

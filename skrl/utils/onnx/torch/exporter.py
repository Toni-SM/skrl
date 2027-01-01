from __future__ import annotations

from typing import Any, Sequence

import copy
import pathlib
import gymnasium
from packaging import version

import numpy as np
import torch

from skrl import config, logger
from skrl.models.torch import Model
from skrl.utils.framework.torch.types import Device, Tensor
from skrl.utils.spaces.torch import flatten_tensorized_space, sample_space, tensorize_space


def export_model_to_onnx(
    model: Model,
    *,
    path: str | pathlib.Path,
    role: str = "policy",
    inputs: dict[str, Any] | None = None,
    observation_preprocessor: torch.nn.Module | None = None,
    state_preprocessor: torch.nn.Module | None = None,
    stochastic_evaluation: bool = False,
    device: Device = "cpu",
    **kwargs: Any,
) -> None:
    """Export a model (e.g. policy, value, critic), together with its preprocessors, to an ONNX file.

    The exported model maps a batch of (flattened) ``observations``, and ``states`` if the model defines a state space,
    to the model output (``output``): e.g. actions for policies, values for critics, or the value of each action
    for Q-networks. For recurrent models, the RNN states are both inputs (``rnn_0_in``, ``rnn_1_in``, ...)
    and outputs (``rnn_0_out``, ``rnn_1_out``, ...).
    The given model and preprocessors are not modified.

    .. note::

        This function requires PyTorch 2.8 or later, since previous versions may use TorchScript to export the model.

    :param model: Model to be exported.
    :param path: Path to the ONNX file (e.g. ``"exported/model.onnx"``).
        Its parent directories will be created if they do not exist.
    :param role: Role played by the model (e.g. ``"policy"``, ``"value"``, ``"critic"``, ``"q_network"``).
        It is only used to call the model.
    :param inputs: Example of the model inputs used to trace the model. The most common keys are:

        - ``"observations"``: flattened (and non-preprocessed) observations of the environment,
          with shape ``(batch size, size of the space)``.
          If not specified, they are created according to the model's observation space.
        - ``"states"``: flattened (and non-preprocessed) states of the environment,
          with shape ``(batch size, size of the space)``.
          If not specified, they are created according to the model's state space (if any).
        - ``"taken_actions"``: flattened actions, with shape ``(batch size, size of the space)``.
          They must be specified if the model depends on them (e.g. the critics of DDPG, TD3 and SAC).
          For policies, they are an unused input of the exported model.
        - ``"rnn"``: list of RNN states, with shape ``(number of layers, batch size, number of features)``.
          If not specified, they are created according to the model's specification (if any).

        For any other key, tensors (whose first dimension must be the batch size) are inputs of the exported model,
        while the remaining values are constants (used as they are, except for the tensors inside dictionaries,
        lists and tuples, which are moved to the export device).
        NumPy arrays (also inside the ``"rnn"`` list, but not inside other containers) are converted to tensors,
        preserving their data type, which must be the one expected by the model (typically ``float32``).
    :param observation_preprocessor: Observation preprocessor. If not specified, the observations are not preprocessed.
    :param state_preprocessor: State preprocessor. If not specified, the states are not preprocessed.
    :param stochastic_evaluation: Whether to export the (sampled) actions rather than the mean actions
        for stochastic models (e.g. policies). It has no effect on models without mean actions:
        the actions are always sampled for categorical models.
    :param device: Device on which the model is exported.
    :param kwargs: Additional keyword arguments for :py:func:`torch.onnx.export`
        (e.g. ``opset_version``, 18 by default, or ``external_data``, ``False`` by default,
        to save the model weights in the ONNX file rather than in a separate one).
        The ``input_names`` and ``output_names`` arguments replace all the default names, in order:
        observations, states, RNN states and any other input, and model output and RNN states, respectively.
        The ``dynamo`` argument cannot be specified, since it is always enabled.

    :raises RuntimeError: If the installed PyTorch version is not supported.
    :raises ValueError: If the model has no output for the given role or does not return the expected RNN states,
        if the example inputs are not valid or cannot be created,
        or if the names of the inputs and outputs are not valid (e.g. they are not unique).

    Example::

        # export a model given a sample of its (e.g. composite) observation space
        >>> from skrl.utils.onnx.torch import export_model_to_onnx
        >>> from skrl.utils.spaces.torch import flatten_tensorized_space, tensorize_space
        >>>
        >>> space = model.observation_space
        >>> observations = flatten_tensorized_space(tensorize_space(space, space.sample(), device="cpu"))
        >>> export_model_to_onnx(model, path="exported/model.onnx", inputs={"observations": observations})
    """
    # check for PyTorch compatibility
    if version.parse(torch.__version__).release < (2, 8):
        raise RuntimeError(f"Unsupported PyTorch version ({torch.__version__}): PyTorch 2.8 or later is required")

    # split the inputs into the ones of the exported model (tensors) and constants
    tensors, constants = {}, {}
    for name, value in (inputs or {}).items():
        try:
            if isinstance(value, np.ndarray):
                value = torch.tensor(value.copy())  # copy to support negative strides
            elif isinstance(value, (list, tuple)) and name == "rnn":
                value = [torch.tensor(item.copy()) if isinstance(item, np.ndarray) else item for item in value]
        except (TypeError, ValueError) as e:
            raise ValueError(f"Invalid example input ({name}): {e}") from e
        is_tensor = isinstance(value, torch.Tensor) or name in ("observations", "states", "taken_actions", "rnn")
        (tensors if is_tensor else constants)[name] = value

    exporter = _ModelExporter(
        model=model,
        role=role,
        observation_preprocessor=observation_preprocessor,
        state_preprocessor=state_preprocessor,
        constants=constants,
        stochastic_evaluation=stochastic_evaluation,
        device=device,
    )
    example_inputs = exporter.get_example_inputs(tensors)

    batch_size = torch.export.Dim("batch_size")
    input_names, output_names, dynamic_shapes = [], ["output"], {}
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
    options = {
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_shapes": {"inputs": dynamic_shapes},
        "opset_version": 18,
        "external_data": False,
        **kwargs,
    }
    for key, default_names in (("input_names", input_names), ("output_names", output_names)):
        if not isinstance(options[key], (list, tuple)) or len(options[key]) != len(default_names):
            raise ValueError(f"Invalid {key} ({options[key]}): a list of names to replace {default_names} is expected")
    names = [*options["input_names"], *options["output_names"]]
    duplicated_names = sorted({name for name in names if names.count(name) > 1})
    if duplicated_names:
        raise ValueError(
            f"The names of the inputs and outputs are not unique ({', '.join(duplicated_names)}). "
            "Use the input_names or output_names arguments to specify other names"
        )

    # run a copy of the model (since it may have an internal state) to get, if any, the original error
    # rather than the PyTorch exporter's one
    with torch.random.fork_rng(devices=[exporter.device] if exporter.device.type == "cuda" else []), torch.no_grad():
        _copy_module(exporter, device=exporter.device, shared=[exporter._constants])(example_inputs)

    # save file
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    program = torch.onnx.export(
        exporter,
        # specify the inputs by keyword, since PyTorch unpacks a dictionary given as the last positional argument
        kwargs={"inputs": example_inputs},
        f=path,
        dynamo=True,
        **options,
    )

    if program is None:
        return
    graph = program.model.graph

    # PyTorch does not raise an error if the names are also used by the internal values of the graph
    internal_names = [value.name for node in graph for value in node.outputs]
    duplicated_names = sorted(
        {name for name in options["input_names"] if name in internal_names}
        | {name for name in options["output_names"] if internal_names.count(name) > 1}
    )
    if duplicated_names:
        raise ValueError(
            f"The exported file is not valid: names used internally by the graph ({', '.join(duplicated_names)}). "
            "Use the input_names or output_names arguments to specify other names"
        )

    # PyTorch does not raise an error if the model forces a batch size
    if "dynamic_shapes" not in kwargs:
        items = [*zip(graph.inputs, input_axes), *zip(graph.outputs, output_axes)]
        if any(
            item.shape is not None and len(item.shape) > axis and isinstance(item.shape[axis], int)
            for item, axis in items
        ):
            logger.warning(
                f"The exported model ({type(model).__name__}) does not support an arbitrary batch size. "
                "Check that the model does not have operations that depend on a fixed batch size"
            )


class _ModelExporter(torch.nn.Module):
    def __init__(
        self,
        *,
        model: Model,
        role: str,
        observation_preprocessor: torch.nn.Module | None,
        state_preprocessor: torch.nn.Module | None,
        constants: dict[str, Any],
        stochastic_evaluation: bool,
        device: Device,
    ) -> None:
        """Self-contained copy of a model and its preprocessors for inference.

        :param model: Model to be exported.
        :param role: Role played by the model.
        :param observation_preprocessor: Observation preprocessor.
        :param state_preprocessor: State preprocessor.
        :param constants: Model inputs with a constant value.
        :param stochastic_evaluation: Whether to return the (sampled) actions rather than the mean actions
            for stochastic models.
        :param device: Device on which the model is exported.
        """
        super().__init__()

        self.device = config.torch.parse_device(device)
        self._role = role
        self._constants = _move_tensors(constants, device=self.device)
        self._stochastic_evaluation = stochastic_evaluation

        self._model = _copy_module(model, device=self.device)
        self._observation_preprocessor = _copy_module(observation_preprocessor, device=self.device)
        self._state_preprocessor = _copy_module(state_preprocessor, device=self.device)
        # discard the output cached by shared models. Otherwise, it would be exported as a constant.
        # Set it even if it does not exist, since shared models may not define it until they act as policy
        self._model._shared_output = None

        self.eval()
        self.requires_grad_(False)

    def get_example_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Get the inputs used to trace the model.

        :param inputs: Example inputs. The missing observations, states and RNN states are created
            according to the model's spaces and specification.

        :return: Example inputs. The observations, states and RNN states (if any) are, in that order, the first ones.

        :raises ValueError: If the example inputs are not valid or cannot be created.
        """

        def prepare(value: Tensor, *, dim: int) -> Tensor:
            # ensure a batch size greater than 1, since PyTorch may treat dimensions of size 1 as constants
            value = value.to(self.device)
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
            if not self._model.num_observations:
                raise ValueError(
                    f"Unsupported observation space ({self._model.observation_space}): specify example observations"
                )
            observations = self._sample(self._model.observation_space, batch_size=batch_size)
        if states is None and self._model.num_states:
            states = self._sample(self._model.state_space, batch_size=batch_size)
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
        return flatten_tensorized_space(tensorize_space(space, samples, device=self.device))

    def _get_rnn_sizes(self) -> list[tuple[int, ...]]:
        """Get the size of the RNN states from the model's specification.

        :return: Size of the RNN states, or an empty list if the model is not recurrent.
        """
        return self._model.get_specification().get("rnn", {}).get("sizes", [])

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
            ("observations", self._model.observation_space),
            ("states", self._model.state_space),
        ):
            if name not in inputs:
                continue
            shape = tuple(inputs[name].shape)
            # the size is unknown if the space is not specified, or if it cannot be sampled (e.g. MultiBinary)
            try:
                size = None if space is None else self._sample(space, batch_size=1).shape[1]
            except ValueError:
                size = None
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
                    f"must be {sizes}, according to the model's specification. Got {shapes}"
                )

    def forward(self, inputs: dict[str, Any]) -> tuple[Tensor, ...]:
        """Compute the model output (e.g. actions, values) for the given inputs.

        :param inputs: Model inputs (with non-preprocessed observations/states).

        :return: Model output, followed by the RNN states (if any).

        :raises ValueError: If the role is not supported by the model,
            or if the model does not return as many RNN states as it receives.
        """
        rnn = inputs.get("rnn", [])
        inputs = {
            **self._constants,
            **inputs,
            "observations": self._observation_preprocessor(inputs["observations"]),
            "states": self._state_preprocessor(inputs.get("states")),
        }
        result = self._model.act(inputs, role=self._role)
        if result is None:
            raise ValueError(f"Unsupported role ({self._role}): the model ({type(self._model).__name__}) has no output")
        output, outputs = result
        if not self._stochastic_evaluation:
            output = outputs.get("mean_actions", output)
        if not rnn:
            return (output,)
        rnn_outputs = outputs.get("rnn", [])
        if len(rnn_outputs) != len(rnn):
            raise ValueError(f"The model returned {len(rnn_outputs)} RNN states, but {len(rnn)} are expected")
        return (output, *rnn_outputs)


def _move_tensors(value: Any, *, device: torch.device) -> Any:
    """Detach the tensors inside (nested) dictionaries, lists and tuples, and move them to the given device.

    :param value: Value to process. It is not modified.
    :param device: Device to which the tensors will be moved.

    :return: Value with its tensors detached and on the given device. Any other object is returned as it is.
    """
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if type(value) is dict:
        return {k: _move_tensors(v, device=device) for k, v in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_move_tensors(item, device=device) for item in value)
    return value


def _copy_module(
    module: torch.nn.Module | None, *, device: torch.device, shared: Sequence[Any] = ()
) -> torch.nn.Module:
    """Copy a module to the given device.

    Models have tensors that are neither parameters nor buffers (e.g. action limits, last computed distribution).
    Such tensors are not moved by PyTorch and, if they belong to a computational graph, they cannot be deep-copied.

    :param module: Module to copy. If not specified, an identity module is returned.
    :param device: Device to which the module will be copied.
    :param shared: Objects to be shared with (rather than copied to) the copied module.

    :return: Copied module.
    """
    if module is None:
        return torch.nn.Identity()

    module = getattr(module, "_orig_mod", module)  # original module of a compiled one (torch.compile)
    memo = {id(item): item for item in shared}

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

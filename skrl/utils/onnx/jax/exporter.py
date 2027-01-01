from __future__ import annotations

from typing import Any, Callable

import importlib.metadata
import pathlib
from packaging import version

import flax
import jax
import jax.numpy as jnp
import numpy as np

from skrl import logger
from skrl.models.jax import Model
from skrl.utils.framework.jax.types import Tensor
from skrl.utils.spaces.jax import compute_space_size, flatten_tensorized_space, sample_space, tensorize_space


def export_model_to_onnx(
    model: Model,
    *,
    path: str | pathlib.Path,
    role: str = "policy",
    inputs: dict[str, Any] | None = None,
    observation_preprocessor: Callable[[Tensor], Tensor] | None = None,
    state_preprocessor: Callable[[Tensor], Tensor] | None = None,
    stochastic_evaluation: bool = False,
    **kwargs: Any,
) -> None:
    """Export a model (e.g. policy, value, critic), together with its preprocessors, to an ONNX file.

    The exported model maps a batch of (flattened) ``observations``, and ``states`` if the model defines a state space,
    to the model output (``output``): e.g. actions for policies, values for critics, or the value of each action
    for Q-networks. For recurrent models, the RNN states are both inputs (``rnn_0_in``, ``rnn_1_in``, ...)
    and outputs (``rnn_0_out``, ``rnn_1_out``, ...).
    The given model and preprocessors are not modified.

    .. note::

        This function requires jax2onnx 0.22.0 or later.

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

        For any other key, JAX and NumPy arrays (whose first dimension must be the batch size) are inputs
        of the exported model, while the remaining values, and the PRNG key (``"key"``), are constants.
        Only the shape and data type of the arrays are used, except for the constants.
    :param observation_preprocessor: Observation preprocessor. If not specified, the observations are not preprocessed.
    :param state_preprocessor: State preprocessor. If not specified, the states are not preprocessed.
    :param stochastic_evaluation: Whether to export the (sampled) actions rather than the mean actions
        for stochastic models (e.g. policies). It has no effect on models without mean actions:
        the actions are always sampled for categorical models.
    :param kwargs: Additional keyword arguments for ``jax2onnx.to_onnx`` (e.g. ``opset``, 21 by default,
        since ONNX Runtime does not implement the random operators of later versions, or ``prng_mode``,
        ``"onnx"`` by default, to sample different actions on each run regardless of the ``"key"`` input.
        If ``"threefry"``, the actions are sampled as JAX does for the ``"key"`` input: they are the same on each run).
        The ``input_names`` and ``output_names`` arguments replace all the default names, in order:
        observations, states, RNN states and any other input, and model output and RNN states, respectively.
        The ``return_mode`` and ``output_path`` arguments cannot be specified.

    :raises RuntimeError: If jax2onnx is not installed or its version is not supported.
    :raises ValueError: If the model has no output for the given role or does not return the expected RNN states,
        or if the example inputs are not valid or cannot be created.

    Example::

        # export a critic that depends on the actions
        >>> from skrl.utils.onnx.jax import export_model_to_onnx
        >>>
        >>> taken_actions = jnp.zeros((1, model.num_actions))
        >>> export_model_to_onnx(model, path="exported/model.onnx", inputs={"taken_actions": taken_actions})
    """
    # check for jax2onnx compatibility
    try:
        jax2onnx_version = importlib.metadata.version("jax2onnx")
    except importlib.metadata.PackageNotFoundError as e:
        raise RuntimeError("jax2onnx is not installed: jax2onnx 0.22.0 or later is required") from e
    if version.parse(jax2onnx_version).release < (0, 22):
        raise RuntimeError(f"Unsupported jax2onnx version ({jax2onnx_version}): jax2onnx 0.22.0 or later is required")

    import onnx
    from jax2onnx import to_onnx

    # split the inputs into the ones of the exported model (arrays) and constants
    arrays, constants = {}, {}
    for name, value in (inputs or {}).items():
        is_array = isinstance(value, (jax.Array, np.ndarray)) or name in (
            "observations",
            "states",
            "taken_actions",
            "rnn",
        )
        (arrays if is_array and name != "key" else constants)[name] = value
    # provide a PRNG key to avoid modifying the sequence of keys generated by skrl's configuration
    if constants.get("key") is None:
        constants["key"] = jax.random.PRNGKey(0)

    example_inputs = _get_example_inputs(model, arrays)
    rnn = example_inputs.get("rnn", [])

    def check_output(next_function: Callable, args: Any, kwargs: Any, context: Any) -> Any:
        # check the network output, since the mixins cannot process it if the role is not supported
        output = next_function(*args, **kwargs)
        if output is None and context.method_name in ("__call__", "act") and isinstance(context.module, type(model)):
            raise ValueError(f"Unsupported role ({role}): the model ({type(model).__name__}) has no output")
        return output

    def forward(*args: Tensor) -> tuple[Tensor, ...]:
        values = iter(args)
        inputs = {**constants}
        for name, value in example_inputs.items():
            inputs[name] = [next(values) for _ in value] if name == "rnn" else next(values)
        if observation_preprocessor is not None:
            inputs["observations"] = observation_preprocessor(inputs["observations"])
        if state_preprocessor is not None and "states" in inputs:
            inputs["states"] = state_preprocessor(inputs["states"])
        with flax.linen.intercept_methods(check_output):
            output, outputs = model.act(inputs, role=role)
        if not stochastic_evaluation:
            output = outputs.get("mean_actions", output)
        if not rnn:
            return (output,)
        rnn_outputs = outputs.get("rnn", [])
        if len(rnn_outputs) != len(rnn):
            raise ValueError(f"The model returned {len(rnn_outputs)} RNN states, but {len(rnn)} are expected")
        return (output, *rnn_outputs)

    # define the inputs' name and shape (with a dynamic batch size)
    scope = jax.export.SymbolicScope()
    input_names, output_names, shapes = [], ["output"], []
    for name, value in example_inputs.items():
        if name == "rnn":
            input_names += [f"rnn_{i}_in" for i in range(len(value))]
            output_names += [f"rnn_{i}_out" for i in range(len(value))]
            shapes += [_get_dynamic_shape(item, axis=1, scope=scope) for item in value]
        else:
            input_names.append(name)
            shapes.append(_get_dynamic_shape(value, axis=0, scope=scope))
    options = {"input_names": input_names, "output_names": output_names, "opset": 21, "prng_mode": "onnx", **kwargs}

    training = model.training
    model.enable_training_mode(False)
    try:
        program = to_onnx(forward, shapes, return_mode="proto", **options)
    finally:
        model.enable_training_mode(training)

    # save file (jax2onnx would save the weights of large models in a separate file)
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(program, str(path))

    # jax2onnx does not raise an error if the model forces a batch size
    output_axes = [0] + [1] * len(rnn)  # batch dimensions
    output_shapes = [output.type.tensor_type.shape.dim for output in program.graph.output]
    if any(len(shape) <= axis or shape[axis].HasField("dim_value") for shape, axis in zip(output_shapes, output_axes)):
        logger.warning(
            f"The exported model ({type(model).__name__}) does not support an arbitrary batch size. "
            "Check that the model does not have operations that depend on a fixed batch size"
        )


def _get_dynamic_shape(value: Tensor, *, axis: int, scope: jax.export.SymbolicScope) -> jax.ShapeDtypeStruct:
    """Get the shape and data type of an array, with a dynamic batch size.

    :param value: Array.
    :param axis: Batch dimension.
    :param scope: Scope of the dynamic batch size.

    :return: Shape (with a dynamic batch size) and data type.
    """
    shape = ["batch_size" if i == axis else str(size) for i, size in enumerate(value.shape)]
    return jax.ShapeDtypeStruct(jax.export.symbolic_shape(",".join(shape), scope=scope), value.dtype)


def _get_example_inputs(model: Model, inputs: dict[str, Any]) -> dict[str, Any]:
    """Get the inputs used to trace the model.

    :param model: Model to be exported.
    :param inputs: Example inputs. The missing observations, states and RNN states are created
        according to the model's spaces and specification.

    :return: Example inputs. The observations, states and RNN states (if any) are, in that order, the first ones.

    :raises ValueError: If the example inputs are not valid or cannot be created.
    """
    inputs = {k: v for k, v in inputs.items() if v is not None}
    rnn = inputs.pop("rnn", None)
    for name, value in inputs.items():
        if not isinstance(value, (jax.Array, np.ndarray)) or not value.ndim:
            raise ValueError(f"Invalid example input ({name}): an array with a batch dimension is expected")

    # observations and states
    example_inputs = {}
    for name, space in (("observations", model.observation_space), ("states", model.state_space)):
        size = compute_space_size(space, occupied_size=True)
        if name in inputs:
            value = inputs.pop(name)
            if value.ndim != 2 or (size and value.shape[1] != size):
                raise ValueError(
                    f"Invalid example input ({name}): a flattened array with shape "
                    f"(batch size, {size or 'size of the space'}) is expected. Got shape {value.shape}"
                )
        elif size:
            # process the samples as the environment wrappers do
            sample = sample_space(space, batch_size=1, backend="numpy")
            value = flatten_tensorized_space(tensorize_space(space, sample, device=model.device))
        elif name == "observations":
            raise ValueError(f"Unsupported observation space ({space}): specify example observations")
        else:
            continue
        example_inputs[name] = value

    # RNN states
    sizes = [(size[0], size[2]) for size in model.get_specification().get("rnn", {}).get("sizes", [])]
    if rnn is None:
        rnn = [jnp.zeros((num_layers, 1, num_features)) for num_layers, num_features in sizes]
    elif not isinstance(rnn, (list, tuple)) or not all(
        isinstance(item, (jax.Array, np.ndarray)) and item.ndim == 3 for item in rnn
    ):
        raise ValueError(
            "Invalid example input (rnn): a list of arrays with shape "
            "(number of layers, batch size, number of features) is expected"
        )
    # the batch size may differ from the number of environments in the specification
    shapes = [(item.shape[0], item.shape[2]) for item in rnn]
    if sizes and shapes != sizes:
        raise ValueError(
            "Invalid example input (rnn): the (number of layers, number of features) of the RNN states "
            f"must be {sizes}, according to the model's specification. Got {shapes}"
        )
    if rnn:
        example_inputs["rnn"] = [jnp.asarray(item) for item in rnn]

    example_inputs.update(inputs)
    return {name: value if name == "rnn" else jnp.asarray(value) for name, value in example_inputs.items()}

from __future__ import annotations

from typing import Any

import copy
import os
import gymnasium
from packaging import version

import torch

from skrl import config
from skrl.models.torch import CategoricalMixin, Model, MultiCategoricalMixin
from skrl.utils.framework.torch.types import Device, Tensor
from skrl.utils.spaces.torch import flatten_tensorized_space, sample_space, tensorize_space


def export_policy_as_onnx(
    policy: Model,
    *,
    path: str,
    filename: str = "policy.onnx",
    observation_preprocessor: torch.nn.Module | None = None,
    state_preprocessor: torch.nn.Module | None = None,
    observations: Tensor | None = None,
    states: Tensor | None = None,
    stochastic_evaluation: bool = False,
    device: Device = "cpu",
    **kwargs: Any,
) -> None:
    """Export a policy, together with its preprocessors, to an ONNX file.

    The exported model maps a batch of (flattened) ``observations``, and ``states`` if the policy defines a state space,
    to ``actions``. The given policy and preprocessors are not modified.

    .. note::

        This function requires PyTorch 2.8 or later, since previous versions may use TorchScript to export the model.

    :param policy: Policy to be exported.
    :param path: Directory where the file will be saved. It will be created if it does not exist.
    :param filename: Name of the file.
    :param observation_preprocessor: Observation preprocessor. If not specified, the observations are not preprocessed.
    :param state_preprocessor: State preprocessor. If not specified, the states are not preprocessed.
    :param observations: Example observations used to trace the policy.
        If not specified, they are created according to the policy's observation space.
    :param states: Example states used to trace the policy.
        If not specified, they are created according to the policy's state space (if any).
    :param stochastic_evaluation: Whether to export the (sampled) actions rather than the mean actions
        for stochastic policies.
    :param device: Device on which the policy is exported.
    :param kwargs: Additional keyword arguments for :py:func:`torch.onnx.export` (e.g. ``opset_version``).
        The ``dynamo`` argument cannot be specified, since it is always enabled.

    :raises RuntimeError: If the installed PyTorch version is not supported.
    :raises ValueError: If the policy is not supported, or if the example observations cannot be created.
    """
    # compare the release segment only, to support pre-release versions (e.g. 2.8.0a0)
    if version.parse(torch.__version__).release < (2, 8):
        raise RuntimeError(f"Unsupported PyTorch version ({torch.__version__}): PyTorch 2.8 or later is required")

    exporter = _PolicyExporter(
        policy=policy,
        observation_preprocessor=observation_preprocessor,
        state_preprocessor=state_preprocessor,
        stochastic_evaluation=stochastic_evaluation,
        device=device,
    )
    inputs = exporter.get_example_inputs(observations=observations, states=states)

    # save file
    os.makedirs(path, exist_ok=True)
    options = {
        "input_names": list(inputs),
        "output_names": ["actions"],
        "dynamic_shapes": {name: {0: torch.export.Dim("batch_size")} for name in inputs},
        "external_data": False,
        **kwargs,
    }
    torch.onnx.export(exporter, tuple(inputs.values()), os.path.join(path, filename), dynamo=True, **options)


class _PolicyExporter(torch.nn.Module):
    def __init__(
        self,
        *,
        policy: Model,
        observation_preprocessor: torch.nn.Module | None,
        state_preprocessor: torch.nn.Module | None,
        stochastic_evaluation: bool,
        device: Device,
    ) -> None:
        """Self-contained copy of a policy and its preprocessors for inference.

        :param policy: Policy to be exported.
        :param observation_preprocessor: Observation preprocessor.
        :param state_preprocessor: State preprocessor.
        :param stochastic_evaluation: Whether to return the (sampled) actions rather than the mean actions
            for stochastic policies.
        :param device: Device on which the policy is exported.

        :raises ValueError: If the policy is not supported.
        """
        super().__init__()

        # unwrap compiled policy (torch.compile)
        policy = getattr(policy, "_orig_mod", policy)  # pyright: ignore[reportAssignmentType]

        if policy.get_specification().get("rnn"):
            raise ValueError(f"Unsupported policy ({type(policy).__name__}): recurrent policies cannot be exported")
        if not stochastic_evaluation and isinstance(policy, (CategoricalMixin, MultiCategoricalMixin)):
            raise ValueError(
                f"Unsupported policy ({type(policy).__name__}): categorical policies have no mean actions. "
                "Enable stochastic evaluation to export the sampled actions"
            )

        self._device = config.torch.parse_device(device)
        self._stochastic_evaluation = stochastic_evaluation

        self._policy = _copy_module(policy, device=self._device)
        self._observation_preprocessor = _copy_module(
            observation_preprocessor or torch.nn.Identity(), device=self._device
        )
        self._state_preprocessor = _copy_module(state_preprocessor or torch.nn.Identity(), device=self._device)

        self.eval()
        self.requires_grad_(False)

    def get_example_inputs(self, *, observations: Tensor | None, states: Tensor | None) -> dict[str, Tensor]:
        """Get the inputs used to trace the policy.

        :param observations: Example observations. If not specified, they are created according to the observation space.
        :param states: Example states. If not specified, they are created according to the state space (if any).

        :return: Example inputs, sorted according to the forward method's parameters.

        :raises ValueError: If the example observations cannot be created.
        """

        def sample(space: gymnasium.Space, *, batch_size: int) -> Tensor:
            # process samples as the environment wrappers do, to get the same data type
            samples = sample_space(space, batch_size=batch_size, backend="numpy")
            return flatten_tensorized_space(tensorize_space(space, samples, device=self._device))

        if observations is None:
            if not self._policy.num_observations:
                raise ValueError(
                    f"Unsupported observation space ({self._policy.observation_space}): specify example observations"
                )
            observations = sample(self._policy.observation_space, batch_size=2)
        if states is None and self._policy.num_states:
            states = sample(self._policy.state_space, batch_size=observations.shape[0])

        inputs = {"observations": observations.to(self._device)}
        if states is not None:
            inputs["states"] = states.to(self._device)
        # ensure a batch size greater than 1, since PyTorch may treat dimensions of size 1 as constants
        return {k: torch.cat([v, v], dim=0) if v.shape[0] == 1 else v for k, v in inputs.items()}

    def forward(self, observations: Tensor, states: Tensor | None = None) -> Tensor:
        """Compute the actions for the given observations/states.

        :param observations: Environment observations.
        :param states: Environment states.

        :return: Actions.
        """
        inputs = {
            "observations": self._observation_preprocessor(observations),
            "states": self._state_preprocessor(states),
        }
        actions, outputs = self._policy.act(inputs, role="policy")
        return actions if self._stochastic_evaluation else outputs.get("mean_actions", actions)


def _copy_module(module: torch.nn.Module, *, device: torch.device) -> torch.nn.Module:
    """Copy a module to the given device.

    Models have tensors that are neither parameters nor buffers (e.g. action limits, last computed distribution).
    Such tensors are not moved by PyTorch and, if they belong to a computational graph, they cannot be deep-copied.

    :param module: Module to copy.
    :param device: Device to which the module will be copied.

    :return: Copied module.
    """
    memo = {}

    def copy_tensors(value: Any) -> None:
        if isinstance(value, torch.nn.Parameter):
            return
        if isinstance(value, torch.Tensor):
            memo[id(value)] = value.detach().to(device, copy=True)
        elif isinstance(value, torch.distributions.Distribution):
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

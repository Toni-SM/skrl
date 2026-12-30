import hypothesis
import hypothesis.strategies as st
import pytest

import copy
import pathlib
import threading
import gymnasium
from packaging import version

import numpy as np
import torch

from skrl import logger
from skrl.models.torch import (
    CategoricalMixin,
    DeterministicMixin,
    GaussianMixin,
    Model,
    MultiCategoricalMixin,
    MultivariateGaussianMixin,
)
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.utils.model_instantiators.torch import gaussian_model, shared_model
from skrl.utils.onnx.torch import export_model_to_onnx
from skrl.utils.onnx.torch.exporter import _ModelExporter
from skrl.utils.spaces.torch import flatten_tensorized_space, tensorize_space, unflatten_tensorized_space

from ....utilities import is_device_available


requires_exporter = pytest.mark.skipif(
    version.parse(torch.__version__).release < (2, 8), reason="PyTorch 2.8 or later is required"
)

MIXINS = {
    "DeterministicMixin": (DeterministicMixin, {"clip_actions": True}),
    "GaussianMixin": (GaussianMixin, {"clip_actions": True, "clip_mean_actions": True}),
    "MultivariateGaussianMixin": (MultivariateGaussianMixin, {"clip_actions": True, "clip_mean_actions": True}),
}


class Policy(Model):
    def __init__(self, *, num_observations=4, num_states=0, action_space=None, use_states=True, device="cpu"):
        Model.__init__(
            self,
            observation_space=gymnasium.spaces.Box(-1, 1, (num_observations,)) if num_observations else None,
            state_space=gymnasium.spaces.Box(-1, 1, (num_states,)) if num_states else None,
            action_space=gymnasium.spaces.Box(-0.5, 0.5, (2,)) if action_space is None else action_space,
            device=device,
        )
        self.use_states = use_states
        self.net = torch.nn.LazyLinear(
            {"Discrete": 3, "MultiDiscrete": 5}.get(type(self.action_space).__name__, 2), device=self.device
        )
        self.log_std_parameter = torch.nn.Parameter(torch.zeros(2, device=self.device))

    def compute(self, inputs, role=""):
        x = inputs["observations"]
        if self.use_states and inputs.get("states") is not None:
            x = torch.cat([x, inputs["states"]], dim=-1)
        return self.net(x), {"log_std": self.log_std_parameter}


def create_policy(mixin, *, mixin_kwargs=None, **kwargs):
    class _Policy(mixin, Policy):
        def __init__(self):
            Policy.__init__(self, **kwargs)
            mixin.__init__(self, **(mixin_kwargs or {}))

    return _Policy()


def create_preprocessor(size, *, device):
    preprocessor = RunningStandardScaler(size, device=device)
    preprocessor(5 * torch.rand((10, size), device=device) + 1, train=True)
    return preprocessor


def export_and_load(policy, path, **kwargs):
    """Export the policy and return a function that runs the exported file"""
    onnxruntime = pytest.importorskip("onnxruntime")
    export_model_to_onnx(policy, path=path / "policy.onnx", **kwargs)
    session = onnxruntime.InferenceSession(str(path / "policy.onnx"), providers=["CPUExecutionProvider"])
    names = [item.name for item in session.get_inputs()]
    assert [item.name for item in session.get_outputs()] == ["output"]

    def run(*inputs):
        assert names == ["observations", "states"][: len(inputs)]
        assert all(item.shape[0] == "batch_size" for item in session.get_inputs())
        feed = {name: value.cpu().numpy() for name, value in zip(names, inputs)}
        return torch.tensor(session.run(None, feed)[0], device=inputs[0].device)

    return run


@requires_exporter
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("mixin", list(MIXINS))
@pytest.mark.parametrize("num_states", [0, 3])
@pytest.mark.parametrize("preprocess", [True, False])
def test_export(tmp_path, device, mixin, num_states, preprocess):
    # check device availability
    if not is_device_available(device, backend="torch"):
        pytest.skip(f"Device {device} not available")

    mixin, mixin_kwargs = MIXINS[mixin]
    policy = create_policy(mixin, mixin_kwargs=mixin_kwargs, num_states=num_states, device=device)
    observation_preprocessor = create_preprocessor(4, device=device) if preprocess else torch.nn.Identity()
    state_preprocessor = create_preprocessor(3, device=device) if preprocess and num_states else torch.nn.Identity()

    # leave the policy in the same condition as during training (e.g. non-leaf tensors in the last distribution)
    inputs = [torch.randn((5, 4), device=device)]
    if num_states:
        inputs.append(torch.randn((5, num_states), device=device))
    actions, outputs = policy.act(
        {
            "observations": observation_preprocessor(inputs[0]),
            "states": state_preprocessor(inputs[1]) if num_states else None,
        },
        role="policy",
    )
    expected_actions = outputs.get("mean_actions", actions).detach()
    policy.train()
    state_dict = copy.deepcopy(policy.state_dict())

    # the file is exported on CPU, regardless of the policy's device
    module = export_and_load(
        policy,
        tmp_path / "exported",
        observation_preprocessor=observation_preprocessor if preprocess else None,
        state_preprocessor=state_preprocessor if preprocess else None,
    )

    # check exported policy (with several batch sizes)
    for batch_size in [1, 5]:
        actions = module(*[item[:batch_size].cpu() for item in inputs])
        assert not actions.requires_grad
        torch.testing.assert_close(actions, expected_actions[:batch_size].cpu(), rtol=1e-4, atol=1e-5)

    # check that the original policy was not modified
    assert policy.training
    assert policy.device == torch.device(device)
    assert all(parameter.requires_grad and parameter.device == policy.device for parameter in policy.parameters())
    assert all(torch.equal(value, state_dict[name]) for name, value in policy.state_dict().items())


@requires_exporter
def test_export_on_cuda(tmp_path):
    if not is_device_available("cuda:0", backend="torch"):
        pytest.skip("Device cuda:0 not available")

    policy = create_policy(GaussianMixin, mixin_kwargs={"clip_mean_actions": True}, device="cpu")
    observations = torch.randn((5, 4))
    expected_actions = policy.act({"observations": observations})[1]["mean_actions"].detach()

    module = export_and_load(policy, tmp_path, device="cuda:0")
    torch.testing.assert_close(module(observations.cuda()).cpu(), expected_actions, rtol=1e-4, atol=1e-5)


@requires_exporter
@hypothesis.given(num_observations=st.integers(1, 10), num_states=st.integers(0, 10))
@hypothesis.settings(
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
    deadline=None,
    max_examples=5,
    phases=[hypothesis.Phase.explicit, hypothesis.Phase.reuse, hypothesis.Phase.generate],
)
def test_model_instantiator(tmp_path, num_observations, num_states):
    policy = gaussian_model(
        observation_space=gymnasium.spaces.Box(-1, 1, (num_observations,)),
        state_space=gymnasium.spaces.Box(-1, 1, (num_states,)) if num_states else None,
        action_space=gymnasium.spaces.Box(-1, 1, (2,)),
        device="cpu",
        network=[
            {
                "name": "net",
                "input": "concatenate([OBSERVATIONS, STATES])" if num_states else "OBSERVATIONS",
                "layers": [8],
                "activations": "elu",
            }
        ],
        output="ACTIONS",
    )
    policy.init_state_dict(role="policy")
    inputs = [torch.randn((3, size)) for size in (num_observations, num_states) if size]
    expected_actions = policy.act(dict(zip(["observations", "states"], inputs)), role="policy")[1]["mean_actions"]

    module = export_and_load(policy, tmp_path)
    torch.testing.assert_close(module(*inputs), expected_actions.detach(), rtol=1e-4, atol=1e-5)


@requires_exporter
@pytest.mark.parametrize("batch_size", [1, 3])
def test_example_inputs(tmp_path, batch_size):
    # policy without observation space
    policy = create_policy(GaussianMixin, num_observations=0)
    observations, states = torch.randn((5, 4)), torch.randn((5, 3))
    expected_actions = policy.act({"observations": observations, "states": states})[1]["mean_actions"].detach()

    # the inputs' order is not defined by the caller
    module = export_and_load(
        policy, tmp_path, inputs={"states": states[:batch_size], "observations": observations[:batch_size]}
    )
    torch.testing.assert_close(module(observations, states), expected_actions, rtol=1e-4, atol=1e-5)

    with pytest.raises(ValueError, match="Unsupported observation space"):
        export_and_load(policy, tmp_path)


@requires_exporter
def test_stochastic_evaluation(tmp_path):
    policy = create_policy(GaussianMixin)
    observations = torch.randn((1, 4)).repeat(4000, 1)
    mean_actions = policy.act({"observations": observations})[1]["mean_actions"].detach()

    module = export_and_load(policy, tmp_path, stochastic_evaluation=True)
    noise = module(observations) - mean_actions
    assert not torch.equal(module(observations), module(observations))
    torch.testing.assert_close(noise.mean(dim=0), torch.zeros(2), rtol=0, atol=0.1)
    torch.testing.assert_close(noise.std(dim=0), torch.ones(2), rtol=0, atol=0.1)


@requires_exporter
@pytest.mark.parametrize(
    "mixin, action_space",
    [
        (CategoricalMixin, gymnasium.spaces.Discrete(3)),
        (MultiCategoricalMixin, gymnasium.spaces.MultiDiscrete([2, 3])),
    ],
)
@pytest.mark.parametrize("stochastic_evaluation", [True, False])
def test_categorical_policy(tmp_path, mixin, action_space, stochastic_evaluation):
    policy = create_policy(mixin, action_space=action_space)
    observations = torch.randn((50, 4))
    policy.act({"observations": observations})

    # the actions are always sampled, since there are no mean actions
    module = export_and_load(policy, tmp_path, stochastic_evaluation=stochastic_evaluation)
    actions = module(observations)
    assert any(not torch.equal(module(observations), actions) for _ in range(10))
    limits = [action_space.n] if mixin is CategoricalMixin else action_space.nvec.tolist()
    assert actions.shape == (50, len(limits))
    assert np.all(actions.numpy() >= 0) and np.all(actions.numpy() < np.array(limits))


@requires_exporter
def test_unused_states(tmp_path):
    policy = create_policy(GaussianMixin, num_states=3, use_states=False)
    observations, states = torch.randn((5, 4)), torch.randn((5, 3))
    expected_actions = policy.act({"observations": observations})[1]["mean_actions"].detach()

    # the states are an input of the exported file even if they are not used
    module = export_and_load(policy, tmp_path)
    torch.testing.assert_close(module(observations, states), expected_actions, rtol=1e-4, atol=1e-5)


@requires_exporter
def test_discrete_observations(tmp_path):
    class EmbeddingPolicy(DeterministicMixin, Model):
        def __init__(self):
            Model.__init__(
                self,
                observation_space=gymnasium.spaces.Discrete(6),
                action_space=gymnasium.spaces.Box(-1, 1, (2,)),
                device="cpu",
            )
            DeterministicMixin.__init__(self)
            self.net = torch.nn.Embedding(6, 2)

        def compute(self, inputs, role=""):
            return self.net(inputs["observations"][:, 0]), {}

    policy = EmbeddingPolicy()
    # data type used by the environment wrappers
    observations = torch.arange(6, dtype=torch.int32).view(-1, 1)
    for inputs in [None, {"observations": observations}]:
        module = export_and_load(policy, tmp_path, inputs=inputs)
        torch.testing.assert_close(module(observations), policy.net.weight.detach(), rtol=1e-4, atol=1e-5)


@requires_exporter
def test_composite_observations(tmp_path):
    space = gymnasium.spaces.Dict(
        {"image": gymnasium.spaces.Box(0, 1, (3, 4, 4)), "vector": gymnasium.spaces.Box(-1, 1, (2,))}
    )

    class CompositePolicy(DeterministicMixin, Model):
        def __init__(self):
            Model.__init__(self, observation_space=space, action_space=gymnasium.spaces.Box(-1, 1, (2,)), device="cpu")
            DeterministicMixin.__init__(self)
            self.cnn = torch.nn.Conv2d(3, 2, kernel_size=4)

        def compute(self, inputs, role=""):
            observations = unflatten_tensorized_space(self.observation_space, inputs["observations"])
            return self.cnn(observations["image"]).flatten(1) + observations["vector"], {}

    policy = CompositePolicy()
    # flatten a sample as described in the documentation
    sample = flatten_tensorized_space(tensorize_space(space, space.sample(), device="cpu"))
    observations = torch.randn((5, 50))
    expected_actions = policy.act({"observations": observations})[0].detach()
    for inputs in [None, {"observations": sample}]:
        module = export_and_load(policy, tmp_path, inputs=inputs)
        torch.testing.assert_close(module(observations), expected_actions, rtol=1e-4, atol=1e-5)


@requires_exporter
def test_shared_model(tmp_path):
    network = [{"name": "net", "input": "OBSERVATIONS", "layers": [8], "activations": "elu"}]
    model = shared_model(
        observation_space=gymnasium.spaces.Box(-1, 1, (4,)),
        action_space=gymnasium.spaces.Box(-1, 1, (2,)),
        device="cpu",
        structure=["GaussianMixin", "DeterministicMixin"],
        roles=["policy", "value"],
        parameters=[{"network": network, "output": "ACTIONS"}, {"network": network, "output": "ONE"}],
    )
    for role in ["policy", "value"]:
        model.init_state_dict(role=role)
    observations = torch.randn((5, 4))
    expected_actions = model.act({"observations": observations}, role="policy")[1]["mean_actions"].detach()

    module = export_and_load(model, tmp_path)
    torch.testing.assert_close(module(observations), expected_actions, rtol=1e-4, atol=1e-5)


@requires_exporter
@pytest.mark.parametrize(
    "inputs, match",
    [
        ({"observations": torch.zeros((2, 4)), "states": torch.zeros((3, 3))}, "different batch sizes"),
        ({"observations": torch.zeros((2, 4)), "rnn": [torch.zeros((1, 3, 8))]}, "different batch sizes"),
        ({"observations": [0.0, 0.0]}, r"Invalid example input \(observations\)"),
        ({"observations": np.zeros((2, 5))}, r"Invalid example input \(observations\): a flattened tensor"),
        ({"observations": {"a": torch.zeros((2, 4))}}, r"Invalid example input \(observations\)"),
        ({"observations": torch.zeros((2, 2, 2))}, r"Invalid example input \(observations\): a flattened tensor"),
        ({"states": torch.zeros((2, 3, 1))}, r"Invalid example input \(states\): a flattened tensor"),
        ({"observations": torch.zeros((2, 5))}, r"Invalid example input \(observations\): .*\(batch size, 4\)"),
        ({"rnn": [None]}, r"Invalid example input \(rnn\)"),
        ({"rnn": [torch.zeros((2, 8))]}, r"Invalid example input \(rnn\)"),
        ({"output": torch.zeros((2, 2))}, r"names of the inputs and outputs are not unique \(output\)"),
        (
            {"rnn": [torch.zeros((1, 2, 8))], "rnn_0_in": torch.zeros((2, 2))},
            r"names of the inputs and outputs are not unique \(rnn_0_in\)",
        ),
        ({"rnn": torch.zeros((1, 2, 8))}, r"Invalid example input \(rnn\)"),
        ({"custom": np.zeros(())}, r"Invalid example input \(custom\)"),
        ({"custom": np.array(["a", "b"])}, r"Invalid example input \(custom\): can't convert"),
        ({"rnn": [np.array(["a", "b"])]}, r"Invalid example input \(rnn\): can't convert"),
        ({"custom": torch.zeros(())}, r"Invalid example input \(custom\)"),
    ],
)
def test_invalid_example_inputs(tmp_path, inputs, match):
    policy = create_policy(GaussianMixin)
    policy.act({"observations": torch.zeros((1, 4))})
    with pytest.raises(ValueError, match=match):
        export_model_to_onnx(policy, path=tmp_path / "exported" / "policy.onnx", inputs=inputs)
    assert not (tmp_path / "exported").exists()


@requires_exporter
@pytest.mark.parametrize("fixed", ["", "observations", "command", "rnn", "actions"])
def test_fixed_batch_size(monkeypatch, tmp_path, fixed):
    pytest.importorskip("onnxscript")

    class FixedPolicy(DeterministicMixin, Policy):
        def __init__(self):
            Policy.__init__(self)
            DeterministicMixin.__init__(self)
            self.net = torch.nn.Linear(4, 2)

        def compute(self, inputs, role=""):
            actions = self.net(inputs["observations"].view(2 if fixed == "observations" else -1, 4))
            command = inputs["command"].view(2 if fixed == "command" else -1, 2)
            rnn = inputs["rnn"][0].view(1, 2 if fixed == "rnn" else -1, 2)
            if fixed == "actions":
                actions = actions.mean(dim=0, keepdim=True).expand(2, 2)
            # do not combine the inputs, since they would share the fixed batch size
            return actions, {"rnn": [rnn + 1], "unused": command + 1}

    messages = []
    monkeypatch.setattr(logger, "warning", messages.append)
    inputs = {"command": torch.zeros((2, 2)), "rnn": [torch.zeros((1, 2, 2))]}
    export_model_to_onnx(FixedPolicy(), path=tmp_path / "policy.onnx", inputs=inputs)
    assert any("batch size" in message for message in messages) == bool(fixed)

    # no warning if the user defines the dynamic shapes
    messages.clear()
    export_model_to_onnx(FixedPolicy(), path=tmp_path / "policy.onnx", inputs=inputs, dynamic_shapes=None)
    assert not any("batch size" in message for message in messages)


@requires_exporter
@pytest.mark.parametrize("rnn", [[], [torch.zeros((2, 2, 8))] * 2, [torch.zeros((1, 2, 8))], [torch.zeros((2, 2, 9))]])
def test_invalid_rnn_states(tmp_path, rnn):
    with pytest.raises(ValueError, match="according to the model's specification"):
        export_model_to_onnx(
            RecurrentPolicy(rnn="GRU"), path=tmp_path / "exported" / "policy.onnx", inputs={"rnn": rnn}
        )
    assert not (tmp_path / "exported").exists()


@requires_exporter
def test_unbatched_observations(tmp_path):
    # an unbatched and unflattened sample is also a 2-dimensional tensor
    policy = create_policy(DeterministicMixin)
    policy.observation_space = gymnasium.spaces.Box(-1, 1, (3, 4))
    policy.act({"observations": torch.zeros((1, 12))})
    with pytest.raises(ValueError, match=r"\(batch size, 12\) is expected. Got shape \(3, 4\)"):
        export_model_to_onnx(policy, path=tmp_path / "policy.onnx", inputs={"observations": torch.zeros((3, 4))})


@requires_exporter
@pytest.mark.parametrize("name", ["observations", "rnn"])
def test_mismatched_data_type(tmp_path, name):
    inputs = {"observations": torch.zeros((2, 4), dtype=torch.float64)}
    inputs["rnn"] = [torch.zeros((2, 2, 8), dtype=torch.float64)]
    # the error depends on the PyTorch version
    with pytest.raises((RuntimeError, ValueError), match="type"):
        export_model_to_onnx(
            RecurrentPolicy(rnn="GRU"), path=tmp_path / "exported" / "policy.onnx", inputs={name: inputs[name]}
        )
    assert not (tmp_path / "exported").exists()


@requires_exporter
def test_converted_data_type(tmp_path):
    class ConversionPolicy(DeterministicMixin, Policy):
        def __init__(self):
            Policy.__init__(self)
            DeterministicMixin.__init__(self)
            self.net = torch.nn.Linear(4, 2)

        def compute(self, inputs, role=""):
            return self.net(inputs["observations"].float()), {}

    policy = ConversionPolicy()
    observations = torch.randn((5, 4), dtype=torch.float64)
    module = export_and_load(policy, tmp_path, inputs={"observations": observations})
    expected_actions = policy.net(observations.float()).detach()
    torch.testing.assert_close(module(observations), expected_actions, rtol=1e-4, atol=1e-5)


@requires_exporter
def test_multidimensional_multidiscrete_observations(tmp_path):
    space = gymnasium.spaces.MultiDiscrete([[2, 3], [4, 5]])

    class MultiDiscretePolicy(DeterministicMixin, Model):
        def __init__(self):
            Model.__init__(self, observation_space=space, action_space=gymnasium.spaces.Box(-1, 1, (2,)), device="cpu")
            DeterministicMixin.__init__(self)
            self.net = torch.nn.Linear(4, 2)

        def compute(self, inputs, role=""):
            return self.net(inputs["observations"].float()), {}

    policy = MultiDiscretePolicy()
    observations = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]], dtype=torch.int32)
    module = export_and_load(policy, tmp_path, inputs={"observations": observations})
    expected_actions = policy.net(observations.float()).detach()
    torch.testing.assert_close(module(observations), expected_actions, rtol=1e-4, atol=1e-5)


@requires_exporter
@pytest.mark.parametrize("path", ["policy.onnx", "exported/nested/custom.onnx"])
@pytest.mark.parametrize("path_type", [str, pathlib.Path])
@pytest.mark.parametrize("absolute", [True, False])
def test_path(monkeypatch, tmp_path, path, path_type, absolute):
    pytest.importorskip("onnxscript")
    monkeypatch.chdir(tmp_path)
    policy = create_policy(GaussianMixin)
    policy.act({"observations": torch.zeros((1, 4))})
    export_model_to_onnx(policy, path=path_type(tmp_path / path if absolute else path))
    assert (tmp_path / path).stat().st_size > 10
    # existing files are overwritten
    (tmp_path / path).write_bytes(b"invalid")
    export_model_to_onnx(policy, path=path_type(tmp_path / path if absolute else path))
    assert (tmp_path / path).stat().st_size > 10
    assert [item for item in tmp_path.rglob("*") if item.is_file()] == [tmp_path / path]


@requires_exporter
def test_unsupported_space(tmp_path):
    policy = create_policy(DeterministicMixin)
    policy.observation_space = gymnasium.spaces.MultiBinary(4)
    observations = torch.randn((5, 4))
    expected_actions = policy.act({"observations": observations})[0].detach()

    # the space cannot be sampled, but the example observations can be specified
    with pytest.raises(ValueError, match="Unsupported space"):
        export_model_to_onnx(policy, path=tmp_path / "policy.onnx")
    with pytest.raises(ValueError, match="a flattened tensor"):
        export_model_to_onnx(policy, path=tmp_path / "policy.onnx", inputs={"observations": torch.zeros((2, 2, 2))})
    module = export_and_load(policy, tmp_path, inputs={"observations": torch.zeros((2, 4))})
    torch.testing.assert_close(module(observations), expected_actions, rtol=1e-4, atol=1e-5)


@requires_exporter
def test_custom_inputs(tmp_path):
    onnxruntime = pytest.importorskip("onnxruntime")

    class CustomPolicy(DeterministicMixin, Policy):
        def __init__(self):
            Policy.__init__(self)
            DeterministicMixin.__init__(self)

        def compute(self, inputs, role=""):
            return inputs["scale"] * inputs["command"].unsqueeze(-1) + inputs["observations"][:, :2], {}

    policy = CustomPolicy()
    policy.net = torch.nn.Identity()
    # tensors are inputs of the exported file, the remaining values are constants
    inputs = {"command": torch.zeros(1), "scale": 3.0}
    export_model_to_onnx(policy, path=tmp_path / "policy.onnx", inputs=inputs)
    assert list(inputs) == ["command", "scale"]

    session = onnxruntime.InferenceSession(str(tmp_path / "policy.onnx"), providers=["CPUExecutionProvider"])
    assert [item.name for item in session.get_inputs()] == ["observations", "command"]
    observations, command = torch.randn((5, 4)), torch.randn(5)
    actions = session.run(None, {"observations": observations.numpy(), "command": command.numpy()})[0]
    torch.testing.assert_close(torch.tensor(actions), 3 * command.unsqueeze(-1) + observations[:, :2])


@requires_exporter
def test_constant_objects(tmp_path):
    class ConstantPolicy(DeterministicMixin, Policy):
        def __init__(self):
            Policy.__init__(self)
            DeterministicMixin.__init__(self)
            self.net = torch.nn.Linear(4, 2)

        def compute(self, inputs, role=""):
            assert inputs["lock"] is lock
            return inputs["extra"]["scale"] * self.net(inputs["observations"]), {}

    # constants are used as they are, even if they cannot be copied
    lock = threading.Lock()
    policy = ConstantPolicy()
    observations = torch.randn((5, 4))
    module = export_and_load(policy, tmp_path, inputs={"lock": lock, "extra": {"scale": torch.tensor(3.0)}})
    torch.testing.assert_close(module(observations), 3 * policy.net(observations).detach(), rtol=1e-4, atol=1e-5)


@requires_exporter
def test_constant_on_other_device(tmp_path):
    if not is_device_available("cuda:0", backend="torch"):
        pytest.skip("Device cuda:0 not available")

    class ConstantPolicy(DeterministicMixin, Policy):
        def __init__(self):
            Policy.__init__(self)
            DeterministicMixin.__init__(self)

        def compute(self, inputs, role=""):
            return inputs["extra"][0] * inputs["observations"][:, :2], {}

    policy = ConstantPolicy()
    policy.net = torch.nn.Identity()
    # the original error is raised (rather than the PyTorch exporter's one)
    with pytest.raises(RuntimeError, match="same device"):
        export_model_to_onnx(
            policy, path=tmp_path / "exported" / "policy.onnx", inputs={"extra": [torch.ones((1, 2), device="cuda:0")]}
        )
    assert not (tmp_path / "exported").exists()


class RecurrentPolicy(GaussianMixin, Model):
    def __init__(self, *, rnn, num_states=0, device="cpu"):
        Model.__init__(
            self,
            observation_space=gymnasium.spaces.Box(-1, 1, (4,)),
            state_space=gymnasium.spaces.Box(-1, 1, (num_states,)) if num_states else None,
            action_space=gymnasium.spaces.Box(-1, 1, (2,)),
            device=device,
        )
        GaussianMixin.__init__(self)
        self.rnn = getattr(torch.nn, rnn)(4 + num_states, 8, num_layers=2, batch_first=True, device=self.device)
        self.net = torch.nn.Linear(8, 2, device=self.device)
        self.log_std_parameter = torch.nn.Parameter(torch.zeros(2, device=self.device))

    def get_specification(self):
        # the number of environments (7) must not be fixed in the exported file
        return {"rnn": {"sequence_length": 3, "sizes": [(2, 7, 8)] * (2 if isinstance(self.rnn, torch.nn.LSTM) else 1)}}

    def compute(self, inputs, role=""):
        assert not self.training
        x = inputs["observations"]
        if inputs["states"] is not None:
            x = torch.cat([x, inputs["states"]], dim=-1)
        is_lstm = isinstance(self.rnn, torch.nn.LSTM)
        output, rnn = self.rnn(x.unsqueeze(1), tuple(inputs["rnn"]) if is_lstm else inputs["rnn"][0])
        return self.net(output.flatten(0, 1)), {
            "log_std": self.log_std_parameter,
            "rnn": list(rnn) if is_lstm else [rnn],
        }


@requires_exporter
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("rnn", ["RNN", "GRU", "LSTM"])
@pytest.mark.parametrize("num_states", [0, 3])
@pytest.mark.parametrize("specify_rnn", [True, False])
def test_recurrent_policy(monkeypatch, tmp_path, device, rnn, num_states, specify_rnn):
    # check device availability
    if not is_device_available(device, backend="torch"):
        pytest.skip(f"Device {device} not available")
    onnxruntime = pytest.importorskip("onnxruntime")

    # cuDNN uses TF32 (reduced precision) by default, whose results differ from the CPU ones by more than the tolerance
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)

    policy = RecurrentPolicy(rnn=rnn, num_states=num_states, device=device).eval()
    preprocessor = create_preprocessor(4, device=device)
    num_rnn = len(policy.get_specification()["rnn"]["sizes"])
    export_model_to_onnx(
        policy,
        path=tmp_path / "policy.onnx",
        inputs={"rnn": [torch.zeros((2, 1, 8))] * num_rnn} if specify_rnn else None,
        observation_preprocessor=preprocessor,
    )
    session = onnxruntime.InferenceSession(str(tmp_path / "policy.onnx"), providers=["CPUExecutionProvider"])
    names = [f"rnn_{i}_in" for i in range(num_rnn)]
    assert [item.name for item in session.get_inputs()] == ["observations"] + ["states"] * bool(num_states) + names
    assert [item.name for item in session.get_outputs()] == ["output"] + [f"rnn_{i}_out" for i in range(num_rnn)]

    for batch_size in [1, 5]:
        expected_rnn = [torch.zeros((2, batch_size, 8), device=device)] * num_rnn
        rnn_states = [item.cpu().numpy() for item in expected_rnn]
        for _ in range(5):
            observations = torch.randn((batch_size, 4), device=device)
            states = torch.randn((batch_size, num_states), device=device) if num_states else None
            with torch.no_grad():
                _, outputs = policy.act(
                    {"observations": preprocessor(observations), "states": states, "rnn": expected_rnn}
                )
            expected_rnn = outputs["rnn"]
            feed = {"observations": observations.cpu().numpy(), **dict(zip(names, rnn_states))}
            if num_states:
                feed["states"] = states.cpu().numpy()
            actions, *rnn_states = session.run(None, feed)
            for value, expected in zip([actions, *rnn_states], [outputs["mean_actions"], *expected_rnn]):
                torch.testing.assert_close(torch.tensor(value), expected.cpu(), rtol=1e-4, atol=5e-5)


@requires_exporter
def test_numpy_inputs(tmp_path):
    onnxruntime = pytest.importorskip("onnxruntime")

    class NumpyPolicy(RecurrentPolicy):
        def compute(self, inputs, role=""):
            actions, outputs = super().compute(inputs, role)
            return actions + (inputs["offset"] * inputs["index"]).float().unsqueeze(-1) * inputs["mask"], outputs

    policy = NumpyPolicy(rnn="LSTM", num_states=3).eval()
    inputs = {
        "observations": np.zeros((2, 4), dtype=np.float32)[::-1],  # negative strides
        "states": np.zeros((2, 3), dtype=np.float32),
        "rnn": [np.zeros((2, 2, 8), dtype=np.float32)] * 2,
        "offset": np.zeros(2),
        "index": np.array([0, 1], dtype=np.int64),
        "mask": np.array([[True], [False]]),
    }
    export_model_to_onnx(policy, path=tmp_path / "policy.onnx", inputs=inputs)
    # the given inputs are not modified
    assert all(isinstance(item, np.ndarray) for item in [inputs["observations"], *inputs["rnn"], inputs["index"]])

    # the data types are preserved
    session = onnxruntime.InferenceSession(str(tmp_path / "policy.onnx"), providers=["CPUExecutionProvider"])
    assert {item.name: item.type for item in session.get_inputs()} == {
        "observations": "tensor(float)",
        "states": "tensor(float)",
        "rnn_0_in": "tensor(float)",
        "rnn_1_in": "tensor(float)",
        "offset": "tensor(double)",
        "index": "tensor(int64)",
        "mask": "tensor(bool)",
    }
    inputs = {
        "observations": torch.randn((5, 4)),
        "states": torch.randn((5, 3)),
        "rnn": [torch.randn((2, 5, 8)), torch.randn((2, 5, 8))],
        "offset": torch.randn(5, dtype=torch.float64),
        "index": torch.arange(5),
        "mask": torch.tensor([[True], [False], [True], [False], [True]]),
    }
    expected_actions = policy.act(inputs)[1]["mean_actions"].detach()
    rnn = inputs.pop("rnn")
    feed = {name: value.numpy() for name, value in {**inputs, "rnn_0_in": rnn[0], "rnn_1_in": rnn[1]}.items()}
    actions = session.run(["output"], feed)[0]
    torch.testing.assert_close(torch.tensor(actions), expected_actions, rtol=1e-4, atol=1e-5)


@requires_exporter
def test_missing_rnn_outputs():
    policy = create_policy(GaussianMixin)
    policy.act({"observations": torch.zeros((1, 4))})
    exporter = _ModelExporter(
        model=policy,
        role="policy",
        observation_preprocessor=None,
        state_preprocessor=None,
        constants={},
        stochastic_evaluation=False,
        device="cpu",
    )
    with pytest.raises(ValueError, match="returned 0 RNN states, but 1 are expected"):
        exporter({"observations": torch.zeros((2, 4)), "rnn": [torch.zeros((1, 2, 8))]})


@requires_exporter
@pytest.mark.parametrize("default_alpha, inputs", [(0.0, None), (0.0, {"alpha": 0.0}), (0.5, {"alpha": 0.0})])
def test_rpo_policy(tmp_path, default_alpha, inputs):
    class RPOPolicy(GaussianMixin, Policy):
        def __init__(self):
            Policy.__init__(self)
            GaussianMixin.__init__(self)

        def compute(self, inputs, role=""):
            mean_actions, outputs = super().compute(inputs, role)
            alpha = inputs.get("alpha", default_alpha)
            if alpha:
                mean_actions += torch.zeros_like(mean_actions).uniform_(-alpha, alpha)
            return mean_actions, outputs

    policy = RPOPolicy()
    policy.act({"observations": torch.zeros((1, 4)), "alpha": 0.5})
    observations = torch.randn((5, 4))
    expected_actions = policy.act({"observations": observations, "alpha": 0.0})[1]["mean_actions"].detach()

    module = export_and_load(policy, tmp_path, inputs=inputs)
    torch.testing.assert_close(module(observations), expected_actions, rtol=1e-4, atol=1e-5)


@requires_exporter
@pytest.mark.parametrize("role", ["policy", "q_network"])
def test_q_network(tmp_path, role):
    q_network = create_policy(DeterministicMixin, action_space=gymnasium.spaces.Discrete(3))
    observations = torch.randn((5, 4))
    expected_values = q_network.act({"observations": observations}, role=role)[0].detach()

    module = export_and_load(q_network, tmp_path, role=role)
    assert expected_values.shape == (5, 3)
    torch.testing.assert_close(module(observations), expected_values, rtol=1e-4, atol=1e-5)


@requires_exporter
@pytest.mark.parametrize("num_states", [0, 3])
def test_critic(tmp_path, num_states):
    onnxruntime = pytest.importorskip("onnxruntime")

    class Critic(DeterministicMixin, Policy):
        def __init__(self):
            Policy.__init__(self, num_states=num_states)
            DeterministicMixin.__init__(self)
            self.net = torch.nn.Linear(4 + num_states + 2, 1)

        def compute(self, inputs, role=""):
            assert role == "critic"
            names = ["observations"] + ["states"] * bool(num_states) + ["taken_actions"]
            return self.net(torch.cat([inputs[name] for name in names], dim=-1)), {}

    critic = Critic()
    preprocessor = create_preprocessor(4, device="cpu")
    export_model_to_onnx(
        critic,
        path=tmp_path / "critic.onnx",
        role="critic",
        inputs={"taken_actions": torch.zeros((1, 2))},
        observation_preprocessor=preprocessor,
    )
    session = onnxruntime.InferenceSession(str(tmp_path / "critic.onnx"), providers=["CPUExecutionProvider"])
    inputs = {"observations": torch.randn((5, 4))}
    if num_states:
        inputs["states"] = torch.randn((5, num_states))
    inputs["taken_actions"] = torch.randn((5, 2))
    assert [item.name for item in session.get_inputs()] == list(inputs)
    assert [item.name for item in session.get_outputs()] == ["output"]

    values = session.run(None, {name: value.numpy() for name, value in inputs.items()})[0]
    inputs["observations"] = preprocessor(inputs["observations"])
    expected_values = critic.act(inputs, role="critic")[0].detach()
    torch.testing.assert_close(torch.tensor(values), expected_values, rtol=1e-4, atol=1e-5)


@requires_exporter
def test_missing_taken_actions(tmp_path):
    class Critic(DeterministicMixin, Policy):
        def __init__(self):
            Policy.__init__(self)
            DeterministicMixin.__init__(self)
            self.net = torch.nn.Linear(6, 1)

        def compute(self, inputs, role=""):
            return self.net(torch.cat([inputs["observations"], inputs["taken_actions"]], dim=-1)), {}

    # the original error is raised (rather than the PyTorch exporter's one), and nothing is written
    for inputs in [None, {"taken_actions": None}]:
        with pytest.raises(KeyError, match="taken_actions"):
            export_model_to_onnx(Critic(), path=tmp_path / "exported" / "critic.onnx", role="critic", inputs=inputs)
    with pytest.raises(ValueError, match="taken_actions"):
        export_model_to_onnx(
            Critic(), path=tmp_path / "exported" / "critic.onnx", role="critic", inputs={"taken_actions": [0.0, 0.0]}
        )
    assert not (tmp_path / "exported").exists()


@requires_exporter
def test_target_policy(tmp_path):
    policy = create_policy(DeterministicMixin)
    observations = torch.randn((5, 4))
    expected_actions = policy.act({"observations": observations}, role="target_policy")[0].detach()
    module = export_and_load(policy, tmp_path, role="target_policy")
    torch.testing.assert_close(module(observations), expected_actions, rtol=1e-4, atol=1e-5)


@requires_exporter
def test_side_effects(monkeypatch, tmp_path):
    class CounterPolicy(GaussianMixin, Policy):
        def __init__(self):
            Policy.__init__(self)
            GaussianMixin.__init__(self)
            self.net = torch.nn.Linear(4, 2)
            self.count = 0

        def compute(self, inputs, role=""):
            self.count += 1
            return super().compute(inputs, role)

    # neither the original model, the module to export nor the random state are modified by the export
    exporters = []
    monkeypatch.setattr(torch.onnx, "export", lambda exporter, **kwargs: exporters.append(exporter))
    policy = CounterPolicy()
    state = torch.get_rng_state()
    export_model_to_onnx(policy, path=tmp_path / "policy.onnx", inputs={"observations": torch.zeros((2, 4))})
    assert torch.equal(torch.get_rng_state(), state)
    assert policy.count == 0
    assert exporters[0]._model.count == 0


@requires_exporter
@pytest.mark.parametrize("mixin", ["GaussianMixin", "CategoricalMixin"])
@pytest.mark.parametrize("single_forward_pass", [True, False])
def test_shared_model_roles(tmp_path, mixin, single_forward_pass):
    is_categorical = mixin == "CategoricalMixin"
    network = [{"name": "net", "input": "OBSERVATIONS", "layers": [8], "activations": "elu"}]
    model = shared_model(
        observation_space=gymnasium.spaces.Box(-1, 1, (4,)),
        action_space=gymnasium.spaces.Discrete(3) if is_categorical else gymnasium.spaces.Box(-1, 1, (2,)),
        device="cpu",
        structure=[mixin, "DeterministicMixin"],
        roles=["policy", "value"],
        parameters=[{"network": network, "output": "ACTIONS"}, {"network": network, "output": "ONE"}],
        single_forward_pass=single_forward_pass,
    )
    for role in ["policy", "value"]:
        model.init_state_dict(role=role)
    observations = torch.randn((5, 4))
    expected_values = model.act({"observations": observations}, role="value")[0].detach()

    # model that has not acted as policy (e.g. loaded from a checkpoint)
    if single_forward_pass:
        del model._shared_output
    module = export_and_load(model, tmp_path, role="value")
    torch.testing.assert_close(module(observations), expected_values, rtol=1e-4, atol=1e-5)
    assert not hasattr(model, "_shared_output")

    # role not supported by the model
    with pytest.raises(ValueError, match=r"Unsupported role \(critic\)"):
        export_and_load(model, tmp_path, role="critic")

    # leave the output of the shared layers (for other observations) in the model's cache
    model.act({"observations": torch.randn((2, 4))}, role="policy")
    module = export_and_load(model, tmp_path, role="value")
    torch.testing.assert_close(module(observations), expected_values, rtol=1e-4, atol=1e-5)
    if single_forward_pass:
        assert model._shared_output is not None

    if is_categorical:
        assert export_and_load(model, tmp_path)(observations).shape == (5, 1)


@requires_exporter
def test_transformed_distribution(tmp_path):
    class SquashedPolicy(Policy):
        def act(self, inputs, *, role=""):
            mean_actions, outputs = self.compute(inputs, role)
            self._distribution = torch.distributions.TransformedDistribution(
                torch.distributions.Normal(mean_actions, outputs["log_std"].exp()),
                [torch.distributions.TanhTransform(cache_size=1)],
            )
            actions = self._distribution.rsample()
            return actions, {"mean_actions": torch.tanh(mean_actions)}

    # the transform caches non-leaf tensors
    policy = SquashedPolicy()
    observations = torch.randn((5, 4))
    expected_actions = policy.act({"observations": observations})[1]["mean_actions"].detach()

    module = export_and_load(policy, tmp_path)
    torch.testing.assert_close(module(observations), expected_actions, rtol=1e-4, atol=1e-5)


@requires_exporter
def test_onnx_kwargs(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(torch.onnx, "export", lambda *args, **kwargs: calls.append(kwargs))
    policy = create_policy(GaussianMixin)
    policy.act({"observations": torch.zeros((1, 4))})

    export_model_to_onnx(policy, path=tmp_path / "policy.onnx")
    assert calls[-1]["opset_version"] == 18
    assert calls[-1]["external_data"] is False

    export_model_to_onnx(policy, path=tmp_path / "policy.onnx", opset_version=20, external_data=True)
    assert calls[-1]["dynamo"] is True
    assert calls[-1]["opset_version"] == 20
    assert calls[-1]["external_data"] is True

    # the legacy (TorchScript-based) exporter cannot be selected
    with pytest.raises(TypeError, match="dynamo"):
        export_model_to_onnx(policy, path=tmp_path / "policy.onnx", dynamo=False)


@requires_exporter
def test_onnx_names(tmp_path):
    onnxruntime = pytest.importorskip("onnxruntime")
    policy = create_policy(GaussianMixin)
    policy.act({"observations": torch.zeros((1, 4))})

    # the batch size is dynamic regardless of the names
    export_model_to_onnx(policy, path=tmp_path / "policy.onnx", input_names=["x"], output_names=["y"])
    session = onnxruntime.InferenceSession(str(tmp_path / "policy.onnx"), providers=["CPUExecutionProvider"])
    assert session.run(["y"], {"x": np.zeros((7, 4), dtype=np.float32)})[0].shape == (7, 2)

    with pytest.raises(ValueError, match=r"not unique \(x\)"):
        export_model_to_onnx(policy, path=tmp_path / "policy.onnx", input_names=["x"], output_names=["x"])


@requires_exporter
@pytest.mark.parametrize("names", [None, [], ["x"], ["x"] * 5, "abcd"])
@pytest.mark.parametrize("key", ["input_names", "output_names"])
def test_invalid_onnx_names(tmp_path, key, names):
    policy = RecurrentPolicy(rnn="LSTM", num_states=3)
    with pytest.raises(ValueError, match=f"Invalid {key}"):
        export_model_to_onnx(policy, path=tmp_path / "exported" / "policy.onnx", **{key: names})
    assert not (tmp_path / "exported").exists()


@requires_exporter
def test_recurrent_onnx_names(tmp_path):
    onnxruntime = pytest.importorskip("onnxruntime")
    policy = RecurrentPolicy(rnn="LSTM", num_states=3)
    names = {"input_names": ["obs", "state", "h_in", "c_in"], "output_names": ("actions", "h_out", "c_out")}
    export_model_to_onnx(policy, path=tmp_path / "policy.onnx", **names)
    session = onnxruntime.InferenceSession(str(tmp_path / "policy.onnx"), providers=["CPUExecutionProvider"])
    assert [(item.name, item.shape[-1]) for item in session.get_inputs()] == [
        ("obs", 4),
        ("state", 3),
        ("h_in", 8),
        ("c_in", 8),
    ]
    assert [item.name for item in session.get_outputs()] == ["actions", "h_out", "c_out"]


@requires_exporter
@pytest.mark.parametrize("key", ["inputs", "input_names", "output_names"])
def test_internal_name_conflict(tmp_path, key):
    onnxruntime = pytest.importorskip("onnxruntime")

    class LinearPolicy(DeterministicMixin, Policy):
        def __init__(self):
            Policy.__init__(self)
            DeterministicMixin.__init__(self)
            self.net = torch.nn.Linear(4, 2)

        def compute(self, inputs, role=""):
            return torch.tanh(self.net(inputs["observations"])) + inputs.get("linear", 0.0), {}

    # PyTorch names the internal values after the operations. Depending on its version, it may avoid the conflict
    kwargs = {key: {"linear": torch.zeros((2, 2))} if key == "inputs" else ["linear"]}
    try:
        export_model_to_onnx(LinearPolicy(), path=tmp_path / "policy.onnx", **kwargs)
    except ValueError as e:
        assert "names used internally by the graph (linear)" in str(e)
        with pytest.raises(Exception, match="linear"):
            onnxruntime.InferenceSession(str(tmp_path / "policy.onnx"), providers=["CPUExecutionProvider"])
    else:
        onnxruntime.InferenceSession(str(tmp_path / "policy.onnx"), providers=["CPUExecutionProvider"])


@requires_exporter
def test_output_name_conflict(tmp_path):
    onnxruntime = pytest.importorskip("onnxruntime")

    class OutputPolicy(DeterministicMixin, Policy):
        def __init__(self):
            Policy.__init__(self)
            DeterministicMixin.__init__(self)
            self.net = torch.nn.Identity()
            self.output = torch.nn.Linear(4, 2)

        def compute(self, inputs, role=""):
            return self.output(inputs["observations"]) + inputs.get("output", 0.0), {}

    # a layer with the same name as the output does not conflict with it
    policy = OutputPolicy()
    observations, value = torch.randn((5, 4)), torch.randn((5, 2))
    expected_actions = policy.output(observations).detach()
    module = export_and_load(policy, tmp_path)
    torch.testing.assert_close(module(observations), expected_actions, rtol=1e-4, atol=1e-5)

    # an input with the same name as the output requires another name for the latter
    inputs = {"output": torch.zeros((2, 2))}
    with pytest.raises(ValueError, match=r"not unique \(output\)"):
        export_model_to_onnx(policy, path=tmp_path / "policy.onnx", inputs=inputs)
    export_model_to_onnx(policy, path=tmp_path / "policy.onnx", inputs=inputs, output_names=["actions"])
    session = onnxruntime.InferenceSession(str(tmp_path / "policy.onnx"), providers=["CPUExecutionProvider"])
    actions = session.run(["actions"], {"observations": observations.numpy(), "output": value.numpy()})[0]
    torch.testing.assert_close(torch.tensor(actions), expected_actions + value, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("torch_version", ["1.11.0", "2.7.1+cu126"])
def test_unsupported_version(monkeypatch, tmp_path, torch_version):
    monkeypatch.setattr(torch, "__version__", torch_version)
    with pytest.raises(RuntimeError, match="PyTorch 2.8 or later is required"):
        export_model_to_onnx(create_policy(GaussianMixin), path=tmp_path / "exported" / "policy.onnx")
    assert not (tmp_path / "exported").exists()


@requires_exporter
def test_pre_release_version(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.onnx, "export", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch, "__version__", "2.8.0a0+5228986c39.nv25.6")
    policy = create_policy(GaussianMixin)
    policy.act({"observations": torch.zeros((1, 4))})
    export_model_to_onnx(policy, path=tmp_path / "policy.onnx")


@requires_exporter
def test_compiled_policy(tmp_path):
    policy = create_policy(GaussianMixin)
    observations = torch.randn((5, 4))
    expected_actions = policy.act({"observations": observations})[1]["mean_actions"].detach()
    module = export_and_load(
        torch.compile(policy), tmp_path, observation_preprocessor=torch.compile(RunningStandardScaler(4, device="cpu"))
    )
    torch.testing.assert_close(module(observations), expected_actions, rtol=1e-4, atol=1e-5)


@requires_exporter
def test_opset_version(tmp_path):
    onnx = pytest.importorskip("onnx")
    policy = create_policy(GaussianMixin)
    policy.act({"observations": torch.zeros((1, 4))})
    export_model_to_onnx(policy, path=tmp_path / "policy.onnx")
    opsets = {item.domain: item.version for item in onnx.load(str(tmp_path / "policy.onnx")).opset_import}
    assert opsets[""] == 18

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
from skrl.utils.spaces.torch import flatten_tensorized_space, tensorize_space, unflatten_tensorized_space

from ....utilities import is_device_available


NETWORK = [{"name": "net", "input": "OBSERVATIONS", "layers": [8], "activations": "elu"}]


@pytest.fixture(autouse=True)
def check_requirements(request):
    if request.node.originalname == "test_unsupported_version":
        return
    if version.parse(torch.__version__).release < (2, 8):
        pytest.skip("PyTorch 2.8 or later is required")
    for name in ["onnx", "onnxruntime", "onnxscript"]:
        pytest.importorskip(name)


def box(*shape):
    return gymnasium.spaces.Box(-1, 1, shape)


def create_model(
    mixin=DeterministicMixin,
    *,
    compute=None,
    net=None,
    observation_space=box(4),
    num_states=0,
    action_space=box(2),
    device="cpu",
    **kwargs,
):
    """Create a model that computes a linear layer, or the given function: ``compute(model, inputs)``"""

    class CustomModel(mixin, Model):
        def __init__(self):
            Model.__init__(
                self,
                observation_space=observation_space,
                state_space=box(num_states) if num_states else None,
                action_space=action_space,
                device=device,
            )
            mixin.__init__(self, **kwargs)
            self.net = (torch.nn.Linear(4 + num_states, 2) if net is None else net).to(self.device)
            self.log_std_parameter = torch.nn.Parameter(torch.zeros(2, device=self.device))

        def compute(self, inputs, role=""):
            if compute is not None:
                return compute(self, inputs), {"log_std": self.log_std_parameter}
            x = [inputs[name] for name in ("observations", "states") if inputs.get(name) is not None]
            return self.net(torch.cat(x, dim=-1)), {"log_std": self.log_std_parameter}

    return CustomModel()


class RecurrentModel(GaussianMixin, Model):
    def __init__(self, *, rnn="GRU", num_states=0, device="cpu"):
        Model.__init__(
            self,
            observation_space=box(4),
            state_space=box(num_states) if num_states else None,
            action_space=box(2),
            device=device,
        )
        GaussianMixin.__init__(self)
        self.is_lstm = rnn == "LSTM"
        self.rnn = getattr(torch.nn, rnn)(4 + num_states, 8, num_layers=2, batch_first=True, device=self.device)
        self.net = torch.nn.Linear(8, 2, device=self.device)
        self.log_std_parameter = torch.nn.Parameter(torch.zeros(2, device=self.device))

    def get_specification(self):
        # the number of environments (7) must not be fixed in the exported file
        return {"rnn": {"sequence_length": 3, "sizes": [(2, 7, 8)] * (2 if self.is_lstm else 1)}}

    def compute(self, inputs, role=""):
        assert not self.training
        x = [inputs[name] for name in ("observations", "states") if inputs.get(name) is not None]
        rnn = tuple(inputs["rnn"]) if self.is_lstm else inputs["rnn"][0]
        output, rnn = self.rnn(torch.cat(x, dim=-1).unsqueeze(1), rnn)
        return self.net(output.flatten(0, 1)), {
            "log_std": self.log_std_parameter,
            "rnn": list(rnn) if self.is_lstm else [rnn],
        }


def create_preprocessor(size, *, device="cpu"):
    preprocessor = RunningStandardScaler(size, device=device)
    preprocessor(5 * torch.rand((10, size), device=device) + 1, train=True)
    return preprocessor


def load(path):
    import onnxruntime

    return onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def export(model, path, **kwargs):
    export_model_to_onnx(model, path=path / "model.onnx", **kwargs)
    return load(path / "model.onnx")


def run(session, inputs):
    return [torch.tensor(x) for x in session.run(None, {k: v.detach().cpu().numpy() for k, v in inputs.items()})]


def names(items):
    return [item.name for item in items]


def compute_expected(model, inputs, role="policy"):
    actions, outputs = model.act(inputs, role=role)
    return outputs.get("mean_actions", actions).detach()


def assert_close(actual, expected, atol=1e-5):
    torch.testing.assert_close(actual, expected.cpu(), rtol=1e-4, atol=atol)


@pytest.mark.parametrize("device, export_device", [("cpu", "cpu"), ("cuda:0", "cpu"), ("cpu", "cuda:0")])
@pytest.mark.parametrize(
    "mixin, kwargs",
    [
        (DeterministicMixin, {"clip_actions": True}),
        (GaussianMixin, {"clip_actions": True, "clip_mean_actions": True}),
        (MultivariateGaussianMixin, {"clip_actions": True, "clip_mean_actions": True}),
    ],
)
@pytest.mark.parametrize("num_states, preprocess", [(0, False), (3, True)])
def test_export(tmp_path, device, export_device, mixin, kwargs, num_states, preprocess):
    # check device availability
    for item in (device, export_device):
        if not is_device_available(item, backend="torch"):
            pytest.skip(f"Device {item} not available")

    # use small limits to clip the actions
    action_space = gymnasium.spaces.Box(-0.1, 0.1, (2,))
    model = create_model(mixin, num_states=num_states, action_space=action_space, device=device, **kwargs)
    preprocessors = {}
    inputs = {"observations": torch.randn((5, 4), device=device)}
    if preprocess:
        preprocessors["observation_preprocessor"] = create_preprocessor(4, device=device)
    if num_states:
        inputs["states"] = torch.randn((5, num_states), device=device)
        preprocessors["state_preprocessor"] = create_preprocessor(num_states, device=device)

    # leave the model in the same condition as during training (e.g. non-leaf tensors in the last distribution)
    preprocessed_inputs = {
        name: preprocessors.get(f"{name[:-1]}_preprocessor", torch.nn.Identity())(value)
        for name, value in inputs.items()
    }
    expected = compute_expected(model, preprocessed_inputs)
    model.train()
    state_dict = copy.deepcopy(model.state_dict())

    session = export(model, tmp_path, device=export_device, **preprocessors)
    assert names(session.get_inputs()) == list(inputs)
    assert names(session.get_outputs()) == ["output"]
    assert all(item.shape[0] == "batch_size" for item in [*session.get_inputs(), *session.get_outputs()])
    for batch_size in [1, 5]:
        output = run(session, {name: value[:batch_size] for name, value in inputs.items()})[0]
        assert_close(output, expected[:batch_size])

    # check that the original model was not modified
    assert model.training
    assert model.device == torch.device(device)
    assert all(parameter.requires_grad and parameter.device == model.device for parameter in model.parameters())
    assert all(torch.equal(value, state_dict[name]) for name, value in model.state_dict().items())


@hypothesis.given(num_observations=st.integers(1, 10), num_states=st.integers(0, 10))
@hypothesis.settings(
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
    deadline=None,
    max_examples=5,
    phases=[hypothesis.Phase.explicit, hypothesis.Phase.reuse, hypothesis.Phase.generate],
)
def test_model_instantiator(tmp_path, num_observations, num_states):
    model = gaussian_model(
        observation_space=box(num_observations),
        state_space=box(num_states) if num_states else None,
        action_space=box(2),
        device="cpu",
        network=[{**NETWORK[0], "input": "concatenate([OBSERVATIONS, STATES])" if num_states else "OBSERVATIONS"}],
        output="ACTIONS",
    )
    model.init_state_dict(role="policy")
    inputs = {"observations": torch.randn((3, num_observations))}
    if num_states:
        inputs["states"] = torch.randn((3, num_states))
    expected = compute_expected(model, inputs)
    assert_close(run(export(model, tmp_path), inputs)[0], expected)


@pytest.mark.parametrize("mixin", ["GaussianMixin", "CategoricalMixin"])
@pytest.mark.parametrize("single_forward_pass", [True, False])
def test_shared_model(tmp_path, mixin, single_forward_pass):
    is_categorical = mixin == "CategoricalMixin"
    model = shared_model(
        observation_space=box(4),
        action_space=gymnasium.spaces.Discrete(3) if is_categorical else box(2),
        device="cpu",
        structure=[mixin, "DeterministicMixin"],
        roles=["policy", "value"],
        parameters=[{"network": NETWORK, "output": "ACTIONS"}, {"network": NETWORK, "output": "ONE"}],
        single_forward_pass=single_forward_pass,
    )
    for role in ["policy", "value"]:
        model.init_state_dict(role=role)
    inputs = {"observations": torch.randn((5, 4))}
    expected_values = compute_expected(model, inputs, role="value")

    # model that has not acted as policy (e.g. loaded from a checkpoint)
    if single_forward_pass:
        del model._shared_output
    assert_close(run(export(model, tmp_path, role="value"), inputs)[0], expected_values)
    assert not hasattr(model, "_shared_output")

    # model with the output of the shared layers (for other observations) in its cache
    model.act({"observations": torch.randn((2, 4))}, role="policy")
    assert_close(run(export(model, tmp_path, role="value"), inputs)[0], expected_values)
    assert not single_forward_pass or model._shared_output is not None

    actions = run(export(model, tmp_path), inputs)[0]
    if is_categorical:
        assert actions.shape == (5, 1)
    else:
        assert_close(actions, compute_expected(model, inputs))

    with pytest.raises(ValueError, match=r"Unsupported role \(critic\)"):
        export(model, tmp_path, role="critic")


def test_compiled_model(tmp_path):
    model, preprocessor = create_model(), create_preprocessor(4)
    inputs = {"observations": torch.randn((5, 4))}
    expected = compute_expected(model, {"observations": preprocessor(inputs["observations"])})
    session = export(torch.compile(model), tmp_path, observation_preprocessor=torch.compile(preprocessor))
    assert_close(run(session, inputs)[0], expected)


def test_transformed_distribution(tmp_path):
    class SquashedModel(type(create_model(GaussianMixin))):
        def act(self, inputs, *, role=""):
            mean_actions, outputs = self.compute(inputs, role)
            # the transform caches non-leaf tensors
            self._distribution = torch.distributions.TransformedDistribution(
                torch.distributions.Normal(mean_actions, outputs["log_std"].exp()),
                [torch.distributions.TanhTransform(cache_size=1)],
            )
            return self._distribution.rsample(), {"mean_actions": torch.tanh(mean_actions)}

    model = SquashedModel()
    inputs = {"observations": torch.randn((5, 4))}
    expected = compute_expected(model, inputs)
    assert_close(run(export(model, tmp_path), inputs)[0], expected)


def test_stochastic_evaluation(tmp_path):
    model = create_model(GaussianMixin)
    inputs = {"observations": torch.randn((1, 4)).repeat(4000, 1)}
    session = export(model, tmp_path, stochastic_evaluation=True)
    noise = run(session, inputs)[0] - compute_expected(model, inputs)
    torch.testing.assert_close(noise.mean(dim=0), torch.zeros(2), rtol=0, atol=0.1)
    torch.testing.assert_close(noise.std(dim=0), torch.ones(2), rtol=0, atol=0.1)


@pytest.mark.parametrize(
    "mixin, action_space, limits",
    [
        (CategoricalMixin, gymnasium.spaces.Discrete(3), [3]),
        (MultiCategoricalMixin, gymnasium.spaces.MultiDiscrete([2, 3]), [2, 3]),
    ],
)
@pytest.mark.parametrize("stochastic_evaluation", [True, False])
def test_categorical_model(tmp_path, mixin, action_space, limits, stochastic_evaluation):
    model = create_model(mixin, action_space=action_space, net=torch.nn.Linear(4, sum(limits)))
    inputs = {"observations": torch.randn((50, 4))}
    model.act(inputs)

    # the actions are always sampled, since there are no mean actions
    session = export(model, tmp_path, stochastic_evaluation=stochastic_evaluation)
    actions = run(session, inputs)[0]
    assert actions.shape == (50, len(limits))
    assert torch.all(actions >= 0) and torch.all(actions < torch.tensor(limits))
    assert any(not torch.equal(run(session, inputs)[0], actions) for _ in range(10))


def test_rpo_model(tmp_path):
    def compute(model, inputs):
        mean_actions = model.net(inputs["observations"])
        alpha = inputs.get("alpha", 0.5)
        return mean_actions + torch.zeros_like(mean_actions).uniform_(-alpha, alpha) if alpha else mean_actions

    model = create_model(GaussianMixin, compute=compute)
    observations = torch.randn((5, 4))
    session = export(model, tmp_path, inputs={"alpha": 0.0})
    assert_close(run(session, {"observations": observations})[0], model.net(observations).detach())


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("rnn", ["RNN", "GRU", "LSTM"])
@pytest.mark.parametrize("num_states, specify_rnn", [(0, True), (3, False)])
def test_recurrent_model(monkeypatch, tmp_path, device, rnn, num_states, specify_rnn):
    # check device availability
    if not is_device_available(device, backend="torch"):
        pytest.skip(f"Device {device} not available")

    # cuDNN uses TF32 (reduced precision) by default, whose results differ from the CPU ones by more than the tolerance
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)

    model = RecurrentModel(rnn=rnn, num_states=num_states, device=device).eval()
    preprocessor = create_preprocessor(4, device=device)
    num_rnn = len(model.get_specification()["rnn"]["sizes"])
    session = export(
        model,
        tmp_path,
        inputs={"rnn": [torch.zeros((2, 1, 8))] * num_rnn} if specify_rnn else None,
        observation_preprocessor=preprocessor,
    )
    rnn_names = [f"rnn_{i}_in" for i in range(num_rnn)]
    assert names(session.get_inputs()) == ["observations"] + ["states"] * bool(num_states) + rnn_names
    assert names(session.get_outputs()) == ["output"] + [f"rnn_{i}_out" for i in range(num_rnn)]

    for batch_size in [1, 5]:
        expected_rnn = [torch.zeros((2, batch_size, 8), device=device)] * num_rnn
        rnn_states = expected_rnn
        for _ in range(5):
            observations = torch.randn((batch_size, 4), device=device)
            states = {"states": torch.randn((batch_size, num_states), device=device)} if num_states else {}
            with torch.no_grad():
                _, outputs = model.act({"observations": preprocessor(observations), "rnn": expected_rnn, **states})
            expected_rnn = outputs["rnn"]
            actions, *rnn_states = run(
                session, {"observations": observations, **states, **dict(zip(rnn_names, rnn_states))}
            )
            for value, expected in zip([actions, *rnn_states], [outputs["mean_actions"], *expected_rnn]):
                assert_close(value, expected, atol=5e-5)


@pytest.mark.parametrize("num_states", [0, 3])
def test_critic(tmp_path, num_states):
    def compute(model, inputs):
        x = [inputs[name] for name in ("observations", "states", "taken_actions") if inputs.get(name) is not None]
        return model.net(torch.cat(x, dim=-1))

    model = create_model(compute=compute, net=torch.nn.Linear(6 + num_states, 1), num_states=num_states)
    session = export(model, tmp_path, role="critic", inputs={"taken_actions": torch.zeros((1, 2))})
    inputs = {"observations": torch.randn((5, 4))}
    if num_states:
        inputs["states"] = torch.randn((5, num_states))
    inputs["taken_actions"] = torch.randn((5, 2))
    expected = compute_expected(model, inputs, role="critic")
    assert names(session.get_inputs()) == list(inputs)
    assert_close(run(session, inputs)[0], expected)


def test_unused_states(tmp_path):
    # the states are an input of the exported file even if they are not used
    model = create_model(
        num_states=3, net=torch.nn.Linear(4, 2), compute=lambda m, inputs: m.net(inputs["observations"])
    )
    inputs = {"observations": torch.randn((5, 4)), "states": torch.randn((5, 3))}
    assert_close(run(export(model, tmp_path), inputs)[0], model.net(inputs["observations"]).detach())


@pytest.mark.parametrize("batch_size", [1, 3])
def test_example_inputs(tmp_path, batch_size):
    model = create_model(observation_space=None, net=torch.nn.Linear(7, 2))
    inputs = {"states": torch.randn((5, 3)), "observations": torch.randn((5, 4))}
    # the inputs' order is not defined by the caller
    session = export(model, tmp_path, inputs={name: value[:batch_size] for name, value in inputs.items()})
    assert names(session.get_inputs()) == ["observations", "states"]
    assert_close(run(session, inputs)[0], compute_expected(model, inputs))

    with pytest.raises(ValueError, match="Unsupported observation space"):
        export(model, tmp_path)


@pytest.mark.parametrize(
    "space, observations, is_sampled",
    [
        # the sampled observations have the same data type as the ones returned by the environment wrappers
        (gymnasium.spaces.Discrete(6), torch.arange(6, dtype=torch.int32).view(-1, 1), True),
        (gymnasium.spaces.MultiDiscrete([[2, 3], [4, 5]]), torch.tensor([[1, 2, 3, 4]], dtype=torch.int32), False),
        (box(4), torch.randn((5, 4), dtype=torch.float64), False),
    ],
)
def test_observation_data_type(tmp_path, space, observations, is_sampled):
    model = create_model(
        observation_space=space,
        net=torch.nn.Linear(observations.shape[1], 2),
        compute=lambda model, inputs: model.net(inputs["observations"].float()),
    )
    session = export(model, tmp_path, inputs=None if is_sampled else {"observations": observations})
    assert_close(run(session, {"observations": observations})[0], model.net(observations.float()).detach())


def test_composite_observations(tmp_path):
    space = gymnasium.spaces.Dict({"image": box(3, 4, 4), "vector": box(2)})

    def compute(model, inputs):
        observations = unflatten_tensorized_space(space, inputs["observations"])
        return model.net(observations["image"]).flatten(1) + observations["vector"]

    model = create_model(observation_space=space, net=torch.nn.Conv2d(3, 2, kernel_size=4), compute=compute)
    # flatten a sample as described in the documentation
    sample = flatten_tensorized_space(tensorize_space(space, space.sample(), device="cpu"))
    inputs = {"observations": torch.randn((5, 50))}
    for example_inputs in [None, {"observations": sample}]:
        session = export(model, tmp_path, inputs=example_inputs)
        assert_close(run(session, inputs)[0], compute_expected(model, inputs))


def test_unsupported_space(tmp_path):
    # the space cannot be sampled, but the example observations can be specified
    model = create_model(observation_space=gymnasium.spaces.MultiBinary(4))
    with pytest.raises(ValueError, match="Unsupported space"):
        export(model, tmp_path)
    with pytest.raises(ValueError, match="a flattened tensor"):
        export(model, tmp_path, inputs={"observations": torch.zeros((2, 2, 2))})
    inputs = {"observations": torch.randn((5, 4))}
    session = export(model, tmp_path, inputs={"observations": torch.zeros((2, 4))})
    assert_close(run(session, inputs)[0], compute_expected(model, inputs))


def test_custom_inputs(tmp_path):
    def compute(model, inputs):
        assert inputs["lock"] is lock
        return inputs["extra"]["scale"] * inputs["command"].unsqueeze(-1) + model.net(inputs["observations"])

    # tensors are inputs of the exported file. The remaining values are constants, even if they cannot be copied
    lock = threading.Lock()
    model = create_model(compute=compute)
    example_inputs = {"command": torch.zeros(1), "lock": lock, "extra": {"scale": torch.tensor(3.0)}}
    session = export(model, tmp_path, inputs=example_inputs)
    assert list(example_inputs) == ["command", "lock", "extra"]
    assert names(session.get_inputs()) == ["observations", "command"]

    inputs = {"observations": torch.randn((5, 4)), "command": torch.randn(5)}
    expected = 3 * inputs["command"].unsqueeze(-1) + model.net(inputs["observations"])
    assert_close(run(session, inputs)[0], expected.detach())


@pytest.mark.parametrize("device, export_device", [("cuda:0", "cpu"), ("cpu", "cuda:0")])
def test_constants_on_other_device(tmp_path, device, export_device):
    if not is_device_available("cuda:0", backend="torch"):
        pytest.skip("Device cuda:0 not available")

    scale = torch.tensor([2.0, 3.0], device=device)
    model = create_model(
        compute=lambda model, inputs: inputs["extra"]["scale"][0] * model.net(inputs["observations"]), device=device
    )
    observations = torch.randn((5, 4), device=device)
    session = export(model, tmp_path, inputs={"extra": {"scale": (scale,)}}, device=export_device)
    assert_close(run(session, {"observations": observations})[0], (scale * model.net(observations)).detach())


def test_numpy_inputs(tmp_path):
    inputs = {
        "observations": np.zeros((2, 4), dtype=np.float32)[::-1],  # negative strides
        "states": np.zeros((2, 3), dtype=np.float32),
        "rnn": [np.zeros((2, 2, 8), dtype=np.float32)] * 2,
        "offset": np.zeros(2),
        "index": np.array([0, 1], dtype=np.int64),
        "mask": np.array([[True], [False]]),
    }
    session = export(RecurrentModel(rnn="LSTM", num_states=3), tmp_path, inputs=inputs)
    # the given inputs are not modified
    assert all(isinstance(item, np.ndarray) for item in [inputs["observations"], *inputs["rnn"], inputs["index"]])
    # the data types are preserved
    assert {item.name: item.type for item in session.get_inputs()} == {
        "observations": "tensor(float)",
        "states": "tensor(float)",
        "rnn_0_in": "tensor(float)",
        "rnn_1_in": "tensor(float)",
        "offset": "tensor(double)",
        "index": "tensor(int64)",
        "mask": "tensor(bool)",
    }


@pytest.mark.parametrize(
    "inputs, match",
    [
        ({"observations": torch.zeros((2, 4)), "states": torch.zeros((3, 3))}, "different batch sizes"),
        ({"observations": torch.zeros((2, 4)), "rnn": [torch.zeros((2, 3, 8))]}, "different batch sizes"),
        # tensors
        ({"observations": [0.0, 0.0]}, r"Invalid example input \(observations\): a tensor"),
        ({"observations": {"a": torch.zeros((2, 4))}}, r"Invalid example input \(observations\): a tensor"),
        ({"custom": torch.zeros(())}, r"Invalid example input \(custom\): a tensor"),
        ({"custom": np.zeros(())}, r"Invalid example input \(custom\): a tensor"),
        ({"custom": np.array(["a", "b"])}, r"Invalid example input \(custom\): can't convert"),
        ({"rnn": [np.array(["a", "b"])]}, r"Invalid example input \(rnn\): can't convert"),
        # observations and states
        ({"observations": torch.zeros((2, 2, 2))}, r"Invalid example input \(observations\): a flattened tensor"),
        ({"observations": torch.zeros((2, 5))}, r"Invalid example input \(observations\): .*\(batch size, 4\)"),
        ({"observations": np.zeros((2, 5))}, r"Invalid example input \(observations\): .*\(batch size, 4\)"),
        ({"states": torch.zeros((2, 3, 1))}, r"Invalid example input \(states\): a flattened tensor"),
        # RNN states
        ({"rnn": torch.zeros((2, 2, 8))}, r"Invalid example input \(rnn\): a list"),
        ({"rnn": [None]}, r"Invalid example input \(rnn\): a list"),
        ({"rnn": [torch.zeros((2, 8))]}, r"Invalid example input \(rnn\): a list"),
        ({"rnn": []}, "according to the model's specification"),
        ({"rnn": [torch.zeros((2, 2, 8))] * 2}, "according to the model's specification"),
        ({"rnn": [torch.zeros((1, 2, 8))]}, "according to the model's specification"),
        ({"rnn": [torch.zeros((2, 2, 9))]}, "according to the model's specification"),
        # names
        ({"output": torch.zeros((2, 2))}, r"names of the inputs and outputs are not unique \(output\)"),
        ({"rnn_0_in": torch.zeros((2, 2))}, r"names of the inputs and outputs are not unique \(rnn_0_in\)"),
    ],
)
def test_invalid_example_inputs(tmp_path, inputs, match):
    with pytest.raises(ValueError, match=match):
        export(RecurrentModel(), tmp_path / "exported", inputs=inputs)
    assert not (tmp_path / "exported").exists()


@pytest.mark.parametrize(
    "inputs, error, match",
    [
        (None, KeyError, "taken_actions"),
        ({"taken_actions": None}, KeyError, "taken_actions"),
        ({"taken_actions": torch.zeros((2, 2), dtype=torch.float64)}, RuntimeError, "type"),
        ({"taken_actions": torch.zeros((2, 2)), "rnn": [torch.zeros((1, 2, 8))]}, ValueError, "returned 0 RNN states"),
    ],
)
def test_model_error(tmp_path, inputs, error, match):
    # the original error is raised (rather than the PyTorch exporter's one), and nothing is written
    model = create_model(compute=lambda model, inputs: model.net(inputs["observations"]) @ inputs["taken_actions"].T)
    with pytest.raises(error, match=match):
        export(model, tmp_path / "exported", inputs=inputs)
    assert not (tmp_path / "exported").exists()


@pytest.mark.parametrize("fixed", ["", "observations", "command", "rnn", "output"])
def test_fixed_batch_size(monkeypatch, tmp_path, fixed):
    class FixedModel(type(create_model())):
        def compute(self, inputs, role=""):
            actions = self.net(inputs["observations"].view(2 if fixed == "observations" else -1, 4))
            command = inputs["command"].view(2 if fixed == "command" else -1, 2)
            rnn = inputs["rnn"][0].view(1, 2 if fixed == "rnn" else -1, 2)
            if fixed == "output":
                actions = actions.mean(dim=0, keepdim=True).expand(2, 2)
            # do not combine the inputs, since they would share the fixed batch size
            return actions, {"rnn": [rnn + 1], "unused": command + 1}

    messages = []
    monkeypatch.setattr(logger, "warning", messages.append)
    inputs = {"command": torch.zeros((2, 2)), "rnn": [torch.zeros((1, 2, 2))]}
    export(FixedModel(), tmp_path, inputs=inputs)
    assert any("batch size" in message for message in messages) == bool(fixed)

    # no warning if the user defines the dynamic shapes
    messages.clear()
    export(FixedModel(), tmp_path, inputs=inputs, dynamic_shapes=None)
    assert not any("batch size" in message for message in messages)


def test_side_effects(monkeypatch, tmp_path):
    def compute(model, inputs):
        model.count += 1
        return model.net(inputs["observations"])

    # neither the original model, the module to export nor the random state are modified by the export
    exporters = []
    monkeypatch.setattr(torch.onnx, "export", lambda exporter, **kwargs: exporters.append(exporter))
    model = create_model(GaussianMixin, compute=compute)
    model.count = 0
    state = torch.get_rng_state()
    export_model_to_onnx(model, path=tmp_path / "model.onnx", inputs={"observations": torch.zeros((2, 4))})
    assert torch.equal(torch.get_rng_state(), state)
    assert model.count == 0
    assert exporters[0]._model.count == 0


@pytest.mark.parametrize("path", ["model.onnx", pathlib.Path("exported/nested/custom.onnx")])
@pytest.mark.parametrize("absolute", [True, False])
def test_path(monkeypatch, tmp_path, path, absolute):
    monkeypatch.chdir(tmp_path)
    output_path = type(path)(tmp_path / path) if absolute else path
    export_model_to_onnx(create_model(), path=output_path)
    # existing files are overwritten
    (tmp_path / path).write_bytes(b"invalid")
    export_model_to_onnx(create_model(), path=output_path)
    load(tmp_path / path)
    assert [item for item in tmp_path.rglob("*") if item.is_file()] == [tmp_path / path]


def test_onnx_kwargs(monkeypatch, tmp_path):
    import onnx

    export(create_model(), tmp_path)
    opsets = {item.domain: item.version for item in onnx.load(str(tmp_path / "model.onnx")).opset_import}
    assert opsets[""] == 18

    calls = []
    monkeypatch.setattr(torch.onnx, "export", lambda *args, **kwargs: calls.append(kwargs))
    export_model_to_onnx(create_model(), path=tmp_path / "model.onnx")
    assert calls[-1]["external_data"] is False
    export_model_to_onnx(create_model(), path=tmp_path / "model.onnx", opset_version=20, external_data=True)
    assert calls[-1]["dynamo"] is True
    assert calls[-1]["opset_version"] == 20
    assert calls[-1]["external_data"] is True

    # the legacy (TorchScript-based) exporter cannot be selected
    with pytest.raises(TypeError, match="dynamo"):
        export_model_to_onnx(create_model(), path=tmp_path / "model.onnx", dynamo=False)


def test_onnx_names(tmp_path):
    kwargs = {"input_names": ["obs", "state", "h_in", "c_in"], "output_names": ("actions", "h_out", "c_out")}
    session = export(RecurrentModel(rnn="LSTM", num_states=3), tmp_path, **kwargs)
    assert [(item.name, item.shape[-1]) for item in session.get_inputs()] == [
        ("obs", 4),
        ("state", 3),
        ("h_in", 8),
        ("c_in", 8),
    ]
    assert names(session.get_outputs()) == ["actions", "h_out", "c_out"]

    with pytest.raises(ValueError, match=r"not unique \(x\)"):
        export(create_model(), tmp_path, input_names=["x"], output_names=["x"])


@pytest.mark.parametrize("key", ["input_names", "output_names"])
@pytest.mark.parametrize("value", [None, ["x"], ["x"] * 5, "abcd"])
def test_invalid_onnx_names(tmp_path, key, value):
    with pytest.raises(ValueError, match=f"Invalid {key}"):
        export(RecurrentModel(rnn="LSTM", num_states=3), tmp_path / "exported", **{key: value})
    assert not (tmp_path / "exported").exists()


def test_output_name_conflict(tmp_path):
    model = create_model(compute=lambda model, inputs: model.net(inputs["observations"]) + inputs["output"])
    inputs = {"observations": torch.randn((5, 4)), "output": torch.randn((5, 2))}
    with pytest.raises(ValueError, match=r"not unique \(output\)"):
        export(model, tmp_path, inputs={"output": inputs["output"]})
    session = export(model, tmp_path, inputs={"output": inputs["output"]}, output_names=["actions"])
    assert_close(run(session, inputs)[0], compute_expected(model, inputs))


@pytest.mark.parametrize("key", ["inputs", "input_names", "output_names"])
def test_internal_name_conflict(tmp_path, key):
    model = create_model(
        compute=lambda model, inputs: torch.tanh(model.net(inputs["observations"])) + inputs.get("linear", 0.0)
    )
    kwargs = {key: {"linear": torch.zeros((2, 2))} if key == "inputs" else ["linear"]}
    # PyTorch names the internal values after the operations. Depending on its version, it may avoid the conflict
    try:
        export(model, tmp_path, **kwargs)
    except ValueError as e:
        assert "names used internally by the graph (linear)" in str(e)
        with pytest.raises(Exception, match="linear"):
            load(tmp_path / "model.onnx")


@pytest.mark.parametrize("torch_version", ["1.11.0", "2.7.1+cu126"])
def test_unsupported_version(monkeypatch, tmp_path, torch_version):
    monkeypatch.setattr(torch, "__version__", torch_version)
    with pytest.raises(RuntimeError, match="PyTorch 2.8 or later is required"):
        export_model_to_onnx(create_model(), path=tmp_path / "exported" / "model.onnx")
    assert not (tmp_path / "exported").exists()


def test_pre_release_version(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(torch.onnx, "export", lambda *args, **kwargs: calls.append(kwargs))
    monkeypatch.setattr(torch, "__version__", "2.8.0a0+5228986c39.nv25.6")
    export_model_to_onnx(create_model(), path=tmp_path / "model.onnx")
    assert len(calls) == 1

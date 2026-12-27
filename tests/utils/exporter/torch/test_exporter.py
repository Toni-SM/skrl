import hypothesis
import hypothesis.strategies as st
import pytest

import copy
import gymnasium
from packaging import version

import numpy as np
import torch

from skrl.models.torch import (
    CategoricalMixin,
    DeterministicMixin,
    GaussianMixin,
    Model,
    MultiCategoricalMixin,
    MultivariateGaussianMixin,
)
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.utils.exporter.torch import export_policy_as_onnx
from skrl.utils.model_instantiators.torch import gaussian_model, shared_model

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
    export_policy_as_onnx(policy, path=str(path), **kwargs)
    session = onnxruntime.InferenceSession(str(path / "policy.onnx"), providers=["CPUExecutionProvider"])
    names = [item.name for item in session.get_inputs()]
    assert [item.name for item in session.get_outputs()] == ["actions"]

    def run(*inputs):
        assert names == ["observations", "states"][: len(inputs)]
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

    # the inputs' order is defined by the policy, not by the caller
    module = export_and_load(policy, tmp_path, states=states[:batch_size], observations=observations[:batch_size])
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
def test_categorical_policy(tmp_path, mixin, action_space):
    policy = create_policy(mixin, action_space=action_space)
    observations = torch.randn((50, 4))
    policy.act({"observations": observations})

    with pytest.raises(ValueError, match="Unsupported policy"):
        export_and_load(policy, tmp_path)

    module = export_and_load(policy, tmp_path, stochastic_evaluation=True)
    actions = module(observations)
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
    module = export_and_load(policy, tmp_path)
    torch.testing.assert_close(module(observations), policy.net.weight.detach(), rtol=1e-4, atol=1e-5)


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
def test_recurrent_policy(tmp_path):
    policy = create_policy(GaussianMixin)
    policy.get_specification = lambda: {"rnn": {"sizes": [(1, 4, 64)]}}
    with pytest.raises(ValueError, match="recurrent policies"):
        export_policy_as_onnx(policy, path=str(tmp_path / "exported"))
    assert not (tmp_path / "exported").exists()


@requires_exporter
def test_onnx_kwargs(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(torch.onnx, "export", lambda *args, **kwargs: calls.append(kwargs))
    policy = create_policy(GaussianMixin)
    policy.act({"observations": torch.zeros((1, 4))})

    export_policy_as_onnx(policy, path=str(tmp_path), opset_version=18, external_data=True)
    assert calls[-1]["dynamo"] is True
    assert calls[-1]["opset_version"] == 18
    assert calls[-1]["external_data"] is True

    # the legacy (TorchScript-based) exporter cannot be selected
    with pytest.raises(TypeError, match="dynamo"):
        export_policy_as_onnx(policy, path=str(tmp_path), dynamo=False)


@requires_exporter
def test_onnx_names(tmp_path):
    onnxruntime = pytest.importorskip("onnxruntime")
    policy = create_policy(GaussianMixin)
    policy.act({"observations": torch.zeros((1, 4))})

    # the batch size is dynamic regardless of the names
    export_policy_as_onnx(policy, path=str(tmp_path), input_names=["x"], output_names=["y"])
    session = onnxruntime.InferenceSession(str(tmp_path / "policy.onnx"), providers=["CPUExecutionProvider"])
    assert session.run(["y"], {"x": np.zeros((7, 4), dtype=np.float32)})[0].shape == (7, 2)


@pytest.mark.parametrize("torch_version", ["1.11.0", "2.7.1+cu126"])
def test_unsupported_version(monkeypatch, tmp_path, torch_version):
    monkeypatch.setattr(torch, "__version__", torch_version)
    with pytest.raises(RuntimeError, match="PyTorch 2.8 or later is required"):
        export_policy_as_onnx(create_policy(GaussianMixin), path=str(tmp_path / "exported"))
    assert not (tmp_path / "exported").exists()


@requires_exporter
def test_pre_release_version(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.onnx, "export", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch, "__version__", "2.8.0a0+5228986c39.nv25.6")
    policy = create_policy(GaussianMixin)
    policy.act({"observations": torch.zeros((1, 4))})
    export_policy_as_onnx(policy, path=str(tmp_path))


@requires_exporter
def test_compiled_policy(tmp_path):
    policy = create_policy(CategoricalMixin, action_space=gymnasium.spaces.Discrete(3))
    policy.act({"observations": torch.zeros((1, 4))})
    with pytest.raises(ValueError, match="Unsupported policy"):
        export_policy_as_onnx(torch.compile(policy), path=str(tmp_path))

    policy = create_policy(GaussianMixin)
    observations = torch.randn((5, 4))
    expected_actions = policy.act({"observations": observations})[1]["mean_actions"].detach()
    module = export_and_load(torch.compile(policy), tmp_path)
    torch.testing.assert_close(module(observations), expected_actions, rtol=1e-4, atol=1e-5)

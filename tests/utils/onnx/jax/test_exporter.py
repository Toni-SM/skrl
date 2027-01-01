import hypothesis
import hypothesis.strategies as st
import pytest

import importlib.metadata
import gymnasium

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from skrl import config, logger
from skrl.models.jax import CategoricalMixin, DeterministicMixin, GaussianMixin, Model, MultiCategoricalMixin
from skrl.resources.preprocessors.jax import RunningStandardScaler
from skrl.utils.model_instantiators.jax import gaussian_model
from skrl.utils.onnx.jax import export_model_to_onnx
from skrl.utils.spaces.jax import flatten_tensorized_space, tensorize_space, unflatten_tensorized_space

from ....utilities import is_device_available


@pytest.fixture(autouse=True)
def check_requirements(request):
    if request.node.originalname in ["test_unsupported_version", "test_missing_package"]:
        return
    for name in ["jax2onnx", "onnxruntime"]:
        pytest.importorskip(name)


def box(*shape):
    return gymnasium.spaces.Box(-1, 1, shape)


def create_model(
    mixin=DeterministicMixin,
    *,
    compute=None,
    num_outputs=2,
    observation_space=box(4),
    num_states=0,
    action_space=box(2),
    device="cpu",
    specification={},
    init_inputs={},
    **mixin_kwargs,
):
    """Create a model that computes a linear layer, or the given function: ``compute(model, inputs)``"""

    class CustomModel(mixin, Model):
        def __init__(self, observation_space, state_space, action_space, device=None, **kwargs):
            Model.__init__(
                self,
                observation_space=observation_space,
                state_space=state_space,
                action_space=action_space,
                device=device,
                **kwargs,
            )
            mixin.__init__(self, **mixin_kwargs)

        def get_specification(self):
            return specification

        @nn.compact
        def __call__(self, inputs, role=""):
            log_std = self.param("log_std_parameter", lambda _: jnp.zeros(2))
            if compute is not None:
                output = compute(self, inputs)
                output, outputs = output if isinstance(output, tuple) else (output, {})
                return output, {"log_std": log_std, **outputs}
            x = [inputs[name] for name in ("observations", "states") if inputs.get(name) is not None]
            return nn.Dense(num_outputs)(jnp.concatenate(x, axis=-1)), {"log_std": log_std}

    model = CustomModel(observation_space, box(num_states) if num_states else None, action_space, device)
    model.init_state_dict(init_inputs, role="policy", key=jax.random.PRNGKey(0))
    return model


def create_recurrent_model(cell, *, num_states=0, device="cpu"):
    num_rnn = 2 if cell == "LSTMCell" else 1

    def compute(model, inputs):
        assert not model.training
        x = [inputs[name] for name in ("observations", "states") if inputs.get(name) is not None]
        x, rnn = jnp.concatenate(x, axis=-1), []
        for i in range(2):
            carry = [item[i] for item in inputs["rnn"]]
            carry, x = getattr(nn, cell)(8)(tuple(carry) if num_rnn > 1 else carry[0], x)
            rnn.append(carry if num_rnn > 1 else (carry,))
        return nn.Dense(2)(x), {"rnn": [jnp.stack(item) for item in zip(*rnn)]}

    init_inputs = {"observations": create_array(1, 4), "rnn": [np.zeros((2, 1, 8), dtype=np.float32)] * num_rnn}
    if num_states:
        init_inputs["states"] = create_array(1, num_states)
    return create_model(
        GaussianMixin,
        compute=compute,
        num_states=num_states,
        device=device,
        # the number of environments (7) must not be fixed in the exported file
        specification={"rnn": {"sequence_length": 3, "sizes": [(2, 7, 8)] * num_rnn}},
        init_inputs=init_inputs,
    )


def create_preprocessor(size, *, device="cpu"):
    preprocessor = RunningStandardScaler(size, device=device)
    samples = 5 * np.random.default_rng(0).random((10, size), dtype=np.float32) + 1
    preprocessor(jax.device_put(samples, preprocessor.device), train=True)
    return preprocessor


def create_array(*shape):
    return np.random.default_rng(1).normal(size=shape).astype(np.float32)


def export(model, path, **kwargs):
    import onnxruntime

    export_model_to_onnx(model, path=str(path / "model.onnx"), **kwargs)
    return onnxruntime.InferenceSession(str(path / "model.onnx"), providers=["CPUExecutionProvider"])


def run(session, inputs):
    return session.run(["output"], inputs)[0]


def names(items):
    return [item.name for item in items]


def compute_expected(model, inputs, role="policy"):
    # JAX uses a reduced precision (TF32) for the matrix multiplication on some GPUs by default
    with jax.default_matmul_precision("highest"):
        actions, outputs = model.act({**inputs, "key": jax.random.PRNGKey(0)}, role=role)
    return np.asarray(outputs.get("mean_actions", actions))


def assert_close(actual, expected):
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize(
    "mixin, kwargs",
    [
        (DeterministicMixin, {"clip_actions": True}),
        (GaussianMixin, {"clip_actions": True, "clip_mean_actions": True}),
    ],
)
@pytest.mark.parametrize("num_states, preprocess", [(0, False), (3, True)])
def test_export(tmp_path, device, mixin, kwargs, num_states, preprocess):
    # check device availability
    if not is_device_available(device, backend="jax"):
        pytest.skip(f"Device {device} not available")

    # use small limits to clip the actions
    action_space = gymnasium.spaces.Box(-0.1, 0.1, (2,))
    model = create_model(mixin, num_states=num_states, action_space=action_space, device=device, **kwargs)
    preprocessors = {}
    inputs = {"observations": create_array(5, 4)}
    if preprocess:
        preprocessors["observation_preprocessor"] = create_preprocessor(4, device=device)
    if num_states:
        inputs["states"] = create_array(5, num_states)
        preprocessors["state_preprocessor"] = create_preprocessor(num_states, device=device)
    expected = compute_expected(
        model,
        {
            name: preprocessors.get(f"{name[:-1]}_preprocessor", lambda x: x)(jax.device_put(value, model.device))
            for name, value in inputs.items()
        },
    )

    model.enable_training_mode(True)
    params = jax.tree_util.tree_map(np.array, model.state_dict.params)
    key_count = config.jax._key_count

    session = export(model, tmp_path, **preprocessors)
    assert names(session.get_inputs()) == list(inputs)
    assert names(session.get_outputs()) == ["output"]
    assert all(item.shape[0] == "batch_size" for item in [*session.get_inputs(), *session.get_outputs()])
    for batch_size in [1, 5]:
        assert_close(run(session, {k: v[:batch_size] for k, v in inputs.items()}), expected[:batch_size])

    # check that the original model and the sequence of PRNG keys were not modified
    assert model.training
    assert config.jax._key_count == key_count
    jax.tree_util.tree_map(np.testing.assert_array_equal, model.state_dict.params, params)


@hypothesis.given(num_observations=st.integers(1, 10), num_states=st.integers(0, 10))
@hypothesis.settings(
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
    deadline=None,
    max_examples=5,
    phases=[hypothesis.Phase.explicit, hypothesis.Phase.reuse, hypothesis.Phase.generate],
)
def test_model_instantiator(tmp_path, num_observations, num_states):
    network_input = "concatenate([OBSERVATIONS, STATES])" if num_states else "OBSERVATIONS"
    model = gaussian_model(
        observation_space=box(num_observations),
        state_space=box(num_states) if num_states else None,
        action_space=box(2),
        device="cpu",
        network=[{"name": "net", "input": network_input, "layers": [8], "activations": "elu"}],
        output="ACTIONS",
    )
    model.init_state_dict(role="policy")
    inputs = {"observations": create_array(3, num_observations)}
    if num_states:
        inputs["states"] = create_array(3, num_states)
    assert_close(run(export(model, tmp_path), inputs), compute_expected(model, inputs))


def test_stochastic_evaluation(tmp_path):
    model = create_model(GaussianMixin)
    inputs = {"observations": create_array(1, 4).repeat(4000, axis=0)}
    session = export(model, tmp_path, stochastic_evaluation=True)
    actions = run(session, inputs)
    noise = actions - compute_expected(model, inputs)
    np.testing.assert_allclose(noise.mean(axis=0), np.zeros(2), atol=0.1)
    np.testing.assert_allclose(noise.std(axis=0), np.ones(2), atol=0.1)
    # the noise is not a constant of the exported file
    assert not np.array_equal(run(session, inputs), actions)


@pytest.mark.parametrize(
    "mixin, action_space, limits",
    [
        (CategoricalMixin, gymnasium.spaces.Discrete(3), [3]),
        (MultiCategoricalMixin, gymnasium.spaces.MultiDiscrete([2, 3]), [2, 3]),
    ],
)
@pytest.mark.parametrize("stochastic_evaluation", [True, False])
def test_categorical_model(tmp_path, mixin, action_space, limits, stochastic_evaluation):
    model = create_model(mixin, action_space=action_space, num_outputs=sum(limits))
    inputs = {"observations": create_array(1, 4).repeat(4000, axis=0)}

    # the actions are always sampled, since there are no mean actions
    session = export(model, tmp_path, stochastic_evaluation=stochastic_evaluation)
    actions = run(session, inputs)
    assert actions.shape == (4000, len(limits))
    assert not np.array_equal(run(session, inputs), actions)

    # compare the frequency of the actions with their probability
    _, outputs = model.act({"observations": inputs["observations"][:1], "key": jax.random.PRNGKey(0)})
    logits = jnp.split(outputs["net_output"][0], np.cumsum(limits)[:-1])
    for i, limit in enumerate(limits):
        frequencies = np.bincount(actions[:, i], minlength=limit) / 4000
        np.testing.assert_allclose(frequencies, jax.nn.softmax(logits[i]), atol=0.05)


def test_critic(tmp_path):
    def compute(model, inputs):
        return nn.Dense(1)(jnp.concatenate([inputs["observations"], inputs["taken_actions"]], axis=-1))

    model = create_model(compute=compute)
    inputs = {"observations": create_array(5, 4), "taken_actions": create_array(5, 2)}
    session = export(model, tmp_path, role="critic", inputs={"taken_actions": jnp.zeros((1, 2))})
    assert names(session.get_inputs()) == ["observations", "taken_actions"]
    assert_close(run(session, inputs), compute_expected(model, inputs, role="critic"))


def test_constant_inputs(tmp_path):
    # e.g. RPO policies
    def compute(model, inputs):
        mean_actions, alpha = nn.Dense(2)(inputs["observations"]), inputs.get("alpha", 0.5)
        return mean_actions + jax.random.uniform(inputs["key"], mean_actions.shape, minval=-alpha, maxval=alpha)

    model = create_model(GaussianMixin, compute=compute)
    inputs = {"observations": create_array(5, 4)}
    session = export(model, tmp_path, inputs={"alpha": 0.0, "key": jax.random.PRNGKey(1)})
    assert names(session.get_inputs()) == ["observations"]
    assert_close(run(session, inputs), compute_expected(model, {**inputs, "alpha": 0.0}))


@pytest.mark.parametrize(
    "space",
    [
        gymnasium.spaces.Discrete(4),
        gymnasium.spaces.MultiDiscrete([2, 3]),
        gymnasium.spaces.Dict({"a": box(2, 3), "b": gymnasium.spaces.Discrete(3)}),
        gymnasium.spaces.Tuple((box(2), box(3))),
    ],
)
def test_observation_space(tmp_path, space):
    def compute(model, inputs):
        leaves = jax.tree_util.tree_leaves(unflatten_tensorized_space(space, inputs["observations"]))
        return nn.Dense(2)(jnp.concatenate([x.reshape(x.shape[0], -1).astype(jnp.float32) for x in leaves], axis=-1))

    model = create_model(compute=compute, observation_space=space)
    observations = np.asarray(flatten_tensorized_space(tensorize_space(space, space.sample(), device="cpu")))
    session = export(model, tmp_path)
    assert_close(run(session, {"observations": observations}), compute_expected(model, {"observations": observations}))


def test_training_mode(tmp_path):
    class TrainingModel(DeterministicMixin, Model):
        def __init__(self):
            Model.__init__(self, observation_space=box(4), action_space=box(4), device="cpu")
            DeterministicMixin.__init__(self)

        def __call__(self, inputs, role=""):
            return inputs["observations"], {}

        def act(self, inputs, *, role="", params=None):
            return inputs["observations"] * (0 if self.training else 2), {}

    model = TrainingModel()
    model.enable_training_mode(True)
    observations = create_array(5, 4)
    assert_close(run(export(model, tmp_path), {"observations": observations}), 2 * observations)
    assert model.training


def test_training_mode_is_restored_on_error(tmp_path):
    def compute(model, inputs):
        if inputs.get("fail"):
            raise NotImplementedError("custom error")
        return nn.Dense(2)(inputs["observations"])

    model = create_model(compute=compute)
    model.enable_training_mode(True)
    with pytest.raises(NotImplementedError, match="custom error"):
        export(model, tmp_path, inputs={"fail": True})
    assert model.training


def test_kwargs(tmp_path):
    import onnx

    session = export(create_model(), tmp_path / "a" / "b", input_names=["x"], output_names=["y"], opset=20)
    assert names(session.get_inputs()) == ["x"]
    assert names(session.get_outputs()) == ["y"]
    opsets = {item.domain: item.version for item in onnx.load(tmp_path / "a" / "b" / "model.onnx").opset_import}
    assert opsets[""] == 20


def test_custom_input(tmp_path):
    def compute(model, inputs):
        return nn.Dense(2)(inputs["observations"]) * inputs.get("scale", 1.0)

    model = create_model(compute=compute)
    inputs = {"observations": create_array(5, 4), "scale": create_array(5, 1)}
    session = export(model, tmp_path, inputs={"scale": inputs["scale"], "key": None})
    assert names(session.get_inputs()) == ["observations", "scale"]
    assert_close(run(session, inputs), compute_expected(model, inputs))


def test_large_model(tmp_path):
    def compute(model, inputs):
        return nn.Dense(2)(nn.Dense(1000)(nn.Dense(1000)(inputs["observations"])))

    model = create_model(compute=compute)
    inputs = {"observations": create_array(5, 4)}
    session = export(model, tmp_path)
    assert_close(run(session, inputs), compute_expected(model, inputs))
    # check that the weights are saved in the ONNX file
    assert names(tmp_path.iterdir()) == ["model.onnx"]


@pytest.mark.parametrize("fixed", ["", "output", "scalar", "rnn"])
def test_fixed_batch_size(tmp_path, monkeypatch, fixed):
    def compute(model, inputs):
        output, rnn = nn.Dense(2)(inputs["observations"]), inputs["rnn"][0] + 1
        if fixed == "output":
            output = output.mean(axis=0, keepdims=True)
        elif fixed == "scalar":
            output = output.mean()
        elif fixed == "rnn":
            rnn = rnn.mean(axis=1, keepdims=True)
        return output, {"rnn": [rnn]}

    messages = []
    monkeypatch.setattr(logger, "warning", messages.append)
    inputs = {"observations": create_array(1, 4), "rnn": [create_array(1, 1, 8)]}
    export(create_model(compute=compute, init_inputs=inputs), tmp_path, inputs=inputs)
    assert any("arbitrary batch size" in message for message in messages) == bool(fixed)


def test_threefry(tmp_path):
    model = create_model(GaussianMixin)
    inputs = {"observations": create_array(5, 4)}
    key = jax.random.PRNGKey(3)
    session = export(model, tmp_path, stochastic_evaluation=True, inputs={"key": key}, prng_mode="threefry")
    with jax.default_matmul_precision("highest"):
        expected, _ = model.act({**inputs, "key": key})
    for _ in range(2):
        assert_close(run(session, inputs), np.asarray(expected))


@pytest.mark.parametrize(
    "inputs, message",
    [
        ({"observations": np.zeros((2, 5), dtype=np.float32)}, r"Invalid example input \(observations\)"),
        ({"observations": np.zeros(4, dtype=np.float32)}, r"Invalid example input \(observations\)"),
        ({"states": np.zeros((2, 4), dtype=np.float32)}, r"Invalid example input \(states\)"),
        ({"taken_actions": [0.0, 0.0]}, r"Invalid example input \(taken_actions\)"),
        ({"custom": np.array(1.0)}, r"Invalid example input \(custom\)"),
    ],
)
def test_invalid_inputs(tmp_path, inputs, message):
    with pytest.raises(ValueError, match=message):
        export(create_model(num_states=3), tmp_path, inputs=inputs)


def test_undefined_observation_space(tmp_path):
    def compute(model, inputs):
        return nn.Dense(2)(inputs["observations"])

    observations = create_array(5, 3)
    model = create_model(compute=compute, observation_space=None, init_inputs={"observations": observations})
    with pytest.raises(ValueError, match="Unsupported observation space"):
        export(model, tmp_path)
    session = export(model, tmp_path, inputs={"observations": observations})
    assert_close(run(session, {"observations": observations}), compute_expected(model, {"observations": observations}))


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("cell", ["SimpleCell", "GRUCell", "LSTMCell"])
@pytest.mark.parametrize("num_states, specify_rnn", [(0, True), (3, False)])
def test_recurrent_model(tmp_path, device, cell, num_states, specify_rnn):
    # check device availability
    if not is_device_available(device, backend="jax"):
        pytest.skip(f"Device {device} not available")

    model = create_recurrent_model(cell, num_states=num_states, device=device)
    preprocessor = create_preprocessor(4, device=device)
    num_rnn = 2 if cell == "LSTMCell" else 1
    session = export(
        model,
        tmp_path,
        inputs={"rnn": [np.zeros((2, 1, 8), dtype=np.float32)] * num_rnn} if specify_rnn else None,
        observation_preprocessor=preprocessor,
    )
    rnn_names = [f"rnn_{i}_in" for i in range(num_rnn)]
    assert names(session.get_inputs()) == ["observations"] + ["states"] * bool(num_states) + rnn_names
    assert names(session.get_outputs()) == ["output"] + [f"rnn_{i}_out" for i in range(num_rnn)]

    for batch_size in [1, 5]:
        expected_rnn = rnn = [np.zeros((2, batch_size, 8), dtype=np.float32)] * num_rnn
        for step in range(5):
            inputs = {"observations": (step + 1) * create_array(batch_size, 4)}
            if num_states:
                inputs["states"] = (step + 1) * create_array(batch_size, num_states)
            with jax.default_matmul_precision("highest"):
                observations = preprocessor(jax.device_put(inputs["observations"], model.device))
                _, outputs = model.act(
                    {**inputs, "observations": observations, "rnn": expected_rnn, "key": jax.random.PRNGKey(0)}
                )
            expected_rnn = outputs["rnn"]
            actions, *rnn = session.run(None, {**inputs, **dict(zip(rnn_names, rnn))})
            for value, expected in zip([actions, *rnn], [outputs["mean_actions"], *expected_rnn]):
                assert_close(value, np.asarray(expected))


@pytest.mark.parametrize(
    "rnn, message",
    [
        (np.zeros((2, 2, 8)), r"Invalid example input \(rnn\): a list"),
        ([None], r"Invalid example input \(rnn\): a list"),
        ([np.zeros((2, 8))], r"Invalid example input \(rnn\): a list"),
        ([], "according to the model's specification"),
        ([np.zeros((2, 2, 8))] * 2, "according to the model's specification"),
        ([np.zeros((2, 2, 9))], "according to the model's specification"),
    ],
)
def test_invalid_rnn_states(tmp_path, rnn, message):
    with pytest.raises(ValueError, match=message):
        export(create_recurrent_model("GRUCell"), tmp_path, inputs={"rnn": rnn})


def test_missing_rnn_outputs(tmp_path):
    with pytest.raises(ValueError, match="returned 0 RNN states, but 1 are expected"):
        export(create_model(), tmp_path, inputs={"rnn": [np.zeros((1, 2, 8), dtype=np.float32)]})


@pytest.mark.parametrize("mixin", [DeterministicMixin, GaussianMixin])
def test_unsupported_role(tmp_path, mixin):
    class RoleModel(mixin, Model):
        def __init__(self, observation_space, action_space, device=None, **kwargs):
            Model.__init__(
                self, observation_space=observation_space, action_space=action_space, device=device, **kwargs
            )
            mixin.__init__(self)

        @nn.compact
        def __call__(self, inputs, role=""):
            if role == "policy":
                return nn.Dense(2)(inputs["observations"]), {"log_std": jnp.zeros(2)}

    model = RoleModel(box(4), box(2), "cpu")
    model.init_state_dict(role="policy", key=jax.random.PRNGKey(0))
    inputs = {"observations": create_array(5, 4)}
    assert_close(run(export(model, tmp_path), inputs), compute_expected(model, inputs))
    with pytest.raises(ValueError, match=r"Unsupported role \(critic\): the model \(RoleModel\) has no output"):
        export(model, tmp_path, role="critic")


def test_unsupported_role_custom_act(tmp_path):
    class CustomModel(DeterministicMixin, Model):
        def __init__(self):
            Model.__init__(self, observation_space=box(4), action_space=box(2), device="cpu")
            DeterministicMixin.__init__(self)

        def act(self, inputs, *, role="", params=None):
            return None

    with pytest.raises(ValueError, match=r"Unsupported role \(critic\)"):
        export(CustomModel(), tmp_path, role="critic")


def test_unsupported_version(tmp_path, monkeypatch):
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.21.0")
    with pytest.raises(RuntimeError, match=r"Unsupported jax2onnx version \(0.21.0\)"):
        export_model_to_onnx(create_model(), path=tmp_path / "model.onnx")


def test_missing_package(tmp_path, monkeypatch):
    def raise_error(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", raise_error)
    with pytest.raises(RuntimeError, match="jax2onnx is not installed"):
        export_model_to_onnx(create_model(), path=tmp_path / "model.onnx")

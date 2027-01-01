import hypothesis
import hypothesis.strategies as st
import pytest

import gym
import gymnasium

import jax
import numpy as np

from skrl.utils.spaces.jax import (
    compute_joint_space,
    compute_space_limits,
    compute_space_size,
    convert_gym_space,
    flatten_tensorized_space,
    sample_space,
    tensorize_space,
    unflatten_tensorized_space,
    untensorize_space,
)

from ....strategies import gym_space_stategy, gymnasium_space_stategy


def _check_backend(x, backend):
    if backend == "native":
        assert isinstance(x, jax.Array)
    elif backend == "numpy":
        assert isinstance(x, np.ndarray)
    else:
        raise ValueError(f"Invalid backend type: {backend}")


def check_sampled_space(space, x, n, backend):
    if isinstance(space, gymnasium.spaces.Box):
        _check_backend(x, backend)
        assert x.shape == (n, *space.shape)
    elif isinstance(space, gymnasium.spaces.Discrete):
        _check_backend(x, backend)
        assert x.shape == (n, 1)
    elif isinstance(space, gymnasium.spaces.MultiDiscrete):
        assert x.shape == (n, *space.nvec.shape)
    elif isinstance(space, gymnasium.spaces.Dict):
        list(map(check_sampled_space, space.values(), x.values(), [n] * len(space), [backend] * len(space)))
    elif isinstance(space, gymnasium.spaces.Tuple):
        list(map(check_sampled_space, space, x, [n] * len(space), [backend] * len(space)))
    else:
        raise ValueError(f"Invalid space type: {type(space)}")


@hypothesis.given(space=gymnasium_space_stategy())
@hypothesis.settings(
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
    deadline=None,
    phases=[hypothesis.Phase.explicit, hypothesis.Phase.reuse, hypothesis.Phase.generate],
)
def test_compute_space_size(capsys, space: gymnasium.spaces.Space):
    def occupied_size(s):
        if isinstance(s, gymnasium.spaces.Discrete):
            return 1
        elif isinstance(s, gymnasium.spaces.MultiDiscrete):
            return s.nvec.shape[0]
        elif isinstance(s, gymnasium.spaces.Dict):
            return sum([occupied_size(_s) for _s in s.values()])
        elif isinstance(s, gymnasium.spaces.Tuple):
            return sum([occupied_size(_s) for _s in s])
        return gymnasium.spaces.flatdim(s)

    assert compute_space_size(None) == 0

    space_size = compute_space_size(space, occupied_size=False)
    assert space_size == gymnasium.spaces.flatdim(space)

    space_size = compute_space_size(space, occupied_size=True)
    assert space_size == occupied_size(space)


def test_compute_space_limits(capsys):
    space = gymnasium.spaces.Dict(
        {
            "a": gymnasium.spaces.Box(low=0, high=1, shape=(2,)),
            "b": gymnasium.spaces.Discrete(n=2),
            "c": gymnasium.spaces.MultiDiscrete(nvec=[2, 3]),
            "d": gymnasium.spaces.Tuple(
                (
                    gymnasium.spaces.Box(low=-2, high=-1, shape=(3,)),
                    gymnasium.spaces.Discrete(n=2),
                    gymnasium.spaces.MultiDiscrete(nvec=[2, 3]),
                )
            ),
            "e": gymnasium.spaces.Dict({"a": gymnasium.spaces.Box(low=-np.inf, high=np.inf, shape=(2,))}),
        }
    )

    # fmt: off
    expected_low = np.array([ 0, 0, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -2, -2, -2, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf])
    expected_high = np.array([1, 1,  np.inf,  np.inf,  np.inf,  np.inf,  np.inf,  np.inf,  np.inf, -1, -1, -1,  np.inf,  np.inf,  np.inf,  np.inf,  np.inf,  np.inf,  np.inf,  np.inf,  np.inf])
    # fmt: on
    low, high = compute_space_limits(space, occupied_size=False)
    assert (
        jax.device_get(low) == expected_low
    ).all(), f"Expected {expected_low.tolist()}, got {jax.device_get(low).tolist()}"
    assert (
        jax.device_get(high) == expected_high
    ).all(), f"Expected {expected_high.tolist()}, got {jax.device_get(high).tolist()}"

    for none_if_unbounded in ["both", "below", "above", "any"]:
        low, high = compute_space_limits(space, occupied_size=False, none_if_unbounded=none_if_unbounded)
        assert low is not None and high is not None

    # fmt: off
    expected_low = np.array([ 0, 0, -np.inf, -np.inf, -np.inf, -2, -2, -2, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf])
    expected_high = np.array([1, 1,  np.inf,  np.inf,  np.inf, -1, -1, -1,  np.inf,  np.inf,  np.inf,  np.inf,  np.inf])
    # fmt: on
    low, high = compute_space_limits(space, occupied_size=True)
    assert (
        jax.device_get(low) == expected_low
    ).all(), f"Expected {expected_low.tolist()}, got {jax.device_get(low).tolist()}"
    assert (
        jax.device_get(high) == expected_high
    ).all(), f"Expected {expected_high.tolist()}, got {jax.device_get(high).tolist()}"

    for none_if_unbounded in ["both", "below", "above", "any"]:
        low, high = compute_space_limits(space, occupied_size=True, none_if_unbounded=none_if_unbounded)
        assert low is not None and high is not None

    space = gymnasium.spaces.Tuple(
        (
            gymnasium.spaces.Box(low=-np.inf, high=np.inf, shape=(3,)),
            gymnasium.spaces.Discrete(n=2),
            gymnasium.spaces.MultiDiscrete(nvec=[2, 3]),
        )
    )
    low, high = compute_space_limits(space, none_if_unbounded="both")
    assert low is None and high is None
    low, high = compute_space_limits(space, none_if_unbounded="below")
    assert low is None and np.isinf(jax.device_get(high)).all()
    low, high = compute_space_limits(space, none_if_unbounded="above")
    assert np.isinf(jax.device_get(low)).all() and high is None
    low, high = compute_space_limits(space, none_if_unbounded="any")
    assert low is None and high is None


def test_compute_joint_space(capsys):
    # concatenate: Box spaces
    space = compute_joint_space(
        [gymnasium.spaces.Box(low=-1, high=1, shape=(2, 2)), gymnasium.spaces.Box(low=-2, high=2, shape=(1,))],
        mode="concatenate",
    )
    assert isinstance(space, gymnasium.spaces.Box) and space.shape == (5,) and space.dtype == np.float32
    assert (space.low == np.array([-1, -1, -1, -1, -2])).all() and (space.high == np.array([1, 1, 1, 1, 2])).all()

    # concatenate: Discrete and MultiDiscrete spaces
    space = compute_joint_space(
        [
            gymnasium.spaces.Discrete(n=4),
            gymnasium.spaces.Discrete(n=3, start=-1),
            gymnasium.spaces.MultiDiscrete(nvec=[[2, 5]], start=[[1, 0]]),
        ],
        mode="concatenate",
    )
    assert isinstance(space, gymnasium.spaces.MultiDiscrete)
    assert (space.nvec == np.array([4, 3, 2, 5])).all() and (space.start == np.array([0, -1, 1, 0])).all()
    space = compute_joint_space(
        [gymnasium.spaces.Discrete(n=4), gymnasium.spaces.MultiDiscrete(nvec=[2, 3])], mode="concatenate"
    )
    assert space == gymnasium.spaces.MultiDiscrete(nvec=[4, 2, 3])

    # concatenate: mixed and composite spaces
    for spaces in [
        [gymnasium.spaces.Box(low=-1, high=1, shape=(2,)), gymnasium.spaces.Discrete(n=3)],
        [
            gymnasium.spaces.Box(low=-1, high=1, shape=(2,)),
            gymnasium.spaces.Tuple((gymnasium.spaces.Discrete(n=2), gymnasium.spaces.Box(low=0, high=1, shape=(1,)))),
        ],
        [
            gymnasium.spaces.Dict(
                {"a": gymnasium.spaces.Box(low=-1, high=1, shape=(2,)), "b": gymnasium.spaces.Discrete(n=3)}
            ),
            gymnasium.spaces.Dict({"a": gymnasium.spaces.Box(low=-1, high=1, shape=(1,))}),
        ],
    ]:
        assert compute_joint_space(spaces, mode="concatenate") == gymnasium.spaces.Tuple(spaces)

    # product
    space = compute_joint_space([gymnasium.spaces.Discrete(n=4), gymnasium.spaces.Discrete(n=3)], mode="product")
    assert space == gymnasium.spaces.Discrete(n=12)
    space = compute_joint_space(
        [
            gymnasium.spaces.Discrete(n=4, start=2),
            gymnasium.spaces.MultiDiscrete(nvec=[[2, 3], [4, 5]]),
            gymnasium.spaces.Tuple(
                (
                    gymnasium.spaces.Discrete(n=2),
                    gymnasium.spaces.Dict(
                        {
                            "a": gymnasium.spaces.Discrete(n=3),
                            "b": gymnasium.spaces.Tuple((gymnasium.spaces.Discrete(n=7),)),
                        }
                    ),
                )
            ),
        ],
        mode="product",
    )
    assert space == gymnasium.spaces.Discrete(n=4 * 2 * 3 * 4 * 5 * 2 * 3 * 7)

    # unsupported
    for spaces, mode in [
        ([], "concatenate"),
        ([], "product"),
        ([gymnasium.spaces.Box(low=-1, high=1, shape=(2,)), gymnasium.spaces.Discrete(n=3)], "product"),
        ([gymnasium.spaces.Discrete(n=3)], "unknown"),
    ]:
        with pytest.raises(ValueError):
            compute_joint_space(spaces, mode=mode)


@hypothesis.given(space=gymnasium_space_stategy())
@hypothesis.settings(
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
    deadline=None,
    phases=[hypothesis.Phase.explicit, hypothesis.Phase.reuse, hypothesis.Phase.generate],
)
def test_tensorize_space(capsys, space: gymnasium.spaces.Space):
    def check_tensorized_space(s, x, n):
        if isinstance(s, gymnasium.spaces.Box):
            assert isinstance(x, jax.Array) and x.shape == (n, *s.shape)
        elif isinstance(s, gymnasium.spaces.Discrete):
            assert isinstance(x, jax.Array) and x.shape == (n, 1)
        elif isinstance(s, gymnasium.spaces.MultiDiscrete):
            assert isinstance(x, jax.Array) and x.shape == (n, *s.nvec.shape)
        elif isinstance(s, gymnasium.spaces.Dict):
            list(map(check_tensorized_space, s.values(), x.values(), [n] * len(s)))
        elif isinstance(s, gymnasium.spaces.Tuple):
            list(map(check_tensorized_space, s, x, [n] * len(s)))
        else:
            raise ValueError(f"Invalid space type: {type(s)}")

    assert tensorize_space(None, None) is None
    assert tensorize_space(space, None) is None

    tensorized_space = tensorize_space(space, space.sample())
    check_tensorized_space(space, tensorized_space, 1)

    tensorized_space = tensorize_space(space, tensorized_space)
    check_tensorized_space(space, tensorized_space, 1)

    sampled_space = sample_space(space, batch_size=5, backend="numpy")
    tensorized_space = tensorize_space(space, sampled_space)
    check_tensorized_space(space, tensorized_space, 5)

    sampled_space = sample_space(space, batch_size=5, backend="native")
    tensorized_space = tensorize_space(space, sampled_space)
    check_tensorized_space(space, tensorized_space, 5)


@hypothesis.given(space=gymnasium_space_stategy())
@hypothesis.settings(
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
    deadline=None,
    phases=[hypothesis.Phase.explicit, hypothesis.Phase.reuse, hypothesis.Phase.generate],
)
def test_untensorize_space(capsys, space: gymnasium.spaces.Space):
    def check_untensorized_space(s, x, squeeze_batch_dimension):
        if isinstance(s, gymnasium.spaces.Box):
            assert isinstance(x, np.ndarray)
            assert x.shape == s.shape if squeeze_batch_dimension else (1, *s.shape)
        elif isinstance(s, gymnasium.spaces.Discrete):
            assert isinstance(x, (np.ndarray, int))
            assert isinstance(x, int) if squeeze_batch_dimension else x.shape == (1, 1)
        elif isinstance(s, gymnasium.spaces.MultiDiscrete):
            assert (
                isinstance(x, np.ndarray) and x.shape == s.nvec.shape if squeeze_batch_dimension else (1, *s.nvec.shape)
            )
        elif isinstance(s, gymnasium.spaces.Dict):
            list(map(check_untensorized_space, s.values(), x.values(), [squeeze_batch_dimension] * len(s)))
        elif isinstance(s, gymnasium.spaces.Tuple):
            list(map(check_untensorized_space, s, x, [squeeze_batch_dimension] * len(s)))
        else:
            raise ValueError(f"Invalid space type: {type(s)}")

    tensorized_space = tensorize_space(space, space.sample())

    assert untensorize_space(None, None) is None
    assert untensorize_space(space, None) is None

    untensorized_space = untensorize_space(space, tensorized_space, squeeze_batch_dimension=False)
    check_untensorized_space(space, untensorized_space, squeeze_batch_dimension=False)

    untensorized_space = untensorize_space(space, tensorized_space, squeeze_batch_dimension=True)
    check_untensorized_space(space, untensorized_space, squeeze_batch_dimension=True)


@hypothesis.given(space=gymnasium_space_stategy(), batch_size=st.integers(min_value=1, max_value=10))
@hypothesis.settings(
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
    deadline=None,
    phases=[hypothesis.Phase.explicit, hypothesis.Phase.reuse, hypothesis.Phase.generate],
)
def test_sample_space(capsys, space: gymnasium.spaces.Space, batch_size: int):

    assert sample_space(None) is None

    sampled_space = sample_space(space, batch_size=batch_size, backend="numpy")
    check_sampled_space(space, sampled_space, batch_size, backend="numpy")

    sampled_space = sample_space(space, batch_size=batch_size, backend="native")
    check_sampled_space(space, sampled_space, batch_size, backend="native")


@pytest.mark.parametrize("backend", ["numpy", "native"])
@pytest.mark.parametrize(
    "space",
    [
        gymnasium.spaces.Box(low=-1, high=1, shape=(3,)),
        gymnasium.spaces.Discrete(100),
        gymnasium.spaces.MultiDiscrete([100, 100]),
    ],
    ids=["Box", "Discrete", "MultiDiscrete"],
)
def test_sample_space_advances_random_state(space: gymnasium.spaces.Space, backend: str):
    def sample() -> np.ndarray:
        x = sample_space(space, batch_size=8, backend=backend)
        return np.asarray(x)

    space.seed(0)
    first = sample()
    second = sample()
    assert not np.array_equal(first, second)
    # reseeding the space replays the same sequence of batches
    space.seed(0)
    assert np.array_equal(sample(), first)
    assert np.array_equal(sample(), second)


@hypothesis.given(space=gymnasium_space_stategy())
@hypothesis.settings(
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
    deadline=None,
    phases=[hypothesis.Phase.explicit, hypothesis.Phase.reuse, hypothesis.Phase.generate],
)
def test_flatten_tensorized_space(capsys, space: gymnasium.spaces.Space):
    space_size = compute_space_size(space, occupied_size=True)

    assert flatten_tensorized_space(None) is None

    tensorized_space = tensorize_space(space, space.sample())
    flattened_space = flatten_tensorized_space(tensorized_space)
    assert flattened_space.shape == (1, space_size)
    assert isinstance(flattened_space, jax.Array)

    tensorized_space = sample_space(space, batch_size=5, backend="native")
    flattened_space = flatten_tensorized_space(tensorized_space)
    assert flattened_space.shape == (5, space_size)
    assert isinstance(flattened_space, jax.Array)


@hypothesis.given(space=gymnasium_space_stategy())
@hypothesis.settings(
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
    deadline=None,
    phases=[hypothesis.Phase.explicit, hypothesis.Phase.reuse, hypothesis.Phase.generate],
)
def test_unflatten_tensorized_space(capsys, space: gymnasium.spaces.Space):
    assert unflatten_tensorized_space(None, None) is None
    assert unflatten_tensorized_space(space, None) is None

    tensorized_space = tensorize_space(space, space.sample())
    flattened_space = flatten_tensorized_space(tensorized_space)
    unflattened_space = unflatten_tensorized_space(space, flattened_space)
    check_sampled_space(space, unflattened_space, 1, backend="native")

    tensorized_space = sample_space(space, batch_size=5, backend="native")
    flattened_space = flatten_tensorized_space(tensorized_space)
    unflattened_space = unflatten_tensorized_space(space, flattened_space)
    check_sampled_space(space, unflattened_space, 5, backend="native")


@hypothesis.given(space=gym_space_stategy())
@hypothesis.settings(
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
    deadline=None,
    phases=[hypothesis.Phase.explicit, hypothesis.Phase.reuse, hypothesis.Phase.generate],
)
def test_convert_gym_space(capsys, space: gym.spaces.Space):
    def check_converted_space(gym_space, gymnasium_space):
        if isinstance(gym_space, gym.spaces.Box):
            assert isinstance(gymnasium_space, gymnasium.spaces.Box)
            assert np.all(gym_space.low == gymnasium_space.low)
            assert np.all(gym_space.high == gymnasium_space.high)
            assert gym_space.shape == gymnasium_space.shape
            assert gym_space.dtype == gymnasium_space.dtype
        elif isinstance(gym_space, gym.spaces.Discrete):
            assert isinstance(gymnasium_space, gymnasium.spaces.Discrete)
            assert gym_space.n == gymnasium_space.n
            assert gym_space.start == gymnasium_space.start
        elif isinstance(gym_space, gym.spaces.MultiDiscrete):
            assert isinstance(gymnasium_space, gymnasium.spaces.MultiDiscrete)
            assert np.all(gym_space.nvec) == np.all(gymnasium_space.nvec)
            assert gym_space.dtype == gymnasium_space.dtype
        elif isinstance(gym_space, gym.spaces.Tuple):
            assert isinstance(gymnasium_space, gymnasium.spaces.Tuple)
            assert len(gym_space) == len(gymnasium_space)
            list(map(check_converted_space, gym_space, gymnasium_space))
        elif isinstance(gym_space, gym.spaces.Dict):
            assert isinstance(gymnasium_space, gymnasium.spaces.Dict)
            assert sorted(list(gym_space.keys())) == sorted(list(gymnasium_space.keys()))
            for k in gym_space.keys():
                check_converted_space(gym_space[k], gymnasium_space[k])
        else:
            raise ValueError(f"Invalid space type: {type(gym_space)}")

    assert convert_gym_space(None) is None
    check_converted_space(space, convert_gym_space(space))

import hypothesis
import hypothesis.strategies as st
import pytest

import dataclasses
import gymnasium

from skrl.trainers.torch import StepTrainer, generate_equally_spaced_scopes
from skrl.trainers.torch.step import StepTrainerCfg as TrainerCfg

from ...utilities import (
    AgentMock,
    MultiAgentEnv,
    MultiAgentMock,
    SingleAgentEnv,
    check_config_keys,
    is_device_available,
)


@hypothesis.given(
    num_envs=st.integers(min_value=1, max_value=10),
    # trainer config
    timesteps=st.integers(min_value=1, max_value=50),
    headless=st.booleans(),
    render_interval=st.integers(min_value=1, max_value=5),
    disable_progressbar=st.booleans(),
    close_environment_at_exit=st.booleans(),
    stochastic_evaluation=st.booleans(),
)
@hypothesis.settings(
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
    deadline=None,
    phases=[hypothesis.Phase.explicit, hypothesis.Phase.reuse, hypothesis.Phase.generate],
)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("asymmetric", [True, False])
def test_non_simultaneous_trainer_single_agent(
    capsys,
    device,
    num_envs,
    asymmetric,
    # trainer config
    timesteps,
    headless,
    render_interval,
    disable_progressbar,
    close_environment_at_exit,
    stochastic_evaluation,
):
    # check device availability
    if not is_device_available(device, backend="torch"):
        pytest.skip(f"Device {device} not available")

    # spaces
    observation_space = gymnasium.spaces.Box(low=-1, high=1, shape=(4,))
    state_space = gymnasium.spaces.Box(low=-1, high=1, shape=(5,)) if asymmetric else None
    action_space = gymnasium.spaces.Box(low=-1, high=1, shape=(3,))

    # env
    env = SingleAgentEnv(
        observation_space=observation_space,
        state_space=state_space,
        action_space=action_space,
        num_envs=num_envs,
        device=device,
        ml_framework="torch",
        probability=0.25,
    )

    # agent
    agent = AgentMock(
        observation_space=env.observation_space,
        state_space=env.state_space,
        action_space=env.action_space,
        num_envs=num_envs,
        device=device,
        ml_framework="torch",
    )

    # trainer
    cfg = {
        "timesteps": timesteps,
        "headless": headless,
        "render_interval": render_interval,
        "disable_progressbar": disable_progressbar,
        "close_environment_at_exit": close_environment_at_exit,
        "environment_info": "episode",
        "stochastic_evaluation": stochastic_evaluation,
    }
    check_config_keys(cfg, dataclasses.asdict(TrainerCfg()))
    trainer = StepTrainer(cfg=cfg, env=env, agents=agent)
    # - training
    for _ in range(timesteps):
        trainer.train()
    # - evaluation
    trainer.reset()
    for _ in range(timesteps):
        trainer.eval()


@hypothesis.given(
    num_envs=st.integers(min_value=2, max_value=10),
    num_simultaneous_agents=st.integers(min_value=2, max_value=10),
    # trainer config
    timesteps=st.integers(min_value=1, max_value=50),
    headless=st.booleans(),
    render_interval=st.integers(min_value=1, max_value=5),
    disable_progressbar=st.booleans(),
    close_environment_at_exit=st.booleans(),
    stochastic_evaluation=st.booleans(),
)
@hypothesis.settings(
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
    deadline=None,
    phases=[hypothesis.Phase.explicit, hypothesis.Phase.reuse, hypothesis.Phase.generate],
)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("asymmetric", [True, False])
def test_simultaneous_trainer_single_agent(
    capsys,
    device,
    num_envs,
    num_simultaneous_agents,
    asymmetric,
    # trainer config
    timesteps,
    headless,
    render_interval,
    disable_progressbar,
    close_environment_at_exit,
    stochastic_evaluation,
):
    # check device availability
    if not is_device_available(device, backend="torch"):
        pytest.skip(f"Device {device} not available")

    num_simultaneous_agents = min(num_envs, num_simultaneous_agents)
    scopes = generate_equally_spaced_scopes(
        num_envs=num_envs,
        num_simultaneous_agents=num_simultaneous_agents,
    )

    # spaces
    observation_space = gymnasium.spaces.Box(low=-1, high=1, shape=(4,))
    state_space = gymnasium.spaces.Box(low=-1, high=1, shape=(5,)) if asymmetric else None
    action_space = gymnasium.spaces.Box(low=-1, high=1, shape=(3,))

    # env
    env = SingleAgentEnv(
        observation_space=observation_space,
        state_space=state_space,
        action_space=action_space,
        num_envs=num_envs,
        device=device,
        ml_framework="torch",
        probability=0.25,
    )

    # agents
    agents = [
        AgentMock(
            observation_space=env.observation_space,
            state_space=env.state_space,
            action_space=env.action_space,
            num_envs=scope,
            device=device,
            ml_framework="torch",
        )
        for _, scope in zip(range(num_simultaneous_agents), scopes)
    ]
    assert len(agents) > 1

    # trainer
    cfg = {
        "timesteps": timesteps,
        "headless": headless,
        "render_interval": render_interval,
        "disable_progressbar": disable_progressbar,
        "close_environment_at_exit": close_environment_at_exit,
        "environment_info": "episode",
        "stochastic_evaluation": stochastic_evaluation,
    }
    check_config_keys(cfg, dataclasses.asdict(TrainerCfg()))
    trainer = StepTrainer(cfg=cfg, env=env, agents=agents, scopes=scopes)
    # - training
    for _ in range(timesteps):
        trainer.train()
    # - evaluation
    trainer.reset()
    for _ in range(timesteps):
        trainer.eval()


@hypothesis.given(
    num_envs=st.integers(min_value=1, max_value=10),
    max_num_agents=st.integers(min_value=2, max_value=5),
    # trainer config
    timesteps=st.integers(min_value=1, max_value=50),
    headless=st.booleans(),
    render_interval=st.integers(min_value=1, max_value=5),
    disable_progressbar=st.booleans(),
    close_environment_at_exit=st.booleans(),
    stochastic_evaluation=st.booleans(),
)
@hypothesis.settings(
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
    deadline=None,
    phases=[hypothesis.Phase.explicit, hypothesis.Phase.reuse, hypothesis.Phase.generate],
)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("asymmetric", [True, False])
def test_non_simultaneous_trainer_multi_agent(
    capsys,
    device,
    num_envs,
    max_num_agents,
    asymmetric,
    # trainer config
    timesteps,
    headless,
    render_interval,
    disable_progressbar,
    close_environment_at_exit,
    stochastic_evaluation,
):
    pytest.skip("Skipping test for now. Not implemented yet.")
    # TODO: implement the feature

    # check device availability
    if not is_device_available(device, backend="torch"):
        pytest.skip(f"Device {device} not available")

    # spaces
    observation_spaces = {}
    state_spaces = {}
    action_spaces = {}
    for i in range(max_num_agents):
        uid = f"agent_{i}"
        observation_spaces[uid] = gymnasium.spaces.Box(low=-1, high=1, shape=(max_num_agents,))
        state_spaces[uid] = gymnasium.spaces.Box(low=-1, high=1, shape=(6,)) if asymmetric else None  # common
        action_spaces[uid] = gymnasium.spaces.Box(low=-1, high=1, shape=(max_num_agents - 1,))

    # env
    env = MultiAgentEnv(
        observation_spaces=observation_spaces,
        state_spaces=state_spaces,
        action_spaces=action_spaces,
        num_envs=num_envs,
        device=device,
        ml_framework="torch",
        probability=0.25,
    )

    # agent
    agent = MultiAgentMock(
        possible_agents=env.possible_agents,
        observation_spaces=env.observation_spaces,
        state_spaces=env.state_spaces,
        action_spaces=env.action_spaces,
        num_envs=num_envs,
        device=device,
        ml_framework="torch",
    )

    # trainer
    cfg = {
        "timesteps": timesteps,
        "headless": headless,
        "render_interval": render_interval,
        "disable_progressbar": disable_progressbar,
        "close_environment_at_exit": close_environment_at_exit,
        "environment_info": "episode",
        "stochastic_evaluation": stochastic_evaluation,
    }
    check_config_keys(cfg, dataclasses.asdict(TrainerCfg()))
    trainer = StepTrainer(cfg=cfg, env=env, agents=agent)
    # - training
    for _ in range(timesteps):
        trainer.train()
    # - evaluation
    trainer.reset()
    for _ in range(timesteps):
        trainer.eval()


@hypothesis.given(
    num_envs=st.integers(min_value=2, max_value=10),
    max_num_agents=st.integers(min_value=2, max_value=5),
    num_simultaneous_agents=st.integers(min_value=2, max_value=10),
    # trainer config
    timesteps=st.integers(min_value=1, max_value=50),
    headless=st.booleans(),
    render_interval=st.integers(min_value=1, max_value=5),
    disable_progressbar=st.booleans(),
    close_environment_at_exit=st.booleans(),
    stochastic_evaluation=st.booleans(),
)
@hypothesis.settings(
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
    deadline=None,
    phases=[hypothesis.Phase.explicit, hypothesis.Phase.reuse, hypothesis.Phase.generate],
)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("asymmetric", [True, False])
def test_simultaneous_trainer_multi_agent(
    capsys,
    device,
    num_envs,
    max_num_agents,
    num_simultaneous_agents,
    asymmetric,
    # trainer config
    timesteps,
    headless,
    render_interval,
    disable_progressbar,
    close_environment_at_exit,
    stochastic_evaluation,
):
    pytest.skip("Skipping test for now. Not implemented yet.")
    # TODO: implement the feature

    # check device availability
    if not is_device_available(device, backend="torch"):
        pytest.skip(f"Device {device} not available")

    num_simultaneous_agents = min(num_envs, num_simultaneous_agents)
    scopes = generate_equally_spaced_scopes(
        num_envs=num_envs,
        num_simultaneous_agents=num_simultaneous_agents,
    )

    # spaces
    observation_spaces = {}
    state_spaces = {}
    action_spaces = {}
    for i in range(max_num_agents):
        uid = f"agent_{i}"
        observation_spaces[uid] = gymnasium.spaces.Box(low=-1, high=1, shape=(max_num_agents,))
        state_spaces[uid] = gymnasium.spaces.Box(low=-1, high=1, shape=(6,)) if asymmetric else None  # common
        action_spaces[uid] = gymnasium.spaces.Box(low=-1, high=1, shape=(max_num_agents - 1,))

    # env
    env = MultiAgentEnv(
        observation_spaces=observation_spaces,
        state_spaces=state_spaces,
        action_spaces=action_spaces,
        num_envs=num_envs,
        device=device,
        ml_framework="torch",
        probability=0.25,
    )

    # agents
    agents = [
        MultiAgentMock(
            possible_agents=env.possible_agents,
            observation_spaces=env.observation_spaces,
            state_spaces=env.state_spaces,
            action_spaces=env.action_spaces,
            num_envs=scope,
            device=device,
            ml_framework="torch",
        )
        for _, scope in zip(range(num_simultaneous_agents), scopes)
    ]
    assert len(agents) > 1

    # trainer
    cfg = {
        "timesteps": timesteps,
        "headless": headless,
        "render_interval": render_interval,
        "disable_progressbar": disable_progressbar,
        "close_environment_at_exit": close_environment_at_exit,
        "environment_info": "episode",
        "stochastic_evaluation": stochastic_evaluation,
    }
    check_config_keys(cfg, dataclasses.asdict(TrainerCfg()))
    trainer = StepTrainer(cfg=cfg, env=env, agents=agents, scopes=scopes)
    # - training
    for _ in range(timesteps):
        trainer.train()
    # - evaluation
    trainer.reset()
    for _ in range(timesteps):
        trainer.eval()


@pytest.mark.parametrize("mode", ["train", "eval"])
def test_timesteps_argument_is_forwarded_to_agent(mode):
    class _RecorderAgentMock(AgentMock):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.timesteps = {}

        def pre_interaction(self, *, timestep, timesteps):
            self.timesteps["pre_interaction"] = timesteps

        def act(self, observations, states, *, timestep, timesteps):
            self.timesteps["act"] = timesteps
            return super().act(observations, states, timestep=timestep, timesteps=timesteps)

        def record_transition(self, *, timestep, timesteps, **kwargs):
            self.timesteps["record_transition"] = timesteps
            super().record_transition(timestep=timestep, timesteps=timesteps, **kwargs)

        def post_interaction(self, *, timestep, timesteps):
            self.timesteps["post_interaction"] = timesteps

    # in evaluation, the trainer calls the post-interaction method of the agent's parent class
    class RecorderAgentMock(_RecorderAgentMock):
        pass

    observation_space = gymnasium.spaces.Box(low=-1, high=1, shape=(4,))
    action_space = gymnasium.spaces.Box(low=-1, high=1, shape=(3,))
    env = SingleAgentEnv(
        observation_space=observation_space,
        state_space=None,
        action_space=action_space,
        num_envs=2,
        device="cpu",
        ml_framework="torch",
        probability=0.25,
    )
    agent = RecorderAgentMock(
        observation_space=env.observation_space,
        state_space=env.state_space,
        action_space=env.action_space,
        num_envs=env.num_envs,
        device="cpu",
        ml_framework="torch",
    )
    cfg = {"timesteps": 100, "headless": True, "disable_progressbar": True, "close_environment_at_exit": False}
    trainer = StepTrainer(cfg=cfg, env=env, agents=agent)

    # the total number of timesteps given to the trainer's method must reach every agent's method
    getattr(trainer, mode)(timestep=0, timesteps=10)
    assert agent.timesteps == {
        "pre_interaction": 10,
        "act": 10,
        "record_transition": 10,
        "post_interaction": 10,
    }

    # if not given, it is obtained from the trainer's config
    getattr(trainer, mode)(timestep=1)
    assert set(agent.timesteps.values()) == {100}

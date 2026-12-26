from __future__ import annotations

from typing import Any

import copy
import dataclasses
import sys
import traceback
from contextlib import contextmanager
from threading import BrokenBarrierError
import tqdm

import torch
import torch.multiprocessing as mp

from skrl.agents.torch import Agent
from skrl.envs.wrappers.torch import MultiAgentEnvWrapper, Wrapper
from skrl.multi_agents.torch import MultiAgent
from skrl.trainers.torch import Trainer, TrainerCfg
from skrl.utils import ScopedTimer


def _get_scoped(queue: mp.Queue, scope: tuple[int, int]) -> torch.Tensor | None:
    """Get a tensor from the queue and slice it to the agent's scope.

    :param queue: Queue to get the tensor from.
    :param scope: Agent's scope (start and end indices of the environments).

    :return: Scoped tensor, or ``None`` if the received value is ``None``.
    """
    value = queue.get()
    return None if value is None else value[scope[0] : scope[1]]


def fn_processor(process_index, *args):
    try:
        _fn_processor(process_index, *args)
    except BrokenBarrierError:
        raise
    except BaseException:
        try:
            args[0][process_index].send({"error": traceback.format_exc()[-8000:], "process_index": process_index})
        finally:
            args[2].abort()
        raise


@contextmanager
def _manage_workers(processes, producer_pipes, consumer_pipes, queues):
    try:
        yield
    except BrokenBarrierError as error:
        failures = []
        for pipe in producer_pipes:
            try:
                if pipe.poll():
                    message = pipe.recv()
                    failures.append(f"Worker {message['process_index']}:\n{message['error']}")
            except (EOFError, OSError):
                pass
        detail = "\n".join(failures) if failures else "A worker failed before completing its current task"
        raise RuntimeError(f"Parallel trainer worker failure:\n{detail}") from error
    finally:
        for process in processes:
            if process.pid is not None and process.is_alive():
                process.terminate()
        for process in processes:
            if process.pid is not None:
                process.join()
        for pipe in producer_pipes + consumer_pipes:
            pipe.close()
        for queue in queues:
            queue.cancel_join_thread()
            queue.close()


def _fn_processor(process_index, *args):
    print(f"[INFO] Processor {process_index}: started")

    pipe = args[0][process_index]
    queue = args[1][process_index]
    barrier = args[2]
    scope = args[3][process_index]
    trainer_cfg = args[4]

    agent: Any = None
    _observations = None
    _states = None
    _actions = None

    # wait for the main process to start all the workers
    barrier.wait()

    while True:
        msg = pipe.recv()
        task = msg["task"]

        # terminate process
        if task == "terminate":
            break

        # initialize agent
        elif task == "init":
            agent = queue.get()
            agent.init(trainer_cfg=trainer_cfg)
            print(f"[INFO] Processor {process_index}: init agent {type(agent).__name__} with scope {scope}")
            barrier.wait()

        # execute agent's pre-interaction step
        elif task == "pre_interaction":
            agent.pre_interaction(timestep=msg["timestep"], timesteps=msg["timesteps"])
            barrier.wait()

        # get agent's actions
        elif task == "act":
            _observations = _get_scoped(queue, scope)
            _states = _get_scoped(queue, scope)
            with torch.no_grad():
                with ScopedTimer() as timer:
                    _actions, _outputs = agent.act(
                        _observations, _states, timestep=msg["timestep"], timesteps=msg["timesteps"]
                    )
                    agent.track_data("Stats / Inference time (ms)", timer.elapsed_time_ms)
                if not msg.get("stochastic_evaluation", True):
                    _actions = _outputs.get("mean_actions", _actions)
                if not _actions.is_cuda:
                    _actions.share_memory_()
                queue.put(_actions)
                barrier.wait()

        # record agent's experience
        elif task == "record_transition":
            agent.track_data("Stats / Env stepping time (ms)", msg["env_stepping_time_ms"])
            with torch.no_grad():
                rewards = _get_scoped(queue, scope)
                next_observations = _get_scoped(queue, scope)
                next_states = _get_scoped(queue, scope)
                final_observations = _get_scoped(queue, scope)
                final_states = _get_scoped(queue, scope)
                terminated = _get_scoped(queue, scope)
                truncated = _get_scoped(queue, scope)
                infos = queue.get()
                agent.record_transition(
                    observations=_observations,
                    states=_states,
                    actions=_actions,
                    rewards=rewards,
                    next_observations=next_observations,
                    next_states=next_states,
                    final_observations=final_observations,
                    final_states=final_states,
                    terminated=terminated,
                    truncated=truncated,
                    infos=infos,
                    timestep=msg["timestep"],
                    timesteps=msg["timesteps"],
                )
                barrier.wait()

        # execute agent's post-interaction step
        elif task == "post_interaction":
            agent.post_interaction(timestep=msg["timestep"], timesteps=msg["timesteps"])
            barrier.wait()

        # write data to TensorBoard (evaluation)
        elif task == "eval-record_transition-post_interaction":
            agent.track_data("Stats / Env stepping time (ms)", msg["env_stepping_time_ms"])
            with torch.no_grad():
                rewards = _get_scoped(queue, scope)
                next_observations = _get_scoped(queue, scope)
                next_states = _get_scoped(queue, scope)
                final_observations = _get_scoped(queue, scope)
                final_states = _get_scoped(queue, scope)
                terminated = _get_scoped(queue, scope)
                truncated = _get_scoped(queue, scope)
                infos = queue.get()
                agent.record_transition(
                    observations=_observations,
                    states=_states,
                    actions=_actions,
                    rewards=rewards,
                    next_observations=next_observations,
                    next_states=next_states,
                    final_observations=final_observations,
                    final_states=final_states,
                    terminated=terminated,
                    truncated=truncated,
                    infos=infos,
                    timestep=msg["timestep"],
                    timesteps=msg["timesteps"],
                )
                super(agent.__class__, agent).post_interaction(timestep=msg["timestep"], timesteps=msg["timesteps"])
                barrier.wait()


@dataclasses.dataclass(kw_only=True)
class ParallelTrainerCfg(TrainerCfg):
    """Configuration for the parallel trainer."""


class ParallelTrainer(Trainer):
    def __init__(
        self,
        *,
        env: Wrapper | MultiAgentEnvWrapper,
        agents: Agent | MultiAgent | list[Agent] | list[MultiAgent],
        scopes: list[int] | None = None,
        cfg: ParallelTrainerCfg | dict = {},
    ) -> None:
        """Parallel trainer.

        Train agents in parallel using multiple processes.

        :param env: Environment to train/evaluate on.
        :param agents: Agent(s) to train/evaluate.
        :param scopes: Number of environments for each simultaneous agent to train/evaluate on.
        :param cfg: Configuration dictionary.
        """
        self.cfg: ParallelTrainerCfg
        super().__init__(
            env=env,
            agents=agents,
            scopes=scopes if scopes is not None else [],
            cfg=ParallelTrainerCfg(**cfg) if isinstance(cfg, dict) else cfg,
        )

        mp.set_start_method(method="spawn", force=True)

    def train(self) -> None:
        """Train agents in parallel.

        This method executes the following steps in loop:

        - Pre-interaction (parallel)
        - Compute actions (in parallel)
        - Interact with the environments
        - Render environments
        - Record transitions (in parallel)
        - Post-interaction (in parallel)
        - Reset environments
        """
        # set mode
        if self.num_simultaneous_agents > 1:
            for agent in self.agents:
                agent.enable_training_mode(True)
        else:
            self.agents.enable_training_mode(True)

        # non-simultaneous agents
        if self.num_simultaneous_agents == 1:
            self.agents.init(trainer_cfg=self.cfg)
            super().train()
            return

        # initialize multiprocessing variables
        queues = []
        producer_pipes = []
        consumer_pipes = []
        barrier = mp.Barrier(self.num_simultaneous_agents + 1)
        processes = []

        for i in range(self.num_simultaneous_agents):
            pipe_read, pipe_write = mp.Pipe(duplex=True)
            producer_pipes.append(pipe_write)
            consumer_pipes.append(pipe_read)
            queues.append(mp.Queue())

        # move tensors to shared memory
        for agent in self.agents:
            if agent.memory is not None:
                agent.memory.share_memory()
            for model in agent.models.values():
                try:
                    model.share_memory()
                except RuntimeError:
                    pass

        with _manage_workers(processes, producer_pipes, consumer_pipes, queues):
            # spawn and wait for all processes to start
            for i in range(self.num_simultaneous_agents):
                process = mp.Process(
                    target=fn_processor, args=(i, consumer_pipes, queues, barrier, self.scopes, self.cfg), daemon=True
                )
                processes.append(process)
                process.start()
            barrier.wait()

            # initialize agents
            for pipe, queue, agent in zip(producer_pipes, queues, self.agents):
                pipe.send({"task": "init"})
                queue.put(agent)
            barrier.wait()

            # reset the environments
            observations, infos = self.env.reset()
            states = self.env.state()
            if not observations.is_cuda:
                observations.share_memory_()
            if states is not None and not states.is_cuda:
                states.share_memory_()

            for timestep in tqdm.tqdm(range(self.cfg.timesteps), disable=self.cfg.disable_progressbar, file=sys.stdout):

                # pre-interaction
                for pipe in producer_pipes:
                    pipe.send({"task": "pre_interaction", "timestep": timestep, "timesteps": self.cfg.timesteps})
                barrier.wait()

                # compute actions
                with torch.no_grad():
                    for pipe, queue in zip(producer_pipes, queues):
                        pipe.send(
                            {
                                "task": "act",
                                "timestep": timestep,
                                "timesteps": self.cfg.timesteps,
                            }
                        )
                        queue.put(observations)
                        queue.put(states)

                    barrier.wait()
                    actions = torch.vstack([queue.get() for queue in queues])

                    # step the environments
                    with ScopedTimer() as timer:
                        next_observations, rewards, terminated, truncated, infos = self.env.step(actions)
                        next_states = self.env.state()
                        final_observations, final_states = self.env.final()

                    # render the environments
                    if not self.cfg.headless and not timestep % self.cfg.render_interval:
                        self.env.render()

                    # record the environments' transitions
                    if not rewards.is_cuda:
                        rewards.share_memory_()
                    if not next_observations.is_cuda:
                        next_observations.share_memory_()
                    if next_states is not None and not next_states.is_cuda:
                        next_states.share_memory_()
                    if not final_observations.is_cuda:
                        final_observations.share_memory_()
                    if final_states is not None and not final_states.is_cuda:
                        final_states.share_memory_()
                    if not terminated.is_cuda:
                        terminated.share_memory_()
                    if not truncated.is_cuda:
                        truncated.share_memory_()

                    for pipe, queue in zip(producer_pipes, queues):
                        pipe.send(
                            {
                                "task": "record_transition",
                                "timestep": timestep,
                                "timesteps": self.cfg.timesteps,
                                "env_stepping_time_ms": timer.elapsed_time_ms,
                            }
                        )
                        queue.put(rewards)
                        queue.put(next_observations)
                        queue.put(next_states)
                        queue.put(final_observations)
                        queue.put(final_states)
                        queue.put(terminated)
                        queue.put(truncated)
                        queue.put(infos)
                    barrier.wait()

                # post-interaction
                for pipe in producer_pipes:
                    pipe.send({"task": "post_interaction", "timestep": timestep, "timesteps": self.cfg.timesteps})
                barrier.wait()

                # reset environments
                # - parallel/vectorized environments (single or multi-agent)
                if self.env.num_envs > 1:
                    observations.copy_(next_observations)
                    if states is not None:
                        states.copy_(next_states)
                # - single environment
                else:
                    raise RuntimeError("Parallel trainer is not supported for single environment")

            # terminate processes
            for pipe in producer_pipes:
                pipe.send({"task": "terminate"})

            # join processes
            for process in processes:
                process.join()

    def eval(self) -> None:
        """Evaluate agents sequentially.

        This method executes the following steps in loop:

        - Pre-interaction (in parallel)
        - Compute actions (in parallel)
        - Interact with the environments
        - Render environments
        - Record transitions (in parallel)
        - Reset environments
        """
        # set running mode
        if self.num_simultaneous_agents > 1:
            for agent in self.agents:
                agent.enable_training_mode(False)
        else:
            self.agents.enable_training_mode(False)

        # non-simultaneous agents
        if self.num_simultaneous_agents == 1:
            self.agents.init(trainer_cfg=self.cfg)
            super().eval()
            return

        # initialize multiprocessing variables
        queues = []
        producer_pipes = []
        consumer_pipes = []
        barrier = mp.Barrier(self.num_simultaneous_agents + 1)
        processes = []

        for i in range(self.num_simultaneous_agents):
            pipe_read, pipe_write = mp.Pipe(duplex=True)
            producer_pipes.append(pipe_write)
            consumer_pipes.append(pipe_read)
            queues.append(mp.Queue())

        # move tensors to shared memory
        for agent in self.agents:
            if agent.memory is not None:
                agent.memory.share_memory()
            for model in agent.models.values():
                if model is not None:
                    try:
                        model.share_memory()
                    except RuntimeError:
                        pass

        with _manage_workers(processes, producer_pipes, consumer_pipes, queues):
            # spawn and wait for all processes to start
            for i in range(self.num_simultaneous_agents):
                process = mp.Process(
                    target=fn_processor, args=(i, consumer_pipes, queues, barrier, self.scopes, self.cfg), daemon=True
                )
                processes.append(process)
                process.start()
            barrier.wait()

            # initialize agents
            for pipe, queue, agent in zip(producer_pipes, queues, self.agents):
                pipe.send({"task": "init"})
                queue.put(agent)
            barrier.wait()

            # reset the environments
            observations, infos = self.env.reset()
            states = self.env.state()
            if not observations.is_cuda:
                observations.share_memory_()
            if states is not None and not states.is_cuda:
                states.share_memory_()

            for timestep in tqdm.tqdm(range(self.cfg.timesteps), disable=self.cfg.disable_progressbar, file=sys.stdout):

                # pre-interaction
                for pipe in producer_pipes:
                    pipe.send({"task": "pre_interaction", "timestep": timestep, "timesteps": self.cfg.timesteps})
                barrier.wait()

                # compute actions
                with torch.no_grad():
                    for pipe, queue in zip(producer_pipes, queues):
                        pipe.send(
                            {
                                "task": "act",
                                "timestep": timestep,
                                "timesteps": self.cfg.timesteps,
                                "stochastic_evaluation": self.cfg.stochastic_evaluation,
                            }
                        )
                        queue.put(observations)
                        queue.put(states)

                    barrier.wait()
                    actions = torch.vstack([queue.get() for queue in queues])

                    # step the environments
                    with ScopedTimer() as timer:
                        next_observations, rewards, terminated, truncated, infos = self.env.step(actions)
                        next_states = self.env.state()
                        final_observations, final_states = self.env.final()

                    # render the environments
                    if not self.cfg.headless and not timestep % self.cfg.render_interval:
                        self.env.render()

                    # write data to TensorBoard
                    if not rewards.is_cuda:
                        rewards.share_memory_()
                    if not next_observations.is_cuda:
                        next_observations.share_memory_()
                    if next_states is not None and not next_states.is_cuda:
                        next_states.share_memory_()
                    if not final_observations.is_cuda:
                        final_observations.share_memory_()
                    if final_states is not None and not final_states.is_cuda:
                        final_states.share_memory_()
                    if not terminated.is_cuda:
                        terminated.share_memory_()
                    if not truncated.is_cuda:
                        truncated.share_memory_()

                # post-interaction
                for pipe, queue in zip(producer_pipes, queues):
                    pipe.send(
                        {
                            "task": "eval-record_transition-post_interaction",
                            "timestep": timestep,
                            "timesteps": self.cfg.timesteps,
                            "env_stepping_time_ms": timer.elapsed_time_ms,
                        }
                    )
                    queue.put(rewards)
                    queue.put(next_observations)
                    queue.put(next_states)
                    queue.put(final_observations)
                    queue.put(final_states)
                    queue.put(terminated)
                    queue.put(truncated)
                    queue.put(infos)
                barrier.wait()

                # reset environments
                # - parallel/vectorized environments (single or multi-agent)
                if self.env.num_envs > 1:
                    observations.copy_(next_observations)
                    if states is not None:
                        states.copy_(next_states)
                # - single environment
                else:
                    raise RuntimeError("Parallel trainer is not supported for single environment")

            # terminate processes
            for pipe in producer_pipes:
                pipe.send({"task": "terminate"})

            # join processes
            for process in processes:
                process.join()

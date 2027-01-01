import argparse
import math
import os
from mpe2 import simple_spread_v3

# import the vectorized MPE2 environment (mpe2_vectorized_env.py, in this directory)
from mpe2_vectorized_env import VectorizedParallelEnv
from pettingzoo.utils import BaseParallelWrapper

import flax.linen as nn
import jax
import jax.numpy as jnp

# import the skrl components to build the RL system
from skrl import logger
from skrl.envs.wrappers.jax import wrap_env
from skrl.memories.jax import RandomMemory
from skrl.models.jax import DeterministicMixin, Model
from skrl.multi_agents.jax.had3qn import HAD3QN, HAD3QN_CFG
from skrl.trainers.jax import SequentialTrainer
from skrl.utils import set_seed
from skrl.utils.spaces.jax import compute_joint_space


# parse arguments
parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=20, help="Number of environments")
parser.add_argument("--num_workers", type=int, default=4, help="Number of environment worker processes")
parser.add_argument("--timesteps", type=int, default=500000, help="Number of timesteps (steps of all environments)")
parser.add_argument("--headless", action="store_true", help="Run in headless mode (no rendering)")
parser.add_argument("--seed", type=int, default=None, help="Random seed")
parser.add_argument("--checkpoint", type=str, default=None, help="Load checkpoint from path")
parser.add_argument("--eval", action="store_true", help="Run in evaluation mode (logging/checkpointing disabled)")
args, _ = parser.parse_known_args()


# seed for reproducibility
set_seed(args.seed)  # e.g. `set_seed(42)` for fixed seed


# define the linear layer used by the models
# - weights and biases are initialized from a uniform distribution bounded by 1 / sqrt(input size) (as in PyTorch)
def linear(x, output_size):
    bound = 1 / math.sqrt(x.shape[-1])

    def init(key, shape, dtype=jnp.float32):
        return jax.random.uniform(key, shape, dtype, minval=-bound, maxval=bound)

    return nn.Dense(output_size, kernel_init=init, bias_init=init)(x)


# define models (deterministic models) using mixins
class DuelingQNetwork(DeterministicMixin, Model):
    use_states: bool = False  # declared as a field, since Flax only preserves the module's fields when calling it

    def __init__(self, observation_space, state_space, action_space, device, use_states=False, **kwargs):
        Model.__init__(
            self,
            observation_space=observation_space,
            state_space=state_space,
            action_space=action_space,
            device=device,
            **kwargs,
        )
        self.use_states = use_states
        DeterministicMixin.__init__(self)

    @nn.compact  # marks the given module method allowing inlined submodules
    def __call__(self, inputs, role):
        x = nn.relu(linear(inputs["states"] if self.use_states else inputs["observations"], 128))
        features = nn.relu(linear(x, 128))
        value = linear(nn.hard_swish(linear(features, 128)), 1)
        advantages = linear(nn.hard_swish(linear(features, 128)), self.num_actions)
        return value + advantages - advantages.mean(axis=-1, keepdims=True), {}


# define a PettingZoo wrapper to give each agent the team reward (the sum of the agents' rewards)
class TeamReward(BaseParallelWrapper):
    def step(self, actions):
        observations, rewards, terminations, truncations, infos = self.env.step(actions)
        team_reward = sum(rewards.values())
        return observations, {uid: team_reward for uid in rewards}, terminations, truncations, infos


# load the environment (vectorized MPE2 environment whose outputs are batched per agent)
task_name = "simple_spread_discrete"
env = VectorizedParallelEnv(
    lambda i: TeamReward(
        simple_spread_v3.parallel_env(
            continuous_actions=False,
            max_cycles=25,
            render_mode="human" if not args.headless and i == 0 else None,
        )
    ),
    num_envs=args.num_envs,
    num_workers=args.num_workers,
)
# wrap the environment
env = wrap_env(env, wrapper="pettingzoo")

device = env.device


# instantiate a replay memory per agent (the same transitions are sampled from all the memories,
# so they must have the same size and number of environments)
memories = {}
for agent_name in env.possible_agents:
    memories[agent_name] = RandomMemory(memory_size=50000, num_envs=env.num_envs, device=device)


# instantiate the agent's models (function approximators).
# HAD3QN requires 4 models per agent, visit its documentation for more details
# https://skrl.readthedocs.io/en/latest/api/multi_agents/had3qn.html#models
# - the critics (which take the environment state and the joint action of all agents) are shared by all agents:
#   the same instances are used for each. They are built with the joint action space of all agents
joint_action_space = compute_joint_space(
    [env.action_space(agent_name) for agent_name in env.possible_agents], mode="product"
)
critic = DuelingQNetwork(
    env.observation_space(env.possible_agents[0]),
    env.state_space(env.possible_agents[0]),
    joint_action_space,
    device,
    use_states=True,
)
target_critic = DuelingQNetwork(
    env.observation_space(env.possible_agents[0]),
    env.state_space(env.possible_agents[0]),
    joint_action_space,
    device,
    use_states=True,
)
models = {}
for agent_name in env.possible_agents:
    models[agent_name] = {}
    models[agent_name]["q_network"] = DuelingQNetwork(
        env.observation_space(agent_name), env.state_space(agent_name), env.action_space(agent_name), device
    )
    models[agent_name]["target_q_network"] = DuelingQNetwork(
        env.observation_space(agent_name), env.state_space(agent_name), env.action_space(agent_name), device
    )
    models[agent_name]["critic"] = critic
    models[agent_name]["target_critic"] = target_critic

# instantiate models' state dict
for agent_name in env.possible_agents:
    for role, model in models[agent_name].items():
        model.init_state_dict(role=role)


# configure and instantiate the agent (visit its documentation to see all the options)
# https://skrl.readthedocs.io/en/latest/api/multi_agents/had3qn.html#configuration-and-hyperparameters
cfg = HAD3QN_CFG()
cfg.gradient_steps = 1
cfg.batch_size = 1000
cfg.discount_factor = 0.95
cfg.polyak = 0.005
cfg.learning_rate = (5e-4, 1e-3)  # (Q-networks, critic)
cfg.random_timesteps = 500
cfg.learning_starts = 500
cfg.update_interval = 1
cfg.target_update_interval = 1
cfg.exploration_scheduler = lambda timestep, timesteps: 0.05  # constant epsilon
cfg.fixed_order = False
# logging to TensorBoard and write checkpoints (in timesteps)
cfg.experiment.write_interval = "auto" if not args.eval else 0
cfg.experiment.checkpoint_interval = "auto" if not args.eval else 0
cfg.experiment.directory = f"runs/jax/{task_name}"

agent = HAD3QN(
    possible_agents=env.possible_agents,
    models=models,
    memories=memories,
    cfg=cfg,
    observation_spaces=env.observation_spaces,
    state_spaces=env.state_spaces,
    action_spaces=env.action_spaces,
    device=device,
)


# configure and instantiate the RL trainer
cfg_trainer = {"timesteps": args.timesteps // env.num_envs, "headless": args.headless}
trainer = SequentialTrainer(cfg=cfg_trainer, env=env, agents=agent)

if args.checkpoint:
    if not os.path.exists(args.checkpoint):
        logger.error(f"Checkpoint file not found: '{args.checkpoint}'")
        exit(1)
    agent.load(args.checkpoint)

trainer.train() if not args.eval else trainer.eval()

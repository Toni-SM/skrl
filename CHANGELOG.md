# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [Unreleased]
### Added
- Add HAA2C, HAD3QN, HADDPG, HAPPO, HASAC, HATD3, MADDPG and MATD3 multi-agents in PyTorch and JAX,
  and HATRPO multi-agent in PyTorch
- Add utility to export PyTorch and JAX models (and their preprocessors) as ONNX files
- Add the `models.shared` field to the runners' configuration to define the relations between models:
  roles that share the same model, and models shared by all the agents. Deprecate the `models.separate` field

### Changed (breaking changes)
- Add the `final` method to environment wrappers to get the observations and states with which the last transitions
  ended (before the auto-reset of environments, if any). Trainers forward them to the agents' and multi-agents'
  `record_transition` method through the new `final_observations` and `final_states` arguments
- Drop support for PyTorch versions prior to 2.5.0 (the previous supported version was 1.11)
  and remove the `verbose` argument from the `KLAdaptiveLR` scheduler, since it is deprecated in PyTorch
- Drop support for JAX versions prior to 0.6.0 and Flax versions prior to 0.10.7
  (the previous supported versions were 0.4.31 and 0.9.0, respectively)
- Improve the performance of JAX memory sampling and writing, and of JAX models' soft parameter update.
  Memories are updated in-place when adding samples: tensors obtained via `get_tensor_by_name` are only valid
  until the next call to `add_samples`
- Add the entropy of the distribution to the outputs of the JAX categorical and multi-categorical models
  and change the argument of the `get_entropy` from `stddev` to `outputs`

### Fixed
- Fix TRPO accepting backtracking steps with insufficient surrogate improvement
- Fix NaN entropy loss in JAX agents and multi-agents when using categorical or multi-categorical models

### Removed
- Remove the internal `_tensor_<name>` properties from memories. Use the `get_tensor_by_name` method instead
- Remove the unused `tensors_view` attribute from JAX memories, which doubled their device memory usage.
  Reshape the output of the `get_tensor_by_name` method instead

## [2.1.2] - 2026-11-14
### Changed
- Annotate tensors/arrays and devices with per-framework `Tensor` and `Device` type aliases
  (`skrl.utils.framework.<framework>.types`) to keep the source code of the framework implementations aligned
- Update the MuJoCo Playground environment loader and wrappers to MuJoCo Playground 1.0.0 (PyTorch and MuJoCo Warp based).
  Older (JAX/MJX based) versions of MuJoCo Playground are not supported

### Fixed
- Fix PyTorch RNN agents storing in memory the policy/value RNN states of the next step instead of the current one
- Fix JAX distributed launcher not propagating worker failures and not validating the launch configuration
- Fix PyTorch distributed gradient reduction for non-contiguous gradients
- Fix `sample_space` returning the same batch on consecutive calls (e.g., models' random actions)

## [2.1.1] - 2026-10-20
### Changed (breaking changes)
- Update the Isaac Lab environment loader to Isaac Lab 3. Older versions of Isaac Lab are not supported

### Fixed
- Fix Warp PPO agent's update not preprocessing sampled observations/states after the first learning epoch
- Fix Warp Gaussian model sampling and log standard deviation gradients
- Fix sequential trainer's single-environment multi-agent reset when agents finish/leave the episode
- Fix JAX and Warp Ornstein-Uhlenbeck noise's mean reversion and innovations sampled with twice the standard deviation
- Fix JAX and Warp Gaussian noise sampling with twice the standard deviation
- Fix PyTorch multivariate Gaussian model using the variance instead of the standard deviation as covariance factor
- Fix PyTorch TRPO agent's KL divergence using the wrong sign for the log standard deviation term
- Fix Gym space conversion dropping the `start` of `Discrete` spaces and the `dtype` of `MultiDiscrete` spaces

### Removed (breaking changes)
- Remove the `random_timesteps` and `learning_starts` configuration fields from on-policy agents/multi-agents

## [2.1.0] - 2026-05-10
### Changed
- Improving the robustness and learning capabilities of on-policy algorithms:
  - Sample data from memory using per-epoch mini-batch shuffling
  - Sum-reduce policy entropy to prevent collapse into near-deterministic stand still behavior
- Set the random memory `replacement` argument to false by default

### Fixed
- Fix time limits handling of truncation signals in on-policy agents/multi-agents
- Fix the indexing of finished episodes for cumulative rewards and timestep tracking

## [2.0.0] - 2026-04-08

Summary of the most relevant features:
- RL algorithm implementations in NVIDIA Warp
- Differentiate between environment observations and states (also known as privileged observation)
- Support for MuJoCo Playground and ManiSkill environments

### Added
- Implement RL algorithms in NVIDIA Warp
- Add loader and wrapper for MuJoCo Playground environments
- Add wrapper for ManiSkill environments
- Add Tabular model instantiator (epsilon-greedy variant)
- Add `clip_mean_actions` parameter to Gaussian and Multivariate Gaussian models
- Add `render_interval` option to trainers to specify the rendering interval for the environments
- Add `compute_space_limits` space utility to get Gymnasium spaces' limits
- Add `ScopedTimer` utils to measure code execution time
- Add `SummaryWriter` implementation to log data to TensorBoard without relying on third-party libraries
- Log agent inference and algorithm update, and environment steeping time to TensorBoard

### Changed
- Update minimum supported Python version to 3.10
- Drop support for PyTorch versions prior to 1.11 (the previous supported version was 1.10)
- Call observation/state preprocessors once when computing the actions during training

### Changed (breaking changes)
- Refactor the library to differentiate between environment observations and states (also known as privileged observation)
- Implement agent/multi-agent and trainer configurations using Python Data Classes
  - Unify the different learning rate settings under the `learning_rate` configuration
  - Rename `lambda` to `gae_lambda`
  - Remove the `clip_predicted_values` redundant configuration by checking for `value_clip > 0`
  - Remove specific exploration noise settings (`initial_scale`, `final_scale` and `timesteps`)
    in favor of generic scheduling functions
- Update tabular model definition to operate in any number of parallel environments
- Refactor multi-agent environment wrappers to support homogeneous and heterogeneous states spaces

### Fixed
- Add entropy loss to the policy loss for on-policy agents/mulit-agents in JAX
- Fix time limits handling for termination and truncation signals
- Fix the randomness of the environments by seeding right after initialization (on the first reset)

### Removed
- Remove NumPy backend for JAX implementation
- Remove checkpoints/models migration support from other RL libraries
- Remove support for Isaac Gym and Omniverse Isaac Gym environments (deprecated in favor of Isaac Lab)
- Remove support for Brax and DeepMind environments (in favor of MuJoCo Playground environments)
- Remove support for Bi-DexHands and robosuite environments
- Remove Isaac Gym (web viewer, inverse kinematic) and Omniverse Isaac Gym (local environment instance, inverse kinematic) utils

## [1.4.3] - 2025-03-29
### Changed
- Update the GitHub Actions workflows for testing and coverage
- Update minimum supported Python version to 3.8 and minimum dependencies versions

### Fixed
- Fix environment wrapper issues with spaces utilities's keyword-only arguments (introduced in previous version)
- Fix noise device definition in runner implementations

## [1.4.2] - 2025-03-18
### Added
- Add Multi-Categorical model instantiator
- Add `one_hot_encoding` function to model instantiators to one-hot encode `Discrete` and `MultiDiscrete` tensorized spaces
- Allow `None` type spaces and samples/values in spaces utilities and define keyword-only arguments

### Fixed
- Cast model instantiator's `initial_log_std` parameter to `float` in PyTorch
- Fix common property overwriting (e.g. `clip_actions`) in shared models composed of different mixin types

## [1.4.1] - 2025-01-27
### Fixed
- Force the use of the device local to process in distributed runs in JAX
- Update runner implementation to parse noises definitions for off-policy agents

## [1.4.0] - 2025-01-16
### Added
- Utilities to operate on Gymnasium spaces (`Box`, `Discrete`, `MultiDiscrete`, `Tuple` and `Dict`)
- `parse_device` static method in ML framework configuration (used in library components to set up the device)
- Model instantiator support for different shared model structures in PyTorch
- Support for automatic mixed precision training in PyTorch
- `init_state_dict` method to initialize model's lazy modules in PyTorch
- Model instantiators `fixed_log_std` parameter to define immutable log standard deviations
- Define the `stochastic_evaluation` trainer config to allow the use of the actions returned by the agent's model
  as-is instead of deterministic actions (mean-actions in Gaussian-based models) during evaluation.
  Make the return of deterministic actions the default behavior.

### Changed
- Call agent's `pre_interaction` method during evaluation
- Use spaces utilities to process states, observations and actions for all the library components
- Update model instantiators definitions to process supported fundamental and composite Gymnasium spaces
- Make flattened tensor storage in memory the default option (revert changed introduced in version 1.3.0)
- Drop support for PyTorch versions prior to 1.10 (the previous supported version was 1.9)
- Update KL Adaptive learning rate scheduler implementation to match Optax's behavior in JAX
- Update AMP agent to use the environment's terminated and truncated data, and the KL Adaptive learning rate scheduler
- Update runner implementations to support definition of arbitrary agents and their models
- Speed up PyTorch implementation:
  - Disable argument checking when instantiating distributions
  - Replace PyTorch's `BatchSampler` by Python slice when sampling data from memory

### Changed (breaking changes: style)
- Format code using Black code formatter (it's ugly, yes, but it does its job)

### Fixed
- Move the batch sampling inside gradient step loop for DQN, DDQN, DDPG (RNN), TD3 (RNN), SAC and SAC (RNN)
- Model state dictionary initialization for composite Gymnasium spaces in JAX
- Add missing `reduction` parameter to Gaussian model instantiator
- Optax's learning rate schedulers integration in JAX implementation
- Isaac Lab wrapper's multi-agent state retrieval with gymnasium 1.0
- Treat truncation signal when computing 'done' (environment reset)

### Removed
- Remove OpenAI Gym (`gym`) from dependencies and source code. **skrl** continues to support gym environments,
  it is just not installed as part of the library. If it is needed, it needs to be installed manually.
  Any gym-based environment wrapper must use the `convert_gym_space` space utility to operate

## [1.3.0] - 2024-09-11
### Added
- Distributed multi-GPU and multi-node learning (JAX implementation)
- Utilities to start multiple processes from a single program invocation for distributed learning using JAX
- Model instantiators `return_source` parameter to get the source class definition used to instantiate the models
- `Runner` utility to run training/evaluation workflows in a few lines of code
- Wrapper for Isaac Lab multi-agent environments
- Wrapper for Google Brax environments

### Changed
- Move the KL reduction from the PyTorch `KLAdaptiveLR` class to each agent that uses it in distributed runs
- Move the PyTorch distributed initialization from the agent base class to the ML framework configuration
- Upgrade model instantiator implementations to support CNN layers and complex network definitions,
  and implement them using dynamic execution of Python code
- Update Isaac Lab environment loader argument parser options to match Isaac Lab version
- Allow to store tensors/arrays with their original dimensions in memory and make it the default option

### Changed (breaking changes)
- Decouple the observation and state spaces in single and multi-agent environment wrappers and add the `state`
  method to get the state of the environment
- Simplify multi-agent environment wrapper API by removing shared space properties and methods

### Fixed
- Catch TensorBoard summary iterator exceptions in `TensorboardFileIterator` postprocessing utils
- Fix automatic wrapper detection issue (introduced in previous version) for Isaac Gym (previews),
  DeepMind and vectorized Gymnasium environments
- Fix vectorized/parallel environments `reset` method return values when called more than once
- Fix IPPO and MAPPO `act` method return values when JAX-NumPy backend is enabled

## [1.2.0] - 2024-06-23
### Added
- Define the `environment_info` trainer config to log environment info (PyTorch implementation)
- Add support to automatically compute the write and checkpoint intervals and make it the default option
- Single forward-pass in shared models
- Distributed multi-GPU and multi-node learning (PyTorch implementation)

### Changed
- Update Orbit-related source code and docs to Isaac Lab

### Fixed
- Move the batch sampling inside gradient step loop for DDPG and TD3
- Perform JAX computation on the selected device

## [1.1.0] - 2024-02-12
### Added
- `MultiCategoricalMixin` to operate `MultiDiscrete` action spaces

### Changed (breaking changes)
- Rename the `ManualTrainer` to `StepTrainer`
- Output training/evaluation progress messages to system's stdout
- Get single observation/action spaces for vectorized environments
- Update Isaac Orbit environment wrapper

## [1.0.0] - 2023-08-16

Transition from pre-release versions (`1.0.0-rc.1` and`1.0.0-rc.2`) to a stable version.

This release also announces the publication of the **skrl** paper in the Journal of
Machine Learning Research (JMLR): https://www.jmlr.org/papers/v24/23-0112.html

Summary of the most relevant features:
- RL algorithm implementations in JAX
- New documentation theme and structure
- Multi-agent Reinforcement Learning (MARL)

## [1.0.0-rc.2] - 2023-08-11
### Added
- Get truncation from `time_outs` info in Isaac Gym, Isaac Orbit and Omniverse Isaac Gym environments
- Time-limit (truncation) bootstrapping in on-policy actor-critic agents
- Model instantiators `initial_log_std` parameter to set the log standard deviation's initial value

### Changed (breaking changes)
- Structure environment loaders and wrappers file hierarchy coherently.
  Import statements now follow the next convention:
  - Wrappers (e.g.):
    - `from skrl.envs.wrappers.torch import wrap_env`
    - `from skrl.envs.wrappers.jax import wrap_env`
  - Loaders (e.g.):
    - `from skrl.envs.loaders.torch import load_omniverse_isaacgym_env`
    - `from skrl.envs.loaders.jax import load_omniverse_isaacgym_env`

### Changed
- Drop support for PyTorch versions prior to 1.9 (the previous supported version was 1.8)

## [1.0.0-rc.1] - 2023-07-25
### Added
- Implement RL algorithms in JAX (Flax/Optax)
- RPO agent
- IPPO and MAPPO multi-agent
- Multi-agent base class
- Bi-DexHands environment loader
- Wrapper for Bi-DexHands environments
- Wrapper for PettingZoo environments
- Parameters `num_envs`, `headless` and `cli_args` for configuring Isaac Gym, Isaac Orbit
  and Omniverse Isaac Gym environments when they are loaded

### Changed
- Migrate to `pyproject.toml` Python package development
- Define ML framework dependencies as optional dependencies in the library installer
- Move agent implementations with recurrent models to a separate file
- Allow closing the environment at the end of execution instead of after training/evaluation
- Documentation theme from *sphinx_rtd_theme* to *furo*
- Update documentation structure and examples

### Fixed
- Compatibility for Isaac Sim or OmniIsaacGymEnvs (2022.2.0 or earlier)
- Disable PyTorch gradient computation during the environment stepping
- Get categorical models' entropy
- Typo in `KLAdaptiveLR` learning rate scheduler
  (Keep the old name for compatibility with the examples of previous versions.
  The old name will be removed in future releases)

## [0.10.2] - 2023-03-23
### Changed
- Update loader and utils for OmniIsaacGymEnvs 2022.2.1.0
- Update Omniverse Isaac Gym real-world examples

## [0.10.1] - 2023-01-26
### Fixed
- TensorBoard writer instantiation when `write_interval` is zero

## [0.10.0] - 2023-01-22
### Added
- Isaac Orbit environment loader
- Wrap an Isaac Orbit environment
- Gaussian-Deterministic shared model instantiator

## [0.9.1] - 2023-01-17
### Added
- Utility for downloading models from Hugging Face Hub

### Fixed
- Initialization of agent components if they have not been defined
- Manual trainer `train`/`eval` method default arguments

## [0.9.0] - 2023-01-13
### Added
- Support for Farama Gymnasium interface
- Wrapper for robosuite environments
- Weights & Biases integration
- Set the running mode (training or evaluation) of the agents
- Allow clipping the gradient norm for DDPG, TD3 and SAC agents
- Initialize model biases
- Add RNN (RNN, LSTM, GRU and any other variant) support for A2C, DDPG, PPO, SAC, TD3 and TRPO agents
- Allow disabling training/evaluation progressbar
- Farama Shimmy and robosuite examples
- KUKA LBR iiwa real-world example

### Changed (breaking changes)
- Forward model inputs as a Python dictionary
- Returns a Python dictionary with extra output values in model calls

### Changed
- Adopt the implementation of `terminated` and `truncated` over `done` for all environments

### Fixed
- Omniverse Isaac Gym simulation speed for the Franka Emika real-world example
- Call agents' method `record_transition` instead of parent method
to allow storing samples in memories during evaluation
- Move TRPO policy optimization out of the value optimization loop
- Access to the categorical model distribution
- Call reset only once for Gym/Gymnasium vectorized environments

### Removed
- Deprecated method `start` in trainers

## [0.8.0] - 2022-10-03
### Added
- AMP agent for physics-based character animation
- Manual trainer
- Gaussian model mixin
- Support for creating shared models
- Parameter `role` to model methods
- Wrapper compatibility with the new OpenAI Gym environment API
- Internal library colored logger
- Migrate checkpoints/models from other RL libraries to **skrl** models/agents
- Configuration parameter `store_separately` to agent configuration dict
- Save/load agent modules (models, optimizers, preprocessors)
- Set random seed and configure deterministic behavior for reproducibility
- Benchmark results for Isaac Gym and Omniverse Isaac Gym on the GitHub discussion page
- Franka Emika real-world example

### Changed (breaking changes)
- Models implementation as Python mixin

### Changed
- Multivariate Gaussian model (`GaussianModel` until 0.7.0) to `MultivariateGaussianMixin`
- Trainer's `cfg` parameter position and default values
- Show training/evaluation display progress using `tqdm`
- Update Isaac Gym and Omniverse Isaac Gym examples

### Fixed
- Missing recursive arguments during model weights initialization
- Tensor dimension when computing preprocessor parallel variance
- Models' clip tensors dtype to `float32`

### Removed
- Parameter `inference` from model methods
- Configuration parameter `checkpoint_policy_only` from agent configuration dict

## [0.7.0] - 2022-07-11
### Added
- A2C agent
- Isaac Gym (preview 4) environment loader
- Wrap an Isaac Gym (preview 4) environment
- Support for OpenAI Gym vectorized environments
- Running standard scaler for input preprocessing
- Installation from PyPI (`pip install skrl`)

## [0.6.0] - 2022-06-09
### Added
- Omniverse Isaac Gym environment loader
- Wrap an Omniverse Isaac Gym environment
- Save best models during training

## [0.5.0] - 2022-05-18
### Added
- TRPO agent
- Wrapper for DeepMind environments
- KL Adaptive learning rate scheduler
- Handle `gym.spaces.Dict` observation spaces (OpenAI Gym and DeepMind environments)
- Forward environment info to agent `record_transition` method
- Expose and document the random seeding mechanism
- Define rewards shaping function in agents' config
- Define learning rate scheduler in agents' config
- Improve agent's algorithm description in documentation (PPO and TRPO at the moment)

### Changed
- Compute the Generalized Advantage Estimation (GAE) in agent `_update` method
- Move noises definition to `resources` folder
- Update the Isaac Gym examples

### Removed
- `compute_functions` for computing the GAE from memory base class

## [0.4.1] - 2022-03-22
### Added
- Examples of all Isaac Gym environments (preview 3)
- TensorBoard file iterator for data post-processing

### Fixed
- Init and evaluate agents in ParallelTrainer

## [0.4.0] - 2022-03-09
### Added
- CEM, SARSA and Q-learning agents
- Tabular model
- Parallel training using multiprocessing
- Isaac Gym utilities

### Changed
- Initialize agents in a separate method
- Change the name of the `networks` argument to `models`

### Fixed
- Reset environments after post-processing

## [0.3.0] - 2022-02-07
### Added
- DQN and DDQN agents
- Export memory to files
- Postprocessing utility to iterate over memory files
- Model instantiator utility to allow fast development
- More examples and contents in the documentation

### Fixed
- Clip actions using the whole space's limits

## [0.2.0] - 2022-01-18
### Added
- First official release

from __future__ import annotations

from typing import Any, Literal, Type

import copy
import dataclasses
import math  # noqa

from skrl import logger
from skrl.agents.torch import Agent
from skrl.envs.wrappers.torch import MultiAgentEnvWrapper, Wrapper
from skrl.models.torch import Model
from skrl.resources.noises.torch import GaussianNoise, OrnsteinUhlenbeckNoise  # noqa
from skrl.resources.preprocessors.torch import RunningStandardScaler  # noqa
from skrl.resources.schedulers.torch import KLAdaptiveLR  # noqa
from skrl.trainers.torch import Trainer
from skrl.utils import set_seed
from skrl.utils.spaces.torch import compute_joint_space


class Runner:
    def __init__(self, env: Wrapper | MultiAgentEnvWrapper, cfg: dict[str, Any], *, verbose: bool = False) -> None:
        """Experiment runner.

        Configure and instantiate skrl components to execute training/evaluation workflows in a few lines of code.

        :param env: Environment to train on.
        :param cfg: Runner configuration.
        :param verbose: Whether to print extra information about the setup.
        """
        self._env = env
        self._verbose = verbose

        # check for configuration compatibility
        self._cfg = self._check_cfg_compatibility(copy.deepcopy(cfg))

        # set random seed
        set_seed(self._cfg.get("seed"))

        self._models = self._generate_models(self._env, copy.deepcopy(self._cfg))
        self._agent = self._generate_agent(self._env, copy.deepcopy(self._cfg), self._models)
        self._trainer = self._generate_trainer(self._env, copy.deepcopy(self._cfg), self._agent)

    @property
    def trainer(self) -> Trainer:
        """Trainer instance."""
        return self._trainer

    @property
    def agent(self) -> Agent:
        """Agent instance."""
        return self._agent

    @staticmethod
    def load_cfg_from_yaml(path: str) -> dict:
        """Load a runner configuration from a yaml file.

        :param path: File path.

        :return: Loaded configuration, or an empty dict if an error has occurred.
        """
        try:
            import yaml
        except Exception as e:
            logger.error(f"{e}. Install PyYAML with 'pip install pyyaml'")
            return {}

        try:
            with open(path) as file:
                return yaml.safe_load(file)
        except Exception as e:
            logger.error(f"Loading yaml error: {e}")
            return {}

    def _check_cfg_compatibility(self, cfg: dict) -> dict:
        """Check for configuration compatibility.

        :param cfg: Configuration dictionary to check for compatibility.

        :return: Updated dictionary.
        """
        # rename 'lambda' to 'gae_lambda'
        if "lambda" in cfg.get("agent", {}):
            logger.warning("The 'lambda' field in the configuration is deprecated. Use 'gae_lambda' instead")
            cfg["agent"]["gae_lambda"] = cfg["agent"]["lambda"]
            del cfg["agent"]["lambda"]
        # remove 'clip_predicted_values' redundant configuration by using 'value_clip'
        if "clip_predicted_values" in cfg.get("agent", {}):
            logger.warning(
                "The 'clip_predicted_values' field in the configuration is deprecated. "
                "Use a 'value_clip' value greater than 0 to clip the predicted values instead"
            )
            value_clip = cfg["agent"].get("value_clip", 0.2)
            cfg["agent"]["value_clip"] = value_clip if cfg["agent"]["clip_predicted_values"] else 0.0
            del cfg["agent"]["clip_predicted_values"]
        # replace `state_preprocessor` by `observation_preprocessor` if the latter is not defined
        if "state_preprocessor" in cfg.get("agent", {}):
            if "observation_preprocessor" not in cfg.get("agent", {}):
                logger.warning(
                    "The 'state_preprocessor' field in the configuration has been replaced by 'observation_preprocessor'. "
                    "If the 'state_preprocessor' definition is desired but the `observation_preprocessor` is not, "
                    "define the last one to None (null) to avoid the automatic replacement"
                )
                cfg["agent"]["observation_preprocessor"] = cfg["agent"]["state_preprocessor"]
                cfg["agent"]["observation_preprocessor_kwargs"] = cfg["agent"].get("state_preprocessor_kwargs")
                del cfg["agent"]["state_preprocessor"]
                if "state_preprocessor_kwargs" in cfg["agent"]:
                    del cfg["agent"]["state_preprocessor_kwargs"]
        # remove `shared_state_preprocessor` by using `state_preprocessor`
        if "shared_state_preprocessor" in cfg.get("agent", {}):
            logger.warning(
                "The 'shared_state_preprocessor' field in the configuration is deprecated. Use 'state_preprocessor' instead"
            )
            cfg["agent"]["state_preprocessor"] = cfg["agent"]["shared_state_preprocessor"]
            cfg["agent"]["state_preprocessor_kwargs"] = cfg["agent"].get("shared_state_preprocessor_kwargs")
            del cfg["agent"]["shared_state_preprocessor"]
            if "shared_state_preprocessor_kwargs" in cfg["agent"]:
                del cfg["agent"]["shared_state_preprocessor_kwargs"]
        # remove 'random_timesteps' and 'learning_starts' unsupported configuration from on-policy agents
        if cfg.get("agent", {}).get("class", "").lower() in [
            "a2c",
            "amp",
            "ppo",
            "rpo",
            "trpo",
            "haa2c",
            "happo",
            "hatrpo",
            "ippo",
            "mappo",
        ]:
            for name in ["random_timesteps", "learning_starts"]:
                if name in cfg["agent"]:
                    logger.warning(
                        f"The '{name}' field in the configuration is not supported by on-policy agents. "
                        "It will be ignored (remove it from the configuration to suppress this warning)"
                    )
                    del cfg["agent"][name]
        # replace `models.separate` by `models.shared`
        models_cfg = cfg.get("models") or {}
        if "separate" in models_cfg:
            if "shared" in models_cfg:
                raise ValueError(
                    "The 'models.separate' (deprecated) and 'models.shared' fields cannot be defined at the same time"
                )
            logger.warning(
                "The 'models.separate' field in the configuration is deprecated. Use 'models.shared' instead"
            )
            separate = models_cfg.pop("separate")
            models_cfg["shared"] = {} if separate else {"roles": [list(models_cfg)]}
        return cfg

    @staticmethod
    def _parse_shared_models(*, shared: Any, roles: list[str]) -> tuple[list[list[str]], list[str]]:
        """Parse and check the relations between models (``models.shared`` field).

        :param shared: Relations between models. Supported keys (both optional) are:

            - ``"roles"``: list of groups (pairs) of roles. Each agent has a single model instance for the group.
            - ``"agents"``: list of roles. For each role, all the agents have the same model instance.
        :param roles: Name of all the defined model roles.

        :return: Groups of roles (policy first, then in the order in which they are defined) that share the same instance,
            and roles whose instance is shared by all the agents.

        :raises ValueError: If the relations between models are not valid.
        """
        if shared is None:
            shared = {}
        if not isinstance(shared, dict):
            raise ValueError(
                f"The 'models.shared' field must be a mapping with keys 'roles' and/or 'agents' ({shared})"
            )
        unknown_keys = [key for key in shared if key not in ["roles", "agents"]]
        if unknown_keys:
            raise ValueError(
                f"The 'models.shared' field has unknown keys ({unknown_keys}). Use 'roles' and/or 'agents'"
            )
        # roles that share the same instance (within each agent)
        groups = shared.get("roles") or []
        if not isinstance(groups, (list, tuple)) or not all(isinstance(group, (list, tuple)) for group in groups):
            raise ValueError(f"The 'models.shared.roles' field must be a list of groups (lists) of roles ({groups})")
        grouped_roles = [role for group in groups for role in group]
        # roles whose instance is shared by all the agents
        agents_roles = shared.get("agents") or []
        if not isinstance(agents_roles, (list, tuple)):
            raise ValueError(f"The 'models.shared.agents' field must be a list of roles ({agents_roles})")
        # check roles
        undefined_roles = [role for role in [*grouped_roles, *agents_roles] if role not in roles]
        if undefined_roles:
            raise ValueError(
                f"The 'models.shared' field has roles ({undefined_roles}) not defined in 'models' ({roles})"
            )
        for group in groups:
            if len(group) != 2 or len(set(group)) != 2:
                raise ValueError(
                    "Runner currently only supports shared models made up of exactly two different roles, "
                    f"got {group}. Use 'models.shared.roles' to define which roles share the same model"
                )
            if len(set(group) & set(agents_roles)) == 1:
                raise ValueError(
                    f"The roles that share the same model ({group}) must be, all or none of them, "
                    f"in the 'models.shared.agents' field ({agents_roles})"
                )
        if len(set(grouped_roles)) != len(grouped_roles):
            raise ValueError(f"The 'models.shared.roles' field has roles in more than one group ({groups})")
        # sort the roles: shared models reuse the policy's forward pass for the other role, so the policy must be the first
        groups = [sorted(group, key=lambda role: (role != "policy", roles.index(role))) for group in groups]
        return groups, list(agents_roles)

    def _component(self, name: str) -> Type:
        """Get skrl component (e.g.: agent, trainer, etc..) from string identifier.

        :return: skrl component.
        """
        from skrl.agents.torch.a2c import A2C, A2C_CFG
        from skrl.agents.torch.amp import AMP, AMP_CFG
        from skrl.agents.torch.cem import CEM, CEM_CFG
        from skrl.agents.torch.ddpg import DDPG, DDPG_CFG
        from skrl.agents.torch.ddqn import DDQN, DDQN_CFG
        from skrl.agents.torch.dqn import DQN, DQN_CFG
        from skrl.agents.torch.ppo import PPO, PPO_CFG
        from skrl.agents.torch.rpo import RPO, RPO_CFG
        from skrl.agents.torch.sac import SAC, SAC_CFG
        from skrl.agents.torch.td3 import TD3, TD3_CFG
        from skrl.agents.torch.trpo import TRPO, TRPO_CFG
        from skrl.memories.torch import RandomMemory
        from skrl.multi_agents.torch.haa2c import HAA2C, HAA2C_CFG
        from skrl.multi_agents.torch.had3qn import HAD3QN, HAD3QN_CFG
        from skrl.multi_agents.torch.haddpg import HADDPG, HADDPG_CFG
        from skrl.multi_agents.torch.happo import HAPPO, HAPPO_CFG
        from skrl.multi_agents.torch.hasac import HASAC, HASAC_CFG
        from skrl.multi_agents.torch.hatd3 import HATD3, HATD3_CFG
        from skrl.multi_agents.torch.hatrpo import HATRPO, HATRPO_CFG
        from skrl.multi_agents.torch.ippo import IPPO, IPPO_CFG
        from skrl.multi_agents.torch.maddpg import MADDPG, MADDPG_CFG
        from skrl.multi_agents.torch.mappo import MAPPO, MAPPO_CFG
        from skrl.multi_agents.torch.matd3 import MATD3, MATD3_CFG
        from skrl.trainers.torch import SequentialTrainer, SequentialTrainerCfg
        from skrl.utils.model_instantiators.torch import (
            categorical_model,
            deterministic_model,
            gaussian_model,
            multicategorical_model,
            multivariate_gaussian_model,
            shared_model,
        )

        component = {
            # models
            "gaussianmixin": gaussian_model,
            "categoricalmixin": categorical_model,
            "multicategoricalmixin": multicategorical_model,
            "deterministicmixin": deterministic_model,
            "multivariategaussianmixin": multivariate_gaussian_model,
            "shared": shared_model,
            # memories
            "randommemory": RandomMemory,
            # agents
            "a2c": A2C,
            "a2c_cfg": A2C_CFG,
            "amp": AMP,
            "amp_cfg": AMP_CFG,
            "cem": CEM,
            "cem_cfg": CEM_CFG,
            "ddpg": DDPG,
            "ddpg_cfg": DDPG_CFG,
            "ddqn": DDQN,
            "ddqn_cfg": DDQN_CFG,
            "dqn": DQN,
            "dqn_cfg": DQN_CFG,
            "ppo": PPO,
            "ppo_cfg": PPO_CFG,
            "rpo": RPO,
            "rpo_cfg": RPO_CFG,
            "sac": SAC,
            "sac_cfg": SAC_CFG,
            "td3": TD3,
            "td3_cfg": TD3_CFG,
            "trpo": TRPO,
            "trpo_cfg": TRPO_CFG,
            # multi-agents
            "haa2c": HAA2C,
            "haa2c_cfg": HAA2C_CFG,
            "had3qn": HAD3QN,
            "had3qn_cfg": HAD3QN_CFG,
            "haddpg": HADDPG,
            "haddpg_cfg": HADDPG_CFG,
            "happo": HAPPO,
            "happo_cfg": HAPPO_CFG,
            "hasac": HASAC,
            "hasac_cfg": HASAC_CFG,
            "hatd3": HATD3,
            "hatd3_cfg": HATD3_CFG,
            "hatrpo": HATRPO,
            "hatrpo_cfg": HATRPO_CFG,
            "ippo": IPPO,
            "ippo_cfg": IPPO_CFG,
            "maddpg": MADDPG,
            "maddpg_cfg": MADDPG_CFG,
            "mappo": MAPPO,
            "mappo_cfg": MAPPO_CFG,
            "matd3": MATD3,
            "matd3_cfg": MATD3_CFG,
            # trainers
            "sequentialtrainer": SequentialTrainer,
            "sequentialtrainer_cfg": SequentialTrainerCfg,
        }.get(name.lower())

        if component is None:
            raise ValueError(f"Component '{name}' is not supported in the runner cfg")
        return component

    def _process_cfg(self, cfg: dict) -> dict:
        """Convert simple types to skrl classes/components.

        :param cfg: A configuration dictionary.

        :return: Updated dictionary.
        """
        _direct_eval = [
            "learning_rate_scheduler",
            "observation_preprocessor",
            "state_preprocessor",
            "value_preprocessor",
            "amp_observation_preprocessor",
            "exploration_noise",
            "smooth_regularization_noise",
        ]

        def update_dict(d):
            for key, value in d.items():
                if isinstance(value, dict):
                    update_dict(value)
                else:
                    if key in _direct_eval:
                        if isinstance(value, str):
                            d[key] = eval(value)
                    elif key.endswith("_kwargs"):
                        d[key] = value if value is not None else {}
            return d

        cfg = update_dict(copy.deepcopy(cfg))
        if "class" in cfg:
            del cfg["class"]

        # materialize exploration scheduler
        if "exploration_scheduler" in cfg:
            cfg["exploration_scheduler"] = eval(f"lambda timestep, timesteps: {cfg['exploration_scheduler']}")
        # materialize rewards shaper
        if "rewards_shaper_scale" in cfg:
            scale = cfg["rewards_shaper_scale"]
            if scale is not None and scale != 1.0:
                cfg["rewards_shaper"] = lambda rewards, *args, **kwargs: rewards * scale
            del cfg["rewards_shaper_scale"]

        return cfg

    def _generate_models(self, env: Wrapper | MultiAgentEnvWrapper, cfg: dict[str, Any]) -> dict[str, dict[str, Model]]:
        """Generate model instances according to the environment specification and the given config.

        :param env: Wrapped environment.
        :param cfg: A configuration dictionary.

        :return: Model instances.
        """
        multi_agent = isinstance(env, MultiAgentEnvWrapper)
        device = env.device
        possible_agents = env.possible_agents if multi_agent else ["agent"]
        observation_spaces = env.observation_spaces if multi_agent else {"agent": env.observation_space}
        state_spaces = env.state_spaces if multi_agent else {"agent": env.state_space}
        action_spaces = env.action_spaces if multi_agent else {"agent": env.action_space}

        agent_class = cfg.get("agent", {}).get("class")
        if not agent_class:
            raise ValueError(f"The 'agent.class' field is not defined in the specified configuration")
        agent_class = agent_class.lower()

        # get the action space of the centralized critics: joint action space of all the agents
        # (algorithms with centralized critics that take, or output a value for, the joint action must be listed here)
        joint_action_space = None
        if agent_class in ["haddpg", "hasac", "hatd3", "maddpg", "matd3"]:
            joint_action_space = compute_joint_space(
                [action_spaces[uid] for uid in possible_agents], mode="concatenate"
            )
        elif agent_class in ["had3qn"]:
            joint_action_space = compute_joint_space([action_spaces[uid] for uid in possible_agents], mode="product")
        centralized_roles = []
        if joint_action_space is not None:
            centralized_roles = ["critic", "critic_1", "critic_2"]
            centralized_roles += [f"target_{role}" for role in centralized_roles]

        models_cfg = cfg.get("models")
        if not models_cfg:
            raise ValueError("The 'models' field is not defined in the specified configuration")
        # get relations between models and remove 'shared' key
        shared = models_cfg.pop("shared", None)
        groups, agents_roles = self._parse_shared_models(shared=shared, roles=list(models_cfg))
        for group in groups:
            if len({role in centralized_roles for role in group}) > 1:
                raise ValueError(
                    f"Roles {group} cannot share the same model since only some of them use the joint action space"
                )
        # check the spaces used by the models shared by all the agents (they are built with the first agent's spaces)
        for role in agents_roles:
            for token, spaces in {
                "OBSERVATION": observation_spaces,
                "STATE": state_spaces,
                "ACTION": {} if role in centralized_roles else action_spaces,
            }.items():
                if token in str(models_cfg[role]) and any(
                    space != spaces[possible_agents[0]] for space in spaces.values()
                ):
                    raise ValueError(
                        f"The '{role}' model cannot be shared by all the agents since it uses their "
                        f"{token.lower()} spaces, which are not equal ({spaces})"
                    )

        # instantiate models
        models = {}
        for agent_id in possible_agents:
            models[agent_id] = {}
            for role in models_cfg:
                # model already instantiated along with another role
                if role in models[agent_id]:
                    continue
                # model shared by all the agents: use the first agent's instance
                if role in agents_roles and agent_id != possible_agents[0]:
                    models[agent_id][role] = models[possible_agents[0]][role]
                    continue
                group = next((group for group in groups if role in group), [role])
                # get specific spaces according to agent/model cfg
                observation_space = observation_spaces[agent_id]
                if agent_class == "amp" and role == "discriminator":
                    try:
                        observation_space = env.amp_observation_space
                    except Exception as e:
                        logger.warning(
                            "Unable to get AMP space via 'env.amp_observation_space'. Using 'env.observation_space' instead"
                        )
                action_space = action_spaces[agent_id]
                if role in centralized_roles:
                    action_space = joint_action_space
                # get instantiator functions and parameters (without the 'class' key)
                structure = []
                parameters = []
                for group_role in group:
                    model_class = models_cfg[group_role].get("class")
                    if not model_class:
                        raise ValueError(
                            f"The 'models.{group_role}.class' field is not defined in the specified configuration"
                        )
                    structure.append(model_class)
                    parameters.append(self._process_cfg(models_cfg[group_role]))
                # - non-shared model
                if len(group) == 1:
                    model_class = self._component(structure[0])
                    model_kwargs = parameters[0]
                # - shared model (roles)
                else:
                    if len({model_class.lower() for model_class in structure}) != len(structure):
                        raise ValueError(
                            f"Roles {group} cannot share the same model since they have the same class ({structure[0]})"
                        )
                    model_class = self._component("Shared")
                    model_kwargs = {
                        "structure": structure,
                        "roles": group,
                        "parameters": parameters,
                        # the output of the shared layers must not be reused between agents
                        "single_forward_pass": role not in agents_roles,
                    }
                # print model source
                if self._verbose:
                    source = model_class(
                        observation_space=observation_space,
                        state_space=state_spaces[agent_id],
                        action_space=action_space,
                        device=device,
                        **model_kwargs,
                        return_source=True,
                    )
                    print("==================================================")
                    print(f"Model (role): {role}" if len(group) == 1 else f"Shared model (roles): {group}")
                    print("==================================================\n")
                    print(source)
                    print("--------------------------------------------------")
                # instantiate model
                model = model_class(
                    observation_space=observation_space,
                    state_space=state_spaces[agent_id],
                    action_space=action_space,
                    device=device,
                    **model_kwargs,
                )
                for group_role in group:
                    models[agent_id][group_role] = model

        # initialize lazy modules' parameters
        for agent_id in possible_agents:
            for role, model in models[agent_id].items():
                model.init_state_dict(role=role)

        return models

    def _generate_agent(
        self,
        env: Wrapper | MultiAgentEnvWrapper,
        cfg: dict[str, Any],
        models: dict[str, dict[str, Model]],
    ) -> Agent:
        """Generate agent instance according to the environment specification and the given config and models.

        :param env: Wrapped environment.
        :param cfg: A configuration dictionary.
        :param models: Agent's model instances.

        :return: Agent instances.
        """
        multi_agent = isinstance(env, MultiAgentEnvWrapper)
        device = env.device
        num_envs = env.num_envs
        possible_agents = env.possible_agents if multi_agent else ["agent"]
        observation_spaces = env.observation_spaces if multi_agent else {"agent": env.observation_space}
        state_spaces = env.state_spaces if multi_agent else {"agent": env.state_space}
        action_spaces = env.action_spaces if multi_agent else {"agent": env.action_space}

        # get agent class
        if "agent" not in cfg:
            raise ValueError(f"The 'agent' field is not defined in the specified configuration")
        if "class" not in cfg["agent"]:
            raise ValueError(f"The 'agent.class' field is not defined in the specified configuration")
        agent_class = cfg["agent"]["class"].lower()

        # get memory class
        if "memory" not in cfg:
            raise ValueError(f"The 'memory' field is not defined in the specified configuration")
        if "class" not in cfg["memory"]:
            raise ValueError(f"The 'memory.class' field is not defined in the specified configuration")
        memory_class = self._component(cfg["memory"]["class"])
        # instantiate memory
        if cfg["memory"]["memory_size"] < 0:
            cfg["memory"]["memory_size"] = cfg["agent"]["rollouts"]  # memory_size is the agent's number of rollouts
        memories = {
            agent_id: memory_class(num_envs=num_envs, device=device, **self._process_cfg(cfg["memory"]))
            for agent_id in possible_agents
        }

        # single-agent configuration and instantiation
        if agent_class in ["amp"]:
            agent_id = possible_agents[0]
            try:
                amp_observation_space = env.amp_observation_space
            except Exception as e:
                logger.warning(
                    "Unable to get AMP space via 'env.amp_observation_space'. Using 'env.observation_space' instead"
                )
                amp_observation_space = observation_spaces[agent_id]
            agent_cfg = dataclasses.asdict(self._component(f"{agent_class}_CFG")(**self._process_cfg(cfg["agent"])))
            agent_cfg.get("observation_preprocessor_kwargs", {}).update(
                {"size": observation_spaces[agent_id], "device": device}
            )
            agent_cfg.get("state_preprocessor_kwargs", {}).update({"size": state_spaces[agent_id], "device": device})
            agent_cfg.get("value_preprocessor_kwargs", {}).update({"size": 1, "device": device})
            agent_cfg.get("amp_observation_preprocessor_kwargs", {}).update(
                {"size": amp_observation_space, "device": device}
            )

            motion_dataset = None
            if "motion_dataset" in cfg:
                if "class" not in cfg["motion_dataset"]:
                    raise ValueError(f"The 'motion_dataset.class' field is not defined in the specified configuration")
                motion_dataset_class = self._component(cfg["motion_dataset"]["class"])
                motion_dataset = motion_dataset_class(device=device, **self._process_cfg(cfg["motion_dataset"]))
            reply_buffer = None
            if "reply_buffer" in cfg:
                if "class" not in cfg["reply_buffer"]:
                    raise ValueError(f"The 'reply_buffer.class' field is not defined in the specified configuration")
                reply_buffer_class = self._component(cfg["reply_buffer"]["class"])
                reply_buffer = reply_buffer_class(device=device, **self._process_cfg(cfg["reply_buffer"]))

            agent_kwargs = {
                "models": models[agent_id],
                "memory": memories[agent_id],
                "observation_space": observation_spaces[agent_id],
                "state_space": state_spaces[agent_id],
                "action_space": action_spaces[agent_id],
                "amp_observation_space": amp_observation_space,
                "motion_dataset": motion_dataset,
                "reply_buffer": reply_buffer,
                "collect_reference_motions": lambda num_samples: env.collect_reference_motions(num_samples),
            }
        elif agent_class in ["a2c", "cem", "ddpg", "ddqn", "dqn", "ppo", "rpo", "sac", "td3", "trpo"]:
            agent_id = possible_agents[0]
            agent_cfg = dataclasses.asdict(self._component(f"{agent_class}_CFG")(**self._process_cfg(cfg["agent"])))
            agent_cfg.get("observation_preprocessor_kwargs", {}).update(
                {"size": observation_spaces[agent_id], "device": device}
            )
            agent_cfg.get("state_preprocessor_kwargs", {}).update({"size": state_spaces[agent_id], "device": device})
            agent_cfg.get("value_preprocessor_kwargs", {}).update({"size": 1, "device": device})
            agent_cfg.get("exploration_noise_kwargs", {}).update({"device": device})
            agent_cfg.get("smooth_regularization_noise_kwargs", {}).update({"device": device})
            agent_kwargs = {
                "models": models[agent_id],
                "memory": memories[agent_id],
                "observation_space": observation_spaces[agent_id],
                "state_space": state_spaces[agent_id],
                "action_space": action_spaces[agent_id],
            }
        # multi-agent configuration and instantiation
        elif agent_class in [
            "haa2c",
            "had3qn",
            "haddpg",
            "happo",
            "hasac",
            "hatd3",
            "hatrpo",
            "ippo",
            "maddpg",
            "mappo",
            "matd3",
        ]:
            agent_cfg = self._component(f"{agent_class}_CFG")(**self._process_cfg(cfg["agent"]))
            # expand the configuration to update the keyword arguments of each agent
            agent_cfg.expand(possible_agents=possible_agents)
            agent_cfg = dataclasses.asdict(agent_cfg)
            for agent_id in possible_agents:
                for name, kwargs in {
                    "observation_preprocessor_kwargs": {"size": observation_spaces[agent_id], "device": device},
                    "state_preprocessor_kwargs": {"size": state_spaces[agent_id], "device": device},
                    "value_preprocessor_kwargs": {"size": 1, "device": device},
                    "exploration_noise_kwargs": {"device": device},
                    "smooth_regularization_noise_kwargs": {"device": device},
                }.items():
                    if name in agent_cfg:
                        agent_cfg[name][agent_id] = {**(agent_cfg[name][agent_id] or {}), **kwargs}
            agent_kwargs = {
                "models": models,
                "memories": memories,
                "observation_spaces": observation_spaces,
                "state_spaces": state_spaces,
                "action_spaces": action_spaces,
                "possible_agents": possible_agents,
            }
        else:
            raise ValueError(f"Agent class '{agent_class}' is not supported in the runner cfg")
        return self._component(agent_class)(cfg=agent_cfg, device=device, **agent_kwargs)

    def _generate_trainer(self, env: Wrapper | MultiAgentEnvWrapper, cfg: dict[str, Any], agent: Agent) -> Trainer:
        """Generate trainer instance according to the environment specification and the given config and agent.

        :param env: Wrapped environment.
        :param cfg: A configuration dictionary.
        :param agent: Agent's model instances.

        :return: Trainer instances.
        """
        # get trainer class
        if "trainer" not in cfg:
            raise ValueError(f"The 'trainer' field is not defined in the specified configuration")
        if "class" not in cfg["trainer"]:
            raise ValueError(f"The 'trainer.class' field is not defined in the specified configuration")
        trainer_class = cfg["trainer"]["class"].lower()
        # instantiate trainer
        trainer_cfg = self._component(f"{trainer_class}_CFG")(**self._process_cfg(cfg["trainer"]))
        return self._component(trainer_class)(env=env, agents=agent, cfg=trainer_cfg)

    def run(self, mode: Literal["train", "eval"] = "train") -> None:
        """Run the training/evaluation.

        :param mode: Running mode: ``"train"`` for training or ``"eval"`` for evaluation.

        :raises ValueError: The specified running mode is not valid.
        """
        if mode == "train":
            self._trainer.train()
        elif mode == "eval":
            self._trainer.eval()
        else:
            raise ValueError(f"Unknown running mode: {mode}")

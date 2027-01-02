:tocdepth: 4

Runner
======

Utility that configures and instantiates skrl's components to run training/evaluation workflows in a few lines of code.

|br| |hr|

Usage
-----

.. hint::

    The ``Runner`` classes encapsulates, and greatly simplifies, the definitions and instantiations
    needed to execute RL tasks. However, such simplification hides and makes difficult the modification
    and readability of the code (models, agents, etc.).

    For more control and readability over the RL system setup refer to the :doc:`Examples <../../intro/examples>`
    section's training scripts (**recommended!**).

|

.. tabs::

    .. group-tab:: |_4| |pytorch| |_4|

        .. tabs::

            .. group-tab:: Python code

                .. literalinclude:: ../../snippets/runner.txt
                    :language: python
                    :start-after: [start-runner-train-torch]
                    :end-before: [end-runner-train-torch]

            .. group-tab:: Example .yaml file (PPO)

                .. literalinclude:: ../../snippets/runner.txt
                    :language: yaml
                    :start-after: [start-cfg-yaml]
                    :end-before: [end-cfg-yaml]

            .. group-tab:: Example .yaml file (MADDPG)

                .. literalinclude:: ../../snippets/runner.txt
                    :language: yaml
                    :start-after: [start-cfg-multi-agent-yaml]
                    :end-before: [end-cfg-multi-agent-yaml]

    .. group-tab:: |_4| |jax| |_4|

        .. tabs::

            .. group-tab:: Python code

                .. literalinclude:: ../../snippets/runner.txt
                    :language: python
                    :start-after: [start-runner-train-jax]
                    :end-before: [end-runner-train-jax]

            .. group-tab:: Example .yaml file (PPO)

                .. literalinclude:: ../../snippets/runner.txt
                    :language: yaml
                    :start-after: [start-cfg-yaml]
                    :end-before: [end-cfg-yaml]

            .. group-tab:: Example .yaml file (MADDPG)

                .. literalinclude:: ../../snippets/runner.txt
                    :language: yaml
                    :start-after: [start-cfg-multi-agent-yaml]
                    :end-before: [end-cfg-multi-agent-yaml]

    .. group-tab:: |_4| |warp| |_4|

        .. tabs::

            .. group-tab:: Python code

                .. literalinclude:: ../../snippets/runner.txt
                    :language: python
                    :start-after: [start-runner-train-warp]
                    :end-before: [end-runner-train-warp]

            .. group-tab:: Example .yaml file (PPO)

                .. literalinclude:: ../../snippets/runner.txt
                    :language: yaml
                    :start-after: [start-cfg-yaml]
                    :end-before: [end-cfg-yaml]

|

Relations between models
^^^^^^^^^^^^^^^^^^^^^^^^

By default, each agent has its own model for each role (e.g.: policy, value, critic). The optional :literal:`shared`
field of the :literal:`models` configuration defines which ones share the same model instance:

.. literalinclude:: ../../snippets/runner.txt
    :language: yaml
    :start-after: [start-cfg-shared-yaml]
    :end-before: [end-cfg-shared-yaml]

* :literal:`roles`: groups of exactly two roles that share the same model within each agent. The roles
  must have different classes (e.g.: :literal:`GaussianMixin` and :literal:`DeterministicMixin`). The network of the
  policy is used (or, for groups without a policy, the network of the role that is defined first).
* :literal:`agents`: roles whose model is shared by all the agents. The model is built with the spaces of the first
  agent, except for the centralized critics, which are always built with the joint action space of all the agents.
  An error is raised if the spaces referenced in the roles' configuration are not the same for all the agents.
  The roles that share the same model must be, all or none of them, listed.

Both fields are optional. The relations supported by each algorithm are described in its documentation. The main
restrictions are:

* IPPO and MAPPO support sharing the policy and value models, both between them and by all the agents.
* HAA2C, HAD3QN, HADDPG, HAPPO, HASAC, HATD3, HATRPO, MADDPG and MATD3 require a policy (or Q-network), and its target
  if any, per agent. These models cannot be shared with other roles.
* The critics and target critics must be, all or none of them, shared by all the agents.
  HAD3QN requires them to be shared.

.. note::

    The configuration is the same for all the frameworks, but not all the features are available in each of them:

    * JAX: roles that share the same model are not supported. Separate models are used instead (with a warning).
    * Warp: no multi-agent is implemented yet.

.. note::

    The :literal:`separate` field is deprecated: :literal:`separate: True` is equivalent to not defining
    :literal:`shared`, and :literal:`separate: False` is equivalent to a single group with the two defined roles
    (except in JAX, where separate models are used for any number of roles).

|

API
---

|

PyTorch
^^^^^^^

.. automodule:: skrl.utils.runner.torch
.. autosummary::
    :nosignatures:

    Runner

.. autoclass:: skrl.utils.runner.torch.Runner
    :undoc-members:
    :show-inheritance:
    :inherited-members:
    :members:

|

JAX
^^^

.. automodule:: skrl.utils.runner.jax
.. autosummary::
    :nosignatures:

    Runner

.. autoclass:: skrl.utils.runner.jax.Runner
    :undoc-members:
    :show-inheritance:
    :inherited-members:
    :members:

|

Warp
^^^^

.. automodule:: skrl.utils.runner.warp
.. autosummary::
    :nosignatures:

    Runner

.. autoclass:: skrl.utils.runner.warp.Runner
    :undoc-members:
    :show-inheritance:
    :inherited-members:
    :members:

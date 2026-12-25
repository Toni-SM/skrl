:tocdepth: 4

Multi-Agent Proximal Policy Optimization (MAPPO)
================================================

MAPPO is a **model-free**, **stochastic** **on-policy** **policy gradient** CTDE (centralized training,
decentralized execution) **multi-agent** algorithm that uses a centralized value function to estimate a single value
that is used to guide the policy updates of all agents, improving coordination and cooperation between them.

**Paper:** `The Surprising Effectiveness of PPO in Cooperative, Multi-Agent Games <https://arxiv.org/abs/2103.01955>`_.

|br| |hr|

Algorithm
---------

| For each iteration do:
|     For each agent do:
|         :math:`\bullet \;` Collect, in a rollout memory, a set of states :math:`s`, actions :math:`a`, rewards :math:`r`, terminated :math:`d_{_{end}}`, truncated :math:`d_{_{timeout}}`, log probabilities :math:`logp` and values :math:`V` on policy using :math:`\pi_\theta` and :math:`V_\phi`
|         :math:`\bullet \;` Estimate returns :math:`R` and advantages :math:`A` using Generalized Advantage Estimation (GAE(:math:`\lambda`)) from the collected data [:math:`r, d_{_{end}} \lor d_{_{timeout}}, V`]
|         :math:`\bullet \;` Compute the entropy loss :math:`{L}_{entropy}`
|         :math:`\bullet \;` Compute the clipped surrogate objective (policy loss) with :math:`ratio` as the probability ratio between the action under the current policy and the action under the previous policy: :math:`L^{clip}_{\pi_\theta} = \mathbb{E}[\min(A \; ratio, A \; \text{clip}(ratio, 1-c, 1+c))]`
|         :math:`\bullet \;` Compute the value loss :math:`L_{V_\phi}` as the mean squared error (MSE) between the predicted values :math:`V_{_{predicted}}` and the estimated returns :math:`R`
|         :math:`\bullet \;` Optimize the total loss :math:`L = L^{clip}_{\pi_\theta} - c_1 \, L_{V_\phi} + c_2 \, {L}_{entropy}`

|

Algorithm implementation
^^^^^^^^^^^^^^^^^^^^^^^^

| Main notation/symbols:
|   - policy function approximator (:math:`\pi_\theta`), value function approximator (:math:`V_\phi`)
|   - states (:math:`s`), actions (:math:`a`), rewards (:math:`r`), next states (:math:`s'`), terminated (:math:`d_{_{end}}`), truncated (:math:`d_{_{timeout}}`)
|   - shared states (:math:`s_{_{shared}}`), shared next states (:math:`s'_{_{shared}}`)
|   - values (:math:`V`), advantages (:math:`A`), returns (:math:`R`)
|   - log probabilities (:math:`logp`)
|   - loss (:math:`L`)

|

Learning algorithm
""""""""""""""""""

|
| :literal:`compute_gae(...)`
| :blue:`def` :math:`\;f_{GAE} (r, d, V, V_{_{last}}') \;\rightarrow\; R, A:`
|     :math:`adv \leftarrow 0`
|     :math:`A \leftarrow \text{zeros}(r)`
|     :green:`# advantages computation`
|     **FOR** each reverse iteration :math:`i` up to the number of rows in :math:`r` **DO**
|         **IF** :math:`i` is not the last row of :math:`r` **THEN**
|             :math:`V_i' = V_{i+1}`
|         **ELSE**
|             :math:`V_i' \leftarrow V_{_{last}}'`
|         :math:`adv \leftarrow r_i - V_i \, +` :guilabel:`discount_factor` :math:`\neg d_i \; (V_i' \, +` :guilabel:`lambda` :math:`adv)`
|         :math:`A_i \leftarrow adv`
|     :green:`# returns computation`
|     :math:`R \leftarrow A + V`
|     :green:`# normalize advantages`
|     :math:`A \leftarrow \dfrac{A - \bar{A}}{A_\sigma + 10^{-8}}`

|
| :literal:`_update(...)`
| **FOR** each agent **DO**
|     :green:`# compute returns and advantages`
|     :math:`V_{_{last}}' \leftarrow V_\phi(s'_{_{shared}})`
|     :math:`R, A \leftarrow f_{GAE}(r, d_{_{end}} \lor d_{_{timeout}}, V, V_{_{last}}')`
|     :green:`# sample mini-batches from memory`
|     [[:math:`s, a, logp, V, R, A`]] :math:`\leftarrow` states, actions, log_prob, values, returns, advantages
|     :green:`# learning epochs`
|     **FOR** each learning epoch up to :guilabel:`learning_epochs` **DO**
|         :green:`# mini-batches loop`
|         **FOR** each mini-batch [:math:`s, a, logp, V, R, A`] up to :guilabel:`mini_batches` **DO**
|             :math:`logp' \leftarrow \pi_\theta(s, a)`
|             :green:`# compute approximate KL divergence`
|             :math:`ratio \leftarrow logp' - logp`
|             :math:`KL_{_{divergence}} \leftarrow \frac{1}{N} \sum_{i=1}^N ((e^{ratio} - 1) - ratio)`
|             :green:`# early stopping with KL divergence`
|             **IF** :math:`KL_{_{divergence}} >` :guilabel:`kl_threshold` **THEN**
|                 **BREAK LOOP**
|             :green:`# compute entropy loss`
|             **IF** entropy computation is enabled **THEN**
|                 :math:`{L}_{entropy} \leftarrow \, -` :guilabel:`entropy_loss_scale` :math:`\frac{1}{N} \sum_{i=1}^N \pi_{\theta_{entropy}}`
|             **ELSE**
|                 :math:`{L}_{entropy} \leftarrow 0`
|             :green:`# compute policy loss`
|             :math:`ratio \leftarrow e^{logp' - logp}`
|             :math:`L_{_{surrogate}} \leftarrow A \; ratio`
|             :math:`L_{_{clipped\,surrogate}} \leftarrow A \; \text{clip}(ratio, 1 - c, 1 + c) \qquad` with :math:`c` as :guilabel:`ratio_clip`
|             :math:`L^{clip}_{\pi_\theta} \leftarrow - \frac{1}{N} \sum_{i=1}^N \min(L_{_{surrogate}}, L_{_{clipped\,surrogate}})`
|             :green:`# compute value loss`
|             :math:`V_{_{predicted}} \leftarrow V_\phi(s_{_{shared}})`
|             **IF** :guilabel:`value_clip` :math:`> 0` **THEN**
|                 :math:`V_{_{predicted}} \leftarrow V + \text{clip}(V_{_{predicted}} - V, -c, c) \qquad` with :math:`c` as :guilabel:`value_clip`
|             **IF** :guilabel:`value_loss_type` is ``"huber"`` **THEN**
|                 :math:`L_{V_\phi} \leftarrow` :guilabel:`value_loss_scale` :math:`\frac{1}{N} \sum_{i=1}^N \text{Huber}_\delta(R - V_{_{predicted}}) \qquad` with :math:`\delta` as :guilabel:`huber_delta`
|             **ELSE**
|                 :math:`L_{V_\phi} \leftarrow` :guilabel:`value_loss_scale` :math:`\frac{1}{N} \sum_{i=1}^N (R - V_{_{predicted}})^2`
|             :green:`# optimization step`
|             reset :math:`\text{optimizer}_{\theta, \phi}`
|             :math:`\nabla_{\theta, \, \phi} (L^{clip}_{\pi_\theta} + {L}_{entropy} + L_{V_\phi})`
|             :math:`\text{clip}(\lVert \nabla_{\theta, \, \phi} \rVert)` with :guilabel:`grad_norm_clip`
|             step :math:`\text{optimizer}_{\theta, \phi}`
|         :green:`# update learning rate`
|         **IF** there is a :guilabel:`learning_rate_scheduler` **THEN**
|             step :math:`\text{scheduler}_{\theta, \phi} (\text{optimizer}_{\theta, \phi})`

|

Usage
-----

.. tabs::

    .. tab:: Standard implementation

        .. tabs::

            .. group-tab:: |_4| |pytorch| |_4|

                .. literalinclude:: ../../snippets/multi_agents_basic_usage.py
                    :language: python
                    :emphasize-lines: 2
                    :start-after: [start-mappo-torch]
                    :end-before: [end-mappo-torch]

            .. group-tab:: |_4| |jax| |_4|

                .. literalinclude:: ../../snippets/multi_agents_basic_usage.py
                    :language: python
                    :emphasize-lines: 2
                    :start-after: [start-mappo-jax]
                    :end-before: [end-mappo-jax]

|

Configuration and hyperparameters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
    :header-rows: 1

    * - Dataclass
      - .. centered:: |_4| |pytorch| |_4|
      - .. centered:: |_4| |jax| |_4|
      - .. centered:: |_4| |warp| |_4|
    * - ``MAPPO_CFG``
      - :py:class:`~skrl.multi_agents.torch.mappo.MAPPO_CFG`
      - :py:class:`~skrl.multi_agents.jax.mappo.MAPPO_CFG`
      -

|

Spaces
^^^^^^

The implementation supports the following `Gymnasium spaces <https://gymnasium.farama.org/api/spaces>`_:

.. list-table::
    :header-rows: 1

    * - Gymnasium spaces
      - .. centered:: Observation
      - .. centered:: Action
    * - Discrete
      - .. centered:: :math:`\square`
      - .. centered:: :math:`\blacksquare`
    * - MultiDiscrete
      - .. centered:: :math:`\square`
      - .. centered:: :math:`\blacksquare`
    * - Box
      - .. centered:: :math:`\blacksquare`
      - .. centered:: :math:`\blacksquare`
    * - Dict
      - .. centered:: :math:`\blacksquare`
      - .. centered:: :math:`\square`

|

Models
^^^^^^

The implementation uses 1 stochastic (discrete or continuous) and 1 deterministic function approximator.
These function approximators (models) must be collected in a dictionary and passed to the constructor of the class
under the argument :literal:`models`.

.. list-table::
    :header-rows: 1

    * - Notation
      - Concept
      - Key
      - Input shape
      - Output shape
      - Type
    * - :math:`\pi_\theta(s)`
      - Policy
      - :literal:`"policy"`
      - observation
      - action
      - :ref:`Categorical <models_categorical>` /
        |br| :ref:`Multi-Categorical <models_multicategorical>` /
        |br| :ref:`Gaussian <models_gaussian>` /
        |br| :ref:`MultivariateGaussian <models_multivariate_gaussian>`
    * - :math:`V_\phi(s)`
      - Value
      - :literal:`"value"`
      - observation
      - 1
      - :ref:`Deterministic <models_deterministic>`

.. note::

    In the PyTorch implementation, the policy and the value model can each be specific to each agent
    or be shared by all the agents (the model is shared if the same instance is passed for every agent):

    * **Shared policy** (parameter sharing): the policy is updated on the mini-batches of all the agents pooled together.
      The agents' observation and action spaces, as well as the policy-related configuration (e.g.: ratio clip,
      policy learning rate, observation preprocessor), must be the same for all the agents.
      The agents can only behave differently according to their observations. If they need to take different roles
      under the same observation, include an agent identifier in it.
    * **Shared value**: the value model is trained once per update on the team reward (the mean of the agents' rewards),
      and the agents' episodes end when each agent has either terminated or truncated. It is intended for cooperative
      tasks in which all the agents have the same state. The value-related configuration (e.g.: discount factor,
      GAE lambda, value learning rate, value preprocessor) must be the same for all the agents.

    If any of the models is shared:

    * The policies and the values are updated separately (first the policies), each one with its own optimizer, learning
      rate, learning rate scheduler and gradient clipping. Otherwise, the policy and value of each agent are updated
      jointly, with a single optimizer that uses the policy's learning rate and learning rate scheduler.
    * The state spaces, state preprocessor, number of learning epochs and mini-batches, and gradient clipping
      must be the same for all the agents.
    * The policy and value of an agent must be different models.

    A model shared by only some of the agents raises a ``ValueError``.

|

Features
^^^^^^^^

Support for advanced features is described in the following table:

.. list-table::
    :header-rows: 1

    * - Feature
      - Support and remarks
      - .. centered:: |_4| |pytorch| |_4|
      - .. centered:: |_4| |jax| |_4|
      - .. centered:: |_4| |warp| |_4|
    * - Shared model
      - for Policy and Value
      - .. centered:: :math:`\blacksquare`
      - .. centered:: :math:`\square`
      - .. centered:: :math:`\square`
    * - Shared model between agents
      - Policy and/or Value shared by all the agents
      - .. centered:: :math:`\blacksquare`
      - .. centered:: :math:`\square`
      - .. centered:: :math:`\square`
    * - RNN support
      - \-
      - .. centered:: :math:`\square`
      - .. centered:: :math:`\square`
      - .. centered:: :math:`\square`
    * - Mixed precision
      - Automatic mixed precision
      - .. centered:: :math:`\blacksquare`
      - .. centered:: :math:`\square`
      - .. centered:: :math:`\square`
    * - Distributed
      - Single Program Multi Data (SPMD) multi-GPU
      - .. centered:: :math:`\blacksquare`
      - .. centered:: :math:`\square`
      - .. centered:: :math:`\square`

|

API
---

|

PyTorch
^^^^^^^

.. automodule:: skrl.multi_agents.torch.mappo
.. autosummary::
    :nosignatures:

    MAPPO_CFG
    MAPPO

.. autoclass:: skrl.multi_agents.torch.mappo.MAPPO_CFG
    :undoc-members:
    :show-inheritance:
    :inherited-members:
    :members:

.. autoclass:: skrl.multi_agents.torch.mappo.MAPPO
    :undoc-members:
    :show-inheritance:
    :inherited-members:
    :members:

|

JAX
^^^

.. automodule:: skrl.multi_agents.jax.mappo
.. autosummary::
    :nosignatures:

    MAPPO_CFG
    MAPPO

.. autoclass:: skrl.multi_agents.jax.mappo.MAPPO_CFG
    :undoc-members:
    :show-inheritance:
    :inherited-members:
    :members:

.. autoclass:: skrl.multi_agents.jax.mappo.MAPPO
    :undoc-members:
    :show-inheritance:
    :inherited-members:
    :members:

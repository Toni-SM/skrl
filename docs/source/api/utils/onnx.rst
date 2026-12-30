:tocdepth: 4

ONNX
====

Utilities for working with `ONNX <https://onnx.ai/>`_ (Open Neural Network Exchange) files.

|br| |hr|

ONNX exporter
-------------

Utility for exporting trained models (e.g. policies, values, critics), together with their preprocessors,
to ONNX files for deployment.

The exported file maps a batch of flattened observations to actions (``actions``) for policies, or to values
(``values``) for any other role. If the model defines a state space, the states are a second (required) input,
even if the model does not use them. The taken actions (``taken_actions``) are also an input if they are specified
among the example inputs, as the critics of DDPG, TD3 and SAC require.

For recurrent models (RNN, LSTM, GRU), the exported file does not store the RNN states. They are additional inputs
(``rnn_0_in``, ``rnn_1_in``, ...) and outputs (``rnn_0_out``, ``rnn_1_out``, ...) with shape
``(number of layers, batch size, number of features)``. The output states must be used as input in the next step,
and set to zero when an episode starts.

.. note::

    By default, the exported actions are the ones applied by the trainers during evaluation: the mean actions
    for Gaussian and multivariate Gaussian policies, and the network output for deterministic policies
    (clipped according to the model's configuration).

    Categorical and multi-categorical policies can only be exported with the ``stochastic_evaluation`` argument enabled.
    Deterministic models with discrete action spaces (e.g. the Q-networks of DQN and DDQN) can only be exported
    with a role other than the policy one (e.g. ``role="q_network"``). Their outputs are the values of each action.

.. note::

    The exported values are the output of the model. If the agent uses a value preprocessor, they are not scaled back
    to their original representation.

.. note::

    Any operation performed by the policy is exported. In particular, :doc:`RPO <../agents/rpo>` policies must not
    perturb the mean actions during the export. Otherwise, the export fails or the exported actions are random.
    The perturbation is skipped if ``"alpha"`` is not among the policy inputs or, for policies that define
    a default value for it (e.g. to be used with other agents), by specifying ``inputs={"alpha": 0.0}``.

|

Requirements
^^^^^^^^^^^^

This utility requires PyTorch 2.8 or later, and the following packages.
The `ONNX Runtime <https://onnxruntime.ai/>`_ package is only required to run the exported file:

.. code-block:: bash

    pip install onnx onnxscript onnxruntime

|

Usage
^^^^^

.. tabs::

    .. group-tab:: |_4| |pytorch| |_4|

        .. literalinclude:: ../../snippets/utils_onnx.py
            :language: python
            :start-after: [start-export_model_to_onnx-torch]
            :end-before: [end-export_model_to_onnx-torch]

        Other models (e.g. critics):

        .. literalinclude:: ../../snippets/utils_onnx.py
            :language: python
            :start-after: [start-export_model_to_onnx-critic-torch]
            :end-before: [end-export_model_to_onnx-critic-torch]

        Recurrent models:

        .. literalinclude:: ../../snippets/utils_onnx.py
            :language: python
            :start-after: [start-export_model_to_onnx-rnn-torch]
            :end-before: [end-export_model_to_onnx-rnn-torch]

|

API (PyTorch)
^^^^^^^^^^^^^

.. autofunction:: skrl.utils.onnx.torch.export_model_to_onnx

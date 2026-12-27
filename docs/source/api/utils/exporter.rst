:tocdepth: 4

Policy exporter
===============

Utility for exporting trained policies, together with their preprocessors, to ONNX files for deployment.

|br| |hr|

The exported file maps a batch of flattened observations to actions. If the policy defines a state space,
the states are a second (required) input, even if the policy does not use them.

.. note::

    By default, the exported actions are the ones applied by the trainers during evaluation: the mean actions
    for Gaussian and multivariate Gaussian policies, and the network output for deterministic policies
    (clipped according to the model's configuration).

    Categorical and multi-categorical policies can only be exported with the ``stochastic_evaluation`` argument enabled.
    Recurrent policies (RNN, LSTM, GRU) are not supported.

|

Requirements
------------

This utility requires PyTorch 2.8 or later, and the following packages.
The `ONNX Runtime <https://onnxruntime.ai/>`_ package is only required to run the exported file:

.. code-block:: bash

    pip install onnx onnxscript onnxruntime

|

Usage
-----

.. tabs::

    .. group-tab:: |_4| |pytorch| |_4|

        .. literalinclude:: ../../snippets/utils_exporter.py
            :language: python
            :start-after: [start-export_policy_as_onnx-torch]
            :end-before: [end-export_policy_as_onnx-torch]

|

API (PyTorch)
-------------

.. autofunction:: skrl.utils.exporter.torch.export_policy_as_onnx

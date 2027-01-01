# [start-export_model_to_onnx-torch]
from skrl.utils.onnx.torch import export_model_to_onnx


# assuming there is an agent instantiated (and trained, or loaded from a checkpoint)
export_model_to_onnx(
    agent.policy,
    path="exported/policy.onnx",
    observation_preprocessor=agent.checkpoint_modules.get("observation_preprocessor"),
    state_preprocessor=agent.checkpoint_modules.get("state_preprocessor"),
)

# run the exported policy
import onnxruntime

session = onnxruntime.InferenceSession("exported/policy.onnx")
actions = session.run(["output"], {"observations": observations})[0]  # NumPy arrays: (batch_size, size)
# [end-export_model_to_onnx-torch]

# [start-export_model_to_onnx-critic-torch]
import torch

from skrl.utils.onnx.torch import export_model_to_onnx


# critic that depends on the actions (e.g. DDPG)
export_model_to_onnx(
    agent.critic,
    path="exported/critic.onnx",
    role="critic",
    inputs={"taken_actions": torch.zeros((2, agent.policy.num_actions))},
    observation_preprocessor=agent.checkpoint_modules.get("observation_preprocessor"),
    state_preprocessor=agent.checkpoint_modules.get("state_preprocessor"),
)
# [end-export_model_to_onnx-critic-torch]

# [start-export_model_to_onnx-rnn-torch]
import numpy as np
import onnxruntime

session = onnxruntime.InferenceSession("exported/policy.onnx")

# initial RNN states: (number of layers, batch size, number of features)
sizes = agent.policy.get_specification()["rnn"]["sizes"]
rnn = [np.zeros((size[0], observations.shape[0], size[2]), dtype=np.float32) for size in sizes]

# run the exported policy (at each step)
inputs = {"observations": observations, **{f"rnn_{i}_in": value for i, value in enumerate(rnn)}}
actions, *rnn = session.run(None, inputs)
# [end-export_model_to_onnx-rnn-torch]

# [start-export_model_to_onnx-jax]
from skrl.utils.onnx.jax import export_model_to_onnx


# assuming there is an agent instantiated (and trained, or loaded from a checkpoint)
export_model_to_onnx(
    agent.policy,
    path="exported/policy.onnx",
    observation_preprocessor=agent.checkpoint_modules.get("observation_preprocessor"),
    state_preprocessor=agent.checkpoint_modules.get("state_preprocessor"),
)

# run the exported policy
import onnxruntime

session = onnxruntime.InferenceSession("exported/policy.onnx")
actions = session.run(["output"], {"observations": observations})[0]  # NumPy arrays: (batch_size, size)
# [end-export_model_to_onnx-jax]

# [start-export_model_to_onnx-critic-jax]
import jax.numpy as jnp

from skrl.utils.onnx.jax import export_model_to_onnx


# critic that depends on the actions (e.g. DDPG)
export_model_to_onnx(
    agent.critic,
    path="exported/critic.onnx",
    role="critic",
    inputs={"taken_actions": jnp.zeros((2, agent.policy.num_actions))},
    observation_preprocessor=agent.checkpoint_modules.get("observation_preprocessor"),
    state_preprocessor=agent.checkpoint_modules.get("state_preprocessor"),
)
# [end-export_model_to_onnx-critic-jax]

# [start-export_model_to_onnx-rnn-jax]
import numpy as np
import onnxruntime

session = onnxruntime.InferenceSession("exported/policy.onnx")

# initial RNN states: (number of layers, batch size, number of features)
sizes = agent.policy.get_specification()["rnn"]["sizes"]
rnn = [np.zeros((size[0], observations.shape[0], size[2]), dtype=np.float32) for size in sizes]

# run the exported policy (at each step)
inputs = {"observations": observations, **{f"rnn_{i}_in": value for i, value in enumerate(rnn)}}
actions, *rnn = session.run(None, inputs)
# [end-export_model_to_onnx-rnn-jax]

# [start-export_policy_as_onnx-torch]
from skrl.utils.exporter.torch import export_policy_as_onnx


# assuming there is an agent instantiated (and trained, or loaded from a checkpoint)
export_policy_as_onnx(
    agent.policy,
    path="exported",
    filename="policy.onnx",
    observation_preprocessor=agent.checkpoint_modules.get("observation_preprocessor"),
    state_preprocessor=agent.checkpoint_modules.get("state_preprocessor"),
)

# run the exported policy
import onnxruntime

session = onnxruntime.InferenceSession("exported/policy.onnx")
actions = session.run(["actions"], {"observations": observations})[0]  # NumPy arrays: (batch_size, size)
# [end-export_policy_as_onnx-torch]

# [start-export_policy_as_onnx-rnn-torch]
import numpy as np
import onnxruntime

session = onnxruntime.InferenceSession("exported/policy.onnx")

# initial RNN states: (number of layers, batch size, number of features)
sizes = agent.policy.get_specification()["rnn"]["sizes"]
rnn = [np.zeros((size[0], observations.shape[0], size[2]), dtype=np.float32) for size in sizes]

# run the exported policy (at each step)
inputs = {"observations": observations, **{f"rnn_{i}_in": value for i, value in enumerate(rnn)}}
actions, *rnn = session.run(None, inputs)
# [end-export_policy_as_onnx-rnn-torch]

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

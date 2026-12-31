import pytest

import gymnasium

import numpy as np

from skrl.agents.warp.ddpg import DDPG, DDPG_CFG
from skrl.agents.warp.ppo import PPO, PPO_CFG
from skrl.agents.warp.sac import SAC, SAC_CFG
from skrl.utils.model_instantiators.warp import deterministic_model, gaussian_model

from ...utilities import is_device_available


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("grad_norm_clip", [0, 0.5, 1])
@pytest.mark.parametrize("agent_class, cfg_class", [(DDPG, DDPG_CFG), (PPO, PPO_CFG), (SAC, SAC_CFG)])
def test_grad_norm_clip(agent_class, cfg_class, grad_norm_clip, device):
    # check device availability
    if not is_device_available(device, backend="warp"):
        pytest.skip(f"Device {device} not available")

    spaces = {
        "observation_space": gymnasium.spaces.Box(low=-1, high=1, shape=(4,)),
        "state_space": None,
        "action_space": gymnasium.spaces.Box(low=-1, high=1, shape=(3,)),
        "device": device,
    }

    # models
    def network(inputs):
        return [{"name": "net", "input": inputs, "layers": [5], "activations": "relu"}]

    def critic():
        return deterministic_model(**spaces, network=network("concatenate([OBSERVATIONS, ACTIONS])"), output="ONE")

    policy_model = deterministic_model if agent_class is DDPG else gaussian_model
    models = {"policy": policy_model(**spaces, network=network("OBSERVATIONS"), output="ACTIONS")}
    if agent_class is DDPG:
        models["target_policy"] = policy_model(**spaces, network=network("OBSERVATIONS"), output="ACTIONS")
        models.update({name: critic() for name in ["critic", "target_critic"]})
    elif agent_class is PPO:
        models["value"] = deterministic_model(**spaces, network=network("OBSERVATIONS"), output="ONE")
    else:
        models.update({name: critic() for name in ["critic_1", "critic_2", "target_critic_1", "target_critic_2"]})
    # instantiate models' state dict
    for role, model in models.items():
        model.init_state_dict(role=role)

    # agent
    agent = agent_class(models=models, cfg=cfg_class(grad_norm_clip=grad_norm_clip), **spaces)
    optimizers = [agent.optimizer] if agent_class is PPO else [agent.policy_optimizer, agent.critic_optimizer]

    # the gradients are clipped (in-place) when performing the optimization step
    for optimizer in optimizers:
        for gradient in optimizer.gradients:
            gradient.fill_(1.0)
        norm = np.sqrt(sum(gradient.size for gradient in optimizer.gradients))
        assert norm > grad_norm_clip
        optimizer.step()
        clipped_norm = np.sqrt(sum(np.square(gradient.numpy()).sum() for gradient in optimizer.gradients))
        np.testing.assert_allclose(clipped_norm, grad_norm_clip if grad_norm_clip > 0 else norm, rtol=1e-4)

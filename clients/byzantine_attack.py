import torch

def inject_byzantine_noise(state_dicts, noise_level=10.0):
    """
    Adds noise to each model component: ViT, BERT, Fusion.
    """
    noisy = {}
    for key in state_dicts:
        noisy[key] = {}
        for param in state_dicts[key]:
            noisy[key][param] = state_dicts[key][param] + torch.randn_like(state_dicts[key][param]) * noise_level
    return noisy
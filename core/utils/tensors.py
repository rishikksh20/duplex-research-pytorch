"""Device placement for nested frozen-model state; Torch remains optional at import."""


def move_tensors(value, device: str):
    """Preserve cache dtypes/metadata while moving every nested tensor explicitly."""
    import torch

    if torch.is_tensor(value):
        return value.to(device=device)
    if isinstance(value, dict):
        return {key: move_tensors(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_tensors(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_tensors(item, device) for item in value)
    return value

import torch

from ..vram.initialization import skip_model_initialization
from .file import load_state_dict


def load_model(
    model_class,
    path,
    config=None,
    torch_dtype=torch.bfloat16,
    device="cpu",
    state_dict_converter=None,
):
    config = {} if config is None else config
    with skip_model_initialization():
        model = model_class(**config)
    state_dict = load_state_dict(path, torch_dtype=torch_dtype, device=device)
    if state_dict_converter is not None:
        state_dict = state_dict_converter(state_dict)
    model.load_state_dict(state_dict, assign=True)
    model = model.to(dtype=torch_dtype, device=device)
    if hasattr(model, "eval"):
        model = model.eval()
    return model

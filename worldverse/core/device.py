import torch


def get_device_type() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def parse_device_type(device) -> str:
    if isinstance(device, str):
        return "cuda" if device.startswith("cuda") else "cpu"
    if isinstance(device, torch.device):
        return device.type
    return "cpu"

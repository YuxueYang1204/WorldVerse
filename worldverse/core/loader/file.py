from safetensors import safe_open
import torch


def load_state_dict(file_path, torch_dtype=None, device="cpu"):
    if isinstance(file_path, list):
        state_dict = {}
        for item in file_path:
            state_dict.update(load_state_dict(item, torch_dtype, device))
        return state_dict
    if str(file_path).endswith(".safetensors"):
        return load_state_dict_from_safetensors(str(file_path), torch_dtype=torch_dtype, device=device)
    return load_state_dict_from_bin(str(file_path), torch_dtype=torch_dtype, device=device)


def load_state_dict_from_safetensors(file_path, torch_dtype=None, device="cpu"):
    state_dict = {}
    with safe_open(file_path, framework="pt", device=str(device)) as f:
        for k in f.keys():
            tensor = f.get_tensor(k)
            if torch_dtype is not None:
                tensor = tensor.to(torch_dtype)
            state_dict[k] = tensor
    return state_dict


def load_state_dict_from_bin(file_path, torch_dtype=None, device="cpu"):
    state_dict = torch.load(file_path, map_location=device, weights_only=True)
    if len(state_dict) == 1:
        for wrapper in ("state_dict", "module", "model_state"):
            if wrapper in state_dict:
                state_dict = state_dict[wrapper]
                break
    if torch_dtype is not None:
        for k in state_dict:
            if isinstance(state_dict[k], torch.Tensor):
                state_dict[k] = state_dict[k].to(torch_dtype)
    return state_dict

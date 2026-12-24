"""Read and validate the self-contained WorldVerse release directory."""
from collections import defaultdict
import json
from pathlib import Path

from safetensors import safe_open
import torch

from ..core.loader import load_model
from ..diffusion.pdd import PDDConfig
from ..models.ar_attention import ARConfig
from ..models.camera_rope import RankRoPEConfig
from ..models.wan_image_encoder import WanImageEncoder
from ..models.wan_text_encoder import HuggingfaceTokenizer, WanTextEncoder
from ..models.wan_vae import WanVideoVAE


MODEL_TYPE_TO_MODE = {
    "worldverse": "bidirectional",
    "worldverse_ar": "ar",
}


def _file(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Checkpoint path escapes its directory: {name}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def checkpoint_mode(config: dict) -> str:
    model_type = config.get("model_type")
    if model_type not in MODEL_TYPE_TO_MODE:
        raise ValueError(
            f"Unsupported config.json model_type={model_type!r}; "
            f"expected one of {tuple(MODEL_TYPE_TO_MODE)}"
        )
    return MODEL_TYPE_TO_MODE[model_type]


def read_manifest(checkpoint: str | Path):
    root = Path(checkpoint).expanduser().resolve()
    config = json.loads(_file(root, "config.json").read_text(encoding="utf-8"))
    if config.get("_class_name") != "WorldVersePipeline" or config.get("format_version") != 1:
        raise ValueError("Expected a WorldVersePipeline format version 1 checkpoint")
    if config.get("denoiser_dtype") != "float32":
        raise ValueError("WorldVerse format version 1 requires FP32 denoiser shards")
    mode = checkpoint_mode(config)

    components = config["components"]
    index = json.loads(_file(root, components["denoiser_index"]).read_text(encoding="utf-8"))
    weights = index["weight_map"]
    if not weights:
        raise ValueError("Empty denoiser weight map")
    has_pdd = "dit.head.pdd_head.weight" in weights
    if mode == "ar" and not has_pdd:
        raise ValueError("model_type='worldverse_ar' checkpoint is missing dit.head.pdd_head.weight")
    if mode == "bidirectional" and has_pdd:
        raise ValueError("model_type='worldverse' checkpoint unexpectedly contains dit.head.pdd_head.weight")

    paths = {key: _file(root, components[key]) for key in ("image_encoder", "text_encoder", "vae")}
    tokenizer = (root / components["tokenizer"]).resolve()
    if not tokenizer.is_relative_to(root) or not tokenizer.is_dir():
        raise ValueError(f"Invalid tokenizer directory: {tokenizer}")
    paths["tokenizer"] = tokenizer
    shards = defaultdict(set)
    for name, filename in weights.items():
        shards[filename].add(name)
    groups = {_file(root, filename): names for filename, names in shards.items()}
    if len(groups) != len(shards):
        raise ValueError("Duplicate shard paths in denoiser index")
    return config, paths, index, groups


def architecture(config: dict):
    """Translate the published Plücker, RankRoPE, control branch, and AR fields into module configs."""
    rays = config["camera_conditioning"]
    if (rays["type"], rays["injection"], rays["dit_blocks"]) != ("plucker_rays", "query_key_inputs", "all"):
        raise ValueError("Expected Plücker conditioning on the query and key inputs of all DiT blocks")
    camera = dict(
        inject_block_ids="all",
        ray_pack_stride=rays["ray_pack_stride"],
        latent_stride=rays["latent_stride"],
    )

    rank = config["rank_rope"]
    if rank["frequency_allocation"] != "cyclic" or rank["pose_components"] != ["x", "y", "z", "d_x", "d_y", "d_z"]:
        raise ValueError("RankRoPE expects cyclic allocation over position and viewing direction")
    rope = RankRoPEConfig(
        backbone_quotas=tuple(rank["backbone_quotas"]),
        control_branch_quotas=tuple(rank["control_branch_quotas"]),
        position_scale=rank["position_scale"],
        direction_scale=rank["direction_scale"],
        eps_xyz=rank["eps_xyz"],
        eps_dir=rank["eps_dir"],
    )

    control = dict(config["control_branch"])
    if not control.pop("enabled"):
        raise ValueError("WorldVerse requires the rendering control branch")
    control["camera_condition"] = control.pop("use_plucker_rays")
    layers = control.pop("inject_into_dit_blocks")
    if not layers or layers != sorted(set(layers)) or layers[0] != 0 or layers[-1] >= config["dit"]["num_layers"]:
        raise ValueError("Expected increasing DiT block indices starting at zero for rendering guidance")
    control["control_layers"] = layers

    ar_config = None
    pdd_config = None
    if checkpoint_mode(config) == "ar":
        ar_spec = config.get("ar")
        if not isinstance(ar_spec, dict):
            raise ValueError("model_type='worldverse_ar' requires an `ar` section in config.json")
        ar_config = ARConfig(
            chunk_size=ar_spec["chunk_size"],
            sink_chunks=ar_spec["sink_chunks"],
            tail_chunks=ar_spec["tail_chunks"],
        )
        pdd_spec = config.get("pdd_output_head")
        if not isinstance(pdd_spec, dict) or "num_intervals" not in pdd_spec:
            raise ValueError("model_type='worldverse_ar' requires `pdd_output_head.num_intervals` in config.json")
        pdd_config = PDDConfig(N=pdd_spec["num_intervals"], L_min=16, L_max=32, shift=5.0, eval_nfe=4)

    return camera, rope, control, ar_config, pdd_config


def _vae_state_dict_converter(state: dict) -> dict:
    if "model_state" in state:
        state = state["model_state"]
    return {"model." + k: v for k, v in state.items()}


def load_components(pipe, paths: dict, text_len: int):
    options = dict(device=pipe.device, torch_dtype=pipe.torch_dtype)
    pipe.tokenizer = HuggingfaceTokenizer(name=str(paths["tokenizer"]), seq_len=text_len, clean="whitespace")
    pipe.text_encoder = load_model(WanTextEncoder, paths["text_encoder"], **options)
    pipe.vae = load_model(WanVideoVAE, paths["vae"], state_dict_converter=_vae_state_dict_converter, **options)
    pipe.image_encoder = load_model(
        WanImageEncoder,
        paths["image_encoder"],
        state_dict_converter=lambda state: {"model." + k: v for k, v in state.items()},
        **options,
    )


def check_keys(expected, actual, label: str):
    missing, extra = set(expected) - set(actual), set(actual) - set(expected)
    if missing or extra:
        raise ValueError(f"{label} missing keys {sorted(missing)[:5]}, unexpected keys {sorted(extra)[:5]}")


def read_denoiser(pipe, index: dict, groups: dict, *, check_only: bool = False) -> int:
    """Check exact coverage and materialize each parameter once at the inference dtype."""
    params = {k: p for k, p in pipe.named_parameters() if k.startswith(("dit.", "control_branch."))}
    check_keys(params, index["weight_map"], "Denoiser index")
    total = 0
    for path, keys in groups.items():
        with safe_open(str(path), framework="pt", device="cpu") as shard:
            check_keys(keys, shard.keys(), path.name)
            for key in shard.keys():
                view = shard.get_slice(key)
                expected = params[key]
                if tuple(view.get_shape()) != tuple(expected.shape) or view.get_dtype() != "F32":
                    raise ValueError(
                        f"{key} expected FP32 {tuple(expected.shape)}, got {view.get_dtype()} {view.get_shape()}"
                    )
                total += expected.numel() * 4
                if not check_only:
                    tensor = shard.get_tensor(key).to(device=pipe.device, dtype=pipe.torch_dtype)
                    module, attr = key.rsplit(".", 1)
                    setattr(pipe.get_submodule(module), attr, torch.nn.Parameter(tensor, requires_grad=False))
    if total != index["metadata"]["total_size"]:
        raise ValueError(f"Denoiser size mismatch: expected {index['metadata']['total_size']} bytes, got {total}")
    return len(params)

"""WorldVerse inference optimization options. Configure once, after loading checkpoint weights."""
from __future__ import annotations

import argparse
import json
import os
import sys
from importlib.resources import files
from importlib.util import find_spec
from pathlib import Path

import torch


OPTIONS = {
    "resident_models": (True, "keep all inference models on the compute device"),
    "kv_cache": (True, "cache cross-attention K/V and reuse Reference, Sink, and Tail K/V across AR steps"),
    "condition_cache": (True, "reuse static text, image, camera, and rendering projections"),
    "fp8_dit": (False, "use rowwise FP8 GEMMs in selected DiT attention and MLP projections (Hopper+)"),
    "fused_norm_rope": (None, "fuse Q/K RMSNorm and RoPE on BF16 CUDA with Triton (SM80+)"),
    "lightvae_lite": (False, "decode with Wan2.1 LightVAE Lite v1 while retaining the original encoder"),
    "fused_sp_qkv": (None, "combine Q/K/V all-to-all collectives when sequence parallel size > 1"),
}


def add_inference_options(parser: argparse.ArgumentParser):
    for name, (_, description) in OPTIONS.items():
        parser.add_argument(
            "--" + name.replace("_", "-"),
            action=argparse.BooleanOptionalAction,
            default=None,
            help=f"{description} (overrides the inference preset)",
        )
    parser.add_argument(
        "--lightvae-repo",
        type=Path,
        default=None,
        help="Override the installed LightVAE package with a local checkout (or set WORLDVERSE_LIGHTVAE_REPO).",
    )
    parser.add_argument(
        "--lightvae-ckpt",
        type=Path,
        default=None,
        help="Path to lightvae-lite-wan21-decoder.safetensors when --lightvae-lite is enabled (or set WORLDVERSE_LIGHTVAE_CKPT).",
    )


def resolve_inference_options(args, cfg=None, *, device="cpu") -> dict:
    cfg = cfg or {}
    resolved = {}
    for name, (default, _) in OPTIONS.items():
        value = getattr(args, name, None)
        if value is None:
            if name in cfg:
                value = cfg[name]
            elif name == "fused_norm_rope":
                value = (
                    torch.device(device).type == "cuda"
                    and torch.version.hip is None
                    and args.dtype == "bf16"
                    and torch.cuda.get_device_capability(device)[0] >= 8
                    and find_spec("triton") is not None
                )
            elif name == "fused_sp_qkv":
                value = getattr(args, "sequence_parallel_size", 1) > 1
            else:
                value = default
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a boolean, got {value!r}")
        resolved[name] = value
    lightvae_repo = getattr(args, "lightvae_repo", None) or cfg.get("lightvae_repo") or os.environ.get("WORLDVERSE_LIGHTVAE_REPO")
    lightvae_ckpt = getattr(args, "lightvae_ckpt", None) or cfg.get("lightvae_ckpt") or os.environ.get("WORLDVERSE_LIGHTVAE_CKPT")
    if lightvae_repo is not None:
        resolved["lightvae_repo"] = str(lightvae_repo)
    if lightvae_ckpt is not None:
        resolved["lightvae_ckpt"] = str(lightvae_ckpt)
    return resolved


def initial_load_device(options, device):
    return device if options["resident_models"] else torch.device("cpu")


def load_lightvae_lite(device, *, lightvae_repo=None, lightvae_ckpt=None):
    root = Path(__file__).resolve().parents[2]
    repo = Path(lightvae_repo).expanduser() if lightvae_repo else None
    package = repo / "lightvae" if repo else files("lightvae")
    config = package.joinpath("config", "lightvae-lite-wan21.json")
    checkpoint = (
        Path(lightvae_ckpt).expanduser()
        if lightvae_ckpt
        else (root / "models/LightVAE/lightvae-lite-wan21-decoder.safetensors")
    )
    for path in (config, checkpoint):
        if not path.is_file():
            raise FileNotFoundError(
                f"--lightvae-lite requires {path}. Pass --lightvae-repo and --lightvae-ckpt "
                "(or set WORLDVERSE_LIGHTVAE_REPO / WORLDVERSE_LIGHTVAE_CKPT), or disable --lightvae-lite."
            )
    if repo and str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from lightvae.wan21_lightvae_decoder import Decoder

    decoder = Decoder(json.loads(config.read_text(encoding="utf-8")), checkpoint=str(checkpoint))
    decoder.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
    decoder.optimize_inference(upsample="polyphase", channels_last=True)
    return decoder


def decode_independent_frames(decoder, latents):
    """Keep each frame temporally independent, including across a partial final batch."""
    outputs = []
    for group in latents.split(8, dim=2):
        batch, _, frames, _, _ = group.shape
        independent = group.transpose(1, 2).flatten(0, 1).unsqueeze(2).contiguous()
        rgb = decoder(independent).clamp_(-1, 1)
        if rgb.shape[:3] != (batch * frames, 3, 1):
            raise ValueError("LightVAE must decode each latent frame to one RGB frame")
        outputs.append(rgb.squeeze(2).unflatten(0, (batch, frames)).transpose(1, 2))
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)


_MODEL_NAMES = ("text_encoder", "image_encoder", "vae", "dit", "control_branch", "light_decoder")


def enable_model_offload(pipe, device):
    """Move modules between CPU and compute device at pipeline stage boundaries."""
    device = torch.device(device)
    pipe.device, pipe.device_type = device, device.type
    models = {name: getattr(pipe, name) for name in _MODEL_NAMES if getattr(pipe, name, None) is not None}

    def load_models_to_device(names):
        for name, model in models.items():
            if name not in names:
                model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        for name, model in models.items():
            if name in names:
                model.to(device)

    pipe.load_models_to_device = load_models_to_device


@torch.no_grad()
def configure_inference(pipe, options, device):
    from ..models.wan_dit import SelfAttention

    device = torch.device(device)
    if options["fused_norm_rope"]:
        if device.type != "cuda" or pipe.torch_dtype != torch.bfloat16:
            raise ValueError("--fused-norm-rope requires BF16 CUDA inference")
    if options["lightvae_lite"]:
        if pipe.vae.z_dim != 16 or pipe.vae.upsampling_factor != 8:
            raise ValueError("--lightvae-lite requires Wan2.1 16-channel, 8x spatial latents")
        pipe.light_decoder = load_lightvae_lite(
            device if options["resident_models"] else "cpu",
            lightvae_repo=options.get("lightvae_repo"),
            lightvae_ckpt=options.get("lightvae_ckpt"),
        )

    if options["fp8_dit"]:
        if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 9:
            raise ValueError("--fp8-dit requires a CUDA device supporting rowwise FP8 GEMM (Hopper or newer)")
        from ..models.kernels import RowwiseFP8Linear

        for block in pipe.dit.blocks:
            for index in (0, 2):
                block.ffn[index] = RowwiseFP8Linear(block.ffn[index], device)
            for attention, names in ((block.self_attn, ("q", "k", "v", "o")), (block.cross_attn, ("q", "o"))):
                for name in names:
                    setattr(attention, name, RowwiseFP8Linear(getattr(attention, name), device))

    for model in (pipe.dit, pipe.control_branch):
        if model is not None:
            for module in model.modules():
                if isinstance(module, SelfAttention):
                    module.fused_norm_rope = options["fused_norm_rope"]
                    module.fused_sp_qkv = options["fused_sp_qkv"]

    if options["resident_models"]:
        for name in _MODEL_NAMES:
            model = getattr(pipe, name, None)
            if model is not None:
                model.to(device)
        pipe.load_models_to_device = lambda names: None
    else:
        enable_model_offload(pipe, device)
    pipe.inference_optimizations = dict(options)

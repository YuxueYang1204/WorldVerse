"""Inference presets and checkpoint validation for WorldVerse and WorldVerse-AR."""
from __future__ import annotations

from pathlib import Path
from omegaconf import OmegaConf
import torch

from ..models.wan_dit import DEFAULT_ATTENTION_BACKEND
from .checkpoint import read_denoiser, read_manifest
from .worldverse_pipeline import WorldVersePipeline


def load_inference_config(config_path: str | Path, *, checkpoint: str | Path | None = None):
    """Load runtime settings, allowing an explicit local checkpoint directory."""
    cfg = OmegaConf.load(Path(config_path).resolve())
    if checkpoint is not None:
        cfg.checkpoint = str(Path(checkpoint).expanduser().resolve())
    return cfg


def inspect_checkpoint(checkpoint: str | Path, cfg=None) -> dict:
    """Validate the release manifest and shard headers on CPU without reading tensor data."""
    ckpt = Path(checkpoint).expanduser().resolve()
    if not ckpt.is_dir():
        raise FileNotFoundError(f"Expected a WorldVerse release directory containing config.json at {ckpt}")
    config, _, index, groups = read_manifest(ckpt)
    defaults = cfg if cfg is not None else {}
    pipe = WorldVersePipeline._build_denoiser(
        config, index["weight_map"], device="cpu", mode=defaults.get("mode")
    )
    count = read_denoiser(pipe, index, groups, check_only=True)
    is_ar = pipe.ar_config is not None
    mode = "ar" if is_ar else "bidirectional"
    return {
        "checkpoint": str(ckpt),
        "model_type": config["model_type"],
        "mode": mode,
        "is_ar": is_ar,
        "denoiser_tensors": count,
        "default_steps": int(defaults.get("num_inference_steps", 4 if is_ar else 35)),
        "default_shift": float(defaults.get("shift", 5.0)),
        "default_cfg": float(defaults.get("cfg_scale", 1.0 if is_ar else 5.0)),
    }


def build_pipeline(
    cfg,
    device,
    torch_dtype=torch.bfloat16,
    *,
    sequence_parallel_group=None,
    attn_backend: str = DEFAULT_ATTENTION_BACKEND,
) -> WorldVersePipeline:
    """Load a complete model from the release directory specified by a runtime preset."""
    return WorldVersePipeline.from_pretrained(
        cfg.checkpoint,
        mode=cfg.mode,
        torch_dtype=torch_dtype,
        device=device,
        render_opacity_threshold=float(cfg.get("render_opacity_threshold", 0.5)),
        vae_frame_batch_size=int(cfg.get("vae_frame_batch_size", 1)),
        sequence_parallel_group=sequence_parallel_group,
        attn_backend=attn_backend,
    )

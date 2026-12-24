#!/usr/bin/env python3
"""Unified CLI for WorldVerse and WorldVerse-AR inference."""
from __future__ import annotations

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from omegaconf import OmegaConf
import torch
import torch.distributed as dist

from worldverse.data import load_scene_inputs, scene_to_pipeline_kwargs
from worldverse.models.wan_dit import DEFAULT_ATTENTION_BACKEND, SELF_ATTENTION_BACKENDS, resolve_attention_backend
from worldverse.pipelines.checkpoint import read_manifest
from worldverse.pipelines.loader import (
    build_pipeline,
    inspect_checkpoint,
    load_inference_config,
)
from worldverse.utils.inference_options import (
    add_inference_options,
    configure_inference,
    initial_load_device,
    resolve_inference_options,
)
from worldverse.utils.io import open_video_writer, write_frames
from worldverse.utils.sequence_parallel import initialize_cfg_parallel, initialize_sequence_parallel


_REPO_ROOT = Path(__file__).resolve().parent


def _parse_int_csv(text: str | None) -> list[int] | None:
    if text is None or not text.strip():
        return None
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="WorldVerse and WorldVerse-AR inference")
    parser.add_argument("--checkpoint", type=Path, help="Local model directory containing config.json and the model shards")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional config YAML (configs/worldverse.yaml or configs/worldverse_ar.yaml; auto-selected from config.json if omitted)",
    )
    parser.add_argument("--input", type=Path, required=True, help="WorldVerse scene directory (meta.json, cameras.npz, reference/)")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for videos and metadata")
    parser.add_argument("--save-images", action="store_true", help="Save individual PNG frames in images/ (default: off)")
    parser.add_argument(
        "--comparison", action=argparse.BooleanOptionalAction, default=True,
        help="Save a side-by-side rendering and prediction video (default: on for scenes with 3D guidance)",
    )

    parser.add_argument("--prompt", type=str, default=None, help="Override scene text prompt")
    parser.add_argument("--negative-prompt", type=str, default="", help="Negative prompt for CFG > 1")
    parser.add_argument("--width", type=int, default=None, help="Output width (multiple of 16, cannot exceed input)")
    parser.add_argument("--height", type=int, default=None, help="Output height (multiple of 16, cannot exceed input)")
    parser.add_argument("--steps", type=int, default=None, help="Denoising steps (defaults: 35 for WorldVerse, 4 for WorldVerse-AR)")
    parser.add_argument("--cfg-scale", type=float, default=None, help="CFG scale (defaults: 5.0 for WorldVerse, 1.0 for WorldVerse-AR)")
    parser.add_argument("--shift", type=float, default=None, help="Flow-matching schedule shift (default: 5.0)")
    parser.add_argument("--control-scale", type=float, default=1.0, help="Rendering guidance residual scale (default: 1.0)")
    parser.add_argument("--seed", type=int, help="Override the configured random seed")
    parser.add_argument("--fps", type=int, help="Override the configured output frame rate")
    parser.add_argument("--render-drop-frames", type=str, default=None, help="Comma-separated non-anchor target indices to drop rendering guidance")
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--joint-targets", action="store_true",
                        help="Use WorldVerse-AR to jointly denoise all target views in a single four-step chunk")
    layout.add_argument("--ar-first-chunk-size", type=int, help="Optional first chunk frame count for WorldVerse-AR")

    parser.add_argument(
        "--attn-backend", choices=SELF_ATTENTION_BACKENDS,
        help="Override the self-attention backend in the YAML preset (default: sage).",
    )
    parser.add_argument("--sequence-parallel-size", type=int, default=1, help="Ulysses sequence-parallel group size (default: 1)")
    parser.add_argument("--cfg-parallel", action="store_true", help="Enable 2-way CFG parallelism for WorldVerse with CFG > 1")
    parser.add_argument("--cfg-merge", action="store_true", help="Batch positive/negative CFG passes on one rank")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16", help="Inference compute dtype (default: bf16)")
    parser.add_argument("--check-only", action="store_true", help="Check component paths, denoiser shard headers and scene inputs on CPU")
    add_inference_options(parser)
    return parser


def main():
    args = build_parser().parse_args()
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    config_path = args.config
    if config_path is None:
        model_type = "worldverse"
        if args.checkpoint is not None:
            manifest, _, _, _ = read_manifest(args.checkpoint)
            model_type = manifest["model_type"]
        config_path = _REPO_ROOT / "configs" / f"{model_type}.yaml"
    cfg = load_inference_config(config_path, checkpoint=args.checkpoint)
    if not Path(cfg.checkpoint).expanduser().is_dir():
        raise FileNotFoundError(f"Expected a model directory containing config.json at {cfg.checkpoint}")
    steps = int(args.steps if args.steps is not None else cfg.num_inference_steps)
    cfg_scale = float(args.cfg_scale if args.cfg_scale is not None else cfg.cfg_scale)
    shift = float(args.shift if args.shift is not None else cfg.shift)
    if cfg.mode == "ar" and (
        (steps, cfg_scale, shift) != (4, 1.0, 5.0) or args.cfg_parallel or args.cfg_merge
    ):
        raise ValueError("WorldVerse-AR uses four steps, shift 5 and no classifier-free guidance")
    if args.joint_targets and cfg.mode != "ar":
        raise ValueError("--joint-targets requires WorldVerse-AR. WorldVerse already generates all targets jointly.")
    if args.ar_first_chunk_size is not None and (cfg.mode != "ar" or args.ar_first_chunk_size < 1):
        raise ValueError("--ar-first-chunk-size requires WorldVerse-AR and a positive value")
    if args.attn_backend is None:
        args.attn_backend = cfg.get("attn_backend", DEFAULT_ATTENTION_BACKEND)
        if args.attn_backend not in SELF_ATTENTION_BACKENDS:
            raise ValueError(f"Unknown attn_backend in {config_path}: {args.attn_backend!r}")
    option_cfg = OmegaConf.to_container(cfg, resolve=True)
    render_drop_frames = _parse_int_csv(args.render_drop_frames)

    for key in ("width", "height", "seed", "fps"):
        if getattr(args, key) is None:
            setattr(args, key, cfg[key])
    if args.fps <= 0:
        raise ValueError("fps must be positive")
    scene = load_scene_inputs(args.input, width=args.width, height=args.height)
    target_layout = "joint" if cfg.mode != "ar" or args.joint_targets else "streaming"
    first_chunk_size = len(scene.target_poses) if args.joint_targets else args.ar_first_chunk_size
    if args.prompt is not None:
        scene.prompt = args.prompt

    if args.check_only:
        options = resolve_inference_options(args, option_cfg)
        if args.fused_norm_rope is None and "fused_norm_rope" not in option_cfg:
            options["fused_norm_rope"] = "auto"  # Preflight has no execution GPU.
        if scene.rendering is not None or scene.mask is not None:
            for start in range(0, len(scene.target_poses), 8):
                scene.read_window(list(range(start, min(start + 8, len(scene.target_poses)))))
        ckpt_info = inspect_checkpoint(cfg.checkpoint, cfg)
        print(
            json.dumps(
                {
                    "status": "preflight_ok",
                    "model_type": ckpt_info["model_type"],
                    "denoiser_tensors": ckpt_info["denoiser_tensors"],
                    "mode": ckpt_info["mode"],
                    "target_layout": target_layout,
                    "config": str(config_path),
                    "checkpoint": ckpt_info["checkpoint"],
                    "steps": steps,
                    "cfg_scale": cfg_scale,
                    "shift": shift,
                    "conditioning": scene.conditioning,
                    "divisor": scene.camera_origin_divisor,
                    "resolution": [scene.width, scene.height],
                    "num_targets": int(scene.target_poses.shape[0]),
                    "num_references": 0 if scene.reference_images is None else int(scene.reference_images.shape[0]),
                    "attn_backend": args.attn_backend,
                    "options": options,
                },
                indent=2,
            )
        )
        return

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
        rank = dist.get_rank()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rank = 0

    sp_group = cfg_group = cfg_branch = None
    try:
        if args.cfg_parallel:
            if not distributed:
                raise ValueError("--cfg-parallel requires launching with torchrun")
            sp_group, cfg_group, cfg_branch = initialize_cfg_parallel(args.sequence_parallel_size)
        elif args.sequence_parallel_size > 1:
            if not distributed:
                raise ValueError("--sequence-parallel-size > 1 requires launching with torchrun")
            sp_group = initialize_sequence_parallel(args.sequence_parallel_size)

        options = resolve_inference_options(args, option_cfg, device=device)
        backend = resolve_attention_backend(args.attn_backend, device, torch_dtype)
        if rank == 0:
            flags = ", ".join(f"{key}={value}" for key, value in options.items() if isinstance(value, bool))
            print(
                f"[worldverse] attn_backend={backend}, sp={args.sequence_parallel_size}, "
                f"cfg_parallel={args.cfg_parallel}, {flags}",
                flush=True,
            )
        load_device = initial_load_device(options, device)
        t0 = time.perf_counter()
        pipe = build_pipeline(
            cfg,
            load_device,
            torch_dtype,
            sequence_parallel_group=sp_group,
            attn_backend=backend,
        )
        configure_inference(pipe, options, device)
        load_seconds = time.perf_counter() - t0

        kwargs = scene_to_pipeline_kwargs(scene, device=device, dtype=torch_dtype)
        if cfg.mode == "ar":
            kwargs.pop("num_frames")
        if distributed:
            dist.barrier()
        t1 = time.perf_counter()
        out_dir = args.output.expanduser().resolve()
        image_dir = out_dir / "images" if args.save_images else None
        save_comparison = args.comparison and scene.conditioning != "camera_only"
        with ExitStack() as stack:
            comparison = None
            if rank == 0:
                out_dir.mkdir(parents=True, exist_ok=True)
                prediction = stack.enter_context(open_video_writer(out_dir / "prediction.mp4", args.fps))
                if save_comparison:
                    comparison = stack.enter_context(open_video_writer(out_dir / "rendering_vs_generation.mp4", args.fps))

            def save_chunk(start, rgb, rendered):
                if rank != 0:
                    return
                # Bound export buffers even when the entire sequence arrives at once.
                for offset in range(0, rgb.shape[1], 8):
                    frames = rgb[0, offset:offset + 8]
                    left = None if comparison is None else rendered[0, offset:offset + 8].movedim(-1, 1)
                    names = None
                    if image_dir is not None:
                        names = [f"{start + offset + i:04d}.png" for i in range(len(frames))]
                    write_frames(prediction, frames, png_dir=image_dir, names=names,
                                 comparison=comparison, rendered=left)

            pipe(
                **kwargs, negative_prompt=args.negative_prompt,
                num_inference_steps=steps, cfg_scale=cfg_scale, shift=shift,
                seed=args.seed, control_scale=args.control_scale, cfg_merge=args.cfg_merge,
                cfg_parallel_group=cfg_group, cfg_parallel_branch=cfg_branch,
                stream_output=save_chunk,
                render_drop_frames=render_drop_frames, ar_first_chunk_size=first_chunk_size,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        infer_seconds = time.perf_counter() - t1

        if rank == 0:
            (out_dir / "run_info.json").write_text(
                json.dumps(
                    {
                        "mode": cfg.mode,
                        "target_layout": target_layout,
                        "config": str(config_path),
                        "checkpoint": str(Path(cfg.checkpoint).expanduser().resolve()),
                        "loaded_tensors": pipe.loaded_tensors,
                        "steps": steps,
                        "cfg_scale": cfg_scale,
                        "shift": shift,
                        "seed": args.seed,
                        "resolution": [scene.width, scene.height],
                        "num_targets": int(scene.target_poses.shape[0]),
                        "num_references": 0 if scene.reference_images is None else int(scene.reference_images.shape[0]),
                        "conditioning": scene.conditioning,
                        "divisor": scene.camera_origin_divisor,
                        "fps": args.fps,
                        "save_images": args.save_images,
                        "comparison": save_comparison,
                        "attn_backend": backend,
                        "options": options,
                        "load_seconds": round(load_seconds, 2),
                        "infer_seconds": round(infer_seconds, 2),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(f"[worldverse] saved {len(scene.target_poses)} frames to {out_dir} (infer={infer_seconds:.2f}s)")
        if distributed:
            dist.barrier()
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

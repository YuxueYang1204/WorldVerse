"""Image and video export helpers for WorldVerse inference."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
import torch


def _tensor_to_uint8_nhwc(tensor_nchw: torch.Tensor) -> np.ndarray:
    return (
        tensor_nchw.detach()
        .float()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .add(0.5)
        .byte()
        .cpu()
        .numpy()
        .transpose(0, 2, 3, 1)
    )


def save_pngs(tensor_nchw: torch.Tensor, out_dir: str | Path, *, names: list[str] | None = None) -> list[Path]:
    """Write ``[N,3,H,W]`` in [0,1] as PNG files."""
    return _save_pngs(_tensor_to_uint8_nhwc(tensor_nchw), out_dir, names)


def _save_pngs(frames, out_dir, names):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if names is not None and len(names) != len(frames):
        raise ValueError(f"names count {len(names)} does not match frames {len(frames)}")
    saved = []
    for idx, frame in enumerate(frames):
        filename = names[idx] if names is not None else f"{idx:04d}.png"
        path = out_dir / filename
        Image.fromarray(frame).save(path)
        saved.append(path)
    return saved


def open_video_writer(path, fps, *, lossless=False):
    import imageio.v2 as imageio

    return imageio.get_writer(
        str(path), fps=int(fps), codec="libx264", macro_block_size=None,
        pixelformat="yuv444p" if lossless else "yuv420p",
        output_params=["-crf", "0" if lossless else "16"],
    )


def write_frames(writer, frames, *, png_dir=None, names=None, comparison=None, rendered=None):
    """Share one uint8 CPU copy across PNG, prediction and comparison output."""
    frames = _tensor_to_uint8_nhwc(frames)
    if png_dir is not None:
        _save_pngs(frames, png_dir, names)
    for frame in frames:
        writer.append_data(frame)
    if comparison is not None:
        left = _tensor_to_uint8_nhwc(rendered)
        for render, frame in zip(left, frames, strict=True):
            comparison.append_data(np.concatenate((render, frame), axis=1))

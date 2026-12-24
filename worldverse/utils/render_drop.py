"""Explicit inference-time rendering erasure, matching training frame dropout."""
import torch


def validate_render_drop_frames(frames, num_frames):
    """Return sorted unique target indices; index zero is always the anchor."""
    if frames is None:
        return []
    if not isinstance(frames, (list, tuple)):
        raise ValueError("render_drop_frames must be a list of target frame indices")
    if any(type(frame) is not int or not 1 <= frame < num_frames for frame in frames):
        raise ValueError(
            f"render_drop_frames must contain integers in [1, {num_frames - 1}]; "
            "anchor frame 0 cannot be dropped"
        )
    if len(set(frames)) != len(frames):
        raise ValueError("render_drop_frames contains duplicate indices")
    return sorted(frames)


def apply_render_drop(inputs, frames):
    """Zero rendering channels before VAE encoding, without mutating inputs.

    Inference RenderingGuidance produces full target tensors on each SP rank. RGB
    and depth use BFHWC, while opacity and mask use BCFHW. Camera
    rays, poses, clean anchor/reference images, and prompt are untouched.
    """
    frames = validate_render_drop_frames(frames, inputs["num_frames"])
    if not frames:
        return inputs
    if inputs.get("target_frames_sharded", False):
        raise ValueError("manual render drop requires full inference target conditions")
    rgb = inputs.get("target_rgb")
    if not isinstance(rgb, torch.Tensor) or rgb.ndim != 5 or rgb.shape[-1] != 3:
        raise ValueError("manual render drop requires target_rgb [B,F,H,W,3]")
    batch, count, height, width, _ = rgb.shape
    if count != inputs["num_frames"]:
        raise ValueError("target_rgb does not match num_frames")
    conditions = (("target_rgb", 1, (batch, count, height, width, 3)),
                  ("target_depth", 1, (batch, count, height, width, 1)),
                  ("target_opacity", 2, (batch, 1, count, height, width)),
                  ("target_mask", 2, (batch, 1, count, height, width)))
    # Check all layouts before allocating any modified tensor.
    for name, _, shape in conditions:
        value = inputs.get(name)
        if value is not None and (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape):
            raise ValueError(f"{name} must have shape {shape} for manual render drop")
    output = dict(inputs)
    for name, dim, _ in conditions:
        value = inputs.get(name)
        if value is not None:
            erased = value.clone()
            erased.index_fill_(dim, torch.tensor(frames, dtype=torch.long, device=value.device), 0)
            output[name] = erased
    return output

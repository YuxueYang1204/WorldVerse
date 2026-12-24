"""Plücker ray conditioning for WorldVerse.

Express cameras relative to the first target and scale ray origins by the
scene's camera_origin_divisor. Pack full-resolution rays into the DiT patch
grid and project them into the query and key inputs in each attention block.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize_poses_to_anchor(
    poses_c2w: torch.Tensor,
    anchor_pose_c2w: torch.Tensor,
) -> torch.Tensor:
    """Return anchor-relative c2w poses while preserving metric translation scale."""
    if poses_c2w.ndim != 4 or poses_c2w.shape[-2:] != (4, 4):
        raise ValueError(f"poses_c2w must have shape [B,F,4,4], got {tuple(poses_c2w.shape)}")
    if anchor_pose_c2w.ndim == 4:
        if anchor_pose_c2w.shape[1] != 1:
            raise ValueError(f"4D anchor_pose_c2w must have shape [B,1,4,4], got {tuple(anchor_pose_c2w.shape)}")
        anchor_pose_c2w = anchor_pose_c2w[:, 0]
    if (
        anchor_pose_c2w.ndim != 3
        or anchor_pose_c2w.shape[-2:] != (4, 4)
        or anchor_pose_c2w.shape[0] != poses_c2w.shape[0]
    ):
        raise ValueError(
            f"anchor_pose_c2w must have shape [B,4,4] matching poses; got "
            f"{tuple(anchor_pose_c2w.shape)} vs {tuple(poses_c2w.shape)}"
        )

    poses = poses_c2w.float()
    anchor = anchor_pose_c2w.float()
    anchor_inv = torch.linalg.inv(anchor.double()).float()[:, None]
    return (anchor_inv @ poses).contiguous()


def normalize_target_and_reference_poses(
    target_poses_c2w: torch.Tensor,
    reference_poses_c2w: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Express all target and reference cameras in the first target camera's coordinate frame."""
    if (
        target_poses_c2w.ndim != 4
        or target_poses_c2w.shape[-2:] != (4, 4)
        or target_poses_c2w.shape[1] < 1
    ):
        raise ValueError(f"target_poses_c2w must have shape [B,F,4,4] with F>=1, got {tuple(target_poses_c2w.shape)}")
    target_frames = int(target_poses_c2w.shape[1])
    if reference_poses_c2w is None:
        combined_poses = target_poses_c2w
    else:
        if (
            reference_poses_c2w.ndim != 4
            or reference_poses_c2w.shape[-2:] != (4, 4)
            or reference_poses_c2w.shape[0] != target_poses_c2w.shape[0]
        ):
            raise ValueError(
                f"reference_poses_c2w must have shape [B,R,4,4] matching target batch; got "
                f"{tuple(reference_poses_c2w.shape)} vs {tuple(target_poses_c2w.shape)}"
            )
        combined_poses = torch.cat([target_poses_c2w, reference_poses_c2w], dim=1)

    combined_relative = normalize_poses_to_anchor(combined_poses, target_poses_c2w[:, 0])
    target_relative = combined_relative[:, :target_frames].contiguous()
    reference_relative = combined_relative[:, target_frames:].contiguous() if reference_poses_c2w is not None else None

    # Avoid accumulated inverse/matmul noise in the anchor pose.
    identity = torch.eye(4, device=target_relative.device, dtype=target_relative.dtype).view(1, 4, 4)
    target_relative[:, 0] = identity
    return target_relative, reference_relative


def scale_pose_translation(poses_c2w: torch.Tensor, divisor: float) -> torch.Tensor:
    """Divide c2w translations by ``divisor``, leaving rotation untouched."""
    if divisor <= 0:
        raise ValueError(f"divisor must be > 0, got {divisor}")
    if divisor == 1.0:
        return poses_c2w
    scaled = poses_c2w.clone()
    scaled[..., :3, 3] = scaled[..., :3, 3] / divisor
    return scaled


def camera_to_plucker_map(
    poses_c2w: torch.Tensor,
    intrinsics: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    """Build ``[direction, origin x direction]`` Plücker ray maps."""
    if poses_c2w.ndim != 4 or poses_c2w.shape[-2:] != (4, 4):
        raise ValueError(f"poses_c2w must have shape [B,F,4,4], got {tuple(poses_c2w.shape)}")
    if (
        intrinsics.ndim != 4
        or intrinsics.shape[-2:] != (3, 3)
        or intrinsics.shape[:2] != poses_c2w.shape[:2]
    ):
        raise ValueError(f"intrinsics must have shape [B,F,3,3] matching poses, got {tuple(intrinsics.shape)}")

    output_dtype = poses_c2w.dtype
    poses = poses_c2w.float()
    intrinsics = intrinsics.float()
    batch, frames = poses.shape[:2]
    device, dtype = poses.device, poses.dtype
    y, x = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype) + 0.5,
        torch.arange(width, device=device, dtype=dtype) + 0.5,
        indexing="ij",
    )
    pixels = torch.stack([x, y, torch.ones_like(x)], dim=0)
    pixels = pixels.reshape(1, 3, -1).expand(batch * frames, -1, -1)
    poses = poses.reshape(batch * frames, 4, 4)
    intrinsics = intrinsics.reshape(batch * frames, 3, 3)
    directions = poses[:, :3, :3] @ torch.linalg.solve(intrinsics, pixels)
    directions = F.normalize(directions, dim=1).reshape(batch, frames, 3, height, width)
    origins = poses[:, :3, 3].reshape(batch, frames, 3, 1, 1)
    moments = torch.cross(origins.expand_as(directions), directions, dim=2)
    return torch.cat([directions, moments], dim=2).to(output_dtype)


def pack_plucker_map(
    plucker: torch.Tensor,
    patch_height: int,
    patch_width: int,
    latent_stride: int,
) -> torch.Tensor:
    """Pack per-pixel rays hierarchically into the spatial DiT patch tokens."""
    if plucker.ndim != 5 or plucker.shape[2] != 6:
        raise ValueError(f"plucker must have shape [B,F,6,H,W], got {tuple(plucker.shape)}")
    batch, frames, channels, height, width = plucker.shape
    latent_stride = int(latent_stride)
    if latent_stride < 1:
        raise ValueError("latent_stride must be positive")
    if height % latent_stride != 0 or width % latent_stride != 0:
        raise ValueError(f"ray map {height}x{width} is not divisible by latent stride {latent_stride}")
    latent_height = height // latent_stride
    latent_width = width // latent_stride
    if latent_height % patch_height != 0 or latent_width % patch_width != 0:
        raise ValueError(
            f"latent ray grid {latent_height}x{latent_width} is not divisible by patch grid {patch_height}x{patch_width}"
        )
    patch_stride_y = latent_height // patch_height
    patch_stride_x = latent_width // patch_width
    packed = plucker.reshape(
        batch,
        frames,
        channels,
        latent_height,
        latent_stride,
        latent_width,
        latent_stride,
    )
    packed = packed.permute(0, 1, 3, 5, 2, 4, 6).contiguous()
    packed = packed.reshape(
        batch,
        frames,
        latent_height,
        latent_width,
        channels * latent_stride * latent_stride,
    )
    packed = packed.reshape(
        batch,
        frames,
        patch_height,
        patch_stride_y,
        patch_width,
        patch_stride_x,
        channels * latent_stride * latent_stride,
    )
    packed = packed.permute(0, 1, 2, 4, 6, 3, 5).contiguous()
    return packed.reshape(
        batch,
        frames * patch_height * patch_width,
        channels * latent_stride * latent_stride * patch_stride_y * patch_stride_x,
    )


def _normalize_block_ids(value, num_blocks: int) -> set[int]:
    if value is None or value == "all":
        return set(range(num_blocks))
    if isinstance(value, str):
        value = [item for item in value.split(",") if item.strip()]
    if not isinstance(value, Sequence):
        raise TypeError("inject_block_ids must be 'all' or a sequence of integers")
    block_ids = {int(item) for item in value}
    invalid = sorted(block_id for block_id in block_ids if block_id < 0 or block_id >= num_blocks)
    if invalid:
        raise ValueError(f"invalid camera inject block ids {invalid}; num_blocks={num_blocks}")
    return block_ids


def configure_plucker_conditioning(
    dit: nn.Module,
    *,
    ray_pack_stride: int = 16,
    latent_stride: int = 8,
    inject_block_ids="all",
) -> nn.Module:
    """Attach Plücker ray projections to the query and key inputs of DiT blocks."""
    pack_stride = int(ray_pack_stride)
    latent_stride = int(latent_stride)
    if pack_stride < 1:
        raise ValueError(f"ray_pack_stride must be >= 1, got {pack_stride}")
    if latent_stride < 1 or pack_stride % latent_stride != 0:
        raise ValueError(
            f"latent_stride must be a positive divisor of ray_pack_stride, got {latent_stride} vs {pack_stride}"
        )
    dit.plucker_conditioning = True
    dit.camera_latent_stride = latent_stride
    token_dim = 6 * pack_stride * pack_stride

    block_ids = _normalize_block_ids(inject_block_ids, len(dit.blocks))
    for block_id, block in enumerate(dit.blocks):
        if block_id not in block_ids:
            continue
        block_device = next(block.parameters()).device
        block_dtype = next(block.parameters()).dtype
        block.camera_qk_proj = nn.Linear(token_dim, block.dim, bias=False).to(
            device=block_device, dtype=block_dtype
        )
        if not block.camera_qk_proj.weight.is_meta:
            nn.init.zeros_(block.camera_qk_proj.weight)
    return dit

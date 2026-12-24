"""Rank-Based Rotary Positional Encoding (RankRoPE) for WorldVerse.

Encodes 6D camera pose ranks (x, y, z, d_x, d_y, d_z) into the temporal rotary
pairs of 3D RoPE via cyclic allocation while preserving spatial rotary pairs.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from .camera_plucker import normalize_target_and_reference_poses


@dataclass(frozen=True)
class RankRoPEConfig:
    backbone_quotas: tuple[int, ...] = (4, 2, 4, 4, 4, 4)
    control_branch_quotas: tuple[int, ...] = (2, 2, 2, 2, 2, 2)
    position_scale: float = 1.0
    direction_scale: float = 1.0
    eps_xyz: float = 1e-5
    eps_dir: float = 1e-5

    def __post_init__(self):
        for name in ("position_scale", "direction_scale"):
            value = float(getattr(self, name))
            if value != 1.0:
                raise ValueError(f"RankRoPE requires {name}=1.0, got {value}")
            object.__setattr__(self, name, value)
        for name in ("eps_xyz", "eps_dir"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"rank_rope.{name} must be finite and positive")
            object.__setattr__(self, name, value)
        for name in ("backbone_quotas", "control_branch_quotas"):
            values = tuple(getattr(self, name))
            if len(values) != 6 or any(type(x) is not int or x < 1 for x in values):
                raise ValueError(f"rank_rope.{name} must be six positive integers, got {values!r}")
            object.__setattr__(self, name, values)


def rank_camera_coordinates(coordinates: torch.Tensor, eps_xyz: float, eps_dir: float, *, anchor_index: int = 0) -> torch.Tensor:
    """Greedy bounded-span grouping per sample and pose axis, centered at ``anchor_index``."""
    values, order = coordinates.double().sort(dim=1)
    eps = values.new_tensor([eps_xyz] * 3 + [eps_dir] * 3)
    group_min = values[:, 0]
    rank = torch.zeros_like(group_min, dtype=torch.int64)
    sorted_ranks = torch.empty_like(order)
    sorted_ranks[:, 0] = rank
    for frame in range(1, values.shape[1]):
        start_group = values[:, frame] - group_min > eps
        rank = rank + start_group.to(torch.int64)
        group_min = torch.where(start_group, values[:, frame], group_min)
        sorted_ranks[:, frame] = rank
    ranks = torch.empty_like(sorted_ranks).scatter_(1, order, sorted_ranks)
    return ranks - ranks[:, anchor_index : anchor_index + 1]


def rank_rope_features(
    target_poses: torch.Tensor,
    reference_poses: torch.Tensor | None,
    divisor: float,
    config: RankRoPEConfig,
    *,
    apply_rank: bool = True,
):
    """Compute anchor-relative 6D pose vectors or signed INT64 pose ranks."""
    divisor = float(divisor)
    if not math.isfinite(divisor) or divisor <= 0:
        raise ValueError("camera_origin_divisor must be finite and positive")
    for poses in (target_poses, reference_poses):
        if poses is not None and not torch.isfinite(poses).all():
            raise ValueError("RankRoPE poses contain NaN or Inf")

    with torch.autocast(device_type=target_poses.device.type, enabled=False):
        target, reference = normalize_target_and_reference_poses(target_poses, reference_poses)
        position_multiplier = config.position_scale / divisor

        def pose_vectors(poses):
            if poses is None:
                return None
            position = poses[..., :3, 3] * position_multiplier
            direction = F.normalize(poses[..., :3, 2], dim=-1) * config.direction_scale
            result = torch.cat((position, direction), dim=-1)
            if not torch.isfinite(result).all():
                raise ValueError("RankRoPE pose vectors contain NaN or Inf")
            return result

        target_features, reference_features = pose_vectors(target), pose_vectors(reference)
        combined = target_features
        source_poses = target_poses
        if reference_features is not None:
            combined = torch.cat((combined, reference_features), dim=1)
            source_poses = torch.cat((source_poses, reference_poses), dim=1)
        anchor_copies = (source_poses == target_poses[:, :1]).all(dim=-1).all(dim=-1)
        combined = torch.where(anchor_copies[..., None], combined[:, :1], combined)
        ranks = rank_camera_coordinates(combined, config.eps_xyz, config.eps_dir) if apply_rank else combined
        target_frames = target_features.shape[1]
        return ranks[:, :target_frames], ranks[:, target_frames:] if reference_features is not None else None


class RankRoPE:
    """Map signed INT64 pose ranks to temporal rotary channels using cyclic allocation."""

    def __init__(self, quotas: tuple[int, ...], temporal_pairs: int):
        if sum(quotas) != temporal_pairs:
            raise ValueError(
                f"RankRoPE quota sum {sum(quotas)} disagrees with model temporal pairs {temporal_pairs}"
            )
        self.assignment = tuple(
            axis for turn in range(max(quotas)) for axis, count in enumerate(quotas) if turn < count
        )

    def temporal_freqs(self, features: torch.Tensor, frame_count: int, dtype: torch.dtype) -> torch.Tensor:
        if features.dtype != torch.int64:
            raise ValueError("RankRoPE expects INT64 pose ranks")
        if features.ndim != 3 or features.shape != (1, frame_count, 6):
            raise ValueError(f"RankRoPE expects pose ranks [1, {frame_count}, 6], got {tuple(features.shape)}")
        ranks = features[0, :, self.assignment].double()
        count = len(self.assignment)
        exponent = torch.arange(count, device=features.device, dtype=torch.float64) / count
        phase = ranks * (1.0 / (10000.0 ** exponent))
        return torch.polar(torch.ones_like(phase), phase).to(dtype=dtype)


def configure_rank_rope(module, config: RankRoPEConfig, *, control: bool = False):
    quotas = config.control_branch_quotas if control else config.backbone_quotas
    module.rank_rope = RankRoPE(quotas, module.freqs[0].shape[-1])

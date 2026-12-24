"""Lightweight control branch for unified 3D rendering guidance and target Plücker rays."""

import torch
import torch.nn as nn

from ..utils.inference_cache import project
from .wan_dit import DiTBlock, precompute_freqs_cis_3d


class ControlAttentionBlock(DiTBlock):
    """Project rendering features into a residual for the corresponding DiT block."""

    def __init__(
        self,
        has_image_input,
        dim,
        num_heads,
        ffn_dim,
        eps=1e-6,
        block_id=0,
        output_dim=None,
    ):
        super().__init__(has_image_input, dim, num_heads, ffn_dim, eps=eps)
        self.block_id = block_id
        if block_id == 0:
            self.before_proj = nn.Linear(self.dim, self.dim)
        self.after_proj = nn.Linear(
            self.dim,
            self.dim if output_dim is None else int(output_dim),
        )

    def forward(
        self,
        c,
        x,
        context,
        t_mod,
        freqs,
        camera_tokens=None,
        reference_t_mod=None,
        reference_token_count=0,
        ar_call=None,
    ):
        if self.block_id == 0:
            c = self.before_proj(c)
            if x is not None:
                c = c + x
        c = super().forward(
            c,
            context,
            t_mod,
            freqs,
            camera_tokens,
            reference_t_mod,
            reference_token_count,
            ar_call,
        )
        return self.after_proj(c), c


class RenderingControlBranch(nn.Module):
    """Inject unified 3D rendering guidance into the target tokens of the DiT."""

    def __init__(
        self,
        control_layers=tuple(range(20)),
        rgb_latent_dim=16,
        depth_latent_dim=16,
        use_depth_latents=True,
        scalar_proj_dim=256,
        scalar_spatial_stride=8,
        patch_size=(1, 2, 2),
        has_image_input=True,
        dim=1024,
        backbone_dim=5120,
        use_backbone_input=True,
        num_heads=16,
        ffn_dim=4096,
        eps=1e-6,
        camera_condition=True,
        camera_token_dim=1536,
    ):
        super().__init__()
        if patch_size[0] != 1:
            raise ValueError(f"The rendering control branch requires temporal patch size 1, got {patch_size}")
        self.control_layers = tuple(control_layers)
        self.control_layers_mapping = {
            layer_id: hint_id for hint_id, layer_id in enumerate(self.control_layers)
        }
        self.camera_condition = bool(camera_condition)
        self.use_depth_latents = bool(use_depth_latents)
        self.use_backbone_input = bool(use_backbone_input)
        self.backbone_dim = int(dim if backbone_dim is None else backbone_dim)
        self.freqs = precompute_freqs_cis_3d(dim // num_heads)
        self.backbone_input_proj = None
        if self.use_backbone_input:
            self.backbone_input_proj = (
                nn.Identity() if self.backbone_dim == dim else nn.Linear(self.backbone_dim, dim)
            )
        self.context_proj = (
            nn.Identity() if self.backbone_dim == dim else nn.Linear(self.backbone_dim, dim)
        )
        self.timestep_proj = (
            nn.Identity() if self.backbone_dim == dim else nn.Linear(self.backbone_dim, dim)
        )
        self.control_blocks = nn.ModuleList(
            [
                ControlAttentionBlock(
                    has_image_input,
                    dim,
                    num_heads,
                    ffn_dim,
                    eps,
                    block_id=block_id,
                    output_dim=self.backbone_dim,
                )
                for block_id in self.control_layers
            ]
        )

        scalar_spatial_stride = int(scalar_spatial_stride)
        if scalar_spatial_stride <= 0:
            raise ValueError("scalar_spatial_stride must be positive")
        groups = max(scalar_proj_dim // 8, 1)
        self.scalar_embedding = nn.Sequential(
            nn.Conv3d(
                2,  # opacity and keep mask
                scalar_proj_dim,
                kernel_size=(1, scalar_spatial_stride, scalar_spatial_stride),
                stride=(1, scalar_spatial_stride, scalar_spatial_stride),
            ),
            nn.GroupNorm(groups, scalar_proj_dim),
            nn.SiLU(),
        )
        self.control_patch_embedding = nn.Conv3d(
            (rgb_latent_dim + (depth_latent_dim if self.use_depth_latents else 0) + scalar_proj_dim),
            dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

        if self.camera_condition:
            for block in self.control_blocks:
                block.camera_qk_proj = nn.Linear(int(camera_token_dim), dim, bias=False)

    def _embed_geometry(
        self,
        target_rgb_latents,
        target_depth_latents,
        target_opacity,
        target_mask,
        framewise: bool,
    ):
        batch, _, frames, _, _ = target_rgb_latents.shape
        scalars = torch.cat((target_opacity, target_mask), dim=1)
        if not framewise:
            scalar_latents = self.scalar_embedding(scalars)
        else:
            # Normalize each frame independently so future conditions do not couple into history.
            flat = scalars.permute(0, 2, 1, 3, 4).flatten(0, 1).unsqueeze(2)
            embedded = self.scalar_embedding(flat).squeeze(2)
            scalar_latents = embedded.unflatten(0, (batch, frames)).permute(0, 2, 1, 3, 4)
        latent_conditions = [target_rgb_latents]
        if self.use_depth_latents:
            if target_depth_latents is None:
                raise ValueError("depth-enabled control branch requires target_depth_latents")
            if target_depth_latents.shape != target_rgb_latents.shape:
                raise ValueError(
                    f"target depth and RGB latents must have identical shapes, "
                    f"got depth={tuple(target_depth_latents.shape)} and rgb={tuple(target_rgb_latents.shape)}"
                )
            latent_conditions.append(target_depth_latents)
        latent_conditions.append(scalar_latents)
        return self.control_patch_embedding(torch.cat(latent_conditions, dim=1))

    def forward(
        self,
        x,
        target_rgb_latents,
        target_opacity,
        target_mask,
        context,
        t_mod,
        freqs,
        target_depth_latents=None,
        camera_tokens=None,
        sequence_parallel_group=None,
        ar_calls=None,
    ):
        batch, _, frames, _, _ = target_rgb_latents.shape
        control = project(
            "geometry",
            self._embed_geometry,
            target_rgb_latents,
            target_depth_latents,
            target_opacity,
            target_mask,
            ar_calls is not None,
        )
        if control.shape[2] != frames:
            raise ValueError(
                f"control branch temporal patching must preserve frame count, "
                f"got input frames={frames}, output={tuple(control.shape)}"
            )
        patches = control.shape[3] * control.shape[4]
        control = control.flatten(2).transpose(1, 2)
        token_count = frames * patches
        if control.shape[1] != token_count:
            raise ValueError(f"control branch token count mismatch: {control.shape[1]} vs {token_count}")
        if sequence_parallel_group is not None:
            from ..utils.sequence_parallel import split_sequence

            control = split_sequence(control, sequence_parallel_group)
        if x.shape[1] != control.shape[1]:
            raise ValueError(f"target tokens must match control tokens: x={x.shape[1]}, control={control.shape[1]}")
        if freqs.shape[0] != control.shape[1]:
            raise ValueError(f"control RoPE length must match local token count, got {freqs.shape[0]} vs {control.shape[1]}")

        control_camera_tokens = None
        if self.camera_condition:
            if camera_tokens is None:
                raise ValueError("camera-conditioned control branch requires camera tokens")
            if camera_tokens.shape[:2] != (batch, control.shape[1]):
                raise ValueError(
                    f"control camera tokens must match target sequence, "
                    f"got {tuple(camera_tokens.shape)} vs ({batch}, {control.shape[1]}, C)"
                )
            control_camera_tokens = camera_tokens

        x = self.backbone_input_proj(x) if self.backbone_input_proj is not None else None
        context = project("condition", self.context_proj, context)
        t_mod = self.timestep_proj(t_mod)
        control_state = control
        hints = []
        for block_index, block in enumerate(self.control_blocks):
            hint, control_state = block(
                control_state,
                x,
                context,
                t_mod,
                freqs,
                control_camera_tokens,
                None,
                0,
                None if ar_calls is None else ar_calls[block_index],
            )
            hints.append(hint)
        return tuple(hints)

"""WorldVerse inference pipeline for bidirectional and autoregressive generation."""
from __future__ import annotations

import math

from einops import rearrange
import torch
from tqdm import tqdm

from ..core.vram.initialization import skip_model_initialization
from ..diffusion.base_pipeline import BasePipeline, PipelineUnit
from ..diffusion.flow_match import FlowMatchScheduler
from ..diffusion.pdd import setup_pdd_head
from ..geometry.gs_renderer import load_external_gaussian_splats, render_external_gaussian_splats
from ..models.ar_attention import ARLayerCall, configure_ar, time_segments
from ..models.camera_plucker import (
    camera_to_plucker_map,
    configure_plucker_conditioning,
    normalize_target_and_reference_poses,
    pack_plucker_map,
    scale_pose_translation,
)
from ..models.camera_rope import (
    RankRoPEConfig,
    configure_rank_rope,
    rank_camera_coordinates,
    rank_rope_features,
)
from ..models.controller import RenderingControlBranch
from ..models.wan_dit import (
    DEFAULT_ATTENTION_BACKEND,
    SAGE_ATTN_AVAILABLE,
    SELF_ATTENTION_BACKENDS,
    WanModel,
    enable_self_attention_backend,
    sinusoidal_embedding_1d,
)
from ..models.wan_text_encoder import HuggingfaceTokenizer
from ..utils.inference_cache import inference_request, project, projection_scope, release_projections
from ..utils.render_drop import apply_render_drop, validate_render_drop_frames
from .checkpoint import architecture, checkpoint_mode, load_components, read_denoiser, read_manifest


def _rescale_01_to_neg1_pos1(x: torch.Tensor) -> torch.Tensor:
    return x * 2.0 - 1.0


def _decode_rgb(pipe, latents: torch.Tensor) -> torch.Tensor:
    """Decode independent frames and return contiguous ``[B,F,3,H,W]`` RGB in ``[0,1]``."""
    lite = getattr(pipe, "light_decoder", None)
    if lite is None:
        pipe.load_models_to_device(("vae",))

        def decode(frames):
            return pipe.vae.decode_framewise(frames, device=pipe.device)
    else:
        from ..utils.inference_options import decode_independent_frames

        pipe.load_models_to_device(("light_decoder",))

        def decode(frames):
            return decode_independent_frames(lite, frames)

    latents = latents.to(pipe.torch_dtype)
    if pipe.sequence_parallel_group is None:
        video = decode(latents)
    else:
        from ..utils.sequence_parallel import inference_framewise

        video = inference_framewise(decode, latents, pipe.sequence_parallel_group)
    video = (video.float().clamp(-1.0, 1.0) + 1.0) * 0.5
    return video.permute(0, 2, 1, 3, 4).contiguous()


def _resolve_camera_condition_kwargs(config: dict, spatial_stride: int, patch_size) -> dict:
    config = dict(config or {})
    patch_height, patch_width = int(patch_size[1]), int(patch_size[2])
    if patch_height != patch_width:
        raise ValueError(f"WorldVerse requires equal spatial DiT patch strides, got {patch_size}")
    expected_pack_stride = int(spatial_stride) * patch_height
    config.setdefault("ray_pack_stride", expected_pack_stride)
    config.setdefault("latent_stride", int(spatial_stride))
    configured_pack_stride = int(config["ray_pack_stride"])
    configured_latent_stride = int(config["latent_stride"])
    if configured_pack_stride != expected_pack_stride or configured_latent_stride != int(spatial_stride):
        raise ValueError(
            "camera strides must match loaded VAE and DiT: "
            f"expected latent_stride={spatial_stride}, ray_pack_stride={expected_pack_stride}; "
            f"got latent_stride={configured_latent_stride}, ray_pack_stride={configured_pack_stride}"
        )
    return config


# ============================================================
# Inference PipelineUnits
# ============================================================


class WorldVerse_ShapeChecker(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("height", "width", "num_frames"),
            output_params=("height", "width", "num_frames"),
        )

    def process(self, pipe, height, width, num_frames):
        height, width, num_frames = pipe.check_resize_height_width(height, width, num_frames)
        return {"height": height, "width": width, "num_frames": num_frames}


class WorldVerse_PromptEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            seperate_cfg=True,
            input_params_posi={"prompt": "prompt"},
            input_params_nega={"prompt": "negative_prompt"},
            output_params=("context",),
            onload_model_names=("text_encoder",),
        )

    def encode_prompt(self, pipe, prompt):
        ids, mask = pipe.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(pipe.device)
        mask = mask.to(pipe.device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        prompt_emb = pipe.text_encoder(ids, mask)
        for i, v in enumerate(seq_lens):
            prompt_emb[:, v:] = 0
        return prompt_emb

    def process(self, pipe, prompt) -> dict:
        pipe.load_models_to_device(self.onload_model_names)
        return {"context": self.encode_prompt(pipe, prompt)}


class WorldVerse_ImageEmbedderCLIP(PipelineUnit):
    """Encode the anchor view with Wan2.1-I2V's frozen OpenCLIP image encoder."""

    def __init__(self):
        super().__init__(
            input_params=("first_frame_image",),
            onload_model_names=("image_encoder",),
        )

    def process(self, pipe, first_frame_image=None):
        if pipe.image_encoder is None:
            raise ValueError("WorldVerse requires the CLIP image encoder")
        if first_frame_image is None:
            raise ValueError("WorldVerse requires first_frame_image")
        anchor = first_frame_image[:, 0] if first_frame_image.ndim == 5 else first_frame_image
        if anchor.ndim != 4 or anchor.shape[1] != 3:
            raise ValueError(f"first_frame_image must have shape [B,3,H,W], got {tuple(anchor.shape)}")
        pipe.load_models_to_device(self.onload_model_names)
        anchor = anchor.to(device=pipe.device, dtype=pipe.torch_dtype) * 2.0 - 1.0
        clip_feature = pipe.image_encoder.encode_image([anchor])
        return {"clip_feature": clip_feature.to(device=pipe.device, dtype=pipe.torch_dtype)}


class _RenderWindow:
    """Retain frame-local guidance only while its global frame ID is in the AR window."""

    def __init__(self):
        self.frames = {}

    def advance(self, ids):
        # Each window consists of a cached prefix followed by one new chunk.
        self.frames = {i: self.frames[i] for i in ids if i in self.frames}
        self.new_ids = ids[len(self.frames):]
        self.frames.update((i, {}) for i in self.new_ids)
        return self.new_ids

    def append(self, name, values, dim):
        # Only unbind the new chunk. Views into a concatenated window would
        # keep evicted chunks alive through their shared storage.
        for idx, frame in zip(self.new_ids, values.unbind(dim), strict=True):
            self.frames[idx][name] = frame
        if len(self.frames) == len(self.new_ids):
            return values
        return torch.stack([frame[name] for frame in self.frames.values()], dim=dim)


class WorldVerse_RenderingGuidance(PipelineUnit):
    """Prepare 3D rendering guidance from pre-rendered arrays, online 3DGS rendering, or zeros (camera-only)."""

    def __init__(self, *, include_depth=True):
        super().__init__(input_params=(
            "target_poses", "target_intrs", "height", "width", "splats",
            "rendered_rgb", "rendered_depth", "rendered_opacity", "rendered_mask", "render_window",
        ))
        self.include_depth = include_depth

    def process(self, pipe, target_poses, target_intrs, height, width, splats=None,
                rendered_rgb=None, rendered_depth=None, rendered_opacity=None, rendered_mask=None, render_window=None):
        if render_window is not None:
            count = len(render_window.new_ids)
            target_poses, target_intrs = target_poses[:, -count:], target_intrs[:, -count:]
        batch, frames = target_poses.shape[:2]
        device, dtype = pipe.device, pipe.torch_dtype
        shape = (batch, frames, 1, height, width)
        if splats is not None:
            if rendered_rgb is not None:
                raise ValueError("Specify only one rendering source")
            maps = render_external_gaussian_splats(splats, target_poses.float(), target_intrs, height, width)
            rendered_rgb, rendered_depth, rendered_opacity = (
                maps[key].movedim(-1, 2) for key in ("rgb", "depth", "alpha")
            )
        elif rendered_rgb is None:
            rendered_depth = rendered_opacity = torch.zeros(shape, device=device, dtype=dtype)
            rendered_rgb = rendered_depth.expand(-1, -1, 3, -1, -1)
        if rendered_mask is None:
            rendered_mask = torch.zeros(shape, device=device, dtype=dtype)

        def checked(value, name, channels=1):
            expected = (batch, frames, channels, height, width)
            if value is None or value.shape != expected:
                raise ValueError(f"Expected rendered {name} of shape {expected}")
            value = value.to(device=device, dtype=dtype)
            if not torch.isfinite(value).all() or value.min() < 0 or (name != "depth" and value.max() > 1):
                raise ValueError(f"Invalid rendered {name} values")
            return value

        result = {
            "target_rgb": checked(rendered_rgb, "rgb", 3).movedim(2, -1).contiguous(),
            "target_opacity": checked(rendered_opacity, "opacity").transpose(1, 2).contiguous(),
            "target_mask": checked(rendered_mask, "mask").transpose(1, 2).contiguous(),
        }
        if self.include_depth:
            result["target_depth"] = checked(rendered_depth, "depth").movedim(2, -1).contiguous()
        if render_window is not None:
            for key, value in result.items():
                dim = 2 if key in ("target_mask", "target_opacity") else 1
                result[key] = render_window.append(key, value, dim)
        return result


class WorldVerse_CameraRayEmbedder(PipelineUnit):
    """Build anchor-relative pixel-resolution Plücker ray maps for DiT and the control branch."""

    def __init__(self):
        super().__init__(
            input_params=(
                "target_poses",
                "target_intrs",
                "height",
                "width",
                "reference_poses",
                "reference_intrs",
                "reference_plucker",
                "camera_origin_divisor",
            ),
        )

    def process(
        self,
        pipe,
        target_poses,
        target_intrs,
        height,
        width,
        reference_poses=None,
        reference_intrs=None,
        camera_origin_divisor=1.0,
        reference_plucker=None,
    ):
        if not getattr(getattr(pipe, "dit", None), "plucker_conditioning", False):
            return {}
        if target_poses is None or target_intrs is None:
            return {}
        target_rel, ref_rel = normalize_target_and_reference_poses(
            target_poses, reference_poses if reference_plucker is None else None
        )
        divisor = float(camera_origin_divisor or 1.0)
        target_rel = scale_pose_translation(target_rel, divisor)
        target_plucker = camera_to_plucker_map(target_rel, target_intrs, height, width).to(
            dtype=pipe.torch_dtype, device=pipe.device
        )
        out = {"target_plucker": target_plucker}
        if ref_rel is not None:
            if reference_intrs is None:
                raise ValueError("reference_poses require reference_intrs")
            ref_rel = scale_pose_translation(ref_rel, divisor)
            out["reference_plucker"] = camera_to_plucker_map(ref_rel, reference_intrs, height, width).to(
                dtype=pipe.torch_dtype, device=pipe.device
            )
        return out


class WorldVerse_RankRoPE(PipelineUnit):
    """Compute anchor-relative 6D pose vectors and joint pose ranks for RankRoPE."""

    def __init__(self):
        super().__init__(input_params=("target_poses", "reference_poses", "camera_origin_divisor"))

    def process(self, pipe, target_poses, reference_poses=None, camera_origin_divisor=1.0):
        config = pipe.rank_rope_config
        target, reference = rank_rope_features(
            target_poses, reference_poses, camera_origin_divisor, config, apply_rank=False
        )
        combined = target if reference is None else torch.cat((target, reference), dim=1)
        ranks = rank_camera_coordinates(combined, config.eps_xyz, config.eps_dir)
        count = target.shape[1]
        return {
            "target_camera_features": ranks[:, :count],
            "reference_camera_features": None if reference is None else ranks[:, count:],
            "target_camera_coordinates": target,
            "reference_camera_coordinates": reference,
        }


class WorldVerse_FramewiseVAEEncoder(PipelineUnit):
    """Frame-wise causal VAE encoding (no temporal compression) with SP frame sharding."""

    def __init__(
        self,
        use_depth_latents: bool = True,
        frame_batch_size: int = 1,
        depth_percentile: float = 0.98,
        depth_opacity_threshold: float = 0.5,
        depth_max_samples: int = 1_000_000,
    ):
        self.use_depth_latents = bool(use_depth_latents)
        self.frame_batch_size = int(frame_batch_size)
        self.depth_percentile = float(depth_percentile)
        self.depth_opacity_threshold = float(depth_opacity_threshold)
        self.depth_max_samples = int(depth_max_samples)
        super().__init__(
            input_params=(
                "target_rgb",
                "target_depth",
                "target_opacity",
                "reference_latents",
                "first_frame_latents",
                "blank_latents",
                "black_latents",
                "num_frames",
                "render_window",
            ),
            onload_model_names=("vae",),
        )

    def _encode_local(self, pipe, x_bc01: torch.Tensor) -> torch.Tensor:
        if self.frame_batch_size == 1:
            return pipe.vae.encode_framewise(x_bc01, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
        batch, channels, frames, height, width = x_bc01.shape
        chunks = []
        for start in range(0, frames, self.frame_batch_size):
            stop = min(start + self.frame_batch_size, frames)
            frame_batch = (
                x_bc01[:, :, start:stop]
                .permute(0, 2, 1, 3, 4)
                .reshape(batch * (stop - start), channels, 1, height, width)
                .contiguous()
            )
            encoded = pipe.vae.encode_framewise(frame_batch, device=pipe.device)
            encoded = (
                encoded[:, :, 0]
                .reshape(batch, stop - start, encoded.shape[1], encoded.shape[3], encoded.shape[4])
                .permute(0, 2, 1, 3, 4)
            )
            chunks.append(encoded)
        return torch.cat(chunks, dim=2).to(dtype=pipe.torch_dtype, device=pipe.device)

    def _encode_framewise(self, pipe, x_bc01: torch.Tensor) -> torch.Tensor:
        group = getattr(pipe, "sequence_parallel_group", None)
        if group is not None:
            from ..utils.sequence_parallel import inference_framewise

            return inference_framewise(lambda frames: self._encode_local(pipe, frames), x_bc01, group)
        return self._encode_local(pipe, x_bc01)

    def _depth_scales(self, depth, opacity):
        scales = []
        for b in range(depth.shape[0]):
            depth_vals = depth[b, 0].float()
            valid = torch.isfinite(depth_vals) & (depth_vals > 0)
            if opacity is not None:
                op_vals = opacity[b, 0].float()
                valid = valid & torch.isfinite(op_vals) & (op_vals > self.depth_opacity_threshold)
            vals = depth_vals[valid]
            if vals.numel() == 0:
                scales.append(depth_vals.new_tensor(1.0))
                continue
            if vals.numel() > self.depth_max_samples:
                step = math.ceil(vals.numel() / self.depth_max_samples)
                vals = vals[::step][: self.depth_max_samples]
            try:
                scale = torch.quantile(vals, self.depth_percentile)
            except RuntimeError:
                rank = max(1, math.ceil(self.depth_percentile * vals.numel()))
                scale = vals.kthvalue(rank).values
            scales.append(scale.clamp_min(1e-6))
        return torch.stack(scales)

    def encode_inputs(self, pipe, first_frame_image, reference_images, *, camera_only=False):
        """Encode the fixed images once, even for a many-window rollout."""
        pipe.load_models_to_device(self.onload_model_names)
        anchor = first_frame_image.unsqueeze(1) if first_frame_image.ndim == 4 else first_frame_image
        if anchor.ndim != 5 or anchor.shape[1:3] != (1, 3):
            raise ValueError("first_frame_image must be [B,3,H,W] or [B,1,3,H,W]")
        anchor = anchor.transpose(1, 2).contiguous()
        out = {}
        if reference_images is not None:
            refs = reference_images.transpose(1, 2).contiguous()
            out["reference_latents"] = self._encode_framewise(pipe, _rescale_01_to_neg1_pos1(refs))
        out["first_frame_latents"] = self._encode_framewise(pipe, _rescale_01_to_neg1_pos1(anchor))
        out["blank_latents"] = self._encode_framewise(pipe, torch.zeros_like(anchor))
        if camera_only:
            # A black rendering is -1 in VAE space, distinct from I2V padding.
            black = torch.full_like(anchor, -1, device=pipe.device, dtype=pipe.torch_dtype)
            out["black_latents"] = self._encode_framewise(pipe, black)
        return out

    def process(self, pipe, target_rgb, target_depth, target_opacity, reference_latents,
                first_frame_latents, blank_latents, num_frames, render_window=None, black_latents=None):
        out = {}
        target_cond = torch.cat(
            [first_frame_latents, blank_latents.expand(-1, -1, num_frames - 1, -1, -1)], dim=2
        )
        img_cond = target_cond if reference_latents is None else torch.cat([reference_latents, target_cond], dim=2)
        ref_count = 0 if reference_latents is None else reference_latents.shape[2]
        known_mask = img_cond.new_zeros(img_cond.shape[0], 4, img_cond.shape[2], img_cond.shape[3], img_cond.shape[4])
        known_mask[:, :, : ref_count + 1] = 1
        out["i2v_condition"] = torch.cat([known_mask, img_cond], dim=1)

        if black_latents is not None:
            # Both zero RGB and invalid depth map to -1 in the VAE input space.
            out["target_rgb_latents"] = black_latents.expand(-1, -1, num_frames, -1, -1)
            if self.use_depth_latents:
                out["target_depth_latents"] = out["target_rgb_latents"]
            return out

        pipe.load_models_to_device(self.onload_model_names)
        if target_rgb is not None:
            # RGB is frame-local. Depth must be normalized and encoded again
            # for the whole window, since its scale depends on the history.
            if render_window is not None:
                target_rgb = target_rgb[:, -len(render_window.new_ids):]
            v = _rescale_01_to_neg1_pos1(target_rgb.permute(0, 4, 1, 2, 3).contiguous())
            rgb_latents = self._encode_framewise(pipe, v)
            if render_window is not None:
                rgb_latents = render_window.append("target_rgb_latents", rgb_latents, dim=2)
            out["target_rgb_latents"] = rgb_latents

        if self.use_depth_latents:
            if target_depth is None:
                raise ValueError("use_depth_latents requires target_depth")
            depth = target_depth.permute(0, 4, 1, 2, 3).contiguous()
            depth_scale = self._depth_scales(depth, target_opacity)
            valid_depth = torch.isfinite(depth) & (depth > 0)
            if target_opacity is not None:
                valid_depth = valid_depth & torch.isfinite(target_opacity) & (target_opacity > self.depth_opacity_threshold)
            depth = torch.where(valid_depth, depth, torch.zeros_like(depth))
            depth = (depth / depth_scale[:, None, None, None, None]).clamp(0.0, 1.0)
            depth = depth.repeat(1, 3, 1, 1, 1) * 2.0 - 1.0
            out["target_depth_latents"] = self._encode_framewise(
                pipe, depth.to(dtype=pipe.torch_dtype, device=pipe.device)
            )

        return out


class WorldVerse_NoiseInitializer(PipelineUnit):
    """Allocate frame-wise latent Gaussian noise [1, z_dim, num_frames, H/stride, W/stride]."""

    def __init__(self):
        super().__init__(input_params=("height", "width", "num_frames", "seed", "rand_device"))

    def process(self, pipe, height, width, num_frames, seed, rand_device):
        z_dim = pipe.vae.z_dim
        f_h = height // pipe.vae.upsampling_factor
        f_w = width // pipe.vae.upsampling_factor
        noise = pipe.generate_noise((1, z_dim, num_frames, f_h, f_w), seed=seed, rand_device=rand_device)
        return {"noise": noise}


# ============================================================
# WorldVersePipeline
# ============================================================


class WorldVersePipeline(BasePipeline):
    """Bidirectional (WorldVerse) and 4-step autoregressive (WorldVerse-AR) inference pipeline."""

    def __init__(
        self,
        device=None,
        torch_dtype=torch.bfloat16,
        render_opacity_threshold: float = 0.5,
        camera_condition_kwargs: dict | None = None,
        use_depth_latents: bool = True,
        vae_frame_batch_size: int = 1,
        sequence_parallel_group=None,
        rank_rope_config: RankRoPEConfig | None = None,
    ):
        super().__init__(device=device, torch_dtype=torch_dtype)
        self.scheduler = FlowMatchScheduler()
        self.rank_rope_config = rank_rope_config or RankRoPEConfig()
        self.tokenizer: HuggingfaceTokenizer = None
        self.text_encoder = None
        self.dit = None
        self.vae = None
        self.image_encoder = None
        self.control_branch = None
        self.pdd_config = None
        self.ar_config = None
        self.use_depth_latents = bool(use_depth_latents)
        self.sequence_parallel_group = sequence_parallel_group
        self.camera_condition_kwargs = dict(camera_condition_kwargs or {})
        self.in_iteration_models = ("dit", "control_branch")

        self.units = [
            WorldVerse_ShapeChecker(),
            WorldVerse_PromptEmbedder(),
            WorldVerse_ImageEmbedderCLIP(),
            WorldVerse_RenderingGuidance(
                include_depth=self.use_depth_latents,
            ),
            WorldVerse_CameraRayEmbedder(),
            WorldVerse_RankRoPE(),
            WorldVerse_FramewiseVAEEncoder(
                use_depth_latents=self.use_depth_latents,
                frame_batch_size=vae_frame_batch_size,
                depth_opacity_threshold=render_opacity_threshold,
            ),
            WorldVerse_NoiseInitializer(),
        ]
        self.model_fn = model_fn_worldverse

    @classmethod
    def _build_denoiser(cls, config: dict, weights: dict, *, mode: str | None = None, **kwargs):
        actual = checkpoint_mode(config)
        if mode is not None and mode != actual:
            raise ValueError(f"Expected {mode} checkpoint, got {actual} (model_type={config['model_type']!r})")
        camera, rope, control, ar_config, pdd_config = architecture(config)
        dit = config["dit"]
        z_dim = dit["out_dim"]
        if not dit["has_image_input"] or dit["in_dim"] != 2 * z_dim + 4:
            raise ValueError("Expected image conditioning with two latent inputs and four mask channels")
        camera = _resolve_camera_condition_kwargs(camera, 8, dit["patch_size"])
        pipe = cls(
            camera_condition_kwargs=camera,
            rank_rope_config=rope,
            use_depth_latents=control["use_depth_latents"],
            **kwargs,
        )
        with skip_model_initialization():
            pipe.dit = WanModel(**dit)
            configure_plucker_conditioning(pipe.dit, **camera)
            pipe.control_branch = RenderingControlBranch(
                **control,
                rgb_latent_dim=z_dim,
                depth_latent_dim=z_dim,
                scalar_spatial_stride=8,
                patch_size=pipe.dit.patch_size,
                backbone_dim=pipe.dit.dim,
                has_image_input=True,
                camera_token_dim=6 * camera["ray_pack_stride"] ** 2,
            )
            configure_rank_rope(pipe.dit, rope)
            configure_rank_rope(pipe.control_branch, rope, control=True)
            if actual == "ar":
                configure_ar(pipe, ar_config)
                pipe.pdd_config = pdd_config
                setup_pdd_head(pipe.dit.head, pdd_config)
                if "dit.head.head.weight" not in weights:
                    pipe.dit.head.head = None
        return pipe

    @classmethod
    def from_pretrained(
        cls,
        checkpoint,
        *,
        mode: str | None = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        device="cpu",
        render_opacity_threshold: float = 0.5,
        vae_frame_batch_size: int = 1,
        sequence_parallel_group=None,
        attn_backend: str = DEFAULT_ATTENTION_BACKEND,
    ) -> "WorldVersePipeline":
        """Load WorldVerse or WorldVerse-AR from a local release directory."""
        if attn_backend not in SELF_ATTENTION_BACKENDS:
            raise ValueError(f"unknown attn_backend={attn_backend!r}; expected one of {SELF_ATTENTION_BACKENDS}")
        if attn_backend == "sage" and not SAGE_ATTN_AVAILABLE:
            raise RuntimeError("attn_backend='sage' requested, but `sageattention` is not installed")
        config, paths, index, groups = read_manifest(checkpoint)
        pipe = cls._build_denoiser(
            config,
            index["weight_map"],
            mode=mode,
            device=device,
            torch_dtype=torch_dtype,
            render_opacity_threshold=render_opacity_threshold,
            vae_frame_batch_size=vae_frame_batch_size,
            sequence_parallel_group=sequence_parallel_group,
        )
        pipe.loaded_tensors = read_denoiser(pipe, index, groups)
        load_components(pipe, paths, config["text_len"])
        if pipe.vae.z_dim != config["dit"]["out_dim"] or pipe.vae.upsampling_factor != 8:
            raise ValueError("VAE latent dimensions do not match the denoiser")

        if attn_backend != DEFAULT_ATTENTION_BACKEND:
            enable_self_attention_backend(pipe.dit, attn_backend)
            enable_self_attention_backend(pipe.control_branch, attn_backend)
        if sequence_parallel_group is not None:
            from ..utils.sequence_parallel import enable_sequence_parallel_attention

            enable_sequence_parallel_attention(pipe.dit, sequence_parallel_group)
            enable_sequence_parallel_attention(pipe.control_branch, sequence_parallel_group)

        return pipe.eval().requires_grad_(False)

    def predict_velocity(
        self,
        target_latents,
        timestep,
        inputs,
        *,
        context,
        pdd_projection_weights=None,
        gather_output: bool = True,
        ar_state=None,
    ):
        references = inputs.get("reference_latents")
        count = 0 if references is None else int(references.shape[2])
        conditions = {
            name: inputs.get(name)
            for name in (
                "target_rgb_latents",
                "target_depth_latents",
                "target_opacity",
                "target_mask",
                "target_plucker",
                "reference_plucker",
                "target_camera_features",
                "reference_camera_features",
                "i2v_condition",
                "clip_feature",
            )
        }
        if ar_state is not None and ar_state.get("ar_cached_references", False):
            if count == 0:
                raise ValueError("cached-reference AR requires the prepared reference prefix")
            conditions["i2v_condition"] = conditions["i2v_condition"][:, :, count:]
            for name in ("reference_plucker", "reference_camera_features"):
                conditions[name] = None
            count = 0
        latents = target_latents if count == 0 else torch.cat((references, target_latents), dim=2)
        with torch.autocast(
            target_latents.device.type,
            dtype=self.torch_dtype,
            enabled=target_latents.device.type == "cuda",
            cache_enabled=False,
        ):
            return self.model_fn(
                self.dit,
                self.control_branch,
                latents=latents,
                timestep=timestep,
                context=context,
                reference_frame_count=count,
                control_scale=inputs.get("control_scale", 1.0),
                sequence_parallel_group=self.sequence_parallel_group,
                sequence_parallel_gather_output=gather_output,
                pdd_projection_weights=pdd_projection_weights,
                **({} if ar_state is None else ar_state),
                **conditions,
                **({"inference_window": inputs} if getattr(self, "inference_optimizations", None) else {}),
            )

    @torch.no_grad()
    @inference_request
    def __call__(
        self,
        target_poses,
        target_intrs,
        height: int,
        width: int,
        num_frames: int | None = None,
        first_frame_image=None,
        gaussian_ckpt_path=None,
        read_window=None,
        rendered_rgb=None,
        rendered_depth=None,
        rendered_opacity=None,
        rendered_mask=None,
        reference_images=None,
        reference_poses=None,
        reference_intrs=None,
        camera_origin_divisor: float = 1.0,
        prompt: str = "",
        negative_prompt: str = "",
        num_inference_steps: int | None = None,
        cfg_scale: float | None = None,
        shift: float | None = None,
        seed: int = 0,
        rand_device=None,
        control_scale: float = 1.0,
        cfg_merge: bool = False,
        cfg_parallel_group=None,
        cfg_parallel_branch: int | None = None,
        return_condition: bool = False,
        render_drop_frames=None,
        on_rgb_chunk=None,
        stream_output=None,
        ar_first_chunk_size: int | None = None,
    ):
        """Return [B,F,3,H,W] RGB, or emit one batch or successive AR chunks to stream_output."""
        is_ar = self.ar_config is not None
        if num_inference_steps is None:
            num_inference_steps = self.pdd_config.eval_nfe if is_ar else 35
        if cfg_scale is None:
            cfg_scale = 1.0 if is_ar else 5.0
        if shift is None:
            shift = self.pdd_config.shift if is_ar else 5.0

        if on_rgb_chunk is not None and not is_ar:
            raise ValueError("on_rgb_chunk requires WorldVerse-AR")
        if ar_first_chunk_size is not None:
            if not is_ar:
                raise ValueError("ar_first_chunk_size requires WorldVerse-AR")
            if type(ar_first_chunk_size) is not int or ar_first_chunk_size < 1:
                raise ValueError("ar_first_chunk_size must be a positive integer")

        cfg_merge = bool(cfg_merge)
        cfg_parallel = cfg_parallel_group is not None
        if is_ar:
            if cfg_scale != 1.0 or cfg_parallel or cfg_merge:
                raise ValueError("WorldVerse-AR runs without CFG. Set cfg_scale=1.0 and disable cfg_parallel/cfg_merge.")
            if num_inference_steps != self.pdd_config.eval_nfe or float(shift) != self.pdd_config.shift:
                raise ValueError(
                    f"WorldVerse-AR requires {self.pdd_config.eval_nfe} steps and shift {self.pdd_config.shift}"
                )
        elif cfg_parallel:
            import torch.distributed as dist

            if cfg_scale == 1.0:
                raise ValueError("CFG parallelism requires cfg_scale != 1")
            if cfg_parallel_branch not in (0, 1):
                raise ValueError("cfg_parallel_branch must be 0 or 1")
            if cfg_merge:
                raise ValueError("cfg_merge and CFG parallelism are exclusive")
            if not dist.is_initialized() or dist.get_world_size(cfg_parallel_group) != 2:
                raise ValueError("cfg_parallel_group must be an initialized two-rank group")

        if first_frame_image is None:
            raise ValueError("first_frame_image is required for WorldVerse inference")
        if reference_images is not None and (reference_poses is None or reference_intrs is None):
            raise ValueError("reference_images require reference_poses and reference_intrs")
        if reference_images is None and (reference_poses is not None or reference_intrs is not None):
            raise ValueError("reference_poses/reference_intrs require reference_images")

        # Array lengths are only for input validation. AR consumes chunks until exhaustion.
        available = target_poses.shape[1]
        if available < 1 or target_intrs.shape[1] != available or (num_frames is not None and num_frames != available):
            raise ValueError("Target cameras must match num_frames")
        render_drop_frames = validate_render_drop_frames(render_drop_frames, available)
        if not is_ar:
            num_frames = available
        if stream_output is not None and return_condition:
            raise ValueError("stream_output requires return_condition=False")
        splats = load_external_gaussian_splats(gaussian_ckpt_path, device=self.device) if gaussian_ckpt_path else None
        inputs_shared = {
            "splats": splats,
            "rendered_rgb": rendered_rgb,
            "rendered_depth": rendered_depth,
            "rendered_opacity": rendered_opacity,
            "rendered_mask": rendered_mask,
            "reference_images": reference_images,
            "reference_poses": reference_poses,
            "reference_intrs": reference_intrs,
            "camera_origin_divisor": camera_origin_divisor,
            "first_frame_image": first_frame_image,
            "height": height,
            "width": width,
            "cfg_scale": cfg_scale,
            "rand_device": rand_device or self.device,
            "control_scale": control_scale,
            "seed": seed,
        }
        inputs_posi = {"prompt": [prompt]}
        inputs_nega = {"negative_prompt": [negative_prompt]}

        # Only the active target window needs rendering, camera rays and depth normalization.
        window_units = []
        for unit in self.units:
            if isinstance(unit, (WorldVerse_PromptEmbedder, WorldVerse_ImageEmbedderCLIP)):
                inputs_shared, inputs_posi, inputs_nega = self.unit_runner(
                    unit, self, inputs_shared, inputs_posi, inputs_nega
                )
                continue
            if isinstance(unit, WorldVerse_FramewiseVAEEncoder):
                camera_only = splats is None and read_window is None and rendered_rgb is None
                inputs_shared.update(unit.encode_inputs(self, first_frame_image, reference_images, camera_only=camera_only))
            if not (is_ar and isinstance(unit, WorldVerse_NoiseInitializer)):
                window_units.append(unit)

        render_window = _RenderWindow() if is_ar and (splats is not None or read_window is not None) else None

        def prepare(ids, poses, intrinsics):
            active = dict(inputs_shared, num_frames=len(ids), render_window=render_window,
                          target_poses=poses, target_intrs=intrinsics)
            new_ids = render_window.advance(ids) if render_window is not None else ids
            if is_ar:
                for key in ("rendered_rgb", "rendered_depth", "rendered_opacity", "rendered_mask"):
                    if active[key] is not None:
                        active[key] = active[key][:, new_ids]
            if read_window is not None:
                active.update(read_window(new_ids))
            for unit in window_units:
                if render_drop_frames and isinstance(unit, WorldVerse_FramewiseVAEEncoder):
                    active = apply_render_drop(active, [i for i, idx in enumerate(ids) if idx in render_drop_frames])
                active, _, _ = self.unit_runner(unit, self, active, inputs_posi, inputs_nega)
            # Only the anchor-relative rays are fixed. Recompute pose ranks for each window.
            if is_ar and "reference_plucker" in active:
                inputs_shared["reference_plucker"] = active["reference_plucker"]
            for name in ("rendered_rgb", "rendered_depth", "rendered_opacity", "rendered_mask"):
                active.pop(name, None)
            if not return_condition:
                active.pop("target_depth", None)
            self.load_models_to_device(self.in_iteration_models)
            return active

        if is_ar:
            from ..diffusion.ar_rollout import ar_rollout, camera_chunks

            videos = []
            conditions = {name: [] for name in ("rgb", "depth", "mask", "opacity")}

            def decode_chunk(start, chunk, window):
                count = chunk.shape[2]
                release_projections(final=False)
                rgb = _decode_rgb(self, chunk)
                if stream_output is not None:
                    stream_output(start, rgb, window["target_rgb"][:, -count:])
                else:
                    videos.append(rgb)
                if on_rgb_chunk is not None:
                    on_rgb_chunk(start, rgb)
                if return_condition:
                    for name, parts in conditions.items():
                        value = window.get("target_" + name)
                        if value is not None:
                            value = value[:, :, -count:] if name in ("mask", "opacity") else value[:, -count:]
                            parts.append(value.detach().float().cpu())

            chunks = camera_chunks(target_poses, target_intrs, self.ar_config, ar_first_chunk_size)
            ar_rollout(self, chunks, prepare, context=inputs_posi["context"], num_steps=num_inference_steps,
                       rand_device=inputs_shared["rand_device"], seed=seed, cfg_scale=cfg_scale,
                       shift=float(shift), on_chunk=decode_chunk)
            release_projections(final=True)
            if stream_output is not None:
                return None
            video = torch.cat(videos, dim=1)
            if not return_condition:
                return video
            return video, {name: torch.cat(parts, dim=2 if name in ("mask", "opacity") else 1) if parts else None
                           for name, parts in conditions.items()}

        self.scheduler.set_timesteps(num_inference_steps, shift=float(shift))
        inputs_shared = prepare(list(range(num_frames)), target_poses, target_intrs)
        if cfg_parallel and inputs_nega.get("context") is None:
            raise ValueError("CFG parallelism requires unconditional text context")

        condition_output = None
        if return_condition:
            condition_output = {
                name: None if inputs_shared.get(f"target_{name}") is None else inputs_shared[f"target_{name}"].detach().float().cpu()
                for name in ("rgb", "depth", "mask", "opacity")
            }

        latents = inputs_shared["noise"]
        reference_latents = inputs_shared.get("reference_latents")
        reference_frame_count = int(reference_latents.shape[2]) if (reference_latents is not None and reference_latents.shape[2] > 0) else 0

        def _with_reference_prefix(target_latents):
            return target_latents if reference_frame_count <= 0 else torch.cat([reference_latents, target_latents], dim=2)

        negative_context = inputs_nega.get("context")
        use_cfg = cfg_scale != 1.0 and negative_context is not None
        model_kwargs = {
            name: inputs_shared.get(name)
            for name in (
                "target_rgb_latents",
                "target_depth_latents",
                "target_opacity",
                "target_mask",
                "target_plucker",
                "reference_plucker",
                "i2v_condition",
                "clip_feature",
            )
        }
        if cfg_merge and use_cfg:
            merged_context = torch.cat([inputs_posi["context"], negative_context], dim=0)
            model_kwargs = {k: None if v is None else torch.cat([v, v], dim=0) for k, v in model_kwargs.items()}

        shared_call = dict(
            target_camera_features=inputs_shared.get("target_camera_features"),
            reference_camera_features=inputs_shared.get("reference_camera_features"),
            reference_frame_count=reference_frame_count,
            control_scale=inputs_shared["control_scale"],
            sequence_parallel_group=self.sequence_parallel_group,
        )

        for t in tqdm(self.scheduler.timesteps, desc="[worldverse] denoise"):
            timestep = t.unsqueeze(0).to(device=self.device, dtype=self.torch_dtype)
            with torch.amp.autocast("cuda", dtype=self.torch_dtype, enabled=torch.device(self.device).type == "cuda"):
                model_latents = _with_reference_prefix(latents)
                if cfg_merge and use_cfg:
                    noise_pred_posi, noise_pred_nega = self.model_fn(
                        self.dit,
                        self.control_branch,
                        latents=torch.cat([model_latents, model_latents], dim=0),
                        timestep=timestep,
                        context=merged_context,
                        **shared_call,
                        **model_kwargs,
                    ).chunk(2, dim=0)
                elif cfg_parallel and use_cfg:
                    branch_context = inputs_posi["context"] if cfg_parallel_branch == 0 else negative_context
                    branch_pred = self.model_fn(
                        self.dit,
                        self.control_branch,
                        latents=model_latents,
                        timestep=timestep,
                        context=branch_context,
                        **shared_call,
                        **model_kwargs,
                    )
                    from ..utils.sequence_parallel import combine_cfg_parallel_prediction

                    noise_pred = combine_cfg_parallel_prediction(branch_pred, cfg_scale, cfg_parallel_group)
                else:
                    noise_pred_posi = self.model_fn(
                        self.dit,
                        self.control_branch,
                        latents=model_latents,
                        timestep=timestep,
                        context=inputs_posi["context"],
                        **shared_call,
                        **model_kwargs,
                    )
                if use_cfg and not cfg_merge and not cfg_parallel:
                    noise_pred_nega = self.model_fn(
                        self.dit,
                        self.control_branch,
                        latents=model_latents,
                        timestep=timestep,
                        context=negative_context,
                        **shared_call,
                        **model_kwargs,
                    )
                if use_cfg and not cfg_parallel:
                    noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega)
                elif not cfg_parallel:
                    noise_pred = noise_pred_posi
            latents = self.scheduler.step(noise_pred, t, latents)

        del model_kwargs
        release_projections(final=True)
        video = _decode_rgb(self, latents)
        if stream_output is not None:
            stream_output(0, video, inputs_shared["target_rgb"])
            return None
        return (video, condition_output) if return_condition else video


# ============================================================
# model_fn: DiT with rendering guidance and RankRoPE
# ============================================================


def _build_freqs(
    dit,
    f: int,
    h: int,
    w: int,
    device,
    reference_frame_count: int = 0,
    target_camera_features=None,
    reference_camera_features=None,
):
    ref_count = max(0, int(reference_frame_count or 0))
    target_f = f - ref_count
    if target_f <= 0:
        raise ValueError(f"target frame count must be positive: f={f}, reference_frame_count={ref_count}")
    if target_camera_features is None or target_camera_features.shape != (1, target_f, 6):
        raise ValueError(f"RankRoPE requires target_camera_features [1, {target_f}, 6]")
    features = target_camera_features
    if ref_count:
        if reference_camera_features is None or reference_camera_features.shape != (1, ref_count, 6):
            raise ValueError(f"RankRoPE requires reference_camera_features [1, {ref_count}, 6]")
        features = torch.cat((reference_camera_features, features), dim=1)

    freqs_device = dit.freqs[0].device
    if h > dit.freqs[1].shape[0] or w > dit.freqs[2].shape[0]:
        raise ValueError("spatial dimensions exceed precomputed RoPE table")
    f_freqs = dit.rank_rope.temporal_freqs(features.to(freqs_device), f, dit.freqs[0].dtype)
    h_freqs = dit.freqs[1][:h].to(f_freqs.device)
    w_freqs = dit.freqs[2][:w].to(f_freqs.device)

    f_freqs = f_freqs.view(f, 1, 1, -1).expand(f, h, w, -1)
    h_freqs = h_freqs.view(1, h, 1, -1).expand(f, h, w, -1)
    w_freqs = w_freqs.view(1, 1, w, -1).expand(f, h, w, -1)
    return torch.cat([f_freqs, h_freqs, w_freqs], dim=-1).reshape(f * h * w, 1, -1).to(device)


def _camera_tokens(dit, control_branch, x, f, h, w, reference_frame_count, target_camera_features,
                   reference_camera_features, target_plucker, reference_plucker, sequence_parallel_group):
    """Prepare the window's fixed RoPE tables and packed camera rays before denoising."""
    batch = x.shape[0]
    target_f = f - reference_frame_count
    target_token_start = reference_frame_count * h * w
    freqs = _build_freqs(
        dit,
        f,
        h,
        w,
        x.device,
        reference_frame_count=reference_frame_count,
        target_camera_features=target_camera_features,
        reference_camera_features=reference_camera_features,
    )

    if sequence_parallel_group is not None:
        from ..utils.sequence_parallel import split_sequence

        target = split_sequence(freqs[target_token_start:], sequence_parallel_group, dim=0)
        if reference_frame_count:
            reference = split_sequence(freqs[:target_token_start], sequence_parallel_group, dim=0)
            freqs = torch.cat((reference, target), dim=0)
        else:
            freqs = target

    def pack(rays):
        tokens = pack_plucker_map(rays, h, w, int(dit.camera_latent_stride)).to(x)
        return tokens if sequence_parallel_group is None else split_sequence(tokens, sequence_parallel_group)

    camera_tokens = None
    if getattr(dit, "plucker_conditioning", False):
        if target_plucker is None:
            raise ValueError("Plücker conditioning enabled but target_plucker is missing")
        camera_tokens = pack(target_plucker)
        if reference_frame_count:
            if reference_plucker is None or reference_plucker.shape[:2] != (batch, reference_frame_count):
                raise ValueError("reference_plucker must match reference_frame_count")
            camera_tokens = torch.cat((pack(reference_plucker), camera_tokens), dim=1)

    control_freqs = None
    if control_branch is not None:
        control_freqs = _build_freqs(
            control_branch,
            target_f,
            h,
            w,
            x.device,
            target_camera_features=target_camera_features,
        )
        if sequence_parallel_group is not None:
            control_freqs = split_sequence(control_freqs, sequence_parallel_group, dim=0)
    return freqs, control_freqs, camera_tokens


@projection_scope
def model_fn_worldverse(
    dit,
    control_branch=None,
    latents=None,
    timestep=None,
    context=None,
    target_rgb_latents=None,
    target_depth_latents=None,
    target_opacity=None,
    target_mask=None,
    target_plucker=None,
    reference_plucker=None,
    i2v_condition=None,
    clip_feature=None,
    control_scale: float = 1.0,
    sequence_parallel_group=None,
    sequence_parallel_gather_output: bool = True,
    target_camera_features=None,
    reference_camera_features=None,
    pdd_projection_weights=None,
    ar_config=None,
    ar_chunks=None,
    ar_chunk_ids=None,
    ar_history=None,
    ar_capture=None,
    ar_clean: bool = False,
    ar_capture_only: bool = False,
    ar_chunk_timesteps=None,
    ar_context_frames: int = 0,
    **kwargs,
):
    if ar_capture_only and (ar_config is None or ar_capture is None or not ar_clean):
        raise ValueError("capture-only forward requires a clean AR cache write")
    reference_frame_count = max(0, int(kwargs.get("reference_frame_count", 0) or 0))

    if clip_feature is None:
        raise ValueError("WorldVerse requires CLIP image features")
    if i2v_condition is None:
        raise ValueError("WorldVerse requires i2v_condition")
    if i2v_condition.shape[0] != latents.shape[0] or i2v_condition.shape[2:] != latents.shape[2:]:
        raise ValueError(f"i2v_condition shape {tuple(i2v_condition.shape)} mismatches latents {tuple(latents.shape)}")

    context = project("condition", dit.text_embedding, context)
    context = torch.cat([project("image", dit.img_emb, clip_feature), context], dim=1)
    latents = torch.cat([latents, i2v_condition], dim=1)

    x = dit.patchify(latents)
    f, h, w = x.shape[2:]
    if reference_frame_count >= f:
        raise ValueError(f"reference_frame_count={reference_frame_count} leaves no target frames in f={f}")
    target_f = f - reference_frame_count
    target_token_start = reference_frame_count * h * w
    x = rearrange(x, "b c f h w -> b (f h w) c").contiguous()

    batch = x.shape[0]
    reference_t_mod = None
    if ar_config is not None:
        if ar_chunk_timesteps is None:
            ar_chunk_timesteps = timestep.reshape(batch, 1).expand(batch, len(ar_chunks))
        if ar_chunk_timesteps.shape != (batch, len(ar_chunks)):
            raise ValueError("AR needs one timestep per sample and chunk")
        times = torch.cat((torch.zeros_like(ar_chunk_timesteps[:, :1]), ar_chunk_timesteps), dim=1)
        features = sinusoidal_embedding_1d(dit.freq_dim, times.flatten()).to(x.device)
        compact_times = dit.time_embedding(features).unflatten(0, (batch, len(ar_chunks) + 1))
        t_mod = dit.time_projection(compact_times).unflatten(2, (6, dit.dim))
        t_tokens = compact_times
    else:
        if timestep.numel() == 1:
            timestep_batch = timestep.reshape(1).expand(batch)
        elif timestep.numel() == batch:
            timestep_batch = timestep.reshape(batch)
        else:
            raise ValueError(f"timestep shape {tuple(timestep.shape)} incompatible with batch={batch}")
        target_tf = sinusoidal_embedding_1d(dit.freq_dim, timestep_batch)
        ref_tf = sinusoidal_embedding_1d(dit.freq_dim, torch.zeros_like(timestep_batch))
        combined_t_tokens = dit.time_embedding(torch.cat([target_tf, ref_tf], dim=0))
        combined_t_mod = dit.time_projection(combined_t_tokens).unflatten(1, (6, dit.dim))
        t_tokens, _ = combined_t_tokens.split(batch, dim=0)
        t_mod, reference_t_mod = combined_t_mod.split(batch, dim=0)

    freqs, control_freqs, camera_tokens = project(
        "geometry", _camera_tokens, dit, control_branch if target_rgb_latents is not None else None,
        x, f, h, w, reference_frame_count, target_camera_features, reference_camera_features,
        target_plucker, reference_plucker, sequence_parallel_group,
    )

    main_ar_calls = control_ar_calls = None
    if ar_config is not None:
        spans = tuple((a * h * w, b * h * w) for a, b in ar_chunks)
        sp_size = 1 if sequence_parallel_group is None else torch.distributed.get_world_size(sequence_parallel_group)
        sp_rank = 0 if sequence_parallel_group is None else torch.distributed.get_rank(sequence_parallel_group)
        context_tokens = int(ar_context_frames or 0) * h * w

        def layer_calls(role, blocks, references):
            history = () if ar_history is None else ar_history[role]
            capture = None if ar_capture is None else ar_capture[role]
            return [
                ARLayerCall(
                    ar_config,
                    spans,
                    tuple(ar_chunk_ids),
                    references,
                    () if not history else history[idx],
                    ar_clean,
                    None if capture is None else capture[idx],
                    time_segments(spans, references, sp_size, sp_rank),
                    context_tokens,
                )
                for idx in range(len(blocks))
            ]

        main_ar_calls = layer_calls("dit", dit.blocks, target_token_start)
        if control_branch is not None:
            control_ar_calls = layer_calls("control", control_branch.control_blocks, 0)

    if sequence_parallel_group is not None:
        from ..utils.sequence_parallel import split_sequence

        reference_x = x[:, :target_token_start]
        target_x = x[:, target_token_start:]
        if target_token_start:
            reference_x = split_sequence(reference_x, sequence_parallel_group)
        target_x = split_sequence(target_x, sequence_parallel_group)
        x = torch.cat([reference_x, target_x], dim=1)
        target_token_start = reference_x.shape[1]

    hints = None
    if control_branch is not None and target_rgb_latents is not None:
        control_camera_tokens = None
        if getattr(control_branch, "camera_condition", False) and camera_tokens is not None:
            control_camera_tokens = camera_tokens[:, target_token_start:]
        if target_opacity is None or target_mask is None:
            raise ValueError("control branch requires target_opacity and target_mask")
        hints = control_branch(
            x[:, target_token_start:],
            target_rgb_latents,
            target_opacity,
            target_mask,
            context,
            t_mod,
            control_freqs,
            target_depth_latents=target_depth_latents,
            camera_tokens=control_camera_tokens,
            sequence_parallel_group=sequence_parallel_group,
            ar_calls=control_ar_calls,
        )

    layer_map = control_branch.control_layers_mapping if control_branch is not None else {}
    for block_id, block in enumerate(dit.blocks):
        x = block(
            x,
            context,
            t_mod,
            freqs,
            camera_tokens,
            reference_t_mod,
            target_token_start,
            None if main_ar_calls is None else main_ar_calls[block_id],
        )
        if hints is not None and block_id in layer_map:
            residual_hint = hints[layer_map[block_id]] * control_scale
            x = torch.cat([x[:, :target_token_start], x[:, target_token_start:] + residual_hint], dim=1)

    if ar_capture_only:
        return None

    x = x[:, target_token_start:]
    if ar_config is not None:
        segments = time_segments(spans, 0, sp_size, sp_rank)
        x = dit.head(x, t_tokens, pdd_projection_weights, segments)
    else:
        x = dit.head(x, t_tokens) if pdd_projection_weights is None else dit.head(x, t_tokens, pdd_projection_weights)

    if sequence_parallel_group is not None:
        if not sequence_parallel_gather_output:
            return x
        from ..utils.sequence_parallel import gather_sequence

        x = gather_sequence(x, sequence_parallel_group)
    return dit.unpatchify(x, (target_f, h, w))

"""Wan2.1 DiT backbone adapted for WorldVerse inference."""
import math
from functools import partial
from typing import Tuple

from einops import rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.inference_cache import project

try:
    import flash_attn_interface
    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

try:
    from sageattention import core as sage_core, sageattn
    SAGE_ATTN_AVAILABLE = True
except ImportError:
    sage_core = sageattn = None
    SAGE_ATTN_AVAILABLE = False


DEFAULT_ATTENTION_BACKEND = "sdpa"
SELF_ATTENTION_BACKENDS = (DEFAULT_ATTENTION_BACKEND, "sage", "fa3", "fa2", "auto")
SAGE_MAX_HEAD_DIM = 128


def _cuda_arch(device, dtype):
    if device.type != "cuda" or torch.version.hip or dtype not in (torch.float16, torch.bfloat16):
        return None
    major, minor = torch.cuda.get_device_capability(device)
    return major * 10 + minor


def _sage_supported(arch):
    # SageAttention 2.x may be installed with kernels for only a subset of GPUs.
    if not SAGE_ATTN_AVAILABLE:
        return False
    if arch == 86:
        return True  # SageAttention uses Triton on SM86.
    kernel = {80: 80, 89: 89, 90: 90, 120: 89}.get(arch)
    return kernel is not None and getattr(sage_core, f"SM{kernel}_ENABLED", False)


def resolve_attention_backend(backend, device, dtype, *, allow_sage=True):
    if backend == "sdpa":
        return backend
    arch = _cuda_arch(torch.device(device), dtype)
    if allow_sage and backend in ("auto", "sage") and _sage_supported(arch):
        # In the v2.2.0 tag, the fake SM90 function overwrites the CUDA binding.
        binding = getattr(sage_core, "sm90_compile", None) if arch == 90 else None
        op = "qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf"
        if not hasattr(binding, op) or hasattr(binding, op + "_fake_impl"):
            return "sage"
        if backend == "sage":
            raise ValueError(
                "Broken SageAttention SM90 binding. Uninstall sageattention and reinstall "
                "the pinned [sage] extra, or pass --attn-backend sdpa."
            )
    if backend in ("auto", "fa3") and arch == 90 and FLASH_ATTN_3_AVAILABLE:
        return "fa3"
    if backend in ("auto", "fa2") and arch is not None and arch >= 80 and FLASH_ATTN_2_AVAILABLE:
        return "fa2"
    if backend == "auto":
        return "sdpa"
    raise ValueError(
        f"Self-attention backend {backend!r} unavailable for {device} with {dtype} "
        f"(SM {arch}). Check the installed kernels or use --attn-backend auto."
    )


def sdpa_attention(q, k, v, num_heads):
    q, k, v = (t.unflatten(-1, (num_heads, -1)).transpose(1, 2) for t in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)


def _flash_attention(q, k, v, num_heads, backend):
    kernel = flash_attn_interface if backend == "fa3" else flash_attn
    q, k, v = (t.unflatten(-1, (num_heads, -1)) for t in (q, k, v))
    x = kernel.flash_attn_func(q, k, v)
    if isinstance(x, tuple):
        x = x[0]
    return x.flatten(2)


def flash_attention(q, k, v, num_heads, compatibility_mode=False):
    """Use FlashAttention or SDPA for cross-attention and the image encoder."""
    backend = "sdpa" if compatibility_mode else resolve_attention_backend(
        "auto", q.device, q.dtype, allow_sage=False
    )
    if backend == "sdpa":
        return sdpa_attention(q, k, v, num_heads)
    return _flash_attention(q, k, v, num_heads, backend)


def sage_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int):
    """Apply SageAttention to ``[B, S, heads * head_dim]`` tensors."""
    q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
    k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
    v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
    x = sageattn(
        q,
        k,
        v,
        tensor_layout="NHD",
        is_causal=False,
        sm_scale=q.shape[-1] ** -0.5,
    )
    return rearrange(x, "b s n d -> b s (n d)", n=num_heads)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return x * (1 + scale) + shift


def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(
        position.type(torch.float64),
        torch.pow(10000, -torch.arange(dim // 2, dtype=torch.float64, device=position.device).div(dim // 2)),
    )
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    spatial_dim = 2 * (dim // 6)
    temporal_dim = dim - 2 * spatial_dim
    f_freqs_cis = precompute_freqs_cis(temporal_dim, end, theta)
    h_freqs_cis = precompute_freqs_cis(spatial_dim, end, theta)
    w_freqs_cis = precompute_freqs_cis(spatial_dim, end, theta)
    return f_freqs_cis, h_freqs_cis, w_freqs_cis


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].double() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def rope_apply(x, freqs, num_heads):
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
    x_out = torch.view_as_complex(x.float().reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2))
    freqs = freqs.to(torch.complex64)
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.use_torch_norm = False
        self.normalized_shape = (dim,)

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x):
        dtype = x.dtype
        if self.use_torch_norm:
            return F.rms_norm(x, self.normalized_shape, self.weight, self.eps)
        return self.norm(x.float()).to(dtype) * self.weight.to(dtype)


class AttentionModule(nn.Module):
    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads

    def forward(self, q, k, v):
        return flash_attention(q=q, k=k, v=v, num_heads=self.num_heads)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

        self.self_attention_backend = DEFAULT_ATTENTION_BACKEND

    def forward(self, x, freqs, camera_qk_delta=None, ar_call=None):
        x_qk = x if camera_qk_delta is None else x + camera_qk_delta
        if getattr(self, "fused_norm_rope", False):
            from .kernels import fused_norm_rope

            q = fused_norm_rope(self.q(x_qk), self.norm_q, freqs, self.num_heads)
            k = fused_norm_rope(self.k(x_qk), self.norm_k, freqs, self.num_heads)
        else:
            q = rope_apply(self.norm_q(self.q(x_qk)), freqs, self.num_heads)
            k = rope_apply(self.norm_k(self.k(x_qk)), freqs, self.num_heads)
        v = self.v(x)

        sequence_parallel_group = getattr(self, "sequence_parallel_group", None)
        backend = self.self_attention_backend
        if backend == "auto":
            backend = resolve_attention_backend(backend, q.device, q.dtype)
        if backend == "sage":
            attention = sage_attention
        elif backend == "sdpa":
            attention = sdpa_attention
        else:
            attention = partial(_flash_attention, backend=backend)
        if sequence_parallel_group is None:
            if ar_call is not None:
                from .ar_attention import chunk_attention

                x = chunk_attention(q, k, v, self.num_heads, ar_call, attention)
            else:
                x = attention(q, k, v, self.num_heads)
        else:
            from ..utils.sequence_parallel import sequence_all_to_all

            world_size = torch.distributed.get_world_size(sequence_parallel_group)
            q = rearrange(q, "b s (n d) -> b s n d", n=self.num_heads)
            k = rearrange(k, "b s (n d) -> b s n d", n=self.num_heads)
            v = rearrange(v, "b s (n d) -> b s n d", n=self.num_heads)
            if getattr(self, "fused_sp_qkv", False):
                packed = sequence_all_to_all(torch.cat((q, k, v), dim=0), sequence_parallel_group, 2, 1)
                q, k, v = packed.chunk(3, dim=0)
            else:
                q = sequence_all_to_all(q, sequence_parallel_group, 2, 1)
                k = sequence_all_to_all(k, sequence_parallel_group, 2, 1)
                v = sequence_all_to_all(v, sequence_parallel_group, 2, 1)
            local_num_heads = self.num_heads // world_size
            if ar_call is not None:
                from .ar_attention import chunk_attention, reorder_sp_prefix

                local_refs = ar_call.reference_tokens // world_size
                q, k, v = (reorder_sp_prefix(t, local_refs, world_size) for t in (q, k, v))
                x = chunk_attention(q.flatten(2), k.flatten(2), v.flatten(2), local_num_heads, ar_call, attention)
                x = reorder_sp_prefix(x, local_refs, world_size, inverse=True)
            else:
                x = attention(q.flatten(2), k.flatten(2), v.flatten(2), local_num_heads)
            x = rearrange(x, "b s (n d) -> b s n d", n=local_num_heads)
            x = sequence_all_to_all(x, sequence_parallel_group, 1, 2)
            x = x.flatten(2)
        return self.o(x)


def enable_self_attention_backend(module, backend: str) -> int:
    """Select the self-attention kernel backend; cross-attention remains unchanged."""
    if backend not in SELF_ATTENTION_BACKENDS:
        raise ValueError(f"unknown self-attention backend={backend!r}; expected one of {SELF_ATTENTION_BACKENDS}")
    if backend == "sage" and not SAGE_ATTN_AVAILABLE:
        raise ImportError("SageAttention was requested but importing `sageattention` failed")
    if backend == "fa3" and not FLASH_ATTN_3_AVAILABLE:
        raise ImportError("FlashAttention 3 requires `flash_attn_interface`")
    if backend == "fa2" and not FLASH_ATTN_2_AVAILABLE:
        raise ImportError("FlashAttention 2 requires `flash_attn`")
    enabled = 0
    for child in module.modules():
        if not isinstance(child, SelfAttention):
            continue
        if backend == "sage" and child.head_dim > SAGE_MAX_HEAD_DIM:
            raise ValueError(f"sageattn supports head_dim <= {SAGE_MAX_HEAD_DIM}, got {child.head_dim}")
        child.self_attention_backend = backend
        enabled += 1
    return enabled


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, has_image_input: bool = False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.has_image_input = has_image_input
        if has_image_input:
            self.k_img = nn.Linear(dim, dim)
            self.v_img = nn.Linear(dim, dim)
            self.norm_k_img = RMSNorm(dim, eps=eps)

        self.attn = AttentionModule(self.num_heads)

    def _text_kv(self, context):
        return self.norm_k(self.k(context)), self.v(context)

    def _image_kv(self, image):
        return self.norm_k_img(self.k_img(image)), self.v_img(image)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        if self.has_image_input:
            img = y[:, :257]
            ctx = y[:, 257:]
        else:
            ctx = y
        q = self.norm_q(self.q(x))
        k, v = project("kv", self._text_kv, ctx)
        x = self.attn(q, k, v)
        if self.has_image_input:
            k_img, v_img = project("kv", self._image_kv, img)
            x = x + flash_attention(q, k_img, v_img, num_heads=self.num_heads)
        return self.o(x)


class GateModule(nn.Module):
    def forward(self, x, gate, residual):
        return x + gate * residual


class DiTBlock(nn.Module):
    def __init__(self, has_image_input: bool, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim

        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.cross_attn = CrossAttention(dim, num_heads, eps, has_image_input=has_image_input)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.gate = GateModule()

    def forward(
        self,
        x,
        context,
        t_mod,
        freqs,
        camera_tokens=None,
        reference_t_mod=None,
        reference_token_count=0,
        ar_call=None,
    ):
        if ar_call is not None and ar_call.time_segments:
            return self._forward_ar(x, context, t_mod, freqs, camera_tokens, ar_call)
        reference_token_count = int(reference_token_count)
        if reference_token_count < 0 or reference_token_count > x.shape[1]:
            raise ValueError(f"invalid reference_token_count={reference_token_count} for sequence length {x.shape[1]}")
        compact_reference_modulation = reference_t_mod is not None
        if reference_token_count and not compact_reference_modulation:
            raise ValueError("reference_t_mod is required when reference tokens are present")

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod
        ).chunk(6, dim=1)
        normed_x = self.norm1(x)
        if compact_reference_modulation:
            reference_parts = (
                self.modulation.to(dtype=reference_t_mod.dtype, device=reference_t_mod.device) + reference_t_mod
            ).chunk(6, dim=1)
            reference_shift_msa, reference_scale_msa = reference_parts[:2]
            input_x = torch.cat(
                [
                    modulate(normed_x[:, :reference_token_count], reference_shift_msa, reference_scale_msa),
                    modulate(normed_x[:, reference_token_count:], shift_msa, scale_msa),
                ],
                dim=1,
            )
        else:
            input_x = modulate(normed_x, shift_msa, scale_msa)

        camera_qk_proj = getattr(self, "camera_qk_proj", None)
        camera_qk_delta = None
        if camera_qk_proj is not None and camera_tokens is not None:
            camera_qk_delta = project("geometry", camera_qk_proj, camera_tokens)
        self_attn_output = self.self_attn(input_x, freqs, camera_qk_delta=camera_qk_delta, ar_call=ar_call)

        if compact_reference_modulation:
            reference_gate_msa = reference_parts[2]
            x = torch.cat(
                [
                    self.gate(x[:, :reference_token_count], reference_gate_msa, self_attn_output[:, :reference_token_count]),
                    self.gate(x[:, reference_token_count:], gate_msa, self_attn_output[:, reference_token_count:]),
                ],
                dim=1,
            )
        else:
            x = self.gate(x, gate_msa, self_attn_output)

        x = x + self.cross_attn(self.norm3(x), context)
        normed_x = self.norm2(x)
        if compact_reference_modulation:
            reference_shift_mlp, reference_scale_mlp, reference_gate_mlp = reference_parts[3:]
            input_x = torch.cat(
                [
                    modulate(normed_x[:, :reference_token_count], reference_shift_mlp, reference_scale_mlp),
                    modulate(normed_x[:, reference_token_count:], shift_mlp, scale_mlp),
                ],
                dim=1,
            )
            ffn_output = self.ffn(input_x)
            x = torch.cat(
                [
                    self.gate(x[:, :reference_token_count], reference_gate_mlp, ffn_output[:, :reference_token_count]),
                    self.gate(x[:, reference_token_count:], gate_mlp, ffn_output[:, reference_token_count:]),
                ],
                dim=1,
            )
        else:
            x = self.gate(x, gate_mlp, self.ffn(modulate(normed_x, shift_mlp, scale_mlp)))
        return x

    def _forward_ar(self, x, context, t_mod, freqs, camera_tokens, ar_call):
        from .ar_attention import gate_chunks, modulate_chunks

        modulation = self.modulation.to(t_mod)
        attention_input = modulate_chunks(self.norm1(x), t_mod, modulation, ar_call.time_segments, 0, 1)
        camera_qk_proj = getattr(self, "camera_qk_proj", None)
        delta = None
        if camera_qk_proj is not None and camera_tokens is not None:
            delta = project("geometry", camera_qk_proj, camera_tokens)
        residual = self.self_attn(attention_input, freqs, camera_qk_delta=delta, ar_call=ar_call)
        x = gate_chunks(x, residual, t_mod, modulation, ar_call.time_segments, 2)
        x = x + self.cross_attn(self.norm3(x), context)
        residual = self.ffn(modulate_chunks(self.norm2(x), t_mod, modulation, ar_call.time_segments, 3, 4))
        return gate_chunks(x, residual, t_mod, modulation, ar_call.time_segments, 5)


class MLP(torch.nn.Module):
    def __init__(self, in_dim, out_dim, has_pos_emb=False):
        super().__init__()
        self.proj = torch.nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
        )
        self.has_pos_emb = has_pos_emb
        if has_pos_emb:
            self.emb_pos = torch.nn.Parameter(torch.zeros((1, 514, 1280)))

    def forward(self, x):
        if self.has_pos_emb:
            x = x + self.emb_pos.to(dtype=x.dtype, device=x.device)
        return self.proj(x)


class Head(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)
        self.pdd_head = None

    def forward(self, x, t_mod, pdd_projection_weights=None, ar_segments=None):
        if ar_segments is not None:
            from .ar_attention import modulate_chunks

            hidden = modulate_chunks(self.norm(x), t_mod.unsqueeze(2), self.modulation.to(t_mod), ar_segments, 0, 1)
            return self.head(hidden) if pdd_projection_weights is None else self.pdd_head(hidden, pdd_projection_weights)
        shift, scale = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device)
            + (t_mod.unsqueeze(1) if len(t_mod.shape) == 2 else t_mod)
        ).chunk(2, dim=1)
        hidden = self.norm(x) * (1 + scale) + shift
        if pdd_projection_weights is not None:
            if self.pdd_head is None:
                raise ValueError("PDD projection requested before head initialization")
            return self.pdd_head(hidden, pdd_projection_weights)
        return self.head(hidden)


class WanModel(torch.nn.Module):
    def __init__(
        self,
        dim: int,
        in_dim: int,
        ffn_dim: int,
        out_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        patch_size: Tuple[int, int, int],
        num_heads: int,
        num_layers: int,
        has_image_input: bool,
        has_image_pos_emb: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.in_dim = in_dim
        self.freq_dim = freq_dim
        self.has_image_input = has_image_input
        self.patch_size = tuple(patch_size)
        self.has_image_pos_emb = has_image_pos_emb

        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim, dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList(
            [DiTBlock(has_image_input, dim, num_heads, ffn_dim, eps) for _ in range(num_layers)]
        )
        self.head = Head(dim, out_dim, patch_size, eps)
        self.freqs = precompute_freqs_cis_3d(dim // num_heads)
        if has_image_input:
            self.img_emb = MLP(1280, dim, has_pos_emb=has_image_pos_emb)

    def patchify(self, x: torch.Tensor):
        return self.patch_embedding(x)

    def unpatchify(self, x: torch.Tensor, grid_size):
        return rearrange(
            x,
            "b (f h w) (x y z c) -> b c (f x) (h y) (w z)",
            f=grid_size[0],
            h=grid_size[1],
            w=grid_size[2],
            x=self.patch_size[0],
            y=self.patch_size[1],
            z=self.patch_size[2],
        )

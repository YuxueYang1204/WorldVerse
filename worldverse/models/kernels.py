"""Optional Triton kernels for WorldVerse BF16 inference."""
import torch
import triton
import triton.language as tl

from ..utils.inference_cache import project_phase


@triton.jit
def _quant_row(x, out, scales, width: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    ix = tl.arange(0, BLOCK)
    val = tl.load(x + row * width + ix, mask=ix < width, other=0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(val), 0) / 448.0, 1e-12)
    tl.store(out + row * width + ix, val / scale, mask=ix < width)
    tl.store(scales + row, scale)


def quantize(x):
    x = x.contiguous()
    rows, width = x.shape
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    _quant_row[(rows,)](x, q, scale, width, BLOCK=triton.next_power_of_2(width))
    return q, scale


class RowwiseFP8Linear(torch.nn.Module):
    """Quantize a loaded DiT weight once. Packed buffers follow model offload."""

    def __init__(self, linear, device):
        super().__init__()
        if type(linear) is not torch.nn.Linear or linear.weight.dtype != torch.bfloat16:
            raise ValueError("selective FP8 requires regular BF16 DiT linear layers")
        weight, scale = quantize(linear.weight.detach().to(device))
        storage = linear.weight.device
        self.register_buffer("weight", weight.T.to(storage))
        self.register_buffer("scale", scale.T.contiguous().to(storage))
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach())

    def forward(self, x):
        rows, scales = quantize(x.reshape(-1, x.shape[-1]))
        out = torch._scaled_mm(
            rows,
            self.weight,
            scale_a=scales,
            scale_b=self.scale,
            out_dtype=torch.bfloat16,
            bias=self.bias,
            use_fast_accum=False,
        )
        return out.reshape(*x.shape[:-1], out.shape[-1])


@triton.jit
def _norm_rotate(
    x,
    weight,
    phase,
    out,
    width: tl.constexpr,
    head_dim: tl.constexpr,
    sequence: tl.constexpr,
    eps: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    pair = tl.arange(0, BLOCK)
    even = 2 * pair
    real = tl.load(x + row * width + even, mask=even < width, other=0).to(tl.float32)
    imag = tl.load(x + row * width + even + 1, mask=even < width, other=0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(real * real + imag * imag, axis=0) / width + eps)
    wr = tl.load(weight + even, mask=even < width, other=0).to(tl.float32)
    wi = tl.load(weight + even + 1, mask=even < width, other=0).to(tl.float32)
    real = ((real * inv).to(tl.bfloat16).to(tl.float32) * wr).to(tl.bfloat16).to(tl.float32)
    imag = ((imag * inv).to(tl.bfloat16).to(tl.float32) * wi).to(tl.bfloat16).to(tl.float32)
    ix = (row % sequence) * head_dim + even % head_dim
    cos = tl.load(phase + ix)
    sin = tl.load(phase + ix + 1)
    tl.store(out + row * width + even, real * cos - imag * sin, mask=even < width)
    tl.store(out + row * width + even + 1, real * sin + imag * cos, mask=even < width)


def real_phase(freqs):
    return torch.view_as_real(freqs.to(torch.complex64)).contiguous()


def fused_norm_rope(x, norm, freqs, heads):
    if x.dtype != torch.bfloat16 or norm.use_torch_norm or not x.is_contiguous():
        raise ValueError("fused RMS + RoPE expects BF16 contiguous projections and Wan RMSNorm")
    batch, length, dim = x.shape
    head_dim = dim // heads
    phase = project_phase(freqs, real_phase)
    if phase.numel() != length * head_dim:
        raise ValueError("per-token RoPE phase shape mismatch")
    out = torch.empty_like(x)
    _norm_rotate[(batch * length,)](
        x,
        norm.weight,
        phase,
        out,
        dim,
        head_dim,
        length,
        norm.eps,
        BLOCK=triton.next_power_of_2(dim // 2),
        enable_fp_fusion=False,
    )
    return out

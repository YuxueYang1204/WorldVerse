"""Parallel decoding distillation (PDD) multi-interval output head for WorldVerse-AR."""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class PDDConfig:
    N: int = 128
    L_min: int = 16
    L_max: int = 32
    shift: float = 5.0
    eval_nfe: int = 4

    def __post_init__(self):
        for name in ("N", "L_min", "L_max", "eval_nfe"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"PDD {name} must be a positive integer")
        if not self.L_min <= self.L_max <= self.N or self.N % self.L_min:
            raise ValueError("PDD requires L_min <= L_max <= N and N % L_min == 0")
        if not math.isfinite(self.shift) or self.shift <= 0:
            raise ValueError("PDD shift must be finite and positive")
        self.block_length(self.eval_nfe)

    def block_length(self, nfe: int) -> int:
        if isinstance(nfe, bool) or not isinstance(nfe, int) or nfe <= 0 or self.N % nfe:
            raise ValueError(f"PDD NFE must be a positive divisor of N={self.N}")
        length = self.N // nfe
        if not self.L_min <= length <= self.L_max or length % self.L_min:
            raise ValueError(f"PDD NFE={nfe} is outside the trained block lengths")
        return length


def pdd_sigmas(config: PDDConfig, *, device=None) -> torch.Tensor:
    values = torch.linspace(1, 0, config.N + 1, device=device, dtype=torch.float32)
    return config.shift * values / (1 + (config.shift - 1) * values)


def inference_projection(config: PDDConfig, nfe: int, step_index: int, *, device=None) -> torch.Tensor:
    length = config.block_length(nfe)
    if not 0 <= step_index < nfe:
        raise ValueError("invalid PDD inference step")
    start = step_index * length
    end = start + length
    sigmas = pdd_sigmas(config, device=device)
    mix = torch.zeros(1, config.N, device=device)
    mix[0, start:end] = (sigmas[start + 1 : end + 1] - sigmas[start:end]) / (sigmas[end] - sigmas[start])
    return mix


class PDDProjection(torch.nn.Module):
    def __init__(self, in_features, out_features, intervals, patch_size, *, device, dtype):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.intervals = intervals
        self.patch_size = tuple(patch_size)
        self.weight = torch.nn.Parameter(torch.empty(intervals * out_features, in_features, device=device, dtype=dtype))
        self.bias = torch.nn.Parameter(torch.empty(intervals * out_features, device=device, dtype=dtype))

    def forward(self, hidden: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
        if mix.ndim != 2 or mix.shape[1] != self.intervals:
            raise ValueError("PDD projection weights must have shape [mixtures, N]")
        mix = mix.to(device=self.weight.device, dtype=self.weight.dtype)
        weight = torch.einsum("mn,noi->moi", mix, self.weight.reshape(self.intervals, self.out_features, self.in_features))
        bias = torch.einsum("mn,no->mo", mix, self.bias.reshape(self.intervals, self.out_features))
        pt, ph, pw = self.patch_size
        channels = self.out_features // (pt * ph * pw)
        mixtures = mix.shape[0]
        weight = weight.reshape(mixtures, pt, ph, pw, channels, self.in_features)
        weight = weight.permute(1, 2, 3, 0, 4, 5).reshape(mixtures * self.out_features, self.in_features)
        bias = bias.reshape(mixtures, pt, ph, pw, channels).permute(1, 2, 3, 0, 4).reshape(-1)
        return F.linear(hidden, weight, bias)


def setup_pdd_head(head, config: PDDConfig):
    existing = getattr(head, "pdd_head", None)
    if existing is not None:
        if existing.intervals != config.N:
            raise ValueError("checkpoint PDD head count does not match the model")
        return
    baseline = head.head
    projection = PDDProjection(
        baseline.in_features,
        baseline.out_features,
        config.N,
        head.patch_size,
        device=baseline.weight.device,
        dtype=baseline.weight.dtype,
    )
    with torch.no_grad():
        projection.weight.copy_(baseline.weight.repeat(config.N, 1))
        projection.bias.copy_(baseline.bias.repeat(config.N))
    head.pdd_head = projection
    baseline.requires_grad_(False)

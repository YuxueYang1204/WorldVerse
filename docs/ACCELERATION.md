# Inference Acceleration & Multi-GPU Guide

Both [worldverse.yaml](../configs/worldverse.yaml) and [worldverse_ar.yaml](../configs/worldverse_ar.yaml) enable acceleration by default. Either launch script accepts the CLI flags below to override them for a single run.

## Checking the active settings

At startup, rank 0 prints the active `attn_backend`, sequence-parallel size (`sp`), `cfg_parallel`, and acceleration flags, and writes them to `run_info.json`. On eight compatible GPUs, expect `attn_backend=sage` with all seven switches enabled (`sp=4, cfg_parallel=True` for WorldVerse; `sp=8, cfg_parallel=False` for WorldVerse-AR). The CPU-only `--check-only` mode reports requested settings without probing CUDA kernels (so `fused_norm_rope` shows `auto`).

## Acceleration Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--resident-models` / `--no-resident-models` | on | Keep models on GPU. Single-GPU scripts pass `--no-resident-models` for stage-boundary CPU offload. |
| `--kv-cache` / `--no-kv-cache` | on | Cache cross-attention K/V per prompt and reuse each AR window's clean prefix across all four denoising steps. |
| `--condition-cache` / `--no-condition-cache` | on | Reuse static text/image embeddings, camera Q/K projections, and rendering features across denoising steps. |
| `--attn-backend {sdpa,sage,fa3,fa2,auto}` | `sage` | Self-attention kernel for DiT and the control branch (`sdpa` for built-in PyTorch attention; `fa3`/`fa2` require FlashAttention). |
| `--fp8-dit` / `--no-fp8-dit` | on | Rowwise FP8 matrix multiplication for selected DiT projections and MLPs, returning BF16 outputs. Requires SM90+ with rowwise FP8 support. |
| `--fused-norm-rope` / `--no-fused-norm-rope` | auto | Fused Triton BF16 Q/K RMSNorm + rotary embeddings on NVIDIA SM80+. |
| `--fused-sp-qkv` / `--no-fused-sp-qkv` | auto | Combine Q/K/V exchanges into one `all_to_all` when `SP > 1`. |
| `--lightvae-lite` / `--no-lightvae-lite` | on | Decode with LightVAE Lite v1 while keeping the original Wan2.1 encoder. |

## Fallbacks & Overrides

The presets explicitly request SageAttention and FP8 DiT, and the two are independent: if SageAttention is unavailable, pass `--attn-backend sdpa`; on GPUs without rowwise FP8 support (e.g., A100/A800), pass `--no-fp8-dit` even when using SageAttention.

```bash
# Example with built-in PyTorch attention and BF16 DiT (e.g., A100/A800)
NUM_GPUS=8 INPUT_DIR=./examples/classroom_one_loop_ar OUTPUT_DIR=./outputs/classroom_sdpa \
  bash scripts/run_ar.sh --width 1280 --height 720 --fps 12 --seed 0 --attn-backend sdpa --no-fp8-dit
```

- **SageAttention build**: [setup.py](https://github.com/thu-ml/SageAttention/blob/d9704247a5139ab4c03bf7fc6b35cc0e2cbb5ea4/setup.py#L89-L138) detects visible GPUs; when compiling on a CPU node, set `TORCH_CUDA_ARCH_LIST` to the target compute capability (RTX 50-series requires CUDA 12.8+).
- **Attention auto-selection**: only `--attn-backend auto` probes installed kernels in the order SageAttention 2 → FlashAttention 3 → FlashAttention 2 → PyTorch SDPA.
- **LightVAE & fusion overrides**: pass `--no-lightvae-lite` to use the bundled Wan2.1 VAE decoder, override paths via `WORLDVERSE_LIGHTVAE_REPO` / `WORLDVERSE_LIGHTVAE_CKPT` (`--lightvae-repo` / `--lightvae-ckpt`), and pass `--no-fused-norm-rope` or `--no-fused-sp-qkv` to disable auto-enabled fusion kernels.
- **Determinism**: SageAttention, FP8, fused norm+RoPE, and LightVAE can slightly change outputs at a fixed seed; `--fused-sp-qkv` only changes communication and is numerically identical.

## Multi-GPU Parallelism

Both launch scripts default to `NUM_GPUS=1` (CPU offload). Sequence parallelism (SP) shards tokens across GPUs while each GPU holds a copy of the denoiser weights. Because SP must divide both the backbone's 40 heads and the control branch's 16 heads, supported SP sizes are **1, 2, 4, and 8**:

| Launch script | Multi-GPU `NUM_GPUS` | SP |
| --- | --- | --- |
| `scripts/run.sh` | 2, 4, 8, 16 | `NUM_GPUS / 2` for each of the two CFG branches |
| `scripts/run_ar.sh` | 2, 4, 8 | `NUM_GPUS` |

Reference tokens (after removing `first_frame`) and target tokens must each be divisible by SP—for streaming, this applies to every chunk (including the final partial chunk) and the retained history. To guarantee this for any frame count, choose a resolution where tokens per frame `(width / 16) × (height / 16)` divide by SP (e.g., `832 × 480` = 1,560 and `1280 × 720` = 3,600, both divisible by 8).

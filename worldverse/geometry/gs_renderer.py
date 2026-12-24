"""Optional 3D Gaussian Splatting condition loading (.spz / .pt) and gsplat rendering.

Both ``spz`` and ``gsplat`` are imported lazily so camera-only and pre-rendered
``.npy`` inference work without compiling CUDA or C++ extensions.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch


def _torch_load_weights(path: str, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _load_spz_checkpoint(ckpt_path: str) -> dict:
    try:
        import spz  # type: ignore
    except ImportError as error:
        raise ImportError(
            "Loading .spz 3D Gaussians requires the standard `spz` package "
            "(https://github.com/nianticlabs/spz). Install it or supply rendering.npy."
        ) from error

    cloud = spz.load_spz(str(ckpt_path))
    n = int(cloud.num_points)
    means = torch.from_numpy(np.asarray(cloud.positions, dtype=np.float32).reshape(n, 3).copy())
    scales = torch.from_numpy(np.asarray(cloud.scales, dtype=np.float32).reshape(n, 3).copy())
    rotations_xyzw = np.asarray(cloud.rotations, dtype=np.float32).reshape(n, 4)
    quats_wxyz = np.stack(
        [rotations_xyzw[:, 3], rotations_xyzw[:, 0], rotations_xyzw[:, 1], rotations_xyzw[:, 2]],
        axis=1,
    )
    opacities = torch.from_numpy(np.asarray(cloud.alphas, dtype=np.float32).reshape(n).copy())
    sh0 = torch.from_numpy(np.asarray(cloud.colors, dtype=np.float32).reshape(n, 3).copy()).reshape(n, 1, 3)
    sh_dim = (int(cloud.sh_degree) + 1) ** 2 - 1
    sh = np.asarray(cloud.sh, dtype=np.float32)
    shN = torch.from_numpy(sh.reshape(n, sh_dim, 3).copy()) if sh_dim else torch.zeros(n, 0, 3)
    return {
        "means": means.float(),
        "quats": torch.from_numpy(quats_wxyz.copy()).float(),
        "scales": scales.float(),
        "opacities": opacities.float(),
        "sh0": sh0.float(),
        "shN": shN.float(),
    }


def load_external_gaussian_splats(ckpt_path: str | Path, device) -> dict:
    """Load a .spz or .pt 3D Gaussian file into render-ready tensors on ``device``."""
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Gaussian file does not exist: {path}")
    if path.suffix.lower() == ".spz":
        ckpt = _load_spz_checkpoint(str(path))
    else:
        ckpt = _torch_load_weights(str(path), map_location="cpu")
        if "splats" in ckpt:
            ckpt = ckpt["splats"]

    means = ckpt["means"].float().to(device)
    quats = ckpt["quats"].float().to(device)
    scales = torch.exp(ckpt["scales"].float().to(device))
    opacities = torch.sigmoid(ckpt["opacities"].float().to(device))

    if "sh" in ckpt:
        sh = ckpt["sh"].float().to(device)
    else:
        sh0 = ckpt["sh0"].float().to(device)
        shN = ckpt.get("shN", None)
        sh = torch.cat([sh0, shN.float().to(device)], dim=1) if shN is not None else sh0

    num_sh_coeffs = int(sh.shape[1])
    sh_degree = int(round(math.sqrt(num_sh_coeffs) - 1))
    if (sh_degree + 1) ** 2 != num_sh_coeffs:
        raise ValueError(f"cannot infer SH degree from {num_sh_coeffs} coefficients in {path}")

    return {
        "means": means,
        "quats": quats,
        "scales": scales,
        "opacities": opacities,
        "colors": sh,
        "sh_degree": sh_degree,
    }


def render_external_gaussian_splats(
    splats: dict,
    poses_c2w: torch.Tensor,
    intrs: torch.Tensor,
    height: int,
    width: int,
    chunk_frames: int = 5,
) -> dict:
    """Render RGB, expected camera-Z depth, and opacity with ``gsplat``."""
    try:
        from gsplat.rendering import rasterization
    except ImportError as error:
        raise ImportError(
            "Online 3D Gaussian rendering requires `gsplat` (e.g. `pip install gsplat>=1.5.0`). "
            "Install `gsplat` or supply rendering.npy instead of geometry.spz."
        ) from error

    batch, frames, _, _ = poses_c2w.shape
    if batch != 1:
        raise ValueError(f"gsplat Gaussian rendering expects batch_size=1, got B={batch}")

    viewmats = torch.linalg.inv(poses_c2w.reshape(batch * frames, 4, 4).float())
    ks = intrs.reshape(batch * frames, 3, 3).float()
    sh_degree = int(splats["sh_degree"])
    chunk_frames = max(1, min(int(chunk_frames or frames), frames))

    rgbs, depths, alphas_out = [], [], []
    with torch.no_grad():
        for start in range(0, frames, chunk_frames):
            end = min(start + chunk_frames, frames)
            renders, alphas, _ = rasterization(
                means=splats["means"],
                quats=splats["quats"],
                scales=splats["scales"],
                opacities=splats["opacities"],
                colors=splats["colors"],
                viewmats=viewmats[start:end],
                Ks=ks[start:end],
                width=width,
                height=height,
                sh_degree=sh_degree,
                render_mode="RGB+ED",
                near_plane=0.01,
                far_plane=1e10,
                packed=False,
            )
            rgb = renders[..., :3].clamp(0.0, 1.0)
            depth = (
                renders[..., 3:4].clamp_min(0.0)
                if renders.shape[-1] > 3
                else torch.zeros(rgb.shape[:-1] + (1,), device=rgb.device, dtype=rgb.dtype)
            )
            alpha = alphas[..., :1].clamp(0.0, 1.0)
            rgbs.append(rgb)
            depths.append(depth)
            alphas_out.append(alpha)

    return {
        "rgb": torch.cat(rgbs, dim=0).reshape(batch, frames, height, width, 3),
        "depth": torch.cat(depths, dim=0).reshape(batch, frames, height, width, 1),
        "alpha": torch.cat(alphas_out, dim=0).reshape(batch, frames, height, width, 1),
    }

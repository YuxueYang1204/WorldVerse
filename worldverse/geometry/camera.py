"""Camera geometry validation, scale normalization, and aspect-preserving resize/crop."""
from __future__ import annotations

import numpy as np


def validate_cameras(poses, intrinsics):
    """Validate OpenCV c2w [N,4,4] extrinsics and pinhole [N,3,3] intrinsics."""
    poses = np.asarray(poses, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or intrinsics.shape != (len(poses), 3, 3):
        raise ValueError("invalid camera shapes; expected poses [N,4,4] and intrinsics [N,3,3]")
    if not np.isfinite(poses).all() or not np.isfinite(intrinsics).all():
        raise ValueError("camera poses or intrinsics contain NaN or Inf")
    np.testing.assert_allclose(poses[:, 3], np.tile([0, 0, 0, 1], (len(poses), 1)), rtol=0, atol=1e-6)
    rotation = poses[:, :3, :3]
    np.testing.assert_allclose(
        rotation.transpose(0, 2, 1) @ rotation,
        np.broadcast_to(np.eye(3), rotation.shape),
        rtol=0,
        atol=1e-6,
    )
    np.testing.assert_allclose(np.linalg.det(rotation), 1.0, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(intrinsics[:, 2], np.tile([0, 0, 1], (len(poses), 1)))
    if (intrinsics[:, [0, 1], [0, 1]] <= 0).any() or (intrinsics[:, [0, 1], [1, 0]] != 0).any():
        raise ValueError("intrinsics must be positive zero-skew pinhole matrices")
    return poses, intrinsics


def robust_camera_origin_divisor(camera_poses) -> float:
    """Compute one robust p90 translation scale from the input cameras, including the anchor."""
    poses = np.asarray(camera_poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) == 0:
        raise ValueError(f"camera_poses must have shape [N,4,4] with N>0, got {poses.shape}")
    centers = poses[:, :3, 3]
    if not np.isfinite(centers).all():
        raise ValueError("camera centers contain NaN or Inf")
    center = np.median(centers, axis=0)
    distances = np.linalg.norm(centers - center[None], axis=1)
    # A single view or co-located cameras give no translation baseline.
    scale = float(np.quantile(distances, 0.9))
    return max(scale, 1.0e-6) if scale > 0 else 1.0


def resize_crop_geometry(src_w, src_h, width, height):
    """Shared cover resize and integer crop offsets for pixels and calibration."""
    scale = max(width / src_w, height / src_h)
    rw, rh = max(round(src_w * scale), width), max(round(src_h * scale), height)
    return rw, rh, (rw - width) // 2, (rh - height) // 2

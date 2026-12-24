"""One posed-image package for camera-only, SPZ and pre-rendered inference."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from ..geometry.camera import resize_crop_geometry, robust_camera_origin_divisor, validate_cameras


@dataclass
class LoadedSceneInputs:
    width: int
    height: int
    prompt: str
    camera_origin_divisor: float
    first_frame_image: np.ndarray
    target_poses: np.ndarray
    target_intrinsics: np.ndarray
    reference_images: np.ndarray | None
    reference_poses: np.ndarray | None
    reference_intrinsics: np.ndarray | None
    gaussian_path: Path | None
    rendering: np.memmap | None
    mask: np.memmap | None

    @property
    def conditioning(self):
        if self.gaussian_path is not None:
            return "spz"
        return "prerendered" if self.rendering is not None else "camera_only"

    def read_window(self, indices):
        """Read just the selected target views, returning [1,F,C,H,W] tensors."""
        data = {}
        for name, source in (("rendering", self.rendering), ("mask", self.mask)):
            if source is None:
                continue
            # Advanced indexing copies the active frames out of the read-only mapping.
            values = source[indices]
            if name == "mask":
                if values.max() > 1:
                    raise ValueError("mask.npy must contain only 0 and 1")
            elif (not np.isfinite(values).all() or values.min() < 0
                  or values[..., :3].max() > 1 or values[..., 4].max() > 1):
                raise ValueError("rendering.npy requires finite RGB and opacity in [0,1] and nonnegative depth")
            frames = torch.from_numpy(values).permute(0, 3, 1, 2)
            h, w = source.shape[1:3]
            if (w, h) != (self.width, self.height):
                rw, rh, x, y = resize_crop_geometry(w, h, self.width, self.height)
                if name == "mask":
                    frames = F.interpolate(frames, (rh, rw), mode="nearest-exact")
                else:
                    frames = F.interpolate(frames, (rh, rw), mode="bilinear", align_corners=False)
                frames = frames[:, :, y:y + self.height, x:x + self.width]
            if name == "mask":
                data["rendered_mask"] = frames[None]
            else:
                rgb, depth, opacity = frames.split((3, 1, 1), dim=1)
                data.update(rendered_rgb=rgb[None], rendered_depth=depth[None], rendered_opacity=opacity[None])
        return data


def _mapped(path, shape, dtype):
    if not path.exists():
        return None
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.shape != shape or array.dtype != dtype:
        raise ValueError(f"{path}: expected {shape} {np.dtype(dtype)}, got {array.shape} {array.dtype}")
    return array


def load_scene_inputs(input_dir: str | Path, *, width: int | None = None, height: int | None = None):
    root = Path(input_dir).expanduser().resolve()
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    required = {"width", "height", "prompt", "units", "first_frame"}
    if not isinstance(meta, dict) or required - meta.keys():
        raise ValueError(f"meta.json requires {sorted(required)}")
    if not isinstance(meta["prompt"], str) or meta["units"] not in ("meters", "arbitrary"):
        raise ValueError("Expected a string prompt and units of meters or arbitrary")
    w, h = meta["width"], meta["height"]
    if any(type(x) is not int or x <= 0 for x in (w, h)):
        raise ValueError("meta.json width and height must be positive integers")
    width = w if width is None else width
    height = h if height is None else height
    if any(type(x) is not int or x <= 0 or x % 16 for x in (width, height)) or width > w or height > h:
        raise ValueError(f"Output dimensions must be positive multiples of 16 and not exceed {w}x{h}")

    paths = sorted(p for p in (root / "reference").iterdir()
                   if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    files = [p.relative_to(root).as_posix() for p in paths]
    if meta["first_frame"] not in files:
        raise ValueError("first_frame must name an existing image relative to the package, e.g. reference/000.png")
    first = files.index(meta["first_frame"])
    with np.load(root / "cameras.npz", allow_pickle=False) as cameras:
        keys = ("reference_poses", "reference_intrinsics", "target_poses", "target_intrinsics")
        if set(cameras.files) != set(keys):
            raise ValueError(f"cameras.npz must contain exactly {keys}")
        rp, rk, tp, tk = (cameras[k] for k in keys)
    if any(a.dtype != np.float32 for a in (rp, rk, tp, tk)):
        raise ValueError("All four camera arrays must be float32")
    validate_cameras(rp, rk)
    validate_cameras(tp, tk)
    if len(rp) != len(paths) or not len(tp):
        raise ValueError("Expected one camera per input image and at least one target")
    if not (np.allclose(rp[first], tp[0], rtol=0, atol=1e-5)
            and np.allclose(rk[first], tk[0], rtol=0, atol=1e-5)):
        raise ValueError("The pose and intrinsics of the first target view must match first_frame")
    spz = root / "geometry.spz"
    rendering = _mapped(root / "rendering.npy", (len(tp), h, w, 5), np.float32)
    mask = _mapped(root / "mask.npy", (len(tp), h, w, 1), np.uint8)
    if spz.exists() and (not spz.is_file() or rendering is not None):
        raise ValueError("Expected a single geometry.spz file or rendering.npy, never both")
    if mask is not None and rendering is None and not spz.exists():
        raise ValueError("mask.npy requires geometry.spz or rendering.npy")

    rw, rh, x, y = resize_crop_geometry(w, h, width, height)
    transform = np.array([[rw / w, 0, -x], [0, rh / h, -y], [0, 0, 1]])
    images = []
    for path in paths:
        with Image.open(path) as im:
            if im.size != (w, h):
                raise ValueError(f"{path}: image size {im.size} differs from meta.json {(w, h)}")
            im = im.convert("RGB").resize((rw, rh), Image.Resampling.BILINEAR)
            images.append(np.asarray(im.crop((x, y, x + width, y + height))))
    anchor = images.pop(first)
    keep = np.arange(len(rp)) != first
    # rp includes the first frame exactly once. Future targets never set the scale.
    if "divisor" in meta:
        divisor = meta["divisor"]
        if type(divisor) not in (int, float) or not 0 < divisor < float("inf"):
            raise ValueError("meta.json divisor must be a finite positive number")
        divisor = float(divisor)
    else:
        divisor = 5.0 if meta["units"] == "meters" else robust_camera_origin_divisor(rp)
    return LoadedSceneInputs(
        width=width, height=height, prompt=meta["prompt"], camera_origin_divisor=divisor,
        first_frame_image=anchor, target_poses=tp,
        target_intrinsics=(transform @ tk).astype(np.float32),
        reference_images=np.stack(images) if images else None,
        reference_poses=rp[keep] if images else None,
        reference_intrinsics=(transform @ rk[keep]).astype(np.float32) if images else None,
        gaussian_path=spz if spz.is_file() else None, rendering=rendering, mask=mask,
    )


def scene_to_pipeline_kwargs(scene: LoadedSceneInputs, device, dtype=torch.bfloat16) -> dict:
    def pixels(array):
        return torch.tensor(array).movedim(-1, -3).unsqueeze(0).float().div_(255).to(device=device, dtype=dtype)

    kwargs = dict(
        target_poses=torch.from_numpy(scene.target_poses)[None].to(device),
        target_intrs=torch.from_numpy(scene.target_intrinsics)[None].to(device),
        first_frame_image=pixels(scene.first_frame_image),
        height=scene.height, width=scene.width, num_frames=len(scene.target_poses),
        camera_origin_divisor=scene.camera_origin_divisor, prompt=scene.prompt,
        gaussian_ckpt_path=scene.gaussian_path,
        read_window=scene.read_window if scene.rendering is not None or scene.mask is not None else None,
    )
    if scene.reference_images is not None:
        kwargs.update(
            reference_images=pixels(scene.reference_images),
            reference_poses=torch.from_numpy(scene.reference_poses)[None].to(device),
            reference_intrs=torch.from_numpy(scene.reference_intrinsics)[None].to(device),
        )
    return kwargs

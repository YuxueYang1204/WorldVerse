# Model Input Package Format

WorldVerse and WorldVerse-AR share a single input package format containing metadata, reference images, cameras, and optional rendering guidance.

## 1. Directory structure

```text
scene/
├── meta.json        # required
├── cameras.npz      # required
├── reference/       # required
│   ├── 000.png
│   └── 001.png
├── geometry.spz     # optional, mutually exclusive with rendering.npy
├── rendering.npy    # optional
└── mask.npy         # optional, requires geometry.spz or rendering.npy
```

For camera-only generation, omit `geometry.spz`, `rendering.npy`, and `mask.npy`.

## 2. Metadata (`meta.json`)

Include all five required fields below (`width`/`height` are positive integers matching the input images; use `""` for an empty prompt):

```json
{
  "prompt": "A sunlit room.",
  "units": "meters",
  "first_frame": "reference/001.png",
  "width": 1920,
  "height": 1080
}
```

The loader resolves the camera translation scale (`divisor`, recorded in `run_info.json`) once per scene:

- `units: "meters"` uses a fixed divisor of `5.0`.
- `units: "arbitrary"` uses the 90th percentile of distances from the input camera centers (including `first_frame` once, excluding targets) to their coordinate-wise median. A zero estimate gives `1.0`, and positive estimates are floored at `1e-6`.
- Add `"divisor": <positive float>` to override either setting.

## 3. Reference images (`reference/`)

Store all input images directly in `reference/` as RGB PNG or JPEG files at the declared `width × height`. The loader sorts filenames lexicographically (including `first_frame`), so `reference_poses[i]` and `reference_intrinsics[i]` must correspond to image `i` in that sorted order.

Set `first_frame` to its exact package-relative path (e.g., `reference/001.png`). It supplies the clean first-frame I2V and CLIP image conditions; the loader removes it and its camera from reference attention while preserving the order of the remaining views. A single input image leaves no additional references.

## 4. Camera parameters (`cameras.npz`)

Store exactly four finite `float32` arrays, where `R ≥ 1` counts all input images and `F ≥ 1` counts all target views (both include `first_frame`):

| Array | Shape | Order |
| --- | --- | --- |
| `reference_poses` | `[R, 4, 4]` | Lexicographic filename order in `reference/` |
| `reference_intrinsics` | `[R, 3, 3]` | Lexicographic filename order in `reference/` |
| `target_poses` | `[F, 4, 4]` | Output order |
| `target_intrinsics` | `[F, 3, 3]` | Output order |

Use OpenCV camera-to-world poses (`+X` right, `+Y` down, `+Z` forward). Convert OpenGL c2w poses by right-multiplying by `diag(1, -1, -1, 1)`.

- **Poses**: bottom row `[0, 0, 0, 1]` and orthonormal rotation with `det = +1` (atol `1e-6`).
- **Intrinsics**: zero-skew positive-focal pinhole matrix `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]` in pixels at the input resolution.
- **Target 0**: include `first_frame` explicitly at index `0` of both target arrays (pose and intrinsics must match within atol `1e-5`; the loader never inserts a frame).

WorldVerse generates all targets jointly (continuous trajectories, discrete views, or multi-route layouts). WorldVerse-AR expects targets ordered along a continuous path. No time IDs are required.

## 5. Rendering guidance

The loader infers the guidance mode from the files present.

### Camera only

For camera-only scenes (e.g., `shanghai_camera_only`, `peru_camera_only`), omit `geometry.spz`, `rendering.npy`, and `mask.npy`.

### 3D Gaussians and point clouds (`geometry.spz`)

Used by `car_trajectory`, `vase_orbit`, and `classroom_one_loop_ar`. Install the [Gaussian rendering dependencies](../README.md#optional-3d-gaussian-rendering) and provide `geometry.spz` in the same world coordinates and units as the cameras (store point clouds as Gaussians). Rendered directly at the output resolution with adjusted intrinsics.

### Pre-rendered inputs (`rendering.npy`)

Used by `tiger_colmap_points`. Save a finite `float32` array of shape **`[F, H, W, 5]`** in target order at the input resolution in `meta.json` (read via memory mapping). Keep the original rendered RGB at target 0; the clean first frame enters the model separately.

| Channels | Values |
| --- | --- |
| `0–2` | RGB in `[0, 1]` |
| `3` | Nonnegative expected camera-Z depth (unnormalized) |
| `4` | Opacity in `[0, 1]` |

### Optional keep mask (`mask.npy`)

With either rendering source, you may supply a `uint8` array of shape **`[F, H, W, 1]`** at the input resolution in target order (`1` = known, `0` = generate). The mask guides generation without guaranteeing an exact pixel copy. Omitting it yields an all-zero mask, including target 0.

## 6. Resolution and preprocessing

Default output size is `832 × 480`; override with `--width` and `--height` (positive multiples of 16 fitting within the input dimensions; see [multi-GPU SP requirements](ACCELERATION.md#multi-gpu-parallelism)). Images and pre-rendered channels use aspect-preserving bilinear resize + center crop (nearest-neighbor for masks), with intrinsics adjusted identically.

Both `geometry.spz` and `rendering.npy` share the same validation, VAE encoding, and depth normalization: positive depths with opacity strictly above `render_opacity_threshold` (default `0.5`) are normalized by their 98th percentile (over the full target set in bidirectional mode or the active window in streaming mode) and clamped to `[0, 1]`.

WorldVerse-AR loads the camera file for validation but never looks ahead to future chunks during generation—it reads or renders only the active window and writes each chunk as it finishes.

## 7. Package validation

After [downloading the weights](../README.md#model-weights), run a CPU preflight check at your intended output resolution:

```bash
NUM_GPUS=1 INPUT_DIR=./examples/car_trajectory \
  bash scripts/run.sh --width 832 --height 480 --check-only

NUM_GPUS=1 INPUT_DIR=./examples/classroom_one_loop_ar \
  bash scripts/run_ar.sh --width 1280 --height 720 --check-only
```

A successful check prints `preflight_ok` after validating metadata, image sizes, camera arrays, target 0 alignment, pre-rendered/mask values, and checkpoint headers. It skips rasterization, GPU kernels, and generation; check the [startup log](ACCELERATION.md#checking-the-active-settings) for actual multi-GPU runtime settings.

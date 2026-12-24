"""Lightweight CPU tests for WorldVerse and WorldVerse-AR inference."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest
from safetensors.torch import save_file
import torch

from worldverse.data import load_scene_inputs, scene_to_pipeline_kwargs
from worldverse.diffusion.pdd import PDDConfig, setup_pdd_head
from worldverse.models.ar_attention import ARConfig, configure_ar
from worldverse.models.camera_plucker import configure_plucker_conditioning
from worldverse.models.camera_rope import RankRoPEConfig, configure_rank_rope
from worldverse.models.controller import RenderingControlBranch
from worldverse.models.wan_dit import WanModel
from worldverse.pipelines.loader import build_pipeline, inspect_checkpoint, load_inference_config
from worldverse.pipelines.worldverse_pipeline import WorldVersePipeline
from worldverse.utils.inference_options import configure_inference, resolve_inference_options


class _TinyTokenizer:
    def __call__(self, prompts, return_mask=True, add_special_tokens=True):
        batch = len(prompts)
        ids = torch.ones((batch, 6), dtype=torch.long)
        for i, text in enumerate(prompts):
            ids[i, 0] = (sum(ord(c) for c in text) % 17) + 1
        return ids, torch.ones((batch, 6), dtype=torch.long)


class _TinyTextEncoder(torch.nn.Module):
    def __init__(self, text_dim=32):
        super().__init__()
        self.emb = torch.nn.Embedding(32, text_dim)

    def forward(self, ids, mask):
        return self.emb(ids)


class _TinyImageEncoder(torch.nn.Module):
    def encode_image(self, images):
        x = images[0]
        mean = x.mean(dim=(2, 3), keepdim=False)
        feat = torch.zeros((x.shape[0], 4, 1280), device=x.device, dtype=x.dtype)
        feat[:, :, :3] = mean[:, None, :]
        return feat


class _TinyVAE(torch.nn.Module):
    def __init__(self, z_dim=4, upsampling_factor=8):
        super().__init__()
        self.z_dim = z_dim
        self.upsampling_factor = upsampling_factor
        self.enc = torch.nn.Conv2d(3, z_dim, kernel_size=upsampling_factor, stride=upsampling_factor)
        self.dec = torch.nn.ConvTranspose2d(z_dim, 3, kernel_size=upsampling_factor, stride=upsampling_factor)

    def encode_framewise(self, x, device=None):
        b, c, f, h, w = x.shape
        z = self.enc(x.permute(0, 2, 1, 3, 4).reshape(b * f, c, h, w))
        return z.reshape(b, f, self.z_dim, z.shape[2], z.shape[3]).permute(0, 2, 1, 3, 4)

    def decode_framewise(self, z, device=None):
        b, c, f, h, w = z.shape
        rgb = torch.tanh(self.dec(z.permute(0, 2, 1, 3, 4).reshape(b * f, c, h, w)))
        return rgb.reshape(b, f, 3, rgb.shape[2], rgb.shape[3]).permute(0, 2, 1, 3, 4)


def build_tiny_pipeline(*, ar=None, seed=0):
    torch.manual_seed(seed)
    z_dim = 4
    spatial_stride = 8
    patch_size = (1, 2, 2)
    pack_stride = spatial_stride * patch_size[1]
    dim, num_heads = 256, 2
    ctl_dim, ctl_heads = 128, 2

    camera_cond = {
        "ray_pack_stride": pack_stride,
        "latent_stride": spatial_stride,
        "inject_block_ids": "all",
    }
    rope_cfg = RankRoPEConfig(
        backbone_quotas=(4, 2, 4, 4, 4, 4),
        control_branch_quotas=(2, 2, 2, 2, 2, 2),
    )
    pipe = WorldVersePipeline(
        device="cpu",
        torch_dtype=torch.float32,
        camera_condition_kwargs=camera_cond,
        use_depth_latents=True,
        rank_rope_config=rope_cfg,
    )
    pipe.tokenizer = _TinyTokenizer()
    pipe.text_encoder = _TinyTextEncoder(text_dim=32)
    pipe.image_encoder = _TinyImageEncoder()
    pipe.vae = _TinyVAE(z_dim=z_dim, upsampling_factor=spatial_stride)
    pipe.dit = WanModel(
        dim=dim,
        in_dim=2 * z_dim + 4,
        ffn_dim=dim * 2,
        out_dim=z_dim,
        text_dim=32,
        freq_dim=32,
        eps=1e-6,
        patch_size=patch_size,
        num_heads=num_heads,
        num_layers=2,
        has_image_input=True,
    )
    configure_plucker_conditioning(pipe.dit, **camera_cond)
    pipe.control_branch = RenderingControlBranch(
        control_layers=(0, 1),
        rgb_latent_dim=z_dim,
        depth_latent_dim=z_dim,
        use_depth_latents=True,
        scalar_proj_dim=16,
        scalar_spatial_stride=spatial_stride,
        patch_size=patch_size,
        has_image_input=True,
        dim=ctl_dim,
        backbone_dim=dim,
        use_backbone_input=True,
        num_heads=ctl_heads,
        ffn_dim=ctl_dim * 2,
        camera_condition=True,
        camera_token_dim=6 * pack_stride * pack_stride,
    )
    configure_rank_rope(pipe.dit, rope_cfg)
    configure_rank_rope(pipe.control_branch, rope_cfg, control=True)
    if ar is not None:
        configure_ar(pipe, ar)
        pdd_cfg = PDDConfig(N=128, L_min=16, L_max=32, shift=5.0, eval_nfe=4)
        setup_pdd_head(pipe.dit.head, pdd_cfg)
        pipe.pdd_config = pdd_cfg
    pipe.eval().requires_grad_(False)
    return pipe


def make_synthetic_inputs(num_frames=6, num_refs=2, height=32, width=32, *, with_gs=True):
    target_poses = torch.eye(4).view(1, 1, 4, 4).repeat(1, num_frames, 1, 1)
    for i in range(num_frames):
        target_poses[0, i, 0, 3] = 0.25 * i
        target_poses[0, i, 2, 3] = 0.1 * i
    target_intrs = (
        torch.tensor([[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]])
        .view(1, 1, 3, 3)
        .repeat(1, num_frames, 1, 1)
    )
    ref_poses = target_poses[:, :num_refs].clone()
    ref_intrs = target_intrs[:, :num_refs].clone()
    torch.manual_seed(123)
    ref_images = torch.rand(1, num_refs, 3, height, width)
    kwargs = dict(
        target_poses=target_poses,
        target_intrs=target_intrs,
        height=height,
        width=width,
        num_frames=num_frames,
        first_frame_image=ref_images[:, 0],
        reference_images=ref_images,
        reference_poses=ref_poses,
        reference_intrs=ref_intrs,
        camera_origin_divisor=2.0,
        prompt="A bright indoor room",
        negative_prompt="",
        seed=7,
    )
    if with_gs:
        kwargs.update(
            rendered_rgb=torch.rand(1, num_frames, 3, height, width),
            rendered_depth=torch.rand(1, num_frames, 1, height, width) * 5.0 + 0.5,
            rendered_opacity=torch.ones(1, num_frames, 1, height, width),
            rendered_mask=torch.zeros(1, num_frames, 1, height, width),
        )
    return kwargs


def test_bidirectional_rank_rope_and_cache_equivalence():
    pipe = build_tiny_pipeline()
    inputs = make_synthetic_inputs(num_frames=5, num_refs=2, with_gs=True)

    base_opts = {
        "resident_models": True,
        "fp8_dit": False,
        "fused_norm_rope": False,
        "lightvae_lite": False,
        "fused_sp_qkv": False,
    }
    configure_inference(pipe, {**base_opts, "kv_cache": False, "condition_cache": False}, "cpu")
    out_uncached = pipe(**inputs, num_inference_steps=3, cfg_scale=3.0, shift=5.0)

    configure_inference(pipe, {**base_opts, "kv_cache": True, "condition_cache": True}, "cpu")
    out_cached = pipe(**inputs, num_inference_steps=3, cfg_scale=3.0, shift=5.0)
    assert out_cached.shape == (1, 5, 3, 32, 32)
    assert torch.isfinite(out_cached).all()
    assert torch.allclose(out_uncached, out_cached, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("first_chunk_size,expected", [
    (None, [(0, 8), (8, 2)]),
    (10, [(0, 10)]),
])
def test_ar_4step_cache_equivalence(first_chunk_size, expected):
    pipe = build_tiny_pipeline(ar=ARConfig(chunk_size=8, sink_chunks=1, tail_chunks=1))
    inputs = make_synthetic_inputs(num_frames=10, num_refs=2, with_gs=True)
    inputs["ar_first_chunk_size"] = first_chunk_size
    base_opts = {
        "resident_models": True,
        "fp8_dit": False,
        "fused_norm_rope": False,
        "lightvae_lite": False,
        "fused_sp_qkv": False,
    }
    configure_inference(pipe, {**base_opts, "kv_cache": False, "condition_cache": False}, "cpu")
    out_uncached = pipe(**inputs, num_inference_steps=4, cfg_scale=1.0, shift=5.0)

    seen_chunks = []
    configure_inference(pipe, {**base_opts, "kv_cache": True, "condition_cache": True}, "cpu")
    out_cached = pipe(
        **inputs,
        num_inference_steps=4,
        cfg_scale=1.0,
        shift=5.0,
        on_rgb_chunk=lambda start, rgb: seen_chunks.append((start, rgb.shape[1])),
    )
    assert seen_chunks == expected
    assert torch.isfinite(out_cached).all()
    assert torch.allclose(out_uncached, out_cached, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("ar", [False, True])
def test_camera_only_cache(monkeypatch, ar):
    from worldverse.models import camera_plucker
    from worldverse.pipelines import worldverse_pipeline as model
    from worldverse.utils.inference_options import OPTIONS

    pipe = build_tiny_pipeline(ar=ARConfig(chunk_size=3) if ar else None)
    options = {key: spec[0] for key, spec in OPTIONS.items()}
    inputs = make_synthetic_inputs(num_frames=8, with_gs=False)
    if not ar:
        inputs.update(num_inference_steps=3, cfg_scale=3.)
    # Explicit black RGB and invalid depth exercise the full framewise encoder.
    maps = {k: torch.zeros_like(t) for k, t in make_synthetic_inputs(num_frames=8).items()
            if k.startswith("rendered_")}
    configure_inference(pipe, dict(options, kv_cache=False, condition_cache=False), "cpu")
    expected = pipe(**inputs, **maps, return_condition=True)

    calls = []
    encode = pipe.vae.encode_framewise

    def record(x, device):
        if torch.all(x == -1):
            calls.append(x.shape[2])
        return encode(x, device=device)

    monkeypatch.setattr(pipe.vae, "encode_framewise", record)
    for name in ("_build_freqs", "pack_plucker_map", "camera_to_plucker_map"):
        monkeypatch.setattr(model, name, Mock(wraps=getattr(model, name)))
    # Reference-only prefill imports the packing function from its defining module.
    monkeypatch.setattr(camera_plucker, "pack_plucker_map", model.pack_plucker_map)
    configure_inference(pipe, options, "cpu")
    actual = pipe(**inputs, return_condition=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert calls == [1]
    # One reference ray map, plus one target map per window.
    assert model.camera_to_plucker_map.call_count == (4 if ar else 2)
    # Three AR windows, two joint prefills and one reference-only prefill.
    assert model._build_freqs.call_count == (11 if ar else 2)
    assert model.pack_plucker_map.call_count == (8 if ar else 2)


@torch.no_grad()
def test_joint_kv_prefix_ownership(monkeypatch):
    from worldverse.models import ar_attention as ar

    monkeypatch.setattr(ar, "cache_joint_kv", lambda: True)
    capture = {}
    call = ar.ARLayerCall(ARConfig(), ((0, 3),), (0,), 2, clean=True,
                          capture=capture, context_tokens=3)
    key = torch.arange(20.).reshape(1, 5, 4)
    value = key + 10
    ar.chunk_attention(key, key, value, 1, call, lambda q, k, v, heads: q)
    assert capture[-1][0].data_ptr() == key.data_ptr()
    assert capture[0][1].data_ptr() == value[:, 2:].data_ptr()
    buffer = ar.JointKVBuffer([(i, *capture[i]) for i in (-1, 0)], target_tokens=1)
    prefix = torch.cat((key, value), dim=0)
    key.zero_()
    value.zero_()
    for step in (1., 2.):
        target = torch.full((1, 1, 4), step)
        keys, values = buffer.append_target(target, -target)
        torch.testing.assert_close(torch.cat((keys, values))[:, :5], prefix, rtol=0, atol=0)
        assert torch.equal(keys[:, 5:], target) and torch.equal(values[:, 5:], -target)


def test_output_reuses_pixels(tmp_path, monkeypatch):
    from worldverse.utils import io

    video = torch.tensor([0., .5, 1.]).reshape(1, 3, 1, 1).expand(2, 3, 2, 3)
    prediction = Mock()
    convert = Mock(wraps=io._tensor_to_uint8_nhwc)
    monkeypatch.setattr(io, "_tensor_to_uint8_nhwc", convert)
    io.write_frames(prediction, video, png_dir=tmp_path)
    assert convert.call_count == 1
    for i in range(2):
        saved = np.asarray(Image.open(tmp_path / f"{i:04d}.png"))
        np.testing.assert_array_equal(saved[0, 0], [0, 128, 255])
        np.testing.assert_array_equal(saved, prediction.append_data.call_args_list[i].args[0])


def test_render_drop():
    pipe = build_tiny_pipeline()
    inputs = make_synthetic_inputs(num_frames=4, num_refs=1, with_gs=True)
    with pytest.raises(ValueError, match="anchor frame 0"):
        pipe(**inputs, num_inference_steps=2, cfg_scale=1.0, render_drop_frames=[0])
    out = pipe(**inputs, num_inference_steps=2, cfg_scale=1.0, render_drop_frames=[2])
    assert out.shape == (1, 4, 3, 32, 32)


def make_package(root, count=2, frames=3):
    (root / "reference").mkdir()
    for i in range(count):
        Image.new("RGB", (64, 48), (80 + i, 90, 100)).save(root / f"reference/{i:03}.png")
    meta = dict(prompt="test", units="meters", first_frame=f"reference/{count-1:03}.png", width=64, height=48)
    (root / "meta.json").write_text(json.dumps(meta))
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], frames, axis=0)
    poses[:, 0, 3] = np.arange(frames)
    refs = np.repeat(poses[:1], count, axis=0)
    refs[:, 0, 3] = np.arange(count) - count + 1
    k = np.array([[60, 0, 32], [0, 60, 24], [0, 0, 1]], dtype=np.float32)
    np.savez(root / "cameras.npz", target_poses=poses, target_intrinsics=np.stack([k] * frames),
             reference_poses=refs, reference_intrinsics=np.stack([k] * count))
    return meta


@pytest.mark.parametrize("guided,flags,images,comparison", [
    (True, [], False, True),
    (True, ["--joint-targets"], False, True),
    (True, ["--save-images", "--no-comparison"], True, False),
    (False, ["--comparison"], False, False),
])
def test_cli_output_selection(tmp_path, monkeypatch, guided, flags, images, comparison):
    import sys
    from contextlib import nullcontext

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import infer

    make_package(tmp_path, frames=3)
    if guided:
        (tmp_path / "geometry.spz").touch()
    out = tmp_path / "out"
    writers = {}
    cameras = {}

    def writer(path, fps):
        writers[path.name] = Mock()
        return nullcontext(writers[path.name])

    def generate(**kwargs):
        assert kwargs["ar_first_chunk_size"] == (3 if "--joint-targets" in flags else None)
        cameras["poses"] = kwargs["target_poses"][0].numpy()
        cameras["intrinsics"] = kwargs["target_intrs"][0].numpy()
        chunks = [(0, 3)] if "--joint-targets" in flags else [(0, 2), (2, 1)]
        for start, count in chunks:
            rgb = torch.ones(1, count, 3, 32, 32)
            rendered = torch.zeros(1, count, 32, 32, 3) if guided else None
            kwargs["stream_output"](start, rgb, rendered)

    generate.loaded_tensors = 0
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(infer, "build_pipeline", lambda *args, **kwargs: generate)
    monkeypatch.setattr(infer, "configure_inference", lambda *args: None)
    monkeypatch.setattr(infer, "open_video_writer", writer)
    monkeypatch.setattr(sys, "argv", [
        "infer.py", "--config", str(Path(infer.__file__).parent / "configs/worldverse_ar.yaml"),
        "--checkpoint", str(tmp_path), "--input", str(tmp_path), "--output", str(out),
        "--width", "32", "--height", "32", "--attn-backend", "sdpa", *flags,
    ])
    infer.main()
    assert list(out.glob("*.json")) == [out / "run_info.json"]
    info = json.loads((out / "run_info.json").read_text())
    assert info["attn_backend"] == "sdpa"
    assert info["options"]["fused_norm_rope"] is False
    assert info["options"]["fused_sp_qkv"] is False
    assert info["target_layout"] == ("joint" if "--joint-targets" in flags else "streaming")
    width, height = info["resolution"]
    scene = load_scene_inputs(tmp_path, width=width, height=height)
    np.testing.assert_array_equal(scene.target_poses, cameras["poses"])
    np.testing.assert_array_equal(scene.target_intrinsics, cameras["intrinsics"])
    assert writers["prediction.mp4"].append_data.call_count == 3
    assert ("rendering_vs_generation.mp4" in writers) == comparison
    if comparison:
        frames = writers["rendering_vs_generation.mp4"].append_data.call_args_list
        assert len(frames) == 3
        for call in frames:
            pair = call.args[0]
            assert pair.shape == (32, 64, 3)
            assert not pair[:, :32].any() and (pair[:, 32:] == 255).all()
    assert (out / "images").is_dir() == images
    if images:
        assert sorted(p.name for p in (out / "images").iterdir()) == ["0000.png", "0001.png", "0002.png"]


def test_package_anchor_crop_and_scale(tmp_path):
    meta = make_package(tmp_path)
    scene = load_scene_inputs(tmp_path, width=32, height=32)
    assert scene.conditioning == "camera_only" and scene.camera_origin_divisor == 5
    assert scene.first_frame_image[0, 0, 0] == 81 and scene.reference_images[0, 0, 0, 0] == 80
    assert scene.reference_poses[:, 0, 3].tolist() == [-1.]
    assert scene.target_poses[:, 0, 3].tolist() == [0., 1., 2.]
    np.testing.assert_array_equal(scene.target_intrinsics[0], scene.reference_intrinsics[0])
    np.testing.assert_allclose(scene.target_intrinsics[0], [[60 * 43 / 64, 0, 16.5], [0, 40, 16], [0, 0, 1]])
    meta["units"] = "arbitrary"
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    assert load_scene_inputs(tmp_path).camera_origin_divisor == pytest.approx(0.5)


def test_package_divisor(tmp_path):
    meta = make_package(tmp_path, count=1)
    path = tmp_path / "meta.json"
    path.write_text(json.dumps(dict(meta, units="arbitrary")))
    assert load_scene_inputs(tmp_path).camera_origin_divisor == 1.
    for units in ("meters", "arbitrary"):
        path.write_text(json.dumps(dict(meta, units=units, divisor=2.5)))
        assert load_scene_inputs(tmp_path).camera_origin_divisor == 2.5
    for invalid in (None, True, 0, -1, "5", float("inf"), float("nan")):
        path.write_text(json.dumps(dict(meta, divisor=invalid)))
        with pytest.raises(ValueError, match="divisor"):
            load_scene_inputs(tmp_path)


def test_ar_no_lookahead(tmp_path, monkeypatch):
    from importlib import import_module
    from worldverse.utils.inference_options import OPTIONS

    pipe = build_tiny_pipeline(ar=ARConfig(chunk_size=3))
    configure_inference(pipe, {key: spec[0] for key, spec in OPTIONS.items()}, "cpu")
    rollout = import_module("worldverse.diffusion.ar_rollout")
    replay = rollout.camera_chunks
    emitted = []

    def consume(poses, intrinsics, config, first_chunk_size):
        for chunk in replay(poses, intrinsics, config, first_chunk_size):
            before = len(emitted)
            yield chunk
            # Asking for the next camera chunk must follow output of this one.
            assert len(emitted) == before + 1

    monkeypatch.setattr(rollout, "camera_chunks", consume)

    def run(length):
        root = tmp_path / str(length)
        root.mkdir()
        meta = make_package(root, frames=length)
        (root / "meta.json").write_text(json.dumps(dict(meta, units="arbitrary")))
        with np.load(root / "cameras.npz") as data:
            arrays = dict(data)
        arrays["target_poses"][8:, 0, 3] *= 1000
        arrays["target_intrinsics"][8:, 0, 0] *= 2
        np.savez(root / "cameras.npz", **arrays)
        maps = np.ones((length, 48, 64, 5), np.float32)
        maps[8:, ..., 3] = 1000
        np.save(root / "rendering.npy", maps)
        scene = load_scene_inputs(root, width=32, height=32)
        assert scene.camera_origin_divisor == .5
        inputs = scene_to_pipeline_kwargs(scene, device="cpu", dtype=torch.float32)
        inputs.pop("num_frames")
        emitted.clear()
        pipe(**inputs, ar_first_chunk_size=2, seed=9,
             stream_output=lambda start, rgb, render: emitted.append(rgb))
        return torch.cat(emitted, dim=1)

    short, long = run(8), run(12)
    assert short.shape[1] == 8 and long.shape[1] == 12
    torch.testing.assert_close(short, long[:, :8], rtol=0, atol=0)


def test_package_validation(tmp_path):
    meta = make_package(tmp_path)
    for invalid in ("reference/000.png", "reference/missing.png", "/reference/001.png", 1):
        (tmp_path / "meta.json").write_text(json.dumps(dict(meta, first_frame=invalid)))
        with pytest.raises(ValueError):
            load_scene_inputs(tmp_path)
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="exceed"):
        load_scene_inputs(tmp_path, width=80)
    np.save(tmp_path / "rendering.npy", np.zeros((3, 32, 32, 5), np.float32))
    with pytest.raises(ValueError, match="rendering.npy"):
        load_scene_inputs(tmp_path, width=32, height=32)
    np.save(tmp_path / "rendering.npy", np.zeros((3, 48, 64, 5), np.float32))
    (tmp_path / "geometry.spz").touch()
    with pytest.raises(ValueError, match="never both"):
        load_scene_inputs(tmp_path)
    (tmp_path / "geometry.spz").unlink()
    Image.new("RGB", (32, 32)).save(tmp_path / "reference/000.png")
    with pytest.raises(ValueError, match="meta.json"):
        load_scene_inputs(tmp_path, width=32, height=32)


def test_spz_and_npy_share_guidance(tmp_path, monkeypatch):
    from worldverse.pipelines import worldverse_pipeline as model

    make_package(tmp_path, count=1)
    maps = np.full((3, 48, 64, 5), 0.25, np.float32)
    maps[..., 3] = np.arange(1, 4)[:, None, None]
    maps[..., 4] = 1
    np.save(tmp_path / "rendering.npy", maps)
    scene = load_scene_inputs(tmp_path, width=32, height=32)
    assert isinstance(scene.rendering, np.memmap)
    kwargs = scene_to_pipeline_kwargs(scene, device="cpu", dtype=torch.float32)
    assert "reference_images" not in kwargs
    pipe = build_tiny_pipeline()
    def sample():
        kwargs = scene_to_pipeline_kwargs(load_scene_inputs(tmp_path, width=32, height=32),
                                          device="cpu", dtype=torch.float32)
        return pipe(**kwargs, seed=7, num_inference_steps=2, cfg_scale=1., return_condition=True)
    _, raw = sample()
    assert torch.all(raw["rgb"][:, 0] == .25) and not raw["mask"].any()
    mask = np.zeros((3, 48, 64, 1), np.uint8)
    mask[1, :, 32:] = 1
    np.save(tmp_path / "mask.npy", mask)
    a, ca = sample()
    assert set(ca["mask"].unique().tolist()) == {0., 1.}
    assert not ca["mask"][:, :, 0].any()
    (tmp_path / "rendering.npy").unlink()
    (tmp_path / "geometry.spz").touch()
    monkeypatch.setattr(model, "load_external_gaussian_splats", lambda path, device: {})
    def render(splats, poses, intrs, h, w):
        assert (h, w) == (32, 32)
        assert intrs[0, 0, 0, 2] == 16.5
        vals = scene.read_window([0, 1, 2])
        return {k: vals["rendered_" + name].movedim(2, -1)
                for k, name in zip(("rgb", "depth", "alpha"), ("rgb", "depth", "opacity"))}
    monkeypatch.setattr(model, "render_external_gaussian_splats", render)
    b, cb = sample()
    torch.testing.assert_close(ca, cb, rtol=0, atol=0)
    torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("with_gs", [False, True])
def test_worldverse_stream_output(with_gs):
    pipe = build_tiny_pipeline()
    inputs = make_synthetic_inputs(num_frames=4, with_gs=with_gs)
    inputs.update(num_inference_steps=2, cfg_scale=3.)
    expected, conditions = pipe(**inputs, return_condition=True)
    assert set(conditions) == {"rgb", "depth", "opacity", "mask"}
    batches = []
    assert pipe(**inputs, stream_output=lambda *args: batches.append(args)) is None
    (start, video, rendering), = batches
    assert start == 0
    torch.testing.assert_close(video, expected, rtol=0, atol=0)
    torch.testing.assert_close(rendering, conditions["rgb"], rtol=0, atol=0)
    with pytest.raises(ValueError, match="return_condition=False"):
        pipe(**inputs, stream_output=lambda *args: None, return_condition=True)


def test_windowed_ar(tmp_path, monkeypatch):
    make_package(tmp_path, frames=10)
    maps = np.ones((10, 48, 64, 5), np.float32)
    maps[..., 0] = np.arange(10)[:, None, None] / 10.
    maps[..., 3] = np.arange(1, 11)[:, None, None]
    np.save(tmp_path / "rendering.npy", maps)
    scene = load_scene_inputs(tmp_path, width=32, height=32)
    kwargs = scene_to_pipeline_kwargs(scene, device="cpu", dtype=torch.float32)
    pipe = build_tiny_pipeline(ar=ARConfig(chunk_size=3, sink_chunks=1, tail_chunks=1))
    windows, chunks = [], []
    def read(ids):
        windows.append(ids)
        return scene.read_window(ids)
    def emit(start, rgb, rendered):
        assert start == sum(x.shape[1] for x in chunks)
        torch.testing.assert_close(rendered[0, :, 0, 0, 0], torch.arange(start, start + rgb.shape[1]) / 10.)
        chunks.append(rgb)
    # Dense inputs use the original full-window path as a numerical reference.
    kwargs.pop("read_window")
    expected = pipe(**kwargs, **scene.read_window(list(range(10))), seed=9)
    kwargs["read_window"] = read
    assert pipe(**kwargs, seed=9, stream_output=emit) is None
    assert windows == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]
    torch.testing.assert_close(expected, torch.cat(chunks, dim=1), rtol=0, atol=0)

    from worldverse.pipelines import worldverse_pipeline as model

    rendered_windows = []
    scales = []
    encoder = next(u for u in pipe.units if isinstance(u, model.WorldVerse_FramewiseVAEEncoder))
    normalize = encoder._depth_scales
    encoded = []
    encode = encoder._encode_framewise

    def record(pipe, tensor):
        encoded.append(tensor.shape[2])
        return encode(pipe, tensor)

    def measure(depth, opacity):
        scale = normalize(depth, opacity)
        scales.append(scale.item())
        return scale

    def render(splats, poses, intrs, height, width):
        ids = poses[0, :, 0, 3].int().tolist()
        rendered_windows.append(ids)
        values = scene.read_window(ids)
        return {name: values["rendered_" + key].movedim(2, -1)
                for name, key in zip(("rgb", "depth", "alpha"), ("rgb", "depth", "opacity"))}

    monkeypatch.setattr(encoder, "_depth_scales", measure)
    monkeypatch.setattr(encoder, "_encode_framewise", record)
    monkeypatch.setattr(model, "load_external_gaussian_splats", lambda path, device: {})
    monkeypatch.setattr(model, "render_external_gaussian_splats", render)
    kwargs.pop("read_window")
    kwargs["gaussian_ckpt_path"] = "geometry.spz"
    result = pipe(**kwargs, seed=9)
    assert rendered_windows == windows
    # RGB is encoded once per new frame, depth over the entire active window.
    assert encoded[-8::2] == [3, 3, 3, 1]
    assert encoded[-7::2] == [3, 6, 9, 7]
    assert scales == [3., 6., 9., 10.]
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("sink,tail", [(0, 1), (2, 2)])
def test_ar_render_cache_scope(sink, tail):
    pipe = build_tiny_pipeline(ar=ARConfig(chunk_size=3, sink_chunks=sink, tail_chunks=tail))
    inputs = make_synthetic_inputs(num_frames=16)
    maps = {k: inputs.pop(k) for k in list(inputs) if k.startswith("rendered_")}
    maps["rendered_mask"][:, 1::2] = 1
    inputs.update(ar_first_chunk_size=2, render_drop_frames=[1, 7], return_condition=True)
    reads = []

    def read(ids):
        reads.extend(ids)
        return {name: tensor[:, ids] for name, tensor in maps.items()}

    for _ in range(2):
        reads.clear()
        # Change the same frame IDs between requests to detect stale cache entries.
        maps["rendered_rgb"].mul_(0.5)
        expected = pipe(**inputs, **maps)
        actual = pipe(**inputs, read_window=read)
        assert reads == list(range(16))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_lightvae_lite_is_optional():
    class _Args:
        pass

    opts = resolve_inference_options(_Args(), {})
    assert opts["lightvae_lite"] is False
    pipe = build_tiny_pipeline()
    pipe.vae.z_dim = 16
    with pytest.raises(FileNotFoundError, match="--lightvae-lite requires"):
        configure_inference(pipe, {**opts, "lightvae_lite": True, "lightvae_repo": "/nonexistent/lightvae"}, "cpu")


@pytest.mark.parametrize("ar", [False, True])
def test_release_shards(tmp_path, monkeypatch, ar):
    source = build_tiny_pipeline(ar=ARConfig(chunk_size=8, sink_chunks=1, tail_chunks=1) if ar else None)

    components = dict(
        denoiser_index="index.json",
        text_encoder="text.pth",
        image_encoder="vision.safetensors",
        vae="vae.pth",
        tokenizer="tokenizer",
    )
    config = {
        "_class_name": "WorldVersePipeline",
        "model_type": "worldverse_ar" if ar else "worldverse",
        "format_version": 1,
        "denoiser_dtype": "float32",
        "components": components,
        "text_len": 512,
        "dit": dict(
            dim=256,
            in_dim=12,
            out_dim=4,
            ffn_dim=512,
            text_dim=32,
            freq_dim=32,
            eps=1e-6,
            patch_size=[1, 2, 2],
            num_heads=2,
            num_layers=2,
            has_image_input=True,
        ),
        "camera_conditioning": dict(
            type="plucker_rays",
            injection="query_key_inputs",
            dit_blocks="all",
            ray_pack_stride=16,
            latent_stride=8,
        ),
        "rank_rope": dict(
            frequency_allocation="cyclic",
            pose_components=["x", "y", "z", "d_x", "d_y", "d_z"],
            backbone_quotas=[4, 2, 4, 4, 4, 4],
            control_branch_quotas=[2] * 6,
            position_scale=1.0,
            direction_scale=1.0,
            eps_xyz=1e-5,
            eps_dir=1e-5,
        ),
        "control_branch": dict(
            enabled=True,
            inject_into_dit_blocks=[0, 1],
            use_plucker_rays=True,
            use_depth_latents=True,
            use_backbone_input=True,
            dim=128,
            num_heads=2,
            ffn_dim=256,
            scalar_proj_dim=16,
        ),
    }
    if ar:
        config["ar"] = dict(chunk_size=8, sink_chunks=1, tail_chunks=1)
        config["pdd_output_head"] = dict(num_intervals=128)
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "tokenizer").mkdir()
    for name in ("text_encoder", "image_encoder", "vae"):
        (tmp_path / components[name]).touch()

    def load_tiny_components(pipe, paths, text_len):
        assert text_len == 512
        for key in paths:
            setattr(pipe, key, getattr(source, key))

    monkeypatch.setattr("worldverse.pipelines.worldverse_pipeline.load_components", load_tiny_components)
    weights = {k: v.detach() for k, v in source.named_parameters() if k.startswith(("dit.", "control_branch."))}
    index = {"metadata": {"total_size": sum(x.nbytes for x in weights.values())}, "weight_map": {}}
    for i in range(2):
        filename = f"shard-{i}.safetensors"
        shard = dict(list(weights.items())[i::2])
        save_file(shard, str(tmp_path / filename))
        index["weight_map"].update(dict.fromkeys(shard, filename))
    (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")

    mode = "ar" if ar else "bidirectional"
    model_type = "worldverse_ar" if ar else "worldverse"
    cfg = load_inference_config(Path(__file__).parents[1] / f"configs/{model_type}.yaml", checkpoint=tmp_path)
    info = inspect_checkpoint(tmp_path, cfg)
    assert info["mode"] == mode
    assert info["model_type"] == model_type
    assert info["denoiser_tensors"] == len(weights)
    pipe = build_pipeline(cfg, "cpu", torch.float32)
    assert pipe.loaded_tensors == len(weights)
    for k, v in pipe.named_parameters():
        assert not v.is_meta and not v.requires_grad
        if k in weights:
            assert torch.equal(v, weights[k])

    if ar:
        # Four windows exercise Sink, Tail, and a partial final chunk.
        inputs = make_synthetic_inputs(num_frames=26, with_gs=False)
        seen = []
        out = pipe(**inputs, on_rgb_chunk=lambda start, rgb: seen.append((start, rgb.shape[1])))
        assert seen == [(0, 8), (8, 8), (16, 8), (24, 2)]
        assert torch.isfinite(out).all()
    else:
        inputs = make_synthetic_inputs(num_frames=3, with_gs=True)
        assert torch.equal(pipe(**inputs, num_inference_steps=2), source(**inputs, num_inference_steps=2))

    # Mode mismatch against config.json model_type must fail.
    with pytest.raises(ValueError, match="Expected .* checkpoint"):
        inspect_checkpoint(tmp_path, {"mode": "bidirectional" if ar else "ar"})

    # Missing ar / pdd_output_head in worldverse_ar config.json must fail.
    if ar:
        bad_cfg = dict(config)
        del bad_cfg["ar"]
        (tmp_path / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
        with pytest.raises(ValueError, match="requires an `ar` section"):
            inspect_checkpoint(tmp_path)
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    key = next(iter(shard))
    shard[key] = shard[key].half() if ar else shard[key].reshape(-1, 1)
    save_file(shard, str(tmp_path / filename))
    with pytest.raises(ValueError, match="expected FP32"):
        inspect_checkpoint(tmp_path)
    del index["weight_map"][next(k for k in weights if ".cross_attn." in k)]
    (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(ValueError, match="missing keys"):
        inspect_checkpoint(tmp_path)

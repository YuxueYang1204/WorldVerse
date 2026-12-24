"""CPU checks for attention selection and inference defaults."""
from argparse import ArgumentParser, Namespace
from pathlib import Path

import pytest
import torch

from worldverse.models import wan_dit
from worldverse.utils import inference_options


def test_self_attention_overrides(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from infer import build_parser

    parser = build_parser()
    args = ["--input", "scene", "--output", "out"]
    assert parser.parse_args(args).attn_backend is None
    assert wan_dit.SelfAttention(128, 1).self_attention_backend == "sdpa"
    for backend in ("sdpa", "sage", "fa3", "fa2", "auto"):
        assert parser.parse_args([*args, "--attn-backend", backend]).attn_backend == backend


@pytest.mark.parametrize("preset,sp", [("worldverse", 4), ("worldverse_ar", 8)])
def test_release_acceleration_presets(monkeypatch, preset, sp):
    from worldverse.pipelines.loader import load_inference_config

    cfg = load_inference_config(Path(__file__).resolve().parents[1] / "configs" / f"{preset}.yaml")
    parser = ArgumentParser()
    inference_options.add_inference_options(parser)
    parser.set_defaults(dtype="bf16", sequence_parallel_size=sp)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(inference_options, "find_spec", lambda name: object())
    assert cfg.attn_backend == "sage"
    opts = inference_options.resolve_inference_options(parser.parse_args([]), cfg, device="cuda")
    assert all(opts[key] for key in inference_options.OPTIONS)
    args = parser.parse_args(["--no-fp8-dit", "--no-lightvae-lite"])
    opts = inference_options.resolve_inference_options(args, cfg, device="cuda")
    assert not opts["fp8_dit"] and not opts["lightvae_lite"]


def test_attention_priority_and_explicit_selection(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(wan_dit, "SAGE_ATTN_AVAILABLE", True)
    monkeypatch.setattr(wan_dit, "sage_core", Namespace(SM90_ENABLED=True))
    monkeypatch.setattr(wan_dit, "FLASH_ATTN_3_AVAILABLE", True)
    monkeypatch.setattr(wan_dit, "FLASH_ATTN_2_AVAILABLE", True)

    def select(backend="auto", dtype=torch.bfloat16):
        return wan_dit.resolve_attention_backend(backend, "cuda", dtype)

    assert select() == "sage"
    assert wan_dit.resolve_attention_backend("auto", "cuda", torch.bfloat16, allow_sage=False) == "fa3"
    for backend in ("sage", "fa3", "fa2", "sdpa"):
        assert select(backend) == backend
    assert select(dtype=torch.float32) == "sdpa"
    assert wan_dit.resolve_attention_backend("auto", "cpu", torch.bfloat16) == "sdpa"
    monkeypatch.setattr(wan_dit.sage_core, "SM90_ENABLED", False)
    assert select() == "fa3"
    with pytest.raises(ValueError, match="sage"):
        select("sage")
    monkeypatch.setattr(wan_dit, "FLASH_ATTN_3_AVAILABLE", False)
    assert select() == "fa2"
    monkeypatch.setattr(wan_dit, "FLASH_ATTN_2_AVAILABLE", False)
    assert select() == "sdpa"
    with pytest.raises(ValueError, match="fa2"):
        select("fa2")


def test_reject_shadowed_sm90_attention(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(wan_dit, "SAGE_ATTN_AVAILABLE", True)
    binding = Namespace(qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf=lambda: None)
    monkeypatch.setattr(wan_dit, "sage_core", Namespace(SM90_ENABLED=True, sm90_compile=binding))
    with pytest.raises(ValueError, match="SM90"):
        wan_dit.resolve_attention_backend("sage", "cuda", torch.bfloat16)
    assert wan_dit.resolve_attention_backend("auto", "cuda", torch.bfloat16) != "sage"
    binding.qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf_fake_impl = lambda: None
    assert wan_dit.resolve_attention_backend("sage", "cuda", torch.bfloat16) == "sage"


def test_fusion_defaults_and_overrides(monkeypatch):
    parser = ArgumentParser()
    inference_options.add_inference_options(parser)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(inference_options, "find_spec", lambda name: object())

    def options(*flags, dtype="bf16", sp=4, cfg=None):
        args = parser.parse_args(flags)
        args.dtype, args.sequence_parallel_size = dtype, sp
        return inference_options.resolve_inference_options(args, cfg, device="cuda")

    defaults = options("--no-resident-models")
    assert defaults["fused_norm_rope"] and defaults["fused_sp_qkv"]
    assert defaults["kv_cache"] and defaults["condition_cache"]
    assert not defaults["fp8_dit"] and not defaults["lightvae_lite"]
    assert not options(sp=1)["fused_sp_qkv"]
    assert not options(dtype="fp16")["fused_norm_rope"]
    assert not options(cfg={"fused_norm_rope": False})["fused_norm_rope"]
    assert not options("--no-fused-norm-rope", cfg={"fused_norm_rope": True})["fused_norm_rope"]
    assert not options("--no-fused-sp-qkv")["fused_sp_qkv"]
    monkeypatch.setattr(inference_options, "find_spec", lambda name: None)
    assert not options()["fused_norm_rope"]

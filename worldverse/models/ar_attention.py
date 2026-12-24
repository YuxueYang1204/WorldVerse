"""Chunk-causal attention and joint KV caching for WorldVerse-AR.

K/V use the post-Ulysses layout (full sequence, local heads). In each AR window,
clean Reference, Sink, and Tail tokens are jointly prefilled into a cached
prefix buffer, and noisy Target queries attend to that prefix plus themselves.
"""
from dataclasses import dataclass

import torch

from ..utils.inference_cache import cache_joint_kv


@dataclass(frozen=True)
class ARConfig:
    chunk_size: int = 8
    sink_chunks: int = 1
    tail_chunks: int = 1

    def __post_init__(self):
        for name in ("chunk_size", "sink_chunks", "tail_chunks"):
            value = getattr(self, name)
            minimum = 1 if name == "chunk_size" else 0
            if type(value) is not int or value < minimum:
                raise ValueError(f"ar.{name} must be an integer >= {minimum}, got {value!r}")

    def history_chunks(self, target_index: int) -> tuple[int, ...]:
        sinks = range(min(target_index, self.sink_chunks))
        tails = range(max(self.sink_chunks, target_index - self.tail_chunks), target_index)
        return tuple(sorted(set(sinks) | set(tails)))


def frame_chunks(frame_count: int, config: ARConfig, first_chunk_size: int | None = None):
    """Partition target frames into consecutive chunks of ``config.chunk_size``."""
    if first_chunk_size is None:
        return tuple(
            (start, min(start + config.chunk_size, frame_count))
            for start in range(0, frame_count, config.chunk_size)
        )
    if type(first_chunk_size) is not int or first_chunk_size < 1:
        raise ValueError(f"ar_first_chunk_size must be a positive integer, got {first_chunk_size!r}")
    first_end = min(first_chunk_size, frame_count)
    return (
        (0, first_end),
        *(
            (start, min(start + config.chunk_size, frame_count))
            for start in range(first_end, frame_count, config.chunk_size)
        ),
    )


def configure_ar(pipe, config: ARConfig | dict | None):
    if config is not None and not isinstance(config, ARConfig):
        config = ARConfig(**dict(config))
    if config is not None and getattr(pipe, "rank_rope_config", None) is None:
        raise ValueError("WorldVerse-AR requires RankRoPE")
    pipe.ar_config = config


@dataclass(frozen=True)
class ARLayerCall:
    config: ARConfig
    # Target-only token intervals and their logical chunk IDs.
    spans: tuple
    chunk_ids: tuple
    reference_tokens: int
    history: object = ()  # JointKVBuffer or immutable ((chunk_id, key, value), ...)
    clean: bool = False
    capture: dict | None = None
    # Local sequence modulation segments: (start, end, compact time class).
    # Class 0 is clean Reference/Sink/Tail (t=0); target chunk j uses class j+1.
    time_segments: tuple = ()
    # Non-reference clean prefix (Sink + Tail), prefilled jointly with References.
    context_tokens: int = 0


def time_segments(spans, references: int, world_size: int = 1, rank: int = 0):
    total = spans[-1][1]
    if references % world_size or total % world_size:
        raise ValueError("WorldVerse-AR reference and target token counts must divide sequence_parallel_size")
    local_refs, local_targets = references // world_size, total // world_size
    result = [(0, local_refs, 0)] if local_refs else []
    left, right = rank * local_targets, (rank + 1) * local_targets
    for index, (start, end) in enumerate(spans):
        a, b = max(start, left), min(end, right)
        if a < b:
            result.append((local_refs + a - left, local_refs + b - left, index + 1))
    return tuple(result)


def modulate_chunks(value, compact, modulation, segments, shift_index: int, scale_index: int):
    parts = []
    for start, end, index in segments:
        condition = compact[:, index] + modulation
        shift, scale = condition[:, shift_index : shift_index + 1], condition[:, scale_index : scale_index + 1]
        parts.append(value[:, start:end] * (1 + scale) + shift)
    return torch.cat(parts, dim=1)


def gate_chunks(value, residual, compact, modulation, segments, gate_index: int):
    return torch.cat(
        [
            value[:, start:end]
            + residual[:, start:end] * (compact[:, index] + modulation)[:, gate_index : gate_index + 1]
            for start, end, index in segments
        ],
        dim=1,
    )


class JointKVBuffer:
    """Preallocated per-layer KV buffer holding clean prefix plus active target chunk."""

    def __init__(self, entries, target_tokens: int):
        chunks = sorted(entries, key=lambda entry: entry[0])
        indices = [index for index, _, _ in chunks]
        if indices not in ([-1], [0], [-1, 0]):
            raise ValueError("invalid joint KV prefix")
        self.prefix = sum(key.shape[1] for _, key, _ in chunks)
        first = chunks[0][1]
        self.keys = first.new_empty((first.shape[0], self.prefix + target_tokens, first.shape[2]))
        self.values = torch.empty_like(self.keys)
        offset = 0
        for _, key, value in chunks:
            end = offset + key.shape[1]
            self.keys[:, offset:end].copy_(key)
            self.values[:, offset:end].copy_(value)
            offset = end

    def append_target(self, key, value):
        suffix = self.keys[:, self.prefix :]
        if key.shape != suffix.shape or value.shape != suffix.shape:
            raise ValueError("joint KV target shape differs from the allocated chunk")
        suffix.copy_(key)
        self.values[:, self.prefix :].copy_(value)
        return self.keys, self.values


def chunk_attention(q, k, v, heads: int, call: ARLayerCall, attention):
    refs = call.reference_tokens
    if len(call.spans) != len(call.chunk_ids):
        raise ValueError("AR chunk IDs and spans disagree")
    targets = call.spans[-1][1] if call.spans else 0
    if targets + refs != q.shape[1] or (not call.spans and refs <= 0):
        raise ValueError("AR attention layout does not match the token sequence")

    boundary = refs + call.context_tokens
    if not refs <= boundary <= q.shape[1]:
        raise ValueError("joint context boundary is outside the token sequence")
    if call.history:
        if boundary or call.capture is not None:
            raise ValueError("cached joint context cannot also contain clean prefix tokens")
        if isinstance(call.history, JointKVBuffer):
            keys, values = call.history.append_target(k, v)
            return attention(q, keys, values, heads)
        cached = {index: (key, value) for index, key, value in call.history}
        if len(cached) != len(call.history) or cached.keys() - {-1, 0}:
            raise ValueError("joint cache must contain only references and merged history")
        keys, values = zip(*(cached[index] for index in sorted(cached)))
        return attention(q, torch.cat((*keys, k), dim=1), torch.cat((*values, v), dim=1), heads)
    if call.capture is not None:
        if not call.clean or torch.is_grad_enabled() or boundary != q.shape[1]:
            raise ValueError("joint prefill must contain only clean context under no_grad")
        # JointKVBuffer takes ownership by copying each prefix once after prefill.
        # The attention inputs are read-only until then. Standalone snapshots
        # still need independent storage when the joint cache is disabled.
        key, value = k.detach(), v.detach()
        if not cache_joint_kv():
            key, value = key.clone(), value.clone()
        if refs:
            call.capture[-1] = (key[:, :refs], value[:, :refs])
        if call.context_tokens:
            call.capture[0] = (key[:, refs:], value[:, refs:])
    elif boundary == q.shape[1]:
        raise ValueError("joint context must leave a non-empty prediction suffix")
    outputs = []
    if boundary:
        outputs.append(attention(q[:, :boundary], k[:, :boundary], v[:, :boundary], heads))
    if boundary < q.shape[1]:
        outputs.append(attention(q[:, boundary:], k, v, heads))
    return torch.cat(outputs, dim=1)


def reorder_sp_prefix(tensor, local_reference_tokens: int, world_size: int, *, inverse: bool = False):
    """Convert rank-interleaved [reference shard, target shard] to global prefixes."""
    refs = int(local_reference_tokens)
    batch, length, *tail = tensor.shape
    local = length // world_size
    if inverse:
        reference = tensor[:, : refs * world_size].reshape(batch, world_size, refs, *tail)
        target = tensor[:, refs * world_size :].reshape(batch, world_size, local - refs, *tail)
        return torch.cat((reference, target), dim=2).reshape(batch, length, *tail)
    parts = tensor.reshape(batch, world_size, local, *tail)
    return torch.cat(
        (
            parts[:, :, :refs].reshape(batch, refs * world_size, *tail),
            parts[:, :, refs:].reshape(batch, (local - refs) * world_size, *tail),
        ),
        dim=1,
    )

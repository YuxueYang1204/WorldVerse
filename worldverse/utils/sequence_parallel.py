"""Minimal Ulysses sequence parallelism and CFG parallelism for WorldVerse inference."""
from __future__ import annotations

import torch
import torch.distributed as dist


def sequence_all_to_all(tensor, group, scatter_dim: int, gather_dim: int):
    scatter_dim, gather_dim = int(scatter_dim), int(gather_dim)
    world_size = dist.get_world_size(group)
    if (scatter_dim, gather_dim) == (2, 1):
        batch, sequence, heads, head_dim = tensor.shape
        if heads % world_size:
            raise ValueError(f"attention heads {heads} are not divisible by sequence_parallel_size={world_size}")
        local_heads = heads // world_size
        send = (
            tensor.reshape(batch, sequence, world_size, local_heads, head_dim)
            .permute(2, 0, 1, 3, 4)
            .contiguous()
        )
        received = torch.empty_like(send)
        dist.all_to_all_single(received, send, group=group)
        return (
            received.permute(1, 0, 2, 3, 4)
            .reshape(batch, sequence * world_size, local_heads, head_dim)
            .contiguous()
        )
    if (scatter_dim, gather_dim) == (1, 2):
        batch, sequence, local_heads, head_dim = tensor.shape
        if sequence % world_size:
            raise ValueError(f"attention sequence {sequence} is not divisible by sequence_parallel_size={world_size}")
        local_sequence = sequence // world_size
        send = (
            tensor.reshape(batch, world_size, local_sequence, local_heads, head_dim)
            .permute(1, 0, 2, 3, 4)
            .contiguous()
        )
        received = torch.empty_like(send)
        dist.all_to_all_single(received, send, group=group)
        return (
            received.permute(1, 2, 0, 3, 4)
            .reshape(batch, local_sequence, local_heads * world_size, head_dim)
            .contiguous()
        )
    raise ValueError("sequence_all_to_all only supports heads->sequence (2, 1) or sequence->heads (1, 2)")


def split_sequence(tensor, group, dim: int = 1):
    world_size = dist.get_world_size(group)
    if tensor.shape[dim] % world_size:
        raise ValueError(f"sequence length {tensor.shape[dim]} is not divisible by sequence_parallel_size={world_size}")
    rank = dist.get_rank(group)
    return tensor.chunk(world_size, dim=dim)[rank].contiguous()


def gather_sequence(tensor, group, dim: int = 1):
    """Gather a B=1 sequence directly into its final output in bounded chunks."""
    if int(dim) == 1 and tensor.shape[0] == 1:
        world_size = dist.get_world_size(group)
        rank = dist.get_rank(group)
        output_shape = list(tensor.shape)
        output_shape[1] *= world_size
        output = tensor.new_empty(output_shape)
        local_length = tensor.shape[1]
        local_flat = tensor.contiguous().view(-1)
        chunk_elements = min(local_flat.numel(), 256 * 1024)
        receive_buffer = tensor.new_empty(chunk_elements)
        for source_rank in range(world_size):
            target = output.narrow(1, source_rank * local_length, local_length)
            if not target.is_contiguous():
                raise RuntimeError("B=1 sequence gather target must be contiguous")
            target_flat = target.view(-1)
            for start in range(0, local_flat.numel(), chunk_elements):
                stop = min(start + chunk_elements, local_flat.numel())
                value = local_flat[start:stop] if source_rank == rank else receive_buffer[: stop - start]
                dist.broadcast(value, group_src=source_rank, group=group)
                target_flat[start:stop].copy_(value)
        return output
    world_size = dist.get_world_size(group)
    gathered = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor.contiguous(), group=group)
    return torch.cat(gathered, dim=int(dim))


def frame_shard_range(frame_count: int, group):
    """Return this rank's contiguous, balanced slice of a frame sequence."""
    frame_count = int(frame_count)
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    base, remainder = divmod(frame_count, world_size)
    start = rank * base + min(rank, remainder)
    stop = start + base + int(rank < remainder)
    return start, stop


def inference_framewise(function, tensor, group):
    """Run independent frames across SP ranks and broadcast each shard to build the full output."""
    start, stop = frame_shard_range(tensor.shape[2], group)
    frames = tensor[:, :, start:stop] if stop > start else tensor[:, :, :1]
    local = function(frames.contiguous()).contiguous()
    rank = dist.get_rank(group)
    shape, dtype = list(local.shape), local.dtype
    shape[2] = tensor.shape[2]
    output = torch.empty(shape, device=tensor.device, dtype=dtype)
    size = dist.get_world_size(group)
    base, remainder = divmod(tensor.shape[2], size)
    offset = 0
    for source in range(size):
        count = base + int(source < remainder)
        if not count:
            continue
        shape[2] = count
        value = local if source == rank else torch.empty(shape, device=tensor.device, dtype=dtype)
        dist.broadcast(value, group_src=source, group=group)
        output[:, :, offset : offset + count].copy_(value)
        offset += count
    return output


def initialize_sequence_parallel(size: int):
    size = int(size)
    if size < 1:
        raise ValueError("sequence_parallel_size must be positive")
    if size <= 1:
        return None
    if not dist.is_initialized():
        raise RuntimeError("sequence parallelism requires initialized distributed")
    world_size = dist.get_world_size()
    if world_size % size:
        raise ValueError(f"world_size={world_size} must be divisible by sequence_parallel_size={size}")
    rank = dist.get_rank()
    selected = None
    for start in range(0, world_size, size):
        ranks = list(range(start, start + size))
        group = dist.new_group(ranks=ranks)
        if rank in ranks:
            selected = group
    return selected


def initialize_cfg_parallel(sequence_parallel_size: int):
    """Create two SP groups and one cross-branch pair group per SP rank."""
    sequence_parallel_size = int(sequence_parallel_size)
    if sequence_parallel_size < 1:
        raise ValueError("sequence_parallel_size must be positive")
    if not dist.is_initialized():
        raise RuntimeError("CFG parallelism requires initialized distributed")
    world_size = dist.get_world_size()
    expected_world_size = 2 * sequence_parallel_size
    if world_size != expected_world_size:
        raise ValueError(
            f"CFG parallelism requires world_size=2*sequence_parallel_size, "
            f"got world_size={world_size}, sequence_parallel_size={sequence_parallel_size}"
        )
    rank = dist.get_rank()
    selected_sp_group = None
    for branch in range(2):
        ranks = list(range(branch * sequence_parallel_size, (branch + 1) * sequence_parallel_size))
        group = dist.new_group(ranks=ranks)
        if rank in ranks:
            selected_sp_group = group
    selected_cfg_group = None
    for local_sp_rank in range(sequence_parallel_size):
        ranks = [local_sp_rank, sequence_parallel_size + local_sp_rank]
        group = dist.new_group(ranks=ranks)
        if rank in ranks:
            selected_cfg_group = group
    return selected_sp_group, selected_cfg_group, rank // sequence_parallel_size


def combine_cfg_parallel_prediction(branch_prediction, cfg_scale: float, group):
    """Swap conditional/unconditional predictions and compute identical CFG output on both ranks."""
    if not dist.is_initialized() or dist.get_world_size(group) != 2:
        raise ValueError("CFG parallel prediction exchange needs a two-rank group")
    group_rank = dist.get_rank(group)
    prediction = branch_prediction.contiguous()
    flat = prediction.view(-1)
    chunk_elements = 256 * 1024
    receive_buffer = torch.empty_like(flat[:chunk_elements])
    for start in range(0, flat.numel(), chunk_elements):
        local = flat[start : start + chunk_elements]
        peer = receive_buffer[: local.numel()]
        splits = [local.numel(), local.numel()]
        splits[group_rank] = 0
        dist.all_to_all_single(peer, local, output_split_sizes=splits, input_split_sizes=splits, group=group)
        positive, negative = (local, peer) if group_rank == 0 else (peer, local)
        positive.sub_(negative).mul_(float(cfg_scale))
        torch.add(negative, positive, out=local)
    return prediction


def enable_sequence_parallel_attention(module, group):
    world_size = dist.get_world_size(group)
    for child in module.modules():
        if hasattr(child, "num_heads") and child.__class__.__name__ == "SelfAttention":
            if child.num_heads % world_size:
                raise ValueError(
                    f"attention heads {child.num_heads} are not divisible by sequence_parallel_size={world_size}"
                )
            child.sequence_parallel_group = group

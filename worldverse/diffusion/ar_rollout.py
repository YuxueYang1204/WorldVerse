"""WorldVerse-AR chunk-wise rollout with Reference, Sink, and Tail context KV caching."""
import torch

from ..models.ar_attention import JointKVBuffer
from ..models.camera_rope import rank_camera_coordinates
from ..utils.inference_cache import cache_joint_kv, project, projection_scope, reuse_joint_history
from .flow_match import FlowMatchScheduler
from .pdd import inference_projection


CHANNEL_TIME = (
    "target_rgb_latents",
    "target_depth_latents",
    "target_opacity",
    "target_mask",
)
FRAME_MAJOR = (
    "target_plucker",
    "target_camera_features",
    "target_camera_coordinates",
)


def _slice_inputs(inputs, start, end):
    result = dict(inputs)
    for name in CHANNEL_TIME:
        if inputs.get(name) is not None:
            result[name] = inputs[name][:, :, start:end]
    for name in FRAME_MAJOR:
        if inputs.get(name) is not None:
            result[name] = inputs[name][:, start:end]
    if inputs.get("i2v_condition") is not None:
        refs = inputs.get("reference_latents")
        count = 0 if refs is None else refs.shape[2]
        condition = inputs["i2v_condition"]
        result["i2v_condition"] = torch.cat(
            (condition[:, :, :count], condition[:, :, count + start : count + end]),
            dim=2,
        )
    return result


def _empty_history(dit, control):
    return {
        "dit": [{} for _ in dit.blocks],
        "control": [] if control is None else [{} for _ in control.control_blocks],
    }


def _ar_forward(
    pipe,
    latents,
    timestep,
    inputs,
    *,
    context,
    chunks,
    chunk_ids,
    history=None,
    capture=None,
    clean=False,
    projection=None,
    gather=True,
    capture_only=False,
):
    state = {
        "ar_config": pipe.ar_config,
        "ar_chunks": chunks,
        "ar_chunk_ids": chunk_ids,
        "ar_history": history,
        "ar_capture": capture,
        "ar_clean": clean,
        "ar_capture_only": capture_only,
        "ar_context_frames": inputs.get("ar_context_frames"),
        "ar_cached_references": inputs.get("ar_cached_references", False),
    }
    return pipe.predict_velocity(
        latents,
        timestep,
        inputs,
        context=context,
        pdd_projection_weights=projection,
        gather_output=gather,
        ar_state=state,
    )


@projection_scope
def _prefill_references_only(pipe, inputs, *, context):
    """Cache only the Reference tokens for the first chunk window."""
    from ..models.ar_attention import ARLayerCall
    from ..models.camera_plucker import pack_plucker_map
    from ..models.wan_dit import sinusoidal_embedding_1d
    from ..pipelines.worldverse_pipeline import _build_freqs
    from ..utils.sequence_parallel import split_sequence

    dit, references = pipe.dit, inputs["reference_latents"]
    if references.shape[2] == 0:
        raise ValueError("reference-only prefill requires non-empty reference latents")
    history = _empty_history(dit, pipe.control_branch)
    with torch.autocast(
        references.device.type,
        dtype=pipe.torch_dtype,
        enabled=references.device.type == "cuda",
        cache_enabled=False,
    ):
        context = project("condition", dit.text_embedding, context)
        context = torch.cat((project("image", dit.img_emb, inputs["clip_feature"]), context), dim=1)
        condition = inputs["i2v_condition"][:, :, : references.shape[2]]
        x = dit.patchify(torch.cat((references, condition), dim=1))
        batch, _, frames, height, width = x.shape
        x = x.flatten(2).transpose(1, 2).contiguous()
        count = x.shape[1]
        zero = torch.zeros(batch, device=x.device, dtype=pipe.torch_dtype)
        times = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, zero)).unsqueeze(1)
        modulation = dit.time_projection(times).unflatten(2, (6, dit.dim))
        freqs = _build_freqs(
            dit,
            frames,
            height,
            width,
            x.device,
            target_camera_features=inputs["reference_camera_features"],
        )
        camera = None
        if getattr(dit, "plucker_conditioning", False):
            camera = pack_plucker_map(
                inputs["reference_plucker"],
                height,
                width,
                int(dit.camera_latent_stride),
            ).to(x)
        if pipe.sequence_parallel_group is not None:
            x = split_sequence(x, pipe.sequence_parallel_group)
            freqs = split_sequence(freqs, pipe.sequence_parallel_group, dim=0)
            if camera is not None:
                camera = split_sequence(camera, pipe.sequence_parallel_group)
        for block, capture in zip(dit.blocks, history["dit"]):
            call = ARLayerCall(
                pipe.ar_config,
                (),
                (),
                count,
                clean=True,
                capture=capture,
                time_segments=((0, x.shape[1], 0),),
                context_tokens=0,
            )
            x = block(x, context, modulation, freqs, camera_tokens=camera, ar_call=call)
    return history


@torch.no_grad()
def _prefill_context(pipe, window, history, *, context):
    frames = history.shape[2]
    if frames:
        cached = _empty_history(pipe.dit, pipe.control_branch)
        prefix = {**_slice_inputs(window, 0, frames), "ar_context_frames": frames}
        _ar_forward(
            pipe,
            history,
            torch.zeros(1, device=pipe.device, dtype=pipe.torch_dtype),
            prefix,
            context=context,
            chunks=((0, frames),),
            chunk_ids=(0,),
            clean=True,
            capture=cached,
            gather=False,
            capture_only=True,
        )
    elif window.get("reference_latents") is not None and window["reference_latents"].shape[2]:
        cached = _prefill_references_only(pipe, window, context=context)
    else:
        cached = _empty_history(pipe.dit, pipe.control_branch)

    def pack(layer):
        entries = tuple((index, *layer[index]) for index in sorted(layer))
        if entries and cache_joint_kv():
            pt, ph, pw = pipe.dit.patch_size
            latents = window["target_rgb_latents"]
            tokens = ((latents.shape[2] - frames) // pt) * (latents.shape[3] // ph) * (latents.shape[4] // pw)
            return JointKVBuffer(entries, tokens)
        return entries

    for layers in cached.values():
        for index, layer in enumerate(layers):
            layers[index] = pack(layer)
    return cached


def camera_chunks(poses, intrinsics, config, first_chunk_size=None):
    """Replay a camera file without looking ahead or precomputing a schedule."""
    start = 0
    size = first_chunk_size or config.chunk_size
    while True:
        current = poses[:, start:start + size]
        if current.shape[1] == 0:
            return
        yield current, intrinsics[:, start:start + size]
        start += current.shape[1]
        size = config.chunk_size


@torch.no_grad()
def ar_rollout(pipe, chunks, prepare, *, context, on_chunk, num_steps, rand_device, seed,
               cfg_scale=1.0, shift=5.0):
    """Consume camera chunks in order. Only the anchor, sink and tail persist."""
    pdd = getattr(pipe, "pdd_config", None)
    if pdd is None:
        raise ValueError("WorldVerse-AR requires the distilled PDD output head")
    pdd.block_length(num_steps)
    if shift != pdd.shift or cfg_scale != 1.0:
        raise ValueError("WorldVerse-AR requires shift 5 and CFG scale 1")

    rng = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
    scheduler = FlowMatchScheduler()
    scheduler.set_timesteps(num_steps, shift=shift)
    outputs = {}
    start = 0
    for index, (poses, intrinsics) in enumerate(chunks):
        count = poses.shape[1]
        if not count or intrinsics.shape[1] != count:
            raise ValueError("Each camera chunk needs matching non-empty poses and intrinsics")
        if index == 0:
            anchor = ([0], poses[:, :1].clone(), intrinsics[:, :1].clone())
        historical = pipe.ar_config.history_chunks(index)
        cameras = (range(start, start + count), poses, intrinsics)
        window_cameras = [outputs[i][0] for i in historical] + [cameras]
        # Even without a sink, build camera rays relative to the original anchor.
        add_anchor = index > 0 and 0 not in historical
        if add_anchor:
            window_cameras.insert(0, anchor)
        ranges, window_poses, window_intrs = zip(*window_cameras)
        ids = [i for chunk_ids in ranges for i in chunk_ids]
        window = prepare(ids, torch.cat(window_poses, dim=1), torch.cat(window_intrs, dim=1))
        if add_anchor:
            ids = ids[1:]
            window = _slice_inputs(window, 1, len(ids) + 1)
            coords = window["target_camera_coordinates"]
            refs = window.get("reference_camera_coordinates")
            combined = coords if refs is None else torch.cat((coords, refs), dim=1)
            ranks = rank_camera_coordinates(combined, pipe.rank_rope_config.eps_xyz, pipe.rank_rope_config.eps_dir)
            window["target_camera_features"] = ranks[:, :len(ids)]
            if refs is not None:
                window["reference_camera_features"] = ranks[:, len(ids):]
        window["ar_context_frames"] = len(ids) - count
        window["ar_cached_references"] = False
        h, w = window["target_rgb_latents"].shape[-2:]
        current = torch.randn((1, pipe.vae.z_dim, count, h, w), device=rand_device, generator=rng)
        current = current.to(device=pipe.device, dtype=pipe.torch_dtype)
        history = torch.cat([outputs[i][1] for i in historical], dim=2) if historical else current[:, :, :0]
        context_frames = history.shape[2]
        snapshot = _prefill_context(pipe, window, history, context=context)
        current_inputs = _slice_inputs(window, context_frames, context_frames + count)
        refs = window.get("reference_latents")
        current_inputs.update(
            ar_context_frames=0,
            ar_cached_references=refs is not None and refs.shape[2] > 0,
        )
        for step in range(num_steps):
            if step and not reuse_joint_history():
                del snapshot
                snapshot = _prefill_context(pipe, window, history, context=context)
            time = scheduler.timesteps[step]
            mix = inference_projection(pdd, len(scheduler.timesteps), step, device=current.device)
            velocity = _ar_forward(
                pipe,
                current,
                time.reshape(1).to(current.device, pipe.torch_dtype),
                current_inputs,
                context=context,
                chunks=((0, current.shape[2]),),
                chunk_ids=(0,),
                history=snapshot,
                projection=mix,
            )
            current = scheduler.step(velocity, time, current).to(current.dtype)
        del snapshot, current_inputs
        on_chunk(start, current, window)
        outputs[index] = (cameras, current)
        start += count
        outputs = {i: outputs[i] for i in pipe.ar_config.history_chunks(index + 1)}
        del window

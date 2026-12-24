"""Inference-only projection caches, scoped to one pipeline call and AR window."""
from contextvars import ContextVar
from functools import wraps


_request = ContextVar("worldverse_inference_request", default=None)


class ProjectionCache:
    def __init__(self, kv, conditions):
        self.phases = {}
        self.kv = kv
        self.conditions = conditions
        self.scene = {}
        self.geometry = {}
        self.window = None
        self.context = None
        self.cache_geometry = False


def inference_request(function):
    @wraps(function)
    def run(pipe, *args, **kwargs):
        options = getattr(pipe, "inference_optimizations", None)
        cache = ProjectionCache(options["kv_cache"], options["condition_cache"]) if options else None
        token = _request.set(cache)
        try:
            return function(pipe, *args, **kwargs)
        finally:
            _request.reset(token)

    return run


def projection_scope(function):
    """Bind the original prompt tensor before projection or CFG concatenation."""
    @wraps(function)
    def run(*args, **kwargs):
        cache = _request.get()
        if cache is None:
            return function(*args, **kwargs)
        previous = cache.context, cache.cache_geometry
        cache.context = kwargs["context"]
        cache.cache_geometry = "latents" in kwargs and not kwargs.get("ar_clean", False)
        window = kwargs.get("inference_window")
        if cache.cache_geometry and cache.window is not window:
            cache.geometry.clear()
            cache.window = window
        try:
            return function(*args, **kwargs)
        finally:
            cache.context, cache.cache_geometry = previous

    return run


def project(scope, module, *args):
    cache = _request.get()
    if cache is None or cache.context is None:
        return module(*args)
    if scope == "kv":
        if not cache.kv:
            return module(*args)
    elif not cache.conditions:
        return module(*args)
    if scope == "geometry":
        if not cache.cache_geometry:
            return module(*args)
        values, key = cache.geometry, module
    else:
        values, key = cache.scene, (module, None if scope == "image" else cache.context)
    if key not in values:
        values[key] = module(*args)
    return values[key]


def cache_joint_kv():
    cache = _request.get()
    return cache is not None and cache.kv


def reuse_joint_history():
    cache = _request.get()
    return cache is None or cache.kv


def project_phase(freqs, convert):
    cache = _request.get()
    if cache is None:
        return convert(freqs)
    if freqs not in cache.phases:
        if len(cache.phases) == 2:
            del cache.phases[next(iter(cache.phases))]
        cache.phases[freqs] = convert(freqs)
    return cache.phases[freqs]


def release_projections(*, final):
    cache = _request.get()
    if cache is not None:
        cache.geometry.clear()
        cache.phases.clear()
        cache.window = None
        if final:
            cache.scene.clear()

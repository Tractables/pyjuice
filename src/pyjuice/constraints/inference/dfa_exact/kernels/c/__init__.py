"""
The dfa_exact backend's CUDA kernels (``fused_sum.cu``, ``liveness.cu``, ``walk.cu``; ``dense_live_mma.cu`` its own
extension), JIT-compiled on first use like pyjuice's other extensions
(:mod:`pyjuice.parameterizations.kernels.c`): if anything about the toolchain is missing -- no ``nvcc``, a GPU
without TF32 tensor cores, a compile error -- the loader disables itself (warning once) and the callers run their
Triton kernels. ``PYJUICE_DISABLE_CUDA_KERNELS=1`` turns it off with the others. Nothing here runs at import time.
"""

import os
import platform
import warnings

import torch

from pyjuice.utils.launches import seen

ENABLE_CUDA_KERNELS = os.environ.get("PYJUICE_DISABLE_CUDA_KERNELS", "0") != "1"

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
#: What the host's side is compiled with: the instruction that counts bits, which every x86-64 has had since 2008 but no compiler assumes (else a loop of its library's does it)
_HOST_FLAGS = ["-Xcompiler", "-mpopcnt"] if platform.machine() in ("x86_64", "AMD64") else []

_module = None
_attempted = False


def get_module():
    """The extension (``fused_sum_cuda``, ``ctas_per_sm``, ``liveness_fits``, ``liveness_cuda``,
    ``ibtd_cuda``), or None if it is unavailable."""
    global _module, _attempted
    if _attempted:
        return _module
    _attempted = True
    if not ENABLE_CUDA_KERNELS or not torch.cuda.is_available():
        return None
    from torch.utils.cpp_extension import CUDA_HOME
    cc = torch.cuda.get_device_capability()
    if CUDA_HOME is None or cc < (8, 0):                                   # mma.sync on TF32: sm_80 and later
        return None
    from pyjuice.utils.cuda_ext import jit_load
    try:
        _module = seen(jit_load("pyjuice_dfa_exact_cuda", sources = [os.path.join(_THIS_DIR, "fused_sum.cu"),
                                                                     os.path.join(_THIS_DIR, "liveness.cu"),
                                                                     os.path.join(_THIS_DIR, "walk.cu")],
                                extra_cuda_cflags = ["-O3", f"-arch=sm_{cc[0]}{cc[1]}", "--use_fast_math", "-DNDEBUG"],
                                verbose = False), "fused_sum_cuda", "liveness_cuda", "liveness_wide_cuda", "ibtd_cuda")
    except Exception as e:
        warnings.warn(f"pyjuice CUDA kernel 'pyjuice_dfa_exact_cuda' failed to compile ({type(e).__name__}: {e}). "
                      f"The dfa_exact backend runs its Triton sum kernels instead.", RuntimeWarning)
        _module = None
    return _module


_cw_module = None
_cw_attempted = False


def get_class_weights_module():
    """The class weights by class (``class_weights.cu``: ``cw_class_cuda``), its own extension, or None if it is
    unavailable (warns once): the class weights then run their Triton kernel."""
    global _cw_module, _cw_attempted
    if _cw_attempted:
        return _cw_module
    _cw_attempted = True
    if not ENABLE_CUDA_KERNELS or not torch.cuda.is_available():
        return None
    from torch.utils.cpp_extension import CUDA_HOME
    cc = torch.cuda.get_device_capability()
    if CUDA_HOME is None or cc < (8, 0):
        return None
    from pyjuice.utils.cuda_ext import jit_load
    try:
        _cw_module = seen(jit_load("pyjuice_dfa_exact_class_weights_cuda",
                                   sources = [os.path.join(_THIS_DIR, "class_weights.cu")],
                                   extra_cuda_cflags = ["-O3", f"-arch=sm_{cc[0]}{cc[1]}", "--use_fast_math", "-DNDEBUG"],
                                   verbose = False), "cw_class_cuda")
    except Exception as e:
        warnings.warn(f"pyjuice CUDA kernel 'pyjuice_dfa_exact_class_weights_cuda' failed to compile "
                      f"({type(e).__name__}: {e}). The class weights run their Triton kernel instead.", RuntimeWarning)
        _cw_module = None
    return _cw_module


_ls_module = None
_ls_attempted = False


def get_light_module():
    """The sums over few columns (``light_sum.cu``: ``light_sum``), its own extension, or None if it is unavailable (warns once): those sums then run as the wide ones do."""
    global _ls_module, _ls_attempted
    if _ls_attempted:
        return _ls_module
    _ls_attempted = True
    if not ENABLE_CUDA_KERNELS or not torch.cuda.is_available():
        return None
    from torch.utils.cpp_extension import CUDA_HOME
    cc = torch.cuda.get_device_capability()
    if CUDA_HOME is None or cc < (8, 0):
        return None
    from pyjuice.utils.cuda_ext import jit_load
    try:
        _ls_module = seen(jit_load("pyjuice_dfa_exact_light_sum_cuda", sources = [os.path.join(_THIS_DIR, "light_sum.cu")],
                                   extra_cuda_cflags = ["-O3", f"-arch=sm_{cc[0]}{cc[1]}", "-DNDEBUG"], verbose = False), "light_sum", grids = dict(light_sum = 2))
    except Exception as e:
        warnings.warn(f"pyjuice CUDA kernel 'pyjuice_dfa_exact_light_sum_cuda' failed to compile ({type(e).__name__}: {e}). The dfa_exact backend runs its sums over "
                      f"few columns as it runs the others.", RuntimeWarning)
        _ls_module = None
    return _ls_module


_dl_module = None
_dl_attempted = False


def get_dense_live_module():
    """The tensor-core dense live-column product (``dense_live_mma.cu``: ``dense_live_mma``, ``dense_live_mma_configs``),
    its own extension -- it builds with pyjuice's CUTLASS flags (`pyjuice.layer.kernels.c._compile_flags`: sm_90 and
    later) --, or None if it is unavailable (warns once): the dense sums then run their chain of kernels."""
    global _dl_module, _dl_attempted
    if _dl_attempted:
        return _dl_module
    _dl_attempted = True
    if not ENABLE_CUDA_KERNELS:
        return None
    from pyjuice.layer.kernels.c import _compile_flags
    flags = _compile_flags()
    if flags is None:
        return None
    cuda_cflags, ldflags = flags
    from pyjuice.utils.cuda_ext import jit_load
    try:
        _dl_module = jit_load("pyjuice_dfa_exact_dense_live_cuda", sources = [os.path.join(_THIS_DIR, "dense_live_mma.cu")],
                              extra_cuda_cflags = cuda_cflags, extra_ldflags = ldflags, verbose = False)
    except Exception as e:
        warnings.warn(f"pyjuice CUDA kernel 'pyjuice_dfa_exact_dense_live_cuda' failed to compile ({type(e).__name__}: "
                      f"{e}). The dense sums run their chain of kernels instead.", RuntimeWarning)
        _dl_module = None
    return _dl_module


_dl_arms_cache = {}


def dense_live_arms(M: int, K: int, L: int):
    """The tensor-core dense live-column product's codes (config id | split << 8) for a product of M rows over K at L live
    lanes: every config whose column tile is the narrowest that covers L and whose shared memory fits THIS device
    (`dense_live_mma_fits`: row tiles, warp layouts and stage counts), each at the split of K that brings the grid
    nearest two waves of the SMs, at half of it and at twice (at most 16, at most the K tiles) -- measured against the
    chain by the caller, so the choice is the running GPU's. Empty from 64 lanes on (the chain's products are cuBLAS's
    strength there) or without the module."""
    if not 1 <= L < 64 or M < 1 or K < 1:
        return []
    mod = get_dense_live_module()
    if mod is None:
        return []
    key = (M, K, L, torch.cuda.current_device())
    arms = _dl_arms_cache.get(key)
    if arms is not None:
        return arms
    from pyjuice.layer.kernels.c import _sms
    sms, knt = _sms(), -(-K // 64)
    cover = min(bn for bn in (16, 32, 64) if bn >= L)
    arms = []
    for c, v in enumerate(mod.dense_live_mma_configs()):
        bm, bn = int(v[0]), int(v[1])
        if bn != cover or not mod.dense_live_mma_fits(c):
            continue
        tiles = -(-L // bn) * -(-M // bm)
        split = 1
        while split * 2 <= min(16, knt) and tiles * split * 2 <= 2 * sms:
            split *= 2
        for sp in sorted({max(1, split // 2), split, min(split * 2, 16, knt)}):
            arms.append(c | (sp << 8))
    _dl_arms_cache[key] = arms
    return arms


_ch_module = None
_ch_attempted = False


def get_chain_module():
    """The queries of a constrained chain (``chain.cu``), its own extension, or None if it is unavailable (warns once): the
    chain's queries then run as every other circuit's."""
    global _ch_module, _ch_attempted
    if _ch_attempted:
        return _ch_module
    _ch_attempted = True
    if not ENABLE_CUDA_KERNELS or not torch.cuda.is_available():
        return None
    from torch.utils.cpp_extension import CUDA_HOME
    cc = torch.cuda.get_device_capability()
    if CUDA_HOME is None or cc < (8, 0):
        return None
    from pyjuice.utils.cuda_ext import jit_load
    try:
        _ch_module = jit_load("pyjuice_dfa_exact_chain_cuda", sources = [os.path.join(_THIS_DIR, name) for name in ("chain.cu", "reached.cpp")], extra_cflags = ["-O3"],
                              extra_cuda_cflags = ["-O3", f"-arch=sm_{cc[0]}{cc[1]}", "-DNDEBUG"], verbose = False)
    except Exception as e:
        warnings.warn(f"pyjuice CUDA kernel 'pyjuice_dfa_exact_chain_cuda' failed to compile ({type(e).__name__}: {e}). "
                      f"The dfa_exact backend runs a chain's queries as every other circuit's.", RuntimeWarning)
        _ch_module = None
    return _ch_module


_px_modules = {}


def get_prefix_module(gated: bool = False, circuits: bool = False, wide: bool = False):
    """The queries of a plain chain (``prefix.cu``), its own extension, or None if it is unavailable (warns once): those queries then run as every
    other. ``gated``: the same kernels under a session's gates, or its soft evidence; ``circuits``: any circuit's (``regions.cuh``), or, ``gated`` too, those under gates; ``wide``: a plain chain's under an automaton of many
    columns (``wide.cuh``), or, ``circuits`` too, any circuit's (``regions_wide.cuh``), ``gated`` or not: extensions of their own, so that the plain ones cost nothing more."""
    kind = "_regions" * circuits + "_wide" * wide + "_gated" * gated
    if kind in _px_modules:
        return _px_modules[kind]
    _px_modules[kind] = None
    if not ENABLE_CUDA_KERNELS or not torch.cuda.is_available():
        return None
    from torch.utils.cpp_extension import CUDA_HOME
    cc = torch.cuda.get_device_capability()
    if CUDA_HOME is None or cc < (8, 0):
        return None
    from pyjuice.utils.cuda_ext import jit_load
    name = f"pyjuice_dfa_exact_prefix{kind}_cuda"
    define = [f"-DPJ_{part}=1" for part, on in (("GATED", gated), ("CIRCUITS", circuits), ("WIDE", wide)) if on]
    try:
        _px_modules[kind] = jit_load(name, sources = [os.path.join(_THIS_DIR, "prefix.cu")],
                                     extra_cuda_cflags = ["-O3", f"-arch=sm_{cc[0]}{cc[1]}", "-DNDEBUG"] + _HOST_FLAGS + define, verbose = False)
    except Exception as e:
        warnings.warn(f"pyjuice CUDA kernel '{name}' failed to compile ({type(e).__name__}: {e}). "
                      f"The dfa_exact backend answers a chain's queries as every other circuit's.", RuntimeWarning)
    return _px_modules[kind]

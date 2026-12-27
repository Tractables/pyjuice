"""
Lazy loaders for `LowRank`'s CUDA kernels, the sources beside this file: JIT-compiled on first use, and if
anything about the toolchain is missing (no `nvcc`, no compiler, compile error) the loader disables itself
and the caller falls back to its Triton or torch kernels. The switch and the compile flags are the
parameterizations' (`pyjuice.parameterizations.kernels.c`).
"""

import hashlib
import os
import warnings

from pyjuice.parameterizations.kernels.c import ENABLE_CUDA_KERNELS, _compile_flags

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


_lowrank_module = None
_lowrank_attempted = False


def get_lowrank_module():
    """The low-rank mixture's elementwise kernels around the plain sum-layer kernels (`lowrank_mixture.cu`), or None
    if unavailable (warns once): `LowRank`' "sum_exp" form then keeps its torch passes. Plain CUDA."""
    global _lowrank_module, _lowrank_attempted

    if _lowrank_attempted:
        return _lowrank_module

    _lowrank_attempted = True

    if not ENABLE_CUDA_KERNELS:
        return None

    flags = _compile_flags()
    if flags is None:
        return None

    from pyjuice.utils.cuda_ext import jit_load
    try:
        _lowrank_module = jit_load(
            "pyjuice_lowrank_mixture_cuda",
            sources = [os.path.join(_THIS_DIR, "lowrank_mixture.cu")],
            extra_cuda_cflags = flags, verbose = False)
    except Exception as e:
        warnings.warn(
            f"pyjuice CUDA kernel 'pyjuice_lowrank_mixture_cuda' failed to compile ({type(e).__name__}: {e}). "
            "The low-rank mixture keeps its torch passes.", RuntimeWarning)
        _lowrank_module = None
    return _lowrank_module


_exp_sum_module = None
_exp_sum_attempted = False


def get_exp_sum_module():
    """The "exp_sum" form's fused passes (`lowrank_exp_sum.cu`: the scale made tile by tile, never stored), or None if
    unavailable (warns once): the form then keeps its torch passes. Plain CUDA."""
    global _exp_sum_module, _exp_sum_attempted

    if _exp_sum_attempted:
        return _exp_sum_module

    _exp_sum_attempted = True

    if not ENABLE_CUDA_KERNELS:
        return None

    flags = _compile_flags()
    if flags is None:
        return None

    from pyjuice.utils.cuda_ext import jit_load
    try:
        _exp_sum_module = jit_load(
            "pyjuice_lowrank_exp_sum_cuda",
            sources = [os.path.join(_THIS_DIR, "lowrank_exp_sum.cu")],
            extra_cuda_cflags = flags, verbose = False)
    except Exception as e:
        warnings.warn(
            f"pyjuice CUDA kernel 'pyjuice_lowrank_exp_sum_cuda' failed to compile ({type(e).__name__}: {e}). "
            "The low-rank exp_sum form keeps its torch passes.", RuntimeWarning)
        _exp_sum_module = None
    return _exp_sum_module


_exp_sum_h_module = None
_exp_sum_h_attempted = False


def get_exp_sum_h_module():
    """The "exp_sum" form's fused passes at the default precision from fp16-rounded factors (`lowrank_exp_sum_h.cu`:
    phi one fp16 MMA a tile a 16 ranks, the factors' ranks padded to 16, 32 or 64), or None if unavailable (warns once;
    silently below compute capability 9.0, whose bulk copies and tensor-map reduces they take): the bf16 three-term
    passes of `lowrank_exp_sum.cu` then serve. Plain CUDA."""
    global _exp_sum_h_module, _exp_sum_h_attempted

    if _exp_sum_h_attempted:
        return _exp_sum_h_module

    _exp_sum_h_attempted = True

    if not ENABLE_CUDA_KERNELS:
        return None

    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0):
        return None

    flags = _compile_flags()
    if flags is None:
        return None

    from pyjuice.utils.cuda_ext import jit_load
    try:
        _exp_sum_h_module = jit_load(
            "pyjuice_lowrank_exp_sum_h_cuda",
            sources = [os.path.join(_THIS_DIR, "lowrank_exp_sum_h.cu")],
            extra_cuda_cflags = flags, verbose = False)
    except Exception as e:
        warnings.warn(
            f"pyjuice CUDA kernel 'pyjuice_lowrank_exp_sum_h_cuda' failed to compile ({type(e).__name__}: {e}). "
            "The exp_sum form keeps its bf16 three-term passes.", RuntimeWarning)
        _exp_sum_h_module = None
    return _exp_sum_h_module


_shared_rows_module = None
_shared_rows_attempted = False
_shared_rows_mass_module = None
_shared_rows_mass_attempted = False


def get_shared_rows_mass_module():
    """The shared-rows backward that also carries the gradient through the nodes' masses (`lowrank_shared_rows.cu` built with
    -DSR_MASS, `sr_backward` alone: built when a circuit first needs it), or None if unavailable (as
    :func:`get_shared_rows_module`): torch then adds that gradient after the layer's backward."""
    global _shared_rows_mass_module, _shared_rows_mass_attempted

    if _shared_rows_mass_attempted:
        return _shared_rows_mass_module

    _shared_rows_mass_attempted = True

    if get_shared_rows_module() is None:
        return None

    from pyjuice.utils.cuda_ext import jit_load
    try:
        _shared_rows_mass_module = jit_load(
            "pyjuice_lowrank_shared_rows_mass_cuda",
            sources = [os.path.join(_THIS_DIR, "lowrank_shared_rows.cu")],
            extra_cuda_cflags = [*_compile_flags(), "-DSR_MASS"], verbose = False)
    except Exception as e:
        warnings.warn(
            f"pyjuice CUDA kernel 'pyjuice_lowrank_shared_rows_mass_cuda' failed to compile ({type(e).__name__}: {e}). "
            "The gradient through the child masses keeps its torch pass.", RuntimeWarning)
        _shared_rows_mass_module = None
    return _shared_rows_mass_module


def get_shared_rows_module():
    """The "exp_sum" form's passes over shared rows (`lowrank_shared_rows.cu`: a row's factors read by several samples,
    `child_log_prior`, several node vectors on one slice -- `shared_rows.py`), or None if unavailable (warns once; silently
    below compute capability 9.0, whose stmatrix and vector reductions they take): the layer then keeps its torch
    passes. Plain CUDA."""
    global _shared_rows_module, _shared_rows_attempted

    if _shared_rows_attempted:
        return _shared_rows_module

    _shared_rows_attempted = True

    if not ENABLE_CUDA_KERNELS:
        return None

    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0):
        return None

    flags = _compile_flags()
    if flags is None:
        return None

    from pyjuice.utils.cuda_ext import jit_load
    try:
        _shared_rows_module = jit_load(
            "pyjuice_lowrank_shared_rows_cuda",
            sources = [os.path.join(_THIS_DIR, "lowrank_shared_rows.cu")],
            extra_cuda_cflags = flags, verbose = False)
    except Exception as e:
        warnings.warn(
            f"pyjuice CUDA kernel 'pyjuice_lowrank_shared_rows_cuda' failed to compile ({type(e).__name__}: {e}). "
            "The shared-rows passes keep their torch passes.", RuntimeWarning)
        _shared_rows_module = None
    return _shared_rows_module


_path_module = None
_path_attempted = False
_path_functions = {}


def get_path_module(function = None):
    """A decoder session's conditionals along paths of small sums (`lowrank_path.cu`: `queries/decoder/paths.py`), or None
    if unavailable (warns once; silently below compute capability 9.0, whose dependent launches they chain by): the
    session then runs the layers' passes. Plain CUDA, without `--use_fast_math`: its logs and exponentials are the
    accurate ones, and infinite logs (a probability of 0) count.

    `function`: a header with a model's `StepFunction` (`lowrank_beam.cuh`): the kernels built with it, a module of their own.
    One that does not compile is an error."""
    global _path_module, _path_attempted

    if function is not None:
        function = os.path.abspath(function)
        if function not in _path_functions:
            _path_functions[function] = _load_path_module(function)
        return _path_functions[function]

    if _path_attempted:
        return _path_module

    _path_attempted = True

    try:
        _path_module = _load_path_module()
    except Exception as e:
        warnings.warn(
            f"pyjuice CUDA kernel 'pyjuice_lowrank_path_cuda' failed to compile ({type(e).__name__}: {e}). "
            "Decoder sessions run the layers' passes.", RuntimeWarning)
        _path_module = None
    return _path_module


def _load_path_module(function = None):
    if not ENABLE_CUDA_KERNELS:
        return None

    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0):
        return None

    flags = _compile_flags()
    if flags is None:
        return None

    from pyjuice.utils.cuda_ext import jit_load
    name, source = "pyjuice_lowrank_path_cuda", os.path.join(_THIS_DIR, "lowrank_path.cu")
    if function is not None:                                     # a source of its own: the header's name, then the kernels
        from torch.utils.cpp_extension import _get_build_directory
        name += "_" + hashlib.md5(function.encode()).hexdigest()[:12]
        text = f'#define STEP_FUNCTION "{function}"\n#include "{source}"\n'
        source = os.path.join(_get_build_directory(name, verbose = False), "with_function.cu")
        os.makedirs(os.path.dirname(source), exist_ok = True)
        if not os.path.exists(source) or open(source).read() != text:
            with open(source, "w") as f:
                f.write(text)
    return jit_load(name, sources = [source], extra_cuda_cflags = [f for f in flags if f != "--use_fast_math"], verbose = False)


_top_k_module = None
_top_k_attempted = False


def get_top_k_module():
    """`LowRank(top_k)` sum layers' fused forward (`lowrank_top_k.cu`: the tile made in registers from fp16-rounded
    factors, contracted with the token's slots in TF32), or None if unavailable (warns once; silently below compute
    capability 8.0, whose TF32 MMAs it takes): the layers then keep their float64 reference (`lowrank/top_k.py`).
    Plain CUDA."""
    global _top_k_module, _top_k_attempted

    if _top_k_attempted:
        return _top_k_module

    _top_k_attempted = True

    if not ENABLE_CUDA_KERNELS:
        return None

    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        return None

    flags = _compile_flags()
    if flags is None:
        return None

    from pyjuice.utils.cuda_ext import jit_load
    try:
        _top_k_module = jit_load(
            "pyjuice_lowrank_top_k_cuda",
            sources = [os.path.join(_THIS_DIR, "lowrank_top_k.cu")],
            extra_cuda_cflags = flags, verbose = False)
    except Exception as e:
        warnings.warn(
            f"pyjuice CUDA kernel 'pyjuice_lowrank_top_k_cuda' failed to compile ({type(e).__name__}: {e}). "
            "`LowRank(top_k)` sum layers keep their float64 reference.", RuntimeWarning)
        _top_k_module = None
    return _top_k_module


_top_k_leaf_module = None
_top_k_walk_module = None
_top_k_leaf_attempted = False
_top_k_walk_attempted = False


def get_top_k_leaf_module():
    """`LowRank(top_k)` soft-evidence leaves' passes (`lowrank_top_k_leaf.cu`: the candidates' rows of a transposed
    log2 table, the normalizers, values, slot weights and gradients a tile a sample), or None if unavailable (warns
    once): the leaves then keep their torch passes (`lowrank/top_k.py`). Plain CUDA."""
    global _top_k_leaf_module, _top_k_leaf_attempted

    if _top_k_leaf_attempted:
        return _top_k_leaf_module

    _top_k_leaf_attempted = True

    if not ENABLE_CUDA_KERNELS:
        return None

    import torch
    if not torch.cuda.is_available():
        return None

    flags = _compile_flags()
    if flags is None:
        return None

    from pyjuice.utils.cuda_ext import jit_load
    try:
        _top_k_leaf_module = jit_load(
            "pyjuice_lowrank_top_k_leaf_cuda",
            sources = [os.path.join(_THIS_DIR, "lowrank_top_k_leaf.cu")],
            extra_cuda_cflags = flags, verbose = False)
    except Exception as e:
        warnings.warn(
            f"pyjuice CUDA kernel 'pyjuice_lowrank_top_k_leaf_cuda' failed to compile ({type(e).__name__}: {e}). "
            "`LowRank(top_k)` leaves keep their torch passes.", RuntimeWarning)
        _top_k_leaf_module = None
    return _top_k_leaf_module


_top_k_tilt_module = None
_top_k_tilt_attempted = False



def get_top_k_walk_module():
    """`juice.queries.sample`'s walk of a run of `LowRank(top_k)` levels, a CTA a sample (`lowrank_top_k_walk.cu`), or
    None if unavailable (warns once): the walk then takes its Triton kernel (`top_k_query_kernels`). Plain CUDA."""
    global _top_k_walk_module, _top_k_walk_attempted

    if _top_k_walk_attempted:
        return _top_k_walk_module

    _top_k_walk_attempted = True

    if not ENABLE_CUDA_KERNELS:
        return None

    import torch
    if not torch.cuda.is_available():
        return None

    flags = _compile_flags()
    if flags is None:
        return None

    from pyjuice.utils.cuda_ext import jit_load
    try:
        _top_k_walk_module = jit_load(
            "pyjuice_lowrank_top_k_walk_cuda",
            sources = [os.path.join(_THIS_DIR, "lowrank_top_k_walk.cu")],
            extra_cuda_cflags = flags, verbose = False)
    except Exception as e:
        warnings.warn(
            f"pyjuice CUDA kernel 'pyjuice_lowrank_top_k_walk_cuda' failed to compile ({type(e).__name__}: {e}). "
            "The `LowRank(top_k)` walk takes its Triton kernel.", RuntimeWarning)
        _top_k_walk_module = None
    return _top_k_walk_module


_top_k_tilt_module = None
_top_k_tilt_attempted = False

def get_top_k_tilt_module():
    """`LowRank(top_k)` soft-evidence leaves' tilt products (`lowrank_top_k_tilt.cu`: the forward's tilts log2 e (A B)^T
    and their gradients, exact fp32 on the CUDA cores), or None if unavailable (warns once; silently below compute
    capability 8.0, whose cp.async the gradients' kernel takes): cuBLAS's products then serve. Plain CUDA."""
    global _top_k_tilt_module, _top_k_tilt_attempted

    if _top_k_tilt_attempted:
        return _top_k_tilt_module

    _top_k_tilt_attempted = True

    if not ENABLE_CUDA_KERNELS:
        return None

    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        return None

    flags = _compile_flags()
    if flags is None:
        return None

    from pyjuice.utils.cuda_ext import jit_load
    try:
        _top_k_tilt_module = jit_load(
            "pyjuice_lowrank_top_k_tilt_cuda",
            sources = [os.path.join(_THIS_DIR, "lowrank_top_k_tilt.cu")],
            extra_cuda_cflags = flags, verbose = False)
    except Exception as e:
        warnings.warn(
            f"pyjuice CUDA kernel 'pyjuice_lowrank_top_k_tilt_cuda' failed to compile ({type(e).__name__}: {e}). "
            "`LowRank(top_k)` leaves' tilt products keep cuBLAS's.", RuntimeWarning)
        _top_k_tilt_module = None
    return _top_k_tilt_module


_top_k_readout_module = None
_top_k_readout_attempted = False


def get_top_k_readout_module():
    """The conditional's read-out of `LowRank(top_k)` soft-evidence leaves (`lowrank_top_k_readout.cu`: its sums split
    over the nodes, the tilt made in the kernel), or None if unavailable (warns once): the read-out then takes its
    Triton kernel (`top_k_query_kernels`). Plain CUDA."""
    global _top_k_readout_module, _top_k_readout_attempted

    if _top_k_readout_attempted:
        return _top_k_readout_module

    _top_k_readout_attempted = True

    if not ENABLE_CUDA_KERNELS:
        return None

    import torch
    if not torch.cuda.is_available():
        return None

    flags = _compile_flags()
    if flags is None:
        return None

    from pyjuice.utils.cuda_ext import jit_load
    try:
        _top_k_readout_module = jit_load(
            "pyjuice_lowrank_top_k_readout_cuda",
            sources = [os.path.join(_THIS_DIR, "lowrank_top_k_readout.cu")],
            extra_cuda_cflags = flags, verbose = False)
    except Exception as e:
        warnings.warn(
            f"pyjuice CUDA kernel 'pyjuice_lowrank_top_k_readout_cuda' failed to compile ({type(e).__name__}: {e}). "
            "The `LowRank(top_k)` read-out takes its Triton kernel.", RuntimeWarning)
        _top_k_readout_module = None
    return _top_k_readout_module


_fp8_module = None
_fp8_attempted = False


def get_pass_end_fp8_module():
    """The "sum_exp" form's pass's end operands in e4m3 (`lowrank_pass_end_fp8.cu`: `LowRank(flow_precision =
    "fp8")`), or None if unavailable (warns once): the pass's end then keeps its bf16 operands. Plain CUDA."""
    global _fp8_module, _fp8_attempted

    if _fp8_attempted:
        return _fp8_module

    _fp8_attempted = True

    if not ENABLE_CUDA_KERNELS:
        return None

    flags = _compile_flags()
    if flags is None:
        return None

    from pyjuice.utils.cuda_ext import jit_load
    try:
        _fp8_module = jit_load(
            "pyjuice_lowrank_pass_end_fp8_cuda",
            sources = [os.path.join(_THIS_DIR, "lowrank_pass_end_fp8.cu")],
            extra_cuda_cflags = flags, verbose = False)
    except Exception as e:
        warnings.warn(
            f"pyjuice CUDA kernel 'pyjuice_lowrank_pass_end_fp8_cuda' failed to compile ({type(e).__name__}: {e}). "
            "The low-rank pass's end keeps its bf16 operands.", RuntimeWarning)
        _fp8_module = None
    return _fp8_module


_stream_module = None
_stream_attempted = False


def get_lowrank_stream_module():
    """The "sum_exp" form's forward over the virtual batch, the virtual child values never stored -- the `expand` fused
    into the stream kernel's pre-pass, or the whole layer one launch (`lowrank_stream.cu`: CuTe and TMA, the sum-layer
    kernels' toolchain) --, or None if unavailable (warns once): the virtual batch then keeps the plain path
    (`lowrank_expand`, the twin's forward)."""
    global _stream_module, _stream_attempted

    if _stream_attempted:
        return _stream_module

    _stream_attempted = True

    if not ENABLE_CUDA_KERNELS:
        return None

    from pyjuice.layer.kernels.c import _compile_flags as _cute_flags
    flags = _cute_flags()
    if flags is None:
        return None
    cuda_cflags, ldflags = flags

    from pyjuice.utils.cuda_ext import jit_load
    try:
        _stream_module = jit_load(
            "pyjuice_lowrank_stream_cuda",
            sources = [os.path.join(_THIS_DIR, "lowrank_stream.cu")],
            extra_cuda_cflags = cuda_cflags, extra_ldflags = ldflags, verbose = False)
    except Exception as e:
        warnings.warn(
            f"pyjuice CUDA kernel 'pyjuice_lowrank_stream_cuda' failed to compile ({type(e).__name__}: {e}). "
            "The low-rank mixture's virtual batch keeps its plain path.", RuntimeWarning)
        _stream_module = None
    return _stream_module


_fused_end_module = None
_fused_end_attempted = False


def get_pass_end_fused_module():
    """The pass's end's two products as split-K GEMMs that form their operands from the kept exponentials in their own
    stages (`lowrank_pass_end_fused.cu`: CuTe and TMA, the sum-layer kernels' toolchain), or None if unavailable (warns
    once): the pass's end then forms the operands (`lowrank_kept_operands`) for cuBLAS."""
    global _fused_end_module, _fused_end_attempted

    if _fused_end_attempted:
        return _fused_end_module

    _fused_end_attempted = True

    if not ENABLE_CUDA_KERNELS:
        return None

    from pyjuice.layer.kernels.c import _compile_flags as _cute_flags
    flags = _cute_flags()
    if flags is None:
        return None
    cuda_cflags, ldflags = flags

    from pyjuice.utils.cuda_ext import jit_load
    try:
        _fused_end_module = jit_load(
            "pyjuice_lowrank_pass_end_fused_cuda",
            sources = [os.path.join(_THIS_DIR, "lowrank_pass_end_fused.cu")],
            extra_cuda_cflags = cuda_cflags, extra_ldflags = ldflags, verbose = False)
    except Exception as e:
        warnings.warn(
            f"pyjuice CUDA kernel 'pyjuice_lowrank_pass_end_fused_cuda' failed to compile ({type(e).__name__}: {e}). "
            "The low-rank pass's end forms its operands for cuBLAS.", RuntimeWarning)
        _fused_end_module = None
    return _fused_end_module

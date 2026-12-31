import os
import subprocess
import sys

import pytest
import torch
import triton
import triton.language as tl

from pyjuice.utils.kernel_launcher import FastJITFunction3x


# Raw kernel function (NOT @triton.jit -- FastJITFunction3x / triton.jit wrap it themselves).
def _scale_kernel(x_ptr, y_ptr, n, scale, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask = mask) * scale, mask = mask)


@pytest.mark.skipif(not (torch.cuda.is_available() and int(triton.__version__.split(".")[0]) >= 3),
                    reason="FastJITFunction3x targets triton >= 3 on CUDA")
def test_fast_jit3x_matches_reference_no_silent_miscache():
    """
    The triton>=3 fast launcher caches the compiled kernel under a cheap signature and relaunches it
    directly. Its signature must be a SUPERSET of everything triton specializes on -- otherwise a
    cache hit would silently reuse a kernel compiled for a DIFFERENT alignment / dtype / constexpr.
    This test hammers exactly those axes and checks bit-identical results vs the stock triton.jit
    launch on every call (a too-coarse signature would silently corrupt at least one).
    """
    dev = torch.device("cuda:0")
    ref = triton.jit(_scale_kernel)
    fast = FastJITFunction3x(_scale_kernel)

    torch.manual_seed(0)
    # Vary: size, dtype, constexpr BLOCK, scalar `scale`, AND pointer alignment (offset slices) --
    # interleaved and repeated so cached entries are exercised, including the aligned/misaligned pair
    # that share constexprs (the case a coarse signature would mis-cache).
    configs = []
    for dtype in (torch.float32, torch.float16):
        for BLOCK in (64, 128):
            for n in (1000, 4096):
                for off in (0, 1, 3):           # 0 -> 16B aligned; 1/3 -> misaligned
                    configs.append((dtype, BLOCK, n, off))
    configs = configs * 3                        # repeat -> hit the cached fast path many times

    for dtype, BLOCK, n, off in configs:
        base = torch.randn(n + off, device = dev, dtype = dtype)
        x = base[off:]
        scale = 2.5
        grid = (triton.cdiv(n, BLOCK),)
        y_ref = torch.zeros(n, device = dev, dtype = dtype)
        y_fast = torch.zeros(n, device = dev, dtype = dtype)
        ref[grid](x, y_ref, n, scale, BLOCK = BLOCK)
        fast[grid](x, y_fast, n, scale, BLOCK = BLOCK)
        torch.cuda.synchronize()
        assert torch.equal(y_ref, y_fast), \
            f"fast launcher diverged from triton.jit (dtype={dtype}, BLOCK={BLOCK}, n={n}, off={off})"
        # and both must equal the actual math
        assert torch.allclose(y_fast.float(), (x * scale).float(), atol = 1e-2), "wrong result"


# Every kind of parameter: tensors, ints, a float, a pointer that may be None, constexprs, defaults.
def _mixed_kernel(x_ptr, y_ptr, n, scale, z_ptr, offset = 0, A: tl.constexpr = 4, FLAG: tl.constexpr = False,
                  B: tl.constexpr = 32):
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask = mask) * scale + offset + A
    if FLAG:
        v = v + tl.load(z_ptr + offs, mask = mask)
    tl.store(y_ptr + offs, v, mask = mask)


@pytest.mark.skipif(not (torch.cuda.is_available() and int(triton.__version__.split(".")[0]) >= 3),
                    reason="FastJITFunction3x targets triton >= 3 on CUDA")
def test_fast_jit3x_binders_build_the_generic_signature():
    """
    A call pattern's generated binder (positional count, keyword names in order) builds exactly the
    signature the generic binding (`_gather` + `_signature`) does, and the same values but the tensors on
    the current device as their addresses (a CPU tensor, or one on another device, as it is); a pattern
    the generic binding does not bind plainly (a name repeated or unknown, a required parameter missing)
    gets none.
    """
    fast = FastJITFunction3x(_mixed_kernel)
    dev = torch.device("cuda:0")
    x, y = torch.randn(100, device = dev), torch.zeros(100, device = dev)
    xc = torch.randn(100)                                        # a CPU tensor: passed as it is
    names = [p.name for p in fast.params]
    full = dict(x_ptr = x, y_ptr = y, n = 100, scale = 0.5, z_ptr = None, offset = 3, A = 8, FLAG = True, B = 64)
    patterns = []
    for npos in range(len(names) + 1):
        pos = names[:npos]
        rest = [k for k in names[npos:]]
        for drop in ([], ["offset"], ["A", "FLAG", "B"], ["offset", "B"]):
            kw = [k for k in rest if k not in drop]
            if any(k in pos for k in drop):
                continue
            for meta in ({}, {"num_warps": 2}, {"num_stages": 1, "num_warps": 4}):
                for order in (kw, kw[::-1]):
                    patterns.append((pos, order, meta))
    assert len(patterns) > 100
    for pos, order, meta in patterns:
        for xv in (x, x[1:], xc):
            vals_in = dict(full, x_ptr = xv)
            args = tuple(vals_in[k] for k in pos)
            kwargs = {**{k: vals_in[k] for k in order}, **meta}
            bind = fast._binder(len(args), tuple(kwargs))
            assert bind is not None, (pos, order, meta)
            for current in (0, 1):                               # (1: the tensors' device is not the current one)
                got_vals, got_sig = bind(current, args, kwargs)
                vals, meta_items = fast._gather(args, kwargs)
                assert got_sig == fast._signature(vals, current, meta_items), (pos, order, meta)
                want = [v.data_ptr() if isinstance(v, torch.Tensor) and v.get_device() == current else v for v in vals]
                assert len(got_vals) == len(want)
                for g, w in zip(got_vals, want):
                    assert (g is w) or (type(g) is int and g == w), (pos, order, meta, current, g, w)
                assert sum(type(g) is int and isinstance(v, torch.Tensor) for g, v in zip(got_vals, vals)) == \
                    (sum(isinstance(v, torch.Tensor) and v.is_cuda for v in vals) if current == 0 else 0)
    # not bound plainly: the generic binding's (unknown names fall back, repeated ones keep the keyword's)
    assert fast._binder(2, ("x_ptr", "n", "scale", "z_ptr")) is None                 # x_ptr twice
    assert fast._binder(0, ("x_ptr", "y_ptr", "n", "scale", "z_ptr", "bogus")) is None
    assert fast._binder(0, ("x_ptr", "y_ptr", "n", "scale")) is None                  # z_ptr missing
    assert fast._binder(len(names) + 1, ()) is None


@pytest.mark.skipif(not (torch.cuda.is_available() and int(triton.__version__.split(".")[0]) >= 3),
                    reason="FastJITFunction3x targets triton >= 3 on CUDA")
def test_fast_jit3x_runs_with_addresses_and_rejects_cpu_tensors():
    """
    The fast launch hands Triton a tensor on the current device as its address: the same results as the
    stock launch, every parameter kind, the cached patterns relaunched; a CPU tensor of the same dtype and
    alignment as a cached launch's is passed as it is, and Triton's launcher rejects it as it does on the
    stock path.
    """
    dev = torch.device("cuda:0")
    ref = triton.jit(_mixed_kernel)
    fast = FastJITFunction3x(_mixed_kernel)
    torch.manual_seed(0)
    n = 1000
    x, z = torch.randn(n + 1, device = dev), torch.randn(n, device = dev)
    for _ in range(3):
        for xv in (x[:n], x[1:]):
            for flag in (False, True):
                y_ref, y_fast = torch.zeros(n, device = dev), torch.zeros(n, device = dev)
                ref[(triton.cdiv(n, 64),)](xv, y_ref, n, 0.5, z, offset = 2, FLAG = flag, B = 64)
                fast[(triton.cdiv(n, 64),)](xv, y_fast, n, 0.5, z, offset = 2, FLAG = flag, B = 64)
                fast[(triton.cdiv(n, 64),)](xv, y_fast, n = n, scale = 0.5, z_ptr = z, offset = 2, FLAG = flag,
                                            B = 64, num_warps = 4)
                torch.cuda.synchronize()
                assert torch.equal(y_ref, y_fast)
    base = torch.empty(n + 64)                                  # a CPU tensor aligned as the CUDA ones
    xc = base[((-base.data_ptr()) % 16) // 4:][:n]
    assert xc.data_ptr() & 15 == x[:n].data_ptr() & 15

    def outcome(kernel):
        try:
            kernel[(triton.cdiv(n, 64),)](xc, torch.zeros(n, device = dev), n, 0.5, z, offset = 2, FLAG = True, B = 64)
            torch.cuda.synchronize()
        except Exception as e:
            return type(e), "cpu tensor" in str(e)
        return None

    stock = outcome(ref)
    if stock is None:
        pytest.skip("this driver lets kernels read pageable host memory: no rejection to keep")
    assert outcome(fast) == stock


def _same_binding(got, want):
    """Whether two bindings `(values, signature)` are the same: equal signatures hashing alike, every value the
    same object or the same address."""
    (gv, gs), (wv, ws) = got, want
    return gs == ws and hash(gs) == hash(ws) and len(gv) == len(wv) and \
        all(g is w or (type(g) is int and type(w) is int and g == w) for g, w in zip(gv, wv))


class _TensorSubclass(torch.Tensor):
    pass


def _binding_values(dev):
    """Values for `_mixed_kernel`'s tensor and scalar parameters: every kind the C++ binding takes or declines."""
    base = torch.randn(64, device = dev)
    tensors = [base, base[1:], base[2:], base[3:], torch.randn(8, 8, device = dev).t(), torch.zeros((), device = dev),
               torch.empty(0, device = dev), torch.randn(16, device = dev, requires_grad = True),
               torch.nn.Parameter(torch.randn(16, device = dev)), torch.randn(16), torch.randn(16)[1:],
               base.as_subclass(_TensorSubclass)]
    tensors += [torch.ones(16, device = dev, dtype = d)[o:] for d in (torch.float16, torch.bfloat16, torch.float64,
                torch.int8, torch.uint8, torch.int32, torch.int64, torch.bool) for o in (0, 1)]
    scalars = [0.5, 3, -1, 2 ** 70, True, None]
    return tensors, scalars


@pytest.mark.skipif(not (torch.cuda.is_available() and int(triton.__version__.split(".")[0]) >= 3),
                    reason="FastJITFunction3x targets triton >= 3 on CUDA")
def test_fast_jit3x_cpp_binding_builds_the_python_bindings(monkeypatch):
    """
    The C++ binding (`pyjuice.utils.c`, `launch_bind.cpp`) builds exactly the values and signature of the
    generated Python binding, for every kind of value: tensors of every dtype and 16-byte alignment class, views,
    0-d and empty ones, ones requiring grad, a Parameter, CPU tensors, a tensor subclass (declined: bound in Python),
    scalars of every kind, constexprs, meta-parameters, defaults -- with the tensors' device the current one or not.
    """
    import pyjuice.utils.kernel_launcher as KL
    if KL.launch_bind() is None:
        pytest.skip("the C++ binding does not build here")
    fast = FastJITFunction3x(_mixed_kernel)
    dev = torch.device("cuda:0")
    tensors, scalars = _binding_values(dev)
    patterns = [((), {}), (("x_ptr", "y_ptr"), {"num_warps": 4}), (("x_ptr",), {"num_stages": 1, "num_warps": 2})]
    with monkeypatch.context() as m:
        m.setattr(KL, "launch_bind", lambda: None)
        python = {}
        for pos, meta in patterns:
            kw = [k for k in ("x_ptr", "y_ptr", "n", "scale", "z_ptr", "offset", "FLAG") if k not in pos]
            python[pos] = fast._binder(len(pos), tuple(kw) + tuple(meta))
    checked = 0
    for pos, meta in patterns:
        kw = [k for k in ("x_ptr", "y_ptr", "n", "scale", "z_ptr", "offset", "FLAG") if k not in pos]
        native = fast._binder(len(pos), tuple(kw) + tuple(meta))
        assert native is not None and native is not python[pos]
        for xv in tensors:
            for sv in scalars:
                for flag in (False, True):
                    vals = dict(x_ptr = xv, y_ptr = tensors[0], n = 64, scale = sv, z_ptr = tensors[-1], offset = sv,
                                FLAG = flag)
                    args = tuple(vals[k] for k in pos)
                    kwargs = {**{k: vals[k] for k in kw}, **meta}
                    for current in (0, 1):
                        assert _same_binding(native(current, args, kwargs), python[pos](current, args, kwargs)), \
                            (pos, meta, type(xv), xv.dtype, xv.device, sv, flag, current)
                        checked += 1
    assert checked > 1000


class _Mode(torch.overrides.TorchFunctionMode):
    def __torch_function__(self, func, types, args = (), kwargs = None):
        return func(*args, **(kwargs or {}))


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "requires CUDA")
def test_cpp_binding_declines_what_it_does_not_bind_as_python_does():
    """
    The C++ binding's domain: exact Tensors and Parameters, strided, on the CPU or a CUDA device, with no
    TorchFunctionMode active -- for anything else (a subclass, a sparse or meta tensor, a mode the Python binding's
    attribute reads would go through) it returns None, and the launcher binds that call in Python.
    """
    from pyjuice.utils.c import launch_bind
    native = launch_bind()
    if native is None:
        pytest.skip("the C++ binding does not build here")
    x = torch.randn(16, device = "cuda:0")
    bind = lambda v, current = 0: native.bind(current, (v, 7), b"\x00\x01", (("num_warps", 4),))
    for v in (x, x[1:], torch.nn.Parameter(x.clone()), torch.randn(16), x.view(4, 4).t()):
        got = bind(v)
        assert got is not None
        assert got[1] == (0, (v.dtype, v.data_ptr() & 15), 7, (("num_warps", 4),))
        assert got[0][1] == 7 and (got[0][0] == v.data_ptr() if v.is_cuda else got[0][0] is v)
        assert bind(v, 1)[0][0] is v                               # (not the current device: as it is)
    for v in (x.as_subclass(_TensorSubclass), x.to_sparse(), torch.empty(16, device = "meta")):
        assert bind(v) is None, type(v)
    with _Mode():
        assert bind(x) is None
    assert native.bind(0, (3, None, 0.5), b"\x00\x00\x00", ()) == ((3, None, 0.5), (0, 3, None, 0.5, ()))
    got = native.bind(0, (x,), b"\x01", ())                        # a constexpr: by value, whatever it is
    assert got[0][0] is x and got[1][1] is x
    with pytest.raises(ValueError):
        native.bind(0, (x,), b"", ())


class _Recorder:
    """A compiled kernel's launcher (`CompiledKernel._run`), recording every launch's arguments; ``fail`` an
    exception (a type) to raise once instead of launching."""

    def __init__(self, run, log):
        self.run, self.log, self.fail = run, log, None

    def __call__(self, *args):
        self.log.append(args)
        if self.fail is not None:
            fail, self.fail = self.fail, None
            raise fail("injected")
        return self.run(*args)


def _record(fast, log):
    for kernel in fast.cache.values():
        if not isinstance(kernel.run, _Recorder):
            kernel._run = _Recorder(kernel.run, log)


def _same_run(got, want):
    """Whether two launches' `run` arguments are the same: the same objects, or equal ints (addresses, the stream)."""
    return len(got) == len(want) and all(g is w or (type(g) is int and type(w) is int and g == w)
                                          for g, w in zip(got, want))


def _native(fast):
    from pyjuice.utils.c import launch_bind
    return launch_bind() is not None and fast._native_state() is not None


def test_version_counters_in_one_call():
    """`tensor_versions` is `Tensor._version` of every tensor, by the C++ module or without it; the module leaves to Python what may
    read otherwise there, and holds on to nothing."""
    from pyjuice.layer.parameterized_sum_layer import tensor_version, tensor_versions
    from pyjuice.utils.c import launch_bind

    native = launch_bind()
    if native is None:
        pytest.skip("the C++ module does not build here")

    class Own(torch.Tensor):
        pass

    class Mode(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, f, types, args = (), kwargs = None):
            return f(*args, **(kwargs or {}))

    a, b, p = torch.zeros(3), torch.zeros(3, device = "cuda" if torch.cuda.is_available() else "cpu"), torch.nn.Parameter(torch.zeros(2))
    a.add_(1)
    a[1:].mul_(2)                                                    # (by a view of it)
    b.mul_(2)
    own = torch.zeros(2).as_subclass(Own)
    own.add_(1)
    with torch.inference_mode():
        untold = torch.zeros(2)

    one_by_one = lambda entries: [tensor_version(t) if torch.is_tensor(t) else None
                                  for e in entries for t in (e if isinstance(e, (tuple, list)) else (e,))]
    for entries, taken in (((a, b, p, untold), True), (((a, b), [p], (), untold), True), ((), True), ((a, own), False),
                           ((a, None), False), (("ab",), False), ((a, (b, (p,))), False)):
        want = one_by_one(entries)
        assert native.versions(entries) == (want if taken else None) and tensor_versions(entries) == want
    assert tensor_versions({0: (a, b), 1: (p,)}.values()) == [2, 1, 0]
    with Mode():
        assert native.versions((a,)) is None and tensor_versions((a,)) == [2]
    for wrong in ((), (a,), ([a],), ((a,), (b,))):
        with pytest.raises(TypeError):
            native.versions(*wrong)
    held = sys.getrefcount(a)
    for _ in range(100):
        native.versions((a, (a, untold)))
        native.versions((a, None))
    assert sys.getrefcount(a) == held


@pytest.mark.skipif(not (torch.cuda.is_available() and int(triton.__version__.split(".")[0]) >= 3),
                    reason="FastJITFunction3x targets triton >= 3 on CUDA")
def test_cpp_launcher_launches_as_the_python_path():
    """
    The C++ launcher (`kernel[grid]`, `launch_bind.cpp`) launches a call of a pattern the Python path bound plainly
    exactly as the Python path (`_launch`) does: the same compiled kernel's `run` called with the same arguments --
    the grid (one, two or three dimensions), the stream, the kernel's function and metadata, no launch metadata, the
    hooks (an empty chain as None), every value bound (tensors as addresses or as they are, scalars, None,
    constexprs, defaults) -- for every pattern of positional and keyword arguments, meta-parameters, values in any
    alignment, and without the Python path; the results the stock launch's.
    """
    fast = FastJITFunction3x(_mixed_kernel)
    if not _native(fast):
        pytest.skip("the C++ launcher does not build here")
    ref = triton.jit(_mixed_kernel)
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    n = 300
    x, z = torch.randn(n + 1, device = dev), torch.randn(n, device = dev)
    names = [p.name for p in fast.params]
    python_calls = []
    real = fast._launch
    fast._launch = lambda grid, args, kwargs: (python_calls.append(1), real(grid, args, kwargs))[1]
    log = []
    checked = 0
    for npos in (0, 2, 5, 7):
        for meta in ({}, {"num_warps": 2}, {"num_stages": 1, "num_warps": 4}):
            for drop in ([], ["offset"], ["A", "FLAG"]):
                for xv, flag, scale, grid in ((x[:n], False, 0.5, (5,)), (x[1:], True, 2, (5, 1)),
                                              (x[:n], True, -1.5, (5, 1, 1))):
                    full = dict(x_ptr = xv, y_ptr = None, n = n, scale = scale, z_ptr = z, offset = 3, A = 2,
                                FLAG = flag, B = 64)
                    for out_ref, out in ((torch.zeros(n, device = dev), torch.zeros(n, device = dev)),):
                        full["y_ptr"] = out
                        pos = names[:npos]
                        kw = [k for k in names[npos:] if k not in drop]
                        args = tuple(full[k] for k in pos)
                        kwargs = {**{k: full[k] for k in kw}, **meta}
                        ref[grid](*tuple(dict(full, y_ptr = out_ref)[k] for k in pos),
                                  **{**{k: dict(full, y_ptr = out_ref)[k] for k in kw}, **meta})
                        fast[grid](*args, **kwargs)                   # (a first sight: the Python path's)
                        _record(fast, log)
                        del log[:], python_calls[:]
                        fast._launch(grid, args, kwargs)
                        fast[grid](*args, **kwargs)
                        assert len(python_calls) == 1 and len(log) == 2, (npos, meta, drop, grid, python_calls)
                        assert _same_run(log[1], log[0]), (npos, meta, drop, grid)
                        assert log[1][6] is None and log[1][7] is None and log[1][8] is None
                        torch.cuda.synchronize()
                        assert torch.equal(out, out_ref), (npos, meta, drop, grid)
                        checked += 1
    assert checked == 4 * 3 * 3 * 3


@pytest.mark.skipif(not (torch.cuda.is_available() and int(triton.__version__.split(".")[0]) >= 3),
                    reason="FastJITFunction3x targets triton >= 3 on CUDA")
def test_cpp_launcher_hands_over_what_it_does_not_take():
    """
    What the C++ launcher does not launch itself it hands over, as the Python path did every call: a pattern not
    seen yet, one the Python path does not bind plainly (a parameter given twice), a value outside the binding's domain
    (a tensor subclass), a kernel not compiled for the signature (another dtype), a callable grid -- to the Python
    path; a call raising an Exception on the way (the kernel's run) -- to the standard launch, once; a
    KeyboardInterrupt propagates. A hook in the chain is passed and called, a plain hook too. Without the C++ module,
    every launch is the Python path's.
    """
    import pyjuice.utils.kernel_launcher as KL
    fast = FastJITFunction3x(_scale_kernel)
    if not _native(fast):
        pytest.skip("the C++ launcher does not build here")
    dev = torch.device("cuda:0")
    n = 256
    x = torch.randn(n, device = dev)
    y = torch.zeros(n, device = dev)
    taken = []
    real_launch, real_jit = fast._launch, fast.jit_fn

    class Standard:
        def __getitem__(self, grid):
            taken.append("standard")
            return real_jit[grid]

    fast._launch = lambda grid, args, kwargs: (taken.append("python"), real_launch(grid, args, kwargs))[1]
    fast.jit_fn = Standard()

    def launch(*args, grid = (2,), **kwargs):
        del taken[:]
        y.zero_()
        fast[grid](*args, **kwargs)
        torch.cuda.synchronize()
        return list(taken)

    assert launch(x, y, n, 2.0, BLOCK = 128) == ["python", "standard"]       # (unseen: compiled by the standard)
    assert launch(x, y, n, 2.0, BLOCK = 128) == [] and torch.equal(y, x * 2.0)
    assert launch(x, y, n, 3.0, BLOCK = 128, num_warps = 4) == ["python", "standard"]   # (another pattern)
    assert launch(x, y, n, 3.0, BLOCK = 128, num_warps = 4) == [] and torch.equal(y, x * 3.0)
    assert launch(x, y_ptr = y, n = n, scale = 2.0, BLOCK = 128) == ["python"]     # (the first's kernel)
    assert launch(x, y_ptr = y, n = n, scale = 2.0, BLOCK = 128) == []
    assert launch(x.as_subclass(_TensorSubclass), y, n, 2.0, BLOCK = 128) == ["python"]
    assert torch.equal(y, x * 2.0)
    xh = x.half()
    yh = torch.zeros(n, device = dev, dtype = torch.float16)
    del taken[:]
    fast[(2,)](xh, yh, n, 2.0, BLOCK = 128)                                  # (not compiled: the Python path's)
    assert taken == ["python", "standard"]
    for _ in range(2):                                                       # (x_ptr twice: bound generically)
        assert launch(x, y, n, 2.0, x_ptr = x, BLOCK = 128) == ["python"] and torch.equal(y, x * 2.0)
    del taken[:]
    fast[lambda meta: (2,)](x, y, n, 4.0, BLOCK = 128)
    assert taken == ["python", "standard"] and torch.equal(y, x * 4.0)
    log = []
    _record(fast, log)
    for kernel in fast.cache.values():
        kernel.run.fail = RuntimeError
    assert launch(x, y, n, 2.0, BLOCK = 128) == ["standard"] and torch.equal(y, x * 2.0)    # (a compiled one)
    for kernel in fast.cache.values():
        kernel.run.fail = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        launch(x, y, n, 2.0, BLOCK = 128)
    assert taken == []
    for kernel in fast.cache.values():
        kernel.run.fail = None
    hooked = []
    hook = lambda metadata: hooked.append(metadata)
    triton.knobs.runtime.launch_enter_hook.add(hook)
    try:
        del log[:]
        assert launch(x, y, n, 2.0, BLOCK = 128) == [] and hooked == [None] and torch.equal(y, x * 2.0)
        assert log[0][7] is triton.knobs.runtime.launch_enter_hook and log[0][8] is None
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(hook)
    chain = triton.knobs.runtime.launch_enter_hook                           # (a plain hook: passed as it is)
    triton.knobs.runtime.launch_enter_hook = hook
    try:
        del log[:], hooked[:]
        assert launch(x, y, n, 2.0, BLOCK = 128) == [] and hooked == [None] and log[0][7] is hook
    finally:
        triton.knobs.runtime.launch_enter_hook = chain
    with pytest.MonkeyPatch.context() as m:                                  # (no C++ module: the Python path's)
        m.setattr(KL, "launch_bind", lambda: None)
        plain = FastJITFunction3x(_scale_kernel)
        assert plain._native_state() is None and not type(plain[(2,)]).__name__ == "Launcher"
        y.zero_()
        plain[(2,)](x, y, n, 2.0, BLOCK = 128)
        plain[(2,)](x, y, n, 2.0, BLOCK = 128)
        torch.cuda.synchronize()
        assert torch.equal(y, x * 2.0)


def _two_gpus():
    """
    Two GPU ids for a real cross-device launch, or None: the conftest pins every test process to ONE GPU,
    so `device_count()` is always 1 here -- read the pool it published and hand the pair to a child process
    (as tests/queries/sample/sample_scope_plan_test.py does, which explains the trap at length).
    """
    pool = os.environ.get("PYJUICE_TEST_GPU_POOL")
    if pool:
        gpus = [g for g in pool.split(",") if g]
    else:
        try:
            out = subprocess.run(["nvidia-smi", "-L"], capture_output = True, text = True)
            gpus = [str(i) for i in range(len(out.stdout.strip().splitlines()))]
        except (FileNotFoundError, OSError):
            gpus = []
    if len(gpus) < 2:
        return None
    idle = gpus[int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1")):]
    return idle[:2] if len(idle) >= 2 else gpus[-2:]


_CROSS_DEVICE_CHILD = r"""
import torch, triton, triton.language as tl
from pyjuice.utils.kernel_launcher import FastJITFunction3x


def _double_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask = mask) * 2.0, mask = mask)


ref, fast = triton.jit(_double_kernel), FastJITFunction3x(_double_kernel)
n = 1000


def outcome(kernel, on, current):
    with torch.cuda.device(current):
        x = torch.arange(n, dtype = torch.float32, device = f"cuda:{on}")
        y = torch.zeros(n, device = f"cuda:{on}")
        try:
            kernel[(triton.cdiv(n, 128),)](x, y, n, BLOCK = 128)
            torch.cuda.synchronize(on)
        except Exception as e:
            return "raises", type(e).__name__, "cannot be accessed" in str(e)
        return "runs", torch.equal(y.cpu(), x.cpu() * 2)


for d in (0, 1):                       # the fast launcher's entries for either device, from its own tensors
    for kernel in (ref, fast, fast):
        assert outcome(kernel, d, d) == ("runs", True), d
for on, current in ((1, 0), (0, 1)):   # the other device's tensors: a cached signature, launched as the stock one
    want = outcome(ref, on, current)
    got = outcome(fast, on, current)
    assert got == want, (on, current, got, want)
    print("tensors on", on, "current", current, "->", want)
print("CHILD_OK")
"""


@pytest.mark.skipif(not (torch.cuda.is_available() and int(triton.__version__.split(".")[0]) >= 3),
                    reason="FastJITFunction3x targets triton >= 3 on CUDA")
@pytest.mark.skipif(_two_gpus() is None, reason = "requires >= 2 GPUs")
def test_fast_jit3x_cross_device_launches_as_the_stock_one(tmp_path):
    """
    REGRESSION. A tensor on a GPU other than the current one keeps going to Triton's launcher as a tensor,
    whose driver check refuses it when that GPU's memory is not mapped in the current context (the error
    tests/queries/sample/sample_scope_plan_test.py's cross-device move once hit): handed over as an address
    it would reach the kernel unchecked. In a CHILD with two GPUs visible: each device's launch from its
    own tensors, then a cached signature launched with the other device's tensors, which must end as the
    stock launch's does -- refused, or run alike where the peer's memory is mapped.
    """
    gpus = _two_gpus()
    script = tmp_path / "cross_device_child.py"              # (a file: Triton reads a kernel's source)
    script.write_text(_CROSS_DEVICE_CHILD)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
    env.pop("PYJUICE_TEST_GPU_POOL", None)
    proc = subprocess.run([sys.executable, str(script)], capture_output = True, text = True, timeout = 900, env = env)
    assert proc.returncode == 0 and "CHILD_OK" in proc.stdout, (
        f"the cross-device launches differ from the stock ones on GPUs {gpus} (exit {proc.returncode})\n"
        f"--- child stdout ---\n{proc.stdout}\n--- child stderr ---\n{proc.stderr}")


if __name__ == "__main__":
    test_fast_jit3x_matches_reference_no_silent_miscache()
    test_fast_jit3x_binders_build_the_generic_signature()
    test_fast_jit3x_runs_with_addresses_and_rejects_cpu_tensors()
    print("ok")

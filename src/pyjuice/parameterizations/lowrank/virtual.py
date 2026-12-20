"""
`LowRank`' "sum_exp" form on a VIRTUAL BATCH: the plain sum-layer kernels do the work.

The mixture scale `g_b[i, j] = sum_r exp(A_b[i, r]) exp(B_b[r, j])` is, per rank, a rescaling of the children by
`exp(B_b[r, :])` followed by a plain sum node, so each (sample, rank) pair becomes a column of a virtual batch for the
node's unnormalized value, and the layer's own forward and backward run on it as they stand: the shared parameters are
read once for all the columns, every kernel, tuning and launch plan of the plain layer applies, and the pass stays in
the regime where its cost barely depends on the batch (MEASURED, a tied HMM of 1024 latents and 31 layers, forward /
backward: batch 16 0.64 / 1.20 ms, 128 0.53 / 1.23, 256 0.60 / 1.63). What is specific to the parameterization is
elementwise and lives in `kernels/c/lowrank_mixture.cu`, whose header has the formulas.

The node's normalizer reads no child values and tied copies share the parameters: it is not run through the plain kernels
at all. For a node vector and every tied copy of it the pass was given, before the first of them runs, each rank's
normalizer is ONE matrix product over the rows `(copy, sample, rank)` (`_normalizers`).

The virtual buffers are `K` times as wide as the circuit's and scratch, rewritten by each layer's pass. The element ones
are as tall as the circuit's (whose element rows every product layer reuses: one layer's worth); the NODE ones are one
layer's -- a few dummy rows, then the layer's nodes --, the plain kernels run on the layer's TWIN (`_twin`): a plain
`SumLayer` of its compiled tables, the node rows shifted to match, its caches its own. What a layer's backward needs of
its forward -- `log Z` and each rank's share of the two sums -- is kept per node vector, on the layer.

The backward's normalizer half reads no child values and tied copies share the parameters: it is not run through
the plain kernels at all. For a node vector and every tied copy of it in the pass, at the pass's end, it is TWO MATRIX
PRODUCTS over the rows `(copy, sample, rank)` (`kernels/c/lowrank_mixture.cu`'s header has them): `W = U^T V`, the
denominator statistic of all the copies at once, and `U theta`, whose product with `V` is the normalizer half's part
of the factors' gradients -- cuBLAS, bf16 operands with fp32 accumulation under the default precision where the
product is large, fp32 else or asked for. The data half's parameter flows are a third product where the layer's
product layer is fused in. (What a pass is: the staged tensors of one forward, on which the copies that went through
here are noted.)

Served: CUDA, the extension built, no child of the layer shared by two of its node vectors (each would want its own
rescaling of it), the virtual buffers within `VIRTUAL_BYTES_MOST`. Every other case keeps the torch passes of
`lowrank.py`, which are also what these are tested against.
"""

from __future__ import annotations

import itertools
import weakref
from typing import Optional

import torch

#: `False`: the torch passes always (the reference the virtual batch is tested against)
ENABLED = True
#: The most bytes the virtual buffers may take; a pass that would need more keeps the torch passes
VIRTUAL_BYTES_MOST = 4 << 30
#: The normalizer half's matrix products take bf16 operands (fp32 accumulation) from this many multiply-adds on, under
#: the default precision (the plain kernels' own rule for their operands: `TensorCircuit._COPY_MIN_WORK`)
GEMM_BF16_WORK = 1 << 28

_EXTERNAL_PARAMS_KWARG = "sum_external_params"
_EXTERNAL_PARAMS_GRAD_KWARG = "sum_external_params_grad"
#: `False`: a forward through the virtual batch keeps the plain path (`expand`, then the twin's forward) where the
#: fused stream forward would serve (`kernels/c/lowrank_stream.cu`, the virtual child values never stored: the `expand`
#: in the stream kernel's pre-pass -- rank <= 16, B K % 64 == 0, B % 16 == 0 -- or the layer one launch, the operand
#: formed in the GEMM -- rank 16, B % 4 == 0, the normalizers in bf16; a layer of one node vector, bf16 parameters)
FUSED_STREAM = True
#: `False`: a backward through the virtual batch keeps the plain path where the one-launch backward would serve
#: (`kernels/c/lowrank_stream.cu`'s `lr_om_bw_kernel`: the data half's element flows, dB's data half and, by the grid's
#: first CTAs, dA, one launch a layer; a layer of one node vector -- the product layer below handed to the backward (its
#: children's node flows written) or not (the element flows written; the layer's children's values kept for the
#: pass's end's parameter flows) --, rank 16, B % 4 == 0, bf16 parameters). MEASURED (HMM 1024 x 31, rank 16, backward
#: wall, plain -> one launch): B16 1.83 -> 1.55 ms, B64 4.13 -> 3.57, B256 15.09 -> 13.73
FUSED_STREAM_BK = True


_MODULE = None


def _module():
    """The extension, or None. (Kept: a `from ... import` is 1.7 us, and a pass asks about 60 times.)"""
    global _MODULE
    if _MODULE is None:
        from .kernels.c import get_lowrank_module
        _MODULE = get_lowrank_module()
    return _MODULE


def _columns(layer, node_mars: torch.Tensor) -> int:
    return node_mars.size(1) * layer.parameterization.rank


def _bytes(node_rows: int, element_mars: torch.Tensor, cols: int) -> int:
    """Every family of `_buffers` a layer's pass takes at once -- the forward's values (children's, nodes'), the
    backward's (flows, values, zeros) -- and the layer's own kept share differences (`_kept`): the node rows the
    layer's (`_twin`), the element rows the circuit's."""
    return 4 * cols * (4 * node_rows + 3 * element_mars.size(0))


def serves(desc, layer, node_mars: torch.Tensor, element_mars: torch.Tensor) -> bool:
    """Whether this layer's pass at this batch goes through the virtual batch (kept on the layer per what it reads: a
    layer's pass asks it every call)."""
    key = (ENABLED, VIRTUAL_BYTES_MOST, node_mars.is_cuda, node_mars.dtype, node_mars.size(1), element_mars.size(0))
    hit = layer.__dict__.get("_lrv_serves")
    if hit is not None and hit[0] == key:
        return hit[1]
    ok = ENABLED and desc.form == "sum_exp" and node_mars.is_cuda and node_mars.dtype == torch.float32 and \
        _module() is not None and _disjoint(desc, layer, node_mars.device) and \
        _bytes(_twin(layer)[0]._layer_nid_range[1], element_mars, _columns(layer, node_mars)) <= VIRTUAL_BYTES_MOST
    layer.__dict__["_lrv_serves"] = (key, ok)
    return ok


def note_compiled(layer) -> None:
    """`LowRank.compile`'s: which attributes of the layer, as compilation leaves it, are caches -- an empty container or
    None: the twin gets a fresh one -- and which are its compiled tables and settings, which the twin shares."""
    caches, compiled = dict(), []
    for k, v in layer.__dict__.items():
        if v is None or (isinstance(v, (dict, list, set)) and len(v) == 0):
            caches[k] = type(v)
        else:
            compiled.append(k)
    layer.__dict__["_lr_compiled"] = (tuple(compiled), caches)


def _twin(layer):
    """`(twin, shift)`: the layer's TWIN, on which the virtual batch runs the plain kernels -- a plain `SumLayer` with
    the layer's compiled tables and settings (shared), caches of its own (fresh: what the layer's would hold is derived
    from other node rows), and node ids `shift` rows lower: each id of the layer's own nodes, `nids` and `parids`
    alike; a dummy id, below the layer's rows, unchanged -- so the virtual node buffers hold the dummy rows `[0, nd)`,
    then the layer's nodes, a node's row there its row in the circuit's less `shift`. `nd` covers every dummy block the
    tables name, one block at least, a multiple of 32. Made when first asked for, on the tables' device; dropped with
    the layer's device caches (`LowRank.drop_device_caches`)."""
    hit = layer.__dict__.get("_lrv_twin")
    if hit is not None:
        return hit
    from pyjuice.layer.sum_layer import SumLayer
    import torch.nn as nn

    compiled, caches = layer.__dict__["_lr_compiled"]
    twin = SumLayer.__new__(SumLayer)
    own = twin.__dict__
    for k in compiled:
        if k in layer.__dict__:
            own[k] = layer.__dict__[k]
    for k, kind in caches.items():
        own[k] = kind()

    lo, hi = layer._layer_nid_range
    nids, parids = list(layer.partitioned_nids), list(layer.partitioned_parids)
    if not all(bool(((t >= lo) & (t < hi)).all()) for t in nids) or not all(bool((t < hi).all()) for t in parids):
        raise RuntimeError("LowRank: a sum layer's tables name nodes past its own rows.")
    extent = max((int(t[t < lo].max()) + layer.block_size for t in parids if bool((t < lo).any())), default = 0)
    nd = -(-max(32, layer.block_size, extent) // 32) * 32
    shift = lo - nd
    lists = type(layer.partitioned_nids)
    shifted = lambda ts, dummies: lists([nn.Parameter((torch.where(t >= lo, t - shift, t) if dummies else t - shift)
                                                      .contiguous(), requires_grad = False) for t in ts])
    modules = type(layer._modules)(layer._modules)
    modules["partitioned_nids"], modules["partitioned_parids"] = shifted(nids, False), shifted(parids, True)
    own["_modules"] = modules
    own["_layer_nid_range"] = (lo - shift, hi - shift)
    hit = layer.__dict__["_lrv_twin"] = (twin, shift)
    return hit


def _disjoint(desc, layer, device) -> bool:
    """Whether no child of the layer is shared by two of its node vectors: one would need two rescalings in one row
    of the virtual buffer."""
    ok = layer.__dict__.get("_lrv_disjoint")
    if ok is None:
        rows = torch.cat([desc._geometry(layer, info, device)["kids"] for info in layer.external_node_infos])
        ok = layer.__dict__["_lrv_disjoint"] = bool(torch.unique(rows).numel() == rows.numel())
    return ok


# The families of virtual buffers: name -> (rows of nodes (True) or elements, columns in units of a half)
_FAMILIES = {
    # (the forward's node values, each rank's log S: read by the collapse alone, in the launch after; what the
    # backward takes of them is the layer's own, `_kept`)
    "fw": dict(vem = (False, 1), vnm = (True, 1)),
    "bw": dict(vnf_d = (True, 1), vem_d = (False, 1), vef_d = (False, 1), zero = (True, 1)),
}


def _buffers(node_mars: torch.Tensor, element_mars: torch.Tensor, cols: int, family: str,
             node_rows: Optional[tuple] = None) -> dict:
    """The virtual buffers beside `node_mars` for `cols` columns a half, of one family (allocated when first asked
    for): the element ones as tall as `element_mars`, one set per (family, columns) -- the layer below writes the next
    layer's (`_link`) --, the node ones for a layer's twin's rows (`_twin`: `node_rows` its `_layer_nid_range`, the
    dummy rows before it; None: the element ones only), one set per (family, columns, rows): the layers whose dummy rows
    and nodes lie alike take turns, none writing another's dummy rows. One dict a key, the element ones in it the
    same tensors whatever the rows (one lookup a call: the pass is host-bound at small shapes). Kept ON that tensor:
    a circuit's rows are its own -- which are dummies, which a layer's --, and it makes another buffer when its batch
    changes, these gone with the old one."""
    store = node_mars.__dict__.get("_lowrank_virtual")
    if store is None:
        store = node_mars.__dict__["_lowrank_virtual"] = dict()
    key = (family, cols, node_rows)
    made = store.get(key)
    if made is None:
        # Filled once, as the circuit fills its own: the plain kernels pad a ragged row's edges with DUMMY rows -- the
        # first elements, of value 0 (-inf), the first nodes, of flow 0 -- which nothing here ever writes. (Node
        # values: 0, which the backward's stand-ins are throughout.)
        made, dev = dict(), node_mars.device
        if node_rows is not None:
            made.update(_buffers(node_mars, element_mars, cols, family))
        for name, (of_nodes, width) in _FAMILIES[family].items():
            if of_nodes != (node_rows is not None):
                continue
            shape = (node_rows[1] if of_nodes else element_mars.size(0), width * cols)
            zero = name == "zero"
            made[name] = torch.zeros(shape, device = dev) if zero else torch.full(shape, -float("inf"), device = dev)
        store[key] = made
    return made


def _lz(layer, info, batch: int, device) -> torch.Tensor:
    """`log Z [M, B]` of one node vector -- batch innermost, as the factors are stored: written by its forward, read
    by its backward."""
    states = layer.__dict__.setdefault("_lrv_state", {})
    key = id(info.ns)
    hit = states.get(key)
    if hit is None or hit.size(1) != batch or hit.device != device:
        hit = states[key] = torch.empty(info.ns.num_nodes, batch, device = device)
    return hit


def _kept(layer, twin, cols: int, device) -> torch.Tensor:
    """What the layer's backward takes of its forward, `kd [twin rows, cols]`: each rank's share of S less its share
    of Z, `D_r = exp(A_r) S_r / S - exp(A_r) Z_r / Z` (the twin's row of a node, column `b K + r`; 0 where the node has
    no mass), dLL / dA_r = f D_r -- written by the forward's collapse (the one-launch form's epilogue), read by dA
    alone: neither the forward's log S_r, A nor the normalizers' product again. Its dummy rows hold 0 and are never
    written. Made when first asked for, per (columns, device); dropped with the layer's device caches."""
    hit = layer.__dict__.get("_lrv_kd")
    rows = twin._layer_nid_range[1]
    if hit is None or hit.shape != (rows, cols) or hit.device != device:
        hit = layer.__dict__["_lrv_kd"] = torch.zeros(rows, cols, device = device)
    return hit


def _pass(kwargs) -> dict:
    """What is kept of a PASS: `ran`, the node vectors whose forward went through here; of its backward `done`, the
    ones whose backward has, and `norm`, per source of tied copies, what the normalizer half needs of each copy that
    ran (its layer, node vector, factors, kept `log Z`, gradient buffers, the product group fused in, whether its
    backward took dB's normalizer half off already). Kept on the staged tensors of the forward,
    which every layer of the pass and of its backward is handed. A layer's forward may run more than once on them --
    the circuit times its fused forward on the live pass (`TensorCircuit._stream_fusion_groups`) -- so `ran` is a set
    that only grows."""
    staged = kwargs[_EXTERNAL_PARAMS_KWARG]
    st = staged.__dict__.get("_lowrank_pass")
    if st is None:
        st = staged.__dict__["_lowrank_pass"] = dict(ran = dict(), done = set(), norm = dict())
    return st


def _forward_ran(st, ns) -> bool:
    """Whether the pass `st` made what the one-launch backward reads of `ns` (`_normalizers`' `z`): its forward ran with the
    pass's staged tensors. A decoder session's may have run before the session staged others' new ones, what else it kept of
    `ns` still current."""
    z = st.get("z", {}).get(_source(ns))
    return z is not None and ns in z["row"]


def _source(ns):
    """A node's source of tied copies (`CircuitNodes.get_source_ns`), itself where untied: one attribute read (asked a
    few times a layer's pass)."""
    src = ns._source_node
    return ns if src is None else src


def _transposes(pairs, inverse: bool = False) -> None:
    """`dst = src` with the batch axis moved: `[B, ...]` (any batch stride, the rest contiguous) into a contiguous
    `[..., B]` -- or back (`inverse`: `src [..., B]` contiguous into `dst [B, ...]`) --, every pair in one launch of the
    staging's batched transpose where the extension built (a strided copy else)."""
    from pyjuice.parameterizations.kernels.c import get_module
    mod = get_module()
    batched = getattr(mod, "staging_transpose_batched", None) if mod is not None else None
    rows, max_b, max_n = [], 0, 0
    for dst, src in pairs:
        caller = dst if inverse else src
        b, n, sb = caller.size(0), caller[0].numel(), caller.stride(0)
        if batched is None or max(sb, n, b) >= 1 << 31 or dst.dtype != src.dtype:   # (fp16 factors: converted)
            if inverse:
                dst.copy_(src.permute(src.dim() - 1, *range(src.dim() - 1)))
            else:
                dst.copy_(src.permute(*range(1, src.dim()), 0))
            continue
        if inverse:                                     # (the kernel's B: the n rows of src, N: the b columns)
            rows += (src.data_ptr(), dst.data_ptr(), n | b << 32, b | sb << 32)
            max_b, max_n = max(max_b, n), max(max_n, b)
        else:
            rows += (src.data_ptr(), dst.data_ptr(), b | n << 32, sb | b << 32)
            max_b, max_n = max(max_b, b), max(max_n, n)
    if rows:
        batched(rows, max_b, max_n)


def _om_a(a: torch.Tensor) -> torch.Tensor:
    """The one-launch forms' A `[B, M, K]` (fp32 or fp16) in place: as the storage holds it where its runs are 16-byte
    aligned (its base and its batch stride), else a contiguous copy."""
    st = a.stride()
    if st[2] == 1 and st[1] == a.size(2) and st[0] % (16 // a.element_size()) == 0 and a.data_ptr() % 16 == 0:
        return a                                                        # (a sample's [M, K] block contiguous)
    return a.contiguous()


def _one_type(ts) -> list:
    """A source's copies' factors for the kernels that take every copy in a launch (`lowrank_z_operand_in_place`,
    `lowrank_a_operand_in_place`: one type a launch): as they are where they are of one type, else the fp16 ones as
    float32 copies."""
    if len({t.dtype for t in ts}) <= 1:
        return list(ts)
    return [t if t.dtype == torch.float32 else t.float() for t in ts]


def _v_rows_ok(fbs, N: int) -> bool:
    """Whether `lowrank_v_rows` (the side CTAs' code) takes these factors as they lie: float32, or float16 of an even
    count of children in 16-byte aligned sample blocks (its bulk copies)."""
    return all(f.dtype == torch.float32 or (N % 2 == 0 and f.stride(0) % 8 == 0 and f.data_ptr() % 16 == 0)
               for f in fbs)


def _inner(kwargs, tensors, every: bool = False) -> tuple:
    """The batch-innermost copies `(A [M, K, B], B [K, N, B])` of a node vector's factors, which the storage holds as
    the caller gives them (`(A [B, M, K], B [B, K, N])`, read in place by the forward: any batch stride): what this
    module's kernels other than the one-launch forms and the operands read. Made when first asked for in the pass, in
    one launch of the batched transpose -- the node vector's own, or (`every`: the forward's plain path, whose pass's
    layers mostly take that path alike) every "sum_exp" node vector's of the pass not made yet: a pass of the one-launch
    forms copies none or few --, kept in the pass's state, by tensor."""
    made = _pass(kwargs).setdefault("inner", dict())
    want = [tensors]
    if every:
        want += [t for ns, t in kwargs[_EXTERNAL_PARAMS_KWARG].items()
                 if getattr(ns.parameterization, "form", None) == "sum_exp"]
    pairs = []
    for ts in want:
        for t in ts:
            if id(t) not in made:
                made[id(t)] = (t, torch.empty(tuple(t.shape[1:]) + (t.size(0),), device = t.device))
                pairs.append((made[id(t)][1], t))
    if pairs:
        _transposes(pairs)
    return tuple(made[id(t)][1] for t in tensors)


def _inner_grads(kwargs, grads) -> Optional[tuple]:
    """Batch-innermost scratch `(dA [M, K, B], dB [K, N, B])` for a node vector's gradient buffers (the storage's
    `(dA [B, M, K], dB [B, K, N])`), what this module's kernels add into: zeroed when first asked for in the pass's
    backward -- one a buffer region, so the copies of a tied node share theirs -- and added into the buffers by
    `_flush_grads` at the pass's end."""
    if grads is None:
        return None
    made = _pass(kwargs).setdefault("inner_grads", dict())
    out = []
    for g in grads:
        key = (g.data_ptr(), tuple(g.shape))
        hit = made.get(key)
        if hit is None:
            hit = made[key] = (g, torch.zeros(tuple(g.shape[1:]) + (g.size(0),), device = g.device))
        out.append(hit[1])
    return tuple(out)


def _flush_grads(st) -> None:
    """The pass's gradient scratch (`_inner_grads`) added into the buffers, in the storage's layout, and dropped."""
    made = st.pop("inner_grads", None)
    if not made:
        return
    temps = [(torch.empty_like(g), s) for g, s in made.values()]
    _transposes(temps, inverse = True)
    for (g, _), (t, _) in zip(made.values(), temps):
        g.add_(t)


def _dtype(precision, work: int):
    """The operands of the pass's matrix products: bf16 (fp32 accumulation) under the default precision where the work
    is `GEMM_BF16_WORK` or more, fp32 else."""
    return torch.bfloat16 if precision != "fp32" and work >= GEMM_BF16_WORK else torch.float32


def _product(a, b, dtype):
    return torch.mm(a, b, out_dtype = torch.float32) if dtype is torch.bfloat16 else torch.mm(a, b)


#: The pass's end's two products (F+ = Ud Vd^T, W = Un Vt^T: [M, Kt] x [Kt, N], Kt every copy's (sample, rank) rows --
#: a small output over a long K) in bf16: torch.mm, or in ROUNDS of a batch-8 torch.bmm over 8 R chunks of K (views,
#: each round's 8 summed in fp32) -- the tuner's choice a shape (`_product_nt`), R >= 2: chains of Kt / 16 terms or
#: fewer, no longer than torch.mm's (MEASURED: its error that of chains of Kt / 16; a chain's error grows with its
#: length). MEASURED (croissant, M = N = 1024, Kt = 31 B 16, ms a product, torch.mm / 2 rounds / 4 rounds; the largest
#: relative error against chains of Kt / 128 summed in float64): B256 0.730 / 0.804 / 0.859; B512 1.390 / 1.521 /
#: 1.592; B1024 3.208 / 2.931 / 2.989 (1.7e-4 / 1.7e-4 / 7.8e-5); B2048 8.018 / 5.660 / 5.832 (3.6e-4 / 3.7e-4 /
#: 1.8e-4); B4096 20.23 / 14.69 / 14.49 (7.3e-4 / 7.6e-4 / 3.7e-4). (One batch of 8 R: slower past R = 1 -- cuBLAS's
#: choice for the batch-8 shape is the fast one --; one round, R = 1: chains of Kt / 8, twice torch.mm's error.)
#: None: the tuner's choice; else the rounds forced (0: torch.mm), where they serve.
PRODUCT_ROUNDS = None
#: The rounds' partial products' memory at most (8 of [M, N] in fp32 a round)
PRODUCT_ROUNDS_BYTES = 1 << 30
#: A product's FLOPs below which torch.mm is taken untried (the rounds lose there: MEASURED above, B512 and below)
PRODUCT_ROUNDS_WORK = 1e12


def _product_nt(a, b):
    """`a b^T` in fp32 from bf16 `a` [M, Kt], `b` [N, Kt]: torch.mm, or rounds of a batch-8 torch.bmm (`PRODUCT_ROUNDS`)."""
    from pyjuice.layer.kernels import autotune
    M, Kt, N = a.size(0), a.size(1), b.size(0)
    serve = a.is_contiguous() and b.is_contiguous() and b.size(1) == Kt and 8 * M * N * 4 <= PRODUCT_ROUNDS_BYTES
    tried = serve and 2.0 * M * N * Kt >= PRODUCT_ROUNDS_WORK
    rounds = [r for r in (2, 4) if serve and Kt % (8 * r) == 0 and Kt // (8 * r) >= 16]

    def run(r):
        if r == 0:
            return torch.mm(a, b.t(), out_dtype = torch.float32)
        Kc = Kt // (8 * r)
        av, bv = a.view(M, 8 * r, Kc).permute(1, 0, 2), b.view(N, 8 * r, Kc).permute(1, 2, 0)
        out = torch.bmm(av[:8], bv[:8], out_dtype = torch.float32).sum(0)
        for q in range(1, r):
            out += torch.bmm(av[8 * q:8 * q + 8], bv[8 * q:8 * q + 8], out_dtype = torch.float32).sum(0)
        return out

    if PRODUCT_ROUNDS is not None:
        return run(PRODUCT_ROUNDS if PRODUCT_ROUNDS in rounds else 0)
    if not rounds or not tried:
        return run(0)
    # (a tie keeps torch.mm: the margin a few percent -- one product's time is milliseconds, its noise well under that)
    return run(autotune.pick(("lowrank_pass_end_product", M, N, Kt), [0] + rounds, run, margin = 1.03))


def fuses(desc, layer, children) -> bool:
    """Whether a forward of this layer through the virtual batch takes the product group below fused into its
    `expand` (`children`: the group's `(table, first_row)`): products of two children, as the fused kernels of the
    plain layer take them. (Asked by the circuit's decision, without the pass's buffers: a pass that turns out too
    large for the virtual buffers forms the products' values itself, `LowRank.forward_layer`.)"""
    table = children[0]
    if not ENABLED or desc.form != "sum_exp" or not table.is_cuda or table.size(1) != 2 or _module() is None:
        return False
    return _disjoint(desc, layer, table.device)


def fuses_bk() -> bool:
    """Whether a backward through the virtual batch takes the product group below fused in: its `backward_pre` reads
    each product's value from its two children, its `collapse_bw` writes the product's flow as theirs. (For a layer
    whose forward went through here: the extension is built, no child is shared.)"""
    return ENABLED and _module() is not None


#: How many forwards a layer handed the product group below looks for the layer under it (`_link`) before it stops
LINK_TRIES = 64
#: How many times a layer's virtual child values may be written by the layer below for nothing -- another layer
#: wrote the buffer in between -- before that stops
WASTED_MOST = 2


def _link(desc, layer, ran, stream_children, device) -> None:
    """A layer handed the product group below (`stream_children`) looks for the layer whose nodes are its products'
    children: that layer's `collapse` can then write this layer's virtual child values in the same launch
    (`lowrank_collapse_expand`), every pass after. The layer is the one holding the highest child row, among those
    that went through the virtual batch on this circuit's buffers (`ran`); every other child then lies below that
    layer's rows -- computed before it runs, rows being handed out in the order the layers run in. A node vector of
    this layer is PAIRED with the one of that layer holding all of its children that layer has (its launch reads
    those from its own collapse, nothing another launch of that layer writes); one without such a pair gets its
    `expand` after that layer's collapses. Kept on the layer below (`_lrv_link`); looked for until found, `LINK_TRIES`
    forwards at most (the buffers may be new ones, on which that layer has not run yet)."""
    table, first = stream_children
    want = layer.__dict__.get("_lrv_want")
    if want is None or want["table"] is not table:
        kids = []
        for info in layer.external_node_infos:
            rows = desc._geometry(layer, info, device)["rows"]
            kids.append(torch.unique(table[rows[rows >= 0] - first].long()))
        want = layer.__dict__["_lrv_want"] = dict(
            table = table, kids = kids, tries = LINK_TRIES,
            top = max((int(k.max()) for k in kids if k.numel() > 0), default = -1))
    if want["tries"] <= 0:
        return
    top = want["top"]
    below = next((other for other in ran.values()
                  if other is not layer and other._layer_nid_range[0] <= top < other._layer_nid_range[1]), None)
    if below is None:
        want["tries"] -= 1
        return
    want["tries"], kids, want["kids"] = 0, want["kids"], None
    if below.__dict__.get("_lrv_link") is not None:                    # (taken: one layer above a layer)
        return
    lo = below._layer_nid_range[0]
    pairs, rest = dict(), []
    for at, k in enumerate(kids):
        inside = k[k >= lo]
        mine = None if inside.numel() == 0 else next(
            (info for info in below.external_node_infos
             if info.nid_start <= int(inside.min()) and int(inside.max()) < info.nid_end), None)
        if mine is None or mine.nid_start in pairs:
            rest.append(at)
        else:
            pairs[mine.nid_start] = at
    below.__dict__["_lrv_link"] = dict(above = weakref.ref(layer), table = table, first = first, pairs = pairs,
                                       rest = rest)


def _v_rows(mod, fbs, N, K, batch, dtype, dev, in_place: bool = False) -> tuple:
    """`(V^T [N, rows], each row's shift)`: `exp(B - shift)`, the rows `(copy, sample, rank)` -- a sample's ranks adjacent,
    as in the virtual batch's columns --, the shift the row's largest `B`. `in_place`: `fbs` as the caller gives them
    (`B [B, K, N]`, read in place), else batch-innermost (`B [K, N, B]`)."""
    rows = len(fbs) * batch * K
    Vt = torch.empty(N, rows, dtype = dtype, device = dev)
    shift = torch.empty(rows, device = dev)
    (mod.lowrank_z_operand_in_place if in_place else mod.lowrank_z_operand)(Vt, shift, fbs, batch, K)
    return Vt, shift


def _v_chunks(mod, fbs, N, K, batch, dtype, dev, in_place, G) -> tuple:
    """`_v_rows` in chunks of G copies: `([V^T of chunk c's copies [N, their rows]], every row's shift)` (one chunk:
    `_v_rows`' own)."""
    if G >= len(fbs):
        Vt, shift = _v_rows(mod, fbs, N, K, batch, dtype, dev, in_place)
        return [Vt], shift
    cols = batch * K
    shift = torch.empty(len(fbs) * cols, device = dev)
    Vc = []
    for q0 in range(0, len(fbs), G):
        f = fbs[q0:q0 + G]
        Vc.append(torch.empty(N, len(f) * cols, dtype = dtype, device = dev))
        (mod.lowrank_z_operand_in_place if in_place else mod.lowrank_z_operand)(
            Vc[-1], shift[q0 * cols:(q0 + len(f)) * cols], f, batch, K)
    return Vc, shift


def _vchunk(z, row) -> tuple:
    """`(V's chunk holding row `row` -- a copy's first --, the chunk's rows' shifts, the row in the chunk)` (the chunks'
    views of the shifts made once a pass: a slice is ~1 us of host time, a layer's forward takes two)"""
    g = z["vg"] * z["cols"]
    c, r = divmod(row, g)
    shc = z.get("shc")
    if shc is None:
        shc = z["shc"] = [z["shift"][q * g:q * g + V.size(1)] for q, V in enumerate(z["Vc"])]
    return z["Vc"][c], shc[c], r


def _uchunk(z, ua, row) -> tuple:
    """`(the A operand's chunk holding row `row`, its copies' `am`, the row in the chunk)` (`ua`: `_ua_buffers`'; the
    chunks' views of `am` made once a pass)"""
    c, r = divmod(row, z["vg"] * z["cols"])
    amc = z.get("amc")
    if amc is None or amc[0] is not ua[1]:
        G = z["vg"]
        amc = z["amc"] = (ua[1], [ua[1][q * G:q * G + U.size(1) // z["cols"]] for q, U in enumerate(ua[0])])
    return ua[0][c], amc[1][c], r


def _whole(chunks):
    """A chunked operand as one tensor [rows of every copy] (one chunk: itself; else a copy -- the paths that take every
    copy's rows at once but the fused pass's end)"""
    return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim = 1)


def _normalizers(desc, layer, info, st, kwargs, params, batch, dev) -> dict:
    """What a pass keeps of a node vector's source, made when the first of its copies runs. For every tied copy the pass
    was given, each rank's normalizer is a matrix product `theta @ exp(B - shift)` over the rows `(copy, sample, rank)`,
    `zt` -- its readers take the log and the row's shift back (`log Z_r = log zt + shift`: no pass of its own) --, the
    plain kernels then never seeing the normalizer half; `row`: each copy's first row. A copy's rows of `zt` are made
    as its layer's collapse needs them (`zt_done`: the copies whose rows are made, or not needed -- the one-launch
    forward forms its normalizers beside its own product, `lowrank_forward_om`, and keeps none), by `_zt_rows` -- ONE
    product for every copy where none has its rows yet, else the copy's own; `zt` itself made then (a pass whose layers
    all take the one-launch form makes none). The product's operands are the backward's too: `V`, `shift` and `theta`,
    and `fb`, the factors. `theta` dense in the product's dtype: at
    bf16, from the circuit's bf16 copy where the forward was handed it (`op_params`, the layer marked for it: its
    source's range copied in this forward); else from the parameters, by one strided copy that converts."""
    source = _source(info.ns)
    zs = st.setdefault("z", dict())
    hit = zs.get(source)
    if hit is None or info.ns not in hit["row"]:
        K, mod, geo = desc.rank, _module(), desc._geometry(layer, info, dev)
        # (the factors read in place where the operands' kernels serve the rank: the copies' as the caller gave them)
        ip = mod.lowrank_in_place_rank(K)
        mine = [(c, t if ip else _inner(kwargs, t)) for c, t in kwargs[_EXTERNAL_PARAMS_KWARG].items()
                if _source(c) is source]
        copies = [(c, t[1]) for c, t in mine]
        fbs = _one_type([fb for _, fb in copies])
        dtype = _dtype(kwargs.get("precision", "auto"), len(copies) * batch * K * geo["M"] * geo["N"])
        # (`flow_precision = "fp8"`: V's twin besides gives each (child, copy, sample)'s largest V over the ranks, what
        # the pass's end's e4m3 operands take their rows' scales from -- `gv`; V the same bits)
        gv, pipe, order = None, False, None
        # (the chunks' copies: CHUNK_COLS' worth, the bf16 operands read in place; else every copy one chunk)
        G = max(1, min(len(fbs), CHUNK_COLS // (batch * K))) if ip and dtype is torch.bfloat16 else len(fbs)
        if ip and dtype is torch.bfloat16 and getattr(desc, "flow_precision", "bf16") == "fp8" and \
                _fp8_module() is not None:
            rows = len(fbs) * batch * K
            Vt = torch.empty(geo["N"], rows, dtype = dtype, device = dev)
            shift = torch.empty(rows, device = dev)
            gv = torch.empty(geo["N"], rows // K, device = dev)
            _fp8_module().lowrank_z_operand_in_place_g(Vt, shift, gv, [f.float() for f in fbs], batch, K)
            Vc, G = [Vt], len(fbs)                       # (the e4m3 pass's end's operands: one chunk)
        else:
            # (pipelined: the copies' rows formed as they come, where an earlier pass left the order it visited every
            # one of these copies in; else every copy's now)
            order = source.__dict__.get("_lr_vorder")
            smod = _stream_module() if PIPELINED_V else None
            pipe = smod is not None and ip and dtype is torch.bfloat16 and order is not None and \
                len(order) == len(copies) and set(order) == {c for c, _ in copies} and \
                bool(smod.om_v_serves(geo["N"], K)) and (K == 16 or OMK_V) and _v_rows_ok(fbs, geo["N"])
            if pipe:
                Vc = [torch.empty(geo["N"], len(fbs[q0:q0 + G]) * batch * K, dtype = dtype, device = dev)
                      for q0 in range(0, len(fbs), G)]
                shift = torch.empty(len(fbs) * batch * K, device = dev)
            else:
                Vc, shift = _v_chunks(mod, fbs, geo["N"], K, batch, dtype, dev, ip, G)
        op = kwargs.get("op_params")
        theta = desc._dense_params(geo, op if op is not None and dtype is torch.bfloat16 else params, dtype)
        hit = zs[source] = dict(zt = None, zt_done = set(), row = {c: at * batch * K for at, (c, _) in enumerate(copies)},
                                Vc = Vc, vg = G, shift = shift, dtype = dtype, fb = fbs, theta = theta,
                                cols = batch * K,
                                fa = _one_type([t[0] for _, t in mine]), in_place = ip, gv = gv,
                                v_ready = set() if pipe else None, v_order = list(order) if pipe else None,
                                v_seen = dict())
    # (the copies' visit order, kept on the source once a pass visited every copy: the next pass's pipelined V)
    seen = hit["v_seen"]
    if info.ns not in seen:
        seen[info.ns] = None
        if len(seen) == len(hit["row"]):
            source.__dict__["_lr_vorder"] = list(seen)
    _v_ensure(hit, (info.ns,))
    return hit


def _v_ensure(z, copies) -> None:
    """The copies' rows of V (and their shifts) formed where the pass forms them a copy at a time (`PIPELINED_V`) and
    nothing formed them yet: one launch a copy (`lowrank_v_rows`)."""
    ready = z.get("v_ready")
    if ready is None:
        return
    for ns in copies:
        if ns not in ready:
            at = z["row"][ns]
            V, sh, r = _vchunk(z, at)
            _stream_module().lowrank_v_rows(V, sh, z["fb"][at // z["cols"]], r)
            ready.add(ns)


def _zt_rows(z, ns, every: bool = True) -> None:
    """The copy `ns`'s rows of the normalizers' product `zt` (`_normalizers`), made where they are not yet: the product of
    every copy at once while no copy has its rows (`every`: allowed), else the copy's own."""
    if ns in z["zt_done"]:
        return
    _v_ensure(z, z["row"] if every and not z["zt_done"] else (ns,))
    if z["zt"] is None:
        z["zt"] = torch.empty(z["theta"].size(0), len(z["row"]) * z["cols"], device = z["theta"].device)
    if every and not z["zt_done"]:
        g = z["vg"] * z["cols"]
        for c, V in enumerate(z["Vc"]):
            z["zt"][:, c * g:c * g + V.size(1)] = _product(z["theta"], V, z["dtype"])
        z["zt_done"].update(z["row"])
        return
    a, b = z["row"][ns], z["row"][ns] + z["cols"]
    V, _, r = _vchunk(z, a)
    z["zt"][:, a:b] = _product(z["theta"], V[:, r:r + z["cols"]], z["dtype"])
    z["zt_done"].add(ns)


def _above(layer, kwargs, node_mars, element_mars):
    """`(the layer above, its node vectors' tensors, its forward buffers)` where this layer's collapse takes that
    layer's `expand` along in this pass (`_link`): that layer goes through the virtual batch at this batch too, on
    tensors the circuit staged for all of its node vectors. Else None."""
    link = layer.__dict__.get("_lrv_link")
    if link is None:
        return None
    from pyjuice.layer.parameterized_sum_layer import StagedExternalParams
    above, staged = link["above"](), kwargs[_EXTERNAL_PARAMS_KWARG]
    if above is None or not isinstance(staged, StagedExternalParams) or link["table"].device != node_mars.device \
            or above.__dict__.get("_lrv_wasted", 0) >= WASTED_MOST \
            or not serves(above.parameterization, above, node_mars, element_mars):
        return None
    tensors = [staged.get(info.ns) for info in above.external_node_infos]
    if any(t is None for t in tensors):
        return None
    tensors = [_inner(kwargs, t, every = True) for t in tensors]
    return above, tensors, _buffers(node_mars, element_mars, _columns(above, node_mars), "fw")


_STREAM = "unset"
_AUTOTUNE = None


def _autotune():
    """`pyjuice.layer.kernels.autotune` (imported when first asked for: an import statement costs ~0.5 us a call)"""
    global _AUTOTUNE
    if _AUTOTUNE is None:
        from pyjuice.layer.kernels import autotune
        _AUTOTUNE = autotune
    return _AUTOTUNE
#: The most split ranges a row of the fused stream forward's GEMM takes (`lowrank_stream.cu`'s MAX_SPLIT)
_STREAM_MAX_SPLIT = 12
#: The pass's end forms its products' bf16 operands from the exponentials the pass keeps (`lowrank_kept_operands`:
#: the backward's `exp(A - shift)`, the forward's V), not from the factors (`lowrank_data_operands`'s shifts and
#: operands, `lowrank_u_operand`)
KEPT_OPERANDS = True
#: The pass's end's two products as split-K GEMMs forming their operands from the kept exponentials in their own stages
#: (`lowrank_pass_end_fused`: neither operand written), where they serve -- the kept bf16 operands, no copy owing its
#: dB's normalizer half to the pass's end, a sample's ranks whole 16-byte runs (the rank a power of 2, 8 or more;
#: batch x rank % 32), 64 copies at most
FUSED_PASS_END = True

#: The tuner's code of the one-launch form (`lowrank_forward_om`); the pre-pass chain's arms are config id * 16 + split
_OM_ARM = 4096
#: V's rows (the normalizers' operand, `exp(B - shift)` bf16) formed a copy at a time beside the one-launch forwards --
#: each forward's side CTAs form the next copy's (in the order an earlier pass visited them), the copy being visited
#: formed first where nothing formed it yet -- instead of every copy's by a launch of their own before the first
#: (`lowrank_v_rows`, the forward's `vnext`; the same bits). `False`: every copy upfront.
PIPELINED_V = True
#: The pass's V operand and A operand of a source's copies (`_normalizers`, `_ua_buffers`) in chunks of whole copies,
#: at most this many columns a chunk -- as many copies as fit, every copy in one where they do: the layout as before.
#: MEASURED (toast, HMM L 1024 x 31 layers, rank 64, B1024: 2M columns): the fused pass's end's GEMMs' cost a row grows
#: with the operands' row pitch past 2 MB -- 0.42-0.43 ms a copy a GEMM at 8-16 copies (<= 2 MB rows), 0.53 at 20, 0.72
#: at 31 (3.9 MB), 0.74 at 32 (a power of 2: not the pitch's alignment) --; the same copies' operands in two chunks of
#: their own: the GEMMs 44.3 -> 27.0 ms (rank 32 at B2048 the same). The bf16 operands read in place only (the
#: one-launch forms'); else one chunk.
CHUNK_COLS = 1 << 20
#: The fused pass's end's c_m (each copy's and sample's largest child value) from the one-launch forward's tile maxima
#: (`lowrank_forward_om`'s `cmo`: its converters' running max at each tile's end, the max over the tiles the same as
#: over the children an edge reaches) instead of a launch of its own (`pe_cmax_kernel`; the same bits).
FORWARD_CMAX = True
#: The one-launch forward at ranks 8, 32 and 64 (`lowrank_stream.cu`'s `lr_omk_kernel`: the rank-16 kernel's design,
#: a warp's n-blocks whole samples of the rank -- rank 64's sample over both column warps) where it serves
#: (`omk_serves`), a candidate beside the pre-pass chain's arms; off, those or the plain path there
OMK = True
#: The one-launch backward at ranks 8, 32 and 64 (`lowrank_stream.cu`'s `lr_omk_bw_kernel`: rank 16's `lr_om_bw_kernel` at
#: the tile's samples) where it serves (`omk_bw_serves`); off, the plain path there
OMK_BW = True
#: ... and its side CTAs forming the next copy's V rows, as rank 16's (`PIPELINED_V`); off, every copy's V upfront there
OMK_V = True


#: The one-launch forward's side CTAs' cost model where they form V in whole rounds (`_om_vctas`), us: a side CTA's
#: sample (its K x X factors in, V's rows out) and a tile (its k range of `children`). MEASURED (toast, HMM of 31
#: layers in blocks of 32, rank 16, B1024, the forward's wall time at forced counts): a sample 0.83 / 1.24 / 2.1 us at
#: 128 / 256 / 512 children, 15% more charged for the tiles' traffic beside it; a tile ~9 us + 1 us a 64 children
#: with V's CTAs beside.
OM_V_SAMPLE_US, OM_V_RANK_CHILD_US, OM_V_BESIDE, OM_V_SLACK = 0.35, 0.000225, 1.15, 1.05
OM_TILE_US, OM_TILE_CHILD_US = 9.0, 1.0 / 64

_OM_VCTAS = dict()


def _sms(dev) -> int:
    """The device's SM count (kept: asked for every layer of a pass)."""
    n = _OM_VCTAS.get(("sms", dev))
    if n is None:
        n = _OM_VCTAS[("sms", dev)] = torch.cuda.get_device_properties(dev).multi_processor_count
    return n


def _om_vctas(B: int, K: int, X: int, tiles: int, children: int, dev) -> int:
    """The one-launch forward's side CTAs forming the next copy's V rows (`B` samples, rank `K`, `X` children; the
    launch's `tiles`, `children` a tile's k range), a quarter of the SMs at most, kept per shape.

    Where they form V in whole rounds (`lowrank_stream.cu`'s `om_v_rows_whole`: a sample's round of ranks fits twice
    in the shared memory -- `om_v_whole`), the count of the least time by the cost model above -- the tiles' rounds
    over the SMs the side CTAs leave, `ceil(tiles / (sms - n)) t_tile`, against the side CTAs' samples,
    `ceil(B / n) t_sample` --, the least count within 5% of it (OM_V_SLACK: rank 8's 1024 children at B1024 16 of
    them, 5.69 ms, not 1%'s 17, 5.74). MEASURED (toast, HMM of 31 layers in blocks of 32, the forward's wall ms, the
    rule below at the units -> this one with the whole rounds): rank 16 128 children B1024 1.51 -> 1.16, 256 B1024
    2.25 -> 1.98, 512 B1024 4.37 -> 3.83, 512 B256 1.84 -> 1.41; rank 32 128 B1024 2.45 -> 1.98, 256 B1024 4.15 ->
    3.91; rank 8 256 B1024 1.72 -> 1.35, 1024 B1024 5.67 -> 5.70; rank 64 256 B256 2.45 -> 2.06.

    Where they form it in 4-rank units (many children): 16 where the tiles take at most 12 rounds of the SMs, 20 past
    (the tiles long enough that more of V's work keeps up); 0, none -- the copy's rows by a launch of their own after
    the forward -- where the units (~0.05 of a tile's time a child: ~1.15 us for 1024 children against ~24 us) would
    take more than twice the tiles' rounds. MEASURED (croissant, HMM 1024 x 31 in blocks of 32, rank 16, step ms,
    every copy's V upfront -> 12 / 16 / 20 / 24 side CTAs): B64 2.569 -> 2.504 / 2.506 / 2.520 / 2.532, B256 7.990 ->
    8.024 / 7.507 / 8.141 / 8.166, B1024 27.69 -> 28.50 / 26.67 / 26.78 / 26.89, B2048 55.88 -> 58.23 / 54.49 / 53.83
    / 54.00 (toast, the forward's wall ms at B2048, 16 / 17 / 20 / 24: 19.2 / 19.1 / 18.55 / 18.7 -- the model above
    took 17 there).

    Not tuned: the tuner's runs (the same launch again and again, its data warm in L2) took 0 at B256 and B2048 (+2-3%
    there)."""
    sms = _sms(dev)
    key = (B, K, X, tiles, children, sms)
    hit = _OM_VCTAS.get(key)
    if hit is None:
        mod = _stream_module()
        if mod is not None and hasattr(mod, "om_v_whole") and bool(mod.om_v_whole(X, K)):
            t_samp = OM_V_BESIDE * (OM_V_SAMPLE_US + OM_V_RANK_CHILD_US * K * X)
            t_tile = OM_TILE_US + OM_TILE_CHILD_US * children
            ts = [(max(-(-tiles // (sms - n)) * t_tile, -(-B // n) * t_samp), n)
                  for n in range(1, max(1, sms // 4) + 1) if n < sms]
            best = min(t for t, _ in ts) if ts else 0.0
            hit = next((n for t, n in ts if t <= OM_V_SLACK * best), 0)
        else:
            nv = min(16 if tiles <= 12 * sms else 20, sms // 4)
            side = -(-(B * K // 4) // max(1, nv)) * X * 0.05
            hit = nv if nv > 0 and side <= 2 * -(-tiles // max(1, sms - nv)) * children else 0
        _OM_VCTAS[key] = hit
    return hit


def _stream_module():
    """The fused stream forward's extension, or None (kept, as `_module` is)."""
    global _STREAM
    if _STREAM == "unset":
        from .kernels.c import get_lowrank_stream_module
        _STREAM = get_lowrank_stream_module()
    return _STREAM


_FP8 = "unset"
_FP8_ONE = dict()


_FUSED_END = "unset"


def _fused_end_module():
    """The fused pass's end's extension (`lowrank_pass_end_fused.cu`), or None."""
    global _FUSED_END
    if _FUSED_END == "unset":
        from .kernels.c import get_pass_end_fused_module
        _FUSED_END = get_pass_end_fused_module()
    return _FUSED_END


def _fp8_module():
    """The e4m3 pass's end's extension (`lowrank_pass_end_fp8.cu`: `LowRank(flow_precision = "fp8")`), or None."""
    global _FP8
    if _FP8 == "unset":
        from .kernels.c import get_pass_end_fp8_module
        _FP8 = get_pass_end_fp8_module()
    return _FP8


def _product_fp8(a8, b8, sa, sb):
    """`(a b^T)` of e4m3 operands `a8` [M, rows], `b8` [N, rows] under the power-of-2 scales `sa` [M], `sb` [N] of their
    rows (`lowrank_kept_operands_fp8`'s): one e4m3 product, fp32 accumulation (`torch._scaled_mm`, scale 1), then the
    rows' and columns' scales in one launch (`lowrank_scale_rows_cols`) -- the fp32 output of a rowwise-scaled product,
    which torch serves at 16-bit outputs alone."""
    one = _FP8_ONE.get(a8.device)
    if one is None:
        one = _FP8_ONE[a8.device] = torch.ones((), device = a8.device)
    out = torch._scaled_mm(a8, b8.t(), one, one, out_dtype = torch.float32)
    _fp8_module().lowrank_scale_rows_cols(out, sa, sb)
    return out


def _om_slabs(pbase: torch.Tensor, knt: int, block_size: int) -> tuple:
    """The one-launch form's parameter tiles: `(p0, bstr)` where every slab's base is `p0 + block bstr + edge tile 64
    block_size` (blocks of 32, the bases 8-aligned: one TMA box a k-step), else `(-1, 0)` (cp.async). A device sync."""
    rows = pbase.size(0)
    if block_size != 32 or rows == 0:
        return (-1, 0)
    p0 = int(pbase[0, 0])
    bstr = int(pbase[1, 0]) - p0 if rows > 1 else knt * 64 * block_size
    want = p0 + torch.arange(rows, device = pbase.device)[:, None] * bstr + \
        torch.arange(knt, device = pbase.device)[None, :] * (64 * block_size)
    if p0 % 8 != 0 or bstr % 8 != 0 or bstr <= 0 or not bool(torch.equal(pbase, want)):
        return (-1, 0)
    return (p0, bstr)


def _om_v_boxes(jpos: torch.Tensor, cbase) -> bool:
    """Whether the one-launch forward takes V's rows and the children's values as TMA boxes (`lowrank_stream.cu`'s VTMA):
    every k-step's 32 children consecutive -- a child each, in order: `jpos` [groups, edges] -- and every run of the
    products' values whole (`cbase`, the product layer below fused in: no -1). A device sync."""
    jk = jpos.reshape(jpos.size(0), -1, 32)
    return jk.numel() > 0 and bool((jk >= 0).all()) and \
        bool(torch.equal(jk - jk[:, :, :1], torch.arange(32, device = jk.device, dtype = jk.dtype).expand_as(jk))) and \
        (cbase is None or bool((cbase >= 0).all()))


def _om_bw_slabs(ppid: torch.Tensor, cbs: int, pbs: int) -> tuple:
    """The one-launch backward's parameter tiles: `(p0, cstr, pstr)` where every slab's base is `p0 + child block cstr +
    parent block pstr`, all whole rows of `pbs` parents and a tile's child blocks' slabs one run where it spans several
    (one TMA box a k-step: `lowrank_stream.cu`'s `om_bw_tmap`), else `(-1, 0, 0)` (cp.async). A device sync."""
    nb, npb = ppid.shape
    if nb == 0 or npb == 0:
        return (-1, 0, 0)
    p0 = int(ppid[0, 0])
    cstr = int(ppid[1, 0]) - p0 if nb > 1 else cbs * pbs
    pstr = int(ppid[0, 1]) - p0 if npb > 1 else 0
    want = p0 + torch.arange(nb, device = ppid.device)[:, None] * cstr + \
        torch.arange(npb, device = ppid.device)[None, :] * pstr
    if p0 < 0 or p0 % pbs != 0 or cstr % pbs != 0 or pstr % pbs != 0 or (cbs < 128 and cstr != cbs * pbs) or \
            not bool(torch.equal(ppid, want)):
        return (-1, 0, 0)
    return (p0, cstr, pstr)


def _stream_plan(desc, layer, twin, info, node_mars, kwargs, stream_children, dev):
    """What the fused stream forward of this layer (one node vector `info`) launches, or None where it does not serve:
    per partition of the twin, the stream kernel's tables -- `nids` (the twin's rows), `ebase` / `pbase` [rows, knt] of
    64-child edge tiles (contiguous children, parameters strided by the block size, 8-aligned: the plain dispatch's
    conditions), the row groups, the pre-pass chain's arms (`arms`) and the one-launch form's parameter tiles (`om`,
    None where it does not serve), `jpos` (the child at each edge position of a group's rows, -1: none) --, each
    element row's child `jrow` from `e_lo` on, and, handed the product group below, `cbase` (None where a tile's rows
    are not two runs of children: the products' values are then formed first). Built once per (layer, device, product
    table) -- a device sync --, kept on the layer, dropped with its device caches."""
    mod = _stream_module()
    op = kwargs.get("op_params")
    K, B = desc.rank, node_mars.size(1)
    if mod is None or op is None or op.dtype != torch.bfloat16 or twin.block_size % 32 != 0:
        return None
    cache = layer.__dict__.setdefault("_lrv_stream", {})
    key = (dev, id(stream_children[0]) if stream_children is not None else None, B, OMK)   # (the arms fit the columns)
    plan = cache.get(key)
    if plan is not None:                                # (made: the checks below passed at this key)
        return plan or None
    chain = K <= 16 and (B * K) % 64 == 0 and B % 16 == 0
    # (the one-launch form: rank 16's kernel, or ranks 8, 32 and 64's -- `lowrank_forward_omk`)
    omk = K != 16 and OMK and hasattr(mod, "omk_serves")
    serves = (lambda r: bool(mod.omk_serves(K, B, twin.block_size, r))) if omk else \
        (lambda r: bool(mod.om_serves(K, B, twin.block_size, r)))
    if not chain and not serves(128):                   # (128 blocks: whole tiles; each partition's below)
        return None
    if plan is None:
        from pyjuice.layer.kernels import c as cuda_kernels
        from pyjuice.layer.sum_layer import SumLayer
        plan = False
        rows = desc._geometry(layer, info, dev)["rows"]
        has = rows >= 0
        if bool(has.any()) and cuda_kernels.stream_is_available():
            e_lo, e_hi = int(rows[has].min()), int(rows[has].max()) + 1
            jrow = torch.full((e_hi - e_lo,), -1, dtype = torch.int32, device = dev)
            jrow[rows[has] - e_lo] = torch.arange(rows.numel(), device = dev, dtype = torch.int32)[has]
            parts, ok = [], twin.block_size % 8 == 0
            ar = torch.arange(64, device = dev, dtype = torch.int64)
            for p in range(twin.num_fw_partitions):
                if not ok:
                    break
                nids, cids, pids = (t[p].data for t in (twin.partitioned_nids, twin.partitioned_cids, twin.partitioned_pids))
                if cids.dim() != 2 or cids.size(1) % 64 != 0 or cids.size(1) == 0:   # ([blocks, edges]: 64-child tiles)
                    ok = False
                    break
                knt = cids.size(1) // 64
                cids, pids = cids.view(cids.size(0), knt, 64), pids.view(pids.size(0), knt, 64)
                ebase = cids[:, :, 0].contiguous().to(torch.int64)
                pbase = pids[:, :, 0].contiguous().to(torch.int64)
                ok = bool(torch.equal(cids.to(torch.int64), ebase[:, :, None] + ar)) and \
                    bool(torch.equal(pids.to(torch.int64), pbase[:, :, None] + ar * twin.block_size)) and \
                    bool((pbase % 8 == 0).all())
                if not ok:
                    break
                groups = cuda_kernels.row_groups(ebase)
                arms = cuda_kernels.stream_arms(twin.block_size, B * K, knt, nids.numel(), groups[2]) if chain else []
                # (the one-launch form: a tile of 128 nodes -- of whole blocks of one group, or inside one block)
                om = _om_slabs(pbase, knt, twin.block_size) \
                    if serves(nids.numel()) and \
                    (twin.block_size >= 128 or 128 // twin.block_size <= groups[2]) else None
                if not arms and om is None:
                    ok = False
                    break
                cbase = None if stream_children is None else \
                    SumLayer._stream_fusion_cbase(ebase, stream_children[0], stream_children[1])
                # the child at each edge position of a group's rows (-1: a row of no child): [groups, edges]
                epos = ebase[groups[1].long()][:, :, None] + ar
                inside = (epos >= e_lo) & (epos < e_hi)
                jpos = torch.where(inside, jrow[(epos - e_lo).clamp(0, jrow.numel() - 1)], jrow.new_full((), -1))
                vtma = _om_v_boxes(jpos.reshape(groups[1].numel(), -1), cbase)
                # the column maxima of the pre-pass, at every split an arm may take: -inf between calls (the GEMM sets
                # them back)
                cmax = torch.full((groups[1].numel() * _STREAM_MAX_SPLIT * B,), -float("inf"), device = dev)
                parts.append(dict(nids = nids.contiguous().to(torch.int64), ebase = ebase, pbase = pbase, knt = knt,
                                  groups = groups, arms = arms, om = om, cbase = cbase, tuned = dict(), vtma = vtma,
                                  jpos = jpos.reshape(groups[1].numel(), -1).contiguous(), cmax = cmax))
            if ok:
                plan = dict(parts = parts, jrow = jrow, e_lo = e_lo, cb_all = all(p["cbase"] is not None for p in parts))
        cache[key] = plan
    return plan or None


def _om_launch(mod, p, z, info, row0, kd, vals, cb, vt, vsh, vr0, op, bs, node_mars, lz, a_om, nshift, vn0, K,
               dev) -> None:
    """The one-launch forward of a layer of one partition `p` (`lowrank_forward_om`; ranks 8, 32, 64:
    `lowrank_forward_omk`, no V / values boxes): this copy's rows of the A operand where the factors are read in place
    (the backward's, `_a_rows`), the next copy's V rows in the visit order by its side CTAs (`_om_vctas`; 0, or that
    copy's rows in another chunk of V: by a launch of its own after this one), the tile maxima the fused pass's end
    takes its c_m from ([node tiles, B]) -- what `_stream_run`'s one-launch arm launches, its tuner's trials as its
    settled calls."""
    B = node_mars.size(1)
    ua = _uchunk(z, _ua_buffers(z, B, K, dev), row0)[:2] if z["in_place"] else (None, None)
    nxt, ready, order = None, z.get("v_ready"), z.get("v_order")
    if ready is not None and order is not None:
        pos = z.get("v_pos")                            # (each copy's place in the order, once a pass)
        if pos is None:
            pos = z["v_pos"] = {c: i for i, c in enumerate(order)}
        at = pos.get(info.ns)
        if at is not None:
            nxt = next((c for c in itertools.islice(order, at + 1, None) if c not in ready), None)
    fbn = None if nxt is None else z["fb"][z["row"][nxt] // z["cols"]]
    # (the side CTAs write the next copy's rows into this copy's chunk -- the same chunk of V as this copy's row --, B of
    # A's type)
    g = z["vg"] * z["cols"]
    side = nxt is not None and z["row"][nxt] // g == row0 // g and fbn.dtype == a_om.dtype
    nr0 = z["row"][nxt] - row0 + vr0 if side else 0
    cmo = None
    if FORWARD_CMAX:
        cmo = z.setdefault("cmo", dict()).get(info.ns)
        if cmo is None:
            cmo = z["cmo"][info.ns] = torch.empty(p["nids"].numel() * bs // 128, B, device = dev)
    nv = _om_vctas(B, K, vt.size(0), (K * B // 64) * max(1, info.ns.num_nodes // 128), p["knt"] * 64, dev) \
        if side else 0
    if K != 16:                                         # (ranks 8, 32, 64: `lr_omk_kernel`, no V / values boxes)
        mod.lowrank_forward_omk(kd, vals, cb, p["ebase"], p["jpos"], vt, vr0, vsh, op, p["nids"], p["pbase"],
                                p["groups"][0], bs, p["knt"], p["om"][0], p["om"][1], node_mars, lz, a_om, nshift, vn0,
                                ua[0], ua[1], fbn if nv > 0 else None, nr0 if nv > 0 else 0, nv, cmo)
    else:
        mod.lowrank_forward_om(kd, vals, cb, p["ebase"], p["jpos"], vt, vr0, vsh, op, p["nids"], p["pbase"],
                               p["groups"][0], bs, p["knt"], p["om"][0], p["om"][1], node_mars, lz, a_om, nshift, vn0,
                               ua[0], ua[1], p["vtma"], fbn if nv > 0 else None, nr0 if nv > 0 else 0, nv, cmo)
    if fbn is not None and nv == 0:
        V2, sh2, r2 = _vchunk(z, z["row"][nxt])
        mod.lowrank_v_rows(V2, sh2, fbn, r2)
    if nxt is not None:
        ready.add(nxt)


def _stream_run(plan, info, tensors, kwargs, z, row0, vnm, kd, node_mars, element_mars, op, stream_children, twin, K,
                lz, nshift, dev = None) -> bool:
    """The fused stream forward of one node vector, the whole layer: per partition the pre-pass chain or the one-launch
    form (it takes the normalizers' V: bf16 ones), and whether it ran -- False, nothing launched: no form serves this
    call (the plain path then). The one-launch form also makes the copy's normalizers and the collapse
    (`lowrank_forward_om`: node values, log Z, the kept share differences `kd`); the chain writes each rank's log S
    into `vnm`, then the copy's rows of the product (`_zt_rows`, its own: what the tuner times) and the collapse. The
    arm is tuned once per shape
    (`autotune.choose`; the pre-pass chain charged its two extra launches) and kept on the plan -- a call then costs one
    lookup of what the tuner holds (a cleared or retuned cache tunes again), not a list of candidates. `z`: the pass's
    normalizers of this node vector's source -- their row shifts the column bound, their V the one-launch form's
    operand; `row0` this copy's first row; `nshift` the circuit's node rows past the twin's. Handed the product group
    below, the kernels form the products' values from their children where every tile allows (`cbase`); else they are
    formed into `element_mars` first (`form_elements`), as the plain path does. `tensors`: the node vector's factors as
    the storage holds them (the caller's layout: the one-launch form reads A in place; the chain and its collapse the
    batch-innermost copies, `_inner`)."""
    autotune = _autotune()
    mod = _stream_module()
    # (the one-launch form's V: this copy's chunk, its shifts and the copy's row in it -- `_vchunk`)
    vt, vsh, vr0 = _vchunk(z, row0) if z["dtype"] is torch.bfloat16 else (None, None, 0)
    # (the one-launch form a layer of one partition: it collapses the node vector; the chain on several, then the
    # copy's rows of the product and the collapse once every partition's virtual node values are in)
    one = len(plan["parts"]) == 1
    om_ok = one and vt is not None and plan["parts"][0]["om"] is not None
    if not om_ok and not all(p["arms"] for p in plan["parts"]):
        return False
    fused = stream_children is not None and plan["cb_all"]
    dev = node_mars.device if dev is None else dev
    if stream_children is not None and not fused:
        from pyjuice.layer.fused_children import form_elements
        form_elements(element_mars, node_mars, stream_children)
    vals = node_mars if fused else element_mars
    shift = z["shift"]
    vn0, M = info.nid_start - nshift, info.ns.num_nodes

    a_om = _om_a(tensors[0])
    # (the one-launch arm settled -- the tuner's choice for this partition still the cache's -- one call: no candidates,
    # no closures, the tuner's key with its device kept)
    if om_ok:
        p = plan["parts"][0]
        hit = p["tuned"].get((fused, om_ok))
        if hit is not None and hit[1] == _OM_ARM and autotune.cached_full(hit[2]) == _OM_ARM:
            _om_launch(mod, p, z, info, row0, kd, vals, p["cbase"] if fused else None, vt, vsh, vr0, op,
                       twin.block_size, node_mars, lz, a_om, nshift, vn0, K, dev)
            z["zt_done"].add(info.ns)                   # (its rows not needed: nothing reads them)
            if z["in_place"]:
                z["ua_rows"].add(info.ns)               # (its rows of the A operand written)
            return _OM_ARM

    def collapse():
        z["zt_done"].discard(info.ns)                   # (the copy's own rows: what the tuner times)
        _zt_rows(z, info.ns, every = False)
        _module().lowrank_collapse(node_mars, vnm, kd, _inner(kwargs, tensors)[0], lz, z["zt"], shift, row0,
                                   info.nid_start, vn0, M, K)

    for p in plan["parts"]:
        def launch(code, p = p):
            cb = p["cbase"] if fused else None
            if code == _OM_ARM:
                _om_launch(mod, p, z, info, row0, kd, vals, cb, vt, vsh, vr0, op, twin.block_size, node_mars, lz,
                           a_om, nshift, vn0, K, dev)
            else:
                fb = _inner(kwargs, tensors)[1]
                mod.lowrank_forward_stream(vnm, vals, cb, p["ebase"], p["jpos"], fb, shift, row0, op, p["nids"],
                                           p["pbase"], p["groups"][0], p["groups"][1], p["cmax"], twin.block_size,
                                           p["knt"], code)
                if one:                                 # (as the arm costs: the tuner times it so)
                    collapse()
        hit = p["tuned"].get((fused, om_ok))
        if hit is None or autotune.cached_full(hit[2]) != hit[1]:
            key = ("lowrank_stream_fw6", info.ns.num_nodes, info.ns.num_ch_nodes, K, node_mars.size(1),
                   twin.block_size, p["knt"], p["nids"].numel(), p["groups"][2], fused, om_ok, len(plan["parts"]))
            cands = [(c, autotune.charged(lambda c = c: launch(c), 2 * autotune.LAUNCH_S)) for c in p["arms"]]
            if om_ok:
                cands.append((_OM_ARM, lambda: launch(_OM_ARM)))
            code = autotune.choose(key, cands)
            hit = p["tuned"][(fused, om_ok)] = (key, code, autotune.full_key(key))
        launch(hit[1])
        if hit[1] == _OM_ARM:
            z["zt_done"].add(info.ns)                   # (its rows not needed: nothing reads them)
            if z["in_place"]:
                z["ua_rows"].add(info.ns)               # (its rows of the A operand written)
    if not one:
        collapse()
    return _OM_ARM if one and hit[1] == _OM_ARM else True


def _settled_flags() -> tuple:
    """The module's switches a settled forward's record holds (`_forward_settled`): what the full path's choices read."""
    return (FUSED_STREAM, OMK, PIPELINED_V, OMK_V, FORWARD_CMAX, GEMM_BF16_WORK)


def _forward_settled(desc, layer, fast, ns_tensors, node_mars, element_mars, params, kwargs, children, op) -> bool:
    """`forward` of a layer whose last call took the one-launch arm, from its record (`_lrv_fw_fast`, `forward`'s): the
    same launch and bookkeeping without the choices -- the stream plan, the tuner's lookups, the arms' set-up --,
    True; or False, nothing done, where this call is not one the record answers (another batch, device, product layer,
    precision or switch; the plan or the tuner's choice gone; the pass's normalizers not bf16). Every check that can
    fail comes before any change but the pass's normalizers (`_normalizers`, which a full path then makes alike)."""
    sig, info, pkey, plan, fk, fused, nshift, K = fast
    batch = node_mars.size(1)
    if (len(ns_tensors) != 1 or ns_tensors[0][0] is not info or op is None or op.dtype != torch.bfloat16
            or sig != (batch, node_mars.get_device(), None if children is None else id(children[0]),
                       kwargs.get("precision", "auto"), _settled_flags())
            or layer.__dict__.get("_lrv_stream", _NO_PLANS).get(pkey) is not plan
            or _autotune().cached_full(fk) != _OM_ARM):
        return False
    dev = node_mars.device
    st = _pass(kwargs)
    z = _normalizers(desc, layer, info, st, kwargs, params, batch, dev)
    if z["dtype"] is not torch.bfloat16:
        return False
    # (the mark the layer below left: `forward`'s)
    mark = st.pop("ahead", None)
    if mark is not None:
        if mark[0] is not layer and mark[1] is not layer and layer._layer_nid_range[0] > mark[1]._layer_nid_range[0]:
            mark[0].__dict__["_lrv_wasted"] = mark[0].__dict__.get("_lrv_wasted", 0) + 1
        if mark[0] is layer:
            mark[1].__dict__.pop("_lrv_link", None)
    if children is not None and not fused:
        from pyjuice.layer.fused_children import form_elements
        form_elements(element_mars, node_mars, children)
    twin = _twin(layer)[0]
    row0 = z["row"][info.ns]
    vt, vsh, vr0 = _vchunk(z, row0)
    p = plan["parts"][0]
    _om_launch(_stream_module(), p, z, info, row0, _kept(layer, twin, batch * K, dev), node_mars if fused else element_mars,
               p["cbase"] if fused else None, vt, vsh, vr0, op, twin.block_size, node_mars, _lz(layer, info, batch, dev),
               _om_a(ns_tensors[0][1][0]), nshift, info.nid_start - nshift, K, dev)
    z["zt_done"].add(info.ns)                           # (its rows not needed: nothing reads them)
    if z["in_place"]:
        z["ua_rows"].add(info.ns)                       # (its rows of the A operand written)
    st["ran"][info.ns] = True
    node_mars.__dict__.setdefault("_lowrank_layers", dict())[id(layer)] = layer
    layer.__dict__["_lr_state"] = ("virtual", batch)
    return True


_NO_PLANS = dict()


def _stream_plan_bk(desc, layer, twin, info, node_mars, stream_children, dev):
    """What the one-launch backward of this layer (one node vector `info`; the product layer below fused in, its
    children's node flows written, or not -- `stream_children` None: the element flows written, the product layer's
    backward after) launches, or None where it does not serve: per backward partition of the twin, its child blocks'
    first element rows (`chids`), each one's parent blocks' first twin rows and parameter slabs (`ppar`, `ppid`
    [blocks, parent blocks]) and the block sizes; each element row's child `jrow` from `e_lo` on. Served where every
    child block's rows are the node vector's children, every parent a node of it (no dummy), the child blocks a tile
    spans of equal parents, the slabs 8-aligned (`lowrank_stream.cu`'s `om_bw_serves` for the rest). Built once per
    (layer, device, product table, batch) -- a device sync --, kept on the layer, dropped with its device caches."""
    mod = _stream_module()
    K, B = desc.rank, node_mars.size(1)
    if mod is None:
        return None
    cache = layer.__dict__.setdefault("_lrv_stream_bk", {})
    key = (dev, None if stream_children is None else id(stream_children[0]), B)
    plan = cache.get(key)
    if plan is None:
        plan = False
        rows = desc._geometry(layer, info, dev)["rows"]
        has = rows >= 0
        vn0 = info.nid_start - _twin(layer)[1]
        M = info.ns.num_nodes
        if bool(has.any()):
            e_lo, e_hi = int(rows[has].min()), int(rows[has].max()) + 1
            jrow = torch.full((e_hi - e_lo,), -1, dtype = torch.int32, device = dev)
            jrow[rows[has] - e_lo] = torch.arange(rows.numel(), device = dev, dtype = torch.int32)[has]
            parts, ok = [], True
            for p in range(twin.num_bk_partitions):
                chids, ppar, ppid = (t[p].data.to(torch.int64).contiguous()
                                     for t in (twin.partitioned_chids, twin.partitioned_parids, twin.partitioned_parpids))
                cbs, pbs = int(twin.cs_block_sizes[p]), twin.block_size
                serves = mod.omk_bw_serves if K != 16 and OMK_BW and hasattr(mod, "omk_bw_serves") else \
                    mod.om_bw_serves
                if ppar.dim() != 2 or not serves(K, B, cbs, pbs, chids.numel()):
                    ok = False
                    break
                bpt = 128 // cbs if cbs < 128 else 1
                ok = bool((chids >= e_lo).all()) and bool((chids + cbs <= e_hi).all()) and \
                    bool((ppar >= vn0).all()) and bool((ppar + pbs <= vn0 + M).all()) and \
                    bool((ppid % 8 == 0).all()) and \
                    (bpt == 1 or bool((ppar.view(-1, bpt, ppar.size(1)) == ppar.view(-1, bpt, ppar.size(1))[:, :1]).all()))
                if not ok:
                    break
                parts.append(dict(chids = chids, ppar = ppar, ppid = ppid, cbs = cbs, pbs = pbs,
                                  atma = _om_bw_slabs(ppid, cbs, pbs)))
            if ok and parts:
                # (`covers`: every child of the node vector an element row of some partition's tiles -- the launches
                # write all of dB then, as they do all of dA)
                cov = torch.zeros(rows.numel(), dtype = torch.bool, device = dev)
                for part in parts:
                    e = (part["chids"][:, None] + torch.arange(part["cbs"], device = dev)[None, :]).reshape(-1)
                    j = jrow[e - e_lo]
                    cov[j[j >= 0].long()] = True
                plan = dict(parts = parts, jrow = jrow, e_lo = e_lo, vn0 = vn0, covers = bool(cov.all()),
                            rows = rows.clamp_min(0), orphans = None if bool(has.all()) else ~has)
        cache[key] = plan
    return plan or None


def _ua_buffers(z, batch, K, dev):
    """The pass's A operand of a source's copies, allocated: `exp(A - am)` (bf16 [M, rows], the rows the normalizers')
    and `am` [copies, M, batch], each (node, sample)'s largest A over its ranks; `z["ua_rows"]` the copies whose rows
    are written (by their one-launch forward, `_stream_run`)."""
    buf = z.get("ua_buf")
    if buf is None:
        fas, ip, G = z["fa"], z["in_place"], z["vg"]
        M = fas[0].size(1 if ip else 0)
        buf = z["ua_buf"] = ([torch.empty(M, len(fas[q0:q0 + G]) * batch * K, dtype = torch.bfloat16, device = dev)
                              for q0 in range(0, len(fas), G)], torch.empty(len(fas), M, batch, device = dev))
        z["ua_rows"] = set()
    return buf


def _a_rows(mod, z, batch, K, dev):
    """The pass's A operand of a source's copies (`_ua_buffers`): the one-launch backward's operand and the pass's
    end's -- as the copies' one-launch forwards wrote it where every copy's did, else made when its first layer runs
    (`lowrank_a_operand`: every copy's)."""
    hit = z.get("ua")
    if hit is None:
        Ut, am = _ua_buffers(z, batch, K, dev)
        if z["ua_rows"] != set(z["row"]):
            fas, ip, G = z["fa"], z["in_place"], z["vg"]
            for c, U in enumerate(Ut):
                (mod.lowrank_a_operand_in_place if ip else mod.lowrank_a_operand)(
                    U, am[c * G:c * G + U.size(1) // (batch * K)], fas[c * G:(c + 1) * G], batch, K)
        hit = z["ua"] = (Ut, am)
    return hit


def forward(desc, layer, ns_tensors, node_mars, element_mars, params, kwargs, stream_children = None) -> None:
    # (a layer whose last call took the one-launch arm: that call's launch from its record, `_forward_settled`)
    fast = layer.__dict__.get("_lrv_fw_fast")
    if fast is not None and _forward_settled(desc, layer, fast, ns_tensors, node_mars, element_mars, params, kwargs,
                                             stream_children, kwargs.get("op_params")):
        return None
    from pyjuice.layer.sum_layer import SumLayer

    mod, K, batch, dev = _module(), desc.rank, node_mars.size(1), node_mars.device
    cols = batch * K
    twin, shift = _twin(layer)
    bufs = _buffers(node_mars, element_mars, cols, "fw", twin._layer_nid_range)
    vnm, kd = bufs["vnm"], _kept(layer, twin, cols, dev)
    st = _pass(kwargs)

    # The virtual child values: written already where the layer below took them along with its collapse. The mark it
    # left names this layer; whichever layer comes through here next takes the mark away -- another's `expand` writes
    # the same buffer, the values written for nothing then. Counted against the pair where that other layer comes
    # AFTER the one below (its rows are handed out later): one before it is the circuit's trials running a layer
    # group again, not a layer between the two.
    mark = st.pop("ahead", None)
    if mark is not None and mark[0] is not layer and mark[1] is not layer \
            and layer._layer_nid_range[0] > mark[1]._layer_nid_range[0]:
        mark[0].__dict__["_lrv_wasted"] = mark[0].__dict__.get("_lrv_wasted", 0) + 1
    # The fused stream forward where it serves: the virtual child values formed in its pre-pass, never stored (and the
    # layer below's link, which would write them for nothing, dropped)
    plan = _stream_plan(desc, layer, twin, ns_tensors[0][0], node_mars, kwargs, stream_children, dev) \
        if FUSED_STREAM and len(ns_tensors) == 1 else None
    if plan is not None:
        if mark is not None and mark[0] is layer:
            mark[1].__dict__.pop("_lrv_link", None)
        info0, t0 = ns_tensors[0]
        z0 = _normalizers(desc, layer, info0, st, kwargs, params, batch, dev)    # (its shifts, its V: the operands')
        # (the whole layer, its collapse too)
        arm = _stream_run(plan, info0, t0, kwargs, z0, z0["row"][info0.ns], vnm, kd, node_mars, element_mars,
                          kwargs["op_params"], stream_children, twin, K, _lz(layer, info0, batch, dev), shift, dev)
        if not arm:
            plan = None                                                 # (no form serves this call: the plain path)
        elif arm == _OM_ARM:                                            # (settled: the next such call from a record)
            fused = stream_children is not None and plan["cb_all"]
            sid = None if stream_children is None else id(stream_children[0])
            layer.__dict__["_lrv_fw_fast"] = (
                (batch, node_mars.get_device(), sid, kwargs.get("precision", "auto"), _settled_flags()), info0,
                (dev, sid, batch, OMK), plan, plan["parts"][0]["tuned"][(fused, True)][2], fused, shift, K)
            layer.__dict__["_settled_forward"] = _layer_settled_forward      # (the layer's whole call: its checks too)
    if plan is None:
        if mark is None or mark[0] is not layer:
            for info, t in ns_tensors:
                fb = _inner(kwargs, t, every = True)[1]
                rows = desc._geometry(layer, info, dev)["rows"]
                if stream_children is None:
                    mod.lowrank_expand(bufs["vem"], element_mars, fb, rows, K)
                else:                                                   # (the product layer's forward was not run)
                    mod.lowrank_expand_fused(bufs["vem"], node_mars, stream_children[0], stream_children[1], fb, rows, K)
    ran = node_mars.__dict__.setdefault("_lowrank_layers", dict())      # (the layers through here on these buffers)
    if stream_children is not None and plan is None:
        _link(desc, layer, ran, stream_children, dev)

    if plan is None:
        # (the circuit's bf16 copy of the tied parameters, where the circuit marked the layer for it: the plain kernels'
        # operands, as for a plain layer)
        twin.__dict__["_reads_param_operands"] = layer.__dict__.get("_reads_param_operands", False)
        SumLayer.forward(twin, vnm, bufs["vem"], params, precision = kwargs.get("precision", "auto"),
                         op_params = kwargs.get("op_params"))

    # The node values -- and, in the same launch, the virtual child values of the layer above (`_link`; the stream
    # forward collapsed already, and leaves the layer above's to its own pre-pass)
    nxt = None if plan is not None else _above(layer, kwargs, node_mars, element_mars)
    if plan is not None:
        pass
    elif nxt is None:
        for info, t in ns_tensors:
            fa = _inner(kwargs, t, every = True)[0]
            z = _normalizers(desc, layer, info, st, kwargs, params, batch, dev)
            _zt_rows(z, info.ns)
            mod.lowrank_collapse(node_mars, vnm, kd, fa, _lz(layer, info, batch, dev), z["zt"], z["shift"],
                                 z["row"][info.ns], info.nid_start, info.nid_start - shift, info.ns.num_nodes, K)
    else:
        above, tensors, bufa = nxt
        link, adesc = layer.__dict__["_lrv_link"], above.parameterization
        infos = above.external_node_infos
        geo = lambda at: adesc._geometry(above, infos[at], dev)["rows"]
        for info, t in ns_tensors:
            fa = _inner(kwargs, t, every = True)[0]
            at = link["pairs"].get(info.nid_start)
            z = _normalizers(desc, layer, info, st, kwargs, params, batch, dev)
            _zt_rows(z, info.ns)
            zt, zsh, row0 = z["zt"], z["shift"], z["row"][info.ns]
            if at is None:
                mod.lowrank_collapse(node_mars, vnm, kd, fa, _lz(layer, info, batch, dev), zt, zsh, row0,
                                     info.nid_start, info.nid_start - shift, info.ns.num_nodes, K)
            else:
                mod.lowrank_collapse_expand(node_mars, vnm, kd, fa, _lz(layer, info, batch, dev), zt, zsh, row0,
                                            info.nid_start, info.nid_start - shift, info.ns.num_nodes, K, bufa["vem"],
                                            link["table"],
                                            link["first"], tensors[at][1], geo(at), adesc.rank)
        for at in link["rest"]:
            mod.lowrank_expand_fused(bufa["vem"], node_mars, link["table"], link["first"], tensors[at][1], geo(at),
                                     adesc.rank)
        st["ahead"] = (above, layer)

    for info, _ in ns_tensors:
        st["ran"][info.ns] = True
    ran[id(layer)] = layer
    layer.__dict__["_lr_state"] = ("virtual", batch)
    return None


def _end_of_pass(mod, z, copies, node_flows, node_mars, params, param_flows, denom_param_flows, want_denom, want_grads,
                 precision, batch, inner) -> None:
    """What a node vector and its copies in the pass owe at the pass's end, as matrix products over the rows `(copy,
    sample, rank)` (`kernels/c/lowrank_mixture.cu`'s header has them), of cuBLAS: bf16 operands (fp32 accumulation) under
    the default precision where the work is `GEMM_BF16_WORK` or more, fp32 else.

    The normalizer half: `W = U^T V` into the denominator statistic (the first copy's slice: `materialize_denom_flows`
    sums the copies'), `V * (U theta)` off the `dB` of each copy whose backward did not take it off already (`copies`'
    last entry: the one-launch form, `lowrank_backward_om`, does), `V` and the rows the forward's (`z`,
    `_normalizers`). The data half: `F+ = theta * (U^T V)`, `theta` read from `params` where they lie, for the copies
    whose plain backward did not add their flows (`copies`' fifth entry, `(table, first, kept)`: the product layer
    fused in, its children's values from its table; or the one-launch backward's without it, the values it kept), into the
    first of them's flow block: the blocks of a source's copies are summed before the parameters read them, as those of
    the plain kernels. The operands: at bf16, from the exponentials the pass keeps -- the backward's `exp(A - shift)`
    (`_a_rows`) and the forward's V -- in one launch (`lowrank_kept_operands`); else from the factors
    (`lowrank_data_operands`, `lowrank_u_operand`: the factors' batch-innermost copies, `inner`). (`copies`: one
    source's, of one parameterization: its rank, its denominator or none; their factors as the storage holds them.)"""
    layer0, info0 = copies[0][0], copies[0][1]
    desc, K = layer0.parameterization, layer0.parameterization.rank
    dev = node_flows.device
    geo = desc._geometry(layer0, info0, dev)
    M, N = geo["M"], geo["N"]
    fp = [] if param_flows is None else [c for c in copies if c[5] is not None]
    dtype = _dtype(precision, len(z["fb"]) * batch * K * M * N)
    # The copies whose rows of U are read: every one for W; else those whose dB's normalizer half is still owed (their
    # backward did not take it off), U's other rows not made. (A copy the forward was given that did not come through
    # here: no rows of U, so nothing of it in W.)
    owed = [c for c in copies if c[4] is not None and not c[6]] if want_grads else []
    rows_of = copies if want_denom else owed
    if not (fp or rows_of):
        return
    cols = batch * K
    kept = KEPT_OPERANDS and dtype is torch.bfloat16 and z["dtype"] is torch.bfloat16
    _v_ensure(z, z["row"])
    # (V whole for the paths taking every copy's rows at once -- a copy of its chunks where there are several, made
    # where one of them runs: `vwhole` --; the fused pass's end its chunks)
    rows = len(z["row"]) * cols
    Vt, shift = (None, z["shift"]) if dtype is z["dtype"] else _v_rows(mod, z["fb"], N, K, batch, dtype, dev,
                                                                        z["in_place"])

    def vwhole():
        nonlocal Vt
        if Vt is None:
            Vt = _whole(z["Vc"])
        return Vt
    zeros = want_denom and len(copies) < len(z["row"])
    # `flow_precision = "fp8"`: the statistics' two products -- F+'s, W's -- from the kept operands in e4m3 (a
    # power-of-2 scale a row) with fp32 accumulation, where the bf16 kept operands serve and every dimension is a
    # multiple of 16 (the e4m3 product's); the gradients' (`owed`: theta^T U, dB's normalizer half) as the default's
    fp8 = kept and getattr(desc, "flow_precision", "bf16") == "fp8" and M % 16 == 0 and N % 16 == 0 and \
        rows % 16 == 0 and (len(fp) * cols) % 16 == 0 and (fp or want_denom) and _fp8_module() is not None
    if fp8:
        f8 = torch.float8_e4m3fn
        ua, am = _a_rows(mod, z, batch, K, dev)
        ua = _whole(ua)
        at = {id(c): k * cols for k, c in enumerate(fp)}
        un = {id(c) for c in copies} if want_denom else set()
        sel = [c for c in copies if id(c) in at or id(c) in un]
        geos = [desc._geometry(c[0], c[1], dev)["rows"] if id(c) in at else None for c in sel]
        Ud8 = torch.empty(M, len(fp) * cols, dtype = f8, device = dev) if fp else None
        Vd8 = torch.empty(N, len(fp) * cols, dtype = f8, device = dev) if fp else None
        # (a copy of the source the pass did not bring: its columns of both 0, as Ut's are)
        Un8 = (torch.zeros if zeros else torch.empty)(M, rows, dtype = f8, device = dev) if want_denom else None
        Vt8 = (torch.zeros if zeros else torch.empty)(N, rows, dtype = f8, device = dev) if want_denom else None
        sc = torch.empty(2 * M + 2 * N, device = dev)
        _fp8_module().lowrank_kept_operands_fp8(
            Ud8, Vd8, Un8, Vt8, sc, ua, am, vwhole(), shift, node_flows, node_mars, [c[3] for c in sel],
            [c[1].nid_start for c in sel], geos, [c[5][0] if id(c) in at else None for c in sel],
            [c[5][1] if id(c) in at else 0 for c in sel], [z["row"][c[1].ns] for c in sel],
            [at.get(id(c), -1) for c in sel], [int(id(c) in un) for c in sel], M, K,
            [c[5][2] if id(c) in at else None for c in sel], z.get("gv"))
        if fp:
            desc._scatter_add(geo, param_flows, fp[0][1].ns._param_flow_range[0],
                              _product_fp8(Ud8, Vd8, sc[:M], sc[2 * M:2 * M + N]), params)
        if want_denom:
            desc._scatter_add(geo, denom_param_flows, desc._denom_offsets(layer0)[id(info0.ns)][0],
                              _product_fp8(Un8, Vt8, sc[M:2 * M], sc[2 * M + N:]))
        if not owed:
            return
        # (the owing copies' rows of U alone, in bf16, for their theta^T U)
        fp, rows_of, want_denom, zeros = [], owed, False, False
    # The fused pass's end where it serves: F+ and W each one GEMM whose stages form the operands from Ua and Vt -- the
    # kept operands never written (`lowrank_kept_operands`), the copies the pass did not bring in neither product (their
    # rows of Un 0 above)
    fused = FUSED_PASS_END and kept and not owed and K >= 8 and K & (K - 1) == 0 and cols % 32 == 0 and \
        rows % 8 == 0 and len(copies) <= 64 and (fp or want_denom) and _fused_end_module() is not None
    if fused:
        ua, am = _a_rows(mod, z, batch, K, dev)
        at = {id(c): k * cols for k, c in enumerate(fp)}
        un = {id(c) for c in rows_of}
        sel = [c for c in copies if id(c) in at or id(c) in un]
        F = torch.empty(M, N, device = dev) if fp else None
        W = torch.empty(M, N, device = dev) if want_denom else None
        # (a launch a chunk of the operands, its copies' rows in it: the first writes F and W, the others' added in --
        # a launch whose copies take no part in one zeroes it)
        g, done = z["vg"] * cols, False
        for ci, U in enumerate(ua):
            part = [c for c in sel if z["row"][c[1].ns] // g == ci]
            if not part:
                continue
            V, sh, _ = _vchunk(z, ci * g)
            Fc = None if F is None else torch.empty_like(F) if done else F
            Wc = None if W is None else torch.empty_like(W) if done else W
            _fused_end_module().lowrank_pass_end_fused(
                Fc, Wc, U, am[ci * z["vg"]:ci * z["vg"] + U.size(1) // cols], V, sh, node_flows, node_mars,
                [c[3] for c in part], [c[1].nid_start for c in part],
                [desc._geometry(c[0], c[1], dev)["rows"] if id(c) in at else None for c in part],
                [c[5][0] if id(c) in at else None for c in part], [c[5][1] if id(c) in at else 0 for c in part],
                [z["row"][c[1].ns] - ci * g for c in part], [at.get(id(c), -1) for c in part],
                [int(id(c) in un) for c in part], M, K, [c[5][2] if id(c) in at else None for c in part],
                [z.get("cmo", dict()).get(c[1].ns) if id(c) in at and FORWARD_CMAX else None for c in part], -1)
            if done:
                if F is not None:
                    F.add_(Fc)
                if W is not None:
                    W.add_(Wc)
            done = True
        if fp:
            desc._scatter_add(geo, param_flows, fp[0][1].ns._param_flow_range[0], F, params)
        if want_denom:
            desc._scatter_add(geo, denom_param_flows, desc._denom_offsets(layer0)[id(info0.ns)][0], W)
        return
    Ut = (torch.zeros if zeros else torch.empty)(M, rows, dtype = dtype, device = dev) if rows_of else None
    Ud = Vd = None
    if fp:
        Ud = torch.empty(M, len(fp) * cols, dtype = dtype, device = dev)
        Vd = torch.empty(N, len(fp) * cols, dtype = dtype, device = dev)
    if kept:
        ua, am = _a_rows(mod, z, batch, K, dev)
        ua = _whole(ua)
        at = {id(c): k * cols for k, c in enumerate(fp)}
        un = {id(c) for c in rows_of}
        sel = [c for c in copies if id(c) in at or id(c) in un]
        geos = [desc._geometry(c[0], c[1], dev)["rows"] if id(c) in at else None for c in sel]
        mod.lowrank_kept_operands(Ud, Vd, Ut, ua, am, vwhole(), shift, node_flows, node_mars, [c[3] for c in sel],
                                  [c[1].nid_start for c in sel], geos, [c[5][0] if id(c) in at else None for c in sel],
                                  [c[5][1] if id(c) in at else 0 for c in sel], [z["row"][c[1].ns] for c in sel],
                                  [at.get(id(c), -1) for c in sel], [int(id(c) in un) for c in sel], M, K,
                                  [c[5][2] if id(c) in at else None for c in sel])
    else:
        if fp:
            mod.lowrank_data_operands(Ud, Vd, node_flows, node_mars, [inner(c[2])[0] for c in fp], [c[3] for c in fp],
                                      [inner(c[2])[1] for c in fp], [c[1].nid_start for c in fp],
                                      [desc._geometry(c[0], c[1], dev)["rows"] for c in fp], [c[5][0] for c in fp],
                                      [c[5][1] for c in fp], M, K, [c[5][2] for c in fp])
        if rows_of:
            mod.lowrank_u_operand(Ut, shift, node_flows, [inner(c[2])[0] for c in rows_of], [c[3] for c in rows_of],
                                  [c[1].nid_start for c in rows_of], [z["row"][c[1].ns] for c in rows_of], M, K)
    if fp:
        desc._scatter_add(geo, param_flows, fp[0][1].ns._param_flow_range[0],
                          _product_nt(Ud, Vd) if dtype is torch.bfloat16 else _product(Ud, Vd.t(), dtype), params)
    if want_denom:
        desc._scatter_add(geo, denom_param_flows, desc._denom_offsets(layer0)[id(info0.ns)][0],
                          _product_nt(Ut, vwhole()) if dtype is torch.bfloat16 else _product(Ut, vwhole().t(), dtype))
    if owed:
        theta = z["theta"] if z["theta"].dtype == dtype else desc._dense_params(geo, params, dtype)
        if len(owed) == len(z["row"]):
            Gt = _product(theta.t(), Ut, dtype)                              # [N, rows]: (U theta)^T
        else:                                                                # (the owed copies' rows alone)
            Gt = torch.empty(N, rows, device = dev)
            for c in owed:
                a = z["row"][c[1].ns]
                Gt[:, a:a + cols] = _product(theta.t(), Ut[:, a:a + cols], dtype)
        mod.lowrank_normalizer_grads([c[4][1] for c in owed], [z["row"][c[1].ns] for c in owed], vwhole(), Gt, batch,
                                     K)


def _om_backward(layer, plan, info, tensors, grads, st, kd, op, node_flows, element_flows, node_mars, element_mars,
                 param_flows, stream_children, gviews, fresh, K, batch, dev, shift) -> None:
    """The one-launch backward of a layer's node vector `info` (`backward`'s branch where it serves, `plan` its
    `_stream_plan_bk`'s; and its launch plan's launcher): dA from the kept responsibilities, then the data half's element
    flows (as the products' children's node flows where the product layer below is fused in) and dB's data part in one
    launch a partition, the pass's records of it for its end."""
    # (B and the gradients as the storage holds them -- the caller's layout: read and written in place)
    smod = _stream_module()
    fa, fb = tensors
    lz = _lz(layer, info, batch, dev)
    src = _source(info.ns)
    z = st["z"][src]
    ua, am, row0 = _uchunk(z, _a_rows(_module(), z, batch, K, dev), z["row"][info.ns])   # (this copy's chunk, the row)
    # (the launches write every element of dA and dB where every child of the node vector is a tile's: they store into a
    # destination they claim first)
    store = fresh and grads is not None and plan["covers"] and gviews.claim(grads)
    if fresh and not store:
        gviews.init_grads(grads)
    # (the product layer fused in: its children's node flows written, its children's values read from theirs; else the
    # element flows written and the children's values read from `element_mars` -- kept for the pass's end where it
    # forms the parameter flows: the layers after this one write `element_mars`)
    if stream_children is not None:
        out, vals, table, first, kids = node_flows, node_mars, stream_children[0], stream_children[1], None
    else:
        out, vals, table, first = element_flows, element_mars, None, 0
        kids = element_mars[plan["rows"]] if param_flows is not None else None
        if kids is not None and plan["orphans"] is not None:
            kids[plan["orphans"]] = -float("inf")                       # (a child no edge reaches: no value)
    launch = smod.lowrank_backward_omk if K != 16 else smod.lowrank_backward_om
    for at, part in enumerate(plan["parts"]):
        # (dA by the first partition's launch: its grid's first CTAs)
        da = grads is not None and at == 0
        launch(out, vals, table, first, fb, plan["jrow"], plan["e_lo"], None if grads is None else grads[1], ua, row0,
               am, node_flows, node_mars, lz, shift, plan["vn0"], op, part["chids"], part["ppar"], part["ppid"],
               part["cbs"], part["pbs"], grads[0] if da else None, kd if da else None, *part["atma"], store)
    # (dB's normalizer half taken off by the launches: `grads` given; the parameter flows at the pass's end)
    st["norm"].setdefault(src, []).append((layer, info, (fa, fb), lz, grads, (table, first, kids), grads is not None))
    st["done"].add(info.ns)


def _pass_end_if_done(st, mod, node_flows, node_mars, params, param_flows, denom_param_flows, precision, batch,
                      kwargs) -> None:
    """The pass's end where every node vector its forward ran has had its backward: every source's products, all of its
    copies at once (each source's own parameterization: its rank, whether it keeps a denominator), then the gradients
    in the storage's layout. A query's backward (no parameter flows, no gradients) owes none of them, and a decoder session's
    may go through node vectors whose forward ran under tensors staged earlier: nothing of those is in this pass's `z`."""
    if len(st["done"]) == len(st["ran"]):
        for src, copies in st.pop("norm").items():
            own = copies[0][0].parameterization
            denom = param_flows is not None and denom_param_flows is not None and own.apply_z_correction
            grads = any(c[4] is not None and not c[6] for c in copies)          # (dB's normalizer half still owed)
            if param_flows is None and not grads:
                continue
            _end_of_pass(mod, st["z"][src], copies, node_flows, node_mars, params, param_flows, denom_param_flows,
                         denom, grads, precision, batch, lambda t: _inner(kwargs, t))
        st["norm"] = dict()
        _flush_grads(st)                                                 # (the gradients: in the storage's layout)


_STAGED = None


def _staged_type():
    """`StagedExternalParams` (imported when first asked for)"""
    global _STAGED
    if _STAGED is None:
        from pyjuice.layer.parameterized_sum_layer import StagedExternalParams
        _STAGED = StagedExternalParams
    return _STAGED


def _layer_settled_forward(layer, node_mars, element_mars, params, propagation_alg, op_params, kwargs) -> bool:
    """The layer's settled forward (`ParameterizedSumLayer._settled_forward`, put on it where a forward took the
    one-launch arm): what its full path -- the layer's checks, `LowRank.forward_layer`, `forward` -- does at a call
    the layer's record answers (`_forward_settled`), True; else False, nothing done but the pass's normalizers (which
    the full path makes alike). The layer's checks: the algorithm, whole partitions, its one node vector's tensors
    staged and supplied; the copy of the parameters set in the call's options as the full path sets it."""
    fast = layer.__dict__.get("_lrv_fw_fast")
    if fast is None or propagation_alg != "LL" or kwargs.get("partition_runs") is not None:
        return False
    staged = kwargs.get(_EXTERNAL_PARAMS_KWARG)
    if not isinstance(staged, _staged_type()):
        return False
    info = fast[1]
    tensors = staged.get(info.ns)
    desc = layer.parameterization
    if tensors is None or not serves(desc, layer, node_mars, element_mars):
        return False
    if op_params is not None:
        kwargs["op_params"] = op_params                 # (`ParameterizedSumLayer.forward`'s: its own options)
    return _forward_settled(desc, layer, fast, [(info, tensors)], node_mars, element_mars, params, kwargs,
                            kwargs.get("stream_children"), op_params)


def _layer_settled_backward(layer, node_flows, element_flows, node_mars, element_mars, params, param_flows,
                            denom_param_flows, propagation_alg, op_params, kwargs) -> bool:
    """The layer's settled backward (`ParameterizedSumLayer._settled_backward`, put on it where a backward took the
    one-launch branch): what its full path does at a call its record (`_lrv_bw_fast`) answers -- the layer's checks
    (the algorithm, whole partitions, flows neither modified in place nor negated) and the hooks' (log-space flows, the
    forward through the virtual batch at this batch), the layer's settings for the call (its gated call, the product
    layer below, the copy of the parameters), the deferral's side stream joined --, then `backward`'s one-launch
    branch and the pass's end where it is its last layer; True. Else False, nothing done: another batch, device or
    product layer, the copy given or not, the stream plan made again, the tensors not the staging's or not those the
    layer's forward ran with."""
    rec = layer.__dict__.get("_lrv_bw_fast")
    if rec is None or propagation_alg != "LL" or kwargs.get("partition_runs") is not None or \
            kwargs.get("allow_modify_flows", False) or kwargs.get("negate_pflows", False) or \
            not kwargs.get("logspace_flows", False):
        return False
    sig, info, plan, shift, K = rec
    batch = node_mars.size(1)
    state = layer.__dict__.get("_lr_state")
    if not (isinstance(state, tuple) and state[1] == batch):
        return False
    staged_t = _staged_type()
    staged, gviews = kwargs.get(_EXTERNAL_PARAMS_KWARG), kwargs.get(_EXTERNAL_PARAMS_GRAD_KWARG)
    if not isinstance(staged, staged_t) or (gviews is not None and not isinstance(gviews, staged_t)):
        return False
    tensors = staged.get(info.ns)
    sc = kwargs.get("stream_children")
    op = op_params if op_params is not None and layer.__dict__.get("_reads_param_operands", False) else None
    sid = None if sc is None else id(sc[0])
    if tensors is None or (sc is not None and not fuses_bk()) or \
            sig != (batch, node_mars.get_device(), sid, op is not None, FUSED_STREAM_BK) or \
            (op is None and params.dtype != torch.bfloat16):            # (no copy to read: the full path's other branch)
        return False
    dev = node_mars.device
    if layer.__dict__.get("_lrv_stream_bk", _NO_PLANS).get((dev, sid, batch)) is not plan or \
            not _forward_ran(_pass(kwargs), info.ns):
        return False
    # (the layer's settings for the call, the side stream, a recording around it failed: `ParameterizedSumLayer.backward`'s)
    layer.__dict__.update(_bk_gated_call = True, _bk_stream_children = sc, _bk_op_params = op)
    from pyjuice.layer import deferred_par
    deferred_par.join_side(dev)
    lp = _launch_plans()
    if lp.LaunchPlans.nested():
        lp.LaunchPlans.fail()
    # (`backward`'s one-launch branch)
    st = _pass(kwargs)
    flows = st.get("flows")
    if flows is None or flows() is not node_flows or info.ns in st["done"]:
        st.update(done = set(), norm = dict(), flows = weakref.ref(node_flows))
        st.pop("inner_grads", None)                                     # (a backward again: its own gradients)
    kd = _kept(layer, _twin(layer)[0], batch * K, dev)
    if op is None:
        op = params                                                     # (bf16: checked above)
    _om_backward(layer, plan, info, tensors, None if gviews is None else gviews.get(info.ns), st, kd, op, node_flows,
                 element_flows, node_mars, element_mars, param_flows, sc, gviews, getattr(gviews, "fresh", False), K,
                 batch, dev, shift)
    _pass_end_if_done(st, _module(), node_flows, node_mars, params, param_flows, denom_param_flows,
                      kwargs.get("precision", "auto"), batch, kwargs)
    return True


_LAUNCH_PLANS = None


def _launch_plans():
    """`pyjuice.utils.launch_plans` (imported when first asked for)"""
    global _LAUNCH_PLANS
    if _LAUNCH_PLANS is None:
        from pyjuice.utils import launch_plans
        _LAUNCH_PLANS = launch_plans
    return _LAUNCH_PLANS


def backward(desc, layer, ns_tensors, ns_grad_tensors, node_flows, element_flows, node_mars, element_mars, params,
             param_flows, denom_param_flows, kwargs, stream_children = None) -> None:
    """`stream_children`: None, or the product group below's `(table, first_row)` -- its forward (the recompute of
    `element_mars`) and its backward not run: the virtual child values are formed from the products' children's node
    values, and each element's flow is written as its two children's node flows, `element_flows` not touched."""
    mod, K, batch, dev = _module(), desc.rank, node_mars.size(1), node_mars.device
    cols = batch * K
    twin, shift = _twin(layer)
    precision = kwargs.get("precision", "auto")
    want_denom = param_flows is not None and denom_param_flows is not None and desc.apply_z_correction

    # Another backward of the same pass: a node vector's again, or one into other flows -- the circuit times its fused
    # backward on scratch flows before the pass's own (`TensorCircuit._stream_fusion_bk_groups`)
    st = _pass(kwargs)
    flows = st.get("flows")
    if flows is None or flows() is not node_flows or any(info.ns in st["done"] for info, _ in ns_tensors):
        st.update(done = set(), norm = dict(), flows = weakref.ref(node_flows))
        st.pop("inner_grads", None)                                     # (a backward again: its own gradients)

    kd = _kept(layer, twin, cols, dev)                                  # (the forward's: dLL / dA_r = f D_r)
    # The one-launch backward where it serves: dA from the kept responsibilities, then the data half's element flows (as
    # the products' children's node flows where the product layer below is fused in) and dB's data part in one launch
    # -- no virtual buffers
    op = layer.__dict__.get("_bk_op_params")
    op = op if op is not None else (params if params.dtype == torch.bfloat16 else None)
    plan = _stream_plan_bk(desc, layer, twin, ns_tensors[0][0], node_mars, stream_children, dev) \
        if FUSED_STREAM_BK and len(ns_tensors) == 1 and op is not None and _forward_ran(st, ns_tensors[0][0].ns) else None
    # (gradient destinations the circuit did not zero -- `fresh`, `StagedExternalParams.claim`: each one's first
    # writer here stores into all of it, or zeroes it before adding)
    gviews = kwargs.get(_EXTERNAL_PARAMS_GRAD_KWARG)
    fresh = getattr(gviews, "fresh", False)
    if plan is not None:
        (info, tensors), grads = ns_tensors[0], ns_grad_tensors[0]
        _om_backward(layer, plan, info, tensors, grads, st, kd, op, node_flows, element_flows, node_mars, element_mars,
                     param_flows, stream_children, gviews, fresh, K, batch, dev, shift)
        # (settled: the layer's next such call from a record -- `_layer_settled_backward`)
        layer.__dict__["_lrv_bw_fast"] = ((batch, node_mars.get_device(),
                                          None if stream_children is None else id(stream_children[0]),
                                          layer.__dict__.get("_bk_op_params") is not None, FUSED_STREAM_BK),
                                         info, plan, shift, K)
        layer.__dict__["_settled_backward"] = _layer_settled_backward
    else:
        if fresh:                                                       # (the pass's end adds the scratch into them)
            for grads in ns_grad_tensors:
                gviews.init_grads(grads)
        bufs = _buffers(node_mars, element_mars, cols, "bw", twin._layer_nid_range)
        _backward_data(desc, layer, twin, shift, ns_tensors, ns_grad_tensors, node_flows, element_flows, node_mars,
                       element_mars, params, param_flows, kwargs, stream_children, bufs, kd, st, mod, K, batch, dev,
                       precision)

    _pass_end_if_done(st, mod, node_flows, node_mars, params, param_flows, denom_param_flows, precision, batch, kwargs)
    return None


def _backward_data(desc, layer, twin, shift, ns_tensors, ns_grad_tensors, node_flows, element_flows, node_mars,
                   element_mars, params, param_flows, kwargs, stream_children, bufs, kd, st, mod, K, batch, dev,
                   precision) -> None:
    """The plain path of a layer's backward's data half: the virtual child values and node flows (and dA), the plain
    backward on the twin, the element flows (and dB's data part)."""
    from pyjuice.layer.sum_layer import SumLayer

    vectors = []
    for (info, tensors), grads in zip(ns_tensors, ns_grad_tensors):
        fa, fb = _inner(kwargs, tensors)                                 # (the plain kernels' layout)
        grads = _inner_grads(kwargs, grads)
        rows = desc._geometry(layer, info, dev)["rows"]
        lz = _lz(layer, info, batch, dev)
        vectors.append((info, tensors, fa, fb, grads, rows, lz))
        grad_a = None if grads is None else grads[0]
        if stream_children is None:
            mod.lowrank_backward_pre(bufs["vem_d"], element_mars, fb, rows, bufs["vnf_d"], node_flows, node_mars, fa,
                                     lz, kd, grad_a, info.nid_start, info.nid_start - shift, info.ns.num_nodes, K)
        else:
            mod.lowrank_backward_pre_fused(bufs["vem_d"], stream_children[0], stream_children[1], fb, rows,
                                           bufs["vnf_d"], node_flows, node_mars, fa, lz, kd, grad_a, info.nid_start,
                                           info.nid_start - shift, info.ns.num_nodes, K)

    # (the parameter flows: one matrix product at the pass's end where the product layer is fused in: its children's
    # values are still at hand then)
    twin.__dict__["_reads_param_operands"] = layer.__dict__.get("_reads_param_operands", False)
    SumLayer.backward(twin, bufs["vnf_d"], bufs["vef_d"], bufs["zero"], bufs["vem_d"], params,
                      param_flows = param_flows if stream_children is None else None, logspace_flows = True,
                      precision = precision, op_params = layer.__dict__.get("_bk_op_params"))

    for info, tensors, fa, fb, grads, rows, lz in vectors:
        grad_b = None if grads is None else grads[1]
        if stream_children is None:
            mod.lowrank_collapse_bw(element_flows, bufs["vef_d"], rows, grad_b, K)
        else:
            mod.lowrank_collapse_bw_fused(node_flows, bufs["vef_d"], rows, stream_children[0], stream_children[1],
                                          grad_b, K)
        st["norm"].setdefault(_source(info.ns), []).append(
            (layer, info, tensors, lz, grads,
             None if stream_children is None else (stream_children[0], stream_children[1], None), False))
        st["done"].add(info.ns)

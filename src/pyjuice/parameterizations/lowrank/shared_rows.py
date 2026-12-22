"""
The shared-rows kernels of :class:`~pyjuice.parameterizations.low_rank.LowRank`'s `"exp_sum"` form
(`kernels/c/lowrank_shared_rows.cu`): a layer whose samples read their factors through `external_params_rows` -- several
samples a row of the tensors -- each with its own prior over the children (`child_log_prior`), and whose node vectors may read
one slice of a group together (an entry of several nodes, `TensorCircuit.register_external_params_group`). The work a
row's factors alone determine -- the `[M, N]` logits `log theta + A B` of a (row, slice) -- is made ONCE and serves every
sample that reads the row and every node vector that reads the slice.

The logits from fp16 MMAs: at the default precision of the fp16-ROUNDED factors (A' = fl16(log2 e A), B' = fl16(B): one
MMA a k16), as the default precision's fused kernels (`lowrank_exp_sum_h.cu`) take them; at `precision = "fp32"` of the
factors split hi + lo (three MMAs a k16: ~2^-22 a factor). `dA`, `dB` from G split hi + lo too (fp16 each: ~2^-22 of G
-- a probability -- and 11 more bits of range than one fp16) with the factors' hi parts, A's lo part too at "fp32" (and
B's, `LowRank(grad_precision = "fp32")`: dA at fp32's accuracy too); every probability-space sum fp32:

* forward: a CTA an item (a row, up to `QF` of its samples) of a family -- the logits chunk by chunk of the children, each
  row's terms times each sample's factors on the children, summed in fp32; A', B' kept (fp16) for the backward. The
  samples' terms `c' = log2 e C`, `U_v = log2 e x_v + c'` are made from C and the children's values read in place
  (`DIRECT`) where those are a source's runs or the layer has one chunk of children, and their table `U` written for the
  backward as they are; else the table is made first by a kernel of its own (the circuit's rows turned through shared
  memory) -- the same numbers either way;
* backward: a CTA a (chunk of `BTN` children, family, run of rows) -- each sample's edge flows `q` and `f theta_b` exactly
  (an exponential each), their signed difference G -> `dA` (the chunk's part added), `dB` (the chunk's own), the child
  term's gradient and the element flows; F+ and W (`f g / Z`, `F- / theta`) of the samples the call's
  `param_flows_mask` holds, a sample of negative sign (`LL_SIGNS_KWARG`) with its phases exchanged, summed over the run.
  The samples' node terms and each row's gradient bound are made first by kernels of their own, or, for a layer of one
  chunk of children (`ONE_LAUNCH`), by the backward kernel itself -- the same numbers either way. The gradient through the
  nodes' masses, where the weights above have them (`TensorCircuit.register_child_mass`), comes from the same logits: a
  build of its own of that backward (`MASS_TERMS`), whose samples' shares of a mass are one matrix an item times two
  vectors a sample -- two multiply-adds an edge and sample, no exponential.

A FAMILY is the node vectors of a layer that read one slice (the same tensors) and one run of parameters; its members
differ in their children's values (and their own flows). The kernels take up to `VMAX` members a family.
"""

from __future__ import annotations

import torch
from typing import Optional

#: Members of one family the kernels take (node vectors reading one slice)
VMAX = 2
#: Samples an item of the forward, of the backward; children a CTA of the backward (the kernels' constants)
QF, QB, BTN = 5, 10, 64
#: The backward's CTAs: about this many waves of the device's SMs (two CTAs an SM; each a run of rows: F+ and W added
#: once a run)
BW_WAVES = 16
#: The family table (int64, a row a family): each low-rank term's fields (`TF_N` of them, term t's from `t * TF_N`: its
#: tensors and their row strides, its rank, its `B`'s columns, its `child_columns` -- 0: none -- and its gradients'
#: destinations), up to `NTERM` terms (`LowRank`'s `terms`; without: one, `(A, B)`), then the family's (`T_*`)
TF_A, TF_AS, TF_B, TF_BS, TF_K, TF_W, TF_MAP, TF_GA, TF_GAS, TF_GB, TF_GBS = range(11)
TF_N, NTERM = 11, 2
T_C, T_CS, T_P0, T_NV, T_NID0, T_NID1, T_CR0, T_CR1 = range(NTERM * TF_N, NTERM * TF_N + 8)        # the inputs
T_GC, T_GCS = range(NTERM * TF_N + 8, NTERM * TF_N + 10)                                       # dC's destination
T_PF, T_DN0, T_DN1 = range(NTERM * TF_N + 10, NTERM * TF_N + 13)                               # the statistics' runs
F_STRIDE = NTERM * TF_N + 13
#: ... and, in the table of the backward that takes them, its samples' log masses and the gradients with respect to those
#: (`[B, M]`, each with its row stride)
T_LM, T_LMS, T_DM, T_DMS = range(F_STRIDE, F_STRIDE + 4)
#: ... its words a family and sample beside the node terms (their factors, 68; an item's scales, 64)
MASS_WORDS = 132

#: The kernels serve where they can (`serves`); off, the torch passes
ENABLED = True
#: The children's values read in place by the forward where they can be (a source's runs, one chunk of children: `_direct`);
#: off, the table `U` made first always (the same numbers: an A / B switch)
DIRECT = True
#: The backward of a layer of one chunk of children without a term read through a map in ONE launch: its node terms and each
#: row's gradient bound made by the backward kernel itself, each row's dA first written by it -- no `sr_bw_init_kernel`, no
#: `sr_terms_kernel`; off, those first (the same numbers: an A / B switch)
ONE_LAUNCH = True
#: The gradient through the nodes' masses added by the backward kernel (a build of its own: `_mass_module`); off, by torch after
#: it (`_BackwardMixin._add_mass_terms`): the same but for rounding
MASS_TERMS = True

_MOD, _MASS_MOD = [], []


def _module():
    """The CUDA module (`kernels/c/lowrank_shared_rows.cu`), or None where it cannot be built."""
    if not _MOD:
        from .kernels.c import get_shared_rows_module
        _MOD.append(get_shared_rows_module())
    return _MOD[0]


def _mass_module():
    """The build of the backward that takes the nodes' masses, or None where it cannot be made."""
    if not _MASS_MOD:
        from .kernels.c import get_shared_rows_mass_module
        _MASS_MOD.append(get_shared_rows_mass_module())
    return _MASS_MOD[0]


def _inner_ok(t: torch.Tensor, align: int = 16) -> bool:
    """float32 on a GPU, every axis past the batch contiguous (a slice of a group's concatenation is), `align`-byte
    aligned with a batch stride of whole `align`-byte pieces (the kernels' copies: 16 bytes, a term's `B` read through
    its `child_columns` 4)."""
    if t.dtype != torch.float32 or not t.is_cuda:
        return False
    sz, st = t.shape, t.stride()
    exp = 1
    for d in range(t.dim() - 1, 0, -1):
        if sz[d] > 1 and st[d] != exp:
            return False
        exp *= sz[d]
    return t.data_ptr() % align == 0 and (sz[0] <= 1 or st[0] % (align // 4) == 0)


def _factors_ok(desc, tensors) -> bool:
    """The factors' tensors as the kernels read them (`_inner_ok`; a term's `B` read through its `child_columns`
    4-byte aligned) -- at most `NTERM` terms, a first term's rank a multiple of 4 where there is a second -- and `C`."""
    if desc.terms is None:
        ok = _inner_ok(tensors[0]) and _inner_ok(tensors[1])
    else:
        if len(desc.terms) > NTERM or (len(desc.terms) > 1 and desc.terms[0].rank % 4 != 0):
            return False
        ok = all(_inner_ok(tensors[2 * t]) and _inner_ok(tensors[2 * t + 1], 16 if term.child_columns is None else 4)
                 for t, term in enumerate(desc.terms))
    return ok and (not desc.child_log_prior or _inner_ok(tensors[desc.prior_slot]))


def _families(desc, layer, ns_tensors, device) -> list:
    """The layer's node vectors grouped by what makes a tile: the tensors they read (a slice: the factors, `C` where they
    lie) and their parameters' run -> `[[(ns_info, tensors, geo), ...], ...]`, in the layer's order."""
    fams, order = {}, []
    nfac = desc.num_factor_slots
    for ns_info, tensors in ns_tensors:
        geo = desc._geometry(layer, ns_info, device)
        key = tuple(t.data_ptr() for t in tensors[:nfac]) + tuple(tuple(t.shape) for t in tensors[:nfac]) + \
            (tensors[desc.prior_slot].data_ptr() if desc.child_log_prior else 0, geo["p0"])
        if key not in fams:
            fams[key] = []
            order.append(key)
        fams[key].append((ns_info, tensors, geo))
    return [fams[k] for k in order]


def _one_place(a, b) -> bool:
    """Whether two node vectors' gradient destinations (a tensor a slot; None: no one asked for it) are the same memory."""
    return a is b or (a is not None and b is not None and all(s.data_ptr() == t.data_ptr() for s, t in zip(a, b)))


def _general(desc) -> bool:
    """Whether the kernels take the factors' general form (`TT`): two terms, or a term read through its
    `child_columns`; else the code of one pair `(A, B)` alone."""
    return desc.terms is not None and (len(desc.terms) > 1 or any(t.child_columns is not None for t in desc.terms))


def _terms(kwargs) -> int:
    """The logits' fp16 terms: 3 (hi + lo parts) at `precision = "fp32"`, else 1 (the rounded factors)."""
    return 3 if kwargs.get("precision", "auto") == "fp32" else 1


def serves(desc, layer, ns_tensors, node_mars, element_mars, params, kwargs, grads = None, fold = None) -> bool:
    """Whether the shared-rows kernels take the layer's pass: float32 buffers and parameters on a GPU, every node
    vector's parameters block-major in one run (`grid`) reaching every child, its children reached by it alone, its
    tensors float32 (`_inner_ok`), at most `VMAX` node vectors a family, one shape across the families (M <= 64 nodes,
    rank <= 64 -- a multiple of 4 at "fp32" --, children a multiple of 4); a backward with gradients (``grads``: the node
    vectors' destinations, None where no one asked) folds them into the rows of a map, and a family's members have one
    destination (its gradient is made whole); the module built."""
    if not ENABLED or not node_mars.is_cuda or node_mars.dtype != torch.float32 or element_mars.dtype != torch.float32 \
            or params.dtype != torch.float32:
        return False
    from .forward import _rows_kwarg
    if kwargs.get(_rows_kwarg()) is not None and grads is not None and fold is None:
        return False                                            # (a gradient a sample through a map: the torch pass)
    dev = node_mars.device
    if not desc._kids_own(layer, dev):
        return False
    dsts = None if grads is None else {id(info.ns): g for (info, _), g in zip(ns_tensors, grads)}
    shape = None
    for fam in _families(desc, layer, ns_tensors, dev):
        if len(fam) > VMAX:
            return False
        if dsts is not None and len(fam) > 1:                   # (the same tensors, given to nodes one by one)
            first, *rest = (dsts[id(info.ns)] for info, _, _ in fam)
            if not all(_one_place(first, g) for g in rest):
                return False
        for ns_info, tensors, geo in fam:
            if geo["grid"] is None or not geo["full"]:
                return False
            if not _factors_ok(desc, tensors):
                return False
            sh = (geo["M"], geo["N"], desc.rank, geo["grid"][2:])
            if shape is None:
                shape = sh
            elif sh != shape:
                return False
    if shape is None or shape[0] > 64 or shape[2] > 64 or shape[1] % 4 != 0 or (_terms(kwargs) == 3 and shape[2] % 4):
        return False
    return _module() is not None


def _plan(kwargs, rows, B: int, ext: int, device) -> tuple:
    """The pass's samples' plan `(order [B], pos [B], R, items_fw, items_bw, rstart [R + 1])`: the samples sorted by the row
    they read (the map; none: each its own row), the order's inverse, the kernels' work lists and each row's first place in
    the order -- made once a pass (kept on the pass's staged external tensors: every layer of the pass reads the same map),
    without a host sync."""
    from .forward import _staged
    holder = _staged(kwargs)
    key = (B, ext, None if rows is None or rows.is_inference() else rows._version)
    if holder is not None:
        got = holder.__dict__.get("_sr_plan")
        if got is not None and got[0] is rows and got[1] == key:
            return got[2]
    if rows is None:
        order = torch.arange(B, device = device, dtype = torch.int64)
        rstart = torch.arange(B + 1, device = device, dtype = torch.int64)
        R = B
    else:
        order = torch.argsort(rows, stable = True)
        rstart = torch.zeros(ext + 1, dtype = torch.int64, device = device)
        rstart[1:].index_add_(0, rows, torch.ones_like(rows))
        torch.cumsum(rstart, 0, out = rstart)
        R = ext
    pos = torch.empty(B, dtype = torch.int64, device = device)
    itf = torch.empty(R + B // QF + 1, 4, dtype = torch.int32, device = device)
    itb = torch.empty(R + B // QB + 1, 4, dtype = torch.int32, device = device)
    _module().sr_items(rstart, R, itf, QF, itb, QB, order, pos)
    plan = (order, pos, R, itf, itb, rstart)
    if holder is not None:
        holder.__dict__["_sr_plan"] = (rows, key, plan)
    return plan


def _table(desc, layer, fams, device, grads = None, param_flows = None, denom = None, masses = None):
    """The family table (`F_STRIDE` int64 a family, built as Python lists: one copy to the GPU) and the members'
    children's rows `[sum N]`, in the members' order -- which is the call's: node vectors given the same tensors are one
    family -- (kept on the layer an order). ``masses``: a family's `(log masses, the gradient with respect to them)` or None,
    in four fields more."""
    rows_cat, rows_at = [], 0
    offs = desc._denom_offsets(layer) if denom is not None else None
    tab = []
    terms = desc.terms or (None,)
    for fam in fams:
        ns_info, tensors, geo = fam[0]
        row = [0] * F_STRIDE
        g = grads[len(tab)] if grads is not None else None
        for t, term in enumerate(terms):                                # (each term's tensors; without `terms`, (A, B))
            A, Bm, o = tensors[2 * t], tensors[2 * t + 1], t * TF_N
            row[o + TF_A], row[o + TF_AS] = A.data_ptr(), A.stride(0)
            row[o + TF_B], row[o + TF_BS] = Bm.data_ptr(), Bm.stride(0)
            row[o + TF_K], row[o + TF_W] = A.size(2), Bm.size(2)
            if term is not None and term.child_columns is not None:
                row[o + TF_MAP] = term.columns_on(device, torch.int32).data_ptr()
            if g is not None:
                row[o + TF_GA], row[o + TF_GAS] = g[2 * t].data_ptr(), g[2 * t].stride(0)
                row[o + TF_GB], row[o + TF_GBS] = g[2 * t + 1].data_ptr(), g[2 * t + 1].stride(0)
        if desc.child_log_prior:
            row[T_C], row[T_CS] = tensors[desc.prior_slot].data_ptr(), tensors[desc.prior_slot].stride(0)
        row[T_P0], row[T_NV] = geo["p0"], len(fam)
        for v, (info_v, _, geo_v) in enumerate(fam):
            row[T_NID0 + v], row[T_CR0 + v] = info_v.nid_start, rows_at
            rows_cat.append(geo_v["rows"])
            rows_at += geo_v["N"]
        if len(fam) == 1:
            row[T_NID1], row[T_CR1] = row[T_NID0], row[T_CR0]
        if g is not None and desc.child_log_prior:
            row[T_GC], row[T_GCS] = g[desc.prior_slot].data_ptr(), g[desc.prior_slot].stride(0)
        if param_flows is not None:
            row[T_PF] = ns_info.ns._param_flow_range[0] + geo["grid"][0]
        if offs is not None:
            for v, (info_v, _, geo_v) in enumerate(fam):
                row[T_DN0 + v] = offs[id(info_v.ns)][0] + geo_v["grid"][0]
        if masses is not None:
            mass = masses[len(tab)]
            row += [0] * 4 if mass is None else [mass[0].data_ptr(), mass[0].stride(0), mass[1].data_ptr(), mass[1].stride(0)]
        tab.append(row)
    kept, order = layer.__dict__.setdefault("_sr_crow", {}), (device, tuple(id(info.ns) for fam in fams for info, _, _ in fam))
    crow = kept.get(order)
    if crow is None:
        crow = kept[order] = torch.cat(rows_cat).to(device = device, dtype = torch.int64)
    return torch.tensor(tab, dtype = torch.int64, pin_memory = True).to(device, non_blocking = True), crow


_SMS = {}


def _sms(device) -> int:
    """The device's SM count (asked once a device)."""
    n = _SMS.get(device.index)
    if n is None:
        n = _SMS[device.index] = torch.cuda.get_device_properties(device).multi_processor_count
    return n


def _sizes(desc, fams):
    """`(M, N, K, Nb, cbs, bs)`: the families' common shape and parameter grid."""
    _, _, geo = fams[0][0]
    _, _, Nb, cbs, bs = geo["grid"]
    return geo["M"], geo["N"], desc.rank, Nb, cbs, bs


def _node_rows(layer, crow: torch.Tensor, children):
    """The node rows of the members' children (`crow`, element rows) where they are products of one child (``children``,
    the product group below handed over: `(table, first_row)`) -- each product's value its child's, its flow its
    child's -- else None: products of two, or a row the group does not hold. Made once a table (one sync)."""
    table, first = children
    if table.size(1) != 1:
        return None
    hit = layer.__dict__.get("_sr_node_rows")
    if hit is not None and hit[0] is table and hit[1] is crow:
        return hit[2]
    rel = crow - first
    inside = (rel >= 0) & (rel < table.size(0))
    nodes = table[:, 0].to(torch.int64)[rel.clamp(0, table.size(0) - 1)]
    nodes = nodes if bool((inside & (nodes > 0)).all()) else None
    layer.__dict__["_sr_node_rows"] = (table, crow, nodes)
    return nodes


def _source_offsets(layer, crow: torch.Tensor, children, source):
    """The members' children's offsets in a sample's row of ``source`` (`children_source`: `(src, row_stride, offsets,
    first_node)`, `Distribution.value_source`) where the product group below (``children``) is of one child a product
    and every member's child is a node of the source's layer -- the kernels then read the source (`sr_em`'s source
    mode) --, else None. Made once a (row table, source's offsets) pair (one sync)."""
    nodes = _node_rows(layer, crow, children)
    if nodes is None:
        return None
    offs, lo = source[2], source[3]
    hit = layer.__dict__.get("_sr_source_offsets")
    if hit is not None and hit[0] is nodes and hit[1] is offs:
        return hit[2]
    rel = nodes - lo
    soff = offs[rel.clamp(0, offs.numel() - 1)].contiguous() if bool(((rel >= 0) & (rel < offs.numel())).all()) else None
    layer.__dict__["_sr_source_offsets"] = (nodes, offs, soff)
    return soff


def _direct(layer, kids: torch.Tensor, rows_of: torch.Tensor, stride: int, N: int, NP: int) -> int:
    """How the forward reads the children's values: 1 in place from a source (``stride`` > 0) whose every member's children
    are a run of a sample's row, at an even offset of an 8-byte aligned row (the kernels' pairs: checked once a table of
    offsets, one sync); 2 in place from the circuit's rows, for a layer of one chunk of children (64 a sample: a value a
    row); 0 through the table `U` made first (`sr_em_kernel`: a wider layer's rows, turned through shared memory)."""
    if not DIRECT:
        return 0
    if stride == 0:
        return 2 if NP == BTN else 0
    if stride % 2 or kids.data_ptr() % 8:
        return 0
    hit = layer.__dict__.get("_sr_runs")
    if hit is None or hit[0] is not rows_of:
        o = rows_of.view(-1, N)
        runs = bool(((o - o[:, :1]) == torch.arange(N, device = o.device)).all()) and bool((o[:, 0] % 2 == 0).all())
        hit = layer.__dict__["_sr_runs"] = (rows_of, runs)
    return 1 if hit[1] else 0


def forward(desc, layer, ns_tensors, node_mars, element_mars, params, kwargs, children = None, source = None) -> None:
    """The layer's node values and each node vector's `log Z` (`_lr_state`, `[B, M]`: one tensor for a family's members);
    what the backward reads kept on the layer (`_lr_shared`). ``children``: the product group below handed over
    (`stream_children`, its forward not run): products of one child read as their child's node values through the row
    table (`_node_rows`), else formed first. ``source``: their children's values in a tensor of the call
    (`children_source`, the input layer below not run): read there (`_source_offsets`), else the products' values formed
    from it."""
    from .forward import _rows_kwarg
    mod = _module()
    dev = node_mars.device
    B = node_mars.size(1)
    fams = _families(desc, layer, ns_tensors, dev)
    F = len(fams)
    rows = kwargs.get(_rows_kwarg())
    order, pos, R, itf, itb, rstart = _plan(kwargs, rows, B, fams[0][0][1][0].size(0), dev)
    tab, crow = _table(desc, layer, fams, dev)
    kids, rows_of = element_mars, crow                          # (the children's values: their buffer, its rows)
    stride = 0                                                  # (> 0: the values from a source, a sample's row)
    if children is not None and source is not None:
        soff = _source_offsets(layer, crow, children, source)
        if soff is None:
            from pyjuice.layer.fused_children import form_elements_source
            form_elements_source(element_mars, node_mars, children, source)
        else:
            kids, rows_of, stride = source[0], soff, source[1]
    elif children is not None:
        nodes = _node_rows(layer, crow, children)
        if nodes is None:
            from pyjuice.layer.fused_children import form_elements
            form_elements(element_mars, node_mars, children)
        else:
            kids, rows_of = node_mars, nodes
    M, N, K, Nb, cbs, bs = _sizes(desc, fams)
    KP = 32 if K <= 32 else 64
    NP = -(-N // BTN) * BTN
    vdir = _direct(layer, kids, rows_of, stride, N, NP)
    LT = torch.empty(F, 64, NP, dtype = torch.float32, device = dev)
    U = torch.empty(F, VMAX + 1, B, NP, dtype = torch.float32, device = dev)
    MX = torch.empty(F * 3 * B, dtype = torch.int32, device = dev)
    LZ = torch.empty(F, B, M, dtype = torch.float32, device = dev)
    terms = _terms(kwargs)
    # (the factors' fp16 copies for the backward: A' -- its hi and lo parts at three terms --, one term's B')
    AP = torch.empty(R, F, 2 if terms == 3 else 1, 64, KP, dtype = torch.float16, device = dev)
    BP = torch.empty(R, F, KP, NP, dtype = torch.float16, device = dev) if terms == 1 else None
    mod.sr_forward(tab, itf, order, pos, params, kids, rows_of, node_mars, LZ, LT, U, MX, AP, BP, B, M, N, NP, K, F,
                   Nb, cbs, bs, KP, terms, _general(desc), src_stride = stride, direct = vdir > 0)
    state = layer.__dict__["_lr_state"] = dict()
    layer.__dict__["_lr_h"] = dict()
    for f, fam in enumerate(fams):
        for ns_info, _, _ in fam:
            state[id(ns_info.ns)] = LZ[f]
    layer.__dict__["_lr_shared"] = (order, pos, R, itb, LZ, LT, U, MX, AP, BP, rows, NP, KP, terms, rstart)


def _mass_terms(fams, grads, gviews) -> Optional[list]:
    """The gradients through the families' masses that the kernels add (`MassTerm`; `StagedExternalParams.child_mass_terms`),
    marked so: a family's `(log masses, the gradient with respect to them)`, `[B, M]` each, or None; None where there is none
    at all. One term a family -- the one source of several targets has more: the others stay for
    `_BackwardMixin._add_mass_terms`."""
    terms = getattr(gviews, "child_mass_terms", None)
    if not (terms and MASS_TERMS) or _mass_module() is None:
        return None
    read = lambda t: t if t.dtype == torch.float32 and t.stride(1) == 1 else t.float().contiguous()
    masses = []
    for fam, g in zip(fams, grads):
        term = None if g is None else next((t for info, _, _ in fam for t in terms.get(info.ns, ()) if not t.added), None)
        masses.append(None if term is None else (read(term.log_mass), read(term.flows())))
        if term is not None:
            term.added = True
    return masses if any(mass is not None for mass in masses) else None


def backward(desc, layer, ns_tensors, ns_grad_tensors, node_flows, element_flows, node_mars, element_mars, params,
             param_flows, denom_param_flows, kwargs, gviews, fresh, pmask, signs, fold, stream_children = None,
             child_flows: bool = True) -> None:
    """The layer's element flows, the gradients (`dA`, `dB` a row's -- the map's, folded with the signs -- `dC` a sample's
    times its sign) and the statistics (F+, each member's W) of the samples `pmask` holds, a negative one's phases
    exchanged. ``stream_children``: the product group below handed over (its passes not run; its children of one
    parent element each, their log-space flows -inf before): its products' flows stored as their children's node flows
    -- through the row table for products of one child (`_node_rows`), else written as element flows and scattered.
    ``child_flows`` False (with the gradients): the children's flows read by no one -- neither made nor written (the
    kernels' lean variant: `dC` alone from the sums over the nodes)."""
    mod = _module()
    dev = node_flows.device
    B = node_flows.size(1)
    order, pos, R, itb, LZ, LT, U, MX, AP, BP, rows, NP, KP, terms, rstart = layer.__dict__["_lr_shared"]
    fams = _families(desc, layer, ns_tensors, dev)
    F = len(fams)
    by_ns = {id(info.ns): g for (info, _), g in zip(ns_tensors, ns_grad_tensors)}
    grads = [by_ns.get(id(fam[0][0].ns)) for fam in fams]
    want_grads = any(g is not None for g in grads)
    init, masses = False, None
    if want_grads:                                              # (a family's destinations written whole by it where it
        masses = _mass_terms(fams, grads, gviews)
        claims = [gviews.claim(g) for g in grads if g is not None]      # is their first writer: dB, dC stored, dA
        init = all(claims)                                      #  zeroed by the kernels and added into; else added
        if not init:                                            #  into, the freshly claimed ones zeroed first)
            for g, c in zip([g for g in grads if g is not None], claims):
                if c:
                    torch._foreach_zero_(list(g))
        # (the kernels write every family's: one whose gradients no one asked for, into memory no one reads)
        grads = [tuple(torch.empty_like(t) for t in fam[0][1]) if g is None else g for g, fam in zip(grads, fams)]
    want_denom = param_flows is not None and denom_param_flows is not None and desc.apply_z_correction
    tab, crow = _table(desc, layer, fams, dev, grads if want_grads else None, param_flows,
                       denom_param_flows if want_denom else None, masses)
    M, N, K, Nb, cbs, bs = _sizes(desc, fams)
    AL = torch.empty(F, B, 65, 4, dtype = torch.float32, device = dev)
    RH = torch.empty(F, B, 64 if masses is None else MASS_WORDS, dtype = torch.float32, device = dev)
    SCE = torch.empty(F * R, dtype = torch.int32, device = dev)
    n_items = itb.size(0)
    sms = _sms(dev)
    runs = max(1, min(n_items, (2 * BW_WAVES * sms) // max(1, (NP // BTN) * F)))
    run_len = -(-n_items // runs)
    gsign = fold[1] if fold is not None else None
    if gsign is not None and gsign.dtype != torch.float32:
        gsign = gsign.float()
    if signs is not None and signs.dtype != torch.float32:
        signs = signs.float()
    if pmask is not None and pmask.dtype != torch.bool:
        pmask = pmask.bool()
    flows, rows_of, scatter = element_flows, crow, stream_children    # (the children's flows: their buffer, its rows)
    if not child_flows and want_grads:                          # (read by no one: not made)
        flows, scatter = None, None
    elif stream_children is not None:
        nodes = _node_rows(layer, crow, stream_children)
        if nodes is not None:
            flows, rows_of, scatter = node_flows, nodes, None
    # (the exact dA -- B's lo half too -- where the factors are split: `LowRank(grad_precision = "fp32")`)
    xa = want_grads and terms == 3 and getattr(desc, "grad_precision", "auto") == "fp32"
    one = ONE_LAUNCH and NP == BTN and masses is None and \
        not any(t is not None and t.child_columns is not None for t in (desc.terms or ()))
    mod = mod if masses is None else _mass_module()
    mod.sr_backward(tab, itb, run_len, order, pos, params, node_flows, node_mars, rows_of, LZ, LT, U, MX, AL, RH, SCE,
                    AP, BP, gsign, signs, pmask, rows, flows, param_flows, denom_param_flows if want_denom else None,
                    want_grads, init, B, M, N, NP, K, F, R, Nb, cbs, bs, KP, terms, _general(desc), XA = xa, one = one,
                    rstart = rstart)
    if scatter is not None:
        from pyjuice.layer.fused_children import scatter_flows
        scatter_flows(node_flows, element_flows, scatter, crow)

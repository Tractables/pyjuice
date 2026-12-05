"""
STACKED passes of `LowRank(top_k)` sums (`top_k_fused`'s kernels): the work of a pass that no other layer's values
enter, made at once for every sum reading a leaf layer, and each sum's call reduced to the launches of the rest.

A sum node vector's forward is two parts. One reads only its own tensors and the shared parameters: its fp16 factors
(BP), its token rows (E16), theta's tables (LTh) -- the masked samples' slot weights and the work items are its leaf's,
which the leaf's forward made for every position. The other reads the children's values, which the layer before it in
the pass writes: their values over their largest (ev, cmax), then the node values (`tk_sk_kernel`) and, where a backward
may follow, its stash. Where such sums follow one another (a sequence model's positions), the second part alone is on
the chain of layers.

A STACK (`SumStack`) makes the first part for every reading sum of the leaf layer in one launch, into buffers allocated
once along with every buffer the sums' launches write, and keeps each reader's launch arguments in its plan
(`TopKStackPlan`, the sums' module): a reader's forward is one call into the module, `plan.forward(i)` -- two launches,
no tensor made. Where a backward may follow, the backward's own chain-independent operands (fp16 A, theta's backward
tables) are made with them, and a backward that asks for no gradients nor EM statistics (a query's) is one call too,
`plan.backward(i, ...)`; any other backward reads the stack's stash (`SumStack.kept`). A stack is made by the first
reading sum's call of a pass and kept in the leaf's pass cache (`top_k_leaf_fused.pass_cache`: made again by every
forward, so nothing in it outlives the tensors it was made from); it serves the calls of the pass it was made for
(`SumStack.serves`: the same buffers, staged tensors and options). Where no backward follows, its buffers are given back
after every reader's launch -- the unstacked path's footprint between passes -- and a reader called again in the pass
(a decision's trials run sums before it) makes the stack again (`stack_of`). Any other call, and any reader whose
kernels do not serve, takes the unstacked path (`top_k_fused.sum_forward`, `top_k_backward.terms`), the reference the
stack's operands are bit for bit (the same device code).

Where the caller says no backward follows (a query's: `_no_backward`) and the batch is small (`LATENCY`,
`LATENCY_MAX_B`), a stack's forward is its LATENCY mode
(`kernels/c/lowrank_top_k_latency.cuh`): each node's slot sums -- what of the second part no children's value enters --
made with the first part for every reader, in one more launch, and a reader's forward ONE launch (the children's values
into the node values, its chain-free part before the wait for the launch below): the throughput mode's operands and
roundings, its sums reassociated (the children a chunk at a time).

A layer whose node vectors a stack took gets a settled forward and backward (`settled_forward`, `settled_backward`:
`ParameterizedSumLayer`'s contract): its next calls go straight to the pass's stack -- a position's host time is what
the small batches' passes take.

Where the circuit hands a sum layer the product layer group below (`stream_children`: that group's passes not run --
LowRank's `stream_fusion_plan`, `stream_fusion_bk`), a reader's launches read each child's value as its product's (the
node values of its two children, summed: `tk_ev_kernel`) and store each child's flow as its product's children's node
flows (`tk_scatter_ef_kernel`) -- the children's rows composed once a node vector and table
(`top_k_fused.child_pairs`), so the reads are as deep as the element values'.

The readers of a leaf layer are the compile step's (`_resolve_sibling_leaves`: `_sum_readers`).
"""

from __future__ import annotations

from typing import Optional

import torch

from . import top_k_fused, top_k_leaf_fused

#: the stacked passes where they serve; off, every sum's forward takes the unstacked path (`top_k_fused.sum_forward`)
STACKED = True

#: the LATENCY mode of a stack's forward (`kernels/c/lowrank_top_k_latency.cuh`): a position's sums one launch on the
#: chain, their slots' sums made off it -- where the caller says no backward follows (`_no_backward`: a query's that
#: runs none; any other forward may be followed by `backward`, whose recompute is the throughput mode's, rounded its own
#: way) and the batch is at most `LATENCY_MAX_B` samples (the chain latency-bound); else the throughput mode's launches
#: (`tk_sk_kernel`). MEASURED (the Codpula head, 31 positions, RTX PRO 6000): the marginal 30%, 33%, 15%, 9%, 2% faster
#: at 1, 2, 4, 5, 6 samples, 10% slower at 8 -- a position's step never slower, but the slots' sums' launch before the
#: chain (~42 us a sample) outgrows it
LATENCY = True
LATENCY_MAX_B = 6

#: a query's BACKWARD in the latency mode too (`kernels/c/lowrank_top_k_latency.cuh`: `tk_lat_bw_kernel`): where the
#: caller says the backward that follows asks for the node flows alone, in log space (`_flows_only_backward`: a
#: conditional's), the forward keeps no stash -- its latency mode, each step's children's values kept --, the slots'
#: posterior made for the leaf's counts by the backward's first call (one launch), the backward a launch a position
#: (its children's flows from the node flows, the rest made before the wait). Any other backward of that forward
#: recomputes, as after a forward without a stash. MEASURED (the Codpula head, 31 positions, RTX PRO 6000): a
#: conditional of every position 26%, 38%, 32%, 21% faster at 1, 2, 4, 6 samples (b=2 2.38 -> 1.47 ms: host-bound).
LATENCY_BACKWARD = True

_CACHE_KEY = "stack"               # (its entry in the leaf's pass cache: a SumStack, or False -- none serves this pass)
_SETTLED = "_lr_top_k_settled"     # (a layer's record for its settled calls: its node vectors and their leaves)
_SETTLED_NODES = "_lr_top_k_settled_nodes"     # (its node vectors, a frozenset: `graph_safe_call`)

_MODS = {}


def _mods():
    """`(top_k, top_k_backward)` (imported when first asked for: they import this module's)"""
    got = _MODS.get("m")
    if got is None:
        from . import top_k, top_k_backward
        got = _MODS["m"] = (top_k, top_k_backward)
    return got


class SumStack:
    """A pass's stacked forward of the sums reading a leaf layer (the module's notes): its plan, each reader's index in
    it, and what a call must be to be one of its pass."""

    __slots__ = ("plan", "index", "keep", "node_mars", "element_mars", "staged", "emap", "precision", "grad", "alone",
                 "flows", "taken", "left", "persistent", "readers", "ts", "_group_rows", "_forward_q", "scoped")

    def __init__(self, plan, index: dict, keep: bool, node_mars, element_mars, kwargs: dict, persistent: bool = False,
                 readers: tuple = (), ts: tuple = ()):
        top_k = _mods()[0]
        self.plan, self.index, self.keep, self.persistent = plan, index, keep, persistent
        self.readers, self.ts = readers, ts      # (its node vectors in the plan's order, their leaves' places)
        self.node_mars, self.element_mars = node_mars, element_mars
        # (the call's options a stack's launches were made for: `serves`)
        self.staged, self.emap = top_k._staged(kwargs), top_k.external_rows(kwargs)
        self.precision, self.grad = kwargs.get("precision", "auto"), bool(kwargs.get("_grad_enabled", False))
        self.alone = bool(kwargs.get("_no_backward", False))
        self.flows = bool(kwargs.get("_flows_only_backward", False))
        self.taken = set()          # (the readers whose kept operands a backward took: once)
        self.left = set(index.values())     # (the readers not launched yet: where no backward follows, the buffers
                                            #  are given back after the last -- the unstacked forward's footprint)
        self._forward_q = {}
        # (in a `fast_inference` scope the latency mode's buffers are kept past the last reader -- until the next
        #  forward makes its own stack: a conditional draw reads the forward's q, `forward_q`)
        from pyjuice.utils.fast_inference import is_active
        self.scoped = bool(is_active()) and plan.latency()

    def serves(self, node_mars, element_mars, kwargs: dict) -> bool:
        """Whether a call is one of the pass the stack was made for: its buffers, staged tensors, map of rows, options."""
        top_k = _mods()[0]
        return (node_mars is self.node_mars and element_mars is self.element_mars and
                top_k._staged(kwargs) is self.staged and top_k.external_rows(kwargs) is self.emap and
                kwargs.get("precision", "auto") == self.precision and
                bool(kwargs.get("_grad_enabled", False)) == self.grad and
                bool(kwargs.get("_no_backward", False)) == self.alone and
                bool(kwargs.get("_flows_only_backward", False)) == self.flows)

    def takes(self, ns) -> bool:
        """Whether the stack takes the node vector `ns`'s forward: one of its readers, its buffers not given back (after
        every reader's launch where no backward follows: `stack_of` makes the stack again for a later call)."""
        return self.plan is not None and id(ns) in self.index

    def forward(self, ns, pairs = None) -> bool:
        """The node vector `ns`'s forward by its launches (True), or False: the stack does not take it (`takes`).
        `pairs`: the product layer group below handed over (`top_k_fused.child_pairs`: its forward not run), each
        child's value read as its product's."""
        i = self.index.get(id(ns))
        if i is None or self.plan is None:
            return False
        if pairs is None:
            self.plan.forward(i)
        else:
            self.plan.forward(i, pairs)
        self.left.discard(i)
        if not self.left and not self.keep and not self.persistent and not self.scoped:
            self.plan.release()
            self.plan = None
        return True

    def forward_q(self, ns) -> tuple:
        """`TopKStackPlan.lat_q` of the node vector `ns`'s reader -- its forward's slots' weights over their sums and
        E16's shifts, (Q4, Q2, samples, shifts) addresses --, () where the stack has none (no reader of it; its plan's
        buffers given back; not the latency mode). Kept with the stack: its buffers do not move while it holds them."""
        if self.plan is None:
            return ()
        got = self._forward_q.get(id(ns))
        if got is None:
            i = self.index.get(id(ns))
            got = self._forward_q[id(ns)] = () if i is None else tuple(self.plan.lat_q(i))
        return got

    def group_rows(self, staged):
        """`(A, B, G, starts)` where every reader's tensors are slices of one external-parameter group not read yet
        (`StagedExternalParams.group_slice`) -- the group's concatenations and each reader's rows of them, a list a
        tensor --, else None. Kept with the stack (a group's slices are static: the same objects call after call)."""
        gs = getattr(staged, "group_slice", None)
        if gs is None:
            return None
        first = gs(self.readers[0])
        if first is None or len(first[0]) != 3:
            return None
        cats, sl0 = first
        hit = getattr(self, "_group_rows", None)
        if hit is not None and hit[0] is sl0:
            return (*cats, hit[1])
        starts = ([], [], [])
        for ns in self.readers:
            g = gs(ns)
            if g is None or g[0] is not cats:
                return None
            for k in range(3):
                starts[k].append(g[1].starts[k])
        self._group_rows = (sl0, starts)
        return (*cats, starts)

    def rebind(self, kwargs: dict, tensors) -> bool:
        """A persistent stack's call (`_make`): its readers' tensors this call (`tensors`: (A, B, G) a reader, in the
        plan's order) re-pointed where they moved, and the call's staged tensors and map of rows the ones it serves --
        True; False where they do not fit the plan (the shapes it was made for: nothing changed)."""
        top_k = _mods()[0]
        if self.plan.rebind([t[0] for t in tensors], [t[1] for t in tensors], [t[2] for t in tensors]) < 0:
            return False
        self.staged, self.emap = top_k._staged(kwargs), top_k.external_rows(kwargs)
        return True

    def rebind_groups(self, kwargs: dict, rows) -> bool:
        """`rebind` from the readers' group (`group_rows`): its concatenations and each reader's rows of them -- none of
        the group's views made."""
        top_k = _mods()[0]
        A, B, G, (sa, sb, sg) = rows
        if self.plan.rebind_groups(A, B, G, sa, sb, sg) < 0:
            return False
        self.staged, self.emap = top_k._staged(kwargs), top_k.external_rows(kwargs)
        return True

    def keeps(self, ns) -> bool:
        """Whether the stack takes the node vector `ns`'s backward (`backward`): one of its readers, its stash kept and
        not taken yet."""
        i = self.index.get(id(ns))
        return i is not None and self.keep and self.plan is not None and (i not in self.taken or self.plan.latency())

    def backward(self, ns, node_flows, element_flows, store: bool, pairs = None) -> bool:
        """The node vector `ns`'s backward by its launches where it asks for no gradients nor EM statistics (a query's:
        the caller's to check) -- the flows into its stash (its leaf's counts beside the slots' posterior), its element
        flows into `element_flows` (`store`: their one writer of the pass, not filled before) or, with `pairs` (the
        product layer group below handed over: `forward`'s; `store` then), stored as its products' children's node
        flows --, True; False where the stack does not take it (not a reader, nothing kept, or its stash taken already:
        a second backward -- the latency mode's reads nothing it changes: any backward of its forward, as often as
        called, as the decisions' trials call them)."""
        i = self.index.get(id(ns))
        if i is None or not self.keep or self.plan is None or (i in self.taken and not self.plan.latency()):
            return False
        self.taken.add(i)
        if pairs is None:
            self.plan.backward(i, node_flows, element_flows, store)
        else:
            self.plan.backward(i, node_flows, element_flows, store, pairs)
        return True

    def kept(self, ns):
        """`(ops, stash)`: the forward's operands and stash of the reader `ns` as `top_k_fused.kept_of` hands them over
        (taken: a backward uses them once), or None (not one of the readers, nothing kept, or taken already)."""
        i = self.index.get(id(ns))
        if i is None or not self.keep or i in self.taken or self.plan is None or self.plan.latency():
            return None                          # (a latency mode's forward keeps no stash: that backward recomputes)
        self.taken.add(i)
        got = self.plan.kept(i)
        return got[:11], got[11:]


def stack_of(sib: dict, B: int, kwargs: dict, node_mars, element_mars, params) -> Optional[SumStack]:
    """The pass's stack of the sums reading the leaf `sib`'s layer (`_sibling_leaves`) -- made by the first reader's
    call -- where it serves this call; else None (the unstacked path)."""
    if not STACKED:
        return None
    cache = top_k_leaf_fused.pass_cache(sib, B)
    if cache is None:
        return None
    got = cache.get(_CACHE_KEY)
    if got is None or (got and got.plan is None):
        # (none made yet; or its buffers given back after every reader's launch and a reader called again in the pass --
        #  a decision's trials run sums before the pass, `TensorCircuit._stream_fusion_groups`: made again, so every
        #  call of a pass takes the same launches)
        got = cache[_CACHE_KEY] = _make(sib["layer"], B, kwargs, node_mars, element_mars, params, cache) or False
    return got if got and got.serves(node_mars, element_mars, kwargs) else None


def stack_made(sib: dict, B: int) -> Optional[SumStack]:
    """The pass's stack of the leaf `sib`'s layer if one was made (none made here)."""
    cache = top_k_leaf_fused.pass_cache(sib, B)
    got = None if cache is None else cache.get(_CACHE_KEY)
    return got or None


def _node_info(layer, ns):
    """`ns`'s `ExternalNodeInfo` in `layer` (kept on the layer)."""
    infos = layer.__dict__.get("_lr_top_k_infos")
    if infos is None:
        infos = layer.__dict__["_lr_top_k_infos"] = {id(info.ns): info for info in layer.external_node_infos}
    return infos.get(id(ns))


class _Reader:
    """A sum node vector reading the leaf layer as the stacks take it: what no call changes -- its layer, its
    parameterization, its geometry, its leaf (`sib`, its place `t` among the layer's), its parameters' source (`src`:
    tied node vectors read one), whether its shapes are the kernels' (`fw`: the forward's, `bw`: the backward's) -- made
    once a device (`_readers`)."""

    __slots__ = ("layer", "ns", "desc", "info", "geo", "sib", "t", "src", "fw", "bw", "has", "nid0")

    def __init__(self, layer, ns, info, dev, index_of: dict, none_b):
        self.layer, self.ns, self.desc, self.info = layer, ns, ns.parameterization, info
        self.geo = geo = self.desc._geometry(layer, info, dev)
        self.sib = layer.__dict__["_sibling_leaves"][id(ns)]
        self.t = index_of[id(self.sib["ns"])]
        self.src = (id(ns.get_source_ns() if ns.is_tied() else ns), geo["M"], geo["N"])
        # (the kernels' shapes with the factors' rank at its bound: the call's rank is checked a pass)
        self.fw = top_k_fused.serves_shape(self.desc, geo["M"], geo["N"], 0)
        self.bw = _mods()[1].serves_shape(self.desc, geo["M"], geo["N"], 0)
        self.has = none_b if geo["full"] else geo["has"]
        self.nid0 = info.nid_start


def _readers(leaf_layer, dev) -> list:
    """The leaf layer's reading sums (`_sum_readers`, the compile step's) as `_Reader`s -- made once a device, kept on
    the leaf layer: a stack's making a pass looks at what its call changes alone (MEASURED, the Codpula head at 2
    samples: the look-ups a reader a pass ~3 us, ~95 us a stack)."""
    got = leaf_layer.__dict__.get("_lr_top_k_readers")
    if got is not None and got[0] == dev:
        return got[1]
    index_of = top_k_leaf_fused._plan(leaf_layer)["index"]
    none_b = torch.empty(0, dtype = torch.bool, device = dev)
    out = []
    for layer, ns in leaf_layer.__dict__.get("_sum_readers") or ():
        info = _node_info(layer, ns)
        if info is not None:
            out.append(_Reader(layer, ns, info, dev, index_of, none_b))
    leaf_layer.__dict__["_lr_top_k_readers"] = (dev, out)
    return out


def _candidates(leaf_layer, dev, K: int) -> list:
    """`_readers` whose kernels' forward takes their shapes (`fw`) with the leaf's slots (`K` their top_k): what no call
    changes of `_make`'s choice, kept beside them."""
    got = leaf_layer.__dict__.get("_lr_top_k_candidates")
    if got is not None and got[0] == dev and got[1] == K:
        return got[2]
    out = [r for r in _readers(leaf_layer, dev) if r.fw and r.desc.top_k == K]
    leaf_layer.__dict__["_lr_top_k_candidates"] = (dev, K, out)
    return out


def _make(leaf_layer, B: int, kwargs: dict, node_mars, element_mars, params, cache: dict) -> Optional[SumStack]:
    """The stack of the leaf layer's readers (`_readers`) whose kernels serve this call -- their tensors staged, the
    leaf's forward state their slots, weights and work items --, its prep launched (where a backward may follow, the
    backward's too); None where none serves."""
    from pyjuice.layer.parameterized_sum_layer import StagedExternalParams
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("top_k stack: a stack made under a CUDA-graph capture is no recorded pass's work (a "
                           "captured pass runs the stack its eager run made: the pass stays eager)")
    top_k, top_k_backward = _mods()
    st = top_k_leaf_fused._state(leaf_layer, B)
    staged = top_k._staged(kwargs)
    if (st is None or not isinstance(staged, StagedExternalParams) or element_mars.stride(1) != 1
            or "_inputs" not in kwargs or not top_k_fused.serves_call(node_mars, kwargs)):
        return None
    dev, K = node_mars.device, st["K"]
    emap = top_k.external_rows(kwargs)
    cands = _candidates(leaf_layer, dev, K)
    # A CUDA-graph scope's latency mode (the leaf's `GraphBuffers`): ONE plan for every call of its kind -- the call's
    # options, the readers, the rows of their tensors -- kept with the leaf's buffers, its readers' tensors re-pointed
    # a call (`SumStack.rebind`, which checks them against the shapes the plan was made for: a call whose tensors do not
    # fit makes another): what a recorded pass's launches read lies at one address call after call, and every launch a
    # pass needs is made by the pass itself (`TopKStackPlan`'s `persistent`). Looked up first, by the readers given
    # tensors: a plan's readers passed the checks below when it was made, and its `rebind` checks their shapes again --
    # a hit's readers are the ones the checks pick, its mode theirs (MEASURED, the Codpula head at 2 samples: the
    # look-up by every tensor's layout after the checks ~55 us a call, so ~15)
    gb = st.get("graph")
    if gb is not None:
        given = [(r, t) for r in cands if (t := staged.get(r.ns)) is not None]
        if given:
            for got in gb.stacks.get(_persistent_key(kwargs, emap, given), ()):
                if got.plan is not None and got.node_mars is node_mars and got.element_mars is element_mars and \
                        got.rebind(kwargs, [t for _, t in given]):
                    if got.keep:
                        _written(st, given)
                    return got
    picked = []                                  # (the readers the kernels take at this call, their tensors)
    for r in cands:
        tensors = staged.get(r.ns)
        if tensors is not None and tensors[0].size(2) <= 128 and (emap is not None or tensors[0].size(0) == B):
            picked.append((r, tensors))
    if not picked:
        return None
    # (a backward may follow -- the call had grad on, or a query's -- and its kernels serve every reader: the stash kept)
    keep = bool(kwargs.get("_grad_enabled", False)) and top_k_backward.serves_call(B, dev, kwargs, False) and \
        all(r.bw for r, _ in picked)
    if keep:
        _written(st, picked)
    # (the latency mode: where no backward follows, or a query's that asks for the node flows alone -- every reader of
    # one padded rank, the mode's one kernel)
    small = LATENCY and B <= LATENCY_MAX_B and len({_padded_rank(t[0].size(2)) for _, t in picked}) == 1 and \
        all(latency_shape(r.geo["M"]) for r, _ in picked)
    lat_bw = small and LATENCY_BACKWARD and keep and bool(kwargs.get("_flows_only_backward", False))
    latency = small and ((not keep and bool(kwargs.get("_no_backward", False))) or lat_bw)
    stash = keep and not lat_bw
    persistent = gb is not None and latency
    key = _persistent_key(kwargs, emap, picked) if persistent else None
    # the parameters' sources (tied node vectors read one) -- their dense theta the pass's tables', shared with the
    # backward (`top_k_fused.theta_tables`; a persistent plan's the scope's: its parameters do not change)
    tabs, of_src, src = [], {}, []
    for r, _ in picked:
        s = of_src.get(r.src)
        if s is None:
            s = of_src[r.src] = len(tabs)
            tabs.append(top_k_fused.theta_tables(r.desc, r.sib, r.ns, r.geo, params, B, gb.theta if persistent
                                                 else cache))
        src.append(s)
    if persistent:                               # (no work items: the latency mode's kernels read slot32 alone)
        none_i = torch.empty(0, dtype = torch.int32, device = dev)
        flat = (none_i, none_i, none_i, gb.slot32)
        logw, counts = gb.logw, gb.counts if keep else torch.empty(0, device = dev)
        emap32 = gb.emap if emap is not None else st["emap"]
    else:
        flat = top_k_leaf_fused.work_items(st, None if emap is None else emap.long().contiguous(), cache)
        logw, counts = st["logw"], top_k_leaf_fused._counts(st) if keep else torch.empty(0, device = dev)
        emap32 = st["emap"]
    plan = top_k_fused.top_k_module().TopKStackPlan(
        [t[0] for _, t in picked], [t[1] for _, t in picked], [t[2] for _, t in picked],
        [r.geo["eid"] for r, _ in picked], [r.has for r, _ in picked], [r.nid0 for r, _ in picked],
        [r.t for r, _ in picked], src, [u["theta"] for u in tabs],
        *flat, logw, st["offs"], counts, node_mars, element_mars, stash, latency, lat_bw, persistent, st["wrow"],
        emap32)
    assert plan.latency() == latency and plan.latency_backward() == lat_bw, "top_k stack: the plan's mode"
    for s, tab in enumerate(tabs):               # (the forward's table, for the readers the stack does not take)
        tab.setdefault("LTh", plan.lth(s))
    if stash:                                    # (the backward's operands too: made while the pass's start is
        plan.prepare_backward([r.geo["cols"] for r, _ in picked], [r.geo["kids"] for r, _ in picked],  # host-bound
                              st["rows"])
    got = SumStack(plan, {id(r.ns): i for i, (r, _) in enumerate(picked)}, keep, node_mars, element_mars, kwargs,
                   persistent = persistent, readers = tuple(r.ns for r, _ in picked),
                   ts = tuple(r.t for r, _ in picked))
    if persistent:
        # (never one dropped: a recorded pass replays the stack it baked in, which the leaf pass re-points while kept
        # here -- `repoint`; a key's next one only where this call's tensors do not fit the earlier, another layout)
        gb.stacks.setdefault(key, []).append(got)
    return got


def _written(st: dict, readers) -> None:
    """The readers' positions whose masked rows the sums' kernels write the leaf's counts of (`st["written"]`, the
    counts made), `readers` `(reader, tensors)` pairs."""
    _written_at(st, [r.t for r, _ in readers])


def _written_at(st: dict, positions) -> None:
    """`_written` of the leaf positions `positions`."""
    offs = st["offs"]
    ts = [t for t in positions if offs[t + 1] > offs[t]]
    if ts:
        top_k_leaf_fused._counts(st)
        st["written"].update(ts)


def _persistent_key(kwargs: dict, emap, readers) -> tuple:
    """A persistent stack's key (`_make`): the call's options and switches, whether a map of rows is given, the rows of
    the readers' tensors, the readers (`(reader, tensors)` pairs, the plan's order)."""
    return (emap is None, readers[0][1][0].size(0), kwargs.get("precision", "auto"),
            bool(kwargs.get("_grad_enabled", False)), bool(kwargs.get("_no_backward", False)),
            bool(kwargs.get("_flows_only_backward", False)), LATENCY, LATENCY_BACKWARD, LATENCY_MAX_B,
            tuple(id(r.ns) for r, _ in readers))


def latency_shape(M: int) -> bool:
    """Whether the latency mode's kernels take a node vector of `M` nodes: whole tiles of 128 (the throughput mode's
    take any multiple of 64)."""
    return M % 128 == 0


def _padded_rank(r: int) -> int:
    """the sums' kernels' padded rank of rank `r` (`padded_rank`: 32, 64, 96, 128)"""
    return 32 if r <= 32 else 64 if r <= 64 else 96 if r <= 96 else 128


def settle(layer, taken) -> None:
    """Put the settled forward and backward on `layer` (`settled_forward`, `settled_backward`), every node vector of it
    a stack took: `taken` their `(ns, sib)`."""
    layer.__dict__[_SETTLED] = tuple(taken)
    layer.__dict__[_SETTLED_NODES] = frozenset(ns for ns, _ in taken)
    layer.__dict__["_settled_forward"] = settled_forward
    layer.__dict__["_settled_backward"] = settled_backward


def settled_forward(layer, node_mars, element_mars, params, propagation_alg, op_params, kwargs) -> bool:
    """`ParameterizedSumLayer._settled_forward` of a `LowRank(top_k)` layer whose node vectors a stack took (`settle`):
    at a call whose every node vector a stack of its pass takes, what the full path does -- its checks (the algorithm,
    whole partitions, the tokens given; the tensors the staging's) and settings (`_lr_state`, `_lr_topk_batch`:
    `top_k.sum_forward`'s), the product layer group below handed over to the launches (`stream_children`: LowRank's
    forward takes it, `fuses_stream_children`) -- by their launches, True; else False, nothing done."""
    rec = layer.__dict__.get(_SETTLED)
    if rec is None or propagation_alg != "LL" or kwargs.get("partition_runs") is not None or "_inputs" not in kwargs:
        return False
    B = node_mars.size(1)
    stacks = []
    for ns, sib in rec:
        stack = stack_of(sib, B, kwargs, node_mars, element_mars, params)
        if stack is None or not stack.takes(ns):
            return False
        stacks.append(stack)
    if torch.cuda.is_current_stream_capturing() and not all(s.persistent and s.plan.latency() for s in stacks):
        raise RuntimeError("top_k stack: a pass captured into a CUDA graph is a persistent latency stack's alone "
                           "(`graph_safe_call`): the pass stays eager")
    layer.__dict__["_lr_state"] = dict()
    layer.__dict__["_lr_topk_batch"] = B
    sc = kwargs.get("stream_children")
    for (ns, _), stack in zip(rec, stacks):
        stack.forward(ns, top_k_fused.child_pairs(layer, ns, sc))
    return True


def settled_backward(layer, node_flows, element_flows, node_mars, element_mars, params, param_flows, denom_param_flows,
                     propagation_alg, op_params, kwargs) -> bool:
    """`ParameterizedSumLayer._settled_backward` of a `LowRank(top_k)` layer whose node vectors a stack took (`settle`):
    at a call asking for no gradients nor EM statistics (a query's) whose every node vector its pass's stack takes
    (`SumStack.backward`), what the full path does -- `ParameterizedSumLayer.backward`'s checks (the algorithm, whole
    partitions, flows in log space neither modified nor negated; the tensors the staging's) and settings (its gated
    call, the product layer group handed over -- LowRank's backward always takes it, `stream_fusion_bk` --, the copy of
    the parameters), the deferral's side stream joined, a launch-plan recording around it failed (none of this is
    recorded); `LowRank.pre_backward_layer`'s (the forward of this batch); `top_k.sum_backward`'s element flows (with
    the product layer group, its children's node flows: where each child's flow is one node vector's, `_kids_own`) --
    by their launches, True; else False, nothing done."""
    from pyjuice.layer import deferred_par
    from pyjuice.layer.parameterized_sum_layer import StagedExternalParams, _NO_BW_HOOKS
    from pyjuice.utils.launch_plans import LaunchPlans
    rec = layer.__dict__.get(_SETTLED)
    if rec is None or param_flows is not None or propagation_alg != "LL" or kwargs.get("partition_runs") is not None \
            or not kwargs.get("logspace_flows", False) or kwargs.get("allow_modify_flows", False) \
            or kwargs.get("negate_pflows", False):
        return False
    top_k = _mods()[0]
    B = node_mars.size(1)
    if not isinstance(top_k._staged(kwargs), StagedExternalParams) or layer.__dict__.get("_lr_topk_batch") != B or \
            element_flows.dtype != torch.float32 or element_flows.stride(1) != 1 or \
            node_flows.dtype != torch.float32 or node_flows.stride(1) != 1:
        return False
    gviews = top_k._grads_kw(kwargs)[0]
    stacks = []
    for ns, sib in rec:
        stack = stack_made(sib, B)
        if (gviews is not None and gviews.get(ns) is not None) or stack is None or not stack.keeps(ns):
            return False
        stacks.append(stack)
    if torch.cuda.is_current_stream_capturing() and \
            not all(s.persistent and s.plan.latency_backward() for s in stacks):
        raise RuntimeError("top_k stack: a backward captured into a CUDA graph is a persistent latency stack's alone "
                           "(`graph_safe_call`): the pass stays eager")
    # (`top_k.sum_backward`'s: the children's element flows each node vector's alone, else filled first and added into
    # -- with the product layer group below, the full path's: the element flows added up, then the children's)
    desc = layer.parameterization
    alone = desc._kids_own(layer, node_flows.device)
    sc = kwargs.get("stream_children")
    if sc is not None and not alone:
        return False
    # (the full path's settings for the call, its join and its recording's failure: `ParameterizedSumLayer.backward`)
    op = op_params if op_params is not None and desc.reads_param_operands and \
        layer.__dict__.get("_reads_param_operands", False) else None
    layer.__dict__.update(_bk_gated_call = True, _bk_stream_children = sc, _bk_op_params = op)
    deferred_par.join_side(node_mars.device)
    if LaunchPlans.nested():
        LaunchPlans.fail()
    if not alone:
        for ns, _ in rec:
            element_flows.index_fill_(0, desc._geometry(layer, _node_info(layer, ns), node_flows.device)["kids"],
                                      -float("inf"))
    for (ns, _), stack in zip(rec, stacks):
        stack.backward(ns, node_flows, element_flows, alone, top_k_fused.child_pairs(layer, ns, sc))
    layer.__dict__.update(_NO_BW_HOOKS)
    return True


# ---------------------------------------------------------------------------------------------- CUDA graphs

def repoint(gb, staged, kwargs: dict, leaf_nodes) -> None:
    """A CUDA-graph scope's leaf pass (`top_k_leaf_fused.leaf_forward`, eager every call): every persistent stack its
    buffers keep (`GraphBuffers.stacks`) re-pointed at this call's tensors (`SumStack.rebind`) -- a replayed pass's
    launches read the stacks' arguments where this rewrote them --, and the nodes no captured launch reads where they
    lie marked on the staging (`StagedExternalParams.rebound`: keyed in a graph by their layout): the readers of every
    stack that took this call's tensors, and with them the leaf's node vectors (`leaf_nodes`: their tensors the eager
    passes' alone -- the leaf pass, the read-out --; a captured pass reads the leaf's buffers)."""
    marked, took, lists = [], [], {}
    for stacks in gb.stacks.values():
        for stack in stacks:
            if stack.plan is None:
                continue
            # (the readers' group where they are one's slices: no view of it made -- `group_rows` --, else each one's)
            rows = stack.group_rows(staged)
            if rows is not None and stack.rebind_groups(kwargs, rows):
                marked.extend(stack.readers)
                took.append(id(stack))
                continue
            tensors = lists.get(stack.readers)
            if tensors is None:
                tensors = lists[stack.readers] = [staged.get(ns) for ns in stack.readers]
            if all(t is not None for t in tensors) and stack.rebind(kwargs, tensors):
                marked.extend(stack.readers)
                took.append(id(stack))
    if marked:
        staged.rebound = rebound = frozenset(staged.rebound).union(marked, leaf_nodes)
        # (`StagedExternalParams.rebound_key`: every stack the scope keeps -- none dropped in it: a pass recorded before
        # its stack was made never matches after --, those that took this call's tensors, and the nodes marked. A
        # recorded pass replays the stack its eager run took, which then took this call's: the same stacks taking
        # them. The stacks live while a graph that baked them does -- its states, `graph_state` --, their identities
        # their own)
        every = tuple(id(stack) for stacks in gb.stacks.values() for stack in stacks)
        staged.rebound_key = (every, tuple(took), rebound)


def graph_safe_call(desc, layer, kind: str, B: int, options: dict) -> bool:
    """`LowRank.cuda_graph_safe_call` of a `LowRank(top_k)` sum layer: whether this pass is a persistent latency
    stack's (`TopKStackPlan`'s `persistent`: a `fast_inference` scope's that records graphs, at most `LATENCY_MAX_B`
    samples), every node vector of the layer settled on it (`settle`) and re-pointed at this call's tensors by the leaf
    pass (`repoint`) -- the forward of a query that runs no backward, or of a conditional (a flows-only backward
    follows); that conditional's backward (the node flows alone, in log space; no parameter flows, no gradients) on the
    stack with its posteriors. Such a pass's launches read every tensor through the stack's arguments, the leaf's
    buffers and the circuit's -- nothing launched once, nothing uploaded --; any other pass of the layer is eager (and
    raises under a capture: `settled_forward`, `top_k.sum_forward`)."""
    return graph_safe_layers((layer,), kind, B, options)


def graph_safe_layers(layers, kind: str, B: int, options: dict) -> bool:
    """`graph_safe_call` of every one of `layers` (`LowRank.cuda_graph_safe_layers`, a pass's every layer at once):
    the pass's part once (`_pass_safe`), each layer's node vectors among the rebound, the backward's forward stacks
    once a leaf layer. A draw's top-down pass (kind "sample"): every layer drawn by a walk this call prepared
    (`top_k_queries.prepare_walk`: its launch reads every tensor through its kept tables, re-pointed each call)."""
    if kind == "sample":
        from pyjuice.layer.parameterized_sum_layer import QUERY_RECORDS_KWARG
        from .top_k_queries import _PREPARED_LAYERS
        drawn = (options.get(QUERY_RECORDS_KWARG) or {}).get(_PREPARED_LAYERS)
        return drawn is not None and all(id(layer) in drawn for layer in layers)
    rebound = _pass_safe(kind, B, options)
    if rebound is None:
        return False
    leaves = {}
    for layer in layers:
        nodes = layer.__dict__.get(_SETTLED_NODES)
        if nodes is None or not nodes <= rebound or not all(latency_shape(ns.num_nodes) for ns in nodes):
            return False
        if kind == "backward":
            for _, sib in layer.__dict__[_SETTLED]:
                ok = leaves.get(id(sib["layer"]))
                if ok is None:
                    stack = stack_made(sib, B)
                    ok = leaves[id(sib["layer"])] = stack is not None and stack.persistent and \
                        stack.plan.latency_backward()
                if not ok:
                    return False
    return True


def _pass_safe(kind: str, B: int, options: dict):
    """`graph_safe_call`'s part no layer changes: the rebound nodes of the pass's staging where the scope, the batch
    and the pass's options let a persistent latency stack's launches be captured, else None."""
    from pyjuice.utils.fast_inference import cudagraphs_allowed
    from pyjuice.layer.parameterized_sum_layer import EXTERNAL_PARAMS_KWARG, StagedExternalParams
    if not (STACKED and LATENCY and B <= LATENCY_MAX_B and cudagraphs_allowed()):
        return None
    staged = options.get(EXTERNAL_PARAMS_KWARG)
    if not isinstance(staged, StagedExternalParams) or not staged.rebound or options.get("propagation_alg") != "LL" or \
            options.get("partition_runs") is not None or options.get("precision", "auto") == "fp32":
        return None
    if kind == "forward":
        if options.get("_grad_enabled", False):
            ok = LATENCY_BACKWARD and bool(options.get("_flows_only_backward", False))
        else:
            ok = bool(options.get("_no_backward", False))
    else:
        ok = kind == "backward" and options.get("param_flows") is None and bool(options.get("logspace_flows", False)) \
            and not options.get("allow_modify_flows", False) and not options.get("negate_pflows", False) and \
            _mods()[0]._grads_kw(options)[0] is None
    return staged.rebound if ok else None


def graph_state(layer):
    """`LowRank.cuda_graph_state` of a `LowRank(top_k)` sum layer: the persistent stack its last forward ran -- every
    node vector of the layer the same stack's (a leaf layer's readers one stack), the same object call after call (a
    backward's graph is keyed on it) --, or None."""
    rec = layer.__dict__.get(_SETTLED)
    B = layer.__dict__.get("_lr_topk_batch")
    if rec is None or B is None:
        return None
    got = None
    for _, sib in rec:
        stack = stack_made(sib, B)
        if stack is None or not stack.persistent or (got is not None and stack is not got):
            return None
        got = stack
    return got


def graph_restore(layer, stack) -> None:
    """`LowRank.restore_cuda_graph_state`: `graph_restore_layers` of the one layer."""
    graph_restore_layers(((layer, stack),))


def graph_restore_layers(layer_states) -> None:
    """`LowRank.restore_cuda_graph_states`: after a replayed pass, what its Python would have left -- each layer's
    settings (`settled_forward`'s), and once a stack the stack in this call's pass cache of its leaf layer
    (`stack_of`'s: an eager pass after it reads the stack there) and the leaf positions whose counts' rows its kernels
    wrote (`_make`'s `written`: the read-out reads them). `layer_states` `(layer, stack)` pairs."""
    done = set()
    for layer, stack in layer_states:
        if stack is None:
            continue
        rec = layer.__dict__.get(_SETTLED)
        if rec is None:
            continue
        B = stack.node_mars.size(1)
        d = layer.__dict__
        if d.get("_lr_topk_batch") != B or not isinstance(d.get("_lr_state"), dict):
            d["_lr_state"] = dict()                 # (a replay's: the latency forward's empty, as the recording's)
            d["_lr_topk_batch"] = B
        if id(stack) in done:
            continue
        done.add(id(stack))
        sib = rec[0][1]
        st = top_k_leaf_fused._state(sib["layer"], B)
        if st is None:
            continue
        cache = st.get("shared")
        if cache is not None and cache.get(_CACHE_KEY) is stack:
            continue
        st.setdefault("shared", {})[_CACHE_KEY] = stack
        if stack.keep:
            _written_at(st, stack.ts)

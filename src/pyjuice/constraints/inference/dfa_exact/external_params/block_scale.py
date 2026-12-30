"""
Sum nodes gated per sample (:class:`pyjuice.parameterizations.BlockScale`) under a constraint.

A gated sum node ``n`` of sample ``b`` weighs child ``c`` by ``theta[n, c] phi_b[g(n, c)] / Z_b[n]``, ``g(n, c)`` the
gate of ``n``'s node block and ``c``'s child gate, ``Z_b[n] = sum_c theta[n, c] phi_b[g(n, c)]`` -- the library's
forward under ``pc(x, sum_external_params = ...)``. The gates are constant over the automaton's columns, so the lifted
sum adds ``log phi_b[g(n, c)]`` to child ``c``'s values and takes ``log Z_b[n]`` off node ``n``'s, column by column;
the top-down pass takes ``log Z`` off a parent's values and multiplies a parent block's sum by its gates (the kernel
helpers below). The normalizers depend on the sample and the parameters only: computed once per session
(:func:`log_normalizers`). Node gates of a node block or finer (then a node block's rows read several: the sum kernels
scale their products per node row, see :mod:`..kernels.sum`); child gates of a child block or finer.

A session's gates (:func:`session_inputs`) follow the library's rules: one tensor ``[batch, node gates, child gates]``
of log gates per node group, the copies of a tied node reading their own unless the gates are tied (``tie_external``:
the source's); a layer given gates for some of its node groups only is refused. They are kept in one layout fixed per
PC (:func:`cells`): every gate tensor's cells at an offset of its own, a row per sample.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import triton
import triton.language as tl


def refusal(ns) -> Optional[str]:
    """Why a gated node group cannot be served under a constraint, or None (every one can)."""
    return None


@dataclass
class Cells:
    """
    Where every gated node group's gates are in a session's rows of them (:func:`cells`).

    :ivar base: storage owner (see ``BlockScale.storage_owner``) -> its first cell
    :ivar shape: storage owner -> ``(node gates, child gates)``
    :ivar size: the cells of a row
    :ivar layers: the gated sum layers, by gated layer index (the PC's order)
    :ivar scopes: per layer, the intervals ``(a, b)`` (boundaries) of its node groups' scopes, each once
    :ivar known: what :func:`layers_of` found for the last sessions' owners
    """

    base: dict
    shape: dict
    size: int
    layers: list
    scopes: list
    known: dict = field(default_factory = dict)


def cells(pc) -> Cells:
    """The cell layout of a PC's gated node groups (:class:`Cells`)."""
    base, shape, size, layers = {}, {}, 0, []
    for lg in pc.inner_layer_groups:
        for layer in lg.layers if lg.is_sum() else ():
            if getattr(layer, "parameterization", None) is None:
                continue
            layers.append(layer)
            for ns in layer.nodes:
                owner = ns.parameterization.storage_owner(ns)
                if owner not in base:
                    _, Nk, Ck = ns.parameterization.tensor_shapes(owner, 1)[0]
                    base[owner], shape[owner] = size, (Nk, Ck)
                    size += Nk * Ck
    ends = [[ns.scope.to_list() for ns in layer.nodes] for layer in layers]
    return Cells(base, shape, size, layers, [list({(min(vs), max(vs) + 1): None for vs in of}) for of in ends])


def edge_tables(layout: Cells, layer, nids: torch.Tensor, cids: torch.Tensor, elem_first: int, dev) -> dict:
    """
    The gate of every edge of a gated sum layer's node blocks (``nids`` [K], ``cids`` [K, E] on the device: their first
    node rows and children): ``idx`` int32 [K, E] on the device, its cell (its node block's first row's); ``ck`` int32
    [K] on the device, the grid's row length of every node block's node group -- the cells one node gate apart -- and
    ``node_gate`` the layer's node gate size; for the top-down tables, every node block's grid row ``row`` (the cell of
    its first row's node gate and child gate 0, int64 [K]) and its node group's child gate size ``cbs`` (int64 [K]) on
    the host, and what :func:`child_places` reads; ``layer``: the layer's index among the gated ones. Padding edges
    (children below ``elem_first``) read cell 0.
    """
    nodes = sorted(layer.nodes, key = lambda ns: ns._output_ind_range[0])
    starts = np.asarray([ns._output_ind_range[0] for ns in nodes], dtype = np.int64)
    nid_h = nids.cpu().long().numpy()
    K = nid_h.size
    row, cbs, ck = np.zeros(K, dtype = np.int64), np.ones(K, dtype = np.int64), np.zeros(K, dtype = np.int64)
    node_gates = {ns.parameterization.gate_sizes(ns)[0] for ns in nodes}
    assert len(node_gates) == 1, node_gates          # a layer's nodes share their block size and gate signature
    groups = np.searchsorted(starts, nid_h, side = "right") - 1
    places = []
    for at in np.unique(groups).tolist():            # (every node group's node blocks together)
        ks = np.nonzero(groups == at)[0]
        ns = nodes[at]
        owner = ns.parameterization.storage_owner(ns)
        gate_bs, gate_cbs = ns.parameterization.gate_sizes(ns)
        ck[ks] = layout.shape[owner][1]
        row[ks] = layout.base[owner] + (nid_h[ks] - starts[at]) // gate_bs * ck[ks]
        cbs[ks] = gate_cbs
        first = np.asarray([cs._output_ind_range[0] for cs in ns.chs], dtype = np.int64)
        if np.unique(first).size != first.size:
            raise NotImplementedError("A gated sum node group whose children list a node group twice is not "
                                      "supported under a constraint.")
        cum = np.cumsum([0] + [cs.num_nodes for cs in ns.chs])[:-1]
        order = np.argsort(first)
        places.append((None if ks.size == K else ks, first[order], (cum - first)[order]))
    gate = dict(ck = torch.from_numpy(ck).to(dev, torch.int32), ck_host = ck, node_gate = node_gates.pop(), row = row,
                cbs = cbs, places = places, elem_first = elem_first,
                layer = next(k for k, gl in enumerate(layout.layers) if gl is layer))
    valid = cids >= elem_first
    cell = torch.from_numpy(row).to(dev)[:, None] + child_places(gate, cids) // torch.from_numpy(cbs).to(dev)[:, None]
    gate["idx"] = torch.where(valid, cell, 0).to(torch.int32)
    gate["uniform"] = uniform_chunks(gate["idx"], valid)
    return gate


def child_places(gate: dict, cids: torch.Tensor) -> torch.Tensor:
    """Every edge's child's place among its node group's children (the children concatenated in ``ns.chs`` order), the
    shape and dtype of ``cids`` [K, E], the node blocks' of :func:`edge_tables`' ``gate`` (padding edges: 0)."""
    dev, out = cids.device, None
    for ks, first, shift in gate["places"]:
        at = None if ks is None else torch.from_numpy(ks).to(dev)
        c = cids if at is None else cids[at]
        if first.size == 1:
            lc = c + int(shift[0])
        else:
            j = (torch.searchsorted(torch.from_numpy(first).to(dev, c.dtype), c, right = True) - 1).clamp(min = 0)
            lc = c + torch.from_numpy(shift).to(dev, c.dtype)[j]
        lc = torch.where(c >= gate["elem_first"], lc, 0)
        if at is None:
            return lc
        if out is None:
            out = torch.zeros_like(cids)
        out[at] = lc
    return out


def dense_run(nids: torch.Tensor, cids: torch.Tensor, nb_reg: torch.Tensor, block_size: int,
              elem_first: int) -> Optional[dict]:
    """
    Whether a sum part under external parameters is one dense run -- every node block over the same ``E`` contiguous
    children (no padding edge), the blocks consecutive rows of one sum region -- so that a sample's weights
    (:func:`sample_weights`) make one matrix, and its sums one matrix product: ``dict(c0, E, nid0, rows, reg)`` (host
    ints; ``rows`` the run's node rows from ``nid0``), else None.
    """
    K, E = cids.shape
    dev = cids.device
    c0, nid0 = int(cids[0, 0]), int(nids[0])
    if c0 < elem_first or not (cids == c0 + torch.arange(E, device = dev)[None, :]).all() or (nb_reg != nb_reg[0]).any() or \
            not (nids == nid0 + block_size * torch.arange(K, device = dev)).all():
        return None
    return dict(c0 = c0, E = E, nid0 = nid0, rows = K * block_size, reg = int(nb_reg[0]))


@triton.jit
def _sample_weights_kernel(out, weights, pids, nids, idx, ck, values, gstride, lz, lzstride, b, E, num_rtiles,
                           BS: tl.constexpr, NG: tl.constexpr, TILE_R: tl.constexpr, TILE_E: tl.constexpr):
    """One program per (node block, tile of its rows, tile of its edges): ``out[k * BS + i, e] = theta * exp(log
    gate - log Z)`` of node block ``k``'s row ``i`` and edge ``e`` for sample ``b`` -- its weight ``weights[pids[k, e] +
    i]``, its cell ``idx[k, e]`` (plus ``i // NG`` node gates of ``ck[k]`` cells each, node gates finer than the block),
    its row's ``log Z`` (a row of no mass: 0, its weights are 0) -- stored as ``out``'s dtype (bf16: to nearest)."""
    k = tl.program_id(0) // num_rtiles
    i = (tl.program_id(0) % num_rtiles) * TILE_R + tl.arange(0, TILE_R)
    e = tl.program_id(1) * TILE_E + tl.arange(0, TILE_E)
    im, em = i < BS, e < E
    mask = im[:, None] & em[None, :]
    at = k.to(tl.int64) * E + e
    pid = tl.load(pids + at, mask = em, other = 0).to(tl.int64)
    w = tl.load(weights + pid[None, :] + i[:, None], mask = mask, other = 0.0)
    cell = tl.load(idx + at, mask = em, other = 0)[None, :] + tl.zeros([TILE_R, 1], dtype = tl.int32)
    if NG < BS:
        cell += (i // NG)[:, None] * tl.load(ck + k)
    g = tl.load(values + b * gstride + cell, mask = mask, other = 0.0)
    z = tl.load(lz + b * lzstride + tl.load(nids + k).to(tl.int64) + i, mask = im, other = 0.0)
    z = tl.where(z == float("-inf"), 0.0, z)
    tl.store(out + (k * BS + i).to(tl.int64)[:, None] * E + e[None, :], w * tl.exp(g - z[:, None]), mask = mask)


def sample_weights(out: torch.Tensor, params: torch.Tensor, pids: torch.Tensor, nids: torch.Tensor, gate: dict,
                   gated: dict, b: int, block_size: int):
    """
    Sample ``b``'s weights of a dense run under external parameters (:func:`dense_run`) into ``out`` [K * block_size,
    E] (fp32, or bf16 rounded to nearest): ``theta[n, c] phi_b[g(n, c)] / Z_b[n]``, normalized per node as the sums
    take them (see the module docstring) -- from the part's weights ``pids`` [K, E] and node blocks ``nids`` [K], its
    edges' cells (``gate``: :func:`edge_tables`) and the session's gates and log normalizers (``gated``:
    :func:`~..queries.backend.forward.part_gates`; ``b`` 0 when they are every sample's).
    """
    K, E = pids.shape
    TILE_R, TILE_E = min(64, triton.next_power_of_2(block_size)), 64
    num_rtiles = triton.cdiv(block_size, TILE_R)
    _sample_weights_kernel[(K * num_rtiles, triton.cdiv(E, TILE_E))](
        out, params, pids, nids, gate["idx"], gate["ck"], gated["values"], gated["gstride"], gated["lz"],
        gated["lzstride"], b, E, num_rtiles, BS = block_size, NG = gate["node_gate"], TILE_R = TILE_R, TILE_E = TILE_E,
        num_warps = 4)


#: the chunk sizes the sum kernels may take, or split a chunk into, for which :func:`uniform_chunks` /
#: :func:`uniform_tiles` say whether a chunk's (a tile's) gate is one
GATE_CHUNKS = (1, 2, 4, 8, 16, 32, 64, 128)


def uniform_chunks(idx: torch.Tensor, valid: torch.Tensor) -> dict:
    """Chunk size -> whether every aligned chunk of that many edges of every node block (``idx`` [K, E], the edges'
    cells, ``valid`` the real ones) reads one gate cell: the forward then reads one gate per chunk and column."""
    if valid.all():                                  # (a chunk is uniform where no block's cell changes inside it)
        change = torch.nonzero((idx[:, 1:] != idx[:, :-1]).any(dim = 0)).flatten().cpu().numpy() + 1
        return {T: not (change % T).any() for T in GATE_CHUNKS}
    edge = torch.arange(idx.size(1), device = idx.device)
    return {T: bool((~valid | (idx == idx[:, (edge // T) * T])).all()) for T in GATE_CHUNKS}


def uniform_tiles(lc: np.ndarray, cbs: np.ndarray, length: int) -> dict:
    """Tile size -> whether every aligned tile of that many children of a child block of ``length`` children falls in
    one child gate for every parent block (``lc`` its first child's place among its node group's children, ``cbs`` its
    child gate size): the top-down pass then reads one gate per parent block and column."""
    out = {}
    size = int(cbs.max()) + 1                        # (what counts of a parent's place: its remainder by its gate size)
    distinct = np.unique((lc % cbs) * size + cbs)
    lc, cbs = distinct // size, distinct % size
    for T in GATE_CHUNKS:
        s = lc[:, None] + np.arange(0, length, T)[None, :]
        e = lc[:, None] + np.minimum(np.arange(0, length, T) + T, length)[None, :] - 1
        out[T] = bool(np.all(s // cbs[:, None] == e // cbs[:, None]))
    return out


@dataclass
class SessionGates:
    """
    A decoder session's gates (:func:`session_inputs`).

    :ivar values: [batch, cells] fp32 on the device: every sample's log gates in the PC's layout (:class:`Cells`; 0
        where no gate is given)
    :ivar batch: their batch size (1: every sample's)
    :ivar layers: bool [gated sum layers] (host): those given gates, run gated
    :ivar scopes: the intervals ``(a, b)`` (boundaries) of the gated node groups' scopes
    :ivar nodes: the gated node groups
    :ivar low_rank: None, or what makes the normalizers of the node groups of :attr:`nodes` that are low-rank sums
        (:meth:`.low_rank.Translation.log_normalizers`)
    """

    values: torch.Tensor
    batch: int
    layers: np.ndarray
    scopes: list
    nodes: list = field(default_factory = list)
    low_rank: Optional[object] = None
    _logz: Optional[torch.Tensor] = None
    _minor: Optional[torch.Tensor] = None


def sample_minor(gates: SessionGates) -> torch.Tensor:
    """
    The gates' log-scales sample-minor: fp32 [cells, batch rounded up to 4] on the device, cell ``k`` of sample ``b``
    at ``[k, b]`` (0 past the batch) -- a cell's samples side by side, as the CUDA fused sums read a tile's range of
    them, 16 bytes at a time. Built on first use, then kept with the gates (a batch of one: ``values`` itself).
    """
    if gates._minor is None:
        if gates.batch == 1:
            gates._minor = gates.values.view(-1, 1)
        else:
            minor = torch.zeros(gates.values.size(1), -(-gates.batch // 4) * 4, dtype = torch.float32,
                                device = gates.values.device)
            minor[:, :gates.batch] = gates.values.t()
            gates._minor = minor
    return gates._minor


def session_inputs(pc, layout: Cells, value) -> SessionGates:
    """``sum_external_params`` of a decoder session, checked against the PC (see the module docstring), in its rows."""
    if not isinstance(value, dict) or len(value) == 0:
        raise ValueError(f"`sum_external_params` must be a non-empty dict of node groups (or registered groups of them) "
                         f"to their gates, got {type(value).__name__}.")
    first = next(iter(value.values()))
    first = first[0] if isinstance(first, (tuple, list)) and len(first) > 0 else first
    if not torch.is_tensor(first) or first.dim() == 0:
        raise ValueError(f"`sum_external_params`' values must be tensors [batch, node gates, child gates], got "
                         f"{type(first).__name__}.")
    batch = int(first.size(0))
    given = checked_gates(pc, value, batch, layout)
    return session_gates(pc, layout, {ns.parameterization.storage_owner(ns): t for ns, t in given.items()}, batch)


def checked_gates(pc, value: dict, batch: int, layout: Optional[Cells] = None) -> dict:
    """``{node group: its log gates}`` of ``sum_external_params``, checked against the PC, registered groups expanded (``layout``: the PC's cells, if at hand: a tensor
    that is as they say is taken as it is)."""
    from pyjuice.layer.parameterized_sum_layer import validate_external_tensors
    known, device = set(pc.external_params_nodes), pc.params.device
    shapes = {} if layout is None else {owner: (batch, *shape) for owner, shape in layout.shape.items()}
    try:
        for key in value:
            if not isinstance(key, str) and key not in known:
                raise AssertionError(f"`sum_external_params` names a node group with no external parameters in this "
                                     f"PC: {key}.")
        given = pc._expand_external_params_groups(dict(value), batch)
        given = {ns: t if type(t) is torch.Tensor and t.dtype is torch.float32 and t.shape == shapes.get(ns.parameterization.storage_owner(ns)) and t.device == device else
                 validate_external_tensors(ns, ns.parameterization, t, batch, device, require_contiguous = False)[0] for ns, t in given.items()}
    except AssertionError as e:
        raise ValueError(str(e)) from None
    return given


def session_gates(pc, layout: Cells, owners: dict, batch: int, runs: tuple = ()) -> SessionGates:
    """The gates of ``owners`` (storage owner -> its log gates [batch, node gates, child gates]; None where they are in
    ``runs``: ``(first cell, [batch, cells])``, those of several owners one after the other)."""
    layers, gated, scopes = layers_of(layout, owners)
    if len(runs) == 1 and runs[0][0] == 0 and runs[0][1].size(1) == layout.size:
        values = runs[0][1].contiguous()                                        # (all of them, made for this session)
    elif not runs and layout.base and all(owners.get(owner) is not None for owner in layout.base):
        values = _in_one(batch, [owners[owner] for owner in layout.base])       # (all of them, in the order of their cells)
    else:
        values = torch.zeros(batch, max(1, layout.size), dtype = torch.float32, device = pc.params.device)
        for owner, t in owners.items():
            if t is not None:
                b0 = layout.base[owner]
                values[:, b0:b0 + t[0].numel()] = t.reshape(batch, -1)
        for b0, t in runs:
            values[:, b0:b0 + t.size(1)] = t
    return SessionGates(values = values, batch = batch, layers = layers, scopes = scopes, nodes = gated)


def layers_of(layout: Cells, owners: dict) -> tuple:
    """``(layers, nodes, scopes)`` of :class:`SessionGates` whose gates are those of ``owners``: found once, as most sessions give the same."""
    key = frozenset(owners)
    found = layout.known.get(key)
    if found is None:
        layers = np.zeros(len(layout.layers), dtype = bool)
        gated, scopes = [], {}
        for k, layer in enumerate(layout.layers):
            on = [ns.parameterization.storage_owner(ns) in owners for ns in layer.nodes]
            if any(on) and not all(on):
                raise NotImplementedError(f"`sum_external_params` gates {sum(on)} of the {len(on)} gated node groups of a "
                                          f"sum layer: as in the library, a layer's nodes are gated all or none.")
            layers[k] = all(on)
            if layers[k]:
                gated += layer.nodes
                scopes.update(dict.fromkeys(layout.scopes[k]))
        if len(layout.known) >= 16:
            layout.known.clear()
        found = layout.known[key] = layers, gated, sorted(scopes)
    return found


def _in_one(batch: int, gates: list) -> torch.Tensor:
    """Log gates ``[batch, node gates, child gates]`` of several node groups, a new fp32 tensor [batch, cells]: one copy for them all."""
    same = all(t.size(2) == gates[0].size(2) for t in gates)                    # (rows of one length: as they lie)
    return torch.cat(gates if same else [t.reshape(batch, 1, -1) for t in gates], 1 if same else 2).to(torch.float32).reshape(batch, -1)


def log_normalizers(pc, layout: Cells, gates: SessionGates) -> torch.Tensor:
    """
    ``log Z_b[n]`` of every gated node row (see the module docstring) and sample: fp32 [batch, rows] on the device, by
    the PC's node row (0 for an ungated row) -- ``log sum_g phi_b[g] sigma[n, g]`` over node ``n``'s gates ``g``,
    ``sigma[n, g]`` the sum of its weights in ``g``. Computed on first use, then kept with the gates (the parameters do
    not change within a session).

    Each gate row's ``log phi`` and each node's ``log sigma`` shifted by their maxima, ``Z`` is a product per gate row
    ([samples, child gates] x [child gates, the row's nodes]) in fp32 (no TF32), its terms ``a_g b_g`` at most 1; a
    node whose sum ``s`` falls below :data:`LOGZ_EXACT_BELOW` x its ``Ck`` child gates is computed exactly instead (a
    float64 log-sum-exp over its gates). ERROR BOUND (``u = 2^-24``, first order; float64 straight from the weights the
    reference): a term flushed or subnormal is off by at most ``2^-126``, so above the threshold the ``Ck`` of them
    are at most ``s / 4 u``; a term's exponent ``d = log phi - max`` rounded in fp32 costs ``|d| u / 2`` relative, and
    a term that counts (``>= u s / Ck``) has ``|d| <= |log s| + log Ck + 17 <= 87`` above the threshold, so at most
    ``44 u``; ``exp`` (2 ulp: ``4 u``), ``b_g`` (rounded from float64) and the product ``2 u``; the sum ``(Ck - 1) u``
    in any order -- in all, ``|log Z - log Z~| <= (Ck + 49) u`` (1.06e-5 at 128 child gates), then the fp32 result's
    own rounding, ``u |log Z|`` (:func:`logz_error_bound`). MEASURED against the float64 product it replaced
    (Codpula-4096 x JSON hard_0 B8, 128 child gates; RTX PRO 6000, float64 at 1/64 of the fp32 rate): 2.72 -> 1.38 ms
    a session (the product 0.72 -> 0.05; left: the gates' gather, the weights' float64 sums, float64 logs), the
    normalizers off the float64 product's by 1.2e-6 at most (mean 6.7e-8: 0.11 of the bound), -inf where they were.
    """
    if gates._logz is not None:
        return gates._logz
    dev = pc.params.device
    out = torch.zeros(gates.batch, pc.num_nodes, dtype = torch.float32, device = dev)
    groups = {}                         # the node groups of one parameter table and gate sizes: one sigma, one pass
    if gates.low_rank is not None:
        gates.low_rank.log_normalizers(out)
    for ns in gates.nodes if gates.low_rank is None else [ns for ns in gates.nodes if ns not in gates.low_rank.nodes]:
        groups.setdefault((ns.get_source_ns(), ns.parameterization.gate_sizes(ns)), []).append(ns)
    for (_, (gate_bs, gate_cbs)), members in groups.items():
        lsig = _log_gate_sums(pc, members[0], gate_cbs)                         # [nodes, Ck] float64
        Nk, Ck = layout.shape[members[0].parameterization.storage_owner(members[0])]
        N = members[0].num_nodes
        node = torch.arange(N, device = dev)
        top = lsig.max(dim = 1).values
        top = torch.where(torch.isfinite(top), top, 0.0)                         # (a node of no edge: Z 0)
        sig = torch.zeros(Nk * gate_bs, Ck, dtype = torch.float32, device = dev)
        sig[:N] = torch.exp(lsig - top[:, None])                                 # (in float64, then rounded)
        sig = sig.view(Nk, gate_bs, Ck).transpose(1, 2)                          # [Nk, Ck, gate_bs]
        exact_below = LOGZ_EXACT_BELOW * Ck
        step = max(1, LOGZ_CHUNK // (gates.batch * Nk * Ck))
        for k in range(0, len(members), step):
            chunk = members[k:k + step]
            cells = torch.tensor([layout.base[ns.parameterization.storage_owner(ns)] for ns in chunk], device = dev)
            lphi = gates.values[:, cells[:, None] + torch.arange(Nk * Ck, device = dev)[None, :]]
            lphi = lphi.view(gates.batch * len(chunk), Nk, Ck)                    # (sample, member) major
            m = lphi.max(dim = 2, keepdim = True).values
            m = torch.where(torch.isfinite(m), m, 0.0)                           # (a row of no gate: Z 0)
            prev = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("highest")                        # (fp32 products, not TF32)
            try:
                tot = torch.bmm(torch.exp(lphi - m).transpose(0, 1), sig)        # [Nk, samples x members, gate_bs]
            finally:
                torch.set_float32_matmul_precision(prev)
            tot = tot.transpose(0, 1).reshape(lphi.size(0), Nk * gate_bs)[:, :N]
            lz = torch.log(tot.double()) + m[:, node // gate_bs, 0].double() + top[None]
            low = tot < exact_below                                              # underflowing, or no mass: exactly
            if bool(low.any()):
                at, n = low.nonzero(as_tuple = True)
                lz[at, n] = torch.logsumexp(lphi[at, n // gate_bs].double() + lsig[n], dim = 1)
            rows = torch.tensor([ns._output_ind_range[0] for ns in chunk], device = dev)[:, None] + node[None, :]
            out[:, rows.reshape(-1)] = lz.reshape(gates.batch, -1).float()
    gates._logz = out
    return out


#: gates :func:`log_normalizers` works on at once (a chunk of node groups' every sample's)
LOGZ_CHUNK = 1 << 24
#: a node whose fp32 sum (its terms shifted to at most 1) falls below this times its number of child gates is computed
#: exactly: its flushed and subnormal terms (each off by at most 2^-126) are then at most a quarter of an ulp of it
LOGZ_EXACT_BELOW = 2.0 ** -100


def logz_error_bound(child_gates: int, log_z: torch.Tensor) -> torch.Tensor:
    """The bound on ``|log Z - log Z~|`` of :func:`log_normalizers` (see there) for a node of ``child_gates`` child
    gates and ``log Z`` (the reference's, or the result's)."""
    return (child_gates + 49) * 2.0 ** -24 + 2.0 ** -24 * log_z.abs()


def _log_gate_sums(pc, ns, gate_cbs: int) -> torch.Tensor:
    """float64 [nodes, child gates]: ``log sigma[n, g]``, the sum of node ``n``'s weights over the children of child gate
    ``g`` (-inf where it has no edge)."""
    src = ns.get_source_ns()
    bs, cbs = ns.block_size, ns.ch_block_size
    psid, peid = src._param_range
    local = ((src._param_ids - psid) // (bs * cbs)).to(pc.params.device)
    blocks = pc.params[psid:peid].double().reshape(-1, cbs, bs)[local].permute(0, 2, 1)   # [edge blocks, bs, cbs]
    per = cbs // gate_cbs
    sums = blocks.reshape(blocks.size(0), bs, per, gate_cbs).sum(dim = 3)                 # [edge blocks, bs, per]
    Ck = ns.num_ch_nodes // gate_cbs
    nb, cb = (ns.edge_ids[k].to(pc.params.device).long() for k in (0, 1))
    sigma = torch.zeros(ns.num_nodes * Ck, dtype = torch.float64, device = pc.params.device)
    at = (nb[:, None, None] * bs + torch.arange(bs, device = sigma.device)[None, :, None]) * Ck + \
        cb[:, None, None] * per + torch.arange(per, device = sigma.device)[None, None, :]
    sigma.index_add_(0, at.reshape(-1), sums.reshape(-1))                       # an edge block listed twice adds twice
    return torch.log(sigma.view(ns.num_nodes, Ck))


# -------------------------------------------------------------------------------------------------
# Kernel helpers (the lifted sum kernels' ``GATED`` parts): every column's sample ``samp`` (int32), the gates
# ``gstride`` floats apart per sample; ``SHARED``: the gates are every sample's (no ``samp``), one per row or scalar
# -------------------------------------------------------------------------------------------------

@triton.jit
def _edge_gates(gates, gidx, offs, emask, samp, gstride, cmask, SHARED: tl.constexpr):
    """[edges, columns] (``SHARED``: [edges, 1]): the log gates of the edges whose cells are at ``gidx + offs``
    (``emask`` the real ones) -- 0 where masked."""
    g = tl.load(gidx + offs, mask = emask, other = 0)
    if SHARED:
        return tl.load(gates + g, mask = emask, other = 0.0)[:, None]
    else:
        return tl.load(gates + samp[None, :] * gstride + g[:, None], mask = emask[:, None] & cmask[None, :],
                       other = 0.0)


@triton.jit
def _chunk_gates(gates, gidx, offs, emask, samp, gstride, cmask, SHARED: tl.constexpr):
    """[columns] (``SHARED``: a scalar): the log gate of a chunk of edges that reads one cell -- the edges' cells at
    ``gidx + offs`` (``emask`` the real ones) loaded as their children are, and the largest taken (a padding edge's is
    0) -- 0 where masked."""
    g = tl.max(tl.load(gidx + offs, mask = emask, other = 0), axis = 0)
    if SHARED:
        return tl.load(gates + g)
    else:
        return tl.load(gates + samp * gstride + g, mask = cmask, other = 0.0)


@triton.jit
def _segment_cell(gidx, offs, seg):
    """The cell a segment of a chunk of edges reads (its edges' cells at ``gidx + offs``, ``seg`` the segment's real
    ones: they are one, the largest taken; 0 for none) -- of its node block's first row."""
    return tl.max(tl.load(gidx + offs, mask = seg, other = 0), axis = 0)


@triton.jit
def _row_gates(gates, cell, roff, samp, gstride, rmask, cmask, SHARED: tl.constexpr):
    """[rows, columns] (``SHARED``: [rows, 1]): the log gates of a tile of node rows whose node gates differ -- row
    ``r`` reads cell ``cell + roff[r]`` (``roff``: its node gate's offset in the grid from the block's first row's) --
    of every column's sample; 0 where masked."""
    if SHARED:
        return tl.load(gates + cell + roff, mask = rmask, other = 0.0)[:, None]
    else:
        return tl.load(gates + samp[None, :] * gstride + cell + roff[:, None], mask = rmask[:, None] & cmask[None, :],
                       other = 0.0)


@triton.jit
def _tile_gates(gates, samp, gstride, grow, lc, gcbs, cmask, SHARED: tl.constexpr):
    """[columns] (``SHARED``: a scalar): the log gate of a tile of children in one child gate -- its first child's place
    ``lc`` over the child gate size ``gcbs``, in the parent block's grid row ``grow`` -- 0 where masked."""
    if SHARED:
        return tl.load(gates + grow + lc // gcbs)
    else:
        return tl.load(gates + samp * gstride + grow + lc // gcbs, mask = cmask, other = 0.0)


@triton.jit
def _node_log_z(lz, samp, lzstride, rows, rmask, cmask, SHARED: tl.constexpr):
    """[nodes, columns] (``SHARED``: [nodes, 1]): ``log Z`` of the node rows ``rows`` (``rmask`` the real ones) for every
    column's sample -- 0 where masked."""
    if SHARED:
        return tl.load(lz + rows, mask = rmask, other = 0.0)[:, None]
    else:
        return tl.load(lz + samp[None, :] * lzstride + rows[:, None], mask = rmask[:, None] & cmask[None, :],
                       other = 0.0)


@triton.jit
def _add_gated_parent(m2, acc2, m, acc, gates, samp, gstride, grow, lc, gcbs, offs_c, rmask, cmask,
                      SHARED: tl.constexpr):
    """The online log-sum-exp per child and column ``(m2, acc2)`` with one parent block's sum ``(m, acc)`` -- shifted
    per column, as the sum kernels' online log-sum-exp leaves it -- times its gates: child ``offs_c``'s (``rmask`` the
    real ones) gate ``(lc + offs_c) // gcbs`` in the block's grid row ``grow``, of every column's sample (they vary
    with both, so the shift is per child and column)."""
    j = grow + (lc + offs_c) // gcbs
    if SHARED:
        g = tl.load(gates + j, mask = rmask, other = 0.0)[:, None]
    else:
        g = tl.load(gates + samp[None, :] * gstride + j[:, None], mask = rmask[:, None] & cmask[None, :], other = 0.0)
    t = tl.log(acc) + tl.where(m == float("-inf"), 0.0, m)[None, :] + g
    m_new = tl.maximum(m2, t)
    s = tl.where(m_new == float("-inf"), 0.0, m_new)
    return m_new, acc2 * tl.exp(m2 - s) + tl.exp(t - s)

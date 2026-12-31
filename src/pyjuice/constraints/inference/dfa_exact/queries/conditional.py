"""
Conditionals under a constraint on the lifted plan: ``log p(x_t = v | e, C)`` for every target (sample, position) and
every token ``v``.

A query runs the forward pass (:mod:`.forward`) over the inside values its targets need -- those of the nodes whose
scope misses a target -- and the top-down pass (:mod:`.backend.top_down`) over the top-down values they need -- those of
the nodes whose scope meets one -- which leaves the CLASS WEIGHTS of the target positions' input nodes, every sample's,
in ``dfa_class_flow`` (see :mod:`.score`). Then every ROW GROUP (the positions whose input nodes read the same rows of
their parameter tables, :class:`~.score.ScoreTables`) is scored in one pass, all its targets at once, against a
token-major copy of those rows that the backend's state keeps inside :func:`pyjuice.fast_inference`
(:meth:`~.state.State.token_table`). The normalizer ``p(e, C)`` comes from the class weights and the class masses: the
root's inside value is never needed.
"""

from __future__ import annotations

import weakref
from typing import Optional

import numpy as np
import torch
from numba import njit

from pyjuice.utils.fast_inference import param_copies_allowed
from pyjuice.utils.launches import on_device

from .backend import forward as F
from ..kernels.compact import (STORAGES, compact_buffers, held_elsewhere, held_moves, partial_carry, query_layout,
                               regather_into, resolve_storage, worth_parking)
from ..kernels.live import live_successors, liveness
from ..kernels.score import (Together, add_scores, class_weight_rows, class_weight_walk, combine_set_weights, fits_together, most_live_columns, score_group, score_nodes,
                             score_places, score_sample_tables, score_tables,
                             set_weight_lists, set_weight_rows, set_weights_always, set_weights_apply)
from ..kernels.transitions import enumerated_args
from . import chain
from .opening import opening
from .backend.plans import (PLANS_PER_POSITION, PLAN_CACHE_SIZE, per_sample_intervals, prior_regions, query_plan,
                    read_regions, scope_intervals, top_down_prior)
from .backend.top_down import run_backward



def host_mask(mask: Optional[torch.Tensor], B: int, n: int, name: str = "missing_mask") -> np.ndarray:
    """A mask [n] or [B, n] as bool [B, n] on the host (None: False everywhere)."""
    if mask is None:
        return np.zeros((B, n), dtype = bool)
    m = mask.numpy().copy() if mask.dtype is torch.bool and mask.device.type == "cpu" else mask.detach().cpu().numpy().astype(bool)
    if m.ndim == 1:
        m = m[None, :].repeat(B, axis = 0)
    if m.shape != (B, n):
        raise ValueError(f"`{name}` must be [{n}] or [{B}, {n}], got {list(mask.shape)}.")
    return m


def _masks(missing_mask: Optional[torch.Tensor], targets: Optional[torch.Tensor], B: int, n: int):
    """``(missing, targets)``, bool [B, n] on the host: every missing position targeted by default; each target must
    be missing."""
    missing = host_mask(missing_mask, B, n)
    if targets is None:
        return missing, missing
    tgt = host_mask(targets, B, n, "targets")
    if np.count_nonzero(tgt & ~missing):
        raise ValueError("Every target must be a missing position (marginalized in `missing_mask`).")
    return missing, tgt


def _layout(backend, positions: np.ndarray, B: int):
    """The target columns of a query with the target ``positions``, whose class weights it keeps (their live rows, see
    :class:`~..kernels.score.ClassWeightRows`): every target position's ``B`` samples, a row group's positions
    consecutive -- ``(groups, col, K, blocks)``: per row group with a target position ``(group, its target positions,
    its first column)``; per position its first column (-1: no target) and its row group's rows (int64 [n] each); and
    ``blocks``, ``(col_pos, col_K, col_first, group_first)``: every block of ``B`` columns' position, every column's
    row group's rows and first column, and every row group's first column, then the columns' count (int64). On the
    host; kept on the Program, by its arguments."""
    prog = backend.program()
    key = (positions.tobytes(), B)
    if key in prog.layouts:
        prog.layouts.move_to_end(key)
        return prog.layouts[key]
    score, n = score_tables(prog), backend.n
    ok, which, first, col, K, *blocks = _columns(np.asarray(positions, dtype = bool), score.group_of, score.sizes, B)
    assert ok, "a target position without an input node in any product"
    first = first.tolist()
    groups = [(g, blocks[0][a:b], a * B) for g, a, b in zip(which.tolist(), first, first[1:])]
    prog.layouts[key] = layout = (groups, col, K, tuple(blocks))
    if len(prog.layouts) > max(PLAN_CACHE_SIZE, PLANS_PER_POSITION * n):   # bounded as the plans are
        prog.layouts.popitem(last = False)
    return layout


@njit(cache = True)
def _columns(positions, group_of, rows, B):
    """:func:`_layout`'s arrays, of the row groups ``group_of`` the positions (-1: none) with ``rows`` rows each: ``(whether every target position has one, the groups with a target
    position, where each one's positions start among col_pos (and their end), col, K, col_pos, col_K, col_first, group_first)``."""
    n, G = positions.size, rows.size
    col, K, each = np.full(n, -1, dtype = np.int64), np.zeros(n, dtype = np.int64), np.zeros(G, dtype = np.int64)
    ok = True
    for t in range(n):
        if positions[t]:
            ok = ok and group_of[t] >= 0
            each[max(group_of[t], 0)] += 1
    which = np.nonzero(each)[0]
    first, at = np.zeros(which.size + 1, dtype = np.int64), np.zeros(G, dtype = np.int64)
    for i in range(which.size):
        at[which[i]] = first[i]
        first[i + 1] = first[i] + each[which[i]]
    P, start = first[-1], at.copy()
    col_pos, col_K, col_first = np.empty(P, dtype = np.int64), np.empty(P * B, dtype = np.int64), np.empty(P * B, dtype = np.int64)
    for t in range(n):
        if positions[t]:
            g = max(group_of[t], 0)
            p = at[g]
            at[g] += 1
            col[t], K[t], col_pos[p] = p * B, rows[g], t
            for b in range(p * B, (p + 1) * B):
                col_K[b], col_first[b] = rows[g], start[g] * B
    return ok, which, first, col, K, col_pos, col_K, col_first, first * B


def _sample_columns(masses, score, g: int, pos: np.ndarray, B: int, prog) -> Optional[tuple]:
    """What :func:`~..kernels.score.score_group`'s ``sample`` needs for row group ``g``'s target positions ``pos``
    (int64, host), besides the class masses: None unless per-sample inputs reweight their input nodes. Every node over
    a position reweighted by the same weights (or none of them reweighted), the column of sample ``b`` of the ``p``-th
    position reads its nodes' rows and weights: ``(nodes, positions, offsets)`` -- every position's input nodes on the
    device (int64 [n, rows of the group], kept on the program), and the positions and every column's first weight
    (int64, host: the query uploads them with its other tables, as a copy from the host waits for the device). Every
    position's weights' row is kept per session (its class masses, by weak reference)."""
    if masses.lognorm is None:
        return None
    rows = prog.__dict__.setdefault("sample_rows", {})
    kept = rows.get(g)
    if kept is None or kept[0]() is not masses:
        nodes = score.nodes[g]
        at = np.where(nodes >= 0, nodes, 0)
        tr = np.where(nodes >= 0, masses.token_row_host[at], -2)           # -2: no node
        real = tr != -2
        first = np.where(real.any(axis = 1), tr[np.arange(len(tr)), real.argmax(axis = 1)], -1)
        mixed = ~(np.where(real, tr, first[:, None]) == first[:, None]).all(axis = 1)
        kept = rows[g] = (weakref.ref(masses), first, mixed)
    pos = np.asarray(pos, dtype = np.int64)
    status, offset = _sample_offsets(kept[1], kept[2], pos, B, masses.token_stride, masses.token_width,
                                     masses.token_ids is not None)
    if status == 1:
        raise NotImplementedError("Conditionals at a position whose input nodes are reweighted by different per-sample "
                                  "inputs (or some only) are not supported.")
    if status == 2:
        return None
    nodes = prog.__dict__.setdefault("sample_nodes", {})
    if g not in nodes:
        nodes[g] = torch.from_numpy(np.maximum(score.nodes[g], 0)).to(prog.dev)
    return nodes[g], pos, offset


@njit(cache = True)
def _sample_offsets(first, mixed, pos, B, stride, width, topk):
    """``(status, offsets)`` of :func:`_sample_columns`' positions ``pos`` (``first``: per position, its nodes' weights'
    row, -1 for none; ``mixed``: nodes of different rows): status 1 if a position's nodes are reweighted by different
    inputs (or, ``topk``, some positions' only), 2 if no position's are, else 0 and every column's first weight
    (``(first + b x stride) x width``, -1 for a position without), sample by sample within a position."""
    none = 0
    for i in range(pos.size):
        if mixed[pos[i]]:
            return 1, np.empty(0, dtype = np.int64)
        if first[pos[i]] < 0:
            none += 1
    if topk and 0 < none < pos.size:
        return 1, np.empty(0, dtype = np.int64)
    if none == pos.size:
        return 2, np.empty(0, dtype = np.int64)
    offset = np.empty(pos.size * B, dtype = np.int64)
    for i in range(pos.size):
        f = first[pos[i]]
        for b in range(B):
            offset[i * B + b] = (f + b * stride) * width if f >= 0 else -1
    return 0, offset


@njit(cache = True)
def _target_rows(tgt):
    """``(rank, M, positions)`` of the targets ``tgt`` (bool [B, n]): every target's row (int64 [B, n], sample by
    sample, positions in order: the targets before it; a non-target's the targets before it less one), their number,
    and the positions some sample targets."""
    B, n = tgt.shape
    rank = np.empty((B, n), dtype = np.int64)
    positions = np.zeros(n, dtype = np.bool_)
    M = 0
    for b in range(B):
        for t in range(n):
            if tgt[b, t]:
                M += 1
                positions[t] = True
            rank[b, t] = M - 1
    return rank, M, positions


@njit(cache = True)
def _column_rows(tgt, rank, pos):
    """Every column's row (int64 [positions x B], column ``p * B + b`` sample ``b`` at position ``pos[p]``; -1 where it
    is not a target)."""
    B = tgt.shape[0]
    out = np.empty(pos.size * B, dtype = np.int64)
    for p in range(pos.size):
        for b in range(B):
            out[p * B + b] = rank[b, pos[p]] if tgt[b, pos[p]] else -1
    return out


@njit(cache = True)
def _host_evidence(miss, data, token_class):
    """``(tokens, classes, missing, bad)`` of a query's evidence on the host (``miss`` bool [B, n], ``data`` [B, n]):
    every token (int64, 0 where missing), its class (int32, ``token_class``'s, -1 where missing) and the missing flags
    ([B, n] each, for their upload), and the first observed position (flat) whose token is not in the vocabulary (-1:
    none; a negative one counts from its end, as an index does)."""
    B, n = miss.shape
    V = token_class.size
    x, cls, m = np.empty((B, n), dtype = np.int64), np.empty((B, n), dtype = np.int32), np.empty((B, n), dtype = np.bool_)
    for b in range(B):
        for t in range(n):
            m[b, t] = miss[b, t]
            if miss[b, t]:
                x[b, t] = 0
                cls[b, t] = -1
            else:
                v = data[b, t]
                k = v + V if v < 0 else v
                if k < 0 or k >= V:
                    return x, cls, m, b * n + t
                x[b, t] = v
                cls[b, t] = np.int32(token_class[k])
    return x, cls, m, -1


def _scope_ivs(td, external) -> np.ndarray:
    """:func:`~.plans.scope_intervals` of a session's gated scopes, kept on its inputs (for the program ``td``)."""
    kept = getattr(external, "_scope_ivs", None)
    if kept is None or kept[0] is not td:
        kept = external._scope_ivs = (td, scope_intervals(td, external.scopes))
    return kept[1]


def check(backend, data: torch.Tensor, precision: str, storage: str = "dense"):
    if precision not in F.PRECISIONS:
        raise ValueError(f"`precision` must be one of {sorted(F.PRECISIONS)}, got {precision!r}.")
    if storage not in STORAGES:
        raise ValueError(f"`storage` must be one of {list(STORAGES)}, got {storage!r}.")
    if backend.device.type != "cuda":
        raise NotImplementedError(f"The dfa_exact backend runs on CUDA only, but the constrained circuit is on "
                                  f"{backend.device}. Move it with `cc.to('cuda')`.")
    if data.dim() != 2 or data.size(1) != backend.n:
        raise ValueError(f"`data` must be [batch, {backend.n}], got {list(data.shape)}.")


def of_a_chain(backend, session, data: torch.Tensor, missing: torch.Tensor, targets: Optional[torch.Tensor], precision: str, storage: str,
               return_log_marginal: bool = False, candidates: Optional[torch.Tensor] = None, marginal: bool = False):
    """:func:`conditional` (or :func:`~.marginal.marginal`) of evidence on the host under a chain's ``session`` (:class:`~.chain.Session`), if its kernels answer the
    question; else None."""
    check(backend, data, precision, storage)
    if session.batch not in (1, data.size(0)):
        raise ValueError(f"The decoder's per-sample inputs have a batch of {session.batch}: a query's must be the "
                         f"same (or theirs 1), got {data.size(0)}.")
    found = session.ask(data, missing, None if marginal else missing if targets is None else targets, candidates, return_log_marginal)
    if found is not None:
        return found[0] if marginal else found[::-1] if return_log_marginal else found[1]
    if marginal:
        miss = host_mask(missing, *data.shape)
        return session.marginal(data, miss)
    miss, tgt = _masks(missing, targets, *data.shape)
    return session.conditional(data, miss, tgt, return_log_marginal, candidates)


def class_weights(backend, *args, **kwargs):
    """
    The forward and top-down passes of a conditional query (:func:`weights_of`), its class weights by row group.

    :returns: ``(groups, masses)``: per row group with a target position, ``(group, its target positions (host),
        weights [rows, rows of the group], row [positions x B, classes], rep)``: column ``p * B + b`` (sample ``b`` of
        the ``p``-th position) class ``c``'s weights at row ``row[p * B + b, c]`` (int32; -1: dead, -inf), a row shared
        by the classes with the same live pairs -- ``rep`` (None, or int32 [positions x B, classes]) every class's
        representative, its row's owner (see :class:`~..kernels.score.ClassWeightRows`) -- and the class masses the
        query read (:class:`~..state.ClassMasses`)
    """
    groups, buf, rows, masses = weights_of(backend, *args, **kwargs)
    return _by_group(backend, groups, buf, rows), masses


def _by_group(backend, groups: list, buf: torch.Tensor, rows) -> list:
    """:func:`class_weights`' groups, of :func:`weights_of`'s weights."""
    score, ends = score_tables(backend.program()), [f for _, _, f in groups[1:]] + [rows.row.size(0)]
    return [(g, pos, buf[rows.starts[i]:rows.starts[i + 1]].view(-1, len(score.rows[g])), rows.row[f:end], None if rows.rep is None else rows.rep[f:end])
            for i, ((g, pos, f), end) in enumerate(zip(groups, ends))]


def weights_of(backend, data: torch.Tensor, missing: torch.Tensor, positions: np.ndarray, precision: str = "fp32",
                  held: Optional[dict] = None, observed: Optional[np.ndarray] = None, layout = None,
                  report: Optional[dict] = None, storage: str = "auto", carry: Optional[dict] = None,
                  external = None, masses = None, evidence: Optional[tuple] = None):
    """
    The forward and top-down passes of a conditional query: the log class weights of every input node over the
    target ``positions`` (bool [n], host), every sample's, summed per row of the class masses (see
    :mod:`.score`), in ``dfa_class_flow``: the live rows alone (:class:`~..kernels.score.ClassWeightRows`).

    :param missing: [B, n] bool on the device, True where a token is missing
    :param held: see :func:`conditional`
    :param observed: None, or bool [n] (host): the positions some sample observes (read off ``missing`` if None)
    :param report: None, or a dict where the query leaves its :class:`~.plans.QueryPlan` (``"plan"``), its
        :class:`~..kernels.live.Liveness` (``"liveness"``; None when it observes nothing, dense), its
        :class:`~..kernels.compact.CompactLayout` (``"compact"``; None when dense), the storage it used (``"storage"``,
        "dense" or "compact"), whether it computed again the values held in the other one (``"dropped"``) and the
        storages holding the held values it did not read (``"parked"``, see :func:`~..kernels.compact.compact_buffers`)
    :param layout: None, or ``(groups, (col, K, col_pos, col_K, col_first, group_first))``: :func:`_layout`'s groups,
        and its arrays already on the device -- copied before the query launches anything, as copies from the host
        wait for the stream
    :param storage: see :func:`conditional`
    :param carry: see :func:`conditional`
    :param external: see :func:`conditional`
    :param masses: None, or the query's class masses (:meth:`~..state.State.masses` of ``external``) if already
        taken
    :param evidence: None, or ``(x, obs_class)`` on the device if already built: the tokens (int64 [B, n], 0 where
        missing) and their classes (int32 [B, n], -1 where missing)
    :returns: ``(groups, buf, rows, masses)``: :func:`_layout`'s groups, the weights (flat) with their :class:`~..kernels.score.ClassWeightRows`, and the class masses the query
        read (:class:`~..state.ClassMasses`)
    """
    prog, td, dev = backend.program(), backend.top_down_program(), backend.device
    B = data.size(0)
    if layout is None:
        groups, col, K, blocks = _layout(backend, positions, B)
        layout = (groups, tuple(torch.from_numpy(a).to(dev) for a in (col, K, *blocks)))
    groups, (col, K, col_pos, col_K, col_first, group_first) = layout
    if observed is None:
        observed = (~missing).any(dim = 0).cpu().numpy()
    if evidence is None:
        x = torch.where(missing, 0, data.to(dev).long())                      # missing tokens: any valid id
        obs_class = torch.where(missing, -1, backend.token_classes.token_class[x]).contiguous()
    else:
        x, obs_class = evidence
    held = held or {}
    masses = backend.state.masses(external) if masses is None else masses
    prog.transitions(masses)                            # (the query's transition tables, grouped or not: fixed here)
    succ = live_successors(prog, masses)                # (per-sample inputs that rule classes out: theirs)
    if external is not None:                            # values that differ per sample, or cheaper per sample
        observed = observed | external.observed_under(prog, masses)
    # compact, a query needs its liveness even with nothing observed: every column is live, but only the regions it
    # computes per sample get rows (none, every value input-independent, inside fast_inference)
    # -- and with its lists, its class weights' rows and its layout's counts in one go where launches can be issued natively
    always = set_weights_always(prog)
    lv, rows = None, None
    if (observed.any() or succ is not None or storage == "compact") and storage != "dense" and not always:
        lv, rows = opening(prog, obs_class, B, succ, col_pos, col_K, col_first, group_first, backend.token_classes.stored_of_class) or (None, None)
    if lv is None and (observed.any() or storage != "dense" or succ is not None):
        lv = liveness(prog, obs_class, B, succ)
    # the class weights' rows, issued while the liveness runs -- they read its live pairs alone, and the layout below
    # waits for its counts (the lists with their ranks first, as the layout reads them: built once) --, unless a dense
    # query observing nothing may give the liveness up below (its rows then every column's, as they were)
    early = lv is not None and (observed.any() or succ is not None or storage == "compact")
    # on an automaton whose class weights go through the pairs' class sets whatever the storage (:mod:`..kernels.score.set_weights`), the query's lists first and its rows
    # from them: the lists by class, as large as every other table together at long lengths, are then not read at all. With nothing observed every column is live for
    # every sample, so a position's samples share their lists
    sets = None
    if always:
        if lv is not None and storage != "dense":
            lv.lists(rank = True)
        sets = set_weight_lists(prog, lv if observed.any() or succ is not None else None, col_pos, col_K, B, most_live_columns(prog, lv, positions))
        if sets is not None:
            rows = set_weight_rows(prog, sets, lv, col_pos, col_K, col_first, group_first, B, backend.token_classes.stored_of_class)
    if early and rows is None:
        if storage != "dense":
            lv.lists(rank = True)
        rows = class_weight_rows(prog, lv, col_pos, col_K, col_first, group_first, B,
                                 backend.token_classes.stored_of_class)
    valid, kept = backend.state.prior_validity(masses.version)
    prior = prior_regions(prog, observed, B, kept, lv)
    pf = backend.state.prior_flows(np.zeros(len(backend.sum_regions), dtype = bool))
    once, pf_valid = top_down_prior(prog, td, observed, B, kept, lv), pf["valid"].copy()
    if external is not None and external.scopes:                            # under gates of a batch: their nodes'
        once = once & ~_scope_ivs(td, external)                             # children's values are every sample's own

    def plan_for(held):
        top = dict(program = td, once = once, valid = pf_valid, held = held.get("top_down"), scoring = True)
        return query_plan(prog, observed, positions, valid.numpy(), prior, held = held.get("inside"), top_down = top)

    plan = plan_for(held)
    move = held.get("inside")                           # compact: the held inside values it reads get its rows
    carry, partial = partial_carry(prog, plan, carry)
    if move is not None and carry is not None and worth_parking(prog, carry):
        move = held_moves(prog, carry, move & read_regions(prog, plan))
    if partial is not None:
        move = partial if move is None else move | partial
    storage, compact = resolve_storage(backend, storage, B, True, lv, plan, plan.top_down.per_sample, move)
    dropped = held_elsewhere(storage, held.values(), carry)
    if dropped:                                         # held in the other storage: computed again
        held, carry, move, partial = {}, None, None, None
        plan = plan_for(held)
        if compact is not None:
            compact = query_layout(backend, lv, plan, plan.top_down.per_sample, None)
    inputs_only = compact is not None and not plan.sample.any() and (move is None or not move.any())
    parked = []
    if compact is not None:                             # rows for the per-sample values only, walked in their own
        bufs, parked = compact_buffers(backend, compact, B, inputs_only, carry, move)   # order, the held ones it
    else:                                                                              # reads re-gathered into them
        if lv is not None and not observed.any() and succ is None:   # (laid out for "auto", but dense: nothing to
            lv = None                                                 # prune)
        if lv is not None:
            lv.order(per_sample_intervals(prog, plan))
        bufs = backend.state.buffers(B)
    # (of the held top-down values those that are still a sample's own: where no row observes anything any more, every sample's are the same, made once, and have no rows here)
    moved = None if compact is None or carry is None else carry["regions"] & plan.top_down.per_sample
    if moved is not None and moved.any():
        flows = regather_into(backend.state, prog, carry["layout"], compact, moved, carry["parents"],
                              lambda: backend.state.flows(B, bufs, compact))
    else:
        flows = backend.state.flows(B, bufs, compact)
    if rows is None:
        rows = class_weight_rows(prog, lv, col_pos, col_K, col_first, group_first, B,
                                 backend.token_classes.stored_of_class)
    class_weight_walk(rows, prog, lv, compact)
    # through the pairs' class sets, on an automaton whose classes share most of their pairs: the launches write the sets' rows, the classes' are summed from them
    # (:mod:`..kernels.score.set_weights`). Their lists here, before the passes are issued: what they wait for on the device is the liveness alone, not the forward pass;
    # with nothing observed every column is live for every sample, so a position's samples share their lists, whatever the storage
    if not always and set_weights_apply(prog, lv, compact):
        sets = set_weight_lists(prog, lv if observed.any() or succ is not None else None, col_pos, col_K, B, [rows.walk[t] for t in np.nonzero(positions)[0].tolist()])
    gates = F.gate_context(backend, external)
    hold = None if partial is None or compact is None else dict(regions = partial, fresh = carry["fresh"])
    forward = lambda p, **kw: F.run_forward(backend, bufs, p, x, missing, obs_class, lv, precision, compact, masses,
                                            gates = gates, **kw)
    plan = F.kept_values(backend, plan, lambda: plan_for(held), forward, valid)   # (in pieces first when its values
    if report is not None:                                                        # kept once do not fit)
        report.update(plan = plan, liveness = lv, compact = compact, inputs_only = inputs_only, storage = storage,
                      dropped = dropped, parked = parked, partial = partial if compact is not None else None)
    forward(plan, hold = hold)
    valid |= plan.todo

    buf = backend.state.storage_view("dfa_class_flow", rows.starts[-1])
    cw = dict(buf = buf, col = col, K = K, rows = rows)
    written = buf
    if sets is not None:
        written = backend.state.storage_view("dfa_set_flow", sets.size)
        cw.update(sets = sets, set_buf = written)
    if plan.top_down.cw_fill:                           # (every weight stored by the launch writing it first: no fill)
        written.fill_(-float("inf"))
    run_backward(backend, bufs, flows, plan, x, missing, obs_class, lv, precision, class_weights = cw,
                 masses = masses, compact = compact, gates = gates)
    if sets is not None:
        combine_set_weights(prog, cw, col_K)
    return groups, buf, rows, masses


def conditional(backend, data: torch.Tensor, missing_mask: Optional[torch.Tensor] = None,
                targets: Optional[torch.Tensor] = None, precision: str = "bf16", return_log_marginal: bool = False,
                held: Optional[dict] = None, candidates: Optional[torch.Tensor] = None, report: Optional[dict] = None,
                storage: str = "auto", carry: Optional[dict] = None, external = None):
    """
    ``log p(x_t = v | e, C)`` for every target ``(b, t)`` and token ``v`` (or candidate ``v``): one row per target, in
    the order ``dense[targets]`` lists them (sample by sample, positions in order); -inf rows where ``p(e, C) = 0``.

    :param data: [B, n] token ids (ignored where missing)
    :param missing_mask: None (everything observed), [n] or [B, n]; True where a token is marginalized
    :param targets: None (every missing position of every sample), or a bool mask [n] or [B, n] of missing positions
    :param precision: "bf16" (the default: the conditionals as accurate as at "tf32"), "fp32" (fp32-level) or
        "tf32" (see :data:`~.forward.PRECISIONS`), for the sum layers' and the scoring's matrix products -- the log
        marginals too (``return_log_marginal``); a token table in bf16 (inside a ``pyjuice.fast_inference`` scope
        allowing bf16 parameter copies) is read in tf32
    :param return_log_marginal: also return ``log p(e, C)`` of every row's sample, [rows]
    :param held: None, or what the buffers hold for this query, as a caching engine decides (see :mod:`.plans`):
        a dict with ``inside`` and ``top_down``, each None or bool [sum regions]
    :param candidates: None (every token), or [B, n, k] token ids (see :mod:`pyjuice.constraints.evidence`): a target
        ``(b, t)``'s row scores ``candidates[b, t]`` only (:func:`~.score.score_group`); ids outside the vocabulary
        pad, and get -inf
    :param report: None, or a dict where the query leaves its :class:`~.plans.QueryPlan`,
        :class:`~..kernels.live.Liveness` and :class:`~..kernels.compact.CompactLayout` (see :func:`class_weights`;
        none when it computes nothing)
    :param storage: "auto" (the default), "dense" or "compact": how the query keeps its per-sample values -- every
        lane of every block, or only the pairs of each sample's live columns, and only of the regions the query needs
        per sample (see :mod:`~..kernels.compact`) -- and, compact, no per-sample inside value at all where it computes
        and holds none (a prefix's next token on an HMM: every per-sample scope holds the prefix's last position).
        Compact takes far less memory when the evidence leaves few live columns, and skips the dead lanes' work; but
        every pair of a sample's live columns has a lane, joined or not, so it takes more where the automaton joins
        few of them (sparse evidence on a wide automaton). "auto" picks the one whose buffers are smaller
        (:func:`~..kernels.compact.resolve_storage`); values held in the other storage are computed again
    :param carry: compact, the values ``held`` marks are in ``node_mars`` and ``node_flows`` as a previous query laid
        them out, not yet as this one does: a dict with that query's ``layout`` (its
        :class:`~..kernels.compact.CompactLayout`), the regions whose inside (``inside``) and top-down (``regions``)
        values it holds (bool [sum regions] each) and every row's ``parents`` there (int64 [B] on the device), and the
        inside values earlier queries left in storages of their own (``parked``, see
        :func:`~..kernels.compact.compact_buffers`); those the query reads are re-gathered
        (:func:`~..kernels.compact.regather`), the other inside values stay where they are
    :param external: None, or a decoder session's per-sample inputs (:class:`~..state.ExternalInputs`), e.g. soft
        evidence: every input node's tokens then weigh ``q(v) = p(v) w(v) / Z`` -- a target's too (or ``p(v) w(v)`` at
        a position its value mask leaves free: missing too, so a target may be there)
    :returns: [rows, V], or [rows, k] with ``candidates``
    """
    check(backend, data, precision, storage)
    n, dev = backend.n, backend.device
    B = data.size(0)
    external = backend.query_inputs(external)
    if external is not None and external.batch not in (1, B):
        raise ValueError(f"The decoder's per-sample inputs have a batch of {external.batch}: a query's must be the "
                         f"same (or theirs 1), got {B}.")
    if external is not None and external.free is not None:                 # (a decoder's queries have them already)
        miss = host_mask(missing_mask, B, n)
        missing_mask = torch.from_numpy(miss | external.free_host)
    miss, tgt = _masks(missing_mask, targets, B, n)                          # on the host: the query's one wait
    if isinstance(external, chain.Session):
        found = external.conditional(data.cpu(), miss, tgt, return_log_marginal, candidates)
        if found is not None:
            return found
        external = external.general()
    V = backend.token_classes.token_class.numel()
    width = V if candidates is None else candidates.size(2)
    rank, M, positions = _target_rows(tgt)                                   # a target's row, the rows, positions
    if M == 0 or not backend.satisfiable:
        out = torch.full((M, width), -float("inf"), device = dev)
        return (out, torch.full((M,), -float("inf"), device = dev)) if return_log_marginal else out

    prog = backend.program()
    score = score_tables(prog)
    groups, col, K, blocks = _layout(backend, positions, B)
    masses = backend.state.masses(external)                                  # (the query's, read twice)
    cols = [_sample_columns(masses, score, g, pos, B, prog) for g, pos, _ in groups]
    # the scoring's rounds: a row group each, or all of them in one, where the scope keeps their token tables and their columns are of one kind
    sizes, places = [len(pos) * B for _, pos, _ in groups], [pos for _, pos, _ in groups]
    together = param_copies_allowed() and masses.tables is None and len({c is None for c in cols}) == 1 and fits_together(sizes)
    if together:
        places, cols = [blocks[0]], [None if cols[0] is None else (score_places(prog).nodes, blocks[0], np.concatenate([c[2] for c in cols]))]
    # every round's columns' rows (-1: a sample not targeting the position) and positions, the per-sample columns' weights' offsets, every row's (sample,
    # position) under candidates, the layout and the evidence: in one copy
    out_rows = [_column_rows(tgt, rank, pos) for pos in places]                               # column p * B + b
    offsets = [np.zeros(0, dtype = np.int64) if c is None else c[2] for c in cols]
    rows_bt = [np.ascontiguousarray(a) for a in np.nonzero(tgt)] if candidates is not None else []          # every row's (sample, position)
    G = len(places)
    ev = []
    if data.device.type == "cpu":                       # (a decoder's evidence, kept on the host): every token, and
        classes = backend.token_classes.host()                                # its class, built here, in the copy
        *ev, bad = _host_evidence(miss, data.numpy(), classes)
        if bad >= 0:
            raise IndexError(f"Token {int(data.view(-1)[bad])} is not in the vocabulary of {classes.size} tokens.")
    given = on_device([col, K, *blocks, *out_rows, *places, *offsets, *rows_bt, *ev], dev)
    out_rows, places, offsets = given[6:6 + G], given[6 + G:6 + 2 * G], given[6 + 2 * G:6 + 3 * G]
    cand = None
    if candidates is not None:                                                # every row's candidates, [M, k]
        cand = candidates.to(dev)[given[6 + 3 * G], given[7 + 3 * G]].to(torch.int32).contiguous()
    samples = [None if c is None else
               dict(nodes = c[0], row = masses.row, stride = masses.stride, lognorm = masses.lognorm,
                    logw = masses.token_logw, offset = offset, width = masses.token_width, ids = masses.token_ids) for c, offset in zip(cols, offsets)]
    evidence = None
    if ev:                                              # (the last three arrays, [B, n] each)
        x, classes_of, missing = given[-3:]
        evidence = (x, classes_of)
    else:
        missing = F.missing_tensor(missing_mask, B, n, dev) if missing_mask is None or missing_mask.is_cuda else \
            torch.from_numpy(miss).to(dev)
    with torch.no_grad():
        _, buf, rows, _ = weights_of(backend, data, missing, positions, precision, held,
                                     observed = (~miss).any(axis = 0), layout = (groups, tuple(given[:6])), report = report,
                                     storage = storage, carry = carry, external = external, masses = masses,
                                     evidence = evidence)
        own = [None] * len(groups)                                          # (the nodes that have a table a sample)
        if masses.tables is not None:
            own = [masses.tables.columns(backend.input_range[0] + score.nodes[g][pos[0]]) for g, pos, *_ in groups]
        if (masses.token_ids is not None or any(c is not None for c in own)) and cand is None:   # only the tokens with a
            out = torch.full((M, width), -float("inf"), device = dev)
        else:
            out = torch.empty(M, width, device = dev)
        log_marginal = torch.empty(M + 1, device = dev) if return_log_marginal else None
        enum = enumerated_args(prog, masses)
        if together:
            at, (table, table_at) = score_places(prog), backend.state.token_places([g for g, _, _ in groups], score, precision)
            _, _, col_pos, col_K, col_first, group_first = given[:6]
            logz = score_group(out, table, buf, rows.row, at.rows, masses.table, out_rows[0], backend.token_classes, F.PRECISIONS[precision], col_pos, enum, candidates = cand,
                               sample = samples[0], rep = rows.rep,
                               together = Together(rows = [len(score.rows[g]) for g, _, _ in groups], blocks = sizes, off = rows.off, first = col_first, col_K = col_K,
                                                   group_first = group_first, place = at.place, table_at = table_at))
            if log_marginal is not None:
                log_marginal[torch.where(out_rows[0] >= 0, out_rows[0], M)] = logz
        for gi, ((g, pos, w, row, rep), sample) in enumerate(zip([] if together else _by_group(backend, groups, buf, rows), samples)):
            out_row = out_rows[gi]
            if own[gi] is not None:
                every = own[gi].size == score.nodes[g].shape[1]
                logz = score_sample_tables(out, w if every else w[:, own[gi]], row, score_nodes(prog, backend, g, pos, own[gi], every),
                                           masses.tables, places[gi], out_row, backend.token_classes, cand)
                if every:
                    if log_marginal is not None:
                        log_marginal[torch.where(out_row >= 0, out_row, M)] = logz
                    continue
                theirs = (out.clone(), logz)                                # (the position's other nodes: added below)
            table = backend.state.token_table(g, score.rows[g], precision)
            logz = score_group(out, table, w, row, score.rows_t[g], masses.table, out_row, backend.token_classes,
                               F.PRECISIONS[precision], places[gi], enum, candidates = cand,
                               sample = sample, rep = rep)
            if own[gi] is not None:
                logz = add_scores(out, logz, *theirs, out_row)
            if log_marginal is not None:
                log_marginal[torch.where(out_row >= 0, out_row, M)] = logz
    return (out, log_marginal[:M]) if return_log_marginal else out

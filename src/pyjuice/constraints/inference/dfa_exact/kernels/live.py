"""
Evidence pruning. A column at boundary ``t`` is LIVE for a sample when the automaton can be there given the
sample's evidence: reachable from the initial state reading tokens of the observed classes on ``[0, t)`` (where a
token is missing, any class -- or, under a decoder session's per-sample inputs, any class some input node there gives
a mass: top-k soft evidence weighs every token that is not a candidate nothing, so a class without one is ruled out,
see :func:`live_successors`), and still able to reach acceptance reading such tokens on ``[t, n)``. A slot ``(i, j)`` of
a block over ``[a, b)`` is live when ``i`` is live at ``a`` and ``j`` at ``b``. Every kernel computes the live slots
only and writes -inf to the others, which is exact: a live result reads a dead slot only as a term that is -inf
anyway --

* ``input @ block`` reads ``R[q, j]`` for a successor ``q`` of a live ``i`` through an allowed class: ``q`` is
  reachable, so if it is dead it cannot accept, and neither can any path ``q -> j -> acceptance`` (through a class
  ruled out, the term's mass is -inf whatever ``R`` holds);
* ``block @ input`` reads ``L[i, q]`` for a predecessor ``q`` of a live ``j``: ``q`` can accept (through ``j``), so if
  it is dead it is unreachable, and so is any path ``initial -> i -> q``;
* ``block @ block`` reads both at a shared column, which, dead, is unreachable or cannot accept;
* a sum acts on each slot alone.

So an observed prefix pins every block before it to one column per sample, and a sample whose evidence breaks the
constraint keeps no live slot at all (its marginal is -inf).

A block kept once for every sample (``prior_mars``, see :mod:`.plans`) is computed without pruning, so its dead
slots hold finite values. The arguments above still make every such slot a term of a dead product -- it is only ever
added to -inf -- so the values stay exact. They do enter the maxima ``block @ block`` shifts its exponentials by, which
can flush a live entry's terms: the tiles where that happens are computed again exactly (see
:func:`~.kernels.prod.block_block._block_block_tile`).
"""

from dataclasses import dataclass
from typing import Any, List, Optional

import numpy as np
import torch
import triton
import triton.language as tl

from pyjuice.utils import launches
from pyjuice.utils.kernel_launcher import triton_jit
from pyjuice.utils.util import host_cdiv, host_next_power_of_2

from .common import _exit_width, _interval, _next_col, _pair, grid_chunks



@triton.jit
def _mark_successors(live, base, q, f, oc, next_col, delta, state_id, col_of_state, succ_ptr, succ, t, n, W, C, K,
                     TILE: tl.constexpr, HOMOGENEOUS: tl.constexpr):
    """Forward sweep, boundary ``t`` -> ``t + 1``: the live columns ``q`` (``f``) mark their successors live at
    ``t + 1``, through the observed class ``oc`` only, or every successor when the token is missing (``oc`` -1)."""
    ones = tl.full([TILE], 1, dtype = tl.int8)
    if oc >= 0:                                                             # through the observed class only
        s = _next_col(next_col, delta, state_id, col_of_state, t, q, oc, f, K, W, C, HOMOGENEOUS)
        s = tl.where((t + 1 == n) & (s >= 0), 0, s)
        tl.store(live + base + (t + 1) * W + s, ones, mask = f & (s >= 0))
    else:                                                                   # to every successor
        e0 = tl.load(succ_ptr + t * (W + 1) + q, mask = f, other = 0)
        e1 = tl.load(succ_ptr + t * (W + 1) + q + 1, mask = f, other = 0)
        for k in range(0, tl.max(e1 - e0, axis = 0)):
            em = f & (e0 + k < e1)
            tl.store(live + base + (t + 1) * W + tl.load(succ + e0 + k, mask = em, other = 0), ones, mask = em)


@triton.jit
def _reach_back(live, back, base, q, qm, oc, next_col, delta, state_id, col_of_state, succ_ptr, succ, t, n, W, C, K,
                TILE: tl.constexpr, HOMOGENEOUS: tl.constexpr):
    """Backward sweep, boundary ``t + 1`` -> ``t``: the columns ``q`` (``qm``) can reach acceptance if a successor
    can (``back``, through the observed class ``oc`` or any class); stored in ``back`` and ANDed into ``live``."""
    g = tl.zeros([TILE], dtype = tl.int32)
    if oc >= 0:                                                             # the observed class's successor
        s = _next_col(next_col, delta, state_id, col_of_state, t, q, oc, qm, K, W, C, HOMOGENEOUS)
        s = tl.where((t + 1 == n) & (s >= 0), 0, s)
        g = (qm & (s >= 0) & (tl.load(back + base + (t + 1) * W + s, mask = qm & (s >= 0), other = 0) != 0)
             ).to(tl.int32)
    else:                                                                   # any successor
        e0 = tl.load(succ_ptr + t * (W + 1) + q, mask = qm, other = 0)
        e1 = tl.load(succ_ptr + t * (W + 1) + q + 1, mask = qm, other = 0)
        for k in range(0, tl.max(e1 - e0, axis = 0)):
            em = qm & (e0 + k < e1)
            s = tl.load(succ + e0 + k, mask = em, other = 0)
            g = g | (em & (tl.load(back + base + (t + 1) * W + s, mask = em, other = 0) != 0)).to(tl.int32)
    tl.store(back + base + t * W + q, g.to(tl.int8), mask = qm)
    fwd = tl.load(live + base + t * W + q, mask = qm, other = 0)
    tl.store(live + base + t * W + q, ((fwd != 0) & (g != 0)).to(tl.int8), mask = qm)


@triton_jit
def _liveness_kernel(live, back, obs_class, next_col, delta, state_id, col_of_state, succ_ptr, succ, width, ps, ss, n,
                     W, C, K, TILE: tl.constexpr, HOMOGENEOUS: tl.constexpr):
    """One program per sample: ``live[b, t, q]`` (int8 [B, n + 1, W]; boundary ``n`` is the sequence end, column 0),
    forward reachability by a sweep over boundaries -- every live column marks its successors -- then ANDed with
    ``back`` (the same shape, scratch), whether acceptance can be reached, by a sweep the other way -- every column
    reads its successors. ``succ_ptr`` / ``succ``: every column's distinct successors (a CSR as
    :class:`~.transitions.TransitionTables` grouped), the sample's ``ps`` / ``ss`` apart (0: every sample's). A barrier
    makes each boundary visible to every lane before the next."""
    b = tl.program_id(0).to(tl.int64)
    base = b * (n + 1) * W
    succ_ptr += b * ps                                                      # the sample's successor lists
    succ += b * ss
    lanes = tl.arange(0, TILE)
    tl.store(live + base + lanes, (lanes == 0).to(tl.int8), mask = lanes < W)          # the initial column
    for t in range(0, n):
        nxt = _exit_width(width, t + 1, n)
        for j0 in range(0, nxt, TILE):
            tl.store(live + base + (t + 1) * W + j0 + lanes, tl.zeros([TILE], dtype = tl.int8), mask = j0 + lanes < nxt)
        tl.debug_barrier()
        oc = tl.load(obs_class + b * n + t)
        for q0 in range(0, tl.load(width + t), TILE):
            q = q0 + lanes
            f = (q < tl.load(width + t)) & (tl.load(live + base + t * W + q, mask = q < W, other = 0) != 0)
            _mark_successors(live, base, q, f, oc, next_col, delta, state_id, col_of_state, succ_ptr, succ, t, n, W, C,
                             K, TILE, HOMOGENEOUS)
        tl.debug_barrier()
    tl.store(back + base + n * W, tl.full([], 1, dtype = tl.int8))
    for tt in range(0, n):
        t = n - 1 - tt
        tl.debug_barrier()
        oc = tl.load(obs_class + b * n + t)
        E = tl.load(width + t)
        for q0 in range(0, E, TILE):
            q = q0 + lanes
            _reach_back(live, back, base, q, q < E, oc, next_col, delta, state_id, col_of_state, succ_ptr, succ, t, n,
                        W, C, K, TILE, HOMOGENEOUS)


@triton_jit
def _live_forward_kernel(live, obs_class, next_col, delta, state_id, col_of_state, succ_ptr, succ, width, ps, ss, t, n,
                         W, C, K, TILE: tl.constexpr, HOMOGENEOUS: tl.constexpr):
    """Boundary ``t`` -> ``t + 1`` of :func:`_liveness_kernel`'s forward sweep as one launch, programs over (sample,
    tile of the boundary's columns): ``live`` holds the boundaries up to ``t``, and zeros after (concurrent marks of a
    column all write 1)."""
    b = tl.program_id(0).to(tl.int64)
    q = tl.program_id(1) * TILE + tl.arange(0, TILE)
    base = b * (n + 1) * W
    qm = q < tl.load(width + t)
    f = qm & (tl.load(live + base + t * W + q, mask = qm, other = 0) != 0)
    _mark_successors(live, base, q, f, tl.load(obs_class + b * n + t), next_col, delta, state_id, col_of_state,
                     succ_ptr + b * ps, succ + b * ss, t, n, W, C, K, TILE, HOMOGENEOUS)


@triton_jit
def _live_backward_kernel(live, back, obs_class, next_col, delta, state_id, col_of_state, succ_ptr, succ, width, ps, ss,
                          t, n, W, C, K,
                          TILE: tl.constexpr, HOMOGENEOUS: tl.constexpr):
    """Boundary ``t + 1`` -> ``t`` of :func:`_liveness_kernel`'s backward sweep as one launch, programs over (sample,
    tile of the boundary's columns): ``back`` holds the boundaries after ``t``."""
    b = tl.program_id(0).to(tl.int64)
    q = tl.program_id(1) * TILE + tl.arange(0, TILE)
    base = b * (n + 1) * W
    _reach_back(live, back, base, q, q < tl.load(width + t), tl.load(obs_class + b * n + t), next_col, delta,
                state_id, col_of_state,
                succ_ptr + b * ps, succ + b * ss, t, n, W, C, K, TILE, HOMOGENEOUS)


@triton.jit
def _live_columns(live, ivs, iv_of, iv_info, iv_table, width, k, tile, B, n, W, TILE: tl.constexpr):
    """Tile ``tile`` of sum interval ``k``'s ``B * slots`` columns (sample-major): ``(columns, in range, live, first
    column in the lists, slots)`` -- a column is live where its slot's two ends are live for its sample."""
    a = tl.load(ivs + k * 4).to(tl.int32)
    e = tl.load(ivs + k * 4 + 1).to(tl.int32)
    first = tl.load(ivs + k * 4 + 2)
    S, _, pairs = _interval(iv_of, iv_info, a, e, n)
    X = _exit_width(width, e, n)
    col = tile * TILE + tl.arange(0, TILE)
    m = col < B * S
    b = (col // S).to(tl.int64)
    v = _pair(iv_table, pairs, col % S, m, False)
    row = live + b * (n + 1) * W
    alive = m & (tl.load(row + a * W + v // X, mask = m, other = 0) != 0) & \
        (tl.load(row + e * W + v % X, mask = m, other = 0) != 0)
    return col, m, alive, first, S


@triton_jit
def _live_count_kernel(tile_live, live, ivs, iv_of, iv_info, iv_table, width, B, n, W, pid0, TILE: tl.constexpr):
    """One program per (sum interval, tile of its columns): the tile's live columns, at ``tile_live[ivs[k, 3] +
    tile]``."""
    k = tl.program_id(0)
    tile = pid0 + tl.program_id(1)
    col, m, alive, first, S = _live_columns(live, ivs, iv_of, iv_info, iv_table, width, k, tile, B, n, W, TILE)
    if tile * TILE < B * S:
        tl.store(tile_live + tl.load(ivs + k * 4 + 3) + tile, tl.sum(alive.to(tl.int32), axis = 0))


@triton_jit
def _live_order_kernel(tile_live, counts, perm, rank, reg_live, iv_regs, iv_reg_ptr, live, ivs, iv_of, iv_info,
                       iv_table, width, B, n, W, pid0, TILE: tl.constexpr):
    """One program per (sum interval, tile of its columns): ``perm`` lists the interval's live columns in order, then
    its dead ones, and ``rank`` holds every column's place among the live ones (-1 if dead), from the earlier tiles'
    live counts (:func:`_live_count_kernel`) and the tile's own prefix sums; the first tile writes the interval's
    count to ``counts`` and to its regions' ``reg_live``."""
    k = tl.program_id(0)
    tile = pid0 + tl.program_id(1)
    col, m, alive, first, S = _live_columns(live, ivs, iv_of, iv_info, iv_table, width, k, tile, B, n, W, TILE)
    t0 = tl.load(ivs + k * 4 + 3)
    tiles = (B * S + TILE - 1) // TILE
    before = tl.zeros([], dtype = tl.int32)
    total = tl.zeros([], dtype = tl.int32)
    for c0 in range(0, tiles, TILE):                                       # the interval's tiles' live counts
        c = c0 + tl.arange(0, TILE)
        cnt = tl.load(tile_live + t0 + c, mask = c < tiles, other = 0)
        before += tl.sum(tl.where(c < tile, cnt, 0), axis = 0)
        total += tl.sum(cnt, axis = 0)
    if tile * TILE < B * S:
        f = alive.to(tl.int32)
        r = before + tl.cumsum(f, axis = 0) - f                            # live columns before each column
        tl.store(perm + first + tl.where(alive, r, total + col - r), col.to(tl.int32), mask = m)
        tl.store(rank + first + col, tl.where(alive, r, -1), mask = m)
    if tile == 0:                                                          # (an interval without slots: 0)
        tl.store(counts + k, total)
        for j in range(tl.load(iv_reg_ptr + k), tl.load(iv_reg_ptr + k + 1)):
            tl.store(reg_live + tl.load(iv_regs + j), total)
        if k == 0:                                                         # the regions of no ordered interval: 0
            K = tl.num_programs(0)
            for j in range(tl.load(iv_reg_ptr + K), tl.load(iv_reg_ptr + K + 1)):
                tl.store(reg_live + tl.load(iv_regs + j), 0)


@triton_jit
def _row_lists_kernel(live, count, start, columns, rank, width, S, n, W, NP: tl.constexpr, RANK: tl.constexpr,
                      TILE: tl.constexpr):
    """One program per (sample, boundary) row of ``live``: its live columns (below the boundary's width, the columns
    past it being unwritten), ascending, at ``columns[start[row]]`` on -- where the row's columns would be were every
    one live (``S``: a sample's columns over all boundaries) --, and how many; ``RANK``: every column's place among
    them in ``rank`` (laid out as ``live``), -1 if dead."""
    row = tl.program_id(0).to(tl.int64)
    t = row % (n + 1)
    tt = tl.arange(0, NP)
    before = tl.sum(tl.where(tt < t, _exit_width(width, tt, n), 0), axis = 0)   # the sample's columns before t
    base = (row // (n + 1)) * S + before.to(tl.int64)
    w = _exit_width(width, t, n)
    total = tl.zeros([], dtype = tl.int32)
    for c0 in range(0, w, TILE):
        c = c0 + tl.arange(0, TILE)
        v = (tl.load(live + row * W + c, mask = c < w, other = 0) != 0).to(tl.int32)
        r = total + tl.cumsum(v, axis = 0) - v
        tl.store(columns + base + r, c, mask = v != 0)
        if RANK:
            tl.store(rank + row * W + c, tl.where(v != 0, r, -1), mask = c < w)
        total += tl.sum(v, axis = 0)
    tl.store(count + row, total)
    tl.store(start + row, base)


@dataclass
class LaneOrder:
    """
    The columns of some sum intervals in their LANE ORDER (:meth:`Liveness.order`): an interval's ``B * slots``
    columns (sample-major) with the live ones first, in order, then the dead ones -- the order the kernels that compute
    a region's live columns only walk it in (a tile past the live ones writes -inf and reads nothing).

    :ivar perm: int32, per interval (``first[k]`` on), its columns in lane order
    :ivar rank: int32, the same columns' places among the live ones, -1 if dead
    :ivar first: per sum interval, where its columns start in ``perm`` and ``rank``; -1 for one not ordered
    :ivar counts: per ordered interval (in interval order), its live columns (a device tensor)
    :ivar index: per sum interval, its place among the ordered ones (-1 if not ordered)
    :ivar reg_first, reg_live: per sum region, ``first`` and the live columns of its interval (device tensors; 0 for a
        region whose interval is not ordered)
    """

    perm: torch.Tensor
    rank: torch.Tensor
    first: List[int]
    counts: torch.Tensor
    index: List[int]
    reg_first: torch.Tensor
    reg_live: torch.Tensor
    _num_live: Optional[List[int]] = None

    def num_live(self, k: int) -> int:
        """Sum interval ``k``'s live columns, on the host: all ordered intervals' copied on first use, a wait for the
        device (only a dense sum, whose product's size the host sets, needs them)."""
        assert self.index[k] >= 0, "an interval whose lanes the query walks, but not ordered"
        if self._num_live is None:
            self._num_live = self.counts.tolist()
        return self._num_live[self.index[k]]

    def segment(self, k: int, ncols: int):
        """``(perm, rank, num_live)`` of sum interval ``k`` (``ncols``: its ``B * slots``)."""
        f = self.first[k]
        assert f >= 0, "an interval the query computes per sample, but not ordered"
        return self.perm[f:f + ncols], self.rank[f:f + ncols], self.num_live(k)


#: lanes of the lane order's kernels, and of the live lists'
LIST_TILE = 512
ROW_TILE = 1024

#: A boundary takes its SUCCESSOR LISTS (:meth:`Liveness.successor_lists`) -- the forward's ``input @ block`` kernels
#: then loop over a column's entries whose successor is live alone, for every sample -- when, over the query's
#: samples, at most this fraction of its live columns' entries have a live successor; above, the entry tables (a list
#: costs a load a term). Replayed launches, Codpula 4096, batch 16: regex 400words (1.6% live) 0.52-0.60 -> 0.05-0.09
#: ms; JSON hard_1 (55-95% live) 0 to 5% slower; the crossover between them not swept.
SUCCESSOR_LIST_MAX_LIVE = 0.5
SUCCESSOR_LIST_TILE = 128


@dataclass
class SuccessorLists:
    """
    For every sample ``b``, boundary ``t`` and live column ``i`` of a query, the column's entries (of the Program's
    transition tables, ``Program.trans``) whose successor is live at ``t + 1`` -- and, under a session's per-sample
    inputs, whose class the sample allows there (:attr:`Liveness.allowed`; a ruled-out class's mass is -inf: its term
    adds nothing) --, ascending: ``entries[b E + start[b, t, i] + k]`` for ``k < count[b, t, i]``, ``E`` the tables'
    entries counted per boundary (:attr:`~.transitions.TransitionTables.num_entries`) -- each (sample, boundary) list
    within its boundary's entry range (from :attr:`~.transitions.TransitionTables.boundary_base` on), so none waits for
    another's count. A dead column's ``start`` and ``count`` are unwritten (never read).

    :ivar start, count: int32 [B, n, W]
    :ivar entries: int32 [B E], entry numbers (the tables')
    :ivar use: int32 [n], whether the boundary takes its lists, every sample's (:data:`SUCCESSOR_LIST_MAX_LIVE`)
    :ivar num_entries: ``E``
    :ivar boundaries: ``use`` on the host -- a launch compiles with the lists alone where every boundary of its steps
        takes them, without them where none does, and chooses per step otherwise (see :func:`~.prod.run_products`)
    """

    start: torch.Tensor
    count: torch.Tensor
    entries: torch.Tensor
    use: torch.Tensor
    num_entries: int
    boundaries: np.ndarray

    def taken(self, at) -> int:
        """Whether every boundary of ``at`` takes its lists (2), some (1) or none (0)."""
        here = self.boundaries[at]
        return 0 if not here.any() else 2 if here.all() else 1


@triton_jit
def _successor_lists_kernel(live, entry_ptr, entry_succ, boundary_base, count, start, columns, lstart, lcount, entries,
                            sizes, n, W, E, allowed, entry_class, a_stride, C, TILE: tl.constexpr, ALLOWED: tl.constexpr):
    """One program per (sample, boundary ``t < n``): over the sample's live columns at ``t`` (``count`` / ``start`` /
    ``columns``, :meth:`Liveness.lists`), ascending, their entries whose successor is live at ``t + 1`` -- ``ALLOWED``:
    and whose class (``entry_class``) the sample allows there (``allowed`` int8 [Be, n, C], ``a_stride`` a sample's
    flags apart) --, into the (sample, boundary)'s :class:`SuccessorLists`, from the boundary's ``boundary_base`` on
    (``lstart`` counted from the sample's first); ``sizes`` [B, n, 2]: the entries kept, and those columns' entries."""
    pid = tl.program_id(0)
    b = (pid // n).to(tl.int64)
    t = pid % n
    row = b * (n + 1) + t                                                   # (the live lists' row)
    nc = tl.load(count + row)
    cs = tl.load(start + row)
    nxt = live + (row + 1) * W                                              # the successors' boundary
    base = tl.load(boundary_base + t)
    region = entries + b * E + base
    out = (b * n + t) * W
    kept = tl.zeros([], dtype = tl.int32)
    total = tl.zeros([], dtype = tl.int32)
    for ci in range(0, nc):
        i = tl.load(columns + cs + ci)
        e0 = tl.load(entry_ptr + t * (W + 1) + i)
        e1 = tl.load(entry_ptr + t * (W + 1) + i + 1)
        first = kept
        for c0 in range(e0, e1, TILE):
            e = c0 + tl.arange(0, TILE)
            em = e < e1
            q = tl.load(entry_succ + e, mask = em, other = 0)
            on = em & (tl.load(nxt + q, mask = em, other = 0) != 0)
            if ALLOWED:
                c = tl.load(entry_class + e, mask = on, other = 0)
                on = on & (tl.load(allowed + b * a_stride + t * C + c, mask = on, other = 0) != 0)
            v = on.to(tl.int32)
            tl.store(region + kept + tl.cumsum(v, axis = 0) - v, e, mask = v != 0)
            kept += tl.sum(v, axis = 0)
        total += e1 - e0
        tl.store(lstart + out + i, (base + first).to(tl.int32))
        tl.store(lcount + out + i, kept - first)
    tl.store(sizes + (b * n + t) * 2, kept)
    tl.store(sizes + (b * n + t) * 2 + 1, total)

#: The liveness sweeps run as a launch per boundary (:func:`_live_forward_kernel`, :func:`_live_backward_kernel`, on
#: samples x tiles of LIVE_STEP_TILE columns) when the widest boundary has at least this many columns; below, one
#: program per sample sweeps them all (:func:`_liveness_kernel`). HMM4096, batch 1: the sweep of a 47k-column
#: automaton took 5-7 ms in one program per sample, 0.66 ms per boundary; below ~4k columns the 2n launches (~0.65 ms)
#: cost more than the one-program sweep (0.12-0.2 ms).
LIVE_STEPS_MIN_WIDTH = 4096
LIVE_STEP_TILE = 256

#: below that width, the CUDA sweep (``kernels/c/liveness.cu``: a CTA per sample, rows and tables in shared memory,
#: every boundary's tables read during the step before) where the extension builds and the automaton fits; Codpula's
#: 1694-column keyword automaton, batch 16: 214 us (Triton, 4 warps) / 106 us (32 warps) per sweep
LIVE_CUDA = True


def _cuda_module():
    """The CUDA extension (:func:`~.c.get_module`) when the CUDA sweeps are on (:data:`LIVE_CUDA`), else None."""
    if not LIVE_CUDA:
        return None
    from .c import get_module
    return get_module()


def _cuda_sweep(prog):
    """The extension if the shared-memory CUDA sweep takes ``prog``'s automaton (its most successor entries a
    boundary kept as ``prog.live_smax``), else None (the wide sweep, or the Triton kernels, then)."""
    if not LIVE_CUDA:
        return None
    ok = getattr(prog, "live_cuda", None)
    if ok is None:
        from .c import get_module
        mod = get_module()
        ok = False
        if mod is not None:
            n, W = prog.n, prog.W
            ptr = prog.succ.entry_ptr.view(n, W + 1).cpu().numpy()
            width = np.asarray(prog.width[:n], dtype = np.int64)
            prog.live_smax = int((ptr[np.arange(n), width] - ptr[:, 0]).max(initial = 0))
            ok = bool(mod.liveness_fits(n, W, prog.live_smax))
        prog.live_cuda = ok
    if not ok:
        return None
    from .c import get_module
    return get_module()


@dataclass
class Liveness:
    """
    The live columns of one query of ``B`` samples (see the module docstring), and what is derived from them on demand.

    :ivar live: int8 [B, n + 1, W], every column's liveness per sample and boundary -- the columns at or past a
        boundary's width (``prog.width_t``) unspecified: every reader stops at the width
    :ivar lanes: the :class:`LaneOrder` of the sum intervals the query computes per sample (:meth:`order`), or None
        before it orders them
    :ivar allowed: None, or int8 [Be, n, C] (``Be`` 1 or ``B``): the classes a missing token can have per sample under
        a session's per-sample inputs (:class:`SampleSuccessors`), by which :meth:`successor_lists` keep entries
    """

    prog: Any
    B: int
    live: torch.Tensor
    lanes: Optional[LaneOrder] = None
    allowed: Optional[torch.Tensor] = None
    _lists: Optional[tuple] = None
    _rank: Optional[torch.Tensor] = None
    _all: Optional[LaneOrder] = None                # every interval's order, when the live counts were asked for
    _succ: Optional[SuccessorLists] = None
    rectangles: Optional[Any] = None                # a compact layout's counts, launched with the sweeps (:mod:`..queries.opening`)

    def successor_lists(self, state) -> SuccessorLists:
        """The query's :class:`SuccessorLists` of the Program's transition tables, in ``state``'s storage
        ``"successor_lists"`` (:meth:`~..state.State.storage_view`): built on first use, one launch (and the live
        lists', :meth:`lists`), then the boundaries taking them read back -- the one wait for the device."""
        if self._succ is None:
            prog, B, n = self.prog, self.B, self.prog.n
            W = prog.W
            tt = prog.trans
            E = tt.num_entries
            parts = [B * E, B * n * W, B * n * W, B * n * 2]
            offs = np.cumsum([0] + [-(-z // 4) * 4 for z in parts])          # (16-byte aligned pieces)
            store = state.storage_view("successor_lists", int(offs[-1])).view(torch.int32)
            entries, lstart, lcount, sizes = (store[offs[k]:offs[k] + parts[k]] for k in range(4))
            count, start, columns = self.lists()
            classes = self.allowed is not None and tt.entry_class is not None   # (ungrouped tables: an entry a class)
            C = prog.C
            a_stride = n * C if classes and self.allowed.size(0) > 1 else 0          # (one set: every sample's)
            if n > 0 and B > 0:
                _successor_lists_kernel[(B * n,)](self.live, tt.entry_ptr, tt.entry_succ, tt.boundary_base, count, start,
                                                  columns, lstart, lcount, entries, sizes, n, W, E,
                                                  self.allowed if classes else self.live,
                                                  tt.entry_class if classes else tt.entry_succ, a_stride, C,
                                                  TILE = SUCCESSOR_LIST_TILE, ALLOWED = classes, num_warps = 4)
                kept, total = sizes.view(B, n, 2).sum(dim = 0, dtype = torch.float64).unbind(1)   # (exact counts)
                use = (kept <= SUCCESSOR_LIST_MAX_LIVE * total).to(torch.int32)
            else:
                use = torch.zeros(n, dtype = torch.int32, device = prog.dev)
            self._succ = SuccessorLists(start = lstart.view(B, n, W), count = lcount.view(B, n, W), entries = entries,
                                        use = use, num_entries = E, boundaries = use.cpu().numpy() != 0)
        return self._succ

    def lists(self, rank: bool = False):
        """``(count, start, columns)``: every (sample, boundary) row's live columns, ascending -- ``count[row]`` (int32
        [B * (n + 1)]) of them from ``columns[start[row]]`` (int64 start, int32 columns) on, ``row`` being
        ``b * (n + 1) + t`` --, built on first use, one launch. ``columns`` has room for every column live (4 bytes per
        sample and column: at most 4x ``live``), so no row waits for another's count. ``rank``: also :attr:`rank`, in
        the same launch (or one more, when the lists were built without it)."""
        if self._lists is None or (rank and self._rank is None):
            prog, B, n = self.prog, self.B, self.prog.n
            rows, S = B * (n + 1), sum(prog.width[:n]) + 1
            count = torch.empty(rows, dtype = torch.int32, device = prog.dev)
            start = torch.empty(rows, dtype = torch.int64, device = prog.dev)
            columns = torch.empty(B * S, dtype = torch.int32, device = prog.dev)
            ranks = torch.empty(self.live.shape, dtype = torch.int32, device = prog.dev) if rank else count
            list_rows(prog, B, self.live, count, start, columns, ranks, rank)
            self._lists = (count, start, columns)
            if rank:
                self._rank = ranks
        return self._lists

    @property
    def rank(self) -> torch.Tensor:
        """int32 [B, n + 1, W], laid out as :attr:`live`: every column's place among its row's live columns
        (:meth:`lists`), -1 if dead (columns past a boundary's width unwritten), built with the lists on first use."""
        self.lists(rank = True)
        return self._rank

    @property
    def num_live(self) -> List[int]:
        """Per sum interval, its live columns (every interval's), on the host: counted on first use, a wait for the
        device. Only a query that may keep values once without :func:`pyjuice.fast_inference` asks (see
        :func:`~..queries.backend.plans.prior_regions`)."""
        if self._all is None:
            self._all = self._order(np.ones(len(self.prog.sum_ivs), dtype = bool))
        return [self._all.num_live(k) for k in range(len(self.prog.sum_ivs))]

    def order(self, intervals: np.ndarray) -> LaneOrder:
        """The :class:`LaneOrder` of the sum intervals ``intervals`` (bool [sum intervals], host) -- those the query
        computes per sample --, kept as :attr:`lanes`: every interval's when :attr:`num_live` already ordered them."""
        self.lanes = self._all if self._all is not None else self._order(intervals)
        return self.lanes

    def _order(self, intervals: np.ndarray) -> LaneOrder:
        prog, B = self.prog, self.B
        n, W, dev, ivs = prog.n, prog.W, prog.dev, prog.intervals
        key = (B, intervals.tobytes())
        tables = prog.live_tables.get(key)
        if tables is None:                           # where the intervals' columns and their tiles' counts go
            sel = np.nonzero(intervals)[0]
            columns = B * prog.iv_slots[sel]
            sizes = columns.tolist()
            if sizes and max(sizes) >= 1 << 31:                    # (an interval's columns are int32 in the lists)
                raise ValueError(f"An interval's {max(sizes)} columns (batch {B}) are past what its lane order holds; "
                                 f"use a smaller batch.")
            starts = np.concatenate([[0], np.cumsum(columns)])
            tiles = np.concatenate([[0], np.cumsum((columns + LIST_TILE - 1) // LIST_TILE)])
            K = len(prog.sum_ivs)
            first, index = np.full(K, -1, dtype = np.int64), np.full(K, -1, dtype = np.int64)
            first[sel], index[sel] = starts[:-1], np.arange(len(sel))
            reg_iv = prog.reg_iv_np
            group = np.where(index[reg_iv] >= 0, index[reg_iv], len(sel))  # an ordered interval's place, or past them
            regs = np.argsort(group, kind = "stable")                      # every ordered interval's regions, then
            reg_ptr = np.searchsorted(group[regs], np.arange(len(sel) + 2))  # the others'
            table = torch.tensor([(*prog.sum_ivs[k], f, t) for k, f, t in zip(sel, starts[:-1], tiles[:-1])],
                                 dtype = torch.int64).reshape(-1, 4).to(dev)     # (all the intervals' columns: past 2^31)
            to_dev = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev)
            tables = (sizes, first.tolist(), index.tolist(), int(starts[-1]), int(tiles[-1]), table,
                      to_dev(regs.astype(np.int32)), to_dev(reg_ptr.astype(np.int32)),
                      to_dev(np.where(first[reg_iv] >= 0, first[reg_iv], 0)))
            prog.live_tables[key] = tables
            if len(prog.live_tables) > max(64, 4 * n):
                prog.live_tables.popitem(last = False)
        else:
            prog.live_tables.move_to_end(key)
        sizes, first, index, total, num_tiles, table, iv_regs, iv_reg_ptr, reg_first = tables
        K = len(sizes)
        tile_live = torch.empty(max(num_tiles, 1), dtype = torch.int32, device = dev)
        counts = torch.empty(max(K, 1), dtype = torch.int32, device = dev)          # the order kernel writes these
        reg_live = (torch.empty if K > 0 else torch.zeros)(len(prog.reg_iv_host), dtype = torch.int32, device = dev)
        perm = torch.empty(max(total, 1), dtype = torch.int32, device = dev)
        rank = torch.empty(max(total, 1), dtype = torch.int32, device = dev)
        if K > 0:
            lists = (self.live, table, ivs.of, ivs.info, ivs.table, prog.width_t)
            for f0, size in grid_chunks(host_cdiv(max(sizes), LIST_TILE), 1):
                _live_count_kernel[(K, size)](tile_live, *lists, B, n, W, f0, TILE = LIST_TILE)
            for f0, size in grid_chunks(host_cdiv(max(sizes), LIST_TILE), 1):
                _live_order_kernel[(K, size)](tile_live, counts, perm, rank, reg_live, iv_regs, iv_reg_ptr, *lists, B,
                                              n, W, f0, TILE = LIST_TILE)
        return LaneOrder(perm = perm, rank = rank, first = first, counts = counts, index = index,
                         reg_first = reg_first, reg_live = reg_live)


#: whether a query under per-sample inputs that rule token classes out prunes by them (:func:`live_successors`;
#: False: every class where a token is missing)
LIVE_SUPPORT = True

#: :func:`class_support` and :func:`sample_successors` take this many (sample, ...) entries at once, at most
SUPPORT_CHUNK = 1 << 24


def list_rows(prog, B: int, live: torch.Tensor, count: torch.Tensor, start: torch.Tensor, columns: torch.Tensor, ranks: torch.Tensor, rank: bool) -> None:
    """The launch of :meth:`Liveness.lists`, into its ``count``, ``start``, ``columns`` and (``rank``) ``ranks``."""
    _row_lists_kernel[(B * (prog.n + 1),)](live, count, start, columns, ranks, prog.width_t, sum(prog.width[:prog.n]) + 1, prog.n,
                                           prog.W, NP = host_next_power_of_2(prog.n + 1), RANK = rank,
                                           TILE = ROW_TILE, num_warps = 4)


@dataclass
class SampleSuccessors:
    """
    Every sample's successor lists where a token is missing, through the classes its inputs leave possible
    (:func:`sample_successors`): the program's grouped ``succ`` lists (every column's distinct successors, a sequence
    end's being its one column) less the successors only classes ruled out lead to -- a CSR per sample, ``ptr`` int32
    [Be, n, W + 1] (numbers within the sample's entries, ``ptr[b, t, 0]`` the boundary's first), ``succ`` int32 [Be,
    E]; ``Be`` 1 for one set of lists for every sample. ``allowed``: int8 [Be, n, C], the classes allowed (what the
    lists were built from), by which a query's :class:`SuccessorLists` keep entries too. ``rank`` int32 [Be, E]: every
    program entry's number among the sample's at its boundary (-1: no class the sample allows leads along it), and
    ``entry`` int32 [Be, E + 1]: the program entry (counted per boundary, see
    :attr:`~.transitions.TransitionTables.boundary_base`) of every entry of the sample's lists -- by which a sample's
    transition masses are laid out over its entries (:class:`~.transitions.SampleMasses`).
    """

    ptr: torch.Tensor
    succ: torch.Tensor
    allowed: Optional[torch.Tensor] = None
    rank: Optional[torch.Tensor] = None
    entry: Optional[torch.Tensor] = None

    def strides(self):
        """``(ps, ss)``: a sample's lists apart in ``ptr`` and ``succ`` (0 for one set for every sample)."""
        if self.ptr.size(0) == 1:
            return 0, 0
        return self.ptr[0].numel(), self.succ.size(1)


@triton_jit
def _stored_support_kernel(table, row, stride, nodes, class_of_stored, allowed, n, K, Cs, C, SAMPLE: tl.constexpr,
                           TK: tl.constexpr, TC: tl.constexpr):
    """``allowed[b, t, class_of_stored[s]]`` (int8) for every stored class ``s``: whether some input node at position
    ``t`` (``nodes``, [n, K], -1 padded) gives it a mass at sample ``b`` (a finite entry of its row of ``table``)."""
    t = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    cs = tl.arange(0, TC)
    cm = cs < Cs
    kk = tl.arange(0, TK)
    hit = tl.zeros([TC], dtype = tl.int32)
    for k0 in range(0, K, TK):
        u = tl.load(nodes + t * K + k0 + kk, mask = k0 + kk < K, other = -1)
        real = u >= 0
        u = tl.maximum(u, 0)
        r = tl.load(row + u, mask = real, other = 0).to(tl.int64)
        if SAMPLE:
            r = r + b * tl.load(stride + u, mask = real, other = 0).to(tl.int64)
        v = tl.load(table + r[:, None] * Cs + cs[None, :], mask = real[:, None] & cm[None, :], other = float("-inf"))
        hit = tl.maximum(hit, tl.max((v > float("-inf")).to(tl.int32), axis = 0))
    c = tl.load(class_of_stored + cs, mask = cm, other = 0).to(tl.int64)
    tl.store(allowed + (b * n + t) * C + c, hit.to(tl.int8), mask = cm)


#: the input nodes a program of :func:`_stored_support_kernel` reads at a time (with every stored class), its warps
#: (MEASURED, Codpula-4096 x JSON hard_0 B8: class_support 1.59 ms at 32 nodes -- ncu: 108 registers, 29% occupancy,
#: bound by its loads' latency -- 1.14 at 16; 8 / 4 nodes 1.18 / 1.16, 8 warps 1.15-1.18; the read's floor ~0.86)
SUPPORT_TILE_NODES = 16
SUPPORT_WARPS = 4


def _support_tables(prog):
    """What :func:`class_support` reads of the program alone, built once: every position's input nodes the products
    read (int64 [n, K] on the device, -1 padded), and of the enumerated classes every one's position, class and column
    of ``enum_probs`` (int64 [num_enum] each)."""
    kept = getattr(prog, "support_tables", None)
    if kept is None:
        from .score import score_tables         # every position's input nodes the products read, one a row
        score = score_tables(prog)
        per = [score.nodes[g][t] if g >= 0 else np.zeros(0, dtype = np.int64) for t, g in enumerate(score.group_of)]
        per = [at[at >= 0] for at in per]
        table = np.full((prog.n, max(1, max(len(at) for at in per))), -1, dtype = np.int64)
        for t, at in enumerate(per):
            table[t, :len(at)] = at
        nodes = torch.from_numpy(table).to(prog.dev)
        en = prog.enum
        enum = None
        if en.num > 0:
            counts = en.ptr_host[1:] - en.ptr_host[:-1]
            tok = en.tok[:en.num].long()
            enum = (torch.from_numpy(np.repeat(np.arange(prog.n), counts)).to(prog.dev),    # (the tokens' positions,
                    prog.token_classes.token_class[tok].long(),                              # classes and columns of
                    en.index[:en.num].long())                                               # enum_probs)
        kept = prog.support_tables = (nodes, nodes >= 0, enum)
    return kept


def class_support(prog, masses) -> Optional[torch.Tensor]:
    """
    The classes a missing token can have under a decoder session's per-sample inputs (``masses``, a
    :class:`~..state.ClassMasses`): bool [Be, n, C] on the device, class ``c`` at position ``t`` of sample ``b`` when
    some input node a product step reads there gives it a mass (> -inf) -- or None when nothing in the masses is per
    sample (no session's inputs), or they rule no class out. One wait for the device.

    The stored classes by :func:`_stored_support_kernel` (the masses' rows read once); the enumerated ones -- a token
    some node gives probability, with a weight -- by which parameter rows every position reads (a 0/1 [n, rows]
    matrix) times which of the rows give every token probability (0/1 [rows, tokens]): a positive count where some
    row read there gives the token probability.
    """
    if not masses.sample:
        return None
    nodes, real, enum = _support_tables(prog)
    (n, K), Be, Cs, C = nodes.shape, masses.batch, masses.table.size(1), prog.C
    classes = prog.token_classes
    allowed = torch.zeros(Be, n, C, dtype = torch.bool, device = prog.dev)
    if Cs > 0:                                                              # the stored classes: a finite mass
        sample = masses.stride is not None and Be > 1
        _stored_support_kernel[(n, Be)](
            masses.table, masses.row, masses.stride if sample else masses.row, nodes, classes.class_of_stored,
            allowed.view(torch.int8), n, K, Cs, C, SAMPLE = sample, TK = SUPPORT_TILE_NODES,
            TC = host_next_power_of_2(Cs), num_warps = SUPPORT_WARPS)
    if enum is not None:                                                    # the enumerated classes
        pos, cls, col = enum
        R = masses.enum_probs.size(0)
        pr = torch.where(real, masses.prow[masses.row[nodes.clamp(min = 0)].long()].long(), R)   # [n, K]
        reads = torch.zeros(n, R + 1, dtype = torch.bfloat16, device = prog.dev)
        reads.scatter_(1, pr, 1.0)                                          # the parameter rows read at t (R: none)
        gives = (masses.enum_probs > 0).to(torch.bfloat16)                  # [rows, tokens]
        given = (reads[:, :R] @ gives) > 0                                  # [n, tokens]: counts, exact
        w = masses.enum_logw if masses.enum_logw is not None else torch.zeros(1, prog.enum.num, device = prog.dev)
        allowed[:, pos, cls] = (w[:, :prog.enum.num] > -float("inf")) & given[pos, col][None, :]   # (every sample's)
    allowed[:, ~real.any(dim = 1)] = True                                   # (a position no product step reads)
    return None if bool(allowed.all()) else allowed


#: The most (boundary, column, class) cells that :func:`entry_classes` looks at in a step
ENTRY_CELLS = 1 << 24


def entry_classes(prog):
    """``(key, first)``: every (entry, class) pair of the program's grouped successor lists -- an entry (column,
    successor) and a class leading along it --, by entry: the pair's place in a sample's classes [n, C], ``t * C +
    c`` (int64 [P]), and every entry's first pair (int64 [E + 1]), the entries counted per boundary
    (:attr:`~.transitions.TransitionTables.num_entries`); built once per program."""
    kept = getattr(prog, "entry_class_pairs", None)
    if kept is None:
        tt, n, W, C, dev = prog.succ, prog.n, prog.W, prog.C, prog.dev
        tr, E, one = prog.layout.transitions(dev), tt.num_entries, W + 1
        rows, _, succ, _ = _successor_maps(prog)
        entries = (torch.searchsorted(rows, torch.arange(E, device = dev), right = True) - 1) * one + succ     # (every entry's boundary, column and successor, one number: they ascend)
        keys, es, t0 = [], [], 0
        while t0 < n:                                                    # some boundaries at once: the host waits for the device at each step
            t1, w = t0 + 1, tr.width[t0]
            while t1 < n and (t1 + 1 - t0) * max(w, tr.width[t1]) * C <= ENTRY_CELLS:
                t1, w = t1 + 1, max(w, tr.width[t1])
            state, there = tr.state_id[t0:t1, :w].long(), tr.col_of_state[t0 + 1:t1 + 1]
            to = tr.delta[state.clamp(min = 0)].long()                   # [boundaries, columns, classes]
            nc = there.reshape(-1)[to.add_(torch.arange(0, there.numel(), there.size(1), device = dev)[:, None, None])].masked_fill_(state[:, :, None] < 0, -1)
            t, q, c = torch.nonzero(nc >= 0, as_tuple = True)
            s = torch.where(t + t0 + 1 < n, nc[t, q, c].long(), 0)
            t = t + t0
            keys.append(t * C + c)
            es.append(torch.searchsorted(entries, (t * one + q) * one + s))
            t0 = t1
        e = torch.cat(es) if es else torch.zeros(0, dtype = torch.int64, device = dev)
        key = torch.cat(keys) if keys else e
        order = torch.argsort(e, stable = True)
        first = torch.zeros(E + 1, dtype = torch.int64, device = dev)
        first[1:] = torch.cumsum(torch.bincount(e, minlength = E), dim = 0)
        kept = prog.entry_class_pairs = (key[order].contiguous(), first)
    return kept


def _successor_maps(prog):
    """What :func:`sample_successors` reads of the program alone, built once: the pointer rows counted per boundary
    (int64 [n * (W + 1)]), every entry's boundary (int64 [E]) and successor (int32 [E], of the grouped lists), and
    every boundary's first entry (int64 [n])."""
    kept = getattr(prog, "successor_maps", None)
    if kept is None:
        tt, n, W = prog.succ, prog.n, prog.W
        E, dev = tt.num_entries, prog.dev
        eptr = tt.entry_ptr.long().view(n, W + 1)
        bases = tt.boundary_base[:n]
        rows = (eptr - eptr[:, :1] + bases[:, None]).view(-1)
        e = torch.arange(E, device = dev)
        tb = torch.searchsorted(tt.boundary_base[1:n + 1], e, right = True)
        succ = tt.entry_succ[eptr[tb, 0] + e - bases[tb]].contiguous()      # (boundaries alike share their entries)
        kept = prog.successor_maps = (rows, tb, succ, bases)
    return kept


def sample_successors(prog, allowed: torch.Tensor) -> SampleSuccessors:
    """The :class:`SampleSuccessors` of the classes ``allowed`` (bool [Be, n, C] on the device): an entry (column,
    successor) of the grouped lists stays for sample ``b`` when some class allowed at its boundary leads along it --
    one of its (entry, class) pairs (:func:`entry_classes`). Nothing waits for the device."""
    tt, (n, W, C) = prog.succ, (prog.n, prog.W, prog.C)
    Be, E, dev = allowed.size(0), tt.num_entries, prog.dev                # (the entries counted per boundary)
    key, first = entry_classes(prog)
    rows, tb, esucc, bases = _successor_maps(prog)
    ptr = torch.empty(Be, n, W + 1, dtype = torch.int32, device = dev)
    succ = torch.empty(Be, E + 1, dtype = torch.int32, device = dev)
    entry = torch.zeros(Be, E + 1, dtype = torch.int32, device = dev)
    rank = torch.empty(Be, E, dtype = torch.int32, device = dev)
    numbers = torch.arange(E, dtype = torch.int32, device = dev)
    P = key.numel()
    step = max(1, SUPPORT_CHUNK // max(P, E, 1))
    for b0 in range(0, Be, step):                                           # (the scans over the chunk's samples
        bs = min(step, Be - b0)                                             # flattened, every row a view of it: a
        hits = torch.zeros(bs * P + 1, dtype = torch.int32, device = dev)   # scan along rows runs a row a block)
        pair = allowed[b0:b0 + bs].reshape(bs, n * C)[:, key]                # [bs, P]: a pair's class allowed
        hits[1:] = torch.cumsum(pair.reshape(-1), dim = 0, dtype = torch.int32)
        hits = hits.as_strided((bs, P + 1), (P, 1))                         # the allowed pairs before each
        kept = hits[:, first[1:]] > hits[:, first[:-1]]                     # [bs, E]: an allowed pair of the entry's
        count = torch.zeros(bs * E + 1, dtype = torch.int32, device = dev)
        count[1:] = torch.cumsum(kept.reshape(-1), dim = 0, dtype = torch.int32)
        count = count.as_strided((bs, E + 1), (E, 1))
        count = count - count[:, :1]                                        # count[:, e]: the kept entries before e
        ptr[b0:b0 + bs] = count[:, rows].view(bs, n, W + 1)
        rank[b0:b0 + bs] = torch.where(kept, count[:, :E] - count[:, bases][:, tb], -1)
        at = torch.where(kept, count[:, :E].long(), E)                      # a kept entry's place in the sample's
        entry[b0:b0 + bs].scatter_(1, at, numbers[None].expand(bs, -1))      # lists (E: none)
        succ[b0:b0 + bs].scatter_(1, at, esucc[None].expand(bs, -1))
    return SampleSuccessors(ptr = ptr, succ = succ, allowed = allowed.to(torch.int8), rank = rank, entry = entry)


def live_successors(prog, masses) -> Optional[SampleSuccessors]:
    """The :class:`SampleSuccessors` a query under ``masses`` (a :class:`~..state.ClassMasses`) prunes by, built once
    per set of masses (a decoder session's: kept on them), or None: every class where a token is missing (no
    per-sample inputs, inputs that rule no class out, or :data:`LIVE_SUPPORT` off)."""
    if not LIVE_SUPPORT:
        return None
    kept = masses.successors
    if kept is None:
        allowed = masses.support = class_support(prog, masses)
        kept = masses.successors = (None if allowed is None else sample_successors(prog, allowed),)
    return kept[0]


def liveness(prog, obs_class: torch.Tensor, B: int, succ: Optional[SampleSuccessors] = None) -> Liveness:
    """The :class:`Liveness` of a query whose observed token classes are ``obs_class`` ([B, n] int32, -1 where
    missing): the sweeps -- where a token is missing, through every class, or the classes of ``succ``
    (:func:`live_successors`) -- by the CUDA kernel in shared memory, or past its width the CUDA kernel in global
    memory (``kernels/c/liveness.cu``: with every class allowed, a full forward row stays full through the missing
    tokens after the last observed, and the backward rows over them are full, so a left-to-right query's sweeps
    cost its prefix), or without the extension the Triton kernels. Nothing waits for the device."""
    live = torch.empty(B, prog.n + 1, prog.W, dtype = torch.int8, device = prog.dev)
    sweep(prog, obs_class, B, succ, live, torch.empty_like(live), torch.empty(2 * B, dtype = torch.int32, device = prog.dev))
    return Liveness(prog = prog, B = B, live = live, allowed = None if succ is None else succ.allowed)


def sweep(prog, obs_class: torch.Tensor, B: int, succ: Optional[SampleSuccessors], live: torch.Tensor, back: torch.Tensor, scratch: torch.Tensor) -> None:
    """The launches of :func:`liveness`, into ``live`` (int8 [B, n + 1, W]); ``back`` as large and ``scratch`` (int32 [2 B]) theirs to write."""
    n, W, C, K = prog.n, prog.W, prog.C, prog.K
    if succ is not None and succ.ptr.size(0) not in (1, B):
        raise ValueError(f"Successor lists of {succ.ptr.size(0)} samples for a query of {B}.")
    ptr, ent = (prog.succ.entry_ptr, prog.succ.entry_succ) if succ is None else (succ.ptr, succ.succ)
    ps, ss = (0, 0) if succ is None else succ.strides()
    tables = (obs_class, prog.next_col_arg, prog.delta, prog.state_id, prog.col_of_state, ptr, ent, prog.width_t, ps, ss)
    homogeneous = prog.homogeneous
    cuda = _cuda_module() is not None and obs_class.dtype == torch.int32 and obs_class.is_contiguous()
    if W >= LIVE_STEPS_MIN_WIDTH or (cuda and _cuda_sweep(prog) is None):   # too wide for shared memory
        if cuda:                                     # one CTA per sample and sweep, the rows in global memory, with
            launches.fill(live)                      # shortcuts where the sweep saturates (every class allowed); `scratch`: the sweeps' per-sample flags
            _cuda_module().liveness_wide_cuda(live, back, obs_class, prog.next_col_arg, prog.delta, prog.state_id,
                                              prog.col_of_state, ptr, ent, prog.width_t, n, W, C, K, ps, ss,
                                              homogeneous, succ is None, scratch)
        else:                                        # a launch per boundary, programs over samples and columns
            live.zero_()
            live[:, 0, 0] = 1                                                   # the initial column
            back[:, n, 0] = 1                                                   # the sequence end
            for t in range(n):
                _live_forward_kernel[(B, host_cdiv(prog.width[t], LIVE_STEP_TILE))](
                    live, *tables, t, n, W, C, K, TILE = LIVE_STEP_TILE, HOMOGENEOUS = homogeneous, num_warps = 4)
            for t in range(n - 1, -1, -1):
                _live_backward_kernel[(B, host_cdiv(prog.width[t], LIVE_STEP_TILE))](
                    live, back, *tables, t, n, W, C, K, TILE = LIVE_STEP_TILE, HOMOGENEOUS = homogeneous,
                    num_warps = 4)
    elif cuda and _cuda_sweep(prog) is not None:
        _cuda_sweep(prog).liveness_cuda(live, back, obs_class, prog.next_col_arg, prog.delta, prog.state_id,
                                        prog.col_of_state, ptr, ent, prog.width_t, n, W, C, K, prog.live_smax, ps, ss,
                                        homogeneous)
    else:                                            # one program per sample, sweeping every boundary: a lane
        TILE = min(1024, max(32, host_next_power_of_2(W)))       # per column, a step's latency is the sweep's cost
        _liveness_kernel[(B,)](live, back, *tables, n, W, C, K, TILE = TILE, HOMOGENEOUS = homogeneous,
                               num_warps = max(4, TILE // 32))

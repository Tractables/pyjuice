"""
Compact storage of the per-sample values (a query's ``storage = "compact"``, see :mod:`..queries.conditional`).

Dense, a block over the interval ``[a, e)`` keeps ``slots`` lanes per sample -- every pair the automaton joins --, most
of them dead under evidence (:mod:`.live`). Compact, a row of an interval ``k`` keeps per sample ``b`` the RECTANGLE of
its live columns, ``count(b, a) x count(b, e)`` lanes, the samples one after the other: the pair ``(i, j)`` of sample
``b`` at ``off[k, b] + rank(b, a, i) * count(b, e) + rank(b, e, j)`` (``count``, ``rank``: the sample's live columns at
a boundary, and a column's place among them, see :meth:`~.live.Liveness.lists`). A pair the automaton does not join --
a HOLE, both ends live but no path between them inside the interval -- holds -inf. A row of interval ``k`` has
``T_k = off[k, B]`` lanes (padded), and a lane finds its sample by a binary search in ``off[k]``.

The per-sample top-down values are compact: ``node_flows``, the products' in ``element_flows`` and the folds' in the
scratch rows. So are the per-sample inside values (:attr:`CompactLayout.mars`): the sums' in ``node_mars`` (whose
input rows stay as they are, a value per sample), the products' in ``element_mars`` and the folds' in the scratch rows
(:func:`compact_buffers`). The values kept once stay dense (a batch of one, in ``prior_mars`` and
``prior_flows``); a row that may hold either (a product's, a fold's) is as wide as both need.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
import triton
import triton.language as tl
from numba import njit

from pyjuice.utils import launches
from pyjuice.utils.kernel_launcher import triton_jit
from pyjuice.utils.launches import bounded
from pyjuice.utils.util import host_next_power_of_2

from ..compiled.tables import ALIGN
from .common import _slot, pack_aligned

#: the storages a query can keep its per-sample values in: "auto" picks one of the other two per query
#: (:func:`resolve_storage`)
STORAGES = ("auto", "dense", "compact")


def dense_floats(backend, B: int, top_down: bool) -> int:
    """The floats a dense query of ``B`` samples keeps per sample: ``node_mars`` and ``element_mars``, and with
    ``top_down`` ``node_flows`` (``element_flows`` is ``element_mars``'s storage)."""
    lay = backend.state.batch_layout(B)
    return lay["node_size"] * (2 if top_down else 1) + lay["element_size"]


def resolve_storage(backend, storage: str, B: int, top_down: bool, liveness, plan, regions: np.ndarray,
                    held: Optional[np.ndarray]):
    """
    ``(storage, layout)`` of a query under its ``plan``: "dense" with no layout, or "compact" with its
    :class:`CompactLayout` (:func:`query_layout`; ``regions``, ``held`` as there) -- "auto" the one whose per-sample
    buffers take fewer floats (:meth:`CompactLayout.floats`, :func:`dense_floats`), compact when they tie.
    """
    if storage == "dense":
        return "dense", None
    layout = query_layout(backend, liveness, plan, regions, held)
    if storage == "auto" and layout.floats(top_down) > dense_floats(backend, B, top_down):
        return "dense", None
    return "compact", layout


def held_elsewhere(storage: str, held, carry: Optional[dict]) -> bool:
    """Whether the values a query holds (``held``: bool [sum regions] arrays, None for none) are in the other storage
    than ``storage``: compact ones come with their ``carry`` (see :func:`compact_buffers`), dense ones without."""
    holds = any(h is not None and h.any() for h in held)
    return holds and (carry is None) == (storage == "compact")


@triton_jit
def _rectangles_kernel(off, count, ends, summary, K, B, n, TILE: tl.constexpr):
    """One program per interval ``k`` < ``K`` (``ends``: int32 [intervals, 2]): ``off[k, b]``, the lanes of the samples
    before ``b`` in a row of ``k`` -- every sample's live columns at the entry times those at the exit --, and
    ``off[k, B]`` the row's, also ``summary[k]``; and per boundary ``t`` <= ``n`` (the programs from 0 on),
    ``summary[K + t]``, a sample's most live columns there -- what the host reads, in one copy."""
    k = tl.program_id(0)
    if k < K:
        a = tl.load(ends + k * 2)
        e = tl.load(ends + k * 2 + 1)
        base = off + k.to(tl.int64) * (B + 1)
        tl.store(base, tl.zeros([], dtype = tl.int64))
        total = tl.zeros([], dtype = tl.int64)
        for b0 in range(0, B, TILE):
            b = b0 + tl.arange(0, TILE)
            m = b < B
            rect = tl.load(count + b * (n + 1) + a, mask = m, other = 0).to(tl.int64) * \
                tl.load(count + b * (n + 1) + e, mask = m, other = 0).to(tl.int64)
            tl.store(base + 1 + b, total + tl.cumsum(rect, axis = 0), mask = m)
            total += tl.sum(rect, axis = 0)
        tl.store(summary + k, total)
    if k <= n:
        most = tl.zeros([], dtype = tl.int64)
        for b0 in range(0, B, TILE):
            b = b0 + tl.arange(0, TILE)
            most = tl.maximum(most, tl.max(tl.load(count + b * (n + 1) + k, mask = b < B, other = 0).to(tl.int64),
                                           axis = 0))
        tl.store(summary + K + k, most)


@triton.jit
def _lane_sample(off, k, idx, B, steps):
    """The samples of the lanes ``idx`` of a row of interval ``k``: the last ``b`` with ``off[k, b] <= idx`` (a binary
    search of ``steps`` steps over the ``B + 1`` offsets; a sample without lanes is never the last)."""
    base = off + k.to(tl.int64) * (B + 1)
    lo = tl.zeros_like(idx)
    hi = lo + B
    for _ in range(steps):
        mid = (lo + hi + 1) // 2
        go = tl.load(base + mid) <= idx
        lo = tl.where(go, mid, lo)
        hi = tl.where(go, hi, mid - 1)
    return lo


@triton.jit
def _lane_pairs(off, count, start, columns, k, a, e, idx, m, B, n, steps):
    """``(b, i, j, pa, pe, ce)`` of the lanes ``idx`` (``m``: the real ones) of a row of interval ``k`` = ``[a, e)``:
    their sample, their pair's columns at the entry and the exit, and those columns' places among the sample's live
    ones there (``ce``: the sample's live columns at the exit)."""
    b = _lane_sample(off, k, idx, B, steps)
    local = (idx - tl.load(off + k.to(tl.int64) * (B + 1) + b, mask = m, other = 0)).to(tl.int32)
    ra = b.to(tl.int64) * (n + 1) + a
    re = b.to(tl.int64) * (n + 1) + e
    ce = tl.maximum(tl.load(count + re, mask = m, other = 1), 1)
    pa = local // ce
    pe = local - pa * ce
    i = tl.load(columns + tl.load(start + ra, mask = m, other = 0) + pa, mask = m, other = 0)
    j = tl.load(columns + tl.load(start + re, mask = m, other = 0) + pe, mask = m, other = 0)
    return b, i, j, pa, pe, ce


@triton.jit
def _lane_ends(off, count, start, columns, k, a, e, idx, m, B, n, steps):
    """``(b, i, j)`` of the lanes ``idx`` (``m``: the real ones) of a row of interval ``k`` = ``[a, e)``: their sample,
    and their pair's columns at the entry and the exit."""
    b, i, j, _, _, _ = _lane_pairs(off, count, start, columns, k, a, e, idx, m, B, n, steps)
    return b, i, j


@triton.jit
def _lane(off, count, rank, k, b, a, i, e, j, m, B, n, W):
    """The lane of the pair ``(i at a, j at e)`` of samples ``b`` in a row of interval ``k`` = ``[a, e)``, -1 where
    either column is dead for its sample (``m``: the real ones; shapes broadcast)."""
    row = rank + b.to(tl.int64) * (n + 1) * W
    ri = tl.load(row + a * W + i, mask = m, other = -1)
    rj = tl.load(row + e * W + j, mask = m, other = -1)
    ce = tl.load(count + b.to(tl.int64) * (n + 1) + e, mask = m, other = 0)
    lane = tl.load(off + k.to(tl.int64) * (B + 1) + b, mask = m, other = 0) + ri * ce + rj
    return tl.where((ri >= 0) & (rj >= 0), lane, -1)


@triton.jit
def _operand_slot(iv_table, positions, r, c, ncols, m, own, rank, b, t, q, base, mult, n, W, FULL: tl.constexpr,
                  COMPACT: tl.constexpr):
    """Where a product step's block operand holds its value of the pair ``(r, c)`` -- ``q`` its column at boundary
    ``t``, the other one the output's --, from where samples ``b``'s values start in its row: dense, the pair's slot
    in the sample's block (negative where the automaton does not join them, see :func:`~.common._slot`); ``COMPACT``,
    the pair's lane ``base + (q's place among the sample's live columns at t) x mult`` (-1 if ``q`` is dead) when the
    sample has values of its own there (``own``), else the pair's slot in the one block kept once."""
    if COMPACT:
        sl = _slot(iv_table, positions, r, c, ncols, m & ~own, FULL)
        rq = tl.load(rank + b * (n + 1) * W + t * W + q, mask = m & own & (q >= 0), other = -1)
        return tl.where(own, tl.where(rq >= 0, base + rq * mult, -1), sl)
    else:
        return _slot(iv_table, positions, r, c, ncols, m, FULL)


def _aligned(x):
    return (np.asarray(x, dtype = np.int64) + ALIGN - 1) // ALIGN * ALIGN


@dataclass
class CompactLayout:
    """
    Where a query keeps its per-sample top-down values compact (see the module docstring); :func:`compact_layout`.

    :ivar B: the batch size
    :ivar off: int64 [intervals, B + 1] on the device, by ``prog.intervals``' numbers: every sample's first lane in a
        row of the interval, then the row's lanes
    :ivar total: int64 [intervals] (host): every interval's lanes per row
    :ivar steps: the steps of a binary search over ``B + 1`` offsets
    :ivar count, start, columns, rank: the query's live lists and ranks (:meth:`~.live.Liveness.lists`)
    :ivar offset, width: per sum region, its rows' place and width in ``node_flows`` (int64 arrays, host; width 0 for a
        region without per-sample values), and ``offset_t``, ``width_t``, ``lanes_t`` (int64 on the device;
        ``lanes_t``: its rows' lanes) and ``size``, the floats of ``node_flows``
    :ivar sum_lanes: the most lanes of a row of a region with per-sample values
    :ivar max_count: int64 [n + 1] (host): every boundary's most live columns of a sample
    :ivar elem_width: per product layer group, the width of its rows in ``element_flows`` (as wide as the compact values
        of its products under a sum with per-sample values -- a product's interval is its sum's --, or one sample's
        block kept once), and ``element_size``, the floats ``element_flows`` needs
    :ivar sample_ivs: bool [intervals] (host): those of the sum regions with per-sample values
    :ivar mars: None (the inside values dense), or where the query keeps its per-sample inside values compact, as
        :func:`~..compiled.tables.buffer_layout` says it for dense ones (:func:`compact_layout`) -- but ``sum_offsets``
        / ``sum_widths`` int64 arrays (host), and ``sum_offsets_t`` / ``sum_widths_t`` on the device --, with ``lanes``
        (the most lanes of a row of a region with per-sample inside values), ``regions`` (bool [sum regions], host:
        those with rows) and ``ivs`` (bool [intervals], host: their intervals)
    :ivar off_host: ``off`` on the host
    """

    B: int
    off: torch.Tensor
    total: np.ndarray
    steps: int
    count: torch.Tensor
    start: torch.Tensor
    columns: torch.Tensor
    rank: torch.Tensor
    offset: np.ndarray
    width: np.ndarray
    offset_t: torch.Tensor
    width_t: torch.Tensor
    lanes_t: torch.Tensor
    size: int
    sum_lanes: int
    max_count: np.ndarray
    sample_ivs: np.ndarray
    elem_width: list
    element_size: int
    prog: Any
    mars: Optional[dict] = None
    off_host: Optional[np.ndarray] = None

    def lanes(self, ivs) -> int:
        """A bound on the lanes per row of the intervals ``ivs`` (``prog.intervals``' numbers; 0 for none): the most any has, in steps
        (:func:`~pyjuice.utils.launches.bounded`)."""
        ivs = np.asarray(ivs, dtype = np.int64)
        return bounded(int(self.total[ivs].max())) if ivs.size else 0

    def most(self, at) -> int:
        """A bound on a sample's live columns at the boundaries ``at``: the most, in the same steps."""
        return bounded(int(self.max_count[at].max()))

    def most_lanes(self, a, e) -> int:
        """A bound on a sample's lanes of an interval ``[a[k], e[k])``, any ``k``: the most, in the same steps."""
        return bounded(int((self.max_count[a] * self.max_count[e]).max()))

    def row_width(self, ivs, slots: int) -> int:
        """The width of rows that hold the compact values of the intervals ``ivs``, or a batch of one's ``slots``."""
        return int(_aligned(max(self.lanes(ivs), slots)))

    def rows(self, kind: str):
        """``(offset, width)``: every sum region's rows' place and width (int64 arrays, host), in ``node_flows``
        (``kind`` "flows") or ``node_mars`` ("mars")."""
        return (self.mars["sum_offsets"], self.mars["sum_widths"]) if kind == "mars" else (self.offset, self.width)

    def floats(self, top_down: bool) -> int:
        """The floats the query's per-sample buffers take: ``node_mars`` and ``element_mars``, and with ``top_down``
        ``node_flows`` and ``element_flows`` (in ``element_mars``'s storage when that is large enough, see
        :meth:`~..state.State.flows`)."""
        out = self.mars["node_size"] + self.mars["element_size"]
        if top_down:
            out += self.size + (self.element_size if self.element_size > self.mars["element_size"] else 0)
        return out

    def sample_offsets(self, iv: int) -> np.ndarray:
        """``off[iv]`` on the host (int64 [B + 1]: every sample's first lane in a row of interval ``iv``, then the row's
        lanes)."""
        return self.off_host[iv]

    def identity(self, size: int) -> torch.Tensor:
        """int32 ``0 .. size - 1`` on the device (the dense sum path's columns: a compact row's lanes in order)."""
        prog = self.prog
        ident = getattr(prog, "compact_identity", None)
        if ident is None or ident.numel() < size:
            ident = prog.compact_identity = torch.arange(max(size, 1024), dtype = torch.int32, device = prog.dev)
        return ident[:size]


def rectangles_size(prog, B: int) -> int:
    """The int64 numbers :func:`rectangles` writes: every interval's ``off``, then (16 bytes into them, see :func:`~.common.pack_aligned`) the summary, last."""
    K = prog.iv_ends.size(0)
    return -(-K * (B + 1) // 2) * 2 + K + prog.n + 1


def rectangles(prog, B: int, count: torch.Tensor, off: torch.Tensor, summary: torch.Tensor) -> None:
    """The launch behind a :class:`CompactLayout` (:func:`_rectangles_kernel`), from a query's live columns' ``count``."""
    K, n = prog.iv_ends.size(0), prog.n
    _rectangles_kernel[(max(K, n + 1),)](off, count, prog.iv_ends, summary, K, B, n,
                                         TILE = min(1024, max(32, host_next_power_of_2(B))), num_warps = 4)


def compact_layout(backend, liveness, regions: np.ndarray, inside: Optional[np.ndarray] = None) -> CompactLayout:
    """
    The :class:`CompactLayout` of a query: every interval's rectangles from its liveness (one launch, and the lists
    with their ranks), and the rows in ``node_flows`` of the sum ``regions`` (bool [sum regions], host) whose top-down
    values it keeps per sample; ``inside``: None, or the sum regions (bool) whose inside values it keeps per sample,
    compact (:attr:`CompactLayout.mars`). The one wait: the rows' lanes, for their widths, and every boundary's most
    live columns, for the grids -- with every sample's first lanes (:meth:`CompactLayout.sample_offsets`).
    """
    prog = backend.program()
    B = liveness.B
    count, start, columns = liveness.lists(rank = True)
    K = prog.iv_ends.size(0)
    if liveness.rectangles is not None:                                     # launched with the sweeps
        off, host = liveness.rectangles.off, liveness.rectangles.wait()
    else:
        both = torch.empty(rectangles_size(prog, B), dtype = torch.int64, device = prog.dev)
        off = both[:K * (B + 1)].view(K, B + 1)
        rectangles(prog, B, count, off, both[-(K + prog.n + 1):])
        host = both.cpu().numpy()
    total, max_count = host[-(K + prog.n + 1):-(prog.n + 1)], host[-(prog.n + 1):]
    mars = inside is not None
    regions = np.ascontiguousarray(regions, dtype = bool)
    keep_in = np.ascontiguousarray(inside, dtype = bool) if mars else regions
    (buf, R, lanes, width, offset, sample_ivs, elem_width, element_size, size, sum_lanes, m_width, m_offsets, m_ivs,
     m_elem, m_elem_size, m_size, m_lanes) = _layout_host(total, regions, keep_in, mars,
                                                          prog.reg_iv_all, prog.reg_rows, prog.elem_iv_pad,
                                                          prog.elem_slots, prog.elem_rows, ALIGN,
                                                          int(_aligned(backend.input_range[1] * B)))
    tables = launches.on_device([buf[i * R:i * R + len(regions)] for i in range(5 if mars else 3)], prog.dev)
    if mars:
        mars = dict(input_offset = 0, sum_offsets = m_offsets, sum_widths = m_width, node_size = m_size,
                    element_widths = m_elem.tolist(), element_size = m_elem_size, lanes = m_lanes, ivs = m_ivs,
                    regions = keep_in, sum_offsets_t = tables[3], sum_widths_t = tables[4])
    return CompactLayout(B = B, off = off, total = total, steps = max(1, int(np.ceil(np.log2(B + 1)))), count = count,
                         start = start, columns = columns, rank = liveness.rank, offset = offset, width = width,
                         offset_t = tables[0], width_t = tables[1], lanes_t = tables[2], size = size,
                         sum_lanes = sum_lanes, max_count = max_count, sample_ivs = sample_ivs,
                         elem_width = elem_width.tolist(), element_size = element_size, prog = prog,
                         mars = mars or None, off_host = host[:K * (B + 1)].reshape(K, B + 1))


@njit(cache = True)
def _bounded(x):
    """:func:`~pyjuice.utils.launches.bounded`."""
    g = 4
    while g * 16 <= x:
        g *= 2
    return (x + g - 1) // g * g


@njit(cache = True)
def _region_layout(keep, lanes, total, reg_iv, reg_rows, elem_pad, elem_slots, elem_rows, align):
    """For the sum regions ``keep`` (bool) a query keeps per sample, of ``lanes`` lanes a row each (``total``: every
    interval's): their rows' widths (the lanes in the steps of :meth:`CompactLayout.lanes`, aligned; 0 for the others), places (the regions' rows one after the
    other: ``offset``), the intervals they cover (bool [intervals]), every product layer group's row width (as wide as
    its products' compact values under those intervals -- ``elem_pad`` its intervals, padded past the last --, or its
    slots) and the widest group's floats, the regions' floats and their most lanes."""
    R, K = len(keep), len(total)
    width, offset = np.zeros(R, np.int64), np.zeros(R, np.int64)
    ivs = np.zeros(K, np.bool_)
    size, most = 0, 0
    for r in range(R):
        offset[r] = size
        if keep[r]:
            width[r] = (_bounded(lanes[r]) + align - 1) // align * align
            ivs[reg_iv[r]] = True
            most = max(most, lanes[r])
        size += reg_rows[r] * width[r]
    G, P = elem_pad.shape
    groups = np.zeros(G, np.int64)
    group_size = 0
    for g in range(G):
        widest = 0
        for p in range(P):
            k = elem_pad[g, p]
            if k < K and ivs[k]:
                widest = max(widest, total[k])
        groups[g] = (max(_bounded(widest), elem_slots[g]) + align - 1) // align * align
        group_size = max(group_size, elem_rows[g] * groups[g])
    return width, offset, ivs, groups, group_size, size, most


@njit(cache = True)
def _layout_host(total, regions, inside, mars, reg_iv, reg_rows, elem_pad, elem_slots, elem_rows, align, base):
    """:func:`compact_layout`'s host arrays from every interval's lanes per row (``total``): the sum regions' rows in
    ``node_flows`` (those of ``regions``) and, with ``mars``, in ``node_mars`` (``inside``, after the input rows'
    ``base`` floats), and the arrays the device takes -- the rows' offsets, widths and lanes, then (``mars``) the inside
    rows' offsets and widths -- in one buffer, each ``R`` int64 apart (16 bytes aligned, as
    :func:`~.common.pack_aligned` places them)."""
    lanes = total[reg_iv]
    width, offset, ivs, groups, group_size, size, most = _region_layout(regions, lanes, total, reg_iv, reg_rows,
                                                                        elem_pad, elem_slots, elem_rows, align)
    if mars:
        m_width, m_offset, m_ivs, m_groups, m_group_size, m_size, m_most = _region_layout(
            inside, lanes, total, reg_iv, reg_rows, elem_pad, elem_slots, elem_rows, align)
    else:
        m_width, m_offset, m_ivs, m_groups, m_group_size, m_size, m_most = width, offset, ivs, groups, 0, 0, 0
    n = len(regions)
    R = n + n % 2
    buf = np.zeros((5 if mars else 3) * R, np.int64)
    buf[:n] = offset
    buf[R:R + n] = width
    buf[2 * R:2 * R + n] = lanes
    if mars:
        buf[3 * R:3 * R + n] = base + m_offset
        buf[4 * R:4 * R + n] = m_width
    return (buf, R, lanes, width, offset, ivs, groups, group_size, size, most, m_width, base + m_offset, m_ivs,
            m_groups, m_group_size, base + m_size, m_most)


#: a re-gather program's lanes -- a region's most, rounded up to a power of 2 of at least 16, up to REGATHER_TILE --,
#: its rows of the region, and the floats it copies a step (rows x lanes); floats a segment copy's program copies.
#: Codpula-4096 x JSON hard_0 l2r B8 (8-16 lanes, 4096 rows): 87 -> 10.5 us; B32 (32-60 lanes): 95 -> 25 us
REGATHER_TILE, REGATHER_ROWS, REGATHER_FLOATS = 512, 256, 1024
COPY_TILE = 1024


@triton_jit
def _regather_kernel(src, dst, table, parents, old_off, old_count, old_rank, off, count, start, columns, B_old, B, n,
                     W, steps, ROWS: tl.constexpr, STEP: tl.constexpr, TILE: tl.constexpr):
    """One program per (``TILE`` of a region's lanes, region, ``ROWS`` of its rows; ``table`` as :func:`regather`'s --
    the lanes first, the grid's only axis long enough for every lane of a wide batch): every lane of the new layout
    -- sample ``b``, pair ``(i, j)`` -- gets the old one of sample ``parents[b]`` at the same pair (-inf where the old
    layout has none). The lanes' old places are found once, then the rows copied ``STEP`` at a time."""
    t = tl.program_id(1).to(tl.int64) * 8
    r0 = tl.program_id(2).to(tl.int64) * ROWS
    rows, k = tl.load(table + t + 4), tl.load(table + t + 5)
    idx = tl.program_id(0) * TILE + tl.arange(0, TILE)
    lanes = tl.load(off + k * (B + 1) + B).to(tl.int32)
    if (r0 < rows) & (tl.program_id(0) * TILE < lanes):
        a, e = tl.load(table + t + 6), tl.load(table + t + 7)
        m = idx < lanes
        b, i, j = _lane_ends(off, count, start, columns, k, a, e, idx, m, B, n, steps)
        p = tl.load(parents + b, mask = m, other = 0)
        old = _lane(old_off, old_count, old_rank, k, p, a, i, e, j, m, B_old, n, W)
        sw, dw = tl.load(table + t + 1), tl.load(table + t + 3)
        so, do = tl.load(table + t) + r0 * sw, tl.load(table + t + 2) + r0 * dw
        held = m & (old >= 0)
        left = tl.minimum(ROWS, rows - r0)
        for r in range(0, left, STEP):
            rs = r + tl.arange(0, STEP).to(tl.int64)
            rm = (rs < left)[:, None]
            tl.store(dst + do + rs[:, None] * dw + idx[None, :],
                     tl.load(src + so + rs[:, None] * sw + old[None, :], mask = rm & held[None, :],
                             other = float("-inf")), mask = rm & m[None, :])


#: the sites of :func:`regather` and of its copies
_REGATHER, _COPY = launches.Site(11), launches.Site(3)


def regather(prog, old: "CompactLayout", src: torch.Tensor, new: "CompactLayout", dst: torch.Tensor,
             regions: np.ndarray, parents: torch.Tensor, dst_offset: Optional[np.ndarray] = None, rows: str = "flows"):
    """
    The compact values of the sum ``regions`` (bool [sum regions]) from ``src``, laid out by ``old`` (a previous
    query's layout), into ``dst``, laid out by ``new`` (rows starting at ``dst_offset`` instead, int64 [sum regions], if
    given) -- top-down values, or inside values (``rows``, see :meth:`CompactLayout.rows`): every row of the new batch
    gets its ``parents`` row's values (int64 [B] on the device) at the same pairs of live columns -- one launch. A query
    of more evidence than its parent rows' has fewer live columns, so every new lane has an old one; a region's values
    must hold under the new evidence (none newly observed outside its scope -- top-down values -- or inside it, see
    :mod:`..queries.decoder`).
    """
    (old_offset, old_width), (new_offset, new_width) = old.rows(rows), new.rows(rows)
    table, lanes, most = _regather_table(regions, old_offset, old_width,
                                         new_offset if dst_offset is None else dst_offset, new_width, prog.reg_rows,
                                         prog.reg_iv_all, prog.iv_ends_np, new.total)
    if table.shape[0] == 0:
        return
    table, = launches.on_device([table], prog.dev)
    lanes = bounded(max(int(lanes), 1))
    tile = min(REGATHER_TILE, max(16, host_next_power_of_2(lanes)))
    x, z = -(-lanes // tile), -(-int(most) // REGATHER_ROWS)
    given = (src, dst, table, parents, old.off, old.count, old.rank, new.off, new.count, new.start, new.columns)
    _REGATHER((table.size(0), x, z, tile, old.B, new.B, prog.n, prog.W), given, counted = True,
              make = lambda R: _regather_kernel[(x, R, z)](*given, old.B, new.B, prog.n, prog.W, new.steps, ROWS = REGATHER_ROWS, STEP = max(1, REGATHER_FLOATS // tile), TILE = tile, num_warps = 4))


@njit(cache = True)
def _regather_table(regions, old_offset, old_width, dst_offset, new_width, reg_rows, reg_iv, iv_ends, total):
    """:func:`regather`'s table, a row per region of ``regions`` (int64 [regions, 8]: its rows' old place and width,
    their new place and width, its rows, its interval and the interval's ends), and the most lanes (``total``: the new
    layout's, per interval) and rows of a region in it."""
    R = 0
    for r in range(regions.size):
        if regions[r]:
            R += 1
    table = np.empty((R, 8), dtype = np.int64)
    lanes = most = 0
    i = 0
    for r in range(regions.size):
        if regions[r]:
            k = reg_iv[r]
            table[i, 0], table[i, 1], table[i, 2], table[i, 3] = old_offset[r], old_width[r], dst_offset[r], new_width[r]
            table[i, 4], table[i, 5], table[i, 6], table[i, 7] = reg_rows[r], k, iv_ends[k, 0], iv_ends[k, 1]
            lanes, most = max(lanes, total[k]), max(most, reg_rows[r])
            i += 1
    return table, lanes, most


@triton_jit
def _copy_segments_kernel(src, dst, table, TILE: tl.constexpr):
    """One program per (``TILE`` of a segment's floats, segment): ``table`` int64 [segments, 3], (source start,
    destination start, length)."""
    t = tl.program_id(1).to(tl.int64) * 3
    c = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    size = tl.load(table + t + 2)
    if tl.program_id(0).to(tl.int64) * TILE < size:
        m = c < size
        tl.store(dst + tl.load(table + t + 1) + c, tl.load(src + tl.load(table + t) + c, mask = m), mask = m)


def regather_into(state, prog, old: "CompactLayout", new: "CompactLayout", regions: np.ndarray,
                  parents: torch.Tensor, allocate, name: str = "node_flows", rows: str = "flows",
                  spare: Optional[torch.Tensor] = None):
    """
    :func:`regather` from the storage ``state`` holds as ``name`` (``node_flows`` or ``node_mars``, its ``rows`` laid
    out by ``old``) into the one ``allocate()`` returns (a dict holding it as ``name``, laid out by ``new``). Where the
    ``regions`` make most of the new storage, straight into it, the old one held meanwhile; else never holding both:
    the ``regions``' values are gathered into a scratch first, the old storage given up, and the scratch copied into
    the new one -- so a query whose rows hold little of it does not need their memory twice. ``spare``: None, or a
    storage whose values the query neither reads nor keeps; where it holds the ``regions``' values, the scratch is
    there, whatever their share. Returns ``allocate()``'s result.
    """
    new_offset, new_width = new.rows(rows)
    held, every = _region_floats(regions, prog.reg_rows, new_width)
    numel = max(int(held), 1)
    spare = spare if spare is not None and spare.numel() >= numel else None
    if spare is None and 2 * int(held) >= int(every):               # most of the new storage: in one pass, the old
        src = state.replace_storage(name, None)                      # held while the new is made
        out = allocate()
        regather(prog, old, src, new, out[name], regions, parents, rows = rows)
        return out
    regs = np.nonzero(regions)[0]
    sizes = prog.reg_rows[regs] * new_width[regs]
    starts = np.zeros(len(new_width), dtype = np.int64)
    starts[regs] = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    scratch = torch.empty(numel, device = prog.dev) if spare is None else spare[:numel]
    src = state.replace_storage(name, None)
    regather(prog, old, src, new, scratch, regions, parents, dst_offset = starts, rows = rows)
    del src
    out = allocate()
    table, = launches.on_device([np.stack([starts[regs], new_offset[regs], sizes], axis = 1)], prog.dev)
    x, given = -(-bounded(max(int(sizes.max()), 1)) // COPY_TILE), (scratch, out[name], table)
    _COPY((regs.size, x), given, counted = True, make = lambda R: _copy_segments_kernel[(x, R)](*given, TILE = COPY_TILE, num_warps = 4))
    return out


@njit(cache = True)
def _region_floats(regions, reg_rows, width):
    """The floats of the rows (``width`` per region) of the ``regions``, and of every region's."""
    held = every = 0
    for r in range(regions.size):
        f = reg_rows[r] * width[r]
        every += f
        if regions[r]:
            held += f
    return held, every


def query_layout(backend, liveness, plan, regions: np.ndarray, held: Optional[np.ndarray]) -> CompactLayout:
    """The :class:`CompactLayout` of a compact query under its ``plan``: its top-down values those of the sum
    ``regions`` (bool), its inside values those it computes per sample and those it holds (``held``: None or bool [sum
    regions])."""
    inside = plan.sample[backend.program().reg_iv_np]
    return compact_layout(backend, liveness, regions, inside = inside if held is None else inside | held)


def compact_buffers(backend, layout: CompactLayout, B: int, inputs_only: bool, carry: Optional[dict],
                    move: Optional[np.ndarray] = None):
    """
    ``(bufs, parked)``: the buffers of a compact query laid out by ``layout`` (:meth:`~..state.State.buffers`,
    ``inputs_only`` as there), and where the inside values held for it are. ``carry`` (see
    :func:`~..queries.conditional.conditional`) says where they were: the previous query's storage (its ``layout``,
    ``inside`` the regions it holds) and the storage of an earlier one (``parked``: at most one dict with ``layout``,
    ``storage``, ``inside`` and ``parents``, the rows of the query's samples there). Those of ``move`` (bool [sum
    regions]; None: all of them; :func:`held_moves`) are re-gathered into the new buffers (:func:`regather`), the
    others stay where they are: ``parked`` lists the storage still holding some, as ``carry`` does.
    """
    state, prog = backend.state, backend.program()
    allocate = lambda: state.buffers(B, inputs_only, layout.mars)
    if carry is None:
        return allocate(), []
    sources = [dict(layout = carry["layout"], storage = None, inside = carry["inside"], parents = carry["parents"])]
    sources += carry.get("parked", ())
    moved = [s["inside"] if move is None else s["inside"] & move for s in sources]
    if len(sources) == 1 and not (sources[0]["inside"] & ~moved[0]).any():   # the previous storage, given up
        bufs = allocate() if not moved[0].any() else regather_into(state, prog, sources[0]["layout"], layout,
                                                                   moved[0], sources[0]["parents"], allocate,
                                                                   "node_mars", "mars", _spare(state, prog, carry))
        return bufs, []
    if sources[0]["inside"].any():                                         # kept apart from the new buffers
        sources[0]["storage"] = state.replace_storage("node_mars", None)
    bufs = allocate()
    for s, regions in zip(sources, moved):
        if regions.any():
            regather(prog, s["layout"], s["storage"], layout, bufs["node_mars"], regions, s["parents"], rows = "mars")
    left = [dict(s, inside = s["inside"] & ~regions) for s, regions in zip(sources, moved)]
    return bufs, [s for s in left if s["inside"].any()]


def _spare(state, prog, carry: dict) -> Optional[torch.Tensor]:
    """The longest stretch of the previous query's top-down storage (``node_flows``, laid out by ``carry["layout"]``)
    holding none of the values a compact query keeps (``carry["regions"]``, see :func:`compact_buffers`): the others
    are dead, so it is a scratch to move inside values through (:func:`regather_into`). None without that storage."""
    storage = state.storage("node_flows")
    if storage is None or carry.get("regions") is None:
        return None
    offset, width = carry["layout"].rows("flows")
    start, end = _largest_gap(carry["regions"], offset, width, prog.reg_rows, storage.numel())
    return storage[start:end] if end > start else None


@njit(cache = True)
def _largest_gap(regions, offset, width, reg_rows, numel):
    """``(start, end)``: the longest stretch of ``numel`` floats holding no row of the ``regions`` (``offset`` /
    ``width``: per region, its rows' place and width), the first of them -- starting 16 bytes into the floats, past
    every row before it."""
    regs = np.nonzero(regions)[0]
    lo = offset[regs]
    order = np.argsort(lo, kind = "mergesort")
    start, best, best_start, best_end = 0, -1, 0, 0
    for j in range(regs.size + 1):
        end = lo[order[j]] if j < regs.size else numel
        at = -(-start // 4) * 4                                      # (16 bytes into the storage)
        if end - at > best:
            best, best_start, best_end = end - at, at, end
        if j < regs.size:
            r = regs[order[j]]
            start = max(start, offset[r] + reg_rows[r] * width[r])
    return best_start, best_end


#: a compact query leaves the held inside values it does not read where they are (:func:`held_moves`) only when the
#: values held take at least this many floats: below, moving them all costs less than keeping track of another storage
#: (and of which values its launches read)
PARK_MIN_FLOATS = 1 << 24


def worth_parking(prog, carry: dict) -> bool:
    """Whether the inside values held for a compact query (``carry``, see :func:`compact_buffers`) take at least
    :data:`PARK_MIN_FLOATS`: if not, it re-gathers them all into its rows."""
    return sum(int((prog.reg_rows * s["layout"].rows("mars")[1])[s["inside"]].sum())
               for s in [carry] + list(carry.get("parked", ()))) >= PARK_MIN_FLOATS


def partial_carry(prog, plan, carry: Optional[dict]):
    """
    ``(carry, partial)``: ``carry`` (see :func:`compact_buffers`) with, among the inside values it re-gathers, those of
    the regions its query computes per sample (:attr:`~..queries.backend.plans.QueryPlan.sample`) that some of its rows
    hold (``carry["partial"]``, see :mod:`..queries.decoder`) -- those rows keep their values, the others' are
    computed over them -- and those regions (bool [sum regions]; None for none).
    """
    if carry is None or carry.get("partial") is None:
        return carry, None
    partial = carry["partial"] & plan.sample[prog.reg_iv_np]
    if not partial.any():
        return carry, None
    return dict(carry, inside = carry["inside"] | partial), partial


@triton_jit
def _fresh_lanes_kernel(off, table, base, perm, rank, B, steps, TILE: tl.constexpr):
    """One program per (``TILE`` lanes, interval ``e`` of :func:`fresh_order`'s): ``table[e]`` = (the interval, its
    rows' lanes, its list's first slot in ``perm``, in ``rank``), ``base[e, b]`` = where the lanes of sample ``b`` start
    in that list less its first lane (negative for a row holding its values). Every lane's place in the list (``rank``,
    -1 for a held one), and the lane in every place (``perm``)."""
    e = tl.program_id(1)
    t = table + e * 4
    lane = tl.program_id(0) * TILE + tl.arange(0, TILE)
    m = lane < tl.load(t + 1)
    b = _lane_sample(off, tl.load(t), lane, B, steps)
    at = tl.load(base + e * B + b, mask = m, other = -1) + lane
    fresh = m & (at >= 0)
    tl.store(rank + tl.load(t + 3) + lane, tl.where(fresh, at, -1).to(tl.int32), mask = m)
    tl.store(perm + tl.load(t + 2) + at, lane.to(tl.int32), mask = fresh)


#: the lanes of a program of :func:`_fresh_lanes_kernel`
FRESH_TILE = 1024


@dataclass
class FreshOrder:
    """
    The columns the sums of a compact query compute when some of its rows hold inside values (:func:`partial_carry`):
    of a sum region some rows hold, the lanes of the others, in order. As the fused sums read a query's lane order
    (:class:`~.live.LaneOrder`): per sum region (``reg_first``, ``reg_live``) those lanes in ``perm`` -- every lane in
    order for the other regions --, and as many columns (``slots``, its rows' lanes otherwise: the row's
    ``regions["slots"]`` for the fused sums, which then leave the other lanes as they are). For the dense sum path,
    :meth:`dense`. ``ivs``: the intervals of the regions some rows hold.
    """

    perm: torch.Tensor
    rank: torch.Tensor
    reg_first: torch.Tensor
    reg_live: torch.Tensor
    slots: torch.Tensor
    ivs: np.ndarray
    lists: dict

    @property
    def lanes(self) -> "FreshOrder":
        """The lane order (itself), as the fused sums read a query's liveness."""
        return self

    def dense(self, iv: int, ncols: int):
        """``(perm, rank, count)`` (as :meth:`~.live.LaneOrder.segment`'s) of a row of interval ``iv`` (of ``self.ivs``;
        ``ncols`` lanes): the lanes of the rows computing theirs, which the dense sum path multiplies alone, leaving
        the others as they are -- None when that is every lane (the rows holding theirs have none)."""
        p0, r0, count = self.lists[iv]
        if count == ncols:
            return None
        return self.perm[p0:p0 + count], self.rank[r0:r0 + ncols], count


def fresh_order(layout: "CompactLayout", regions: np.ndarray, fresh: np.ndarray) -> FreshOrder:
    """:class:`FreshOrder` of a compact query whose rows hold the inside values of the sum ``regions`` (bool [sum
    regions]) but those ``fresh`` (bool [sum regions, B]; a region's rows are its interval's) of their rows: every
    other region's lanes in order. One launch makes the lists from the host's lane offsets
    (:meth:`CompactLayout.sample_offsets`)."""
    prog, B = layout.prog, layout.B
    lanes = layout.total[prog.reg_iv_all].astype(np.int64)
    first, live = np.zeros_like(lanes), lanes.copy()
    up = lambda x: -(-x // 4) * 4                                   # (each list 16 bytes into the buffers)
    top = up(int(lanes.max(initial = 0)))
    regs = np.nonzero(regions)[0]
    ivs, at = np.unique(prog.reg_iv_all[regs], return_index = True)
    off, f = layout.off_host[ivs], fresh[regs[at]]                  # per interval: [B + 1] offsets, [B] fresh rows
    sizes = np.diff(off, axis = 1) * f
    base = np.where(f, np.cumsum(sizes, axis = 1) - sizes - off[:, :B], -1 - off[:, B:])
    count, ncols = sizes.sum(axis = 1), layout.total[ivs].astype(np.int64)
    p0, r0 = top + np.cumsum(up(count)) - up(count), np.cumsum(up(ncols)) - up(ncols)
    table = np.stack([ivs, ncols, p0, r0], axis = 1).astype(np.int64)
    e_of = np.searchsorted(ivs, prog.reg_iv_all[regs])
    first[regs], live[regs] = p0[e_of], count[e_of]
    lists = dict(zip(ivs.tolist(), zip(p0.tolist(), r0.tolist(), count.tolist())))
    p0, r0 = top + int(up(count).sum()), int(up(ncols).sum())
    small, s_at = pack_aligned([first, live], np.int32)
    wide, w_at = pack_aligned([table.ravel(), base.ravel(), live], np.int64)
    small, wide = torch.from_numpy(small).to(prog.dev), torch.from_numpy(wide).to(prog.dev)
    perm = torch.empty(max(p0, 1), dtype = torch.int32, device = prog.dev)
    rank = torch.empty(max(r0, 1), dtype = torch.int32, device = prog.dev)
    perm[:top] = layout.identity(top)
    if ivs.size:
        grid = (-(-max(int(table[:, 1].max()), 1) // FRESH_TILE), ivs.size)
        _fresh_lanes_kernel[grid](layout.off, wide[w_at[0]:], wide[w_at[1]:], perm, rank, B, layout.steps,
                                  TILE = FRESH_TILE, num_warps = 4)
    view = lambda t, at, i, size: t[at[i]:at[i] + size]
    return FreshOrder(perm = perm, rank = rank, reg_first = view(small, s_at, 0, lanes.size),
                      reg_live = view(small, s_at, 1, lanes.size), slots = view(wide, w_at, 2, lanes.size), ivs = ivs,
                      lists = lists)


def fresh_counts(layout: "CompactLayout", regions: np.ndarray, fresh: np.ndarray) -> torch.Tensor:
    """
    int32 [intervals, B + 1] on the device: per interval (``prog.intervals``' numbers), the prefix counts over its
    samples of those whose products a compact query computes -- every one, but in the interval of sum ``regions``
    (bool [sum regions]: those some rows hold the inside values of, see :func:`partial_carry`) that are all its
    regions, those ``fresh`` (bool [sum regions, B]): its products' values are read by those sums alone, which compute
    the other rows' lanes only (:func:`fresh_order`). See :func:`~.kernels.prod.launches._fresh_tile`.
    """
    prog = layout.prog
    out = np.ones((len(prog.all_ivs), layout.B), dtype = np.int32)
    s_of = prog.reg_iv_np
    for s in np.unique(s_of[regions]):
        regs = np.nonzero(s_of == s)[0]
        if regions[regs].all():
            out[prog.reg_iv_all[regs[0]]] = fresh[regs[0]]
    cum = np.zeros((out.shape[0], out.shape[1] + 1), dtype = np.int32)
    np.cumsum(out, axis = 1, out = cum[:, 1:])
    return torch.from_numpy(cum).to(prog.dev)


def held_moves(prog, carry: dict, read: np.ndarray) -> np.ndarray:
    """
    bool [sum regions]: the held inside values a compact query re-gathers into its rows (:func:`compact_buffers`,
    ``carry`` as there): those it reads (``read``, see :func:`~..queries.backend.plans.read_regions`), and of the others
    all but those of the storage holding the most of them, which stay there -- one storage at most is kept besides the
    buffers. A query that reads few of many held values (decoding left to right: the block after the target) thus
    moves those alone, each once; values it holds but never reads again (a left-to-right prefix's) do not pile up in
    storages of their own.
    """
    sources = [carry] + list(carry.get("parked", ()))
    unread = [int((prog.reg_rows * s["layout"].rows("mars")[1])[s["inside"] & ~read].sum()) for s in sources]
    keep = int(np.argmax(unread)) if max(unread) > 0 else -1                # the storage holding the most unread
    out = read.copy()
    for i, s in enumerate(sources):
        if i != keep:
            out |= s["inside"]
    return out

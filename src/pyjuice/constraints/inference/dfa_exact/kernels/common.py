"""
What the kernels share: the operand kinds of a step, CUDA's grid limits, the int32 index lists through which a launch
runs a subset of its steps (16-byte aligned, :func:`pack_aligned`), the node tiles of the walk kernels
(:func:`node_tiles`), and the Triton device functions several kernels use -- a block's address, an interval's tables,
slots and column pairs, log-space accumulation, a TF32 dot's operands.
"""

from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import triton
import triton.language as tl
from numba import njit


#: operand kinds: a sum node's block in ``node_mars``, an intermediate block in scratch, the identity
SUM, TEMP, IDENTITY = 0, 1, 2

#: CUDA's limit on the programs along a grid's first axis, and along each of the others
MAX_GRID = (2 ** 31 - 1, 65535)


def grid_chunks(count: int, axis: int):
    """``(first, size)`` of every launch that ``count`` programs along grid ``axis`` take: one launch, unless the
    count passes CUDA's limit there (each kernel adds ``first`` to its program id on that axis)."""
    limit = MAX_GRID[axis]
    if count <= limit:
        return [(0, count)] if count > 0 else []
    return [(first, min(limit, count - first)) for first in range(0, count, limit)]


def pack_aligned(arrays: Sequence[np.ndarray], dtype) -> Tuple[np.ndarray, np.ndarray]:
    """``(buffer, starts)``: ``arrays`` concatenated as ``dtype``, each starting 16 bytes into the buffer: Triton
    specializes a pointer argument on that alignment, so a view at another offset would compile and run a slower
    variant of its kernel."""
    step = 16 // np.dtype(dtype).itemsize
    sizes = np.fromiter((len(a) for a in arrays), dtype = np.int64, count = len(arrays))
    starts = np.zeros(len(arrays) + 1, dtype = np.int64)
    np.cumsum(-(-sizes // step) * step, out = starts[1:])
    buf = np.zeros(int(starts[-1]), dtype = dtype)
    for a, s, k in zip(arrays, starts.tolist(), sizes.tolist()):
        buf[s:s + k] = a
    return buf, starts


def one_copy(arrays: Sequence[np.ndarray], device, dtype = np.int32) -> list:
    """``arrays`` on ``device`` in one copy, of their shapes, each as :func:`pack_aligned` places it. The host does not wait for the
    device: the copy is queued behind what the stream has to do (its source, ordinary memory, is read before the call returns)."""
    buf, starts = pack_aligned([a.reshape(-1) for a in arrays], dtype)
    table = torch.from_numpy(buf).to(device, non_blocking = True)
    return [table[at:at + a.size].view(a.shape) for a, at in zip(arrays, starts.tolist())]


class OneCopy:
    """Int32 tables of a circuit's launches on their way to the device, in one copy (thousands of them; every copy from
    the host waits for the stream): :meth:`add` gives a place for a table, :meth:`upload` copies them all, and
    :func:`settled` reads the tables at their places in what was built with them."""

    class Place:
        __slots__ = ("host", "tensor")

    def __init__(self):
        self.places = []

    def add(self, array: np.ndarray) -> "OneCopy.Place":
        place = OneCopy.Place()
        place.host, place.tensor = np.asarray(array), None
        self.places.append(place)
        return place

    def upload(self, dev) -> None:
        buf, starts = pack_aligned([p.host.reshape(-1) for p in self.places], np.int32)
        tables = torch.from_numpy(buf).to(dev)
        for p, s in zip(self.places, starts.tolist()):
            p.tensor, shape = tables[s:s + p.host.size], p.host.shape
            if len(shape) != 1:
                p.tensor = p.tensor.view(shape)
            p.host = None


def settled(x):
    """``x``, a tuple or dict of them or anything else, with the tables of :class:`OneCopy` at their places."""
    if isinstance(x, OneCopy.Place):
        return x.tensor
    if isinstance(x, tuple):
        return tuple(settled(v) for v in x)
    if isinstance(x, dict):
        return {k: settled(v) for k, v in x.items()}
    return x


class IndexList:
    """An int32 index list of a query plan: ``host`` (numpy) until :meth:`IndexLists.upload` copies it to the device
    (``tensor``) and drops it -- a cached plan holds the device copy alone (the host one may view a planner's whole
    output). ``height``: for a list of node tiles (:func:`node_tiles`), their kernels' tile height, else None."""

    __slots__ = ("host", "tensor", "height")

    def __init__(self, host, height: Optional[int] = None):
        self.host, self.tensor, self.height = host, None, height


def tensor(item: Optional[IndexList]):
    """An index list's device tensor, or None (every row)."""
    return None if item is None else item.tensor


#: the rows of a node tile (:func:`node_tiles`): the most children (or destinations) of a walk kernel's table that one
#: program computes together, walking their shared indices once
NODE_TILE = 16
_NODE_TILE = tl.constexpr(NODE_TILE)


def packed(columns: np.ndarray, radix: int) -> np.ndarray:
    """int64 [rows]: every row of the non-negative ``columns`` [rows, k] (each below ``radix``) as one number, in the
    rows' lexicographic order."""
    out = columns[:, 0].astype(np.int64)
    for c in range(1, columns.shape[1]):
        out = out * radix + columns[:, c]
    return out


def _row_keys(keys) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """``(numbers, cols)``: the rows of ``keys`` (int arrays, a value per row each, or [rows, k]) as [rows, k] ``cols``,
    and as one int64 each in their lexicographic order, where those fit (else None)."""
    cols = np.concatenate([np.asarray(k, dtype = np.int64).reshape(len(keys[0]), -1) for k in keys], axis = 1)
    if cols.shape[0] == 0:
        return None, cols
    low, span = cols.min(axis = 0), cols.max(axis = 0) - cols.min(axis = 0) + 1
    room = 1
    for s in span.tolist():
        room *= s
    if room >= 1 << 62:
        return None, cols
    out = cols[:, 0] - low[0]
    for c in range(1, cols.shape[1]):
        out = out * span[c] + (cols[:, c] - low[c])
    return out, cols


def node_groups(*keys: np.ndarray) -> np.ndarray:
    """Every row's group (int64 [rows]): the rows with equal ``keys`` (int arrays, a value per row each, or [rows, k])
    share one, numbered in the rows' lexicographic order."""
    numbers, cols = _row_keys(keys)
    if numbers is None:
        return np.unique(cols, axis = 0, return_inverse = True)[1].reshape(-1)
    return np.unique(numbers, return_inverse = True)[1].reshape(-1)


def first_occurrence_groups(*keys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``(group, first)``: :func:`node_groups`' rows with equal ``keys``, numbered as they first occur, and every group's
    first row."""
    numbers, cols = _row_keys(keys)
    if numbers is None:
        _, at, inverse = np.unique(cols, axis = 0, return_index = True, return_inverse = True)
    else:
        _, at, inverse = np.unique(numbers, return_index = True, return_inverse = True)
    order = np.argsort(at)
    rank = np.empty(at.size, dtype = np.int64)
    rank[order] = np.arange(at.size)
    return rank[inverse.reshape(-1)], at[order]


@njit(cache = True)
def _node_tiles(group, pos, tile):
    """:func:`node_tiles`' tiles (flat) and their most rows: a counting sort of ``pos`` by group."""
    groups = 0
    for p in pos:
        groups = max(groups, group[p] + 1)
    count = np.zeros(groups, dtype = np.int64)
    for p in pos:
        count[group[p]] += 1
    first = np.zeros(groups + 1, dtype = np.int64)                 # every group's first tile
    for g in range(groups):
        first[g + 1] = first[g] + (count[g] + tile - 1) // tile
    out = np.full(first[groups] * tile, -1, dtype = np.int32)
    fill = np.zeros(groups, dtype = np.int64)
    most = 1
    for p in pos:
        g = group[p]
        r = fill[g]
        out[(first[g] + r // tile) * tile + r % tile] = p
        fill[g] = r + 1
        most = max(most, min(r + 1, tile))
    return out, most


def node_tiles(group: np.ndarray, sel: Optional[np.ndarray] = None) -> Tuple[np.ndarray, int]:
    """The rows ``sel`` (all if None) of a walk kernel's table in tiles of :data:`NODE_TILE`, each of one ``group``
    (:func:`node_groups`; groups in order, a group's rows in ``sel``'s): int32 [tiles * NODE_TILE], -1 past a tile's
    last row, and the kernels' tile height -- the most rows of a tile, 1, 4 or NODE_TILE (few variants to compile)."""
    pos = np.arange(group.size, dtype = np.int64) if sel is None else np.asarray(sel, dtype = np.int64)
    tiles, most = _node_tiles(np.asarray(group, dtype = np.int64), pos, NODE_TILE)
    return tiles, 1 if most == 1 else 4 if most <= 4 else NODE_TILE


@triton.jit
def _tile_rows(tiles, pid, TN: tl.constexpr, SUBS: tl.constexpr):
    """The rows of a walk kernel's table that program ``pid`` computes, from its node tile (:func:`node_tiles`; the
    tile's ``SUBS`` programs ``TN`` rows each): ``(rows, real)`` -- a padding row repeats the tile's first (every
    index read stays valid; its values are neither read nor written) -- and the tile's first row."""
    tile = pid // SUBS
    first = tl.load(tiles + tile * _NODE_TILE)
    rows = tl.load(tiles + tile * _NODE_TILE + (pid % SUBS) * TN + tl.arange(0, TN))
    real = rows >= 0
    return tl.where(real, rows, first), real, first


@triton.jit
def _child(idx, c, INDEXED: tl.constexpr):
    """The row of a table that program ``c`` owns: the ``c``-th of a query plan's index list, or ``c``."""
    if INDEXED:
        return tl.load(idx + c)
    else:
        return c


@triton.jit
def _block_ptr(row, reg, node_mars, prior_mars, temp, reg_offset, reg_width, reg_first, prior_offset, prior_width,
               reg_prior, temp_width, KIND: tl.constexpr):
    """Start of a block operand, and whether every sample has a block of its own there (sample ``b``'s then ``b *
    slots`` further): a sum node's row -- in its region of ``node_mars``, or of ``prior_mars`` when the query plan
    keeps the region's values there (``reg_prior``, see :mod:`.plans`), its one block read by every sample -- or
    a scratch row."""
    if KIND == 0:
        k = row - tl.load(reg_first + reg)
        shared = tl.load(reg_prior + reg) != 0
        own = node_mars + tl.load(reg_offset + reg) + k * tl.load(reg_width + reg)
        prior = prior_mars + tl.load(prior_offset + reg) + k * tl.load(prior_width + reg)
        return tl.where(shared, prior, own), ~shared
    else:
        return temp + row.to(tl.int64) * temp_width, row >= 0


@triton.jit
def _state_at(state_id, t, i, mask, W):
    """The automaton state of column ``i`` at boundary ``t`` (-1 for a padding column, or off ``mask``) -- over
    ``mask``'s lanes (``i`` may be one column for all of them; ``t`` a tensor or a Python int)."""
    idx = tl.zeros_like(mask).to(tl.int64) + (t * W + i)
    return tl.load(state_id + idx, mask = mask, other = -1)


@triton.jit
def _next_col_of(delta, col_of_state, s, c, mask, t, K, C):
    """The column at boundary ``t + 1`` that class ``c`` leads state ``s`` to: ``col_of_state[t + 1, delta[s, c]]``,
    -1 where that state is inactive there (pruned or dead), ``s`` is -1, or off ``mask`` -- 64-bit offsets
    (``delta`` [K, C], ``col_of_state`` [n + 1, K]; ``t`` a tensor or a Python int)."""
    ok = mask & (s >= 0)
    succ = tl.load(delta + (s.to(tl.int64) * C + c), mask = ok, other = 0)
    return tl.load(col_of_state + (succ.to(tl.int64) + (t + 1) * K), mask = ok, other = -1)


@triton.jit
def _next_col(next_col, delta, state_id, col_of_state, t, i, c, mask, K, W, C, HOMOGENEOUS: tl.constexpr):
    """``next_col[t, i, c]`` (see :class:`~..compiled.layout.BoundaryLayout`): the column at boundary ``t + 1`` that
    class ``c`` leads column ``i`` at ``t`` to, -1 where none -- from the table ``next_col`` [n, W, C], or
    (``HOMOGENEOUS``: the table too large to keep, see :data:`~..compiled.program.TRANSITION_TABLE_MAX_ENTRIES`) from
    the automaton's transitions ``delta`` through the boundaries' column maps (:func:`_state_at`,
    :func:`_next_col_of`). 64-bit offsets; ``i`` may be one column for every lane of ``mask``."""
    if HOMOGENEOUS:
        return _next_col_of(delta, col_of_state, _state_at(state_id, t, i, mask, W), c, mask, t, K, C)
    else:
        idx = tl.zeros_like(mask).to(tl.int64) + (t * W + i)
        return tl.load(next_col + (idx * C + c), mask = mask, other = -1)


@triton.jit
def _exit_width(width, t2, n):
    """Columns at the exit boundary ``t2``: a sequence end is one column (summed over the accepting states)."""
    return tl.where(t2 == n, 1, tl.load(width + tl.minimum(t2, n)))


@triton.jit
def _interval(iv_of, iv_info, a, b, n):
    """``(slots, positions, pairs)`` of the interval ``[a, b)``: its blocks' slots per sample, and where its
    position and pair tables start (-1 when it keeps every pair; see :class:`~.dfa_exact.compiled.reachability.IntervalTables`)."""
    k = tl.load(iv_of + a * (n + 1) + b).to(tl.int64) * 3
    return tl.load(iv_info + k).to(tl.int32), tl.load(iv_info + k + 1), tl.load(iv_info + k + 2)  # 32-bit index math


@triton.jit
def _slot(iv_table, positions, r, c, ncols, mask, FULL: tl.constexpr):
    """The slot of pair ``(r, c)`` in a block with ``ncols`` exit columns: negative where the automaton does not join
    them, or ``r`` is negative. ``FULL``: the block's interval keeps every pair (known when the kernel is compiled);
    else the interval's tables say (``positions`` -1: it keeps every pair)."""
    if FULL:
        return r * ncols + c
    else:
        return tl.where(positions < 0, r * ncols + c,
                        tl.load(iv_table + positions + r * ncols + c, mask = mask & (r >= 0) & (positions >= 0),
                                other = -1))


@triton.jit
def _pair(iv_table, pairs, p, mask, FULL: tl.constexpr):
    """``i * X + j`` of the pair ``(i, j)`` in slot ``p`` (``FULL`` as for :func:`_slot`)."""
    if FULL:
        return p
    else:
        return tl.where(pairs < 0, p, tl.load(iv_table + pairs + p, mask = mask & (pairs >= 0), other = 0))


@triton.jit
def _lse_step(m, acc, v):
    """One step of an online log-sum-exp (``m``: running max, ``acc``: running sum scaled by ``exp(-m)``)."""
    m_new = tl.maximum(m, v)
    scale = tl.where(m_new == float("-inf"), 1.0, tl.exp(m - m_new))
    shift = tl.where(m_new == float("-inf"), 0.0, m_new)
    return m_new, acc * scale + tl.exp(v - shift)


@triton.jit
def _tf32_operand(x, PRECISION: tl.constexpr):
    """A dot's operand ``x`` as a dot of ``PRECISION`` should read it: under "tf32" an fp32 ``x`` rounded to the
    nearest TF32 value (ties away from zero, as ``cvt.rna.tf32.f32``; finite ``x``). A Triton TF32 dot hands the
    tensor cores the fp32 bits, of which they drop the low 13 -- every operand truncated, every product biased low
    (by 6.5e-4 relative on uniform operands), a bias that compounds through a circuit's layers. Otherwise ``x``
    unchanged (other precisions; narrower types are exact in TF32)."""
    if PRECISION == "tf32":
        if x.dtype == tl.float32:
            x = ((x.to(tl.int32, bitcast = True) + 0x1000) & -8192).to(tl.float32, bitcast = True)
    return x


# -------------------------------------------------------------------------------------------------
# The top-down pass: a sum's children from the sum
# -------------------------------------------------------------------------------------------------

@triton.jit
def _logaddexp_tile(a, b):
    hi = tl.maximum(a, b)
    s = tl.where(hi == float("-inf"), 0.0, hi)
    return tl.where(hi == float("-inf"), float("-inf"), tl.log(tl.exp(a - s) + tl.exp(b - s)) + s)


_PDL = {}


def scratch(prog, name: str, size: int, zeros: bool = False) -> torch.Tensor:
    """Int32 scratch of at least ``size`` on ``prog``'s device, kept as ``prog``'s ``name`` for the next launch (launches on one stream use it one after the other) and grown
    as needed; ``zeros``: zeros when made, which every launch leaves zero."""
    kept = getattr(prog, name, None)
    if kept is None or kept.numel() < size:
        kept = (torch.zeros if zeros else torch.empty)(max(size, 1 << 12), dtype = torch.int32, device = prog.dev)
        setattr(prog, name, kept)
    return kept


def pdl_launch(dev: torch.device) -> bool:
    """Whether a launch on ``dev`` may be a programmatic dependent of the launch before it (compute capability 9 on):
    the kernels taking it (a ``PDL`` constexpr) wait for that launch first thing (``gdc_wait``), so only their launch
    overlaps it -- and they finish after it, as every launch after them may assume."""
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    hit = _PDL.get(key)
    if hit is None:
        hit = _PDL[key] = torch.cuda.get_device_capability(key)[0] >= 9
    return hit


def most_in_runs(values: np.ndarray, ptr: np.ndarray, floor: int = 0) -> np.ndarray:
    """int64 [len(ptr) - 1]: the largest of every run ``values[ptr[k]:ptr[k + 1]]``, at least ``floor`` (an empty run:
    ``floor``)."""
    out = np.full(ptr.size - 1, floor, dtype = np.int64)
    some = ptr[1:] > ptr[:-1]
    if some.any():
        out[some] = np.maximum(np.maximum.reduceat(values, ptr[:-1][some]), floor)
    return out


def available_memory(dev: torch.device) -> int:
    """The bytes this process can still take on a GPU: its free memory and the blocks the caching allocator holds unused
    (read in one call: :func:`torch.cuda.memory_stats` flattens every statistic, a millisecond on the host)."""
    stats = torch.cuda.memory_stats_as_nested_dict(dev)
    held = stats["reserved_bytes"]["all"]["current"] - stats["allocated_bytes"]["all"]["current"] if stats else 0
    return torch.cuda.mem_get_info(dev)[0] + held

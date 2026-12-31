"""
The constraint's side of the lifted values: which automaton states can occur at each boundary of the PC's positions,
and how they move from one position to the next (:func:`build_layout`), with the tables the kernels read them through
(:class:`Reachability`, :class:`IntervalTables`).

Boundary ``t`` (``t = 0, ..., n``) is the point just before the PC reads ``x_t``. A state is ACTIVE at
boundary ``t`` if it is reachable from the initial state in exactly ``t`` tokens and can still reach an
accepting state in exactly ``n - t`` tokens; every other state contributes nothing to any accepted
string of length ``n`` and gets no column. Columns at a boundary are its active states, farthest from
acceptance first (the automaton's shortest number of tokens to an accepting state), ties by state id: any order
is valid, and this one gathers the (column, column) pairs the automaton cannot join into whole tiles, which the
product kernels skip (:class:`Reachability`).

The layout depends only on the automaton and ``n`` -- never on the PC, its parameters or evidence -- so it
is built once and kept with the automaton object (hashing the automaton's tables would take longer than building it).
"""

from __future__ import annotations

import weakref
from collections import OrderedDict
from dataclasses import dataclass
from functools import cached_property
from typing import Optional

import numpy as np
import torch
from numba import njit

from ....language.dfa import DFA
from .reachability import Reachability


@dataclass(frozen = True)
class BoundaryLayout:
    """
    Active automaton states per boundary, and the column-to-column transitions between boundaries.

    :ivar n: number of positions
    :ivar token_class: [V] the automaton's token classes
    :ivar width: [n+1] number of active states (columns) per boundary
    :ivar state_id: [n+1, W] automaton state of every column, ``-1`` for padding (``W`` = max width); a
        boundary's columns run from the state farthest from acceptance to the nearest, ties by state id
    :ivar col_of_state: [n+1, K] column of every automaton state, ``-1`` if inactive
    :ivar delta: [K, C] the automaton's transitions: the successor state of every (state, class), on the host, made if it is to come
    :ivar satisfiable: whether any string of length ``n`` is accepted. If not, every boundary is empty.
    :ivar num_states, num_classes, max_width: ``K``, ``C``, ``W``
    :ivar device: where the passes over the circuit's layers read it (:attr:`on_device`)
    :ivar live: int32 [S] on the host, the LIVE states, those with a column at some boundary, by state id: what is kept of the automaton, and all that the kernels read of it, is theirs alone, by their
        numbers here (one more, ``S``, stands for every other state). A schema's automaton of 778 thousand states has 73 thousand in 32 tokens
    :ivar order: int32 [S] on the host, their numbers in the order of the columns
    :ivar moves: their moves and their columns, on the host (:func:`_columns_of`'s); None where they are too many (:data:`MOVES`, :data:`PLACES`): then ``made`` has them
    :ivar made: None, or `on_device`

    :ivar anywhere: whether strings may begin at any of the automaton's states rather than its initial one: a question says at which a row of its does (``history``). Then every state is active at boundary 0 that
        some string of ``n`` tokens is accepted from. For kernels that are told where a row begins alone (:attr:`~..backend.DFAExactBackend.anywhere`)

    Boundary 0 holds only the initial state (column 0; not ``anywhere``), and every active state at boundary ``n`` is
    accepting, so neither needs a separate table. The column-to-column transitions between boundaries are the
    automaton's through the two boundaries' column maps -- :meth:`next_col_at` gives one boundary's table; the table
    over every boundary, ``[n, W, C]``, is never kept (2.4e9 entries for a JSON schema's automaton over 1024
    positions).
    """

    n: int
    token_class: torch.Tensor
    width: torch.Tensor
    table: object                                     # the automaton's: a tensor, or one to come (it holds the automaton's moves, not the automaton)
    satisfiable: bool
    num_states: int
    num_classes: int
    max_width: int
    device: torch.device
    live: np.ndarray
    order: np.ndarray
    moves: Optional[tuple] = None
    made: Optional[tuple] = None
    anywhere: bool = False

    @cached_property
    def first_columns(self) -> np.ndarray:
        """int32 [K, 2], on the host: every state's column at boundary 0 (-1: nothing is accepted from there), and its number among the live ones (``S``: it is none)."""
        out = np.full((self.num_states, 2), (-1, self.live.size), dtype = np.int32)
        out[self.live, 0], out[self.live, 1] = self.moves[3][0, :-1].numpy(), np.arange(self.live.size, dtype = np.int32)
        return out

    @cached_property
    def on_device(self) -> tuple:
        """``(delta, state_id, col_of_state, order)``, int32: the layout as the passes over the circuit's layers read it, on :attr:`device`, made when first read (sessions whose
        kernels answer everything never do), of the live states alone, by their numbers: ``delta`` [S + 1, C], ``state_id`` [n + 1, W] (-1: padding), ``col_of_state`` [n + 1, S + 1],
        ``order`` [S + 1] the states in the order of the columns. The last state stands for all others."""
        return _tables_of(self) if self.made is None else self.made

    @cached_property
    def delta(self) -> torch.Tensor:
        return self.table if isinstance(self.table, torch.Tensor) else self.table.dense()

    @cached_property
    def state_id(self) -> torch.Tensor:
        column = self.on_device[1].cpu().numpy() if self.moves is None else self.moves[4].numpy()
        live = np.append(self.live, -1).astype(np.int64)                # (padding: -1, or one past the live states)
        return torch.from_numpy(live[column])

    @cached_property
    def col_of_state(self) -> torch.Tensor:
        return torch.from_numpy(_places_of(self.state_id.numpy(), self.num_states))

    @cached_property
    def reachability(self) -> "Reachability":
        """The pairs of columns the automaton joins, per interval (:class:`Reachability`, built on first use and kept
        with the layout)."""
        return Reachability(weakref.proxy(self))     # (it keeps it: no cycle to wait for a collection)

    def next_col_at(self, t: int) -> torch.Tensor:
        """[width[t], C]: the column at boundary ``t + 1`` reached from every column at ``t`` by a token of each class,
        ``-1`` if that successor is inactive (pruned or dead) -- :func:`next_columns` of this layout's tables."""
        return next_columns(self.delta, self.state_id, self.col_of_state, t, int(self.width[t]))

    def next_col_table(self) -> torch.Tensor:
        """[n, W, C]: every boundary's :meth:`next_col_at`, ``-1`` past its columns -- for inspection of small
        automata (the backend never builds it)."""
        out = torch.full((self.n, self.max_width, self.num_classes), -1, dtype = torch.long)
        for t in range(self.n):
            out[t, :int(self.width[t])] = self.next_col_at(t)
        return out

    @property
    def on_host(self) -> Optional[tuple]:
        """:attr:`on_device`'s ``(delta, state_id, col_of_state)`` as arrays, int64, for an automaton of few live states (:data:`HOST_ENTRIES`), else None: the passes' tables are then made on the host
        too (:mod:`~..kernels.transitions.host`)."""
        S = self.live.size
        if self.moves is None or (S + 1) * self.num_classes > HOST_ENTRIES:
            return None
        first, kinds, dst, _, column = (a.numpy() for a in self.moves)
        state_id = np.where(column == S, -1, column).astype(np.int64)
        return _table_of(first, kinds, dst, self.num_classes), state_id, _places_of(state_id, S + 1)

    def transitions(self, device) -> "Transitions":
        """The layout's transitions on ``device`` (:class:`Transitions`)."""
        device = torch.device(device)
        kept = self.__dict__.setdefault("_transitions", {})
        tr = kept.get(device)
        if tr is None:
            widths = [int(w) for w in self.width.tolist()]
            delta, state_id, col_of_state, order = (a.to(device) for a in self.on_device)
            tr = kept[device] = Transitions(delta, state_id, col_of_state, widths, order, self.on_host)
        return tr

    @cached_property
    def successors(self):
        """``(ptr, states)``: every automaton state's distinct successor states, as a CSR (int64, host): those of
        state ``s`` are ``states[ptr[s] .. ptr[s + 1]]``, ascending."""
        K = self.delta.size(0)
        keys = torch.unique(torch.arange(K)[:, None] * K + self.delta)             # (state, successor), ascending
        ptr = torch.zeros(K + 1, dtype = torch.long)
        ptr[1:] = torch.cumsum(torch.bincount(keys // K, minlength = K), dim = 0)
        return ptr, keys % K


def next_columns(delta: torch.Tensor, state_id: torch.Tensor, col_of_state: torch.Tensor, t: int,
                 w: int) -> torch.Tensor:
    """[w, C]: the column at boundary ``t + 1`` reached from each of the ``w`` columns at ``t`` by a token of each
    class -- ``col_of_state[t + 1][delta[state_id[t, k], c]]`` --, ``-1`` where that successor is inactive there
    (pruned or dead). The tables on one device, of one integer type."""
    return col_of_state[t + 1][delta[state_id[t, :w]]]


@dataclass(frozen = True)
class Transitions:
    """
    A layout's transitions on one device (:meth:`BoundaryLayout.transitions`): :meth:`at` is a boundary's table
    (:meth:`BoundaryLayout.next_col_at`) -- what the program's transition tables are built from, one boundary at a
    time.

    :ivar delta, state_id, col_of_state, order: the layout's :attr:`~BoundaryLayout.on_device`: of its live states, by their numbers, and one more that stands for all others (``K`` in all).
        Every boundary's columns are those of its states in ``order``
    :ivar width: the boundaries' columns (Python ints)
    :ivar host: ``(delta, state_id, col_of_state)`` as arrays, for a small automaton (its tables are then built on the host,
        :mod:`~..kernels.transitions.host`), else None
    """

    delta: torch.Tensor
    state_id: torch.Tensor
    col_of_state: torch.Tensor
    width: list
    order: torch.Tensor
    host: Optional[tuple] = None

    @property
    def n(self) -> int:
        return len(self.width) - 1

    @property
    def K(self) -> int:
        return self.delta.size(0)

    @property
    def C(self) -> int:
        return self.delta.size(1)

    @property
    def W(self) -> int:
        return self.state_id.size(1)

    @property
    def device(self):
        return self.delta.device

    def at(self, t: int) -> torch.Tensor:
        """[width[t], C]: boundary ``t``'s table (see :func:`next_columns`)."""
        return next_columns(self.delta, self.state_id, self.col_of_state, t, self.width[t])


_CACHE: "OrderedDict[tuple, Tuple[weakref.ref, BoundaryLayout]]" = OrderedDict()
_CACHE_SIZE = 64


def build_layout(automaton: DFA, n: int, device = None, report = None, anywhere: bool = False) -> Optional[BoundaryLayout]:
    """
    The :class:`BoundaryLayout` of ``automaton`` over ``n`` positions (kept for the automaton object and ``n``; on the
    host).

    :param automaton: a complete DFA (what the ``automaton`` capability returns)
    :type automaton: DFA

    :param n: number of positions (the PC's number of variables)
    :type n: int

    :param device: where the sweeps over the automaton run (None: the host) -- the same layout either way
    :param report: None, or the compilation's progress (:class:`~...compiler.Progress`), told of the sweeps
    :param anywhere: of the strings from any state on (:attr:`BoundaryLayout.anywhere`); None for an automaton too large for that (:data:`ANYWHERE`)
    """
    if not isinstance(automaton, DFA):
        raise TypeError(f"Expected a DFA, got {type(automaton).__name__}.")
    if n < 0:
        raise ValueError(f"`n` must be non-negative, got {n}.")
    key = (id(automaton), int(n), anywhere)
    kept = _CACHE.get(key)
    if kept is not None and kept[0]() is automaton:                       # (an id is only unique among live objects)
        _CACHE.move_to_end(key)
        return kept[1]
    layout = _build(automaton, int(n), device, report) if not anywhere else _build_on_host(automaton, int(n), torch.device("cpu" if device is None else device), report, ANYWHERE, HOST_STEPS, True)

    def forget(ref):                                                      # (a dead automaton's layout: freed with it)
        kept = _CACHE.get(key)
        if kept is not None and kept[0] is ref:
            del _CACHE[key]

    _CACHE[key] = (weakref.ref(automaton, forget), layout)
    _CACHE.move_to_end(key)
    if len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last = False)
    return layout


_ONE, _ALL = np.uint64(1), ~np.uint64(0)


@njit(cache = True)
def _or_a_later(bits, x, i, last):
    """``bits[x] |= bits[i] << 1``, rows of 64-bit words the lowest first, the last one's cut to ``last``; whether that made any bit new."""
    fresh, carry = False, np.uint64(0)
    for w in range(bits.shape[1]):
        v = bits[i, w]
        up = v << _ONE | carry
        carry = v >> np.uint64(63)
        if w == bits.shape[1] - 1:
            up &= last
        if up & ~bits[x, w]:
            bits[x, w] |= up
            fresh = True
    return fresh


@njit(cache = True)
def _or_an_earlier(bits, x, i):
    """``bits[x] |= bits[i] >> 1``, likewise."""
    fresh = False
    for w in range(bits.shape[1]):
        down = bits[i, w] >> _ONE
        if w + 1 < bits.shape[1]:
            down |= bits[i, w + 1] << np.uint64(63)
        if down & ~bits[x, w]:
            bits[x, w] |= down
            fresh = True
    return fresh


@njit(cache = True)
def _and_all_later(bits, i, last):
    """Every bit of a row from its lowest one on."""
    found = False
    for w in range(bits.shape[1]):
        v = bits[i, w]
        if found:
            bits[i, w] = _ALL
        elif v:
            bits[i, w] = ~((v & (~v + _ONE)) - _ONE)
            found = True
    bits[i, bits.shape[1] - 1] &= last


@njit(cache = True)
def _and_all_earlier(bits, i):
    """Every bit of a row up to its highest one."""
    found = False
    for w in range(bits.shape[1] - 1, -1, -1):
        v = bits[i, w]
        if found:
            v = _ALL
        elif v:
            for k in (1, 2, 4, 8, 16, 32):
                v |= v >> np.uint64(k)
            found = True
        bits[i, w] = v


@njit(cache = True)
def _columns_of(states, ptr, classes, to, accept, n, most, anywhere):
    """
    The layout of an automaton over ``n`` positions, from the part of it that ``n`` tokens lead to (``states``, ``ptr``, ``classes``, ``to``: :func:`~.....language.backend.dfa.reached_moves`; ``accept``
    [R], which of them accept): ``(width int64 [n + 1], live int32 [S], order int32 [S], first int64 [S + 2], kinds int32, dst int32, place int32 [n + 1, S + 1], column int32 [n + 1, W])``.

    ``live``: the ``S`` LIVE states, those with a column at some boundary, by state id; ``order``: their numbers there, in the order of the columns. The rest is by those numbers: every one's moves to live
    ones by class in order, from ``first`` on (the ``kinds`` of the classes, and where to), its column at a boundary (-1: none; at the end 0: all that is accepted is one column), and the live state of
    every column (``S``: a padded column's; it has no moves).

    The boundaries a string can be in a state at are the bits of a row, all found together: a move hands them on, one boundary later, and so again where that is new to the state it leads to. States
    taken as the search found them, most have all of theirs when their turn comes; one that a token leaves as it is has every later one at once. Backward likewise, those from which the rest of the tokens
    can be accepted. Every width is -1 where that, and a look at every state at every boundary, would take more than ``most`` steps. ``anywhere``: a string begins at any state, not the first alone.
    """
    R, words, last = states.size, (n + 64) // 64, _ALL >> np.uint64(63 - n % 64)
    most -= (n + 1) * R
    if most < 0:
        none = np.zeros(1, dtype = np.int32)
        return np.full(n + 1, -1, dtype = np.int64), none, none, np.zeros(1, dtype = np.int64), none, none, np.zeros((n + 1, 1), dtype = np.int32), np.zeros((n + 1, 1), dtype = np.int32)
    # every state's distinct next ones but itself, and the ones before it
    begin, stamp, total, loops = np.zeros(R + 1, dtype = np.int64), np.full(R, -1, dtype = np.int32), 0, np.zeros(R, dtype = np.bool_)
    succ, into = np.empty(to.size, dtype = np.int32), np.zeros(R + 1, dtype = np.int64)
    for i in range(R):
        for e in range(ptr[i], ptr[i + 1]):
            if stamp[to[e]] != i:
                stamp[to[e]] = i
                if to[e] == i:
                    loops[i] = True
                    continue
                succ[total] = to[e]
                into[to[e] + 1] += 1
                total += 1
        begin[i + 1] = total
    into, pred = np.cumsum(into), np.empty(total, dtype = np.int32)
    fill = into[:-1].copy()
    for i in range(R):
        for k in range(begin[i], begin[i + 1]):
            pred[fill[succ[k]]] = i
            fill[succ[k]] += 1
    # the boundaries a string can be in a state at, and those from which it can be accepted at the end
    reach, end, dirty = np.zeros((R, words), dtype = np.uint64), np.zeros((R, words), dtype = np.uint64), np.zeros(R, dtype = np.bool_)
    failed = (np.full(n + 1, -1, dtype = np.int64), stamp, stamp, begin, succ, succ, np.zeros((n + 1, 1), dtype = np.int32), np.zeros((n + 1, 1), dtype = np.int32))
    for i in range(R if anywhere else 1):
        reach[i, 0], dirty[i] = 1, True
    again = True
    while again:
        again = False
        for i in range(R):
            if not dirty[i]:
                continue
            dirty[i] = False
            if loops[i]:
                _and_all_later(reach, i, last)
            most -= begin[i + 1] - begin[i]
            for k in range(begin[i], begin[i + 1]):
                x = succ[k]
                if _or_a_later(reach, x, i, last) and not dirty[x]:
                    dirty[x] = True
                    again = again or x < i
        if most < 0:
            return failed
    for i in range(R):
        if accept[i]:
            end[i, n // 64], dirty[i], again = _ONE << np.uint64(n % 64), True, True
    while again:
        again = False
        for i in range(R - 1, -1, -1):
            if not dirty[i]:
                continue
            dirty[i] = False
            if loops[i]:
                _and_all_earlier(end, i)
            most -= into[i + 1] - into[i]
            for k in range(into[i], into[i + 1]):
                x = pred[k]
                if _or_an_earlier(end, x, i) and not dirty[x]:
                    dirty[x] = True
                    again = again or x > i
        if most < 0:
            return failed
    # the order of the columns: the fewest tokens to acceptance (the last boundary it can be accepted from), descending, then the state id
    by_id, count, left = np.argsort(states), np.zeros(n + 3, dtype = np.int64), np.full(R, n + 1, dtype = np.int64)
    for i in range(R):
        for t in range(n, -1, -1):
            if end[i, t // 64] >> np.uint64(t % 64) & _ONE:
                left[i] = n - t
                break
        count[n + 2 - left[i]] += 1                                     # (n + 1 - left, one further)
    count, order = np.cumsum(count), np.empty(R, dtype = np.int32)
    for k in range(R):
        order[count[n + 1 - left[by_id[k]]]] = by_id[k]
        count[n + 1 - left[by_id[k]]] += 1
    # the live states, and the columns
    width, number, S = np.zeros(n + 1, dtype = np.int64), np.full(R, -1, dtype = np.int32), 0
    for k in range(R):
        i, live = by_id[k], False
        for w in range(words):
            end[i, w] &= reach[i, w]
            live = live or end[i, w] != 0
        if live:
            number[i] = S
            S += 1
            for t in range(n + 1):
                width[t] += np.int64(end[i, t // 64] >> np.uint64(t % 64) & _ONE)
    W, some = max(width.max(), 1), order[number[order] >= 0]
    ids, column, place = np.empty(S, dtype = np.int32), np.full((n + 1, W), S, dtype = np.int32), np.full((n + 1, S + 1), -1, dtype = np.int32)
    for i in some:
        ids[number[i]] = states[i]
    for t in range(n + 1):
        w, bit, q = t // 64, np.uint64(t % 64), 0
        for i in some:
            if end[i, w] >> bit & _ONE:
                column[t, q], place[t, number[i]] = number[i], 0 if t == n else q
                q += 1
    first, num = np.zeros(S + 2, dtype = np.int64), 0
    kinds, dst = np.empty(to.size, dtype = np.int32), np.empty(to.size, dtype = np.int32)
    for k in range(R):
        i = by_id[k]
        if number[i] >= 0:
            for e in range(ptr[i], ptr[i + 1]):
                if number[to[e]] >= 0:
                    kinds[num], dst[num] = classes[e], number[to[e]]
                    num += 1
            first[number[i] + 1] = num
    first[S + 1] = num
    return width, ids, number[some], first, kinds[:num].copy(), dst[:num].copy(), place, column


@njit(cache = True)
def _places_of(state_id, K):
    """``col_of_state`` (:class:`BoundaryLayout`)."""
    out = np.full((state_id.shape[0], K), -1, dtype = np.int64)
    for t in range(state_id.shape[0]):
        for q in range(state_id.shape[1]):
            if state_id[t, q] >= 0:
                out[t, state_id[t, q]] = q
    return out




@njit(cache = True)
def _table_of(first, kinds, dst, C):
    """int64 [S + 1, C]: the live states' next ones by class, ``S`` where that is no live one (the last state's all are)."""
    S = first.size - 2
    out = np.full((S + 1, C), S, dtype = np.int64)
    for q in range(S):
        for e in range(first[q], first[q + 1]):
            out[q, kinds[e]] = dst[e]
    return out


def _tables_of(layout: BoundaryLayout) -> tuple:
    """:attr:`BoundaryLayout.on_device` of the live states' moves on the host."""
    dev, S, n = layout.device, layout.live.size, layout.n
    first, kinds, dst, place, column = (a.to(dev) for a in layout.moves)
    state = torch.repeat_interleave(torch.arange(S + 1, device = dev), torch.diff(first), output_size = kinds.numel())
    delta = torch.full((S + 1, layout.num_classes), S, dtype = torch.int32, device = dev)
    delta.view(-1)[state * layout.num_classes + kinds] = dst
    return delta, *_columns_on(place, column, int(layout.width[n])), _order_on(layout.order, dev)


def _columns_on(place: torch.Tensor, column: torch.Tensor, last: int) -> tuple:
    """``(state_id, col_of_state)`` of the live states' columns (:func:`_columns_of`), whose accepted strings are one column at the end: there every state has its own, ``last`` in all."""
    S, dev = place.size(1) - 1, place.device
    places = place.clone()
    places[-1] = -1
    places[-1, column[-1, :last].long()] = torch.arange(last, dtype = torch.int32, device = dev)
    return torch.where(column == S, -1, column), places


def _order_on(order: np.ndarray, dev) -> torch.Tensor:
    return torch.from_numpy(np.append(order, order.size).astype(np.int32)).to(dev)


#: an automaton of at most so many table entries (its live states' alone) has the passes' tables made on the host, as its layout is (a few array operations a boundary on the device are milliseconds, the
#: same sweeps in compiled loops microseconds)
HOST_ENTRIES = 1 << 16
#: The most moves of an automaton to come that a layout is made of on the host, and the most steps of its sweeps, from a state to a next one, a state's columns at every boundary among them: of more, on
#: the device. A move takes the host some 9 ns, a step 2. MEASURED, JSON schemas over Qwen3's vocabulary, n 64: 750 states 0.45 ms, 9.4 thousand 4.3, 44 thousand (2.7 million moves) 35
HOST_READS, HOST_STEPS = 1 << 22, 1 << 24
#: The most moves of the live states, and the most of these times boundaries, whose columns the host keeps. A table that is there is read there, to twice as many moves and to so many steps: it need not go to the
#: device, gigabytes of the largest ones. MEASURED, the moves read and the columns made there, or all of it on the device, ms: 187 thousand states that 64 tokens lead to 183 + 156, 545; 289 thousand 435 + 303, 784; 503
#: thousand, 128 tokens, 792 + 655, 917
MOVES, PLACES, TABLE_STEPS = 1 << 25, 1 << 27, 1 << 28
#: The entries of a table that the device looks through at once
TABLE = 1 << 24
#: The most moves of an automaton whose strings may begin at any state: all of its states are looked at, not those alone that ``n`` tokens lead to from one
ANYWHERE = 1 << 22


def _build(dfa: DFA, n: int, device = None, report = None) -> BoundaryLayout:
    dev = torch.device("cpu") if device is None else torch.device(device)
    limits = (1 << 59, 1 << 59) if dev.type == "cpu" else (2 * MOVES, TABLE_STEPS) if isinstance(dfa._table, torch.Tensor) else (HOST_READS, HOST_STEPS)
    layout = _build_on_host(dfa, n, dev, report, *limits)
    return _build_on_device(dfa, n, dev, report) if layout is None else layout


def _build_on_host(dfa: DFA, n: int, dev: torch.device, report, reads: int, steps: int, anywhere: bool = False) -> Optional[BoundaryLayout]:
    """The layout, of the states alone that the initial one leads to in ``n`` tokens (``anywhere``: in any number, a string beginning at each); nothing on the device until it is read there. None if it takes more
    than so many ``reads`` or ``steps``."""
    if report is not None:
        report.stage("layout: reachable states", 1)
    reached = dfa._reached(dfa.num_states if anywhere else n, reads)
    if report is not None:
        report.advance()
    if reached is None:
        return None
    if report is not None:
        report.stage("layout: columns", 1)
    states, ptr, classes, to = reached
    width, live, order, *moves = _columns_of(states, ptr, classes, to, dfa._accept.numpy()[states], n, steps, anywhere)
    if width[0] < 0:
        return None
    if report is not None:
        report.advance()
    return _layout(dfa, n, dev, torch.from_numpy(width), moves[-1].shape[1], live, order, moves = tuple(torch.from_numpy(a) for a in moves), anywhere = anywhere)


def _layout(dfa: DFA, n: int, dev, width: torch.Tensor, W: int, live: np.ndarray, order: np.ndarray, **kept) -> BoundaryLayout:
    return BoundaryLayout(n = n, token_class = dfa._token_class, width = width, table = dfa._table, satisfiable = bool(width[0] > 0), num_states = dfa.num_states, num_classes = dfa.num_classes,
                          max_width = W, device = dev, live = live, order = order, **kept)


def _sweep(first: torch.Tensor, step, n: int, report, stage: str) -> torch.Tensor:
    """bool [n + 1, K]: ``first``, then ``step`` of the row before, ``n`` times -- to a FIXED POINT: a row equal to
    the one before stays (the step is a function of the row), so the rest are copies. Decoding at a length well past
    the shortest accepted string, the sweeps settle after a few dozen boundaries of a thousand."""
    out = torch.empty(n + 1, first.numel(), dtype = torch.bool, device = first.device)
    out[0] = first
    if report is not None:
        report.stage(stage, n)
    for t in range(n):
        out[t + 1] = step(out[t])
        if torch.equal(out[t + 1], out[t]):
            out[t + 2:] = out[t + 1]
            if report is not None:
                report.advance(n - t)
            break
        if report is not None:
            report.advance()
    return out


def _rows(table: torch.Tensor, states: Optional[torch.Tensor], dev):
    """``(first, rows)``: some rows of a table on the host after another, on ``dev`` in int32: the ``states``' (on the host; None: all), the ``first`` of them told."""
    some = max(1, TABLE // table.size(1))
    for at in range(0, table.size(0) if states is None else states.numel(), some):
        yield at, (table[at:at + some] if states is None else table[states[at:at + some]]).to(torch.int32).to(dev)


def _pairs_of(table: torch.Tensor, dev) -> tuple:
    """``(state, succ)``, int64 on ``dev``: the pairs of states a table's moves join, each once."""
    state, succ = [], []
    for at, rows in _rows(table, None, dev):
        rows = rows.sort(dim = 1).values
        new = torch.ones_like(rows, dtype = torch.bool)
        new[:, 1:] = rows[:, 1:] != rows[:, :-1]
        state.append(new.nonzero()[:, 0] + at)
        succ.append(rows[new].long())
    return torch.cat(state), torch.cat(succ)


def _build_on_device(dfa: DFA, n: int, dev: torch.device, report = None) -> BoundaryLayout:
    """:func:`_build`, on the device: by the pairs of states that the automaton joins, then the moves between the live ones, and never all of its table there."""
    K, C, table = dfa.num_states, dfa.num_classes, dfa._table
    given = isinstance(table, torch.Tensor)
    accept = dfa._accept.to(dev)
    # the sweeps walk the pairs of states the automaton joins, each once: a state's classes lead to some ten states
    state, succ = _pairs_of(table, dev) if given else table.pairs_on(dev)

    def forward(row):                                                       # the successors of a set of states
        nxt = torch.zeros(K, dtype = torch.bool, device = dev)
        nxt[succ[row[state]]] = True
        return nxt

    def backward(row):                                                      # the states with a successor in a set
        nxt = torch.zeros(K, dtype = torch.bool, device = dev)
        nxt[state[row[succ]]] = True
        return nxt

    initial = torch.zeros(K, dtype = torch.bool, device = dev)
    initial[dfa.initial] = True
    # reachable from the initial state in exactly t tokens ...
    active = _sweep(initial, forward, n, report, "layout: reachable states")
    # ... and able to reach acceptance in exactly n - t more tokens
    accept_in = _sweep(accept, backward, n, report, "layout: accepting states")
    del state, succ, forward, backward
    for t in range(n + 1):
        active[t] &= accept_in[n - t]                                       # [n + 1, K]
    if report is not None:
        report.stage("layout: columns", 1)
    live = active.any(dim = 0).nonzero()[:, 0]                              # (from here on by the live states' numbers)
    S = live.numel()
    active, to_accept = active[:, live], accept_in[:, live].to(torch.uint8).argmax(dim = 0) if S else live
    # the column order: the fewest tokens to acceptance, descending, then the state id
    order = torch.argsort((n - to_accept) * S + torch.arange(S, device = dev))
    width = active.sum(dim = 1).cpu()
    W = max(int(width.max()), 1)
    in_order = active[:, order]
    cols = torch.cumsum(in_order, dim = 1, dtype = torch.int32) - 1         # a state's column, were it active
    rows, at = torch.nonzero(in_order, as_tuple = True)
    column = torch.full((n + 1, W), S, dtype = torch.int32, device = dev)
    column[rows, cols[rows, at].long()] = order[at].to(torch.int32)
    place = torch.full((n + 1, S + 1), -1, dtype = torch.int32, device = dev)
    place[rows, order[at]] = cols[rows, at]
    place[-1].clamp_(max = 0)                                               # (at the end all that is accepted is one column)
    del active, accept_in, in_order, cols, rows, at
    number = torch.full((K,), S, dtype = torch.int32, device = dev)
    number[live] = torch.arange(S, dtype = torch.int32, device = dev)
    live = live.cpu()
    if given:                                                               # the live states' next ones by class, then their moves
        delta = torch.full((S + 1, C), S, dtype = torch.int32, device = dev)
        for first, some in _rows(table, live, dev):
            delta[first:first + some.size(0)] = number[some.long()]
        count = (delta < S).sum(dim = 1)
        moves = (torch.cat(a) for a in zip(*(_moves_in(some, S) for some in delta.split(max(1, TABLE // C))))) if int(count.sum()) <= MOVES else None
    else:
        state, kinds, dst = table.moves_on(dev, number < S)
        count, moves = torch.bincount(number[state], minlength = S + 1), (kinds, number[dst])
        delta = None
    first = torch.nn.functional.pad(count.cumsum(0), (1, 0))
    if report is not None:
        report.advance()
    live, order = live.numpy().astype(np.int32), order.cpu().numpy().astype(np.int32)
    if int(first[-1]) <= MOVES and (n + 1) * (S + 1) <= PLACES:
        return _layout(dfa, n, dev, width, W, live, order, moves = tuple(a.cpu() for a in (first, *moves, place, column)))
    if delta is None:
        delta = torch.full((S + 1, C), S, dtype = torch.int32, device = dev)
        delta.view(-1)[number[state].long() * C + moves[0]] = moves[1]
    return _layout(dfa, n, dev, width, W, live, order, made = (delta, *_columns_on(place, column, int(width[n])), _order_on(order, dev)))


def _moves_in(delta: torch.Tensor, S: int) -> tuple:
    """``(class, next state)``, int32, of every move of some live states to a live one, by state, then class."""
    q, c = (delta < S).nonzero(as_tuple = True)
    return c.to(torch.int32), delta[q, c]

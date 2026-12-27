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
    :ivar moves: None, or the live states' moves and their columns, on the host (:func:`_columns_of`'s), of a layout built there (:func:`_build_on_host`)

    Boundary 0 holds only the initial state (column 0), and every active state at boundary ``n`` is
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
    made: object                                      # `on_device`, or what makes it
    moves: Optional[tuple] = None

    @cached_property
    def on_device(self) -> tuple:
        """``(device, delta, state_id, col_of_state, order)``: the layout as the passes over the circuit's layers read it, on :attr:`device`, made when first read (sessions
        whose kernels answer everything never do); ``order`` the automaton's states in the order of the columns."""
        return self.made(self) if callable(self.made) else self.made

    @cached_property
    def delta(self) -> torch.Tensor:
        return self.table if isinstance(self.table, torch.Tensor) else self.table.dense()

    @cached_property
    def state_id(self) -> torch.Tensor:
        return self.on_device[2].cpu()

    @cached_property
    def col_of_state(self) -> torch.Tensor:
        return self.on_device[3].cpu() if self.moves is None else torch.from_numpy(_places_of(self.state_id.numpy(), self.num_states))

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
        """``(delta, state_id, col_of_state)`` as arrays, for a small automaton (:data:`HOST_ENTRIES`) whose layout was built on the host, else None: the passes' tables are then made there too
        (:mod:`~..kernels.transitions.host`)."""
        if self.moves is None or self.num_states * self.num_classes > HOST_ENTRIES:
            return None
        return self.delta.numpy(), self.state_id.numpy(), self.col_of_state.numpy()

    def transitions(self, device) -> "Transitions":
        """The layout's transitions on ``device`` (:class:`Transitions`)."""
        device = torch.device(device)
        kept = self.__dict__.setdefault("_transitions", {})
        tr = kept.get(device)
        if tr is None:
            widths = [int(w) for w in self.width.tolist()]
            dev, delta, state_id, col_of_state, order = self.on_device
            host = self.on_host
            if dev == device:
                tr = Transitions(delta, state_id, col_of_state, widths, order, host)
            else:
                tr = Transitions(delta.to(device), state_id.to(device), col_of_state.to(device), widths, order.to(device), host)
            kept[device] = tr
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

    :ivar delta, state_id, col_of_state: the layout's, on the device
    :ivar width: the boundaries' columns (Python ints)
    :ivar order: int64 [K] the states in the order of the columns: every boundary's columns are those of its states in this order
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


def build_layout(automaton: DFA, n: int, device = None, report = None) -> BoundaryLayout:
    """
    The :class:`BoundaryLayout` of ``automaton`` over ``n`` positions (kept for the automaton object and ``n``; on the
    host).

    :param automaton: a complete DFA (what the ``automaton`` capability returns)
    :type automaton: DFA

    :param n: number of positions (the PC's number of variables)
    :type n: int

    :param device: where the sweeps over the automaton run (None: the host) -- the same layout either way
    :param report: None, or the compilation's progress (:class:`~...compiler.Progress`), told of the sweeps
    """
    if not isinstance(automaton, DFA):
        raise TypeError(f"Expected a DFA, got {type(automaton).__name__}.")
    if n < 0:
        raise ValueError(f"`n` must be non-negative, got {n}.")
    key = (id(automaton), int(n))
    kept = _CACHE.get(key)
    if kept is not None and kept[0]() is automaton:                       # (an id is only unique among live objects)
        _CACHE.move_to_end(key)
        return kept[1]
    layout = _build(automaton, int(n), device, report)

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
def _columns_of(states, ptr, classes, to, accept, n, most):
    """
    The layout of an automaton over ``n`` positions, from the part of it that ``n`` tokens lead to (``states``, ``ptr``, ``classes``, ``to``: :func:`~.....language.backend.dfa.reached_moves`; ``accept``
    [R], which of them accept): ``(width int64 [n + 1], state_id int64 [n + 1, W], order int32 [R], first int64 [S + 2], kinds int32, dst int32, place int32 [n + 1, S + 1], column int32 [n + 1, W])``.

    ``order``: the reached states (their numbers) in the order of the columns. The rest is of the ``S`` LIVE states, those with a column at some boundary, numbered by state id: every one's moves to live
    ones by class in order, from ``first`` on (the ``kinds`` of the classes, and where to), its column at a boundary (-1: none; at the end 0: all that is accepted is one column), and the live state of
    every column (``S``: a padded column's; it has no moves).

    The boundaries a string can be in a state at are the bits of a row, all found together: a move hands them on, one boundary later, and so again where that is new to the state it leads to. States
    taken as the search found them, most have all of theirs when their turn comes; one that a token leaves as it is has every later one at once. Backward likewise, those from which the rest of the tokens
    can be accepted. Every width is -1 where that, and a look at every state at every boundary, would take more than ``most`` steps.
    """
    R, words, last = states.size, (n + 64) // 64, _ALL >> np.uint64(63 - n % 64)
    most -= (n + 1) * R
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
    failed = (np.full(n + 1, -1, dtype = np.int64), np.zeros((n + 1, 1), dtype = np.int64), stamp, begin, succ, succ, np.zeros((n + 1, 1), dtype = np.int32), np.zeros((n + 1, 1), dtype = np.int32))
    reach[0, 0], dirty[0], again = 1, True, True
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
    state_id, column, place = np.full((n + 1, W), -1, dtype = np.int64), np.full((n + 1, W), S, dtype = np.int32), np.full((n + 1, S + 1), -1, dtype = np.int32)
    for t in range(n + 1):
        w, bit, q = t // 64, np.uint64(t % 64), 0
        for i in some:
            if end[i, w] >> bit & _ONE:
                state_id[t, q], column[t, q], place[t, number[i]] = states[i], number[i], 0 if t == n else q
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
    return width, state_id, order, first, kinds[:num].copy(), dst[:num].copy(), place, column


@njit(cache = True)
def _places_of(state_id, K):
    """``col_of_state`` (:class:`BoundaryLayout`)."""
    out = np.full((state_id.shape[0], K), -1, dtype = np.int64)
    for t in range(state_id.shape[0]):
        for q in range(state_id.shape[1]):
            if state_id[t, q] >= 0:
                out[t, state_id[t, q]] = q
    return out


#: an automaton of at most so many table entries has the passes' tables made on the host, as its layout is (a few array operations a boundary on the device are milliseconds, the same sweeps in
#: compiled loops microseconds)
HOST_ENTRIES = 1 << 19
#: The most moves of an automaton's (or eight times as many entries of its table) that a layout is made of on the host, and the most steps of its sweeps, from a state to a next one, a state's columns at
#: every boundary among them: of more, on the device. A move takes the host some 9 ns, a step 2, an entry of a table 1 (the device has all of the table first, written there or copied, gigabytes of the
#: largest ones, and waits twice a boundary). MEASURED, JSON schemas over Qwen3's vocabulary, n 64: 750 states 0.45 ms, 9.4 thousand 4.3, 44 thousand (2.7 million moves) 35
HOST_READS, HOST_STEPS = 1 << 22, 1 << 24


def _build(dfa: DFA, n: int, device = None, report = None) -> BoundaryLayout:
    dev = torch.device("cpu") if device is None else torch.device(device)
    layout = _build_on_host(dfa, n, dev, report, *((HOST_READS, HOST_STEPS) if dev.type != "cpu" else (1 << 59, 1 << 59)))
    return _build_on_device(dfa, n, dev, report) if layout is None else layout


def _build_on_host(dfa: DFA, n: int, dev: torch.device, report, reads: int, steps: int) -> Optional[BoundaryLayout]:
    """The layout, of the states alone that the initial one leads to in ``n`` tokens; nothing on the device until it is read there. None if it takes more than so many ``reads`` or ``steps``."""
    if report is not None:
        report.stage("layout: reachable states", 1)
    reached = dfa._reached(n, reads)
    if report is not None:
        report.advance()
    if reached is None:
        return None
    if report is not None:
        report.stage("layout: columns", 1)
    states, ptr, classes, to = reached
    width, state_id, order, *moves = _columns_of(states, ptr, classes, to, dfa._accept.numpy()[states], n, steps)
    if width[0] < 0:
        return None
    of = weakref.ref(dfa)

    def on_device(layout) -> tuple:
        dfa, K = of(), layout.num_states
        table = dfa._tables_on(dev)[1] if dfa is not None else layout.table.to(dev, torch.int32) if isinstance(layout.table, torch.Tensor) else layout.table.on_device(dev)
        if table.numel() <= HOST_ENTRIES:                               # (a small one as the tables made on the host are: int64; a large one is one copy, the kernels')
            table = table.long()
        sid = layout.state_id.to(dev)
        place = torch.full((n + 1, K + 1), -1, dtype = torch.long, device = dev)       # (the last: the padded columns')
        place.scatter_(1, torch.where(sid >= 0, sid, K), torch.arange(sid.size(1), device = dev).expand_as(sid))
        every = np.ones(K, dtype = bool)                                # (the states no string is in come after the others)
        every[states] = False
        return dev, table, sid, place[:, :K].contiguous(), torch.from_numpy(np.concatenate([states[order], np.nonzero(every)[0]])).to(dev)
    layout = BoundaryLayout(n = n, token_class = dfa._token_class, width = torch.from_numpy(width), table = dfa._table, satisfiable = bool(width[0] > 0), num_states = dfa.num_states,
                            num_classes = dfa.num_classes, max_width = state_id.shape[1], device = dev, made = on_device, moves = tuple(torch.from_numpy(a) for a in moves))
    layout.__dict__["state_id"] = torch.from_numpy(state_id)
    if report is not None:
        report.advance()
    return layout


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


def _build_on_device(dfa: DFA, n: int, dev: torch.device, report = None) -> BoundaryLayout:
    """:func:`_build`, on the device."""
    K = dfa.num_states
    _, delta, accept = dfa._tables_on(dev)                                  # [K, C], [K]
    accept = accept.bool()
    # the sweeps walk the pairs of states the automaton joins, each once (a state's classes lead to some ten states), but those into a state that never
    # accepts and never leaves itself: most of its [K, C] table, and nothing can be accepted through them. At every boundary: it is most of a long layout's cost
    if isinstance(dfa._table, torch.Tensor):
        dead = (delta == torch.arange(K, device = dev)[:, None]).all(dim = 1) & ~accept
        state, cls = torch.nonzero(~dead[delta], as_tuple = True)
        keys = torch.unique(state * K + delta[state, cls])
        state, succ = torch.div(keys, K, rounding_mode = "floor"), torch.remainder(keys, K)
    else:
        state, succ = dfa._table.pairs_on(dev)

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
    reach = _sweep(initial, forward, n, report, "layout: reachable states")
    # ... and able to reach acceptance in exactly n - t more tokens
    accept_in = _sweep(accept, backward, n, report, "layout: accepting states")
    active = reach & accept_in.flip(0)                                      # [n+1, K]
    # the column order: the fewest tokens to acceptance (within n), descending, then the state id
    to_accept = torch.where(accept_in.any(dim = 0), accept_in.to(torch.uint8).argmax(dim = 0), n + 1)
    order = torch.argsort((n + 1 - to_accept) * K + torch.arange(K, device = dev))     # the states in that order

    if report is not None:
        report.stage("layout: columns", 1)
    width = active.sum(dim = 1)
    W = max(int(width.max()), 1)
    in_order = active[:, order]
    cols = torch.cumsum(in_order, dim = 1) - 1                              # a state's column, were it active
    rows, at = torch.nonzero(in_order, as_tuple = True)
    state_id = torch.full((n + 1, W), -1, dtype = torch.long, device = dev)
    state_id[rows, cols[rows, at]] = order[at]
    col_of_state = torch.full((n + 1, K), -1, dtype = torch.long, device = dev)
    col_of_state[rows, order[at]] = cols[rows, at]
    # (the automaton's tables are not copied: nothing writes them)
    width = width.cpu()
    layout = BoundaryLayout(n = n, token_class = dfa._token_class, width = width, table = dfa._table, satisfiable = bool(width[0] > 0), num_states = K, num_classes = delta.size(1), max_width = W,
                            device = dev, made = (dev, delta, state_id, col_of_state, order))
    if report is not None:
        report.advance()
    return layout

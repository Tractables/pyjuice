"""
An automaton as the kernels of a decoder's session step along it (:mod:`.prefix`, :mod:`.wide`, :mod:`.regions`, :mod:`.chain`), made on the host in compiled loops: what a new constraint costs before
its first answer.

Only the states count that a string can be in and still be accepted (:func:`live_moves`). A state leads to another by a SET of classes, and the same few sets come again and again -- a string of one more
character is one by the same tokens wherever it stands --, so a move's mass is summed once a set (:func:`sets_of`). The classes that lead on alike from EVERY state are a SIGN (:func:`signs_of`): what is
observed, or scored, counts by its sign alone.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from numba import njit

#: The most moves of an automaton's live states (the pairs of a state and a class that leads on), and the most states times boundaries whose columns the host keeps
MOVES, PLACES = 1 << 25, 1 << 27
#: The entries of the automaton's table (a state's next one by class) that are looked through at once for its moves, where the device has it
TABLE = 1 << 24


def most_columns(layout) -> int:
    """The most columns of a boundary before a variable: those at the end, all accepted, are one."""
    return int(layout.width[:layout.n].max())


def live_moves(layout, device) -> Optional[tuple]:
    """
    The automaton of the states that a string can be in and still be accepted, at any boundary, on the host: ``(first int64
    [states + 2], classes int32 [moves], to int32 [moves], place int32 [n + 1, states + 1], states int32 [n + 1, W])`` -- every
    state's moves to such states, by class in order, from ``first`` on; its column at a boundary (-1: none; at the end 0: all that
    is accepted is one column); every column's state --, the last state the dead one, which has no moves; or None: more than
    :data:`MOVES` or :data:`PLACES`. A layout made on the host has them (:func:`~..compiled.layout._columns_of`; of a state that only
    a whole string ends in, no moves); of one made on the device they are read off the tables there, some states at a time (few of a
    large automaton's classes lead anywhere from a state: the host never has the whole table). They are the layout's: not to be written.
    """
    if layout.moves is not None:
        return None if layout.moves[3].numel() > PLACES or int(layout.moves[0][-1]) > MOVES else layout.moves
    tr = layout.transitions(device)
    at = (tr.col_of_state >= 0).any(dim = 0).nonzero()[:, 0]
    S = at.numel()
    if (layout.n + 1) * (S + 1) > PLACES:
        return None
    number = torch.full((tr.K + 1,), S, dtype = torch.int32, device = device)         # (the last: a padded column's)
    number[at] = torch.arange(S, dtype = torch.int32, device = device)
    count, classes, to, total = [], [], [], 0
    for some in at.split(max(1, TABLE // tr.C)):
        nxt = number[tr.delta[some].long()]
        q, c = (nxt < S).nonzero(as_tuple = True)
        total += q.numel()
        if total > MOVES:
            return None
        count.append(torch.bincount(q, minlength = some.numel()))
        classes.append(c.to(torch.int32))
        to.append(nxt[q, c])
    first = torch.nn.functional.pad(torch.cat(count).cumsum(0), (1, 1), value = 0)
    first[-1] = total
    place = torch.nn.functional.pad(tr.col_of_state[:, at].to(torch.int32), (0, 1), value = -1)
    place[-1].clamp_(max = 0)
    return first.cpu(), torch.cat(classes).cpu(), torch.cat(to).cpu(), place.cpu(), number[tr.state_id.long()].cpu()


# -------------------------------------------------------------------------------------------------
# Classes that lead on alike, and those that lead from a state to a state
# -------------------------------------------------------------------------------------------------

@njit(cache = True)
def _mixed(x):
    """64 bits that look random, a number's own (splitmix64's)."""
    z = np.uint64(x) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(cache = True)
def numbered(sums):
    """``(number int32 [len(sums)], first int32 [numbers])``: equal ones' number is one, by where each comes first."""
    bits = 4
    while (1 << bits) < 2 * sums.size:
        bits += 1
    slots, last = np.full(1 << bits, -1, dtype = np.int32), (1 << bits) - 1
    number, first, count = np.empty(sums.size, dtype = np.int32), np.empty(sums.size, dtype = np.int32), 0
    for i in range(sums.size):
        at = np.int64(_mixed(sums[i]) >> np.uint64(64 - bits))
        while slots[at] >= 0 and sums[first[slots[at]]] != sums[i]:
            at = (at + 1) & last
        if slots[at] < 0:
            slots[at], first[count] = count, i
            count += 1
        number[i] = slots[at]
    return number, first[:count].copy()


@njit(cache = True)
def signs_of(first, kinds, to, C, most):
    """
    The classes by where they lead (the automaton of :func:`live_moves`): ``(sign int32 [C], one int32 [signs], after int32 [signs, states], same)`` -- a class's sign, the first class of each, every
    state's next one by a sign (the last state: nowhere) --, ``same`` whether the classes of a sign do lead on alike: a sum of 64 bits a move told them apart, which this looks at one by one. (More than
    ``most`` signs times states: no ``after``, and not ``same``.)
    """
    S = first.size - 1
    sums, count = np.zeros(C, dtype = np.uint64), np.zeros(C, dtype = np.int64)
    for q in range(S):
        for e in range(first[q], first[q + 1]):
            sums[kinds[e]] += _mixed(np.int64(q) * S + to[e])
            count[kinds[e]] += 1
    sign, one = numbered(sums)
    if one.size * S > most:
        return sign, one, np.zeros((0, 0), dtype = np.int32), False
    after, same = np.full((one.size, S), S - 1, dtype = np.int32), True
    for c in range(C):
        same = same and count[c] == count[one[sign[c]]]
    for q in range(S):
        for e in range(first[q], first[q + 1]):
            if one[sign[kinds[e]]] == kinds[e]:
                after[sign[kinds[e]], q] = to[e]
        for e in range(first[q], first[q + 1]):
            same = same and after[sign[kinds[e]], q] == to[e]
    return sign, one, after, same


@njit(cache = True)
def sets_of(first, kinds, to):
    """
    The STEPS of every state, one to each of its distinct next states, and the distinct sets of classes that take them: ``(ptr int64 [states + 1], nxt int32 [steps], number int32 [steps], begin int64
    [sets + 1], members int32, same)`` -- a state's steps from ``ptr`` on, where they lead, their sets; a set's classes, in order, from ``begin`` on --, ``same`` as :func:`signs_of` has it.
    """
    S, total = first.size - 1, 0
    ptr, at, step = np.zeros(S + 1, dtype = np.int64), np.full(S, -1, dtype = np.int64), np.empty(to.size, dtype = np.int64)
    for q in range(S):
        for e in range(first[q], first[q + 1]):
            s = to[e]
            if at[s] < ptr[q]:                                          # (a state before's, or none)
                at[s] = total
                total += 1
            step[e] = at[s]
        ptr[q + 1] = total
    nxt, sums, count = np.empty(total, dtype = np.int32), np.zeros(total, dtype = np.uint64), np.zeros(total, dtype = np.int64)
    for e in range(to.size):
        k = step[e]
        nxt[k] = to[e]
        sums[k] += _mixed(kinds[e])
        count[k] += 1
    number, one = numbered(sums)
    begin = np.zeros(one.size + 1, dtype = np.int64)
    for k in range(one.size):
        begin[k + 1] = begin[k] + count[one[k]]
    members, seen, same = np.empty(begin[-1], dtype = np.int32), np.zeros(total, dtype = np.int64), True
    for look in (False, True):                                          # (a set's are its first step's; then every step's are those)
        seen[:] = 0
        for e in range(to.size):
            i = step[e]
            k = number[i]
            if not look and one[k] == i:
                members[begin[k] + seen[i]] = kinds[e]
            elif look:
                same = same and seen[i] < begin[k + 1] - begin[k] and members[begin[k] + seen[i]] == kinds[e]
            seen[i] += 1
    for i in range(total):
        same = same and seen[i] == begin[number[i] + 1] - begin[number[i]]
    return ptr, nxt, number, begin, members, same


@njit(cache = True)
def same_as_before(states):
    """bool [n]: whether the columns before and after a variable (``states`` [n + 1, W]) are those before and after the one before it (never the last one's: what is accepted is one column)."""
    n = states.shape[0] - 1
    alike, out = np.zeros(n + 1, dtype = np.bool_), np.zeros(n, dtype = np.bool_)
    for t in range(1, n + 1):
        alike[t] = np.array_equal(states[t - 1], states[t])
    for t in range(1, n - 1):
        out[t] = alike[t] and alike[t + 1]
    return out


@njit(cache = True)
def column_steps(states, place, width, ptr, nxt, number, W):
    """``(columns int64 [n, W + 1], steps int32)``: every boundary's steps (:func:`sets_of`) by column -- the next column (at the end: 0) ``<< 16 |`` the number of the set --, and every column's first
    one. A boundary before a variable whose columns, and the next ones', are those of the variable before has its steps, not some of its own: most do in a long text, whose automaton has settled."""
    n, total, as_before = states.shape[0] - 1, 0, same_as_before(states)
    columns = np.zeros((n, W + 1), dtype = np.int64)
    for t in range(n):
        if as_before[t]:
            continue
        for q in range(width[t]):
            total += ptr[states[t, q] + 1] - ptr[states[t, q]]
    steps, total = np.empty(total, dtype = np.int32), 0
    for t in range(n):
        if as_before[t]:
            columns[t] = columns[t - 1]
            continue
        for q in range(W):
            columns[t, q] = total
            if q >= width[t]:
                continue
            for e in range(ptr[states[t, q]], ptr[states[t, q] + 1]):
                c = np.int64(place[t + 1, nxt[e]])
                if c >= 0:
                    steps[total] = np.int32((0 if t + 1 == n else c) << 16 | number[e])
                    total += 1
        columns[t, W] = total
    return columns, steps[:total].copy()


@njit(cache = True)
def one_step_at_the_end(columns, steps, states, place, first, kinds, to, begin, members):
    """
    :func:`column_steps`, with those of the last variable, which lead to one column, the accepted states', made one a column: by the classes of all of them together, a set more unless there is one of
    them. ``(columns, steps, begin, members, same)``.
    """
    n, W, sets = columns.shape[0], columns.shape[1] - 1, begin.size - 1
    sums, count = np.zeros(sets + W, dtype = np.uint64), np.zeros(W, dtype = np.int64)
    for k in range(sets):
        for i in range(begin[k], begin[k + 1]):
            sums[k] += _mixed(members[i])
    last = states[n - 1]
    for q in range(W):
        for e in range(first[last[q]], first[last[q] + 1]):
            if place[n, to[e]] >= 0:
                sums[sets + q] += _mixed(kinds[e])
                count[q] += 1
    number, one = numbered(sums)
    more = np.zeros(sets + W + 1, dtype = np.int64)                     # (the sets, then the new ones: more than there may be)
    more[:sets + 1] = begin
    known, total = sets, np.int64(begin[-1])
    of = np.full(W, -1, dtype = np.int64)
    renamed = np.full(one.size, -1, dtype = np.int64)
    for k in range(sets):
        renamed[number[k]] = k
    for q in range(W):
        if count[q] == 0:
            continue
        if renamed[number[sets + q]] < 0:
            renamed[number[sets + q]] = known
            total += count[q]
            known += 1
            more[known] = total
        of[q] = renamed[number[sets + q]]
    every, same = np.empty(total, dtype = np.int32), True
    every[:begin[-1]] = members
    filled = sets
    for q in range(W):
        if of[q] < 0:
            continue
        fresh, i, end = of[q] == filled, more[of[q]], more[of[q] + 1]
        for e in range(first[last[q]], first[last[q] + 1]):
            if place[n, to[e]] >= 0:
                if fresh:
                    every[i] = kinds[e]
                same = same and i < end and every[i] == kinds[e]
                i += 1
        same = same and i == end
        filled += fresh
    base = columns[n - 1, 0]
    out, at = np.empty(base + W, dtype = np.int32), base
    out[:base] = steps[:base]
    for q in range(W):
        columns[n - 1, q] = at
        if of[q] >= 0:
            out[at] = of[q]
            at += 1
    columns[n - 1, W] = at
    return columns, out[:at].copy(), more[:known + 1].copy(), every, same


@njit(cache = True)
def next_columns(after, states, place, width, W):
    """int16 [n, signs, W]: the next column (:func:`signs_of`'s ``after``) of every one after a class of a sign (-1: none)."""
    n, as_before = states.shape[0] - 1, same_as_before(states)
    out = np.full((n, after.shape[0], W), -1, dtype = np.int16)
    for t in range(n):
        if as_before[t]:
            out[t] = out[t - 1]
            continue
        for k in range(after.shape[0]):
            for q in range(width[t]):
                out[t, k, q] = place[t + 1, after[k, states[t, q]]]
    return out


@njit(cache = True)
def moves_by_column(first, kinds, to, place, states, width, W, C):
    """
    An automaton of at most 128 columns at any boundary, as a table: ``(nxt int8 [n, W, C], fmove int32, cptr int32 [moves + 1], clist int32, eoff int32 [n + 1, 2], fcol int32 [n, W + 1])`` -- the next
    column of every one after a class (-1: none); its MOVES, the pairs of a column and a next one that some class leads along, by variable, column, then next column: ``fmove`` both (``column << 8 |
    next``), ``cptr`` where the classes of each begin in ``clist``, in order; a variable's first move and the first of its classes, ``eoff``; a column's first among its variable's, ``fcol``.
    """
    n, total = states.shape[0] - 1, 0
    for t in range(n):
        for q in range(width[t]):
            total += first[states[t, q] + 1] - first[states[t, q]]
    nxt, eoff, fcol = np.full((n, W, C), -1, dtype = np.int8), np.zeros((n + 1, 2), dtype = np.int32), np.zeros((n, W + 1), dtype = np.int32)
    fmove, cptr, clist, many = np.empty(total, dtype = np.int32), np.zeros(total + 1, dtype = np.int32), np.empty(total, dtype = np.int32), np.zeros(W + 1, dtype = np.int64)
    moves, listed = 0, 0
    for t in range(n):
        for q in range(W):
            fcol[t, q] = moves - eoff[t, 0]
            if q >= width[t]:
                continue
            begin, end = first[states[t, q]], first[states[t, q] + 1]
            many[:] = 0
            for e in range(begin, end):
                s = place[t + 1, to[e]]
                if s >= 0:
                    nxt[t, q, kinds[e]] = s
                    many[s + 1] += 1
            for s in range(W):                                          # (the classes that lead to a column: from many[s] on)
                if many[s + 1]:
                    fmove[moves] = q << 8 | s
                    moves += 1
                    cptr[moves] = cptr[moves - 1] + many[s + 1]
                many[s + 1] += many[s]
            for e in range(begin, end):
                s = place[t + 1, to[e]]
                if s >= 0:
                    clist[listed + many[s]] = kinds[e]
                    many[s] += 1
            listed = cptr[moves]
        fcol[t, W] = moves - eoff[t, 0]
        eoff[t + 1, 0], eoff[t + 1, 1] = moves, listed
    return nxt, fmove[:moves].copy(), cptr[:moves + 1].copy(), clist[:listed].copy(), eoff, fcol


@njit(cache = True)
def class_lists(begin, members, sign, signs, item):
    """``(ptr int32 [sets + signs + 1], items int32)``: the classes of the sets, then of the signs, in order, each as the kernels read its mass (``item``)."""
    sets, C = begin.size - 1, sign.size
    ptr = np.zeros(sets + signs + 1, dtype = np.int32)
    for k in range(sets):
        ptr[k + 1] = begin[k + 1]
    for c in range(C):
        ptr[sets + sign[c] + 1] += 1
    for k in range(sets, sets + signs):
        ptr[k + 1] += ptr[k]
    items, at = np.empty(members.size + C, dtype = np.int32), ptr[sets:].copy()
    for i in range(members.size):
        items[i] = item[members[i]]
    for c in range(C):
        items[at[sign[c]]] = item[c]
        at[sign[c]] += 1
    return ptr, items


@njit(cache = True)
def signs_in(begin, members, sign, one):
    """bool [sets, signs]: whether a set has a sign's classes (all of them, or none)."""
    out = np.zeros((begin.size - 1, one.size), dtype = np.bool_)
    for k in range(begin.size - 1):
        for i in range(begin[k], begin[k + 1]):
            out[k, sign[members[i]]] = True
    return out

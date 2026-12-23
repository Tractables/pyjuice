"""An automaton of many columns as the kernels of a chain's sweeps read it (``kernels/c/wide.cuh``): what :func:`.prefix._by_columns` is where there are few, by lists instead of tables of every column."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from numba import njit

from .chain import _column_steps, _most_columns, _same_sets, _steps

#: The most columns of a boundary, and entries of the automaton's table of next states by sign
COLUMNS, TABLES = 1 << 12, 1 << 25


@njit(cache = True)
def _alike(first, kinds, to, salt, C):
    """``(sig int64 [C], count int64 [C])``: of every class, a sum of numbers by the states it leads from and to, and from how many it leads anywhere: equal, for classes that lead on alike from every state."""
    sig, count = np.zeros(C, dtype = np.int64), np.zeros(C, dtype = np.int64)
    for q in range(first.size - 1):
        for e in range(first[q], first[q + 1]):
            sig[kinds[e]] += salt[0, q] * (2 * np.int64(to[e]) + 1) + salt[1, to[e]] * (2 * q + 1)
            count[kinds[e]] += 1
    return sig, count


@njit(cache = True)
def _by_sign(first, kinds, to, sign, one, count, S):
    """``(after int32 [signs, S], whether the classes of a sign lead on alike)``: every state's next one by a sign, whose first class is ``one``'s (S - 1: the dead state)."""
    after, same = np.full((one.size, S), S - 1, dtype = np.int32), True
    for c in range(sign.size):
        same = same and count[c] == count[one[sign[c]]]
    for q in range(first.size - 1):
        for e in range(first[q], first[q + 1]):
            if one[sign[kinds[e]]] == kinds[e]:
                after[sign[kinds[e]], q] = to[e]
        for e in range(first[q], first[q + 1]):
            same = same and after[sign[kinds[e]], q] == to[e]
    return after, same


def tables_of(layout, classes, moves: list, most: int = COLUMNS) -> Optional[tuple]:
    """
    An automaton of at most ``most`` columns at any boundary (``moves``: :func:`~.chain.live_moves`', the accepted states one column at the end), on the host, or None: too many of them, or too large a table.

    :returns: ``width`` int32 [n + 1], the columns of a boundary; ``columns`` int64 [n, W + 1] and ``steps`` int32 (:func:`~.chain._column_steps`); ``state`` int32 [n, W], a column's state, ``place`` int32
        [n + 1, S], a state's column (-1: none), ``after`` int32 [signs, S], its next state by a SIGN -- the classes that lead on alike from every state --, ``sign`` int16 [classes]; the classes of the
        sets, then of the signs, ``ptr`` int32 [sets + signs + 1] and ``items`` int32: a class's column of the class masses, or -1 - its only token; ``has`` bool [sets, signs]
    """
    first, kinds, to, place, states = moves
    n, W, C, S = layout.n, _most_columns(layout), layout.num_classes, first.size - 1            # (the last state: the dead one)
    if W > most or C >= 1 << 15 or S * C > TABLES:
        return None
    rng = np.random.default_rng(0)
    sig, count = _alike(first, kinds, to, rng.integers(1, 1 << 61, (2, S), dtype = np.int64), C)
    _, one, sign = np.unique(sig, return_index = True, return_inverse = True)
    after, same = _by_sign(first, kinds, to, sign.reshape(-1), one, count, S)
    ptr, nxt, sums, counts, step = _steps(first, kinds, to, rng.integers(1, 1 << 61, C, dtype = np.int64))
    _, first_of, number = np.unique(sums, return_index = True, return_inverse = True)
    if not same or first_of.size >= 1 << 16:                             # (two numbers of one sum: as good as impossible)
        return None
    member, same = _same_sets(kinds, step, counts, number, first_of, C)
    if not same:
        return None
    width = np.append(layout.width[:n].numpy(), 1).astype(np.int32)
    columns, steps = _column_steps(states, place, width, ptr, nxt, number, W)
    k, c = np.nonzero(member)
    sign, stored, token = sign.reshape(-1), classes.stored_of_class.cpu().numpy(), np.zeros(C, dtype = np.int64)
    token[classes.host()] = np.arange(classes.host().size)
    item, sizes = np.where(stored >= 0, stored, -1 - token), np.append(np.bincount(k, minlength = member.shape[0]), np.bincount(sign, minlength = one.size))
    tables = width, columns, steps.astype(np.int32), states[:n, :W].astype(np.int32), place.astype(np.int32), after, sign.astype(np.int16), np.append(0, np.cumsum(sizes)).astype(np.int32), \
        np.append(item[c], item[np.argsort(sign, kind = "stable")]).astype(np.int32), member[:, one]
    return tuple(torch.from_numpy(np.ascontiguousarray(t)) for t in tables)

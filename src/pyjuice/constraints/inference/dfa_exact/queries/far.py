"""
An automaton of more columns than the kernels of a chain's sweeps take (:data:`.wide.COLUMNS`), by its states, and what stands below every level of the chain under it with nothing observed: all that a
decoder's session needs that decodes from left to right (:class:`.prefix.Walk`), made at its first question (``kernels/c/far.cuh``), without the passes over the layers and their tables of the automaton. Those
have a row for every column of every boundary, and the moves of each: 1.2 GB for a schema of 778 thousand states over 32 tokens; a state's moves are the same at every boundary.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from numba import njit

from . import automaton


@njit(cache = True)
def by_state(order, place, width, ptr, nxt, number):
    """
    The live states' steps (:func:`.automaton.sets_of`: ``ptr``, ``nxt``, ``number``), the states numbered in the ``order`` of the columns, and which are there at every boundary (``place`` [n + 1, S + 1]):
    ``(first int32 [S + 1], next int32, sets uint16, marks int32 [n + 1, S / 32, 2], list int32)`` -- a state's first step, the states these lead to and the sets of classes that take them; 32 states' bits and how many before
    them are there; every boundary's states before a variable, in order, one boundary's after another's.
    """
    S, n = order.size, place.shape[0] - 1
    rank = np.empty(S, dtype = np.int32)
    for k in range(S):
        rank[order[k]] = k
    first, to, sets = np.zeros(S + 1, dtype = np.int32), np.empty(nxt.size, dtype = np.int32), np.empty(nxt.size, dtype = np.uint16)
    at = 0
    for k in range(S):
        for e in range(ptr[order[k]], ptr[order[k] + 1]):
            to[at], sets[at] = rank[nxt[e]], number[e]
            at += 1
        first[k + 1] = at
    marks, total = np.zeros((n + 1, (S + 31) // 32, 2), dtype = np.int32), 0
    for t in range(n):
        total += width[t]
    states, total = np.empty(total, dtype = np.int32), 0
    for t in range(n + 1):
        count, here = 0, place[t]
        for k in range(S):
            if k % 32 == 0:
                marks[t, k // 32, 1] = count
            if here[order[k]] >= 0:
                marks[t, k // 32, 0] |= np.int32(np.uint32(1) << np.uint32(k % 32))
                count += 1
                if t < n:
                    states[total] = k
                    total += 1
    return first, to[:at], sets[:at], marks, states


def tables_of(layout, classes, moves: tuple) -> Optional[tuple]:
    """What the kernels' ``States`` are told of an automaton (``moves``: :func:`.automaton.live_moves`'), on the host, or None: two sets of one sum, as good as impossible, or too many of them."""
    from ..kernels.score import short_lists
    first, kinds, to, place, _ = (a.numpy() for a in moves)
    ptr, nxt, number, begin, members, same = automaton.sets_of(first, kinds, to)
    sets = begin.size - 1
    if not same or sets >= 1 << 16:
        return None
    steps, next_, of, marks, states = by_state(layout.order, place, layout.width.numpy(), ptr, nxt, number)
    lists, items = automaton.class_lists(begin, members, np.zeros(layout.num_classes, dtype = np.int32), 1, classes.items())
    lists, items = lists[:-1], items[:lists[-2]]                                               # (the sets' alone)
    every = torch.arange(sets, dtype = torch.int32)                                           # (for all we know every set takes some step across every variable)
    lists, items = short_lists(classes, "far", torch.tensor([[0, sets]]).expand(layout.n, 2).contiguous(), every, torch.from_numpy(lists), torch.from_numpy(items))
    return (torch.from_numpy(layout.width.numpy().astype(np.int32)), *(torch.from_numpy(a) for a in (steps, next_, of.view(np.int16), marks, states)), lists, items)


class Far:
    """A plain chain (:class:`.prefix.Chain`) under such an automaton, as :class:`.prefix.Sweep` takes one."""

    @staticmethod
    def of(chain, layout, classes, moves: tuple, device) -> Optional["Far"]:
        """None: no such kernels, or not for this automaton."""
        from ..kernels.c import get_prefix_module
        mod = get_prefix_module(wide = True)
        tables = None if mod is None else tables_of(layout, classes, moves)
        return None if tables is None else Far(chain, chain._of(mod), mod.States(*tables, device))

    def __init__(self, chain, kernels, states):
        self.score, self.gates, self.kernels, self.states = chain.score, chain.gates, kernels, states

    def lists(self, gates = None) -> str:
        return "far"

    def session(self, gates = None):
        return self.states.session(self.kernels)

    def large(self, gates = None) -> int:
        return 0

    def share(self, gates = None) -> float:
        from .prefix import SHARE
        return SHARE

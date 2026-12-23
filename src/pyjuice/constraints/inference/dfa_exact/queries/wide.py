"""An automaton of many columns as the kernels of a chain's sweeps read it (``kernels/c/wide.cuh``): what :func:`.prefix.by_columns` is where there are few, by lists instead of tables of every column."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from . import automaton

#: The most columns of a boundary, and entries of the automaton's table of next states by sign
COLUMNS, TABLES = 1 << 12, 1 << 25


def tables_of(layout, classes, moves: tuple, most: int = COLUMNS) -> Optional[tuple]:
    """
    An automaton (its ``layout``, its token ``classes``), of at most ``most`` columns at any boundary (``moves``: :func:`~.automaton.live_moves`'), on the host, or None: too many of them, or
    too large a table.

    :returns: ``width`` int32 [n + 1], the columns of a boundary; ``columns`` int64 [n, W + 1] and ``steps`` int32 (:func:`~.automaton.column_steps`); ``state`` int32 [n, W], a column's state, ``place``
        int32 [n + 1, S], a state's column (-1: none), ``after`` int32 [signs, S], its next state by a SIGN (:func:`~.automaton.signs_of`), ``sign`` int16 [classes]; the classes of the sets, then of the
        signs, ``ptr`` int32 [sets + signs + 1] and ``items`` int32 (:meth:`~pyjuice.constraints.distributions.TokenClasses.items`); ``has`` bool [sets, signs]
    """
    first, kinds, to, place, states = (a.numpy() for a in moves)
    n, W, C, width = layout.n, automaton.most_columns(layout), layout.num_classes, np.append(layout.width[:layout.n].numpy(), 1).astype(np.int32)
    if W > most or C >= 1 << 15:
        return None
    sign, one, after, alike = automaton.signs_of(first, kinds, to, C, TABLES)
    if not alike:                                                       # (too large a table, or two of one sum: as good as impossible)
        return None
    ptr, nxt, number, begin, members, same = automaton.sets_of(first, kinds, to)
    if not same or begin.size > 1 << 16:
        return None
    columns, steps = automaton.column_steps(states, place, width, ptr, nxt, number, W)
    return tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in (width, columns, steps, states[:n, :W], place, after, sign.astype(np.int16), *automaton.class_lists(
        begin, members, sign, one.size, classes.items()), automaton.signs_in(begin, members, sign, one)))

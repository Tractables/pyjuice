"""
What every scoring kernel reads: a program's tables by class (:class:`ScoreTables`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch


@dataclass
class ScoreTables:
    """
    Where every position's conditionals are scored. The input nodes over a position read rows of the class masses
    (:meth:`~..state.State.class_mass_rows`; tied nodes one row), the rows of their
    parameter tables: positions whose input nodes read the same rows form a ROW GROUP, scored together against one
    token-major table of those rows (an HMM with tied emissions: one group).

    :ivar group_of: int64 [n] (host): every position's row group
    :ivar rows: per row group, the sorted rows its positions' input nodes read (host int64)
    :ivar rows_t: the same on the device
    :ivar col_of: int64 [input nodes] (host, by ``node_mars`` row from the inputs' first): every input node's column
        in its position's row group, -1 for an input node no product step reads
    :ivar nodes: per row group, int64 [n, rows of the group] (host): the input node (from the inputs' first) at every
        position of the group and column, -1 for none
    """

    group_of: np.ndarray
    rows: list
    rows_t: list
    col_of: np.ndarray
    nodes: list

    @cached_property
    def sizes(self) -> np.ndarray:
        """int64: how many rows each group has."""
        return np.asarray([len(r) for r in self.rows], dtype = np.int64)


@dataclass
class Places:
    """
    The tables of several row groups at once (:class:`~.group.Together`), by position, on the device: what a position's columns read, a row of its row group each.

    :ivar place: int64 [n]: where a position's entries start
    :ivar rows: int64: their rows of the class masses (:attr:`ScoreTables.rows`)
    :ivar nodes: int64: their input nodes (:attr:`ScoreTables.nodes`; 0 for none)
    """

    place: torch.Tensor
    rows: torch.Tensor
    nodes: torch.Tensor


def score_places(prog) -> Places:
    """The :class:`Places` of a program (built on first use, kept on it)."""
    if prog.__dict__.get("places") is None:
        score = score_tables(prog)
        rows = [score.rows[g] if g >= 0 else np.zeros(0, dtype = np.int64) for g in score.group_of]
        nodes = [np.maximum(score.nodes[g][t], 0) if g >= 0 else np.zeros(0, dtype = np.int64) for t, g in enumerate(score.group_of)]
        place = np.cumsum([0] + [len(r) for r in rows], dtype = np.int64)[:-1]
        prog.places = Places(*(torch.from_numpy(a).to(prog.dev) for a in (place, np.concatenate(rows), np.concatenate(nodes))))
    return prog.places


def score_tables(prog) -> ScoreTables:
    """The :class:`ScoreTables` of a lifted :class:`~.program.Program`: its circuit's (:func:`circuit_scores`)."""
    if getattr(prog, "score", None) is None:
        prog.score = circuit_scores(prog.assembly.circuit, prog.mass_row)
    return prog.score


def circuit_scores(circuit, mass_row: torch.Tensor) -> ScoreTables:
    """The :class:`ScoreTables` of a circuit's :class:`~..compiled.circuit.CircuitTables` (built on first use, kept on them): the input operands of its product steps, by position (``mass_row``:
    :meth:`~..state.State.class_mass_rows`')."""
    if circuit.score is not None:
        return circuit.score
    n, (input_start, input_end), mass_row = circuit.n, circuit.rows.input_range, mass_row.cpu().numpy().astype(np.int64)
    at = {"input_block": (1, 2), "block_input": (4, 5)}
    found = [e.fields[:, at[e.form]] for kind, _, layers in circuit.steps if kind == "prod" for layer in layers for e in layer.emits if e.form in at]
    u, t = np.concatenate(found).T if found else np.zeros((2, 0), dtype = np.int64)
    u, order = u - input_start, np.lexsort((u, t))
    u, t = u[order], t[order]
    group_of = np.full(n, -1, dtype = np.int64)
    col_of = np.full(input_end - input_start, -1, dtype = np.int64)
    groups, rows, nodes = {}, [], []
    bounds = np.searchsorted(t, np.arange(n + 1))
    for pos in range(n):
        at = u[bounds[pos]:bounds[pos + 1]]
        if at.size == 0:
            continue
        r = np.unique(mass_row[at])
        g = groups.setdefault(r.tobytes(), len(rows))
        if g == len(rows):
            rows.append(r)
            nodes.append(np.full((n, len(r)), -1, dtype = np.int64))
        group_of[pos] = g
        col_of[at] = np.searchsorted(r, mass_row[at])
        nodes[g][pos, col_of[at]] = at
    circuit.score = ScoreTables(group_of = group_of, rows = rows, col_of = col_of, nodes = nodes, rows_t = [torch.from_numpy(r).to(circuit.dev) for r in rows])
    return circuit.score

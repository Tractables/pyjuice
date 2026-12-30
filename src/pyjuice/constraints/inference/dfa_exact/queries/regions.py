"""
The questions of a decoder's session about ANY circuit in a few launches each (:class:`Circuit`), as :mod:`.prefix` answers a chain's: what is observed and what is asked for may be any
variables, others for every row.

The circuit is a set of regions: the node groups that have values, its inputs' and its sums' (a product's children are met where its sum is made; one of more than two children is folded, two
at a time). What stands inside every region and beside it under a query's evidence is made level by level by one launch (``kernels/c/regions.cuh``): the regions that what changed since the
session's last question, or what is asked for, concerns; the rest is kept, and what stands inside one with nothing observed for the session.

A circuit's sums may be gated (:class:`pyjuice.parameterizations.BlockScale`): under a session's gates its kernels are a module of their own (:meth:`Circuit.gated`), whose steps weigh the sums'
parameters by them. Gates of every sample's own make what stands inside and beside the regions that they weigh a sample's own, with nothing observed too.

Under an automaton of more than :data:`COLUMNS` columns at some boundary, up to :data:`.wide.COLUMNS`, the kernels are others (``kernels/c/regions_wide.cuh``), again modules of their own: a region then joins
thousands of pairs of columns, of which a sample can be at a handful, and the host follows its columns only where they are few.

It serves small and middling questions, whose passes are launches of little work each (:data:`LARGE`, :data:`LARGE_WIDE`), of sums over products of a node of every child, Categorical inputs, and a variable's in one group. The
others are the passes'. The answers agree to float rounding.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from pyjuice.nodes.distributions import Categorical
from pyjuice.parameterizations import BlockScale

from ..compiled.circuit import circuit_rows
from ..compiled.program import circuit_of
from ..kernels.score import circuit_scores, short_lists
from . import automaton, prefix, wide
from .chain import _first_places, _one_to_one
from .prefix import automaton_of, by_columns, emission_of

#: These kernels serve where they can; off: the passes
ENABLED = True

#: The most columns of a boundary whose pairs the kernels keep a table of, regions of a circuit, inputs and nodes of a sum
COLUMNS, REGIONS, INPUTS = 256, 1 << 14, 1 << 11
#: The most multiply-adds of a question's sums: of more the passes, which spread a sum over the device, are as fast
LARGE = 1 << 32
#: ... under an automaton of more than COLUMNS columns, whose passes sum for all pairs of them, joined or not: next to none, and the values may take twice the share of the device's memory. MEASURED, a tree of
#: 32 variables, 2,202 columns, 8 samples, every position asked for at every fourth token: questions of up to 1.6e11 multiply-adds, 1.0 s, 13 GB of values, 24 GB the most; the passes 27 s, 35 GB
LARGE_WIDE, SHARE_WIDE = 1 << 40, 2
#: As :data:`.prefix.ONCE`, the most regions of all of a call's samples. MEASURED, 107 columns, whole strings / a prefix / a conditional (ms, by the passes against the kernels): a tree of 32 variables, 95 regions, 1,024 samples
#: 7.1, 13.4, 17.0 against 5.5, 4.1, 7.6; intervals of 16 variables, 487 regions, 512 samples 24.0, 26.1, 26.9 against 5.5, 14.5, 14.4, 1,024 samples 45.6, 47.9, 48.5 against 22.2, 65.9, 52.0
ONCE = 1 << 18

LEAF, SUM, FOLD = range(3)
#: The most nodes of a variable's inputs: what the kernels have room for of their vectors (``prefix.cu``)
ROOM = 1 << 14
_NONE = torch.empty(0, dtype = torch.int32)


def regions_of(root, dists: tuple = (Categorical,)) -> Optional[tuple]:
    """
    ``(regions, terms)`` of a circuit, children before their parents, or None where one of its node groups is not for these kernels (an input of others than ``dists``). A sum may be gated.

    A region: ``(node group or None (a fold), kind, first boundary, last, nodes, children, child blocks)``, a sum's children those of its terms that have an edge (``child blocks``: which of its
    own they are). A term: ``[region, left operand, right or -1, first child, children]``.
    """
    order, seen, stack = [], set(), [(root, False)]
    parts = {}
    while stack:                                                        # (the node groups with values, children first)
        ns, done = stack.pop()
        if done:
            order.append(ns)
            continue
        if ns in seen:
            continue
        seen.add(ns)
        if type(getattr(ns, "parameterization", None)) not in (type(None), BlockScale):
            return None
        stack.append((ns, True))
        if ns.is_input():
            continue
        edges = ns.edge_ids.cpu().numpy()
        if np.unique(edges, axis = 1).shape[1] != edges.shape[1]:
            return None
        used, first, parts[ns] = np.unique(edges[1]), 0, []
        for ch in ns.chs:
            blocks = np.arange(first, first + ch.num_node_blocks)
            first += ch.num_node_blocks
            if not np.isin(blocks, used).any():
                continue                                                # (a product no sum takes)
            if ch.is_input():
                of = [ch]
            else:
                if not all(_one_to_one(ch, k) for k in range(len(ch.chs))):
                    return None
                of = sorted(ch.chs, key = lambda c: min(c.scope.to_list()))
            parts[ns].append((of, blocks))
            stack += [(c, False) for c in of]
    number, regions, terms, folds = {}, [], [], {}
    ends = lambda ns: (min(ns.scope.to_list()), max(ns.scope.to_list()) + 1)

    def met(of):
        """The region of all of a product's children but the last (of several: folds, two at a time from the left)."""
        left = number[of[0]]
        for c in of[1:-1]:
            key = left, number[c]
            if key not in folds:
                folds[key], K = len(regions), regions[left][4]
                regions.append((None, FOLD, regions[left][2], regions[key[1]][3], K, 0, None))
                terms.append([folds[key], *key, 0, K])
            left = folds[key]
        return left
    for ns in order:
        i, j = ends(ns)
        if ns.is_input():
            if type(ns.dist) not in dists or j != i + 1:
                return None
            number[ns] = len(regions)
            regions.append((ns, LEAF, i, j, ns.num_nodes, 0, None))
            continue
        if any(c.num_nodes % 4 for of, _ in parts[ns] for c in of):
            return None                                                 # (the kernels read four numbers at a time)
        met_of = [(met(of), number[of[-1]] if len(of) > 1 else -1, of[0].num_nodes) for of, _ in parts[ns]]        # (what they fold comes before it)
        r, k0 = len(regions), 0
        for left, right, K in met_of:
            terms.append([r, left, right, k0, K])
            k0 += K
        number[ns] = r
        regions.append((ns, SUM, i, j, ns.num_nodes, k0, np.concatenate([blocks for _, blocks in parts[ns]])))
        if len(regions) > REGIONS or k0 > INPUTS or ns.num_nodes > INPUTS:
            return None
    return regions, terms


class Shape:
    """
    A circuit as the kernels read it, whatever the automaton (:meth:`of`: kept with the circuit).

    :ivar variables: per variable what the kernels' ``Level`` is told of its inputs
    :ivar regions, terms: what the kernels' ``Circuit`` is told of :func:`regions_of`'s
    :ivar score: the circuit's :class:`~..kernels.score.ScoreTables`
    :ivar gates: per region None, or of a gated sum the number of its layer among the gated ones, where its gates begin in a session's rows of them (:class:`~..external_params.block_scale.Cells`), how many a
        node gate has, how many nodes and children one is for, and which of these a gate of the region's children is (int32; none: in order)
    """

    def __init__(self, variables: list, regions: list, terms: list, score, gates: list):
        self.variables, self.regions, self.terms, self.score, self.gates = variables, regions, terms, score, gates

    @staticmethod
    def of(backend, room: int, dists: tuple = (Categorical,)) -> Optional["Shape"]:
        """The backend's, or None where its circuit is not one for the kernels (of groups of at most ``room`` latents, of inputs of ``dists``)."""
        return backend.structure.kept("regions" if len(dists) == 1 else "weighed regions", backend.device, lambda: Shape._made(backend, room, dists))

    @staticmethod
    def _made(backend, room: int, dists: tuple) -> Optional["Shape"]:
        pc, n, found = backend.pc, backend.n, None
        if pc.root_ns.num_nodes == 1 and pc.root_ns.is_sum():
            found = regions_of(pc.root_ns, dists)
        if found is None:
            return None
        circuit_rows(backend.structure, pc)                             # (its node groups' rows are this circuit's still)
        circuit, layers = circuit_of(backend), list(pc.input_layer_group)
        score = circuit_scores(circuit, backend.state.class_mass_rows()[2])
        if (score.group_of < 0).any():
            return None
        none = torch.zeros(1, 1, dtype = torch.int32, device = backend.device)
        variables, tables, told, gates, cells = [None] * n, {}, [], [], circuit.attrs["gate_cells"]
        layer_of, places = {ns: k for k, layer in enumerate(cells.layers) for ns in layer.nodes}, {}
        for ns, kind, i, j, N, C, blocks in found[0]:
            gates.append(None if ns not in layer_of else (layer_of[ns], *_gate_of(ns, cells, blocks, places, backend.device)))
            if kind == LEAF:
                emission = emission_of(ns, i, layers, score, circuit.rows.input_range[0], room)
                if emission is None or not emission[3] or variables[i] is not None:
                    return None
                k, at, begin, even = emission
                variables[i] = (none, at, 1, 1, N, N, k, -1, -1, begin, even)
                told.append((i, j, N, 0, kind, none, 1, 1, k, begin, even))
            elif kind == SUM:
                of = ns.get_source_ns()
                key = of, blocks.tobytes()
                if key not in tables:
                    tables[key] = torch.from_numpy(np.ascontiguousarray(_first_places(of)[:, blocks])).to(backend.device)
                told.append((i, j, N, C, kind, tables[key], of.block_size, of.ch_block_size, 0, 0, 0))
            else:
                told.append((i, j, N, 0, kind, none, 1, 1, 0, 0, 0))
        return None if any(v is None for v in variables) else Shape(variables, told, found[1], score, gates)


def _gate_of(ns, cells, blocks: np.ndarray, places: dict, device) -> tuple:
    """What :attr:`Shape.gates` says of a gated sum after its layer (``blocks``: the child blocks that its region has; ``places``: the tables of gates that are not in order, each once)."""
    owner, (nodes, children) = ns.parameterization.storage_owner(ns), ns.parameterization.gate_sizes(ns)
    each = ns.ch_block_size // children
    at = (blocks[:, None] * each + np.arange(each)[None]).reshape(-1).astype(np.int32)
    if np.array_equal(at, np.arange(at.size)):
        of = _NONE
    elif (of := places.get(at.tobytes())) is None:
        of = places[at.tobytes()] = torch.from_numpy(at).to(device)
    return cells.base[owner], cells.shape[owner][1], nodes, children, of


def many_columns(layout, classes, moves: tuple) -> Optional[tuple]:
    """An automaton of many columns as the kernels read it: :func:`.wide.tables_of`'s, but that the last variable's steps, which all lead to one column, are one of every column (:func:`~.automaton.one_step_at_the_end`)."""
    first, kinds, to, place, states = (a.numpy() for a in moves)
    n, W, C, width = layout.n, automaton.most_columns(layout), layout.num_classes, np.append(layout.width[:layout.n].numpy(), 1).astype(np.int32)
    if W > wide.COLUMNS or C >= 1 << 15:
        return None
    sign, one, after, alike = automaton.signs_of(first, kinds, to, C, wide.TABLES)
    if not alike:                                                       # (too large a table, or two of one sum: as good as impossible)
        return None
    ptr, nxt, number, begin, members, same = automaton.sets_of(first, kinds, to)
    if not same or begin.size >= 1 << 16:
        return None
    columns, steps = automaton.column_steps(states, place, width, ptr, nxt, number, W)
    columns, steps, begin, members, same = automaton.one_step_at_the_end(columns, steps, states, place, first, kinds, to, begin, members)
    if not same or begin.size >= 1 << 16:
        return None
    tables = tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in (width, columns, steps, states[:n, :W], place, after, sign.astype(np.int16), *automaton.class_lists(
        begin, members, sign, one.size, classes.items()), automaton.signs_in(begin, members, sign, one)))
    return (*tables[:7], *short_lists(classes, "wide", tables[1], tables[2], *tables[7:9]), *tables[9:])


class Circuit:
    """A backend's circuit (its :class:`Shape`) and automaton as the kernels read them."""

    @staticmethod
    def of(backend, dists: tuple = (Categorical,)) -> Optional["Circuit"]:
        """The backend's, or None where its circuit (of inputs of ``dists``) or its automaton is not one for the kernels."""
        pc, layout = backend.pc, backend.layout
        if backend.translation is not None and backend.translation.tables or not backend.satisfiable or backend.device.type != "cuda" or pc.params.numel() >= 1 << 31 or layout.num_classes >= 1 << 15 or \
                automaton.most_columns(layout) > max(COLUMNS, wide.COLUMNS) or any(of.params.dtype != torch.float32 for of in (pc, *pc.input_layer_group)):
            return None
        shape = Shape.of(backend, ROOM, dists)
        moves = None if shape is None else automaton.live_moves(layout)
        held = None if moves is None else Circuit(backend, shape, moves)
        return held if held is not None and held.sweeps() else None

    def __init__(self, backend, shape: Shape, moves: tuple):
        layout = backend.layout
        self.score, self.n, self.gates, self._shape, self._device = shape.score, layout.n, shape.gates, shape, backend.device
        self._automaton, self._tables = automaton_of(backend, moves), by_columns(layout, backend.token_classes, moves, COLUMNS)
        self._width, self._most, self._wide = np.append(layout.width[:layout.n].numpy(), 1).tolist(), automaton.most_columns(layout), self._tables is None
        if self._wide:
            self._tables = many_columns(layout, backend.token_classes, moves)
        self._plain, self._gated = self._of(), None

    def _of(self, gated: bool = False) -> Optional[tuple]:
        """The circuit, its variables and the automaton as the kernels hold them (``gated``: those under a session's gates, a module of their own), or None: no such module, or not a circuit and an automaton for it."""
        from ..kernels.c import get_prefix_module
        mod = None if self._tables is None else get_prefix_module(gated = gated, circuits = True, wide = self._wide)
        if mod is None:
            return None
        shape, columns = self._shape, (mod.Table if self._wide else mod.Columns)(*self._tables, self._device)
        circuit = mod.Circuit(shape.regions, shape.terms, self._width, self._most, columns, self._device)
        for r, gate in enumerate(self.gates if gated else ()):
            if gate is not None:
                circuit.gate(r, *gate[1:])
        return (circuit, mod.Chain([mod.Level(*v) for v in shape.variables], *self._automaton), columns) if circuit.fits else None

    def gated(self) -> Optional[tuple]:
        """:meth:`_of` under a session's gates (made at the first)."""
        if self._gated is None:
            self._gated = (self._of(True),)
        return self._gated[0]

    def lists(self, gates = None) -> str:
        """As :meth:`.prefix.Chain.lists`."""
        return "wide" if self._wide else "few"

    def session(self, gates = None):
        """The kernels' side of a session's questions (``gates``: under a session's)."""
        circuit, *rest = self._plain if gates is None else self.gated()
        return circuit.session(*rest)

    def large(self, gates = None) -> int:
        """From how large a question on it is the passes' to answer (:data:`LARGE`, :data:`LARGE_WIDE`)."""
        return LARGE_WIDE if self._wide else LARGE

    def share(self, gates = None) -> float:
        """As :meth:`.prefix.Chain.share`."""
        return prefix.SHARE * (SHARE_WIDE if self._wide else 1)

    def once(self, samples: int) -> bool:
        """As :meth:`.prefix.Chain.once` (:data:`ONCE`)."""
        return samples * len(self._shape.regions) <= ONCE

    def sweeps(self, gates = None) -> bool:
        """Whether a session's questions are these kernels' (:meth:`.prefix.Chain.sweeps`; ``gates``: under a session's)."""
        return (self._plain if gates is None else self.gated()) is not None

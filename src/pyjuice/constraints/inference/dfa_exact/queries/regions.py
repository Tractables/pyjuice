"""
The questions of a decoder's session about ANY circuit in a few launches each (:class:`Circuit`), as :mod:`.prefix` answers a chain's: what is observed and what is asked for may be any
variables, others for every row.

The circuit is a set of regions: the node groups that have values, its inputs' and its sums' (a product's children are met where its sum is made; one of more than two children is folded, two
at a time). What stands inside every region and beside it under a query's evidence is made level by level by one launch (``kernels/c/regions.cuh``): the regions that what changed since the
session's last question, or what is asked for, concerns; the rest is kept, and what stands inside one with nothing observed for the session.

It serves small and middling questions, whose passes are launches of little work each (:data:`LARGE`), of sums without external parameters over products of a node of every child, Categorical
inputs, a variable's in one group, and an automaton of few columns (:data:`COLUMNS`). The others are the passes'. The answers agree to float rounding.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from pyjuice.nodes.distributions import Categorical

from ..kernels.score import score_tables
from .chain import _first_places, _most_columns, _one_to_one, live_moves
from .prefix import automaton_of, emission_of

#: These kernels serve where they can; off: the passes
ENABLED = True

#: The most columns of a boundary, regions of a circuit, inputs and nodes of a sum
COLUMNS, REGIONS, INPUTS = 64, 1 << 14, 1 << 11
#: The most multiply-adds of a question's sums: of more the passes, which spread a sum over the device, are as fast
LARGE = 1 << 32

LEAF, SUM, FOLD = range(3)


def regions_of(root) -> Optional[tuple]:
    """
    ``(regions, terms)`` of a circuit, children before their parents, or None where one of its node groups is not for these kernels.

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
        if getattr(ns, "parameterization", None) is not None:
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
            if type(ns.dist) is not Categorical or j != i + 1:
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


class Circuit:
    """A backend's circuit and automaton as the kernels read them."""

    @staticmethod
    def of(backend) -> Optional["Circuit"]:
        """The backend's, or None where its circuit or its automaton is not one for the kernels."""
        pc, layout = backend.pc, backend.layout
        if backend.translation is not None or not backend.satisfiable or backend.device.type != "cuda" or pc.params.dtype != torch.float32 or pc.params.numel() >= 1 << 31 or \
                layout.num_classes >= 1 << 15 or _most_columns(layout) > COLUMNS or pc.root_ns.num_nodes != 1 or not pc.root_ns.is_sum():
            return None
        kept = backend.structure.__dict__                               # (the circuit's: one for all its constraints)
        if "_regions" not in kept:
            kept["_regions"] = regions_of(pc.root_ns)
        if kept["_regions"] is None:
            return None
        from ..kernels.c import get_prefix_module
        mod = get_prefix_module(circuits = True)
        if mod is None:
            return None
        regions, terms = kept["_regions"]
        prog = backend.program()
        layers, score = list(pc.input_layer_group), score_tables(prog)
        if any(layer.params.dtype != torch.float32 for layer in layers) or (score.group_of < 0).any():
            return None
        none = torch.zeros(1, 1, dtype = torch.int32, device = backend.device)
        variables, tables, told = [None] * layout.n, {}, []
        for ns, kind, i, j, N, C, blocks in regions:
            if kind == LEAF:
                emission = emission_of(ns, i, layers, score, prog, mod)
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
        if any(v is None for v in variables):
            return None
        moves = live_moves(layout, backend.device)
        return None if moves is None else Circuit(backend, mod, variables, told, terms, score, moves)

    def __init__(self, backend, mod, variables: list, regions: list, terms: list, score, moves: tuple):
        layout = backend.layout
        rest, tables = automaton_of(backend, moves, COLUMNS)
        self.score, self.n, self.gates = score, layout.n, [None] * layout.n
        self.columns = None if tables is None else mod.Columns(*tables, backend.device)
        if self.columns is None:
            return
        self.kernels = mod.Chain([mod.Level(*v) for v in variables], *rest)
        width = np.append(layout.width[:layout.n].numpy(), 1).tolist()
        self.circuit = mod.Circuit(regions, terms, width, _most_columns(layout), self.columns, backend.device)

    def session(self, gates = None):
        """The kernels' side of a session's questions."""
        return self.circuit.session(self.kernels, self.columns)

    def large(self) -> int:
        """From how large a question on it is the passes' to answer (:data:`LARGE`)."""
        return LARGE

    def sweeps(self) -> bool:
        """Whether a session's questions are these kernels' (:meth:`.prefix.Chain.sweeps`)."""
        return self.columns is not None

    def gated(self) -> None:
        """No kernels under a session's gates (:meth:`.prefix.Chain.gated`)."""

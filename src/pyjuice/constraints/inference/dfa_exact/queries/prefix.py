"""
Decoding along prefixes of a PLAIN chain in a few launches a token (:class:`Chain`): a circuit of sums one under the other, each
over the products of a variable's Categorical input with the next sum, the variables in order from the root down -- an HMM, of any
number of latents, its sums dense or of some blocks alone.

What stands below a sum with nothing observed is the same for every sample and every query, and a decoder's session keeps it
(:mod:`.backend.plans`): its first query, by the passes over the layers, makes it. A sample that has a prefix and nothing after it
then needs the outsides of the next latents alone, which follow from the last token's (a :class:`Walk` keeps them), and its next
token's probabilities from those and what stands below. The kernels (``kernels/c/prefix.cu``) make the two, and the prefix's own
probability; the host plans nothing but which states of the automaton the samples are in.

A walk answers a session's conditionals of the token after every row's prefix, and the marginals of prefixes, all of one length,
wherever the values it reads are held; every other question, and the first one, is the passes'. The answers agree to float
rounding: the token tables are the ones the passes score with (bfloat16 at their default precision), the rest is fp32. A row adds
up to 1 as the passes' do, and a token that is the only one possible has all of it.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch

from pyjuice.nodes.distributions import Categorical

from ..kernels.score import score_group, score_tables
from ..kernels.transitions import enumerated_args
from .backend.forward import PRECISIONS
from .chain import _first_places, _one_to_one, live_moves

#: The walks serve where they can; off: the passes
ENABLED = True

#: The most latents times latents times samples of a sum that the walk's own kernel makes: more, and cuBLAS does, or, for a sum of some
#: blocks alone, the passes answer
LARGE = 1 << 27
#: The most numbers of a token table that the walk's own scoring kernel reads again, after once for its first eight samples (fewer,
#: of many latents): more, and the passes' scoring kernel, on tensor cores, does it, for the launches around it
SCORE_MOST = 1 << 27
LN2 = math.log(2.0)
_NONE = torch.Tensor()


def levels_of(root, n: int) -> Optional[list]:
    """``[(sum, the input nodes beside the next one)]`` from the root down, or None where the circuit is no such chain."""
    out, ns = [], root
    for t in range(n):
        if not ns.is_sum() or getattr(ns, "parameterization", None) is not None or len(ns.chs) != 1 or \
                torch.unique(ns.edge_ids, dim = 1).size(1) != ns.edge_ids.size(1):
            return None
        child, leaf, below = ns.chs[0], None, None
        if child.is_input():
            leaf = child
        elif child.is_prod():
            for k, c in enumerate(child.chs):
                if not _one_to_one(child, k):
                    return None
                if c.is_input() and leaf is None:
                    leaf = c
                elif c.is_sum() and below is None:
                    below = c
                else:
                    return None
        if leaf is None or type(leaf.dist) is not Categorical or getattr(leaf, "parameterization", None) is not None or \
                leaf.scope.to_list() != [t] or (below is None) != (t == n - 1):
            return None
        out.append((ns, leaf))
        ns = below
    return out


def length_of(missing: np.ndarray, targets: Optional[np.ndarray], candidates: Optional[torch.Tensor]) -> Optional[int]:
    """The length of the prefix that every row of a query observes (``missing``: bool [batch, n]), one length for all, from 1 on, if
    that is all they observe and the token after it all that is asked for (``targets``: bool [batch, n], or None for a marginal);
    else None."""
    n = missing.shape[1]
    p = int(n - missing[0].sum())
    if p == 0 or missing[:, :p].any() or not missing[:, p:].all():
        return None
    if targets is not None and (p == n or not targets[:, p].all() or int(targets.sum()) != len(targets)) or \
            candidates is not None and candidates.size(2) == 0:
        return None
    return p


def _in_a_row(first: np.ndarray, size: int) -> int:
    """Where a sum's blocks (``first``: where each begins, ``size`` numbers one) begin if there is one of every pair, one after the
    other, as the circuit keeps them; else -1."""
    at = first[0, 0] + size * np.arange(first.size).reshape(first.shape)
    return int(first[0, 0]) if first[0, 0] >= 0 and np.array_equal(first, at) else -1


class Chain:
    """
    A backend's circuit and automaton as the kernels read them.

    :ivar regions: every level's sum region (:attr:`~..backend.DFAExactBackend.sum_regions`; -1: the root's), whose values with
        nothing observed the kernels read, and ``intervals`` its number among the sum intervals (what is held:
        :meth:`~..state.State.prior_validity`)
    :ivar scattered: the most latents times latents of a sum that is no plain matrix
    """

    @staticmethod
    def of(backend) -> Optional["Chain"]:
        """The backend's, or None where its circuit or its automaton is not one for the kernels."""
        pc, layout = backend.pc, backend.layout
        if backend.translation is not None or not backend.satisfiable or backend.device.type != "cuda" or \
                pc.params.dtype != torch.float32 or pc.params.numel() >= 1 << 31 or layout.num_classes >= 1 << 15:
            return None
        kept = backend.structure.__dict__                               # (the circuit's: one for all its constraints)
        if "_plain_levels" not in kept:
            kept["_plain_levels"] = levels_of(pc.root_ns, layout.n)
        levels = kept["_plain_levels"]
        if levels is None or levels[0][0].num_nodes != 1:
            return None
        from ..kernels.c import get_prefix_module
        mod = get_prefix_module()
        if mod is None:
            return None
        prog = backend.program()
        layers, score = list(pc.input_layer_group), score_tables(prog)
        if any(layer.params.dtype != torch.float32 for layer in layers) or (score.group_of < 0).any():
            return None
        region = {first: r for r, (first, _, _) in enumerate(backend.sum_regions)}
        found, tables = [], {}
        for t, (ns, leaf) in enumerate(levels):
            N, k = leaf.num_nodes, next((k for k, layer in enumerate(layers) if leaf in layer.nodes), None)
            if N % 4 or N > mod.ROOM or ns.num_ch_nodes != N or k is None or t and min(ns.block_size, ns.ch_block_size) < 4:
                return None                                             # (the kernels read four numbers at a time)
            r = region.get(ns._output_ind_range[0], -1) if t else -1
            if t and (r < 0 or backend.sum_regions[r][1:] != (ns._output_ind_range[1], int(layout.width[t]))):
                return None                                             # (a node's values: one a column of the boundary)
            nodes = score.nodes[score.group_of[t]][t] + prog.input_start - leaf._output_ind_range[0]        # a token table's column's
            if not np.array_equal(nodes, np.arange(N)):
                return None                                             # (latents that share a distribution share a column)
            of, a = ns.get_source_ns(), leaf._output_ind_range[0] - layers[k]._output_ind_range[0]
            if of not in tables:
                first = _first_places(of)
                if t and (first[first >= 0] % 4).any():
                    return None
                tables[of] = torch.from_numpy(first).to(backend.device), _in_a_row(first, of.block_size * of.ch_block_size)
            found.append((tables[of][0], layers[k].s_pids[a:a + N].contiguous(), of.block_size, of.ch_block_size, ns.num_nodes, N, k, r,
                          tables[of][1]))
        moves = live_moves(layout, backend.device)
        return None if moves is None else Chain(backend, mod, found, score, moves[:4])

    def __init__(self, backend, mod, levels: list, score, moves: tuple):
        layout, classes, prog = backend.layout, backend.token_classes, backend.program()
        moves[3][-1] = torch.where(moves[3][-1] >= 0, 0, -1)             # (at the end the states, accepted all, are one column)
        tokens, tile_class = classes.class_tiles(32)
        self.regions = [level[7] for level in levels]
        self.scattered = max((level[4] * level[5] for level in levels[1:] if level[8] < 0), default = 0)
        self.intervals = [int(prog.reg_iv_np[r]) if r >= 0 else -1 for r in self.regions]
        self.score, self.n = score, layout.n
        self.kernels = mod.Chain([mod.Level(*level) for level in levels], torch.from_numpy(classes.host().copy()),
                                 tokens, tile_class, moves, (classes.stored_of_class >= 0).tolist())


class Walk:
    """A decoder session's prefixes as far as its queries have come."""

    def __init__(self, backend, chain: Chain):
        self.backend, self.chain, self.walk = backend, chain, chain.kernels.walk()

    def forget(self):
        """Drop what was made with the parameters as they were."""
        self.walk.forget()

    def ask(self, data: torch.Tensor, p: int, score: bool, precision: str, candidates: Optional[torch.Tensor] = None) -> Optional[tuple]:
        """
        ``(log p(evidence, constraint) [batch], the next token's natural logs)`` under the first ``p`` tokens of the rows ``data``
        (on the host; not ``score``: a marginal, no logs), or None where what stands below is not held.
        """
        chain, state, n = self.chain, self.backend.state, self.chain.n
        if not state._prior_kept or state._prior_valid is None or data.size(0) * chain.scattered > LARGE:
            return None
        table = state.prior_buffer()
        read = [t for t in ((p, p + 1) if score else (p,)) if t < n]
        if any(not state._prior_valid[chain.intervals[t]] or table["offset"][chain.regions[t]] < 0 for t in read):
            return None
        g = int(chain.score.group_of[p]) if score else None
        pc, dev = self.backend.pc, self.backend.device
        tokens = _NONE if g is None else state.token_table(g, chain.score.rows[g], precision)
        total, rows, of = self.walk.ask(pc.params, [layer.params for layer in pc.input_layer_group], data.numpy(), p, table["mars"],
                                        table["offset"], table["width"], tokens, _NONE if candidates is None else candidates, LARGE, SCORE_MOST)
        if of is not None:                                              # (`rows`: the class weights, `of`: which a class of a sample has)
            B, prog, masses = of.size(1), self.backend.program(), state.masses(None)
            out = torch.empty(B, tokens.size(0), device = dev)
            score_group(out, tokens, rows, of[0], chain.score.rows_t[g], masses.table, torch.arange(B, device = dev), self.backend.token_classes,
                        PRECISIONS[precision], torch.tensor([p], device = dev), enumerated_args(prog, masses), rep = of[1])
            rows = out
        return total * LN2, rows

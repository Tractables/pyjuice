"""
The questions of a decoder's session about a PLAIN chain in a few launches each (:class:`Chain`): a circuit of sums one under the other,
each over the products of a variable's Categorical input with the next sum, the variables in order from the root down -- an HMM, of any
number of latents, its sums dense or of some blocks alone.

Along prefixes (:class:`Walk`), under any automaton.
What stands below a sum with nothing observed is the same for every sample and every query, and a decoder's session keeps it
(:mod:`.backend.plans`): its first query, by the passes over the layers, makes it. A sample that has a prefix and nothing after it
then needs the outsides of the next latents alone, which follow from the last token's (a :class:`Walk` keeps them), and its next
token's probabilities from those and what stands below. The kernels (``kernels/c/prefix.cu``) make the two, and the prefix's own
probability; the host plans nothing but which states of the automaton the samples are in.

A walk answers a session's conditionals of the token after every row's prefix, and the marginals of prefixes, all of one length,
wherever the values it reads are held.

Any other question, and the first one (:class:`Sweep`): what is observed and what is asked for may be any variables, others for every row.
What stands above and below the latents under a query's evidence is made by one launch that walks along the chain both ways, over the
variables between what changed since the session's last question and what is asked for; the rest is kept, and what stands below with nothing
observed for the session. Under an automaton of at most 256 states at any boundary a few CTAs make a step of it (``kernels/c/sweep.cuh``);
under one of more, up to :data:`.wide.COLUMNS`, many do, each some states' (``kernels/c/wide.cuh``, :mod:`.wide`).

A chain's sums may be gated (:class:`pyjuice.parameterizations.BlockScale`). A session without gates is a plain one; one with gates asks everything of sweeps (:meth:`Chain.gated`), whose
steps weigh the sums' parameters by them. Gates of its own make what stands below a sample's alone, with nothing observed too.

What neither takes is the passes'. The answers agree to float rounding: the token tables are the ones the passes score with (bfloat16 at
their default precision), the rest is fp32. A row adds up to 1 as the passes' do, and a token that is the only one possible has all of it.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from pyjuice.nodes.distributions import Categorical
from pyjuice.parameterizations import BlockScale
from pyjuice.utils.fast_inference import param_copies_allowed

from ..kernels.score import score_group, score_tables
from ..kernels.transitions import enumerated_args
from .backend.forward import PRECISIONS
from . import wide
from .chain import _column_steps, _first_places, _most_columns, _one_to_one, _same_sets, _steps, live_moves

#: The walks serve where they can; off: the passes
ENABLED = True

#: The most latents times latents times samples of a sum that the walk's own kernel makes: more, and cuBLAS does, or, for a sum of some
#: blocks alone, the passes answer
LARGE = 1 << 27
#: The most numbers of a token table that the walk's own scoring kernel reads again, after once for its first eight samples (fewer,
#: of many latents): more, and the passes' scoring kernel, on tensor cores, does it, for the launches around it
SCORE_MOST = 1 << 27
#: The most latents times latents times rows (a sample's columns) of a sum that a sweep makes: of more the passes' kernels, which read a sum's
#: parameters once for more rows, are as fast
SWEEP_LARGE = 1 << 30
#: ... and the most of all its sums together under an automaton of many columns (:mod:`.wide`)
WIDE_LARGE = 1 << 37
#: The most entries of the tables of an automaton that a sweep steps by (a state's or a boundary's columns times classes), and the share of the device's memory
#: that the values of its queries may take
TABLES, SHARE = 1 << 25, 1 / 8
_NONE = torch.Tensor()


def levels_of(root, n: int) -> Optional[list]:
    """``[(sum, the input nodes beside the next one)]`` from the root down, or None where the circuit is no such chain. A sum may be gated."""
    out, ns = [], root
    for t in range(n):
        if not ns.is_sum() or type(getattr(ns, "parameterization", None)) not in (type(None), BlockScale) or len(ns.chs) != 1 or \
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
    :ivar gates: per level None, or of a gated sum the number of its layer among the gated ones, where its gates begin in a session's rows of them (:class:`~..external_params.block_scale.Cells`),
        how many a node gate has, and how many nodes and children one is for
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
            N, emission = leaf.num_nodes, emission_of(leaf, t, layers, score, prog, mod)
            if emission is None or ns.num_ch_nodes != N or t and min(ns.block_size, ns.ch_block_size) < 4:
                return None                                             # (the kernels read four numbers at a time)
            r = region.get(ns._output_ind_range[0], -1) if t else -1
            if t and (r < 0 or backend.sum_regions[r][1:] != (ns._output_ind_range[1], int(layout.width[t]))):
                return None                                             # (a node's values: one a column of the boundary)
            (k, at, begin, even), of = emission, ns.get_source_ns()
            if of not in tables:
                first = _first_places(of)
                if t and (first[first >= 0] % 4).any():
                    return None
                tables[of] = torch.from_numpy(first).to(backend.device), _in_a_row(first, of.block_size * of.ch_block_size)
            found.append((tables[of][0], at, of.block_size, of.ch_block_size, ns.num_nodes, N, k, r, tables[of][1], begin, even))
        moves = live_moves(layout, backend.device)
        return None if moves is None else Chain(backend, mod, found, score, moves, [_gate_of(ns, prog.gate_cells) for ns, _ in levels])

    def __init__(self, backend, mod, levels: list, score, moves: tuple, gates: list):
        layout, prog = backend.layout, backend.program()
        self.regions = [level[7] for level in levels]
        self.scattered = max((level[4] * level[5] for level in levels[1:] if level[8] < 0), default = 0)
        self.intervals = [int(prog.reg_iv_np[r]) if r >= 0 else -1 for r in self.regions]
        self.score, self.n, self.gates = score, layout.n, gates
        self._levels, self._device, self._gated = levels, backend.device, None
        self._rest, self._tables = automaton_of(backend, moves, mod.COLUMNS if all(level[10] > 0 for level in levels) else 0)       # (a session's other questions: a sweep's, where the automaton is one for it)
        self.kernels, self.columns = self._of(mod)
        self._backend_of_wide, self._wide = (backend, moves) if self._tables is None and all(level[10] > 0 for level in levels) else None, None

    def _of(self, mod, plain: bool = True) -> tuple:
        """The circuit and the automaton, and its columns (None: they are too many), as the kernels of ``mod`` hold them."""
        levels = [mod.Level(*level) for level in self._levels]
        for level, gate in zip(levels, self.gates):
            if gate is not None:
                level.gate(*gate[1:])
        return mod.Chain(levels, *self._rest), None if self._tables is None or not plain else mod.Columns(*self._tables, self._device)

    def session(self, gates = None):
        """The kernels' side of a session's questions of any kind (``gates``: under a session's)."""
        if gates is None and self.columns is None:
            kernels, table = self.wide()
            return table.session(kernels)
        kernels, columns = (self.kernels, self.columns) if gates is None else self.gated()
        return kernels.sweep(columns)

    def large(self) -> int:
        """From how large a question on it is the passes' to answer (:data:`SWEEP_LARGE`, :data:`WIDE_LARGE`)."""
        return SWEEP_LARGE if self.columns is not None else WIDE_LARGE

    def sweeps(self) -> bool:
        """Whether a session's other questions than those of a prefix are a sweep's."""
        return self.columns is not None or self.wide() is not None

    def gated(self) -> Optional[tuple]:
        """The same for sweeps under a session's gates, whose kernels are a module of their own (made at the first), or None: no such module, or no sweeps."""
        if self._gated is None:
            from ..kernels.c import get_prefix_module
            mod = None if self._tables is None else get_prefix_module(gated = True)
            self._gated = (None if mod is None else self._of(mod),)
        return self._gated[0]


    def wide(self) -> Optional[tuple]:
        """The kernels of sweeps under an automaton of more columns than :attr:`columns` may have, and the automaton as they read it (a module of their own; made at the first), or None."""
        if self._wide is None:
            from ..kernels.c import get_prefix_module
            tables, mod = None, None
            if self._backend_of_wide is not None and _most_columns(self._backend_of_wide[0].layout) <= wide.COLUMNS:
                mod = get_prefix_module(wide = True)
            if mod is not None:
                backend, moves = self._backend_of_wide
                tables = wide.tables_of(backend.layout, backend.token_classes, [a.numpy() for a in moves], mod.MANY)
            self._wide = (None if tables is None else (self._of(mod, plain = False)[0], mod.Table(*tables, self._device)),)
            self._backend_of_wide = None
        return self._wide[0]


def emission_of(leaf, t: int, layers: list, score, prog, mod) -> Optional[tuple]:
    """An input node group's distributions as the kernels read them -- its layer's number, where each begins among the layer's parameters, where the first does and how far on
    the next one's (0: they do not lie evenly) --, or None: not a Categorical group of a multiple of four nodes whose distributions are variable ``t``'s token table, column by column."""
    N, k = leaf.num_nodes, next((k for k, layer in enumerate(layers) if leaf in layer.nodes), None)
    if N % 4 or N > mod.ROOM or k is None:
        return None
    nodes = score.nodes[score.group_of[t]][t] + prog.input_start - leaf._output_ind_range[0]        # a token table's column's
    if not np.array_equal(nodes, np.arange(N)):
        return None                                                     # (latents that share a distribution share a column)
    a = leaf._output_ind_range[0] - layers[k]._output_ind_range[0]
    at = layers[k].s_pids[a:a + N].contiguous()
    begins = at.cpu().numpy()
    even = int(begins[1] - begins[0]) if N > 1 and np.array_equal(begins, begins[0] + (begins[1] - begins[0]) * np.arange(N)) else 0
    return k, at, int(begins[0]), even


def automaton_of(backend, moves: tuple, most: int) -> tuple:
    """What the kernels' ``Chain`` is told of a backend's automaton after its levels (``moves``: :func:`~.chain.live_moves`'), and :func:`_by_columns`' tables, or None: more than ``most`` columns."""
    classes = backend.token_classes
    *moves, states = moves
    moves[3][-1] = torch.where(moves[3][-1] >= 0, 0, -1)                 # (at the end the states, accepted all, are one column)
    tokens, tile_class = classes.class_tiles(32)
    rest = torch.from_numpy(classes.host().copy()), tokens, tile_class, moves, (classes.stored_of_class >= 0).tolist()
    return rest, None if not most else _by_columns(backend.layout, classes, [a.numpy() for a in (*moves, states)], most)


def _gate_of(ns, cells) -> Optional[tuple]:
    """What :attr:`Chain.gates` says of a sum."""
    if getattr(ns, "parameterization", None) is None:
        return None
    owner = ns.parameterization.storage_owner(ns)
    return next(k for k, layer in enumerate(cells.layers) if ns in layer.nodes), cells.base[owner], cells.shape[owner][1], *ns.parameterization.gate_sizes(ns)


def _one_step_at_the_end(columns: np.ndarray, steps: np.ndarray, member: np.ndarray) -> tuple:
    """The steps (:func:`~.chain._column_steps`) with those of the last variable, which lead to one column, the accepted states', made one a column: by the classes of all of them together,
    a set more (``member`` [sets, classes])."""
    base, last, ends, more, known = int(columns[-1, 0]), columns[-1].copy(), [], [], {}
    for q in range(last.size - 1):
        columns[-1, q] = base + len(ends)
        of = steps[last[q]:last[q + 1]] & 0xffff
        if of.size > 1:
            row = member[of].any(axis = 0)
            k = known.setdefault(row.tobytes(), member.shape[0] + len(more))
            if k == member.shape[0] + len(more):
                more.append(row)
            ends.append(k)
        elif of.size:
            ends.append(int(of[0]))
    columns[-1, -1] = base + len(ends)
    return columns, np.append(steps[:base], np.asarray(ends, dtype = steps.dtype)), np.concatenate([member, np.stack(more)]) if more else member


def _by_columns(layout, classes, moves: list, most: int) -> Optional[tuple]:
    """
    An automaton of at most ``most`` columns at any boundary as a sweep steps along it (``moves``: :func:`~.chain.live_moves`'), on the host, or None: too many of
    them, or tables of more than :data:`TABLES` entries.

    :returns: ``columns`` int64 [n, W + 1] and ``steps`` int32 (:func:`~.chain._column_steps`: every column's next ones, each by a set of classes); ``jump`` int16
        [n, signs, W], the next column of every one after a class of a SIGN (-1: none) -- the classes that lead on alike from every state --, and ``sign`` int16
        [classes]; the classes of the sets, then of the signs, ``ptr`` int32 [sets + signs + 1] and ``items`` int32: a class's column of the class masses, or -1 - its only token
    """
    first, kinds, to, place, states = moves
    n, W, C, S = layout.n, _most_columns(layout), layout.num_classes, first.size - 1            # (the last state: the dead one)
    if W > most or C >= 1 << 15 or max(S, n * W) * C > TABLES:
        return None
    after = np.full((S, C), S - 1, dtype = np.int64)
    after[np.repeat(np.arange(S), np.diff(first)), kinds] = to
    _, one, sign = np.unique(after, axis = 1, return_index = True, return_inverse = True)
    jump = place[np.arange(1, n + 1)[:, None, None], after[states[:n, :W]][:, :, one]].transpose(0, 2, 1)
    ptr, nxt, sig, count, step = _steps(first, kinds, to, np.random.default_rng(0).integers(1, 1 << 61, C, dtype = np.int64))
    _, one, number = np.unique(sig, return_index = True, return_inverse = True)
    if one.size >= (1 << 16) - 1:
        return None
    member, same = _same_sets(kinds, step, count, number, one, C)
    if not same:                                                         # (two sets of one sum: as good as impossible)
        return None
    columns, steps = _column_steps(states, place, np.append(layout.width[:n].numpy(), 1), ptr, nxt, number, W)
    columns, steps, member = _one_step_at_the_end(columns, steps, member)
    if member.shape[0] >= (1 << 16) - 1:
        return None
    k, c = np.nonzero(member)
    sign, stored, token = sign.reshape(-1), classes.stored_of_class.cpu().numpy(), np.zeros(C, dtype = np.int64)
    token[classes.host()] = np.arange(classes.host().size)
    item, sizes = np.where(stored >= 0, stored, -1 - token), np.append(np.bincount(k, minlength = member.shape[0]), np.bincount(sign, minlength = jump.shape[1]))
    tables = columns, steps.astype(np.int32), jump.astype(np.int16), sign.astype(np.int16), np.append(0, np.cumsum(sizes)).astype(np.int32), \
        np.append(item[c], item[np.argsort(sign, kind = "stable")]).astype(np.int32)
    return tuple(torch.from_numpy(np.ascontiguousarray(t)) for t in tables)


class Sweep:
    """A decoder session's questions of any kind, and what is kept of the last one's values (``chain``: a :class:`Chain`, or a circuit of another shape, :class:`~.regions.Circuit`; ``budget``: the
    bytes it may take, or None; ``gates``: None, or the session's, :class:`~..external_params.block_scale.SessionGates`, of a chain that has the kernels for them: :meth:`Chain.gated`)."""

    def __init__(self, backend, chain: Chain, budget: Optional[int] = None, gates = None):
        self.backend, self.chain, self.sweep, self.gates = backend, chain, chain.session(gates), gates
        self.room = SHARE * torch.cuda.get_device_properties(backend.device).total_memory
        self.room = self.room if budget is None else min(self.room, budget)
        self.groups, self.masses, self.tables = len(chain.score.rows), None, {}         # tables: the token tables made, by precision and group

    def forget(self):
        """Drop what was made with the parameters as they were."""
        self.sweep.forget()
        self.masses, self.tables = None, {}

    def _bind(self):
        score, pc = self.chain.score, self.backend.pc
        self.masses = self.backend.state.masses(None)
        self.sweep.bind(pc.params, [layer.params for layer in pc.input_layer_group], self.masses.table, score.rows_t, score.group_of.tolist(), self.chain.large(), SCORE_MOST,
                        self.room)
        if self.gates is not None:
            self.sweep.gate(self.gates.values, [gate is not None and bool(self.gates.layers[gate[0]]) for gate in self.chain.gates])

    def _tables(self, asked: torch.Tensor, precision: str) -> list:
        """The token tables of the groups of variables that are asked for (:data:`_NONE`: another's); a session that keeps its tables builds one once."""
        tables = self.tables.get(precision)
        if tables is None or not param_copies_allowed():
            tables = self.tables[precision] = [_NONE] * self.groups
        if any(t is _NONE for t in tables):
            score = self.chain.score
            for g in np.unique(score.group_of[asked.numpy().any(axis = 0)]).tolist():
                if tables[g] is _NONE:
                    tables[g] = self.backend.state.token_table(g, score.rows[g], precision)
        return tables

    def answer(self, data: torch.Tensor, missing: torch.Tensor, asked: Optional[torch.Tensor], precision: str, candidates: Optional[torch.Tensor] = None, whole: bool = True) -> Optional[tuple]:
        """``(log p(evidence, constraint) by row, the natural logs of the tokens of every variable that is asked for)`` (``missing``, ``asked``: bool [batch, n], on the host, or None for a
        marginal: a row a sample, and no logs; ``whole``: whether the first is wanted), or None: too large a question, or one about what is observed."""
        if self.masses is None:
            self._bind()
        tables = [] if asked is None else self._tables(asked, precision)
        out = self.sweep.answer(data, missing, _NONE if asked is None else asked, tables, _NONE if candidates is None else candidates, whole)
        if out is None:
            return None
        total, rows, of = out
        if of is not None:                                              # (`rows`: the vectors by the classes' signs, `of`: which a class of a row has)
            score, dev, at = self.chain.score, self.backend.device, np.nonzero(asked.numpy())[1]
            R, g = of.size(1), int(score.group_of[at[0]])
            out = torch.empty(R, tables[g].size(0), device = dev)
            score_group(out, tables[g], rows, of[0], score.rows_t[g], self.masses.table, torch.arange(R, device = dev), self.backend.token_classes, PRECISIONS[precision],
                        torch.from_numpy(at).to(dev), enumerated_args(self.backend.program(), self.masses), rep = of[1])
            rows = out
        return total, rows


class Walk:
    """A decoder session's prefixes as far as its queries have come."""

    def __init__(self, backend, chain: Chain):
        self.backend, self.chain, self.walk, self.bound = backend, chain, chain.kernels.walk(), False

    def forget(self):
        """Drop what was made with the parameters as they were."""
        self.walk.forget()
        self.bound = False

    def ask(self, data: torch.Tensor, p: int, score: bool, precision: str, candidates: Optional[torch.Tensor] = None, whole: bool = True) -> Optional[tuple]:
        """
        ``(log p(evidence, constraint) [batch], the next token's natural logs)`` under the first ``p`` tokens of the rows ``data``
        (on the host; not ``score``: a marginal, no logs; ``whole``: whether the first is wanted), or None where what stands below is not held.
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
        if not self.bound:
            self.walk.bind(pc.params, [layer.params for layer in pc.input_layer_group])
            self.bound = True
        tokens = _NONE if g is None else state.token_table(g, chain.score.rows[g], precision)
        total, rows, of = self.walk.ask(data.numpy(), p, table["mars"], table["offset"], table["width"], tokens, _NONE if candidates is None else candidates, LARGE,
                                        SCORE_MOST, whole)
        if of is not None:                                              # (`rows`: the class weights, `of`: which a class of a sample has)
            B, prog, masses = of.size(1), self.backend.program(), state.masses(None)
            out = torch.empty(B, tokens.size(0), device = dev)
            score_group(out, tokens, rows, of[0], chain.score.rows_t[g], masses.table, torch.arange(B, device = dev), self.backend.token_classes,
                        PRECISIONS[precision], torch.tensor([p], device = dev), enumerated_args(prog, masses), rep = of[1])
            rows = out
        return total, rows

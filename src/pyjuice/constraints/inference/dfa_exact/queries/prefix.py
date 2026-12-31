"""
The questions of a decoder's session about a PLAIN chain in a few launches each (:class:`Chain`): a circuit of sums one under the other,
each over the products of a variable's Categorical input with the next sum, the variables in order from the root down -- an HMM, of any
number of latents, its sums dense or of some blocks alone.

Along prefixes (:class:`Walk`), under any automaton.
What stands below a sum with nothing observed is the same for every sample and every query, and a decoder's session keeps it: its
first query makes it, one by the passes over the layers (:mod:`.backend.plans`), or, under an automaton of more columns than any sweeps
take, a launch by the automaton's states (:class:`Below`, :mod:`.far`). A sample that has a prefix and nothing after it
then needs the outsides of the next latents alone, which follow from the last token's (a :class:`Walk` keeps them), and its next
token's probabilities from those and what stands below. The kernels (``kernels/c/prefix.cu``) make the two, and the prefix's own
probability; the host plans nothing but which states of the automaton the samples are in.

A walk answers a session's conditionals of the token after every row's prefix, and the marginals of prefixes, all of one length,
wherever the values it reads are held.

Any other question, and the first one (:class:`Sweep`): what is observed and what is asked for may be any variables, others for every row.
What stands above and below the latents under a query's evidence is made by one launch that walks along the chain both ways, over the
variables between what changed since the session's last question and what is asked for; the rest is kept, and what stands below with nothing
observed for the session. Under an automaton of at most :data:`NARROW` states at any boundary, or, of more than :data:`LIGHT` latents, of as many as
these kernels can, a few CTAs make a step of it (``kernels/c/sweep.cuh``); under one of more, up to :data:`.wide.COLUMNS`, many do, each some states'
(``kernels/c/wide.cuh``, :mod:`.wide`). Under one of still more the passes answer it.

A chain's sums may be gated (:class:`pyjuice.parameterizations.BlockScale`), or low-rank (:mod:`..external_params.low_rank`: gated ones here, a gate a pair of latents). A session without gates is a plain one; one with gates asks
everything of sweeps (:meth:`Chain.gated`), of a few CTAs or of many as well (:data:`ALONE`), whose steps weigh the sums' parameters by them. Gates of its own make what stands below a sample's alone, with nothing observed too. So do the weights that a session gives the tokens (soft evidence: :mod:`.weighed`, ``kernels/c/evidence.cuh``), by the same kernels, beside gates or none.

Tokens are scored straight from the parameters where their latents are few, or a variable's are its own and it is asked for the first times, else from the token tables the passes score with (:class:`Tokens`).

What neither takes is the passes'. The answers agree to the rounding of the token tables (bfloat16 at the passes' default precision), all else is fp32. A row adds up to 1 as the passes' do, and a token
that is the only one possible has all of it.
"""

from __future__ import annotations

import functools
from typing import Optional

import numpy as np
import torch

from pyjuice.nodes.distributions import Categorical, SoftEvidenceCategorical
from pyjuice.parameterizations import BlockScale
from pyjuice.utils.fast_inference import param_copies_allowed

from ..compiled.circuit import circuit_rows
from ..compiled.program import circuit_of
from ..kernels.score import SetMasses, circuit_scores, score_group, short_lists
from ..kernels.transitions import enumerated_args
from .backend.forward import PRECISIONS
from . import automaton, far, wide
from .chain import _first_places, _one_to_one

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
#: ... under a session's gates, or weights of its tokens. MEASURED, 1,024 latents, 107 columns, 32 variables, own gates (first question / a token left to right, ms): 16 samples by the passes 9.0, 0.80, by the kernels 8.0, 0.43;
#: 32 samples 12.5, 0.78 against 14.8, 0.50
GATED_LARGE = 3 << 30
#: ... and the most of all its sums together under an automaton of many columns (:mod:`.wide`)
WIDE_LARGE = 1 << 37
#: The most columns of an automaton whose sweeps a few CTAs make, a step after another; of more, many do (:mod:`.wide`): at a session's first question, which makes every level with nothing observed, they
#: need less time by far, for a token after a prefix some 4 us more. MEASURED, 64 latents, a sample, a function call's schema (first question, a token left to right, one in any order, us): 73 columns 725, 73,
#: 88 by the few against 467, 79, 100; 112 columns 2,439, 76, 138 against 650, 80, 162; 147 columns 3,081, 72, 631 against 559, 76, 188. 256 latents, 88 columns 1,034, 81, 124 against 673, 84, 120
#: Of more latents than :data:`LIGHT` a few make them all: what the many save at the first question they lose again on the tokens. 107 columns, 32 variables (first question, left to right, any order; in
#: brackets eight samples): 512 latents 1,580, 151, 192 (1,615, 179, 285) against 1,134, 156, 201 (1,149, 186, 333); 1,024 latents 2,389, 257, 311 (2,433, 291, 473) against 2,002, 266, 349 (2,030, 321, 598)
#: (first questions as they were before both had ``pf_free_kernel``, ``kernels/c/free.cuh``)
NARROW, LIGHT = 80, 256
#: ... and of a session under gates, or weights of its tokens, whose first question makes all of its values, a few where there are at most so many latents, which a CTA takes alone: many are told more. MEASURED, own gates, 107 columns,
#: a sample (a new session's string, its first question, a token left to right, one in any order, us): 64 latents 215, 274, 50, 87 by the few against 262, 307, 54, 96; 128 latents 282, 315, 60, 128 against 273, 333, 61, 108;
#: 256 latents 284, 520, 77, 147 against 284, 530, 80, 127
ALONE = 64
#: The most variables of all its samples together that a call outside of a session is about for the kernels to answer: the host tells them every sample's steps, one by one, and of more the passes, to which a sample more
#: is a row more, take less time. MEASURED, 107 columns, 32 variables, whole strings / a prefix / a conditional (ms, by the passes against the kernels): 64 latents, 256 samples 0.94, 1.72, 2.52 against 0.68, 0.53, 1.27,
#: 512 samples 1.10, 1.92, 3.38 against 1.28, 0.91, 2.37; 1,024 latents, 256 samples 2.98, 3.47, 5.53 against 2.21, 2.66, 5.27, 512 samples 4.27, 4.12, 7.33 against 4.27, 4.48, 9.53
ONCE = 1 << 13
#: The most entries of the tables of an automaton that a sweep steps by (a state's or a boundary's columns times classes), and the share of the device's memory
#: that the values of its queries may take
TABLES, SHARE = 1 << 25, 1 / 8
#: The most latents whose tokens' probabilities the kernels always read straight from the parameters, not from a copy by token (:meth:`~..state.State.token_table`); of more, how often those of a variable that
#: shares them with no other, before it has a copy: this costs about as much as reading it for three questions, and in a text from left to right there is one. MEASURED (RTX PRO 6000, 151,936 tokens nearly all
#: possible, us, straight / from a bf16 copy, which takes 37 to make at 64 latents): 64 latents 10 / 27, eight samples 19 / 37; 128 latents 14 / 27, 31 / 39; 256 latents 106 / 31, 176 / 52
STRAIGHT, OFTEN = 128, 3
_NONE, _EMPTY = torch.Tensor(), np.empty(0, dtype = np.int64)
#: The input nodes that the kernels read: their parameters are a Categorical's; the tokens of the second a session may weigh (:mod:`.weighed`)
INPUTS = (Categorical, SoftEvidenceCategorical)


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
        if leaf is None or type(leaf.dist) not in INPUTS or getattr(leaf, "parameterization", None) is not None or \
                leaf.scope.to_list() != [t] or (below is None) != (t == n - 1):
            return None
        out.append((ns, leaf))
        ns = below
    return out


def length_of(missing: np.ndarray, targets: Optional[np.ndarray], candidates: Optional[torch.Tensor], least: int = 1) -> Optional[int]:
    """The length of the prefix that every row of a query observes (``missing``: bool [batch, n]), one length for all, from ``least`` on, if
    that is all they observe and the token after it all that is asked for (``targets``: bool [batch, n], or None for a marginal);
    else None."""
    n = missing.shape[1]
    p = int(n - missing[0].sum())
    if p < least or np.count_nonzero(missing) != missing.shape[0] * (missing.shape[1] - p) or np.count_nonzero(missing[:, :p]):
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


class Levels:
    """
    A plain chain's circuit as the kernels read it, whatever the automaton (:meth:`of`: kept with the circuit).

    :ivar levels: per level what the kernels' ``Level`` is told
    :ivar score: the circuit's :class:`~..kernels.score.ScoreTables`
    :ivar regions: every level's sum region (:attr:`~..backend.DFAExactBackend.sum_regions`; -1: the root's), whose values with
        nothing observed the walk's kernels read, and ``intervals`` its number among the sum intervals (what is held:
        :meth:`~..state.State.prior_validity`)
    :ivar scattered: the most latents times latents of a sum that is no plain matrix
    :ivar even: whether every variable's distributions lie evenly among the parameters, one a latent (what the sweeps need)
    :ivar gates: per level None, or of a gated sum the number of its layer among the gated ones, where its gates begin in a session's rows of them (:class:`~..external_params.block_scale.Cells`),
        how many a node gate has, and how many nodes and children one is for
    """

    @staticmethod
    def of(backend, room: int) -> Optional["Levels"]:
        """The backend's, or None where its circuit is not one for the kernels (of groups of at most ``room`` latents)."""
        return backend.structure.kept("plain chain", backend.device, lambda: Levels._made(backend, room))

    @staticmethod
    def _made(backend, room: int) -> Optional["Levels"]:
        pc, n = backend.pc, backend.n
        found = levels_of(pc.root_ns, n)
        if found is None or found[0][0].num_nodes != 1:
            return None
        circuit, rows, layers = circuit_of(backend), circuit_rows(backend.structure, pc).sum_rows, list(pc.input_layer_group)
        score = circuit_scores(circuit, backend.state.class_mass_rows()[2])
        if (score.group_of < 0).any():
            return None
        region, levels, tables = {first: r for r, first in enumerate(rows[:, 0].tolist())}, [], {}
        for t, (ns, leaf) in enumerate(found):
            N, emission = leaf.num_nodes, emission_of(leaf, t, layers, score, circuit.rows.input_range[0], room)
            if emission is None or ns.num_ch_nodes != N or t and min(ns.block_size, ns.ch_block_size) < 4:
                return None                                             # (the kernels read four numbers at a time)
            r = region.get(ns._output_ind_range[0], -1) if t else -1
            if t and (r < 0 or rows[r, 1] != ns._output_ind_range[1]):
                return None
            (k, at, begin, even), of = emission, ns.get_source_ns()
            if of not in tables:
                first = _first_places(of)
                if t and (first[first >= 0] % 4).any():
                    return None
                tables[of] = torch.from_numpy(first).to(backend.device), _in_a_row(first, of.block_size * of.ch_block_size)
            levels.append((tables[of][0], at, of.block_size, of.ch_block_size, ns.num_nodes, N, k, r, tables[of][1], begin, even))
        return Levels(circuit, levels, score, [_gate_of(ns, circuit.attrs["gate_cells"]) for ns, _ in found])

    def __init__(self, circuit, levels: list, score, gates: list):
        self.levels, self.score, self.gates, self.regions = levels, score, gates, [level[7] for level in levels]
        self.intervals = [int(circuit.attrs["reg_iv_np"][r]) if r >= 0 else -1 for r in self.regions]
        self.scattered = max((level[4] * level[5] for level in levels[1:] if level[8] < 0), default = 0)
        self.even = all(level[10] > 0 for level in levels)


class Chain:
    """A backend's circuit (its :class:`Levels`, whose attributes are this one's) and automaton as the kernels read them."""

    @staticmethod
    def of(backend) -> Optional["Chain"]:
        """The backend's, or None where its circuit or its automaton is not one for the kernels."""
        pc, layout = backend.pc, backend.layout
        if backend.translation is not None and backend.translation.tables or not backend.satisfiable or backend.device.type != "cuda" or pc.params.numel() >= 1 << 31 or layout.num_classes >= 1 << 15 or \
                any(of.params.dtype != torch.float32 for of in (pc, *pc.input_layer_group)):
            return None
        from ..kernels.c import get_prefix_module
        mod = get_prefix_module()
        circuit = None if mod is None else Levels.of(backend, mod.ROOM)
        moves = None if circuit is None else automaton.live_moves(layout)
        chain = None if moves is None else Chain(backend, mod, circuit, moves)
        return chain if not layout.anywhere or chain is None or chain.sweeps() else None                    # (a walk begins at the initial state)

    def __init__(self, backend, mod, circuit: Levels, moves: tuple):
        self.score, self.regions, self.intervals, self.scattered, self.gates = circuit.score, circuit.regions, circuit.intervals, circuit.scattered, circuit.gates
        self.n, self._levels, self._device, self._even = backend.n, circuit.levels, backend.device, circuit.even
        self._automaton, self._rest = (backend.layout, backend.token_classes, moves), automaton_of(backend, moves)
        self._module, self.kernels = mod, self._of(mod)
        self._few = self._many = self._columns = self._wide = self._gated = self._far = None      # (each made when first asked for)

    @property
    def columns(self):
        """The automaton by its columns, as the kernels of a plain session's sweeps read it that a few CTAs make, or None: those many do (:meth:`wide`), or none."""
        if self._columns is None:
            self._columns = (self._by_columns(self._module) if self._by_a_few() or self.wide() is None else None,)
        return self._columns[0]

    def _by_a_few(self, under = None) -> bool:
        """Whether a few CTAs make a sweep, rather than many: :data:`NARROW`, :data:`LIGHT` (``under`` gates, or weights: :data:`ALONE`)."""
        most, latents = automaton.most_columns(self._automaton[0]), max(level[5] for level in self._levels)
        return most <= self._module.COLUMNS and (most <= NARROW or latents > LIGHT or under is not None and latents <= ALONE)

    def _of(self, mod):
        """The circuit and the automaton as the kernels of ``mod`` hold them."""
        levels = [mod.Level(*level) for level in self._levels]
        for level, gate in zip(levels, self.gates):
            if gate is not None:
                level.gate(*gate[1:])
        return mod.Chain(levels, *self._rest)

    def _by_columns(self, mod):
        """The automaton by its columns (:func:`by_columns`) as the kernels of ``mod`` hold it, or None: they are too many, or no such sweeps for the circuit."""
        if self._few is None:
            self._few = (by_columns(*self._automaton, self._module.COLUMNS) if self._even else None,)
        return None if self._few[0] is None else mod.Columns(*self._few[0], self._device)

    def lies_evenly(self, t: int) -> bool:
        """Whether variable ``t``'s distributions lie evenly among the parameters."""
        return self._levels[t][10] > 0

    def session(self, under = None):
        """The kernels' side of a session's questions of any kind (``under``: what they are weighed by, the session's gates, or the weights of its tokens, soft evidence; None: nothing)."""
        kernels, automaton = self.gated() if under is not None else self.wide() if self.columns is None else (self.kernels, self.columns)
        return automaton.session(kernels) if self.lists(under) == "wide" else kernels.sweep(automaton)

    def large(self, under = None) -> int:
        """From how large a question on it is the passes' to answer (:data:`SWEEP_LARGE`, :data:`GATED_LARGE`, :data:`WIDE_LARGE`)."""
        return WIDE_LARGE if self.lists(under) == "wide" else SWEEP_LARGE if under is None else GATED_LARGE

    def share(self, under = None) -> float:
        """The share of the device's memory that the values of a session's questions may take (:data:`SHARE`)."""
        return SHARE

    def once(self, samples: int) -> bool:
        """Whether a call outside of a session about so many samples is these kernels' (:data:`ONCE`)."""
        return samples * self.n <= ONCE

    def sweeps(self, under = None) -> bool:
        """Whether a session's other questions than those of a prefix are a sweep's (``under``: as :meth:`session`'s)."""
        return self.gated() is not None if under is not None else self.columns is not None or self.wide() is not None

    def gated(self) -> Optional[tuple]:
        """The kernels of sweeps under a session's gates, or its soft evidence, and the automaton as they read it, or None: no such module, or no sweeps. Modules of their own (made at the first): of few columns, or of many."""
        if self._gated is None:
            from ..kernels.c import get_prefix_module
            for few in (True, False) if self._by_a_few(True) else (False, True):
                mod = get_prefix_module(gated = True, wide = not few) if self._even else None
                there = None if mod is None else self._by_columns(mod) if few else self._by_many(mod)
                self._gated = None if there is None else (self._of(mod), there), "few" if few else "wide"
                if there is not None:
                    break
        return self._gated[0]

    def lists(self, under = None) -> str:
        """Which of the automaton's lists of classes a session's kernels read (:func:`~..kernels.score.short_lists`' ``kind``)."""
        if under is not None:
            self.gated()
            return self._gated[1]
        return "wide" if self.columns is None else "few"

    def far(self) -> Optional[far.Far]:
        """The automaton by its states (:mod:`.far`), where it has more columns than any sweeps take, or None."""
        if self._far is None:
            self._far = (None if not self._even or self.sweeps() else far.Far.of(self, *self._automaton, self._device),)
        return self._far[0]

    def wide(self) -> Optional[tuple]:
        """The kernels of sweeps that many CTAs make, and the automaton as they read it (:mod:`.wide`; a module of their own, made at the first), or None: no such module, more columns than :data:`.wide.COLUMNS`,
        or no sweeps."""
        if self._wide is None:
            from ..kernels.c import get_prefix_module
            mod = get_prefix_module(wide = True) if self._even and automaton.most_columns(self._automaton[0]) <= wide.COLUMNS else None
            table = None if mod is None else self._by_many(mod)
            self._wide = (None if table is None else (self._of(mod), table),)
        return self._wide[0]

    def _by_many(self, mod):
        """The automaton as the kernels of ``mod`` for many columns hold it (:func:`.wide.tables_of`), or None: they are too many, or too large the tables."""
        if self._many is None:
            tables = wide.tables_of(*self._automaton, mod.MANY) if automaton.most_columns(self._automaton[0]) <= wide.COLUMNS else None
            if tables is not None:                                      # (its class sets' lists, the longest as columns of a table)
                tables = (*tables[:7], *short_lists(self._automaton[1], "wide", tables[1], tables[2], *tables[7:9]), *tables[9:])
            self._many = (tables,)
        return None if self._many[0] is None else mod.Table(*self._many[0], self._device)


def emission_of(leaf, t: int, layers: list, score, input_start: int, room: int) -> Optional[tuple]:
    """An input node group's distributions as the kernels read them -- its layer's number, where each begins among the layer's parameters, where the first does and how far on
    the next one's (0: they do not lie evenly) --, or None: not a Categorical group of a multiple of four nodes whose distributions are variable ``t``'s token table, column by column."""
    N, k = leaf.num_nodes, next((k for k, layer in enumerate(layers) if leaf in layer.nodes), None)
    if N % 4 or N > room or k is None:
        return None
    nodes = score.nodes[score.group_of[t]][t] + input_start - leaf._output_ind_range[0]        # a token table's column's
    if not np.array_equal(nodes, np.arange(N)):
        return None                                                     # (latents that share a distribution share a column)
    a = leaf._output_ind_range[0] - layers[k]._output_ind_range[0]
    at = layers[k].s_pids[a:a + N].contiguous()
    begins = at.cpu().numpy()
    even = int(begins[1] - begins[0]) if N > 1 and np.array_equal(begins, begins[0] + (begins[1] - begins[0]) * np.arange(N)) else 0
    return k, at, int(begins[0]), even


def automaton_of(backend, moves: tuple) -> tuple:
    """What the kernels' ``Chain`` is told of a backend's automaton after its levels (``moves``: :func:`~.automaton.live_moves`')."""
    classes = backend.token_classes
    return torch.from_numpy(classes.host()), classes.token_class, *classes.class_tiles(32), list(moves[:4]), torch.from_numpy(classes.items())


def _gate_of(ns, cells) -> Optional[tuple]:
    """What :attr:`Chain.gates` says of a sum."""
    if getattr(ns, "parameterization", None) is None:
        return None
    owner = ns.parameterization.storage_owner(ns)
    return next(k for k, layer in enumerate(cells.layers) if ns in layer.nodes), cells.base[owner], cells.shape[owner][1], *ns.parameterization.gate_sizes(ns)


def by_columns(layout, classes, moves: tuple, most: int) -> Optional[tuple]:
    """
    An automaton (its ``layout``, its token ``classes``), of at most ``most`` columns at any boundary, as a sweep steps along it (``moves``: :func:`~.automaton.live_moves`'), on the host, or None: too many of them, or tables of more than :data:`TABLES` entries.

    :returns: ``columns`` int64 [n, W + 1] and ``steps`` int32 (:func:`~.automaton.column_steps`: every column's next ones, each by a set of classes); ``jump`` int16 [n, signs, W], the next column of every
        one after a class of a SIGN (:func:`~.automaton.signs_of`; -1: none), and ``sign`` int16 [classes]; the classes of the sets, then of the signs, ``ptr`` int32 [sets + signs + 1] and ``items`` int32
        (:meth:`~pyjuice.constraints.distributions.TokenClasses.items`; the long lists of classes on a device as :func:`~..kernels.score.short_lists` has them)
    """
    first, kinds, to, place, states = (a.numpy() for a in moves)
    n, W, C, width = layout.n, automaton.most_columns(layout), layout.num_classes, np.append(layout.width[:layout.n].numpy(), 1)
    if W > most or C >= 1 << 15:
        return None
    sign, one, after, alike = automaton.signs_of(first, kinds, to, C, TABLES)
    if n * W * one.size > TABLES:
        return None
    ptr, nxt, number, begin, members, same = automaton.sets_of(first, kinds, to)
    if not (alike and same) or begin.size >= 1 << 16:                   # (too large a table, or two of one sum: as good as impossible)
        return None
    columns, steps = automaton.column_steps(states, place, width, ptr, nxt, number, W)
    columns, steps, begin, members, same = automaton.one_step_at_the_end(columns, steps, states, place, first, kinds, to, begin, members)
    if not same or begin.size >= 1 << 16:
        return None
    columns, steps, jump, sign, ptr, items = (torch.from_numpy(a) for a in (columns, steps, automaton.next_columns(after, states, place, width, W), sign.astype(np.int16),
                                                                            *automaton.class_lists(begin, members, sign, one.size, classes.items())))
    return columns, steps, jump, sign, *short_lists(classes, "few", columns, steps, ptr, items)


def sizes_of(score) -> list:
    """``[(latents, variables)]`` of every group of variables (``score``: the circuit's :class:`~..kernels.score.ScoreTables`, which keeps them)."""
    if "sizes_of" not in score.__dict__:
        score.sizes_of = list(zip((len(rows) for rows in score.rows), np.bincount(score.group_of, minlength = len(score.rows)).tolist()))
    return score.sizes_of


def groups_of(score) -> list:
    """Every variable's group, a list (kept as :func:`sizes_of`)."""
    if "groups_of" not in score.__dict__:
        score.groups_of = score.group_of.tolist()
    return score.groups_of


@functools.lru_cache(maxsize = None)
def memory_of(device: int) -> int:
    """The bytes of a CUDA device's memory."""
    return torch.cuda.get_device_properties(device).total_memory


class Tokens:
    """Where a session's kernels read the probabilities of the tokens of a group of variables (``score``: the circuit's :class:`~..kernels.score.ScoreTables`)."""

    def __init__(self, backend, score):
        self.backend, self.score, self.sizes, self.asked = backend, score, sizes_of(score), {}

    def of(self, g: int, precision: str, even: bool = True) -> torch.Tensor:
        """Group ``g``'s table, or :data:`_NONE`: straight from the parameters (``even``: whether those of its latents lie evenly; else never)."""
        if even and not self.copied(g, precision):
            if self.sizes[g][0] > STRAIGHT:
                self.asked[g] = self.asked.get(g, 0) + 1
            return _NONE
        return self.table(g, precision)

    def copied(self, g: int, precision: str) -> bool:
        """Whether the kernels read a table of group ``g``'s, though the parameters of its latents lie evenly: :data:`STRAIGHT`, or the session asks for a bf16 one."""
        state = self.backend.state
        latents, variables = self.sizes[g]
        return state.bf16_tokens is True or latents > STRAIGHT and param_copies_allowed() and \
            (variables > 1 or self.asked.get(g, 0) >= OFTEN or state.has_token_table(g, precision))

    def table(self, g: int, precision: str) -> torch.Tensor:
        """Its table in any case."""
        return self.backend.state.token_table(g, self.score.rows[g], precision)


class Masses:
    """
    What the tokens of a circuit's variables weigh by the class sets of an automaton, under the parameters as they are: what the kernels sum along it (``kind``: which of its lists, :meth:`Chain.lists`). It follows from the
    parameters alone, whoever asks and under whatever gates; made as questions need it.

    :ivar table, rows: natural logs [rows, columns], and the rows of every group of variables
    :ivar there: the groups of variables whose rows are there
    :ivar part: what a draw goes by from a class to a token (:meth:`~..kernels.score.SetMasses.part`), or None: nobody drew
    """

    def __init__(self, backend, chain, kind: str, draws: bool = False):
        kept, score = chain.__dict__.setdefault("set_masses", {}), chain.score
        if kind not in kept:                                            # (what of it is the automaton's and the circuit's: once)
            sets = backend.token_classes.class_sets[kind]
            kept[kind] = None if sets is None else SetMasses(sets, backend.token_classes, score, backend.state.class_mass_rows()[0])
        self.score, self.groups, self.made, self.params = score, len(score.rows), kept[kind], [layer.params for layer in backend.pc.input_layer_group]
        self.stored, self._classes, self.part = backend.token_classes.num_stored, None, None
        if self.made is None:                                           # (the passes' class masses)
            self.table, self.rows, self.there = backend.state.masses(None).table, score.rows_t, set(range(self.groups))
            return
        self.table, self.rows, self.there = self.made.table(), self.made.rows_of, set()
        if draws:
            self.part = self.made.part()

    def whole(self) -> bool:
        return len(self.there) == self.groups

    def fill(self, lacks: np.ndarray, copies: dict):
        """The kernels are to read what the tokens of the variables weigh that ``lacks`` marks (bool [n]): those that some sample of a question lacks, whose tokens all count. What is not there yet of these is made, and the
        token tables of ``copies`` (``{group of variables: (table, what fills it)}``, of such groups) on the way."""
        groups = [g for g in ([0] if self.groups == 1 and lacks.any() else np.unique(self.score.group_of[lacks]).tolist()) if g not in self.there]
        if groups:
            self.made.fill(self.table, self.params, groups, {g: copies[g][1] for g in groups if g in copies}, self.part)
            self.there.update(groups)
            self._classes = None

    def sums(self) -> torch.Tensor:
        """:attr:`part`; where the masses were made for other questions, which keep no such sums, all of it now."""
        if self.part is None:
            self.part = self.made.sums(self.params)
        return self.part

    def classes(self) -> torch.Tensor:
        """The classes' own columns, as the passes' scoring kernel reads them."""
        if self._classes is None:
            self._classes = self.table if self.table.size(1) == self.stored else self.table[:, :self.stored].contiguous()
        return self._classes


class Sweep:
    """A decoder session's questions of any kind, and what is kept of the last one's values (``chain``: a :class:`Chain`, or a circuit of another shape, :class:`~.regions.Circuit`; ``budget``: the
    bytes it may take, or None; ``gates``: None, or the session's, :class:`~..external_params.block_scale.SessionGates`, of a chain that has the kernels for them: :meth:`Chain.gated`; ``held``: where
    the :class:`Masses` lie that it reads, for others that read them too, or None; ``weights``: None, or the session's soft evidence, :class:`~.weighed.Weights`, of such a chain too)."""

    def __init__(self, backend, chain: Chain, budget: Optional[int] = None, gates = None, held: Optional[dict] = None, weights = None):
        under = gates if gates is not None else weights
        self.backend, self.chain, self.sweep, self.gates, self.weights, self._by = backend, chain, chain.session(under), gates, weights, under
        self.room = chain.share(under) * memory_of(backend.device.index if backend.device.index is not None else torch.cuda.current_device())
        self.room = self.room if budget is None else min(self.room, budget)
        self.groups, self.masses, self.tokens = len(chain.score.rows), None, Tokens(backend, chain.score)
        self.held, self.drawing = {} if held is None else held, False   # (drawing: whether the kernels were told what a draw goes by)

    def forget(self):
        """Drop what was made with the parameters as they were."""
        self.sweep.forget()
        self.masses, self.drawing = None, False

    def rest(self):
        """Let go of the samples' values: what follows from the parameters alone stays."""
        self.sweep.rest()

    def _bind(self, draws: bool = False):
        """The kernels have the parameters from here on (``draws``: the first question is a draw)."""
        kind, params = self.chain.lists(self._by), self.backend.parameters()
        if self.weights is not None:
            masses = self.masses = self.weights.of_all()
        else:
            if (id(self.chain), kind) not in self.held:
                self.held[id(self.chain), kind] = Masses(self.backend, self.chain, kind, draws)
            masses = self.masses = self.held[id(self.chain), kind]
        self.sweep.bind(params, masses.params, masses.table, masses.rows, groups_of(self.chain.score), self.chain.large(self._by), SCORE_MOST if self.weights is None else float("inf"), self.room)
        if self.gates is not None:
            self.sweep.gate(self.gates.values, [gate is not None and bool(self.gates.layers[gate[0]]) for gate in self.chain.gates])
        if self.weights is not None:
            self.weights.tell_all(self.sweep)

    def _tables(self, groups: list, precision: str) -> tuple:
        """``(tables, copies)``: the token tables of ``groups`` of variables, by group (:data:`_NONE`: another's, or one read straight from the parameters); those of them that are to be filled with the masses, whose
        parameters they are made of (:meth:`Masses.fill`)."""
        tables, state, copies = [_NONE] * self.groups, self.backend.state, {}
        for g in groups:
            if g not in self.masses.there and self.tokens.copied(g, precision) and param_copies_allowed() and not state.has_token_table(g, precision):
                copies[g] = state.new_token_table(self.chain.score.rows[g], precision)
                tables[g] = copies[g][0]
            else:
                tables[g] = self.tokens.of(g, precision)
        return tables, copies

    def answer(self, data: torch.Tensor, missing: torch.Tensor, asked: Optional[torch.Tensor], precision: str, candidates: Optional[torch.Tensor] = None, whole: bool = True) -> Optional[tuple]:
        """``(log p(evidence, constraint) by row, the natural logs of the tokens of every variable that is asked for)`` (``missing``, ``asked``: bool [batch, n], on the host, or None for a
        marginal: a row a sample, and no logs; ``whole``: whether the first is wanted), or None: too large a question, or one about what is observed."""
        groups = [] if asked is None else [0] if self.groups == 1 else np.unique(self.chain.score.group_of[asked.numpy().any(axis = 0)]).tolist()
        if self.masses is None:
            self._bind()
        tables, copies = ([], {}) if asked is None else self._tables(groups, precision)
        if not self.masses.whole():                                     # (first of all: the device sums these while the host sees what is to be made)
            self.masses.fill(missing.numpy().any(axis = 0), copies)
            for g, (table, _) in copies.items():
                self.backend.state.keep_token_table(g, table)
        out = self.sweep.answer(data, missing, _NONE if asked is None else asked, tables, _NONE if candidates is None else candidates, whole)
        if out is None:
            return None
        total, rows, of = out
        if of is not None:                                              # (`rows`: the vectors by the classes' signs, `of`: which a class of a row has)
            score, dev, at, classes, enum = self.chain.score, self.backend.device, np.nonzero(asked.numpy())[1], self.backend.token_classes, self.backend.program().enum
            R, g = of.size(1), int(score.group_of[at[0]])
            table = tables[g] if tables[g] is not _NONE else self.tokens.table(g, precision)
            mass = self.masses.classes()
            out = torch.empty(R, table.size(0), device = dev)
            score_group(out, table, rows, of[0], self.masses.rows[g], mass, torch.arange(R, device = dev), classes, PRECISIONS[precision], torch.from_numpy(at).to(dev),
                        dict(code = enum.code, tok_ptr = enum.ptr, enum_logw = mass, logw_stride = 0, LOGW = False), rep = of[1])
            rows = out
        return total, rows

    def draw(self, data: torch.Tensor, missing: torch.Tensor, wanted: torch.Tensor, each: int, key: int, mask_id: int) -> Optional[torch.Tensor]:
        """Strings int64 [rows * each, n], ``each`` of a row of the evidence (``data``, ``missing``: on the host): its missing variables that are ``wanted`` (bool [rows, n], on the host) drawn together
        given what it observes and the constraint, the others summed over and ``mask_id``; a row that no string goes on from is as it was given. ``key``: of the random numbers. None: as :meth:`answer`."""
        if not self.draws():
            return None
        if not self.masses.whole():
            self.masses.fill(missing.numpy().any(axis = 0), {})
        return self.sweep.draw(data, missing, wanted, each, key, mask_id)

    def draws(self) -> bool:
        """Whether its kernels draw strings: they are told by what (:class:`~..kernels.score.SetMasses`) to go from a set of the automaton's classes to a token."""
        if self.masses is None:
            self._bind(draws = True)
        if self.weights is not None:                                    # (they go by these)
            return True
        made = self.masses.made
        if made is None or not hasattr(self.sweep, "draw"):
            return False
        if not self.drawing:
            self.sweep.tokens((*made.draws(), self.masses.sums(), made.starts))
            self.drawing = True
        return True


class Below(Sweep):
    """What stands below every level of a chain with nothing observed, under an automaton of more columns than sweeps take (:mod:`.far`; ``budget``: the bytes it may take, or None)."""

    def __init__(self, backend, chain: far.Far, budget: Optional[int] = None, held: Optional[dict] = None):
        super().__init__(backend, chain, budget, held = held)
        self.kept, self.low = None, 0

    def forget(self):
        super().forget()
        self.kept = None

    def of(self, p: int, draws: bool = False) -> Optional[tuple]:
        """:meth:`Walk._kept`'s, of the levels that questions about prefixes of ``p`` tokens or more read; None: they are too large. ``draws``: as :meth:`_bind`."""
        low = max(p, 1)
        if self.kept is None or low < self.low:
            self.kept = None                                            # (what was there goes first)
            if self.masses is None:
                self._bind(draws)
            self.masses.fill(np.arange(self.backend.n) >= (0 if low == 1 else low), {})
            made = self.sweep.make(low)
            if made is None:
                return None
            self.kept, self.low = (made[0], np.asarray(made[1], dtype = np.int64), _EMPTY, made[0][-16:-15]), low
        return self.kept


class Walk:
    """A decoder session's prefixes as far as its queries have come."""

    def __init__(self, backend, chain: Chain, budget: Optional[int] = None, held: Optional[dict] = None):
        self.backend, self.chain, self.walk, self.bound, self.tokens = backend, chain, chain.kernels.walk(), False, Tokens(backend, chain.score)
        self.below = None if chain.far() is None else Below(backend, chain.far(), budget, held)

    def forget(self):
        """Drop what was made with the parameters as they were."""
        self.walk.forget()
        self.bound = False
        if self.below is not None:
            self.below.forget()

    def _kept(self, p: int, score: bool) -> Optional[tuple]:
        """``(values, where a level's begin, how far on a latent's next one lies, log2 p(the constraint))`` of what stands below the levels that such a question reads, as the kernels' ``Walk`` is told: the passes', or
        :class:`Below`'s; None: neither holds them."""
        chain, state = self.chain, self.backend.state
        if p and state._prior_kept and state._prior_valid is not None:
            table, read = state.prior_buffer(), [t for t in ((p, p + 1) if score else (p,)) if t < chain.n]
            if all(state._prior_valid[chain.intervals[t]] and table["offset"][chain.regions[t]] >= 0 for t in read):
                return table["mars"], table["offset"], table["width"], _NONE
        return None if self.below is None else self.below.of(p)

    def ask(self, data: torch.Tensor, p: int, score: bool, precision: str, candidates: Optional[torch.Tensor] = None, whole: bool = True) -> Optional[tuple]:
        """
        ``(log p(evidence, constraint) [batch], the next token's natural logs)`` under the first ``p`` tokens of the rows ``data``
        (on the host; not ``score``: a marginal, no logs; ``whole``: whether the first is wanted), or None where what stands below is not held.
        """
        chain, state, n = self.chain, self.backend.state, self.chain.n
        kept = None if data.size(0) * chain.scattered > LARGE else self._kept(p, score)
        if kept is None:
            return None
        mars, offset, width, start = kept
        g = int(chain.score.group_of[p]) if score else None
        pc, dev = self.backend.pc, self.backend.device
        if not self.bound:
            self.walk.bind(self.backend.parameters(), [layer.params for layer in pc.input_layer_group])
            self.bound = True
        tokens = _NONE if g is None else self.tokens.of(g, precision, chain.lies_evenly(p))
        most = SCORE_MOST if self.below is None else 1 << 60            # (the passes' scoring kernel reads tables of the automaton that these sessions do without)
        total, rows, of = self.walk.ask(data.numpy(), p, mars, offset, width, score, tokens, _NONE if candidates is None else candidates, LARGE, most, whole, start)
        if of is not None:                                              # (`rows`: the class weights, `of`: which a class of a sample has)
            B, prog, masses = of.size(1), self.backend.program(), state.masses(None)
            tokens = tokens if tokens is not _NONE else self.tokens.table(g, precision)
            out = torch.empty(B, tokens.size(0), device = dev)
            score_group(out, tokens, rows, of[0], chain.score.rows_t[g], masses.table, torch.arange(B, device = dev), self.backend.token_classes,
                        PRECISIONS[precision], torch.tensor([p], device = dev), enumerated_args(prog, masses), rep = of[1])
            rows = out
        return total, rows

    def draw(self, data: torch.Tensor, missing: torch.Tensor, wanted: torch.Tensor, each: int, key: int, mask_id: int) -> Optional[torch.Tensor]:
        """Strings as :meth:`Sweep.draw`'s, under an automaton of more columns than sweeps take; None: some row observes something behind its first missing variable, or what stands below is not held."""
        B, n, lacks = data.size(0), self.chain.n, missing.numpy()
        at = np.where((lacks & wanted.numpy()).any(axis = 1), lacks.argmax(axis = 1), n)                       # (a row of which nothing is wanted: past the last)
        if self.below is None or B * self.chain.scattered > LARGE or (at < n).any() and not (lacks | (np.arange(n) < at[:, None])).all():
            return None
        least = int(at.min())
        kept = self.below.of(least + 1, draws = True) if least < n else None
        if kept is None or not self.below.draws():
            return None
        # what stands above the first missing variables, rows of one length together: these go on from the last call's where all are
        starts = torch.empty(B, max(level[5] for level in self.chain._levels), device = self.backend.device)
        columns = np.full(B, -1, dtype = np.int64)
        for p in np.unique(at[at < n]).tolist():
            rows = np.nonzero(at == p)[0]
            walk = self if rows.size == B else Walk(self.backend, self.chain)
            if walk is not self:
                walk.below = self.below
            if walk.ask(data[torch.from_numpy(rows)], p, False, "fp32", whole = False) is None:
                return None
            above = walk.walk.outside
            starts[torch.from_numpy(rows).to(starts.device), :above.size(1)] = above
            columns[rows] = walk.walk.columns()
        mars, offset, _, _ = kept
        self.below.masses.fill(np.arange(n) >= least, {})
        return self.below.sweep.draw(data.contiguous(), missing, wanted, each, key, mask_id, starts, columns.tolist(), mars, offset.tolist())

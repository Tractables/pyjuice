"""
``juice.decoder(pc, **options)``: a session of queries of one circuit -- :meth:`Decoder.marginal`,
:meth:`Decoder.conditional` and :meth:`Decoder.sample`, with the arguments and results of
:func:`pyjuice.queries.marginal`, :func:`pyjuice.queries.conditional` and :func:`pyjuice.queries.sample` -- that
keeps, between its calls, the values the evidence left unchanged and computes only what a call's changes reach (the
plan of :mod:`.plan`)::

    with juice.decoder(pc) as decoder:
        for t in range(n):
            probs = decoder.conditional(x, missing_mask = x_missing, target_vars = [t])
            ...
        x_full = decoder.sample()                                 # the missing variables drawn given the last call's evidence

It is opened with its settings; what a call is told HOLDS until another call says otherwise: the evidence (``data``,
``missing_mask``: always the whole of it) and the per-sample inputs, which are the external parameters
(``sum_external_params``) and the keywords the input distributions read (``categorical_evidence_logp``, ...). So a call may
leave out what has not changed, and goes on from where the last one left the session -- its evidence, of the rows selected
since; nothing observed where none was given --, until :meth:`Decoder.reset`. (The sessions of constrained circuits,
:meth:`pyjuice.constraints.ConstrainedCircuit.decoder`, have the same rule.)

A call is answered one of two ways, each with its own values, kept between the calls it answers; the session tells both
what every call changed. A CONDITIONAL of a variable missing in every sample, and a draw of it, goes to the path kernels
(:mod:`.paths`) wherever the sums between the target and the nearest valid values are small (64 nodes; the one above the
target up to 1,024 children), plain or `LowRank`'s "exp_sum": three chained launches. MEASURED (an RTX PRO 6000, a chain of
64 states and 1,024 input nodes a variable, 15 variables, left to right, each call's parameters new): 34 us a call against
1,550 by the layers at batch 1; at 120 samples 96 against 1,840, and 37 where they share the factors (a tree's). Everything
else goes to the LAYERS' PASSES, the rest of this module.

Their values live in the circuit's own buffers (``node_mars``, ``element_mars``, ``node_flows``, ``element_flows``);
the session adds one, ``node_out``, the log-outsides its conditionals computed. Any other forward or backward of the
circuit during the session overwrites those buffers: the session notices (the circuit's ``_num_runs``) and starts them
over, as it does everything when the batch size changes. The session opens a :func:`pyjuice.fast_inference` scope (its
options pass through): the circuit's own parameters must not change within it.

Any call may change the per-sample inputs -- a circuit decoded token by token, each step's parameters made from the tokens
before it::

    with juice.decoder(pc) as decoder:
        for t in range(n):
            probs = decoder.conditional(x, missing_mask = miss, target_vars = [t], sum_external_params = step(t, x))
            x[:, t], miss[:, t] = draw(probs), False

Of the external parameters a call names the node groups whose are new, all of them or some; only the values made with
them are computed again (:meth:`.plan.Planner.observe_params`), as with an input distribution's those of the variables
that read it. Tensors given again, the same ones and not written to since, are no change: giving every group's at every
call costs no more. They are of as many rows as the evidence, or, external parameters, of one, every sample's, at any
batch size. A node group given none has the circuit's own parameters alone, in a layer where others were given some too
(zeros: where they say just that, `SumParameterization.zeros_are_neutral`). So what is below the variables decoded so
far sums to 1 in a normalized circuit, whatever parameters it will be given. Tensors a parameterization reads in place
(`LowRank`), and the input distributions', are the caller's own: to write new values into them, give them again in the
next call (one that would read them otherwise is refused). So is the evidence of a call that says itself what it changed
(``changed_vars``); of others the session keeps a copy. A sum layer with external parameters is computed whole: where it
holds the groups of every step (one emission a step, say), each step computes all of them.

Samples may continue one another's rows (:meth:`Decoder.select`): a tree of continuations, its batch growing and shrinking, is
a session whose calls are the tree's depths. There a step's factors are often the same for many samples: an external tensor
of one row is every sample's, and ``external_params_rows`` gives each sample the row it reads. Of up to 32 rows a depth, the
likeliest ones, the whole tree is one launch (:meth:`Decoder.beam`). A loop whose calls say what they
changed (``changed_vars``) never waits for the GPU. Where the path kernels answer all of it, it can be recorded as one CUDA graph
(after it ran once: a call's first run prepares tables); a replay's values land in the same buffers, unknown to the session
(`reset` before going on), which has to stay open as long as the graph is used.

The layers' passes run a plan by the rows of its groups: an input layer by the runs of its nodes the call recomputes (where its
distribution allows it), an inner layer by the runs of its partitions' rows (`partition_runs`) that its plan's groups
hold -- and the products those read -- from a size on (`_GROUP_RUNS_MIN_WORK`), by whole layers below; a layer whose
groups the plan does not touch launches nothing. Its backward fills (-inf) only the flows its pass adds to. With
``early_stop`` (the default), a conditional starts its top-down pass from stored outsides, and a marginal may sum over
a cut instead of going up to the root: results agree with the queries' to float rounding. Without it, a marginal is
the root's value and a conditional's pass starts at the root from its inside, as a full backward does: marginals are
the queries', to the bit, and conditionals too up to the atomics their kernels accumulate with.

Cuts read stored outsides in absolute terms, and outsides are only as exact as the backward that computed them: at a
reduced precision (TF32 / bf16 dots, the external-parameter backwards) a backward's flows leak mass with depth --
MEASURED on a chain of 24 steps, ~6e-4 per layer, cut marginals 1.5e-2 off at the bottom, against 1.9e-6 at
``precision = "fp32"``. A conditional normalizes that out; a cut cannot. So marginals take cuts only on a circuit
compiled with ``precision = "fp32"`` and without external-parameter layers (whose backwards have no fp32 form), and
go up to the root otherwise.
"""

from __future__ import annotations

import random
import weakref
from contextlib import ExitStack, contextmanager
from typing import Optional, Sequence

import numpy as np
import torch

from pyjuice.layer import ParameterizedSumLayer
from pyjuice.layer.fused_children import element_children
from pyjuice.layer.parameterized_sum_layer import CHILD_MASS_KWARG, EXTERNAL_PARAMS_BUFFER_KWARG, EXTERNAL_PARAMS_KWARG, \
                                                 EXTERNAL_PARAMS_ROWS_KWARG, tensor_version
from pyjuice.utils.fast_inference import fast_inference

from .. import distributions
from . import beam as beams
from . import kernels, walk
from .paths import Paths
from .plan import INPUT, PROD, SUM, Planner, Structure


FAST_INFERENCE_OPTIONS = ("allow_param_copy", "allow_bf16_params", "allow_cudagraph")

# The input distributions whose conditionals (`distributions.backward`) are of the variable's own values: one variable's draw
# takes it from there
_DISCRETE = ("Categorical", "DiscreteLogistic")

# The most targets of a conditional the path kernels answer one after the other (beyond, the layers' passes, together)
_PATHS_MOST = 32

# A draw of several variables goes one by one through the path kernels (`Decoder._sample_in_turn`) up to this many samples, and
# where the circuit has at least this many inner layer groups a variable: the sampler's walk costs by those (many of them in one
# launch: `walk.SAMPLES`, `walk.LAYERS`)
_IN_TURN_SAMPLES = 128
_IN_TURN_LAYERS = 1

# The options of `pyjuice.queries.sample` that a session's draw takes (and those it refuses itself)
_SAMPLER = ("fuse_top_down", "use_cudagraph")

# The most rows several draws of each (`Decoder.sample`'s ``num_samples``) are made in at a time, and the most node values of these
_DRAWN_ROWS, _DRAWN_VALUES = 4096, 1 << 28

# The rows selected one after the other (`Decoder.select`) kept as they were given; more are composed
_MAPS_MOST = 256

# The calls in a row whose changes the layers' side keeps one by one before it has to know them; more are put together
_BEHIND_MOST = 64

# The session's own slab for staged external parameters (`TensorCircuit._stage_external_params`)
_STAGING = "decoder_external_params"


def decoder(pc, early_stop: bool = True, **options) -> "Decoder":
    """A decoder session over ``pc`` (see :mod:`pyjuice.queries.decoder.session`), used as a context manager. What its calls are
    about -- evidence, per-sample inputs -- is given to a call, and holds from there on.

    :param early_stop: let marginals sum over cuts and conditionals start from stored outsides (results agree with the
        queries' to float rounding); False: results are the queries', to the bit
    :param options: :func:`pyjuice.fast_inference`'s options
    """
    return Decoder(pc, early_stop = early_stop, **options)


def _input_keywords(pc) -> set:
    names = {EXTERNAL_PARAMS_KWARG, "external_params", CHILD_MASS_KWARG}
    for layer in pc.input_layer_group:
        names.update(k for k in layer.dist.call_kwargs if not k.endswith("_grad"))
    return names


class _Layout:
    """Where the planner's groups are in the compiled circuit, as arrays -- over the groups:

    * ``lo`` / ``hi`` [G]: every sum and input group's node rows (-1 for a product: its values live in
      ``element_mars``, which every product layer rewrites);
    * ``layer_of`` [G]: the layer holding the group;

    and over the layers, numbered bottom-up (the input layers, then the layers of every inner layer group in order):

    * ``kind`` / ``group`` / ``index``: the layer's kind (INPUT / PROD / SUM), its inner layer group (-1 for an input
      layer) and its index there;
    * ``child_prods[l]``: for a sum layer, the layers of the product layer group below that hold its groups' children;
    * ``gated[l]``: an external-parameter sum layer; ``nid_range[l]``: a sum layer's node rows."""

    def __init__(self, pc, planner: Planner):
        s = planner.structure
        G = len(s.groups)
        index = {id(ns): g for g, ns in enumerate(s.groups)}
        self.lo = np.full([G], -1, dtype = np.int64)
        self.hi = np.full([G], -1, dtype = np.int64)
        for g, ns in enumerate(s.groups):
            if s.kind[g] != PROD:
                self.lo[g], self.hi[g] = ns._output_ind_range

        self.layer_of = np.full([G], -1, dtype = np.int64)
        kind, group, layer_index, layers = [], [], [], []
        for k, lg in [(-1, pc.input_layer_group)] + list(enumerate(pc.inner_layer_groups)):
            for i, layer in enumerate(lg):
                for ns in layer.nodes:
                    assert id(ns) in index, "a compiled layer holds a node group the circuit's graph does not"
                    self.layer_of[index[id(ns)]] = len(layers)
                kind.append(INPUT if k < 0 else (SUM if lg.is_sum() else PROD))
                group.append(k)
                layer_index.append(i)
                layers.append(layer)
        assert (self.layer_of >= 0).all(), "the circuit's graph and its compiled layers disagree"
        self.kind, self.group, self.index = (np.array(a, dtype = np.int64) for a in (kind, group, layer_index))

        self.gated = np.array([isinstance(layer, ParameterizedSumLayer) for layer in layers])
        self.has_external = bool(self.gated.any())
        self.gated_layers = np.flatnonzero(self.gated).tolist()
        self.nid_range = [layer.nid_range if kind[l] == SUM else None for l, layer in enumerate(layers)]
        self.child_prods = [[] for _ in layers]
        for g in np.flatnonzero(s.kind == SUM):
            l = self.layer_of[g]
            for c in s.ch_idx[s.ch_ptr[g]:s.ch_ptr[g + 1]]:
                lc = int(self.layer_of[c])
                if self.kind[lc] == PROD and lc not in self.child_prods[l]:
                    self.child_prods[l].append(lc)
        for l in range(len(layers)):
            self.child_prods[l].sort()

        # Input layers: where their nodes start, how many they are, and whether their forward can compute some only
        self.input_start = np.zeros([len(layers)], dtype = np.int64)
        self.input_size = np.zeros([len(layers)], dtype = np.int64)
        self.runs_ok = np.zeros([len(layers)], dtype = bool)
        for l, layer in enumerate(layers):
            if kind[l] == INPUT:
                start, end = layer._output_ind_range
                self.input_start[l], self.input_size[l] = start, end - start
                self.runs_ok[l] = distributions.takes_node_runs(layer)

        # Group runs: where every group's rows lie in the partition tables of the inner layers' passes (`_RowIndex`)
        self.is_sum = s.kind == SUM
        self.ch_ptr, self.ch_idx = s.ch_ptr, s.ch_idx
        elo, ehi = np.full([G], -1, dtype = np.int64), np.full([G], -1, dtype = np.int64)
        for g, ns in enumerate(s.groups):                            # products: their element rows
            if s.kind[g] == PROD:
                elo[g], ehi[g] = ns._output_ind_range

        # The rows of the flow buffers outside every group -- the dummy rows the tables' padding points at, whose
        # flows a pass reads (a product's backward adds its padded parents' element flows): -inf, as a full backward
        # leaves them, before every pass
        prods = s.kind == PROD
        self.outside_nodes = _complement(self.lo[~prods], self.hi[~prods], pc.num_nodes)
        self.outside_elements = _complement(elo[prods], ehi[prods], pc.num_elements)
        self.is_prod = s.kind == PROD
        self.modules = layers
        # The children of every element row, per product layer group: the sum layers' fused passes (`compute_children`)
        self.child_tables = element_children(pc)
        self.elo, self.ehi = elo, ehi
        self.layer_groups = [np.flatnonzero(self.layer_of == l) for l in range(len(layers))]
        self.layer_children = [np.unique(np.concatenate([s.ch_idx[s.ch_ptr[g]:s.ch_ptr[g + 1]] for g in gs]))
                               if kind[l] != INPUT else gs[:0] for l, gs in enumerate(self.layer_groups)]
        self.num_edges = np.array([0 if kind[l] == INPUT else layer.num_edges for l, layer in enumerate(layers)],
                                  dtype = np.int64)
        # Per kind of inner pass, the layers whose tables have a partition of more than one row (their shapes: nothing
        # read back) -- those a pass could compute some rows of (`row_index`)
        self.splittable = {}
        for name in ("sum_fw", "sum_bk", "prod_fw", "prod_bk"):
            want = SUM if name.startswith("sum") else PROD
            self.splittable[name] = [l for l, layer in enumerate(layers) if kind[l] == want and not self.gated[l]
                                     and any(t.numel() > 1 for t in _pass_tables(layer, name, host = False))]
        self._entries = {}

    def row_index(self, layers_by_pass: dict) -> dict:
        """Per kind of inner pass, the `_RowIndex` of the layers ``layers_by_pass[name]`` (ascending): every layer's
        entries made once -- its tables read back -- and kept; a layer whose rows are not one group's each left out."""
        out = {}
        for name, ls in layers_by_pass.items():
            entries, sizes, groups = [], {}, {}
            for l in ls:
                found = self._entries.get((name, l))
                if found is None:
                    found = self._entries[(name, l)] = self._layer_entries(name, l)
                if found:
                    entries += found[0]
                    sizes.update(found[1])
                    groups.update(found[2])
            out[name] = _RowIndex(entries, sizes, groups)
        return out

    def _layer_entries(self, name: str, l: int):
        """``(entries, sizes, groups)`` of layer ``l``'s tables of a pass (`_RowIndex`), or () if a row lies in no
        single group."""
        # The groups the pass writes the rows of: the layer's own (forward), its groups' children (backward)
        gs = self.layer_groups[l] if name.endswith("fw") else self.layer_children[l]
        lo, hi = (self.elo[gs], self.ehi[gs]) if name in ("sum_bk", "prod_fw") else (self.lo[gs], self.hi[gs])
        tables = _pass_tables(self.modules[l], name)
        found = [_table_entries(starts, width, lo, hi, gs) for starts, width in tables]
        if any(f is None for f in found):
            return ()
        entries, sizes, groups = [], {}, {}
        for p, f in enumerate(found):
            sizes[(l, p)] = len(tables[p][0])
            groups[(l, p)] = np.array(sorted({g for g, _, _ in f}), dtype = np.int64)
            entries += [(g, l, p, a, b) for g, a, b in f]
        return entries, sizes, groups

    def layers(self, groups, kind):
        """The layers of ``kind`` holding any of ``groups``, ascending."""
        ls = np.unique(self.layer_of[groups])
        return ls[self.kind[ls] == kind]

    def by_group(self, ls):
        """``ls`` (ascending layers) split into runs of one inner layer group each, in order."""
        if ls.size == 0:
            return []
        return np.split(ls, np.flatnonzero(np.diff(self.group[ls])) + 1)

    def children(self, ls):
        """The product layers holding the children of sum layers ``ls`` (one layer group's), ascending."""
        if len(ls) == 1:
            return self.child_prods[ls[0]]
        return sorted(set(c for l in ls for c in self.child_prods[l]))


class _Rows:
    """A call's sets of node rows -- each the rows of some sum and input groups, in the order of the groups given --
    prepared on the host and uploaded in one copy. A set lying in one run of rows is a slice, with nothing to upload;
    any other an index tensor, expanded on the device from its runs. A set with ``segments`` (one per group) gives with
    its rows every row's segment. ``meta``: what the call notes of its sets."""

    def __init__(self, layout: _Layout):
        self.L = layout
        self.ranges = {}                         # name -> (lo [R], hi [R], segment [R] or None)
        self.sets = {}
        self.meta = {}

    def add_ranges(self, name, lo, hi) -> None:
        """A set given as row ranges ``[lo, hi)`` (ascending, disjoint) rather than groups."""
        if lo.size > 0:
            self.ranges[name] = (lo, hi, None)

    def add(self, name, groups, segments = None) -> None:
        lo, hi = self.L.lo[groups], self.L.hi[groups]
        if lo.size == 0:
            return
        if segments is None:                     # ranges that continue one another merged into runs, in order
            start = np.ones([lo.size], dtype = bool)
            start[1:] = lo[1:] != hi[:-1]
            first = np.flatnonzero(start)
            lo, hi = lo[first], hi[np.append(first[1:], lo.size) - 1]
        self.ranges[name] = (lo, hi, segments)

    def upload(self, device) -> None:
        self.sets = {}
        multi = []
        for name, (lo, hi, seg) in self.ranges.items():
            if lo.size == 1 and seg is None:
                self.sets[name] = slice(int(lo[0]), int(hi[0]))
            else:
                multi.append(name)
        if not multi:
            return
        # A set of up to `_HOST_ROWS` rows goes up whole, expanded on the host; a larger one as its runs, expanded on
        # the device (its rows would cost more to upload)
        parts, plan = [], []
        for name in multi:
            lo, hi, seg = self.ranges[name]
            lens = hi - lo
            total = int(lens.sum())
            starts = lo - (np.cumsum(lens) - lens)
            if total <= _HOST_ROWS:
                parts.append(np.repeat(starts, lens) + np.arange(total))
                if seg is not None:
                    parts.append(np.repeat(seg, lens))
                plan.append((name, True, lo.size, total, seg is not None))
            else:
                parts += [starts, lens] + ([] if seg is None else [seg])
                plan.append((name, False, lo.size, total, seg is not None))
        packed = torch.from_numpy(np.concatenate(parts).astype(np.int64)).to(device)
        pos = 0
        for name, host, R, total, segmented in plan:
            if host:
                rows = packed[pos:pos + total]
                pos += total
                if segmented:
                    rows = (rows, packed[pos:pos + total])
                    pos += total
            else:
                starts, lens = packed[pos:pos + R], packed[pos + R:pos + 2 * R]
                pos += 2 * R
                rows = torch.repeat_interleave(starts, lens, output_size = total) + torch.arange(total, device = device)
                if segmented:
                    rows = (rows, torch.repeat_interleave(packed[pos:pos + R], lens, output_size = total))
                    pos += R
            self.sets[name] = rows

    def get(self, name):
        return self.sets.get(name)


# The most rows of a set `_Rows` uploads expanded on the host (beyond, its runs, expanded on the device)
_HOST_ROWS = 1 << 16

# The most runs of an input layer's nodes a call recomputes on their own (beyond, the whole layer, in one launch)
_MAX_INPUT_RUNS = 4

# Restricting work to what a call needs costs host time; below these sizes the work spared costs less. MEASURED
# (brezel, HMM 256 x 256, B 16, left to right): finding a call's input runs and launching them took ~20 us more than the
# whole layer, and its fills ~60 us more than filling both flow buffers -- the GPU time of a whole input layer of
# ~2^21 node values, and of filling ~2^24 floats. Input runs: from `_RUNS_MIN_VALUES` node values (nodes x B) of an
# input layer; fills restricted: from `_FILL_MIN_VALUES` flows in the two buffers.
_RUNS_MIN_VALUES = 1 << 21
_FILL_MIN_VALUES = 1 << 24

# A flow buffer whose rows to fill are more than this fraction of it is filled whole (one launch)
_FILL_WHOLE_FRACTION = 0.5


# The most row ranges of a flow buffer a pass fills one by one (beyond, through one index)
_MAX_FILL_SLICES = 4


def _union(lo: np.ndarray, hi: np.ndarray):
    """The union of row ranges ``[lo, hi)``, as ascending disjoint ``(lo, hi)``."""
    if lo.size == 0:
        return lo, hi
    order = np.argsort(lo, kind = "stable")
    lo, hi = lo[order], np.maximum.accumulate(hi[order])
    start = np.ones([lo.size], dtype = bool)
    start[1:] = lo[1:] > hi[:-1]
    first = np.flatnonzero(start)
    return lo[first], hi[np.append(first[1:], lo.size) - 1]


def _complement(lo: np.ndarray, hi: np.ndarray, n: int):
    """The rows of ``[0, n)`` outside the ranges ``[lo, hi)``, as ``[(a, b)]``."""
    lo, hi = _union(lo, hi)
    starts, ends = np.r_[0, hi], np.r_[lo, n]
    keep = ends > starts
    return list(zip(starts[keep].tolist(), ends[keep].tolist()))


def _pass_tables(layer, name, host: bool = True):
    """``[(row starts, row width)]``, per partition of a pass of ``layer`` (`_Layout.row_index`'s ``name``): the first
    node (element) each row of its tables writes, on the host, and how many it writes -- or (``host`` False) the
    tables of row starts themselves, on the device."""
    tables = layer.partitioned_nids if name in ("sum_fw", "prod_fw") else \
             layer.partitioned_chids if name == "sum_bk" else layer.partitioned_u_cids
    if not host:
        return list(tables)
    widths = layer.cs_block_sizes if name == "sum_bk" else [layer.block_size] * len(tables)
    return [(t.cpu().numpy().astype(np.int64), int(w)) for t, w in zip(tables, widths)]


def _table_entries(starts, width: int, lo: np.ndarray, hi: np.ndarray, gs: np.ndarray):
    """``[(group, first row, end row)]``: a partition table's rows (row ``r`` writing ``[starts[r], starts[r] +
    width)``) in runs of one group each -- group ``gs[i]`` holds rows ``[lo[i], hi[i])``. None if the rows do not
    ascend or one lies in no single group (the layer's pass then runs whole)."""
    if starts.size == 0:
        return []
    if (np.diff(starts) <= 0).any():
        return None
    order = np.argsort(lo, kind = "stable")
    lo, hi, gs = lo[order], hi[order], gs[order]
    k = np.searchsorted(lo, starts, side = "right") - 1
    if (k < 0).any() or (starts + width > hi[np.maximum(k, 0)]).any():
        return None
    g = gs[k]
    first = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    end = np.append(first[1:], starts.size)
    return list(zip(g[first].tolist(), first.tolist(), end.tolist()))


class _RowIndex:
    """For one kind of inner pass -- ``sum_fw`` / ``prod_fw`` (a layer's groups), ``sum_bk`` / ``prod_bk`` (their
    children's flows) --, where the groups' rows lie in the partition tables of the layers that can compute some of
    their rows: entries ``(group, layer, partition, first row, end row)`` ascending by layer, partition and row;
    ``sizes[(layer, partition)]``, its rows; ``groups[(layer, partition)]``, the groups with rows in it; ``parts[layer]``,
    its partitions."""

    def __init__(self, entries, sizes, groups):
        e = np.array(entries, dtype = np.int64).reshape(-1, 5)
        self.group, self.layer, self.part, self.lo, self.hi = (np.ascontiguousarray(e[:, i]) for i in range(5))
        self.sizes, self.groups = sizes, groups
        self.layers = np.unique(self.layer)
        self.parts = {}
        for l, p in sizes:
            self.parts[l] = max(self.parts.get(l, 0), p + 1)

    def runs(self, need: np.ndarray) -> dict:
        """``{(layer, partition): [(start, end)]}``: the rows of the groups ``need`` marks ([G] bool), in runs."""
        idx = np.flatnonzero(need[self.group])
        if idx.size == 0:
            return {}
        lay, part, lo, hi = self.layer[idx], self.part[idx], self.lo[idx], self.hi[idx]
        first = np.flatnonzero(np.r_[True, (lay[1:] != lay[:-1]) | (part[1:] != part[:-1]) | (lo[1:] != hi[:-1])])
        last = np.append(first[1:], idx.size) - 1
        out = {}
        for l, p, a, b in zip(lay[first].tolist(), part[first].tolist(), lo[first].tolist(), hi[last].tolist()):
            out.setdefault((l, p), []).append((a, b))
        return out


# Group runs: a layer's pass computes only the rows a call needs (`partition_runs`) from this much work (edges x B):
# below, finding and launching them costs more host time than the GPU time they spare
_GROUP_RUNS_MIN_WORK = 1 << 26

# The most runs of a partition's rows a pass launches one by one; beyond, or past this fraction of its rows, the whole
# partition (one launch)
_MAX_PARTITION_RUNS = 4
_PARTITION_WHOLE_FRACTION = 0.5

# Fused passes: a sum layer whose kernels can form its children's element values from `node_mars` does, and the
# session launches no product layer forward for it (`SumLayer.forward` / `backward(compute_children = ...)`). The
# backward always (its fused kernel forms one element tile per program: MEASURED 0.58 vs 0.75 ms + the products on
# HCLT-1024's widest layer; decodes -2..-17%). The forward only below the batch where the plain path's CUDA kernel
# applies (BLOCK_B >= 64): there the fused Triton kernel runs at parity with the products + the plain kernel and the
# saved launches are the gain (HCLT-1024 left to right at B 16: 0.919 -> 0.849 of the base decode); at B >= 64 the
# products + the CUDA kernel beat every fused kernel, re-gathering the children from L2 per node tile costing more than
# materializing them once (the fused CUDA kernel, at the L2 gather rate: 0.95 vs 0.86 ms; decodes 0.871 vs 0.835).
_FUSE_FORWARD = True
_FUSE_FORWARD_BELOW_BATCH = 64
_FUSE_BACKWARD = True


def _get(t: torch.Tensor, rows):
    return t[rows]


def _copy(t: torch.Tensor, rows) -> torch.Tensor:
    """``t``'s ``rows``, copied (a slice of ``t`` is a view of it)."""
    return t[rows].clone() if isinstance(rows, slice) else t[rows]


def _put(t: torch.Tensor, rows, value) -> None:
    if isinstance(rows, slice):
        t[rows] = value
    elif isinstance(value, torch.Tensor):
        t.index_copy_(0, rows, value)
    else:
        t.index_fill_(0, rows, value)


class _Given:
    """What a call gave under one key of the external parameters: its ``tensors``, the ``nodes`` that have them still (``whole``:
    all it was given for), and the row of them each sample reads -- of the tensors `SumParameterization.per_sample_slots`
    names (``own``) its own, of the others ``rows``' (None: its own too), of a tensor of one row that row --, samples as they
    were numbered at ``time`` (`Decoder._time`). ``watched``: the tensors with their versions then: those read where they lie the
    caller may not write to. Tensors the layers copied (`copied`) are the caller's again (``theirs``), kept as weak references --
    but those of one row, every sample's, which another batch size copies anew."""
    __slots__ = ("key", "tensors", "nodes", "whole", "rows", "time", "own", "watched", "one_row", "theirs")

    def __init__(self, key, tensors, nodes: frozenset, rows, time: int, own: tuple):
        self.key, self.tensors, self.nodes, self.whole = key, tensors, nodes, True
        self.rows, self.time, self.own = rows, time, own
        self.one_row, self.theirs = all(t.size(0) == 1 for t in tensors), False
        self.watched = [(t, tensor_version(t)) for t in (*tensors, *(() if rows is None else (rows,)))]

    def copied(self) -> None:
        self.theirs = True
        if not self.one_row:
            self.tensors = tuple(weakref.ref(t) for t in self.tensors)
            self.watched = [(weakref.ref(t), version) for t, version in self.watched]     # (the rows' too)

    def as_given(self) -> bool:
        """Whether tensors of one row are known to be what they were (the caller may have written to those that were copied)."""
        return not self.theirs or all(version is not None and tensor_version(t) == version for t, version in self.watched)

    def replaced(self, nodes: frozenset) -> None:
        """``nodes`` were given others."""
        self.nodes, self.whole = self.nodes - nodes, self.whole and not self.nodes & nodes

    def unchanged(self, tensors, rows, time: int) -> bool:
        """Whether giving ``tensors`` (and ``rows``) again at ``time`` changes nothing: every node has them still, they are
        those very tensors, not written to since (one without a version: not known to be), and each sample reads the row it did."""
        if not self.whole or len(tensors) != len(self.tensors):
            return False
        given = (*tensors, *(() if rows is None else (rows,)))
        if len(given) != len(self.watched):
            return False
        same = all(version is not None and (kept() if isinstance(kept, weakref.ref) else kept) is t and
                   tensor_version(t) == version for (kept, version), t in zip(self.watched, given))
        return same and (time == self.time or self.one_row)

    def refuse_written(self) -> None:
        """Raise where a tensor read in place was written to since it was given."""
        for t, version in () if self.theirs else self.watched:
            if version is not None and t._version != version:
                raise RuntimeError(
                    f"The external parameters of {self.key!r} were written to in place since the session was given them: it "
                    f"reads them where they are, and the values it keeps were made with what they held. Give them again "
                    f"(`{EXTERNAL_PARAMS_KWARG}` of a call), or give the session a copy.")


class _Told:
    """An input distribution's per-sample input as a call gave it: its ``value``, read where it lies, the versions of its tensors
    then (``noted``; None: none to tell an in-place write by), and the `Decoder._time` of its rows."""
    __slots__ = ("value", "noted", "time")

    def __init__(self, value, time: int):
        self.value, self.time = value, time
        self.noted = [(t, tensor_version(t)) for t in _tensors_of(value)]

    def unchanged(self) -> bool:
        """Whether nothing was written to it since, as far as can be told."""
        return all(version is None or tensor_version(t) == version for t, version in self.noted)

    def again(self, value, time: int) -> bool:
        """Whether giving ``value`` at ``time`` changes nothing: the very tensors, known not to have been written to, of the same rows."""
        given = _tensors_of(value)
        if len(given) != len(self.noted) or not given and value != self.value:
            return False
        return (time == self.time or not given) and all(t is was and version is not None and tensor_version(t) == version for t, (was, version) in zip(given, self.noted))


def _tensors_of(value) -> list:
    """The tensors of an input distribution's per-sample input (one, as a rule; an option's name has none)."""
    if torch.is_tensor(value):
        return [value]
    return [t for v in (value.values() if isinstance(value, dict) else value) for t in _tensors_of(v)] if isinstance(value, (dict, tuple, list)) else []


def _select_rows(value, rows: torch.Tensor):
    """A per-sample input's ``rows``: a tensor's, or every one's of a dict of them."""
    if isinstance(value, dict):
        return {k: _select_rows(v, rows) for k, v in value.items()}
    return value.index_select(0, rows) if torch.is_tensor(value) and value.dim() > 0 else value


def _row_a_sample(t: torch.Tensor, rows: Optional[torch.Tensor], batch_size: int) -> torch.Tensor:
    """``t`` with a row a sample: its ``rows`` (None: as it is), or the one row it has for all of them."""
    if t.size(0) == 1:
        return t if batch_size == 1 else t.expand(batch_size, *t.shape[1:]).contiguous()
    return t if rows is None else t.index_select(0, rows)


def _tensors(value) -> tuple:
    """An external-parameter entry's tensors (one alone may come without its tuple)."""
    return (value,) if torch.is_tensor(value) else tuple(value)


class Decoder:
    """A decoder session; see :func:`decoder`."""

    def __init__(self, pc, early_stop: bool = True, **options):
        self.pc = pc
        # Cuts and stored outsides need one marginal per sample: a circuit of several root nodes has one per root
        self.early_stop = early_stop and pc.num_root_nodes == 1
        self._fast_inference = {k: options.pop(k) for k in FAST_INFERENCE_OPTIONS if k in options}
        allowed = _input_keywords(pc)
        told = sorted(k for k, v in options.items() if k in allowed and v is not None)
        if told:
            raise TypeError(f"{', '.join(f'`{k}`' for k in told)}: a decoder is opened with its settings alone; what its calls are about "
                            f"is given to a call, and holds from there on: `with juice.decoder(pc) as decoder: decoder.marginal(..., "
                            f"{told[0]} = ...)`.")
        unknown = sorted(k for k in options if k not in allowed)
        if unknown:
            raise TypeError(f"{', '.join(f'`{k}`' for k in unknown)}: not an option of the session, nor a per-sample input of this "
                            f"circuit's calls (those are {', '.join(f'`{k}`' for k in sorted(allowed))}).")
        self._keywords = frozenset(allowed) - {EXTERNAL_PARAMS_KWARG, "external_params", CHILD_MASS_KWARG}      # (the input distributions')
        self._scope = None
        self._used = False

        # The session's state: what its calls said, whichever way each was answered
        self._structure = None                   # (`_prepare`, and with it:)
        self._group_of = None                    # ... a node group's index there, by `id`
        self._external_layers = None             # ... the sum layers with external parameters
        self._all_or_none = None                 # ... the nodes of those that are given them all or none
        self._paths = None                       # ... the path kernels' side (`paths.Paths`), None: no call of this session's ...
        self._paths_known = False                # ... which is known until the per-sample inputs are forgotten
        self._batch = None                       # the samples of a call: what the state is for (None: no state)
        self._inputs = {}                        # the input distributions' keyword -> `_Told`, given last
        self._read_by = {}                       # ... and the variables of the layers that read it
        self._given = {}                         # the external parameters' key -> `_Given`
        self._entry_of = {}                      # ... and a node's: the key it was given under last
        self._inputs_for = None                  # the batch size the per-sample inputs are of (None: not taken yet)
        self._sharing = None                     # the nodes that read one set of external parameters, by its owner
        self._nodes = {}                         # ... and an entry's, by its key (`_nodes_of`)
        self._masses = {}                        # the child masses put in the last ones given (`_ChildMassMixin._fold_child_mass`)
        self._previous = None                    # the last call's evidence and the `_time` of its rows (None: no copy of it was made)
        self._told = None                        # ... or, of a call that said what it changed, where the caller has it: (data, missing
                                                 # mask, their versions, `_time`); both None: none was given
        self._blank = True                       # no call yet: every variable missing
        self._time = 0                           # how many times rows were selected (`select`) ...
        self._maps = {}                          # ... each time's, with its version: time -> the row each sample continues
        self._since = {}                         # ... and composed: time -> (until when, the row of then each sample continues)
        self._chosen = (0, {})                   # ... and of entries' own rows: when, {(their `rows`, their time): composed}

        # The layers' passes': of their last call, brought up to the session's by the next (`_catch_up`)
        self._planner = None
        self._layout = None
        self._cat_targets = None                 # `kernels.CategoricalTargets` of the input layer (made by the first call)
        self._layers_at = None                   # the `_time` of the rows their buffers hold (None: nothing in them)
        self._caught_up = False                  # ... and all but the evidence is the call's
        self._kwargs = None                      # the per-sample inputs as the layers take them, the rows of ...
        self._inputs_at = 0                      # ... this `_time`
        self._unstaged = {}                      # the keys given since, in order
        self._fresh = {}                         # ... and the input distributions' (`_Told`)
        self._behind = []                        # the variables whose evidence changed since, an array a call

    # ---------------------------------------------------------------------------------------------
    # The session
    # ---------------------------------------------------------------------------------------------

    def __enter__(self) -> "Decoder":
        if self._used:
            raise RuntimeError("A decoder is opened once; make another with `juice.decoder(pc)`.")
        if self.pc.__dict__.get("_open_decoder") is not None:
            raise RuntimeError("This circuit already has an open decoder; close it first.")
        self._used = True
        self._scope = ExitStack()
        self._scope.enter_context(fast_inference(**self._fast_inference))
        self.pc.__dict__["_open_decoder"] = self
        return self

    def __exit__(self, *exc) -> bool:
        try:
            self._scope.close()
        finally:
            self._scope, self._batch, self._node_out, self._previous, self._told, self._paths = None, None, None, None, None, None
            self.pc.__dict__["_open_decoder"] = None
        return False

    def reset(self, keep_external_params: bool = True) -> None:
        """Forget what the session kept, its evidence too: the next call computes its whole answer, and is about nothing observed
        unless it says otherwise. The per-sample inputs stay, unless ``keep_external_params`` is False: every node group then
        has the circuit's own parameters alone, and every input distribution nothing beside them, until a call gives some, as
        in a new session (and the next call may be of any batch size)."""
        self._check_open()
        self._batch = self._previous = self._told = None
        if not keep_external_params:                             # (the path kernels' side forgets its own as the next call starts)
            self._given, self._unstaged, self._inputs_for, self._kwargs = {}, {}, None, None
            if self._inputs:
                self._inputs, self._fresh, self._paths_known = {}, {}, False

    def select(self, rows: torch.Tensor) -> None:
        """Each sample continues a row of the batch as the last call left it: sample ``b`` row ``rows[b]`` -- its evidence, its
        external parameters, its other per-sample inputs and everything computed from them. ``rows``: a 1-D tensor of
        integers, as many as the batch has samples from here on (more or fewer than before, a row in it as often as it is
        continued), not to be written to afterwards; one outside the batch is an error -- on the device, reported at a later
        CUDA call. A tree of continuations grown depth by depth::

            probs = decoder.conditional(x, missing_mask = miss, target_vars = [t], changed_vars = [t - 1], ...)
            rows, tokens = likeliest(probs)                  # the continuations kept: of which row, and by which token
            decoder.select(rows)
            x, miss = x[rows], miss[rows]
            x[:, t], miss[:, t] = tokens, False

        (:meth:`beam`: this loop in one launch, the likeliest of up to 32 rows.) No value is copied where the path kernels answer (:mod:`.paths`): they read what was made before through the rows
        selected since."""
        self._check_open()
        if self._batch is None:
            raise RuntimeError("`select` chooses among the rows of the last call: none was made since the session was "
                               "opened or reset.")
        if not (torch.is_tensor(rows) and rows.dim() == 1 and rows.numel() > 0 and not rows.is_floating_point() and
                not rows.is_complex() and rows.dtype != torch.bool):
            raise TypeError("`select`: `rows` is a 1-D tensor of integers, the row each sample continues.")
        device = self.pc.params.device
        if not rows.is_cuda and not (int(rows.min()) >= 0 and int(rows.max()) < self._batch):
            raise IndexError(f"`select`: rows {int(rows.min())} .. {int(rows.max())} of a batch of {self._batch}.")
        there = rows.is_cuda
        rows = rows.to(device = device, dtype = torch.long).contiguous()
        if there and self._paths is not None:
            self._paths.check_rows(rows, self._batch)
        self._maps[self._time] = (rows, tensor_version(rows))
        self._time += 1
        self._caught_up = False
        if len(self._maps) > _MAPS_MOST:
            times = self._times_given()
            if self._layers_at is not None:
                times.add(self._layers_at)
            if self._previous is not None:
                times.add(self._previous[2])
            if self._told is not None:
                times.add(self._told[4])
            if self._paths is not None:
                times |= self._paths.times()
            self._compose_maps(times)
        self._batch = self._inputs_for = rows.numel()
        if self._paths is not None:
            self._paths._room(self._batch)

    def _rows_since(self, time: int) -> Optional[torch.Tensor]:
        """The row, as rows were numbered at ``time``, that each sample continues: `[B]`, or None (no rows selected since)."""
        now = self._time
        if time == now:
            return None
        at, rows = self._since.get(time, (time, None))
        if at == now:
            return rows
        while at < now:
            chosen, version = self._maps[at]
            if version is not None and chosen._version != version:
                raise RuntimeError("The rows given to `select` were written to in place since: the session reads them where "
                                   "they are. Give it a copy.")
            rows = chosen if rows is None else rows.index_select(0, chosen)
            at += 1
        self._since[time] = (now, rows)
        return rows

    def _times_given(self) -> set:
        """When the per-sample inputs the session has were given, or taken by the layers."""
        return {entry.time for entry in self._given.values() if not entry.one_row} | {told.time for told in self._fresh.values()} | {self._inputs_at}

    def _compose_maps(self, times: set) -> None:
        """The rows selected so far composed for each of ``times`` -- all that something kept is of --, and the rest let go: a
        session that goes on selecting without a reset keeps as many maps as it has values of different times."""
        for time in times:
            self._rows_since(time)
        self._since = {time: self._since[time] for time in times if time in self._since}
        self._maps = {}

    def _rows_of(self, entry: _Given):
        """``(of the tensors read by row, of those read by sample)``: the row of an entry's tensors each sample reads now; None:
        its own, or the one row there is."""
        if entry.one_row:
            return None, None
        own, rows = self._rows_since(entry.time), entry.rows
        if rows is None or own is None:
            return (own if rows is None else rows), own
        if self._chosen[0] != self._time:                        # (entries given together read the same rows: composed once)
            self._chosen = (self._time, {})
        got = self._chosen[1].get((id(rows), entry.time))
        if got is None:
            got = self._chosen[1][(id(rows), entry.time)] = rows.index_select(0, own)
        return got, own

    def _check_open(self):
        if self._scope is None:
            raise RuntimeError("Use the decoder inside its `with` block: `with juice.decoder(pc) as decoder: ...`.")

    def _prepare(self, inputs: bool = False) -> None:
        """What the session has of the circuit, made once, when first needed (``inputs``: whether the call that needs it gives an
        input distribution's, which the path kernels do not read)."""
        if self._structure is None:
            pc = self.pc
            self._structure = Structure.of(pc)
            self._group_of = {id(ns): g for g, ns in enumerate(self._structure.groups)}
            self._external_layers = [layer for lg in pc.inner_layer_groups for layer in lg if isinstance(layer, ParameterizedSumLayer)]
            self._all_or_none = [frozenset(layer.nodes) for layer in self._external_layers if not layer.parameterization.zeros_are_neutral]
        if not self._paths_known and not inputs:
            self._paths, self._paths_known = Paths.of(self), True

    def _begin(self, data: Optional[torch.Tensor], missing_mask: Optional[torch.Tensor], given: Optional[dict],
               rows: Optional[torch.Tensor], changed_vars: Optional[Sequence[int]],
               child_mass: Optional[dict] = None, inputs: Optional[dict] = None, samples: Optional[int] = None) -> tuple:
        """The session's state that of a call -- started (over) where it has none of as many samples --, with the external
        parameters ``given`` by it (``rows``: the row of them each sample reads; ``child_mass``: the log masses given with
        them), the input distributions' ``inputs`` and its evidence (``data`` None: what the session has; it has none: nothing
        observed, ``samples`` rows, or None: as many as the per-sample inputs have). A call refused changes nothing: what it
        says is checked first. Returns the call's evidence: ``data``, ``missing_mask`` as it is given, and that as [B, V]."""
        self._prepare(bool(inputs))
        held = data is None
        if held:
            if missing_mask is not None:
                raise TypeError("`missing_mask` without `data`: a call gives the whole evidence, or none (the session's holds).")
            if changed_vars is not None and len(changed_vars) > 0:
                raise TypeError("`changed_vars` without `data`: the evidence is the last call's, nothing of it changed.")
            data, missing_mask = self._evidence() or self._nothing(given, rows, inputs, samples)
            changed_vars = None
        batch_size = data.size(0)
        if data.size(1) < self._structure.num_vars or not (missing_mask is None or missing_mask.shape == data.shape[:2] or
                                                           missing_mask.shape == data.shape[1:2]):
            raise ValueError(f"Evidence `[B, {self._structure.num_vars}, ..]` and its missing mask, `[B, variables]` or "
                             f"`[variables]`, of shapes {tuple(data.shape)} and "
                             f"{None if missing_mask is None else tuple(missing_mask.shape)}.")
        for name, value in (inputs or {}).items():
            if any(t.dim() > 1 and t.size(0) != batch_size for t in _tensors_of(value)):
                raise ValueError(f"`{name}` has {_tensors_of(value)[0].size(0)} rows for {batch_size} samples: it has one for each.")
        if changed_vars is not None:
            changed_vars = sorted({int(v) for v in changed_vars})
            if changed_vars and not (0 <= changed_vars[0] and changed_vars[-1] < self._structure.num_vars):
                raise ValueError(f"`changed_vars`: variables are 0 .. {self._structure.num_vars - 1}, got {changed_vars}.")
            changed_vars = np.array(changed_vars, dtype = np.int64)
        if given:
            given, nodes, rows = self._checked(given, rows, batch_size, child_mass)
        if self._batch != batch_size:
            self._start(batch_size, nodes if given else {}, inputs or {})
        if given:
            self._take_params(given, nodes, rows)
        if inputs:
            self._take_inputs(inputs)
        self._caught_up = False
        if self._paths is None:                                  # (every call is the layers': what they need of this one made ready
            self._catch_up()                                     # while the GPU ends the last one's work, which the comparison of
        if held:                                                 # the evidence waits for)
            return data, missing_mask, missing_mask if missing_mask.dim() == 2 else missing_mask[None, :].expand(batch_size, -1)
        return data, missing_mask, self._observe(data, missing_mask, changed_vars)

    def _evidence(self) -> Optional[tuple]:
        """The evidence the session was given last, ``(data, missing mask)``, of the rows selected since; None: none since it
        began (over)."""
        if self._previous is not None:
            data, miss, time = self._previous
        elif self._told is not None:
            data, miss, at, miss_at, time = self._told
            if at is None or tensor_version(data) != at or miss is not None and (miss_at is None or tensor_version(miss) != miss_at):
                raise RuntimeError("The evidence the session was given last was written to in place since (or is of `torch.inference_mode`, "
                                   "which does not tell): of a call that says itself what it changed (`changed_vars`) the session keeps no "
                                   "copy. Give it again (`data`, `missing_mask`), or give the session a copy.")
            if miss is None:
                miss = torch.zeros([data.size(1)], dtype = torch.bool, device = data.device)
        else:
            return None
        rows = self._rows_since(time)
        if rows is not None:
            data, miss = data.index_select(0, rows), miss if miss.dim() == 1 else miss.index_select(0, rows)
            if self._previous is not None:
                self._previous = data, miss, self._time
            else:
                self._told = data, miss, tensor_version(data), tensor_version(miss), self._time
        return data, miss

    def _nothing(self, given: Optional[dict], rows: Optional[torch.Tensor], inputs: Optional[dict], samples: Optional[int]) -> tuple:
        """The evidence of a call that is given none in a session that has none, ``(data, missing mask)``: nothing observed, in
        ``samples`` rows, or None: as many as the per-sample inputs have, the call's (``given``, ``rows``, ``inputs``) or the session's."""
        if samples is None:
            sizes = [t.size(0) for v in (inputs or {}).values() for t in _tensors_of(v) if t.dim() > 1]
            sizes += [t.size(0) for v in (given or {}).values() for t in _tensors(v) if torch.is_tensor(t) and t.dim() > 0] if not torch.is_tensor(rows) else [rows.numel()]
            samples = max(sizes, default = 1)
            if samples == 1:                                     # (those that the call replaces do not count)
                samples = self._inputs_batch(frozenset().union(*(self._nodes_of(key) for key in given or ())), inputs or ()) or 1
        first = self.pc.input_layer_group[0]
        return (torch.zeros([samples, self._structure.num_vars], dtype = first.get_data_dtype(), device = self.pc.params.device),
                torch.ones([samples, self._structure.num_vars], dtype = torch.bool, device = self.pc.params.device))

    def _start(self, batch_size: int, nodes: dict, inputs: dict) -> None:
        """Start (over) at ``batch_size``: nothing kept but the per-sample inputs -- which are of one batch size (but external
        parameters of one row, every sample's): those of another are all this call's (``nodes``: those it gives external
        parameters, by key; ``inputs``: the input distributions')."""
        stay = {}
        if self._inputs_for != batch_size:
            now = set().union(*nodes.values())                   # (the others' were made for `_inputs_for` samples)
            left = {key: entry for key, entry in self._given.items() if entry.nodes - now}
            stay = {key: entry for key, entry in left.items() if entry.one_row and entry.as_given()}
            missing = set().union(*(entry.nodes for key, entry in left.items() if key not in stay)) - now
            others = sorted(name for name, told in self._inputs.items() if name not in inputs and any(t.dim() > 1 for t in _tensors_of(told.value)))
            if missing or others:
                raise ValueError(
                    f"The session's per-sample inputs are of {self._inputs_for} samples, the call is of "
                    f"{batch_size}: at another batch size a session starts over, and the call has to give "
                    + " and ".join([f"the external parameters of every node group that has some ({len(missing)} were not given)"] * bool(missing) +
                                   [f"`{name}`" for name in others]) +
                    ", or the session to be told to forget them (`reset(keep_external_params = False)`).")
            self._kwargs, self._inputs_at, self._inputs_for = {}, self._time, batch_size
            self._fresh = {name: told for name, told in self._inputs.items() if name not in inputs}
            self._given, self._unstaged = stay, {key: True for key in stay}
            if self._paths is not None:
                self._paths.forget_params()
        # (of the rows selected so far, what the inputs kept are read through)
        times = self._times_given()
        self._since = {time: got for time, got in self._since.items() if time in times}
        kept = min(self._since[time][0] if time in self._since else time for time in times)
        self._maps = {time: rows for time, rows in self._maps.items() if time >= kept}
        self._batch, self._layers_at = batch_size, None
        self._previous, self._told, self._blank = None, None, True
        self._behind = [np.arange(self._structure.num_vars)]
        if self._paths is not None:
            self._paths.start(batch_size)
            if stay:
                self._paths.observe_params({ns: (tensors, entry) for key, entry in stay.items() for ns, tensors in self._by_node(key).items()})

    # ---------------------------------------------------------------------------------------------
    # Per-sample inputs
    # ---------------------------------------------------------------------------------------------

    def _inputs_of_call(self, inputs: dict) -> dict:
        """The input distributions' keywords of a call (None: not given)."""
        unknown = sorted(k for k in inputs if k not in self._keywords)
        if unknown:
            raise TypeError(f"{', '.join(f'`{k}`' for k in unknown)}: not a per-sample input of this circuit (those are "
                            f"{', '.join(f'`{k}`' for k in sorted({EXTERNAL_PARAMS_KWARG, 'external_params', *self._keywords}))}).")
        return {k: v for k, v in inputs.items() if v is not None}

    def _take_inputs(self, inputs: dict) -> None:
        """The input distributions' ``inputs`` are the session's from here on: of those that are others than it has, the variables
        that read them count as changed."""
        new = {name: value for name, value in inputs.items() if not (name in self._inputs and self._inputs[name].again(value, self._time))}
        if not new:
            return
        for name, value in new.items():
            self._inputs[name] = self._fresh[name] = _Told(value, self._time)
            if name not in self._read_by:
                self._read_by[name] = [layer.vids.view(-1).cpu().numpy() for layer in self.pc.input_layer_group if name in layer.dist.call_kwargs]
        self._paths, self._paths_known = None, True              # (they read none of these)
        self._behind.append(np.unique(np.concatenate([vs for name in new for vs in self._read_by[name]])).astype(np.int64))

    def _params_of_call(self, sum_external_params, external_params, rows, child_mass) -> Optional[dict]:
        """A call's external parameters, by node or group name (either keyword's, as a forward takes them), or None."""
        kwargs = {k: v for k, v in ((EXTERNAL_PARAMS_KWARG, sum_external_params), ("external_params", external_params))
                  if v is not None}
        self.pc._check_external_params_kwargs(kwargs)
        given = kwargs.get(EXTERNAL_PARAMS_KWARG) or None
        if given is None and rows is not None:
            raise TypeError(f"`{EXTERNAL_PARAMS_ROWS_KWARG}` is the row of a call's external parameters each sample reads: it "
                            f"gives none.")
        if given is None and child_mass:
            raise TypeError(f"`{CHILD_MASS_KWARG}` goes with the external parameters of a call: it gives none.")
        return given

    def _nodes_of(self, key) -> frozenset:
        """The nodes an entry under ``key`` goes to: the node, or the group's, and those sharing their storage."""
        pc = self.pc
        group = pc.external_params_groups[key] if isinstance(key, str) else key
        kept = self._nodes.get(key)
        if kept is not None and kept[0] is group:
            return kept[1]
        named = group[0] if isinstance(key, str) else [key]
        if self._sharing is None:                                # the nodes of every storage
            self._sharing = {}
            for ns in pc.external_params_nodes:
                self._sharing.setdefault(pc._ext_ns_static(ns)[1], []).append(ns)
        nodes = frozenset(other for ns in named for other in self._sharing[pc._ext_ns_static(ns)[1]])
        self._nodes[key] = (group, nodes)
        return nodes

    def _checked(self, given: dict, rows: Optional[torch.Tensor], batch_size: int, child_mass: Optional[dict] = None):
        """``(given, each key's nodes, rows)`` of a call's external parameters, each entry its tensors, or why they are refused:
        ``rows`` -- `[B]` integers, the row of them each sample reads -- or a row a sample, each tensor; or one for all. The
        child masses the circuit has registered are in them (`TensorCircuit.register_child_mass`; ``child_mass``: those given)."""
        pc = self.pc
        given = {key: _tensors(value) for key, value in given.items()}
        num_rows = None
        if rows is not None:
            if not (torch.is_tensor(rows) and rows.dim() == 1 and rows.numel() == batch_size and
                    not rows.is_floating_point() and not rows.is_complex() and rows.dtype != torch.bool):
                raise TypeError(f"`{EXTERNAL_PARAMS_ROWS_KWARG}`: a 1-D tensor of integers, one a sample ({batch_size}), the "
                                f"row of the external parameters each reads.")
            num_rows = 1                                         # (as many as any of them has that is read by row)
            for key, ts in given.items():
                ns = pc.external_params_groups[key][0][0] if isinstance(key, str) else key
                own = ns.parameterization.per_sample_slots(ns)
                num_rows = max([num_rows] + [t.size(0) for slot, t in enumerate(ts) if slot not in own and
                                             torch.is_tensor(t) and t.dim() > 0])
            if not rows.is_cuda and not (int(rows.min()) >= 0 and int(rows.max()) < num_rows):
                raise IndexError(f"`{EXTERNAL_PARAMS_ROWS_KWARG}` reads rows {int(rows.min())} .. {int(rows.max())} of "
                                 f"external parameters with {num_rows}.")
            there = rows.is_cuda
            rows = rows.to(device = pc.params.device, dtype = torch.long).contiguous()
        num = batch_size if num_rows is None else num_rows
        ask = given if self._paths is None else {key: ts for key, ts in given.items() if not self._paths.fits(key, ts, num, batch_size)}
        if ask:
            pc._check_external_entries(ask, num, call_batch = batch_size, shared = True)
        nodes = {key: self._nodes_of(key) for key in given}
        if sum(len(ns) for ns in nodes.values()) != len(frozenset().union(*nodes.values())):
            raise ValueError("A node group was given external parameters twice in one call (through two entries).")
        if self._all_or_none:
            have = frozenset().union(*nodes.values(), *(entry.nodes for entry in self._given.values()))
            for layer in self._all_or_none:
                if 0 < len(layer & have) < len(layer):
                    raise NotImplementedError(
                        f"{len(layer - have)} of the {len(layer)} node groups of a sum layer were given no external parameters, and "
                        f"`{type(next(iter(layer)).parameterization).__name__}` has none that change nothing "
                        f"(`SumParameterization.zeros_are_neutral`): give them all.")
        if rows is not None and there and self._paths is not None:
            self._paths.check_rows(rows, num_rows)
        if pc.child_mass_links or child_mass:
            given, _ = pc._fold_child_mass(given, child_mass, {EXTERNAL_PARAMS_ROWS_KWARG: rows}, batch_size, shared = True,
                                           made = self._masses)
        return given, nodes, rows

    def _take_params(self, given: dict, nodes: dict, rows: Optional[torch.Tensor]) -> None:
        """The external parameters ``given`` (`_checked`) are the session's from here on, in place of what their ``nodes`` had."""
        new = [key for key, ts in given.items()
               if not (key in self._given and self._given[key].unchanged(ts, rows, self._time))]
        if not new:
            return
        for key in new:
            for ns in nodes[key]:                                # (the entry a node had: under another name than this one's?)
                had = self._entry_of.get(ns)
                if had is not None and had != key and had in self._given:
                    self._given[had].replaced(nodes[key])
                    if not self._given[had].nodes:
                        del self._given[had]
                        self._unstaged.pop(had, None)
                self._entry_of[ns] = key
            one = next(iter(nodes[key]))
            self._given[key] = _Given(key, given[key], nodes[key], rows, self._time, one.parameterization.per_sample_slots(one))
            self._unstaged.pop(key, None)                        # (the last one given the last staged)
            self._unstaged[key] = True
        if self._paths is not None:
            self._paths.observe_params({ns: (tensors, self._given[key]) for key in new
                                        for ns, tensors in self._by_node(key).items()})

    def _by_node(self, key) -> dict:
        """``{node: its tensors}`` of an entry: the given ones, or the slices of a registered group's."""
        pc, entry = self.pc, self._given[key]
        if not isinstance(key, str):
            return {ns: entry.tensors for ns in entry.nodes}
        members, dim = pc.external_params_groups[key]
        of = pc._group_slices(key) or range(len(members))
        firsts = {}                                              # (nodes that share a slice: one of them)
        for ns, sl in zip(members, of):
            firsts.setdefault(sl, ns)
        shapes = [firsts[sl].parameterization.tensor_shapes(firsts[sl], 1) for sl in sorted(firsts)]
        slices = list(zip(*(torch.split(t, [sh[slot][dim] for sh in shapes], dim = dim)
                            for slot, t in enumerate(entry.tensors))))
        by_owner = {pc._ext_ns_static(ns)[1]: slices[sl] for ns, sl in zip(members, of)}
        return {ns: by_owner[pc._ext_ns_static(ns)[1]] for ns in entry.nodes}

    def _refuse_written(self) -> None:
        """Raise where external parameters read in place were written to since the session was given them: any of them, the
        layers' passes reading whole layers' (the path kernels' calls ask for the entries they read)."""
        for entry in self._given.values():
            entry.refuse_written()
        for name, told in self._inputs.items():                  # (of rows selected since the layers have a copy)
            if (name in self._fresh or (self._kwargs or {}).get(name) is told.value) and not told.unchanged():
                raise RuntimeError(f"`{name}` was written to in place since the session was given it: it reads the tensors where they are, and "
                                   f"what it keeps was made with what they held. Give them again (`{name}` of a call), or give the session a copy.")

    # ---------------------------------------------------------------------------------------------
    # The layers' passes brought up to the session
    # ---------------------------------------------------------------------------------------------

    def _catch_up(self) -> None:
        """What the calls since the layers' last one changed, made known to them: their buffers started (over) where another
        pass of the circuit ran -- or no call yet --, else holding the rows selected since; the external parameters given
        since staged; and their planner told."""
        pc = self.pc
        if not self._caught_up:
            self._refuse_written()
            self._plan_layers()
            if self._layers_at is None or getattr(pc, "_num_runs", 0) != self._runs:
                self._start_layers()
            elif self._layers_at != self._time:
                self._select_layers(self._rows_since(self._layers_at))
            self._layers_at = self._time
            self._catch_up_inputs()
            self._caught_up = True
        for changed in self._behind:
            self._planner.observe(changed)
        self._behind = []

    def _plan_layers(self) -> None:
        """The layers' planner and layout, made once."""
        if self._planner is None:
            self._planner = Planner(None, self._structure)
            self._layout = _Layout(self.pc, self._planner)

    def _start_layers(self) -> None:
        """The layers' buffers at the session's batch size, nothing valid in them."""
        pc, batch_size = self.pc, self._batch
        pc._init_buffer(name = "node_mars", shape = (pc.num_nodes, batch_size), set_value = 0.0)
        pc._init_buffer(name = "element_mars", shape = (pc.num_elements, batch_size), set_value = -float("inf"))
        self._node_out = torch.full([pc.num_nodes, batch_size], -float("inf"), device = pc.node_mars.device)
        self._node_out[pc._root_node_range[0]:pc._root_node_range[1], :] = 0.0
        self._planner.reset()
        self._log_p = None                       # [B]: log p of the last call's evidence, the next seeds' scale
        self._runs = getattr(pc, "_num_runs", 0)
        self._fit_layers(batch_size)

    def _select_layers(self, rows: torch.Tensor) -> None:
        """The layers' buffers with the rows ``rows`` of theirs in place of their own: the values as valid as they were -- but
        not what the layers of external parameters kept of their last forwards (`Planner.forget_kept`)."""
        pc, batch_size, L = self.pc, rows.numel(), self._layout
        values = pc.node_mars.index_select(1, rows)
        same = pc.node_mars.size(1) == batch_size
        pc._init_buffer(name = "node_mars", shape = (pc.num_nodes, batch_size))
        pc.node_mars.copy_(values)
        self._node_out = self._node_out.index_select(1, rows)
        if self._log_p is not None:
            self._log_p = self._log_p.index_select(0, rows)
        self._planner.forget_kept(L.gated[L.layer_of])
        if not same:
            pc._init_buffer(name = "element_mars", shape = (pc.num_elements, batch_size), set_value = -float("inf"))
            self._fit_layers(batch_size)

    def _fit_layers(self, batch_size: int) -> None:
        """What the passes launch at ``batch_size``."""
        pc = self.pc
        # Group runs at this batch size: per kind of inner pass, the layers that compute only the rows a call needs
        # (`_GROUP_RUNS_MIN_WORK`; their row index made only then), and which partitions of a sum layer's forward can
        # (`SumLayer.forward_runs_ok`)
        L = self._layout
        big = L.num_edges * batch_size >= _GROUP_RUNS_MIN_WORK
        self._row_index = L.row_index({name: [l for l in ls if big[l]] for name, ls in L.splittable.items()})
        self._runs_on = {}
        for name, ix in self._row_index.items():
            on = np.zeros([big.size], dtype = bool)
            on[ix.layers] = True
            self._runs_on[name] = on
        alg = pc.default_propagation_alg
        self._fw_ok = {}
        for l in np.flatnonzero(self._runs_on["sum_fw"]).tolist():
            k = int(L.group[l])
            self._fw_ok[l] = pc.inner_layer_groups[k][int(L.index[l])].forward_runs_ok(
                batch_size, alg if isinstance(alg, str) else alg[k], 1.0, pc.node_mars.is_cuda)
        self._group_runs = bool(any(on.any() for on in self._runs_on.values()))

        # Fused passes at this batch size: the sum layers whose every partition forms its children's element values
        # itself (`SumLayer.fuses_children` / `fuses_children_backward`): no product layer forward runs for them
        self._fw_fused = np.zeros([L.kind.size], dtype = bool)
        self._bk_fused = np.zeros([L.kind.size], dtype = bool)
        if _FUSE_FORWARD or _FUSE_BACKWARD:
            for l in np.flatnonzero((L.kind == SUM) & ~L.gated).tolist():
                k = int(L.group[l])
                layer = pc.inner_layer_groups[k][int(L.index[l])]
                layer_alg = alg if isinstance(alg, str) else alg[k]
                if _FUSE_FORWARD and batch_size < _FUSE_FORWARD_BELOW_BATCH:
                    self._fw_fused[l] = all(layer.fuses_children(batch_size, layer_alg, 1.0, pc.params.dim(),
                                                                 pc.node_mars.is_cuda))
                if _FUSE_BACKWARD:
                    self._bk_fused[l] = all(layer.fuses_children_backward(batch_size, "LL", False, pc.params.dim()))
        self._any_fused = bool(self._fw_fused.any() or self._bk_fused.any())

    def _catch_up_inputs(self) -> None:
        """The per-sample inputs as the layers take them (``_kwargs``) the session's: the rows selected since of what is there,
        and the external parameters given since staged, a row a sample."""
        pc, batch_size = self.pc, self._inputs_for               # (theirs: a draw without evidence asks after a reset, too)
        if self._inputs_at != self._time:
            rows, staged = self._rows_since(self._inputs_at), self._kwargs.pop(EXTERNAL_PARAMS_KWARG, None)
            self._kwargs.pop(EXTERNAL_PARAMS_BUFFER_KWARG, None)
            self._kwargs = {name: _select_rows(value, rows) for name, value in self._kwargs.items()}
            if staged is not None:
                mine = {}                                        # (one node a storage; copies, before the buffer is cut anew)
                for ns, views in staged.items():
                    owner = pc._ext_ns_static(ns)[1]
                    if owner not in mine:
                        mine[owner] = (ns, tuple(t.index_select(0, rows) for t in ns.parameterization.from_storage(ns, views)))
                pc._restage_external_params(self._kwargs, dict(mine.values()), batch_size, _STAGING)
            self._inputs_at = self._time
        for name, told in self._fresh.items():
            rows = self._rows_since(told.time)
            self._kwargs[name] = told.value if rows is None else _select_rows(told.value, rows)
        self._fresh = {}
        if not self._unstaged:
            return
        keys, given, nodes = list(self._unstaged), {}, set()
        self._planner.observe_params([self._group_of[id(ns)] for key in keys for ns in self._given[key].nodes])
        for key in keys:                                         # in the order given: the later one's where two name a node
            entry, mine = self._given[key], self._nodes_of(key)
            if nodes & mine:
                pc._restage_external_params(self._kwargs, given, batch_size, _STAGING)
                given, nodes = {}, set()
            by_row, own = self._rows_of(entry)
            given[key] = tuple(_row_a_sample(t, own if slot in entry.own else by_row, batch_size)
                               for slot, t in enumerate(entry.tensors))
            nodes |= mine
        pc._restage_external_params(self._kwargs, given, batch_size, _STAGING)
        if self._paths is None:                                  # (else the path kernels read them where they are too)
            in_place = self._kwargs[EXTERNAL_PARAMS_KWARG].in_place_owners
            for key in keys:
                if not all(pc._ext_ns_static(ns)[1] in in_place for ns in self._nodes_of(key)):
                    self._given[key].copied()
        self._unstaged = {}
        self._fill()

    def _fill(self) -> None:
        """Zeros for the groups given no external parameters in a layer where others were given some: its kernels read
        every group's (where zeros change nothing: `_checked` refuses the call otherwise)."""
        fill = self._zeros_beside(self._kwargs[EXTERNAL_PARAMS_KWARG], self._inputs_for)
        if fill:
            self._planner.observe_params([self._group_of[id(ns)] for ns in fill])
            self.pc._restage_external_params(self._kwargs, fill, self._inputs_for, _STAGING)

    def _zeros_beside(self, have, batch_size: int) -> dict:
        """``{node: zeros}`` of the nodes without external parameters in a layer where others, those in ``have``, have some."""
        fill = {}
        for layer in self._external_layers:
            missing = [ns for ns in layer.nodes if ns not in have]
            if len(missing) == len(layer.nodes):
                continue
            for ns in missing:                                   # (each its own: one set for several is a case of its own
                fill[ns] = tuple(torch.zeros(shape, device = self.pc.params.device)   # to LowRank's kernels)
                                 for shape in ns.parameterization.tensor_shapes(ns, batch_size))
        return fill

    # ---------------------------------------------------------------------------------------------
    # Evidence
    # ---------------------------------------------------------------------------------------------

    def _observe(self, data: torch.Tensor, missing_mask: Optional[torch.Tensor],
                 changed_vars: Optional[np.ndarray]) -> torch.Tensor:
        """Tell both sides which variables' evidence the call changed -- the caller's word (``changed_vars``), or by comparing it
        with the last call's (read back: the host waits) -- and keep a copy of it for the next. Returns the call's missing
        mask, [B, V]."""
        B, V = data.size(0), data.size(1)
        if missing_mask is None:
            miss = torch.zeros([1, V], dtype = torch.bool, device = data.device).expand(B, V)
        elif missing_mask.dim() == 1:
            miss = missing_mask[None, :].expand(B, V)
        else:
            miss = missing_mask
        num_vars = self._structure.num_vars
        if changed_vars is not None:
            changed, seen = changed_vars, None                   # (seen: those before, and what changed)
            self._previous = None                                # (no copy: a call that does not say so compares with none)
            self._told = data, missing_mask, tensor_version(data), None if missing_mask is None else tensor_version(missing_mask), self._time
        else:
            facts, known = [], False
            if self._previous is not None and self._previous[0].shape[1:] == data.shape[1:]:
                x0, m0, at = self._previous
                rows = self._rows_since(at)
                if rows is not None:
                    x0, m0 = x0.index_select(0, rows), m0.index_select(0, rows)
                differ = data != x0
                if differ.dim() == 3:                                    # soft evidence: a variable's whole slice
                    differ = differ.any(dim = 2)
                facts.append(((miss != m0) | (~miss & differ)).any(dim = 0))
                known = True
            if self._paths is not None:
                facts.append((~miss).any(dim = 0))
            if facts:
                facts = torch.stack(facts).cpu().numpy()[:, :num_vars] if len(facts) > 1 else [facts[0].cpu().numpy()[:num_vars]]
            seen = facts[-1] if self._paths is not None else None
            if known:
                changed = np.flatnonzero(facts[0])
            elif self._blank and self._paths is not None:        # (every variable was missing)
                changed = np.flatnonzero(seen)
            else:
                changed = np.arange(num_vars)
            self._remember(data, miss)
        if self._paths is not None:
            self._paths.observe(changed, seen)
        self._blank = False
        if changed.size > 0:
            self._behind.append(changed)
            if len(self._behind) > _BEHIND_MOST:                 # (many calls of the path kernels' in a row)
                self._behind = [np.unique(np.concatenate(self._behind))]
        return miss

    def _remember(self, data: torch.Tensor, miss: torch.Tensor) -> None:
        """Keep a copy of the call's evidence (never the caller's tensors), in the session's own buffers."""
        prev, self._told = self._previous, None
        if prev is not None and prev[0].shape == data.shape and prev[0].dtype == data.dtype:
            prev[0].copy_(data)
            prev[1].copy_(miss)
            self._previous = (prev[0], prev[1], self._time)
        else:
            self._previous = (data.clone(), miss.clone(), self._time)

    # ---------------------------------------------------------------------------------------------
    # Queries
    # ---------------------------------------------------------------------------------------------

    def marginal(self, data: Optional[torch.Tensor] = None, missing_mask: Optional[torch.Tensor] = None,
                 sum_external_params: Optional[dict] = None, external_params: Optional[dict] = None,
                 external_params_rows: Optional[torch.Tensor] = None,
                 changed_vars: Optional[Sequence[int]] = None, child_mass: Optional[dict] = None, **inputs) -> torch.Tensor:
        """``log p(e)`` of every sample, as :func:`pyjuice.queries.marginal`: ``[B, root nodes]``.

        ``data`` and ``missing_mask``, this query's and the others': the whole evidence, the session's from this call on; without
        ``data`` the query is about what the session has -- of the rows selected since --, or where it has none (yet, or since
        :meth:`reset`) about nothing observed, as many rows as the per-sample inputs have.

        ``sum_external_params`` (``external_params`` alike), this query's and the others': new external parameters, by
        node or group name, of all or some of the nodes -- the session's from this call on (:mod:`.session`) --, each tensor
        a row a sample, one row for all of them, or, with ``external_params_rows`` (`[B]` integers), read by sample ``b`` at
        row ``external_params_rows[b]`` (but a per-sample prior, `SumParameterization.per_sample_slots`: a row a sample).
        ``child_mass``: with them, the log masses the caller has already of children weighed by them
        (`TensorCircuit.register_child_mass`): a row a sample, or one row for all. ``inputs``: the keywords the input
        distributions read (``categorical_evidence_logp``, ...), a row a sample, the session's from here on alike.

        ``changed_vars``, this query's and the others': the variables whose evidence -- value, or missing or not -- is not, in
        some sample, what the last call's was (before the first, every variable missing; after `select`, of the row the sample
        continues). The caller's word: nothing is compared, so the host does not wait for the GPU, and a variable left out
        that did change makes wrong answers, silently."""
        self._check_open()
        pc = self.pc
        data, missing_mask, _ = self._begin(data, missing_mask,
                                            self._params_of_call(sum_external_params, external_params, external_params_rows, child_mass),
                                            external_params_rows, changed_vars, child_mass, self._inputs_of_call(inputs) if inputs else None)
        self._catch_up()
        # Cuts read stored outsides in absolute terms: only where a backward computes them exactly (see the module)
        cuts = self.early_stop and pc.precision == "fp32" and not self._layout.has_external
        plan = self._planner.marginal(cuts = cuts)
        kwargs = dict(self._kwargs, missing_mask = missing_mask)
        rows = _Rows(self._layout)
        rows.add("cut", plan.cut)
        rows.upload(pc.node_mars.device)
        self._forward(plan.recompute, data, kwargs)
        if plan.cut.size == 0:
            lls = pc.node_mars[pc._root_node_range[0]:pc._root_node_range[1], :].permute(1, 0).clone()
        else:
            cut = rows.get("cut")
            lls = torch.logsumexp(_get(pc.node_mars, cut) + _get(self._node_out, cut), dim = 0)[:, None]
        if self.early_stop:
            self._log_p = lls[:, 0].clone()
        self._planner.commit(plan)
        return lls

    def conditional(self, data: Optional[torch.Tensor] = None, missing_mask: Optional[torch.Tensor] = None,
                    target_vars: Optional[Sequence[int]] = None, sum_external_params: Optional[dict] = None,
                    external_params: Optional[dict] = None, external_params_rows: Optional[torch.Tensor] = None,
                    changed_vars: Optional[Sequence[int]] = None, child_mass: Optional[dict] = None, **inputs) -> torch.Tensor:
        """``P(x_t = v | e)`` of every target, as :func:`pyjuice.queries.conditional`: ``[B, targets, categories]``;
        ``data``, ``missing_mask``, ``sum_external_params``, ``external_params_rows``, ``changed_vars``, ``child_mass`` and
        ``inputs``: as :meth:`marginal`'s."""
        self._check_open()
        data, missing_mask, miss = self._begin(data, missing_mask,
                                               self._params_of_call(sum_external_params, external_params, external_params_rows, child_mass),
                                               external_params_rows, changed_vars, child_mass, self._inputs_of_call(inputs) if inputs else None)
        targets = None if target_vars is None else [int(t) for t in target_vars]
        out = self._conditional_by_paths(data, miss, targets)
        return self._conditional_by_layers(data, missing_mask, targets) if out is None else out

    def _conditional_by_paths(self, data, miss, targets) -> Optional[torch.Tensor]:
        """The conditional by the path kernels, a target at a time, or None where they do not serve one of them."""
        if self._paths is None or targets is None or not 0 < len(targets) <= _PATHS_MOST or data.dim() != 2 or \
                data.dtype != torch.long or len(set(targets)) < len(targets):   # (a variable listed twice answers once)
            return None
        out = []
        for t in targets:
            probs = self._paths.conditional(t, data, miss)
            if probs is None:
                return None
            out.append(probs)
        return out[0][:, None, :] if len(out) == 1 else torch.stack(out, dim = 1)

    def _conditional_by_layers(self, data, missing_mask, target_vars) -> torch.Tensor:
        """... by the layers' passes."""
        self._catch_up()
        pc = self.pc
        targets = list(range(pc.num_vars)) if target_vars is None else target_vars
        # Stored outsides seed the pass once the scale of its flows is known (`_backward`); before, the pass starts at
        # the root from its inside, as a full backward does
        reuse = self.early_stop and self._log_p is not None
        plan = self._planner.conditional(targets, reuse = reuse, keeps_values = self._keeps_values())
        kwargs = dict(self._kwargs, missing_mask = missing_mask, target_vars = target_vars)
        rows = self._conditional_rows(plan, targets, reuse)
        self._forward(plan.recompute, data, kwargs)
        if reuse:
            scale = self._log_p
        else:
            scale = pc.node_mars[pc._root_node_range[0]:pc._root_node_range[1]].logsumexp(dim = 0)
        self._backward(plan, kwargs, scale, reuse, rows)

        if self.early_stop:
            visited = rows.get("visited")
            if visited is not None:
                _put(self._node_out, visited,
                     _get(pc.node_flows, visited) - _get(pc.node_mars, visited) + scale[None, :])
            log_p = self._normalize_target_flows(rows, len(targets))
            if log_p is not None:
                self._log_p = log_p + scale

        # A Categorical layer's one target on consecutive nodes and table rows: three launches (`kernels`); the input
        # layer's general backward otherwise
        if self._cat_targets is None or self._cat_targets.layer is not pc.input_layer_group[0]:
            self._cat_targets = kernels.CategoricalTargets(pc.input_layer_group[0])
        out = kernels.categorical_conditional(self._cat_targets, pc.node_flows, target_vars)
        if out is None:
            out = distributions.backward(pc.input_layer_group[0], data, pc.node_flows, pc.node_mars,
                                         **dict(kwargs, logspace_flows = True))
        self._planner.commit(plan, outsides = self.early_stop)
        return out

    def sample(self, data: Optional[torch.Tensor] = None, missing_mask: Optional[torch.Tensor] = None, *,
               num_samples: Optional[int] = None, target_vars: Optional[Sequence[int]] = None,
               return_conditional: bool = False, sum_external_params: Optional[dict] = None,
               external_params: Optional[dict] = None, external_params_rows: Optional[torch.Tensor] = None,
               changed_vars: Optional[Sequence[int]] = None, child_mass: Optional[dict] = None, **options):
        """Samples of the circuit, as :func:`pyjuice.queries.sample`, given the session's evidence (``data`` and ``missing_mask``, or what
        an earlier call gave: :meth:`marginal`)::

            decoder.marginal(x, missing_mask = miss, sum_external_params = given)
            y = decoder.sample()                                 # [B, V]: the missing variables of every row drawn, given all of that
            z = decoder.sample(num_samples = 8)                  # [B, 8, V]: eight times

        A sample is of the input dtype, drawn from ``p(x | e)`` -- the missing variables sampled, the observed ones equal to the
        evidence (under soft evidence, a variable's slice, every variable is drawn). The session's evidence stays what it was: a
        drawn value is evidence where a later call says so.

        ``target_vars``: these variables alone drawn (where missing), the others as the evidence has them. ``return_conditional``,
        for one target and one draw a row: ``(samples, the conditional it was drawn from)``, the latter as :meth:`conditional`
        returns it.

        How: one target, by its conditional. Several, or all missing variables, where the kernels take them, one after the
        other, each from its conditional given those before -- which is a draw of them together --, up to 32 of them in one
        launch (:mod:`.walk`); else by the sampler's walk from the root, after the forward it needs: the rows of the variables
        whose evidence changed since the last call, up to the root (every node must be current -- the walk may reach any -- so no
        marginal's cut).

        In a session that has no evidence: samples from ``p(x)``, ``num_samples`` in all, ``[num_samples, V]``, or None: one under
        each row of the per-sample inputs, as :func:`pyjuice.queries.sample` takes them. No forward: the draw reads the parameters.

        ``sum_external_params``, ``external_params_rows``, ``changed_vars``, ``child_mass`` and, among the ``options``, the input
        distributions' keywords: as :meth:`marginal`'s. The other ``options``: the sampler's own (``fuse_top_down``; its CUDA graphs
        the session's scope's)."""
        self._check_open()
        # (its own options aside, what the sampler is given that it does not read it would not say)
        inputs = self._inputs_of_call({k: options.pop(k) for k in [k for k in options if k not in _SAMPLER and k[0] != "_"]}) if options else None
        given = self._params_of_call(sum_external_params, external_params, external_params_rows, child_mass)
        if data is None and self._previous is None and self._told is None:
            if missing_mask is not None:
                raise TypeError("`missing_mask` without `data`: a call gives the whole evidence, or none (the session's holds).")
            if target_vars is not None or return_conditional or changed_vars is not None:
                raise TypeError("`target_vars`, `return_conditional` and `changed_vars` are of a draw given evidence (`data`), which the "
                                "session has none of.")
            return self._sample_from_nothing(num_samples, given, external_params_rows, child_mass, inputs, options)
        targets = None if target_vars is None else [int(t) for t in target_vars]
        if return_conditional and (targets is None or len(targets) != 1 or num_samples is not None):
            raise TypeError("`return_conditional`: the conditional of the one variable drawn (`target_vars = [t]`), once a row.")
        if num_samples is not None and int(num_samples) < 1:
            raise ValueError(f"`num_samples`: how many times to draw, got {num_samples}.")
        data, missing_mask, miss = self._begin(data, missing_mask, given, external_params_rows, changed_vars, child_mass, inputs)
        if num_samples is None:
            return self._sample_rows(data, missing_mask, miss, targets, return_conditional, options)
        # Several a row: of the rows taken as often, which are the session's as they were after it
        B, each, out = data.size(0), int(num_samples), []
        most = max(1, min(_DRAWN_ROWS, _DRAWN_VALUES // self.pc.num_nodes) // B)
        while each > 0:
            k = min(each, most)
            each -= k
            if k > 1:
                rows = torch.arange(B, device = self.pc.params.device).repeat_interleave(k)
                self.select(rows)
                mine = miss.index_select(0, rows.to(miss.device))
                out.append(self._sample_rows(data.index_select(0, rows.to(data.device)), mine, mine, targets, False, options).view(B, k, -1))
                self.select(torch.arange(0, B * k, k, device = rows.device))
            else:
                out.append(self._sample_rows(data, missing_mask, miss, targets, False, options)[:, None])
        return out[0] if len(out) == 1 else torch.cat(out, dim = 1)

    def _sample_from_nothing(self, num_samples: Optional[int], given: Optional[dict], rows: Optional[torch.Tensor], child_mass: Optional[dict],
                             inputs: Optional[dict], options: dict) -> torch.Tensor:
        """Samples with nothing observed, ``num_samples`` or one a row of the per-sample inputs (the session's from here on where
        the call gives some)."""
        from ..sample import sample as sample_query              # (the package imports this module)
        if num_samples is None and not (given or inputs):
            num_samples = self._inputs_batch()
            if num_samples is None:
                raise TypeError("`num_samples`: how many samples to draw (the session has neither evidence nor per-sample inputs "
                                "to take it from).")
        if given or inputs or (self._given or self._inputs) and self._inputs_for != num_samples:
            num_samples = self._begin(None, None, given, rows, None, child_mass, inputs, num_samples)[0].size(0)
        self._refuse_written()
        return sample_query(self.pc, num_samples = num_samples, conditional = False, **options, **self._draw_inputs())

    def _sample_rows(self, data, missing_mask, miss, targets: Optional[Sequence[int]], return_conditional: bool, options: dict):
        """A draw of every row of the call's evidence."""
        from ..sample import sample as sample_query
        pc = self.pc
        if return_conditional or (targets is not None and len(targets) == 1 and data.dim() == 2 and
                                  all(layer.dist_signature in _DISCRETE for layer in pc.input_layer_group)):
            return self._sample_one(data, missing_mask, miss, targets[0], return_conditional)
        if not options:
            out = self._sample_in_turn(data, miss, targets)
            if out is not None:
                return out
        self._catch_up()
        plan = self._planner.marginal(cuts = False)
        self._forward(plan.recompute, data, dict(self._kwargs, missing_mask = missing_mask))
        if self.early_stop:                                  # the root's inside: the next conditional's scale
            self._log_p = pc.node_mars[pc._root_node_range[0]:pc._root_node_range[1]].logsumexp(dim = 0)
        self._planner.commit(plan)
        with self._as_forward():
            out = sample_query(pc, conditional = True, **options, **self._draw_inputs())
        if data.dim() == 2:
            if targets is not None:
                mine = torch.zeros([data.size(1)], dtype = torch.bool)
                mine[targets] = True
                miss = miss & mine.to(miss.device)
            out = torch.where(miss, out, data.to(out.dtype))
        return out

    def beam(self, data: Optional[torch.Tensor] = None, missing_mask: Optional[torch.Tensor] = None, *, target_vars: Sequence[int],
             width: int, branch: int, allowed = None, step_function: Optional["beams.StepFunction"] = None,
             sum_external_params: Optional[dict] = None, external_params: Optional[dict] = None,
             changed_vars: Optional[Sequence[int]] = None, child_mass: Optional[dict] = None) -> "beams.Beam":
        """The likeliest values of the variables ``target_vars`` together, given each sample's evidence and the others summed out: a
        variable at a time in that order. Every row -- the values so far, one row to begin with -- offers its ``branch`` likeliest
        next values, and the ``width`` likeliest of all rows' offers are the next rows: the tree of continuations that
        :meth:`select` grows a depth a call, in one launch (:mod:`.beam`). MEASURED (an RTX PRO 6000): 15 variables of a chain of 64
        states over 1,024 values, 31 rows: 0.26 ms against 2.1. Returns a :class:`.beam.Beam`.

        ``allowed``: the values that may be taken, ``[categories]`` bool -- one tensor for every variable, or a list with one (or
        None: all) a variable. ``step_function``: a function of the model's that makes the priors of every step's sums out of the
        values its rows have just taken, inside the launch (:class:`.beam.StepFunction`). The others as :meth:`marginal`'s.

        The session's evidence and what it has computed stay the call's. ``NotImplementedError`` for variables, sizes (rows,
        offers, categories) or parameters the kernel does not take: `select`'s loop serves any."""
        self._check_open()
        data, _, miss = self._begin(data, missing_mask, self._params_of_call(sum_external_params, external_params, None, child_mass), None,
                                    changed_vars, child_mass)
        order = [int(t) for t in target_vars]
        if len(set(order)) < len(order) or not all(0 <= t < self._structure.num_vars for t in order):
            raise ValueError(f"`target_vars`: each variable once, of 0 .. {self._structure.num_vars - 1}, got {order}.")
        allowed = [allowed] * len(order) if allowed is None or torch.is_tensor(allowed) else list(allowed)
        if len(allowed) != len(order):
            raise ValueError(f"`allowed`: a tensor for every variable or one a variable, got {len(allowed)} for {len(order)}.")
        out = None
        if self._paths is not None and data.dim() == 2 and data.dtype == torch.long and \
                (data.size(0) == 1 or not bool((miss.any(dim = 0) & (~miss).any(dim = 0)).any())):
            out = beams.grow(self._paths, data.contiguous(), order, int(width), int(branch), allowed, step_function)
        if out is None:
            raise NotImplementedError("`beam`: variables missing in every sample whose conditionals the path kernels take, others observed "
                                      "in all samples or in none, up to 32 of them, 32 rows, 8 offers a row, low-rank factors all "
                                      "samples share. `select`'s loop over `conditional` serves the rest.")
        return out

    def _sample_one(self, data, missing_mask, miss, t: int, return_conditional: bool):
        """Variable ``t`` drawn from its conditional, where missing."""
        got = None
        if self._paths is not None and data.dtype == torch.long:
            got = self._paths.conditional(t, data, miss, rng = random.getrandbits(62))
        if got is None:
            probs = self._conditional_by_layers(data, missing_mask, [t])[:, 0]
            # (the largest p / E, E exponential: category v with probability p_v)
            got = (probs, (probs / torch.empty_like(probs).exponential_()).argmax(dim = 1))
        probs, drawn = got
        out = data.clone()
        if self._paths is not None and not self._paths.seen[t]:      # (missing in every sample)
            out[:, t] = drawn
        else:
            out[:, t] = torch.where(miss[:, t], drawn.to(out.dtype), data[:, t])
        return (out, probs[:, None, :]) if return_conditional else out

    def _sample_in_turn(self, data, miss, targets: Optional[Sequence[int]] = None) -> Optional[torch.Tensor]:
        """The missing variables (of `targets` alone where given) drawn one after the other, each from its conditional given
        those before -- in an order whose steps are few (`_Shapes.order`) --: many in one launch
        (:mod:`.walk`), else by the path kernels. None where neither serves them, or the sampler's walk costs less
        (`_IN_TURN_LAYERS`): then nothing has been drawn."""
        paths, B, groups = self._paths, data.size(0), len(self.pc.inner_layer_groups)
        if paths is None or data.dim() != 2 or data.dtype != torch.long or B > max(_IN_TURN_SAMPLES, walk.SAMPLES):
            return None
        missing, seen = torch.stack([miss.any(dim = 0), (~miss).any(dim = 0)]).cpu().numpy()[:, :self._structure.num_vars]
        if (missing & seen).any():
            return None
        if targets is not None:
            wanted = np.zeros_like(missing)
            wanted[list(targets)] = True
            missing = missing & wanted
        order = paths.shapes.order(missing)
        if order is None:
            return None
        single = B <= _IN_TURN_SAMPLES and len(order) * _IN_TURN_LAYERS <= groups       # (whether a launch or three a variable pay)
        many = B <= walk.SAMPLES and len(order) <= walk.LAYERS * groups
        if not (single or many):
            return None
        x = data.clone(memory_format = torch.contiguous_format)
        none = torch.zeros([1, data.size(1)], dtype = torch.bool, device = data.device).expand(data.size())
        was = paths.seen.copy()
        paths.observe(np.zeros([0], dtype = np.int64), seen)         # (exactly the variables observed)
        numbers = [random.getrandbits(62) for _ in order]
        drawn, tries = 0, 2 if many else 0                           # (an answer of the path kernels may leave what the walk needs)
        while drawn < len(order):
            some = slice(drawn, drawn + walk.MOST)
            if tries and drawn + 1 < len(order):
                n = walk.draw(paths, order[some], x, none, numbers[some])
                if n:
                    drawn += n
                    continue
                tries -= 1
                if not single and drawn == 0:
                    break
            t = order[drawn]
            got = paths.conditional(t, x, none, rng = numbers[drawn])
            if got is None:
                break
            x[:, t] = got[1]
            drawn += 1
            paths.observe(np.array([t], dtype = np.int64), None)
        # (what was computed with the drawn values is not the evidence's)
        paths.observe(np.array(sorted(order[:drawn]), dtype = np.int64), was)
        return x if drawn == len(order) else None

    @contextmanager
    def _as_forward(self):
        """What a conditional draw takes from the circuit's last forward, the session's while it runs: the external
        parameters staged (`TensorCircuit._resolve_backward_external_params`) and every input layer's values made (a plain
        forward may have left some unrun: `_inputs_unrun`). What another forward left there is put back after."""
        pc, staged = self.pc, self._kwargs.get(EXTERNAL_PARAMS_KWARG)
        mine = dict(_staged_external_params = staged, _staged_external_rows = None, _staged_external_batch = None,
                    _staged_external_released = False, external_params = self._kwargs.get(EXTERNAL_PARAMS_BUFFER_KWARG),
                    _inputs_unrun = None)
        kept = {name: pc.__dict__.get(name) for name in mine}
        pc.__dict__.update(mine)
        try:
            yield
        finally:
            pc.__dict__.update(kept)

    def _draw_inputs(self) -> dict:
        """The per-sample inputs as the sampler takes them: the external parameters as the session staged them."""
        if self._kwargs is None:                                 # (none given)
            return {}
        self._plan_layers()                                      # (no call was the layers' yet)
        self._catch_up_inputs()
        return {k: v for k, v in self._kwargs.items() if v is not None}

    def _inputs_batch(self, nodes: frozenset = frozenset(), names: Sequence[str] = ()) -> Optional[int]:
        """How many rows the session's per-sample inputs have, those selected since -- but the external parameters of ``nodes`` and the
        input distributions' ``names`` --; None: it has none."""
        given = [entry for entry in self._given.values() if entry.nodes - nodes]
        inputs = [told for name, told in self._inputs.items() if name not in names]
        if not given and not inputs:
            return None
        apart = any(not entry.one_row for entry in given) or any(t.dim() > 1 for told in inputs for t in _tensors_of(told.value))
        return self._inputs_for if apart else 1                  # (external parameters of one row are every sample's)

    def _keeps_values(self) -> Optional[np.ndarray]:
        """[G] bool: the groups of the external-parameter layers whose backward reads their children's values from what
        their last forward kept (`SumParameterization.backward_reads_child_values`: asked every call, the answer being
        that forward's); None where there are none."""
        if self._kwargs.get(EXTERNAL_PARAMS_KWARG) is None:
            return None
        L = self._layout
        keeps = np.zeros([L.kind.size], dtype = bool)
        for l in L.gated_layers:
            keeps[l] = L.modules[l].parameterization.backward_reads_child_values(L.modules[l])
        return keeps[L.layer_of] if keeps.any() else None

    def _conditional_rows(self, plan, targets: Sequence[int], reuse: bool) -> _Rows:
        """The row sets a conditional reads and writes, uploaded at once: per layer group, the sum seeds whose outsides
        start the pass there (the root's not, when the pass starts from its inside); the input seeds; and with early
        stop, the visited groups (whose outsides are stored) and the targets' input groups (one segment per target)."""
        s, L = self._planner.structure, self._layout
        rows = _Rows(L)
        seeds = plan.seeds
        sums = seeds[s.kind[seeds] == SUM]
        if not reuse:
            sums = sums[sums != s.root]
        ks = L.group[L.layer_of[sums]]
        for k in np.unique(ks):
            rows.add(("seeds", int(k)), sums[ks == k])
        rows.add("input_seeds", seeds[s.kind[seeds] == INPUT])

        # The layers the pass runs (for `_backward` too), the rows they compute (`_backward_plan`), and the flows to fill
        # (-inf) before it: the visited groups' node flows, which the product layers add to -- every parent of a visited
        # group is visited or a seed, so whatever a pass reads unwritten (whole partitions and layers read their other
        # rows too) feeds only groups it does not visit, and nothing reads those groups' flows --, an external-parameter
        # layer's own, whose backward may read all of them, and the dummy rows outside every group, which padding reads
        # (`_Layout.outside_nodes` / `outside_elements`); of the element flows only those. Small buffers are filled whole
        # (`_FILL_MIN_VALUES`, `_FILL_WHOLE_FRACTION`); a few ranges one launch each, more through an index uploaded with
        # the call's other rows.
        sum_layers = L.layers(np.concatenate([seeds, plan.visited]), SUM)
        prod_layers = L.layers(plan.visited, PROD)
        rows.meta["sum_layers"], rows.meta["prod_layers"] = sum_layers, prod_layers
        rows.meta["bk"] = self._backward_plan(plan, sum_layers, prod_layers)
        rows.meta["fill_nodes"] = rows.meta["fill_elements"] = "all"
        if (self.pc.num_nodes + self.pc.num_elements) * self.pc.node_mars.size(1) >= _FILL_MIN_VALUES:
            rows.meta["fill_elements"] = L.outside_elements
            vis = plan.visited[~L.is_prod[plan.visited]]
            other = [tuple(L.nid_range[l]) for l in sum_layers[L.gated[sum_layers]].tolist()] + L.outside_nodes
            lo, hi = _union(np.concatenate([L.lo[vis], np.array([a for a, _ in other], dtype = np.int64)]),
                            np.concatenate([L.hi[vis], np.array([b for _, b in other], dtype = np.int64)]))
            if int((hi - lo).sum()) > _FILL_WHOLE_FRACTION * self.pc.num_nodes:
                pass                                                 # most of the buffer: fill all of it
            elif lo.size <= _MAX_FILL_SLICES:
                rows.meta["fill_nodes"] = list(zip(lo.tolist(), hi.tolist()))
            else:
                rows.meta["fill_nodes"] = None
                rows.add_ranges("fill_nodes", lo, hi)
        if self.early_stop:
            rows.add("visited", plan.visited[s.kind[plan.visited] != PROD])
            t = np.asarray(targets, dtype = np.int64)
            counts = s.inp_ptr[t + 1] - s.inp_ptr[t]
            groups = s.inp_idx[np.arange(int(counts.sum())) + np.repeat(s.inp_ptr[t] - (np.cumsum(counts) - counts), counts)]
            if t.size == 1:
                rows.add("targets", groups)
            else:
                seg = np.repeat(np.arange(t.size), counts)
                rows.add("targets", groups, segments = seg)
                per = np.bincount(seg, weights = L.hi[groups] - L.lo[groups], minlength = t.size)
                if per.size > 0 and per[0] > 0 and (per == per[0]).all():
                    rows.meta["target_rows"] = int(per[0])                # every target that many rows
                # No row in two targets' (a variable listed twice; a group of several variables): what the fused
                # normalization needs, its targets' programs writing their rows in place
                rows.meta["disjoint_targets"] = bool(np.unique(groups).size == groups.size)
        rows.upload(self.pc.node_mars.device)
        return rows

    def _normalize_target_flows(self, rows: _Rows, num_targets: int) -> Optional[torch.Tensor]:
        """Make the targets' flows a full backward's. The pass ran with ``log p`` taken as its scale (an estimate),
        so a node's flow is ``out * in / exp(scale)`` rather than ``out * in / p``; a target's input nodes are a cut
        (every induced tree has one leaf of the variable), so their flows sum to ``p / exp(scale)`` -- divided out per
        target and sample. The input layers' conditionals normalize with a small additive guard (``1e-12``), which
        flows of another scale would not survive. Returns that ``log (p / exp(scale))``, of the first target, [B]."""
        r = rows.get("targets")
        if r is None:
            return None
        nf = self.pc.node_flows
        # One launch (`kernels.normalize_target_flows`) where every target's rows are a part of one set of rows, in
        # order: one target's (a slice or an index), or several of as many rows each, none of them in two targets' (the
        # kernel writes them in place, one program per target); the torch form otherwise
        if nf.dtype == torch.float32 and (num_targets == 1 or (rows.meta.get("target_rows") is not None
                                                                and rows.meta.get("disjoint_targets", False))):
            return kernels.normalize_target_flows(nf, r if num_targets == 1 else r[0], num_targets)
        if num_targets == 1:
            # One segment: its maximum and its result broadcast, not gathered row by row (the same values)
            vals = _get(nf, r)
            seg = torch.zeros([vals.size(0)], dtype = torch.long, device = vals.device)
            m = vals.amax(dim = 0, keepdim = True)
            m = torch.where(torch.isfinite(m), m, 0.0)
            tot = torch.zeros_like(m).index_add_(0, seg, torch.exp(vals - m))
            log_p = torch.where(tot > 0, m + torch.log(tot), 0.0)            # evidence of probability 0: as it is
            _put(nf, r, vals - log_p)
            return log_p[0]
        rows_t, seg = r
        vals = nf[rows_t]
        B = vals.size(1)
        if rows.meta.get("target_rows") is not None:
            m = vals.view(num_targets, -1, B).amax(dim = 1)                  # every target's rows together, in order
        else:
            m = torch.full([num_targets, B], -float("inf"), dtype = vals.dtype, device = vals.device)
            m = m.scatter_reduce(0, seg[:, None].expand(-1, B), vals, reduce = "amax")
        m = torch.where(torch.isfinite(m), m, 0.0)
        tot = torch.zeros([num_targets, B], dtype = vals.dtype, device = vals.device) \
                   .index_add_(0, seg, torch.exp(vals - m[seg]))
        log_p = torch.where(tot > 0, m + torch.log(tot), 0.0)
        _put(nf, rows_t, vals - log_p[seg])
        return log_p[0]

    # ---------------------------------------------------------------------------------------------
    # Execution, by whole layers
    # ---------------------------------------------------------------------------------------------

    def _forward(self, recompute: np.ndarray, data: torch.Tensor, kwargs: dict) -> None:
        """Recompute the insides of the groups ``recompute``: the layers holding any of them (a sum layer with the
        layers of the product layer group below that hold its children), bottom-up -- with group runs, only the rows
        of those groups and of the products they read (`_forward_plan`)."""
        pc, L = self.pc, self._layout
        if recompute.size == 0:
            return
        for l in L.layers(recompute, INPUT):
            runs = self._input_runs(l, recompute)
            distributions.forward(pc.input_layer_group[L.index[l]], data.clone() if data.dim() == 3 else data,
                                  pc.node_mars, **(kwargs if runs is None else dict(kwargs, node_runs = runs)))

        alg = pc.default_propagation_alg
        sum_opts = dict(kwargs, **pc.propagation_alg_kwargs, precision = pc.precision, pflow_temperature = 1.0)
        sum_layers = L.layers(recompute, SUM)
        fused, any_fused = self._fw_fused, self._any_fused
        if not self._group_runs:                                     # whole layers, as before group runs
            for ls in L.by_group(sum_layers):
                k = int(L.group[ls[0]])
                lg, below = pc.inner_layer_groups[k], pc.inner_layer_groups[k - 1]
                for p in L.children(ls[~fused[ls]] if any_fused else ls):   # the products a fused layer forms itself
                    below[L.index[p]].forward(pc.node_mars, pc.element_mars)
                layer_alg = alg if isinstance(alg, str) else alg[k]
                for l in ls:
                    opts = dict(sum_opts, compute_children = L.child_tables[k - 1]) if fused[l] else sum_opts
                    lg[L.index[l]].forward(pc.node_mars, pc.element_mars, pc.params, propagation_alg = layer_alg, **opts)
            return
        sum_runs, prod_runs = self._forward_plan(recompute, sum_layers)
        for ls in L.by_group(sum_layers):
            k = int(L.group[ls[0]])
            lg, below = pc.inner_layer_groups[k], pc.inner_layer_groups[k - 1]
            for p, runs in prod_runs.get(k, []):
                below[L.index[p]].forward(pc.node_mars, pc.element_mars, partition_runs = runs)
            layer_alg = alg if isinstance(alg, str) else alg[k]
            for l in ls:
                runs = sum_runs.get(int(l))
                opts = sum_opts if runs is None else dict(sum_opts, partition_runs = runs)
                if fused[l]:
                    opts = dict(opts, compute_children = L.child_tables[k - 1])
                lg[L.index[l]].forward(pc.node_mars, pc.element_mars, pc.params, propagation_alg = layer_alg, **opts)

    @staticmethod
    def _whole(runs, size: int) -> bool:
        """Whether a partition computes all of its rows rather than ``runs`` of them: too many runs, or most rows."""
        return len(runs) > _MAX_PARTITION_RUNS or sum(b - a for a, b in runs) > _PARTITION_WHOLE_FRACTION * size

    def _children(self, need: np.ndarray) -> np.ndarray:
        """[G] bool: the children of the groups ``need`` marks."""
        L = self._layout
        gs = np.flatnonzero(need)
        out = np.zeros([need.size], dtype = bool)
        if gs.size > 0:
            lens = L.ch_ptr[gs + 1] - L.ch_ptr[gs]
            pos = np.repeat(L.ch_ptr[gs] - (np.cumsum(lens) - lens), lens) + np.arange(int(lens.sum()))
            out[L.ch_idx[pos]] = True
        return out

    def _partition_runs(self, name: str, l: int, found: dict, whole: Optional[np.ndarray] = None):
        """Layer ``l``'s `partition_runs` for a pass (`_Layout.row_index`'s ``name``) from the runs ``found``: a
        partition of many runs or most of its rows whole (None) -- its groups marked in ``whole`` when given."""
        index = self._row_index[name]
        parts = []
        for p in range(index.parts[l]):
            runs = found.get((l, p), [])
            if runs and self._whole(runs, index.sizes[(l, p)]):
                if whole is not None:
                    whole[index.groups[(l, p)]] = True
                runs = None
            parts.append(runs)
        return parts

    def _forward_plan(self, recompute: np.ndarray, sum_layers: np.ndarray):
        """The rows a call's forward computes: ``({sum layer: partition_runs}, {layer group: [(product layer,
        partition_runs or None)]})``. A sum layer computes its recomputed groups' rows -- a partition of many runs, or
        of most of its rows, or one its forward computes whole only (`SumLayer.forward_runs_ok`), whole, as a layer
        that takes no runs is; the product layers below compute the children of every sum that is computed (keyed
        by the group of the sums)."""
        L = self._layout
        R = np.zeros([L.layer_of.size], dtype = bool)
        R[recompute] = True
        sums_computed = R & L.is_sum                 # the recomputed sums, and every one a whole partition holds
        on, index = self._runs_on["sum_fw"], self._row_index["sum_fw"]
        found = index.runs(R) if on.any() else {}
        sum_runs = {}
        for l in sum_layers.tolist():
            if not on[l]:
                sums_computed[L.layer_groups[l]] = True
                continue
            parts = self._partition_runs("sum_fw", l, found, whole = sums_computed)
            for p, ok in enumerate(self._fw_ok[l]):
                if not ok and parts[p] is not None and len(parts[p]) > 0:
                    sums_computed[index.groups[(l, p)]] = True
                    parts[p] = None
            sum_runs[l] = parts
        if self._any_fused:
            for l in sum_layers.tolist():                            # a fused layer forms its children itself
                if self._fw_fused[l]:
                    sums_computed[L.layer_groups[l]] = False
        return sum_runs, self._product_runs(self._children(sums_computed))

    def _product_runs(self, need: np.ndarray) -> dict:
        """``{sum layer group: [(product layer, partition_runs or None)]}``: the product layers holding the products
        ``need`` marks, computing their rows (whole, a layer that takes no runs), keyed by the layer group above."""
        L = self._layout
        on = self._runs_on["prod_fw"]
        found = self._row_index["prod_fw"].runs(need) if on.any() else {}
        out = {}
        for p in L.layers(np.flatnonzero(need), PROD).tolist():
            runs = self._partition_runs("prod_fw", p, found) if on[p] else None
            out.setdefault(int(L.group[p]) + 1, []).append((p, runs))
        return out

    def _backward_plan(self, plan, sum_layers: np.ndarray, prod_layers: np.ndarray):
        """The rows a conditional's backward computes, or None without group runs: ``{"sum": {sum layer:
        partition_runs}, "prod_fw": {layer group: [(product layer, partition_runs or None)]}, "prod_bk": {product
        layer: partition_runs}}`` -- a sum layer's element flows of the visited products (whole partitions and layers
        as in the forward); the products whose values those read, recomputed below it: the visited ones and every
        child of a whole partition or layer; a product layer's flows of its visited children."""
        if not self._group_runs:
            return None
        L = self._layout
        V = np.zeros([L.layer_of.size], dtype = bool)
        V[plan.visited] = True
        products = V & L.is_prod                     # the products whose values the sums' backward reads
        on = self._runs_on["sum_bk"]
        found = self._row_index["sum_bk"].runs(V & L.is_prod) if on.any() else {}
        sum_runs = {}
        for l in sum_layers.tolist():
            if on[l]:
                sum_runs[l] = self._partition_runs("sum_bk", l, found, whole = products)
            else:
                products[L.layer_children[l]] = True
        if self._any_fused:                              # a fused layer forms its children itself: only the others read
            reads = np.zeros_like(products)
            for l in sum_layers.tolist():
                if not self._bk_fused[l]:
                    reads[L.layer_children[l]] = True
            products &= reads
        on = self._runs_on["prod_bk"]
        found = self._row_index["prod_bk"].runs(V & ~L.is_prod) if on.any() else {}
        prod_bk = {l: self._partition_runs("prod_bk", l, found) for l in prod_layers.tolist() if on[l]}
        return {"sum": sum_runs, "prod_fw": self._product_runs(products), "prod_bk": prod_bk}

    def _input_runs(self, l: int, recompute: np.ndarray):
        """The runs of input layer ``l``'s nodes that the call recomputes (layer-local ``(start, end)``), or None for the
        whole layer: a layer whose forward computes all of its nodes, more than `_MAX_INPUT_RUNS` runs, or runs covering
        most of the layer (one launch over it costs no more)."""
        L = self._layout
        if not L.runs_ok[l] or L.input_size[l] * self.pc.node_mars.size(1) < _RUNS_MIN_VALUES:
            return None
        gs = recompute[L.layer_of[recompute] == l]
        if gs.size == 1:                                             # (one group: no union to take)
            a, b = int(L.lo[gs[0]] - L.input_start[l]), int(L.hi[gs[0]] - L.input_start[l])
            return [(a, b)] if 2 * (b - a) <= L.input_size[l] else None
        lo, hi = _union(L.lo[gs] - L.input_start[l], L.hi[gs] - L.input_start[l])
        if lo.size > _MAX_INPUT_RUNS or 2 * int((hi - lo).sum()) > L.input_size[l]:
            return None
        return list(zip(lo.tolist(), hi.tolist()))

    def _backward(self, plan, kwargs: dict, scale: torch.Tensor, reuse: bool, rows: _Rows) -> None:
        """The top-down pass of a conditional, in log-space flows: over the layers holding visited groups or seeds.
        With ``reuse``, every seed starts from its stored outside: for its layer's backward, its ``node_mars`` is set to
        ``scale - out`` and its flow to 0, so that the flows below it are ``out * in / exp(scale)`` -- a full backward's
        ``out * in / p`` with ``log p`` taken as ``scale`` (``[B]``, an estimate of it; any value is exact, and one
        near ``log p`` keeps the flows at the magnitudes the kernels see in a full backward). Without, the pass starts
        at the root from its inside (``scale`` is then ``log p`` itself), as a full backward does. An
        external-parameter layer's backward shifts its ``node_mars`` in place; the layer's rows are put back
        afterwards, bit for bit."""
        pc, L = self.pc, self._layout
        s = self._planner.structure
        B = pc.node_mars.size(1)
        for name, size, fill in (("node_flows", pc.num_nodes, "fill_nodes"),
                                 ("element_flows", pc.num_elements, "fill_elements")):    # (see `_conditional_rows`)
            ranges = rows.meta[fill]
            if ranges == "all":
                pc._init_buffer(name = name, shape = (size, B), set_value = -float("inf"))
                continue
            pc._init_buffer(name = name, shape = (size, B))
            if ranges is None:
                _put(pc.__dict__[name], rows.get(fill), -float("inf"))
            else:
                for a, b in ranges:
                    pc.__dict__[name][a:b] = -float("inf")
        nf, nm = pc.node_flows, pc.node_mars

        root = s.root
        if not reuse and bool((plan.seeds == root).any()):
            nf[L.lo[root]:L.hi[root]] = 0.0                          # the root's flow, its inside kept

        bk_opts = dict(kwargs, param_flows = None, denom_param_flows = None, allow_modify_flows = False,
                       logspace_flows = True, negate_pflows = False, precision = pc.precision,
                       pflow_temperature = 1.0, temper_eflow = False)
        # Every layer group holding work, top-down: a product group's layers with visited groups, a sum group's with
        # visited groups or seeds
        work = {}
        for ls in L.by_group(rows.meta["sum_layers"]):
            work[int(L.group[ls[0]])] = ls
        for ls in L.by_group(rows.meta["prod_layers"]):
            work[int(L.group[ls[0]])] = ls
        bk = rows.meta["bk"]                                         # the rows to compute (None: whole layers)
        for k in sorted(work, reverse = True):
            lg, ls = pc.inner_layer_groups[k], work[k]
            if lg.is_prod():
                if bk is None:
                    for l in ls:
                        lg[L.index[l]].backward(nf, pc.element_flows, logspace_flows = True)
                else:
                    for l in ls:
                        lg[L.index[l]].backward(nf, pc.element_flows, logspace_flows = True,
                                                partition_runs = bk["prod_bk"].get(int(l)))
                continue
            saved = [(slice(*L.nid_range[l]), nm[slice(*L.nid_range[l])].clone()) for l in ls if L.gated[l]]
            seeds = rows.get(("seeds", k))
            if seeds is not None:
                saved.append((seeds, _copy(nm, seeds)))
                _put(nm, seeds, scale[None, :] - _get(self._node_out, seeds))
                _put(nf, seeds, 0.0)
            below = pc.inner_layer_groups[k - 1]
            fused = self._bk_fused
            if bk is None:                                           # whole layers, as before group runs
                for p in L.children(ls[~fused[ls]] if self._any_fused else ls):   # a fused layer forms its children
                    below[L.index[p]].forward(nm, pc.element_mars)
                for l in ls:
                    opts = dict(bk_opts, compute_children = L.child_tables[k - 1]) if fused[l] else bk_opts
                    lg[L.index[l]].backward(nf, pc.element_flows, nm, pc.element_mars, pc.params,
                                            propagation_alg = "LL", **opts)
            else:
                for p, runs in bk["prod_fw"].get(k, []):
                    below[L.index[p]].forward(nm, pc.element_mars, partition_runs = runs)
                for l in ls:
                    runs = bk["sum"].get(int(l))
                    opts = bk_opts if runs is None else dict(bk_opts, partition_runs = runs)
                    if fused[l]:
                        opts = dict(opts, compute_children = L.child_tables[k - 1])
                    lg[L.index[l]].backward(nf, pc.element_flows, nm, pc.element_mars, pc.params,
                                            propagation_alg = "LL", **opts)
            for r, val in reversed(saved):
                _put(nm, r, val)

        # Input groups among the seeds -- targets whose outsides are stored -- last: a visited product above one (a
        # parent of another target) adds to its flow, which the stored outside already accounts for
        seeds = rows.get("input_seeds")
        if seeds is not None:
            _put(nf, seeds, _get(self._node_out, seeds) + _get(nm, seeds) - scale[None, :])

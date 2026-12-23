"""
A pass's launches issued natively (:mod:`pyjuice.utils.launches`).

A pass is a list of CALLS of launch sites, in order (:class:`Calls`, made once from a query's plan and kept with it): a product step, a sum layer's part, a class weight
launch. What a call launches is a function of its site -- a launch of the circuit's, once or per sample -- and of whole numbers: the plan's (how many of the site's
steps it runs) and what the site asks of the query's layout (the most lanes of some intervals, the most live columns at some boundaries, the rows' widths). C++ walks the
list, launching every call whose numbers a site was recorded under; the others run in Python (:func:`run`), recorded when their like comes a second time, so the next one is
native -- in this query or another, of a plan seen before or not.

The tensors that change from query to query are the :data:`SLOTS`. Whatever else a launch reads must be the circuit's or the automaton's (:func:`tables_of`), which never
change; a launch that reads anything else stays in Python.
"""

from __future__ import annotations

import sys
import weakref
from dataclasses import dataclass
from typing import Any, Callable, List, Optional

import numpy as np
import torch

from pyjuice.utils import launches

from ...kernels import common as _common
from ...kernels.prod_top_down.run import items
from ...kernels.sum import fused_cuda, tile_rules


#: the tensors a launch may read that are a query's, a session's or the parameters' (:func:`given`)
SLOTS = ("node_mars", "element_mars", "temp", "in_offset", "in_width", "in_lanes",                              # the inside values, and where their rows are
         "node_flows", "element_flows", "temp_flows", "flow_offset", "flow_width", "flow_lanes",             # the top-down values
         "prior_mars", "prior_offset", "prior_width", "reg_prior",                                             # the inside values kept once
         "prior_flows", "prior_flows_offset", "prior_flows_width", "once_iv",                                   # the top-down ones
         "obs_class", "live", "perm", "reg_first", "reg_live",                                                 # the evidence, its live columns, their order (dense values)
         "off", "count", "start", "columns", "rank",                                                           # ... the layout (compact ones)
         "allowed", "succ_start", "succ_count", "succ_use", "succ_entries",
         "table", "row", "stride", "lognorm", "prow", "enum_probs", "enum_logw",                              # the class masses
         "trans", "mbase", "mcount", "mrank", "entry_x", "pred_x",                                            # the transitions'
         "gates", "gate_lz", "gate_minor",                                                                    # a session's external parameters
         "params", "tf32_up", "tf32_down", "bf16_up", "bf16_down",                                            # the parameters, and copies of them
         "class_weights", "col", "K", "rows_count", "rows_cls", "rows_off",                                    # where the class weights go
         "pre", "split", "walk_space", "walk_done", "walk_defer", "class_space")                              # scratch
_SHAPED = ("obs_class", "live", "allowed", "table", "row", "stride", "lognorm", "prow", "enum_probs", "enum_logw", "mbase", "mrank", "gates", "gate_lz", "gate_minor", "params", "col", "K",
           "tf32_up", "tf32_down", "bf16_up", "bf16_down")
_SCRATCH = ("pre", "split", "walk_space", "walk_done", "walk_defer", "class_space")

#: the tables a site's questions are of (:class:`Asked`): the layout's lanes per interval and live columns per boundary; the rows' widths (exact); the class rows' most;
#: the boundaries whose successor lists are taken, and those where they are not
LANES, COLUMNS, WIDTHS, CLASS_ROWS, LISTED, UNLISTED = range(6)
#: a call's numbers -- how many of its items the site runs, first --, and its own index lists, at most
NUMBERS, OWN = 8, 4
#: the kinds of calls whose sites take that count from the caller alone (as :class:`pyjuice.utils.launches.Count` while they are recorded): what they launch is kept for every count
#: that decides the same
COUNTED = ("product", "fold", "fused", "down")


@dataclass
class Calls:
    """
    A pass's calls, in order.

    :ivar made: what Python runs, ``(kind, product layer group, once, ..)`` each (:meth:`call`)
    :ivar step: of which of the plan's steps every one is
    :ivar site, numbers, own, indices: what C++ goes by: int64 [S] (-1: in Python always), int64 [S, NUMBERS], and the addresses (int64 [S, OWN]) of its index lists (:meth:`lists`; with
        a ``base``, how many 4-byte entries past that address they are, -1 for none);
        ``compact``: the numbers of a query whose values are compact, whose sites do not go by the plan's slots
    :ivar temps, temp_flows: the product layers with scratch rows, for inside and for top-down values: ``(number, rows, the intervals kept there per sample)`` each
    :ivar walks: whether some call walks the successors of its columns per sample
    """

    made: list
    step: list
    site: np.ndarray
    numbers: np.ndarray
    compact: np.ndarray
    own: np.ndarray
    indices: List[tuple]
    temps: list
    temp_flows: list
    walks: bool
    base: int = 0

    def __len__(self) -> int:
        return len(self.made)

    def call(self, i: int) -> tuple:
        return self.made[i]

    def lists(self, i: int) -> tuple:
        return self.indices[i]


class _Listing:
    """:class:`Calls` being listed."""

    def __init__(self, prog):
        self.numbers_of = prog.__dict__.setdefault("launch_sites", {})             # what a site is -> its number, in this program
        self.calls, self.step, self.site, self.numbers, self.slots, self.lists, self.temps, self.temp_flows, self.at = [], [], [], [], [], [], [], [], 0

    def add(self, call: tuple, site: Optional[tuple], numbers = (), lists = (), slots = (), always: bool = True):
        """``slots``: the last of its numbers, by which a site does not go where the values are compact -- unless ``always``."""
        native = site is not None and len(numbers) + len(slots) <= NUMBERS and len(lists) <= OWN
        self.calls.append(call)
        self.step.append(self.at)
        self.site.append(self.numbers_of.setdefault(site, len(self.numbers_of)) if native else -1)
        self.numbers.append((*numbers, *(0,) * (NUMBERS - len(numbers) - len(slots)), *slots) if native else (0,) * NUMBERS)
        self.slots.append(len(slots) if native and not always else 0)
        self.lists.append(tuple(lists) if native else ())

    def done(self) -> Calls:
        S = len(self.calls)
        own = np.zeros((S, OWN), dtype = np.int64)
        for i, ls in enumerate(self.lists):
            for j, t in enumerate(ls):
                if t is not None:
                    own[i, j] = t.data_ptr()
        walks = any(c[0] == "product" and not c[2] and c[3].form == "input_block" for c in self.calls)
        numbers = np.asarray(self.numbers, dtype = np.int64).reshape(S, NUMBERS)
        without = numbers * (np.arange(NUMBERS)[None, :] < NUMBERS - np.asarray(self.slots, dtype = np.int64)[:, None])
        return Calls(self.calls, self.step, np.asarray(self.site, dtype = np.int64), numbers, without, own, self.lists, self.temps, self.temp_flows, walks)


def _scratch(stages) -> np.ndarray:
    """The intervals of the scratch rows the ``stages`` of products write (lists of ``(launch, cut)``)."""
    ivs = [launch.out_ivs for ls in stages for launch, _ in ls if launch.out_temp]
    return np.concatenate(ivs) if ivs else np.zeros(0, dtype = np.int64)


def _scratch_flows(stages) -> np.ndarray:
    """The intervals (``prog.intervals``' numbers) of the scratch rows a product layer's per-sample top-down launches
    write or read: their children's where those are scratch rows, their parents' where those are (a launch for a batch
    of one writes and reads one sample's block)."""
    ivs = [np.zeros(0, dtype = np.int64)]
    for _, sample_launches, _ in stages:
        for la, _ in sample_launches:
            if la.kinds[0] != _common.SUM:
                ivs.append(la.host["child_ivs"])
            if la.kinds[2 if la.form == "block_block" else 1]:
                ivs.append(la.host["parent_ivs"])
    return np.concatenate(ivs)


def _products(add, prog_index: int, once: bool, stages, temp_no: int, num_temps: int, sizes, kind: str):
    """The calls of a product layer's ``stages`` (:func:`~...kernels.prod.run_products`'), a launch each."""
    for stage in stages:
        for la, cut in stage:
            sel = cut.chunks[0][3]
            groups = tuple((cut.groups or {}).values())
            numbers, most = [cut.count, int(sel is not None), *(c for _, c in groups)], sizes[cut.at:cut.at + 3]
            whole = len(cut.chunks) == 1 and cut.chunks[0][4] == cut.count          # (one chunk, every step's: always, see :func:`~...kernels.prod.run_products`)
            add((kind, prog_index, once, la, cut, temp_no if num_temps else None), (kind, la.number, once) if whole else None, numbers,
                [None if sel is None else sel.tensor, *(None if s is None else s.tensor for s, _ in groups)], most, once)


def forward_calls(prog, plan) -> Calls:
    """The calls of a plan's forward pass (:func:`~.forward.run_forward`)."""
    out = _Listing(prog)
    for si in range(len(plan.steps)) if plan.busy is None else plan.busy:       # (the others run nothing)
        kind, prod_index, layers = plan.steps[si]
        out.at = si
        for layer in layers:
            if kind == "prod":
                once, sample, num_temps, temp_no = layer
                if num_temps:
                    out.temps.append((temp_no, num_temps, _scratch(sample)))
                _products(out.add, prod_index, True, once, temp_no, num_temps, plan.sizes, "product")
                _products(out.add, prod_index, False, sample, temp_no, num_temps, plan.sizes, "product")
            else:
                block_size, *modes = layer
                for once, parts in zip((True, False), modes):
                    for runs, num_edges, fused in parts:
                        for run in runs:
                            out.add(("dense", prod_index, once, block_size, num_edges, [run]), ("dense", id(run[2]), once), (1,))
                        if fused is not None:
                            _, sel, count, slots_at, _ = fused
                            out.add(("fused", prod_index, once, block_size, num_edges, fused), ("fused", slots_at), (count, int(sel is not None)),
                                    (None if sel is None else sel.tensor,), (plan.part_slots[slots_at],), once)
    return out.done()


def top_down_calls(prog, td) -> Calls:
    """The calls of a plan's top-down pass (:func:`~.top_down.run_backward`)."""
    out = _Listing(prog)
    for si in range(len(td.steps)) if td.busy is None else td.busy:
        kind, prod_index, layers = td.steps[si]
        out.at = si
        for layer in layers:
            if kind == "sum":
                block_size, dense_runs, fused_groups = layer
                for once, runs, groups in zip((True, False), dense_runs, fused_groups):
                    for run in runs:
                        out.add(("dense", prod_index, once, block_size, [run]), ("dense down", id(run), once), (1,))
                    for cbs, tables, idx in groups:
                        t = None if idx is None else idx.tensor
                        out.add(("fused", prod_index, once, block_size, cbs, tables, idx), ("fused down", tables["number"], once),
                                ((tables["cb_row"] if t is None else t).numel(), int(t is not None)),
                                (t, None if t is None else fused_cuda.slices(t, cbs)))
            else:
                folds, stages, num_temps, temp_no = layer
                temps = temp_no if num_temps else None
                if num_temps:
                    out.temps.append((temp_no, num_temps, _scratch(folds[1])))
                    out.temp_flows.append((temp_no, num_temps, _scratch_flows(stages)))
                _products(out.add, prod_index, True, folds[0], temp_no, num_temps, td.fold_sizes, "fold")
                _products(out.add, prod_index, False, folds[1], temp_no, num_temps, td.fold_sizes, "fold")
                for once_launches, sample_launches, cw_launches in stages:
                    for once, ls in ((True, once_launches), (False, sample_launches)):
                        for la, item in ls:
                            t = None if item is None else item.tensor
                            out.add(("down", prod_index, once, la, item, temps), ("down", la.number, once), (items(la, item), int(t is not None), la.tile_height if t is None else item.height or 0),
                                    (t,))
                    for la, item, store in cw_launches:
                        t = None if item is None else item.tensor
                        out.add(("weights", prod_index, False, la, item, store, temps), ("weights", la.number),
                                ((la.tiles if t is None else t).numel(), int(t is not None), la.tile_height if t is None else item.height, int(store)), (t,))
    return out.done()


def noted(asked: list, value: int, table: int, a, b = None) -> launches.Count:
    """A size of the query's, ``value``, the most of its ``table``'s entries ``a`` (or of their products with the entries ``b``), as a site being recorded sees it: noted in ``asked``, and
    noting itself what it is used for."""
    number = launches.Number(value, place = len(asked) + 1, least = 0)
    asked.append((table, a, b, number))
    return launches.Count(value, number)


class Asked:
    """A query's :class:`~...kernels.compact.CompactLayout` as a launch site being recorded sees it: what the site asks of its sizes is noted."""

    def __init__(self, layout, asked: list):
        self._layout, self._asked = layout, asked
        self.B, self.off, self.steps = layout.B, layout.off, layout.steps
        self.count, self.start, self.columns, self.rank = layout.count, layout.start, layout.columns, layout.rank

    def lanes(self, ivs) -> int:
        ivs = np.asarray(ivs, dtype = np.int64)
        return noted(self._asked, self._layout.lanes(ivs), LANES, ivs)

    def most(self, at) -> int:
        return noted(self._asked, self._layout.most(at), COLUMNS, np.asarray(at))

    def most_lanes(self, a, e) -> int:
        return noted(self._asked, self._layout.most_lanes(a, e), COLUMNS, np.asarray(a), np.asarray(e))


class AskedRows:
    """A query's :class:`~...kernels.score.ClassWeightRows`, likewise."""

    def __init__(self, rows, asked: list):
        self._rows, self._asked = rows, asked
        self.count, self.cls, self.off = rows.count, rows.cls, rows.off

    @property
    def most(self) -> int:
        return noted(self._asked, self._rows.most, CLASS_ROWS, [0])

    def longest(self, at) -> int:
        return noted(self._asked, self._rows.longest(at), COLUMNS, np.asarray(at))


class AskedLists:
    """A query's :class:`~...kernels.live.SuccessorLists`, likewise."""

    def __init__(self, lists, asked: list):
        self._lists, self._asked = lists, asked
        self.start, self.count, self.use, self.entries, self.num_entries = lists.start, lists.count, lists.use, lists.entries, lists.num_entries

    def taken(self, at) -> int:
        self._asked += [(LISTED, np.asarray(at), None), (UNLISTED, np.asarray(at), None)]
        return self._lists.taken(at)


def tables_of(prog) -> launches.Tables:
    """What never changes of a program: its tables, those of its circuit's launches, and what the kernels derived from them once."""
    if "launch_tables" not in prog.__dict__:
        of = weakref.ref(prog)                                                    # (the program holds this: dropped, it goes at once)
        prog.launch_tables = launches.Tables(lambda: (of(), fused_cuda._CUDA_TABLES, fused_cuda._CUDA_TD_TABLES, fused_cuda._INT32_DUMMIES), changing = CHANGING)
    return prog.launch_tables


#: attributes of what :func:`tables_of` walks that do change: the plans and other caches, the transition masses, the scratch
CHANGING = ("flat_up", "flat_down", "plans", "live_tables", "layouts", "launch_tables", "native", "openings", "backend", "_backend", "state", "pc", "_trans", "_sample_layout", "trans_layout", "trans_sig", "_sig", "_set_places",
            "walk_space", "walk_done", "walk_defer", "class_space")


def widths(G: int, T: int, mars, flows, temps, temp_flows) -> np.ndarray:
    """The :data:`WIDTHS` table: per product layer group the width of its rows in ``element_mars`` and in ``element_flows``, per scratch layer in either."""
    out = np.zeros(2 * (G + T), dtype = np.int64)
    out[:G] = mars
    if flows is not None:
        out[G:2 * G] = flows
    if temps:
        for t, w in temps.items():
            out[2 * G + t] = w
        for t, w in (temp_flows or {}).items():
            out[2 * G + T + t] = w
    return out


def sites_for(prog, flags: tuple) -> Optional[launches.Sites]:
    """The program's launch sites under ``flags`` -- what a pass's sites go by besides their numbers and slots --, or None where launches cannot be issued natively."""
    if not launches.available(prog.dev):
        return None
    kept = prog.__dict__.setdefault("native", {})
    sites = kept.get(flags)
    if sites is None:
        sites = kept[flags] = launches.Sites(SLOTS, _SHAPED, _SCRATCH, tables_of(prog), exact = (WIDTHS,))
    return sites


def flags(way: str, prog, precision: str, frags, compact, masses, gates, *more) -> tuple:
    """What the sites of a pass (``way``) go by that no slot's shape and no number says."""
    return (way, precision, frags is not None, compact is not None, prog.trans_grouped, prog.trans_layout is not None, prog.trans_sig is not None, prog.trans_sets, masses.batch > 1,
            None if gates is None else tuple(gates["layers"]), *more)


_NONE = np.zeros(0, dtype = np.int64)


def sizes(compact, width: np.ndarray, rows, lists) -> list:
    """The tables a site's questions are of, of this query: :data:`LANES` .. :data:`UNLISTED`."""
    listed = _NONE if lists is None else lists.boundaries.astype(np.int64)
    return [_NONE if compact is None else compact.total, _NONE if compact is None else compact.max_count, width,
            _NONE if rows is None else np.asarray([rows.count_most()], dtype = np.int64), listed, 1 - listed]


def layout_slots(compact, lists: Optional[tuple] = None) -> tuple:
    """The :data:`SLOTS` from "off" to "rank" (``lists``: a dense query's live columns', :meth:`~...kernels.live.Liveness.lists`, where its sites read them)."""
    if compact is None:
        return (None, *(lists or (None,) * 3), None)
    return compact.off, compact.count, compact.start, compact.columns, compact.rank


def list_slots(lists) -> tuple:
    """The :data:`SLOTS` from "succ_start" to "succ_entries"."""
    return (None,) * 4 if lists is None else (lists.start, lists.count, lists.use, lists.entries)


def gate_slots(gates: Optional[dict]) -> tuple:
    """The :data:`SLOTS` from "gates" to "gate_minor"."""
    return (None,) * 3 if gates is None else (gates["values"], gates["lz"], gates["minor"])


def weight_slots(cw: Optional[dict]) -> tuple:
    """The :data:`SLOTS` from "class_weights" to "rows_off"."""
    return (None,) * 6 if cw is None else (cw["buf"], cw["col"], cw["K"], cw["rows"].count, cw["rows"].cls, cw["rows"].off)


def run(sites: Optional[launches.Sites], calls: Calls, compact, tables: list, given: Callable[[], tuple], launch: Callable[..., None]) -> None:
    """A pass's ``calls`` in order: natively while ``sites`` has their like, else by ``launch(call, asked, count)`` (``asked``: None, or a list for what the site asks of the
    query's sizes, see :class:`Asked`; ``count``: None, or the call's first number as its site is to see it). ``compact``: the layout of the values the calls compute, or None. ``given()``: the tensors of :data:`SLOTS`, asked for again once a site ran (it may have made some: scratch, copies of weights)."""
    S = len(calls)
    if sites is None:
        for i in range(S):
            launch(calls.call(i), None, None)
        return
    i, numbers = 0, calls.numbers if compact is None else calls.compact
    while i < S:
        slots = given()
        i, end = sites.run(calls.site, numbers, calls.own, i, tables, slots, calls.base)
        if i < end:                                                               # (their like comes for the first time: run, not recorded)
            for i in range(i, end):
                launch(calls.call(i), None, None)
            i = end
        elif i < S:
            site, call, own = int(calls.site[i]), calls.call(i), numbers[i].tolist()
            count = launches.Count(own[0]) if call[0] in COUNTED else None
            sites.record(site, own, calls.lists(i), tables, slots, lambda asked: launch(call, asked, None if asked is None else count), count)
            i += 1


def scratch_slots(prog) -> tuple:
    """The :data:`SLOTS` from "pre" on: the scratch the kernels keep, as it is now."""
    at = prog.dev.index if prog.dev.index is not None else torch.cuda.current_device()
    d = prog.__dict__
    return (tile_rules._PRE_BUFFERS.get(at), tile_rules._SPLIT_BUFFERS.get(at), d.get("walk_space"), d.get("walk_done"), d.get("walk_defer"), d.get("class_space"))


def mass_slots(prog, masses) -> tuple:
    """The :data:`SLOTS` from "table" to "pred_x"."""
    lay, sig = prog.trans_layout, prog.trans_sig
    head = (masses.table, masses.row, masses.stride, masses.lognorm, masses.prow, masses.enum_probs, masses.enum_logw)
    if not prog.trans_grouped:
        return (*head, prog.transition_buffer(), None, None, None, None, None)
    m = prog.mass_args()
    x = (None, None) if lay is not None or sig is None else (sig.entry_x, sig.pred_x)
    return (*head, m["trans"], m["mbase"], m["mcount"], m["mrank"], *x)


def copies(stacks: dict) -> tuple:
    """The :data:`SLOTS` of the parameters' copies in the fused kernels' order (:func:`~...kernels.sum.fused_cuda._cuda_fragments`)."""
    out = []
    for bf16 in (False, True):
        for down in (False, True):
            kept = stacks.get(("cuda_fragments", down, bf16))
            out.append(None if kept is None else kept[0])
    return tuple(out)


# every module the launch sites are of, or go by
launches.watch(*(name for name in list(sys.modules) if name.startswith(_common.__name__.rpartition(".")[0]) and name != "pyjuice"), "pyjuice.layer.kernels.autotune")

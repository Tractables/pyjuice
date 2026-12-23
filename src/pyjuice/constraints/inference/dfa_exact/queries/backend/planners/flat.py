"""
A plan in one go: from what a query observes, targets and holds to its passes' calls (:class:`~..native.Calls`), their numbers and index lists as flat arrays, by two compiled functions
(:func:`_up`, :func:`_down`) over tables of the circuit's launches (:class:`_UpTables`, :class:`_DownTables`).

The calls are those :mod:`.forward` and :mod:`.top_down` plan, one for one -- they stay what says what a plan is, and make its steps' objects when somebody asks for them (a plan's
``steps``; one call's, for a launch site that runs in Python: :class:`UpCalls`, :class:`DownCalls`). A circuit with scratch rows (products of three children and more, folded) is planned by
them alone (:func:`applies`).
"""

from __future__ import annotations

import weakref
from functools import cached_property
from typing import Optional

import numpy as np
import torch
from numba import njit

from pyjuice.utils.launches import on_device

from ....compiled.program import TRANS_COLS
from ....kernels.common import NODE_TILE, IndexList
from ....kernels.prod import Cut
from .cuts import _Packed
from .forward import _forward_steps, _forward_tables, forward_sizes
from .top_down import _mode_workspace, _top_down_modes, _top_down_steps, _top_down_tables
from .cuts import IndexLists

#: a call's numbers and own index lists, as :mod:`..native` lays them out: how many items, whether an index list says which, the others; the most columns and slots last
NUMBERS, OWN = 8, 4
PRODUCT, DENSE, FUSED, DOWN, WEIGHTS = range(5)


def _csr(lists) -> tuple:
    """``(ptr, items)`` of a list of int sequences, int64."""
    ptr = np.cumsum([0] + [len(x) for x in lists], dtype = np.int64)
    return ptr, np.concatenate([np.asarray(x, dtype = np.int64) for x in lists]) if ptr[-1] else np.zeros(0, dtype = np.int64)


def number_of(prog, site: tuple) -> int:
    """The number of a launch site in a program: what it is (its launch, once or per sample) says which."""
    known = prog.__dict__.setdefault("launch_sites", {})
    return known.setdefault(site, len(known))


def applies(prog, td = None) -> bool:
    """Whether :func:`plan_up` -- and, of its top-down program ``td``, :func:`plan_down` -- plan ``prog``'s queries: no product has scratch rows, and every launch is of the shape they lay
    out."""
    up, down = prog.__dict__.get("flat_applies", (None, None))
    if up is None:
        up = all(num_temps == 0 for kind, _, layers in prog.steps if kind == "prod" for _, num_temps, _ in layers) and \
            all(la.form not in TRANS_COLS or len(la.steps[1]) == 1 for la in prog.assembly.launches) and \
            all(la.groups_host is None or len(la.groups_host) <= OWN - 1 for la in prog.assembly.launches)
    if td is not None and down is None:
        down = all(num_temps == 0 and not fold for kind, _, layers in td.steps if kind == "prod" for fold, _, num_temps, _ in layers)
    prog.flat_applies = up, down
    return up and (td is None or down)


# ---------------------------------------------------------------------------------------------------------------- the inside values

#: the arrays of :class:`_UpTables`, in the order :func:`_up` reads them
_UP_FIELDS = ("entry", "site", "groups", "walks", "steps", "run_ptr", "run_iv", "run_lo", "run_hi", "part_ptr", "part", "pos_ptr", "pos", "gsize_ptr", "grun_ptr", "grun_iv", "grun_lo",
              "grun_hi", "gcount", "part_site", "dense_ptr", "dense_iv", "brun_ptr", "brun_iv", "brun_lo", "brun_hi", "blocks", "child_ptr", "child", "reg_iv", "bounds", "run_site")


class _UpTables:
    """What :func:`_up` reads of a program: its layers in the order they run (``entry``: products or sums, the first and last of its launches or parts, the step), every product launch's steps
    in runs of one interval -- what the automaton says of a run's outputs by their parts, the positions its walks read --, its groups', every sum part's dense runs and fused blocks."""

    def __init__(self, prog):
        shape, assembly = _forward_tables(prog), prog.assembly
        t, launches = shape.tables, assembly.launches
        entry, L, P, parts = [], 0, 0, []
        for si, (kind, prod_index, layers) in enumerate(prog.steps):
            for layer in layers:
                if kind == "prod":
                    more = sum(len(st) for st in layer[0])
                    entry.append((0, L, L + more, si))
                    L += more
                else:
                    block_size, ps = layer
                    entry.append((1, P, P + len(ps), si))
                    parts += [(block_size, num_edges, fused) for _, num_edges, fused in ps]
                    P += len(ps)
        site = [(number_of(prog, ("product", la.number, True)), number_of(prog, ("product", la.number, False))) for la in launches]
        part_site = [(number_of(prog, ("fused", 2 * p)), number_of(prog, ("fused", 2 * p + 1))) for p in range(P)]
        pos = []
        chunk = t.launch_chunk_ptr                                         # (one a launch: :func:`applies`)
        for la, c in zip(launches, chunk):
            col = TRANS_COLS.get(la.form)
            at = None if col is None else la.rows.numpy()[:, col[1]]
            for j in range(t.chunk_run_ptr[c], t.chunk_run_ptr[c + 1]):
                pos.append([] if at is None else np.unique(at[t.run_lo[j]:t.run_hi[j]]))
        pos_ptr, pos = _csr(pos)
        child_ptr, child = _csr(prog.iv_children)
        gsizes = [firsts.size - 1 for la in launches for firsts in (la.groups_host or {}).values()]
        self.runs = [(block_size, num_edges, (r, c0, blocks, key)) for (block_size, num_edges, _), runs in zip(parts, shape.runs_of) for (r, c0), (blocks, key) in runs]
        run_site = [[number_of(prog, ("dense", id(run[2]), once)) for once in (True, False)] for _, _, run in self.runs]
        self.tables = _Packed(_UP_FIELDS, dict(
            entry = entry, site = site, groups = np.diff(t.launch_gsize_ptr), walks = [la.form == "input_block" for la in launches], steps = [la.rows.size(0) for la in launches],
            run_ptr = t.chunk_run_ptr, run_iv = t.run_iv, run_lo = t.run_lo, run_hi = t.run_hi, part_ptr = shape.run_ptr, part = shape.run_part, pos_ptr = pos_ptr, pos = pos,
            gsize_ptr = t.launch_gsize_ptr, grun_ptr = t.gsize_run_ptr, grun_iv = t.grun_iv, grun_lo = t.grun_lo, grun_hi = t.grun_hi, gcount = gsizes, part_site = part_site,
            dense_ptr = t.part_dense_ptr, dense_iv = t.dense_iv, brun_ptr = t.part_brun_ptr, brun_iv = t.brun_iv, brun_lo = t.brun_lo, brun_hi = t.brun_hi,
            blocks = [0 if fused is None else len(fused[3]) for _, _, fused in parts], child_ptr = child_ptr, child = child, reg_iv = prog.reg_iv_np, bounds = prog.iv_bounds,
            run_site = run_site))
        self.parts, self.shape, self.launches = parts, shape, launches
        self.most = np.asarray(prog.launch_parts, dtype = np.int64)
        self.slots = np.asarray(prog.iv_slots, dtype = np.int64)
        self.inside = np.asarray(prog.iv_inside, dtype = bool)
        self.root = int(prog.reg_iv_host[prog.root_region])
        self.cuts, self.part_slots = 6 * len(launches), 2 * P


@njit(cache = True)
def _up(observed, targets, all_targets, valid, prior, held, any_held, down_prior, down_regions, any_down, root, data, offsets, most, slots, inside, n):
    """:func:`plan_up`: what the query computes (the logic of :func:`~..plans._forward_plan`), then its calls."""
    entry = data[offsets[0]:offsets[1]]
    site = data[offsets[1]:offsets[2]]
    groups = data[offsets[2]:offsets[3]]
    walks = data[offsets[3]:offsets[4]]
    steps = data[offsets[4]:offsets[5]]
    run_ptr = data[offsets[5]:offsets[6]]
    run_iv = data[offsets[6]:offsets[7]]
    run_lo = data[offsets[7]:offsets[8]]
    run_hi = data[offsets[8]:offsets[9]]
    part_ptr = data[offsets[9]:offsets[10]]
    part = data[offsets[10]:offsets[11]]
    pos_ptr = data[offsets[11]:offsets[12]]
    pos = data[offsets[12]:offsets[13]]
    gsize_ptr = data[offsets[13]:offsets[14]]
    grun_ptr = data[offsets[14]:offsets[15]]
    grun_iv = data[offsets[15]:offsets[16]]
    grun_lo = data[offsets[16]:offsets[17]]
    grun_hi = data[offsets[17]:offsets[18]]
    gcount = data[offsets[18]:offsets[19]]
    part_site = data[offsets[19]:offsets[20]]
    dense_ptr = data[offsets[20]:offsets[21]]
    dense_iv = data[offsets[21]:offsets[22]]
    brun_ptr = data[offsets[22]:offsets[23]]
    brun_iv = data[offsets[23]:offsets[24]]
    brun_lo = data[offsets[24]:offsets[25]]
    brun_hi = data[offsets[25]:offsets[26]]
    blocks = data[offsets[26]:offsets[27]]
    child_ptr = data[offsets[27]:offsets[28]]
    child = data[offsets[28]:offsets[29]]
    reg_iv = data[offsets[29]:offsets[30]]
    bounds = data[offsets[30]:offsets[31]]
    run_site = data[offsets[31]:offsets[32]]
    K, R = bounds.size // 2, reg_iv.size

    # what is computed, once and per sample
    P, Q = np.zeros(n + 1, dtype = np.int64), np.zeros(n + 1, dtype = np.int64)
    for i in range(n):
        P[i + 1] = P[i] + observed[i]
        Q[i + 1] = Q[i] + targets[i]
    prior = prior.copy()
    if any_down:                                                            # read for a batch of one: kept once, and every interval inside
        for k in range(K):
            if down_prior[k]:
                if P[bounds[2 * k + 1]] != P[bounds[2 * k]]:
                    raise ValueError("a value kept once reads an input-dependent inside value")
                for j in range(K):
                    if inside[k, j] and P[bounds[2 * j + 1]] == P[bounds[2 * j]]:
                        prior[j] = True
    sample = np.zeros(K, dtype = np.bool_)
    whole = np.ones(K, dtype = np.bool_)                                    # whether every region of the interval is held
    if any_held:
        for r in range(R):
            if not held[r]:
                whole[reg_iv[r]] = False
    for k in range(K):
        needed = all_targets or Q[bounds[2 * k]] > 0 or Q[n] > Q[bounds[2 * k + 1]]          # a target outside the scope
        sample[k] = needed and not prior[k] and not (any_held and whole[k])
    reads = sample.copy()                                                   # the intervals whose products are read
    for r in range(R):
        if down_regions[r]:
            reads[reg_iv[r]] = True
    wanted = np.zeros(K, dtype = np.bool_)
    for k in range(K):
        if reads[k]:
            for c in range(child_ptr[k], child_ptr[k + 1]):
                wanted[child[c]] = True
        if any_down and down_prior[k]:
            wanted[k] = True
    if all_targets:
        wanted[root] = True
    todo, read = np.zeros(K, dtype = np.bool_), np.zeros(K, dtype = np.bool_)
    stack, top = np.empty(K, dtype = np.int64), 0
    for k in range(K):
        if wanted[k] and prior[k]:
            read[k] = True
            if not valid[k]:
                todo[k] = True
                stack[top] = k
                top += 1
    while top:                                                              # (their children kept once: held, or computed too)
        top -= 1
        k = stack[top]
        for c in range(child_ptr[k], child_ptr[k + 1]):
            j = child[c]
            if prior[j]:
                read[j] = True
                if not valid[j] and not todo[j]:
                    todo[j] = True
                    stack[top] = j
                    top += 1

    # the calls
    NL, NP, E = steps.size, blocks.size, entry.size // 4
    room = 2 * (NL + NP + dense_iv.size)
    out_site, out_step = np.empty(room, dtype = np.int64), np.empty(room, dtype = np.int64)
    numbers, compact = np.zeros((room, 8), dtype = np.int64), np.zeros((room, 8), dtype = np.int64)
    own = np.full((room, 4), -1, dtype = np.int64)
    what = np.empty((room, 3), dtype = np.int64)
    sizes, part_slots = np.zeros(6 * NL, dtype = np.int64), np.zeros(2 * NP, dtype = np.int64)
    total = 0
    for L in range(NL):
        total += steps[L] + 4
    for g in range(gcount.size):
        total += gcount[g] + 4
    for p in range(NP):
        total += blocks[p] + 4
    lists = np.empty(2 * total, dtype = np.int32)
    k, S = 0, 0
    positions = np.zeros(n, dtype = np.bool_)
    walked = False
    for e in range(E):
        first, end, si = entry[4 * e + 1], entry[4 * e + 2], entry[4 * e + 3]
        for m in range(2):
            keep = todo if m == 0 else sample
            for x in range(first, end):
                if entry[4 * e] == 0:                                       # a product launch
                    count = 0
                    a0, a1, a2 = 0, 0, 0
                    for j in range(run_ptr[x], run_ptr[x + 1]):
                        if keep[run_iv[j]]:
                            count += run_hi[j] - run_lo[j]
                            for q in range(part_ptr[j], part_ptr[j + 1]):
                                a0, a1, a2 = max(a0, most[part[q], 0]), max(a1, most[part[q], 1]), max(a2, most[part[q], 2])
                            for q in range(pos_ptr[j], pos_ptr[j + 1]):
                                positions[pos[q]] = True
                    if count == 0:
                        continue
                    sizes[6 * x + 3 * m], sizes[6 * x + 3 * m + 1], sizes[6 * x + 3 * m + 2] = a0, a1, a2
                    walked = walked or (m == 1 and walks[x] != 0)
                    numbers[S, 0], numbers[S, 1] = count, count < steps[x]
                    if count < steps[x]:
                        own[S, 0] = k
                        for j in range(run_ptr[x], run_ptr[x + 1]):
                            if keep[run_iv[j]]:
                                for s in range(run_lo[j], run_hi[j]):
                                    lists[k] = s
                                    k += 1
                        while k % 4:
                            lists[k] = 0
                            k += 1
                    for i in range(groups[x]):
                        g = gsize_ptr[x] + i
                        gn = 0
                        for j in range(grun_ptr[g], grun_ptr[g + 1]):
                            if keep[grun_iv[j]]:
                                gn += grun_hi[j] - grun_lo[j]
                        numbers[S, 2 + i] = gn
                        if gn < gcount[g]:
                            own[S, 1 + i] = k
                            for j in range(grun_ptr[g], grun_ptr[g + 1]):
                                if keep[grun_iv[j]]:
                                    for s in range(grun_lo[j], grun_hi[j]):
                                        lists[k] = s
                                        k += 1
                            while k % 4:
                                lists[k] = 0
                                k += 1
                    compact[S] = numbers[S]
                    numbers[S, 5], numbers[S, 6], numbers[S, 7] = a0, a1, a2
                    if m == 0:
                        compact[S, 5], compact[S, 6], compact[S, 7] = a0, a1, a2
                    out_site[S], out_step[S] = site[2 * x + m], si
                    what[S, 0], what[S, 1], what[S, 2] = 0, x, m
                    S += 1
                else:                                                       # a sum layer's part: its dense runs, its fused blocks
                    for r in range(dense_ptr[x], dense_ptr[x + 1]):
                        if keep[dense_iv[r]]:
                            numbers[S, 0] = compact[S, 0] = 1
                            out_site[S], out_step[S] = run_site[2 * r + m], si
                            what[S, 0], what[S, 1], what[S, 2] = 1, r, m
                            S += 1
                    count, widest = 0, 0
                    for j in range(brun_ptr[x], brun_ptr[x + 1]):
                        if keep[brun_iv[j]]:
                            count += brun_hi[j] - brun_lo[j]
                            widest = max(widest, slots[brun_iv[j]])
                    if count == 0:
                        continue
                    part_slots[2 * x + m] = widest
                    numbers[S, 0], numbers[S, 1], numbers[S, 7] = count, count < blocks[x], widest
                    compact[S, 0], compact[S, 1], compact[S, 7] = count, count < blocks[x], widest if m == 0 else 0
                    if count < blocks[x]:
                        own[S, 0] = k
                        for j in range(brun_ptr[x], brun_ptr[x + 1]):
                            if keep[brun_iv[j]]:
                                for s in range(brun_lo[j], brun_hi[j]):
                                    lists[k] = s
                                    k += 1
                        while k % 4:
                            lists[k] = 0
                            k += 1
                    out_site[S], out_step[S] = part_site[2 * x + m], si
                    what[S, 0], what[S, 1], what[S, 2] = 2, x, m
                    S += 1
    reg_prior = np.empty(R, dtype = np.int32)
    for r in range(R):
        reg_prior[r] = prior[reg_iv[r]]
    return todo, read, sample, prior[root], reg_prior, positions, out_site[:S], out_step[:S], numbers[:S], compact[:S], own[:S], what[:S], lists[:k], sizes, part_slots, walked


class _FlatCalls:
    """:class:`~..native.Calls` whose objects are made one at a time, as Python runs them. (A program keeps its plans, so nothing here keeps it: dropped, it goes at once.)"""

    temps, temp_flows = (), ()

    def __init__(self, prog, step, site, numbers, compact, own, what, lists: torch.Tensor, walks: bool):
        self._prog, self.step, self.site, self.numbers, self.compact, self.what, self.walks = weakref.ref(prog), step, site, numbers, compact, what, walks
        self.own, self.index, self.base = own, lists, lists.data_ptr() or 16              # (no list at all: every one is -1)

    def __len__(self) -> int:
        return self.site.size

    def length(self, i: int, j: int) -> int:
        """The entries of an index list."""
        raise NotImplementedError

    def list(self, i: int, j: int) -> Optional[torch.Tensor]:
        """The ``j``-th index list of call ``i``, or None (all of the items)."""
        at = int(self.own[i, j])
        return None if at < 0 else self.index[at:at + self.length(i, j)]

    def lists(self, i: int) -> tuple:
        return tuple(self.list(i, j) for j in range(OWN))

    def item(self, i: int, j: int = 0, height: Optional[int] = None) -> Optional[IndexList]:
        t = self.list(i, j)
        if t is None:
            return None
        out = IndexList(None, height)
        out.tensor = t
        return out


class UpCalls(_FlatCalls):
    """A forward pass's (:func:`plan_up`)."""

    def __init__(self, prog, tables: _UpTables, step, site, numbers, compact, own, what, lists, walks):
        super().__init__(prog, step, site, numbers, compact, own, what, lists, walks)
        self.tables = tables

    def length(self, i: int, j: int) -> int:
        return int(self.numbers[i, j + (j > 0)])

    def call(self, i: int) -> tuple:
        kind, x, m = self.what[i].tolist()
        prod_index, once, T = self._prog().steps[int(self.step[i])][1], m == 0, self.tables
        if kind == PRODUCT:
            la, count = T.launches[x], int(self.numbers[i, 0])
            first, end, job = la.steps[1][0] if la.form in TRANS_COLS else (0, la.rows.size(0), None)
            groups = None if la.groups_host is None else {G: (self.item(i, 1 + g), int(self.numbers[i, 2 + g])) for g, G in enumerate(la.groups_host)}
            return "product", prod_index, once, la, Cut([(first, end, job, self.item(i), count)], groups, 3 * (2 * x + m), count), None
        if kind == DENSE:
            block_size, num_edges, run = T.runs[x]
            return "dense", prod_index, once, block_size, num_edges, [run]
        block_size, num_edges, fused = T.parts[x]
        return "fused", prod_index, once, block_size, num_edges, (fused, self.item(i), int(self.numbers[i, 0]), 2 * x + m, T.shape.ivs_of[x])


# ---------------------------------------------------------------------------------------------------------------- the top-down values

#: the arrays of :class:`_DownTables`, in the order :func:`_down` reads them
_DOWN_FIELDS = ("entry", "unit_site", "unit_walk", "unit_all", "unit_height", "child_group", "run_pos_ptr", "run_pos", "group_site", "group_slices", "cw_site", "cw_all", "cw_height",
                "dest_group", "dest_col", "rows_of", "reg_iv", "sum_iv", "dead", "dead_region", "bounds", "run_site")


class _DownTables:
    """What :func:`_down` reads of a program besides :func:`~.top_down._top_down_tables`: the top-down pass's layers in the order they run (``entry``: a sum layer's dense runs and groups of
    fused child blocks, or one stage of a product layer's launches and class weight launches), and what a launch's calls are made of."""

    def __init__(self, prog, td):
        from ....kernels.score import score_tables
        self.flat, self.index = _top_down_tables(prog, td)
        t, entry = self.flat, []
        units, weights, groups, runs = [], [], [], []
        for (kind, pi, layers), recs in zip(td.steps, self.index):
            if kind == "prod":
                for (_, stages, _, _), _ in zip(layers, recs):
                    for launches, _, _, cws in stages:
                        units += launches
                        weights += cws
        units, weights = [None] * len(units), [None] * len(weights)
        for si, ((kind, pi, layers), recs) in enumerate(zip(td.steps, self.index)):
            if kind == "sum":
                for (block_size, dense_runs, fused_groups), (r0, grp) in zip(layers, recs):
                    g0 = len(groups)
                    entry.append((0, r0, r0 + len(dense_runs), g0, g0 + len(fused_groups), si))
                    runs += [(block_size, run) for run in dense_runs]
                    groups += [(block_size, cbs, tables) for cbs, tables in fused_groups.items()]
            else:
                for (_, stages, _, _), (stage_ids, _) in zip(layers, recs):
                    for (launches, _, _, cws), (u0, w0) in zip(stages[::-1], stage_ids[::-1]):      # the order they run in
                        entry.append((1, u0, u0 + len(launches), w0, w0 + len(cws), si))
                        units[u0:u0 + len(launches)], weights[w0:w0 + len(cws)] = launches, cws
        self.units, self.weights, self.groups, self.runs = units, weights, groups, runs
        walk = [la.form in TRANS_COLS for la in units]
        child_group = [la.host["group"] if w else np.zeros(len(la.host["children"]), dtype = np.int64) for la, w in zip(units, walk)]
        pos = []
        for u, (la, w) in enumerate(zip(units, walk)):                      # the positions a run of children's walks read
            c0 = int(t.unit_child_ptr[u])
            for j in range(t.unit_run_ptr[u], t.unit_run_ptr[u + 1]):
                a, b = (int(t.run_child_ptr[j + d]) - c0 for d in (0, 1))
                pos.append(np.unique(np.asarray(la.host["parents"])[la.host["ptr"][a]:la.host["ptr"][b], TRANS_COLS[la.form][1]]) if w else [])
        pos_ptr, pos = _csr(pos)
        score = score_tables(prog)
        flat = lambda xs: np.concatenate([np.asarray(x, dtype = np.int64).reshape(-1) for x in xs]) if len(xs) else np.zeros(0, dtype = np.int64)
        self.tables = _Packed(_DOWN_FIELDS, dict(
            entry = entry, unit_site = [[number_of(prog, ("down", la.number, once)) for once in (True, False)] for la in units], unit_walk = walk,
            unit_all = [la.tiles.numel() // NODE_TILE if w else la.children.size(0) for la, w in zip(units, walk)], unit_height = [la.tile_height for la in units],
            child_group = flat(child_group), run_pos_ptr = pos_ptr, run_pos = pos,
            group_site = [[number_of(prog, ("fused down", tb["number"], once)) for once in (True, False)] for _, _, tb in groups],
            group_slices = [max(cbs // 32, 1) for _, cbs, _ in groups],
            cw_site = [number_of(prog, ("weights", la.number)) for la in weights], cw_all = [la.tiles.numel() for la in weights], cw_height = [la.tile_height for la in weights],
            dest_group = flat([la.host["group"] for la in weights]), dest_col = flat([la.host["dests"][:, 1] for la in weights]),
            rows_of = [len(score.rows[g]) if g >= 0 else 0 for g in score.group_of], reg_iv = td.reg_iv, sum_iv = prog.reg_iv_np, dead = td.dead, dead_region = td.dead_region,
            bounds = td.iv_bounds, run_site = [[number_of(prog, ("dense down", id(run), once)) for once in (True, False)] for _, run in runs]))


@njit(cache = True)
def _tiled(group, at, lists, k, tile):
    """The rows ``at`` of a walk's table in node tiles (:func:`~....kernels.common._node_tiles`) written into ``lists`` from ``k`` on: ``(the end, their most rows)``."""
    groups = 0
    for p in at:
        groups = max(groups, group[p] + 1)
    count = np.zeros(groups + 1, dtype = np.int64)
    for p in at:
        count[group[p]] += 1
    first, total = np.empty(groups, dtype = np.int64), 0
    for g in range(groups):
        first[g] = total
        total += (count[g] + tile - 1) // tile
        count[g] = 0
    lists[k:k + total * tile] = -1
    most = 1
    for p in at:
        g = group[p]
        r = count[g]
        lists[k + (first[g] + r // tile) * tile + r % tile] = p
        count[g] = r + 1
        most = max(most, min(r + 1, tile))
    return k + total * tile, most


@njit(cache = True)
def _down(targets, every, once, valid, held, any_held, scoring, data, offsets, more, at, work, n, K, tile):
    """:func:`plan_down`: what the pass computes (:func:`~.top_down._top_down_modes`), then its calls."""
    entry = more[at[0]:at[1]]
    unit_site = more[at[1]:at[2]]
    unit_walk = more[at[2]:at[3]]
    unit_all = more[at[3]:at[4]]
    unit_height = more[at[4]:at[5]]
    child_group = more[at[5]:at[6]]
    run_pos_ptr = more[at[6]:at[7]]
    run_pos = more[at[7]:at[8]]
    group_site = more[at[8]:at[9]]
    group_slices = more[at[9]:at[10]]
    cw_site = more[at[10]:at[11]]
    cw_all = more[at[11]:at[12]]
    cw_height = more[at[12]:at[13]]
    dest_group = more[at[13]:at[14]]
    dest_col = more[at[14]:at[15]]
    rows_of = more[at[15]:at[16]]
    reg_iv = more[at[16]:at[17]]
    sum_iv = more[at[17]:at[18]]
    dead = more[at[18]:at[19]]
    dead_region = more[at[19]:at[20]]
    bounds = more[at[20]:at[21]]
    run_site = more[at[21]:at[22]]
    unit_child_ptr = data[offsets[8]:offsets[9]]
    unit_run_ptr = data[offsets[9]:offsets[10]]
    run_child_ptr = data[offsets[10]:offsets[11]]
    cw_dest_ptr = data[offsets[25]:offsets[26]]
    dest_pos = data[offsets[27]:offsets[28]]
    group_block_ptr = data[offsets[39]:offsets[40]]
    R = reg_iv.size

    # which values are computed
    Q = np.zeros(n + 1, dtype = np.int64)
    for i in range(n):
        Q[i + 1] = Q[i] + targets[i]
    needed = np.empty(R, dtype = np.bool_)
    req, sample = np.empty(R, dtype = np.bool_), np.empty(R, dtype = np.bool_)
    for r in range(R):
        k = reg_iv[r]
        needed[r] = every or Q[bounds[2 * k + 1]] > Q[bounds[2 * k]]
        has = valid[r] if once[k] else (any_held and held[r])
        req[r] = needed[r] and not has
        sample[r] = req[r] and not once[k]
    child_mode, dest_sel, cw_count = work[0], work[1], work[2]
    _, unit_count, _, _, _, run_mode, block_mode, group_count, prior = _top_down_modes(req, targets, once, scoring, data, offsets, work[0], work[1], work[2], work[3], work[4], work[5], work[6],
                                                                                      work[7])

    # the calls
    U, W, G, E = unit_all.size, cw_all.size, group_slices.size, entry.size // 6
    room = 2 * U + W + 2 * G + run_site.size
    out_site, out_step = np.empty(room, dtype = np.int64), np.empty(room, dtype = np.int64)
    numbers = np.zeros((room, 8), dtype = np.int64)
    own, lengths = np.full((room, 4), -1, dtype = np.int64), np.zeros((room, 4), dtype = np.int64)
    what = np.empty((room, 3), dtype = np.int64)
    total = 0
    for u in range(U):
        c = unit_count[u, 0] + unit_count[u, 1]
        total += (c * tile if unit_walk[u] else c) + 8
    for w in range(W):
        total += (cw_count[w] * tile if scoring else 0) + 4
    for g in range(G):
        total += (group_count[g, 0] + group_count[g, 1]) * (1 + group_slices[g]) + 16
    lists = np.empty(total, dtype = np.int32)
    k, S = 0, 0
    positions = np.zeros(n, dtype = np.bool_)
    widest = 1
    for t in range(n):
        widest = max(widest, rows_of[t])
    seen = np.zeros((n, widest), dtype = np.bool_)                          # the class weights written so far (:func:`~.top_down.class_weight_writes`)
    fill = False
    for e in range(E):
        kind, a0, a1, b0, b1, si = entry[6 * e], entry[6 * e + 1], entry[6 * e + 2], entry[6 * e + 3], entry[6 * e + 4], entry[6 * e + 5]
        for m in range(2):                                                  # once (mode 1), then per sample (mode 0)
            mode = 1 - m
            if kind == 0:                                                   # a sum layer: its dense runs, its fused child blocks
                for r in range(a0, a1):
                    if run_mode[r] == mode:
                        numbers[S, 0] = 1
                        out_site[S], out_step[S] = run_site[2 * r + m], si
                        what[S, 0], what[S, 1], what[S, 2] = 1, r, m
                        S += 1
                for g in range(b0, b1):
                    count, size = group_count[g, mode], group_block_ptr[g + 1] - group_block_ptr[g]
                    if count == 0:
                        continue
                    numbers[S, 0], numbers[S, 1] = count, count < size
                    if count < size:
                        own[S, 0], lengths[S, 0] = k, count
                        first = k
                        for b in range(size):
                            if block_mode[group_block_ptr[g] + b] == mode:
                                lists[k] = b
                                k += 1
                        while k % 4:
                            lists[k] = 0
                            k += 1
                        own[S, 1], lengths[S, 1] = own[S, 0], count
                        sl = group_slices[g]
                        if sl > 1:                                          # (the blocks' slices: :func:`~....kernels.sum.fused_cuda.slices`)
                            own[S, 1], lengths[S, 1] = k, count * sl
                            for b in range(count):
                                for j in range(sl):
                                    lists[k] = lists[first + b] * sl + j
                                    k += 1
                            while k % 4:
                                lists[k] = 0
                                k += 1
                    out_site[S], out_step[S] = group_site[2 * g + m], si
                    what[S, 0], what[S, 1], what[S, 2] = 2, g, m
                    S += 1
                continue
            for u in range(a0, a1):                                         # a stage's launches
                count, c0 = unit_count[u, mode], unit_child_ptr[u]
                if count == 0:
                    continue
                size, height, items = unit_child_ptr[u + 1] - c0, unit_height[u], unit_all[u]
                if unit_walk[u]:
                    for j in range(unit_run_ptr[u], unit_run_ptr[u + 1]):
                        if child_mode[j] == mode:
                            for q in range(run_pos_ptr[j], run_pos_ptr[j + 1]):
                                positions[run_pos[q]] = True
                if count < size:
                    chosen, c = np.empty(count, dtype = np.int64), 0
                    for j in range(unit_run_ptr[u], unit_run_ptr[u + 1]):
                        if child_mode[j] == mode:
                            for x in range(run_child_ptr[j] - c0, run_child_ptr[j + 1] - c0):
                                chosen[c] = x
                                c += 1
                    own[S, 0] = k
                    if unit_walk[u]:
                        first = k
                        k, high = _tiled(child_group[c0:c0 + size], chosen, lists, k, tile)
                        lengths[S, 0], items = k - first, (k - first) // tile
                        height = 1 if high == 1 else 4 if high <= 4 else tile
                    else:
                        for x in range(count):
                            lists[k] = chosen[x]
                            k += 1
                        while k % 4:
                            lists[k] = 0
                            k += 1
                        lengths[S, 0], items, height = count, count, 0
                numbers[S, 0], numbers[S, 1], numbers[S, 2] = items, count < size, height
                out_site[S], out_step[S] = unit_site[2 * u + m], si
                what[S, 0], what[S, 1], what[S, 2] = 3, u, m
                S += 1
        if kind == 1 and scoring:                                           # its class weight launches
            for w in range(b0, b1):
                count, d0 = cw_count[w], cw_dest_ptr[w]
                if count == 0:
                    continue
                size, height, items = cw_dest_ptr[w + 1] - d0, cw_height[w], cw_all[w]
                chosen, c = np.empty(count, dtype = np.int64), 0
                fresh, old = 0, 0
                for x in range(size):
                    if dest_sel[d0 + x]:
                        chosen[c] = x
                        c += 1
                        if seen[dest_pos[d0 + x], dest_col[d0 + x]]:
                            old += 1
                        else:
                            fresh += 1
                for c in range(count):
                    seen[dest_pos[d0 + chosen[c]], dest_col[d0 + chosen[c]]] = True
                store = old == 0                                            # (the launch writes every destination of its first)
                fill = fill or (not store and fresh > 0)
                if count < size:
                    first = k
                    own[S, 0] = k
                    k, high = _tiled(dest_group[d0:d0 + size], chosen, lists, k, tile)
                    lengths[S, 0], items = k - first, k - first
                    height = 1 if high == 1 else 4 if high <= 4 else tile
                numbers[S, 0], numbers[S, 1], numbers[S, 2], numbers[S, 3] = items, count < size, height, store
                out_site[S], out_step[S] = cw_site[w], si
                what[S, 0], what[S, 1], what[S, 2] = 4, w, store
                S += 1
    if scoring:
        for t in range(n):
            if targets[t]:
                for c in range(rows_of[t]):
                    fill = fill or not seen[t, c]
    else:
        fill = True
    keep, done, now = np.empty(R, dtype = np.bool_), np.empty(R, dtype = np.bool_), np.empty(R, dtype = np.bool_)
    reads = np.zeros(K, dtype = np.bool_)
    any_dead = False
    dead_of = np.zeros(R, dtype = np.bool_)
    for r in range(R):
        o = once[reg_iv[r]]
        keep[r], done[r], now[r] = o and needed[r], req[r] and o, needed[r] and not o
        dead_of[r] = sample[r] and dead_region[r] != 0
        any_dead = any_dead or dead_of[r]
        if prior[r]:
            reads[sum_iv[r]] = True
    gone, D = np.empty(dead.size if any_dead else 0, dtype = np.int32), 0
    if any_dead:
        for d in range(dead.size // 2):
            if sample[dead[2 * d + 1]]:
                gone[D], gone[D + 1] = dead[2 * d], dead[2 * d + 1]
                D += 2
    once32 = np.empty(once.size, dtype = np.int32)
    for i in range(once.size):
        once32[i] = once[i]
    return req, keep, done, sample, now, reads, gone[:D], dead_of, fill, positions, once32, out_site[:S], out_step[:S], numbers[:S], own[:S], lengths[:S], what[:S], lists[:k]


class DownCalls(_FlatCalls):
    """A top-down pass's (:func:`plan_down`)."""

    def __init__(self, prog, td, tables: _DownTables, step, site, numbers, own, lengths, what, lists):
        super().__init__(prog, step, site, numbers, numbers, own, what, lists, False)
        self.td, self.tables, self.lengths = td, tables, lengths

    def length(self, i: int, j: int) -> int:
        return int(self.lengths[i, j])

    def call(self, i: int) -> tuple:
        kind, x, m = self.what[i].tolist()
        prod_index, T = self.td.steps[int(self.step[i])][1], self.tables
        height = int(self.numbers[i, 2])
        if kind == DENSE:
            block_size, run = T.runs[x]
            return "dense", prod_index, m == 0, block_size, [run]
        if kind == FUSED:
            block_size, cbs, tables = T.groups[x]
            item = self.item(i)
            if item is not None and cbs // 32 > 1:
                item.tensor._slices = (cbs // 32, self.list(i, 1))
            return "fused", prod_index, m == 0, block_size, cbs, tables, item
        if kind == DOWN:
            return "down", prod_index, m == 0, T.units[x], self.item(i, height = height or None), None
        return "weights", prod_index, False, T.weights[x], self.item(i, height = height), bool(m), None


# ---------------------------------------------------------------------------------------------------------------- the plans

class FlatPlan:
    """A :class:`~..plans.QueryPlan` planned by :func:`plan_up`: what a query reads of it, and its steps' objects for whoever asks."""

    prior: bool

    def __init__(self, prog, todo, prior_read, prior, sample, root_prior, reg_prior, input_reads, positions, calls, sizes, part_slots, top_down):
        self._prog, self._sizes, self._part_slots = weakref.ref(prog), sizes, part_slots
        self.todo, self.prior_read, self.sample = torch.from_numpy(todo), prior_read, sample
        self.prior, self.root_prior, self.reg_prior = prior, root_prior, reg_prior
        self.input_reads, self.input_positions, self.calls, self.top_down = input_reads, positions, calls, top_down

    @cached_property
    def sizes(self) -> list:
        return self._sizes.tolist()

    @cached_property
    def part_slots(self) -> list:
        return self._part_slots.tolist()

    @cached_property
    def _steps(self) -> tuple:
        lists, prog = IndexLists(), self._prog()
        out = _forward_steps(prog, self.todo.numpy(), self.sample, lists)
        lists.upload(prog.dev)
        return out

    @property
    def steps(self) -> list:
        return self._steps[0]

    @property
    def busy(self) -> list:
        return self._steps[1]


class FlatTopDown:
    """A :class:`~..plans.TopDownPlan` planned by :func:`plan_down`, likewise."""

    fold_part = fold_ptr = None
    fold_sizes = ()

    def __init__(self, **fields):
        self.__dict__.update(fields)

    @cached_property
    def _steps(self) -> tuple:
        from .top_down import class_weight_writes
        prog, td = self._prog(), self._td
        targets, once, scoring = self._question
        t, index = _top_down_tables(prog, td)
        work = _mode_workspace(t, td)
        positions = np.ones(prog.n, dtype = bool) if targets is None else targets
        m = _top_down_modes(self._req, positions, once, scoring, t.data, t.offsets, *work)
        lists = IndexLists()
        out, busy, _ = _top_down_steps(td, t, index, m, scoring, lists)
        td.shared["mode_work"] = work
        if scoring:
            class_weight_writes(prog, [out[si] for si in busy], positions)
        lists.upload(prog.dev)
        return out, busy

    @property
    def steps(self) -> list:
        return self._steps[0]

    @property
    def busy(self) -> list:
        return self._steps[1]


@njit(cache = True)
def _four(x):
    """``x`` rounded up to a multiple of 4."""
    return (x + 3) // 4 * 4


@njit(cache = True)
def _put(to, k, pieces):
    """``pieces`` written into ``to`` one after the other from ``k`` on: the end."""
    for x in pieces:
        to[k:k + x.size] = x
        k += x.size
    return k


@njit(cache = True)
def _put_rows(to, k, pieces):
    """:func:`_put` of matrices, row by row."""
    for x in pieces:
        to[k:k + x.size] = x.reshape(x.size)
        k += x.size
    return k


@njit(cache = True)
def _put_lists(to, k, pieces):
    """:func:`_put`, each from a multiple of 4 on."""
    for x in pieces:
        to[k:k + x.size] = x
        k += _four(x.size)
    return k


@njit(cache = True)
def _down_sizes(d):
    """What :func:`_down`'s arrays take of :func:`_plan_down`'s three: flags, words, lists."""
    return 5 * d[0].size + d[5].size + d[9].size, 21 * d[11].size + d[7].sum(), _four(d[10].size) + _four(d[6].size) + _four(d[17].size)


@njit(cache = True)
def _put_down(d, sizes, flags, words, lists, f, w, l):
    dead = np.nonzero(d[7])[0]
    sizes[0], sizes[1], sizes[2], sizes[3], sizes[4], sizes[5] = d[11].size, dead.size, d[10].size, d[6].size, d[17].size, d[8]
    f = _put(flags, f, (d[0], d[1], d[2], d[3], d[4], d[5], d[9]))
    w = _put_rows(words, _put(words, w, (d[11], d[12], dead)), (d[13], d[14], d[15], d[16]))
    return f, w, _put_lists(lists, l, (d[10], d[6], d[17]))


@njit(cache = True)
def _up_sizes(u):
    """What :func:`_up`'s take."""
    return 3 * u[0].size + u[5].size, 25 * u[6].size + u[13].size + u[14].size, _four(u[4].size) + _four(u[5].size) + _four(u[12].size)


@njit(cache = True)
def _put_up(u, td_reads, sizes, flags, words, lists, f, w, l):
    sizes[6], sizes[7], sizes[8], sizes[9], sizes[10] = u[6].size, u[12].size, u[3], u[15], u[1].any()
    positions = u[5] | td_reads
    f = _put(flags, f, (u[0], u[1], u[2], positions))
    w = _put_rows(words, _put(words, w, (u[6], u[7], u[13], u[14])), (u[8], u[9], u[10], u[11]))
    return f, w, _put_lists(lists, l, (u[4], positions.astype(np.int32), u[12]))


@njit(cache = True)
def _plan_down(targets, every, once, valid, held, any_held, scoring, data, offsets, more, at, work, n, K, tile):
    """
    A query's top-down plan (:func:`_down`), everything of it in four arrays, as every array costs the caller: ``(flags, words, lists, sizes)``, bool, int64 and int32 (its pieces from
    multiples of 4 on, copied up as they are) -- the pieces in the order :func:`_made` reads them -- and the numbers it needs for that.
    """
    d = _down(targets, every, once, valid, held, any_held, scoring, data, offsets, more, at, work, n, K, tile)
    f, w, l = _down_sizes(d)
    sizes, flags, words, lists = np.zeros(12, dtype = np.int64), np.empty(f, dtype = np.bool_), np.empty(w, dtype = np.int64), np.zeros(l, dtype = np.int32)
    _put_down(d, sizes, flags, words, lists, 0, 0, 0)
    return flags, words, lists, sizes


@njit(cache = True)
def _plan_up(observed, targets, every, valid, prior, held, any_held, td_prior, td_regions, td_reads, root, T, at, most, slots, inside, n):
    """The plan of a query's inside values (:func:`_up`), likewise, by its top-down plan's ``td_prior``, ``td_regions`` and ``td_reads`` (nothing set where there is none)."""
    u = _up(observed, targets, every, valid, prior, held, any_held, td_prior, td_regions, td_prior.any(), root, T, at, most, slots, inside, n)
    f, w, l = _up_sizes(u)
    sizes, flags, words, lists = np.zeros(12, dtype = np.int64), np.empty(f, dtype = np.bool_), np.empty(w, dtype = np.int64), np.zeros(l, dtype = np.int32)
    _put_up(u, td_reads, sizes, flags, words, lists, 0, 0, 0)
    return flags, words, lists, sizes


@njit(cache = True)
def _plan_both(targets, every, once, td_valid, td_held, any_td_held, scoring, data, offsets, more, more_at, work, n, K, tile, observed, valid, prior, held, any_held, root, T, at, most, slots,
               inside):
    """Both, the top-down one's pieces first."""
    d = _down(targets, every, once, td_valid, td_held, any_td_held, scoring, data, offsets, more, more_at, work, n, K, tile)
    u = _up(observed, targets, every, valid, prior, held, any_held, d[5], d[4] | d[1], d[5].any(), root, T, at, most, slots, inside, n)
    a, b = _down_sizes(d), _up_sizes(u)
    sizes, flags = np.zeros(12, dtype = np.int64), np.empty(a[0] + b[0], dtype = np.bool_)
    words, lists = np.empty(a[1] + b[1], dtype = np.int64), np.zeros(a[2] + b[2], dtype = np.int32)
    f, w, l = _put_down(d, sizes, flags, words, lists, 0, 0, 0)
    _put_up(u, d[9], sizes, flags, words, lists, f, w, l)
    return flags, words, lists, sizes


class _Pieces:
    """An array cut from its start on."""

    def __init__(self, a):
        self.a, self.at = a, 0

    def next(self, *shape: int, step: int = 1):
        size = 1
        for s in shape:
            size *= s
        at, self.at = self.at, self.at + -(-size // step) * step
        return self.a[at:at + size] if len(shape) == 1 else self.a[at:at + size].reshape(shape)


def _none(size: int) -> np.ndarray:
    return np.zeros(size, dtype = bool)


def _tables(prog, td) -> tuple:
    """A program's :class:`_UpTables` and, of its top-down program ``td``, the :class:`_DownTables` (None without)."""
    up, down = prog.__dict__.get("flat_up"), prog.__dict__.get("flat_down")
    if up is None:
        up = prog.flat_up = _UpTables(prog)
    if td is not None and (down is None or down[0] is not td):
        down = prog.flat_down = (td, _DownTables(prog, td))
    return up, None if td is None else down[1]


def _made(prog, observed, targets, valid, prior, held, top_down: Optional[dict], given: Optional[FlatTopDown] = None) -> tuple:
    """``(plan of the inside values, top-down plan)`` of a query: the first unless ``observed`` is None, the second where ``top_down`` says of what (:func:`~..plans.query_plan`'s), else
    ``given`` (or None)."""
    up, down = observed is not None, top_down is not None
    program = top_down["program"] if down else None
    U, T = _tables(prog, program)
    n, R, K, everywhere = prog.n, len(prog.slots), prog.iv_bounds.shape[0], targets is None
    positions = np.ones(n, dtype = bool) if everywhere else targets
    if down:
        once, td_held, scoring = top_down["once"], top_down["held"], top_down.get("scoring", False)
        work = _mode_workspace(T.flat, program)
        its = (positions, everywhere, once, np.asarray(top_down["valid"], dtype = bool), _none(1) if td_held is None else td_held, td_held is not None, scoring,
               T.flat.data, T.flat.offsets, T.tables.data, T.tables.offsets, work, n, K, NODE_TILE)
    if up:
        values = (np.asarray(valid, dtype = bool), prior, _none(1) if held is None else held, held is not None)
        circuit = (U.root, U.tables.data, U.tables.offsets, U.most, U.slots, U.inside)
    if up and down:
        flags, words, lists, sizes = _plan_both(*its, observed, *values, *circuit)
    elif down:
        flags, words, lists, sizes = _plan_down(*its)
    else:
        of_td = (_none(K), _none(R), _none(n)) if given is None else (given.prior, given.per_sample | given.once, given.input_reads)
        flags, words, lists, sizes = _plan_up(observed, positions, everywhere, *values, *of_td, *circuit, n)
    if down:
        program.shared["mode_work"] = work                                  # (read: for the next plan)
    S, dead, ivs, gone, kd, fill, Q, ku, root_prior, walks, any_prior, _ = sizes.tolist()
    flags, words, L = _Pieces(flags), _Pieces(words), _Pieces(lists)
    on = on_device([L.next(size, step = 4) for size in ((ivs, gone, kd) if down else ()) + ((R, n, ku) if up else ())], prog.dev)
    td, plan = given, None
    if down:
        root = prog.root_region
        req, keep, done, sample, now, reads, read_at = (*(flags.next(R) for _ in range(5)), flags.next(K), flags.next(n))
        site, step, dead_regions, numbers, own, lengths, what = words.next(S), words.next(S), words.next(dead), words.next(S, 8), words.next(S, 4), words.next(S, 4), words.next(S, 3)
        td = FlatTopDown(root = (bool(req[root]), bool(once[program.reg_iv[root]])), once = keep, todo = done, sample = sample, per_sample = now, once_iv = on[0], prior = reads,
                         dead = on[1].view(-1, 2) if gone else None, dead_regions = dead_regions, cw_fill = bool(fill), input_reads = read_at,
                         calls = DownCalls(prog, program, T, step, site, numbers, own, lengths, what, on[2]), _prog = weakref.ref(prog), _td = program,
                         _question = (targets, once, scoring), _req = req)
    if up:
        todo, read, sample, read_at = flags.next(K), flags.next(K), flags.next(K), flags.next(n)
        site, step, cuts, part_slots = words.next(Q), words.next(Q), words.next(U.cuts), words.next(U.part_slots)
        numbers, compact, own, what = words.next(Q, 8), words.next(Q, 8), words.next(Q, 4), words.next(Q, 3)
        plan = FlatPlan(prog, todo, read, bool(any_prior), sample, bool(root_prior), on[-3], on[-2], read_at, UpCalls(prog, U, step, site, numbers, compact, own, what, on[-1], bool(walks)),
                        cuts, part_slots, td)
    return plan, td


def plan_down(prog, td, targets: Optional[np.ndarray], once: np.ndarray, valid: np.ndarray, held: Optional[np.ndarray], scoring: bool = False) -> FlatTopDown:
    """The plan :func:`~..plans.top_down_plan` makes of the same."""
    return _made(prog, None, targets, None, None, None, dict(program = td, once = once, valid = valid, held = held, scoring = scoring))[1]


def plan_up(prog, observed: np.ndarray, targets: Optional[np.ndarray], valid: np.ndarray, prior: np.ndarray, held: Optional[np.ndarray], td: Optional[FlatTopDown]) -> FlatPlan:
    """The plan :func:`~..plans._forward_plan` makes of the same, of ``prog``'s automaton."""
    return _made(prog, observed, targets, valid, prior, held, None, td)[0]


def plan_both(prog, observed: np.ndarray, targets: Optional[np.ndarray], valid: np.ndarray, prior: np.ndarray, held: Optional[np.ndarray], top_down: dict) -> tuple:
    """:func:`plan_up`'s and :func:`plan_down`'s of one query (``top_down``: :func:`~..plans.query_plan`'s), in one go."""
    return _made(prog, observed, targets, valid, prior, held, top_down)

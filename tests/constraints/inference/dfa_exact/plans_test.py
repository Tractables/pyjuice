"""
Query plans (:mod:`pyjuice.constraints.inference.dfa_exact.queries.backend.plans`) and the input-independent values they
keep in ``prior_mars``:

* a plan cuts every launch, dense run and fused part to exactly the values the query needs, input-dependent ones per
  sample and input-independent ones not yet kept once -- against the definitions, from the scopes, on every kind of
  PC; every product step carries its product's interval;
* the input-independent values are those of the scope with nothing observed (the reference with everything
  missing), and a planned forward computes the needed input-dependent values as the full one does, leaving the
  others untouched;
* they are kept inside :func:`pyjuice.fast_inference` (the second query computes none, and gets the same marginal)
  and recomputed by every query outside it, following in-place parameter updates;
* the top-down values kept once are those with nothing observed outside their interval, by the same rule, closed
  upward; a forward told the buffers hold some per-sample values computes none of them.

Marginals under every pattern of evidence, which run on these plans, are tested in ``liveness_test.py``.
"""
import dataclasses
import types

import numpy as np
import pytest
import torch

import pyjuice as juice
import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.queries.backend import forward as F
from pyjuice.constraints.inference.dfa_exact.queries import marginal as M
from pyjuice.constraints.inference.dfa_exact.kernels.live import liveness
from pyjuice.constraints.inference.dfa_exact.kernels.common import NODE_TILE, TEMP, IndexList, node_tiles, pack_aligned
from pyjuice.constraints.inference.dfa_exact.kernels.prod import Launch
from pyjuice.constraints.inference.dfa_exact.queries.backend.planners.flat import DownCalls, FlatPlan, FlatTopDown, UpCalls
from pyjuice.constraints.inference.dfa_exact.queries.backend.plans import (TopDownPlan, free_regions,
                                                                         per_sample_intervals, prior_regions,
                                                                         query_plan, top_down_free, top_down_prior)

V = 3
KINDS = {"hmm": 6, "hmm_untied": 6, "hmm_block_sparse": 6, "left_linear": 6, "pd": 8, "pd_prod_dominated": 8,
         "pd_blockified": 8, "hand": 5, "hand_permuted": 5, "hand_unit": 4, "hand_left": 5}         # see conftest.py


def compiled(build_pc, kind):
    n = KINDS[kind]
    return jc.compile(jc.DFA.contains([[1, 2]], V), build_pc(kind, n, V)), n


def prefixes(n, lengths, seed = 0):
    """A batch whose sample b observes its first lengths[b] tokens (decoding), the rest missing."""
    g = torch.Generator().manual_seed(seed)
    data = torch.randint(0, V, (len(lengths), n), generator = g)
    missing = torch.arange(n)[None, :] >= torch.tensor(lengths)[:, None]
    return data, missing


def out_interval(launch, rows):
    """Every step's output interval ``(entry, exit)`` (host rows, by contraction)."""
    if launch.form == "input_block":
        return rows[:, 2], rows[:, 5]
    if launch.form == "block_input":
        return rows[:, 3], rows[:, 5] + 1
    if launch.form == "block_block":
        return rows[:, 5], rows[:, 7]
    return rows[:, 3], rows[:, 4]


def temp_reads(launch, rows):
    """The scratch rows every step reads: [S, 2], -1 where an operand is not scratch."""
    out = torch.full((rows.size(0), 2), -1, dtype = torch.long)
    k = launch.kinds
    if launch.form == "input_block" and k[0] == TEMP:
        out[:, 0] = rows[:, 3]
    elif launch.form == "block_input" and k[0] == TEMP:
        out[:, 0] = rows[:, 1]
    elif launch.form == "block_block":
        if k[0] == TEMP:
            out[:, 0] = rows[:, 1]
        if k[1] == TEMP:
            out[:, 1] = rows[:, 3]
    elif launch.form == "copy" and k[0] == TEMP:
        out[:, 0] = rows[:, 1]
    return out


def out_temp(launch):
    return launch.kinds[2] if launch.form == "block_block" else launch.kinds[1]


@pytest.mark.parametrize("seed", range(8))
def test_input_reads_count_every_step_a_plan_runs(seed):
    """`input_reads` marks the inputs of every step a plan's launches run, and no other: the input @ block and
    block @ input steps of every stage's cut -- every step of a chunk, or those of its index list; every group's steps
    where the grouped kernel runs them --, forward or kept once (and the top-down pass's folds), and the parents of
    every child a top-down launch of those forms walks (all of them, or its node tiles' children, padding aside);
    launches of other forms read none."""
    from types import SimpleNamespace as NS
    from pyjuice.constraints.inference.dfa_exact.compiled.program import TRANS_COLS
    from pyjuice.constraints.inference.dfa_exact.kernels.common import IndexList
    from pyjuice.constraints.inference.dfa_exact.kernels.prod import Cut
    from pyjuice.constraints.inference.dfa_exact.queries.backend.plans import input_reads
    rng = np.random.default_rng(seed)
    n = int(rng.integers(4, 40))
    want_fw, want_td = np.zeros(n, dtype = bool), np.zeros(n, dtype = bool)

    def stage(want):
        out = []
        for _ in range(int(rng.integers(0, 4))):
            form = str(rng.choice(["input_block", "block_input", "block_block", "copy"]))
            S = int(rng.integers(1, 30))
            rows = rng.integers(0, n, (S, 9))
            col = TRANS_COLS.get(form, (None, None))[1]
            edges = np.unique(np.concatenate([[0, S], rng.integers(0, S, 3)]))
            chunks = []
            for s0, s1 in zip(edges[:-1], edges[1:]):
                if rng.random() < 0.3:
                    continue
                sel = None if rng.random() < 0.4 else np.sort(rng.choice(s1 - s0, int(rng.integers(1, s1 - s0 + 1)),
                                                                          replace = False))
                chunks.append((int(s0), int(s1), None, None if sel is None else IndexList(sel.astype(np.int32)),
                               int(s1 - s0 if sel is None else sel.size)))
                if col is not None:
                    want[rows[s0:s1, col] if sel is None else rows[s0 + sel, col]] = True
            groups, groups_host = None, None
            if form == "input_block" and rng.random() < 0.6:
                firsts = np.unique(np.concatenate([[0, S], rng.integers(0, S, 4)]))
                groups_host = {4: firsts}
                g = None if rng.random() < 0.4 else np.sort(rng.choice(firsts.size - 1, int(rng.integers(
                    1, firsts.size)), replace = False))
                groups = {4: (None if g is None else IndexList(g.astype(np.int32)), 0)}
                for k in (range(firsts.size - 1) if g is None else g):
                    want[rows[firsts[k]:firsts[k + 1], col]] = True
            launch = NS(form = form, rows = torch.from_numpy(rows), groups_host = groups_host)
            out.append([(launch, Cut(chunks, groups, 0, 1))])
        return out

    def walks(want):
        out = []
        for _ in range(int(rng.integers(0, 4))):
            form = str(rng.choice(["input_block", "block_input", "block_block", "copy"]))
            C = int(rng.integers(1, 12))
            ptr = np.concatenate([[0], np.cumsum(rng.integers(1, 4, C))])
            parents = rng.integers(0, n, (int(ptr[-1]), 9))
            col = TRANS_COLS.get(form, (None, None))[1]
            item = None
            if rng.random() < 0.6:
                c = rng.choice(C, int(rng.integers(1, C + 1)), replace = False)
                tiles = np.full(-(-c.size // 16) * 16, -1, dtype = np.int32)
                tiles[:c.size] = c
                item = IndexList(tiles)
            else:
                c = np.arange(C)
            if col is not None:
                for k in c:
                    want[parents[ptr[k]:ptr[k + 1], col]] = True
            out.append((NS(form = form, host = dict(ptr = ptr, parents = parents)), item))
        return out

    forward = [("prod", 0, [(stage(want_fw), stage(want_fw), 0, 0)]), ("sum", 1, [])]
    assert np.array_equal(input_reads(n, forward), want_fw)
    top_down = [("prod", 0, [((stage(want_td), stage(want_td)), [(walks(want_td), walks(want_td), walks(np.zeros(n,
               dtype = bool)))], 0, 0)]), None, ("sum", 1, [])]
    assert np.array_equal(input_reads(n, top_down, top_down = True), want_td)


@pytest.mark.parametrize("seed", range(6))
def test_the_unobserved_intervals_are_numpys(seed):
    """`_unobserved` (numba) is numpy's prefix formulas: per interval ``[a, b)``, no observed position inside it (the
    input-independent inside values, `free_regions`) or, ``outside``, none outside it (the input-independent top-down
    values, `top_down_free`) -- empty intervals, the whole sequence, nothing or everything observed."""
    from pyjuice.constraints.inference.dfa_exact.queries.backend.plans import _unobserved
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 40))
    bounds = np.sort(rng.integers(0, n + 1, (int(rng.integers(1, 60)), 2)), axis = 1).astype(np.int64)
    bounds = np.concatenate([bounds, [[0, n], [0, 0], [n, n]]]).astype(np.int64)
    for observed in (rng.random(n) < 0.3, np.zeros(n, bool), np.ones(n, bool)):
        P = np.concatenate([[0], np.cumsum(observed)])
        assert np.array_equal(_unobserved(observed, bounds, False), P[bounds[:, 1]] == P[bounds[:, 0]])
        assert np.array_equal(_unobserved(observed, bounds, True), (P[bounds[:, 0]] == 0) & (P[-1] == P[bounds[:, 1]]))


@pytest.mark.parametrize("kind", list(KINDS))
def test_every_step_carries_its_products_interval(kind, build_pc):
    """A step writing the layer's element row is its product: its interval is its output's. A step writing scratch
    is a fold of the product whose later step reads that row: both carry the same interval."""
    cc, _ = compiled(build_pc, kind)
    prog = cc.backend.program()
    for k, _, layers in prog.steps:
        if k != "prod":
            continue
        for stages, _, _ in layers:
            written, read = {}, {}                                          # scratch row -> interval
            for launches in stages:
                for launch in launches:
                    ivs = [prog.sum_ivs[i] for i in launch.iv.tolist()]
                    a, b = out_interval(launch, launch.rows)
                    for s, iv in enumerate(ivs):
                        if out_temp(launch):
                            written[int(launch.rows[s, 0])] = iv
                            assert iv[1] == int(b[s])                     # a fold ends where its product ends
                        else:
                            assert iv == (int(a[s]), int(b[s]))
                        for r in temp_reads(launch, launch.rows)[s].tolist():
                            if r >= 0:
                                read[r] = iv
            assert written == read


def flags(cc, observed, targets, valid, prior):
    """Per sum interval, from the definitions: (computed per sample, computed once) -- needed and not kept once;
    kept once, not yet held, and read: a child of a product computed per sample (the root for a marginal), or a
    child of one computed once that is not held either (so that it can be)."""
    prog = cc.backend.program()
    K = len(prog.sum_ivs)
    sample = [(targets is None or bool(targets[:a].any() or targets[b:].any())) and not bool(prior[k])
              for k, (a, b) in enumerate(prog.sum_ivs)]
    children = [set(prog.reg_iv_host[r] for r in prog.operands[k]) for k in range(K)]
    read = set().union(*(children[k] for k in range(K) if sample[k]))
    if targets is None:
        read.add(prog.reg_iv_host[prog.root_region])
    once, frontier = set(), {k for k in read if prior[k] and not valid[k]}
    while frontier:
        once |= frontier
        frontier = {c for k in frontier for c in children[k] if prior[c] and not valid[c]} - once
    return [(sample[k], k in once) for k in range(K)]


def rng_cases(n, seed):
    """(observed, targets or None, valid, generator) cases, as numpy."""
    for observed, targets, valid, g in cases(n, seed):
        yield observed.numpy(), None if targets is None else targets.numpy(), valid.numpy(), g


def cases(n, seed):
    g = torch.Generator().manual_seed(seed)
    for _ in range(4):
        observed = torch.rand(n, generator = g) < 0.4
        targets = (torch.rand(n, generator = g) < 0.3) & ~observed
        valid = torch.rand(n * n, generator = g) < 0.5
        yield observed, None, valid, g
        yield observed, targets, valid, g


def selected_steps(cut):
    """The steps of a launch a :class:`~pyjuice.constraints.inference.dfa_exact.kernels.prod.Cut` runs (host)."""
    return np.concatenate([s0 + (np.arange(s1 - s0) if sel is None else sel.tensor.cpu().numpy())
                           for s0, s1, _, sel, _ in cut.chunks])


@pytest.mark.parametrize("kind", list(KINDS))
def test_plans_cut_exactly_the_needed_steps(kind, build_pc):
    """Every launch, dense run and fused part of a plan holds exactly the steps and node blocks whose product's (or
    region's) values the query computes: the input-dependent needed ones per sample, the input-independent needed
    ones not yet kept once."""
    cc, n = compiled(build_pc, kind)
    prog = cc.backend.program()
    for observed, targets, valid, g in rng_cases(n, seed = 1):
        valid = valid[:len(prog.sum_ivs)]
        free = free_regions(prog, observed)
        prior = free & (torch.rand(free.size, generator = g) < 0.7).numpy()   # some of the free intervals kept once
        prior = free & prog.iv_inside[prior].any(axis = 0)                  # ... and every interval inside one
        want = flags(cc, observed, targets, valid, prior)
        plan = query_plan(prog, observed, targets, valid, prior)
        assert np.array_equal(plan.reg_prior.cpu().numpy().astype(bool), prior[prog.reg_iv_host])
        assert plan.todo.tolist() == [once for _, once in want]
        for (kind_, _, layers), (_, _, cut) in zip(prog.steps, plan.steps):
            if kind_ == "prod":
                for (stages, _, _), (once, sample, _, _) in zip(layers, cut):
                    for variant, side in ((sample, 0), (once, 1)):
                        got = sorted(tuple(r) for launches in variant for l, c in launches
                                     for r in l.rows[selected_steps(c)].tolist())
                        exp = sorted(tuple(r) for launches in stages for l in launches
                                     for r, i in zip(l.rows.tolist(), l.iv.tolist()) if want[i][side])
                        assert got == exp
            else:
                for (_, parts), (_, once, sample) in zip(layers, cut):
                    for variant, side in ((sample, 0), (once, 1)):
                        got = sorted((r, c0) for dense, _, _ in variant for r, c0, _, _ in dense)
                        exp = sorted((r, c0) for dense, _, _ in parts for (r, c0) in dense
                                     if want[prog.reg_iv_host[r]][side])
                        assert got == exp
                        got = sorted(int(x) for _, _, f in variant if f is not None
                                     for x in (f[0][0] if f[1] is None else f[0][0][f[1].tensor.long()]).tolist())
                        exp = sorted(int(x) for _, _, fused in parts if fused is not None
                                     for x, r in zip(fused[0].tolist(), fused[3].tolist())
                                     if want[prog.reg_iv_host[r]][side])
                        assert got == exp


def test_plans_are_cached(build_pc):
    cc, n = compiled(build_pc, "pd")
    prog = cc.backend.program()
    observed, valid = np.zeros(n, dtype = bool), np.zeros(len(prog.sum_ivs), dtype = bool)
    observed[:2] = True
    prior = free_regions(prog, observed)
    plan = query_plan(prog, observed, None, valid, prior)
    assert query_plan(prog, observed.copy(), None, valid.copy(), prior.copy()) is plan
    valid[:] = True
    assert query_plan(prog, observed, None, valid, prior) is not plan        # nothing left to compute once


def device_tensors(obj):
    """Every device tensor a query plan holds (its index lists' included), the Program's launches aside."""
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            yield obj
    elif isinstance(obj, IndexList):
        yield from device_tensors(obj.tensor)
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            yield from device_tensors(x)
    elif isinstance(obj, dict):
        for x in obj.values():
            yield from device_tensors(x)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, Launch):
        for f in dataclasses.fields(obj):
            yield from device_tensors(getattr(obj, f.name))
    elif isinstance(obj, (FlatPlan, FlatTopDown)):                          # what a pass reads of it, and its steps
        names = ("reg_prior", "input_reads", "top_down") if isinstance(obj, FlatPlan) else ("once_iv", "dead")
        for x in [getattr(obj, name) for name in names] + [obj.calls, obj.steps]:
            yield from device_tensors(x)
    elif isinstance(obj, (UpCalls, DownCalls)):
        for i in range(len(obj)):
            lists = obj.lists(i)
            assert [0 if t is None else t.data_ptr() for t in lists] == [0 if a < 0 else obj.base + 4 * a for a in obj.own[i].tolist()]     # (the addresses the launches get)
            yield from device_tensors(lists)


@pytest.mark.parametrize("kind", list(KINDS))
def test_plan_tensors_are_aligned(kind, build_pc):
    """Every device tensor of a plan (forward and top-down, index lists of partly run launches included) starts 16
    bytes into its buffer: Triton specializes pointer arguments on it, so a list at another offset would compile and
    run a slower variant of its kernel."""
    buf, starts = pack_aligned([np.arange(k) + 1 for k in (3, 0, 5, 1)], np.int64)
    assert (starts % 2 == 0).all() and all(np.array_equal(buf[s:s + k], np.arange(k) + 1)
                                           for s, k in zip(starts.tolist(), (3, 0, 5, 1)))
    cc, n = compiled(build_pc, kind)
    prog = cc.backend.program()
    data, missing = prefixes(n, [n // 2, 1, 0])
    g = torch.Generator().manual_seed(0)
    for _ in range(4):
        cc.conditional(data, missing, missing & (torch.rand(missing.shape, generator = g) < 0.5))
    tensors = [t for plan in prog.plans.values() for t in device_tensors(plan)]
    assert len(tensors) > 0 and all(t.data_ptr() % 16 == 0 for t in tensors)


def test_node_tiles():
    """A walk kernel's rows in node tiles: every selected row once, a tile's rows of one group, first, in order, at
    most NODE_TILE of them (a longer group goes on in the next tile); the height the most rows of a tile, as 1, 4 or
    NODE_TILE."""
    group = np.array([2, 0, 2, 1, 2, 0] + [3] * (NODE_TILE + 1))
    for sel, height, count in ((None, NODE_TILE, 5), (np.array([5, 0, 2, 3]), 4, 3), (np.array([4]), 1, 1)):
        tiles, h = node_tiles(group, sel)
        t = tiles.reshape(-1, NODE_TILE)
        assert h == height and len(t) == count
        assert sorted(t[t >= 0].tolist()) == (list(range(group.size)) if sel is None else sorted(sel.tolist()))
        for row in t:
            k = int((row >= 0).sum())
            assert 0 < k <= h and (row[k:] < 0).all() and len(set(group[row[:k]].tolist())) == 1
            assert (np.diff(row[:k]) > 0).all()


def walk_groups(la, rows):
    """What the rows of a walk kernel's node tile share: a top-down launch's children their interval (as their first
    parent's ends), number of parents and ``add``; a class weight launch's destinations their position and their
    steps' other boundaries, in order."""
    h = la.host
    ptr, par = h["ptr"], h["parents"]
    if hasattr(la, "children"):
        ends = (2, 5) if la.form == "input_block" else (3, 5)
        return [(tuple(par[ptr[c], list(ends)].tolist()), int(ptr[c + 1] - ptr[c]), int(h["children"][c, 2]))
                for c in rows]
    other = 5 if la.form == "input_block" else 3
    return [(int(h["dests"][d, 0]), tuple(par[ptr[d]:ptr[d + 1], other].tolist())) for d in rows]


def check_tiles(la, tiles, height):
    """The rows of node tiles (int32, as a launch or plan holds them), each tile's sharing :func:`walk_groups`."""
    t = tiles.reshape(-1, NODE_TILE)
    assert (t[:, height:] < 0).all() and (t[:, 0] >= 0).all()
    rows = []
    for row in t:
        row = row[row >= 0].tolist()
        assert len(set(walk_groups(la, row))) == 1
        rows += row
    assert len(rows) == len(set(rows))
    return set(rows)


@pytest.mark.parametrize("kind", list(KINDS))
def test_walk_launches_run_node_tiles(kind, build_pc):
    """The walk kernels' launches (``input @ block`` / ``block @ input`` top-down, class weights) hold every child
    (destination) once in node tiles of children walking the same entries; a scoring plan's lists of them are node
    tiles too, a child (destination) in at most one of a launch's (computed once or per sample)."""
    cc, n = compiled(build_pc, kind)
    prog, td = cc.backend.program(), cc.backend.top_down_program()
    walks = [la for kind_, _, layers in td.steps if kind_ == "prod" for _, stages, _, _ in layers
             for launches, _, _, cws in stages for la in list(launches) + list(cws)
             if la.form in ("input_block", "block_input")]
    assert walks
    for la in walks:
        rows = len(la.host["children"] if hasattr(la, "children") else la.host["dests"])
        assert check_tiles(la, la.tiles.cpu().numpy(), la.tile_height) == set(range(rows))
    data, missing = prefixes(n, [n // 2, 1, 0])
    g = torch.Generator().manual_seed(0)
    lists = 0
    for _ in range(4):
        cc.conditional(data, missing, missing & (torch.rand(missing.shape, generator = g) < 0.5))
    for plan in prog.plans.values():
        plan = getattr(plan, "top_down", plan)
        if not isinstance(plan, (TopDownPlan, FlatTopDown)):
            continue
        stages = [list(once) + list(sample) + [(la, item) for la, item, _ in cws]
                  for kind_, _, layers in plan.steps if kind_ == "prod"
                  for _, stages, _, _ in layers for once, sample, cws in stages]
        if isinstance(plan, FlatTopDown):                                   # (and the calls its pass launches)
            calls = [plan.calls.call(i) for i in range(len(plan.calls))]
            stages.append([call[3:5] for call in calls if call[0] in ("down", "weights")])
        for launches in stages:
            seen = {}
            for la, item in launches:
                if la.form not in ("input_block", "block_input") or item is None:
                    continue
                rows = check_tiles(la, item.tensor.cpu().numpy(), item.height)
                assert not rows & seen.get(id(la), set())
                seen[id(la)] = seen.get(id(la), set()) | rows
                lists += 1
    if kind in ("pd", "hand"):
        assert lists > 0


def compact(cc, block, a, b):
    """A reference block [N, B, W_a, W_b] as the library keeps it: [N, B, slots], the joined pairs in row-major order,
    a sequence end's columns summed."""
    if b == cc.n:
        block = torch.logsumexp(block, dim = -1, keepdim = True)
    pos = cc.backend.layout.reachability.positions(a, b)
    flat = block.flatten(2)
    return flat if pos is None else flat[:, :, torch.nonzero(pos.flatten() >= 0).flatten().to(flat.device)]


def prior_rows(cc, r):
    """Sum region r's rows in prior_mars, its slots."""
    first, end, slots = cc.backend.sum_regions[r]
    buf = cc.backend.state.prior_buffer()
    off, wid = buf["offset"][r], buf["width"][r]
    return buf["mars"][off:off + (end - first) * wid].view(end - first, wid)[:, :slots]


def assert_close(got, want):
    assert torch.equal(torch.isneginf(got), torch.isneginf(want))
    fin = torch.isfinite(want)
    assert ((got[fin] - want[fin]).abs() <= 1e-5 * want[fin].abs() + 1e-5).all(), (got - want).abs().max()


@pytest.mark.parametrize("kind", list(KINDS))
def test_input_independent_values_are_those_with_nothing_observed(kind, build_pc, reference):
    """After a marginal, the regions whose scope no sample observes are held once, in prior_mars: the reference's
    inside values with every token missing. Two batches: one decoding in lockstep (the regions after the longest
    prefix), one observing suffixes (the regions before them: a left-linear chain's are all prefixes)."""
    cc, n = compiled(build_pc, kind)
    prog = cc.backend.program()
    want = reference.inside(cc, torch.zeros(1, n, dtype = torch.long), torch.ones(1, n, dtype = torch.bool))
    decoding = prefixes(n, [n // 3, n // 2, n // 2])
    data, missing = prefixes(n, [n // 2, n // 3])
    seen = 0
    for data, missing in (decoding, (data, missing.flip(1))):            # prefixes observed, then suffixes
        with juice.fast_inference():                                        # kept: every free region once
            assert_close(cc.marginal(data, missing), reference.marginal(cc, data, missing))
        observed = (~missing).any(dim = 0)
        for ns, block in want.items():
            if not ns.is_sum():
                continue
            r = [first for first, _, _ in cc.backend.sum_regions].index(ns._output_ind_range[0])
            a, b = prog.sum_ivs[prog.reg_iv_host[r]]
            if not observed[a:b].any():
                assert_close(prior_rows(cc, r), compact(cc, block, a, b)[:, 0])
                seen += 1
    assert seen > 0


def planned_forward(cc, data, missing, targets):
    """The forward of a conditional's plan (its values only, nothing read off): returns the plan and buffers."""
    prog, dev = cc.backend.program(), cc.pc.params.device
    missing = missing.to(dev)
    observed = (~missing).any(dim = 0).cpu().numpy()
    valid, _ = cc.backend.state.prior_validity()
    plan = query_plan(prog, observed, None if targets is None else targets.numpy(), valid.numpy(),
                      free_regions(prog, observed))                         # every free region once
    x = torch.where(missing, 0, data.to(dev).long())
    obs_class = torch.where(missing, -1, cc.backend.token_classes.token_class[x]).contiguous()
    lv = liveness(prog, obs_class, data.size(0)) if observed.any() else None
    if lv is not None:
        lv.order(per_sample_intervals(prog, plan))
    bufs = cc.backend.state.buffers(data.size(0))
    with torch.no_grad():
        F.run_forward(cc.backend, bufs, plan, x, missing, obs_class, lv, "fp32")
    valid |= plan.todo
    return plan, bufs


def sample_rows(cc, bufs, r, B):
    first, end, slots = cc.backend.sum_regions[r]
    lay = bufs["layout"]
    off, wid = lay["sum_offsets"][r], lay["sum_widths"][r]
    return bufs["node_mars"][off:off + (end - first) * wid].view(end - first, wid)[:, :B * slots]


@pytest.mark.parametrize("kind", list(KINDS))
def test_a_planned_forward_computes_exactly_the_needed_values(kind, build_pc):
    """The inside values a conditional needs -- of the regions whose scope misses one of its targets -- are those the
    full forward of the same evidence computes; the others are not computed (their rows keep the NaN they were filled
    with)."""
    cc, n = compiled(build_pc, kind)
    prog = cc.backend.program()
    g = torch.Generator().manual_seed(2)
    B = 3
    data = torch.randint(0, V, (B, n), generator = g)
    missing = torch.rand(B, n, generator = g) < 0.6
    for t in range(n):
        targets = torch.zeros(n, dtype = torch.bool)
        targets[t] = True
        missing_t = missing | targets[None, :]                              # a target is missing
        planned_forward(cc, data, missing_t, None)                          # every value, as a marginal
        full = [sample_rows(cc, cc.backend.state.buffers(B), r, B).clone() for r in range(len(cc.backend.sum_regions))]
        bufs = cc.backend.state.buffers(B)
        bufs["node_mars"].fill_(float("nan"))
        planned_forward(cc, data, missing_t, targets)
        obs_t = (~missing_t).any(dim = 0)
        for r in range(len(cc.backend.sum_regions)):
            a, b = prog.sum_ivs[prog.reg_iv_host[r]]
            if not obs_t[a:b].any():                                        # input-independent: prior_mars
                continue
            got = sample_rows(cc, bufs, r, B)
            if a <= t < b:                                                  # not needed
                assert torch.isnan(got).all(), (kind, t, r)
            else:                                                           # the same evidence as the full forward's
                assert_close(got, full[r])


def count_once(monkeypatch):
    """Record, per marginal, whether its plan computes input-independent values."""
    seen = []

    def spy(*args, **kwargs):
        plan = query_plan(*args, **kwargs)
        seen.append(bool(plan.todo.any()))
        return plan

    monkeypatch.setattr(M, "query_plan", spy)
    return seen


def test_input_independent_values_are_kept_inside_fast_inference(build_pc, monkeypatch):
    cc, n = compiled(build_pc, "hmm")
    data, missing = prefixes(n, [0] * 7 + [2])                             # a batch mostly unobserved: kept once pays
    seen = count_once(monkeypatch)
    cold = [cc.marginal(data, missing) for _ in range(2)]
    assert seen == [True, True]                                             # outside: every query computes them
    with juice.fast_inference():
        kept = [cc.marginal(data, missing) for _ in range(2)]
    assert seen[2:] == [True, False]                                        # inside: the first query only
    assert torch.equal(kept[0], kept[1]) and torch.allclose(kept[0], cold[0], rtol = 1e-6, atol = 1e-6)
    cc.marginal(data, missing)
    assert seen[4:] == [True]                                               # the scope's exit dropped them


def test_input_independent_values_follow_parameter_updates(build_pc, reference):
    """An in-place parameter update between queries (outside fast_inference) is seen by the next query."""
    n = 5
    pc, other = build_pc("hand", n, V, seed = 0), build_pc("hand", n, V, seed = 1)
    cc = jc.compile(jc.DFA.contains([[1, 2]], V), pc)
    data, missing = prefixes(n, [0] * 7 + [2])
    before = cc.marginal(data, missing)
    with torch.no_grad():
        pc.params.copy_(other.params)
        for layer, src in zip(pc.input_layer_group, other.input_layer_group):
            layer.params.copy_(src.params)
    after = cc.marginal(data, missing)
    assert (after - before).abs().max() > 1e-2
    assert_close(after, reference.marginal(cc, data, missing))


def test_nothing_observed_reads_the_root_once(build_pc, reference):
    """With every token missing in every sample, every value is input-independent: the per-sample buffers are not
    written, and every sample reads the same root."""
    cc, n = compiled(build_pc, "pd")
    data, missing = prefixes(n, [0, 0, 0])
    bufs = cc.backend.state.buffers(3)
    bufs["node_mars"].fill_(float("nan"))
    got = cc.marginal(data, missing)
    assert_close(got, reference.marginal(cc, data, missing))
    lay = bufs["layout"]
    assert torch.isnan(bufs["node_mars"][lay["sum_offsets"][0]:]).all()


def test_kept_once_when_it_pays(build_pc):
    """Outside fast_inference, a free interval is kept once when its block costs less than the samples' live columns
    (and so is every interval inside one of those); inside, every free interval is."""
    cc, n = compiled(build_pc, "pd")
    prog = cc.backend.program()
    slots = prog.iv_slots
    a, b = prog.iv_bounds[:, 0], prog.iv_bounds[:, 1]
    for lengths in ([0], [0, 0, 0], [n // 2, n // 2], [n // 2] + [0] * 7, [1, 2, 3]):
        data, missing = prefixes(n, lengths)
        observed = (~missing).any(dim = 0).numpy()
        free = free_regions(prog, observed)
        assert np.array_equal(free, np.array([not observed[lo:hi].any() for lo, hi in prog.sum_ivs]))
        dev = cc.pc.params.device
        x = torch.where(missing, 0, data).to(dev)
        obs_class = torch.where(missing.to(dev), -1, cc.backend.token_classes.token_class[x]).contiguous()
        lv = liveness(prog, obs_class, len(lengths)) if observed.any() else None
        live = np.array(lv.num_live) if lv is not None else len(lengths) * slots
        worth = free & (live > slots)
        closed = free & np.array([bool((worth & (a <= a[k]) & (b >= b[k])).any()) for k in range(len(slots))])
        assert np.array_equal(prior_regions(prog, observed, len(lengths), False, lv), closed)
        assert np.array_equal(prior_regions(prog, observed, len(lengths), True, lv), free)
        if lengths == [0]:
            assert not closed.any()                                         # one sample, nothing observed: as before
        if lengths == [0, 0, 0]:
            assert closed.all()                                             # nothing observed, 3 samples: all once
        if lengths == [n // 2, n // 2]:                                      # two pinned prefixes: the intervals at
            assert not closed[torch.tensor([lo == n // 2 for lo, _ in prog.sum_ivs])].any()   # the pin do not pay

    # the rule itself, on live counts set by hand: a block kept once pays when the samples' live slots exceed it (not
    # equal it), and takes every interval inside it along, since its launch reads them for a batch of one
    nothing = np.zeros(n, dtype = bool)                                      # nothing observed: every interval free
    k = max(range(len(slots)), key = lambda m: (b[m] - a[m], -a[m]))        # a longest interval
    inside = (a >= a[k]) & (b <= b[k])
    assert inside.sum() > 1
    live = np.zeros(len(slots), dtype = np.int64)
    live[k] = slots[k]
    assert not prior_regions(prog, nothing, 2, False, types.SimpleNamespace(num_live = live.tolist())).any()
    live[k] += 1
    assert np.array_equal(prior_regions(prog, nothing, 2, False, types.SimpleNamespace(num_live = live.tolist())), inside)
    assert not prior_regions(prog, nothing, 1, False, None).any()           # one sample: never, and no counts read


@pytest.mark.parametrize("kind", ["pd", "hand", "hmm"])
def test_top_down_kept_once_when_it_pays(kind, build_pc):
    """The top-down values a query keeps once, over every interval the top-down pass writes (the folds' of a product of
    several children included): those with nothing observed outside the interval, when kept across queries; else those
    of the free sum intervals whose block costs less than the samples' live columns, and every interval HOLDING one of
    them (a value kept once reads its parents' for a batch of one); one sample: none."""
    cc, n = compiled(build_pc, kind)
    prog, td = cc.backend.program(), cc.backend.top_down_program()
    a, b = td.iv_bounds[:, 0], td.iv_bounds[:, 1]
    first_region = {}
    for r, k in enumerate(prog.reg_iv_host):
        first_region.setdefault(k, r)
    sums = np.array([td.reg_iv[first_region[k]] for k in range(len(prog.sum_ivs))])     # sum interval -> number
    slots = prog.iv_slots
    for lengths in ([0], [0, 0, 0], [n // 2, n // 2], [n // 2] + [0] * 7, [1, 2, 3]):
        data, missing = prefixes(n, lengths)
        observed = (~missing).any(dim = 0).numpy()
        free = top_down_free(td, observed)
        assert np.array_equal(free, np.array([not observed[:lo].any() and not observed[hi:].any() for lo, hi in
                                              td.iv_bounds]))
        dev = cc.pc.params.device
        x = torch.where(missing, 0, data).to(dev)
        obs_class = torch.where(missing.to(dev), -1, cc.backend.token_classes.token_class[x]).contiguous()
        lv = liveness(prog, obs_class, len(lengths)) if observed.any() else None
        live = np.array(lv.num_live) if lv is not None else len(lengths) * slots
        worth = np.zeros(len(a), dtype = bool)
        worth[sums] = free[sums] & (live > slots)
        closed = free & np.array([bool((worth & (a >= a[i]) & (b <= b[i])).any()) for i in range(len(a))])
        assert np.array_equal(top_down_prior(prog, td, observed, len(lengths), False, lv), closed)
        assert np.array_equal(top_down_prior(prog, td, observed, len(lengths), True, lv), free)
        if lengths == [0, 0, 0]:                                             # nothing observed, 3 samples: every
            assert closed[sums].all()                                       # sum interval once (a fold over inputs
                                                                            # alone holds none)
    # the rule on live counts set by hand: strict, and closed upward
    nothing = np.zeros(n, dtype = bool)
    k = min(range(len(slots)), key = lambda m: (prog.sum_ivs[m][1] - prog.sum_ivs[m][0], prog.sum_ivs[m][0]))
    holding = (a <= a[sums[k]]) & (b >= b[sums[k]])
    assert holding.sum() > 1
    live = np.zeros(len(slots), dtype = np.int64)
    live[k] = slots[k]
    counts = lambda: types.SimpleNamespace(num_live = live.tolist())
    assert not top_down_prior(prog, td, nothing, 2, False, counts()).any()
    live[k] += 1
    assert np.array_equal(top_down_prior(prog, td, nothing, 2, False, counts()), holding)
    assert not top_down_prior(prog, td, nothing, 1, False, None).any()     # one sample: never, and no counts read


@pytest.mark.parametrize("kind", ["pd", "hmm", "hand", "left_linear"])
def test_held_inside_values_are_not_computed(kind, build_pc, reference):
    """A forward told the buffers hold some per-sample inside values (a caching engine's decision) computes none of
    them and reads them where they are: after a forward of the same evidence, the second holds the nodes whose scope
    misses position 0 and computes the others (the root among them), written over with NaN in between."""
    cc, n = compiled(build_pc, kind)
    prog, dev = cc.backend.program(), cc.pc.params.device
    data, missing = prefixes(n, [n // 2, 1, 0])
    B = data.size(0)
    missing = missing.to(dev)
    observed = (~missing).any(dim = 0).cpu().numpy()
    x = torch.where(missing, 0, data.to(dev).long())
    obs_class = torch.where(missing, -1, cc.backend.token_classes.token_class[x]).contiguous()
    lv = liveness(prog, obs_class, B)
    nothing_once = np.zeros(len(prog.sum_ivs), dtype = bool)
    bufs = cc.backend.state.buffers(B)
    valid = np.zeros(len(prog.sum_ivs), dtype = bool)
    first = query_plan(prog, observed, None, valid, nothing_once)
    lv.order(per_sample_intervals(prog, first))
    with torch.no_grad():
        F.run_forward(cc.backend, bufs, first, x, missing, obs_class, lv, "fp32")
    held = np.array([prog.sum_ivs[k][0] > 0 for k in prog.reg_iv_host])
    for r in np.nonzero(~held)[0]:
        sample_rows(cc, bufs, r, B).fill_(float("nan"))
    plan = query_plan(prog, observed, None, valid, nothing_once, held = held)
    assert not plan.sample[np.asarray(prog.reg_iv_host)[held]].any()
    lv.order(per_sample_intervals(prog, plan))
    with torch.no_grad():
        F.run_forward(cc.backend, bufs, plan, x, missing, obs_class, lv, "fp32")
    r = prog.root_region
    root = sample_rows(cc, bufs, r, B)[prog.root_rows[0] - cc.backend.sum_regions[r][0]]
    assert_close(root[None, :], reference.marginal(cc, data, missing.cpu())[:, 0][None, :].float().to(dev))

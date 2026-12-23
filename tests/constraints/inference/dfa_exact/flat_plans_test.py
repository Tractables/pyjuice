"""Plans made in one go (``queries/backend/planners/flat.py``) are the ones ``planners/forward.py`` and ``planners/top_down.py`` make: what is computed, held and read, every call of
their passes in the same order, its numbers and its index lists, and the objects a launch site is given."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import pyjuice.constraints as jc

if not torch.cuda.is_available():
    pytest.skip("the dfa_exact backend runs on CUDA only", allow_module_level = True)

from pyjuice.constraints.inference.dfa_exact.queries import conditional as Q, marginal as M
from pyjuice.constraints.inference.dfa_exact.queries.backend import native, plans as P
from pyjuice.constraints.inference.dfa_exact.queries.backend.planners import flat, top_down

V = 12
KINDS = {"hmm": 6, "hmm_untied": 6, "hmm_block_sparse": 6, "left_linear": 6, "pd": 8, "pd_prod_dominated": 8, "pd_blockified": 8, "hand": 5, "hand_permuted": 5, "hand_unit": 4,
         "hand_left": 5, "hand_shared": 4}
FOLDED = {"hand", "hand_permuted", "hand_unit", "hand_left", "hand_shared"}         # (products of three children: scratch rows, planned by the planners)


def same(a, b, where):
    if a is None or b is None:
        assert a is None and b is None, where
        return
    a, b = (x.cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x) for x in (a, b))
    assert a.shape == b.shape and (a == b).all(), (where, a, b)


def item(x):
    return None if x is None else x.tensor


def same_calls(new, old, where):
    assert len(new) == len(old), (where, len(new), len(old))
    for name in ("step", "site", "numbers", "compact"):
        same(getattr(new, name), getattr(old, name), (where, name))
    assert bool(new.walks) == old.walks and not old.temps
    for i in range(len(old)):
        at = (where, i, old.call(i)[0])
        a, b = new.lists(i), old.lists(i)
        for j in range(native.OWN):
            x, y = a[j], b[j] if j < len(b) else None
            same(x, y, (at, "list", j))
            assert (0 if new.own[i, j] < 0 else new.base + 4 * int(new.own[i, j])) == (0 if x is None else x.data_ptr())       # (the address a launch gets)
            assert x is None or x.data_ptr() % 16 == 0
        x, y = new.call(i), old.call(i)
        assert x[:3] == y[:3] and len(x) == len(y), at
        if x[0] == "product":
            assert x[3] is y[3] and x[5] == y[5]
            c, d = x[4], y[4]
            assert c.count == d.count and len(c.chunks) == len(d.chunks) == 1 and [*c.chunks[0][:3], c.chunks[0][4]] == [*d.chunks[0][:3], d.chunks[0][4]], at
            same(item(c.chunks[0][3]), item(d.chunks[0][3]), at)
            assert (c.groups is None) == (d.groups is None) and list(c.groups or ()) == list(d.groups or ())
            for G in c.groups or ():
                assert c.groups[G][1] == d.groups[G][1]
                same(item(c.groups[G][0]), item(d.groups[G][0]), (at, G))
        elif x[0] == "dense":
            assert x[3:-1] == y[3:-1] and len(x[-1]) == len(y[-1]) and all(r[:2] == s[:2] for r, s in zip(x[-1], y[-1])), at
        elif x[0] == "fused" and len(x) == 6:                                    # upward: (part, list, count, where its slots are, intervals)
            assert x[3:5] == y[3:5] and x[5][0] is y[5][0] and x[5][2:4] == y[5][2:4], at
            same(item(x[5][1]), item(y[5][1]), at)
            same(x[5][4], y[5][4], at)
        elif x[0] == "fused":
            assert x[3:5] == y[3:5] and x[5] is y[5], at
            same(item(x[6]), item(y[6]), at)
        else:                                                                       # a top-down product's children, or class weights
            assert x[3] is y[3] and x[5:] == y[5:], at
            same(item(x[4]), item(y[4]), at)
            assert x[4] is None or x[4].height == y[4].height, at


#: what a query reads of a top-down plan
TOP_DOWN = ("root", "once", "todo", "sample", "per_sample", "once_iv", "prior", "dead", "dead_regions", "cw_fill", "input_reads")


def compare(prog, observed, targets, valid, prior, held, top_down):
    """Both plans of one query."""
    td_new = td_old = None
    if top_down is not None:
        args = (top_down["program"], targets, top_down["once"], top_down["valid"], top_down["held"], top_down.get("scoring", False))
        td_new, td_old = flat.plan_down(prog, *args), P.top_down_plan(prog, *args)
        for name in TOP_DOWN:
            same(getattr(td_new, name), getattr(td_old, name), ("top-down", name))
        same_calls(td_new.calls, native.top_down_calls(prog, td_old), "top-down")
        assert len(td_new.steps) == len(td_old.steps) and td_new.busy == td_old.busy
    new = flat.plan_up(prog, observed, targets, valid, prior, held, td_new)
    old = P._forward_plan(prog, observed, targets, valid, prior, held, td_old)
    old.sizes, old.part_slots = P.forward_sizes(prog, old.todo.numpy(), old.sample)
    for name in ("todo", "prior_read", "prior", "root_prior", "reg_prior", "sample", "input_reads", "input_positions", "part_slots"):
        same(getattr(new, name), getattr(old, name), name)
    same(new.sizes, old.sizes, "sizes")
    same_calls(new.calls, native.forward_calls(prog, old), "forward")
    assert new.busy == old.busy
    if top_down is not None:                                                    # (both in one go: the same two)
        both = flat.plan_both(prog, observed, targets, valid, prior, held, top_down)
        assert both[0].top_down is both[1]
        for a, b, names in ((both[0], new, ("todo", "prior_read", "prior", "root_prior", "reg_prior", "sample", "input_reads", "input_positions", "sizes", "part_slots")),
                            (both[1], td_new, TOP_DOWN)):
            for name in names:
                same(getattr(a, name), getattr(b, name), ("both", name))
            for name in ("step", "site", "numbers", "compact", "own", "what", "index", "walks"):
                same(getattr(a.calls, name), getattr(b.calls, name), ("both", "calls", name))


@pytest.mark.parametrize("kind", KINDS)
def test_plans_in_one_go_are_the_planners(kind, build_pc, by_the_passes, monkeypatch):
    """Every plan of sessions decoding left to right and in random orders, one position at a time or every missing one asked, marginals between, values kept once or not (a session's first
    calls compute them), batches of one and more."""
    n = KINDS[kind]
    cc = jc.compile(jc.DFA.contains([[1, 2], [5, 3], [7, 7, 9]], V) & ~jc.DFA.contains([[6, 6]], V), build_pc(kind, n, V))
    seen, real = [0], P.query_plan

    def both(prog, observed, targets, valid, prior, held = None, top_down = None):
        if flat.applies(prog, None if top_down is None else top_down["program"]):
            compare(prog, observed, targets, valid.copy(), prior, held, top_down)
            seen[0] += 1
        return real(prog, observed, targets, valid, prior, held = held, top_down = top_down)
    monkeypatch.setattr(Q, "query_plan", both)
    monkeypatch.setattr(M, "query_plan", both)
    g = torch.Generator().manual_seed(1)
    for B, order in ((3, torch.arange(n)), (1, torch.randperm(n, generator = g)), (4, torch.randperm(n, generator = g))):
        x = torch.randint(0, V, (B, n), generator = g)
        for scoped in (True, False):
            with cc.decoder() as decoder:
                miss = torch.ones(B, n, dtype = torch.bool)
                ask = decoder if scoped else cc
                for k, t in enumerate(order.tolist()):
                    ask.conditional(x, miss, targets = miss if k % 2 else torch.arange(n)[None].expand(B, n) == t)
                    if k % 3 == 1:
                        ask.marginal(x, miss)
                    miss[:max(B - k % 2, 1), t] = False
    assert flat.applies(cc.backend.program(), cc.backend.top_down_program()) == (kind not in FOLDED)
    assert kind in FOLDED or seen[0] > 30


@pytest.mark.parametrize("kind", [*KINDS, "hand_fold", "hand_dead", "walks", "walks_unit"])
def test_segments_decide_what_rows_do(kind, build_pc, monkeypatch):
    """The top-down planner goes by segments of the products' rows (:func:`~..planners.top_down._in_segments`): on random questions it decides what it does by the rows themselves,
    its work arrays used again from one question to the next."""
    n = {"hand_fold": 4, "hand_dead": 3, "walks": 6, "walks_unit": 6, **KINDS}[kind]
    cc = jc.compile(jc.DFA.contains([[1, 2], [5, 3]], V), build_pc(kind, n, V))
    prog, td = cc.backend.program(), cc.backend.top_down_program()
    td.shared.pop("flat", None)
    segments, _ = top_down._top_down_tables(prog, td)
    del td.shared["flat"]
    monkeypatch.setattr(top_down, "_in_segments", lambda a, n: None)
    rows, _ = top_down._top_down_tables(prog, td)
    del td.shared["flat"]                                                       # (kept with the circuit's tables, which others share)
    assert rows.elem_base[-1] == sum(end - first for first, end in td.elem_regions) and segments.elem_base[-1] <= rows.elem_base[-1]
    assert kind not in ("hmm", "hmm_untied", "pd", "pd_prod_dominated") or 4 * segments.elem_base[-1] <= rows.elem_base[-1] + 4 * n
    kept = [SimpleNamespace(shared = {}) for _ in range(2)]
    rng, refused = np.random.default_rng(0), 0
    for _ in range(300):
        positions = rng.random(n) < rng.choice([0.2, 0.6, 1.0])
        args = (rng.random(len(td.reg_iv)) < rng.choice([0.1, 0.5, 1.0]), positions, rng.random(td.iv_bounds.shape[0]) < rng.choice([0, 0.5]), bool(rng.random() < 0.7))
        out = []
        for t, own in zip((segments, rows), kept):
            work = top_down._mode_workspace(t, own)
            try:
                out.append([x.copy() for x in top_down._top_down_modes(*args, t.data, t.offsets, *work)])
                own.shared["mode_work"] = work
            except ValueError as e:                                             # (a fold's value read once and per sample: no such question is asked)
                out.append(str(e))
        if isinstance(out[1], str):
            assert out[0] == out[1]
            refused += 1
            continue
        assert len(out[0]) == len(out[1]) == 9
        for i, (a, b) in enumerate(zip(*out)):
            assert np.array_equal(a, b), (kind, i)
    assert refused < 250

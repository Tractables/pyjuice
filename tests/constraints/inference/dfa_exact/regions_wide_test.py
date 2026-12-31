"""
Any circuit's questions region by region under an automaton of many columns (``kernels/c/regions_wide.cuh``): the tests of ``regions_test`` and ``gated_regions_test``, whose automata are taken for such ones here; then automata that
are, of hundreds to thousands of states, against the same float64 sums.
"""

import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.queries import regions

from . import gated_regions_test as gated
from .conftest import opened
from .gated_regions_test import (Reference, gates_of, test_gates_far_apart, test_nodes_without_an_open_gate, test_products_that_are_no_numbers, test_sums_of_some_blocks, test_tied_sums, test_what_is_every_samples)              # noqa: F401
from .prefix_test import DEV, random_automaton, strings
from .regions_test import (CIRCUITS, around, ask, halves, pd, test_as_the_passes, test_evidence_that_changes_at_one_variable, test_exact_zeros, test_kinds_far_apart, test_many_columns, test_many_samples, test_parameters_that_change, test_random_questions, test_samples_alike,        # noqa: F401
                           test_what_is_made_again, test_what_the_passes_answer)
from .strong_check_test import Float64Reference
from .sweep_test import questions

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU")
OWN = {"test_automata_of_many_states", "test_many_latents_at_any_column",
       "test_in_every_order", "test_what_is_kept_of_a_sample", "test_which_automata", "test_an_automaton_of_many_states_as_the_passes", "test_a_session_that_begins_with_the_passes", "test_steps_that_no_cta_has_room_for", "test_where_the_passes_hold_the_memory"}


@pytest.fixture(autouse = True)
def of_many_columns(monkeypatch, request):
    """No automaton is one of few columns, where the test is another file's."""
    if request.node.originalname not in OWN:
        monkeypatch.setattr(regions, "COLUMNS", 0)


test_gated_random_questions = gated.test_random_questions


MANY = {"halves": lambda: halves(8, 8, 30, seed = 3), "intervals": lambda: pd(6, 8, 30, seed = 3, block_size = 4), "four": lambda: CIRCUITS["four"](3), "small": lambda: halves(5, 4, 30, seed = 3), "around": lambda: around(6, 8, 30, seed = 3)}


@pytest.mark.parametrize("circuit, S, dead", [("halves", 300, 0.0), ("intervals", 400, 0.5), ("around", 700, 0.6), ("four", 300, 0.3), ("small", 1200, 0.3)])
@pytest.mark.parametrize("gates", [None, "all samples'", "their own"])
def test_automata_of_many_states(circuit, S, dead, gates):
    """Hundreds of columns and more, most of them reached: regions that join some of them, levels of more steps than there are CTAs, samples at all columns and at a few of them side by side."""
    pc = MANY[circuit]() if gates is None else gated.gated(MANY[circuit], 4, 4)
    n, dfa = pc.num_vars, random_automaton(30, S, 14, 6, dead = dead)
    given = {} if gates is None else dict(sum_external_params = gates_of(pc, 2 if gates == "their own" else 1, 1))
    ref, cc = Reference(pc, dfa, n, given.get("sum_external_params")), jc.compile(dfa, pc)
    assert cc.backend.max_width > 256 and cc.backend.regions._wide
    with opened(cc, precision = "fp32", **given) as d:
        for x, missing, targets in questions(dfa, n, 2, 8, 4, others = gates != "their own"):
            ask(d, ref, x, missing, targets)
            assert not d._passes


@pytest.mark.parametrize("shut", [False, True])
def test_many_latents_at_any_column(shut, monkeypatch):
    """More latents than a CTA takes of a target's vectors, for samples that can be at more columns than are told one by one; and (``shut``) the first ones, all that one CTA takes, have nothing."""
    monkeypatch.setattr(regions, "COLUMNS", 0)
    pc, dfa = halves(4, 256, 30, block = 32), random_automaton(30, 150, 14, 2, dead = 0.2)
    if shut:
        with torch.no_grad():
            for ns in {ns.get_source_ns() for ns in pc.root_ns if ns.is_sum()}:
                w = pc.params[slice(*ns._param_range)].view(-1, ns.ch_block_size, ns.block_size)
                w[ns.edge_ids[1].to(w.device) % 8 < 4] = 0.0
    ref = Float64Reference(pc, dfa, 4)
    with jc.compile(dfa, pc).decoder(precision = "fp32") as d:
        for x, missing, targets in questions(dfa, 4, 3, 10, 2, others = False):
            ask(d, ref, x, missing, targets)
            ask(d, ref, x, torch.ones_like(missing), torch.ones_like(missing))
            assert not d._passes


@pytest.mark.parametrize("make", [lambda: halves(12, 16, 30), lambda: pd(8, 16, 30)])
def test_in_every_order(make):
    """Token by token from the left, from the right and in any order, one position asked for at a time: what is kept from the last question is what the next one needs."""
    pc = make()
    n, dfa = pc.num_vars, random_automaton(30, 500, 16, 3, dead = 0.6)
    ref, x = Float64Reference(pc, dfa, n), strings(dfa, 3, n, 1)
    with jc.compile(dfa, pc).decoder(precision = "fp32") as d:
        for order in (list(range(n)), list(range(n))[::-1], torch.randperm(n, generator = torch.Generator().manual_seed(1)).tolist()):
            missing = torch.ones(3, n, dtype = torch.bool)
            for p in order:
                ask(d, ref, x, missing, (torch.arange(n) == p)[None].expand(3, n))
                assert not d._passes
                missing[:, p] = False
            ask(d, ref, x, missing, None)


def test_what_is_kept_of_a_sample():
    """The values of the pairs of columns it can be at: a few in a session that decodes, whatever the automaton; of more than there was room for they go elsewhere, and what is there goes along where that takes a larger block."""
    pc, dfa, n = halves(8, 8, 30), random_automaton(30, 400, 16, 3, dead = 0.5), 8
    ref, cc, taken = Float64Reference(pc, dfa, n), jc.compile(dfa, pc), []
    x = strings(dfa, 8, n, 1)
    for B in (1, 8):
        with cc.decoder(precision = "fp32") as d:
            for p in range(n):
                ask(d, ref, x[:B], (torch.arange(n) >= p)[None].expand(B, n), (torch.arange(n) == p)[None].expand(B, n))
                assert not d._passes
            taken.append(d._sweep.sweep.units[0])
    assert (taken[1] - taken[0]) / 7 < 15 * 2 * 400                     # (as many rows as columns, of a unit each and some, inside 15 regions and beside them: at most)
    moved = left = False
    for seed in range(3):
        with cc.decoder(precision = "fp32") as d:
            last = (0, 0, 0)
            for q in questions(dfa, n, 5, 25, seed, change = 0.1, others = False):
                ask(d, ref, *q)
                now = d._sweep.sweep.units
                assert not d._passes and now[1] <= now[0] <= now[2]
                moved, left, last = moved or last[0] > 0 and now[2] > last[2], left or now[1] > 0, now
    assert moved and left


@pytest.mark.parametrize("precision", ["bf16", "fp32"])
def test_an_automaton_of_many_states_as_the_passes(precision, monkeypatch):
    """What the passes over the layers say, whichever answers."""
    pc, dfa = halves(12, 32, 200, block = 16), random_automaton(200, 400, 40, 3, dead = 0.9)
    cc, asked, out = jc.compile(dfa, pc), list(questions(dfa, 12, 2, 10, 5)), []
    assert cc.backend.max_width > 256
    for on in (True, False):
        monkeypatch.setattr(regions, "ENABLED", on)
        with cc.decoder(precision = precision) as d:
            out.append([d.marginal(x, m) if t is None else d.conditional(x, m, targets = t, return_log_marginal = True) for x, m, t in asked])
            assert d._passes != on
    for a, b in zip(*out):
        for u, v in zip(*[(w,) if torch.is_tensor(w) else w for w in (a, b)]):
            assert torch.equal(torch.isfinite(u), torch.isfinite(v))
            on = torch.isfinite(u)
            assert not on.any() or float((u[on] - v[on]).abs().max()) < (1e-4 if precision == "fp32" else 1.5e-2)


def test_which_automata(monkeypatch):
    """Those of more columns than the kernels number, or that join more pairs than they keep, are the passes'."""
    from pyjuice.constraints.inference.dfa_exact.queries import wide
    pc = halves(6, 8, 30)
    assert jc.compile(random_automaton(30, 400, 20, 1, dead = 0.0), pc).backend.regions._wide
    cc = jc.compile(random_automaton(30, 4000, 20, 1, dead = 0.0), pd(12, 8, 30))
    assert 3000 < cc.backend.max_width <= wide.COLUMNS and cc.backend.regions is None
    monkeypatch.setattr(wide, "COLUMNS", 300)
    assert jc.compile(random_automaton(30, 400, 20, 1, dead = 0.0), pc).backend.regions is None


def test_a_session_that_begins_with_the_passes(monkeypatch):
    """Where what stands inside the regions with nothing observed is too much, the passes answer until enough is observed that the rest is not; and the kernels do not look again at every question."""
    pc, dfa, n = halves(16, 16, 30), random_automaton(30, 300, 14, 6, dead = 0.3), 16
    ref, cc, x, by, work = Float64Reference(pc, dfa, n), jc.compile(dfa, pc), strings(dfa, 3, n, 1), [], []
    def session():
        by.clear()
        with cc.decoder(precision = "fp32") as d:
            for p in range(n):
                ask(d, ref, x, (torch.arange(n) >= p)[None].expand(3, n), (torch.arange(n) == p)[None].expand(3, n))
                by.append(d._passes)
                work.append(d._sweep.sweep.work)
            ask(d, ref, x, torch.zeros(3, n, dtype = torch.bool), None)
    session()
    assert not any(by)
    monkeypatch.setattr(regions, "LARGE_WIDE", work[0] / 2)
    session()
    assert by[0] and not by[-1] and by == sorted(by, reverse = True)     # (from some token on)
    begun = by.index(False)
    monkeypatch.setattr(regions, "LARGE_WIDE", 1)
    session()
    assert all(by) and begun > 1


@pytest.mark.parametrize("S, ours", [(300, True), (800, False)])
def test_steps_that_no_cta_has_room_for(S, ours):
    """Intervals of every length, whose rows have terms for every split and column between: where the longest of them would not fit in a CTA's shared memory the passes answer all that a session asks, from its first
    question on, not some of them in the middle of it."""
    pc, n = pd(8, 8, 30, seed = 3, block_size = 4), 8
    dfa = random_automaton(30, S, 14, 6, dead = 0.0)
    ref, cc = Float64Reference(pc, dfa, n), jc.compile(dfa, pc)
    assert cc.backend.max_width > 256 and (cc.backend.regions is not None) == ours
    with cc.decoder(precision = "fp32") as d:
        for x, missing, targets in questions(dfa, n, 2, 6, 7):
            ask(d, ref, x, missing, targets)
            assert d._passes == (not ours)


def test_where_the_passes_hold_the_memory(monkeypatch):
    """A session that the passes began and that finds no memory for the kernels' values goes on with the passes; and with the kernels, when there is some, from the next string on."""
    pc, dfa, n = halves(8, 128, 30, block = 32), random_automaton(30, 1200, 14, 6, dead = 0.3), 8
    cc, x, total = jc.compile(dfa, pc), strings(dfa, 2, n, 1), torch.cuda.get_device_properties(DEV).total_memory
    def decode(d):
        missing, out, by = torch.ones(2, n, dtype = torch.bool), [], []
        for p in range(n):
            out.append(d.conditional(x, missing, targets = [p]).clone())
            by.append(d._passes)
            missing[:, p] = False
        return out, by
    with cc.decoder(precision = "fp32") as d:
        monkeypatch.setattr(regions, "LARGE_WIDE", 1)
        decode(d)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        want, by = decode(d)
        assert all(by)
        monkeypatch.undo()
        d._sweep.masses = None                                           # (it reads the limit again)
        torch.cuda.empty_cache()
        try:                                                             # (what the passes need, and some)
            torch.cuda.set_per_process_memory_fraction((torch.cuda.max_memory_reserved() + (1 << 22)) / total)
            got, by = decode(d)
        finally:
            torch.cuda.set_per_process_memory_fraction(1.0)
        assert by[0]
        more, by = decode(d)
        assert not any(by)
    for a, b, c in zip(want, got, more):
        for y in (b, c):
            assert torch.equal(torch.isfinite(a), torch.isfinite(y)) and float((a.exp() - y.exp()).abs().max()) < 1e-4

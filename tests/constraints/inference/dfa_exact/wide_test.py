"""
Any question about a plain chain under an automaton of many columns (``kernels/c/wide.cuh``, :mod:`pyjuice.constraints.inference.dfa_exact.queries.wide`): the sweeps' own tests, whose automata are taken
for such ones here; then automata that are, of hundreds to thousands of states, against the same float64 sums.
"""
import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.queries import prefix

from .conftest import opened
from .gated_sweep_test import gated, gates_of
from .prefix_test import DEV, Plain, random_automaton, strings
from .sweep_test import (Truth, ask, questions, test_a_few_latents_have_it_all, test_a_part_far_behind, test_as_the_passes, test_candidates_of_an_automaton_that_tells_every_token, test_evidence_taken_back,  # noqa: F401
                         test_exact_zeros, test_improbable_evidence, test_longer_than_a_launch, test_many_columns, test_many_samples, test_random_questions, test_ways_far_apart, two_kinds, behind)


OWN = {"test_automata_of_many_states", "test_levels_with_nothing_observed", "test_in_every_order", "test_parameters_that_change", "test_what_the_passes_answer", "test_variables_alike_but_for_where_their_steps_begin", "test_what_is_kept_of_a_sample", "test_what_nobody_has_any_more"}


@pytest.fixture(autouse = True)
def of_many_columns(monkeypatch, request):
    """No automaton is one of few columns, where the test is one of the sweeps'."""
    if request.node.originalname not in OWN:
        monkeypatch.setattr(prefix, "by_columns", lambda *args: None)


@pytest.mark.parametrize("H, S, dead", [(16, 300, 0.0), (64, 700, 0.5), (16, 3000, 0.7), (300, 400, 0.6), (1024, 300, 0.8)])
def test_automata_of_many_states(H, S, dead):
    """Hundreds to thousands of columns, most of them reached: levels of more steps than there are CTAs, samples at all columns and at a few of them side by side."""
    chain = Plain([H] * 6, 60, seed = 5, block = 4)
    dfa = random_automaton(60, S, 24, 6, dead = dead)
    truth, cc = Truth(chain, dfa), jc.compile(dfa, chain.pc)
    assert cc.backend.prefixes.columns is None and cc.backend.prefixes.sweeps()
    g = torch.Generator().manual_seed(S)
    with cc.decoder(precision = "fp32") as d:
        for x, missing, targets in questions(dfa, chain.n, 2, 9, 4):
            ask(d, truth, x, missing, targets, few = torch.randint(0, 60, (x.size(0), 20), generator = g))
            assert not d._passes


@pytest.mark.parametrize("sizes, tied, S, dead", [([384] * 6, True, 120, 0.5), ([1024] * 5, True, 500, 0.7), ([300, 256, 1000, 64, 8, 520], False, 90, 0.4), ([512, 260, 256], False, 1500, 0.6),
                                                  ([384] * 70, True, 90, 0.3), ([8, 268, 12, 1024], False, 1000, 0.9), ([400, 396, 404, 388, 392], False, 12, 0.2)])
def test_levels_with_nothing_observed(sizes, tied, S, dead, monkeypatch):
    """Of a chain of many latents they are made by a kernel of their own (``pf_free_kernel``), once a session each: those below, and those above for a later variable than the first; of sums of any sizes, tied or not,
    under automata of as many states as a CTA has room for the token classes' masses of and of more."""
    monkeypatch.setattr(prefix, "by_columns", lambda *args: None)
    chain, dfa = Plain(sizes, 40, tied = tied, seed = 3), random_automaton(40, S, 16, 3, dead = dead)
    truth, cc, n = Truth(chain, dfa), jc.compile(dfa, chain.pc), chain.n
    x, some = strings(dfa, 2, n, 0), torch.ones(2, n, dtype = torch.bool)
    some[1, n // 2] = False
    for order in ([0, n - 1, n // 2], [n - 1, 0], [n // 2, n // 2 + 1, 0, n - 1]):
        with cc.decoder(precision = "fp32") as d:
            made = 0
            for t in order:
                ask(d, truth, x, torch.ones(2, n, dtype = torch.bool), (torch.arange(n) == t)[None].expand(2, n))
                made += sum(run[3] for run in d._sweep.sweep.launched if run[0] < 0)
                assert not d._passes
            assert n < 5 or made >= 2 * (n - 1) - 2                     # (a level alone is another kernel's)
            ask(d, truth, x, some, some.clone())
            assert not d._passes


@pytest.mark.parametrize("S", [700, 900])
def test_levels_of_more_columns_than_threads(S, monkeypatch):
    """... where a block of threads multiplies its tile with more columns at once than it has threads."""
    monkeypatch.setattr(prefix, "by_columns", lambda *args: None)
    chain, dfa = Plain([1024] * 8, 40, seed = 3), random_automaton(40, S, {700: 5, 900: 4}[S], 3, dead = 0.0)
    truth, x, missing = Truth(chain, dfa), torch.zeros(1, 8, dtype = torch.long), torch.ones(1, 8, dtype = torch.bool)
    with jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
        ask(d, truth, x, missing, torch.arange(8)[None] == 0)
        a, _, g, *_, outputs = d._sweep.sweep.launched[0]
        assert a < 0 and min(256 // (outputs // 8) * 8, (dfa.num_states - 100) // g) > 256
        ask(d, truth, x, missing, torch.arange(8)[None] == 7)
        assert not d._passes


@pytest.mark.parametrize("H, behind", [(384, slice(1, None, 2)), (384, slice(128, 256)), (1024, slice(1000, 1004)), (512, slice(0, 300))])
def test_levels_far_apart(H, behind):
    """... where some latents' values are far behind the others' (:func:`.sweep_test.two_kinds`): a sum that has lost some of its terms is made again in logs."""
    def second(N):
        out = torch.zeros(N, dtype = torch.bool, device = DEV)
        out[behind] = True
        return out
    two_kinds(Plain([H] * 5, 8, block = 8, tied = False, seed = 3, perturbation = 1.0), second, 6, 120.0)


@pytest.mark.parametrize("H", [64, 512])
def test_all_of_a_column_far_behind(H, monkeypatch):
    """... or all of a column's (:func:`.sweep_test.behind`)."""
    monkeypatch.setattr(prefix, "by_columns", lambda *args: None)
    behind(H, 7)


@pytest.mark.parametrize("zeros, far", [(0.7, False), (0.97, False), (0.9, True)])
def test_levels_with_exact_zeros(zeros, far):
    """... and where most parameters are 0."""
    test_exact_zeros([400] * 5, 16, zeros, far)


def test_in_every_order():
    """Token by token from the left, from the right and in any order, one position asked for at a time: what is kept from the last question is what the next one needs."""
    chain = Plain([32] * 8, 40, seed = 2, block = 8)
    dfa = random_automaton(40, 500, 16, 3, dead = 0.3)
    truth, n, x = Truth(chain, dfa), chain.n, strings(dfa, 3, chain.n, 1)
    with jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
        for order in (list(range(n)), list(range(n))[::-1], [3, 4, 0, 7, 5, 1, 6, 2]):
            missing = torch.ones(3, n, dtype = torch.bool)
            for p in order:
                ask(d, truth, x, missing, (torch.arange(n) == p)[None].expand(3, n))
                assert not d._passes
                missing[:, p] = False
            ask(d, truth, x, missing, None)


@pytest.mark.parametrize("H", [16, 72])
def test_what_is_kept_of_a_sample(H):
    """The values of the columns it can be at: few in a session that decodes, whatever the automaton. Made again of no more columns they go where they were; of more elsewhere, and what is there goes along
    where that takes a larger block."""
    chain, B = Plain([H] * 10, 40, seed = 2, block = 8), 3
    dfa = random_automaton(40, 500, 16, 3, dead = 0.3)
    truth, n, cc = Truth(chain, dfa), chain.n, jc.compile(dfa, chain.pc)
    x, row = strings(dfa, B, n, 1), (4 * H + 63) // 64                  # (units of 64 bytes)
    with cc.decoder(precision = "fp32") as d:
        for p in range(n):
            ask(d, truth, x, (torch.arange(n) >= p)[None].expand(B, n), (torch.arange(n) == p)[None].expand(B, n))
            taken, waste, _ = d._sweep.sweep.units
            assert not d._passes and waste == 0 and taken <= p * B * row
            assert d._sweep.sweep.free[0] > 0 == d._sweep.sweep.free[1]
        wide, below = cc.backend.layout.width.tolist(), d._sweep.sweep.free[0]
        ask(d, truth, x, torch.ones(B, n, dtype = torch.bool), (torch.arange(n) == 1)[None].expand(B, n))                                     # (what stands above with nothing observed: when it is asked for)
        assert d._sweep.sweep.free == [below, sum((H * w + 15) // 16 * 16 for w in wide[1:n])] and not d._passes
    moved, left = False, False
    for seed in range(3):
        with cc.decoder(precision = "fp32") as d:
            last = (0, 0, 0)
            for x, missing, targets in questions(dfa, n, B, 30, seed, change = 0.1, others = False):
                ask(d, truth, x, missing, targets)
                now = d._sweep.sweep.units
                assert not d._passes and now[1] <= now[0] <= now[2]
                moved, left, last = moved or last[0] > 0 and now[2] > last[2], left or now[1] > 0, now
    assert moved and left


def test_what_nobody_has_any_more(monkeypatch):
    """Evidence taken back a variable at a time, a column more for every level each time: what the values leave behind is let go of, all of it, when it is half of what was taken."""
    monkeypatch.setattr(prefix, "by_columns", lambda *args: None)
    n = 30                                                              # (a string's state: how many of its tokens are 1)
    delta = torch.stack([torch.arange(n + 1), (torch.arange(n + 1) + 1).clamp(max = n)], 1)
    dfa, chain = jc.DFA(2, torch.arange(2), delta, 0, list(range(0, n + 1, 3))), Plain([16] * n, 2, seed = 3, block = 8)
    truth, x, last, anew = Truth(chain, dfa), torch.randint(0, 2, (2, n), generator = torch.Generator().manual_seed(0)), 0, 0
    with jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
        for p in range(n - 1, -1, -1):
            ask(d, truth, x, (torch.arange(n) >= p)[None].expand(2, n), (torch.arange(n) == n - 1)[None].expand(2, n))
            taken, waste, there = d._sweep.sweep.units
            assert not d._passes and taken <= there
            anew, last = anew + (taken < last), taken
    assert anew


def test_parameters_that_change():
    """New parameters, and ``reset``: nothing made with the old ones is read."""
    chain = Plain([32] * 5, 40, seed = 2, block = 8)
    dfa = random_automaton(40, 400, 16, 3, dead = 0.3)
    x, cc = strings(dfa, 2, chain.n, 1), jc.compile(dfa, chain.pc)
    missing = torch.arange(chain.n)[None].expand(2, -1) != 2
    with cc.decoder(precision = "fp32") as d:
        for seed in range(3):
            g = torch.Generator(device = DEV).manual_seed(seed)
            with torch.no_grad():
                for p in [chain.pc.params] + [layer.params for layer in chain.pc.input_layer_group]:
                    p.mul_(torch.rand(p.shape, device = DEV, generator = g) + 0.1)
            d.reset()
            ask(d, Truth(chain, dfa), x, missing, missing.clone())
            assert not d._passes


def test_what_the_passes_answer(monkeypatch):
    """Questions of too many columns, too much memory or too much work are the passes'."""
    chain = Plain([16] * 6, 60, seed = 5)
    x = torch.randint(0, 60, (2, 6), generator = torch.Generator().manual_seed(0))
    missing = torch.arange(6)[None].expand(2, -1) != 3
    more = jc.compile(random_automaton(60, 5000, 24, 6, dead = 0.0), chain.pc)
    assert not more.backend.prefixes.sweeps()
    dfa = random_automaton(60, 400, 24, 6, dead = 0.0)
    truth, cc = Truth(chain, dfa), jc.compile(dfa, chain.pc)
    for cc1, options, large in ((more, {}, None), (cc, dict(memory_budget = 1 << 16), None), (cc, {}, 1.0), (cc, {}, None)):
        with monkeypatch.context() as m, opened(cc1, precision = "fp32", **options) as d:
            if large is not None:
                m.setattr(prefix, "WIDE_LARGE", large)
            if cc1 is cc:
                ask(d, truth, x, missing, missing.clone())
            else:
                d.conditional(x, missing, targets = missing)
            assert d._passes == (cc1 is more or bool(options) or large is not None)


@pytest.mark.parametrize("H, states, B, own", [(64, 400, 2, True), (256, 600, 3, True), (256, 600, 3, False), (512, 300, 2, True), (1024, 300, 1, True)])
def test_sums_weighed_before(H, states, B, own):
    """Under gates, where a question makes many rows with the parameters of large sums, these are weighed once, before its steps: every sample's that has gates of its own; for a token after a prefix, and of small sums, by the steps."""
    n = 6
    chain, dfa = gated([H] * n, 40, 8, 32, 32, tied = False, seed = 3), random_automaton(40, states, 30, 7, dead = 0.2)
    gates = gates_of(chain, B if own else 1, 5)
    truth, x, at = Truth(chain, dfa, gates), strings(dfa, B, n, 2), torch.arange(n)[None].expand(B, -1)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = gates) as d:
        ask(d, truth, x, at >= 0, at == 5)
        ask(d, truth, x, at != 5, at == 0)                               # (what stands below every variable's latents is the samples' own now, along five sums)
        assert not d._passes and d._sweep.sweep.sums_ahead == (-1 if H == 64 else 5 * (B if own else 1))
        for t in range(n):
            ask(d, truth, x, at >= t, at == t)
        assert not d._passes and d._sweep.sweep.sums_ahead == -1


def test_no_room_to_weigh_sums_before():
    """... unless there is no room for them: by the steps, where that takes less than twice as long, else by the passes."""
    n, H = 6, 512
    chain, dfa = gated([H] * n, 40, 8, 32, 32, tied = False, seed = 3), random_automaton(40, 300, 30, 7, dead = 0.2)
    gates = gates_of(chain, 2, 5)
    truth, x, at, how = Truth(chain, dfa, gates), strings(dfa, 2, n, 2), torch.arange(n)[None].expand(2, -1), set()
    cc = jc.compile(dfa, chain.pc)
    for budget in (1 << 30, *range(8 << 20, 48 << 20, 4 << 20)):
        with opened(cc, precision = "fp32", sum_external_params = gates, memory_budget = budget) as d:
            ask(d, truth, x, at >= 0, at == 5)
            first = d._passes
            ask(d, truth, x, at != 5, at == 0)
            how.add("passes" if d._passes else "steps" if d._sweep.sweep.sums_ahead < 0 else "before")
            assert first or not d._passes or budget < 1 << 30
    assert {"before", "passes"} <= how, how


@pytest.mark.parametrize("H", [16, 64])
def test_variables_alike_but_for_where_their_steps_begin(H, monkeypatch):
    """Two variables, one after the other, whose steps lead to the same columns by the same tokens in the same order, but from others: 0 -> 0, 1 and 1 -> 0, then 0 -> 0 and 1 -> 1, 0 (what is made of a variable's
    steps once is the next one's too, if these are the same)."""
    monkeypatch.setattr(prefix, "by_columns", lambda *args: None)
    S, a1, b1, a2, b2, a3, b3, end, dead = range(9)
    delta = torch.full((9, 3), dead)
    for state, *to in ((S, a1, b1, dead), (a1, a2, b2, dead), (b1, dead, dead, a2), (a2, a3, dead, dead), (b2, dead, b3, a3), (a3, end, end, dead), (b3, dead, end, end)):
        delta[state] = torch.tensor(to)
    dfa, chain = jc.DFA(3, torch.arange(3), delta, S, [end]), Plain([H] * 4, 3, seed = 3, block = 8)
    truth, x = Truth(chain, dfa), torch.cartesian_prod(*[torch.arange(3)] * 4)
    with jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
        for k in range(15, -1, -1):
            missing = torch.tensor([[bool(k >> t & 1) for t in range(4)]]).expand(len(x), 4)
            ask(d, truth, x, missing, None)
            if k:
                ask(d, truth, x, missing, missing.clone())
            assert not d._passes

"""
Decoding from left to right under an automaton of more columns than any sweeps take (``kernels/c/far.cuh``, :mod:`pyjuice.constraints.inference.dfa_exact.queries.far`): what stands below every level, made
by the automaton's states, and a session's walk on it from its first question on. The sweeps' own tests, whose automata are taken for such ones here and whose questions are made ones about the token after a
prefix; then automata that are, against the same float64 sums.
"""
import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.queries import automaton, far, prefix, wide

from . import sweep_test
from .prefix_test import DEV, Plain, random_automaton, strings
from .sweep_test import Truth, questions, test_a_few_latents_have_it_all, test_a_part_far_behind, test_exact_zeros, test_improbable_evidence, test_ways_far_apart

real = sweep_test.ask
SWEEPS = {"test_a_few_latents_have_it_all", "test_a_part_far_behind", "test_exact_zeros", "test_improbable_evidence", "test_ways_far_apart"}


def ask(d, truth, x, missing, targets, *args, **kwargs):
    """The question about the token after a prefix as long as there are observed tokens, or the prefix's own probability."""
    n = x.size(1)
    p = int((~missing[0]).sum())
    at = torch.arange(n)[None].expand(x.size(0), n)
    real(d, truth, x, at >= p, None if targets is None or p == n else at == p, *args, **kwargs)
    assert not d._passes and d._walk is not None and d._sweep is None


@pytest.fixture(autouse = True)
def of_more_columns_than_sweeps_take(monkeypatch, request):
    if request.node.originalname in SWEEPS:
        monkeypatch.setattr(sweep_test, "ask", ask)
    monkeypatch.setattr(prefix, "by_columns", lambda *args: None)
    monkeypatch.setattr(wide, "COLUMNS", 0)


def prefix_of(x, p, score = True):
    at = torch.arange(x.size(1))[None].expand_as(x)
    return x, at >= p, at == p if score else None


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("circuit", list(sweep_test.SWEEPS))
def test_random_chains(circuit, seed, monkeypatch):
    """Chains of any sizes and blocks, sessions of prefixes one after another, on and back, of other samples; the tokens scored without the passes' kernel, however often a table is read."""
    monkeypatch.setattr(prefix, "SCORE_MOST", -1)
    chain = sweep_test.SWEEPS[circuit](seed)
    dfa = random_automaton(chain.V, [5, 12, 30, 400][seed], [4, 9, 16, 30][seed], [17, 11, 12, 13][seed], dead = [0.3, 0.1, 0.4, 0.2][seed], initial = [0, 3, 0, 1][seed])
    truth, g, cc = Truth(chain, dfa), torch.Generator().manual_seed(seed), jc.compile(dfa, chain.pc)
    assert not cc.backend.prefixes.sweeps()
    with cc.decoder(precision = "fp32") as d:
        for k, (x, missing, targets) in enumerate(questions(dfa, chain.n, [1, 4, 7, 3][seed] if circuit != "many" else 1, 12, seed)):
            few = torch.randint(-1, chain.V + 3, [(11,), (x.size(0), 5), (x.size(0), chain.n, 37)][k % 3], generator = g, device = "cpu", dtype = torch.long if k % 2 else torch.int32)
            ask(d, truth, x, missing, targets, few = few.to(DEV) if k % 4 == 1 else few)


@pytest.mark.parametrize("sizes, tied, S, C, dead", [([16] * 6, True, 300, 24, 0.0), ([64] * 6, True, 900, 24, 0.7), ([300, 256, 1000, 64, 8, 520], False, 90, 16, 0.4), ([1024] * 4, True, 400, 60, 0.2),
                                                     ([8], True, 40, 9, 0.3), ([32] * 2, False, 1500, 9, 0.5), ([4] * 24, True, 33, 9, 0.6)])
def test_left_to_right(sizes, tied, S, C, dead):
    """From the first question on, and from later ones; the same prefix again, a shorter one, other strings, more of them, whole strings."""
    chain, dfa = Plain(sizes, 60, tied = tied, seed = 3), random_automaton(60, S, C, 3, dead = dead)
    truth, cc, n = Truth(chain, dfa), jc.compile(dfa, chain.pc), chain.n
    assert not cc.backend.prefixes.sweeps() and isinstance(cc.backend.prefixes.far(), far.Far)
    x, few = strings(dfa, 3, n, 0), torch.randint(0, 60, (3, 20), generator = torch.Generator().manual_seed(1))
    for order in (range(0, n + 1, max(n // 6, 1)), (n // 2, n // 2, 0, n, n - 1), (n, 0)):
        with cc.decoder(precision = "fp32") as d:
            for k, p in enumerate(order):
                y = x if k % 3 else x[torch.tensor([1, 0, 2, 2])]
                ask(d, truth, *prefix_of(y, p, p < n), **({} if p == n else dict(few = few[torch.tensor([1, 0, 2, 2])[: len(y)]])))
                ask(d, truth, *prefix_of(y, p, False))
            assert d._walk.below.sweep.cut[2] > 0 or n < 2


def test_more_columns_than_16_bits_number():
    """Three counters: 91,000 states, as many columns at a boundary past a few tokens; no table of the passes."""
    sizes, V, g = (101, 43, 21), 60, torch.Generator().manual_seed(2)
    a, b, c = torch.meshgrid(*(torch.arange(k) for k in sizes), indexing = "ij")
    number = lambda i, j, k: (i % sizes[0] * sizes[1] + j % sizes[1]) * sizes[2] + k % sizes[2]
    delta = torch.stack([number(a + i, b + j, c + k).flatten() for i, j, k in torch.randint(0, 100, (V, 3), generator = g).tolist()], 1)
    K = delta.size(0)
    dfa = jc.DFA(V, torch.arange(V), delta, 0, torch.arange(K) % 3 < 2)
    chain, B, n = Plain([8] * 6, V, seed = 4), 2, 6
    cc = jc.compile(dfa, chain.pc)
    layout = cc.backend.layout
    assert automaton.most_columns(layout) > 1 << 16
    # the truth by the boundaries' active states, float64: below[t][states, latents of t - 1]
    P = torch.log(next(iter(chain.pc.input_layer_group)).params.view(8, V).double())
    W = [torch.log(sweep_test.sum_weights(chain.pc, ns).double()) for ns in chain.sums]
    to, below = delta.to(DEV), [None] * n + [torch.where(torch.arange(K, device = DEV) % 3 < 2, 0.0, float("-inf")).double()[:, None].expand(K, 8)]
    for t in range(n - 1, 0, -1):
        here = torch.log(sum(torch.exp(below[t + 1][to[:, v]] + P[:, v]) for v in range(V)))                                              # [states, latents of t]
        below[t] = torch.logsumexp(here[:, None] + W[t][None], 2)
    x, given = torch.randint(0, V, (B, n), generator = torch.Generator().manual_seed(0)), W[0].expand(B, 8).clone()
    states = torch.zeros(B, dtype = torch.long, device = DEV)
    with cc.decoder(precision = "fp32") as d:
        for p in range(n):
            want = torch.stack([torch.logsumexp(given + P[:, v] + below[p + 1][to[states, v]], 1) for v in range(V)], 1)
            rows, logz = d.conditional(*prefix_of(x, p)[:2], targets = prefix_of(x, p)[2], return_log_marginal = True)
            total = torch.logsumexp(want, 1)
            sweep_test.close(logz, total, 2e-5)
            sweep_test.close(rows, want - total[:, None], 2e-5)
            assert not d._passes
            given = given + P[:, x[:, p].to(DEV)].t()
            states = to[states, x[:, p].to(DEV)]
            if p + 1 < n:
                given = torch.logsumexp(given[:, None] + W[p + 1][None].transpose(1, 2), 2)
    assert "_program" not in cc.backend.__dict__ or cc.backend.__dict__["_program"] is None


def test_by_state():
    """The states in the order of the columns, their steps, and which are there at a boundary, against the layout's."""
    for seed in range(6):
        dfa = random_automaton(40, [3, 40, 70, 300, 33, 64][seed], 12, seed, dead = 0.5)
        chain = Plain([8] * 5, 40)
        layout = jc.compile(dfa, chain.pc).backend.layout
        if not layout.satisfiable:
            continue
        moves = automaton.live_moves(layout)
        first, kinds, to, place, states = (a.numpy() for a in moves)
        ptr, nxt, number, begin, members, _ = automaton.sets_of(first, kinds, to)
        steps, after, sets, marks, there = far.by_state(layout.order, place, layout.width.numpy(), ptr, nxt, number)
        S, at = layout.order.size, 0
        assert steps[-1] == after.size == nxt.size and sorted(layout.order.tolist()) == list(range(S))
        for t in range(layout.n + 1):
            here = [k for k in range(S) if marks[t, k // 32, 0] >> (k % 32) & 1]
            assert [layout.order[k] for k in here] == states[t][states[t] < S].tolist()
            assert all(marks[t, k // 32, 1] + bin(marks[t, k // 32, 0] & ((1 << k % 32) - 1)).count("1") == q for q, k in enumerate(here))
            if t < layout.n:
                assert there[at:at + len(here)].tolist() == here
                at += len(here)
        for k in range(S):
            s = layout.order[k]
            assert sorted((layout.order[a], b) for a, b in zip(after[steps[k]:steps[k + 1]].tolist(), sets[steps[k]:steps[k + 1]].tolist())) == sorted(zip(nxt[ptr[s]:ptr[s + 1]].tolist(), number[ptr[s]:ptr[s + 1]].tolist()))


def test_what_it_keeps(monkeypatch):
    """A row for every column and no more; made once a session, and again of more levels when a question comes to a shorter prefix; of other parameters anew; too much for the session's budget, or a question that is not
    about a prefix: the passes'."""
    chain, dfa = Plain([32] * 7, 40, seed = 2), random_automaton(40, 200, 16, 3, dead = 0.3)
    truth, cc, x = Truth(chain, dfa), jc.compile(dfa, chain.pc), strings(dfa, 2, 7, 1)
    width, made = cc.backend.layout.width.tolist(), []
    of = prefix.Below.of
    monkeypatch.setattr(prefix.Below, "of", lambda self, p: made.append(None if (kept := of(self, p)) is None else kept[0].numel()) or kept)
    with cc.decoder(precision = "fp32") as d:
        for p in (4, 5, 6, 2, 3, 0, 1):
            ask(d, truth, *prefix_of(x, p))
    rows = [32 * sum(width[max(p, 1):7]) for p in (4, 4, 4, 2, 2, 0, 0)]
    assert all(rows[k] <= made[k] <= rows[k] + 32 + 16 + 16 * 7 for k in range(7)), (rows, made)
    with cc.decoder(precision = "fp32", memory_budget = 4 * rows[-1] // 2) as d:
        real(d, truth, *prefix_of(x, 0))
        assert d._passes and made[-1] is None
        real(d, truth, *prefix_of(x, 5))
        assert not d._passes
    with cc.decoder(precision = "fp32") as d:
        missing = torch.ones(2, 7, dtype = torch.bool)
        missing[:, 3] = False
        real(d, truth, x, missing, missing.clone())
        assert d._passes
        ask(d, truth, *prefix_of(x, 0))
    with cc.decoder(precision = "fp32") as d:
        ask(d, truth, *prefix_of(x, 0))
    with torch.no_grad():
        chain.pc.params.pow_(1.5)
    with cc.decoder(precision = "fp32") as d:
        ask(d, Truth(chain, dfa), *prefix_of(x, 0))

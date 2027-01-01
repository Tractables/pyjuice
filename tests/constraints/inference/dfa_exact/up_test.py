"""
What stands under every level of a chain over a sample's slots with nothing observed, where few states are told apart (``kernels/c/up.cuh``): made by two teams of warps in turns, in plain numbers where these keep their digits, else again
in logs; and the strings that are drawn on the way, one a sample. Against float64, and every string as often as it should come: any number of columns and of moves, levels without a variable, chains of more levels than the block has warps,
sums hundreds of bits apart, what an earlier question has left, samples with no string or with NaNs.
"""
import random

import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.kernels.c import get_chain_module

from .chain_test import DEV, INF, Chain, assert_conditionals, assert_marginals, random_automaton, some_slots, truth
from .conftest import opened
from .draws_slots_test import Exact, inputs, picker, satisfiable, small_chain
from .reached_test import rows_truth
from .sample_test import as_likely_as

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU")
KINDS = ["plain", "rank", "prior", "terms"]


@pytest.fixture(params = ["two teams", "tiles"])
def way(request):
    """By the kernel of few columns, or by the one for more."""
    mod = get_chain_module()
    was = mod.up_to(16 if request.param == "two teams" else 0)
    yield request.param
    mod.up_to(was)


@pytest.fixture(params = ["inside", "outside"])
def kept(request):
    """What the strings are drawn by, in the block's own memory or not."""
    mod = get_chain_module()
    was = mod.up_inside(request.param == "inside")
    yield request.param
    mod.up_inside(was)


def fan(Q, m, V):
    """Past the first token one of ``Q`` states, that stay apart -- each refuses the tokens of a class of its own -- and lead to ``m`` of them each, by the other classes; every string that meets none of these is accepted."""
    C = Q + m
    assert C <= V
    q, c = torch.meshgrid(torch.arange(Q), torch.arange(C), indexing = "ij")
    delta = torch.full((Q + 2, C), Q + 1)
    delta[0, :] = 1 + torch.arange(C) % Q
    delta[1:Q + 1] = torch.where(c == q, Q + 1, 1 + (q + c % m) % Q)
    return jc.DFA(V, torch.arange(V) % C, delta, 0, list(range(1, Q + 1)))


def every_question(d, chain, dfa, given, ids, V, B):
    """The marginal, then every position's conditional after any tokens in front of it, from the last one to the first: each needs a few levels more than the one before; then those of all positions at once."""
    n, one = chain.n, torch.arange(chain.n)
    x = d.sample().cpu() if B > 1 else d.sample().cpu().view(1, n)
    alive = (x >= 0).all(1)
    x = x.clamp(min = 0)
    for t in range(n - 1, -1, -1):
        missing, targets = (one >= t).expand(B, n), (one == t).expand(B, n)
        total, want = truth(chain, given, dfa, ids, x.to(DEV), missing.to(DEV), targets.to(DEV), V)
        rows, whole = d.conditional(x, missing, targets = targets, return_log_marginal = True)
        assert_conditionals(rows, want, total)
        assert_marginals(whole, total, n)
    missing = torch.ones(B, n, dtype = torch.bool)
    total, want = truth(chain, given, dfa, ids, x.to(DEV), missing.to(DEV), missing.to(DEV), V)
    assert_conditionals(d.conditional(x, missing), want, total.repeat_interleave(n))
    assert_marginals(d.marginal(x, missing), total, n)
    assert torch.equal(torch.isfinite(total).cpu(), alive)
    return total


SHAPES = [(1, 1), (2, 1), (2, 2), (3, 2), (5, 3), (7, 4), (8, 1), (8, 3), (9, 2), (9, 5), (12, 2), (16, 1), (16, 2), (6, 6), (10, 7)]


@pytest.mark.parametrize("Q,m", SHAPES)
def test_columns_and_moves(Q, m, way):
    """So many columns at every boundary, with so many moves each."""
    n, B, V = 4, 1 + Q % 3, 40
    chain = Chain([64, 32, 64, 64, 8][:n + 1], [True, True, False, True, True][:n + 1], V, [KINDS[(Q + k) % 4] for k in range(5)], [KINDS[1 + (m + k) % 3] for k in range(5)], seed = 16 * Q + m)
    dfa, given = fan(Q, m, V), chain.tensors(B, Q)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **inputs(given, None)) as d:
        every_question(d, chain, dfa, given, None, V, B)
        made = d._external.made
        assert made.columns == Q and made.rises == (way == "two teams")


@pytest.mark.parametrize("seed", range(36))
def test_any_chain(seed, way):
    """Latents of any size, levels with no variable, slots and tensors that are a sample's own or everyone's, automata of any kind."""
    pick = picker(300 + seed)
    n, B, own = pick([1, 2, 3, 6]), pick([1, 2, 4]), seed % 3
    reads = [True] * n
    for _ in range(pick([0, 0, 1, 3])):
        reads.insert(pick(range(len(reads))), False)
    L = len(reads)
    chain = Chain([pick([4, 8, 32, 64, 64]) for _ in range(L)], reads, pick([8, 20, 72]), [pick(KINDS) for _ in range(L)], [pick(KINDS[1:]) for _ in range(L)], seed = seed)
    V = chain.K + (6 if own else 0)
    dfa = random_automaton(V, pick([1, 4, 11, 16]), pick([2, 5, V]), seed, dead = pick([0.1, 0.4, 0.7]))
    ids, given = None if own == 0 else some_slots(chain, B if own == 2 else 1, V, seed), chain.tensors(B, seed)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **inputs(given, ids)) as d:
        every_question(d, chain, dfa, given, ids, V, B)


@pytest.mark.parametrize("gap", [40.0, 88.0, 130.0, 400.0])
@pytest.mark.parametrize("seed", range(6))
def test_sums_far_apart(seed, gap, way):
    """Columns, moves and latents that weigh hundreds of nats less than those beside them: every answer with the digits of its own size."""
    pick, n, V, B = picker(seed), 4, 16, 2
    chain = Chain([64, 16, 64, 32], [True] * n, V, ["prior", "terms", "rank", "prior"], ["terms"] * n, seed = seed)
    dfa, given, step = fan(pick([3, 5, 9]), pick([2, 3, 5]), V), chain.tensors(B, seed, scale = 0.8), torch.tensor([1.0, 0.31], device = DEV)
    g = torch.Generator().manual_seed(seed)
    for l, (up, table, _) in enumerate(chain.levels):
        A, D = given[table][2], given[table][3]                                                         # (the second term: a column a slot; some tokens, under some latents)
        A[:, :, 0], D[:, 0, :] = (torch.rand(A.size(1), generator = g) < 0.7).float().to(DEV), -gap * step[:, None] * torch.rand(D.size(2), generator = g).to(DEV)
        if up in given and (seed + l) % 2:
            first = -3 if up.parameterization.child_log_prior else -2
            A, D = given[up][first], given[up][first + 1]
            A[:, :, 0], D[:, 0, :] = torch.rand(A.size(1), generator = g).to(DEV), -gap * step[:, None] * (torch.rand(D.size(2), generator = g) < 0.5).float().to(DEV)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **inputs(given, None)) as d:
        every_question(d, chain, dfa, given, None, V, B)


def with_a_class_that_ends(dfa):
    """Four tokens more, of a class that no string has."""
    Q, C = dfa.delta.shape
    return jc.DFA(dfa.vocab_size + 4, torch.cat([dfa.token_class, torch.full((4,), C)]), torch.cat([dfa.delta, torch.full((Q, 1), Q - 1)], dim = 1), dfa.initial, dfa.accept.nonzero()[:, 0].tolist())


def through_what_weighs_little(chain, given, V, gaps, seed, spread = None, where = lambda level: True):
    """Half of every level's children weigh ``gaps`` [samples] nats less with any of the first ``V`` tokens than the others do, and all strings go through these, from the root on: every column's numbers are as large as the
    others', which no string reaches, and the sums that count are far under them. ``spread``: a child up to this part of it more, or less, and no node of any level leads to the others. ``where``: at which levels."""
    g, above = torch.Generator().manual_seed(seed), None
    of = lambda ns: -3 if ns.parameterization.child_log_prior else -2
    for level, (up, table, _) in enumerate(chain.levels):
        if not where(level):
            above = None
            continue
        H = table.num_nodes
        little = torch.arange(H) < H // 2 if seed % 3 == 0 else torch.arange(H) >= H // 2 if seed % 3 == 1 else torch.randperm(H, generator = g) < H // 2
        A, D = given[table][of(table)], given[table][of(table) + 1]
        A[:, :, 0], D[:, 0, :] = (little * (1 + (spread or 0.0) * (2 * torch.rand(H, generator = g) - 1))).to(DEV), 0.0
        D[:, 0, :V] = -gaps[:, None]
        A, D = given[up][of(up)], given[up][of(up) + 1]
        A[:, :, 0] = 1.0 if above is None or spread else above.float().to(DEV)
        D[:, 0, :] = -8 * gaps[:, None] * (~little).float().to(DEV)
        above = little


@pytest.mark.parametrize("gap", [60.0, 90.0, 130.0, 400.0])
@pytest.mark.parametrize("seed", range(6))
def test_sums_that_plain_numbers_lose(seed, gap, way):
    """What every answer comes from is 2^-87 to 2^-577 of the largest numbers beside it, level after level."""
    pick, n, V, B = picker(seed), 4, 16, 2
    chain = Chain([64, 16, 64, 32], [True] * n, V + 4, ["prior", "terms", "rank", "prior"], ["terms", "rank", "prior", "terms"], seed = seed, tied = False)
    dfa, given = with_a_class_that_ends(fan(pick([1, 3, 5, 9]), pick([2, 3, 5]), V)), chain.tensors(B, seed, scale = 0.8)
    through_what_weighs_little(chain, given, V, torch.tensor([1.0, 0.31], device = DEV) * gap, seed)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **inputs(given, None)) as d:
        total = every_question(d, chain, dfa, given, None, V + 4, B)
    assert total[0] < -0.9 * n * gap


@pytest.mark.parametrize("spread", [0.06, 0.002])
@pytest.mark.parametrize("seed", range(6))
def test_sums_that_lose_some_of_their_terms(seed, spread, way):
    """The children that all strings go through weigh around 2^-183 of the others, where a number times 2^56 is the last that fp32 has -- a little less in one sample, a little more in the next --, and next to alike or not: a sum may
    lose half of itself, and what is left of it looks as sound as any."""
    pick, n, V, B = picker(seed), 4, 16, 24
    chain = Chain([64, 16, 64, 32], [True] * n, V + 4, ["prior", "terms", "rank", "prior"], ["terms", "rank", "prior", "terms"], seed = seed, tied = False)
    dfa, given = with_a_class_that_ends(fan(pick([1, 3, 5, 9]), pick([2, 3, 5]), V)), chain.tensors(B, seed, scale = 0.1)
    through_what_weighs_little(chain, given, V, torch.linspace(118.0, 134.0, B, device = DEV), seed, spread = spread)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **inputs(given, None)) as d:
        every_question(d, chain, dfa, given, None, V + 4, B)


@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("spread", [0.06, 0.002])
@pytest.mark.parametrize("seed", range(3))
def test_one_level_that_loses_some_of_its_terms(seed, spread, level, way):
    """... at one level alone. The sums of the one before it are in no such straits, and would be taken as they are, whatever they were made of. (Many samples, a seventh of a nat from one to the next: few lose some and not all)"""
    pick, n, V, B = picker(seed), 4, 16, 96
    chain = Chain([64, 16, 64, 32], [True] * n, V + 4, ["prior", "terms", "rank", "prior"], ["terms", "rank", "prior", "terms"], seed = seed, tied = False)
    dfa, given = with_a_class_that_ends(fan(pick([1, 3, 5, 9]), pick([2, 3, 5]), V)), chain.tensors(B, seed, scale = 0.1)
    through_what_weighs_little(chain, given, V, torch.linspace(122.0, 136.0, B, device = DEV), seed, spread = spread, where = lambda l: l == level)
    x, missing = torch.zeros(B, n, dtype = torch.long, device = DEV), torch.ones(B, n, dtype = torch.bool, device = DEV)
    total, _ = truth(chain, given, dfa, None, x, missing, torch.zeros_like(missing), V + 4)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **inputs(given, None)) as d:
        assert_marginals(d.marginal(x, missing), total, n)


@pytest.mark.parametrize("gap", [40.0, 100.0, 300.0])
@pytest.mark.parametrize("seed", range(6))
def test_columns_far_apart(seed, gap, way):
    """Of the moves of a column some lead on by tokens that are likely, others by such as weigh up to ``gap`` nats less at every position from there: numbers of every size side by side, the largest first, last or between."""
    pick, V, B = picker(seed), 18, 2
    Q, C, n = pick([2, 3, 6, 9]), 9, 4
    g = torch.Generator().manual_seed(seed)
    chain = Chain([64, 16, 64, 32], [True] * n, V + 2, ["prior", "terms", "rank", "prior"], ["terms", "rank", "prior", "terms"], seed = seed, tied = False)
    # state 1 + q, from the start: after the first token only tokens of class q, or 0, which leads to the next one; the last class has no string
    q, c = torch.meshgrid(torch.arange(Q), torch.arange(C + 1), indexing = "ij")
    delta = torch.full((Q + 2, C + 1), Q + 1)
    delta[0, :C] = 1 + torch.randperm(C, generator = g) % Q
    delta[1:Q + 1] = torch.where(c == q, 1 + q, torch.where(c == (q + 1) % Q, 1 + (q + 1) % Q, torch.where(c == (q + 2) % Q, 1 + (q + 2) % Q, Q + 1)))
    dfa = jc.DFA(V + 2, torch.cat([torch.arange(V) % C, torch.tensor([C, C])]), delta, 0, list(range(1, Q + 1)))
    given, less = chain.tensors(B, seed, scale = 0.8), torch.zeros(V + 2)
    less[:V] = (torch.randperm(C, generator = g).float() / (C - 1))[torch.arange(V) % C]
    for _, table, _ in chain.levels:
        first = -3 if table.parameterization.child_log_prior else -2
        A, D = given[table][first], given[table][first + 1]
        A[:, :, 0], D[:, 0, :] = 1.0, -torch.tensor([1.0, 0.31], device = DEV)[:, None] * gap * less.to(DEV)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **inputs(given, None)) as d:
        every_question(d, chain, dfa, given, None, V + 2, B)


@pytest.mark.parametrize("n,bare", [(19, 0), (17, 6), (30, 3)])
def test_long_chains(n, bare, way):
    """More levels than the block has warps: the answers, and how often the strings have a token at a position."""
    pick, V, B = picker(n), 12, 3
    reads = [True] * n
    for _ in range(bare):
        reads.insert(pick(range(n)), False)
    L = len(reads)
    chain = Chain([pick([8, 16, 32]) for _ in range(L)], reads, V, [pick(KINDS) for _ in range(L)], [pick(KINDS[1:]) for _ in range(L)], seed = n)
    dfa, given = fan(*((4, 3) if n < 20 else (2, 2)), V), chain.tensors(B, n, scale = 1.0)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **inputs(given, None)) as d:
        every_question(d, chain, dfa, given, None, V, B)
    S, missing = 500, torch.ones(B, n, dtype = torch.bool, device = DEV)
    _, want = truth(chain, given, dfa, None, torch.zeros(B, n, dtype = torch.long, device = DEV), missing, missing, V)
    random.seed(n)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **inputs({ns: tuple(t.repeat_interleave(S, 0) for t in ts) for ns, ts in given.items()}, None)) as d:
        out = torch.stack([d.sample() for _ in range(24)], dim = 1).cpu().view(B, 24 * S, n)
        assert d._external.made.rises == (way == "two teams")
    for b in range(B):
        for t in range(n):
            as_likely_as(torch.bincount(out[b, :, t], minlength = V).double(), want.view(B, n, V)[b, t].exp().cpu())


# -------------------------------------------------------------------------------------------------
# Strings, one a sample
# -------------------------------------------------------------------------------------------------

def draw(cc, exact, given, ids, batch, S = 2500, calls = 8):
    """So many samples of each of ``batch``, alike, a string each, a few times."""
    many = lambda t: t.repeat_interleave(S, 0)
    of = {ns: tuple(many(t) for t in ts) for ns, ts in given.items()}
    with opened(cc, precision = "fp32", **inputs(of, None if ids is None else many(ids))) as d:
        out = torch.stack([d.sample() for _ in range(calls)], dim = 1).cpu()
        assert d._external.made.rises
    assert out.shape == (batch * S, calls, exact.n)
    exact.check(out.view(batch, S * calls, exact.n))


@pytest.mark.parametrize("Q,m", [(1, 1), (2, 1), (3, 2), (4, 3), (4, 4), (6, 5), (5, 5), (7, 5)])
def test_strings_by_columns_and_moves(Q, m, kept):
    """Each as often as it should come, whatever the number of moves that a column's are drawn from."""
    V, n, B = 12, 3, 2
    random.seed(16 * Q + m)
    chain = Chain([64, 8, 32, 64], [True, False, True, True], V, ["prior", "rank", "terms", "plain"], ["rank", "rank", "terms", "prior"], seed = Q + m)
    given, dfa = chain.tensors(B, m), fan(Q, m, V)
    draw(jc.compile(dfa, chain.pc), Exact(chain, dfa, V, given, None, B), given, None, B)


@pytest.mark.parametrize("seed", range(24))
def test_strings_of_any_chain(seed, kept):
    chain, B, own = small_chain(700 + seed), 2, seed % 2
    random.seed(seed)
    V = chain.K + 2 * own
    ids, given = some_slots(chain, B, V, seed) if own else None, chain.tensors(B, seed)
    cc, exact = satisfiable(lambda k: random_automaton(V, 2 + seed % 9, 2 + seed % 6, 100 * seed + k, dead = 0.2), chain, V, given, ids, B)
    if given:
        draw(cc, exact, given, ids, B)


@pytest.mark.parametrize("scale", [6.0, 12.0])
@pytest.mark.parametrize("seed", range(16))
def test_strings_far_apart(seed, scale):
    """Weights of hundreds of nats either way: what plain numbers do not hold is drawn in logs, a child or the move under it."""
    pick, V, n, B = picker(seed), 12, 3, 2
    random.seed(seed)
    chain = Chain([pick([8, 64]), pick([8, 64]), 16], [True] * n, V, ["rank", "prior", "terms"], ["terms", "rank", "prior"], seed = seed)
    given, dfa = chain.tensors(B, seed, scale = scale), fan(pick([2, 3, 4]), pick([2, 3, 5]), V)
    draw(jc.compile(dfa, chain.pc), Exact(chain, dfa, V, given, None, B), given, None, B, S = 1500, calls = 4)


@pytest.mark.parametrize("gap", [60.0, 130.0, 400.0])
@pytest.mark.parametrize("seed", range(6))
def test_strings_by_what_plain_numbers_lose(seed, gap, kept):
    """Every string goes through latents that weigh next to nothing beside the others."""
    pick, V, n, B = picker(seed), 8, 3, 2
    random.seed(seed)
    chain = Chain([pick([8, 64]), pick([8, 64]), 16], [True] * n, V + 4, ["rank", "prior", "terms"], ["terms", "rank", "prior"], seed = seed, tied = False)
    given, dfa = chain.tensors(B, seed, scale = 1.0), with_a_class_that_ends(fan(pick([1, 2, 4]), pick([2, 3, 4]), V))
    through_what_weighs_little(chain, given, V, torch.tensor([1.0, 0.5], device = DEV) * gap, seed)
    draw(jc.compile(dfa, chain.pc), Exact(chain, dfa, V + 4, given, None, B), given, None, B, S = 1500, calls = 4)


def test_samples_without_a_string_or_with_nans():
    """Beside others: nothing drawn, and the same of their neighbours."""
    chain, V, n, B = Chain([8, 64, 8], [True] * 3, 12, ["rank"] * 3, ["prior"] * 3, seed = 4), 20, 3, 5
    dfa = jc.DFA(V, (torch.arange(V) >= 10).long(), torch.tensor([[0, 1], [2, 1], [2, 2]]), 0, [0, 1])  # (small tokens, then large ones)
    given, ids, missing = chain.tensors(B, 4), some_slots(chain, B, V, 4, none = 0.0), torch.ones(B, n, dtype = torch.bool)
    ids[2, 2, :] = torch.cat([torch.arange(10), torch.tensor([-1, -1])])                                # (row 2: none but small ones at the end)
    texts, x = [[3], [12], [12], [12, 3], [3]], torch.zeros(B, n, dtype = torch.long, device = DEV)
    total, _ = rows_truth(chain, given, dfa, [dfa.run(t) for t in texts], ids, x, missing.to(DEV), missing.to(DEV), V)
    assert torch.isfinite(total).tolist() == [True, True, False, False, True]
    for ts in given.values():
        ts[0][4] = float("nan")
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **inputs(given, ids)) as d:
        for k in range(20):
            if k % 5 == 0:                                                                              # (what nobody has written holds numbers, not what fresh memory does)
                d.reset()
                left = [torch.ones(1 << b, device = DEV) for b in range(10, 24)]
                del left
            y = d.sample(history = texts)
            assert d._external.made.rises
            assert (y[:2] >= 0).all() and (y[2:] == -1).all() and all(dfa.accepts(texts[b] + y[b].tolist()) for b in range(2))
        got = d.marginal(history = texts).view(-1)
        assert_marginals(got[:4], total[:4], n)
        assert torch.isnan(got[4])


def test_strings_leave_what_questions_need(way):
    """A string, then the questions of the same text, and the other way round; many strings a row between."""
    chain, B, V, n = Chain([64, 16, 64, 64], [True] * 4, 24, ["prior"] * 4, ["rank"] * 4, seed = 8), 3, 24, 4
    dfa, given, missing = fan(5, 2, V), chain.tensors(B, 8), torch.ones(B, n, dtype = torch.bool)
    x = torch.zeros(B, n, dtype = torch.long)
    total, want = truth(chain, given, dfa, None, x.to(DEV), missing.to(DEV), missing.to(DEV), V)
    def ask(d):
        return d.marginal(x, missing).clone(), d.conditional(x, missing).clone()

    def drawn(d, seed, many):
        random.seed(seed)
        out = d.sample(num_samples = None) if many is None else d.sample(x, missing, num_samples = many)
        assert all(dfa.accepts(row) for row in out.view(-1, n).tolist())
        return out
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **inputs(given, None)) as d, opened(jc.compile(dfa, chain.pc), precision = "fp32", **inputs(given, None)) as other:
        first = ask(d)
        assert_marginals(first[0], total, n)
        assert_conditionals(first[1], want, total.repeat_interleave(n))
        several, one = drawn(other, 7, 40), drawn(other, 8, None)                                        # (the other session draws before it is asked anything)
        for step in range(3):
            for got in (ask(d), ask(other)):                                                            # (the same bits, whatever came before; and the same strings of a seed)
                assert all(torch.equal(a, b) for a, b in zip(first, got))
            assert torch.equal(drawn(d, 8, None), one) and torch.equal(drawn(d, 7, 40), several) and torch.equal(drawn(d, 8, None), one)

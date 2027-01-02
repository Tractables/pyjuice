"""
A question of few samples in one launch (``kernels/c/question.cuh``): blocks of some sorts, which wait for one another -- what stands under the levels, what the observed tokens weigh, the walk along them, the scores of the targets' slots. Every answer
against sums over latents and states in float64, whatever is observed and asked for, however the blocks are laid out; and bit for bit that of the same kernels one after another, whose arithmetic it is, over hundreds of questions: a
block that did not wait for what it reads would say something else now and then. The walk's two teams, whose sums are made again in logs where a level's lie too far apart (``chain_test.py``, here by the kernels apart too).
"""
import random

import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.kernels.c import get_chain_module

from . import chain_test, up_test
from .chain_test import DEV, Chain, random_automaton, random_chain, some_slots
from .conftest import opened
from .emit_test import a_chain
from .reached_test import compare
from .slots_test import told

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU")
MANY = 1 << 30


def at_most(blocks):
    """Launches of a whole question have no more blocks than this (0: its kernels come apart)."""
    class of:
        def __enter__(self):
            self.was = get_chain_module().question_to(blocks)

        def __exit__(self, *exc):
            get_chain_module().question_to(self.was)
    return of()


def picker(seed):
    g = torch.Generator().manual_seed(seed)
    return lambda xs: xs[int(torch.randint(len(xs), (), generator = g))]


@pytest.mark.parametrize("most", [0, 12, MANY], ids = ["apart", "few blocks", "a tile a block"])
@pytest.mark.parametrize("seed", range(24))
def test_questions_of_all_kinds(seed, most):
    """Prefixes of any length, a row's its own, everything or nothing observed, holes; one target of a row or many, of every token or of some."""
    g, pick = torch.Generator().manual_seed(seed), picker(300 + seed)
    chain, B, own = random_chain(seed), pick([1, 2, 3, 5, 7, 12]), seed % 3
    V = chain.K + (5 if own else 0)
    dfa = random_automaton(V, pick([2, 6, 20]), pick([3, 9, 40]), seed, dead = 0.25)
    ids, given, one = None if own == 0 else some_slots(chain, B if own == 2 else 1, V, seed), chain.tensors(B, seed), torch.arange(chain.n)
    with at_most(most), opened(jc.compile(dfa, chain.pc), precision = "fp32", **told(given, ids)) as d:
        used = set()
        for k in range(4):
            x = d.sample(torch.zeros(B, chain.n, dtype = torch.long), torch.ones(B, chain.n, dtype = torch.bool)).cpu()
            x = torch.where((x < 0) | (torch.rand(B, chain.n, generator = g) < 0.1), torch.randint(0, V, (B, chain.n), generator = g), x)                                  # (tokens that strings have, mostly)
            missing = [one >= torch.randint(0, chain.n + 1, (B, 1), generator = g), torch.rand(B, chain.n, generator = g) < 0.5, torch.ones(B, chain.n, dtype = torch.bool), torch.zeros(B, chain.n, dtype = torch.bool)][k]
            targets = missing & (missing.int().cumsum(1) == 1) if k == 0 else missing & (torch.rand(B, chain.n, generator = g) < 0.7)
            compare(d, chain, dfa, given, ids, x.to(DEV), missing.to(DEV), targets.to(DEV), V, [dfa.initial] * B, g)
            used.add(d._external.made.blocks)
            if targets.any():                                           # (told on the host: the log marginals of a row's every target)
                rows, whole = d.conditional(x, missing, targets = targets, return_log_marginal = True)
                assert whole.shape == rows.shape[:1] and torch.allclose(whole, d.marginal(x, missing)[:, 0][targets.nonzero()[:, 0]], rtol = 1e-5, atol = 1e-5)
    assert used == {0} if most == 0 else max(used) <= most
    assert most != MANY or d.cc.backend.chain.kernels is None or max(used) > 0 or not dfa.accept.any()


@pytest.mark.parametrize("most", [0, 40, MANY], ids = ["apart", "few blocks", "a tile a block"])
@pytest.mark.parametrize("H, n, K, B, S", [(64, 15, 1024, 6, 4), (32, 20, 500, 5, 9), (64, 3, 132, 40, 3), (16, 11, 64, 9, 2), (8, 3, 1024, 90, 3), (16, 36, 64, 9, 3), (16, 5, 200, 7, 40)])
def test_targets_by_the_factors(H, n, K, B, S, most):
    """Of a batch that keeps no slot's weights: the next token after any prefix, a row's its own or none at all, has the bits that it has of a session that keeps them all -- which a question with something observed behind its target has made --; so do
    the marginals of any prefix, whose tokens the walk weighs itself, or others beside it or before. With the first terms at hand, or after a question that they were gone with."""
    chain, V, one, g = a_chain(H, n, K, [(4, 16), (8, None)], True, H + n), K + 40, torch.arange(n), torch.Generator().manual_seed(n)
    dfa = random_automaton(V, S, 30, n, dead = 0.02)
    cc, keeps = jc.compile(dfa, chain.pc), jc.compile(dfa, chain.pc)
    ids, given = some_slots(chain, B, V, n, none = 0.02), chain.tensors(B, n)
    x = torch.stack([torch.stack([row[row >= 0][torch.randint(int((row >= 0).sum()), (), generator = g)] for row in of]) for of in ids.cpu()]); x[0, n - 1] = V - 1
    hole = (one >= 1).expand(B, n).clone(); hole[:, n - 1] = False
    with at_most(0), opened(keeps, precision = "fp32", **told(given, ids)) as kept, at_most(most):
        kept.conditional(x, hole, targets = [1])
        assert kept._external.holds_all
        for first in ("a token", "a marginal"):
            with opened(cc, precision = "fp32", **told(given, ids)) as d:
                if first == "a marginal":
                    d.marginal(x, (one >= 1).expand(B, n))
                for k in range(2 * n + 2):
                    ends = torch.full((B, 1), k % (n + 1)) if k < n else torch.randint(0, n + 1, (B, 1), generator = g)
                    missing = one >= ends; asked = (missing & (one == ends)) & ((torch.rand(B, 1, generator = g) < 0.8) | (k < n))
                    def answers(d):
                        yield d.marginal(x, missing)
                        if asked.any():
                            yield from d.conditional(x, missing, targets = asked, candidates = ids, return_log_marginal = True)
                            yield d.conditional(x, missing, targets = asked)
                    for i, (a, b) in enumerate(zip(answers(d), answers(kept))):
                        assert torch.equal(a.nan_to_num(nan = 7.0), b.nan_to_num(nan = 7.0)), (first, k, i)
                assert not d._external.holds_all


@pytest.mark.parametrize("most", [0, MANY], ids = ["apart", "together"])
@pytest.mark.parametrize("seed", range(6))
def test_every_token_after_a_prefix(seed, most):
    """Along strings, forth and back: each question goes on from where the last one's walk ended, or from the root."""
    chain, B, V = random_chain(50 + seed), [1, 4][seed % 2], 0
    V = chain.K + 3
    dfa, ids, given = random_automaton(V, 5, 12, seed, dead = 0.15), some_slots(chain, B, V, seed), chain.tensors(B, seed)
    random.seed(seed)
    with at_most(most), opened(jc.compile(dfa, chain.pc), precision = "fp32", **told(given, ids)) as d:
        up_test.every_question(d, chain, dfa, given, ids, V, B)


def questions(cc, chain, V, B, seed, rounds):
    """What a session says to the same questions, whoever answers them: a first one under new inputs, then the tokens after it, and some others."""
    g, out, n, blocks = torch.Generator().manual_seed(seed), [], chain.n, []
    one = torch.arange(n)
    with cc.decoder(precision = "fp32") as d:
        for k in range(rounds):
            ids, given = some_slots(chain, B, V, 10 * seed + k % 3, none = 0.02), chain.tensors(B, 10 * seed + k % 3)
            x = torch.stack([torch.stack([row[row >= 0][torch.randint(int((row >= 0).sum()), (), generator = g)] for row in of]) for of in ids.cpu()])
            t0 = int(torch.randint(0, n - 1, (), generator = g)) if k else n - 2                         # (at first as much as there can be to tell)
            out.append(d.conditional(x, (one >= t0).expand(B, n), targets = [t0], candidates = ids, return_log_marginal = True, **told(given, ids)))
            blocks.append(d._external.made.blocks)
            for t in range(t0 + 1, min(t0 + 4, n)):
                out.append((d.conditional(x, (one >= t).expand(B, n), targets = [t], candidates = ids),))
                blocks.append(d._external.made.blocks)
            missing = torch.rand(B, n, generator = g) < 0.5
            out += [(d.marginal(x, missing),), (d.marginal(x),), (d.conditional(x, missing),) if missing.any() else (d.marginal(),)]
    return [x.clone() for xs in out for x in xs], blocks


@pytest.mark.parametrize("H, n, K, B, S", [(64, 15, 1024, 1, 4), (64, 15, 1024, 4, 9), (64, 4, 300, 9, 4), (32, 6, 132, 2, 9), (16, 40, 64, 3, 3), (64, 12, 200, 14, 4), (64, 5, 1024, 11, 3), (8, 3, 64, 60, 3)])
def test_bit_for_bit_as_the_kernels_apart(H, n, K, B, S):
    """Over hundreds of questions, and as tight as they come: of automata that the backward pass is among the blocks for, or not; with more to tell than a launch's arguments have room for; with no more blocks than there is room for,
    or so many that the backward pass comes before."""
    chain, V = a_chain(H, n, K, [(4, 16), (8, None)], True, H + n), K + 40
    cc, rounds = jc.compile(random_automaton(V, S, 30, n, dead = 0.02), chain.pc), 12 if H * n < 900 else 8
    with at_most(0):
        want, none = questions(cc, chain, V, B, 1, rounds)
    for most in (MANY, 20 * B, MANY):
        with at_most(most):
            got, blocks = questions(cc, chain, V, B, 1, rounds)
        for k, (a, b) in enumerate(zip(got, want)):
            assert torch.equal(a.nan_to_num(nan = 7.0), b.nan_to_num(nan = 7.0)), (most, k)
        assert most != MANY or min(blocks) > 0
    assert set(none) == {0}


def test_turns_that_begin_anew_and_streams():
    """The words that blocks wait for are of a turn, one a launch, of a stream: past the last one they are 0 again, and on another stream others."""
    chain, V, B, n = a_chain(32, 5, 128, [(4, None)], False, 3), 140, 2, 5
    cc, ids, given = jc.compile(random_automaton(V, 6, 20, 3, dead = 0.1), chain.pc), some_slots(chain, 2, 140, 3), chain.tensors(2, 3)
    x, one, kernels = ids[:, :, 3].clamp(min = 0).cpu(), torch.arange(5), cc.backend.chain.kernels
    with cc.decoder(precision = "fp32") as d:
        ask = lambda t: d.conditional(x, (one >= t).expand(B, n), targets = [t], candidates = ids).clone()
        first = d.conditional(x, (one >= 0).expand(B, n), targets = [0], candidates = ids, **told(given, ids)).clone()
        want = [first, *(ask(t) for t in range(1, n))]
        assert d._external.made.blocks > 0
        kernels.launches = (1 << 31) - 3
        for k in range(4):
            for t in range(n):
                assert torch.equal(ask(t), want[t]), (k, t)
        assert 0 < kernels.launches < 30
        other = torch.cuda.Stream(DEV)
        for k in range(6):
            torch.cuda.synchronize()
            with torch.cuda.stream(other if k % 2 else torch.cuda.current_stream(DEV)):
                for t in range(n):
                    assert torch.equal(ask(t), want[t]), (k, t)
                torch.cuda.synchronize()
            assert k == 0 or kernels.launches == n                      # (the first ones are on the stream of those before)


@pytest.mark.parametrize("which", ["where sums lie far apart", "latents hard to reach", "parameters that are next to nothing"])
def test_far_apart_by_the_kernels_apart(which):
    """``chain_test.py`` has these of the one launch."""
    with at_most(0):
        if which == "where sums lie far apart":
            for gap in (40.0, 130.0, 400.0):
                for where in ("emission", "transition", "both"):
                    chain_test.test_sums_that_lie_far_apart(gap, where)
        else:
            for gap in (40.0, 130.0, 400.0) if which == "latents hard to reach" else ("parameters",):
                chain_test.test_latents_hard_to_reach(gap)


@pytest.mark.parametrize("most", [0, MANY], ids = ["apart", "together"])
@pytest.mark.parametrize("seed", range(4))
def test_levels_without_a_variable(seed, most):
    """The walk passes them, and targets lie behind some: of the first, and of the last."""
    reads = [[False, True, False, False, True], [True, False, True, False, True], [False, False, True, True], [True, False, False, False, True, True]][seed]
    L, B = len(reads), 3
    chain = Chain([8, 16, 4, 32, 8, 64][:L], reads, 8, ["prior", "rank", "terms", "prior", "plain", "rank"][:L], ["terms"] * L, seed = seed)
    V, g, one = 11, torch.Generator().manual_seed(seed), torch.arange(chain.n)
    dfa, ids, given = random_automaton(V, 4, 6, seed, dead = 0.1), some_slots(chain, B, V, seed), chain.tensors(B, seed)
    with at_most(most), opened(jc.compile(dfa, chain.pc), precision = "fp32", **told(given, ids)) as d:
        for t in range(chain.n + 1):
            x = torch.randint(0, V, (B, chain.n), generator = g)
            missing = (one >= t).expand(B, -1)
            compare(d, chain, dfa, given, ids, x.to(DEV), missing.to(DEV), missing.to(DEV), V, [dfa.initial] * B, g)

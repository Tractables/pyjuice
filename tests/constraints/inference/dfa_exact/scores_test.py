"""
Where the kernels of a session's questions read their tokens' probabilities (:class:`pyjuice.constraints.inference.dfa_exact.queries.prefix.Tokens`):
straight from the parameters, or from a copy by token. Both against float64 sums, over chains and trees, vocabularies that fill no block, latents of
which some lie hundreds of bits behind, tokens that cannot come and candidates; and when a copy is made.
"""

import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.queries import prefix, wide

from .prefix_test import DEV, Plain, close, prefix_of, random_automaton, strings
from .regions_test import ask as ask_tree, halves
from .strong_check_test import Float64Reference
from .sweep_test import Truth, ask, questions

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU")


@pytest.fixture(autouse = True)
def by_these_kernels(monkeypatch):
    monkeypatch.setattr(prefix, "SCORE_MOST", 1 << 60)


def tables(cc):
    """The token tables that the open session of ``cc`` has made."""
    return cc.backend.state._token_tables or {}


def as_said(scored, cc):
    """Whether the open session of ``cc`` has made token tables just where its scores are read from one."""
    return bool(tables(cc)) == (scored == "a table")


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
@pytest.mark.parametrize("V, B", [(255, 1), (257, 3), (1001, 8), (2050, 21)])
def test_token_by_token(scored, V, B, precision, monkeypatch):
    monkeypatch.setattr(prefix, "TABLES", 0)
    monkeypatch.setattr(wide, "COLUMNS", 0)                                                                               # (the walks')
    monkeypatch.setattr(prefix.Chain, "far", lambda self: None)
    chain = Plain([8, 132, 12, 260], V, seed = V)
    dfa = random_automaton(V, 9, 7, V)
    x, cc = strings(dfa, B, chain.n, V), jc.compile(dfa, chain.pc)
    some = torch.randint(0, V, (B, chain.n, 77), generator = torch.Generator().manual_seed(V)).to(DEV)
    with cc.decoder(precision = precision) as d:
        for p in range(chain.n):
            total, want = chain.exact(dfa, x.to(DEV), p)
            rows, few = (d.conditional(x, prefix_of(p, B, chain.n), targets = [p], candidates = c) for c in (None, some))
            tol, size = 2e-5 if precision == "fp32" else 1e-2, total.abs()[:, None]
            close(rows, want, tol, size = size)
            close(few, want.gather(1, some[:, p]), tol, size = size)
            assert d._passes == (p == 0)                                                                                  # (the passes hold what stands below, and make a table for the first variable)
            assert len(tables(cc)) == (1 if scored == "straight" else p + 1)


@pytest.mark.parametrize("by", ["few", "many"])
@pytest.mark.parametrize("V, B", [(255, 1), (1001, 9), (2050, 3)])
def test_any_question_of_a_chain(scored, V, B, by, monkeypatch):
    monkeypatch.setattr(prefix, "NARROW", 256 if by == "few" else 0)
    chain, gen = Plain([8, 132, 12, 60, 12], V, tied = False, seed = V), torch.Generator().manual_seed(V)
    dfa = random_automaton(V, 9, 7, V)
    cc, truth = jc.compile(dfa, chain.pc), Truth(chain, dfa)
    with cc.decoder(precision = "fp32") as d:
        for x, missing, targets in questions(dfa, chain.n, B, 14, V):
            few = None if targets is None or float(torch.rand((), generator = gen)) < 0.5 else torch.randint(0, V, (x.size(0), chain.n, 40), generator = gen).to(DEV)
            ask(d, truth, x, missing, targets, few = few)
        assert as_said(scored, cc) and not d._passes


@pytest.mark.parametrize("B", [1, 9])
def test_any_question_of_a_tree(scored, B):
    V, n = 1001, 6
    pc, dfa = halves(n, 12, V, seed = 5), random_automaton(V, 7, 6, 5)
    cc = jc.compile(dfa, pc)
    ref = Float64Reference(pc, dfa, n)
    with cc.decoder(precision = "fp32") as d:
        for x, missing, targets in questions(dfa, n, B, 10, 5):
            ask_tree(d, ref, x, missing, targets)
        assert as_said(scored, cc) and not d._passes


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
@pytest.mark.parametrize("by", ["few", "many", "regions"])
def test_both_ways_in_one_question(by, precision, monkeypatch):
    """Variables some of which are read from tables and others straight from the parameters, of several numbers of latents, in one question: of all their tokens and of candidates."""
    for name, value in (("STRAIGHT", 16), ("OFTEN", 1), ("NARROW", 256 if by == "few" else 0)):
        monkeypatch.setattr(prefix, name, value)
    V, B = 333, 9
    dfa = random_automaton(V, 8, 6, 9)
    if by == "regions":
        n, pc = 5, halves(5, 0, V, seed = 3, sizes = lambda i, j: [8, 24, 12, 20][(i + j) % 4])
        ref, check = Float64Reference(pc, dfa, n), ask_tree
    else:
        chain = Plain([8, 24, 12, 20, 8], V, tied = False, seed = 3)
        n, pc, ref, check = 5, chain.pc, Truth(chain, dfa), ask
    x, few = strings(dfa, B, n, 3), torch.randint(0, V, (B, n, 40), generator = torch.Generator().manual_seed(3)).to(DEV)
    cc, missing = jc.compile(dfa, pc), torch.ones(B, n, dtype = torch.bool)
    missing[::2, 1] = missing[4:, 3] = False
    with cc.decoder(precision = precision) as d:
        for k in range(3):
            check(d, ref, x, missing, missing, tol = 2e-5 if precision == "fp32" else 1e-2, few = few if k else None)
            assert not d._passes and (0 < len(tables(cc)) < n if k else not tables(cc))


def test_when_a_table_is_made():
    """Of few latents never; of more at once where variables share it, and for a variable alone when it is asked for again and again."""
    V, n = 301, 4
    dfa = random_automaton(V, 6, 5, 3)
    x = strings(dfa, 2, n, 3)
    def session(H, tied, **options):
        cc = jc.compile(dfa, Plain([12] + [H] * (n - 1), V, tied = tied, seed = 3).pc)
        return cc, cc.decoder(**options)
    ask = lambda d, t: d.conditional(x, prefix_of(1, 2, n), targets = [t])
    cc, d = session(prefix.STRAIGHT, True)
    with d:
        for t in (1, 2, 3, 3, 3, 3, 3):
            ask(d, t)
        assert not tables(cc)
    cc, d = session(prefix.STRAIGHT + 4, True)
    with d:
        ask(d, 2)
        assert len(tables(cc)) == 1
        ask(d, 3)
        assert len(tables(cc)) == 1
    cc, d = session(prefix.STRAIGHT + 4, False)
    with d:
        for _ in range(prefix.OFTEN):
            first = ask(d, 2)
        ask(d, 3)
        assert not tables(cc)
        again = ask(d, 2)
        assert len(tables(cc)) == 1 and torch.equal(torch.isfinite(first), torch.isfinite(again))
        assert float((first - again)[torch.isfinite(first)].abs().max()) < 1e-2                                           # (the table: bf16)
    cc, d = session(prefix.STRAIGHT, True, bf16_token_table = True)
    with d:
        ask(d, 2)
        assert [t.dtype for t in tables(cc).values()] == [torch.bfloat16]                                                 # (asked for)

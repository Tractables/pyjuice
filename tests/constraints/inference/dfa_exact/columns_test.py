"""
Which columns of the automaton a sample can be at, as a session follows them from question to question (``Question::reach`` in ``kernels/c/sweep.cuh``, ``WideQuestion::find`` in ``wide.cuh``): evidence that changes in every
way between two questions -- tokens observed and taken back, wherever, other strings, impossible ones, other samples --, of chains and of other circuits, under few columns and under many, against exact sums; and against calls of
their own, which follow nothing.
"""
import random

import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.queries import prefix, regions

from .prefix_test import Plain, random_automaton, strings
from .regions_test import ask, halves, pd
from .strong_check_test import Float64Reference

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU")
ONE_OFF = "kernels"


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("kind", ["a chain", "a chain, many columns", "another circuit", "another circuit, many columns"])
def test_evidence_that_changes_in_every_way(kind, seed, monkeypatch):
    g = random.Random(f"{kind} {seed}")
    torch.manual_seed(g.randrange(1 << 30))
    chain, many = kind.startswith("a chain"), kind.endswith("many columns")
    monkeypatch.setattr(prefix, "NARROW", 0 if many else 256)
    monkeypatch.setattr(prefix, "LIGHT", 1 << 20)
    monkeypatch.setattr(regions, "COLUMNS", 0 if many else 256)
    n, V, S = g.choice([2, 5, 8, 12]) if chain else 8, g.choice([6, 30]), g.choice([3, 12, 60, 200])
    pc = Plain([8] * n, V, block = 8, seed = seed).pc if chain else halves(8, 8, V, block = 8, seed = seed) if g.random() < 0.6 else pd(8, 8, V, seed = seed)
    for _ in range(20):                                                 # (an automaton that some string of so many tokens satisfies)
        dfa = random_automaton(V, S, g.choice([2, 5, 14]) if V > 14 else 4, g.randrange(1 << 20), dead = g.choice([0.0, 0.2, 0.6]), initial = g.randrange(S))
        try:
            pool = strings(dfa, 40, n, seed)
            break
        except Exception:
            continue
    else:
        pytest.skip("no such automaton")
    cc, ref = jc.compile(dfa, pc), Float64Reference(pc, dfa, n)
    if (cc.backend.prefixes or cc.backend.regions) is None:
        pytest.skip("no kernels for it")
    others = lambda: pool[torch.randint(40, (g.choice([1, 2, 5, 9]),))].clone()
    x = others()
    missing = torch.rand(len(x), n) < g.random()
    by_kernels = 0
    with cc.decoder(precision = "fp32") as d:
        for _ in range(12):
            B, kind_of = len(x), g.random()
            if kind_of < 0.35:                                          # (a token more of every sample, or one fewer)
                for b in range(B):
                    missing[b, g.randrange(n)] = g.random() < 0.4
            elif kind_of < 0.5:                                         # (another string)
                x[g.randrange(B)] = pool[g.randrange(40)]
            elif kind_of < 0.6:                                         # (another token, which no string has there, often)
                x[g.randrange(B), g.randrange(n)] = g.randrange(V)
            elif kind_of < 0.7:                                         # (prefixes)
                missing = (torch.arange(n) >= g.randrange(n + 1)).expand(B, n).clone()
            elif kind_of < 0.8:
                missing = torch.rand(B, n) < g.random()
            elif kind_of < 0.87:
                x = others()
                missing = torch.rand(len(x), n) < g.random()
            targets = None
            if missing.any() and g.random() > 0.3:
                open, targets = missing.nonzero(), torch.zeros_like(missing)
                some = open[torch.randperm(len(open))[:g.choice([1, max(1, len(open) // 2), len(open)])]]
                targets[some[:, 0], some[:, 1]] = True
            for asked in (d, cc):
                ask(asked, ref, x, missing, targets)
            by_kernels += not d._passes
    assert by_kernels >= 6


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("many", [False, True])
@pytest.mark.parametrize("chain", [True, False])
def test_a_token_that_comes_back(chain, many, seed, monkeypatch):
    """Observed behind a variable, taken back, then observed again after another token before it: at the boundaries between them a sample can be at others than it was, though not at the last of these."""
    monkeypatch.setattr(prefix, "NARROW", 0 if many else 256)
    monkeypatch.setattr(prefix, "LIGHT", 1 << 20)
    monkeypatch.setattr(regions, "COLUMNS", 0 if many else 256)
    n, V = 8, 30
    pc, dfa = Plain([8] * n, V, block = 8, seed = seed).pc if chain else halves(n, 8, V, block = 8, seed = seed), random_automaton(V, [5, 9, 14, 20, 30, 50][seed], 14, seed, dead = 0.0)
    cc, ref, at = jc.compile(dfa, pc), Float64Reference(pc, dfa, n), torch.arange(n)
    x, y = strings(dfa, 16, n, seed), strings(dfa, 16, n, seed + 100)
    with cc.decoder(precision = "fp32") as d:
        for p, q in ((0, n - 1), (1, n - 2), (0, n // 2), (2, n - 1)):
            before = x.clone()
            before[:, q] = y[:, q]
            for tokens, seen in ((before, (p, q)), (y, (p,)), (y, (p, q))):
                missing = ~torch.isin(at, torch.tensor(seen))[None].expand(16, n)
                for t in (p + 1, q - 1):
                    ask(d, ref, tokens, missing, missing & (at == t))
            assert not d._passes

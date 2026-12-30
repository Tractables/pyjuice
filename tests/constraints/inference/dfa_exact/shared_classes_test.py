"""
What follows from an automaton's token classes alone is made once for the circuits of automata that have the same (:meth:`pyjuice.constraints.distributions.TokenClasses.of`): a text that goes on from another state, another length,
another circuit. Every circuit answers as one that shares nothing, whoever is asked in between; and nothing is kept for circuits that are gone, but for the newest classes.
"""
import gc
import weakref

import numpy as np
import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints import distributions
from pyjuice.constraints.language import dfa as language
from pyjuice.constraints.language.backend.dfa import _class_order

from .prefix_test import DEV, Plain, random_automaton, strings
from .regions_test import ask, halves
from .strong_check_test import Float64Reference
from .sweep_test import questions

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "the tables are a circuit's on a GPU")
ONE_OFF = "kernels"


def onward(dfa, state, accept = None):
    """The automaton from ``state`` on, as a caller makes it: of its tables."""
    return jc.DFA(dfa.vocab_size, dfa.token_class, dfa.delta, state, dfa.accept if accept is None else accept)


def shared(a, b):
    return a.backend.token_classes.stored_class is b.backend.token_classes.stored_class


@pytest.mark.parametrize("make", [lambda n: Plain([16] * n, 30, seed = 1).pc, lambda n: Plain([72] * n, 30, tied = False, seed = 1).pc, lambda n: halves(n, 16, 30, seed = 1)])
def test_circuits_that_share(make):
    """The same automaton again, from others of its states, with other ends, over strings of another length: each circuit's answers by turns, against exact sums."""
    dfa = random_automaton(30, 12, 9, 3, dead = 0.1)
    live = dfa.live_states()
    states = [q for q in range(dfa.num_states) if live[q]]
    autos = [(dfa, 6), (dfa, 6), (onward(dfa, states[-1]), 6), (onward(dfa, states[len(states) // 2], live), 6), (onward(dfa, dfa.initial, live), 8)]
    pcs = {n: make(n) for n in (6, 8)}
    ccs = [jc.compile(a, pcs[n]) for a, n in autos]
    assert all(shared(ccs[0], cc) for cc in ccs[1:])
    for cc in ccs:                                                      # (what each adds of its own automaton, before any of them is asked)
        assert (cc.backend.prefixes or cc.backend.regions).sweeps()
    refs = [Float64Reference(pcs[n], a, n) for a, n in autos]
    asked = []
    for (a, n), k in zip(autos, range(len(autos))):
        try:
            asked.append(list(questions(a, n, 3, 5, k)))
        except Exception:                                               # (no string of so many tokens)
            asked.append([])
    assert sum(map(bool, asked)) >= 3
    for q in range(5):
        for cc, ref, some in zip(ccs, refs, asked):
            if some:
                ask(cc, ref, *some[q])
    sessions = [cc.decoder(precision = "fp32") for cc, some in zip(ccs, asked) if some]
    for d in sessions:
        d.__enter__()
    for q in range(5):
        for d, ref, some in zip(sessions, [r for r, s in zip(refs, asked) if s], [s for s in asked if s]):
            ask(d, ref, *some[q])
    for d in sessions:
        d.__exit__(None, None, None)


def test_classes_that_are_others():
    """As many, but a token in another class: tables of their own; and so where another share of them is enumerated."""
    pc = Plain([16] * 6, 30, seed = 1).pc
    a = random_automaton(30, 12, 9, 3, dead = 0.1)
    tokens = a.token_class
    where = (torch.bincount(tokens) > 1).nonzero()[:, 0]
    t = int((tokens == where[-1]).nonzero()[-1])
    tokens[t] = (tokens[t] + 1) % a.num_classes
    b = jc.DFA(30, tokens, a.delta, a.initial, a.accept)
    assert b.num_classes == a.num_classes
    one, other = jc.compile(a, pc), jc.compile(b, pc)
    assert not shared(one, other) and shared(one, jc.compile(a, pc)) and shared(other, jc.compile(b, pc))
    for d, cc in ((a, one), (b, other)):
        for q in questions(d, 6, 3, 4, 1):
            ask(cc, Float64Reference(pc, d, 6), *q)


@pytest.mark.parametrize("V, at", [(5, 4), (1024, 1023), (5000, 0), (5000, 1024), (5000, 4999), (150000, 149999)])
def test_a_token_that_differs(V, at):
    """One of any, wherever it is."""
    a = np.random.default_rng(V).integers(0, 9, V)
    b = a.copy()
    assert distributions._same_classes(a.astype(np.int32), b) and not distributions._same_classes(a.astype(np.int32), b[:-1])
    b[at] += 1
    assert not distributions._same_classes(a.astype(np.int32), b)


def test_another_stream():
    """Tables that one CUDA stream fills are no other's, which does not wait for it."""
    pc, dfa = Plain([16] * 6, 30, seed = 1).pc, random_automaton(30, 12, 9, 3, dead = 0.1)
    one = jc.compile(dfa, pc)
    with torch.cuda.stream(torch.cuda.Stream(DEV)):
        other = jc.compile(dfa, pc)
        assert not shared(one, other) and shared(other, jc.compile(dfa, pc))
    assert shared(one, jc.compile(dfa, pc))


def test_what_is_kept():
    """The tables go with the last circuit that has them, once there are newer ones."""
    pc = Plain([16] * 6, 30, seed = 1).pc
    a, b = random_automaton(30, 12, 9, 3, dead = 0.1), random_automaton(30, 12, 8, 4, dead = 0.1)
    one, two = jc.compile(a, pc), jc.compile(a, pc)
    there = weakref.ref(one.backend.token_classes.stored_class)
    del one
    gc.collect()
    assert there() is not None                                          # (the other circuit's)
    del two
    gc.collect()
    assert there() is not None and shared(jc.compile(a, pc), jc.compile(a, pc))                                                 # (the newest)
    kept = jc.compile(b, pc)
    gc.collect()
    assert there() is None and kept is not None


def test_what_a_caller_changes_later():
    """An automaton's tables are its own, whatever is done to those it was made of, or that it gave out."""
    a = random_automaton(30, 12, 9, 3, dead = 0.1)
    tokens, delta = a.token_class, a.delta
    b = jc.DFA(30, tokens, delta, a.initial, a.accept)
    tokens.zero_(), delta.zero_()
    b.token_class.zero_(), b.delta.zero_()
    assert torch.equal(b.token_class, a.token_class) and torch.equal(b.delta, a.delta) and int(a.token_class.max()) > 0


@pytest.mark.parametrize("seed", range(12))
def test_the_constructor(seed):
    """What it makes of any tables: classes merged that lead alike, those without a token left out, numbered by their smallest token -- in one look where they are so already."""
    g = np.random.default_rng(seed)
    V, C, K = int(g.integers(1, 60)), int(g.integers(1, 12)), int(g.integers(1, 7))
    tokens, delta = g.integers(0, C, V), g.integers(0, K, (K, C))
    if seed % 3 == 0 and C > 1:
        delta[:, C - 1] = delta[:, 0]                                   # (two that lead alike)
    a = jc.DFA(V, tokens, delta, 0, [0])
    want = np.stack([delta[:, c] for c in tokens])
    assert np.array_equal(a.delta.numpy()[:, a.token_class.numpy()].T, want)
    firsts = [int((a.token_class == c).nonzero()[0, 0]) for c in range(a.num_classes)]
    assert firsts == sorted(firsts) and len({tuple(col) for col in a.delta.T.tolist()}) == a.num_classes
    assert _class_order(a.token_class.numpy(), a.num_classes) == 1
    again, slow = jc.DFA(V, a.token_class, a.delta, 0, [0]), language._compress_classes(a.token_class, a.delta)
    assert torch.equal(again.token_class, a.token_class) and torch.equal(again.delta, a.delta) and torch.equal(slow[0], a.token_class) and torch.equal(slow[1], a.delta)
    in_order = _class_order(tokens, C) == 1
    seen = list(dict.fromkeys(tokens.tolist()))
    assert in_order == (seen == list(range(C)))
    for bad in (-1, C):
        wrong = tokens.copy()
        wrong[V // 2] = bad
        with pytest.raises(ValueError, match = "token_class"):
            jc.DFA(V, wrong, delta, 0, [0])

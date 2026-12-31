"""
Questions that find no device memory, wherever in the middle of them: some other way answers, or the caller is told; and what is asked after it is answered as by a session that had room, of the
kernels' tables that were half made none is read. So where a session's first call has none.
"""
from contextlib import contextmanager, nullcontext

import pytest
import torch

import pyjuice as juice
import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.queries import prefix, regions, wide

from . import chain_test, gated_regions_test, gated_sweep_test
from .conftest import opened
from .prefix_test import DEV, Plain, random_automaton, strings
from .regions_test import around, halves, pd

ONE_OFF = "kernels"
FULL, LEAST = torch.cuda.OutOfMemoryError, 512


@contextmanager
def only(room: int):
    """Nothing but ``room`` bytes, in one piece, for what is allocated from here on."""
    held, sizes = [], [1 << k for k in range(26, 8, -1)]
    torch.cuda.empty_cache()
    piece = torch.empty(max(room, LEAST), dtype = torch.uint8, device = DEV)
    try:
        torch.cuda.set_per_process_memory_fraction(torch.cuda.memory_reserved(DEV) / torch.cuda.get_device_properties(DEV).total_memory, DEV)
        for size in sizes:
            while True:
                try:
                    held.append(torch.empty(size, dtype = torch.uint8, device = DEV))
                except FULL:
                    break
        del piece
        yield
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0, DEV)
        held.clear()


def of_chain(chain, gated = None):
    return chain.pc, chain.n, chain.V, {} if gated is None else dict(sum_external_params = gated_sweep_test.gates_of(chain, 1, 3))


def of(pc, gated = False):
    return pc, pc.num_vars, 30, dict(sum_external_params = gated_regions_test.gates_of(pc, 1, 3)) if gated else {}


def of_slots(seed):
    chain = chain_test.random_chain(seed)
    return chain.pc, chain.n, chain.K, dict(sum_external_params = chain.tensors(1))


MANY, FAR, NET = [(prefix, "NARROW", 0), (prefix, "LIGHT", 1 << 20)], [(prefix, "by_columns", lambda *args: None), (wide, "COLUMNS", 0)], [(regions, "COLUMNS", 0)]
HMM, OWN = lambda: of_chain(Plain([64] * 6, 30, block = 32, seed = 1)), lambda: of_chain(Plain([256, 192, 264, 256, 100], 30, tied = False, seed = 2))
SESSIONS = {
    "a chain": (HMM, []), "a chain, many columns": (HMM, MANY), "a chain, by states": (HMM, FAR), "own tables": (OWN, []), "own tables, many columns": (OWN, MANY), "own tables, by states": (OWN, FAR),
    "a tree": (lambda: of(halves(8, 64, 30, block = 32)), []), "a tree, many columns": (lambda: of(halves(8, 64, 30, block = 32)), NET), "around": (lambda: of(around(6, 32, 30, block = 8)), []), "intervals": (lambda: of(pd(6, 32, 30)), []),
    "a gated chain": (lambda: of_chain(gated_sweep_test.GATED["a team's"](1), True), []), "a gated tree": (lambda: of(gated_regions_test.gated(lambda: halves(8, 64, 30, block = 32), 16, 16), True), []),
    "slots": (lambda: of_slots(2), []),
}


def asked(dfa, n):
    """Questions of every kind, of other samples and as many, and of the same again: ``(x, missing, targets)`` [B, n] (targets: None for a marginal)."""
    at, g = torch.arange(n), torch.Generator().manual_seed(1)
    x, y, z = strings(dfa, 3, n, 1), strings(dfa, 3, n, 2), strings(dfa, 5, n, 3)
    holes = (torch.rand(3, n, generator = g) < 0.6) | (at == n - 1)
    one, rest = lambda t, B: (at == t).expand(B, n), lambda t, B: (at >= t).expand(B, n)
    return [(x, rest(0, 3), one(0, 3)), (x, rest(n // 2, 3), one(n // 2, 3)), (x, holes, one(n - 1, 3)), (y, rest(n, 3), None), (z, rest(n - 1, 5), one(n - 1, 5)), (y, holes, holes), (x, holes, None), (z, rest(0, 5), rest(0, 5))]


def ask(d, x, missing, targets, **how):
    return d.marginal(x, missing, **how).view(-1).clone() if targets is None else d.conditional(x, missing, targets = targets, **how).clone()


def alike(a, b):
    some = torch.isfinite(b)
    assert a.shape == b.shape and torch.equal(torch.isfinite(a), some)
    assert float((a[some] - b[some]).abs().max()) < 1e-4 * max(1.0, float(b[some].abs().max()))
    return True


@pytest.mark.parametrize("how", ["session", "scope", "calls"])
@pytest.mark.parametrize("kind", list(SESSIONS))
def test_what_is_asked_after_it(kind, how, monkeypatch):
    """The first questions of a session, or a call each, with so many bytes left that another allocation of theirs fails every time; then all of them, with room."""
    make, columns = SESSIONS[kind]
    for where, name, value in columns:
        monkeypatch.setattr(where, name, value)
    pc, n, V, inputs = make()
    dfa = random_automaton(V, 12, max(2, min(9, V - 1)), 11, dead = 0.1)
    cc, questions, fp32, ended = jc.compile(dfa, pc), asked(dfa, n), dict(precision = "fp32"), 0
    with opened(cc, **fp32, **inputs) as d:
        want = [ask(d, *q) for q in questions]
    if how == "calls" and inputs:
        pytest.skip("inputs are a session's")
    for k in range(24):
        room = 1 << 10 + k // 2 if k % 2 == 0 else 3 << 9 + k // 2
        with juice.fast_inference() if how == "scope" else nullcontext():
            if how == "calls":
                with only(room):
                    for q, right in zip(questions[k % 3:], want[k % 3:]):
                        try:
                            assert alike(ask(cc, *q, **fp32), right)
                        except FULL:
                            ended += 1
                assert all(alike(ask(cc, *q, **fp32), right) for q, right in zip(questions, want))
                continue
            for again in range(2 if how == "scope" else 1):
                with opened(cc, **fp32, **inputs) as d:
                    if not again:
                        for q, right in zip(questions[:k % 3], want):
                            assert alike(ask(d, *q), right)
                        with only(room):
                            for q, right in zip(questions[k % 3:], want[k % 3:]):
                                try:
                                    assert alike(ask(d, *q), right)
                                except FULL:
                                    ended += 1
                    for q, right in zip(questions, want):
                        assert alike(ask(d, *q), right)
    assert ended > 24                                                   # (most of these, and of every kind)


@pytest.mark.parametrize("kind", ["a chain", "a gated tree", "slots"])
def test_a_first_call_without_room(kind):
    """The caller is told; the next call, which has room and tells the session the same, is answered as if there had been no other."""
    pc, n, V, inputs = SESSIONS[kind][0]()
    dfa = random_automaton(V, 12, max(2, min(9, V - 1)), 11, dead = 0.1)
    cc, questions = jc.compile(dfa, pc), asked(dfa, n)
    with opened(cc, precision = "fp32", **inputs) as d:
        want = [ask(d, *q) for q in questions]
    with cc.decoder(precision = "fp32") as d:
        with only(0), pytest.raises(FULL):
            ask(d, *questions[0], **inputs)
        assert all(alike(ask(d, *q, **({} if k else inputs)), right) for k, (q, right) in enumerate(zip(questions, want)))

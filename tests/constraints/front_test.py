"""
What a call says, read in C++ (``pyjuice/constraints/c/front.cpp``): the same as Python reads it, of every form that it takes; and what it leaves to Python, forms that are not common and whatever is wrong.
"""
import random

import numpy as np
import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints import c, decoder, evidence
from pyjuice.constraints.c import front
from pyjuice.constraints.decoder import _Texts
from pyjuice.constraints.language.backend import token_lift

from .language.counters_test import LONG_TOKENS, random_chains, vocabulary_of

pytestmark = pytest.mark.skipif(front() is None, reason = "needs a C++ compiler")


@pytest.fixture
def in_python(monkeypatch):
    """Calls ``f(*args)`` with Python reading everything: what it returns, or raises."""
    def call(f, *args):
        with monkeypatch.context() as m:
            m.setattr(evidence, "front", lambda: None)
            m.setattr(decoder, "front", lambda: None)
            return outcome(f, *args)
    return call


def outcome(f, *args):
    try:
        return f(*args)
    except Exception as e:
        return type(e), str(e)


def same(a, b):
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return torch.equal(a, b) and a.dtype == b.dtype if torch.is_tensor(a) and torch.is_tensor(b) else type(a) == type(b) and a == b


def test_the_evidence(in_python):
    g, rng, taken = torch.Generator().manual_seed(0), random.Random(0), 0
    for _ in range(400):
        B, n = rng.choice([1, 2, 5]), rng.choice([1, 3, 8])
        L, mask_id = rng.choice([n, n, n, rng.randrange(n + 1), n + 1]), rng.choice([-1, -1, 0, 3, -100])
        x = torch.randint(-1, 5, (B, L), generator = g)
        x = rng.choice([lambda: x, lambda: x, lambda: x.t().contiguous().t(), lambda: x.repeat_interleave(2, 1)[:, ::2], lambda: x[:1].expand(B, -1), lambda: x.int(), lambda: x[0], lambda: x[None]])()
        m = torch.rand(B, n, generator = g) < 0.5
        m = rng.choice([lambda: None, lambda: m, lambda: m, lambda: m.t().contiguous().t(), lambda: m[0], lambda: m[:1], lambda: m.long(), lambda: m[:, :-1], lambda: torch.cat([m, m])])()
        got = front().evidence(x, m, mask_id, n)
        want = in_python(evidence.evidence, x, m, mask_id, n)
        if got is not None:
            taken += 1
            assert same(got, want) and got[0].is_contiguous() and got[1].is_contiguous() and got[0].data_ptr() != x.data_ptr()
        else:                                                                                           # (what is common is not left)
            assert isinstance(want[0], type) or x.dtype != torch.long or m is not None and m.dtype != torch.bool
    assert taken > 100
    assert front().evidence([[1, 2]], None, -1, 2) is None and front().evidence(np.zeros((1, 2), dtype = np.int64), None, -1, 2) is None
    if torch.cuda.is_available():
        assert front().evidence(torch.zeros(1, 2, dtype = torch.long, device = "cuda"), None, -1, 2) is None
    for B, n, mask_id in ((1, 1, -1), (3, 5, 0)):
        x, missing = evidence.nothing(B, n, mask_id)
        assert torch.equal(x, torch.full((B, n), mask_id)) and torch.equal(missing, torch.ones(B, n, dtype = torch.bool)) and x.dtype == torch.long


def test_the_targets(in_python):
    rng, taken = random.Random(1), 0
    forms = [lambda t: t, tuple, lambda t: torch.tensor(t, dtype = torch.long), lambda t: torch.tensor(t + t, dtype = torch.long)[::2] if t else torch.zeros(0, dtype = torch.long), np.array, lambda t: torch.tensor(t, dtype = torch.int32), lambda t: [t],
             lambda t: [float(v) for v in t], lambda t: [bool(v) for v in t], lambda t: [np.int64(v) for v in t], lambda t: range(min(t, default = 0), max(t, default = 0) + 1), lambda t: t + [1 << 70]]
    for _ in range(400):
        B, n = rng.choice([1, 3]), rng.choice([1, 6])
        what = rng.choice(forms)([rng.randrange(-1, n + (rng.random() < 0.1)) for _ in range(rng.choice([0, 1, 1, 2, 4]))])
        got, want = front().targets(what, B, n), in_python(evidence.target_mask, what, B, n)
        if got is not None:
            taken += 1
            assert same(got, want)
        assert same(outcome(evidence.target_mask, what, B, n), want)
    assert taken > 100 and evidence.target_mask(None, 1, 1) is None


def automata():
    schema = {"type": "array", "items": {"type": "string", "maxLength": 200}, "maxItems": 3}
    vocabulary, was = vocabulary_of(random.Random(0), pieces = LONG_TOKENS), (token_lift.TABLE_TO_COME, token_lift.SPARSE_ENTRIES)
    out = []
    try:
        for table_to_come, entries in ((1 << 62, was[1]), (0, 0)):
            token_lift.TABLE_TO_COME, token_lift.SPARSE_ENTRIES = table_to_come, entries
            out.append(jc.JSONSchema(schema, vocabulary).automaton())
    finally:
        token_lift.TABLE_TO_COME, token_lift.SPARSE_ENTRIES = was
    assert torch.is_tensor(out[0]._table) and isinstance(out[1]._table, token_lift.TableToCome) and out[1]._table.parts[3].u.size
    return out


def test_the_texts():
    """Texts that go on, change, end sooner, are the same objects or equal ones; numbers that are none of Python's, tokens outside of the vocabulary, the mask: the states that Python's reading gives, or its errors."""
    dense, late = automata()
    V, rng, live, taken = dense.vocab_size, random.Random(2), dense.live_states(), 0
    readers = [front().Reader(*a._by_rows(), a._token_class) for a in (dense, late)]

    def by_python(history, mask_id):
        now = _Texts.of_lists(history, mask_id, None, dense.initial) if isinstance(history, (list, tuple)) else None
        now = _Texts.of(history, mask_id, None, dense.initial) if now is None else now
        dense._read(now.tokens, now.first, now.ptr[1:], now.states)
        return now.states

    def longer(text, k):
        text, q = list(text), dense.run([v for v in text if type(v) is int and 0 <= v < V])
        for _ in range(k):
            good = live[dense.delta[q]][dense.token_class].nonzero()[:, 0].tolist() if rng.random() < 0.9 else []
            text.append(int(rng.choice(good or range(V))))
            q = dense.step(q, text[-1])
        return text
    history, had = [[]], [None, None]
    for _ in range(300):
        what = rng.choice(["on"] * 5 + ["change", "shorter", "rows", "copy", "odd"])
        if what == "on":
            history = [longer(text, rng.choice([0, 1, 2, 15])) for text in history]
        elif what == "change" and any(history):
            history = [text[:(at := rng.randrange(len(text)))] + [rng.randrange(V)] + text[at + 1:] if text else text for text in history]
        elif what == "shorter":
            history = [text[:rng.randrange(len(text) + 1)] for text in history]
        elif what == "rows":
            history = [longer([], rng.randrange(5)) for _ in range(rng.choice([1, 2, 4]))]
        elif what == "copy":
            history = [[int(str(v)) for v in text] for text in history]
        say = history
        if what == "odd":
            say = rng.choice([lambda: [text + [np.int64(3)] for text in history], lambda: [text + [V] for text in history], lambda: [[-1] + text for text in history], lambda: [text + [-5] for text in history], lambda: [tuple(text) for text in history],
                              lambda: tuple(history), lambda: [text + [True] for text in history], lambda: [text + [1 << 80] for text in history], lambda: []])()
        want = outcome(by_python, say, -1)
        for k, reader in enumerate(readers):
            got = reader.read(say, had[k], -1)
            if got is None:                                                                             # (had: as it was, though some of its rows may have gone on)
                assert what == "odd"
                continue
            taken += 1
            assert got[2].tolist() == want.tolist() and got[0] == say and got[1] == [len(text) for text in say] and all(a is not b for a, b in zip(got[0], say))
            had[k] = got
    assert taken > 400


@pytest.mark.parametrize("part", range(4))
def test_every_row_of_moves_alone(part):
    """A state's row, and the state after every class of its, as the written table has them: of random chains of copies, into them, along them and past their ends, whatever was asked for before."""
    rng = random.Random(40 + part)
    for _ in range(12):
        moves, row_at, row_len, first_at, first_moves, copies, K, T, C, pad = random_chains(rng)
        order = token_lift._sparse_order(moves, row_at, row_len, first_at, first_moves, copies, K, T, C, pad)
        accept = torch.tensor([rng.random() < 0.3 for _ in range(order.size)])
        accept[np.flatnonzero(order == K)] = False                                                      # (the dead state's)
        tables = [token_lift.TableToCome(moves, row_at, row_len, copies, order, first_moves, K, pad, T, C) for _ in range(2)]
        dense = tables[1].dense()
        late, eager = (jc.DFA._of_classes(C, torch.arange(C), t, 0, accept) for t in (tables[0], dense))
        readers, want = [front().Reader(*a._by_rows(), a._token_class) for a in (late, eager)], dense.tolist()
        for q in rng.sample(range(len(want)), len(want)) + rng.sample(range(len(want)), len(want)):
            rows = [reader.row(q) for reader in readers]
            assert all(each == want[q] for _, each in rows)
            assert all(row == want[q] if row is not None else set(want[q]) == {q} and not accept[q] for row, _ in rows)
        assert tables[0].made is None


def test_a_call_that_is_refused_leaves_the_texts(monkeypatch):
    """What it had read of them does not count for the next one, which goes on with other tokens."""
    dense, _ = automata()
    reader, V = front().Reader(*dense._by_rows(), dense._token_class), dense.vocab_size
    a = reader.read([[5, 6], [7]], None, -1)
    assert reader.read([[5, 6, 8, 9], [7, V]], a, -1) is None                                           # (the first row was read on)
    for more in ([1], [8, 10], []):
        got = reader.read([[5, 6] + more, [7] + more], a, -1)
        assert got[0] == [[5, 6] + more, [7] + more] and got[2].tolist() == [dense.run([5, 6] + more), dense.run([7] + more)]


def test_tensors_that_were_written_to(in_python):
    """Whether one of many tensors was written to since their versions were noted: by itself, by a view or another tensor of its memory; what has no version to tell it by, and what is no plain tensor."""
    def made():
        with torch.inference_mode():
            untold = torch.zeros(3)
        one = torch.zeros(4, 2)
        return {"a": (one, torch.ones(2)), "b": [torch.nn.Parameter(torch.zeros(2)), untold], "c": torch.zeros(5)}, untold
    writes = {"nothing": lambda x, u: None, "one of a tuple": lambda x, u: x["a"][1].mul_(2), "one of a list": lambda x, u: torch.nn.init.ones_(x["b"][0]), "past torch": lambda x, u: x["b"][0].data.add_(1), "one alone": lambda x, u: x["c"].fill_(1), "by a view": lambda x, u: x["a"][0][1].zero_(),
              "by another tensor of it": lambda x, u: x["a"][0].detach().add_(1), "a part": lambda x, u: x["c"].__setitem__(slice(1, 3), 2.0), "one that cannot tell": lambda x, u: u.numpy().fill(3)}
    for name, write in writes.items():
        x, untold = made()
        noted = decoder._Noted(x)
        assert noted.written() is False                                                                 # (not yet noted)
        noted.note()
        assert front().unwritten(noted.entries, noted.versions) is True and noted.written() is False and in_python(noted.written) is False, name
        write(x, untold)
        wrote = name not in ("nothing", "past torch", "one that cannot tell")
        assert front().unwritten(noted.entries, noted.versions) is not wrote and noted.written() is wrote and in_python(noted.written) is wrote, name
    class Mine(torch.Tensor):
        pass
    x = torch.zeros(2)
    for entries, versions in (([x], [0]), ((x,), (0,)), ((x,), [0, 0]), ((x, x), [0]), ((x.as_subclass(Mine),), [0]), ((np.zeros(2),), [None])):
        assert front().unwritten(entries, versions) is None
    mine = decoder._Noted((x.as_subclass(Mine), x))                                                     # (these Python tells)
    mine.note()
    assert mine.written() is False
    x.add_(1)
    assert mine.written() is True


def test_without_it(monkeypatch):
    """No compiler, or switched off: Python reads."""
    monkeypatch.setattr(c, "_module", None)
    monkeypatch.setattr(c, "_attempted", True)
    assert front() is None
    x, missing = evidence.nothing(2, 3, -1)
    assert (x == -1).all() and missing.all() and evidence.target_mask([1], 2, 3).tolist() == [[False, True, False]] * 2

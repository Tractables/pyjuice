"""
What a session over a chain of low-rank sums begins before its call comes to it (:meth:`~pyjuice.constraints.inference.dfa_exact.queries.chain.Session.settle`): the question of the call that gives the inputs; and of a marginal of
nothing, what the backward pass says of all strings together, with the strings that the next call is thought to draw, by the random key that Python's ``random`` will have for it. Nobody can tell but by the clock: every answer, every
string and every random number taken are those of a session that begins nothing (:func:`patient`), whatever comes between, whoever draws or seeds meanwhile, whatever goes wrong. And the words by which the device tells the host what it
has found of the slots: each says by itself that it is there, by the turn that it is of, of which there are 65,535 until they begin anew.
"""
import contextlib
import random

import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.draws import KEYS, Keys
from pyjuice.constraints.inference.dfa_exact.kernels.c import get_chain_module
from pyjuice.constraints.inference.dfa_exact.queries import chain as chains

from .chain_test import DEV, random_automaton, some_slots
from .draws_slots_test import inputs, picker, small_chain
from .emit_test import a_chain

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU")


@contextlib.contextmanager
def patient():
    """Sessions that begin nothing before it is asked for."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(chains.Session, "_next", lambda self, *asked: ("", torch.Tensor(), torch.Tensor(), None, None, False, 0, 0))
        yield


@pytest.fixture(params = [1, 1 << 30], ids = ["by rows", "by the weights"])
def start(request):
    """From how many samples on the slots' weights are not kept (``emit.cuh``)."""
    was = get_chain_module().emit_from(request.param)
    yield request.param
    get_chain_module().emit_from(was)


class Case:
    """A chain, an automaton, and what a session over them is given for some texts: ``given(k)`` of its ``k``-th call that gives something."""

    def __init__(self, seed, B, own = True, after = True, n = None, V = 24, dead = 0.25, S = 7):
        self.chain = small_chain(seed, n)
        self.V, self.B, self.n = V, B, self.chain.n
        self.dfa = random_automaton(V, S, 9, seed, dead = dead)
        self.cc, self.seed, self.own, self.after = jc.compile(self.dfa, self.chain.pc), seed, own, after

    def given(self, k):
        g = torch.Generator().manual_seed(100 * self.seed + k)
        words = dict(history = [torch.randint(self.V, (int(torch.randint(0, 4, (), generator = g)),), generator = g).tolist() for _ in range(self.B)]) if self.after else {}
        return inputs(self.chain.tensors(self.B, 100 * self.seed + k), some_slots(self.chain, self.B if self.own else 1, self.V, 100 * self.seed + k)) | words

    def evidence(self, k, share):
        g = torch.Generator().manual_seed(1000 * self.seed + k)
        return torch.randint(self.V, (self.B, self.n), generator = g), torch.rand(self.B, self.n, generator = g) < share


def same(a, b, rtol = 0.0):
    """Of answers: bit for bit, or (``rtol``) to rounding."""
    a, b = (x if isinstance(x, tuple) else (x,) for x in (a, b))
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.shape == y.shape and x.dtype == y.dtype
        assert torch.equal(x.isnan(), y.isnan())
        x, y = x.nan_to_num(nan = 1.0), y.nan_to_num(nan = 1.0)
        assert torch.equal(x, y) if not rtol else torch.equal(x.isinf(), y.isinf()) and torch.allclose(x, y, rtol = rtol, atol = rtol), (x, y)


FIRST = {                                                               # a session's first question, (case, decoder, the inputs, k) -> its answer
    "a marginal of nothing": lambda c, d, g, k: d.marginal(**g),
    "a marginal": lambda c, d, g, k: d.marginal(*c.evidence(k, 0.5), **g),
    "a whole string": lambda c, d, g, k: d.marginal(c.evidence(k, 0.5)[0], **g),
    "every missing token": lambda c, d, g, k: d.conditional(*c.evidence(k, 0.6), **g),
    "the first token": lambda c, d, g, k: d.conditional(targets = [0], return_log_marginal = True, **g),
    "a token of some": lambda c, d, g, k: d.conditional(c.evidence(k, 0.5)[0], torch.arange(c.n) >= c.n // 2, targets = [c.n // 2], candidates = torch.arange(5).expand(c.B, 5).to(DEV), **g),
    "strings": lambda c, d, g, k: d.sample(**g),
    "strings of some": lambda c, d, g, k: d.sample(*c.evidence(k, 0.7), **g),
    "more strings": lambda c, d, g, k: d.sample(*c.evidence(k, 0.7), num_samples = 3, **g),
    "some of the strings": lambda c, d, g, k: d.sample(*c.evidence(k, 0.7), targets = [0], **g),
}


@pytest.mark.parametrize("first", list(FIRST))
@pytest.mark.parametrize("seed", range(6))
def test_the_first_question(seed, first, start):
    """Of sessions one after another, and of calls that give other inputs within one."""
    case, out = Case(seed, [1, 3, 4][seed % 3], own = seed % 2 == 0, after = seed % 4 < 3), []
    for how in (contextlib.nullcontext, patient):
        random.seed(seed)
        with how(), case.cc.decoder(precision = "fp32") as d:
            got = [FIRST[first](case, d, case.given(k), k) for k in range(3)]
        out.append((got, random.getstate()))
    for a, b in zip(out[0][0], out[1][0]):
        same(a, b, 1e-5 if first == "a marginal of nothing" else 0.0)                                   # (what the backward pass says of all strings, and what the forward one does)
    assert out[0][1] == out[1][1]


BETWEEN = {                                                             # what comes between a marginal of nothing and the strings
    "nothing": lambda c, d: None,
    "somebody draws": lambda c, d: random.random(),
    "somebody seeds": lambda c, d: random.seed(5),
    "the same marginal": lambda c, d: d.marginal(),
    "another question": lambda c, d: (d.conditional(targets = [c.n - 1]), d.marginal(c.evidence(9, 0.0)[0]), d.reset_evidence())[:2],
    "other strings": lambda c, d: d.sample(torch.full((c.B, c.n), -1), num_samples = 2),
    "some of the strings": lambda c, d: d.sample(targets = [0]),
    "strings of evidence": lambda c, d: (d.sample(*c.evidence(7, 0.6)), d.reset_evidence())[0],
    "another text": lambda c, d: d.marginal(history = [[t % c.V] * (1 + t % 3) for t in range(c.B)]),
    "other inputs": lambda c, d: d.marginal(**c.given(50)),
    "a reset": lambda c, d: d.reset(),
}


@pytest.mark.parametrize("between", list(BETWEEN))
@pytest.mark.parametrize("seed", range(4))
def test_strings_after_a_marginal(seed, between, start, monkeypatch):
    """Block after block: the same strings, and the same random numbers left, whether they were begun or not, and whether the key was foretold right."""
    from pyjuice.constraints.decoder import Decoder
    monkeypatch.setattr(Decoder, "reset_evidence", lambda d: d.marginal(torch.full((case.B, case.n), -1)), raising = False)                                                 # (nothing observed again)
    case, out = Case(seed + 20, [3, 1, 4, 2][seed], own = seed != 1, after = between == "another text" or seed != 2 and between != "a reset"), []
    for how in (contextlib.nullcontext, patient):
        random.seed(seed)
        KEYS._next, case.cc.backend.chain.kernels.followed = None, True                                # (nothing is foretold yet: what was, before the seed, is wrong once)
        rows, begun = [], []
        with how(), case.cc.decoder(precision = "fp32") as d:
            for k in range(4):
                total = d.marginal(**case.given(k))
                begun.append(d._external.made.begun["strings"])
                more = BETWEEN[between](case, d)
                rows.append((total, d.sample(), more))
                same(d.marginal(), total, 1e-5) if between not in ("other inputs", "another text") else None
        out.append((rows, random.getstate(), begun))
    for (total, strings, more), (total1, strings1, more1) in zip(*(o[0] for o in out)):
        same(total, total1, 1e-5)
        same(strings, strings1)
        if more is not None and not isinstance(more, float):
            for a, b in zip(more, more1) if isinstance(more, tuple) else [(more, more1)]:
                same(a, b, 1e-5)
    assert out[0][1] == out[1][1] and out[1][2] == [False] * 4
    if between == "nothing" and case.cc.backend.satisfiable:
        assert out[0][2] == [True] * 4
    if between in ("somebody draws", "somebody seeds"):
        assert out[0][2][1:] == [False] * 3                             # (not where that was wrong the last time)


def test_when_strings_are_begun():
    """Where strings came after the last marginal of nothing, not where none did; and again once they do."""
    case = Case(3, 2)
    case.cc.backend.chain.kernels.followed = True
    with case.cc.decoder(precision = "fp32") as d:
        begun, k = [], 0
        for draws in (True, True, False, False, True, True, False, True):
            d.marginal(**case.given(k))
            begun.append(d._external.made.begun["strings"])
            if draws:
                d.sample()
            k += 1
    assert begun == [True, True, True, False, False, True, True, False]


def test_an_answer_is_given_once():
    """The caller may write to what a call returns: the next one says the same again."""
    case = Case(4, 3)
    x, missing = case.evidence(0, 0.5)
    with case.cc.decoder(precision = "fp32") as d, torch.no_grad():
        for rtol, ask in ((1e-5, lambda **g: d.marginal(torch.full_like(x, -1), **g)), (0.0, lambda **g: d.marginal(x, missing, **g)), (0.0, lambda **g: d.conditional(x, torch.ones_like(missing), targets = [0], **g)),
                          (0.0, lambda **g: d.conditional(x, torch.ones_like(missing), targets = [0], return_log_marginal = True, candidates = torch.arange(case.V, device = DEV), **g)[1])):
            out = ask(**case.given(0))
            kept = out.clone()
            out.fill_(5.0)
            same(ask(), kept, rtol)
        random.seed(1)
        d.marginal(**case.given(1))
        y = d.sample()
        kept = y.clone()
        y.fill_(0)
        random.seed(1)
        same(d.sample(), kept)


def test_a_question_that_is_wrong():
    """A token that is none of the vocabulary, positions that are none: what a session that begins nothing says, and it goes on as that one does, under the inputs of the call."""
    case, said = Case(5, 2, after = False), []
    x, missing = case.evidence(0, 0.0)
    bad = x.clone()
    bad[1, 0] = case.V + 3
    for how in (contextlib.nullcontext, patient):
        with how(), case.cc.decoder(precision = "fp32") as d:
            got = []
            with pytest.raises(IndexError) as e:
                d.marginal(bad, missing, **case.given(0))
            got.append(str(e.value))
            got.append(d.marginal(x, missing))                          # (under the inputs that the call gave)
            for wrong in (dict(targets = [case.n]), dict(targets = [0.5]), dict(candidates = [0.5])):
                with pytest.raises((ValueError, TypeError)) as e:
                    d.conditional(x, torch.ones_like(missing), **wrong, **case.given(1))
                got.append(str(e.value))
                got.append(d.marginal(x, missing))
            said.append(got)
    for a, b in zip(*said):
        assert a == b if isinstance(a, str) else torch.equal(a, b)
    with case.cc.decoder(precision = "fp32") as d:
        same(d.marginal(x, missing, **case.given(1)), said[0][-1])


def test_keys_foretold():
    """What ``random`` says next, whoever uses it: it is not moved by being looked at, and a key that somebody has changed is not the one that was foretold."""
    keys, kept = Keys(), random.getstate()
    random.seed(11)
    for _ in range(700):                                                # (past the end of the generator's table)
        was = random.getstate()
        told = keys.next()
        assert keys.next() == told and random.getstate() == was
        assert keys.draw() == told
    told = keys.next()
    random.random()
    assert keys.draw() != told
    told = keys.next()
    assert keys.draw() == told
    random.seed(11)
    first = [random.getrandbits(64) for _ in range(3)]
    random.seed(11)
    assert [keys.draw() for _ in range(3)] == first
    random.setstate(kept)
    assert isinstance(KEYS, Keys)


@pytest.mark.parametrize("known", [False, True], ids = ["the input nodes too", "the slots alone"])
def test_words_of_every_turn(known):
    """The words that the device tells the host by, over the last turns before they begin anew and the first ones after: of few samples and of many, whose words lie where others' were; what a session begins with is right, or it would be
    refused, or wait for ever."""
    chain, V, n = a_chain(8, 3, 64, [(4, None)], False, 1), 200, 3
    dfa = random_automaton(V, 6, 130, 2, dead = 0.2)                    # (classes of three words)
    cc, sizes = jc.compile(dfa, chain.pc), [1, 3, 20, 2, 1, 20, 1]
    kernels, given = cc.backend.chain.kernels, {B: inputs(chain.tensors(B, B), some_slots(chain, B, V, B)) for B in set(sizes)}
    with patient():
        want = {}
        for B, g in given.items():
            with cc.decoder(precision = "fp32") as d:
                want[B] = d.marginal(**g)
    last = (1 << 16) - 1
    for first in (last - 3, last - 1, last - 3, 1000):                   # (the same turns again: no word of theirs may be left)
        kernels.turn = first
        turns, sizes = [], sizes[1:] + sizes[:1]
        with cc.decoder(precision = "fp32") if known else contextlib.nullcontext() as d:
            for B in sizes:
                if known:
                    same(d.marginal(**given[B]), want[B], 1e-5)
                else:
                    with cc.decoder(precision = "fp32") as d1:
                        same(d1.marginal(**given[B]), want[B], 1e-5)
                turns.append(kernels.turn)
        assert all(1 <= t <= last for t in turns) and (first == 1000 or min(turns) < 8)
    ids = given[3]["soft_evidence_cat_ids"].clone()                      # a token that comes twice: the kernels do not go by such slots, at any turn
    ids[1, 2, 5] = ids[1, 2, 6] = 7
    for first in (last - 1, last, 5000):
        kernels.turn = first
        session = cc.backend.chain.session(dict(given[3], soft_evidence_cat_ids = ids))
        assert session is None
        assert cc.backend.chain.session(given[3]) is not None

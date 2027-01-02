"""
Strings drawn from a plain chain under a constraint by kernels of their own (``kernels/c/draws.cuh``, :mod:`pyjuice.constraints.inference.dfa_exact.queries.sample`), under automata of few columns, of many, and of
more than sweeps take: small ones against the probability of every string there is; then the sweeps' own sessions, of chains of any latents and of numbers hundreds of bits apart, every drawn token against its own
conditional given those before it, by float64 sums; the records that samples leave each other; what a session keeps.
"""
import gc
import itertools
import math
import random

import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.kernels.c import get_prefix_module
from pyjuice.constraints.inference.dfa_exact.queries import prefix, wide

from . import sweep_test
from .prefix_test import DEV, INF, Plain, random_automaton, strings
from .sample_test import as_likely_as, every_string, frequencies
from .sweep_test import SWEEPS, Truth, questions, test_a_few_latents_have_it_all, test_a_part_far_behind, test_exact_zeros, test_improbable_evidence, test_ways_far_apart

BORROWED = {"test_a_few_latents_have_it_all", "test_a_part_far_behind", "test_exact_zeros", "test_improbable_evidence", "test_ways_far_apart"}


@pytest.fixture(autouse = True, params = ["few", "many", "states"])
def kind(request, monkeypatch):
    """What the automaton is told by: its few columns, its many, or its states (then of rows that observe nothing behind their first missing variable). No other way serves."""
    if request.param == "few":
        monkeypatch.setattr(prefix, "NARROW", 256)
    else:
        monkeypatch.setattr(prefix, "by_columns", lambda *args: None)
    if request.param == "states":
        monkeypatch.setattr(wide, "COLUMNS", 0)

    def none(*args, **kwargs):
        raise AssertionError("drawn one after the other")
    monkeypatch.setattr("pyjuice.constraints.decoder.in_turn", none)
    monkeypatch.setattr("pyjuice.constraints.draws.in_turn", none)
    random.seed(request.node.name)
    follow = Follow(request.param)
    if request.node.originalname in BORROWED:
        monkeypatch.setattr(sweep_test, "ask", follow.ask)
    yield request.param
    if request.node.originalname in BORROWED:
        follow.check()                                                  # (some of these have no string at all)


@pytest.fixture(params = ["ahead", "on the way", "quick"])
def records(request, kind):
    """Whether those of all columns are made in a launch before the first walk, or each by the first sample there; "quick": so too, every sample first as far as the records go, by the kernel for many of them."""
    mod = get_prefix_module(wide = kind != "few")
    was = mod.records_ahead(1e12 if request.param == "ahead" else 0.0), mod.quick_from(0.0 if request.param == "quick" else 1e12)
    yield request.param
    mod.records_ahead(was[0])
    mod.quick_from(was[1])


def leave(value = 1.0):
    """What is next found in memory that was let go: ordinary numbers. (A new process finds 0 there, and NaN says itself that nobody wrote it)"""
    held = [torch.full((1 << k,), value, device = DEV) for k in range(7, 21) for _ in range(4)]
    del held


class Follow:
    """Every drawn token against its own conditional given the evidence and those drawn before it: how far the sums of some functions of the tokens are from what they should be, over all of a session -- eight
    of the token alone; what its conditional gives it; and what that would be without the tokens drawn before (an error that goes one way in one sample and another in the next shows by these)."""

    def __init__(self, kind, rows = 96):
        self.kind, self.rows, self.far, self.spread, self.tokens = kind, rows, torch.zeros(10, dtype = torch.double), torch.zeros(10, dtype = torch.double), 0

    def ask(self, d, truth, x, missing, targets, *args, **kwargs):
        """A question of a session that asks for conditionals, or a marginal: strings instead."""
        n = x.size(1)
        if self.kind == "states":                                       # (as many observed tokens, before the others)
            p = int((~missing[0]).sum())
            missing, targets = torch.arange(n)[None].expand_as(x) >= p, None
        d._passes = False                                               # (no question went to them: `kind`)
        wanted = missing if targets is None else targets & missing
        if wanted.any():
            each = max(1, self.rows // x.size(0) // max(1, max(p.size(0) for p in truth.P) // 128))
            leave()
            self(truth, x, missing, wanted, d.sample(x, missing, targets = wanted, num_samples = each))

    def __call__(self, truth, x, missing, wanted, out):
        """``out`` [B, S, n]: drawn of the rows ``x``."""
        B, S, n = out.shape
        x, missing, wanted = (t.to(DEV).repeat_interleave(S, 0) for t in (x, missing, wanted))
        out, order = out.reshape(-1, n), wanted.any(0).nonzero().view(-1).tolist()
        assert torch.equal(out[~missing], x[~missing]) and (out[missing & ~wanted] == -1).all()
        total, first = truth(x, missing, order)
        dead = total == -INF
        assert (out[dead][:, :][missing[dead]] == -1).all() and (out[~dead][wanted[~dead]] >= 0).all()
        now, miss, g = x.clone(), missing.clone(), torch.Generator(device = DEV).manual_seed(7)
        for t in order:
            on = wanted[:, t] & ~dead
            if on.any():
                p = truth(now[on], miss[on], [t])[1][t]                 # log [rows, V]
                token = out[on, t]
                assert (p.gather(1, token[:, None]) > -INF).all(), "a string that cannot be"
                q = p.exp()
                some = torch.randn(8, p.size(1), device = DEV, generator = g, dtype = torch.double)
                for k, h in enumerate([*some[:, None].expand(8, *p.shape), p.clamp(min = -200), first[t][on].clamp(min = -200)]):
                    mean = (q * h).sum(1)
                    self.far[k] += (h.gather(1, token[:, None])[:, 0] - mean).sum().cpu()
                    self.spread[k] += (q * (h - mean[:, None]) ** 2).sum().cpu()
                self.tokens += int(on.sum())
            now[:, t] = torch.where(on, out[:, t], now[:, t])
            miss[:, t] &= ~on

    def check(self):
        z = self.far / self.spread.clamp(min = 1e-12).sqrt()
        assert z.abs().max() < 4.8, z                                   # (0 where no string can be at all)
        return self.tokens


# -------------------------------------------------------------------------------------------------
# Every string there is
# -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("H", [4, 8, 64, 100, 128, 200, 256, 260, 1024, 1500, 4096])
def test_every_string(H, kind, records):
    """The latents of every kernel, all of what a thread has of them and less: strings of chains whose variables have distributions of their own, or all one, under automata whose states lead on by more ways than a
    record tells apart; drawn twice, the second time by the records that are there."""
    if H == 4096 and kind == "many":
        pytest.skip("the sweeps of many columns take none of so many latents")
    n, V, S = 4, 7, 30000
    chain = Plain([H] * n, V, seed = H, tied = H % 8 == 0, perturbation = 4.0)
    dfa = random_automaton(V, 8, 7, H, dead = 0.15)
    x = every_string(n, V)
    ok = torch.tensor([dfa.accepts(s) for s in x.tolist()])
    p = torch.where(ok, chain.pc(x.to(DEV)).view(-1).double().cpu(), -INF).exp()
    given, code = strings(dfa, 40, n, H), (x * V ** torch.arange(n)).sum(1)
    given = given[[i for i in range(40) if dfa.accepts(given[i].tolist())]][:3]
    p = torch.zeros_like(p).index_add_(0, code, p)                      # (by a string's number)
    fits = lambda b, observed: torch.zeros(V ** n, dtype = torch.bool).index_fill_(0, code[(x[:, observed] == given[b, observed]).all(1)], True)
    with jc.compile(dfa, chain.pc).decoder() as d:
        for _ in range(2):
            as_likely_as(frequencies(d.sample(num_samples = S), n, V), p)
        for observed in ([0], [0, 1], [0, 1, 2]) + (([3], [1], [0, 2], [1, 3]) if kind != "states" else ()):
            missing = torch.ones(n, dtype = torch.bool)
            missing[observed] = False
            out = d.sample(given, missing, num_samples = S)
            for b in range(len(given)):
                as_likely_as(frequencies(out[b], n, V), torch.where(fits(b, observed), p, 0.0))


@pytest.mark.parametrize("targets", [[1], [0, 2], [3], [2, 3]])
def test_some_variables_alone(targets):
    """Those that are not asked for are summed over: the others come as often as in all strings together."""
    n, V, S = 4, 6, 40000
    chain, dfa = Plain([16] * n, V, seed = 3, perturbation = 4.0), random_automaton(V, 6, 6, 4, dead = 0.2)
    x = every_string(n, V)
    ok = torch.tensor([dfa.accepts(s) for s in x.tolist()])
    p, m = torch.where(ok, chain.pc(x.to(DEV)).view(-1).double().cpu(), -INF).exp(), len(targets)
    p = torch.zeros(V ** m, dtype = torch.double).index_add_(0, (x[:, targets] * V ** torch.arange(m)).sum(1), p)
    with jc.compile(dfa, chain.pc).decoder() as d:
        out = d.sample(num_samples = S, targets = targets)
    others = [t for t in range(n) if t not in targets]
    assert (out[:, others] == -1).all()
    as_likely_as(frequencies(out[:, targets], m, V), p)


# -------------------------------------------------------------------------------------------------
# Every token by itself
# -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("circuit", list(SWEEPS))
def test_random_questions(circuit, kind, records):
    """Sessions of random evidence, one row's after another's, of all chains."""
    chain = SWEEPS[circuit](1)
    dfa = random_automaton(chain.V, 12, 9, 5, dead = 0.2)
    truth, follow = Truth(chain, dfa), Follow(kind)
    with jc.compile(dfa, chain.pc).decoder() as d:
        for x, missing, targets in questions(dfa, chain.n, 3, 10, 3):
            follow.ask(d, truth, x, missing, targets)
    assert follow.check()


def test_rows_of_all_kinds(kind, records):
    """Rows of a call that begin at other variables, that nothing is wanted of, that observe everything, and that no string goes on from."""
    chain, dfa = Plain([32] * 6, 9, seed = 2, tied = False), random_automaton(9, 7, 6, 8, dead = 0.25)
    n, truth, follow = chain.n, Truth(chain, dfa), Follow(kind)
    x = strings(dfa, 12, n, 5)
    p = torch.tensor([0, 1, 2, 3, 4, 5, 6, 0, 2, 5, 3, 1])
    missing = torch.arange(n)[None] >= p[:, None]
    if kind != "states":
        missing[7:, ::2] = True
    wanted = missing.clone()
    wanted[3] = False
    bad = next(s for s in itertools.product(range(9), repeat = 2) if truth(torch.tensor([list(s) + [0] * (n - 2)]), torch.arange(n)[None] >= 2, [])[0] == -INF)
    x[8, :2], missing[8] = torch.tensor(bad), torch.arange(n) >= 2
    wanted[8] = missing[8]
    with jc.compile(dfa, chain.pc).decoder() as d:
        for _ in range(3):
            out = d.sample(x, missing, targets = wanted, num_samples = 30)
            follow(truth, x, missing, wanted, out)
        assert (out[8, :, 2:] == -1).all() and (out[8, :, :2].cpu() == torch.tensor(bad)).all()
        assert d.sample(x[:0], missing[:0]).shape == (0, n) and d.sample(x, missing, num_samples = 0).shape == (12, 0, n)
    assert follow.check()


# -------------------------------------------------------------------------------------------------
# Records
# -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("H", [64, 512])
@pytest.mark.parametrize("room", [1 << 14, 1 << 17])
def test_little_room_for_records(H, room, kind):
    """Some hundred columns, room for 4 to 64 records: most find another's in their place, and make their steps themselves."""
    mod = get_prefix_module(wide = kind != "few")
    was = mod.records_of(room)
    try:
        chain, dfa = Plain([H] * 6, 30, seed = 4), random_automaton(30, 24, 14, 6, dead = 0.1)
        truth, follow = Truth(chain, dfa), Follow(kind)
        with jc.compile(dfa, chain.pc).decoder() as d:
            for x, missing, targets in questions(dfa, chain.n, 2, 8, 3):
                follow.ask(d, truth, x, missing, None)
        assert follow.check()
    finally:
        mod.records_of(was)


@pytest.mark.parametrize("H", [16, 128, 256, 512, 1500])
def test_the_same_strings_whoever_makes_a_record(H, kind):
    """The same seeds, the same strings: whether the records are made before the walk, or on the way by the first sample there -- while others read what it writes --, and whether the kernel for many samples goes
    first. Session after session, each of which has none at first."""
    mod = get_prefix_module(wide = kind != "few")
    chain, dfa = Plain([H] * 6, 30, seed = 4, perturbation = 4.0), random_automaton(30, 16, 9, 6, dead = 0.1)
    cc, given, out = jc.compile(dfa, chain.pc), strings(dfa, 4, 6, 3)[:, :2], []
    for ahead, quick in ((1e12, 1e12), (0.0, 1e12), (0.0, 0.0)):
        was, mine = (mod.records_ahead(ahead), mod.quick_from(quick)), []
        try:
            for seed in range(30):
                random.seed(seed)
                with cc.decoder() as d:
                    mine += [d.sample(num_samples = 700), d.sample(given, num_samples = 300), d.sample(num_samples = 700)]
        finally:
            mod.records_ahead(was[0])
            mod.quick_from(was[1])
        out.append(mine)
    assert all(torch.equal(x, y) for mine in out[1:] for x, y in zip(out[0], mine))


def test_many_ways_on(kind, records):
    """States that lead on by many ways, tokens of classes of one and of hundreds."""
    V, n, S = 2500, 4, 80
    g = torch.Generator().manual_seed(1)
    cls = torch.cat([torch.arange(110), torch.randint(110, 114, (V - 110,), generator = g)])[torch.randperm(V, generator = g)]
    delta = torch.randint(0, S, (S, 114), generator = g)
    dfa = jc.DFA(V, cls, delta, 0, [s for s in range(S) if s % 3])
    chain = Plain([16] * n, V, seed = 6)
    truth, follow = Truth(chain, dfa), Follow(kind, rows = 200)
    with jc.compile(dfa, chain.pc).decoder() as d:
        for x, missing, targets in questions(dfa, n, 2, 5, 4):
            follow.ask(d, truth, x, missing, None)
    assert follow.check()


@pytest.mark.parametrize("often", [0.0, math.inf], ids = ["tiles", "chunks"])
def test_tokens_of_any_class(often, kind):
    """A million tokens of classes of one to 27,000 of them, by the sums of 32 and without: each as often as it should be, and all of those that some sum was over."""
    mod, sizes = get_prefix_module(wide = kind != "few"), [1, 1, 31, 32, 33, 512, 513, 1000, 16384, 27000]
    V, n, S, g = sum(sizes), 2, 1 << 20, torch.Generator().manual_seed(3)
    cls = torch.arange(len(sizes)).repeat_interleave(torch.tensor(sizes))[torch.randperm(V, generator = g)]
    chain = Plain([16] * n, V, seed = 9, perturbation = 1.5, tied = False)
    delta = torch.randint(0, 6, (6, len(sizes)), generator = g)
    delta[0] = torch.tensor([1, 2, 1, 2, 3, 1, 3, 2, 4, 5])
    dfa = jc.DFA(V, cls, delta, 0, list(range(5)))
    x, missing = torch.zeros(1, n, dtype = torch.long), torch.ones(1, n, dtype = torch.bool)
    p = [v[0].exp().cpu() for v in Truth(chain, dfa)(x, missing, range(n))[1].values()]
    place = torch.zeros(V, dtype = torch.long)
    for c in range(len(sizes)):
        place[cls == c] = torch.arange(sizes[c])
    was = mod.tiles_from(often)
    try:
        with jc.compile(dfa, chain.pc).decoder() as d:
            out = d.sample(num_samples = S).cpu()
    finally:
        mod.tiles_from(was)
    for t in range(n):
        counts = torch.bincount(out[:, t], minlength = V).double()
        as_likely_as(counts, p[t])
        for many in (1 << 20, 1 << 13, 512, 32):                        # (a class; the sums that a draw goes by)
            of = torch.stack([cls, place // many], 1).unique(dim = 0, return_inverse = True)[1]
            as_likely_as(*(torch.zeros(int(of.max()) + 1, dtype = torch.double).index_add_(0, of, v) for v in (counts, p[t])))
        for many, of in ((32, place % 32), (16, place // 32 % 16)):
            as_likely_as(*(torch.zeros(many, dtype = torch.double).index_add_(0, of, v) for v in (counts, p[t])))


# -------------------------------------------------------------------------------------------------
# Sessions
# -------------------------------------------------------------------------------------------------

def test_between_other_questions(kind):
    """Draws leave what a session's other questions answer as it is, and these leave the draws."""
    chain, dfa = Plain([64] * 7, 20, seed = 8), random_automaton(20, 9, 8, 3, dead = 0.1)
    n, truth, follow, cc = chain.n, Truth(chain, dfa), Follow(kind), jc.compile(dfa, chain.pc)
    x, at = strings(dfa, 3, n, 9), torch.arange(n)[None].expand(3, n)
    with cc.decoder(precision = "fp32") as d:
        for p in range(n):
            missing = at >= p
            before = d.conditional(x, missing, targets = [p]) if p % 2 else None
            follow(truth, x, missing, missing, d.sample(x[:, :p], num_samples = 40))
            after = d.conditional(x, missing, targets = [p])
            want = truth(x, missing, [p])[1][p]
            for got in (after,) if before is None else (before, after):
                torch.testing.assert_close(got.double().exp(), want.exp(), rtol = 0, atol = 2e-5)
    assert follow.check()


def test_parameters_of_a_session(kind):
    """After ``reset`` the parameters as they are then: nothing of the old ones' is left, no record."""
    n, V = 3, 6
    chain, dfa = Plain([32] * n, V, seed = 1, perturbation = 5.0), random_automaton(V, 5, 6, 2, dead = 0.1)
    x = every_string(n, V)
    ok, code = torch.tensor([dfa.accepts(s) for s in x.tolist()]), (x * V ** torch.arange(n)).sum(1)
    with jc.compile(dfa, chain.pc).decoder() as d:
        for seed in range(3):
            torch.manual_seed(seed)
            with torch.no_grad():
                for p in (chain.pc.params, *(layer.params for layer in chain.pc.input_layer_group)):
                    p.mul_(torch.exp(2.0 * torch.randn_like(p)))
            d.reset()
            p = torch.zeros(V ** n, dtype = torch.double).index_add_(0, code, torch.where(ok, chain.pc(x.to(DEV)).view(-1).double().cpu(), -INF).exp())
            as_likely_as(frequencies(d.sample(num_samples = 30000), n, V), p)


def test_seeds():
    chain, dfa = Plain([16] * 5, 10, seed = 1), random_automaton(10, 6, 5, 2)
    with jc.compile(dfa, chain.pc).decoder() as d:
        x = strings(dfa, 2, 5, 1)[:, :1]
        out = []
        for seed in (3, 3, 4):
            random.seed(seed)
            d.reset()                                                   # (its evidence: x, since the last one)
            out.append((d.sample(num_samples = 200), d.sample(x, num_samples = 100), d.sample(x)))
        assert all(torch.equal(a, b) for a, b in zip(out[0], out[1])) and not any(torch.equal(a, b) for a, b in zip(out[0][:2], out[2][:2]))
        d.reset()
        assert not torch.equal(*d.sample(num_samples = 400).chunk(2)) and not torch.equal(d.sample(num_samples = 200), d.sample(num_samples = 200))


def test_what_a_session_holds(kind):
    """All of it goes with the session; and a call of its own leaves nothing."""
    chain, dfa = Plain([64] * 6, 30, seed = 1), random_automaton(30, 9, 8, 2)
    cc = jc.compile(dfa, chain.pc)
    cc.sample(num_samples = 4)
    torch.cuda.synchronize()
    gc.collect()                                                        # (what other tests have left: it would go meanwhile)
    held = torch.cuda.memory_allocated()
    for _ in range(3):
        cc.sample(num_samples = 100)
    assert torch.cuda.memory_allocated() == held
    with cc.decoder() as d:
        d.sample(num_samples = 100)
        most = torch.cuda.memory_allocated()
        for _ in range(20):
            d.sample(num_samples = 100)
        assert torch.cuda.memory_allocated() == most > held
    assert torch.cuda.memory_allocated() == held

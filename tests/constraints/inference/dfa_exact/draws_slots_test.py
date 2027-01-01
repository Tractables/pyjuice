"""
Strings drawn from chains of low-rank sums over a sample's own slots under a constraint, by kernels of their own (``kernels/c/draws_slots.cuh``, :meth:`~pyjuice.constraints.inference.dfa_exact.queries.chain.Session.draw`): every string
there is against its probability in float64 (:func:`~.chain_test.joint`), whatever is observed; automata of few columns and of many; sums hundreds of bits apart; what a session's other questions leave and find.
"""
import random

import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.kernels.c import get_chain_module
from pyjuice.constraints.inference.dfa_exact.queries import chain as chains

from .conftest import opened
from .chain_test import DEV, Chain, all_of_it, joint, random_automaton, reached, some_slots, told         # noqa: F401 (some are fixtures)
from .sample_test import as_likely_as, every_string, frequencies

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU")


@pytest.fixture(autouse = True)
def kernels_alone(request, monkeypatch):
    """No other way serves."""
    def none(*args, **kwargs):
        raise AssertionError("drawn one after the other")
    monkeypatch.setattr("pyjuice.constraints.decoder.in_turn", none)
    monkeypatch.setattr("pyjuice.constraints.draws.in_turn", none)
    random.seed(request.node.name)


@pytest.fixture(params = ["turned", "as they are"])
def weights(request):
    """How the slots' weights lie as they are drawn: by state, as of many strings a row, or by slot."""
    mod = get_chain_module()
    was = mod.turn_from(0 if request.param == "turned" else 1 << 40)
    yield request.param
    mod.turn_from(was)


def accepted(dfa, x):
    s = torch.full((len(x),), dfa.initial, dtype = torch.long)
    for t in range(x.size(1)):
        s = dfa.delta[s, dfa.token_class[x[:, t]].long()].long()
    return dfa.accept[s]


class Exact:
    """The probability of every string that an automaton accepts, a row a sample of a chain's tensors and slots; of the strings by their numbers."""

    def __init__(self, chain, dfa, V, given = None, ids = None, batch = 1):
        n = self.n = chain.n
        self.dfa, self.V, self.x = dfa, V, every_string(n, V)
        self.code, self.ok = (self.x * V ** torch.arange(n)).sum(1), accepted(dfa, self.x)
        one = jc.DFA(V, torch.zeros(V, dtype = torch.long), torch.zeros(1, 1, dtype = torch.long), 0, [0])                       # (every string)
        self.logp, some = torch.full((batch, V ** n), -float("inf"), dtype = torch.double), self.x[self.ok].to(DEV)
        for b in range(batch):
            parts = [joint(chain, given or {}, one, ids, x, torch.zeros_like(x, dtype = torch.bool), torch.full((len(x),), b, device = DEV)) for x in some.split(1 << 12)]
            self.logp[b, self.code[self.ok]] = torch.cat(parts).cpu()

    def given(self, b, x = None, missing = None):
        """Row b's probabilities, of the strings alone that agree with ``x`` where not ``missing``; whatever their size, the largest one is 1."""
        logp = self.logp[b]
        if x is not None:
            fits = ((self.x == x.cpu()) | missing.cpu()).all(1)
            logp = torch.where(torch.zeros_like(logp, dtype = torch.bool).index_fill_(0, self.code[fits], True), logp, -float("inf"))
        return (logp - logp.max()).exp() if torch.isfinite(logp).any() else torch.zeros_like(logp)

    def some(self, seed = 0):
        """A string of every row that is likely enough."""
        g = torch.Generator().manual_seed(seed)
        code = torch.stack([torch.multinomial(self.given(b), 1, generator = g)[0] for b in range(len(self.logp))])
        return (code[:, None] // self.V ** torch.arange(self.n)) % self.V

    def check(self, out, x = None, missing = None):
        """Strings ``out`` [batch, S, n]."""
        for b in range(len(out)):
            as_likely_as(frequencies(out[b], self.n, self.V), self.given(b, None if x is None else x[b], None if x is None else missing[b]))


def picker(seed):
    g = torch.Generator().manual_seed(seed)
    return lambda xs: xs[int(torch.randint(len(xs), (), generator = g))]


def small_chain(seed, n = None):
    """Of few enough strings: up to five variables, some levels without one, latents of any size."""
    pick, kinds = picker(2000 + seed), ["plain", "rank", "prior", "terms"]
    n = n or pick([1, 2, 3, 4, 5])
    reads = [True] * n
    for _ in range(pick([0, 0, 1, 2])):
        reads.insert(pick(range(len(reads))), False)                                                    # (under the last latent there is only its input)
    L, one = len(reads), pick([4, 8, 32, 64])
    sizes = [one if pick([True, True, False]) else pick([4, 8, 12, 24, 64]) for _ in range(L)]
    return Chain(sizes, reads, 4 if n == 5 else pick([4, 8]), [pick(kinds) for _ in range(L)], [pick(kinds[1:]) for _ in range(L)], seed = seed, tied = pick([True, False]))


def satisfiable(make, chain, V, given = None, ids = None, batch = 1):
    """The first of some automata that accept a string of every sample's: compiled, with every string's probability."""
    for k in range(50):
        cc = jc.compile(dfa := make(k), chain.pc)
        if cc.backend.satisfiable:
            exact = Exact(chain, dfa, V, given, ids, batch)
            if torch.isfinite(exact.logp).any(1).all():
                return cc, exact
    raise AssertionError("none")


def inputs(given, ids):
    return (dict(sum_external_params = given) if given else {}) | ({} if ids is None else dict(soft_evidence_cat_ids = ids))


@pytest.mark.parametrize("seed", range(36))
def test_every_string(seed, weights):
    """Nothing observed, twice, and evidence anywhere: each string as often as it should be, under tensors and slots that are a sample's own or everyone's."""
    chain, B, S = small_chain(seed), 3, 20000
    n, own = chain.n, seed % 3                                                                          # the slots: the tokens, every sample's, a sample's own
    V = chain.K if own == 0 else chain.K + 2
    ids = None if own == 0 else some_slots(chain, B if own == 2 else 1, V, seed)
    given = chain.tensors(1 if seed % 4 == 3 else B, seed, which = (lambda k: k % 3 != 1) if seed % 5 == 4 else (lambda k: True))
    cc, exact = satisfiable(lambda k: random_automaton(V, 2 + seed % 7, 2 + seed % 4, 100 * seed + k, dead = 0.2), chain, V, given, ids, B)
    assert cc.backend.chain is not None
    x, g = exact.some(seed), torch.Generator().manual_seed(seed)
    with opened(cc, precision = "fp32", **inputs(given, ids)) as d:
        assert isinstance(d._external, chains.Session)
        for share in (1.0, 1.0, 0.5, 0.5, 0.8, 0.3):
            missing = torch.rand(B, n, generator = g) < share
            out = d.sample(x, missing, num_samples = S)
            assert out.shape == (B, S, n) and (out.cpu() == x[:, None])[(~missing)[:, None].expand(B, S, n)].all()
            exact.check(out, x, missing)


@pytest.mark.parametrize("seed", range(8))
def test_the_parameters_alone(seed, weights):
    """Without a session: a call of its own, of the circuit's parameters, whose slots are the tokens."""
    chain = small_chain(100 + seed)
    cc, exact = satisfiable(lambda k: random_automaton(chain.K, 2 + seed % 5, 3, 100 * seed + k, dead = 0.2), chain, chain.K)
    n = chain.n
    exact.check(cc.sample(num_samples = 20000)[None])
    x, missing = exact.some(seed), torch.arange(n)[None] != seed % n
    exact.check(cc.sample(x, missing, num_samples = 20000), x, missing)
    with cc.decoder() as d:
        exact.check(d.sample(num_samples = 20000)[None])
        exact.check(d.sample(x, missing, num_samples = 20000), x, missing)


@pytest.mark.parametrize("seed", range(8))
def test_a_wide_automaton(seed, reached, weights, told):                                                         # noqa: F811
    """More states at a position than a block of the device takes, after prefixes of any length, every sample's its own."""
    pick, kinds, B, S, own = picker(seed), ["plain", "rank", "prior", "terms"], 3, 20000, seed % 3
    chain = Chain([pick([4, 8, 12, 32]) for _ in range(4)], [True] * 4, 12, [pick(kinds) for _ in range(4)], [pick(kinds[1:]) for _ in range(4)], seed = seed, tied = pick([True, False]))
    n, V = chain.n, chain.K if own == 0 else chain.K + 2
    ids, given = None if own == 0 else some_slots(chain, B if own == 2 else 1, V, seed), chain.tensors(1 if seed % 4 == 3 else B, seed)
    cc, exact = satisfiable(lambda k: random_automaton(V, 1200, V, 100 * seed + k, dead = 0.1), chain, V, given, ids, B)
    assert max(cc.backend.width_per_boundary.tolist()[:-1]) > 64
    x = exact.some(seed)
    with opened(cc, precision = "fp32", **inputs(given, ids)) as d:
        for ends in ([0] * 3, [1] * 3, [0, 1, 2], [3, 2, 1], [0] * 3):
            missing = torch.arange(n)[None] >= torch.tensor(ends)[:, None]
            exact.check(d.sample(x, missing, num_samples = S), x, missing)
    if own == 0:
        Exact(chain, exact.dfa, V).check(cc.sample(num_samples = S)[None])


@pytest.mark.parametrize("targets", [[0], [1], [3], [0, 3], [1, 2], [2, 3]])
def test_some_variables_alone(targets, weights):
    """Those that are not asked for are summed over: the others come as often as in all strings together."""
    chain, B, S = Chain([16, 8, 64, 12, 32], [True, True, False, True, True], 8, ["prior", "rank", "plain", "terms", "rank"], ["terms"] * 5, seed = 3), 3, 20000
    n, V, m = chain.n, 10, len(targets)
    ids, given = some_slots(chain, B, V, 1), chain.tensors(B, 1)
    cc, exact = satisfiable(lambda k: random_automaton(V, 6, 5, k, dead = 0.2), chain, V, given, ids, B)
    x, others = exact.some(1), [t for t in range(n) if t not in targets]
    of = (exact.code[:, None] // V ** torch.tensor(targets) % V * V ** torch.arange(m)).sum(1)
    with opened(cc, precision = "fp32", **inputs(given, ids)) as d:
        for observed in ([], [others[0]], [others[-1]]):
            missing = torch.ones(B, n, dtype = torch.bool)
            missing[:, observed] = False
            out = d.sample(x, missing, targets = targets, num_samples = S).cpu()
            for t in others:
                assert (out[:, :, t] == (x[:, None, t] if t in observed else -1)).all()
            for b in range(B):
                p = torch.zeros(V ** m, dtype = torch.double).index_add_(0, of, exact.given(b, x[b], missing[b])[exact.code])
                as_likely_as(frequencies(out[b][:, targets], m, V), p)


def test_rows_of_all_kinds(weights):
    """Rows of a call that observe different variables, nothing or everything, that nothing is wanted of, and that no string goes with: the last ones are as they were given."""
    chain, B, S = Chain([16, 8, 32, 12], [True] * 4, 8, ["prior", "rank", "plain", "terms"], ["terms"] * 4, seed = 4), 8, 20000
    n, V = chain.n, 10
    ids, given = some_slots(chain, B, V, 2), chain.tensors(B, 2)
    cc, exact = satisfiable(lambda k: random_automaton(V, 6, 5, k, dead = 0.25), chain, V, given, ids, B)
    x, missing = exact.some(2), torch.ones(B, n, dtype = torch.bool)
    for b, some in enumerate([[], [0, 2], [n - 1], [1, 2], list(range(n)), [0], [0], [1]]):
        missing[b, some] = False
    x[6, 0] = next(v for v in range(V) if v not in ids[6, 0].tolist())                                  # (a token that is in none of its slots)
    x[7, 1] = next(v for v in range(V) if v not in ids[7, 1].tolist())
    wanted = missing.clone()
    wanted[5] = False
    with opened(cc, precision = "fp32", **inputs(given, ids)) as d:
        for _ in range(2):
            out = d.sample(x, missing, targets = wanted, num_samples = S, mask_id = -7).cpu()
            for b in range(4):
                as_likely_as(frequencies(out[b], n, V), exact.given(b, x[b], missing[b]))
            assert (out[4] == x[4]).all()
            for b in (5, 6, 7):
                assert (out[b] == torch.where(missing[b], -7, x[b])).all()


@pytest.mark.parametrize("gap", [40.0, 88.0, 130.0, 400.0])
@pytest.mark.parametrize("where", ["emission", "transition", "both", "prior"])
def test_sums_that_lie_far_apart(gap, where, weights):
    """What the constraint or the evidence leaves may weigh hundreds of nats less than the rest, by the tokens, or by latents that every accepted string goes through though the sums above them all but rule them out: the strings that are left
    come as often as they should beside each other."""
    chain, B, S = Chain([16, 16, 8, 64], [True] * 4, 8, ["prior" if where == "prior" else k for k in ("plain", "prior", "rank", "terms")], ["terms"] * 4, seed = 5), 3, 20000
    V = chain.K
    dfa = jc.Not(jc.DFA.contains([[k] for k in range(3, V)], V)).automaton()                            # (tokens 0, 1, 2 alone)
    given, step = chain.tensors(B, 3, scale = 0.8), torch.tensor([1.0, 0.31, 0.77], device = DEV)
    for up, table, _ in chain.levels:
        if where == "prior":
            given[up][2][:, 1::2] = -gap * step[:, None]                                                # (the odd latents')
            A, D = given[table][2], given[table][3]
            A[:, :, 0], D[:, 0, :] = 0.0, 0.0
            A[:, ::2, 0], D[:, 0, :3] = 1.0, -4 * gap * step[:, None]                                   # (the tokens, under the others)
            continue
        if where != "transition":
            A, D = given[table][2], given[table][3]                                                     # (the second term: a column a slot)
            A[:, :, 0], D[:, 0, :] = 1.0, 0.0
            D[:, 0, :3] = -gap * step[:, None] * torch.tensor([1.0, 0.9, 1.1], device = DEV)
        if where != "emission" and up in given:
            A, D = given[up][-3 if up.parameterization.child_log_prior else -2], given[up][-2 if up.parameterization.child_log_prior else -1]
            A[:, :, 0], D[:, 0, :] = 1.0, 0.0
            A[:, ::2, 0] = 0.5
            D[:, 0, 1::2] = -gap * step[:, None]
    exact, g = Exact(chain, dfa, V, given, None, B), torch.Generator().manual_seed(1)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **inputs(given, None)) as d:
        for share in (1.0, 0.6, 0.6):
            x, missing = exact.some(int(share * 10)), torch.rand(B, chain.n, generator = g) < share
            exact.check(d.sample(x, missing, num_samples = S), x, missing)


@pytest.mark.parametrize("K", [100, 1024])
def test_many_slots(K, weights):
    """A move of hundreds of slots: tokens as often as the conditional says, of a class each of every size."""
    chain, B, S = Chain([32, 8, 64], [True] * 3, K, ["prior", "rank", "terms"], ["terms", "rank", "rank"], seed = 6), 2, 60000
    V = 2 * K
    ids, given = some_slots(chain, B, V, 3), chain.tensors(B, 3)
    dfa = random_automaton(V, 9, 40, 0, dead = 0.3)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **inputs(given, ids)) as d:
        x = d.sample().cpu()
        assert accepted(dfa, x).all()
        for t in range(3):
            missing = torch.arange(3)[None].expand(B, 3) != (t + 1) % 3
            want = d.conditional(x, missing, targets = [t]).double().exp().cpu()
            out = d.sample(x, missing, num_samples = S).cpu()
            assert accepted(dfa, out.reshape(-1, 3)).all()
            for b in range(B):
                as_likely_as(torch.bincount(out[b, :, t], minlength = V).double(), want[b])


@pytest.mark.parametrize("K, V, states", [(300, 300, 1511), (512, 700, 3001)])
def test_columns_of_hundreds_of_moves(K, V, states, reached, weights, all_of_it):                       # noqa: F811
    """Under a wide automaton, more of them than a warp looks at at once: tokens as often as the conditional says, wherever the class of each leads."""
    chain, B, S = Chain([32, 8, 64], [True] * 3, K, ["prior", "rank", "terms"], ["terms", "rank", "rank"], seed = 12), 2, 60000
    ids, given = None if K == V else some_slots(chain, B, V, 6), chain.tensors(B, 6)
    g = torch.Generator().manual_seed(4)
    delta = (7 * torch.arange(states)[:, None] + 5 * torch.arange(V)[None] + 1) % states                # (every class of a state's leads to another one)
    dfa = jc.DFA(V, torch.randperm(V, generator = g), delta, 0, (torch.rand(states, generator = g) < 0.6).nonzero()[:, 0].tolist())
    cc = jc.compile(dfa, chain.pc)
    with opened(cc, precision = "fp32", **inputs(given, ids)) as d:
        x = d.sample().cpu()
        for t in range(3):
            missing = torch.arange(3)[None].expand(B, 3) >= t
            want = d.conditional(x, missing, targets = [t]).double().exp().cpu()
            out = d.sample(x, missing, num_samples = S).cpu()
            assert accepted(dfa, out.reshape(-1, 3)).all()
            for b in range(B):
                as_likely_as(torch.bincount(out[b, :, t], minlength = V).double(), want[b])


def test_between_other_questions():
    """Draws leave what a session's other questions answer as it is, and these leave the draws; after ``reset`` they are of the parameters as they are then. The same seeds, the same strings, whatever came between."""
    chain, B, S = Chain([16, 8, 32, 12], [True] * 4, 8, ["prior", "rank", "plain", "terms"], ["terms"] * 4, seed = 8), 3, 20000
    n, V = chain.n, 10
    ids, given = some_slots(chain, B, V, 4), chain.tensors(B, 4)
    cc, exact = satisfiable(lambda k: random_automaton(V, 6, 5, k, dead = 0.2), chain, V, given, ids, B)
    x = exact.some(3)
    missing = torch.ones(B, n, dtype = torch.bool)
    missing[0, [1, 3]] = missing[1, 0] = False
    with opened(cc, precision = "fp32", **inputs(given, ids)) as d:
        for round_ in range(3):
            before = d.conditional(x, missing, targets = [2]).clone()
            random.seed(round_)
            out = d.sample(x, missing, num_samples = S)
            exact.check(out, x, missing)
            assert torch.equal(before, d.conditional(x, missing, targets = [2]))
            exact.check(d.sample(x, torch.ones(B, n, dtype = torch.bool), num_samples = S))
            random.seed(round_)
            assert torch.equal(out, d.sample(x, missing, num_samples = S))
            assert not torch.equal(out, d.sample(x, missing, num_samples = S))
            if round_ == 1:
                with torch.no_grad():
                    torch.manual_seed(round_)
                    chain.pc.params.mul_(torch.exp(torch.randn_like(chain.pc.params)))
                d.reset()
                exact = Exact(chain, exact.dfa, V, given, ids, B)


def test_the_same_strings_either_way():
    """A call's strings are by its seed, however the slots' weights lie."""
    chain, B = Chain([64, 32, 64, 16, 64], [True, True, False, True, True], 40, ["prior", "rank", "plain", "terms", "prior"], ["terms"] * 5, seed = 11), 3
    ids, given = some_slots(chain, B, 60, 5), chain.tensors(B, 5)
    mod, x, missing = get_chain_module(), torch.zeros(B, 4, dtype = torch.long), torch.ones(B, 4, dtype = torch.bool)
    with opened(jc.compile(random_automaton(60, 9, 12, 1, dead = 0.2), chain.pc), precision = "fp32", **inputs(given, ids)) as d:
        for each in (1, 7, 1000):
            out = []
            for turn_from in (0, 1 << 40):
                was = mod.turn_from(turn_from)
                random.seed(each)
                out.append(d.sample(x, missing, num_samples = each))
                mod.turn_from(was)
            assert (out[0] >= 0).all() and torch.equal(*out)


def test_what_a_call_holds():
    """The strings alone."""
    chain, B = Chain([64] * 6, [True] * 6, 64, ["prior"] * 6, ["terms"] * 6, seed = 9), 4
    ids, given = some_slots(chain, B, 90, 4), chain.tensors(B, 4)
    with opened(jc.compile(random_automaton(90, 9, 8, 0, dead = 0.2), chain.pc), precision = "fp32", **inputs(given, ids)) as d:
        torch.cuda.synchronize()
        some = d.sample(num_samples = None)
        held = torch.cuda.memory_allocated()
        for _ in range(20):
            some = d.sample(num_samples = None)                                                         # (one a row: these too)
        assert torch.cuda.memory_allocated() == held
        out = d.sample(torch.zeros(B, 6, dtype = torch.long), torch.ones(B, 6, dtype = torch.bool), num_samples = 500)                                                                       # (what several are drawn by: once)
        held = torch.cuda.memory_allocated() - (out.numel() * 8 + 511) // 512 * 512
        for _ in range(20):
            out = d.sample(torch.zeros(B, 6, dtype = torch.long), torch.ones(B, 6, dtype = torch.bool), num_samples = 500)
        assert torch.cuda.memory_allocated() - held == out.numel() * 8 // 512 * 512 + (512 if out.numel() * 8 % 512 else 0)

"""
Strings drawn under a session's soft evidence by kernels of their own (``kernels/c/weighed.cuh``, :mod:`pyjuice.constraints.inference.dfa_exact.queries.weighed`): every string there is against its probability, which the circuit itself says
under the same weights -- of every token, of the first ones, of candidates, under a value mask; a row's own or everyone's; whatever is observed --, along chains under automata of few columns, of many and of more than sweeps take, and in other
circuits; classes of thousands of tokens; the rows of a call; what a session's other questions leave and find.
"""
import random

import pytest
import torch

import pyjuice.constraints as jc
import pyjuice.nodes.distributions as dists
from pyjuice.constraints.inference.dfa_exact import backend as backends
from pyjuice.constraints.inference.dfa_exact.queries import prefix, weighed, wide

from .conftest import opened
from .prefix_test import DEV, random_automaton
from .sample_test import KINDS, as_likely_as, every_string, frequencies

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU")
WEIGHTS = ["every token", "the first ones", "candidates", "a mask"]
CHAINS = {"hmm", "hmm_untied", "hmm_block_sparse"}


@pytest.fixture(autouse = True)
def seeded(request):
    random.seed(request.node.name)


@pytest.fixture
def kernels_alone(monkeypatch):
    """No other way serves."""
    def none(*args, **kwargs):
        raise AssertionError("drawn one after the other")
    monkeypatch.setattr("pyjuice.constraints.decoder.in_turn", none)
    monkeypatch.setattr("pyjuice.constraints.draws.in_turn", none)


@pytest.fixture
def by_rows(monkeypatch):
    """A chain's rows are drawn from one after another, as every other circuit's, not all together by the sweeps that take gates."""
    monkeypatch.setattr(prefix.Chain, "gated", lambda self: None)


@pytest.fixture(params = ["few, together", "many, together", "few", "many", "states"])
def told_by(request, monkeypatch):
    """What a chain's kernels are told of the automaton: its few columns, or its many (all rows "together", or one after another), its states."""
    by, *together = request.param.split(", ")
    if by == "few":
        monkeypatch.setattr(prefix, "NARROW", 256)
    else:
        monkeypatch.setattr(prefix, "by_columns", lambda *args: None)
    if by == "states":
        monkeypatch.setattr(wide, "COLUMNS", 0)
    elif not together:
        request.getfixturevalue("by_rows")
    return "together" if together else by


@pytest.fixture(params = ["kept apart", "as others"])
def single(request, monkeypatch):
    """Whether classes of one token have no masses, and their tokens are asked for instead: as where most classes are such."""
    monkeypatch.setattr(backends, "ENUMERATE_MIN_FRACTION", 0.0 if request.param == "kept apart" else 2.0)
    return request.param == "kept apart"


def weights_of(kind, B, n, V, seed = 0, spread = 1.5):
    """A session's inputs, and what the circuit itself is given for the probability of a string (a value mask: every token counts)."""
    g = torch.Generator().manual_seed(seed)
    draw = lambda *size: (torch.randn(*size, generator = g) * spread).to(DEV)
    if kind == "candidates":
        K = max(2, 2 * V // 3)
        ids = torch.stack([torch.stack([torch.randperm(V, generator = g)[:K] for _ in range(n)]) for _ in range(B)]).to(DEV)
        given = dict(categorical_evidence_logp = draw(B, n, K), soft_evidence_cat_ids = ids)
        return given, given
    given = dict(categorical_evidence_logp = draw(B, n, V - 1 if kind == "the first ones" else V))
    given["categorical_evidence_logp"][:, 1 % n, 0] = -float("inf")                                                            # (a token that weighs nothing)
    if kind != "a mask":
        return given, given
    return given | dict(soft_evidence_value_mask = torch.zeros(B, n, dtype = torch.bool, device = DEV)), given | dict(soft_evidence_value_mask = torch.ones(B, n, dtype = torch.bool, device = DEV))


class Every:
    """Every string of ``n`` tokens, by its number, and its probability if an automaton accepts it, a row a sample of the inputs."""

    def __init__(self, pc, dfa, n, V, inputs, batch):
        self.n, self.V, self.x = n, V, every_string(n, V)
        self.code, s = (self.x * V ** torch.arange(n)).sum(1), torch.full((V ** n,), dfa.initial, dtype = torch.long)
        for t in range(n):
            s = dfa.delta[s, dfa.token_class[self.x[:, t]].long()].long()
        self.p = []
        ok, E = dfa.accept[s], inputs["categorical_evidence_logp"]
        if "soft_evidence_cat_ids" not in inputs:                       # (a token past those that have a weight weighs nothing; the circuit itself must not be asked about it)
            ok = ok & (self.x < E.size(2)).all(1)
        for b in range(batch):
            p = []
            for x in self.x[ok].split(1 << 14):
                with torch.no_grad():
                    p.append(pc(x.to(DEV), **{k: v[b][None].expand(len(x), *v.shape[1:]).contiguous() for k, v in inputs.items()}).view(-1).double().cpu().exp())
            self.p.append(torch.zeros(V ** n, dtype = torch.double).index_add_(0, self.code[ok], torch.cat(p)))

    def given(self, b, x, missing):
        fits = ((self.x == x) | missing).all(1)
        return torch.where(torch.zeros(self.V ** self.n, dtype = torch.bool).index_fill_(0, self.code[fits], True), self.p[b], 0.0)

    def some(self, b, seed = 0):
        """A string that is likely enough under row b's."""
        code = int(torch.multinomial(self.p[b], 1, generator = torch.Generator().manual_seed(seed)))
        return (code // self.V ** torch.arange(self.n)) % self.V

    def check(self, out, b, x, missing):
        as_likely_as(frequencies(out, self.n, self.V), self.given(b, x, missing))


def case(build_pc, kind, V, inputs, exact, batch, seed = 0, **automaton):
    """A circuit and the first of some automata under which every row has a string: ``(the constrained circuit, every string's probability)``."""
    n = KINDS[kind]
    pc = build_pc(kind, n, V, perturbation = 4.0, precision = "fp32", input_dist = dists.SoftEvidenceCategorical)
    for k in range(20):
        cc = jc.compile(dfa := random_automaton(V, **(dict(S = 7, C = 4, dead = 0.15) | automaton), seed = seed + k), pc)
        if cc.backend.satisfiable:
            every = Every(pc, dfa, n, V, exact, batch)
            if all(p.sum() > 0 for p in every.p):
                return cc, every
    raise AssertionError("none")


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("weights", WEIGHTS)
@pytest.mark.parametrize("kind", ["hmm", "hmm_untied", "hmm_block_sparse"])
def test_along_a_chain(kind, weights, shared, told_by, single, build_pc, kernels_alone):
    """Evidence anywhere, twice each: by what the first call leaves, and by rows of their own."""
    n, V, S, B = KINDS[kind], 5, 20000, 3
    size = 1 if shared else B
    inputs, exact = weights_of(weights, size, n, V)
    cc, every = case(build_pc, kind, V, inputs, exact, size)
    assert (cc.backend.token_classes.num_enumerated > 0) == single and cc.backend.token_classes.num_stored > 0
    x = torch.stack([every.some(0 if shared else b, b) for b in range(B)])
    with opened(cc, **inputs) as d:
        for observed in ([], [1], [0, n - 1], list(range(n - 1)), []):
            missing = torch.ones(B, n, dtype = torch.bool)
            missing[:, observed] = False
            if weights == "a mask":                                     # (what it leaves free is drawn; a session of its own for what is observed)
                continue
            for _ in range(2):
                out = d.sample(x, missing, num_samples = S)
                for b in range(B):
                    every.check(out[b], 0 if shared else b, x[b], missing[b])
    if weights == "a mask":
        for observed in ([], [1], [0, n - 1]):
            mask = inputs["soft_evidence_value_mask"].clone()
            mask[:, observed] = True
            with opened(cc, **(inputs | dict(soft_evidence_value_mask = mask))) as d:
                out = d.sample(x[:size], torch.zeros(size, n, dtype = torch.bool), num_samples = S)
                for b in range(size):
                    every.check(out[b], b, x[b], ~mask[b].cpu())


@pytest.mark.parametrize("weights", ["every token", "candidates"])
@pytest.mark.parametrize("kind", sorted(set(KINDS) - CHAINS))
def test_other_circuits(kind, weights, build_pc):
    """Trees and circuits that split an interval in many ways, by kernels of their own where they take the circuit, or one variable after another."""
    n, V, S, B = KINDS[kind], 4, 20000, 2
    inputs, exact = weights_of(weights, B, n, V, seed = 1)
    cc, every = case(build_pc, kind, V, inputs, exact, B, seed = 50)
    x = torch.stack([every.some(b, b) for b in range(B)])
    with opened(cc, **inputs) as d:
        for observed in ([], [2], [0, n - 1]):
            missing = torch.ones(B, n, dtype = torch.bool)
            missing[:, observed] = False
            out = d.sample(x, missing, num_samples = S if (d.cc.backend.prefixes or d.cc.backend.regions) is not None else 1500)
            for b in range(B):
                every.check(out[b], b, x[b], missing[b])
        assert (d._weighed is not None and len(d._weighed.rows) > 0) == ((cc.backend.prefixes or cc.backend.regions) is not None)


def test_which_circuits_take_the_kernels(build_pc):
    takes = {}
    for kind, n in KINDS.items():
        be = jc.compile(random_automaton(4, 6, 3, 1, dead = 0.1), build_pc(kind, n, 4, precision = "fp32", input_dist = dists.SoftEvidenceCategorical)).backend
        takes[kind] = (be.prefixes or be.regions) is not None
    assert all(takes[k] for k in ("hmm", "hmm_untied", "hmm_block_sparse", "left_linear", "pd", "hand_left")), takes


@pytest.mark.parametrize("weights", ["every token", "candidates"])
def test_classes_of_thousands_of_tokens(weights, told_by, single, build_pc, kernels_alone):
    """Every token as often as the session's own conditional says: classes of one token, of a few, of most."""
    n, V, S = 3, 9000, 300000
    g = torch.Generator().manual_seed(3)
    pc = build_pc("hmm", n, V, perturbation = 2.0, precision = "fp32", input_dist = dists.SoftEvidenceCategorical)
    dfa = random_automaton(V, 6, 9, 11, dead = 0.1)
    of = torch.multinomial(torch.tensor([70.0, 20.0, 5.0, 3.0, 1.0, 0.5, 0.2, 0.0, 0.0]), V, replacement = True, generator = g)
    of[17], of[8000] = 7, 8                                             # (two classes of one token)
    dfa = jc.DFA(V, of, dfa.delta, dfa.initial, dfa.accept)
    if weights == "candidates":
        ids = torch.stack([torch.randperm(V, generator = g)[:3000] for _ in range(n)])[None].to(DEV)
        inputs = dict(categorical_evidence_logp = (torch.randn(1, n, 3000, generator = g) * 2).to(DEV), soft_evidence_cat_ids = ids)
    else:
        inputs = dict(categorical_evidence_logp = (torch.randn(1, n, V, generator = g) * 2).to(DEV))
    cc = jc.compile(dfa, pc)
    assert cc.backend.token_classes.num_enumerated == (2 if single else 0)
    with opened(cc, **inputs) as d:
        x = d.sample(num_samples = 1).cpu()
        assert dfa.accepts(x[0].tolist())
        for t in range(n):
            missing = torch.arange(n)[None] == t
            out = d.sample(x, missing, num_samples = S)[0]
            as_likely_as(torch.bincount(out[:, t].cpu(), minlength = V).double(), d.conditional(x, missing, targets = [t], precision = "fp32")[0].double().exp().cpu())


def test_weights_that_lie_far_apart(told_by, build_pc, kernels_alone):
    """Every token that the constraint allows weighs a hundred nats less than one that it does not, at every position: what is left comes as often as it should beside each other. (The masses of classes reach some 130 nats down from the best token.)"""
    n, V, S = KINDS["hmm"], 5, 40000
    g = torch.Generator().manual_seed(4)
    E = torch.randn(1, n, V, generator = g) - torch.tensor([0.0, 100.0, 101.0, 99.0, 104.0])
    inputs = dict(categorical_evidence_logp = E.to(DEV))
    pc = build_pc("hmm", n, V, perturbation = 4.0, precision = "fp32", input_dist = dists.SoftEvidenceCategorical)
    c = jc.Not(jc.DFA.contains([[0]], V)).automaton()                                                                        # (never the token that weighs the most)
    logp, x = [], every_string(n, V)
    ok = (x != 0).all(1)
    with torch.no_grad():
        logp = pc(x.to(DEV), categorical_evidence_logp = E.to(DEV).expand(len(x), -1, -1).contiguous()).view(-1).double().cpu()
    p = torch.where(ok, (logp - logp[ok].max()).exp(), 0.0)
    with opened(jc.compile(c, pc), **inputs) as d:
        code = (x * V ** torch.arange(n)).sum(1)
        as_likely_as(frequencies(d.sample(num_samples = S), n, V), torch.zeros(V ** n, dtype = torch.double).index_add_(0, code, p))


def test_the_rows_of_a_call(told_by, build_pc, kernels_alone):
    """Rows under weights of their own that observe different variables, nothing or everything, that nothing is wanted of, or that no string goes with; and rows alike."""
    n, V, S, B = KINDS["hmm"], 5, 20000, 6
    inputs, exact = weights_of("every token", B, n, V, seed = 5)
    cc, every = case(build_pc, "hmm", V, inputs, exact, B, seed = 80)
    x, missing = torch.stack([every.some(b, b) for b in range(B)]), torch.ones(B, n, dtype = torch.bool)
    for b, some in enumerate([[], [0, 2], [n - 1], list(range(n)), [1], [0]]):
        missing[b, some] = False
    wanted = missing.clone()
    wanted[4] = False
    bad = next(v for v in range(V) if every.given(5, torch.cat([torch.tensor([v]), x[5, 1:]]), missing[5]).sum() == 0) if any(
        every.given(5, torch.cat([torch.tensor([v]), x[5, 1:]]), missing[5]).sum() == 0 for v in range(V)) else None
    if bad is not None:
        x[5, 0] = bad
    with opened(cc, **inputs) as d:
        for _ in range(2):
            out = d.sample(x, missing, targets = wanted, num_samples = S, mask_id = -3).cpu()
            for b in range(3):
                every.check(out[b], b, x[b], missing[b])
            assert (out[3] == x[3]).all() and (out[4] == torch.where(missing[4], -3, x[4])).all()
            assert bad is None or (out[5] == torch.where(missing[5], -3, x[5])).all()
        assert d.sample().shape == (B, n)
    one = {k: v[:1] for k, v in inputs.items()}
    with opened(cc, **one) as d:                                        # (rows alike share what is made for one)
        x = x[[0, 1, 0, 1]]
        some = torch.ones(4, n, dtype = torch.bool)
        some[1, 2] = some[3, 2] = False
        x[3] = x[1]
        out = d.sample(x, some, num_samples = S)
        assert d._weighed is None if told_by == "together" else len(d._weighed.rows) == 2
        for b in range(4):
            every.check(out[b], 0, x[b], some[b])


def test_many_rows(monkeypatch, build_pc, by_rows):
    """One variable after another, where that takes less, of a string each; not under a value mask, by which that would not do."""
    n, V, S, B = KINDS["hmm"], 4, 1500, 3
    inputs, exact = weights_of("every token", B, n, V, seed = 6)
    cc, every = case(build_pc, "hmm", V, inputs, exact, B, seed = 90)
    monkeypatch.setattr(weighed, "TURN", 0.5)                           # (of 3 rows, not of one)
    x, missing = torch.zeros(B, n, dtype = torch.long), torch.ones(B, n, dtype = torch.bool)
    with opened(cc, **inputs) as d:
        out = torch.stack([d.sample(x, missing) for _ in range(S)], 1)
        assert not d._weighed.rows
        for b in range(B):
            every.check(out[b], b, x[b], missing[b])
        out = d.sample(x, missing, num_samples = 20000)
        assert len(d._weighed.rows) == B
        for b in range(B):
            every.check(out[b], b, x[b], missing[b])
    masked, exact = weights_of("a mask", B, n, V, seed = 6)
    cc, every = case(build_pc, "hmm", V, masked, exact, B, seed = 90)
    with opened(cc, **masked) as d:
        out = d.sample(x, ~missing, num_samples = 20000)
        for b in range(B):
            every.check(out[b], b, x[b], missing[b])
        monkeypatch.setattr(weighed.Strings, "draw", lambda *args, **kwargs: None)
        with pytest.raises(NotImplementedError, match = "soft_evidence_value_mask"):
            d.sample(x, ~missing)
        assert d.sample(x, ~missing, targets = [1]).shape == (B, n)


def test_between_other_questions(told_by, build_pc, kernels_alone):
    """Draws leave what a session's other questions answer as it is, and these leave the draws; after ``reset`` they are of the parameters as they are then. The same seeds, the same strings."""
    n, V, S = KINDS["hmm"], 5, 20000
    inputs, exact = weights_of("candidates", 1, n, V, seed = 7)
    cc, every = case(build_pc, "hmm", V, inputs, exact, 1, seed = 30)
    x, missing = every.some(0)[None], torch.ones(1, n, dtype = torch.bool)
    missing[0, 1] = False
    with opened(cc, **inputs) as d:
        for round_ in range(2):
            before = d.conditional(x, missing, targets = [2]).clone()
            random.seed(round_)
            out = d.sample(x, missing, num_samples = S)
            every.check(out[0], 0, x[0], missing[0])
            assert torch.equal(before, d.conditional(x, missing, targets = [2]))
            random.seed(round_)
            assert torch.equal(out, d.sample(x, missing, num_samples = S))
            if round_ == 0:
                pc = cc.pc
                with torch.no_grad():
                    torch.manual_seed(1)
                    for layer in pc.input_layer_group:
                        layer.params.mul_(torch.exp(torch.randn_like(layer.params)))
                        layer.params.div_(layer.params.view(-1, V).sum(1, keepdim = True).expand(-1, V).reshape(layer.params.shape))
                d.reset()
                every = Every(pc, cc.constraint, n, V, exact, 1)


def test_what_a_session_keeps(build_pc, by_rows):
    """The rows' values, as many as there is room for; and nothing of them stays when it ends."""
    n, V = KINDS["hmm"], 30
    inputs, _ = weights_of("every token", 8, n, V, seed = 8)
    cc = jc.compile(random_automaton(V, 9, 8, 2, dead = 0.1), build_pc("hmm", n, V, precision = "fp32", input_dist = dists.SoftEvidenceCategorical))
    with opened(cc, **inputs) as d:
        d.sample()
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated()
    with opened(cc, **inputs) as d:
        d.sample()
        most = torch.cuda.memory_allocated()
        assert len(d._weighed.rows) == 8
        for _ in range(10):
            d.sample()
        assert torch.cuda.memory_allocated() == most > held
        each = max(bytes for _, bytes in d._weighed.rows.values())
        d._weighed.room = 3 * each
        d._weighed.rows.clear()
        for _ in range(3):
            assert (d.sample() >= 0).all()
        assert 1 < len(d._weighed.rows) <= 4
    assert each > 0 and torch.cuda.memory_allocated() == held
    with opened(cc, memory_budget = 1, **inputs) as d:                  # (no room for a row's: another way has to)
        assert (d.sample() >= 0).all() and not d._weighed.rows and not d._weighed.weights.given

"""
``cc.sample`` and ``decoder.sample``: what they take and give, on circuits of every kind and under a session's per-sample inputs, whichever way draws the strings -- against the probability of every string there is
(``draws_test.py``: the kernels that draw a plain chain's).
"""
import itertools
import math
import random

import pytest
import torch

import pyjuice.constraints as jc
import pyjuice.nodes.distributions as dists
from pyjuice.constraints import draws

from .conftest import opened
from .blockscale_test import CHILD_GATES, NODE_GATES, make_gates
from .lowrank_test import FORMS, make_tensors

V, DEV = 3, torch.device("cuda:0")
KINDS = {"hmm": 6, "hmm_untied": 6, "hmm_block_sparse": 6, "left_linear": 6, "pd": 6, "pd_prod_dominated": 6, "pd_blockified": 6, "hand": 5, "hand_permuted": 5, "hand_unit": 4, "hand_left": 5, "hand_shared": 4}


def every_string(n, V):
    return torch.tensor(list(itertools.product(range(V), repeat = n)))


def as_likely_as(counts, p):
    """Whether counts are of draws from ``p`` (float64): none of what cannot be, the most unlikely count no more so than one of so many should be (the tails of a Poisson number), chi square as large as it should."""
    total, some = counts.sum(), p > 0
    assert counts[~some].sum() == 0
    lam, k = (p / p.sum() * total)[some], counts[some]
    tail = torch.minimum(torch.special.gammainc(k.clamp(min = 1e-9), lam), torch.special.gammaincc(k + 1, lam)).min()
    assert float(tail) * 2 * lam.numel() > 1e-5
    often = lam >= 8
    k, lam = (torch.cat([v[often], v[~often].sum()[None]]) for v in (k, lam))
    k, lam = k[lam > 0], lam[lam > 0]
    assert ((k - lam) ** 2 / lam).sum() < lam.numel() + 5 * math.sqrt(2 * lam.numel()) + 5


def frequencies(out, n, V):
    return torch.bincount((out.reshape(-1, n).cpu() * V ** torch.arange(n)).sum(1), minlength = V ** n).double()


def constraint():
    return jc.DFA.contains([[0, 1, 1], [2, 0]], V) & jc.Not(jc.DFA.contains([[2, 2]], V))


class All:
    """Every string of ``n`` tokens, by its number: whether it satisfies the constraint, and its probability then, a row a sample of the inputs."""

    def __init__(self, pc, c, n, inputs = None, batch = 1):
        self.n, self.x = n, every_string(n, V)
        self.code = (self.x * V ** torch.arange(n)).sum(1)
        self.ok = torch.tensor([c.accepts(s) for s in self.x.tolist()])
        row = lambda t, b: t[b if t.size(0) > 1 else 0][None].expand(self.x.size(0), *t.shape[1:]).contiguous()
        self.p = []
        for b in range(batch):
            of = {k: {ns: tuple(row(t, b) for t in v) if isinstance(v, tuple) else row(v, b) for ns, v in given.items()} if isinstance(given, dict) else row(given, b) for k, given in (inputs or {}).items()}
            with torch.no_grad():
                p = pc(self.x.to(DEV), **of).view(-1).double().cpu().exp() * self.ok
            self.p.append(torch.zeros(V ** n, dtype = torch.double).index_add_(0, self.code, p))

    def given(self, data, missing, b = 0):
        """... of those alone that agree with a row of evidence."""
        fits = ((self.x == data.cpu()) | missing.cpu()).all(1)
        return torch.where(torch.zeros(V ** self.n, dtype = torch.bool).index_fill_(0, self.code[fits], True), self.p[b], 0.0)


@pytest.fixture(autouse = True)
def seeded(request):
    random.seed(request.node.name)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_circuits_of_every_kind(kind, build_pc):
    n, S = KINDS[kind], 4000
    pc, c = build_pc(kind, n, V, perturbation = 4.0), constraint()
    cc, every = jc.compile(c, pc), All(pc, c, n)
    good = every.x[every.ok][torch.randperm(int(every.ok.sum()), generator = torch.Generator().manual_seed(1))[:2]]
    missing = torch.ones(2, n, dtype = torch.bool)
    missing[0, 0] = missing[1, n - 2] = False
    as_likely_as(frequencies(cc.sample(num_samples = S), n, V), every.p[0])
    with cc.decoder() as decoder:
        as_likely_as(frequencies(decoder.sample(num_samples = S), n, V), every.p[0])
        out = decoder.sample(good, missing, num_samples = S)
        for b in range(2):
            as_likely_as(frequencies(out[b], n, V), every.given(good[b], missing[b]))


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("what", ["gates", "low rank", "soft evidence", "soft evidence and gates"])
@pytest.mark.parametrize("kind", ["hmm", "hand"])
def test_per_sample_inputs(kind, what, shared, build_pc):
    """Row ``b`` under row ``b``'s inputs, or all under the same."""
    n, S, B = KINDS[kind], 2500, 3
    size, options = 1 if shared else B, {}
    if what == "low rank":
        options["gates"] = dict(make = FORMS[next(iter(FORMS))])
    elif what != "soft evidence":
        options["gates"] = dict(child_gate = CHILD_GATES["fine"], node_gate = NODE_GATES["block"])
    if "soft" in what:
        options["input_dist"] = dists.SoftEvidenceCategorical
    pc, c = build_pc(kind, n, V, perturbation = 4.0, precision = "fp32", **options), constraint()
    inputs = {}
    if what == "low rank":
        inputs["sum_external_params"] = make_tensors(pc, size)
    elif "gates" in what:
        inputs["sum_external_params"] = make_gates(pc, size)
    if "soft" in what:
        inputs["categorical_evidence_logp"] = (torch.randn(size, n, V, generator = torch.Generator().manual_seed(2)) * 1.5).to(DEV)
    every = All(pc, c, n, inputs, size)
    good = every.x[every.ok][:B]
    missing = torch.ones(B, n, dtype = torch.bool)
    missing[:, 1] = False
    with opened(jc.compile(c, pc), **inputs) as decoder:
        out = decoder.sample(good, missing, num_samples = S)
        for b in range(B):
            as_likely_as(frequencies(out[b], n, V), every.given(good[b], missing[b], 0 if shared else b))
        assert decoder.sample(num_samples = 7).shape == (B, 7, n)        # (it goes on from the evidence it has)
        decoder.reset()
        if shared:
            assert decoder.sample(num_samples = 7).shape == (7, n) and decoder.sample().shape == (1, n)
        else:                                                           # (one under each)
            rows = torch.stack([decoder.sample() for _ in range(3)])
            assert rows.shape == (3, B, n) and decoder.sample(num_samples = B).shape == (B, n)
            assert all((every.p[b][(rows[:, b].cpu() * V ** torch.arange(n)).sum(1)] > 0).all() for b in range(B))
            with pytest.raises(ValueError, match = "per-sample inputs are of 3 samples"):
                decoder.sample(num_samples = 7)


@pytest.mark.parametrize("kind", ["hmm", "hand"])
def test_what_it_takes_and_gives(kind, build_pc):
    n = KINDS[kind]
    pc, c = build_pc(kind, n, V), jc.DFA.from_dense(V, [[1, 2, 3], [1, 1, 3], [2, 0, 3], [3, 3, 3]], 0, [1])               # (token 2: no string goes on)
    cc = jc.compile(c, pc)
    good = torch.tensor([x for x in itertools.product(range(2), repeat = n) if c.accepts(x)][:3])
    missing = torch.rand(3, n, generator = torch.Generator().manual_seed(3)) < 0.6
    with cc.decoder(mask_id = 77) as other, pytest.raises(RuntimeError, match = "already has an open decoder"):
        cc.decoder().__enter__()
    for ask in ("circuit", "session"):
        d = cc.decoder() if ask == "session" else None
        sample = cc.sample if d is None else d.__enter__().sample
        out = sample(num_samples = 5)
        assert out.shape == (5, n) and out.dtype == torch.long and out.device == DEV and all(c.accepts(x) for x in out.tolist())
        for data, miss in ((good, missing), (good.to(DEV), missing.to(DEV)), (good.int(), missing), (good.masked_fill(missing, -1), None)):
            out = sample(data, miss)
            assert out.shape == (3, n) and out.device == DEV and torch.equal(out.cpu()[~missing], good[~missing]) and all(c.accepts(x) for x in out.tolist())
        assert sample(good, missing[0]).shape == (3, n) and sample(good, missing, num_samples = 4).shape == (3, 4, n) and sample(good, missing, num_samples = 1).shape == (3, 1, n)
        out = sample(good[:, :2])                                       # prefixes
        assert torch.equal(out[:, :2].cpu(), good[:, :2]) and all(c.accepts(x) for x in out.tolist())
        # some positions alone, however these are told
        every = torch.ones(3, n, dtype = torch.bool)
        for targets in ([1, 2], torch.tensor([1, 2]), torch.tensor([[1, 2], [2, 1], [1, 2]]), torch.arange(n).apply_(lambda t: t in (1, 2)).bool()):
            out = sample(good[:, :1], targets = targets, num_samples = 2)
            assert (out[:, :, 1:3] >= 0).all() and (out[:, :, 3:] == -1).all() and torch.equal(out[:, 0, 0].cpu(), good[:, 0])
        out = sample(good, every, targets = torch.tensor([[0, -1], [-1, -1], [1, 0]]), mask_id = 9)
        assert ((out == 9).cpu() == torch.tensor([[t > 0 for t in range(n)], [True] * n, [t > 1 for t in range(n)]])).all()
        out = sample(good, torch.zeros(n, dtype = torch.bool))          # nothing to draw
        assert torch.equal(out.cpu(), good)
        # a row that no string goes on from is as it was given, the others are drawn
        dead = torch.cat([torch.tensor([[2] + [0] * (n - 1)]), good[:1]])
        out = sample(dead, torch.arange(n)[None] >= 2, num_samples = 3)
        assert torch.equal(out[0].cpu(), torch.tensor([[2, 0] + [-1] * (n - 2)] * 3)) and (out[1] >= 0).all()
        assert sample(good[:0], missing[:0]).shape == (0, n) and sample(good, missing, num_samples = 0).shape == (3, 0, n)
        if d is not None:                                               # (it goes on from that evidence, and after a reset from nothing)
            assert sample(num_samples = 2).shape == (3, 2, n) and sample().shape == (3, n)
            d.reset()
        assert sample(num_samples = 0).shape == (0, n)
        for wrong, kinds, match in (((), dict(), "num_samples"), ((None, missing), dict(num_samples = 2), "without `data`"), ((), dict(num_samples = -1), "number of strings"), ((), dict(num_samples = 1.5), "number of strings"),
                                    ((good[0],), dict(), "must be \\[batch"), ((good, missing), dict(targets = [n]), "must be in"), ((), dict(num_samples = 2, precision = "fp8"), "precision")):
            with pytest.raises((TypeError, ValueError), match = match):
                sample(*wrong, **kinds)
        if d is not None:
            d.__exit__(None, None, None)
    with cc.decoder(mask_id = 77) as d:                                 # (a session's own)
        out = d.sample(torch.where(missing, 77, good), targets = [0])
        assert torch.equal((out == 77).cpu(), missing & (torch.arange(n) > 0))


@pytest.mark.parametrize("kind", ["hmm", "hand"])
def test_seeds(kind, build_pc):
    n = KINDS[kind]
    cc = jc.compile(constraint(), build_pc(kind, n, V))
    with cc.decoder() as decoder:
        for sample in (cc.sample, decoder.sample):
            out = []
            for seed in (1, 1, 2):
                random.seed(seed)
                out.append(torch.cat([sample(num_samples = 40), sample(num_samples = 40)]))
            assert torch.equal(out[0], out[1]) and not torch.equal(out[0], out[2]) and not torch.equal(out[0][:40], out[0][40:])


def test_rows_some_at_a_time(build_pc, monkeypatch):
    """One variable after the other, more strings than a question takes."""
    monkeypatch.setattr(draws, "ROWS", 7)
    n, pc = KINDS["hand"], build_pc("hand", KINDS["hand"], V)
    c = constraint()
    with jc.compile(c, pc).decoder() as decoder:
        good = torch.tensor([x for x in itertools.product(range(V), repeat = n) if c.accepts(x)][:4])
        out = decoder.sample(good[:, :2], num_samples = 5)
        assert torch.equal(out[:, :, :2].cpu(), good[:, None, :2].expand(4, 5, 2)) and all(c.accepts(x) for x in out.view(-1, n).tolist())


def test_a_constraint_nothing_satisfies(build_pc):
    n = KINDS["hmm"]
    cc = jc.compile(jc.DFA.contains([[1, 2]], V) & jc.Not(jc.DFA.contains([[1, 2]], V)), build_pc("hmm", n, V))
    assert (cc.sample(num_samples = 3) == -1).all()
    with cc.decoder() as decoder:
        assert torch.equal(decoder.sample(torch.zeros(2, 3, dtype = torch.long)).cpu(), torch.tensor([[0] * 3 + [-1] * (n - 3)] * 2))

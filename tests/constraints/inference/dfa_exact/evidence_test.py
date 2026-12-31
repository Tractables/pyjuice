"""
A chain's questions under a session's soft evidence by the sweeps that take gates (``queries/weighed.py``, ``kernels/c/evidence.cuh``): against exact float64 sums over latents and automaton states, every row's tokens weighed
as the row says -- weights of every token, of the first ones, or of tokens that they name; of all rows or a row's own; of some variables; under a value mask; beside gates; that rule tokens out, or lie hundreds of nats apart.
"""

import pytest
import torch

import pyjuice.constraints as jc
import pyjuice.nodes.distributions as dists

from .conftest import opened
from .gated_draws_test import by_kernels, evidence, follow  # noqa: F401 (by_kernels: no other way serves)
from .gated_sweep_test import gates_of
from .prefix_test import DEV, INF, Plain, random_automaton, strings
from .sweep_test import Truth, ask, questions
from pyjuice.parameterizations import BlockScale

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU"), pytest.mark.usefixtures("gated_by")]
V = 30


def chain_of(sizes, block, seed = 0, gate = None, some = lambda t: True, tied = True, **options):
    return Plain(sizes, V, block = block, tied = tied, seed = seed, dist = lambda t: dists.SoftEvidenceCategorical if some(t) else dists.Categorical,
                 gate = lambda t: BlockScale(block_size = gate[0] if t else None, ch_block_size = gate[1]) if gate else None, **options)


def weights_of(chain, B, kind, seed, spread = 2.0, out = 0.2, less = 0.0):
    """A session's keywords (``kind``: of "all" tokens, the "first" ones, or "named" ones), a share ``out`` of the weights nothing at all, the others e^``less`` times less at some variables."""
    g, n = torch.Generator(device = DEV).manual_seed(seed), sum(type(leaf.dist) is dists.SoftEvidenceCategorical for leaf in chain.leaves)
    K = {"all": V, "first": 17, "named": 11}[kind]
    E = spread * torch.randn(B, n, K, device = DEV, generator = g) - less * (torch.arange(n, device = DEV) % 2)[None, :, None]
    E[torch.rand(E.shape, device = DEV, generator = g) < out] = -INF
    ids = dict(soft_evidence_cat_ids = torch.rand(B, n, V, device = DEV, generator = g).argsort(2)[:, :, :K]) if kind == "named" else {}
    return dict(categorical_evidence_logp = E, **ids)


def strings_under(chain, given):
    """As :func:`.prefix_test.strings`, but of tokens that weigh something in their row (``given``)."""
    E, ids = given["categorical_evidence_logp"], given.get("soft_evidence_cat_ids")
    on = torch.ones(E.size(0), chain.n, V, dtype = torch.bool)
    for i, t in enumerate(t for t, leaf in enumerate(chain.leaves) if type(leaf.dist) is dists.SoftEvidenceCategorical):
        at = torch.arange(E.size(2)).expand(E.size(0), -1) if ids is None else ids[:, i].cpu()
        on[:, t] = torch.zeros(E.size(0), V, dtype = torch.bool).scatter(1, at, torch.isfinite(E[:, i]).cpu())

    def rows(dfa, B, n, seed):
        g, x = torch.Generator().manual_seed(seed), strings(dfa, B, n, seed)
        to = dfa.live_states()[dfa.delta[:, dfa.token_class].long()]                                       # [states, V]
        for b in range(B):
            s = dfa.initial
            for t in range(n):
                good = (to[s] & on[b % len(on), t]).nonzero()[:, 0]
                if not len(good) or b == B - 1 and t == n - 1:                                             # (the last row: any token at the end)
                    break
                x[b, t] = good[int(torch.randint(len(good), (), generator = g))]
                s = dfa.step(s, int(x[b, t]))
        return x
    return rows


class Rows:
    """The truth of every row by its own weights (``mask``: a value mask [rows, n], or None).

    :ivar possible: of the rows asked about, how many can be, and all"""

    def __init__(self, chain, dfa, given, gates = None, mask = None):
        self.possible = [0, 0]
        E, ids = given.get("categorical_evidence_logp", torch.zeros(1, chain.n, V, device = DEV)).double(), given.get("soft_evidence_cat_ids")
        self.B, self.mask, self.truths = E.size(0), mask, []
        where = {t: i for i, t in enumerate(t for t, leaf in enumerate(chain.leaves) if type(leaf.dist) is dists.SoftEvidenceCategorical)} if given else {}
        for b in range(max(E.size(0), *(v.size(0) for v in (gates or {0: E}).values()), 1 if mask is None else mask.size(0))):
            truth = Truth(chain, dfa, None if gates is None else {ns: v[min(b, v.size(0) - 1)][None] for ns, v in gates.items()})
            q, seen = [], []
            for t, p in enumerate(truth.P):
                w = torch.zeros(V, dtype = torch.float64, device = DEV) if t not in where else torch.full((V,), -INF, dtype = torch.float64, device = DEV)
                if t in where:
                    e, i = E[min(b, E.size(0) - 1), where[t]], where[t]
                    w[ids[min(b, E.size(0) - 1), i] if ids is not None else torch.arange(e.numel(), device = DEV)] = e
                whole = torch.logsumexp(p + w, 1, keepdim = True)
                whole = torch.where(torch.isfinite(whole), whole, 0.0) if t in where else 0.0
                q.append(p + w - whole if mask is None or t not in where or bool(mask[min(b, mask.size(0) - 1), where[t]]) else p + w)
                seen.append(q[-1] if mask is None or t not in where else p + w)
            truth.P, truth.seen = q, seen
            truth.by_class()
            self.truths.append(truth)

    def __call__(self, x, missing, ts = None):
        rows = [self.truths[min(b, len(self.truths) - 1)](x[b:b + 1], missing[b:b + 1], ts) for b in range(x.size(0))]
        total = torch.cat([total for total, _ in rows])
        self.possible[0] += int(torch.isfinite(total).sum())
        self.possible[1] += len(total)
        return total, {t: torch.cat([out[t] for _, out in rows]) for t in rows[0][1]}

    def many(self) -> bool:
        """Whether a good part of what was asked could be: what cannot tells little."""
        return self.possible[0] > 0.3 * self.possible[1]


CHAINS = {
    "one CTA's": lambda: chain_of([64] * 6, 16, 1),
    "one variable": lambda: chain_of([32], 8, 2),
    "sizes": lambda: chain_of([64, 32, 48, 64, 16], 8, 3, tied = False),
    "a team's": lambda: chain_of([256, 100, 128, 256], 4, 4, tied = False),
    "some variables": lambda: chain_of([64] * 6, 8, 5, some = lambda t: t % 3 != 1),
    "tiles": lambda: chain_of([512] * 5, 32, 6),
    "gated": lambda: chain_of([64] * 6, 16, 7, gate = (16, 8)),
    "every pair gated": lambda: chain_of([48] * 5, 8, 8, gate = (1, 1), tied = False),
}


@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("states, classes", [(5, 6), (40, 25)])
@pytest.mark.parametrize("kind", ["all", "first", "named"])
@pytest.mark.parametrize("circuit", list(CHAINS))
def test_random_questions(circuit, kind, states, classes, own):
    if circuit == "some variables" and kind == "named":
        pytest.skip("weights that name their tokens, of some variables: the passes'")
    chain, B = CHAINS[circuit](), 4
    dfa, given = random_automaton(V, states, classes, 3, dead = 0.3), weights_of(chain, B if own else 1, kind, 2, spread = [2.0, 5.0][states == 40], less = [0.0, 60.0][states == 5])
    gates = gates_of(chain, B if states == 5 else 1, 5) if "gated" in circuit else None
    truth, g = Rows(chain, dfa, given, gates), torch.Generator().manual_seed(1)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **given, **({} if gates is None else dict(sum_external_params = gates))) as d:
        for k, (x, missing, targets) in enumerate(questions(dfa, chain.n, B, 9, states, others = not own and (gates is None or states != 5), strings = strings_under(chain, given))):
            few = torch.randint(-1, V + 3, [(9,), (x.size(0), chain.n, 13)][k % 2], generator = g)
            ask(d, truth, x, missing, targets, few = few)
            assert not d._passes
    assert truth.many()


@pytest.mark.parametrize("kind", ["all", "named"])
@pytest.mark.parametrize("rows", [1, 3])
def test_under_a_value_mask(kind, rows):
    """An observed token is not over the sum of all; where the mask is False it is ignored, and the position free: missing, as the rows of a conditional have it."""
    n, B = 6, 3
    chain = chain_of([64] * n, 8, 3)
    dfa, given = random_automaton(V, 12, 9, 3, dead = 0.2), weights_of(chain, B, kind, 4)
    mask = torch.rand(rows, n, device = DEV, generator = torch.Generator(device = DEV).manual_seed(3)) < 0.6
    truth, free, x = Rows(chain, dfa, given, mask = mask), ~mask.cpu().expand(B, -1), strings_under(chain, given)(dfa, B, n, 5)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **given, soft_evidence_value_mask = mask) as d:
        for order in (range(n), reversed(range(n))):
            missing = ~free                                              # (what is free is no missing position of the caller's)
            for p in order:
                total, rows_ = truth(x, missing | free)
                got, on = d.marginal(x, missing).view(-1).double(), torch.isfinite(total)
                assert not d._passes and torch.equal(torch.isfinite(got), on) and bool(((got - total)[on].abs() < 1e-4).all())
                if (missing | free).any():
                    got, want = d.conditional(x, missing), torch.stack([rows_[t][b] for b, t in (missing | free).nonzero().tolist()])
                    assert not d._passes and torch.equal(torch.isneginf(got), torch.isneginf(want)) and float((got.exp() - want.exp()).abs().max()) < 2e-5
                missing = missing.clone()
                missing[:, p] = False
    assert truth.many()


@pytest.mark.parametrize("H", [64, 256, 512])
@pytest.mark.parametrize("spread", [12.0, 40.0])
def test_weights_far_apart(H, spread):
    """Tokens that weigh up to some e^150 times what others of their class do (what lies further behind its class's largest is none in the classes' masses, which are fp32)."""
    chain, B = chain_of([H] * 5, 16, 3, tied = False, perturbation = 2.0), 3
    dfa = random_automaton(V, 9, 12, 3, dead = 0.2)
    for kind in ("all", "named"):
        given = weights_of(chain, B, kind, 6, spread = spread, out = 0.1)
        truth = Rows(chain, dfa, given)
        with opened(jc.compile(dfa, chain.pc), precision = "fp32", **given) as d:
            for q in questions(dfa, 5, B, 5, 7, others = False, strings = strings_under(chain, given)):
                ask(d, truth, *q)
                assert not d._passes
        assert truth.many()


@pytest.mark.parametrize("states", [500, 1300])
@pytest.mark.parametrize("circuit, kind", [("one CTA's", "all"), ("a team's", "named"), ("gated", "first"), ("every pair gated", None)])
def test_automata_of_more_columns(circuit, kind, states):
    """... than those of few take: under weights, gates or both."""
    chain, B = CHAINS[circuit](), 2
    dfa = random_automaton(V, states, 28, 3, dead = 0.6)
    given, gates = {} if kind is None else weights_of(chain, B, kind, 2), gates_of(chain, B, 5) if "gated" in circuit else None
    truth = Rows(chain, dfa, given, gates)
    cc = jc.compile(dfa, chain.pc)
    assert cc.backend.max_width > 256 and cc.backend.prefixes.lists(True) == "wide"
    with opened(cc, precision = "fp32", **given, **({} if gates is None else dict(sum_external_params = gates))) as d:
        for q in questions(dfa, chain.n, B, 4, states, others = False, strings = strings_under(chain, given) if given else strings):
            ask(d, truth, *q)
            assert not d._passes
    assert truth.many()


@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("kind", ["all", "named"])
@pytest.mark.parametrize("circuit", ["one CTA's", "sizes", "some variables", "tiles", "gated", "every pair gated"])
def test_strings(circuit, kind, own):
    """All rows together, those that observe nothing, the first variables or some behind missing ones; between a session's other questions."""
    chain, B = CHAINS[circuit](), 4
    dfa, given = random_automaton(V, 9, 8, 3, dead = 0.2), weights_of(chain, B if own else 1, kind, 2)
    gates = gates_of(chain, B if own else 1, 5) if "gated" in circuit else None
    if own:                                                             # (rows that differ: what weighs much in one weighs little in another)
        given["categorical_evidence_logp"][1::2] *= -1.0
        given["categorical_evidence_logp"].nan_to_num_(posinf = -INF, neginf = -INF)
    truth, x = Rows(chain, dfa, given, gates), strings_under(chain, given)(dfa, B, chain.n, 4)
    S, missing = 150 if circuit != "tiles" else 24, evidence(chain.n, B)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **given, **({} if gates is None else dict(sum_external_params = gates))) as d:
        follow(d, truth.truths, x, torch.ones(B, chain.n, dtype = torch.bool), S)
        follow(d, truth.truths, x, missing, S)
        if kind == "all" or circuit != "some variables":
            ask(d, truth, x, missing, missing)
            assert not d._passes
        follow(d, truth.truths, x, missing, S)
        assert d._weighed is None


def test_without_evidence():
    """A session or a call that gives none reads the input nodes as those of every other chain, by its kernels."""
    chain = chain_of([64] * 6, 16, 1)
    dfa = random_automaton(V, 12, 9, 3, dead = 0.2)
    cc, truth, x = jc.compile(dfa, chain.pc), Truth(chain, dfa), strings(dfa, 3, 6, 1)
    assert cc.backend.prefixes is not None
    with cc.decoder(precision = "fp32") as d:
        for q in questions(dfa, 6, 3, 8, 2):
            ask(d, truth, *q)
            assert not d._passes
    missing = torch.arange(6)[None].expand(3, -1) >= 3
    assert float((cc.marginal(x, missing).view(-1).double() - truth(x, missing, [])[0]).abs().max()) < 1e-4


def test_parameters_that_change():
    chain, B = chain_of([64] * 5, 16, 3, tied = False), 2
    dfa, given = random_automaton(V, 9, 8, 3, dead = 0.1), weights_of(chain, B, "all", 1)
    asked = list(questions(dfa, 5, B, 5, 6, others = False, strings = strings_under(chain, given)))
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **given) as d:
        for _ in range(2):
            truth = Rows(chain, dfa, given)
            for q in asked:
                ask(d, truth, *q)
                assert not d._passes
            with torch.no_grad():
                for p in (chain.pc.params, *(layer.params for layer in chain.pc.input_layer_group)):
                    p[torch.rand(p.shape, device = DEV) < 0.5] *= 3.0
            d.reset()

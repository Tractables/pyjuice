"""
Questions out of order -- something observed, or asked for, behind a missing token -- about chains of low-rank sums over a sample's own slots, under automata of more columns than a block of the device takes: by the sweeps that answer
them for other chains (:mod:`pyjuice.constraints.inference.dfa_exact.queries.slots`, ``kernels/c/slots.cuh``), a few CTAs' and many's. The exact answers (:func:`~.chain_test.truth`): whatever is observed, one question after another in
a session; sums hundreds of bits apart; slots of no token, tokens of no slot, candidates in any order; texts before the variables; parameters that change. What is left to the layers' passes: other circuits, larger automata, no room.
"""
import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.queries import chain as chains, prefix, slots, wide

from .chain_test import DEV, INF, Chain, assert_conditionals, assert_marginals, evidence, random_automaton, some_slots, truth
from .conftest import opened

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU")
KINDS = ["plain", "rank", "prior", "terms"]


@pytest.fixture(autouse = True)
def _all_of_the_automaton(monkeypatch):
    """The kernels are told of all of it, however few of its columns a session's slots lead to: of few, they answer whatever is asked (``chain_test.py``)."""
    monkeypatch.setattr(chains, "COLUMNS", 0)


@pytest.fixture
def passes(monkeypatch):
    """The questions that the layers' passes answer, so many."""
    asked, real = [], chains.Session.general
    monkeypatch.setattr(chains.Session, "general", lambda session: asked.append(1) or real(session))
    return asked


def by(session):
    """Whose sweeps answered a session's questions: "few" CTAs' or many's ("wide"), or None."""
    others = session._external._others
    return None if others is None or others[0] is None else others[0].circuit._gated[1]


def told(given, ids):
    return (dict(sum_external_params = given) if given else {}) | ({} if ids is None else dict(soft_evidence_cat_ids = ids))


def compare(d, chain, dfa, given, ids, x, missing, targets, V, g):
    """Every query of the session ``d``, against the truth."""
    total, want = truth(chain, given, dfa, ids, x, missing, targets, V)
    at, B = targets.nonzero(), x.size(0)
    assert_marginals(d.marginal(x, missing), total, chain.n)
    rows, whole = d.conditional(x, missing, targets = targets, return_log_marginal = True)
    assert_conditionals(rows, want, total[at[:, 0]])
    assert_marginals(whole, total[at[:, 0]], chain.n)
    some = torch.randint(-1, V + 2, (B, chain.n, 9), generator = g).to(DEV)                                      # (tokens of no slot, or none, among them)
    if ids is not None:                                                                                          # (more than the slots, most of these where they lie)
        its = ids.expand(B, -1, -1)
        some = torch.cat([its[..., :-1], some, its[..., -1:]], dim = 2)
    if int(torch.randint(2, (), generator = g)):
        some = some.int()
    for row, r, (b, t) in zip(rows.tolist(), d.conditional(x, missing, targets = targets, candidates = some).tolist(), at.tolist()):
        assert r == [row[v] if 0 <= v < V else -INF for v in some[b, t].tolist()]


@pytest.mark.parametrize("states", [(80, 250), (300, 700)], ids = ["few", "wide"])
@pytest.mark.parametrize("seed", range(20))
def test_any_question(seed, states, passes):
    """Chains of any sizes, levels without a variable among them, tensors of all of the sums, of some or of none, one question after another."""
    g = torch.Generator().manual_seed(seed)
    pick = lambda xs: xs[int(torch.randint(len(xs), (), generator = g))]
    L, B, own = pick([3, 4, 5, 6]), 3, seed % 3                                                                  # the slots: the tokens, every sample's, a sample's own
    reads = [True] * L
    if seed % 2:
        reads[pick(range(L - 1))] = False
    chain = Chain([pick([4, 8, 12, 32, 64]) for _ in range(L)], reads, pick([12, 20, 40]), [pick(KINDS) for _ in range(L)], [pick(KINDS[1:]) for _ in range(L)], seed = seed, tied = pick([True, False]))
    n, V = chain.n, chain.K + (5 if own else 0)
    dfa = random_automaton(V, pick(range(*states)), V, seed, dead = pick([0.02, 0.2, 0.5]), initial = seed % 4 * 9)
    ids = None if own == 0 else some_slots(chain, B if own == 2 else 1, V, seed)
    given = chain.tensors(1 if seed % 4 == 3 else B, seed, which = (lambda k: k % 3 != 1) if seed % 5 == 4 else (lambda k: True))
    cc = jc.compile(dfa, chain.pc)
    if not cc.backend.satisfiable:
        pytest.skip("no string of this length")
    assert cc.backend.chain is not None
    x, _ = evidence(chain, dfa, ids, B, V, seed)
    if seed % 4 == 1:
        x[1, 0] = (x[1, 0] + 1) % V                                                                              # (maybe of no string, or of no slot)
    with opened(cc, precision = "fp32", **told(given, ids)) as d:
        missing = torch.ones(B, n, dtype = torch.bool, device = DEV)
        for k in range(5):
            some = torch.rand(B, n, generator = g).to(DEV) < 0.4                                                 # (what changes since the last question)
            missing = missing ^ some if k % 3 else torch.rand(B, n, generator = g).to(DEV) >= pick([0.2, 0.5, 0.8])
            missing[0, 0], missing[0, 1:2] = True, n < 2
            compare(d, chain, dfa, given, ids, x, missing, missing if k % 2 else missing & (torch.rand(B, n, generator = g).to(DEV) < 0.6), V, g)
        if n > 1:
            assert not passes and by(d) == ("few" if int(cc.backend.width_per_boundary[:-1].max()) <= slots.COLUMNS else "wide")


@pytest.mark.parametrize("gap", [0.0, 60.0, 130.0, 400.0])
@pytest.mark.parametrize("states", [200, 1500], ids = ["few", "wide"])
def test_sums_that_lie_far_apart(states, gap, passes):
    """Accepted strings that go through latents which the sums all but rule out, by tokens that these all but rule out: by the children's log prior, and by the slots'."""
    chain, B, V = Chain([8] * 5, [False] + [True] * 4, 20, ["prior"] * 5, ["terms"] * 5, seed = 7), 4, 20
    dfa, given = random_automaton(V, states, 2 * V, 5, dead = 0.1), chain.tensors(B, 4, scale = 0.8)
    step = torch.tensor([1.0, 0.31, 0.77, 1.3], device = DEV)
    for up, table, _ in chain.levels:
        given[up][-1][:, 1::2] = -gap * step[:, None]
        if table is not None and table.parameterization.child_log_prior:
            given[table][-1][:, ::3] = -gap * step.flip(0)[:, None]
    cc, g = jc.compile(dfa, chain.pc), torch.Generator().manual_seed(0)
    x, _ = evidence(chain, dfa, None, B, V, 0)
    with opened(cc, precision = "fp32", sum_external_params = given) as d:
        for k in range(5):
            missing = torch.rand(B, chain.n, generator = g).to(DEV) < 0.6
            missing[:, 0], missing[0, 1] = True, False
            compare(d, chain, dfa, given, None, x, missing, missing, V, g)
        assert not passes and by(d) == ("few" if states == 200 else "wide")


def test_as_many_slots_as_the_kernels_take(passes):
    """1,024 slots of 151,936 tokens, a sample's own: observed, asked for, as candidates in any order."""
    chain, B, V, g = Chain([8] * 4, [False] + [True] * 3, 1024, ["prior"] * 4, ["terms"] * 4, seed = 3), 5, 151_936, torch.Generator().manual_seed(0)
    dfa, ids = random_automaton(V, 150, 60, 3, dead = 0.05), some_slots(chain, B, V, 3)
    cc, given, (x, _) = jc.compile(dfa, chain.pc), chain.tensors(B), evidence(chain, dfa, ids, B, V, 0)
    missing = torch.tensor([[True, False, True]] * 3 + [[True, True, False], [True, True, True]], device = DEV)
    with opened(cc, precision = "fp32", **told(given, ids)) as d:
        rows, whole = d.conditional(x, missing, return_log_marginal = True)
        assert_marginals(d.marginal(x, missing), truth(chain, given, dfa, ids, x, missing, missing & False, V)[0], 3)
        assert torch.allclose(torch.logsumexp(rows, 1), torch.zeros(len(rows), device = DEV), atol = 1e-5)
        at = missing.nonzero()
        mixed = ids.gather(2, torch.rand(ids.shape, generator = g).argsort(2).to(DEV))
        for its in (ids, mixed, mixed.int(), mixed[:, :, ::7]):
            got, of = d.conditional(x, missing, candidates = its), its[at[:, 0], at[:, 1]].long()
            assert torch.equal(got, torch.where(of >= 0, rows.gather(1, of.clamp(min = 0)), -INF))
        # against strings, one by one: p(a token | the rest) is their ratio
        for r in (0, 4, 8):
            b, t = at[r].tolist()
            likely = rows[r].topk(5).indices
            xs, ms = x[b].expand(5, -1).clone(), missing[b].expand(5, -1).clone()
            xs[:, t], ms[:, t] = likely, False
            one = {ns: tuple(a[b:b + 1] for a in ts) for ns, ts in given.items()}
            total = truth(chain, one, dfa, ids[b:b + 1], xs, ms, ms & False, V)[0]
            assert float((rows[r, likely].double() + whole[r].double() - total).abs().max()) < 1e-4
        assert not passes and by(d) == "few"


@pytest.mark.parametrize("states", [200, 600], ids = ["few", "wide"])
def test_after_a_text(states, passes):
    """Each row's strings go on from a text of its own, or all from one: as under an automaton that begins there."""
    chain, B, V, g = Chain([8] * 5, [False] + [True] * 4, 20, ["prior"] * 5, ["terms"] * 5, seed = 2), 3, 25, torch.Generator().manual_seed(0)
    dfa, ids, given = random_automaton(V, states, V, 1, dead = 0.05), some_slots(chain, B, V, 2), chain.tensors(B, 3)
    cc, n = jc.compile(dfa, chain.pc), chain.n
    with cc.decoder(precision = "fp32") as d:
        for texts in ([[1, 2], [3], [4, 5, 6]], [[7, 8]] * 3, [[], [9], [1, 2]]):
            at = [dfa.run(t) for t in texts]
            of = [jc.DFA(V, dfa.token_class, dfa.delta, s, dfa.live_states()) for s in at]
            x = torch.cat([evidence(chain, c, ids[b:b + 1], 1, V, b)[0] for b, c in enumerate(of)])
            missing = torch.rand(B, n, generator = g).to(DEV) < 0.6
            missing[:, 0], missing[0, 1] = True, False
            d.marginal(history = texts, **told(given, ids))
            rows, whole = d.conditional(x, missing, return_log_marginal = True)
            first = 0
            for b in range(B):
                own = jc.DFA(V, dfa.token_class, dfa.delta, at[b], [s for s, on in enumerate(dfa.accept.tolist()) if on])
                one = {ns: tuple(a[b:b + 1] for a in ts) for ns, ts in given.items()}
                total, want = truth(chain, one, own, ids[b:b + 1], x[b:b + 1], missing[b:b + 1], missing[b:b + 1], V)
                many = len(want)
                assert_conditionals(rows[first:first + many], want, total.expand(many))
                assert_marginals(whole[first:first + many], total.expand(many), n)
                first += many
    assert not passes


def test_parameters_and_inputs_that_change(passes):
    """A session that is told to begin anew reads the parameters as they are now; other tensors, or other slots alone, are others."""
    chain, B, V, g = Chain([8] * 4, [False] + [True] * 3, 20, ["prior"] * 4, ["terms"] * 4, seed = 2), 3, 25, torch.Generator().manual_seed(0)
    dfa, ids, given = random_automaton(V, 150, V, 1, dead = 0.05), some_slots(chain, B, V, 2), chain.tensors(B, 3)
    cc, (x, _) = jc.compile(dfa, chain.pc), evidence(chain, dfa, None, B, V, 0)
    missing = torch.tensor([[True, False, True], [True, True, False], [True, True, True]], device = DEV)
    with cc.decoder(precision = "fp32") as d:
        d.marginal(**told(given, ids))
        compare(d, chain, dfa, given, ids, x, missing, missing, V, g)
        chain.pc.params.data *= torch.exp(0.5 * torch.randn(chain.pc.params.shape, device = DEV, generator = torch.Generator(DEV).manual_seed(1)))
        d.reset()
        compare(d, chain, dfa, given, ids, x, missing, missing, V, g)
        other = some_slots(chain, 1, V, 9)
        d.marginal(soft_evidence_cat_ids = other)
        compare(d, chain, dfa, given, other, x, missing, missing, V, g)
        given = chain.tensors(1, 8)
        d.marginal(sum_external_params = given)
        compare(d, chain, dfa, given, other, x, missing, missing, V, g)
        assert not passes and by(d) == "few"
    for a in range(2):                                                                                           # (outside of a session, under the parameters alone)
        own, x = random_automaton(20, 150, 20, a, dead = 0.05), x % 20
        total, want = truth(chain, {}, own, None, x, missing, missing, 20)
        cc = jc.compile(own, chain.pc)
        assert_marginals(cc.marginal(x, missing, precision = "fp32"), total, 3)
        assert_conditionals(cc.conditional(x, missing, precision = "fp32"), want, total[missing.nonzero()[:, 0]])
    assert not passes


def test_a_token_from_the_end(passes):
    """An observed token under 0 counts from the vocabulary's end; one that is not in it is an error, after which the session goes on."""
    chain, B, V = Chain([8] * 4, [False] + [True] * 3, 20, ["prior"] * 4, ["terms"] * 4, seed = 2), 3, 25
    dfa, ids, given = random_automaton(V, 150, V, 1, dead = 0.05), some_slots(chain, B, V, 2), chain.tensors(B, 3)
    cc, (x, _) = jc.compile(dfa, chain.pc), evidence(chain, dfa, ids, B, V, 0)
    missing = torch.tensor([[True, False, True], [True, True, False], [False, True, False]], device = DEV)
    with opened(cc, precision = "fp32", mask_id = -1000, **told(given, ids)) as d:                               # (-1, the last token here)
        want = d.conditional(x, missing, return_log_marginal = True)
        assert torch.isfinite(want[1]).any()
        same = lambda got: all(torch.allclose(a, b, rtol = 0, atol = 1e-5) for a, b in zip(got, want))            # (-inf where it is; what was kept rounds otherwise than what is made anew)
        assert same(d.conditional(x - V, missing, return_log_marginal = True))
        for token in (V, -V - 1):
            with pytest.raises(IndexError, match = "vocabulary"):
                d.marginal(torch.full_like(x, token), missing)
            y = torch.where(missing, token, x)                                                                   # (where it is missing: whatever)
            assert same(d.conditional(y, missing, return_log_marginal = True))
        with pytest.raises(ValueError, match = "missing position"):
            d.conditional(x, missing, targets = [1])
    assert not passes


@pytest.mark.parametrize("what", ["two sums in a row", "a wider automaton", "no room", "off"])
def test_what_is_left_to_the_passes(what, passes, monkeypatch):
    reads = [False, False, True, True, True] if what == "two sums in a row" else [False, True, True, True]
    chain, B, V, g = Chain([8] * len(reads), reads, 20, ["prior"] * len(reads), ["terms"] * len(reads), seed = 2), 2, 20, torch.Generator().manual_seed(0)
    dfa, given = random_automaton(V, 150, V, 1, dead = 0.05), chain.tensors(B, 3)
    if what == "a wider automaton":
        monkeypatch.setattr(wide, "COLUMNS", 64)
    if what == "no room":
        monkeypatch.setattr(prefix, "SHARE", 1e-9)
    monkeypatch.setattr(slots, "ENABLED", what != "off")
    x, _ = evidence(chain, dfa, None, B, V, 0)
    missing = torch.tensor([[True, False, True], [True, True, False]], device = DEV)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = given) as d:
        assert isinstance(d._external, chains.Session)
        compare(d, chain, dfa, given, None, x, missing, missing, V, g)
        assert passes
        missing = torch.arange(3, device = DEV).expand(B, -1) >= 1                                               # (what decoding asks is the chain's own kernels' still)
        total, want = truth(chain, given, dfa, None, x, missing, missing & (torch.arange(3, device = DEV) == 1), V)
        before = len(passes)
        assert_conditionals(d.conditional(x, missing, targets = [1]), want, total)
        assert len(passes) == before


def test_no_memory_left(monkeypatch, passes):
    """Where the device has no room for what the sweeps are told the passes answer, and the session goes on."""
    chain, B, V, g = Chain([8] * 4, [False] + [True] * 3, 20, ["prior"] * 4, ["terms"] * 4, seed = 2), 2, 20, torch.Generator().manual_seed(0)
    dfa, given = random_automaton(V, 150, V, 1, dead = 0.05), chain.tensors(B, 3)
    x, _ = evidence(chain, dfa, None, B, V, 0)
    missing, real, full = torch.tensor([[True, False, True], [True, True, False]], device = DEV), slots.Questions._tell, [True]

    def tell(self):
        if full[0]:
            raise torch.cuda.OutOfMemoryError("none left")
        return real(self)
    monkeypatch.setattr(slots.Questions, "_tell", tell)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = given) as d:
        compare(d, chain, dfa, given, None, x, missing, missing, V, g)
        before, full[0] = len(passes), False
        assert before
        compare(d, chain, dfa, given, None, x, missing, missing, V, g)
        assert len(passes) == before

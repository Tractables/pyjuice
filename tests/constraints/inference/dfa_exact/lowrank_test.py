"""
Low-rank sum nodes (:class:`~pyjuice.parameterizations.LowRank`) under a constraint, their tensors
(``sum_external_params``) bound to a decoder session as gates are
(:mod:`pyjuice.constraints.inference.dfa_exact.external_params.low_rank`). Sample ``b``'s sum node ``n`` weighs child
``c`` by ``theta[n, c] exp(S_b[n, c]) / Z_b[n]``, so the truth is pyjuice's own forward: under the one-state constraint
``pc(x, missing_mask, sum_external_params)`` itself, under any other the log-sum of it over the completions the
constraint accepts, and for conditionals the float64 reference with every sample's weights. Every kind of PC of
conftest.py with its sums low-rank, in every form (one term, several with shared columns, a prior, a mixture); tensors
per row or one row for all, given to some sums only; sums over slots for a sample's candidates, their tokens per sample
and position; scores hundreds of nats apart; sessions, registered groups, tied tensors, parameters that change; and what
is refused.
"""
import gc
import itertools
import weakref

import pytest
import torch

import pyjuice as juice
import pyjuice.constraints as jc
import pyjuice.nodes.distributions as dists
from pyjuice.constraints.inference.dfa_exact.queries import chain
from pyjuice.nodes import inputs, multiply, summate
from pyjuice.parameterizations import BlockScale, LowRank, LowRankTerm

from .conftest import opened

V = 3
KINDS = {"hmm": 6, "hmm_untied": 6, "hmm_block_sparse": 6, "left_linear": 6, "pd": 6, "pd_prod_dominated": 6,
         "pd_blockified": 6, "hand": 5, "hand_permuted": 5, "hand_unit": 4, "hand_left": 5, "hand_shared": 4,
         "hand_fold": 4}
CONSTRAINTS = {
    "anything": lambda: jc.DFA.anything(V),
    "contains": lambda: jc.DFA.contains([[1, 2]], V),
    "contains_either_and_not": lambda: jc.DFA.contains([[0, 1, 1], [2, 0]], V) & jc.Not(jc.DFA.contains([[2, 2]], V)),
}
DEV = torch.device("cuda:0")
FORMS = {
    "rank": lambda ns: LowRank(rank = 2),
    "terms": lambda ns: LowRank(terms = (LowRankTerm(1, child_columns = [min(j, 1) for j in range(ns.num_ch_nodes)]),
                                         LowRankTerm(2)), child_log_prior = True),
    "mixture": lambda ns: LowRank(rank = 3, form = "sum_exp"),
}


def low_rank_pc(build_pc, kind, form, n = None, **kwargs):
    kwargs.setdefault("precision", "fp32")
    return build_pc(kind, KINDS[kind] if n is None else n, V, perturbation = 4.0, gates = dict(make = FORMS[form]), **kwargs)


def make_tensors(pc, B, seed = 0, scale = 1.5, nodes = None):
    """Every low-rank node group's external tensors (``nodes``: those alone), from N(0, scale^2)."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for ns in (pc.external_params_nodes if nodes is None else nodes):
        owner = ns.parameterization.storage_owner(ns)
        if owner not in out:
            out[owner] = tuple((torch.randn(shape, generator = g) * scale).to(DEV)
                               for shape in ns.parameterization.tensor_shapes(owner, B))
    return out


def evidence(n, B, seed = 0, V = V):
    g = torch.Generator().manual_seed(seed)
    data = torch.randint(0, V, (B, n), generator = g)
    missing = torch.rand(B, n, generator = g) < 0.5
    missing[0] = True
    return data.to(DEV), missing.to(DEV)


def assert_close(got, want, n):
    got, want = got.view(-1), want.view(-1)
    assert not torch.isnan(want).any()                                     # (two that are no numbers would pass for equal)
    assert torch.equal(torch.isneginf(got), torch.isneginf(want)), (got, want)
    fin = torch.isfinite(want)
    assert torch.isfinite(got[fin]).all()
    assert ((got[fin] - want[fin]).abs() <= 1e-5 * want[fin].abs() + n * 4e-6).all(), (got[fin] - want[fin]).abs().max()


def assert_rows_close(got, want, n):
    assert got.shape == want.shape and not torch.isnan(want).any()
    assert torch.equal(torch.isneginf(got), torch.isneginf(want))
    fin = torch.isfinite(want)
    assert ((got[fin] - want[fin]).abs() <= 1e-4 + n * 4e-6 + 1e-5 * want[fin].abs()).all(), \
        (got[fin] - want[fin]).abs().max()


def row_of(given, b, size):
    """Sample ``b``'s tensors, for every one of ``size`` strings."""
    return {ns: tuple(t[b if t.size(0) > 1 else 0][None].expand(size, *t.shape[1:]).contiguous() for t in ts)
            for ns, ts in given.items()}


def log_joint(pc, given, B, n, K):
    """``(strings [K^n, n], log p_b(string) [B, strings])`` by pyjuice's own forward."""
    every = torch.tensor(list(itertools.product(range(K), repeat = n)), device = DEV)
    kw = lambda b: {} if given is None else dict(sum_external_params = row_of(given, b, every.size(0)))
    return every, torch.stack([pc(every, **kw(b))[:, 0].double() for b in range(B)])


# -------------------------------------------------------------------------------------------------
# Every kind of PC
# -------------------------------------------------------------------------------------------------

@pytest.mark.usefixtures("either_way")
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize("kind", [k for k in KINDS if k != "hand_permuted"])   # (an edge block listed twice: pyjuice's own
def test_the_one_state_constraint_is_the_pcs_own_marginal(kind, form, shared, build_pc):      # low-rank forward is off there)
    pc = low_rank_pc(build_pc, kind, form)
    n, B = KINDS[kind], 5
    given = make_tensors(pc, 1 if shared else B)
    data, missing = evidence(n, B)
    want = pc(data, missing_mask = missing, sum_external_params = row_of(given, 0, B) if shared else given)
    with opened(jc.compile(jc.DFA.anything(V), pc), sum_external_params = given) as decoder:
        assert_close(decoder.marginal(data, missing), want, n)


@pytest.mark.usefixtures("either_way")
@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize("kind", [k for k in KINDS if k != "hand_permuted"])
def test_parameters_that_add_up_to_anything(kind, form, build_pc):
    """Parameters no one normalized: a sum with tensors normalizes its weights, one without takes its parameters as they are
    -- as pyjuice's own forward does. (A layer's sums have tensors all or none: refused by both.)"""
    pc = low_rank_pc(build_pc, kind, form)
    n, B = KINDS[kind], 4
    g = torch.Generator(device = DEV).manual_seed(0)
    for ns in {ns.get_source_ns() for ns in pc.external_params_nodes}:
        first, end = ns._param_range
        pc.params.data[first:end] *= torch.exp(torch.randn(end - first, device = DEV, generator = g))
    given, cc = make_tensors(pc, B), jc.compile(jc.DFA.anything(V), pc)
    data, missing = evidence(n, B)
    owners, compared = list(given), 0
    for on in (owners, owners[::2], owners[1::2], owners[:1], owners[-1:], []):
        some = {ns: given[ns] for ns in on}
        kw = dict(sum_external_params = some) if some else {}
        try:
            want = pc(data, missing_mask = missing, **kw)
        except NotImplementedError:
            continue
        with opened(cc, **kw) as decoder:
            assert_close(decoder.marginal(data, missing), want, n)
        compared += 1
    assert compared >= 2


@pytest.mark.usefixtures("either_way")
@pytest.mark.parametrize("constraint", list(CONSTRAINTS))
@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize("kind", ["hmm_untied", "pd", "hand", "hmm_block_sparse"])
def test_against_every_string(kind, form, constraint, build_pc):
    """Marginals and conditionals, with tensors and under the parameters alone, against the sums of pyjuice's forward over
    the strings the constraint accepts; the sum over every string is 1 without one."""
    pc, c = low_rank_pc(build_pc, kind, form), CONSTRAINTS[constraint]()
    n, B = KINDS[kind], 3
    given = make_tensors(pc, B)
    cc = jc.compile(c, pc)
    data, missing = evidence(n, B)
    for tensors in (given, None):
        every, ll = log_joint(pc, tensors, B, n, V)
        assert float(torch.logsumexp(ll, 1).abs().max()) < 1e-4
        ll = ll.masked_fill(~torch.tensor([c.accepts(s) for s in every.tolist()], device = DEV), -float("inf"))
        agree = ((every[None] == data[:, None]) | missing[:, None]).all(2)
        low = torch.where(agree, ll, -float("inf"))
        want = torch.logsumexp(low, 1)
        with opened(cc, precision = "fp32", **({} if tensors is None else dict(sum_external_params = given))) as decoder:
            assert_close(decoder.marginal(data, missing), want.float(), n)
            rows = decoder.conditional(data, missing)
        targets = missing.nonzero().tolist()
        assert rows.size(0) == len(targets)
        for row, (b, t) in zip(rows, targets):
            for v in range(V):
                p = torch.logsumexp(torch.where(every[:, t] == v, low[b], -float("inf")), 0) - want[b]
                p = float(torch.nan_to_num(p, nan = -float("inf")).exp())
                assert abs(float(row[v].exp()) - p) < 2e-5, (b, t, v)
    assert_close(cc.marginal(data, missing), want.float(), n)              # (no session: the parameters alone)


@pytest.mark.usefixtures("either_way")
@pytest.mark.parametrize("storage", ["dense", "compact"])
@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize("kind", list(KINDS))
def test_conditional_matches_the_reference(kind, form, storage, build_pc, reference):
    pc = low_rank_pc(build_pc, kind, form)
    n, B = KINDS[kind], 4
    given = make_tensors(pc, B, seed = 1)
    cc = jc.compile(CONSTRAINTS["contains_either_and_not"](), pc)
    data, missing = evidence(n, B, seed = 1)
    ins = dict(sum_external_params = given)
    with opened(cc, sum_external_params = given, storage = storage, precision = "fp32") as decoder:
        got = decoder.conditional(data, missing)
        assert_rows_close(got, reference.conditional(cc, data, missing, inputs = ins), n)
        assert_close(decoder.marginal(data, missing), reference.marginal(cc, data, missing, inputs = ins), n)


@pytest.mark.usefixtures("either_way")
def test_a_low_rank_scale_that_is_a_gate(build_pc):
    """A gate per pair of blocks as a product of factors of its rank: BlockScale's answers."""
    n, B = 6, 4
    gated = build_pc("hmm_untied", n, V, perturbation = 4.0, gates = dict(child_gate = lambda ns: ns.ch_block_size))
    pc = build_pc("hmm_untied", n, V, perturbation = 4.0, gates = dict(make = lambda ns: LowRank(rank = ns.num_ch_node_blocks)))
    with torch.no_grad():
        pc.params.copy_(gated.params)
        for a, b in zip(pc.input_layer_group, gated.input_layer_group):
            a.params.copy_(b.params)
    c, (data, missing) = CONSTRAINTS["contains"](), evidence(n, B)
    gates, given = {}, {}
    for k, (ns, gn) in enumerate(zip(pc.external_params_nodes, gated.external_params_nodes)):
        phi = torch.randn(gn.parameterization.tensor_shapes(gn, B)[0], generator = torch.Generator().manual_seed(k)).to(DEV)
        gates[gn] = phi
        given[ns] = (phi.repeat_interleave(ns.block_size, dim = 1),
                     torch.eye(ns.num_ch_node_blocks, device = DEV).repeat_interleave(ns.ch_block_size, dim = 1).expand(B, -1, -1))
    with opened(jc.compile(c, gated), sum_external_params = gates, precision = "fp32") as decoder:
        want = decoder.marginal(data, missing), decoder.conditional(data, missing)
    with opened(jc.compile(c, pc), sum_external_params = given, precision = "fp32") as decoder:
        got = decoder.marginal(data, missing), decoder.conditional(data, missing)
    assert_close(got[0], want[0], n)
    assert_rows_close(got[1], want[1], n)


# -------------------------------------------------------------------------------------------------
# Sums over slots: a sample's own candidates (the Codpular HMM's form)
# -------------------------------------------------------------------------------------------------

@pytest.fixture(params = ["chain", "layers"])
def path(request, monkeypatch):
    """The queries of a chain in the kernels of its own (:mod:`..queries.chain`, see chain_test.py), and in the passes over
    the layers, every other circuit's."""
    monkeypatch.setattr(chain, "ENABLED", request.param == "chain")


def slot_chain(n, H, K, certain = True, tied = True, block = 4, transitions = True):
    """``(pc, {variable: (its emission, the sum over its latent or None)})``: a chain of latents of ``H`` states, each
    variable's emission a low-rank sum over ``K`` input nodes, node ``j`` certain of value ``j`` (``certain``)."""
    torch.manual_seed(3)
    low, plain = lambda f: dict(parameterization = f), {}
    emit = LowRank(terms = (LowRankTerm(2, child_columns = [min(j, 3) for j in range(K)]), LowRankTerm(3)), child_log_prior = True)
    nodes, below, first = {}, None, None
    with juice.set_block_size(block):
        for t in range(n - 1, -1, -1):
            leaf = inputs(t, num_node_blocks = K // block, dist = dists.Categorical(num_cats = K)) if first is None else \
                first[0].duplicate(t, tie_params = True)
            under = multiply(leaf)
            if first is None or not tied:
                em = summate(under, num_node_blocks = H // block, **low(emit))
            else:
                em = first[1].duplicate(under, tie_params = True)
            first = first or (leaf, em)
            here = multiply(em) if below is None else multiply(em, below)
            above = summate(here, num_node_blocks = H // block, **(low(LowRank(rank = 2, child_log_prior = True)) if transitions
                                                                   else plain)) if t else None
            nodes[t], below = (em, above if transitions else None), above
        root = summate(here, num_node_blocks = 1, block_size = 1)
    root.init_parameters(perturbation = 2.0)
    if certain:
        first[0].set_params(torch.eye(K), normalize = False)
    return juice.compile(root, verbose = False, precision = "fp32").to(DEV), nodes


def external(nodes):
    return [ns for pair in nodes.values() for ns in pair if ns is not None]


@pytest.mark.usefixtures("path")
@pytest.mark.parametrize("certain", [True, False])
@pytest.mark.parametrize("tied", [True, False])
def test_the_slots_are_the_tokens(certain, tied):
    n, H, K, B = 4, 8, 4, 3
    pc, nodes = slot_chain(n, H, K, certain, tied)
    given = make_tensors(pc, B, nodes = external(nodes))
    c = jc.DFA.contains([[0, 1, 1], [2, 0]], K) & jc.Not(jc.DFA.contains([[3, 3]], K))
    cc, (data, missing) = jc.compile(c, pc), evidence(n, B, V = K)
    for tensors in (given, None):
        every, ll = log_joint(pc, tensors, B, n, K)
        ll = ll.masked_fill(~torch.tensor([c.accepts(s) for s in every.tolist()], device = DEV), -float("inf"))
        low = torch.where(((every[None] == data[:, None]) | missing[:, None]).all(2), ll, -float("inf"))
        with opened(cc, precision = "fp32", **({} if tensors is None else dict(sum_external_params = given))) as decoder:
            assert_close(decoder.marginal(data, missing), torch.logsumexp(low, 1).float(), n)
            rows = decoder.conditional(data, missing)
        for row, (b, t) in zip(rows, missing.nonzero().tolist()):
            p = torch.stack([torch.where(every[:, t] == v, low[b], -float("inf")).exp().sum() for v in range(K)])
            assert float((row.exp() - p / p.sum().clamp(min = 1e-300)).abs().max()) < 2e-5


@pytest.mark.usefixtures("path")
@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("some", [True, False])
def test_candidates_of_a_larger_vocabulary(own, some):
    """The slots stand for tokens of a vocabulary of 11, their own in every sample and position (or every sample's), some
    slots for none: against every string of slots, read as tokens."""
    n, H, K, B, W = 4, 8, 8, 3, 11
    pc, nodes = slot_chain(n, H, K)
    given = make_tensors(pc, B, nodes = external(nodes))
    g = torch.Generator().manual_seed(5)
    ids = torch.stack([torch.stack([torch.randperm(W, generator = g)[:K] for _ in range(n)]) for _ in range(B if own else 1)])
    if some:
        ids[:, :, -1] = -1
        ids[:, 1, 2] = -1
    ids = ids.to(DEV)
    c = jc.DFA.contains([[i, j] for i in range(4) for j in range(4, 9)], W) & jc.Not(jc.DFA.contains([[10]], W))
    every, ll = log_joint(pc, given, B, n, K)
    token = ids.expand(B, -1, -1)[:, torch.arange(n), every]                      # [B, strings, n]
    ok = torch.tensor([[-1 not in s and c.accepts(s) for s in rows] for rows in token.tolist()], device = DEV)
    ll = ll.masked_fill(~ok, -float("inf"))
    cc, (data, missing) = jc.compile(c, pc), evidence(n, B, V = W)
    for b in range(1, B):                                                          # (evidence some string of the sample has)
        data[b] = token[b, torch.multinomial(ll[b].exp(), 1, generator = torch.Generator(device = DEV).manual_seed(b))[0]]
    low = torch.where(((token == data[:, None]) | missing[:, None]).all(2), ll, -float("inf"))
    want = torch.logsumexp(low, 1)
    ask = torch.randint(-1, W + 2, (B, n, 6), generator = g).to(DEV)
    with opened(cc, sum_external_params = given, soft_evidence_cat_ids = ids, precision = "fp32") as decoder:
        assert_close(decoder.marginal(data, missing), want.float(), n)
        rows, some_rows = decoder.conditional(data, missing), decoder.conditional(data, missing, candidates = ask)
        assert rows.shape == (int(missing.sum()), W)
        for row, few, (b, t) in zip(rows, some_rows, missing.nonzero().tolist()):
            p = torch.stack([torch.where(token[b, :, t] == v, low[b], -float("inf")).exp().sum() for v in range(W)])
            p = p / p.sum()
            assert float((row.exp() - p).abs().max()) < 2e-5
            known = (ask[b, t] >= 0) & (ask[b, t] < W)
            assert torch.equal(few[known], row[ask[b, t][known]]) and bool(torch.isneginf(few[~known]).all())
        data[0, 0], missing[0, 0] = 10, False                                       # a token no string may have: impossible
        assert float(decoder.marginal(data, missing)[0]) == -float("inf")
        assert bool(torch.isneginf(decoder.conditional(data, missing)[:n - 1]).all())


@pytest.mark.usefixtures("path")
def test_a_session_decodes_token_by_token(reference):
    """Every step of a session, its values reused, against a query of its own; samples in another order start anew."""
    n, H, K, B = 6, 8, 8, 4
    pc, nodes = slot_chain(n, H, K)
    given = make_tensors(pc, B, nodes = external(nodes))
    cc = jc.compile(jc.DFA.contains([[1, 2], [5, 3, 4]], K), pc)
    x, ask = torch.zeros(B, n, dtype = torch.long, device = DEV), torch.Generator(device = DEV).manual_seed(0)
    with opened(cc, sum_external_params = given, precision = "fp32") as decoder:
        for t in range(n):
            miss = torch.arange(n, device = DEV).expand(B, n) >= t
            row = decoder.conditional(x, miss, targets = [t])
            assert_rows_close(row, reference.conditional(cc, x, miss, targets = torch.arange(n, device = DEV) == t,
                                                                   inputs = dict(sum_external_params = given)), n)
            x[:, t] = torch.multinomial(row.exp(), 1, generator = ask)[:, 0]
    assert all(cc.constraint.accepts(s) for s in x.tolist())


# -------------------------------------------------------------------------------------------------
# Ranges, parameters, sessions
# -------------------------------------------------------------------------------------------------

@pytest.mark.usefixtures("path")
@pytest.mark.parametrize("gap", [60.0, 95.0, 300.0])
def test_scores_that_lie_far_apart(gap, reference):
    """What the constraint leaves of a sum may score hundreds of nats under the rest of it: emissions where the only
    tokens it allows are that improbable, transitions to the only latents that emit them."""
    n, H, K, B = 4, 8, 8, 3
    pc, nodes = slot_chain(n, H, K)
    given = make_tensors(pc, B, nodes = external(nodes), scale = 0.7)
    for t, (em, up) in nodes.items():
        given[em][4][:, :2] -= gap * torch.tensor([1.0, 0.3, 0.7], device = DEV)[:, None]           # (the prior of slots 0, 1)
        if up is not None:
            given[up][2][1:, :3] -= gap
    c = jc.Not(jc.DFA.contains([[k] for k in range(2, K)], K))                        # tokens 0 and 1 alone
    cc = jc.compile(c, pc)
    data, missing = evidence(n, B, V = 2)
    every, ll = log_joint(pc, given, B, n, 2)
    low = torch.where(((every[None] == data[:, None]) | missing[:, None]).all(2), ll, -float("inf"))
    want = torch.logsumexp(low, 1)
    with opened(cc, sum_external_params = given, precision = "fp32") as decoder:
        got = decoder.marginal(data, missing)[:, 0].double()
        assert float(((got - want) / want.abs().clamp(min = 1.0)).abs().max()) < 1e-5
        for row, (b, t) in zip(decoder.conditional(data, missing), missing.nonzero().tolist()):
            p = torch.stack([torch.logsumexp(torch.where(every[:, t] == v, low[b], -float("inf")), 0) for v in range(2)])
            assert float((row[:2].double().exp() - torch.softmax(p, 0)).abs().max()) < 3e-4
            assert bool(torch.isneginf(row[2:]).all())


@pytest.mark.usefixtures("path")
def test_the_parameters_as_they_are_now():
    """A constrained circuit is valid across updates of the user's circuit: every query outside a session, and a session
    that is reset, reads the parameters of the moment."""
    n, H, K, B = 4, 8, 4, 3
    pc, nodes = slot_chain(n, H, K, certain = False)
    given = make_tensors(pc, B, nodes = external(nodes))
    cc, (data, missing) = jc.compile(jc.DFA.anything(K), pc), evidence(n, B, V = K)
    with opened(cc, sum_external_params = given, precision = "fp32") as decoder:
        for step in range(3):
            want = pc(data, missing_mask = missing, sum_external_params = given)
            assert_close(decoder.marginal(data, missing), want, n)
            with torch.no_grad():                                                  # another set of parameters, normalized
                g = torch.Generator(device = DEV).manual_seed(step)
                pc.params.mul_(torch.exp(0.7 * torch.randn(pc.params.shape, device = DEV, generator = g)))
                pc._normalize_parameters(pc.params)
                for layer in pc.input_layer_group:
                    table = layer.params.view(-1, K)
                    table.mul_(torch.exp(0.7 * torch.randn(table.shape, device = DEV, generator = g)))
                    table.div_(table.sum(1, keepdim = True))
            decoder.reset()
    assert_close(cc.marginal(data, missing), pc(data, missing_mask = missing), n)
    before = pc(data, missing_mask = missing)
    with torch.no_grad():
        pc.params.mul_(torch.exp(torch.randn(pc.params.shape, device = DEV, generator = torch.Generator(device = DEV).manual_seed(9))))
        pc._normalize_parameters(pc.params)
    after = pc(data, missing_mask = missing)
    assert not torch.allclose(before, after)
    assert_close(cc.marginal(data, missing), after, n)


@pytest.mark.usefixtures("path")
def test_the_constraints_of_a_circuit_share_its_translation():
    """One translated circuit for all the constraints of a circuit: sessions of two open at once, under tensors of their own, and queries without any, after the parameters changed too, against every
    string; a circuit that moved and came back; and it goes with the user's circuit."""
    n, H, K, B = 4, 8, 4, 3
    pc, nodes = slot_chain(n, H, K, certain = False)
    given = [make_tensors(pc, B, seed = s, nodes = external(nodes)) for s in range(2)]
    dfas = [jc.DFA.contains([[1, 2]], K), jc.Not(jc.DFA.contains([[0, 3], [2]], K)).automaton()]
    ccs, (data, missing) = [jc.compile(c, pc) for c in dfas], evidence(n, B, V = K)
    assert ccs[0].backend.translation is ccs[1].backend.translation and ccs[0].backend.pc is ccs[1].backend.pc

    def want(k, tensors):
        every, logp = log_joint(pc, tensors, B, n, K)
        fits = torch.tensor([dfas[k].accepts(s) for s in every.tolist()], device = DEV) & (missing[:, None] | (every[None] == data[:, None])).all(2)
        return torch.logsumexp(torch.where(fits, logp, float("-inf")), dim = 1).float()
    for step in range(2):
        with opened(ccs[0], sum_external_params = given[0], precision = "fp32") as a, opened(ccs[1], sum_external_params = given[1], precision = "fp32") as b:
            for _ in range(2):
                assert_close(a.marginal(data, missing), want(0, given[0]), n)
                assert_close(b.marginal(data, missing), want(1, given[1]), n)
        for k in (0, 1, 0):
            assert_close(ccs[k].marginal(data, missing), want(k, None), n)
        with torch.no_grad():
            pc.params.mul_(torch.exp(torch.randn(pc.params.shape, device = DEV, generator = torch.Generator(device = DEV).manual_seed(step))))
            pc._normalize_parameters(pc.params)
    before = ccs[0].backend.translation
    ccs[0].to("cpu").to(DEV)
    assert ccs[0].backend.translation is not before and ccs[1].backend.translation is before and jc.compile(dfas[0], pc).backend.translation is ccs[0].backend.translation
    for k in (0, 1):                                                               # (the other's circuit is where its tables are, again)
        assert_close(ccs[k].marginal(data, missing), want(k, None), n)
    gone = [weakref.ref(x) for x in (pc, before.pc, ccs[0].backend.pc)]
    del pc, nodes, given, ccs, before, a, b, want
    gc.collect()
    assert [r() for r in gone] == [None] * 3


@pytest.mark.usefixtures("either_way")
def test_tensors_for_some_sums_and_other_kinds():
    """A PC of low-rank, gated and plain sums: tensors for some of them; the rest have their parameters."""
    n, B = 4, 3
    torch.manual_seed(0)
    with juice.set_block_size(4):
        below = None
        nodes = []
        for t in range(n - 1, -1, -1):
            leaf = inputs(t, num_node_blocks = 2, dist = dists.Categorical(num_cats = V))
            here = multiply(leaf) if below is None else multiply(leaf, below)
            kind = [LowRank(rank = 2), BlockScale(ch_block_size = 2), None][t % 3]
            if t:
                below = summate(here, num_node_blocks = 2, **({} if kind is None else dict(parameterization = kind)))
                nodes.append(below)
        root = summate(here, num_node_blocks = 1, block_size = 1)
    root.init_parameters(perturbation = 3.0)
    pc = juice.compile(root, verbose = False, precision = "fp32").to(DEV)
    low, gated = [[ns for ns in nodes if isinstance(getattr(ns, "parameterization", None), k)] for k in (LowRank, BlockScale)]
    assert low and gated
    every = make_tensors(pc, B)
    cc, (data, missing) = jc.compile(jc.DFA.anything(V), pc), evidence(n, B)
    for on in (low + gated, low, gated, low[:1]):
        given = {ns: every[ns] for ns in on}
        with opened(cc, sum_external_params = given) as decoder:
            assert_close(decoder.marginal(data, missing), pc(data, missing_mask = missing, sum_external_params = given), n)


@pytest.mark.usefixtures("path")
def test_registered_groups_and_shared_tensors():
    n, H, K, B = 4, 8, 4, 3
    pc, nodes = slot_chain(n, H, K)
    ups = [nodes[t][1] for t in range(1, n)]
    pc.register_external_params_group("up", ups)
    given = make_tensors(pc, B, nodes = external(nodes))
    grouped = {ns: ts for ns, ts in given.items() if ns not in ups}
    grouped["up"] = tuple(torch.cat([given[ns][k] for ns in ups], dim = 1) for k in range(3))
    cc, (data, missing) = jc.compile(jc.DFA.contains([[1, 2]], K), pc), evidence(n, B, V = K)
    with opened(cc, sum_external_params = given) as decoder:
        want = decoder.marginal(data, missing)
    with opened(cc, sum_external_params = grouped) as decoder:
        assert torch.equal(decoder.marginal(data, missing), want)
    one = {ns: tuple(t[:1] for t in ts) for ns, ts in given.items()}               # one row for every sample ...
    mixed = {ns: (ts[0], *(t[:1] for t in ts[1:])) for ns, ts in given.items()}    # ... or of some of the tensors
    for few in (one, mixed):
        full = {ns: tuple(t.expand(B, *t.shape[1:]).contiguous() for t in ts) for ns, ts in few.items()}
        with opened(cc, sum_external_params = few) as decoder, torch.no_grad():
            got = decoder.marginal(data, missing)
        with opened(cc, sum_external_params = full) as decoder:
            assert_close(got, decoder.marginal(data, missing), n)


@pytest.mark.usefixtures("path")
def test_another_circuit_of_the_same_structure():
    n, H, K, B = 4, 8, 4, 3
    pc, nodes = slot_chain(n, H, K)
    other, theirs = slot_chain(n, H, K, certain = False)
    c, (data, missing) = jc.DFA.contains([[1, 2]], K), evidence(n, B, V = K)
    given = make_tensors(other, B, nodes = external(theirs))
    with opened(jc.compile(c, other), sum_external_params = given) as decoder:
        want = decoder.marginal(data, missing)
    with opened(jc.compile(c, pc).with_pc(other), sum_external_params = given) as decoder:
        assert torch.equal(decoder.marginal(data, missing), want)


@pytest.mark.usefixtures("path")
def test_what_is_refused(build_pc):
    n, H, K, B = 4, 8, 4, 3
    pc, nodes = slot_chain(n, H, K)
    given = make_tensors(pc, B, nodes = external(nodes))
    cc, wide = jc.compile(jc.DFA.anything(K), pc), jc.compile(jc.DFA.anything(K + 3), pc)
    data, missing = evidence(n, B, V = K)
    with pytest.raises(ValueError, match = "soft_evidence_cat_ids"):               # which tokens the slots are
        wide.marginal(data, missing)
    with pytest.raises(ValueError, match = "soft_evidence_cat_ids"):
        opened(wide, sum_external_params = given).__enter__()
    ids = torch.arange(K, device = DEV).expand(1, n, K).clone()
    for bad in (ids[:, 1:], ids[0], ids.float(), torch.where(ids == 1, 0, ids), ids + 4, ids.cpu()):
        with pytest.raises(ValueError, match = "soft_evidence_cat_ids"):
            opened(wide, sum_external_params = given, soft_evidence_cat_ids = bad).__enter__()
    em = nodes[0][0]
    for bad in ({}, {em: given[em][:2]}, {em: tuple(t[:, :-1] for t in given[em])}, {"none": given[em]},
                {em: tuple(t[:2] if k else t for k, t in enumerate(given[em]))}):
        with pytest.raises(ValueError):
            opened(cc, sum_external_params = bad).__enter__()
    with opened(cc, sum_external_params = given) as decoder, pytest.raises(ValueError, match = "batch"):
        decoder.marginal(data[:2], missing[:2])
    torch.manual_seed(0)
    soft = lambda t: inputs(t, num_node_blocks = 2, dist = dists.SoftEvidenceCategorical(num_cats = V), parameterization = LowRank(rank = 2, top_k = 2))
    with juice.set_block_size(4):
        up = summate(multiply(soft(1)), num_node_blocks = 2, parameterization = LowRank(rank = 2, top_k = 2))
        root = summate(multiply(soft(0), up), num_node_blocks = 1, block_size = 1)
    root.init_parameters()
    with pytest.raises(jc.ConstraintCompileError, match = "top_k"):
        jc.compile(jc.DFA.anything(V), juice.compile(root, verbose = False).to(DEV))

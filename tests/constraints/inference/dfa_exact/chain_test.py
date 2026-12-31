"""
A constrained chain's queries in kernels of their own (:mod:`pyjuice.constraints.inference.dfa_exact.queries.chain`): random
chains of latents -- plain and low-rank sums between them, latents of any size up to 64, an input beside each or none, slots for
a sample's candidates or for the tokens -- under random automata, whatever is observed and asked for, against the sums over a
sample's latents and automaton states in float64 logs, made here from the sums' definitions (:func:`joint`), and against the
layers' passes that every other circuit takes. Which circuits and inputs the kernels take; sums hundreds of bits apart; sessions
and parameters that change.
"""
import gc

import pytest
import torch

import pyjuice as juice
import pyjuice.constraints as jc
import pyjuice.nodes.distributions as dists
from pyjuice.constraints.inference.dfa_exact.compiled import layout as layouts
from pyjuice.constraints.inference.dfa_exact.kernels.c import get_chain_module
from pyjuice.constraints.inference.dfa_exact.queries import automaton, chain as chains, slots
from pyjuice.nodes import inputs, multiply, summate
from pyjuice.parameterizations import LowRank, LowRankTerm

from .conftest import low_rank_scale, opened, sum_weights

DEV = torch.device("cuda:0")
INF = float("inf")


# -------------------------------------------------------------------------------------------------
# Chains, their tensors, automata
# -------------------------------------------------------------------------------------------------

def form(kind, children, g):
    pick = lambda hi: int(torch.randint(1, hi + 1, (), generator = g))
    few = pick(4)
    return {"plain": lambda: None, "rank": lambda: LowRank(rank = pick(5)), "prior": lambda: LowRank(rank = pick(5), child_log_prior = True),
            "terms": lambda: LowRank(terms = (LowRankTerm(pick(3), child_columns = [min(j, few - 1) for j in range(children)]),
                                              LowRankTerm(pick(6))), child_log_prior = pick(2) == 1)}[kind]()


class Chain:
    """``sizes[l]`` the latent under level ``l`` (its children); level ``l`` reads a variable through ``K`` slots where
    ``reads[l]``; ``edges(level, node blocks, child blocks)``: the blocks its sum connects, int64 [2, edges] (all of them).
    ``levels``: every level's ``(sum, the sum over its slots or None, its variable)``, from the root."""

    def __init__(self, sizes, reads, K, ups, emits, seed = 0, block = 4, tied = True, certain = True, edges = None):
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        self.K, self.n, var = K, sum(reads), sum(reads)
        self.levels, below, first = [], None, {}
        with juice.set_block_size(block):
            leaf0 = None
            for l in range(len(sizes) - 1, -1, -1):
                H, parts, table = sizes[l], [], None
                if reads[l]:
                    var -= 1
                    leaf = inputs(var, num_node_blocks = K // block, dist = dists.Categorical(num_cats = K)) if leaf0 is None else \
                        leaf0.duplicate(var, tie_params = True)
                    leaf0 = leaf0 or leaf
                    if tied and H in first:
                        table = first[H].duplicate(multiply(leaf), tie_params = True)
                    else:
                        table = first[H] = summate(multiply(leaf), num_node_blocks = H // block, **self.how(emits[l], K, g, "rank"))
                    parts.append(table)
                parts += [] if below is None else [below]
                M = sizes[l - 1] if l else 1
                blocks = M // block if l else 1
                some = {} if edges is None else dict(edge_ids = edges(l, blocks, H // block))
                below = summate(multiply(*parts), **(dict(num_node_blocks = blocks, **some, **self.how(ups[l], H, g)) if l else
                                                     dict(num_node_blocks = 1, block_size = 1, **some, **self.how(ups[0], H, g))))
                self.levels.append((below, table, var if reads[l] else None))
        self.levels.reverse()
        below.init_parameters(perturbation = 2.0)
        if certain:
            leaf0.set_params(torch.eye(K), normalize = False)
        self.pc = juice.compile(below, verbose = False, precision = "fp32").to(DEV)

    @staticmethod
    def how(kind, children, g, otherwise = None):
        par = form(otherwise if kind == "plain" and otherwise else kind, children, g)
        return {} if par is None else dict(parameterization = par)

    def tensors(self, B, seed = 0, scale = 1.5, which = lambda k: True):
        """Tensors of the low-rank sums (those ``which`` picks by number), a sample's own or (``B = 1``) everyone's."""
        g, out = torch.Generator().manual_seed(seed), {}
        for k, ns in enumerate(ns for level in self.levels for ns in level[:2] if getattr(ns, "parameterization", None) is not None):
            if which(k):
                out[ns] = tuple((torch.randn(s, generator = g) * scale).to(DEV) for s in ns.parameterization.tensor_shapes(ns, B))
        return out

    def weights(self, ns, given, B):
        """log2 of a sum's weights, float64 [B, nodes, children], from their definition."""
        logw = torch.log(sum_weights(self.pc, ns).double()).expand(B, -1, -1)
        if ns in given:
            logw = torch.log_softmax(logw + low_rank_scale(ns.parameterization, given[ns]).expand(B, -1, -1), dim = 2)
        return logw


def random_chain(seed, **kwargs):
    g = torch.Generator().manual_seed(1000 + seed)
    pick = lambda xs: xs[int(torch.randint(len(xs), (), generator = g))]
    L = pick([1, 2, 4, 6, 8])
    reads = [pick([True, True, True, False]) for _ in range(L)]
    reads[-1] = True                                                                   # (under the last latent there is only its input)
    one = pick([4, 8, 32, 64])
    sizes = [one if pick([True, True, False]) else pick([4, 8, 12, 24, 64]) for _ in range(L)]
    kinds = ["plain", "rank", "prior", "terms"]
    return Chain(sizes, reads, pick([4, 8, 20, 64, 100]), [pick(kinds) for _ in range(L)], [pick(kinds[1:]) for _ in range(L)],
                 seed = seed, tied = pick([True, False]), **kwargs)


def random_automaton(V, S, C, seed, dead = 0.35, initial = 0):
    """``S`` states over ``C`` classes, a share ``dead`` of the moves to a state nothing is accepted from."""
    g = torch.Generator().manual_seed(seed)
    delta = torch.randint(0, S, (S + 1, C), generator = g)
    delta[torch.rand(S + 1, C, generator = g) < dead] = S
    delta[S] = S
    accept = [s for s in range(S) if s == initial or float(torch.rand((), generator = g)) < 0.6]
    return jc.DFA(V, torch.randint(0, C, (V,), generator = g), delta, initial, accept)


def some_slots(chain, B, V, seed, none = 0.1):
    """Every sample's and variable's own tokens [B, n, K], a share ``none`` of the slots for none."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.stack([torch.randperm(V, generator = g)[:chain.K] for _ in range(chain.n)]) for _ in range(B)])
    ids[torch.rand(ids.shape, generator = g) < none] = -1
    return ids.to(DEV)


def lse(x, dim):
    return torch.logsumexp(x, dim)


def joint(chain, given, dfa, ids, x, missing, of):
    """``log p(x's observed tokens, accepted)`` of every row of ``x`` [Q, n] under sample ``of[q]``'s tensors: through the
    chain from the root, a value a (latent, automaton state), all in float64 logs."""
    B, Q, S = max([1, *(t.size(0) for ts in given.values() for t in ts), 1 if ids is None else ids.size(0)]), x.size(0), dfa.delta.size(0)
    delta, token_class = dfa.delta.to(DEV), dfa.token_class.to(DEV)
    of = of if B > 1 else torch.zeros_like(of)
    a = torch.full((Q, 1, S), -INF, dtype = torch.float64, device = DEV)
    a[:, 0, dfa.initial] = 0.0
    for up, table, t in chain.levels:
        W = chain.weights(up, given, B)
        c = torch.cat([lse(a[:, :, None, s:s + 32] + W[of][..., None], 1) for s in range(0, S, 32)], dim = 2)   # [Q, children, S]
        if table is None:
            a = c
            continue
        E = chain.weights(table, given, B)                                                                      # [B, children, K]
        token = torch.arange(chain.K, device = DEV).expand(Q, -1) if ids is None else ids[of if ids.size(0) > 1 else torch.zeros_like(of), t]
        ok = (token >= 0) & (missing[:, t, None] | (token == x[:, t, None]))
        e = torch.where(ok[:, None], E[of], -INF)                                                               # [Q, children, K]
        after = delta[:, token_class[token.clamp(min = 0)]].permute(1, 0, 2)                                    # [Q, S, K]
        x_ = (c[:, :, :, None] + e[:, :, None]).flatten(2)                                                      # [Q, children, S K]: by the state after
        to = after.flatten(1)[:, None].expand_as(x_)
        top = torch.full_like(c, -INF).scatter_reduce_(2, to, x_, "amax")
        near = torch.where(torch.isfinite(x_), torch.exp(x_ - top.gather(2, to)), 0.0)
        a = torch.where(torch.isfinite(top), torch.log(torch.zeros_like(top).scatter_add_(2, to, near)) + top, -INF)
    return lse(torch.where(dfa.accept.to(DEV), lse(a, 1), -INF), 1)


def truth(chain, given, dfa, ids, x, missing, targets, V):
    """``(log marginals [B], every target's log conditional [rows, V])``: a target's token by token, by :func:`joint`."""
    B = x.size(0)
    total = joint(chain, given, dfa, ids, x, missing, torch.arange(B, device = DEV))
    rows = targets.nonzero()
    M = rows.size(0)
    if M == 0:
        return total, total.new_zeros(0, V)
    xs, ms = x[rows[:, 0]].repeat_interleave(V, 0), missing[rows[:, 0]].repeat_interleave(V, 0)
    at = torch.arange(M * V, device = DEV)
    xs[at, rows[:, 1].repeat_interleave(V)], ms[at, rows[:, 1].repeat_interleave(V)] = torch.arange(V, device = DEV).repeat(M), False
    many = max(4, min(64, (1 << 24) // (dfa.delta.size(0) * chain.K * max(up.num_ch_nodes for up, _, _ in chain.levels))))  # (rows at once: 128 MB a tensor)
    each = torch.cat([joint(chain, given, dfa, ids, xs[k:k + many], ms[k:k + many], rows[:, 0].repeat_interleave(V)[k:k + many])
                      for k in range(0, M * V, many)]).view(M, V)
    return total, each - lse(each, 1)[:, None]


def assert_marginals(got, want, n):
    got = got.view(-1).double()
    assert torch.equal(torch.isneginf(got), torch.isneginf(want)), (got, want)
    fin = torch.isfinite(want)
    assert ((got[fin] - want[fin]).abs() <= 3e-6 * want[fin].abs() + 2e-5).all(), (got[fin] - want[fin]).abs().max()


def assert_conditionals(got, want, total):
    """Of the same tokens, and as close as fp32 logs of the size of the rows' (their samples' log marginals ``total``) are."""
    want = torch.where(torch.isnan(want), -INF, want)                                              # (a sample with no string)
    assert got.shape == want.shape
    assert torch.equal(torch.isneginf(got), torch.isneginf(want))
    assert not (got > 0).any()
    fin = torch.isfinite(want)
    size = want.abs() + total[:, None].abs().clamp(max = 1e4)
    assert ((got[fin].double() - want[fin]).abs() <= 3e-5 + 5e-7 * size[fin]).all(), ((got[fin].double() - want[fin]).abs() / size[fin]).max()


def evidence(chain, dfa, ids, B, V, seed, share = 0.5):
    """Random evidence, most of it of strings the constraint accepts (a walk of the automaton over the sample's slots)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, V, (B, chain.n), generator = g)
    live = set(dfa.live_states().nonzero()[:, 0].tolist())
    for b in range(B):
        s = dfa.initial
        for t in range(chain.n):
            has = range(chain.K) if ids is None else [int(v) for v in ids[b if ids.size(0) > 1 else 0, t].tolist() if v >= 0]
            good = [v for v in has if dfa.step(s, v) in live]
            if not good:
                break
            x[b, t] = good[int(torch.randint(len(good), (), generator = g))]
            s = dfa.step(s, int(x[b, t]))
    return x.to(DEV), (torch.rand(B, chain.n, generator = g) >= share).to(DEV)


def ask(cc, given, ids, x, missing, targets, **kw):
    args = dict(sum_external_params = given) if given else {}
    args |= {} if ids is None else dict(soft_evidence_cat_ids = ids)
    with opened(cc, precision = "fp32", **args) as d:
        rows, logz = d.conditional(x, missing, targets = targets, return_log_marginal = True, **kw)
        return d.marginal(x, missing), rows, logz


# -------------------------------------------------------------------------------------------------
# The answers
# -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(40))
def test_random_chains(seed):
    chain, B = random_chain(seed), 3
    own = seed % 3                                                                     # the slots: the tokens, every sample's, a sample's own
    V = chain.K if own == 0 else chain.K + 5
    dfa = random_automaton(V, 2 + seed % 7, 2 + seed % 5, seed)
    ids = None if own == 0 else some_slots(chain, B if own == 2 else 1, V, seed)
    cc = jc.compile(dfa, chain.pc)
    if not cc.backend.satisfiable:
        pytest.skip("no string of this length")
    assert cc.backend.chain is not None
    given = chain.tensors(1 if seed % 4 == 3 else B, seed, which = (lambda k: k % 3 != 1) if seed % 5 == 4 else (lambda k: True))
    g = torch.Generator().manual_seed(seed)
    for share in (0.0, 0.5, 0.9):
        x, missing = evidence(chain, dfa, ids, B, V, seed, share)
        targets = missing & (torch.rand(B, chain.n, generator = g) < 0.7).to(DEV)
        total, want = truth(chain, given, dfa, ids, x, missing, targets, V)
        got, rows, logz = ask(cc, given, ids, x, missing, targets)
        assert_marginals(got, total, chain.n)
        assert_conditionals(rows, want, total[targets.nonzero()[:, 0]])
        assert_marginals(logz, total[targets.nonzero()[:, 0]], chain.n)


@pytest.mark.parametrize("normalized", [True, False])
@torch.no_grad()
def test_as_the_circuit_itself(normalized, monkeypatch):
    """Against ``pc(x)`` of every string: whichever sums have tensors, and whatever the parameters of the others add up to."""
    n, K, B = 3, 8, 2
    chain = Chain([4, 8, 4], [True] * n, K, ["prior", "terms", "rank"], ["rank", "terms", "prior"], seed = 3, tied = False)
    if not normalized:
        g = torch.Generator(device = DEV).manual_seed(0)
        for ns in {ns for level in chain.levels for ns in level[:2]}:
            a, b = ns._param_range
            chain.pc.params.data[a:b] *= torch.exp(torch.randn(b - a, device = DEV, generator = g))
    dfa, full = random_automaton(K, 4, 3, 1, dead = 0.2), chain.tensors(B)
    every = torch.cartesian_prod(*[torch.arange(K)] * n).to(DEV)                                       # [strings, n]
    ok = torch.tensor([dfa.accepts(s) for s in every.tolist()], device = DEV)
    x, missing = torch.tensor([[2, 5, 0], [0, 1, 6]], device = DEV), torch.tensor([[True, False, True], [True, True, True]], device = DEV)
    for which in (lambda l, k: True, lambda l, k: k == 0, lambda l, k: k == 1, lambda l, k: (l + k) % 2, lambda l, k: False):
        given = {level[k]: full[level[k]] for l, level in enumerate(chain.levels) for k in range(2) if which(l, k)}
        lp = [chain.pc(every, **(dict(sum_external_params = {ns: tuple(t[b:b + 1].expand(len(every), *t.shape[1:]).contiguous() for t in ts)
                                                             for ns, ts in given.items()}) if given else {})).view(-1).double() for b in range(B)]
        lp = torch.where(ok & ((every == x[:, None]) | missing[:, None]).all(2), torch.stack(lp), -INF)                  # [B, strings]
        want = torch.stack([torch.stack([torch.logsumexp(torch.where(every[:, t] == v, lp[b], -INF), 0) for v in range(K)])
                            for b, t in missing.nonzero().tolist()])
        want = want - torch.logsumexp(want, 1, keepdim = True)
        for on in (True, False):
            monkeypatch.setattr(chains, "ENABLED", on)
            cc = jc.compile(dfa, chain.pc)
            assert (cc.backend.chain is not None) == on
            got, rows, _ = ask(cc, given, None, x, missing, None)
            assert float((got.view(-1).double() - torch.logsumexp(lp, 1)).abs().max()) < 3e-5
            assert torch.equal(torch.isneginf(rows), torch.isneginf(want))
            assert float((rows.double() - want)[torch.isfinite(want)].abs().max()) < 3e-5


@pytest.mark.parametrize("seed", range(6))
def test_as_the_layers_passes(seed, monkeypatch):
    """The same questions to the passes over the circuit's layers."""
    chain, B, V = random_chain(100 + seed), 4, 0
    V = chain.K + 3
    dfa, ids = random_automaton(V, 5, 4, seed), some_slots(chain, B, V, seed)
    given = chain.tensors(B, seed)
    x, missing = evidence(chain, dfa, ids, B, V, seed)
    cc = jc.compile(dfa, chain.pc)
    if not cc.backend.satisfiable:
        pytest.skip("no string of this length")
    got = ask(cc, given, ids, x, missing, None)
    monkeypatch.setattr(chains, "ENABLED", False)
    assert cc.backend.chain is None
    for a, b in zip(got, ask(jc.compile(dfa, chain.pc), given, ids, x, missing, None)):
        assert torch.equal(torch.isneginf(a), torch.isneginf(b))
        fin = torch.isfinite(a)
        assert float((a[fin] - b[fin]).abs().max() if fin.any() else 0.0) < 1e-3


@pytest.mark.parametrize("gap", [40.0, 88.0, 130.0, 400.0])
@pytest.mark.parametrize("where", ["emission", "transition", "both"])
def test_sums_that_lie_far_apart(gap, where):
    """What the constraint or the evidence leaves of a sum may weigh hundreds of nats less than the rest of it: every answer
    keeps the digits of its own size."""
    chain, B = Chain([16, 16, 8, 64], [True] * 4, 8, ["plain", "prior", "rank", "terms"], ["terms"] * 4, seed = 5), 3
    V = chain.K
    dfa = jc.Not(jc.DFA.contains([[k] for k in range(3, V)], V)).automaton()                        # (tokens 0, 1, 2 alone)
    given = chain.tensors(B, 3, scale = 0.8)
    step = torch.tensor([1.0, 0.31, 0.77], device = DEV)
    for l, (up, table, _) in enumerate(chain.levels):
        if where != "transition":
            A, D = given[table][2], given[table][3]                                                 # (the second term: a column a slot)
            A[:, :, 0], D[:, 0, :] = 1.0, 0.0
            D[:, 0, :3] = -gap * step[:, None] * torch.tensor([1.0, 0.9, 1.1], device = DEV)
        if where != "emission" and up in given:
            A, D = given[up][-3 if up.parameterization.child_log_prior else -2], given[up][-2 if up.parameterization.child_log_prior else -1]
            A[:, :, 0], D[:, 0, :] = 1.0, 0.0
            A[:, ::2, 0] = 0.5
            D[:, 0, 1::2] = -gap * step[:, None]
    cc = jc.compile(dfa, chain.pc)
    for share, seed in ((0.0, 0), (0.6, 1), (0.6, 2)):
        x, missing = evidence(chain, dfa, None, B, V, seed, share)
        total, want = truth(chain, given, dfa, None, x, missing, missing, V)
        got, rows, _ = ask(cc, given, None, x, missing, None)
        assert_marginals(got, total, chain.n)
        assert_conditionals(rows, want, total[missing.nonzero()[:, 0]])


@pytest.mark.parametrize("gap", [40.0, 130.0, 400.0, "parameters"])
def test_latents_hard_to_reach(gap):
    """Every accepted string goes through latents that the sums above them all but rule out, at every level: along a decoded
    prefix, past it, and from below. By the children's log prior, or by parameters under fp32's normal numbers."""
    chain, B, V = Chain([8] * 5, [True] * 5, 8, ["prior"] * 5, ["terms"] * 5, seed = 7), 4, 8
    dfa = jc.Not(jc.DFA.contains([[k] for k in range(3, V)], V)).automaton()                        # (tokens 0, 1, 2 alone)
    given = chain.tensors(B, 4, scale = 0.8)
    step, log_prior = torch.tensor([1.0, 0.31, 0.77, 1.3], device = DEV), gap != "parameters"
    gap = gap if log_prior else 94.0
    for up, table, _ in chain.levels:
        if log_prior:
            given[up][2][:, 1::2] = -gap * step[:, None]                                            # (the odd latents')
        else:
            a, b = up._param_range
            chain.pc.params.data[a:b].view(-1, up.ch_block_size, up.block_size)[:, 1::2] = 1e-41
        A, D = given[table][2], given[table][3]
        A[:, :, 0], D[:, 0, :] = 0.0, 0.0
        A[:, ::2, 0], D[:, 0, :3] = 1.0, -4 * gap * step[:, None]                                   # (the tokens, under the others)
    cc = jc.compile(dfa, chain.pc)
    x, some = evidence(chain, dfa, None, B, V, 0)
    for missing in (torch.arange(chain.n, device = DEV)[None] >= torch.tensor([[0], [2], [3], [4]], device = DEV), some):
        total, want = truth(chain, given, dfa, None, x, missing, missing, V)
        got, rows, _ = ask(cc, given, None, x, missing, None)
        assert_marginals(got, total, chain.n)
        assert_conditionals(rows, want, total[missing.nonzero()[:, 0]])


def test_as_many_slots_as_the_kernels_take():
    """1,024 slots, a token each: every token found among a list's -- as a candidate, in any order, and observed --, and its
    answer the exact one. One list's tokens crowd at the end of the table the kernels look them up in, and go on at its start."""
    chain, B, V = Chain([8] * 2, [True] * 2, 1024, ["prior"] * 2, ["terms"] * 2, seed = 3), 8, 151_936
    dfa, ids = random_automaton(V, 5, 60, 3), some_slots(chain, B, V, 3, none = 0.0)
    cc, given, g = jc.compile(dfa, chain.pc), chain.tensors(B), torch.Generator().manual_seed(0)
    end = ((torch.arange(V) * 2654435761 % (1 << 32)) >> 21) >= 2040                                    # (`hashed` in chain.cu, of 2,048)
    crowd, others = end.nonzero()[:, 0], (~end).nonzero()[:, 0]
    ids[0, 0] = torch.cat([crowd[:64], others[torch.randperm(len(others), generator = g)[:960]]])[torch.randperm(1024, generator = g)].to(DEV)
    x, missing = torch.zeros(B, 2, dtype = torch.long, device = DEV), torch.ones(B, 2, dtype = torch.bool, device = DEV)
    assert isinstance(cc.backend.external_inputs(dict(sum_external_params = given, soft_evidence_cat_ids = ids)), chains.Session)
    got, rows, _ = ask(cc, given, ids, x, missing, missing)
    total = joint(chain, given, dfa, ids, x, missing, torch.arange(B, device = DEV))
    assert_marginals(got, total, 2)
    mixed = ids.gather(2, torch.stack([torch.randperm(1024, generator = g) for _ in range(2 * B)]).view(B, 2, 1024).to(DEV))
    mixed = torch.cat([mixed, torch.randint(0, V, (B, 2, 99), generator = g).to(DEV)], 2)
    _, some, _ = ask(cc, given, ids, x, missing, missing, candidates = mixed)
    assert torch.equal(some, rows.gather(1, mixed.flatten(0, 1)))
    at = torch.arange(B, device = DEV).repeat_interleave(1024)                                                  # every first token observed
    xs = torch.stack([ids[:, 0].flatten(), torch.zeros_like(at)], 1)
    ms = torch.tensor([[False, True]], device = DEV).expand(B * 1024, -1)
    each = joint(chain, given, dfa, ids, xs, ms, at).view(B, 1024)
    assert_conditionals(rows[0::2].gather(1, ids[:, 0]), each - total[:, None], total)
    for k in range(0, 1024, 97):
        one, _, _ = ask(cc, given, ids, torch.stack([ids[:, 0, k], x[:, 1]], 1), ms[:B], None)
        assert_marginals(one, each[:, k], 2)


@pytest.fixture(params = ["the part", "all of it"])
def told(request, monkeypatch):
    """What the kernels are told of an automaton: the part that a session's slots lead to, where that has few columns; or, as where it has not, all of it."""
    if request.param == "all of it":
        monkeypatch.setattr(chains, "COLUMNS", 0)
    return request.param


@pytest.fixture
def all_of_it(monkeypatch):
    """... that."""
    monkeypatch.setattr(chains, "COLUMNS", 0)


def test_many_columns():
    """An automaton as wide as fits a block of the device, every column with many next ones that all differ, and one state wider; and automata whose columns a string's end does not tell apart, or in two."""
    chain, B = Chain([8] * 5, [True] * 5, 20, ["prior"] * 5, ["terms"] * 5), 2
    given, most, some = chain.tensors(B), chains.COLUMNS, (torch.rand(100, generator = torch.Generator().manual_seed(1)) < 0.6).nonzero()[:, 0].tolist()
    for S in (most, most + 1):
        for step, accept, columns in ((1, range(S), 1), (5, range(0, S, 2), 2 if S % 2 == 0 else S // 5), (1, [q for q in some if q < S], S if S <= most else -1)):        # (token v leads v states on, or further)
            c = jc.DFA(20, torch.arange(20), (torch.arange(S)[:, None] * step + torch.arange(20)[None] + step // 5) % S, 0, list(accept))
            cc = jc.compile(c, chain.pc)
            with opened(cc, sum_external_params = given) as d:
                d.marginal(torch.zeros(B, 5, dtype = torch.long), torch.ones(5, dtype = torch.bool))
                assert d._external.made.columns == columns
            for share in (0.0, 0.3, 0.7):
                x, missing = evidence(chain, c, None, B, 20, S, share)
                total, want = truth(chain, given, c, None, x, missing, missing, 20)
                got, rows, _ = ask(cc, given, None, x, missing, None)
                assert_marginals(got, total, chain.n)
                assert_conditionals(rows, want, total[missing.nonzero()[:, 0]])
        assert cc.backend.max_width == S


@pytest.fixture(params = [True, False], ids = ["reached", "every"])
def reached(request):
    """What stands below the columns of a wide automaton: of those that a sample's slots lead to, or, as where they are few, of every one."""
    few = get_chain_module().few
    was = few(*((-1, 0) if request.param else (1 << 30, 0)))
    yield request.param
    few(*was)


@pytest.mark.parametrize("seed", range(12))
def test_a_wide_automaton(seed, reached, all_of_it, monkeypatch):
    """More states at a position than a block of the device takes: what decoding asks a level a launch, other questions by the
    layers' passes (or by sweeps: ``slots_test.py``), in one session, in any order -- the exact answers."""
    g = torch.Generator().manual_seed(seed)
    pick = lambda xs: xs[int(torch.randint(len(xs), (), generator = g))]
    L, B = pick([4, 5, 6]), 3
    reads = [pick([True] * 4 + [False]) for _ in range(L - 3)] + [True] * 3
    kinds, own, many = ["plain", "rank", "prior", "terms"], seed % 3, seed >= 10                        # (many moves a column)
    chain = Chain([pick([4, 8, 12, 32]) for _ in range(L)], reads, 100 if many else pick([12, 20, 40]), [pick(kinds) for _ in range(L)],
                  [pick(kinds[1:]) for _ in range(L)], seed = seed, tied = pick([True, False]))
    n, V = chain.n, chain.K if own == 0 else chain.K + 5
    dfa = random_automaton(V, pick([150, 250, 400]), V, seed, dead = 0.02 if many else pick([0.1, 0.4]), initial = seed % 4 * 9)
    ids = None if own == 0 else some_slots(chain, B if own == 2 else 1, V, seed)
    given, cc = chain.tensors(1 if seed % 4 == 3 else B, seed), jc.compile(dfa, chain.pc)
    assert max(cc.backend.width_per_boundary.tolist()[:-1]) > 64 and cc.backend.chain is not None
    x, _ = evidence(chain, dfa, ids, B, V, seed)
    if seed % 2:
        x[1, 0] = (x[1, 0] + 1) % V                                                                     # (whatever: maybe of no string)
    passes = []
    monkeypatch.setattr(slots, "ENABLED", False)
    real = chains.Session.general
    monkeypatch.setattr(chains.Session, "general", lambda session: passes.append(1) or real(session))
    args = dict(sum_external_params = given) | ({} if ids is None else dict(soft_evidence_cat_ids = ids))
    one = torch.arange(n, device = DEV)
    with opened(cc, precision = "fp32", **args) as d:
        assert isinstance(d._external, chains.Session)
        for p in torch.randperm(n + 1, generator = g).tolist():
            each = torch.tensor([p, p, min(p + 1, n)] if pick([0, 1]) else [p] * 3, device = DEV)          # (a sample's prefix may be longer)
            missing = one[None] >= each[:, None]
            targets = one[None] == each[:, None]
            total, want = truth(chain, given, dfa, ids, x, missing, targets, V)
            assert_marginals(d.marginal(x, missing), total, n)
            rows, logz = d.conditional(x, missing, targets = targets, return_log_marginal = True)
            assert_conditionals(rows, want, total[targets.nonzero()[:, 0]])
            assert_marginals(logz, total[targets.nonzero()[:, 0]], n)
            few = torch.randint(-1, V + 2, (B, n, 9), generator = g).to(DEV)
            some = d.conditional(x, missing, targets = targets, candidates = few)
            for row, r, (b, t) in zip(rows, some, targets.nonzero().tolist()):
                assert r.tolist() == [float(row[v]) if 0 <= v < V else -INF for v in few[b, t].tolist()]
            assert not passes
        for share in (0.3, 0.6):                                                                        # what the kernels leave to the passes
            missing = torch.rand(B, n, generator = g).to(DEV) >= share
            missing[0, 0], missing[0, 1] = True, False
            total, want = truth(chain, given, dfa, ids, x, missing, missing, V)
            assert_marginals(d.marginal(x, missing), total, n)
            assert_conditionals(d.conditional(x, missing), want, total[missing.nonzero()[:, 0]])
        assert len(passes) == 4
        missing = one[None].expand(B, -1) >= 1
        total, want = truth(chain, given, dfa, ids, x, missing, missing, V)                             # (every missing position: theirs too)
        assert_conditionals(d.conditional(x, missing), want, total[missing.nonzero()[:, 0]])
        assert len(passes) == (5 if n > 2 else 4)
    if ids is None:                                                                                     # no session: the parameters alone
        total, want = truth(chain, {}, dfa, None, x, one[None].expand(B, -1) >= 1, one[None].expand(B, -1) == 1, V)
        assert_marginals(cc.marginal(x, one >= 1), total, n)
        assert_conditionals(cc.conditional(x, one >= 1, targets = [1]), want, total)


@pytest.mark.parametrize("states, dead", [(20, 0.4), (150, 0.95)])
def test_hundreds_of_classes(states, dead, reached, told):
    """Most tokens a class of their own, under an automaton of few columns and of many."""
    chain = Chain([8] * 3, [True] * 3, 600, ["prior"] * 3, ["rank"] * 3, seed = 4)
    dfa = random_automaton(600, states, 600, 4, dead = dead)
    cc = jc.compile(dfa, chain.pc)
    assert cc.backend.automaton.num_classes > 256
    given, (x, _) = chain.tensors(2, 4), evidence(chain, dfa, None, 2, 600, 4)
    for p in range(3):
        missing = (torch.arange(3, device = DEV) >= p).expand(2, 3)
        targets = missing & (torch.arange(3, device = DEV) == p)
        total, want = truth(chain, given, dfa, None, x, missing, targets, 600)
        got, rows, _ = ask(cc, given, None, x, missing, targets)
        assert_marginals(got, total, 3)
        assert_conditionals(rows, want, total)


@pytest.mark.parametrize("states, classes, B", [(9000, 40, 2), (3000, 700, 3), (300, 30, 70)])
@pytest.mark.parametrize("own", [True, False])
def test_the_columns_that_the_slots_lead_to(states, classes, B, own, all_of_it):
    """Thousands of columns; hundreds of moves from one, or thousands of columns that lead to the same few; more samples than blocks of the device at a boundary. Rows of the columns alone that a sample's
    slots lead to, or of every one: the same bits, for a session's first question and later ones, on along the string, back from it, and along another."""
    V, module = 900, get_chain_module()
    chain = Chain([8, 4, 12, 8], [True, True, True, True], 48, ["prior", "plain", "terms", "prior"], ["rank"] * 4, seed = 2)
    g = torch.Generator().manual_seed(states)
    delta = (torch.arange(states + 1)[:, None] * 31 + torch.arange(classes) * 17 + 1) % states           # (a class a next state: few sets of classes)
    delta[torch.rand(delta.shape, generator = g) < (0.2 if classes > 100 else 0.5)] = states
    delta[:, : classes // 5] = 7                                                                         # (where thousands go)
    delta[states] = states
    dfa = jc.DFA(V, torch.randint(0, classes, (V,), generator = g), delta, 0, list(range(states)))
    ids, given = some_slots(chain, B if own else 1, V, states), chain.tensors(B, 5)
    cc = jc.compile(dfa, chain.pc)
    assert cc.backend.width_per_boundary.max() > (4000 if states > 5000 else 200)
    x, _ = evidence(chain, dfa, ids, B, V, 1)
    y = torch.where(torch.rand(x.shape, device = DEV) < 0.3, torch.randint(0, V, x.shape, device = DEV), x)  # (another, partly of no slot)
    starts = [[0, 1, 2, 3], [2, 3, 1, 0], [3, 0]]
    held = {}
    def answers(packed):
        was, out = module.few(*((-1, 0) if packed else (1 << 30, 0))), []
        try:
            for order in starts:
                with opened(cc, precision = "fp32", sum_external_params = given, soft_evidence_cat_ids = ids) as d:
                    for k, p in enumerate(order):
                        for z in (x, y) if k else (x,):
                            each = (torch.arange(B, device = DEV) % 2 * (p < 3) + p)[:, None]             # (every other sample a token on)
                            at = torch.arange(4, device = DEV)[None]
                            out += d.conditional(z, at >= each, targets = at == each, return_log_marginal = True)
                        held.setdefault(packed, []).append(d._external.made.rows)
        finally:
            module.few(*was)
        return out
    packed, every = answers(True), answers(False)
    assert len(packed) == len(every) and all(torch.equal(a, b) for a, b in zip(packed, every))
    assert any(torch.isfinite(a).any() for a in packed)
    # the rows, a level's of a variable each: as many as the automaton, stepped from where a sample's first tokens (of the first question) end by its slots, has states
    classes_of, first = dfa._token_class[ids.cpu().clamp(min = 0)], [b % 2 for b in range(B)]
    rows = 0
    for b in range(ids.size(0)):
        begin = [(first[k], dfa.run(x[k, : first[k]].tolist())) for k in ([b] if own else range(B))]
        at = set()
        for t in range(4):
            at |= {s for p, s in begin if p == t}
            at.discard(states)
            rows += len(at) * (1 if own else B)
            on = [int(c) for c, v in zip(classes_of[b, t], ids[b, t].tolist()) if v >= 0]
            at = set(dfa._delta[sorted(at)][:, on].unique().tolist()) if at else at
    assert held[False] == [int(cc.backend.width_per_boundary[:4].sum()) * B] * len(held[False]) and held[True][0] == rows < held[False][0]


def test_a_wide_automaton_and_the_memory(all_of_it, monkeypatch):
    """What stands under the latents, of the columns of a wide automaton that a sample's slots lead to, may take a share of the device's memory, did they lead to all: a batch it is not enough for is the
    layers' passes'."""
    chain = Chain([8] * 3, [True] * 3, 20, ["prior"] * 3, ["rank"] * 3, seed = 3)
    dfa = random_automaton(20, 200, 20, 3, dead = 0.1)
    size = 4 * 64 * sum(jc.compile(dfa, chain.pc).backend.width_per_boundary.tolist()[:-1])
    monkeypatch.setattr(chains, "SHARE", 2.5 * size / torch.cuda.get_device_properties(DEV).total_memory)
    cc, passes, real = jc.compile(dfa, chain.pc), [], chains.Session.general
    monkeypatch.setattr(slots, "ENABLED", False)
    monkeypatch.setattr(chains.Session, "general", lambda session: passes.append(1) or real(session))
    assert cc.backend.chain.widened() and cc.backend.chain.most_batch == 2
    for B in (1, 2, 3):
        given, x = chain.tensors(B, B), torch.zeros(B, 3, dtype = torch.long, device = DEV)
        missing = torch.ones(B, 3, dtype = torch.bool, device = DEV)
        targets = missing & (torch.arange(3, device = DEV) == 0)
        total, want = truth(chain, given, dfa, None, x, missing, targets, 20)
        with opened(cc, precision = "fp32", sum_external_params = given) as d:
            assert isinstance(d._external, chains.Session)
            assert_conditionals(d.conditional(x, missing, targets = targets), want, total)
            assert len(passes) == (B > 2)


@pytest.mark.parametrize("on_host", [True, False])
def test_an_automaton_s_moves(on_host, monkeypatch):
    """What the host keeps of an automaton, laid out there or, a large one, on the device: from every state, the column of the next one by class. With more moves than it may
    keep, no kernels."""
    if not on_host:
        monkeypatch.setattr(layouts, "TABLE_STEPS", 0)
        monkeypatch.setattr(layouts, "_layout", lambda *args, own = layouts._layout, **kept: made.append(len(made)) or own(*args, **kept))
    made = []
    pc = juice.compile(juice.structures.HMM(seq_length = 5, num_latents = 8, num_emits = 50), verbose = False, precision = "fp32").to(DEV)
    for seed in range(3):
        dfa = random_automaton(50, [3, 40, 40][seed], 12, seed, dead = [0.6, 0.6, 0.0][seed], initial = seed)
        layout = jc.compile(dfa, pc).backend.layout
        assert layout.moves is not None and len(made) == (0 if on_host else seed + 1)
        first, classes, to, place, states = (table.long() for table in automaton.live_moves(layout))
        S, n = first.numel() - 2, layout.n
        assert first[S] == first[S + 1] == classes.numel() and (place[:, S] == -1).all() and (place[0, :S] >= 0).sum() == 1 and place[n].max() == 0
        for t in range(n):
            for q in range(int(layout.width[t])):
                a, b = int(first[states[t, q]]), int(first[states[t, q] + 1])
                assert (classes[a:b].diff() > 0).all()                                                  # (in order)
                got = torch.full((layout.num_classes,), -1).scatter_(0, classes[a:b], place[t + 1, to[a:b]])
                assert torch.equal(got, layout.next_col_at(t)[q].long().cpu().clamp(min = -1, max = 0 if t + 1 == n else None))
        for most in (classes.numel(), classes.numel() - 1):
            with monkeypatch.context() as m:
                m.setattr(automaton, "MOVES", most)
                assert (automaton.live_moves(layout) is None) == (most < classes.numel())
                assert (jc.compile(dfa, pc).backend.prefixes is None) == (most < classes.numel())
        for most in ((n + 1) * (S + 1), (n + 1) * (S + 1) - 1):
            with monkeypatch.context() as m:
                m.setattr(automaton, "PLACES", most)
                assert (automaton.live_moves(layout) is None) == (most < (n + 1) * (S + 1))


def test_an_open_end():
    """More states at the end than the kernels take columns, few before it: accepted all, they are one."""
    chain, B, V = Chain([8] * 4, [True, True, False, True], 40, ["prior"] * 4, ["terms"] * 4, seed = 2), 3, 40
    q, v = torch.arange(50)[:, None], torch.arange(V)[None]
    delta = torch.full((357, V), 356)                                                                   # (356: nothing is accepted from it)
    delta[0], delta[1:6], delta[6:56] = 1 + v % 5, 6 + (9 * q[:5] + v) % 50, 56 + (7 * q + v) % 300     # 5 states after a token, 50 after two, 300
    c = jc.DFA(V, torch.arange(V), delta, 0, [s for s in range(56, 356) if s % 6])
    cc, given = jc.compile(c, chain.pc), chain.tensors(B)
    widths = cc.backend.width_per_boundary.tolist()
    assert max(widths[:-1]) <= chains.COLUMNS < widths[-1] and cc.backend.chain is not None
    for share in (0.0, 0.4, 1.0):
        x, missing = evidence(chain, c, None, B, V, 3, share)
        total, want = truth(chain, given, c, None, x, missing, missing, V)
        got, rows, _ = ask(cc, given, None, x, missing, None)
        assert_marginals(got, total, chain.n)
        assert_conditionals(rows, want, total[missing.nonzero()[:, 0]])


def test_ranks_and_blocks():
    """Terms of up to 128 ranks together, ranks no four divide, sums that connect some blocks alone -- latents with no parent
    among them --, and plain sums whose weights are not normalized."""
    form_ = {"terms": lambda k: LowRank(terms = (LowRankTerm(37, child_columns = [j % 3 for j in range(k)]), LowRankTerm(91)), child_log_prior = True),
             "rank": lambda k: LowRank(rank = 100), "prior": lambda k: LowRank(rank = 64, child_log_prior = True), "plain": lambda k: None}

    class Ranks(Chain):
        @staticmethod
        def how(kind, children, g, otherwise = None):
            par = form_[otherwise if kind == "plain" and otherwise else kind](children)
            return {} if par is None else dict(parameterization = par)

    def edges(l, nodes, children):
        return torch.tensor([[0, 0], [1, 2]]) if l == 0 else torch.tensor([[0, 0, 1, 2, 2, 3], [0, 2, 2, 1, 3 if l == 2 else 0, 1]])
    for how in (None, edges):
        chain, B, V = Ranks([16] * 5, [True, True, False, True, True], 40, ["prior", "plain", "rank", "terms", "plain"],
                            ["terms", "rank", "rank", "prior", "terms"], seed = 11, edges = how), 3, 45
        for l, factor in ((1, 3.0), (4, 0.25)):
            a, b = chain.levels[l][0]._param_range
            chain.pc.params.data[a:b] *= factor
        dfa, ids, given = random_automaton(V, 4, 6, 2, dead = 0.2), some_slots(chain, B, V, 5), chain.tensors(B, 6, scale = 0.15)
        cc = jc.compile(dfa, chain.pc)
        assert cc.backend.chain is not None
        for share in (0.0, 0.5, 0.8):
            x, missing = evidence(chain, dfa, ids, B, V, 7, share)
            total, want = truth(chain, given, dfa, ids, x, missing, missing, V)
            got, rows, _ = ask(cc, given, ids, x, missing, None)
            assert_marginals(got, total, chain.n)
            assert_conditionals(rows, want, total[missing.nonzero()[:, 0]])


def test_every_sample_its_own_questions():
    """Samples with nothing asked, everything observed, nothing observed, impossible evidence, in one query; a target before,
    between and after what is observed; candidates that repeat, pad, or no slot stands for."""
    chain, B, V = Chain([8, 12, 8, 8], [True, False, True, True], 8, ["rank"] * 4, ["terms"] * 4), 6, 11
    dfa = (jc.DFA.contains([[i, j] for i in range(5) for j in range(4, 9)], V) & jc.Not(jc.DFA.contains([[10]], V))).automaton()
    ids, given = some_slots(chain, B, V, 1), chain.tensors(B)
    x, _ = evidence(chain, dfa, ids, B, V, 1)
    M = torch.tensor([[0, 0, 0], [1, 1, 1], [1, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype = torch.bool, device = DEV)
    T = torch.tensor([[0, 0, 0], [1, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 1]], dtype = torch.bool, device = DEV)
    x[5, 0] = 10                                                                                        # (no accepted string has it)
    total, want = truth(chain, given, dfa, ids, x, M, T, V)
    assert float(total[5]) == -INF
    cc = jc.compile(dfa, chain.pc)
    got, rows, logz = ask(cc, given, ids, x, M, T)
    assert_marginals(got, total, chain.n)
    assert_conditionals(rows, want, total[T.nonzero()[:, 0]])
    assert_marginals(logz, total[T.nonzero()[:, 0]], chain.n)
    few = torch.randint(-1, V + 2, (B, chain.n, 9), generator = torch.Generator().manual_seed(0)).to(DEV)
    few[:, :, 3] = few[:, :, 2]
    _, some, _ = ask(cc, given, ids, x, M, T, candidates = few)
    for row, one, (b, t) in zip(rows, some, T.nonzero().tolist()):
        for v, p in zip(few[b, t].tolist(), one.tolist()):
            assert p == (float(row[v]) if 0 <= v < V else -INF)
    _, listed, _ = ask(cc, given, ids, x, M, T, candidates = ids)                                       # (the slots themselves, in their order)
    for row, one, (b, t) in zip(rows, listed, T.nonzero().tolist()):
        s = ids[b, t]
        assert torch.equal(one, torch.where(s >= 0, row[s.clamp(min = 0)], -INF))


def test_many_samples():
    """A batch of more targets than a grid's side; the same rows whatever batch they are in."""
    chain, V = Chain([8] * 3, [True] * 3, 8, ["prior"] * 3, ["terms"] * 3), 8
    dfa = random_automaton(V, 4, 3, 1, dead = 0.1)
    B = 24000
    given = chain.tensors(1)
    cc = jc.compile(dfa, chain.pc)
    x, missing = torch.zeros(B, 3, dtype = torch.long, device = DEV), torch.ones(B, 3, dtype = torch.bool, device = DEV)
    missing[1::2, 0] = False
    x[1::2, 0] = torch.randint(0, V, (B // 2,), device = DEV, generator = torch.Generator(device = DEV).manual_seed(0))
    got, rows, _ = ask(cc, given, None, x, missing, None)
    total, want = truth(chain, given, dfa, None, x[:32], missing[:32], missing[:32], V)
    assert rows.size(0) == int(missing.sum()) > 65535 // 2
    assert_marginals(got[:32], total, 3)
    assert_conditionals(rows[:want.size(0)], want, total[missing[:32].nonzero()[:, 0]])
    order = torch.stack([missing.nonzero()[:, 0], missing.nonzero()[:, 1]], 1)
    for v in range(V):                                                                                  # (every sample of a kind: the same rows)
        same = (~missing[:, 0] & (x[:, 0] == v))[order[:, 0]] & (order[:, 1] == 1)
        assert bool((rows[same] == rows[same][:1]).all())


def test_a_vocabulary_of_over_a_million_tokens():
    """The slots' tokens are looked through half a million of the vocabulary at a time: one that two slots have, in whatever
    stretch, is named, and one past the last; and tokens of every stretch are scored."""
    chain, B, V = Chain([8] * 2, [True] * 2, 100, ["rank"] * 2, ["terms"] * 2), 2, 1_200_000
    dfa = random_automaton(V, 3, 4, 0, dead = 0.1)
    cc, given, ids = jc.compile(dfa, chain.pc), chain.tensors(B), some_slots(chain, B, V, 0)
    for token, slots in ((0, [7, 60]), (524_287, [7, 60]), (524_288, [0, 99]), (1_048_576, [7, 8]), (V - 1, [98, 99]), (V, [7])):
        wrong = torch.where(ids == token, -1, ids)
        wrong[1, 1, slots] = token
        busy = torch.ones(6000, 6000, device = DEV)                                                     # (the check waits for it)
        for _ in range(20):
            busy = busy @ busy
        with pytest.raises(ValueError, match = "distinct"):
            opened(cc, sum_external_params = given, soft_evidence_cat_ids = wrong).__enter__()
    assert isinstance(cc.backend.external_inputs(dict(sum_external_params = given, soft_evidence_cat_ids = ids)), chains.Session)
    x, _ = evidence(chain, dfa, ids, B, V, 0)
    missing = torch.tensor([[True, True], [False, True]], device = DEV)
    got, rows, _ = ask(cc, given, ids, x, missing, missing)
    total = joint(chain, given, dfa, ids, x, missing, torch.arange(B, device = DEV))
    assert_marginals(got, total, 2)
    for row, (b, t) in zip(rows, missing.nonzero().tolist()):
        tokens = ids[b, t][ids[b, t] >= 0]
        assert int(tokens.min()) < 524_288 and int(tokens.max()) >= 1_048_576
        xs, ms = x[b].repeat(tokens.numel(), 1), missing[b].repeat(tokens.numel(), 1)
        xs[:, t], ms[:, t] = tokens, False
        want = joint(chain, given, dfa, ids, xs, ms, torch.full((tokens.numel(),), b, device = DEV)) - total[b]
        assert_conditionals(row[tokens][None], want[None], total[b:b + 1])
        assert int(torch.isfinite(row).sum()) == int(torch.isfinite(want).sum()) > 20


# -------------------------------------------------------------------------------------------------
# What the kernels take
# -------------------------------------------------------------------------------------------------

def test_which_circuits_and_inputs(monkeypatch):
    """A circuit, an automaton or inputs the kernels do not read go through the layers, and the answers agree."""
    any_, taken = lambda pc, V: jc.compile(jc.DFA.anything(V), pc), lambda cc, **kw: isinstance(cc.backend.external_inputs(kw), chains.Session)
    chain, B = Chain([8] * 3, [True] * 3, 8, ["rank"] * 3, ["terms"] * 3), 3
    cc, given = any_(chain.pc, 8), chain.tensors(B)
    assert taken(cc, sum_external_params = given)
    x, missing = evidence(chain, cc.constraint.automaton(), None, B, 8, 0)
    want = truth(chain, given, cc.constraint.automaton(), None, x, missing, missing, 8)
    apart = {ns: tuple(torch.stack([t, t], -1)[..., 0] for t in ts) for ns, ts in given.items()}         # (every other place of a tensor)
    assert not taken(cc, sum_external_params = apart)
    for tensors in (given, apart):
        got, rows, _ = ask(cc, tensors, None, x, missing, None)
        assert_marginals(got, want[0], chain.n)
        assert float((rows.exp() - want[1].exp()).abs().max()) < 2e-5
    # slots that are certain of no value, or of another one's: distributions of their own
    other = Chain([8] * 3, [True] * 3, 8, ["rank"] * 3, ["terms"] * 3, certain = False)
    assert any_(other.pc, 8).backend.chain is not None and not taken(any_(other.pc, 8), sum_external_params = other.tensors(B))
    # more latents than 64
    big = Chain([128] * 2, [True] * 2, 8, ["rank"] * 2, ["terms"] * 2)
    assert any_(big.pc, 8).backend.chain is None
    # another device's: the circuit moves, and its chain is made again
    assert any_(chain.pc, 8).backend.chain is not cc.backend.chain
    monkeypatch.setattr(chains, "ENABLED", False)
    assert cc.backend.chain is None


def test_groups_and_shared_rows():
    """Tensors of a registered group (a sample's slices apart), one row for every sample, copies that share theirs."""
    chain, B, V = Chain([8] * 4, [True] * 4, 8, ["plain", "prior", "prior", "prior"], ["terms"] * 4, seed = 2), 3, 8
    dfa = random_automaton(V, 4, 4, 2, dead = 0.2)
    cc, given = jc.compile(dfa, chain.pc), None
    ups = [up for up, _, _ in chain.levels[1:]]
    r = {up.parameterization.rank for up in ups}
    given = chain.tensors(B)
    x, missing = evidence(chain, dfa, None, B, V, 0)
    want = ask(cc, given, None, x, missing, None)
    total, rows = truth(chain, given, dfa, None, x, missing, missing, V)
    assert_marginals(want[0], total, chain.n)
    assert_conditionals(want[1], rows, total[missing.nonzero()[:, 0]])
    emits = [table for _, table, _ in chain.levels]
    chain.pc.register_external_params_group("emits", emits)
    grouped = {ns: ts for ns, ts in given.items() if ns not in emits}
    grouped["emits"] = tuple(torch.cat([given[ns][k] for ns in emits], dim = 1) for k in range(len(given[emits[0]])))
    assert isinstance(cc.backend.external_inputs(dict(sum_external_params = grouped)), chains.Session)
    for a, b in zip(want, ask(cc, grouped, None, x, missing, None)):
        assert torch.equal(a, b)
    one = {ns: tuple(t[:1] for t in ts) for ns, ts in given.items()}
    mixed = {ns: (ts[0], *(t[:1] for t in ts[1:])) for ns, ts in given.items()}
    for few in (one, mixed):
        full = {ns: tuple(t.expand(B, *t.shape[1:]).contiguous() for t in ts) for ns, ts in few.items()}
        for a, b in zip(ask(cc, few, None, x, missing, None), ask(cc, full, None, x, missing, None)):
            assert torch.equal(a, b)


def test_copies_that_share_their_tensors():
    """``tie_external``: the source's tensors are its copies' too."""
    n, H, K, B = 4, 8, 8, 3
    torch.manual_seed(0)
    with juice.set_block_size(4):
        leaf = inputs(n - 1, num_node_blocks = K // 4, dist = dists.Categorical(num_cats = K))
        em = summate(multiply(leaf), num_node_blocks = H // 4, parameterization = LowRank(rank = 3, tie_external = True))
        below = summate(multiply(em), num_node_blocks = H // 4, parameterization = LowRank(rank = 2, tie_external = True))
        for t in range(n - 2, -1, -1):
            e = em.duplicate(multiply(leaf.duplicate(t, tie_params = True)), tie_params = True)
            here = multiply(e, below)
            below = summate(here, num_node_blocks = H // 4, parameterization = LowRank(rank = 2)) if t else \
                summate(here, num_node_blocks = 1, block_size = 1)
    below.init_parameters(perturbation = 2.0)
    leaf.set_params(torch.eye(K), normalize = False)
    pc = juice.compile(below, verbose = False, precision = "fp32").to(DEV)
    given = {}
    for ns in pc.external_params_nodes:
        owner = ns.parameterization.storage_owner(ns)
        if owner not in given:
            given[owner] = tuple(torch.randn(s, device = DEV) for s in ns.parameterization.tensor_shapes(owner, B))
    cc = jc.compile(jc.DFA.anything(K), pc)
    assert isinstance(cc.backend.external_inputs(dict(sum_external_params = given)), chains.Session)
    x, missing = torch.randint(0, K, (B, n), device = DEV), torch.rand(B, n, device = DEV) < 0.5
    with opened(cc, sum_external_params = given) as d:
        assert float((d.marginal(x, missing) - pc(x, missing_mask = missing, sum_external_params = given)).abs().max()) < 1e-4


def test_a_session_and_the_parameters():
    """A session keeps the parameters its first query found, until it is reset; a query without a session reads them as they
    are; a closed session holds no memory."""
    chain, V = Chain([64] * 6, [True] * 6, 64, ["prior"] * 6, ["terms"] * 6), 64
    dfa, B = random_automaton(V, 5, 4, 3, dead = 0.2), 2
    cc, given = jc.compile(dfa, chain.pc), chain.tensors(B)
    x, missing = evidence(chain, dfa, None, B, V, 0)

    def change(seed):
        with torch.no_grad():
            chain.pc.params.mul_(torch.exp(torch.randn(chain.pc.params.shape, device = DEV, generator = torch.Generator(device = DEV).manual_seed(seed))))
            chain.pc._normalize_parameters(chain.pc.params)
    now = lambda tensors: joint(chain, tensors, dfa, None, x, missing, torch.arange(B, device = DEV))
    with opened(cc, sum_external_params = given) as d:
        before = now(given)
        assert_marginals(d.marginal(x, missing), before, chain.n)
        change(0)
        assert_marginals(d.marginal(x, missing), before, chain.n)
        d.reset()
        assert_marginals(d.marginal(x, missing), now(given), chain.n)
    for seed in (1, 2):
        change(seed)
        assert_marginals(cc.marginal(x, missing), now({}), chain.n)
        with cc.decoder() as d:
            assert_marginals(d.marginal(x, missing), now({}), chain.n)
            before = now({})
            change(seed + 5)
            assert_marginals(d.marginal(x, missing), before, chain.n)
    gc.collect()
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated()
    with opened(cc, sum_external_params = given) as d:
        d.marginal(x, missing)
        assert torch.cuda.memory_allocated() > held
    assert torch.cuda.memory_allocated() <= held + 4096


def test_a_session_decodes_token_by_token():
    """Every step of a session against a session of its own: the same bits, and strings the constraint accepts."""
    chain, B, V = Chain([8, 64, 64, 32, 8, 8], [True] * 6, 20, ["prior"] * 6, ["terms"] * 6), 5, 23
    dfa = jc.DFA.contains([[1, 2], [5, 3, 4], [7]], V)
    ids, given = some_slots(chain, B, V, 4, none = 0.0), chain.tensors(B)
    cc = jc.compile(dfa, chain.pc)
    x, g = torch.zeros(B, chain.n, dtype = torch.long, device = DEV), torch.Generator(device = DEV).manual_seed(0)
    with opened(cc, sum_external_params = given, soft_evidence_cat_ids = ids) as d:
        steps = []
        for t in range(chain.n):
            miss = torch.arange(chain.n, device = DEV).expand(B, chain.n) >= t
            row = d.conditional(x, miss, targets = [t])
            steps.append((x.clone(), miss, t, row))
            x[:, t] = torch.multinomial(row.exp(), 1, generator = g)[:, 0]
    assert all(dfa.accepts(s) for s in x.tolist())
    for xs, miss, t, row in steps:
        with opened(cc, sum_external_params = given, soft_evidence_cat_ids = ids) as d:
            assert torch.equal(d.conditional(xs, miss, targets = [t]), row)


def test_a_session_whose_evidence_changes():
    """One session asked about other strings, not longer ones: nothing of the last question is left in an answer. What it did
    not make, it finds full of NaN."""
    chain, B, V = Chain([8] * 6, [True] * 6, 12, ["prior"] * 6, ["terms"] * 6, seed = 1), 1, 12
    dfa = jc.DFA(V, torch.arange(V), (torch.arange(24)[:, None] * 5 + torch.arange(V)[None]) % 24, 0, list(range(0, 24, 3)))   # (every token to a state of its own)
    cc, given = jc.compile(dfa, chain.pc), chain.tensors(B)
    for own in (1, 3):                                                                                  # (tensors of every sample's, or its own)
        given, g = chain.tensors(own), torch.Generator().manual_seed(0)
        torch.cuda.empty_cache()
        full = torch.full((1 << 25,), float("nan"), device = DEV)
        del full
        with opened(cc, sum_external_params = given) as d:
            for observed in ([0], [0], [0, 1, 2], [0, 1, 3], [1], [], [4, 5], [2, 0], []):
                x = torch.randint(0, V, (3, chain.n), generator = g).to(DEV)
                missing = torch.ones(3, chain.n, dtype = torch.bool, device = DEV)
                missing[:, observed] = False
                t = int(missing[0].nonzero()[0])
                total, want = truth(chain, given, dfa, None, x, missing, missing & (torch.arange(chain.n, device = DEV) == t), V)
                rows, logz = d.conditional(x, missing, targets = [t], return_log_marginal = True)
                assert_marginals(logz, total, chain.n)
                assert_conditionals(rows, want, total)


def test_a_token_from_the_end(monkeypatch):
    """An observed token under 0 counts from the vocabulary's end, as an index does, here and in the layers' passes: among a
    sample's slots, some of them empty, or the tokens themselves."""
    chain = Chain([8] * 3, [True] * 3, 8, ["rank"] * 3, ["terms"] * 3)
    given, missing = chain.tensors(2), torch.tensor([[False, True, True], [False, False, True]], device = DEV)
    for V, on in ((8, True), (8, False), (11, True), (11, False)):
        monkeypatch.setattr(chains, "ENABLED", on)
        ids = None if V == 8 else some_slots(chain, 2, V, 1, none = 0.3)
        dfa = random_automaton(V, 4, 5, 3, dead = 0.1)
        x, cc = evidence(chain, dfa, ids, 2, V, 0)[0], jc.compile(dfa, chain.pc)
        assert (cc.backend.chain is not None) == on
        for a, b in zip(ask(cc, given, ids, x, missing, None), ask(cc, given, ids, x - V, missing, None)):
            assert torch.equal(a, b) and bool(torch.isfinite(a).any())


def test_what_is_wrong_is_named():
    chain, B, V = Chain([8] * 3, [True] * 3, 8, ["rank"] * 3, ["terms"] * 3), 3, 8
    cc, given = jc.compile(jc.DFA.anything(V), chain.pc), chain.tensors(B)
    x, missing = torch.zeros(B, 3, dtype = torch.long, device = DEV), torch.ones(B, 3, dtype = torch.bool, device = DEV)
    with opened(cc, sum_external_params = given) as d:
        with pytest.raises(ValueError, match = "missing position"):
            d.conditional(x, torch.zeros_like(missing), targets = [1])
        for token in (V, -V - 1):
            with pytest.raises(IndexError, match = "vocabulary"):
                d.marginal(torch.full_like(x, token), ~missing)
            assert torch.isfinite(d.marginal(torch.full_like(x, token), missing)).all()                 # (where it is missing: whatever)
        with pytest.raises(ValueError, match = "batch"):
            d.conditional(x[:2], missing[:2])
        with pytest.raises(ValueError, match = "precision"):
            d.marginal(x, missing, precision = "fp12")
        with pytest.raises(ValueError, match = "storage"):
            d.conditional(x, missing, storage = "somewhere")
        assert d.conditional(x, ~missing).shape == (0, V)
        assert d.marginal(x[:, :2]).shape == (B, 1)                                                      # (a prefix: the rest missing)


def let_go_of_nans():
    """Whatever is allocated next holds NaNs, as far as it is memory that was let go of."""
    held = [torch.full((size * part // 2,), float("nan"), device = DEV) for size in (1 << k for k in range(7, 23)) for part in (2, 3) for _ in range(6)]
    del held


@pytest.mark.parametrize("states", [9, 90], ids = ["few columns", "many columns"])
@pytest.mark.parametrize("seed", range(3))
def test_a_token_that_no_slot_has(seed, states, told):
    """Observed behind positions with nothing observed, after a question about nothing observed: p is 0, whatever the memory held where nothing was written, the columns that no slot leads to."""
    V, R, g, many, few = 12, 24, torch.Generator().manual_seed(seed), states > 64, told == "the part"
    dfa, chain = random_automaton(V, states, 10 if many else 6, 300 + seed, dead = 0.05 if many else 0.15), Chain([8, 8, 8, 8], [True] * 4, 8, ["rank"] * 4, ["rank"] * 4, seed = seed)
    cc, ids = jc.compile(dfa, chain.pc), some_slots(chain, R, V, seed)
    lacks = lambda b, t: next(v for v in torch.randperm(V, generator = g).tolist() if v not in ids[b, t].tolist())
    let_go_of_nans()
    with opened(cc, sum_external_params = chain.tensors(R, seed), soft_evidence_cat_ids = ids, precision = "fp32") as d:
        d.marginal(torch.zeros(R, 4, dtype = torch.long), torch.ones(4, dtype = torch.bool))
        for t in (0, 1, 2, 3, 1, 2) if few and not many else (0, 0, 0):     # (what kernels for many columns answer has nothing missing before it)
            missing, x = torch.arange(4) != t, torch.zeros(R, 4, dtype = torch.long)
            x[:, t] = torch.tensor([lacks(b, t) for b in range(R)])
            let_go_of_nans()
            assert torch.isneginf(d.marginal(x, missing)).all()
            rows, whole = d.conditional(x, missing, targets = [int(missing.nonzero()[0])], return_log_marginal = True)
            assert torch.isneginf(rows).all() and torch.isneginf(whole).all()


def test_a_nan_stays_one():
    """A tensor that is not a number does not pass for a small score."""
    chain, B, V = Chain([8] * 3, [True] * 3, 8, ["prior"] * 3, ["terms"] * 3), 2, 8
    cc = jc.compile(jc.DFA.anything(V), chain.pc)
    for ns in chain.tensors(B):
        given = chain.tensors(B)
        given[ns][0][1, 0, 0] = float("nan")
        with opened(cc, sum_external_params = given) as d:
            out = d.marginal(torch.zeros(B, 3, dtype = torch.long, device = DEV), torch.ones(B, 3, dtype = torch.bool, device = DEV))
        assert bool(torch.isfinite(out[0])) and bool(torch.isnan(out[1])), out

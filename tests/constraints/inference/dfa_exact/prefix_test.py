"""
Decoding along prefixes of a plain chain by kernels of its own
(:mod:`pyjuice.constraints.inference.dfa_exact.queries.prefix`): chains of any latents -- tied and not, dense and of some blocks
alone -- under random automata, token by token, the rows in any order, against float64 sums over latents and automaton states made
here from the definitions, and against the passes over the layers; marginals, candidates, whole strings; values hundreds of bits
apart; parameters that change, a small memory budget; which circuits and questions the kernels take.
"""
import pytest
import torch

import pyjuice as juice
import pyjuice.constraints as jc
import pyjuice.nodes.distributions as dists
from pyjuice.constraints.inference.dfa_exact.queries import prefix, wide
from pyjuice.nodes import inputs, multiply, summate
from pyjuice.parameterizations import BlockScale

from .conftest import categorical_probs, sum_weights

DEV = torch.device("cuda:0")
INF = float("inf")


@pytest.fixture(autouse = True)
def by_the_walks(monkeypatch):
    """(The sweeps, which answer any question, have tests of their own: ``sweep_test``, ``wide_test``.)"""
    monkeypatch.setattr(prefix, "TABLES", 0)
    monkeypatch.setattr(wide, "COLUMNS", 0)
    monkeypatch.setattr(prefix.Chain, "far", lambda self: None)                                                      # (:mod:`.far_test`)


# -------------------------------------------------------------------------------------------------
# Chains, automata, the truth
# -------------------------------------------------------------------------------------------------

class Plain:
    """``sizes[t]`` latents beside variable ``t`` of ``V`` values; ``sums[t]``, ``leaves[t]``: the sum over them (the root's for
    ``t = 0``) and their input nodes. ``edges(t, node blocks, child blocks)``: the blocks a sum connects (all of them); ``gate(t)``: how one is
    gated (None: not at all); ``dist(t)``: what variable ``t``'s input nodes are."""

    def __init__(self, sizes, V, block = 4, tied = True, seed = 0, edges = None, first = "leaf", perturbation = 3.0, ends = "product", gate = lambda t: None, dist = lambda t: dists.Categorical):
        torch.manual_seed(seed)
        self.n, self.V, self.sums, self.leaves = len(sizes), V, [], []
        below, leaf0, sum0 = None, None, None
        with juice.set_block_size(block):
            for t in range(self.n - 1, -1, -1):
                H = sizes[t]
                if tied and leaf0 is not None and leaf0.num_nodes == H and type(leaf0.dist) is dist(t):
                    leaf = leaf0.duplicate(t, tie_params = True)
                else:
                    leaf = inputs(t, num_node_blocks = H // block, dist = dist(t)(num_cats = V))
                leaf0 = leaf0 or leaf
                if below is None:
                    here = leaf if ends == "leaf" else multiply(leaf)
                else:
                    here = multiply(leaf, below) if first == "leaf" else multiply(below, leaf)
                blocks = sizes[t - 1] // block if t else 1
                some = {} if edges is None else dict(edge_ids = edges(t, blocks, H // block))
                if gate(t) is not None:
                    some["parameterization"] = gate(t)
                if t and tied and edges is None and sum0 is not None and (sum0.num_nodes, sum0.num_ch_nodes) == (sizes[t - 1], H):
                    below = sum0.duplicate(here, tie_params = True)
                else:
                    below = summate(here, num_node_blocks = blocks, **some) if t else summate(here, num_node_blocks = 1, block_size = 1, **some)
                sum0 = below if t and sum0 is None else sum0
                self.sums.append(below)
                self.leaves.append(leaf)
        self.sums.reverse()
        self.leaves.reverse()
        below.init_parameters(perturbation = perturbation)
        self.pc = juice.compile(below, verbose = False, precision = "fp32").to(DEV)

    def exact(self, dfa, x, p):
        """``(log p(the first p tokens, accepted) [B], log p(the next one = v | ..) [B, V])`` of the rows of ``x`` (None at the
        end), all in float64 logs."""
        delta, cls = dfa.delta.to(DEV)[:, dfa.token_class.to(DEV)].long(), None                                     # [states, V]
        S, B = delta.size(0), x.size(0)
        W = [torch.log(sum_weights(self.pc, ns).double()) for ns in self.sums]                                      # [nodes, children]
        P = [torch.log(categorical_probs(self.pc, leaf).double()) for leaf in self.leaves]                         # [latents, V]
        below = torch.where(dfa.accept.to(DEV), 0.0, -INF).double()[None].expand(self.leaves[-1].num_nodes, S)      # [latents, states]
        after = [below]                                                                                             # after[k]: under the latents of variable n - 1 - k
        for t in range(self.n - 1, p, -1):
            here = torch.stack([torch.logsumexp(P[t] + below[:, delta[s]], 1) for s in range(S)], 1)
            below = torch.logsumexp(W[t][:, :, None] + here[None], 1)
            after.append(below)
        a, state = W[0][0][None].expand(B, -1), torch.full((B,), dfa.initial, device = DEV)
        for t in range(p):
            a = a + P[t][:, x[:, t]].t()
            state = delta[state, x[:, t]]
            if t + 1 < self.n:
                a = torch.logsumexp(a[:, :, None] + W[t + 1][None], 1)
        if p == self.n:
            return torch.where(dfa.accept.to(DEV)[state], torch.logsumexp(a, 1), -INF), None
        scores = torch.stack([torch.logsumexp(a[b][:, None] + P[p] + after[-1][:, delta[state[b]]], 0) for b in range(B)])
        total = torch.logsumexp(scores, 1)
        return total, torch.where(torch.isfinite(total)[:, None], scores - total[:, None], -INF)


def random_automaton(V, S, C, seed, dead = 0.3, initial = 0):
    """``S`` states over ``C`` classes, a share ``dead`` of the moves to a state nothing is accepted from."""
    g = torch.Generator().manual_seed(seed)
    delta = torch.randint(0, S, (S + 1, C), generator = g)
    delta[torch.rand(S + 1, C, generator = g) < dead] = S
    delta[S] = S
    accept = [s for s in range(S) if s == initial or float(torch.rand((), generator = g)) < 0.6]
    return jc.DFA(V, torch.randint(0, C, (V,), generator = g), delta, initial, accept)


def strings(dfa, B, n, seed):
    """Rows of tokens, most of them of strings some continuation of which is accepted."""
    g, live = torch.Generator().manual_seed(seed), dfa.live_states()
    x, V = torch.randint(0, dfa.vocab_size, (B, n), generator = g), dfa.vocab_size
    to = live[dfa.delta[:, dfa.token_class].long()]                                                     # [states, V]
    for b in range(B):
        s = dfa.initial
        for t in range(n):
            good = to[s].nonzero()[:, 0]
            if not len(good) or b == B - 1 and t == n // 2:                                             # (the last row: any token there)
                break
            x[b, t] = good[int(torch.randint(len(good), (), generator = g))]
            s = dfa.step(s, int(x[b, t]))
    return x


def close(got, want, tol = 2e-5, size = None):
    got, want = got.double().view(want.shape), want
    assert torch.equal(torch.isneginf(got), torch.isneginf(want)), (got, want)
    fin = torch.isfinite(want)
    room = tol + 1e-6 * want.abs() + (0.0 if size is None else 5e-7 * size)
    assert ((got - want).abs()[fin] <= room.expand_as(want)[fin]).all(), ((got - want).abs()[fin]).max()


def prefix_of(p, B, n):
    return (torch.arange(n) >= p)[None].expand(B, n)


CIRCUITS = {
    "tied": lambda s: Plain([16] * 7, 30, seed = s),
    "untied": lambda s: Plain([16] * 5, 30, tied = False, seed = s, first = "sum"),
    "sizes": lambda s: Plain([8, 32, 4, 64, 12, 12], 30, tied = False, seed = s, ends = "leaf"),
    "small blocks": lambda s: Plain([12, 20, 8, 4], 30, seed = s),
    "blocks": lambda s: Plain([32] * 5, 30, block = 8, tied = False, seed = s, edges = lambda t, a, b: torch.tensor(
        [[0, 0], [1, 2]]) if t == 0 else torch.tensor([[0, 0, 1, 2, 2, 3], [0, 2, 2, 1, 3 if t == 2 else 0, 1]])),
    "many": lambda s: Plain([296, 2304, 1104, 768], 30, block = 8, seed = s),
    "one variable": lambda s: Plain([8, 8], 30, seed = s),
}


# -------------------------------------------------------------------------------------------------
# The answers
# -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("circuit", list(CIRCUITS))
def test_token_by_token(circuit, seed, monkeypatch):
    """Every conditional, prefix marginal and candidates of a session that decodes left to right: the exact ones, all but the
    first query's by the kernels -- the tokens scored by their own (``seed`` 0, 1), or by the passes'."""
    chain, B = CIRCUITS[circuit](seed), [5, 1, 40][seed]
    monkeypatch.setattr(prefix, "SCORE_MOST", -1 if seed == 2 else 1 << 60)
    n, V = chain.n, chain.V
    dfa = random_automaton(V, [4, 30, 90][seed], [3, 12, 30][seed], seed, initial = [0, 3, 0][seed])
    x, g = strings(dfa, B, n, seed), torch.Generator().manual_seed(seed)
    cc = jc.compile(dfa, chain.pc)
    assert cc.backend.prefixes is not None
    with cc.decoder(precision = "fp32") as d:
        for p in range(n + 1):
            total, want = chain.exact(dfa, x.to(DEV), p)
            missing = prefix_of(p, B, n)
            if p == n:
                for _ in range(2):                                                                       # (again: from where the first one came)
                    close(d.marginal(x, missing), total)
                assert not d._passes
                break
            rows, logz = d.conditional(x, missing, targets = [p], return_log_marginal = True)
            assert d._passes == (p == 0)
            close(rows, want, size = total.abs().clamp(max = 1e4)[:, None])
            close(logz, total)
            close(d.marginal(x if p % 2 else x.to(DEV), missing), total)
            assert d._passes == (p == 0)
            few = torch.randint(-1, V + 3 if p else V, (B, n, 37), generator = g).to(DEV if p % 2 else "cpu", torch.long if p % 3 else torch.int32)
            some = d.conditional(x, missing, targets = [p], candidates = few)
            assert d._passes == (p == 0)
            at = few[:, p].to(DEV).long()
            at = torch.where(at < V, at, -1)                                                             # (none past the vocabulary)
            assert torch.equal(torch.isneginf(some), torch.isneginf(torch.where(at < 0, -INF, rows.gather(1, at.clamp(min = 0)))))
            f = torch.isfinite(some)
            assert not f.any() or float((some - rows.gather(1, at.clamp(min = 0)))[f].abs().max()) < 2e-5


@pytest.mark.parametrize("most", [-1, 1 << 60])
@pytest.mark.parametrize("precision", ["bf16", "tf32", "fp32"])
def test_as_the_passes(precision, most, monkeypatch):
    """At every precision, the passes' own answers to it."""
    monkeypatch.setattr(prefix, "SCORE_MOST", most)
    chain, B = Plain([64] * 6, 200, block = 32, seed = 4), 6
    dfa, x = random_automaton(200, 20, 40, 1), None
    x = strings(dfa, B, chain.n, 0)
    out = []
    for on in (True, False):
        monkeypatch.setattr(prefix, "ENABLED", on)
        cc = jc.compile(dfa, chain.pc)
        assert (cc.backend.prefixes is not None) == on
        with cc.decoder(precision = precision) as d:
            out.append([d.conditional(x, prefix_of(p, B, chain.n), targets = [p]) for p in range(chain.n)])
            assert d._passes == (not on)
    for a, b in zip(*out):
        assert torch.equal(torch.isneginf(a), torch.isneginf(b))
        f = torch.isfinite(a)
        assert float((a[f].exp() - b[f].exp()).abs().max()) < (1e-5 if precision == "fp32" else 3e-3)


def test_rows_in_any_order():
    """Rows that change places, repeat, go away and come back, go on by several tokens or none, and other strings altogether."""
    chain = CIRCUITS["tied"](5)
    n, V = chain.n, chain.V
    dfa = random_automaton(V, 12, 8, 5, dead = 0.1)
    x, cc = strings(dfa, 6, n, 5), jc.compile(dfa, chain.pc)
    with cc.decoder(precision = "fp32") as d:
        d.conditional(x, prefix_of(0, 6, n), targets = [0])
        made = []
        for p, rows in ((1, [0, 1, 2, 3, 4, 5]), (2, [5, 0, 0, 3]), (2, [5, 0, 0, 3]), (5, [3, 0]), (5, [0, 3, 0, 3, 3]), (3, [1, 2, 4]),
                        (4, [4, 1, 2]), (6, [4, 1]), (n, [1, 1, 4]), (n, [4, 1, 1]), (6, [4, 1]), (6, [1]), (2, [2]), (n, [2, 0])):
            y = x[rows]
            total, want = chain.exact(dfa, y.to(DEV), p)
            if p < n:
                got, logz = d.conditional(y, prefix_of(p, len(rows), n), targets = [p], return_log_marginal = True)
                close(got, want)
                close(logz, total)
            else:
                close(d.marginal(y, prefix_of(p, len(rows), n)), total)
            made.append(d._passes)
        assert not any(made)


def test_other_questions_between():
    """What the kernels do not answer goes through the passes, in the same session, and the walk goes on after it."""
    chain, B = CIRCUITS["untied"](6), 4
    n, V = chain.n, chain.V
    dfa = random_automaton(V, 9, 6, 6, dead = 0.1)
    x, cc = strings(dfa, B, n, 1), jc.compile(dfa, chain.pc)
    each = lambda missing, **kw: cc.conditional(x, missing, precision = "fp32", **kw)
    with cc.decoder(precision = "fp32") as d:
        for p in range(n):
            missing = prefix_of(p, B, n)
            _, want = chain.exact(dfa, x.to(DEV), p)
            close(d.conditional(x, missing, targets = [p]), want)
            assert d._passes == (p == 0)
            if p + 1 < n:
                every = d.conditional(x, missing)                                                       # every missing position
                assert d._passes
                close(every.view(B, n - p, V)[:, 0], want)
                holes = missing.clone()
                holes[:, -1] = False                                                                    # something observed after it
                close(d.conditional(x, holes, targets = [p]), each(holes, targets = [p]).double(), tol = 1e-4)
                assert d._passes
                uneven = missing.clone()
                uneven[0, p] = False                                                                    # prefixes of two lengths
                close(d.marginal(x, uneven), cc.marginal(x.to(DEV), uneven.to(DEV)).double().view(-1), tol = 1e-4)
                assert d._passes


@pytest.mark.usefixtures("scored")
@pytest.mark.parametrize("gap", [60.0, 250.0])
def test_latents_hard_to_reach(gap):
    """Every accepted string goes through latents that the sums above them all but rule out."""
    chain, B = Plain([16] * 5, 8, seed = 7, perturbation = 1.0), 4
    n, V = chain.n, chain.V
    dfa = jc.Not(jc.DFA.contains([[k] for k in range(3, V)], V)).automaton()                            # (tokens 0, 1, 2 alone)
    with torch.no_grad():
        for ns in {ns.get_source_ns() for ns in chain.sums}:
            a, b = ns._param_range
            w = chain.pc.params[a:b].view(-1, ns.ch_block_size, ns.block_size)
            w[:, 1::2] *= 2.0 ** -min(gap, 100.0)                                                       # the odd latents: hard to reach
        layer = next(iter(chain.pc.input_layer_group))
        t = layer.params.view(-1, V)
        t[::2, :3] *= 2.0 ** -min(2 * gap, 120.0)                                                       # the tokens: under the others
        t[::2, :3] *= 0.0 if gap > 100 else 1.0
    x = torch.randint(0, 3, (B, n), generator = torch.Generator().manual_seed(0))
    with jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
        for p in range(n):
            total, want = chain.exact(dfa, x.to(DEV), p)
            rows, logz = d.conditional(x, prefix_of(p, B, n), targets = [p], return_log_marginal = True)
            close(rows, want, size = total.abs()[:, None])
            close(logz, total)
            assert d._passes == (p == 0)


@pytest.mark.usefixtures("scored")
@pytest.mark.parametrize("large", [0, 1 << 27])
@pytest.mark.parametrize("others", ["end nowhere", "lack a token"])
@pytest.mark.parametrize("gap", [30.0, 120.0])
@pytest.mark.parametrize("sizes, block", [([16] * 6, 4), ([1200] * 4, 16)])
def test_a_way_far_under_the_others(sizes, block, gap, others, large, monkeypatch):
    """Two kinds of latents that never turn into each other: the odd ones fall behind the others by ``gap`` bits at the root and by
    40 more at every token, hundreds in the end. The others lead to no accepted string, or to ones without token 2: what the odd
    ones alone make keeps its digits, their outsides and the token's probability (``large`` = 0: the sums by cuBLAS)."""
    monkeypatch.setattr(prefix, "LARGE", large)
    chain, B = Plain(sizes, 8, block = block, tied = False, seed = 3, perturbation = 1.0), 9
    n, V = chain.n, chain.V
    dfa = jc.Not(jc.DFA.contains([[k] for k in range(3, V)], V)).automaton()                            # (tokens 0, 1, 2 alone)
    with torch.no_grad():
        for t, ns in enumerate(chain.sums):
            a, b = ns._param_range
            w = chain.pc.params[a:b].view(-1, ns.ch_block_size, ns.block_size)                          # [blocks, children, nodes]
            if t == 0:
                w[:, 1::2] *= 2.0 ** -gap
            else:
                w[:, ::2, 1::2] = 0.0
                w[:, 1::2, ::2] = 0.0
        for t, leaf in enumerate(chain.leaves):
            for layer in chain.pc.input_layer_group:
                if leaf in layer.nodes:
                    a, b = leaf._param_range
                    p = layer.params[a:b].view(-1, V)
                    p[1::2, :3] *= 2.0 ** -40 if t + 1 < n else 1.0
                    if others == "lack a token":
                        p[::2, 2] = 0.0
                    elif t + 1 == n:
                        p[::2, :3] = 0.0
    x = torch.randint(0, 3 if others == "end nowhere" else 2, (B, n), generator = torch.Generator().manual_seed(0))
    with jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
        for p in range(n + 1):
            total, want = chain.exact(dfa, x.to(DEV), p)
            assert torch.isfinite(total).all() and (others != "end nowhere" or float(total.max()) < -gap / 1.5)
            if p < n:
                rows, logz = d.conditional(x, prefix_of(p, B, n), targets = [p], return_log_marginal = True)
                close(logz, total)
                if p == 0:                                              # (the passes': a token under 2^-126 of the others is none to them)
                    continue
                close(rows, want, size = total.abs()[:, None])
                few = torch.randint(0, V, (B, n, 40), device = DEV)
                close(d.conditional(x, prefix_of(p, B, n), targets = [p], candidates = few), want.gather(1, few[:, p]), size = total.abs()[:, None])
            else:
                close(d.marginal(x, prefix_of(p, B, n)), total)
            assert d._passes == (p == 0)


def dense(by_nodes):
    """The blocks of a dense sum, a node block's together or a child block's."""
    def edges(t, a, b):
        i, j = torch.meshgrid(torch.arange(a), torch.arange(b), indexing = "ij")
        return torch.stack([i.reshape(-1), j.reshape(-1)] if by_nodes else [i.t().reshape(-1), j.t().reshape(-1)])
    return edges


PRODUCTS = {
    "one block": lambda s: Plain([32] * 5, 30, block = 32, seed = s),
    "blocks by node": lambda s: Plain([32, 16, 48, 48], 30, block = 8, seed = s, edges = dense(True)),
    "blocks by child": lambda s: Plain([32, 16, 48, 48], 30, block = 8, seed = s, edges = dense(False)),
    "many": CIRCUITS["many"],
}


@pytest.mark.parametrize("circuit", list(PRODUCTS))
def test_sums_by_matrix_products(circuit, monkeypatch):
    """The sums of many latents, by cuBLAS: the exact answers, the same ones where the caller lets products round (autocast, TF32);
    and a sum of some blocks alone is the passes'."""
    monkeypatch.setattr(prefix, "LARGE", 0)
    chain, B = PRODUCTS[circuit](2), 11
    n, V = chain.n, chain.V
    dfa = random_automaton(V, 12, 8, 3, dead = 0.1)
    x, cc = strings(dfa, B, n, 3), jc.compile(dfa, chain.pc)
    assert cc.backend.prefixes.scattered == 0

    def rows(p, d):
        return d.conditional(x, prefix_of(p, B, n), targets = [p], return_log_marginal = True)
    tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        with cc.decoder(precision = "fp32") as d, jc.compile(dfa, chain.pc).decoder(precision = "fp32") as other:
            for p in range(n):
                total, want = chain.exact(dfa, x.to(DEV), p)
                got, logz = rows(p, d)
                close(got, want)
                close(logz, total)
                torch.backends.cuda.matmul.allow_tf32 = True
                with torch.autocast("cuda", dtype = torch.bfloat16):
                    again, logz_again = rows(p, other)
                torch.backends.cuda.matmul.allow_tf32 = tf32
                assert d._passes == other._passes == (p == 0)
                assert p == 0 or torch.equal(got, again) and torch.equal(logz, logz_again)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32


def test_some_blocks_alone_of_many_latents(monkeypatch):
    """A sum of some blocks alone is no matrix for cuBLAS: past the kernels' size the passes answer."""
    chain, B = CIRCUITS["blocks"](4), 3
    dfa = random_automaton(chain.V, 12, 8, 3, dead = 0.1)
    x, cc = strings(dfa, B, chain.n, 3), jc.compile(dfa, chain.pc)
    assert cc.backend.prefixes.scattered == 32 * 32
    for large in (B * 32 * 32, B * 32 * 32 - 1):
        monkeypatch.setattr(prefix, "LARGE", large)
        with cc.decoder(precision = "fp32") as d:
            for p in range(chain.n):
                close(d.conditional(x, prefix_of(p, B, chain.n), targets = [p]), chain.exact(dfa, x.to(DEV), p)[1])
                assert d._passes == (p == 0 or large < B * 32 * 32)


def test_parameters_and_memory():
    """A session's parameters are the ones at its first query, until it is reset; a small budget for what stands below: some of
    it made again on the way, by the passes."""
    chain, B = CIRCUITS["tied"](8), 3
    n, V = chain.n, chain.V
    dfa = random_automaton(V, 9, 6, 8, dead = 0.1)
    x, cc = strings(dfa, B, n, 1), jc.compile(dfa, chain.pc)

    def change(seed):
        with torch.no_grad():
            chain.pc.params.mul_(torch.exp(torch.randn(chain.pc.params.shape, device = DEV, generator = torch.Generator(device = DEV).manual_seed(seed))))
            chain.pc._normalize_parameters(chain.pc.params)
    for seed in (0, 1):
        with cc.decoder(precision = "fp32") as d:
            for turn in range(2):
                for p in range(n):
                    total, want = chain.exact(dfa, x.to(DEV), p)
                    close(d.conditional(x, prefix_of(p, B, n), targets = [p]), want)
                change(10 * seed + turn)
                d.reset()
    with cc.decoder(precision = "fp32", memory_budget = 4 * 16 * 16 * 3) as d:
        passes = []
        for p in range(n):
            close(d.conditional(x, prefix_of(p, B, n), targets = [p]), chain.exact(dfa, x.to(DEV), p)[1])
            passes.append(d._passes)


def test_many_rows_and_a_wide_automaton():
    """More samples than a block takes together, hundreds of columns, each sample at another."""
    chain, B = Plain([64] * 6, 50, block = 8, seed = 9), 300
    dfa = random_automaton(50, 400, 50, 9, dead = 0.05)
    x, cc = strings(dfa, B, chain.n, 2), jc.compile(dfa, chain.pc)
    with cc.decoder(precision = "fp32") as d:
        for p in range(chain.n):
            total, want = chain.exact(dfa, x.to(DEV), p)
            rows, logz = d.conditional(x, prefix_of(p, B, chain.n), targets = [p], return_log_marginal = True)
            close(rows, want)
            close(logz, total)
            assert d._passes == (p == 0)


# -------------------------------------------------------------------------------------------------
# What the kernels take
# -------------------------------------------------------------------------------------------------

def test_which_circuits():
    any_ = lambda pc, V: jc.compile(jc.DFA.anything(V), pc).backend.prefixes
    assert any_(juice.compile(juice.structures.HMM(seq_length = 5, num_latents = 8, num_emits = 6), verbose = False, precision = "fp32").to(DEV), 6) is not None
    with juice.set_block_size(4):                                                                       # gated sums; soft evidence, a tree, latents three by three
        leaf = inputs(1, num_node_blocks = 2, dist = dists.Categorical(num_cats = 6))
        below = summate(multiply(leaf), num_node_blocks = 2, parameterization = BlockScale(ch_block_size = 2))
        gated = summate(multiply(leaf.duplicate(0), below), num_node_blocks = 1, block_size = 1)
        soft = inputs(0, num_node_blocks = 2, dist = dists.SoftEvidenceCategorical(num_cats = 6))
        soft = summate(multiply(soft), num_node_blocks = 1, block_size = 1)
    pd = juice.structures.PD(data_shape = (4,), num_latents = 4, split_intervals = 1, input_node_params = {"num_cats": 6})
    for root in (gated, soft, pd):
        root.init_parameters()
        assert (any_(juice.compile(root, verbose = False, precision = "fp32").to(DEV), 6) is not None) == (root is not pd)
    assert any_(Plain([4, 4], 6, block = 2).pc, 6) is None


def test_samples_far_apart(monkeypatch):
    """Samples whose prefixes are hundreds of bits apart in probability, side by side: each one's rows, its prefix's probability."""
    chain, B = Plain([16] * 7, 8, seed = 13, perturbation = 1.0), 14
    n, V = chain.n, chain.V
    with torch.no_grad():
        next(iter(chain.pc.input_layer_group)).params.view(-1, V)[:, 0] *= 2.0 ** -90
    dfa = random_automaton(V, 9, 6, 13, dead = 0.0)
    x = torch.randint(1, V, (B, n), generator = torch.Generator().manual_seed(1))
    for b in range(B):
        x[b, :3 * b % n] = 0                                                                            # (so many improbable tokens: other than eight before)
    for most in (1 << 60, -1):
        monkeypatch.setattr(prefix, "SCORE_MOST", most)
        with jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
            for p in range(n):
                total, want = chain.exact(dfa, x.to(DEV), p)
                rows, logz = d.conditional(x, prefix_of(p, B, n), targets = [p], return_log_marginal = True)
                close(rows, want, size = total.abs()[:, None])
                close(logz, total)
                few = d.conditional(x, prefix_of(p, B, n), targets = [p], candidates = torch.arange(V, device = DEV).expand(B, n, V))
                close(few, want, size = total.abs()[:, None])
        assert float(total.max() - total.min()) > 300


@pytest.mark.usefixtures("scored")
@pytest.mark.parametrize("precision", ["bf16", "fp32"])
def test_rows_of_large_classes(precision, monkeypatch):
    """Classes of many tokens, that fill the blocks they are scored in: rows that add up to 1."""
    monkeypatch.setattr(prefix, "SCORE_MOST", 1 << 60)
    chain, B = Plain([64] * 4, 9000, block = 8, seed = 14), 11                                           # (more than a block of EVEN makes, too)
    n, V = chain.n, chain.V
    dfa = random_automaton(V, 12, 5, 14, dead = 0.2)
    x = strings(dfa, B, n, 14)
    with jc.compile(dfa, chain.pc).decoder(precision = precision) as d:
        for p in range(n):
            total, want = chain.exact(dfa, x.to(DEV), p)
            rows = d.conditional(x, prefix_of(p, B, n), targets = [p])
            if precision == "fp32":
                close(rows, want, size = total.abs()[:, None])
            some = torch.isfinite(total)
            assert p == 0 or float((rows[some].double().exp().sum(1) - 1).abs().max()) < 2e-6 and not d._passes


@pytest.mark.usefixtures("scored")
@pytest.mark.parametrize("precision", ["bf16", "fp32"])
@pytest.mark.parametrize("dead", [0.97, 0.9, 0.3])
def test_rows_add_up_to_one(dead, precision, monkeypatch):
    """Whatever rounds, a row's probabilities add up to 1, and a token that is the only one possible has all of it, in a row and
    among candidates: under automata of one-token classes, few of which lead on, or more than are looked at one by one."""
    chain, B = Plain([64] * 6, 60, block = 8, seed = 12), 30
    n, V = chain.n, chain.V
    g = torch.Generator().manual_seed(12)
    delta = torch.randint(0, 40, (41, V), generator = g)
    delta[torch.rand(41, V, generator = g) < dead] = 40
    delta[:40, 7], delta[40] = (torch.arange(40) + 1) % 40, 40                                          # (a token that always leads on; the dead state)
    dfa = jc.DFA(V, torch.arange(V), delta, 0, list(range(40)))
    x, cc = strings(dfa, B, n, 12), jc.compile(dfa, chain.pc)
    every = torch.arange(V, device = DEV).expand(B, n, V)
    alone = 0
    for most in (1 << 60, -1):
        monkeypatch.setattr(prefix, "SCORE_MOST", most)
        with cc.decoder(precision = precision) as d:
            for p in range(n):
                rows = d.conditional(x, prefix_of(p, B, n), targets = [p]).double()
                few = d.conditional(x, prefix_of(p, B, n), targets = [p], candidates = every).double()
                assert d._passes == (p == 0)
                can = torch.isfinite(rows)
                assert torch.equal(can, torch.isfinite(few)) and (rows <= 0).all() and (few <= 0).all()
                some = can.any(1)
                if p == 0:
                    continue
                assert float((rows[some].exp().sum(1) - 1).abs().max()) < (2e-6 if most > 0 else 1e-4)
                one = can.sum(1) == 1
                alone += int(one.sum())
                assert (rows[one].max(1).values.abs() < 1e-6).all() and (few[one].max(1).values.abs() < 1e-6).all()
                small = some & (can.sum(1) <= 32)                                                       # (else less p's rounding)
                assert not small.any() or float((few[small].exp().sum(1) - 1).abs().max()) < 1e-5
    assert dead < 0.95 or alone > 20


@pytest.mark.parametrize("most", [-1, 1 << 60])
def test_no_string_goes_on(most, monkeypatch):
    """Prefixes that no accepted string has: nothing is possible after them, and their probability is 0."""
    monkeypatch.setattr(prefix, "SCORE_MOST", most)
    chain = CIRCUITS["tied"](1)
    n, V, x = chain.n, chain.V, torch.full((3, chain.n), 5)
    with jc.compile(jc.Not(jc.DFA.contains([[5]], V)), chain.pc).decoder() as d:
        d.conditional(x, prefix_of(0, 3, n), targets = [0])
        for p in (1, 2, n):
            assert torch.isneginf(d.marginal(x, prefix_of(p, 3, n))).all() and not d._passes
            if p < n:
                assert torch.isneginf(d.conditional(x, prefix_of(p, 3, n), targets = [p])).all() and not d._passes


def test_what_is_wrong_is_named():
    chain = CIRCUITS["tied"](0)
    n, V, x = chain.n, chain.V, torch.zeros(2, chain.n, dtype = torch.long)
    with jc.compile(jc.DFA.anything(V), chain.pc).decoder() as d:
        d.conditional(x, prefix_of(0, 2, n), targets = [0])
        for token in (V, -V - 1):
            with pytest.raises(IndexError, match = "vocabulary"):
                d.conditional(torch.full_like(x, token), prefix_of(2, 2, n), targets = [2])
        assert torch.equal(d.conditional(x + 3, prefix_of(2, 2, n), targets = [2]), d.conditional(x + 3 - V, prefix_of(2, 2, n), targets = [2]))
        assert not d._passes                                                                            # (a token under 0: from the end)
        with pytest.raises(ValueError, match = "missing position"):
            d.conditional(x, prefix_of(2, 2, n), targets = [1])
        with pytest.raises(ValueError, match = "precision"):
            d.conditional(x, prefix_of(2, 2, n), targets = [2], precision = "fp12")
        with pytest.raises(ValueError, match = "storage"):
            d.marginal(x, prefix_of(2, 2, n), storage = "somewhere")
        assert d.conditional(x, prefix_of(2, 2, n), targets = [2]).shape == (2, V)

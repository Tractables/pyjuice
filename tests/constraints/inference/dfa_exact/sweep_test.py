"""
Any question about a plain chain by kernels of its own (``Sweep`` of
:mod:`pyjuice.constraints.inference.dfa_exact.queries.prefix`): sessions of random questions -- what is observed, what is asked for
and how many samples there are change from one to the next -- about chains of any latents under random automata, against float64 sums
over latents and automaton states made here from the definitions; marginals, candidates; values hundreds of bits apart; chains longer
and automata wider than one launch takes at once; questions refused on the way; parameters that change; the passes' own answers.
"""
import math

import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.queries import automaton, prefix, wide

from .conftest import categorical_probs, sum_weights
from .prefix_test import CIRCUITS, DEV, INF, Plain, close, random_automaton, strings


@pytest.fixture(autouse = True)
def by_few(monkeypatch):
    """The kernels of few CTAs, whatever the columns they can take (``prefix.NARROW``: from how many on others are faster, which ``wide_test`` is about)."""
    monkeypatch.setattr(prefix, "NARROW", 256)


# -------------------------------------------------------------------------------------------------
# The truth, and sessions
# -------------------------------------------------------------------------------------------------

class Truth:
    """``log p(evidence, accepted)`` and the conditionals of every variable, in float64 logs: a pass each way over latents and automaton
    states, a class of tokens at a time. ``gates``: the log gates of the sums that have some, by node group [samples or 1, node gates, child gates]."""

    def __init__(self, chain, dfa, gates = None):
        self.chain, self.n, self.dfa = chain, chain.n, dfa
        self.delta, self.cls, self.accept = dfa.delta.to(DEV).long(), dfa.token_class.to(DEV).long(), dfa.accept.to(DEV)      # [states, classes], [V], [states]
        self.S, self.C = self.delta.shape
        self.W = [torch.log(sum_weights(chain.pc, ns).double())[None] for ns in chain.sums]                               # [samples or 1, nodes, children]
        for t, ns in enumerate(chain.sums):
            if gates is not None and ns in gates:
                node, child = ns.parameterization.gate_sizes(ns)
                w = self.W[t] + gates[ns].to(DEV).double().repeat_interleave(node, 1).repeat_interleave(child, 2)
                whole = torch.logsumexp(w, 2, keepdim = True)
                self.W[t] = torch.where(torch.isfinite(whole), w - whole, -INF)
        self.P = self.seen = [torch.log(categorical_probs(chain.pc, leaf).double()) for leaf in chain.leaves]             # [latents, V] (seen: of observed tokens)
        self.by_class()

    def by_class(self):
        self.mass = [torch.stack([torch.logsumexp(p[:, self.cls == c], 1) if (self.cls == c).any() else p.new_full((p.size(0),), -INF)
                                  for c in range(self.C)], 1) for p in self.P]                                            # [latents, classes]
        self.into = [(self.delta == s).nonzero(as_tuple = True) for s in range(self.S)]                                   # the (state, class) pairs that lead to a state

    def through(self, t, v, up):
        """What the sum of variable ``t`` makes of ``v`` [B, latents, states], ``up`` from its children to its nodes or down: some rows at a time, each of latents times latents times states."""
        W, axis = self.W[t][:, :, :, None], 2 if up else 1
        rows = max(1, (1 << 25) // (W.size(1) * W.size(2) * v.size(2)))
        return torch.cat([torch.logsumexp((W if W.size(0) == 1 else W[b:b + rows]) + v[b:b + rows].unsqueeze(3 - axis), axis) for b in range(0, v.size(0), rows)])

    def __call__(self, x, missing, ts = None):
        """``([B], {t: [B, V]})`` for evidence ``x``, ``missing`` [B, n] (``ts``: the variables, every one)."""
        x, missing, B, n = x.to(DEV).long(), missing.to(DEV), x.size(0), self.n
        # what a variable's tokens weigh, by class: the token's own alone where it is observed [B, latents, classes]
        weigh = []
        for t in range(n):
            tok = torch.where(missing[:, t], 0, x[:, t])
            own = torch.full((B, self.P[t].size(0), self.C), -INF, dtype = torch.float64, device = DEV)
            own.scatter_(2, self.cls[tok][:, None, None].expand(-1, own.size(1), 1), self.seen[t][:, tok].t()[:, :, None])
            weigh.append(torch.where(missing[:, t][:, None, None], self.mass[t][None], own))
        ends = torch.where(self.accept, 0.0, -INF).double()
        below = [None] * n + [ends[None, None].expand(B, self.P[-1].size(0), self.S)]                                      # below[t]: [B, latents of t - 1, states]
        for t in range(n - 1, 0, -1):
            here = torch.stack([torch.logsumexp(weigh[t] + below[t + 1][:, :, self.delta[s]], 2) for s in range(self.S)], 2)
            below[t] = self.through(t, here, True)
        above = torch.full((B, self.P[0].size(0), self.S), -INF, dtype = torch.float64, device = DEV)
        above[:, :, self.dfa.initial] = self.W[0][:, 0]
        total, out = None, {}
        for t in range(n):
            by_class = torch.stack([torch.logsumexp(above + below[t + 1][:, :, self.delta[:, c]], 2) for c in range(self.C)], 2)                 # [B, latents, classes]
            if total is None:
                total = torch.logsumexp((by_class + weigh[t]).flatten(1), 1)
            if ts is None or t in ts:
                scores = torch.logsumexp(self.P[t][None] + by_class[:, :, self.cls], 1)
                whole = torch.logsumexp(scores, 1)
                out[t] = torch.where(torch.isfinite(whole)[:, None], scores - whole[:, None], -INF)
            if t + 1 < n:
                moved = torch.stack([torch.logsumexp(above[:, :, s] + weigh[t][:, :, c], 2) if len(s) else torch.full(above.shape[:2], -INF, dtype = torch.float64, device = DEV)
                                     for s, c in self.into], 2)
                above = self.through(t + 1, moved, False)
        return total, out


def questions(dfa, n, B, how_many, seed, change = 0.3, others = True, strings = strings):
    """Questions as a caller's may come: ``(x, missing, targets)`` [B, n] each (``targets``: None for a marginal) -- positions observed one
    by one or a few together, some taken back, some of other values, and now and then other samples, or (``others``) another number of them; of ``strings``' rows."""
    g = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.rand(shape, generator = g)
    x, missing = strings(dfa, B, n, seed), torch.ones(B, n, dtype = torch.bool)
    for k in range(how_many):
        turn = float(rand())
        if k == 0 or turn < 0.55:                                                                                         # some more of them observed
            missing &= rand(x.size(0), n) < (0.95 if k == 0 else 1 - 1.5 / n)
        elif turn < 0.7:                                                                                                  # some fewer
            missing |= rand(x.size(0), n) < 1.5 / n
        elif turn < 0.7 + change:                                                                                         # other strings, up to somewhere
            p, y = int(torch.randint(1, n + 1, (), generator = g)), strings(dfa, x.size(0), n, 1000 * seed + k)
            x = torch.where(torch.arange(n)[None] < p, x, y)
        else:                                                                                                             # other samples
            B = int(torch.randint(1, 2 * B + 1, (), generator = g)) if others else B
            x, missing = strings(dfa, B, n, 2000 * seed + k), rand(B, n) < 0.7
        kind = float(rand())
        if kind < 0.2 or not missing.any():
            targets = None
        elif kind < 0.5:                                                                                                  # one a sample
            targets = torch.zeros_like(missing)
            for b in range(x.size(0)):
                left = missing[b].nonzero()[:, 0]
                if len(left):
                    targets[b, left[int(torch.randint(len(left), (), generator = g))]] = True
        elif kind < 0.75:                                                                                                 # any
            targets = missing & (rand(x.size(0), n) < 0.5)
        else:
            targets = missing.clone()
        if targets is not None and not targets.any():
            targets = None
        yield x.clone(), missing.clone(), targets


def ask(d, truth, x, missing, targets, tol = 2e-5, far = False, few = None):
    """One question of a session against the truth: the rows, the log marginal, and those of ``few`` candidates."""
    at = [] if targets is None else sorted(set(targets.nonzero()[:, 1].tolist()))
    total, want = truth(x, missing, at)
    if targets is None:
        close(d.marginal(x, missing), total, tol)
        return
    rows, logz = d.conditional(x, missing, targets = targets, return_log_marginal = True)
    of = targets.nonzero().tolist()
    want = torch.stack([want[t][b] for b, t in of])
    size = total[[b for b, _ in of]].abs().clamp(max = 1e4)[:, None]
    close(rows, want, tol, size = size)
    close(logz, total[[b for b, _ in of]] if logz.numel() == len(of) else total, tol)
    if few is not None:
        some, V = d.conditional(x, missing, targets = targets, candidates = few), rows.size(1)
        pick = torch.stack([few.expand(x.size(0), few.size(-1))[b] if few.dim() < 3 else few[b, t] for b, t in of]).to(DEV).long()
        pick = torch.where((pick >= 0) & (pick < V), pick, -1)
        close(some, torch.where(pick < 0, -INF, want.gather(1, pick.clamp(min = 0))), tol, size = size)


# -------------------------------------------------------------------------------------------------
# The answers
# -------------------------------------------------------------------------------------------------

SWEEPS = {
    **{k: CIRCUITS[k] for k in ("tied", "untied", "sizes", "small blocks", "blocks", "one variable")},
    "one block": lambda s: Plain([32] * 6, 30, block = 32, seed = s),
    "more than a CTA's": lambda s: Plain([72] * 6, 30, seed = s),
    "a team's block": lambda s: Plain([256] * 4, 30, block = 256, tied = False, seed = s),
    "a team's": lambda s: Plain([256, 192, 264, 256, 100], 30, tied = False, seed = s),
    "a team's blocks": lambda s: Plain([96, 128, 96, 64], 30, block = 32, tied = False, seed = s, edges = lambda t, a, b: torch.tensor(
        [[[0, 0, 0], [0, 1, 2]], [[0, 0, 1, 2, 2], [0, 3, 1, 2, 0]], [[0, 1, 1, 2, 3], [2, 0, 1, 1, 2]], [[0, 1, 2, 2], [1, 0, 0, 1]]][t])),
    "many": lambda s: Plain([1024, 2048, 520, 1024], 30, block = 8, tied = False, seed = s),
}


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("circuit", list(SWEEPS))
def test_random_questions(circuit, seed, monkeypatch):
    """A session of random questions: the exact answers, all of them the sweeps' -- the tokens scored by their own kernel (``seed`` 0, 1, 2) or
    by the passes'."""
    monkeypatch.setattr(prefix, "SCORE_MOST", -1 if seed == 3 else 1 << 60)
    chain = SWEEPS[circuit](seed)
    dfa = random_automaton(chain.V, [5, 12, 30, 20][seed], [4, 9, 16, 30][seed], [17, 11, 12, 13][seed], dead = [0.3, 0.1, 0.4, 0.2][seed], initial = [0, 3, 0, 1][seed])
    truth, g, cc = Truth(chain, dfa), torch.Generator().manual_seed(seed), jc.compile(dfa, chain.pc)
    assert cc.backend.prefixes.sweeps()
    with cc.decoder(precision = "fp32") as d:
        for k, (x, missing, targets) in enumerate(questions(dfa, chain.n, [1, 4, 7, 3][seed] if circuit != "many" else 1, 16, seed)):
            few = torch.randint(-1, chain.V + 3, [(11,), (x.size(0), 5), (x.size(0), chain.n, 37)][k % 3], generator = g, device = "cpu", dtype = torch.long if k % 2 else torch.int32)
            ask(d, truth, x, missing, targets, few = few.to(DEV) if k % 4 == 1 else few)
            assert not d._passes


@pytest.mark.parametrize("circuit, S, zeros", [("tied", 12, 0.0), ("tied", 70, 0.0), ("blocks", 12, 0.0), ("own", 12, 0.0), ("sizes", 12, 0.0), ("few of many", 9, 0.0), ("tied", 12, 0.5), ("own", 40, 0.9)])
def test_levels_with_nothing_observed_of_many_latents(circuit, S, zeros):
    """By tiles of the parameters (``pf_free_kernel``), before the steps of the others: all of them for a session's first question, or some for one and those before them for the next; not where there is one alone, or where the
    latents are few."""
    chain = {"tied": lambda: Plain([512] * 9, 30, block = 32, seed = 1), "blocks": lambda: Plain([384] * 7, 30, block = 64, tied = False, seed = 2, edges = lambda t, a, b: torch.stack([torch.arange(a).repeat_interleave(2), (torch.arange(a).repeat_interleave(2) + torch.tensor([0, 1]).repeat(a)) % b])),
             "own": lambda: Plain([448] * 6, 30, tied = False, seed = 3), "sizes": lambda: Plain([400, 1000, 8, 520, 264, 1024, 64], 30, tied = False, seed = 4), "few of many": lambda: Plain([128, 136, 480, 128, 128], 30, tied = False, seed = 5)}[circuit]()
    if zeros:                                                           # (parameters that are 0, exactly: columns that nothing comes of)
        with torch.no_grad():
            chain.pc.params.mul_(torch.rand(chain.pc.params.shape, device = DEV, generator = torch.Generator(device = DEV).manual_seed(7)) >= zeros)
    dfa = random_automaton(30, S, 9, 5, dead = 0.2)
    n, truth, cc = chain.n, Truth(chain, dfa), jc.compile(dfa, chain.pc)
    assert cc.backend.prefixes.columns is not None                      # (the kernels for few columns)
    x, at = strings(dfa, 3, n, 1), torch.arange(n)[None].expand(3, n)
    def levels(d):
        return sum(run[3] for run in d._sweep.sweep.launched if run[0] < 0)
    with cc.decoder(precision = "fp32") as d:
        ask(d, truth, x, at >= 0, at == 0)
        assert levels(d) == n - 1 and not d._passes
        for p in range(n):
            ask(d, truth, x, at >= p, at == p)
            assert levels(d) == 0
    with cc.decoder(precision = "fp32") as d:
        made = 0
        for t in range(n - 1, -1, -2):
            ask(d, truth, x, at >= 0, at == t)
            made += levels(d)
        assert made == 2 * ((n - 1) // 2)
        for x1, missing, targets in questions(dfa, n, 3, 6, 3):
            ask(d, truth, x1, missing, targets)
    got = cc.sample(num_samples = 64).cpu()
    assert all(dfa.accepts(s.tolist()) for s in got)


@pytest.mark.parametrize("precision", ["bf16", "tf32", "fp32"])
def test_as_the_passes(precision, monkeypatch):
    """At every precision, the passes' own answers to it."""
    chain = Plain([64] * 7, 200, block = 32, seed = 4)
    dfa = random_automaton(200, 20, 40, 1, dead = 0.1)
    asked, out = list(questions(dfa, chain.n, 5, 14, 3)), []
    for on in (True, False):
        monkeypatch.setattr(prefix, "ENABLED", on)
        with jc.compile(dfa, chain.pc).decoder(precision = precision) as d:
            out.append([d.marginal(x, m).view(-1) if t is None else d.conditional(x, m, targets = t) for x, m, t in asked])
            assert d._passes == (not on)
    for a, b in zip(*out):
        assert torch.equal(torch.isneginf(a), torch.isneginf(b))
        f = torch.isfinite(a)
        if a.dim() == 1:
            assert not f.any() or float((a - b)[f].abs().max()) < 1e-4 + 1e-6 * float(b[f].abs().max())
        else:
            assert float((a[f].exp() - b[f].exp()).abs().max()) < (1e-5 if precision == "fp32" else 3e-3)


@pytest.mark.parametrize("sizes, block, states", [([16] * 6, 4, 6), ([64] * 6, 8, 6), ([256] * 5, 16, 6), ([96] * 5, 8, 45), ([32] * 5, 8, 45)])
@pytest.mark.parametrize("gap", [30.0, 60.0, 120.0])
def test_ways_far_apart(sizes, block, states, gap):
    """Two kinds of latents, those of odd numbers far behind the others."""
    two_kinds(Plain(sizes, 8, block = block, tied = False, seed = 3, perturbation = 1.0), lambda N: torch.arange(N, device = DEV) % 2 == 1, states, gap)


@pytest.mark.parametrize("behind", [slice(128, 256), slice(0, 128), slice(100, 104), slice(252, 256)])
def test_a_part_far_behind(behind):
    """... and those of one part of them: whichever threads have these tell that a sum lost them."""
    def second(N):
        out = torch.zeros(N, dtype = torch.bool, device = DEV)
        out[behind] = True
        return out
    two_kinds(Plain([256] * 5, 8, block = 16, tied = False, seed = 3, perturbation = 1.0), second, 6, 120.0)


@pytest.mark.parametrize("n", [5, 9])
@pytest.mark.parametrize("H", [64, 256, 512, 1024])
def test_all_of_a_column_far_behind(H, n):
    """With nothing observed: every string goes, at one variable, by latents under which all that comes after is less probable than under the others by hundreds of bits: a level's values lie that far below the most that they
    could be by what is below it and what its tokens weigh."""
    behind(H, n)


def behind(H, n):
    V, k, chain = 8, 2, Plain([H] * n, 8, block = 8, tied = False, seed = 3, perturbation = 1.0)
    late = torch.arange(H, device = DEV) % 2 == 1
    with torch.no_grad():
        for t, ns in enumerate(chain.sums[1:]):                          # (late latents lead to late ones, by parameters near the least there are, the others to the others)
            a, b = ns._param_range
            w = chain.pc.params[a:b].view(ns.num_node_blocks, -1, ns.ch_block_size, ns.block_size)
            child, node = late.view(w.size(1), w.size(2))[None, :, :, None], late.view(w.size(0), w.size(3))[:, None, None]
            w *= (child == node) * torch.where(child, 1e-30, 1.0)
        for leaf in chain.leaves:
            layer = next(layer for layer in chain.pc.input_layer_group if leaf in layer.nodes)
            p = layer.params[slice(*leaf._param_range)].view(-1, V)
            p[late, 4:], p[~late, :4] = 0.0, 0.0
    delta = torch.full((n + 2, 2), n + 1)                                # (the state: how many tokens came; the k-th is one of the late latents')
    delta[:n, 0], delta[k + 1:n, 1] = torch.arange(1, n + 1), torch.arange(k + 2, n + 1)
    dfa, at = jc.DFA(V, (torch.arange(V) >= 4).long(), delta, 0, [n]), torch.arange(n)[None]
    truth, x = Truth(chain, dfa), torch.zeros(1, n, dtype = torch.long)
    assert -INF < float(truth(x, at >= 0, [0])[0]) < -69.0 * (n - k - 1)
    with jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
        for t in range(n):
            ask(d, truth, x, at >= 0, at == t)
            assert not d._passes


def two_kinds(chain, second, states, gap):
    """Latents of two kinds (``second(N)``: which of ``N`` are of the second) that never turn into each other, the second behind by ``gap`` bits at the root and by 40 more
    a token: in one half of the samples a token that the first lacks comes at the end, or in the middle, and what the second alone makes is all there is."""
    n, V = chain.n, chain.V
    dfa = random_automaton(V, states, 5, 2, dead = 0.0)
    with torch.no_grad():
        for t, ns in enumerate(chain.sums):
            a, b = ns._param_range
            w = chain.pc.params[a:b].view(ns.num_node_blocks, -1, ns.ch_block_size, ns.block_size)                        # [node blocks, child blocks, children, nodes]
            child = second(w.size(1) * w.size(2)).view(w.size(1), w.size(2))
            if t == 0:
                w *= torch.where(child, 2.0 ** -gap, 1.0)[None, :, :, None]
            else:
                w *= child[None, :, :, None] == second(w.size(0) * w.size(3)).view(w.size(0), w.size(3))[:, None, None]
        for t, leaf in enumerate(chain.leaves):
            for layer in chain.pc.input_layer_group:
                if leaf in layer.nodes:
                    a, b = leaf._param_range
                    p = layer.params[a:b].view(-1, V)
                    of = second(p.size(0))
                    p[of] *= 2.0 ** -40
                    p[~of, 7] = 0.0
    truth = Truth(chain, dfa)
    x = torch.randint(0, 7, (6, n), generator = torch.Generator().manual_seed(0))
    x[0, -1] = x[1, n // 2] = x[2, 0] = 7
    with jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
        for order in (range(n), reversed(range(n)), torch.randperm(n, generator = torch.Generator().manual_seed(1)).tolist()):
            missing = torch.ones(6, n, dtype = torch.bool)
            for p in order:
                ask(d, truth, x, missing, missing.clone())
                assert not d._passes
                missing[:, p] = False
            ask(d, truth, x, missing, None)
            total, _ = truth(x, missing, [])
            assert float(total[:3].max()) < -gap / 1.5 and torch.isfinite(total[:3]).any()


@pytest.mark.parametrize("sizes, block", [([16] * 6, 4), ([64] * 6, 8), ([256] * 5, 16)])
@pytest.mark.parametrize("zeros, far", [(0.7, False), (0.97, False), (0.9, True)])
def test_exact_zeros(sizes, block, zeros, far):
    """Transitions and probabilities of tokens that are 0, most of them: what no way leads to is impossible, not improbable -- also beside
    numbers a hundred bits under the others (``far``), of which some sums are made alone."""
    chain, g = Plain(sizes, 12, block = block, tied = False, seed = 5), torch.Generator(device = DEV).manual_seed(5)
    with torch.no_grad():
        p = chain.pc.params
        p[torch.rand(p.shape, device = DEV, generator = g) < zeros] = 0.0
        p[torch.rand(p.shape, device = DEV, generator = g) < (0.3 if far else 0.0)] *= 2.0 ** -60
        for layer in chain.pc.input_layer_group:
            q = layer.params
            q[torch.rand(q.shape, device = DEV, generator = g) < zeros] = 0.0
            q[torch.rand(q.shape, device = DEV, generator = g) < (0.3 if far else 0.0)] *= 2.0 ** -70
    dfa = random_automaton(chain.V, 8, 6, 9, dead = 0.1)
    truth, cc = Truth(chain, dfa), jc.compile(dfa, chain.pc)
    with cc.decoder(precision = "fp32") as d:
        for x, missing, targets in questions(dfa, chain.n, 4, 14, 11):
            ask(d, truth, x, missing, targets)
            assert not d._passes


@pytest.mark.parametrize("H, where", [(256, slice(200, 256)), (256, slice(0, 12)), (512, slice(300, 316)), (64, slice(60, 64))])
def test_a_few_latents_have_it_all(H, where):
    """Every token is all but impossible under all latents but a few that lie together, and so are these latents: what the few weigh is
    what the others' numbers are relative to, wherever they are."""
    chain = Plain([H] * 5, 12, seed = 9, block = 4)
    with torch.no_grad():
        layer = next(iter(chain.pc.input_layer_group))
        others = torch.ones(H, dtype = torch.bool, device = DEV)
        others[where] = False
        layer.params.view(-1, chain.V)[others] *= 2.0 ** -70
        for ns in {ns.get_source_ns() for ns in chain.sums}:
            a, b = ns._param_range
            child = torch.arange(H // 4, device = DEV).repeat(ns.num_node_blocks)[:, None] * 4 + torch.arange(4, device = DEV)                 # [blocks, children]
            chain.pc.params[a:b].view(-1, 4, ns.block_size)[others[child]] *= 2.0 ** -40
    dfa = random_automaton(chain.V, 8, 6, 9, dead = 0.1)
    truth, cc = Truth(chain, dfa), jc.compile(dfa, chain.pc)
    with cc.decoder(precision = "fp32") as d:
        for x, missing, targets in questions(dfa, chain.n, 3, 12, 7):
            ask(d, truth, x, missing, targets)
            assert not d._passes


def test_improbable_evidence():
    """Samples whose evidence is hundreds of bits apart in probability, side by side, in one team."""
    chain = Plain([64] * 9, 8, seed = 13, perturbation = 1.0)
    n, V, B = chain.n, chain.V, 9
    with torch.no_grad():
        next(iter(chain.pc.input_layer_group)).params.view(-1, V)[:, 0] *= 2.0 ** -90
    dfa = random_automaton(V, 9, 6, 13, dead = 0.0)
    truth, x = Truth(chain, dfa), torch.randint(1, V, (B, n), generator = torch.Generator().manual_seed(1))
    for b in range(B):
        x[b, torch.randperm(n, generator = torch.Generator().manual_seed(b))[:b]] = 0                                     # (so many improbable tokens)
    with jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
        for s in range(3):
            missing = torch.ones(B, n, dtype = torch.bool)
            for p in torch.randperm(n, generator = torch.Generator().manual_seed(s)).tolist():
                ask(d, truth, x, missing, missing.clone())
                missing[:, p] = False
        total, _ = truth(x, missing, [])
        assert float(total.max() - total.min()) > 400 and not d._passes


@pytest.mark.parametrize("H", [16, 80])
def test_longer_than_a_launch(H):
    """A chain whose steps are told in several launches, each from the last one's values, both ways."""
    chain = Plain([H] * 150, 12, seed = 2)
    dfa = random_automaton(12, 14, 9, 4, dead = 0.05)
    truth, x = Truth(chain, dfa), strings(dfa, 3, chain.n, 1)
    x[-1] = x[0]
    g = torch.Generator().manual_seed(0)
    with jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
        missing = torch.ones(3, chain.n, dtype = torch.bool)
        for k in range(5):
            targets = missing & (torch.rand(3, chain.n, generator = g) < 0.03)
            targets[:, 0] |= missing[:, 0]
            targets[:, -1] |= missing[:, -1]
            ask(d, truth, x, missing, targets if targets.any() else None, tol = 1e-4)
            ask(d, truth, x, missing, None, tol = 1e-4)
            assert not d._passes
            missing &= torch.rand(3, chain.n, generator = g) < 0.8


@pytest.mark.parametrize("dead", [0.1, 0.65, 0.97])
def test_candidates_of_an_automaton_that_tells_every_token(dead):
    """Every token has a class of its own: a handful can come, or thirty, or all of them; the candidates' probabilities are out of all that
    can, whichever are asked for."""
    chain, V = Plain([32] * 5, 80, seed = 3, block = 8), 80
    g, S = torch.Generator().manual_seed(2), 7
    delta = torch.randint(0, S, (S + 1, V), generator = g)
    delta[torch.rand(S + 1, V, generator = g) < dead] = S
    delta[torch.arange(S), torch.randint(0, V, (S,), generator = g)] = torch.arange(1, S + 1) % S                         # (every state goes on somewhere)
    delta[S] = S
    dfa = jc.DFA(V, torch.arange(V), delta, 0, list(range(S)))
    truth = Truth(chain, dfa)
    with jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
        for k, (x, missing, targets) in enumerate(questions(dfa, chain.n, 4, 10, 8)):
            ask(d, truth, x, missing, targets, few = torch.randint(0, V, (x.size(0), 40), generator = g))
            assert not d._passes


@pytest.mark.parametrize("H, S", [(16, 60), (32, 130), (64, 250), (72, 90), (256, 40)])
def test_many_columns(H, S):
    """Automata of up to hundreds of states, every one of them reached: more rows than a team of one CTA takes, or an answer's."""
    chain = Plain([H] * 6, 60, seed = 5, block = 8)
    dfa = random_automaton(60, S, 24, 6, dead = 0.02)
    truth = Truth(chain, dfa)
    cc = jc.compile(dfa, chain.pc)
    assert cc.backend.prefixes.sweeps()
    with cc.decoder(precision = "fp32") as d:
        for x, missing, targets in questions(dfa, chain.n, 2, 7, 4):
            ask(d, truth, x, missing, targets)
            assert not d._passes


@pytest.mark.parametrize("H", [16, 256])
def test_many_ways(H):
    """Hundreds of classes that lead on in hundreds of ways, as a JSON schema's do: a target is told those that differ between its columns, or
    makes all of them, shared among CTAs; its candidates, its log marginal, the passes' scoring kernel."""
    chain, V, S = Plain([H] * 6, 400, seed = 7, block = 8), 400, 40
    g = torch.Generator().manual_seed(7)
    delta = torch.randint(0, S, (S + 1, V), generator = g)
    delta[torch.rand(S + 1, V, generator = g) < 0.8] = S
    delta[S] = S
    dfa = jc.DFA(V, torch.arange(V) // 2, delta[:, ::2], 0, list(range(0, S, 3)))
    truth, shared = Truth(chain, dfa), set()
    for most in (1 << 60, -1):
        with pytest.MonkeyPatch.context() as m, jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
            m.setattr(prefix, "SCORE_MOST", most)
            for x, missing, targets in questions(dfa, chain.n, 3, 10, 9):
                ask(d, truth, x, missing, targets, few = torch.randint(0, V, (x.size(0), 60), generator = g))
                assert not d._passes
                shared.add(d._sweep.sweep.launched[-1][5] > (H + 127) // 128)
    assert shared == {True, False}


def test_short_of_shared_memory():
    """Many latents under many columns and sets of classes: fewer rows at once, the weights where they lie."""
    chain, S = Plain([1024] * 4, 90, seed = 3, block = 8), 150
    dfa = random_automaton(90, S, 90, 3, dead = 0.0)
    truth, cc, ways = Truth(chain, dfa), jc.compile(dfa, chain.pc), set()
    x, at = strings(dfa, 1, 4, 4), torch.arange(4)[None]
    one_by_one = [(x, at >= 0, at == t) for t in (3, 2, 1, 0)]           # (a level with nothing observed a question: of several a kernel of their own makes them)
    with cc.decoder(precision = "fp32") as d:
        for x, missing, targets in one_by_one + list(questions(dfa, chain.n, 1, 6, 4)):
            ask(d, truth, x, missing, targets)
            assert not d._passes
            ways |= {(q[1], q[2]) for q in d._sweep.sweep.launched if q[3] and q[0] >= 0}
    assert any(rows < 16 for rows, _ in ways) and any(not kept for _, kept in ways), ways


@pytest.mark.parametrize("H, B", [(16, 130), (64, 70), (256, 25)])
def test_many_samples(H, B):
    """More samples than the device's SMs have teams for: some to a CTA, or in launches one after another."""
    chain = Plain([H] * 6, 40, seed = 6, block = 8)
    dfa = random_automaton(40, 9, 8, 7, dead = 0.1)
    truth = Truth(chain, dfa)
    with jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
        for x, missing, targets in questions(dfa, chain.n, B, 8, 2):
            ask(d, truth, x, missing, targets)
            assert not d._passes


# -------------------------------------------------------------------------------------------------
# What is kept, and what the sweeps leave to the passes
# -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("H", [16, 80])
@pytest.mark.parametrize("seed", [0, 1])
def test_evidence_taken_back(H, seed):
    """The same variables observed in every sample, first the last ones and then fewer: what stood below them under the evidence is not what
    stands there without it."""
    chain = Plain([H] * 8, 20, seed = 6, block = 8)
    dfa = random_automaton(20, 10, 8, [6, 7][seed], dead = 0.1)
    truth, x, n = Truth(chain, dfa), strings(dfa, 3, chain.n, seed), chain.n
    g, inside, every = torch.Generator().manual_seed(seed), [], lambda at: ~torch.tensor([t in at for t in range(n)])[None].expand(3, n)
    for k in range(6):                                                                                                    # (some of them seen, then the last of those not)
        seen = sorted(torch.randperm(n - 1, generator = g)[:4].tolist())
        inside += [seen, seen[:-1], seen[:-2], seen[1:], seen[:1]]
    with jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
        for k, seen in enumerate(inside):
            missing = every(seen)
            targets = missing & (torch.arange(n) == [t for t in range(n) if t not in seen][k % 3])
            ask(d, truth, x, missing, [targets, None, missing.clone()][k % 3])
            assert not d._passes


def test_too_many_class_sets(monkeypatch):
    """An automaton with thousands of different sets of classes a step: of what stands above a variable with nothing observed before it no CTA has room for them, and the passes answer; what stands
    below is made by steps that need none of them there. Where little is missing the sweeps answer too. What a refused question did not get made, of as many samples or of fewer, is not there for the next."""
    chain, S, C = Plain([64] * 5, 400, seed = 4, block = 8), 110, 400
    g = torch.Generator().manual_seed(4)
    delta = torch.randint(0, S, (S, C), generator = g)
    dfa = jc.DFA(400, torch.arange(400), delta, 0, list(range(0, S, 2)))
    truth, x, n, passes = Truth(chain, dfa), strings(dfa, 2, chain.n, 4), chain.n, []
    with jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
        for seen, asked, B in (((), 2, 2), ((0, 1, 2, 4), 3, 2), ((), 0, 1), ((0, 1, 2, 4), 3, 2), ((0, 1, 3, 4), 2, 2), ((0, 1, 2), 3, 2), ((0, 1, 2, 3), 4, 2), ((0,), 1, 2), ((1, 2, 3, 4), 0, 1),
                               ((), 4, 2), ((1, 2, 3, 4), 0, 1)):
            missing = ~torch.tensor([t in seen for t in range(n)])[None].expand(B, n)
            ask(d, truth, x[:B], missing, missing & (torch.arange(n) == asked))
            passes.append(d._passes)
    assert passes[0] and not any(passes[1:4]) and not passes[-1], passes


@pytest.mark.parametrize("H", [16, 256])
def test_refused_on_the_way(H, monkeypatch):
    """Questions that are too large for the sweeps at that moment, the passes' then: the next ones are right, whichever answers."""
    chain = Plain([H] * 7, 30, seed = 8, block = 8)
    dfa = random_automaton(30, 10, 8, 8, dead = 0.1)
    truth, passes = Truth(chain, dfa), []
    with jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
        for k, (x, missing, targets) in enumerate(questions(dfa, chain.n, 3, 24, 5)):
            if d._sweep is not None and d._sweep.masses is not None:                                                      # (what a question may take: nothing, a little, all)
                s, inf = d._sweep, float("inf")
                s.sweep.limit([0.0, inf, 3.0 * H * H, inf, inf][k % 5], [inf, inf, inf, 0.0, inf][k % 5])
            ask(d, truth, x, missing, targets)
            passes.append(d._passes)
    assert any(passes) and not all(passes)


def test_a_small_budget():
    """What the sweeps keep, of many samples at any column, takes no more than the session's budget: else the passes answer."""
    chain = CIRCUITS["tied"](4)
    dfa = random_automaton(chain.V, 9, 6, 4, dead = 0.1)
    truth, cc = Truth(chain, dfa), jc.compile(dfa, chain.pc)
    for budget, kept in ((1 << 26, True), (1 << 13, False)):
        with cc.decoder(precision = "fp32", memory_budget = budget) as d:
            for x, missing, targets in questions(dfa, chain.n, 60, 4, 1, others = False):
                missing[:, 0], targets = True, missing.clone()
                targets[:, 0] = True
                ask(d, truth, x, missing, targets)
                assert d._passes == (not kept)


@pytest.mark.parametrize("H", [16, 300])
def test_what_is_kept_of_a_sample(H):
    """Values of the columns it can be at: one or a few in a session that decodes, whatever the automaton; what a question leaves behind is let go of when it is half of all, and what is kept goes along to a larger block."""
    chain, B, n = Plain([H] * 10, 40, seed = 2, block = 4), 3, 10
    dfa = random_automaton(40, 60, 16, 3, dead = 0.3)
    truth, cc, x = Truth(chain, dfa), jc.compile(dfa, chain.pc), strings(dfa, 3, n, 1)
    with cc.decoder(precision = "fp32") as d:
        for p in range(n):
            ask(d, truth, x, (torch.arange(n) >= p)[None].expand(B, n), (torch.arange(n) == p)[None].expand(B, n))
            taken, waste, _ = d._sweep.sweep.units
            assert not d._passes and waste == 0 and taken <= p * B
    moved, left = False, False
    for seed in range(4):
        with cc.decoder(precision = "fp32") as d:
            last = (0, 0, 0)
            for x, missing, targets in questions(dfa, n, B, 30, seed, change = 0.1, others = False):
                ask(d, truth, x, missing, targets)
                now = tuple(d._sweep.sweep.units)
                assert not d._passes and now[1] <= now[0] <= now[2]
                moved, left, last = moved or last[0] > 0 and now[2] > last[2], left or now[1] > 0, now
    assert moved and left


def test_parameters_of_a_session():
    """A session's answers are of the parameters at its first question until it is reset."""
    chain = CIRCUITS["tied"](8)
    dfa = random_automaton(chain.V, 9, 6, 8, dead = 0.1)
    cc = jc.compile(dfa, chain.pc)
    with cc.decoder(precision = "fp32") as d:
        for turn in range(3):
            truth = Truth(chain, dfa)
            for x, missing, targets in questions(dfa, chain.n, 3, 6, turn):
                ask(d, truth, x, missing, targets)
                assert not d._passes
            with torch.no_grad():
                chain.pc.params.mul_(torch.exp(torch.randn(chain.pc.params.shape, device = DEV, generator = torch.Generator(device = DEV).manual_seed(turn))))
                chain.pc._normalize_parameters(chain.pc.params)
                for layer in chain.pc.input_layer_group:
                    layer.params.mul_(torch.exp(torch.randn(layer.params.shape, device = DEV, generator = torch.Generator(device = DEV).manual_seed(turn + 9))))
                    layer._normalize_parameters(layer.params) if hasattr(layer, "_normalize_parameters") else None
            d.reset()


def test_sums_that_do_not_add_up():
    """Parameters nobody normalized: what the circuit computes, as it is."""
    chain = CIRCUITS["untied"](3)
    with torch.no_grad():
        chain.pc.params.mul_(7.0)
        chain.pc.params[::3] *= 40.0
    dfa = random_automaton(chain.V, 8, 6, 3, dead = 0.1)
    truth = Truth(chain, dfa)
    with jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
        for x, missing, targets in questions(dfa, chain.n, 4, 10, 6):
            ask(d, truth, x, missing, targets)
            assert not d._passes


def test_masks_and_errors():
    """Masks for every sample or for all, on either device, positions, prefixes; what is observed cannot be asked for, and a token is one of
    the vocabulary's."""
    chain = CIRCUITS["tied"](1)
    n, V = chain.n, chain.V
    dfa = random_automaton(V, 8, 6, 1, dead = 0.0)
    truth, x = Truth(chain, dfa), strings(dfa, 3, n, 1)
    missing = torch.tensor([t in (1, 3, 4) for t in range(n)])
    total, want = truth(x, missing.expand(3, n))
    with jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
        for m in (missing, missing.to(DEV), missing.expand(3, n), missing.to(DEV).expand(3, n)):
            for y in (x, x.to(DEV), x.int()):
                close(d.conditional(y, m, targets = [3]), want[3])
                close(d.conditional(y, m, targets = m).view(3, 3, V), torch.stack([want[1], want[3], want[4]], 1))
                close(d.conditional(y, m).view(3, 3, V)[:, 1], want[3])
                close(d.marginal(y, m), total)
                assert not d._passes
        close(d.conditional(torch.where(x < V - 1, x - V, x), missing, targets = [3]), want[3])                           # (from the end, as indices; -1: missing)
        close(d.conditional(x[:, :2], targets = [4]), truth(x, torch.arange(n)[None].expand(3, n) >= 2, [4])[1][4])       # (a prefix, the rest missing)
        assert not d._passes
        with pytest.raises(ValueError):
            d.conditional(x, missing, targets = [2])
        y = x.clone()
        y[1, 0] = V
        with pytest.raises(IndexError):
            d.conditional(y, missing, targets = [3])
        close(d.conditional(x, missing, targets = [3]), want[3])


def test_which_automata(monkeypatch):
    """Of at most 256 states at any boundary, or of some thousands (``wide_test``); the walks alone, token by token, under wider ones (``far_test``). Of more than ``NARROW`` the kernels of many CTAs, where
    there are such and the latents are at most ``LIGHT``; under gates also more than ``ALONE``."""
    from pyjuice.constraints.inference.dfa_exact.kernels import c as modules
    chain = CIRCUITS["tied"](2)
    of = lambda dfa: jc.compile(dfa, chain.pc).backend.prefixes
    few = random_automaton(chain.V, 8, 6, 1)
    assert of(few).columns is not None
    columns, there = automaton.most_columns(jc.compile(few, chain.pc).backend.layout), modules.get_prefix_module
    for narrow, wides in ((columns, True), (columns - 1, True), (columns - 1, False)):
        with monkeypatch.context() as m:
            m.setattr(prefix, "NARROW", narrow)
            m.setattr(modules, "get_prefix_module", lambda gated = False, circuits = False, wide = False: None if wide and not wides else there(gated, circuits, wide))
            made = of(few)
            assert made.sweeps() and made.sweeps(object()) and (made.columns is not None) == (narrow == columns or not wides)
            assert (made._wide is None) == (narrow == columns)          # (not looked for in vain)
            assert made.lists() == ("few" if narrow == columns or not wides else "wide")
            m.setattr(prefix, "ALONE", 0)
            made = of(few)                                              # (under gates: alike, but of latents that a CTA takes alone)
            assert made.sweeps(object()) and made.lists(object()) == made.lists()
            m.setattr(prefix, "ALONE", 1 << 10)
            assert of(few).lists(object()) == "few"
            m.setattr(prefix, "LIGHT", 4)
            assert of(few).columns is not None
    many = random_automaton(chain.V, 1500, 30, 1, dead = 0.0)
    assert of(many) is not None and of(many).columns is None
    x, n = strings(many, 2, chain.n, 0), chain.n
    for most in (wide.COLUMNS, 1000):
        monkeypatch.setattr(wide, "COLUMNS", most)
        with jc.compile(many, chain.pc).decoder(precision = "fp32") as d:
            for p in range(n):
                close(d.conditional(x, (torch.arange(n) >= p)[None].expand(2, n), targets = [p]), chain.exact(many, x.to(DEV), p)[1])
                assert not d._passes and (most == 1000) == (d._walk is not None and d._walk.below is not None)
            d.conditional(x, torch.ones(2, n, dtype = torch.bool), targets = [1])
            assert d._passes == (most == 1000)

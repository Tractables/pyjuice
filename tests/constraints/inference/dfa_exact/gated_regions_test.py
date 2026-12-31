"""
Any circuit's questions region by region under a session's gates (``queries/regions.py``, ``kernels/c/regions.cuh``: GATED): the circuits of ``regions_test``, their sums gated, against exact float64 sums and
the passes over the layers -- gates of any size for some or all of the sums, every sample's own or all samples', far apart, or shut.
"""

from unittest import mock

import pytest
import torch

import pyjuice as juice
import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.queries import prefix, regions
from pyjuice.nodes import multiply, summate

from . import regions_test
from .conftest import gate_sums, opened
from .prefix_test import DEV, INF, random_automaton, strings
from .regions_test import CIRCUITS, ask, halves, leaf, pd
from .strong_check_test import Float64Reference
from .sweep_test import questions

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU")


# -------------------------------------------------------------------------------------------------
# Circuits, gates, the truth
# -------------------------------------------------------------------------------------------------

def gated(make, node, child, which = lambda ns: True, tie = False):
    """What ``make`` makes with ``regions_test``'s functions, every sum that ``which`` picks gated before it is compiled: one gate for ``node`` nodes and ``child`` children, or for a block of these where it is
    smaller."""
    plain = regions_test.compiled
    def compiled(root, seed, perturbation = 3.0):
        gate_sums(root, node_gate = lambda ns: min(node, ns.block_size), child_gate = lambda ns: min(child, ns.ch_block_size), which = which, tie_external = tie)
        return plain(root, seed, perturbation)
    with mock.patch.object(regions_test, "compiled", compiled):
        return make()


def gates_of(pc, B, seed, spread = 2.0, shut = 0.0, some = lambda k, layer: True):
    """Log gates for a circuit's gated sums (``some``: which of their layers are given any), a share ``shut`` of them shut: ``{node group: [B, node gates, child gates]}``, copies whose gates are tied the
    same."""
    g, made, out = torch.Generator(device = DEV).manual_seed(seed), {}, {}
    for ns in given(pc, some):
        owner = ns.parameterization.storage_owner(ns)
        if owner not in made:
            v = spread * torch.randn(ns.parameterization.tensor_shapes(ns, B)[0], device = DEV, generator = g)
            v[torch.rand(v.shape, device = DEV, generator = g) < shut] = -INF
            made[owner] = v
        out[ns] = made[owner]
    return out


def given(pc, some = lambda k, layer: True):
    """The gated node groups of the sum layers that ``some`` picks."""
    layers = [layer for lg in pc.inner_layer_groups if lg.is_sum() for layer in lg.layers if getattr(layer, "parameterization", None) is not None]
    return [ns for k, layer in enumerate(layers) if some(k, layer) for ns in layer.nodes]


def log_weights(ref, ns, gates):
    """float64 [samples or 1, nodes, children]: the logs of a sum's weights under its gates, -inf for a node that has none open."""
    w = torch.log(ref.sum_weights(ns))[None]
    if gates is None or ns not in gates:
        return w
    node, child = ns.parameterization.gate_sizes(ns)
    w = w + gates[ns].double().repeat_interleave(node, 1).repeat_interleave(child, 2)
    whole = torch.logsumexp(w, 2, keepdim = True)
    return torch.where(torch.isfinite(whole), w - whole, -INF)


class Reference(Float64Reference):
    """The float64 reference under ``gates`` (its weights normalized in logs)."""

    def __init__(self, pc, dfa, n, gates = None):
        super().__init__(pc, dfa, n)
        self.log_w = {ns: log_weights(self, ns, gates).exp() for ns in self.order if ns.is_sum()}

    def weights(self, ns, B):
        return self.log_w[ns]


class Logs:
    """What :class:`Reference` says, of numbers however far apart: every node's values for all pairs of the automaton's states [nodes, samples, states, states], and what stands beside them, in logs throughout."""

    def __init__(self, pc, dfa, n, gates = None):
        ref = Float64Reference(pc, dfa, n)
        self.order, self.scope, self.n = ref.order, ref.scope, n
        self.w = {ns: log_weights(ref, ns, gates) for ns in self.order if ns.is_sum()}
        self.p = {ns: torch.log(ref.token_probs(ns)) for ns in self.order if ns.is_input()}
        self.to, self.start, self.accept = dfa.delta.to(DEV).long()[:, dfa.token_class.to(DEV).long()], dfa.initial, dfa.accept.to(DEV)      # [states, V]

    @staticmethod
    def times(a, b):
        return torch.stack([torch.logsumexp(a[:, :, :, :] + b[:, :, :, j, None].transpose(2, 3), 3) for j in range(b.size(3))], 3)

    def _of(self, x, missing):
        B, S, values = x.size(0), self.to.size(0), {}
        end = torch.where(self.accept, 0.0, -INF).double()
        for ns in self.order:
            i, _ = self.scope[ns]
            if ns.is_input():
                p = self.p[ns][:, None].expand(-1, B, -1).clone()                                                         # [nodes, B, V]
                seen = ~missing[:, i].to(DEV)
                p[:, seen] = torch.where(torch.arange(p.size(2), device = DEV) == x[seen, i].to(DEV)[:, None], p[:, seen], -INF)
                values[ns] = torch.stack([torch.logsumexp(p[:, :, None] + torch.where(self.to == s, 0.0, -INF).double(), 3) for s in range(S)], 3)
            elif ns.is_prod():
                v = None
                for c in sorted(ns.chs, key = lambda c: self.scope[c]):
                    v = values[c] if v is None else self.times(v, values[c])
                values[ns] = v
            else:
                y = torch.cat([values[c] for c in ns.chs])
                values[ns] = torch.stack([torch.logsumexp(self.w[ns][:, k].t()[:, :, None, None] + y, 0) for k in range(ns.num_nodes)])
        return values, end

    def inside(self, x, missing):
        values, end = self._of(x, missing)
        return torch.logsumexp(values[self.order[-1]][0, :, self.start] + end, 1)

    def conditionals(self, x, missing):
        values, end = self._of(x, missing)
        beside, B, T = {ns: torch.full_like(v, -INF) for ns, v in values.items()}, x.size(0), lambda v: v.transpose(2, 3)
        beside[self.order[-1]][:, :, self.start] = end
        for ns in reversed(self.order):
            if ns.is_sum():
                k = 0
                y = torch.stack([torch.logsumexp(self.w[ns][:, :, c].t()[:, :, None, None] + beside[ns], 0) for c in range(self.w[ns].size(2))])
                for c in ns.chs:
                    beside[c], k = torch.logaddexp(beside[c], y[k:k + c.num_nodes]), k + c.num_nodes
            elif ns.is_prod():
                of = sorted(ns.chs, key = lambda c: self.scope[c])
                for m, c in enumerate(of):
                    y = beside[ns]
                    for a in of[:m]:
                        y = self.times(T(values[a]), y)
                    for a in reversed(of[m + 1:]):
                        y = self.times(y, T(values[a]))
                    beside[c] = torch.logaddexp(beside[c], y)
        total, rows, V = torch.logsumexp(values[self.order[-1]][0, :, self.start] + end, 1), missing.nonzero().tolist(), self.to.size(1)
        out = torch.full((len(rows), V), -INF, dtype = torch.float64, device = DEV)
        states = torch.arange(self.to.size(0), device = DEV)[:, None]
        for ns in self.order:
            if ns.is_input():
                for r, (b, t) in enumerate(rows):
                    if t == self.scope[ns][0]:
                        out[r] = torch.logaddexp(out[r], torch.logsumexp((self.p[ns][:, None] + beside[ns][:, b][:, states, self.to]).flatten(0, 1), 0))
        size = total[[b for b, _ in rows]][:, None]
        return total, torch.where(torch.isfinite(size), out - size, -INF)


# -------------------------------------------------------------------------------------------------
# The answers
# -------------------------------------------------------------------------------------------------

#: nodes and children of a gate, by the test's seed: blocks, one of each, less than four, more children than nodes
SIZES = [(64, 64), (1, 1), (2, 64), (4, 1), (64, 2)]


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("circuit", list(CIRCUITS))
def test_random_questions(circuit, seed, monkeypatch):
    """Sessions of questions of every kind, under gates of their samples' own (even seeds) or of all."""
    monkeypatch.setattr(prefix, "SCORE_MOST", -1 if seed == 3 else 1 << 60)
    pc, own, B, V = gated(lambda: CIRCUITS[circuit](seed), *SIZES[seed]), seed % 2 == 0, [1, 4, 7, 3, 6][seed], 30
    n, gates = pc.num_vars, gates_of(pc, B if own else 1, seed, spread = [1.0, 3.0, 2.0, 8.0, 4.0][seed], shut = [0.0, 0.1, 0.0, 0.2, 0.1][seed])
    dfa = random_automaton(V, [5, 9, 12, 20, 14][seed], [4, 9, 16, 30, 8][seed], [17, 11, 12, 13, 14][seed], dead = [0.3, 0.1, 0.4, 0.2, 0.3][seed], initial = [0, 3, 0, 5, 0][seed])
    ref, g = Reference(pc, dfa, n, gates), torch.Generator().manual_seed(seed)
    with opened(jc.compile(dfa, pc), precision = "fp32", sum_external_params = gates) as d:
        for q, (x, missing, targets) in enumerate(questions(dfa, n, B, 14, seed + 10, others = not own)):
            few = torch.randint(-1, V + 3, [(11,), (x.size(0), 5), (x.size(0), n, 37)][q % 3], generator = g)
            ask(d, ref, x, missing, targets, few = few)
            assert not d._passes


@pytest.mark.parametrize("circuit", ["halves", "halves of inputs", "around", "four", "intervals"])
@pytest.mark.parametrize("node, child", [(4, 4), (1, 1), (4, 1)])
@pytest.mark.parametrize("apart", [40.0, 90.0, 150.0, 1000.0])
def test_gates_far_apart(circuit, node, child, apart):
    """Gates of one node that lie up to ``apart`` nats from each other, so that what the least of them lets through is no number in fp32 beside what the others do: it is there, and all there is where the
    evidence leaves nothing else -- the first four nodes of an input alone have the token that comes in the middle or at the end."""
    make = dict(CIRCUITS, halves = lambda s: halves(6, 8, 10, seed = s), around = lambda s: regions_test.around(5, 8, 10, seed = s), four = lambda s: regions_test.four(8, 10, seed = s),
                **{"intervals": lambda s: pd(5, 8, 10, seed = s, block_size = 4), "halves of inputs": lambda s: halves(5, 16, 10, seed = s, over = False)})
    pc, B = gated(lambda: make[circuit](4), node, child), 4
    n, gates, g = pc.num_vars, gates_of(pc, B, 1, spread = 1.0), torch.Generator(device = DEV).manual_seed(2)
    with torch.no_grad():
        for layer in pc.input_layer_group:
            for ns in layer.nodes:
                p = layer.params[slice(*ns.get_source_ns()._param_range)].view(-1, 10)
                p[4:, 9] = 0.0
    for ns, v in gates.items():                                          # (.. and what leads to these is what is least open)
        size, at = ns.parameterization.gate_sizes(ns)[1], torch.cat([torch.arange(c.num_nodes) for c in ns.chs])
        v -= apart * torch.rand(v.shape, device = DEV, generator = g)
        v[:, :, (at[::size] < 4).to(DEV)] -= apart
    dfa = random_automaton(10, 5, 5, 2, dead = 0.1)
    ref, x = Logs(pc, dfa, n, gates), torch.randint(0, 9, (B, n), generator = torch.Generator().manual_seed(0))
    x[0, -1] = x[1, n // 2] = x[2, 0] = 9
    with opened(jc.compile(dfa, pc), precision = "fp32", sum_external_params = gates) as d:
        for order in (range(n), torch.randperm(n, generator = torch.Generator().manual_seed(1)).tolist()):
            missing = torch.ones(B, n, dtype = torch.bool)
            for p in order:
                ask(d, ref, x, missing, missing.clone())
                assert not d._passes
                missing[:, p] = False
            ask(d, ref, x, missing, None)


@pytest.mark.parametrize("circuit", ["halves", "sizes", "intervals", "wide"])
@pytest.mark.parametrize("least", [1e-20, 1e-36])
def test_small_parameters_and_gates(circuit, least):
    """A parameter near the least number there is, times a gate that is not, is none: what goes by such ways alone is right all the same."""
    pc = gated(lambda: CIRCUITS[circuit](4), 64, 64)
    with torch.no_grad():
        for ns in {ns.get_source_ns() for ns in pc.root_ns if ns.is_sum() and ns.num_nodes > 1}:
            w = pc.params[slice(*ns._param_range)].view(-1, ns.ch_block_size, ns.block_size)                              # [edges, children, nodes]
            w[:, :, 1::2] *= least
            w[:, ::2, 1::2] = 0.0                                        # (every other node has such parameters alone, and of half of its children)
    gates, dfa = gates_of(pc, 3, 5, spread = 12.0), random_automaton(30, 8, 6, 3, dead = 0.1)
    ref = Reference(pc, dfa, pc.num_vars, gates)
    with opened(jc.compile(dfa, pc), precision = "fp32", sum_external_params = gates) as d:
        for x, missing, targets in questions(dfa, pc.num_vars, 3, 12, 4, others = False):
            ask(d, ref, x, missing, targets)
            assert not d._passes


@pytest.mark.parametrize("make, node, child", [(lambda: halves(6, 16, 30), 4, 4), (lambda: halves(6, 16, 30), 1, 1), (lambda: pd(6, 16, 30, block_size = 4), 4, 4), (lambda: halves(4, 256, 30, block = 32), 1, 1)])
@pytest.mark.parametrize("behind, shut, least", [(60.0, 60.0, 2.0 ** -110), (70.0, 100.0, 2.0 ** -80), (0.0, 140.0, 1.0)])
def test_products_that_are_no_numbers(make, node, child, behind, shut, least):
    """Two kinds of blocks of four nodes that never meet but at the root. The second's tokens are ``behind`` the first's by so many bits, its parameters small, and its gates to its own kind all but ``shut``, to the
    other, of which it has no part, wide open: a product of the three is no number in fp32, beside others that are, and all that such a node has."""
    pc, kind = gated(make, node, child), lambda k: (torch.arange(k, device = DEV) // 4 % 2).bool()
    with torch.no_grad():
        for ns in {ns.get_source_ns() for ns in pc.root_ns if ns.is_sum() and ns.num_nodes > 1}:
            w = pc.params[slice(*ns._param_range)].view(-1, ns.ch_block_size, ns.block_size); nodes, blocks = kind(ns.num_nodes), torch.cat([kind(c.num_nodes) for c in ns.chs])
            for e, (a, c) in enumerate(ns.edge_ids.t().tolist()):
                to, of = nodes[a * ns.block_size:][:ns.block_size], blocks[c * ns.ch_block_size:][:ns.ch_block_size]
                w[e] *= (of[:, None] == to[None]) * torch.where(to, least, 1.0)[None]
        for layer in pc.input_layer_group:
            for ns in layer.nodes:
                p = layer.params[slice(*ns._param_range)].view(-1, 30)
                p[kind(ns.num_nodes)] *= 2.0 ** -behind
                p[~kind(ns.num_nodes), 7] = 0.0
    some, n = random_automaton(30, 6, 5, 2, dead = 0.0), pc.num_vars
    gates, dfa = gates_of(pc, 5, 3, spread = 0.5), jc.DFA(30, some.token_class, some.delta, some.initial, list(range(6)))
    for ns, v in gates.items():
        if ns.num_nodes > 1:
            size = ns.parameterization.gate_sizes(ns); second = kind(ns.num_nodes)[::size[0]], torch.cat([kind(c.num_nodes)[::size[1]] for c in ns.chs])
            v[:, second[0][:, None] & second[1][None]] -= shut * 0.6931
    ref, x = Reference(pc, dfa, n, gates), torch.randint(0, 7, (5, n), generator = torch.Generator().manual_seed(0))
    x[0, -1] = x[1, n // 2] = x[2, 0] = 7                                # (a token that the first kind lacks)
    with opened(jc.compile(dfa, pc), precision = "fp32", sum_external_params = gates) as d:
        for order in (range(n), torch.randperm(n, generator = torch.Generator().manual_seed(0)).tolist()):
            missing = torch.ones(5, n, dtype = torch.bool)
            for p in order:
                ask(d, ref, x, missing, missing.clone())
                assert not d._passes
                missing[:, p] = False
            ask(d, ref, x, missing, None)
            assert torch.isfinite(ref.inside(x, missing)[:3]).all()


@pytest.mark.parametrize("circuit", ["halves", "sizes", "around", "four", "intervals", "many intervals", "shared products", "wide"])
def test_nodes_without_an_open_gate(circuit):
    """Nodes all of whose gates are shut are nobody's: of every sum some, others for every sample; and children that no node's gate is open for."""
    pc = gated(lambda: CIRCUITS[circuit](6), 4, 4)
    gates = gates_of(pc, 4, 3)
    for t, v in enumerate(gates.values()):
        for b in range(4):
            if v.size(1) > 1:
                v[b, (b + t) % v.size(1)] = -INF
            if v.size(2) > 1 and b > 1:
                v[b, :, (b + 2 * t) % v.size(2)] = -INF
    dfa = random_automaton(30, 8, 6, 3, dead = 0.1)
    ref = Reference(pc, dfa, pc.num_vars, gates)
    with opened(jc.compile(dfa, pc), precision = "fp32", sum_external_params = gates) as d:
        for x, missing, targets in questions(dfa, pc.num_vars, 4, 12, 4, others = False):
            ask(d, ref, x, missing, targets)
            assert not d._passes


def some_blocks(seed):
    """A sum of some blocks alone of its products, the second of which nobody takes, over children in another order than their blocks'."""
    with juice.set_block_size(4):
        x = [leaf(t, 12, 30, 4) for t in range(4)]
        s = lambda *of, **kw: summate(multiply(*of), num_node_blocks = 3, **kw)
        left = s(x[0], x[1], edge_ids = torch.tensor([[0, 0, 1, 2], [2, 0, 2, 0]]))                                       # (the middle block of its children: nobody's)
        right = s(x[2], x[3], edge_ids = torch.tensor([[2, 0, 1, 1], [1, 2, 0, 1]]))
        of = [multiply(left, x[2]), multiply(left, x[2]), multiply(s(x[0], x[1]), x[2])]
        three = summate(*of, num_node_blocks = 3, edge_ids = torch.tensor([[0, 0, 1, 1, 2, 2], [8, 0, 1, 7, 2, 6]]))      # (.. nor the second product's blocks 3 .. 5)
        root = summate(multiply(left, right), multiply(three, x[3]), num_node_blocks = 1, block_size = 1, edge_ids = torch.tensor([[0, 0, 0, 0], [5, 0, 2, 3]]))
    return regions_test.compiled(root, seed)


@pytest.mark.parametrize("node, child", [(4, 4), (1, 1), (2, 4), (4, 2)])
def test_sums_of_some_blocks(node, child):
    """Gates of blocks that no edge connects count for nothing, however large, and a region has the children of the products it takes alone."""
    pc = gated(lambda: some_blocks(1), node, child)
    gates, dfa = gates_of(pc, 5, 2, spread = 3.0, shut = 0.1), random_automaton(30, 7, 9, 3, dead = 0.2)
    ref = Reference(pc, dfa, 4, gates)
    for ns, v in gates.items():                                          # (after the reference has read them: it is not to change)
        blocks = torch.zeros(ns.num_node_blocks, ns.num_ch_nodes // ns.ch_block_size, dtype = torch.bool)
        blocks[ns.edge_ids[0].cpu(), ns.edge_ids[1].cpu()] = True
        a, c = ns.parameterization.gate_counts(ns)
        v[:, ~blocks.repeat_interleave(a, 0).repeat_interleave(c, 1).to(DEV)] = 500.0
    with opened(jc.compile(dfa, pc), precision = "fp32", sum_external_params = gates) as d:
        for x, missing, targets in questions(dfa, 4, 5, 16, 4, others = False):
            ask(d, ref, x, missing, targets)
            assert not d._passes


@pytest.mark.parametrize("circuit", ["halves", "around", "intervals"])
def test_exact_zeros(circuit):
    """Parameters and probabilities of tokens that are 0, most of them, or a hundred bits under the others, under gates: what no way leads to is impossible, not improbable."""
    pc, g = gated(lambda: CIRCUITS[circuit](5), 4, 2), torch.Generator(device = DEV).manual_seed(5)
    with torch.no_grad():
        for p, small in [(pc.params, 60.0)] + [(layer.params, 70.0) for layer in pc.input_layer_group]:
            p[torch.rand(p.shape, device = DEV, generator = g) < 0.6] = 0.0
            p[torch.rand(p.shape, device = DEV, generator = g) < 0.3] *= 2.0 ** -small
    dfa, gates = random_automaton(30, 8, 6, 9, dead = 0.1), gates_of(pc, 4, 1, spread = 6.0, shut = 0.1)
    ref = Reference(pc, dfa, pc.num_vars, gates)
    with opened(jc.compile(dfa, pc), precision = "fp32", sum_external_params = gates) as d:
        for x, missing, targets in questions(dfa, pc.num_vars, 4, 12, 11, others = False):
            ask(d, ref, x, missing, targets)
            assert not d._passes


@pytest.mark.parametrize("precision", ["bf16", "tf32", "fp32"])
@pytest.mark.parametrize("batch", [1, 6])
@pytest.mark.parametrize("circuit", [lambda: pd(9, 32, 200), lambda: halves(12, 64, 200, block = 16), lambda: regions_test.around(13, 32, 200, block = 8)])
def test_as_the_passes(circuit, precision, batch, monkeypatch):
    """What the passes over the layers say under the same gates, whichever answers."""
    pc = gated(circuit, 64, 64)
    n, V = pc.num_vars, 200
    dfa, gates = random_automaton(V, 20, 12, 3), gates_of(pc, batch, 3)
    cc, asked, out = jc.compile(dfa, pc), list(questions(dfa, n, 6, 12, 5, others = batch == 1)), []
    for on in (True, False):
        monkeypatch.setattr(regions, "ENABLED", on)
        with opened(cc, precision = precision, sum_external_params = gates) as d:
            out.append([d.marginal(x, m) if t is None else d.conditional(x, m, targets = t, return_log_marginal = True) for x, m, t in asked])
            assert d._passes != on
    for a, b in zip(*out):
        for u, v in zip(*[(w,) if torch.is_tensor(w) else w for w in (a, b)]):
            assert torch.equal(torch.isfinite(u), torch.isfinite(v))
            on = torch.isfinite(u)
            assert float((u[on] - v[on]).abs().max()) < (1e-4 if precision == "fp32" else 1.5e-2)


@pytest.mark.parametrize("circuit", ["halves", "around", "four", "intervals"])
def test_some_sums_given_gates(circuit):
    """Gated sums that a session gives no gates are as they are, their parameters added up to 1 or not; and so are all of a session that gives none, or of a circuit of which some are not gated."""
    pc = gated(lambda: CIRCUITS[circuit](1), 4, 4)
    with torch.no_grad():
        pc.params *= 0.5 + torch.rand(pc.params.shape, device = DEV, generator = torch.Generator(device = DEV).manual_seed(0))
    n, dfa = pc.num_vars, random_automaton(30, 9, 8, 3, dead = 0.1)
    cc = jc.compile(dfa, pc)
    for some in (lambda k, layer: k % 2 == 0, lambda k, layer: k % 2 == 1, lambda k, layer: k == 0, None):
        gates = None if some is None else gates_of(pc, 3, 2, some = some)
        ref = Reference(pc, dfa, n, gates)
        with opened(cc, precision = "fp32", **({} if gates is None else dict(sum_external_params = gates))) as d:
            for q in questions(dfa, n, 3, 8, 6, others = False):
                ask(d, ref, *q)
                assert not d._passes
    pc = gated(lambda: CIRCUITS[circuit](1), 4, 4, which = lambda ns: len(ns.scope) > 2)
    gates = gates_of(pc, 3, 2)
    ref = Reference(pc, dfa, n, gates)
    with opened(jc.compile(dfa, pc), precision = "fp32", sum_external_params = gates) as d:
        for q in questions(dfa, n, 3, 8, 6, others = False):
            ask(d, ref, *q)
            assert not d._passes


@pytest.mark.parametrize("tie", [False, True])
def test_tied_sums(tie):
    """Sums that share their parameters, each with gates of its own, or all with the same."""
    def make():
        with juice.set_block_size(8):
            x = leaf(0, 16, 30, 8)
            pair = summate(multiply(x, x.duplicate(1, tie_params = True)), num_node_blocks = 2)
            four = [pair] + [pair.duplicate(multiply(x.duplicate(t, tie_params = True), x.duplicate(t + 1, tie_params = True)), tie_params = True) for t in (2, 4, 6)]
            up = summate(multiply(four[0], four[1]), num_node_blocks = 2)
            root = summate(multiply(up, up.duplicate(multiply(four[2], four[3]), tie_params = True)), num_node_blocks = 1, block_size = 1)
        return regions_test.compiled(root, 2)
    pc = gated(make, 8, 4, tie = tie)
    gates, dfa = gates_of(pc, 3, 1, spread = 3.0), random_automaton(30, 9, 8, 3, dead = 0.1)
    assert len({v.data_ptr() for v in gates.values()}) == (3 if tie else 7)
    ref = Reference(pc, dfa, 8, gates)
    with opened(jc.compile(dfa, pc), precision = "fp32", sum_external_params = gates) as d:
        for q in questions(dfa, 8, 3, 14, 6, others = False):
            ask(d, ref, *q)
            assert not d._passes


def test_what_is_every_samples():
    """Under gates that all samples share, what nothing is observed of is made once for all of them; under their own, that of the inputs alone -- and either is made once a session."""
    pc, dfa, B = gated(lambda: halves(8, 16, 30), 4, 4), random_automaton(30, 6, 5, 2, dead = 0.0), 6
    cc, x, none, taken = jc.compile(dfa, pc), strings(dfa, 6, 8, 3), torch.ones(6, 8, dtype = torch.bool), []
    one = lambda t: (torch.arange(8) == t)[None].expand(B, 8)
    for rows in (1, B):
        gates = gates_of(pc, rows, 1)
        ref = Reference(pc, dfa, 8, gates)
        with opened(cc, precision = "fp32", sum_external_params = gates) as d:
            ask(d, ref, x, none, one(2))
            works, made = d._sweep.sweep.made
            taken.append((works, made))
            ask(d, ref, x, none, one(2))
            assert d._sweep.sweep.made == [0, 0] and d._sweep.sweep.levels == 0
            some = none.clone()
            some[:, 5] = False
            ask(d, ref, x, some, one(2))
            ask(d, ref, x, none, one(2))                                 # (taken back: only those that all share are there still)
            assert (d._sweep.sweep.levels == 0) == (rows == 1)
    (works, made), (works1, made1) = taken
    assert works == works1 and made == works and made1 == works + (B - 1) * (works - 7)                                    # (of seven inputs what stands inside: the eighth is asked for)


def test_samples_alike():
    """Samples that observe and ask for the same variables are made together, a step's rows of several, each under its own gates."""
    pc, dfa, B, n = gated(lambda: halves(8, 16, 30), 4, 8), random_automaton(30, 14, 6, 4, dead = 0.1), 20, 8
    gates, x = gates_of(pc, B, 7, spread = 3.0), strings(dfa, 20, 8, 4)
    ref = Reference(pc, dfa, n, gates)
    with opened(jc.compile(dfa, pc), precision = "fp32", sum_external_params = gates) as d:
        missing = torch.ones(B, n, dtype = torch.bool)
        for k, p in enumerate([3, 6, 0, 5, 1, 7, 2, 4]):
            ask(d, ref, x, missing, (torch.arange(n) == p)[None].expand(B, n))
            work, all_ = d._sweep.sweep.made
            assert not d._passes and all_ > work and (k == 0 or all_ == work * B)
            missing[:, p] = False


@pytest.mark.parametrize("own", [False, True])
def test_many_samples(own):
    """More rows and targets than there are blocks for them."""
    pc = gated(lambda: halves(6, 16, 30), 4, 4)
    dfa, gates = random_automaton(30, 14, 12, 5, dead = 0.1), gates_of(pc, 120 if own else 1, 1)
    ref = Reference(pc, dfa, 6, gates)
    with opened(jc.compile(dfa, pc), precision = "fp32", sum_external_params = gates) as d:
        for q in questions(dfa, 6, 120, 5, 3, others = False):
            ask(d, ref, *q)
            assert not d._passes


@pytest.mark.parametrize("circuit", ["halves", "intervals"])
@pytest.mark.parametrize("states, classes", [(65, 3), (250, 4)])
def test_many_columns(circuit, states, classes):
    """Automata whose columns take several words of bits."""
    pc = gated(lambda: CIRCUITS[circuit](1), 4, 4)
    n, dfa, gates = pc.num_vars, random_automaton(30, states, classes, states, dead = 0.05), gates_of(pc, 5, 1)
    ref = Reference(pc, dfa, n, gates)
    with opened(jc.compile(dfa, pc), precision = "fp32", sum_external_params = gates) as d:
        for q in questions(dfa, n, 5, 8, states, others = False):
            ask(d, ref, *q)
            assert not d._passes


def test_sessions_of_their_own():
    """Each session its gates, one after another, and a batch that is not theirs is refused as by the passes."""
    pc = gated(lambda: halves(6, 16, 30), 4, 4)
    dfa = random_automaton(30, 9, 8, 3, dead = 0.1)
    cc = jc.compile(dfa, pc)
    several = [gates_of(pc, B, 10 + k) for k, B in enumerate([2, 2, 1])]
    refs, sessions = [Reference(pc, dfa, 6, g) for g in several], [opened(cc, precision = "fp32", sum_external_params = g) for g in several]
    asked = list(questions(dfa, 6, 2, 8, 6, others = False))
    for session, ref in zip(sessions, refs):
        with session as d:
            for q in asked:
                ask(d, ref, *q)
                assert not d._passes
    with opened(cc, precision = "fp32", sum_external_params = several[0]) as d:
        with pytest.raises(ValueError, match = "batch"):
            d.conditional(strings(dfa, 3, 6, 1), torch.ones(3, 6, dtype = torch.bool), targets = [0])
        ask(d, refs[0], *asked[0])


def test_parameters_that_change():
    """After ``reset`` a session's gates' norms are of the parameters as they are."""
    pc = gated(lambda: regions_test.around(7, 16, 30), 4, 4)
    dfa, gates = random_automaton(30, 9, 8, 3, dead = 0.1), gates_of(pc, 2, 1)
    cc, asked = jc.compile(dfa, pc), list(questions(dfa, 7, 2, 5, 6, others = False))
    with opened(cc, precision = "fp32", sum_external_params = gates) as d:
        for k in range(2):
            ref = Reference(pc, dfa, 7, gates)
            for q in asked:
                ask(d, ref, *q)
                assert not d._passes
            with torch.no_grad():
                pc.params[torch.rand(pc.params.shape, device = DEV) < 0.5] *= 3.0
            d.reset()

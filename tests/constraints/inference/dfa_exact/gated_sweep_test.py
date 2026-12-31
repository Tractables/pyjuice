"""
A gated HMM's questions by sweeps under a session's gates (``queries/prefix.py``, ``kernels/c/sweep.cuh``): against exact float64 sums and the passes
over the layers, gates of any size for some or all of the sums, every sample's own or all samples', far apart, or shut.
"""

import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.queries import prefix
from pyjuice.parameterizations import BlockScale

from .conftest import opened
from .chain_test import DEV, INF
from .prefix_test import Plain, random_automaton, strings
from .sweep_test import Truth, ask, questions

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU"), pytest.mark.usefixtures("gated_by")]


def gated(sizes, V, node, child, block, levels = lambda t: True, tie = False, **options):
    """A chain whose sums ``levels`` says are gated, one gate for ``node`` nodes and ``child`` children."""
    return Plain(sizes, V, block = block, gate = lambda t: BlockScale(block_size = node if t else None, ch_block_size = child, tie_external = tie) if levels(t) else None, **options)


def gates_of(chain, B, seed, spread = 2.0, shut = 0.0, some = lambda t: True):
    """Log gates for a chain's gated sums (``some``: which are given any), a share ``shut`` of them shut: ``{node group: [B, node gates, child gates]}``, copies whose
    gates are tied the same."""
    g, made, out = torch.Generator(device = DEV).manual_seed(seed), {}, {}
    for t, ns in enumerate(chain.sums):
        if getattr(ns, "parameterization", None) is not None and some(t):
            owner = ns.parameterization.storage_owner(ns)
            if owner not in made:
                v = spread * torch.randn(B, *ns.parameterization.tensor_shapes(ns, 1)[0][1:], device = DEV, generator = g)
                v[torch.rand(v.shape, device = DEV, generator = g) < shut] = -INF
                made[owner] = v
            out[ns] = made[owner]
    return out


GATED = {
    "blocks": lambda s: gated([64] * 6, 30, 16, 16, 16, seed = s),
    "one variable": lambda s: gated([32], 30, None, 8, 8, seed = s),
    "every child": lambda s: gated([64, 32, 48, 64], 30, 8, 1, 8, tied = False, seed = s),
    "every node": lambda s: gated([32] * 5, 30, 1, 8, 8, seed = s),
    "two by two": lambda s: gated([48, 16, 32, 48], 30, 2, 2, 8, tied = False, seed = s),
    "some sums": lambda s: gated([64] * 6, 30, 8, 16, 16, levels = lambda t: t % 2 == 1, tied = False, seed = s),
    "a team's": lambda s: gated([256] * 5, 30, 64, 64, 64, seed = s),
    "a team's own": lambda s: gated([256, 192, 264, 256, 100], 30, 4, 4, 4, tied = False, seed = s),
    "a team's, every child": lambda s: gated([128, 256, 128, 96], 30, 32, 1, 32, tied = False, seed = s),
    "of large blocks": lambda s: gated([256] * 4, 30, 256, 32, 256, seed = s),
    "tied gates": lambda s: gated([96] * 6, 30, 32, 32, 32, tie = True, seed = s),
    "blocks of blocks": lambda s: gated([96, 128, 96, 64], 30, 16, 16, 32, tied = False, seed = s, edges = lambda t, a, b: torch.tensor(
        [[[0, 0, 0], [0, 1, 2]], [[0, 0, 1, 2, 2], [0, 3, 1, 2, 0]], [[0, 1, 1, 2, 3], [2, 0, 1, 1, 2]], [[0, 1, 2, 2], [1, 0, 0, 1]]][t])),
}


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("circuit", list(GATED))
def test_random_questions(circuit, seed, monkeypatch):
    """Sessions of questions of every kind, under gates of their samples' own (even seeds) or of all."""
    monkeypatch.setattr(prefix, "SCORE_MOST", -1 if seed == 3 else 1 << 60)
    chain = GATED[circuit](seed)
    states, classes = [5, 12, 30, 20][seed], [4, 9, 16, 30][seed]
    dfa, B = random_automaton(chain.V, states, classes, [17, 11, 12, 13][seed], dead = [0.3, 0.1, 0.4, 0.2][seed], initial = [0, 3, 0, 5][seed]), [1, 4, 7, 3][seed]
    own = seed % 2 == 0
    gates = gates_of(chain, B if own else 1, seed, spread = [1.0, 3.0, 2.0, 8.0][seed], shut = [0.0, 0.1, 0.0, 0.2][seed])
    truth, g = Truth(chain, dfa, gates), torch.Generator().manual_seed(seed)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = gates) as d:
        for q, (x, missing, targets) in enumerate(questions(dfa, chain.n, B, 14, seed + 10, others = not own)):
            few = torch.randint(-1, chain.V + 3, [(11,), (x.size(0), 5), (x.size(0), chain.n, 37)][q % 3], generator = g)
            ask(d, truth, x, missing, targets, few = few)
            assert not d._passes


@pytest.mark.parametrize("sizes, block, node, child", [([64] * 5, 16, 16, 16), ([64] * 5, 8, 2, 1), ([256] * 4, 32, 32, 32), ([256] * 4, 32, 32, 1), ([128] * 4, 16, 4, 8)])
@pytest.mark.parametrize("apart", [40.0, 90.0, 150.0, 1000.0])
def test_gates_far_apart(sizes, block, node, child, apart):
    """Gates of one node that lie up to ``apart`` nats from each other, so that what the least of them lets through is no number in fp32 beside what the others do: it is there,
    and all there is where the evidence leaves nothing else -- the first latents of every block of 32 alone have the token that comes in the middle or at the end."""
    chain = gated(sizes, 10, node, child, block, tied = False, seed = 4, perturbation = 1.0)
    B, n = 5, chain.n
    with torch.no_grad():
        for t, leaf in enumerate(chain.leaves):
            layer = next(layer for layer in chain.pc.input_layer_group if leaf in layer.nodes)
            p = layer.params[slice(*leaf._param_range)].view(-1, chain.V)
            p[torch.arange(p.size(0), device = DEV) % 32 >= 4, 9] = 0.0
    gates, g = gates_of(chain, B, 1, spread = 1.0), torch.Generator(device = DEV).manual_seed(2)
    for t, ns in enumerate(chain.sums):                                  # (.. and what leads to these is what is least open)
        v, size = gates[ns], ns.parameterization.gate_sizes(ns)[1]
        v -= apart * torch.rand(v.shape, device = DEV, generator = g)
        v[:, :, (torch.arange(v.size(2), device = DEV) * size) % 32 < 4] -= apart
    dfa = random_automaton(chain.V, 6, 5, 2, dead = 0.1)
    truth, x = Truth(chain, dfa, gates), torch.randint(0, 9, (B, n), generator = torch.Generator().manual_seed(0))
    x[0, -1] = x[1, n // 2] = x[2, 0] = x[3, 1] = 9
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = gates) as d:
        for order in (range(n), reversed(range(n)), torch.randperm(n, generator = torch.Generator().manual_seed(1)).tolist()):
            missing = torch.ones(B, n, dtype = torch.bool)
            for p in order:
                ask(d, truth, x, missing, missing.clone())
                assert not d._passes
                missing[:, p] = False
            ask(d, truth, x, missing, None)


@pytest.mark.parametrize("H, apart", [(256, 60.0), (256, 400.0), (512, 400.0)])
def test_gates_of_all_but_some_nodes_far_apart(H, apart):
    """Every string goes by latents that lie apart so, and those alone, none of the first 64: whose parameters are none in fp32 under their gates, beside others that are as they were."""
    n, V, B = 5, 12, 2
    chain = gated([H] * n, V, 64, 64, 64, tied = False, seed = 2, perturbation = 1.0)
    late, at = torch.arange(H, device = DEV) >= 64, torch.arange(n)[None].expand(B, -1)
    with torch.no_grad():
        for leaf in chain.leaves:
            layer = next(layer for layer in chain.pc.input_layer_group if leaf in layer.nodes)
            p = layer.params[slice(*leaf._param_range)].view(-1, V)
            p[late, 6:], p[~late, :6] = 0.0, 0.0
    gates = gates_of(chain, B, 3, spread = 1.0)
    for v in gates.values():
        v[:, 1:, 1:] -= apart
    delta = torch.full((3, V), 2, dtype = torch.long)
    delta[0, :6], delta[1, :6] = torch.tensor([0, 1, 0, 1, 1, 0]), torch.tensor([1, 0, 1, 1, 0, 1])
    dfa = jc.DFA(V, torch.arange(V), delta, 0, [0, 1])
    truth, x, missing = Truth(chain, dfa, gates), torch.randint(0, 6, (B, n), generator = torch.Generator().manual_seed(0)), at >= 0
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = gates) as d:
        for p in (n - 1, 0, 2, 3, 1):
            ask(d, truth, x, missing, missing)
            assert not d._passes
            missing = missing & (at != p)


@pytest.mark.parametrize("least", [1e-20, 1e-30, 1e-36])
@pytest.mark.parametrize("sizes, first", [([64, 64, 256, 256], 0), ([512, 512, 512], 256)])
def test_small_parameters_and_gates(sizes, first, least):
    """A parameter near the least number there is, times a gate that is not, is none: what goes by such ways alone is right all the same, whichever nodes (from ``first`` on) have them."""
    chain = gated(sizes, 10, 16, 16, 16, tied = False, seed = 4)
    with torch.no_grad():
        for ns in chain.sums[1:]:
            a, b = ns._param_range
            w = chain.pc.params[a:b].view(ns.num_node_blocks, -1, ns.ch_block_size, ns.block_size)                        # [node blocks, child blocks, children, nodes]
            w[first // 16:, 1:] *= least
            w[max(first // 16, 1):, 0] = 0.0                             # (nodes that only have such ways)
    gates = gates_of(chain, 3, 5, spread = 12.0)
    for v in gates.values():
        v[:, 1:, 1:] -= 30.0
    dfa = random_automaton(chain.V, 8, 6, 3, dead = 0.1)
    truth = Truth(chain, dfa, gates)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = gates) as d:
        for x, missing, targets in questions(dfa, chain.n, 3, 16, 4, others = False):
            ask(d, truth, x, missing, targets)
            assert not d._passes


@pytest.mark.parametrize("precision", ["bf16", "tf32", "fp32"])
@pytest.mark.parametrize("batch", [1, 6])
def test_as_the_passes(precision, batch, monkeypatch):
    """What the passes over the layers say under the same gates, whichever answers."""
    chain = gated([256] * 5, 200, 32, 32, 32, seed = 2)
    dfa, gates = random_automaton(chain.V, 20, 12, 3), gates_of(chain, batch, 3)
    cc = jc.compile(dfa, chain.pc)
    asked = list(questions(dfa, chain.n, 6, 16, 5, others = batch == 1))
    out = []
    for on in (True, False):
        monkeypatch.setattr(prefix, "ENABLED", on)
        cc.backend._prefixes = None
        with opened(cc, precision = precision, sum_external_params = gates) as d:
            out.append([d.marginal(x, m) if t is None else d.conditional(x, m, targets = t, return_log_marginal = True) for x, m, t in asked])
            assert d._passes != on
    for a, b in zip(*out):
        for u, v in zip(*[(w,) if torch.is_tensor(w) else w for w in (a, b)]):
            assert torch.equal(torch.isfinite(u), torch.isfinite(v))
            on = torch.isfinite(u)
            assert float((u[on] - v[on]).abs().max()) < (1e-4 if precision == "fp32" else 6e-3)


@pytest.mark.parametrize("sizes, block, node", [([64] * 4, 16, 16), ([32] * 4, 8, 2), ([128, 256, 128], 32, 32)])
def test_nodes_without_an_open_gate(sizes, block, node):
    """Nodes all of whose gates are shut are nobody's: of every sum some, others for every sample, and of one sample all."""
    chain = gated(sizes, 12, node, block, block, tied = False, seed = 6)
    gates = gates_of(chain, 4, 3)
    for t, (ns, v) in enumerate(gates.items()):
        if v.size(1) > 1:
            for b in range(3):
                v[b, (b + t) % v.size(1)] = -INF
    gates[chain.sums[2]][3] = -INF
    dfa = random_automaton(chain.V, 8, 6, 3, dead = 0.1)
    truth = Truth(chain, dfa, gates)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = gates) as d:
        for x, missing, targets in questions(dfa, chain.n, 4, 10, 4, others = False):
            ask(d, truth, x, missing, targets)
            assert not d._passes


def test_some_sums_given_gates():
    """Gated sums that a session gives no gates are as they are, their parameters added up to 1 or not; and so are all of a session that gives none, whose prefixes go by the walks."""
    chain = gated([64] * 6, 30, 16, 16, 16, tied = False, seed = 1)
    with torch.no_grad():
        chain.pc.params *= 0.5 + torch.rand(chain.pc.params.shape, device = DEV, generator = torch.Generator(device = DEV).manual_seed(0))
    dfa = random_automaton(chain.V, 9, 8, 3, dead = 0.1)
    cc, x = jc.compile(dfa, chain.pc), strings(dfa, 3, chain.n, 2)
    for some in (lambda t: t in (1, 4), lambda t: t == 0, None):
        gates = None if some is None else gates_of(chain, 3, 2, some = some)
        truth = Truth(chain, dfa, gates)
        with opened(cc, precision = "fp32", **({} if gates is None else dict(sum_external_params = gates))) as d:
            for q, m, t in questions(dfa, chain.n, 3, 8, 6, others = False):
                ask(d, truth, q, m, t)
                assert not d._passes
            for p in range(chain.n):
                missing = (torch.arange(chain.n) >= p).expand(3, -1)
                ask(d, truth, x, missing, (torch.arange(chain.n) == p).expand(3, -1))
                assert not d._passes


def test_sessions_of_their_own():
    """Each session its gates, at once and one after another, and a batch that is not theirs is refused as by the passes."""
    chain = gated([64] * 5, 30, 16, 16, 16, seed = 3)
    dfa = random_automaton(chain.V, 9, 8, 3, dead = 0.1)
    cc = jc.compile(dfa, chain.pc)
    several = [gates_of(chain, B, 10 + k) for k, B in enumerate([2, 2, 1])]
    truths, sessions = [Truth(chain, dfa, g) for g in several], [opened(cc, precision = "fp32", sum_external_params = g) for g in several]
    asked = list(questions(dfa, chain.n, 2, 8, 6, others = False))
    for session, truth in zip(sessions, truths):
        with session as d:
            for q in asked:
                ask(d, truth, *q)
                assert not d._passes
    with opened(cc, precision = "fp32", sum_external_params = several[0]) as d:
        with pytest.raises(ValueError, match = "batch"):
            d.conditional(strings(dfa, 3, chain.n, 1), torch.ones(3, chain.n, dtype = torch.bool), targets = [0])
        ask(d, truths[0], *asked[0])


def test_parameters_that_change():
    """After ``reset`` a session's gates' norms are of the parameters as they are."""
    chain = gated([64] * 4, 30, 16, 16, 16, tied = False, seed = 3)
    dfa, gates = random_automaton(chain.V, 9, 8, 3, dead = 0.1), gates_of(chain, 2, 1)
    cc, asked = jc.compile(dfa, chain.pc), list(questions(dfa, chain.n, 2, 5, 6, others = False))
    with opened(cc, precision = "fp32", sum_external_params = gates) as d:
        for k in range(2):
            truth = Truth(chain, dfa, gates)
            for q in asked:
                ask(d, truth, *q)
                assert not d._passes
            with torch.no_grad():
                chain.pc.params[torch.rand(chain.pc.params.shape, device = DEV) < 0.5] *= 3.0
            d.reset()

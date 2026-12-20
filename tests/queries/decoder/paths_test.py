"""
A decoder session's conditionals by the path kernels (`pyjuice.queries.decoder.paths`, `lowrank_path.cu`) against the queries:
chains whose sums are plain or of every low-rank form the kernels take, with the input nodes right under the latents or an
emission sum between (a small one or a wide one), the root over the first variable's latent or the last's -- decoding from
the root down then computes insides upwards. Sequences: variable by variable from either end, a prompt at once, evidence
that jumps, goes and comes back. Besides: other structures, whichever way each call is answered; parameters of probability
0, impossible evidence, sums of any number of children, evidence far below float32's range; how much a step computes; what
the kernels leave to the layers' passes; draws against the exact distribution; a loop recorded in a CUDA graph.
"""

import itertools
import math
import random

import numpy as np
import pytest
import torch

import pyjuice as juice
import pyjuice.nodes.distributions as dists
from pyjuice.nodes import inputs, multiply, summate
from pyjuice.parameterizations import BlockScale, LowRank, LowRankTerm
from pyjuice.queries.decoder import paths
from pyjuice.queries.decoder import session as S


def _kernels():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() >= (9, 0)


pytestmark = pytest.mark.skipif(not _kernels(), reason = "needs a GPU with dependent launches")

DEV = torch.device("cuda:0")

FORMS = {
    "plain": None,
    "lowrank": lambda n: LowRank(rank = 8),
    "prior": lambda n: LowRank(rank = 4, child_log_prior = True),
    "terms": lambda n: LowRank(terms = (LowRankTerm(4, child_columns = [min(j, 8) for j in range(n)]), LowRankTerm(32)),
                               child_log_prior = True),
    "rank_100": lambda n: LowRank(terms = (LowRankTerm(60), LowRankTerm(40))),         # (one step a launch)
}
_MADE = {}


def _chain(form, V, H, E, C, up = False, precision = "fp32", block = 16, leaf = None, tied = False):
    """``(pc, the external nodes)``: latents of `H` states over `V` variables, each variable's emission sum over `E` input nodes
    (0: the latent's own input nodes), the root over the first variable's latent or (`up`) the last's."""
    key = (form, V, H, E, C, up, precision, block, tied)
    if leaf is None and key in _MADE:
        return _MADE[key]
    torch.manual_seed(1)
    make = FORMS[form] if isinstance(form, str) else form
    ext = (lambda n: {}) if make is None else (lambda n: dict(parameterization = make(n)))
    dist = leaf or (lambda: dists.Categorical(num_cats = C))
    nodes, below, first = [], None, {}
    with juice.set_block_size(block):
        order = list(range(V)) if up else list(range(V - 1, -1, -1))
        for t in order:
            if E:
                under = multiply(inputs(t, num_node_blocks = E // block, dist = dist()))
                emit = first["emit"].duplicate(under, tie_params = True) if tied and "emit" in first else \
                    summate(under, num_node_blocks = H // block, **ext(E))
                first.setdefault("emit", emit)
                nodes.append(emit)
            else:
                emit = inputs(t, num_node_blocks = H // block, dist = dist())
            here = multiply(emit) if below is None else multiply(emit, below)
            if t != order[-1]:
                below = summate(here, num_node_blocks = H // block, **ext(H))
                nodes.append(below)
        root = summate(here, num_node_blocks = 1, block_size = 1)
    root.init_parameters(perturbation = 2.0)
    made = juice.compile(root, verbose = False, precision = precision).to(DEV), nodes if make is not None else []
    if leaf is None:
        _MADE[key] = made
    return made


def _draw(ns, batch, gen, scale = 1.0):
    return tuple(scale * torch.randn(shape, device = DEV, generator = gen)
                 for shape in ns.parameterization.tensor_shapes(ns, batch))


def _params(nodes, batch, seed = 5, scale = 1.0):
    gen = torch.Generator(device = DEV).manual_seed(seed)
    return dict(sum_external_params = {ns: _draw(ns, batch, gen, scale) for ns in nodes}) if nodes else {}


def _served(monkeypatch):
    """Counts the conditionals asked of the path kernels, and those they answered."""
    count, real = {"asked": 0, "served": 0}, paths.Paths.conditional

    def conditional(self, *args, **kwargs):
        out = real(self, *args, **kwargs)
        count["asked"] += 1
        count["served"] += out is not None
        return out
    monkeypatch.setattr(paths.Paths, "conditional", conditional)
    return count


def _orders(V, up, rng):
    """``[(the variables observed, the target)]``: sequences of calls, the first one variable by variable from the root down."""
    down = list(range(V - 1, -1, -1)) if up else list(range(V))
    return {
        "in_order": [(down[:k], down[k]) for k in range(V)],
        "from_the_other_end": [(down[:k:-1], down[k]) for k in range(V - 1, -1, -1)],
        "a_prompt_at_once": [(down[:V - 2], down[V - 2]), (down[:V - 1], down[V - 1])],
        "jumps": [(sorted(rng.choice(V, size = int(rng.integers(0, V)), replace = False).tolist()), None) for _ in range(14)],
        "back_and_forth": [(down[:k], down[k]) for k in (3, 3, 1, 4, 0, 4, 2)],
    }


@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize("H, E, C", [(16, 0, 5), (64, 0, 130), (32, 32, 7), (64, 256, 64), (16, 1024, 9)])
@pytest.mark.parametrize("up", [False, True])
def test_conditionals_answer_as_the_queries(form, H, E, C, up, monkeypatch):
    """Every order of evidence, at one sample and several, each sample its own parameters: the queries' conditionals, all by the
    path kernels."""
    V = 6
    pc, nodes = _chain(form, V, H, E, C, up)
    count = _served(monkeypatch)
    rng = np.random.default_rng(3)
    for batch in (1, 9):
        given = _params(nodes, batch)
        x = torch.randint(0, C, (batch, V), device = DEV)
        for name, steps in _orders(V, up, rng).items():
            got = []
            with juice.decoder(pc, **given) as decoder:
                for seen, t in steps:
                    t = t if t is not None else next(v for v in range(V) if v not in seen)
                    miss = torch.ones(batch, V, dtype = torch.bool, device = DEV)
                    miss[:, seen] = False
                    got.append((miss, t, decoder.conditional(x, missing_mask = miss, target_vars = [t])))
            for k, (miss, t, g) in enumerate(got):
                want = juice.queries.conditional(pc, data = x, missing_mask = miss, target_vars = [t], **given)
                assert g.shape == want.shape
                assert torch.allclose(g, want, atol = 3e-6, rtol = 0.0), (name, batch, k, float((g - want).abs().max()))
    assert count["served"] == count["asked"] > 0


@pytest.mark.parametrize("form", ["lowrank", "prior", "terms"])
def test_the_default_precision_reads_the_factors_whole(form):
    """At the circuit's default precision the layers round the factors (their answers move by ~1e-5); the path kernels do not:
    they answer as the queries of the circuit compiled at fp32."""
    V, batch, C = 5, 8, 7
    pc, nodes = _chain(form, V, 32, 64, C, precision = "auto")
    twin, twins = _chain(form, V, 32, 64, C, precision = "fp32")
    given = _params(nodes, batch)
    same = dict(sum_external_params = {b: given["sum_external_params"][a] for a, b in zip(nodes, twins)})
    x = torch.randint(0, C, (batch, V), device = DEV)
    with juice.decoder(pc, **given) as decoder:
        got = []
        for t in range(V):
            miss = torch.ones(batch, V, dtype = torch.bool, device = DEV)
            miss[:, :t] = False
            got.append((miss, decoder.conditional(x, missing_mask = miss, target_vars = [t])))
    for t, (miss, g) in enumerate(got):
        want = juice.queries.conditional(twin, data = x, missing_mask = miss, target_vars = [t], **same)
        assert torch.allclose(g, want, atol = 1e-6, rtol = 0.0), (t, float((g - want).abs().max()))


@pytest.mark.parametrize("up", [False, True])
@pytest.mark.parametrize("E", [0, 128])
def test_a_step_computes_what_it_changes(up, E):
    """Decoding variable by variable over a long chain, each call's parameters given with it: past the first steps every call
    is one run of the kernels, of the sums between the variable just observed and the target, wherever it is in the chain."""
    V = 20
    pc, nodes = _chain("prior", V, 32, E, 5, up)
    batch, gen = 3, torch.Generator(device = DEV).manual_seed(5)
    x = torch.randint(0, 5, (batch, V), device = DEV)
    down = list(range(V - 1, -1, -1)) if up else list(range(V))
    with juice.decoder(pc, sum_external_params = {ns: _draw(ns, batch, gen) for ns in nodes}) as decoder:
        for k, t in enumerate(down):
            miss = torch.ones(batch, V, dtype = torch.bool, device = DEV)
            miss[:, down[:k]] = False
            before = set(decoder._paths.plans) if decoder._paths is not None else set()
            decoder.conditional(x, missing_mask = miss, target_vars = [t])
            made = [plan for key, plan in decoder._paths.plans.items() if key not in before]
            assert len(made) == 1
            assert len(made[0]) == 1 and len(made[0][0].beside) <= 2, (k, len(made[0]), len(made[0][0].beside))


def test_a_prompt_takes_the_steps_it_needs():
    """A chain observed up to its last variable at once: two sums a variable, packed as many a run as the kernels hold."""
    V = 30
    pc, _ = _chain("plain", V, 64, 0, 5)
    x = torch.randint(0, 5, (2, V), device = DEV)
    miss = torch.zeros(2, V, dtype = torch.bool, device = DEV)
    miss[:, V - 1] = True
    with juice.decoder(pc) as decoder:
        got = decoder.conditional(x, missing_mask = miss, target_vars = [V - 1])
        (plan,) = decoder._paths.plans.values()
        assert sum(len(run.beside) for run in plan) == V and len(plan) == math.ceil(V / 4)
    want = juice.queries.conditional(pc, data = x, missing_mask = miss, target_vars = [V - 1])
    assert torch.allclose(got, want, atol = 3e-6, rtol = 0.0)


@pytest.mark.parametrize("structure", ["hmm", "hmm_untied", "hclt", "pd", "rat_spn", "logistic"])
def test_other_structures(structure, monkeypatch):
    """Structures whose calls the kernels take in part or not at all -- several products over a variable, wide products, another
    input distribution: the queries' answers whichever way each is answered, several targets a call too."""
    torch.manual_seed(0)
    random.seed(0)
    C, cat = 6, dists.Categorical(num_cats = 6)
    ns, V = {
        "hmm": lambda: (juice.structures.HMM(seq_length = 7, num_latents = 32, num_emits = C), 7),
        "hmm_untied": lambda: (juice.structures.GeneralizedHMM(seq_length = 7, num_latents = 8, homogeneous = False, input_dist = cat), 7),
        "hclt": lambda: (juice.structures.HCLT(torch.randint(0, C, (300, 10)).float(), num_latents = 16, input_dist = cat), 10),
        "pd": lambda: (juice.structures.PD(data_shape = (3, 3), num_latents = 4, split_intervals = 1, input_dist = cat), 9),
        "rat_spn": lambda: (juice.structures.RAT_SPN(num_vars = 8, num_latents = 8, depth = 2, num_repetitions = 2, input_dist = cat), 8),
        "logistic": lambda: (juice.structures.HCLT(torch.randint(0, C, (300, 6)).float(), num_latents = 16, input_dist =
                                                   dists.DiscreteLogistic(val_range = (-1.0, 1.0), num_cats = C)), 6),
    }[structure]()
    if structure != "hmm":
        ns.init_parameters(perturbation = 2.0)
    pc = juice.compile(ns, verbose = False, precision = "fp32").to(DEV)
    count, rng = _served(monkeypatch), np.random.default_rng(2)
    x, got = torch.randint(0, C, (5, V), device = DEV), []
    with juice.decoder(pc) as decoder:
        for _ in range(30):
            miss = torch.from_numpy(np.broadcast_to(rng.random(V) < 0.6, (5, V)).copy()).to(DEV)
            if rng.random() < 0.3:
                miss[int(rng.integers(5)), int(rng.integers(V))] ^= True
            targets = rng.choice(V, size = int(rng.choice([1, 1, 1, 3])), replace = False).tolist()
            if rng.random() < 0.7:
                miss[:, targets] = True
            got.append((miss, targets, decoder.conditional(x, missing_mask = miss, target_vars = targets)))
    for k, (miss, targets, g) in enumerate(got):
        want = juice.queries.conditional(pc, data = x, missing_mask = miss, target_vars = targets)
        assert torch.allclose(g, want, atol = 5e-6, rtol = 0.0), (k, targets, float((g - want).abs().max()))
    assert (count["served"] > 0) == (structure in ("hmm", "hmm_untied", "hclt")), count


@pytest.mark.parametrize("E", [0, 32, 128])
@pytest.mark.parametrize("up", [False, True])
def test_products_of_other_pairings(E, up, monkeypatch):
    """Products that pair the latent's block 0 with the emission's block 1 and so on, or all its blocks with the one block an
    emission has: what stands beside a path is read through the pairing, and a path that would go through such a group is
    left to the layers."""
    V, C = 6, 5
    torch.manual_seed(1)
    cat = lambda: dists.Categorical(num_cats = C)
    with juice.set_block_size(16):
        below, order = None, list(range(V)) if up else list(range(V - 1, -1, -1))
        for t in order:
            blocks = 1 if t == 3 else 2                          # (variable 3: one block of 16 nodes; 1 and 4: the two swapped)
            emit = inputs(t, num_node_blocks = blocks, dist = cat()) if E == 0 else \
                summate(multiply(inputs(t, num_node_blocks = E // 16, dist = cat())), num_node_blocks = blocks)
            pairs = {3: [[0, 0], [0, 1]], 1: [[1, 0], [0, 1]], 4: [[1, 0], [0, 1]]}.get(t, [[0, 0], [1, 1]])
            pairs = torch.tensor(pairs)
            here = multiply(emit, edge_ids = pairs[:, :1]) if below is None else multiply(emit, below, edge_ids = pairs)
            if t != order[-1]:
                below = summate(here, num_node_blocks = 2)
        root = summate(here, num_node_blocks = 1, block_size = 1)
    root.init_parameters(perturbation = 2.0)
    pc = juice.compile(root, verbose = False, precision = "fp32").to(DEV)
    count = _served(monkeypatch)
    x, got = torch.randint(0, C, (4, V), device = DEV), []
    for steps in _orders(V, up, np.random.default_rng(6)).values():
        with juice.decoder(pc) as decoder:
            for seen, t in steps:
                t = t if t is not None else next(v for v in range(V) if v not in seen)
                miss = torch.ones(4, V, dtype = torch.bool, device = DEV)
                miss[:, seen] = False
                before = count["served"]
                got.append((miss, t, decoder.conditional(x, missing_mask = miss, target_vars = [t])))
                assert (count["served"] > before) == (t not in (1, 3, 4))
    for miss, t, g in got:
        want = juice.queries.conditional(pc, data = x, missing_mask = miss, target_vars = [t])
        assert torch.allclose(g, want, atol = 3e-6, rtol = 0.0), (t, float((g - want).abs().max()))


# ----------------------------------------------------------------------------------- numbers

@pytest.mark.parametrize("E", [0, 128])
@pytest.mark.parametrize("up", [False, True])
def test_probabilities_of_zero(E, up):
    """Transitions, emissions and Categoricals with zeros -- some nodes certain of one category --, priors of -inf: the
    queries' answers; and where a sample's evidence is impossible, zeros."""
    V, H, C, batch = 5, 32, 6, 12
    pc, nodes = _chain("prior", V, H, E, C, up)
    pc, gen = _with_zeros(pc, nodes, C), torch.Generator(device = DEV).manual_seed(8)
    given = {ns: _draw(ns, batch, gen) for ns in nodes}
    for ns, ts in given.items():
        ts[2][torch.rand(ts[2].shape, device = DEV, generator = gen) < 0.3] = -float("inf")
    x = torch.randint(0, C, (batch, V), device = DEV, generator = gen)
    down, got, lls = list(range(V - 1, -1, -1)) if up else list(range(V)), [], []
    with juice.decoder(pc, sum_external_params = given) as decoder:
        for k, t in enumerate(down):
            miss = torch.ones(batch, V, dtype = torch.bool, device = DEV)
            miss[:, down[:k]] = False
            got.append((miss, t, decoder.conditional(x, missing_mask = miss, target_vars = [t])[:, 0]))
    dead = 0
    for miss, t, g in got:
        want = juice.queries.conditional(pc, data = x, missing_mask = miss, target_vars = [t], sum_external_params = given)[:, 0]
        ll = juice.queries.marginal(pc, data = x, missing_mask = miss, sum_external_params = given)[:, 0]
        alive = torch.isfinite(ll)
        dead += int((~alive).sum())
        assert torch.allclose(g[alive], want[alive], atol = 3e-6, rtol = 0.0), (t, float((g - want)[alive].abs().max()))
        assert bool((g[~alive] == 0).all())
    assert 0 < dead < len(got) * batch


def _with_zeros(pc, nodes, C):
    """A circuit of `_chain`'s with about half its parameters 0, normalized, and its input nodes of one or two categories."""
    torch.manual_seed(4)
    with torch.no_grad():
        for ns in [*nodes, *(n for n in pc.root_ns if n.is_sum() and n not in nodes)]:
            if ns.is_tied():
                continue
            a, b = ns._param_range
            keep = torch.rand(b - a, device = DEV) < 0.5
            pc.params[a:b] = pc.params[a:b] * keep + 1e-30
        pc._normalize_parameters(pc.params)
        pc.params[pc.params < 1e-20] = 0.0
        leaf = pc.input_layer_group[0].params.view(-1, C)
        at = torch.arange(leaf.size(0), device = DEV)
        leaf[:] = torch.eye(C, device = DEV)[at % (C - 1)]       # (no node emits the last category)
        leaf[::4] = leaf[::4] * 0.5 + 0.5 * torch.eye(C, device = DEV)[(at[::4] // 4) % (C - 1)]
    _MADE.clear()                                                # (the cached circuit is another now)
    return pc


@pytest.mark.parametrize("H, E", [(5, 0), (3, 7), (1, 2), (6, 66), (64, 1021), (7, 64)])
@pytest.mark.parametrize("up", [False, True])
def test_sums_of_any_number_of_children(H, E, up, monkeypatch):
    """Plain sums whose nodes and children are no multiples of the kernels' tiles."""
    V, C = 5, 4
    pc, _ = _chain("plain", V, H, E, C, up, block = 1)
    count = _served(monkeypatch)
    x = torch.randint(0, C, (3, V), device = DEV)
    for seen, t in _orders(V, up, np.random.default_rng(1))["in_order"] + [([0, 4], 2), ([1, 2, 3], 0)]:
        miss = torch.ones(3, V, dtype = torch.bool, device = DEV)
        miss[:, seen] = False
        with juice.decoder(pc) as decoder:
            got = decoder.conditional(x, missing_mask = miss, target_vars = [t])
        want = juice.queries.conditional(pc, data = x, missing_mask = miss, target_vars = [t])
        assert torch.allclose(got, want, atol = 3e-6, rtol = 0.0), (seen, t, float((got - want).abs().max()))
    assert count["served"] == count["asked"] == 7


def _effective(pc, ns, ts):
    """The sum's parameters of every sample, from the definition, in float64: ``[B, nodes, children]``."""
    d, e, k = ns.parameterization, 0.0, 0
    for term in d.terms or (LowRankTerm(d.rank),):
        B = ts[k + 1].double()
        e = e + ts[k].double() @ (B if term.child_columns is None else B[:, :, list(term.child_columns)])
        k += 2
    if d.child_log_prior:
        e = e + ts[k].double()[:, None]
    return torch.softmax(pc.get_node_params(ns.get_source_ns(), as_matrix = True).double().log()[None] + e, -1)


@pytest.mark.parametrize("up", [False, True])
def test_evidence_far_below_the_range_of_a_float(up):
    """A chain of 200 variables over 1,000 categories, all but the last to be decoded observed: log p ~ -1,400, the factors'
    exponents tens of nats wide. Against the messages in float64: to 1e-5 of each probability, at once and variable by
    variable -- what the kernels store is of no such magnitude."""
    V, C = 200, 1000
    pc, nodes = _chain("lowrank", V, 16, 0, C, up)
    given = _params(nodes, 4, scale = 3.0)["sum_external_params"]
    x = torch.randint(0, C, (4, V), device = DEV)
    down = list(range(V - 1, -1, -1)) if up else list(range(V))
    miss = torch.zeros(4, V, dtype = torch.bool, device = DEV)
    miss[:, down[-1]] = True
    leaf, cat = pc.input_layer_group[0], {}
    for ns in leaf.nodes:
        a = ns._output_ind_range[0] - leaf._output_ind_range[0]
        cat[ns.scope.to_list()[0]] = leaf.params[leaf.s_pids[a:a + 16].long()[:, None] + torch.arange(C, device = DEV)].double()
    into = {max(ns.scope.to_list()) if up else min(ns.scope.to_list()): _effective(pc, ns, given[ns]) for ns in nodes}
    w, log_p = pc.get_node_params(pc.root_ns, as_matrix = True).double()[0].expand(4, -1), 0.0
    for k, v in enumerate(down):                                 # (the latents' weights after v's value, normalized)
        if k > 0:
            w = torch.einsum("bi,bij->bj", w, into[v])
        want = w @ cat[v]
        if k < V - 1:
            w = w * cat[v][:, x[:, v]].t()
            log_p = log_p + w.sum(-1).log()
            w = w / w.sum(-1, keepdim = True)
    assert float(log_p.max()) < -1000
    with juice.decoder(pc, sum_external_params = given) as decoder:
        got = [decoder.conditional(x, missing_mask = miss, target_vars = [down[-1]])]
        decoder.reset()
        for k in range(V):
            so_far = torch.ones_like(miss)
            so_far[:, down[:k]] = False
            last = decoder.conditional(x, missing_mask = so_far, target_vars = [down[k]], changed_vars = down[k - 1:k] if k else [])
        got.append(last)
    for g in got:
        assert torch.allclose(g[:, 0].double(), want, atol = 0.0, rtol = 2e-5), float(((g[:, 0] - want) / want).abs().max())


@pytest.mark.parametrize("form", ["lowrank", "prior", "terms"])
@pytest.mark.parametrize("E", [0, 32, 128])
@pytest.mark.parametrize("up", [False, True])
def test_parameters_changed_on_the_way(form, E, up, monkeypatch):
    """Calls that bring new parameters of some sums -- of one already observed, of one beside the path or on it, of several --
    with or without new evidence: the queries' answers under every sum's parameters of the moment."""
    V, C, batch = 6, 5, 5
    pc, nodes = _chain(form, V, 32, E, C, up)
    count, rng = _served(monkeypatch), np.random.default_rng(4)
    gen = torch.Generator(device = DEV).manual_seed(6)
    now, calls = {ns: _draw(ns, batch, gen) for ns in nodes}, []
    x, miss = torch.randint(0, C, (batch, V), device = DEV, generator = gen), torch.ones(batch, V, dtype = torch.bool, device = DEV)
    down = list(range(V - 1, -1, -1)) if up else list(range(V))
    with juice.decoder(pc, sum_external_params = dict(now)) as decoder:
        for k in range(40):
            if k % 3 == 0:                                       # (the first few observed, from the root down)
                miss = torch.ones_like(miss)
                miss[:, down[:int(rng.integers(1, V))]] = False
            new = {nodes[i]: _draw(nodes[i], batch, gen) for i in rng.choice(len(nodes), size = int(rng.integers(0, 3)), replace = False)}
            now.update(new)
            t = next(v for v in down if bool(miss[0, v]))
            got = decoder.conditional(x, missing_mask = miss, target_vars = [t], sum_external_params = new or None)
            calls.append((miss, t, dict(now), got))
    for k, (miss, t, params, got) in enumerate(calls):
        want = juice.queries.conditional(pc, data = x, missing_mask = miss, target_vars = [t], sum_external_params = params)
        assert torch.allclose(got, want, atol = 5e-6, rtol = 0.0), (k, t, float((got - want).abs().max()))
    assert count["served"] == count["asked"] == 40


# ----------------------------------------------------------------------------------- which calls

def _asks(pc, calls, monkeypatch, atol = 1e-5, options = None, **given):
    """Every call's answer the query's; how many the kernels took."""
    count, got = _served(monkeypatch), []
    with juice.decoder(pc, **(options or {}), **given) as decoder:
        for x, miss, targets in calls:
            got.append(decoder.conditional(x.clone(), missing_mask = miss, target_vars = targets))
    for (x, miss, targets), g in zip(calls, got):
        want = juice.queries.conditional(pc, data = x.clone(), missing_mask = miss, target_vars = targets, **given)
        assert torch.allclose(g, want, atol = atol, rtol = 0.0), (targets, float((g - want).abs().max()))
    monkeypatch.undo()
    return count["served"]


def test_what_is_left_to_the_layers(monkeypatch):
    """Calls the kernels do not serve get the layers' answers: without early stop, an observed target (a sample's only), soft
    evidence, wider sums, ranks that are no multiple of 4, half-precision factors, sums that do not add up to 1, another
    parameterization."""
    V, C, batch = 4, 5, 8
    x = torch.randint(0, C, (batch, V), device = DEV)
    miss = torch.ones(batch, V, dtype = torch.bool, device = DEV)
    miss[:, 0] = False
    one = miss.clone()
    one[3, 2] = False
    pc, _ = _chain("plain", V, 32, 0, C)
    assert _asks(pc, [(x, miss, [2]), (x, miss, [1, 3])], monkeypatch) == 3
    assert _asks(pc, [(x, miss, [2])], monkeypatch, options = dict(early_stop = False)) == 0
    assert _asks(pc, [(x, miss, [0]), (x, one, [2]), (x, miss, None), (x, miss, [2, 3, 2])], monkeypatch) == 0
    soft = torch.softmax(torch.randn(batch, V, C, device = DEV), -1)
    assert _asks(pc, [(soft, miss, [2])], monkeypatch) == 0
    monkeypatch.setattr(paths, "ENABLED", False)
    assert _asks(pc, [(x, miss, [2])], monkeypatch) == 0
    for H, E in ((128, 0), (32, 2048)):
        assert _asks(_chain("plain", V, H, E, C)[0], [(x, miss, [2])], monkeypatch) == 0
    for form, atol in ((lambda n: LowRank(rank = 3), 1e-5), (lambda n: LowRank(rank = 132), 1e-5),
                       (lambda n: LowRank(rank = 4, form = "sum_exp"), 1e-5), (lambda n: BlockScale(ch_block_size = 16), 1e-3)):
        pc, nodes = _chain(form, V, 32, 0, C, precision = "auto" if atol == 1e-3 else "fp32")
        assert _asks(pc, [(x, miss, [2])], monkeypatch, atol = atol, **_params(nodes, batch, scale = 0.5)) == 0
    pc, nodes = _chain("lowrank", V, 32, 0, C, precision = "auto")
    half = {ns: tuple(t.half() for t in ts) for ns, ts in _params(nodes, batch)["sum_external_params"].items()}
    assert _asks(pc, [(x, miss, [2])], monkeypatch, atol = 1e-3, sum_external_params = half) == 0
    pc, _ = _chain("plain", V, 16, 0, C)
    with torch.no_grad():
        pc.params.mul_(1.001)
    try:
        assert _asks(pc, [(x, miss, [2])], monkeypatch) == 0
    finally:
        _MADE.clear()


def test_the_circuit_goes_with_its_last_reference():
    """What is kept of a circuit's structure does not keep the circuit."""
    import gc
    import weakref
    pc, _ = _chain("plain", 3, 16, 0, 5, leaf = lambda: dists.Categorical(num_cats = 5))
    x = torch.zeros(2, 3, dtype = torch.long, device = DEV)
    with juice.decoder(pc) as decoder:
        decoder.conditional(x, missing_mask = torch.ones_like(x, dtype = torch.bool), target_vars = [1])
        assert decoder._paths is not None
    ref = weakref.ref(pc)
    del pc, decoder
    gc.collect()
    assert ref() is None


# ----------------------------------------------------------------------------------- draws

def _joint(pc, x, miss, given, C):
    """``{the missing variables' values: p}`` of one evidence, exactly."""
    free = torch.nonzero(miss).flatten().tolist()
    values = list(itertools.product(range(C), repeat = len(free)))
    full = x[None].repeat(len(values), 1)
    full[:, free] = torch.tensor(values, device = DEV)
    ll = juice.queries.marginal(pc, data = full, **{k: {ns: tuple(t[:1].expand(len(values), *t.shape[1:]).contiguous() for t in ts)
                                                        for ns, ts in v.items()} for k, v in given.items()})[:, 0].double()
    return full, torch.softmax(ll, 0)


@pytest.mark.parametrize("E, certain", [(0, False), (16, True), (128, True), (128, False)])
@pytest.mark.parametrize("whole", [False, True])
def test_draws_are_the_exact_distribution(E, certain, whole, monkeypatch):
    """400,000 draws given one evidence, the parameters the same for every sample: the frequencies of every outcome within 4.5
    standard errors of its probability -- one variable from its conditional, all the missing ones in turn --, the observed
    left alone. `certain`: an input node a category, where the kernels draw the node themselves."""
    V = 4
    C = E if certain else 4
    pc, nodes = _chain("prior", V, 16, E, C)
    if certain:
        pc.input_layer_group[0].params.data.view(-1, C).copy_(torch.eye(C, device = DEV).repeat(V, 1))
        _MADE.clear()
    monkeypatch.setattr(S, "_IN_TURN_SAMPLES", 1 << 20)
    count = _served(monkeypatch)
    batch, rounds = 4000, 100
    given = {k: {ns: tuple(t.expand(batch, *t.shape[1:]).contiguous() for t in ts) for ns, ts in v.items()}
             for k, v in _params(nodes, 1).items()}
    x = torch.randint(0, C, (1, V), device = DEV).repeat(batch, 1)
    miss = torch.zeros(batch, V, dtype = torch.bool, device = DEV)
    miss[:, [1, 2] if whole else [2]] = True
    random.seed(7)
    torch.manual_seed(7)
    seen = torch.zeros(C ** (2 if whole else 1), device = DEV)
    with juice.decoder(pc, **given) as decoder:
        for _ in range(rounds):
            if whole:
                s = decoder.sample(x, missing_mask = miss)
                at = s[:, 1] * C + s[:, 2]
            else:
                s, probs = decoder.sample(x, missing_mask = miss, target_vars = [2], return_conditional = True)
                at = s[:, 2]
            assert torch.equal(s[~miss], x[~miss]) and s.dtype == x.dtype
            seen += torch.bincount(at, minlength = seen.numel())
    assert count["served"] == count["asked"] == rounds * (2 if whole else 1)
    if whole and certain and E > 16:                             # (too many outcomes a pair: each variable's own)
        p1 = juice.queries.conditional(pc, data = x[:1], missing_mask = miss[:1], target_vars = [1, 2],
                                       **{k: {ns: tuple(t[:1] for t in ts) for ns, ts in v.items()} for k, v in given.items()})[0].double()
        pairs = [(seen.view(C, C).sum(1), p1[0]), (seen.view(C, C).sum(0), p1[1])]
    else:
        pairs = [(seen, _joint(pc, x[0], miss[0], given, C)[1])]
        if not whole:
            assert torch.allclose(probs[0, 0].double(), pairs[0][1], atol = 3e-6)
    n = batch * rounds
    for got, p in pairs:
        z = (got.double() - n * p) / (n * p * (1 - p)).clamp_min(1e-12).sqrt()
        likely = n * p > 20
        assert float(z[likely].abs().max()) < 4.5, float(z[likely].abs().max())
        rest, pr = got[~likely].double().sum(), p[~likely].sum()
        assert abs(float(rest - n * pr)) < 5 * math.sqrt(float(n * pr)) + 5


def test_a_whole_draw_leaves_the_evidence_as_it_was():
    """After a draw of all missing variables in turn the session answers for the evidence it was given, not for the values
    drawn: what was computed with them is no longer read."""
    V, C, batch = 5, 6, 4
    pc, nodes = _chain("lowrank", V, 32, 64, C)
    given = _params(nodes, batch)
    x = torch.randint(0, C, (batch, V), device = DEV)
    miss = torch.ones(batch, V, dtype = torch.bool, device = DEV)
    miss[:, :2] = False
    with juice.decoder(pc, **given) as decoder:
        decoder.conditional(x, missing_mask = miss, target_vars = [2])
        drawn = decoder.sample(x, missing_mask = miss)
        got = [decoder.conditional(x, missing_mask = miss, target_vars = [t], changed_vars = []) for t in (4, 2, 3)]
        got.append(decoder.conditional(drawn, missing_mask = torch.zeros_like(miss).index_fill_(1, torch.tensor([4], device = DEV), True),
                                       target_vars = [4]))
    for t, g in zip((4, 2, 3), got):
        want = juice.queries.conditional(pc, data = x, missing_mask = miss, target_vars = [t], **given)
        assert torch.allclose(g, want, atol = 3e-6, rtol = 0.0), t
    late = torch.zeros_like(miss)
    late[:, 4] = True
    want = juice.queries.conditional(pc, data = drawn, missing_mask = late, target_vars = [4], **given)
    assert torch.allclose(got[3], want, atol = 3e-6, rtol = 0.0)


# ----------------------------------------------------------------------------------- CUDA graphs

@pytest.mark.parametrize("E", [0, 128])
def test_a_loop_recorded_once(E):
    """A decode loop -- calls that say what changed, rows selected between them, the batch growing -- recorded as one CUDA
    graph after it ran once, replayed over new parameters and first tokens: what a session of its own makes of those."""
    V, C = 5, 8
    pc, nodes = _chain("terms", V, 32, E, C)
    gen = torch.Generator(device = DEV).manual_seed(2)
    a, b = ({ns: _draw(ns, 1, gen) for ns in nodes} for _ in range(2))
    mine = {ns: tuple(t.clone() for t in ts) for ns, ts in a.items()}
    starts = [torch.tensor([[k]], device = DEV) for k in (1, 6)]
    first = starts[0].clone()

    def loop(decoder, given):
        x = torch.zeros(1, V, dtype = torch.long, device = DEV)
        miss = torch.ones(1, V, dtype = torch.bool, device = DEV)
        x[:, :1], miss[:, 0], out = first, False, []
        decoder.reset()
        for t in range(1, V):
            probs = decoder.conditional(x, missing_mask = miss, target_vars = [t], changed_vars = [t - 1],
                                        sum_external_params = given if t == 1 else None)[:, 0]
            out.append(probs)
            rows = torch.arange(min(2 * probs.size(0), 6), device = DEV) // 2
            token = probs.topk(2, dim = 1).indices.reshape(-1)[:rows.numel()]
            decoder.select(rows)
            x, miss = x.index_select(0, rows), miss.index_select(0, rows)
            x[:, t], miss[:, t] = token, False
        return out + [x]

    graph = torch.cuda.CUDAGraph()
    with juice.decoder(pc) as decoder:
        eager = [t.clone() for t in loop(decoder, mine)]
        decoder.reset(keep_external_params = False)
        with torch.cuda.graph(graph):
            got = loop(decoder, mine)
        for params, start in ((b, starts[1]), (a, starts[0])):
            with torch.no_grad():
                for ns, ts in params.items():
                    for t, new in zip(mine[ns], ts):
                        t.copy_(new)
                first.copy_(start)
            graph.replay()
            torch.cuda.synchronize()
            replayed = [t.clone() for t in got]
            if params is a:
                assert all(torch.equal(g, w) for g, w in zip(replayed, eager))
            else:
                other = replayed
    first.copy_(starts[1])
    with juice.decoder(pc) as decoder:
        want = loop(decoder, b)
    assert all(torch.equal(g, w) for g, w in zip(other, want))
    assert not torch.equal(other[0], eager[0])


def test_a_call_recorded_before_it_ran_is_refused():
    pc, _ = _chain("plain", 4, 16, 0, 5)
    x = torch.zeros(1, 4, dtype = torch.long, device = DEV)
    miss = torch.ones(1, 4, dtype = torch.bool, device = DEV)
    with juice.decoder(pc) as decoder:
        decoder.conditional(x, missing_mask = miss, target_vars = [0], changed_vars = [])
        miss = miss.clone()
        miss[:, 0] = False
        with pytest.raises(RuntimeError, match = "has to have run before"):
            with torch.cuda.graph(torch.cuda.CUDAGraph()):
                decoder.conditional(x, missing_mask = miss, target_vars = [1], changed_vars = [0])

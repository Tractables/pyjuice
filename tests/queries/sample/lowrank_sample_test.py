"""
Sampling through `LowRank` sum layers (`parameterizations/lowrank/sample.py`): each draw follows the node's effective
parameters `theta[i, j] g_b[i, j]` (times the children's values, conditioning), in every form -- one pair of factors, several
`terms` (with `child_columns`), `child_log_prior`, `"sum_exp"`.

The draws are read off the frontier (`_sample_input_ns = False`), as in `blockscale_sample_untied_test.py`: transition t's
drawn child is the state of emission t, and the state of emission t + 1 the parent node it was drawn from. `_follow` holds
them against each draw's own exact conditional, made here in float64 from the definition: every COMPONENT of the log-weight
(the shared parameters, each term, the prior, the children's values) must average over the draws what it averages under the
conditionals -- a component left out or scaled moves its own mean by tens of standard errors --, and a draw's place in its
conditional must be uniform (the walk itself). The place alone is not enough: an error whose direction changes from sample to
sample averages out of it (MEASURED: children's values ignored, p 0.1).
"""

import math
import random

import pytest
import torch

import pyjuice as juice
import pyjuice.nodes.distributions as dists
from pyjuice.nodes import inputs, multiply, summate
from pyjuice.parameterizations import LowRank, LowRankTerm
from pyjuice.parameterizations.lowrank import sample as lowrank_sample

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU")

BLOCK_SIZE, NUM_BLOCKS = 4, 3
N = BLOCK_SIZE * NUM_BLOCKS
T = 5                                                           # (transitions 1 .. T - 2 have an observed parent)
NUM_CATS = 8
B = 16384
COLS = [0, 1, 2, 3] + [4] * (N - 4)                             # (four children a column each, the others one)
SPARSE = torch.tensor([[0, 0, 1, 1, 2], [0, 2, 1, 2, 0]])       # (block edges: child block 1 only under node block 1)

FORMS = {
    "exp_sum": lambda: LowRank(3),
    "prior": lambda: LowRank(3, child_log_prior = True),
    "terms": lambda: LowRank(terms = (LowRankTerm(3, child_columns = COLS), LowRankTerm(2)), child_log_prior = True),
    "second_columns": lambda: LowRank(terms = (LowRankTerm(2), LowRankTerm(3, child_columns = COLS[::-1]))),
    "three_terms": lambda: LowRank(terms = (LowRankTerm(2), LowRankTerm(1), LowRankTerm(2, child_columns = COLS))),
    "sum_exp": lambda: LowRank(3, form = "sum_exp"),
}
#: (form, the structural frontier layout or the list of selected pairs): one kernel, the pairs' entry in two forms
DRAWS = [(form, True) for form in FORMS] + [("exp_sum", False), ("terms", False)]


class Chain:
    def __init__(self, form, edges = None, tied = False):
        torch.manual_seed(0)
        with juice.set_block_size(BLOCK_SIZE):
            ns = inputs(0, num_node_blocks = NUM_BLOCKS, dist = dists.Categorical(num_cats = NUM_CATS))
            self.emits, self.transitions = [ns], []
            for t in range(1, T):
                emit = inputs(t, num_node_blocks = NUM_BLOCKS, dist = dists.Categorical(num_cats = NUM_CATS))
                self.emits.append(emit)
                below = multiply(ns, emit)
                if tied and self.transitions:
                    ns = self.transitions[0].duplicate(below, tie_params = True)
                else:
                    kw = {} if edges is None else dict(edge_ids = edges)
                    ns = summate(below, num_node_blocks = NUM_BLOCKS, parameterization = FORMS[form](), **kw)
                self.transitions.append(ns)
            root = summate(multiply(ns), num_node_blocks = 1, block_size = 1)
        root.init_parameters(perturbation = 2.0)
        self.form, self.pc = form, juice.compile(root, verbose = False).to("cuda:0")
        self.info = {info.ns: (layer, info) for group in self.pc.inner_layer_groups for layer in group
                     for info in getattr(layer, "external_node_infos", [])}

    def tensors(self, rows = B, scale = 1.0, seed = 1):
        g = torch.Generator(device = "cuda:0").manual_seed(seed)
        out = {}
        for ns in self.transitions:
            shapes = ns.parameterization.tensor_shapes(ns, rows)
            out[ns] = tuple(scale * torch.randn(sh, device = "cuda:0", generator = g) for sh in shapes)
        return out

    def components(self, t, tensors):
        """the log-weight of transition t in its parts, `[rows or 1, N, N]` float64 each: log theta[i, j], log g[i, j]'s"""
        ns = self.transitions[t - 1]
        layer, info = self.info[ns]
        par = ns.parameterization
        out = {"theta": par._dense_params(par._geometry(layer, info, torch.device("cuda:0")), self.pc.params,
                                          dtype = torch.float64).log()[None]}
        ts = [x.double() for x in tensors[ns]]
        if par.form == "sum_exp":
            x = ts[0][:, :, :, None] + ts[1][:, None]
            out["largest rank"] = x.amax(dim = 2)
            out["its share"] = torch.logsumexp(x - out["largest rank"][:, :, None], dim = 2)
        else:
            for k, term in enumerate(par.terms or (LowRankTerm(par.rank),)):
                Bt = ts[2 * k + 1]
                out[f"term {k}"] = ts[2 * k] @ (Bt if term.child_columns is None else Bt[:, :, list(term.child_columns)])
        if par.child_log_prior:
            out["prior"] = ts[-1][:, None, :].expand(-1, N, -1)
        return out

    def log_weights(self, t, tensors):
        return sum(self.components(t, tensors).values())

    def states(self, frontier):
        """`[T, B]`: the state of every emission"""
        out = []
        for emit in self.emits:
            lo, hi = emit._output_ind_range
            hit = (frontier >= lo) & (frontier < hi)
            assert bool(hit.sum(dim = 0).eq(1).all()), "each sample selects one node of every variable"
            out.append(torch.where(hit, frontier - lo, 0).sum(dim = 0))
        return torch.stack(out)

    def draw(self, seed, **kw):
        random.seed(seed)
        torch.manual_seed(seed)
        return self.states(juice.queries.sample(self.pc, _sample_input_ns = False, **kw))


def _uniform_p(u):
    """Kolmogorov's p-value of a sample against the uniform distribution"""
    u = u.double().sort().values
    n = u.numel()
    i = torch.arange(1, n + 1, device = u.device, dtype = torch.double)
    d = max(float((i / n - u).max()), float((u - (i - 1) / n).max()))
    x = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d
    return min(1.0, max(0.0, 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * x * x) for k in range(1, 101))))


def _follow(c, states, tensors, values = None, rows = None, draws = None):
    """every observed transition's draws against their exact conditionals (above); values[t] [N, B]: the children's log-values.
    draws: (transition, samples, their parents, their children) each, where the states alone do not say"""
    g = torch.Generator(device = "cuda:0").manual_seed(7)
    if draws is None:
        every = torch.arange(states.size(1), device = states.device)
        draws = [(t, every, states[t + 1], states[t]) for t in range(1, T - 1)]
    places, dev, var = [], {}, {}
    for t, b, parent, j in draws:
        at = b if rows is None else rows[b]
        parts = {k: v[0, parent] if v.size(0) == 1 else v[at, parent] for k, v in c.components(t, tensors).items()}
        if values is not None:
            parts["children"] = values[t][:, b].t().double()
        p = torch.softmax(sum(parts.values()), dim = -1)
        pj = p.gather(1, j[:, None])[:, 0]
        assert bool((pj > 0).all()), "a child without weight was drawn"
        for k, h in parts.items():
            h = torch.where(p > 0, h, 0.0)
            m = (p * h).sum(1)
            dev[k] = dev.get(k, 0.0) + float((h.gather(1, j[:, None])[:, 0] - m).sum())
            var[k] = var.get(k, 0.0) + float(((p * h * h).sum(1) - m * m).clamp_min(0.0).sum())
        v = torch.rand(b.numel(), device = b.device, generator = g, dtype = torch.double)
        places.append(p.cumsum(dim = 1).gather(1, j[:, None])[:, 0] - pj * v)
    z = {k: dev[k] / math.sqrt(var[k]) for k in dev if var[k] > 0}
    assert max(abs(x) for x in z.values()) < 4.5, f"a component's mean over the draws, in standard errors: {z}"
    assert _uniform_p(torch.cat(places)) > 1e-3
    return z


def _child_values(c):
    """the children's log-values of every transition, off the node values of the last forward"""
    nm = c.pc.node_mars
    of = lambda ns: nm[ns._output_ind_range[0]:ns._output_ind_range[1]]
    return {t: of(c.emits[0] if t == 1 else c.transitions[t - 2]) + of(c.emits[t]) for t in range(1, T)}


@pytest.fixture(scope = "module")
def chains():
    made = {}

    def get(form, edges = None, tied = False):
        key = (form, edges is not None, tied)
        if key not in made:
            made[key] = Chain(form, edges, tied)
        return made[key]
    return get


@cuda_only
@pytest.mark.parametrize("topology", ["dense", "sparse", "tied"])
@pytest.mark.parametrize("form, scoped", DRAWS)
def test_unconditional_draws_follow_the_effective_parameters(chains, form, topology, scoped):
    c = chains(form, SPARSE if topology == "sparse" else None, topology == "tied")
    ts = c.tensors()
    s = c.draw(3, num_samples = B, sum_external_params = ts, _use_scope_plan = scoped)
    _follow(c, s, ts)


@cuda_only
@pytest.mark.parametrize("topology", ["dense", "sparse"])
@pytest.mark.parametrize("form, scoped", DRAWS)
def test_conditional_draws_follow_the_posterior(chains, form, topology, scoped):
    c = chains(form, SPARSE if topology == "sparse" else None)
    ts = c.tensors(seed = 5)
    g = torch.Generator(device = "cuda:0").manual_seed(11)
    x = torch.randint(0, NUM_CATS, (B, T), device = "cuda:0", generator = g)
    missing = torch.rand(B, T, device = "cuda:0", generator = g) < 0.5
    with torch.no_grad():
        c.pc(x, missing_mask = missing, sum_external_params = ts)
    values = {t: v.clone() for t, v in _child_values(c).items()}
    s = c.draw(4, conditional = True, _use_scope_plan = scoped)
    assert "children" in _follow(c, s, ts, values)


@cuda_only
@pytest.mark.parametrize("form", ["exp_sum", "prior", "terms", "three_terms"])
def test_a_map_of_rows_draws_what_the_rows_written_out_draw(chains, form):
    """`external_params_rows`: the factors through the map, `child_log_prior`'s `C` by sample -- draw for draw."""
    c = chains(form)
    F = 37
    few = c.tensors(rows = F, seed = 9)
    rows = torch.randint(0, F, (B,), device = "cuda:0", generator = torch.Generator(device = "cuda:0").manual_seed(2))
    full, mapped = {}, {}
    for ns, v in few.items():
        own = ns.parameterization.per_sample_slots(ns)
        big = c.tensors(seed = 13)[ns]
        mapped[ns] = tuple(big[k] if k in own else x for k, x in enumerate(v))
        full[ns] = tuple(big[k] if k in own else x[rows] for k, x in enumerate(v))
    a = c.draw(6, num_samples = B, sum_external_params = full)
    b = c.draw(6, num_samples = B, sum_external_params = mapped, external_params_rows = rows)
    assert torch.equal(a, b)
    _follow(c, b, full)
    x = torch.zeros(B, T, dtype = torch.long, device = "cuda:0")
    missing = torch.ones(B, T, dtype = torch.bool, device = "cuda:0")
    missing[:, 1] = False
    draws = []
    for kw in (dict(sum_external_params = full), dict(sum_external_params = mapped, external_params_rows = rows)):
        with torch.no_grad():
            c.pc(x, missing_mask = missing, **kw)
        draws.append(c.draw(8, conditional = True, **({} if "external_params_rows" not in kw else dict(external_params_rows = rows))))
    assert float((draws[0] == draws[1]).float().mean()) > 0.999 # (the two forwards' values: rounded apart)


@cuda_only
@pytest.mark.parametrize("form", list(FORMS))
def test_zero_factors_draw_what_the_shared_parameters_draw(chains, form):
    """one uniform a draw, at the plain sampler's place in its stream"""
    c = chains(form)
    plain = c.draw(21, num_samples = B)
    zero = c.draw(21, num_samples = B, sum_external_params = c.tensors(scale = 0.0))
    assert float((plain == zero).float().mean()) > 0.999        # (a uniform at a boundary of the walk)
    assert float((plain == c.draw(22, num_samples = B)).float().mean()) < 0.9


@cuda_only
@pytest.mark.parametrize("form", ["terms", "sum_exp"])
def test_the_children_in_tiles_draw_the_same(chains, form, monkeypatch):
    c = chains(form)
    ts = c.tensors(seed = 15)
    one = c.draw(31, num_samples = B, sum_external_params = ts)
    monkeypatch.setattr(lowrank_sample, "SAMPLE_TILE", 4)
    monkeypatch.setattr(lowrank_sample, "SAMPLE_RANKS", 2)
    tiled = c.draw(31, num_samples = B, sum_external_params = ts)
    assert float((one == tiled).float().mean()) > 0.999


@cuda_only
@pytest.mark.parametrize("form", list(FORMS))
def test_large_exponents_stay_finite(chains, form):
    """factors of hundreds of nats: every draw on a child with weight (`_follow` checks it), still the right one"""
    c = chains(form, SPARSE)
    ts = c.tensors(scale = 12.0, seed = 17)
    s = c.draw(41, num_samples = B, sum_external_params = ts)
    _follow(c, s, ts)


@cuda_only
@pytest.mark.parametrize("scoped", [True, False])
def test_node_vectors_of_several_scopes_in_one_layer(scoped):
    """a tree: two pairs of variables, a `LowRank` sum over each -- one layer, two scopes, each drawn on its own frontier row
    from its own factors. The shared parent is not observed: the first pair's state against its mixture over the parents,
    the second's against its mixture given the first"""
    torch.manual_seed(3)
    with juice.set_block_size(BLOCK_SIZE):
        leaf = [inputs(v, num_node_blocks = NUM_BLOCKS, dist = dists.Categorical(num_cats = NUM_CATS)) for v in range(4)]
        a, b = (summate(multiply(leaf[2 * k], leaf[2 * k + 1]), num_node_blocks = NUM_BLOCKS, parameterization = LowRank(3))
                for k in range(2))
        root = summate(multiply(a, b), num_node_blocks = 1, block_size = 1)
    root.init_parameters(perturbation = 2.0)
    c = Chain.__new__(Chain)
    c.pc, c.emits, c.transitions = juice.compile(root, verbose = False).to("cuda:0"), leaf, [a, b]
    c.info = {i.ns: (layer, i) for group in c.pc.inner_layer_groups for layer in group for i in getattr(layer, "external_node_infos", [])}
    assert c.info[a][0] is c.info[b][0], "one layer"
    ts = c.tensors(seed = 23)
    s = c.draw(51, num_samples = B, sum_external_params = ts, _use_scope_plan = scoped)
    assert torch.equal(s[0], s[1]) and torch.equal(s[2], s[3])              # (a product's two leaves: one state)
    rl = [layer for group in c.pc.inner_layer_groups for layer in group if root in getattr(layer, "nodes", [])][0]
    prior = c.pc.params[rl.partitioned_pids[0][0].to(c.pc.params.device)].double()
    kids = torch.argsort(rl.partitioned_cids[0][0][:N])                     # (the parents in the products' order)
    prior = (prior[:N][kids] / prior[:N].sum())[None]                       # [1, N]
    pa, pb = (torch.softmax(c.log_weights(t, ts), -1) for t in (1, 2))      # [B, N, N]
    g = torch.Generator(device = "cuda:0").manual_seed(5)
    places, idx = [], torch.arange(B, device = "cuda:0")
    for p, j in ((pa, s[0]), (pb, s[2])):
        m = (prior[:, :, None] * p).sum(1)
        pj = m[idx, j]
        places.append(m.cumsum(1)[idx, j] - pj * torch.rand(B, device = "cuda:0", generator = g, dtype = torch.double))
        prior = prior * p[idx, :, j] / pj[:, None]
    assert _uniform_p(torch.cat(places)) > 1e-3


@cuda_only
@pytest.mark.parametrize("scoped", [True, False])
@pytest.mark.parametrize("conditional", [False, True])
def test_samples_on_different_branches(conditional, scoped):
    """a root over two decompositions of three variables, ({0, 1}, {2}) and ({0}, {1, 2}), a `LowRank` sum in each -- one
    layer, each sample through one of its two node vectors: a draw where the sample's path goes, nothing where it does not"""
    torch.manual_seed(4)
    with juice.set_block_size(BLOCK_SIZE):
        a, c_ = ([inputs(v, num_node_blocks = NUM_BLOCKS, dist = dists.Categorical(num_cats = NUM_CATS)) for v in range(3)] for _ in range(2))
        A = summate(multiply(a[0], a[1]), num_node_blocks = NUM_BLOCKS, parameterization = LowRank(3))
        C = summate(multiply(c_[1], c_[2]), num_node_blocks = NUM_BLOCKS, parameterization = LowRank(3))
        root = summate(multiply(A, a[2]), multiply(c_[0], C), num_node_blocks = 1, block_size = 1)
    root.init_parameters(perturbation = 2.0)
    c = Chain.__new__(Chain)
    c.pc, c.transitions = juice.compile(root, verbose = False).to("cuda:0"), [A, C]
    c.info = {i.ns: (layer, i) for group in c.pc.inner_layer_groups for layer in group for i in getattr(layer, "external_node_infos", [])}
    assert c.info[A][0] is c.info[C][0], "one layer"
    ts = c.tensors(seed = 29)
    random.seed(61)
    torch.manual_seed(61)
    kw, values = dict(num_samples = B, sum_external_params = ts), None
    if conditional:
        g = torch.Generator(device = "cuda:0").manual_seed(12)
        x = torch.randint(0, NUM_CATS, (B, 3), device = "cuda:0", generator = g)
        with torch.no_grad():
            c.pc(x, missing_mask = torch.rand(B, 3, device = "cuda:0", generator = g) < 0.5, sum_external_params = ts)
        of = lambda ns: c.pc.node_mars[ns._output_ind_range[0]:ns._output_ind_range[1]].clone()
        kw, values = dict(conditional = True), {1: of(a[0]) + of(a[1]), 2: of(c_[1]) + of(c_[2])}
    f = juice.queries.sample(c.pc, _sample_input_ns = False, _use_scope_plan = scoped, **kw)

    def state(ns):                                              # (-1: not on the sample's path)
        lo, hi = ns._output_ind_range
        hit = (f >= lo) & (f < hi)
        assert bool((hit.sum(dim = 0) <= 1).all())
        return torch.where(hit.any(dim = 0), torch.where(hit, f - lo, 0).sum(dim = 0), -1)
    sa, sc = ([state(ns) for ns in side] for side in (a, c_))
    on = sa[0] >= 0
    for v in range(3):
        assert torch.equal(sa[v] >= 0, on) and torch.equal(sc[v] >= 0, ~on), "each variable from the sample's own branch, once"
    assert 0.05 < float(on.float().mean()) < 0.95
    assert torch.equal(sa[0], sa[1]) and torch.equal(sc[1], sc[2])
    ia, ic = on.nonzero()[:, 0], (~on).nonzero()[:, 0]
    _follow(c, None, ts, values, draws = [(1, ia, sa[2][ia], sa[0][ia]), (2, ic, sc[0][ic], sc[1][ic])])


@cuda_only
@pytest.mark.parametrize("form, dtype", [("exp_sum", torch.float16), ("exp_sum", torch.bfloat16), ("terms", torch.float16),
                                         ("sum_exp", torch.float16)])
def test_half_precision_factors_draw_what_their_values_draw(chains, form, dtype):
    """the factors in the half types a caller may give them in (`external_dtypes`), read as they are: draw for draw what the
    same values in fp32 draw"""
    c = chains(form)
    if dtype not in c.transitions[0].parameterization.external_dtypes(c.transitions[0]):
        pytest.skip(f"this form does not take {dtype} factors here")
    ts = {ns: tuple(x.to(dtype) for x in v) for ns, v in c.tensors(seed = 33).items()}
    half = c.draw(71, num_samples = B, sum_external_params = ts)
    full = c.draw(71, num_samples = B, sum_external_params = {ns: tuple(x.float() for x in v) for ns, v in ts.items()})
    assert torch.equal(half, full)

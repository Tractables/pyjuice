"""
Tokens WITHOUT weight under external evidence: of weight -inf, past the tokens the evidence covers, or none of its
candidates. Each has probability 0, whichever kernel serves the call -- `SoftEvidenceCategorical`'s forward with and
without a value mask, the one matrix product of a large vocabulary, the CUDA forms of large tables, its backward and
sampler, and their counterparts of `ExternProductCategorical` and `SoftEvidenceIndicator`. Checked against the
definition in float64 (`_definition`), nothing of the library's in it:

    value of node n at token x  =  p_n(x) w(x) / sum_v p_n(v) w(v),    w = exp(evidence), 0 where a token has none

* a sample whose observed token has no weight has probability 0, and adds nothing: not to the flows, not to the
  evidence's gradient (nor past the end of the caller's buffer), not to an EM step;
* whole tiles of tokens without weight change nothing (a tile's terms are scaled by its maximum, -inf there);
* the draws are the tokens that have weight, as often as they should be.
"""

import random

import pytest
import torch

import pyjuice as juice
import pyjuice.nodes.distributions as dists
from pyjuice.nodes.distributions import c_kernels
from pyjuice.nodes.distributions.softevi import dense_index as _dense, forward as _forward


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU")
DEV = torch.device("cuda:0")
INF = float("inf")

#: How the evidence leaves tokens out, over a vocabulary of `C`: the first `C // 3` tokens only; as many candidates; the same,
#: whole tiles of 16 of them -inf; and, over every token, -inf at one token, over two tiles of 64, past the first `C // 3`
#: (and so over whole tiles)
WAYS = ["the first tokens", "candidates", "candidates masked", "one token masked", "two tiles masked", "the end masked"]


@pytest.fixture(autouse = True)
def seeded(request):
    random.seed(request.node.name)                                                             # (the samplers' seeds)


# ------------------------------------------------------------------------------------------------ circuits and evidence

class Mixture:
    """A mixture of `L` products of a leaf a variable, its parameters in float64: `P [V, L, C]`, `theta [L]`."""

    def __init__(self, V, L, C, dist = dists.SoftEvidenceCategorical, seed = 0, **options):
        torch.manual_seed(seed)
        self.V, self.L, self.C = V, L, C
        root = juice.summate(juice.multiply(*[juice.inputs(v, num_nodes = L, dist = dist(num_cats = C, **options)) for v in range(V)]), num_nodes = 1)
        root.init_parameters(perturbation = 3.0)
        self.pc = juice.compile(root, verbose = False).to(DEV)
        self.theta = root.get_params().double().view(-1).to(DEV)
        self.layer = layer = self.pc.input_layer_group[0]
        self.nodes = torch.argsort(layer.vids[:, 0].long() * 10 ** 6 + layer.nids.view(-1).long())
        self.read()

    def read(self):
        """The layer's parameters as they are now, `[V, L, C]`."""
        self.P = self.rows(self.layer.params, self.layer.s_pids).double()
        return self.P

    def rows(self, buffer, starts, width = None):
        """A buffer's rows of every node, `[V, L, width]`."""
        at = starts.view(-1)[self.nodes].long()[:, None] + torch.arange(width or self.C, device = DEV)
        return buffer[at].view(self.V, self.L, -1)

    def flows(self):
        """The layer's parameter flows, `[V, L, C]` a phase."""
        layer = self.layer
        phases = layer.param_flows.numel() // layer.params.numel()
        return self.rows(layer.param_flows, layer.s_pfids, phases * self.C).double().split(self.C, dim = 2)


def evidence(way, B, V, C, seed = 1, scale = 2.0, dtype = torch.float32):
    """The keywords of a call, and the tokens' log-weights `[B, V, C]` in float64."""
    g = torch.Generator(DEV).manual_seed(seed)
    K = C // 3 if way in ("the first tokens", "candidates", "candidates masked") else C
    E = (torch.randn(B, V, K, device = DEV, generator = g) * scale).to(dtype)
    if way == "one token masked":
        E[:, :, C // 2] = -INF
    elif way == "two tiles masked":
        E[:, :, 64:192] = -INF
    elif way == "the end masked":
        E[:, :, C // 3:] = -INF
    weights = torch.full((B, V, C), -INF, dtype = torch.float64, device = DEV)
    if not way.startswith("candidates"):
        weights[:, :, :K] = E.double()
        return dict(categorical_evidence_logp = E), weights
    ids = torch.rand(B, V, C, device = DEV, generator = g).argsort(dim = 2)[:, :, :K].contiguous()
    if way == "candidates masked":                                                   # (in the order the forward sorts them into)
        ids = ids.sort(dim = 2).values.contiguous()
        E[:, :, 16:48] = -INF
    return dict(categorical_evidence_logp = E, soft_evidence_cat_ids = ids), weights.scatter(2, ids, E.double())


def tokens(weights, none_at = (), seed = 2):
    """A token with weight for every sample and variable, but at `none_at` one without."""
    g = torch.Generator(DEV).manual_seed(seed)
    noise = torch.rand(weights.shape, device = DEV, generator = g)
    has = torch.isfinite(weights)
    x = noise.masked_fill(~has, -1.0).argmax(dim = 2)
    without = noise.masked_fill(has, -1.0).argmax(dim = 2)
    for b, v in none_at:
        x[b, v] = without[b, v]
        assert not has[b, v, x[b, v]]
    return x


def _definition(P, theta, weights, x, free = None, normalized = True):
    """The definition, in float64 and linear space, where a weight of 0 is no special case: the log-likelihoods `[B]`; and
    summed over the samples of probability > 0 their derivatives in the log-weights `[B, V, C]` and in the parameters'
    logarithm `[V, L, C]` -- as numerators (F+), and as normalizers (minus those: F-).

    `free [B, V]`: positions summed out, their value sum_v p(v) w(v); `normalized = False`: an observed token's p(x) w(x)."""
    B, V, C = weights.shape
    pw = P[None] * weights.exp()[:, :, None, :]                                                    # [B, V, L, C]
    Z = pw.sum(3)
    q = torch.where(Z[..., None] > 0, pw / Z[..., None], 0.0)
    hit = torch.nn.functional.one_hot(x, C).double()                                               # [B, V, C]
    free = torch.zeros(B, V, dtype = torch.bool, device = DEV) if free is None else free
    value = torch.where(free[:, :, None], Z, ((q if normalized else pw) * hit[:, :, None, :]).sum(3))  # [B, V, L]
    joint = theta * value.prod(1)                                                                   # [B, L]
    p = joint.sum(1)
    r = torch.where(p[:, None] > 0, joint / p[:, None], 0.0)                                       # (the latents' posterior)
    up = torch.where(free[:, :, None, None], q, hit[:, :, None, :])
    down = torch.where(free[:, :, None, None], 0.0, q) if normalized else torch.zeros_like(q)
    return p.log(), torch.einsum("bl,bvlc->bvc", r, up.expand_as(q) - down), torch.einsum("bl,bvlc->vlc", r, up.expand_as(q)), \
        torch.einsum("bl,bvlc->vlc", r, down)


def same(got, want, atol):
    """The same values, and -inf where it should be."""
    assert torch.equal(torch.isneginf(got), torch.isneginf(want)) and not torch.isnan(got).any(), (got, want)
    at = torch.isfinite(want)
    off = (got.double()[at] - want[at]).abs().max().item() if at.any() else 0.0
    assert off <= atol, f"off by {off:.2e}"


def _backward(m, x, given):
    """A forward and a backward: log-likelihoods, the evidence's gradient, the flows; the gradient's buffer followed by floats
    that must stay as they are (-0.0: even adding 0.0 to it would show)."""
    E = given["categorical_evidence_logp"]
    buffer = torch.full((E.numel() + 4 * E.size(2),), -0.0, device = DEV, dtype = E.dtype)
    grad = buffer[:E.numel()].view(E.shape).zero_()
    m.pc.init_param_flows(flows_memory = 0.0)
    ll = m.pc(x, **given).view(-1).clone()
    m.pc.backward(x, allow_modify_flows = False, logspace_flows = True, categorical_evidence_logp_grad = grad, **given)
    assert (torch.signbit(buffer[E.numel():]) & (buffer[E.numel():] == 0)).all(), "written past the end of the gradient"
    return ll, grad.double(), m.flows()


# ------------------------------------------------------------------------------------------------ SoftEvidenceCategorical

@pytest.mark.parametrize("B, dual, dtype", [(4, True, torch.float32), (33, True, torch.float32), (5, False, torch.float32),
                                            (4, True, torch.bfloat16), (4, True, torch.float16)])
@pytest.mark.parametrize("way", WAYS)
def test_values_gradients_and_flows(way, B, dual, dtype):
    """A sample without probability anywhere -- its token's address would be the next variable's, the next sample's, past the
    evidence -- and none, one or every one of them: the values, the gradient and both phases of the flows."""
    V, C = 4, 300
    m = Mixture(V, 32, C, _dual_flow_backward = dual)
    given, weights = evidence(way, B, V, C, dtype = dtype)
    fine = 1e-4 if B < 9 else 5e-3                                                      # (tensor cores from 16 samples a tile on)
    fine_grad = fine if dtype == torch.float32 else 1e-2                                # (the caller's buffer half precision)
    for none_at in ([], [(0, 1)], [(1, V - 1)], [(B - 1, V - 1)], [(b, 2) for b in range(B)], [(2, v) for v in range(V)]):
        x = tokens(weights, none_at)
        ll, grad, flows = _backward(m, x, given)
        want_ll, want_grad, up, down = _definition(m.P, m.theta, weights, x)
        assert torch.isneginf(want_ll).sum() == len({b for b, _ in none_at})
        same(ll, want_ll, fine)
        want_grad = want_grad.gather(2, given["soft_evidence_cat_ids"]) if "soft_evidence_cat_ids" in given else want_grad[:, :, :grad.size(2)]
        same(grad, want_grad, fine_grad)
        same(flows[0], up, fine)
        if dual:
            same(flows[1], down, fine)


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("C", [200, 300])                               # (either EM kernel)
def test_an_em_step_without_the_impossible_samples(way, C):
    """The parameters after an EM step are those of the batch without the samples of probability 0 (their NaN in the flows of
    a node set its every parameter to the floor, 1e-30: no NaN to see, and a node that had lost what it knew)."""
    V, B = 4, 8                                                        # (no tensor cores: their rounding is a tile's)
    given, weights = evidence(way, B, V, C)
    x = tokens(weights, [(5, 1), (6, 3), (6, 0)])
    keep = torch.tensor([b for b in range(B) if b not in (5, 6)], device = DEV)
    after = []
    for rows in (torch.arange(B, device = DEV), keep):
        m = Mixture(V, 16, C)
        before = m.P
        _backward(m, x[rows], {k: t[rows].contiguous() for k, t in given.items()})
        m.pc.mini_batch_em(step_size = 0.2, pseudocount = 0.0)
        after.append(m.read())
        assert (after[-1].sum(2) - 1.0).abs().max() < 1e-4
        assert (after[-1] - before).abs().max() > 1e-3
    assert (after[0] - after[1]).abs().max() < 1e-6


@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize("C, K", [(300, None), (40000, None), (40000, 36000)])
@pytest.mark.parametrize("way", WAYS + ["every token masked"])
def test_under_a_value_mask(way, C, K, B, monkeypatch):
    """Positions observed (p(x) w(x), not normalized) and positions summed out, in Triton and as one matrix product (from
    32,768 tokens on: of the evidence, not of the vocabulary); what is observed may have no weight, what a free position
    holds does not matter."""
    if K is not None and way != "the first tokens":
        pytest.skip("the first K tokens only")
    V = 3
    m = Mixture(V, 16, C)
    given, weights = evidence(way, B, V, C)
    if K is not None:
        given = dict(categorical_evidence_logp = torch.randn(B, V, K, device = DEV, generator = torch.Generator(DEV).manual_seed(3)))
        weights = torch.full((B, V, C), -INF, dtype = torch.float64, device = DEV)
        weights[:, :, :K] = given["categorical_evidence_logp"].double()
    if way == "every token masked":
        given["categorical_evidence_logp"][0, 0], weights[0, 0] = -INF, -INF
    served = []
    real = _forward._fw_dense_gemm
    monkeypatch.setattr(_forward, "_fw_dense_gemm", lambda *a: served.append(1) or real(*a))
    free = torch.zeros(B, V, dtype = torch.bool, device = DEV)
    free[:, 0] = True
    some = weights.clone()
    some[0, 0, 0] = 0.0                                                                     # (a token for the free position)
    for none_at in ([], [(0, 0)], [(B - 1, V - 1)])[:2 if way == "every token masked" else 3]:
        x = tokens(some if way == "every token masked" else weights, none_at)
        got = m.pc(x, soft_evidence_value_mask = ~free, **given).view(-1)
        same(got, _definition(m.P, m.theta, weights, x, free, normalized = False)[0], 1e-3)
    assert bool(served) == (given["categorical_evidence_logp"].size(2) >= 32768 and "soft_evidence_cat_ids" not in given)


@pytest.mark.parametrize("form", ["index", "rows", "hybrid"])
@pytest.mark.parametrize("homogeneous", [True, False])
def test_the_cuda_forms_of_large_tables(form, homogeneous, monkeypatch):
    """The passes over the candidates' index (`softevi/dense_index.py`; the L2's size and the performance call made up, as
    in `softevi_rows_test.py`): a sample whose token is no candidate, one whose token weighs nothing, and a node without
    mass on any candidate of a sample's -- against Triton's passes, which the tests above hold to the definition."""
    if not c_kernels.softevi_rows_available():
        pytest.skip("the row-form CUDA extension is not available")
    V, L, C, K, B = 5, 8, 96, 20, 12
    torch.manual_seed(0)
    root = juice.structures.GeneralizedHMM(seq_length = V, num_latents = L, homogeneous = homogeneous,
                                           input_dist = dists.SoftEvidenceCategorical(num_cats = C))
    root.init_parameters(perturbation = 2.0)
    pc = juice.compile(root, verbose = False).to(DEV)
    layer = pc.input_layer_group[0]
    g = torch.Generator(DEV).manual_seed(1)
    often = torch.ones(C, device = DEV)
    often[:8] = 200.0                                                                         # (categories in most lists)
    ids = torch.multinomial(often.expand(B * V, -1), K, replacement = False, generator = g).view(B, V, K)
    E = torch.randn(B, V, K, device = DEV, generator = g)
    x = ids[:, :, 7].clone().contiguous()
    x[3, 2] = next(c for c in range(C) if c not in ids[3, 2].tolist())
    E[7, 4, 7] = -INF
    E[8, 0, 9:14] = -INF
    n = int(((layer.vids[:, 0] == 1) & (layer.nids.view(-1) == 5)).nonzero()[0])
    layer.params[layer.s_pids.view(-1)[n] + ids[5, 1]] = 0.0
    given = dict(categorical_evidence_logp = E, soft_evidence_cat_ids = ids.contiguous())

    def passes():
        s, e = layer._output_ind_range
        grad = torch.zeros_like(E)
        pc.init_param_flows(flows_memory = 0.0)
        ll = pc(x, **given).view(-1).clone()
        values = pc.node_mars[s:e].clone()
        pc.backward(x, allow_modify_flows = False, logspace_flows = True, categorical_evidence_logp_grad = grad, **given)
        return ll, values, layer.param_flows.clone(), grad

    want = passes()
    assert not _dense._dense_topk_applicable(layer, given | dict(batch_size = B, dual_flow_backward = True))
    assert torch.isneginf(want[0]).nonzero().view(-1).tolist() == [3, 7] and torch.isneginf(want[1][n, 5])
    monkeypatch.setattr(_dense._l2_bytes, "_cached", 512, raising = False)
    monkeypatch.setattr(_dense, "_dense_worth_it", lambda layer, kwargs: True)
    monkeypatch.setattr(_dense, "_HOT_MIN", 2)
    monkeypatch.setattr(_dense, "_HOT_DIV", 4)
    monkeypatch.setattr(layer, "_dense_choice_override", "hybrid" if form == "hybrid" else "single", raising = False)
    monkeypatch.setattr(_forward, "_fw_autotune", lambda kw: {"index": (4, 0), "rows": ("rows", 4), "hybrid": ("hybrid", 4)}[form])
    ran = []
    real = _forward._fw_launch_choice
    monkeypatch.setattr(_forward, "_fw_launch_choice", lambda kw, choice: ran.append(choice) or real(kw, choice))
    for name in ("_dense_index_cache", "_fw_sorted_cache", "_fw_pt_cache"):
        if hasattr(layer, name):
            setattr(layer, name, None)
    got = passes()
    assert ran
    for a, b, atol in zip(got, want, (1e-4, 1e-4, 1e-4, 1e-5)):
        same(a, b.double(), atol)


@pytest.mark.parametrize("way", WAYS)
def test_a_node_without_mass_on_the_tokens(way):
    """Its value is 0 -- 0 / 0 by the formula -- and the circuit goes on with the other nodes."""
    V, B, C = 4, 4, 300
    m = Mixture(V, 16, C)
    given, weights = evidence(way, B, V, C)
    row = m.layer.s_pids.view(-1)[m.nodes][m.L + 3]                                                     # (node 3 of variable 1)
    m.layer.params[row + torch.isfinite(weights[:, 1]).any(0).nonzero().view(-1)] = 0.0
    m.read()
    x = tokens(weights)
    ll, grad, flows = _backward(m, x, given)
    want_ll, want_grad, up, down = _definition(m.P, m.theta, weights, x)
    assert torch.isfinite(want_ll).all()
    same(ll, want_ll, 1e-4)
    same(grad, want_grad.gather(2, given["soft_evidence_cat_ids"]) if "soft_evidence_cat_ids" in given else want_grad[:, :, :grad.size(2)], 1e-4)
    same(flows[0], up, 1e-3)
    same(flows[1], down, 1e-3)


def _as_often(drawn, p):
    """`drawn` [S] tokens as often as `p` [C] says, and none that it gives no probability."""
    S, C = len(drawn), len(p)
    assert drawn.min() >= 0 and drawn.max() < C, "no token"
    f = torch.bincount(drawn, minlength = C).double() / S
    assert (f[p == 0] == 0).all(), f"{int(f[p == 0].sum() * S)} of {S} draws have no weight"
    at = p * S > 20
    z = (f - p).abs()[at] / (p * (1 - p) / S + 1e-12).sqrt()[at]
    assert z.max() < 5.5, f"a token {z.max():.1f} deviations too often or too rare"


@pytest.mark.parametrize("by", ["queries", "decoder"])
@pytest.mark.parametrize("way, C", [(way, 300) for way in WAYS] + [("the first tokens", 150), ("the first tokens", 192), ("candidates", 21), ("the first tokens", 3)])
def test_draws(way, C, by):
    """Unconditional draws of either kind (evidence over 100, 50, 64, 7 and 1 tokens among them: whole tiles or not)."""
    V, S = 3, 60000
    m = Mixture(V, 16, C)
    given, weights = evidence(way, 1, V, C)
    given = {k: t.expand(S, -1, -1).contiguous() for k, t in given.items()}
    if by == "queries":
        x = juice.queries.sample(m.pc, num_samples = S, conditional = False, **given)
    else:
        with juice.decoder(m.pc, **given) as decoder:
            x = decoder.sample(torch.zeros(S, V, dtype = torch.long, device = DEV), missing_mask = torch.ones(S, V, dtype = torch.bool, device = DEV))
    p = torch.einsum("l,vlc->vc", m.theta / m.theta.sum(), torch.softmax(m.P.log() + weights[0][:, None, :], dim = 2))
    for v in range(V):
        _as_often(x[:, v], p[v])


def test_a_node_without_a_token_draws_none():
    """An unconditional draw picks the nodes by the circuit alone: one with no mass on the evidence's tokens has none to give."""
    V, C, S = 2, 300, 20000
    m = Mixture(V, 4, C)
    given, weights = evidence("the end masked", 1, V, C)
    row = m.layer.s_pids.view(-1)[m.nodes][m.L + 1]                                                     # (node 1 of variable 1)
    m.layer.params[row:row + C // 3] = 0.0
    x = juice.queries.sample(m.pc, num_samples = S, conditional = False, **{k: t.expand(S, -1, -1).contiguous() for k, t in given.items()})
    share = float((x[:, 1] == -1).double().mean())
    q = float(m.theta[1] / m.theta.sum())
    assert abs(share - q) < 5.5 * (q * (1 - q) / S) ** 0.5
    assert x[:, 0].min() >= 0 and x.max() < C // 3


@pytest.mark.parametrize("way", ["one token masked", "two tiles masked", "candidates"])
def test_a_draw_is_always_a_token(way):
    """Where the rounded probabilities sum to less than the random number, too: log-weights of 20,000 and more leave the sum
    a thousandth off (at a language model's, one draw in 10^8 came back as -1)."""
    V, C, S = 3, 300, 60000
    m = Mixture(V, 16, C)
    given, weights = evidence(way, 1, V, C)
    given["categorical_evidence_logp"] = given["categorical_evidence_logp"] + 30000.0
    given = {k: t.expand(S, -1, -1).contiguous() for k, t in given.items()}
    x = juice.queries.sample(m.pc, num_samples = S, conditional = False, **given)
    assert x.min() >= 0
    assert torch.isfinite(weights.expand(S, -1, -1).gather(2, x[:, :, None])).all()


def test_the_queries_agree_on_the_ways():
    """Evidence over the first K tokens, over them as candidates, and -inf past them: one answer from the marginal, the
    conditional and a decoder session -- an impossible sample's conditional is all zeros."""
    V, B, C, K = 4, 6, 300, 100
    m = Mixture(V, 16, C)
    E = evidence("the first tokens", B, V, C)[0]["categorical_evidence_logp"]
    ways = [dict(categorical_evidence_logp = E),
            dict(categorical_evidence_logp = E, soft_evidence_cat_ids = torch.arange(K, device = DEV).expand(B, V, K).contiguous()),
            dict(categorical_evidence_logp = torch.cat([E, torch.full((B, V, C - K), -INF, device = DEV)], dim = 2))]
    x = torch.randint(0, K, (B, V), device = DEV, generator = torch.Generator(DEV).manual_seed(4))
    x[1, 3] = K + 7
    missing = torch.zeros(B, V, dtype = torch.bool, device = DEV)
    missing[:, 0] = True
    answers = []
    for given in ways:
        answers.append((juice.queries.marginal(m.pc, x, missing_mask = missing, **given).view(-1),
                        juice.queries.conditional(m.pc, data = x, missing_mask = missing, target_vars = [0], **given)))
        with juice.decoder(m.pc, **given) as decoder:
            answers.append((decoder.marginal(x, missing_mask = missing).view(-1), decoder.conditional(x, missing_mask = missing, target_vars = [0])))
    first_ll, first = answers[0]
    assert torch.isneginf(first_ll).nonzero().view(-1).tolist() == [1]
    assert (first[1] == 0).all() and torch.allclose(first.sum(2).view(-1)[[0, 2, 3, 4, 5]], torch.ones(5, device = DEV))
    for ll, conditional in answers[1:]:
        same(ll, first_ll.double(), 1e-5)
        assert torch.allclose(conditional, first, atol = 1e-6)


@pytest.mark.parametrize("dual", [True, False])
@pytest.mark.parametrize("way", WAYS)
def test_differentiable_log_likelihoods(way, dual):
    """`pc(..., differentiable = True)` reaches the evidence of a plain leaf, with samples of probability 0 in the batch."""
    V, B, C = 4, 5, 300
    m = Mixture(V, 16, C, _dual_flow_backward = dual)
    given, weights = evidence(way, B, V, C)
    x = tokens(weights, [(1, 3)])
    E = given["categorical_evidence_logp"].requires_grad_(True)
    ll = m.pc(x, differentiable = True, **given).view(-1)
    ll[torch.isfinite(ll)].sum().backward()
    want = _definition(m.P, m.theta, weights, x)[1]
    same(E.grad, want.gather(2, given["soft_evidence_cat_ids"]) if "soft_evidence_cat_ids" in given else want[:, :, :E.size(2)], 1e-4)


def test_evidence_for_too_few_variables_is_refused():
    m = Mixture(4, 16, 300)
    x = torch.zeros(2, 4, dtype = torch.long, device = DEV)
    for given in (dict(), dict(soft_evidence_cat_ids = torch.arange(300, device = DEV).expand(2, 3, 300).contiguous())):
        with pytest.raises(ValueError, match = "3 variables, but the layer defines 4"):
            m.pc(x, categorical_evidence_logp = torch.zeros(2, 3, 300, device = DEV), **given)
    m.pc(x, categorical_evidence_logp = torch.zeros(2, 5, 300, device = DEV))                   # (more than it needs)


# ------------------------------------------------------------------------------------------------ SoftEvidenceIndicator

def test_indicators_of_states_without_weight():
    """Evidence over the first 5 of 8 states: the others weigh nothing, and their flows are written nowhere."""
    V, S, K, B = 3, 8, 5, 3
    root = juice.summate(juice.multiply(*[juice.inputs(v, num_nodes = S, dist = dists.SoftEvidenceIndicator(num_states = S)) for v in range(V)]), num_nodes = 1)
    root.init_parameters(perturbation = 1.0)
    pc = juice.compile(root, verbose = False).to(DEV)
    theta = root.get_params().double().view(-1).to(DEV)
    E = torch.randn(B, V, K, device = DEV, generator = torch.Generator(DEV).manual_seed(0))
    x = torch.zeros(B, V, dtype = torch.long, device = DEV)
    exact = E.double().requires_grad_(True)
    want = torch.logsumexp(theta[:K].log() + exact.sum(1), dim = 1)
    want.sum().backward()
    buffer = torch.full((E.numel() + 64,), 7.0, device = DEV)
    grad = buffer[:E.numel()].view(E.shape).zero_()
    same(pc(x, indicator_evidence_logp = E).view(-1), want.detach(), 1e-5)
    pc.backward(x, allow_modify_flows = False, logspace_flows = False, indicator_evidence_logp = E, indicator_evidence_logp_grad = grad)
    same(grad, exact.grad, 1e-5)
    assert (buffer[E.numel():] == 7.0).all(), "written past the end of the gradient"


# ------------------------------------------------------------------------------------------------ ExternProductCategorical

@pytest.mark.parametrize("B", [3, 16])
@pytest.mark.parametrize("C", [100, 700])                                                          # (either masked forward)
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("mode", ["normalized_ll", "unnormalized_ll", "normalizing_constant"])
def test_external_products(mode, masked, C, B):
    """Every mode, with a value mask and without: whole tiles of weight -inf, a sample whose token has none, nodes without mass
    on those that have some -- the values, the external weights' gradient, the flows."""
    if masked and mode == "normalizing_constant":
        pytest.skip("no value mask in this mode")
    V = 4
    m = Mixture(V, 16, C, dist = dists.ExternProductCategorical)
    g = torch.Generator(DEV).manual_seed(1)
    E = torch.randn(B, V, C, device = DEV, generator = g)
    E[:, :, C // 5:] = -INF
    for v in (0, 1):                                                                       # (observed, and summed out below)
        row = m.layer.s_pids.view(-1)[m.nodes][v * m.L + 3]
        m.layer.params[row:row + C // 5] = 0.0
    P, weights = m.read(), E.double()
    free = torch.zeros(B, V, dtype = torch.bool, device = DEV)
    if masked:
        free[:, 1], free[0, 2] = True, True
    given = dict(external_categorical_logps = E, extern_product_categorical_mode = mode)
    if masked:
        given["external_categorical_value_mask"] = ~free
    for none_at in ([], [(1, 0)], [(b, 3) for b in range(B)]):
        x = tokens(weights, none_at)
        every = torch.ones_like(free) if mode == "normalizing_constant" else free
        want_ll, want_grad, want_flows, _ = _definition(P, m.theta, weights, x, every, normalized = mode == "normalized_ll")
        m.pc.init_param_flows(flows_memory = 0.0)
        grad = torch.zeros_like(E)
        same(m.pc(x, **given).view(-1), want_ll, 5e-3)                                              # (tensor cores)
        m.pc.backward(x, allow_modify_flows = False, logspace_flows = True, external_categorical_logps_grad = grad, **given)
        same(grad, want_grad, 1e-3)
        same(m.flows()[0], want_flows, 2e-3)


def test_draws_of_external_products():
    V, C, S = 3, 300, 60000
    m = Mixture(V, 16, C, dist = dists.ExternProductCategorical)
    _, weights = evidence("the end masked", 1, V, C)
    given = dict(external_categorical_logps = weights.float().expand(S, -1, -1).contiguous())
    x = juice.queries.sample(m.pc, num_samples = S, conditional = False, **given)
    p = torch.einsum("l,vlc->vc", m.theta / m.theta.sum(), torch.softmax(m.P.log() + weights[0][:, None, :], dim = 2))
    for v in range(V):
        _as_often(x[:, v], p[v])

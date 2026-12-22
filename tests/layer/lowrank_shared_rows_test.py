"""
LowRank's shared rows: samples reading their factors through `external_params_rows` (several samples a row, one row
without any, one with more than a kernel item holds), `child_log_prior` (a prior over the children by sample), a group entry of
several nodes reading one slice (a position's hard and soft copy), and one differentiable call with signed weights and a
statistics mask (a negative sample's statistics phase-exchanged).

* the torch passes against a per-sample reference: `LowRank(rank + 1)` with `A' = [A, 1]`, `B' = [B; C]` materialized a
  sample, the copies their own slices, the positive and negative samples' statistics from separate backwards exchanged
  by hand;
* the CUDA kernels (`kernels/c/lowrank_shared_rows.cu`) against the torch passes on the same circuit and inputs, at the
  default precision (fp16-rounded factors: the inputs pre-rounded so both evaluate one model) and at "fp32";
* the products of one child below the emissions (`multiply(inputs(...))`) left to the kernels, which read their values
  and store their flows through the children's node rows, against a circuit that runs the product layer's passes.
"""

import pytest
import torch

import pyjuice as juice
from pyjuice.nodes import inputs, multiply, summate, set_block_size
from pyjuice.nodes.distributions import LatentSoftEvidence
from pyjuice.parameterizations import LowRank, LowRankTerm
from pyjuice.parameterizations.lowrank import shared_rows
from pyjuice.layer.fused_children import element_children
import pyjuice.layer.kernels.autotune as autotune

LOG2E = 1.4426950408889634
N, K, S, RE, RT, BS = 32, 64, 3, 8, 4, 16
COUNTS = [2, 0, 13, 4]                                  # samples a block row (row 1 none; row 2 more than an item: QB 10)


def _chain(cb, alias, precision, tr_alias = False):
    """A chain of S positions, each emitting a hard and a soft copy of its slot; tied emissions and transitions (one
    slice of the "tr" group for all of them where `tr_alias`: the later layers' gradients added into the first's)."""
    rk_e, rk_t = (RE, RT) if cb else (RE + 1, RT + 1)
    with set_block_size(block_size = BS):
        first = {}

        def emission(var):
            leaf = multiply(inputs(var, num_node_blocks = K // BS, dist = LatentSoftEvidence()))
            if "em" not in first:
                first["em"] = summate(leaf, num_node_blocks = N // BS,
                                      parameterization = LowRank(rank = rk_e, child_log_prior = cb))
                return first["em"]
            return first["em"].duplicate(leaf, tie_params = True)
        hard, soft, tr = {}, {}, {}
        hard[S - 1], soft[S - 1] = emission(S - 1), emission(2 * S - 1)
        zs = multiply(hard[S - 1], soft[S - 1])
        for p in range(S - 2, -1, -1):
            if "tr" not in first:
                ns = first["tr"] = summate(zs, num_node_blocks = N // BS,
                                           parameterization = LowRank(rank = rk_t, child_log_prior = cb))
            else:
                ns = first["tr"].duplicate(zs, tie_params = True)
            tr[p] = ns
            hard[p], soft[p] = emission(p), emission(S + p)
            zs = multiply(hard[p], soft[p], ns)
        root = summate(zs, num_node_blocks = 1, block_size = 1)
    g = torch.Generator().manual_seed(1)
    first["em"].set_params(torch.rand(N, K, generator = g) + 0.05)
    first["tr"].set_params(torch.rand(N, N, generator = g) + 0.05)
    root.set_params(torch.rand(1, N, generator = g) + 0.05)
    pc = juice.compile(root, precision = precision)
    pc.to(torch.device("cuda:0"))
    if alias:
        pc.register_external_params_group("em", [(hard[p], soft[p]) for p in range(S)])
    else:
        pc.register_external_params_group("em", [hard[p] for p in range(S)] + [soft[p] for p in range(S)])
    pc.register_external_params_group("tr", [tuple(tr[p] for p in range(S - 1))] if tr_alias else [tr[p] for p in range(S - 1)])
    for layer in pc.input_layer_group:
        layer.add_missing_flows = lambda *a, **k: None
    return pc, first


def _inputs(rounded, tr_slices = S - 1):
    """The blocks' factors (fp16-rounded as the default precision's kernels round them where `rounded`), the samples'
    terms, the map of rows, the evidence (hard copies one slot, soft copies any), signed weights and the flow mask."""
    dev = torch.device("cuda:0")
    g = torch.Generator(device = dev).manual_seed(0)
    nblk, B = len(COUNTS), sum(COUNTS)
    rA = (lambda t: (t * LOG2E).half().float() / LOG2E) if rounded else (lambda t: t)
    rB = (lambda t: t.half().float()) if rounded else (lambda t: t)
    randn = lambda *shape: torch.randn(*shape, device = dev, generator = g)
    ts = (rA(randn(nblk, S * N, RE) * 0.5), rB(randn(nblk, S * RE, K) * 0.5), randn(B, S * K) - 1.0,
          rA(randn(nblk, tr_slices * N, RT) * 0.5), rB(randn(nblk, tr_slices * RT, N) * 0.5), randn(B, tr_slices * N) * 0.5)
    rows = torch.repeat_interleave(torch.arange(nblk, device = dev), torch.tensor(COUNTS, device = dev))
    rows = rows[torch.randperm(B, device = dev, generator = g)]        # (the samples of a row not contiguous)
    ev = torch.full((B, 2 * S, K), -1.0e4, device = dev)
    ev[torch.arange(B, device = dev)[:, None], torch.arange(S, device = dev)[None, :],
       torch.randint(0, K, (B, S), device = dev, generator = g)] = 0.0
    ev[:, S:, :] = randn(B, S, K) * 2.0
    w = torch.rand(B, device = dev, generator = g) + 0.5
    w[1::2] *= -1.0
    pmask = torch.ones(B, dtype = torch.bool, device = dev)
    pmask[::5] = False
    return ts, rows, ev, w, pmask


def _call(pc, ts, rows, ev, w, pmask):
    """One differentiable call: the log-likelihoods, the gradients, the statistics, the circuit's flows."""
    ts = [t.clone().requires_grad_(True) for t in ts]
    x = torch.zeros(ev.size(0), 2 * S, dtype = torch.long, device = ev.device)
    pc.init_param_flows(flows_memory = 0.0)
    ll = pc(x, external_params = {"em": tuple(ts[:3]), "tr": tuple(ts[3:])}, external_params_rows = rows,
            latent_evidence_logp = ev, differentiable = True, param_flows_mask = pmask)
    (ll.view(-1) * w).sum().backward()
    return dict(ll = ll.detach().clone(), grads = [t.grad.clone() for t in ts], pf = pc.param_flows.clone(),
                dn = pc.denom_param_flows.clone(), nf = pc.node_flows.clone(), ef = pc.element_flows.clone())


def _rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


def _stats(pc, ns, pf, dn):
    """A tied layer's F+ and F- (= theta W, its copies' W summed) as dense run-ordered vectors."""
    fs, fe = ns._param_flow_range
    Fm = ns.parameterization.materialize_denom_flows(ns, pc.params, dn, pc._denom_sources_of_ns[ns])
    return pf[fs:fe].double(), Fm.double()


def test_shared_rows_torch_matches_per_sample():
    shared_rows_enabled = shared_rows.ENABLED
    shared_rows.ENABLED = False
    try:
        pc, fn = _chain(True, True, "fp32")
        pr, fr = _chain(False, False, "fp32")
        ts, rows, ev, w, pmask = _inputs(False)
        new = _call(pc, ts, rows, ev, w, pmask)

        def ref_inputs(t):
            """`A' = [A, 1]`, `B' = [B; C]` a sample; the hard and the soft copies the same slices twice."""
            out = []
            for A, Bm, C, n_pos, rk in ((t[0], t[1], t[2], S, RE), (t[3], t[4], t[5], S - 1, RT)):
                B = C.size(0)
                Ab, Bb = A[rows].view(B, n_pos, -1, rk), Bm[rows].view(B, n_pos, rk, -1)
                A1 = torch.cat([Ab, torch.ones_like(Ab[..., :1])], -1).reshape(B, -1, rk + 1)
                B1 = torch.cat([Bb, C.view(B, n_pos, 1, -1)], 2).reshape(B, -1, Bb.size(-1))
                out.append((A1, B1))
            (A1, B1), (A2, B2) = out
            return {"em": (torch.cat([A1, A1], 1), torch.cat([B1, B1], 1)), "tr": (A2, B2)}

        tr_ = [t.clone().requires_grad_(True) for t in ts]
        x = torch.zeros(ev.size(0), 2 * S, dtype = torch.long, device = ev.device)
        ll_r = pr(x, external_params = ref_inputs(tr_), latent_evidence_logp = ev, differentiable = True)
        (ll_r.view(-1) * w).sum().backward()
        assert _rel(new["ll"].view(-1), ll_r.detach().view(-1)) < 1e-5
        for a, b in zip(new["grads"], [t.grad for t in tr_]):
            assert _rel(a, b) < 1e-4

        # the reference's statistics: positive and negative samples apart (plain backwards at |w|), exchanged by hand
        with torch.no_grad():
            ext = {k: tuple(t.detach() for t in v) for k, v in ref_inputs([t.detach() for t in tr_]).items()}
            stats = []
            for sel in (pmask & (w > 0), pmask & (w < 0)):
                pr.init_param_flows(flows_memory = 0.0)
                pr(x, external_params = ext, latent_evidence_logp = ev)
                pr.backward(x, ll_weights = (w.abs() * sel.float()), compute_param_flows = True, flows_memory = 1.0,
                            logspace_flows = True, latent_evidence_logp = ev)
                stats.append((pr.param_flows.clone(), pr.denom_param_flows.clone()))
        for key in ("em", "tr"):
            Fpn, Fmn = _stats(pc, fn[key], new["pf"], new["dn"])
            Fpp, Fmp = _stats(pr, fr[key], *stats[0])
            Fpq, Fmq = _stats(pr, fr[key], *stats[1])
            assert _rel(Fpn, Fpp + Fmq) < 1e-4
            assert _rel(Fmn, Fmp + Fpq) < 1e-4
    finally:
        shared_rows.ENABLED = shared_rows_enabled


@pytest.mark.parametrize("precision", ["auto", "fp32"])
@pytest.mark.parametrize("tr_alias", [False, True])
def test_shared_rows_kernels_match_torch(precision, tr_alias):
    """(tr_alias: the transitions read one slice -- every layer after the first adds its gradients into the first's)"""
    if not torch.cuda.is_available() or shared_rows._module() is None:
        pytest.skip("the shared-rows CUDA kernels are not available here")
    pc, _ = _chain(True, True, precision, tr_alias = tr_alias)
    ts, rows, ev, w, pmask = _inputs(precision != "fp32", tr_slices = 1 if tr_alias else S - 1)
    shared_rows_enabled = shared_rows.ENABLED
    try:
        shared_rows.ENABLED = True
        cu = _call(pc, ts, rows, ev, w, pmask)
        took = sum(1 for lg in pc.inner_layer_groups for layer in lg if layer.__dict__.get("_lr_shared") is not None)
        shared_rows.ENABLED = False
        th = _call(pc, ts, rows, ev, w, pmask)
    finally:
        shared_rows.ENABLED = shared_rows_enabled
    assert took > 0
    assert _rel(cu["ll"], th["ll"]) < 1e-5
    for i, (a, b) in enumerate(zip(cu["grads"], th["grads"])):
        # (dA, dB from G split hi + lo -- ~2^-22 of a probability -- and the factors' hi parts: at "fp32" dA keeps B's fp16
        #  rounding (log space), every other one fp32's; dC, an fp32 sum over the nodes)
        assert _rel(a, b) < (1e-3 if precision == "fp32" and i % 3 == 0 else 5e-5 if i % 3 == 1 else 1e-4), i
    assert _rel(cu["pf"], th["pf"]) < 1e-4
    assert _rel(cu["dn"], th["dn"]) < 1e-4
    for a, b in ((cu["nf"], th["nf"]), (cu["ef"], th["ef"])):
        fa, fb = torch.isfinite(a), torch.isfinite(b)
        assert bool((fa <= fb).all())                                   # (the kernels' finite flows the torch passes' too)
        assert float((a[fa] - b[fa]).abs().max()) < 1e-3
        assert not bool((fb & ~fa).any()) or float(b[fb & ~fa].max()) < -1.0e3     # (e^-1e4 there: 0 in fp32)


@pytest.mark.parametrize("kernels", [False, True])
def test_param_flows_weights_scale_free(kernels):
    """A loss scaled by c (a batch's normalizer) with `param_flows_weights` = the samples' own weights: the EM statistics
    (F+, F-, `_cum_flow`) those of the unscaled call, the gradients c times its; without them the statistics scale by c."""
    if kernels and (not torch.cuda.is_available() or shared_rows._module() is None):
        pytest.skip("the shared-rows CUDA kernels are not available here")
    pc, _ = _chain(True, True, "fp32")
    ts, rows, ev, w, pmask = _inputs(False)
    c = 1.0 / 4096
    shared_rows_enabled = shared_rows.ENABLED
    shared_rows.ENABLED = kernels
    try:
        def run(scale, weights):
            tg = [t.clone().requires_grad_(True) for t in ts]
            x = torch.zeros(ev.size(0), 2 * S, dtype = torch.long, device = ev.device)
            pc.init_param_flows(flows_memory = 0.0)
            pc._cum_flow = 0.0
            ll = pc(x, external_params = {"em": tuple(tg[:3]), "tr": tuple(tg[3:])}, external_params_rows = rows,
                    latent_evidence_logp = ev, differentiable = True, param_flows_mask = pmask,
                    **({} if weights is None else {"param_flows_weights": weights}))
            ((ll.view(-1) * w).sum() * scale).backward()
            return [t.grad.clone() for t in tg], pc.param_flows.clone(), pc.denom_param_flows.clone(), float(pc._cum_flow)
        g1, pf1, dn1, cf1 = run(1.0, None)
        gc, pfc, dnc, cfc = run(c, w)
        g0, pf0, dn0, cf0 = run(c, None)
    finally:
        shared_rows.ENABLED = shared_rows_enabled
    assert _rel(pfc, pf1) < 1e-5 and _rel(dnc, dn1) < 1e-5 and abs(cfc - cf1) <= 1e-6 * abs(cf1)
    for a, b in zip(gc, g1):
        assert _rel(a, b * c) < 1e-5
    assert _rel(pf0, pf1 * c) < 1e-5 and abs(cf0 - cf1 * c) <= 1e-6 * abs(cf1 * c)     # (the default: scaled with the loss)


@pytest.mark.parametrize("precision", ["auto", "fp32"])
def test_identity_products_fused_compute_the_unfused_bits(precision, monkeypatch):
    """The products of one child below the emission layers left to the shared-rows kernels (`stream_children` of width 1:
    `TensorCircuit._stream_fusion_groups`, `_stream_fusion_bk_groups`), which read their values and store their flows
    through the children's node rows (`shared_rows._node_rows`), the product layer's passes not launched -- against a
    circuit never fusing, over differentiable calls with a map of rows, signed weights and a statistics mask: the
    log-likelihoods and the node flows to the bit, the gradients and the statistics to their summation order (the
    kernels' atomics). The input nodes' flows excepted: a differentiable call's backward reads none of them
    (`keep_input_flows = False`), and once the emissions take their products over they leave them out
    (`SumParameterization.skips_child_flows`); the circuit that never fuses writes them."""
    if not torch.cuda.is_available() or shared_rows._module() is None:
        pytest.skip("the shared-rows CUDA kernels are not available here")
    real_pick = autotune.pick

    def pick(key, cands, bench, *a, **k):                  # (the decisions steered to the fused copies, after every
        if key[0] not in ("prod_stream_fusion", "prod_stream_fusion_bk"):     # candidate's trial has run)
            return real_pick(key, cands, bench, *a, **k)
        for c in cands:
            bench(c)
        return "fused"
    monkeypatch.setattr(autotune, "pick", pick)
    (pc, _), (p0, _) = _chain(True, True, precision), _chain(True, True, precision)
    p0._stream_fusion_groups = lambda *a, **k: frozenset()
    p0._stream_fusion_bk_groups = lambda *a, **k: frozenset()
    ts, rows, ev, w, pmask = _inputs(False)
    inner = torch.ones(pc.num_nodes, dtype = torch.bool, device = ev.device)
    for layer in pc.input_layer_group:
        inner[layer._output_ind_range[0]:layer._output_ind_range[1]] = False
    for step in range(3):
        a, b = _call(pc, ts, rows, ev, w, pmask), _call(p0, ts, rows, ev, w, pmask)
        assert torch.equal(a["ll"], b["ll"]) and torch.equal(a["nf"][inner], b["nf"][inner]), step
        for x, y in zip(a["grads"], b["grads"]):
            assert _rel(x, y) < 1e-5, step
        assert _rel(a["pf"], b["pf"]) < 1e-5 and _rel(a["dn"], b["dn"]) < 1e-5, step
    tables, B = element_children(pc), ev.size(0)
    for state in ("_stream_fusion_", "_stream_fusion_bk_"):
        fused = [v for key, v in pc.__dict__[state].items() if key[0] == B and isinstance(v, frozenset)]
        assert fused and any(tables[k][0].size(1) == 1 for k in fused[0]), state


@pytest.mark.parametrize("precision", ["auto", "fp32"])
def test_unread_input_flows_left_out(precision, monkeypatch):
    """A differentiable call's backward reads no input node's flow (`TensorCircuit.backward(keep_input_flows = False)`), and
    the emissions, which take the products of one child below them over, leave their children's flows out
    (`skip_child_flows`: the shared-rows kernels' lean backward) -- the log-likelihoods, the gradients, the statistics and
    every other node's flow as the same circuit's with them written (a direct backward, `keep_input_flows` True)."""
    if not torch.cuda.is_available() or shared_rows._module() is None:
        pytest.skip("the shared-rows CUDA kernels are not available here")
    real_pick = autotune.pick

    def pick(key, cands, bench, *a, **k):
        if key[0] not in ("prod_stream_fusion", "prod_stream_fusion_bk"):
            return real_pick(key, cands, bench, *a, **k)
        for c in cands:
            bench(c)
        return "fused"
    monkeypatch.setattr(autotune, "pick", pick)
    pc, _ = _chain(True, True, precision)
    ts, rows, ev, w, pmask = _inputs(False)
    inner = torch.ones(pc.num_nodes, dtype = torch.bool, device = ev.device)
    for layer in pc.input_layer_group:
        inner[layer._output_ind_range[0]:layer._output_ind_range[1]] = False
    for _ in range(2):                                          # (the second backward settles the fusions)
        a = _call(pc, ts, rows, ev, w, pmask)
    real_backward = type(pc).backward

    def keep(self, *args, **kwargs):                            # the same call, the input nodes' flows written
        kwargs["keep_input_flows"] = True
        return real_backward(self, *args, **kwargs)
    monkeypatch.setattr(type(pc), "backward", keep)
    b = _call(pc, ts, rows, ev, w, pmask)
    monkeypatch.setattr(type(pc), "backward", real_backward)
    c = _call(pc, ts, rows, ev, w, pmask)
    skipped = [layer for lg in pc.inner_layer_groups for layer in lg if layer.__dict__.get("_bk_skip_child_flows", False)]
    assert skipped, "the emissions told their children's flows are read by no one"
    for x, y in ((a, b), (c, b)):
        assert torch.equal(x["ll"], y["ll"]) and torch.equal(x["nf"][inner], y["nf"][inner])
        for g, h in zip(x["grads"], y["grads"]):
            assert _rel(g, h) < 1e-5
        assert _rel(x["pf"], y["pf"]) < 1e-5 and _rel(x["dn"], y["dn"]) < 1e-5
    lo, hi = pc.input_layer_group[0]._output_ind_range
    assert bool(torch.isfinite(b["nf"][lo:hi]).any())                       # (written where kept)
    assert not bool(torch.isfinite(c["nf"][lo:hi]).any())                   # (left at -inf where no one reads them)


@pytest.mark.parametrize("precision", ["auto", "fp32"])
def test_value_sources_leave_the_input_layer_unrun(precision, monkeypatch):
    """A differentiable forward keeps no input node's value (`keep_input_values`: False by default there): once the fusion
    of the products of one child is settled, the `LatentSoftEvidence` layer is not run and the emissions read its evidence
    (`Distribution.value_source`, `TensorCircuit._value_sources`) -- the log-likelihoods and every other node's value bit
    for bit, the gradients and the statistics as a forward that runs the layer (`keep_input_values = True`), its rows nan
    from the forward on: read by no one. The same through the torch passes (the shared-rows kernels off: the products'
    values formed from the source, `form_elements_source`). A plain forward runs the layer."""
    if not torch.cuda.is_available() or shared_rows._module() is None:
        pytest.skip("the shared-rows CUDA kernels are not available here")
    real_pick = autotune.pick

    def pick(key, cands, bench, *a, **k):
        if key[0] not in ("prod_stream_fusion", "prod_stream_fusion_bk"):
            return real_pick(key, cands, bench, *a, **k)
        for c in cands:
            bench(c)
        return "fused"
    monkeypatch.setattr(autotune, "pick", pick)
    pc, _ = _chain(True, True, precision)
    ts, rows, ev, w, pmask = _inputs(False)
    leaf = [layer for layer in pc.input_layer_group if isinstance(layer.dist, LatentSoftEvidence)][0]
    lo, hi = leaf._output_ind_range
    other = torch.ones(pc.num_nodes, dtype = torch.bool, device = ev.device)
    other[lo:hi] = False
    runs = [0]
    real_forward = leaf.forward

    def counted(*a, **k):
        runs[0] += 1
        return real_forward(*a, **k)
    leaf.forward = counted
    x = torch.zeros(ev.size(0), 2 * S, dtype = torch.long, device = ev.device)

    def call(keep, poison):
        ts_ = [t.clone().requires_grad_(True) for t in ts]
        pc.init_param_flows(flows_memory = 0.0)
        ll = pc(x, external_params = {"em": tuple(ts_[:3]), "tr": tuple(ts_[3:])}, external_params_rows = rows,
                latent_evidence_logp = ev, differentiable = True, param_flows_mask = pmask, keep_input_values = keep)
        nm = pc.node_mars.clone()
        if poison:
            pc.node_mars[lo:hi] = float("nan")
        (ll.view(-1) * w).sum().backward()
        return dict(ll = ll.detach().clone(), nm = nm, grads = [t.grad.clone() for t in ts_], pf = pc.param_flows.clone(),
                    dn = pc.denom_param_flows.clone())

    for _ in range(3):                                          # (the second forward settles the products' fusion)
        call(True, False)
    for kernels in (True, False):
        monkeypatch.setattr(shared_rows, "ENABLED", kernels)
        n = runs[0]
        a = call(None, True)
        assert runs[0] == n, "a differentiable forward: the input layer left unrun"
        with pytest.raises(RuntimeError, match = "keep_input_values"):      # (a draw would read the rows left unwritten)
            juice.queries.sample(pc, conditional = True)
        b = call(True, False)
        assert runs[0] == n + 1
        assert torch.equal(a["ll"], b["ll"]) and torch.equal(a["nm"][other], b["nm"][other])
        for g, h in zip(a["grads"], b["grads"]):
            assert bool(torch.isfinite(g).all()) and _rel(g, h) < 1e-5
        assert _rel(a["pf"], b["pf"]) < 1e-5 and _rel(a["dn"], b["dn"]) < 1e-5
    n = runs[0]
    with torch.no_grad():
        pc(x, external_params = {"em": tuple(ts[:3]), "tr": tuple(ts[3:])}, external_params_rows = rows,
           latent_evidence_logp = ev)
    assert runs[0] == n + 1, "a plain forward runs it"


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU")
@pytest.mark.parametrize("precision", ["auto", "fp32"])
@pytest.mark.parametrize("child_log_prior", [False, True])
def test_node_vectors_given_the_same_tensors_change_no_other_call(precision, child_log_prior, monkeypatch):
    """Node vectors of a layer given the same tensors are one family of the kernels', its members together: the order the
    layer's children's rows are read in is the call's. Calls where the first and the last emission share theirs, between
    calls where none do or two neighbours do: each call's values and conditionals are the torch passes'."""
    V, B, C = 5, 8, 6
    if shared_rows._module() is None:
        pytest.skip("the CUDA module did not build")
    from pyjuice.nodes.distributions import Categorical
    from pyjuice.parameterizations import LowRankTerm
    kw = dict(terms = (LowRankTerm(4), LowRankTerm(4)), child_log_prior = child_log_prior)      # (the shared-rows kernels')
    torch.manual_seed(0)
    with set_block_size(block_size = BS):
        emit, below = {}, None
        for t in range(V - 1, -1, -1):
            leaf = multiply(inputs(t, num_node_blocks = N // BS, dist = Categorical(num_cats = C)))
            emit[t] = emit[V - 1].duplicate(leaf, tie_params = True) if emit else \
                summate(leaf, num_node_blocks = N // BS, parameterization = LowRank(**kw))
            here = multiply(emit[t]) if below is None else multiply(emit[t], below)
            below = summate(here, num_node_blocks = N // BS) if t > 0 else None
        root = summate(here, num_node_blocks = 1, block_size = 1)
    root.init_parameters(perturbation = 2.0)
    pc = juice.compile(root, verbose = False, precision = precision).to("cuda:0")
    g = torch.Generator(device = "cuda:0").manual_seed(1)
    # (factors rounded to fp16, the prior's as the kernels round it: at the default precision both evaluate one model)
    own = {t: tuple(torch.randn(sh, device = "cuda:0", generator = g).mul(0.5).half().float()
                    for sh in emit[t].parameterization.tensor_shapes(emit[t], B)) for t in emit}
    x = torch.randint(0, C, (B, V), device = "cuda:0", generator = g)
    miss = torch.rand(B, V, device = "cuda:0", generator = g) < 0.4
    families = []
    grouped = shared_rows._families
    monkeypatch.setattr(shared_rows, "_families",
                        lambda *a: families.append([len(f) for f in grouped(*a)]) or grouped(*a))

    def answers(shared):
        given = {emit[t]: own[min(shared) if t in shared else t] for t in emit}
        return [juice.queries.marginal(pc, data = x, missing_mask = miss, sum_external_params = given).detach(),
                juice.queries.conditional(pc, data = x, missing_mask = miss, target_vars = [0, 2, 4],
                                          sum_external_params = given)]

    calls = [(), (0, 4), (), (1, 2), (0, 4), (0, 3), ()]
    got = [answers(shared) for shared in calls]
    assert any(2 in f for f in families) and any(max(f) == 1 for f in families)
    monkeypatch.setattr(shared_rows, "ENABLED", False)
    for shared, (m, c) in zip(calls, got):
        wm, wc = answers(shared)
        assert torch.allclose(m, wm, atol = 2e-2 if precision == "auto" else 1e-4), (shared, float((m - wm).abs().max()))
        assert torch.allclose(c, wc, atol = 5e-3 if precision == "auto" else 1e-5), (shared, float((c - wc).abs().max()))


def _mixing_chain(kc, precision, table = None, emissions = None):
    """The chain of `anemone.ChainSR` (Codpular's head), small: emissions over the products of one input each
    (`LatentSoftEvidence`, ``kc`` children: one chunk of the kernels' at 64, three at 192), transitions over the products of
    one child -- a branch sum of the position's soft emission and its hard emission times the transition below, fixed
    weights -- tied, `child_log_prior` both; a position's hard and soft emission one slice. `table`: the emissions' stored
    weights `[N, kc]`; `emissions`: their parameterization (one pair of factors of rank RE)"""
    from pyjuice.nodes import structural_properties
    with set_block_size(block_size = BS):
        first = {}

        def emission(var):
            leaf = multiply(inputs(var, num_node_blocks = kc // BS, dist = LatentSoftEvidence()))
            if "em" not in first:
                first["em"] = summate(leaf, num_node_blocks = N // BS,
                                      parameterization = emissions or LowRank(rank = RE, child_log_prior = True))
                return first["em"]
            return first["em"].duplicate(leaf, tie_params = True)
        hard, soft, tr, br = {}, {}, {}, []
        soft[S] = emission(2 * S - 2)
        zs = multiply(soft[S])
        nb = N // BS
        eid = torch.stack([torch.arange(nb).repeat(2), torch.arange(2 * nb)])
        for p in range(S - 1, -1, -1):
            if "tr" not in first:
                ns = first["tr"] = summate(zs, num_node_blocks = nb,
                                           parameterization = LowRank(rank = RT, child_log_prior = True))
            else:
                ns = first["tr"].duplicate(zs, tie_params = True)
            tr[p] = ns
            if p >= 1:
                hard[p], soft[p] = emission(p - 1), emission(S - 1 + p - 1)
                with structural_properties(allow_nonsmooth = True):
                    b_ = summate(multiply(soft[p]), multiply(hard[p], ns), num_node_blocks = nb, edge_ids = eid)
                br.append((b_, p))
                zs = multiply(b_)
            else:
                zs = multiply(ns)
        root = summate(zs, num_node_blocks = 1, block_size = 1)
    g = torch.Generator().manual_seed(1)
    drawn = torch.rand(N, kc, generator = g) + 0.05
    first["em"].set_params(drawn if table is None else table)
    first["tr"].set_params(torch.rand(N, N, generator = g) + 0.05)
    i_ = torch.arange(N)
    for b_, p in br:
        mix = torch.zeros(N, 2 * N)
        mix[i_, i_] = 1.0 / (S - p + 1)
        mix[i_, N + i_] = 1.0 - 1.0 / (S - p + 1)
        b_.set_params(mix, normalize = False)
    root.set_params(torch.rand(1, N, generator = g) + 0.05)
    pc = juice.compile(root, precision = precision)
    pc.to(torch.device("cuda:0"))
    pc.register_external_params_group("em", [(hard[p], soft[p]) for p in range(1, S)] + [soft[S]])
    pc.register_external_params_group("tr", [tr[p] for p in range(S)])
    return pc


def _mixing_inputs(kc, rounded, mapped = True, counts = (2, 0, 11, 2)):
    """`_inputs` for `_mixing_chain`: the blocks' factors, the samples' priors, the map of rows, the evidence (S - 1 hard, S soft),
    signed weights and a mask of the statistics; `mapped` False: a row a sample, no map. `counts` as `COUNTS`: under 16 samples
    in all, for the chain's plain sums -- its branches' -- to compute in fp32 at "auto" too. From 16 on their products are bf16,
    a step of which (to 8e-3 of a value) a last digit's difference between two passes may flip."""
    dev = torch.device("cuda:0")
    g = torch.Generator(device = dev).manual_seed(0)
    B = sum(counts)
    n = len(counts) if mapped else B
    randn = lambda *shape: torch.randn(*shape, device = dev, generator = g)
    rA = (lambda t: (t * LOG2E).half().float() / LOG2E) if rounded else (lambda t: t)
    rB = (lambda t: t.half().float()) if rounded else (lambda t: t)
    ts = [rA(randn(n, S * N, RE) * 0.5), rB(randn(n, S * RE, kc) * 0.5), randn(B, S * kc) - 1.0,
          rA(randn(n, S * N, RT) * 0.5), rB(randn(n, S * RT, N) * 0.5), randn(B, S * N) * 0.5]
    rows = None
    if mapped:
        rows = torch.repeat_interleave(torch.arange(n, device = dev), torch.tensor(counts, device = dev))
        rows = rows[torch.randperm(B, device = dev, generator = g)]
    ev = torch.full((B, 2 * S - 1, kc), -1.0e4, device = dev)
    ev[torch.arange(B, device = dev)[:, None], torch.arange(S - 1, device = dev)[None, :],
       torch.randint(0, kc, (B, S - 1), device = dev, generator = g)] = 0.0
    ev[:, S - 1:, :] = randn(B, S, kc) * 2.0
    w = torch.rand(B, device = dev, generator = g) + 0.5
    w[1::2] *= -1.0
    pmask = torch.ones(B, dtype = torch.bool, device = dev)
    pmask[::5] = False
    return ts, rows, ev, w, pmask


@pytest.mark.parametrize("precision", ["auto", "fp32"])
@pytest.mark.parametrize("kc", [64, 192])
def test_children_read_in_place_compute_the_tables_bits(precision, kc, monkeypatch):
    """The shared-rows forward reading its children's values in place and writing their table `U` as it goes
    (`shared_rows.DIRECT`: the emissions' evidence through `Distribution.value_source`, a run of a sample's row -- one
    chunk of children, or several: the largest values found first --, the transitions' children through their rows: one
    chunk), and the backward of a layer of one chunk in one launch (`shared_rows.ONE_LAUNCH`: its node terms and rows'
    bounds made by the backward kernel, dA first written by it), against both off (the table made first by
    `sr_em_kernel`; `sr_bw_init_kernel` and `sr_terms_kernel` before the backward), on Codpular's chain over
    differentiable calls with a map of rows, signed weights and a statistics mask: the log-likelihoods and every inner
    node's value and flow to the bit, the gradients and the statistics to their summation order (the kernels' atomics).
    Every way chosen where it should be."""
    if not torch.cuda.is_available() or shared_rows._module() is None:
        pytest.skip("the shared-rows CUDA kernels are not available here")
    real_pick = autotune.pick

    def pick(key, cands, bench, *a, **k):
        if key[0] not in ("prod_stream_fusion", "prod_stream_fusion_bk"):
            return real_pick(key, cands, bench, *a, **k)
        for c in cands:
            bench(c)
        return "fused"
    monkeypatch.setattr(autotune, "pick", pick)
    real_direct, modes = shared_rows._direct, []
    monkeypatch.setattr(shared_rows, "_direct", lambda *a: modes.append(real_direct(*a)) or modes[-1])
    real_mod, ones = shared_rows._module(), []

    class _Rec:                                                 # (the backward's launches: one or three)
        def __getattr__(self, k):
            return getattr(real_mod, k)

        def sr_backward(self, *a, **k):
            ones.append(bool(k.get("one", False)))
            return real_mod.sr_backward(*a, **k)
    monkeypatch.setattr(shared_rows, "_module", lambda: _Rec())
    pc = _mixing_chain(kc, precision)
    ts, rows, ev, w, pmask = _mixing_inputs(kc, False, counts = COUNTS)
    inner = torch.ones(pc.num_nodes, dtype = torch.bool, device = ev.device)
    for layer in pc.input_layer_group:
        inner[layer._output_ind_range[0]:layer._output_ind_range[1]] = False
    x = torch.zeros(ev.size(0), 2 * S - 1, dtype = torch.long, device = ev.device)

    def call():
        tg = [t.clone().requires_grad_(True) for t in ts]
        pc.init_param_flows(flows_memory = 0.0)
        ll = pc(x, external_params = {"em": tuple(tg[:3]), "tr": tuple(tg[3:])}, external_params_rows = rows,
                latent_evidence_logp = ev, differentiable = True, param_flows_mask = pmask)
        nm = pc.node_mars.clone()
        (ll.view(-1) * w).sum().backward()
        return dict(ll = ll.detach().clone(), nm = nm, nf = pc.node_flows.clone(), grads = [t.grad.clone() for t in tg],
                    pf = pc.param_flows.clone(), dn = pc.denom_param_flows.clone())

    for _ in range(3):                                          # (the fusions settled: the evidence read in place)
        call()
    for step in range(2):
        modes.clear(); ones.clear()
        monkeypatch.setattr(shared_rows, "DIRECT", True)
        monkeypatch.setattr(shared_rows, "ONE_LAUNCH", True)
        a = call()
        taken, one_taken = set(modes), set(ones)
        modes.clear(); ones.clear()
        monkeypatch.setattr(shared_rows, "DIRECT", False)
        monkeypatch.setattr(shared_rows, "ONE_LAUNCH", False)
        b = call()
        assert {1, 2} <= taken, taken                           # (the emissions: a source's runs; the transitions: rows)
        assert True in one_taken and set(modes) == {0} and set(ones) == {False}, (one_taken, modes, ones)
        assert torch.equal(a["ll"], b["ll"]) and torch.equal(a["nm"][inner], b["nm"][inner]), step
        assert torch.equal(a["nf"][inner], b["nf"][inner]), step
        for i, (u, v) in enumerate(zip(a["grads"], b["grads"])):
            assert bool(torch.isfinite(u).all()) and _rel(u, v) < 1e-5, (step, i, _rel(u, v))
        assert _rel(a["pf"], b["pf"]) < 1e-5 and _rel(a["dn"], b["dn"]) < 1e-5, step


@pytest.mark.parametrize("precision", ["auto", "fp32"])
@pytest.mark.parametrize("kc", [64, 192])
def test_a_row_of_vanishing_flows(precision, kc, monkeypatch):
    """A row whose samples all but rule the chain's lower positions out: its flows there under 2^-130, where the scale that puts
    a row's largest at fp16's top is past fp32. Its gradients, like the others', are the torch passes' -- nothing, there -- and
    finite."""
    if not torch.cuda.is_available() or shared_rows._module() is None:
        pytest.skip("the shared-rows CUDA kernels are not available here")
    pc = _mixing_chain(kc, precision)
    ts, rows, ev, w, pmask = _mixing_inputs(kc, precision == "auto")
    ev[rows == 3, 0] -= 100.0                                   # (the token the top position observes)
    x = torch.zeros(ev.size(0), 2 * S - 1, dtype = torch.long, device = ev.device)

    def run(kernels, one = True):
        monkeypatch.setattr(shared_rows, "ENABLED", kernels)
        monkeypatch.setattr(shared_rows, "ONE_LAUNCH", one)
        tg = [t.clone().requires_grad_(True) for t in ts]
        pc.init_param_flows(flows_memory = 0.0)
        ll = pc(x, external_params = {"em": tuple(tg[:3]), "tr": tuple(tg[3:])}, external_params_rows = rows,
                latent_evidence_logp = ev, differentiable = True, param_flows_mask = pmask)
        (ll.view(-1) * w).sum().backward()
        return ll.detach().clone(), [t.grad for t in tg], pc.param_flows.clone(), pc.denom_param_flows.clone()

    ref = run(False)
    for p in (1, 2):                                            # (the transitions below that token)
        lo, hi = pc.external_params_groups["tr"][0][p]._output_ind_range
        assert float(pc.node_flows[lo:hi][:, rows == 3].max()) * LOG2E < -130.0
    for one in (True, False):
        got = run(True, one)
        assert _rel(got[0], ref[0]) < 1e-5
        for i, (a, b) in enumerate(zip(got[1], ref[1])):
            assert bool(torch.isfinite(a).all()), i
            assert _rel(a, b) < (1e-3 if precision == "fp32" and i % 3 == 0 else 1e-4), (i, _rel(a, b))
        assert float(got[1][3][3, N:].abs().max()) < 1e-30 and float(got[1][4][3, RT:].abs().max()) < 1e-30
        assert _rel(got[2], ref[2]) < 1e-4 and _rel(got[3], ref[3]) < 1e-4


@pytest.mark.parametrize("precision", ["auto", "fp32"])
@pytest.mark.parametrize("kc", [64, 192])
@pytest.mark.parametrize("form", ["pair", "terms"])
def test_children_far_under_a_rows_best(form, kc, precision, monkeypatch):
    """Samples whose children all score far under the best of their row: further than fp32 holds of the two factors the forward
    sums the products of (118 nats), and than the largest prior and evidence at which the backward still looks (300). Every node's
    value, the gradients of every row and sample and the statistics as the torch passes', which sum in log space. The emissions'
    scores one pair of factors, or two terms, the first's columns shared by all children from `cut` on (Codpular's). A fifth of
    the emissions' table is zeros, so that a sum may have no term at all -- -inf then, in both -- beside one whose terms are small.

    A row's hot children (every 7th; the transitions' states likewise) score 0, 140 or 450 nats over the others. Its samples:
    0  the hot children ruled out by the prior;
    1  by the evidence: the prior's own sum, the denominator, has them;
    2  all but one of them by the prior, and that one's seven neighbours: it carries the sums, though the prior has it `gap - 50`
       nats under the cold children;
    3  the same by the evidence;
    4  the one child observed is one that no node emits: the others, at -600, carry what there is.
    The children a position does not observe are at -1e4 in half of the samples, at -inf in the others."""
    if not torch.cuda.is_available() or shared_rows._module() is None:
        pytest.skip("the shared-rows CUDA kernels are not available here")
    unseen, inf, half, cut = 3, float("inf"), RE // 2, 13
    g = torch.Generator().manual_seed(8)
    table = (torch.rand(N, kc, generator = g) + 0.05) * (torch.rand(N, kc, generator = g) > 0.2)
    table[:, unseen] = 0.0
    pc = _mixing_chain(kc, precision, table, None if form == "pair" else LowRank(
        terms = (LowRankTerm(half, child_columns = [min(j, cut - 1) for j in range(kc)]), LowRankTerm(half)), child_log_prior = True))
    ts, rows, ev, w, pmask = _mixing_inputs(kc, precision == "auto", counts = (5, 0, 5, 5))
    dev, B = ev.device, ev.size(0)
    gaps = torch.tensor([0.0, 0.0, 140.0, 450.0], device = dev)
    kind = torch.empty(B, dtype = torch.long, device = dev)
    for r in (0, 2, 3):
        kind[rows == r] = torch.arange(5, device = dev)
    hot, near = torch.arange(kc, device = dev) % 7 == 0, torch.arange(kc, device = dev) // 8 == 3
    hot_z = torch.arange(N, device = dev) % 7 == 0
    for A, Bm, rank, far in ((ts[0], ts[1], RE, hot), (ts[3], ts[4], RT, hot_z)):
        A[:, :, rank // 2] = gaps[:, None]                      # (fp16 numbers in bits too, or rounded so by the kernels)
        Bm[:, rank // 2::rank] = far.float()
    if precision == "auto":
        ts[0], ts[3] = ((t * LOG2E).half().float() / LOG2E for t in (ts[0], ts[3]))
    C, Cz = ts[2].view(B, S, kc), ts[5].view(B, S, N)
    down = (gaps[rows] - 50.0).clamp_min(0.0)

    def one_hot(t, b):                                          # t [..., kc]: the hot child of the eight, down; cold ones elsewhere
        t[..., near & hot] -= down[b]
        t[..., near ^ hot] = -inf
    for b in range(B):
        k, seen = int(kind[b]), ev[b, :S - 1].argmax(1)
        seen = torch.where(hot[seen] | near[seen] | (seen == unseen), torch.full_like(seen, 5), seen)
        ev[b, :S - 1] = -600.0 if k == 4 else -inf if b % 2 else -1.0e4
        ev[b, torch.arange(S - 1, device = dev), torch.full_like(seen, unseen) if k == 4 else seen] = 0.0
        if k == 0:
            C[b, :, hot], Cz[b, :, hot_z] = -inf, -inf
        elif k == 1:
            ev[b, S - 1:, hot] = -inf
        elif k == 2:
            one_hot(C[b], b)
        elif k == 3:
            one_hot(ev[b, S - 1:], b)
            ev[b, :S - 1, near & hot] = -down[b]
    if form == "terms":
        A, Bm = ts[0], ts[1].view(len(gaps), S, RE, kc)
        ts[:2] = [A[:, :, :half].contiguous(), Bm[:, :, :half, :cut].flatten(1, 2).contiguous(),
                  A[:, :, half:].contiguous(), Bm[:, :, half:].flatten(1, 2).contiguous()]
    x = torch.zeros(B, 2 * S - 1, dtype = torch.long, device = dev)
    inner = torch.ones(pc.num_nodes, dtype = torch.bool, device = dev)
    for layer in pc.input_layer_group:
        inner[layer._output_ind_range[0]:layer._output_ind_range[1]] = False

    def run(kernels, one_pass = True):
        monkeypatch.setattr(shared_rows, "ENABLED", kernels)
        monkeypatch.setattr(shared_rows, "DIRECT", one_pass)
        monkeypatch.setattr(shared_rows, "ONE_LAUNCH", one_pass)
        tg = [t.clone().requires_grad_(True) for t in ts]
        pc.init_param_flows(flows_memory = 0.0)
        ll = pc(x, external_params = {"em": tuple(tg[:-3]), "tr": tuple(tg[-3:])}, external_params_rows = rows,
                latent_evidence_logp = ev, differentiable = True, param_flows_mask = pmask)
        values = pc.node_mars[inner].clone()
        (ll.view(-1) * w).sum().backward()
        return ll.detach().view(-1).clone(), values, [t.grad for t in tg], pc.param_flows.clone(), pc.denom_param_flows.clone()

    ref = run(False)
    assert bool(torch.isfinite(ref[0]).all()) and float(ref[0][(rows == 3) & (kind == 1)]) < -400.0
    assert bool((ref[1] == -inf).any())                         # (nodes with no term, in samples that are possible)
    # (at "auto" the chain's plain sums round their products to bf16: a step of it is up to 8e-3 of a value)
    tol = 2e-2 if precision == "auto" else 5e-3
    for one_pass in (True, True, False):                        # (twice: the evidence read in place from the second on)
        got = run(True, one_pass)
        assert float((got[0] - ref[0]).abs().max()) < tol, (got[0] - ref[0], rows, kind)
        off = (got[1] - ref[1]).abs()
        off[got[1] == ref[1]] = 0.0                             # (-inf in both)
        assert float(off.max()) < tol, (off.max(0).values, rows, kind)
        # a row or a sample at a time, against its own largest (a sample's prior's: 0 where it leaves one child to carry all)
        for i, (a, b) in enumerate(zip(got[2], ref[2])):
            a, b = a.view(a.size(0), -1), b.view(b.size(0), -1)
            e = (a - b).abs().amax(1) / b.abs().amax(1).clamp_min(0.1 if a.size(0) == B else 1e-20)
            assert bool(torch.isfinite(a).all()) and float(e.max()) < 5e-3, (i, e, rows, kind)
        assert _rel(got[3], ref[3]) < 1e-3 and _rel(got[4], ref[4]) < 1e-3


@pytest.mark.parametrize("kc", [64, 192])
@pytest.mark.parametrize("form", ["pair", "terms"])
def test_random_sums_of_every_spread(form, kc, monkeypatch):
    """Sums of 64 nodes, two copies on one slice, whose factors, priors and evidence have random scales and leave random shares of
    the children: from one bit to thousands between a row's best score and what a sample has of it. The values and the gradients
    of a differentiable call by the kernels against float64's.

    A node has three sums -- its denominator, over the prior, and either copy's, over the evidence too --, and the forward makes
    again those over 86 bits under the row's best score and their own vector's best: every combination of them occurs."""
    if not torch.cuda.is_available() or shared_rows._module() is None:
        pytest.skip("the shared-rows CUDA kernels are not available here")
    dev, M, k, nr, B, inf = torch.device("cuda:0"), 64, 8, 24, 160, float("inf")
    cols = [min(j, 12) for j in range(kc)]
    with set_block_size(block_size = 16):
        leaf = lambda v: multiply(inputs(v, num_node_blocks = kc // 16, dist = LatentSoftEvidence()))
        a = summate(leaf(0), num_node_blocks = M // 16, parameterization = LowRank(rank = 2 * k, child_log_prior = True) if form == "pair"
                    else LowRank(terms = (LowRankTerm(k, child_columns = cols), LowRankTerm(k)), child_log_prior = True))
        b = a.duplicate(leaf(1), tie_params = True)
        root = summate(multiply(a, b), num_node_blocks = 1, block_size = 1)
    a.set_params(torch.rand(M, kc, generator = torch.Generator().manual_seed(1)) + 0.05)
    pc = juice.compile(root, precision = "fp32", verbose = False).to(dev)
    pc.register_external_params_group("s", [(a, b)])
    theta, over = (pc.get_node_params(ns, as_matrix = True).double().log() for ns in (a, pc.root_ns))
    monkeypatch.setattr(shared_rows, "ENABLED", True)
    seen, lse, col = torch.zeros(8, dtype = torch.bool, device = dev), torch.logsumexp, torch.tensor(cols, device = dev)
    for seed in range(8):
        g = torch.Generator(device = dev).manual_seed(seed)
        rand, randn = (lambda *n: torch.rand(*n, device = dev, generator = g)), (lambda *n: torch.randn(*n, device = dev, generator = g))
        some = lambda t: t.masked_fill((rand(*t.shape) < rand(*t.shape[:-1], 1)) & (torch.arange(kc, device = dev) != 8), -inf)
        rows, w = torch.randint(0, nr, (B,), device = dev, generator = g), randn(B)
        A, Bm = randn(nr, M, 2 * k) * 10.0 ** (1.7 * rand(nr, 1, 1) - 0.7), randn(nr, 2 * k, kc) * (1.0 + 3.0 * rand(nr, 1, 1))
        C, ev = some(randn(B, kc) * 10.0 ** (1.5 * rand(B, 1))), some(randn(B, 2, kc) * 10.0 ** (1.5 * rand(B, 2, 1) - 0.3))
        ts = [A, Bm, C] if form == "pair" else [A[:, :, :k], Bm[:, :k, :13], A[:, :, k:], Bm[:, k:], C]
        # float64
        td = [t.double().requires_grad_(True) for t in ts]
        score = td[0][rows] @ td[1][rows] if form == "pair" else td[0][rows] @ td[1][rows][:, :, col] + td[2][rows] @ td[3][rows]
        L = theta + score + td[-1][:, None]
        z = lse(L, 2)
        both = torch.stack([lse(L + ev[:, v].double()[:, None], 2) for v in (0, 1)])
        want = both - z
        ll = lse(over + want.sum(0), 1)
        ok = torch.isfinite(ll)
        (ll[ok] * w.double()[ok]).sum().backward()
        with torch.no_grad():
            best = (theta + score).amax(2)
            tops = torch.stack([C, C + ev[:, 0], C + ev[:, 1]]).double().amax(2)[:, :, None]
            low = (best + tops - torch.cat([z[None], both])) * LOG2E > 86.0
            seen[(low[0] + 2 * low[1] + 4 * low[2]).unique()] = True
        # the kernels
        for _ in range(2):                                      # (the evidence read in place from the second call on)
            tg = [t.contiguous().clone().requires_grad_(True) for t in ts]
            got = pc(torch.zeros(B, 2, dtype = torch.long, device = dev), external_params = {"s": tuple(tg)}, external_params_rows = rows,
                     latent_evidence_logp = ev, differentiable = True)
            values = torch.stack([pc.node_mars[ns._output_ind_range[0]:ns._output_ind_range[1]].t() for ns in (a, b)]).double()
            (got.view(-1)[ok] * w[ok]).sum().backward()
            off = (values - want).abs()
            off[values == want] = 0.0                           # (-inf in both)
            assert float(off.max()) < 5e-3, (seed, int((off >= 5e-3).sum()), low[:, (off.amax(0) >= 5e-3)].int())
            for i, (p, q) in enumerate(zip(tg, td)):
                assert _rel(p.grad, q.grad) < 2e-3, (seed, i, _rel(p.grad, q.grad))
    assert bool(seen.all()), seen


@pytest.mark.parametrize("kernels", [False, True])
@pytest.mark.parametrize("wants", ["em", "tr", "one node"])
def test_gradients_of_some_tensors_alone(kernels, wants):
    """A differentiable call through a map of rows in which only some of the tensors require gradients: theirs, the
    log-likelihoods and the statistics as where all of them do -- the others get none, and nothing is written for them
    where the circuit's own gradient buffer, laid out at the rows' batch, has no room (`child_log_prior`'s slot, by
    sample). "one node": the transitions given by node, one alone requiring its own (its layer beside others that do
    not; the emissions likewise in one layer of a hard and a soft copy a position)."""
    if kernels and (not torch.cuda.is_available() or shared_rows._module() is None):
        pytest.skip("the shared-rows CUDA kernels are not available here")
    pc, _ = _chain(True, True, "fp32")
    ts, rows, ev, w, pmask = _inputs(False)
    x = torch.zeros(ev.size(0), 2 * S, dtype = torch.long, device = ev.device)

    def run(want):
        """`want`: the tensors' indices that require gradients; the last position's emission, by node, those of its own."""
        tg = [t.clone().requires_grad_(i in want) for i, t in enumerate(ts)]
        pc.init_param_flows(flows_memory = 0.0)
        ll = pc(x, external_params = {"em": tuple(tg[:3]), "tr": tuple(tg[3:])}, external_params_rows = rows,
                latent_evidence_logp = ev, differentiable = True, param_flows_mask = pmask)
        (ll.view(-1) * w).sum().backward()
        return ll.detach().clone(), [t.grad for t in tg], pc.param_flows.clone(), pc.denom_param_flows.clone()

    def by_node(want):
        """Every node its own tensors (slices of the groups'), those of `want` alone requiring gradients."""
        em, tr = pc.external_params_groups["em"][0], pc.external_params_groups["tr"][0]
        hard, soft = em[0::2], em[1::2]                         # (the group's entries: a position's two copies)
        ext, leaves = {}, {}
        for p in range(S):
            for ns in (hard[p], soft[p]):
                own = (ts[0][:, p * N:(p + 1) * N], ts[1][:, p * RE:(p + 1) * RE], ts[2][:, p * K:(p + 1) * K])
                ext[ns] = leaves[("em", p, ns is soft[p])] = tuple(
                    t.contiguous().clone().requires_grad_(("em", p, ns is soft[p]) in want) for t in own)
        for p in range(S - 1):
            own = (ts[3][:, p * N:(p + 1) * N], ts[4][:, p * RT:(p + 1) * RT], ts[5][:, p * N:(p + 1) * N])
            ext[tr[p]] = leaves[("tr", p, False)] = tuple(t.contiguous().clone().requires_grad_(("tr", p, False) in want)
                                                          for t in own)
        pc.init_param_flows(flows_memory = 0.0)
        ll = pc(x, external_params = ext, external_params_rows = rows, latent_evidence_logp = ev, differentiable = True,
                param_flows_mask = pmask)
        (ll.view(-1) * w).sum().backward()
        return ll.detach().clone(), {key: [t.grad for t in leaves[key]] for key in leaves}, pc.param_flows.clone(), \
            pc.denom_param_flows.clone()

    shared_rows_enabled = shared_rows.ENABLED
    shared_rows.ENABLED = kernels
    try:
        if wants == "one node":
            every = {("em", p, soft) for p in range(S) for soft in (False, True)} | {("tr", p, False) for p in range(S - 1)}
            want = {("em", 1, True), ("tr", 0, False)}
            full, some = by_node(every), by_node(want)
            pairs = [(some[1][key], full[1][key], key in want) for key in every]
        else:
            want = {0, 1, 2} if wants == "em" else {3, 4, 5}
            full, some = run(set(range(6))), run(want)
            pairs = [([some[1][i]], [full[1][i]], i in want) for i in range(6)]
            pc.external_params_grad.fill_(7.0)                  # (the circuit's gradient buffer: written by no pass)
            run(want)
            assert bool((pc.external_params_grad == 7.0).all())
    finally:
        shared_rows.ENABLED = shared_rows_enabled
    assert _rel(some[0], full[0]) < 1e-6
    for got, ref, wanted in pairs:
        for a, b in zip(got, ref):
            assert (_rel(a, b) < 1e-5) if wanted else (a is None)
    assert _rel(some[2], full[2]) < 1e-5 and _rel(some[3], full[3]) < 1e-5


@pytest.mark.parametrize("mapped", [True, False])
@pytest.mark.parametrize("asks", ["hard", "soft", "both"])
def test_the_same_memory_given_to_two_nodes(asks, mapped, monkeypatch):
    """A position's two copies given the same memory (one family of the kernels', whose gradient they make whole), each by
    tensors of its own, those of one or of both requiring gradients: each gets that of its own reading, as the torch passes
    make it. Where the two are one entry of a group and the gradients the caller's -- one destination --, the kernels still
    serve."""
    if not torch.cuda.is_available() or shared_rows._module() is None:
        pytest.skip("the shared-rows CUDA kernels are not available here")
    pc, _ = _chain(True, True, "fp32")
    ts, rows, ev, w, pmask = _inputs(False)
    if not mapped:                                              # (every sample its own factors)
        ts, rows = tuple(t if t.size(0) == rows.numel() else t[rows] for t in ts), None
    em, tr = pc.external_params_groups["em"][0], pc.external_params_groups["tr"][0]
    x = torch.zeros(ev.size(0), 2 * S, dtype = torch.long, device = ev.device)
    piece = lambda t, p, n: t[:, p * n:(p + 1) * n].contiguous().clone()
    served, kernels_backward = [], shared_rows.backward

    def noted(desc, layer, ns_tensors, grads, *a, **k):         # (those that make gradients: a process' first call has the
        if any(g is not None for g in grads):                   #  autotuner time the backward without)
            served.append(layer)
        return kernels_backward(desc, layer, ns_tensors, grads, *a, **k)
    monkeypatch.setattr(shared_rows, "backward", noted)
    layer = pc.external_params_nodes[em[0]]
    kw = dict(external_params_rows = rows, latent_evidence_logp = ev)

    def run(kernels):
        monkeypatch.setattr(shared_rows, "ENABLED", kernels)
        given = {tr[p]: tuple(piece(t, p, n) for t, n in zip(ts[3:], (N, RT, N))) for p in range(S - 1)}
        leaves = {}
        for p in range(S):                                      # (the group's entries: a position's hard copy, its soft)
            own = tuple(piece(t, p, n) for t, n in zip(ts[:3], (N, RE, K)))
            for ns, copy in zip(em[2 * p:2 * p + 2], ("hard", "soft")):
                given[ns] = tuple(t.detach().requires_grad_(p == 1 and asks in (copy, "both")) for t in own)
                if p == 1:
                    leaves[copy] = given[ns]
        pc.init_param_flows(flows_memory = 0.0)
        ll = pc(x, external_params = given, differentiable = True, param_flows_mask = pmask, **kw)
        assert (layer.__dict__.get("_lr_shared") is not None) == kernels
        (ll.view(-1) * w).sum().backward()
        return {copy: [t.grad for t in leaves[copy]] for copy in leaves}, pc.param_flows.clone(), pc.denom_param_flows.clone()

    ref, got = run(False), run(True)
    assert layer not in served
    for copy in ("hard", "soft"):
        for a, b in zip(got[0][copy], ref[0][copy]):
            assert (_rel(a, b) < 1e-5) if asks in (copy, "both") else (a is None and b is None)
    if asks == "both":
        assert all(_rel(a, b) > 1e-2 for a, b in zip(ref[0]["hard"], ref[0]["soft"]))
    assert _rel(got[1], ref[1]) < 1e-5 and _rel(got[2], ref[2]) < 1e-5

    groups = {"em": tuple(ts[:3]), "tr": tuple(ts[3:])}
    leaves = {name: tuple(t.clone().requires_grad_(True) for t in given) for name, given in groups.items()}
    pc(x, external_params = leaves, differentiable = True, param_flows_mask = pmask, **kw).sum().backward()
    assert layer in served
    if rows is None:                                            # (left in the circuit's own buffer: a place a node)
        by_node = []
        for kernels in (False, True):
            monkeypatch.setattr(shared_rows, "ENABLED", kernels)
            pc(x, external_params = groups, **kw)
            pc.backward(x, **kw)
            by_node.append([t.clone() for ns in em for t in pc.get_external_params_grad(ns)])
        assert all(_rel(a, b) < 1e-4 for a, b in zip(*by_node))

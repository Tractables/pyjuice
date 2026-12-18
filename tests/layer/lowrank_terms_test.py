"""
LowRank's `terms`: the exponent as a sum of low-rank terms, each with its own pair of tensors, a term's `B_t` read
through its `child_columns` -- against the same model given as one dense pair `(A, B)` (the terms' `A_t` side by side,
their `B_t` read column by column and stacked, made by autograd ops from the terms' tensors, so the reference's
gradients are the terms' tensors' own); and the shared-rows CUDA kernels (`kernels/c/lowrank_shared_rows.cu`, the terms read
in place) against the torch passes on the same circuit, at the default precision (fp16-rounded factors: the inputs
pre-rounded so both evaluate one model) and at "fp32" -- there with `grad_precision = "fp32"` too (dA from B's lo half as well:
every factor's gradient at fp32's accuracy).

The circuit: a chain of S positions, each emitting a hard and a soft copy of its slot (a group entry of two nodes on one
slice), samples reading their factors through `external_params_rows`, `child_log_prior`, one differentiable call with
signed weights and a statistics mask. The emission: two terms, the first's columns the "top + one shared" pattern; the
transition: one term whose columns repeat at random.
"""

import pickle

import pytest
import torch

import pyjuice as juice
from pyjuice.nodes import inputs, multiply, summate, set_block_size
from pyjuice.nodes.distributions import LatentSoftEvidence
from pyjuice.parameterizations import LowRank, LowRankTerm
from pyjuice.parameterizations.lowrank import shared_rows

N, K, S, BS = 32, 64, 3, 16
TOP = 16                                                # the emission's first term: a column each for 16 children
RE1, RE2, RT = 4, 8, 4
COUNTS = [2, 0, 10, 4]                                  # samples a block row (row 1 none; row 2 more than an item)
EM_COLS = list(range(TOP)) + [TOP] * (K - TOP)
TR_COLS = torch.randint(0, 10, (N,), generator = torch.Generator().manual_seed(3)).tolist()


def _em_terms():
    return (LowRankTerm(rank = RE1, child_columns = EM_COLS), LowRankTerm(rank = RE2))


def _tr_terms():
    return (LowRankTerm(rank = RT, child_columns = TR_COLS),)


def _chain(em_param, tr_param, precision = "fp32"):
    """A chain of S positions, each emitting a hard and a soft copy of its slot; tied emissions and transitions."""
    with set_block_size(block_size = BS):
        first = {}

        def emission(var):
            leaf = multiply(inputs(var, num_node_blocks = K // BS, dist = LatentSoftEvidence()))
            if "em" not in first:
                first["em"] = summate(leaf, num_node_blocks = N // BS, parameterization = em_param)
                return first["em"]
            return first["em"].duplicate(leaf, tie_params = True)
        hard, soft, tr = {}, {}, {}
        hard[S - 1], soft[S - 1] = emission(S - 1), emission(2 * S - 1)
        zs = multiply(hard[S - 1], soft[S - 1])
        for p in range(S - 2, -1, -1):
            if "tr" not in first:
                ns = first["tr"] = summate(zs, num_node_blocks = N // BS, parameterization = tr_param)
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
    pc.register_external_params_group("emission", [(hard[p], soft[p]) for p in range(S)])
    pc.register_external_params_group("transition", [tr[p] for p in range(S - 1)])
    for layer in pc.input_layer_group:
        layer.add_missing_flows = lambda *a, **k: None
    return pc, first


def _inputs(rounded = False):
    """The terms' tensors (a group's: concatenated over its slices; fp16-rounded as the default precision's kernels round
    them where `rounded`), the samples' priors, the map of rows, the evidence (hard copies one slot, soft copies any),
    signed weights and the statistics' mask."""
    dev = torch.device("cuda:0")
    g = torch.Generator(device = dev).manual_seed(0)
    nblk, B = len(COUNTS), sum(COUNTS)
    randn = lambda *shape: torch.randn(*shape, device = dev, generator = g)
    rA = (lambda t: (t * 1.4426950408889634).half().float() / 1.4426950408889634) if rounded else (lambda t: t)
    rB = (lambda t: t.half().float()) if rounded else (lambda t: t)
    em = (rA(randn(nblk, S * N, RE1) * 0.5), rB(randn(nblk, S * RE1, TOP + 1) * 0.5),
          rA(randn(nblk, S * N, RE2) * 0.5), rB(randn(nblk, S * RE2, K) * 0.5), randn(B, S * K) - 1.0)
    tr = (rA(randn(nblk, (S - 1) * N, RT) * 0.5), rB(randn(nblk, (S - 1) * RT, max(TR_COLS) + 1) * 0.5),
          randn(B, (S - 1) * N) * 0.5)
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
    return em, tr, rows, ev, w, pmask


def _dense(terms, tensors, n_slices, n_children):
    """The pair `(A, B)` the terms stand for, by autograd ops from their tensors (a group's: `n_slices` slices)."""
    As, Bs = [], []
    for t, term in enumerate(terms):
        A_t, B_t = tensors[2 * t], tensors[2 * t + 1]
        nblk = A_t.size(0)
        As.append(A_t.view(nblk, n_slices, -1, term.rank))
        B_t = B_t.view(nblk, n_slices, term.rank, -1)
        if term.child_columns is not None:
            B_t = B_t[..., torch.tensor(term.child_columns, device = B_t.device)]
        Bs.append(B_t)
    A, Bm = torch.cat(As, -1), torch.cat(Bs, 2)
    return A.reshape(A.size(0), -1, A.size(-1)), Bm.reshape(Bm.size(0), -1, n_children)


def _call(pc, em, tr, rows, ev, w, pmask, dense):
    """One differentiable call -> the log-likelihoods, the terms' tensors' gradients, the statistics."""
    em = [t.clone().requires_grad_(True) for t in em]
    tr = [t.clone().requires_grad_(True) for t in tr]
    if dense:
        ext = {"emission": _dense(_em_terms(), em, S, K) + (em[-1],), "transition": _dense(_tr_terms(), tr, S - 1, N) + (tr[-1],)}
    else:
        ext = {"emission": tuple(em), "transition": tuple(tr)}
    x = torch.zeros(ev.size(0), 2 * S, dtype = torch.long, device = ev.device)
    pc.init_param_flows(flows_memory = 0.0)
    ll = pc(x, external_params = ext, external_params_rows = rows, latent_evidence_logp = ev, differentiable = True,
            param_flows_mask = pmask)
    (ll.view(-1) * w).sum().backward()
    return dict(ll = ll.detach().clone(), grads = [t.grad.clone() for t in em + tr], pf = pc.param_flows.clone(),
                dn = pc.denom_param_flows.clone(), nf = pc.node_flows.clone(), ef = pc.element_flows.clone())


def _rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


def _stats(pc, ns, pf, dn):
    fs, fe = ns._param_flow_range
    Fm = ns.parameterization.materialize_denom_flows(ns, pc.params, dn, pc._denom_sources_of_ns[ns])
    return pf[fs:fe].double(), Fm.double()


def test_terms_match_dense_torch():
    shared_rows_enabled = shared_rows.ENABLED
    shared_rows.ENABLED = False
    try:
        pc, fn = _chain(LowRank(terms = _em_terms(), child_log_prior = True),
                        LowRank(terms = _tr_terms(), child_log_prior = True))
        pr, fr = _chain(LowRank(rank = RE1 + RE2, child_log_prior = True), LowRank(rank = RT, child_log_prior = True))
        em, tr, rows, ev, w, pmask = _inputs()
        new = _call(pc, em, tr, rows, ev, w, pmask, dense = False)
        ref = _call(pr, em, tr, rows, ev, w, pmask, dense = True)
    finally:
        shared_rows.ENABLED = shared_rows_enabled
    assert _rel(new["ll"], ref["ll"]) < 1e-5
    for a, b in zip(new["grads"], ref["grads"]):
        assert a.shape == b.shape
        assert _rel(a, b) < 1e-5
    for key in ("em", "tr"):
        for a, b in zip(_stats(pc, fn[key], new["pf"], new["dn"]), _stats(pr, fr[key], ref["pf"], ref["dn"])):
            assert _rel(a, b) < 1e-5


def test_terms_descriptor():
    em = LowRank(terms = _em_terms(), child_log_prior = True)
    assert em.rank == RE1 + RE2 and em.num_factor_slots == 4 and em.prior_slot == 4
    assert em == LowRank(rank = RE1 + RE2, terms = _em_terms(), child_log_prior = True)
    assert em != LowRank(rank = RE1 + RE2, child_log_prior = True)
    assert em != LowRank(terms = (LowRankTerm(RE1, child_columns = EM_COLS[::-1]), LowRankTerm(RE2)), child_log_prior = True)
    assert pickle.loads(pickle.dumps(em)) == em
    ex = LowRank(terms = _em_terms(), child_log_prior = True, grad_precision = "fp32")
    assert ex != em and ex.get_signature() == em.get_signature() + "_g32"
    assert pickle.loads(pickle.dumps(ex)) == ex and pickle.loads(pickle.dumps(ex)).grad_precision == "fp32"
    with pytest.raises(AssertionError):
        LowRank(rank = 4, grad_precision = "fp16")
    with pytest.raises(AssertionError):                                 # (the shared-rows kernels' option)
        LowRank(rank = 4, form = "sum_exp", grad_precision = "fp32")
    with pytest.raises(AssertionError):
        LowRank(rank = 5, terms = _em_terms())                          # (not the terms' ranks' sum)
    with pytest.raises(AssertionError):
        LowRank(terms = _em_terms(), form = "sum_exp")
    with pytest.raises(AssertionError):
        LowRankTerm(4, child_columns = [0, -1])
    with set_block_size(block_size = BS):
        leaf = multiply(inputs(0, num_node_blocks = K // BS, dist = LatentSoftEvidence()))
        ns = summate(leaf, num_node_blocks = N // BS, parameterization = em)
        assert em.tensor_shapes(ns, 7) == ((7, N, RE1), (7, RE1, TOP + 1), (7, N, RE2), (7, RE2, K), (7, K))
        with pytest.raises(AssertionError):                             # (a column a child: K entries, not K - 1)
            summate(leaf, num_node_blocks = N // BS,
                    parameterization = LowRank(terms = (LowRankTerm(RE1, child_columns = EM_COLS[1:]),)))


@pytest.mark.parametrize("precision", ["auto", "fp32"])
def test_terms_kernels_match_torch(precision):
    if not torch.cuda.is_available() or shared_rows._module() is None:
        pytest.skip("the shared-rows CUDA kernels are not available here")
    pc, _ = _chain(LowRank(terms = _em_terms(), child_log_prior = True), LowRank(terms = _tr_terms(), child_log_prior = True),
                   precision)
    em, tr, rows, ev, w, pmask = _inputs(precision != "fp32")
    shared_rows_enabled = shared_rows.ENABLED
    try:
        shared_rows.ENABLED = True
        cu = _call(pc, em, tr, rows, ev, w, pmask, dense = False)
        took = sum(1 for lg in pc.inner_layer_groups for layer in lg if layer.__dict__.get("_lr_shared") is not None)
        shared_rows.ENABLED = False
        th = _call(pc, em, tr, rows, ev, w, pmask, dense = False)
    finally:
        shared_rows.ENABLED = shared_rows_enabled
    lowrank_layers = sum(1 for lg in pc.inner_layer_groups for layer in lg
                         if isinstance(getattr(getattr(layer, "nodes", [None])[0], "parameterization", None), LowRank))
    assert took == lowrank_layers > 0                                   # (every LowRank layer through the kernels)
    assert _rel(cu["ll"], th["ll"]) < 1e-5
    for i, (a, b) in enumerate(zip(cu["grads"], th["grads"])):
        # (dA, dB from G split hi + lo -- ~2^-22 of a probability -- and the factors' hi parts: at "fp32" dA keeps B's fp16
        #  rounding (log space, slots 0, 2 and 5), every other one fp32's; dC -- slots 4 and 7 --, an fp32 sum over the nodes)
        assert _rel(a, b) < (1e-3 if precision == "fp32" and i in (0, 2, 5) else 5e-5), i
    # (the emission's first term's shared column: the sum over the 48 children that read it -- small flows each, what a
    #  lone fp16 G rounds away)
    assert _rel(cu["grads"][1][..., TOP], th["grads"][1][..., TOP]) < 3e-5
    assert _rel(cu["pf"], th["pf"]) < 1e-4
    assert _rel(cu["dn"], th["dn"]) < 1e-4
    for a, b in ((cu["nf"], th["nf"]), (cu["ef"], th["ef"])):
        fa, fb = torch.isfinite(a), torch.isfinite(b)
        assert bool((fa <= fb).all())                                   # (the kernels' finite flows the torch passes' too)
        assert float((a[fa] - b[fa]).abs().max()) < 1e-3
        assert not bool((fb & ~fa).any()) or float(b[fb & ~fa].max()) < -1.0e3     # (e^-1e4 there: 0 in fp32)


def test_terms_exact_dA_kernels_match_torch():
    """`LowRank(grad_precision = "fp32")` at the circuit's precision "fp32": the kernels' dA from B's lo half too -- every
    factor's gradient at fp32's accuracy against the torch passes (by default dA keeps B's fp16 rounding: ~2e-4 here)."""
    if not torch.cuda.is_available() or shared_rows._module() is None:
        pytest.skip("the shared-rows CUDA kernels are not available here")
    pc, _ = _chain(LowRank(terms = _em_terms(), child_log_prior = True, grad_precision = "fp32"),
                   LowRank(terms = _tr_terms(), child_log_prior = True, grad_precision = "fp32"), "fp32")
    em, tr, rows, ev, w, pmask = _inputs(False)
    shared_rows_enabled = shared_rows.ENABLED
    try:
        shared_rows.ENABLED = True
        cu = _call(pc, em, tr, rows, ev, w, pmask, dense = False)
        shared_rows.ENABLED = False
        th = _call(pc, em, tr, rows, ev, w, pmask, dense = False)
    finally:
        shared_rows.ENABLED = shared_rows_enabled
    assert _rel(cu["ll"], th["ll"]) < 1e-5
    for i, (a, b) in enumerate(zip(cu["grads"], th["grads"])):
        assert _rel(a, b) < 5e-5, i
    assert _rel(cu["pf"], th["pf"]) < 1e-4
    assert _rel(cu["dn"], th["dn"]) < 1e-4


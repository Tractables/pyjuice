"""
Child masses (`TensorCircuit.register_child_mass`): the weights of some sum nodes times the masses of their children under the
external parameters of the sum nodes below them, the gradient through the masses carried into those parameters by the backward
that makes theirs.

The reference throughout: the same circuit without the registration, the log masses made of the emissions' tensors in float64
and added to the transitions' log prior by the caller -- whose autograd then carries the gradient through them.

* differentiable calls on Codpular's chain (`lowrank_shared_rows_test._mixing_chain`: a position's hard and soft emission one
  slice, a map of rows, signed weights, a mask of the statistics): the log-likelihoods, the gradients and the EM statistics, by
  the torch passes and by the shared-rows kernels, the masses given or made;
* the forms a source may have (factors of a rank over 32, of two terms, read through a map of columns, without a prior), one source
  of two targets, a direct backward's gradients, a source that is itself a target, node vectors with missing edges;
* the kernels' own part of that gradient: made by them where they serve the source, the same as torch's; scores past what their
  factors hold;
* queries, draws and decoder sessions;
* what a registration, or a call under one, refuses.
"""

import importlib.util
import os
import random

import pytest
import torch

import pyjuice as juice
from pyjuice.nodes import inputs, multiply, summate, set_block_size
from pyjuice.nodes.distributions import Categorical, LatentSoftEvidence
from pyjuice.parameterizations import BlockScale, LowRank, LowRankTerm
from pyjuice.parameterizations.lowrank import forward as lowrank_forward
from pyjuice.parameterizations.lowrank import shared_rows

from ..queries.decoder import paths_test as P
from ..queries.decoder.conftest import opened

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU")
DEV = torch.device("cuda:0")


def _module(*path):
    """Another test file's helpers, loaded by path (no test directory is on `sys.path`)."""
    file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), *path)
    spec = importlib.util.spec_from_file_location("_" + path[-1][:-3] + "_helpers", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R = _module("layer", "lowrank_shared_rows_test.py")
N, S, RE, RT = R.N, R.S, R.RE, R.RT


def _rel(a, b):
    return R._rel(a, b)


def _log_mass(A, Bm, C, rows = None):
    """`[B, S * N]` float64: the log masses of `S` slices of `N` nodes each, `log sum_c exp(A B + C)`."""
    B, s, k, kc = C.size(0), C.size(1) // Bm.size(2), A.size(2), Bm.size(2)
    pick = (lambda t: t) if rows is None else (lambda t: t[rows])
    scores = pick(A.double()).view(B, s, -1, k) @ pick(Bm.double()).view(B, s, k, kc) + C.double().view(B, s, 1, kc)
    return torch.logsumexp(scores, dim = 3).view(B, -1)


# ------------------------------------------------------------------------------------- differentiable calls

def _train(pc, ts, rows, ev, w, pmask, want = range(6), by_hand = None, child_mass = None, between = None):
    """One differentiable call. `by_hand(tensors) -> log masses`, for a circuit that has none registered: added to the
    transitions' prior here, in the graph."""
    tg = [t.clone().requires_grad_(i in want) for i, t in enumerate(ts)]
    x = torch.zeros(ev.size(0), 2 * S - 1, dtype = torch.long, device = DEV)
    prior = tg[5] if by_hand is None else (tg[5].double() + by_hand(tg)).float()
    kw = {} if rows is None else dict(external_params_rows = rows)
    if child_mass is not None:
        kw["child_mass"] = {"tr": child_mass}
    pc.init_param_flows(flows_memory = 0.0)
    ll = pc(x, external_params = {"em": tuple(tg[:3]), "tr": (tg[3], tg[4], prior)}, latent_evidence_logp = ev,
            differentiable = True, param_flows_mask = pmask, **kw)
    if between is not None:
        between()
    (ll.view(-1) * w).sum().backward()
    return dict(ll = ll.detach().clone(), grads = [t.grad for t in tg], pf = pc.param_flows.clone(),
                dn = pc.denom_param_flows.clone())


def _check(new, ref, tol, tol_stats = 1e-4):
    assert _rel(new["ll"], ref["ll"]) < 1e-5
    for i, (a, b) in enumerate(zip(new["grads"], ref["grads"])):
        assert (a is None) == (b is None), i
        if a is not None:
            assert bool(torch.isfinite(a).all()) and _rel(a, b) < tol[i % 3], (i, _rel(a, b))
    assert _rel(new["pf"], ref["pf"]) < tol_stats and _rel(new["dn"], ref["dn"]) < tol_stats


@pytest.fixture(params = ["torch", "kernels"])
def passes(request, monkeypatch):
    if request.param == "kernels" and shared_rows._module() is None:
        pytest.skip("the shared-rows CUDA kernels are not available here")
    monkeypatch.setattr(shared_rows, "ENABLED", request.param == "kernels")
    return request.param


def _tol(passes, sharp = False):
    """What (dA, dB, dC) may differ by. The kernels make dA of B's fp16 part alone, at its rounding's level -- `sharp`: of B itself
    (fp16 numbers, as the inputs are at "auto"; or the exact dA asked for)."""
    return (2e-5, 2e-5, 2e-5) if passes == "torch" else (1e-4 if sharp else 1e-3, 5e-5, 5e-5)


@pytest.mark.parametrize("precision", ["auto", "fp32"])
@pytest.mark.parametrize("kc", [64, 192])
@pytest.mark.parametrize("made", [False, True])
def test_a_training_call_is_autograds(precision, kc, made, passes):
    """The masses given, or made by the circuit: the log-likelihoods, every gradient and both statistics of the circuit whose
    caller adds the log masses to the prior in autograd."""
    pc, ref = R._mixing_chain(kc, precision), R._mixing_chain(kc, precision)
    pc.register_child_mass("tr", "em")
    ts, rows, ev, w, pmask = R._mixing_inputs(kc, precision == "auto", True)
    by_hand, tol = lambda t: _log_mass(t[0], t[1], t[2], rows), _tol(passes, precision == "auto")
    for step in range(3):                                       # (the later ones: the fusions settled)
        new = _train(pc, ts, rows, ev, w, pmask, child_mass = None if made else by_hand(ts).float())
        old = _train(ref, ts, rows, ev, w, pmask, by_hand = by_hand)
        _check(new, old, tol)
    # (the gradient through the masses is far over what the check lets pass: it would see it missing)
    alone = _train(ref, ts, rows, ev, w, pmask, by_hand = lambda t: by_hand(t).detach())
    assert all(_rel(alone["grads"][i], old["grads"][i]) > 100 * tol[i] for i in range(3))
    if passes == "kernels":
        assert all(layer.__dict__.get("_lr_shared") is not None for ns in pc.external_params_nodes
                   for layer in [pc.external_params_nodes[ns]])


@pytest.mark.parametrize("case", ["no map", "in chunks", "emissions alone", "transitions alone", "zeros", "states ruled out",
                                  "a pass between", "no statistics"])
def test_what_a_training_call_may_be(case, passes, monkeypatch):
    kc = 64
    pc, ref = R._mixing_chain(kc, "fp32"), R._mixing_chain(kc, "fp32")
    pc.register_child_mass("tr", "em")
    ts, rows, ev, w, pmask = R._mixing_inputs(kc, False, case != "no map")
    mass = lambda t: _log_mass(t[0], t[1], t[2], rows)
    want, given, between, by_hand = range(6), None, None, mass
    if case == "in chunks":                                     # (the torch passes and terms: a few samples at a time)
        monkeypatch.setattr(lowrank_forward, "LOWRANK_CHUNK_CELLS", 3 * N * kc)
    elif case == "emissions alone":
        want = (0, 1, 2)
    elif case == "transitions alone":
        want = (3, 4, 5)
    elif case == "zeros":                                       # (stored weights of 0; candidates no state may emit)
        g = torch.Generator(device = DEV).manual_seed(4)
        for c in (pc, ref):
            em = c.external_params_groups["em"][0][0]
            lo, hi = (em.get_source_ns() if em.is_tied() else em)._param_range
            g.manual_seed(4)
            c.params[lo:hi] *= (torch.rand(hi - lo, device = DEV, generator = g) > 0.3).float()
        ts[2][torch.rand(ts[2].shape, device = DEV, generator = g) < 0.2] = -float("inf")
    elif case == "states ruled out":                            # (log masses given with -inf: those states of no weight)
        out = torch.rand(ts[5].shape, device = DEV, generator = torch.Generator(device = DEV).manual_seed(5)) < 0.2
        by_hand = lambda t: mass(t).masked_fill(out, -float("inf"))
        given = by_hand(ts).float()
    elif case == "a pass between":                              # (the backward runs its forward again)
        x = torch.zeros(ev.size(0), 2 * S - 1, dtype = torch.long, device = DEV)
        between = lambda: pc(x, latent_evidence_logp = ev)
        given = mass(ts).float()
    elif case == "no statistics":
        pmask = None
    new = _train(pc, ts, rows, ev, w, pmask, want = want, child_mass = given, between = between)
    old = _train(ref, ts, rows, ev, w, pmask, want = want, by_hand = by_hand)
    _check(new, old, _tol(passes))


FORMS = ["rank 48", "rank 48 exact dA", "two terms", "two terms exact dA", "a map alone", "no prior"]


def _emitting_chain(form, kc, H, precision, twice = False):
    """Three positions, each a hard and a soft emission over ``kc`` children (one slice), tied, and the transitions into the lower
    two: `(circuit, the emission's parameterization)`; its groups "first" (the top position's emission), "em" (the lower ones') and
    "tr". `twice`: each transition beside a second one over the same states, group "tr2" (one source, two targets)."""
    bs, top = 16, 20
    exact = dict(grad_precision = "fp32") if "exact" in form else {}
    cols = [min(j, top) for j in range(kc)]
    par = LowRank(rank = 48, child_log_prior = True, **exact) if form.startswith("rank 48") else \
        LowRank(terms = (LowRankTerm(rank = 4, child_columns = cols), LowRankTerm(rank = 9 if precision == "auto" else 8)),
                child_log_prior = True, **exact) if form.startswith("two terms") else \
        LowRank(terms = (LowRankTerm(rank = 4, child_columns = cols),), child_log_prior = True) if form == "a map alone" else \
        LowRank(rank = 8)
    with set_block_size(4):
        first = {}

        def tied(key, child, param):
            if key not in first:
                first[key] = summate(child, num_node_blocks = H // 4, parameterization = param)
                return first[key]
            return first[key].duplicate(child, tie_params = True)
        emit = lambda var: tied("em", multiply(inputs(var, num_node_blocks = kc // 4, dist = LatentSoftEvidence())), par)
        prior = lambda: LowRank(rank = 4, child_log_prior = True)
        ems, trs, trs2 = {}, {}, {}
        for p in (2, 1, 0):
            ems[p] = (emit(p), emit(3 + p))
            if p == 2:
                zs = multiply(*ems[p])
                continue
            trs[p] = tied("tr", zs, prior())
            if twice:
                trs2[p] = tied("tr2", zs, prior())
            low = [trs[p]] if not twice else [_mixed(trs[p], trs2[p], H // 4)]
            zs = multiply(*ems[p], *low)
        root = summate(zs, num_node_blocks = 1, block_size = 1)
    g = torch.Generator().manual_seed(1)
    for key, n in (("em", kc), ("tr", H), ("tr2", H)):
        if key in first:
            first[key].set_params(torch.rand(H, n, generator = g) + 0.05)
    root.set_params(torch.rand(1, H, generator = g) + 0.05)
    pc = juice.compile(root, precision = precision, verbose = False).to(DEV)
    pc.register_external_params_group("first", [ems[0]])
    pc.register_external_params_group("em", [ems[1], ems[2]])
    pc.register_external_params_group("tr", [trs[0], trs[1]])
    if twice:
        pc.register_external_params_group("tr2", [trs2[0], trs2[1]])
    return pc, par


def _mixed(a, b, num_blocks):
    """The nodes of `a` and `b`, one by one, half each."""
    eid = torch.stack([torch.arange(num_blocks).repeat(2), torch.arange(2 * num_blocks)])
    out = summate(multiply(a), multiply(b), num_node_blocks = num_blocks, edge_ids = eid)
    eye = torch.eye(a.num_nodes)
    out.set_params(torch.cat([eye, eye], dim = 1) * 0.5, normalize = False)
    return out


def _form_mass(par, ts, H, rows):
    """`_log_mass` of a source of any of the forms, of its group's tensors `ts` (differentiable, float64)."""
    ts = [t.double() for t in ts]
    C = ts.pop() if par.child_log_prior else None
    n = ts[0].size(1) // H
    scores = 0.0
    for t, term in enumerate(par.terms or (None,)):
        A, Bm = ts[2 * t], ts[2 * t + 1]
        k = A.size(2)
        Bm = Bm.view(Bm.size(0), n, k, -1)
        if term is not None and term.child_columns is not None:
            Bm = Bm[..., torch.tensor(term.child_columns, device = Bm.device)]
        scores = scores + A.view(A.size(0), n, H, k) @ Bm
    scores = scores[rows]
    if C is not None:
        scores = scores + C.view(C.size(0), n, 1, -1)
    return torch.logsumexp(scores, dim = 3).view(rows.numel(), -1)


def _form_call(pc, ts, rows, ev, w, pmask, by_hand, targets = ("tr",), into = None):
    """One differentiable call of an `_emitting_chain`; `by_hand`: the log masses added to the targets' priors here."""
    tg = {key: tuple(t.clone().requires_grad_(True) for t in tt) for key, tt in ts.items()}
    given = dict(tg)
    if by_hand is not None:
        lm = by_hand(tg["em"])
        for key in targets:
            given[key] = (*tg[key][:2], (tg[key][2].double() + lm).float())
    pc.init_param_flows(flows_memory = 0.0)
    ll = pc(torch.zeros(ev.size(0), 6, dtype = torch.long, device = DEV), external_params = given, external_params_rows = rows,
            latent_evidence_logp = ev, differentiable = True, param_flows_mask = pmask)
    (ll.view(-1) * w).sum().backward()
    return dict(ll = ll.detach().clone(), grads = {key: [t.grad for t in tt] for key, tt in tg.items()},
                pf = pc.param_flows.clone(), dn = pc.denom_param_flows.clone())


def _form_inputs(par, kc, H, rounded, targets = ("tr",)):
    g = torch.Generator(device = DEV).manual_seed(0)
    counts = [2, 0, 13, 4]
    n, B = len(counts), sum(counts)
    randn = lambda *shape: torch.randn(*shape, device = DEV, generator = g)
    rA = (lambda t: (t * R.LOG2E).half().float() / R.LOG2E) if rounded else (lambda t: t)
    rB = (lambda t: t.half().float()) if rounded else (lambda t: t)

    def emission(slices):
        out = []
        for term in par.terms or (None,):
            k = par.rank if term is None else term.rank
            width = kc if term is None or term.child_columns is None else max(term.child_columns) + 1
            out += [rA(randn(n, slices * H, k) * 1.5 / k ** 0.5), rB(randn(n, slices * k, width))]
        return tuple(out) + ((randn(B, slices * kc) - 1.0,) if par.child_log_prior else ())
    ts = {"first": emission(1), "em": emission(2)}
    for key in targets:
        ts[key] = (rA(randn(n, 2 * H, 4) * 0.5), rB(randn(n, 2 * 4, H) * 0.5), randn(B, 2 * H) * 0.5)
    rows = torch.repeat_interleave(torch.arange(n, device = DEV), torch.tensor(counts, device = DEV))
    rows = rows[torch.randperm(B, device = DEV, generator = g)]
    ev = torch.full((B, 6, kc), -1.0e4, device = DEV)
    ev[torch.arange(B, device = DEV)[:, None], torch.arange(3, device = DEV)[None, :],
       torch.randint(0, kc, (B, 3), device = DEV, generator = g)] = 0.0
    ev[:, 3:, :] = randn(B, 3, kc) * 2.0
    w = torch.rand(B, device = DEV, generator = g) + 0.5
    w[1::2] *= -1.0
    pmask = torch.ones(B, dtype = torch.bool, device = DEV)
    pmask[::5] = False
    return ts, rows, ev, w, pmask


def _form_tol(passes, sharp, i, n):
    """`_tol` of the i-th of n gradients: its terms' factors, two and two, then -- n odd -- the prior's."""
    return _tol(passes, sharp)[2 if n % 2 and i == n - 1 else i % 2]


def _form_check(new, old, passes, sharp = ()):
    """`sharp`: the groups whose dA is held to its closer limit (`_tol`)."""
    assert _rel(new["ll"], old["ll"]) < 1e-5
    for key, grads in old["grads"].items():
        for i, b in enumerate(grads):
            a, tol = new["grads"][key][i], _form_tol(passes, key in sharp, i, len(grads))
            assert bool(torch.isfinite(a).all()) and _rel(a, b) < tol, (key, i, _rel(a, b))
    assert _rel(new["pf"], old["pf"]) < 1e-4 and _rel(new["dn"], old["dn"]) < 1e-4


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("kc,H", [(64, 32), (100, 20), (256, 64)])
@pytest.mark.parametrize("precision", ["auto", "fp32"])
def test_the_forms_of_a_source(form, kc, H, precision, passes):
    """Factors of a rank over 32, of two terms, read through a map of columns, with dA from every bit of B, without a prior over
    the children; children and nodes that fill the kernels' chunks and that do not."""
    if precision == "auto" and "exact" in form:
        pytest.skip("the exact dA: \"fp32\"'s")
    (pc, par), (ref, _) = _emitting_chain(form, kc, H, precision), _emitting_chain(form, kc, H, precision)
    pc.register_child_mass("tr", "em")
    ts, rows, ev, w, pmask = _form_inputs(par, kc, H, precision == "auto")
    for step in range(2):
        new = _form_call(pc, ts, rows, ev, w, pmask, None)
    old = _form_call(ref, ts, rows, ev, w, pmask, lambda em: _form_mass(par, em, H, rows))
    sharp = tuple(ts) if precision == "auto" else ("first", "em") if "exact" in form else ()
    _form_check(new, old, passes, sharp)
    alone = _form_call(ref, ts, rows, ev, w, pmask, lambda em: _form_mass(par, em, H, rows).detach())
    got, want = alone["grads"]["em"], old["grads"]["em"]
    assert all(_rel(a, b) > 100 * _form_tol(passes, "em" in sharp, i, len(want)) for i, (a, b) in enumerate(zip(got, want)))


def test_one_source_of_two_targets(passes):
    """Two transitions over the same states: each weighs them by their masses, the gradients through both in the emissions'."""
    (pc, par), (ref, _) = (_emitting_chain("two terms", 100, 32, "fp32", twice = True) for _ in range(2))
    pc.register_child_mass("tr", "em")
    pc.register_child_mass("tr2", "em")
    both = ("tr", "tr2")
    ts, rows, ev, w, pmask = _form_inputs(par, 100, 32, False, targets = both)
    new = _form_call(pc, ts, rows, ev, w, pmask, None)
    old = _form_call(ref, ts, rows, ev, w, pmask, lambda em: _form_mass(par, em, 32, rows), targets = both)
    _form_check(new, old, passes)
    one = _form_call(ref, ts, rows, ev, w, pmask, lambda em: _form_mass(par, em, 32, rows).detach(), targets = both)
    assert all(_rel(a, b) > 0.05 for a, b in zip(one["grads"]["em"][:4], old["grads"]["em"][:4]))


@pytest.fixture
def mass_build(monkeypatch):
    """The build of the kernels' backward that takes the masses, each of its calls noted: `(families with a mass, families)`."""
    if shared_rows._module() is None or shared_rows._mass_module() is None:
        pytest.skip("the shared-rows CUDA kernels are not available here")
    real, calls = shared_rows._mass_module(), []

    class _Rec:
        def sr_backward(self, tab, *a, **k):
            fams = tab.view(-1, shared_rows.F_STRIDE + 4)
            calls.append((int((fams[:, shared_rows.T_LM] != 0).sum()), fams.size(0)))
            return real.sr_backward(tab, *a, **k)
    monkeypatch.setattr(shared_rows, "_mass_module", lambda: _Rec())
    return calls


@pytest.mark.parametrize("precision", ["auto", "fp32"])
@pytest.mark.parametrize("kc", [64, 192])
def test_the_kernels_make_the_masses_gradient(precision, kc, mass_build, monkeypatch):
    """A layer the kernels serve: the gradient through its masses made by their backward with the others (`MASS_TERMS`) -- of the
    families that have masses alone --, or added by torch after it: the same but for rounding."""
    pc = R._mixing_chain(kc, precision)
    pc.register_child_mass("tr", "em")
    args, out = R._mixing_inputs(kc, precision == "auto", True), {}
    for on in (True, False):
        monkeypatch.setattr(shared_rows, "MASS_TERMS", on)
        for step in range(2):
            mass_build.clear()
            out[on] = _train(pc, *args)
        assert mass_build == ([(S, S)] if on else [])           # (the emissions one layer, each slice a family)
    _check(out[True], out[False], _tol("kernels", precision == "auto"))
    monkeypatch.setattr(shared_rows, "MASS_TERMS", True)
    pc, par = _emitting_chain("rank 48", kc, 32, precision)     # (the top position's emission: no transition's source)
    pc.register_child_mass("tr", "em")
    mass_build.clear()
    _form_call(pc, *_form_inputs(par, kc, 32, precision == "auto"), None)
    assert mass_build == [(2, 3)]


@pytest.mark.parametrize("precision", ["auto", "fp32"])
@pytest.mark.parametrize("kc", [64, 192])
@pytest.mark.parametrize("spread", [2.0, 8.0])
def test_scores_past_the_reach_of_the_kernels_factors(precision, kc, spread, passes, monkeypatch):
    """The kernels make a mass's shares of one matrix an item -- the scores against its first sample's mass -- and two vectors a
    sample. Scores tens of bits apart -- hundreds, past what the forward's own factors hold too --, and few children a sample, each
    its own: past what fp32 holds of those factors -- the shares' own exponentials then, here in every item. The reference by the
    torch passes, which sum in log space."""
    pc, ref = R._mixing_chain(kc, precision), R._mixing_chain(kc, precision)
    pc.register_child_mass("tr", "em")
    ts, rows, ev, w, pmask = R._mixing_inputs(kc, precision == "auto")
    ts[0], ts[1] = ts[0] * 8.0, ts[1] * spread                  # (powers of two: numbers fp16 holds still)
    few = torch.rand(ev.size(0), S, kc, device = DEV, generator = torch.Generator(device = DEV).manual_seed(6)) < 4 / kc
    few[:, :, 0] = True
    few[:, :S - 1] |= ev[:, :S - 1] == 0.0                      # (the candidate each position observes)
    ts[2] = ts[2].masked_fill(~few.view(ts[2].shape), -float("inf"))
    # the exponents of an item's matrix, P <= 2^64, and of its samples' vectors, within +-32
    n = ts[0].size(0)
    bits = (ts[0].double().view(n, S, N, RE) @ ts[1].double().view(n, S, RE, kc)) * R.LOG2E
    top = ts[2].double().view(-1, S, kc).amax(dim = 2, keepdim = True) * R.LOG2E
    scale = _log_mass(*ts[:3], rows).view(-1, S, N) * R.LOG2E - top
    items = [(r, i) for r in range(n) for i in (rows == r).nonzero().view(-1).split(shared_rows.QB) if i.numel()]
    over = [bool((bits[r] - scale[i[0]][..., None] > 64.0).any()) for r, i in items]
    apart = [bool(((scale[i] - scale[i[0]]).abs() > 32.0).any()) for _, i in items]
    assert all(over) and sum(apart) > len(items) // 2
    by_hand = lambda t: _log_mass(t[0], t[1], t[2], rows)
    for step in range(2):
        new = _train(pc, ts, rows, ev, w, pmask)
    monkeypatch.setattr(shared_rows, "ENABLED", False)
    old = _train(ref, ts, rows, ev, w, pmask, by_hand = by_hand)
    # (scores `wide` times as large: fp32's step of them too, and what it moves the gradients by; at "auto" such a step may flip a
    #  bf16 product of the chain's plain sums, 2e-4 of the statistics)
    wide = spread / 2.0
    _check(new, old, [wide * t for t in _tol(passes, precision == "auto")], 1e-4 if wide == 1.0 else 1e-3)


@pytest.mark.parametrize("passes", ["torch", "kernels"], indirect = True)
def test_a_tensor_given_is_a_constant(passes):
    """A log mass that carries a graph: no gradient goes back through it, and written to before the backward it is refused, as
    the tensors a forward reads in place are."""
    pc = R._mixing_chain(64, "fp32")
    pc.register_child_mass("tr", "em")
    ts, rows, ev, w, pmask = R._mixing_inputs(64, False, True)
    mass = _log_mass(*ts[:3], rows).float()
    a = _train(pc, ts, rows, ev, w, pmask, child_mass = mass)
    leaf = mass.clone().requires_grad_(True)
    b = _train(pc, ts, rows, ev, w, pmask, child_mass = leaf * 1.0)
    assert leaf.grad is None and torch.equal(a["ll"], b["ll"])
    assert all(_rel(u, v) < 1e-5 for u, v in zip(a["grads"], b["grads"]))
    with pytest.raises(RuntimeError, match = "modified in place"):
        _train(pc, ts, rows, ev, w, pmask, child_mass = mass, between = lambda: mass.add_(1.0))


def test_a_direct_backwards_gradients(passes):
    """`pc.backward` after a forward without a map: the gradients read back by name -- a slice's two readers a gradient each,
    the masses' in the first's -- are the reference's per sample, and so is what `external_params_grad` is given."""
    pc, ref = R._mixing_chain(64, "fp32"), R._mixing_chain(64, "fp32")
    pc.register_child_mass("tr", "em")
    ts, _, ev, _, _ = R._mixing_inputs(64, False, False)
    ones = torch.ones(ev.size(0), device = DEV)
    old = _train(ref, ts, None, ev, ones, None, by_hand = lambda t: _log_mass(*t[:3]))
    x = torch.zeros(ev.size(0), 2 * S - 1, dtype = torch.long, device = DEV)
    given = {"em": tuple(ts[:3]), "tr": tuple(ts[3:])}
    with torch.no_grad():
        pc(x, external_params = given, latent_evidence_logp = ev)
        into = {key: tuple(torch.full_like(t, 3.0) for t in tt) for key, tt in given.items()}
        pc.backward(x, external_params_grad = into, latent_evidence_logp = ev)
        for i, g in enumerate((*into["em"], *into["tr"])):
            assert _rel(g, old["grads"][i]) < _tol(passes)[i % 3], i
        pc(x, external_params = given, latent_evidence_logp = ev)
        pc.backward(x, latent_evidence_logp = ev)
        got = pc.get_external_params_grad("em")                 # (a gradient a node vector: hard, soft, hard, soft, soft)
        of = torch.tensor([0, 0, 1, 1, 2], device = DEV)
        for i, g in enumerate(got):
            per = g.view(g.size(0), 5, -1)
            total = torch.zeros(g.size(0), 3, per.size(2), device = DEV).index_add_(1, of, per)
            assert _rel(total.view(g.size(0), -1), old["grads"][i].reshape(g.size(0), -1)) < _tol(passes)[i], i
        for i, g in enumerate(pc.get_external_params_grad("tr")):
            assert _rel(g, old["grads"][3 + i]) < _tol(passes)[i], i


# ------------------------------------------------------------------------------------- plain chains: node keys, queries

def _prior_chain(E = 64, form = "prior", V = 4, H = 32, C = 6, precision = "fp32"):
    """`paths_test._chain`: `(the circuit made anew, its emissions, its transitions, V, C)`, transition k over the states whose
    emissions are k's."""
    P._MADE.clear()
    pc, nodes = P._chain(form, V, H, E, C, precision = precision)
    P._MADE.clear()
    return pc, nodes[0::2][:-1], nodes[1::2], nodes[-1], C


def _by_hand(given, pairs, B):
    """`given` with, for each `(upper, lower)` in order, the lower's log masses in the upper's prior."""
    given = dict(given)
    for up, down in pairs:
        A, Bm, *C = given[down]
        C = C[0] if C else torch.zeros(B, Bm.size(2), device = DEV)
        lm = _log_mass(A.expand(B, -1, -1), Bm.expand(B, -1, -1), C.expand(B, -1))
        a, b, c = given[up]
        given[up] = (a, b, (c.expand(B, -1).double() + lm).float())
    return given


def test_a_source_that_is_a_target():
    """Each transition's states weighed by the masses of the transition below, those with their own children's masses in --
    registered in any order, given by node --: autograd through the recursion."""
    pc, em, tr, last, C = _prior_chain()
    ref, em_r, tr_r, last_r, _ = _prior_chain()
    pairs = [(tr[0], em[0]), (tr[1], tr[0]), (tr[2], tr[1])]    # (k = 0 the lowest)
    for up, down in (pairs[1], pairs[2], pairs[0]):
        pc.register_child_mass(up, down)
    assert [link.target for link in pc.child_mass_links.values()] == [tr[0], tr[1], tr[2]]
    gen = torch.Generator(device = DEV).manual_seed(3)
    B = 7
    nodes = [*em, last, *tr]
    leaves = {ns: tuple(t.requires_grad_(True) for t in P._draw(ns, B, gen, 0.5)) for ns in nodes}
    x = torch.randint(0, C, (B, 4), device = DEV)
    w = torch.randn(B, device = DEV)
    ll = pc(x, external_params = leaves, differentiable = True)
    (ll.view(-1) * w).sum().backward()
    got = {ns: [t.grad.clone() for t in ts] for ns, ts in leaves.items()}
    twin = dict(zip(nodes, [*em_r, last_r, *tr_r]))
    again = {ns: tuple(t.detach().clone().requires_grad_(True) for t in ts) for ns, ts in leaves.items()}
    given = _by_hand(again, pairs, B)
    ll_r = ref(x, external_params = {twin[ns]: ts for ns, ts in given.items()}, differentiable = True)
    (ll_r.view(-1) * w).sum().backward()
    assert _rel(ll.detach(), ll_r.detach()) < 1e-5
    for ns in nodes:
        for i, (a, b) in enumerate(zip(got[ns], again[ns])):
            assert _rel(a, b.grad) < (1e-3 if i == 0 else 1e-4), (nodes.index(ns), i, _rel(a, b.grad))


def test_node_vectors_with_missing_edges():
    """A mass sums over the children a node has: emissions of two edge blocks a node block out of four."""
    H, E, bs, C, B = 32, 64, 16, 5, 6

    def circuit():
        torch.manual_seed(2)
        with set_block_size(bs):
            low = inputs(1, num_node_blocks = E // bs, dist = Categorical(num_cats = C))
            em = summate(multiply(low), num_node_blocks = H // bs, edge_ids = torch.tensor([[0, 0, 1, 1], [0, 1, 2, 3]]),
                         parameterization = LowRank(rank = 4, child_log_prior = True))
            tr = summate(multiply(em), num_node_blocks = H // bs, parameterization = LowRank(rank = 4, child_log_prior = True))
            root = summate(multiply(inputs(0, num_node_blocks = H // bs, dist = Categorical(num_cats = C)), tr),
                           num_node_blocks = 1, block_size = 1)
        root.init_parameters(perturbation = 1.0)
        return juice.compile(root, verbose = False, precision = "fp32").to(DEV), em, tr
    (pc, em, tr), (ref, em_r, tr_r) = circuit(), circuit()
    pc.register_child_mass(tr, em)
    gen = torch.Generator(device = DEV).manual_seed(3)
    draw = lambda: [tuple(t.requires_grad_(True) for t in P._draw(ns, B, gen.manual_seed(k), 0.7)) for k, ns in ((1, em), (2, tr))]
    x = torch.randint(0, C, (B, 2), device = DEV)
    te, tt = draw()
    ll = pc(x, external_params = {em: te, tr: tt}, differentiable = True)
    ll.sum().backward()
    ue, ut = draw()
    scores = ue[0].double() @ ue[1].double() + ue[2].double()[:, None, :]
    there = torch.zeros(H, E, dtype = torch.bool, device = DEV)
    there[:bs, :2 * bs], there[bs:, 2 * bs:] = True, True
    lm = torch.logsumexp(scores.masked_fill(~there, -float("inf")), dim = 2)
    ll_r = ref(x, external_params = {em_r: ue, tr_r: (ut[0], ut[1], (ut[2].double() + lm).float())}, differentiable = True)
    ll_r.sum().backward()
    assert _rel(ll.detach(), ll_r.detach()) < 1e-5
    # (the transition's gradients are small differences of large terms: the reference's own move by up to 2e-4 where its prior
    #  is rounded one unit in the last place away)
    for i, (a, b) in enumerate(zip((*te, *tt), (*ue, *ut))):
        assert _rel(a.grad, b.grad) < (3e-5 if i < 3 else 3e-4), (i, _rel(a.grad, b.grad))


@pytest.mark.parametrize("given", [False, True])
def test_queries_and_draws(given):
    """Marginals, conditionals and samples, conditional or not, of a circuit with masses: those of the reference given the
    prior with the log masses in, the draws under the same seed."""
    pc, em, tr, last, C = _prior_chain()
    ref, em_r, tr_r, last_r, _ = _prior_chain()
    B, V = 9, 4
    gen = torch.Generator(device = DEV).manual_seed(5)
    pc.register_external_params_group("emission", em)
    pc.register_external_params_group("transition", tr)
    pc.register_child_mass("transition", "emission")
    ext = {ns: P._draw(ns, B, gen) for ns in (*em, last, *tr)}
    cat = lambda nodes: tuple(torch.cat(ts, dim = 1) for ts in zip(*(ext[ns] for ns in nodes)))
    call = dict(external_params = {"emission": cat(em), "transition": cat(tr), last: ext[last]})
    if given:
        call["child_mass"] = {"transition": torch.cat([_log_mass(*ext[ns]) for ns in em], dim = 1).float()}
    twin = dict(zip((*em, last, *tr), (*em_r, last_r, *tr_r)))
    want = dict(external_params = {twin[ns]: ts for ns, ts in _by_hand(ext, list(zip(tr, em)), B).items()})
    x = torch.randint(0, C, (B, V), device = DEV)
    miss = torch.rand(B, V, device = DEV, generator = gen) < 0.5
    q = juice.queries
    a, b = q.marginal(pc, data = x, missing_mask = miss, **call), q.marginal(ref, data = x, missing_mask = miss, **want)
    assert _rel(a, b) < 2e-6
    a = q.conditional(pc, data = x, missing_mask = miss, target_vars = [0, 2], **call)
    b = q.conditional(ref, data = x, missing_mask = miss, target_vars = [0, 2], **want)
    assert float((a - b).abs().max()) < 2e-6
    draws = []
    for circuit, kw in ((pc, call), (ref, want)):
        random.seed(11)
        torch.manual_seed(11)
        free = q.sample(circuit, num_samples = B, conditional = False, **kw)
        circuit.forward(x, missing_mask = miss, **kw)
        draws.append((free.clone(), q.sample(circuit, conditional = True).clone()))
    assert all(torch.equal(u, v) for u, v in zip(*draws))


@pytest.mark.parametrize("given", [False, True])
@pytest.mark.parametrize("how", ["opened with", "a step a call", "read by row"])
def test_decoder_sessions(given, how, monkeypatch):
    """A session decoding left to right: its parameters given as it opens, or a step's with each call -- factors one row for
    all samples, or a map of rows --, the masses made or given: every conditional the reference session's, given the priors with
    the log masses in; the same tensors given again are the same parameters."""
    pc, em, tr, last, C = _prior_chain(E = 128)
    ref, em_r, tr_r, last_r, _ = _prior_chain(E = 128)
    pairs = list(zip(tr, em))
    for up, down in pairs:
        pc.register_child_mass(up, down)
    nodes = (*em, last, *tr)
    twin = dict(zip(nodes, (*em_r, last_r, *tr_r)))
    B, V, blocks = 6, 4, 2
    gen = torch.Generator(device = DEV).manual_seed(6)
    rows = torch.randint(0, blocks, (B,), device = DEV, generator = gen)
    own = lambda ns: ns.parameterization.per_sample_slots(ns)

    def draw(ns, n):
        return tuple(torch.randn((B if slot in own(ns) else n, *sh[1:]), device = DEV, generator = gen)
                     for slot, sh in enumerate(ns.parameterization.tensor_shapes(ns, 1)))
    read = lambda ext: {ns: tuple(t if slot in own(ns) or t.size(0) != blocks else t[rows] for slot, t in enumerate(ts))
                        for ns, ts in ext.items()}
    masses = lambda ext: {up: _log_mass(*(t.expand(B, *t.shape[1:]) for t in read(ext)[down])).float()
                          for up, down in pairs if up in ext} if given else {}
    emits, into = [last, *em[::-1]], [None, *tr[::-1]]          # (variable t's emission; the transition into its states)
    x = torch.randint(0, C, (B, V), device = DEV)
    first = {ns: draw(ns, B) for ns in nodes} if how == "opened with" else None
    folds = []
    real = pc._fold_child_mass
    monkeypatch.setattr(pc, "_fold_child_mass", lambda *a, **k: folds.append(real(*a, **k)) or folds[-1])
    kw = {} if first is None else dict(external_params = first, **({"child_mass": masses(first)} if given else {}))
    want = {} if first is None else dict(external_params = {twin[ns]: ts for ns, ts in _by_hand(first, pairs, B).items()})
    got = []
    with opened(pc, **kw) as decoder:
        for t in range(V):
            miss = torch.ones(B, V, dtype = torch.bool, device = DEV)
            miss[:, :t] = False
            step, call, by_hand = {}, {}, {}
            if first is None:
                step = {ns: draw(ns, blocks if how == "read by row" else 1) for ns in (emits[t], into[t]) if ns is not None}
                call = dict(external_params = step)
                if how == "read by row":
                    call["external_params_rows"] = rows
                if given and masses(step):
                    call["child_mass"] = masses(step)
                by_hand = {twin[ns]: ts for ns, ts in
                           _by_hand(read(step), [p for p in pairs if p[0] in step], B).items()}
            got.append((miss, t, by_hand, decoder.conditional(x, missing_mask = miss, target_vars = [t], **call)))
            if first is None and t == 1:                        # (given again: nothing new)
                n, made = len(folds), decoder._given[into[t]].tensors[2]
                again = decoder.conditional(x, missing_mask = miss, target_vars = [t], **call)
                # (perhaps by another of the session's paths, as without masses: equal but for rounding)
                assert float((again - got[-1][3]).abs().max()) < 2e-7 and len(folds) == n + 1
                assert decoder._given[into[t]].tensors[2] is made
        if first is not None:                                   # (a draw without evidence: of the session's parameters)
            decoder.reset()
            assert decoder.sample(num_samples = B).shape == (B, V)
    with opened(ref, **want) as decoder:
        for miss, t, by_hand, g in got:
            w_ = decoder.conditional(x, missing_mask = miss, target_vars = [t],
                                     **({"external_params": by_hand} if by_hand else {}))
            assert float((g - w_).abs().max()) < 2e-6, t


def test_a_sessions_draw_before_any_call():
    """A session's unconditional draw with the parameters it gives: the masses in once."""
    pc, em, tr, last, C = _prior_chain()
    ref, em_r, tr_r, last_r, _ = _prior_chain()
    pairs = list(zip(tr, em))
    for up, down in pairs:
        pc.register_child_mass(up, down)
    gen, B = torch.Generator(device = DEV).manual_seed(6), 8
    ext = {ns: P._draw(ns, 1, gen, 2.0) for ns in (*em, last, *tr)}      # (one row: every sample's)
    twin = dict(zip((*em, last, *tr), (*em_r, last_r, *tr_r)))
    draws = []
    for circuit, params in ((pc, ext), (ref, {twin[ns]: ts for ns, ts in _by_hand(ext, pairs, 1).items()})):
        random.seed(3)
        torch.manual_seed(3)
        with juice.decoder(circuit) as decoder:
            draws.append(decoder.sample(num_samples = B, external_params = params).clone())
    assert torch.equal(*draws)


# ------------------------------------------------------------------------------------- registrations

def test_a_registration_undone_leaves_the_circuit_as_it_was():
    """Unregistered, the circuit's calls are, to the bit, those of one that never had masses."""
    pc, ref = R._mixing_chain(64, "fp32"), R._mixing_chain(64, "fp32")
    ts, rows, ev, w, pmask = R._mixing_inputs(64, False, True)
    pc.register_child_mass("tr", "em")
    a = _train(pc, ts, rows, ev, w, pmask)
    pc.unregister_child_mass("tr")
    b, c = _train(pc, ts, rows, ev, w, pmask), _train(ref, ts, rows, ev, w, pmask)
    assert _rel(a["ll"], b["ll"]) > 1e-3
    assert torch.equal(b["ll"], c["ll"]) and all(_rel(u, v) < 1e-5 for u, v in zip(b["grads"], c["grads"]))


def test_refusals():
    pc = R._mixing_chain(64, "fp32")
    em, tr = pc.external_params_groups["em"][0], pc.external_params_groups["tr"][0]
    ts, rows, ev, w, pmask = R._mixing_inputs(64, False, True)
    x = torch.zeros(ev.size(0), 2 * S - 1, dtype = torch.long, device = DEV)
    given = {"em": tuple(ts[:3]), "tr": tuple(ts[3:])}
    kw = dict(external_params_rows = rows, latent_evidence_logp = ev)
    with pytest.raises(AssertionError, match = "no external-parameter group"):
        pc.register_child_mass("tr", "emission")
    with pytest.raises(AssertionError, match = "does not lie above"):
        pc.register_child_mass(tr[2], tr[0])                    # (the lowest transition over the highest)
    with pytest.raises(AssertionError, match = "takes the masses of the i-th"):
        pc.register_child_mass("tr", em[0])
    with pytest.raises(AssertionError, match = "have no masses registered"):
        pc(x, external_params = given, child_mass = {"tr": ts[5]}, **kw)
    pc.register_child_mass("tr", "em")
    with pytest.raises(AssertionError, match = "have masses already"):
        pc.register_child_mass("tr", "em")
    with pytest.raises(AssertionError, match = "name some node vector both"):
        pc.register_child_mass(tr[0], em[0])
    with pytest.raises(AssertionError, match = "unregister_child_mass"):
        pc.unregister_external_params_group("em")
    for less in ({"tr": given["tr"]}, {"em": given["em"]}, {tr[0]: tuple(t[:, :t.size(1) // S] for t in ts[3:])}):
        with pytest.raises(ValueError, match = "gives both"):
            pc(x, external_params = less, **kw)
    with pytest.raises(AssertionError, match = "log masses"):
        pc(x, external_params = given, child_mass = {"tr": ts[5][:1]}, **kw)
    with pytest.raises(AssertionError, match = "without external parameters"):
        pc(x, latent_evidence_logp = ev, child_mass = {"tr": ts[5]})
    pc(x, latent_evidence_logp = ev)                            # (neither given: the circuit's own parameters)
    pc.unregister_child_mass("tr")
    pc.unregister_external_params_group("em")

    # (parameterizations without a prior over the children, without masses)
    with set_block_size(16):
        low = summate(multiply(inputs(0, num_node_blocks = 2, dist = Categorical(num_cats = 4))), num_node_blocks = 2,
                      parameterization = BlockScale())
        mid = summate(multiply(low), num_node_blocks = 2, parameterization = LowRank(rank = 4))
        top = summate(multiply(mid), num_node_blocks = 2, parameterization = LowRank(rank = 4, child_log_prior = True))
        root = summate(multiply(top), num_node_blocks = 1, block_size = 1)
    root.init_parameters()
    pc = juice.compile(root, verbose = False).to(DEV)
    with pytest.raises(AssertionError, match = "takes no log prior"):
        pc.register_child_mass(mid, low)
    pc.register_child_mass(top, mid)                            # (a source without a prior of its own has masses)
    pc.unregister_child_mass(top)

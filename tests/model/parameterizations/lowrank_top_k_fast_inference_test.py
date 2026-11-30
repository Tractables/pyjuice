"""
`LowRank(top_k)` leaves inside a `pyjuice.fast_inference` scope (`top_k_leaf_fused._kept_tables`): their log2 theta^T of
every category made at the scope's first forward and kept for it -- no pass making its own --, freed at its exit and at
any write of the parameters, none where the scope allows no copies. The values those of the passes outside a scope:
the forward's and the node values bit for bit (the same table entries, read at the categories' own rows), the
conditional's and the gradients up to the order of their adds; the draws following the posterior
(`lowrank_top_k_queries_test.py`).
"""

import contextlib
import importlib.util
import os
import random
import sys

import pytest
import torch

import pyjuice as juice
from pyjuice.queries import conditional, marginal, sample

# (the stack tests' circuits and batches, loaded by path: the suite's importlib mode puts no test directory on
# `sys.path`)
_spec = importlib.util.spec_from_file_location(
    "_lowrank_top_k_stack_for_fast_inference", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                            "lowrank_top_k_stack_test.py"))
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)
H = S.H

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU")

T = S.T


def _leaf(pc):
    """the leaf layer the sums read"""
    return [layer for layer in pc.input_layer_group if layer.__dict__.get("_sum_readers")][0]


def _marginal(pc, x, miss, kw):
    with torch.no_grad():
        ll = marginal(pc, x, missing_mask = miss, **kw).view(-1).clone()
    return ll, pc.node_mars.clone()


@pytest.mark.parametrize("masked", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("rows", [None, [0, 2, 2, 1]])
def test_the_kept_tables_serve_the_pass(masked, rows):
    """Inside the scope the leaf's pass reads the kept tables (its state's table IS them, every category a row: the
    rows the identity) -- the log-likelihoods and every node value those outside it, bit for bit."""
    tkf, tlf, tks = S._modules()
    pc, kw, x, miss = S._case(3 if rows else 4, masked, rows = rows)
    want = [_marginal(pc, x, miss, kw) for _ in range(2)][-1]
    leaf = _leaf(pc)
    with juice.fast_inference():
        got = [_marginal(pc, x, miss, kw) for _ in range(2)][-1]
        st, kept = tlf._state(leaf, x.size(0)), leaf._fast_inference_extras
        V = leaf.nodes[0].dist.num_cats
        assert st["tab"].data_ptr() == kept["lr_top_k_tables"].data_ptr() and st["tab"].size(1) == V
        assert torch.equal(st["crow"], torch.arange(V, dtype = torch.int32, device = H.DEV))
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


def test_the_conditional_and_the_gradients_with_the_kept_tables():
    """The conditional (its backward reads the leaf's table through its rows) and the gradients of the external
    tensors and the evidence through the circuit's backward: those outside the scope, up to the order of their adds."""
    tkf, tlf, tks = S._modules()
    pc, kw, x, miss = S._case(4, 0.5, seed = 11)

    def run():
        probs = conditional(pc, x, missing_mask = miss, **kw)
        ts = {g: tuple(t.clone().requires_grad_(True) for t in v) for g, v in kw["external_params"].items()}
        lpg = kw["categorical_evidence_logp"].clone().requires_grad_(True)
        ll = pc(x, missing_mask = miss, external_params = ts, categorical_evidence_logp = lpg,
                soft_evidence_cat_ids = kw["soft_evidence_cat_ids"], differentiable = True).view(-1)
        ll.sum().backward()
        return [probs, ll.detach()] + [t.grad for v in ts.values() for t in v] + [lpg.grad]

    want = run()
    with juice.fast_inference():
        got = run()
        assert _leaf(pc)._fast_inference_extras                     # (made: the passes read them)
    assert torch.equal(got[1], want[1])                             # (the differentiable forward's values)
    for k, (u, v) in enumerate(zip(got, want)):
        assert H._rel(u, v) < 1e-5, (k, H._rel(u, v))


def test_the_kept_tables_go_with_the_scope_and_the_parameters():
    """Made at the scope's first forward and kept across its passes; dropped by any call that may write or move the
    parameters (`InputLayer._release_fast_inference_params`: here a move) and made again at the next forward; freed at
    the scope's exit; never made where the scope allows no copies (the pass's own tables then, a row a category it
    took)."""
    tkf, tlf, tks = S._modules()
    pc, kw, x, miss = S._case(4, 0.5)
    leaf = _leaf(pc)
    want = _marginal(pc, x, miss, kw)
    with juice.fast_inference():
        _marginal(pc, x, miss, kw)
        first = leaf._fast_inference_extras["lr_top_k_tables"]
        _marginal(pc, x, miss, kw)
        assert leaf._fast_inference_extras["lr_top_k_tables"] is first
        pc.to(H.DEV)
        assert not leaf._fast_inference_extras
        got = _marginal(pc, x, miss, kw)
        assert leaf._fast_inference_extras["lr_top_k_tables"] is not first
    assert not leaf._fast_inference_extras
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
    with juice.fast_inference(allow_param_copy = False):
        _marginal(pc, x, miss, kw)
        made = tlf._state(leaf, x.size(0))["tab"]
        _marginal(pc, x, miss, kw)
        assert not leaf._fast_inference_extras
        assert tlf._state(leaf, x.size(0))["tab"] is not made        # (the pass's own, made again every pass)


def _call(b, k, rows):
    """call `k`'s arguments: the external tensors, the evidence, the tokens and the mask all drawn anew (the masked
    share moving call to call); `rows` the map of rows (the evidence of the rows' batch then)"""
    ext, ids, lp, x, miss = H._batch(b, T, S.N, S.C, S.K, S.R, S.RE, 40 + k, masked = 0.25 + 0.25 * (k % 3), V = S.V2)
    kw = dict(external_params = H._pc_ext(ext, T, S.N), categorical_evidence_logp = lp.float(),
              soft_evidence_cat_ids = ids)
    if rows is not None:
        r = torch.tensor(rows, device = H.DEV)
        kw["external_params_rows"] = r
        x, miss = x[r], miss[r]
    return x, miss, kw


@contextlib.contextmanager
def _plans(tkf):
    """yields `[persistent?]` of each `TopKStackPlan` made, in order"""
    mod = tkf.top_k_module()
    real, made = mod.TopKStackPlan, []

    def make(*args):
        made.append(bool(args[21]))
        return real(*args)
    mod.TopKStackPlan = make
    try:
        yield made
    finally:
        mod.TopKStackPlan = real


def test_a_graph_scope_takes_forwards_whose_tilts_come_made(monkeypatch):
    """A graph scope's forwards call after call where the leaf's tilts come made by their own kernel (`tau`: a tilt
    rank no multiple of 4) -- the leaf pass's workspace slots those calls take nothing from kept as tensors, which the
    next call passes back (as None, a TypeError) --: each forward's values those of the same forward outside a scope."""
    from pyjuice.parameterizations.lowrank import top_k_leaf_fused
    if top_k_leaf_fused.module() is None:
        pytest.skip("the leaf kernels did not build (their build log: why)")
    N, K, C, Tn, r, re, b = 128, 4, 6, 3, 3, 2, 2
    tab = H._tables(N, 0, H.V)
    pc = H._hmm_pc(Tn, N, K, r, re, tab, H.V)[0]
    calls = []
    for k in range(3):
        ext, ids, lp, x, miss = H._batch(b, Tn, N, C, K, r, re, 60 + k, V = H.V)
        calls.append((x, miss, dict(external_params = H._pc_ext(ext, Tn, N), categorical_evidence_logp = lp.float(),
                                    soft_evidence_cat_ids = ids)))
    made = []
    real = top_k_leaf_fused._tilts
    monkeypatch.setattr(top_k_leaf_fused, "_tilts", lambda *a: (made.append(1), real(*a))[1])
    with torch.no_grad():
        want = [marginal(pc, x, missing_mask = miss, **kw).clone() for x, miss, kw in calls]
        with juice.fast_inference():
            got = [marginal(pc, x, missing_mask = miss, **kw).clone() for x, miss, kw in calls]
    assert len(made) == 2 * len(calls), made                           # (the tilts' own kernel: every forward's)
    for g, w in zip(got, want):
        assert torch.allclose(g, w, atol = 1e-5, rtol = 0), float((g - w).abs().max())


@pytest.mark.parametrize("rows", [None, [0, 2, 2, 1]])
def test_a_graph_scope_keeps_the_latency_plans_and_the_leaf_buffers(rows):
    """Inside a scope that records CUDA graphs (`allow_cudagraph`, on by default) the sums' latency mode keeps ONE plan a
    kind of call -- a marginal's, a conditional's -- for every call of its shape, and the leaf its buffers
    (`top_k_leaf_fused.GraphBuffers`: the masked rows' map, the slots, the slots' log-weights and counts, at one
    address call after call), each call's leaf pass writing them in place and the plan's readers' tensors re-pointed:
    the answers -- the log-likelihoods, every node value, the conditionals, every node flow -- those of the scope
    without graphs (a plan a pass), bit for bit, over calls whose tensors, evidence, tokens and masks are all new.
    Above `LATENCY_MAX_B`, or outside such a scope, a plan a pass as before; the buffers go with the scope."""
    tkf, tlf, tks = S._modules()
    b = 3 if rows else 4
    pc = S._case(b, 0.5, rows = rows)[0]
    calls = [_call(b, k, rows) for k in range(4)]
    leaf = _leaf(pc)

    def run(graphs):
        out, addrs = [], set()
        with _plans(tkf) as made, torch.no_grad(), juice.fast_inference(allow_cudagraph = graphs):
            for x, miss, kw in calls:
                ll = marginal(pc, x, missing_mask = miss, **kw).clone()
                out += [ll, pc.node_mars.clone()]
                probs = conditional(pc, x, missing_mask = miss, target_vars = list(range(T)), **kw).clone()
                out += [probs, pc.node_flows.clone()]
                st = tlf._state(leaf, x.size(0))
                addrs.add((st["wrow"].data_ptr(), st["logw"].data_ptr()) if st.get("graph") is not None else None)
        return out, list(made), addrs, dict(leaf.__dict__.get(tlf._GRAPH, {}))

    want, made_off, addrs_off, _ = run(False)
    got, made_on, addrs_on, left = run(True)
    assert made_off == [False] * (2 * len(calls)), made_off             # (a plan a pass)
    assert made_on == [True, True], made_on                             # (a marginal's, a conditional's: kept)
    assert addrs_off == {None} and len(addrs_on) == 1 and None not in addrs_on, (addrs_off, addrs_on)
    assert not left                                                     # (the buffers gone with the scope)
    for k, (g, w) in enumerate(zip(got, want)):
        assert torch.equal(g, w), (k, float((g - w).abs().nan_to_num().max()))
    # (a batch past the latency mode's: a plan a pass, no buffers kept)
    nb = tks.LATENCY_MAX_B + 1
    pc2 = S._case(nb, 0.5)[0]
    x, miss, kw = _call(nb, 0, None)
    with _plans(tkf) as made, torch.no_grad(), juice.fast_inference():
        marginal(pc2, x, missing_mask = miss, **kw)
        assert not _leaf(pc2).__dict__.get(tlf._GRAPH)
    assert made == [False], made


@contextlib.contextmanager
def _graph_counts():
    """yields `[recordings, replays]` of the circuits' CUDA graphs over the block"""
    from pyjuice.model.cuda_graphs import _CudaGraphsMixin
    counts = [0, 0]
    record, replay = _CudaGraphsMixin._record_inner_pass, torch.cuda.CUDAGraph.replay

    def recording(self, *args, **kwargs):
        counts[0] += 1
        return record(self, *args, **kwargs)

    def replaying(self):
        counts[1] += 1
        return replay(self)
    _CudaGraphsMixin._record_inner_pass, torch.cuda.CUDAGraph.replay = recording, replaying
    try:
        yield counts
    finally:
        _CudaGraphsMixin._record_inner_pass, torch.cuda.CUDAGraph.replay = record, replay


def _queries(pc, calls, graphs: bool) -> list:
    """every call's marginal and conditional inside a scope (`allow_cudagraph = graphs`): the log-likelihoods, every
    node value, the conditionals, every node flow"""
    out = []
    with torch.no_grad(), juice.fast_inference(allow_cudagraph = graphs):
        for x, miss, kw in calls:
            out += [marginal(pc, x, missing_mask = miss, **kw).clone(), pc.node_mars.clone()]
            out += [conditional(pc, x, missing_mask = miss, target_vars = list(range(T)), **kw).clone(),
                    pc.node_flows.clone()]
    return out


def _same(got, want) -> None:
    for k, (g, w) in enumerate(zip(got, want)):
        assert torch.equal(g, w), (k, float((g - w).abs().nan_to_num().max()))


def _close(got, want) -> None:
    """the throughput mode's answers (past `LATENCY_MAX_B`): its conditional's backward adds its shares in no fixed
    order -- MEASURED, two eager runs 1.5e-8 apart in the conditionals, 1e-6 in the node flows --, so within that"""
    for k, (g, w) in enumerate(zip(got, want)):
        assert torch.allclose(g, w, rtol = 1e-5, atol = 1e-5), (k, float((g - w).abs().nan_to_num().max()))


@pytest.mark.parametrize("b, rows", [(1, None), (2, None), (4, None), (6, None), (3, [0, 2, 2, 1])])
@pytest.mark.parametrize("tied, fuses", [(True, False), (False, False), (True, True)])
def test_a_graph_scope_replays_the_latency_passes(b, rows, tied, fuses):
    """Inside a scope that records CUDA graphs, at the batches the latency mode takes, the sums' passes -- a marginal's
    forward, a conditional's forward and its flows-only backward -- are recorded once their persistent stacks exist
    and replayed after, each call's leaf pass re-pointing the stacks at its tensors (read in place: no staging copy):
    over calls whose tensors, evidence, tokens and masks are all new -- tied or untied parameters, a sample its own row
    or the rows map, the product layer groups handed to the sums or not --, every answer the scope's without graphs,
    bit for bit."""
    S._modules()
    pc = S._case(b, 0.5, tied = tied, rows = rows, fuses = fuses)[0]
    calls = [_call(b, k, rows) for k in range(6)]
    want = _queries(pc, calls, False)
    with _graph_counts() as counts:
        got = _queries(pc, calls, True)
    assert counts[1] >= 3 * (len(calls) - 2), counts     # (from the third call on, its three passes replayed)
    _same(got, want)


@pytest.mark.parametrize("b, rows", [(2, None), (1, [0, 0]), (3, [0, 2, 2, 1])])
def test_the_decisions_trials_inside_a_graph_scope(b, rows, monkeypatch):
    """Inside a scope that records CUDA graphs, the calls whose product layer decisions run their trials (every
    candidate's, as a tuner with none stored: `TensorCircuit._stream_fusion_groups`, `_stream_fusion_bk_groups`) answer
    as the calls of a circuit whose decisions ran none, bit for bit -- a sample its own row or the rows map. The trials
    run the sums on the tensors the pass reads, the copies a graph bakes (`_fix_graph_inputs`, before the decisions): a
    persistent stack re-bound to a trial's map of rows (the caller's) would not serve the pass's (the copy), whose sums
    then ran unstacked while its backward read what the trials left in the stack (MEASURED, the trials before the
    copies: the conditionals of that call 0.04 - 0.09 apart, every other call's the same)."""
    import pyjuice.layer.kernels.autotune as autotune
    real, trials = autotune.pick, []

    def picker(run_trials):
        def pick(key, cands, bench, *a, **k):
            if key[0] != "prod_stream_fusion":
                return real(key, cands, bench, *a, **k)
            if run_trials:
                for c in cands:
                    bench(c)
                trials.append(key)
            return "fused"
        return pick
    S._modules()
    calls = [_call(b, k, rows) for k in range(4)]
    monkeypatch.setattr(autotune, "pick", picker(False))
    want = _queries(S._case(b, 0.5, rows = rows, fuses = True)[0], calls, True)
    monkeypatch.setattr(autotune, "pick", picker(True))
    got = _queries(S._case(b, 0.5, rows = rows, fuses = True)[0], calls, True)
    assert trials, trials                               # (the trials ran: the call after each query's first)
    _same(got, want)


def test_graphs_go_with_the_scope_and_the_latency_batches():
    """No graph outside a scope that records them, nor past the latency mode's batches (`LATENCY_MAX_B`: the
    throughput mode, eager); the scope's exit frees what it recorded, and a new scope records again -- every answer
    eager's."""
    tkf, tlf, tks = S._modules()
    b = 2
    pc = S._case(b, 0.5)[0]
    calls = [_call(b, k, None) for k in range(4)]
    want = _queries(pc, calls, False)
    with _graph_counts() as counts, torch.no_grad():
        for x, miss, kw in calls:
            marginal(pc, x, missing_mask = miss, **kw)
    assert counts == [0, 0], counts
    for _ in range(2):                                   # (a scope, its exit, another)
        with _graph_counts() as counts:
            got = _queries(pc, calls, True)
        assert counts[0] > 0 and counts[1] > 0 and not pc._recorded_cuda_graphs, counts
        _same(got, want)
    nb = tks.LATENCY_MAX_B + 1
    pc2 = S._case(nb, 0.5)[0]
    calls2 = [_call(nb, k, None) for k in range(3)]
    want2 = _queries(pc2, calls2, False)
    with _graph_counts() as counts:
        got2 = _queries(pc2, calls2, True)
    assert counts == [0, 0], counts
    _close(got2, want2)


def test_a_pass_the_vetoes_stop_stays_eager(monkeypatch):
    """A pass the per-call check would wrongly let through -- here every pass past the latency mode's batches: the
    throughput mode's stacks, a pass's own -- is stopped under the capture by the stacks' vetoes (`_make`,
    `settled_forward`, `top_k.sum_backward`): the capture fails, the pass runs eagerly (a warning), no graph is
    replayed, the answers eager's."""
    tkf, tlf, tks = S._modules()
    monkeypatch.setattr(tks, "graph_safe_layers", lambda layers, kind, B, options: True)
    nb = tks.LATENCY_MAX_B + 1
    pc = S._case(nb, 0.5)[0]
    calls = [_call(nb, k, None) for k in range(3)]
    want = _queries(pc, calls, False)
    with pytest.warns(RuntimeWarning, match = "could not capture"):
        with _graph_counts() as counts:
            got = _queries(pc, calls, True)
    assert counts[0] > 0 and counts[1] == 0, counts
    _close(got, want)


def test_a_replayed_forward_leaves_an_eager_backward_its_state(monkeypatch):
    """A replay runs no Python: what the forward's left for the passes after it -- its stack in the leaf's pass cache,
    the counts' rows its kernels wrote -- is put back after it (`top_k_stack.graph_restore_layers`): conditionals whose
    forward is replayed and whose backward runs eagerly (declined here) answer as eager."""
    tkf, tlf, tks = S._modules()
    real = tks.graph_safe_layers
    monkeypatch.setattr(tks, "graph_safe_layers",
                        lambda layers, kind, B, options: kind == "forward" and real(layers, kind, B, options))
    b = 2
    pc = S._case(b, 0.5)[0]
    calls = [_call(b, k, None) for k in range(5)]
    want = _queries(pc, calls, False)
    with _graph_counts() as counts:
        got = _queries(pc, calls, True)
    assert counts[1] >= 2 * (len(calls) - 2), counts     # (the forwards replayed, the backwards eager)
    _same(got, want)


def _draws(pc, calls, graphs: bool, cond: bool, seen = None) -> list:
    """every call's draw inside a scope (`allow_cudagraph = graphs`), a seed a call: a conditional one after the call's
    marginal, else an unconditional one of its samples; `seen`: each call's draws' graphs, after it"""
    out = []
    with torch.no_grad(), juice.fast_inference(allow_cudagraph = graphs):
        for k, (x, miss, kw) in enumerate(calls):
            if cond:
                marginal(pc, x, missing_mask = miss, **kw)
            random.seed(k)
            torch.manual_seed(k)
            out.append(sample(pc, conditional = True, **kw).clone() if cond else
                       sample(pc, num_samples = x.size(0), **kw).clone())
            if seen is not None:
                seen.append(tuple(st["graph"] for st in pc.__dict__.get("_sample_scoped_states", {}).values()))
    return out


@pytest.mark.parametrize("b, rows, cluster", [(1, None, True), (2, None, True), (6, None, True), (16, None, True),
                                              (3, [0, 2, 2, 1], True), (2, None, False)])
@pytest.mark.parametrize("cond", [False, True])
def test_a_graph_scope_replays_the_draws(b, rows, cluster, cond, monkeypatch):
    """Inside a scope that records CUDA graphs a draw's top-down pass is captured at its first call and replayed after
    -- its `LowRank(top_k)` levels one walk prepared each call (`top_k_queries.prepare_walk`: its tables kept for the
    scope, re-pointed at the call's tensors): over calls whose tensors, evidence, tokens and masks are all new, every
    draw the scope's without graphs, seed for seed -- conditional (after the call's marginal) or not, a sample its own
    row or the rows map, by the cluster walk or a CTA a sample --; one graph call after call, gone with the scope."""
    S._modules()
    from pyjuice.parameterizations.lowrank import top_k_queries
    if top_k_queries._walk_module() is None:
        pytest.skip("the CUDA walk module did not build (its build log: why)")
    monkeypatch.setattr(top_k_queries, "WALK_CLUSTER", cluster)
    pc = S._case(b, 0.5, rows = rows)[0]
    calls = [_call(b, k, rows) for k in range(5)]
    want = _draws(pc, calls, False, cond)
    seen = []
    got = _draws(pc, calls, True, cond, seen)
    assert len(seen[0]) == 1 and seen[0][0] is not None and all(g == seen[0] for g in seen), seen
    assert not pc.__dict__.get("_sample_scoped_states")                # (gone with the scope)
    _same(got, want)
    assert not all(torch.equal(want[0], w) for w in want[1:])          # (the seeds' draws differ)


def test_a_draw_whose_levels_are_not_walked_stays_eager(monkeypatch):
    """Where no walk draws a draw's `LowRank(top_k)` levels (here: the walk off) the scoped pass draws them layer by
    layer, reading the call's tensors by address: no graph is captured (`top_k_stack.graph_safe_layers`), the draws
    eager's; and were the per-call check to let such a pass through, its capture would fail (`sample_sums` vetoes it,
    a warning) and the pass run eagerly, the draws again eager's."""
    tkf, tlf, tks = S._modules()
    from pyjuice.parameterizations.lowrank import top_k_queries
    monkeypatch.setattr(top_k_queries, "WALK", False)
    b = 2
    pc = S._case(b, 0.5)[0]
    calls = [_call(b, k, None) for k in range(3)]
    want = _draws(pc, calls, False, True)
    seen = []
    got = _draws(pc, calls, True, True, seen)
    assert all(g == () for g in seen), seen
    _same(got, want)
    real = tks.graph_safe_layers
    monkeypatch.setattr(tks, "graph_safe_layers",
                        lambda layers, kind, B, options: kind == "sample" or real(layers, kind, B, options))
    seen = []
    with pytest.warns(RuntimeWarning, match = "could not capture a draw"):
        got = _draws(pc, calls, True, True, seen)
    assert all(len(g) == 1 and g[0] is None for g in seen), seen
    _same(got, want)

"""
`LowRank(top_k)` leaves inside a `pyjuice.fast_inference` scope (`top_k_leaf_fused._kept_tables`): their log2 theta^T of
every category made at the scope's first forward and kept for it -- no pass making its own --, freed at its exit and at
any write of the parameters, none where the scope allows no copies. The values those of the passes outside a scope:
the forward's and the node values bit for bit (the same table entries, read at the categories' own rows), the
conditional's and the gradients up to the order of their adds; the draws following the posterior
(`lowrank_top_k_queries_test.py`).
"""

import importlib.util
import os

import pytest
import torch

import pyjuice as juice
from pyjuice.queries import conditional, marginal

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

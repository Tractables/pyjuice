import torch
import pyjuice as juice
import time
import pyjuice.nodes.distributions as dists
import math

import pytest


def test_soft_evidence_indicator_dist():

    device = torch.device("cuda:0")

    batch_size = 64
    num_vars = 7
    num_nodes = 16

    # Construct PC
    nis = [
        juice.inputs(v, num_nodes = num_nodes, dist = dists.SoftEvidenceIndicator(num_states = num_nodes)) for v in range(num_vars)
    ]

    np = juice.multiply(*nis)
    ns = juice.summate(np, num_nodes = 1)

    ns.init_parameters(perturbation = 4.0)

    pc = juice.compile(ns)
    pc.to(device)

    # Inputs
    data = torch.zeros([batch_size, num_vars], device = device)
    logits = torch.rand([batch_size, num_vars, num_nodes], device = device).log()

    input_layer = pc.input_layer_group[0]

    ###########################
    ## Forward pass runtests ##
    ###########################

    lls = pc(
        data,
        indicator_evidence_logp = logits
    )

    target_lls = (logits.sum(dim = 1) + ns._params.view(-1).log().to(device)[None,:]).logsumexp(dim = 1)

    assert torch.all(torch.abs(lls.view(-1) - target_lls) < 1e-3)

    ############################
    ## Backward pass runtests ##
    ############################

    logits_grad = torch.zeros_like(logits)

    pc.backward(
        data, allow_modify_flows = False, logspace_flows = True,
        indicator_evidence_logp = logits,
        indicator_evidence_logp_grad = logits_grad
    )

    vids = input_layer.vids[::num_nodes].view(-1).sort().indices
    target_logits_grad = pc.node_flows[1:1+num_vars*num_nodes,:].reshape(num_vars, num_nodes, batch_size).permute(2, 0, 1)[:,vids,:]
    
    assert torch.all(torch.abs(logits_grad - target_logits_grad) < 1e-5)


def test_soft_evidence_indicator_copies():
    """The distribution holds jitted kernels: it has to survive `deepcopy` (what `InputNodes.duplicate` does) and
    pickle, rebuilt by its constructor."""
    import copy
    import pickle

    d = dists.SoftEvidenceIndicator(num_states = 24)
    for e in (copy.deepcopy(d), pickle.loads(pickle.dumps(d))):
        assert isinstance(e, dists.SoftEvidenceIndicator) and e.num_states == 24
        assert e.get_signature() == d.get_signature()
        assert len(e.post_fw_fns) == 1 and len(e.post_bp_fns) == 1
    cls, kwargs = d._get_constructor()
    assert cls(**kwargs).num_states == 24


def test_soft_evidence_indicator_duplicate_hmm():
    """An HMM whose leaves are DUPLICATES of one `SoftEvidenceIndicator` vector (state j of every variable: "the
    variable is j"), against the same chain written out: the log-likelihood of soft evidence and the flows into the
    leaves (the posterior of every variable's states)."""

    device = torch.device("cuda:0")

    batch_size, num_vars, num_states = 16, 5, 32

    with juice.set_block_size(block_size = 8):
        leaf = juice.inputs(num_vars - 1, num_node_blocks = num_states // 8,
                            dist = dists.SoftEvidenceIndicator(num_states = num_states))
        leaves = {num_vars - 1: leaf}
        zs, first = leaf, None
        for v in range(num_vars - 2, -1, -1):
            xs = leaf.duplicate(v, tie_params = True)
            leaves[v] = xs
            if first is None:
                ns = first = juice.summate(zs, num_node_blocks = num_states // 8)
            else:
                ns = first.duplicate(zs, tie_params = True)
            zs = juice.multiply(xs, ns)
        root = juice.summate(zs, num_node_blocks = 1, block_size = 1)

    g = torch.Generator().manual_seed(0)
    trans = torch.softmax(torch.randn(num_states, num_states, generator = g) * 2, dim = 1)
    start = torch.softmax(torch.randn(1, num_states, generator = g), dim = 1)
    first.set_params(trans)
    root.set_params(start)

    pc = juice.compile(root)
    pc.to(device)

    data = torch.zeros([batch_size, num_vars], dtype = torch.long, device = device)
    logits = (torch.rand([batch_size, num_vars, num_states], generator = g) + 1e-3).log().to(device)
    logits[0] = 0.0                                             # no evidence: every variable summed out
    logits[1, 2] = -1.0e4                                       # hard evidence: variable 2 is state 5
    logits[1, 2, 5] = 0.0

    lls = pc(data, indicator_evidence_logp = logits)
    logits_grad = torch.zeros_like(logits)
    pc.backward(data, allow_modify_flows = False, logspace_flows = True,
                indicator_evidence_logp = logits, indicator_evidence_logp_grad = logits_grad)

    # the same chain by hand (float64): forward and backward messages
    ev = logits.double().cpu()
    lt, lp = trans.double().log(), start.double().log().view(-1)
    f = [lp[None, :] + ev[:, 0]]
    for v in range(num_vars - 1):
        f.append(torch.logsumexp(f[-1][:, :, None] + lt[None], dim = 1) + ev[:, v + 1])
    b = [torch.zeros_like(f[0])]
    for v in range(num_vars - 2, -1, -1):
        b.append(torch.logsumexp(lt[None] + (ev[:, v + 1] + b[-1])[:, None, :], dim = 2))
    b = b[::-1]
    target_lls = torch.logsumexp(f[-1], dim = 1)
    target_post = torch.stack([f[v] + b[v] for v in range(num_vars)], dim = 1) - target_lls[:, None, None]

    assert torch.all(torch.abs(lls.view(-1).double().cpu() - target_lls) < 1e-3)
    assert abs(float(lls.view(-1)[0])) < 1e-4                   # (no evidence: the circuit is normalized)
    assert torch.all(torch.abs(logits_grad.double().cpu().exp() - target_post.exp()) < 1e-4)


if __name__ == "__main__":
    test_soft_evidence_indicator_dist()
    test_soft_evidence_indicator_copies()
    test_soft_evidence_indicator_duplicate_hmm()

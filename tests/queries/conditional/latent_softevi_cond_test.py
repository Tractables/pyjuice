"""`juice.queries.conditional` on `LatentSoftEvidence` inputs: each target latent-evidence variable's conditional over
its states given the soft evidence of the variables that are not targets (the targets' own evidence left out, all of
them open) -- against brute force on a mixture (smooth, decomposable), and the definition for any circuit: the gradient
of the log-likelihood with respect to a target's evidence (the targets open), normalized over its states."""
import pytest
import torch

import pyjuice as juice
import pyjuice.nodes.distributions as dists

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU")


def _mixture(S, K, N, group_size, seed = 0):
    """sum_z pi_z prod_v sum_i theta_v[z, i] w_v(i), w_v(i) = exp(e[v, i // group_size]): S latent-evidence variables of K
    states, N components -> (root, [emission sums])"""
    torch.manual_seed(seed)
    ems = []
    for v in range(S):
        leaf = juice.inputs(v, num_nodes = K, dist = dists.LatentSoftEvidence(group_size = group_size))
        ems.append(juice.summate(leaf, num_nodes = N))
    root = juice.summate(juice.multiply(*ems), num_nodes = 1)
    root.init_parameters(perturbation = 2.0)
    return root, ems


def _brute(root, ems, e, targets, group_size):
    """float64: P(x_t = i | the evidence of the variables that are not targets) [B, len(targets), K]"""
    pi = root.get_params(as_matrix = True).double().view(-1).to(e.device)                    # [N]
    th = [em.get_params(as_matrix = True).double().to(e.device) for em in ems]               # [N, K] each
    K = th[0].size(1)
    w = e.double().exp().repeat_interleave(group_size, dim = 2)[:, :, :K]                     # [B, S, K]
    w[:, list(targets)] = 1.0                                                                  # (the targets open)
    per = torch.stack([w[:, v] @ th[v].t() for v in range(len(ems))], 1)                      # [B, S, N]: sum_i theta w
    out = []
    for t in targets:
        rest = torch.ones_like(per[:, 0])
        for v in range(len(ems)):
            if v != t:
                rest = rest * per[:, v]
        joint = (pi * rest) @ th[t]                                                            # [B, K]
        out.append(joint / joint.sum(-1, keepdim = True))
    return torch.stack(out, 1)


@cuda_only
@pytest.mark.parametrize("group_size", [1, 2])
def test_latent_soft_evidence_conditional(group_size):
    dev = torch.device("cuda:0")
    S, K, N, B = 4, 8, 6, 32
    root, ems = _mixture(S, K, N, group_size)
    pc = juice.compile(root, verbose = False).to(dev)
    torch.manual_seed(1)
    e = (torch.randn(B, S, K // group_size, device = dev) * 2).contiguous()
    x = torch.zeros(B, S, dtype = torch.long, device = dev)
    targets = [2, 0]

    q = juice.queries.conditional(pc, x, target_vars = targets, latent_evidence_logp = e)
    assert q.shape == (B, len(targets), K)
    ref = _brute(root, ems, e, targets, group_size)
    assert torch.allclose(q.double(), ref, atol = 1e-5, rtol = 1e-4), float((q.double() - ref).abs().max())

    # the targets' own evidence is left out
    e2 = e.clone()
    e2[:, targets] = torch.randn(B, len(targets), K // group_size, device = dev) * 5
    q2 = juice.queries.conditional(pc, x, target_vars = targets, latent_evidence_logp = e2.contiguous())
    assert torch.allclose(q2, q, atol = 1e-6)

    # the definition for any circuit: the normalized gradient of the log-likelihood in the (opened) target's evidence
    if group_size == 1:
        eo = e.clone()
        eo[:, targets] = 0.0
        eo.requires_grad_(True)
        ll = pc(x, latent_evidence_logp = eo, differentiable = True)
        g, = torch.autograd.grad(ll.sum(), eo)
        gq = g[:, targets] / g[:, targets].sum(-1, keepdim = True)
        assert torch.allclose(q, gq, atol = 1e-5), float((q - gq).abs().max())


@cuda_only
def test_latent_soft_evidence_conditional_needs_its_evidence():
    dev = torch.device("cuda:0")
    root, ems = _mixture(3, 4, 4, 1)
    pc = juice.compile(root, verbose = False).to(dev)
    with pytest.raises(ValueError):
        juice.queries.conditional(pc, torch.zeros(8, 3, dtype = torch.long, device = dev), target_vars = [0])

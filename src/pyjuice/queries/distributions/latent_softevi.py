"""
:class:`~pyjuice.nodes.distributions.LatentSoftEvidence` input layers. Node ``(v, i)`` -- state ``i`` of the
latent-evidence variable ``v`` -- takes the value ``latent_evidence_logp[b, v, i]`` (log space; entry ``i //
group_size`` with grouping); the distribution holds no parameters.

``forward`` is the layer's own, every TARGET variable opened -- its nodes ``0`` in log space: the targets' own evidence
left out, as missing variables' -- so what ``conditional`` conditions on is the evidence of the variables that are not
targets. ``backward`` gives each target's conditional over its states from the node flows: the targets open, the flow
of node ``(v, i)`` is its share of the likelihood,

    P(x_v = i | e)  =  F(v, i) / sum_i' F(v, i')

-- ``P(o | e)`` where the circuit is smooth and decomposable (each target's marginal given the non-targets' evidence);
for any circuit, the gradient of the log-likelihood with respect to the target's evidence (the targets open),
normalized over its states. One pass for every target.
"""

from __future__ import annotations

import torch
from typing import Optional

from pyjuice.nodes.distributions.latent_softevi import _layer_latent_dims
from .common import targets


def forward(layer, inputs: torch.Tensor, node_mars: torch.Tensor, missing_mask: Optional[torch.Tensor] = None, **kwargs):

    if kwargs.get("latent_evidence_logp", None) is None:
        raise ValueError("A conditional query of a `LatentSoftEvidence` layer needs its `latent_evidence_logp`.")
    assert inputs.dim() == 2, "`LatentSoftEvidence` reads its evidence from `latent_evidence_logp`; the inputs are " \
                              "the circuit's usual [B, num_vars]."
    layer.forward(data = inputs.permute(1, 0).contiguous(), node_mars = node_mars, missing_mask = missing_mask, **kwargs)

    # the targets open: their own evidence left out
    t = targets(layer, kwargs.get("target_vars", None), node_mars.device)
    if t.nodes.numel() > 0:
        node_mars[layer._output_ind_range[0] + t.nodes] = 0.0


def backward(layer, inputs: torch.Tensor, node_flows: torch.Tensor, node_mars: torch.Tensor,
             params: Optional[torch.Tensor] = None, **kwargs):

    assert kwargs.get("logspace_flows", False), "The conditional backward reads log-space flows (`logspace_flows = True`)."
    if kwargs.get("latent_evidence_logp_grad", None) is not None:
        raise ValueError("A conditional query does not compute `latent_evidence_logp_grad`.")

    device = node_flows.device
    batch_size = node_flows.size(1)
    num_latents = _layer_latent_dims(layer)[1]
    t = targets(layer, kwargs.get("target_vars", None), device)

    # each target node's log flow at [b, its target's row, its state]; -inf where a target has no such node
    logits = torch.full([batch_size, t.num_targets, num_latents], -float("inf"), dtype = torch.float32, device = device)
    if t.nodes.numel() > 0:
        states = layer.nids[t.nodes].long()
        logits[:, t.rows_of, states] = node_flows[layer._output_ind_range[0] + t.nodes].t().float()

    m = logits.amax(dim = 2, keepdim = True)
    probs = torch.exp(logits - torch.where(torch.isfinite(m), m, 0.0))
    probs /= (probs.sum(dim = 2, keepdim = True) + 1e-38)                   # (a target no likelihood reaches: zeros)
    return probs

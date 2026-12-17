"""
The input layers' part of the queries in :mod:`pyjuice.queries`, one module per distribution, named as in
:mod:`pyjuice.nodes.distributions`. ``marginal`` and ``conditional`` run the circuit's own inner layers; at its input
layers they call the module of each layer's distribution, found by the layer's ``dist_signature``. Each module provides

* ``forward(layer, inputs, node_mars, missing_mask = None, **kwargs)``: the layer's node values under the query's data
  (``[B, num_vars]`` hard evidence, or ``[B, num_vars, num_cats]`` soft evidence where the module takes it), written
  into its rows of ``node_mars``; a module that sets ``NODE_RUNS`` also takes ``node_runs`` -- ``(start, end)`` ranges
  of the layer's nodes, the only ones it must compute (see :meth:`~pyjuice.layer.InputLayer._forward_runs`);
* ``backward(layer, inputs, node_flows, node_mars, params = None, **kwargs) -> torch.Tensor``: the conditional
  probabilities of the query's target variables (``target_vars`` in ``kwargs``), from the flows of the layer's nodes;
  a module that sets ``OVER_CANDIDATES`` also takes ``over_candidates`` (the probabilities of each target's candidates,
  `[B, targets, C]`, in place of its categories').

A layer whose distribution has no module here is refused: the query then needs its own ``fw_input_fn`` /
``bk_input_fn``.
"""

from . import categorical, discrete_logistic, external_categorical, latent_softevi, softevi_categorical


MODULES = {
    "Categorical": categorical,
    "DiscreteLogistic": discrete_logistic,
    "ExternProductCategorical": external_categorical,
    "ExternSoftEvidenceCategorical": softevi_categorical,
    "LatentSoftEvidence": latent_softevi,
}


def _module(layer):
    """The query module of ``layer``'s distribution (grouped `LatentSoftEvidence` layers: `LatentSoftEvidence_g<k>`, the
    same module), or None."""
    sig = layer.dist_signature
    module = MODULES.get(sig)
    if module is None and sig.startswith("LatentSoftEvidence_g"):
        module = latent_softevi
    return module


def takes_node_runs(layer) -> bool:
    """Whether the forward of ``layer`` can compute some of its nodes only (``node_runs``): its module says so, and the
    layer runs no post-processing kernels over all of its nodes."""
    return bool(getattr(_module(layer), "NODE_RUNS", False)) and not layer.post_fw_fns


def forward(layer, inputs, node_mars, **kwargs) -> None:
    """The forward pass of the input layer ``layer``, by its distribution's module."""
    module = _module(layer)
    if module is None:
        raise TypeError(f"Unknown/unsupported layer type {type(layer)} for the forward pass. Please implement and provide your own `fw_input_fn`.")

    module.forward(layer, inputs, node_mars, **kwargs)


def backward(layer, inputs, node_flows, node_mars, over_candidates: bool = False, **kwargs):
    """The conditional probabilities the input layer ``layer`` gives, by its distribution's module -- over the
    candidates of its soft evidence where ``over_candidates`` (a module that sets ``OVER_CANDIDATES``)."""
    module = _module(layer)
    if module is None:
        raise TypeError(f"Unknown/unsupported layer type {type(layer)} for the backward pass. Please implement and provide your own `bk_input_fn`.")
    if over_candidates:
        if not getattr(module, "OVER_CANDIDATES", False):
            raise ValueError(f"`over_candidates`: the conditional of a {layer.dist_signature} layer is over its "
                             f"categories; only soft evidence over candidates (`SoftEvidenceCategorical`) has them.")
        return module.backward(layer, inputs, node_flows, node_mars, layer.params, over_candidates = True, **kwargs)

    return module.backward(layer, inputs, node_flows, node_mars, layer.params, **kwargs)

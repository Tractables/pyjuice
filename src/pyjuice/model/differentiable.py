"""
Log-likelihoods differentiable in the per-sample tensors of a call (:class:`_DifferentiableLLs`): when a tensor handed to
`pc(...)` requires grad -- an external parameter (`external_params` / `sum_external_params`) or an input distribution's
evidence that has a gradient (`categorical_evidence_logp`, ...: a keyword whose `<name>_grad` the distribution takes) --
the forward returns log-likelihoods whose `backward` reaches them, so a network that made them trains by plain autograd:

.. code-block:: python

    ll = pc(x, external_params = {"tr": (A, B)}, categorical_evidence_logp = lp)          # A, B, lp require grad
    (ll_all - ll_vis).sum().backward()                                                    # any signs, any weights

The gradient of `sum_b w_b log p_b` for the upstream weights `w`: ONE backward of the circuit (log-space flows) at |w|,
each sample's gradients -- the per-sample ones a backward writes -- times the sign of its weight (a sample's flows all
scale with its own weight). Where the circuit's latest pass is not this call's forward (another forward or backward
ran since: the circuit keeps the node values of its latest forward only) the backward runs the forward again first. With
`external_params_rows` the backward itself adds each sample's gradient, times its sign, into the row of the tensors it
read (`EXTERNAL_PARAMS_GRAD_SIGNS_KWARG`): no gradient a sample is kept. The circuit's own
parameters get no gradient here: their EM statistics are a backward of their own, on the pass they train on -- or, with
the call's `param_flows_mask` (the samples of that pass), this backward's too: the flows of those samples added into
the parameter flows (`backward(param_flows_mask = ...)`), weighted by |w| as every flow of the pass is, and so is the EM
step's normalizer (`_cum_flow`). A sample of negative weight adds its statistics with their phases exchanged where the
parameterization keeps a denominator statistic (`LowRank`'s "exp_sum" form: its F+ into F-, its F- into F+, so that F+ -
F- is the gradient of the signed sum and both stay counts; `LL_SIGNS_KWARG`).

With the call's `param_flows_weights` the statistics take those weights instead of w: the backward runs at |v| (the
signs v's), and each sample's gradients are scaled by w / |v| (folded into the rows with the signs) -- the statistics
then do not depend on how the loss is normalized (a loss divided by a batch's count gives gradients so divided, and
the statistics of the paths' own weights), as when they are gathered by a backward of their own.

A conditional in one call -- both of its passes one batch, the samples of a pass reading the same rows of tensors:

.. code-block:: python

    rows = torch.arange(n).repeat(2)                                                      # (each pass: rows 0 .. n - 1)
    ll = pc(x.repeat(2, 1), missing_mask = torch.cat([no_mask, m]), external_params = ext, external_params_rows = rows,
            categorical_evidence_logp = lp.repeat(2, 1, 1), differentiable = True)
    (ll[:n] - ll[n:]).sum().backward()                                                    # one forward, one backward
"""

from __future__ import annotations

import torch

from pyjuice.layer.parameterized_sum_layer import EXTERNAL_PARAMS_KWARG, EXTERNAL_PARAMS_GRAD_KWARG, \
    EXTERNAL_PARAMS_ROWS_KWARG, EXTERNAL_PARAMS_GRAD_SIGNS_KWARG, LL_SIGNS_KWARG, CHILD_MASS_KWARG


def _evidence_names(pc) -> set:
    """The input layers' call keywords that have a gradient keyword of their own (`<name>_grad`)."""
    names = pc.__dict__.get("_diff_evidence_names")
    if names is None:
        names = set()
        for layer in pc.input_layer_group:
            kws = set(getattr(layer.dist, "call_kwargs", ()))
            names |= {k[:-len("_grad")] for k in kws if k.endswith("_grad") and k[:-len("_grad")] in kws}
        pc.__dict__["_diff_evidence_names"] = names
    return names


def differentiable_entries(pc, given: dict) -> list:
    """`[(kind, key, slot, tensor)]`: the tensors of the call's keywords `given` that require grad -- `("ext", group or
    node, slot, t)` for an external parameter, `("evi", name, None, t)` for evidence."""
    out = []
    ext = given.get(EXTERNAL_PARAMS_KWARG)
    if isinstance(ext, dict):
        for key, tensors in ext.items():
            ts = (tensors,) if torch.is_tensor(tensors) else tuple(tensors)
            for slot, t in enumerate(ts):
                if torch.is_tensor(t) and t.requires_grad:
                    out.append(("ext", key, slot, t))
    for name in _evidence_names(pc):
        t = given.get(name)
        if torch.is_tensor(t) and t.requires_grad:
            out.append(("evi", name, None, t))
    return out


def _detached(given: dict) -> dict:
    """The call's keywords with every tensor detached (the external parameters' and the child masses' too)."""
    out = {}
    for k, v in given.items():
        if k in (EXTERNAL_PARAMS_KWARG, CHILD_MASS_KWARG) and isinstance(v, dict):
            out[k] = {key: (t.detach() if torch.is_tensor(t) else tuple(x.detach() for x in t)) for key, t in v.items()}
        else:
            out[k] = v.detach() if torch.is_tensor(v) else v
    return out


class _DifferentiableLLs(torch.autograd.Function):
    """`lls` as an op of the call's tensors that require grad (`differentiable_entries`); see the module's notes."""

    @staticmethod
    def forward(ctx, lls, pc, inputs, given, entries, pmask, sweights, *tensors):
        ctx.pc, ctx.inputs, ctx.given, ctx.entries, ctx.pmask, ctx.sweights = pc, inputs, given, entries, pmask, sweights
        ctx.run = pc.__dict__.get("_num_runs", 0)                        # (this forward's place among the circuit's passes)
        return lls.clone()

    @staticmethod
    def backward(ctx, grad):
        pc, inputs, entries = ctx.pc, ctx.inputs, ctx.entries
        given = _detached(ctx.given)
        assert grad.dim() == 2 and grad.size(1) == 1, "Differentiable log-likelihoods: circuits with one root node."
        w = grad[:, 0].float()
        ext = given.get(EXTERNAL_PARAMS_KWARG) or {}
        rows = given.get(EXTERNAL_PARAMS_ROWS_KWARG)
        # (no early exit where every weight is zero: deciding it would synchronize with the device; the backward at zero
        # weights gives zero gradients and adds nothing to the EM statistics)
        rest = {k: v for k, v in given.items() if k not in (EXTERNAL_PARAMS_KWARG, CHILD_MASS_KWARG)}
        sign = torch.where(w < 0, -1.0, 1.0)
        v = ctx.sweights
        if v is None:                                                     # (the statistics at |w|: a sample's gradients
            run, mult, ssign = w.abs(), sign, sign                        #  its flows times its sign)
        else:                                                             # (at |v|: a sample's gradients its flows times
            v = v.float()                                                 #  w / |v|, its statistics' phases v's)
            run = v.abs()
            mult = torch.where(run > 0, w / run.clamp_min(1e-38), torch.zeros_like(w))
            ssign = torch.where(v < 0, -1.0, 1.0)
            torch._assert_async(((run > 0) | (w == 0)).all(), "`param_flows_weights`: 0 where the upstream gradient is not")
        # (with a map of rows the backward folds the samples' gradients into the tensors' rows, each times its multiplier:
        # the destinations have the tensors' own batch)
        fold = {EXTERNAL_PARAMS_GRAD_SIGNS_KWARG: mult} if rows is not None else {}
        # (where the backward takes parameter flows, the samples' signs too: a parameterization that keeps a denominator
        #  statistic adds a negative sample's phases exchanged -- `LL_SIGNS_KWARG`)
        if ctx.pmask is not None:
            fold = dict(fold, **{LL_SIGNS_KWARG: ssign})
        # (the external gradients' destinations unzeroed: the backward initializes every one it is handed -- zeroed, or
        # stored by its first writer, or copied out of its own buffer; the evidence's are added into, from zero)
        ext_grads = {}
        for kind, key, _, _ in entries:
            if kind == "ext" and key not in ext_grads:
                ts = ext[key]
                ext_grads[key] = torch.empty_like(ts) if torch.is_tensor(ts) else tuple(torch.empty_like(t) for t in ts)
        evi_grads = {f"{key}_grad": torch.zeros_like(given[key]) for kind, key, _, _ in entries if kind == "evi"}
        with torch.no_grad():
            if pc.__dict__.get("_num_runs", 0) != ctx.run or pc.__dict__.get("_staged_external_released", False):
                pc(inputs, **given)                                       # (another pass ran since, or this one's tensors
                                                                          # were released by an earlier backward of the
                                                                          # graph: this call's values)
            pc.backward(inputs, ll_weights = run, compute_param_flows = ctx.pmask is not None,
                        param_flows_mask = ctx.pmask, logspace_flows = True, keep_input_flows = False,
                        allow_modify_flows = False, **rest, **evi_grads, **fold,
                        **({EXTERNAL_PARAMS_GRAD_KWARG: ext_grads} if ext_grads else {}))
            pc._release_external_params_grads()                           # (the destinations: autograd's from here)
            pc._release_external_params()                                 # (and the call's tensors)
        out = []
        for kind, key, slot, t in entries:
            if kind == "ext":
                g = ext_grads[key]
                g = g if torch.is_tensor(g) else g[slot]
                if fold:
                    out.append(g.to(t.dtype))                             # (signed and folded by the backward)
                    continue
            else:
                g = evi_grads[f"{key}_grad"]
                if g.size(0) != w.size(0):
                    out.append(g.to(t.dtype))                         # (evidence of the rows' batch: signed and folded)
                    continue
            out.append((g * mult.view(-1, *([1] * (g.dim() - 1))).to(g.dtype)).to(t.dtype))
        return (None, None, None, None, None, None, None, *out)

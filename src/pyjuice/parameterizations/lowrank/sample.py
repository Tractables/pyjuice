"""
Sampling under :class:`~pyjuice.parameterizations.low_rank.LowRank` (:class:`_SampleMixin`, one of its bases): every selected
node's child drawn in proportion to its effective parameters (`sample_kernels`), in every form without `top_k` -- `"exp_sum"`
(with `terms`, `child_log_prior`, a map of rows) and `"sum_exp"` --, against the structural frontier layout or a list of
selected pairs. `top_k`'s draws: `top_k_queries`.
"""

from __future__ import annotations

import random
from typing import Optional

import torch
import triton

from .forward import _rows_kwarg

#: the children a program weighs at a time (a node vector of more: in tiles, each weighed twice)
SAMPLE_TILE = 1024
#: the ranks multiplied at a time
SAMPLE_RANKS = 16


def _scope_places(layer, ns, device) -> torch.Tensor:
    """`[1]` long: where `ns`'s scope stands among the layer's -- its one row of the frontier's (`ScopePlan.sum_rows`)."""
    kept = layer.__dict__.setdefault("_lr_sample_places", {})
    at = kept.get(id(ns))
    if at is None or at.device != device:
        k = next(k for k, scope in enumerate(layer.scopes) if scope == ns.scope)
        at = kept[id(ns)] = torch.tensor([k], dtype = torch.long, device = device)
    return at


class _SampleMixin:
    """Sampling under :class:`~pyjuice.parameterizations.low_rank.LowRank`, one of its bases."""

    def _sample_theta(self, layer, geo, src, params, records: Optional[dict]) -> tuple:
        """`(tensor, p0, Nb, cbs, bs)`: the shared parameters as the kernel addresses them -- read in place where they lie
        block-major (`_geometry`'s `grid`), else a dense `[M, N]` copy (one a draw for the layers that share them)."""
        if geo["grid"] is not None:
            _, _, Nb, cbs, bs = geo["grid"]
            return params, geo["p0"], Nb, cbs, bs
        key = ("lr_theta", id(src))
        theta = None if records is None else records.get(key)
        if theta is None:
            theta = self._dense_params(geo, params).contiguous()
            if records is not None:
                records[key] = theta
        return theta, 0, 1, geo["N"], 1

    def _draw(self, layer, ns_tensors, element_mars, params, node_samples, element_samples, grid, row, ind_b, target,
              seed_ptr, seed: int, rnd, rnd_offset: int, conditional: bool, kwargs: dict) -> None:
        """Each node vector's draws, a launch each. `grid`: `grid(ns, rows, target) -> (launch grid, rows, targets)`."""
        from pyjuice.layer.parameterized_sum_layer import QUERY_RECORDS_KWARG
        from .sample_kernels import _lr_sample_kernel
        self._require_full_supply(layer, ns_tensors)
        B, dev = node_samples.size(1), node_samples.device
        none_l = torch.empty(0, dtype = torch.long, device = dev)
        none_f = torch.empty(0, dtype = torch.float32, device = dev)
        if conditional:
            assert element_mars.dtype == torch.float32 and element_mars.stride(1) == 1 and element_mars.stride(0) == B, \
                "the element values [elements, B] float32, batch innermost"
        emap = kwargs.get(_rows_kwarg())
        for info, tensors in ns_tensors:
            geo = self._geometry(layer, info, dev)
            src = info.ns.get_source_ns() if info.ns.is_tied() else info.ns
            theta, p0, Nb, cbs, bs = self._sample_theta(layer, geo, src, params, kwargs.get(QUERY_RECORDS_KWARG))
            # the terms read in place, up to two; more: as the one pair they stand for
            if self.terms is not None and len(self.terms) <= 2:
                terms = [(tensors[2 * t], tensors[2 * t + 1], term.rank,
                          None if term.child_columns is None else term.columns_on(dev)) for t, term in enumerate(self.terms)]
            else:
                A, Bm = self._as_given(tensors)
                terms = [(A, Bm, A.size(2), None)]
            args = []
            for A, Bm, rank, cols in (terms + [(none_f, none_f, 0, None)])[:2]:
                at = lambda x: tuple(x.stride()) if x.dim() == 3 else (0, 0, 0)
                args += [A, *at(A), Bm, *at(Bm), rank, none_l if cols is None else cols]
            C = tensors[self.prior_slot] if self.child_log_prior else None
            shape, rows, targets = grid(info.ns, row, target)
            BLOCK_N = max(2, min(SAMPLE_TILE, triton.next_power_of_2(geo["N"])))
            _lr_sample_kernel[shape](
                node_samples, element_samples, rows, none_l if ind_b is None else ind_b, targets, B,
                info.nid_start, geo["M"], theta, p0, Nb, cbs, bs, geo["rows"], geo["kids"], geo["N"],
                element_mars if conditional else none_f, none_l if emap is None else emap, *args,
                none_f if C is None else C, *((0, 0) if C is None else C.stride()),
                none_l if seed_ptr is None else seed_ptr, seed, none_f if rnd is None else rnd, rnd_offset,
                PAIRS = int(ind_b is not None), RND_BUF = int(rnd is not None), MAPPED = int(emap is not None),
                COND = int(conditional), MIXTURE = int(self.form == "sum_exp"), TWO = int(len(terms) == 2),
                COLS0 = int(terms[0][3] is not None), COLS1 = int(len(terms) == 2 and terms[1][3] is not None),
                PRIOR = int(C is not None), BLOCK_N = BLOCK_N, TILES = triton.cdiv(geo["N"], BLOCK_N), RB = SAMPLE_RANKS)

    def sample_layer(self, layer, ns_tensors, node_mars, element_mars, params, node_samples, element_samples, rows,
                     erows, seed_ptr, conditional: bool = False, **kwargs) -> None:
        """The draw against the structural frontier layout: a program a live sample of each node vector's row."""
        B = node_samples.size(1)

        def grid(ns, row, target):
            at = _scope_places(layer, ns, row.device)
            return (1, B), row.index_select(0, at), target.index_select(0, at)

        self._draw(layer, ns_tensors, element_mars, params, node_samples, element_samples, grid, rows, None, erows,
                   seed_ptr, 0, None, 0, conditional, kwargs)

    def sample_layer_pairs(self, layer, ns_tensors, node_mars, element_mars, params, node_samples, element_samples,
                           ind_target, ind_n, ind_b, conditional: bool = False, rnd = None, rnd_offset = 0,
                           **kwargs) -> None:
        """The draw of a list of selected (frontier row, sample) pairs: the same weights (`sample_layer`'s kernel)."""
        if self.top_k is not None:
            return super().sample_layer_pairs(layer, ns_tensors, node_mars, element_mars, params, node_samples,
                                              element_samples, ind_target, ind_n, ind_b, conditional = conditional,
                                              rnd = rnd, rnd_offset = rnd_offset, **kwargs)
        if ind_n.numel() == 0:
            return None
        self._draw(layer, ns_tensors, element_mars, params, node_samples, element_samples,
                   lambda ns, row, target: ((row.numel(),), row, target), ind_n, ind_b, ind_target, None,
                   random.randint(0, 2 ** 31), rnd, rnd_offset, conditional, kwargs)

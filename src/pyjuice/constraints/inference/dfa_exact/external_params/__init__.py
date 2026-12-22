"""
External sum parameterizations under a constraint, in the dfa_exact backend (:mod:`pyjuice.parameterizations`):
sum node groups whose weights a query's per-sample inputs change (``pc(x, sum_external_params = ...)``), as
:mod:`pyjuice.constraints.distributions` are the input nodes'. A decoder takes those inputs for its whole session (see
:meth:`~pyjuice.constraints.ConstrainedCircuit.decoder`), with the library's own rules: keyed by node group, or by a
group registered with ``pc.register_external_params_group``; a sum layer given none is a plain sum layer.

One module per parameterization, named as in :mod:`pyjuice.parameterizations`. Each provides

* ``refusal(ns) -> Optional[str]``: why the backend cannot serve one of its node groups (None if it can);
* ``cells(pc)``: where every node group's inputs are in a session's row of them, one row per sample;
* ``edge_tables(cells, layer, nids, cids, elem_first, dev)``: what every compiled edge of one of its sum layers reads
  of them (the layer's node blocks ``nids`` and children ``cids``, as the backend's sum kernels take them);
* ``session_inputs(pc, cells, value)``: a session's ``sum_external_params``, checked against the PC, in its rows;
* ``log_normalizers(pc, cells, inputs)``: every node's ``log Z`` of every sample;

and the helpers the backend's lifted sum kernels call where a layer has inputs (see
:mod:`..kernels.sum`) -- or, where the kernels know no such sum, ``refusal`` and a translation of the circuit into one
they do (:func:`.low_rank.translate`).

Only the parameterizations in :data:`SUPPORTED` can be compiled under a constraint, matched by exact type.
"""

from typing import Optional

from pyjuice.parameterizations import BlockScale, LowRank

from . import block_scale, low_rank

#: the module of every supported parameterization, by exact type
SUPPORTED = {BlockScale: block_scale, LowRank: low_rank}


def lookup(parameterization) -> Optional[object]:
    """The module of ``parameterization``' exact type in :data:`SUPPORTED`, or None."""
    return SUPPORTED.get(type(parameterization))

"""
Input nodes whose distribution is a sample's own (:class:`SampleCategorical`): what a low-rank sum over one variable's
Categorical nodes becomes in the circuit the ``dfa_exact`` backend translates a PC with low-rank sums into
(:mod:`~pyjuice.constraints.inference.dfa_exact.external_params.low_rank`). Not one a user's circuit has.

Every node ``i`` weighs the ``K`` values its variable ranges over by ``q_b[i, k]`` in sample ``b`` of the query's tables
(``sample_tables``, a :class:`~pyjuice.constraints.inference.dfa_exact.external_params.low_rank.TokenTables`): the
constraint's tokens, or slots that stand for tokens of the sample's own (its ``ids``). A token class's mass is ``log sum_k
q_b[i, k]`` over the slots whose token is of the class, however far apart they lie; an observed token's value ``log q_b[i,
k]`` of its slot, -inf where no slot stands for it. The nodes have no parameters, and no class is enumerated for them: a
sample's weights differ by node, where soft evidence has one a token
(:class:`~pyjuice.constraints.distributions.SampleInputs`). The conditionals score them on their own
(:func:`~pyjuice.constraints.inference.dfa_exact.kernels.score.sample_tables.score_sample_tables`).
"""

import weakref
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import triton.language as tl

from pyjuice.nodes.distributions import Categorical
from pyjuice.utils.kernel_launcher import triton_jit
from pyjuice.utils.util import host_cdiv

from . import SampleInputs

__all__ = ["SampleCategorical", "SampleTables", "KEYWORDS", "num_values", "class_mass_rows", "class_masses", "token_probs",
           "check_inputs", "sample_rows", "sample_inputs", "input_values"]

KEYWORDS = ("sample_tables",)


class SampleCategorical(Categorical):
    """A Categorical over ``num_cats`` values whose probabilities a query gives (see the module docstring)."""

    def get_signature(self):
        return "SampleCategorical"

    def num_parameters(self):
        return 1                                                            # (never read)

    def num_param_flows(self):
        return 0

    def init_parameters(self, num_nodes: int, perturbation: float = 2.0, params = None, **kwargs):
        return torch.zeros(num_nodes)

    def normalize_parameters(self, params: torch.Tensor):
        return params

    def _get_constructor(self):
        return SampleCategorical, {"num_cats": self.num_cats}


@dataclass
class SampleTables:
    """
    What a query reads of the layer's tables besides their class masses (``SampleInputs.data``).

    :ivar logq: ``log q``, fp32 [batch, nodes of the layer, K]
    :ivar tokens: int32 [batch or 1, variables, K]: every slot's token, -1 for none
    :ivar var_row: int64 [nodes], every node's row of ``tokens``; ``variables``: int64, the variables by row
    :ivar first: the layer's first node
    :ivar direct: the slots are the tokens
    :ivar vocab: how many tokens there are
    """

    logq: torch.Tensor
    tokens: torch.Tensor
    var_row: torch.Tensor
    variables: torch.Tensor
    first: int
    direct: bool
    vocab: int

    def columns(self, nodes) -> Optional[np.ndarray]:
        """Which of a position's input nodes (host int64: their rows of ``node_mars``) are the layer's; None: none."""
        at = np.nonzero((nodes >= self.first) & (nodes < self.first + self.logq.size(1)))[0]
        return at if at.size else None


def num_values(dist) -> int:
    return dist.num_cats


def class_mass_rows(layer) -> torch.Tensor:
    """Every node's place among its variable's nodes: the nodes of a position read a row each, and positions alike share
    a row group (:class:`~pyjuice.constraints.inference.dfa_exact.kernels.score.ScoreTables`)."""
    return _structure(layer)["place"]


def class_masses(layer, classes, out = None) -> torch.Tensor:
    """-inf: a query always has tables (the rows are never read)."""
    if out is None:
        out = torch.empty(int(class_mass_rows(layer).max()) + 1, classes.num_stored, device = layer.params.device)
    return out.fill_(-float("inf"))


def token_probs(layer, rows, out: torch.Tensor) -> torch.Tensor:
    return out.zero_()


def check_inputs(layer, inputs: dict) -> Optional[int]:
    tables = inputs.get("sample_tables")
    return None if tables is None else max(tables.batch, 1 if tables.ids is None else int(tables.ids.size(0)))


def sample_rows(layer, inputs: dict) -> int:
    return layer._output_ind_range[1] - layer._output_ind_range[0]


def sample_inputs(layer, classes, inputs: dict, out: torch.Tensor) -> SampleInputs:
    """The nodes' class masses in every sample, a row a node, into ``out`` [batch, nodes, classes]."""
    st, tables = _structure(layer), inputs["sample_tables"]
    K, V, dev = layer.dist.num_cats, classes.token_class.numel(), out.device
    logq = tables.log_probs()                                               # [batch, nodes, K]
    direct = tables.ids is None
    tokens = torch.arange(K, dtype = torch.int32, device = dev).expand(1, len(st["variables"]), K) if direct else tables.ids
    Be, R, C = out.shape
    logq = logq.expand(Be, -1, -1).contiguous()
    stored = torch.nn.functional.pad(classes.stored_class, (0, 1), value = -1)           # (the last: no token)
    cls = stored[torch.where(tokens >= 0, tokens, V).long()]                # [batch or 1, variables, K]: slot -> class
    cls, order = torch.sort(cls, dim = 2, stable = True)                    # ... the slots class by class, those of none first
    at = torch.arange(C + 1, dtype = cls.dtype, device = dev).expand(*cls.shape[:2], C + 1).contiguous()
    bounds = torch.searchsorted(cls, at)                                    # [batch or 1, variables, C + 1]: every class's run
    per = int(cls.size(0) > 1)
    _class_mass_kernel[(host_cdiv(R, MASS_ROWS), C, Be)](
        logq, order.to(torch.int32), bounds.to(torch.int32), st["var_row32"], out, R, C, K, per * cls.size(1) * K,
        per * cls.size(1) * (C + 1), TR = MASS_ROWS, TK = MASS_SLOTS, num_warps = 1)
    data = SampleTables(logq, tokens.contiguous(), st["var_row"], st["variables"], layer._output_ind_range[0], direct, V)
    return SampleInputs(masses = out, rows = torch.arange(R, device = dev), logz = torch.zeros(Be, R, device = dev),
                        token_logw = None, token_rows = None, batch = Be, variables = st["variables"],
                        pair_rows = st["place"], data = data)


#: a program's nodes and slots (:func:`_class_mass_kernel`): one class's mass at a few nodes of a sample
MASS_ROWS, MASS_SLOTS = 8, 32


@triton_jit
def _class_mass_kernel(logq, order, bounds, var_row, out, R, C, K, order_stride, bounds_stride, TR: tl.constexpr,
                       TK: tl.constexpr):
    """``out[b, r, c] = log sum_k exp(logq[b, r, k])`` over the slots ``k`` of class ``c`` at node ``r``'s variable (``order``:
    a variable's slots class by class, ``bounds`` the classes' runs; -inf for none), one program per (nodes, class,
    sample) -- relative to the class's own largest, however improbable the class is. The nodes of a program may be of two
    variables: every row reads its own run."""
    r = tl.program_id(0) * TR + tl.arange(0, TR)
    c, b = tl.program_id(1), tl.program_id(2)
    rm = r < R
    v = tl.load(var_row + r, mask = rm, other = 0)
    lo = tl.load(bounds + b * bounds_stride + v * (C + 1) + c, mask = rm, other = 0)
    n = tl.load(bounds + b * bounds_stride + v * (C + 1) + c + 1, mask = rm, other = 0) - lo
    most = tl.max(tl.where(rm, n, 0), axis = 0)
    m, acc = tl.full([TR], float("-inf"), dtype = tl.float32), tl.zeros([TR], dtype = tl.float32)
    run = order + b * order_stride + v * K + lo
    row = logq + b.to(tl.int64) * R * K + r.to(tl.int64) * K
    for k0 in range(0, most, TK):
        k = k0 + tl.arange(0, TK)
        mask = rm[:, None] & (k[None, :] < n[:, None])
        slot = tl.load(run[:, None] + k[None, :], mask = mask, other = 0)
        x = tl.load(row[:, None] + slot, mask = mask, other = float("-inf"))
        m_new = tl.maximum(m, tl.max(x, axis = 1))
        s = tl.where(m_new == float("-inf"), 0.0, m_new)
        acc = acc * tl.exp(m - s) + tl.sum(tl.exp(x - s[:, None]), axis = 1)
        m = m_new
    tl.store(out + (b.to(tl.int64) * R + r) * C + c, tl.log(acc) + tl.where(m == float("-inf"), 0.0, m), mask = rm)


def slot_of(data: SampleTables, x: torch.Tensor) -> torch.Tensor:
    """The slot of every (sample, variable)'s token ``x`` [B, variables] (int64; -1: none stands for it). A negative token
    counts from the vocabulary's end, as an index does."""
    x = torch.where(x < 0, x + data.vocab, x)
    if data.direct:
        return torch.where((x >= 0) & (x < data.tokens.size(2)), x, -1)
    hit = data.tokens == x[:, :, None]
    return torch.where(hit.any(2), hit.to(torch.int8).argmax(2), -1)


def input_values(layer, x: torch.Tensor, missing: torch.Tensor, out: torch.Tensor, sample = None,
                 positions: Optional[torch.Tensor] = None):
    """``log q`` of every observed token at every node of the layer, into its rows of ``out`` (0 where it is missing, -inf
    where no slot stands for it)."""
    data = sample.data
    first, end = layer._output_ind_range
    slot = slot_of(data, x[:, data.variables])[:, data.var_row]             # [B, nodes]
    B, R = slot.shape
    logq = data.logq if data.logq.size(0) == B else data.logq.expand(B, -1, -1)
    val = logq.gather(2, slot.clamp(min = 0)[:, :, None])[:, :, 0]
    val = torch.where(slot >= 0, val, float("-inf"))
    out[first:end, :B] = torch.where(missing[:, data.variables][:, data.var_row], 0.0, val).t()


_STRUCTURES = weakref.WeakKeyDictionary()


def _structure(layer) -> dict:
    """What the layer's nodes fix: ``variables`` (int64, ascending), every node's row there (``var_row``) and its place
    among the nodes of its variable (``place``)."""
    st = _STRUCTURES.get(layer)
    if st is None or st["place"].device != layer.params.device:
        vids = layer.vids.view(-1).cpu().long()
        variables, var_row = torch.unique(vids, return_inverse = True)
        order = torch.argsort(var_row, stable = True)
        counts = torch.bincount(var_row)
        start = torch.cumsum(counts, 0) - counts
        place = torch.empty_like(vids)
        place[order] = torch.arange(vids.numel()) - start[var_row[order]]
        dev = layer.params.device
        st = _STRUCTURES[layer] = dict(variables = variables.to(dev), var_row = var_row.to(dev), place = place.to(dev),
                                       var_row32 = var_row.to(dev, torch.int32))
    return st

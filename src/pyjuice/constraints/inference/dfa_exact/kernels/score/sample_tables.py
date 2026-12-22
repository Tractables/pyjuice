"""
The conditionals at positions whose input nodes read tables of the samples' own
(:mod:`~pyjuice.constraints.distributions.sample_categorical`): slot ``k`` of sample ``b`` stands for a token ``v`` whose
probability is ``sum_i A_i[class(v)] q_b[i, k]`` over the position's nodes ``i``, ``A`` their class weights (see the package's
docstring) -- summed in logs, as no two nodes share a scale.
"""

from typing import Optional

import torch
import triton.language as tl

from pyjuice.utils.kernel_launcher import triton_jit
from pyjuice.utils.util import host_cdiv


#: a program's slots and the nodes it reads at a time (:func:`_slot_scores_kernel`)
SCORE_SLOTS, SCORE_NODES = 16, 32


@triton_jit
def _slot_scores_kernel(w, row, logq, tokens, token_class, nodes, var, out, B, K, M, C, R, q_stride, token_stride, first,
                        TS: tl.constexpr, TN: tl.constexpr):
    """``out[n, k] = log sum_i exp(w[row[n, class(v)], i] + logq[b, node i, k])`` of column ``n``'s (a position's sample ``b``)
    slot ``k``, ``v`` its token: one program per (slots, column)."""
    k = tl.program_id(0) * TS + tl.arange(0, TS)
    n = tl.program_id(1)
    p, b = n // B, n % B
    km = k < K
    v = tl.load(tokens + b * token_stride + tl.load(var + p) * K + k, mask = km, other = -1)
    km = km & (v >= 0)
    c = tl.load(token_class + v, mask = km, other = 0)
    at = tl.load(row + n.to(tl.int64) * C + c, mask = km, other = -1)
    km = km & (at >= 0)
    m, acc = tl.full([TS], float("-inf"), dtype = tl.float32), tl.zeros([TS], dtype = tl.float32)
    for i0 in range(0, M, TN):
        i = i0 + tl.arange(0, TN)
        im = i < M
        node = tl.load(nodes + p * M + i, mask = im, other = 0) - first
        mask = km[:, None] & im[None, :]
        x = tl.load(w + at.to(tl.int64)[:, None] * M + i[None, :], mask = mask, other = float("-inf"))
        x += tl.load(logq + b.to(tl.int64) * q_stride + node.to(tl.int64)[None, :] * K + k[:, None], mask = mask, other = 0.0)
        m_new = tl.maximum(m, tl.max(x, axis = 1))
        s = tl.where(m_new == float("-inf"), 0.0, m_new)
        acc = acc * tl.exp(m - s) + tl.sum(tl.exp(x - s[:, None]), axis = 1)
        m = m_new
    tl.store(out + n.to(tl.int64) * K + k, tl.log(acc) + tl.where(m == float("-inf"), 0.0, m), mask = k < K)


@triton_jit
def _slot_total_kernel(s, logz, K, TS: tl.constexpr):
    """``logz[n] = log sum_k exp(s[n, k])``, one program per column."""
    n = tl.program_id(0)
    m, acc = tl.full([1], float("-inf"), dtype = tl.float32), tl.zeros([1], dtype = tl.float32)
    for k0 in range(0, K, TS):
        k = k0 + tl.arange(0, TS)
        x = tl.load(s + n.to(tl.int64) * K + k, mask = k < K, other = float("-inf"))
        m_new = tl.maximum(m, tl.max(x, axis = 0))
        z = tl.where(m_new == float("-inf"), 0.0, m_new)
        acc = acc * tl.exp(m - z) + tl.sum(tl.exp(x - z), axis = 0)
        m = m_new
    tl.store(logz + n + tl.arange(0, 1), tl.log(acc) + tl.where(m == float("-inf"), 0.0, m))


@triton_jit
def _slot_write_kernel(out, s, logz, tokens, var, out_row, candidates, B, K, V, KC, token_stride, TS: tl.constexpr, TK: tl.constexpr,
                       CANDIDATES: tl.constexpr):
    """``out[out_row[n], v] = s[n, k] - logz[n]`` of every slot ``k``'s token ``v``; ``CANDIDATES``: ``out[out_row[n], j]`` of
    the token ``candidates[out_row[n], j]`` (-inf where no slot stands for it). One program per (slots or candidates,
    column)."""
    e = tl.program_id(0) * TS + tl.arange(0, TS)
    n = tl.program_id(1)
    r = tl.load(out_row + n).to(tl.int64)
    if r >= 0:
        z = tl.load(logz + n)
        z = tl.where(z == float("-inf"), 0.0, z)
        run = tokens + (n % B) * token_stride + tl.load(var + n // B) * K
        if CANDIDATES:
            em = e < KC
            want = tl.load(candidates + r * KC + e, mask = em, other = -1)
            val = tl.full([TS], float("-inf"), dtype = tl.float32)
            for k0 in range(0, K, TK):
                k = k0 + tl.arange(0, TK)
                km = k < K
                tok = tl.load(run + k, mask = km, other = -1)
                x = tl.load(s + n.to(tl.int64) * K + k, mask = km, other = float("-inf"))
                hit = (want[:, None] == tok[None, :]) & (want >= 0)[:, None]
                val = tl.maximum(val, tl.max(tl.where(hit, x[None, :], float("-inf")), axis = 1))
            tl.store(out + r * KC + e, val - z, mask = em)
        else:
            em = e < K
            tok = tl.load(run + e, mask = em, other = -1)
            x = tl.load(s + n.to(tl.int64) * K + e, mask = em, other = float("-inf"))
            tl.store(out + r * V + tok, x - z, mask = em & (tok >= 0))


def score_nodes(prog, backend, group: int, positions, columns, every: bool) -> torch.Tensor:
    """int64 [positions, columns] on the device: the input nodes (rows of ``node_mars``) of a row group's ``columns`` at the
    target ``positions`` (host int64); the group's table of every position's kept on the program."""
    kept = prog.__dict__.setdefault("table_nodes", {})
    nodes = kept.get(group)
    if nodes is None:
        from .tables import score_tables
        nodes = kept[group] = torch.from_numpy(backend.input_range[0] + score_tables(prog).nodes[group]).to(prog.dev)
    nodes = nodes if every else nodes[:, torch.from_numpy(columns).to(prog.dev)]
    if len(positions) == 1:
        return nodes[int(positions[0])][None]
    return nodes if len(positions) == nodes.size(0) else nodes[torch.from_numpy(positions).to(prog.dev)]


def add_scores(out: torch.Tensor, logz: torch.Tensor, other: torch.Tensor, other_logz: torch.Tensor, out_row: torch.Tensor):
    """The scores of a position whose nodes were scored in two parts, each normalized by its own ``log p(e, C)`` (``out``,
    ``logz`` and ``other``, ``other_logz``): their sum into ``out``, and the columns' ``log p(e, C)``."""
    total = torch.logaddexp(logz, other_logz)
    keep = torch.nonzero(out_row >= 0).view(-1)
    r, low = out_row[keep], float("-inf")
    shift = lambda z: torch.where(z > low, z - total, low)[keep][:, None]
    out[r] = torch.logaddexp(out[r] + shift(logz), other[r] + shift(other_logz))
    return total


def score_sample_tables(out: torch.Tensor, w: torch.Tensor, row: torch.Tensor, nodes: torch.Tensor, data, positions,
                        out_row: torch.Tensor, classes, candidates: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Score one row group: ``out[out_row[n], v] = log p(x_t = v | e, C)`` for every column ``n`` (a target position's
    sample) that ``out_row`` asks for (:func:`~.group.score_group`'s interface), -inf for a token no slot stands for.

    :param w: [live rows, nodes of the group] the log class weights; ``row``: int32 [N, C], every (column, class)'s row (-1:
        dead)
    :param nodes: int64 [positions, nodes of the group], every target position's input nodes (their rows of ``node_mars``)
    :param data: the layer's :class:`~pyjuice.constraints.distributions.sample_categorical.SampleTables`
    :param positions: int64 [positions], the variables they are
    :param candidates: None (every token: ``out``'s rows must be -inf already), or int32 [M, k]: row ``r`` scores
        ``candidates[r]`` alone
    :returns: ``log p(e, C)`` of every column, [N]
    """
    (N, C), (P, M) = row.shape, nodes.shape
    (Bq, R, K), dev = data.logq.shape, out.device
    B, token_stride = N // P, data.tokens.size(1) * K if data.tokens.size(0) > 1 else 0
    var = torch.searchsorted(data.variables, positions)
    s, logz = torch.empty(N, K, device = dev), torch.empty(N, device = dev)
    _slot_scores_kernel[(host_cdiv(K, SCORE_SLOTS), N)](
        w, row, data.logq, data.tokens, classes.token_class, nodes, var, s, B, K, M, C, R, R * K if Bq > 1 else 0, token_stride,
        data.first, TS = SCORE_SLOTS, TN = SCORE_NODES, num_warps = 1)
    _slot_total_kernel[(N,)](s, logz, K, TS = 256, num_warps = 1)
    KC = K if candidates is None else candidates.size(1)
    _slot_write_kernel[(host_cdiv(KC, SCORE_SLOTS), N)](
        out, s, logz, data.tokens, var, out_row, var if candidates is None else candidates, B, K, out.size(1), KC, token_stride,
        TS = SCORE_SLOTS, TK = 64, CANDIDATES = candidates is not None, num_warps = 1)
    return logz

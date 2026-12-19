"""
Ancestral sampling through a :class:`~pyjuice.parameterizations.low_rank.LowRank` sum layer (without `top_k`), in Triton:
every selected node's child drawn in proportion to its effective parameters,

    P(j | i, b)  propto  theta[i, j] g_b[i, j]                                  unconditional
    P(j | i, b)  propto  theta[i, j] g_b[i, j] exp( element_mars[j, b] )        conditional

`g_b` made here from sample b's own factors, for the drawn node alone: its row of `A`, all of `B`. The normalizer `Z_b[i]`
cancels, so nothing of a forward pass is read but the children's values (conditioning). The weights are unbounded (an
exponent of tens of nats), so a node's are summed against their running maximum and the draw is an inverse-CDF walk against
that sum -- one uniform a draw, at the plain sampler's place in the plain sampler's stream (`queries/sampling/scoped.py`):
factors of zero draw what the shared parameters draw. A child that no edge reaches (element id -1, or parameter 0) has no
weight.
"""

import triton
import triton.language as tl

from pyjuice.utils.kernel_launcher import triton_jit


@triton.jit
def _factors(a_ptr, as0, as1, as2, b_ptr, bs0, bs1, bs2, rank, xr, i, r0, cols, ok, RB: tl.constexpr):
    """Ranks `r0 .. r0 + RB` of a term: node i's entries of `A [RB]`, the children's of `B [RB, children]`, their mask."""
    r = r0 + tl.arange(0, RB)
    rm = r < rank
    a = tl.load(a_ptr + xr * as0 + i * as1 + r * as2, mask = rm, other = 0.0).to(tl.float32)
    b = tl.load(b_ptr + xr * bs0 + r[:, None] * bs1 + cols[None, :] * bs2, mask = rm[:, None] & ok[None, :],
                other = 0.0).to(tl.float32)
    return a, b, rm


@triton.jit
def _child_weights(theta_ptr, p0, Nb, cbs, bs, eid_ptr, N, em_ptr, B, b, xr, i, k0,
                   a0_ptr, a0s0, a0s1, a0s2, b0_ptr, b0s0, b0s1, b0s2, r0, col0_ptr,
                   a1_ptr, a1s0, a1s1, a1s2, b1_ptr, b1s0, b1s1, b1s2, r1, col1_ptr, c_ptr, cs0, cs1,
                   COND: tl.constexpr, MIXTURE: tl.constexpr, TWO: tl.constexpr, COLS0: tl.constexpr,
                   COLS1: tl.constexpr, PRIOR: tl.constexpr, BLOCK_N: tl.constexpr, RB: tl.constexpr):
    """
    Children `k0 .. k0 + BLOCK_N` of node `i` for sample `b`: `(p, e)`, the weight `p exp(e)` -- `p` the parameter (times the
    mixture's sum over its ranks, each at most 1: `"sum_exp"`), `e` the rest of the exponent, -inf where there is no weight.
    Both passes of the draw weigh the children by this one definition.
    """
    offs = k0 + tl.arange(0, BLOCK_N)
    ok = offs < N
    eid = tl.load(eid_ptr + offs, mask = ok, other = -1)
    ok = ok & (eid >= 0)
    p = tl.load(theta_ptr + p0 + ((i // bs) * Nb + offs // cbs) * (cbs * bs) + (offs % cbs) * bs + i % bs, mask = ok,
                other = 0.0).to(tl.float32)

    cols = offs.to(tl.int64)
    if COLS0:
        cols = tl.load(col0_ptr + offs, mask = ok, other = 0).to(tl.int64)
    e = tl.zeros([BLOCK_N], dtype = tl.float32)
    if MIXTURE:
        # log sum_r exp(A[i, r] + B[r, j]): the largest rank's exponent into `e`, the sum of the rest's shares into `p`
        mx = tl.zeros([BLOCK_N], dtype = tl.float32) - float("inf")
        for q in range(0, r0, RB):
            av, bv, rm = _factors(a0_ptr, a0s0, a0s1, a0s2, b0_ptr, b0s0, b0s1, b0s2, r0, xr, i, q, cols, ok, RB)
            mx = tl.maximum(mx, tl.max(tl.where(rm[:, None], av[:, None] + bv, -float("inf")), axis = 0))
        e = tl.where(mx > -float("inf"), mx, 0.0)
        s = tl.zeros([BLOCK_N], dtype = tl.float32)
        for q in range(0, r0, RB):
            av, bv, rm = _factors(a0_ptr, a0s0, a0s1, a0s2, b0_ptr, b0s0, b0s1, b0s2, r0, xr, i, q, cols, ok, RB)
            s += tl.sum(tl.where(rm[:, None], tl.exp(av[:, None] + bv - e[None, :]), 0.0), axis = 0)
        p = p * s
    else:
        for q in range(0, r0, RB):
            av, bv, rm = _factors(a0_ptr, a0s0, a0s1, a0s2, b0_ptr, b0s0, b0s1, b0s2, r0, xr, i, q, cols, ok, RB)
            e += tl.sum(av[:, None] * bv, axis = 0)
        if TWO:
            col1 = offs.to(tl.int64)
            if COLS1:
                col1 = tl.load(col1_ptr + offs, mask = ok, other = 0).to(tl.int64)
            for q in range(0, r1, RB):
                av, bv, rm = _factors(a1_ptr, a1s0, a1s1, a1s2, b1_ptr, b1s0, b1s1, b1s2, r1, xr, i, q, col1, ok, RB)
                e += tl.sum(av[:, None] * bv, axis = 0)
    if PRIOR:
        e += tl.load(c_ptr + b * cs0 + offs * cs1, mask = ok, other = 0.0).to(tl.float32)
    if COND:
        e += tl.load(em_ptr + eid * B + b, mask = ok, other = -float("inf"))
    return p, tl.where(ok & (p > 0.0), e, -float("inf"))


@triton_jit
def _lr_sample_kernel(ns_ptr, es_ptr, row_ptr, ind_b_ptr, target_ptr, B, nid0, M,
                      theta_ptr, p0, Nb, cbs, bs, eid_ptr, kid0_ptr, N, em_ptr, emap_ptr,
                      a0_ptr, a0s0, a0s1, a0s2, b0_ptr, b0s0, b0s1, b0s2, r0, col0_ptr,
                      a1_ptr, a1s0, a1s1, a1s2, b1_ptr, b1s0, b1s1, b1s2, r1, col1_ptr, c_ptr, cs0, cs1,
                      seed_ptr, seed, rnd_ptr, rnd_offset,
                      PAIRS: tl.constexpr, RND_BUF: tl.constexpr, MAPPED: tl.constexpr, COND: tl.constexpr,
                      MIXTURE: tl.constexpr, TWO: tl.constexpr, COLS0: tl.constexpr, COLS1: tl.constexpr,
                      PRIOR: tl.constexpr, BLOCK_N: tl.constexpr, TILES: tl.constexpr, RB: tl.constexpr):
    """
    A node vector's draws, a program each: the live samples of its frontier row (`row_ptr` the rows, `target_ptr` the rows of
    `element_samples`: the structural layout), or the selected (node, sample) pairs (`PAIRS`: `row_ptr`, `ind_b_ptr`,
    `target_ptr` their rows, samples and flat targets). A node of another vector: nothing written.
    """
    q = tl.program_id(0).to(tl.int64)
    row = tl.load(row_ptr + q).to(tl.int64)
    tgt = tl.load(target_ptr + q).to(tl.int64)
    if PAIRS:
        b = tl.load(ind_b_ptr + q).to(tl.int64)
        place = q
    else:
        b = tl.program_id(1).to(tl.int64)
        tgt = tgt * B + b
        place = row * B + b
    nid = tl.load(ns_ptr + row * B + b)
    live = (nid >= nid0) & (nid < nid0 + M)
    if not live:
        return
    i = (nid - nid0).to(tl.int64)
    xr = b                                                                   # (the row of the factors the sample reads)
    if MAPPED:
        xr = tl.load(emap_ptr + b).to(tl.int64)

    # one uniform a draw, a function of (seed, place) (two equal lanes: Triton's blocks have at least two)
    if RND_BUF:
        u = tl.load(rnd_ptr + rnd_offset + q)
    elif PAIRS:
        u = tl.max(tl.rand(seed, place + tl.zeros([2], dtype = tl.int64)), axis = 0)
    else:
        u = tl.max(tl.rand(tl.load(seed_ptr), place + tl.zeros([2], dtype = tl.int64)), axis = 0)

    if TILES == 1:
        # the weights in registers: summed and walked at once
        p, e = _child_weights(theta_ptr, p0, Nb, cbs, bs, eid_ptr, N, em_ptr, B, b, xr, i, 0,
                              a0_ptr, a0s0, a0s1, a0s2, b0_ptr, b0s0, b0s1, b0s2, r0, col0_ptr,
                              a1_ptr, a1s0, a1s1, a1s2, b1_ptr, b1s0, b1s1, b1s2, r1, col1_ptr, c_ptr, cs0, cs1,
                              COND, MIXTURE, TWO, COLS0, COLS1, PRIOR, BLOCK_N, RB)
        mx = tl.max(e, axis = 0)
        w = p * tl.exp(e - tl.where(mx > -float("inf"), mx, 0.0))
        r = u * tl.sum(w, axis = 0)
        ch = tl.sum((r >= tl.cumsum(w, axis = 0)).to(tl.int32), axis = 0)
        last = tl.max(tl.where(w > 0.0, tl.arange(0, BLOCK_N), -1), axis = 0)
    else:
        # ---- pass 1: the weights' sum, against a running maximum
        mx = tl.cast(-float("inf"), tl.float32)
        acc = tl.cast(0.0, tl.float32)
        for t in range(TILES):
            p, e = _child_weights(theta_ptr, p0, Nb, cbs, bs, eid_ptr, N, em_ptr, B, b, xr, i, t * BLOCK_N,
                                  a0_ptr, a0s0, a0s1, a0s2, b0_ptr, b0s0, b0s1, b0s2, r0, col0_ptr,
                                  a1_ptr, a1s0, a1s1, a1s2, b1_ptr, b1s0, b1s1, b1s2, r1, col1_ptr, c_ptr, cs0, cs1,
                                  COND, MIXTURE, TWO, COLS0, COLS1, PRIOR, BLOCK_N, RB)
            nmx = tl.maximum(mx, tl.max(e, axis = 0))
            safe = tl.where(nmx > -float("inf"), nmx, 0.0)
            acc = acc * tl.exp(mx - safe) + tl.sum(p * tl.exp(e - safe), axis = 0)
            mx = nmx

        # ---- pass 2: the walk, every tile on the final scale
        shift = tl.where(mx > -float("inf"), mx, 0.0)
        r = u * acc
        ch = tl.cast(-1, tl.int32)
        last = tl.cast(-1, tl.int32)
        for t in range(TILES):
            p, e = _child_weights(theta_ptr, p0, Nb, cbs, bs, eid_ptr, N, em_ptr, B, b, xr, i, t * BLOCK_N,
                                  a0_ptr, a0s0, a0s1, a0s2, b0_ptr, b0s0, b0s1, b0s2, r0, col0_ptr,
                                  a1_ptr, a1s0, a1s1, a1s2, b1_ptr, b1s0, b1s1, b1s2, r1, col1_ptr, c_ptr, cs0, cs1,
                                  COND, MIXTURE, TWO, COLS0, COLS1, PRIOR, BLOCK_N, RB)
            w = p * tl.exp(e - shift)
            below = tl.sum((r >= tl.cumsum(w, axis = 0)).to(tl.int32), axis = 0)
            over = below == BLOCK_N
            ch = tl.where((ch < 0) & ~over, t * BLOCK_N + below, ch)
            r = tl.where(over, r - tl.sum(w, axis = 0), r)
            last = tl.maximum(last, tl.max(tl.where(w > 0.0, t * BLOCK_N + tl.arange(0, BLOCK_N), -1), axis = 0))
    # (a walk past the end -- the two passes round differently -- or onto a child without weight: the last one with weight)
    ch = tl.where((ch < 0) | (ch > last), last, ch)
    # (no child with weight at all -- evidence of probability 0 --: a child of the node vector's, never an id outside it)
    eid = tl.where(ch >= 0, tl.load(eid_ptr + tl.maximum(ch, 0)), tl.load(kid0_ptr))
    tl.store(es_ptr + tgt, eid)

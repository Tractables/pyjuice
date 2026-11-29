"""
The queries of `LowRank(top_k)` circuits (`top_k.py`'s forms): `juice.queries.conditional`'s read-out at the leaves and
`juice.queries.sample`'s draws at the sums and the leaves.

The conditional of a leaf's variable over its candidates, from the backward's flows F. Where the token is missing and a
`LowRank(top_k)` sum beside the leaf reads it, the sum's parameters depend on the slot the token takes, so the token's
posterior is that of the slots -- the sum's posterior counts a[i, s] = F(i) P(s | i, e), which its backward makes --
spread over each slot's candidates as the leaf's own probabilities:

    P(x = c | e)  =  sum_i a[i, s(c)] P(c | i) / P(s(c) | i)            (the ratio 1 for a slot's own candidate)

s(c) the SUM's slots (its top_k). Elsewhere -- an observed token, or a missing one no sum reads -- the leaf's emission
under each node's flow, sum_i F(i) P(c | i), as `SoftEvidenceCategorical`'s conditional gives it.

A draw: the token beside a reading sum's node i decides the slot its child is drawn under, so the sum draws the two
together, (s, j) in proportion to P(s | i) theta(j | i, s) (times exp(c[j]), the child's value, when conditioning; an
observed token's slot then fixed), and the leaf its candidate within that slot -- the slot's own, or one of the rest in
proportion to P(c | i). A leaf no sum reads draws from P(c | i) whole; an observed token, conditioning, is itself.
"""

from __future__ import annotations

import numpy as np
import torch

from .top_k import PASSES_DTYPE, TOKENS, _d, _finite_or_zero, _leaf_rows, _staged, evidence_rows, external_rows, \
    leaf_log_probs, per_sample, per_sample_evidence


def slot_counts(layer, ns, batch_size: int, kwargs: dict):
    """`(rows [b], a [b, M, K + 1])`: the posterior counts of the slots of leaf node vector `ns`'s token, at the samples
    `rows` whose token is missing, as the sum reading it made them in the backward -- the kernels into the leaf's
    forward state (`top_k_leaf_fused.counts_buffer`: each node's posterior of the slots, then its flow), torch into the
    query's records (`QUERY_RECORDS_KWARG`) --; None where no sum read it (or no token of it is missing)."""
    from . import top_k_leaf_fused
    from pyjuice.layer.parameterized_sum_layer import QUERY_RECORDS_KWARG
    st = top_k_leaf_fused._state(layer, batch_size)
    if st is not None and st["counts"] is not None:
        t = top_k_leaf_fused._plan(layer)["index"][id(ns)]
        if t in st["written"]:
            o0, o1, K = st["offs"][t], st["offs"][t + 1], st["K"]
            c = st["counts"][o0:o1]
            return st["rows"][o0:o1], c[:, :, :K + 1] * c[:, :, K + 1:K + 2]
    records = kwargs.get(QUERY_RECORDS_KWARG)
    return None if records is None else records.get(("top_k_slot_counts", id(ns)))


def conditional(desc, layer, node_flows: torch.Tensor, kwargs: dict, rows: dict, num_rows: int,
                over_candidates: bool = False) -> torch.Tensor:
    """`[B, num_rows, V]` float32: each target variable's posterior over its candidates in its row `rows[v]`, at their
    tokens -- with `over_candidates`, `[B, num_rows, C]` at the candidates' places -- (`SumParameterization.
    input_conditional`), from the log-space `node_flows`: by the read-out's kernel from the kernels' forward state
    where there is one (`top_k_query_kernels`), else `conditional_reference`."""
    from . import top_k_leaf_fused, top_k_query_kernels
    B = node_flows.size(1)
    st = top_k_leaf_fused._state(layer, B)
    if st is not None:
        plan = top_k_leaf_fused._plan(layer)
        targets = [(t, rows[n["v"]]) for t, n in enumerate(plan["nodes"]) if n["v"] in rows]
        out = top_k_query_kernels.conditional(st, plan, node_flows, _staged(kwargs), targets, num_rows,
                                              layer.dist.num_cats, over_candidates)
        if out is not None:
            return out
    probs, ids = conditional_reference(desc, layer, node_flows, kwargs, rows, num_rows)
    if over_candidates:
        return probs
    out = torch.zeros(B, num_rows, layer.dist.num_cats, dtype = torch.float32, device = node_flows.device)
    return out.scatter_add_(2, ids, probs)


def conditional_reference(desc, layer, node_flows: torch.Tensor, kwargs: dict, rows: dict, num_rows: int):
    """`(probs [B, num_rows, C], ids [B, num_rows, C])` float32 / long: `conditional`'s posteriors over the candidates
    and their tokens, by torch from the leaf's parameters (the definition the read-out's kernel is checked against)."""
    staged = _staged(kwargs)
    lp, ids = per_sample_evidence(kwargs)
    B, dev = node_flows.size(1), node_flows.device
    C = ids.size(2)
    probs = torch.zeros(B, num_rows, C, dtype = torch.float32, device = dev)
    out_ids = torch.zeros(B, num_rows, C, dtype = torch.long, device = dev)
    k = torch.arange(C, device = dev)
    for ns in layer.nodes:
        s, e, v, lvid, _ = _leaf_rows(layer, ns)
        r = rows.get(v)
        if r is None:
            continue
        logp = leaf_log_probs(layer, ns, lp[:, lvid, :], ids[:, lvid, :], per_sample(staged[ns], external_rows(kwargs)),
                              desc.top_k)                                                  # [B, M, C]
        f = _d(node_flows[s:e, :].t()).exp()                                               # [B, M]
        P = torch.bmm(f[:, None, :], logp.exp())[:, 0, :]                                  # [B, C]
        sc = slot_counts(layer, ns, B, kwargs)
        if sc is not None and sc[0].numel() > 0:
            srows, a = sc
            K = a.size(2) - 1
            lq = logp[srows]                                                               # [b, M, C]
            share = torch.ones_like(lq)
            if C > K:                                                                      # (the rest slot's candidates)
                rest = torch.logsumexp(lq[:, :, K:], dim = 2, keepdim = True)
                share[:, :, K:] = torch.where(torch.isfinite(rest), (lq[:, :, K:] - rest).exp(), 0.0)
            P[srows] = (_d(a)[:, :, k.clamp(max = K)] * share).sum(dim = 1)
        P = P / P.sum(dim = 1, keepdim = True).clamp_min(1e-30)
        probs[:, r, :] = P.float()
        out_ids[:, r, :] = ids[:, lvid, :].long()
    return probs, out_ids


# ---------------------------------------------------------------------------------------------- sampling

def forward_places(layer, ns, batch_size: int):
    """`[B]` long: where each sample's token was among its candidates in the layer's last forward -- -1 none of them,
    -2 missing -- (the kernels' forward state, or the torch passes' record, `top_k.TOKENS`); None where no forward of
    this batch left either."""
    from . import top_k_leaf_fused
    st = top_k_leaf_fused._state(layer, batch_size)
    if st is not None:
        return st["place"][top_k_leaf_fused._plan(layer)["index"][id(ns)]].long()
    rec = layer.__dict__.get(TOKENS)
    if rec is not None and rec["B"] == batch_size and id(ns) in rec["place"]:
        return rec["place"][id(ns)]
    return None


def _draw(logits: torch.Tensor) -> torch.Tensor:
    """`[n]` long: an index of each row of `logits [n, k]` drawn in proportion to exp(logits) (the Gumbel-max draw)."""
    u = torch.rand(logits.shape, dtype = logits.dtype, device = logits.device).clamp_(min = 1e-30)
    return (logits - (-u.log()).log()).argmax(dim = 1)


def _leaf_logq(layer, ns, bs: torch.Tensor, i: torch.Tensor, kwargs: dict) -> torch.Tensor:
    """`[n, C]` (`PASSES_DTYPE`): log P_b(c | i) of leaf node vector `ns` at the samples `bs`, node `i` of each."""
    _, _, _, lvid, _ = _leaf_rows(layer, ns)
    lp, ids = per_sample_evidence(kwargs)
    tilt = per_sample(_staged(kwargs)[ns], external_rows(kwargs))
    logp = leaf_log_probs(layer, ns, lp[bs, lvid, :], ids[bs, lvid, :], (tilt[0][bs], tilt[1][bs]),
                          ns.parameterization.top_k)                                       # [n, M, C]
    return logp[torch.arange(bs.numel(), device = bs.device), i]


def _slot_log_weights(lq: torch.Tensor, K: int) -> torch.Tensor:
    """`[n, K + 1]`: log P(s | i) of the slots (the first K candidates one by one, the rest summed) from `lq [n, C]`."""
    n, C = lq.shape
    own = lq[:, :min(K, C)]
    if C < K:
        own = torch.cat([own, own.new_full((n, K - C), -float("inf"))], dim = 1)
    rest = torch.logsumexp(lq[:, K:], dim = 1, keepdim = True) if C > K else lq.new_full((n, 1), -float("inf"))
    return torch.cat([own, rest], dim = 1)


def _cand_record(records: dict, leaf_layer, batch_size: int, dev) -> torch.Tensor:
    """`[T, B]` int32 (the leaf layer's node vectors in its plan's order): the candidate place a sum's draw took for the
    leaf beside it, -1 none -- made by the first sum that draws for the layer (`QUERY_RECORDS_KWARG`)."""
    from . import top_k_leaf_fused
    key = ("top_k_cand", id(leaf_layer))
    rec = records.get(key)
    if rec is None or rec.size(1) != batch_size:
        T = len(top_k_leaf_fused._plan(leaf_layer)["nodes"])
        rec = records[key] = torch.full((T, batch_size), -1, dtype = torch.int32, device = dev)
    return rec


def _kernels_serve(*ts) -> bool:
    return all(t.is_cuda for t in ts)


def sample_sums(desc, layer, ns_tensors, element_mars, params, node_samples, element_samples, rows, erows, seed_ptr,
                conditional: bool, kwargs: dict) -> None:
    """A `LowRank(top_k)` sum layer's draw against the structural frontier layout (`SumParameterization.sample_layer`):
    for every live sample of the rows `rows`, its node's slot and child together (the child at `erows`) and the leaf's
    candidate within that slot, recorded for the leaf's draw (`_cand_record`) -- by `_tk_sample_sum_kernel`, else
    `sample_sums_reference`. Never under a CUDA graph's capture: it reads this call's tensors by address (a draw's graph
    needs its `LowRank(top_k)` layers walked as prepared: `prepare_walk`)."""
    from pyjuice.layer.parameterized_sum_layer import QUERY_RECORDS_KWARG
    from . import top_k_leaf_fused, top_k_query_kernels as qk
    import triton
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("A `LowRank(top_k)` sum layer's own draw reads this call's tensors by address: it is not "
                           "captured into a CUDA graph (a draw's graph walks its levels as prepared: `prepare_walk`).")
    records = kwargs[QUERY_RECORDS_KWARG]
    sibs = layer.__dict__["_sibling_leaves"]
    B, dev = node_samples.size(1), node_samples.device
    K = desc.top_k
    lp, ids = kwargs.get("categorical_evidence_logp"), kwargs.get("soft_evidence_cat_ids")
    ev_mapped = evidence_rows(kwargs) is not None
    emap = external_rows(kwargs)
    staged = _staged(kwargs)
    for ns_info, tensors in ns_tensors:
        geo = desc._geometry(layer, ns_info, dev)
        sib = sibs[id(ns_info.ns)]
        leaf_layer, leaf_ns = sib["layer"], sib["ns"]
        tilt = staged[leaf_ns]
        if not _kernels_serve(node_samples, *tensors, *tilt, leaf_layer.params) or geo["eid"].numel() > 8192 or \
                max(ids.size(2), K + 1) > 1024:
            sample_sums_reference(desc, layer, [(ns_info, tensors)], element_mars, params, node_samples, element_samples,
                                  rows, erows, conditional, kwargs)
            continue
        src = ns_info.ns.get_source_ns() if ns_info.ns.is_tied() else ns_info.ns
        lth = records.get(("top_k_ltheta", id(src)))
        if lth is None:
            lth = records[("top_k_ltheta", id(src))] = \
                desc._dense_params(geo, params, dtype = torch.float32).log().contiguous()
        A, Bm, G = (t if t.dtype == torch.float32 else t.float() for t in tensors)
        U, D = (t if t.dtype == torch.float32 else t.float() for t in tilt)
        lplan = top_k_leaf_fused._plan(leaf_layer)                     # (the leaf's rows kept: no device read a call)
        t_leaf = lplan["index"][id(leaf_ns)]
        lvid, spids = lplan["nodes"][t_leaf]["lvid"], lplan["tables"][lplan["nodes"][t_leaf]["tab"]]
        place = forward_places(leaf_layer, leaf_ns, B) if conditional else None
        if conditional and place is None:
            raise RuntimeError("A conditional draw of a `LowRank(top_k)` sum reads the tokens of the forward pass it "
                               "conditions on: run that forward (at this batch) first.")
        cand = _cand_record(records, leaf_layer, B, dev)[t_leaf]
        em = element_mars if conditional else torch.empty(0, dtype = torch.float32, device = dev)
        assert not conditional or (em.dtype == torch.float32 and em.stride(1) == 1 and em.stride(0) == B), \
            "the element values [elements, B] float32, batch innermost"
        none_l = torch.empty(0, dtype = torch.long, device = dev)
        N = geo["eid"].numel()
        BLOCK_N = triton.next_power_of_2(N)
        qk._tk_sample_sum_kernel[(rows.numel(), B)](
            node_samples, element_samples, rows, erows, B, ns_info.nid_start, ns_info.nid_end - ns_info.nid_start,
            lth, N, A, *A.stride(), Bm, *Bm.stride(), G, *G.stride(), A.size(2),
            none_l if emap is None else emap, int(emap is not None), geo["eid"], em, leaf_layer.params, spids,
            ids, lp.float() if lp.dtype != torch.float32 else lp, int(ev_mapped), ids.size(1), lvid, ids.size(2),
            U, *U.stride(), D, *D.stride(), U.size(2), leaf_ns.parameterization.top_k,
            none_l if place is None else place, cand, seed_ptr, K,
            COND = bool(conditional), HAS_PLACE = place is not None, BLOCK_N = BLOCK_N,
            BLOCK_C = triton.next_power_of_2(max(ids.size(2), K + 1)), RB = 16, SB = 16,
            BLOCK_RE = triton.next_power_of_2(U.size(2)), num_warps = 8)


def sample_sums_reference(desc, layer, ns_tensors, element_mars, params, node_samples, element_samples, rows, erows,
                          conditional: bool, kwargs: dict) -> None:
    """`sample_sums` by torch (the definition its kernel is checked against): row by row, its live samples' joint draws
    of (slot, child) and then of the leaf's candidate within the slot."""
    from pyjuice.layer.parameterized_sum_layer import QUERY_RECORDS_KWARG
    from . import top_k_leaf_fused
    records = kwargs[QUERY_RECORDS_KWARG]
    sibs = layer.__dict__["_sibling_leaves"]
    B, dev = node_samples.size(1), node_samples.device
    K = desc.top_k
    for ns_info, tensors in ns_tensors:
        geo = desc._geometry(layer, ns_info, dev)
        sib = sibs[id(ns_info.ns)]
        A, Bm, G = (_d(t) for t in per_sample(tensors, external_rows(kwargs)))
        ltheta = desc._dense_params(geo, params, dtype = PASSES_DTYPE).log()                # [M, N]
        lc = _d(desc._child_values(geo, element_mars)) if conditional else None              # [B, N]
        place = forward_places(sib["layer"], sib["ns"], B) if conditional else None
        if conditional and place is None:
            raise RuntimeError("A conditional draw of a `LowRank(top_k)` sum reads the tokens of the forward pass it "
                               "conditions on: run that forward (at this batch) first.")
        cand = _cand_record(records, sib["layer"], B, dev)[top_k_leaf_fused._plan(sib["layer"])["index"][id(sib["ns"])]]
        N = ltheta.size(1)
        for row, erow in zip(rows.tolist(), erows.tolist()):
            nid = node_samples[row]
            bs = torch.nonzero((nid >= ns_info.nid_start) & (nid < ns_info.nid_end))[:, 0]
            if bs.numel() == 0:
                continue
            i = nid[bs] - ns_info.nid_start
            lt = torch.bmm(A[bs, i][:, None, :], Bm[bs])[:, 0] + ltheta[i]                   # [n, N]
            lt = lt[:, None, :] + G[bs]                                                    # [n, S, N]
            lt = lt - _finite_or_zero(torch.logsumexp(lt, dim = 2, keepdim = True))        # log theta_b(j | i, s)
            lq = _leaf_logq(sib["layer"], sib["ns"], bs, i, kwargs)                        # [n, C]
            lw = _slot_log_weights(lq, K)                                                  # [n, S]: log P(s | i)
            obs = None
            if conditional:
                pl = place[bs]
                obs = pl != -2
                fixed = torch.full_like(lw, -float("inf")).scatter_(1, pl.clamp(0, K)[:, None], 0.0)
                lw = torch.where(obs[:, None], fixed, lw)                                  # (an observed token's slot)
                lt = lt + lc[bs][:, None, :]
            idx = _draw((lw[:, :, None] + lt).reshape(bs.numel(), -1))
            element_samples[erow, bs] = geo["eid"][idx % N]
            s_ = idx // N
            k = torch.arange(lq.size(1), device = dev)
            c = torch.where(s_ < K, s_, _draw(lq.masked_fill(k[None, :] < K, -float("inf"))))   # (within the slot)
            if obs is not None:
                c = torch.where(obs, pl.clamp(min = 0), c)                                 # (an observed token)
            cand[bs] = c.to(cand.dtype)


def sample_leaves(desc, layer, samples, node_flows, kwargs: dict) -> None:
    """A `LowRank(top_k)` leaf layer's draw (`SumParameterization.input_sample`), its tokens into `samples [num_vars,
    B]`: a node vector a sum reads, the candidates the sum's draw took (`_cand_record`); another, each sample's
    selected node's candidate drawn as its P(c | i) (`_tk_sample_leaf_kernel`, else torch) -- conditioning, an
    observed token itself."""
    import random
    import triton
    from pyjuice.layer.parameterized_sum_layer import QUERY_RECORDS_KWARG
    from . import top_k_leaf_fused, top_k_query_kernels as qk
    records = kwargs.get(QUERY_RECORDS_KWARG) or {}
    conditional = records.get("conditional", False)
    plan = top_k_leaf_fused._plan(layer)
    B, dev = node_flows.size(1), node_flows.device
    lp, ids = kwargs.get("categorical_evidence_logp"), kwargs.get("soft_evidence_cat_ids")
    er = evidence_rows(kwargs)
    cand = records.get(("top_k_cand", id(layer)))
    read = [t for t, n in enumerate(plan["nodes"]) if n["K"]] if cand is not None else []
    cm = _walk_module() if _kernels_serve(node_flows) else None
    if read and cm is not None and samples.dtype == torch.long and samples.is_contiguous() and \
            cand.dtype == torch.int32 and ids.dtype == torch.long and ids.is_contiguous():
        # (the CUDA kernel's: one launch for every read vector -- MEASURED 87 us of torch ops a draw)
        tab = plan.get("_read_tab")
        if tab is None or tab.device != dev:
            tab = plan["_read_tab"] = torch.tensor(
                [[t, int(plan["vars"][t]), int(plan["nv_lvid"][t])] for t in read], dtype = torch.long, device = dev)
        cm.top_k_leaf_tokens(samples, cand, tab, ids, _EMPTY_I64.get(dev) if er is None else er.long())
    elif read:
        tr = plan.get("_read_index")
        if tr is None or tr.device != dev:
            tr = plan["_read_index"] = torch.tensor(read, dtype = torch.long, device = dev)
        c = cand[tr].long()                                                                # [Tr, B]
        rows_b = torch.arange(B, device = dev) if er is None else er
        tok = ids[rows_b[None, :], plan["nv_lvid"][tr].long()[:, None], c.clamp(min = 0)]
        v = plan["vars"][tr]
        samples[v] = torch.where(c >= 0, tok.to(samples.dtype), samples[v])
    emap = external_rows(kwargs)
    staged = _staged(kwargs)
    for t, n in enumerate(plan["nodes"]):
        if t in read:
            continue
        ns = n["ns"]
        U, D = staged[ns]
        place = forward_places(layer, ns, B) if conditional else None
        if cm is not None and _kernels_serve(U, D, layer.params) and cm.top_k_leaf_draw(
                samples, n["v"], node_flows, n["s"], n["e"] - n["s"], layer.params, plan["tables"][n["tab"]],
                ids.long(), lp if lp.dtype == torch.float32 else lp.float(), int(er is not None), n["lvid"],
                U if U.dtype == torch.float32 else U.float(), D if D.dtype == torch.float32 else D.float(),
                ns.parameterization.top_k, _EMPTY_I64.get(dev) if emap is None else emap.long(),
                _EMPTY_I64.get(dev) if place is None else place.long(), random.randint(0, 2 ** 31 - 1)):
            continue                                               # (the CUDA kernel's draw)
        if _kernels_serve(node_flows, U, D, layer.params) and ids.size(2) <= 1024 and n["e"] - n["s"] <= 8192:
            U, D = (x if x.dtype == torch.float32 else x.float() for x in (U, D))
            none_l = torch.empty(0, dtype = torch.long, device = dev)
            nf = node_flows if node_flows.dtype == torch.float32 else node_flows.float()
            qk._tk_sample_leaf_kernel[(B,)](
                samples, n["v"], nf, n["s"], n["e"] - n["s"], B, layer.params, plan["tables"][n["tab"]],
                ids, lp.float() if lp.dtype != torch.float32 else lp, int(er is not None), ids.size(1), n["lvid"],
                ids.size(2), U, *U.stride(), D, *D.stride(), U.size(2), ns.parameterization.top_k,
                none_l if emap is None else emap, int(emap is not None), none_l if place is None else place,
                random.randint(0, 2 ** 31 - 1), HAS_PLACE = place is not None,
                BLOCK_M = triton.next_power_of_2(n["e"] - n["s"]), BLOCK_C = triton.next_power_of_2(ids.size(2)),
                BLOCK_RE = triton.next_power_of_2(U.size(2)), num_warps = 8)
            continue
        _, idsg = per_sample_evidence(kwargs)
        fl = node_flows[n["s"]:n["e"], :]                                                  # [M, B]: 1 where selected
        bs = torch.nonzero(fl.amax(dim = 0) > 0.5)[:, 0]
        if bs.numel() == 0:
            continue
        i = fl[:, bs].argmax(dim = 0)
        c = _draw(_leaf_logq(layer, ns, bs, i, kwargs))
        if place is not None:
            pl = place[bs]
            c = torch.where(pl >= 0, pl, c)                                                # (an observed token)
        samples[n["v"], bs] = idsg[bs, n["lvid"], :].gather(1, c[:, None])[:, 0].to(samples.dtype)


# ---------------------------------------------------------------------------------------------- the walk

def forward_places_all(layer, batch_size: int):
    """`[T, B]` long: `forward_places` of every node vector of the leaf layer (its plan's order), or None."""
    from . import top_k_leaf_fused
    st = top_k_leaf_fused._state(layer, batch_size)
    if st is not None:
        return st["place"].long()
    rec = layer.__dict__.get(TOKENS)
    if rec is None or rec["B"] != batch_size:
        return None
    nodes = top_k_leaf_fused._plan(layer)["nodes"]
    if not all(id(n["ns"]) in rec["place"] for n in nodes):
        return None
    return torch.stack([rec["place"][id(n["ns"])] for n in nodes])


def walk_levels(pc, plan, layer_id: int) -> list:
    """The run of levels the walk can take from inner layer group `layer_id` (a sum group) down -- each a sum group of
    one `LowRank(top_k)` layer of one node vector over one frontier row, then a product group of one layer of one
    partition, every child of the sum an element of it --, its static tables (the children's element ids, their own
    children's node ids and frontier rows); [] where none starts there. Kept on the circuit, a device."""
    from pyjuice.layer.parameterized_sum_layer import ParameterizedSumLayer
    import triton
    # (keyed by the parameters' device: `pc.device` may be index-less, `cuda`, and never equal a tensor's `cuda:0`)
    dev = pc.params.device
    cache = pc.__dict__.setdefault("_tk_walk_levels", {})
    hit = cache.get((layer_id, dev))
    if hit is not None:
        return hit
    groups = pc.inner_layer_groups
    levels, idx = [], layer_id
    while idx >= 1:
        sg, pg = groups[idx], groups[idx - 1]
        if not (sg.is_sum() and pg.is_prod()):
            break
        sls, pls = list(sg), list(pg)
        if len(sls) != 1 or len(pls) != 1:
            break
        sl, pl = sls[0], pls[0]
        par = getattr(sl, "parameterization", None)
        if not isinstance(sl, ParameterizedSumLayer) or getattr(par, "top_k", None) is None or \
                len(sl.external_node_infos) != 1 or pl.num_fw_partitions != 1 or \
                plan.sum_rows[id(sl)].numel() != 1:
            break
        ns_info = sl.external_node_infos[0]
        geo = par._geometry(sl, ns_info, dev)
        eid = geo["eid"]
        p_nids = pl.partitioned_nids[0].to(dev).long()
        p_cids = pl.partitioned_cids[0].to(dev).long()
        p_crows = plan.prod_crows[id(pl)][0].to(dev).long()
        nb = torch.searchsorted(p_nids, eid.clamp(min = 0), right = True) - 1
        nbc = nb.clamp(min = 0)
        off = eid - p_nids[nbc]
        inside = (eid >= 0) & (nb >= 0) & (off >= 0) & (off < pl.block_size)
        if not bool((inside == (eid >= 0)).all()):
            break                                                  # (a child no element of the product layer below)
        cn = torch.where(inside[:, None] & (p_cids[nbc] > 0), p_cids[nbc] + off[:, None], torch.zeros_like(p_cids[nbc]))
        cr = torch.where(inside[:, None], p_crows[nbc], torch.full_like(p_crows[nbc], -1))
        levels.append(dict(sl = sl, ns_info = ns_info, geo = geo, row = int(plan.sum_rows[id(sl)][0]),
                           eid = eid.contiguous(), cn = cn, cr = cr, sib = sl.__dict__["_sibling_leaves"][id(ns_info.ns)]))
        idx -= 2
    if levels:
        E_P = triton.next_power_of_2(max(lv["cn"].size(1) for lv in levels))
        for lv in levels:
            e = lv["cn"].size(1)
            lv["cn"] = torch.cat([lv["cn"], lv["cn"].new_zeros(lv["cn"].size(0), E_P - e)], 1).contiguous()
            lv["cr"] = torch.cat([lv["cr"], lv["cr"].new_full((lv["cr"].size(0), E_P - e), -1)], 1).contiguous()
    cache[(layer_id, dev)] = levels
    return levels


#: the walk kernel's ranks a tile, slots a tile and warps (the Triton walk's)
WALK_TILES = (16, 16, 8)

#: whether a run of levels is walked by one kernel (`walk`; else the scoped pass's per-layer draws, `sample_sums`), by
#: the CUDA kernel where it serves (else the Triton one), and by its cluster form where that serves (else a CTA a sample)
WALK, WALK_CUDA, WALK_CLUSTER = True, True, True

#: whether the cluster walk takes its ONE-ROUND form where that serves (`lowrank_top_k_walk_one.cuh`: a level's draw one
#: exchange between the cluster's CTAs, not two) -- unconditionally the two-round form's draws to the bit; conditioning
#: where every level's sums' forward kept its slots' weights over their sums (the latency mode's stack: `_forward_q`),
#: draws of the same distribution, not the same draws
WALK_ONE_ROUND = True

#: the most waves of clusters (the clusters a sample each the device runs at once) the cluster walk is taken for, 0 any
#: -- past them a CTA a sample is the faster walk: MEASURED at the Codpula head (31 levels, 16-CTA clusters) 0.24 ms a
#: wave, 1.36-1.64 ms a CTA a sample up to 188 samples
WALK_CLUSTER_WAVES = 6


def _cluster_mode() -> int:
    """the CUDA walk's `cluster` argument (`walk_tables`): 0 a CTA a sample, 1 the cluster walk, 2 its one-round form"""
    return 0 if not WALK_CLUSTER else 2 if WALK_ONE_ROUND else 1


def _walk_module():
    if not WALK_CUDA:
        return None
    from .kernels.c import get_top_k_walk_module
    return get_top_k_walk_module()


def _walk_static(pc, layer_id: int, levels: list) -> dict:
    """What of the walk's tables no draw changes (`walk`), kept with its levels: `stat` [L, 7] int64 (host) each level's
    frontier row, first node, nodes, children, the leaf's top_k, its variable, the sum's top_k; `sptr` [L, 8] int64
    (numpy) with the children's tables' addresses (columns 3-5; the rest the draw's); the node vectors each level reads
    the tensors of (the sum's, the leaf's); its parameters' sources (their log theta a draw's) and its leaf layers
    (their tables, records and places a draw's), each with the levels it serves."""
    from . import top_k_leaf_fused
    cache = pc.__dict__.setdefault("_tk_walk_static", {})
    key = (layer_id, pc.params.device)
    hit = cache.get(key)
    if hit is not None and hit["levels"] is levels:
        return hit
    L = len(levels)
    stat, sptr = np.zeros((L, 7), dtype = np.int64), np.zeros((L, 8), dtype = np.int64)
    pairs, srcs, leaves = [], {}, {}
    for l, lv in enumerate(levels):
        sl, ns_info, sib = lv["sl"], lv["ns_info"], lv["sib"]
        leaf_layer, leaf_ns = sib["layer"], sib["ns"]
        lplan = top_k_leaf_fused._plan(leaf_layer)
        t_leaf = lplan["index"][id(leaf_ns)]
        n = lplan["nodes"][t_leaf]
        stat[l] = (lv["row"], ns_info.nid_start, ns_info.nid_end - ns_info.nid_start, lv["eid"].numel(),
                   leaf_ns.parameterization.top_k, n["lvid"], sl.parameterization.top_k)
        sptr[l, 3:6] = (lv["eid"].data_ptr(), lv["cn"].data_ptr(), lv["cr"].data_ptr())
        pairs.append((ns_info.ns, leaf_ns))
        src = ns_info.ns.get_source_ns() if ns_info.ns.is_tied() else ns_info.ns
        srcs.setdefault(id(src), (src, lv["geo"], sl, []))[3].append(l)
        leaves.setdefault(id(leaf_layer), (leaf_layer, [], [], []))
        leaves[id(leaf_layer)][1].append(l)
        leaves[id(leaf_layer)][2].append(t_leaf)
        leaves[id(leaf_layer)][3].append(n["tab"])
    # (a prepared walk's: the node vectors whose tensors it re-points -- the levels' sums, every vector of their leaf
    # layers: `prepare_walk` --, the layers it draws)
    nodes = tuple(a for a, _ in pairs) + tuple(n["ns"] for layer, _, _, _ in leaves.values()
                                               for n in top_k_leaf_fused._plan(layer)["nodes"])
    hit = cache[key] = dict(
        levels = levels, stat = torch.from_numpy(stat), sptr = sptr, pairs = pairs,
        srcs = [(src, geo, sl, np.array(ix)) for src, geo, sl, ix in srcs.values()],
        leaves = [(layer, np.array(ix), np.array(tl), tb) for layer, ix, tl, tb in leaves.values()],
        E_P = levels[0]["cn"].size(1), max_n = max(lv["eid"].numel() for lv in levels), nodes = nodes,
        layers = frozenset(id(lv["sl"]) for lv in levels))
    return hit


class _KeptLogTheta:
    """The walk's log theta kept for a `pyjuice.fast_inference` scope that allows parameter copies (its contract: the
    parameters do not change in it) -- dropped at its exit (`register_layer`), as the leaves' kept tables are. Outside
    one nothing is kept: an EM step writes the parameters through a raw pointer, which no version counter sees."""

    def __init__(self):
        self.kept = {}

    def _release_fast_inference_params(self, poison: bool = False):
        if poison:
            for hit in self.kept.values():
                hit[3].fill_(float("nan"))
        self.kept = {}


def _log_theta(pc, src, geo, sl, records: dict) -> torch.Tensor:
    """`[M, N]` float32 log theta of the node vectors tied to `src` (the walk's; a draw's record): made a draw, or kept
    for a `fast_inference` scope while the circuit's parameters are the same tensor (held weakly: a replaced one not
    kept alive) -- MEASURED 25 us a draw made anew."""
    import weakref
    from pyjuice.utils.fast_inference import param_copies_allowed, register_layer
    key = ("top_k_ltheta", id(src))
    lth = records.get(key)
    if lth is not None:
        return lth
    params, holder = pc.params, None
    if param_copies_allowed():
        holder = pc.__dict__.get("_tk_ltheta")
        if not isinstance(holder, _KeptLogTheta):
            holder = pc.__dict__["_tk_ltheta"] = _KeptLogTheta()
        hit = holder.kept.get(id(src))
        if hit is not None and hit[0]() is params and hit[1] == params.data_ptr() and hit[2] is src:
            lth = hit[3]
    if lth is None:
        lth = sl.parameterization._dense_params(geo, params, dtype = torch.float32).log().contiguous()
        if holder is not None:
            if not holder.kept:
                register_layer(holder)
            holder.kept[id(src)] = (weakref.ref(params), params.data_ptr(), src, lth)
    records[key] = lth
    return lth


def _walk_groups(staged, st):
    """`(the five concatenations, each level's rows of them)` where every level's sum tensors are slices of one
    external-parameter group and its leaf's of another, not read yet (`StagedExternalParams.group_slice`) -- A, B, G
    then U, D, a level's five starts after the level before --, else None. The starts kept with the walk's static
    tables (a group's slices are static: the same objects call after call), every slice's extents checked there."""
    from . import top_k_leaf_fused
    gs = getattr(staged, "group_slice", None)
    if gs is None:
        return None
    pairs = st["pairs"]
    a0, c0 = gs(pairs[0][0]), gs(pairs[0][1])
    if a0 is None or c0 is None or len(a0[0]) != 3 or len(c0[0]) != 2:
        return None
    cats = [*a0[0], *c0[0]]
    hit = st.get("_groups")
    if hit is not None and hit[0] is a0[1] and hit[1] is c0[1]:
        return cats, hit[2]
    if any(t.dim() != 3 for t in cats):
        return None
    r, re = cats[0].size(2), cats[3].size(2)
    xs = []
    for (a, c), lv, srow in zip(pairs, st["levels"], st["stat"].tolist()):
        ga, gc = gs(a), gs(c)
        if ga is None or gc is None or ga[0] is not a0[0] or gc[0] is not c0[0]:
            return None
        lplan = top_k_leaf_fused._plan(lv["sib"]["layer"])
        n = lplan["nodes"][lplan["index"][id(c)]]
        if ga[1].sizes != (srow[2], r, srow[6] + 1) or gc[1].sizes != (n["e"] - n["s"], re):
            return None
        xs += [*ga[1].starts, *gc[1].starts]
    st["_groups"] = (a0[1], c0[1], xs)
    return cats, xs


def _forward_q(st, B: int, node_mars):
    """`[L, 3]` int64 (numpy) each level's forward q -- the addresses of its sums' slots' weights over their sums as
    the forward of these draws made them and of the shifts they carry (`TopKStackPlan.lat_q`: the latency mode's stack,
    kept by the leaf's forward state with the pass; at `B` samples, into `node_mars`) --, or None where a level has
    none (the two-round walk)."""
    from . import top_k_stack
    out = np.zeros((len(st["levels"]), 3), dtype = np.int64)
    stacks = {}                                                    # (a leaf layer's stack: its levels' one)
    for l, lv in enumerate(st["levels"]):
        sib = lv["sib"]
        stack = stacks.get(id(sib["layer"]), False)
        if stack is False:
            stack = stacks[id(sib["layer"])] = top_k_stack.stack_made(sib, B)
        q = () if stack is None or stack.node_mars is not node_mars else stack.forward_q(lv["ns_info"].ns)
        if len(q) != 4 or q[2] != B:
            return None
        out[l] = (q[0], q[1], q[3])
    return out


def _walk_args(pc, plan, layer_id: int, B: int, conditional: bool, kwargs: dict):
    """What the walk from group `layer_id` (`walk_levels`) is launched with for `B` samples -- `(st, ext, xs, sptr, ids,
    lp, emap, ev_mapped, keep)`: its static tables (`_walk_static`), the levels' external tensors (A, B, G, U, D each;
    or, `xs` not empty, their groups' five concatenations and each level's rows of them: `_walk_groups`), its
    draw's addresses (each source's log theta, each leaf layer's parameters, spid tables, candidates' record and the
    forward's places, at the levels each serves), the evidence (int64 ids, float32 lp), the rows map, the tensors the
    addresses point into that this call made (alive until the launch) --, or None where it does not serve."""
    from pyjuice.layer.parameterized_sum_layer import QUERY_RECORDS_KWARG
    from . import top_k_leaf_fused
    levels = walk_levels(pc, plan, layer_id)
    staged = _staged(kwargs)
    lp, ids = kwargs.get("categorical_evidence_logp"), kwargs.get("soft_evidence_cat_ids")
    if not levels or staged is None or ids is None or lp is None or ids.size(2) > 1024:
        return None
    st = _walk_static(pc, layer_id, levels)
    if st["max_n"] > 4096:
        return None
    dev = pc.params.device
    records = kwargs[QUERY_RECORDS_KWARG]
    nm = pc.node_mars
    if conditional and not (nm.dtype == torch.float32 and nm.is_contiguous() and nm.size(1) == B):
        return None
    grp = _walk_groups(staged, st)
    if grp is not None:
        ext, xs = grp
    else:
        ext, xs = [], []
        for a, c in st["pairs"]:
            tensors, tilt = staged.get(a), staged.get(c)
            if tensors is None or tilt is None:
                return None
            ext += tensors
            ext += tilt
    sptr, keep = st["sptr"].copy(), []
    for src, geo, sl, ix in st["srcs"]:
        sptr[ix, 0] = _log_theta(pc, src, geo, sl, records).data_ptr()
    for leaf_layer, ix, tl, tabs in st["leaves"]:
        lplan = top_k_leaf_fused._plan(leaf_layer)
        sptr[ix, 1] = leaf_layer.params.data_ptr()
        ptr = {tb: lplan["tables"][tb].data_ptr() for tb in set(tabs)}
        sptr[ix, 2] = [ptr[tb] for tb in tabs]
        cand = _cand_record(records, leaf_layer, B, dev)
        sptr[ix, 7] = cand.data_ptr() + tl * (cand.stride(0) * cand.element_size())
        if conditional:
            pa = forward_places_all(leaf_layer, B)
            if pa is None:
                raise RuntimeError("A conditional draw of a `LowRank(top_k)` sum reads the tokens of the forward pass "
                                   "it conditions on: run that forward (at this batch) first.")
            keep.append(pa)
            sptr[ix, 6] = pa.data_ptr() + tl * (pa.stride(0) * pa.element_size())
    if conditional and WALK_CLUSTER and WALK_ONE_ROUND:     # (the one-round walk's: the forward's q, where kept)
        fq = _forward_q(st, B, nm)
        if fq is not None:
            sptr = np.concatenate([sptr, fq], axis = 1)
    emap = external_rows(kwargs)
    lp = (lp if lp.dtype == torch.float32 else lp.float()).contiguous()
    ids = ids.long().contiguous()
    emap = _EMPTY_I64.get(dev) if emap is None else emap.long().contiguous()
    keep += [lp, ids, emap]
    return st, ext, xs, sptr, ids, lp, emap, int(evidence_rows(kwargs) is not None), keep


#: the key of a draw's prepared walk in its records (`prepare_walk`: by the walk's first group), and the layers prepared
#: walks draw (`top_k_stack.graph_safe_layers`' kind "sample")
_PREPARED, _PREPARED_LAYERS = "top_k_walk", "top_k_walk_layers"


class _WalkTables:
    """The walks' device tables kept for a `pyjuice.fast_inference` scope that records CUDA graphs (`prepare_walk`: the
    address a captured walk reads), by (first group, samples, conditional, device) -- dropped at its exit
    (`register_layer`), with the draws' graphs."""

    def __init__(self):
        self.kept = {}

    def _release_fast_inference_params(self, poison: bool = False):
        self.kept = {}


def prepare_walk(pc, plan, layer_id: int, num_samples: int, conditional: bool, kwargs: dict):
    """`SumParameterization.prepare_sample_levels` of `LowRank(top_k)`: the walk from group `layer_id` (`walk`) made
    ready for a draw that a CUDA graph may capture -- its tables written, by a copy on the current stream, into device
    tables kept for the scope (`_WalkTables`: the address the captured launch reads) and re-pointed at this call's
    tensors (the levels' external tensors, the evidence and its rows map, the candidates' record, the forward's
    places), its launch decided (`top_k_walk_prepare`) and recorded for the pass (`walk` launches it: nothing uploaded,
    nothing decided). `(groups, token, nodes)`: the groups it takes, the graph's key for it (the tables' address, the
    launch's sizes), the node vectors whose tensors it re-pointed; `(0, None, ())` where it does not serve -- the
    scoped pass's draws of those groups then, and no graph (`top_k_stack.graph_safe_layers`)."""
    from pyjuice.layer.parameterized_sum_layer import QUERY_RECORDS_KWARG
    from pyjuice.utils.fast_inference import register_layer
    cm = _walk_module()
    if not WALK or cm is None or pc.device.type != "cuda" or not _kernels_serve(pc.params):
        return 0, None, ()
    args = _walk_args(pc, plan, layer_id, num_samples, conditional, kwargs)
    if args is None:
        return 0, None, ()
    st, ext, xs, sptr, ids, lp, emap, ev_mapped, keep = args
    L, dev = len(st["levels"]), pc.params.device
    holder = pc.__dict__.get("_tk_walk_tables")
    if not isinstance(holder, _WalkTables):
        holder = pc.__dict__["_tk_walk_tables"] = _WalkTables()
    if not holder.kept:
        register_layer(holder)
    key = (layer_id, int(num_samples), bool(conditional), dev)
    tabs = holder.kept.get(key)
    if tabs is None:
        from .top_k_query_kernels import WALK_NI                   # (the CUDA walk's row too)
        tabs = holder.kept[key] = torch.empty((2 * L + 1, WALK_NI), dtype = torch.long, device = dev)
    prep = lambda ext: cm.top_k_walk_prepare(
        tabs, st["stat"], torch.from_numpy(sptr), ext, xs, int(num_samples), ids, lp, emap, ev_mapped,
        bool(conditional), st["E_P"], _cluster_mode(), int(WALK_CLUSTER_WAVES))
    cfg = prep(ext)
    if cfg[0] < 0:                                                 # (a tensor of another dtype: as float32)
        ext = [t if t.dtype == torch.float32 else t.float() for t in ext]
        cfg = prep(ext)
    if cfg[0] <= 0:
        return 0, None, ()
    records = kwargs[QUERY_RECORDS_KWARG]
    records[(_PREPARED, layer_id)] = dict(tabs = tabs, cfg = cfg, taken = 2 * L, keep = (ext, keep))
    drawn = records.get(_PREPARED_LAYERS)
    records[_PREPARED_LAYERS] = st["layers"] if drawn is None else drawn | st["layers"]
    # (the levels' sums, and EVERY node vector of their leaf layers -- `_walk_static`'s `nodes`: a captured pass reads a
    # leaf's tensors only through these tables -- its sums all walked as prepared, `top_k_stack.graph_safe_layers` --,
    # a vector beside no level's nowhere in it: the leaves' own draws, after the pass, `sample_leaves`)
    return 2 * L, (tabs.data_ptr(), tuple(cfg)), st["nodes"]


def walk(pc, plan, layer_id: int, node_samples, seed_ptr, conditional: bool, kwargs: dict) -> int:
    """`SumParameterization.sample_levels` of `LowRank(top_k)`: the run of levels from group `layer_id` down
    (`walk_levels`) drawn by one kernel launch (`lowrank_top_k_walk.cu`'s, else `_tk_walk_kernel`) -- the groups it took
    (0: none, the scoped pass's own then). As prepared where `prepare_walk` was (a draw a CUDA graph may capture: the
    launch alone); never otherwise under a capture (its tables are uploaded from a temporary buffer)."""
    from pyjuice.layer.parameterized_sum_layer import QUERY_RECORDS_KWARG
    prep = kwargs[QUERY_RECORDS_KWARG].get((_PREPARED, layer_id))
    if prep is not None and node_samples.size(1) == prep["cfg"][1]:
        nm = pc.node_mars if conditional else _EMPTY_F32.get(node_samples.device)
        _walk_module().top_k_walk_launch(prep["tabs"], prep["cfg"], node_samples, nm, seed_ptr)
        return prep["taken"]
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("A `LowRank(top_k)` walk is captured into a CUDA graph only as prepared (`prepare_walk`): "
                           "its tables are uploaded from a temporary buffer otherwise.")
    if not WALK or not _kernels_serve(node_samples) or not node_samples.is_cuda or node_samples.stride(1) != 1:
        return 0
    B, dev = node_samples.size(1), node_samples.device
    args = _walk_args(pc, plan, layer_id, B, conditional, kwargs)
    if args is None:
        return 0
    st, ext, xs, sptr, ids, lp, emap, ev_mapped, keep = args
    levels = st["levels"]
    nm = pc.node_mars
    cm = _walk_module()
    if cm is not None:
        go = lambda ext: cm.top_k_walk_go(
            st["stat"], torch.from_numpy(sptr), ext, xs, node_samples, nm if conditional else _EMPTY_F32.get(dev), ids,
            lp, emap, ev_mapped, seed_ptr, bool(conditional), st["E_P"], _cluster_mode(), int(WALK_CLUSTER_WAVES))
        took = go(ext)
        if took < 0:                                               # (a tensor of another dtype: as float32)
            took = go([t if t.dtype == torch.float32 else t.float() for t in ext])
        if took > 0:
            return 2 * len(levels)
    if xs:                                                         # (the Triton walk: each level's tensors)
        staged = _staged(kwargs)
        ext = [t for a, c in st["pairs"] for t in (*staged[a], *staged[c])]
    return _walk_triton(levels, st, ext, sptr, node_samples, nm, ids, lp, None if emap.numel() == 0 else emap,
                        ev_mapped, seed_ptr, conditional, dev)


class _Empty:
    """An empty tensor of a dtype a device, made once (the walk's absent operands)."""
    def __init__(self, dtype):
        self.dtype, self.made = dtype, {}

    def get(self, dev):
        t = self.made.get(dev)
        if t is None:
            t = self.made[dev] = torch.empty(0, dtype = self.dtype, device = dev)
        return t


_EMPTY_F32, _EMPTY_I64 = _Empty(torch.float32), _Empty(torch.long)


def _walk_triton(levels, st, ext, sptr, node_samples, nm, ids, lp, emap, ev_mapped, seed_ptr, conditional, dev) -> int:
    """`walk` by the Triton kernel (`_tk_walk_kernel`: where the CUDA walk is not built or its sizes do not serve): its
    tables made here."""
    import triton
    from . import top_k_leaf_fused, top_k_query_kernels as qk
    f32 = lambda t: t if t.dtype == torch.float32 else t.float()
    ext = [f32(t) for t in ext]
    L, B = len(levels), node_samples.size(1)
    lvi = np.zeros((L, qk.WALK_NI), dtype = np.int64)
    lvp = np.zeros((L, qk.WALK_NI), dtype = np.int64)
    for l in range(L):
        A, Bm, G, U, D = ext[5 * l:5 * l + 5]
        s = st["stat"][l].tolist()
        lvi[l] = s[:4] + [A.size(2), U.size(2)] + s[4:] + [*A.stride(), *Bm.stride(), *G.stride(), *U.stride(),
                                                          *D.stride()]
        lvp[l, :qk.WALK_NP] = [A.data_ptr(), Bm.data_ptr(), G.data_ptr(), U.data_ptr(), D.data_ptr()] + \
            sptr[l, :8].tolist()                               # (not the forward's q: the CUDA one-round walk's)
    tabs = top_k_leaf_fused._to_device(torch.from_numpy(np.concatenate([lvi, lvp])), dev)
    lvi_t, lvp_t = tabs[:L], tabs[L:]
    K = max(lv["sl"].parameterization.top_k for lv in levels)
    maxN = max(lv["eid"].numel() for lv in levels)
    qk._tk_walk_kernel[(B,)](
        lvi_t, lvp_t, L, node_samples, nm if conditional else _EMPTY_F32.get(dev), B,
        ids, f32(lp), ev_mapped, ids.size(1), ids.size(2), _EMPTY_I64.get(dev) if emap is None else emap,
        int(emap is not None), seed_ptr, NI = qk.WALK_NI, NP = qk.WALK_NI, COND = bool(conditional),
        HAS_PLACE = bool(conditional), BLOCK_N = triton.next_power_of_2(maxN),
        BLOCK_C = triton.next_power_of_2(max(ids.size(2), K + 1)), RB = WALK_TILES[0], SB = WALK_TILES[1],
        BLOCK_RE = triton.next_power_of_2(max(lv["sib"]["ns"].parameterization.rank for lv in levels)),
        E_P = st["E_P"], num_warps = WALK_TILES[2])
    return 2 * L

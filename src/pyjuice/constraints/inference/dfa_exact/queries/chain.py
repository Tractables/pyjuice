"""
The queries of a constrained CHAIN in a few launches (:class:`Chain`), in place of the layers' passes and the host's plans of
them: a circuit of latents one after the other, as the Codpular HMM is -- a sum of at most 64 nodes and 64 children between
two of them, plain or low-rank (:mod:`..external_params.low_rank`), and beside each latent a low-rank sum over the slots of
one variable --, under an automaton at most :data:`COLUMNS` states wide at every boundary.

A value there is a (latent state, automaton column) pair. A session makes the sums' weights and the slots' masses from its
tensors, and what stands under every latent with nothing observed; a query then goes from the root to its last target
through the columns its evidence reaches -- one, along a decoded prefix --, and only for a target with something observed
after it, up from there. Nothing is kept from query to query, so their evidence may differ in any way. The kernels
(``kernels/c/chain.cu``) say how; the values are fp32 log-sums, whatever ``precision`` or ``storage`` a query asks for.

Everything else -- other structures, wider automata, a mixture of rank-one scales, inputs that are no slots -- is the general
passes', and the answers agree to float rounding.
"""

from __future__ import annotations

import math
import weakref
from typing import Optional

import numpy as np
import torch

from pyjuice.utils.fast_inference import is_active, register_layer

from ..external_params.low_rank import is_low_rank

#: The kernels serve where they can; off: the general passes
ENABLED = True

#: The most latent states, slots, ranks of a sum's terms together, automaton columns at a boundary, and moves over all of them
SMALL, SLOTS, RANK, COLUMNS, MOVES = 64, 1024, 128, 96, 1 << 20
LN2 = math.log(2.0)


def _module():
    from ..kernels.c import get_chain_module
    return get_chain_module()


class Level:
    """A sum of the chain: ``ns`` (the user's node group), and beside its children the sum over a variable's slots ``table``
    (None: none)."""

    def __init__(self, ns, table):
        self.ns, self.table = ns, table


def levels_of(translation) -> Optional[list]:
    """The user's circuit as :class:`Level` s from the root down, or None where it is no chain."""
    tables, out, ns, var = set(translation.tables), [], translation.source.root_ns, 0
    while True:
        if not _small(ns) or len(ns.chs) != 1:
            return None
        prod, table, below = ns.chs[0], None, None
        for k, c in enumerate(prod.chs):
            if not _one_to_one(prod, k):
                return None
            if c in tables and table is None:
                table = c
            elif c.is_sum() and c not in tables and below is None:
                below = c
            else:
                return None
        if table is not None:
            if table.scope.to_list() != [var] or not _kernel_form(table) or table.num_nodes > SMALL or table.num_ch_nodes > SLOTS:
                return None
            var += 1
        out.append(Level(ns, table))
        if below is None:
            return out if var == translation.structure.num_vars else None
        ns = below


def _small(ns) -> bool:
    par = getattr(ns, "parameterization", None)
    return ns.is_sum() and ns.num_nodes <= SMALL and ns.num_ch_nodes <= SMALL and (par is None or is_low_rank(ns) and _kernel_form(ns))


def _kernel_form(ns) -> bool:
    par = ns.parameterization
    return par.form == "exp_sum" and len(par.terms or (0,)) <= 2 and sum(t.rank for t in par.terms or (par,)) <= RANK and \
        torch.unique(ns.edge_ids, dim = 1).size(1) == ns.edge_ids.size(1)


def _one_to_one(prod, k: int) -> bool:
    """Whether product ``j`` multiplies node ``j`` of its child group ``k``."""
    e, c = prod.edge_ids[:, k], prod.chs[k]
    return c.num_nodes == prod.num_nodes and torch.equal(e.cpu(), torch.arange(e.numel())) and \
        (not prod.is_block_sparse() or c.block_size == prod.block_size)


class Chain:
    """
    A backend's chain on its device.

    :ivar levels: the :class:`Level` s, from the root down
    :ivar level_of: int64 [variables]: every variable's level
    """

    @staticmethod
    def of(backend) -> Optional["Chain"]:
        """The backend's, or None where its circuit or its automaton is not one for the kernels."""
        tr, layout = backend.translation, backend.layout
        if tr is None or not tr.tables or not backend.satisfiable or backend.device.type != "cuda" or \
                tr.source.params.dtype != torch.float32 or layout.max_width > COLUMNS:
            return None
        levels = levels_of(tr)
        if levels is None:
            return None
        mod, K = _module(), -(-tr.num_values // 64) * 64
        if mod is None or mod.group(backend.automaton.num_classes, K) == 0:
            return None
        moves = _moves(layout)
        return None if moves["fsucc"].size > MOVES else Chain(backend, levels, moves, mod, K)

    def __init__(self, backend, levels: list, moves: dict, mod, K: int):
        self.backend, self.levels, self.mod, self.K = weakref.proxy(backend), levels, mod, K
        self.dev, tr, layout = backend.device, backend.translation, backend.layout
        i32 = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype = np.int32)).to(self.dev)
        self.up, self.emit = [level.ns for level in levels], [level.table for level in levels if level.table is not None]
        reads = np.array([level.table is not None for level in levels])
        self.level_of = np.nonzero(reads)[0]
        place = {}                                                  # (a set of parameters many sums read: its table once)
        sums = [[self._sum(ns, place, i32) for ns in group] for group in (self.up, self.emit)]
        static = [np.where(reads, np.cumsum(reads) - 1, -1), np.concatenate([[0], np.cumsum(reads)]), layout.width.numpy(),
                  layout.state_id.numpy().clip(0), layout.delta.numpy(), layout.col_of_state.numpy(), backend.token_classes.host(),
                  *(moves[k] for k in ("eoff", "fptr", "fsucc", "rptr", "rent", "rcol", "cptr", "clist")),
                  np.array([ns.num_nodes for ns in self.up] + [self.up[-1].num_ch_nodes])]
        self.static = mod.Chain(*sums, [i32(a) for a in static], K)
        self.vocab, self.n, self.NL = backend.token_classes.token_class.numel(), tr.structure.num_vars, len(levels)
        self._slots, self._plain = None, None

    def _sum(self, ns, place: dict, i32):
        """A sum as the kernels read it: where the user's circuit keeps the weight of every (child, node), its low-rank terms."""
        owner, par = ns.get_source_ns(), getattr(ns, "parameterization", None)
        if owner not in place:
            bs, cbs, ncb = owner.block_size, owner.ch_block_size, sum(cs.num_node_blocks for cs in owner.chs)
            at = np.full((owner.num_node_blocks, ncb, bs, cbs), -1, dtype = np.int64)
            block = np.arange(cbs)[None, :] * bs + np.arange(bs)[:, None]
            at[owner.edge_ids[0].cpu().numpy(), owner.edge_ids[1].cpu().numpy()] = \
                owner._param_ids.cpu().numpy()[:, None, None] + block[None]
            place[owner] = i32(at.transpose(0, 2, 1, 3).reshape(owner.num_nodes, ncb * cbs).T)
        terms, none = [], torch.Tensor()
        for term in () if par is None else par.terms or (None,):
            shared = term is not None and term.child_columns is not None
            terms.append((par.rank if term is None else term.rank, ns.num_ch_nodes if term is None else term.width(ns.num_ch_nodes),
                          term.columns_on(self.dev).to(torch.int32).contiguous() if shared else none))
        return self.mod.Sum(place[owner], terms, par is not None and par.child_log_prior, ns.num_nodes, ns.num_ch_nodes)

    def session(self, inputs: dict) -> Optional["Session"]:
        """The session of a decoder's ``inputs`` (keyword -> value), or None where the kernels cannot read them -- wrong ones
        among them, which the general passes' checks then name."""
        given, ids = inputs.get("sum_external_params"), inputs.get("soft_evidence_cat_ids")
        if any(v is not None for k, v in inputs.items() if k not in ("sum_external_params", "soft_evidence_cat_ids")):
            return None
        found = self._tensors(given) if given is not None else ([[()] * len(group) for group in (self.up, self.emit)], 1)
        if found is None or not self.static.takes(*found[0], found[1]):
            return None
        (tensors, batch), K = found, self.backend.translation.num_values
        if ids is None:
            if self.vocab != K:
                return None
        elif not torch.is_tensor(ids) or ids.dtype not in (torch.int32, torch.int64) or tuple(ids.shape[1:]) != (self.n, K) or \
                ids.size(0) == 0 or (ids.size(0) not in (1, batch) and batch != 1) or ids.device != self.dev:
            return None
        else:
            ids = ids.to(torch.int32)
            ids = (torch.nn.functional.pad(ids, (0, self.K - K), value = -1) if self.K != K else ids).contiguous()
        slots = self._certain()
        if slots is None:
            return None
        ids = torch.Tensor() if ids is None else ids
        bad, uncertain = self.mod.check(ids, self.vocab, *slots)
        return None if bad or uncertain else Session(self, tensors, batch, ids)

    def plain(self) -> Optional["Session"]:
        """The session of queries without inputs: the parameters alone, as every query finds them (inside a
        :func:`pyjuice.fast_inference` scope, which fixes them: the first one)."""
        if self._plain is not None:
            return self._plain[0]
        session = self.session({})
        if is_active():
            self._plain = (session,)
            register_layer(self)
        return session

    def _release_fast_inference_params(self, poison: bool = False):
        self._plain = None

    def _tensors(self, given) -> Optional[tuple]:
        """``([every level's tensors, every variable's], their batch)`` of a session's ``sum_external_params`` (a sum given
        none: an empty tuple), or None where they are not tensors of the chain's sums."""
        if not isinstance(given, dict) or not given:
            return None
        batch, of = 1, {}
        for ns, t in given.items():
            t = (t,) if torch.is_tensor(t) else t
            if not isinstance(t, (tuple, list)) or not t or not all(torch.is_tensor(x) and x.dim() > 1 for x in t):
                return None
            batch, of[ns] = max(batch, *(x.size(0) for x in t)), t
        source = self.backend.translation.source
        if any(isinstance(ns, str) for ns in of):                    # (registered groups: their nodes' slices)
            try:
                of = source._expand_external_params_groups({ns: tuple(x.expand(batch, *x.shape[1:]) if x.size(0) == 1 else x for x in t)
                                                            for ns, t in of.items()}, batch)
            except (AssertionError, NotImplementedError):
                return None
        owners = {}
        for ns, t in of.items():
            if getattr(ns, "parameterization", None) is None or (owner := ns.parameterization.storage_owner(ns)) in owners:
                return None
            owners[owner] = t
        read = set()
        tensors = [[()] * len(group) for group in (self.up, self.emit)]
        for out, group in zip(tensors, (self.up, self.emit)):
            for k, ns in enumerate(group):
                if getattr(ns, "parameterization", None) is not None and (owner := ns.parameterization.storage_owner(ns)) in owners:
                    out[k] = owners[owner]
                    read.add(owner)
        return (tensors, batch) if len(read) == len(owners) else None

    def _certain(self) -> Optional[tuple]:
        """``(probs [rows, K], rows [K])``: the slots' own distributions, which must be certain of their own number each (one
        list of them for every variable, or None)."""
        if self._slots is None:
            tr = self.backend.translation
            if tr._children is None:
                tr._children = tr._child_rows()
            rows, layers = tr._children
            one = len(rows) == len(layers) == 1 and rows[0].numel() == tr.num_values
            self._slots = (layers[0], rows[0].to(torch.int32)) if one else ()
        if not self._slots or self._slots[0].params.dtype != torch.float32:
            return None
        return self._slots[0].params.detach(), self._slots[1]


def _moves(layout) -> dict:
    """The automaton's moves at every boundary: the (column, next column) pairs some class leads along, by column (``fptr``
    [n, W + 1], ``fsucc``) and by next column (``rptr``, ``rcol``, and ``rent`` the pair), a boundary's from ``eoff`` on, and
    every pair's classes (``cptr``, ``clist``)."""
    n, W = layout.n, layout.max_width
    out = {k: [] for k in ("fsucc", "rent", "rcol", "count", "clist")}
    eoff, fptr, rptr = np.zeros(n + 1, dtype = np.int64), np.zeros((n, W + 1), dtype = np.int64), np.zeros((n, W + 1), dtype = np.int64)
    for t in range(n):
        q, c = np.nonzero((nx := layout.next_col_at(t).numpy()) >= 0)
        s = nx[q, c]
        order = np.lexsort((c, s, q))
        q, c, s = q[order], c[order], s[order]
        pair, first, count = np.unique(q * W + s, return_index = True, return_counts = True)
        q, s = pair // W, pair % W
        eoff[t + 1] = eoff[t] + pair.size
        fptr[t, 1:] = np.cumsum(np.bincount(q, minlength = W))
        rptr[t, 1:] = np.cumsum(np.bincount(s, minlength = W))
        back = np.lexsort((q, s))
        for k, v in dict(fsucc = s, rent = back, rcol = q[back], count = count, clist = c).items():
            out[k].append(v)
    out = {k: np.concatenate(v) if v else np.zeros(0, dtype = np.int64) for k, v in out.items()}
    return dict(eoff = eoff, fptr = fptr, rptr = rptr, cptr = np.concatenate([[0], np.cumsum(out.pop("count"))]), **out)


class Session:
    """
    A decoder's inputs in the kernels' hands (:meth:`Chain.session`), and the queries under them.

    :ivar batch: their batch size: every query's, or 1
    """

    free = free_host = None                                         # (as :class:`~..state.ExternalInputs`: they leave none free)

    def __init__(self, chain: Chain, tensors: list, batch: int, ids: torch.Tensor):
        self.chain, self.tensors, self.ids, self.sums = chain, tensors, ids, batch
        self.batch = max(batch, ids.size(0) if ids.dim() == 3 else 1)
        self._made = None

    def made(self):
        """What the kernels keep for the session: from the parameters as its first query finds them (or the first after
        :meth:`forget`)."""
        if self._made is None:
            made = self.chain.static.session()
            made.begin(self.chain.backend.translation.source.params.detach(), *self.tensors, self.sums, self.ids)
            self._made = made
        return self._made

    def forget(self):
        self._made = None

    def _evidence(self, data: torch.Tensor, miss: np.ndarray) -> tuple:
        """``(tokens [batch, variables], -1 where missing; every sample's last level with something observed, -1: none)``."""
        ch = self.chain
        x = data.cpu().numpy()
        x = np.where(miss, -1, np.where(x < 0, x + ch.vocab, x))    # (a negative one counts from the end, as an index does)
        bad = ~miss & ((x < 0) | (x >= ch.vocab))
        if bad.any():
            raise IndexError(f"Token {int(data.cpu().numpy()[bad][0])} is not in the vocabulary of {ch.vocab} tokens.")
        last = np.where(miss.all(axis = 1), -1, ch.level_of[ch.n - 1 - np.argmax(~miss[:, ::-1], axis = 1)])
        return x, last

    def _upload(self, *arrays) -> list:
        """The arrays on the device as int32, in one copy."""
        flat = torch.from_numpy(np.concatenate([a.reshape(-1) for a in arrays]).astype(np.int32)).to(self.chain.dev)
        out, at = [], 0
        for a in arrays:
            out.append(flat[at:at + a.size].view(a.shape))
            at += a.size
        return out

    def marginal(self, data: torch.Tensor, miss: np.ndarray) -> torch.Tensor:
        """``log p(evidence, constraint)`` [batch, 1] (``miss``: bool [batch, variables], on the host)."""
        x, seen = self._evidence(data, miss)
        x, seen, last = self._upload(x, seen, np.maximum(seen, 0))
        none = torch.Tensor()
        return self.made().run(x, seen, last, none, False, none, none, none, none)[:, None] * LN2

    def conditional(self, data: torch.Tensor, miss: np.ndarray, targets: np.ndarray, return_log_marginal: bool = False,
                    candidates: Optional[torch.Tensor] = None):
        """As :func:`~.conditional.conditional`, of the missing positions ``targets`` (bool [batch, variables], on the
        host)."""
        ch = self.chain
        x, seen = self._evidence(data, miss)
        B, (b, t) = x.shape[0], np.nonzero(targets)
        M, level, none = b.size, ch.level_of[t], torch.Tensor()
        width = ch.vocab if candidates is None else candidates.size(2)
        if M == 0 or width == 0:
            out = torch.empty((M, width), dtype = torch.float32, device = ch.dev)
            return (out, self.marginal(data, miss)[:, 0][torch.from_numpy(b).to(ch.dev)]) if return_log_marginal else out
        first, last, want = np.full(B, ch.NL), np.full(B, -1), np.zeros((B, ch.NL), dtype = np.int64)
        np.minimum.at(first, b, level)
        np.maximum.at(last, b, level)                               # (a sample without a target: nothing to do)
        want[b, level] = 1
        x, on, last, under, want, rows = self._upload(x, seen, last, first + 1, want, np.stack([b, level], axis = 1))
        one = M == B and (t == t[0]).all()                          # (the same position of every sample)
        if candidates is None:
            cand, out = none, torch.full((M, width), -float("inf"), dtype = torch.float32, device = ch.dev)
        else:
            cand = candidates[:, int(t[0])] if one else candidates[tuple(torch.from_numpy(i).to(candidates.device) for i in (b, t))]
            cand, out = cand.to(ch.dev, torch.int32).contiguous(), torch.empty((M, width), dtype = torch.float32, device = ch.dev)
        total = self.made().run(x, on, last, under, bool((seen > first).any()), want, rows, cand, out)
        if not return_log_marginal:
            return out
        return out, (total if one else total[rows[:, 0].long()]) * LN2

"""
The queries of a constrained CHAIN in a few launches (:class:`Chain`), in place of the layers' passes and the host's plans of
them: a circuit of latents one after the other, as the Codpular HMM is -- a sum of at most 64 nodes and 64 children between
two of them, plain or low-rank (:mod:`..external_params.low_rank`), and beside each latent a low-rank sum over the slots of
one variable.

A value there is a (latent state, automaton column) pair. A session (:class:`Session`) makes the sums' weights and the slots'
masses from its tensors at its first query, and keeps what stands under the latents with nothing observed, as far up the
chain as its queries have asked; a query then goes from the root to its last target through the columns its evidence reaches
-- one, along a decoded prefix --, and only for a target with something observed after it, up from there. Nothing of a query
is kept for the next, so their evidence may differ in any way. The kernels (``kernels/c/chain.cu``) say how; the values are
fp32 log-sums, whatever ``precision`` or ``storage`` a query asks for.

Under an automaton at most :data:`COLUMNS` states wide at every boundary but the last (where the states that are left,
accepted all, count for one) a sample's queries fit one block of the device each. A WIDER one (up to :data:`WIDE`) has what
stands under the latents made a level a launch, by many blocks, and only the questions decoding asks: the first token past a
decoded prefix, or the prefix's own probability (:meth:`Session.serves`). A session's other questions are the general passes'.

Everything else -- other structures, a mixture of rank-one scales, inputs that are no slots -- is the general passes', and the
answers agree to float rounding.
"""

from __future__ import annotations

import math
import weakref
from typing import Optional

import numpy as np
import torch
from numba import njit

from pyjuice.utils.fast_inference import is_active, register_layer

from ..compiled.layout import next_columns
from ..external_params.low_rank import is_low_rank

#: The kernels serve where they can; off: the general passes
ENABLED = True

#: The most latent states, slots, ranks of a sum's terms together, and automaton columns at a boundary, in a block of the
#: device's; the most entries of the automaton's table (every column's next one by class, at every position)
SMALL, SLOTS, RANK, COLUMNS, ENTRIES = 64, 1024, 128, 64, 1 << 25
#: The most columns of a wider automaton (16 bits number them), and the most moves of its states (the pairs of a state and a class
#: that leads on)
WIDE, MOVES = (1 << 16) - 1, 1 << 25
#: The share of the device's memory that what stands under the latents may take for a batch, every column of a wider automaton's
SHARE = 1 / 8
#: The entries of the automaton's table (a state's next one by class) that are looked through at once for its moves; the most
#: states times boundaries whose columns the host keeps
TABLE, PLACES = 1 << 24, 1 << 27
LN2 = math.log(2.0)
_READ = ("sum_external_params", "soft_evidence_cat_ids")            # (the inputs the kernels read)
_NONE, _NOWHERE = torch.Tensor(), np.zeros((0, 0), dtype = bool)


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

    :ivar place: a node group that holds external tensors (every low-rank sum: its storage owner's) -> their number
    """

    @staticmethod
    def of(backend) -> Optional["Chain"]:
        """The backend's, or None where its circuit or its automaton is not one for the kernels."""
        tr, layout, C = backend.translation, backend.layout, backend.automaton.num_classes
        if tr is None or not tr.tables or not backend.satisfiable or backend.device.type != "cuda" or \
                tr.source.params.dtype != torch.float32 or (W := _most_columns(layout)) > WIDE:
            return None
        levels, leaves = levels_of(tr), _slots(tr)
        if levels is None or leaves is None:
            return None
        from ..kernels.c import get_chain_module
        mod = get_chain_module()
        if mod is None:
            return None
        reads = [level.table is not None for level in levels]
        for wide in (False, True):
            if not wide and (W > COLUMNS or layout.n * W * C > ENTRIES):
                continue
            moves = _wide_moves(layout, reads, backend.device) if wide else _moves(layout, reads, backend.device)
            if moves is None:
                continue
            most = np.diff(moves["eoff"], axis = 0).max(axis = 0).tolist()                # a position's moves, their classes
            with torch.cuda.device(backend.device):                                       # (their shared memory holds it all?)
                if mod.fits(-(-tr.num_values // 64) * 64, layout.token_class.numel(), C, W, layout.n, *most, len(levels), RANK, wide):
                    return Chain(backend, levels, leaves, moves, mod)
        return None

    def __init__(self, backend, levels: list, leaves: tuple, moves: dict, mod):
        tr, self.dev = backend.translation, backend.device
        self.translation, self.leaves, self.place, self._plain = weakref.proxy(tr), leaves[0], {}, None
        i32 = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype = np.int32))
        first = {}                                                  # (a set of parameters many sums read: its table once)
        up, emit = [level.ns for level in levels], [level.table for level in levels if level.table is not None]
        sums = [[self._sum(mod, ns, first) for ns in group] for group in (up, emit)]
        lv = moves["levels"]
        for l, ns in enumerate(up):
            table = _first_places(ns.get_source_ns())
            fed = np.repeat((table >= 0).any(axis = 0), ns.ch_block_size)[:SMALL]           # the children that have a parent
            lv[l, 3:5] = ns.num_nodes, ns.num_ch_nodes
            lv[l, 8:10] = np.packbits(np.pad(fed, (0, SMALL - fed.size)), bitorder = "little").view(np.int32)
        tables = [i32(lv), torch.from_numpy(moves["nxt"]), *(i32(moves[k]) for k in ("eoff", "cptr", "clist", "fmove", "fcol")),
                  i32(backend.token_classes.host()), leaves[1]]
        self.wide = "columns" in moves
        wide = [i32(moves[k]) for k in ("columns", "steps")] + [torch.from_numpy(moves[k]) for k in ("first", "classes", "to", "place")] if self.wide else []
        self.kernels = mod.Chain(*sums, tables, wide, backend.token_classes.token_class.numel(), tr.num_values)
        self.backend = weakref.proxy(backend)
        size = 4 * SMALL * _most_columns(backend.layout) * len(levels)                    # (bytes a sample)
        self.most_batch = int(SHARE * torch.cuda.get_device_properties(self.dev).total_memory) // size if self.wide else None

    def _sum(self, mod, ns, first: dict):
        """A sum as the kernels read it: where the user's circuit keeps the blocks of its weights, its low-rank terms."""
        owner, par = ns.get_source_ns(), getattr(ns, "parameterization", None)
        if owner not in first:
            first[owner] = torch.from_numpy(_first_places(owner)).to(self.dev)
        where = first[owner], owner.block_size, owner.ch_block_size
        if par is None:
            return mod.Sum(*where, [], False, ns.num_nodes, ns.num_ch_nodes, self.place.setdefault(ns, len(self.place)))
        terms, holder = [], par.storage_owner(ns)
        for term in par.terms or (None,):
            shared = term is not None and term.child_columns is not None
            terms.append((par.rank if term is None else term.rank, ns.num_ch_nodes if term is None else term.width(ns.num_ch_nodes),
                          term.columns_on(self.dev).to(torch.int32).contiguous() if shared else _NONE))
        self.place[ns] = self.place.setdefault(holder, len(self.place))
        return mod.Sum(*where, terms, par.child_log_prior, ns.num_nodes, ns.num_ch_nodes, self.place[ns])

    def session(self, inputs: dict) -> Optional["Session"]:
        """The session of a decoder's ``inputs`` (keyword -> value), or None where the kernels cannot read them -- wrong ones
        among them, which the general passes' checks then name."""
        given, ids = inputs.get("sum_external_params"), inputs.get("soft_evidence_cat_ids")
        if len(inputs) > (given is not None) + (ids is not None) and any(v is not None for k, v in inputs.items() if k not in _READ) or \
                given is not None and (not isinstance(given, dict) or not given) or \
                ids is not None and (not torch.is_tensor(ids) or ids.numel() == 0):
            return None
        place = self.place
        try:
            if given is None:
                found = []
            else:
                try:
                    found = [(place[ns], t) for ns, t in given.items()]
                except KeyError:                                    # (registered groups among them, or no sums of the chain's)
                    found = [(place[ns], t) for ns, t in self._expanded(given).items()]
            made = self.kernels.open(found, _NONE if ids is None else ids, self.leaves.params)
        except (KeyError, TypeError, AttributeError, IndexError, AssertionError, NotImplementedError):   # (not such tensors, or nodes)
            return None
        return None if made is None or self.wide and made.batch > self.most_batch else Session(self, made, inputs)

    def _expanded(self, given: dict) -> dict:
        """With every registered group's tensors as its nodes' slices of them."""
        given = {ns: [t] if torch.is_tensor(t) else t for ns, t in given.items()}
        batch = max(t.size(0) for ts in given.values() for t in ts)
        return self.translation.source._expand_external_params_groups(
            {ns: tuple(t.expand(batch, *t.shape[1:]) if t.size(0) == 1 else t for t in ts) for ns, ts in given.items()}, batch)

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


def _slots(translation) -> Optional[tuple]:
    """``(input layer, rows int32)``: where the user's circuit keeps the distributions of the slots, a list of them or several
    (a variable's own) one after the other, or None where they lie in more than one layer or are not one a value."""
    if translation._children is None:
        translation._children = translation._child_rows()
    rows, layers = translation._children
    if len(layers) != 1 or any(r.numel() != translation.num_values for r in rows):
        return None
    return layers[0], torch.cat(rows).to(torch.int32).cpu()


def _first_places(ns) -> np.ndarray:
    """int32 [node blocks, child blocks]: where every block of a sum's parameters begins in the circuit's (-1: no edge), a
    block's weights child by child."""
    out = np.full((ns.num_node_blocks, sum(cs.num_node_blocks for cs in ns.chs)), -1, dtype = np.int32)
    out[ns.edge_ids[0].cpu().numpy(), ns.edge_ids[1].cpu().numpy()] = ns._param_ids.cpu().numpy()
    return out


def _most_columns(layout) -> int:
    """The most columns of a boundary before a variable: those at the end, all accepted, are one."""
    return int(layout.width[:layout.n].max())


def live_moves(layout, device) -> Optional[tuple]:
    """
    The automaton of the states that a string can be in and still be accepted, at any boundary, on the host: ``(first int64
    [states + 2], classes int32 [moves], to int32 [moves], place int32 [n + 1, states + 1], states int32 [n + 1, W])`` -- every
    state's moves to such states, by class in order, from ``first`` on; its column at a boundary (-1: none); every column's
    state --, the last state the dead one, which has no moves; or None: more than :data:`MOVES` or :data:`PLACES`. Read off the
    device's tables, some states at a time (few of a large automaton's classes lead anywhere from a state: the host never has the
    whole table).
    """
    tr = layout.transitions(device)
    at = (tr.col_of_state >= 0).any(dim = 0).nonzero()[:, 0]
    S = at.numel()
    if (layout.n + 1) * (S + 1) > PLACES:
        return None
    number = torch.full((tr.K + 1,), S, dtype = torch.int32, device = device)         # (the last: a padded column's)
    number[at] = torch.arange(S, dtype = torch.int32, device = device)
    count, classes, to, total = [], [], [], 0
    for some in at.split(max(1, TABLE // tr.C)):
        nxt = number[tr.delta[some].long()]
        q, c = (nxt < S).nonzero(as_tuple = True)
        total += q.numel()
        if total > MOVES:
            return None
        count.append(torch.bincount(q, minlength = some.numel()))
        classes.append(c.to(torch.int32))
        to.append(nxt[q, c])
    first = torch.nn.functional.pad(torch.cat(count).cumsum(0), (1, 1), value = 0)
    first[-1] = total
    place = torch.nn.functional.pad(tr.col_of_state[:, at].to(torch.int32), (0, 1), value = -1)
    return first.cpu(), torch.cat(classes).cpu(), torch.cat(to).cpu(), place.cpu(), number[tr.state_id.long()].cpu()


def _moves(layout, reads: list, device) -> dict:
    """
    The automaton between the levels of a chain (``reads``: whether a level reads a variable), the columns after the last one's
    as one.

    :returns: ``nxt`` int8 [n, W, C], the column every column leads to by class (-1: none); its MOVES, the (column, next column)
        pairs some class leads along, a variable's by column: ``fmove`` both (``column << 8 | next``), ``cptr``, ``clist`` the
        classes, ``fcol`` [n, W + 1] a column's first one, ``eoff`` [n + 1, 2] a variable's first one and the first of their
        classes; and ``levels`` [levels, 12]: the variable (-1: none), the columns before and after it, its nodes and children (0
        here), the first move, their number, the boundary before it, its children that have a parent (0 here), 0
    """
    n, W, C, L = layout.n, _most_columns(layout), layout.num_classes, len(reads)
    out = {k: [] for k in ("fmove", "count", "clist")}
    nxt, width = np.full((n, W, C), -1, dtype = np.int8), np.append(layout.width[:n].numpy(), 1)
    eoff, fcol, lv, t = np.zeros(n + 1, dtype = np.int64), np.zeros((n, W + 1), dtype = np.int64), np.zeros((L, 12), dtype = np.int32), 0
    tr = layout.transitions(device)
    every = torch.stack([torch.nn.functional.pad(next_columns(tr.delta, tr.state_id.long(), tr.col_of_state, k, int(width[k])).to(torch.int16),
                                                 (0, 0, 0, W - int(width[k])), value = -1) for k in range(n)]).cpu().numpy()    # (the device's tables)
    for l in range(L):
        lv[l, :3], lv[l, 7] = (-1, width[t], width[t]), t
        if not reads[l]:
            continue
        nx = every[t, :width[t]].astype(np.int64)
        nx = np.where(nx >= 0, 0, -1) if t + 1 == n else nx
        nxt[t, :nx.shape[0]] = nx
        q, c = np.nonzero(nx >= 0)
        s = nx[q, c]
        order = np.lexsort((c, s, q))
        pair, count = np.unique(q[order] * W + s[order], return_counts = True)
        eoff[t + 1] = eoff[t] + pair.size
        lv[l, :7] = t, width[t], width[t + 1], 0, 0, eoff[t], pair.size
        fcol[t, 1:] = np.cumsum(np.bincount(pair // W, minlength = W))
        for k, v in dict(fmove = pair // W << 8 | pair % W, count = count, clist = c[order]).items():
            out[k].append(v)
        t += 1
    out = {k: np.concatenate(v) for k, v in out.items()}
    cptr = np.concatenate([[0], np.cumsum(out.pop("count"))])
    return dict(nxt = nxt, eoff = np.stack([eoff, cptr[eoff]], axis = 1), fcol = fcol, levels = lv, cptr = cptr, **out)


@njit(cache = True)
def _steps(first, classes, to, salt):
    """The distinct next states of every state, each by a set of classes: ``(ptr [states + 1], nxt [steps], sig [steps], count
    [steps], step [moves])`` -- a state's steps from ``ptr`` on, ``sig`` the sum of its classes' numbers ``salt``, ``count`` how
    many they are, ``step`` a move's."""
    S, total = first.size - 1, 0
    ptr, at, step = np.zeros(S + 1, dtype = np.int64), np.full(S, -1, dtype = np.int64), np.empty(to.size, dtype = np.int64)
    for q in range(S):
        for e in range(first[q], first[q + 1]):
            s = to[e]
            if at[s] < ptr[q]:                                      # (a state before's, or none)
                at[s] = total
                total += 1
            step[e] = at[s]
        ptr[q + 1] = total
    nxt, sig, count = np.empty(total, dtype = np.int64), np.zeros(total, dtype = np.int64), np.zeros(total, dtype = np.int64)
    for e in range(to.size):
        k = step[e]
        nxt[k] = to[e]
        sig[k] += salt[classes[e]]
        count[k] += 1
    return ptr, nxt, sig, count, step


@njit(cache = True)
def _same_sets(classes, step, count, number, first, C):
    """``(member [sets, C], whether every step's classes are those of its set)``: the sets' as their ``first`` step has them, the
    others' compared one by one."""
    member, size = np.zeros((first.size, C), dtype = np.bool_), np.zeros(first.size, dtype = np.int64)
    for e in range(classes.size):
        k = number[step[e]]
        if first[k] == step[e]:
            member[k, classes[e]] = True
            size[k] += 1
    for i in range(count.size):
        if count[i] != size[number[i]]:
            return member, False
    for e in range(classes.size):
        if not member[number[step[e]], classes[e]]:
            return member, False
    return member, True


@njit(cache = True)
def _column_steps(state_id, place, width, ptr, nxt, number, W):
    """``(columns [n, W + 1], steps [..])``: every boundary's steps by column -- the next column (at the end: 0) ``<< 16 |`` the
    number of the classes' set --, and every column's first one."""
    n, total = state_id.shape[0] - 1, 0
    columns = np.zeros((n, W + 1), dtype = np.int64)
    for fill in (False, True):
        steps, total = np.empty(total if fill else 0, dtype = np.int64), 0
        for t in range(n):
            for q in range(W):
                columns[t, q] = total
                if q >= width[t]:
                    continue
                st = state_id[t, q]
                for e in range(ptr[st], ptr[st + 1]):
                    c = place[t + 1, nxt[e]]
                    if c >= 0:
                        if fill:
                            steps[total] = (0 if t + 1 == n else c) << 16 | number[e]
                        total += 1
            columns[t, W] = total
    return columns, steps


def _wide_moves(layout, reads: list, device) -> Optional[dict]:
    """
    The automaton between the levels of a chain, as :func:`_moves` has it, for one of many columns. Most of its moves share
    their classes with others -- a string of one more character is one by the same tokens wherever it stands --, so the slots'
    masses are summed by the distinct SETS of classes: what :func:`_moves` says of a variable's moves is here said of the sets,
    the same ones for every variable (``fcol``: the sets' own numbers).

    :returns: those tables, and ``columns``, ``steps`` (:func:`_column_steps`); on the host the automaton's ``first``,
        ``classes``, ``to`` and ``place`` (:func:`live_moves`; at the end every state's column 0) -- or None: too large for them
    """
    n, W, C, L = layout.n, _most_columns(layout), layout.num_classes, len(reads)
    table = live_moves(layout, device)
    if table is None:
        return None
    first, classes, to, place, state_id = (a.numpy() for a in table)
    ptr, nxt, sig, count, step = _steps(first, classes, to, np.random.default_rng(0).integers(1, 1 << 61, C, dtype = np.int64))
    _, one, number = np.unique(sig, return_index = True, return_inverse = True)
    if one.size >= 1 << 16:
        return None
    member, same = _same_sets(classes, step, count, number, one, C)
    if not same:                                                    # (two sets of one sum: as good as impossible)
        return None
    S, (k, c) = one.size, np.nonzero(member)
    P, ends = c.size, np.append(0, np.cumsum(np.bincount(k, minlength = S)))
    width = np.append(layout.width[:n].numpy(), 1)
    columns, steps = _column_steps(state_id, place, width, ptr, nxt, number, W)
    lv, t = np.zeros((L, 12), dtype = np.int32), 0
    for l in range(L):
        lv[l, :3], lv[l, 7] = (-1, width[t], width[t]), t
        if reads[l]:
            lv[l, :7] = t, width[t], width[t + 1], 0, 0, t * S, S
            t += 1
    each, last = np.arange(n)[:, None], np.where(place[n] >= 0, 0, -1)[None]
    return dict(nxt = np.zeros((1, 1, C), dtype = np.int8), eoff = np.arange(n + 1)[:, None] * np.array([S, P]), levels = lv,
                cptr = np.append((ends[None, :-1] + each * P).ravel(), n * P), clist = np.tile(c, n), fmove = np.zeros(n * S, dtype = np.int64),
                fcol = np.tile(np.arange(S + 1), n), columns = columns, steps = steps.astype(np.uint32).view(np.int32),
                first = first, classes = classes, to = to, place = np.concatenate([place[:n], last]))


class Session:
    """
    A decoder's inputs in the kernels' hands (:meth:`Chain.session`), and the queries under them.

    :ivar batch: their batch size: every query's, or 1
    """

    free = free_host = None                                         # (as :class:`~..state.ExternalInputs`: they leave none free)

    def __init__(self, chain: Chain, made, inputs: dict):
        self.chain, self.made, self.batch, self.inputs, self._general = chain, made, made.batch, inputs, None

    def serves(self, miss: np.ndarray, targets: Optional[np.ndarray] = None) -> bool:
        """Whether the kernels answer the question (bool [batch, variables], on the host: what is missing, and the conditional's
        targets, or None for a marginal): any, under an automaton of few columns; under a wide one what decoding asks -- every
        sample has a prefix and nothing after it, and no target but its first missing position."""
        if not self.chain.wide:
            return True
        if (miss[:, :-1] & ~miss[:, 1:]).any():
            return False
        return targets is None or not (targets[:, 1:] & miss[:, :-1]).any()

    def general(self):
        """The session's inputs for the general passes (made at its first question that the kernels do not answer)."""
        tr, make = self.chain.translation, self.chain.backend.general_inputs
        tr.refresh()
        if self._general is None:
            self._general = make(self.inputs) if self.inputs else tr.no_inputs(make)
        return self._general

    def begin(self):
        """Make the weights and the tables from the parameters as they are (else the first query does): while the device is at
        it the host prepares that query."""
        self.made.begin(self.chain.translation.source.params)

    def forget(self):
        """Drop what was made with the parameters as they were: the next query makes it again."""
        self.made.forget()
        if self._general is not None:
            self._general.forget()

    def close(self):
        """Drop everything: no query comes."""
        self.made = self._general = self.inputs = None

    def _query(self, data: torch.Tensor, miss: np.ndarray, asked: np.ndarray, candidates: torch.Tensor = _NONE) -> tuple:
        return self.made.query(self.chain.translation.source.params, data.cpu().numpy(), miss, asked, candidates)

    def marginal(self, data: torch.Tensor, miss: np.ndarray) -> torch.Tensor:
        """``log p(evidence, constraint)`` [batch, 1] (``miss``: bool [batch, variables], on the host)."""
        return self._query(data, miss, _NOWHERE)[0][:, None] * LN2

    def conditional(self, data: torch.Tensor, miss: np.ndarray, targets: np.ndarray, return_log_marginal: bool = False,
                    candidates: Optional[torch.Tensor] = None):
        """As :func:`~.conditional.conditional`, of the missing positions ``targets`` (bool [batch, variables], on the
        host)."""
        if not targets.any() or candidates is not None and candidates.size(2) == 0:
            out = torch.empty((int(targets.sum()), self.chain.kernels.vocab if candidates is None else candidates.size(2)),
                              dtype = torch.float32, device = self.chain.dev)
            rows = torch.from_numpy(np.nonzero(targets)[0]).to(self.chain.dev)
            return (out, self.marginal(data, miss)[:, 0][rows]) if return_log_marginal else out
        total, out, rows = self._query(data, miss, targets, _NONE if candidates is None else candidates)
        return (out, total[rows.long()] * LN2) if return_log_marginal else out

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
decoded prefix, or the prefix's own probability (:meth:`Session.serves`). A session's other questions are those of the sweeps along other
chains (:mod:`.slots`), up to :data:`.wide.COLUMNS` columns; of more, the general passes'.

Everything else -- other structures, a mixture of rank-one scales, inputs that are no slots -- is the general passes', and the
answers agree to float rounding.
"""

from __future__ import annotations

import math
import weakref
from typing import Optional

import numpy as np
import torch

from pyjuice.utils.fast_inference import is_active, register_layer

from ....structure import analyze_structure
from ..external_params.low_rank import is_low_rank
from . import automaton

#: The kernels serve where they can; off: the general passes
ENABLED = True

#: The most latent states, slots, ranks of a sum's terms together, and automaton columns at a boundary, in a block of the
#: device's; the most entries of the automaton's table (every column's next one by class, at every position)
SMALL, SLOTS, RANK, COLUMNS, ENTRIES = 64, 1024, 128, 64, 1 << 25
#: The most columns of a wider automaton (16 bits number them)
WIDE = (1 << 16) - 1
#: The share of the device's memory that what stands under the latents may take for a batch, under a wider automaton, did every sample's slots lead to all of its columns
SHARE = 1 / 8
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
            return out if var == translation.num_vars else None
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


class Sums:
    """
    A chain's circuit as the kernels read it, whatever the automaton (:meth:`of`: kept with the circuit).

    :ivar levels: its :class:`Level` s, from the root down
    :ivar leaves: :func:`_slots`
    :ivar place: a node group that holds external tensors (every low-rank sum: its storage owner's) -> their number
    :ivar up, emit: the levels' sums and those over the variables' slots, as the kernels are told them
    :ivar sizes: int32 [levels, 12], what the kernels' table of the levels says of the sums (:func:`_level_table`)
    """

    @staticmethod
    def of(translation, device, mod) -> Optional["Sums"]:
        """A translated circuit's, or None where it is no chain."""
        def make():
            levels, leaves = levels_of(translation), _slots(translation)
            return None if levels is None or leaves is None else Sums(levels, leaves, device, mod)
        return analyze_structure(translation.pc).kept("chain of latents", device, make)

    def __init__(self, levels: list, leaves: tuple, device, mod):
        self.levels, self.leaves, self.place, first = levels, leaves, {}, {}                 # (first: a set of parameters many sums read: its table once)
        self.up, self.emit = ([self._sum(mod, ns, first, device) for ns in group] for group in ([level.ns for level in levels], [level.table for level in levels if level.table is not None]))
        self.sizes = np.zeros((len(levels), 12), dtype = np.int32)
        for l, level in enumerate(levels):
            ns = level.ns
            table = _first_places(ns.get_source_ns())
            fed = np.repeat((table >= 0).any(axis = 0), ns.ch_block_size)[:SMALL]           # the children that have a parent
            self.sizes[l, 3:5] = ns.num_nodes, ns.num_ch_nodes
            self.sizes[l, 8:10] = np.packbits(np.pad(fed, (0, SMALL - fed.size)), bitorder = "little").view(np.int32)

    def _sum(self, mod, ns, first: dict, device):
        """A sum as the kernels read it: where the user's circuit keeps the blocks of its weights, its low-rank terms."""
        owner, par = ns.get_source_ns(), getattr(ns, "parameterization", None)
        if owner not in first:
            first[owner] = torch.from_numpy(_first_places(owner)).to(device)
        where = first[owner], owner.block_size, owner.ch_block_size
        if par is None:
            return mod.Sum(*where, [], False, ns.num_nodes, ns.num_ch_nodes, self.place.setdefault(ns, len(self.place)))
        terms, holder = [], par.storage_owner(ns)
        for term in par.terms or (None,):
            shared = term is not None and term.child_columns is not None
            terms.append((par.rank if term is None else term.rank, ns.num_ch_nodes if term is None else term.width(ns.num_ch_nodes),
                          term.columns_on(device).to(torch.int32).contiguous() if shared else _NONE))
        self.place[ns] = self.place.setdefault(holder, len(self.place))
        return mod.Sum(*where, terms, par.child_log_prior, ns.num_nodes, ns.num_ch_nodes, self.place[ns])


class Chain:
    """
    A backend's chain on its device.

    :ivar place: :attr:`Sums.place`
    """

    @staticmethod
    def of(backend) -> Optional["Chain"]:
        """The backend's, or None where its circuit or its automaton is not one for the kernels."""
        tr, layout, C = backend.translation, backend.layout, backend.automaton.num_classes
        if tr is None or not tr.tables or not backend.satisfiable or backend.device.type != "cuda" or \
                tr.source.params.dtype != torch.float32 or (W := automaton.most_columns(layout)) > WIDE:
            return None
        from ..kernels.c import get_chain_module
        mod = get_chain_module()
        circuit = None if mod is None else Sums.of(tr, backend.device, mod)
        if circuit is None:
            return None
        for wide in (False, True):
            if not wide and (W > COLUMNS or layout.n * W * C > ENTRIES):
                continue
            moves = (_wide_moves if wide else _moves)(layout, circuit, backend.device)
            if moves is None:
                continue
            most = np.diff(moves["eoff"], axis = 0).max(axis = 0).tolist()                # a position's moves, their classes
            with torch.cuda.device(backend.device):                                       # (their shared memory holds it all?)
                if mod.fits(-(-tr.num_values // 64) * 64, layout.token_class.numel(), C, W, layout.n, *most, len(circuit.levels), RANK, wide):
                    return Chain(backend, circuit, moves, mod)
        return None

    def __init__(self, backend, circuit: Sums, moves: dict, mod):
        tr, self.dev = backend.translation, backend.device
        self.translation, self.leaves, self.place, self._plain = weakref.proxy(tr), circuit.leaves[0], circuit.place, None
        tables = [torch.from_numpy(moves[k]) for k in ("levels", "nxt", "eoff", "cptr", "clist", "fmove", "fcol")] + [torch.from_numpy(backend.token_classes.host()), circuit.leaves[1]]
        self.wide = "columns" in moves
        wide = [torch.from_numpy(moves[k]) for k in ("columns", "steps", "first", "classes", "to", "place")] if self.wide else []
        self.kernels = mod.Chain(circuit.up, circuit.emit, tables, wide, backend.token_classes.token_class, tr.num_values)
        self.backend, self.firsts = weakref.proxy(backend), backend.layout.first_columns if backend.layout.anywhere else None         # (firsts: where a string can begin, by the automaton's state)
        size = 4 * SMALL * int(moves["levels"][:, 1].sum())                                       # (bytes a sample, did its slots lead to every column)
        self.most_batch = int(SHARE * torch.cuda.get_device_properties(self.dev).total_memory) // size if self.wide else None
        self.others = None                                              # what the sweeps read of it (:class:`.slots.Circuit`), once a session asks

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


def _level_table(circuit: Sums, width: np.ndarray, eoff: np.ndarray) -> np.ndarray:
    """int32 [levels, 12], a level each: the variable (-1: none), the columns before and after it, its nodes and children, its variable's first move, their number (``eoff``), the boundary before it, its
    children that have a parent (64 bits), 0."""
    out, t = circuit.sizes.copy(), 0
    for l, level in enumerate(circuit.levels):
        out[l, :3], out[l, 7] = (-1, width[t], width[t]), t
        if level.table is not None:
            out[l, :3], out[l, 5:7] = (t, width[t], width[t + 1]), (eoff[t], eoff[t + 1] - eoff[t])
            t += 1
    return out


def _moves(layout, circuit: Sums, device) -> Optional[dict]:
    """
    The automaton between the levels of a chain, the columns after the last variable's as one.

    :returns: :func:`~.automaton.moves_by_column`'s tables, and ``levels`` (:func:`_level_table`) -- or None: too large for :func:`~.automaton.live_moves`
    """
    n, W, width = layout.n, automaton.most_columns(layout), np.append(layout.width[:layout.n].numpy(), 1)
    table = automaton.live_moves(layout)
    if table is None:
        return None
    nxt, fmove, cptr, clist, eoff, fcol = automaton.moves_by_column(*(a.numpy() for a in table), width, W, layout.num_classes)
    return dict(levels = _level_table(circuit, width, eoff[:, 0]), nxt = nxt, eoff = eoff, cptr = cptr, clist = clist, fmove = fmove, fcol = fcol)


def _wide_moves(layout, circuit: Sums, device) -> Optional[dict]:
    """
    The automaton between the levels of a chain, as :func:`_moves` has it, for one of many columns. Most of its moves share
    their classes with others -- a string of one more character is one by the same tokens wherever it stands --, so the slots'
    masses are summed by the distinct SETS of classes: what :func:`_moves` says of a variable's moves is here said of the sets,
    the same ones for every variable (``fcol``: the sets' own numbers).

    :returns: those tables, and ``columns``, ``steps`` (:func:`~.automaton.column_steps`); on the host the automaton's ``first``,
        ``classes``, ``to`` and ``place`` (:func:`~.automaton.live_moves`) -- or None: too large for them
    """
    n, W, C, width = layout.n, automaton.most_columns(layout), layout.num_classes, np.append(layout.width[:layout.n].numpy(), 1)
    table = automaton.live_moves(layout)
    if table is None:
        return None
    first, classes, to, place, state_id = (a.numpy() for a in table)
    ptr, nxt, number, ends, c, same = automaton.sets_of(first, classes, to)
    S, P = ends.size - 1, c.size
    if not same or S >= 1 << 16:                                    # (two sets of one sum: as good as impossible)
        return None
    columns, steps = automaton.column_steps(state_id, place, width, ptr, nxt, number, W)
    each, i32 = np.arange(n)[:, None], lambda a: a.astype(np.int32)
    return dict(levels = _level_table(circuit, width, np.arange(n + 1) * S), nxt = np.zeros((1, 1, C), dtype = np.int8), eoff = i32(np.arange(n + 1)[:, None] * np.array([S, P])),
                cptr = i32(np.append((ends[None, :-1] + each * P).ravel(), n * P)), clist = np.tile(c, n), fmove = np.zeros(n * S, dtype = np.int32),
                fcol = i32(np.tile(np.arange(S + 1), n)), columns = i32(columns), steps = steps, first = first, classes = classes, to = to, place = place)


class Session:
    """
    A decoder's inputs in the kernels' hands (:meth:`Chain.session`), and the queries under them.

    :ivar batch: their batch size: every query's, or 1
    """

    free = free_host = None                                         # (as :class:`~..state.ExternalInputs`: they leave none free)

    def __init__(self, chain: Chain, made, inputs: dict):
        self.chain, self.made, self.batch, self.inputs, self._general = chain, made, made.batch, inputs, None
        self._others = self._begins = None                              # (the questions of the sweeps, once there is one: `_behind`; where the rows' strings begin)

    def serves(self, miss: np.ndarray, targets: Optional[np.ndarray] = None) -> bool:
        """Whether the kernels answer the question (bool [batch, variables], on the host: what is missing, and the conditional's
        targets, or None for a marginal): any, under an automaton of few columns; under a wide one what decoding asks -- every
        sample has a prefix and nothing after it, and no target but its first missing position. (The others: :meth:`_behind`.)"""
        if not self.chain.wide:
            return True
        if np.count_nonzero(miss[:, :-1] & ~miss[:, 1:]):
            return False
        return targets is None or not np.count_nonzero(targets[:, 1:] & miss[:, :-1])

    def _behind(self, data: torch.Tensor, miss: np.ndarray, targets: Optional[np.ndarray] = None, candidates: Optional[torch.Tensor] = None, whole: bool = True) -> Optional[tuple]:
        """The answer to a question that :meth:`serves` leaves, as :meth:`.slots.Questions.answer`; None: the general passes'."""
        if self._others is None:
            from .slots import Circuit, Questions
            circuit = Circuit.of(self.chain)
            self._others = (None if circuit is None else Questions(self, circuit),)
        return None if self._others[0] is None else self._others[0].answer(data, miss, targets, candidates, self._begins, whole)

    def general(self):
        """The session's inputs for the general passes (made at its first question that no kernels of a chain's answer)."""
        backend = self.chain.backend
        backend.translation.refresh()
        if self._general is None:
            self._general = backend.general_inputs(self.inputs) if self.inputs else backend.no_inputs()
        return self._general

    def begin_at(self, states: np.ndarray):
        """The rows' strings begin at these ``states`` of the automaton (int64, one a row, or one for all), under a layout that has them begin anywhere."""
        firsts = self.chain.firsts[states]
        self._begins = firsts[:, 0].tolist()
        self.made.begin_at(self._begins, firsts[:, 1].tolist())

    def begin(self):
        """Make the weights and the tables from the parameters as they are (else the first query does): while the device is at
        it the host prepares that query."""
        try:
            self.made.begin(self.chain.translation.source.params)
        except torch.cuda.OutOfMemoryError:                             # (the query makes them anew, or says so)
            self.made.forget()

    def forget(self):
        """Drop what was made with the parameters as they were: the next query makes it again."""
        self.made.forget()
        if self._others is not None and self._others[0] is not None:
            self._others[0].forget()
        if self._general is not None:
            self._general.forget()

    def close(self):
        """Drop everything: no query comes."""
        self.made = self._general = self._others = self.inputs = None

    def _query(self, data: torch.Tensor, miss: np.ndarray, asked: np.ndarray, candidates: torch.Tensor = _NONE) -> tuple:
        try:
            return self.made.query(self.chain.translation.source.params, data.cpu().numpy(), miss, asked, candidates)
        except BaseException:                                           # (what it was making is not told from what is there: the next one begins anew)
            self.forget()
            raise

    def draw(self, data: torch.Tensor, miss: np.ndarray, wanted: np.ndarray, each: int, key: int, mask_id: int) -> torch.Tensor:
        """Strings int64 [batch * each, variables], ``each`` of a row after another's (``miss``, ``wanted``: bool [batch, variables], on the host; wanted: some of the missing ones, one at least): these drawn
        together given what the row observes and the constraint, the others summed over and ``mask_id``; a row that no string goes on from is as it was given. ``key``: of the random numbers. Under a wide automaton
        of rows that :meth:`serves` says (``wanted`` aside)."""
        try:
            return self.made.draw(self.chain.translation.source.params, data.cpu().numpy(), miss, wanted, each, key, mask_id)
        except BaseException:
            self.forget()
            raise

    def marginal(self, data: torch.Tensor, miss: np.ndarray) -> Optional[torch.Tensor]:
        """``log p(evidence, constraint)`` [batch, 1] (``miss``: bool [batch, variables], on the host), or None: the general passes' to answer."""
        if self.serves(miss):
            return self._query(data, miss, _NOWHERE)[0][:, None] * LN2
        found = self._behind(data, miss)
        return None if found is None else found[0][:, None]

    def conditional(self, data: torch.Tensor, miss: np.ndarray, targets: np.ndarray, return_log_marginal: bool = False,
                    candidates: Optional[torch.Tensor] = None):
        """As :func:`~.conditional.conditional`, of the missing positions ``targets`` (bool [batch, variables], on the
        host), or None: as :meth:`marginal`."""
        if not np.count_nonzero(targets) or candidates is not None and candidates.size(2) == 0:
            out = torch.empty((int(targets.sum()), self.chain.kernels.vocab if candidates is None else candidates.size(2)),
                              dtype = torch.float32, device = self.chain.dev)
            rows = torch.from_numpy(np.nonzero(targets)[0]).to(self.chain.dev)
            total = self.marginal(data, miss) if return_log_marginal else None
            return out if not return_log_marginal else None if total is None else (out, total[:, 0][rows])
        if not self.serves(miss, targets):
            found = self._behind(data, miss, targets, candidates, return_log_marginal)
            return None if found is None else (found[1], found[0]) if return_log_marginal else found[1]
        total, out, rows = self._query(data, miss, targets, _NONE if candidates is None else candidates)
        return (out, total[rows.long()] * LN2) if return_log_marginal else out

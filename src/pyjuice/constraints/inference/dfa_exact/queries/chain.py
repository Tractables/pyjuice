"""
The queries of a constrained CHAIN in a few launches (:class:`Chain`), in place of the layers' passes and the host's plans of
them: a circuit of latents one after the other, as the Codpular HMM is -- a sum of at most 64 nodes and 64 children between
two of them, plain or low-rank (:mod:`..external_params.low_rank`), and beside each latent a low-rank sum over the slots of
one variable.

A value there is a (latent state, automaton column) pair. A session (:class:`Session`) makes the sums' weights and the slots'
masses from its tensors, and keeps what stands under the latents with nothing observed, as far up the chain as its queries have
asked; a query then goes from the root to its last target through the columns its evidence reaches -- one, along a decoded
prefix --, and only for a target with something observed after it, up from there. Nothing of a query is kept for the next, so
their evidence may differ in any way. The kernels (``kernels/c/chain.cu``) say how; the values are fp32 log-sums, whatever
``precision`` or ``storage`` a query asks for.

The columns are those of the PART of the automaton that the session's slots lead to from where its rows' strings begin, however
large the automaton: a thousand slots a variable have some tens of classes of tokens, and these lead from a state to a few, of
which those that no string of the slots tells apart count for one. The host finds them, some microseconds a sample
(``kernels/c/reached.h``), before the session's first query, and a sample's queries fit one block of the device each where they
are at most :data:`COLUMNS` at every boundary. Where they are MORE, the kernels are told of all of the automaton, up to
:data:`WIDE` columns (:meth:`Chain.widened`): what stands under the latents is made a level a launch, by many blocks, and only the
questions decoding asks are theirs: the first token past a decoded prefix, or the prefix's own probability
(:meth:`Session.serves`). A session's other questions are then those of the sweeps along other chains (:mod:`.slots`), up to
:data:`.wide.COLUMNS` columns; of more, the general passes'.

Everything else -- other structures, a mixture of rank-one scales, inputs that are no slots -- is the general passes', and the
answers agree to float rounding.
"""

from __future__ import annotations

import weakref
from typing import Optional

import numpy as np
import torch

from pyjuice.utils.fast_inference import is_active, register_layer

from ....draws import KEYS
from ....structure import analyze_structure
from ..external_params.low_rank import is_low_rank
from . import automaton

#: The kernels serve where they can; off: the general passes
ENABLED = True

#: The most latent states, slots, ranks of a sum's terms together, and automaton columns at a boundary, in a block of the device's
SMALL, SLOTS, RANK, COLUMNS = 64, 1024, 128, 64
#: The most columns of an automaton that the kernels are told of all of (16 bits number them)
WIDE = (1 << 16) - 1
#: The share of the device's memory that what stands under the latents may take for a batch, under a wider automaton, did every sample's slots lead to all of its columns
SHARE = 1 / 8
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
        self.levels, self.leaves, self.place, first = levels, leaves, {}, {}                 # (first: a set of parameters many sums read: its table once; so the columns that the children of their terms share)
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
            places = _first_places(owner)
            first[owner] = torch.from_numpy(places).to(device), owner.block_size % 4 == 0 and not (places[places >= 0] % 4).any()                                           # (whether four nodes' are one read)
        where = *first[owner], owner.block_size, owner.ch_block_size
        if par is None:
            return mod.Sum(*where, [], False, ns.num_nodes, ns.num_ch_nodes, self.place.setdefault(ns, len(self.place)))
        terms, holder = [], par.storage_owner(ns)
        for term in par.terms or (None,):
            shared = term is not None and term.child_columns is not None
            columns = _NONE
            if shared:
                columns = term.columns_on(device).to(torch.int32).contiguous().clone()                               # (of its own, so that the kernels may read it by fours)
                columns = first.setdefault(columns.cpu().numpy().tobytes(), columns)
            terms.append((par.rank if term is None else term.rank, ns.num_ch_nodes if term is None else term.width(ns.num_ch_nodes), columns))
        self.place[ns] = self.place.setdefault(holder, len(self.place))
        return mod.Sum(*where, terms, par.child_log_prior, ns.num_nodes, ns.num_ch_nodes, self.place[ns])


class Chain:
    """
    A backend's chain on its device.

    :ivar place: :attr:`Sums.place`
    :ivar most_batch: under tables of all of the automaton (:meth:`widened`), the most samples of a batch that they serve
    """

    @staticmethod
    def of(backend) -> Optional["Chain"]:
        """The backend's, or None where its circuit is not one for the kernels."""
        tr, dfa = backend.translation, backend.automaton
        if tr is None or not tr.tables or backend.device.type != "cuda" or tr.source.params.dtype != torch.float32:
            return None
        from ..kernels.c import get_chain_module
        mod = get_chain_module()
        circuit = None if mod is None else Sums.of(tr, backend.device, mod)
        if circuit is None:
            return None
        with torch.cuda.device(backend.device):                                           # (their shared memory holds what the kernels need?)
            fits = mod.fits(-(-tr.num_values // 64) * 64, dfa.vocab_size, dfa.num_classes, backend.n, len(circuit.levels), RANK)
        return Chain(backend, circuit, mod) if fits else None

    def __init__(self, backend, circuit: Sums, mod):
        tr, dfa, self.dev = backend.translation, backend.automaton, backend.device
        self.translation, self.leaves, self.place, self._plain, self._leaves_known = weakref.proxy(tr), circuit.leaves[0], circuit.place, None, False
        rows = mod.StateRows(*dfa._by_rows())
        self.kernels = mod.Chain(circuit.up, circuit.emit, torch.from_numpy(_level_table(circuit)), circuit.leaves[1], torch.from_numpy(backend.token_classes.host()), rows, backend.token_classes.token_class, tr.num_values)
        self.backend, self.initial, self._circuit, self._widened, self.most_batch = weakref.proxy(backend), np.array([dfa.initial], dtype = np.int64), circuit, None, 0
        self.others = None                                              # what the sweeps read of it (:class:`.slots.Circuit`), once a session asks

    def widened(self) -> bool:
        """Whether the kernels have all of the automaton, for the sessions whose slots lead to too many of its columns: told of it when the first one asks, if they can be."""
        if self._widened is None:
            layout, moves = self.backend.layout, None
            if layout.satisfiable and automaton.most_columns(layout) <= WIDE:
                moves = _wide_moves(layout, self._circuit)
            self._widened = moves is not None and self.kernels.widen(*(torch.from_numpy(moves[k]) for k in ("levels", "eoff", "cptr", "clist")),
                                                                     [torch.from_numpy(moves[k]) for k in ("columns", "steps", "first", "classes", "to", "place")])
            if self._widened:
                size = 4 * SMALL * int(moves["levels"][:, 1].sum())       # (bytes a sample, did its slots lead to every column)
                self.most_batch = int(SHARE * torch.cuda.get_device_properties(self.dev).total_memory) // size
        return self._widened

    def session(self, inputs: dict) -> Optional["Session"]:
        """The session of a decoder's ``inputs`` (keyword -> value), or None where the kernels cannot read them -- wrong ones
        among them, which the general passes' checks then name."""
        session = self.begin(inputs)
        return session if session is not None and session.settle() else None

    def begin(self, inputs: dict, tokens: bool = False, observes: bool = False) -> Optional["Session"]:
        """:meth:`session`, before the device has said whether the kernels can go by its tokens: that is :meth:`Session.settle`'s, which comes next. Meanwhile the weights are under way, and there is time for what the host has to do.
        ``tokens``, ``observes``: as :meth:`~...base.Backend.begun_inputs`'s."""
        given, ids = inputs.get("sum_external_params"), inputs.get("soft_evidence_cat_ids")
        if len(inputs) > (given is not None) + (ids is not None) and any(v is not None for k, v in inputs.items() if k not in _READ) or \
                given is not None and (not isinstance(given, dict) or not given) or \
                ids is not None and (not torch.is_tensor(ids) or ids.numel() == 0):
            return None
        rest = _NONE if ids is None else ids, self.leaves.params, self.translation.source.params, self._leaves_known, tokens, observes     # (the input nodes are looked at once in a scope that fixes the parameters)
        try:
            made = self.kernels.open_from({} if given is None else given, self.place, *rest)
            if made is NotImplemented:                              # (registered groups among them, or no sums of the chain's)
                made = self.kernels.open([(self.place[ns], t) for ns, t in self._expanded(given).items()], *rest)
        except (KeyError, TypeError, AttributeError, IndexError, AssertionError, NotImplementedError):   # (not such tensors, or nodes)
            return None
        return None if made is None else Session(self, made, inputs)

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
            if self._plain[0] is not None:
                self._plain[0].begin_at(None)
            return self._plain[0]
        session = self.session({})
        if is_active():
            self._plain = (session,)
            register_layer(self)
        return session

    def _release_fast_inference_params(self, poison: bool = False):
        self._plain, self._leaves_known = None, False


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


def _level_table(circuit: Sums, width: Optional[np.ndarray] = None, eoff: Optional[np.ndarray] = None) -> np.ndarray:
    """int32 [levels, 12], a level each: the variable (-1: none); the columns before and after it, by the automaton's ``width`` (none: 0); its nodes and children; its variable's first move, their number (``eoff``; none: 0); the
    boundary before it; its children that have a parent (64 bits); 0."""
    out, t = circuit.sizes.copy(), 0
    for l, level in enumerate(circuit.levels):
        own = int(level.table is not None)
        out[l, 0], out[l, 7] = t if own else -1, t
        if width is not None:
            out[l, 1:3] = width[t], width[t + own]
            if own:
                out[l, 5:7] = eoff[t], eoff[t + 1] - eoff[t]
        t += own
    return out


def _wide_moves(layout, circuit: Sums) -> Optional[dict]:
    """
    An automaton of many columns between the levels of a chain, those after the last variable's as one. Most of its moves share
    their classes with others -- a string of one more character is one by the same tokens wherever it stands --, so the slots'
    masses are summed by the distinct SETS of classes, the same ones for every variable.

    :returns: ``levels`` (:func:`_level_table`); ``eoff`` int32 [n + 1, 2], where a variable's sets and their classes begin, ``cptr`` where a set's, ``clist`` the classes; ``columns``, ``steps``
        (:func:`~.automaton.column_steps`); on the host the automaton's ``first``, ``classes``, ``to`` and ``place`` (:func:`~.automaton.live_moves`) -- or None: too large for them
    """
    n, W, width = layout.n, automaton.most_columns(layout), np.append(layout.width[:layout.n].numpy(), 1)
    table = automaton.live_moves(layout)
    if table is None:
        return None
    first, classes, to, place, state_id = (a.numpy() for a in table)
    ptr, nxt, number, ends, c, same = automaton.sets_of(first, classes, to)
    S, P = ends.size - 1, c.size
    if not same or S >= 1 << 16:                                    # (two sets of one sum: as good as impossible)
        return None
    columns, steps = automaton.column_steps(state_id, place, width, ptr, nxt, number, W)
    each, i32 = np.arange(n)[:, None], lambda a: np.ascontiguousarray(a, dtype = np.int32)
    return dict(levels = _level_table(circuit, width, np.arange(n + 1) * S), eoff = i32(np.arange(n + 1)[:, None] * np.array([S, P])), cptr = i32(np.append((ends[None, :-1] + each * P).ravel(), n * P)),
                clist = i32(np.tile(c, n)), columns = i32(columns), steps = steps, first = first, classes = classes, to = to, place = place)


class Session:
    """
    A decoder's inputs in the kernels' hands (:meth:`Chain.session`), and the queries under them.

    :ivar batch: their batch size: every query's, or 1
    :ivar after: the texts of a decoder's ``history`` that its rows' strings begin after (None: none), once that is known
    """

    free = free_host = None                                         # (as :class:`~..state.ExternalInputs`: they leave none free)

    def __init__(self, chain: Chain, made, inputs: dict):
        self.chain, self.made, self.batch, self.inputs, self._general = chain, made, made.batch, inputs, None
        self._states, self._key = chain.initial, None                   # (where the rows' strings begin: `begin_at`; the key of strings that are on their way: `key`)
        self._begun, self.after = "", False                             # (what was begun of a call's: `_next`)
        self._others = self._begins = None                              # (the questions of the sweeps, once there is one: `_behind`; the columns that the rows' strings begin at, in the tables of all of the automaton)

    def serves(self, miss: np.ndarray, targets: Optional[np.ndarray] = None) -> bool:
        """Whether the kernels answer the question (bool [batch, variables], on the host: what is missing, and the conditional's
        targets, or None for a marginal): any, where the slots lead to few of the automaton's columns; else what decoding asks --
        every sample has a prefix and nothing after it, and no target but its first missing position. (The others: :meth:`_behind`.)"""
        if self.made.is_few(COLUMNS):
            return True
        if not self._in_all_of_it() or not self.chain.widened() or self.batch > self.chain.most_batch or np.count_nonzero(miss[:, :-1] & ~miss[:, 1:]):
            return False
        return targets is None or not np.count_nonzero(targets[:, 1:] & miss[:, :-1])

    def _in_all_of_it(self) -> bool:
        """Whether the tables of all of the automaton have strings from where the rows' begin -- anywhere, or at its initial state, as its layout is --: what reads them is told where that is."""
        layout = self.chain.backend.layout
        if not layout.satisfiable:
            return False
        if not layout.anywhere:
            return bool((self._states == self.chain.initial).all())
        if self._begins is None:
            firsts = layout.first_columns[self._states]
            self._begins = firsts[:, 0].tolist()
            self.made.begin_in(self._begins, firsts[:, 1].tolist())
        return True

    def _behind(self, data: torch.Tensor, miss: np.ndarray, targets: Optional[np.ndarray] = None, candidates: Optional[torch.Tensor] = None, whole: bool = True) -> Optional[tuple]:
        """The answer to a question that :meth:`serves` leaves, as :meth:`.slots.Questions.answer`; None: the general passes'."""
        if not self._in_all_of_it():
            return None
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

    @property
    def holds_all(self) -> bool:
        """Whether no later question reads the sums' tensors again: of a batch, those about single tokens do, and drawing strings."""
        return self.made.holds_all

    def settle(self, states: Optional[np.ndarray] = None, query: Optional[str] = None, evidence = None, nothing: bool = False, args: tuple = ()) -> bool:
        """Whether the kernels can go by the session's tokens, which a new one has to be asked first (:meth:`Chain.begin`). If so, the rows' strings begin at ``states`` (:meth:`begin_at`), and what every question from there needs of
        the automaton and the slots is under way -- and so is the one that the call is about to ask (``query``, ..: as
        :meth:`~...base.Backend.settled_inputs`'s), where the slots lead to few of the automaton's columns."""
        self._states, self._begins, self._key = self.chain.initial if states is None else states, None, None
        next = self._next(query, evidence, nothing, args)
        self._begun = next[0]
        good = self._call(self.made.settle, self._states, COLUMNS, query == "_conditional", *next)
        if good and not self.chain._leaves_known and is_active():
            self.chain._leaves_known = True
            register_layer(self.chain)
        return good

    def _next(self, query: Optional[str], evidence, nothing: bool, args: tuple) -> tuple:
        """A question that comes next as the kernels' ``settle`` is told of it. Of a marginal of nothing, the backward pass says it; and where strings were drawn after the last one of these, it draws a string of every row as well, by the
        key that Python's ``random`` has next."""
        if query is not None and self.batch in (1, evidence[0].size(0)):
            data, missing = evidence
            if query == "_marginal":
                return ("total", data, missing, None, None, True, KEYS.next(), 0) if nothing else ("ask", data, missing, None, None, False, 0, 0)
            if query == "_conditional":
                return "ask", data, missing, missing if args[0] is None else args[0], args[2], nothing, 0, 0
            if query == "_sample" and args[0] is None and args[1] == 1:
                self._key = KEYS.draw()
                return "strings", data, missing, None, None, nothing, self._key, args[2]
        return "", _NONE, _NONE, None, None, False, 0, 0

    def begun(self, whole: bool = False):
        """The answer to what the call that gave the inputs asks, as its query returns it, where :meth:`settle` has begun it; else None. ``whole``: a conditional's log marginals too."""
        out = self.made.begun_answer(self._begun, whole) if self._begun else None
        if out is not None and self._begun == "strings":
            self._key = None
        return out

    def key(self) -> int:
        """A draw's key: the one that :meth:`settle` has begun to draw by, once, else another."""
        key, self._key = self._key, None
        return KEYS.draw() if key is None else key

    def begin_at(self, states: Optional[np.ndarray]):
        """The rows' strings begin at these ``states`` of the automaton (int64, one a row, or one for all; None: at its initial one)."""
        self._states, self._begins = self.chain.initial if states is None else states, None
        self.made.begin_at(self._states)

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

    def _call(self, how, *args):
        """What a method of the kernels' ``how`` returns, of the parameters as they are."""
        try:
            return how(self.chain.translation.source.params, *args)
        except BaseException:                                           # (what it was making is not told from what is there: the next one begins anew)
            self.forget()
            raise

    def ask(self, data: torch.Tensor, missing: torch.Tensor, targets: Optional[torch.Tensor], candidates: Optional[torch.Tensor] = None, whole: bool = True) -> Optional[tuple]:
        """A question in one go, of tensors on the host (``targets``: None for a marginal): ``(log p(evidence, constraint)`` of every row [batch, 1], or, if it is wanted (``whole``), of every target; the logs of what is asked
        for``)`` -- where the slots lead to few of the automaton's columns, and what is asked for is some missing position. None: :meth:`marginal` and :meth:`conditional` read it."""
        return self._call(self.made.ask, data, missing, targets, candidates, whole, COLUMNS)

    def strings(self, data: torch.Tensor, missing: torch.Tensor, wanted: Optional[torch.Tensor], each: int, key: int, mask_id: int) -> Optional[torch.Tensor]:
        """As :meth:`draw`, of tensors on the host (``wanted``: None for all that is missing), where the slots lead to few of the automaton's columns and something is wanted; else None."""
        return self._call(self.made.strings, data, missing, wanted, each, key, mask_id, COLUMNS)

    def _query(self, data: torch.Tensor, miss: np.ndarray, asked: np.ndarray, candidates: torch.Tensor = _NONE) -> tuple:
        return self._call(self.made.query, data.cpu().numpy(), miss, asked, candidates)

    def draw(self, data: torch.Tensor, miss: np.ndarray, wanted: np.ndarray, each: int, key: int, mask_id: int) -> torch.Tensor:
        """Strings int64 [batch * each, variables], ``each`` of a row after another's (``miss``, ``wanted``: bool [batch, variables], on the host; wanted: some of the missing ones, one at least): these drawn
        together given what the row observes and the constraint, the others summed over and ``mask_id``; a row that no string goes on from is as it was given. ``key``: of the random numbers. Of rows that
        :meth:`serves` says (``wanted`` aside)."""
        return self._call(self.made.draw, data.cpu().numpy(), miss, wanted, each, key, mask_id)

    def marginal(self, data: torch.Tensor, miss: np.ndarray) -> Optional[torch.Tensor]:
        """``log p(evidence, constraint)`` [batch, 1] (``miss``: bool [batch, variables], on the host), or None: the general passes' to answer."""
        if self.serves(miss):
            return self._query(data, miss, _NOWHERE)[0][:, None]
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
        return (out, total[rows.long()]) if return_log_marginal else out

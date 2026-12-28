"""
The dfa_exact backend's decoding session (:class:`DFAExactDecoder`): the circuit's queries, each reusing the
per-sample values its previous one left in the buffers wherever the evidence did not change them.

A sum region's inside values depend only on the evidence on its scope, and its top-down (log outside) values only on
the evidence outside it. Every row of a call continues a row of the previous call
(:func:`~pyjuice.constraints.decoder.match_rows`): it observes all that row observed, maybe more. So where no row
newly observes a position of a region's scope, the region's inside values are the ones the previous call left, row by
row. Where no row newly observes a position outside the scope, its top-down values are the previous call's too. The
call holds the ones it needs (``held``, see :mod:`.plans`) and computes none of them. They stay in place when every row
continues the row at its own index. Otherwise they are first moved into the call's rows
(:func:`~..kernels.blocks.move_blocks`: only the lanes live in the previous call are read), and the others are given
up.

They are exact under the call's evidence pruning (:mod:`..kernels.live`). Every slot holds its true value if live and
at most its true value if dead. More evidence leaves fewer slots live, never more, so that stays true: a slot live
before and dead now holds its true value, as the slots of a block kept once do. Every kernel reads such a slot only as
a term of a product that is -inf anyway.

Nothing is reused after a call where a row continues no row of the previous one (a new prompt, a position observed and
then missing again), or after :meth:`~pyjuice.constraints.decoder.Decoder.reset`. Nothing is reused when anything else
used the buffers in between (:attr:`~..state.State.epoch`: another query, inside the session or not), or when the
precision or the storage changed -- a marginal and a conditional by default (fp32 and bf16: a session mixing them reuses
across them under a ``precision`` of its own) -- also under ``storage = "auto"`` (the default), where every call picks
the storage of its own values (see :func:`~.conditional.conditional`): one that picks the other storage than the
previous call's computes the values again.

Compact (``storage = "compact"``, :mod:`..kernels.compact`), a call's values are laid out by its own liveness, which
only the call knows: the values it holds and reads -- every top-down one, the inside ones its launches read
(:func:`~.plans.read_regions`) -- are re-gathered into its rows by the call itself (:func:`~..kernels.compact.regather`,
``carry``), in place or not: every row's values at the pairs of columns still live, which are among the previous ones.
The other inside values stay where the calls that left them laid them out (``parked``, see
:func:`~..kernels.compact.compact_buffers`) until a call reads them, or new evidence on their scope gives them up --
decoding left to right, the call at ``t`` reads the block after ``t`` alone of the suffixes' blocks it holds, so each
is moved once instead of by every call.

Three kinds of circuit have shorter ways, by kernels of their own, for the calls they answer; what the passes left for the next
call then stays as it is. A chain of latents over a sample's slots (the Codpular HMM: :mod:`.chain`) needs no pass at all. Nor does
a plain chain (an HMM: :mod:`.prefix`), whatever is observed and asked for: a call walks along it once, over the variables between what
changed since the last one and what it asks for. Nor do trees and other circuits of products of a few sums (:mod:`.regions`): a call
makes the intervals that what changed, or what it asks for, concerns. The last two have them under a session's gates too.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from numba import njit

from ....decoder import Decoder
from ..kernels.blocks import move_blocks, move_table
from ..kernels.common import pack_aligned
from ..kernels.compact import CompactLayout
from ..kernels.live import Liveness
from . import chain, prefix
from .conditional import check, conditional, host_mask
from .marginal import marginal
from .sample import Strings, by_slots
from . import weighed


@njit(cache = True)
def _scope_masks(new, asked, a, b, kept_inside, kept_top_down, fresh_rows):
    """Per sum region (scope ``[a, b)``), from the rows' newly observed positions ``new`` (bool [B, n]) and the asked
    ones ``asked`` (bool [n]): ``unseen`` (no row newly observes a position of the scope), the kept ``inside`` values
    that hold (kept and unseen) and the kept ``top_down`` ones (kept, nothing new outside the scope), whether the scope
    misses an asked position (``asked_out``) or meets one (``asked_in``), and with ``fresh_rows`` the rows newly
    observing a position of it (``fresh``, bool [R, B]) and the kept inside values that hold for some rows only
    (``partial``)."""
    B, n = new.shape
    R = len(a)
    cum, ask = np.zeros(n + 1, np.int64), np.zeros(n + 1, np.int64)
    for t in range(n):
        seen = False
        for r in range(B):
            seen = seen or new[r, t]
        cum[t + 1] = cum[t] + seen
        ask[t + 1] = ask[t] + asked[t]
    unseen, inside, top_down = np.zeros(R, np.bool_), np.zeros(R, np.bool_), np.zeros(R, np.bool_)
    asked_out, asked_in = np.zeros(R, np.bool_), np.zeros(R, np.bool_)
    for i in range(R):
        on = cum[b[i]] - cum[a[i]]
        unseen[i] = on == 0
        inside[i] = kept_inside[i] and unseen[i]
        top_down[i] = kept_top_down[i] and on == cum[n]
        on_asked = ask[b[i]] - ask[a[i]]
        asked_out[i] = on_asked < ask[n]
        asked_in[i] = on_asked > 0
    fresh = np.zeros((R if fresh_rows else 0, B), np.bool_)
    partial = np.zeros(R if fresh_rows else 0, np.bool_)
    if fresh_rows:
        row = np.zeros(n + 1, np.int64)
        every = np.ones(R, np.bool_)
        for r in range(B):
            for t in range(n):
                row[t + 1] = row[t] + new[r, t]
            for i in range(R):
                fresh[i, r] = row[b[i]] - row[a[i]] > 0
                every[i] = every[i] and fresh[i, r]
        for i in range(R):
            partial[i] = kept_inside[i] and not unseen[i] and not every[i]
    return unseen, inside, top_down, asked_out, asked_in, fresh, partial


def _empty(numel: int, device) -> torch.Tensor:
    """New storage for moved values (see :meth:`~..state.State.replace_storage`): not filled."""
    return torch.empty(numel, device = device)


@dataclass
class _Kept:
    """What the buffers hold after a decoder's call: per sum region, whether ``node_mars`` holds its per-sample inside
    values for the call's rows, and whether ``node_flows`` holds its top-down values. They are valid while the state
    is the same (a weak reference: a backend moved to another device frees its old state), its buffers were not used
    since (``epoch``), and the next call has the same ``precision`` and ``storage`` (the one the call used: "dense"
    or "compact"; a call asking "auto" uses them if it picks it too). ``liveness``: the call's liveness
    (None: every lane), whose live lanes hold their true values in every region valid here; ``compact``: the layout of
    the values when compact (None: dense); ``parked``: compact, the storages of earlier calls still holding inside
    values of the call's rows that it did not read (see :func:`~..kernels.compact.compact_buffers`)."""
    state: weakref.ref
    epoch: int
    precision: str
    storage: str
    B: int
    inside: np.ndarray
    top_down: np.ndarray
    liveness: Optional[Liveness]
    compact: Optional[CompactLayout]
    parked: list = field(default_factory = list)


class DFAExactDecoder(Decoder):
    """
    A :class:`~pyjuice.constraints.decoder.Decoder` over a constrained circuit with the dfa_exact backend
    (:meth:`~..backend.DFAExactBackend.decoder`): a query reuses what the previous one computed where the evidence did
    not change it (see the module docstring). It keeps its own copy of the last call's evidence.

    ``bf16_token_table``: whether the conditionals score the tokens against a bfloat16 copy of the token table
    (:meth:`~..state.State.token_table`) -- half the bytes their scoring reads, at the scores' cost: ~2e-4 nats on
    Codpula's and Ctrl-G's circuits (no best token changed), up to ~3e-3 on small ones. "auto" (the default): under
    ``precision = "tf32"`` or "bf16" (approximate products anyway), not under "fp32"; True / False: always / never. The
    kernels of a session's own questions (:mod:`.prefix`, :mod:`.regions`) need no table, of either kind, where they read
    the parameters themselves (:class:`~.prefix.Tokens`: of few latents, and the first times of a variable with
    distributions of its own); under True they do as said.

    ``memory_budget``: the bytes the inside values the session keeps once -- those of scopes no sample observes,
    computed once and read by every call: decoding left to right, the suffixes after the prefix -- may take
    (:class:`~pyjuice.constraints.inference.dfa_exact.prior_pool.PriorPool`). None: all of them when their total fits the
    free device memory, else :data:`~pyjuice.constraints.inference.dfa_exact.prior_pool.PRIOR_MEMORY_SHARE` of that
    memory. Below their total, the values a call reads are kept and the others evicted and
    computed again when read: left to right, every segment of the suffixes is computed once as decoding enters it
    (about one forward pass more a session) -- the answers the same, bit for bit. A plain chain's values, where they would take more
    than the budget, are not kept by its own kernels: the passes answer.
    """

    remembers = True

    def __init__(self, cc, bf16_token_table = "auto", memory_budget: Optional[int] = None, **options):
        if bf16_token_table not in ("auto", True, False):
            raise ValueError(f"`bf16_token_table` must be 'auto', True or False, got {bf16_token_table!r}.")
        if memory_budget is not None and (isinstance(memory_budget, bool) or not isinstance(memory_budget, int) or
                                          memory_budget <= 0):
            raise ValueError(f"`memory_budget` must be a positive number of bytes, got {memory_budget!r}.")
        super().__init__(cc, **options)
        self._bf16_tokens = bf16_token_table
        self._memory_budget = memory_budget
        self._kept = None                           # what the buffers hold for the next call (`_Kept`)
        self._regions = None                        # see `_region_tables`
        self._layouts = {}                          # batch size -> (sum offsets, sum widths) as int64 arrays
        self._aranges = {}                          # batch size -> its rows' identity parents (see `_identity`)
        self._walk = None                           # a plain chain's prefixes, as far as its queries came (`_along_chain`)
        self._sweep = None                          # ... and what is kept for its other questions
        self._strings = Strings(cc.backend, memory_budget)              # ... and what draws its samples, by these two
        self._weighed = None                                            # ... or, under soft evidence, by its weights
        self._passes = True                         # whether the passes over the layers answered the last call

    def __enter__(self) -> "DFAExactDecoder":
        super().__enter__()
        if isinstance(self._external, chain.Session):
            self._external.begin()
        self.cc.backend.state.bf16_tokens = self._bf16_tokens
        self.cc.backend.state.set_prior_budget(self._memory_budget)
        return self

    def __exit__(self, *exc) -> bool:
        self._forget()
        if isinstance(self._external, chain.Session):
            self._external.close()
        self.cc.backend.state.bf16_tokens = False
        self.cc.backend.state.set_prior_budget(None)
        return super().__exit__(*exc)

    def _forget(self):
        self._kept, self._layouts = None, {}
        if self._external is not None:
            self._external.forget()
        if self._walk:
            self._walk.forget()
        if self._sweep:
            self._sweep.forget()
        self._strings.forget()
        if self._weighed is not None:
            self._weighed.forget()

    def _remember(self, data: torch.Tensor, missing: torch.Tensor):
        if self._passes:                                        # (what kernels of their own answered is no call to continue)
            super()._remember(data, missing)

    def _along_chain(self, data: torch.Tensor, missing: torch.Tensor, targets: Optional[torch.Tensor], precision: str, storage: str, external,
                     candidates: Optional[torch.Tensor] = None, whole: bool = True) -> Optional[tuple]:
        """A query of a plain chain, or of a circuit of few latents, by kernels of its own (:mod:`.prefix`, :mod:`.regions`; ``targets``: None for a marginal; ``whole``: whether the log marginal is wanted), or None: the passes' to answer.
        About the token after every row's prefix, or the prefixes' own probability, where what stands below is kept, or an automaton of so many columns that no sweep takes it
        (:meth:`.prefix.Walk.ask`); about anything else a sweep (:meth:`.prefix.Sweep.answer`)."""
        be, gates = self.cc.backend, None
        if be.by_passes or missing.dim() != 2 or data.shape != missing.shape or candidates is not None and candidates.size(2) == 0:
            return None
        chain = be.prefixes or be.regions
        if chain is None:
            return None
        if external is not None:                                # (gates alone: sweeps under them)
            gates = external.gates
            if gates is None or external.layers or external.batch not in (1, data.size(0)):
                return None
        if targets is not None and (targets.shape != missing.shape or targets.device.type != "cpu"):
            targets = torch.from_numpy(host_mask(targets, *missing.shape, "targets"))
        p = None
        if gates is None and isinstance(chain, prefix.Chain):
            least = 1 if chain.far() is None else 0                     # (of the automata that no sweep takes, the walk's first question too)
            if self._previous is not None or not least:
                p = prefix.length_of(missing.numpy(), None if targets is None else targets.numpy(), candidates, least)
        if p is None and not chain.sweeps(gates):
            return None
        check(be, data, precision, storage)
        out = None
        if p is not None:
            if self._walk is None:
                self._walk = prefix.Walk(be, chain, self._memory_budget)
            out = self._walk.ask(data, p, targets is not None, precision, candidates, whole)
        if out is None and chain.sweeps(gates):
            if self._sweep is None:
                self._sweep = prefix.Sweep(be, chain, self._memory_budget, gates)
            out = self._sweep.answer(data, missing, targets, precision, candidates, whole)
        self._passes = out is None
        return out

    def _chain(self, external, missing: torch.Tensor, targets: Optional[torch.Tensor]) -> tuple:
        """``(session, inputs)`` of a query under ``external``: the session of a circuit and an automaton whose queries are a
        chain's (:mod:`.chain`, which keep what they need of it themselves), if its kernels answer this one (``targets``: None
        for a marginal), or None and the inputs for the passes over the layers."""
        if external is None and self.cc.backend.chain is not None:
            external = self.cc.backend.chain.plain()
        session = external if isinstance(external, chain.Session) else None
        if session is not None and session.chain.wide and \
                not session.serves(missing.numpy(), None if targets is None else host_mask(targets, *missing.shape, "targets")):
            session, external = None, session.general()
        self._passes = session is None
        return session, external

    def _marginal(self, data: torch.Tensor, missing: torch.Tensor, precision: str = "fp32",
                  storage: str = "auto", external = None) -> torch.Tensor:
        be = self.cc.backend
        session, external = self._chain(external, missing, None)
        if session is not None:
            return marginal(be, data, missing, precision, storage = storage, external = session)
        found = self._along_chain(data, missing, None, precision, storage, external)
        if found is not None:
            return found[0][:, None]
        held, keep, compact, carry = self._reuse(data, missing, None, precision, storage, marginal = True,
                                                 external = external)

        def call(held, carry, report):
            return marginal(be, data, missing, precision, held = None if held is None else held[0], report = report,
                            storage = storage, carry = carry, external = external)
        report = {}
        out, keep, compact = self._with_room(call, held, keep, compact, carry, report)
        self._after(data.size(0), precision, storage, keep, report, compact)
        return out

    def _conditional(self, data: torch.Tensor, missing: torch.Tensor, targets: Optional[torch.Tensor],
                     return_log_marginal: bool, candidates: Optional[torch.Tensor], precision: str = "bf16",
                     storage: str = "auto", external = None):
        be = self.cc.backend
        session, external = self._chain(external, missing, missing if targets is None else targets)
        if session is not None:
            return conditional(be, data, missing, targets, precision, return_log_marginal = return_log_marginal,
                               candidates = candidates, storage = storage, external = session)
        found = self._along_chain(data, missing, missing if targets is None else targets, precision, storage, external, candidates, return_log_marginal)
        if found is not None:
            return (found[1], found[0]) if return_log_marginal else found[1]
        held, keep, compact, carry = self._reuse(data, missing, targets, precision, storage, marginal = False,
                                                 external = external)

        def call(held, carry, report):
            return conditional(be, data, missing, targets, precision, return_log_marginal = return_log_marginal,
                               held = None if held is None else dict(inside = held[0], top_down = held[1]),
                               candidates = candidates, report = report, storage = storage, carry = carry,
                               external = external)
        report = {}
        out, keep, compact = self._with_room(call, held, keep, compact, carry, report)
        self._after(data.size(0), precision, storage, keep, report, compact)
        return out

    @staticmethod
    def _with_room(call, held, keep, compact, carry, report):
        """``(call(held, carry, report), keep, compact)``, or with nothing reused when that runs out of device memory:
        re-gathering values holds the old rows beside the new (:func:`~..kernels.compact.regather_into`), twice the
        memory the same call takes from scratch. An out-of-memory error from a call that reuses nothing is the query's."""
        try:
            return call(held, carry, report), keep, compact
        except torch.cuda.OutOfMemoryError:
            if held is None and carry is None:
                raise
        report.clear()                                  # (out of the handler: the old rows are gone with the traceback)
        return call(None, None, report), None, None

    def _sample(self, data: torch.Tensor, missing: torch.Tensor, targets: Optional[torch.Tensor], each: int, mask_id: int,
                precision: str = "bf16", storage: str = "auto", external = None) -> torch.Tensor:
        be = self.cc.backend
        check(be, data, precision, storage)
        gates, wanted = getattr(external, "gates", None), missing if targets is None else missing & targets.cpu()
        session = external if isinstance(external, chain.Session) else be.chain.plain() if external is None and be.chain is not None else None
        if session is not None:
            out = by_slots(session, data, missing, wanted, each, mask_id)
            if out is not None:
                return out
        elif external is None or gates is not None and not external.layers and external.batch in (1, data.size(0)):
            strings = self._strings
            strings.sweep, strings.walk = self._sweep, self._walk
            out = strings.draw(data, missing, wanted, each, mask_id, gates)
            self._sweep, self._walk = strings.sweep, strings.walk
            if out is not None:
                return out
        elif external.layers and gates is None:
            self._weighed = self._weighed or weighed.Strings(be, external, self._strings.budget)
            out = self._weighed.draw(data, missing, wanted, each, mask_id)
            if out is not None:
                return out
        if getattr(external, "free", None) is not None and bool((wanted.sum(dim = 1) > 1).any()):
            raise NotImplementedError("Several positions of a row cannot be drawn together here under a soft evidence's `soft_evidence_value_mask` (beside gates or low-rank tensors, or on a circuit that is no "
                                      "chain under an automaton of many states): one after another, a token drawn where the mask is False would not count for the others.")
        options = {} if external is None else dict(external = external)
        return super()._sample(data, missing, targets, each, mask_id, precision = precision, storage = storage, **options)

    # ---------------------------------------------------------------------------------------------

    def _reuse(self, data: torch.Tensor, missing: torch.Tensor, targets: Optional[torch.Tensor], precision: str,
               storage: str, marginal: bool, external = None):
        """
        ``(held, keep, compact, carry)`` for a call: ``held`` None (nothing reused) or ``(inside, top_down)``, the
        values the call holds (bool per sum region, see :mod:`.plans`), in place or moved there; ``keep`` None or
        ``(inside, top_down)``, those the buffers still hold for the call's rows besides what it computes; compact, the
        layout of the values the buffers hold, while it is the call's rows' (``compact``: None if not), and what the
        call needs to re-gather those it holds into its own (``carry``, see :func:`~.conditional.conditional`). Under
        the session's per-sample ``external`` inputs, a row's values hold for its own inputs: none is reused once rows
        moved, unless every row reads the same (a batch of 1).
        """
        kept, self._kept = self._kept, None         # given up until the call returns (if it raises: for good)
        be = self.cc.backend
        state, B = be.state, data.size(0)
        if kept is None or kept.state() is not state or kept.epoch != state.epoch or kept.precision != precision or \
                storage not in ("auto", kept.storage):                  # (auto: the call says if it uses them)
            return None, None, None, None
        if not marginal:
            asked = (missing if targets is None else targets).cpu().numpy()  # every missing position by default
            asked = asked.any(axis = 0) if asked.ndim == 2 else asked
            if asked.shape != (be.n,):
                return None, None, None, None                           # the query says what is wrong
        parents, new = self._match_rows(data, missing)                  # on the host (see `remembers`)
        if (parents < 0).any():
            return None, None, None, None

        _, bounds, _, _ = self._region_tables(be.program())
        a, b = bounds[:, 0], bounds[:, 1]
        unseen, inside, top_down, asked_out, asked_in, fresh, partial = _scope_masks(   # (nothing new on a scope: its
            new, np.zeros(be.n, dtype = bool) if marginal else asked, a, b, kept.inside, kept.top_down,   # inside values
            kept.compact is not None)                                                    # hold; outside it, top-down)
        parked = [dict(p, inside = p["inside"] & unseen) for p in kept.parked]
        parked = [p for p in parked if p["inside"].any()]
        every = inside.copy()                                           # in the buffers, or parked
        for p in parked:
            every |= p["inside"]
        if marginal:                                                    # every inside value; no top-down one
            held = (every, np.zeros_like(top_down))
        else:                                                           # those of a scope missing a target; meeting one
            held = (every & asked_out, top_down & asked_in)
        identity = B == kept.B and (parents == np.arange(B)).all()
        if not identity and external is not None and external.batch > 1:   # another row's inputs
            return None, None, None, None
        if kept.compact is not None:                                    # compact: the call re-gathers what it reads
            carry = None                                                # (and keeps the rest of what it holds;
                                                                        # `fresh`: per region, the rows it must
                                                                        # compute again, `partial`: some rows' hold)
            if held[0].any() or held[1].any() or partial.any():
                if identity:                                            # every row its own: the same parents
                    rows = self._identity(B, be.device)
                    parked = [dict(p, inside = p["inside"] & held[0]) for p in parked]
                else:
                    rows = torch.from_numpy(parents.astype(np.int64)).to(be.device)
                    parked = [dict(p, inside = p["inside"] & held[0], parents = p["parents"][rows]) for p in parked]
                carry = dict(layout = kept.compact, inside = inside & held[0], regions = held[1], parents = rows,
                             parked = [p for p in parked if p["inside"].any()], partial = partial, fresh = fresh)
            if identity:                                                # (kept: those it has rows for, parked or not)
                return held, (every, top_down), kept.compact, carry
            return held, held, None, carry
        if identity:
            return held, (inside, top_down), None, None                 # in place: all of them stay
        self._move(state, kept.B, B, parents, *held, kept.liveness)
        return held, held, None, None

    def _move(self, state, B_old: int, B: int, parents: np.ndarray, inside: np.ndarray, top_down: np.ndarray,
              liveness: Optional[Liveness]):
        """The ``inside`` and ``top_down`` values of the previous call's rows (``B_old`` of them) moved into this
        call's: row ``b`` gets row ``parents[b]``'s, in new storage laid out for a batch of ``B``, which replaces the
        old (in one pass: the old and the new layout of a storage overlap); only the lanes live under the previous
        call's ``liveness``, -inf at the others."""
        regs = np.concatenate([np.nonzero(inside)[0], np.nonzero(top_down)[0]])
        if regs.size == 0:
            return
        be = self.cc.backend
        _, _, rows, slots = self._region_tables(be.program())
        rows, slots = rows[regs], slots[regs]
        which = np.repeat(np.array([0, 1]), [int(inside.sum()), int(top_down.sum())])
        old_offset, old_width = self._layout(state, B_old)
        new_offset, new_width = self._layout(state, B)
        prog = be.program()
        bounds = np.asarray(prog.sum_ivs, dtype = np.int64).reshape(-1, 2)[prog.reg_iv_np[regs]]
        table = move_table(old_offset[regs], old_width[regs], new_offset[regs], new_width[regs], slots, rows, which,
                           bounds)
        tables, starts = pack_aligned([table.ravel(), parents], np.int64)
        tables = torch.from_numpy(tables).to(be.device)
        size = state.batch_layout(B)["node_size"]
        srcs, dsts = [], []
        for name, any_ in (("node_mars", inside.any()), ("node_flows", top_down.any())):
            if any_:
                dsts.append(_empty(size, be.device))
                srcs.append(state.replace_storage(name, dsts[-1]))
        move_blocks(srcs, dsts, tables[:starts[1]], B, int(rows.max()), int(slots.max()),
                    parents = tables[starts[1]:starts[1] + B], live = None if liveness is None else liveness.live,
                    prog = prog)

    def _after(self, B: int, precision: str, storage: str, keep, report: dict, compact: Optional[CompactLayout]):
        """What the buffers hold after a call: what it kept, and what it computed per sample, in the storage it used
        (``storage`` "auto": the one the call reports, or for a call that returned early the one its held values are
        in, compact if ``compact``). Compact, the values are laid out by the call's own layout if it made one (only
        those it has rows for, held or computed; a marginal's has none for top-down values), else by ``compact``, the
        one they were in before it (None: given up). A call that computed again the values held in the other storage
        keeps none of them."""
        be = self.cc.backend
        R = len(be.sum_regions)
        storage = report.get("storage", storage)
        if storage == "auto":
            storage = "compact" if compact is not None else "dense"
        if storage == "dense":                                          # (the values held before were compact)
            compact = None
        if report.get("dropped"):
            keep = None
        inside, top_down = (np.zeros(R, dtype = bool),) * 2 if keep is None else keep
        inside, top_down = inside.copy(), top_down.copy()
        plan = report.get("plan")
        if plan is not None:
            inside |= plan.sample[be.program().reg_iv_np]
            if plan.top_down is not None:
                top_down |= plan.top_down.sample
        if report.get("inputs_only"):                                   # node_mars's storage given up: none kept
            inside[:] = False
        if report.get("compact") is not None:                           # the call laid out its values
            compact = report["compact"]
            inside &= compact.mars["regions"]                           # (those with rows there)
            top_down &= plan.top_down.per_sample if plan.top_down is not None else False
        elif storage == "compact" and compact is None:
            inside[:] = False
            top_down[:] = False
        parked = report.get("parked", []) if storage == "compact" and compact is not None else []
        self._kept = _Kept(weakref.ref(be.state), be.state.epoch, precision, storage, B, inside, top_down,
                           report.get("liveness"), compact, parked)

    def _region_tables(self, prog):
        """``(prog, bounds, rows, slots)``: every sum region's scope ``[a, b)`` (int64 [R, 2]), rows and slots per
        sample (int64 [R]); read once per Program."""
        if self._regions is None or self._regions[0] is not prog:
            regions = np.asarray(self.cc.backend.sum_regions, dtype = np.int64).reshape(-1, 3)
            bounds = np.asarray([prog.sum_ivs[k] for k in prog.reg_iv_host], dtype = np.int64).reshape(-1, 2)
            self._regions = (prog, bounds, regions[:, 1] - regions[:, 0], regions[:, 2])
        return self._regions

    def _identity(self, B: int, dev) -> torch.Tensor:
        """int64 ``0 .. B - 1`` on ``dev``: every row's parent when each continues its own (kept per batch size; read
        only)."""
        out = self._aranges.get(B)
        if out is None or out.device != dev:
            out = self._aranges[B] = torch.arange(B, dtype = torch.int64, device = dev)
        return out

    def _layout(self, state, B: int):
        """Every sum region's offset and row width (floats) in the buffers of a batch of ``B`` (int64 arrays)."""
        if B not in self._layouts:
            lay = state.batch_layout(B)
            self._layouts[B] = (np.asarray(lay["sum_offsets"], dtype = np.int64),
                                np.asarray(lay["sum_widths"], dtype = np.int64))
        return self._layouts[B]

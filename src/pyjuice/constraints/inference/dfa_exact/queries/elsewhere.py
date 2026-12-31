"""
The rows of a decoder's session that go on from a text before the circuit's variables (its ``history``): the automaton stands
at another state than its first when it comes to them (:class:`Elsewhere`).

By state a circuit of its own: the same PC under the strings that the automaton accepts from there on, and a session on it
(:class:`~.decoder.DFAExactDecoder`), which is given what the rows at that state are about. So for any circuit and automaton, by
whatever answers the questions of a session without a history -- at the price of the automaton's layout, some tenths of a
millisecond, for a state that is new (some ms under tens of thousands of states). The last :data:`KEPT` states' circuits stay
with the backend, for the sessions to come.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Optional

import numpy as np
import torch

from ..compiled.layout import build_layout

#: How many states' circuits a backend keeps; of an automaton of so many states, whose tables are large, a few
KEPT, LARGE, A_FEW = 16, 1 << 17, 4


def circuit_at(cc, state: int):
    """The constrained circuit ``cc`` under what its automaton accepts from ``state`` on."""
    from ....constrained_circuit import ConstrainedCircuit
    from ..backend import DFAExactBackend
    be = cc.backend
    kept = be.__dict__.setdefault("elsewhere", OrderedDict())
    if state in kept:
        kept.move_to_end(state)
        return kept[state]
    automaton = be.automaton._from(state)
    backend = DFAExactBackend(be.pc, be.constraint, be.structure, automaton, build_layout(automaton, be.n, device = be.device), translation = be.translation)
    kept[state] = ConstrainedCircuit(cc.pc, cc.constraint, cc.structure, backend, compile_time_s = 0.0)
    while len(kept) > (KEPT if be.automaton.num_states < LARGE else A_FEW):
        kept.popitem(last = False)
    return kept[state]


class Elsewhere:
    """What answers a decoder's questions after its ``history`` (``decoder``: that one): the sessions open at the states its rows are at now."""

    def __init__(self, decoder):
        self.decoder, self.open = decoder, {}                           # (state -> its session, the rows it was given inputs for, and the decoder's inputs then)

    def ask(self, query: str, data: torch.Tensor, missing: torch.Tensor, args: tuple, options: dict):
        """A query of the decoder's (the name of its method, its evidence and what it takes besides), of rows after the texts of the decoder's history."""
        states, B = self.decoder._history.states, data.size(0)
        states = states if states.size == B else np.broadcast_to(states, B)
        groups = [(int(q), np.nonzero(states == q)[0]) for q in np.unique(states)]
        for q in set(self.open) - {q for q, _ in groups}:               # (a text has gone on: its last state's values go)
            self._close(q)
        options = {k: v for k, v in options.items() if k != "external"}
        free = getattr(self.decoder._external, "free", None)
        if free is not None:                                            # (a session marks these itself)
            missing = missing & ~free.to(missing.device)
        ask = getattr(self, query)
        if len(groups) == 1:
            return ask(self._session(*groups[0], B), data, missing, None, *args, **options)
        parts = [ask(self._session(q, rows, B), data, missing, torch.from_numpy(rows), *args, **options) for q, rows in groups]
        return self._together(query, [rows for _, rows in groups], parts, missing if free is None else missing | free.to(missing.device), args)

    def close(self):
        for q in list(self.open):
            self._close(q)

    def reset(self):
        """What the sessions made goes: the parameters may have changed."""
        self.close()

    # ---------------------------------------------------------------------------------------------

    def _close(self, state: int):
        """The session at ``state`` is over, and what it made goes with it: over a long text nothing piles up in the scope around, the decoder's (which would hold it until it closes)."""
        session = self.open.pop(state)[0]
        session.__exit__(None, None, None)
        be = session.cc.backend
        if be.held is not None:
            be.held._release_fast_inference_params()
        be.state.__init__(be)                                           # (the same object, as new: the scope has it on its list)

    def _session(self, state: int, rows: np.ndarray, B: int):
        """The open session at ``state``, given the per-sample inputs of ``rows`` (of ``B``)."""
        outer = self.decoder
        if state not in self.open:
            session = circuit_at(outer.cc, state).decoder(bf16_token_table = outer._bf16_tokens, memory_budget = outer._memory_budget, **outer._fast_inference)
            self.open[state] = [session.__enter__(), None, None]
        kept = self.open[state]
        mine = tuple(rows.tolist()) if outer._external is not None and outer._external.batch > 1 else ()                             # (inputs of one sample: every row's)
        if kept[1] != mine or kept[2] is not outer._inputs:
            outer._refuse_written(outer._seen)                          # (the caller's tensors, read where they are)
            some = len(mine) not in (0, B)
            inputs = {k: _rows_of(v, torch.from_numpy(rows)) for k, v in outer._inputs.items()} if some else dict(outer._inputs)
            if inputs or kept[0]._external is not None:
                kept[0]._change_inputs(kept[0].cc.backend.external_inputs(inputs) if inputs else None)
            kept[0]._inputs, kept[0]._seen = inputs, {} if some else outer._seen
            kept[1:] = mine, outer._inputs
        return kept[0]

    # The queries of some rows (None: all), by a session of theirs
    def _marginal(self, session, data, missing, rows, **options):
        return session.marginal(*_some(rows, data, missing), **options)

    def _conditional(self, session, data, missing, rows, targets, return_log_marginal, candidates, **options):
        if rows is not None:
            targets = targets[rows] if targets is not None and targets.dim() == 2 else targets
            candidates = None if candidates is None else candidates[rows.to(candidates.device)]
        return session.conditional(*_some(rows, data, missing), targets, return_log_marginal, candidates = candidates, **options)

    def _sample(self, session, data, missing, rows, targets, each, mask_id, **options):
        targets = targets[rows] if rows is not None and targets is not None and targets.dim() == 2 else targets
        out = session.sample(*_some(rows, data, missing), targets, num_samples = each, mask_id = mask_id, **options)
        return out.view(-1, data.size(1))

    def _together(self, query: str, groups: list, parts: list, missing: torch.Tensor, args: tuple):
        """The answers of ``groups`` of rows as one, in the rows' order."""
        B = missing.size(0)
        if query == "_marginal":
            each = np.ones(B, dtype = np.int64)
        elif query == "_sample":
            each = np.full(B, args[1], dtype = np.int64)
        else:
            targets = missing if args[0] is None else args[0].cpu().expand(missing.shape)
            each = targets.sum(dim = 1).cpu().numpy()
        first = np.append(0, np.cumsum(each))
        where = np.concatenate([np.arange(first[b], first[b + 1]) for rows in groups for b in rows] or [np.zeros(0, dtype = np.int64)])

        def one(some):
            out = torch.cat(some)
            to = torch.empty_like(out)
            to[torch.from_numpy(where).to(out.device)] = out
            return to
        return tuple(one(some) for some in zip(*parts)) if isinstance(parts[0], tuple) else one(parts)


def _some(rows: Optional[torch.Tensor], *of) -> tuple:
    return of if rows is None else tuple(t[rows.to(t.device)] for t in of)


def _rows_of(value, rows: torch.Tensor):
    """The samples ``rows`` of a per-sample input: of each of its tensors (one of a single row is every sample's)."""
    if isinstance(value, dict):
        return {k: _rows_of(v, rows) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(_rows_of(v, rows) for v in value)
    return value if not torch.is_tensor(value) or value.dim() == 0 or value.size(0) == 1 else value.index_select(0, rows.to(value.device))

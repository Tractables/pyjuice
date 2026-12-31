"""
A question by kernels of its own, where there are some for the circuit and the automaton (:class:`Answers`): those of a plain chain (an HMM: :mod:`.prefix`), or of any other circuit of products of a few sums (:mod:`.regions`).
A decoder's session keeps what they made for the questions to come (:class:`~.decoder.DFAExactDecoder`); a call of its own has them for itself (:func:`alone`). What they do not take is the passes'.

Much of what they make follows from the parameters alone: what tokens weigh by the automaton's class sets, and the values with nothing observed, most of a session's first question. Inside a :func:`pyjuice.fast_inference` scope
these stay from one session to the next, and from call to call, until it closes (:class:`Held`).
"""

from __future__ import annotations

from typing import Optional

import torch

from pyjuice.utils.fast_inference import param_copies_allowed, register_layer

from . import prefix, weighed
from .conditional import check, host_mask


class Answers:
    """What answers the questions about a ``backend``'s circuit by kernels of their own, a session's or one call's: ``walk``, along prefixes, and ``sweep``, any (each made when first asked for; ``budget``: the bytes that
    what they keep may take, or None; ``masses``: the :class:`~.prefix.Masses` that they read, a scope's, or None: theirs alone; ``once``: whether they are asked one thing alone)."""

    def __init__(self, backend, budget: Optional[int] = None, masses: Optional[dict] = None, once: bool = False):
        self.backend, self.budget, self.once, self.walk, self.sweep = backend, budget, once, None, None
        self.masses, self.scope, self.weights = {} if masses is None else masses, masses is not None, None                          # (weights: `under`)
        self.begins = None                                              # the automaton's state that each row's strings begin at, or one for all, under a layout that has them begin anywhere

    def forget(self):
        """Drop what was made with the parameters as they were."""
        for kept in (self.walk, self.sweep):
            if kept is not None:
                kept.forget()
        if self.weights is not None:                                    # (a session's soft evidence, by the parameters as they were)
            self.weights = self.sweep = None
        if not self.scope:
            self.masses.clear()

    def others(self):
        """The session's inputs are others from here on: what was made under the ones before goes; what the parameters alone say of the tokens stays."""
        self.walk = self.sweep = self.weights = None

    def rest(self):
        """A session is over whose scope is not: the samples' values go."""
        if self.sweep is not None:
            self.sweep.rest()

    def of(self, data: torch.Tensor, missing: torch.Tensor, targets: Optional[torch.Tensor], precision: str, storage: str, external = None, candidates: Optional[torch.Tensor] = None, whole: bool = True,
           first: bool = False) -> Optional[tuple]:
        """
        ``(log p(evidence, constraint) by row, the logs of what is asked for, a row a target)`` (``data``, ``missing``: on the host; ``targets``: None for a marginal; ``whole``: whether the first is wanted; ``external``: a
        session's inputs), or None: the passes' to answer. Of the token after every row's prefix, or the prefixes' own probability, where what stands below is kept, or under an automaton of so many columns that no sweep
        takes it, by :meth:`.prefix.Walk.ask` (``first``: nothing was asked before, so nothing is kept); of anything else by a sweep (:meth:`.prefix.Sweep.answer`).
        """
        be = self.backend
        if be.by_passes or missing.dim() != 2 or data.shape != missing.shape or candidates is not None and candidates.size(2) == 0:
            return None
        chain = be.prefixes or be.regions
        if chain is None:
            return None
        if targets is not None and (targets.shape != missing.shape or targets.device.type != "cpu"):
            targets = torch.from_numpy(host_mask(targets, *missing.shape, "targets"))
        found = self.under(external, chain, data.size(0))
        if found is None:
            return None
        (gates, weights), p = found, None
        under = gates if gates is not None else weights
        if under is None and isinstance(chain, prefix.Chain):
            least = 1 if chain.far() is None else 0                     # (of the automata that no sweep takes, the walk's first question too)
            if (not first or not least) and self.begins is None:
                p = prefix.length_of(missing.numpy(), None if targets is None else targets.numpy(), candidates, least)
        if p is None and not chain.sweeps(under):
            return None
        check(be, data, precision, storage)
        out = None
        try:
            if p is not None:
                if self.walk is None:
                    self.walk = prefix.Walk(be, chain, self.budget, self.masses)
                out = self.walk.ask(data, p, targets is not None, precision, candidates, whole)
            if out is None and chain.sweeps(under):
                out = self.sweeper(chain, gates, weights).answer(data, missing, targets, precision, candidates, whole)
        except BaseException as failed:
            out = self.failed(failed)
        return out

    def under(self, external, chain, rows: int, draws: bool = False) -> Optional[tuple]:
        """``(gates, weights)``, a session's inputs (``external``, or None) as the sweeps of ``chain`` take them -- its gates; of a plain chain the :class:`~.weighed.Weights` of its tokens, soft evidence, beside gates or none; None
        each: not given -- for a question about so many ``rows``, or strings (``draws``); None: not for these kernels."""
        if external is None:
            return None, None
        if external.batch not in (1, rows) or external.gates is None and not external.layers:
            return None
        if not external.layers:
            return external.gates, None
        if self.weights is None:                                        # (made at the session's first question)
            self.weights, room = (None,), prefix.SHARE * prefix.memory_of(self.backend.device.index if self.backend.device.index is not None else torch.cuda.current_device())
            if isinstance(chain, prefix.Chain) and chain.gated() is not None:
                try:
                    self.weights = weighed.Weights(self.backend, external, chain, chain.lists(external), room if self.budget is None else min(room, self.budget), by_all = True),
                except torch.cuda.OutOfMemoryError:
                    pass
        of = self.weights[0]
        return None if of is None or not (of.given if draws else of.asked) else (external.gates, of)

    def sweeper(self, chain, gates = None, weights = None) -> prefix.Sweep:
        """:attr:`sweep`, under a session's ``gates`` and ``weights``."""
        if self.sweep is None:
            self.sweep = prefix.Sweep(self.backend, chain, self.budget, gates, self.masses, weights)
            self.sweep.sweep.once = self.once
        if self.begins is not None:
            self.sweep.sweep.begin_at(self.backend.layout.first_columns[self.begins, 0].tolist())
        return self.sweep

    def failed(self, how: BaseException):
        """A question ended in the middle of what it was making, which nothing tells from what is there: the next one begins anew. Where it had no room (None) the passes, or another way, may have enough."""
        self.forget()
        if not isinstance(how, torch.cuda.OutOfMemoryError):
            raise how


class Held:
    """What an open :func:`pyjuice.fast_inference` scope keeps of what was made from a ``backend``'s parameters, which do not change inside it: ``answers``, those of the sessions that have no inputs and no memory budget of their
    own, one at a time, and of the calls between them; ``masses``, what these and all others read of the tokens."""

    def __init__(self, backend):
        self.backend, self.masses, self.busy = backend, {}, False       # (busy: whether a session has the answers)
        self.answers = Answers(backend, None, self.masses)

    def _release_fast_inference_params(self, poison: bool = False):
        """The scope is over: the parameters may change from here on (``poison``: as for its layers' copies). Safe to call again: a
        scope has it on its list until it closes, but not the backend, which may be gone before (:mod:`.elsewhere`)."""
        if self.backend is None:
            return
        if poison:
            for masses in self.masses.values():
                masses.table.fill_(float("nan"))
        self.answers.forget()
        self.masses.clear()
        if self.backend.held is self:
            self.backend.held = None
        self.backend = self.answers = None


def held(backend) -> Optional[Held]:
    """The :class:`Held` of the scope that is open (made at the first question in it), or None: there is none, or one without copies of parameters."""
    if not param_copies_allowed():
        return None
    if backend.held is None:
        backend.held = Held(backend)
        register_layer(backend.held)
    return backend.held


def for_call(backend) -> Answers:
    """What answers a call outside of a session: made for it, or the open scope's."""
    scope = held(backend)
    return Answers(backend, once = True) if scope is None else Answers(backend, None, scope.masses, once = True) if scope.busy else scope.answers


def alone(backend, data: torch.Tensor, missing: Optional[torch.Tensor], targets: Optional[torch.Tensor], precision: str, storage: str, candidates: Optional[torch.Tensor] = None, whole: bool = True) -> Optional[tuple]:
    """:meth:`Answers.of` a call outside of a session, all made for it and let go of after it, but for what an open scope keeps (:class:`Held`); None: the passes' to answer. A ``storage`` that is named is one of theirs, and so
    is a call about very many samples (:data:`.prefix.ONCE`, :data:`.regions.ONCE`)."""
    if storage != "auto" or data.dim() != 2 or data.size(1) != backend.n or data.size(0) == 0 or backend.device.type != "cuda":
        return None
    B, n = data.shape
    chain = None if backend.by_passes else backend.prefixes or backend.regions
    if chain is None or not chain.once(B):
        return None
    if missing is None or missing.dim() != 2:
        missing = torch.from_numpy(host_mask(missing, B, n))
    return for_call(backend).of(data.cpu(), missing.cpu(), targets, precision, storage, None, candidates, whole, first = True)

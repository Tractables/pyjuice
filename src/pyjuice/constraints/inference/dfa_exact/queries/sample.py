"""
Strings from ``p(x | e, C)`` (:func:`sample`; a decoder's session: :meth:`~.decoder.DFAExactDecoder._sample`).

They are drawn by kernels of their own, all of a call in two or three launches, once what the session's conditionals read too is there, and kept. Of a plain chain (an HMM: :mod:`.prefix`) a sample goes from
latent to latent (``kernels/c/draws_chain.cuh``), of any other circuit from the root to the inputs (:mod:`.regions`, ``kernels/c/draws_net.cuh``), under a session's gates of a chain as well; of every sum on its way
it reads the parameters of one node, whatever their number. Then the tokens (``kernels/c/draws.cuh``). A chain of low-rank sums over slots, the Codpular HMM's, is drawn under its samples' own parameters by its
session (:mod:`.chain`, ``kernels/c/draws_slots.cuh``). Under a session's soft evidence every row is a circuit of its own, drawn by the same (:mod:`.weighed`). Where no such kernels serve -- other
external tensors, soft evidence beside gates or of too many rows; trees under automata of more than 256 columns; under the largest automata (over slots: of more than 64 columns) something observed behind the
first missing variable -- a variable after the other is drawn from its conditional (:func:`~pyjuice.constraints.draws.in_turn`).
"""

from __future__ import annotations

import random
from typing import Optional

import torch

from ....draws import as_given
from . import prefix
from .answers import Answers, for_call


class Strings:
    """What draws a circuit's strings by kernels of their own, for a session or one call: what answers their questions (``answers``: an :class:`~.answers.Answers`), its sweep, or of more columns than sweeps take its walk;
    ``net``: a sweep over a gated chain as a circuit (made when first asked for)."""

    def __init__(self, answers: Answers):
        self.answers, self.net = answers, None

    def forget(self):
        """Drop what was made with the parameters as they were (``answers``: a session's own to drop)."""
        if self.net is not None:
            self.net.forget()

    def draw(self, data: torch.Tensor, missing: torch.Tensor, wanted: torch.Tensor, each: int, mask_id: int, gates = None) -> Optional[torch.Tensor]:
        """Int64 [B * each, n]: ``each`` strings of a row after another's (``data``, ``missing``, ``wanted``: [B, n], on the host; wanted: some of the missing ones; ``gates``: None, or the session's, of one
        row or of all), or None: another way has to."""
        answers = self.answers
        be, budget = answers.backend, answers.budget
        if not each or not wanted.any():
            return as_given(data, missing, each, mask_id)               # (nothing is to be drawn)
        chain = None if be.by_passes else be.prefixes or be.regions if gates is None else be.nets
        if chain is None:
            return None
        key, data = random.getrandbits(64), data.long().contiguous()
        missing, wanted = missing.contiguous(), wanted.contiguous()
        try:
            if chain.sweeps(gates):
                of, at = (answers, "sweep") if gates is None or be.prefixes is None else (self, "net")                      # (a gated chain's own sweeps draw no strings)
                if getattr(of, at) is None:
                    setattr(of, at, prefix.Sweep(be, chain, budget, gates, answers.masses))
                return getattr(of, at).draw(data, missing, wanted, each, key, mask_id)
            if not isinstance(chain, prefix.Chain) or chain.far() is None:
                return None
            answers.walk = answers.walk or prefix.Walk(be, chain, budget, answers.masses)
            return answers.walk.draw(data, missing, wanted, each, key, mask_id)
        except BaseException as failed:
            self.forget()
            return answers.failed(failed)


def by_slots(session, data: torch.Tensor, missing: torch.Tensor, wanted: torch.Tensor, each: int, mask_id: int) -> Optional[torch.Tensor]:
    """As :meth:`Strings.draw`, from a chain of low-rank sums over slots (``session``: a :class:`~.chain.Session`)."""
    if not each or not wanted.any():
        return as_given(data, missing, each, mask_id)
    miss = missing.numpy()
    if session.batch not in (1, data.size(0)) or not session.serves(miss):
        return None
    return session.draw(data, miss, wanted.numpy(), each, random.getrandbits(64), mask_id)


def sample(backend, data: torch.Tensor, missing: torch.Tensor, wanted: torch.Tensor, each: int, mask_id: int, precision: str, storage: str) -> Optional[torch.Tensor]:
    """Int64 [B * each, n], as :meth:`~..backend.DFAExactBackend.sample`, by kernels of their own, all made for this call; None: another way has to."""
    from .conditional import check
    check(backend, data, precision, storage)
    data, missing, wanted = data.cpu(), missing.cpu(), wanted.cpu()
    return Strings(for_call(backend)).draw(data, missing, wanted, each, mask_id) if backend.chain is None else by_slots(backend.chain.plain(), data, missing, wanted, each, mask_id)

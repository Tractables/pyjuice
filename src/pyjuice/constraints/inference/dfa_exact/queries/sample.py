"""
Strings from ``p(x | e, C)`` (:func:`sample`; a decoder's session: :meth:`~.decoder.DFAExactDecoder._sample`).

A plain chain's (an HMM: :mod:`.prefix`) are drawn by kernels of their own, all of a call in two launches (``kernels/c/draws.cuh``): once what stands below the latents is there -- which a session's
conditionals read too, and keep -- a sample goes from latent to latent, of whose parameters it reads one row, whatever their number. Of the other circuits, and where those kernels do not serve (gates or
soft evidence of a session; under an automaton of more columns than sweeps take, something observed behind the first missing variable), a variable after the other is drawn from its conditional
(:func:`~pyjuice.constraints.draws.in_turn`).
"""

from __future__ import annotations

import random
from typing import Optional

import torch

from ....draws import as_given
from . import prefix


class Strings:
    """What draws a circuit's strings by kernels of their own, for a session or one call: a :class:`~.prefix.Sweep`, or of more columns than sweeps take a :class:`~.prefix.Walk` (either made when first asked
    for; ``budget``: the bytes that what it keeps may take, or None)."""

    def __init__(self, backend, budget: Optional[int] = None):
        self.backend, self.budget, self.sweep, self.walk = backend, budget, None, None

    def draw(self, data: torch.Tensor, missing: torch.Tensor, wanted: torch.Tensor, each: int, mask_id: int) -> Optional[torch.Tensor]:
        """Int64 [B * each, n]: ``each`` strings of a row after another's (``data``, ``missing``, ``wanted``: [B, n], on the host; wanted: some of the missing ones), or None: another way has to."""
        be = self.backend
        if not each or not wanted.any():
            return as_given(data, missing, each, mask_id)               # (nothing is to be drawn)
        chain = None if be.by_passes else be.prefixes
        if chain is None:
            return None
        key, data = random.getrandbits(64), data.long().contiguous()
        missing, wanted = missing.contiguous(), wanted.contiguous()
        if chain.sweeps():
            self.sweep = self.sweep or prefix.Sweep(be, chain, self.budget)
            return self.sweep.draw(data, missing, wanted, each, key, mask_id)
        if chain.far() is None:
            return None
        self.walk = self.walk or prefix.Walk(be, chain, self.budget)
        return self.walk.draw(data, missing, wanted, each, key, mask_id)


def sample(backend, data: torch.Tensor, missing: torch.Tensor, wanted: torch.Tensor, each: int, mask_id: int, precision: str, storage: str) -> Optional[torch.Tensor]:
    """Int64 [B * each, n], as :meth:`~..backend.DFAExactBackend.sample`, by kernels of their own, all made for this call; None: another way has to."""
    from .conditional import check
    check(backend, data, precision, storage)
    return Strings(backend).draw(data.cpu(), missing.cpu(), wanted.cpu(), each, mask_id)

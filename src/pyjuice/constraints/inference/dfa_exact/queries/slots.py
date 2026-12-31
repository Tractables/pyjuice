"""
The questions that the kernels of a chain over slots (:mod:`.chain`, a Codpular HMM) leave, under an automaton of more columns than one block of the device takes: whatever is observed, or asked for, behind a missing token.
They are the sweeps' that answer them for other chains (:mod:`.prefix`), under gates and weights of a session's own (``kernels/c/slots.cuh``).

To these the chain is one of as many levels as variables, each a sum of :data:`~.chain.SMALL` latents (:class:`Circuit`), whose parameters are all 1: what they weigh is the session's to say (:class:`Questions`), which the chain's
own kernels have made of its tensors -- every sum's weights, a gate a pair of latents, and what a sample's slots weigh, for the automaton's sets of classes in place of the tokens' parameters. So its first such question makes
these, and the values of the whole chain; the next ones, as everywhere, what changed since.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from ..kernels.c import get_prefix_module
from . import automaton, prefix, wide
from .chain import SMALL

#: The questions are the sweeps' where they can be; off: the passes over the layers answer them
ENABLED = True
#: The most columns of an automaton whose sweeps a few CTAs make (``COLUMNS`` of ``kernels/c/sweep.cuh``)
COLUMNS = 256
_NONE = torch.Tensor()


class Circuit(prefix.Chain):
    """
    A chain over slots and its automaton as the sweeps read them (:meth:`of`: kept with the chain, for all of its sessions).

    :ivar ones: the parameters of every sum
    :ivar lists: the automaton's lists of classes, of sets and signs, as the chain's own kernels are told them
    :ivar slots: how many slots these kernels have a variable; ``stride``: how many floats what a level's nodes come less takes
    """

    @staticmethod
    def of(chain) -> Optional["Circuit"]:
        """A :class:`~.chain.Chain`'s, or None where these kernels have no room for its automaton, or cannot read its circuit."""
        if chain.others is None:
            backend = chain.backend
            moves = automaton.live_moves(backend.layout) if ENABLED and prefix.ENABLED and automaton.most_columns(backend.layout) <= wide.COLUMNS else None
            made = None if moves is None else Circuit(backend, chain, moves)
            chain.others = (None if made is None or made.lists is None else made,)
        return chain.others[0]

    def __init__(self, backend, chain, moves: tuple):
        n, dev = backend.n, backend.device
        first, begins = torch.zeros((1, 1), dtype = torch.int32, device = dev), torch.zeros(SMALL, dtype = torch.int64, device = dev)
        self.n, self._device, self._even, self.ones = n, dev, True, torch.ones(SMALL * SMALL, device = dev)
        self._levels = [(first, begins, SMALL if t else 1, SMALL, SMALL if t else 1, SMALL, 0, -1, 0, 0, 1) for t in range(n)]
        self.gates = [(0, t * SMALL * SMALL, SMALL, 1, 1) for t in range(n)]                                             # (a gate a pair of latents)
        self._automaton, self._rest = (backend.layout, backend.token_classes, moves), prefix.automaton_of(backend, moves)
        self._few = self._many = self._gated = self.lists = None
        if self.gated() is None:
            return
        kind = self._gated[1]
        sets, told = backend.token_classes.class_sets.get(kind), self._few[0][4:6] if kind == "few" else self._many[0][7:9]
        ptr, classes = told if sets is None else (torch.from_numpy(np.ascontiguousarray(a, dtype = np.int32)) for a in sets.steps[2:])
        self.lists, self.slots = chain.kernels.lists(ptr, classes), -(-chain.translation.num_values // 64) * 64
        self.stride = SMALL + get_prefix_module(gated = True, wide = kind == "wide").NORMS                                # (a level's share of the nodes' norms)

    def _by_a_few(self, under = None) -> bool:
        return automaton.most_columns(self._automaton[0]) <= COLUMNS

    def session(self, under = None):
        kernels, table = self.gated()
        return table.session(kernels) if self._gated[1] == "wide" else kernels.sweep(table)

    def large(self, under = None) -> int:
        return prefix.WIDE_LARGE if self._gated[1] == "wide" else prefix.GATED_LARGE


class Questions:
    """A session's (:class:`~.chain.Session`) questions by the sweeps, and what these keep of the last one."""

    def __init__(self, session, circuit: Circuit):
        self.session, self.circuit, self.sweep, self.told = session, circuit, circuit.session(), False
        index = circuit._device.index
        self.room = circuit.share() * prefix.memory_of(torch.cuda.current_device() if index is None else index)

    def forget(self):
        """Drop what was made with the parameters as they were."""
        self.sweep.forget()
        self.told = False

    def _tell(self) -> bool:
        """The kernels have the session's weights from here on; False: there is no room for them."""
        circuit, session = self.circuit, self.session
        if 4 * SMALL * circuit.n * session.batch * (circuit.lists.count + SMALL) > self.room:
            return False
        made = session.made.for_sweeps(session.chain.translation.source.params, circuit.lists, circuit.stride)
        self.sweep.bind(circuit.ones, [circuit.ones], circuit.ones, [_NONE], [0] * circuit.n, circuit.large(), float("inf"), self.room)
        self.sweep.by_slots(made[:3], made[3], [_NONE if a is None else a for a in made[4:]], circuit.slots)          # (None: the slots are the tokens)
        self.told = True
        return True

    def answer(self, data: torch.Tensor, miss: np.ndarray, targets: Optional[np.ndarray], candidates: Optional[torch.Tensor], begins: Optional[list], whole: bool) -> Optional[tuple]:
        """
        ``(log p(evidence, constraint) of every sample, or of every target's, the natural logs of the tokens at every target)`` (``data`` int64 [batch, variables], ``miss``, ``targets`` bool: on the host; ``targets``: None for
        a marginal, no logs then; ``begins``: the column of the first boundary that each row's strings begin at, or one for all, or None; ``whole``: whether the first is wanted), or None: too large a question.
        """
        try:
            if not self.told and not self._tell():
                return None
            if begins is not None:
                self.sweep.begin_at(begins)
            out = self.sweep.answer(data, torch.from_numpy(miss), _NONE if targets is None else torch.from_numpy(targets), [_NONE], _NONE if candidates is None else candidates, whole)
        except BaseException as failed:                                 # (what it was making is not told from what is there: the next one begins anew)
            self.forget()
            if not isinstance(failed, torch.cuda.OutOfMemoryError):
                raise
            return None
        return None if out is None else out[:2]

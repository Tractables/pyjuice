"""
Strings under a session's soft evidence (:class:`Strings`): the weights that every token has of a sample's own at a variable, by which it is ``q(v) = p(v) w(v) / Z`` under every latent.

A row of a question -- its weights and what it observes -- is a circuit of its own with nothing observed: all that is new of it are the masses of the automaton's sets of classes, a variable's its own, an
observed one's of its token alone (``kernels/c/weighed.cuh``, from the classes' masses that the passes make under weights too: :meth:`~..state.State.masses`). By these the kernels draw from it that draw
from every other circuit (:mod:`.sample`), a row after another, and in the end a token of every class as it weighs.
"""

from __future__ import annotations

import random
from collections import OrderedDict
from typing import Optional

import numpy as np
import torch

from ....draws import as_given
from . import prefix

#: Rows are drawn from one after another, each circuit made in some ROW ms and LATENT more a latent; one variable after another they take some TURN, all at once: of a string each, what is less. (RTX PRO 6000, 32 variables, 151,936
#: tokens: even at 16 rows of 1,024 latents, and about 80 of 64.) Not under a value mask: a position that it leaves free stays free, whatever is drawn there
ROW, LATENT, TURN = 0.25, 1.5e-3, 28.0
#: The most numbers that the kernels add up for a row's sets of classes (of every list its classes, under every latent of every variable)
LARGE = 1 << 32
_NONE = torch.Tensor()


class Weights:
    """
    What the kernels are told of a session's weights (``external``: its :class:`~..state.ExternalInputs`), for the circuit and the automaton as they have them (``chain``: a :class:`~.prefix.Chain` or
    :class:`~.regions.Circuit`; ``kind``: which of the automaton's lists of classes, see :func:`~..kernels.score.short_lists`; ``room``: the bytes that a row's masses may take).

    :ivar given: whether they can be told it
    """

    def __init__(self, backend, external, chain, kind: str, room: float):
        classes, score, n, dev = backend.token_classes, chain.score, backend.n, backend.device
        masses, sets = backend.state.masses(external, alone = len(external.layers) == len(backend.pc.input_layer_group)), classes.class_sets.get(kind)
        self.backend, self.masses, self.batch = backend, masses, masses.batch
        self.given = sets is not None and masses.tables is None and masses.token_logw is not None
        if not self.given:
            return
        nodes = [np.asarray(score.nodes[score.group_of[t]][t]) for t in range(n)]
        ptr, slots = sets.steps[2:]
        latents = sum(a.size for a in nodes)
        self.given = int(slots.size) * latents <= LARGE and 4 * int(ptr.size) * latents <= room
        self.tokens, self.order, self.classes = sets.tokens, np.argsort(sets.tokens), classes
        # every latent's row of the masses, a variable's after another's, and how far on the next sample's is
        self.sizes, at = [a.size for a in nodes], torch.from_numpy(np.concatenate(nodes)).to(dev)
        self.rows, self.stride = masses.row[at].long(), None if masses.stride is None else masses.stride[at].long()
        self.weights = masses.token_row_host[[a[0] for a in nodes]]     # (a variable's row of the weights, -1: none)
        masked = {v for si in masses.sample.values() if (si.data or {}).get("value_mask") for v in si.variables.tolist()}
        self.over = [t not in masked for t in range(n)]                 # (an observed token's value: under a value mask not over Z)
        self.logw = masses.token_logw.view(-1, masses.token_width).contiguous()
        self.ids = None if masses.token_ids is None else masses.token_ids.view(-1, masses.token_width).contiguous()
        self.lists = [torch.from_numpy(np.ascontiguousarray(a, dtype = np.int32)).to(dev) for a in (ptr, slots, sets.tokens)]
        self.lists += [sets.of_tiles, torch.from_numpy(np.stack([sets.tile, sets.tiles], 1).astype(np.int32)).to(dev), classes.stored_class]
        every = torch.arange(self.logw.size(0), device = dev)[:, None].expand(-1, sets.tokens.size)
        self.alone = self._of(every, self.lists[2].long()[None].expand_as(every)).contiguous() if sets.tokens.size else _NONE

    def _of(self, row: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        """``log w`` of tokens [.., k] under the rows [.., k] of the weights (-inf: it has none)."""
        width = self.logw.size(1)
        if self.ids is None:
            return torch.where(token < width, self.logw[row, token.clamp(max = width - 1)], -float("inf"))
        at = torch.searchsorted(self.ids[row[:, 0]], token.to(self.ids.dtype).contiguous()).clamp(max = width - 1)
        return torch.where(self.ids[row, at] == token, self.logw[row, at], -float("inf"))

    def tell(self, sweep, b: int, seen: np.ndarray):
        """The kernels of a ``sweep``, bound to the parameters, sample ``b``'s weights and what a row observes (``seen`` [n]: its tokens, -1: missing)."""
        weights = np.where(self.weights >= 0, self.weights + b * self.masses.token_stride, -1)
        here, has, given = np.nonzero(seen >= 0)[0], self.classes.items()[self.classes.host()[np.maximum(seen, 0)]], np.full(seen.size, -1, dtype = np.int64)
        for t in here:
            given[t] = has[t] if has[t] >= 0 else self.classes.num_stored + self.order[np.searchsorted(self.tokens, seen[t], sorter = self.order)]
        given_w = _NONE
        if here.size:
            of, token = torch.from_numpy(np.stack([np.maximum(weights, 0), np.maximum(seen, 0)])[..., None]).to(self.logw.device)
            given_w = torch.where(torch.from_numpy(weights >= 0).to(self.logw.device), self._of(of, token)[:, 0], 0.0).contiguous()
        sweep.weigh(self.masses.lognorm, self.logw, _NONE if self.ids is None else self.ids, weights.tolist(), self.alone, given.tolist(), seen.tolist(), given_w, self.over, self.lists)

    def of_row(self, b: int) -> "_Given":
        """The masses under sample ``b``'s weights."""
        return _Given(self.masses.table, [a.contiguous() for a in (self.rows if self.stride is None else self.rows + b * self.stride).split(self.sizes)])


class _Given:
    """As :class:`~.prefix.Masses`: all there, every variable's latents' rows of them its own."""

    def __init__(self, table: torch.Tensor, rows: list):
        self.table, self.rows = table, rows

    def whole(self) -> bool:
        return True

    def fill(self, lacks: np.ndarray, copies: dict):
        pass


class _Row:
    """Of a :class:`~.prefix.Sweep`: a row (``b``: whose weights it is under; ``seen``: what it observes) as a circuit with nothing observed."""

    def under(self, weights: Weights, b: int, seen: np.ndarray):
        self.weights, self.b, self.seen = weights, b, seen
        return self

    def _bind(self, draws: bool = False):
        weights, pc = self.weights, self.backend.pc
        self.masses = weights.of_row(self.b)
        self.sweep.bind(self.backend.parameters(), [layer.params for layer in pc.input_layer_group], self.masses.table, self.masses.rows, list(range(self.backend.n)), self.chain.large(None), prefix.SCORE_MOST, self.room)
        weights.tell(self.sweep, self.b, self.seen)

    def draws(self) -> bool:
        if self.masses is None:
            self._bind(draws = True)
        return True


class _Sweep(_Row, prefix.Sweep):
    pass


class _Below(_Row, prefix.Below):
    pass


class Strings:
    """What draws a session's strings under its soft evidence (``budget``: the bytes that what it keeps may take, or None)."""

    def __init__(self, backend, external, budget: Optional[int] = None):
        self.backend, self.external, self.budget, self.weights, self.rows = backend, external, budget, None, OrderedDict()        # (rows: what draws from the last ones, and its bytes)
        self.room = prefix.SHARE * torch.cuda.get_device_properties(backend.device).total_memory if budget is None else budget

    def forget(self):
        """Drop what was made with the parameters as they were."""
        self.weights = None
        self.rows.clear()

    def draw(self, data: torch.Tensor, missing: torch.Tensor, wanted: torch.Tensor, each: int, mask_id: int) -> Optional[torch.Tensor]:
        """As :meth:`.sample.Strings.draw`; None: another way has to."""
        try:
            return self._draw(data, missing, wanted, each, mask_id)
        except BaseException as failed:                                 # (as :meth:`.answers.Answers.failed`)
            self.forget()
            if not isinstance(failed, torch.cuda.OutOfMemoryError):
                raise
        return None

    def _draw(self, data: torch.Tensor, missing: torch.Tensor, wanted: torch.Tensor, each: int, mask_id: int) -> Optional[torch.Tensor]:
        be, external = self.backend, self.external
        if not each or not wanted.any():
            return as_given(data, missing, each, mask_id)
        chain = be.weighed if external.gates is None else None
        if chain is None:
            return None
        few = chain.sweeps()
        if not few and (not isinstance(chain, prefix.Chain) or chain.far() is None):
            return None
        if self.weights is None:
            self.weights = Weights(be, external, chain, chain.lists() if few else chain.far().lists(), self.room)
        weights = self.weights
        if not weights.given or weights.batch not in (1, data.size(0)):
            return None
        seen, alike = np.where(missing.numpy(), -1, data.numpy()).astype(np.int64), {}
        seen = np.where((seen < 0) & ~missing.numpy(), seen + be.token_classes.token_class.numel(), seen)                       # (a negative token counts from the end, as an index does)
        for b, row in enumerate(seen):
            alike.setdefault((b if weights.batch > 1 else 0, row.tobytes()), []).append(b)
        if each == 1 and external.free is None and sum(k not in self.rows for k in alike) * (ROW + LATENT * max(weights.sizes)) > TURN:
            return None
        out, order = [], []
        for (b, key), rows in alike.items():
            order += rows
            if not wanted[rows].any():                                  # (nothing is to be drawn of these)
                out.append(as_given(data[rows], missing[rows], each, mask_id).to(be.device))
                continue
            row, fresh = self._row(chain, few, b, key, seen[rows[0]])
            held = torch.cuda.memory_allocated(be.device) if fresh else 0
            got = row.draw(torch.zeros(len(rows), be.n, dtype = torch.int64), torch.ones(len(rows), be.n, dtype = torch.bool), wanted[rows].contiguous(), each, random.getrandbits(64), mask_id)
            if got is None:
                return None
            if fresh:                                                   # (what it keeps is there after its first draw; the oldest rows go for it)
                self.rows[b, key] = row, torch.cuda.memory_allocated(be.device) - held - 8 * got.numel()
                while len(self.rows) > 1 and sum(bytes for _, bytes in self.rows.values()) > self.room:
                    self.rows.popitem(last = False)
            if (seen[rows[0]] >= 0).any():
                there = torch.from_numpy(seen[rows[0]]).to(got.device)
                got = torch.where(there >= 0, there, got)
            out.append(got)
        if len(out) == 1:
            return out[0]
        out = torch.cat(out).view(len(order), each, be.n)
        return (out if order == sorted(order) else out[torch.from_numpy(np.argsort(order)).to(out.device)]).view(-1, be.n)

    def _row(self, chain, few: bool, b: int, key: bytes, seen: np.ndarray) -> tuple:
        """``(what draws from a row's circuit, whether it is made now)``: a :class:`~.prefix.Sweep`, or of more columns than sweeps take a :class:`~.prefix.Walk`."""
        if (b, key) in self.rows:
            self.rows.move_to_end((b, key))
            return self.rows[b, key][0], False
        if few:
            return _Sweep(self.backend, chain, self.budget).under(self.weights, b, seen), True
        made = prefix.Walk(self.backend, chain, self.budget)
        made.below = _Below(self.backend, chain.far(), self.budget).under(self.weights, b, seen)
        return made, True

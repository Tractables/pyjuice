"""
A session's soft evidence (:class:`Weights`): the weights that every token has of a sample's own at a variable, by which it is ``q(v) = p(v) w(v) / Z`` under every latent. All that is new of a circuit under them are the masses of
the automaton's sets of classes, a variable's its own (``kernels/c/weighed.cuh``, from the classes' masses that the passes make under weights too: :meth:`~..state.State.masses`).

Questions about a plain chain: by the sweeps that take a session's gates (:class:`.prefix.Sweep`, ``kernels/c/evidence.cuh``), all rows of a call together.

Strings (:class:`Strings`), of any circuit: a row of a call -- its weights and what it observes -- is a circuit of its own with nothing observed, an observed variable's masses those of its token alone. By these the kernels draw
from it that draw from every other circuit (:mod:`.sample`), a row after another, and in the end a token of every class as it weighs.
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
_NONE, LOG2E = torch.Tensor(), 1.4426950408889634


class _Told:
    """
    What the kernels are told under any weights: the automaton's lists of classes (``kind``) and the circuit's latents (:meth:`of`: kept with the ``chain``, None where there are no such lists).

    :ivar sets, slots: how many lists there are (one more), and the classes of them all; ``lists``: these, and the classes' tokens, as the kernels have them
    :ivar tokens: the only tokens of their classes; ``order``: ascending; ``last``: the last one
    :ivar sizes, latents: how many latents every variable has, and all
    """

    @staticmethod
    def of(backend, chain, kind: str) -> Optional["_Told"]:
        kept = chain.__dict__.setdefault("told_of_weights", {})
        if kind not in kept:
            sets = backend.token_classes.class_sets.get(kind)
            kept[kind] = None if sets is None else _Told(backend, chain.score, sets)
        return kept[kind]

    def __init__(self, backend, score, sets):
        classes, dev, (ptr, slots) = backend.token_classes, backend.device, sets.steps[2:]
        nodes = [np.asarray(score.nodes[score.group_of[t]][t]) for t in range(backend.n)]
        self.sizes, self._first, self._at = [a.size for a in nodes], [a[0] for a in nodes], torch.from_numpy(np.concatenate(nodes)).to(dev)
        self.latents, self.sets, self.slots, self._rows = sum(self.sizes), int(ptr.size), int(slots.size), {}
        self.tokens, self.order, self.last = sets.tokens, np.argsort(sets.tokens), int(sets.tokens.max()) if sets.tokens.size else -1
        self.lists = [torch.from_numpy(np.ascontiguousarray(a, dtype = np.int32)).to(dev) for a in (ptr, slots, sets.tokens)]
        self.lists += [sets.of_tiles, torch.from_numpy(np.stack([sets.tile, sets.tiles], 1).astype(np.int32)).to(dev), classes.stored_class]

    def rows_of(self, masses) -> tuple:
        """Of :class:`~..state.ClassMasses` the latents' ``(rows, how far on the next sample's is, or None, the variables' rows of the weights)``: the last ones', where these are the same tables."""
        key = id(masses.row), masses.batch
        if key not in self._rows or self._rows[key][0] is not masses.row:
            self._rows.clear()
            self._rows[key] = masses.row, (masses.row[self._at].long(), None if masses.stride is None else masses.stride[self._at].long(), masses.token_row_host[self._first])
        return self._rows[key][1]


class Weights:
    """
    What the kernels are told of a session's weights (``external``: its :class:`~..state.ExternalInputs`), for the circuit and the automaton as they have them (``chain``: a :class:`~.prefix.Chain` or
    :class:`~.regions.Circuit`; ``kind``: which of the automaton's lists of classes, see :func:`~..kernels.score.short_lists`; ``room``: the bytes that a row's masses may take).

    :ivar given: whether they can be told it
    :ivar asked: whether questions can be answered under it (``by_all``: of all rows together)
    """

    def __init__(self, backend, external, chain, kind: str, room: float, by_all: bool = False):
        masses = backend.state.masses(external, alone = len(external.layers) == len(backend.pc.input_layer_group))
        self.backend, self.masses, self.batch, self.score_rows, self.asked = backend, masses, masses.batch, chain.score.rows_t, False
        told = self.told = _Told.of(backend, chain, kind)
        self.given = told is not None and masses.tables is None and masses.token_logw is not None
        if not self.given:
            return
        rows = self.batch if by_all else 1
        self.given = rows * told.slots * told.latents <= LARGE and 4 * rows * told.sets * told.latents <= room
        # every latent's row of the masses, a variable's after another's, and how far on the next sample's is; a variable's row of the weights (-1: none)
        self.rows, self.stride, self.weights = told.rows_of(masses)
        masked = {v for si in masses.sample.values() if (si.data or {}).get("value_mask") for v in si.variables.tolist()}
        self.over = [t not in masked for t in range(backend.n)]         # (an observed token's value: under a value mask not over Z)
        self.logw = masses.token_logw.view(-1, masses.token_width).contiguous()
        self.ids = None if masses.token_ids is None else masses.token_ids.view(-1, masses.token_width).contiguous()
        self.asked = self.given and (self.ids is None or bool((self.weights >= 0).all()))                                       # (weights that name their tokens: these alone are scored, of every variable)
        if not told.tokens.size:
            self.alone = _NONE
        elif self.ids is None and told.last < self.logw.size(1):
            self.alone = self.logw.index_select(1, told.lists[2])
        else:
            every = torch.arange(self.logw.size(0), device = backend.device)[:, None].expand(-1, told.tokens.size)
            self.alone = self._of(every, told.lists[2].long()[None].expand_as(every)).contiguous()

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
        classes, told = self.backend.token_classes, self.told
        here, has, given = np.nonzero(seen >= 0)[0], classes.items()[classes.host()[np.maximum(seen, 0)]], np.full(seen.size, -1, dtype = np.int64)
        for t in here:
            given[t] = has[t] if has[t] >= 0 else classes.num_stored + told.order[np.searchsorted(told.tokens, seen[t], sorter = told.order)]
        given_w = _NONE
        if here.size:
            of, token = torch.from_numpy(np.stack([np.maximum(weights, 0), np.maximum(seen, 0)])[..., None]).to(self.logw.device)
            given_w = torch.where(torch.from_numpy(weights >= 0).to(self.logw.device), self._of(of, token)[:, 0], 0.0).contiguous()
        sweep.weigh(self.masses.lognorm, self.logw, _NONE if self.ids is None else self.ids, weights.tolist(), self.alone, given.tolist(), seen.tolist(), given_w, self.over, self.told.lists)

    def tell_all(self, sweep):
        """The kernels of a ``sweep``, bound to the parameters, the weights of all rows."""
        rows, weights = self.rows[None], self.weights[None]
        if self.batch > 1:
            b = torch.arange(self.batch, device = rows.device)[:, None]
            rows = rows + b * self.stride[None]
            weights = np.where(weights >= 0, weights + np.arange(self.batch)[:, None] * self.masses.token_stride, -1)
        sweep.weigh_all(self.masses.lognorm, rows.contiguous(), self.masses.lognorm[rows] * LOG2E, self.logw, _NONE if self.ids is None else self.ids, weights.reshape(-1).tolist(), self.alone, self.over, self.told.lists)

    def of_all(self) -> "_Given":
        """The masses, of whichever row."""
        return _Given(self.masses.table, self.score_rows, [layer.params for layer in self.backend.pc.input_layer_group], len(self.score_rows))

    def of_row(self, b: int) -> "_Given":
        """The masses under sample ``b``'s weights."""
        return _Given(self.masses.table, [a.contiguous() for a in (self.rows if self.stride is None else self.rows + b * self.stride).split(self.told.sizes)])


class _Given:
    """As :class:`~.prefix.Masses`: all there (``rows``: where ``of_row``, every variable's latents' its own)."""

    def __init__(self, table: torch.Tensor, rows: list, params: Optional[list] = None, groups: int = 0):
        self.table, self.rows, self.params, self.there = table, rows, params, set(range(groups))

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
        chain = None if external.gates is not None or be.by_passes else be.prefixes or be.regions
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
        if each == 1 and external.free is None and sum(k not in self.rows for k in alike) * (ROW + LATENT * max(weights.told.sizes)) > TURN:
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

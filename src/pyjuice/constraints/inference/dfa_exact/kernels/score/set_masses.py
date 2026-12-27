"""
What the class sets of an automaton weigh under every input node's distribution, for a decoder's session (:mod:`..queries.prefix`, :mod:`..queries.regions`), all of a circuit's variables at once (:class:`SetMasses`,
``kernels/c/class_weights.cu``): the first thing it needs, and all that it reads of the tokens of a variable whose token is missing.

The session's own kernels sum a set's mass under a latent by one thread, over its classes, a variable after another. That is short for a few classes; a string goes on by a hundred or more. So the sets of
more than :data:`SHORT` classes are a column each of the table that those kernels read, beside the classes' own (:class:`ClassSets`), and the table is made for all variables at once. Of a variable's tokens
those alone are read whose classes can come there (:func:`_coming`): in the text of a function call the first few variables have a handful, the others most of the vocabulary.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from numba import njit

from ..c import get_class_weights_module
from ..common import one_copy

#: The sets of up to so many classes that the session's kernels sum themselves (as many as a thread of theirs loads at once), and those of tokens alone, each a class of its own, that they must be told one by one
#: (``FEWEST`` of ``kernels/c/prefix.cu``: a row of candidates is made of these tokens' own scores where no others can come)
SHORT, TOLD = 8, 32
#: The sets, and their classes, that a CTA makes, about
SETS, ENTRIES = 1 << 11, 1 << 13
#: A tile of tokens, and the tiles of a chunk, as the kernels have them (``SM_TILE``, ``SM_TILES``)
TILE, TILES = 32, 16
#: The parameters that are read twice in a row take this share of the GPU's L2 cache, those of a multiple of TURN rows (:func:`rows_at_once`)
CACHED, TURN = 0.6, 64


class ClassSets:
    """
    The sets of classes, and the signs, whose masses a session's kernels sum along an automaton (:func:`~..queries.automaton.class_lists`), on the host.

    :ivar ptr, items: the lists as those kernels are told them: those of more than a few classes are one column of :class:`SetMasses`' table, past the stored classes' own
    :ivar long: the numbers of these lists; ``first``, ``slots``: the classes of every column of the table [columns + 1], the stored ones by their number, then the ``tokens`` that are a class of their own
    :ivar tile, tiles: where the tokens of a stored class begin among those by class, and how many tiles of :data:`TILE` they take (:meth:`~pyjuice.constraints.distributions.TokenClasses.class_tiles`;
        ``of_tiles``: these, on the device)
    :ivar steps: ``(columns, steps, ptr, slots)``, the automaton's steps and the classes of all lists: what :func:`_coming` reads
    :ivar blocks: the first column of every CTA that makes some, [CTAs + 1]
    """

    def __init__(self, classes, columns: np.ndarray, steps: np.ndarray, ptr: np.ndarray, items: np.ndarray):
        stored, own = classes.num_stored, getattr(classes, "enumerated_host", None)
        own = classes.enumerated_token.cpu().numpy() if own is None else own
        self.tokens, slots = own[own >= 0], items.copy()
        order, one = np.argsort(self.tokens), items < 0
        slots[one] = stored + order[np.searchsorted(self.tokens, -1 - items[one], sorter = order)]
        self.long, self.ptr, self.items = _short_lists(ptr, items, stored, SHORT, TOLD)
        self.steps = columns, steps, ptr, slots
        self.first, self.slots = _columns(self.long, ptr, slots, stored)
        self.blocks = _blocks(self.first, SETS, ENTRIES)
        self.of_tiles = classes.class_tiles(TILE)[0]                    # (which counts the classes' tokens, if nothing has yet)
        tiles, some = -(-classes._sizes // TILE), classes.items() >= 0
        self.tiles, self.tile = tiles[some], (np.cumsum(tiles) - tiles)[some]

    @staticmethod
    def of(classes, columns: np.ndarray, steps: np.ndarray, ptr: np.ndarray, items: np.ndarray) -> Optional["ClassSets"]:
        """None where the kernels are none, or have no room for so many classes."""
        mod = get_class_weights_module() if classes.token_class.is_cuda else None
        if mod is None:
            return None
        made = ClassSets(classes, columns, steps, ptr, items)
        chunks = int((-(-made.tiles // TILES)).sum())
        return made if mod.set_masses_rows(classes.num_classes, classes.num_stored, chunks, *made.most()) else None

    def most(self) -> tuple:
        """The most columns, and classes of theirs, of a CTA."""
        return int(np.diff(self.blocks).max()), int(np.diff(self.first[self.blocks]).max())


def short_lists(classes, kind: str, columns: torch.Tensor, steps: torch.Tensor, ptr: torch.Tensor, items: torch.Tensor) -> tuple:
    """``(ptr, items)`` as a session's kernels are told the lists of an automaton's class sets, then of its signs (:func:`~..queries.automaton.class_lists`): the long ones a column of :class:`SetMasses`' table
    each; what these are is kept with the token ``classes``, by ``kind`` (``class_sets``: a :class:`ClassSets`, or None: the lists are as they were)."""
    sets = ClassSets.of(classes, *(a.numpy() for a in (columns, steps, ptr, items)))
    classes.__dict__.setdefault("class_sets", {})[kind] = sets
    return (ptr, items) if sets is None else (torch.from_numpy(sets.ptr), torch.from_numpy(sets.items))


class SetMasses:
    """
    The table of a circuit's input nodes under an automaton (``sets``: its :class:`ClassSets`; ``classes``: its :class:`~pyjuice.constraints.distributions.TokenClasses`; ``score``: the circuit's
    :class:`~.tables.ScoreTables`; ``firsts``: every input layer's first row of the class masses, :meth:`~..state.State.class_mass_rows`), made anew from the parameters by every call.

    :ivar rows_of: the rows of every group of variables in the table, int64 on the device
    """

    def __init__(self, sets: ClassSets, classes, score, firsts: list):
        dev, many, firsts = classes.token_class.device, np.asarray([len(r) for r in score.rows], dtype = np.int64), np.asarray(firsts, dtype = np.int64)
        start, layer = np.cumsum(many) - many, np.searchsorted(firsts, [r[0] for r in score.rows], "right") - 1
        chunks, chunk_first = _chunks(_coming(*sets.steps, classes.num_stored, score.group_of, many.size), sets.tile, sets.tiles, start, many, layer, TILES)
        self.V, self.tokens = classes.token_class.numel(), sets.of_tiles
        self.most = int(many.max()), int((chunk_first[:, -1] - chunk_first[:, 0]).max()), *sets.most()
        self.chunks, self.rows, self.groups, self.chunk_first, self.token, self.first, self.slots, self.blocks = one_copy(
            [chunks, np.concatenate(score.rows) - np.repeat(firsts[layer], many), np.stack([layer, start, many, np.zeros_like(many)], 1), chunk_first, sets.tokens, sets.first, sets.slots, sets.blocks], dev)
        self.rows_of = list(torch.arange(int(many.sum()), dtype = torch.int64, device = dev).split(many.tolist()))
        self._of_group = list(zip(chunk_first[:, 0].tolist(), chunk_first[:, -1].tolist(), many.tolist()))
        self._turn = rows_at_once(self.V, dev)

    def __call__(self, params: list, copies: Optional[dict] = None) -> torch.Tensor:
        """
        fp32 [rows, columns], natural logs, under the input layers' parameters ``params``. ``copies``: {group of variables: what else reads the parameters of its rows ``a .. b - 1``, called as ``(a, b)`` for all
        of them, some at a time, each time right after these kernels read them}.
        """
        mod, most, done = get_class_weights_module(), self.most[0], 0
        part = torch.empty(self.chunks.size(0), most, dtype = torch.float32, device = self.chunks.device)

        def tokens(first: int, end: int, a: int, rows: int):
            if end > first:
                mod.set_masses_tokens(params, self.chunks[first:end], self.rows, self.tokens, part[first:end], self.V, a, rows)
        if not copies:                                                  # (one launch for all: nothing to cut)
            mod.set_masses_tokens(params, self.chunks, self.rows, self.tokens, part, self.V, 0, most)
            done = self.chunks.size(0)
        for g in sorted(copies or ()):
            first, end, rows = self._of_group[g]
            tokens(done, first, 0, most)
            for a in range(0, rows, self._turn or rows):
                b = min(a + self._turn, rows) if self._turn else rows
                tokens(first, end, a, b - a)
                copies[g](a, b)
            done = end
        tokens(done, self.chunks.size(0), 0, most)
        return mod.set_masses_sets(params, self.rows, self.groups, self.chunk_first, self.token, self.first, self.slots, self.blocks, part, self.V, *self.most[1:])


def rows_at_once(V: int, device) -> int:
    """Of how many rows of ``V`` parameters (fp32) the GPU's L2 cache still has all when they are read again, 0: too few to go by, or not known."""
    return int(CACHED * getattr(torch.cuda.get_device_properties(device), "L2_cache_size", 0) / (4 * V)) // TURN * TURN


@njit(cache = True)
def _short_lists(ptr, items, stored, short, told):
    """``(long, ptr, items)``: the lists of more than ``short`` classes, but those of up to ``told`` tokens alone (items under 0), each replaced by one item, a column from ``stored`` on."""
    lists = ptr.size - 1
    long, out, kept, total = np.empty(lists, dtype = np.int64), np.zeros(lists + 1, dtype = np.int32), np.empty(items.size + lists, dtype = np.int32), 0
    many = 0
    for k in range(lists):
        a, b = ptr[k], ptr[k + 1]
        one = b - a > short
        if one and b - a <= told:
            alone = True
            for i in range(a, b):
                alone = alone and items[i] < 0
            one = not alone
        if one:
            kept[total] = stored + many
            long[many] = k
            many, total = many + 1, total + 1
        else:
            for i in range(a, b):
                kept[total] = items[i]
                total += 1
        out[k + 1] = total
    return long[:many].copy(), out, kept[:total].copy()


@njit(cache = True)
def _columns(long, ptr, slots, stored):
    """``(first, slots)``, int32: the classes of the table's columns -- every stored one by itself, then those of the ``long`` lists."""
    total = stored
    for k in long:
        total += ptr[k + 1] - ptr[k]
    first, out = np.empty(stored + long.size + 1, dtype = np.int32), np.empty(total, dtype = np.int32)
    first[0], total = 0, 0
    for c in range(stored):
        out[c] = c
        first[c + 1] = total = c + 1
    for j in range(long.size):
        for i in range(ptr[long[j]], ptr[long[j] + 1]):
            out[total] = slots[i]
            total += 1
        first[stored + j + 1] = total
    return first, out


@njit(cache = True)
def _coming(columns, steps, ptr, slots, stored, group_of, groups):
    """bool [groups, stored]: the stored classes by which the automaton takes some step across a variable of a group (``columns``, ``steps``: :func:`~..queries.automaton.column_steps`; a variable may have the
    steps of the one before). Of one group for all variables: those of every set, each of which some step takes."""
    n, W, sets = columns.shape[0], columns.shape[1] - 1, 0
    out, seen = np.zeros((groups, stored), dtype = np.bool_), np.zeros((groups, ptr.size - 1), dtype = np.bool_)
    if groups == 1:
        for e in range(steps.size):
            sets = max(sets, (steps[e] & 0xffff) + 1)
        seen[0, :sets] = True
    for t in range(n if groups > 1 else 0):
        g = group_of[t]
        if t and g == group_of[t - 1] and columns[t, 0] == columns[t - 1, 0] and columns[t, W] == columns[t - 1, W]:
            continue
        for e in range(columns[t, 0], columns[t, W]):
            seen[g, steps[e] & 0xffff] = True
    for g in range(groups):
        for k in range(seen.shape[1]):
            if seen[g, k]:
                for i in range(ptr[k], ptr[k + 1]):
                    if slots[i] < stored:
                        out[g, slots[i]] = True
    return out


@njit(cache = True)
def _blocks(first, sets, entries):
    """int32: where the columns of a CTA begin, [CTAs + 1]: up to ``sets`` of them, of up to ``entries`` classes in all, or one."""
    out, many = np.zeros(first.size + 1, dtype = np.int32), 0
    for k in range(1, first.size):
        if k - out[many] > sets or first[k] - first[out[many]] > entries and k - out[many] > 1:
            many += 1
            out[many] = k - 1
    out[many + 1] = first.size - 1
    return out[:many + 2].copy()


@njit(cache = True)
def _chunks(need, tile, tiles, start, many, layer, most):
    """``(chunks int32 [.., 4], first int32 [groups, stored + 1])``: the tokens of the classes that every group of rows needs, up to ``most`` tiles of one class a chunk ({its rows' first, how many, its layer
    ``<< 16 |`` its tiles, its first tile}); a group's by class."""
    groups, stored, total = need.shape[0], need.shape[1], 0
    for g in range(groups):
        for c in range(stored):
            if need[g, c]:
                total += (tiles[c] + most - 1) // most
    out, first, total = np.empty((total, 4), dtype = np.int32), np.empty((groups, stored + 1), dtype = np.int32), 0
    for g in range(groups):
        for c in range(stored):
            first[g, c] = total
            if need[g, c]:
                for i in range(0, tiles[c], most):
                    out[total] = start[g], many[g], layer[g] << 16 | min(most, tiles[c] - i), tile[c] + i
                    total += 1
        first[g, stored] = total
    return out, first

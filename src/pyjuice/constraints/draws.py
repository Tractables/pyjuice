"""
Samples under a constraint (:meth:`~pyjuice.constraints.ConstrainedCircuit.sample`), what every backend needs of them: what a
call asks for (:func:`request`), and strings drawn one variable after the other from their conditionals
(:func:`in_turn`), by any backend that has these.

The random numbers follow from Python's ``random``, as those of :func:`pyjuice.queries.sample` do: ``random.seed(s)``
before a call makes its draws again. A call of kernels goes by one number of it, its key (:data:`KEYS`).
"""

import random
from typing import Callable, Optional, Tuple

import torch

#: the most rows of a question of :func:`in_turn`, and numbers of its answer (rows times the vocabulary)
ROWS, NUMBERS = 1 << 12, 1 << 27


class Keys:
    """
    The keys that calls draw by, 64 bits each, of Python's ``random``; and the next one before it is drawn (:meth:`next`), for strings that are begun before a call asks for them. A generator of our own foretells it, set to
    where that one is, which stays there. Anyone may draw from that one meanwhile, or seed it: what was foretold counts once :meth:`draw` has said the same.
    """

    def __init__(self):
        self._own, self._next = random.Random(), None                   # (None: to be set again)

    def next(self) -> int:
        if self._next is None:
            self._own.setstate(random.getstate())                       # (5 us; once, where nobody else draws)
            self._next = self._own.getrandbits(64)
        return self._next

    def draw(self) -> int:
        key = random.getrandbits(64)
        if self._next is not None:
            self._next = self._own.getrandbits(64) if key == self._next else None
        return key


KEYS = Keys()


def number_of(num_samples: Optional[int]) -> int:
    """How many strings to draw of a row (None: one)."""
    if num_samples is not None and (isinstance(num_samples, bool) or int(num_samples) != num_samples or num_samples < 0):
        raise ValueError(f"`num_samples` must be a number of strings, got {num_samples!r}.")
    return 1 if num_samples is None else int(num_samples)


def request(data, missing_mask, num_samples: Optional[int], mask_id: int, n: int, inputs: Optional[int] = None) -> Tuple:
    """
    ``(data, missing_mask, each, shape)`` of a call: the rows of its evidence as :func:`~pyjuice.constraints.evidence.evidence`
    takes them, how many strings to draw of each, and the shape of the answer.

    :param data: None (no evidence), or token ids [B, L]
    :param num_samples: how many strings: in all without ``data``, else of every row (None: one, and the answer has a row
        for every row)
    :param inputs: None, or the batch size of the per-sample inputs that hold for the session: without ``data`` one
        string is drawn under each
    """
    each = number_of(num_samples)
    if data is not None:
        rows = torch.as_tensor(data)
        B = rows.size(0) if rows.dim() == 2 else 0                      # (else the evidence says what is wrong)
        return data, missing_mask, each, (B, n) if num_samples is None else (B, each, n)
    if missing_mask is not None:
        raise TypeError("`missing_mask` without `data`: give the evidence to draw under, or neither.")
    if inputs is not None and (inputs > 1 or num_samples is None):
        if num_samples not in (None, inputs):
            raise ValueError(f"The decoder's per-sample inputs are of {inputs} samples, one string is drawn under each: `num_samples` must be "
                             f"{inputs} or left out, got {num_samples}. For several under each give `data`: {inputs} rows of `mask_id`.")
        return torch.full((inputs, n), mask_id, dtype = torch.long), None, 1, (inputs, n)
    if num_samples is None:
        raise TypeError("`num_samples`: how many strings to draw (or give the evidence, `data`: one is drawn of every row).")
    return torch.full((1, n), mask_id, dtype = torch.long), None, each, (each, n)


def as_given(data: torch.Tensor, missing: torch.Tensor, each: int, mask_id: int) -> torch.Tensor:
    """The rows of the evidence, ``each`` times, int64 [B * each, n]: a missing token ``mask_id``."""
    out = data.long().masked_fill(missing, mask_id)
    return out if each == 1 else out.repeat_interleave(each, dim = 0)


def in_turn(ask: Callable, data: torch.Tensor, missing: torch.Tensor, wanted: torch.Tensor, each: int, mask_id: int,
            vocab_size: int, rows_apart: bool = False) -> torch.Tensor:
    """
    Strings int64 [B * each, n] on the host, ``each`` of every row of the evidence: the variables ``missing`` and
    ``wanted`` drawn together, one after the other from left to right, each from its conditional given those before --
    the others summed over there, and ``mask_id`` here. A row that no string goes on from is as it was given.

    :param ask: ``ask(data, missing, targets)`` -> [number of targets, V], as
        :meth:`~pyjuice.constraints.ConstrainedCircuit.conditional` (``data`` [R, n], ``missing``, ``targets`` bool [R, n],
        on the host)
    :param vocab_size: ``V``
    :param rows_apart: whether a question must have the rows that ``data`` has (each under inputs of its own): then
        ``each`` strings of a row are drawn one after the other, else together, some at a time (:data:`ROWS`)
    """
    generator, seed = None, random.getrandbits(63)
    data, missing, wanted = data.cpu().long(), missing.cpu(), wanted.cpu()
    rest = lambda x, miss, want: in_turn(ask, x, miss, want, 1, mask_id, vocab_size, rows_apart)
    if rows_apart and each > 1:
        return torch.stack([rest(data, missing, wanted) for _ in range(each)], dim = 1).view(-1, data.size(1))
    some = max(1, min(ROWS, NUMBERS // vocab_size))
    if not rows_apart and data.size(0) * each > some:
        x, miss, want = (t.repeat_interleave(each, dim = 0).split(some) for t in (data, missing, wanted))
        return torch.cat([rest(*rows) for rows in zip(x, miss, want)])
    x, miss, left = (t.repeat_interleave(each, dim = 0) for t in (data, missing, missing & wanted))
    dead = torch.zeros(x.size(0), dtype = torch.bool)
    while left.any():
        rows = left.any(dim = 1)
        at = left.int().argmax(dim = 1)                                 # every row's next one
        targets = torch.zeros_like(left)
        targets[rows, at[rows]] = True
        logp = ask(x, miss, targets).float()
        if generator is None:                                           # (where the backend answers)
            generator = torch.Generator(device = logp.device).manual_seed(seed)
        none = torch.isneginf(logp.amax(dim = 1)) | logp.isnan().any(dim = 1)
        # (the largest log p - log E, E exponential: token v with probability p_v)
        token = (logp - torch.empty_like(logp).exponential_(generator = generator).log()).argmax(dim = 1)
        where = rows.nonzero().view(-1)
        x[where, at[where]] = token.cpu()
        dead[where] |= none.cpu()
        miss[where, at[where]] = False
        left[where, at[where]] = False
        left[dead] = False
    out = as_given(x, miss, 1, mask_id)
    out[dead] = as_given(data, missing, each, mask_id)[dead]
    return out

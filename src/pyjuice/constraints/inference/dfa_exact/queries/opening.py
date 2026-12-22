"""
What a conditional launches before anything of it is decided, together: its live columns (:func:`~..kernels.live.sweep`), their lists (:func:`~..kernels.live.list_rows`), its
class weights' rows (:func:`~..kernels.score.class_rows.launch_rows`) and the counts its compact layout is made of (:func:`~..kernels.compact.rectangles`) -- into tensors of two
allocations, natively once their like has run (:class:`pyjuice.utils.launches.Site`), with one copy to the host of all the host waits for.
"""

from __future__ import annotations

import weakref
from typing import Optional

import numpy as np
import torch

from pyjuice.utils import launches

from ..kernels import compact, live
from ..kernels.score import class_rows
from .backend.native import tables_of


class _Counts:
    """What the host reads of an opening, once it asks: the class rows' sizes, and the layout's counts (:attr:`~..kernels.live.Liveness.rectangles`)."""

    def __init__(self, readback, sizes: int, off: torch.Tensor):
        self._readback, self._sizes, self.off, self._host = readback, sizes, off, None

    def _all(self) -> np.ndarray:
        if self._host is None:
            self._host, self._readback = self._readback.wait(), None
        return self._host

    def sizes(self) -> list:
        return self._all()[:self._sizes].tolist()

    def wait(self) -> np.ndarray:
        return self._all()[self._sizes + self._sizes % 2:]                  # (the counts 16 bytes into them)


def opening(prog, obs_class: torch.Tensor, B: int, succ, col_pos: torch.Tensor, col_K: torch.Tensor, col_first: torch.Tensor, group_first: torch.Tensor,
            stored: Optional[torch.Tensor]) -> Optional[tuple]:
    """``(liveness, rows)`` of a conditional (:func:`~..kernels.live.liveness`, :func:`~..kernels.score.class_rows.class_weight_rows`), its layout's counts launched with them, or None
    where launches cannot be issued natively."""
    if not launches.available(prog.dev):
        return None
    N, G = col_K.numel(), group_first.numel() - 1
    shared = class_rows.shares_rows(stored, N)
    kept = prog.__dict__.setdefault("openings", {})
    if "site" not in kept:
        kept["site"], kept["readback"] = launches.Site(12, tables_of(prog), shaped = (0, 1, 3)), launches.core().Readback()
    key = (B, N, G, shared)
    pieces = kept.get(key)
    if pieces is None:                                                      # the tensors, in two allocations: what the next query may read too, and this one's own
        n, W, K = prog.n, prog.W, prog.iv_ends.size(0)
        S, columns = B * (n + 1), sum(prog.width[:n]) + 1
        stay = [(torch.int8, (B, n + 1, W)), (torch.int32, (S,)), (torch.int64, (S,)), (torch.int32, (B * columns,)), (torch.int32, (B, n + 1, W))]
        both = compact.rectangles_size(prog, B)
        go = class_rows.rows_made(prog.C, N, G, shared)
        sizes = go.pop(2)[1][0]                                             # (the rows' sizes, right ahead of the layout's counts)
        if len(kept) > 256:
            kept = prog.openings = {k: kept[k] for k in ("site", "readback", "last") if k in kept}
        pieces = kept[key] = (launches.core().Pieces([(t, list(s)) for t, s in stay + [(torch.int64, (sizes + sizes % 2 + both,))]]),
                              launches.core().Pieces([(t, list(s)) for t, s in go + [(torch.int8, (B, n + 1, W)), (torch.int32, (2 * B,))]]), sizes, K)
    dev = prog.dev.index if prog.dev.index is not None else torch.cuda.current_device()
    first, second, sizes, K = pieces
    live_, count, start, columns, ranks, read, stays = first.make(dev)
    floats, off, rows, cls, row, rep, elen, class_key, back, scratch, goes = second.make(dev)
    at = sizes + sizes % 2
    offsets = read[at:at + K * (B + 1)].view(K, B + 1)

    def make():
        live.sweep(prog, obs_class, B, succ, live_, back, scratch)
        live.list_rows(prog, B, live_, count, start, columns, ranks, True)
        class_rows.launch_rows(prog, live_, None if succ is None else succ.allowed, col_pos, col_K, col_first, group_first, B, stored, shared, floats = floats, off = off,
                               sizes = read[:sizes], count = rows, cls = cls, row = row, rep = rep, elen = elen, key = class_key)
        compact.rectangles(prog, B, count, offsets, read[-(K + prog.n + 1):])
    kept["site"](key, (obs_class, None if succ is None else succ.ptr, None if succ is None else succ.succ, None if succ is None else succ.allowed, col_pos, col_K, col_first,
                       group_first, stays, goes, stored, None), make)
    last = kept.get("last", lambda: None)()
    if last is not None:                                                    # (an opening nobody has read yet: its numbers before they are written over)
        last.sizes()
    kept["readback"].start(read)
    counts = _Counts(kept["readback"], sizes, offsets)
    kept["last"] = weakref.ref(counts)
    return live.Liveness(prog = prog, B = B, live = live_, allowed = None if succ is None else succ.allowed, _lists = (count, start, columns), _rank = ranks, rectangles = counts), \
        class_rows.ClassWeightRows(count = rows, cls = cls, off = off, row = row, _wait = counts.sizes, _groups = G, rep = rep if shared else None)


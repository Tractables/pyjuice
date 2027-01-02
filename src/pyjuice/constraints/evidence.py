"""
A constrained query's inputs, from the forms users give them to the one form every backend reads:

* the evidence -- ``data`` [B, n] token ids, or a prefix [B, L] with ``L <= n`` (the positions after it missing),
  where a token equal to ``mask_id`` is missing, and an optional ``missing_mask`` ([n] or [B, n]) marking more --
  becomes ``(data [B, n], missing [B, n] bool)`` on ``data``'s device (:func:`evidence`);
* the targets -- a bool mask ([n] or [B, n]) or positions ([k] or [B, k], -1 padding) -- become a bool mask
  (:func:`target_mask`);
* the candidates -- token ids for every target ([k]), every target of a sample ([B, k]) or every target position of a
  sample ([B, n, k]) -- become [B, n, k], a view when they are shared (:func:`candidate_tensor`).
"""

import contextlib
from typing import Optional

import numpy as np
import torch
from numba import njit

from .c import front


_HERE = contextlib.nullcontext()


def current_device(device):
    """A query's context on ``device``: Triton launches kernels on the CURRENT device, whatever device their tensors
    are on, and :meth:`TensorCircuit.to` does not change it -- a kernel launched there faults on the tensors of another
    GPU ("an illegal memory access", at a later launch, as the launches are asynchronous)."""
    if device.type != "cuda" or device.index is not None and torch.cuda.current_device() == device.index:                    # (it is the current one already)
        return _HERE
    return torch.cuda.device(device if device.index is None else device.index)          # (a number: nothing to look up)


def evidence(data, missing_mask, mask_id: int, n: int):
    """
    ``(data, missing)``: ``data`` [B, n] (a prefix padded with ``mask_id``) and ``missing`` [B, n] bool, True where
    ``data == mask_id`` or ``missing_mask`` says so, both on ``data``'s device.

    :param data: [B, n] or [B, L] (``L <= n``) token ids
    :param missing_mask: None, [n] or [B, n]
    :param mask_id: the token id that marks a missing position (never a real token)
    :param n: the number of positions
    """
    data = data if type(data) is torch.Tensor else torch.as_tensor(data)
    if data.dim() != 2 or data.size(1) > n:
        raise ValueError(f"`data` must be [batch, {n}] or a prefix [batch, L] with L <= {n}, got {list(data.shape)}.")
    if data.size(1) < n:
        data = torch.cat([data, data.new_full((data.size(0), n - data.size(1)), mask_id)], dim = 1)
    missing = data == mask_id
    if missing_mask is not None:
        m = missing_mask if type(missing_mask) is torch.Tensor and missing_mask.device == data.device else torch.as_tensor(missing_mask, device = data.device)
        if m.shape != data.shape:
            m = m[None, :] if m.dim() == 1 else m
            if m.dim() != 2 or m.size(1) != n or m.size(0) not in (1, data.size(0)):
                raise ValueError(f"`missing_mask` must be [{n}] or [{data.size(0)}, {n}], got {list(m.shape)}.")
        missing = missing | m.bool()
    return data, missing


def nothing(B: int, n: int, mask_id: int) -> tuple:
    """:func:`evidence` of ``B`` rows that observe nothing, on the host."""
    native = front()
    return (torch.full((B, n), mask_id, dtype = torch.long), torch.ones((B, n), dtype = torch.bool)) if native is None else native.nothing(B, n, mask_id)


def texts(history, mask_id: int) -> tuple:
    """
    ``(tokens, ptr)``, int64 on the host: the texts of ``history``, one after the other, row ``i``'s from ``ptr[i]`` to ``ptr[i + 1]``.

    :param history: token ids [B, L] (a tensor or an array), where ``mask_id`` is no token, wherever it stands; or a list of B texts, each a
        sequence of token ids of any length
    """
    if torch.is_tensor(history):
        history = history.cpu().numpy()
    if isinstance(history, np.ndarray):
        if history.ndim != 2 or history.dtype.kind not in "iu":
            raise ValueError(f"`history` must be token ids [batch, L], or a list of texts, one for every row; got an array of shape {list(history.shape)}, {history.dtype}.")
        there = history != mask_id
        return history[there].astype(np.int64), np.append(0, np.cumsum(there.sum(axis = 1, dtype = np.int64)))
    rows = []
    for text in history:
        row = np.asarray(text.cpu() if torch.is_tensor(text) else text)
        if row.ndim != 1 or row.size and row.dtype.kind not in "iu":
            raise ValueError("`history` must be token ids [batch, L], or a list of texts, one for every row: a text is a sequence of token ids (one text alone: `[text]`).")
        rows.append(row[row != mask_id].astype(np.int64))
    if not rows:
        raise ValueError("`history` has no rows: give a text for every row, an empty one where nothing comes before.")
    return np.concatenate(rows), np.append(0, np.cumsum(np.array([row.size for row in rows], dtype = np.int64)))


def target_mask(targets, B: int, n: int) -> Optional[torch.Tensor]:
    """
    None (every missing position), or a bool mask: ``targets`` itself when it is one ([n] or [B, n]), else the mask
    [B, n] of the positions it lists ([k] for every sample or [B, k] per sample, integers in 0..n-1, -1 padding),
    built on the host.
    """
    if targets is None:
        return None
    native = front()
    found = None if native is None else native.targets(targets, B, n)
    if found is not None:
        return found
    if isinstance(targets, torch.Tensor):
        if targets.dtype == torch.bool:
            return targets
        pos = targets.cpu().numpy()
    else:
        pos = np.asarray(targets)                                              # numpy: a few us, not tens
        if pos.dtype == bool:
            return torch.from_numpy(pos)
    if pos.dtype.kind not in "iu":
        raise TypeError(f"`targets` must be a bool mask or integer positions, got {pos.dtype}.")
    if pos.ndim not in (1, 2) or (pos.ndim == 2 and pos.shape[0] != B):
        raise ValueError(f"`targets` given as positions must be [k] or [{B}, k], got {list(pos.shape)}.")
    mask, ok = _positions_mask(np.ascontiguousarray(pos[None] if pos.ndim == 1 else pos, dtype = np.int64), B, n)
    if not ok:
        raise ValueError(f"`targets` given as positions must be in 0..{n - 1} (-1 pads).")
    return torch.from_numpy(mask)


@njit(cache = True)
def _positions_mask(pos, B, n):
    """``(mask, ok)``: bool [B, n], True at the positions ``pos`` lists for each sample (int64 [1, k]: every sample's,
    or [B, k]; -1 pads), and whether they are all in 0..n-1 (but -1)."""
    mask = np.zeros((B, n), dtype = np.bool_)
    for b in range(B):
        r = 0 if pos.shape[0] == 1 else b
        for j in range(pos.shape[1]):
            p = pos[r, j]
            if p < -1 or p >= n:
                return mask, False
            if p >= 0:
                mask[b, p] = True
    return mask, True


def candidate_tensor(candidates, B: int, n: int) -> Optional[torch.Tensor]:
    """
    None (every token), or the candidates as [B, n, k] integer token ids: ``[k]`` (every target) and ``[B, k]``
    (every target of sample ``b``) expanded as views, ``[B, n, k]`` (per sample and position) as given. Ids outside
    the vocabulary (-1) pad.
    """
    if candidates is None or type(candidates) is torch.Tensor and candidates.dtype in (torch.int32, torch.int64) and candidates.dim() == 3 and candidates.size(0) == B and candidates.size(1) == n:
        return candidates                                               # (as it is to be, as a rule)
    c = torch.as_tensor(candidates)
    if c.dtype == torch.bool or c.is_floating_point() or c.is_complex():
        raise TypeError(f"`candidates` must be integer token ids, got {c.dtype}.")
    if c.dim() == 1:
        return c[None, None, :].expand(B, n, -1)
    if c.dim() == 2 and c.size(0) == B:
        return c[:, None, :].expand(B, n, -1)
    if c.dim() == 3 and tuple(c.shape[:2]) == (B, n):
        return c
    raise ValueError(f"`candidates` must be [k], [{B}, k] or [{B}, {n}, k], got {list(c.shape)}.")

"""
The likeliest values of several variables together, a variable at a time, in ONE launch: what `Decoder.beam` takes. At every step each
row -- the values given so far -- offers its likeliest continuations, and the likeliest of all rows' offers are the rows of the
next step (`parameterizations/lowrank/kernels/c/lowrank_beam.cuh`): a tree of continuations, as `Decoder.select` grows one a step a
call, without a launch or a word of the host's in between.

The steps are planned as the walk's (:mod:`.walk`), the values of the steps before standing where a draw would. A step's parameters
are the session's; or the priors of its sums are made in the same launch, a row a row, by a function of the model's own out of the
values its rows have just taken (:class:`StepFunction`).
"""

from __future__ import annotations

from typing import NamedTuple, Optional, Sequence

import torch

from . import walk


class Beam(NamedTuple):
    """What `Decoder.beam` found, `[B, steps, 32]` each: at every step its rows, the likeliest first -- the log-probability of the
    values so far given the evidence (-inf: a row of probability 0, or none: fewer continuations than rows asked for), the row of the
    step before they continue (0 at the first), the value of the step's own variable --; `rows`: how many a step has (what lies past
    them is not written)."""
    logp: torch.Tensor
    parent: torch.Tensor
    value: torch.Tensor
    rows: list


class StepFunction:
    """A model's own function inside the launch of `Decoder.beam`: the child log priors of a step's sums, a row's own, out of the
    value it has just taken. In CUDA, a `struct StepFunction` in a header of the model's, compiled into the kernel -- once a header,
    about a minute --; `lowrank_beam.cuh` says what is asked of it.

    header: the file's path.
    tensors, numbers: what it is given, up to 32 contiguous tensors on the device and 16 floats: a call's, replaced as they change.
    ctas: how many blocks of 256 threads each of its stages takes for the most rows a step has; a stage begins a step when the one
        before is done with it. All of them are on the device together with the kernel's own: there have to be as many processors.
    makes: `{step: [(node group, output, stage)]}`: which sums' priors a step makes, as which of its two outputs, written by which stage. They
        stand in the place of the prior the session was given; the low-rank factors stay the session's."""

    def __init__(self, header, tensors: Sequence[torch.Tensor], numbers: Sequence[float], ctas: Sequence[int], makes: dict):
        self.header, self.tensors, self.numbers, self.ctas, self.makes = str(header), list(tensors), [float(v) for v in numbers], list(ctas), makes


def grow(paths, x: torch.Tensor, order: Sequence[int], width: int, branch: int, allowed: Sequence[Optional[torch.Tensor]],
         function: Optional[StepFunction]) -> Optional[Beam]:
    """The `width` likeliest rows a step of the variables `order`, a row's `branch` likeliest continuations offered, of the values
    `allowed` marks (None: all); `x`: the evidence, `[B, variables]`, what is observed in some sample observed in all. None where
    the kernel does not take the variables. The session's messages are after it as they were."""
    makes, mod = {}, paths.mod
    if torch.cuda.is_current_stream_capturing():                          # (CTAs that wait for each other: not recorded in a CUDA graph)
        return None
    if function is not None:
        from pyjuice.parameterizations.lowrank.kernels.c import get_path_module
        mod, group = get_path_module(function.header), paths.decoder._group_of
        makes = {group[id(ns)]: (step, output, stage) for step, made in function.makes.items() for ns, output, stage in made}
    if not 0 < len(order) <= mod.ANSWERS or not 0 < width <= mod.BEAM_ROWS or not 0 < branch <= mod.BEAM_OFFERS:
        return None
    if x.size(0) > 1 and any(t.dim() == 3 and t.size(0) > 1 for given in paths.params.values() for t in given[0]):
        return None                                                       # (the samples' own factors, not the priors)
    p = walk.program(paths, order, mod, makes)
    if p is None or p.count < len(order):
        return None
    offers, keep, rows = [], [], 1
    for t in order:
        offers.append(min(branch, paths.shapes.target(t).cats))
        rows = min(width, rows * offers[-1])
        keep.append(rows)
    tensors, maps, omaps, smaps, zmaps = walk.handed(paths, p)
    miss = torch.zeros([1, x.size(1)], dtype = torch.bool, device = x.device).expand(x.size())
    every = torch.empty(0, dtype = torch.bool, device = x.device)
    out = p.walk.beam(tensors, maps, omaps, smaps, zmaps, x, miss, *paths.buffers, x.size(0), keep, offers,
                      [every if a is None else a for a in allowed], [(k, *makes[g]) for k, g in enumerate(p.sums) if g in makes],
                      [] if function is None else function.ctas, [] if function is None else function.tensors,
                      [] if function is None else function.numbers)
    return Beam(*(t.transpose(0, 1) for t in out), keep)

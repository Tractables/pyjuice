"""
Variables drawn one after the other, each from its conditional given those before, in ONE launch: what `Decoder.sample` takes
where the path kernels serve every one of them (:mod:`.paths`). A path kernel's answer is three short launches, most of whose
time is the way from one to the next and the reading of the sums' factors; here one cooperative launch goes through the answers
in a loop, over tables of scores made once (`parameterizations/lowrank/kernels/c/lowrank_walk.cuh`).

The answers' steps are the ones :class:`.paths.Paths` plans, call after call, with the evidence as the draws leave it: which
messages are valid, and what a draw makes stale, is known before anything is drawn. So a whole list of them is planned at once --
a :class:`_Program`, kept for calls that find the session's messages as valid as this one did.

Which lists: every variable's categories the children of its sum (at most 1,024: input nodes each certain of its own category), or
its input nodes' Categoricals over at most 1,024 categories; the samples read the same low-rank factors, each its own priors.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from .paths import PLANS_MOST, SMALL, WIDE
from .plan import INPUT, SUM

#: The walk serves where it can; off, the path kernels, an answer at a time
ENABLED = True

#: The most variables a launch draws; the most samples a call draws this way, and how many variables at most to an inner layer
#: group of the circuit: beyond, the sampler's walk from the root costs less -- MEASURED (RTX PRO 6000)
MOST, SAMPLES, LAYERS = 32, 512, 4


class _Program:
    """A list of answers as the kernel takes it (`walk`), and what a call hands it: `sums`, the groups whose tensors it reads, in
    order (a tuple: a table of the session's own); an answer's `starts`, the group whose stored outsides it begins at, `zs`, the
    one whose stored normalizers it reads -- and `reads`, those of the sums its steps read --, all only where they were stored
    before this launch; `beside`, the groups whose stored insides stand beside a step, a list a step (None: another kind of
    factor, or made in this launch); `made`, the groups whose insides, outsides and normalizers it stores; `count`, how many
    variables it draws, `last` the last of them; `after`, what is valid, missing and observed when that is drawn."""
    __slots__ = ("walk", "sums", "starts", "zs", "reads", "beside", "made", "count", "last", "after")


def _flags(paths) -> tuple:
    return tuple(a.copy() for a in (paths.in_ok, paths.out_ok, paths.empty, paths.seen))


def _set_flags(paths, flags) -> None:
    paths.in_ok, paths.out_ok, paths.empty, paths.seen = (a.copy() for a in flags)


class _Full(Exception):
    """An answer the kernel does not take, or has no room for."""


def _build(paths, order, mod, makes: dict) -> Optional[_Program]:
    """The program that gives the variables `order` values one after the other as the session stands, or as many of the first ones
    as the kernel takes (None: not one), the session's flags moved along. `makes`: the sum groups whose priors are made on the
    way (:mod:`.beam`): `{group: (by which answer, output, stage)}`."""
    walk = mod.Walk()
    p = _Program()
    p.walk, p.sums, p.starts, p.zs, p.reads, p.beside, p.made, p.last = walk, [], [], [], [], [], ({}, {}, {}), None
    at, last = {}, None                                                   # a group's sum in the program; the sum of the last step down
    for n, t in enumerate(order[:mod.ANSWERS]):
        kept = _flags(paths), dict(paths.at_z), len(p.beside), [dict(x) for x in p.made], len(p.reads)
        try:
            last = _answer(paths, mod, p, at, n, t, last, makes)
        except _Full:
            _set_flags(paths, kept[0])
            paths.at_z = kept[1]
            walk.cut(n)
            del p.starts[n:], p.zs[n:], p.beside[kept[2]:], p.reads[kept[4]:]
            p.made = tuple(kept[3])
            if n == 0:
                return None
            break
        paths.observe(np.array([t], dtype = np.int64), None)
    p.count, p.after = len(p.starts), _flags(paths)
    return p


def _answer(paths, mod, p: _Program, at: dict, k: int, t: int, last, makes: dict):
    """Variable `t`'s answer, the `k`-th, added to the program, `last` the sum of the step down before it (its sums still at hand)
    -> that of its own last one."""
    shapes, s, row, walk = paths.shapes, paths.s, paths.shapes.row, p.walk
    made_in, made_out, made_z = p.made

    def sum_of(key, spec, n):
        if key not in at:
            if len(at) == mod.SUMS or walk.tiles + -(-n // 64) > mod.TILES:
                raise _Full
            at[key] = walk.sum(spec if mod is paths.mod else mod.Sum(*spec.parts()))
            p.sums.append(key)
        return at[key]

    of = lambda g: sum_of(g, paths._kernel_sum(g, bool(paths.given[g])), shapes.sum(g).n)
    leaf_of = lambda target: sum_of((id(target.layer), target.first, target.n), _leaf_sum(paths, target), target.cats)
    steps, target = paths._steps(t, mod.BESIDES), shapes.target(t)
    if steps is None:
        raise _Full
    # ---- the wide sum above the target: its own sum where the children are the categories, else the input nodes' table
    if paths._table(target) is None:
        steps, wide = steps[:-1], steps[-1][1]
    elif target.cats <= WIDE and shapes.sum(steps[-1][1]).n <= SMALL:
        wide = None
    else:
        raise _Full
    # the wide sums whose variables are observed, or drawn: one read as the answer begins, that of the variable drawn last if it is
    # among them; the others by steps of their own
    ups = [x for x in steps if x[0] == "up" and shapes.sum(x[1]).n > SMALL]
    small = [x for x in steps if x not in ups]
    if walk.steps + len(steps) > mod.STEPS or walk.reads + len(ups) > mod.READS + 1 or any(shapes.sum(x[1]).n > SMALL for x in small):
        raise _Full
    var_of = {}
    for _, g in ups:
        (c, _), = shapes.sum(g).kids
        leaf = shapes.leaf(c)
        seen = None if leaf is None else shapes.target(leaf[0])
        if seen is None or seen.g != c or paths._table(seen) is not None:
            raise _Full
        var_of[g] = leaf[0]
    now = next((g for g in var_of if var_of[g] == p.last), next(iter(var_of), None))
    first = next((x[1] for x in small if x[0] == "down"), wide)
    start = None if first == s.root or first == last else first           # (its message at hand, or all 1)
    walk.answer(t, -1 if start is None else row[first], shapes.sum(first).M, made_out.get(start, -1))
    p.starts.append(None if start in made_out else start)
    zs, here, slots = None, {}, 0                                         # the insides at hand, by their slots (-1: the wide sum read first)

    def normalizers(g):
        """Whether this launch makes them, and else the group whose stored ones are read."""
        made = g not in paths.at_z
        if made:
            made_z[g] = k
            paths.at_z[g] = None
        return made, None if g in made_z else g

    # (a prior made on the way: of the wide sum above the step's own target, read at the next step; of sums gone down through)
    if any(g in makes and (g != now or makes[g][0] != k - 1) for g in var_of) or (wide in makes and makes[wide][0] != k) or \
            any(x[1] in makes and (x[0] == "up" or makes[x[1]][0] > k) for x in small):
        raise _Full
    if now is not None:
        made, zs = (False, None) if now in makes else normalizers(now)
        walk.seen(of(now), var_of[now], row[now], now not in makes, made)
        here[now] = -1
        made_in[now] = k
        paths.in_ok[now] = 1
    p.zs.append(zs)
    for x in steps:
        up, g = x[0] == "up", x[1]
        slot = slots % mod.SLOTS
        if g == now:
            continue
        if up and g in var_of:
            made, zs = normalizers(g)
            walk.read(of(g), var_of[g], row[g], True, made, slot)
            p.reads.append(zs)
            here = {c: i for c, i in here.items() if i != slot}
            here[g], slots = slot, slots + 1
            made_in[g] = k
            paths.in_ok[g] = 1
            continue
        f = shapes.sum(g)
        on = [c for c, _ in f.kids if not paths.empty[c] and (up or c != x[2])]
        out = row[g] if up else row[x[2]] if s.kind[x[2]] == SUM and x[2] != wide else -1
        walk.step(of(g), up, out, not up and g == last, slot)
        stored = []
        for c in on:
            nodes = paths.no_cols if c in f.straight else shapes.nodes_on_device(g, c)
            if s.kind[c] == INPUT and c not in here:
                var, _, layer = shapes.leaf(c)
                seen = shapes.target(var)
                if not here and seen is not None and seen.g == c and paths._table(seen) is not None and seen.cats <= WIDE:
                    walk.seen(leaf_of(seen), var, -1, False, False)       # (its table's column at the value, where a wide sum is read)
                    here[c] = -1
            stored.append(None)
            if walk.besides == mod.BESIDES:
                raise _Full
            if c in here:
                walk.beside(mod.HERE, nodes, 0, paths.no_cols, 0, here[c])
            elif s.kind[c] == INPUT:
                walk.beside(mod.SEEN, shapes.on_device(g, c), 0, layer.params, var, -1)
            else:
                walk.beside(mod.STORED, nodes, row[c], paths.no_cols, 0, made_in.get(c, -1))
                stored[-1] = None if c in made_in else c
        p.beside.append(stored)
        if up:
            here = {c: i for c, i in here.items() if i != slot}
            here[g], slots = slot, slots + 1
            made_in[g] = k
            paths.in_ok[g] = 1
        else:
            last = g
            if out >= 0:
                made_out[x[2]] = k
                paths.out_ok[x[2]] = 1
    p.last = t
    if wide is None:
        n = leaf_of(target)
    else:
        n = of(wide)
        if wide not in makes:
            made_z[wide] = k
            paths.at_z[wide] = None
    walk.above(n, -1 if wide is None else row[wide], wide is not None and wide not in makes)
    return last


def _leaf_sum(paths, target):
    """A variable's Categoricals `[nodes, categories]` as the kernels hold a sum without parameters given: one for the tied copies."""
    key = ("leaf sum", id(target.layer), target.first, target.n)
    if key not in paths.tables:
        table = paths._table(target)
        wide = torch.full([target.n, -(-target.cats // 4) * 4], -float("inf"), device = table.device)
        wide[:, :target.cats] = torch.log2(table)
        paths.tables[key] = paths.mod.Sum(wide, target.cats, [], False)
    return paths.tables[key]


def program(paths, order, mod, makes: dict) -> Optional[_Program]:
    """:func:`_build`'s, kept for calls that find the session's messages as valid as this one; the session's flags as they were."""
    key = (mod.__name__, tuple(order), tuple(sorted(makes.items())), paths.in_ok.tobytes(), paths.out_ok.tobytes(),
           paths.empty.tobytes(), paths.given.tobytes(), paths.seen.tobytes(), tuple(sorted(paths.at_z)))
    if key not in paths.plans:
        before, at_z = _flags(paths), dict(paths.at_z)
        if len(paths.plans) >= PLANS_MOST:
            paths.plans.clear()
        paths.plans[key] = _build(paths, order, mod, makes)
        _set_flags(paths, before)
        paths.at_z = at_z
    return paths.plans[key]


def handed(paths, p: _Program) -> tuple:
    """What a call hands a program beside its evidence: the tensors of its sums, their rows of them, and the columns the session's
    messages and normalizers are read from (`Walk`'s `ts`, `maps`, `omaps`, `smaps`, `zmaps`)."""
    dec, none = paths.decoder, paths.none
    since = lambda at: none if at == dec._time else dec._rows_since(at)
    tensors, maps, any_map = [], [], False
    for g in p.sums:
        given = None if isinstance(g, tuple) else paths.params.get(g)
        if given is None:
            maps += (none, none)
            continue
        given[1].refuse_written()
        tensors += given[0]
        by_row, own = dec._rows_of(given[1])
        any_map = any_map or by_row is not None or own is not None
        maps += (none if by_row is None else by_row, none if own is None else own)
    omaps = [none if g is None else since(paths.at_out[g]) for g in p.starts]
    zmaps = [none if g is None else since(paths.at_z[g]) for g in p.zs + p.reads]
    beside = [c for stored in p.beside for c in stored]
    smaps = [none if c is None else since(paths.at_in[c]) for c in beside] if any(c is not None for c in beside) else []
    return tensors, maps if any_map else [], omaps, smaps, zmaps


def draw(paths, order, x: torch.Tensor, miss: torch.Tensor, rng, keep: bool = False):
    """The variables `order`, or as many of the first ones as one launch holds, drawn one after the other into `x` -- `[B,
    variables]`, laid out row after row; its other variables the evidence as `paths` has it: what is observed in some sample is in
    all of them --, the `i`-th with the number `rng[i]`; `miss`: a mask that says so (false throughout). How many it drew, or with
    `keep` the conditionals each was drawn from (`[B, categories]` each); 0 or None where the kernel does not serve the first of
    them, and nothing is changed then. The session's flags after it are those after the draws one by one."""
    B, dec = x.size(0), paths.decoder
    if not ENABLED or torch.cuda.is_current_stream_capturing():           # (recorded in a CUDA graph: an answer at a time)
        return None if keep else 0
    for given in paths.params.values():                                   # (the samples' own factors, not the priors)
        if B > 1 and any(t.dim() == 3 and t.size(0) > 1 for t in given[0]):
            return None if keep else 0
    p = program(paths, order, paths.mod, {})
    if p is None:
        return None if keep else 0
    now = dec._time
    tensors, maps, omaps, smaps, zmaps = handed(paths, p)
    out = p.walk.run(tensors, maps, omaps, smaps, zmaps, x, miss, *paths.buffers, B, list(rng)[:p.count], keep)
    _set_flags(paths, p.after)
    for made, at in zip(p.made, (paths.at_in, paths.at_out, paths.at_z)):
        at.update(dict.fromkeys(made, now))
    return out if keep else p.count

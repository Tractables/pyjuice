"""
Sums over few columns, both directions, on a kernel of their own (``c/light_sum.cu``): one launch without a pre-pass, in exact fp32, that finds its rows and columns in the query's
tables on the device -- so a launch site can keep it (:mod:`pyjuice.utils.launches`) --, where the kernels for many columns take two to four launches and :func:`torch.mm` a chain of
them, laid out by the host. Of a small batch under a constraint most steps are such: between two observed tokens the automaton is in one state.
"""

from typing import Optional

import numpy as np
import torch

from pyjuice.utils import kernel_launcher
from pyjuice.utils.launches import on_device
from pyjuice.utils.util import host_cdiv

from .fused_cuda import _int32_dummy
from .tile_rules import _num_sms


#: A sum takes the light kernel up to this many multiply-adds (rows x terms x columns; 0: never). Measured on an RTX PRO 6000 over 64 to 2048 rows and terms and 1 to 200 columns, one step
#: after the other, us: 2.1 to 2.6 against the dense path's 6.8 up to 512 rows by 4 columns, 9.8 against 7.7 at 2^24, 22 against 17 at 2^25.7 -- where the dense path also takes the
#: host 20 us a step.
LIGHT_MOST = 1 << 24
#: ... of so many programs an SM at most: a program is 8 rows by a tile of columns, and reads its tables whatever the terms it has. The sums of a PD and of a gated HMM at batches of 16
#: (885 shapes), us: 2.8 against the fused Triton kernel's 6.3 at up to one an SM, 4.9 against 6.3 at three to four, 8.1 against 6.3 at six to eight.
LIGHT_PROGRAMS = 4
#: ... in tiles of 16 columns past so many, else of 4.
LIGHT_NARROW = 16
#: the rows a program computes (``ROWS`` in ``c/light_sum.cu``)
ROWS = 8


def _module():
    from ..c import get_light_module
    return get_light_module()


def tile(num_blocks: int, block: int, terms: int, entries: int, cols: int, td: bool, ext: bool, run: bool) -> Optional[int]:
    """The columns a tile of a light launch of ``num_blocks`` blocks of ``block`` rows over at most ``terms`` terms (``entries`` parent entries) and ``cols`` columns has, or None if the
    sum is not the light kernel's."""
    tn = 4 if cols <= LIGHT_NARROW else 16
    mod = _module()
    if mod is None or not num_blocks * (block * terms * cols) <= LIGHT_MOST or \
            not num_blocks * (host_cdiv(block, ROWS) * host_cdiv(cols, tn)) <= LIGHT_PROGRAMS * _num_sms(torch.device("cuda")):
        return None
    return tn if mod.smem(terms, entries, tn, td, ext, run) <= mod.smem_most() else None


def leave() -> None:
    """A step that is not the light kernel's, if its launch site is being recorded: run as it is, now and whenever its like comes (what it launches is laid out by the host)."""
    if kernel_launcher.RECORDING is not None:
        kernel_launcher.RECORDING.leave()


def _launch(num_blocks: int, td: bool, out0, out1, params, values, rows: tuple, sel, regions: dict, lanes, elem_first: int, elem_width: int, edges: tuple, gates: Optional[tuple], B: int,
            sizes: tuple, cols: int, tn: int) -> None:
    at, rreg, colreg, adds = rows
    cids, pids, par_ptr, par_nid, par_reg, t0 = edges
    dummy = _int32_dummy(params.device)
    scales, sstride, lz, lzstride, cells, ck, lc, gcbs, coff, reg_ivk, Bq, steps, by_lane, NG = gates if gates is not None else \
        (values, 0, values, 0, dummy, dummy, dummy, dummy, dummy, dummy, 1, 1, False, 1)
    perm, reg_perm, reg_live = (lanes.perm, lanes.reg_first, lanes.reg_live) if lanes is not None else (dummy,) * 3
    E, BS, RB, terms, entries = sizes
    _module().light_sum(num_blocks * host_cdiv(RB, ROWS), host_cdiv(cols, tn), td, out0, out1, params, values, at, rreg, colreg, dummy if adds is None else adds, dummy if sel is None else sel, regions["offset"], regions["width"],
                        regions["first"], regions["slots"], perm, reg_perm, reg_live, elem_first, elem_width, dummy if cids is None else cids, pids, dummy if par_ptr is None else par_ptr,
                        dummy if par_nid is None else par_nid, dummy if par_reg is None else par_reg, t0, scales, sstride, lz, lzstride, cells, ck, lc, gcbs, coff, reg_ivk, Bq, steps, B,
                        E, BS, RB, NG, terms, entries, tn, gates is not None, by_lane, lanes is not None, sel is not None, not td and cids is None)


def _gates_of(gated: dict, g: tuple, cells: tuple, node_gate: int) -> tuple:
    """A part's external parameters as the kernel takes them: ``g`` the last eight of :func:`~.steps.gate_launch`'s."""
    _, gstride, lz, lzstride, coff, reg_ivk, Bq, steps = g
    return (gated["minor"], 0 if gstride == 0 else gated["mstride"], lz, lzstride, *cells, coff, reg_ivk, Bq, steps, gated["lanes"] is not None, node_gate)


def _power(x: int) -> bool:
    return x > 0 and x & (x - 1) == 0


# ---------------------------------------------------------------------------------------------------------------- the fused path's node blocks

def forward(node_mars, element_mars, params, nids, cids, pids, nb_reg, regions: dict, elem_first: int, elem_width: int, B: int, block_size: int, max_cols: int, liveness, sel,
            num_blocks: int, gated: Optional[dict], g: Optional[tuple]) -> bool:
    """A fused forward launch (:func:`~.fused_forward.fused_sum`, no sum among its children; ``g``: its :func:`~.steps.gate_launch` arguments) on the light kernel, if it is one: whether
    it was launched."""
    NG = gated["node_gate"] if gated is not None else block_size
    if LIGHT_MOST == 0 or not _power(block_size) or (NG < block_size and NG % ROWS):       # (a program's rows in one node gate)
        return False
    E = cids.size(1)
    tn = tile(num_blocks, block_size, E, 0, max_cols, False, gated is not None, False)
    if tn is None:
        return False
    dummy = _int32_dummy(params.device)
    gates = None if gated is None else _gates_of(gated, g[3:], (g[0], g[2], dummy, dummy), min(NG, block_size))
    _launch(num_blocks, False, node_mars, node_mars, params, element_mars, (nids, nb_reg, nb_reg, None), sel, regions, liveness.lanes if liveness is not None else None, elem_first,
            elem_width, (cids, pids, None, None, None, 0), gates, B, (E, block_size, block_size, E, 0), max_cols, tn)
    return True


def top_down(element_flows, node_flows, params, tables: dict, regions: dict, elem_first: int, elem_width: int, B: int, block_size: int, cbs: int, max_cols: int, liveness, idx,
             num_blocks: int, gated: Optional[dict], gl: tuple) -> bool:
    """A fused top-down launch (:func:`~.fused_top_down.fused_sum_top_down`, ``num_blocks`` child blocks of ``cbs`` children; ``gl``: its :func:`~.steps.gate_launch` arguments past the
    edges') on the light kernel, if it is one: whether it was launched."""
    gt = tables["gate"] if gated is not None else None
    NG = gt["node_gate"] if gt is not None else block_size
    if LIGHT_MOST == 0 or not _power(block_size) or (gt is not None and cbs > 1 and not gt["uniform"].get(ROWS, False)):   # (a program's rows in one child gate)
        return False
    entries = tables["max_parents"]
    tn = tile(num_blocks, cbs, entries * block_size, entries, max_cols, True, gated is not None, False)
    if tn is None:
        return False
    gates = None if gated is None else _gates_of(gated, gl, (gt["row"], gt["ck"], gt["lc"], gt["cbs"]), min(NG, block_size))
    _launch(num_blocks, True, element_flows, node_flows, params, node_flows, (tables["cb_row"], tables["cb_reg"], tables["cb_ivreg"], tables["cb_add"]), idx, regions,
            liveness.lanes if liveness is not None else None, elem_first, elem_width, (None, tables["par_pid"], tables["par_ptr"], tables["par_nid"], tables["par_reg"], 0), gates, B,
            (0, block_size, cbs, entries * block_size, entries), max_cols, tn)
    return True


# ---------------------------------------------------------------------------------------------------------------- dense node blocks

def _kept(prog, way: str, of, make) -> tuple:
    """The tables of a dense run ``of`` the program's steps (one object, kept alive here with them) in direction ``way``, made at its first light launch and kept with the circuit's,
    whatever the automaton."""
    kept = prog.assembly.__dict__.setdefault("light_tables", {})
    hit = kept.get((way, id(of)))
    if hit is None or hit[0] is not of:
        hit = kept[way, id(of)] = (of, tuple(on_device([np.asarray(x, dtype = np.int64) for x in make()], prog.dev)))
    return hit[1]


def forward_run(prog, run: tuple, E: int, block_size: int, nodes, element_mars, params, regions: dict, elem_first: int, elem_width: int, B: int, cols: int, liveness) -> bool:
    """A dense forward run (``(region, first child row, node blocks, ..)``, see :func:`~.dense.dense_sum`; ``cols``: a bound on its columns) on the light kernel, if it is one: whether it
    was launched."""
    r, c0, blocks = run[:3]
    if LIGHT_MOST == 0 or not _power(block_size):
        return False
    tn = tile(len(blocks), block_size, E, 0, cols, False, False, True)
    if tn is None:
        return False
    rows, reg, pids = _kept(prog, "up", blocks, lambda: ([b[1] for b in blocks], [r] * len(blocks), [b[2] for b in blocks]))
    _launch(len(blocks), False, nodes, nodes, params, element_mars, (rows, reg, reg, None), None, regions, liveness.lanes if liveness is not None else None, elem_first, elem_width,
            (None, pids, None, None, None, c0), None, B, (E, block_size, block_size, E, 0), cols, tn)
    return True


def top_down_run(prog, run: tuple, block_size: int, element_flows, nodes, params, regions: dict, elem_first: int, elem_width: int, B: int, cols: int, liveness) -> bool:
    """A dense top-down run (``(region, first child row, E, piece, node blocks, key, add)``, see :func:`~.dense_top_down.dense_sum_top_down`), likewise: one block of children, its parents
    the node blocks."""
    r, c0, E, piece, blocks, _, add = run
    lo, hi = piece if piece is not None else (0, E)
    if LIGHT_MOST == 0 or not _power(block_size) or hi == lo:
        return False
    P = len(blocks)
    tn = tile(1, hi - lo, P * block_size, P, cols, True, False, False)
    if tn is None:
        return False
    row, element, reg, adds, ptr, nid, par_reg, pids = _kept(prog, "down", run, lambda: (
        [c0 + lo], [-1], [r], [int(bool(add))], [0, P], [b[1] for b in blocks], [r] * P, [b[2] + lo * block_size for b in blocks]))
    _launch(1, True, element_flows, element_flows, params, nodes, (row, element, reg, adds), None, regions, liveness.lanes if liveness is not None else None, elem_first, elem_width,
            (None, pids, ptr, nid, par_reg, 0), None, B, (0, block_size, hi - lo, P * block_size, P), cols, tn)
    return True

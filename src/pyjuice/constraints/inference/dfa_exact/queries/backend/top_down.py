"""
The lifted top-down pass: every sum node's TOP-DOWN value in ``node_flows`` (laid out as ``node_mars``), from the root
down -- the log of what ``p(C, e)`` multiplies the node's inside value by, over the positions outside its scope: its
log outside value, or pyjuice's top-down probability (:func:`~pyjuice.model.backend.eval_top_down_probs`) with the
evidence and the automaton's columns. The lifted circuit is a smooth, decomposable circuit (the PC times the
automaton's), so this is its backward pass, the pyjuice flow of a node being ``exp(node_mars + node_flows - log p(C,
e))``; the top-down value is kept rather than the flow because it depends only on the evidence outside the node's
scope, which a cache can key on.

Layer by layer from the top, mirroring :mod:`.forward`, over the tables of
:class:`~.top_down_program.TopDownProgram`:

* a sum layer gives its children (the products below) their top-down values: dense node blocks by the transposed
  matrix product on the parameter buffer's own weight views, the others by a child-major kernel over pyjuice's edge
  tables (:func:`~.sum.dense_sum_top_down`, :func:`~.sum.fused_sum_top_down`); the values go to
  ``element_flows`` -- ``element_mars``'s storage, whose product insides the pass never reads -- or, for a product
  that was a copy of a sum (aliased, never materialized), straight to that sum's rows;
* a product layer gives its children their top-down values from its own: the transposed contractions of
  :mod:`.prod_top_down`, reading the siblings' inside values (sum rows, or a fold's scratch row, which the
  layer's fold steps compute again first).
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import torch

from . import forward as F, native
from ...compiled.tables import _align
from ...kernels.common import SUM, tensor
from ...kernels.prod import run_products as products
from ...kernels.prod_top_down import run_top_down
from ...kernels.score import run_class_weights
from ...kernels.sum import (dense_sum_top_down, fill_dead_rows, fused_sum_top_down, light, narrow, per_sample_dense_sum_top_down, query_weights,
                            sample_spans, stacked_weights)



def run_backward(backend, bufs: dict, flows: dict, plan, x: torch.Tensor, missing: torch.Tensor,
                 obs_class: torch.Tensor, liveness, precision: str, visit: Optional[Callable[[int], None]] = None,
                 class_weights: Optional[dict] = None, masses = None, compact = None, gates: Optional[dict] = None):
    """
    The top-down values a query plan computes (``plan.top_down``, see :mod:`.plans`), after
    :func:`~.forward.run_forward` filled the inside values of ``bufs`` under ``plan``: the per-sample ones into
    ``flows["node_flows"]``, those kept once into ``prior_flows`` (:meth:`~.state.State.prior_flows`), for a batch
    of one. Products' values pass through ``flows["element_flows"]`` and the folds' through
    the layer's scratch rows (per sample, or a batch of one in the same rows).

    :param visit: None, or called with a product layer group's index once its products' top-down values are in
        ``element_flows`` (per sample, or for a batch of one where the plan keeps them once), before the next group's
        overwrite them: where the values of the products of the targets' inputs are read
    :param class_weights: None, or where the class weights of the target positions' input nodes go, every sample's
        (see :func:`~.score.run_class_weights`; the plan must be a scoring one, see :func:`~.query_plan.
        top_down_plan`)
    :param masses: the query's class masses (:class:`~...state.ClassMasses`) if its forward has them
        (:func:`~.forward.run_forward`'s), else None
    :param compact: None, or the query's :class:`~...kernels.compact.CompactLayout`: the per-sample values are compact
        (``flows`` laid out by it, see :meth:`~.state.State.flows`), the inside values too where it lays them out
        (``mars``, as ``bufs``)
    :param gates: None, or the gates of the query's gated sum layers (:func:`~.forward.gate_context`)
    """
    pc, prog, td = backend.pc, backend.program(), plan.top_down
    out = backend.top_down_program()
    B = x.size(0)
    lay = bufs["layout"]
    node_mars, element_mars = bufs["node_mars"], bufs["element_mars"]
    node_flows, element_flows = flows["node_flows"], flows["element_flows"]
    mars = compact if compact is not None and compact.mars is not None else None   # the inside values compact
    regions = dict(offset = lay["sum_offsets_t"], width = lay["sum_widths_t"], first = prog.reg_first,
                   slots = prog.reg_slots if mars is None else mars.lanes_t)   # the inside values'
    if compact is None:                                  # the per-sample top-down values', as wide as the inside ones
        fregions, f_offsets, f_widths, nbatch = regions, lay["sum_offsets"], lay["sum_widths"], B
    else:                                                # ... or compact: a batch of one whose "slots" are the lanes
        fregions = dict(offset = compact.offset_t, width = compact.width_t, first = prog.reg_first,
                        slots = compact.lanes_t)
        f_offsets, f_widths, nbatch = compact.offset, compact.width, 1
    prior = backend.state.prior_buffer() if plan.prior else None
    srcs = dict(mars = node_mars, offset = regions["offset"], width = regions["width"], reg_prior = plan.reg_prior)
    if prior is not None:
        srcs.update(mars = prior["mars"], offset = prior["offset_t"], width = prior["width_t"])
    pf = backend.state.prior_flows(td.once) if td.once.any() else None
    if pf is not None:                                   # where the values kept once go
        once = dict(offset = pf["offset_t"], width = pf["width_t"], first = prog.reg_first, slots = prog.reg_slots)
    dot, bf16 = F.PRECISIONS[precision], precision == "bf16"
    live = liveness.live if liveness is not None else None
    lanes = (liveness.lanes.perm, liveness.lanes.reg_first, liveness.lanes.reg_live) \
        if liveness is not None and compact is None else None
    exact = liveness is not None
    if masses is None:
        masses = backend.state.masses()
    prog.transitions(masses)
    stacks, kept = backend.state.weight_stacks()
    params = query_weights(backend.pc.params, stacks)   # fp32 (a kept copy where stored below fp32)
    frags = stacks if kept or bf16 else None

    r = prog.root_region                                 # the root: top-down value 0 (log 1) on its slot
    computed, root_once = td.root
    if computed:
        cols = B * prog.slots[r] if compact is None else int(compact.total[prog.reg_iv_all[r]])
        dest, offset, width, cols = (pf["flows"], pf["offset"][r], pf["width"][r], prog.slots[r]) if root_once else \
            (node_flows, int(f_offsets[r]), int(f_widths[r]), cols)
        base = offset + (prog.root_rows[0] - prog.firsts[r]) * width
        for row in range(prog.root_rows[1] - prog.root_rows[0]):
            dest[base + row * width:base + row * width + cols] = 0.0
    if td.dead is not None:                              # rows no launch writes, of the regions computed per sample
        dead_width = int(np.asarray(f_widths)[td.dead_regions].max())
        if dead_width > 0:
            fill_dead_rows(node_flows, td.dead, fregions, dead_width)

    calls = td.calls
    if calls is None:
        calls = td.calls = native.top_down_calls(prog, td)
    widths = F.scratch_widths(calls.temps, prog, B, mars)            # the folds' inside values'
    fwidths = F.scratch_widths(calls.temp_flows, prog, B, compact)   # ... and top-down values'
    temp, temp_flows = node_mars, node_mars              # (no scratch rows: never read)
    if widths:
        temp = backend.state.storage_view("product_scratch", max(num * widths[no] for no, num, _ in calls.temps))
        temp_flows = backend.state.storage_view("product_scratch_flows", max(num * fwidths[no] for no, num, _ in calls.temp_flows))
    G, T, elem_widths = len(backend.element_regions), len(prog.temp_slots), lay["element_widths"]        # the products' inside values' widths
    flow_widths = elem_widths if compact is None else compact.elem_width                                # ... and top-down values'

    def launch(call, asked, count):
        """One call of the pass (:class:`~.native.Calls`); ``asked``: None, or where a site being recorded says what it asks of the query's sizes; ``count``: None, or how many of
        its items the call runs, as such a site is to see it."""
        kind, prod_index, once_, *what = call
        elem_first, ew = backend.element_regions[prod_index][0], flow_widths[prod_index]
        layout, inner, weights = compact, mars, class_weights
        if asked is not None:
            asked.append((native.WIDTHS, [prod_index if kind == "fold" else G + prod_index], None))
            layout = None if compact is None else native.Asked(compact, asked)
            inner = None if mars is None else layout
            if kind == "weights":
                weights = dict(class_weights, rows = native.AskedRows(class_weights["rows"], asked))
        if kind == "dense":
            block_size, runs = what
            _dense(runs, once_, block_size, elem_first, ew, layout)
        elif kind == "fused":
            block_size, cbs, tables, idx = what
            _fused(tables, idx, once_, block_size, cbs, elem_first, ew, layout, count)
        else:
            tw = fw = 0
            if what[-1] is not None:                     # the layer's scratch rows
                tw, fw = widths[what[-1]], fwidths[what[-1]]
                if asked is not None:
                    asked += [(native.WIDTHS, [2 * G + what[-1]], None), (native.WIDTHS, [2 * G + T + what[-1]], None)]
            if kind == "fold":                           # the folds' inside values, for a batch of one, or per sample
                stage = [[(what[0], what[1] if count is None else what[1].counted(count))]]
                if once_:
                    products(stage, (temp, tw), prog, regions, element_mars, node_mars, masses, prog.no_evidence, None, elem_first, elem_widths[prod_index], 1, srcs, exact = True,
                             sizes = td.fold_sizes)
                else:
                    products(stage, (temp, tw), prog, regions, element_mars, node_mars, masses, obs_class, live, elem_first, elem_widths[prod_index], B, srcs, exact = exact,
                             compact = inner, sizes = td.fold_sizes)
            elif kind == "down" and once_:
                run_top_down([(what[0], what[1])], (temp, tw), prog, once, element_flows, temp_flows, pf["flows"], node_mars, masses, prog.no_evidence, None, elem_first, ew, 1, srcs,
                             out.skip, True, td.once_iv, tflow_width = fw, count = count)
            elif kind == "down":
                run_top_down([(what[0], what[1])], (temp, tw), prog, fregions, element_flows, temp_flows, node_flows, node_mars, masses, obs_class, live, elem_first, ew, B, srcs, out.skip,
                             exact, td.once_iv, lanes = lanes, compact = layout, tflow_width = fw, inside_regions = regions, inside = mars is not None,
                             allowed = liveness.allowed if liveness is not None else None, count = count)
            elif weights is not None:
                run_class_weights([tuple(what[:3])], weights, prog, (temp, tw), element_flows, temp_flows, node_mars, liveness, elem_first, ew, B, srcs, td.once_iv, regions,
                                  compact = layout, tflow_width = fw, inside = mars is not None)

    def _dense(runs, once_, block_size, elem_first, ew, layout):
        """A sum layer's dense runs, once or per sample: over few columns a light launch each (:mod:`...kernels.sum.light`)."""
        nf, nb = (pf["flows"], 1) if once_ else (node_flows, nbatch)
        offsets, rwidths = (pf["offset"], pf["width"]) if once_ else (f_offsets, f_widths)
        for run in runs:
            r, c0, E, piece, blocks, key, add = run
            pruned = liveness if not once_ and compact is None else None
            most = nb * prog.slots[r] if once_ or compact is None else layout.lanes([prog.reg_iv_all[r]])
            if most == 0:
                continue
            if light.top_down_run(prog, run, block_size, element_flows, nf, params, once if once_ else fregions, elem_first, ew, nb, most, pruned):
                continue
            light.leave()
            ncols = nb * prog.slots[r]
            cols = None
            if not once_ and compact is not None:        # a compact row's lanes, in order
                ncols = int(compact.total[prog.reg_iv_all[r]])
                if ncols == 0:
                    continue
                ident = compact.identity(ncols)
                cols = (ident, ident, ncols)
            elif not once_ and liveness is not None and \
                    F.prune_dense(ncols, liveness.lanes.num_live(prog.reg_iv_host[r])):
                cols = liveness.lanes.segment(prog.reg_iv_host[r], ncols)
            stacked = None
            width_ = cols[2] if cols is not None else ncols
            if key is not None and width_ <= F.STACK_MAX_COLUMNS[precision] and \
                    (kept or prog.stack_uses[key] > 1):
                if key not in stacks:
                    stacks[key] = stacked_weights(params, key[2], key[0], block_size)
                stacked = stacks[key]
            dense_sum_top_down(element_flows, nf, params, blocks, E, block_size,
                              (int(offsets[r]), int(rwidths[r]), prog.firsts[r]), c0, elem_first, ew,
                              ncols, dot, add, live = cols, stacked = stacked, piece = piece,
                              bf16 = bf16, copies = stacks)

    def _fused(tables, idx, once_, block_size, cbs, elem_first, ew, layout, count):
        """A sum layer's fused child blocks of one size, once or per sample."""
        nf, regs, nb = (pf["flows"], once, 1) if once_ else (node_flows, fregions, nbatch)
        max_cols = layout.lanes(tables["host"]["ivs"]) if not once_ and compact is not None else \
            nb * prog.td_slots[tables["number"]]         # (its regions' most)
        if max_cols == 0:
            return
        gated = F.part_gates(gates, tables["gate"], None if once_ else layout, prog, once_)
        dense = tables.get("dense")
        if dense is not None and gated is not None and not once_ and compact is not None and \
                idx is None and dot == "tf32":           # one dense run: by sample?
            r, shared = dense["run"]["reg"], gated["gstride"] == 0
            iv = int(prog.reg_iv_all[r])
            if not narrow(layout, iv, shared):
                ncols = int(compact.total[iv])
                per_sample_dense_sum_top_down(element_flows, nf, params, dense,
                                              (int(f_offsets[r]), int(f_widths[r]), prog.firsts[r]),
                                              elem_first, ew, ncols, dot, gated, sample_spans(compact, iv, ncols, shared),
                                              compact.identity(ncols), bf16 = bf16)
                return
        fused_sum_top_down(element_flows, nf, params, tables, regs, elem_first, ew, nb,
                          block_size, cbs, max_cols = max_cols, precision = dot,
                          liveness = liveness if not once_ and compact is None else None,
                          idx = tensor(idx), gated = gated, frags = frags, bf16 = bf16, count = count)

    if visit is not None:                                # (a step at a time, the ones that run nothing too)
        at = 0
        for si, (kind, prod_index, _) in enumerate(td.steps):
            while at < len(calls) and calls.step[at] == si:
                launch(calls.call(at), None, None)
                at += 1
            if kind == "sum":
                visit(prod_index)
    else:
        sites = native.sites_for(prog, native.flags("down", prog, precision, frags, compact, masses, gates, mars is not None, class_weights is not None,
                                                    class_weights is not None and class_weights.get("sets") is not None))
        tables = None
        if sites is not None:
            tables = native.sizes(compact, native.widths(G, T, elem_widths, flow_widths, widths, fwidths), None if class_weights is None else class_weights["rows"], None)

            lists = liveness.lists() if liveness is not None and compact is None and class_weights is not None else None   # (a class weight's: made ahead of the passes)

        def given():
            """The tensors of :data:`~.native.SLOTS`."""
            return (node_mars, element_mars, temp, regions["offset"], regions["width"], None if mars is None else regions["slots"],
                     node_flows, element_flows, temp_flows, fregions["offset"], fregions["width"], None if compact is None else fregions["slots"],
                     srcs["mars"], srcs["offset"], srcs["width"], srcs["reg_prior"], *((None,) * 3 if pf is None else (pf["flows"], pf["offset_t"], pf["width_t"])), td.once_iv,
                     obs_class, live, *(lanes or (None,) * 3), *native.layout_slots(compact, lists), None if liveness is None else liveness.allowed, *native.list_slots(None),
                     *native.mass_slots(prog, masses), *native.gate_slots(gates), params, *native.copies(stacks), *native.weight_slots(class_weights), *native.scratch_slots(prog))
        native.run(sites, calls, mars, tables, given, launch)
    if pf is not None:
        pf["valid"] |= td.todo

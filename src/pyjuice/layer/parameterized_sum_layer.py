from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from pyjuice.nodes import ParameterizedSumNodes
from pyjuice.utils import launch_plans
from pyjuice.utils.c import launch_bind
from pyjuice.utils.launch_plans import LaunchPlans
from pyjuice.utils.parameter_list import FastParamList
from . import deferred_par

# (a backward's context where it records no launch plan: one, reused -- `nullcontext` keeps no state)
_NULL_CONTEXT = contextlib.nullcontext()
# (the standard backward's hooks a parameterization may set for a call, all unset after it)
_NO_BW_HOOKS = dict(_ext_bw_ele_hook = None, _ext_bw_par_hook = None, _ext_bw_par_sb_hook = None,
                    _ext_bw_par_triton_hook = None)
from .sum_layer import SumLayer
from .fused_children import form_elements, form_elements_again, form_elements_source, scatter_flows


# Forward kwarg carrying the per-sample external tensors, keyed by `ns` instance:
#   `pc(x, sum_external_params = {ns: tensors})`
EXTERNAL_PARAMS_KWARG = "sum_external_params"

# Backward kwarg carrying the buffers the per-sample gradients are accumulated into:
#   `pc.backward(x, sum_external_params_grad = {ns: grad_tensors})`
EXTERNAL_PARAMS_GRAD_KWARG = "sum_external_params_grad"

# Forward kwarg mapping each row of the batch to the row of the external tensors it reads (the tensors then have a batch
# of their own; `SumParameterization.takes_external_rows`):
#   `pc(x, external_params = {...}, external_params_rows = rows)`
EXTERNAL_PARAMS_ROWS_KWARG = "external_params_rows"

# Forward kwarg (a draw's and a decoder session's too): the log masses of the children of the sum nodes registered to be
# weighed by them, where the caller has them already (`TensorCircuit.register_child_mass`):
#   `pc(x, external_params = {...}, child_mass = {target: log_mass})`
CHILD_MASS_KWARG = "child_mass"

# Backward kwarg (private: `pc(..., differentiable = True)`'s, with `external_params_rows`) -- one sign a sample: the
# gradient destinations then have the external tensors' batch, each sample's gradient added into the row it read times
# its sign (the destinations' `fold`; `SumParameterization.takes_external_rows`)
EXTERNAL_PARAMS_GRAD_SIGNS_KWARG = "_external_params_grad_signs"

# Backward kwarg (private: `pc(..., differentiable = True)`'s, where its backward takes parameter flows) -- one sign a
# sample, its upstream weight's (the backward runs at |w|): a parameterization that keeps a denominator statistic adds a
# negative sample's statistics with their phases exchanged -- its F+ into F-, its F- into F+ -- so that F+ - F- is the
# gradient of the signed sum and both stay counts (`LowRank`'s "exp_sum" passes; `SumParameterization.takes_ll_signs`)
LL_SIGNS_KWARG = "_ll_signs"

# Query kwarg (private: `juice.queries.conditional`'s and `juice.queries.sample`'s) -- a dict an inner layer's pass
# records into what an input layer's read-out or draw needs of it, keyed as the two agree (`LowRank(top_k)`: a reading
# sum's posterior counts of its leaf's slots, `SumParameterization.input_conditional`; the slot its draw took,
# `SumParameterization.input_sample`); the sampler's also holds `"conditional"`
QUERY_RECORDS_KWARG = "_query_records"

# The flat staging buffer the views point into, supplied by the PC so that kernels spanning several
# nodes can address it directly instead of taking one pointer per node
EXTERNAL_PARAMS_BUFFER_KWARG = "sum_external_params_buffer"
EXTERNAL_PARAMS_GRAD_BUFFER_KWARG = "sum_external_params_grad_buffer"


class ExternalNodeInfo():
    """
    Compiled, per-`ns` metadata for the external-parameter kernels.

    A `SumLayer` compiles its nodes into *partitions* keyed by edge count, which is the layout the
    shared-parameter kernels want but not the one an external parameterization is indexed by: the
    caller supplies tensors laid out against the node's own `edge_ids`. This carries the translation.
    An edge block here is one column of `ns.edge_ids`, i.e. one `block_size x ch_block_size` tile of
    shared parameters, and axis order matches `ns.edge_ids` exactly, so external tensor axis `e`
    always refers to `ns.edge_ids[:, e]`.

    This is also where a parameterization's *own* compile-time tensors are reached from: whatever it
    registers through :func:`ParameterizedSumLayer.register_parameterization_buffers` becomes an attribute
    here alongside the generic ones, so a kernel only ever needs the `ns_info` it is handed.

    Attributes:
        `ns`:               the nodes this describes
        `ns_idx`:           index of `ns` within `layer.nodes`
        `nid_start`:        global node id of the node block `ns.edge_ids[0] == 0`
        `nid_end`:          one past the global node id of this `ns`'s last node
        `num_node_blocks`:  number of node blocks of `ns`
        `num_edge_blocks`:  number of edge blocks of `ns` (`ns.edge_ids.size(1)`)
        `block_size`:       number of nodes per node block
        `ch_block_size`:    number of child nodes per child block
        `max_n_eblks`:      largest number of edge blocks incident to one node block

    Registered buffers (generic, always present):
        `par_nids`:         [num_edge_blocks] global node id of the first node of each edge block's
                            parent block
        `ch_eids`:          [num_edge_blocks] global element id of the first element of each edge
                            block's child block
        `eblk_ids`:         [num_edge_blocks] edge block ids, grouped by parent block
        `par_ptr`:          [num_node_blocks + 1] offsets into `eblk_ids`, so the edge blocks of node
                            block `i` are `eblk_ids[par_ptr[i]:par_ptr[i+1]]`
    """

    def __init__(self, ns, ns_idx: int) -> None:

        self.ns = ns
        self.ns_idx = ns_idx

        self.nid_start = ns._output_ind_range[0]
        self.nid_end = ns._output_ind_range[1]

        self.num_node_blocks = ns.num_node_blocks
        self.num_edge_blocks = ns.edge_ids.size(1)
        self.block_size = ns.block_size
        self.ch_block_size = ns.ch_block_size

        self.max_n_eblks = int(torch.bincount(ns.edge_ids[0,:], minlength = ns.num_node_blocks).max())

        # Names of the buffers attached by `ParameterizedSumLayer.register_parameterization_buffers`
        self.buffer_names = []

    def __repr__(self):
        return f"ExternalNodeInfo(nid_range=({self.nid_start}, {self.nid_end}), " \
               f"num_node_blocks={self.num_node_blocks}, num_edge_blocks={self.num_edge_blocks}, " \
               f"block_size={self.block_size}, ch_block_size={self.ch_block_size}, " \
               f"buffers={self.buffer_names})"


class GroupSlice:
    """A node's tensors staged in place as slices of its external-parameter group's concatenated tensors -- made into
    views where first read (`StagedExternalParams`): the group's `key`, the node's place among the group's members
    (`index`), and along each of its tensors' group axis (dim 1) where its slice `starts` and how far it extends
    (`sizes`); every member's extents (`all_sizes`, a tensor's list each). Static: kept per group and batch size."""
    __slots__ = ("key", "index", "starts", "sizes", "all_sizes")

    def __init__(self, key, index, starts, sizes, all_sizes):
        self.key, self.index, self.starts, self.sizes, self.all_sizes = key, index, tuple(starts), tuple(sizes), all_sizes


_ABSENT = object()


class StagedExternalParams(dict):
    """
    An `{ns: tensors}` mapping whose tensors are views into the PC's external-parameter staging
    buffer, i.e. already validated, contiguous and correctly placed.

    Layers use the type as the marker that re-validation is unnecessary -- the per-call checks would
    otherwise run over every tensor of every node on every forward and backward.

    A mapping of GRADIENT destinations handed over `fresh` was not zeroed: every node's parameterization
    initializes what it writes (:func:`SumParameterization.initializes_grads`). A destination's first writer
    in the backward claims it (:func:`claim`) and then writes every element of it rather than adding; one
    that adds zeroes it first (:func:`init_grads`). The circuit zeroes, at the backward's end, the
    destinations no writer claimed.

    A mapping of gradient destinations with a `fold` -- `(rows [B], signs [B])`, the private fold of
    `EXTERNAL_PARAMS_GRAD_SIGNS_KWARG` -- has the external tensors' own batch: a writer adds each sample's gradient into
    the row it read (`rows[b]`) times its multiplier -- its sign; with a differentiable call's `param_flows_weights`, its
    upstream gradient over the weight its flows were taken at -- (the parameterizations that read through the map,
    :func:`SumParameterization.takes_external_rows`, write it so).
    """
    fresh = False
    fold = None
    #: The nodes whose tensors no launch a CUDA graph captures reads where they lie, this call: their
    #: parameterization's captured launches read the tensors' addresses from device arguments it rewrote eagerly
    #: before the pass, or read them not at all -- keyed in a graph by their layout, not their address
    #: (`TensorCircuit._graph_key_options`). Marked a call by the parameterization (`LowRank(top_k)`'s leaf pass:
    #: `lowrank/top_k_stack.repoint`); none by default.
    rebound = frozenset()
    #: With :attr:`rebound`, what a graph's key holds of those nodes instead of their tensors, set with them: what
    #: makes the captured launches' arguments this call's (`LowRank(top_k)`: the persistent stacks that took this call's
    #: tensors -- kept while a graph that baked them lives, their identities its own --, the nodes marked).
    rebound_key = None
    #: The groups staged in place whole, by key: their tensors this call. Their nodes' entries are `GroupSlice`s until
    #: read -- a node's views made then (`__getitem__`, `get`, `items`, `values`): its own for a group's first few
    #: reads, after them every member's at once, by one split a tensor (one view a call is ~1 us, a split's ~0.4 us a
    #: view) --, so a call makes the views it reads (MEASURED, the Codpula head at 2 samples: 157 views a forward, 66
    #: us of its host time, read by no kernel's launch); :func:`group_slice` reads an entry without making any (a
    #: parameterization whose launches read the groups).
    group_cats = None
    #: Of a forward's mapping, the child masses its tensors were given with: `[(link, log masses [B, children])]`
    #: (`TensorCircuit.register_child_mass`)
    child_masses = ()
    #: Of a backward's gradient destinations, what the gradient through those masses adds to a node's: `{node: [MassTerm]}`
    #: (`SumParameterization.gives_node_mass`)
    child_mass_terms = None
    #: A group's reads one by one before the rest of it is made at once
    GROUP_READS_ALONE = 3

    def _made(self, ns, value):
        if type(value) is not GroupSlice:
            return value
        key, cats = value.key, self.group_cats[value.key]
        reads = self.__dict__.setdefault("_group_reads", {})
        reads[key] = reads.get(key, 0) + 1
        if reads[key] <= self.GROUP_READS_ALONE:
            made = tuple(t.narrow(1, s, n) for t, s, n in zip(cats, value.starts, value.sizes))
            dict.__setitem__(self, ns, made)
            return made
        splits = [torch.split(t, sizes, dim = 1) for t, sizes in zip(cats, value.all_sizes)]
        for other, entry in list(dict.items(self)):
            if type(entry) is GroupSlice and entry.key == key:
                dict.__setitem__(self, other, tuple(sp[entry.index] for sp in splits))
        return dict.__getitem__(self, ns)

    def __getitem__(self, ns):
        return self._made(ns, dict.__getitem__(self, ns))

    def get(self, ns, default = None):
        value = dict.get(self, ns, _ABSENT)
        return default if value is _ABSENT else self._made(ns, value)

    def items(self):
        return [(ns, self._made(ns, value)) for ns, value in list(dict.items(self))]

    def values(self):
        return [self._made(ns, value) for ns, value in list(dict.items(self))]

    def pop(self, ns, *default):
        if dict.__contains__(self, ns):
            value = self[ns]
            dict.__delitem__(self, ns)
            return value
        if default:
            return default[0]
        raise KeyError(ns)

    def popitem(self):
        ns = next(reversed(dict.keys(self)))
        return ns, self.pop(ns)

    def setdefault(self, ns, default = None):
        if dict.__contains__(self, ns):
            return self[ns]
        dict.__setitem__(self, ns, default)
        return default

    def copy(self):
        """A plain dict of the entries, every one made (`dict.copy`'s type)."""
        return {ns: value for ns, value in self.items()}

    def group_slice(self, ns):
        """`(the group's tensors, its GroupSlice)` of a node staged in place with its group and not read yet, else
        None -- nothing made."""
        value = dict.get(self, ns)
        return (self.group_cats[value.key], value) if type(value) is GroupSlice else None

    def claim(self, tensors) -> bool:
        """Whether the caller is the first writer, in this backward, of the destination `tensors` (a node's
        gradient tensors from this mapping; nodes sharing a destination share the tuple) -- marked claimed
        now. Always False where the mapping is not `fresh` (zeroed: add into it)."""
        if not self.fresh or tensors is None:
            return False
        claimed = self.__dict__.setdefault("claimed", set())
        if id(tensors) in claimed:
            return False
        claimed.add(id(tensors))
        return True

    def init_grads(self, tensors) -> None:
        """For a writer that ADDS into the destination `tensors`: zeroed where it is their first (`claim`)."""
        if self.claim(tensors):
            torch._foreach_zero_(list(tensors))


def tensor_version(t: torch.Tensor) -> Optional[int]:
    """`t`'s version counter (`Tensor._version`: what an in-place write to it or to a view of it moves), None where it has
    none -- a tensor made under `torch.inference_mode`, whose in-place writes cannot be told."""
    return None if t.is_inference() else t._version


def tensor_versions(entries: Iterable) -> list:
    """:func:`tensor_version` of every tensor of ``entries``, one after the other: an entry is a tensor, or a tuple or a list
    of tensors (None: for something that is no tensor either). In one call where `pyjuice.utils.c` is built."""
    entries, native = tuple(entries), launch_bind()
    versions = native.versions(entries) if native is not None and hasattr(native, "versions") else None
    if versions is None:
        each = [t for e in entries for t in (e if isinstance(e, (tuple, list)) else (e,))]
        versions = [tensor_version(t) if torch.is_tensor(t) else None for t in each]
    return versions


def slot_shapes(ns, parameterization, batch_size: int, call_batch: Optional[int] = None) -> Tuple:
    """`parameterization.tensor_shapes(ns, batch_size)`, the slots it reads by sample (`per_sample_slots`) at
    `call_batch` where that is given: the call's batch, where `external_params_rows` maps the samples onto the others'
    rows (their batch `batch_size`)."""
    shapes = parameterization.tensor_shapes(ns, batch_size)
    if call_batch is None or call_batch == batch_size:
        return shapes
    own = parameterization.per_sample_slots(ns)
    return tuple(((call_batch,) + tuple(sh[1:])) if slot in own else sh for slot, sh in enumerate(shapes))


def validate_external_tensors(ns, parameterization, tensors: Any, batch_size: int, device,
                              require_contiguous: bool = True, call_batch: Optional[int] = None) -> Tuple:
    """
    Check externally supplied tensors against the layout the parameterization declares.

    Driven entirely by `parameterization.tensor_shapes`, so it holds for any parameterization without
    the layer knowing what the tensors mean.

    :param require_contiguous: whether the tensors must already be contiguous. False when they are
                               about to be *copied* into the staging buffer, which handles arbitrary
                               strides -- so the caller may hand over slices of whatever their own
                               head produced without paying for a `.contiguous()` per node.
    :param call_batch: the call's batch where the tensors are read through a map of rows (`batch_size` then the
                       map's tensors'): the slots read by sample have it (`slot_shapes`)
    """
    # The declared shapes are a function of the node and the batch size: computed once per pair (~1-2 us a call, and
    # every forward and backward validates each node's tensors), cached on the parameterization next to the node.
    shape_cache = parameterization.__dict__.setdefault("_tensor_shapes_cache", {})
    hit = shape_cache.get((id(ns), batch_size, call_batch))
    if hit is not None and hit[0] is ns:
        shapes = hit[1]
    else:
        shapes = slot_shapes(ns, parameterization, batch_size, call_batch)
        if len(shape_cache) >= 256:
            shape_cache.clear()
        shape_cache[(id(ns), batch_size, call_batch)] = (ns, shapes)

    if torch.is_tensor(tensors):
        tensors = (tensors,)

    assert isinstance(tensors, (tuple, list)), \
        f"External parameters of `{parameterization.get_signature()}` should be given as a tuple of " \
        f"{len(shapes)} tensors, got {type(tensors)}."
    assert len(tensors) == len(shapes), \
        f"`{parameterization.get_signature()}` expects {len(shapes)} external tensors, got {len(tensors)}."

    for idx, (tensor, shape) in enumerate(zip(tensors, shapes)):
        assert torch.is_tensor(tensor), f"External tensor {idx} should be a `torch.Tensor`."
        assert tuple(tensor.size()) == tuple(shape), \
            f"External tensor {idx} should be of shape {tuple(shape)}, got {tuple(tensor.size())}."
        assert tensor.dtype == torch.float32 or tensor.dtype in parameterization.external_dtypes(ns), \
            f"External tensor {idx} should be of dtype " \
            f"{' or '.join(f'`{d}`' for d in parameterization.external_dtypes(ns))}, got {tensor.dtype}."
        if require_contiguous:
            assert tensor.is_contiguous(), f"External tensor {idx} should be contiguous."
        assert tensor.device == device, \
            f"External tensor {idx} is on {tensor.device}, but the PC's buffers are on {device}."

    return tuple(tensors)


class ParameterizedSumLayer(SumLayer):
    """
    A sum layer of :class:`~pyjuice.nodes.ParameterizedSumNodes`, externally parameterized: its effective
    parameters are the shared parameters modified, by the rule of the nodes' parameterization, by per-sample
    tensors -- the external parameters -- supplied at call time (`sum_external_params`).

    Compilation is inherited from :class:`~pyjuice.layer.SumLayer` unchanged -- the edge partitions,
    `nids` / `cids` / `pids` and the shared-parameter kernels are exactly those of a standard sum
    layer. What this class adds is the translation between the compiled layout and the caller's
    per-`ns` layout (:class:`ExternalNodeInfo`), and the hooks that hand control to the node's
    :class:`~pyjuice.parameterizations.SumParameterization` descriptor at the three points where an
    external parameterization has to act:

    * after the shared forward, to turn the shared-parameter node values into the effective ones;
    * before the shared backward, to put `node_mars` into whatever form makes the *standard* kernels
      compute the shared component's flows; and
    * after it, to add the external contribution to the child flows, write the per-sample gradients,
      and undo anything the pre-hook changed.

    Ancestral sampling is handed over the same way, through :func:`sample_layer`, with the one
    difference that the descriptor REPLACES the standard draw rather than correcting it -- a
    categorical draw already made under the shared parameters cannot be corrected after the fact.

    All the nodes of one layer share a parameterization signature (that is what compilation groups them by),
    so exactly one descriptor -- and one set of kernels -- applies to the whole layer. The standard
    sum-layer kernels are never branched on.

    When no external tensors are supplied for any of this layer's nodes, the layer behaves exactly as
    a plain `SumLayer`: the hooks are skipped entirely.
    """

    def __init__(self, nodes: Sequence[ParameterizedSumNodes], *args, **kwargs) -> None:

        super(ParameterizedSumLayer, self).__init__(nodes, *args, **kwargs)

        for ns in self.nodes:
            assert isinstance(ns, ParameterizedSumNodes), \
                f"`ParameterizedSumLayer` only accepts `ParameterizedSumNodes`, got {type(ns)}."

        signatures = set([ns.get_parameterization_signature() for ns in self.nodes])
        assert len(signatures) == 1, \
            f"All nodes of a `ParameterizedSumLayer` must share one parameterization signature, got {signatures}."

        # One descriptor governs the whole layer. It is stateless configuration, and the signature it
        # is grouped by covers everything the kernels specialize on, so any node's descriptor will do.
        self.parameterization = self.nodes[0].parameterization
        self.parameterization_signature = signatures.pop()

        self._compile_external_node_info()

        # Compile-time preparation specific to the parameterization. It registers whatever tensors its
        # kernels need through `register_parameterization_buffers` / `register_parameterization_buffer`, so they are
        # owned and moved by this layer rather than by the (shared, stateless) descriptor.
        self.parameterization.compile(self)

    @property
    def requests_denom_param_flows(self) -> bool:
        """Delegated to the descriptor: a gated M-step may need the denominator flow `F-`."""
        return self.parameterization.requests_denom_param_flows

    @property
    def cuda_graph_safe(self) -> bool:
        """Delegated to the descriptor: only a parameterization that declares it is captured."""
        return self.parameterization.cuda_graph_safe

    def cuda_graph_safe_call(self, kind: str, batch_size: int, options: dict) -> bool:
        """Delegated to the descriptor (:func:`SumParameterization.cuda_graph_safe_call`)."""
        return self.parameterization.cuda_graph_safe_call(self, kind, batch_size, options)

    def cuda_graph_state(self):
        """Delegated to the descriptor, which owns what its forward hands to its backward."""
        return self.parameterization.cuda_graph_state(self)

    def restore_cuda_graph_state(self, state) -> None:
        self.parameterization.restore_cuda_graph_state(self, state)

    def _drop_device_caches(self) -> None:
        """The sum layer's own, and every parameterization's of the layer's node groups."""
        super()._drop_device_caches()
        for name in ("_bk_stream_parts_g", "_bk_par_deferred_g", "_bk_fusion_ready_g", "_settled_forward",
                     "_settled_backward"):
            self.__dict__.pop(name, None)
        for params in {id(ns.parameterization): ns.parameterization for ns in self.nodes}.values():
            params.drop_device_caches(self)

    def assign_denom_flow_offsets(self, base: int) -> int:
        """
        Carve this layer's slices out of the PC's denominator flow buffer, starting at `base`, and
        return the next free offset.

        Called once at compile time by the PC, which lays the layers out end to end so the whole
        denominator is ONE flat tensor -- that is what lets `init_param_flows` scale it and
        `sync_param_flows` all-reduce it with a single op, exactly as for `param_flows`. The sizes come
        from the descriptor (:func:`SumParameterization.denom_flow_sizes`), which owns the layout inside
        each slice; the layer only owns where the slices sit. Leaves `self.denom_flow_slices` --
        `(offset, size)` per forward partition -- for the descriptor's kernels to slice with.
        """
        sizes = list(self.parameterization.denom_flow_sizes(self))
        assert len(sizes) == self.num_fw_partitions, \
            f"`denom_flow_sizes` returned {len(sizes)} sizes for {self.num_fw_partitions} forward " \
            f"partitions of {self}."

        self.denom_flow_slices = []
        for size in sizes:
            self.denom_flow_slices.append((base, int(size)))
            base += int(size)

        return base

    def register_parameterization_buffers(self, name: str, tensors: Sequence[torch.Tensor]) -> None:
        """
        Register one compile-time tensor per `ns`, in `self.external_node_infos` order, under `name`.

        The tensors are stored on the layer, so `nn.Module.to(device)` moves them and `state_dict`
        sees them, and each is exposed as `ns_info.<name>` -- which is where a kernel reads it from.

        A parameterization must register its compiled tensors this way rather than keeping them on
        its descriptor: one descriptor instance is shared by every node built with it, tied duplicates
        across *different layers* included (see `CircuitNodes._construction_kwargs`), so per-layer
        state on the descriptor would be overwritten by the next layer that compiles. The descriptor
        stays stateless configuration; the layer owns the storage.

        :param name: attribute name to expose on each `ExternalNodeInfo`
        :type name: str

        :param tensors: one tensor per `ns`, in `self.nodes` order
        :type tensors: Sequence[torch.Tensor]
        """
        assert len(tensors) == len(self.external_node_infos), \
            f"`register_parameterization_buffers` expects one tensor per ns ({len(self.external_node_infos)}), " \
            f"got {len(tensors)}."
        assert not hasattr(self, f"ext_{name}"), f"External buffer `{name}` is already registered."

        param_list = FastParamList([nn.Parameter(tensor.contiguous(), requires_grad = False) for tensor in tensors])
        setattr(self, f"ext_{name}", param_list)

        # `nn.Module._apply` rewrites `param.data` in place, keeping the `Parameter` object identity,
        # so the reference held by `ns_info` follows the layer across devices.
        for ns_info in self.external_node_infos:
            setattr(ns_info, name, param_list[ns_info.ns_idx])
            ns_info.buffer_names.append(name)

    def register_parameterization_buffer(self, name: str, tensor: torch.Tensor) -> None:
        """
        Register a single layer-wide compile-time tensor, exposed as `layer.ext_<name>`.

        Use this for data that spans the whole layer rather than one `ns`; per-`ns` data belongs in
        :func:`register_parameterization_buffers`. Non-tensor state (caches, autotuned choices) can simply be
        set as a plain attribute on the layer.
        """
        assert not hasattr(self, f"ext_{name}"), f"External buffer `{name}` is already registered."

        setattr(self, f"ext_{name}", nn.Parameter(tensor.contiguous(), requires_grad = False))

    def _compile_external_node_info(self) -> None:
        """
        Build, for every `ns` in the layer, the mapping from its `edge_ids` columns to global node and
        element ids, plus the grouping of edge blocks by parent node block.
        """

        self.external_node_infos = [ExternalNodeInfo(ns, ns_idx) for ns_idx, ns in enumerate(self.nodes)]

        par_nids, ch_eids, eblk_ids, par_ptr = [], [], [], []

        for ns in self.nodes:
            edge_ids = ns.edge_ids

            # Global element id of the first element of every child block, indexed by the child block
            # id used in `edge_ids[1]` (children are concatenated in `ns.chs` order)
            ch_blk2eid = torch.zeros([ns.num_ch_node_blocks], dtype = torch.long)
            cum_blocks = 0
            for cs in ns.chs:
                assert cs.provided("_output_ind_range"), \
                    "Child nodes should have been compiled before the sum layer that consumes them."
                ch_blk2eid[cum_blocks:cum_blocks + cs.num_node_blocks] = \
                    cs._output_ind_range[0] + torch.arange(0, cs.num_node_blocks) * ns.ch_block_size
                cum_blocks += cs.num_node_blocks

            curr_par_nids = ns._output_ind_range[0] + edge_ids[0,:] * ns.block_size
            curr_ch_eids = ch_blk2eid[edge_ids[1,:]]

            # Group the edge blocks by parent node block, so a kernel handling node block `i` can walk
            # its incident edge blocks contiguously. `edge_ids` is not required to be sorted.
            curr_eblk_ids = torch.argsort(edge_ids[0,:], stable = True)
            counts = torch.bincount(edge_ids[0,:], minlength = ns.num_node_blocks)
            curr_par_ptr = torch.zeros([ns.num_node_blocks + 1], dtype = torch.long)
            curr_par_ptr[1:] = torch.cumsum(counts, dim = 0)

            par_nids.append(curr_par_nids)
            ch_eids.append(curr_ch_eids)
            eblk_ids.append(curr_eblk_ids)
            par_ptr.append(curr_par_ptr)

        self.register_parameterization_buffers("par_nids", par_nids)
        self.register_parameterization_buffers("ch_eids", ch_eids)
        self.register_parameterization_buffers("eblk_ids", eblk_ids)
        self.register_parameterization_buffers("par_ptr", par_ptr)

        self._compile_partition_edge_block_ids()

    def _compile_partition_edge_block_ids(self) -> None:
        """
        Build, per FORWARD PARTITION, the table that ties the external tensors to `nids` / `cids`.

        The kernels work in the compiled partition layout: a row `ng` of `nids` is a node block, and
        `cids[ng, e]` are its child nodes. The external tensors are indexed by edge block instead, so
        each row needs to know which edge blocks it owns and where their factors live:

            `ext_slots[s][pid][ng, j]` -- offset of storage slot `s` of row `ng`'s j-th incident edge
            block, in PER-BATCH units (multiply by the batch size at launch), `-1` where a row has
            fewer than `max_n_eblks` edge blocks.

        One table per slot the parameterization declares, so a descriptor with one tensor per edge
        block (a scalar gate) and one with two (low-rank factors) are served by the same machinery.

        Offsets are per-batch units precisely so this table is independent of the batch size, and can
        therefore be compiled once rather than rebuilt whenever the batch changes.

        Edge block `j` occupies compiled edge slots `[j * ch_block_size, (j+1) * ch_block_size)` of
        the row, which is what makes `cids` usable directly by the external kernels; that contiguity
        is asserted below rather than assumed.
        """

        # The tables address the buffer as `(index + within-slot offset) * batch_size + b`, which is
        # only meaningful when the storage layout is batch-innermost. A parameterization that keeps
        # the caller's order simply does not get them -- it is served by its own (torch) path.
        self.ext_slots, self.ext_max_n_eblks, self.ext_unit_bases = None, None, None

        for ns in self.nodes:
            if any([shape[-1] != 1 for shape in ns.parameterization.storage_shapes(ns, 1)]):
                return None

        # Per-batch base of every node's storage slots, in the staging buffer's node order. Taking the
        # shapes at `batch_size = 1` gives sizes in per-batch units directly.
        # Keyed by STORAGE OWNER, not by node -- and not by "is the owner one of this layer's nodes",
        # which is the subtly wrong test: an owner may live in a DIFFERENT layer (a tied chain puts the
        # source at one depth and its copies at others), and then two copies sharing this layer would
        # each advance the cursor and address different slots while the circuit gave them the same one.
        # That read past the end of the buffer, and the symptom was whatever the allocator happened to
        # be holding there -- correct-looking whenever a previous run had left the same factors behind.
        unit_base, ns2unit, owner2unit = 0, dict(), dict()
        for ns in self.nodes:
            owner = ns.parameterization.storage_owner(ns)

            if owner in owner2unit:
                ns2unit[ns] = owner2unit[owner]
                continue

            slots = []
            for shape in ns.parameterization.storage_shapes(ns, 1):
                slots.append(unit_base)
                unit_base += int(torch.tensor(shape).prod())

            owner2unit[owner] = slots
            ns2unit[ns] = slots

        # Kept because a BACKWARD table is indexed by (parent block, child block) rather than by the
        # forward's (row, edge slot), so it cannot be read off `ext_slots`. With these bases a
        # parameterization can pair `storage_offsets(ns)` with `par_nids` / `ch_eids` directly and get
        # the same per-batch offsets `ext_slots` holds -- one number per ns per slot, in `self.nodes` order.
        self.ext_unit_bases = [ns2unit[ns] for ns in self.nodes]

        max_n_eblks = max([ns_info.max_n_eblks for ns_info in self.external_node_infos])

        # NOT `n_slots`: that name is taken below for the child-block count within `cids`, and shadowing
        # it here silently truncated the table list.
        n_ext_slots = len(self.nodes[0].parameterization.storage_shapes(self.nodes[0], 1))
        assert all(len(ns.parameterization.storage_shapes(ns, 1)) == n_ext_slots for ns in self.nodes), \
            "All nodes of a layer must declare the same number of external storage slots."

        tables = [[] for _ in range(n_ext_slots)]
        for partition_id in range(self.num_fw_partitions):
            nids = self.partitioned_nids[partition_id].cpu()
            cids = self.partitioned_cids[partition_id].cpu()

            curr = [torch.full([nids.size(0), max_n_eblks], -1, dtype = torch.long)
                    for _ in range(n_ext_slots)]

            for ns_info in self.external_node_infos:
                ns = ns_info.ns
                block_size, ch_block_size = ns.block_size, ns.ch_block_size

                rows = torch.nonzero((nids >= ns_info.nid_start) & (nids < ns_info.nid_end),
                                     as_tuple = False).flatten()
                if rows.size(0) == 0:
                    continue

                nblock_ids = (nids[rows] - ns_info.nid_start) // block_size

                par_ptr = ns_info.par_ptr.cpu()
                starts = par_ptr[nblock_ids]
                counts = par_ptr[nblock_ids + 1] - starts

                # Edge block ids of each row, padded out to `max_n_eblks`
                all_eblks = ns_info.eblk_ids.cpu()
                slot_ids = torch.arange(0, max_n_eblks)[None,:]
                valid = slot_ids < counts[:,None]
                eblks = all_eblks[(starts[:,None] + slot_ids).clamp(max = all_eblks.size(0) - 1)]

                # `cids` must lay each edge block's children out contiguously, in edge-block order, so
                # that the kernel can derive the child of (j, c) as `cids[ng, j*ch_block_size + c]`
                n_slots = cids.size(1) // ch_block_size
                blocked = cids[rows,:n_slots * ch_block_size].reshape(-1, n_slots, ch_block_size)
                blk_valid = torch.arange(0, n_slots)[None,:] < counts[:,None]

                expected = blocked[:,:,:1] + torch.arange(0, ch_block_size)[None,None,:]
                assert torch.all(blocked[blk_valid] == expected[blk_valid]), \
                    "External sum parameters require each edge block's children to occupy a " \
                    "contiguous run of `cids`."
                # CLIPPED to this partition's width. `valid` is sized by the LAYER-wide `max_n_eblks`
                # while `blocked` is only as wide as the partition, so when the partitioner splits a
                # gated layer into partitions of differing width the mask and the tensor disagree and
                # this raises `IndexError` at compile time -- refusing shapes it was meant to validate.
                keep = min(n_slots, max_n_eblks)
                assert torch.all(blocked[:,:keep,0][valid[:,:keep]]
                                 == ns_info.ch_eids.cpu()[eblks][:,:keep][valid[:,:keep]]), \
                    "External sum parameters require `cids` to list edge blocks in `par_ptr` order."

                # Where each edge block's entry starts within its slot, in per-batch units. The
                # parameterization decides: the default layout is `[E, ...rest, B]`, one entry per edge
                # block in edge-block order, so the offset is just `eblk * stride`. A layout that stores
                # something OTHER than one contiguous entry per edge block -- a dense grid indexed by
                # (node block, child block), say -- supplies its own map, which is what keeps staging a
                # permute instead of a gather.
                offsets = ns.parameterization.storage_offsets(ns)
                for slot in range(n_ext_slots):
                    off = offsets[slot].cpu()[eblks] if offsets is not None else None
                    if off is None:
                        shape = ns.parameterization.storage_shapes(ns, 1)[slot]
                        stride = 1
                        for d in shape[1:-1]:
                            stride *= int(d)
                        off = eblks * stride

                    curr[slot][rows] = torch.where(valid, ns2unit[ns][slot] + off, -1)

            for slot in range(n_ext_slots):
                tables[slot].append(curr[slot])

        for slot in range(n_ext_slots):
            self.register_parameterization_partition_buffers(f"slot{slot}", tables[slot])

        self.ext_slots = [getattr(self, f"ext_slot{slot}") for slot in range(n_ext_slots)]
        self.ext_max_n_eblks = max_n_eblks

    def register_parameterization_partition_buffers(self, name: str, tensors: Sequence[torch.Tensor]) -> None:
        """
        Register one compile-time tensor per FORWARD PARTITION, exposed as `layer.ext_<name>[pid]`.

        The per-partition counterpart of :func:`register_parameterization_buffers`: for tensors laid out like
        `nids` / `cids` rather than per `ns`.
        """
        assert getattr(self, f"ext_{name}", None) is None, \
            f"External buffer `{name}` is already registered."

        setattr(self, f"ext_{name}",
                FastParamList([nn.Parameter(tensor.contiguous(), requires_grad = False) for tensor in tensors]))

    @property
    def external_nodes(self) -> List[ParameterizedSumNodes]:
        """
        The nodes of this layer that take external parameters, i.e. all of them.
        """
        return list(self.nodes)

    def _resolve_external_tensors(self, kwargs: dict, batch_size: int, device) -> List[Tuple[ExternalNodeInfo,Tuple]]:
        """
        Pick out and validate the external tensors supplied for this layer's nodes.

        Returns an empty list when none were given, in which case the layer runs as a plain sum layer.

        :note: `device` is taken from the buffers being evaluated rather than `self.device`, which
               `Layer` sets once at construction and never updates.
        """
        ns2tensors = kwargs.get(EXTERNAL_PARAMS_KWARG, None)
        if ns2tensors is None:
            return []

        assert isinstance(ns2tensors, dict), \
            f"`{EXTERNAL_PARAMS_KWARG}` should be a dict mapping nodes to their external tensors, " \
            f"got {type(ns2tensors)}."

        # Tensors staged by the PC are views into its own buffer: already validated, contiguous and
        # correctly shaped, so re-checking them on every call is pure overhead
        pre_validated = isinstance(ns2tensors, StagedExternalParams)

        resolved = []
        for ns_info in self.external_node_infos:
            tensors = ns2tensors.get(ns_info.ns, None)
            if tensors is None:
                continue

            if not pre_validated:
                tensors = validate_external_tensors(ns_info.ns, self.parameterization, tensors,
                                                    batch_size, device)

            resolved.append((ns_info, tensors))

        return resolved

    def _resolve_external_grad_tensors(self, kwargs: dict, ns_info: ExternalNodeInfo,
                                       batch_size: int, device) -> Optional[Tuple]:
        """
        Pick out and validate the gradient buffers the per-sample gradients of `ns_info` are written
        into. Returns `None` when the caller did not ask for gradients for this `ns`.
        """
        ns2grads = kwargs.get(EXTERNAL_PARAMS_GRAD_KWARG, None)
        if ns2grads is None:
            return None

        assert isinstance(ns2grads, dict), \
            f"`{EXTERNAL_PARAMS_GRAD_KWARG}` should be a dict mapping nodes to their gradient " \
            f"buffers, got {type(ns2grads)}."

        grad_tensors = ns2grads.get(ns_info.ns, None)
        if grad_tensors is None:
            return None

        if isinstance(ns2grads, StagedExternalParams):
            return grad_tensors

        return validate_external_tensors(ns_info.ns, self.parameterization, grad_tensors, batch_size, device)

    def _assert_supported(self, propagation_alg: str, is_backward: bool, **kwargs) -> None:
        """
        Guard the settings an external parameterization cannot currently be combined with. These are
        only checked when external tensors are actually supplied -- without them the layer is a plain
        sum layer and every setting is fair game.
        """
        assert propagation_alg == "LL", \
            f"External sum parameters are only supported for the 'LL' propagation algorithm, got " \
            f"'{propagation_alg}'."

        if is_backward:
            # `allow_modify_flows` overwrites `node_flows` with `log(flow) - node_mars` in place, so the
            # node flows the external gradients are built from would be gone by `post_backward`.
            assert not kwargs.get("allow_modify_flows", False), \
                "External sum parameters are not supported with `allow_modify_flows = True`, which " \
                "consumes `node_flows` in place."

            # `negate_pflows` belongs to the unnormalized partition pass of the gradient-based
            # optimizers; the external correction is defined against a normalized sum node.
            assert not kwargs.get("negate_pflows", False), \
                "External sum parameters are not supported with `negate_pflows = True`."

    # SETTLED CALLS: a parameterization may put on a layer, as `_settled_forward(layer, node_mars, element_mars, params,
    # propagation_alg, op_params, kwargs)` / `_settled_backward(layer, node_flows, element_flows, node_mars, element_mars,
    # params, param_flows, denom_param_flows, propagation_alg, op_params, kwargs)`, a callable that either does at a
    # call exactly what the full path of `forward` / `backward` does -- this layer's checks and settings, the hooks --
    # and returns True, or changes nothing and returns False (the full path then): the host work of a call whose
    # choices an earlier call settled, made once (LowRank's one-launch forms, `lowrank.virtual`). Dropped with the
    # device caches.

    def forward(self, node_mars: torch.Tensor, element_mars: torch.Tensor, params: torch.Tensor,
                propagation_alg: str = "LL", op_params: Optional[torch.Tensor] = None, **kwargs) -> None:
        """
        Forward pass. The shared-parameter term is the standard sum-layer forward, run unchanged; the
        descriptor then turns the values it wrote into the effective ones. Whole partitions only (no
        `partition_runs`): the descriptors' passes cover every node of the layer. `op_params`: the circuit's bf16
        copy of shared fp32 parameters (`SumLayer.forward`), for the standard forward and for a descriptor that takes
        it (`SumParameterization.reads_param_operands`).
        """

        # A call the layer's parameterization settled (`_settled_forward`): what the path below does at it, from a record
        # of the choices an earlier call made -- or, returning False, nothing, the path below then
        # (the source of the handed-over products' children's values this forward was given, for its backward's
        # fallbacks: `form_elements_again` -- None where none was)
        self.__dict__["_fw_children_source"] = kwargs.get("children_source")
        settled = self.__dict__.get("_settled_forward")
        if settled is not None and "children_source" not in kwargs and \
                settled(self, node_mars, element_mars, params, propagation_alg, op_params, kwargs):
            return None
        if kwargs.get("partition_runs") is not None:
            raise ValueError("An external-parameter sum layer computes whole partitions: no `partition_runs`.")
        ns_tensors = self._resolve_external_tensors(kwargs, node_mars.size(1), node_mars.device)

        # The product layer group below whose forward the caller did not run (`SumLayer.forward`'s `stream_children`):
        # to the plain forward where nothing was supplied for this layer, to a parameterization that forms the node
        # values itself and takes them (`fuses_stream_children`), else its values formed here for what reads them
        sc = kwargs.pop("stream_children", None)
        # (and a source of those products' children's values, `children_source` -- the input layer below them not run:
        # `TensorCircuit.forward(keep_input_values = False)` --, read by the parameterization that takes them, else the
        # products' values formed from it here and the plain passes handed none)
        src = kwargs.pop("children_source", None)
        gated = len(ns_tensors) > 0
        takes = gated and self.parameterization.replaces_shared_forward and \
            getattr(self.parameterization, "fuses_stream_children", False)
        if src is not None and sc is not None and not (takes and self.parameterization.reads_value_sources):
            form_elements_source(element_mars, node_mars, sc, src)
            sc, src = None, None
        if sc is not None and gated and not takes:
            form_elements(element_mars, node_mars, sc)

        # Some parameterizations compute the node values themselves, in which case the standard forward
        # would be redundant work whose result is thrown away. It still has to run when nothing was
        # supplied for this layer, since then the layer IS a plain sum layer.
        if not gated or not self.parameterization.replaces_shared_forward:
            super(ParameterizedSumLayer, self).forward(
                node_mars, element_mars, params, propagation_alg = propagation_alg, op_params = op_params,
                **(dict(kwargs, stream_children = sc) if sc is not None and not gated else kwargs)
            )

        if not gated:
            return None

        self._assert_supported(propagation_alg, is_backward = False)   # (the forward's checks read no option)

        # (`kwargs` is this call's own dict -- a call's `**kwargs` is made for it --: set in place, not copied, ~1 us)
        if op_params is not None and self.parameterization.reads_param_operands:
            kwargs["op_params"] = op_params
        if takes and sc is not None:
            kwargs["stream_children"] = sc
            if src is not None:
                kwargs["children_source"] = src
        self.parameterization.forward_layer(
            self, ns_tensors, node_mars, element_mars, params,
            propagation_alg = propagation_alg, **kwargs
        )

        return None

    def stream_fusion_accepts(self, extra: frozenset, gated: bool) -> bool:
        """`SumLayer.stream_fusion_accepts`: for a gated call its parameterization's answer
        (`SumParameterization.stream_fusion_accepts`), else the plain layer's."""
        if not gated:
            return super().stream_fusion_accepts(extra, gated)
        return self.parameterization.stream_fusion_accepts(self, extra)

    def _stream_fusion(self, fast_key: tuple, children: Tuple[torch.Tensor, int]) -> Optional[tuple]:
        """The fused stream forward a call of ``fast_key``'s shape can take over the product group below (``children``):
        the parameterization's, where it forms the node values with the product fused (`stream_fusion_plan`, a gated
        call), else the plain layer's (a call supplying nothing for this layer) -- None where neither applies. What the
        circuit's decision asks (`TensorCircuit._stream_fusion_groups`); a call without one forms the values itself."""
        fn = getattr(self.parameterization, "stream_fusion_plan", None)
        plan = None if fn is None else fn(self, fast_key, children)
        return plan if plan is not None else SumLayer._stream_fusion(self, fast_key, children)

    def backward(self, node_flows: torch.Tensor, element_flows: torch.Tensor,
                 node_mars: torch.Tensor, element_mars: torch.Tensor,
                 params: torch.Tensor, param_flows: Optional[torch.Tensor] = None,
                 denom_param_flows: Optional[torch.Tensor] = None,
                 propagation_alg: str = "LL", op_params: Optional[torch.Tensor] = None, **kwargs) -> None:
        """
        Backward pass. The descriptor is given a chance to prepare the buffers so that the *standard*
        sum-layer backward computes the shared component's element and parameter flows, and then to
        add the external contribution to the child flows and write the per-sample gradients. Whole
        partitions only, as the forward. `op_params`: as `SumLayer.backward`'s -- the element kernels whose products
        are bf16 read it, the descriptor's among them (`SumLayer._bk_copy`), for a descriptor that takes it
        (`SumParameterization.reads_param_operands`).
        """

        # (`param_flows_mask`: the samples whose flows the parameter flows take -- the plain path's by the plain layer's
        # masking, a gated call's where the parameterization takes it)
        pmask = kwargs.get("param_flows_mask") if param_flows is not None else None
        honors = pmask is None or self.parameterization.honors_param_flows_mask

        # (a call the parameterization settled, as the forward's: `_settled_backward`)
        settled = self.__dict__.get("_settled_backward")
        if settled is not None and honors and settled(self, node_flows, element_flows, node_mars, element_mars, params,
                                                      param_flows, denom_param_flows, propagation_alg, op_params, kwargs):
            return None
        if kwargs.get("partition_runs") is not None:
            raise ValueError("An external-parameter sum layer computes whole partitions: no `partition_runs`.")
        ns_tensors = self._resolve_external_tensors(kwargs, node_mars.size(1), node_mars.device)
        # (the product layer group below handed to this call, its passes not run: `SumLayer.backward`'s)
        sc = kwargs.pop("stream_children", None)
        self.__dict__["_bk_gated_call"] = len(ns_tensors) > 0
        # (the children's flows read by no one in this call -- `TensorCircuit.backward(keep_input_flows = False)` --: a
        #  parameterization whose kernels can leave them out does, `SumParameterization.skips_child_flows`)
        skip = bool(kwargs.pop("skip_child_flows", False))
        self.__dict__["_bk_skip_child_flows"] = skip

        if len(ns_tensors) == 0:
            # Nothing supplied for this layer -> it is a plain sum layer
            out = super(ParameterizedSumLayer, self).backward(
                node_flows, element_flows, node_mars, element_mars, params,
                param_flows = param_flows, propagation_alg = propagation_alg, op_params = op_params,
                **(dict(kwargs, stream_children = sc) if sc is not None else kwargs)
            )
            # ... whose flows still reach a conditional M-step where the parameterization keeps a denominator flow:
            # the effective parameters of this pass are the shared ones, so `F-[n, c] += sum_b f_b[n] * theta[n, c]`
            # -- the top-down term's form, the batch's node flows in place of `P_td`. Without it the M-step divided
            # these flows by `pseudocount * theta` alone: a damped step all but ignored its step size, and a
            # full-batch one (pseudocount 0) overflowed to nan.
            # (Where THIS layer's parameterization keeps one: the circuit's buffer may be there for another's.)
            if param_flows is not None and denom_param_flows is not None and self.requests_denom_param_flows:
                self._accumulate_ungated_denom(node_flows, denom_param_flows, kwargs.get("logspace_flows", False), pmask)
            return out
        if not honors:
            raise NotImplementedError(f"{self.parameterization.get_signature()} does not take `param_flows_mask`.")

        # The product layer below fused into the parameterization's element and parameter-flow kernels where every
        # partition settled on them (`_bk_fusion_ready`); else its values formed for the kernels that read them, the
        # backward as without the tables, and the element flows written as the children's node flows after. Set
        # before this layer's plan is looked up: its launchers read it (`_bk_stream_children`)
        fallback = None
        if sc is not None and not (getattr(self.parameterization, "fuses_stream_children", False) and self._bk_fusion_ready(
                node_flows.size(1), params.dtype, op_params is not None and self.parameterization.reads_param_operands
                and self.__dict__.get("_reads_param_operands", False), param_flows is not None, sc[0].size(1))):
            form_elements_again(self, element_mars, node_mars, sc)
            fallback, sc = sc, None
        self.__dict__["_bk_stream_children"] = sc

        # The copy this call's element flows may read, set before this layer's plan is looked up: its element
        # launchers read it (`SumLayer._bk_copy`), replayed with `params`
        if not self.parameterization.reads_param_operands:
            op_params = None
        op = op_params if op_params is not None and self.__dict__.get("_reads_param_operands", False) else None
        self.__dict__["_bk_op_params"] = op

        self._assert_supported(propagation_alg, is_backward = True,   # (what it reads: not every option repacked)
                               allow_modify_flows = kwargs.get("allow_modify_flows", False),
                               negate_pflows = kwargs.get("negate_pflows", False))

        # Resolve the gradient buffers BEFORE anything runs: `pre_backward` may put the shared buffers
        # into an intermediate form that only `post_backward` undoes, so a validation failure raised
        # between the two would leave the circuit's state inconsistent.
        ns_grad_tensors = [
            self._resolve_external_grad_tensors(kwargs, ns_info, node_mars.size(1), node_mars.device)
            for ns_info, _ in ns_tensors
        ]

        # `pre_backward_layer` may change this layer's node values in place (BlockScale shifts them by log Z,
        # undone in `post_backward_layer`), which a capture the deferral left on its side stream may still read -- a
        # tied layer's above, its products' children's values: it finishes first (`deferred_par.join_side`)
        deferred_par.join_side(node_mars.device)

        # A launch plan of the rest (`pyjuice.utils.launch_plans`) where the parameterization keeps one
        # (`SumParameterization.backward_plan`): the two hooks and the standard backward between them are host work
        # around a few launches -- MEASURED (a tied gated HMM-2048 x4, B 64, bf16) 52 us a layer. The checks above
        # run every call. Recorded under the parameterization's tag, its sites reached from the standard backward's
        # converted ones -- which records itself as usual, inside, and fails this recording if it comes out short.
        pkey, expected = self._backward_plan_key(ns_tensors, ns_grad_tensors, node_flows, node_mars, params,
                                                 param_flows, denom_param_flows, propagation_alg, kwargs)
        if pkey is not None:
            pkey = None if pmask is not None else pkey + (op is not None, sc is not None, skip)
        if pkey is not None:
            plan = LaunchPlans.of(self).lookup(pkey)
            if plan is not None:
                for launch in plan:
                    launch(node_flows, element_flows, node_mars, element_mars, params, param_flows, denom_param_flows,
                           kwargs)
                if fallback is not None and not skip:
                    scatter_flows(node_flows, element_flows, fallback, self._element_rows())
                return None
        elif LaunchPlans.nested():
            LaunchPlans.fail()                     # (a recording around this call cannot capture what it launches)

        with (LaunchPlans.record(self.parameterization.BACKWARD_PLAN_TAG) if pkey is not None
              else _NULL_CONTEXT) as rec:
            try:
                self.parameterization.pre_backward_layer(
                    self, ns_tensors, node_flows, element_flows, node_mars, element_mars, params,
                    param_flows = param_flows, propagation_alg = propagation_alg, **kwargs
                )

                # Shared-parameter flows -- the standard kernels, untouched. Skipped entirely when the
                # parameterization owns the flows: its effective parameters vary per edge block, and the
                # standard kernels would sum the parents together before any correction could separate them.
                if not self.parameterization.replaces_shared_backward:
                    super(ParameterizedSumLayer, self).backward(
                        node_flows, element_flows, node_mars, element_mars, params,
                        param_flows = param_flows, propagation_alg = propagation_alg, op_params = op,
                        **(dict(kwargs, stream_children = sc) if sc is not None else kwargs)
                    )

                self.parameterization.post_backward_layer(
                    self, ns_tensors, ns_grad_tensors,
                    node_flows, element_flows, node_mars, element_mars, params,
                    param_flows = param_flows, denom_param_flows = denom_param_flows,
                    propagation_alg = propagation_alg, **kwargs
                )
            finally:
                # A parameterization may redirect the standard backward's CUDA kernels at its own for the
                # duration of this call (see `SumLayer._ext_bw_ele_hook`). Left installed after a raise
                # they would make the NEXT backward -- possibly an ungated one -- fail or, worse, run a
                # gated kernel against a stale plan.
                # (Plain attributes, written past `nn.Module.__setattr__`: its registration checks, ~1.5 us a write, on
                # every gated layer's every backward.)
                self.__dict__.update(_NO_BW_HOOKS)

        if pkey is not None:
            LaunchPlans.of(self).store(pkey, rec, expected)
        if fallback is not None and not skip:
            scatter_flows(node_flows, element_flows, fallback, self._element_rows())
        return None

    def _accumulate_ungated_denom(self, node_flows: torch.Tensor, denom_param_flows: torch.Tensor,
                                  logspace_flows: bool, pmask: Optional[torch.Tensor] = None) -> None:
        """The denominator flow of a backward that supplied nothing for this layer (see `backward`), through
        :func:`SumParameterization.accumulate_denom_top_down`: it takes a value per node of the circuit, here the
        layer's node flows summed over the batch (the samples `pmask` [B] holds, if given)."""
        sid, eid = self._layer_nid_range
        flows = node_flows[sid:eid]
        flows = flows.exp() if logspace_flows else flows
        per_node = torch.zeros(node_flows.size(0), dtype = torch.float32, device = node_flows.device)
        per_node[sid:eid] = (flows if pmask is None else flows * pmask[None, :]).sum(dim = 1)
        self.parameterization.accumulate_denom_top_down(self, per_node, denom_param_flows, 1.0)

    def _bk_fusion_ready(self, batch_size: int, dtype: torch.dtype, op: bool, param_flows: bool,
                         width: int = 2) -> bool:
        """`SumLayer._bk_fusion_ready`, a gated call's by the parameterization's records (`_stream_fusion_bk`)."""
        if not self.__dict__.get("_bk_gated_call", False):
            return super()._bk_fusion_ready(batch_size, dtype, op, param_flows, width)
        if getattr(self.parameterization, "stream_fusion_bk", None) is not None:   # (its own answer, asked every call)
            return self._stream_fusion_bk(batch_size, dtype, op, param_flows, width)
        memo = self.__dict__.setdefault("_bk_fusion_ready_g", {})
        key = (batch_size, dtype, op, param_flows, width)
        hit = memo.get(key)
        if hit is None:
            hit = memo[key] = self._stream_fusion_bk(batch_size, dtype, op, param_flows, width)
        return hit

    def _stream_fusion_bk(self, batch_size: int, dtype: torch.dtype, op: bool, param_flows: bool,
                          width: int = 2) -> bool:
        """`SumLayer._stream_fusion_bk` for this layer's last kind of call: a gated one's by its parameterization --
        what it answers itself where it makes the backward's flows (`SumParameterization.stream_fusion_bk`), else the
        records its backward keeps of the standard kernels (`_bk_stream_parts_g`: its element flows on the split
        kernel; with parameter flows `_bk_par_deferred_g`, deferred; products of two children) --, the plain one's by
        the standard backward's."""
        if not self.__dict__.get("_bk_gated_call", False):
            return super()._stream_fusion_bk(batch_size, dtype, op, param_flows, width)
        if not getattr(self.parameterization, "fuses_stream_children", False):
            return False
        own = getattr(self.parameterization, "stream_fusion_bk", None)
        if own is not None:
            return bool(own(self, batch_size, dtype, op, param_flows, width))
        if width != 2:
            return False
        parts = self.__dict__.get("_bk_stream_parts_g", {}).get((batch_size, dtype, op))
        if not parts or not all(parts.get(pid) for pid in range(self.num_bk_partitions)):
            return False
        if param_flows:
            deferred = self.__dict__.get("_bk_par_deferred_g", {})
            if not all(deferred.get((batch_size, pid)) for pid in range(self.num_fw_partitions)):
                return False
            import pyjuice.layer.kernels.c as cuda_kernels
            if cuda_kernels.get_par_deferred_fused_module() is None:
                return False
        return True

    def _backward_plan_key(self, ns_tensors, ns_grad_tensors, node_flows, node_mars, params, param_flows,
                           denom_param_flows, propagation_alg, kwargs):
        """
        `(key, launchers expected)` of this call's backward plan, or `(None, 0)`: not planned. The layer's part of the
        key -- what the standard backward decides from, as its own plans take it (`SumLayer.backward`: the batch,
        device, dtypes and flags by value, the other arguments by name), in the regime they plan -- and the
        parameterization's (`SumParameterization.backward_plan`), where it plans this call.
        """
        if (not launch_plans.ENABLED or kwargs.get("compute_children") is not None
                or kwargs.get("allow_modify_flows", False) or kwargs.get("pflow_temperature", 1.0) != 1.0
                or kwargs.get("temper_eflow", False) or "force_use_bf16" in kwargs or "force_use_fp32" in kwargs):
            return None, 0
        own = self.parameterization.backward_plan(self, ns_tensors, ns_grad_tensors, node_mars, param_flows,
                                                  denom_param_flows, kwargs)
        if own is None:
            return None, 0
        key = ("external_backward", own[0], node_flows.size(1), node_flows.device, node_flows.dtype, params.dtype,
               None if param_flows is None else param_flows.dtype, denom_param_flows is not None, propagation_alg,
               kwargs.get("logspace_flows", False), kwargs.get("negate_pflows", False),
               kwargs.get("accumulate_ch_flows", False), kwargs.get("allow_neg_flows", False),
               kwargs.get("precision", "auto"), tuple(kwargs))
        return key, own[1]

    def _check_staged_batch(self, ns_tensors, num_samples: int, rows = None) -> None:
        """
        The staged tensors must describe THIS many samples -- or, read through a map of rows (`rows`, the forward's
        `external_params_rows`: one entry a sample, `SumParameterization.takes_external_rows`), the rows' batch, the
        map the draw's.

        The compiled tables express offsets in per-batch units and the kernels multiply by the sample
        count, so tensors staged for another batch would be read at addresses scaled by the wrong
        stride -- in bounds, plausible, and someone else's gate. `_resolve_external_tensors` skips
        validation for already-staged views, which is exactly the case this can arise in.
        """
        for ns_info, tensors in ns_tensors:
            # (the storage's batch axis: where the shapes of one and of two samples differ)
            one = self.parameterization.storage_shapes(ns_info.ns, 1)
            two = self.parameterization.storage_shapes(ns_info.ns, 2)
            axes = [next((d for d, (a, b) in enumerate(zip(s1, s2)) if a != b), None) for s1, s2 in zip(one, two)]
            mapped = rows is not None and self.parameterization.takes_external_rows(ns_info.ns)
            if mapped:
                assert rows.numel() == num_samples, \
                    f"Sampling {num_samples} sample(s) through a map of {rows.numel()} rows of external parameters."
            for tensor, axis, k in zip(tensors, axes, range(len(axes))):
                batch = tensor.size(axis) if mapped and axis is not None else num_samples
                shape = self.parameterization.storage_shapes(ns_info.ns, batch)[k]
                if tuple(tensor.size()) == tuple(shape):
                    continue

                staged_batch = tensor.size(axis) if axis is not None else "?"
                raise AssertionError(
                    f"Sampling {num_samples} sample(s) from this circuit, but the external sum "
                    f"parameters staged on it are for a batch of {staged_batch}.\n\n"
                    f"`sample()` does not take `{EXTERNAL_PARAMS_KWARG}` from its own arguments -- it "
                    f"uses whatever the FORWARD pass staged, because the `node_mars` / `element_mars` "
                    f"it conditions on were computed with those values, and drawing against any other "
                    f"gate would be sampling one distribution conditioned on another.\n\n"
                    f"A forward pass that is given no `{EXTERNAL_PARAMS_KWARG}` runs this layer as a "
                    f"PLAIN sum layer and drops the previous staging, so the usual cause is a forward "
                    f"at one batch size followed by a draw at another.\n\n"
                    f"  node:   {ns_info.ns}\n"
                    f"  staged: {tuple(tensor.size())}\n"
                    f"  needed: {tuple(shape)}"
                )

    def sample_layer(self, node_mars: torch.Tensor, element_mars: torch.Tensor, params: torch.Tensor,
                     node_samples: torch.Tensor, element_samples: torch.Tensor,
                     rows: torch.Tensor, erows: torch.Tensor, seed_ptr: torch.Tensor,
                     conditional: bool = False, **kwargs) -> bool:
        """
        Draw a child for every live sample of the frontier rows this layer owns.

        The counterpart of :func:`sample_layer_pairs` for the structural frontier layout. Returns
        whether this layer handled the draw; `False` means no external tensors were supplied, so it
        IS a plain sum layer and the caller falls back to the shared-parameter kernel.
        """
        ns_tensors = self._resolve_external_tensors(kwargs, node_samples.size(1), node_samples.device)
        if len(ns_tensors) == 0:
            return False

        self._check_staged_batch(ns_tensors, node_samples.size(1), kwargs.get(EXTERNAL_PARAMS_ROWS_KWARG))
        self.parameterization.sample_layer(
            self, ns_tensors, node_mars, element_mars, params, node_samples, element_samples,
            rows, erows, seed_ptr, conditional = conditional, **kwargs
        )
        return True

    def sample_layer_pairs(self, node_mars: torch.Tensor, element_mars: torch.Tensor,
                     params: torch.Tensor,
                     node_samples: torch.Tensor, element_samples: torch.Tensor,
                     ind_target: torch.Tensor, ind_n: torch.Tensor, ind_b: torch.Tensor,
                     conditional: bool = False, rnd = None, rnd_offset = 0,
                     **kwargs) -> bool:
        """
        Draw one child for every node of this layer the ancestral sampler has selected.

        Returns whether this layer handled the draw. `False` means no external tensors were supplied
        for it, in which case it IS a plain sum layer and the caller falls back to the
        shared-parameter kernel -- the same rule the forward and backward passes follow, so a layer
        is sampled under exactly the parameterization it would have been scored under.

        :note: `num_samples` plays the role the batch size plays elsewhere, and the external tensors
               are validated against it. Unconditionally that is the number of samples requested, so
               there is one gate per drawn sample; conditionally it is the batch of the forward pass
               being conditioned on.
        """

        num_samples = node_samples.size(1)
        ns_tensors = self._resolve_external_tensors(kwargs, num_samples, node_samples.device)

        if len(ns_tensors) == 0:
            return False

        self._check_staged_batch(ns_tensors, num_samples, kwargs.get(EXTERNAL_PARAMS_ROWS_KWARG))

        self.parameterization.sample_layer_pairs(
            self, ns_tensors, node_mars, element_mars, params, node_samples, element_samples,
            ind_target, ind_n, ind_b, conditional = conditional,
            rnd = rnd, rnd_offset = rnd_offset, **kwargs
        )

        return True

    def __repr__(self):
        return f"ParameterizedSumLayer(nid_range=({self._layer_nid_range[0]}, {self._layer_nid_range[1]}), " \
               f"num_nodes={self.num_nodes}, num_edges={self.num_edges}, " \
               f"parameterization={self.parameterization_signature})"

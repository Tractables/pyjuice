from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
import textwrap
import inspect
import random
from typing import Sequence, Dict, Optional, Tuple
from triton.runtime.jit import JITFunction
from copy import deepcopy
from functools import reduce

# In the latest triton, math functions were shuffled around into different modules:
# https://github.com/openai/triton/pull/3172
if hasattr(tl.extra.cuda, "libdevice"):
    tlmath = tl.extra.cuda.libdevice
else:
    tlmath = tl.math

from pyjuice.nodes import InputNodes
from pyjuice.utils.grad_fns import ReverseGrad
from pyjuice.utils import BitSet
from pyjuice.utils.source2fn import make_function_from_src
from pyjuice.utils.kernel_launcher import triton_jit
from pyjuice.utils.util import device_scalars
from pyjuice.utils.fast_inference import param_copies_allowed, register_layer
from .layer import Layer


# Use the optional per-distribution CUDA backward fast-path (e.g. Categorical smem-histogram) when the
# distribution provides one and the dispatch gate holds; falls back to the Triton kernel otherwise.
INPUT_FLOW_CUDA = True


class InputLayer(Layer, nn.Module):

    #: The circuit's call kwargs that `forward` / `backward` below take themselves -- and a query's read-out
    #: at the input layers (`target_vars`, `queries.conditional`'s) --; those of the distributions are added
    #: per layer (see `Distribution.call_kwargs`). No inner layer reads one: they stay out of a CUDA graph's
    #: key (`TensorCircuit._graph_key_options`).
    call_kwargs = ("missing_mask", "_batch_first", "_apply_missing_mask_only", "target_vars")

    def __init__(self, nodes: Sequence[InputNodes], cum_nodes: int = 0, pc_num_vars: int = 0, max_tied_ns_per_parflow_block: int = 4) -> None:
        """
        Compiler flags:
        - `max_tied_ns_per_parflow_block`: the maximum number of tied nodes allowed in the backward pass. Setting to a larger value will
                                           lead to reduced memory overhead but might lead to additional computational burden due to conflicts
                                           in gradient accumulation.
        """

        assert len(nodes) == len(set(nodes)), "Input node list contains duplicates."

        # Reorder input nodes such that for any tied nodes, its source nodes appear before them
        nodes = self._reorder_nodes(nodes)

        nn.Module.__init__(self)
        Layer.__init__(self, nodes, disable_block_size_check = True)

        # Total number of variables
        self.pc_num_vars = pc_num_vars

        # Layer scope
        self.layer_scope = BitSet()
        for ns in self.nodes:
            self.layer_scope |= ns.scope
        layer_var_list = torch.tensor(self.layer_scope.to_list()).long()
        self.register_buffer("layer_var_list", layer_var_list)

        ## Parse input `nodes` ##
        node_vars = []
        node_sizes = []
        node_metadata = []
        layer_num_nodes = 0
        cum_params = 0
        cum_param_flows = 0
        cum_source_ns = 0
        dist_signature = None
        node2tiednodes = dict()
        for node_id, ns in enumerate(self.nodes):
            if dist_signature is None:
                dist_signature = ns.dist.get_signature()
            else:
                assert dist_signature == ns.dist.get_signature(), "Nodes of an InputLayer must have the same distribution type."

            node_vars.append(ns.scope.to_list())
            node_sizes.append(ns.num_nodes)
            node_metadata.append(ns.dist.get_metadata())

            ns._output_ind_range = (cum_nodes, cum_nodes + ns.num_nodes)
            cum_nodes += ns.num_nodes
            layer_num_nodes += ns.num_nodes

            if not ns.is_tied():
                cum_params += ns.num_nodes * ns.dist.num_parameters()
                ns._param_range = (cum_params - ns.num_nodes * ns.dist.num_parameters(), cum_params)

                cum_param_flows += ns.num_nodes * ns.dist.num_param_flows()
                ns._param_flow_range = (cum_param_flows - ns.num_nodes * ns.dist.num_param_flows(), cum_param_flows)

                cum_source_ns += ns.num_nodes
            else:
                source_ns = ns.get_source_ns()
                ns._param_range = deepcopy(source_ns._param_range)

                if source_ns not in node2tiednodes:
                    node2tiednodes[source_ns] = [[source_ns], 1, source_ns._param_flow_range]
                
                dup_count = node2tiednodes[source_ns][1]
                if dup_count >= max_tied_ns_per_parflow_block:
                    cum_param_flows += ns.num_nodes * ns.dist.num_param_flows()
                    ns._param_flow_range = (cum_param_flows - ns.num_nodes * ns.dist.num_param_flows(), cum_param_flows)
                    node2tiednodes[source_ns][2] = ns._param_flow_range

                    node2tiednodes[source_ns][0].append(ns)
                    node2tiednodes[source_ns][1] = 1
                else:
                    ns._param_flow_range = deepcopy(node2tiednodes[source_ns][2])

                    node2tiednodes[source_ns][1] += 1

        self._output_ind_range = (cum_nodes - layer_num_nodes, cum_nodes)
        self.num_parameters = cum_params
        self.num_param_flows = cum_param_flows
        self.num_nodes = layer_num_nodes
        self.dist_signature = dist_signature

        # The nodes' external parameterization (`InputNodes.parameterization`): one for the layer (compilation groups
        # input nodes by it beside the distribution), None for plain leaves
        par_signatures = set(ns.get_parameterization_signature() for ns in self.nodes)
        assert len(par_signatures) == 1, \
            f"Nodes of an InputLayer must share one external parameterization, got {par_signatures}."
        self.parameterization = self.nodes[0].parameterization

        # Store the triton kernel functions implemented by the target `Distribution`
        self.fw_mar_fn = self.dist.get_fw_mar_fn()
        self.bk_flow_fn = self.dist.get_bk_flow_fn()
        self.bk_flow_cuda_fn = self.dist.get_bk_flow_cuda_fn()  # optional CUDA backward fast-path (or None)
        self._bk_cuda_ok = None  # cached gate for the CUDA backward (computed once, see backward())
        self.sample_fn = self.dist.get_sample_fn()
        self.em_fn = self.dist.get_em_fn()
        self.em_layer_fn = self.dist.get_em_layer_fn()  # optional kernel of its own for the EM update (or None)

        try:
            self.post_fw_fns = self.dist.post_fw_fns
        except AttributeError:
            self.post_fw_fns = []

        try:
            self.post_bp_fns = self.dist.post_bp_fns
        except AttributeError:
            self.post_bp_fns = []

        if hasattr(self.dist, "get_flow_mask_fn"):
            self.bk_flow_mask_fn = self.dist.get_flow_mask_fn()
        elif hasattr(self.dist, "bk_flow_mask_fn"):
            self.bk_flow_mask_fn = self.dist.bk_flow_mask_fn
        else:
            self.bk_flow_mask_fn = None
        
        if hasattr(self.dist, "partition_fn"):
            self.fw_partition_fn = self.dist.partition_fn
        else:
            self.fw_partition_fn = None

        ## Prepair and compile the layer ##
        num_vars = len(node_vars[0])
        # Start variable index: vids[i,:] are the variables of the ith node
        vids = torch.empty([self.num_nodes, num_vars], dtype = torch.long)
        # Start parameter index: params[s_pids[i]] is the first parameter of the ith node
        s_pids = torch.empty([self.num_nodes], dtype = torch.long)
        # Start parameter flow index: param_flows[s_pfids[i]] is the first parameter flow of the ith node
        s_pfids = torch.empty([self.num_nodes], dtype = torch.long)
        # Start metadata index: metadata[s_mids[i]] is the first metadata of the ith node
        metadata = []
        s_mids = torch.empty([self.num_nodes], dtype = torch.long)
        # Node local index: s_nids[i] is the local id of this node within all nodes defined on the same variable
        nids = torch.empty([self.num_nodes], dtype = torch.long)
        # Source node ids (nodes with their original parameters)
        source_nids = torch.empty([cum_source_ns], dtype = torch.long)
        # Pointer to a node's source id
        node_id2source_id = torch.empty([self.num_nodes], dtype = torch.long)

        # Parameters of this layer
        params = torch.zeros([max(self.num_parameters, 1)], dtype = torch.float32)     # (a layer without any: one 0)
        
        n_start = 0
        source_n_start = 0
        var2count = dict()
        ns2n_range = dict()
        for ns_id, ns in enumerate(self.nodes):
            n_end = n_start + ns.num_nodes
            ns2n_range[ns] = (n_start, n_end)

            # `vids`
            assert len(node_vars[ns_id]) == num_vars
            vids[n_start:n_end,:] = torch.tensor(node_vars[ns_id]).view(1, -1)

            # `s_pids` and `s_pfids`
            if ns.dist.num_parameters() > 0:
                pid_offsets = torch.arange(0, ns.num_nodes * ns.dist.num_parameters(), ns.dist.num_parameters())
                s_pids[n_start:n_end] = ns._param_range[0] + pid_offsets
            else:
                s_pids[n_start:n_end] = 0

            if ns.dist.num_param_flows() > 0:
                pfid_offsets = torch.arange(0, ns.num_nodes * ns.dist.num_param_flows(), ns.dist.num_param_flows())
                s_pfids[n_start:n_end] = ns._param_flow_range[0] + pfid_offsets
            else:
                s_pfids[n_start:n_end] = 0

            # `source_nids`
            if not ns.is_tied():
                source_n_end = source_n_start + ns.num_nodes
                source_nids[source_n_start:source_n_end] = torch.arange(n_start, n_end)
                source_n_start = source_n_end

            # `node_id2source_id`
            if ns.is_tied():
                temp_n_start, temp_n_end = ns2n_range[ns._source_node]
                node_id2source_id[n_start:n_end] = torch.arange(temp_n_start, temp_n_end)
            else:
                node_id2source_id[n_start:n_end] = -1 # Set to -1 as a flag

            # `metadata` and `s_mids`
            s_mids[n_start:n_end] = len(metadata)
            metadata.extend(node_metadata[ns_id])

            # `s_nids`
            if len(node_vars[ns_id]) == 1:
                var = node_vars[ns_id][0]
                if var not in var2count:
                    var2count[var] = 0
                nids[n_start:n_end] = torch.arange(0, n_end - n_start) + var2count[var]
                var2count[var] += n_end - n_start

            n_start = n_end

        self.register_buffer("vids", vids)
        self.register_buffer("s_pids", s_pids)
        self.register_buffer("s_pfids", s_pfids)
        self.register_buffer("metadata", torch.tensor(metadata).float())
        self.register_buffer("s_mids", s_mids)
        self.register_buffer("nids", nids)
        self.register_buffer("source_nids", source_nids)
        self.register_buffer("node_id2source_id", node_id2source_id)

        ## Prepare info buffers for tied nodes ##
        self.tied2source_nids = []
        for source_ns, item in node2tiednodes.items():
            if len(item[0]) > 1: # If the length is 1, then everything is already accumulated in the source node's parflow
                num_par_flows = source_ns._param_flow_range[1] - source_ns._param_flow_range[0]
                pfid_start = source_ns._param_flow_range[0]
                ch_nodes = item[0]

                ch_pfids = torch.empty([len(ch_nodes)], dtype = torch.long)
                for ch_id, ch_ns in enumerate(ch_nodes):
                    ch_pfids[ch_id] = ch_ns._param_flow_range[0]

                self.tied2source_nids.append([pfid_start, num_par_flows, ch_pfids])

        self.params = nn.Parameter(params)
        # Due to the custom inplace backward pass implementation, we do not track 
        # gradient of PC parameters by PyTorch.
        self.params.requires_grad = False

        self.num_vars_per_node = num_vars

        self.param_flows = None

        # A derived rearrangement of `params` held only inside a `pyjuice.fast_inference` scope; see
        # `_ensure_fast_inference_params`. Not a buffer and not saved: it is recomputed per scope.
        self._fast_inference_params = None
        # Its sibling: the bf16 emission table the dense GEMM forward may hold under
        # `fast_inference(allow_bf16_params = True)`. Declared here for the same reason -- so the
        # attribute always exists and the two derived copies are visibly one family.
        self._gemm_bf16_params = None
        # And the copies a parameterization of the layer's nodes derives from `params` inside the scope (the
        # `LowRank(top_k)` leaves' category-major log tables), by name: the same family, dropped with the others.
        self._fast_inference_extras = dict()

        # Whether the JIT-built Triton kernels have been constructed yet. Separate from whether they are
        # non-None: a distribution may legitimately have no kernel for a stage, and we must not retry.
        self._mars_kernel_built = False
        self._flows_kernel_built = False

        self.device = torch.device("cpu")

        self._used_external_params = False

        self.n_block_size = self._get_num_nodes_gcd()

        # Batch size of parameters in the previous forward pass
        self._param_batch_size = 1
    
    def to(self, device):
        # Normalize to a `torch.device` (int ordinal / string / `torch.device`), matching
        # `TensorCircuit.to`, so `self.device.type`/`.index` accesses below and elsewhere are valid.
        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        else:
            device = torch.device(device)

        # The copy is derived from `params` and lives on the old device; a move must not leave a
        # kernel on the new one reading it.
        self._release_fast_inference_params()

        nn.Module.to(self, device = device)

        # Take special care to `tied2source_nids`
        for i in range(len(self.tied2source_nids)):
            self.tied2source_nids[i][2] = self.tied2source_nids[i][2].to(device)

        # Allocated by a backward as a plain attribute, so `nn.Module.to` does not move it
        if self.param_flows is not None:
            self.param_flows = self.param_flows.to(device)

        self.device = device

    def _ensure_fast_inference_params(self, kwargs = None):
        """
        Build this layer's derived parameter copy if a `pyjuice.fast_inference` scope wants one.

        Lazy, and called from the forward, so a circuit that is never run inside the scope never
        pays for a copy. Returns the copy, or `None` when there is no scope, when the scope forbade
        copies, or when the distribution has no use for one.

        The forward's `kwargs` are handed on so the distribution can decline for THIS call: the copy
        is only worth its memory when the call actually reads it, and a full emission-table duplicate
        (494 MB on the CoDD circuit) allocated for a forward that never touches it is pure waste.
        """
        if self._fast_inference_params is not None:
            return self._fast_inference_params
        if not param_copies_allowed():
            return None

        derived = self.dist.build_fast_inference_params(self, kwargs)
        if derived is None:
            return None

        self._fast_inference_params = derived
        register_layer(self)
        return derived

    def _release_fast_inference_params(self, poison: bool = False):
        """
        Drop the derived copy. Called when the scope exits, and defensively from every in-repo path
        that writes `params` -- a copy that outlived a parameter change would be silently stale.
        """
        # The sorted-candidate cache holds a full-size COPY of the caller's evidence (3 MiB at
        # B=8/V=32/K=1024, 12 MiB at B=32) and is keyed by input identity, so nothing ever evicts it:
        # without this it stays resident for the layer's lifetime, and survives `pc.to('cpu')` still
        # pinning device memory. It is a per-step cache; every path that reaches here has invalidated
        # the step it belonged to.
        self._fw_sorted_cache = None

        # The bf16 emission table the dense GEMM forward may hold (see `_gemm_emission_table`). It is
        # DERIVED FROM `params`, so every path that reaches here -- scope exit, `to`, `mini_batch_em`,
        # `_init_parameters` -- must drop it or the next forward reads a stale copy of parameters that
        # have since changed, silently and in reduced precision. Poisoned on the same terms as the
        # transposed table below: the two are one family and must fail the same way.
        bf16 = self._gemm_bf16_params
        self._gemm_bf16_params = None
        if poison and bf16 is not None:
            bf16.fill_(float("nan"))
            self._poisoned_gemm_bf16_params = bf16

        # (the copies a parameterization of the layer's nodes holds: on the same terms)
        extras = self.__dict__.get("_fast_inference_extras")
        if extras:
            self._fast_inference_extras = dict()
            if poison:
                for t in extras.values():
                    t.fill_(float("nan"))
                self._poisoned_fast_inference_extras = extras

        derived = self._fast_inference_params
        if derived is None:
            return
        self._fast_inference_params = None
        if poison:
            # Keep the allocation alive and make it NaN, so a reader that somehow still holds this
            # pointer produces an obvious result instead of whatever the allocator recycles into it.
            derived.fill_(float("nan"))
            self._poisoned_fast_inference_params = derived

    def init_param_flows(self, flows_memory: float = 1.0):
        batch_size = self._param_batch_size
        if self.param_flows is None \
                or (self.param_flows.dim() == 1 and batch_size > 1) \
                or (self.param_flows.dim() == 2 and batch_size != self.param_flows.size(1)):
            if batch_size == 1:
                shape = [self.num_param_flows]
            else:
                shape = [self.num_param_flows, batch_size]
            self.param_flows = torch.zeros(shape, device = self.device)
        else:
            assert self.param_flows.size(0) == self.num_param_flows
            if flows_memory == 0.0:
                self.param_flows.zero_()            # (a write pass, not a read-scale-write: see `TensorCircuit.init_param_flows`)
            elif flows_memory < 1.0:
                self.param_flows[:] *= flows_memory

        return None

    def _cuda_backward_ok(self) -> bool:
        """Static precondition for the non-atomic CUDA backward fast-path (computed once, cached): each
        node's param_flow region must be written by exactly one block, i.e. `s_pfids` distinct (untied)
        and 16B-aligned (multiples of 4), and `s_pfids`/`vids` contiguous. False (=> Triton) for tied
        input nodes or unusual layouts."""
        if self._bk_cuda_ok is None:
            sp = self.s_pfids
            self._bk_cuda_ok = bool(
                sp.is_contiguous() and self.vids.is_contiguous()
                and (sp % 4 == 0).all().item()
                and sp.unique().numel() == sp.numel()
            )
        return self._bk_cuda_ok

    def forward(self, data: torch.Tensor, node_mars: torch.Tensor, params: Optional[Dict] = None,
                missing_mask: Optional[torch.Tensor] = None, _batch_first: bool = True,
                _apply_missing_mask_only: bool = False, node_runs: Optional[Sequence[Tuple[int, int]]] = None,
                **kwargs):
        if node_runs is not None:
            return self._forward_runs(data, node_mars, node_runs, params = params, missing_mask = missing_mask,
                                      _batch_first = _batch_first, **kwargs)

        self._used_external_params = (params is not None)

        if params is None:
            params = self.params
        else:
            params = params["params"]

        assert params.dim() == 1

        # (an external parameterization's pass reads the data and the evidence as the caller gave them: the
        #  distribution's preprocessing below may hand its kernels re-ordered copies)
        if self.parameterization is not None:
            given = (data, dict(kwargs, missing_mask = missing_mask, _batch_first = _batch_first))

        if "cuda" in self.device.type:
            # Need to flatten data to ensure the memory is aligned following [num_vars, batch_size]
            data = data.reshape(-1).contiguous()

            tot_num_nodes = node_mars.size(0)
            batch_size = node_mars.size(1)
            node_offset = self._output_ind_range[0]

            layer_num_nodes = self._output_ind_range[1] - self._output_ind_range[0]

            # :note: guard on whether the kernel has been BUILT, not on whether it is non-None.
            #        `provided()` is False for a None value, so distributions whose `fw_mar_fn` compiles
            #        to nothing (e.g. the base-class no-op) re-entered this every single call --  and
            #        `_compile_triton_kernel` re-parses Python source with `inspect`/`tokenize`, costing
            #        ~0.4 ms per call. Caching the None makes it happen once.
            if not self._mars_kernel_built:
                if self.fw_mar_fn is not None:
                    self._mars_kernel = self._compile_triton_kernel(self._mars_kernel_template, mar_fn = self.fw_mar_fn)
                else:
                    self._mars_kernel = None
                self._mars_kernel_built = True

            BLOCK_SIZE = 1024

            grid = (triton.cdiv(layer_num_nodes * batch_size, BLOCK_SIZE),)

            # (an external parameterization writing every node value of the layer this call: the distribution's kernels,
            #  whose values it would overwrite, skipped -- its backward is the layer's whole backward too)
            replaced = self.parameterization is not None and self.parameterization.input_forward_replaces(self, given[1])

            if not _apply_missing_mask_only:
                # (not where the distribution's post-processing kernels write every node value of the layer this call)
                if self._mars_kernel is not None and not replaced and not self.dist.post_fw_writes_all(self, kwargs):
                    self._mars_kernel[grid](
                        params_ptr = self.params, 
                        node_mars_ptr = node_mars, 
                        data_ptr = data, 
                        vids_ptr = self.vids, 
                        s_pids_ptr = self.s_pids, 
                        metadata_ptr = self.metadata, 
                        s_mids_ptr = self.s_mids, 
                        layer_num_nodes = layer_num_nodes, 
                        batch_size = batch_size, 
                        num_vars_per_node = self.num_vars_per_node, 
                        nv_block_size = triton.next_power_of_2(self.num_vars_per_node),
                        node_offset = node_offset, 
                        BLOCK_SIZE = BLOCK_SIZE, 
                        num_warps = 8
                    )
            else:
                assert missing_mask is not None, "`missing_mask` should be provided when `_apply_missing_mask_only = True`."

            # Apply post-processing kernels
            #
            # Built here rather than at scope entry so that a circuit never run inside the scope
            # never pays for a copy, and so the scope needs no list of the circuits it covers.
            if not replaced:
                self._ensure_fast_inference_params(kwargs)
                # Handed to the distribution like the backward's `_bk_launch_common`, and from the start:
                # `preprocess_fw_kwargs` is where a distribution may first decide between kernel sets.
                fw_launch_common = self._fw_launch_common(data, node_mars)
                kwargs["_fw_launch_common"] = fw_launch_common
                self.dist.preprocess_fw_kwargs(self, kwargs)
                self.dist.set_custom_kernel_kwargs(kwargs)
                kwargs["_fw_data"] = data
                self._run_post(self.post_fw_fns, kwargs, fw_launch_common)
                kwargs.pop("_fw_launch_common", None)

            # An external parameterization: the values of the node vectors it was given tensors for, over the shared
            # ones (the missing mask below applies to them too)
            if self.parameterization is not None:
                self.parameterization.input_forward(self, given[0], node_mars, given[1])

            # Apply missing mask if required
            if missing_mask is not None:
                assert self.num_vars_per_node == 1, "`missing_mask` only supported for univariate distributions."

                mask_dim = missing_mask.dim()
                if mask_dim == 1:
                    mode = 0
                elif _batch_first or self.pc_num_vars == missing_mask.size(1):
                    mode = 1
                else:
                    mode = 2

                grid = (triton.cdiv(layer_num_nodes * batch_size, BLOCK_SIZE),)

                self._fw_missing_mask_kernel[grid](
                    missing_mask_ptr = missing_mask,
                    node_mars_ptr = node_mars, 
                    vids_ptr = self.vids, 
                    num_vars = self.pc_num_vars,
                    layer_num_nodes = layer_num_nodes, 
                    batch_size = batch_size, 
                    node_offset = node_offset, 
                    BLOCK_SIZE = 1024, 
                    mode = mode,
                    num_warps = 8
                )

        else:
            raise NotImplementedError("CPU forward fn for input nodes is not implemented.")

    def _forward_runs(self, data: torch.Tensor, node_mars: torch.Tensor, node_runs: Sequence[Tuple[int, int]],
                      params: Optional[Dict] = None, missing_mask: Optional[torch.Tensor] = None,
                      _batch_first: bool = True, **kwargs):
        """
        `forward` for the nodes in `node_runs` only -- `(start, end)` ranges of the layer's nodes (layer-local ids):
        the same two kernels, launched per run on views of the per-node tables and of `node_mars` that start at it,
        so every node they write gets the bits the whole layer's launch gives it. The kernels take the node count as a
        constant, so a run is rounded up to a power of two of nodes within the layer: it may recompute nodes next to
        it, from the same data, to the same values. Distributions with post-processing kernels (whose launches cover
        the whole layer) run their whole layer.
        """
        if self.post_fw_fns:
            raise ValueError(f"`node_runs`: a {type(self.dist).__name__} layer runs post-processing kernels over all "
                             f"of its nodes; run its whole layer.")
        self._used_external_params = (params is not None)
        if "cuda" not in self.device.type:
            raise NotImplementedError("CPU forward fn for input nodes is not implemented.")

        data = data.reshape(-1).contiguous()
        batch_size = node_mars.size(1)
        node_offset = self._output_ind_range[0]
        layer_num_nodes = self._output_ind_range[1] - self._output_ind_range[0]

        if not self._mars_kernel_built:
            if self.fw_mar_fn is not None:
                self._mars_kernel = self._compile_triton_kernel(self._mars_kernel_template, mar_fn = self.fw_mar_fn)
            else:
                self._mars_kernel = None
            self._mars_kernel_built = True
        self._ensure_fast_inference_params(kwargs)

        if missing_mask is not None:
            assert self.num_vars_per_node == 1, "`missing_mask` only supported for univariate distributions."
            if missing_mask.dim() == 1:
                mode = 0
            elif _batch_first or self.pc_num_vars == missing_mask.size(1):
                mode = 1
            else:
                mode = 2

        for start, end in node_runs:
            num_nodes = min(triton.next_power_of_2(end - start), layer_num_nodes)
            start = min(start, layer_num_nodes - num_nodes)
            grid = (triton.cdiv(num_nodes * batch_size, 1024),)
            # The kernels write row `node_offset + i` of `node_mars` for node `i` of the tables they are given
            if self._mars_kernel is not None:
                self._mars_kernel[grid](
                    params_ptr = self.params,
                    node_mars_ptr = node_mars[start:],
                    data_ptr = data,
                    vids_ptr = self.vids[start:],
                    s_pids_ptr = self.s_pids[start:],
                    metadata_ptr = self.metadata,
                    s_mids_ptr = self.s_mids[start:],
                    layer_num_nodes = num_nodes,
                    batch_size = batch_size,
                    num_vars_per_node = self.num_vars_per_node,
                    nv_block_size = triton.next_power_of_2(self.num_vars_per_node),
                    node_offset = node_offset,
                    BLOCK_SIZE = 1024,
                    num_warps = 8
                )
            if missing_mask is not None:
                self._fw_missing_mask_kernel[grid](
                    missing_mask_ptr = missing_mask,
                    node_mars_ptr = node_mars[start:],
                    vids_ptr = self.vids[start:],
                    num_vars = self.pc_num_vars,
                    layer_num_nodes = num_nodes,
                    batch_size = batch_size,
                    node_offset = node_offset,
                    BLOCK_SIZE = 1024,
                    mode = mode,
                    num_warps = 8
                )

    def _fw_launch_common(self, data: torch.Tensor, node_mars: torch.Tensor):
        """The launch arguments every forward post-processing kernel shares, for a flattened `data` and a
        `node_mars` to write. A method rather than a dict built inline (as the backward's is) because a
        distribution timing alternative kernel sets from inside the BACKWARD has to run the forward too,
        into a scratch `node_mars` -- see `SoftEvidenceCategorical`'s `_tune_dense_choice`."""
        layer_num_nodes = self._output_ind_range[1] - self._output_ind_range[0]

        return dict(
            params_ptr = self.params,
            node_mars_ptr = node_mars,
            data_ptr = data,
            vids_ptr = self.vids,
            s_pids_ptr = self.s_pids,
            metadata_ptr = self.metadata,
            s_mids_ptr = self.s_mids,
            nids_ptr = self.nids,
            layer_num_nodes = layer_num_nodes,
            batch_size = node_mars.size(1),
            num_vars_per_node = self.num_vars_per_node,
            nv_block_size = triton.next_power_of_2(self.num_vars_per_node),
            node_offset = self._output_ind_range[0],
            num_warps = 8,
        )

    def _run_post(self, fns, kwargs, launch_common):
        """Launch a post-processing list (`post_fw_fns` / `post_bp_fns`) as the forward / backward do.

        Each `(kernel, cond_fn, prep_kwargs_fn)` fires when `cond_fn` holds, with `launch_common` plus
        what `prep_kwargs_fn` returns. Factored out so a distribution can replay exactly this, into
        scratch buffers, to time alternatives."""
        batch_size = launch_common["batch_size"]
        for (kernel, cond_fn, prep_kwargs_fn) in fns:
            if not cond_fn(self, kwargs):
                continue

            kwargs["batch_size"] = batch_size
            target_kwargs, grid = prep_kwargs_fn(self, kwargs)

            if grid is None:
                grid = (triton.cdiv(launch_common["layer_num_nodes"] * batch_size, target_kwargs["BLOCK_SIZE"]),)

            kernel[grid](**launch_common, **target_kwargs)

    def backward(self, data: torch.Tensor, node_flows: torch.Tensor, 
                 node_mars: torch.Tensor, params: Optional[Dict] = None,
                 logspace_flows: bool = False, missing_mask: Optional[torch.Tensor] = None, 
                 _batch_first: bool = True, **kwargs):
        """
        data: [num_vars, B]
        node_flows: [num_nodes, B]
        node_mars: [num_nodes, B]
        """

        if params is None:
            params = self.params
        else:
            params = params["params"]

        assert params.dim() == 1

        # An external parameterization: the layer's backward is its descriptor's where its node vectors were given tensors
        # (True: done -- the parameter flows, the evidence's and the tensors' gradients); else the plain leaf's below
        compute_param_flows = kwargs.pop("_compute_param_flows", True)
        # (`param_flows_mask`: the samples whose flows the parameter flows take -- the parameterization's, where it
        # takes one, else the plain leaf's: the other samples' node flows zero for its kernels, its rows restored after)
        pmask = kwargs.get("param_flows_mask")
        if pmask is not None and self.parameterization is not None and \
                not self.parameterization.honors_param_flows_mask:
            raise NotImplementedError(f"{self.parameterization.get_signature()} does not take `param_flows_mask`.")
        if self.parameterization is not None and self.parameterization.input_backward(
                self, data, node_flows, node_mars, kwargs, logspace_flows = logspace_flows, missing_mask = missing_mask,
                batch_first = _batch_first, compute_param_flows = compute_param_flows):
            return None
        kwargs.pop("param_flows_mask", None)
        kept = None
        # (a leaf without parameter flows -- evidence-only distributions, `num_param_flows` 0 -- has nothing for the mask
        # to keep out: its rows neither saved nor masked)
        if pmask is not None and self.param_flows is not None and self.param_flows.numel() > 0:
            grads = [k for k in getattr(self.dist, "call_kwargs", ()) if k.endswith("_grad") and kwargs.get(k) is not None]
            if grads:
                raise NotImplementedError(f"`param_flows_mask` with the gradients {grads}: the plain leaf's kernels "
                                          f"make both from the same node flows.")
            sid, eid = self._output_ind_range
            kept = node_flows[sid:eid].clone()
            node_flows[sid:eid].masked_fill_(~pmask[None, :], -float("inf") if logspace_flows else 0.0)

        if "cuda" in self.device.type:
            # Need to flatten data to ensure the memory is aligned following [num_vars, batch_size]
            data = data.reshape(-1).contiguous()

            tot_num_nodes = node_flows.size(0)
            batch_size = node_flows.size(1)
            node_offset = self._output_ind_range[0]

            layer_num_nodes = self._output_ind_range[1] - self._output_ind_range[0]

            # Missing mask
            num_vars = None
            if missing_mask is None:
                missing_mask_mode = 0
            else:
                if missing_mask.dim() == 1:
                    missing_mask_mode = 1
                    num_vars = missing_mask.size(0)
                elif _batch_first or num_vars == missing_mask.size(1):
                    missing_mask_mode = 2
                    num_vars = missing_mask.size(1)
                else:
                    missing_mask_mode = 3
                    num_vars = missing_mask.size(0)

            # Optional per-distribution CUDA backward fast-path (e.g. Categorical smem-histogram):
            # replaces the Triton _flows kernel below when the gate holds. The post-processing kernels
            # and missing-mask handling are unaffected. Falls back to Triton otherwise.
            cuda_handled = False
            if (INPUT_FLOW_CUDA and self.bk_flow_cuda_fn is not None
                    and missing_mask is None and self.num_vars_per_node == 1
                    and node_flows.is_cuda and node_flows.is_contiguous() and node_flows.dtype == torch.float32
                    and self.param_flows is not None and self.param_flows.is_contiguous()
                    and self._cuda_backward_ok()):
                cuda_handled = self.bk_flow_cuda_fn(
                    self.param_flows, node_flows, data, self.vids, self.s_pfids,
                    layer_num_nodes, batch_size, node_offset, bool(logspace_flows))

            # See the note in `forward`: cache the built kernel even when it is None.
            if not cuda_handled and not self._flows_kernel_built:
                if self.bk_flow_fn is not None:
                    self._flows_kernel = self._compile_triton_kernel(self._flows_kernel_template, flow_fn = self.bk_flow_fn)
                else:
                    self._flows_kernel = None
                self._flows_kernel_built = True

            BLOCK_SIZE = 1024
            TILE_SIZE_K = 1

            grid = (triton.cdiv(layer_num_nodes * batch_size, BLOCK_SIZE),)

            # `param_flows is not None` guards the same hazard the CUDA fast-path above already checks:
            # `backward(compute_param_flows = False)` never allocates `param_flows`, so this emission-flow
            # kernel -- whose sole job is to accumulate into it -- would dereference a null pointer and
            # die at Triton COMPILE time with a bare `NoneType has no attribute 'type'`. Nothing to
            # accumulate into means nothing to do; node / element flows come from the inner layers and
            # are unaffected. Reached by a direct `pc.backward(compute_param_flows = False)`; queries
            # pass a flow-only `input_layer_fn` and never come through here.
            # (nor where `param_flows` is empty -- an evidence-only distribution: nothing to accumulate either)
            if (not cuda_handled) and self.provided("_flows_kernel") and self._flows_kernel is not None \
                    and self.param_flows is not None and self.param_flows.numel() > 0:
                self._flows_kernel[grid](
                    params_ptr = self.params,
                    param_flows_ptr = self.param_flows,
                    node_flows_ptr = node_flows, 
                    node_mars_ptr = node_mars,
                    data_ptr = data, 
                    missing_mask_ptr = missing_mask,
                    vids_ptr = self.vids, 
                    s_pids_ptr = self.s_pids,
                    s_pfids_ptr = self.s_pfids,
                    metadata_ptr = self.metadata, 
                    s_mids_ptr = self.s_mids, 
                    layer_num_nodes = layer_num_nodes, 
                    batch_size = batch_size, 
                    num_vars_per_node = self.num_vars_per_node, 
                    num_vars = num_vars,
                    nv_block_size = triton.next_power_of_2(self.num_vars_per_node),
                    node_offset = node_offset, 
                    BLOCK_SIZE = BLOCK_SIZE, 
                    logspace_flows = logspace_flows,
                    missing_mask_mode = missing_mask_mode,
                    TILE_SIZE_K = 1,
                    num_warps = 8
                )

            # Apply post-processing kernels
            self.dist.set_custom_kernel_kwargs(kwargs)

            # A post-processing kernel that accumulates its own flows must not fire at a MASKED position:
            # the forward marginalizes such a leaf (`_fw_missing_mask_kernel` overwrites `node_mars` with
            # 0), so the only correct statistic there is the one `bk_flow_mask_fn` writes below, and
            # anything else double counts against a normalizer the forward already discarded. `backward`
            # takes `missing_mask` as a named argument, so it is NOT in `**kwargs` -- hand it to the prep
            # functions explicitly. They pass it on only to the kernels that need it, so distributions
            # whose post-processing is mask-independent are unaffected.
            kwargs["_missing_mask"] = missing_mask
            kwargs["_missing_mask_mode"] = missing_mask_mode
            kwargs["_missing_mask_num_vars"] = num_vars if num_vars is not None else 0

            # The launch arguments every post-processing kernel shares. Also handed to the distribution
            # (as `_bk_launch_common`) so it can time alternative kernel sets against each other into
            # scratch buffers before committing to one -- see `SoftEvidenceCategorical`'s
            # `_dense_worth_it`.
            bk_launch_common = dict(
                params_ptr = self.params,
                param_flows_ptr = self.param_flows,
                node_flows_ptr = node_flows,
                node_mars_ptr = node_mars,
                data_ptr = data,
                vids_ptr = self.vids,
                s_pids_ptr = self.s_pids,
                s_pfids_ptr = self.s_pfids,
                metadata_ptr = self.metadata,
                s_mids_ptr = self.s_mids,
                nids_ptr = self.nids,
                layer_num_nodes = layer_num_nodes,
                batch_size = batch_size,
                num_vars_per_node = self.num_vars_per_node,
                num_vars = num_vars,
                nv_block_size = triton.next_power_of_2(self.num_vars_per_node),
                node_offset = node_offset,
                logspace_flows = logspace_flows,
                num_warps = 8,
            )
            kwargs["_bk_launch_common"] = bk_launch_common
            self._run_post(self.post_bp_fns, kwargs, bk_launch_common)
            kwargs.pop("_bk_launch_common", None)

            # Handle the masked input nodes: their flows go to the parameter flows only, so there is nothing to do
            # without them (`backward(compute_param_flows = False)` never allocates `param_flows`, and the kernel
            # would not compile against None)
            if missing_mask is not None and self.bk_flow_mask_fn is not None and self.param_flows is not None:
                self._backward_missing(node_flows, missing_mask, missing_mask_mode, num_vars,
                                       logspace_flows)
        else:
            raise NotImplementedError("CPU backward fn for input nodes is not implemented.")
        if kept is not None:
            node_flows[self._output_ind_range[0]:self._output_ind_range[1]] = kept

    def _backward_missing(self, node_flows: torch.Tensor, missing_mask: torch.Tensor,
                          missing_mask_mode: int, num_vars: Optional[int],
                          logspace_flows: bool):
        """Accumulate the flows of the MARGINALIZED positions.

        A marginalized leaf has no observation, so `bk_flow_mask_fn` spreads its flow over the whole
        support -- every category of a `Categorical`, both moments of a `Gaussian`. Doing that once per
        (node, batch, category) is what made a `missing_mask` cost 40-150x a plain backward: at 126464
        categories and 1024 latents a single masked position is 130M flow updates, and because the loop
        bound comes from `num_cats` rather than from the mask, the walk ran even where nothing was masked.

        Every `bk_flow_mask_fn` is LINEAR in `flows` -- it adds `flow * g(theta_n)` for some `g` that
        depends only on the node's own parameters -- so the batch axis can be summed away first:

            sum over masked b of  flow[n, b] * g(theta_n)  ==  (sum over masked b of flow[n, b]) * g(theta_n)

        which is exactly the per-node form `add_missing_flows` already walks. That collapses the work to
        one pass over (source node, category): the batch axis disappears, tied nodes collapse onto their
        source (8x and 32x respectively on a homogeneous HMM), the mask decides which nodes have any flow
        at all instead of which lanes may write, and the scatter loses its atomics because each
        (row, category) then has a single owner.

        Summing before scattering also makes the result deterministic, where the atomics it replaces were
        not; it is not bit-identical to the old path for that reason.
        """
        assert self.num_vars_per_node == 1, "`missing_mask` only supported for univariate distributions."

        sid, eid = self._output_ind_range

        flows = node_flows[sid:eid]                                # [layer_num_nodes, batch_size]
        if logspace_flows:
            flows = flows.exp()

        vids = self.vids.view(-1)                                  # univariate, so one id per node
        if missing_mask_mode == 1:
            node_miss = missing_mask[vids].unsqueeze(1)            # [layer_num_nodes, 1]
        elif missing_mask_mode == 2:
            node_miss = missing_mask[:,vids].t()                   # [layer_num_nodes, batch_size]
        else:
            node_miss = missing_mask[vids]                         # [layer_num_nodes, batch_size]

        miss_flows = (flows * node_miss).sum(dim = 1)

        # `add_missing_flows` indexes `node_flows` globally, so hand it a full-length vector. Cached
        # because it is one float per node in the WHOLE circuit -- small, but not worth reallocating.
        buf = getattr(self, "_missing_nflows_buf", None)
        if buf is None or buf.size(0) != node_flows.size(0) or buf.device != node_flows.device:
            buf = torch.zeros([node_flows.size(0)], dtype = torch.float32, device = node_flows.device)
            self._missing_nflows_buf = buf
        buf[sid:eid] = miss_flows

        self.add_missing_flows(buf, logspace_flows = False, scale = 1.0)

    def sample(self, samples: torch.Tensor, node_flows: torch.Tensor, missing_mask: Optional[torch.Tensor] = None, 
               params: Optional[torch.Tensor] = None, seed: Optional[int] = None, **kwargs):
        """
        samples:       [num_vars, B]
        missing_mask:  [num_vars, B] or [num_vars] or None
        node_flows:    [num_nodes, B]
        """

        # (an external parameterization's draw where its node vectors were given tensors)
        if self.parameterization is not None and self.parameterization.input_sample(self, samples, node_flows, kwargs,
                                                                                     seed = seed):
            return None

        if params is None:
            params = self.params
        else:
            params = params["params"]

        assert params.dim() == 1

        if len(self.dist.sampling_fns) == 0:
            if "cuda" in self.device.type:

                sid, eid = self._output_ind_range
                tot_num_nodes = node_flows.size(0)
                batch_size = node_flows.size(1)
                node_offset = self._output_ind_range[0]

                # Get all node ids with non-zero flow
                nflow_xids, nflow_yids = torch.where(node_flows[sid:eid,:] > 1e-8)
                num_activ_nodes = nflow_xids.size(0)

                if not self.provided("_sample_kernel"):
                    self._sample_kernel = self._compile_triton_kernel(self._sample_kernel_template, sample_fn = self.sample_fn)

                BLOCK_SIZE = 1024

                grid = (triton.cdiv(num_activ_nodes, BLOCK_SIZE),)

                self._sample_kernel[grid](
                    samples_ptr = samples, 
                    params_ptr = params,
                    nflow_xids_ptr = nflow_xids, 
                    nflow_yids_ptr = nflow_yids, 
                    vids_ptr = self.vids, 
                    s_pids_ptr = self.s_pids, 
                    metadata_ptr = self.metadata,
                    s_mids_ptr = self.s_mids,
                    num_activ_nodes = num_activ_nodes, 
                    num_vars_per_node = self.num_vars_per_node, 
                    nv_block_size = triton.next_power_of_2(self.num_vars_per_node),
                    batch_size = batch_size, 
                    BLOCK_SIZE = BLOCK_SIZE,
                    seed = seed if seed is not None else random.randint(0, int(1e8))
                )

            else:
                raise NotImplementedError("CPU sample fn for input nodes is not implemented.")

        else:
            for (kernel, cond_fn, prep_kwargs_fn) in self.dist.sampling_fns:
                if not cond_fn(self, kwargs):
                    continue

                batch_size = node_flows.size(1)

                # Get all node ids with non-zero flow
                sid, eid = self._output_ind_range
                nflow_xids, nflow_yids = torch.where(node_flows[sid:eid,:] > 1e-8)
                num_activ_nodes = nflow_xids.size(0)

                kwargs["num_activ_nodes"] = num_activ_nodes
                kwargs["batch_size"] = batch_size
                target_kwargs, grid = prep_kwargs_fn(self, kwargs)

                if grid is None:
                    grid = (triton.cdiv(num_activ_nodes, target_kwargs["BLOCK_SIZE"]),)

                kernel[grid](
                    samples_ptr = samples, 
                    params_ptr = params,
                    nflow_xids_ptr = nflow_xids, 
                    nflow_yids_ptr = nflow_yids, 
                    vids_ptr = self.vids, 
                    s_pids_ptr = self.s_pids, 
                    metadata_ptr = self.metadata,
                    s_mids_ptr = self.s_mids,
                    num_activ_nodes = num_activ_nodes, 
                    num_vars_per_node = self.num_vars_per_node, 
                    nv_block_size = triton.next_power_of_2(self.num_vars_per_node),
                    batch_size = batch_size,
                    seed = seed if seed is not None else random.randint(0, int(1e8)),
                    **target_kwargs
                )

    def mini_batch_em(self, step_size: float, pseudocount: float = 0.0, keep_zero_params: bool = False):
        # This writes `params` from a Triton kernel, which PyTorch's version counter never sees, so
        # nothing downstream could notice a derived copy going stale. Drop it here instead.
        self._release_fast_inference_params()

        if not self._used_external_params:
            # Normalize and update parameters
            with torch.no_grad():

                if "cuda" in self.device.type:

                    # Accumulate parameter flows of tied nodes
                    for i in range(len(self.tied2source_nids)):
                        pfid_start, num_par_flows, ch_pfids = self.tied2source_nids[i]
                        num_coalesced_blocks = ch_pfids.size(0)

                        if num_coalesced_blocks <= 1024:
                            BLOCK_N = triton.next_power_of_2(num_coalesced_blocks)
                            BLOCK_M = min(1024 // BLOCK_N, num_par_flows)

                            grid = (triton.cdiv(num_par_flows, BLOCK_M),)

                            self._pflow_accum_kernel[grid](
                                param_flows_ptr = self.param_flows,
                                pfid_start = pfid_start,
                                ch_pfids_ptr = ch_pfids,
                                num_coalesced_blocks = num_coalesced_blocks,
                                num_par_flows = num_par_flows,
                                BLOCK_M = BLOCK_M,
                                BLOCK_N = BLOCK_N
                            )
                        else:
                            raise NotImplementedError("Unsupported number of coalesced parameter flows.")


                    layer_num_source_nodes = self.source_nids.size(0)

                    constexprs = device_scalars([step_size, pseudocount], self.device, dtype = torch.float32)

                    # The distribution's own kernel for the layer's update, where it has one and takes this layer
                    # (`Distribution.get_em_layer_fn`); else `em_fn` in the template below
                    if self.em_layer_fn is not None and self.em_layer_fn(self, constexprs, keep_zero_params):
                        return None

                    if not self.provided("_em_kernel"):
                        self._em_kernel = self._compile_triton_kernel(self._em_kernel_template, em_fn = self.em_fn)

                    if hasattr(self.dist, "em_block_size"):
                        BLOCK_SIZE = self.dist.em_block_size
                    else:
                        BLOCK_SIZE = 1024

                    grid = (triton.cdiv(layer_num_source_nodes, BLOCK_SIZE),)

                    self._em_kernel[grid](
                        params_ptr = self.params,
                        param_flows_ptr = self.param_flows,
                        s_pids_ptr = self.s_pids,
                        s_pfids_ptr = self.s_pfids,
                        metadata_ptr = self.metadata,
                        s_mids_ptr = self.s_mids,
                        source_nids_ptr = self.source_nids,
                        constexprs_ptr = constexprs,
                        layer_num_source_nodes = layer_num_source_nodes,
                        keep_zero_params = keep_zero_params,
                        BLOCK_SIZE = BLOCK_SIZE,
                        num_warps = 8
                    )

                else:
                    raise NotImplementedError("CPU minibatch em fn for input nodes is not implemented.")

    def eval_partition_fn(self, node_mars: torch.Tensor, params: Optional[Dict] = None):
        """
        Evaluate the partition function.
        node_mars: [num_nodes]
        """

        if params is None:
            params = self.params
        else:
            params = params["params"]

        assert params.dim() == 1

        if "cuda" in self.device.type:
            node_offset = self._output_ind_range[0]
            layer_num_nodes = self._output_ind_range[1] - self._output_ind_range[0]

            if not self.provided("_partition_fn_kernel"):
                self._partition_fn_kernel = self._compile_triton_kernel(self._partition_fn_kernel_template, partition_fn = self.fw_partition_fn)

            if self._need_2nd_kernel_dim():
                BLOCK_SIZE = 32
                TILE_SIZE_K = 32
            else:
                BLOCK_SIZE = 1024
                TILE_SIZE_K = 1

            grid = (triton.cdiv(layer_num_nodes, BLOCK_SIZE),)

            self._partition_fn_kernel[grid](
                params_ptr = self.params,
                node_mars_ptr = node_mars,
                s_pids_ptr = self.s_pids,
                metadata_ptr = self.metadata,
                s_mids_ptr = self.s_mids,
                layer_num_nodes = layer_num_nodes,
                node_offset = node_offset,
                BLOCK_SIZE = BLOCK_SIZE,
                TILE_SIZE_K = TILE_SIZE_K,
                num_warps = 8
            )

        else:
            raise NotImplementedError("CPU minibatch partition fn for input nodes is not implemented.")

    def _missing_flows_tile(self, are_source_nodes: bool):
        """[BLOCK_SIZE, TILE_SIZE_K] for the missing-flow walk over (node, category).

        Spend the tile on the CATEGORY axis first and give each program as few nodes as possible. The
        grid is one dimensional over nodes, so BLOCK_SIZE alone decides how many CTAs there are, and the
        [BLOCK_SIZE, TILE_SIZE_K] tile lives in registers -- widening it over nodes costs occupancy while
        buying nothing, because the loop still runs `num_cats / TILE_SIZE_K` times either way. Measured on
        1024 source nodes x 126464 categories, the whole walk:

            BLOCK_SIZE  1 / TILE 1024 ->  2.36 ms      (grid 1024)
            BLOCK_SIZE  2 / TILE 1024 ->  3.36 ms      (grid  512)
            BLOCK_SIZE  4 / TILE 1024 ->  5.77 ms      (grid  256)
            BLOCK_SIZE  8 / TILE 1024 -> 10.24 ms      (grid  128)
            BLOCK_SIZE 32 / TILE   32 -> 40.24 ms      (grid   32)  <- what this used to be

        TILE 2048 regresses to 3.43 ms, so the tile is capped at 1024 elements.
        """
        # Depends only on the compiled layer, and `metadata.max()` is a device -> host sync, so do it once
        cached = getattr(self, "_missing_flows_tile_cache", {})
        if are_source_nodes in cached:
            return cached[are_source_nodes]

        num_cats = triton.next_power_of_2(int(self.metadata.max().item())) if self.metadata.numel() > 0 else 1
        TILE_SIZE_K = max(32, min(1024, num_cats))
        # Only a support narrower than the tile leaves room for more than one node per program
        BLOCK_SIZE = max(1, min(32, 1024 // TILE_SIZE_K))

        cached[are_source_nodes] = (BLOCK_SIZE, TILE_SIZE_K)
        self._missing_flows_tile_cache = cached
        return BLOCK_SIZE, TILE_SIZE_K

    def add_missing_flows(self, node_flows: torch.Tensor, node_mars: Optional[torch.Tensor] = None, logspace_flows: bool = False,
                          scale: float = 1.0, pc_is_normalized: bool = True, _pre_accum_nflows: bool = True):
        """
        Add missing flows specified by `node_flows` to the input node parameters.
        node_flows: [num_nodes]
        """

        if not pc_is_normalized:
            sid, eid = self._output_ind_range
            node_flows[sid:eid] /= torch.exp(node_mars[sid:eid])

        if "cuda" in self.device.type:
            node_offset = self._output_ind_range[0]
            layer_num_nodes = self._output_ind_range[1] - self._output_ind_range[0]

            if not self.provided("_missing_flows_kernel"):
                assert self.bk_flow_mask_fn is not None, "The target distribution doesn't have `bk_flow_mask_fn` implemented."
                self._missing_flows_kernel = self._compile_triton_kernel(self._missing_flows_kernel_template, flow_fn = self.bk_flow_mask_fn)

            if self._need_2nd_kernel_dim():
                BLOCK_SIZE, TILE_SIZE_K = self._missing_flows_tile(_pre_accum_nflows)
            else:
                BLOCK_SIZE = 1024
                TILE_SIZE_K = 1

            if _pre_accum_nflows:
                # This launch walks the SOURCE nodes -- it indexes `source_nids`, which has one entry
                # per source node, not per node -- so its bound is `layer_num_source_nodes`. Bounding
                # it by `layer_num_nodes` instead reads `source_nids` past its end whenever the layer
                # has tied nodes, and the garbage node ids it returns are then used to gather
                # `node_flows` / `s_pids` / `s_pfids` and to scatter into `param_flows`.
                layer_num_source_nodes = self.source_nids.size(0)

                self._accum_flows_to_tied_nodes(node_flows, logspace_flows)

                grid = (triton.cdiv(layer_num_source_nodes, BLOCK_SIZE),)

                self._missing_flows_kernel[grid](
                    node_flows_ptr = node_flows,
                    params_ptr = self.params,
                    param_flows_ptr = self.param_flows,
                    s_pids_ptr = self.s_pids,
                    s_pfids_ptr = self.s_pfids,
                    metadata_ptr = self.metadata, 
                    s_mids_ptr = self.s_mids, 
                    source_nids_ptr = self.source_nids,
                    scale = scale,
                    node_offset = node_offset,
                    num_active_nodes = layer_num_source_nodes,
                    logspace_flows = logspace_flows,
                    are_source_nodes = True,
                    BLOCK_SIZE = BLOCK_SIZE,
                    TILE_SIZE_K = TILE_SIZE_K
                )

            else:
                grid = (triton.cdiv(layer_num_nodes, BLOCK_SIZE),)

                self._missing_flows_kernel[grid](
                    node_flows_ptr = node_flows,
                    params_ptr = self.params,
                    param_flows_ptr = self.param_flows,
                    s_pids_ptr = self.s_pids,
                    s_pfids_ptr = self.s_pfids,
                    metadata_ptr = self.metadata, 
                    s_mids_ptr = self.s_mids, 
                    source_nids_ptr = self.source_nids,
                    scale = scale,
                    node_offset = node_offset,
                    num_active_nodes = layer_num_nodes,
                    logspace_flows = logspace_flows,
                    are_source_nodes = False,
                    BLOCK_SIZE = BLOCK_SIZE,
                    TILE_SIZE_K = TILE_SIZE_K
                )
        else:
            raise NotImplementedError("CPU minibatch missing flow fn for input nodes is not implemented.")

    def _accum_flows_to_tied_nodes(self, node_flows: torch.Tensor, logspace_flows: bool = False):

        assert not logspace_flows, "Not implemented yet."

        if "cuda" in self.device.type:

            node_offset = self._output_ind_range[0]
            layer_num_nodes = self._output_ind_range[1] - self._output_ind_range[0]
            
            BLOCK_SIZE = 1024

            grid = (triton.cdiv(layer_num_nodes, BLOCK_SIZE),)

            self._accum_flows_to_tied_nodes_kernel[grid](
                node_flows_ptr = node_flows,
                node_id2source_id_ptr = self.node_id2source_id,
                node_offset = node_offset,
                layer_num_nodes = layer_num_nodes,
                BLOCK_SIZE = BLOCK_SIZE
            )

        else:
            raise NotImplementedError("CPU accum flow fn for input nodes is not implemented.")

    def get_param_specs(self):
        return {"params": torch.Size([self.num_parameters])}

    def get_data_dtype(self):
        """
        Get the data dtype for the distribution.
        """
        return self.nodes[0].get_data_dtype()

    @property
    def dist(self):
        """
        Get the distribution of the input layer.
        """
        return self.nodes[0].dist

    def update_parameters(self):
        for idx, ns in enumerate(self.nodes):
            if ns.is_tied():
                continue

            par_start, par_end = ns._param_range
            ns._params = self.params.data[par_start:par_end].detach().cpu().clone()

    def is_input(self):
        return True

    def __repr__(self):
        return f"InputLayer(nid_range=({self._output_ind_range[0]}, {self._output_ind_range[1]}), num_vars={len(self.layer_scope)})"

    def _reorder_nodes(self, nodes):
        node_set = set(nodes)
        reordered_untied_nodes = []
        reordered_tied_nodes = []
        added_node_set = set()
        for ns in nodes:
            if ns in added_node_set:
                continue
            if not ns.is_tied():
                reordered_untied_nodes.append(ns)
                added_node_set.add(ns)
            else:
                source_ns = ns.get_source_ns()
                if source_ns in added_node_set:
                    reordered_tied_nodes.append(ns)
                    added_node_set.add(ns)
                elif source_ns in node_set:
                    reordered_untied_nodes.append(source_ns)
                    reordered_tied_nodes.append(ns)
                    added_node_set.add(ns)
                    added_node_set.add(source_ns)
                else:
                    raise ValueError("A tied `InputNodes` should be in the same layer with its source nodes.")

        reordered_nodes = reordered_untied_nodes + reordered_tied_nodes

        assert len(reordered_nodes) == len(nodes), "Total node length should not change after reordering."

        return reordered_nodes

    def _init_parameters(self, perturbation):

        self._release_fast_inference_params()   # rewrites `params` wholesale

        p_start, p_end = 0, 0
        for ns_id, ns in enumerate(self.nodes):
            # `params` (init/copy parameters)
            if not ns.is_tied():
                p_end = p_start + ns.num_nodes * ns.dist.num_parameters()
                if ns.has_params():
                    self.params[p_start:p_end] = ns._params.to(self.device)
                else:
                    self.params[p_start:p_end] = ns.init_parameters(ret_params = True).to(self.device)

                p_start = p_end

    def _need_2nd_kernel_dim(self):
        return self.dist._need_2nd_kernel_dim()

    @staticmethod
    def _mars_kernel_template(mar_fn, params_ptr, node_mars_ptr, data_ptr, vids_ptr, s_pids_ptr, metadata_ptr, s_mids_ptr, 
                              layer_num_nodes: tl.constexpr, batch_size: tl.constexpr, 
                              num_vars_per_node: tl.constexpr, nv_block_size: tl.constexpr, node_offset: tl.constexpr, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis = 0)
        block_start = pid * BLOCK_SIZE

        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < layer_num_nodes * batch_size

        # Raw batch and (local) node id
        batch_offsets = (offsets % batch_size)
        local_offsets = (offsets // batch_size)


        if num_vars_per_node == 1:
            # Get all variable ids
            vids = tl.load(vids_ptr + local_offsets, mask = mask, other = 0)

            # Load the corresponding data
            data = tl.load(data_ptr + vids * batch_size + batch_offsets, mask = mask, other = 0)
        else:
            # Get all variable ids
            vids_offsets = tl.broadcast_to(local_offsets[:,None], (BLOCK_SIZE, nv_block_size)) * num_vars_per_node + \
                tl.broadcast_to(tl.arange(0, nv_block_size)[None,:], (BLOCK_SIZE, nv_block_size))
            vids_mask = tl.broadcast_to(mask[:,None], (BLOCK_SIZE, nv_block_size)) & \
                tl.broadcast_to((tl.arange(0, nv_block_size) < num_vars_per_node)[None,:], (BLOCK_SIZE, nv_block_size))
            vids = tl.load(vids_ptr + vids_offsets, mask = vids_mask, other = 0)

            # Load the corresponding data
            data = tl.load(data_ptr + vids * batch_size + batch_offsets, mask = vids_mask, other = 0)

        s_pids = tl.load(s_pids_ptr + local_offsets, mask = mask, other = 0)

        mars = mar_fn(local_offsets, data, params_ptr, s_pids, metadata_ptr, s_mids_ptr, mask, num_vars_per_node, BLOCK_SIZE)

        node_offsets = local_offsets + node_offset
        tl.store(node_mars_ptr + node_offsets * batch_size + batch_offsets, mars, mask = mask)

    @staticmethod
    # @triton.jit
    @triton_jit
    def _fw_missing_mask_kernel(missing_mask_ptr, node_mars_ptr, vids_ptr, num_vars,
                                layer_num_nodes: tl.constexpr, batch_size: tl.constexpr, node_offset: tl.constexpr, 
                                BLOCK_SIZE: tl.constexpr, mode: tl.constexpr):
        pid = tl.program_id(axis = 0)
        block_start = pid * BLOCK_SIZE

        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < layer_num_nodes * batch_size

        # Raw batch and (local) node id
        batch_offsets = (offsets % batch_size)
        local_offsets = (offsets // batch_size)


        # Get all variable ids
        vids = tl.load(vids_ptr + local_offsets, mask = mask, other = 0)

        # Fetch mask
        if mode == 0:
            # `mask_dim == 1`
            missing_mask = tl.load(missing_mask_ptr + vids, mask = mask, other = False)
        elif mode == 1:
            # `mask_dim == 1` and first dimension is batch
            mask_offsets = vids + batch_offsets * num_vars
            missing_mask = tl.load(missing_mask_ptr + mask_offsets, mask = mask, other = False)
        elif mode == 2:
            # `mask_dim == 1` and second dimension is batch
            mask_offsets = vids * batch_size + batch_offsets
            missing_mask = tl.load(missing_mask_ptr + mask_offsets, mask = mask, other = False)

        # Apply mask
        node_offsets = (local_offsets + node_offset) * batch_size + batch_offsets
        mars = tl.load(node_mars_ptr + node_offsets, mask = mask, other = 0.0)
        mars = tl.where(missing_mask, 0.0, mars)
        tl.store(node_mars_ptr + node_offsets, mars, mask = mask)

    @staticmethod
    def _flows_kernel_template(flow_fn, params_ptr, param_flows_ptr, node_flows_ptr, node_mars_ptr, data_ptr, missing_mask_ptr, vids_ptr, s_pids_ptr, s_pfids_ptr,
                               metadata_ptr, s_mids_ptr, logspace_flows: tl.constexpr, layer_num_nodes: tl.constexpr, 
                               batch_size: tl.constexpr, num_vars_per_node: tl.constexpr, num_vars: tl.constexpr, nv_block_size: tl.constexpr, node_offset: tl.constexpr, 
                               missing_mask_mode: tl.constexpr, BLOCK_SIZE: tl.constexpr, TILE_SIZE_K: tl.constexpr):
        pid = tl.program_id(axis = 0)
        block_start = pid * BLOCK_SIZE

        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < layer_num_nodes * batch_size

        # Raw batch and (local) node id
        batch_offsets = (offsets % batch_size)
        local_offsets = (offsets // batch_size)


        if num_vars_per_node == 1:
            # Get all variable ids
            vids = tl.load(vids_ptr + local_offsets, mask = mask, other = 0)

            # Load the corresponding data
            data = tl.load(data_ptr + vids * batch_size + batch_offsets, mask = mask, other = 0)

            # Marginalized positions are dropped here and picked up by `_backward_missing`, which sums
            # their flow over the batch and hands it to `_missing_flows_kernel_template` once per node.
            if missing_mask_mode == 1:
                missing_mask = tl.load(missing_mask_ptr + vids, mask = mask, other = False).to(tl.int1)
                mask &= (missing_mask == False)
            elif missing_mask_mode == 2:
                missing_mask = tl.load(missing_mask_ptr + batch_offsets * num_vars + vids, mask = mask, other = False).to(tl.int1)
                mask &= (missing_mask == False)
            elif missing_mask_mode == 3:
                missing_mask = tl.load(missing_mask_ptr + vids * batch_size + batch_offsets, mask = mask, other = False).to(tl.int1)
                mask &= (missing_mask == False)
        else:
            # Get all variable ids
            vids_offsets = tl.broadcast_to(local_offsets[:,None], (BLOCK_SIZE, nv_block_size)) * num_vars_per_node + \
                tl.broadcast_to(tl.arange(0, nv_block_size)[None,:], (BLOCK_SIZE, nv_block_size))
            vids_mask = tl.broadcast_to(mask[:,None], (BLOCK_SIZE, nv_block_size)) & \
                tl.broadcast_to((tl.arange(0, nv_block_size) < num_vars_per_node)[None,:], (BLOCK_SIZE, nv_block_size))
            vids = tl.load(vids_ptr + vids_offsets, mask = vids_mask, other = 0)

            # Load the corresponding data
            data = tl.load(data_ptr + vids * batch_size + batch_offsets, mask = vids_mask, other = 0)

        s_pids = tl.load(s_pids_ptr + local_offsets, mask = mask, other = 0)
        s_pfids = tl.load(s_pfids_ptr + local_offsets, mask = mask, other = 0)

        ns_offsets = (local_offsets + node_offset) * batch_size + batch_offsets
        flows = tl.load(node_flows_ptr + ns_offsets, mask = mask, other = 0)

        if logspace_flows:
            flows = tl.exp(flows)

        flow_fn(local_offsets, ns_offsets, data, flows, node_mars_ptr, params_ptr, param_flows_ptr, s_pids, s_pfids, metadata_ptr, 
                s_mids_ptr, mask, num_vars_per_node, BLOCK_SIZE)

    @staticmethod
    def _missing_flows_kernel_template(node_flows_ptr, params_ptr, param_flows_ptr, s_pids_ptr, s_pfids_ptr,
                                       metadata_ptr, s_mids_ptr, source_nids_ptr, scale, node_offset: tl.constexpr, num_active_nodes: tl.constexpr,
                                       logspace_flows: tl.constexpr, are_source_nodes: tl.constexpr, BLOCK_SIZE: tl.constexpr, TILE_SIZE_K: tl.constexpr):
        pid = tl.program_id(axis = 0)
        block_start = pid * BLOCK_SIZE

        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < num_active_nodes

        # Get the local node ids
        if are_source_nodes:
            local_offsets = tl.load(source_nids_ptr + offsets, mask = mask, other = 0)
        else:
            local_offsets = offsets

        s_pids = tl.load(s_pids_ptr + local_offsets, mask = mask, other = 0)
        s_pfids = tl.load(s_pfids_ptr + local_offsets, mask = mask, other = 0)

        ns_offsets = local_offsets + node_offset
        flows = tl.load(node_flows_ptr + ns_offsets, mask = mask, other = 0)

        if logspace_flows:
            flows = tl.exp(flows)

        flows *= scale

        # A node with no flow adds exactly zero to every statistic, and `flow_fn` below walks the node's
        # ENTIRE support (all `num_cats` categories) -- so skipping those nodes is what keeps a sparse
        # `missing_mask` proportional to the nodes it actually touches, and an all-False one free. The
        # `tl.max` is a scalar, so a tile with no live node skips the whole walk rather than masking it
        # off lane by lane.
        mask = mask & (flows != 0.0)

        missing_mask = True

        if tl.max(tl.abs(flows)) > 0.0:
            flow_fn(local_offsets, ns_offsets, data, flows, node_mars_ptr, params_ptr, param_flows_ptr, s_pids, s_pfids, metadata_ptr,
                    s_mids_ptr, mask, num_vars_per_node, BLOCK_SIZE)

    @staticmethod
    @triton_jit
    def _accum_flows_to_tied_nodes_kernel(node_flows_ptr, node_id2source_id_ptr, node_offset, layer_num_nodes, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis = 0)
        block_start = pid * BLOCK_SIZE

        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < layer_num_nodes

        source_ids = tl.load(node_id2source_id_ptr + offsets, mask = mask, other = -1)
        mask = mask & (source_ids != -1)

        flows = tl.load(node_flows_ptr + node_offset + offsets, mask = mask, other = 0)

        tl.atomic_add(node_flows_ptr + node_offset + source_ids, flows, mask = mask)

    @staticmethod
    def _partition_fn_kernel_template(partition_fn, params_ptr, node_mars_ptr, s_pids_ptr, metadata_ptr, s_mids_ptr, layer_num_nodes: tl.constexpr,
                                      node_offset: tl.constexpr, BLOCK_SIZE: tl.constexpr, TILE_SIZE_K: tl.constexpr):
        pid = tl.program_id(axis = 0)
        block_start = pid * BLOCK_SIZE

        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < layer_num_nodes

        s_pids = tl.load(s_pids_ptr + offsets, mask = mask, other = 0)

        mars = partition_fn(offsets, params_ptr, s_pids, metadata_ptr, s_mids_ptr, mask, BLOCK_SIZE, TILE_SIZE_K)

        node_offsets = node_offset + offsets
        tl.store(node_mars_ptr + node_offsets, mars, mask = mask)

    @staticmethod
    def _sample_kernel_template(sample_fn, samples_ptr, params_ptr, nflow_xids_ptr, nflow_yids_ptr, vids_ptr, s_pids_ptr, metadata_ptr, s_mids_ptr,
                                seed, num_vars_per_node: tl.constexpr, nv_block_size: tl.constexpr, num_activ_nodes: tl.constexpr, 
                                batch_size: tl.constexpr, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis = 0)
        block_start = pid * BLOCK_SIZE

        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < num_activ_nodes

        # Raw batch and (local) node id
        local_offsets = tl.load(nflow_xids_ptr + offsets, mask = mask, other = 0)
        batch_offsets = tl.load(nflow_yids_ptr + offsets, mask = mask, other = 0)

        # Get all variable ids
        if num_vars_per_node == 1:
            vids = tl.load(vids_ptr + local_offsets, mask = mask, other = 0)
        else:
            # Get all variable ids
            vids_offsets = tl.broadcast_to(local_offsets[:,None], (BLOCK_SIZE, nv_block_size)) * num_vars_per_node + \
                tl.broadcast_to(tl.arange(0, nv_block_size)[None,:], (BLOCK_SIZE, nv_block_size))
            vids_mask = tl.broadcast_to(mask[:,None], (BLOCK_SIZE, nv_block_size)) & \
                tl.broadcast_to((tl.arange(0, nv_block_size) < num_vars_per_node)[None,:], (BLOCK_SIZE, nv_block_size))
            vids = tl.load(vids_ptr + vids_offsets, mask = vids_mask, other = 0)

        # Get start parameter indices
        s_pids = tl.load(s_pids_ptr + local_offsets, mask = mask, other = 0)

        sample_fn(samples_ptr, local_offsets, batch_offsets, vids, s_pids, params_ptr, metadata_ptr, s_mids_ptr, mask, batch_size, BLOCK_SIZE, seed)

    @staticmethod
    # @triton.jit
    @triton_jit
    def _pflow_accum_kernel(param_flows_ptr, pfid_start, ch_pfids_ptr, num_coalesced_blocks, num_par_flows, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        pid = tl.program_id(axis = 0)

        offs_pflow = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_pflow = offs_pflow < num_par_flows

        offs_ch = tl.arange(0, BLOCK_N)
        mask_ch = offs_ch < num_coalesced_blocks

        # Start id for all ch parflows
        ch_pstart = tl.load(ch_pfids_ptr + offs_ch, mask = mask_ch)

        offs_ch_pflow = offs_pflow[:,None] + ch_pstart[None,:]
        mask_ch_pflow = mask_pflow[:,None] & mask_ch[None,:]
        ch_pflows = tl.load(param_flows_ptr + offs_ch_pflow, mask = mask_ch_pflow, other = 0)

        tar_pflows = tl.sum(ch_pflows, axis = 1)

        tl.store(param_flows_ptr + pfid_start + offs_pflow, tar_pflows, mask = mask_pflow)

    @staticmethod
    def _em_kernel_template(em_fn, params_ptr, param_flows_ptr, s_pids_ptr, s_pfids_ptr, metadata_ptr, s_mids_ptr,
                            source_nids_ptr, constexprs_ptr, layer_num_source_nodes: tl.constexpr, 
                            keep_zero_params: tl.constexpr, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis = 0)
        block_start = pid * BLOCK_SIZE

        # Retrieve all constexprs
        step_size = tl.load(constexprs_ptr)
        pseudocount = tl.load(constexprs_ptr + 1)

        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < layer_num_source_nodes

        # Get the local node ids
        local_offsets = tl.load(source_nids_ptr + offsets, mask = mask, other = 0)

        # Get the corresponding start id for `params` and `param_flows`
        s_pids = tl.load(s_pids_ptr + local_offsets, mask = mask, other = 0)
        s_pfids = tl.load(s_pfids_ptr + local_offsets, mask = mask, other = 0)

        em_fn(local_offsets, params_ptr, param_flows_ptr, s_pids, s_pfids, metadata_ptr, s_mids_ptr, mask,
              step_size, pseudocount, BLOCK_SIZE)

    @staticmethod
    def _compile_triton_kernel(main_fn, **sub_fns):

        def parse_source(src, get_signature = False):

            if not isinstance(src, str):
                src = textwrap.dedent(inspect.getsource(src))
                src = src[src.find("def"):]

            fn_header = ""
            fn_body = []
            curr_body = ""
            is_header = True
            for line in src.split("\n"):
                if is_header:
                    fn_header += line.strip(" ")
                    if ")" in line:
                        is_header = False
                else:
                    if line.strip(" ").startswith("#") or len(line.strip(" ")) == 0:
                        continue

                    if len(curr_body) > 0:
                        line = line.strip(" ")
                    else:
                        line = line.rstrip(" ")
                    curr_body += line
                    if curr_body[-1] == "\\":
                        curr_body = curr_body[:-1]
                    else:
                        parenthesis_count = curr_body.count("(") - curr_body.count(")")
                        if parenthesis_count == 0:
                            fn_body.append(curr_body)
                            curr_body = ""
                            parenthesis_count = 0

            if get_signature:
                args = fn_header.split("(")[1].split(")")[0].split(",")
                signature = list(map(lambda arg: arg.split(":")[0].split("=")[0].strip(" "), args))

                return fn_header, fn_body, signature

            return fn_header, fn_body

        main_fn_header, main_fn_body = parse_source(main_fn)

        # Map to new function header
        fn_name = main_fn_header.split("(")[0]
        fn_args = main_fn_header.split("(")[1].split(")")[0].split(",")
        fn_args = list(map(
            lambda str: str.strip(" "),
            filter(lambda arg: arg.split(":")[0].strip(" ") not in sub_fns, fn_args)
        ))
        seed_str = f"_{random.randint(0,int(1e8))}"
        new_fn_header = fn_name + seed_str + "(" + ",".join(fn_args) + "):"
        global_key = fn_name.split("def")[1].strip(" ") + seed_str

        # Map to new function body
        new_fn_body = []
        sub_fns = {k: parse_source(v, get_signature = True) for k, v in sub_fns.items()}
        for line in main_fn_body:
            substituted = False
            for sub_fn_name in sub_fns:
                if sub_fn_name in line:

                    # Get the target variable name
                    target_var = line.split(sub_fn_name)[0].split("=")[0].strip(" ")

                    # Get the variable name mapping
                    target_args = line.split(sub_fn_name)[1].split("(")[1].split(")")[0].split(",")
                    var_mapping = {k: v.strip(" ") for k, v in zip(sub_fns[sub_fn_name][2], target_args)}

                    indent = " " * (len(line) - len(line.lstrip()))
                    base_indent_len = len(sub_fns[sub_fn_name][1][0]) - len(sub_fns[sub_fn_name][1][0].lstrip())
                    for fn_line in sub_fns[sub_fn_name][1]:
                        fn_line = indent + fn_line[base_indent_len:]
                        if fn_line.split("#")[0].strip(" ") == "pass":
                            continue
                        for k, v in var_mapping.items():
                            fn_line = fn_line.replace(k, v)
                        if "return" in fn_line and len(target_var) > 0:
                            fn_line = fn_line.replace("return", f"{target_var} =")
                        new_fn_body.append(fn_line)

                    substituted = True
                    break

            if not substituted:
                new_fn_body.append(line)

        # Updated source code
        new_src = new_fn_header + "\n" + "\n".join(new_fn_body)

        # Add import commands
        new_src = "import triton\nimport triton.language as tl\nif hasattr(tl.extra.cuda, 'libdevice'):\n    tlmath = tl.extra.cuda.libdevice\nelse:\n    tlmath = tl.math\n\n" + new_src

        if "NotImplementedError" in new_src:
            return None
        else:
            # Make a pseudo-function from the source code
            new_fn = make_function_from_src(new_src)

            return triton_jit(new_fn)

    def _get_num_nodes_gcd(self):
        vids = self.vids.detach().clone().cuda()

        max_v = vids.max()
        v = (vids * (max_v ** torch.arange(0, vids.size(1), device = vids.device))[None,:]).sum(dim = 1)

        _, counts = torch.unique_consecutive(v, return_counts = True)
        result = reduce(torch.gcd, counts)

        return result.item()

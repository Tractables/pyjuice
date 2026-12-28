from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from collections import OrderedDict
from functools import partial
from typing import Optional, Sequence, Callable, Union, Tuple

from pyjuice.nodes import CircuitNodes
from pyjuice.layer.sum_layer import PRECISIONS, _pop_removed_precision_flags

#: The dtypes the sum layers' parameters may be stored in (`TensorCircuit.param_dtype`)
PARAM_DTYPES = (torch.float32, torch.bfloat16)
from pyjuice.nodes.methods import is_structured_decomposable

from .backend import cum_par_flows_to_device, par_update_to_device

from .build import _BuildMixin
from .child_mass import _ChildMassMixin
from .common import _pc_model_backward_hook, device_grad_controller, layer_iterator
from .cuda_graphs import _CudaGraphsMixin
from pyjuice.utils.deferred import deferred_scope
from .external_params import _ExternalParamsMixin
from .inspection import _InspectionMixin
from .learning import _LearningMixin

try:                                    # (torch's registries of the hooks every module call runs)
    from torch.nn.modules.module import (_global_forward_hooks, _global_forward_pre_hooks, _global_backward_hooks,
                                         _global_backward_pre_hooks)
    _GLOBAL_HOOKS = (_global_forward_hooks, _global_forward_pre_hooks, _global_backward_hooks, _global_backward_pre_hooks)
except ImportError:
    _GLOBAL_HOOKS = None


def _calls_its_forward(module: nn.Module) -> bool:
    """Whether calling ``module`` would just call its `forward`: no hooks of its own or global ones, no compiled call, not
    traced -- `nn.Module.__call__`'s own fast path, checked without the call. False where torch keeps the hooks elsewhere."""
    if _GLOBAL_HOOKS is None:
        return False
    return not (module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
                or any(_GLOBAL_HOOKS) or getattr(module, "_compiled_call_impl", None) is not None
                or torch._C._get_tracing_state())


def _group_forward(group):
    """What a pass calls for a layer group's forward: the group itself where calling it runs more than its `forward`
    (hooks: `_calls_its_forward`), else its one layer's `forward` where it holds one (`LayerGroup.forward` calls each
    layer's with the group's arguments: one frame and a repacking of them, ~1.5 us, the less), else its `forward`."""
    if not _calls_its_forward(group):
        return group
    layers = group.layers
    return layers[0].forward if len(layers) == 1 else group.forward


def _group_backward(group):
    """`_group_forward` for a group's `backward` (a method the pass calls itself: no hooks run): its one layer's where it
    holds one."""
    layers = group.layers
    return layers[0].backward if len(layers) == 1 else group.backward


# The work per layer from which the layers reading only shared fp32 parameters take their bf16 copy
# (`TensorCircuit._param_operand_groups`): the parameters such a layer reads a sample, times the batch. MEASURED
# (training steps of tied HMMs, the copy forced off and on): slower with it to 2^27 (HMM-1024 B 32 / 128 +2.4 / +2.2%,
# HMM-2048 B 16 / 32 +1.5 / +1.1%), faster from 2^28 (HMM-1024 B 256 -2.2%, HMM-2048 B 64 -3.0%, HMM-4096 B 16 -3.5%;
# 2^29: HMM-2048 B 128 -9.9%, HMM-4096 B 32 -7.1%; 2^31: HMM-4096 B 128 -38%).
_COPY_MIN_WORK = 1 << 28


def _operand_min_work(readers) -> int:
    """The least work a layer group takes the bf16 copy from: the least of its layers' parameterizations'
    (`SumParameterization.param_operands_min_work`; `readers`: None for a plain layer), the circuit's `_COPY_MIN_WORK`
    for a plain layer and for one that sets none."""
    return min(_COPY_MIN_WORK if p is None or getattr(p, "param_operands_min_work", None) is None
               else p.param_operands_min_work for p in readers)


def _operand_columns(readers, batch_size: int) -> int:
    """The columns a layer group's kernels on the bf16 copy run at, the least over its layers': the batch for a plain
    layer's, what its parameterization widens it to for another (`readers`: the layers' parameterizations, None for a
    plain layer; `SumParameterization.param_operand_columns`)."""
    return min(batch_size if p is None else p.param_operand_columns(batch_size) for p in readers)

# The forward options a fused product forward serves (`_stream_fusion_groups`): the plain regime's, and the external
# parameters' (a gated layer whose parameterization takes the fused forward, `fuses_stream_children`); and the call's
# hints of what a layer may keep for a backward or make for this forward alone (`_grad_enabled`, `_no_backward`,
# `_flows_only_backward`), which the passes with or without the product layer honor alike. Any other option of a call:
# a pair fuses where every layer of its sum group honors it (`SumLayer.stream_fusion_accepts`)
_STREAM_FUSION_FW_OPTS = frozenset(("precision", "pflow_temperature", "sum_external_params",
                                    "sum_external_params_buffer", "_grad_enabled", "_no_backward",
                                    "_flows_only_backward"))

# The backward options of the plain regime a fused product backward serves (`_stream_fusion_bk_groups`); others as the
# forward's
_STREAM_FUSION_BK_OPTS = frozenset(("param_flows", "denom_param_flows", "allow_modify_flows", "logspace_flows",
                                    "negate_pflows", "precision", "pflow_temperature", "temper_eflow",
                                    "defer_param_flows", "pf_store_first", "sum_external_params",
                                    "sum_external_params_buffer", "sum_external_params_grad",
                                    "sum_external_params_grad_buffer"))
# (a fused product backward's trials compute no gate gradients: the gradient buffers left out of them)
_STREAM_FUSION_BK_GRADS = ("sum_external_params_grad", "sum_external_params_grad_buffer")


class TensorCircuit(_BuildMixin, _CudaGraphsMixin, _ExternalParamsMixin, _ChildMassMixin, _LearningMixin,
                    _InspectionMixin, nn.Module):
    """
    A class for compiled PCs. It is a subclass of `torch.nn.Module`.

    :param root_ns: the root node of the PC's DAG
    :type root_ns: CircuitNodes

    :param layer_sparsity_tol: the maximum allowed fraction for added pseudo edges within every layer (better to set to a small number for sparse/block-sparse PCs)
    :type layer_sparsity_tol: float

    :param max_num_partitions: maximum number of partitions in a layer
    :type max_num_partitions: Optional[int]

    :param disable_gpu_compilation: force PyJuice to use CPU compilation
    :type disable_gpu_compilation: bool

    :param force_gpu_compilation: force PyJuice to use GPU compilation
    :type force_gpu_compilation: bool

    :param max_tied_ns_per_parflow_block: how many groups of tied parameters are allowed to share the same flow/gradient accumulator (higher values -> consumes less GPU memory; lower values -> potentially avoid stalls caused by atomic operations)

        :note: the default is high (32) because the memory/locality side of that trade dominates on
               current hardware -- splitting tied groups across accumulators multiplies the flow buffer,
               and the extra traffic costs more than the atomic contention it avoids. Measured on a
               homogeneous HMM (seq 32, 1024 latents, 126464 cats, top-k 1024 soft evidence), going from
               4 accumulator blocks to 1: `param_flows` 4.14 -> 1.04 GB, backward 16.8 -> 13.4 ms and
               `init_param_flows` 5.7 -> 1.4 ms (1.41x on the step), with parameters after an EM step
               agreeing to ~2e-5 relative -- flow-accumulation reassociation only. For scale, on the same
               GPU 268M `atomic_add` calls all targeting ONE address cost 3.7 ms, versus 44 ms for the same
               count scattered over a 4 GB table: contention is the cheap side of the trade. Lower it
               only for a model where atomic stalls are demonstrably the bottleneck.

    :type max_tied_ns_per_parflow_block: int

    :param verbose: Whether to display the progress of the compilation
    :type verbose: bool

    :param cuda_graphs: OFF by default. When on, a forward or backward that runs a second time with the
        same buffers and options records its inner layers into a CUDA graph and later identical calls
        replay it, as if `record_cudagraph = True` were passed (an explicit `record_cudagraph` still wins).
        Worth it when the host bounds a step -- small batches. Anything that cannot be captured runs eagerly.
    :type cuda_graphs: bool
    """

    #: Whether forward / backward record CUDA graphs when the call does not say (`record_cudagraph = None`).
    #: Set by the `cuda_graphs` argument; OFF by default.
    cuda_graphs: bool = False

    #: The most CUDA graphs of the inner layers (forward and backward together) kept at once; the least
    #: recently replayed one is dropped beyond that. A graph holds no device memory of its own here (the
    #: passes write the circuit's persistent buffers), only the driver's copy of ~one node per kernel.
    max_cuda_graphs: int = 128

    #: How many graphs may be recorded for one buffer layout before recording stops for it. Distinct
    #: options legitimately give distinct graphs (an LL and an MPE forward, ...), but more than this
    #: means some option takes a new value on every call -- each call would pay a capture and replay
    #: nothing -- or that `max_cuda_graphs` is too small for the workload.
    max_cuda_graphs_per_layout: int = 8

    def __init__(self, root_ns: CircuitNodes, layer_sparsity_tol: float = 0.5, 
                 max_num_partitions: Optional[int] = None, disable_gpu_compilation: bool = False, 
                 force_gpu_compilation: bool = False,
                 max_tied_ns_per_parflow_block: int = 32,
                 device: Optional[Union[int,torch.device]] = None,
                 verbose: bool = True, cuda_graphs: bool = False, precision: str = "auto",
                 param_dtype: torch.dtype = torch.float32) -> None:

        super(TensorCircuit, self).__init__()

        self.cuda_graphs = bool(cuda_graphs)
        self.precision = precision
        self.param_dtype = param_dtype
        # The fp32 master copy of `params` while a circuit storing them below fp32 trains (`_params_for_update`)
        self.register_buffer("params_master", None, persistent = False)

        assert isinstance(root_ns, CircuitNodes), "`root_ns` should be an instance of `CircuitNodes`."

        self.root_ns = root_ns
        self.device = torch.device("cpu")

        self.num_vars = self._get_num_vars(self.root_ns)

        # Whether every product node decomposes its scope the same way, i.e. whether the circuit
        # respects a single vtree. Computed once here because it is a property of the structure and
        # several passes want it: the top-down sampler, in particular, can precompute its whole index
        # plan when it holds, since the frontier's shape is then a function of the scopes alone and
        # never of which node a draw happened to select.
        self.is_structured_decomposable = is_structured_decomposable(self.root_ns)

        self.node_mars = None
        self.element_mars = None
        self.node_flows = None
        self.element_flows = None
        self.param_flows = None
        # Denominator flow buffer (see `SumParameterization.requests_denom_param_flows`): a second
        # accumulator, allocated only when some layer requests it. `None` on an ordinary PC, which then
        # pays nothing. Its LAYOUT belongs to the requesting parameterization -- it is NOT a
        # `param_flows` mirror and is not addressed by `pfids` -- so the PC only owns the flat tensor
        # and the per-layer slice offsets. Both are finalized at compile.
        self.denom_param_flows = None
        self._requests_denom_param_flows = False
        self.num_denom_flows = 0
        self.node_mars_tempered = None

        # Staging buffers for externally supplied per-sample sum parameters, and for the per-sample
        # gradients returned for them. Like `node_mars`, they are flat and (re)allocated by
        # `_init_buffer` whenever the batch size changes.
        self.external_params = None
        self.external_params_grad = None

        # Forward and backward passes run so far: a decoder session (`juice.decoder`) keeps its values in this
        # circuit's buffers between its calls and starts over when another pass has run in between
        self._num_runs = 0
        
        self._init_layers(
            layer_sparsity_tol = layer_sparsity_tol, 
            max_num_partitions = max_num_partitions, 
            disable_gpu_compilation = disable_gpu_compilation, 
            force_gpu_compilation = force_gpu_compilation,
            max_tied_ns_per_parflow_block = max_tied_ns_per_parflow_block,
            device = device,
            verbose = verbose
        )
        
        # Hyperparameters for backward pass
        self._optim_hyperparams = {
            "compute_param_flows": True,
            "flows_memory": 1.0
        }

        # Recorded CUDA graphs of the inner layers, least recently replayed first (see `_run_inner_pass`)
        self._recorded_cuda_graphs = OrderedDict()
        self._cuda_graph_records = dict()

        # Mode for forward and backward pass
        self.default_propagation_alg = "LL" # Could be "LL", "MPE", or "GeneralLL"
        self.propagation_alg_kwargs = dict()

        # Running parameters
        self._run_params = dict()

        # Cumulative flows
        self._cum_flow = 0.0

    def to(self, device):
        # Normalize to a `torch.device` so all downstream consumers (which rely on `self.device.type` /
        # `self.device.index`) work uniformly. Accept an int ordinal (`pc.to(0)`), a string
        # (`pc.to("cuda:0")` / `pc.to("cpu")`), or a `torch.device`.
        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        else:
            device = torch.device(device)

        moved = getattr(self, "device", None) != device

        super(TensorCircuit, self).to(device)

        self.input_layer_group.to(device)

        # `nn.Module.to` moves the inner layers' tables but not the tensors their passes derived from them
        if moved:
            for layer_group in self.inner_layer_groups:
                layer_group.to(device)

        self.device = device

        # The layers' tables moved, and recorded graphs point at the old ones
        self._drop_cuda_graphs()

        # The product groups' tables the fused stream forward was handed (`_stream_fusion_groups`), and its decisions,
        # made anew on this device
        if moved:
            for name in ("_fused_child_tables", "_stream_fusion_", "_fused_child_parents", "_stream_fusion_bk_"):
                self.__dict__.pop(name, None)

        # For parameter flow accumulation
        self.parflow_fusing_kwargs = cum_par_flows_to_device(self.parflow_fusing_kwargs, device)
        
        # For parameter update
        self.par_update_kwargs = par_update_to_device(self.par_update_kwargs, device)

        return self

    def set_propagation_alg(self, propagation_alg: str, **kwargs):
        """
        Set the default propagation algorithm used by :func:`forward` and :func:`backward`.

        :param propagation_alg: the propagation algorithm; one of `"LL"` (log-likelihood / standard
            marginal inference), `"MPE"` (most-probable-explanation / max-product), or `"GeneralLL"`
            (an entropy-/temperature-style generalization that interpolates between `"LL"` and `"MPE"`)
        :type propagation_alg: str

        For `"GeneralLL"`, an `alpha` keyword argument must be provided. The algorithm can also be
        selected per-call by passing `propagation_alg=...` directly to :func:`forward`/:func:`backward`.
        """
        if propagation_alg == "LL":
            self.default_propagation_alg = "LL"
            self.propagation_alg_kwargs.clear()
        elif propagation_alg == "MPE":
            self.default_propagation_alg = "MPE"
            self.propagation_alg_kwargs.clear()
        elif propagation_alg == "GeneralLL":
            assert "alpha" in kwargs, "Argument `alpha` should be provided for the `GeneralLL` propagation algorithm."
            self.default_propagation_alg = "GeneralLL"
            self.propagation_alg_kwargs.clear()
            self.propagation_alg_kwargs["alpha"] = kwargs["alpha"]
        else:
            raise NotImplementedError(f"Unknown propagation algorithm {propagation_alg}.")
        
    @property
    def _cum_flow(self) -> float:
        """
        The EM step's normalizer: the total root flow the parameter flows took since it was last reset (a float). A
        backward adds its share on the device (`_add_cum_flow`: no host synchronization in the pass); reading the value
        folds what is pending into the float -- the one synchronization, where the update reads it.
        """
        self._fold_cum_flow()
        return self.__dict__.get("_cum_flow_value", 0.0)

    @_cum_flow.setter
    def _cum_flow(self, value: float):
        self.__dict__["_cum_flow_value"] = float(value)
        self.__dict__["_cum_flow_pending"] = None

    def _fold_cum_flow(self) -> None:
        pending = self.__dict__.get("_cum_flow_pending")
        if pending is not None:
            self.__dict__["_cum_flow_value"] = self.__dict__.get("_cum_flow_value", 0.0) + float(pending)
            self.__dict__["_cum_flow_pending"] = None

    def _add_cum_flow(self, flow) -> None:
        """`flow` (a number, or a one-element tensor: added on its device, read later) into `_cum_flow`."""
        if not torch.is_tensor(flow):
            self.__dict__["_cum_flow_value"] = self.__dict__.get("_cum_flow_value", 0.0) + float(flow)
            return
        flow = flow.detach().double().reshape(())
        pending = self.__dict__.get("_cum_flow_pending")
        if pending is not None and pending.device != flow.device:
            self._fold_cum_flow()                                           # (another device's pending sum)
            pending = None
        self.__dict__["_cum_flow_pending"] = flow if pending is None else pending + flow

    @property
    def precision(self) -> str:
        """
        Precision of the sum layers' products, in the forward and the backward pass:

        * ``"auto"`` (the default): the fastest per layer -- bf16 products in the block-sparse kernels from batch 16
          (about 4e-3 in a log-likelihood), TF32 on large dense layers, which run through cuBLAS -- unless several layers
          share their fp32 parameters (a tied HMM's transitions): those may read a bf16 copy made in every forward (its
          backward reads the same) in their kernels whose products are bf16 -- the CUDA kernels that round the
          parameters to bf16 anyway (the same bits, half the bytes), and the stream kernels, bf16 parameters only,
          offered on the copy in the forward and the element flows --, every other kernel reading the fp32 parameters;
          they do where the parameters such a layer reads a sample, times the batch, reach `_COPY_MIN_WORK` (below it a
          step is host-bound, and the copy's host time costs more than the GPU time it saves), and are at least what
          their parameterization takes it from (BlockScale's: 2^23);
        * ``"tf32"``: never bf16 -- round-to-nearest TF32 products (about 5e-4);
        * ``"fp32"``: fp32-level products in the forward and the backward (about 1e-6; ``tf32x3`` on tensor cores).

        Batches below 16 run fp32 kernels in every mode. Settable at any time; a recorded CUDA graph is keyed on it.
        """
        return self.__dict__.get("_precision", "auto")

    @precision.setter
    def precision(self, value: str):
        if value not in PRECISIONS:
            raise ValueError(f"`precision` must be one of {PRECISIONS}, got {value!r}.")
        self.__dict__["_precision"] = value

    @property
    def param_dtype(self) -> torch.dtype:
        """
        The dtype the sum layers' parameters (``params``) are STORED in: ``torch.float32`` (the default) or
        ``torch.bfloat16``. Every kernel reads the parameters in that dtype and computes in fp32 (or in the bf16 / fp16
        operand it already used): at fp32 nothing changes; at bf16 the parameters cost half the memory and the memory
        traffic, which is what the large layers' time is -- and the forward's block-sparse kernels round the parameters
        to bf16 for their products anyway (MEASURED: HCLT-1024 log-likelihoods 0.0000 nats apart on average, 5e-4 at
        most). Parameter flows, node and element values stay fp32. Training keeps an fp32 master copy of the parameters
        (``params_master``, made by the first update, 4 bytes a parameter until :meth:`drop_params_master`): the updates
        run on it and store its rounding, because a bf16 value moves only by more than half its ulp (MEASURED: stored
        alone, a mini-batch EM step of size 0.01 or an SGD step left 99.9-100% of the parameters unchanged); with it,
        every optimizer follows its fp32 run (1-3e-3 relative). fp16 is not offered: its range turns small probabilities
        into exact zeros. Set at compilation; :meth:`set_param_dtype` converts a compiled circuit.
        """
        return self.__dict__.get("_param_dtype", torch.float32)

    @param_dtype.setter
    def param_dtype(self, value: torch.dtype):
        if value not in PARAM_DTYPES:
            raise ValueError(f"`param_dtype` must be one of {PARAM_DTYPES}, got {value!r}.")
        self.__dict__["_param_dtype"] = value

    def set_param_dtype(self, dtype: torch.dtype) -> "TensorCircuit":
        """Convert the sum layers' parameters in place to ``dtype`` (:attr:`param_dtype`); returns the circuit.

        Converts the fp32 master copy where a training run left one (the precision the stored values rounded away), and
        drops what was derived from the old tensor: the CUDA graphs recorded on it (never replayed -- keyed by it -- but
        held) and the layers' operand caches, rebuilt by the next pass as after a device move (BlockScale's plans, whose
        CUDA forks depend on the dtype, and its parameter sums, keyed by the tensor's version -- which a new tensor
        restarts)."""
        self.param_dtype = dtype
        if self.params.dtype != dtype:
            values = self._params_in_fp32()     # `params`, or the master copy in line with them
            self.params = nn.Parameter(values.detach().to(dtype), requires_grad = self.params.requires_grad)
            self._drop_cuda_graphs()
            for group in self.inner_layer_groups:
                for layer in group:
                    drop = getattr(layer, "_drop_device_caches", None)
                    if drop is not None:
                        drop()
        self.drop_params_master()
        return self

    def _load_from_state_dict(self, *args, **kwargs):
        # `params` loaded in their stored dtype; the master copy of a training run is not part of the state. Dropped here
        # rather than in `load_state_dict`, which a module holding the circuit does not call on it
        super()._load_from_state_dict(*args, **kwargs)
        self.drop_params_master()

    # ---------------------------------------------------------------------------------------------
    # The bf16 copy of shared fp32 parameters, for the sum layers' CUDA kernels
    # ---------------------------------------------------------------------------------------------

    def _param_operand_plan(self) -> tuple:
        """``(groups, ranges)``: the inner sum layer groups whose every layer reads only parameters that several sum
        nodes share (a tied node's source and its copies) and is a plain sum layer or an external-parameter one whose
        parameterization takes the copy (`SumParameterization.reads_param_operands`), at offsets the bf16 kernels' 16-byte
        loads can take, each such layer marked (`SumLayer._reads_param_operands`), and those parameters' ranges -- what
        `_param_operands` copies. Shared ranges only: there one copy serves every layer that reads them, while an unshared
        parameter would be copied (6 bytes) for one read (4). Built once, from the structure, with each group's size for
        `_param_operand_groups` (`_param_operand_sizes_`)."""
        plan = self.__dict__.get("_param_operand_plan_")
        if plan is not None:
            return plan
        from pyjuice.layer.sum_layer import SumLayer
        from pyjuice.layer.parameterized_sum_layer import ParameterizedSumLayer

        def source(ns):
            return ns.get_source_ns() if ns.is_tied() else ns

        def aligned(layer):
            # (a bf16 kernel loads 8 parameters as one 16-byte load: every parameter base -- a node block's first
            # parameter of a child, the forward's and the backward's -- and the block a multiple of 8, as for bf16-stored
            # parameters, `SumLayer._cuda_param_loads_aligned`; one sync a table, here once)
            return layer.block_size % 8 == 0 and all(bool((t % 8 == 0).all()) for t in (*layer.partitioned_pids,
                                                                                         *layer.partitioned_parpids))

        readers = {}
        for ns in self.root_ns:
            if ns.is_sum():
                readers[source(ns)] = readers.get(source(ns), 0) + 1
        groups, ranges, sizes = [], set(), {}
        for group in self.inner_layer_groups:
            if not group.is_sum():
                continue
            marked = []
            for layer in group:
                takes = type(layer) is SumLayer or (isinstance(layer, ParameterizedSumLayer)
                                                   and layer.parameterization.reads_param_operands)
                srcs = [source(ns) for ns in layer.nodes] if takes else None
                ok = srcs is not None and all(readers.get(s, 0) >= 2 for s in srcs) and aligned(layer)
                layer.__dict__["_reads_param_operands"] = ok
                marked.append(ok)
                if ok:
                    ranges.update(s._param_range for s in srcs)
            if all(marked):
                groups.append(group)
                # (the parameters its layers read a sample -- their mean -- and the least its parameterizations
                # take the copy from: `_param_operand_groups`)
                sizes[id(group)] = (sum(layer.num_edges for layer in group) / len(group),
                                    max(getattr(getattr(layer, "parameterization", None), "param_operands_min_edges", 0)
                                        for layer in group),
                                    tuple({id(p): p for p in (getattr(layer, "parameterization", None)
                                                              for layer in group)}.values()))
        self.__dict__["_param_operand_sizes_"] = sizes
        plan = self.__dict__["_param_operand_plan_"] = (frozenset(id(g) for g in groups), tuple(sorted(ranges)))
        return plan

    #: Overrides `_param_operand_groups`' rule: True gives the copy to every group it applies to, False to none; None:
    #: the rule.
    _param_operands_force: Optional[bool] = None

    def _param_operand_groups(self, batch_size: int) -> frozenset:
        """The groups (`_param_operand_plan`'s, by id) a pass at this batch size gives the bf16 copy (`_param_operands`,
        where it applies; none: no copy made): those whose layers read enough parameters for the batch to make them
        GPU-bound -- the parameters such a layer reads a sample (their mean over the group) times the columns its
        kernels run at at least `_COPY_MIN_WORK` (or the least a parameterization of the group takes it from,
        `SumParameterization.param_operands_min_work`: LowRank's "sum_exp" form, whose kernels read the copy alone, 0),
        those columns 16 at least -- and at least what their parameterizations take it from
        (`SumParameterization.param_operands_min_edges`). The columns: the least over the group's layers --
        the batch for a plain layer, what a parameterization widens it to for another
        (`SumParameterization.param_operand_columns`: LowRank's virtual batch, `rank` columns a sample) --, so no layer
        is handed the copy below 16 columns of its own (a plain layer's small-batch kernels read it too). The kernels
        reading the copy are faster, but it costs host time (made by every forward, handed through the layers), which a
        host-bound step pays in full while the GPU's savings hide behind the host; a layer's GPU time grows with that
        work, its host time does not. A rule, not a measurement of the caller's steps: every pass at a batch size
        computes with the same kernels -- the stream kernels' bf16 products among them --, the first as the rest, as the
        kernels' own tuning keeps them (a measurement would switch them while it measures). `_param_operands_force`
        overrides it (the columns' least kept)."""
        force = self._param_operands_force
        if force is False:
            return frozenset()
        wide, taken = self._param_operand_rule(batch_size)
        return wide if force else taken

    def _param_operand_rule(self, batch_size: int) -> tuple:
        """``(wide, taken)`` at this batch size, groups by id: those of the plan whose kernels run at 16 columns at
        least (`_operand_columns`), and those of them the rule gives the copy (`_param_operand_groups`). Once a batch
        size."""
        cache = self.__dict__.setdefault("_param_operand_rule_", {})
        hit = cache.get(batch_size)
        if hit is None:
            self._param_operand_plan()
            cols = {g: _operand_columns(readers, batch_size)
                    for g, (_, _, readers) in self.__dict__["_param_operand_sizes_"].items()}
            wide = frozenset(g for g, c in cols.items() if c >= 16)
            hit = cache[batch_size] = (wide, frozenset(
                g for g, (edges, least, readers) in self.__dict__["_param_operand_sizes_"].items()
                if g in wide and edges >= least and edges * cols[g] >= _operand_min_work(readers)))
        return hit

    def _param_operands(self, batch_size: int, refresh: Optional[bool] = True) -> Optional[torch.Tensor]:
        """The bf16 copy of the fp32 parameters several sum layers share (`_param_operand_plan`), for those layers'
        kernels whose products are bf16 under "auto" (`SumLayer.forward`'s and `backward`'s `op_params`): brought in
        line with `params` by every forward that takes it (`_param_operand_groups`), inside its pass -- a graph recorded
        from it copies them too; never keyed on a version counter, which a write through `params.data` does not move --,
        and read by the backward that follows: the parameters its forward computed the node values with
        (`_param_operands_made`); a backward whose forward made none (another precision, fewer than 16 columns) makes it
        before its pass. None where it does not apply: another precision, no layer group of the plan whose kernels run
        at 16 columns at least at this batch size (fp32 kernels in every mode below them; a group's columns: the
        batch's, or what its parameterizations widen it to, `_param_operand_rule`), parameters stored below fp32 (the
        kernels read them as they are), no such layer. ``refresh = False``: the buffer made, nothing copied (before a
        pass: a capture allocates nothing); ``None``: copied unless the last forward made the copy in this buffer (the
        backward, before its pass)."""
        p = self.params
        if self.precision != "auto" or p.dtype != torch.float32 or not p.is_cuda:
            return None
        ranges = self._param_operand_plan()[1]
        if not self._param_operand_rule(batch_size)[0]:
            return None
        op = self.__dict__.get("_param_operands_")
        if op is None or op.device != p.device or op.numel() != p.numel():
            op = self.__dict__["_param_operands_"] = torch.zeros(p.numel(), dtype = torch.bfloat16, device = p.device)
            self.__dict__["_param_operands_made"] = False
        if refresh is None:
            refresh = not self.__dict__.get("_param_operands_made", False)
        if refresh:
            # The ranges' views, kept with the storage they slice rather than sliced again every call (one `copy_` a
            # range): made anew once `params` is another tensor or its `.data` another storage -- the kept views hold
            # the old storage, so no new one can start at its address
            views = self.__dict__.get("_param_operands_views")
            if views is None or views[0] is not p or views[1] != p.data_ptr() or views[2] is not op:
                src = p.detach()
                views = self.__dict__["_param_operands_views"] = (p, p.data_ptr(), op,
                                                                  [(op[a:b], src[a:b]) for a, b in ranges])
            for dst, src in views[3]:
                dst.copy_(src)                               # (round to nearest even, as the kernels round)
        return op

    def _stream_fusion_groups(self, batch_size: int, sum_opts: dict, propagation_alg, op_groups,
                              peek: bool = False) -> Optional[frozenset]:
        """The product layer groups (by index) whose forward the sum group above forms in its stream kernels' pre-pass
        in a forward at this batch size (`SumLayer.forward`'s `stream_children`), the product layer's forward not
        launched then: where every layer of that sum group is a plain `SumLayer` whose settled forward runs the stream
        kernel and takes the fused copy (`SumLayer._stream_fusion`), and that copy MEASURES the faster -- against the
        product group's forward and the sum group's (`autotune.pick`, keyed by the pair's shape; no margin: the same
        bits either way, so the faster is taken). One more option of the tuners: decided once per batch size and set of
        the call's options beyond the plain regime's (`_STREAM_FUSION_FW_OPTS`), at its second forward (the first
        settles the layers' launches), and kept; none before, nor for a pass of another regime (not LL, tempered), nor
        for a pair one of whose sum layers does not honor those options (`SumLayer.stream_fusion_accepts`: a plain
        layer none, a parameterized one what its parameterization says). Asked outside the pass: the trials run on the
        live buffers, whose rows the pass then computes again. ``peek``: the decision kept for such a call, or None where
        none is settled yet -- nothing run, nothing kept."""
        pt = sum_opts.get("pflow_temperature", 1.0)
        if propagation_alg != "LL" or pt != 1.0 or not self.node_mars.is_cuda:
            return frozenset()
        extra, gated = frozenset(sum_opts.keys() - _STREAM_FUSION_FW_OPTS), "sum_external_params" in sum_opts
        state = self.__dict__.setdefault("_stream_fusion_", {})
        key = (batch_size, self.precision, self.params.dtype, op_groups, extra, gated)
        seen = state.get(key)
        if isinstance(seen, frozenset):
            return seen
        if peek:
            return None
        if seen is None:                                     # (the first: the layers' launches settle in it)
            state[key] = 1
            return frozenset()
        from pyjuice.layer.sum_layer import SumLayer
        from pyjuice.layer.fused_children import element_children
        import pyjuice.layer.kernels.autotune as autotune
        tables = self.__dict__.get("_fused_child_tables")
        if tables is None or len(tables) != len(self.inner_layer_groups):
            tables = self.__dict__["_fused_child_tables"] = element_children(self)
        groups, fused = self.inner_layer_groups, []
        op = self._param_operands(batch_size, refresh = False) if op_groups else None
        for k in range(len(groups) - 1):
            prod, sumg = groups[k], groups[k + 1]
            if not (prod.is_prod() and sumg.is_sum() and all(
                    (type(layer) is SumLayer or getattr(getattr(layer, "parameterization", None),
                                                        "fuses_stream_children", False))
                    and layer.stream_fusion_accepts(extra, gated) for layer in sumg)):
                continue
            opts = dict(sum_opts, op_params = op) if (op is not None and id(sumg) in op_groups) else sum_opts
            plans = [layer._stream_fusion((batch_size, self.params.dtype, self.precision,
                                           op is not None and id(sumg) in op_groups
                                           and layer.__dict__.get("_reads_param_operands", False)), tables[k])
                     for layer in sumg]
            if any(plan is None for plan in plans):
                continue
            shape = ("prod_stream_fusion", batch_size, str(self.params.dtype), self.precision, op is not None,
                     tuple((layer.num_nodes, layer.num_edges, layer.block_size, layer.num_fw_partitions) for layer in sumg),
                     tuple((layer.num_nodes, layer.block_size) for layer in prod))

            def bench(choice, prod = prod, sumg = sumg, opts = opts, table = tables[k]):
                if choice == "fused":
                    sumg.forward(self.node_mars, self.element_mars, self.params, propagation_alg = "LL",
                                 stream_children = table, **opts)
                else:
                    prod.forward(self.node_mars, self.element_mars)
                    sumg.forward(self.node_mars, self.element_mars, self.params, propagation_alg = "LL", **opts)
            if autotune.pick(shape, ["unfused", "fused"], bench, margin = 1.0) == "fused":
                fused.append(k)
        state[key] = frozenset(fused)
        return state[key]

    def _value_sources(self, fused: frozenset, kwargs: dict, batch_size: int) -> Tuple[dict, frozenset]:
        """A forward that keeps no input node's value (`forward(keep_input_values = False)`), with the product groups
        `fused` handed to the sum groups above them: `({sum group: children_source}, the input layers not run)` -- the
        input layers (by index) whose distribution gives this call's node values as a tensor (`Distribution.value_source`)
        and whose every reader is such a sum group taking the source (`_value_source_plan`); a `children_source` is
        `(src, row_stride, offsets, first_node)`."""
        avail = {}
        for idx, layer in enumerate(self.input_layer_group):
            if layer.parameterization is not None:      # (an external parameterization writes the values itself)
                continue
            vs = layer.dist.value_source(layer, kwargs)
            if vs is not None and vs[0].numel() == batch_size * vs[1]:
                avail[idx] = vs
        if not avail:
            return {}, frozenset()
        groups, skipped = self._value_source_plan(fused, frozenset(avail))
        return ({k: (*avail[idx], self.input_layer_group[idx]._output_ind_range[0]) for k, idx in groups.items()},
                skipped)

    def _value_source_plan(self, fused: frozenset, avail: frozenset) -> Tuple[dict, frozenset]:
        """`_value_sources`' structural part, decided once per (fused groups, input layers with a source) -- device reads
        of the product groups' children (`element_children`): a sum group k + 1 reads input layer i's source where the
        product group k below it is fused, of one child a product, every child a node of layer i (or the dummy node),
        and every layer of the sum group a parameterized one whose parameterization takes a source
        (`SumParameterization.reads_value_sources`); layer i is not run where no other product group reads its nodes."""
        key = (fused, avail)
        memo = self.__dict__.setdefault("_value_source_plans", {})
        if key in memo:
            return memo[key]
        from pyjuice.layer.fused_children import element_children
        tables = self.__dict__.get("_fused_child_tables")
        if tables is None or len(tables) != len(self.inner_layer_groups):
            tables = self.__dict__["_fused_child_tables"] = element_children(self)
        ranges = {i: self.input_layer_group[i]._output_ind_range for i in avail}
        groups, reads = {}, {}                          # (sum group -> layer; product group -> the layers it reads)
        for k, lg in enumerate(self.inner_layer_groups):
            if tables[k] is None:
                continue
            ch = tables[k][0].long()
            reads[k] = {i for i, (lo, hi) in ranges.items() if bool(((ch >= lo) & (ch < hi)).any())}
            if k not in fused or ch.size(1) != 1 or len(reads[k]) != 1 or k + 1 >= len(self.inner_layer_groups):
                continue
            (i,) = reads[k]
            lo, hi = ranges[i]
            c = ch[:, 0]
            if not bool((((c >= lo) & (c < hi)) | (c == 0)).all()):
                continue
            if all(getattr(getattr(layer, "parameterization", None), "reads_value_sources", False)
                   for layer in self.inner_layer_groups[k + 1]):
                groups[k + 1] = i
        # (a layer read by a product group whose sum group does not take its source: run as ever)
        needed = {i for k, rd in reads.items() for i in rd if groups.get(k + 1) != i}
        used = set(groups.values()) - needed
        groups = {k1: i for k1, i in groups.items() if i in used}
        memo[key] = (groups, frozenset(used))
        return memo[key]

    def _unread_input_layers(self, kwargs: dict, compute_param_flows: bool) -> frozenset:
        """The input layers (by index) whose backward reads none of their nodes' flows in a call with these options: no
        external parameterization, no parameter flows to make (none at all, or `compute_param_flows` off), and none of
        the distribution's post-backward kernels asked (`Distribution.post_bp_fns`' conditions: an evidence gradient)."""
        out = []
        for idx, layer in enumerate(self.input_layer_group):
            if layer.parameterization is not None:
                continue
            pf = getattr(layer, "param_flows", None)
            if compute_param_flows and pf is not None and pf.numel() > 0:
                continue
            # (asked as the layer's own backward asks them: with the distribution's options among the keywords)
            asked = dict(kwargs)
            layer.dist.set_custom_kernel_kwargs(asked)
            if any(cond(layer, asked) for _, cond, _ in getattr(layer.dist, "post_bp_fns", ())):
                continue
            out.append(idx)
        return frozenset(out)

    def _unread_child_groups(self, unread_inputs: frozenset, fused_bk: frozenset) -> frozenset:
        """The sum layer groups (by index) of a backward whose children's flows no one reads: the group above a product
        group it takes over (`fused_bk`) whose every child is a node of the input layers `unread_inputs` (or the dummy
        node), every layer of it a parameterized one whose parameterization can leave those flows out
        (`SumParameterization.skips_child_flows`). Decided once per set (a device read: the product groups' children)."""
        key = (unread_inputs, fused_bk)
        memo = self.__dict__.setdefault("_unread_child_groups_memo", {})
        if key in memo:
            return memo[key]
        tables = self.__dict__.get("_fused_child_tables")
        out = []
        if tables is not None and fused_bk:
            unread = torch.zeros(self.num_nodes, dtype = torch.bool, device = self.node_mars.device)
            unread[0] = True                                      # (the dummy node: a product's padding)
            for idx in unread_inputs:
                lo, hi = self.input_layer_group[idx]._output_ind_range
                unread[lo:hi] = True
            groups = self.inner_layer_groups
            for k in sorted(fused_bk):
                if k + 1 >= len(groups) or tables[k] is None:
                    continue
                if not all(getattr(getattr(layer, "parameterization", None), "skips_child_flows", False)
                           for layer in groups[k + 1]):
                    continue
                if bool(unread[tables[k][0].reshape(-1).long()].all()):
                    out.append(k + 1)
        memo[key] = frozenset(out)
        return memo[key]

    def _stream_fusion_bk_groups(self, batch_size: int, sum_opts: dict, propagation_alg, op_groups) -> frozenset:
        """The product layer groups (by index) whose backward this backward leaves to the sum group above: that group's
        element flows by the stream kernel with the product fused into its merge, which writes the product's children's
        node flows, and its parameter flows captured from the children (`SumLayer.backward`'s `stream_children`) -- so
        the product layer's forward (the recompute) and backward are not launched. Where every layer of the sum group is
        a plain `SumLayer` whose backward can take it (`SumLayer._stream_fusion_bk`: settled on the stream kernel,
        parameter flows deferred, products of two children; a parameterized layer's what its parameterization says, of
        the group's products' children: `width`), and each of those children has no other parent element in the circuit
        (its flow is the one element's: logaddexp(-inf, f) = f, what the product backward writes); and where that
        MEASURES the faster -- the product layer's forward, the sum group's backward and the product layer's backward
        against the sum group's fused backward, element flows only, into scratch flow buffers (`autotune.pick`, keyed by
        the pair's shape; margin 1.0: the same bits). One more option of the tuners: decided
        once per batch size and set of the call's options beyond the plain regime's (`_STREAM_FUSION_BK_OPTS`), at its
        second backward (the first settles the layers' kernels), and kept; none before, nor for a backward of another
        regime (not LL in log space, tempered, negated or modified flows, layer callbacks), nor for a pair one of whose
        sum layers does not honor those options (`SumLayer.stream_fusion_accepts`, as the forward's: a mask of the
        parameter flows among them)."""
        if not (propagation_alg == "LL" and sum_opts.get("logspace_flows", False)
                and not sum_opts.get("allow_modify_flows", False) and not sum_opts.get("negate_pflows", False)
                and sum_opts.get("pflow_temperature", 1.0) == 1.0 and not sum_opts.get("temper_eflow", False)
                and self.node_mars.is_cuda):
            return frozenset()
        pf = sum_opts.get("param_flows") is not None
        extra = frozenset(sum_opts.keys() - _STREAM_FUSION_BK_OPTS)
        gated = "sum_external_params" in sum_opts or "sum_external_params_buffer" in sum_opts
        state = self.__dict__.setdefault("_stream_fusion_bk_", {})
        key = (batch_size, self.precision, self.params.dtype, op_groups, pf, extra,
               "sum_external_params_buffer" in sum_opts)
        seen = state.get(key)
        if isinstance(seen, frozenset):
            return seen
        if seen is None:                                     # (the first: the layers' kernels settle in it)
            state[key] = 1
            return frozenset()
        from pyjuice.layer.sum_layer import SumLayer
        from pyjuice.layer.fused_children import element_children
        import pyjuice.layer.kernels.autotune as autotune
        tables = self.__dict__.get("_fused_child_tables")
        if tables is None or len(tables) != len(self.inner_layer_groups):
            tables = self.__dict__["_fused_child_tables"] = element_children(self)
        parents = self.__dict__.get("_fused_child_parents")
        if parents is None:                                  # (per node: its parent elements, over every product group)
            parents = torch.zeros(self.num_nodes, dtype = torch.int32, device = self.node_mars.device)
            for t in tables:
                if t is not None:
                    parents.index_add_(0, t[0].reshape(-1).long(), torch.ones_like(t[0].reshape(-1)))
            parents = self.__dict__["_fused_child_parents"] = parents
        groups, fused = self.inner_layer_groups, []
        op = self._param_operands(batch_size, refresh = False) if op_groups else None
        nf, ef = None, None
        for k in range(len(groups) - 1):
            prod, sumg = groups[k], groups[k + 1]
            if not (prod.is_prod() and sumg.is_sum() and all(
                    (type(layer) is SumLayer or getattr(getattr(layer, "parameterization", None),
                                                        "fuses_stream_children", False))
                    and layer.stream_fusion_accepts(extra, gated) for layer in sumg)):
                continue
            table = tables[k]
            given = op is not None and id(sumg) in op_groups
            if not all(layer._stream_fusion_bk(batch_size, self.params.dtype,
                                               given and layer.__dict__.get("_reads_param_operands", False), pf,
                                               table[0].size(1))
                       for layer in sumg):
                continue
            if not bool((parents[table[0].reshape(-1).long()] == 1).all()):
                continue
            if nf is None:                                   # (scratch flows: the trials write children's rows; and
                # node values: a gated layer's backward shifts its own rows by log Z and back, not to the bit)
                nf, ef, nm = self.node_flows.clone(), self.element_flows.clone(), self.node_mars.clone()
            opts = {k: v for k, v in sum_opts.items() if k not in _STREAM_FUSION_BK_GRADS}
            opts.update(param_flows = None, denom_param_flows = None, defer_param_flows = False, pf_store_first = False,
                        **(dict(op_params = op) if given else {}))
            shape = ("prod_stream_fusion_bk", batch_size, str(self.params.dtype), self.precision, given,
                     tuple((layer.num_nodes, layer.num_edges, layer.block_size, layer.num_bk_partitions) for layer in sumg),
                     tuple((layer.num_nodes, layer.block_size) for layer in prod))

            def bench(choice, prod = prod, sumg = sumg, opts = opts, table = table):
                if choice == "fused":
                    sumg.backward(nf, ef, nm, self.element_mars, self.params, propagation_alg = "LL",
                                  stream_children = table, **opts)
                else:
                    prod.forward(nm, self.element_mars)
                    sumg.backward(nf, ef, nm, self.element_mars, self.params, propagation_alg = "LL", **opts)
                    prod.backward(nf, ef, logspace_flows = True)
            if autotune.pick(shape, ["unfused", "fused"], bench, margin = 1.0) == "fused":
                fused.append(k)
        state[key] = frozenset(fused)
        return state[key]

    def forward(self, inputs: torch.Tensor, input_layer_fn: Optional[Union[str,Callable]] = None,
                cache: Optional[dict] = None, return_cache: bool = False, record_cudagraph: Optional[bool] = None, 
                apply_cudagraph: bool = True, 
                propagation_alg: Optional[Union[str,Sequence[str]]] = None, pflow_temperature: float = 1.0, 
                _inner_layers_only: bool = False, _no_buffer_reset: bool = False,
                keep_input_values: Optional[bool] = None, **kwargs):
        """
        Forward evaluation of the PC.

        :param inputs: input tensor of size `[B, num_vars]`
        :type inputs: torch.Tensor

        :param input_layer_fn: Custom forward function for input layers; if it is a string, then try to call the corresponding member function of the input layers
        :type input_layer_fn: Optional[Union[str,Callable]]

        :param record_cudagraph: True: capture the inner layers into a CUDA graph the first time this pass
            runs with these buffers and options (the call itself runs normally), so later identical calls
            replay it without the per-layer Python. Worth it when the host, not the GPU, bounds a step --
            small batches. Graphs are keyed on everything the inner layers are given (buffers by address,
            every option and keyword argument except the input layers' per-call evidence, see
            `Distribution.call_kwargs`), at most `max_cuda_graphs` are kept, `.to()` drops
            them, and a pass that cannot be captured runs eagerly. None (the default): the circuit's
            `cuda_graphs` setting, which is off unless it was compiled with it. False: do not record
        :type record_cudagraph: Optional[bool]

        :param apply_cudagraph: replay a graph recorded under exactly this call's signature, if there is one
        :type apply_cudagraph: bool

        :param keep_input_values: False: the caller reads no input node's value after the call. An input layer whose
            distribution gives its nodes' values as a tensor of the call (`Distribution.value_source`: the evidence of a
            `LatentSoftEvidence` layer), and whose every reader is a sum layer group that takes over the product group
            between them (products of one child, `stream_children`) and reads such a source
            (`SumParameterization.reads_value_sources`), is then not run: those groups read the values there
            (`_value_sources`). Its rows of `node_mars` are left as they were set. None (the default): False for a
            differentiable call (`differentiable = True`), True otherwise. Not taken with CUDA graphs, a missing mask, a
            cache, custom input functions or tempered flows
        :type keep_input_values: Optional[bool]

        :param differentiable: (keyword) return log-likelihoods differentiable in the call's tensors that require grad --
            external parameters (`external_params`) and evidence with a gradient (`categorical_evidence_logp`, ...) --,
            so the networks that made them train by autograd (`model/differentiable.py`); off by default: the returned
            log-likelihoods' backward runs the circuit's backward for its EM flows, as ever
        :type differentiable: bool

        :param param_flows_mask: (keyword) `[B]` bool: the samples whose flows the returned log-likelihoods' backward
            adds into the parameter flows (`backward`'s `param_flows_mask`). With `differentiable = True` that backward
            then also gives these EM flows -- one backward for the gradients and the EM statistics, the flows of each
            sample weighted by |its upstream gradient|, as the gradients' are --, none without it
        :type param_flows_mask: torch.Tensor

        :param param_flows_weights: (keyword, with `differentiable = True`) `[B]`: each sample's weight in those EM
            statistics instead of its upstream gradient -- the backward runs the circuit at |these weights| (a negative
            weight: its phases exchanged) and scales each sample's gradients by its upstream gradient over |its weight|,
            so the statistics do not depend on how the loss is normalized while the gradients follow it. Non-zero
            wherever the upstream gradient is (a sample of weight 0 gets no gradient)
        :type param_flows_weights: torch.Tensor

        :param external_params_rows: (keyword) `[B]` integers: the row of the external tensors each sample reads --
            the tensors then have a batch of their own, and samples sharing a row share the work their tensors alone
            determine (both passes of a conditional in one batch). Only where every supplied node's parameterization
            reads through the map (`SumParameterization.takes_external_rows`: `LowRank(top_k)`). A backward reads the
            forward's map; the gradients it writes stay per sample (`model/differentiable.py` adds them into the rows).
            The evidence too may have the rows' batch (`categorical_evidence_logp`, `soft_evidence_cat_ids`: a row of
            evidence each, read through the map -- by the leaves of a `LowRank(top_k)` parameterization only), and then
            so does its gradient, each sample's added into its row
        :type external_params_rows: torch.Tensor

        :param child_mass: (keyword) `{target: log masses}` for the sum nodes registered to weigh their children by the
            masses of the nodes below (:func:`register_child_mass`), where the caller has them already -- of the shape of the
            target's log prior over its children --; a target it leaves out: made of the call's external parameters
        :type child_mass: Dict[Union[str, CircuitNodes], torch.Tensor]
        """

        _pop_removed_precision_flags(kwargs)
        differentiable = bool(kwargs.pop("differentiable", False))
        param_flows_mask = kwargs.pop("param_flows_mask", None)               # (the backward's: below)
        param_flows_weights = kwargs.pop("param_flows_weights", None)
        assert param_flows_weights is None or differentiable, "`param_flows_weights` is a differentiable call's."
        grad_enabled = torch.is_grad_enabled()                                 # (the call's, before the layers' no_grad)
        # (private, a query's -- `queries.base.query` --: whether a backward of this forward follows whatever the grad
        # mode, True or False; not given, a backward may follow: `backward` is called after a forward without grad)
        stated = kwargs.pop("_backward_follows", None)
        backward_follows = grad_enabled or bool(stated)
        # (private, a query's too: the backward that follows asks for the node flows alone, in log space -- no parameter
        # flows, no gradients, flows not modified --; honored where it says a backward follows, the forward not
        # differentiable)
        flows_only = bool(kwargs.pop("_flows_only_backward", False)) and bool(stated) and not differentiable
        self._num_runs = getattr(self, "_num_runs", 0) + 1

        with device_grad_controller(device = self.device, no_grad = True):
        
            B = inputs.size(0)
            # (the groups this forward and its backward give the bf16 copy of shared parameters, if any:
            # `_param_operand_groups`)
            op_groups = self._param_operand_groups(B)

            origin_inputs = inputs
            if input_layer_fn is None:
                assert inputs.dim() == 2

                inputs = inputs.permute(1, 0)

            # Set propagation algorithm
            if propagation_alg is None:
                propagation_alg = self.default_propagation_alg
                kwargs.update(self.propagation_alg_kwargs)

            # Tempered param flow
            pflow_tempered_enabled = abs(pflow_temperature - 1.0) >= 1e-6

            self._check_external_params_kwargs(kwargs)
            given = dict(kwargs)                                # (the call's keywords as given: `_DifferentiableLLs`)
            self._stage_call_params(kwargs, B)

            ## Initialize buffers for forward pass ##

            if not _no_buffer_reset:
                self._init_buffer(name = "node_mars", shape = (self.num_nodes, B), set_value = 0.0)
                self._init_buffer(name = "element_mars", shape = (self.num_elements, B), set_value = -torch.inf)
                if pflow_tempered_enabled:
                    self._init_buffer(name = "node_mars_tempered", shape = (self.num_nodes, B), set_value = 0.0)
                    kwargs["node_mars_tempered"] = self.node_mars_tempered

            # Load cached node marginals
            if self._buffer_matches(name = "node_mars", cache = cache):
                self.node_mars[:,:] = cache["node_mars"]

            if pflow_tempered_enabled and self._buffer_matches(name = "node_mars_tempered", cache = cache):
                self.node_mars_tempered[:,:] = cache["node_mars_tempered"]
                kwargs["node_mars_tempered"] = self.node_mars_tempered

            ## Run forward pass ##

            # The inner layers' options (`sum_opts`, below) and whether the pass may record or replay a graph: made before
            # the input layers -- which neither reads -- for the input layers a forward keeping no input node's value
            # leaves unrun (`keep_input_values`, `_value_sources`: a sum group reads their nodes' values from the call's
            # tensor instead, on the settled fusion of product groups -- never inside a recorded pass)
            keep_inputs = (not differentiable) if keep_input_values is None else bool(keep_input_values)
            sum_opts = dict(kwargs, precision = self.precision, pflow_temperature = pflow_temperature)
            if self.__dict__.get("_sums_read_inputs", False):
                # (a sum whose parameters read the leaf beside it reads the inputs: `SumParameterization.reads_sibling_leaf`)
                sum_opts["_inputs"] = origin_inputs
            if backward_follows:
                # (the call made with grad on, or a query's that runs its backward: a backward of it may follow -- what a
                # layer may keep for one)
                sum_opts["_grad_enabled"] = True
                if flows_only:
                    # (the caller's word that the backward that follows -- a query's -- asks for the node flows alone,
                    # in log space: what a layer may make for it instead of what it keeps for any backward -- the
                    # `LowRank(top_k)` sums' latency mode both ways)
                    sum_opts["_flows_only_backward"] = True
            elif stated is not None:
                # (the caller's word that no backward of this forward follows -- a query's that runs none, grad off --:
                # what a layer may make for this forward alone, its values to no backward's recompute -- the
                # `LowRank(top_k)` sums' latency mode; a call without it might be followed by `backward`, which
                # recomputes)
                sum_opts["_no_backward"] = True
            # A `fast_inference` scope may turn graphs on for the whole block, so callers need not
            # thread `record_cudagraph` through every call. Its contract -- parameters, and the
            # buffers a capture bakes pointers to, do not move -- is what makes that sound, and the
            # scope frees what it captured on exit.
            from pyjuice.utils.fast_inference import cudagraphs_allowed, register_cudagraph_owner
            if record_cudagraph or cudagraphs_allowed():
                record, on_repeat = True, False
            elif record_cudagraph is None:
                record, on_repeat = self.cuda_graphs, True          # the circuit's default: OFF unless compiled with it
            else:
                record, on_repeat = False, False
            sources, skipped = {}, frozenset()
            if not keep_inputs and not record and input_layer_fn is None and cache is None and not return_cache and \
                    not _inner_layers_only and not pflow_tempered_enabled and kwargs.get("missing_mask") is None:
                fused0 = self._stream_fusion_groups(B, sum_opts, propagation_alg, op_groups, peek = True)
                if fused0:
                    sources, skipped = self._value_sources(fused0, kwargs, B)

            # Input layers
            if not _inner_layers_only:
                for idx, layer in enumerate(self.input_layer_group):
                    if idx in skipped:                  # (its nodes' values read from its source: `_value_sources`)
                        continue
                    if input_layer_fn is None:
                        layer(inputs, self.node_mars, **kwargs)

                    elif isinstance(input_layer_fn, str):
                        assert hasattr(layer, input_layer_fn), f"Custom input function `{input_layer_fn}` not found for layer type {type(layer)}."
                        getattr(layer, input_layer_fn)(inputs, self.node_mars, **kwargs)

                    elif isinstance(input_layer_fn, Callable):
                        ret = input_layer_fn(layer, inputs, self.node_mars, **kwargs)

                        # If the layer is not handled by `input_layer_fn`, we assume it will return `False`
                        if not ret and ret is not None:
                            layer(inputs, self.node_mars, **kwargs)

                    else:
                        raise ValueError(f"Custom input function should be either a `str` or a `Callable`. Found {type(input_layer_fn)} instead.")

            # Inner layers. Besides the buffers, everything they are given is in `sum_opts` (made above), and a
            # recorded graph is keyed on that dict (`_graph_key_options`), so no option can reach a captured pass
            # without being part of its key.

            def _run_inner_layers():
                # The buffers and parameters looked up once, and a group without hooks called at its `forward` -- what
                # `nn.Module.__call__` does for it, less that call's 0.6 us (MEASURED, a step of an HMM: two groups)
                node_mars, element_mars, params = self.node_mars, self.element_mars, self.params
                per_layer_alg = not isinstance(propagation_alg, str)
                # (the bf16 copy of shared fp32 parameters, made here, inside the pass: `_param_operands`)
                op = self._param_operands(node_mars.size(1)) if op_groups else None
                given = op_groups if op is not None else ()
                for layer_id, layer_group in enumerate(self.inner_layer_groups):
                    run = _group_forward(layer_group)
                    if layer_group.is_prod():
                        # Prod layer (none where the sum group above forms its values: `_stream_fusion_groups`)
                        if layer_id not in fused:
                            run(node_mars, element_mars)

                    elif layer_group.is_sum():
                        # Sum layer
                        alg = propagation_alg[layer_id] if per_layer_alg else propagation_alg
                        extra = sum_opts if layer_id - 1 not in fused else \
                            dict(sum_opts, stream_children = self.__dict__["_fused_child_tables"][layer_id - 1])
                        if layer_id in sources:         # (its products' children's values: `_value_sources`)
                            extra = dict(extra, children_source = sources[layer_id])
                        if id(layer_group) in given:
                            run(node_mars, element_mars, params, propagation_alg = alg, op_params = op, **extra)
                        else:
                            run(node_mars, element_mars, params, propagation_alg = alg, **extra)

                    else:
                        raise ValueError(f"Unknown layer type {type(layer)}.")

            # (the copy's buffer made outside a capture; whether this pass makes the copy -- eagerly or replayed from a
            # graph, which runs none of `_run_inner_layers` -- kept for the backward that follows)
            made = bool(op_groups) and self._param_operands(B, refresh = False) is not None
            # (the tokens and the map of rows the inner layers read, at fixed addresses where a graph may serve the
            # pass: `_fix_graph_inputs` -- before the decisions below, whose trials run the layers on the pass's own
            # tensors: what a layer keeps from a trial for the pass, the pass finds)
            self._fix_graph_inputs(sum_opts, record, apply_cudagraph)
            # (the product layer groups this pass leaves to the stream kernels of the sum group above: decided before
            # the pass, outside a capture)
            fused = self._stream_fusion_groups(B, sum_opts, propagation_alg, op_groups)
            if skipped and any(k - 1 not in fused for k in sources):
                # (the fusion moved since it was read for the sources: the input layers left out run now, and every
                # sum group reads their rows)
                for idx in sorted(skipped):
                    self.input_layer_group[idx](inputs, self.node_mars, **kwargs)
                sources, skipped = {}, frozenset()
            # (the input layers whose rows of `node_mars` this pass did not write: what reads them after it must know)
            self.__dict__["_inputs_unrun"] = skipped
            self._run_inner_pass(_run_inner_layers, 0, (self.node_mars, self.element_mars, self.params),
                                 self._graph_key_options(sum_opts, propagation_alg = propagation_alg,
                                                         param_operands = op_groups, stream_fusion = fused,
                                                         value_sources = frozenset(sources)),
                                 record = record, apply = apply_cudagraph, record_on_repeat = on_repeat)
            self.__dict__["_param_operands_made"] = made
            if record:
                register_cudagraph_owner(self)

            lls = self.node_mars[self._root_node_range[0]:self._root_node_range[1],:]
            lls = lls.permute(1, 0)

        ## Create/Update cache if needed ##

        if return_cache:
            if cache is None:
                cache = dict()

            with torch.no_grad():
                cache["node_mars"] = self.node_mars.clone()

        ## Add gradient hook for backward pass ##

        if torch.is_grad_enabled() and differentiable:
            # Log-likelihoods differentiable in the call's tensors that require grad (`model/differentiable.py`), instead
            # of the hook below, which runs the backward for EM flows
            from .differentiable import differentiable_entries, _DifferentiableLLs
            assert input_layer_fn is None and cache is None and not return_cache, \
                "`differentiable = True` takes the plain forward only."
            entries = differentiable_entries(self, given)
            if not entries:
                return lls.clone()
            if param_flows_weights is not None:
                assert param_flows_weights.shape == lls.shape[:1] and param_flows_weights.is_floating_point(), \
                    "`param_flows_weights`: a [B] float tensor."
            return _DifferentiableLLs.apply(lls.detach(), self, origin_inputs, given, entries, param_flows_mask,
                                            param_flows_weights, *[e[3] for e in entries])

        if torch.is_grad_enabled():
            lls.requires_grad = True
            lls.register_hook(
                partial(
                    _pc_model_backward_hook, 
                    pc = self, 
                    inputs = origin_inputs, 
                    record_cudagraph = record_cudagraph, 
                    apply_cudagraph = apply_cudagraph,
                    propagation_alg = propagation_alg,
                    **kwargs,
                    **({} if param_flows_mask is None else {"param_flows_mask": param_flows_mask})
                )
            )

        if return_cache:
            return lls.clone(), cache
        else:
            return lls.clone()

    def _plan_param_flow_stores(self, B: int, flows_memory: float, pflow_temperature: float, propagation_alg,
                                defer: bool, mode = None, frozen: frozenset = frozenset()):
        """The pass's parameter-flow STORES. At `flows_memory = 0` every slot of `param_flows` is reset before the
        layers add their flows; instead, walking the sum layers in backward order, a partition whose kernel can store
        (`SumLayer.param_flow_slot_plan`) and whose slots no earlier writer of the pass touched STORES them -- the reset
        folded into its write --, and only the slots no storing writer covers are zeroed (`init_param_flows`'s
        `_zero_ranges`; among them every slot written by an accumulating kernel and every slot nobody writes). Sets each
        layer's `_pf_store_flags` (partition -> stores) for the pass -- read only by a backward given `pf_store_first`, the
        circuit's option for this pass, so a layer's backward called on its own accumulates; the plan is cached per (batch, options). At any
        other memory the flows are scaled as before and nothing stores. Returns the ranges to zero, or None for all.
        The input layers' flow buffers are separate and untouched. `frozen`: the layers (by `id`) that write no
        parameter flows this pass (`_frozen_layers`): their slots are not stored, so zeroed."""
        groups = self.inner_layer_groups
        sums = self.__dict__.get("_pf_sum_layers")
        if sums is None:                                   # (the sum layers in backward order, once)
            sums = self.__dict__["_pf_sum_layers"] = [(lid, layer) for lid in range(len(groups) - 1, -1, -1)
                                                       if groups[lid].is_sum() for layer in groups[lid]]
        if flows_memory != 0.0 or not sums:
            if self.__dict__.get("_pf_applied_key") is not None:
                for _, layer in sums:
                    layer.__dict__["_pf_store_flags"] = {}
                    layer.__dict__["_pf_store_key"] = None
                self.__dict__["_pf_applied_key"] = None
            return None
        key = (B, float(pflow_temperature), propagation_alg if isinstance(propagation_alg, str) else tuple(propagation_alg),
               bool(defer), mode, self.num_param_flows, frozen)
        plans = self.__dict__.setdefault("_pf_store_plans", {})
        plan = plans.get(key)
        if plan is None:
            from pyjuice.layer.sum_layer import _merge_ranges, _ranges_overlap, _ranges_complement
            seen = np.zeros((0, 2), dtype = np.int64)
            stored, flags = [], []
            for lid, layer in sums:
                alg = propagation_alg if isinstance(propagation_alg, str) else propagation_alg[lid]
                f = {}
                if id(layer) in frozen:                    # (writes nothing: stores nothing, its slots zeroed)
                    flags.append(f)
                    continue
                for pid, (ranges, capable) in enumerate(layer.param_flow_slot_plan(B, pflow_temperature, alg, defer, mode)):
                    store = capable and not _ranges_overlap(seen, ranges)
                    f[pid] = store
                    if store:
                        stored.append(ranges)
                    if ranges.shape[0]:
                        seen = _merge_ranges(np.concatenate([seen, ranges]))
                flags.append(f)
            covered = _merge_ranges(np.concatenate(stored)) if stored else np.zeros((0, 2), dtype = np.int64)
            zero = _ranges_complement(covered, self.num_param_flows)
            if len(zero) > 256 or zero == [(0, self.num_param_flows)]:   # (too fragmented, or nothing stored: one zero pass)
                zero = None
            # (each layer's decisions as the tuple its launch-plan key holds, built once here)
            plan = plans[key] = (flags, [tuple(sorted(f.items())) for f in flags], zero)
            self.__dict__["_pf_applied_key"] = None        # (a new plan: the layers take its decisions below)
        flags, keys, zero = plan
        if self.__dict__.get("_pf_applied_key") != key:   # (the layers hold the last plan's decisions)
            for (_, layer), f, k in zip(sums, flags, keys):
                layer.__dict__["_pf_store_flags"] = f
                layer.__dict__["_pf_store_key"] = k
            self.__dict__["_pf_applied_key"] = key
        return zero

    def backward(self, inputs: Optional[torch.Tensor] = None, 
                 ll_weights: Optional[torch.Tensor] = None,
                 compute_param_flows: bool = True, 
                 flows_memory: float = 1.0,
                 input_layer_fn: Optional[Union[str,Callable]] = None,
                 cache: Optional[dict] = None,
                 sum_layer_pre_backward_callback: Optional[Callable] = None,
                 sum_layer_post_backward_callback: Optional[Callable] = None,
                 return_cache: bool = False,
                 record_cudagraph: Optional[bool] = None, 
                 apply_cudagraph: bool = True,
                 allow_modify_flows: bool = False,
                 propagation_alg: Union[str,Sequence[str]] = "LL",
                 logspace_flows: bool = True,
                 negate_pflows: bool = False,
                 _inner_layers_only: bool = False,
                 _disable_buffer_init: bool = False,
                 pflow_temperature: float = 1.0,
                 temper_eflow: bool = False,
                 compute_external_grads: bool = True,
                 param_flows_mask: Optional[torch.Tensor] = None,
                 keep_input_flows: bool = True,
                 **kwargs):
        """
        Backward evaluation of the PC that computes node flows as well as parameter flows.

        :param inputs: input tensor of size `[B, num_vars]`
        :type inputs: torch.Tensor

        :param ll_weights: weights of the log-likelihoods of size [B] or [num_roots, B]
        :type ll_weights: torch.Tensor

        :param param_flows_mask: `[B]` bool: the samples whose flows the parameter flows take (and `_cum_flow`, the EM
            step's normalizer: their weights); the node flows and the gradients stay every sample's. With
            `compute_param_flows`; a pass with one runs eagerly, its layers' parameter flows not deferred. A layer
            with an external parameterization takes it where the parameterization does
            (`SumParameterization.honors_param_flows_mask`), and raises NotImplementedError elsewhere
        :type param_flows_mask: Optional[torch.Tensor]

        :param input_layer_fn: Custom forward function for input layers; if it is a string, then try to call the corresponding member function of the input layers
        :type input_layer_fn: Optional[Union[str,Callable]]

        :param record_cudagraph: as in :func:`forward`; a backward given layer callbacks always runs eagerly
        :type record_cudagraph: Optional[bool]

        :param keep_input_flows: False: the caller reads no input node's flow after the call (the differentiable mode's
            backward). The input layers that read none of their nodes' flows either -- no parameter flows to make, no
            evidence gradient asked (`_unread_input_layers`) -- are not run, and a sum layer group whose children are all
            such nodes, through the product group below it that it takes over (`stream_children`), is told so
            (`skip_child_flows`): its parameterization's kernels may leave those flows out
            (`SumParameterization.skips_child_flows`). Their rows of `node_flows` are then left as they were set.
        :type keep_input_flows: bool

        :param apply_cudagraph: as in :func:`forward`
        :type apply_cudagraph: bool
        """

        self._num_runs = getattr(self, "_num_runs", 0) + 1
        self._run_params["allow_modify_flows"] = allow_modify_flows
        self._run_params["propagation_alg"] = propagation_alg
        self._run_params["logspace_flows"] = logspace_flows
        self._run_params["negate_pflows"] = negate_pflows
        self._run_params["precision"] = self.precision
        _pop_removed_precision_flags(kwargs)
        self._run_params["pflow_temperature"] = pflow_temperature
        self._run_params["temper_eflow"] = temper_eflow

        assert self.node_mars is not None and self.element_mars is not None, "Should run forward path first."
        call_inputs = inputs                                    # ([B, num_vars]: what a sum reading its leaf reads)
        if input_layer_fn is None:
            assert inputs.dim() == 2 and inputs.size(1) == self.num_vars
            inputs = inputs.permute(1, 0)

        with device_grad_controller(device = self.device, no_grad = True):

            B = self.node_mars.size(1)
            pmask = param_flows_mask if compute_param_flows else None
            if pmask is not None:
                assert pmask.dtype == torch.bool and pmask.shape == (B,), "`param_flows_mask`: a [B] bool tensor."
                assert input_layer_fn is None, "`param_flows_mask`: the input layers' own backward (no `input_layer_fn`)."

            ## Initialize buffers for backward pass ##

            if not _disable_buffer_init:
                self._init_buffer(name = "node_flows", shape = (self.num_nodes, B), set_value = 0.0 if not logspace_flows else -float("inf"))
                self._init_buffer(name = "element_flows", shape = (self.num_elements, B), set_value = 0.0 if not logspace_flows else -float("inf"))

            # Tempered pflows
            if abs(pflow_temperature - 1.0) >= 1e-6:
                assert hasattr(self, "node_mars_tempered")
                kwargs["node_mars_tempered"] = self.node_mars_tempered

            # Set root node flows
            def _set_root_node_flows():
                nonlocal ll_weights
                nonlocal logspace_flows
                if ll_weights is None:
                    root_flows = 1.0 if not logspace_flows else 0.0
                    self.node_flows[self._root_node_range[0]:self._root_node_range[1],:] = root_flows
                else:
                    if ll_weights.dim() == 1:
                        ll_weights = ll_weights.unsqueeze(0)

                    assert ll_weights.size(0) == self.num_root_nodes

                    root_flows = ll_weights if not logspace_flows else ll_weights.log()
                    self.node_flows[self._root_node_range[0]:self._root_node_range[1],:] = root_flows

            _set_root_node_flows()

            # Accumulate the total amount of flows added to the PC
            if compute_param_flows:
                # (added on the device: no host synchronization in the pass)
                if ll_weights is None:
                    self._add_cum_flow((self._root_node_range[1] - self._root_node_range[0]) *
                                       (B if pmask is None else pmask.sum()))
                else:
                    self._add_cum_flow((ll_weights if pmask is None else ll_weights * pmask).sum())

            # Load cached node flows
            if self._buffer_matches(name = "node_flows", cache = cache):
                self.node_flows[:,:] = cache["node_flows"]

            ## Initialize parameter flows ##
            # (`flows_memory = 0`: the pass's first writer of a slot stores it, the reset folded into its write --
            # `_plan_param_flow_stores`; only the slots no storing writer covers are zeroed here)
            # (not where a mask restricts the parameter flows to some samples: the layers mask the node flows the
            # parameter-flow kernels read for the time of their call)
            pf_defer = sum_layer_pre_backward_callback is None and sum_layer_post_backward_callback is None and \
                pmask is None
            # (the plain sum layers whose every node group is frozen, `freeze_params`: no parameter flows)
            frozen_ids = self._frozen_layers() if compute_param_flows else frozenset()
            if compute_param_flows:
                zero_ranges = self._plan_param_flow_stores(B, flows_memory, pflow_temperature, propagation_alg, pf_defer,
                                                           kwargs.get("mode"), frozen_ids)
                self.init_param_flows(flows_memory = flows_memory, _zero_ranges = zero_ranges)
            else:
                self._plan_param_flow_stores(B, 1.0, pflow_temperature, propagation_alg, pf_defer)   # (flags cleared)

            ## External parameters: reuse what the forward staged; reset the gradient buffers ##
            self._check_external_params_kwargs(kwargs)
            self._resolve_backward_external_params(kwargs)
            self._init_external_params_grads(kwargs, B, compute_external_grads)

            ## Run backward pass ##

            # Inner layers. As in `forward`, everything the sum layers are given besides the buffers is in
            # `sum_opts`, which is also what a recorded graph is keyed on. A query's `compute_param_flows =
            # False` used to replay a training step's graph, which writes parameter flows.
            #
            # `defer_param_flows`: a layer may leave its parameter flows to the end of the pass (`deferred_scope`, e.g.
            # a tied group's, added by one contraction) -- not when a layer callback is given, which sees the flows
            # between layers.
            sum_opts = dict(kwargs,
                            param_flows = self.param_flows if compute_param_flows else None,
                            denom_param_flows = self.denom_param_flows if compute_param_flows else None,
                            allow_modify_flows = allow_modify_flows, logspace_flows = logspace_flows,
                            negate_pflows = negate_pflows, precision = self.precision,
                            pflow_temperature = pflow_temperature, temper_eflow = temper_eflow,
                            defer_param_flows = compute_param_flows and pf_defer,
                            pf_store_first = compute_param_flows and flows_memory == 0.0)
            if self.__dict__.get("_sums_read_inputs", False):
                sum_opts["_inputs"] = call_inputs
            if pmask is not None:
                sum_opts["param_flows_mask"] = pmask

            def _inner_layers():

                # The bf16 copy of shared fp32 parameters, for the element kernels of the layers that read it
                # (`_param_operands`, `SumLayer.backward`'s `op_params`): the forward's, or made before this pass
                op = self._param_operands(B, refresh = False) if op_groups else None
                given = op_groups if op is not None else ()

                # (the buffers, the parameters and the groups looked up once, as the forward's loop does -- nothing in
                # the pass rebinds them --, and the callbacks' arguments made only where a callback is given: two calls a
                # sum group, ~3 us of host time each, for none)
                node_flows, element_flows = self.node_flows, self.element_flows
                node_mars, element_mars, params = self.node_mars, self.element_mars, self.params
                groups = list(self.inner_layer_groups)
                callbacks = sum_layer_pre_backward_callback is not None or sum_layer_post_backward_callback is not None
                cb_args = dict(node_flows = node_flows, element_flows = element_flows, node_mars = node_mars,
                               element_mars = element_mars, params = params,
                               param_flows = self.param_flows if hasattr(self, "param_flows") else None) \
                    if callbacks else None

                # Backward pass for inner layers
                for layer_id in range(len(groups) - 1, -1, -1):
                    layer_group = groups[layer_id]

                    if layer_group.is_prod():
                        # Prod layer (none where the sum group above wrote its children's flows: `_stream_fusion_bk_groups`)
                        if layer_id not in fused_bk:
                            _group_backward(layer_group)(node_flows, element_flows, logspace_flows = logspace_flows)

                    elif layer_group.is_sum():
                        # Sum layer

                        # First recompute the previous product layer (none where this group forms its values itself)
                        if layer_id - 1 not in fused_bk:
                            prod = groups[layer_id - 1]
                            (prod.layers[0].forward if len(prod.layers) == 1 else prod.forward)(node_mars, element_mars)

                        # Execute pre-backward callback
                        if sum_layer_pre_backward_callback is not None:
                            layer_group.callback(sum_layer_pre_backward_callback, **cb_args)

                        # Backward sum layer
                        alg = propagation_alg if isinstance(propagation_alg, str) else propagation_alg[layer_id]
                        extra = sum_opts if layer_id - 1 not in fused_bk else \
                            dict(sum_opts, stream_children = self.__dict__["_fused_child_tables"][layer_id - 1])
                        if layer_id in skip_groups:
                            extra = dict(extra, skip_child_flows = True)
                        run = _group_backward(layer_group)
                        if frozen_ids and any(id(l) in frozen_ids for l in layer_group.layers):
                            # (a frozen layer's element flows alone: the group's layers one by one)
                            ef = dict(extra, param_flows = None, denom_param_flows = None, defer_param_flows = False,
                                      pf_store_first = False)
                            ops = dict(op_params = op) if id(layer_group) in given else {}
                            for l in layer_group.layers:
                                l.backward(node_flows, element_flows, node_mars, element_mars, params, propagation_alg = alg,
                                           **ops, **(ef if id(l) in frozen_ids else extra))
                        elif id(layer_group) in given:
                            run(node_flows, element_flows, node_mars, element_mars, params, propagation_alg = alg,
                                op_params = op, **extra)
                        else:
                            run(node_flows, element_flows, node_mars, element_mars, params, propagation_alg = alg,
                                **extra)

                        # Execute post-backward callback
                        if sum_layer_post_backward_callback is not None:
                            layer_group.callback(sum_layer_post_backward_callback, **cb_args)

                    else:
                        raise ValueError(f"Unknown layer type {type(layer)}.")

            def _run_inner_layers():
                # What the layers deferred to the end of the pass, run inside it: a graph recorded from the pass replays it
                with deferred_scope() as deferred:
                    _inner_layers()
                    deferred.run()

            # Callbacks run inside the captured region and could do anything, so they make the pass eager; so does a
            # mask of the parameter flows (the layers' masking is host work around their kernels)
            no_callbacks = sum_layer_pre_backward_callback is None and sum_layer_post_backward_callback is None
            use_graphs = no_callbacks and pmask is None
            # (as the forward: a `fast_inference` scope that allows graphs records them for the whole block -- the
            # backward of its forward too)
            from pyjuice.utils.fast_inference import cudagraphs_allowed, register_cudagraph_owner
            if record_cudagraph or cudagraphs_allowed():
                record, on_repeat = True, False
            elif record_cudagraph is None:
                record, on_repeat = self.cuda_graphs, True          # the circuit's default: OFF unless compiled with it
            else:
                record, on_repeat = False, False
            # The copy the forward made -- the parameters it computed the node values with -- else made here, before the
            # pass (outside a capture, so a replayed pass is preceded by it as an eager one is); for the groups that take
            # it at this batch size (`_param_operand_groups`), as its forward's did
            op_groups = self._param_operand_groups(B)
            if op_groups:
                self._param_operands(B, refresh = None)
            # (the product layer groups whose forward and backward the sum group above takes over: decided before the
            # pass, outside a capture; not where the flows did not start at -inf -- buffers kept or loaded from a cache
            # --, nor under callbacks, which see the flows between the layers; a mask of the parameter flows is one of
            # the call's options each sum layer honors or not, `stream_fusion_accepts`)
            if use_graphs:
                # (before the decisions, as the forward's: their trials run the layers on the pass's own tensors)
                self._fix_graph_inputs(sum_opts, record, apply_cudagraph)
            fused_bk = (self._stream_fusion_bk_groups(B, sum_opts, propagation_alg, op_groups)
                        if no_callbacks and not _disable_buffer_init and cache is None else frozenset())
            # (the input layers whose nodes' flows no one reads, and the sum groups that may leave their children's out)
            unread_inputs = frozenset() if keep_input_flows or input_layer_fn is not None or return_cache else \
                self._unread_input_layers(kwargs, compute_param_flows)
            skip_groups = self._unread_child_groups(unread_inputs, fused_bk) if unread_inputs else frozenset()
            self._run_inner_pass(_run_inner_layers, 1,
                                 (self.node_flows, self.element_flows, self.node_mars, self.element_mars, self.params),
                                 self._graph_key_options(sum_opts, propagation_alg = propagation_alg,
                                                         param_operands = op_groups, stream_fusion_bk = fused_bk,
                                                         frozen_layers = frozen_ids, skip_child_flows = skip_groups),
                                 record = use_graphs and record, apply = use_graphs and apply_cudagraph,
                                 record_on_repeat = on_repeat, reads_layer_states = True)
            if use_graphs and record:
                register_cudagraph_owner(self)

            # Compute backward pass for all input layers
            if not _inner_layers_only:
                for idx, layer in enumerate(self.input_layer_group):
                    if idx in unread_inputs:                    # (reads none of its nodes' flows: nothing to do)
                        continue
                    if input_layer_fn is None:
                        # (an input layer with an external parameterization is told whether parameter flows are wanted)
                        extra = {} if layer.parameterization is None else {"_compute_param_flows": compute_param_flows}
                        if pmask is not None:
                            extra["param_flows_mask"] = pmask
                        layer.backward(inputs, self.node_flows, self.node_mars, logspace_flows = logspace_flows, **kwargs,
                                       **extra)

                    elif isinstance(input_layer_fn, str):
                        assert hasattr(layer, input_layer_fn), f"Custom input function `{input_layer_fn}` not found for layer type {type(layer)}."
                        getattr(layer, input_layer_fn)(inputs, self.node_flows, self.node_mars, logspace_flows = logspace_flows, **kwargs)

                    elif isinstance(input_layer_fn, Callable):
                        ret = input_layer_fn(layer, inputs, self.node_flows, self.node_mars, logspace_flows = logspace_flows, **kwargs)

                        # If the layer is not handled by `input_layer_fn`, we assume it will return `False`
                        if not ret and ret is not None:
                            layer.backward(inputs, self.node_flows, self.node_mars, logspace_flows = logspace_flows, **kwargs)

                    else:
                        raise ValueError(f"Custom input function should be either a `str` or a `Callable`. Found {type(input_layer_fn)} instead.")

        self._write_external_params_grads()

        if return_cache:
            if cache is None:
                cache = dict()

            with torch.no_grad():
                cache["node_flows"] = self.node_flows.clone()

            return cache
        else:
            return None

    def forward_ll(self, *args, **kwargs):
        self.forward(*args, propagation_alg = "LL", **kwargs)

    def forward_mpe(self, *args, **kwargs):
        self.forward(*args, propagation_alg = "MPE", **kwargs)

    def forward_general_ll(self, *args, alpha: float = 1.0, **kwargs):
        self.forward(*args, propagation_alg = "GeneralLL", **kwargs)

    def layers(self, reverse: bool = False, ret_layer_groups: bool = False, ignore_input_layers: bool = False):
        """
        Returns an iterator of all PC layers.

        :param ret_layer_groups: whether to return `LayerGroup`s instead of `Layer`s
        :type ret_layer_groups: bool
        """
        return layer_iterator(self, reverse = reverse, ret_layer_groups = ret_layer_groups, ignore_input_layers = ignore_input_layers)

    def _get_num_vars(self, ns: CircuitNodes):
        num_vars = 0
        for v in ns.scope:
            if (v + 1) > num_vars:
                num_vars = v + 1
        return num_vars


def compile(ns: CircuitNodes, layer_sparsity_tol: float = 0.5, 
            max_num_partitions: Optional[int] = None, disable_gpu_compilation: bool = False, 
            force_gpu_compilation: bool = False,
            max_tied_ns_per_parflow_block: int = 32,
            device: Optional[Union[int,torch.device]] = None,
            verbose: bool = True, cuda_graphs: bool = False, precision: str = "auto",
            param_dtype: torch.dtype = torch.float32) -> nn.Module:
    """
    Compile a PC represented by a DAG into an equivalent `torch.nn.Module`.

    :param ns: the root node of the PC's DAG
    :type ns: CircuitNodes

    :param layer_sparsity_tol: the maximum allowed fraction for added pseudo edges within every layer (better to set to a small number for sparse/block-sparse PCs)
    :type layer_sparsity_tol: float

    :param max_num_partitions: maximum number of partitions in a layer
    :type max_num_partitions: Optional[int]

    :param disable_gpu_compilation: force PyJuice to use CPU compilation
    :type disable_gpu_compilation: bool

    :param force_gpu_compilation: force PyJuice to use GPU compilation
    :type force_gpu_compilation: bool

    :param max_tied_ns_per_parflow_block: how many groups of tied parameters are allowed to share the same flow/gradient accumulator (higher values -> consumes less GPU memory; lower values -> potentially avoid stalls caused by atomic operations)
    :type max_tied_ns_per_parflow_block: int

    :param device: Which GPU do we use for compilation (the default is `torch.cuda.current_device`)
    :type device: Optional[Union[int,torch.device]]

    :param verbose: Whether to display the progress of the compilation
    :type verbose: bool

    :param cuda_graphs: record CUDA graphs of the inner layers by default (see :class:`TensorCircuit`); OFF
        by default
    :type cuda_graphs: bool

    :param precision: precision of the sum layers' products: "auto" (the default; the fastest per layer), "tf32"
        or "fp32" (see :attr:`TensorCircuit.precision`; settable after compiling)
    :type precision: str

    :param param_dtype: the dtype the sum layers' parameters are stored in, ``torch.float32`` (the default) or
        ``torch.bfloat16`` (see :attr:`TensorCircuit.param_dtype`)
    :type param_dtype: torch.dtype

    :returns: the compiled PC with type `torch.nn.Module`
    """
    return TensorCircuit(ns, layer_sparsity_tol = layer_sparsity_tol, max_num_partitions = max_num_partitions,
                         disable_gpu_compilation = disable_gpu_compilation, force_gpu_compilation = force_gpu_compilation,
                         max_tied_ns_per_parflow_block = max_tied_ns_per_parflow_block, device = device, verbose = verbose,
                         cuda_graphs = cuda_graphs, precision = precision, param_dtype = param_dtype)


from __future__ import annotations

import contextlib
import os
import numpy as np
import torch
import torch.nn as nn
import triton
import warnings

try:
    from triton.runtime.errors import OutOfResources as _TritonOutOfResources
except Exception:  # pragma: no cover - guards across triton versions
    class _TritonOutOfResources(Exception):
        pass
from copy import deepcopy
from typing import Sequence, List, Optional, Tuple

from pyjuice.nodes import SumNodes
from pyjuice.utils.parameter_list import FastParamList
from pyjuice.utils.util import host_cdiv, host_next_power_of_2
from pyjuice.utils.launch_plans import LaunchPlans
from .kernels import sum_forward_block_sparse as fw_bsparse
from .kernels import sum_forward_block_sparse_fused as fw_fused
from .kernels import sum_forward_sparse as fw_sparse
from .kernels import sum_backward_node_flows as bk_nflows
from .kernels import sum_backward_element_block_sparse as bk_ele_bsparse
from .kernels import sum_backward_element_block_sparse_fused as bk_ele_fused
from .kernels import sum_backward_element_sparse as bk_ele_sparse
from .kernels import sum_backward_param_block_sparse as bk_par_bsparse
from .kernels import sum_backward_param_sparse as bk_par_sparse
from .kernels import autotune
from .layer import Layer
from .backend.node_partition import partition_nodes_by_n_edges
from .backend.index_set import batched_index_set, index_cum
from .compilation import get_sum_layer_forward_stats, sum_layer_forward_compilation, \
                         get_sum_layer_backward_stats, \
                         sum_layer_backward_compilation, next_power_of_2


# Launch tuning for the block-sparse parameter-flow backward kernel (kernel body unchanged).
# When enabled, the dominant LL block-sparse-dot regime uses a larger `TILE_SIZE_K`, a
# smaller `TILE_SIZE_B`, and `num_warps = 8`. `TILE_SIZE_M` -- which sets the node group over
# which the `log_n_fdm_max` stabilizer is taken -- is left unchanged, so per-element results
# match the original up to floating-point reduction-order noise (the same ~1e-7 order as the
# atomic-add nondeterminism already present in this kernel). These constants are tuned for an
# RTX PRO 6000 (Blackwell); set to False to recover the exact original launch configuration.
BACKWARD_PAR_FLOW_TUNED = True

# Analogous tuning for the block-sparse element-flow backward kernel: a larger TILE_SIZE_M
# (element-output tiling only, so bit-exact). Tuned for an RTX PRO 6000; set False to disable.
BACKWARD_ELE_FLOW_TUNED = True

# Optional CUDA (CuTe/CUTLASS + fp16 + TMA) fast path for the block-sparse element-flow backward
# `_bk_triton_block_sparse_ele_kernel`. When enabled AND all dispatch conditions hold (LL, logspace
# flows, allow_modify_flows / allow_neg_flows / accumulate_ch_flows all off, no tempering / partial
# eval, TILE_SIZE_K == 64, ptr_inc_step == 1, block_size % 128 == 0, batch % 64 == 0, and a
# TMA-capable GPU sm_90+ with CUTLASS), it replaces the Triton ele launch. Numerically equivalent
# (fp16 dot + fp32 accumulate; ~1.07e-3 in log-space, under the 1.5e-3 bound). The best of {CUDA,
# Triton} is autotuned once per layer signature INTO A SCRATCH BUFFER (never the live element_flows,
# which is read-accumulate-write when accumulate_ch_flows=True) and cached. Falls back to Triton on
# any unsupported shape / missing toolchain. Set False to disable.
BACKWARD_ELE_FLOW_CUDA = True

# Optional CUDA (CuTe/CUTLASS + fp16 + TMA) fast path for the block-sparse parameter-flow backward
# `_bk_triton_block_sparse_par_kernel(_rmw)`. When enabled AND all dispatch conditions hold (LL,
# logspace flows, allow_modify_flows / allow_neg_flows / negate_pflows all off, temperature 1,
# collision-free (untied) param-flow slots, contiguous cids / block_size-strided pids&pfids,
# block_size % 64 == 0, num_edges % 128 == 0, batch % 32 == 0, and a TMA-capable GPU sm_90+ with
# CUTLASS), it replaces the Triton param launch. Numerically equivalent (fp16 dot + fp32 accumulate;
# unbiased, < 1e-3 in log-param space). It is a batch-contraction GEMM whose epilogue is the dominant
# (params-I/O) cost; the kernel uses BK=32 for 4-CTA occupancy, edge-blocking to share node loads, and
# a 128-bit vectorized RMW epilogue. The best of {CUDA, Triton} is autotuned once per layer signature
# INTO A SCRATCH BUFFER (never the live param_flows, which is read-accumulate-write) and cached. Falls
# back to Triton on any unsupported shape / missing toolchain. Set False to disable.
BACKWARD_PAR_FLOW_CUDA = True

# Launch tuning for the block-sparse sum-layer FORWARD kernel (kernel body unchanged). In the LL
# block-sparse-dot regime, `emars_max` / `exp(emars - max)` / the `emars` load depend only on
# (edge, batch), not on the output node, so the standard `TILE_SIZE_M = 32` recomputes them
# `block_size / TILE_SIZE_M` times across the m-tile programs of a block. `TILE_SIZE_M` and
# `BLOCK_B` are pure output- / batch-tiling (the max stabilizer is over `TILE_SIZE_K` edges,
# left unchanged), so enlarging them is BIT-EXACT; doing so amortizes the redundant max/exp/load
# (`TILE_SIZE_M`) and the `epars` load (`BLOCK_B`). Raises the tile cap 2048 -> 4096 (=> 64x64 for
# `TILE_SIZE_K = 64`). Auto-falls-back on `OutOfResources` (smaller GPUs). Tuned for an RTX PRO
# 6000 (Blackwell); set False to recover the exact original launch configuration.
FORWARD_SUM_TUNED = True

# Optional CUDA (CuTe/CUTLASS + TMA) fast path for the block-sparse sum-layer FORWARD `tlmm`
# kernel. When enabled AND all dispatch conditions hold (LL propagation, bf16 dot path, no
# partial-eval / tempering, block_size % 128 == 0, batch % 64 == 0, TILE_SIZE_K == 64, a
# contiguous edge/param layout, and a TMA-capable GPU sm_90+ with CUTLASS available), it replaces
# the Triton `tlmm` launch. The kernel is JIT-compiled on first use and is numerically equivalent
# to the Triton kernel (bf16 dot + fp32 accumulate; agrees to ~1.5e-3 in log-space, well within the
# accuracy bar). On ANY of: incompatible GPU, missing nvcc/CUTLASS, compile failure, or an
# unsupported layer shape, it transparently falls back to the Triton kernel. Set False to disable.
FORWARD_SUM_CUDA = True
from .kernels import c as cuda_kernels
from . import deferred_par
from .fused_children import form_elements, scatter_flows

# Node-tile sizes for the small-batch (batch < 16) block-sparse path. At tiny batch the GPU is
# filled by splitting the *node* dimension into many tiles (the batch dimension is too short to
# provide parallelism), so these are deliberately small. Tuned on an RTX PRO 6000; overridable via
# env for experimentation.
_SMALL_BATCH_FW_TILE_M = int(os.environ.get("PYJUICE_SB_FW_TM", 8))
_SMALL_BATCH_ELE_TILE_M = int(os.environ.get("PYJUICE_SB_ELE_TM", 8))
# Small-batch node-tile cap for the SPARSE element-flow backward kernel (block_size==1 / small-edge
# layers that miss the block-sparse path, e.g. HMM passthrough layers). The sparse kernel otherwise
# sets BLOCK_M = cs_block_size -> one serial program per node-block (~1 SM busy); capping it fans the
# node dimension across many programs. Pure tiling -> bit-identical. Tunable via env.
_SMALL_BATCH_SPARSE_TILE_M = int(os.environ.get("PYJUICE_SB_SPARSE_TM", 8))
# Gap-batch (16 <= batch < `_GAP_BATCH_MAX`) handling. Below batch 16 the small-batch tiling fires;
# the >=16 block-sparse / >=64-aligned CUDA paths only fully fill the SMs at larger batch. In the gap
# the budget heuristics balloon the tile sizes -> too few programs (e.g. the par kernel gets ~8 blocks
# at batch=16). For the parameter-flow kernel, shrinking the OUTPUT-COLUMN tile `TILE_SIZE_K` adds
# programs WITHOUT changing the bitwise result (only `TILE_SIZE_M` sets the max-stabilization group).
_GAP_BATCH_MAX = int(os.environ.get("PYJUICE_GAP_BATCH_MAX", 64))
_SMALL_BATCH_PAR_TILE_K = int(os.environ.get("PYJUICE_SB_PAR_TK", 16))
# Minimum block size for the small-batch (batch < 16) block-sparse path. Below this the sparse
# kernel is actually faster (its lower launch/tiling overhead beats the node-tiling parallelism when
# the node dimension is small). Re-measured on an RTX PRO 6000 after the small-batch block-sparse
# tiling/kernels landed: block_size >= 32 is now faster on the block-sparse path (eager +7..14%, and
# up to ~2x under CUDA graphs at block_size 64), while block_size == 16 regresses ~8% in eager (and
# is neutral under CUDA graphs) -- so the crossover dropped from ~128 to 32. Tunable via env.
_SMALL_BATCH_MIN_BLOCK_SIZE = int(os.environ.get("PYJUICE_SB_MIN_BS", 32))

# Block-sparse edge-tile trim: the compiler pads each partition's edge count up to a power of 2
# (`next_power_of_2`), but the block-sparse kernels iterate the edge dimension in fixed `TILE_SIZE_K`
# tiles. Tiles entirely beyond the partition's REAL (pre-pow2) max edge count are all padding (param 0
# -> the -inf dummy child element 0 -> contribute exactly 0), so iterating only
# `ceil(real_max / TILE_SIZE_K)` tiles is bit-identical and skips the padded work. The raw cids/pids
# stay pow2-wide (untouched), so the sparse / prod / compilation kernels and `mode="sparse"` are
# unaffected. Toggle for A/B; bit-identical so on by default.
_BLOCK_SPARSE_EDGE_TRIM = os.environ.get("PYJUICE_EDGE_TRIM", "1") != "0"

# Precision of a circuit's sum layers (`TensorCircuit.precision`). Forward: "auto" is the fastest per layer --
# bf16 products in the block-sparse kernels from batch 16 (~4e-3 in the log-likelihood of a 4096-latent HMM
# layer), TF32 on dense layers that take cuBLAS (below) -- but not on those whose fp32 parameters several layers
# share: those read a bf16 copy, `TensorCircuit._param_operands`, in the block-sparse kernels' bf16 products;
# "tf32" never uses bf16 (round-to-nearest TF32 in the
# Triton kernels, TF32 cuBLAS; ~5e-4); "fp32" gives fp32-level products (`tf32x3` in the Triton tlmm kernel,
# exact fp32 cuBLAS; ~1e-6). Batches below 16 run fp32 kernels in every mode. Backward: "auto" and "tf32" keep
# the round-to-nearest TF32 products -- under "auto" the element flows of the layers reading the bf16 copy have
# the stream kernel among their arms, on the copy (bf16 products, as on bf16-stored parameters; `SumLayer.backward`'s
# `op_params`); "fp32" takes `tf32x3` products (fp32-level, on tensor cores).
PRECISIONS = ("auto", "tf32", "fp32")


def _pop_removed_precision_flags(kwargs: dict) -> None:
    """
    `force_use_bf16` / `force_use_fp32` were replaced by the circuit's `precision`. Passed as False (their old
    default, a no-op) they are dropped; passed as True they raise, rather than silently computing in another
    precision than the caller asked for.
    """
    for name in ("force_use_bf16", "force_use_fp32"):
        if kwargs.pop(name, False):
            raise TypeError(f"`{name}` was removed: set the circuit's precision instead (`pc.precision = 'tf32'` "
                            f"or `'fp32'`, or `juice.compile(..., precision = ...)`).")

# Dense node blocks -- children a contiguous run of element rows, parameters strided by the block size, every
# block of the partition -- are matrix products with cuBLAS, on views of `params`: exponentiate the children,
# multiply, take the log. Used, for LL without tempering, only where MEASURED faster than the Triton / CUDA
# kernels' default (bf16) products. The gate is the work per child group (children x batch): a whole circuit
# runs the layers back to back, so the cuBLAS path's extra launches (a reduction, two element-wise kernels, the
# GEMMs) must be paid for by its faster product. Whole-HMM forward vs the kernels' default (latents x batch):
# 1024 x 128 0.79 (2^17: excluded), 1024 x 512 1.10, 4096 x 128 2.25, 4096 x 512 1.57; single layers lose below
# 1024-node blocks (256 latents 0.34-0.79). A fixed gate, never chosen by timing: the two sides differ numerically.
#
# Never a set of launches per child group (see `_dense_blocks`). Node blocks that share their children (an HMM
# layer) exponentiate them once for all blocks. Blocks that each have their own, evenly strided (HCLT: 2-127 groups
# per layer), are batched GEMMs over [groups, ...] views, each batch as many groups as `_DENSE_SCRATCH` child values
# hold (at least one; 32 for HCLT-1024 at batch 512), which bounds the path's scratch at 64 MB however many groups a
# layer has. Other layouts keep the kernels: a loop over HCLT-1024's 452 groups at batch 512 ran its forward at
# 0.71x the kernels' speed, batched GEMMs at 1.20x.
_DENSE_MIN_BLOCK_SIZE = 1024
_DENSE_MIN_WORK = 1 << 19
_DENSE_SCRATCH = 1 << 24

# Extra keyword arguments of the forward tlmm launch, shared rather than built per call (never mutated)
_FP32_DOT = {"fp32_dot": True}
_NO_KWARGS = {}
# ... and of the backward's element- / parameter-flow dot kernels in "fp32" mode (see `_PAR_DOT_IEEE`)
_TF32X3_DOT = {"DOT_TF32X3": True}

# Precision of the parameter-flow `tl.dot`. Triton defaults to TF32, which TRUNCATES the operands --
# a bias, ~6e-4 low per product. The default path now rounds the operands onto the TF32 grid first
# (`_round_to_tf32` in `layer/kernels`), which removes the bias at TF32 speed. MEASURED at block_size
# 16 / batch 512, param kernels only (profiler), per-node `max |sum_c F+ / sum_b f_b - 1|`:
#
#     tf32, truncated (before)   32.3 us   error 1.7e-3
#     tf32, rounded (default)    33.0 us   error 8.3e-4
#     ieee                       60.5 us   error 7.8e-4
#
# so IEEE no longer buys anything measurable here: what is left is the same with it on, i.e. it comes
# from upstream of this dot, not from it. Kept OFF BY DEFAULT and available as
# `PYJUICE_PAR_DOT_IEEE=1` for when the flows themselves are the object of study (validating a new
# kernel against a reference, a gradient check).
#
# In "fp32" mode (`force_use_fp32`) the element- and parameter-flow dots run in three TF32 passes
# (`DOT_TF32X3`, `input_precision = "tf32x3"`): fp32-level, on tensor cores. `PYJUICE_PAR_DOT_IEEE`
# still takes precedence in the parameter flows. That mode used to drop `tl.dot` altogether for
# broadcast sums, 20-50x slower on large layers and NOT a reliable accuracy route: its measured error
# moved between 6.2e-6 and 7.0e-4 across runs of the same shape, because the timing-based autotuner
# picked differently from run to run. (Likely Triton rewriting the fp32 broadcast sums into TF32 dots
# once a tuned tile was big enough; the kernels no longer use that form -- see `_BROADCAST_SUM_NOTE`
# in `layer/kernels/__init__.py`.) Tiles below 16 still sum without dots, in every mode.
#
# Every par kernel takes `DOT_IEEE` so the one launch site below can stay uniform, but it is inert in
# the `csmm2` forks: those reduce with `tl.sum`, not `tl.dot`, and have no precision to set.
_PAR_DOT_IEEE = os.environ.get("PYJUICE_PAR_DOT_IEEE", "0") != "0"

# Smallest batch whose parameter flows take the block-sparse kernel rather than the sparse one. Both
# are correct at any batch >= 3 (the block-sparse kernel needs `TILE_SIZE_B >= 4`). This used to be 16,
# as a guard against two block-sparse bugs that are both fixed: the partial batch tile (floor ->
# ceil, see `_backward_block_sparse_par_flows`) and the fp32 broadcast-sum miscompile that doubled
# its flows at batch 4 (see `_BROADCAST_SUM_NOTE` in `layer/kernels/__init__.py`).
#
# 9 is the measured crossover on an RTX PRO 6000 (fwd+bwd, 32 x 1024 HMMs): from 9 the batch tile is
# 16 wide and takes the tensor-core dot, so block-sparse wins -- CoDD's tied soft-evidence HMM
# 12.66 -> 10.27 ms at batch 14, an untied Categorical HMM 5.37 -> 4.11 ms -- while at <= 8 the sparse
# path (and its CUDA small-batch kernel, for untied layers) is 5-13% faster. A fixed threshold rather
# than a timed choice ON PURPOSE: the two paths differ numerically (the block-sparse one carries the
# same TF32 param-flow error as every batch >= 16), and numerics picked by a timing race are a trap.
_BLOCK_SPARSE_PAR_MIN_BATCH = int(os.environ.get("PYJUICE_BLOCK_SPARSE_PAR_MIN_BATCH", 9))

# SM count, cached: the occupancy heuristics below consult it per launch, and
# `torch.cuda.get_device_properties` is far too slow to call on a hot path.
_SM_COUNT = {}


def _sm_count(device) -> int:
    idx = device.index if getattr(device, "index", None) is not None else torch.cuda.current_device()
    n = _SM_COUNT.get(idx)
    if n is None:
        n = _SM_COUNT[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return n


def _merge_ranges(r: np.ndarray) -> np.ndarray:
    """Sorted disjoint `[start, end)` ranges (int64 [n, 2]) covering the union of `r`'s (adjacent ones joined)."""
    if r.shape[0] == 0:
        return np.zeros((0, 2), dtype = np.int64)
    r = r[np.argsort(r[:, 0], kind = "stable")]
    out = [list(r[0])]
    for s, e in r[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return np.asarray(out, dtype = np.int64)


def _ranges_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two sorted disjoint range sets share a slot."""
    if a.shape[0] == 0 or b.shape[0] == 0:
        return False
    # a range of `a` holding b's start, or an `a` start inside a `b` range
    i = np.searchsorted(a[:, 0], b[:, 0], side = "right") - 1
    if bool(np.any((i >= 0) & (a[np.maximum(i, 0), 1] > b[:, 0]))):
        return True
    return bool(np.any(np.searchsorted(a[:, 0], b[:, 1], side = "left") > np.searchsorted(a[:, 0], b[:, 0], side = "right")))


def _ranges_complement(a: np.ndarray, n: int):
    """The `[start, end)` gaps of sorted disjoint ranges `a` within `[0, n)`, as a list of pairs."""
    out, pos = [], 0
    for s, e in a.tolist():
        if s > pos:
            out.append((pos, s))
        pos = max(pos, e)
    if pos < n:
        out.append((pos, n))
    return out


class SumLayer(Layer, nn.Module):

    BLOCK_SPARSE = 0
    SPARSE = 1
    PYTORCH = 2
    STR2MODE = {"block_sparse": 0, "sparse": 1, "pytorch": 2}

    def __init__(self, nodes: Sequence[SumNodes], global_nid_start: int, 
                 global_pid_start: int, global_pfid_start: int, node2tiednodes: dict(),
                 layer_sparsity_tol: Optional[float] = None, 
                 max_num_partitions: Optional[int] = None,
                 max_tied_ns_per_parflow_block: int = 8,
                 disable_gpu_compilation: bool = False,
                 force_gpu_compilation: bool = False) -> None:

        Layer.__init__(self, nodes)
        nn.Module.__init__(self)

        assert len(nodes) > 0, "No input node."
        assert len(nodes) == len(set(nodes)), "Input node list contains duplicates."

        layer_nid_start = global_nid_start
        layer_pid_start = global_pid_start
        layer_pfid_start = global_pfid_start

        ## Get layer statistics & prepare for compilation ##

        # n_chs:       [num_node_blocks]          stores the number of child nodes of each node
        # Note: to allow different nodes to have different `ch_block_size`s, we record the number of 
        #       child **nodes** (instead of # node blocks) in `n_chs`
        layer_num_nblocks, layer_num_edges, n_chs = get_sum_layer_forward_stats(self.nodes, global_nid_start)

        self.num_nodes = layer_num_nblocks * self.block_size # Total number of nodes
        self.num_edges = layer_num_edges # Total number of edges

        # Find a good strategy to partition the node blocks according to their number of children 
        # to minimize total computation cost
        fw_partition_max_chs = partition_nodes_by_n_edges(
            n_chs, sparsity_tolerance = layer_sparsity_tol, max_num_partitions = max_num_partitions
        )

        # Since the triton kernels require the maximum number children for each block to be a power of 2,
        # we postprocess the partition sizes
        fw_partition_max_chs = torch.unique(next_power_of_2(fw_partition_max_chs))

        self.num_fw_partitions = len(fw_partition_max_chs) # Number of blocks

        # fw_n_partition_ids:      [num_nblocks]           stores the partition id for each node block
        # fw_n_id_in_partition:    [num_nblocks]           stores the index of the node blocks in the partition
        # fw_num_ngs_in_partition: [num_fw_partitions]     number of node blocks in each partition
        fw_n_partition_ids = torch.zeros([layer_num_nblocks], dtype = torch.long)
        fw_n_id_in_partition = torch.zeros([layer_num_nblocks], dtype = torch.long)
        fw_num_ngs_in_partition = torch.zeros([self.num_fw_partitions], dtype = torch.long)

        min_n_chs = 1
        for partition_id, max_n_chs in enumerate(fw_partition_max_chs):
            criterion = (n_chs >= min_n_chs) & (n_chs <= max_n_chs)
            partition_size = criterion.sum().item()

            fw_n_partition_ids[criterion] = partition_id
            fw_n_id_in_partition[criterion] = torch.arange(partition_size)
            fw_num_ngs_in_partition[partition_id] = partition_size

            min_n_chs = max_n_chs + 1

        ## Initialize forward pass ##

        # nids:      List[[partition_size]]                      stores node block ids
        # cids:      List[[partition_size, partition_max_n_chs]] stores indices of child node blocks
        # pids:      List[[partition_size, partition_max_n_chs]] stores indices of edge parameters (1st parameter of
        # every block) pfids:     List[[partition_size, partition_max_n_chs]] stores indices of edge parameter flows
        # (1st parameter flow of every block)
        nids, cids, pids, pfids, layer_pid_end, layer_pfid_end = sum_layer_forward_compilation(
            self.nodes, fw_partition_max_chs, fw_n_partition_ids, fw_n_id_in_partition, 
            fw_num_ngs_in_partition, n_chs, global_nid_start, global_pid_start, global_pfid_start, node2tiednodes,
            max_tied_ns_per_parflow_block = max_tied_ns_per_parflow_block,
            # GPU compilation is slightly slower for small layer due to the kernel jit compilation time
            use_cuda = force_gpu_compilation or (not disable_gpu_compilation and (self.num_edges > 1000))
        )

        # Store buffers for the forward pass
        self.partitioned_nids = FastParamList([nn.Parameter(tensor, requires_grad = False) for tensor in nids])
        self.partitioned_cids = FastParamList([nn.Parameter(tensor, requires_grad = False) for tensor in cids])
        self.partitioned_pids = FastParamList([nn.Parameter(tensor, requires_grad = False) for tensor in pids])
        self.partitioned_pfids = FastParamList([nn.Parameter(tensor, requires_grad = False) for tensor in pfids])

        # Store pre-compiled indices from `cids` and `pids` in the following buffer
        self._cached_fw_pcids = dict()

        # Per-signature cache for the optional CUDA fast path: (ebase, pbase, cuda_ok) where ebase /
        # pbase are the per-tile first child-node index / first param offset, and cuda_ok records
        # whether this layer's edge/param layout satisfies the kernel's contiguity assumptions.
        self._cached_fw_cuda = dict()
        # Small-batch (batch<16) forward CUDA fast path: per-signature (sb_ebase, sb_pbase, sb_ok),
        # where sb_ebase/sb_pbase are the per-node-block first child / first param and sb_ok records
        # whether the layer's children are GLOBALLY contiguous + params block_size-strided.
        self._cached_fw_sb = dict()
        self._cached_fw_sb_scratch = dict()           # the tensor-core small-batch forward's partials, per signature
        self._cached_bk_ele_mma = dict()              # the tensor-core small-batch element backward's 64-parent tables
        self._cached_bk_ele_mma_scratch = dict()      # ... and its partials, per signature
        # Below fp32 only: whether the CUDA kernels' 8-parameter loads are aligned for this layer's parameter bases,
        # per (kind, signature) -- see `_cuda_param_loads_aligned`. Never consulted at fp32.
        self._cached_param_align8 = dict()
        # Per partition: its plan on the dense cuBLAS path, or None where that path does not take it (see
        # `_dense_blocks`).
        self._cached_fw_dense = dict()
        # The settled forward (`forward`'s fast path): per (batch size, params dtype, precision) of a plain call, every
        # partition's tuned CUDA tlmm launch -- its tuner key and choice, its tables -- recorded by the full dispatch
        self._fw_fast = dict()

        # Layer info
        self._layer_nid_range = (layer_nid_start, layer_nid_start + self.num_nodes)
        self._layer_pid_range = (layer_pid_start, layer_pid_end)
        self._layer_pfid_range = (layer_pfid_start, layer_pfid_end)

        ## Initialize backward pass ##

        # A sum layer could have children of different block sizes
        # We separate and partition them into different backward kernels
        ch_gsize2cs, ch_gsize2num_nblocks, ch_gsize2n_pargs, cs2parns = get_sum_layer_backward_stats(nodes)

        # For every possible child block size, we first compute the best partition strategy.
        # We then move on to do the actual compilation
        chids = []
        parids = []
        parpids = []
        cs_block_sizes = []
        for ch_gsize in ch_gsize2n_pargs:

            num_nblocks = ch_gsize2num_nblocks[ch_gsize]
            n_pargs = ch_gsize2n_pargs[ch_gsize]

            # Find a good strategy to partition the node blocks according to their number of children 
            # to minimize total computation cost
            bk_partition_max_pars = partition_nodes_by_n_edges(
                n_pargs, sparsity_tolerance = layer_sparsity_tol, max_num_partitions = max_num_partitions
            )

            # Since the triton kernels require the maximum number children for each block to be a power of 2,
            # we postprocess the partition sizes
            bk_partition_max_pars = torch.unique(next_power_of_2(bk_partition_max_pars))
            num_bk_partitions = bk_partition_max_pars.size(0)

            # bk_n_partition_ids:      [num_nblocks]           stores the partition id for each node block
            # bk_n_id_in_partition:    [num_nblocks]           stores the index of the node blocks in the partition
            # bk_num_ngs_in_partition: [num_bk_partitions]     number of node blocks in each partition
            bk_n_partition_ids = torch.zeros([num_nblocks], dtype = torch.long)
            bk_n_id_in_partition = torch.zeros([num_nblocks], dtype = torch.long)
            bk_num_ngs_in_partition = torch.zeros([num_bk_partitions], dtype = torch.long)

            min_n_pars = 1
            for partition_id, max_n_pars in enumerate(bk_partition_max_pars):
                criterion = (n_pargs >= min_n_pars) & (n_pargs <= max_n_pars)
                partition_size = criterion.sum().item()

                bk_n_partition_ids[criterion] = partition_id
                bk_n_id_in_partition[criterion] = torch.arange(partition_size)
                bk_num_ngs_in_partition[partition_id] = partition_size

                min_n_pars = max_n_pars + 1

            # chids:      List[[partition_num_chs]]                         stores child block ids
            # parids:     List[[partition_num_chs, partition_max_n_pargs]]  stores parent node blocks' ids for each
            # child node parpids:    List[[partition_num_chs, partition_max_n_pargs]]  param id for the edges to parent
            # (correspond to `parids`)
            curr_chids, curr_parids, curr_parpids = sum_layer_backward_compilation(
                nodes = ch_gsize2cs[ch_gsize], 
                cs2parns = cs2parns,
                n_partition_ids = bk_n_partition_ids, 
                n_id_in_partition = bk_n_id_in_partition, 
                num_ngs_in_partition = bk_num_ngs_in_partition,
                partition_max_pars = bk_partition_max_pars,
                # GPU compilation is slightly slower for small layer due to the kernel jit compilation time
                use_cuda = force_gpu_compilation or (not disable_gpu_compilation and (self.num_edges > 1000))
            )

            chids.extend(curr_chids)
            parids.extend(curr_parids)
            parpids.extend(curr_parpids)
            cs_block_sizes.extend([ch_gsize] * num_bk_partitions)

        # Store buffers for the forward pass
        self.partitioned_chids = FastParamList([nn.Parameter(tensor, requires_grad = False) for tensor in chids])
        self.partitioned_parids = FastParamList([nn.Parameter(tensor, requires_grad = False) for tensor in parids])
        self.partitioned_parpids = FastParamList([nn.Parameter(tensor, requires_grad = False) for tensor in parpids])
        self.cs_block_sizes = cs_block_sizes

        self.num_bk_partitions = len(chids)

        # Store pre-compiled indices from `parids` and `parpids` in the following buffer
        self._cached_bk_parids = dict()

        # Optional CUDA ele-backward fast path: per-signature (ebase, pbase, cuda_ok), per-(signature,
        # batch) autotuned choice, and a reused scratch output buffer for corruption-safe autotuning.
        self._cached_bk_ele_cuda = dict()
        self._cached_bk_ele_pre = dict()
        self._cached_bk_ele_choice = dict()
        self._cached_bk_ele_sb = dict()
        self._bk_ele_scratch = None

        # Optional CUDA param-backward fast path: per-partition (nbase, cbase, pbase, fbase, cuda_ok),
        # per-(partition, batch) autotuned choice, and a reused scratch param_flows buffer for
        # corruption-safe autotuning (the kernel is read-accumulate-write).
        self._cached_bk_par_cuda = dict()
        self._cached_bk_par_choice = dict()
        self._cached_bk_par_sparse_choice = dict()
        # Edge-tile trim: per (id(cids), TILE_SIZE_K) -> trimmed contiguous (num_edges, cids, pids, pfids).
        self._cached_bk_par_trim = dict()
        self._bk_par_scratch = None

        # Set once a tuned launch config exceeded the GPU's shared memory (the defaults are used from then
        # on). Read on every pass, so present from the start rather than found missing through
        # `nn.Module.__getattr__`'s AttributeError.
        self._fw_tuning_oom = False
        self._par_tuning_oom = False

        # Optional interception of the two CUDA backward kernels by an external parameterization.
        # `None` on every plain layer, so the fast paths below are unchanged for them. When set (by
        # `ParameterizedSumLayer` for the duration of one backward), the hook is called INSTEAD of the
        # vanilla kernel with the very same operands plus the partition id -- which is what lets a
        # parameterization reuse this class's whole table derivation (partitioning, edge trimming,
        # `parids` reconstruction) rather than reimplement it. A hook that cannot be reached because
        # the CUDA guards do not hold raises rather than falling through to Triton, which would
        # silently compute the UNGATED flows.
        # One pair per regime, because the two regimes hand their kernels different operands: the
        # block-sparse path passes per-tile [neb, K_NUM_TILES] tables, the small-batch path the 1-D
        # per-block ones plus `num_edges`. Separate slots rather than one overloaded hook, so a
        # parameterization that implements only one regime fails loudly in the other.
        self._ext_bw_ele_hook = None
        self._ext_bw_par_hook = None
        self._ext_bw_par_sb_hook = None
        self._ext_bw_par_triton_hook = None

    def to(self, device):
        super(SumLayer, self).to(device)
        self._drop_device_caches()
        return self

    def _drop_device_caches(self) -> None:
        """Forget the tensors derived from the layer's tables (index tables, CUDA operands, scratch buffers), to be
        rebuilt on the tables' device by the next pass: after the tables moved, those would point at the old device.
        What the caches keep of the host only (tuning choices, dense plans) stays."""
        for cache in (self._cached_fw_pcids, self._cached_fw_cuda, self._cached_fw_sb, self._cached_fw_sb_scratch,
                      self._cached_bk_ele_mma, self._cached_bk_ele_mma_scratch,
                      self._cached_bk_parids,
                      self._cached_bk_ele_cuda, self._cached_bk_ele_pre, self._cached_bk_ele_sb, self._cached_bk_par_cuda,
                      self._cached_bk_par_trim, self._cached_param_align8, self._fw_fast,
                      self.__dict__.setdefault("_cached_tile_index", {}),
                      self.__dict__.setdefault("_stream_fusion_plans", {}),
                      self.__dict__.setdefault("_bk_stream_parts", {}), self.__dict__.setdefault("_bk_par_deferred", {}),
                      self.__dict__.setdefault("_bk_fusion_ready_", {})):
            cache.clear()
        LaunchPlans.of(self).clear()
        self._bk_ele_scratch = None
        self._bk_par_scratch = None
        self.__dict__.pop("_element_rows_", None)

    def _cuda_param_loads_aligned(self, params: torch.Tensor, key, pbase: torch.Tensor, row_stride: int) -> bool:
        """Whether the CUDA kernels' 8-parameter loads (`c/param_load.cuh`) are aligned for parameters stored as
        `params` are. At fp32 they are two 16-byte loads of 4 floats -- the layout the kernels always assumed -- and
        this is True without a look. Below fp32 they are ONE 16-byte load of 8 values, so every base offset in `pbase`
        and `row_stride` (the kernel's step between the parameter rows it loads) must be multiples of 8. `compilation`
        packs the nodes' parameter ranges without padding, so a sum node whose parameter count is 4 mod 8 ahead of this
        layer breaks that (MEASURED: CUDA "misaligned address" on bf16 parameters where fp32 ran). Checked once per
        `key` -- a device sync, on the first pass below fp32 -- and kept; during a CUDA graph capture an unchecked key
        takes the Triton kernel instead (uncached)."""
        if params.dtype == torch.float32:
            return True
        ok = self._cached_param_align8.get(key)
        if ok is None:
            if torch.cuda.is_current_stream_capturing():
                return False
            ok = self._cached_param_align8[key] = (row_stride % 8 == 0) and bool((pbase % 8 == 0).all())
        return ok

    @property
    def num_parameters(self):
        return self._layer_pid_range[1] - self._layer_pid_range[0]

    @property
    def num_param_flows(self):
        return self._layer_pfid_range[1] - self._layer_pfid_range[0]

    @property
    def nid_range(self):
        return self._layer_nid_range[0], self._layer_nid_range[1]

    def forward(self, node_mars: torch.Tensor, element_mars: torch.Tensor, params: torch.Tensor,
                propagation_alg: str = "LL", pflow_temperature: float = 1.0, precision: str = "auto",
                partition_runs: Optional[Sequence] = None, compute_children: Optional[Tuple[torch.Tensor, int]] = None,
                op_params: Optional[torch.Tensor] = None, stream_children: Optional[Tuple[torch.Tensor, int]] = None,
                **kwargs) -> None:
        """
        Computes the forward pass of a sum layer.

        Parameters:
        `node_mars`:      [num_nodes, B]
        `element_mars`:   [max_num_els, B]
        `params`:         [num_params, B] or [num_params]
        `partition_runs`: None (every partition), or per forward partition the rows of its tables
                          (`partitioned_nids` / `partitioned_cids` / `partitioned_pids`) to compute -- None for all
                          of them, else ascending disjoint `(start, end)` ranges (none: skipped) --, every other row
                          of `node_mars` left as it is. Each row gets the bits the whole partition's launch gives
                          it: every decision is the whole partition's, only the rows and the grid the runs'. A
                          partition `forward_runs_ok` refuses runs whole.
        `compute_children`: None, or the product layer group below's `(table, first_row)` of every element row's
                          child node rows (`pyjuice.layer.fused_children.element_children`): the children's element
                          values may be stale, and every partition forms them itself from `node_mars` (the fused
                          kernel of the `tlmm` regime; nothing is written to `element_mars`). Only for a layer whose
                          every partition `fuses_children` at this batch; another raises.
        `op_params`:      None, or the circuit's bf16 copy of fp32 parameters shared by several layers
                          (`TensorCircuit._param_operands`), every parameter this layer reads among them: taken by the
                          layer the circuit marked so (`_reads_param_operands`) for its CUDA kernels whose products are
                          bf16 -- the `tlmm` kernels and the small-batch tensor-core one, which round the parameters to
                          bf16 anyway (the same bits, half the bytes), and the stream kernel, which reads bf16
                          parameters only and joins them --; the dense cuBLAS path is then left out, and the fp32
                          kernels read `params`.
        `stream_children`: None, or the product layer group below's `(table, first_row)` (as `compute_children`), whose
                          forward the caller did not run: where `_stream_fusion` gives a plan for the call (a plain one
                          whose settled launch is the stream forward), every partition runs it with the product layer
                          fused into its pre-pass (`tlmm_forward_sum_stream_fused.cu`: the children's values formed
                          from their two child node values, the same bits as the product layer's forward and the
                          stream kernel); else the product layer's values are formed into `element_mars`
                          (`fused_children.form_elements`, the same bits) and the forward runs as without it. (The
                          circuit's passes: `TensorCircuit._stream_fusion_groups`.)
        """
        op = op_params if op_params is not None and self.__dict__.get("_reads_param_operands", False) else None
        # (the call's hints -- its grad mode, the caller's word that no backward follows: what a parameterized layer may
        # keep for a backward or make for this forward alone; a plain sum keeps and makes nothing, and they are no
        # option of its call)
        kwargs.pop("_grad_enabled", None)
        kwargs.pop("_no_backward", None)
        kwargs.pop("_flows_only_backward", None)

        # A plain call -- LL, no tempering, whole partitions, nothing else passed -- whose every partition the full
        # dispatch below sent to a tuned CUDA tlmm kernel launches those kernels straight away (`_fw_fast_launch`, which
        # checks first that the CUDA kernels are still on and each choice is still the tuner's). MEASURED, host time of
        # an HMM-1024 layer at B 64: the dispatch's checks, tables and keys 5.7 of its 10.6 us.
        fast_key = None
        plain = (propagation_alg == "LL" and pflow_temperature == 1.0 and partition_runs is None
                 and compute_children is None and not kwargs and node_mars.is_cuda)
        if plain:
            fast_key = (node_mars.size(1), params.dtype, precision, op is not None)
        if stream_children is not None:
            fused = SumLayer._stream_fusion(self, fast_key, stream_children) if plain else None
            if fused is not None:
                p, batch_size = (params if op is None else op), node_mars.size(1)
                for cbase, (_, (_, c), nids, _, pbase, knt, groups) in fused:
                    cuda_kernels.tlmm_forward_sum_stream_fused(node_mars, cbase, p, nids, pbase, groups, batch_size,
                                                               self.block_size, knt, c)
                return None
            # (no fused forward for this call -- not a plain one, or none planned for its shape: the product layer's
            # values formed here as its forward forms them, and the forward as without it)
            form_elements(element_mars, node_mars, stream_children)
        if plain:
            fast = self._fw_fast.get(fast_key)
            if fast is not None and self._fw_fast_launch(fast, node_mars, element_mars, params if op is None else op):
                return None

        assert not (propagation_alg != "LL" and abs(pflow_temperature - 1.0) > 1e-6), \
            "`pflow_temperature` can only be 1 if `propagation_alg` is not 'LL'."
        if precision not in PRECISIONS:
            raise ValueError(f"`precision` must be one of {PRECISIONS}, got {precision!r}.")
        if "force_use_bf16" in kwargs or "force_use_fp32" in kwargs:      # the shim only when needed: hot path
            _pop_removed_precision_flags(kwargs)

        # (a subclass overriding the dispatch below records nothing: its launches are not this class's to replay)
        record = fast_key is not None and type(self)._forward is SumLayer._forward and \
            type(self)._forward_block_sparse is SumLayer._forward_block_sparse
        self.__dict__["_fw_recording"] = [] if record else None
        try:
            for partition_id in range(self.num_fw_partitions):
                runs = None if partition_runs is None else partition_runs[partition_id]
                if runs is not None and len(runs) == 0:
                    continue
                nids = self.partitioned_nids[partition_id]
                cids = self.partitioned_cids[partition_id]
                pids = self.partitioned_pids[partition_id]

                self._forward(
                    node_mars, element_mars, params, nids, cids, pids,
                    partition_id = partition_id, propagation_alg = propagation_alg,
                    pflow_temperature = pflow_temperature, precision = precision, runs = runs,
                    children = compute_children, **({} if op is None else dict(op_params = op)), **kwargs
                )
            recorded = self.__dict__["_fw_recording"]
            if recorded is not None and len(recorded) == self.num_fw_partitions:
                self._fw_fast[fast_key] = tuple(recorded)
        finally:
            self.__dict__["_fw_recording"] = None

        return None

    def _fw_fast_launch(self, fast: tuple, node_mars: torch.Tensor, element_mars: torch.Tensor,
                        params: torch.Tensor) -> bool:
        """`forward`'s settled launch: every partition's recorded CUDA tlmm kernel, as the full dispatch launches it --
        if the CUDA kernels are still on (`FORWARD_SUM_CUDA`) and every recorded choice is still what the tuner holds
        for its key (a cleared or retuned cache: no); else nothing launched and False, the call then taking the full
        dispatch, which records the entry anew. (What is tuned is shaped by which arms are available, the pre-pass
        copy's
        among them: a choice the tuner holds runs, here as there.)"""
        if not FORWARD_SUM_CUDA:
            return False
        for key, choice, *_ in fast:
            if autotune.cached(key) != choice:
                return False
        batch_size = node_mars.size(1)
        for _, choice, nids, ebase, pbase, k_num_tiles, tiles in fast:
            if choice[0] == "cuda_prepass":
                cuda_kernels.tlmm_forward_sum_prepass(node_mars, element_mars, params, nids, tiles[0], tiles[1], pbase,
                                                      batch_size, self.block_size, k_num_tiles, choice[1], tiles[2])
            elif choice[0] == "cuda_stream":
                cuda_kernels.tlmm_forward_sum_stream(node_mars, element_mars, params, nids, ebase, pbase, tiles,
                                                     batch_size, self.block_size, k_num_tiles, choice[1])
            else:
                kernel = (cuda_kernels.tlmm_forward_sum if choice[0] == "cuda" else
                          cuda_kernels.tlmm_forward_sum_pipelined)
                kernel(node_mars, element_mars, params, nids, ebase, pbase, batch_size, self.block_size, k_num_tiles,
                       choice[1])
        return True

    def _stream_fusion(self, fast_key: tuple, children: Tuple[torch.Tensor, int]) -> Optional[tuple]:
        """The fused stream forward of this layer for a plain call of ``fast_key`` (`forward`'s) over the product layer
        group below (``children``: its `(table, first_row)`, `pyjuice.layer.fused_children`), per partition
        ``(cbase, record)`` -- or None where it does not apply (yet). It applies where the call's settled launch
        (`_fw_fast`) runs the stream forward in every partition; the products have two children each; and every pre-pass
        chunk of 32 element rows is either dummy rows (before the group's first row: -inf) or rows whose two children
        are runs of 32 consecutive node rows -- ``cbase`` int32 [rows, knt, 2, 2] their first rows, -1 a dummy chunk.
        Made once (one sync a partition) and kept with the table it was made from (another table -- a moved circuit's --
        makes it anew), at the configs the settled launch held then: a pass that left the product layer's forward to it
        has nothing to fall back to (a later retune of the plain forward's choice changes nothing here)."""
        table, first_row = children
        plans = self.__dict__.setdefault("_stream_fusion_plans", {})
        hit = plans.get(fast_key)
        if hit is not None and hit[0] is table:
            return hit[1]
        fast = self._fw_fast.get(fast_key)
        if (fast is None or not FORWARD_SUM_CUDA or table.size(1) != 2 or
                any(choice[0] != "cuda_stream" for _, choice, *_ in fast) or
                not cuda_kernels.stream_fused_is_available()):
            return None
        out = []
        for record in fast:
            cbase = self._stream_fusion_cbase(record[3], table, first_row)
            if cbase is None:
                plans[fast_key] = (table, None)               # (the structure's: no fused forward for this table)
                return None
            out.append((cbase, record))
        plans[fast_key] = (table, tuple(out))
        return plans[fast_key][1]

    def stream_fusion_accepts(self, extra: frozenset, gated: bool) -> bool:
        """Whether this layer's passes handed the product layer group below (`stream_children`: that group's own passes
        not run; `TensorCircuit._stream_fusion_groups`, `_stream_fusion_bk_groups`) honor a call's options beyond the
        plain regime's -- `extra` their names, `gated` whether the call gives external tensors. The plain layer's stream
        kernels honor none: for any such option the circuit keeps the product layer's passes."""
        return not extra

    def _stream_fusion_bk(self, batch_size: int, dtype: torch.dtype, op: bool, param_flows: bool,
                          width: int = 2) -> bool:
        """Whether a backward of this layer at ``batch_size`` (its parameters' ``dtype``, given the bf16 copy or not:
        ``op``; with parameter flows or not) can take `stream_children` of products of ``width`` children: products of
        two (the fused merge's), every backward partition's element flows settled on the whole-partition stream kernel
        (recorded by the full dispatch: `_bk_stream_parts`), and with parameter flows every forward partition's deferred
        (`_bk_par_deferred`), the fused modules available."""
        if width != 2:
            return False
        parts = self.__dict__.get("_bk_stream_parts", {}).get((batch_size, dtype, op))
        if not parts or not all(parts.get(pid) for pid in range(self.num_bk_partitions)):
            return False
        if param_flows:
            deferred = self.__dict__.get("_bk_par_deferred", {})
            if not all(deferred.get((batch_size, pid)) for pid in range(self.num_fw_partitions)):
                return False
            if cuda_kernels.get_par_deferred_fused_module() is None:
                return False
        return True

    @staticmethod
    def _stream_fusion_cbase(ebase: torch.Tensor, table: torch.Tensor, first_row: int) -> Optional[torch.Tensor]:
        """`_stream_fusion`'s ``cbase`` for a partition's edge tiles (``ebase`` [rows, knt], a tile's first element row),
        or None where a chunk of 32 element rows is neither all dummy rows nor rows of two runs of consecutive children."""
        e0 = ebase.to(torch.int64)[:, :, None] + torch.tensor([0, 32], device = ebase.device)       # [rows, knt, 2]
        rel = e0 - first_row
        dummy = e0 + 31 < first_row
        inside = (rel >= 0) & (rel + 31 < table.size(0))
        if not bool((dummy | inside).all()):
            return None
        rows = rel.clamp(min = 0)[..., None] + torch.arange(32, device = ebase.device)               # [rows, knt, 2, 32]
        rows = torch.where(dummy[..., None], 0, rows)
        ch = table.to(torch.int64)[rows]                                                              # [.., 32, 2]
        runs = ch == ch[..., :1, :] + torch.arange(32, device = ebase.device)[:, None]
        if not bool((runs.all(-1).all(-1) | dummy).all()):
            return None
        return torch.where(dummy[..., None], -1, ch[..., 0, :]).to(torch.int32).contiguous()        # [rows, knt, 2, 2]

    def _tile_index(self, kind: str, signature, ebase: torch.Tensor):
        """A pre-pass kernel's ``(tiles, tix, shared)`` of ``ebase`` (`cuda_kernels.tile_index`), built once per
        (``kind``, ``signature``) -- one device sync, at the first call."""
        cache = self.__dict__.setdefault("_cached_tile_index", {})
        key = (kind, signature)
        tiles = cache.get(key)
        if tiles is None:
            tiles = cache[key] = cuda_kernels.tile_index(ebase)
        return tiles

    def _sb_mma_grouped(self, signature, ebase: torch.Tensor, pbase: torch.Tensor, kind: str = "fwg") -> int:
        """How many consecutive node (or element) blocks a tensor-core small-batch tile may span: `row_groups`' grouping
        of ``ebase`` (an edge tile's first row per tile), capped where the blocks' parameter offsets would not fit the
        kernel's int deltas (``pbase``: a block's first parameter). Built once per (``kind``, ``signature``)."""
        cache = self.__dict__.setdefault("_cached_tile_index", {})
        key = ("sbmma", kind, signature)
        g = cache.get(key)
        if g is None:
            g = self._row_groups(signature, ebase, kind)[2] if ebase.size(0) > 1 else 1
            while g > 1:
                d = pbase.reshape(-1)[:pbase.size(0) // g * g].view(-1, g, *pbase.shape[1:])
                if int((d - d[:, :1]).abs().max()) < (1 << 31) - (1 << 24):
                    break
                g //= 2
            cache[key] = g
        return g

    def _row_groups(self, signature, ebase: torch.Tensor, kind: str = "fwg"):
        """A stream kernel's ``(ugrp, grep, grouped)`` of ``ebase`` (`cuda_kernels.row_groups`: blocks of equal rows
        share its pre-pass), built once per (``kind``, ``signature``) -- one device sync, at the first call."""
        cache = self.__dict__.setdefault("_cached_tile_index", {})
        key = (kind, signature)
        groups = cache.get(key)
        if groups is None:
            groups = cache[key] = cuda_kernels.row_groups(ebase)
        return groups

    def _fw_block_sparse_tiles(self, num_edges: int, batch_size: int, propagation_alg_id: int,
                               pflow_tempered_enabled: bool):
        """The block-sparse forward's tile heuristic, ``(TILE_SIZE_K, TILE_SIZE_M, BLOCK_B)`` for a partition of
        ``num_edges`` at ``batch_size`` -- shared by `_forward_block_sparse` and `fuses_children`, memoized per
        shape (`_fw_tuning_oom`, which it reads, only ever turns on, so its entries are dropped then)."""
        key = (num_edges, batch_size, propagation_alg_id, pflow_tempered_enabled)
        cache = self.__dict__.setdefault("_fw_tiles_memo", {})
        tiles = cache.get(key)
        if tiles is not None:
            return tiles
        tiles = self._fw_block_sparse_tiles_compute(num_edges, batch_size, propagation_alg_id, pflow_tempered_enabled)
        cache[key] = tiles
        return tiles

    def _fw_block_sparse_tiles_compute(self, num_edges: int, batch_size: int, propagation_alg_id: int,
                                       pflow_tempered_enabled: bool):
        BATCH_SIZE_NP2 = host_next_power_of_2(batch_size)
        if batch_size < 16 and self.block_size >= _SMALL_BATCH_MIN_BLOCK_SIZE:
            # Small-batch path (the `else` below is the unchanged >=16 heuristic). That heuristic
            # ties TILE_SIZE_K to BATCH_SIZE_NP2, which collapses to 1-2 huge node-tiles at tiny
            # batch -> ~1 SM busy and a >10x slowdown. Instead keep a normal edge tile and split the
            # node dimension into many small tiles (high SM occupancy); the batch is a short, masked
            # inner dim (BLOCK_B = BATCH_SIZE_NP2 < 16 -> no tensor-core dot, full fp32).
            TILE_SIZE_K = min(64, num_edges)
            while num_edges % TILE_SIZE_K != 0:
                TILE_SIZE_K //= 2
            TILE_SIZE_M = min(_SMALL_BATCH_FW_TILE_M, self.block_size)
            BLOCK_B = BATCH_SIZE_NP2
        else:
            base_size = min(self.block_size, num_edges, BATCH_SIZE_NP2, 128)
            if base_size >= 64:
                TILE_SIZE_K = min(2048 // 32, num_edges)
            else:
                remainder = 2048 // (base_size ** 2)
                TILE_SIZE_K = min(2048 // remainder, base_size * remainder, num_edges)
            # Larger TILE_SIZE_M / BLOCK_B (bit-exact) amortize the per-m-tile recomputation of
            # `emars_max` / `exp` / the `emars` load and the per-batch-tile `epars` load. Gated to the
            # LL (non-tempered) regime that was validated bit-exact; auto-disabled on a prior OOM.
            _fw_tile_cap = 4096 if (FORWARD_SUM_TUNED and not getattr(self, "_fw_tuning_oom", False)
                                    and propagation_alg_id == 0 and not pflow_tempered_enabled) else 2048
            TILE_SIZE_M = min(_fw_tile_cap // TILE_SIZE_K, self.block_size)
            BLOCK_B = min(_fw_tile_cap // TILE_SIZE_K, BATCH_SIZE_NP2)
        return TILE_SIZE_K, TILE_SIZE_M, BLOCK_B

    def fuses_children(self, batch_size: int, propagation_alg: str = "LL", pflow_temperature: float = 1.0,
                       params_dim: int = 1, is_cuda: bool = True) -> List[bool]:
        """Per forward partition, whether `forward(compute_children = table)` forms the children's element values
        itself: the block-sparse mode in the `tlmm` regime (tiles of at least 16: a tensor-core dot), LL propagation
        without tempering, off the dense cuBLAS path -- the fused kernel's regime, and the one every circuit of size
        runs. Elsewhere the caller computes the children (the product layers' forward) as always."""
        if propagation_alg != "LL" or abs(pflow_temperature - 1.0) > 1e-6 or params_dim != 1:
            return [False] * self.num_fw_partitions
        out = []
        for partition_id in range(self.num_fw_partitions):
            cids = self.partitioned_cids[partition_id]
            num_edges = cids.size(1)
            block_sparse = (self.block_size >= 16 and num_edges >= 16 and batch_size >= 16) or \
                           (self.block_size >= _SMALL_BATCH_MIN_BLOCK_SIZE and num_edges >= 16)
            if not block_sparse:
                out.append(False)
                continue
            if is_cuda and self.block_size >= _DENSE_MIN_BLOCK_SIZE and batch_size >= 16:
                dense = self._dense_blocks(partition_id, self.partitioned_nids[partition_id], cids,
                                           self.partitioned_pids[partition_id])
                if dense is not None and dense[1] * batch_size >= _DENSE_MIN_WORK:
                    out.append(False)
                    continue
            tk, tm, bb = self._fw_block_sparse_tiles(num_edges, batch_size, 0, False)
            out.append(tm >= 16 and tk >= 16 and bb >= 16)
        return out

    def _bk_ele_tiles(self, num_edges: int, cs_block_size: int, batch_size: int, propagation_alg_id: int = 0,
                      eflow_temperature: float = 1.0):
        """The block-sparse element-flow backward's tile heuristic, ``(TILE_SIZE_K, TILE_SIZE_M, BLOCK_B)`` for a
        partition of ``num_edges`` (parents x block size) and child blocks of ``cs_block_size`` at ``batch_size``,
        the node tile doubled where `BACKWARD_ELE_FLOW_TUNED` does -- shared by `_backward_block_sparse_ele_flows`
        and `fuses_children_backward`, memoized per shape."""
        key = (num_edges, cs_block_size, batch_size, propagation_alg_id, eflow_temperature)
        cache = self.__dict__.setdefault("_bk_tiles_memo", {})
        tiles = cache.get(key)
        if tiles is not None:
            return tiles
        tiles = self._bk_ele_tiles_compute(num_edges, cs_block_size, batch_size, propagation_alg_id, eflow_temperature)
        cache[key] = tiles
        return tiles

    def _bk_ele_tiles_compute(self, num_edges: int, cs_block_size: int, batch_size: int, propagation_alg_id: int,
                              eflow_temperature: float):
        BATCH_SIZE_NP2 = host_next_power_of_2(batch_size)
        if batch_size < 16 and self.block_size >= _SMALL_BATCH_MIN_BLOCK_SIZE:
            # Small-batch path (mirrors the forward; the `else` is the unchanged >=16 heuristic). Keep
            # a normal edge tile and split the child-node dimension into many small tiles for high SM
            # occupancy; the batch is a short masked inner dim (no tensor-core dot).
            TILE_SIZE_K = min(64, num_edges)
            while num_edges % TILE_SIZE_K != 0:
                TILE_SIZE_K //= 2
            TILE_SIZE_M = min(_SMALL_BATCH_ELE_TILE_M, cs_block_size)
            BLOCK_B = BATCH_SIZE_NP2
        else:
            TILE_SIZE_K, TILE_SIZE_M, BLOCK_B = self._ele_tile_family(num_edges, cs_block_size, BATCH_SIZE_NP2)
        # Bit-exact tuning: a larger TILE_SIZE_M (element-output tiling only -> identical results)
        # improves throughput in the LL block-sparse-dot regime. See BACKWARD_ELE_FLOW_TUNED.
        if BACKWARD_ELE_FLOW_TUNED and propagation_alg_id == 0 and abs(eflow_temperature - 1.0) < 1e-6 \
                and TILE_SIZE_M >= 16 and TILE_SIZE_K >= 16 and BLOCK_B >= 16 and 2 * TILE_SIZE_M <= cs_block_size:
            TILE_SIZE_M = 2 * TILE_SIZE_M
        return TILE_SIZE_K, TILE_SIZE_M, BLOCK_B

    def fuses_children_backward(self, batch_size: int, propagation_alg: str = "LL", temper_eflow: bool = False,
                                params_dim: int = 1) -> List[bool]:
        """Per backward partition, whether `backward(compute_children = table)` forms its child elements' values
        itself: the block-sparse mode with the plain element-flow kernel (tiles of at least 8), LL propagation
        without tempering, no external parameterization (whose backward owns the element flows)."""
        if propagation_alg != "LL" or temper_eflow or params_dim != 1 \
                or getattr(self, "parameterization", None) is not None:    # an external-parameter layer
            return [False] * self.num_bk_partitions
        out = []
        for partition_id in range(self.num_bk_partitions):
            num_edges = self.partitioned_parids[partition_id].size(1) * self.block_size
            cs_block_size = self.cs_block_sizes[partition_id]
            block_sparse = (self.block_size >= 16 and num_edges >= 16 and batch_size >= 16) or \
                           (self.block_size >= _SMALL_BATCH_MIN_BLOCK_SIZE and num_edges >= 16)
            if not block_sparse:
                out.append(False)
                continue
            tk, tm, bb = self._bk_ele_tiles(num_edges, cs_block_size, batch_size)
            out.append(tm >= 8 and tk >= 8 and bb >= 8)
        return out

    def forward_runs_ok(self, batch_size: int, propagation_alg: str = "LL", pflow_temperature: float = 1.0,
                        is_cuda: bool = True) -> List[bool]:
        """Per forward partition, whether its forward computes some of its rows only (`partition_runs`) at
        ``batch_size``: all but those the dense cuBLAS path takes as one batched product (`_forward_dense`), whose
        batch of node blocks a subset would change -- and with it the product's bits."""
        dense = (propagation_alg == "LL" and abs(pflow_temperature - 1.0) < 1e-6 and is_cuda
                 and self.block_size >= _DENSE_MIN_BLOCK_SIZE and batch_size >= 16)
        ok = []
        for partition_id in range(self.num_fw_partitions):
            plan = self._dense_blocks(partition_id, self.partitioned_nids[partition_id],
                                      self.partitioned_cids[partition_id],
                                      self.partitioned_pids[partition_id]) if dense else None
            ok.append(not (plan is not None and plan[1] * batch_size >= _DENSE_MIN_WORK and plan[3] > 1))
        return ok

    def _bk_copy(self) -> Optional[torch.Tensor]:
        """The circuit's bf16 copy of shared fp32 parameters where this backward call gave it to the layer (`backward`'s
        `op_params`, set on the layer per call), else None: what the element kernels whose products are bf16 read (the
        stream kernels), every other kernel reading `params`. The full path and a launch plan's launchers both read it
        here: a launcher is replayed with `params`."""
        return self.__dict__.get("_bk_op_params")

    def backward(self, node_flows: torch.Tensor, element_flows: torch.Tensor,
                 node_mars: torch.Tensor, element_mars: torch.Tensor,
                 params: torch.Tensor, param_flows: Optional[torch.Tensor] = None,
                 allow_modify_flows: bool = False, propagation_alg: str = "LL", 
                 logspace_flows: bool = False, negate_pflows: bool = False, 
                 accumulate_ch_flows: bool = False, allow_neg_flows: bool = False,
                 precision: str = "auto", pflow_temperature: float = 1.0, 
                 temper_eflow: bool = False, partition_runs: Optional[Sequence] = None,
                 compute_children: Optional[Tuple[torch.Tensor, int]] = None,
                 op_params: Optional[torch.Tensor] = None, stream_children: Optional[Tuple[torch.Tensor, int]] = None,
                 param_flows_mask: Optional[torch.Tensor] = None, **kwargs) -> None:
        """
        Computes the forward pass of a sum layer:
        ```
        element_flows[chids] = (node_flows[parids] * params[parpids] * \
            (element_mars[chids].unsqueeze(1) - node_mars[parids]).exp()).sum(dim = 1)
        ```
        Optionally, cumulate parameter flows:
        ```
        param_flows[seq_parpids] += (node_flows[parids] * params[parpids] * \
            (element_mars[chids].unsqueeze(1) - node_mars[parids]).exp()).sum(dim = 2)[seq_ids0, seq_ids1]
        ```

        Parameters:
        `node_flows`:     [num_nodes, B]
        `element_flows`:  [max_num_els, B]
        `node_mars`:      [num_nodes, B]
        `element_mars`:   [max_num_els, B]
        `params`:         [num_params, B] or [num_params]
        `partition_runs`: None, or per backward partition the rows of its tables (`partitioned_chids` /
                          `partitioned_parids` / `partitioned_parpids`) whose element flows to compute, as in
                          `forward` -- element flows only: without parameter flows or `allow_modify_flows`
        `compute_children`: None, or the product layer group below's `(table, first_row)` of every element row's
                          child node rows (`pyjuice.layer.fused_children.element_children`): the children's element
                          values may be stale, and the element-flow kernel forms them itself from `node_mars` (the
                          fused kernel of the `tlmm` regime). Element flows only, for a layer whose every partition
                          `fuses_children_backward` at this batch; another raises.
        `op_params`:      None, or the circuit's bf16 copy of fp32 parameters shared by several layers
                          (`TensorCircuit._param_operands`), as in `forward`: for a layer marked to take it, the
                          element kernels whose products are bf16 read it -- the stream kernel, bf16 parameters only,
                          offered with it --, every other kernel `params`, as without it (the fp16 and fp32 element
                          kernels, the parameter flows). Set on the layer per call (`_bk_copy`), where a plan's
                          launcher reads it as the full path does.
        `stream_children`: None, or the product layer group below's `(table, first_row)` (as `compute_children`): every
                          partition's element flows by the stream kernel with the product layer fused into its merge
                          (`ele_backward_sum_stream_fused.cu`: each element's value formed from its two children, its
                          flow written as both children's node flows) and its parameter flows deferred with the
                          product fused into the capture (`par_deferred_fp16_fused.cu`) -- the same bits as the product
                          layer's forward before this backward and its backward after it, which the caller leaves out:
                          only for children of one parent each, log-space flows -inf before (the circuit's backward,
                          `TensorCircuit._stream_fusion_bk_groups`), where `_stream_fusion_bk` holds (a call whose
                          parameter-flow deferral declines forms the element values itself for the per-step kernels).
                          Set on the layer per call (`_bk_stream_children`), read by the launchers as `_bk_copy` is.
        `param_flows_mask`: None, or `[B]` bool, the samples whose flows the parameter flows take: the others' node
                          flows are zero for the parameter-flow kernels, the layer's rows restored after them. An eager
                          call (no launch plan, no deferral).
        """
        # The copy this call's element flows may read (`_bk_copy`): set before the plan lookup, as
        # `_defer_param_flows` below, since a plan's element launchers read it too
        op = op_params if op_params is not None and self.__dict__.get("_reads_param_operands", False) else None
        self.__dict__["_bk_op_params"] = op
        fallback = None
        if stream_children is not None and not self._bk_fusion_ready(node_flows.size(1), params.dtype, op is not None,
                                                                      param_flows is not None,
                                                                      stream_children[0].size(1)):
            # (this call's partitions not all settled on the fused kernels -- another shape than the decision's: the
            # product layer's values formed for the kernels that read them, the backward as without the tables, and its
            # element flows written as the children's node flows after: the bits of the product layer's passes)
            form_elements(element_mars, node_mars, stream_children)
            fallback, stream_children = stream_children, None
        self.__dict__["_bk_stream_children"] = stream_children

        # A launch plan (`pyjuice.utils.launch_plans`): what an earlier call with this signature launched, its decisions
        # made once. The standard regime only -- LL, no tempering, whole partitions, flows not modified in place --,
        # where the decisions below read nothing but what the key holds (`kwargs` by name: their values are read by
        # the tempered kernels alone). A converted site adds one launcher per partition and kind of flow; any other
        # leaves the count short, and the call is not planned -- nor the recording around it, if one is open (a gated
        # layer's, `ParameterizedSumLayer.backward`, whose own sites this call's converted ones reach): so does a
        # call in another regime, which records nothing.
        #
        # `defer_param_flows` (the circuit's backward sets it when no layer callback sees the flows between layers): a
        # tied partition may leave its parameter flows to the end of the pass (`deferred_par`). Read per call by the
        # parameter-flow site and a plan's launcher alike -- so before the lookup --, past `nn.Module.__setattr__`.
        masked = param_flows is not None and param_flows_mask is not None
        self.__dict__["_defer_param_flows"] = bool(kwargs.get("defer_param_flows", False)) and not masked
        pkey = None
        if (partition_runs is None and compute_children is None and not allow_modify_flows and propagation_alg == "LL"
                and pflow_temperature == 1.0 and not temper_eflow and not masked):
            pkey = ("backward", node_flows.size(1), node_flows.device, node_flows.dtype, params.dtype,
                    None if param_flows is None else param_flows.dtype, logspace_flows, negate_pflows,
                    accumulate_ch_flows, allow_neg_flows, precision, self._ext_bw_ele_hook is not None,
                    self._ext_bw_par_hook is not None, self._ext_bw_par_sb_hook is not None,
                    self._ext_bw_par_triton_hook is not None, tuple(sorted(kwargs)),
                    # the pass's first-writer stores (`_plan_param_flow_stores`): a launcher bakes its partition's
                    # decision, so the key holds every partition's
                    self.__dict__.get("_pf_store_key") if kwargs.get("pf_store_first", False) else None,
                    op is not None, stream_children is not None)
            plan = LaunchPlans.of(self).lookup(pkey)
            if plan is not None:
                for launch in plan:
                    launch(node_flows, element_flows, node_mars, element_mars, params, param_flows)
                if fallback is not None:
                    scatter_flows(node_flows, element_flows, fallback, self._element_rows())
                return None
        elif LaunchPlans.nested():
            LaunchPlans.fail()

        if compute_children is not None and (param_flows is not None or allow_modify_flows):
            raise ValueError("`compute_children` serves a backward of element flows only.")
        if stream_children is not None and (pkey is None or not logspace_flows or accumulate_ch_flows or allow_neg_flows):
            raise ValueError("`stream_children` takes a plain call with log-space flows (LL, no tempering, whole "
                             "partitions, flows neither modified, accumulated nor negative).")

        if partition_runs is not None and (param_flows is not None or allow_modify_flows):
            raise ValueError("`partition_runs` restricts a backward's element flows: it takes neither "
                             "`param_flows` nor `allow_modify_flows`, which read whole partitions.")
        assert not (allow_modify_flows and logspace_flows), \
            "`allow_modify_flows` should be set to `False` when using `logspace_flows`."
        assert not (accumulate_ch_flows and logspace_flows), \
            "`accumulate_ch_flows` should be set to `False` when using `logspace_flows`."
        assert not (accumulate_ch_flows and allow_modify_flows), \
            "`accumulate_ch_flows` should be set to `False` when `allow_modify_flows=True`."
        assert not (allow_neg_flows and logspace_flows), \
            "`allow_neg_flows` should be set to `False` when using `logspace_flows`."
        assert not (allow_neg_flows and allow_modify_flows), \
            "`allow_neg_flows` should be set to `False` when `allow_modify_flows=True`."
        assert not (propagation_alg != "LL" and abs(pflow_temperature - 1.0) > 1e-6), \
            "`pflow_temperature` can only be 1 if `propagation_alg` is not 'LL'."
        assert logspace_flows or abs(pflow_temperature - 1.0) < 1e-6, \
            "`pflow_temperature` can only be enabled when `logspace_flows = True`."
        if precision not in PRECISIONS:
            raise ValueError(f"`precision` must be one of {PRECISIONS}, got {precision!r}.")
        if "force_use_bf16" in kwargs or "force_use_fp32" in kwargs:      # the shim only when needed: hot path
            _pop_removed_precision_flags(kwargs)
        force_use_fp32 = precision == "fp32"            # fp32-level flows: tf32x3 dots, no TF32 / fp16 CUDA kernels

        ## Pre-compute `nflows.log() - nmars` if needed ##
        if allow_modify_flows:
            for partition_id in range(self.num_fw_partitions):
                nids = self.partitioned_nids[partition_id]

                self._bk_triton_modify_flow(
                    node_flows, node_mars, nids,
                    propagation_alg = propagation_alg, **kwargs
                )
        
        with (LaunchPlans.record() if pkey is not None else contextlib.nullcontext()) as rec:
            ## Compute flows w.r.t. elements (i.e., product nodes) ##
            for partition_id in range(self.num_bk_partitions):
                runs = None if partition_runs is None else partition_runs[partition_id]
                if runs is not None and len(runs) == 0:
                    continue
                chids = self.partitioned_chids[partition_id]
                parids = self.partitioned_parids[partition_id]
                parpids = self.partitioned_parpids[partition_id]
                cs_block_size = self.cs_block_sizes[partition_id]

                self._backward(
                    node_flows, element_flows, params, node_mars,
                    element_mars, param_flows,
                    chids = chids, parids = parids, parpids = parpids,
                    cs_block_size = cs_block_size,
                    partition_id = partition_id,
                    allow_modify_flows = allow_modify_flows,
                    propagation_alg = propagation_alg,
                    logspace_flows = logspace_flows,
                    negate_pflows = negate_pflows, 
                    accumulate_ch_flows = accumulate_ch_flows,
                    allow_neg_flows = allow_neg_flows,
                    force_use_fp32 = force_use_fp32,
                    pflow_temperature = pflow_temperature,
                    temper_eflow = temper_eflow,
                    runs = runs,
                    children = compute_children,
                    **kwargs
                )

            ## Compute flows w.r.t. sum parameters ##
            if param_flows is not None:
                if masked:                                 # (the other samples' flows zero for the kernels below)
                    sid, eid = self._layer_nid_range
                    kept = node_flows[sid:eid].clone()
                    node_flows[sid:eid].masked_fill_(~param_flows_mask[None, :],
                                                     -float("inf") if logspace_flows or allow_modify_flows else 0.0)
                for partition_id in range(self.num_fw_partitions):
                    nids = self.partitioned_nids[partition_id]
                    cids = self.partitioned_cids[partition_id]
                    pids = self.partitioned_pids[partition_id]
                    pfids = self.partitioned_pfids[partition_id]

                    self._backward(
                        node_flows, element_flows, params, node_mars, 
                        element_mars, param_flows, nids = nids, 
                        cids = cids, pids = pids, pfids = pfids, 
                        partition_id = partition_id,
                        allow_modify_flows = allow_modify_flows,
                        propagation_alg = propagation_alg,
                        logspace_flows = logspace_flows,
                        negate_pflows = negate_pflows, 
                        allow_neg_flows = allow_neg_flows, 
                        force_use_fp32 = force_use_fp32,
                        pflow_temperature = pflow_temperature,
                        temper_eflow = temper_eflow,
                        **kwargs
                    )
                if masked:
                    node_flows[sid:eid] = kept

        if pkey is not None:
            LaunchPlans.of(self).store(pkey, rec, self.num_bk_partitions + (self.num_fw_partitions
                                                                            if param_flows is not None else 0))
        if fallback is not None:
            scatter_flows(node_flows, element_flows, fallback, self._element_rows())
        return None

    def _element_rows(self) -> torch.Tensor:
        """Every element row this layer's backward computes the flows of (its backward partitions' child blocks, int64),
        made once: what `scatter_flows` writes to the children where a call handed the product group below did not
        take the fused kernels."""
        rows = self.__dict__.get("_element_rows_")
        if rows is None:
            rows = self.__dict__["_element_rows_"] = torch.cat([
                (chids.long()[:, None] + torch.arange(cbs, device = chids.device)[None, :]).reshape(-1)
                for chids, cbs in zip(self.partitioned_chids, self.cs_block_sizes)])
        return rows

    def _bk_fusion_ready(self, batch_size: int, dtype: torch.dtype, op: bool, param_flows: bool,
                         width: int = 2) -> bool:
        """`_stream_fusion_bk` for a call, kept until the records it reads change (one lookup a call)."""
        memo = self.__dict__.setdefault("_bk_fusion_ready_", {})
        key = (batch_size, dtype, op, param_flows, width)
        hit = memo.get(key)
        if hit is None:
            hit = memo[key] = self._stream_fusion_bk(batch_size, dtype, op, param_flows, width)
        return hit

    def is_sum(self):
        return True

    def __repr__(self):
        return (f"SumLayer(nid_range=({self._layer_nid_range[0]}, {self._layer_nid_range[1]}), "
                f"num_nodes={self.num_nodes}, num_edges={self.num_edges})")

    def _forward(self, node_mars: torch.Tensor, element_mars: torch.Tensor,
                 params: torch.Tensor, nids: torch.Tensor, cids: torch.Tensor,
                 pids: torch.Tensor,
                 partition_id: int = -1, mode: Optional[str] = None,
                 propagation_alg: str = "LL", pflow_temperature: float = 1.0, precision: str = "auto",
                 runs: Optional[Sequence] = None, children: Optional[torch.Tensor] = None,
                 op_params: Optional[torch.Tensor] = None, **kwargs) -> None:
        """
        Forward pass of sum layers.

        Parameters:
        `node_mars`:    [N, B]
        `element_mars`: [M, B]
        `params`:       [E]
        `nids`:         [ng]
        `cids`:         [ng, c]
        `pids`:         [ng, c]
        `runs`:         the rows of the tables to compute (`(start, end)`), or None for all (see `forward`)
        `op_params`:    the block-sparse mode's CUDA kernels' bf16 parameters, or None (see `forward`)
        """

        num_edges = cids.size(1)
        batch_size = node_mars.size(1)

        if mode is not None:
            assert mode in self.STR2MODE
            mode = self.STR2MODE[mode]

        elif params.dim() == 1 and self.block_size >= 16 and num_edges >= 16 and batch_size >= 16:
            # In this case, we should definitely use the block-sparse implementation
            mode = self.BLOCK_SPARSE
        elif params.dim() == 1 and self.block_size >= _SMALL_BATCH_MIN_BLOCK_SIZE and num_edges >= 16:
            # Small batch (< 16): the sparse kernel leaves the large node dimension un-tiled (one
            # program per node block -> ~1 SM busy, >10x slowdown). For block_size >= 32 the
            # block-sparse small-batch tiling is far faster; block_size == 16 falls through to the
            # sparse kernel below (its lower launch/tiling overhead wins there -- measured crossover
            # is 32, see `_SMALL_BATCH_MIN_BLOCK_SIZE`).
            mode = self.BLOCK_SPARSE
        elif self.block_size == 1 or num_edges < 4:
            # In this case, we should definitely use the sparse implementation
            mode = self.SPARSE
        elif self.block_size * batch_size < 32 or batch_size < 4:
            # Advantage of block-sparse processing is diminishing
            mode = self.SPARSE
        else:
            mode = self.BLOCK_SPARSE

        if children is not None and mode != self.BLOCK_SPARSE:
            raise ValueError("`compute_children` takes the block-sparse `tlmm` regime (see `fuses_children`).")

        if mode == self.BLOCK_SPARSE:
            self._forward_block_sparse(
                node_mars, element_mars, params, nids, cids, pids,
                partition_id = partition_id, propagation_alg = propagation_alg,
                pflow_temperature = pflow_temperature, precision = precision, runs = runs, children = children,
                **({} if op_params is None else dict(op_params = op_params)), **kwargs
            )

        elif mode == self.SPARSE:
            self._forward_sparse(
                node_mars, element_mars, params, nids, cids, pids,
                partition_id = partition_id, propagation_alg = propagation_alg, 
                pflow_temperature = pflow_temperature, runs = runs, **kwargs
            )

        elif mode == self.PYTORCH:
            assert abs(pflow_temperature - 1.0) < 1e-6, \
                "`pflow_temperature != 1.0` not supported by the PyTorch backend."
            if runs is not None:
                raise NotImplementedError("The PyTorch forward computes whole partitions only.")

            self._forward_pytorch(
                node_mars, element_mars, params, nids, cids, pids,
                propagation_alg = propagation_alg, **kwargs
            )
        
        else:
            raise ValueError(f"Unexpected mode `{mode}`.")

    def _forward_block_sparse(self, node_mars: torch.Tensor, element_mars: torch.Tensor,
                              params: torch.Tensor, nids: torch.Tensor, cids: torch.Tensor,
                              pids: torch.Tensor,
                              partition_id: int = -1, propagation_alg: str = "LL", 
                              pflow_temperature: float = 1.0, precision: str = "auto",
                              runs: Optional[Sequence] = None, children: Optional[torch.Tensor] = None,
                              op_params: Optional[torch.Tensor] = None, **kwargs) -> None:
        """
        Forward pass of sum layers with the block-sparse processing kernel.

        Parameters:
        `node_mars`:    [N, B]
        `element_mars`: [M, B]
        `params`:       [E]
        `nids`:         [ng]
        `cids`:         [ng, c]
        `pids`:         [ng, c]
        `runs`:         the rows to compute (`(start, end)`), or None for all. Everything is decided for the whole
                        partition -- the kernel, its tables, the tuned choices -- and the launches cover the runs'
                        rows only: the Triton kernels by their tile offset (`pid_m_offset`) into the whole tables,
                        the CUDA ones on views of them. A launch of some rows never tunes (it would time the whole
                        partition in place): a choice not made yet -- by a whole launch -- takes the default.
        `op_params`:    None, or a bf16 copy of the fp32 `params` (see `forward`), read by the CUDA kernels whose
                        products are bf16: the `tlmm` kernels (the stream kernel, bf16 parameters only, offered with
                        it) and the small-batch tensor-core one -- never the dense cuBLAS path; the Triton kernels and
                        the small-batch fp32 ones read `params`.
        """

        assert params.dim() == 1, "Expecting a 1D `params`."
        p_cuda = params if op_params is None else op_params             # what the bf16-product CUDA kernels read

        num_nblocks = nids.size(0)
        layer_n_nodes = num_nblocks * self.block_size
        num_edges = cids.size(1)
        batch_size = node_mars.size(1)
        BATCH_SIZE_NP2 = host_next_power_of_2(batch_size)

        # Propagation algorithm
        propagation_alg_id = self.propagation_alg_mapping[propagation_alg]
        propagation_alg_kwargs = self._get_propagation_alg_kwargs(propagation_alg, **kwargs)

        # Tempered pflow
        if abs(pflow_temperature - 1.0) < 1e-6:
            pflow_tempered_enabled = False
            pflow_tempered_kwargs = {}
        else:
            assert "node_mars_tempered" in kwargs
            pflow_tempered_enabled = True
            pflow_tempered_kwargs = {
                "pflow_temperature": pflow_temperature,
                "node_mars_tempered": kwargs["node_mars_tempered"]
            }

        # Dense node blocks through cuBLAS where that is faster (see `_DENSE_MIN_BLOCK_SIZE`) -- fp32 parameters only:
        # `torch.mm` on bf16 operands returns bf16, too coarse for log-space node values, so bf16-stored parameters take
        # the block-sparse kernels, which read them as they are and accumulate in fp32; so do fp32 ones with a bf16 copy
        # (`op_params`), whose stream kernel is the faster (MEASURED, HMM-4096 B 128: 69 us a layer on cuBLAS's TF32
        # GEMMs against the stream kernel's ~28)
        if (propagation_alg_id == 0 and not pflow_tempered_enabled and node_mars.is_cuda and op_params is None
                and params.dtype == torch.float32 and self.block_size >= _DENSE_MIN_BLOCK_SIZE and batch_size >= 16):
            dense = self._dense_blocks(partition_id, nids, cids, pids)
            if dense is not None and dense[1] * batch_size >= _DENSE_MIN_WORK:
                if children is not None:
                    raise ValueError("`compute_children` takes the block-sparse `tlmm` regime, not the dense path "
                                     "(see `fuses_children`).")
                self._forward_dense(node_mars, element_mars, params, dense, exact = (precision == "fp32"),
                                    runs = runs)
                return None

        # Heuristic to set `TILE_SIZE_M`, `TILE_SIZE_K`, and `BLOCK_B` (`_fw_block_sparse_tiles`)
        TILE_SIZE_K, TILE_SIZE_M, BLOCK_B = self._fw_block_sparse_tiles(num_edges, batch_size, propagation_alg_id,
                                                                        pflow_tempered_enabled)
        K_NUM_TILES = num_edges // TILE_SIZE_K

        assert TILE_SIZE_K >= 4, f"`TILE_SIZE_K` should be greater than 4 (but got {TILE_SIZE_K}) in order to use " \
                                  "the block-sparse kernel. This is an internal error of PyJuice. Please consider " \
                                  "checking the kernel dispatching criterions and use the corresponding sparse " \
                                  "kernel instead."

        signature = ("block_sparse", partition_id, TILE_SIZE_K)
        if signature not in self._cached_fw_pcids:
            # Pre-compute pointer increments for `cids` and `pids`. Edge-tile trim (see
            # `_BLOCK_SPARSE_EDGE_TRIM`): the per-partition padding to a power of 2 adds trailing tiles
            # that are pure padding (param 0 -> the -inf dummy child element 0 -> contribute exactly 0),
            # so iterating only the tiles up to the REAL max edge count is bit-identical. The real
            # count is read straight off `cids` -- padding is a zero suffix (real children point to
            # elements >= 1; element 0 is the dummy) -- so no partition metadata is needed. On a cache
            # hit `K_NUM_TILES` is recovered from the (already-trimmed) cached increment tensor below.
            if _BLOCK_SPARSE_EDGE_TRIM:
                real_max = int((cids != 0).any(dim = 0).sum())
                if real_max > 0:
                    K_NUM_TILES = min(K_NUM_TILES, host_cdiv(real_max, TILE_SIZE_K))
            eff_num_edges = K_NUM_TILES * TILE_SIZE_K

            cids = cids[:, :eff_num_edges].clone().reshape(cids.size(0), K_NUM_TILES, TILE_SIZE_K)
            cids_start = cids[:,0,:].contiguous()
            cids_increment = torch.cat(
                (cids[:,1:,:] - cids[:,:-1,:], cids[:,0:1,:] * 0), 
                dim = 1
            ).contiguous()

            pids = pids[:, :eff_num_edges].clone().reshape(pids.size(0), K_NUM_TILES, TILE_SIZE_K)
            pids_start = pids[:,0,:].contiguous()
            pids_increment = torch.cat(
                (pids[:,1:,:] - pids[:,:-1,:], pids[:,0:1,:] * 0),
                dim = 1
            ).contiguous()

            self._cached_fw_pcids[signature] = [cids_start, cids_increment, pids_start, pids_increment]

            # Pre-compute the CUDA fast-path operands + validate its layout assumptions (once).
            # `ebase` / `pbase`: per-tile first child-node index / first param offset. The kernel
            # reads element_mars[ebase + e, b] and params[pbase + e * block_size + m], i.e. it
            # assumes the tile's children are CONTIGUOUS node rows and its params stride by
            # `block_size` across edges. Record whether both hold so the dispatcher can fall back.
            ebase = cids[:, :, 0].contiguous().to(torch.int64)   # [ng, K_NUM_TILES]
            pbase = pids[:, :, 0].contiguous().to(torch.int64)   # [ng, K_NUM_TILES]
            _ar = torch.arange(TILE_SIZE_K, device=cids.device, dtype=torch.int64)
            cids_contig = torch.equal(cids.to(torch.int64), ebase.unsqueeze(-1) + _ar.view(1, 1, -1))
            pids_strided = torch.equal(pids.to(torch.int64),
                                       pbase.unsqueeze(-1) + _ar.view(1, 1, -1) * self.block_size)
            cuda_ok = bool(cids_contig and pids_strided)
            self._cached_fw_cuda[signature] = [ebase, pbase, cuda_ok]
        else:
            cids_start, cids_increment, pids_start, pids_increment = self._cached_fw_pcids[signature]
            K_NUM_TILES = cids_increment.size(1)   # recover the (possibly trimmed) tile count

        # Keep `num_edges` consistent with the (possibly trimmed) tile count: the small-batch CUDA
        # forward iterates `edge in [0, num_edges)` off the per-block first child, so it must not run
        # past the trimmed (contiguity-verified) range. The tlmm CUDA / Triton paths use K_NUM_TILES.
        num_edges = K_NUM_TILES * TILE_SIZE_K

        BLOCK_SIZE_M = self.block_size

        if precision != "auto":
            use_bf16 = False
        else:
            use_bf16 = TILE_SIZE_M >= 16 and TILE_SIZE_K >= 16 and BLOCK_B >= 16
        # fp32-level products in the tlmm kernel (the csmm kernels' fp32 sums are exact already)
        fp32_dot = (precision == "fp32") and not use_bf16

        # Which of the three block-sparse forward kernels runs is decided ONCE, from the heuristic
        # config -- they differ numerically (different dot / reduction structure), so the autotuned
        # candidates below must not be able to flip it. `use_bf16` is likewise already fixed above.
        if TILE_SIZE_M >= 16 and TILE_SIZE_K >= 16 and BLOCK_B >= 16:
            fw_kernel, tile_floor = fw_bsparse._fw_triton_block_sparse_tlmm_kernel, 16
            dot_kwargs = _FP32_DOT if fp32_dot else _NO_KWARGS      # unset: the kernel's default (False)
        elif TILE_SIZE_M >= 8 and TILE_SIZE_K >= 8 and BLOCK_B >= 8:
            fw_kernel, tile_floor = fw_bsparse._fw_triton_block_sparse_csmm1_kernel, 8
            dot_kwargs = _NO_KWARGS
        else:
            fw_kernel, tile_floor = fw_bsparse._fw_triton_block_sparse_csmm2_kernel, 1
            dot_kwargs = _NO_KWARGS

        # The children's element values formed in the kernel (`compute_children`): the fused copy of the tlmm kernel,
        # never the CUDA gates -- their kernels read `element_mars`, which may be stale here. Tuned on its own
        # (`autotune.pick`, keyed by shape as `fw_key` below, whole launches only as there): its optimum is not the
        # plain kernel's -- re-forming the children per node tile wants TALLER node tiles (fewer re-formations) at 8
        # warps (the registers to hold them without spilling); MEASURED on HCLT-1024 (1024 x 1024 blocks): B 16
        # 4x the heuristic tile at 8 warps 0.64 -> 0.49 ms (products + plain 0.48), B 128 2x at 8 warps 1.45 -> 1.34.
        if children is not None:
            if not (fw_kernel is fw_bsparse._fw_triton_block_sparse_tlmm_kernel and propagation_alg_id == 0
                    and not pflow_tempered_enabled):
                raise ValueError("`compute_children` takes the block-sparse `tlmm` regime (see `fuses_children`).")
            default_cfg = (TILE_SIZE_M, BLOCK_B, None)                     # (TILE_SIZE_M, BLOCK_B, num_warps)
            fused_key = (fw_fused._fw_triton_block_sparse_tlmm_fused_kernel, self.block_size, TILE_SIZE_K, K_NUM_TILES,
                         batch_size, num_nblocks, use_bf16, fp32_dot, children[0].size(1), params.dtype, default_cfg)

            def _launch_fused(cfg, r = None):
                self._forward_block_sparse_fused(node_mars, params, nids, cids_start, cids_increment, pids_start,
                                                 pids_increment, children, batch_size, layer_n_nodes, TILE_SIZE_K,
                                                 K_NUM_TILES, BLOCK_SIZE_M, use_bf16, fp32_dot, r, cfg)

            cfg = autotune.cached(fused_key)
            if cfg is None:
                if runs is None:
                    cands = [default_cfg] + [(tm, BLOCK_B, 8) for tm in (TILE_SIZE_M * 2, TILE_SIZE_M * 4)
                                             if tm <= self.block_size]
                    cfg = autotune.pick(fused_key, cands, _launch_fused)
                else:
                    cfg = default_cfg
            _launch_fused(cfg, runs)
            return None

        def _launch_fw(cfg, first = 0, count = None):
            """The node tiles (of `cfg`'s `TILE_SIZE_M`) ``[first, first + count)`` of the whole tables -- all of them
            by default; a node block is `BLOCK_SIZE_M // TILE_SIZE_M` tiles, which the kernel reads from its tile
            offset (`pid_m_offset`) on."""
            tm, bb = cfg
            g = (host_cdiv(batch_size, bb), host_cdiv(layer_n_nodes, tm) if count is None else count)
            for pid_m_start in range(0, g[1], 32768):
                curr_grid = (g[0], min(pid_m_start + 32768, g[1]) - pid_m_start)
                fw_kernel[curr_grid](
                    node_mars,
                    element_mars,
                    params,
                    nids,
                    cids_start,
                    cids_increment,
                    pids_start,
                    pids_increment,
                    batch_size,
                    BLOCK_B = bb,
                    TILE_SIZE_K = TILE_SIZE_K,
                    K_NUM_TILES = K_NUM_TILES,
                    TILE_SIZE_M = tm,
                    BLOCK_SIZE_M = BLOCK_SIZE_M,
                    use_bf16 = use_bf16,
                    propagation_alg_id = propagation_alg_id,
                    pflow_tempered_enabled = pflow_tempered_enabled,
                    pid_m_offset = first + pid_m_start,
                    **propagation_alg_kwargs,
                    **pflow_tempered_kwargs,
                    **dot_kwargs,
                    num_stages = 1
                )

        # Autotune the two OUTPUT-TILING knobs around the heuristic: `TILE_SIZE_M` tiles the output
        # nodes and `BLOCK_B` the batch, while the `emars_max` stabilizer is taken over `TILE_SIZE_K`
        # edges (left untouched), so the candidates differ only in reduction layout (~1e-7) -- what
        # really changes is the per-m-tile recomputation and the program count, which is exactly what
        # the hand-picked tile caps above are guessing at. Candidates stay at or above `tile_floor` so
        # the kernel choice cannot change. Benchmarked in place: the kernel overwrites `node_mars`
        # with the values it is about to write for real anyway. The measurement itself runs only
        # AFTER the CUDA fast paths have declined this layer (`autotune.pick` at the bottom) --
        # benchmarking here would waste warmup on layers that end up on CUDA and, worse, perturb the
        # neighbouring {CUDA, Triton} measurement, whose two arms are numerically equivalent but not
        # bit-identical, so nudging that tie shows up as a changed result. The list is only built when
        # the choice is not cached yet (`_fw_candidates`), not on every call.
        default_fw_cfg = (TILE_SIZE_M, BLOCK_B)

        def _fw_candidates():
            fw_cfgs = [default_fw_cfg]
            for tm in (TILE_SIZE_M // 2, TILE_SIZE_M * 2):
                if tile_floor <= tm <= self.block_size and (tm, BLOCK_B) not in fw_cfgs:
                    fw_cfgs.append((tm, BLOCK_B))
            for bb in (BLOCK_B // 2, BLOCK_B * 2):
                if tile_floor <= bb <= BATCH_SIZE_NP2 and (TILE_SIZE_M, bb) not in fw_cfgs:
                    fw_cfgs.append((TILE_SIZE_M, bb))
            return fw_cfgs

        # The heuristic default is part of the key so that the `OutOfResources` retry below -- which
        # re-enters with a smaller default -- looks up a fresh entry instead of the config that just
        # failed (which would loop forever). The parameters' dtype too: the kernels read them as stored, and their
        # speeds differ (as do the element- and parameter-flow keys below).
        fw_key = (fw_kernel, self.block_size, TILE_SIZE_K, K_NUM_TILES, batch_size, num_nblocks,
                  use_bf16, fp32_dot, propagation_alg_id, pflow_tempered_enabled, params.dtype, default_fw_cfg)

        # Optional CUDA (CuTe/TMA) fast path for the `tlmm` regime. It is numerically equivalent to
        # the Triton tlmm kernel and only valid here: LL propagation (`propagation_alg_id == 0`), the
        # bf16 dot path (`use_bf16`), no pflow tempering, TILE_SIZE_K == 64 with num_edges a multiple of it, and a
        # contiguous edge/param layout (`cuda_ok`). `is_available()` JIT-compiles on first call and self-disables
        # (-> Triton) on an unsuitable GPU/toolchain/CUTLASS, so this is a no-op without the CUDA
        # prerequisites. The best tile config (or Triton) is measured once per launch SHAPE.
        if (FORWARD_SUM_CUDA and use_bf16 and propagation_alg_id == 0
                and not pflow_tempered_enabled
                and TILE_SIZE_K == 64 and num_edges % TILE_SIZE_K == 0
                and node_mars.is_cuda and cuda_kernels.is_available()):
            ebase, pbase, cuda_ok = self._cached_fw_cuda[signature]
            cuda_ok = cuda_ok and self._cuda_param_loads_aligned(p_cuda, ("fw", signature), pbase, self.block_size)
            valid_cfgs = cuda_kernels.valid_configs(self.block_size, batch_size) if cuda_ok else []
            # (the pre-pass copy has tile shapes of its own -- 32-node blocks among them, which no other kernel takes)
            prepass_cfgs = (cuda_kernels.prepass_valid_configs(self.block_size, batch_size)
                            if cuda_ok and cuda_kernels.prepass_is_available() else [])
            # (the stream copy: bf16 parameters, one stabilizer per split range -- c/tlmm_forward_sum_stream.cu; the
            # pre-pass kernel beside it takes the runs its grouped tiles cannot)
            stream_arms = (cuda_kernels.stream_arms(self.block_size, batch_size, K_NUM_TILES, nids.numel(),
                                                    self._row_groups(signature, ebase)[2])
                           if prepass_cfgs and p_cuda.dtype == torch.bfloat16 and cuda_kernels.stream_is_available()
                           else [])
            if valid_cfgs or prepass_cfgs or stream_arms:
                # The best config depends on the shape (which tile shapes are valid, and their speed).
                # Measured once per SHAPE and cached process-wide (`autotune.choose`), not per layer: the
                # arms agree only to ~1e-6, so structurally identical layers that measured on their own
                # could each take a different one, and identical models disagree in the last bits (a
                # CUDA-graph replay against an eager twin caught it, tests/model/precision_option_test.py).
                # (With a bf16 copy, a choice of its own: the stream kernel is among the arms.)
                tlmm_key = ("sum_fw_tlmm_cuda", num_edges) + fw_key + (() if op_params is None else ("operands",))
                choice = autotune.cached(tlmm_key)
                if choice is not None and not cuda_kernels.tlmm_arm_loaded(choice[0]):
                    choice = None                   # (stored where its module loaded, not here: measured again)
                if choice is None and runs is not None:
                    choice = ("triton", -1)              # not measured yet: the reference (see `runs`)
                elif choice is None:
                    # Fastest of {valid CUDA tile configs} vs Triton. Every candidate computes the same
                    # result into `node_mars`, so it stays correct afterwards.
                    cands = [(("triton", -1), (lambda: _launch_fw(default_fw_cfg)))]
                    cands += [(("cuda", c),
                               (lambda c=c: cuda_kernels.tlmm_forward_sum(
                                   node_mars, element_mars, p_cuda, nids, ebase, pbase,
                                   batch_size, self.block_size, K_NUM_TILES, c)))
                              for c in valid_cfgs]
                    # The warp-specialized copy of the kernel (c/tlmm_forward_sum_pipelined.cu, bit-identical:
                    # producer warps stream the operands a tile ahead of the MMA warps), its configs as more arms --
                    # MEASURED on HCLT-1024's widest layer: 0.58 against 0.68 ms at B 128, 0.49 against 0.53 at B 64
                    if cuda_kernels.pipe_is_available():
                        cands += [(("cuda_pipe", c),
                                   (lambda c=c: cuda_kernels.tlmm_forward_sum_pipelined(
                                       node_mars, element_mars, p_cuda, nids, ebase, pbase,
                                       batch_size, self.block_size, K_NUM_TILES, c)))
                                  for c in cuda_kernels.pipe_valid_configs(self.block_size, batch_size)]
                    # The pre-pass copy (c/tlmm_forward_sum_prepass.cu, bit-identical: the distinct element tiles'
                    # maxima and exponentials computed once, then a streaming kernel over the parameter tiles), its
                    # configs as more arms -- MEASURED on HCLT-1024's widest layer at B 128, bf16 params: 385 against
                    # the pipelined kernel's 541 us; HMM-1024 at B 64: 18.3 against 35.7
                    # (and, where the grid is small, its configs cut into split-K ranges: `prepass_arms`)
                    if prepass_cfgs:
                        tiles = self._tile_index("fw", signature, ebase)
                        cands += [(("cuda_prepass", c),
                                   autotune.charged(lambda c=c: cuda_kernels.tlmm_forward_sum_prepass(
                                       node_mars, element_mars, p_cuda, nids, tiles[0], tiles[1], pbase,
                                       batch_size, self.block_size, K_NUM_TILES, c, tiles[2]),
                                                    autotune.LAUNCH_S if c >> 8 else 0.0))   # (a split: its merge launch)
                                  for c in cuda_kernels.prepass_arms(self.block_size, batch_size, K_NUM_TILES,
                                                                     nids.numel())]
                    # The stream copy (c/tlmm_forward_sum_stream.cu: a pre-pass per split range under ONE stabilizer,
                    # a GEMM of mbarrier'd cp.async stages without per-tile merges, a merge of the ranges), its configs
                    # and splits as more arms, each charged its two extra launches -- MEASURED HMM-4096 B128 bf16: 47.7
                    # -> 33-36 us a layer against the pre-pass copy's best
                    if stream_arms:
                        groups = self._row_groups(signature, ebase)
                        cands += [(("cuda_stream", c),
                                   autotune.charged(lambda c=c: cuda_kernels.tlmm_forward_sum_stream(
                                       node_mars, element_mars, p_cuda, nids, ebase, pbase, groups,
                                       batch_size, self.block_size, K_NUM_TILES, c), 2 * autotune.LAUNCH_S))
                                  for c in stream_arms]
                    choice = autotune.choose(tlmm_key, cands)

                if choice[0] in ("cuda", "cuda_pipe", "cuda_prepass", "cuda_stream"):
                    if choice[0] == "cuda_prepass":
                        tiles = self._tile_index("fw", signature, ebase)

                        def kernel(node_mars, element_mars, params, nids, ebase, pbase, batch_size, block_size, knt, c,
                                   a = None, b = None):
                            # (a launch over some node blocks: the shared tiles whole, their index sliced; unshared,
                            # the run's own tiles -- a tile per (block, edge tile), flat)
                            cuda_kernels.tlmm_forward_sum_prepass(
                                node_mars, element_mars, params, nids,
                                tiles[0] if tiles[2] else tiles[0].view(-1, knt)[a:b].reshape(-1),
                                tiles[1][a:b], pbase, batch_size, block_size, knt, c, tiles[2])
                    elif choice[0] == "cuda_stream":
                        tiles = self._row_groups(signature, ebase)
                        pre_tiles = self._tile_index("fw", signature, ebase)

                        def kernel(node_mars, element_mars, params, nids, ebase, pbase, batch_size, block_size, knt, c,
                                   a = None, b = None):
                            # (a launch over some node blocks: the run's own groups -- its blocks' rows of ebase; a run
                            # too short for the partition's grouped tiles takes the pre-pass kernel's first config)
                            groups = tiles if a is None else cuda_kernels.row_groups(ebase)
                            if a is None or cuda_kernels.stream_run_fits(c, block_size, nids.numel(), groups[2]):
                                cuda_kernels.tlmm_forward_sum_stream(node_mars, element_mars, params, nids, ebase, pbase,
                                                                     groups, batch_size, block_size, knt, c)
                            else:
                                cuda_kernels.tlmm_forward_sum_prepass(
                                    node_mars, element_mars, params, nids,
                                    pre_tiles[0] if pre_tiles[2] else pre_tiles[0].view(-1, knt)[a:b].reshape(-1),
                                    pre_tiles[1][a:b], pbase, batch_size, block_size, knt, prepass_cfgs[0], pre_tiles[2])
                    else:
                        tiles = None
                        kernel = (cuda_kernels.tlmm_forward_sum if choice[0] == "cuda" else
                                  cuda_kernels.tlmm_forward_sum_pipelined)
                    if runs is None:
                        kernel(node_mars, element_mars, p_cuda, nids, ebase, pbase,
                               batch_size, self.block_size, K_NUM_TILES, choice[1])
                        recording = self.__dict__.get("_fw_recording")
                        if recording is not None and autotune.cached(tlmm_key) == choice:
                            recording.append((tlmm_key, choice, nids, ebase, pbase, K_NUM_TILES, tiles))
                    else:
                        for a, b in runs:                    # (views of the tables: the grid comes from them)
                            kernel(node_mars, element_mars, p_cuda, nids[a:b], ebase[a:b], pbase[a:b],
                                   batch_size, self.block_size, K_NUM_TILES, choice[1],
                                   **({} if tiles is None else dict(a = a, b = b)))
                    return None
                # choice == ("triton", -1): fall through to the Triton launch below

        # Small-batch CUDA fast path. The big-block sparse/block-sparse Triton kernels under-tile the
        # node dimension at tiny batch; this plain-CUDA kernel (32-node coalesced warps + edge-split
        # online-logsumexp, numerically equivalent ~1.5e-6) is faster. LL, no tempering / partial-eval,
        # contiguous layout. Autotuned vs the Triton launch and only used when it wins; otherwise falls
        # through to the Triton launch below.
        #
        # Offered through the gap batch too (`_GAP_BATCH_MAX`), not just below 16. It has no batch
        # tile -- one block per sample, cost linear in the batch -- while Triton's `tl.dot` tile is a
        # power of two, so at batch 17 Triton pays for 32 columns, half of them empty. MEASURED on a
        # 1024-latent HMM layer, forward ms, Triton -> this kernel: batch 17 1.19 -> 0.54, 20 0.85 ->
        # 0.66, 24 0.86 -> 0.73, 33 ~1.6 -> 0.93, 48 1.6 -> 1.28; Triton wins again from 64, where its
        # tiles fill.
        if (FORWARD_SUM_CUDA and batch_size < _GAP_BATCH_MAX and self.block_size >= _SMALL_BATCH_MIN_BLOCK_SIZE
                and propagation_alg_id == 0 and not pflow_tempered_enabled
                and node_mars.is_cuda and cuda_kernels.smallbatch_fw_is_available()):
            sb = self._cached_fw_sb.get(signature)
            if sb is None:
                # Derive per-node-block first child / first param (column 0 of the cached per-tile
                # ebase/pbase) and verify GLOBAL contiguity: children step by 1 across edges and by
                # TILE_SIZE_K across tiles; params block_size-strided across edges. cuda_ok already
                # checked within-tile contiguity; here we also require the tiles to chain globally.
                ebase_t, pbase_t, cuda_ok = self._cached_fw_cuda[signature]
                _art = torch.arange(K_NUM_TILES, device=ebase_t.device, dtype=torch.int64).view(1, -1)
                sb_ok = bool(cuda_ok
                             and torch.equal(ebase_t, ebase_t[:, :1] + _art * TILE_SIZE_K)
                             and torch.equal(pbase_t, pbase_t[:, :1] + _art * (TILE_SIZE_K * self.block_size)))
                sb = (ebase_t[:, 0].contiguous(), pbase_t[:, 0].contiguous(), sb_ok)
                self._cached_fw_sb[signature] = sb
            sb_ebase, sb_pbase, sb_ok = sb
            if sb_ok:
                n_sb_cfg = len(cuda_kernels.smallbatch_fw_configs())
                # The batch-tiled copy (`smallbatch_forward_sum_bt.cu`): the parameters loaded once per BT batch
                # columns instead of once per sample. Its configs are arms of the same pick; it wins from a few
                # samples on (HMM-4096 layer: batch 4 57 -> 27 us, 8 110 -> 33, 16 Triton 77 -> 49).
                n_bt_cfg = len(cuda_kernels.smallbatch_fw_bt_configs()) if cuda_kernels.smallbatch_fw_bt_is_available() else 0
                # The tensor-core copy (`smallbatch_forward_sum_mma.cu`): the element tile shared by a node tile, split-K
                # ranges merged by a dependent launch; its arms are (config, split) codes for this shape. It takes the
                # batches from 4 to 63 on the tied HMMs (HMM-4096 layer, bf16: batch 16 Triton 75 -> 18 us, 32 -> 27).
                sb_launch = {"cuda": cuda_kernels.smallbatch_forward_sum, "cuda_bt": cuda_kernels.smallbatch_forward_sum_bt,
                             "cuda_mma": cuda_kernels.smallbatch_forward_sum_mma}

                def _mma_scratch(code):
                    # the partials buffer of a split arm, cached per shape (an allocation per call is host time)
                    n = cuda_kernels.smallbatch_fw_mma_scratch(code, batch_size, self.block_size, nids.numel())
                    buf = self._cached_fw_sb_scratch.get(signature)
                    if n and (buf is None or buf.numel() < n or buf.device != node_mars.device):
                        buf = self._cached_fw_sb_scratch[signature] = torch.empty(n, device = node_mars.device)
                    return buf

                def _sb_run(cfg, nids_, ebase_, pbase_):
                    if cfg[0] == "cuda_mma" and nids_.numel() % cuda_kernels.smallbatch_fw_mma_rows(cfg[1], self.block_size):
                        # (a run that splits a grouped tile's blocks: the batch-tiled FMA kernel takes it)
                        cuda_kernels.smallbatch_forward_sum_bt(node_mars, element_mars, params, nids_, ebase_, pbase_,
                                                               batch_size, self.block_size, num_edges, 0)
                    elif cfg[0] == "cuda_mma":                # (bf16 products: the copy where the call has one)
                        cuda_kernels.smallbatch_forward_sum_mma(node_mars, element_mars, p_cuda, nids_, ebase_, pbase_,
                                                                batch_size, self.block_size, num_edges, cfg[1],
                                                                _mma_scratch(cfg[1]))
                    else:
                        sb_launch[cfg[0]](node_mars, element_mars, params, nids_, ebase_, pbase_,
                                          batch_size, self.block_size, num_edges, cfg[1])

                def _launch_sb(cfg):
                    if cfg[0] in sb_launch:
                        # a split arm's merge is a second launch: charged its host time in the trial (see `charged`)
                        extra = autotune.LAUNCH_S if (cfg[0] == "cuda_mma" and cfg[1] >> 8 > 1) else 0.0
                        autotune.charged(lambda: _sb_run(cfg, nids, sb_ebase, sb_pbase), extra)()
                    else:
                        _launch_fw(default_fw_cfg)

                # Autotune the CUDA configs against the Triton launch that would run on fall-through. Every
                # candidate overwrites node_mars with the same result, so it stays correct. Keyed by SHAPE and
                # cached process-wide (`autotune.pick`), not per layer: the arms agree only to ~1.5e-6, so
                # structurally identical layers that tuned on their own could each take a different one and
                # disagree in the last bits -- a cross-model bit-identity test caught exactly that (2.4e-7) once
                # this path reached batch 32.
                # The tensor-core arms round the operands to bf16: only under the circuit's default precision ("auto",
                # as the other tensor-core forwards), and with the parameter bases aligned for its 16-byte loads. Part
                # of the key: "tf32" and "auto" share the rest of it at these batches. (On the bf16 copy, a choice of
                # its own: that arm reads half the bytes.)
                mma_ok = (precision == "auto"
                          and self._cuda_param_loads_aligned(p_cuda, ("fw_sb_mma", signature), sb_pbase, self.block_size))
                sb_key = (("sum_fw_smallbatch_cuda", num_edges, mma_ok) + fw_key
                          + (() if op_params is None else ("operands",)))
                choice = autotune.cached(sb_key)
                if choice is not None and not cuda_kernels.smallbatch_fw_arm_loaded(choice[0]):
                    choice = None                   # (stored where its module loaded, not here: measured again)
                if choice is None:
                    mma_arms = (cuda_kernels.smallbatch_fw_mma_arms(self.block_size, batch_size, num_edges, nids.numel(),
                                                                     self._sb_mma_grouped(signature, self._cached_fw_cuda[signature][0], sb_pbase))
                                if mma_ok and not torch.cuda.is_current_stream_capturing() else [])
                    choice = ("triton", -1) if runs is not None else autotune.pick(
                        sb_key, [("triton", -1)] + [("cuda", c) for c in range(n_sb_cfg)]
                        + [("cuda_bt", c) for c in range(n_bt_cfg)] + [("cuda_mma", c) for c in mma_arms], _launch_sb)

                if choice[0] in sb_launch:
                    if runs is None:
                        _sb_run(choice, nids, sb_ebase, sb_pbase)
                    else:
                        for a, b in runs:
                            _sb_run(choice, nids[a:b], sb_ebase[a:b], sb_pbase[a:b])
                    return None
                # choice == ("triton", -1): fall through to the Triton launch below

        # OOM-safe tuned launch: if the larger tuned tiles exceed this GPU's shared-memory/
        # register budget, fall back to the default configuration (recompiled untuned).
        try:
            if runs is None:
                _launch_fw(autotune.cached(fw_key) or autotune.pick(fw_key, _fw_candidates(), _launch_fw))
            else:
                cfg = autotune.cached(fw_key) or default_fw_cfg
                per = BLOCK_SIZE_M // cfg[0]                 # node tiles per row
                for a, b in runs:
                    _launch_fw(cfg, a * per, (b - a) * per)
        except _TritonOutOfResources:
            # `OutOfResources` is raised at compile time before any write, so retry is safe.
            if not (FORWARD_SUM_TUNED and not getattr(self, "_fw_tuning_oom", False)
                    and propagation_alg_id == 0 and not pflow_tempered_enabled):
                raise
            self._fw_tuning_oom = True
            self.__dict__.pop("_fw_tiles_memo", None)         # the tiles read `_fw_tuning_oom`
            self._fw_fast.clear()
            warnings.warn("Forward sum-layer tile tuning (FORWARD_SUM_TUNED) exceeded shared "
                          "memory on this GPU; falling back to the default launch config.", RuntimeWarning)
            return self._forward_block_sparse(
                node_mars, element_mars, params, nids, cids, pids,
                partition_id=partition_id, propagation_alg=propagation_alg,
                pflow_temperature=pflow_temperature, precision=precision, runs=runs, **kwargs)
        return None

    def _forward_block_sparse_fused(self, node_mars, params, nids, cids_start, cids_increment, pids_start,
                                    pids_increment, children, batch_size, layer_n_nodes, TILE_SIZE_K, K_NUM_TILES,
                                    BLOCK_SIZE_M, use_bf16, fp32_dot, runs, cfg) -> None:
        """The fused tlmm forward (`kernels.sum_forward_block_sparse_fused`) over the whole partition or its `runs`
        (node tiles from the run's offset, as `_launch_fw`), with ``cfg = (TILE_SIZE_M, BLOCK_B, num_warps)`` --
        ``num_warps`` None for Triton's default."""
        tm, bb, warps = cfg
        table, first_row = children
        K_CH = table.size(1)
        per = BLOCK_SIZE_M // tm
        spans = [(0, host_cdiv(layer_n_nodes, tm))] if runs is None else [(a * per, (b - a) * per) for a, b in runs]
        nb = host_cdiv(batch_size, bb)
        extra = _NO_KWARGS if warps is None else {"num_warps": warps}
        for first, count in spans:
            for pid_m_start in range(0, count, 32768):
                fw_fused._fw_triton_block_sparse_tlmm_fused_kernel[(nb, min(pid_m_start + 32768, count) - pid_m_start)](
                    node_mars, params, nids, cids_start, cids_increment, pids_start, pids_increment, table, first_row,
                    batch_size, BLOCK_B = bb, TILE_SIZE_K = TILE_SIZE_K, K_NUM_TILES = K_NUM_TILES, TILE_SIZE_M = tm,
                    BLOCK_SIZE_M = BLOCK_SIZE_M, K_CH = K_CH, use_bf16 = use_bf16, pid_m_offset = first + pid_m_start,
                    fp32_dot = fp32_dot, num_stages = 1, **extra)

    def _dense_blocks(self, partition_id: int, nids: torch.Tensor, cids: torch.Tensor, pids: torch.Tensor):
        """
        A partition's plan on the dense cuBLAS path, or None where that path does not take it. Every node block must
        be dense -- its children a contiguous run of element rows and its parameters strided by the block size
        (node ``i``, edge ``e`` at ``pids[k, 0] + e * block_size + i``), so that its weights are the
        ``[E, block_size]`` matrix at ``params[pids[k, 0]]``. And either all blocks read the same children (one
        group, exponentiated once), or each reads its own, with the children, node rows and parameters of
        consecutive blocks ``E``, ``block_size`` and ``E * block_size`` apart, so that all of them are one batched
        product over views. Checked once per partition.

        :returns: ``(blocks, E, c0, G)`` -- the node blocks ``(nid, first param)`` in the order of their children,
            the number of real (unpadded) edges, the first child row, and the number of child groups (1, or one per
            block) -- or None
        """
        if partition_id not in self._cached_fw_dense:
            real = int((cids != 0).any(dim = 0).sum())                   # padding is a zero suffix
            c, p = cids[:, :real].long(), pids[:, :real].long()
            e = torch.arange(real, device = cids.device)
            plan = None
            if real > 0 and bool(((c == c[:, :1] + e).all() & (p == p[:, :1] + e * self.block_size).all()).item()):
                rows = sorted(zip(c[:, 0].tolist(), nids.tolist(), p[:, 0].tolist()))
                c0, nid0, p0 = rows[0]
                blocks = [(nid, pid) for _, nid, pid in rows]
                if all(r[0] == c0 for r in rows):
                    plan = (blocks, real, c0, 1)
                elif all(r == (c0 + g * real, nid0 + g * self.block_size, p0 + g * real * self.block_size)
                         for g, r in enumerate(rows)):
                    plan = (blocks, real, c0, len(rows))
            self._cached_fw_dense[partition_id] = plan
        return self._cached_fw_dense[partition_id]

    def _forward_dense(self, node_mars: torch.Tensor, element_mars: torch.Tensor, params: torch.Tensor,
                       dense, exact: bool, runs: Optional[Sequence] = None) -> None:
        """
        LL forward of a dense partition (see `_dense_blocks`): ``log(W @ exp(X - m)) + m`` per node block, with
        ``X`` its children's rows, ``m`` their column maximum and ``W`` read in place from ``params``. With one
        child group, ``X`` is exponentiated once and multiplied by each block's ``W``. With several, runs of
        groups take one batched product over ``[groups, ...]`` views, each run as many groups as `_DENSE_SCRATCH`
        holds. The product is exact fp32 (``exact``) or TF32. With ``runs`` (rows of the partition), the node
        blocks of those rows: one child group only -- each block is its own product -- as a subset of several
        would change the batched product's shape, and with it its bits (`forward_runs_ok`).
        """
        from .kernels.sum_forward_dense import dense_colmax, dense_exp, dense_log

        blocks, E, c0, G = dense
        BS = self.block_size
        B = node_mars.size(1)
        if runs is not None and G > 1:
            raise ValueError("A dense partition of several child groups is computed whole (see `forward_runs_ok`).")
        prev = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest" if exact else "high")
        try:
            if G == 1:
                colmax = element_mars[c0:c0 + E].amax(dim = 0)
                ex = torch.empty(E, B, device = element_mars.device)
                dense_exp(element_mars, colmax, ex, c0, E, B)
                if runs is not None:
                    # One child group: the blocks sorted by node id, the order of the partition's rows
                    blocks = [blocks[r] for a, b in runs for r in range(a, b)]
                for nid, p0 in blocks:
                    torch.mm(params[p0:p0 + E * BS].view(E, BS).t(), ex, out = node_mars[nid:nid + BS])
                nids = [nid for nid, _ in blocks]
                if nids == list(range(nids[0], nids[0] + len(nids) * BS, BS)):     # consecutive node blocks
                    dense_log(node_mars, colmax, nids[0], len(nids) * BS, B)
                else:
                    for nid in nids:
                        dense_log(node_mars, colmax, nid, BS, B)
            else:
                nid0, p0 = blocks[0]
                per_run = min(G, max(1, _DENSE_SCRATCH // (E * B)))
                ex = torch.empty(per_run * E, B, device = element_mars.device)               # reused by every run
                for g in range(0, G, per_run):
                    n = min(per_run, G - g)
                    c, nid, p = c0 + g * E, nid0 + g * BS, p0 + g * E * BS
                    colmax = dense_colmax(element_mars, c, n, E, B)                           # [n, B]
                    dense_exp(element_mars, colmax, ex, c, n * E, B, rows_per_group = E)
                    torch.bmm(params[p:p + n * E * BS].view(n, E, BS).transpose(1, 2), ex[:n * E].view(n, E, B),
                              out = node_mars[nid:nid + n * BS].view(n, BS, B))
                    dense_log(node_mars, colmax, nid, n * BS, B, rows_per_group = BS)
        finally:
            torch.set_float32_matmul_precision(prev)

    def _forward_sparse(self, node_mars: torch.Tensor, element_mars: torch.Tensor,
                        params: torch.Tensor, nids: torch.Tensor, cids: torch.Tensor,
                        pids: torch.Tensor,
                        partition_id: int = -1, propagation_alg: str = "LL",
                        pflow_temperature: float = 1.0, runs: Optional[Sequence] = None, **kwargs) -> None:
        """
        Forward pass of sum layers with the sparse processing kernel.
        
        Parameters:
        `node_mars`:    [N, B]
        `element_mars`: [M, B]
        `params`:       [E]
        `nids`:         [ng]
        `cids`:         [ng, c]
        `pids`:         [ng, c]
        `runs`:         the rows to compute (`(start, end)`), or None for all: the kernel and its tiles are the whole
                        partition's, launched on every run's rows of the tables (each node on its own, so its bits
                        are the whole launch's)
        """

        num_nblocks = nids.size(0)
        layer_n_nodes = num_nblocks * self.block_size
        num_edges = cids.size(1)
        batch_size = node_mars.size(1)
        BATCH_SIZE_NP2 = host_next_power_of_2(batch_size)

        # Propagation algorithm
        propagation_alg_id = self.propagation_alg_mapping[propagation_alg]
        propagation_alg_kwargs = self._get_propagation_alg_kwargs(propagation_alg, **kwargs)

        # Tempered pflow
        if abs(pflow_temperature - 1.0) < 1e-6:
            pflow_tempered_enabled = False
            pflow_tempered_kwargs = {}
        else:
            assert "node_mars_tempered" in kwargs
            pflow_tempered_enabled = True
            pflow_tempered_kwargs = {
                "pflow_temperature": pflow_temperature,
                "node_mars_tempered": kwargs["node_mars_tempered"]
            }

        # The tables the launches read, and their rows: the partition's, or every run's rows of them
        parts = ((nids, cids, pids, num_nblocks),) if runs is None else \
                [(nids[a:b], cids[a:b], pids[a:b], b - a) for a, b in runs]

        if host_cdiv(layer_n_nodes, self.block_size) <= 2048:
            BLOCK_B = max(min(2048 // num_edges, BATCH_SIZE_NP2), 1)

            BLOCK_SIZE_M = self.block_size

            for part_nids, part_cids, part_pids, n in parts:
                grid = (host_cdiv(batch_size, BLOCK_B), n)

                fw_sparse._fw_triton_sparse_kernel[grid](
                    node_mars = node_mars,
                    element_mars = element_mars,
                    mparams = params,
                    nids = part_nids,
                    cids = part_cids,
                    pids = part_pids,
                    batch_size = batch_size,
                    num_edges = num_edges,
                    BLOCK_B = BLOCK_B,
                    BLOCK_SIZE_M = BLOCK_SIZE_M,
                    propagation_alg_id = propagation_alg_id,
                    pflow_tempered_enabled = pflow_tempered_enabled,
                    **propagation_alg_kwargs,
                    **pflow_tempered_kwargs
                )

        else:
            BLOCK_B = max(min(2048 // num_edges, BATCH_SIZE_NP2), 1)
            TILE_SIZE_M = max(min(4096 // num_edges // BLOCK_B, host_next_power_of_2(layer_n_nodes)), 1)

            BLOCK_SIZE_M = self.block_size

            for part_nids, part_cids, part_pids, n in parts:
                part_n_nodes = n * self.block_size
                grid = (host_cdiv(batch_size, BLOCK_B), host_cdiv(part_n_nodes, TILE_SIZE_M))

                for pid_m_start in range(0, grid[1], 32768):

                    pid_m_end = min(pid_m_start + 32768, grid[1])
                    small_grid = (grid[0], pid_m_end - pid_m_start)

                    fw_sparse._fw_triton_large_sparse_kernel[small_grid](
                        node_mars = node_mars,
                        element_mars = element_mars,
                        mparams = params,
                        nids = part_nids,
                        cids = part_cids,
                        pids = part_pids,
                        batch_size = batch_size,
                        num_nodes = part_n_nodes,
                        pid_m_offset = pid_m_start,
                        num_edges = num_edges,
                        BLOCK_B = BLOCK_B,
                        TILE_SIZE_M = TILE_SIZE_M,
                        BLOCK_SIZE_M = BLOCK_SIZE_M,
                        propagation_alg_id = propagation_alg_id,
                        pflow_tempered_enabled = pflow_tempered_enabled,
                        **propagation_alg_kwargs,
                        **pflow_tempered_kwargs
                    )

        return None

    @staticmethod
    @torch.compile
    def _forward_pytorch_kernel(node_mars: torch.Tensor, element_mars: torch.Tensor, params: torch.Tensor, 
                                nids: torch.Tensor, cids: torch.Tensor, pids: torch.Tensor, propagation_alg_id: int,
                                alpha: float = 0.0):

        num_nblocks = nids.size(0)
        num_edges = cids.size(1)
        nids = (nids[:,None].repeat(1, self.block_size) + \
            torch.arange(0, self.block_size, device = nids.device)[None,:]).reshape(num_nblocks * self.block_size)
        cids = cids[:,None,:].repeat(1, self.block_size, 1).reshape(num_nblocks * self.block_size, num_edges)
        pids = (pids[:,None,:].repeat(1, self.block_size, 1) + \
            torch.arange(0, self.block_size, device = cids.device)[None,:,None]).reshape(
                num_nblocks * self.block_size, num_edges)

        ch_mars = element_mars[cids]

        if propagation_alg_id == 0:
            maxval = ch_mars.max(dim = 1, keepdim = True).values
            node_mars[nids] = (((ch_mars - maxval).exp() * params[pids].unsqueeze(-1)).sum(
                dim = 1).clamp(min = 1e-10)).log() + maxval.squeeze(1)

        elif propagation_alg_id == 1:
            node_mars[nids] = (ch_mars + params[pids].log().unsqueeze(-1)).max(dim = 1).values

        elif propagation_alg_id == 2:
            maxval = ch_mars.max(dim = 1, keepdim = True).values
            node_mars[nids] = ((((ch_mars - maxval).exp() * params[pids].unsqueeze(-1)) ** alpha).sum(
                dim = 1).clamp(min = 1e-10)).log() ** (1.0 / alpha) + maxval.squeeze(1)

        return None

    def _forward_pytorch(node_mars: torch.Tensor, element_mars: torch.Tensor, params: torch.Tensor, 
                         nids: torch.Tensor, cids: torch.Tensor, pids: torch.Tensor, propagation_alg: str = "LL",
                         **kwargs):

        # Propagation algorithm
        propagation_alg_id = self.propagation_alg_mapping[propagation_alg]
        propagation_alg_kwargs = self._get_propagation_alg_kwargs(propagation_alg, **kwargs)

        self._forward_pytorch_kernel(
            node_mars, element_mars, params, nids, cids, pids,
            propagation_alg_id = propagation_alg_id, **propagation_alg_kwargs
        )

    def _backward(self, node_flows: torch.Tensor, element_flows: torch.Tensor, 
                  params: torch.Tensor, node_mars: torch.Tensor, 
                  element_mars: torch.Tensor, param_flows: torch.Tensor,
                  nids: Optional[torch.Tensor] = None, cids: Optional[torch.Tensor] = None, 
                  pids: Optional[torch.Tensor] = None, pfids: Optional[torch.Tensor] = None, 
                  chids: Optional[torch.Tensor] = None, parids: Optional[torch.Tensor] = None, 
                  parpids: Optional[torch.Tensor] = None, 
                  cs_block_size: int = 0, 
                  partition_id: int = -1, mode: Optional[str] = None,
                  allow_modify_flows: bool = False,
                  propagation_alg: str = "LL", 
                  logspace_flows: bool = False, 
                  negate_pflows: bool = False, 
                  accumulate_ch_flows: bool = False, 
                  allow_neg_flows: bool = False, 
                  force_use_fp32: bool = False, 
                  pflow_temperature: float = 1.0, 
                  temper_eflow: bool = False, runs: Optional[Sequence] = None,
                  children: Optional[torch.Tensor] = None, **kwargs) -> None:
        """
        Back pass of sum layers.
        
        Parameters:
        `node_flows`:   [N, B]
        `element_flows: [M, B]
        `params`:       [E]
        `node_mars`:    [N, B]
        `element_mars`: [M, B]
        `param_flows`:  [E]
        `chids`:        [ng]
        `parids`:       [ng, c]
        `parpids`:      [ng, c]
        `runs`:         the rows of `chids` whose element flows to compute (`(start, end)`), or None for all (see
                        `backward`)
        """

        if cids is not None:
            num_edges = cids.size(1) * self.block_size
        else:
            num_edges = parids.size(1) * self.block_size
        batch_size = node_flows.size(1)

        if mode is not None:
            assert mode in self.STR2MODE
            mode = self.STR2MODE[mode]

        elif params.dim() == 1 and self.block_size >= 16 and num_edges >= 16 and batch_size >= 16:
            # In this case, we should definitely use the block-sparse implementation
            mode = self.BLOCK_SPARSE
        elif params.dim() == 1 and self.block_size >= _SMALL_BATCH_MIN_BLOCK_SIZE and num_edges >= 16:
            # Small batch (< 16) with a large block size: the sparse element-flow kernel leaves the
            # large node dimension un-tiled (~1 SM busy, >10x slowdown). The block-sparse small-batch
            # tiling is far faster here; smaller blocks fall through to the sparse kernel below.
            mode = self.BLOCK_SPARSE
        elif cs_block_size == 1 or self.block_size == 1:
            # In this case, we should definitely use the sparse implementation
            mode = self.SPARSE
        elif self.block_size * batch_size < 32 or batch_size < 4:
            # Advantage of block-sparse processing is diminishing
            mode = self.SPARSE
        elif num_edges <= 32768:
            mode = self.BLOCK_SPARSE
        else:
            mode = self.BLOCK_SPARSE

        if mode == self.PYTORCH and param_flows is not None and self._pf_planned_store(partition_id, kwargs):
            self._pf_reset(partition_id, param_flows)        # (the PyTorch reference accumulates)
        if mode != self.BLOCK_SPARSE and (self._ext_bw_ele_hook is not None
                                          or self._ext_bw_par_hook is not None
                                          or self._ext_bw_par_sb_hook is not None):
            # The hooks live on the block-sparse CUDA paths only. Every other mode would compute the
            # SHARED-parameter flows and return them as if they were the gated ones.
            raise NotImplementedError(
                f"external sum parameters need the block-sparse backward, but this layer's shape "
                f"selected mode '{mode}' (block_size={self.block_size}, cs_block_size={cs_block_size}, "
                f"batch={batch_size}, num_edges={num_edges})."
            )

        if children is not None and mode != self.BLOCK_SPARSE:
            raise ValueError("`compute_children` takes the block-sparse element-flow kernel (see "
                             "`fuses_children_backward`).")

        if mode == self.BLOCK_SPARSE:
            self._backward_block_sparse(
                node_flows, element_flows, params, node_mars, element_mars, param_flows, 
                nids, cids, pids, pfids, chids, parids, parpids, cs_block_size, 
                partition_id = partition_id, allow_modify_flows = allow_modify_flows,
                propagation_alg = propagation_alg, logspace_flows = logspace_flows, 
                negate_pflows = negate_pflows, accumulate_ch_flows = accumulate_ch_flows, 
                allow_neg_flows = allow_neg_flows, force_use_fp32 = force_use_fp32, 
                pflow_temperature = pflow_temperature, temper_eflow = temper_eflow, runs = runs,
                children = children, **kwargs
            )

        elif mode == self.SPARSE:
            self._backward_sparse(
                node_flows, element_flows, params, node_mars, element_mars, param_flows, 
                nids, cids, pids, pfids, chids, parids, parpids, cs_block_size, 
                partition_id = partition_id, allow_modify_flows = allow_modify_flows,
                propagation_alg = propagation_alg, logspace_flows = logspace_flows, 
                negate_pflows = negate_pflows, accumulate_ch_flows = accumulate_ch_flows, 
                pflow_temperature = pflow_temperature, temper_eflow = temper_eflow, runs = runs, **kwargs
            )

        elif mode == self.PYTORCH:
            assert not allow_modify_flows, "Please set `allow_modify_flows` to False when " \
                                           "using the native PyTorch backward."
            if runs is not None:
                raise NotImplementedError("The PyTorch backward computes whole partitions only.")
            assert abs(pflow_temperature - 1.0) < 1e-6, "`pflow_temperature != 0` not supported with PyTorch backend."
            assert not temper_eflow, "`temper_eflow == True` not supported with PyTorch backend."
            self._backward_pytorch(
                node_flows, element_flows, params, node_mars, 
                element_mars, param_flows, nids, cids, pids, pfids, 
                chids, parids, parpids, cs_block_size,
                propagation_alg = propagation_alg, 
                negate_pflows = negate_pflows, accumulate_ch_flows = accumulate_ch_flows, **kwargs
            )
        else:
            raise ValueError(f"Not supported mode `{mode}`.")

        return None

    def _bk_triton_modify_flow(self, node_flows: torch.Tensor, node_mars: torch.Tensor,
                               nids: torch.Tensor,
                               propagation_alg: str = "LL", **kwargs):
        """
        Replace `node_flows[nids]` with `node_flows[nids].log() - node_mars[nids]`
        """

        num_nblocks = nids.size(0)
        layer_n_nodes = num_nblocks * self.block_size
        batch_size = node_mars.size(1)
        BATCH_SIZE_NP2 = host_next_power_of_2(batch_size)

        # Propagation algorithm
        propagation_alg_id = self.propagation_alg_mapping[propagation_alg]
        propagation_alg_kwargs = self._get_propagation_alg_kwargs(propagation_alg, **kwargs)

        if host_cdiv(layer_n_nodes, self.block_size) <= 4096:

            if BATCH_SIZE_NP2 >= 64 and self.block_size >= 64:
                BLOCK_B = min(2048 // 64, BATCH_SIZE_NP2)
                BLOCK_M = min(4096 // BLOCK_B, self.block_size)
            else:
                BLOCK_B = min(2048, BATCH_SIZE_NP2)
                BLOCK_M = min(2048 // BLOCK_B, self.block_size)

            BLOCK_SIZE_M = self.block_size

            grid = (host_cdiv(batch_size, BLOCK_B), host_cdiv(layer_n_nodes, BLOCK_M))

            bk_nflows._bk_triton_modify_flow_kernel[grid](
                node_flows = node_flows, 
                node_mars = node_mars, 
                nids = nids, 
                batch_size = batch_size, 
                BLOCK_B = BLOCK_B, 
                BLOCK_M = BLOCK_M, 
                BLOCK_SIZE_M = BLOCK_SIZE_M,
                propagation_alg_id = propagation_alg_id,
                **propagation_alg_kwargs
            )

        else:

            BLOCK_B = min(2048, BATCH_SIZE_NP2)
            TILE_SIZE_M = min(4096 // BLOCK_B, host_next_power_of_2(layer_n_nodes))

            BLOCK_SIZE_M = self.block_size

            grid = (host_cdiv(batch_size, BLOCK_B), host_cdiv(layer_n_nodes, TILE_SIZE_M))

            for pid_m_start in range(0, grid[1], 32768):
                pid_m_end = min(pid_m_start + 32768, grid[1])
                block_m_size = pid_m_end - pid_m_start

                curr_grid = (grid[0], block_m_size)

                bk_nflows._bk_triton_large_modify_flow_kernel[grid](
                    node_flows = node_flows,
                    node_mars = node_mars,
                    nids = nids,
                    num_nodes = layer_n_nodes,
                    batch_size = batch_size,
                    BLOCK_B = BLOCK_B,
                    TILE_SIZE_M = TILE_SIZE_M,
                    BLOCK_SIZE_M = BLOCK_SIZE_M,
                    propagation_alg_id = propagation_alg_id,
                    pid_m_offset = pid_m_start,
                    **propagation_alg_kwargs
                )

        return None

    def _backward_block_sparse(self, node_flows: torch.Tensor, element_flows: torch.Tensor, 
                               params: torch.Tensor, node_mars: torch.Tensor, 
                               element_mars: torch.Tensor, param_flows: torch.Tensor, 
                               nids: Optional[torch.Tensor], cids: Optional[torch.Tensor], pids: Optional[torch.Tensor],
                               pfids: Optional[torch.Tensor],
                               chids: Optional[torch.Tensor], parids: Optional[torch.Tensor],
                               parpids: Optional[torch.Tensor],
                               cs_block_size: int,
                               partition_id: int = -1, allow_modify_flows: bool = False, propagation_alg: str = "LL", 
                               logspace_flows: bool = False, negate_pflows: bool = False,
                               accumulate_ch_flows: bool = False,
                               allow_neg_flows: bool = False, force_use_fp32 = False, pflow_temperature: float = 1.0, 
                               temper_eflow: bool = False, runs: Optional[Sequence] = None,
                               children: Optional[torch.Tensor] = None, **kwargs) -> None:
        """
        Back pass of sum layers with block-sparse processing kernel.
        
        Parameters:
        `node_flows`:   [N, B]
        `element_flows: [M, B]
        `params`:       [E]
        `node_mars`:    [N, B]
        `element_mars`: [M, B]
        `param_flows`:  [E]
        `chids`:        [ng]
        `parids`:       [ng, c]
        `parpids`:      [ng, c]
        `runs`:         the rows of `chids` whose element flows to compute, or None for all
        """

        # Flows w.r.t. input elements (product nodes)
        if chids is not None:
            self._backward_block_sparse_ele_flows(
                node_flows, element_flows, params, node_mars, element_mars,
                chids = chids, parids = parids, parpids = parpids, 
                cs_block_size = cs_block_size, 
                partition_id = partition_id, allow_modify_flows = allow_modify_flows,
                propagation_alg = propagation_alg, 
                logspace_flows = logspace_flows, 
                accumulate_ch_flows = accumulate_ch_flows, 
                allow_neg_flows = allow_neg_flows, 
                force_use_fp32 = force_use_fp32, 
                eflow_temperature = pflow_temperature if temper_eflow else 1.0, 
                runs = runs,
                children = children,
                **kwargs
            )

        # Flows w.r.t. parameters
        if param_flows is not None and nids is not None:
            batch_size = node_flows.size(1)
            if batch_size < _BLOCK_SPARSE_PAR_MIN_BATCH or (batch_size < 16 and self._ext_bw_par_hook is not None):
                # See `_BLOCK_SPARSE_PAR_MIN_BATCH`. External (gated) parameterizations keep the sparse
                # path below 16, where their small-batch hook lives.
                self._backward_sparse_par_flows(
                    node_flows, params, node_mars, element_mars, param_flows,
                    nids = nids, cids = cids, pids = pids, pfids = pfids,
                    allow_modify_flows = allow_modify_flows,
                    propagation_alg = propagation_alg,
                    logspace_flows = logspace_flows,
                    negate_pflows = negate_pflows, partition_id = partition_id,
                    pflow_temperature = pflow_temperature, **kwargs
                )
            else:
                self._backward_block_sparse_par_flows(
                    node_flows, params, node_mars, element_mars, param_flows,
                    nids = nids, cids = cids, pids = pids, pfids = pfids,
                    allow_modify_flows = allow_modify_flows,
                    propagation_alg = propagation_alg,
                    logspace_flows = logspace_flows,
                    negate_pflows = negate_pflows,
                    allow_neg_flows = allow_neg_flows,
                    force_use_fp32 = force_use_fp32, partition_id = partition_id,
                    pflow_temperature = pflow_temperature, **kwargs
                )

        return None

    def _ele_tile_family(self, num_edges: int, cs_block_size: int, batch_np2: int):
        """`(TILE_SIZE_K, TILE_SIZE_M, BLOCK_B)` of the element-flow backward's heuristic for a batch tile of
        `batch_np2` (the batch >= 16 regime): the edge tile shrinks as the batch tile grows, within a
        2048-element tile budget."""
        base_size = min(self.block_size, num_edges, batch_np2, 64)
        if base_size >= 64:
            tile_k = min(2048 // 32, num_edges)
        else:
            remainder = 2048 // (base_size ** 2)
            tile_k = min(512, base_size * remainder, num_edges)
        return tile_k, min(2048 // tile_k, cs_block_size), min(2048 // tile_k, batch_np2)

    def _build_ele_parent_tables(self, parids: torch.Tensor, parpids: torch.Tensor, tk: int, num_edges: int):
        """The element-flow backward's walk over parents for an edge tile of `tk`:
        `[parids_start, parids_increment, parpids_start, parpids_increment, ptr_inc_step]`."""
        TILE_SIZE_K = tk
        K_NUM_TILES = num_edges // TILE_SIZE_K

        # Pre-compute pointer increments for `parids` and `parpids`. Edge-tile trim (see
        # `_BLOCK_SPARSE_EDGE_TRIM`): the parent dim maps to `num_edges = parids.size(1) * block_size`;
        # tiles entirely beyond the REAL max parent count are pure padding (contribute 0), so they
        # are dropped. The real count is read off `parids` (padding is a zero suffix -- the dummy
        # parent is 0). Callers recover `K_NUM_TILES` from the increment table's second dimension.
        if _BLOCK_SPARSE_EDGE_TRIM:
            real_max = int((parids != 0).any(dim = 0).sum())
            if real_max > 0:
                K_NUM_TILES = min(K_NUM_TILES, host_cdiv(real_max * self.block_size, TILE_SIZE_K))
        eff_pars = (K_NUM_TILES * TILE_SIZE_K) // self.block_size

        if TILE_SIZE_K < self.block_size:
            ptr_inc_step = 1

            num_rep = self.block_size // TILE_SIZE_K
            parids = (parids[:, :eff_pars, None].repeat(1, 1, num_rep) + \
                torch.arange(0, self.block_size, TILE_SIZE_K, device = parids.device)[None,None,:]).reshape(
                    parids.size(0), K_NUM_TILES, 1)
            parpids = (parpids[:, :eff_pars, None].repeat(1, 1, num_rep) + \
                torch.arange(0, self.block_size, TILE_SIZE_K, device = parpids.device)[None,None,:]).reshape(
                    parpids.size(0), K_NUM_TILES, 1)

        else:
            ptr_inc_step = TILE_SIZE_K // self.block_size

            parids = parids[:, :eff_pars].reshape(parids.size(0), K_NUM_TILES, ptr_inc_step)
            parpids = parpids[:, :eff_pars].reshape(parpids.size(0), K_NUM_TILES, ptr_inc_step)

        parids_start = parids[:,0,:].contiguous()
        parids_increment = torch.cat(
            (parids[:,1:,:] - parids[:,:-1,:], parids[:,0:1,:] * 0),
            dim = 1
        ).contiguous()

        parpids_start = parpids[:,0,:].contiguous()
        parpids_increment = torch.cat(
            (parpids[:,1:,:] - parpids[:,:-1,:], parpids[:,0:1,:] * 0),
            dim = 1
        ).contiguous()

        return [parids_start, parids_increment, parpids_start, parpids_increment, ptr_inc_step]

    def _backward_block_sparse_ele_flows(self, node_flows: torch.Tensor, element_flows: torch.Tensor,
                                         params: torch.Tensor, node_mars: torch.Tensor,
                                         element_mars: torch.Tensor, chids: torch.Tensor, parids: torch.Tensor,
                                         parpids: torch.Tensor, cs_block_size: int,
                                         partition_id: int = -1, allow_modify_flows: bool = False,
                                         propagation_alg: str = "LL", logspace_flows: bool = False, 
                                         accumulate_ch_flows: bool = False, allow_neg_flows: bool = False, 
                                         force_use_fp32: bool = False, eflow_temperature: float = 1.0,
                                         runs: Optional[Sequence] = None, children: Optional[torch.Tensor] = None,
                                         **kwargs) -> None:
        """
        The element flows of a backward partition's child blocks (`chids`), or with `runs` (`(start, end)` ranges of
        its rows) of those rows only, every other row of `element_flows` left as it is. Everything is decided for the
        whole partition -- the kernel, its tables, the tuned choices, timed on the whole partition into scratch --
        and the launches cover the runs' rows: the Triton kernels from their tile offset (`pid_m_offset`) into the
        whole tables, the CUDA ones on views of them.
        """

        assert params.dim() == 1, "Expecting a 1D `params`."

        num_nblocks = chids.size(0)
        layer_n_nodes = num_nblocks * cs_block_size
        num_edges = parids.size(1) * self.block_size
        batch_size = node_flows.size(1)
        BATCH_SIZE_NP2 = host_next_power_of_2(batch_size)

        # Propagation algorithm
        propagation_alg_id = self.propagation_alg_mapping[propagation_alg]
        propagation_alg_kwargs = self._get_propagation_alg_kwargs(propagation_alg, **kwargs)

        # Heuristic to set `TILE_SIZE_M`, `TILE_SIZE_K`, and `BLOCK_B` (`_bk_ele_tiles`; its node tile doubled
        # where `BACKWARD_ELE_FLOW_TUNED` does -- `_doubled_m` below applies the same rule to the candidates)
        TILE_SIZE_K, TILE_SIZE_M, BLOCK_B = self._bk_ele_tiles(num_edges, cs_block_size, batch_size, propagation_alg_id,
                                                               eflow_temperature)
        K_NUM_TILES = num_edges // TILE_SIZE_K

        assert TILE_SIZE_K >= 4, f"`TILE_SIZE_K` should be greater than 4 (but got {TILE_SIZE_K}) in order to use " \
                                  "the block-sparse kernel. This is an internal error of PyJuice. Please consider " \
                                  "checking the kernel dispatching criterions and use the corresponding sparse " \
                                  "kernel instead."

        # A second tile family for the autotuner: the one this heuristic picks for a 16-wide batch tile
        # (`TILE_SIZE_K` 128 where the batch-sized one has 64). Neither family wins everywhere -- MEASURED,
        # element-flow ms at batch 17/32/64/256/512, batch-sized -> 16-wide: 1024-latent HMM layer
        # 0.79/0.80/0.80/0.79/1.04 -> 0.48/0.47/0.48/0.60/0.87; 256-latent untied HMM 0.25/0.31/0.31/0.33/
        # 0.38 -> 0.17/0.16/0.17/0.19/0.30; HCLT-256 0.067/0.071/0.075/0.115/0.180 -> 0.050/0.050/0.058/
        # 0.107/0.188; PD 28x28 0.076 -> 0.084 at batch 64 -- so it is offered, not imposed.
        # Only computed when there is something to tune (`_ele_candidates`); `num_edges_full` because
        # `num_edges` is reassigned to the trimmed width below.
        num_edges_full = num_edges

        def _alt_family():
            if not (batch_size < 16 and self.block_size >= _SMALL_BATCH_MIN_BLOCK_SIZE) and BATCH_SIZE_NP2 > 16:
                alt = self._ele_tile_family(num_edges_full, cs_block_size, 16)
                if alt[0] != TILE_SIZE_K and num_edges_full % alt[0] == 0:
                    return alt
            return None

        def _parent_tables(tk):
            """The `parids` / `parpids` walk for an edge tile of `tk`: start, per-tile increments,
            `ptr_inc_step` and the (trimmed) tile count. Built once per (partition, `tk`)."""
            sig = ("block_sparse", partition_id, tk)
            if sig not in self._cached_bk_parids:
                self._cached_bk_parids[sig] = self._build_ele_parent_tables(parids, parpids, tk, num_edges_full)
            return self._cached_bk_parids[sig]

        signature = ("block_sparse", partition_id, TILE_SIZE_K)
        parids_start, parids_increment, parpids_start, parpids_increment, ptr_inc_step = _parent_tables(TILE_SIZE_K)
        K_NUM_TILES = parids_increment.size(1)   # the (possibly trimmed) tile count
        if signature not in self._cached_bk_ele_cuda:
            # Pre-compute the CUDA fast-path operands: per-tile first parent-node index (`ebase`) and
            # first param offset (`pbase`) = cumsum-reconstruction of the parids / parpids starts +
            # increments. The kernel reads node_*[ebase + e] and mp[pbase + m*BLOCK_SIZE_K + e] over
            # the tile's BK contiguous edges; that contiguity is structural when ptr_inc_step == 1
            # (single param-block group per tile), which is the only layout the CUDA kernel supports.
            def _cumbase(start, incr):
                c = torch.cumsum(incr.to(torch.int64), 1)
                sh = torch.zeros_like(c); sh[:, 1:] = c[:, :-1]
                return (start[:, None, :].to(torch.int64) + sh).contiguous()  # [n_eleblocks, K_NUM_TILES, ptr_inc_step]
            full_ebase, full_pbase = _cumbase(parids_start, parids_increment), _cumbase(parpids_start, parpids_increment)
            ele_ebase = full_ebase[:, :, 0].contiguous()                # [n_eleblocks, K_NUM_TILES]
            ele_pbase = full_pbase[:, :, 0].contiguous()
            ele_cuda_ok = (ptr_inc_step == 1)
            self._cached_bk_ele_cuda[signature] = [ele_ebase, ele_pbase, ele_cuda_ok]
            # The pre-pass copy takes a tile of several parent blocks too (32-node blocks: two a tile), a parameter
            # offset per block -- given the tile's parents are contiguous node rows across them
            _ar = torch.arange(ptr_inc_step, device = ele_ebase.device, dtype = torch.int64) * self.block_size
            pre_ok = ele_cuda_ok or (ptr_inc_step * self.block_size == TILE_SIZE_K
                                     and torch.equal(full_ebase, ele_ebase[:, :, None] + _ar.view(1, 1, -1)))
            self._cached_bk_ele_pre[signature] = [full_pbase.view(full_pbase.size(0), -1), pre_ok]

        # Keep `num_edges` consistent with the (possibly trimmed) tile count: the small-batch CUDA ele
        # backward iterates `edge in [0, num_edges)` off the per-block first child, so it must not run
        # past the trimmed (contiguity-verified) range. The tlmm CUDA / Triton paths use K_NUM_TILES.
        num_edges = K_NUM_TILES * TILE_SIZE_K

        BLOCK_SIZE_M = cs_block_size
        BLOCK_SIZE_K = self.block_size
        allow_modify_flows = 1 if allow_modify_flows else 0

        # Bit-exact tuning: a larger TILE_SIZE_M (element-output tiling only -> identical results)
        # improves throughput in the LL block-sparse-dot regime. See BACKWARD_ELE_FLOW_TUNED.
        def _doubled_m(tm, tk, bb):
            if BACKWARD_ELE_FLOW_TUNED and propagation_alg_id == 0 and abs(eflow_temperature - 1.0) < 1e-6 \
                    and tm >= 16 and tk >= 16 and bb >= 16 and 2 * tm <= cs_block_size:
                return 2 * tm
            return tm

        if TILE_SIZE_M >= 16 and TILE_SIZE_K >= 16 and BLOCK_B >= 16:
            TL_DOT = 1
        else:
            TL_DOT = 0
        # "fp32": the same dots in three TF32 passes (see `_PAR_DOT_IEEE`); unset otherwise, so the other
        # modes launch the kernels exactly as before
        dot_kwargs = _TF32X3_DOT if (force_use_fp32 and TL_DOT) else _NO_KWARGS

        grid = (host_cdiv(batch_size, BLOCK_B), host_cdiv(layer_n_nodes, TILE_SIZE_M))

        # As in the forward, which of the four element-flow kernels runs (tempered or not, dot or
        # csmm2) is decided ONCE from the heuristic config -- they differ numerically -- so the
        # autotuned candidates below cannot flip it. `TL_DOT` is likewise already fixed above.
        ele_tempered = not (abs(eflow_temperature - 1.0) < 1e-6)
        if TILE_SIZE_M >= 8 and TILE_SIZE_K >= 8 and BLOCK_B >= 8:
            ele_kernel = (bk_ele_bsparse._bk_triton_block_sparse_tempered_ele_kernel if ele_tempered
                          else bk_ele_bsparse._bk_triton_block_sparse_ele_kernel)
            ele_floor = 8
        else:
            ele_kernel = (bk_ele_bsparse._bk_triton_block_sparse_tempered_ele_csmm2_kernel if ele_tempered
                          else bk_ele_bsparse._bk_triton_block_sparse_ele_csmm2_kernel)
            ele_floor = 1
        # The two kernel families take different extra arguments.
        ele_extra = dict(node_mars_tempered = kwargs["node_mars_tempered"],
                         eflow_temperature = eflow_temperature) if ele_tempered else \
                    dict(allow_modify_flows = allow_modify_flows,
                         logspace_flows = logspace_flows, allow_neg_flows = allow_neg_flows,
                         propagation_alg_id = propagation_alg_id, **propagation_alg_kwargs)

        # The launches below take the call's tensors (`t`: node_flows, node_mars, element_mars, params) as an argument
        # -- `cur` for this call; a launch plan's launcher (`LaunchPlans`) passes those of the call it replays for, and
        # holds none of this call's (held, a plan would keep the buffers of its first call alive)
        # (`op`: the circuit's bf16 copy of the parameters where the call has one, `_bk_copy` -- the stream kernel's)
        op = self._bk_copy()
        cur = dict(node_flows = node_flows, node_mars = node_mars, element_mars = element_mars, params = params, op = op)

        def _launch_ele(cfg, out, t, first = 0, count = None):
            """The child-node tiles (of `cfg`'s `TILE_SIZE_M`) ``[first, first + count)`` of the whole tables -- all of
            them by default; a child block is `BLOCK_SIZE_M // TILE_SIZE_M` tiles."""
            tk, tm, bb = cfg
            ps, pi, pps, ppi, step = _parent_tables(tk)
            g = (host_cdiv(batch_size, bb), host_cdiv(layer_n_nodes, tm) if count is None else count)
            for pid_m_start in range(0, g[1], 32768):
                curr_grid = (g[0], min(pid_m_start + 32768, g[1]) - pid_m_start)
                ele_kernel[curr_grid](
                    node_flows = t["node_flows"],
                    element_flows = out,
                    element_mars = t["element_mars"],
                    mparams = t["params"],
                    chids = chids,
                    parids_start = ps,
                    parids_increment = pi,
                    parpids_start = pps,
                    parpids_increment = ppi,
                    batch_size = batch_size,
                    ptr_inc_step = step,
                    BLOCK_B = bb,
                    TILE_SIZE_K = tk,
                    K_NUM_TILES = pi.size(1),
                    TILE_SIZE_M = tm,
                    BLOCK_SIZE_M = BLOCK_SIZE_M,
                    BLOCK_SIZE_K = BLOCK_SIZE_K,
                    TL_DOT = TL_DOT,
                    accumulate_ch_flows = accumulate_ch_flows,
                    pid_m_offset = first + pid_m_start,
                    num_stages = 1,
                    **dot_kwargs,
                    **(ele_extra if ele_tempered else dict(ele_extra, node_mars = t["node_mars"]))
                )

        # `TILE_SIZE_M` tiles the child-node outputs and `BLOCK_B` the batch; the parent reduction
        # (and its stabilizer) runs over `TILE_SIZE_K` -- so these candidates only trade per-tile work
        # against program count. That is precisely the question `BACKWARD_ELE_FLOW_TUNED` (double the
        # node tile) and `_SMALL_BATCH_ELE_TILE_M` answer with a constant above; here it is measured
        # instead -- but only once the CUDA fast paths below have declined this layer (see
        # `_tuned_ele_cfg`), for the reason spelled out in the forward: measuring here would perturb the
        # neighbouring {CUDA, Triton} tie. A config is `(TILE_SIZE_K, TILE_SIZE_M, BLOCK_B)`; the list
        # is only built when there is something to tune (`_ele_candidates`), not on every call.
        default_ele_cfg = (TILE_SIZE_K, TILE_SIZE_M, BLOCK_B)

        def _ele_candidates():
            ele_cfgs = [default_ele_cfg]
            for tm in (TILE_SIZE_M // 2, TILE_SIZE_M * 2):
                if ele_floor <= tm <= cs_block_size and (TILE_SIZE_K, tm, BLOCK_B) not in ele_cfgs:
                    ele_cfgs.append((TILE_SIZE_K, tm, BLOCK_B))
            for bb in (BLOCK_B // 2, BLOCK_B * 2):
                if ele_floor <= bb <= BATCH_SIZE_NP2 and (TILE_SIZE_K, TILE_SIZE_M, bb) not in ele_cfgs:
                    ele_cfgs.append((TILE_SIZE_K, TILE_SIZE_M, bb))
            # The other tile family (see `_alt_family` above). Its edge tile differs, so its reduction is
            # grouped differently and agrees with the reference to rounding (~1e-7), like any tuned
            # choice here; it must also keep the kernel and the `TL_DOT` decided above.
            alt_family = _alt_family()
            if alt_family is not None:
                tk, tm, bb = alt_family
                tm = _doubled_m(tm, tk, bb)
                if min(tk, tm, bb) >= (16 if TL_DOT else ele_floor) and tm <= cs_block_size:
                    ele_cfgs.append((tk, tm, bb))
            return ele_cfgs

        ele_key = (ele_kernel, self.block_size, cs_block_size, TILE_SIZE_K, K_NUM_TILES,
                   ptr_inc_step, batch_size, num_nblocks, TL_DOT, bool(dot_kwargs), accumulate_ch_flows,
                   allow_modify_flows, logspace_flows, allow_neg_flows, propagation_alg_id,
                   params.dtype, default_ele_cfg)

        def _tuned_ele_cfg(element_flows, t):
            cfg = autotune.cached(ele_key)
            if cfg is not None:
                return cfg
            ele_cfgs = _ele_candidates()
            # `accumulate_ch_flows` makes `element_flows` read-accumulate-write, so the timing runs
            # must go to a scratch buffer; otherwise the kernel overwrites it with the values it is
            # about to write for real anyway and can be timed in place -- but for a launch of some
            # rows (`runs`), which must leave the others as they are: it times the whole partition on
            # scratch.
            if not autotune.should_tune(ele_key, len(ele_cfgs)):
                return default_ele_cfg                 # `pick` would decline; do not allocate for it
            on_scratch = accumulate_ch_flows or runs is not None
            out = element_flows if not on_scratch else autotune.scratch_like(element_flows)
            if out is None:
                return default_ele_cfg                 # no scratch -> leave this launch untuned
            return autotune.pick(ele_key, ele_cfgs, lambda c: _launch_ele(c, out, t))

        # An external parameterization owns this computation. ONE interception for every regime: it is
        # handed the operands of all of them -- the per-tile tables the CuTe kernel wants, the general
        # `parids` walk a Triton kernel wants, and the shapes -- and picks among whichever of its own
        # kernels apply, by measuring. Deliberately BEFORE the CuTe guard below: which kernel is fastest
        # is not the same question as which regime this layer happens to fall in, and the ungated
        # autotuner already demonstrates that (it prefers Triton to its own CuTe kernel at some shapes).
        # The child elements' values formed in the kernel (`compute_children`): the fused copy of the element-flow
        # kernel, on the tiles the whole partition's launch tuned (timed on the original kernel into scratch), never
        # the CUDA gates -- their kernels read `element_mars`, which may be stale here
        if children is not None:
            if not (ele_kernel is bk_ele_bsparse._bk_triton_block_sparse_ele_kernel and propagation_alg_id == 0
                    and self._ext_bw_ele_hook is None):
                raise ValueError("`compute_children` takes the plain block-sparse element-flow kernel (see "
                                 "`fuses_children_backward`).")
            cfg = _tuned_ele_cfg(element_flows, cur)
            tk, tm, bb = cfg
            ps, pi, pps, ppi, step = _parent_tables(tk)
            table, first_row = children
            per = BLOCK_SIZE_M // tm
            spans = [(0, host_cdiv(layer_n_nodes, tm))] if runs is None else [(a * per, (b - a) * per) for a, b in runs]
            for first, count in spans:
                for pid_m_start in range(0, count, 32768):
                    bk_ele_fused._bk_triton_block_sparse_ele_fused_kernel[
                            (host_cdiv(batch_size, bb), min(pid_m_start + 32768, count) - pid_m_start)](
                        node_flows, element_flows, node_mars, params, chids, ps, pi, pps, ppi, table, first_row,
                        batch_size = batch_size, ptr_inc_step = step, allow_modify_flows = allow_modify_flows,
                        logspace_flows = logspace_flows, BLOCK_B = bb, TILE_SIZE_K = tk, K_NUM_TILES = pi.size(1),
                        TILE_SIZE_M = tm, BLOCK_SIZE_M = BLOCK_SIZE_M, BLOCK_SIZE_K = BLOCK_SIZE_K,
                        K_CH = table.size(1), TL_DOT = TL_DOT, accumulate_ch_flows = accumulate_ch_flows,
                        allow_neg_flows = allow_neg_flows, pid_m_offset = first + pid_m_start, num_stages = 1,
                        **dot_kwargs)
            return None

        if self._ext_bw_ele_hook is not None:
            if runs is not None:
                raise ValueError("An external parameterization's element-flow backward computes whole partitions.")
            if not (propagation_alg_id == 0 and abs(eflow_temperature - 1.0) < 1e-6
                    and allow_modify_flows == 0 and logspace_flows and not allow_neg_flows
                    and not accumulate_ch_flows and not force_use_fp32):
                raise NotImplementedError(
                    "external sum parameters need the plain LL element-flow regime (log-space flows, "
                    "no tempering, and allow_modify_flows / allow_neg_flows / "
                    "accumulate_ch_flows off)."
                )
            ele_ebase, ele_pbase, ele_cuda_ok = self._cached_bk_ele_cuda[signature]
            static = dict(
                chids = chids,
                ele_ebase = ele_ebase, ele_pbase = ele_pbase, ele_cuda_ok = ele_cuda_ok,
                # (the 8-parameter loads of a CUDA kernel reading `ele_pbase` -- `_cuda_param_loads_aligned`)
                ele_loads_aligned = self._cuda_param_loads_aligned(params, ("ele", signature), ele_pbase,
                                                                   self.block_size),
                parids_start = parids_start, parids_increment = parids_increment,
                parpids_start = parpids_start, parpids_increment = parpids_increment,
                ptr_inc_step = ptr_inc_step, batch_size = batch_size, block_size = self.block_size,
                cs_block_size = cs_block_size, num_edges = num_edges, signature = signature,
                BLOCK_B = BLOCK_B, TILE_SIZE_K = TILE_SIZE_K, K_NUM_TILES = K_NUM_TILES,
                TILE_SIZE_M = TILE_SIZE_M, TL_DOT = TL_DOT, grid = grid, partition_id = partition_id,
            )

            def _hook(node_flows, element_flows, node_mars, element_mars, params, param_flows, static = static):
                # (the hook installed for THIS call: the parameterization's `pre_backward_layer` sets it each backward;
                # `op` the call's bf16 copy of the parameters, or None -- `_bk_copy`)
                self._ext_bw_ele_hook(dict(static, element_flows = element_flows, element_mars = element_mars,
                                           node_flows = node_flows, node_mars = node_mars, params = params,
                                           op = self._bk_copy()))

            LaunchPlans.add(_hook)
            _hook(node_flows, element_flows, node_mars, element_mars, params, None)
            return None

        # Optional CUDA (CuTe/fp16/TMA) fast path for the element-flow backward `tlmm` regime. It is
        # numerically equivalent to the Triton ele kernel (fp16 dot + fp32 accumulate; ~1.07e-3
        # log-space) and only valid here: LL, logspace flows, allow_modify_flows / allow_neg_flows /
        # accumulate_ch_flows all off, no tempering, the bf16/fp16 dot regime
        # (TL_DOT, not force_use_fp32), TILE_SIZE_K == 64, ptr_inc_step == 1 (contiguous layout),
        # block_size % 128 == 0, batch % 64 == 0, and a TMA-capable GPU with CUTLASS. The best of
        # {CUDA, Triton} is autotuned once per (signature, batch) -- INTO A SCRATCH buffer, never the
        # live element_flows (which is read-accumulate-write when accumulate_ch_flows is on) -- and
        # cached. Otherwise it falls through to the Triton launch below.
        # The plain and pipelined kernels take child blocks of 128 rows; the pre-pass copy has tile shapes of its own
        # (`ele_prepass_valid_configs`: 32-node blocks among them, an HCLT's, which the Triton kernel alone took)
        ele_pre_cfgs = (cuda_kernels.ele_prepass_valid_configs(cs_block_size, batch_size)
                        if BACKWARD_ELE_FLOW_CUDA and cuda_kernels.ele_prepass_is_available() else [])
        ele_plain_ok = cs_block_size % 128 == 0
        if (BACKWARD_ELE_FLOW_CUDA and propagation_alg_id == 0 and abs(eflow_temperature - 1.0) < 1e-6
                and allow_modify_flows == 0 and logspace_flows and not allow_neg_flows
                and not accumulate_ch_flows and not force_use_fp32
                and TILE_SIZE_K == 64 and num_edges % TILE_SIZE_K == 0
                and (ele_plain_ok or ele_pre_cfgs) and batch_size % 64 == 0
                and node_flows.is_cuda and cuda_kernels.ele_is_available()):
            ele_ebase, ele_pbase, ele_cuda_ok = self._cached_bk_ele_cuda[signature]
            pre_pbase, pre_ok = self._cached_bk_ele_pre[signature]
            ele_plain_ok = ele_plain_ok and ele_cuda_ok
            ele_pre_cfgs = ele_pre_cfgs if pre_ok else []
            # (the stream copy, c/ele_backward_sum_stream.cu: bf16 parameters -- or the call's bf16 copy of fp32 ones,
            # `op` --, the pre-pass kernel's tables)
            ele_groups = (self._row_groups(signature, ele_ebase, "eleg")
                          if pre_ok and (params.dtype == torch.bfloat16 or op is not None)
                          and cuda_kernels.ele_stream_is_available() else None)
            # (the pre-pass kernel beside it takes the runs its grouped tiles cannot)
            ele_stream_arms = (cuda_kernels.ele_stream_arms(cs_block_size, batch_size, self.block_size, K_NUM_TILES,
                                                            chids.numel(), ele_groups[2])
                               if ele_groups is not None and ele_pre_cfgs else [])
            if ((ele_plain_ok or ele_pre_cfgs or ele_stream_arms)
                    and self._cuda_param_loads_aligned(params, ("ele", signature), pre_pbase, self.block_size)):
                ele_tiles = self._tile_index("ele", signature, ele_ebase) if ele_pre_cfgs else None

                def _cuda_ele(tgt, t):
                    cuda_kernels.ele_backward_sum(
                        tgt, t["element_mars"], t["node_flows"], t["node_mars"], t["params"], chids, ele_ebase,
                        ele_pbase, batch_size, self.block_size, cs_block_size, K_NUM_TILES)

                def _triton_ele(tgt):
                    _launch_ele(default_ele_cfg, tgt, cur)

                # The warp-specialized copy of the kernel (c/ele_backward_sum_pipelined.cu, bit-identical: producer
                # warps stream the operands a tile ahead of the MMA warps) as a third arm -- MEASURED on HCLT-1024's
                # widest layer: 0.70 against 0.83 ms at B 128, 0.55 against 0.60 at B 64
                def _cuda_ele_pipe(tgt, t, a = None, b = None):
                    cuda_kernels.ele_backward_sum_pipelined(
                        tgt, t["element_mars"], t["node_flows"], t["node_mars"], t["params"], chids[a:b],
                        ele_ebase[a:b], ele_pbase[a:b], batch_size, self.block_size, cs_block_size, K_NUM_TILES)

                # The pre-pass copy (c/ele_backward_sum_prepass.cu, bit-identical: the parents' log ratios' maxima and
                # exponentials once per element block, then a streaming kernel over the parameter tiles), its configs as
                # more arms -- MEASURED, bf16 params: HMM-1024 at B 64 22.5 against the pipelined kernel's 46.4 us;
                # HCLT-1024's largest partition at B 128 541 against 570
                def _cuda_ele_prepass(tgt, c, t, a = None, b = None):
                    # (a launch over some element blocks: the shared tiles whole, their index sliced; unshared, the
                    # run's own tiles -- a tile per (block, parent tile), flat)
                    cuda_kernels.ele_backward_sum_prepass(
                        tgt, t["element_mars"], t["node_flows"], t["node_mars"], t["params"], chids[a:b],
                        ele_tiles[0] if ele_tiles[2] else ele_tiles[0].view(-1, K_NUM_TILES)[a:b].reshape(-1),
                        ele_tiles[1][a:b], pre_pbase[a:b], batch_size, self.block_size, cs_block_size, K_NUM_TILES, c,
                        ele_tiles[2])

                def _cuda_ele_stream(tgt, c, t, a = None, b = None, groups = None):
                    # (a launch over some element blocks: the run's own groups -- its blocks' rows of ebase)
                    if a is None:
                        groups = ele_groups
                    elif groups is None:
                        groups = cuda_kernels.row_groups(ele_ebase[a:b])
                    cuda_kernels.ele_backward_sum_stream(
                        tgt, t["element_mars"], t["node_flows"], t["node_mars"], t["params"] if t["op"] is None else t["op"],
                        chids[a:b], ele_ebase[a:b], pre_pbase[a:b], groups, batch_size, self.block_size, cs_block_size,
                        K_NUM_TILES, c)

                # (keyed on the parameters' dtype too, as the small-batch choice is: the arms depend on it -- the stream
                # copy takes bf16 parameters alone -- and one circuit runs both, SGD's renormalization on the fp32
                # master copy of bf16 parameters, where a cached stream arm met no row groups; and on whether the call
                # has the bf16 copy of fp32 ones, on which the stream copy is offered)
                choice_key = (signature, batch_size, params.dtype, op is not None)
                choice = self._cached_bk_ele_choice.get(choice_key)
                if choice is None:
                    # autotune into a SCRATCH clone (corruption-safe); the live element_flows is
                    # touched only by the single real run below.
                    if (self._bk_ele_scratch is None or self._bk_ele_scratch.shape != element_flows.shape
                            or self._bk_ele_scratch.dtype != element_flows.dtype):
                        self._bk_ele_scratch = torch.empty_like(element_flows)
                    scr = self._bk_ele_scratch
                    cands = [(("triton", -1), (lambda: _triton_ele(scr)))]
                    if ele_plain_ok:
                        cands.append((("cuda", 0), (lambda: _cuda_ele(scr, cur))))
                        if cuda_kernels.ele_pipe_is_available():
                            cands.append((("cuda_pipe", 0), (lambda: _cuda_ele_pipe(scr, cur))))
                    # (the pre-pass configs and, where the grid is small, their split-K ranges: `ele_prepass_arms`)
                    cands += [(("cuda_prepass", c), autotune.charged(lambda c=c: _cuda_ele_prepass(scr, c, cur),
                                                                    autotune.LAUNCH_S if c >> 8 else 0.0))
                              for c in (cuda_kernels.ele_prepass_arms(cs_block_size, batch_size, K_NUM_TILES,
                                                                      chids.numel()) if ele_pre_cfgs else [])]
                    # the stream copy's configs and splits, each charged its two extra launches
                    cands += [(("cuda_stream", c), autotune.charged(lambda c=c: _cuda_ele_stream(scr, c, cur),
                                                                   2 * autotune.LAUNCH_S))
                              for c in ele_stream_arms]
                    choice = autotune.best_of(cands) or ("triton", -1)
                    self._cached_bk_ele_choice[choice_key] = choice
                # (whether this partition's element flows settled on the whole-partition stream kernel, which a
                # backward with the product layer below fused takes: `_stream_fusion_bk`)
                stream_parts = self.__dict__.setdefault("_bk_stream_parts", {}).setdefault(
                    (batch_size, params.dtype, op is not None), {})
                ready = (choice[0] == "cuda_stream" and runs is None and cuda_kernels.ele_stream_fused_is_available())
                if stream_parts.get(partition_id) != ready:
                    stream_parts[partition_id] = ready
                    self.__dict__.pop("_bk_fusion_ready_", None)
                if self.__dict__.get("_bk_stream_children") is not None and not stream_parts[partition_id]:
                    raise ValueError("`stream_children`: this partition's element flows did not settle on the stream "
                                     "kernel (see `_stream_fusion_bk`).")
                if choice[0] in ("cuda", "cuda_pipe", "cuda_prepass", "cuda_stream"):
                    if runs is None:
                        kind, c = choice

                        def _ele(node_flows, element_flows, node_mars, element_mars, params, param_flows):
                            t = dict(node_flows = node_flows, node_mars = node_mars, element_mars = element_mars,
                                     params = params, op = self._bk_copy())
                            if kind == "cuda_pipe":
                                _cuda_ele_pipe(element_flows, t)
                            elif kind == "cuda_prepass":
                                _cuda_ele_prepass(element_flows, c, t)
                            elif kind == "cuda_stream":
                                sc = self.__dict__.get("_bk_stream_children")
                                if sc is None:
                                    _cuda_ele_stream(element_flows, c, t)
                                else:                    # (the product layer below fused: its children's node flows)
                                    cuda_kernels.ele_backward_sum_stream_fused(
                                        node_flows, node_mars, sc, params if t["op"] is None else t["op"], chids,
                                        ele_ebase, pre_pbase, ele_groups, batch_size, self.block_size, cs_block_size,
                                        K_NUM_TILES, c)
                            else:
                                _cuda_ele(element_flows, t)

                        LaunchPlans.add(_ele)
                        _ele(node_flows, element_flows, node_mars, element_mars, params, None)
                    elif choice[0] == "cuda_pipe":
                        for a, b in runs:
                            _cuda_ele_pipe(element_flows, cur, a, b)
                    elif choice[0] == "cuda_prepass":
                        for a, b in runs:
                            _cuda_ele_prepass(element_flows, choice[1], cur, a, b)
                    elif choice[0] == "cuda_stream":
                        for a, b in runs:
                            groups = cuda_kernels.row_groups(ele_ebase[a:b])
                            if cuda_kernels.ele_stream_run_fits(choice[1], cs_block_size, b - a, groups[2]):
                                _cuda_ele_stream(element_flows, choice[1], cur, a, b, groups)
                            else:                        # (a run too short for the partition's grouped tiles)
                                _cuda_ele_prepass(element_flows, ele_pre_cfgs[0], cur, a, b)
                    else:
                        for a, b in runs:                    # (views of the tables: the grid comes from them)
                            cuda_kernels.ele_backward_sum(
                                element_flows, element_mars, node_flows, node_mars, params, chids[a:b],
                                ele_ebase[a:b], ele_pbase[a:b], batch_size, self.block_size, cs_block_size,
                                K_NUM_TILES)
                    return None
                # choice == ("triton", -1): fall through to the Triton launch below
        if self.__dict__.get("_bk_stream_children") is not None:
            raise ValueError("`stream_children`: this partition's element flows take no stream kernel (see "
                             "`_stream_fusion_bk`).")

        # Small-batch (batch < 64) CUDA element-flow backwards, autotuned against the Triton launch that would run on
        # fall-through, INTO A SCRATCH buffer (corruption-safe: the live element_flows is touched only by the single
        # real run below), used only where one wins. Gated to LL, no tempering, contiguous layout, and
        # allow_modify_flows / allow_neg_flows / accumulate_ch_flows off.
        #   * ("cuda", WARPS cfg), batch < 16: the plain-CUDA kernel giving each child node its own warp, streaming its
        #     flows from global -- no shared staging, no barrier (a component ablation showed the staged variant spent
        #     ~88% of its time in that barrier); numerically equivalent ~3e-6. It re-reads every parent's flows per
        #     child: the batch-1 kernel (HMM-4096 layer: batch 1 37 us, 4 70, 8 189).
        #   * ("cuda_mma", cfg | split << 8): the tensor-core copy (c/smallbatch_ele_backward_mma.cu: a child tile x a
        #     batch tile x a range of 64-parent tiles per block, bf16 operands, the ranges merged by a dependent
        #     launch) on 64-parent tile tables -- the layer's own where its tile is 64, else built for 64; the fp16 /
        #     bf16 dot regime of the other CUDA element kernels (not "fp32" precision) and the parameter bases
        #     aligned for its 16-byte loads. HMM-4096 layer, bf16: batch 4 Triton ~67 -> 21 us, 16 ~60 -> 27.
        if (BACKWARD_ELE_FLOW_CUDA and batch_size < 64 and self.block_size >= _SMALL_BATCH_MIN_BLOCK_SIZE
                and propagation_alg_id == 0 and abs(eflow_temperature - 1.0) < 1e-6
                and allow_modify_flows == 0 and logspace_flows and not allow_neg_flows
                and not accumulate_ch_flows and not force_use_fp32 and node_flows.is_cuda):
            sb_ok = False
            if (batch_size < 16 and num_edges % TILE_SIZE_K == 0 and cs_block_size % 32 == 0
                    and cuda_kernels.smallbatch_ele_is_available()):
                sb = self._cached_bk_ele_sb.get(signature)
                if sb is None:
                    # The kernel takes the cached per-tile ebase / pbase tables themselves (a tile's first parent and
                    # first parameter), so it needs only what `cuda_ok` already states: one parameter-block group per
                    # tile. (It used to take one base per node block and require the tiles to chain across the whole
                    # row, which no layer of more than one parent block satisfies -- it never ran on an HMM-4096.)
                    ele_ebase, ele_pbase, cuda_ok = self._cached_bk_ele_cuda[signature]
                    sb = (ele_ebase.contiguous(), ele_pbase.contiguous(), bool(cuda_ok))
                    self._cached_bk_ele_sb[signature] = sb
                sb_ebase, sb_pbase, sb_ok = sb
            # The tensor-core copy's tables: 64-parent tiles of contiguous parent rows over one parameter block, or two
            # of 32 (an HCLT's) -- the layer's own where its tile is 64, else built for 64; with the element blocks'
            # grouping (`row_groups`: blocks sharing their parents). Built at the first use, cached; None where the
            # kernel does not apply (or its 16-byte parameter loads would be misaligned).
            def _mma_tables():
                if not (self.block_size % 8 == 0 and num_edges_full >= 64 and num_edges_full % 64 == 0
                        and cs_block_size % 8 == 0 and cuda_kernels.smallbatch_ele_mma_is_available()):
                    return None
                sig64 = ("block_sparse", partition_id, 64)
                mma = self._cached_bk_ele_mma.get(sig64)
                if mma is None:
                    if TILE_SIZE_K == 64:
                        e64 = self._cached_bk_ele_cuda[signature][0]
                        full_p, pre_ok = self._cached_bk_ele_pre[signature]
                        pinc, k64 = ptr_inc_step, K_NUM_TILES
                        ok = pinc == 1 or (pinc == 2 and pre_ok)
                    else:
                        ps, pi, pps, ppi, pinc = _parent_tables(64)
                        def _cumbase(start, incr):
                            c = torch.cumsum(incr.to(torch.int64), 1)
                            sh = torch.zeros_like(c); sh[:, 1:] = c[:, :-1]
                            return (start[:, None, :].to(torch.int64) + sh).contiguous()   # [n, K, pinc]
                        full_e, full_pp = _cumbase(ps, pi), _cumbase(pps, ppi)
                        e64, k64 = full_e[:, :, 0].contiguous(), pi.size(1)
                        full_p = full_pp.view(full_pp.size(0), -1)
                        ok = pinc == 1 or (pinc == 2 and bool(torch.equal(full_e[:, :, 1], full_e[:, :, 0] + self.block_size)))
                    ok = ok and pinc * self.block_size >= 64 and (pinc == 1 or pinc * self.block_size == 64)
                    grouped = (self._row_groups(sig64, e64, "sbele")[2] if ok and e64.size(0) > 1 else 1)
                    mma = self._cached_bk_ele_mma[sig64] = (e64.contiguous(), full_p.contiguous(), int(pinc), bool(ok),
                                                            k64 * 64, grouped)
                if not (mma[3] and self._cuda_param_loads_aligned(params, ("ele_sb_mma", sig64), mma[1], self.block_size)):
                    return None
                return mma

            choice_key = (signature, batch_size, "sb", params.dtype)   # (a choice must not outlive `set_param_dtype`)
            choice = self._cached_bk_ele_choice.get(choice_key)
            mma = _mma_tables() if (choice is None or choice[0] == "cuda_mma") else None
            if choice is not None and choice[0] == "cuda_mma" and mma is None:
                choice = ("triton", -1)                          # (defensive: its tables no longer apply)
            mma_arms = (cuda_kernels.smallbatch_ele_mma_arms(cs_block_size, self.block_size, batch_size, mma[4],
                                                             chids.numel(), mma[5])
                        if (mma is not None and choice is None) else [])
            if sb_ok or mma_arms or (choice is not None and choice[0] != "triton"):
                n_sb_cfg = len(cuda_kernels.smallbatch_ele_configs()) if sb_ok else 0

                def _cuda_ele_sb(tgt, c, t):
                    cuda_kernels.smallbatch_ele_backward_sum(
                        tgt, t["element_mars"], t["node_flows"], t["node_mars"], t["params"], chids, sb_ebase,
                        sb_pbase, batch_size, self.block_size, cs_block_size, num_edges, TILE_SIZE_K, c)

                def _mma_scratch(code):
                    n = cuda_kernels.smallbatch_ele_mma_scratch(code, batch_size, cs_block_size, chids.numel())
                    buf = self._cached_bk_ele_mma_scratch.get(signature)
                    if n and (buf is None or buf.numel() < n or buf.device != node_flows.device):
                        buf = self._cached_bk_ele_mma_scratch[signature] = torch.empty(n, device = node_flows.device)
                    return buf

                def _cuda_ele_mma(tgt, code, t, a = None, b = None):
                    cuda_kernels.smallbatch_ele_backward_sum_mma(
                        tgt, t["element_mars"], t["node_flows"], t["node_mars"], t["params"], chids[a:b],
                        mma[0][a:b], mma[1][a:b], batch_size, self.block_size, cs_block_size, mma[4], code,
                        _mma_scratch(code), mma[2])

                # Compare against the Triton launch that would actually run on fall-through (the
                # tuned config and the kernel `ele_kernel` selects), not a hard-coded csmm2 one.
                def _triton_ele_sb(tgt):
                    _launch_ele(default_ele_cfg, tgt, cur)

                if choice is None:
                    # autotune into a SCRATCH clone (corruption-safe); the live element_flows is
                    # touched only by the single real run below.
                    if (self._bk_ele_scratch is None or self._bk_ele_scratch.shape != element_flows.shape
                            or self._bk_ele_scratch.dtype != element_flows.dtype):
                        self._bk_ele_scratch = torch.empty_like(element_flows)
                    scr = self._bk_ele_scratch
                    cands = [(("triton", -1), (lambda: _triton_ele_sb(scr)))]
                    cands += [(("cuda", c), (lambda c = c: _cuda_ele_sb(scr, c, cur))) for c in range(n_sb_cfg)]
                    # (a split arm's merge is a second launch: charged its host time in the trial)
                    cands += [(("cuda_mma", c), autotune.charged(lambda c = c: _cuda_ele_mma(scr, c, cur),
                                                                 autotune.LAUNCH_S if c >> 8 > 1 else 0.0))
                              for c in mma_arms]
                    choice = autotune.best_of(cands) or ("triton", -1)
                    self._cached_bk_ele_choice[choice_key] = choice
                if choice[0] in ("cuda", "cuda_mma"):
                    if runs is None:
                        c = choice[1]
                        if choice[0] == "cuda":
                            def _ele_sb(node_flows, element_flows, node_mars, element_mars, params, param_flows):
                                _cuda_ele_sb(element_flows, c, dict(node_flows = node_flows, node_mars = node_mars,
                                                                    element_mars = element_mars, params = params))
                        else:
                            def _ele_sb(node_flows, element_flows, node_mars, element_mars, params, param_flows):
                                _cuda_ele_mma(element_flows, c, dict(node_flows = node_flows, node_mars = node_mars,
                                                                     element_mars = element_mars, params = params))

                        LaunchPlans.add(_ele_sb)
                        _ele_sb(node_flows, element_flows, node_mars, element_mars, params, None)
                    elif choice[0] == "cuda":
                        for a, b in runs:
                            cuda_kernels.smallbatch_ele_backward_sum(
                                element_flows, element_mars, node_flows, node_mars, params, chids[a:b],
                                sb_ebase[a:b], sb_pbase[a:b], batch_size, self.block_size, cs_block_size,
                                num_edges, TILE_SIZE_K, choice[1])
                    else:
                        g = cuda_kernels.smallbatch_ele_mma_rows(choice[1], cs_block_size)
                        for a, b in runs:
                            if a % g or b % g:                   # (a run that splits a grouped tile's blocks: Triton)
                                cfg = _tuned_ele_cfg(element_flows, cur)
                                per = BLOCK_SIZE_M // cfg[1]
                                _launch_ele(cfg, element_flows, cur, a * per, (b - a) * per)
                            else:
                                _cuda_ele_mma(element_flows, choice[1], cur, a, b)
                    return None
                # choice == ("triton", -1): fall through to the Triton launch below

        if runs is None:
            def _ele_triton(node_flows, element_flows, node_mars, element_mars, params, param_flows):
                t = dict(node_flows = node_flows, node_mars = node_mars, element_mars = element_mars, params = params)
                _launch_ele(_tuned_ele_cfg(element_flows, t), element_flows, t)

            LaunchPlans.add(_ele_triton)
            _ele_triton(node_flows, element_flows, node_mars, element_mars, params, None)
        else:
            cfg = _tuned_ele_cfg(element_flows, cur)
            per = BLOCK_SIZE_M // cfg[1]                     # child-node tiles per row
            for a, b in runs:
                _launch_ele(cfg, element_flows, cur, a * per, (b - a) * per)

        return None

    def _par_flow_collision_free(self, pfids: torch.Tensor) -> bool:
        """
        Whether the parameter-flow writes of this partition are collision-free, i.e. no two
        programs accumulate into the same `param_flows` slot. The kernel writes the block of
        `block_size` slots `[pfid, pfid + block_size)` for each `pfid` in `pfids`; these are
        disjoint iff all `pfids` are distinct and spaced at least `block_size` apart. When true,
        the non-atomic read-add-store kernel variant is bit-exact; otherwise the atomic kernel is
        required (e.g. tied parameter flows). Computed once per `pfids` tensor and cached.
        """
        if not hasattr(self, "_par_collision_free_cache"):
            self._par_collision_free_cache = dict()
        key = id(pfids)
        if key not in self._par_collision_free_cache:
            flat = pfids.reshape(-1)
            if flat.numel() <= 1:
                collision_free = True
            else:
                sorted_ids = torch.unique(flat, sorted = True)
                collision_free = bool(sorted_ids.numel() == flat.numel()) and \
                    bool((sorted_ids[1:] - sorted_ids[:-1] >= self.block_size).all().item())
            self._par_collision_free_cache[key] = collision_free
        return self._par_collision_free_cache[key]

    def _par_tile_sizes(self, batch_size: int, num_edges: int, propagation_alg_id: int):
        """`(TILE_SIZE_M, TILE_SIZE_K, TILE_SIZE_B)` of the block-sparse parameter-flow kernels for a partition of
        `num_edges` edges at `batch_size` -- the heuristic the dispatch applies (and `param_flow_slot_plan` predicts)."""
        BATCH_SIZE_NP2 = host_next_power_of_2(batch_size)
        base_size = min(self.block_size, num_edges, BATCH_SIZE_NP2)
        if base_size >= 64:
            TILE_SIZE_B = min(2048 // 32, BATCH_SIZE_NP2)
        else:
            remainder = 2048 // (base_size ** 2)
            TILE_SIZE_B = min(2048 // remainder, base_size * remainder, BATCH_SIZE_NP2)
        TILE_SIZE_M = min(2048 // TILE_SIZE_B, self.block_size)
        TILE_SIZE_K = min(2048 // TILE_SIZE_B, num_edges)
        if propagation_alg_id == 1:
            # The kernel will stall if the tile sizes are too large
            TILE_SIZE_M = min(TILE_SIZE_M, 16)
            TILE_SIZE_K = min(TILE_SIZE_K, 16)
            TILE_SIZE_B = min(TILE_SIZE_B, 16)
        return TILE_SIZE_M, TILE_SIZE_K, TILE_SIZE_B

    def param_flow_slot_ranges(self, partition_id: int) -> np.ndarray:
        """The `param_flows` slots a parameter-flow partition (a forward one) writes, as sorted disjoint `[start, end)`
        ranges (int64 [n, 2], host): every real edge block (child row not 0) writes the `block_size` slots from its
        `pfids` entry. Computed once per partition."""
        cache = self.__dict__.setdefault("_pf_slot_ranges", {})
        ranges = cache.get(partition_id)
        if ranges is None:
            pfids, cids = self.partitioned_pfids[partition_id], self.partitioned_cids[partition_id]
            starts = torch.unique(pfids[cids != 0]).cpu().numpy().astype(np.int64)
            ranges = _merge_ranges(np.stack([starts, starts + self.block_size], axis = 1)) if starts.size else \
                np.zeros((0, 2), dtype = np.int64)
            cache[partition_id] = ranges
        return ranges

    def _pf_planned_store(self, partition_id: int, kwargs) -> bool:
        """Whether the circuit's plan for this pass (`pf_store_first` given, `_pf_store_flags` set) left this
        partition's slots un-reset for its kernel to store."""
        return bool(kwargs.get("pf_store_first", False)) and \
            bool(self.__dict__.get("_pf_store_flags", {}).get(partition_id, False))

    def _pf_reset(self, partition_id: int, param_flows: torch.Tensor) -> None:
        """The safety net of the plan: a path that ACCUMULATES into slots the plan expected stored resets them first
        (the plan predicts the dispatch; a prediction a path does not honour costs this reset, never correctness)."""
        for a, b in self.param_flow_slot_ranges(partition_id).tolist():
            param_flows[a:b].zero_()
        self.__dict__["_pf_fallback_resets"] = self.__dict__.get("_pf_fallback_resets", 0) + 1

    def param_flow_slot_plan(self, batch_size: int, pflow_temperature: float, propagation_alg: str, defer: bool,
                             mode = None):
        """Per parameter-flow partition -- the forward's (`partitioned_pfids`: the parameter flows are computed over
        them, `backward`) -- `(ranges, capable)`: the slots it writes (`param_flow_slot_ranges`) and whether its
        kernel can STORE them -- the pass's first writer of a slot then folds the buffer's reset into its write, and
        the circuit zeroes only what no storing writer covers (`TensorCircuit._plan_param_flow_stores`). Capable: the
        block-sparse regime (batch at least `_BLOCK_SPARSE_PAR_MIN_BATCH`; 16 with an external hook, which keeps the
        small-batch path), no external-parameter hook (its kernels accumulate), untempered flows, tiles of 8 or more
        (the dot kernels; csmm2 adds atomically), collision-free slots (the read-add-store kernel, or the CUDA kernel's
        store mode) and, for a layer with tied nodes, no deferral (a deferred tied group's flush adds at the end of the
        pass). The same conditions
        the dispatch applies, so a partition told to store runs a storing kernel; a path it mispredicts resets the slots
        itself (`_pf_reset`). An external-parameter layer's partitions (its hooks accumulate) and a backward forced to
        another `mode` are never capable."""
        out = []
        alg_id = self.propagation_alg_mapping[propagation_alg]
        if getattr(self, "parameterization", None) is not None or (mode is not None and mode != "block_sparse"):
            return [(self.param_flow_slot_ranges(p), False) for p in range(self.num_fw_partitions)]
        for partition_id in range(self.num_fw_partitions):
            ranges = self.param_flow_slot_ranges(partition_id)
            nids, cids, pids, pfids = (self.partitioned_nids[partition_id], self.partitioned_cids[partition_id],
                                       self.partitioned_pids[partition_id], self.partitioned_pfids[partition_id])
            num_edges = cids.size(1)
            ext = (self._ext_bw_par_hook is not None or self._ext_bw_par_triton_hook is not None
                   or self._ext_bw_par_sb_hook is not None)
            capable = (not ext and batch_size >= _BLOCK_SPARSE_PAR_MIN_BATCH and abs(pflow_temperature - 1.0) < 1e-6
                       and ranges.shape[0] > 0 and self._par_flow_collision_free(pfids))
            if capable:
                tm, tk, tb = self._par_tile_sizes(batch_size, num_edges, alg_id)
                capable = tm >= 8 and tk >= 8 and tb >= 8
            if capable and defer and any(ns.is_tied() for ns in self.nodes):
                # (a tied layer's group may defer: its flush adds at the pass's end. An untied layer stores -- a source
                # whose copies' group it joins after all resets its slots first, `_defer`, as a mispredicted path does)
                ctx = dict(partition_id = partition_id, batch_size = batch_size, block_size = self.block_size,
                           num_edges = num_edges, nids = nids, cids = cids, pids = pids, pfids = pfids)
                capable = not deferred_par.may_defer(cuda_kernels.get_par_deferred_module(), ctx, 1)
            out.append((ranges, bool(capable)))
        return out

    def _backward_block_sparse_par_flows(self, node_flows: torch.Tensor, params: torch.Tensor, node_mars: torch.Tensor,
                                         element_mars: torch.Tensor, param_flows: torch.Tensor, nids: torch.Tensor,
                                         cids: torch.Tensor, pids: torch.Tensor, pfids: torch.Tensor,
                                         allow_modify_flows: bool = False, propagation_alg: str = "LL",
                                         logspace_flows: bool = False, negate_pflows: bool = False,
                                         allow_neg_flows: bool = False, force_use_fp32: bool = False,
                                         pflow_temperature: float = 1.0, partition_id: int = -1,
                                         **kwargs) -> None:
        """
        Backward pass of sum layers w.r.t. sum parameters with the block-sparse processing kernel.
        
        Parameters:
        `node_flows`:    [N, B]
        `element_flows`: [M, B]
        `params`:        [E]
        `node_mars`:     [N, B]
        `element_mars`:  [M, B]
        `param_flows`:   [E]
        `nids`:          [ng]
        `cids`:          [ng, c]
        `pids`:          [ng, c]
        """

        assert params.dim() == 1, "Expecting a 1D `params`."

        num_nblocks = nids.size(0)
        layer_n_nodes = num_nblocks * self.block_size
        num_edges = cids.size(1)
        batch_size = node_mars.size(1)
        BATCH_SIZE_NP2 = host_next_power_of_2(batch_size)

        # Propagation algorithm
        propagation_alg_id = self.propagation_alg_mapping[propagation_alg]
        propagation_alg_kwargs = self._get_propagation_alg_kwargs(propagation_alg, **kwargs)

        # Heuristic to set `TILE_SIZE_M`, `TILE_SIZE_K`, and `BLOCK_B` (`_par_tile_sizes`: the plan of the pass's
        # parameter-flow stores reads it too)
        TILE_SIZE_M, TILE_SIZE_K, TILE_SIZE_B = self._par_tile_sizes(batch_size, num_edges, propagation_alg_id)

        # CEIL, not floor. With floor the trailing `batch_size % TILE_SIZE_B` samples are never
        # visited by the kernel's batch loop and their parameter flows are SILENTLY DROPPED -- at
        # `block_size = 8` a batch of 96 lost 34% of the flow, and a batch of 33/40/48 lost ALL of it
        # (`TILE_SIZE_B = 64` there, so floor gave zero tiles). Every batch size that is not a multiple
        # of `TILE_SIZE_B` was affected, which includes the final partial batch of an ordinary epoch.
        #
        # The guard at the dispatch site (then `batch < 16`) only routed small batches to the sparse
        # kernel, so the general case stayed live. It went unnoticed because every batch size in the consistency tests
        # (1, 2, 3, 4, 6, 8, 16) is SMALLER than `TILE_SIZE_B`, which is one masked tile and correct.
        #
        # The extra tile is only safe because the kernels re-mask the batch each iteration AND read
        # `node_mars` as `-inf` on a masked-out lane (see `sum_backward_param_block_sparse`): that
        # forces `log_n_fdm = -inf`, hence `n_fdm_sub = 0` and `scaled_emars = 0`, an exact zero
        # contribution. Reading `0.0` there instead makes a padded lane contribute `1 * exp(0)` to the
        # dot -- measured as a 21x OVER-count, so the two changes have to travel together.
        B_NUM_TILES = host_cdiv(batch_size, TILE_SIZE_B)

        allow_modify_flows = 1 if allow_modify_flows else 0

        assert TILE_SIZE_B >= 4, f"`TILE_SIZE_B` should be greater than 4 (but got {TILE_SIZE_B}) in order to use " \
                                  "the block-sparse kernel. This is an internal error of PyJuice. Please consider " \
                                  "checking the kernel dispatching criterions and use the corresponding sparse " \
                                  "kernel instead."

        # `force_use_fp32` ("fp32") runs the same dots in three TF32 passes, as the element-flow backward
        # does (see `_PAR_DOT_IEEE`); unset otherwise, so the other modes launch exactly as before.
        if TILE_SIZE_M >= 16 and TILE_SIZE_K >= 16 and TILE_SIZE_B >= 16:
            TL_DOT = 1
        else:
            TL_DOT = 0
        dot_kwargs = _TF32X3_DOT if (force_use_fp32 and TL_DOT) else _NO_KWARGS

        # Launch tuning for the LL block-sparse-dot regime (see `BACKWARD_PAR_FLOW_TUNED`).
        # Bit-exactness note: results depend only on `TILE_SIZE_M` (it sets the node group
        # over which `log_n_fdm_max` is taken), which is left unchanged; `TILE_SIZE_K`
        # (output-column tiling) and `TILE_SIZE_B` (batch-reduction tiling) do not change the
        # per-element result. Doubling K halves redundant `node_mars`/`node_flows` reads, a
        # smaller batch tile improves occupancy, and `num_warps=8` pairs with both. These
        # constants are tuned for an RTX PRO 6000 (Blackwell) and may differ on other GPUs.
        par_kernel_extra = {}
        if BACKWARD_PAR_FLOW_TUNED and not getattr(self, "_par_tuning_oom", False) \
                and TL_DOT == 1 and propagation_alg_id == 0 \
                and abs(pflow_temperature - 1.0) < 1e-6 and num_edges >= 2 * TILE_SIZE_K \
                and batch_size >= _GAP_BATCH_MAX:
            # Large-batch tuning: double TILE_SIZE_K (halves redundant node_mars/node_flows reads) and
            # use a smaller batch tile + num_warps=8. Restricted to batch >= `_GAP_BATCH_MAX` because
            # at gap batch it shrinks the grid (fewer edge tiles) and worsens the under-tiling.
            TILE_SIZE_K = 2 * TILE_SIZE_K
            if TILE_SIZE_B > 32 and batch_size % 32 == 0:
                TILE_SIZE_B = 32
                B_NUM_TILES = batch_size // TILE_SIZE_B
            par_kernel_extra["num_warps"] = 8
        elif batch_size < _GAP_BATCH_MAX and TILE_SIZE_K > _SMALL_BATCH_PAR_TILE_K:
            # Gap batch (e.g. batch=16, not 64-aligned so the CUDA par is unavailable): the budget
            # heuristic balloons TILE_SIZE_K -> ~8 programs (~1 SM). Shrink the OUTPUT-COLUMN tile so
            # the edge dimension fans across more programs. TILE_SIZE_K only tiles outputs and does NOT
            # change the per-element result (TILE_SIZE_M -- the max-stabilization group -- is left
            # untouched), so this is bit-identical.
            TILE_SIZE_K = _SMALL_BATCH_PAR_TILE_K

        # Edge-tile trim (see `_BLOCK_SPARSE_EDGE_TRIM`): the grid spans `cdiv(num_edges, TILE_SIZE_K)`
        # edge-tile programs; programs entirely beyond the REAL (pre-pow2) max edge count only touch
        # padding (param 0 -> the -inf dummy child -> 0 flow), so shrinking `num_edges` to it is
        # bit-identical. The real count is read off `cids` (padding is a zero suffix -- real children
        # point to elements >= 1; element 0 is the dummy), and the trimmed CONTIGUOUS cids/pids/pfids
        # are cached (keyed by TILE_SIZE_K, which the parameter-flow tuning can double): the kernels
        # index them as `nblock * num_edges + edge`, so num_edges must equal the tensors' actual width.
        # Caching the slice -- rather than re-slicing every call -- avoids per-call copy kernels that
        # otherwise regress the backward at small batch. The cids-read runs on cache miss (warmup only).
        raw_num_edges, raw_cids, raw_pids, raw_pfids = num_edges, cids, pids, pfids

        def _par_edges(tk):
            """`(num_edges, cids, pids, pfids)` trimmed for edge tile `tk`."""
            if not _BLOCK_SPARSE_EDGE_TRIM:
                return raw_num_edges, raw_cids, raw_pids, raw_pfids
            tkey = (id(raw_cids), tk)
            trimmed = self._cached_bk_par_trim.get(tkey)
            if trimmed is None:
                real_max = int((raw_cids != 0).any(dim = 0).sum())
                eff = host_cdiv(real_max, tk) * tk
                if 0 < eff < raw_num_edges:
                    trimmed = (eff, raw_cids[:, :eff].contiguous(), raw_pids[:, :eff].contiguous(),
                               raw_pfids[:, :eff].contiguous())
                else:
                    trimmed = (raw_num_edges, raw_cids, raw_pids, raw_pfids)
                self._cached_bk_par_trim[tkey] = trimmed
            return trimmed

        num_edges, cids, pids, pfids = _par_edges(TILE_SIZE_K)

        grid = (host_cdiv(num_edges, TILE_SIZE_K), host_cdiv(layer_n_nodes, TILE_SIZE_M))

        # As in the forward / element-flow backward, which of the four parameter-flow kernels runs
        # (tempered or not, dot or csmm2) is decided ONCE from the heuristic config so the autotuned
        # candidates cannot flip it. Within the non-tempered dot regime the read-add-store variant
        # replaces the atomic one only when this partition's flow slots are provably disjoint.
        par_tempered = not (abs(pflow_temperature - 1.0) < 1e-6)
        if TILE_SIZE_M >= 8 and TILE_SIZE_K >= 8 and TILE_SIZE_B >= 8:
            if par_tempered:
                par_kernel = bk_par_bsparse._bk_triton_block_sparse_tempered_par_kernel
            elif self._par_flow_collision_free(pfids):
                par_kernel = bk_par_bsparse._bk_triton_block_sparse_par_kernel_rmw
            else:
                par_kernel = bk_par_bsparse._bk_triton_block_sparse_par_kernel
            par_floor = 8
        else:
            par_kernel = (bk_par_bsparse._bk_triton_block_sparse_tempered_par_csmm2_kernel if par_tempered
                          else bk_par_bsparse._bk_triton_block_sparse_par_csmm2_kernel)
            par_floor = 1
        # The two kernel families take different extra arguments; neither tempered kernel has an
        # `allow_neg_flows` parameter. (The launch this replaces passed one to the tempered csmm2
        # kernel, which Triton rejects outright -- that combination, tempered pflows with tiles
        # below 8, could not have run.)
        par_extra = dict(pflow_temperature = pflow_temperature) if par_tempered else \
                    dict(allow_modify_flows = allow_modify_flows, logspace_flows = logspace_flows,
                         propagation_alg_id = propagation_alg_id, allow_neg_flows = allow_neg_flows,
                         **propagation_alg_kwargs)
        # The pass's first writer of this partition's flow slots STORES them -- the buffer's reset folded into the
        # write (`param_flow_slot_plan`; the circuit's backward sets `_pf_store_flags` from every layer's plan before
        # the pass, and keys its launch plans on it): the read-add-store Triton kernel with `PF_STORE`, the CUDA kernel
        # in its store mode. Any other kernel accumulates, and the circuit zeroes its slots.
        pf_planned = self._pf_planned_store(partition_id, kwargs)
        pf_store = pf_planned and par_kernel is bk_par_bsparse._bk_triton_block_sparse_par_kernel_rmw

        # The launches below take the call's tensors (`t`: node_flows, node_mars, element_mars, params) as an argument
        # -- `cur` for this call; a launch plan's launcher (`LaunchPlans`) passes those of the call it replays for, and
        # holds none of this call's (held, a plan would keep the buffers of its first call alive)
        cur = dict(node_flows = node_flows, node_mars = node_mars, element_mars = element_mars, params = params)
        node_mars_tempered = kwargs["node_mars_tempered"] if par_tempered else None

        def _launch_par(cfg, out, t):
            if pf_planned and not pf_store:
                self._pf_reset(partition_id, out)        # (an accumulating kernel on slots the plan left un-reset)
            tk, warps = cfg
            ne, cs, ps, fs = _par_edges(tk)
            g = (host_cdiv(ne, tk), host_cdiv(layer_n_nodes, TILE_SIZE_M))
            for pid_m_start in range(0, g[1], 32768):
                curr_grid = (g[0], min(pid_m_start + 32768, g[1]) - pid_m_start)
                par_kernel[curr_grid](
                    node_flows = t["node_flows"],
                    element_mars = t["element_mars"],
                    mparams = t["params"],
                    param_flows = out,
                    nids = nids,
                    cids = cs,
                    pids = ps,
                    pfids = fs,
                    batch_size = batch_size,
                    num_edges = ne,
                    TILE_SIZE_B = TILE_SIZE_B,
                    B_NUM_TILES = B_NUM_TILES,
                    TILE_SIZE_K = tk,
                    TILE_SIZE_M = TILE_SIZE_M,
                    BLOCK_SIZE_M = self.block_size,
                    TL_DOT = TL_DOT,
                    DOT_IEEE = 1 if _PAR_DOT_IEEE else 0,
                    negate_pflows = negate_pflows,
                    pid_m_offset = pid_m_start,
                    num_stages = 1,
                    **dot_kwargs,
                    **({"node_mars_tempered": node_mars_tempered} if par_tempered
                       else {"node_mars": t["node_mars"]}),
                    **par_extra,
                    **({"PF_STORE": True} if pf_store else {}),
                    **({} if warps is None else {"num_warps": warps})
                )

        # `TILE_SIZE_K` tiles the OUTPUT columns and `num_warps` is a launch-only knob, so the
        # candidates agree to reduction order; `TILE_SIZE_M` (the node group the `log_n_fdm_max`
        # stabilizer is taken over) and `TILE_SIZE_B` (the batch-reduction grouping) are the two that
        # would change the arithmetic, and both are held at whatever the heuristic above chose. The
        # candidates are exactly the alternatives `BACKWARD_PAR_FLOW_TUNED` / `_SMALL_BATCH_PAR_TILE_K`
        # pick between with a hard-coded, GPU-specific rule: a wider edge tile (fewer redundant
        # node_mars/node_flows reads) or a narrower one (more programs, better occupancy).
        # `None` means "leave `num_warps` to Triton" -- the default the untuned launches use. The list is
        # only built when there is something to tune (`_par_candidates`), not on every call.
        default_warps = par_kernel_extra.get("num_warps")
        default_par_cfg = (TILE_SIZE_K, default_warps)

        def _par_candidates():
            par_cfgs = [default_par_cfg]
            for tk in (TILE_SIZE_K // 2, TILE_SIZE_K * 2):
                if par_floor <= tk <= raw_num_edges and (TL_DOT == 0 or tk >= 16):
                    par_cfgs.append((tk, default_warps))
            par_cfgs.append((TILE_SIZE_K, 8 if default_warps is None else None))
            return list(dict.fromkeys(par_cfgs))

        # Like the forward, the heuristic default is part of the key so the `OutOfResources` retry --
        # which re-enters with the untuned default -- cannot look up the config that just failed.
        par_key = (par_kernel, self.block_size, raw_num_edges, num_nblocks, batch_size,
                   TILE_SIZE_M, TILE_SIZE_B, B_NUM_TILES, TL_DOT, bool(dot_kwargs), allow_modify_flows,
                   logspace_flows, negate_pflows, allow_neg_flows, propagation_alg_id, params.dtype, default_par_cfg)

        def _tuned_par_cfg(param_flows, t):
            cfg = autotune.cached(par_key)
            if cfg is not None:
                return cfg
            par_cfgs = _par_candidates()
            # `param_flows` is read-accumulate-write, so the timing runs must go to a scratch clone.
            # It is the full parameter array (can be GBs), so the scratch is local and freed right
            # after; if it cannot be allocated, this launch is simply left untuned.
            #
            # ASK FIRST whether tuning will actually happen. `pick` also declines -- without caching --
            # when autotuning is off or a graph is being captured, so checking only `cached` above
            # allocated this clone on EVERY call in those cases: MEASURED 696 MB of transient peak per
            # backward against 3 MB, invisible in wall time because the allocator reuses the block.
            if not autotune.should_tune(par_key, len(par_cfgs)):
                return default_par_cfg
            scr = autotune.scratch_like(param_flows)
            if scr is None:
                return default_par_cfg
            try:
                return autotune.pick(par_key, par_cfgs, lambda c: _launch_par(c, scr, t))
            finally:
                del scr

        par_planned = False                                  # whether a site below added this partition's launcher
        # Optional CUDA fast path (CuTe/fp16/TMA), autotuned vs Triton INTO A SCRATCH buffer so the
        # autotune timing runs never corrupt the live param_flows (the kernel is read-accumulate-write).
        # Only intercepts when CUDA wins; Triton / unsupported shapes fall through to the dispatch below
        # (which keeps the OOM-retry path). See BACKWARD_PAR_FLOW_CUDA.
        # The tied deferral below (`deferred_par`) takes the same regime and tables, at shapes of its own: edges in 64s,
        # node blocks in 64s or -- one operand group of node blocks of the same children -- in 32s, at any batch
        # (`deferred_par.may_defer`: its slots pad the batch) -- where only those hold,
        # the path is taken for the deferral alone, the per-step kernel the Triton one (MEASURED, a tied HMM-8192 in
        # blocks of 64 or 128 at batch 16, the CUDA kernel's `batch % 32` short: never deferred, `try_defer` not called)
        par_regime = (BACKWARD_PAR_FLOW_CUDA and propagation_alg_id == 0 and abs(pflow_temperature - 1.0) < 1e-6
                      and allow_modify_flows == 0 and logspace_flows and not allow_neg_flows and not negate_pflows
                      and not force_use_fp32 and node_flows.is_cuda)
        par_cuda_shape = (par_regime and self.block_size % 64 == 0 and num_edges % 128 == 0 and batch_size % 32 == 0
                          and cuda_kernels.par_is_available())
        par_defer_only = (par_regime and not par_cuda_shape and self.block_size % 32 == 0 and num_edges % 64 == 0
                          and self._ext_bw_par_hook is None and self._ext_bw_par_triton_hook is None
                          and deferred_par.may_defer(cuda_kernels.get_par_deferred_module(),
                                                     dict(batch_size = batch_size, block_size = self.block_size,
                                                          num_edges = num_edges, nids = nids, cids = cids), 1))
        if par_cuda_shape or par_defer_only:
            par_sig = id(pfids)
            cache = self._cached_bk_par_cuda.get(par_sig)
            if cache is None:
                # collision-free (untied) + contiguous cids / block_size-strided pids&pfids -> the CUDA
                # kernel's index assumptions hold. Computed once per partition and cached.
                contig = bool((cids[:, 1:] - cids[:, :-1] == 1).all()
                              and (pids[:, 1:] - pids[:, :-1] == self.block_size).all()
                              and (pfids[:, 1:] - pfids[:, :-1] == self.block_size).all())
                if contig and self._par_flow_collision_free(pfids):
                    cache = (nids.contiguous(), cids[:, 0].contiguous(), pids[:, 0].contiguous(),
                             pfids[:, 0].contiguous(), True)
                else:
                    cache = (None, None, None, None, False)
                self._cached_bk_par_cuda[par_sig] = cache
            nbase, cbase, pbase, fbase, par_ok = cache
            if par_ok and self._ext_bw_par_hook is not None:
                # Both fork operand sets in one place, so the descriptor can CHOOSE between them the
                # way the element flows already do. Handing it only the CuTe operands forced that fork
                # even where the ungated layer's own autotuner prefers Triton -- 63 -> 123 us at batch
                # 1024, the single largest item in the gated backward's overhead.
                static = dict(
                    nbase = nbase, cbase = cbase, pbase = pbase, fbase = fbase, cute_ok = True,
                    nids = nids, cids = cids, pids = pids, pfids = pfids,
                    batch_size = batch_size, block_size = self.block_size, num_edges = num_edges,
                    TILE_SIZE_B = TILE_SIZE_B, B_NUM_TILES = B_NUM_TILES, TILE_SIZE_K = TILE_SIZE_K,
                    TILE_SIZE_M = TILE_SIZE_M, TL_DOT = TL_DOT, grid = grid,
                    partition_id = partition_id, signature = id(pfids),
                )

                def _hook(node_flows, element_flows, node_mars, element_mars, params, param_flows, static = static):
                    if pf_planned:
                        self._pf_reset(partition_id, param_flows)   # (the external hooks accumulate)
                    self._ext_bw_par_hook(dict(static, param_flows = param_flows, node_flows = node_flows,
                                               node_mars = node_mars, element_mars = element_mars, params = params))

                LaunchPlans.add(_hook)
                _hook(node_flows, None, node_mars, element_mars, params, param_flows)
                return None

            if par_ok:
                def _cuda_par(tgt, t):
                    # mode 0 = read-accumulate-write (RMW: accumulates onto prior param_flows, e.g. multi-batch);
                    # mode 2 = store-only, for the pass's first writer of these slots (`pf_store`: the reset folded in)
                    if pf_planned and not pf_store:
                        self._pf_reset(partition_id, tgt)
                    cuda_kernels.par_backward_sum(tgt, t["node_flows"], t["node_mars"], t["element_mars"], t["params"],
                        nbase, cbase, pbase, fbase, batch_size, self.block_size, num_edges, 2 if pf_store else 0)

                def _triton_par(tgt, t):
                    _launch_par(default_par_cfg, tgt, t)

                choice_key = (par_sig, batch_size)

                def _choice(param_flows, t):
                    """The faster of the CUDA kernel and the Triton default, measured once per (partition, batch)."""
                    if not par_cuda_shape:
                        return "triton"                     # (the deferral's shapes alone: not the CUDA kernel's)
                    choice = self._cached_bk_par_choice.get(choice_key)
                    if choice is None:
                        # autotune into a scratch clone (corruption-safe; the kernel is read-accumulate-write).
                        # `param_flows` is the full param array (can be GBs), so the scratch is LOCAL and freed
                        # right after the autotune (run once per signature; the choice is then cached). If the
                        # scratch can't be allocated (memory-constrained GPU), fall back to Triton.
                        try:
                            scr = torch.empty_like(param_flows)
                            choice = autotune.best_of(
                                [("triton", (lambda: _triton_par(scr, t))), ("cuda", (lambda: _cuda_par(scr, t)))]) \
                                or "triton"
                            del scr
                        except torch.cuda.OutOfMemoryError:
                            choice = "triton"
                        self._cached_bk_par_choice[choice_key] = choice
                    return choice

                # A tied step's flows into its group's slots (`deferred_par`: the flush after the pass) where the
                # partition's shape allows it (`may_defer`) and the call does (`try_defer`: the backward's
                # `defer_param_flows`, a scope open, the group's tables). Sound here because `par_ok` holds -- the
                # kernels the flush replaces write without a hazard: collision-free flows, contiguous tables -- and the
                # regime is the CUDA kernel's (LL, log-space flows, no tempering / negation / fp32-level dots).
                pd_mod = cuda_kernels.get_par_deferred_module()
                ctx = dict(partition_id = partition_id, batch_size = batch_size, block_size = self.block_size,
                           num_edges = num_edges, nids = nids, cids = cids, pids = pids, pfids = pfids)
                defers = deferred_par.may_defer(pd_mod, ctx, 1)
                blk = self.block_size

                def _defer(param_flows, t):
                    sc = self.__dict__.get("_bk_stream_children")
                    done = defers and deferred_par.try_defer(pd_mod, self, dict(ctx, param_flows = param_flows,
                                                                                children = sc, **t),
                                                             None, None, blk, blk, 0, 1)
                    if done and pf_planned:
                        # (the deferred flush accumulates at the pass's end: slots the plan left to this partition's
                        # store reset -- once the deferral took the call; one it declines stores them, as planned)
                        self._pf_reset(partition_id, param_flows)
                    if sc is not None and not done:
                        # (the product layer below fused, these flows not deferred after all -- a call whose deferral
                        # declines: the per-step kernels read the element values, formed here as its forward forms
                        # them: the same bits)
                        form_elements(t["element_mars"], t["node_mars"], sc)
                    return done

                # The partition's flows as ONE launcher of a plan (`LaunchPlans`): deferred, or the measured kernel --
                # the Triton one at its tuned config, as the dispatch below launches it
                def _par(node_flows, element_flows, node_mars, element_mars, params, param_flows):
                    t = dict(node_flows = node_flows, node_mars = node_mars, element_mars = element_mars,
                             params = params)
                    if _defer(param_flows, t):
                        return
                    if _choice(param_flows, t) == "cuda":
                        _cuda_par(param_flows, t)
                    else:
                        _launch_par(_tuned_par_cfg(param_flows, t), param_flows, t)

                LaunchPlans.add(_par)
                par_planned = True
                if _defer(param_flows, cur):
                    # (deferred at this batch: what a backward with the product layer below fused needs)
                    deferred = self.__dict__.setdefault("_bk_par_deferred", {})
                    if not deferred.get((batch_size, partition_id)):
                        deferred[(batch_size, partition_id)] = True
                        self.__dict__.pop("_bk_fusion_ready_", None)
                    return None
                if _choice(param_flows, cur) == "cuda":
                    _cuda_par(param_flows, cur)
                    return None
                # choice == "triton": fall through to the Triton dispatch below (its OOM retry)

        if self._ext_bw_par_triton_hook is not None:
            # The CuTe fork did not claim this shape (it needs num_edges % 128 and block_size % 64).
            # The Triton fork has neither requirement, so it covers what the CUDA forks cannot.
            static = dict(
                nids = nids, cids = cids, pids = pids,
                pfids = pfids, batch_size = batch_size, num_edges = num_edges,
                block_size = self.block_size, TILE_SIZE_B = TILE_SIZE_B, B_NUM_TILES = B_NUM_TILES,
                TILE_SIZE_K = TILE_SIZE_K, TILE_SIZE_M = TILE_SIZE_M, TL_DOT = TL_DOT, grid = grid,
                partition_id = partition_id,
            )

            def _hook(node_flows, element_flows, node_mars, element_mars, params, param_flows, static = static):
                if pf_planned:
                    self._pf_reset(partition_id, param_flows)       # (the external hooks accumulate)
                self._ext_bw_par_triton_hook(dict(static, node_flows = node_flows, node_mars = node_mars,
                                                  element_mars = element_mars, params = params,
                                                  param_flows = param_flows))

            LaunchPlans.add(_hook)
            _hook(node_flows, None, node_mars, element_mars, params, param_flows)
            return None

        if self._ext_bw_par_hook is not None:
            # See the matching guard in `_backward_block_sparse_ele_flows`.
            raise NotImplementedError(
                f"the external param-flow backward needs the block-sparse CUDA regime "
                f"(block_size % 64 == 0, num_edges % 128 == 0, batch % 32 == 0, contiguous cids and "
                f"block_size-strided pids/pfids, collision-free param flows, logspace flows, no "
                f"tempering / allow_modify_flows / negate_pflows), which does not hold here: "
                f"block_size={self.block_size}, num_edges={num_edges}, batch={batch_size}. There is "
                f"no Triton fallback for this parameterization."
            )

        # OOM-safe tuned launch: `OutOfResources` is raised at COMPILE time, before any write to
        # `param_flows`, so retrying from scratch cannot double-accumulate.
        try:
            _launch_par(_tuned_par_cfg(param_flows, cur), param_flows, cur)
        except _TritonOutOfResources:
            if default_par_cfg[1] is None:
                raise
            self._par_tuning_oom = True
            warnings.warn("pyjuice: tuned parameter-flow backward launch exceeds GPU "
                          "shared memory; falling back to the default configuration.")
            return self._backward_block_sparse_par_flows(
                node_flows, params, node_mars, element_mars, param_flows,
                nids, raw_cids, raw_pids, raw_pfids, allow_modify_flows = allow_modify_flows,
                propagation_alg = propagation_alg, logspace_flows = logspace_flows,
                negate_pflows = negate_pflows, allow_neg_flows = allow_neg_flows,
                force_use_fp32 = force_use_fp32, partition_id = partition_id,
                pflow_temperature = pflow_temperature, **kwargs)

        if not par_planned:                                  # (the CUDA-regime site above added its own)
            def _par_triton(node_flows, element_flows, node_mars, element_mars, params, param_flows):
                t = dict(node_flows = node_flows, node_mars = node_mars, element_mars = element_mars, params = params)
                _launch_par(_tuned_par_cfg(param_flows, t), param_flows, t)

            LaunchPlans.add(_par_triton)
        return None

    def _backward_sparse(self, node_flows: torch.Tensor, element_flows: torch.Tensor, 
                         params: torch.Tensor, node_mars: torch.Tensor, 
                         element_mars: torch.Tensor, param_flows: torch.Tensor, 
                         nids: Optional[torch.Tensor], cids: Optional[torch.Tensor], pids: Optional[torch.Tensor],
                         pfids: Optional[torch.Tensor],
                         chids: Optional[torch.Tensor], parids: Optional[torch.Tensor], parpids: Optional[torch.Tensor],
                         cs_block_size: int,
                         partition_id: int = -1, allow_modify_flows: bool = False, 
                         propagation_alg: str = "LL", logspace_flows: bool = False, 
                         negate_pflows: bool = False, accumulate_ch_flows: bool = False, 
                         pflow_temperature: float = 1.0, temper_eflow: bool = False,
                         runs: Optional[Sequence] = None, **kwargs) -> None:
        """
        Back pass of sum layers with sparse processing kernel.
        
        Parameters:
        `node_flows`:   [N, B]
        `element_flows: [M, B]
        `params`:       [E]
        `node_mars`:    [N, B]
        `element_mars`: [M, B]
        `param_flows`:  [E]
        `chids`:        [ng]
        `parids`:       [ng, c]
        `parpids`:      [ng, c]
        `runs`:         the rows of `chids` whose element flows to compute, or None for all
        """

        # Flows w.r.t. input elements (product nodes)
        if chids is not None:
            self._backward_sparse_ele_flows(
                node_flows, element_flows, params, node_mars, element_mars,
                chids = chids, parids = parids, parpids = parpids, 
                cs_block_size = cs_block_size,
                allow_modify_flows = allow_modify_flows,
                propagation_alg = propagation_alg, 
                logspace_flows = logspace_flows, 
                accumulate_ch_flows = accumulate_ch_flows, 
                eflow_temperature = pflow_temperature if temper_eflow else 1.0, 
                runs = runs,
                **kwargs
            )

        # Flows w.r.t. parameters
        if param_flows is not None and nids is not None:
            self._backward_sparse_par_flows(
                node_flows, params, node_mars, element_mars, param_flows,
                nids = nids, cids = cids, pids = pids, pfids = pfids,
                allow_modify_flows = allow_modify_flows,
                propagation_alg = propagation_alg,
                logspace_flows = logspace_flows,
                negate_pflows = negate_pflows, partition_id = partition_id,
                pflow_temperature = pflow_temperature, **kwargs
            )

        return None

    def _backward_sparse_ele_flows(self, node_flows: torch.Tensor, element_flows: torch.Tensor,
                                   params: torch.Tensor, node_mars: torch.Tensor,
                                   element_mars: torch.Tensor, chids: torch.Tensor, parids: torch.Tensor,
                                   parpids: torch.Tensor, cs_block_size: int,
                                   allow_modify_flows: bool = False, propagation_alg: str = "LL", 
                                   logspace_flows: bool = False, accumulate_ch_flows: bool = False, 
                                   eflow_temperature: float = 1.0, runs: Optional[Sequence] = None, **kwargs) -> None:
        """
        The element flows of a backward partition's child blocks, or with `runs` (`(start, end)` ranges of its rows)
        of those rows only: the kernel and its tiles are the whole partition's, launched on every run's rows of the
        tables (each child node on its own, so its bits are the whole launch's).
        """

        assert params.dim() == 1, "Expecting a 1D `params`."

        num_nblocks = chids.size(0)
        layer_n_nodes = num_nblocks * cs_block_size
        n_edge_blocks = parids.size(1)
        num_edges = n_edge_blocks * self.block_size
        batch_size = node_flows.size(1)
        BATCH_SIZE_NP2 = host_next_power_of_2(batch_size)

        # Propagation algorithm
        propagation_alg_id = self.propagation_alg_mapping[propagation_alg]
        propagation_alg_kwargs = self._get_propagation_alg_kwargs(propagation_alg, **kwargs)

        assert num_edges <= 16384, "The sparse backward kernel only support nodes with # edges smaller than 16384."

        # The tables the launches read, and their rows: the partition's, or every run's rows of them
        parts = ((chids, parids, parpids, num_nblocks),) if runs is None else \
                [(chids[a:b], parids[a:b], parpids[a:b], b - a) for a, b in runs]

        if host_cdiv(layer_n_nodes, cs_block_size) <= 32768:

            BLOCK_B = max(min(2048 // num_edges, BATCH_SIZE_NP2), 1)
            BLOCK_M = cs_block_size

            allow_modify_flows = 1 if allow_modify_flows else 0

            grid = (host_cdiv(batch_size, BLOCK_B), host_cdiv(layer_n_nodes, BLOCK_M))

            if abs(eflow_temperature - 1.0) < 1e-6:

                # Small-batch: cap BLOCK_M so each node-block is split into many tiles/programs
                # (otherwise one serial program per node-block -> ~1 SM busy). Pure tiling ->
                # bit-identical (the tempered branch below keeps BLOCK_M = cs_block_size).
                ele_BLOCK_M = BLOCK_M
                if batch_size < _GAP_BATCH_MAX:
                    ele_BLOCK_M = min(ele_BLOCK_M, _SMALL_BATCH_SPARSE_TILE_M)
                    while cs_block_size % ele_BLOCK_M != 0:
                        ele_BLOCK_M //= 2

                # The same tiling, but driven by the GRID rather than only by a small batch. With
                # `BLOCK_M = cs_block_size` and a batch tile spanning the whole batch, a layer with
                # few node blocks collapses to a SINGLE program however large the batch is. MEASURED
                # on an HMM root (one node over 1024 children, batch 256): grid (1, 1), 300 us to move
                # ~2 MB, which was 25% of the entire backward -- ~300x off the memory roofline purely
                # from running on one SM.
                #
                # Shrinking the node tile is what the small-batch branch above already does, and is
                # bit-identical for the same reason: programs own DISJOINT `(node, batch)` outputs and
                # the reduction is over EDGES inside a program, so nothing crosses a program boundary.
                # `cs_block_size % ele_BLOCK_M == 0` is preserved so `TILES_PER_BLOCK` stays exact.
                target = 4 * _sm_count(node_flows.device)
                while ele_BLOCK_M > 1 and \
                        host_cdiv(batch_size, BLOCK_B) * host_cdiv(layer_n_nodes, ele_BLOCK_M) < target:
                    nxt = ele_BLOCK_M // 2
                    if cs_block_size % nxt != 0:
                        break
                    ele_BLOCK_M = nxt

                TILES_PER_BLOCK = cs_block_size // ele_BLOCK_M

                for part_chids, part_parids, part_parpids, n in parts:
                    ele_grid = (host_cdiv(batch_size, BLOCK_B), n * TILES_PER_BLOCK)

                    bk_ele_sparse._bk_triton_sparse_ele_kernel[ele_grid](
                        node_flows = node_flows,
                        element_flows = element_flows,
                        node_mars = node_mars,
                        element_mars = element_mars,
                        mparams = params,
                        chids = part_chids,
                        parids = part_parids,
                        parpids = part_parpids,
                        batch_size = batch_size,
                        n_edge_blocks = n_edge_blocks,
                        allow_modify_flows = allow_modify_flows,
                        logspace_flows = logspace_flows,
                        BLOCK_B = BLOCK_B,
                        BLOCK_M = ele_BLOCK_M,
                        BLOCK_SIZE_K = self.block_size,
                        TILES_PER_BLOCK = TILES_PER_BLOCK,
                        propagation_alg_id = propagation_alg_id,
                        accumulate_ch_flows = accumulate_ch_flows,
                        **propagation_alg_kwargs
                    )

            else:

                for part_chids, part_parids, part_parpids, n in parts:
                    bk_ele_sparse._bk_triton_sparse_tempered_ele_kernel[(grid[0], n)](
                        node_flows = node_flows,
                        element_flows = element_flows,
                        node_mars_tempered = kwargs["node_mars_tempered"],
                        element_mars = element_mars,
                        mparams = params,
                        chids = part_chids,
                        parids = part_parids,
                        parpids = part_parpids,
                        batch_size = batch_size,
                        n_edge_blocks = n_edge_blocks,
                        BLOCK_B = BLOCK_B,
                        BLOCK_M = BLOCK_M,
                        BLOCK_SIZE_K = self.block_size,
                        accumulate_ch_flows = accumulate_ch_flows,
                        eflow_temperature = eflow_temperature
                    )

        else:

            BLOCK_B = max(min(2048 // num_edges, BATCH_SIZE_NP2), 1)
            TILE_SIZE_M = max(min(4096 // num_edges // BLOCK_B, host_next_power_of_2(layer_n_nodes)), 1)

            allow_modify_flows = 1 if allow_modify_flows else 0

            for part_chids, part_parids, part_parpids, n in parts:
                part_n_eles = n * cs_block_size
                grid = (host_cdiv(batch_size, BLOCK_B), host_cdiv(part_n_eles, TILE_SIZE_M))

                for pid_m_start in range(0, grid[1], 32768):

                    pid_m_end = min(pid_m_start + 32768, grid[1])
                    small_grid = (grid[0], pid_m_end - pid_m_start)

                    if abs(eflow_temperature - 1.0) < 1e-6:
                        bk_ele_sparse._bk_triton_large_sparse_ele_kernel[small_grid](
                            node_flows = node_flows,
                            element_flows = element_flows,
                            node_mars = node_mars,
                            element_mars = element_mars,
                            mparams = params,
                            chids = part_chids,
                            parids = part_parids,
                            parpids = part_parpids,
                            num_eles = part_n_eles,
                            pid_m_offset = pid_m_start,
                            batch_size = batch_size,
                            n_edge_blocks = n_edge_blocks,
                            allow_modify_flows = allow_modify_flows,
                            logspace_flows = logspace_flows,
                            BLOCK_B = BLOCK_B,
                            TILE_SIZE_M = TILE_SIZE_M,
                            BLOCK_SIZE_M = cs_block_size,
                            BLOCK_SIZE_K = self.block_size,
                            propagation_alg_id = propagation_alg_id,
                            accumulate_ch_flows = accumulate_ch_flows,
                            **propagation_alg_kwargs
                        )
                    else:
                        bk_ele_sparse._bk_triton_large_sparse_tempered_ele_kernel[small_grid](
                            node_flows = node_flows,
                            element_flows = element_flows,
                            node_mars_tempered = kwargs["node_mars_tempered"], 
                            element_mars = element_mars,
                            mparams = params,
                            chids = part_chids,
                            parids = part_parids,
                            parpids = part_parpids,
                            num_eles = part_n_eles,
                            pid_m_offset = pid_m_start,
                            batch_size = batch_size,
                            n_edge_blocks = n_edge_blocks,
                            BLOCK_B = BLOCK_B,
                            TILE_SIZE_M = TILE_SIZE_M,
                            BLOCK_SIZE_M = cs_block_size,
                            BLOCK_SIZE_K = self.block_size,
                            accumulate_ch_flows = accumulate_ch_flows,
                            eflow_temperature = eflow_temperature
                        )

        return None

    def _backward_sparse_par_flows(self, node_flows: torch.Tensor, params: torch.Tensor, node_mars: torch.Tensor, 
                                   element_mars: torch.Tensor, param_flows: torch.Tensor, nids: torch.Tensor, 
                                   cids: torch.Tensor, pids: torch.Tensor, pfids: torch.Tensor,
                                   allow_modify_flows: bool = False, propagation_alg: str = "LL",
                                   logspace_flows: bool = False, negate_pflows: bool = False,
                                   pflow_temperature: float = 1.0, partition_id: int = -1,
                                   **kwargs) -> None:
        """
        Backward pass of sum layers w.r.t. sum parameters with the block-sparse processing kernel.
        
        Parameters:
        `node_flows`:    [N, B]
        `element_flows`: [M, B]
        `params`:        [E]
        `node_mars`:     [N, B]
        `element_mars`:  [M, B]
        `param_flows`:   [E]
        `nids`:          [ng]
        `cids`:          [ng, c]
        `pids`:          [ng, c]
        """

        if self._pf_planned_store(partition_id, kwargs):
            self._pf_reset(partition_id, param_flows)            # (every kernel of this path accumulates)
        assert params.dim() == 1, "Expecting a 1D `params`."

        num_nblocks = nids.size(0)
        layer_n_nodes = num_nblocks * self.block_size
        num_edges = cids.size(1)
        batch_size = node_mars.size(1)
        BATCH_SIZE_NP2 = host_next_power_of_2(batch_size)

        # Propagation algorithm
        propagation_alg_id = self.propagation_alg_mapping[propagation_alg]
        propagation_alg_kwargs = self._get_propagation_alg_kwargs(propagation_alg, **kwargs)

        if num_edges <= 1024:
            BLOCK_B = max(min(2048 // num_edges, BATCH_SIZE_NP2), 1)
            BLOCK_K = num_edges
            # The kernel recovers the node block via `pid_m // BLOCK_M`, so this must equal `block_size`
            BLOCK_M = self.block_size
        else:
            BLOCK_B = min(512, BATCH_SIZE_NP2)
            BLOCK_K = min(2048 // BLOCK_B, num_edges)
            # The kernel recovers the node block via `pid_m // BLOCK_M`, so this must equal `block_size`
            BLOCK_M = self.block_size
        B_NUM_BLOCKS = host_cdiv(batch_size, BLOCK_B)
        K_NUM_BLOCKS = host_cdiv(num_edges, BLOCK_K)

        # When a thread-block is allocated for too much work, the overhead 
        # outweigh that incurred by `atomic_add`. Add more thread-blocks 
        # for parallel processing in this case.
        if B_NUM_BLOCKS >= 4:
            TILE_SIZE_B = 4 * BLOCK_B
            B_NUM_BLOCKS = 4
        else:
            TILE_SIZE_B = BATCH_SIZE_NP2
        B_NUM_TILES = host_cdiv(batch_size, TILE_SIZE_B)

        allow_modify_flows = 1 if allow_modify_flows else 0

        grid = (B_NUM_TILES, K_NUM_BLOCKS, layer_n_nodes)

        # Small-batch CUDA parameter-flow backward. The sparse Triton par re-reads the shared children
        # per node; this plain-CUDA kernel uses a node-warp (coalesced node-contiguous param load/store,
        # like the forward) with the edges split across the grid -- each (node,edge) flow is independent,
        # so with a single batch tile + collision-free (untied) flows the write is a plain read-add-store
        # (no atomics). ~2.5x over Triton, numerically equivalent (~4e-11). Gated to LL, logspace flows,
        # allow_modify_flows / negate / tempering off, block_size a multiple of 32, small batch.
        # Autotuned vs the Triton launch INTO A SCRATCH buffer (param_flows is read-accumulate-write);
        # used only when it wins, else falls through to the Triton launch below.
        # The EXTERNAL hook is offered before `_par_flow_collision_free` is consulted, unlike the
        # shared-parameter kernel below it. That predicate decides whether THIS layer's own kernel may
        # use its non-atomic write; an external parameterization owns its write and decides for itself
        # (`BlockScale` picks a padding mask and/or an atomic accumulate from the same
        # information). Leaving the hook behind the test meant the two things that defeat it --
        # parameter tying, and the padding of a ragged layer -- made the gated backward RAISE at
        # batch < 16 rather than be served, even though the descriptor could serve it. A homogeneous
        # HMM ties every transition into one param-flow slot, so this was an ordinary model shape.
        # NOTE it does not require `B_NUM_TILES == 1` either, unlike the shared kernel below. That is
        # a TRITON tiling quantity -- how this function would chop the batch for its own kernel -- and
        # the gated CUDA fork does not use it: one launch covers the whole batch (`for b < BMAX`,
        # `BMAX = next_pow2(batch) <= 16`), and its real requirement, `batch < 16`, is checked here and
        # again in the kernel. Carrying it meant an ordinary shape was refused for an unrelated
        # reason: at `num_edges = 1024`, `BLOCK_B` is 2, so `TILE_SIZE_B` is 8 and batch 14 chops into
        # 2 tiles -- which has nothing to do with what the gated kernel can serve.
        if (BACKWARD_PAR_FLOW_CUDA and propagation_alg_id == 0 and abs(pflow_temperature - 1.0) < 1e-6
                and not allow_modify_flows and logspace_flows and not negate_pflows
                and batch_size < 16 and self.block_size % 32 == 0
                and node_flows.is_cuda and cuda_kernels.smallbatch_par_is_available()
                and self._ext_bw_par_sb_hook is not None):
            static = (nids, cids, pids, pfids, batch_size, self.block_size, num_edges, partition_id)

            def _hook(node_flows, element_flows, node_mars, element_mars, params, param_flows, static = static):
                self._ext_bw_par_sb_hook(param_flows, node_flows, node_mars, element_mars, params, *static)

            LaunchPlans.add(_hook)
            _hook(node_flows, None, node_mars, element_mars, params, param_flows)
            return None

        if (BACKWARD_PAR_FLOW_CUDA and propagation_alg_id == 0 and abs(pflow_temperature - 1.0) < 1e-6
                and not allow_modify_flows and logspace_flows and not negate_pflows
                and batch_size < 16 and self.block_size % 32 == 0 and B_NUM_TILES == 1
                and node_flows.is_cuda and cuda_kernels.smallbatch_par_is_available()
                and self._par_flow_collision_free(pfids)):

            n_cfg = len(cuda_kernels.smallbatch_par_configs())

            def _cuda_par_sb(tgt, cfg):
                cuda_kernels.smallbatch_par_backward_sum(
                    tgt, node_flows, node_mars, element_mars, params, nids, cids, pids, pfids,
                    batch_size, self.block_size, num_edges, cfg)

            def _triton_par_sb(tgt):
                bk_par_sparse._bk_triton_sparse_par_kernel[grid](
                    node_flows = node_flows, node_mars = node_mars, element_mars = element_mars,
                    mparams = params, param_flows = tgt, nids = nids, cids = cids, pids = pids, pfids = pfids,
                    pid_m_offset = 0, num_edges = num_edges, batch_size = batch_size,
                    allow_modify_flows = allow_modify_flows, logspace_flows = logspace_flows,
                    BLOCK_M = BLOCK_M, BLOCK_K = BLOCK_K, BLOCK_B = BLOCK_B, TILE_SIZE_B = TILE_SIZE_B,
                    B_NUM_BLOCKS = B_NUM_BLOCKS, propagation_alg_id = propagation_alg_id,
                    negate_pflows = negate_pflows, **propagation_alg_kwargs)

            choice_key = (id(pfids), batch_size)
            choice = self._cached_bk_par_sparse_choice.get(choice_key)
            if choice is None:
                # autotune into a SCRATCH clone (corruption-safe); the live param_flows is touched only
                # by the single real run below.
                if (self._bk_par_scratch is None or self._bk_par_scratch.shape != param_flows.shape
                        or self._bk_par_scratch.dtype != param_flows.dtype):
                    self._bk_par_scratch = torch.empty_like(param_flows)
                scr = self._bk_par_scratch
                cands = [(("triton", -1), (lambda: _triton_par_sb(scr)))]
                cands += [(("cuda", cfg), (lambda cfg = cfg: _cuda_par_sb(scr, cfg))) for cfg in range(n_cfg)]
                choice = autotune.best_of(cands) or ("triton", -1)
                self._cached_bk_par_sparse_choice[choice_key] = choice
            if choice[0] == "cuda":
                _cuda_par_sb(param_flows, choice[1])
                return None
            # choice == ("triton", -1): fall through to the Triton launch below

        # NO Triton fallback here, unlike the block-sparse path. The gated Triton param kernel is a
        # fork of the BLOCK-SPARSE one and needs that kernel's tiling (`TILE_SIZE_K`, `TILE_SIZE_M`,
        # `TL_DOT`), which this function never computes -- it tiles the batch instead, and the
        # block-sparse derivation asserts `TILE_SIZE_B >= 4` and would give `B_NUM_TILES == 0` at the
        # batch < 16 that routes here in the first place. An earlier attempt to call the hook from
        # here read those three names out of the enclosing module and could only ever raise
        # `NameError`. Refuse plainly instead, so the failure names the shape.
        if (self._ext_bw_par_sb_hook is not None or self._ext_bw_par_hook is not None
                or self._ext_bw_par_triton_hook is not None):
            # As in the element-flow path: everything below writes the SHARED-parameter flows.
            raise NotImplementedError(
                f"no external param-flow backward applies here: block_size={self.block_size}, "
                f"batch={batch_size}, num_edges={num_edges}. The small-batch fork needs batch < 16, "
                f"block_size % 32 == 0, a single batch tile, collision-free (untied) param flows, "
                f"logspace flows and no tempering / allow_modify_flows / negate_pflows. There is no "
                f"Triton fallback."
            )

        # Triton seems to produce wrong results when using a (1, 1, 1) grid with BLOCK_B = 1 or 2...
        # if grid[0] == 1 and grid[1] == 1 and grid[2] == 1 and BLOCK_B < 4:
        #     BLOCK_B = 4

        if abs(pflow_temperature - 1.0) < 1e-6:
            if grid[2] <= 32768:
                bk_par_sparse._bk_triton_sparse_par_kernel[grid](
                    node_flows = node_flows, 
                    node_mars = node_mars, 
                    element_mars = element_mars, 
                    mparams = params, 
                    param_flows = param_flows, 
                    nids = nids, 
                    cids = cids, 
                    pids = pids,
                    pfids = pfids,
                    pid_m_offset = 0,
                    num_edges = num_edges,
                    batch_size = batch_size,
                    allow_modify_flows = allow_modify_flows,
                    logspace_flows = logspace_flows,
                    BLOCK_M = BLOCK_M,
                    BLOCK_K = BLOCK_K,
                    BLOCK_B = BLOCK_B,
                    TILE_SIZE_B = TILE_SIZE_B,
                    B_NUM_BLOCKS = B_NUM_BLOCKS,
                    propagation_alg_id = propagation_alg_id,
                    negate_pflows = negate_pflows,
                    **propagation_alg_kwargs
                )
            
            else:
                # TODO: This is a temporal fix...
                for pid_m_start in range(0, grid[2], 32768):

                    pid_m_end = min(pid_m_start + 32768, grid[2])
                    small_grid = (grid[0], grid[1], pid_m_end - pid_m_start)

                    bk_par_sparse._bk_triton_sparse_par_kernel[small_grid](
                        node_flows = node_flows, 
                        node_mars = node_mars, 
                        element_mars = element_mars, 
                        mparams = params, 
                        param_flows = param_flows, 
                        nids = nids, 
                        cids = cids, 
                        pids = pids,
                        pfids = pfids,
                        pid_m_offset = pid_m_start,
                        num_edges = num_edges,
                        batch_size = batch_size,
                        allow_modify_flows = allow_modify_flows,
                        logspace_flows = logspace_flows,
                        BLOCK_M = BLOCK_M,
                        BLOCK_K = BLOCK_K,
                        BLOCK_B = BLOCK_B,
                        TILE_SIZE_B = TILE_SIZE_B,
                        B_NUM_BLOCKS = B_NUM_BLOCKS,
                        propagation_alg_id = propagation_alg_id,
                        negate_pflows = negate_pflows,
                        **propagation_alg_kwargs
                    )

        else:
            if grid[2] <= 32768:
                bk_par_sparse._bk_triton_sparse_tempered_par_kernel[grid](
                    node_flows = node_flows, 
                    node_mars_tempered = kwargs["node_mars_tempered"], 
                    element_mars = element_mars, 
                    mparams = params, 
                    param_flows = param_flows, 
                    nids = nids, 
                    cids = cids, 
                    pids = pids,
                    pfids = pfids,
                    pid_m_offset = 0,
                    num_edges = num_edges,
                    batch_size = batch_size,
                    BLOCK_M = BLOCK_M,
                    BLOCK_K = BLOCK_K,
                    BLOCK_B = BLOCK_B,
                    TILE_SIZE_B = TILE_SIZE_B,
                    B_NUM_BLOCKS = B_NUM_BLOCKS,
                    negate_pflows = negate_pflows,
                    pflow_temperature = pflow_temperature
                )
            
            else:
                # TODO: This is a temporal fix...
                for pid_m_start in range(0, grid[2], 32768):

                    pid_m_end = min(pid_m_start + 32768, grid[2])
                    small_grid = (grid[0], grid[1], pid_m_end - pid_m_start)

                    bk_par_sparse._bk_triton_sparse_tempered_par_kernel[small_grid](
                        node_flows = node_flows, 
                        node_mars_tempered = kwargs["node_mars_tempered"], 
                        element_mars = element_mars, 
                        mparams = params, 
                        param_flows = param_flows, 
                        nids = nids, 
                        cids = cids, 
                        pids = pids,
                        pfids = pfids,
                        pid_m_offset = pid_m_start,
                        num_edges = num_edges,
                        batch_size = batch_size,
                        BLOCK_M = BLOCK_M,
                        BLOCK_K = BLOCK_K,
                        BLOCK_B = BLOCK_B,
                        TILE_SIZE_B = TILE_SIZE_B,
                        B_NUM_BLOCKS = B_NUM_BLOCKS,
                        negate_pflows = negate_pflows,
                        pflow_temperature = pflow_temperature
                    )

        return None

    def _backward_pytorch(self, node_flows, element_flows, params, node_mars, 
                          element_mars, param_flows, nids, cids, pids, pfids, 
                          chids, parids, parpids, cs_block_size, propagation_alg: str = "LL", 
                          logspace_flows: bool = False, negate_pflows: bool = False, 
                          accumulate_ch_flows: bool = False):
        """
        Back pass of sum layers with native pytorch.
        
        Parameters:
        `node_flows`:   [N, B]
        `element_flows: [M, B]
        `params`:       [E]
        `node_mars`:    [N, B]
        `element_mars`: [M, B]
        `param_flows`:  [E]
        `chids`:        [ng]
        `parids`:       [ng, c]
        `parpids`:      [ng, c]
        """

        assert propagation_alg == "LL"

        # fp32 math whatever the parameters are stored in (`params.log()` would otherwise run in bf16); the identity at
        # fp32
        params = params.float()

        # Flows w.r.t. input elements (product nodes)
        if chids is not None:
            self._backward_pytorch_ele_kernel(
                node_flows, element_flows, params, node_mars, element_mars, 
                param_flows, chids, parids, parpids, cs_block_size, logspace_flows,
                accumulate_ch_flows = accumulate_ch_flows
            )

        # Flows w.r.t. parameters
        if param_flows is not None and nids is not None:
            self._backward_pytorch_par_kernel(
                node_flows, params, node_mars, element_mars, param_flows, 
                nids, cids, pids, pfids, self.block_size, logspace_flows,
                negate_pflows
            )

    @torch.compile
    def _backward_pytorch_ele_kernel(self, node_flows: torch.Tensor, element_flows: torch.Tensor, 
                                     params: torch.Tensor, node_mars: torch.Tensor, 
                                     element_mars: torch.Tensor, param_flows: Optional[torch.Tensor], 
                                     chids: torch.Tensor, parids: torch.Tensor, parpids: torch.Tensor,
                                     cs_block_size: int, logspace_flows: bool, accumulate_ch_flows: bool):

        num_nblocks = chids.size(0)
        num_eblocks = parids.size(1)
        parids = (parids[:,:,None].repeat(1, 1, self.block_size)
                  + torch.arange(0, self.block_size, device = parids.device)).reshape(
            num_nblocks, num_eblocks * self.block_size)
        parpids = (parpids[:,:,None] + torch.arange(0, self.block_size, device = parids.device)).reshape(
            num_nblocks, num_eblocks * self.block_size)

        chids = (chids[:,None].repeat(1, cs_block_size)
                 + torch.arange(0, cs_block_size, device = chids.device)).reshape(num_nblocks * cs_block_size)
        parids = parids[:,None,:].repeat(1, cs_block_size, 1).reshape(num_nblocks * cs_block_size,
                                                                      num_eblocks * self.block_size)
        parpids = (parpids[:,None,:].repeat(1, cs_block_size, 1)
                   + torch.arange(0, cs_block_size * self.block_size, self.block_size,
                                  device = parpids.device)[None,:,None]).reshape(
            num_nblocks * cs_block_size, num_eblocks * self.block_size
        )
        
        if logspace_flows:
            if accumulate_ch_flows:
                element_flows[chids] += (node_flows[parids] + params[parpids].log().unsqueeze(-1) + \
                    element_mars[chids].unsqueeze(1) - node_mars[parids]).logsumexp(dim = 1)
            else:
                element_flows[chids] = (node_flows[parids] + params[parpids].log().unsqueeze(-1) + \
                    element_mars[chids].unsqueeze(1) - node_mars[parids]).logsumexp(dim = 1)
        else:
            if accumulate_ch_flows:
                element_flows[chids] += (node_flows[parids] * params[parpids].unsqueeze(-1) * \
                    (element_mars[chids].unsqueeze(1) - node_mars[parids]).exp()).sum(dim = 1)
            else:
                element_flows[chids] = (node_flows[parids] * params[parpids].unsqueeze(-1) * \
                    (element_mars[chids].unsqueeze(1) - node_mars[parids]).exp()).sum(dim = 1)

        return None

    @torch.compile
    def _backward_pytorch_par_kernel(self, node_flows: torch.Tensor, params: torch.Tensor, node_mars: torch.Tensor, 
                                     element_mars: torch.Tensor, param_flows: torch.Tensor, nids: torch.Tensor, 
                                     cids: torch.Tensor, pids: torch.Tensor, pfids: torch.Tensor, ns_block_size: int,
                                     logspace_flows: bool, negate_pflows: bool):

        num_nblocks = nids.size(0)
        num_edges = cids.size(1)
        nids = (nids[:,None].repeat(1, self.block_size) + \
            torch.arange(0, self.block_size, device = nids.device)[None,:]).reshape(num_nblocks * self.block_size)
        cids = cids[:,None,:].repeat(1, self.block_size, 1).reshape(num_nblocks * self.block_size, num_edges)
        pids = (pids[:,None,:].repeat(1, self.block_size, 1) + \
            torch.arange(0, self.block_size, device = cids.device)[None,:,None]).reshape(
                num_nblocks * self.block_size, num_edges)
        pfids = (pfids[:,None,:].repeat(1, self.block_size, 1) + \
            torch.arange(0, self.block_size, device = cids.device)[None,:,None]).reshape(
                num_nblocks * self.block_size, num_edges)

        if logspace_flows:
            parflows = (node_flows[nids].exp().unsqueeze(1) * params[pids].unsqueeze(-1)
                        * (element_mars[cids] - node_mars[nids].unsqueeze(1)).exp()).sum(dim = 2)
        else:
            parflows = (node_flows[nids].unsqueeze(1) * params[pids].unsqueeze(-1)
                        * (element_mars[cids] - node_mars[nids].unsqueeze(1)).exp()).sum(dim = 2)

        for i in range(num_nblocks):
            sid, eid = ns_block_size * i, ns_block_size * (i + 1)
            if negate_pflows:
                param_flows[pfids[sid:eid,:]] -= parflows[sid:eid,:]
            else:
                param_flows[pfids[sid:eid,:]] += parflows[sid:eid,:]

        return None

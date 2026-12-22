from __future__ import annotations

import os
import torch
from typing import Any, Optional, Sequence, Tuple


# Elements per tile for the shared dual-EM kernels' HEURISTIC default -- `candidates[0]` in
# `_em_tile_candidates`, i.e. what runs with `PYJUICE_AUTOTUNE=0`. The autotuner spans a wider range,
# so it is a seed rather than a cap; 1024 because these kernels keep ~3x the live tiles of a plain
# scatter and 4096 spills. The older BlockScale-specific name is still honoured.
_EM_TILE_BUDGET = int(os.environ.get("PYJUICE_DUAL_EM_TILE",
                                     os.environ.get("PYJUICE_BLOCKSCALE_EM_TILE", "1024")))

_SM_COUNT = {}
_L2_BYTES = {}                           # device -> its L2's bytes (`SumParameterization._fold_master`)


def _sm_count(device):
    """SM count, cached: the dual-EM launcher sizes its grid against it once per partition per call."""
    import torch
    idx = torch.cuda.current_device() if device is None else torch.device(device).index
    if idx is None:
        idx = torch.cuda.current_device()
    n = _SM_COUNT.get(idx)
    if n is None:
        n = _SM_COUNT[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return n


class SumParameterization():
    """
    Base class of the *external parameterizations* of a sum node.

    A `SumParameterization` describes how per-sample, externally supplied tensors modify the effective
    parameters of a :class:`~pyjuice.nodes.ParameterizedSumNodes`. It is the sum-node counterpart of
    :class:`~pyjuice.nodes.distributions.Distribution` for input nodes: the node holds the descriptor,
    the descriptor owns the semantics (the tensor layout and the math the layer applies), and the
    compiled circuit groups nodes into layers by :func:`get_signature`, so a mode never shares a
    compiled layer -- or a kernel -- with a different mode.

    The descriptor is pure configuration: it holds no tensors and no per-call state. The external
    tensors are owned by the caller, are **not** EM-trained by the node, and are supplied per call

    .. code-block:: python

        lls = pc(x, sum_external_params = {ns: tensors})

    with the matching per-sample gradients written back through

    .. code-block:: python

        pc.backward(x, sum_external_params_grad = {ns: grad_tensors})

    They are validated against :func:`tensor_shapes` during the forward pass. The shared parameters
    keep training through the ordinary EM / gradient path, unchanged.
    """

    def get_signature(self) -> str:
        """
        Get the signature of the current parameterization.

        Sum nodes are grouped into layers by (block size, signature), and one layer compiles a single
        set of kernels, so two nodes may only share a layer if their signatures match. Any setting
        that the kernels specialize on must therefore appear in the signature.
        """
        raise NotImplementedError()

    #: Whether this parameterization computes the layer's node values ITSELF, making the standard
    #: sum-layer forward redundant. `False` -- the default -- means the standard forward runs first and
    #: the descriptor then corrects what it wrote, which is possible whenever the correction can be
    #: recovered from the shared total. A parameterization that reweights the per-edge-block partial
    #: sums cannot do that (the partials are gone once the standard kernel has summed them), so it sets
    #: this and takes over the whole computation.
    replaces_shared_forward: bool = False

    #: Whether the parameterization's kernels take the circuit's bf16 copy of fp32 parameters that several sum layers
    #: share (`TensorCircuit._param_operands`), for those whose products are bf16: `forward_layer`'s `op_params`, and
    #: in the backward the layer's per-call copy (`SumLayer._bk_copy`, the element-flow hook's `op`). `False` -- the
    #: default -- leaves such a layer on `params`.
    reads_param_operands: bool = False

    #: The least parameters a layer of this parameterization reads a sample (`SumLayer.num_edges`) for it to take that
    #: copy (`TensorCircuit._param_operand_groups`), beside the circuit's rule on the work, those times the batch: for
    #: kernels on the copy whose host cost only a large layer's GPU savings repay. 0 -- the default -- adds none.
    param_operands_min_edges: int = 0

    #: The least work -- the parameters a layer reads a sample times the columns its kernels run at -- from which a layer
    #: of this parameterization takes that copy (`TensorCircuit._param_operand_groups`), in place of the circuit's own
    #: bound (`_COPY_MIN_WORK`: a host-bound step's guard), for kernels that read their parameters from the copy alone; a
    #: layer group takes the least of its layers'. None -- the default -- the circuit's.
    param_operands_min_work: Optional[int] = None

    def stream_fusion_accepts(self, layer, extra: frozenset) -> bool:
        """Whether this parameterization's passes of `layer`, handed the product layer group below (`stream_children`,
        where it sets `fuses_stream_children`: that group's own passes then not run), honor a call's options beyond the
        plain regime's -- `extra` their names (`TensorCircuit._stream_fusion_groups`, `_stream_fusion_bk_groups`;
        `SumLayer.stream_fusion_accepts`): typically the options its own passes read, which it takes alike with or
        without the product layer. The default honors none: a call with any keeps the product layer's passes."""
        return not extra

    def param_operand_columns(self, batch_size: int) -> int:
        """The columns this parameterization's kernels on that copy run at, for a pass of `batch_size` samples -- what
        the circuit's rule on the copy reckons a layer's work with, and its least columns (16: below them the kernels
        are fp32 in every mode; `TensorCircuit._param_operand_groups`): the batch itself, unless its kernels widen it."""
        return batch_size

    #: The backward counterpart. `False` -- the default -- means the standard element-flow and
    #: param-flow kernels run and the descriptor corrects what they wrote. A parameterization whose
    #: effective parameters vary PER EDGE BLOCK cannot be served that way: the standard kernels sum
    #: every parent of a child before the correction could be applied, and `sum_e w_e X_e` is not
    #: recoverable from `sum_e X_e`. Such a parameterization sets this and owns both flows, exactly as
    #: `replaces_shared_forward` makes it own the node values.
    replaces_shared_backward: bool = False

    #: Whether this parameterization's backward can leave out its children's flows where no one reads them: a call of
    #: `TensorCircuit.backward(keep_input_flows = False)` whose input layers below a layer's product group read none of
    #: their nodes' flows (no parameter flows to make, no evidence gradient asked) hands the layer `skip_child_flows`
    #: (`ParameterizedSumLayer.backward`: the layer's `_bk_skip_child_flows`), and such a parameterization's kernels then
    #: make neither the element flows nor the children's node flows -- the gradients and the statistics as ever.
    #: `False` -- the default -- writes them all.
    skips_child_flows: bool = False

    #: Whether the layers this parameterization serves take their children's values from a SOURCE (`children_source`:
    #: `(src, row_stride, offsets, first_node)`, an input layer's `Distribution.value_source`) alongside the product group
    #: below handed over (`stream_children`, products of one child each) -- read there by its kernels, or the products'
    #: values formed from it (`form_elements_source`) -- so that a forward keeping no input node's value
    #: (`TensorCircuit.forward(keep_input_values = False)`) may leave that input layer unrun. `False`: never handed one.
    reads_value_sources: bool = False

    #: Whether a backward of the layers this parameterization serves takes `param_flows_mask` (`TensorCircuit.backward`):
    #: the samples whose flows its parameter flows -- and denominator flows -- take, every sample's node flows and
    #: gradients as without it. `False` -- the default -- refuses a mask (NotImplementedError) where it would serve a
    #: call: the hooks may add statistics of their own from the node flows.
    honors_param_flows_mask: bool = False

    #: Whether the backward writes `d LL / d(external parameters)` into the gradient buffer. `True` --
    #: the default -- is the complete parameterization. A descriptor that contributes the element and
    #: parameter flows but not yet its own gradient sets this to `False`, which leaves `pc.backward()`
    #: and the EM optimizers fully working and makes `pc.get_external_params_grad` say plainly that the
    #: gradient is unavailable, rather than returning the zeroed buffer as though it were an answer.
    computes_external_grads: bool = True

    #: Whether external tensors of zeros leave a node its shared parameters alone. A decoder session (`juice.decoder`),
    #: whose calls may bring the parameters of some node groups at a time, then reads zeros for a layer's groups that were
    #: given none yet beside some that were. `False` -- the default -- and it asks for all of a layer's groups at once.
    zeros_are_neutral: bool = False

    #: Whether this parameterization's M-step needs the DENOMINATOR flow buffer -- a second
    #: accumulator, alongside the ordinary observed flow `F+` in `param_flows`, holding whatever
    #: per-mini-batch statistic the conditional M-step divides by. `False` -- the default -- trains
    #: through the plain single-flow M-step `theta <- normalize(F+)`. A parameterization whose
    #: per-sample effective parameters carry a normalizer that itself depends on `theta` (so
    #: `normalize(F+)` is not exact EM) sets this: the PC then allocates `pc.denom_param_flows`, the
    #: layer accumulates into it, and the M-step becomes the conditional
    #: `theta <- normalize(theta * F+ / F-)`. A plain sum layer -- and any PC with no such
    #: parameterization -- never allocates the buffer and pays nothing.
    #:
    #: The buffer's LAYOUT belongs to the parameterization, not to the PC: it is sized by
    #: :func:`denom_flow_sizes` and is NOT addressed by `pfids`. That is what keeps it cheap -- `F-` is
    #: usually far more compressible than `F+`. `BlockScale` stores the gate-space contraction
    #: `W[node, gate]`, `gate_cbs` times smaller than a param-flow mirror (MEASURED 64x at a 1024-state
    #: gated HMM, 128x at 2048, where the mirror was 13.6% / 18.5% of peak training memory), and
    #: reconstructs `F-[n,c] = theta[n,c] * W[n, g(c)]` at M-step time.
    requests_denom_param_flows: bool = False

    #: Whether a circuit may capture the passes of this parameterization's layers in a CUDA graph. OFF
    #: unless a subclass declares it: a replay runs none of the hooks' Python, and a recording call runs
    #: it twice, so a parameterization may set this only when its hooks leave nothing on the host beyond
    #: what :func:`cuda_graph_state` returns -- no counters, no caches whose entries a later pass relies on
    #: being refreshed. Host syncs are fine (the capture fails and the pass stays eager).
    cuda_graph_safe: bool = False

    def cuda_graph_safe_call(self, layer, kind: str, batch_size: int, options: dict) -> bool:
        """
        Whether a circuit may capture THIS pass of `layer` -- `kind` "forward" or "backward", at `batch_size`
        samples, its inner layers called with `options` (the pass's keyed options: the buffers aside, the
        input layers' per-call evidence left out, `Distribution.call_kwargs`) -- in a CUDA graph. Asked on
        every pass that may record or replay one, a False keeping that pass eager; a parameterization whose
        passes are graph-safe only in some calls overrides this. The default, :attr:`cuda_graph_safe`.

        A True is the contract of :attr:`cuda_graph_safe` for that pass -- its hooks leave nothing on the
        host but :func:`cuda_graph_state`, nothing launched once -- and more: every tensor its captured
        launches read either keyed (the pass's buffers and options, by address) or refreshed IN PLACE each
        call by what runs eagerly (the input layers; the staging, whose copy this parameterization asks
        for where it may be captured: :func:`stages_by_copy`), so that a replay reads this call's values.
        """
        return self.cuda_graph_safe

    def cuda_graph_safe_layers(self, layers, kind: str, batch_size: int, options: dict) -> bool:
        """
        :func:`cuda_graph_safe_call` of every one of `layers` -- the circuit's inner layers of this parameterization
        that decide call by call --, asked once a pass that may record or replay a graph: True where every one is
        graph-safe for it. The default asks each; a parameterization whose layers' answers share their work overrides
        this.
        """
        return all(self.cuda_graph_safe_call(layer, kind, batch_size, options) for layer in layers)

    def restore_cuda_graph_states(self, layer_states) -> None:
        """
        :func:`restore_cuda_graph_state` of every `(layer, state)` of `layer_states` -- the circuit's stateful inner
        layers of this parameterization --, after a replay, at once. The default restores each.
        """
        for layer, state in layer_states:
            self.restore_cuda_graph_state(layer, state)

    def stages_by_copy(self, ns, batch_size: int) -> bool:
        """
        Whether this call's forward copies `ns`'s external tensors into the staging buffer -- at one
        address call after call, which a replayed CUDA graph reads -- where they could be handed to the
        layers in place (:func:`reads_in_place`): True wherever a pass of `ns`'s layer may be captured at
        this batch size (:func:`cuda_graph_safe_call`; a False there costs only the copy). The default,
        :attr:`cuda_graph_safe`.
        """
        return self.cuda_graph_safe

    def cuda_graph_state(self, layer):
        """
        The host-side state a pass of `layer` leaves for a later pass to read, or None (see
        :func:`pyjuice.layer.Layer.cuda_graph_state`). A parameterization whose forward stores something
        on the layer for its backward or its sampler must return it here, or a replayed forward would
        leave the state of an earlier call in place.
        """
        return None

    def restore_cuda_graph_state(self, layer, state) -> None:
        """Put back what :func:`cuda_graph_state` returned after a graph of the pass was recorded."""
        pass

    def backward_reads_child_values(self, layer) -> bool:
        """
        Whether the backward of `layer` reads its children's values from what the layer's last FORWARD kept, rather than
        from `element_mars`. A decoder session (`juice.decoder`) starts a conditional's top-down pass at node groups whose
        outsides it holds, without their own forward since the evidence below them changed: where this says so it runs
        that forward first. True by default -- right for any parameterization, at the cost of that forward --; False where
        what the forward keeps is made of the parameters alone (`log Z`).
        """
        return True

    def low_rank_terms(self, ns):
        """
        The per-sample scale of a sum node vector as a decoder session's path kernels take it
        (`pyjuice/queries/decoder/paths.py`): `(terms, prior)` -- the low-rank terms of its exponent in the order their pairs
        of tensors are given (each a :class:`~.low_rank.LowRankTerm`), and whether a prior over the children, its log `C [B,
        N]`, follows them --, its effective parameters `theta exp(sum of the terms + C)` normalized over the children. None
        (the default): not of that form, and such a session runs the layer's own passes.
        """
        return None

    def drop_device_caches(self, layer) -> None:
        """
        Forget what this parameterization keeps for `layer` on a device -- plans, scratch buffers, per-pass
        state: `layer` moved to another one (`TensorCircuit.to`), and its next pass rebuilds them there. Every
        such cache must be rebuilt when missing. Here: the dual-flow EM plans; a parameterization with caches of
        its own extends this.
        """
        layer.__dict__.pop("_dual_em_plan_cache", None)
        self.__dict__.pop("_dual_em_consts", None)

    def denom_flow_sizes(self, layer) -> "list":
        """
        How many floats of `pc.denom_param_flows` this layer needs, one entry per FORWARD PARTITION.

        Called once, at compile time, for every layer whose parameterization
        :attr:`requests_denom_param_flows`. The PC concatenates the sizes over layers, allocates one
        flat buffer, and hands each layer where its slices sit (`layer.denom_flow_slices`, one
        `(offset, size)` per forward partition); the
        parameterization decides what lives inside. Sizes must be derivable from the compiled tables
        alone -- `layer.partitioned_nids[pid].size(0)`, `layer.partitioned_cids[pid].size(1)`,
        `layer.block_size` -- because the buffer is allocated before the first forward pass.
        """
        raise NotImplementedError(
            f"{self.get_signature()} requests the denominator flow buffer but does not implement "
            "`denom_flow_sizes`, so the PC cannot size it."
        )

    def storage_owner(self, ns):
        """
        The node whose staging slots `ns` uses.

        Identity by default: every node gets its own slots. A parameterization may return a DIFFERENT
        node to make several nodes share one set of external tensors -- e.g. along a parameter-tying
        relation, so one factor pair serves every copy of a tied layer. Sharing changes two things for
        the caller: tensors are supplied once, for the owner, and the gradient returned for the owner is
        the SUM over every node that shares it.
        """
        return ns

    def initializes_grads(self, ns) -> bool:
        """
        Whether the BACKWARD initializes the gradient destinations of `ns` it writes in place (those the
        forward's tensors were read in place for, :func:`reads_in_place`): each one's first writer stores into
        every element of it, or zeroes it before adding (`StagedExternalParams.claim` / `init_grads`). Where
        every node of a backward's destinations says so, the circuit hands them over unzeroed (`fresh`),
        zeroing at the backward's end what no writer claimed. False by default: zeroed beforehand.
        """
        return False

    def takes_external_rows(self, ns) -> bool:
        """
        Whether this parameterization's passes take `external_params_rows`: the batch's samples reading rows of the
        external tensors through a map (sample b reads row `rows[b]`; the tensors staged at their own batch, the map in
        the passes' keywords as `EXTERNAL_PARAMS_ROWS_KWARG`) -- so samples sharing a row of tensors can share the work
        their tensors alone determine (a conditional's two passes in one batch). The gradients stay per sample: the
        backward writes them at the batch's rows -- unless the destinations fold (`StagedExternalParams.fold`, the
        private signs of `pc(..., differentiable = True)`): then at the tensors' rows, each sample's times its sign.
        False by default: the circuit then refuses the map.
        """
        return False

    def per_sample_slots(self, ns) -> tuple:
        """
        The slots of `ns`'s tensors read BY SAMPLE also where `external_params_rows` maps the samples onto rows of the
        others (:func:`takes_external_rows`): their batch is the call's, the others' the map's tensors' own; their
        gradients stay per sample (where the destinations fold, each times its sample's sign). Such slots are read in
        place (:func:`reads_in_place`). None by default.
        """
        return ()

    def child_prior_slot(self, ns) -> Optional[int]:
        """
        Which of `ns`'s tensors is a log prior over its children, `[B, num_ch_nodes]` by sample, added to the exponent of
        every node's weights: what `TensorCircuit.register_child_mass` adds the children's log masses to. None (the
        default): it takes none, and its children cannot be weighed so.
        """
        return None

    def gives_node_mass(self, ns) -> bool:
        """
        Whether the nodes of `ns` have masses, `sum_c exp(score of the child c)` with the scores what its external tensors
        give (:func:`log_node_mass`), for the sum nodes above to weigh them by (`TensorCircuit.register_child_mass`).
        Its backward then adds the gradient through them to that of its tensors, for each node vector
        `StagedExternalParams.child_mass_terms` has terms for, and marks them (`MassTerm.added`); the statistics of the EM
        take none of it. False by default.
        """
        return False

    def log_node_mass(self, layer, ns, tensors: Tuple, rows, batch_size: int) -> torch.Tensor:
        """
        `[batch_size, num_nodes]` float32: the log mass of each node of `ns`, a node vector of `layer`, under `tensors`
        (:func:`gives_node_mass`) -- the stored parameters not in it. `rows`: the map of rows the samples read the tensors
        through (long, on their device; :func:`per_sample_slots` by sample), or None.
        """
        raise NotImplementedError(f"{self.get_signature()} has no node masses.")

    def reads_in_place(self, ns) -> bool:
        """
        Whether the FORWARD pass hands `ns`'s tensors to the layers as the caller gave them -- views of the
        caller's own tensors, no staging copy -- rather than copying them into the staging buffer.

        False by default. A parameterization returning True stores its tensors in the caller's layout
        (:func:`storage_perm` None, the default :func:`to_storage`) and its kernels take each tensor's batch
        stride as it comes (every axis but the batch contiguous; a tensor that is not is copied as before).
        What the copy guaranteed is kept: the views hold the caller's tensors alive until the next forward
        (a differentiable call's: until its autograd backward has run, `_release_external_params`), and
        the backward refuses to run if one of them was modified in place in between
        (`Tensor._version`; a tensor made under `torch.inference_mode` has none: not told). So do the other stagings: a
        draw's, and a decoder session's, which holds them until a call gives others. Not where the
        parameterization is :attr:`cuda_graph_safe`: a graph replays the addresses its capture read, which
        only the staging buffer keeps (such a node is copied whatever this returns).
        """
        return False

    def external_dtypes(self, ns) -> Tuple[torch.dtype, ...]:
        """
        The dtypes `ns`'s external tensors may come in: float32 alone by default. A parameterization whose
        kernels read another where the tensors lie (:func:`reads_in_place`) lists it too; a tensor of it that
        is copied into the staging buffer instead is converted to float32 there.
        """
        return (torch.float32,)

    def validate_ns(self, ns) -> None:
        """
        Check that `ns` is compatible with this parameterization. Called once, at node construction.

        :param ns: the sum nodes carrying this parameterization
        :type ns: ParameterizedSumNodes
        """
        pass

    #: Whether a sum node's effective parameters depend on the VALUE of the leaf beside it in its one parent product
    #: (`LowRank(top_k)`: the token that leaf emits). The circuit then finds that leaf at compile time -- one parent
    #: product, one input node vector in it, paired node i with node i, checked by :func:`validate_sibling_leaf` --
    #: notes it on the layer (`_sibling_leaves[id(ns)]`: the leaf, its input layer, its variable) and on the leaf's
    #: input layer (`_read_by_sums`), and hands the layer the call's inputs (`_inputs`, `[B, num_vars]`). A missing
    #: value is the parameterization's to sum out: the circuit it defines must stay smooth and decomposable.
    reads_sibling_leaf: bool = False

    def validate_sibling_leaf(self, ns, leaf) -> None:
        """Check, at compile time, the leaf whose value the effective parameters of `ns` read (:attr:`reads_sibling_leaf`)."""
        pass

    def input_forward(self, layer, data, node_mars, kwargs) -> None:
        """
        For a parameterization of INPUT nodes (`juice.inputs(..., parameterization = ...)`): the values of `layer`'s node
        vectors that were given tensors, written over the distribution's (its missing mask applies after); `data`
        `[num_vars, B]` and `kwargs` the call's evidence as the caller gave it.
        """
        raise NotImplementedError(f"{self.get_signature()} does not parameterize input nodes.")

    def input_forward_replaces(self, layer, kwargs) -> bool:
        """
        Whether this call's :func:`input_forward` writes every node value of `layer` (each of its node vectors was given
        tensors) -- the distribution's own forward kernels are then skipped, their values overwritten anyway --, and
        :func:`input_backward` then does the layer's whole backward. False by default.
        """
        return False

    def input_backward(self, layer, data, node_flows, node_mars, kwargs, logspace_flows: bool = False,
                       missing_mask = None, batch_first: bool = True, compute_param_flows: bool = True) -> bool:
        """
        The backward of an input layer whose node vectors were given tensors -- its parameter flows, the evidence's and
        the tensors' gradients --: True, done (the distribution's own backward does not run); False, none were given.
        """
        raise NotImplementedError(f"{self.get_signature()} does not parameterize input nodes.")

    def input_conditional(self, layer, node_flows, kwargs, rows: dict, num_rows: int, over_candidates: bool = False):
        """
        `juice.queries.conditional` of an input layer whose node vectors were given tensors (:func:`input_forward_replaces`):
        `[B, num_rows, num_cats]`, the posterior of each target variable `v` in row `rows[v]`, from the backward's
        log-space `node_flows` -- with `over_candidates`, `[B, num_rows, C]` over each target's candidates (the
        evidence's `soft_evidence_cat_ids`, in their order) --; the rows of the variables the layer has none of, zero.
        `kwargs` holds what the inner layers' backward recorded for it (`QUERY_RECORDS_KWARG`).
        """
        raise NotImplementedError(f"{self.get_signature()} does not answer conditional queries of input nodes.")

    def input_sample(self, layer, samples, node_flows, kwargs, seed = None) -> bool:
        """
        `juice.queries.sample`'s draw of an input layer: a value for each sample's selected node of the layer (`node_flows`
        1 there) into `samples [num_vars, B]`; True, done. False (the default): the distribution's own draw -- refused
        where the layer's node vectors were given tensors (:func:`input_forward_replaces`), which it would ignore.
        `kwargs` holds what the inner layers' draws recorded for it (`QUERY_RECORDS_KWARG`).
        """
        if self.input_forward_replaces(layer, kwargs):
            raise NotImplementedError(f"{self.get_signature()} does not draw samples of input nodes it was given "
                                      f"tensors for.")
        return False

    def tensor_shapes(self, ns, batch_size: int) -> Tuple[Tuple[int,...],...]:
        """
        Shapes of the external tensors this parameterization consumes, for `ns` at `batch_size`, in
        the order the tensors are supplied. This is the layout the caller must produce and against
        which the forward pass validates.
        """
        raise NotImplementedError()

    def storage_shapes(self, ns, batch_size) -> Tuple[Tuple[int,...],...]:
        """
        Shapes the external tensors are *stored* in inside the PC's staging buffer.

        The caller's layout and the kernels' preferred layout need not agree: staging copies, so it
        can transpose for free-ish while the caller still hands over whatever their own head produced.
        Defaults to storing exactly what the caller supplies.

        :note: every axis except the batch axis must be batch-independent, so that a slot's size is
               proportional to the batch size. That is what lets the compiled index tensors express
               offsets in per-batch units and stay valid across batch sizes.
        """
        return self.tensor_shapes(ns, batch_size)

    def storage_perm(self) -> Optional[Tuple[int,...]]:
        """
        Permutation taking the caller's axis order to :func:`storage_shapes`' order, or `None` when
        they agree. Applied to the caller's tensor during staging.
        """
        return None

    def storage_offsets(self, ns):
        """
        Where each edge block's entry begins within each storage slot, in per-batch units, as one
        `long` tensor per slot indexed by edge-block id -- or `None` for the default layout.

        The default is `[E, ...rest, B]`: one contiguous entry per edge block, in edge-block order, so
        the offset is `edge_block * prod(rest)` and the layer computes it itself. Override when storage
        is indexed by something other than the edge block, so that the compiled tables point at the
        right place and staging stays a copy rather than a gather.
        """
        return None

    def to_storage(self, ns, tensors: Tuple) -> Tuple:
        """
        Map the caller's tensors into :func:`storage_shapes`' layout, ready to be copied.

        The default applies :func:`storage_perm`, which covers any parameterization whose two layouts
        differ only in axis order. Override when they differ in SHAPE -- when the caller's layout is
        the one that reads naturally for the model and the storage layout is the one the kernels index,
        and getting from one to the other needs a gather rather than a transpose.

        :param tensors: the caller's tensors, already validated against :func:`tensor_shapes`.
        :returns: one tensor per storage slot, each matching :func:`storage_shapes`. They are copied,
                  so arbitrary strides are fine and a contiguous result is not required.
        """
        perm = self.storage_perm()
        if perm is None:
            return tuple(tensors)

        return tuple(tensor.permute(perm) for tensor in tensors)

    def from_storage(self, ns, tensors: Tuple) -> Tuple:
        """
        The inverse of :func:`to_storage`, used to hand gradients back in the caller's layout.

        Must invert `to_storage` exactly, so that a gradient lines up element-for-element with the
        tensor the caller supplied. Where `to_storage` gathers, this scatters -- and any entry of the
        caller's layout that storage has no slot for takes a zero gradient, which is correct: nothing
        in the model read it.
        """
        perm = self.storage_perm()
        if perm is None:
            return tuple(tensors)

        inverse = tuple(perm.index(axis) for axis in range(len(perm)))
        return tuple(tensor.permute(inverse) for tensor in tensors)

    def compile(self, layer) -> None:
        """
        Compile the indices and other tensors this parameterization's kernels need, called once when
        `layer` is built.

        By this point the layer has built the generic per-`ns` metadata -- one
        :class:`~pyjuice.layer.parameterized_sum_layer.ExternalNodeInfo` per `ns` in
        `layer.external_node_infos`, giving the mapping from the node's `edge_ids` columns to global
        node and element ids -- which is usually the starting point for anything further.

        Register whatever is derived through the layer, not on `self`:

        .. code-block:: python

            def compile(self, layer):
                tables = [build_table(ns_info) for ns_info in layer.external_node_infos]
                layer.register_parameterization_buffers("edge_table", tables)   # -> ns_info.edge_table

        :func:`~pyjuice.layer.ParameterizedSumLayer.register_parameterization_buffers` takes one tensor per
        `ns` and exposes it as an attribute of that `ns_info`;
        :func:`~pyjuice.layer.ParameterizedSumLayer.register_parameterization_buffer` takes a single
        layer-wide tensor. Either way the layer owns the storage, so `.to(device)` moves it and
        `state_dict` sees it. Non-tensor state (caches, autotuned choices) can be set as a plain
        attribute on `layer`.

        :note: do NOT keep compiled state on the descriptor. One descriptor instance is shared by
               every node constructed with it -- including tied duplicates, which live in *different*
               layers -- so per-layer state stored on `self` would be overwritten by whichever layer
               compiles last. The descriptor is stateless configuration.

        :param layer: the layer that compiled these nodes
        :type layer: ParameterizedSumLayer
        """
        pass

    def forward(self, layer, ns_info, tensors, node_mars, element_mars, params, **kwargs) -> None:
        """
        Turn the shared-parameter node values into the effective ones, in place.

        Called once per `ns` after the standard sum-layer forward has run, so on entry
        `node_mars[ns_info.nid_start:ns_info.nid_end]` holds the value each node takes under the
        SHARED parameters alone. On exit it must hold the value under the effective parameters. The
        shared kernels are not re-run and not modified, so a parameterization is responsible for
        expressing its effect as a correction to what they produced.

        :param layer: the layer being evaluated
        :type layer: ParameterizedSumLayer

        :param ns_info: compiled metadata for the `ns` these tensors belong to
        :type ns_info: ExternalNodeInfo

        :param tensors: the validated external tensors supplied for `ns_info.ns`
        :type tensors: Tuple[torch.Tensor,...]
        """
        raise NotImplementedError()

    def forward_layer(self, layer, ns_tensors, node_mars, element_mars, params, **kwargs) -> None:
        """
        Apply the parameterization to a whole layer, once per forward pass.

        The default loops the layer's nodes and calls :func:`forward` per node, which is the simplest
        thing to implement. Override it when the kernels can span several nodes in one launch -- the
        compiled index tensors are laid out per FORWARD PARTITION, covering every node of the layer,
        so a partition-level launch needs no per-node arguments at all.

        :param ns_tensors: `[(ns_info, tensors), ...]` for the nodes that were given external tensors
        """
        for ns_info, tensors in ns_tensors:
            self.forward(layer, ns_info, tensors, node_mars, element_mars, params, **kwargs)

    def pre_backward(self, layer, ns_info, tensors, node_flows, element_flows, node_mars,
                     element_mars, params, **kwargs) -> None:
        """
        Prepare the buffers so that the *standard* sum-layer backward, run immediately afterwards and
        unmodified, computes the flows of the SHARED component of the parameters.

        Called once per `ns` before the standard backward. Anything changed here must be undone in
        :func:`post_backward`, since the buffers are shared with the rest of the circuit.
        """
        raise NotImplementedError()

    def pre_backward_layer(self, layer, ns_tensors, node_flows, element_flows, node_mars,
                           element_mars, params, **kwargs) -> None:
        """
        Layer-level counterpart of :func:`pre_backward`, mirroring :func:`forward_layer`.

        Defaults to looping over the layer's nodes; override when the whole layer can be prepared in
        one shot (the compiled tables span every node in it, so a per-node loop repeats work).
        """
        for ns_info, tensors in ns_tensors:
            self.pre_backward(layer, ns_info, tensors, node_flows, element_flows, node_mars,
                              element_mars, params, **kwargs)

    #: The tag of a layer backward's recording (`pyjuice.utils.launch_plans`): a parameterization's launch sites add
    #: their launchers with it, so the sum layer's own sites -- the standard backward between the two hooks -- never
    #: add to it, nor theirs to the sum layer's plans.
    BACKWARD_PLAN_TAG = "external_sum_backward"

    def backward_plan(self, layer, ns_tensors, ns_grad_tensors, node_mars, param_flows, denom_param_flows, kwargs):
        """
        `(key, launchers)` for a launch plan of this call's whole layer backward -- :func:`pre_backward_layer`, the
        standard backward and :func:`post_backward_layer` --, or None (the default): every call takes the full path.

        A parameterization that plans returns in `key` everything those three decide from at this call beyond what
        the layer's own key holds (`ParameterizedSumLayer.backward`: the batch, dtypes, device and flags) -- the
        state its forward left, its own options --, and in `launchers` how many launchers its launch sites add with
        `BACKWARD_PLAN_TAG` on the full path: one per unit of work, each taking `(node_flows, element_flows,
        node_mars, element_mars, params, param_flows, denom_param_flows, kwargs)` -- `kwargs` the backward's, its
        staging buffers among them -- and capturing no tensor of the call it was recorded in. Its checks of a call
        must be in the key or here: a plan's replay runs none of them.
        """
        return None

    def post_backward_layer(self, layer, ns_tensors, ns_grad_tensors, node_flows, element_flows,
                            node_mars, element_mars, params, param_flows = None,
                            denom_param_flows = None, **kwargs) -> None:
        """Layer-level counterpart of :func:`post_backward`."""
        for (ns_info, tensors), grad_tensors in zip(ns_tensors, ns_grad_tensors):
            self.post_backward(layer, ns_info, tensors, grad_tensors, node_flows, element_flows,
                               node_mars, element_mars, params, param_flows = param_flows,
                               denom_param_flows = denom_param_flows, **kwargs)

    def post_backward(self, layer, ns_info, tensors, grad_tensors, node_flows, element_flows,
                      node_mars, element_mars, params, param_flows = None,
                      denom_param_flows = None, **kwargs) -> None:
        """
        Add the external contribution to the child flows, write the per-sample gradients of the
        external tensors, and undo whatever :func:`pre_backward` changed.

        Called once per `ns` after the standard backward.

        :param grad_tensors: buffers to ACCUMULATE the per-sample gradients into, laid out exactly
                             like the external tensors, or `None` if the caller did not request
                             gradients for this `ns`. They are zeroed once per `pc.backward` before
                             any layer runs, so several nodes may share one buffer and have their
                             gradients summed into it.
        :type grad_tensors: Optional[Tuple[torch.Tensor,...]]

        :param denom_param_flows: the PC's denominator flow buffer, or `None` when no layer requested
                             it (see :attr:`requests_denom_param_flows`). A parameterization that
                             requested it accumulates its expected/normalizer statistic into its own
                             slices -- `denom_param_flows[off : off + size]` for each `(off, size)`
                             in `layer.denom_flow_slices` -- here, alongside the standard backward's
                             `F+` into `param_flows[pfid]`. The layout is the parameterization's own;
                             :func:`compute_em_correction` turns it back into `F-`.
        :type denom_param_flows: Optional[torch.Tensor]
        """
        raise NotImplementedError()

    def accumulate_denom_top_down(self, layer, node_flows, denom_param_flows, scale: float) -> None:
        """
        Add the mini-batch-EM top-down term to this layer's denominator slices.

        Called only under `step_size_rescaling` (Anemone), from `eval_top_down_probs`, and only for
        layers that :attr:`requests_denom_param_flows`. The top-down pass adds
        `scale * P_td[n] * theta[n,c]` to `param_flows[pfid(n,c)]`; the numerator and the denominator
        of the conditional M-step must be built the same way, so the SAME term has to reach `F-`.
        `node_flows[n, 0]` holds `P_td[n]` (the pass runs one "sample").

        A parameterization whose denominator is not a param-flow mirror cannot let the generic
        param-flow kernel do this -- it has to add the term in its own layout, which is why this is a
        hook rather than a second call into the standard kernel.
        """
        raise NotImplementedError(
            f"{self.get_signature()} requests the denominator flow buffer but does not implement "
            "`accumulate_denom_top_down`, so `mini_batch_em(step_size_rescaling = True)` cannot build "
            "a denominator that matches the numerator."
        )

    def collapsed_top_down(self, layer, node_flows, element_flows, params, param_flows, denom_param_flows, scale) -> bool:
        """
        The mini-batch-EM top-down step of a sum layer whose rows ran under PER-SAMPLE parameters, through the model
        they collapse to; False (the default) leaves the layer to the circuit's own step -- `P_td[n] * theta[n, c]`
        from the shared parameters, which is the model's expected counts only when every row ran under them.

        Each row has a model of its own, and the flows hold what they collapse to at a node: `F-[n, .]` is the
        posterior-weighted sum of the rows' own parameters there, so its normalized row `theta~[n, .]` is the node's
        mean conditional. With `node_flows[n]` = `P_td[n]` (one "sample") the hook

        * adds `P_td[n] * theta~[n, c]` to the children's `element_flows` (the top-down pass goes on through it), and
        * adds the term `scale * P_td[n] * (theta~[n, c] + theta[n, c]) / 2` to `F+` and to `F-`, in its own layouts:
          the collapsed half steps the entries the rows use by about the node's step `s f / (s f + (1 - s) P_td)`
          (`f` its flow), the shared half damps the entries they give almost no probability (their `F-` is tiny, and
          against it alone one observation is a step of `1 / probability`).

        A node no flow reached has no collapsed row: its shared one, as the circuit's own step does.
        """
        return False

    def input_top_down(self, layer, node_flows, scale) -> bool:
        """:func:`collapsed_top_down` for an input layer given a parameterization: the term `scale * P_td[n] x` the
        node's collapsed distribution into both phases of its flows; False (the default): the layer's own
        (`add_missing_flows`)."""
        return False

    def materialize_denom_flows(self, ns, params, denom_param_flows, denom_sources, out = None):
        """
        Rebuild `F-` for `ns`'s parameter-flow range, laid out exactly like `param_flows[pfs:pfe]`.

        THE ONE HOOK the generic conditional M-step needs. `denom_param_flows` holds whatever
        :func:`denom_flow_sizes` asked for, which is deliberately NOT required to be `F-` itself --
        a parameterization is free to accumulate any sufficient statistic and expand it here. If its
        statistic already IS `F-` in param-flow layout, this is a view:

        .. code-block:: python

            off, size = layer.denom_flow_slices[0]
            return denom_param_flows[off : off + size]

        `BlockScale` instead keeps the gate-space contraction `W[node, gate]` and expands
        `F-[n,c] = theta[n,c] * W[n, g(c)]` with a scatter kernel, which is `ch_block_size` times less
        memory to carry between backward calls.

        :param denom_sources: every `(layer, member_ns)` whose slices hold flow for THESE parameters
            -- `ns` plus every tied copy of it. Their contributions must be SUMMED here: the PC does
            not run `compute_cum_par_flows` on the denominator, because its layout is yours and not
            `pfid`-indexed. A parameterization that does store it in `pfid` space may simply fuse the
            members the same way the numerator does.
        :param out: a `pfe - pfs` tensor to write into, or `None` to return a fresh/cached one.
        """
        raise NotImplementedError(
            f"{self.get_signature()} requests the denominator flow buffer but does not implement "
            "`materialize_denom_flows`, so the conditional M-step cannot reconstruct `F-`."
        )

    def denom_kernel_spec(self, layer, denom_param_flows, pid):
        """
        How the SHARED dual-EM kernels should form `F-` for one forward partition, or `None` to
        decline the fast path (the generic torch M-step then runs).

        Returns `(mode, tensor, n_groups, group_cbs, denom_base)`:

        * `mode` -- `DENOM_DENSE` if `tensor[pfid - denom_base]` IS `F-`, or `DENOM_ROWGROUP` if
          `F-[n,c] = theta[n,c] * tensor[n, c // group_cbs]` (a per-(node, group-of-children) factor,
          laid out `[rows * block_size, n_groups]`). See `pyjuice/optim/dual_flow/dual_em.py`.
        * `n_groups` / `group_cbs` -- the row-group geometry; `(0, 1)` when unused.
        * `denom_base` -- the `pfid` origin of `tensor` in dense mode; `0` when unused.

        Implementing this is what buys a parameterization the FAST M-step. It is worth doing for
        MEMORY and not only for speed: the generic torch path has to materialize `F-` and then builds
        `ratio` / `flow` / `new_theta` on top of it, MEASURED at ~5x the parameter range in transients
        against ~1x here (20.1 MB vs 4.1 MB at a 4 MB `ns`), and 2.2x the time.

        Under parameter tying the base calls this once per member and SUMS the tensors, so every
        member's must be elementwise-addable onto the source's -- same mode, same geometry, same
        shape. It declines the fast path rather than guessing when they are not.
        """
        return None

    def _em_plan(self, ns, layer, device):
        """
        Everything the fused M-step needs that depends only on the COMPILED structure, or `None` if
        this shape is not served.

        Cached on the layer per parameter range and device. Everything in it is STRUCTURAL -- which
        rows of each partition belong to this `ns`, how many children each of their nodes has, and the
        span of `cum` -- so nothing that varies call to call belongs here.

        Declines an `ns` whose parameter and param-flow ranges differ in length, which would break the
        caller's reshape contract.
        """
        ps, pe = ns._param_range
        pfs, pfe = ns._param_flow_range
        if pfe - pfs != pe - ps:
            return None

        block_size = layer.block_size
        cache = layer.__dict__.setdefault("_dual_em_plan_cache", {})
        key = (ps, pe, str(device))
        plan = cache.get(key)
        if plan is not None:
            return plan

        # ROWS OF THIS `ns` ONLY. A partition may hold node blocks of several `ns`; selecting rows
        # here, rather than masking writes afterwards, is what keeps them separate.
        parts = []
        for pid in range(layer.num_fw_partitions):
            pids, cids = layer.partitioned_pids[pid], layer.partitioned_cids[pid]
            mine = ((pids[:, 0] >= ps) & (pids[:, 0] < pe)).nonzero().flatten()
            if mine.numel() == 0:
                parts.append(None)
                continue
            parts.append({
                "row_map": mine.to(torch.int32).contiguous().to(device),
                # children per node of each row, i.e. the torch path's `eblk_per_nb[nb] * cbs`
                "kcount": (cids != 0).sum(dim = 1).to(torch.int32).contiguous().to(device),
            })
        if all(x is None for x in parts):
            return None

        # `cum` is indexed by GLOBAL node id so it can be shared across partitions, which it must be:
        # a node's children may be split across them.
        live = [pid for pid in range(layer.num_fw_partitions) if parts[pid] is not None]
        nids = [layer.partitioned_nids[pid][parts[pid]["row_map"].long()] for pid in live]
        nid_min = min(int(t.min()) for t in nids)
        nid_max = max(int(t.max()) for t in nids)
        plan = cache[key] = {"parts": parts, "cum_base": nid_min,
                             "cum_size": nid_max + block_size - nid_min}
        return plan

    @staticmethod
    def _fold_master(params, n) -> bool:
        """Whether the fp32 master copy's check and store go into the update's own passes
        (`pyjuice/optim/dual_flow/dual_em_master.py`) for a range of `n` parameters: where its master copy is larger
        than the L2. Below, the separate sync leaves the copy in the L2 for the update's first pass and the copy back
        reads it from there, and the fused passes, reading the stored values too, are the slower (MEASURED: HMM-4096's
        64 MB copy of a 128 MB L2, 297 -> 309 us an M-step; HMM-6144's 144 MB 874 -> 776). A property of the device, not
        a timed choice: every process makes the same one (the two orders' bits differ by ~1e-7)."""
        dev = params.device
        l2 = _L2_BYTES.get(dev)
        if l2 is None:
            l2 = _L2_BYTES[dev] = (torch.cuda.get_device_properties(dev).L2_cache_size if dev.type == "cuda"
                                   else 0)
        return n * 4 > l2

    @staticmethod
    def _em_tile_candidates(block_size, num_edges, n_rows, dev):
        """
        `(TILE_SIZE_M, TILE_SIZE_K)` candidates for the shared dual-EM kernels, heuristic default first.

        `TILE_SIZE_M` MUST divide `block_size`: the kernels derive `M_TILES = BLOCK_SIZE_M //
        TILE_SIZE_M` and address `pid_y // M_TILES`, so a remainder would mis-map rows.

        Spans tile BUDGETS 1024-8192 as well as the TM/TK split, because neither alone is right
        everywhere: MEASURED, HMM 2048 prefers a 1024-element tile (3315 us against 4123 at 4096)
        while HMM 512 prefers 4096 (901 us against 1086 at 1024) -- a 20% swing in OPPOSITE
        directions, and picking one budget globally is what made 512 regress. The small tiles earn
        their place the same way: at HMM 512 a 64x64 tile leaves only 64 programs against a
        ~752-program target, so there the GRID binds rather than the tile.

        `TILE_SIZE_K` groups the normalizer's REDUCTION, so varying it reassociates
        `sum_c theta*ratio`. That is benign here and nowhere else would be: the summands are
        non-negative (no cancellation) and carry no max-stabilization, and the cross-tile combine is
        already `tl.atomic_add`, i.e. order-nondeterministic from run to run -- so TK only reorders a
        sum that was never deterministic.
        """
        import triton

        target = 4 * _sm_count(dev)
        ne_pow2 = triton.next_power_of_2(num_edges)

        def legal(tm, tk):
            tm = max(1, min(tm, block_size))
            if block_size % tm != 0:
                return None
            return (tm, max(1, min(tk, ne_pow2)))

        tk0 = max(1, min(ne_pow2, 32))
        tm0 = max(1, min(block_size, max(1, _EM_TILE_BUDGET // tk0)))
        floor = 16 if block_size >= 16 else 1
        while tm0 > floor and triton.cdiv(num_edges, tk0) * n_rows * (block_size // tm0) < target:
            tm0 //= 2
        while tk0 > 8 and triton.cdiv(num_edges, tk0) * n_rows * (block_size // tm0) < target:
            tk0 //= 2

        out, seen = [], set()
        for cand in [(tm0, tk0), (64, 64), (128, 32), (64, 32), (128, 16), (64, 16), (32, 32),
                     (32, 16), (16, 16), (16, 32), (256, 16), (32, 64)]:
            c = legal(*cand)
            if c is not None and c not in seen:
                seen.add(c)
                out.append(c)
        return out

    def _em_specs(self, sources, denom_param_flows):
        """
        Per forward partition `(mode, addends, n_groups, group_cbs, denom_base)` of the tie group `sources` -- its
        members' `denom_kernel_spec`s, their statistics as the addends -- or None where one declines or they do not
        add up elementwise. A structure property and views of `denom_param_flows`, so cached per (the group's layers,
        that buffer), both held and compared by identity: the buffer persists across steps (zeroed in place), and
        re-deriving the same views every M-step cost ~90 us of host time at a group of 15 (MEASURED).
        """
        layers = tuple(layer for layer, _ in sources)
        cache = self.__dict__.setdefault("_em_specs_cache", {})
        key = tuple(id(layer) for layer in layers)
        hit = cache.get(key)
        if hit is not None and hit[0] is denom_param_flows and all(a is b for a, b in zip(hit[1], layers)):
            return hit[2]
        layer, block_size = layers[0], layers[0].block_size
        specs = []
        for pid in range(layer.num_fw_partitions):
            s0 = self.denom_kernel_spec(layer, denom_param_flows, pid)
            if s0 is None:
                specs = None
                break
            mode, tensor, n_groups, group_cbs, denom_base = s0
            addends = [tensor]
            for other in layers[1:]:
                so = (self.denom_kernel_spec(other, denom_param_flows, pid)
                      if other.num_fw_partitions == layer.num_fw_partitions and other.block_size == block_size
                      else None)
                if so is None or so[0] != mode or so[2] != n_groups or so[3] != group_cbs \
                        or so[1].shape != tensor.shape:
                    addends = None                   # not elementwise-addable onto the source's
                    break
                addends.append(so[1])
            if addends is None:
                specs = None
                break
            specs.append((mode, addends, n_groups, group_cbs, denom_base))
        if len(cache) >= 16:
            cache.clear()
        cache[key] = (denom_param_flows, layers, specs)
        return specs

    def _sum_addends(self, addends):
        """
        `addends[0] + addends[1] + ...`, added in that order, as a new tensor: a tie group's `F-` statistics, one per
        member. In ONE launch where they are contiguous fp32 views of one buffer -- each a slice of
        `denom_param_flows`, as `denom_kernel_spec` returns them -- the same bits as the torch adds. MEASURED (a tied
        gated HMM-2048 x4, 15 members): a clone and 14 adds per M-step, ~15 launches of host time. Their offsets in
        that buffer are a structure property, cached by value; the pointer is the live tensor's every call. Else the
        adds.
        """
        import triton

        a0 = addends[0]
        storage = a0.untyped_storage().data_ptr()
        if a0.is_cuda and all(a.dtype == torch.float32 and a.is_contiguous() and a.shape == a0.shape
                              and a.device == a0.device and a.untyped_storage().data_ptr() == storage
                              for a in addends):
            from pyjuice.optim.dual_flow.dual_em import _sum_slices_kernel
            from pyjuice.utils.util import device_scalars

            offs = tuple((a.data_ptr() - a0.data_ptr()) // a0.element_size() for a in addends)
            cache = self.__dict__.setdefault("_sum_slices_offsets", {})
            key = (offs, str(a0.device))
            table = cache.get(key)
            if table is None:
                if len(cache) >= 32:
                    cache.clear()
                table = cache[key] = device_scalars(list(offs), a0.device, dtype = torch.int64)
            out = torch.empty_like(a0)
            n, BLOCK = a0.numel(), 1024
            _sum_slices_kernel[(triton.cdiv(n, BLOCK),)](a0, table, out, n, len(addends), BLOCK = BLOCK)
            return out
        out = a0.clone()
        for extra in addends[1:]:
            out = out + extra
        return out

    def _fused_em_correction(self, ns, params, param_flows, denom_param_flows, step_size,
                             pseudocount, keep_zero_params, denom_sources, out = None, stored = None,
                             rounded = False):
        """
        The conditional M-step as two shared Triton kernels, or `None` when this shape is not served
        (:func:`compute_em_correction` then runs the generic torch path, which is also what this is
        validated against).

        Generic in the parameterization: how `F-` is formed is the `DENOM_MODE` constexpr that
        :func:`denom_kernel_spec` selects, and `F-` is never materialized -- it is computed inside the
        kernels from whatever statistic was stored. A parameterization gets all of this by
        implementing that one method.

        With `stored` (see :func:`compute_em_correction`), the two kernels of
        `pyjuice/optim/dual_flow/dual_em_master.py`: the master copy's check against the stored values in the first
        pass, the store back in the second. `rounded`: the shared kernels' `ROUNDED` (`compute_em_correction`'s
        `_rounded`).
        """
        import triton
        if stored is None:
            from pyjuice.optim.dual_flow.dual_em import _dual_em_cum_kernel, _dual_em_update_kernel
        else:
            from pyjuice.optim.dual_flow.dual_em_master import _dual_em_cum_sync_kernel as _dual_em_cum_kernel
            from pyjuice.optim.dual_flow.dual_em_master import _dual_em_update_store_kernel as _dual_em_update_kernel

        sources = list(denom_sources)
        if len(sources) == 0:
            return None
        layer = sources[0][0]
        dev = params.device
        block_size = layer.block_size

        # ---- gather the per-partition `F-` recipes, and the tie group's addends ----
        specs = self._em_specs(sources, denom_param_flows)
        if specs is None:
            return None

        plan = self._em_plan(ns, layer, dev)
        if plan is None:
            return None

        ps, pe = ns._param_range
        pfs, pfe = ns._param_flow_range
        size = pfe - pfs

        # The caller may hand us `params[ps:pe]` to write in place, which is what removes BOTH the
        # separate write-back and the discarded `em_par_update` work on these ranges. It is NOT zeroed:
        # every element of a node's parameter range is covered by exactly one real edge slot, so each
        # is written exactly once.
        by_par = out is not None
        assert stored is None or (by_par and stored.numel() == pe - ps), "`stored` comes with `out`, both `[ps:pe]`"
        if by_par:
            assert out.numel() == pe - ps, (out.numel(), pe - ps)
            out_base, out_size_ = ps, pe - ps
        else:
            out = torch.zeros(size, device = dev, dtype = torch.float32)
            out_base, out_size_ = pfs, size
        cum = torch.zeros(plan["cum_size"], device = dev, dtype = torch.float32)

        # EVERY scalar the kernels use, fp32, on the DEVICE -- including the clamp thresholds. Triton
        # types a Python float KERNEL ARGUMENT as fp64, and a float LITERAL inside the kernel promotes
        # too, so either one silently turns the whole `den`/`ratio`/`new` chain into double precision.
        # Order must match the `tl.load(consts + i)` offsets in `optim/dual_flow/dual_em.py` and `dual_em_master.py`.
        # CACHED by value: every `ns` of one EM step uses the same step size and pseudocount, so
        # building this per `ns` was 15 host-to-device copies per step -- MEASURED 1007 -> 1185 us.
        ckey = (float(pseudocount), float(step_size), str(dev))
        cache_c = self.__dict__.setdefault("_dual_em_consts", {})
        consts = cache_c.get(ckey)
        if consts is None:
            consts = cache_c[ckey] = torch.tensor(
                [float(pseudocount), float(step_size), 1.0 - float(step_size),
                 1e-38, 1e-30, 0.0], dtype = torch.float32, device = dev)
            if len(cache_c) > 8:                  # a schedule sweeping step sizes must not grow it
                for k in list(cache_c)[:-4]:
                    del cache_c[k]

        from pyjuice.layer.kernels import autotune

        # ---- pass 1: the per-node normalizer, into `cum` ----
        # What each partition's pass-2 launch needs, built here so the tile search and the member sum
        # are not repeated. It is a LOCAL: `plan["parts"]` is cached on the layer, structure only.
        staged = []
        for pid in range(layer.num_fw_partitions):
            part = plan["parts"][pid]
            if part is None:
                continue
            mode, addends, n_groups, group_cbs, denom_base = specs[pid]
            cids = layer.partitioned_cids[pid]
            num_edges = cids.size(1)
            n_rows = part["row_map"].numel()      # rows of THIS `ns`, not of the whole partition

            denom = addends[0] if len(addends) == 1 else self._sum_addends(addends)

            common = dict(mparams = params, param_flows = param_flows, denom = denom,
                          cids = cids, pids = layer.partitioned_pids[pid],
                          pfids = layer.partitioned_pfids[pid],
                          nids = layer.partitioned_nids[pid], row_map = part["row_map"],
                          kcount = part["kcount"], num_edges = num_edges, n_groups = n_groups,
                          BLOCK_SIZE_M = block_size, GROUP_CBS = group_cbs,
                          consts = consts, cum_base = plan["cum_base"], denom_base = denom_base,
                          DENOM_MODE = mode, num_stages = 1)
            # (the first pass with `stored`: the copy's check in it, and the copy's taking of a write from outside --
            # idempotent, so the tile trials below may run it on the live copy)
            cum_master = dict(ROUNDED = int(rounded)) if stored is None else dict(stored = stored, out_base = out_base)
            cands = self._em_tile_candidates(block_size, num_edges, n_rows, dev)
            akey = (num_edges, n_groups, block_size, group_cbs, n_rows, mode, stored is not None, bool(rounded))

            def _cum(cfg, target_cum):
                tm, tk = cfg
                _dual_em_cum_kernel[(triton.cdiv(num_edges, tk), n_rows * (block_size // tm))](
                    cum = target_cum, TILE_SIZE_K = tk, TILE_SIZE_M = tm, **common, **cum_master)

            # BENCHMARK INTO A SCRATCH. This kernel is read-accumulate-write (`tl.atomic_add` into
            # `cum`), so timing it on the live buffer would add its contribution once per trial and
            # leave the normalizer several times too large -- a silent wrong answer, not a crash. No
            # scratch (OOM) means no tuning, never a tainted `cum`.
            cfg = autotune.cached(("dual_em_cum",) + akey)
            if cfg is None:
                # Only allocate the benchmark scratch when tuning will actually happen: `pick`
                # declines when `autotune.ENABLED` is false, so allocating first would have cost a
                # buffer the size of the output for nothing. MEASURED as 4 MB of an 8 MB transient at
                # a 4 MB `ns` with `PYJUICE_AUTOTUNE=0`, i.e. half the M-step's peak.
                sc = (autotune.scratch_like(cum)
                      if autotune.should_tune(("dual_em_cum",) + akey, len(cands)) else None)
                cfg = cands[0] if sc is None else autotune.pick(
                    ("dual_em_cum",) + akey, cands, lambda c: _cum(c, sc))
            _cum(cfg, cum)
            staged.append((common, cands, akey, n_rows))

        # ---- pass 2: the update, into `out`. Runs only once every partition's `cum` is complete,
        #      because a node's children may be split across partitions. ----
        for common, cands, akey, n_rows in staged:
            num_edges = common["num_edges"]

            def _upd(cfg, target_out, target_stored = None):
                tm, tk = cfg
                extra = (dict(OUT_BY_PAR = 1 if by_par else 0, ROUNDED = int(rounded)) if stored is None
                         else dict(stored = target_stored))
                _dual_em_update_kernel[(triton.cdiv(num_edges, tk),
                                        n_rows * (block_size // tm))](
                    cum = cum, out = target_out, out_base = out_base,
                    out_size = out_size_, KEEP_ZERO = 1 if keep_zero_params else 0,
                    TILE_SIZE_K = tk, TILE_SIZE_M = tm, **common, **extra)

            # A pure overwrite, so re-running it is harmless -- but it is still benchmarked into a
            # scratch, because it reads `cum` and writes the buffer this function RETURNS, and a trial
            # left in `out` for a partition the real launch then skips would be returned as a result.
            # (With `stored`, into a scratch of that too.)
            key = ("dual_em_upd",) + akey + (bool(keep_zero_params), by_par)
            cfg = autotune.cached(key)
            if cfg is None:
                so = autotune.scratch_like(out) if autotune.should_tune(key, len(cands)) else None
                ss = None if so is None or stored is None else autotune.scratch_like(stored)
                cfg = cands[0] if so is None or (stored is not None and ss is None) else autotune.pick(
                    key, cands, lambda c: _upd(c, so, ss))
            _upd(cfg, out, stored)

        return out

    def compute_em_correction(self, ns, params, param_flows, denom_param_flows, step_size,
                              pseudocount, keep_zero_params, denom_sources = (), out = None, stored = None,
                              _rounded = False):
        """
        The conditional dual-flow EM update for `ns`: `theta <- normalize(theta * F+ / F-)`, in the
        multiplicative MAP form. Returns the new parameters for `ns._param_range` as a flat tensor --
        or `None` when this parameterization does not request the denominator flow, which leaves the
        standard `normalize(F+)` update in place.

        IMPLEMENTED HERE, GENERICALLY, because it is the definition of dual-flow EM rather than a
        property of any one parameterization: it needs only `ns`'s compiled geometry and `F-`. So a
        parameterization that sets :attr:`requests_denom_param_flows` gets a correct M-step by
        implementing :func:`denom_flow_sizes`, accumulating its statistic in :func:`post_backward`,
        and expanding it in :func:`materialize_denom_flows` -- no M-step code of its own. Override
        :func:`_fused_em_correction` to go faster.

        Called once per EM step, after `param_flows` (F+, tied-fused) and `denom_param_flows` have been
        accumulated over the mini-batch. `params` still holds the PRE-update parameters: the PC SKIPS
        the standard M-step on `ns._param_range` and takes what is returned here instead, so the
        returned tensor replaces -- not adds to -- the standard update.

        With a single gate `F- = theta * sum(F+)`, so this collapses to `normalize(F+)` and the
        correction is an exact no-op -- a useful check when implementing a new parameterization.

        :param denom_sources: see :func:`materialize_denom_flows`.
        :param out: a `pe - ps` tensor to write the result into, in place of allocating one. The PC
            passes `params[ps:pe]`, i.e. the very range being updated, which is safe because every
            element of it is written exactly once and this is the only writer.
        :param stored: with `out`, for parameters stored below fp32 (`params` then their fp32 master copy): the
            stored parameters' `[ps:pe]`. The update then is the one `sync_master(params[ps:pe], stored)` before and
            `stored.copy_(out)` after would make -- `theta` the stored value where that is no longer the master's
            rounding, the result stored, rounded -- and the fused kernels do both in their own passes where the
            range's master copy is larger than the L2 (:func:`_fold_master`). `F+`, which the backward made with the
            stored values, is taken to the master copy's first (`params_master.flows_to_master`).
        :param _rounded: internal -- `params` is a master copy in line with bf16-stored parameters, `F+` made with
            those (the update of the branch above that keeps the copy's passes apart).
        """
        if not self.requests_denom_param_flows:
            return None

        ps, pe = ns._param_range
        if stored is not None:
            assert out is not None and out.numel() == stored.numel() == pe - ps, \
                "`stored` comes with `out`, both `[ps:pe]`"
        if stored is None or self._fold_master(params, pe - ps):
            fused = self._fused_em_correction(ns, params, param_flows, denom_param_flows, step_size, pseudocount,
                                              keep_zero_params, denom_sources, out = out, stored = stored,
                                              rounded = _rounded)
            if fused is not None:
                return fused
        if stored is not None:                                  # the master copy's passes of their own around it
            from pyjuice.model.backend.params_master import sync_master

            sync_master(params[ps:pe], stored)
            self.compute_em_correction(ns, params, param_flows, denom_param_flows, step_size, pseudocount,
                                       keep_zero_params, denom_sources = denom_sources, out = out,
                                       _rounded = True)
            stored.copy_(out)
            return out

        import torch

        pfs, pfe = ns._param_flow_range
        bs, cbs = ns.block_size, ns.ch_block_size
        E = ns.edge_ids.size(1)

        # Node-level layout `[E, ch_block_size, block_size]` (edge block, child-in-block,
        # node-in-block) -- the same one `params` uses.
        theta = params[ps:pe].reshape(E, cbs, bs)
        Fp = param_flows[pfs:pfe].reshape(E, cbs, bs)
        if _rounded:                                            # (`params_master.flows_to_master`)
            s = theta.to(torch.bfloat16).float()
            Fp = Fp * torch.where((s == 0) | (s == theta), torch.ones_like(theta), theta / s)
        Fm = self.materialize_denom_flows(ns, params, denom_param_flows,
                                          denom_sources).reshape(E, cbs, bs)

        # A node's children are all edge blocks of its node block, times `ch_block_size`; the per-node
        # normalizer sums over exactly those. `K` (children per node) sets the pseudocount split.
        nb = ns.edge_ids[0].to(device = theta.device, dtype = torch.long)
        eblk_per_nb = torch.bincount(nb, minlength = ns.num_node_blocks)
        K = (eblk_per_nb[nb].to(theta.dtype) * cbs)[:, None, None]          # [E,1,1]

        # ratio = (F+ + pc/K) / (F- + pc*theta) -- the MAP form (denominator `pc*theta`, not `pc`), so
        # a never-observed child floors instead of underflowing.
        num, raw = Fp + pseudocount / K, Fm + pseudocount * theta
        ratio = num / raw.clamp_min(1e-38)
        # A parameter no flow reached, without a pseudocount (0 / 0), keeps its value: a ratio of 1 (the clamp gave it
        # 0, and a node no flow reached 1e-30 for every parameter at step size 1)
        ratio = torch.where((num == 0) & (raw == 0), torch.ones_like(ratio), ratio)
        flow = theta * ratio                                                # [E, cbs, bs]

        # cum[node block, m] = (1-s) + s * sum over the node's children of theta*ratio
        cum = torch.zeros(ns.num_node_blocks, bs, device = theta.device, dtype = theta.dtype)
        cum.index_add_(0, nb, flow.sum(dim = 1))
        cum = ((1.0 - step_size) + step_size * cum).clamp_min(1e-38)

        new_theta = theta * ((1.0 - step_size) + step_size * ratio) / cum[nb][:, None, :]
        new_theta = new_theta.clamp_min(1e-30)                              # momentum-underflow guard
        if keep_zero_params:
            new_theta = torch.where(theta == 0.0, torch.zeros_like(new_theta), new_theta)
        new_theta = new_theta.reshape(-1)
        if out is not None:
            out.copy_(new_theta)
            return out
        return new_theta

    def sample_layer(self, layer, ns_tensors, node_mars, element_mars, params, node_samples,
                     element_samples, rows, erows, seed_ptr, conditional: bool = False,
                     **kwargs) -> None:
        """
        Draw one child per live sample of every frontier ROW this layer owns, under the EFFECTIVE
        parameters.

        The rows come from the circuit's structural frontier layout
        (:mod:`pyjuice.queries.sampling.scope_plan`): `rows` are the `node_samples` rows this layer
        owns and `erows` where each one's drawn child is written. A row holds `-1` where its scope is
        not on that sample's path, so liveness is a mask rather than a shape.

        Everything else matches :func:`sample_layer_pairs`, which this replaces -- see there for what
        the draw has to be, and why the normalizer cancels out of it.
        """
        raise NotImplementedError(
            f"`{self.get_signature()}` does not implement ancestral sampling against the structural "
            f"frontier layout. Sampling it with the shared-parameter kernel would ignore the "
            f"per-sample parameters and quietly return samples from a different distribution than "
            f"the forward pass scores, so it is refused instead."
        )

    def sample_levels(self, pc, plan, layer_id: int, node_samples, seed_ptr, conditional: bool, kwargs: dict) -> int:
        """
        Take over the structural top-down pass (`juice.queries.sample`) from inner layer group `layer_id` -- a sum group
        whose layer has this parameterization -- down: a run of levels drawn by the parameterization itself (one
        launch for many levels, where per-level launches would be the pass's cost), the frontier `node_samples` left as
        the scoped pass would leave it. Returns the number of layer groups taken; 0 (the default): none, the scoped
        pass draws the group itself.
        """
        return 0

    def prepare_sample_levels(self, pc, plan, layer_id: int, num_samples: int, conditional: bool, kwargs: dict):
        """
        Before a draw's top-down pass that a CUDA graph may capture, eagerly (`juice.queries.sample` inside a
        `fast_inference` scope that records graphs): what :func:`sample_levels` at group `layer_id` will read made
        ready at addresses a replay reads, re-pointed at this call's tensors. Returns `(groups, token, nodes)`: the
        groups that walk takes (0: none -- the default, nothing prepared), what a draw's graph is keyed on for what it
        re-pointed, and the external nodes whose tensors its captured launches read through that (their addresses
        out of the key). A draw of the walk's layers is graph-safe only where prepared (:func:`cuda_graph_safe_call`
        with kind "sample").
        """
        return 0, None, ()

    def sample_layer_pairs(self, layer, ns_tensors, node_mars, element_mars, params, node_samples,
                           element_samples, ind_target, ind_n, ind_b, conditional: bool = False,
                           rnd = None, rnd_offset = 0, **kwargs) -> None:
        """
        Draw one child per selected node of this layer, under the EFFECTIVE parameters.

        The top-down ancestral pass (:func:`pyjuice.queries.sample`) reaches this once per sum layer
        that was given external tensors, in place of the shared-parameter kernel -- which would
        otherwise draw from `theta_shared` and return samples from a different distribution than the
        forward pass scores. So this is the sampling counterpart of :func:`forward_layer`, and it
        owns the whole draw rather than correcting one: a normalized categorical distribution is not
        recoverable from a draw already made under different weights.

        The distribution to draw from is the node's effective conditional. Note that the normalizer
        cancels: for `theta_b[n,c] = w_b[n,c] / Z_b[n]`, drawing `c` in proportion to `w_b[n,c]`
        (times `exp(element_mars[c,b])` when conditioning) is the same draw, so a parameterization
        needs no normalizer from its forward pass -- only its own per-sample weights.

        Not implemented by default. A parameterization that leaves it that way makes
        :func:`pyjuice.queries.sample` raise rather than silently sample the shared parameters.

        :param ns_tensors: `[(ns_info, tensors), ...]` for the nodes that were given external
                           tensors, as in :func:`forward_layer`

        :param node_samples: `[scopes, num_samples]`, the sampler's frontier of selected node ids

        :param element_samples: `[scopes, num_samples]`, where the drawn child ids are written

        :param ind_target: flat index into `element_samples` at which each selected node's drawn
                           child belongs

        :param ind_n: index into `node_samples`' first axis of each selected node
        :param ind_b: sample (column) index of each selected node

        :param conditional: whether to condition on the evidence a forward pass left in
                            `element_mars`. Unconditionally the child of `n` is drawn in proportion
                            to the effective parameters alone; conditionally, to those times
                            `exp(element_mars[c,b])`.
        """
        raise NotImplementedError(
            f"`{self.get_signature()}` does not implement ancestral sampling. Sampling it with the "
            f"shared-parameter kernel would ignore the per-sample parameters entirely and quietly "
            f"return samples from a different distribution than the forward pass scores, so it is "
            f"refused instead. Implement `sample_layer`, or draw samples without supplying external "
            f"parameters, which samples the shared parameters and is what an ungated forward pass "
            f"also computes."
        )

    def _get_constructor(self):
        raise NotImplementedError()

    def __eq__(self, other):
        return isinstance(other, SumParameterization) and self.get_signature() == other.get_signature()

    def __hash__(self):
        return hash(self.get_signature())

    def __repr__(self):
        return self.get_signature()

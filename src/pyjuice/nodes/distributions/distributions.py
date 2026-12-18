from __future__ import annotations

import torch

from typing import Optional, Any


class Distribution():

    #: Keyword arguments of `TensorCircuit.forward` / `backward` that this distribution reads -- typically
    #: the evidence it is handed on every call. They are for the input layers only: the circuit does not
    #: pass them to its inner layers, so a CUDA graph of the inner layers does not depend on them and is
    #: still replayed when they are fresh tensors on every call. A name missing here is merely keyed on
    #: (graphs are recorded per value); one listed here must never be read by an inner layer.
    call_kwargs: tuple = ()

    def __init__(self):
        self.post_fw_fns = []
        self.post_bp_fns = []
        self.sampling_fns = []

    def get_signature(self):
        """
        Get the signature of the current distribution.
        """
        raise NotImplementedError()

    def requires_external_inputs(self):
        """
        Check if the distribution requires external inputs.
        """
        return "Extern" in self.get_signature()

    def get_metadata(self):
        """
        Get the metadata of the current distribution.
        """
        return [] # no metadata

    def normalize_parameters(self, params: torch.Tensor, **kwargs):
        """
        Normalize node parameters.
        """
        return params

    def set_meta_parameters(self, **kwargs):
        """
        Assign meta-parameters to `self._params`.
        
        :note: the actual parameters are not initialized after this function call.
        """
        raise NotImplementedError()

    def num_parameters(self):
        """
        The number of parameters per node.
        """
        raise NotImplementedError()

    def num_param_flows(self):
        """
        The number of parameter flows per node.
        """
        raise NotImplementedError()

    def init_parameters(self, num_nodes: int, perturbation: float = 2.0, params: Optional[Any] = None, **kwargs):
        """
        Randomly initialize node parameters.

        :param num_nodes: number of nodes
        :type num_nodes: int

        :param perturbation: "amount of perturbation" added to the parameters (should be greater than 0)
        :type perturbation: float
        """
        raise NotImplementedError()

    def init_meta_parameters(self, num_nodes: int, params: Any, **kwargs):
        """
        Initialize meta-parameters for `num_nodes` nodes.
        Return shape should be the same with `init_parameters`.
        """
        raise NotImplementedError()

    @property
    def need_meta_parameters(self):
        """
        A flag indicating whether users need to pass in meta-parameters to the 
        constructor of InputNodes.
        """
        return False

    def get_data_dtype(self):
        """
        Get the data dtype for the distribution.
        """
        return torch.float32

    def get_fw_mar_fn(self):
        """
        Return the `fw_mar_fn` to be used by the layer.
        """
        return self.fw_mar_fn if hasattr(self, "fw_mar_fn") else None

    def get_bk_flow_fn(self):
        """
        Return the `bk_flow_fn` to be used by the layer.
        """
        return self.bk_flow_fn if hasattr(self, "bk_flow_fn") else None

    def get_bk_flow_cuda_fn(self):
        """
        Return an optional CUDA fast-path for the backward param-flow accumulation, or None to use the
        Triton `bk_flow_fn`. The callable should run the accumulation and return True if it handled the
        call (gate passed + kernel available), False to fall back to Triton. Only the distributions with
        a hand-written CUDA kernel override this.
        """
        return self.bk_flow_cuda_fn if hasattr(self, "bk_flow_cuda_fn") else None

    def get_sample_fn(self):
        """
        Return the `sample_fn` to be used by the layer.
        """
        return self.sample_fn if hasattr(self, "sample_fn") else None

    def get_em_fn(self):
        """
        Return the `em_fn` to be used by the layer.
        """
        return self.em_fn if hasattr(self, "em_fn") else None

    def get_em_layer_fn(self):
        """
        Return an optional kernel of its own for a whole layer's mini-batch EM update, or None to run `em_fn` in the
        layer's template. Called as `fn(layer, constexprs, keep_zero_params)` with `constexprs` the step size and
        pseudocount on the device; it should run the update and return True, or return False (nothing launched) to
        leave it to the template. Only the distributions with such a kernel override this.
        """
        return self.em_layer_fn if hasattr(self, "em_layer_fn") else None

    def set_custom_kernel_kwargs(self, kwargs):
        pass

    def build_fast_inference_params(self, layer, kwargs = None):
        """
        A derived, read-only rearrangement of `layer.params` for use inside
        :func:`pyjuice.fast_inference`, or `None` when this distribution has no use for one.

        Only ever called inside that scope, where parameters are promised not to change; the result
        is freed when the scope exits. `kwargs` are the forward's, so a distribution can decline for a
        call that would not read the copy rather than pay for it. A distribution that returns something here must also be able
        to read it in its kernels -- the layer only holds it, it does not interpret it.
        """
        return None

    def value_source(self, layer, kwargs):
        """
        The layer's node values in this forward as a gather from a tensor of the call, or None: `(src, row_stride,
        offsets)` -- node `i`'s (layer-local) value for sample `b` is `src.reshape(-1)[b * row_stride + offsets[i]]`,
        `src` float32 and contiguous, `offsets` int64 on its device. A forward that keeps no input node's value
        (`TensorCircuit.forward(keep_input_values = False)`) may then leave the layer unrun and have the sum layers above
        it read its nodes' values there (`SumParameterization.reads_value_sources`).
        """
        return None

    def post_fw_writes_all(self, layer, kwargs) -> bool:
        """
        Whether this forward's post-processing kernels (`post_fw_fns`, as their conditions select them for `kwargs`)
        write the value of every node of `layer`: the layer's own kernel (`fw_mar_fn` over all its nodes), whose values
        they would overwrite, is then not run.
        """
        return False

    def preprocess_fw_kwargs(self, layer, kwargs):
        """
        Rewrite the forward's `kwargs` in place, before any post-processing kernel is dispatched.

        Unlike :func:`set_custom_kernel_kwargs`, which runs on the forward AND the backward, this runs
        on the forward only -- so it is the place for a rewrite that is a no-op for the forward's result
        but would change the meaning of a backward's outputs (anything indexed by a candidate slot, say).
        """
        pass

    @staticmethod
    def fw_mar_fn(*args, **kwargs):
        """
        Forward evaluation for log-probabilities.

        :param local_offsets: [BLOCK_SIZE] the local indices of the to-be-processed input nodes
        :param data: [BLOCK_SIZE, num_vars_per_node] data of the corresponding nodes
        :param params_ptr: pointer to the parameter vector
        :param s_pids: [BLOCK_SIZE] start parameter index (offset) for all input nodes
        :param metadata_ptr: pointer to metadata
        :param s_mids_ptr: pointer to the start metadata index (offset)
        :param mask: [BLOCK_SIZE] indicate whether each node should be processed
        :param num_vars_per_node: numbers of variables per input node/distribution
        :param BLOCK_SIZE: CUDA block size
        """
        raise NotImplementedError()

    @staticmethod
    def bk_flow_fn(*args, **kwargs):
        """
        Accumulate statistics and compute input parameter flows.

        :param local_offsets: [BLOCK_SIZE] the local indices of the to-be-processed input nodes
        :param ns_offsets: [BLOCK_SIZE] the global offsets used to load from `node_mars_ptr`
        :param data: [BLOCK_SIZE, num_vars_per_node] data of the corresponding nodes
        :param flows: [BLOCK_SIZE] node flows
        :param node_mars_ptr: pointer to the forward values
        :param params_ptr: pointer to the parameter vector
        :param param_flows_ptr: pointer to the parameter flow vector
        :param s_pids: [BLOCK_SIZE] start parameter index (offset) for all input nodes
        :param s_pfids: [BLOCK_SIZE] start parameter flow index (offset) for all input nodes
        :param metadata_ptr: pointer to metadata
        :param s_mids_ptr: pointer to the start metadata index (offset)
        :param mask: [BLOCK_SIZE] indicate whether each node should be processed
        :param num_vars_per_node: numbers of variables per input node/distribution
        :param BLOCK_SIZE: CUDA block size
        """
        raise NotImplementedError()

    @staticmethod
    def sample_fn(*args, **kwargs):
        """
        Sample from the distribution.

        :param samples_ptr: pointer to store the resultant samples 
        :param local_offsets: [BLOCK_SIZE] the local indices of the to-be-processed input nodes
        :param batch_offsets: [BLOCK_SIZE] batch id corresponding to every node
        :param vids: [BLOCK_SIZE] variable ids (only univariate distributions are supported)
        :param s_pids: [BLOCK_SIZE] start parameter index (offset) for all input nodes 
        :param params_ptr: pointer to the parameter vector
        :param metadata_ptr: pointer to metadata
        :param s_mids_ptr: pointer to the start metadata index (offset)
        :param mask: [BLOCK_SIZE] indicate whether each node should be processed
        :param batch_size: batch size
        :param BLOCK_SIZE: CUDA block size
        :param seed: random seed
        """
        raise NotImplementedError()

    @staticmethod
    def em_fn(*args, **kwargs):
        """
        Parameter update with EM

        :param local_offsets: [BLOCK_SIZE] the local indices of the to-be-processed input nodes
        :param params_ptr: pointer to the parameter vector
        :param param_flows_ptr: pointer to the parameter flow vector
        :param s_pids: [BLOCK_SIZE] start parameter index (offset) for all input nodes
        :param s_pfids: [BLOCK_SIZE] start parameter flow index (offset) for all input nodes
        :param metadata_ptr: pointer to metadata
        :param s_mids_ptr: pointer to the start metadata index (offset)
        :param mask: [BLOCK_SIZE] indicate whether each node should be processed
        :param step_size: EM step size (0, 1]
        :param pseudocount: pseudocount 
        :param BLOCK_SIZE: CUDA block size
        """
        raise NotImplementedError()

    @staticmethod
    def partition_fn(local_offsets, params_ptr, s_pids, metadata_ptr, s_mids_ptr, mask, BLOCK_SIZE, TILE_SIZE_K):
        """
        Evaluate partition function

        :param local_offsets: [BLOCK_SIZE] the local indices of the to-be-processed input nodes
        :param params_ptr: pointer to the parameter vector
        :param s_pids: [BLOCK_SIZE] start parameter index (offset) for all input nodes
        :param metadata_ptr: pointer to metadata
        :param s_mids_ptr: pointer to the start metadata index (offset)
        :param mask: [BLOCK_SIZE] indicate whether each node should be processed
        :param BLOCK_SIZE: CUDA block size
        :param TILE_SIZE_K: tile size for processing each individual input node
        """
        raise NotImplementedError()

    def _get_constructor(self):
        raise NotImplementedError()

    def _need_2nd_kernel_dim(self):
        return False

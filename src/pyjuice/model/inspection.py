"""
Reading :class:`~pyjuice.model.tensorcircuit.TensorCircuit`'s state per node group (:class:`_InspectionMixin`, one of
its bases): the values and flows of the last passes, the parameters and their flows, and the PC's statistics.
"""

from __future__ import annotations

import torch

from pyjuice.nodes import CircuitNodes


class _InspectionMixin:
    """Reading the state per node group, for :class:`~pyjuice.model.tensorcircuit.TensorCircuit` (one of its bases)."""

    def print_statistics(self):
        """
        Print the statistics of the PC.
        """
        print(f"> Number of nodes: {self.num_nodes}")
        print(f"> Number of edges: {self.num_edges}")
        print(f"> Number of sum parameters: {self.num_sum_params}")

        num_input_parameters = 0
        for layer in self.input_layer_group:
            try:
                num_input_parameters += layer.params.numel()
            except AttributeError:
                pass
        
        print(f"> Number of input parameters: {num_input_parameters}")

    def get_node_mars(self, ns: CircuitNodes):
        """
        Retrieve the node values of `ns` from the previous forward pass.

        :params ns: the target nodes
        :type ns: CircuitNodes
        """
        assert self.root_ns.contains(ns)
        assert hasattr(self, "node_mars") and self.node_mars is not None
        assert hasattr(self, "element_mars") and self.element_mars is not None

        nsid, neid = ns._output_ind_range

        if ns.is_sum() or ns.is_input():
            return self.node_mars[nsid:neid,:].detach()
        else:
            assert ns.is_prod()

            target_layer = None
            for layer_group in self.inner_layer_groups:
                for layer in layer_group:
                    if layer.is_prod() and ns in layer.nodes:
                        target_layer = layer
                        break

                if target_layer is not None:
                    break

            # Rerun the corresponding product layer to get the node values
            layer(self.node_mars, self.element_mars)

            return self.element_mars[nsid:neid,:].detach()

    def get_node_flows(self, ns: CircuitNodes, **kwargs):
        """
        Retrieve the node flows of `ns` from the previous backward pass.

        :params ns: the target nodes
        :type ns: CircuitNodes
        """
        assert self.root_ns.contains(ns)
        assert hasattr(self, "node_flows") and self.node_flows is not None
        assert hasattr(self, "element_flows") and self.element_flows is not None

        nsid, neid = ns._output_ind_range

        if ns.is_sum() or ns.is_input():
            return self.node_flows[nsid:neid,:].detach()
        else:
            assert ns.is_prod()

            layer_id = None
            for idx, layer_group in enumerate(self.inner_layer_groups):
                for layer in layer_group:
                    if layer.is_prod() and ns in layer.nodes:
                        layer_id = idx
                        break

                if layer_id is not None:
                    break

            # Rerun the corresponding product layer to get the node values
            self.inner_layer_groups[layer_id].forward(self.node_mars, self.element_mars)
            self.inner_layer_groups[layer_id+1].backward(
                self.node_flows, self.element_flows, self.node_mars, self.element_mars, self.params, 
                param_flows = None, allow_modify_flows = self._run_params["allow_modify_flows"], 
                propagation_alg = self._run_params["propagation_alg"], 
                logspace_flows = self._run_params["logspace_flows"], 
                negate_pflows = self._run_params["negate_pflows"],
                precision = self._run_params["precision"], **kwargs
            )

            return self.element_flows[nsid:neid,:].detach()

    def get_node_params(self, ns: CircuitNodes, clone: bool = True, as_matrix: bool = False, **kwargs):
        """
        Retrieve the node parameters of `ns`, where the circuit keeps them (its device): its parameter blocks
        `[edge blocks, block size, child block size]` (`SumNodes.get_params()`'s layout), or with `as_matrix` a dense
        table `[nodes, children]` (`SumNodes.get_params(as_matrix = True)`'s: zeros where there is no edge, an edge
        block listed twice summed) -- without copying the circuit's parameters to the host (`update_parameters`), nor
        a synchronization with it.

        :params ns: the target nodes
        :type ns: CircuitNodes

        :params clone: whether to clone the parameters (the blocks; a dense table is a new tensor either way)
        :type clone: bool

        :params as_matrix: the dense table `[nodes, children]`, fp32, instead of the blocks
        :type as_matrix: bool
        """
        assert self._has_node(ns)
        assert hasattr(self, "params") and self.params is not None

        if not ns.is_sum() or ns.is_tied():
            return None

        psid, peid = ns._param_range
        if clone or as_matrix:
            ns_params = self._params_in_fp32()[psid:peid].detach()     # (fp32 whatever is stored)
            ns_params = ns_params.clone() if clone and not as_matrix else ns_params
        else:
            ns_params = self.params[psid:peid]                     # a view, in the stored dtype

        local_parids, idxs = self._node_param_index(ns, ns_params.device)
        blocks = ns_params.reshape(-1, ns.ch_block_size, ns.block_size)[local_parids,:,:].permute(0, 2, 1)
        if not as_matrix:
            return blocks

        nb, bs, cbs = ns.num_node_blocks, ns.block_size, ns.chs[0].block_size
        ncb = sum(cs.num_node_blocks for cs in ns.chs)
        full = torch.zeros([nb * ncb, bs, cbs], dtype = torch.float32, device = blocks.device)
        full.index_put_((idxs,), blocks.float(), accumulate = True)
        return full.reshape(nb, ncb, bs, cbs).permute(0, 2, 1, 3).reshape(nb * bs, ncb * cbs)

    def _has_node(self, ns: CircuitNodes) -> bool:
        """Whether `ns` is one of the circuit's node groups (their ids collected once: the structure is fixed once
        compiled -- `root_ns.contains` walks every node a call)."""
        nodes = self.__dict__.get("_node_by_id")
        if nodes is None:
            nodes = self.__dict__["_node_by_id"] = {id(n): n for n in self.root_ns}
        return nodes.get(id(ns)) is ns

    def _node_param_index(self, ns: CircuitNodes, device):
        """(each of `ns`'s parameter blocks' place in its range, its edge block's place in the dense table), on
        `device`, made once (indexing the device's parameters with host ids would copy them there, a synchronization,
        at every call)."""
        cache = self.__dict__.setdefault("_node_param_index_cache", {})
        key = (id(ns), str(device))
        got = cache.get(key)
        if got is None or got[0] is not ns:                      # (the entry keeps its node: no other takes its id)
            psid = ns._param_range[0]
            local = ((ns._param_ids - psid) // (ns.block_size * ns.ch_block_size)).to(device = device, dtype = torch.long)
            ncb = sum(cs.num_node_blocks for cs in ns.chs)
            idxs = (ns.edge_ids[0,:] * ncb + ns.edge_ids[1,:]).to(device = device, dtype = torch.long)
            got = cache[key] = (ns, local, idxs)
        return got[1], got[2]

    def get_node_param_flows(self, ns: CircuitNodes, clone: bool = True, **kwargs):
        """
        Retrieve the node parameter flows of `ns`.

        :params ns: the target nodes
        :type ns: CircuitNodes

        :params clone: whether to clone the parameter flows
        :type clone: bool
        """
        assert self.root_ns.contains(ns)
        assert hasattr(self, "param_flows") and self.param_flows is not None

        if not ns.is_sum() or ns.is_tied():
            return None

        pfsid, pfeid = ns._param_flow_range
        if clone:
            ns_param_flows = self.param_flows[pfsid:pfeid].detach().clone()
        else:
            ns_param_flows = self.param_flows[pfsid:pfeid]

        local_parfids = (ns._param_flow_ids - pfsid) // (ns.block_size * ns.ch_block_size)
        num_parfblocks = local_parfids.size(0)
        ns_param_flows = ns_param_flows.reshape(num_parfblocks, ns.ch_block_size, ns.block_size)
        return ns_param_flows[local_parfids,:,:].permute(0, 2, 1)

import pyjuice as juice
import torch

import pyjuice.nodes.distributions as dists
from pyjuice.nodes import multiply, summate, inputs

from pyjuice.layer import InputLayer, ProdLayer, SumLayer

import pytest


@pytest.mark.parametrize("block_size,num_node_blocks", [
    (bs, n) for bs in [1, 2, 4] for n in [2049, 16385]
])
def test_large_sparse_sum_layer(block_size, num_node_blocks):
    """
    Sparse-mode sum layers past the large-kernel thresholds: more than 2048 node blocks take
    `_fw_triton_large_sparse_kernel` in the forward pass, and more than 32768 child blocks take
    `_bk_triton_large_sparse_ele_kernel` for the element flows (`num_node_blocks = 16385`, each
    over 2 child blocks of its own: 32770 child blocks).
    """

    torch.manual_seed(2394)

    device = torch.device("cuda:0")

    batch_size = 4
    num_ch_blocks = 2 * num_node_blocks

    with juice.set_block_size(block_size):

        ni0 = inputs(0, num_node_blocks = num_ch_blocks, dist = dists.Categorical(num_cats = 2))
        ni1 = inputs(1, num_node_blocks = num_ch_blocks, dist = dists.Categorical(num_cats = 2))

        np0 = multiply(ni0, ni1)

        edge_ids = torch.stack((torch.arange(num_node_blocks).repeat_interleave(2), torch.arange(num_ch_blocks)), dim = 0)
        ns0 = summate(np0, num_node_blocks = num_node_blocks, edge_ids = edge_ids)

    input_layer = InputLayer([ni0, ni1], cum_nodes = block_size)

    prod_layer = ProdLayer([np0])

    layer = SumLayer([ns0], global_nid_start = block_size,
                     global_pid_start = block_size ** 2,
                     global_pfid_start = 0, node2tiednodes = dict())

    layer.to(device)

    num_nodes = block_size + num_node_blocks * block_size
    num_eles = block_size + num_ch_blocks * block_size
    num_params = block_size ** 2 + num_ch_blocks * block_size * block_size

    ## Forward tests ##

    element_mars = torch.rand([num_eles, batch_size]).log().to(device)
    element_mars[:block_size,:] = -float("inf")
    node_mars = torch.zeros([num_nodes, batch_size]).to(device)

    params = torch.rand([num_params]).to(device)

    layer(node_mars, element_mars, params, mode = "sparse")

    nids = layer.partitioned_nids[0]
    cids = layer.partitioned_cids[0]
    pids = layer.partitioned_pids[0]
    assert nids.size(0) == num_node_blocks

    cmars = element_mars[cids].exp() # [num_node_blocks, num_edges, B]
    for i in range(block_size):
        epars = params[pids+i] # [num_node_blocks, num_edges]
        target = (epars[:,:,None] * cmars).sum(dim = 1).log()
        assert torch.all(torch.abs(node_mars[nids+i,:] - target) < 2e-3)

    ## Backward tests ##

    node_flows = torch.rand([num_nodes, batch_size]).to(device)
    element_flows = torch.zeros([num_eles, batch_size]).to(device)

    param_flows = torch.zeros([num_params]).to(device)

    layer.backward(node_flows, element_flows, node_mars, element_mars, params, param_flows, mode = "sparse")

    chids = layer.partitioned_chids[0]
    parids = layer.partitioned_parids[0]
    parpids = layer.partitioned_parpids[0]
    assert chids.size(0) == num_ch_blocks

    num_eblocks = parids.size(1)
    parids = (parids[:,:,None] + torch.arange(0, block_size, device = device)).reshape(num_ch_blocks, num_eblocks * block_size)
    parpids = (parpids[:,:,None] + torch.arange(0, block_size, device = device)).reshape(num_ch_blocks, num_eblocks * block_size)

    nmars = node_mars[parids].exp() # [num_ch_blocks, num_edges, B]
    nflows = node_flows[parids]
    for i in range(block_size):
        emars = element_mars[chids+i].exp() # [num_ch_blocks, B]
        epars = params[parpids+i*block_size] # [num_ch_blocks, num_edges]
        eflows = (nflows * epars[:,:,None] * emars[:,None,:] / nmars).sum(dim = 1)
        assert torch.all(torch.abs(eflows - element_flows[chids+i,:]) < 1e-2)


if __name__ == "__main__":
    for bs in [1, 2, 4]:
        for n in [2049, 16385]:
            test_large_sparse_sum_layer(bs, n)

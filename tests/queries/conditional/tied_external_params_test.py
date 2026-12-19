"""
`juice.queries.conditional` and a conditional `juice.queries.sample` where the copies of a tied node share one set of
external parameters (`tie_external`): given once, for the node the copies are of, they answer as a circuit whose copies
take their own is answered with the same tensors given to each.
"""

import random

import pytest
import torch

import pyjuice as juice
import pyjuice.nodes.distributions as dists
from pyjuice.nodes import inputs, multiply, summate
from pyjuice.parameterizations import BlockScale, LowRank

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU")

DEV, V, N, BS, C, B = "cuda:0", 5, 32, 16, 5, 8
KINDS = {
    "blockscale": lambda **kw: BlockScale(ch_block_size = BS, **kw),
    "lowrank": lambda **kw: LowRank(rank = 4, **kw),
    "lowrank_prior": lambda **kw: LowRank(rank = 4, child_log_prior = True, **kw),
}


def _hmm(kind, tie_external):
    """`(pc, its transitions)`: a chain of V variables, the transitions copies of the first one."""
    torch.manual_seed(0)
    with juice.set_block_size(BS):
        chain, transitions = inputs(0, num_node_blocks = N // BS, dist = dists.Categorical(num_cats = C)), []
        for t in range(1, V):
            below = multiply(chain, inputs(t, num_node_blocks = N // BS, dist = dists.Categorical(num_cats = C)))
            chain = transitions[0].duplicate(below, tie_params = True) if transitions else \
                summate(below, num_node_blocks = N // BS, parameterization = KINDS[kind](tie_external = tie_external))
            transitions.append(chain)
        root = summate(multiply(chain), num_node_blocks = 1, block_size = 1)
    root.init_parameters(perturbation = 2.0)
    return juice.compile(root, verbose = False).to(DEV), transitions


@pytest.mark.parametrize("kind", list(KINDS))
def test_queries_given_the_shared_parameters_once(kind):
    (tied, one), (apart, each) = _hmm(kind, True), _hmm(kind, False)
    g = torch.Generator(device = DEV).manual_seed(1)
    tensors = tuple(torch.randn(shape, device = DEV, generator = g) for shape in one[0].parameterization.tensor_shapes(one[0], B))
    x = torch.randint(0, C, (B, V), device = DEV, generator = g)
    miss = torch.rand(B, V, device = DEV, generator = g) < 0.5
    got = [juice.queries.conditional(tied, data = x, missing_mask = miss, target_vars = [1, 3],
                                     sum_external_params = {one[0]: tensors}),
           juice.queries.conditional(apart, data = x, missing_mask = miss, target_vars = [1, 3],
                                     sum_external_params = {ns: tensors for ns in each})]
    assert torch.allclose(got[0], got[1], atol = 1e-5), float((got[0] - got[1]).abs().max())

    draws = []
    for pc, given in ((tied, {one[0]: tensors}), (apart, {ns: tensors for ns in each})):
        juice.queries.marginal(pc, data = x, missing_mask = miss, sum_external_params = given)
        random.seed(0)
        torch.manual_seed(0)
        draws.append(juice.queries.sample(pc, conditional = True, sum_external_params = given))
    assert torch.equal(draws[0], draws[1])

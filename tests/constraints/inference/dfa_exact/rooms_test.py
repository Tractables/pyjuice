"""
Where a session's values lie (``kernels/c/rooms.cuh``), for every kind of sweep: large blocks, which a small one is taken for here, against the same float64 sums as the sweeps' own tests.
"""
import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.kernels.c import get_prefix_module

from . import regions_test, sweep_test
from .prefix_test import Plain, random_automaton, strings
from .regions_test import halves
from .strong_check_test import Float64Reference
from .sweep_test import Truth, questions

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU")


@pytest.fixture(params = ["chain_few", "chain_many", "circuit_few", "circuit_many"])
def kind(request):
    """``(the kernels' module, variables, the automaton, constrained circuit, ask(session, x, missing, targets))``"""
    circuits, many = "circuit" in request.param, "many" in request.param
    dfa = random_automaton(30, 400 if many else 60, 14, 3, dead = 0.3)
    if circuits:
        n, pc = 8, halves(8, 16, 30)
        truth, ask = Float64Reference(pc, dfa, n), regions_test.ask
    else:
        chain = Plain([24] * 9, 30, seed = 2, block = 8)
        n, pc = 9, chain.pc
        truth, ask = Truth(chain, dfa), sweep_test.ask
    return get_prefix_module(circuits = circuits, wide = many), n, dfa, jc.compile(dfa, pc), lambda d, *q: ask(d, truth, *q)


def test_large_blocks(kind):
    """A block of more than a KB, say, is no longer doubled, but grows by an eighth of itself; once half of what is taken of it is not needed, what a question needs is made anew, in a smaller one. The answers are
    right all the while: with every sample's variables observed in an order of its own, and in any session."""
    module, n, dfa, cc, ask = kind
    small, B, smaller = module.large_from(1 << 10), 24, 0                                    # (samples enough for their values to be more than those with nothing observed, which stay)
    try:
        for seed in range(4):
            g = torch.Generator().manual_seed(seed)
            x, order = strings(dfa, B, n, seed), torch.stack([torch.randperm(n, generator = g) for _ in range(B)])
            rounds = [(x, torch.stack([torch.isin(torch.arange(n), o[k:]) for o in order]), torch.stack([torch.arange(n) == o[k] for o in order])) for k in range(n)]
            with cc.decoder(precision = "fp32") as d:
                last = 0
                for q in rounds if seed % 2 else questions(dfa, n, B, 25, seed, change = 0.1, others = False):
                    ask(d, *q)
                    taken, waste, there = d._sweep.sweep.units
                    assert not d._passes and waste <= taken <= there
                    assert there <= max(last * 9 // 8, 2 * taken + 64, 8 * n * B)
                    smaller, last = smaller + (there < last), there
    finally:
        module.large_from(small)
    assert small == 1 << 26 and smaller


def test_other_samples_take_the_block_that_is_there(kind):
    """Another number of samples: everything anew, in the same block, or a larger one."""
    module, n, dfa, cc, ask = kind
    with cc.decoder(precision = "fp32") as d:
        for B in (4, 1, 7, 2):
            for x, missing, targets in questions(dfa, n, B, 5, B, others = False):
                ask(d, x, missing, targets)
            assert not d._passes and d._sweep.sweep.units[0] <= d._sweep.sweep.units[2]

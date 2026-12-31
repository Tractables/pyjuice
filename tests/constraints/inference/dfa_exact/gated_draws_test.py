"""
Strings drawn from a chain under a session's gates, or its low-rank tensors, by the kernels of the chain's own sweeps (``kernels/c/draws_chain.cuh``: a sum's row weighed as it is read; under gates of its own every row of the
evidence has records of its own): every drawn token against its own conditional given the evidence and those drawn before it, by float64 sums.
"""
import random

import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.kernels.c import get_prefix_module

from .conftest import opened
from .draws_test import Follow
from .gated_sweep_test import gated, gates_of
from .lowrank_sweep_test import FORMS, Weighed, low_rank, tensors_of
from .prefix_test import DEV, INF, random_automaton, strings
from .sweep_test import Truth

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU"), pytest.mark.usefixtures("gated_by")]


@pytest.fixture(autouse = True)
def by_kernels(request, monkeypatch):
    def none(*args, **kwargs):
        raise AssertionError("drawn one after the other")
    monkeypatch.setattr("pyjuice.constraints.decoder.in_turn", none)
    monkeypatch.setattr("pyjuice.constraints.draws.in_turn", none)
    random.seed(request.node.name)


@pytest.fixture(params = ["ahead", "on the way", "quick", "hashed"])
def records(request):
    """How a column's record comes to be (as in ``draws_test``); "hashed": in a place that others' columns want too."""
    mod, how = get_prefix_module(gated = True, wide = request.getfixturevalue("gated_by") == "many"), request.param
    was = mod.records_ahead(1e12 if how == "ahead" else 0.0), mod.quick_from(0.0 if how == "quick" else 1e12), mod.records_of(1 << 13 if how == "hashed" else 1 << 25)
    yield how
    mod.records_ahead(was[0]), mod.quick_from(was[1]), mod.records_of(was[2])


def follow(d, truths, x, missing, S, rounds = 1):
    """Strings of every row, drawn ``rounds`` times, against the truth of its own (``truths``: a row's, or all rows')."""
    check = Follow("few")
    for _ in range(rounds):
        out = d.sample(x, missing, num_samples = S)
        for b in range(x.size(0)):
            if missing[b].any():
                check(truths[b % len(truths)], x[b:b + 1], missing[b:b + 1], missing[b:b + 1], out[b:b + 1])
    assert check.check()


def evidence(n, B):
    """Rows that observe nothing, the first ones, something behind their first missing variable, or in between."""
    missing = torch.ones(B, n, dtype = torch.bool)
    for b in range(B):
        missing[b, [[], list(range(n // 2)), [n - 1], [0, n // 2]][b % 4]] = False
    return missing


def tell(chain, block):
    """Every ``block`` latents have a token of their own, nearly: what is drawn otherwise among latents the strings show."""
    with torch.no_grad():
        for leaf in chain.leaves:
            layer = next(layer for layer in chain.pc.input_layer_group if leaf in layer.nodes)
            p = layer.params[slice(*leaf._param_range)].view(-1, chain.V)
            k = torch.arange(p.size(0), device = DEV)
            p[k, k // block % chain.V] += 3.0
            p /= p.sum(1, keepdim = True)


@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("H, block, node, child", [(8, 4, 4, 4), (64, 16, 16, 16), (64, 8, 1, 1), (100, 4, 2, 4), (256, 32, 32, 1), (512, 64, 64, 64), (1100, 4, 2, 4)])
def test_every_token(H, block, node, child, own, records):
    n, B, S = 5 if H <= 512 else 3, 4, 200 if H <= 100 else 80 if H <= 256 else 24
    chain = gated([H] * n, 12, node, child, block, tied = H % 8 == 0, seed = H)
    tell(chain, max(node, child))
    dfa = random_automaton(12, 9, 7, 3, dead = 0.2)
    gates, x = gates_of(chain, B if own else 1, 2, spread = 3.0, shut = 0.1), strings(dfa, B, n, 4)
    if own:                                                             # (rows that differ: what one's gates open another's all but shut)
        for v in gates.values():
            v[1::2] = torch.where(torch.isfinite(v[::2]), -v[::2], -INF)
    truths = [Truth(chain, dfa, {ns: v[b:b + 1] for ns, v in gates.items()}) for b in range(B if own else 1)]
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = gates) as d:
        follow(d, truths, x, torch.ones(B, n, dtype = torch.bool), S)
        follow(d, truths, x, evidence(n, B), S)
        d.conditional(x, evidence(n, B))                                 # (what a session's other questions keep is the draws' too)
        follow(d, truths, x, evidence(n, B), S)


@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize("own", [True, False])
def test_low_rank_sums(form, own, records):
    n, B = 5, 3
    chain = low_rank([64] * n, 12, 8, form, seed = 1)
    dfa, tensors = random_automaton(12, 9, 7, 3, dead = 0.2), tensors_of(chain, B if own else 1, 2)
    truths = [Weighed(chain, dfa, {ns: tuple(t[b:b + 1] for t in ts) for ns, ts in tensors.items()}) for b in range(B if own else 1)]
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = tensors) as d:
        follow(d, truths, strings(dfa, B, n, 4), torch.ones(B, n, dtype = torch.bool), 200, 2)


@pytest.mark.parametrize("H", [64, 256, 512])
@pytest.mark.parametrize("apart", [40.0, 150.0, 900.0])
def test_gates_far_apart(H, apart):
    """What the constraint leaves goes by gates that are no factors in fp32 beside their node's others."""
    n, V, B = 5, 12, 2
    chain = gated([H] * n, V, 16, 4, 16, tied = False, seed = 4, perturbation = 1.0)
    late = torch.arange(H, device = DEV) % 16 >= 12
    with torch.no_grad():
        for leaf in chain.leaves:
            layer = next(layer for layer in chain.pc.input_layer_group if leaf in layer.nodes)
            p = layer.params[slice(*leaf._param_range)].view(-1, V)
            p[late, 6:], p[~late, :6] = 0.0, 0.0
            p[late, torch.arange(H, device = DEV)[late] // 16 % 6] += 3.0             # (which sixteen a latent is of, its tokens tell)
    gates = gates_of(chain, B, 1, spread = 2.0)
    for v in gates.values():
        v[:, :, torch.arange(v.size(2), device = DEV) % 4 == 3] -= apart
    delta = torch.full((3, V), 2, dtype = torch.long)
    delta[0, :6], delta[1, :6] = torch.tensor([0, 1, 0, 1, 1, 0]), torch.tensor([1, 0, 1, 1, 0, 1])
    dfa = jc.DFA(V, torch.arange(V), delta, 0, [0, 1])                   # (the tokens of the latents behind alone, at every variable)
    truths = [Truth(chain, dfa, {ns: v[b:b + 1] for ns, v in gates.items()}) for b in range(B)]
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = gates) as d:
        follow(d, truths, torch.zeros(B, n, dtype = torch.long), torch.ones(B, n, dtype = torch.bool), 100 if H == 64 else 40)


def test_a_row_that_no_string_goes_on_from():
    """... is as it was given; nodes none of whose gates is open lead nowhere."""
    chain = gated([64] * 4, 12, 16, 16, 16, tied = False, seed = 6)
    gates = gates_of(chain, 3, 3)
    gates[chain.sums[2]][1] = -INF
    dfa, x = random_automaton(12, 6, 6, 3, dead = 0.1), torch.zeros(3, 4, dtype = torch.long)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = gates) as d:
        out = d.sample(x, torch.ones(3, 4, dtype = torch.bool), num_samples = 50)
        assert (out[1] == -1).all() and (out[0] >= 0).all() and (out[2] >= 0).all()

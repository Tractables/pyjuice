"""
Levels of a chain with nothing observed in a launch of their own before a question's steps, by steps (``FreeSteps``, ``kernels/c/free.cuh``) or, of many latents, by tiles of the parameters (``FreeRun``), or by a team's steps among
these: against exact float64 sums, plain chains and gated ones, under gates of all samples or of their own, whose levels are their own then; automata of a few columns to the most that these kernels take; latents of any number; all
levels at once or some for each question.
"""

import contextlib

import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.kernels.c import get_prefix_module
from pyjuice.constraints.inference.dfa_exact.queries import prefix

from .conftest import opened
from .gated_sweep_test import GATED, gated, gates_of
from .prefix_test import DEV, INF, Plain, random_automaton, strings
from .sweep_test import SWEEPS, Truth, ask, questions

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU")
STEPS = -100                                                             # (`FreeSteps::STEPS`, as `launched` tells it)


@pytest.fixture(autouse = True)
def by_few(monkeypatch):
    """The sweeps of few columns, whatever their number (as in ``sweep_test``)."""
    monkeypatch.setattr(prefix, "NARROW", 256)


@contextlib.contextmanager
def made(way):
    """Levels made by steps, or by tiles, from one column on; "a team": where a team can, by that, else as is said to be faster."""
    few = [get_prefix_module(gated = on) for on in (False, True)]
    every = few + [get_prefix_module(gated = True, wide = True)]
    columns, by = {"steps": (0, 2), "tiles": (0, 1), "a team": (1 << 20, 0)}[way]
    had = [m.free_steps_from(columns) for m in few], [m.free_by(by) for m in every]
    try:
        yield way
    finally:
        for m, k in zip(few, had[0]):
            m.free_steps_from(k)
        for m, k in zip(every, had[1]):
            m.free_by(k)


@pytest.fixture(params = ["steps", "tiles", "a team"])
def way(request):
    with made(request.param):
        yield request.param


@pytest.fixture(params = ["steps", "tiles", "a team", "many, steps", "many, tiles"])
def way_or_many(request, monkeypatch):
    """As ``way``; or as the sweeps of many columns have them made, always so."""
    *many, by = request.param.split(", ")
    if many:
        monkeypatch.setattr(prefix, "NARROW", 0), monkeypatch.setattr(prefix, "LIGHT", 1 << 20), monkeypatch.setattr(prefix, "ALONE", 0)
    with made(by):
        yield by


def ahead(d, way):
    """How many levels the last question had made before its steps: all as they are to be."""
    by = [("steps" if run[0] == STEPS else "tiles", run[3]) for run in d._sweep.sweep.launched if run[0] < 0]
    assert way == "a team" or all(how == way or levels == 1 for how, levels in by)               # (one level: by steps in any case)
    return sum(levels for _, levels in by)


@pytest.mark.parametrize("states", [3, 14, 60])
@pytest.mark.parametrize("circuit", ["tied", "one variable", "one block", "more than a CTA's", "a team's", "a team's blocks"])
def test_plain_chains(circuit, states, way):
    chain = SWEEPS[circuit](1)
    dfa = random_automaton(chain.V, states, 12, 3, dead = 0.3)
    truth, few = Truth(chain, dfa), max(level.num_nodes for level in chain.leaves) <= 64
    with jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
        for k, q in enumerate(questions(dfa, chain.n, 3, 8, states)):
            ask(d, truth, *q)
            assert not d._passes
        d.reset()
        at = torch.arange(chain.n)[None]
        ask(d, truth, strings(dfa, 1, chain.n, 1), at >= 0, at == 0)
        assert ahead(d, way) == (chain.n - 1 if chain.n > 2 and (way != "a team" or not few) else 0)


@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("states", [3, 50])
@pytest.mark.parametrize("circuit", list(GATED))
def test_under_gates(circuit, states, own, way_or_many):
    """Under gates of its own every sample's levels are its own, always made so."""
    chain = GATED[circuit](5)
    dfa, B = random_automaton(chain.V, states, 12, 4, dead = 0.3), 5
    gates = gates_of(chain, B if own else 1, 7, spread = 3.0, shut = 0.1)
    truth = Truth(chain, dfa, gates)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = gates) as d:
        at = torch.arange(chain.n)[None].expand(B, -1)
        ask(d, truth, strings(dfa, B, chain.n, 1), at >= 0, at == 0)
        assert ahead(d, way_or_many) == chain.n - 1 or not own and way_or_many == "a team"
        for q in questions(dfa, chain.n, B, 8, states, others = not own):
            ask(d, truth, *q)
            assert not d._passes


MANY = {
    "blocks": lambda: gated([512] * 5, 30, 32, 32, 32, seed = 1),
    "every pair": lambda: gated([448] * 4, 30, 1, 1, 64, seed = 2),
    "sizes": lambda: gated([400, 1000, 8, 520, 264, 1024], 30, 4, 8, 8, tied = False, seed = 3),
    "some sums": lambda: gated([384] * 6, 30, 16, 8, 16, levels = lambda t: t % 3 != 1, tied = False, seed = 4),
    "tied gates": lambda: gated([1024] * 5, 30, 64, 32, 64, tie = True, seed = 5),
}


@pytest.mark.parametrize("states, B, own", [(5, 1, True), (60, 1, True), (5, 3, False), (60, 2, True), (5, 11, True)])
@pytest.mark.parametrize("circuit", list(MANY))
def test_of_many_latents_under_gates(circuit, states, B, own, gated_by):
    """By tiles, those of several samples at once, or some after others."""
    chain = MANY[circuit]()
    dfa, n = random_automaton(30, states, 9, 4, dead = 0.4), chain.n
    gates = gates_of(chain, B if own else 1, 7, spread = 3.0, shut = 0.05)
    truth, at = Truth(chain, dfa, gates), torch.arange(n)[None].expand(B, -1)
    with made("tiles"), opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = gates) as d:
        x = strings(dfa, B, n, 1)
        ask(d, truth, x, at >= 0, at == 0)
        assert not d._passes and ahead(d, "tiles") == n - 1
        for q in questions(dfa, n, B, 3 if B > 3 else 6, states, others = not own):
            ask(d, truth, *q)
            assert not d._passes


@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("H", [64, 200])
def test_some_levels_for_every_question(H, own, way):
    """From the end to the front, two variables a question, nothing observed behind them: each makes the levels that the one before did not."""
    chain = gated([H] * 9, 30, 8, 8, 8, tied = False, seed = 2)
    dfa, B, at = random_automaton(30, 20, 9, 2, dead = 0.2), 3, torch.arange(9)[None].expand(3, -1)
    gates = gates_of(chain, B if own else 1, 3)
    truth, x = Truth(chain, dfa, gates), strings(dfa, B, 9, 4)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = gates) as d:
        for t in range(7, -1, -2):
            ask(d, truth, x, at >= 0, at == t)
            assert not d._passes and (not own or ahead(d, way) == (1 if t == 7 else 2))
        ask(d, truth, x, at >= 0, at == 0)                               # (.. and the last one)
        for t in range(9):
            ask(d, truth, x, at >= t, at == t)
            assert ahead(d, way) == 0


@pytest.mark.parametrize("H, states", [(64, 256), (256, 256), (96, 150), (1024, 40)])
def test_as_many_columns_as_there_can_be(H, states, way):
    chain = gated([H] * 4, 50, 32, 32, 32, seed = 1)
    dfa = random_automaton(50, states, 45, 6, dead = 0.6)
    cc, own = jc.compile(dfa, chain.pc), gates_of(chain, 2, 3)
    assert int(cc.backend.width_per_boundary.max()) > states // 2
    for gates in (None, own):
        truth = Truth(chain, dfa, gates)
        with opened(cc, precision = "fp32", **({} if gates is None else dict(sum_external_params = gates))) as d:
            for q in questions(dfa, 4, 2, 5, 3, others = False):
                ask(d, truth, *q)
                assert not d._passes


@pytest.mark.parametrize("H, B", [(32, 150), (64, 70), (256, 17)])
def test_many_samples_of_their_own(H, B, gated_by):
    """More of a level's steps than CTAs run at once."""
    chain = gated([H] * 5, 30, 8, 16, 16, tied = False, seed = 3)
    dfa, gates = random_automaton(30, 40, 9, 2, dead = 0.4), gates_of(chain, B, 3)
    truth = Truth(chain, dfa, gates)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = gates) as d:
        for q in questions(dfa, 5, B, 5, 3, others = False):
            ask(d, truth, *q)
            assert not d._passes


@pytest.mark.parametrize("H, node, child", [(64, 1, 1), (64, 2, 4), (64, 16, 16), (512, 1, 4), (512, 16, 16)])
@pytest.mark.parametrize("apart", [30.0, 80.0, 400.0])
def test_what_no_factor_holds(H, node, child, apart, way_or_many):
    """Nodes whose likely children have nothing below them that the constraint accepts: what is there comes through gates, and by parameters, that are none in fp32 beside the others."""
    n, V, B = 6, 12, 3
    chain = gated([H] * n, V, node, child, 16, tied = False, seed = 4, perturbation = 1.0)
    late = torch.arange(H, device = DEV) % 16 >= 12                      # (latents of the last four of every sixteen alone have tokens that the automaton takes)
    with torch.no_grad():
        for t, leaf in enumerate(chain.leaves):
            layer = next(layer for layer in chain.pc.input_layer_group if leaf in layer.nodes)
            p = layer.params[slice(*leaf._param_range)].view(-1, V)
            p[late, 6:], p[~late, :6] = 0.0, 0.0
        for ns in chain.sums[1:]:
            a, b = ns._param_range
            w = chain.pc.params[a:b].view(ns.num_node_blocks, -1, ns.ch_block_size, ns.block_size)
            w[:, :, 12:] *= 1e-20
    delta = torch.full((3, V), 2, dtype = torch.long)
    delta[0, :6], delta[1, :6] = torch.tensor([0, 1, 0, 1, 1, 0]), torch.tensor([1, 0, 1, 1, 0, 1])
    dfa = jc.DFA(V, torch.arange(V), delta, 0, [0, 1])
    gates, g = gates_of(chain, B, 1, spread = 1.0), torch.Generator(device = DEV).manual_seed(2)
    for ns, v in gates.items():
        size = ns.parameterization.gate_sizes(ns)[1]
        v -= apart * torch.rand(v.shape, device = DEV, generator = g)
        v[:, :, (torch.arange(v.size(2), device = DEV) * size) % 16 >= 12] -= apart
    x, at = torch.randint(0, 6, (B, n), generator = torch.Generator().manual_seed(0)), torch.arange(n)[None].expand(B, -1)
    for given in (gates, {ns: v[:1] for ns, v in gates.items()}):
        truth = Truth(chain, dfa, given)
        with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = given) as d:
            for p in range(n):
                ask(d, truth, x, at >= p, at == p)
                assert not d._passes

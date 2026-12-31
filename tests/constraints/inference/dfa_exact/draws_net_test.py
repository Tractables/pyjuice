"""
Strings drawn from any circuit under a constraint by kernels of their own (``kernels/c/draws_net.cuh``, :mod:`pyjuice.constraints.inference.dfa_exact.queries.sample`): trees of any shape, circuits that split an
interval in many ways, products of several children; every string there is against its probability, with evidence anywhere; the records that samples leave each other; what a session keeps.
"""
import random

import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.kernels.c import get_prefix_module

from .conftest import opened
from .blockscale_test import CHILD_GATES, NODE_GATES, make_gates
from .prefix_test import DEV, INF, random_automaton, strings
from .regions_test import around, four, halves, pd
from .sample_test import KINDS, All, V as V3, as_likely_as, constraint, every_string, frequencies

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU")


@pytest.fixture(autouse = True)
def kernels_alone(request, monkeypatch):
    """No other way serves."""
    def none(*args, **kwargs):
        raise AssertionError("drawn one after the other")
    monkeypatch.setattr("pyjuice.constraints.decoder.in_turn", none)
    monkeypatch.setattr("pyjuice.constraints.draws.in_turn", none)
    random.seed(request.node.name)


@pytest.fixture(params = ["at once", "quick first"])
def many(request):
    """Whether every sample goes first as far as the records tell, by the kernel for many of them."""
    mod = get_prefix_module(circuits = True)
    was = mod.quick_from(0.0 if request.param == "quick first" else 1e12)
    yield request.param
    mod.quick_from(was)


CIRCUITS = {                                                            # by latents
    "halves": lambda H, V: halves(5, H, V, seed = 1), "leaves alone": lambda H, V: halves(4, H, V, seed = 2, over = False), "around": lambda H, V: around(5, H, V, seed = 3),
    "four": lambda H, V: four(H, V, seed = 4), "pd": lambda H, V: pd(4, H, V, seed = 5),
    "sizes": lambda H, V: halves(5, H, V, seed = 6, sizes = lambda i, j: H if (i + j) % 2 else max(H // 2, 4)),
}


class Exact:
    """The probability of every string of a circuit that an automaton accepts, by its number."""

    def __init__(self, pc, dfa, n, V):
        self.n, self.V, x = n, V, every_string(n, V)
        ok = torch.tensor([dfa.accepts(s) for s in x.tolist()])
        self.x, self.code = x, (x * V ** torch.arange(n)).sum(1)
        with torch.no_grad():
            p = torch.cat([pc(part.to(DEV)).view(-1).double().cpu() for part in x.split(1 << 15)])
        self.p = torch.zeros(V ** n, dtype = torch.double).index_add_(0, self.code, torch.where(ok, p, -INF).exp())

    def check(self, out, given = None, observed = ()):
        """Strings ``out`` [S, n] of the row ``given`` whose variables ``observed`` are."""
        p = self.p
        if len(observed):
            fits = (self.x[:, observed] == given[observed]).all(1)
            p = torch.where(torch.zeros_like(p, dtype = torch.bool).index_fill_(0, self.code[fits], True), p, 0.0)
        as_likely_as(frequencies(out, self.n, self.V), p)

    def some(self, B, seed = 0):
        """Strings that are likely enough."""
        g = torch.Generator().manual_seed(seed)
        code = torch.multinomial(self.p / self.p.sum(), B, generator = g)
        return (code[:, None] // self.V ** torch.arange(self.n)) % self.V


@pytest.mark.parametrize("H", [4, 8, 64, 100, 256, 512])
@pytest.mark.parametrize("circuit", list(CIRCUITS))
def test_every_string(circuit, H, many):
    """Without evidence, twice -- by the records that the first call leaves --, and with some variables observed, anywhere: each string as often as it should be."""
    V, S = 5, 30000
    pc = CIRCUITS[circuit](H, V)
    n = pc.num_vars
    dfa = random_automaton(V, 7, 5, H, dead = 0.15)
    exact = Exact(pc, dfa, n, V)
    given = exact.some(3)
    with jc.compile(dfa, pc).decoder() as d:
        for _ in range(2):
            exact.check(d.sample(num_samples = S))
        for observed in ([0], [n - 1], [1, 2], [0, 3], [2], list(range(n - 1)), list(range(1, n))):
            missing = torch.ones(n, dtype = torch.bool)
            missing[observed] = False
            out = d.sample(given, missing, num_samples = S)
            for b in range(len(given)):
                exact.check(out[b], given[b], observed)


@pytest.mark.parametrize("targets", [[1], [0, 4], [2, 3], [4]])
@pytest.mark.parametrize("circuit", ["halves", "around", "pd"])
def test_some_variables_alone(circuit, targets, many):
    """Those that are not asked for are summed over: the others come as often as in all strings together."""
    V, S = 5, 30000
    pc = CIRCUITS[circuit](16, V)
    n = pc.num_vars
    targets = sorted({t % n for t in targets})
    exact, m = Exact(pc, dfa := random_automaton(V, 6, 5, 3, dead = 0.2), n, V), len(targets)
    of = (exact.code[:, None] // V ** torch.tensor(targets) % V * V ** torch.arange(m)).sum(1)
    p = torch.zeros(V ** m, dtype = torch.double).index_add_(0, of, exact.p[exact.code])
    with jc.compile(dfa, pc).decoder() as d:
        for _ in range(2):
            out = d.sample(num_samples = S, targets = targets)
            assert (out[:, [t for t in range(n) if t not in targets]] == -1).all()
            as_likely_as(frequencies(out[:, targets], m, V), p)


def test_rows_of_all_kinds(many):
    """Rows of a call that observe different variables, nothing or everything, that nothing is wanted of, and that no string goes with."""
    V, S = 5, 20000
    pc = CIRCUITS["halves"](16, V)
    n = pc.num_vars
    exact = Exact(pc, dfa := random_automaton(V, 6, 5, 9, dead = 0.25), n, V)
    x, missing = exact.some(6), torch.ones(6, n, dtype = torch.bool)
    observed = [[], [0, 2], [n - 1], [1, 2, 3], list(range(n)), [0]]
    for b, some in enumerate(observed):
        missing[b, some] = False
    wanted = missing.clone()
    wanted[5] = False
    bad = exact.x[exact.p[exact.code] == 0][:1]
    x, missing, wanted = torch.cat([x, bad]), torch.cat([missing, torch.tensor([[False] * (n - 1) + [True]])]), torch.cat([wanted, torch.tensor([[False] * (n - 1) + [True]])])
    dead = not any(dfa.accepts(bad[0, :-1].tolist() + [v]) for v in range(V))
    with jc.compile(dfa, pc).decoder() as d:
        for _ in range(2):
            out = d.sample(x, missing, targets = wanted, num_samples = S).cpu()
            for b in range(4):
                exact.check(out[b], x[b], observed[b])
            assert (out[4] == x[4]).all() and (out[5, :, 0] == x[5, 0]).all() and (out[5, :, 1:] == -1).all() and (out[6, :, :-1] == bad[0, :-1]).all() and (not dead or (out[6, :, -1] == -1).all())


@pytest.mark.parametrize("H", [16, 100, 256, 512])
@pytest.mark.parametrize("circuit", ["halves", "around", "pd", "sizes"])
def test_the_same_strings_whoever_makes_a_record(circuit, H):
    """The same seeds, the same strings: whether the regions' records have room, are made anew by every session while others read them, or find another one's in their place and are of no use; and by both kernels."""
    mod, V = get_prefix_module(circuits = True), 12
    pc, dfa, out = CIRCUITS[circuit](H, V), random_automaton(V, 10, 7, 6, dead = 0.1), []
    cc, given = jc.compile(dfa, pc), strings(dfa, 3, pc.num_vars, 3)
    missing = torch.ones(pc.num_vars, dtype = torch.bool)
    missing[[0, 3]] = False
    for room, quick in ((1 << 25, 1e12), (1 << 25, 0.0), (1, 1e12), (1, 0.0)):
        was, mine = (mod.records_of(room), mod.quick_from(quick)), []
        try:
            for seed in range(12):
                random.seed(seed)
                with cc.decoder() as d:
                    mine += [d.sample(num_samples = 700), d.sample(given, missing, num_samples = 300), d.sample(num_samples = 700)]
        finally:
            mod.records_of(was[0])
            mod.quick_from(was[1])
        out.append(mine)
    assert (out[0][0] >= 0).all() and all(torch.equal(x, y) for mine in out[1:] for x, y in zip(out[0], mine))


@pytest.mark.parametrize("child, node", [("block", "block"), ("fine", "half")])
@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("kind", ["hmm", "hmm_untied", "hmm_block_sparse", "left_linear", "hand_left", "pd", "pd_prod_dominated", "pd_blockified"])
def test_under_gates(kind, shared, child, node, build_pc, many):
    """A session's gates, all samples' or a row its own; chains too, by kernels of theirs (``gated_draws_test``)."""
    n, S, B = KINDS[kind], 20000, 3
    size = 1 if shared else B
    pc, c = build_pc(kind, n, V3, perturbation = 4.0, precision = "fp32", gates = dict(child_gate = CHILD_GATES[child], node_gate = NODE_GATES[node])), constraint()
    inputs = dict(sum_external_params = make_gates(pc, size))
    every = All(pc, c, n, inputs, size)
    good = every.x[every.ok][torch.randperm(int(every.ok.sum()), generator = torch.Generator().manual_seed(1))[:B]]
    with opened(jc.compile(c, pc), **inputs) as d:
        for observed in ([], [1], [0, n - 1], []):
            missing = torch.ones(B, n, dtype = torch.bool)
            missing[:, observed] = False
            out = d.sample(good, missing, num_samples = S)
            for b in range(B):
                as_likely_as(frequencies(out[b], n, V3), every.given(good[b], missing[b], 0 if shared else b))
        rows = torch.stack([d.sample(**(dict(num_samples = 5) if shared else {})) for _ in range(3)])
        assert (rows >= 0).all()


def test_between_other_questions():
    """Draws leave what a session's other questions answer as it is, and these leave the draws; after ``reset`` they are of the parameters as they are then."""
    V, S = 5, 20000
    pc = CIRCUITS["halves"](32, V)
    n = pc.num_vars
    dfa = random_automaton(V, 6, 5, 3, dead = 0.1)
    cc = jc.compile(dfa, pc)
    exact = Exact(pc, dfa, n, V)
    x, missing = exact.some(2), torch.ones(2, n, dtype = torch.bool)
    missing[0, [1, 3]] = missing[1, [0]] = False
    with cc.decoder(precision = "fp32") as d:
        for round_ in range(3):
            before = d.conditional(x, missing, targets = [2]).clone()
            out = d.sample(x, missing, num_samples = S)
            exact.check(out[0], x[0], [1, 3])
            exact.check(out[1], x[1], [0])
            exact.check(d.sample(x[:1], torch.ones(1, n, dtype = torch.bool), num_samples = S)[0])
            assert torch.equal(before, d.conditional(x, missing, targets = [2]))
            with torch.no_grad():
                torch.manual_seed(round_)
                for p in (pc.params, *(layer.params for layer in pc.input_layer_group)):
                    p.mul_(torch.exp(1.5 * torch.randn_like(p)))
            d.reset()
            exact = Exact(pc, dfa, n, V)


def test_what_a_session_holds():
    """All of it goes with the session; and a call of its own leaves nothing."""
    pc, dfa = CIRCUITS["halves"](64, 30), random_automaton(30, 9, 8, 2)
    cc = jc.compile(dfa, pc)
    cc.sample(num_samples = 4)
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated()
    for _ in range(3):
        cc.sample(num_samples = 100)
    assert torch.cuda.memory_allocated() == held
    with cc.decoder() as d:
        d.sample(num_samples = 100)
        most = torch.cuda.memory_allocated()
        for _ in range(20):
            d.sample(num_samples = 100)
        assert torch.cuda.memory_allocated() == most > held
    assert torch.cuda.memory_allocated() == held

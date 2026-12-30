"""
One-off calls of a constrained circuit, ``cc.marginal`` and ``cc.conditional``, by the kernels of a session made for the call
(:mod:`pyjuice.constraints.inference.dfa_exact.queries.answers`): the questions that a session's tests ask, each a call of its own, against the same
float64 sums; that none of them is the passes', but where a storage is named or the kernels do not serve; what is wrong is said as ever; an open
session is not disturbed. And what the kernels read of the parameters: the token sums of the variables that a sample lacks, no others, for one-off
calls and sessions alike -- tables that nobody filled hold NaN here, and no answer shows it.
"""
import itertools

import pytest
import torch

import pyjuice as juice
import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.kernels.score import set_masses
from pyjuice.constraints.inference.dfa_exact.queries import conditional as CO, far, marginal as MA, prefix, regions, wide

from .prefix_test import CIRCUITS, DEV, INF, Plain, close, random_automaton, strings
from .regions_test import CIRCUITS as OTHERS, ask as ask_any, halves, pd
from .strong_check_test import Float64Reference
from .sweep_test import SWEEPS, Truth, ask, questions

ONE_OFF = "kernels"


@pytest.fixture
def no_passes(monkeypatch):
    """A call that the passes would answer fails."""
    def none(*args, **kwargs):
        raise AssertionError("the passes answer")
    monkeypatch.setattr(MA, "run_forward", none)
    monkeypatch.setattr(CO, "weights_of", none)


@pytest.fixture
def unfilled(monkeypatch):
    """What the kernels are given to read is NaN until somebody fills it; the groups of variables that were filled, a list a call."""
    table, part, fill, filled = set_masses.SetMasses.table, set_masses.SetMasses.part, set_masses.SetMasses.fill, []
    monkeypatch.setattr(set_masses.SetMasses, "table", lambda self: table(self).fill_(float("nan")))
    monkeypatch.setattr(set_masses.SetMasses, "part", lambda self: part(self).fill_(float("nan")))
    monkeypatch.setattr(set_masses.SetMasses, "fill", lambda self, table, params, groups = None, *more: (filled.append(groups), fill(self, table, params, groups, *more))[1])
    monkeypatch.setattr(set_masses, "LAUNCH", 0)                         # (no group between two others is read)
    return filled


KINDS = {"few columns": {}, "many columns": dict(NARROW = 0, LIGHT = 1 << 20)}


@pytest.mark.parametrize("kind", list(KINDS))
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("circuit", [c for c in SWEEPS if c != "many"])
def test_chains(circuit, seed, kind, no_passes, unfilled, monkeypatch):
    """Questions of every kind about a chain, each a call of its own, by the kernels for few columns and by those for many."""
    for name, value in KINDS[kind].items():
        monkeypatch.setattr(prefix, name, value)
    chain = SWEEPS[circuit](seed)
    dfa = random_automaton(chain.V, [5, 12, 30][seed], [4, 9, 16][seed], [17, 11, 12][seed], dead = [0.3, 0.1, 0.4][seed], initial = [0, 3, 0][seed])
    truth, g, cc = Truth(chain, dfa), torch.Generator().manual_seed(seed), jc.compile(dfa, chain.pc)
    assert (cc.backend.prefixes.columns is None) == (kind == "many columns")
    for k, (x, missing, targets) in enumerate(questions(dfa, chain.n, [1, 4, 7][seed], 10, seed)):
        few = torch.randint(-1, chain.V + 3, [(11,), (x.size(0), 5), (x.size(0), chain.n, 37)][k % 3], generator = g)
        ask(cc, truth, x.to(DEV) if k % 4 == 3 else x, missing, targets, few = few)


@pytest.mark.parametrize("columns", [256, 0])
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("circuit", list(OTHERS))
def test_other_circuits(circuit, seed, columns, no_passes, unfilled, monkeypatch):
    """Of trees, intervals and all the others a session's kernels take, under few columns and under many."""
    monkeypatch.setattr(regions, "COLUMNS", columns)
    pc = OTHERS[circuit](seed)
    n, V = pc.num_vars, 30
    dfa = random_automaton(V, [5, 9, 12][seed], [4, 9, 16][seed], [17, 11, 12][seed], dead = [0.3, 0.1, 0.4][seed], initial = [0, 3, 0][seed])
    ref, g, cc = Float64Reference(pc, dfa, n), torch.Generator().manual_seed(seed), jc.compile(dfa, pc)
    if cc.backend.regions is None:
        assert columns == 0                                             # (none that fit)
        pytest.skip("a circuit whose steps under many columns no kernel takes")
    for q, (x, missing, targets) in enumerate(questions(dfa, n, [1, 4, 7][seed], 8, seed + 10)):
        few = torch.randint(-1, V + 3, [(11,), (x.size(0), 5), (x.size(0), n, 37)][q % 3], generator = g)
        ask_any(cc, ref, x, missing, targets, few = few)


@pytest.mark.parametrize("sizes, S", [([16] * 6, 300), ([64, 32, 8, 64], 900)])
def test_more_columns_than_sweeps_take(sizes, S, no_passes, unfilled, monkeypatch):
    """Of prefixes, all of one length, by the walk; of anything else by the passes."""
    monkeypatch.setattr(prefix, "by_columns", lambda *args: None)
    monkeypatch.setattr(wide, "COLUMNS", 0)
    chain, dfa = Plain(sizes, 60, tied = len(set(sizes)) == 1, seed = 3), random_automaton(60, S, 24, 3, dead = 0.5)
    truth, cc, n = Truth(chain, dfa), jc.compile(dfa, chain.pc), chain.n
    assert not cc.backend.prefixes.sweeps() and isinstance(cc.backend.prefixes.far(), far.Far)
    x, at = strings(dfa, 3, n, 0), torch.arange(n)[None].expand(3, n)
    for p in range(n + 1):
        ask(cc, truth, x, at >= p, at == p if p < n else None)
        ask(cc, truth, x, at >= p, None)
    with pytest.raises(AssertionError, match = "the passes"):
        cc.marginal(x, at == 0)


@pytest.mark.parametrize("make", [lambda: Plain([16] * 6, 40, tied = False, seed = 1).pc, lambda: Plain([72] * 6, 40, tied = False, seed = 1).pc, lambda: halves(6, 16, 40, seed = 1)])
@pytest.mark.parametrize("many", [False, True])
def test_what_is_read(make, many, no_passes, unfilled, monkeypatch):
    """The token sums of the variables that some sample lacks: none for whole strings, and in a session those of others when a question is the first to need them."""
    if many:
        monkeypatch.setattr(prefix, "NARROW", 0), monkeypatch.setattr(prefix, "LIGHT", 1 << 20), monkeypatch.setattr(regions, "COLUMNS", 0)
    pc, dfa = make(), random_automaton(40, 7, 12, 3, dead = 0.2)
    cc, ref, x, n = jc.compile(dfa, pc), Float64Reference(pc, dfa, 6), strings(dfa, 3, 6, 0), 6
    score = (cc.backend.prefixes or cc.backend.regions).score
    assert sorted(score.group_of.tolist()) == list(range(n))            # (a group each)
    groups = lambda *ts: sorted(int(score.group_of[t]) for t in ts)
    missing = lambda *ts: torch.isin(torch.arange(n), torch.tensor(ts, dtype = torch.long))[None].expand(3, n)
    for ts in ((), (5,), (0, 3), (2, 3, 4, 5), tuple(range(n))):
        ask_any(cc, ref, x, missing(*ts), None)
        assert [sorted(g) for g in unfilled] == ([groups(*ts)] if ts else []), ts
        unfilled.clear()
    with cc.decoder(precision = "fp32") as d:
        for ts, new in (((), ()), ((5,), (5,)), ((5, 3), (3,)), ((3,), ()), (tuple(range(n)), (0, 1, 2, 4)), ((2, 4), ())):
            ask_any(d, ref, x, missing(*ts), missing(*ts) if ts else None)
            assert [sorted(g) for g in unfilled] == ([groups(*new)] if new else []) and not d._passes, ts
            unfilled.clear()
    each = torch.tensor([[True] + [False] * 5, [False] * 6, [False, True, False, False, False, False]])       # (of any sample)
    ask_any(cc, ref, x, each, each)
    assert [sorted(g) for g in unfilled] == [groups(0, 1)]


@pytest.mark.parametrize("make", [lambda: Plain([16] * 6, 40, tied = False, seed = 1).pc, lambda: halves(6, 16, 40, seed = 1)])
def test_what_a_draw_reads(make, no_passes, unfilled):
    """Strings drawn before anything else was asked, after, and of rows that lack other variables than those before: every token as often as it should be."""
    pc, dfa = make(), random_automaton(40, 7, 12, 3, dead = 0.2)
    cc, ref, n = jc.compile(dfa, pc), Float64Reference(pc, dfa, 6), 6
    score = (cc.backend.prefixes or cc.backend.regions).score
    x = cc.sample(num_samples = 1).cpu()                                # (one that something goes on from, whatever is taken out of it)
    unfilled.clear()
    with cc.decoder() as d:
        for asks, ts in ((False, (5,)), (False, (1, 2)), (True, (0, 3)), (False, (0, 3, 4)), (False, tuple(range(n)))):
            miss = torch.isin(torch.arange(n), torch.tensor(ts))[None]
            if asks:
                ask_any(d, ref, x, miss, miss)
            got = d.sample(x, miss, num_samples = 20000)[0]
            total, rows = ref.conditionals(x.to(DEV), miss)
            assert torch.equal(got[:, ~miss[0]].cpu(), x[:, ~miss[0]].expand(20000, -1)) and int(got.min()) >= 0
            for i, t in enumerate(ts):
                p, often = rows[i].exp(), torch.bincount(got[:, t], minlength = 40).double() / 20000
                assert float(((often - p).abs() / (p * (1 - p) / 20000).clamp(min = 1e-12).sqrt()).max()) < 5.5, (ts, t)
    assert sorted({g for groups in unfilled for g in groups}) == sorted(score.group_of.tolist())


def test_who_answers(monkeypatch):
    """The passes, where a storage is named or no kernels serve; the kernels otherwise, at any precision."""
    taken = []
    for mod, name in ((MA, "run_forward"), (CO, "weights_of")):
        was = getattr(mod, name)
        monkeypatch.setattr(mod, name, lambda *a, was = was, **k: (taken.append(1), was(*a, **k))[1])
    chain, dfa = Plain([16] * 6, 40, seed = 1), random_automaton(40, 7, 12, 3, dead = 0.2)
    cc, truth, x, miss = jc.compile(dfa, chain.pc), Truth(chain, dfa), strings(dfa, 3, 6, 0), (torch.arange(6) >= 2)[None].expand(3, 6)
    total, want = truth(x, miss, [2])

    def both(**options):
        taken.clear()
        close(cc.marginal(x, miss, **options), total, 2e-3), close(cc.conditional(x, miss, targets = [2], **options), want[2], 2e-3)
        return len(taken)
    for precision in ("fp32", "tf32", "bf16"):
        assert both(precision = precision) == 0
        for storage in ("dense", "compact"):
            assert both(precision = precision, storage = storage) == 2
    monkeypatch.setattr(prefix, "SWEEP_LARGE", 0)
    assert both() == 2                                                  # (too large a question)
    monkeypatch.undo()


def test_very_many_samples(monkeypatch):
    """More than the kernels answer in a call of its own are the passes', and only there: a session's are not."""
    for mod, pc in ((prefix, Plain([16] * 6, 40, seed = 1).pc), (regions, halves(6, 16, 40, seed = 1))):
        dfa, taken = random_automaton(40, 7, 12, 3, dead = 0.2), []
        cc, ref, x, miss = jc.compile(dfa, pc), Float64Reference(pc, dfa, 6), strings(dfa, 5, 6, 0), (torch.arange(6) >= 2)[None].expand(5, 6)
        chain = cc.backend.prefixes or cc.backend.regions
        with monkeypatch.context() as m:
            m.setattr(mod, "ONCE", 4 * (6 if mod is prefix else len(chain._shape.regions)))
            for where, name in ((MA, "run_forward"), (CO, "weights_of")):
                m.setattr(where, name, lambda *a, was = getattr(where, name), **k: (taken.append(1), was(*a, **k))[1])
            for B, by in ((4, 0), (5, 2)):
                taken.clear()
                for targets in (None, miss[:B]):
                    ask_any(cc, ref, x[:B], miss[:B], targets, tol = 2e-3 if by else 2e-5)                                      # (the passes' conditionals: on bf16 operands)
                assert len(taken) == by, (mod, B)
            taken.clear()
            with cc.decoder(precision = "fp32") as d:
                ask_any(d, ref, x, miss, miss)
                assert not d._passes and not taken


def test_what_is_wrong_is_named():
    """As the passes say it."""
    chain, dfa = Plain([16] * 6, 40, seed = 1), random_automaton(40, 7, 12, 3, dead = 0.2)
    cc, x, miss = jc.compile(dfa, chain.pc), strings(dfa, 3, 6, 0), (torch.arange(6) >= 2)[None].expand(3, 6)
    with pytest.raises(ValueError, match = "missing position"):
        cc.conditional(x, miss, targets = [1])
    with pytest.raises(ValueError, match = "precision"):
        cc.marginal(x, miss, precision = "fp8")
    with pytest.raises(ValueError, match = "storage"):
        cc.conditional(x, miss, storage = "sparse")
    bad = x.clone()
    bad[1, 0] = 40
    for f in (lambda: cc.marginal(bad, miss), lambda: cc.conditional(bad, miss, targets = [3])):
        with pytest.raises(IndexError, match = "40 is not in the vocabulary of 40"):
            f()
    assert cc.conditional(x[:0], miss[:0], targets = [3]).shape == (0, 40)
    assert cc.conditional(x, miss, targets = torch.zeros(3, 6, dtype = torch.bool)).shape == (0, 40)


def test_beside_an_open_session(no_passes):
    """One-off calls between a session's questions leave these as they are, and what is kept for the next ones."""
    for pc in (Plain([16] * 6, 40, tied = False, seed = 1).pc, halves(6, 16, 40, seed = 1), pd(6, 8, 40, seed = 3)):
        dfa = random_automaton(40, 7, 12, 3, dead = 0.2)
        cc, ref = jc.compile(dfa, pc), Float64Reference(pc, dfa, 6)
        asked, between = list(questions(dfa, 6, 3, 10, 5)), list(questions(dfa, 6, 5, 10, 6))
        with cc.decoder(precision = "fp32") as d:
            alone = [d.marginal(x, m).clone() if t is None else d.conditional(x, m, targets = t).clone() for x, m, t in asked]
        with cc.decoder(precision = "fp32") as d:
            for (x, m, t), (y, k, s), want in zip(asked, between, alone):
                assert torch.equal(d.marginal(x, m) if t is None else d.conditional(x, m, targets = t), want)
                ask_any(cc, ref, y, k, s)


def test_parameters_that_change(no_passes):
    """A call reads the parameters as they are, inside and outside of :func:`pyjuice.fast_inference`'s scopes one after another."""
    chain, dfa = Plain([16] * 5, 40, tied = False, seed = 1), random_automaton(40, 7, 12, 3, dead = 0.2)
    cc, x, miss = jc.compile(dfa, chain.pc), strings(dfa, 3, 5, 0), (torch.arange(5) >= 2)[None].expand(3, 5)
    for k in range(3):
        truth = Truth(chain, dfa)
        ask(cc, truth, x, miss, miss)
        with juice.fast_inference():
            ask(cc, truth, x, miss, miss)
        with torch.no_grad():
            for layer in chain.pc.input_layer_group:
                p = layer.params.view(-1, 40)
                p.copy_(torch.softmax(torch.randn(p.shape, device = DEV, generator = torch.Generator(device = DEV).manual_seed(k)), 1))

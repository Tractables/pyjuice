"""
What a :func:`pyjuice.fast_inference` scope keeps of a constrained circuit's answers from one session to the next, and from call to call
(:class:`pyjuice.constraints.inference.dfa_exact.queries.answers.Held`): what follows from the parameters alone -- the token sums, for sessions of any
kind; the values with nothing observed, for those without inputs of their own --, made once; nothing of the samples'. The answers are the exact ones,
whoever asked before; and when the scope is over, or was one without copies of parameters, nothing is left.
"""
import gc

import pytest
import torch

import pyjuice as juice
import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.kernels.score import set_masses
from pyjuice.constraints.inference.dfa_exact.queries import prefix, regions, wide

from .conftest import opened
from .gated_sweep_test import GATED, gates_of
from .prefix_test import DEV, Plain, random_automaton, strings
from .regions_test import ask as ask_any, halves, pd
from .strong_check_test import Float64Reference
from .sweep_test import Truth, ask, questions

ONE_OFF = "kernels"
KINDS = {"few columns": {}, "many columns": dict(NARROW = 0, LIGHT = 1 << 20)}
CIRCUITS = {"tied": lambda s: Plain([16] * 6, 30, seed = s).pc, "untied": lambda s: Plain([24, 8, 72, 40, 16, 16], 30, tied = False, seed = s).pc, "halves": lambda s: halves(6, 16, 30, seed = s), "intervals": lambda s: pd(6, 8, 30, seed = s)}


@pytest.fixture
def filled(monkeypatch):
    """The groups of variables whose token sums were made, one after another; what nobody made is NaN."""
    table, fill, groups = set_masses.SetMasses.table, set_masses.SetMasses.fill, []
    monkeypatch.setattr(set_masses.SetMasses, "table", lambda self: table(self).fill_(float("nan")))
    monkeypatch.setattr(set_masses.SetMasses, "fill", lambda self, table, params, some = None, *more: (groups.extend(some), fill(self, table, params, some, *more))[1])
    monkeypatch.setattr(set_masses, "LAUNCH", 0)
    return groups


def compiled(circuit, seed = 1, S = 7):
    pc = CIRCUITS[circuit](seed)
    dfa = random_automaton(30, S, 9, 3, dead = 0.2)
    return pc, jc.compile(dfa, pc), Float64Reference(pc, dfa, 6), dfa


@pytest.mark.parametrize("kind", list(KINDS))
@pytest.mark.parametrize("circuit", list(CIRCUITS))
def test_sessions_one_after_another(circuit, kind, filled, monkeypatch):
    """Sessions of random questions, of other numbers of samples each, with calls of their own between them and inside them."""
    for name, value in KINDS[kind].items():
        monkeypatch.setattr(prefix, name, value)
    if kind == "many columns":
        monkeypatch.setattr(regions, "COLUMNS", 0)
    pc, cc, ref, dfa = compiled(circuit)
    groups = len(set((cc.backend.prefixes or cc.backend.regions).score.group_of.tolist()))
    with juice.fast_inference():
        for s, B in enumerate((3, 3, 1, 5, 3)):
            with cc.decoder(precision = "fp32") as d:
                assert d._answers is cc.backend.held.answers
                for k, (x, missing, targets) in enumerate(questions(dfa, 6, B, 5, seed = s)):
                    ask_any(d, ref, x, missing, targets)
                    assert not d._passes
                    if k == 2:                                          # (another's, which leaves the session's alone)
                        for y, miss, asked in questions(dfa, 6, 2, 2, seed = 50 + s):
                            ask_any(cc, ref, y, miss, asked)
            assert not cc.backend.held.busy
            for x, missing, targets in questions(dfa, 6, 4, 2, seed = 20 + s):
                ask_any(cc, ref, x, missing, targets)
        assert len(filled) == len(set(filled)) == groups                # (every variable's token sums once)
        assert len(cc.backend.held.masses) == 1
    assert cc.backend.held is None


@pytest.mark.parametrize("circuit", ["untied", "halves"])
def test_what_is_not_made_again(circuit, monkeypatch):
    """A later session's first question makes what its samples need, no more: the values with nothing observed are there."""
    pc, cc, ref, dfa = compiled(circuit)
    x, none, some = strings(dfa, 2, 6, 0), torch.ones(2, 6, dtype = torch.bool), (torch.arange(6) >= 3)[None].expand(2, 6)

    def first(miss):
        with cc.decoder(precision = "fp32") as d:
            ask_any(d, ref, x, miss, miss)
            return d._sweep.sweep.launched if circuit == "untied" else d._sweep.sweep.made[0]
    alone = first(some)
    with juice.fast_inference():
        first(none)
        within = first(some)
        again = first(none)
    assert (sum(run[3] for run in again) < sum(run[3] for run in alone)) if circuit == "untied" else within < alone and again == 0


@pytest.mark.parametrize("circuit", ["tied", "untied", "halves"])
def test_strings_in_a_scope(circuit, filled):
    """Strings drawn by sessions and by calls of their own, before and after questions: every token as often as it should be."""
    pc, cc, ref, dfa = compiled(circuit)
    x = cc.sample(num_samples = 1).cpu()
    filled.clear()
    with juice.fast_inference():
        for s, ts in enumerate(((5,), (0, 2), (1, 2, 3), tuple(range(6)))):
            miss = torch.isin(torch.arange(6), torch.tensor(ts))[None]
            total, rows = ref.conditionals(x.to(DEV), miss)
            if s % 2:
                got = cc.sample(x, miss, num_samples = 20000)[0]
            else:
                with cc.decoder(precision = "fp32") as d:
                    if s:
                        ask_any(d, ref, x, miss, miss)
                    got = d.sample(x, miss, num_samples = 20000)[0]
            assert int(got.min()) >= 0
            for i, t in enumerate(ts):
                p, often = rows[i].exp(), torch.bincount(got[:, t], minlength = 30).double() / 20000
                assert float(((often - p).abs() / (p * (1 - p) / 20000).clamp(min = 1e-12).sqrt()).max()) < 5.5, (ts, t)
        assert len(filled) == len(set(filled))


def test_under_gates(filled):
    """Sessions under gates, others for every one, and sessions without between them: the token sums once for each kind of kernels, everything under gates a session's."""
    chain = GATED["blocks"](1)
    dfa = random_automaton(chain.V, 7, 9, 3, dead = 0.2)
    cc, n = jc.compile(dfa, chain.pc), chain.n
    with juice.fast_inference():
        for s in range(4):
            gates = gates_of(chain, 2, seed = s) if s != 2 else None
            truth = Truth(chain, dfa, gates)
            with opened(cc, precision = "fp32", **({} if gates is None else dict(sum_external_params = gates))) as d:
                for x, missing, targets in questions(dfa, n, 2, 4, seed = s, others = False):
                    ask(d, truth, x, missing, targets)
                    assert not d._passes
        assert len(filled) <= 2
    assert cc.backend.held is None


def test_nothing_is_left(monkeypatch):
    """After the scope the parameters may change; the memory is back."""
    pc, cc, ref, dfa = compiled("untied")
    x, miss = strings(dfa, 3, 6, 0), (torch.arange(6) >= 2)[None].expand(3, 6)
    ask_any(cc, ref, x, miss, miss)
    for k in range(3):
        gc.collect(), torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        with juice.fast_inference():
            with cc.decoder(precision = "fp32") as d:
                ask_any(d, ref, x, miss, miss)
            assert torch.cuda.memory_allocated() > before
            ask_any(cc, ref, x, miss, miss)
        assert cc.backend.held is None and torch.cuda.memory_allocated() <= before
        with torch.no_grad():
            for layer in pc.input_layer_group:
                p = layer.params.view(-1, 30)
                p.copy_(torch.softmax(torch.randn(p.shape, device = DEV, generator = torch.Generator(device = DEV).manual_seed(k)), 1))
        ref = Float64Reference(pc, dfa, 6)
        ask_any(cc, ref, x, miss, miss)


def test_who_keeps():
    """No scope, a scope without copies of parameters, a session with a budget of its own, one inside of another circuit's: whose answers are kept."""
    pc, cc, ref, dfa = compiled("tied")
    other = jc.compile(dfa, CIRCUITS["halves"](2))
    x, miss = strings(dfa, 2, 6, 0), torch.ones(2, 6, dtype = torch.bool)
    with cc.decoder() as d:
        d.conditional(x, miss, targets = [0])
        assert cc.backend.held is None
    with juice.fast_inference(allow_param_copy = False):
        with cc.decoder(precision = "fp32") as d:
            ask_any(d, ref, x, miss, miss)
        ask_any(cc, ref, x, miss, miss)
        assert cc.backend.held is None
    with juice.fast_inference():
        with cc.decoder(memory_budget = 1 << 30) as d:
            d.conditional(x, miss, targets = [0])
            assert d._answers is not cc.backend.held.answers and d._sweep.held is cc.backend.held.masses
        with cc.decoder() as d, other.decoder() as e:
            d.conditional(x, miss, targets = [0]), e.conditional(x, miss, targets = [0])
            assert d._answers is cc.backend.held.answers and e._answers is other.backend.held.answers and cc.backend.held is not other.backend.held
            d.reset()
            ask_any(cc, ref, x, miss, miss)
        assert cc.backend.held.answers.sweep is not None
    assert cc.backend.held is None and other.backend.held is None

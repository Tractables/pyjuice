"""
The masses of an automaton's class sets, all of a circuit's variables at once (``kernels/score/set_masses.py``, ``kernels/c/class_weights.cu``): against float64 sums over the tokens, for classes of one token
and of thousands, rows in any number of input layers, probabilities no normal number holds; then sessions, whose first question they are what it needs of the tokens that are missing.
"""
import types

import numpy as np
import pytest
import torch

import pyjuice as juice
import pyjuice.constraints as jc
from pyjuice.constraints.distributions import TokenClasses
from pyjuice.constraints.inference.dfa_exact.kernels.c import get_class_weights_module
from pyjuice.constraints.inference.dfa_exact.kernels.score import set_masses
from pyjuice.constraints.inference.dfa_exact.queries import prefix

from .conftest import categorical_probs
from .prefix_test import DEV, INF, Plain, random_automaton
from .regions_test import halves, pd
from .regions_test import ask as ask_any
from .strong_check_test import Float64Reference
from .sweep_test import Truth, ask, questions

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or get_class_weights_module() is None, reason = "the kernels run on a GPU, and are compiled on first use")


class Case:
    """Rows of token probabilities in ``layers`` input layers, read by ``groups`` groups of variables, under ``classes`` classes of ``V`` tokens, ``one`` of them of one token; ``sets`` lists of classes as an
    automaton's steps have them, of up to ``most``, and which of them the ``n`` variables take."""

    def __init__(self, V, classes, one, sets, most, n = 9, groups = 3, layers = 1, sizes = (4, 12, 32), seed = 0):
        g = np.random.default_rng(seed)
        of = np.concatenate([np.arange(classes), g.integers(one, classes, V - classes)]) if classes > one else np.arange(V)
        if classes > one:                                                       # (one of them has most of the tokens)
            of[classes + one:][g.random(V - classes - one) < 0.6] = one
            of[classes:classes + classes - one] = np.arange(one, classes)[:max(V - classes, 0)]
        g.shuffle(of)
        self.V, self.of = V, of
        self.classes = TokenClasses(torch.from_numpy(of), classes, 1, host = of, device = DEV)
        lists = [np.sort(g.permutation(classes)[:g.integers(1, max(most, 1) + 1)]) for _ in range(sets)]
        self.lists = lists + [np.array([c]) for c in range(classes)]            # (then the signs: every class one)
        ptr, item = np.cumsum([0] + [len(a) for a in self.lists]).astype(np.int32), self.classes.items()
        self.ptr, self.items = ptr, item[np.concatenate(self.lists)].astype(np.int32)
        steps = [np.sort(g.permutation(sets)[:g.integers(1, sets + 1)]) for _ in range(n)]
        steps[3 % n] = steps[2 % n]
        first = np.cumsum([0] + [len(a) for a in steps])
        self.columns, self.steps = np.stack([first[:-1], first[1:]], 1).astype(np.int64), (np.concatenate(steps) | 7 << 16).astype(np.int32)
        self.columns[3 % n] = self.columns[2 % n]                               # (a variable that has the steps of the one before)
        self.takes = [np.unique(np.concatenate([lists[k] for k in s])) for s in steps]
        # the rows: every group's in one layer, in order, beside some that nobody reads
        sizes = [sizes[i % len(sizes)] for i in range(groups)]
        self.params, firsts, at, self.rows = [], [], 0, [None] * groups
        for k in range(layers):
            mine, there = [i for i in range(groups) if i % layers == k], 3
            for i in mine:
                self.rows[i] = np.arange(at + there, at + there + sizes[i], dtype = np.int64)
                there += sizes[i] + 2
            p = torch.from_numpy(g.random((there, V)) ** 8).to(DEV, torch.float32)
            p[torch.from_numpy(g.random((there, V)) < 0.2).to(DEV)] = 0.0
            self.params.append(p)
            firsts.append(at)
            at += there
        self.group_of = g.permutation(np.arange(n) % groups)
        self.score = types.SimpleNamespace(rows = self.rows, group_of = self.group_of)
        self.all = torch.cat(self.params)
        self.firsts = firsts

    def made(self):
        """The lists, the table and its rows by group."""
        sets = set_masses.ClassSets.of(self.classes, self.columns, self.steps, self.ptr, self.items)
        assert sets is not None
        made = set_masses.SetMasses(sets, self.classes, self.score, self.firsts)
        return sets, made([p.view(-1) for p in self.params]), made.rows_of

    def check(self, tol = 1e-6):
        (sets, table, rows_of), stored = self.made(), self.classes.num_stored
        assert table.shape == (sum(len(r) for r in self.rows), stored + sets.long.size) and [len(r) for r in rows_of] == [len(r) for r in self.rows]
        items, of_item = self.classes.items(), {int(i): c for c, i in enumerate(self.classes.items())}
        for g, rows in enumerate(self.rows):
            p = self.all[torch.from_numpy(rows).to(DEV)].double()
            mass = torch.zeros(p.size(0), self.classes.num_classes, dtype = torch.float64, device = DEV).index_add_(1, torch.from_numpy(self.of).to(DEV), p)
            comes = np.zeros(self.classes.num_classes, dtype = bool)
            for t in np.nonzero(self.group_of == g)[0]:
                comes[self.takes[t]] = True
            comes = comes | (items < 0)                                         # (a token by itself is looked up, whether it comes or not)
            got, want = table[rows_of[g]].double(), torch.where(torch.from_numpy(comes).to(DEV), mass, 0.0)
            of_column = [c for c in range(self.classes.num_classes) if items[c] >= 0]
            lists = [[c] for c in of_column] + [self.lists[k] for k in sets.long]
            assert len(lists) == table.size(1)
            for j, a in enumerate(lists):
                x, y = got[:, j], want[:, torch.from_numpy(np.asarray(a)).to(DEV)].sum(1).log()
                assert torch.equal(torch.isneginf(x), torch.isneginf(y)), (g, j)
                on = torch.isfinite(y)
                assert float(((x - y)[on].abs() - 2.0 ** -23 * y[on].abs()).max() if on.any() else 0) < tol, (g, j)
        # the lists as the session's kernels are told them: their classes, or their one column
        for k, a in enumerate(self.lists):
            told = sets.items[sets.ptr[k]:sets.ptr[k + 1]].tolist()
            long = np.nonzero(sets.long == k)[0]
            assert told == ([stored + int(long[0])] if long.size else [int(items[c]) for c in a])
            if len(a) <= set_masses.SHORT or len(a) <= set_masses.TOLD and all(items[c] < 0 for c in a):
                assert not long.size and [of_item[i] for i in told] == list(a)
        return sets


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("case", [dict(V = 40, classes = 40, one = 40, sets = 6, most = 40), dict(V = 5000, classes = 30, one = 20, sets = 12, most = 25), dict(V = 3000, classes = 7, one = 0, sets = 4, most = 7),
                                  dict(V = 700, classes = 300, one = 290, sets = 50, most = 60, groups = 5, sizes = (4, 8, 20, 64)), dict(V = 2, classes = 1, one = 0, sets = 1, most = 1, n = 4, groups = 1),
                                  dict(V = 20000, classes = 6000, one = 100, sets = 40, most = 5000, groups = 2), dict(V = 900, classes = 50, one = 45, sets = 9, most = 40, layers = 3),
                                  dict(V = 200, classes = 50, one = 45, sets = 9, most = 40, layers = 20, groups = 23, n = 60)])
def test_masses(case, seed):
    """Every class's of a variable's and every long list's, those of the classes that cannot come there nothing."""
    Case(**case, seed = seed).check()


@pytest.mark.parametrize("short, sets, entries", [(0, 1, 1), (1, 3, 50), (3, 1 << 11, 20)])
def test_masses_of_lists_cut_anywhere(short, sets, entries, monkeypatch):
    """Lists of any number of classes as columns, made by few blocks or by one each."""
    monkeypatch.setattr(set_masses, "SHORT", short)
    monkeypatch.setattr(set_masses, "SETS", sets)
    monkeypatch.setattr(set_masses, "ENTRIES", entries)
    for seed in range(3):
        assert Case(V = 900, classes = 60, one = 30, sets = 20, most = 50, seed = seed).check().blocks.size > 2


@pytest.mark.parametrize("turn", [0, 8, 24, 64])
def test_copies_on_the_way(turn, monkeypatch):
    """What else reads the rows of some groups is called for all of them, once, some at a time; the masses are the same."""
    monkeypatch.setattr(set_masses, "rows_at_once", lambda V, device: turn)
    case = Case(V = 900, classes = 50, one = 45, sets = 9, most = 40, layers = 3, groups = 5, sizes = (4, 12, 32, 100))
    params, sets = [p.view(-1) for p in case.params], set_masses.ClassSets.of(case.classes, case.columns, case.steps, case.ptr, case.items)
    made = set_masses.SetMasses(sets, case.classes, case.score, case.firsts)
    whole = made(params)
    for groups in ([0], [4], [3, 1], [0, 1, 2, 3, 4]):
        seen = {g: [] for g in groups}
        assert torch.equal(made(params, {g: lambda a, b, g = g: seen[g].append((a, b)) for g in groups}), whole)
        for g in groups:
            rows, step = len(case.rows[g]), turn or 1000
            assert seen[g] == [(a, min(a + step, rows)) for a in range(0, rows, step)]


@pytest.mark.parametrize("launch", [0, 1 << 40])
def test_rows_of_some_groups(launch, monkeypatch):
    """The rows of the groups that are asked for, and of none that is not but between two of them; a token table on the way is that of one of these alone."""
    monkeypatch.setattr(set_masses, "LAUNCH", launch)
    case = Case(V = 900, classes = 50, one = 45, sets = 9, most = 40, layers = 3, groups = 7, sizes = (4, 12, 32, 100), n = 9)
    params, sets = [p.view(-1) for p in case.params], set_masses.ClassSets.of(case.classes, case.columns, case.steps, case.ptr, case.items)
    made = set_masses.SetMasses(sets, case.classes, case.score, case.firsts)
    whole, sums = made(params), made.sums(params)
    for groups in ([0], [6], [2, 3], [5, 1], [0, 2, 4, 6], [0, 1, 2, 3, 4, 5, 6]):
        table, part, seen = made.table().fill_(float("nan")), made.part().fill_(float("nan")), []
        made.fill(table, params, groups, {groups[-1]: lambda a, b: seen.append((a, b))}, part)
        there = set(groups) if launch == 0 else set(range(min(groups), max(groups) + 1))
        for g, rows in enumerate(made.rows_of):
            first, end, many = made._of_group[g]
            if g in there:
                assert torch.equal(table[rows], whole[rows]) and torch.equal(part[first:end, :many], sums[first:end, :many]), (groups, g)
            else:
                assert torch.isnan(table[rows]).all() and torch.isnan(part[first:end]).all(), (groups, g)
        assert sorted(a for a, _ in seen) == sorted({a for a, _ in seen}) and sum(b - a for a, b in seen) == len(case.rows[groups[-1]])
    assert torch.isnan(made.fill(made.table().fill_(float("nan")), params, [])).all()


def test_rows_at_once():
    """As many as the cache holds, by the parameters of one."""
    cache = getattr(torch.cuda.get_device_properties(DEV), "L2_cache_size", 0)
    for V in (2, 80, 32000, 151936, 1 << 26):
        rows = set_masses.rows_at_once(V, DEV)
        assert rows % 64 == 0 and 4 * V * rows <= 0.6 * cache < 4 * V * (rows + 64)


def test_masses_of_small_numbers():
    """Probabilities that no normal number holds add up as others do; a NaN stays one, a number past all is one."""
    case = Case(V = 1500, classes = 12, one = 6, sets = 6, most = 12, seed = 3)
    for p in case.params:
        p.mul_(2.0 ** -135)                                                     # (fewer digits: as many as they have left)
        assert float(p[p > 0].min()) < 2.0 ** -126
    case.all = torch.cat(case.params)
    case.check()
    case.params[0][3, :] = float("nan")
    case.params[0][4, :] = INF
    table = case.made()[1]
    assert torch.isnan(table[0]).any() and not torch.isfinite(table[0]).any() and torch.isposinf(table[1]).any() and not torch.isnan(table[1:]).any()


def kernels_of(seen, monkeypatch):
    """What a first question takes its masses from."""
    make = set_masses.SetMasses.table
    monkeypatch.setattr(set_masses.SetMasses, "table", lambda self: (seen.append(self), make(self))[1])


@pytest.mark.parametrize("short", [0, 2, 8, None])
def test_sessions(short, monkeypatch):
    """Questions of every kind, of chains and trees, with all of the sets columns of the table, or some, or none (the passes' class masses: no such kernels)."""
    seen = []
    kernels_of(seen, monkeypatch)
    if short is None:
        monkeypatch.setattr(set_masses, "get_class_weights_module", lambda: None)
    else:
        monkeypatch.setattr(set_masses, "SHORT", short)
    dfa, g = random_automaton(80, 7, 40, 3, dead = 0.2), torch.Generator().manual_seed(0)
    for chain, wide in ((Plain([16] * 6, 80, seed = 1), False), (Plain([24, 8, 72, 40], 80, tied = False, seed = 2), False), (Plain([16] * 6, 80, seed = 1), True)):
        with monkeypatch.context() as m:
            if wide:
                m.setattr(prefix, "by_columns", lambda *args: None)
            truth = Truth(chain, dfa)
            with jc.compile(dfa, chain.pc).decoder(precision = "fp32") as d:
                for x, missing, targets in questions(dfa, chain.n, 3, 8, 5):
                    ask(d, truth, x, missing, targets, few = torch.randint(0, 80, (x.size(0), 9), generator = g))
                    assert not d._passes
    for pc in (halves(6, 16, 80), pd(6, 8, 80, seed = 3)):
        ref = Float64Reference(pc, dfa, 6)
        with jc.compile(dfa, pc).decoder(precision = "fp32") as d:
            for x, missing, targets in questions(dfa, 6, 3, 8, 6):
                ask_any(d, ref, x, missing, targets, few = torch.randint(0, 80, (x.size(0), 9), generator = g))
                assert not d._passes
    assert len(seen) == (0 if short is None else 5)


@pytest.mark.parametrize("bf16, precision, dtype", [(False, "fp32", torch.float32), ("auto", "tf32", torch.bfloat16), ("auto", "fp32", torch.float32), (True, "fp32", torch.bfloat16)])
def test_token_tables_made_on_the_way(bf16, precision, dtype, monkeypatch):
    """A first question that has a token table made: the table is the parameters by token, whether they are read some rows at a time or all at once, and the answers are the same."""
    V, dfa, calls = 80, random_automaton(80, 7, 40, 3, dead = 0.2), []
    fill = set_masses.SetMasses.fill
    monkeypatch.setattr(set_masses.SetMasses, "fill", lambda self, table, params, groups = None, copies = None, part = None: (calls.append(sorted(copies or ())), fill(self, table, params, groups, copies, part))[1])
    for chain, tables in ((Plain([256] * 4, V, seed = 1), [0]), (Plain([192, 256, 256], V, tied = False, seed = 2), [0, 1, 2] if bf16 is True else [])):
        cc, x, missing, seen = jc.compile(dfa, chain.pc), torch.zeros(2, chain.n, dtype = torch.long), torch.ones(2, chain.n, dtype = torch.bool), []
        for turn in (0, 64):
            monkeypatch.setattr(set_masses, "rows_at_once", lambda V, device: turn)
            with cc.decoder(precision = precision, bf16_token_table = bf16) as d:
                seen.append(d.conditional(x, missing))
                assert not d._passes and calls.pop() == tables and not calls
                for g in tables:
                    t = int(np.nonzero(d._sweep.chain.score.group_of == g)[0][0])
                    assert torch.equal(cc.backend.state._token_tables[(g, dtype)], categorical_probs(chain.pc, chain.leaves[t]).t().to(dtype))
        assert torch.equal(*seen)


def test_what_is_not_read(monkeypatch):
    """The tokens of classes that cannot come at a variable are not read: they may be anything there."""
    V, n = 300, 5
    of = torch.arange(V) % 6                                                    # (class t alone is what leads from the t-th state to the next; at variable 2 classes 2 and 5)
    delta = torch.full((n + 2, 6), n + 1)
    for t in range(n):
        delta[t, t] = t + 1
    delta[2, 5] = 3
    dfa = jc.DFA(V, of, delta, 0, [n])
    comes = torch.stack([(of == t) | (t == 2) & (of == 5) for t in range(n)])
    for make in (lambda: Plain([16] * n, V, tied = False, seed = 1).pc, lambda: halves(n, 16, V)):
        pc = make()
        truth, cc = Float64Reference(pc, dfa, n), jc.compile(dfa, pc)
        x, missing = torch.zeros(1, n, dtype = torch.long), torch.ones(1, n, dtype = torch.bool)
        whole, want = truth.conditionals(x.to(DEV), missing)
        with torch.no_grad():
            for ns in (ns for ns in pc.root_ns if ns.is_input()):
                layer = next(layer for layer in pc.input_layer_group if ns in layer.nodes)
                a, b = ns._param_range
                layer.params[a:b].view(-1, V)[:, ~comes[ns.scope.to_list()[0]].to(DEV)] = float("nan")
        with cc.decoder(precision = "fp32") as d:
            assert abs(float(d.marginal(x, missing)) - float(whole)) < 2e-5 and not d._passes
            for t in range(n):
                few = comes[t].nonzero()[:, 0]
                rows = d.conditional(x, missing, targets = [t], candidates = few)
                assert not d._passes and float((rows[0].double() - want[t][few.to(DEV)]).abs().max()) < 2e-5


def test_parameters_that_change():
    """A session's masses are of the parameters as it finds them."""
    chain, dfa = Plain([16] * 5, 60, seed = 3), random_automaton(60, 6, 30, 1)
    cc = jc.compile(dfa, chain.pc)
    for k in range(3):
        truth = Truth(chain, dfa)
        with cc.decoder(precision = "fp32") as d:
            for x, missing, targets in questions(dfa, 5, 2, 3, k):
                ask(d, truth, x, missing, targets)
                assert not d._passes
        with torch.no_grad():
            for layer in chain.pc.input_layer_group:
                layer.params.mul_(torch.rand(layer.params.shape, device = DEV) + 0.1)


def test_circuits_that_share_token_classes():
    """The same constraint on another circuit of one structure (``with_pc``): the automaton's lists are the same, the rows its own."""
    a, b, dfa = Plain([16] * 5, 60, tied = False, seed = 3), Plain([16] * 5, 60, tied = False, seed = 4), random_automaton(60, 6, 30, 1)
    ca = jc.compile(dfa, a.pc)
    cb = ca.with_pc(b.pc)
    assert ca.backend.token_classes is cb.backend.token_classes
    for chain, cc in ((a, ca), (b, cb), (a, ca)):
        truth = Truth(chain, dfa)
        with cc.decoder(precision = "fp32") as d:
            for x, missing, targets in questions(dfa, 5, 2, 4, 1):
                ask(d, truth, x, missing, targets)
                assert not d._passes

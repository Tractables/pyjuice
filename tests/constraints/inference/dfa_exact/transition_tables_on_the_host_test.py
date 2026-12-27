"""
The transition tables of a small automaton, built on the host (:mod:`pyjuice.constraints.inference.dfa_exact.kernels.transitions.host`),
against the device's: the same values, types and shapes, whatever the automaton, over random automata and sizes.
"""
import dataclasses
import gc
import weakref

import numpy as np
import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.distributions import TokenClasses
from pyjuice.constraints.inference.dfa_exact.compiled.layout import Transitions, build_layout
from pyjuice.constraints.inference.dfa_exact.kernels import reachability as R
from pyjuice.constraints.inference.dfa_exact.kernels import transitions as TR
from pyjuice.constraints.inference.dfa_exact.kernels.transitions import host as H
from pyjuice.constraints.inference.dfa_exact.kernels.transitions import signatures as TS

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def assert_same(a, b, what):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor), what
        assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.to(b.device), b), (what, a.dtype, b.dtype, a.shape, b.shape)
    elif hasattr(a, "__dataclass_fields__"):
        for k in [f.name for f in dataclasses.fields(a) if f.compare]:
            assert_same(getattr(a, k), getattr(b, k), f"{what}.{k}")
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b), what
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(x, y, f"{what}[{i}]")
    elif hasattr(a, "tolist"):
        assert a.tolist() == b.tolist(), what
    else:
        assert a == b, (what, a, b)


def random_automaton(seed):
    """Sizes from one state up, states that never leave, nothing or much accepted, classes of one token (enumerated) and of several, tokens
    of no class seen anywhere: what the tables read."""
    g = torch.Generator().manual_seed(seed)
    K, C = int(torch.randint(1, 48, (1,), generator = g)), int(torch.randint(1, 12, (1,), generator = g))
    delta = torch.randint(0, K, (K, C), generator = g)
    if seed % 3 == 1:                                          # states that never accept and never leave, entered often
        delta[K // 2:] = torch.arange(K // 2, K)[:, None]
        delta = torch.where(torch.rand(K, C, generator = g) < 0.5, torch.full((K, C), K - 1), delta)
    elif seed % 3 == 2:                                        # few successors a column, many classes to each
        delta = delta % max(K // 4, 1)
    sizes = 1 + (torch.randint(0, 2, (C,), generator = g) * torch.randint(1, 4, (C,), generator = g))
    token_class = torch.repeat_interleave(torch.arange(C), sizes)
    token_class = token_class[torch.randperm(token_class.numel(), generator = g)]
    accept = [] if seed % 11 == 5 else torch.randperm(K, generator = g)[:max(K // 3, 1)].tolist()
    return jc.DFA(token_class.numel(), token_class, delta, 0, accept)


def on_the_device(tr):
    return Transitions(tr.delta, tr.state_id, tr.col_of_state, tr.width, tr.order)


@pytest.mark.parametrize("enumerate_max", [0, 1])
@pytest.mark.parametrize("seed", range(40))
def test_the_tables_of_a_random_automaton_are_the_devices(seed, enumerate_max):
    dfa = random_automaton(seed)
    for n in (1, 2, 5, 16, 33):
        layout = build_layout(dfa, n, device = DEV)
        tr, off = layout.transitions(DEV), None
        off = on_the_device(tr)
        assert isinstance(TR.boundary_groups(tr), H.HostTables) and isinstance(TR.boundary_groups(off), TR.BoundaryGroups)
        host_groups, device_groups = TR.boundary_groups(tr), TR.boundary_groups(off)
        assert host_groups.firsts == device_groups.firsts and host_groups.group == device_groups.group, (seed, n)
        assert host_groups.at.tolist() == device_groups.at.tolist()
        assert_same(host_groups.class_columns, device_groups.class_columns, "class columns")
        for k, end in device_groups.batches:
            for a, b in zip(host_groups.entries(k, end), device_groups.entries(k, end)):
                assert_same(a, b, "entries")
        classes = TokenClasses(layout.token_class, dfa.num_classes, enumerate_max, host = layout.token_class.numpy(), device = DEV)
        en, en_off = TR.enumerated_tokens(tr, classes), TR.enumerated_tokens(off, classes)
        assert_same(en, en_off, f"enumerated {seed} {n}")
        assert_same(TR.next_col_table(tr), TR.next_col_table(off), "next col")
        assert TR.transition_stats(tr) == TR.transition_stats(off), (seed, n, "before the tables")
        for grouped in (True, False):
            assert_same(TR.transition_tables(tr, grouped, en), TR.transition_tables(off, grouped, en_off), f"tables {seed} {n} {grouped}")
            assert_same(TR.transition_tables(tr, grouped), TR.transition_tables(off, grouped), f"tables {seed} {n} {grouped}, no enumeration")
        assert TR.transition_stats(tr) == TR.transition_stats(off), (seed, n, "after the tables")
        sweeps, sweeps_off = R.SweepTables(tr), R.SweepTables(off)
        assert sweeps.group == sweeps_off.group and sweeps.W == sweeps_off.W
        assert_same(sweeps.ptr, sweeps_off.ptr, "sweep ptr")
        assert sweeps.cols.numel() == sweeps_off.cols.numel() and torch.equal(sweeps.cols, sweeps_off.cols), (seed, n)


@pytest.mark.parametrize("seed", range(12))
def test_every_boundarys_columns_keep_the_order_of_the_states(seed):
    """What a state's pairs rest on: one order of the states, which the columns of every boundary keep."""
    dfa = random_automaton(seed)
    for n in (1, 5, 33):
        tr = build_layout(dfa, n, device = DEV).transitions(DEV)
        assert sorted(tr.order.tolist()) == list(range(tr.K))
        rank = torch.empty(tr.K, dtype = torch.int64, device = DEV)
        rank[tr.order] = torch.arange(tr.K, device = DEV)
        for t, w in enumerate(tr.width):
            states = tr.state_id[t, :w]
            assert (rank[states][1:] > rank[states][:-1]).all(), (seed, n, t)
            assert tr.col_of_state[t, states].tolist() == list(range(w)), (seed, n, t)


@pytest.mark.parametrize("seed", range(12))
def test_a_states_pairs_are_the_successors_of_its_moves(seed):
    """Against the moves, a state at a time: its distinct successors in the order of the columns, and every move's among them."""
    tr = on_the_device(build_layout(random_automaton(seed), 16, device = DEV).transitions(DEV))
    groups = TR.boundary_groups(tr)
    state, moves = groups.state.clone(), groups.succ.clone()
    count, start, succ, of_move = groups.pairs
    rank = {s: i for i, s in enumerate(tr.order.tolist())}
    for x in range(tr.K):
        here = state == x
        want = sorted(set(moves[here].tolist()), key = rank.__getitem__)
        assert succ[start[x]:start[x] + count[x]].tolist() == want, (seed, x)
        assert succ[start[x] + of_move[here].long()].tolist() == moves[here].tolist(), (seed, x)


def assert_class_sets_are_the_pairs(groups):
    """Against the moves, a pair at a time: its set's classes are those leading to it, ascending, and pairs of one set lead by one set of classes."""
    state, moves, cls = groups.state.tolist(), groups.succ.tolist(), groups.cls.tolist()
    count, start, succ, of_move = groups.pairs
    of_pair, member, in_set, first, size = groups.class_sets
    assert of_pair.dtype == torch.int32 and member.dtype == torch.int32 and of_pair.numel() == succ.numel()
    assert first.numel() == size.numel() and int(size.sum()) == member.numel() == in_set.numel()
    by_pair = {}
    for x, c, m in zip(state, cls, of_move.tolist()):
        by_pair.setdefault(int(start[x]) + m, []).append(c)
    sets = {}
    for pair, classes in by_pair.items():
        k = int(of_pair[pair])
        assert member[first[k]:first[k] + size[k]].tolist() == classes == sorted(classes), pair
        assert (in_set[first[k]:first[k] + size[k]] == k).all()
        assert sets.setdefault(tuple(classes), k) == k, classes              # (one number a set)
    assert len(sets) == first.numel() and len(by_pair) == succ.numel()


@pytest.mark.parametrize("seed", range(24))
def test_the_class_sets_are_the_pairs(seed):
    for n in (1, 16):
        tr = on_the_device(build_layout(random_automaton(seed), n, device = DEV).transitions(DEV))
        groups = TR.boundary_groups(tr)
        state = groups.state.clone()
        groups.pairs
        groups.state = state
        assert_class_sets_are_the_pairs(groups)


@pytest.mark.parametrize("weights", ["none", "by their number"])
def test_a_collision_of_the_class_sets_hash_only_costs_a_second_try(weights, monkeypatch):
    """Sets of different sizes that collide, or of one size: told apart by what they read, and the next weights' sets, the tables' the same."""
    dfa = jc.DFA.contains([[1, 2]], 5)
    layout = build_layout(dfa, 16, device = DEV)
    tr = layout.transitions(DEV)
    off = on_the_device(tr)
    classes = TokenClasses(layout.token_class, dfa.num_classes, 1, host = layout.token_class.numpy(), device = DEV)
    tries = []
    honest = TR.tables._set_weights

    def set_weights(C, seed, dev):
        tries.append(seed)
        return honest(C, seed, dev) if seed > 0 else torch.full((C,), 0 if weights == "none" else 1, dtype = torch.int64, device = dev)
    monkeypatch.setattr(TR.tables, "_set_weights", set_weights)
    groups = TR.boundary_groups(off)
    state = groups.state.clone()
    groups.pairs
    groups.state = state
    assert_class_sets_are_the_pairs(groups)
    assert tries == [0, 1]
    want = TR.transition_tables(tr, True, TR.enumerated_tokens(tr, classes))
    assert_same(want, TR.transition_tables(off, True, TR.enumerated_tokens(off, classes)), "after a second try")


def test_class_sets_that_never_read_back_are_an_error_not_a_wrong_table(monkeypatch):
    """No hash telling two sets apart, whatever it tries: at the end of its tries, no table on a wrong set."""
    off = on_the_device(build_layout(jc.DFA.contains([[1, 2]], 5), 16, device = DEV).transitions(DEV))
    monkeypatch.setattr(TR.tables, "_set_weights", lambda C, seed, dev: torch.zeros(C, dtype = torch.int64, device = dev))
    with pytest.raises(RuntimeError, match = "sets of classes"):
        TR.boundary_groups(off).class_sets


@pytest.mark.parametrize("enumerate_max", [0, 1])
@pytest.mark.parametrize("seed", range(12))
def test_the_moves_past_what_the_class_sets_may_take_say_the_same(seed, enumerate_max, monkeypatch):
    """Past :data:`CLASS_SET_TERMS` a batch reads its moves; up to it, to the last term, none: the same tables either way, the lists asked for after, the host's."""
    dfa = random_automaton(seed)
    read = []
    moves = TR.tables.BoundaryGroups._live_moves
    monkeypatch.setattr(TR.tables.BoundaryGroups, "_live_moves", lambda self, *a: (read.append(1), moves(self, *a))[1])
    for n in (1, 5, 16):
        layout = build_layout(dfa, n, device = DEV)
        tr = layout.transitions(DEV)
        classes = TokenClasses(layout.token_class, dfa.num_classes, enumerate_max, host = layout.token_class.numpy(), device = DEV)
        want = TR.transition_tables(tr, True, TR.enumerated_tokens(tr, classes))
        probe = on_the_device(tr)
        groups = TR.boundary_groups(probe)
        terms = max((end - k) * groups.class_sets[1].numel() for k, end in groups.batches)
        for most in (terms, terms - 1):
            monkeypatch.setattr(TR.tables, "CLASS_SET_TERMS", most)
            read.clear()
            off = on_the_device(tr)
            en = TR.enumerated_tokens(off, classes)
            got = TR.transition_tables(off, True, en, lists = False)
            assert bool(read) == (most < terms), (seed, n, most, terms)
            groups = TR.boundary_groups(off)
            made = dict(zip(LISTS[3:], groups.class_lists()))
            made.update(zip(PREDECESSORS, groups.predecessors(got)))
            if en.on:
                made.update(zip(LISTS[:3], (groups.enumerated_pointers(en), *groups.enumerated_lists(en.code.long()))))
            assert_same(want, dataclasses.replace(got, **made), f"{seed} {n} {most}")
            assert TR.transition_stats(tr) == TR.transition_stats(off), (seed, n, most)


@pytest.mark.parametrize("enumerate_max", [0, 1])
@pytest.mark.parametrize("seed", range(12))
def test_the_tables_a_group_of_boundaries_at_a_time_are_the_hosts(seed, enumerate_max, monkeypatch):
    """Every group its own batch, so that a sequence end has one of its own, and none kept: the same tables, and a batch's numbers are their group's."""
    monkeypatch.setattr(TR.tables, "BOUNDARY_BATCH", 1)
    monkeypatch.setattr(TR.tables, "BOUNDARY_ENTRIES_KEPT", -1)
    dfa = random_automaton(seed)
    for n in (2, 5, 16):
        layout = build_layout(dfa, n, device = DEV)
        tr = layout.transitions(DEV)
        off = on_the_device(tr)
        classes = TokenClasses(layout.token_class, dfa.num_classes, enumerate_max, host = layout.token_class.numpy(), device = DEV)
        en, en_off = TR.enumerated_tokens(tr, classes), TR.enumerated_tokens(off, classes)
        assert_same(en, en_off, f"enumerated {seed} {n}")
        for grouped in (True, False):
            assert_same(TR.transition_tables(tr, grouped, en), TR.transition_tables(off, grouped, en_off), f"tables {seed} {n} {grouped}")
        assert TR.transition_stats(tr) == TR.transition_stats(off), (seed, n)


def test_the_enumerated_tokens_and_the_grouped_tables_take_one_pass(monkeypatch):
    """Over the moves, the most of what a long layout costs. For the same tokens; for others, or a second time, a pass of its own, and the same tables."""
    dfa = jc.DFA.contains([[1, 2]], 5)
    layout = build_layout(dfa, 16, device = DEV)
    off = on_the_device(layout.transitions(DEV))
    classes = TokenClasses(layout.token_class, dfa.num_classes, 1, host = layout.token_class.numpy(), device = DEV)
    assert classes.num_enumerated > 0
    passes = []
    sweep = TR.tables.BoundaryGroups.sweep
    monkeypatch.setattr(TR.tables.BoundaryGroups, "sweep", lambda self, *a, **k: (passes.append(a[0]), sweep(self, *a, **k))[1])
    en = TR.enumerated_tokens(off, classes)
    assert passes == [True] and TR.boundary_groups(off).swept[0] is en
    first = TR.transition_tables(off, True, en)
    assert passes == [True] and TR.boundary_groups(off).swept is None and first.num_entries > 0
    assert_same(first, TR.transition_tables(off, True, en), "a second time")
    assert passes == [True, True]
    assert_same(TR.enumerated_tokens(off, classes), en, "again")
    other = TR.enumerated_tokens(off, classes)
    assert_same(first, TR.transition_tables(off, True, other), "the same tokens, another object")
    assert TR.boundary_groups(off).swept is None


LISTS = ("enum_ptr", "enum_e", "enum_pair", "cls_ptr", "cls_col", "cls_succ")
PREDECESSORS = ("pred_ptr", "pred_col", "pred_x", "pred_class")


@pytest.mark.parametrize("grouped", [True, False])
def test_tables_without_the_lists_are_the_tables_and_the_lists_come_when_asked_for(grouped, monkeypatch):
    """What a program asks for: one pass, no lists, and the rest the same. The lists, whenever after it: a pass each, none of them over the tables again, the host's."""
    dfa = jc.DFA.contains([[1, 2]], 5)
    layout = build_layout(dfa, 16, device = DEV)
    tr = layout.transitions(DEV)
    off = on_the_device(tr)
    classes = TokenClasses(layout.token_class, dfa.num_classes, 1, host = layout.token_class.numpy(), device = DEV)
    passes = []
    sweep = TR.tables.BoundaryGroups.sweep
    monkeypatch.setattr(TR.tables.BoundaryGroups, "sweep", lambda self, *a, **k: (passes.append(a[0]), sweep(self, *a, **k))[1])
    en = TR.enumerated_tokens(off, classes)
    assert passes == [True]
    without = TR.transition_tables(off, grouped, en, lists = False)
    assert all(getattr(without, f) is None for f in LISTS + PREDECESSORS) and passes == ([True] if grouped else [True, False])
    want = TR.transition_tables(tr, grouped, TR.enumerated_tokens(tr, classes))
    groups = TR.boundary_groups(off)
    stats = TR.transition_stats(off)
    made = dict(zip(LISTS[3:], groups.class_lists()))
    made.update(zip(PREDECESSORS, groups.predecessors(without)))
    if grouped:
        made.update(zip(LISTS[:3], (groups.enumerated_pointers(en), *groups.enumerated_lists(en.code.long()))))
    assert_same(want, dataclasses.replace(without, **made), "the lists when asked for")
    assert passes == ([True] if grouped else [True, False]) and TR.transition_stats(off) == stats
    assert_same(want, TR.transition_tables(off, grouped, TR.enumerated_tokens(off, classes)), "with them, after a pass without")


def test_how_many_enumerated_entries_a_column_has_needs_no_lists():
    """Every column's, against the host's; rows that went past int32 say the same, differences being read modulo it."""
    dfa = jc.DFA.contains([[1, 2]], 5)
    layout = build_layout(dfa, 16, device = DEV)
    tr = layout.transitions(DEV)
    off = on_the_device(tr)
    classes = TokenClasses(layout.token_class, dfa.num_classes, 1, host = layout.token_class.numpy(), device = DEV)
    want = TR.transition_tables(tr, True, TR.enumerated_tokens(tr, classes)).enum_ptr.long()
    en = TR.enumerated_tokens(off, classes)
    groups = TR.boundary_groups(off)
    t, q = torch.meshgrid(torch.arange(tr.n, device = DEV), torch.arange(tr.W, device = DEV), indexing = "ij")
    t, q = t.ravel(), q.ravel()
    counts = want[t, q + 1] - want[t, q]
    assert int(counts.sum()) > 0
    assert_same(groups.enumerated_counts(en, t, q), counts, "counts")
    wrapped = [r + ((1 << 31) - 2) for r in en.column_rows]
    assert all(r.dtype == torch.int32 for r in wrapped) and any(bool((r < 0).any()) for r in wrapped)
    assert_same(groups.enumerated_counts(dataclasses.replace(en, column_rows = wrapped), t, q), counts, "counts past int32")


def test_what_says_how_many_enumerated_entries_belongs_to_the_tokens_not_to_the_layout():
    """Tokens with none enumerated made after: those with some still read theirs, a pass having been made for others."""
    dfa = jc.DFA.contains([[1, 2]], 5)
    layout = build_layout(dfa, 16, device = DEV)
    tr = layout.transitions(DEV)
    off = on_the_device(tr)
    token_classes = lambda most: TokenClasses(layout.token_class, dfa.num_classes, most, host = layout.token_class.numpy(), device = DEV)
    want = TR.transition_tables(tr, True, TR.enumerated_tokens(tr, token_classes(1))).enum_ptr
    en = TR.enumerated_tokens(off, token_classes(1))
    none = TR.enumerated_tokens(off, token_classes(0))
    assert en.on and not none.on and none.column_rows is None
    assert not bool(TR.transition_tables(off, True, none).enum_ptr.any())
    assert_same(TR.boundary_groups(off).enumerated_pointers(en), want, "theirs")


@pytest.mark.parametrize("asked", ["no tokens", "ungrouped", "no tokens, ungrouped"])
def test_a_pass_left_for_the_grouped_tables_of_these_tokens_is_for_nothing_else(asked):
    """What the enumerated tokens' pass made, asked for anything else first: that thing, and the pass let go of."""
    dfa = jc.DFA.contains([[1, 2]], 5)
    layout = build_layout(dfa, 16, device = DEV)
    tr = layout.transitions(DEV)
    off = on_the_device(tr)
    classes = TokenClasses(layout.token_class, dfa.num_classes, 1, host = layout.token_class.numpy(), device = DEV)
    en, en_off = TR.enumerated_tokens(tr, classes), TR.enumerated_tokens(off, classes)
    grouped = "ungrouped" not in asked
    tokens = "no tokens" not in asked
    got = TR.transition_tables(off, grouped, en_off if tokens else None)
    assert got.grouped == grouped and TR.boundary_groups(off).swept is None
    assert_same(TR.transition_tables(tr, grouped, en if tokens else None), got, asked)


@pytest.mark.parametrize("enumerated", [True, False])
def test_a_programs_tables_read_the_moves_once_and_no_entries(enumerated, monkeypatch):
    """The statistics and the classes' columns come with the pass, whatever is enumerated: no second one, none of what a pass makes unneeded."""
    dfa = jc.DFA.contains([[1, 2]], 5)
    layout = build_layout(dfa, 16, device = DEV)
    off = on_the_device(layout.transitions(DEV))
    classes = TokenClasses(layout.token_class, dfa.num_classes, int(enumerated), host = layout.token_class.numpy(), device = DEV)
    def no_entries(self, k, end):
        raise AssertionError("a pass over the entries")
    monkeypatch.setattr(TR.tables.BoundaryGroups, "entries", no_entries)
    en = TR.enumerated_tokens(off, classes)
    assert en.on == enumerated
    assert TR.transition_tables(off, True, en).num_entries > 0
    assert TR.transition_stats(off)[2] >= 1 and TR.boundary_groups(off).class_columns.numel() > 0


@pytest.mark.parametrize("domain", [2, (1 << 15) - 1, 1 << 15, (1 << 15) + 1, 1 << 16, 1 << 31, (1 << 31) + 1, 1 << 40])
def test_a_sort_key_in_the_smallest_type_is_the_key(domain):
    """To the last value below the domain; a stable sort of it the sort of the key."""
    key = torch.tensor([domain - 1, 0, domain // 2, domain - 1, 0], device = DEV)
    small = TR.tables._sort_key(key, domain)
    assert small.tolist() == key.tolist()
    assert torch.equal(torch.argsort(small, stable = True), torch.argsort(key, stable = True))
    assert small.dtype == (torch.int16 if domain <= 1 << 15 else torch.int32 if domain <= 1 << 31 else torch.int64)


def test_more_entries_than_int32_pointers_reach_is_an_error_not_a_wrong_table(monkeypatch):
    off = on_the_device(build_layout(jc.DFA.contains([[1, 2]], 5), 16, device = DEV).transitions(DEV))
    monkeypatch.setattr(TR.tables, "TABLE_ENTRIES_MOST", 0)
    with pytest.raises(RuntimeError, match = "int32"):
        TR.transition_tables(off, True)


def test_lists_past_what_int32_pointers_reach_are_an_error_when_read_and_no_sooner(monkeypatch):
    """At long lengths the lists pass it well before the tables do, and a marginal reads neither."""
    dfa = jc.DFA.contains([[1, 2]], 5)
    layout = build_layout(dfa, 16, device = DEV)
    off = on_the_device(layout.transitions(DEV))
    classes = TokenClasses(layout.token_class, dfa.num_classes, 1, host = layout.token_class.numpy(), device = DEV)
    en = TR.enumerated_tokens(off, classes)
    tables = TR.transition_tables(off, True, en, lists = False)
    groups = TR.boundary_groups(off)
    entries, moves, enumerated = tables.entry_succ.numel(), int(groups.class_columns.sum()), sum(en.column_sizes)
    assert entries < moves and enumerated > 0                           # (not vacuous)
    monkeypatch.setattr(TR.tables, "TABLE_ENTRIES_MOST", entries)
    assert_same(tables, TR.transition_tables(off, True, en, lists = False), "the tables, to the last entry")
    candidates = TR.tables.BoundaryGroups._candidates

    def no_pass(self, *a):
        raise AssertionError("a pass for lists it cannot point at")
    monkeypatch.setattr(TR.tables.BoundaryGroups, "_candidates", no_pass)
    for _ in range(2):                                                  # (and again: nothing half made kept)
        with pytest.raises(RuntimeError, match = "int32"):
            groups.class_lists()
    monkeypatch.setattr(TR.tables.BoundaryGroups, "_candidates", candidates)
    with pytest.raises(RuntimeError, match = "int32"):
        TR.transition_tables(off, True, en)
    monkeypatch.setattr(TR.tables, "TABLE_ENTRIES_MOST", moves)
    assert int(groups.class_lists()[0].max()) == moves
    monkeypatch.setattr(TR.tables, "TABLE_ENTRIES_MOST", enumerated)
    assert int(groups.enumerated_pointers(en).max()) == enumerated
    monkeypatch.setattr(TR.tables, "TABLE_ENTRIES_MOST", enumerated - 1)
    with pytest.raises(RuntimeError, match = "int32"):
        groups.enumerated_pointers(en)


@pytest.mark.parametrize("enumerate_max", [0, 1])
@pytest.mark.parametrize("seed", range(12))
def test_token_classes_are_the_same_read_on_the_host(seed, enumerate_max):
    dfa = random_automaton(seed)
    host = TokenClasses(dfa.token_class, dfa.num_classes, enumerate_max, host = dfa.token_class.numpy(), device = DEV)
    device = TokenClasses(dfa.token_class.to(DEV), dfa.num_classes, enumerate_max)
    for name in ("token_class", "stored_of_class", "class_of_stored", "class_of_stored32", "stored_class", "enumerated_token", "enumerated_tokens"):
        assert_same(getattr(host, name), getattr(device, name), name)
    assert host.num_stored == device.num_stored and host.num_enumerated == device.num_enumerated


@pytest.mark.parametrize("limit", ["HOST_ENTRIES", "HOST_MOVES"])
def test_an_automaton_with_many_entries_stays_on_the_device(limit, monkeypatch):
    dfa = random_automaton(3)
    tr = build_layout(dfa, 16, device = DEV).transitions(DEV)
    monkeypatch.setattr(H, limit, 1)
    assert isinstance(TR.boundary_groups(tr), TR.BoundaryGroups)
    assert TR.transition_tables(tr, True) is not None


@pytest.mark.parametrize("big", [False, True])
def test_a_table_over_every_boundary_past_its_limit_is_the_same(big, monkeypatch):
    """From the distinct boundaries' table on the device, or from the entries where that is large too."""
    dfa = random_automaton(9)
    tr = build_layout(dfa, 33, device = DEV).transitions(DEV)
    want = TR.next_col_table(on_the_device(tr))
    monkeypatch.setattr(H, "HOST_TABLE_ENTRIES", 0 if big else tr.W * tr.C * len(set(TR.boundary_groups(tr).group)))
    assert_same(TR.next_col_table(tr), want, "next col")


def whole(prog, tables = None):
    """A program's tables, the grouped by default, with every list they have elsewhere: on the device those come when asked for."""
    tables = prog.succ if tables is None else tables
    cls_ptr, cls_col, cls_succ = prog.class_lists()
    tables = dataclasses.replace(tables, cls_ptr = cls_ptr, cls_col = cls_col, cls_succ = cls_succ, **dict(zip(PREDECESSORS, prog.pred_lists(tables))))
    if not tables.grouped:
        return tables
    ptr, e, pair = prog.enum_lists()
    return dataclasses.replace(tables, enum_ptr = ptr, enum_e = e, enum_pair = pair)


def as_on_the_host(sig, prog):
    """A signature layout without its own lists, which only the device's has, and with the predecessors' slots, which it has when read."""
    assert sig.pred_x is None
    return dataclasses.replace(sig, pred_x = TS.predecessor_slots(prog, sig), rep_enum_ptr = None, rep_enum_e = None, rep_enum_pair = None)


def assert_lists_of_representatives(prog, sig):
    """A signature layout's lists on the device: of its representative columns those columns' whole, of the others none."""
    if not prog.enum.on:
        assert sig.rep_enum_ptr is None
        return
    ptr, e, pair = prog.enum_lists()
    reps = {(t, q) for t in range(prog.n) for q in sig.rep_col[sig.rep_ptr[t]:sig.rep_ptr[t + 1]].tolist()}
    own = sig.rep_enum_ptr
    assert own.shape == ptr.shape and own.dtype == ptr.dtype
    for t in range(prog.n):
        for q in range(prog.W):
            a, b = int(own[t, q]), int(own[t, q + 1])
            if (t, q) not in reps:
                assert a == b, (t, q)
                continue
            c, d = int(ptr[t, q]), int(ptr[t, q + 1])
            assert sig.rep_enum_e[a:b].tolist() == e[c:d].tolist(), (t, q)
            assert sig.rep_enum_pair[a:b].tolist() == pair[c:d].tolist(), (t, q)


def turns_about(m = 2):
    """The first state goes on, and to whichever of a cycle of ``m`` can still reach the end, in turn: a column of one state and size at every boundary, leading to any of them, which
    only the hash of its operands tells apart: the order of the signatures is the hash's."""
    cycle = (torch.arange(m)[:, None] + 1) % m + 1
    delta = torch.cat([torch.cat([torch.arange(1, m + 1), torch.zeros(1, dtype = torch.long)])[None], cycle.expand(m, m + 1)])
    return jc.DFA(m + 1, torch.arange(m + 1), delta, 0, [1])


CASES = [("hmm", 8), ("hmm_block_sparse", 8), ("pd", 8), ("pd_blockified", 8), ("hand", 5), ("hand_left", 5)]
AUTOMATA = {"contains": lambda V: jc.DFA.contains([[1, 2]], V), "either": lambda V: jc.DFA.contains([[1, 2]], V) | jc.DFA.contains([[2, 2]], V),
            "absent": lambda V: jc.Not(jc.DFA.contains([[2, 2]], V)), "by turns": lambda V: turns_about()}


@pytest.mark.parametrize("name", list(AUTOMATA))
@pytest.mark.parametrize("kind, n", CASES)
def test_a_programs_signature_layout_is_the_devices(kind, n, name, build_pc, monkeypatch):
    """A Program's tables and the layout of its masses by column signature, compiled both ways, on circuits of every shape."""
    V = 3
    pc = build_pc(kind, n, V)

    def program(entries):
        monkeypatch.setattr(H, "HOST_ENTRIES", entries)
        cc = jc.compile(AUTOMATA[name](V), pc)
        prog = cc.backend.program()
        masses = cc.backend.state.masses()
        return cc, prog, TS.signature_masses(prog, masses, prog.trans_size), isinstance(TR.boundary_groups(prog._tr), H.HostTables)

    cc, prog, sig, on_host = program(1 << 20)
    cc_off, prog_off, sig_off, off = program(0)
    assert on_host and not off
    assert (sig is None) == (sig_off is None)
    if sig is not None:
        assert_same(sig, as_on_the_host(sig_off, prog_off), f"signature {kind} {name}")
        assert_lists_of_representatives(prog_off, sig_off)
    assert_same(prog.succ, whole(prog_off), f"succ {kind} {name}")
    for field in ("enum", "next_col"):
        assert_same(getattr(prog, field), getattr(prog_off, field), f"{field} {kind} {name}")
    assert_same(prog.ungrouped_tables(), whole(prog_off, prog_off.ungrouped_tables()), f"ungrouped {kind} {name}")
    assert prog.transition_stats == prog_off.transition_stats


def enumerating_automaton(seed, V):
    """Few states, so that columns repeat their signatures; most classes of one token, so that they are enumerated."""
    g = torch.Generator().manual_seed(seed)
    K, C = int(torch.randint(2, 9, (1,), generator = g)), int(torch.randint(3, V, (1,), generator = g))
    delta = torch.randint(0, K, (K, C), generator = g)
    delta = torch.where(torch.rand(K, C, generator = g) < 0.3, torch.full((K, C), K - 1), delta)
    token_class = torch.cat([torch.arange(C), torch.randint(0, 2, (V - C,), generator = g)])     # (the first two classes: several tokens)
    return jc.DFA(V, token_class[torch.randperm(V, generator = g)], delta, 0, torch.randperm(K, generator = g)[:max(K // 2, 1)].tolist())


@pytest.mark.parametrize("one_group_a_batch", [False, True])
@pytest.mark.parametrize("kind, n", [("hmm", 24), ("hmm_untied", 12)])
def test_signatures_of_enumerated_tokens_and_of_positions_apart_are_the_devices(kind, n, one_group_a_batch, build_pc, monkeypatch):
    """Columns told apart by their enumerated tokens alone, positions reading rows of their own (each a class of positions, with its own
    representatives): the same layout, column for column. What every saving would have refused is built here too. Batches of many groups or of one, a sequence end's its own."""
    from pyjuice.constraints.inference.dfa_exact import backend as BE
    V = 12
    pc = build_pc(kind, n, V)
    if one_group_a_batch:
        monkeypatch.setattr(TR.tables, "BOUNDARY_BATCH", 1)
    monkeypatch.setattr(BE, "ENUMERATE_MAX_TOKENS", 1)
    monkeypatch.setattr(BE, "ENUMERATE_MIN_FRACTION", 0.0)
    monkeypatch.setattr(TS, "SIGNATURE_MIN_SAVING", 0.0)
    enumerated, classes, compared = 0, 0, 0
    for seed in range(24):
        layouts = []
        for entries in (1 << 20, 0):
            monkeypatch.setattr(H, "HOST_ENTRIES", entries)
            cc = jc.compile(enumerating_automaton(seed, V), pc)
            if not cc.backend.layout.satisfiable:
                layouts = None
                break
            prog = cc.backend.program()
            layouts.append((prog, TS.signature_masses(prog, cc.backend.state.masses(), prog.trans_size), cc))
        if layouts is None:
            continue
        (prog, sig, _), (prog_off, sig_off, _) = layouts
        assert isinstance(TR.boundary_groups(prog._tr), H.HostTables) and not isinstance(TR.boundary_groups(prog_off._tr), H.HostTables)
        assert (sig is None) == (sig_off is None), seed
        if sig is None:                                        # (a position without steps, say: nothing to lay out)
            continue
        assert_same(sig, as_on_the_host(sig_off, prog_off), f"signature {kind} {seed}")
        assert_lists_of_representatives(prog_off, sig_off)
        compared += 1
        enumerated += prog.enum.num > 0
        classes = max(classes, prog.assembly.position_classes.steps.size)
    assert compared >= 8 and enumerated >= 4, (compared, enumerated)   # (not vacuous)
    assert (classes > 1) == (kind == "hmm_untied"), classes


def test_columns_whose_hashes_collide_refuse_the_layout(build_pc, monkeypatch):
    """Every column's operands hashed alike: columns of one state and size that lead to different states are told apart by reading them, and the layout refused. Where none are, the
    same layout, as the sizes and the operands say the same."""
    monkeypatch.setattr(H, "HOST_ENTRIES", 0)
    monkeypatch.setattr(TS, "SIGNATURE_MIN_SAVING", 0.0)

    def both(dfa, pc):
        cc = jc.compile(dfa, pc)
        if not cc.backend.layout.satisfiable:
            return None, None
        prog = cc.backend.program()
        masses = cc.backend.state.masses()
        honest = TS.signature_masses(prog, masses, prog.trans_size)
        with monkeypatch.context() as m:
            m.setattr(TS, "_mix", lambda v, salt: torch.zeros_like(v))
            return honest, TS.signature_masses(prog, masses, prog.trans_size)
    n = 24
    pc = build_pc("hmm", n, 12)
    alike = 0
    for seed in range(12):
        honest, forced = both(enumerating_automaton(seed, 12), pc)
        if honest is not None:
            assert forced is not None, seed
            assert_same(honest, forced, f"{seed}")
            alike += 1
    assert alike >= 2
    honest, forced = both(turns_about(), build_pc("hmm", n, 3))
    assert honest is not None and forced is None


def test_the_order_of_signatures_only_a_hash_tells_apart_is_the_hosts(build_pc, monkeypatch):
    """Many of them, one state and size each: another hash, or one that forgets the order of a column's operands, puts them in another order, and slots with them."""
    m, n = 7, 32
    pc = build_pc("hmm", n, m + 1)
    monkeypatch.setattr(TS, "SIGNATURE_MIN_SAVING", 0.0)
    made = []
    for entries in (1 << 20, 0):
        monkeypatch.setattr(H, "HOST_ENTRIES", entries)
        cc = jc.compile(turns_about(m), pc)
        prog = cc.backend.program()
        made.append(TS.signature_masses(prog, cc.backend.state.masses(), prog.trans_size))
    assert made[0] is not None and int(made[0].pairs.max()) >= 2 * m     # (at least these, two pairs each)
    assert_same(made[0], as_on_the_host(made[1], prog), "signatures")


def test_representatives_of_positions_of_classes_in_turn_are_by_position(build_pc, monkeypatch):
    """Classes of positions that take turns, over boundaries that differ: the first position of a class and group is not in the order of the classes and groups."""
    from pyjuice.constraints.inference.dfa_exact import backend as BE
    V, n = 12, 24
    pc = build_pc("hmm", n, V)
    monkeypatch.setattr(BE, "ENUMERATE_MAX_TOKENS", 1)
    monkeypatch.setattr(BE, "ENUMERATE_MIN_FRACTION", 0.0)
    monkeypatch.setattr(TS, "SIGNATURE_MIN_SAVING", 0.0)
    honest = TS.position_classes

    def in_turn(prog, masses):
        real = honest(prog, masses)
        return TS.PositionClasses(masses.row, np.where(real.of >= 0, np.arange(prog.n) % 2, -1), np.array([real.steps[0], real.steps[0]]))
    monkeypatch.setattr(TS, "position_classes", in_turn)
    apart = 0
    for seed in range(24):
        made = []
        for entries in (1 << 20, 0):
            monkeypatch.setattr(H, "HOST_ENTRIES", entries)
            cc = jc.compile(enumerating_automaton(seed, V), pc)
            if not cc.backend.layout.satisfiable:
                break
            prog = cc.backend.program()
            made.append((TS.signature_masses(prog, cc.backend.state.masses(), prog.trans_size), cc, prog))
        if len(made) == 2 and made[0][0] is not None:
            assert_same(made[0][0], as_on_the_host(made[1][0], made[1][2]), f"{seed}")
            rep_t = torch.repeat_interleave(torch.arange(n, device = DEV), made[1][0].rep_ptr[1:] - made[1][0].rep_ptr[:-1])
            apart += len(TR.boundary_groups(made[1][2]._tr).firsts) >= 4 and rep_t.numel() > 0
    assert apart >= 2, apart


@pytest.mark.parametrize("entries", [1 << 20, 0])
def test_a_table_of_no_entries_keeps_its_one_zero_in_a_signature_layout(entries, build_pc, monkeypatch):
    """Nothing accepted at this length: a program's tables and their signature layout, on the host or the device, hold what a kernel reads of nothing."""
    monkeypatch.setattr(H, "HOST_ENTRIES", entries)
    monkeypatch.setattr(TS, "SIGNATURE_MIN_SAVING", 0.0)
    cc = jc.compile(jc.DFA.contains([[1, 2, 1]], 4), build_pc("hmm", 2, 4))
    assert not cc.backend.layout.satisfiable
    prog = cc.backend.program()
    sig = TS.signature_masses(prog, cc.backend.state.masses(), prog.trans_size)
    assert sig is None or (sig.entry_x.tolist() == [0] and (sig.pred_x if sig.pred_x is not None else TS.predecessor_slots(prog, sig)).tolist() == [0])


def test_two_groups_with_columns_alike_share_their_signatures(build_pc):
    """A long sequence: boundaries alike, one group, so no position repeats the work; the layout still covers every position."""
    V = 3
    pc = build_pc("hmm", 32, V)
    cc = jc.compile(jc.DFA.contains([[1, 2]], V), pc)
    prog = cc.backend.program()
    sig = TS.signature_masses(prog, cc.backend.state.masses(), prog.trans_size)
    groups = TR.boundary_groups(prog._tr)
    assert len(groups.firsts) < prog.n
    assert sig is not None and sig.pairs.numel() == prog.n


def test_masses_by_signature_read_no_columns_lists_but_their_representatives(build_pc, monkeypatch):
    """A first query on the device: no pass for every column's enumerated entries. Asked for, they come once, and are the host's."""
    from pyjuice.constraints.inference.dfa_exact import backend as BE
    V, n = 12, 24
    pc = build_pc("hmm", n, V)
    monkeypatch.setattr(BE, "ENUMERATE_MAX_TOKENS", 1)
    monkeypatch.setattr(BE, "ENUMERATE_MIN_FRACTION", 0.0)
    monkeypatch.setattr(TS, "SIGNATURE_MIN_SAVING", 0.0)
    monkeypatch.setattr(H, "HOST_ENTRIES", 0)
    for seed in range(24):
        cc = jc.compile(enumerating_automaton(seed, V), pc)
        prog = cc.backend.program()
        if cc.backend.layout.satisfiable and prog.enum.num > 0:
            break
    assert prog.succ.enum_e is None and prog.succ.enum_ptr is None
    lists = TR.tables.BoundaryGroups.enumerated_lists

    def not_read(self, code):
        raise AssertionError("every column's enumerated entries were read")
    with monkeypatch.context() as m:
        m.setattr(TR.tables.BoundaryGroups, "enumerated_lists", not_read)
        m.setattr(prog, "group_worth", True)
        sig = prog.signature_layout(cc.backend.state.masses())
        assert sig is not None and sig.rep_enum_ptr is not None
    calls = []
    monkeypatch.setattr(TR.tables.BoundaryGroups, "enumerated_lists", lambda self, code: (calls.append(1), lists(self, code))[1])
    first = prog.enum_lists()
    assert first[1] is prog.enum_lists()[1] and calls == [1]


def test_a_program_takes_one_pass_reads_no_move_and_no_list(build_pc, monkeypatch):
    """Its enumerated tokens' and its tables': the most of what a long layout costs, once, over pairs. The moves, up to 17 times as many, and the lists, not at all."""
    from pyjuice.constraints.inference.dfa_exact import backend as BE
    monkeypatch.setattr(BE, "ENUMERATE_MAX_TOKENS", 1)
    monkeypatch.setattr(BE, "ENUMERATE_MIN_FRACTION", 0.0)
    monkeypatch.setattr(H, "HOST_ENTRIES", 0)
    passes = []
    sweep = TR.tables.BoundaryGroups.sweep
    monkeypatch.setattr(TR.tables.BoundaryGroups, "sweep", lambda self, *a, **k: (passes.append(a[0]), sweep(self, *a, **k))[1])

    def not_read(self, *a):
        raise AssertionError("a list, for a program")
    for name in ("class_lists", "enumerated_lists", "enumerated_pointers", "predecessors", "_live_moves"):
        monkeypatch.setattr(TR.tables.BoundaryGroups, name, not_read)
    prog = jc.compile(jc.DFA.contains([[1, 2]], 5), build_pc("hmm", 8, 5)).backend.program()
    assert prog.enum.on and passes == [True] and all(getattr(prog.succ, f) is None for f in LISTS + PREDECESSORS)


@pytest.mark.parametrize("kind, n", CASES)
def test_the_predecessors_come_when_first_read(kind, n, build_pc, monkeypatch):
    """A forward by ``input @ block`` steps alone, an HMM's, reads none, of either form of the tables; a ``block @ input`` step or a top-down pass does, once, and the program keeps
    them. To the bit as tables made on the host do, whichever form the query takes."""
    V = 3
    pc = build_pc(kind, n, V)
    x = torch.zeros(2, n, dtype = torch.long, device = DEV)
    missing = torch.zeros_like(x, dtype = torch.bool)
    missing[:, n // 2:] = True
    dfa = lambda: jc.Not(jc.DFA.contains([[2, 2]], V))
    monkeypatch.setattr(H, "HOST_ENTRIES", 1 << 20)
    cc = jc.compile(dfa(), pc)
    assert cc.backend.program().succ.pred_col is not None
    want_m, want_c = cc.marginal(x, missing).clone(), cc.conditional(x, missing).clone()
    monkeypatch.setattr(H, "HOST_ENTRIES", 0)
    calls = []
    predecessors = TR.tables.BoundaryGroups.predecessors
    monkeypatch.setattr(TR.tables.BoundaryGroups, "predecessors", lambda self, tt: (calls.append(tt), predecessors(self, tt))[1])
    cc = jc.compile(dfa(), pc)
    prog = cc.backend.program()
    assert not calls and prog.succ.pred_col is None
    got_m = cc.marginal(x, missing).clone()
    assert torch.equal(got_m, want_m)
    assert prog.trans.pred_col is None
    forward_reads = any(la.form == "block_input" for la in prog.assembly.launches)
    assert bool(calls) == forward_reads, (kind, [la.form for la in prog.assembly.launches][:6])
    if kind == "hmm":
        assert not forward_reads
    got_c = cc.conditional(x, missing)
    assert torch.equal(got_c, want_c)
    assert len(calls) == len({t.grouped for t in calls})                    # (once a form of the tables: a query takes its own)
    if kind == "hmm":
        assert calls                                                        # (a tree of no such step needs none)
    held, made = prog.pred_lists(), max(len(calls), 1)
    assert torch.equal(cc.conditional(x, missing), want_c) and prog.pred_lists() is held and len(calls) == made


def test_the_lists_by_class_come_with_a_first_conditional(build_pc, monkeypatch):
    """A program and a marginal read none; a conditional's class weights do, a pass once, and answer to the bit as the tables made on the host do."""
    V, n = 5, 12
    pc = build_pc("hmm", n, V)
    x = torch.zeros(2, n, dtype = torch.long, device = DEV)
    missing = torch.zeros_like(x, dtype = torch.bool)
    missing[:, n // 2:] = True
    monkeypatch.setattr(H, "HOST_ENTRIES", 1 << 20)
    cc = jc.compile(jc.DFA.contains([[1, 2]], V), pc)
    assert cc.backend.program().succ.cls_col is not None
    want = cc.conditional(x, missing).clone()
    monkeypatch.setattr(H, "HOST_ENTRIES", 0)
    calls = []
    class_lists = TR.tables.BoundaryGroups.class_lists
    monkeypatch.setattr(TR.tables.BoundaryGroups, "class_lists", lambda self: (calls.append(1), class_lists(self))[1])
    cc = jc.compile(jc.DFA.contains([[1, 2]], V), pc)
    prog = cc.backend.program()
    cc.marginal(x, missing)
    assert not calls and prog.succ.cls_col is None
    got = cc.conditional(x, missing)
    assert len(calls) == 1 and torch.equal(got, want)
    assert cc.conditional(x, missing) is not None and prog.class_lists() is prog._class_lists is not None and len(calls) == 1
    gone = weakref.ref(prog.class_lists()[1])                           # (they go with the circuit, as large as they are; a layout may stay in its cache)
    layout = cc.backend.layout
    del cc, prog, got
    gc.collect()
    assert gone() is None and layout.satisfiable


def test_the_ungrouped_tables_come_when_first_read(build_pc):
    """A whole pass over the moves, which a program that may never read them does not make; what it is to read is known before."""
    pc = build_pc("hmm", 8, 3)
    cc = jc.compile(jc.DFA.contains([[1, 2]], 3), pc)
    prog = cc.backend.program()
    assert not prog.trans_grouped and not cc.backend.grouped and prog._ungrouped is None
    assert prog.transition_buffer().numel() == 1 and prog._ungrouped is None             # (no masses to hold, for those tables)
    assert prog.trans.grouped is False and prog.trans is prog._ungrouped and not prog.trans_persistent
    grouped = prog.succ
    prog.trans_grouped = True
    assert prog.trans is grouped

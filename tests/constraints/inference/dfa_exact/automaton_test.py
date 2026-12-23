"""
The tables by which a session's kernels step along an automaton (:mod:`pyjuice.constraints.inference.dfa_exact.queries.automaton`), against the layout's own table of every column's next one by class,
over random automata: classes that lead on alike, states that never leave, nothing alike.
"""
import numpy as np
import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.distributions import TokenClasses
from pyjuice.constraints.inference.dfa_exact.compiled.layout import build_layout
from pyjuice.constraints.inference.dfa_exact.queries import automaton, prefix, wide


class Backend:
    """What the tables read of one (``automaton``)."""

    def __init__(self, dfa, n):
        self.layout = build_layout(dfa, n)
        self.token_classes = TokenClasses(self.layout.token_class, self.layout.num_classes, 1, host = self.layout.token_class.numpy())
        self.automaton = self.layout, self.token_classes


def random_dfa(seed):
    g = np.random.default_rng(seed)
    K, C, kind = int(g.integers(1, 40)), int(g.integers(1, 30)), seed % 5
    delta = g.integers(0, K, (K, C))
    if kind == 1:                                                       # states that never leave, entered often
        delta[K // 2:] = np.arange(K // 2, K)[:, None]
        delta = np.where(g.random((K, C)) < 0.5, K - 1, delta)
    elif kind == 2:                                                     # few next states, by many classes each
        delta = delta % max(K // 4, 1)
    elif kind == 3:                                                     # most classes lead nowhere
        delta = np.where(g.random((K, C)) < 0.8, K - 1, delta)
        delta[K - 1] = K - 1
    token_class = np.repeat(np.arange(C), 1 + g.integers(0, 2, C) * g.integers(1, 4, C))
    g.shuffle(token_class)
    return jc.DFA(token_class.size, token_class, delta, int(g.integers(0, K)), g.permutation(K)[:max(K // 3, 1)].tolist())


def next_by_class(layout, t):
    """[width[t], C]: the next column, the accepted ones at the end one."""
    nxt = layout.next_col_at(t).numpy()
    return np.where(nxt >= 0, 0, -1) if t + 1 == layout.n else nxt


def moves_of(backend):
    moves = automaton.live_moves(backend.layout, None)
    moves[3][-1] = torch.where(moves[3][-1] >= 0, 0, -1)
    return moves


def assert_steps(layout, columns, steps, sets, once):
    """Every column's steps are its next ones by class, one a next column; at the end a column's are one if ``once``."""
    n, C, W = layout.n, layout.num_classes, columns.shape[1] - 1
    for t in range(n):
        want, w = next_by_class(layout, t), int(layout.width[t])
        assert (columns[t, w:] == columns[t, W]).all()
        for q in range(w):
            row, seen = np.full(C, -1), []
            for e in range(columns[t, q], columns[t, q + 1]):
                classes = sets[steps[e] & 0xffff]
                assert (row[classes] == -1).all()
                row[classes] = steps[e] >> 16
                seen.append(steps[e] >> 16)
            assert np.array_equal(row, want[q]), (t, q)
            assert t + 1 == n and not once or len(set(seen)) == len(seen)


@pytest.mark.parametrize("part", range(4))
def test_tables_say_what_the_layout_does(part):
    looked = 0
    for seed, n in ((seed, n) for seed in range(15 * part, 15 * part + 15) for n in (1, 2, 6)):
        dfa = random_dfa(seed)
        backend = Backend(dfa, n)
        layout, C = backend.layout, backend.layout.num_classes
        if not layout.satisfiable:
            continue
        looked, item = looked + 1, backend.token_classes.items()
        moves, W, width = moves_of(backend), automaton.most_columns(layout), np.append(layout.width[:n].numpy(), 1)
        columns, steps, jump, sign, ptr, items = (a.numpy() for a in prefix.by_columns(*backend.automaton, moves, 1 << 12))
        signs, begin = jump.shape[1], [ptr[k:k + 2].tolist() for k in range(ptr.size - 1)]
        of_item = np.full(2 * C + dfa.vocab_size + 2, -1)
        of_item[item] = np.arange(C)                                    # (an item names its class: a column, or -1 - a token)
        lists = [of_item[items[a:b]] for a, b in begin]
        assert all((np.diff(a) > 0).all() for a in lists)               # (in order)
        assert all(np.array_equal(a, np.nonzero(sign == k)[0]) for k, a in enumerate(lists[-signs:]))
        assert_steps(layout, columns, steps, lists[:-signs], once = True)
        for t in range(n):
            assert np.array_equal(jump[t][sign][:, :width[t]].T, next_by_class(layout, t)) and (jump[t][:, width[t]:] == -1).all()
        first, kinds, to = (a.numpy() for a in moves[:3])               # as few signs as there are ways to lead on
        table = np.full((first.size - 1, C), -1)
        table[np.repeat(np.arange(first.size - 1), np.diff(first)), kinds] = to
        assert np.unique(table, axis = 1).shape[1] == signs
        widths, columns, steps, state, place, after, sign, ptr, items, has = (a.numpy() for a in wide.tables_of(*backend.automaton, moves, 1 << 12))
        sets = [of_item[items[a:b]] for a, b in zip(ptr[:-1], ptr[1:])][:has.shape[0]]
        assert np.array_equal(widths, width) and (after.shape, len(sets)) == ((signs, first.size - 1), len({a.tobytes() for a in sets}))
        assert_steps(layout, columns, steps, sets, once = False)
        assert all(np.array_equal(np.nonzero(has[k][sign])[0], a) for k, a in enumerate(sets))
        for t in range(n):
            nxt = np.append(place[t + 1], -1)[after[:, state[t, :width[t]]]]
            assert np.array_equal(nxt[sign].T, next_by_class(layout, t))
    assert looked > 25                                                  # (of 45: the others accept nothing)


def test_tables_too_large_are_none(monkeypatch):
    backend = Backend(random_dfa(2), 6)
    moves, W = moves_of(backend), automaton.most_columns(backend.layout)
    assert prefix.by_columns(*backend.automaton, moves, W) is not None and wide.tables_of(*backend.automaton, moves, W) is not None
    assert prefix.by_columns(*backend.automaton, moves, W - 1) is None and wide.tables_of(*backend.automaton, moves, W - 1) is None
    entries = wide.tables_of(*backend.automaton, moves, W)[5].numel()              # (signs times states)
    monkeypatch.setattr(wide, "TABLES", entries)
    assert wide.tables_of(*backend.automaton, moves, W) is not None
    monkeypatch.setattr(wide, "TABLES", entries - 1)
    assert wide.tables_of(*backend.automaton, moves, W) is None
    most = max(entries, prefix.by_columns(*backend.automaton, moves, W)[2].numel())
    monkeypatch.setattr(prefix, "TABLES", most)
    assert prefix.by_columns(*backend.automaton, moves, W) is not None
    monkeypatch.setattr(prefix, "TABLES", most - 1)
    assert prefix.by_columns(*backend.automaton, moves, W) is None


def test_two_sums_that_agree_by_chance_are_told_apart(monkeypatch):
    """The sets and the signs are told apart by a sum of 64 bits: were two of them to agree, the tables are none, not wrong."""
    first, kinds, to = np.array([0, 2, 4, 4]), np.array([0, 1, 1, 2], dtype = np.int32), np.array([0, 1, 1, 0], dtype = np.int32)
    monkeypatch.setattr(automaton, "_mixed", lambda x: np.uint64(1))    # (every number alike: a sum counts the moves)
    signs_of, sets_of = automaton.signs_of.py_func, automaton.sets_of.py_func
    assert not signs_of(first, kinds, to, 3, 1 << 20)[3] and not sets_of(first, kinds, to)[5]
    monkeypatch.undo()
    assert signs_of(first, kinds, to, 3, 1 << 20)[3] and sets_of(first, kinds, to)[5]

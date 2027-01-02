"""
The part of an automaton that a session's slots lead to (``kernels/c/reached.h``): what the questions of a chain over a sample's slots go by, in place of all of the automaton (:mod:`pyjuice.constraints.inference.dfa_exact.queries.chain`).
As few columns at a boundary as tell the strings of the slots apart, counted here from their definition; the exact answers, whatever is asked in whatever order after whatever text, rows with no string among others; automata that are
there as a table or as moves alone; automata too large for tables of all their states; and parts that are too large, which leave the questions to the other ways.
"""
import random

import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.compiled import layout as layouts
from pyjuice.constraints.inference.dfa_exact.queries import chain as chains, elsewhere, slots
from pyjuice.constraints.language.backend import token_lift

from ...language.counters_test import LONG_TOKENS, vocabulary_of
from .chain_test import DEV, INF, Chain, assert_conditionals, assert_marginals, joint, random_automaton, some_slots, truth
from .conftest import opened
from .slots_test import told

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU")
KINDS = ["plain", "rank", "prior", "terms"]


def picker(seed):
    g = torch.Generator().manual_seed(seed)
    return lambda xs: xs[int(torch.randint(len(xs), (), generator = g))]


def columns_of(dfa, kinds, states):
    """``([columns at every boundary], [the first one of the strings from each of the states, None: there are none])`` for the classes ``kinds``, a set a variable: the states that these lead to count for one where the same strings of the classes are accepted
    from them, and for none where none is."""
    n, delta, accept = len(kinds), dfa.delta.tolist(), dfa.accept.tolist()
    at = [set(states)]
    for some in kinds:
        at.append({delta[q][c] for q in at[-1] for c in some})
    what = {q: 0 for q in at[n] if accept[q]}                                                           # (a state -> the number of its set of strings)
    columns = [1]                                                                                       # (at the end one, whether something is accepted or not)
    for t in range(n - 1, -1, -1):
        rows = {q: tuple(what.get(delta[q][c]) for c in sorted(kinds[t])) for q in at[t]}
        number = {}
        for q in sorted(at[t]):
            if any(k is not None for k in rows[q]):
                number.setdefault(rows[q], len(number))
        what = {q: number[r] for q, r in rows.items() if r in number}
        columns.append(len(number))
    return columns[::-1], [what.get(q) for q in states]


@pytest.fixture(params = ["64 at a time", "class by class"])
def search(request):
    """How the host goes through the classes of a list."""
    from pyjuice.constraints.inference.dfa_exact.kernels.c import get_chain_module
    mod, fast = get_chain_module(), request.param == "64 at a time"
    was = mod.vectors(fast)
    if fast and not mod.vectors(True):
        pytest.skip("the processor has no such vectors")
    yield request.param
    mod.vectors(was)


@pytest.mark.parametrize("seed", range(40))
def test_as_few_columns_as_tell_the_strings_apart(seed, search):
    """Of every sample's slots, or of all rows' together, from a state for all of them or one a row."""
    pick, B = picker(seed), 4
    own, n, K = seed % 2 == 0, pick([1, 2, 5, 9]), pick([4, 12, 40])
    chain, V = Chain([4] * n, [True] * n, K, ["plain"] * n, ["rank"] * n, seed = seed), K + pick([1, 30])
    dfa = random_automaton(V, pick([1, 3, 12, 60]), pick([1, 2, 7, V]), seed, dead = pick([0.0, 0.2, 0.6, 0.9]))
    if seed % 5 == 0:                                                                                   # (states that count to 30, which a string of few tokens does not: most of them alike)
        counter = torch.arange(1, 32)[:, None].expand(-1, 3).clone()
        counter[:, 2], counter[30] = torch.arange(31), 31
        dfa = jc.DFA(V, torch.arange(V) % 3, torch.cat([counter, torch.tensor([[31] * 3])]), 0, list(range(31)))
    ids = some_slots(chain, B if own else 1, V, seed, none = pick([0.0, 0.3, 0.9]))
    cc = jc.compile(dfa, chain.pc)
    session = cc.backend.chain.session(told(chain.tensors(B, seed), ids))
    classes = [[{int(dfa.token_class[v]) for v in ids[k, t].tolist() if v >= 0} for t in range(n)] for k in range(ids.size(0))]
    for states in ([dfa.initial], [int(q) for q in torch.randint(0, dfa.num_states, (B,), generator = torch.Generator().manual_seed(seed))]):
        session.begin_at(torch.tensor(states).numpy())
        if own:
            want = [columns_of(dfa, classes[b], [states[b if len(states) > 1 else 0]]) for b in range(B)]
            columns, begins = [c for some, _ in want for c in some], [first[0] for _, first in want]
        else:
            columns, begins = columns_of(dfa, classes[0], states)
        assert session.made.is_few(64) == (max(columns) <= 64)
        if max(columns) <= 64:
            got, first = session.made.part()
            assert got == columns and session.made.columns == max(1, *columns)
            assert len(first) == len(begins) and [k < 0 for k in first] == [k is None for k in begins]
            if not own:                                                                                 # (one column where they are alike)
                assert [first.index(k) for k in first] == [begins.index(k) for k in begins]


@pytest.mark.parametrize("seed", range(36))
def test_either_way_of_the_search(seed):
    """64 classes at a time or one by one: the same columns, moves and masses, and the bits of every answer; of lists of a class up to more than 64, or none, and of up to thousands of states. From seed 32 on: some 250 of them at a
    boundary, which are four columns."""
    from pyjuice.constraints.inference.dfa_exact.kernels.c import get_chain_module
    mod, pick, B, n = get_chain_module(), picker(70 + seed), 3, 4
    was = mod.vectors(True)
    fast = mod.vectors(True)
    chain = Chain([8] * n, [True] * n, 160, ["prior"] * n, ["rank"] * n, seed = seed)
    many = seed >= 32
    C, S = [50, 60, 33, 64][seed - 32] if many else [1, 2, 32, 33, 63, 64, 65, 150][seed % 8], 248 if many else [3, 40, 250, 3000][seed // 8]
    V = chain.K + 40
    g = torch.Generator().manual_seed(seed)
    near = torch.randint(0, pick([1, 3, 9]), (S + 1, C), generator = g)                                 # (to a few states each, or anywhere)
    delta = torch.where(torch.rand(S + 1, C, generator = g) < 0.9, (torch.arange(S + 1)[:, None] * 7 + near) % S, torch.randint(0, S + 1, (S + 1, C), generator = g))
    accept = torch.randperm(S, generator = g)[:max(1, S // 2)].tolist()
    if many:
        delta[:S], accept = (torch.arange(S)[:, None] * 7 + torch.arange(C)) % S, [s for s in range(S) if s % 4 < 2]
    delta[S] = S
    dfa = jc.DFA(V, torch.cat([torch.arange(C), torch.randint(0, C, (V - C,), generator = g)])[torch.randperm(V, generator = g)], delta, 0, accept)
    ids, given = some_slots(chain, B, V, seed, none = pick([0.0, 0.5]) if not many else 0.0), chain.tensors(B, seed)
    if seed % 3 == 0:
        ids[1, 2] = -1                                                                                  # (a list of no token)
    cc, x, missing = jc.compile(dfa, chain.pc), torch.zeros(B, n, dtype = torch.long), torch.ones(B, n, dtype = torch.bool)
    out = []
    for way in (True, False):
        mod.vectors(way)
        with opened(cc, precision = "fp32", **told(given, ids)) as d:
            answers = [d.marginal(history = [[int(v) for v in torch.randint(0, V, (b,), generator = torch.Generator().manual_seed(seed))] for b in range(B)]), d.conditional(x, missing)]
            made, parts = d._external.made, []
            if made.is_few(64):
                masses, rows = (t.cpu() for t in made.weighed()[2:])
                rows = rows.contiguous().view(torch.int16)
                for k, row in enumerate(rows):                                                          # (a list's: where its columns' moves begin, these, and what the slots weigh of each; behind them nobody has written)
                    moves = int(row[made.columns])
                    parts += [row[:made.columns + 1 + moves], masses[k // n, k % n, :moves]]
            out.append((made.is_few(64), made.columns, made.part(), parts, answers))
    mod.vectors(was)
    (a, b), same = out, lambda x, y: torch.equal(torch.nan_to_num(x, nan = 1e9), torch.nan_to_num(y, nan = 1e9))
    assert a[:2] == b[:2] and (not a[0] or a[2] == b[2]) and all(same(x, y) for x, y in zip(a[3] + a[4], b[3] + b[4]))
    assert not many or a[:2] == (True, 4)
    if not fast:
        pytest.skip("the processor has no such vectors")


@pytest.mark.parametrize("K", [256, 300, 1024])
def test_every_slot_counts(K, search):
    """One token whose class leads elsewhere than the others', at any place among a sample's slots, or at none: a column more there, and its strings."""
    V, n, places = K + 5, 3, [None] + [p for p in (0, 31, 32, 255, 256, 299, 511, 512, 767, 768, 1023) if p < K]
    kinds = torch.cat([torch.zeros(V // 2, dtype = torch.long), torch.ones(V - V // 2 - 1, dtype = torch.long), torch.tensor([2])])               # (small tokens, large ones, the last one)
    dfa = jc.DFA(V, kinds, torch.tensor([[1, 1, 2], [3, 4, 4], [4, 3, 4], [3, 3, 3], [4, 4, 4]]), 0, [3])                                        # (small ones after any, large ones after the last)
    chain, B, g = Chain([8] * n, [True] * n, K, ["prior"] * n, ["rank"] * n, seed = K), len(places), torch.Generator().manual_seed(K)
    ids = torch.stack([torch.stack([torch.randperm(V - 1, generator = g)[:K] for _ in range(n)]) for _ in range(B)])
    for b, at in enumerate(places):
        if at is not None:
            ids[b, 0, at] = V - 1
    given, x, missing = chain.tensors(B, 1), torch.zeros(B, n, dtype = torch.long), torch.ones(B, n, dtype = torch.bool)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **told(given, ids.to(DEV))) as d:
        total, want = truth(chain, given, dfa, ids.to(DEV), x.to(DEV), missing.to(DEV), missing.to(DEV), V)
        assert_marginals(d.marginal(x, missing), total, n)
        assert d._external.made.part()[0] == sum(([1, 1 if at is None else 2, 1, 1] for at in places), [])
        assert_conditionals(d.conditional(x, missing), want, total.repeat_interleave(n))
        y = d.sample(num_samples = 200)
        assert all(dfa.accepts(row) for rows in y.tolist() for row in rows)


@pytest.mark.parametrize("K, own", [(64, True), (64, False), (1024, True)])
def test_more_classes_than_the_slots_have(K, own):
    """Every token a class of its own, thousands of them: a list's are some here and there, in words of the device's far apart, and as many as it has slots."""
    V, n, B, g = 3500, 3, 2, torch.Generator().manual_seed(K)
    token = torch.arange(V)
    dfa = jc.DFA(V, token, torch.cat([token[None] // 6 ** torch.arange(5)[:, None] % 6, torch.full((1, V), 5)]), 0, [0, 2, 3])                      # (a token's digits say where it leads from every state: no two alike; from the last one none)
    chain, given = Chain([8] * n, [True] * n, K, ["prior"] * n, ["rank"] * n, seed = K), None
    ids, given = some_slots(chain, B if own else 1, V, 5), chain.tensors(B, 1)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **told(given, ids)) as d:
        for share in (1.0, 0.5, 0.0):
            x = d.sample(torch.zeros(B, n, dtype = torch.long), torch.ones(B, n, dtype = torch.bool)).cpu()
            assert all(dfa.accepts(row) for row in x.tolist())
            missing = torch.rand(B, n, generator = g) < share
            assert_marginals(d.marginal(x, missing), joint(chain, given, dfa, ids, x.to(DEV), missing.to(DEV), torch.arange(B, device = DEV)), n)
    assert int(dfa.token_class[ids[ids >= 0].cpu()].max()) > 2048


def rows_truth(chain, given, dfa, states, ids, x, missing, targets, V):
    """:func:`~.chain_test.truth`, row ``b``'s strings beginning at the state ``states[b]``."""
    one, total, rows = lambda t, b: t[b:b + 1] if t.size(0) > 1 else t, [], []
    for b, q in enumerate(states):
        its = {ns: tuple(one(t, b) for t in ts) for ns, ts in given.items()}
        p, some = truth(chain, its, dfa._from(int(q)), None if ids is None else one(ids, b), x[b:b + 1], missing[b:b + 1], targets[b:b + 1], V)
        total.append(p)
        rows.append(some)
    return torch.cat(total), torch.cat(rows)


def compare(d, chain, dfa, given, ids, x, missing, targets, V, states, g, **says):
    """The queries of the session ``d``, in any order, against the truth."""
    total, want = rows_truth(chain, given, dfa, states, ids, x, missing, targets, V)
    at = targets.nonzero()
    for kind in torch.randperm(4, generator = g).tolist():
        if kind == 0:
            assert_marginals(d.marginal(x, missing, **says), total, chain.n)
        elif kind == 1:
            rows, whole = d.conditional(x, missing, targets = targets, return_log_marginal = True, **says)
            assert_conditionals(rows, want, total[at[:, 0]])
            assert_marginals(whole, total[at[:, 0]], chain.n)
        elif kind == 2:
            some = torch.randint(-1, V + 2, (x.size(0), chain.n, 9), generator = g).to(DEV)              # (tokens of no slot, or none, among them)
            if ids is not None:                                                                         # (and more than the slots, most of these where they lie)
                its = ids.expand(x.size(0), -1, -1)
                some = torch.cat([its[..., :-1], some, its[..., -1:]], dim = 2)
            its = some[at[:, 0], at[:, 1]].long()
            inside = (its >= 0) & (its < V)
            assert_conditionals(d.conditional(x, missing, targets = targets, candidates = some, **says), torch.where(inside, want.gather(1, its.clamp(0, V - 1)), -INF), total[at[:, 0]])
        else:
            out = d.sample(x, missing, **says)
            alive = torch.isfinite(total)
            assert torch.equal(out[~missing], x[~missing]) and (out[~alive] == torch.where(missing, -1, x)[~alive]).all() and (out[alive] >= 0).all()
            for b in alive.nonzero()[:, 0].tolist():
                assert dfa._from(int(states[b])).accepts(out[b].tolist())
                if ids is not None:
                    assert all(out[b, t] in ids[b if ids.size(0) > 1 else 0, t] for t in range(chain.n))
        says = {}                                                                                       # (it knows from here on)


@pytest.mark.parametrize("seed", range(40))
def test_one_question_after_another(seed):
    """Chains of any sizes, tensors of all of the sums, of some or of none, a sample's own slots, all rows' or the tokens; texts before the variables, evidence and targets in any order, of tokens that no slot has too."""
    g, pick = torch.Generator().manual_seed(seed), picker(500 + seed)
    L, B, own = pick([1, 2, 3, 5]), 3, seed % 3
    reads = [True] * L
    if L > 1 and seed % 2:
        reads[pick(range(L - 1))] = False
    chain = Chain([pick([4, 8, 12, 32, 64]) for _ in range(L)], reads, pick([8, 20, 72]), [pick(KINDS) for _ in range(L)], [pick(KINDS[1:]) for _ in range(L)], seed = seed, tied = pick([True, False]))
    n, V = chain.n, chain.K + (6 if own else 0)
    dfa, ids = random_automaton(V, pick([2, 6, 20, 50]), pick([3, 9]), seed, dead = pick([0.1, 0.4])), None if own == 0 else some_slots(chain, B if own == 2 else 1, V, seed)
    given = chain.tensors(1 if seed % 4 == 3 else B, seed, which = (lambda k: k % 3 != 1) if seed % 5 == 4 else (lambda k: True))
    cc, live = jc.compile(dfa, chain.pc), dfa.live_states()
    with opened(cc, precision = "fp32", **told(given, ids)) as d:
        assert isinstance(d._external, chains.Session) or not given and ids is None
        states = [dfa.initial] * B
        for k in range(5):
            says = {}
            if k and pick([0, 1, 1]):                                                                   # (another text: a row's own, or one for all)
                texts = [torch.randint(0, V, (pick([0, 1, 3, 8]),), generator = g).tolist() for _ in range(B if pick([0, 1]) else 1)]
                states, says = [dfa.run(texts[b if len(texts) > 1 else 0]) for b in range(B)], dict(history = texts)
            x = torch.randint(0, V, (B, n), generator = g)
            for b in range(B):                                                                          # (most of it of strings that are accepted)
                q = states[b]
                for t in range(n):
                    has = range(V) if ids is None else [v for v in ids[b if ids.size(0) > 1 else 0, t].tolist() if v >= 0]
                    good = [v for v in has if live[dfa.step(q, v)]]
                    if not good or pick([0] * 9 + [1]):
                        break
                    x[b, t] = pick(good)
                    q = dfa.step(q, int(x[b, t]))
            missing = torch.rand(B, n, generator = g) >= pick([0.0, 0.3, 0.6, 0.9])
            compare(d, chain, dfa, given, ids, x.to(DEV), missing.to(DEV), (missing & (torch.rand(B, n, generator = g) < 0.7)).to(DEV), V, states, g, **says)
            if d._external is not None:
                assert 0 < d._external.made.columns <= 64


# -------------------------------------------------------------------------------------------------
# Automata that are moves alone, and those too large for tables of all of their states
# -------------------------------------------------------------------------------------------------

SCHEMAS = [{"type": "array", "items": {"type": "string", "maxLength": 300}, "maxItems": 4},             # (its moves: those of chains of copies)
           {"type": "object", "properties": {"a": {"type": "string", "maxLength": 45}, "b": {"enum": [0, 1, 23]}, "c": {"type": "string", "minLength": 3, "maxLength": 9}}, "required": ["a"], "additionalProperties": False}]


def candidates(dfa, texts, n, K, rng):
    """Slots int64 [texts, n, K] after ``texts``: tokens that strings of the automaton go on with, and others."""
    live, delta, classes, out = dfa.live_states(), dfa.delta, dfa.token_class, []
    for text in texts:
        its = [[] for _ in range(n)]
        for _ in range(12):
            q = dfa.run(text)
            for t in range(n):
                good = live[delta[q]][classes].nonzero()[:, 0].tolist()
                its[t].append(v := rng.choice(good))
                q = int(delta[q, classes[v]])
        out.append([(list(dict.fromkeys(some)) + rng.sample([v for v in range(dfa.vocab_size) if v not in some], K))[:K] for some in its])
    return torch.tensor(out).to(DEV)


def texts_of(dfa, rng, count, longest = 40):
    live, delta, classes, out = dfa.live_states(), dfa.delta, dfa.token_class, []
    for _ in range(count):
        q, text = dfa.initial, []
        for _ in range(rng.randrange(longest)):
            v = rng.choice(live[delta[q]][classes].nonzero()[:, 0].tolist())
            text.append(v)
            q = int(delta[q, classes[v]])
        out.append(text)
    return out


@pytest.mark.parametrize("schema", SCHEMAS, ids = ["array", "object"])
@pytest.mark.parametrize("large", [False, True], ids = ["with tables", "too large for them"])
def test_an_automaton_of_moves_alone(schema, large, monkeypatch):
    """A schema's, whose table is never written: the same part, and the same answers, bit for bit, as from the table; also where no tables of all of its states are made, and then without a circuit compiled for a state."""
    vocabulary, rng, n, K, B = vocabulary_of(random.Random(0), pieces = LONG_TOKENS), random.Random(1), 4, 12, 3
    chain, x = Chain([8] * n, [True] * n, K, ["prior"] * n, ["rank"] * n, seed = 1), torch.zeros(B, n, dtype = torch.long)
    monkeypatch.setattr(token_lift, "TABLE_TO_COME", 1 << 62)
    eager = jc.JSONSchema(schema, vocabulary).automaton()
    monkeypatch.setattr(token_lift, "TABLE_TO_COME", 0)
    monkeypatch.setattr(token_lift, "SPARSE_ENTRIES", 0)
    late = jc.JSONSchema(schema, vocabulary)
    assert isinstance(late.automaton()._table, token_lift.TableToCome) and torch.is_tensor(eager._table) and (late.automaton()._table.parts[3].u.size > 0) == (schema is SCHEMAS[0])
    ends = eager.live_states().nonzero()[:, 0].tolist()                                                 # (whatever may still be accepted)
    told_, given = jc.DFA(eager.vocab_size, eager.token_class, eager.delta, eager.initial, ends), [chain.tensors(B, k) for k in range(2)]
    moves = jc.DFA._of_classes(late.automaton().vocab_size, late.automaton()._token_class, late.automaton()._table, late.automaton().initial, told_._accept)
    texts = [texts_of(told_, rng, B) for _ in range(6)]
    ids = [candidates(told_, some, n, K, rng) for some in texts]
    if large:
        monkeypatch.setattr(layouts, "ANYWHERE", 0)
        monkeypatch.setattr(elsewhere, "circuit_at", None)
    monkeypatch.setattr(token_lift.TableToCome, "dense", None)
    said = []
    for dfa in (told_, moves):
        cc, out = jc.compile(dfa, chain.pc), []
        with opened(cc, precision = "fp32") as d:
            for k, (some, its) in enumerate(zip(texts, ids)):
                out.append(d.marginal(history = some, sum_external_params = given[k % 2], soft_evidence_cat_ids = its))
                assert torch.isfinite(out[-1]).all()
                part = d._external.made.part()
                assert 0 < d._external.made.columns <= 64
                random.seed(k)
                y = d.sample()
                out += [y, d.conditional(y, torch.arange(n) >= 2, targets = [2]), d.conditional(y, torch.arange(n) != 1), torch.tensor(part[0]), torch.tensor(part[1])]
                assert all(dfa._accept[dfa.run(text + row)] for text, row in zip(some, y.tolist()))
            assert d._after_text is None and (d._place.layout.anywhere is not large)
        said.append(out)
    assert all(torch.equal(a, b) for a, b in zip(*said))


def test_parts_too_large_after_a_text(monkeypatch):
    """Where the slots lead to more columns than a block of the device takes, and no tables have all of the automaton's states: by circuits compiled for the states, beside rows that the kernels answer in other calls."""
    chain, B, V, n = Chain([8] * 4, [True] * 4, 24, ["prior"] * 4, ["rank"] * 4, seed = 2), 2, 24, 4
    S, g = 300, torch.Generator().manual_seed(3)
    delta = torch.randint(0, S, (S + 9, V), generator = g)                                              # (states that lead to hundreds; eight more, to one another alone)
    delta[S:S + 8], delta[S + 8] = S + torch.randint(0, 8, (8, V), generator = g), S + 8
    delta[0, 0], delta[0, 1] = 1, S
    dfa, given = jc.DFA(V, torch.arange(V), delta, 0, [s for s in range(S + 8) if s % 3]), chain.tensors(B, 2)
    monkeypatch.setattr(layouts, "ANYWHERE", 0)
    asked, real = [], elsewhere.circuit_at
    monkeypatch.setattr(elsewhere, "circuit_at", lambda cc, state: asked.append(state) or real(cc, state))
    x, missing = torch.randint(0, V, (B, n), generator = g), torch.tensor([[False, True, True, True], [False, False, True, True]])
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = given) as d:
        for texts, few in (([[1], [1, 5]], True), ([[0], [0, 3]], False), ([[1, 2]], True), ([[]], False)):
            states = [dfa.run(texts[b % len(texts)]) for b in range(B)]
            total, want = rows_truth(chain, given, dfa, states, None, x.to(DEV), missing.to(DEV), missing.to(DEV), V)
            asked.clear()
            assert_marginals(d.marginal(x, missing, history = texts), total, n)
            assert_conditionals(d.conditional(x, missing), want, total[missing.nonzero()[:, 0].to(DEV)])
            assert (d._external.made.columns > 0) == few and bool(asked) == (not few and bool(texts[0]))


@pytest.mark.parametrize("what", ["states on the way", "columns", "look-ups"])
def test_parts_too_large(what, monkeypatch):
    """... with tables of all of the automaton: the kernels for these answer what decoding asks, the sweeps the rest. More than 254 states of a boundary on the way, though they are few in the end; more than 64 in the end; or too much to look at."""
    B, n = 2, 6 if what == "look-ups" else 4
    if what == "states on the way":                                                                     # (300 states after two tokens, all of them alike)
        K, V, S = 40, 40, 300
        delta = (torch.arange(S)[:, None] * 40 + torch.arange(V)[None]) % S
        dfa = jc.DFA(V, torch.arange(V), delta, 0, list(range(S)))
    elif what == "columns":
        K, V = 20, 20
        dfa = random_automaton(V, 150, V, 3, dead = 0.05)
    else:                                                                                               # (tokens that are a class each, from 60 states)
        K, V = 320, 400
        dfa = jc.DFA(V, torch.arange(V), torch.randint(0, 60, (60, V), generator = torch.Generator().manual_seed(3)), 0, list(range(0, 60, 2)))
    chain = Chain([8] * n, [True] * n, K, ["prior"] * n, ["terms"] * n, seed = 5)
    ids, given = None if K == V else some_slots(chain, B, V, 5, none = 0.0), chain.tensors(B, 5)
    passes, real = [], chains.Session.general
    monkeypatch.setattr(chains.Session, "general", lambda session: passes.append(1) or real(session))
    g = torch.Generator().manual_seed(1)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **told(given, ids)) as d:
        x = d.sample()
        assert d._external.made.columns == -1 and all(dfa.accepts(row) for row in x.tolist())
        for missing in (torch.arange(n) >= torch.tensor([[1], [2]]), torch.tensor([[True, False, True, False, True, True], [True, True, False, True, True, True]])[:, :n]):
            targets = missing if missing[0, 0] else missing & (missing.cumsum(1) == 1)
            total, want = truth(chain, given, dfa, ids, x, missing.to(DEV), targets.to(DEV), V)
            assert_marginals(d.marginal(x, missing), total, n)
            assert_conditionals(d.conditional(x, missing, targets = targets), want, total[targets.nonzero()[:, 0].to(DEV)])
    assert not passes


def test_rows_without_a_string():
    """Beside others, where a text ends in a state that nothing is accepted from, or the slots have no token that goes on: probability 0, no token likelier than another, nothing drawn."""
    chain, B, V, n = Chain([8, 4, 8], [True] * 3, 12, ["rank"] * 3, ["prior"] * 3, seed = 4), 4, 20, 3
    dfa = jc.DFA(V, (torch.arange(V) >= 10).long(), torch.tensor([[0, 1], [2, 1], [2, 2]]), 0, [0, 1])  # (small tokens, then large ones)
    given, ids, missing = chain.tensors(B, 4), some_slots(chain, B, V, 4, none = 0.0), torch.ones(B, n, dtype = torch.bool)
    ids[1, 1] = torch.arange(12)                                                                        # (row 1: after a large token, only small ones but two)
    ids[2, 2, :] = torch.cat([torch.arange(10), torch.tensor([-1, -1])])                                # (row 2: none but small ones at the end)
    texts = [[3], [12], [12], [12, 3]]
    x = torch.zeros(B, n, dtype = torch.long, device = DEV)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = given, soft_evidence_cat_ids = ids) as d:
        states = [dfa.run(t) for t in texts]
        total, want = rows_truth(chain, given, dfa, states, ids, x, missing.to(DEV), missing.to(DEV), V)
        assert torch.isfinite(total).tolist() == [True, True, False, False]
        assert_marginals(d.marginal(history = texts), total, n)
        y = d.sample(num_samples = 50)
        assert (y[:2] >= 0).all() and (y[2:] == -1).all() and all(dfa.accepts(texts[b] + row) for b in range(2) for row in y[b].tolist())
        assert_conditionals(d.conditional(x, missing), want, total.repeat_interleave(n))
        assert torch.isneginf(d.marginal(history = [[12, 3]])).all() and (d.sample() == -1).all()       # (of all rows)
        assert torch.isfinite(d.marginal(history = [[]])[:2]).all()


def test_what_is_made_once(monkeypatch):
    """A session's part is found, told and weighed once a text: not again for other evidence; and strings are drawn by what a marginal left."""
    chain, B, V, n = Chain([16] * 5, [True] * 5, 20, ["prior"] * 5, ["terms"] * 5, seed = 6), 3, 30, 5
    dfa, ids, given = random_automaton(V, 12, 6, 1, dead = 0.2), some_slots(chain, B, V, 6), chain.tensors(B, 6)
    cc = jc.compile(dfa, chain.pc)
    with opened(cc, precision = "fp32", sum_external_params = given, soft_evidence_cat_ids = ids) as d:      # two texts that strings follow, in every row
        some = {dfa.run([v, w]): [v, w] for v in range(V) for w in range(V)}
        one, other = [text for text in some.values() if torch.isfinite(d.marginal(history = [text])).all()][:2]
    with opened(cc, precision = "fp32") as d:
        def launches(ask):
            with torch.profiler.profile(activities = [torch.profiler.ProfilerActivity.CUDA]) as p:
                ask()
                torch.cuda.synchronize()
            names = [e.name for e in p.events()]
            return tuple(sum(any(k in name for k in kinds) for name in names) for kinds in (["ch_order", "ch_begin"], ["ch_weights", "ch_begin"], ["ch_masses"], ["ch_suffix", "ch_up"]))
        d.marginal(history = [other], sum_external_params = given, soft_evidence_cat_ids = ids)
        launches(d.marginal)                                                                            # (the profiler's own first ones)
        assert launches(lambda: d.marginal(history = [one], soft_evidence_cat_ids = ids.clone())) == (1, 1, 1, 1)
        assert launches(lambda: d.sample()) == (0, 0, 0, 1)                                             # (a string a row is drawn as they are summed up: each time)
        assert launches(lambda: (d.marginal(), d.conditional(torch.zeros(B, n, dtype = torch.long), torch.arange(n) > 1, targets = [2]))) == (0, 0, 0, 0)
        assert launches(lambda: d.sample(num_samples = 9)) == (0, 0, 0, 1)                              # (several by what the sums leave: once)
        assert launches(lambda: (d.sample(num_samples = 9), d.marginal())) == (0, 0, 0, 0)
        assert launches(lambda: d.marginal(history = [list(one)])) == (0, 0, 0, 0)
        assert launches(lambda: d.sample(history = [other])) == (0, 0, 1, 1)


@pytest.mark.parametrize("seed", range(24))
def test_along_a_string(seed):
    """Decoding: every question's walk goes on from where the last one's ended, if its rows' first tokens do -- each row's own, of weights that are its own; else any row's --, and gives the bits that a session of its own gives. Rows on
    different positions, some tokens at a time, other tokens instead, rows in another order, another text."""
    g, pick = torch.Generator().manual_seed(seed), picker(900 + seed)
    n, B, own, wide = pick([4, 7]), pick([1, 3, 5]), seed % 3, seed % 4 == 3
    reads = [True] * n
    if seed % 2:
        reads.insert(pick(range(n - 1)), False)
    L = len(reads)
    chain = Chain([pick([4, 16, 64]) for _ in range(L)], reads, 20, [pick(KINDS) for _ in range(L)], [pick(KINDS[1:]) for _ in range(L)], seed = seed)
    V = chain.K + (6 if own else 0)
    dfa = random_automaton(V, 150, V, seed, dead = 0.05) if wide else random_automaton(V, 9, 5, seed, dead = 0.15)
    ids, given, one = None if own == 0 else some_slots(chain, B if own == 2 else 1, V, seed, none = 0.0), chain.tensors(B if own == 2 else 1, seed), torch.arange(n)
    cc, went, text = jc.compile(dfa, chain.pc), 0, []
    with opened(cc, precision = "fp32", **told(given, ids)) as d, opened(jc.compile(dfa, chain.pc), precision = "fp32", **told(given, ids)) as fresh:
        x, at = torch.randint(0, V, (B, n), generator = g), torch.zeros(B, dtype = torch.long)
        for step in range(3 * n):
            for b in range(B):                                                                          # (tokens that go on somewhere, as a rule)
                q, live = dfa.run(text + x[b, :at[b]].tolist()), dfa.live_states()
                has = range(V) if ids is None else [v for v in ids[b if ids.size(0) > 1 else 0, min(int(at[b]), n - 1)].tolist() if v >= 0]
                good = [v for v in has if live[dfa.step(q, v)]]
                if at[b] < n and good:
                    x[b, at[b]] = pick(good)
            missing = one >= at[:, None]
            targets, says = one == at[:, None], dict(history = [text]) if text else {}
            ask = (lambda d: d.conditional(x, missing, targets = targets, return_log_marginal = True, **says)) if targets.any() else (lambda d: (d.marginal(x, missing, **says),))
            got = ask(d)
            went += d._external.made.start >= 0
            fresh._external.made.forget()
            for a, b in zip(got, ask(fresh)):
                assert torch.equal(a, b)
            assert fresh._external.made.start == -1
            if step % 3 == 0:
                fresh._external.made.forget()
                assert torch.equal(d.marginal(x, missing), fresh.marginal(x, missing))
                fresh._external.made.forget()
                assert torch.equal(d.conditional(x, missing, targets = missing), fresh.conditional(x, missing, targets = missing)) or wide or not missing.any()
            what = pick(["on"] * 6 + ["apart", "back", "other", "order", "text"])
            if what == "on":
                at = at + pick([1, 1, 1, 2])
            elif what == "apart":
                at = at + torch.randint(0, 2, (B,), generator = g)
            elif what == "back":
                at = torch.zeros(B, dtype = torch.long) + pick(range(n))
            elif what == "other":
                x = torch.where(torch.rand(B, n, generator = g) < 0.3, torch.randint(0, V, (B, n), generator = g), x)
            elif what == "order":                                                                       # (what a row goes on from under weights of its own is never another's)
                x, at = x[(rows := torch.randint(0, B, (B,), generator = g))], at[rows]
            elif what == "text" and not wide:
                text = torch.randint(0, V, (pick([1, 3]),), generator = g).tolist()
                at = torch.zeros(B, dtype = torch.long)
            at = at.clamp(max = n) if int(at.min()) < n else torch.zeros(B, dtype = torch.long)
        level, y = [l for l, read in enumerate(reads) if read], d.sample(x, torch.ones(n, dtype = torch.bool)).cpu()
        for t in range(n if (y >= 0).all() else 0):                                                     # (one token after another: always from the one before)
            d.conditional(y, one >= t, targets = [t])
            assert d._external is None or d._external.made.start == (level[t - 1] if t > 1 else -1)
    assert went


@pytest.mark.parametrize("pair", [(1, 0), (6, 11), (10, 11)])
def test_input_nodes_that_change(pair):
    """The kernels read a token's weight where its input node, certain of it, is: looked at with a session's first inputs, and again after a ``reset``, which reads the parameters anew; nodes of other tokens are the other ways'."""
    chain, B, V, n = Chain([8] * 3, [True] * 3, 12, ["prior"] * 3, ["rank"] * 3, seed = 2), 2, 12, 3
    dfa, x, missing = random_automaton(V, 5, 4, 3, dead = 0.1), torch.zeros(B, n, dtype = torch.long), torch.ones(B, n, dtype = torch.bool)
    cc, given, other = jc.compile(dfa, chain.pc), chain.tensors(B, 1), chain.tensors(B, 2)
    leaves, slots_ = cc.backend.chain.leaves.params, torch.arange(V).expand(B, n, V).clone()
    again = lambda: {ns: tuple(t.clone() for t in ts) for ns, ts in given.items()}                      # (the same values, which a session has not seen)
    want = lambda ids: truth(chain, given, dfa, ids.to(DEV), x.to(DEV), missing.to(DEV), missing.to(DEV), V)
    with opened(cc, precision = "fp32", sum_external_params = given) as d:
        first = d.conditional(x, missing)
        total, right = want(slots_)
        assert_conditionals(first, right, total.repeat_interleave(n))
        d.conditional(x, missing, sum_external_params = other)
        assert isinstance(d._external, chains.Session)
        swap = torch.arange(V)
        swap[list(pair)] = swap[list(pair[::-1])]
        with torch.no_grad():
            leaves.copy_(leaves.view(V, V)[swap].reshape(leaves.shape))
        try:
            d.reset()
            swapped = d.conditional(x, missing, sum_external_params = again())
            assert not isinstance(d._external, chains.Session)
            total, right = want(slots_[..., swap])
            assert_conditionals(swapped, right, total.repeat_interleave(n))
            assert not torch.allclose(swapped.exp(), first.exp(), atol = 1e-4)
        finally:
            with torch.no_grad():
                leaves.copy_(leaves.view(V, V)[swap].reshape(leaves.shape))
        d.reset()
        assert torch.equal(d.conditional(x, missing, sum_external_params = again()), first) and isinstance(d._external, chains.Session)


def test_what_may_not_be_asked_for():
    """A position that is given, by a session that has just answered: refused as by one that has not, and the next question answered."""
    chain, V, n, one = Chain([8] * 4, [True] * 4, 12, ["prior"] * 4, ["rank"] * 4, seed = 5), 12, 4, torch.arange(4)
    dfa, given, x = random_automaton(V, 9, 5, 1, dead = 0.1), chain.tensors(2, 5), torch.zeros(2, n, dtype = torch.long)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = given) as d:
        x = d.sample().cpu()
        assert (x >= 0).all()
        want = d.conditional(x, one >= 2, targets = [2])
        for targets in ([1], [1, 2], torch.tensor([[False, True, False, False], [False, False, True, False]])):
            with pytest.raises(ValueError, match = "missing"):
                d.conditional(x, one >= 2, targets = targets)
        assert torch.equal(d.conditional(x, one >= 2, targets = [2]), want)


def test_a_walk_that_ends_somewhere_else():
    """Where a row's tokens lead to no string from one state, the walk has left nothing: after another text, from whose end they do, it begins at the root; and so for a row whose tokens another row had, from another state."""
    chain, V, n = Chain([8] * 4, [True] * 4, 8, ["prior"] * 4, ["rank"] * 4, seed = 3), 8, 4
    dfa = jc.DFA(V, torch.arange(V) // 4, torch.tensor([[0, 2], [0, 1], [2, 2]]), 1, [0, 1])             # (state 1: anything, 0: small tokens alone)
    x, missing = torch.tensor([[7, 1, 0, 0]]), torch.arange(4)[None] >= 2
    given, y = chain.tensors(1, 3), x.expand(2, -1).contiguous()
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = given) as d:
        for texts, states, x1 in (([[1]], [0], x), ([[]], [1], x), ([[1], []], [0, 1], y), ([[], [1]], [1, 0], y)):
            miss = missing.expand(len(x1), -1)
            total, want = rows_truth(chain, given, dfa, states, None, x1.to(DEV), miss.to(DEV), miss.to(DEV), V)
            assert torch.isfinite(total).tolist() == [q == 1 for q in states]
            for _ in range(2):
                assert_marginals(d.marginal(x1, miss, history = texts), total, n)
                assert_conditionals(d.conditional(x1, miss), want, total.repeat_interleave(2))

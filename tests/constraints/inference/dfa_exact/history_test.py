"""
What a decoder's calls tell it holds from there on: the evidence, the circuit's per-sample inputs, and ``history``, the text that the constraint has read when it comes to the circuit's variables.

Sessions told all of this in pieces, some of it at a call, in any order, against the probability of every string of the circuit's variables, summed here in float64; then which forms these come in, what
starts the session over, what a refused call leaves, and what is not made again.
"""
import itertools
import random

import numpy as np
import pytest
import torch

import pyjuice.constraints as jc
import pyjuice.nodes.distributions as dists
from pyjuice.constraints.decoder import EXTERNAL_INPUTS, _Texts
from pyjuice.constraints.inference.dfa_exact.backend import DFAExactBackend
from pyjuice.constraints.inference.dfa_exact.kernels.c import get_chain_module
from pyjuice.constraints.inference.dfa_exact.queries import chain as chains, prefix

from .blockscale_test import CHILD_GATES, NODE_GATES, make_gates
from .chain_test import Chain, random_automaton, some_slots, truth
from .lowrank_test import FORMS, make_tensors
from .sample_test import as_likely_as, frequencies

V, DEV, INF = 3, torch.device("cuda:0"), float("inf")


@pytest.fixture(params = ["kernels", "a circuit a state"])
def way(request, monkeypatch):
    """Who answers after a text: the kernels that are told where a row begins, where the circuit has some, or everywhere a circuit compiled for the state."""
    if request.param == "a circuit a state":
        monkeypatch.setattr(DFAExactBackend, "anywhere", None)
    return request.param


#: circuits, and what their samples have of their own; "many columns": by the kernels for these, whatever their number (of slots "reached": F of the columns alone that they lead to)
WHAT = ["hmm", "hand", "pd", "hmm, gates", "hand, gates", "hmm, low rank", "hand, low rank", "hmm, soft evidence", "hmm, named tokens", "hmm, soft evidence, gates", "slots", "slots, many columns",
        "slots, many columns, reached", "hmm, many columns", "hmm, gates, many columns", "hmm, soft evidence, many columns"]


@pytest.fixture(autouse = True)
def _kernels_of_the_kind(request, monkeypatch):
    """The sizes that say which kernels answer, as a test's ``what`` has them."""
    what = getattr(request.node, "callspec", None)
    what = "" if what is None else what.params.get("what", "")
    if "many columns" in what and what.startswith("slots"):
        monkeypatch.setattr(chains, "COLUMNS", 0)
    if "many columns" in what and not what.startswith("slots"):
        for name, value in (("NARROW", 0), ("LIGHT", 1 << 20), ("ALONE", 0)):
            monkeypatch.setattr(prefix, name, value)
    few = get_chain_module().few if "reached" in what else None
    was = None if few is None else few(-1, 0)
    yield
    if few is not None:
        few(*was)


#: ... whose questions after a text are all the kernels' (of the slots under many columns those that decoding asks; of the others none)
BY_KERNELS = [what for what in WHAT if what.startswith("hmm") or what == "slots"]


def automaton(seed = 0, S = 7):
    """Strings that some texts may begin and others may not, some states dead ends."""
    return random_automaton(V, S, V, 100 + seed, dead = 0.12)


class Circuit:
    """A circuit of small ``what``, per-sample inputs for it, and the probabilities of all its strings under them."""

    def __init__(self, what, seed, build_pc):
        kind, *more = what.split(", ")
        self.what, self.more, options = what, more, {}
        if kind == "slots":
            many = "many columns" in more
            self.V, self.dfa = 12, random_automaton(12, 90 if many else 9, 10 if many else 6, 300 + seed, dead = 0.05 if many else 0.15)
            self.chain = Chain([8, 8, 8, 8], [True] * 4, 8, ["rank"] * 4, ["rank"] * 4, seed = seed)
            self.pc, self.n = self.chain.pc, 4
        else:
            self.n, self.V, self.dfa, self.chain = 6 if kind != "hand" else 5, V, automaton(seed), None
            if "gates" in more:
                options["gates"] = dict(child_gate = CHILD_GATES["fine"], node_gate = NODE_GATES["block"])
            if "low rank" in more:
                options["gates"] = dict(make = FORMS[next(iter(FORMS))])
            if "soft evidence" in more or "named tokens" in more:
                options["input_dist"] = dists.SoftEvidenceCategorical
            self.pc = build_pc(kind, self.n, V, seed = seed, perturbation = 3.0, precision = "fp32", **options)
            self.x = torch.tensor(list(itertools.product(range(V), repeat = self.n)))
        self.cc = jc.compile(self.dfa, self.pc)

    def inputs(self, B, seed):
        g, out = torch.Generator().manual_seed(seed), {}
        if self.chain is not None:
            return dict(sum_external_params = self.chain.tensors(B, seed), soft_evidence_cat_ids = some_slots(self.chain, B, self.V, seed))
        if "gates" in self.more:
            out["sum_external_params"] = {ns: (torch.randn(t.shape, generator = g) * 1.5).to(DEV) for ns, t in make_gates(self.pc, B).items()}
        if "low rank" in self.more:
            out["sum_external_params"] = {ns: tuple((torch.randn(t.shape, generator = g) * 1.5).to(DEV) for t in ts) for ns, ts in make_tensors(self.pc, B).items()}
        if "soft evidence" in self.more:
            out["categorical_evidence_logp"] = (torch.randn(B, self.n, V, generator = g) * 1.5).to(DEV)
        if "named tokens" in self.more:
            out["categorical_evidence_logp"] = (torch.randn(B, self.n, 2, generator = g) * 1.5).to(DEV)
            out["soft_evidence_cat_ids"] = torch.stack([torch.stack([torch.randperm(V, generator = g)[:2] for _ in range(self.n)]) for _ in range(B)]).to(DEV)
        return out

    def weights(self, inputs, b):
        """The probability of every string [V^n], float64, under row ``b`` of the inputs."""
        rows = self.x.size(0)
        row = lambda t: t[b if t.size(0) > 1 else 0][None].expand(rows, *t.shape[1:]).contiguous()
        of = {k: {ns: tuple(row(t) for t in v) if isinstance(v, tuple) else row(v) for ns, v in given.items()} if isinstance(given, dict) else row(given) for k, given in inputs.items()}
        with torch.no_grad():
            return self.pc(self.x.to(DEV), **of).view(-1).double().cpu().exp()

    def truth(self, x, missing, states, inputs):
        """``(log p(evidence, the constraint after the text) [B], the logs of every missing variable's tokens {(b, t): [V]})``."""
        total, cond, logs = [], {}, lambda p: torch.where(p > 0, p, 1.0).log().masked_fill(p <= 0, -INF)
        for b, state in enumerate(states):
            after = self.dfa._from(int(state))
            if self.chain is not None:
                one = lambda t: t[b:b + 1] if t.size(0) > 1 else t
                given, ids = {ns: tuple(one(t) for t in ts) for ns, ts in inputs["sum_external_params"].items()}, one(inputs["soft_evidence_cat_ids"])
                p, rows = truth(self.chain, given, after, ids, x[b:b + 1].to(DEV), missing[b:b + 1].to(DEV), missing[b:b + 1].to(DEV), self.V)
                total.append(float(p))
                cond.update({(b, t): torch.where(rows[k].isnan(), -INF, rows[k]).cpu() for k, t in enumerate(missing[b].nonzero()[:, 0].tolist())})
                continue
            p = self.weights(inputs, b) * torch.tensor([after.accepts(s) for s in self.x.tolist()]) * ((self.x == x[b]) | missing[b]).all(1)
            total.append(float(logs(p.sum())))
            for t in missing[b].nonzero()[:, 0].tolist():
                by = torch.zeros(self.V, dtype = torch.double).index_add_(0, self.x[:, t], p)
                cond[b, t] = logs(by / by.sum()) if by.sum() > 0 else torch.full((self.V,), -INF, dtype = torch.double)
        return torch.tensor(total, dtype = torch.double), cond

    def text(self, rng, longest = 7, before = ()):
        """A text that goes on from ``before``: along moves that lead somewhere as a rule, so that some string may follow."""
        out, q, live = list(before), self.dfa.run(list(before)), self.dfa.live_states()
        for _ in range(rng.randrange(longest)):
            some = [v for v in range(self.V) if live[self.dfa.step(q, v)]] if rng.random() < 0.95 else []
            v = rng.choice(some or list(range(self.V)))
            out.append(v)
            q = self.dfa.step(q, v)
        return out


def close(got, want, tol = 3e-5):
    got, want = got.double().cpu(), want.double().cpu()
    assert got.shape == want.shape and torch.equal(torch.isneginf(got), torch.isneginf(want)), (got, want)
    some = torch.isfinite(want)
    assert ((got - want)[some].abs() <= tol * (1 + want[some].abs())).all(), float((got - want)[some].abs().max())


def compare(circuit, got, kind, x, missing, targets, states, inputs, candidates = None):
    total, cond = circuit.truth(x, missing, states, inputs)
    if kind == "marginal":
        return close(got.view(-1), total)
    rows, whole = got
    asked = (missing if targets is None else targets).nonzero().tolist()
    want = [cond[b, t] if candidates is None else cond[b, t][candidates[b].cpu()] for b, t in asked]
    close(rows, torch.stack(want) if want else torch.zeros(0, rows.size(1)))
    close(whole, total[[b for b, _ in asked]])


@pytest.mark.parametrize("own", [True, False], ids = ["own", "shared"])
@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("what", WHAT)
def test_told_in_pieces(what, seed, own, way, build_pc):
    """Queries of any kind, each telling the session some of what it does not know, or what has changed: what it was told before holds."""
    circuit, rng, R = Circuit(what, seed, build_pc), random.Random(f"{what} {seed} {own}"), 3
    n, g = circuit.n, torch.Generator().manual_seed(seed)
    draw = lambda: circuit.inputs(R if own else 1, rng.randrange(1 << 30))
    inputs, texts, evidence, possible = {}, None, None, 0
    with circuit.cc.decoder(precision = "fp32") as d:
        for step in range(18):
            say, words = [], {}
            # the per-sample inputs: all at the first call, later some again
            if circuit.inputs(1, 0) and (step == 0 or rng.random() < 0.3):
                given = draw()
                if step and rng.random() < 0.5:
                    given = {k: v for k, v in given.items() if k == "sum_external_params"} or given
                    if "sum_external_params" in given and rng.random() < 0.7:                                           # (of the sums' tensors some)
                        sums = given["sum_external_params"]
                        given["sum_external_params"] = {ns: sums[ns] for ns in rng.sample(list(sums), max(1, len(sums) // 2))}
                words.update(given)
                for k, v in given.items():
                    inputs[k] = {**inputs.get(k, {}), **v} if isinstance(v, dict) else v
            # the text before: another, or the one there was and more
            if rng.random() < (0.5 if step else 0.6):
                many = rng.choice([1, R])
                texts = [circuit.text(rng, before = texts[i] if texts and len(texts) == many and rng.random() < 0.6 else ()) for i in range(many)]
                words["history"] = texts if rng.random() < 0.7 else torch.tensor([t + [-1] * (40 - len(t)) if len(t) <= 40 else t[:40] for t in texts])
                texts, evidence = [t[:40] for t in texts] if torch.is_tensor(words["history"]) else texts, None
            if rng.random() < 0.55:
                x = torch.randint(circuit.V, (R, n), generator = g)
                evidence = x, torch.rand(R, n, generator = g) < rng.choice([0.4, 0.7, 0.9])
                say = [evidence[0].clone(), evidence[1].clone()]
            samples = max((t.size(0) for v in inputs.values() for e in (v.values() if isinstance(v, dict) else [v]) for t in (e if isinstance(e, tuple) else (e,))), default = 1)
            B = R if evidence is not None else max(samples, len(texts or [0]))
            x, missing = evidence if evidence is not None else (torch.zeros(B, n, dtype = torch.long), torch.ones(B, n, dtype = torch.bool))
            states = np.broadcast_to([circuit.dfa.run(t) for t in texts or [[]]], B)
            total, _ = circuit.truth(x, missing, states, inputs)
            possible += int(torch.isfinite(total).sum())
            if rng.random() < 0.4:
                compare(circuit, d.marginal(*say, **words), "marginal", x, missing, None, states, inputs)
            else:
                targets = None if rng.random() < 0.3 else missing & (torch.rand(B, n, generator = g) < 0.5)
                candidates = torch.stack([torch.randperm(circuit.V, generator = g)[:2] for _ in range(B)]) if rng.random() < 0.3 else None
                more = {} if candidates is None else dict(candidates = candidates.to(DEV))
                got = d.conditional(*say, targets = targets, return_log_marginal = True, **more, **words)
                compare(circuit, got, "conditional", x, missing, targets, states, inputs, candidates)
            for t in say:                                               # (what the caller does with its tensors is none of the session's business)
                t.fill_(1)
        if way == "kernels" and what in BY_KERNELS:
            assert d._place.layout.anywhere and d._after_text is None
            assert "many columns" not in what or d._place.prefixes._wide is not None or d._place.prefixes._gated[1] == "wide"
    assert possible > 15, possible


@pytest.mark.parametrize("what", ["hmm", "hand", "hmm, gates", "hmm, soft evidence", "slots", "slots, many columns", "slots, many columns, reached", "hmm, many columns"])
def test_strings_after_a_text(what, way, build_pc):
    """Strings drawn after texts, given evidence told before, as likely as all strings are; and what rows a draw has."""
    circuit, rng, R, S = Circuit(what, 1, build_pc), random.Random(what), 3, 3000
    n, W = circuit.n, circuit.V
    inputs, x = circuit.inputs(R, 5), torch.tensor(list(itertools.product(range(W), repeat = n)))
    code = W ** torch.arange(n)
    while True:                                                         # (texts that strings may follow, from states apart)
        texts = [circuit.text(rng, 9) for _ in range(R)]
        states = [circuit.dfa.run(t) for t in texts]
        blank = torch.zeros(R, n, dtype = torch.long), torch.ones(R, n, dtype = torch.bool)
        if len(set(states)) == R and torch.isfinite(circuit.truth(*blank, states, inputs)[0]).all():
            break

    def likely(out, given, missing):
        """Every row's strings ``out`` [R, S, n] against p(string | the row)."""
        for b in range(R):
            if circuit.chain is None:
                p = circuit.weights(inputs, b) * torch.tensor([circuit.dfa._from(states[b]).accepts(s) for s in x.tolist()]) * ((x == given[b]) | missing[b]).all(1)
            else:
                one = {ns: tuple(t[b:b + 1] for t in ts) for ns, ts in inputs["sum_external_params"].items()}
                slots, after = inputs["soft_evidence_cat_ids"][b].cpu(), circuit.dfa._from(states[b])                  # (of the others p is 0, and none is to be drawn)
                some = x[((x == given[b]) | missing[b]).all(1) & torch.stack([torch.isin(x[:, t], slots[t]) for t in range(n)]).all(0)]
                some = some[[after.accepts(y) for y in some.tolist()]]
                logs = torch.cat([truth(circuit.chain, one, circuit.dfa._from(states[b]), inputs["soft_evidence_cat_ids"][b:b + 1], y.to(DEV), torch.zeros_like(y, dtype = torch.bool).to(DEV),
                                        torch.zeros_like(y, dtype = torch.bool).to(DEV), W)[0].cpu() for y in some.split(256)])
                p = torch.zeros(len(x), dtype = torch.double)
                p[(some * W ** torch.arange(n - 1, -1, -1)).sum(1)] = logs.exp()
            by = torch.zeros(W ** n, dtype = torch.double).index_add_(0, (x * code).sum(1), p)
            as_likely_as(frequencies(out[b], n, W), by)
    with circuit.cc.decoder() as d:
        d.marginal(history = texts, **inputs)
        out = d.sample(num_samples = S)
        assert out.shape == (R, S, n) and d.sample().shape == (R, n)
        likely(out, *blank)
        given, missing = out[:, 0].cpu(), torch.ones(R, n, dtype = torch.bool)
        missing[:, 1] = missing[0, n - 1] = False
        d.marginal(given, missing)
        likely(d.sample(num_samples = S), given, missing)               # (given what the last call observed)
        some = d.sample(targets = [0, 2], num_samples = 5)
        assert some.shape == (R, 5, n) and (some[:, :, 3:n - 1] == -1).all() and (some[:, :, 1] == given[:, 1, None].to(DEV)).all()
        likely(d.sample(history = texts, num_samples = S), *blank)       # (the block begins anew)


def test_a_text_block_by_block(way, build_pc):
    """One session for a text that goes on, a block of the circuit's variables at a time: every block keeps the constraint satisfiable, and all of them satisfy it."""
    pc, n = build_pc("hmm", 6, V), 6
    dfa = jc.DFA.contains([[0, 1, 2, 1], [2, 2, 0]], V)
    going = jc.DFA(V, dfa.token_class, dfa.delta, dfa.initial, dfa.live_states())                                       # (a block's end is not the text's)
    on, last = jc.compile(going, pc), jc.compile(dfa, pc)
    random.seed(1)
    texts = [[] for _ in range(8)]
    with on.decoder() as d:
        for block in range(3):
            d.marginal(history = texts)
            new = d.sample()
            assert new.shape == (8, n)
            texts = [t + row for t, row in zip(texts, new.tolist())]
            assert all(bool(dfa.live_states()[dfa.run(t)]) for t in texts)
    out = last.decoder()
    with out as d:
        texts = [t + row for t, row in zip(texts, d.sample(history = texts).tolist())]
    assert all(dfa.accepts(t) for t in texts) and len({tuple(t) for t in texts}) > 1


# -------------------------------------------------------------------------------------------------
# What it is told, and what it keeps
# -------------------------------------------------------------------------------------------------

@pytest.fixture
def small(build_pc):
    return Circuit("hmm, gates", 0, build_pc)


def test_forms_of_a_text(small):
    """Lists, tensors, arrays; padded anywhere with ``mask_id``; one for all rows."""
    cc, n = small.cc, small.n
    texts = [[0, 1, 1], [], [2, 0, 1, 0, 2]]
    x, missing = torch.randint(V, (3, n), generator = torch.Generator().manual_seed(0)), torch.arange(n) >= 2
    left = torch.tensor([[-1] * (6 - len(t)) + t for t in texts])
    between = torch.tensor([[-1, 0, -1, 1, 1, -1, -1], [-1] * 7, [2, 0, -1, 1, 0, -1, 2]])
    with cc.decoder() as d:
        want = d.marginal(x, missing, history = texts)
        for form in (left, left.to(DEV), left.numpy(), left.int(), between, [torch.tensor(t, dtype = torch.long) for t in texts], [np.array(t, dtype = np.int64) for t in texts], tuple(tuple(t) for t in texts)):
            assert torch.equal(d.marginal(x, missing, history = form), want)
        assert torch.equal(d.marginal(x, missing, history = torch.where(left < 0, 77, left), mask_id = 77), want)
        assert torch.equal(d.marginal(x, missing, history = [texts[2]]), d.marginal(x, missing, history = [texts[2]] * 3))
        nothing = d.marginal(x, missing, history = [[]])
    with cc.decoder() as d:
        assert torch.allclose(d.marginal(x, missing), nothing, rtol = 1e-5, atol = 1e-5)
        for bad, why in (([0, 1], "one text alone"), (torch.tensor([0, 1]), r"\[batch, L\]"), (torch.zeros(1, 3), r"\[batch, L\]"), ([], "no rows"), ([[0, V]], "outside the vocabulary"),
                         ([[0], [1]], "`history` has 2 rows, the evidence 3")):
            with pytest.raises(ValueError, match = why):
                d.marginal(x, missing, history = bad)


@pytest.mark.parametrize("form", ["lists", "tuples", "arrays", "padded"])
def test_a_text_read_on(form):
    """Texts that go on from the last ones, or are others, of any form and of another than the last ones': the states after them, whatever was read before; and only what is new is read."""
    dfa, rng, was = automaton(3), random.Random(form), None
    read, whole = 0, 0
    for _ in range(400):
        rows = [[rng.randrange(V) for _ in range(rng.randrange(6))] for _ in range(4)]
        if was is not None and rng.random() < 0.9:
            rows = [before[:rng.choice([len(before)] * 9 + [max(len(before) - 1, 0)])] + row for before, row in zip(was[1], rows)]
        mask_id = rng.choice([-1] * 9 + [1])                            # (1: a token elsewhere, none here)
        kind = form if rng.random() < 0.9 else rng.choice(["lists", "tuples", "arrays", "padded"])
        told = rows if kind == "lists" else [tuple(row) for row in rows] if kind == "tuples" else [np.array(row, dtype = np.int32) for row in rows]
        if kind == "padded":
            told = torch.nn.utils.rnn.pad_sequence([torch.tensor(row, dtype = torch.long) for row in rows], batch_first = True, padding_value = mask_id)
        before = None if was is None else was[0]
        now = None if kind != "lists" else _Texts.of_lists(told, mask_id, before, dfa.initial)
        assert kind != "lists" or (now is None) == any(mask_id in row[len(old) if before is not None and before.rows is not None and before.mask_id == mask_id and row[:len(old)] == old else 0:]
                                                       for row, old in zip(rows, was[1] if was is not None else rows))
        now = _Texts.of(told, mask_id, before, dfa.initial) if now is None else now
        read += int((now.ptr[1:] - now.first).sum())
        whole += sum(len(row) for row in rows)
        dfa._read(now.tokens, now.first, now.ptr[1:], now.states)
        assert now.states.tolist() == [dfa.run([v for v in row if v != mask_id]) for row in rows]
        for row in rows:                                                # (what the caller does with the lists is none of its business)
            row.append(0)
        was = now, [row[:-1] for row in rows]
        if max(map(len, was[1])) > 60:
            was = None
    assert read < 0.55 * whole, (read, whole)


def test_a_session_is_opened_with_its_settings_alone(small):
    gates = small.inputs(1, 0)["sum_external_params"]
    for told in (dict(sum_external_params = gates), dict(history = [[0]]), dict(categorical_evidence_logp = torch.zeros(1, small.n, V))):
        with pytest.raises(TypeError, match = f"`{next(iter(told))}`.*given to a call"):
            small.cc.decoder(precision = "fp32", **told)
    with small.cc.decoder(precision = "fp32", mask_id = -5, history = None, **{k: None for k in EXTERNAL_INPUTS}) as d:
        assert torch.isfinite(d.marginal()).all()


def test_what_a_call_leaves_out(small):
    """The evidence holds until a call gives another, or a text; draws from nothing are of nothing told."""
    cc, n, g = small.cc, small.n, small.inputs(2, 1)
    x, missing = torch.tensor([[0, 1, 2, 0, 1, 1], [1, 1, 0, 2, 0, 0]]), torch.arange(n) >= 3
    with cc.decoder(precision = "fp32") as d:
        assert d.sample(num_samples = 7).shape == (7, n) and d.sample(num_samples = 7).shape == (7, n)
        assert d.marginal().shape == (1, 1) and d.sample(num_samples = 7).shape == (7, n)
        with pytest.raises(TypeError, match = "num_samples"):
            d.sample()
        same = lambda a, b: torch.allclose(a, b, rtol = 1e-5, atol = 1e-5)   # (what a call reuses may round otherwise)
        want = d.marginal(x, missing, **g)
        assert same(d.marginal(), want) and same(d.conditional(), d.conditional(x, missing))
        assert (d.sample().cpu()[:, :3] == x[:, :3]).all() and d.sample(num_samples = 4).shape == (2, 4, n)
        with pytest.raises(TypeError, match = "`missing_mask` without `data`"):
            d.marginal(missing_mask = missing)
        every = d.marginal(torch.zeros_like(x), torch.ones(n, dtype = torch.bool))
        assert same(d.marginal(history = [[]]), every) and not same(every, want)                                        # (a text starts the variables over)
        d.marginal(x, missing)
        d.reset()
        assert same(d.marginal(), every) and d.sample().shape == (2, n)       # (its inputs are its own still, one string under each)
        d.marginal(x, missing, history = [[1, 0]])
        d.reset(keep_external_params = False)
        assert d._external is None and same(d.marginal(), cc.marginal(torch.full((1, n), -1), precision = "fp32"))
        plain = d.marginal(x, missing)
        assert same(plain, cc.marginal(x, missing, precision = "fp32")) and not same(plain, want)


def test_a_call_refused_changes_nothing(small):
    cc, n, g = small.cc, small.n, small.inputs(2, 1)
    x, missing, gates = torch.randint(V, (2, n), generator = torch.Generator().manual_seed(1)), torch.arange(n) >= 2, g["sum_external_params"]
    ns, t = next(iter(gates.items()))
    with cc.decoder(precision = "fp32") as d:
        same = lambda a, b: torch.allclose(a, b, rtol = 1e-5, atol = 1e-5)
        want = d.marginal(x, missing, history = [[0, 1], [2]], **g)
        for bad in (dict(history = [[0, 9]]), dict(history = [[0]] * 3), dict(sum_external_params = {ns: t[..., None]}), dict(sum_external_params = {}),
                    dict(categorical_evidence_logp = torch.zeros(2, n, V, device = DEV)), dict(history = [[1]], sum_external_params = {ns: t[:, :, :0]})):
            with pytest.raises(ValueError):
                d.marginal(x + 0, ~missing, **bad)
            assert same(d.marginal(), want), bad
        with pytest.raises(ValueError, match = "per-sample inputs are of 2 samples"):
            d.marginal(history = [[0]] * 3)
        assert same(d.marginal(), want)


def test_the_same_inputs_again(small):
    """Given again, not written to since, they are no others: what was made under them stays. Written to, they are; some of the sums' alone change those."""
    cc, n, g = small.cc, small.n, small.inputs(2, 1)["sum_external_params"]
    x, missing = torch.randint(V, (2, n), generator = torch.Generator().manual_seed(1)), torch.arange(n) >= 2
    g, other_cc = {ns: t.clone() for ns, t in g.items()}, jc.compile(small.dfa, small.pc)

    def fresh(g):
        with other_cc.decoder(precision = "fp32") as d:
            return d.marginal(x, missing, sum_external_params = g)
    with cc.decoder(precision = "fp32") as d:
        first, there = d.marginal(x, missing, sum_external_params = g), d._external
        assert torch.equal(d.marginal(sum_external_params = dict(g)), first) and d._external is there
        some = next(iter(g))
        assert torch.equal(d.marginal(sum_external_params = {some: g[some]}), first) and d._external is there
        g[some].add_(torch.randn(g[some].shape, device = DEV, generator = torch.Generator(DEV).manual_seed(3)))
        assert torch.equal(d.marginal(), first)                          # (the sums' tensors were read when they were given)
        second = d.marginal(sum_external_params = {some: g[some]})
        assert d._external is not there
    assert torch.equal(second, fresh(g)) and not torch.equal(second, first)
    with cc.decoder(precision = "fp32") as d:
        d.marginal(x, missing, sum_external_params = g)
        g[some].add_(1.0)
        other = next(ns for ns in g if ns is not some)
        with pytest.raises(RuntimeError, match = "written to in place"):    # (one that would be read again)
            d.marginal(sum_external_params = {other: g[other] + 1})
        d.reset()
        with pytest.raises(RuntimeError, match = "written to in place"):
            d.marginal(x, missing)
        assert torch.equal(d.marginal(x, missing, sum_external_params = g), fresh(g))


@pytest.mark.parametrize("texts", [None, [[0, 1], [], [2]]], ids = ["from the start", "after texts"])
@pytest.mark.parametrize("what", ["hmm, gates", "hand, gates", "hmm, low rank", "hand, low rank", "slots", "slots, many columns"])
def test_the_sums_tensors_written_to(what, texts, way, build_pc):
    """They were read when they were given: whoever writes to them after that call changes no answer -- or is told, where a question needs them again."""
    circuit, R, g = Circuit(what, 1, build_pc), 3, torch.Generator().manual_seed(2)
    n, inputs = circuit.n, circuit.inputs(R, 4)
    x = torch.randint(circuit.V, (R, n), generator = g)
    first, holes = torch.arange(n).expand(R, n) >= 1, torch.rand(R, n, generator = g) < 0.6
    holes[:, 0] = True
    history = {} if texts is None else dict(history = texts)
    states = [circuit.dfa.initial] * R if texts is None else [circuit.dfa.run(t) for t in texts]
    asked = [("marginal", first), ("conditional", first), ("conditional", holes), ("marginal", holes)]
    asked, told = [(kind, missing, *circuit.truth(x, missing, states, inputs)) for kind, missing in asked], 0
    for order, before in ((asked, None), (asked[::-1], None), (asked, 3), (asked[::-1], 2), (asked, 1)):
        given = {k: {ns: tuple(t.clone() for t in ts) if isinstance(ts, tuple) else ts.clone() for ns, ts in v.items()} if isinstance(v, dict) else v for k, v in inputs.items()}
        with circuit.cc.decoder(precision = "fp32") as d:
            d.marginal(**history, **given)
            if before is not None:                                      # (after a question that may have made what the others go by)
                kind, missing, *_ = asked[before]
                d.marginal(x, missing) if kind == "marginal" else d.conditional(x, missing)
            for ts in given["sum_external_params"].values():
                for t in ts if isinstance(ts, tuple) else (ts,):
                    t.normal_()
            for kind, missing, total, cond in order:
                try:
                    got = d.marginal(x, missing) if kind == "marginal" else d.conditional(x, missing)
                except RuntimeError as refused:
                    assert "written to in place" in str(refused)
                    told += 1
                    continue
                if kind == "marginal":
                    close(got.view(-1), total)
                else:
                    close(got, torch.stack([cond[b, t] for b, t in missing.nonzero().tolist()]))
    assert not told or "slots" in what
    if texts is not None:                                               # (another text, under tensors that say something else by now)
        given = {k: {ns: tuple(t.clone() for t in ts) if isinstance(ts, tuple) else ts.clone() for ns, ts in v.items()} if isinstance(v, dict) else v for k, v in inputs.items()}
        others = [[1, 0, 2], [2, 2], [0]]
        with circuit.cc.decoder(precision = "fp32") as d:
            d.marginal(x, first, history = texts, **given)
            for ts in given["sum_external_params"].values():
                for t in ts if isinstance(ts, tuple) else (ts,):
                    t.normal_()
            try:
                close(d.marginal(x, first, history = others).view(-1), circuit.truth(x, first, [circuit.dfa.run(t) for t in others], inputs)[0])
            except RuntimeError as refused:
                assert "written to in place" in str(refused)


def test_positions_marked_twice(build_pc):
    """Missing, and free by the per-sample inputs: refused whichever of the two a call gives, and the session is as it was."""
    circuit = Circuit("hmm, soft evidence", 0, build_pc)
    n, inputs = circuit.n, circuit.inputs(2, 0)
    x, free = torch.zeros((2, n), dtype = torch.long), torch.arange(n).expand(2, n) >= 2                               # (V tokens: 0 is one everywhere)
    mask = (~free).to(DEV)
    with circuit.cc.decoder(precision = "fp32") as d:
        want = d.marginal(x, ~free & False, **inputs, soft_evidence_value_mask = mask)
        with pytest.raises(ValueError, match = "mark each position one way"):
            d.marginal(x + 1, free)
        assert torch.equal(d.marginal(), want)
        other = d.marginal(x, free, soft_evidence_value_mask = torch.ones_like(mask))
        with pytest.raises(ValueError, match = "mark each position one way"):
            d.marginal(soft_evidence_value_mask = mask)
        with pytest.raises(ValueError, match = "mark each position one way"):
            d.marginal(x + 1, free, history = [[1]], soft_evidence_value_mask = mask)
        assert torch.equal(d.marginal(), other) and not torch.equal(want, other)


def test_written_to_after_a_call_that_failed(small, build_pc):
    """The inputs are the session's though a call's question is refused: what is written to them from then on is noticed as after any other."""
    cc, n, gates = small.cc, small.n, {ns: t.clone() for ns, t in small.inputs(2, 1)["sum_external_params"].items()}
    x, missing = torch.zeros((2, n), dtype = torch.long), torch.arange(n) >= 2
    for ask in (lambda d, **g: d.conditional(x, missing, targets = [n + 3], **g), lambda d, **g: d.conditional(x, missing, candidates = torch.zeros((3, 1, 1, 1)), **g),
                lambda d, **g: d.sample(x, missing, num_samples = -1, **g)):
        with cc.decoder(precision = "fp32") as d:
            with pytest.raises((ValueError, IndexError, TypeError)):
                ask(d, sum_external_params = gates)
            want = d.marginal()
            assert torch.equal(d.marginal(sum_external_params = gates), want)
            next(iter(gates.values())).mul_(3.0)                         # (a constant added to a gate's weights would say the same)
            assert not torch.equal(d.marginal(sum_external_params = gates), want)
    circuit = Circuit("hmm, soft evidence", 0, build_pc)
    E = circuit.inputs(1, 0)["categorical_evidence_logp"]
    with circuit.cc.decoder(precision = "fp32") as d:
        with pytest.raises((ValueError, IndexError, TypeError)):
            d.conditional(targets = [circuit.n + 3], categorical_evidence_logp = E)
        d.marginal()
        E += 1.0
        with pytest.raises(RuntimeError, match = "`categorical_evidence_logp` was written to in place"):
            d.marginal()


def test_soft_evidence_written_to(build_pc):
    """It is read where it is: the session does not go on with what it no longer says."""
    circuit = Circuit("hmm, soft evidence", 0, build_pc)
    E = circuit.inputs(1, 0)["categorical_evidence_logp"]
    with circuit.cc.decoder(precision = "fp32") as d:
        first = d.marginal(categorical_evidence_logp = E)
        assert torch.equal(d.marginal(), first)
        E += torch.randn(E.shape, device = DEV, generator = torch.Generator(DEV).manual_seed(1))
        with pytest.raises(RuntimeError, match = "`categorical_evidence_logp` was written to in place"):
            d.marginal()
        second = d.marginal(categorical_evidence_logp = E)
        assert torch.equal(d.marginal(), second) and not torch.equal(first, second)

"""
What a decoder session's calls tell it holds from there on (`pyjuice.queries.decoder.session`): the evidence, the external parameters, the input distributions' per-sample inputs.

Sessions told all of this in pieces, some of it at a call, in any order, against the queries, which are given all of it every time; draws given what was told before, against every string's
probability; then what a call may leave out, what starts the session over, what a refused call leaves, and which of the caller's tensors are read where they are.
"""
import random

import pytest
import torch

import pyjuice as juice
from pyjuice.queries.decoder import paths

from . import paths_test as T, session_test as S

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU")
DEV = torch.device("cuda:0")


@pytest.fixture(params = ["paths", "layers"])
def route(request, monkeypatch):
    """Who answers what both could: the path kernels, or the layers' passes."""
    if request.param == "paths" and not T._kernels():
        pytest.skip("needs a GPU with dependent launches")
    monkeypatch.setattr(paths, "ENABLED", request.param == "paths")
    return request.param


#: circuits by what their samples have of their own: nothing; external parameters (of the session tests' chains, and of those that the path kernels take); soft evidence, of all tokens or of named ones
KINDS = ["hmm", "hclt_fp32", "pd", "blockscale", "lowrank_prior", "lowrank_mixture", "chain, lowrank", "chain, prior", "chain, terms", "softevi", "softevi_topk"]


class Circuit:
    def __init__(self, kind):
        self.kind, self.C, self.soft = kind, S.C, kind.startswith("softevi")
        if kind.startswith("chain"):
            self.V, self.C = 5, 6
            self.pc, self.nodes = T._chain(kind.split(", ")[1], self.V, 32, 64, self.C)
        else:
            self.pc, self.V, _, inputs, _ = S._model(kind)
            self.nodes = list(inputs.get("sum_external_params", {}))

    def inputs(self, B, gen, nodes = None):
        """Per-sample inputs of ``B`` rows (of the sums of ``nodes`` alone)."""
        if self.soft:
            out = dict(categorical_evidence_logp = 2.0 * torch.randn(B, self.V, self.C, device = DEV, generator = gen))
            if self.kind == "softevi_topk":                         # (every token among the named ones: none is impossible)
                out["soft_evidence_cat_ids"] = torch.argsort(torch.rand(B, self.V, self.C, device = DEV, generator = gen), dim = 2)
            return out
        nodes = self.nodes if nodes is None else nodes
        return dict(sum_external_params = {ns: T._draw(ns, B, gen, 0.7) for ns in nodes}) if nodes else {}

    def whole(self, inputs, B):
        """What the queries are given for a session that was given ``inputs``: a row a sample, and zeros where a sum was given none that another was."""
        out = {k: v for k, v in inputs.items() if k != "sum_external_params"}
        if inputs.get("sum_external_params"):
            some = inputs["sum_external_params"]
            out["sum_external_params"] = {ns: tuple(t.expand(B, *t.shape[1:]).contiguous() for t in some[ns]) if ns in some else
                                          tuple(torch.zeros(shape, device = DEV) for shape in ns.parameterization.tensor_shapes(ns, B)) for ns in self.nodes}
        return out


def ask(pc, query, x, miss, targets, inputs):
    if query == "marginal":
        return juice.queries.marginal(pc, data = x, missing_mask = miss, **inputs).detach()
    return juice.queries.conditional(pc, data = x, missing_mask = miss, target_vars = targets, **inputs)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("kind", KINDS)
def test_told_in_pieces(kind, seed, route):
    """Queries of any kind, each telling the session some of what it does not know, or what has changed; rows selected and resets between them."""
    c, rng, gen = Circuit(kind), random.Random(f"{kind} {seed}"), torch.Generator(device = DEV).manual_seed(seed)
    V, calls, takes, unit = c.V, [], bool(c.nodes or c.soft), 16 if kind == "blockscale" else 1                               # (of fewer rows the layers have no backward under BlockScale)
    x = miss = B = None                                                 # the evidence, and its rows (None: none was told)
    inputs, apart, of = {}, set(), 1                                    # the per-sample inputs; the sums (or keywords) whose have a row a sample; how many
    with juice.decoder(c.pc) as d:
        for step in range(30):
            words, data, event = {}, [], rng.random()
            if event < 0.12 and calls:
                keep = rng.random() < 0.6
                d.reset(keep_external_params = keep)
                x = miss = B = None
                if not keep:
                    inputs, apart = {}, set()
            elif event < 0.3 and B is not None:
                rows = torch.randint(B, (unit * rng.choice([1, 2, 3, 5]),), device = DEV, generator = gen)
                d.select(rows)
                x, miss, B = x[rows], miss[rows], rows.numel()
                inputs, of = {k: {ns: tuple(t[rows] for t in ts) if ns in apart else ts for ns, ts in v.items()} if isinstance(v, dict) else v[rows] for k, v in inputs.items()}, B
            if rng.random() < 0.55:                                     # evidence: of as many rows, or of others, where all that is a sample's own must be given too
                now = B if B is not None and rng.random() < 0.7 else of if apart and rng.random() < 0.7 else unit * rng.choice([1, 2, 3, 4])
                y, m = torch.randint(c.C, (now, V), device = DEV, generator = gen), torch.rand(now, V, device = DEV, generator = gen) < rng.choice([0.3, 0.7, 1.0])
                if now == B and rng.random() < 0.6:                     # (the last one, but for some variables)
                    some = rng.sample(range(V), rng.choice([0, 1, 2]))
                    y, m = [torch.stack([a[:, v] if v in some else b[:, v] for v in range(V)], 1) for a, b in ((y, x), (m, miss))]
                    if rng.random() < 0.5:
                        words["changed_vars"] = some
                x, miss, B, data = y, m, now, [y.clone(), m.clone()]
            others, n = bool(apart) and B not in (None, of), B if B is not None else of if apart else 1
            if takes and (others or rng.random() < 0.35):               # the per-sample inputs: of every sum or some, a row a sample or one for all
                nodes = c.nodes if others or c.soft or rng.random() < 0.4 or kind == "lowrank_mixture" else rng.sample(c.nodes, rng.randrange(1, len(c.nodes)))        # (its zeros are not neutral: all)
                left = apart - set(nodes) if not c.soft else set()
                rows = B if B is not None else of if left else unit * rng.choice([1, 2, 3])
                new = c.inputs(1 if not c.soft and rng.random() < 0.3 else rows, gen, nodes)
                words.update(new)
                if c.soft:
                    inputs, apart = new, set(new)
                else:
                    sums = new["sum_external_params"]
                    inputs = {"sum_external_params": {**inputs.get("sum_external_params", {}), **sums}}
                    apart = left | {ns for ns, ts in sums.items() if ts[0].size(0) > 1}
                    rows = max(ts[0].size(0) for ts in sums.values())
                n = B if B is not None else of if left else rows
            of = n
            z, free = (x, miss) if B is not None else (torch.zeros(n, V, dtype = torch.long, device = DEV), torch.ones(n, V, dtype = torch.bool, device = DEV))
            query = rng.choice(["marginal", "conditional", "conditional", "sample"])
            if query == "conditional" and (c.soft and not inputs or n < unit and inputs):                                    # (the queries' of such a circuit need its evidence)
                query = "marginal"
            targets = sorted(rng.sample(range(V), rng.choice([1, 1, 2])))
            if query == "sample":
                got = d.sample(*data, **words, **({} if B is not None or inputs else dict(num_samples = n)))
                assert got.shape == (n, V) and torch.equal(got[~free], z[~free]) and got.dtype == torch.long
            else:
                got = d.marginal(*data, **words) if query == "marginal" else d.conditional(*data, target_vars = targets, **words)
                calls.append((query, z, free, targets, c.whole(inputs, n), got))
            for t in data if "changed_vars" not in words else []:       # (what the caller does with its tensors is none of the session's business)
                t.fill_(1)
    assert len(calls) > 15
    for k, (query, z, free, targets, given, got) in enumerate(calls):
        want = ask(c.pc, query, z, free, targets, given)
        assert got.shape == want.shape, k
        off = float((got - want).abs().max())
        assert off <= (1e-3 if query == "marginal" else 2e-5), (k, query, targets, off)


@pytest.mark.parametrize("kind", ["hmm", "chain, prior", "blockscale", "softevi"])
def test_draws_given_what_was_told(kind, route):
    """`sample()` after a call that gave the evidence and the inputs: strings given all of that, as often as they are likely; of rows selected since too; and `num_samples` of every row."""
    c, gen = Circuit(kind), torch.Generator(device = DEV).manual_seed(3)
    B, N, V, C = 3, 40000, c.V, c.C
    inputs = c.inputs(B, gen)
    x, miss = torch.randint(C, (B, V), device = DEV, generator = gen), torch.zeros(B, V, dtype = torch.bool, device = DEV)
    miss[:, [1, V - 2]] = True

    def likely(draws, x, miss, inputs):
        """The strings `draws` `[N, V]` of one row, against the probability of each."""
        full = x[None].repeat(C * C, 1)
        full[:, 1], full[:, V - 2] = torch.arange(C, device = DEV).repeat_interleave(C), torch.arange(C, device = DEV).repeat(C)
        assert torch.equal(draws[:, ~miss], x[None, ~miss].expand(N, -1))
        p = torch.softmax(ask(c.pc, "marginal", full, torch.zeros_like(full, dtype = torch.bool), None, c.whole(inputs, C * C))[:, 0].double(), 0)
        often = torch.bincount(draws[:, 1] * C + draws[:, V - 2], minlength = C * C).double()
        some = N * p > 20
        z = (often - N * p)[some] / (N * p * (1 - p))[some].sqrt()
        assert float(z.abs().max()) < 4.8, float(z.abs().max())
    row = lambda b: {k: {ns: tuple(t[b:b + 1] for t in ts) for ns, ts in v.items()} if isinstance(v, dict) else v[b:b + 1].expand(C * C, *v.shape[1:]).contiguous() for k, v in inputs.items()}
    random.seed(2)
    torch.manual_seed(2)
    with juice.decoder(c.pc) as d:
        want = d.marginal(x, missing_mask = miss, **inputs)
        got = d.sample(num_samples = N)
        assert got.shape == (B, N, V) and got.dtype == x.dtype
        for b in range(B):
            likely(got[b], x[b], miss[b], row(b))
        one = d.sample()
        assert one.shape == (B, V) and torch.equal(one[~miss], x[~miss])
        assert torch.allclose(d.marginal(), want, atol = 1e-4)              # (after the draws: the evidence is what it was)
        d.select(torch.tensor([2, 2], device = DEV))
        got = d.sample(num_samples = N // 2)
        assert got.shape == (2, N // 2, V)
        likely(got.flatten(0, 1), x[2], miss[2], row(2))
        some = d.sample(target_vars = [1], num_samples = 3)
        assert some.shape == (2, 3, V) and torch.equal(some[:, :, [v for v in range(V) if v != 1]], x[2, [v for v in range(V) if v != 1]].expand(2, 3, V - 1))


@pytest.mark.parametrize("kind", ["chain, prior", "blockscale"])
def test_what_a_call_leaves_out(kind, route):
    c, gen = Circuit(kind), torch.Generator(device = DEV).manual_seed(1)
    V, B = c.V, 4
    inputs, x = c.inputs(B, gen), torch.randint(c.C, (B, V), device = DEV, generator = gen)
    miss, same = torch.arange(V, device = DEV) >= 2, lambda a, b: torch.allclose(a, b, atol = 2e-4)
    with juice.decoder(c.pc) as d:
        assert d.marginal().shape == (1, 1) and float(d.marginal().abs()) < 1e-4 and d.conditional(target_vars = [0]).shape == (1, 1, c.C)
        with pytest.raises(TypeError, match = "num_samples"):
            d.sample()
        assert d.sample(num_samples = 6).shape == (6, V)
        assert d.sample(**inputs).shape == (B, V) and d.sample().shape == (B, V) and d.marginal().shape == (B, 1)       # (one under each)
        want = d.marginal(x, missing_mask = miss)
        assert same(want, ask(c.pc, "marginal", x, miss, None, inputs)) and same(d.marginal(), want) and not same(want, d.marginal(x))
        d.marginal(x, missing_mask = miss)
        for wrong in (dict(missing_mask = miss), dict(changed_vars = [1])):
            with pytest.raises(TypeError, match = f"`{next(iter(wrong))}` without `data`"):
                d.marginal(**wrong)
        assert same(d.marginal(changed_vars = []), want)
        d.reset()
        assert float(d.marginal().abs().max()) < 2e-4                       # (nothing observed: its inputs are its own still)
        assert d.sample().shape == (B, V) and same(d.marginal(x, missing_mask = miss), want)
        d.reset(keep_external_params = False)
        assert d.marginal().shape == (1, 1)
        assert same(d.marginal(x, missing_mask = miss), ask(c.pc, "marginal", x, miss, None, {}))


def test_a_session_is_opened_with_its_settings_alone():
    c = Circuit("softevi")
    for told in (dict(categorical_evidence_logp = torch.zeros(1, c.V, c.C)), dict(sum_external_params = {}), dict(external_params = {}), dict(child_mass = {})):
        with pytest.raises(TypeError, match = f"`{next(iter(told))}`.*given to a call"):
            juice.decoder(c.pc, **told)
    with pytest.raises(TypeError, match = "`temperature`: not an option"):
        juice.decoder(c.pc, temperature = 1.0)
    with juice.decoder(c.pc, categorical_evidence_logp = None, sum_external_params = None, allow_cudagraph = False) as d:
        assert d.marginal().shape == (1, 1)
        with pytest.raises(TypeError, match = "`latent_evidence_logp`: not a per-sample input"):
            d.marginal(latent_evidence_logp = torch.zeros(1, 1, 1))


@pytest.mark.parametrize("kind", ["chain, prior", "blockscale"])
def test_parameters_of_one_row_are_every_samples(kind, route):
    """Given once, they hold at any batch size: a call of other samples does not give them again, unless the caller has written to those that were copied."""
    c, gen = Circuit(kind), torch.Generator(device = DEV).manual_seed(1)
    one, V = c.inputs(1, gen), c.V
    data = lambda B: (torch.randint(c.C, (B, V), device = DEV, generator = gen), torch.rand(B, V, device = DEV, generator = gen) < 0.5)
    with juice.decoder(c.pc) as d:
        for k, B in enumerate((3, 5, 1, 4)):
            x, miss = data(B)
            got = d.marginal(x, missing_mask = miss, **(one if k == 0 else {}))
            assert torch.allclose(got, ask(c.pc, "marginal", x, miss, None, c.whole(one, B)), atol = 2e-4), B
        d.reset()
        assert d.sample(num_samples = 7).shape == (7, V) and d.sample().shape == (1, V)
        mine = {ns: T._draw(ns, 2, gen) for ns in c.nodes[:1]}
        x, miss = data(2)
        got = d.marginal(x, missing_mask = miss, sum_external_params = mine)    # (some with a row a sample beside them)
        assert torch.allclose(got, ask(c.pc, "marginal", x, miss, None, c.whole({"sum_external_params": {**one["sum_external_params"], **mine}}, 2)), atol = 2e-4)
        x, miss = data(3)
        with pytest.raises(ValueError, match = r"of 2 samples, the call is of 3.*\(\d+ were not given\)"):
            d.marginal(x, missing_mask = miss)
        assert torch.allclose(d.marginal(), got, atol = 2e-4)               # (refused: it is as it was)
        for ts in one["sum_external_params"].values():
            for t in ts:
                t.mul_(1.5)
        with pytest.raises((ValueError, RuntimeError), match = "another batch size|written to in place"):
            d.marginal(x, missing_mask = miss, sum_external_params = {ns: T._draw(ns, 3, gen) for ns in mine})


def test_evidence_that_was_written_to(route):
    """A call that says what it changed leaves no copy: the session goes on with the caller's tensors as long as they are what they were."""
    c, gen = Circuit("chain, prior"), torch.Generator(device = DEV).manual_seed(1)
    x, miss = torch.randint(c.C, (2, c.V), device = DEV, generator = gen), torch.ones(2, c.V, dtype = torch.bool, device = DEV)
    same = lambda a, b: torch.allclose(a, b, atol = 2e-4)
    with juice.decoder(c.pc) as d:
        d.conditional(x, missing_mask = miss, target_vars = [0], changed_vars = [])
        assert d.sample().shape == (2, c.V)
        x[:, 0], miss[:, 0] = 1, False
        with pytest.raises(RuntimeError, match = "written to in place since"):
            d.sample()
        got = d.marginal(x, missing_mask = miss, changed_vars = [0])
        assert same(d.marginal(), got) and same(got, ask(c.pc, "marginal", x, miss, None, {}))
        d.select(torch.tensor([1, 0, 1], device = DEV))
        assert same(d.marginal(), got[[1, 0, 1]])                           # (its own by now: the rows selected)
        x[:, 1], miss[:, 1] = 2, False
        assert same(d.marginal(), got[[1, 0, 1]])
        d.marginal(x, missing_mask = miss)                                  # (says nothing: a copy)
        want = ask(c.pc, "marginal", x, miss, None, {})
        x[:, 2], miss[:, 2] = 0, False
        assert same(d.marginal(), want)
        with torch.inference_mode():                                        # (tensors that do not tell)
            y, m = x.clone(), miss.clone()
            d.marginal(y, missing_mask = m, changed_vars = list(range(c.V)))
            with pytest.raises(RuntimeError, match = "does not tell"):
                d.marginal()


def test_soft_evidence_of_a_call():
    """It is the session's from the call that gives it on, read where it is: given again, it is no other; written to, or of another batch, it is asked for."""
    c, gen = Circuit("softevi"), torch.Generator(device = DEV).manual_seed(1)
    B, V = 3, c.V
    x, miss = torch.randint(c.C, (B, V), device = DEV, generator = gen), torch.rand(B, V, device = DEV, generator = gen) < 0.5
    same = lambda a, b: torch.allclose(a, b, atol = 2e-4)
    first, second = (c.inputs(B, gen) for _ in range(2))
    with juice.decoder(c.pc) as d:
        plain = d.marginal(x, missing_mask = miss)
        assert same(plain, ask(c.pc, "marginal", x, miss, None, {}))
        got = d.marginal(**first)                                           # (in the middle of a session)
        assert same(got, ask(c.pc, "marginal", x, miss, None, first)) and not same(got, plain)
        ran, forward = [], type(d)._forward
        d._forward = lambda recompute, *a: ran.append(len(recompute)) or forward(d, recompute, *a)
        assert same(d.marginal(), got) and same(d.marginal(**first), got)
        got = d.marginal(**second)
        assert same(got, ask(c.pc, "marginal", x, miss, None, second)) and ran[1] == 0 < ran[2], ran                           # (ran[0]: after a query of its own on the circuit)
        with pytest.raises(ValueError, match = "`categorical_evidence_logp` has 2 rows for 3 samples"):
            d.marginal(categorical_evidence_logp = first["categorical_evidence_logp"][:2])
        assert same(d.marginal(), got)
        with pytest.raises(ValueError, match = "another batch size.*`categorical_evidence_logp`"):
            d.marginal(x[:2], missing_mask = miss[:2])
        assert same(d.marginal(), got)
        rows = torch.tensor([2, 0], device = DEV)
        d.select(rows)
        assert same(d.marginal(), got[rows])
        second["categorical_evidence_logp"].mul_(0.5)                       # (of the rows selected the session has a copy)
        assert same(d.marginal(), got[rows])
        d.reset(keep_external_params = False)
        assert same(d.marginal(x, missing_mask = miss), plain)
        d.marginal(**second)
        second["categorical_evidence_logp"].mul_(0.5)
        with pytest.raises(RuntimeError, match = "`categorical_evidence_logp` was written to in place"):
            d.marginal()
        assert same(d.marginal(**second), ask(c.pc, "marginal", x, miss, None, second))
        d.reset()
        assert d.marginal().shape == (B, 1) and d.sample().shape == (B, V)


def test_a_beam_goes_on_from_what_was_told(monkeypatch):
    if not T._kernels():
        pytest.skip("needs a GPU with dependent launches")
    c, gen = Circuit("chain, prior"), torch.Generator(device = DEV).manual_seed(1)
    given, x = c.inputs(1, gen), torch.randint(c.C, (1, c.V), device = DEV, generator = gen)
    miss = torch.arange(c.V, device = DEV) >= 1
    with juice.decoder(c.pc) as d:
        want = d.beam(x, missing_mask = miss, target_vars = range(1, c.V), width = 5, branch = 4, **given)
        got = d.beam(target_vars = range(1, c.V), width = 5, branch = 4)
        assert got.rows == want.rows
        for t, n in enumerate(want.rows):
            assert torch.equal(got.value[:, t, :n], want.value[:, t, :n]) and torch.allclose(got.logp[:, t, :n], want.logp[:, t, :n], atol = 1e-5)
        d.reset()
        assert d.beam(target_vars = range(c.V), width = 5, branch = 4).value.shape[1] == c.V

"""
The likeliest continuations of a decoder session in one launch (`Decoder.beam`, `queries/decoder/beam.py`): every step of a beam against
what defines it -- the exact conditionals of the beam's own rows, a row's best offers, the best of all rows' --: forms of the sums, sizes,
directions, prompts, scores far apart, impossible values, other structures, parameters by row; priors a model's function makes in the
launch; many beams; what the session answers after it, and what it refuses.
"""

import importlib.util
import itertools
import math
import os

import numpy as np
import pytest
import torch

import pyjuice as juice
import pyjuice.nodes.distributions as dists
from pyjuice.queries.decoder import StepFunction

_HERE = os.path.dirname(os.path.abspath(__file__))
# (the path kernels' and the walk's tests' helpers: loaded by path, their tests not collected again here)
_spec = importlib.util.spec_from_file_location("_walk_test_helpers", os.path.join(_HERE, "walk_test.py"))
W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W)
P = W.P

pytestmark, DEV = P.pytestmark, P.DEV
FUNCTION = os.path.join(_HERE, "beam_function.cuh")
_LOW = -80.0                                                     # (log-probabilities under it: of values of probability 0, to a float)


def _check(beam, b, x, order, width, branch, conditional, allowed = None, tol = 2e-5):
    """Beam `b` of `beam` from the evidence x `[1, V]`, step by step: `conditional(step, y, before)` the exact conditionals of its variable
    given the rows y (`before`: the values they took at the step before). What a row reports is the exact log-probability of its values,
    no row twice, each among the best `branch` of the row it continues, and together the likeliest of all rows' offers, in order."""
    y, exact, before, far = x.clone(), torch.zeros(1, dtype = torch.float64, device = DEV), None, 0
    for t, v in enumerate(order):
        q = conditional(t, y, before).double()
        ok = None if allowed is None else allowed if torch.is_tensor(allowed) else allowed[t]
        if ok is not None:
            q = q.masked_fill(~ok, -1.0)
        m, off = min(branch, q.size(1)), tol * (t + 2)
        n = min(width, q.size(0) * m)
        assert beam.rows[t] == n
        logp, parent, value = beam.logp[b, t, :n].double(), beam.parent[b, t, :n].long(), beam.value[b, t, :n].long()
        assert int(parent.min()) >= 0 and int(parent.max()) < q.size(0) and int(value.min()) >= 0 and int(value.max()) < q.size(1)
        p = q[parent, value]
        score = exact[parent] + torch.log(p.clamp_min(0.0))
        live = score > _LOW
        assert bool(((logp - score).abs() < off)[live].all()), (t, float((logp - score).abs()[live].max()))
        assert bool((logp[~live] < _LOW + 1).all()) and bool((logp[:-1] >= logp[1:]).all()), t
        assert torch.unique((parent * q.size(1) + value)[live]).numel() == int(live.sum()) and int(torch.bincount(parent).max()) <= m, t
        best = q.topk(m, dim = 1).values
        assert bool((p >= best[parent, m - 1] * (1 - off))[live].all()), t
        offers = (exact[:, None] + torch.log(best.clamp_min(0.0))).flatten().sort(descending = True).values[:n]
        assert bool(((logp - offers).abs() < off)[offers > _LOW].all()), (t, float((logp - offers).abs()[offers > _LOW].max()))
        far += int((~live).sum())
        y, exact, before = y[parent].clone(), score, value
        y[:, v] = value
    return far


def _asked(pc, seen, order, given = None):
    """The queries' conditionals along a beam's rows; `given(step, rows, before)`: the external parameters then."""
    def conditional(t, y, before):
        kwargs = {} if given is None else dict(sum_external_params = given(t, y.size(0), before))
        return juice.queries.conditional(pc, data = y, missing_mask = W._mask(y, list(seen) + order[:t]), target_vars = [order[t]], **kwargs)[:, 0]
    return conditional


def _own(given, b):
    """`given` as every row of beam b reads it: the factors shared, the priors its own."""
    return lambda t, rows, before: {ns: tuple(u.expand(rows, *u.shape[1:]).contiguous() if u.size(0) == 1 else
                                              u[b:b + 1].expand(rows, *u.shape[1:]).contiguous() for u in us) for ns, us in given.items()}


@pytest.mark.parametrize("form", list(P.FORMS))
@pytest.mark.parametrize("H, E, C, certain", [(16, 0, 5, False), (64, 0, 300, False), (32, 16, 16, True), (64, 128, 128, True), (64, 1024, 1024, True)])
@pytest.mark.parametrize("up", [False, True])
def test_every_step_is_the_likeliest(form, H, E, C, certain, up):
    """Beams of 1 to 32 rows, of 1 to 8 offers a row, from every kind of prompt; some values not allowed, by step or throughout."""
    V, gen = 7, torch.Generator(device = DEV).manual_seed(3)
    pc, nodes = P._chain(form, V, H, E, C, up)
    if certain:
        W._certain(pc, C)
    for k, (batch, (width, branch)) in enumerate(itertools.product((1, 3), ((1, 1), (5, 2), (31, 4), (32, 8), (20, 3)))):
        seen = [[], [0], [2, 5]][k % 3]
        given = W._rows(P._params(nodes, 1)["sum_external_params"], batch, gen) if nodes else {}
        x = torch.randint(0, C, (batch, V), device = DEV, generator = gen)
        order = [t for t in (range(V - 1, -1, -1) if up else range(V)) if t not in seen]
        allowed = [None, torch.rand(C, device = DEV, generator = gen) < 0.8, [torch.rand(C, device = DEV, generator = gen) < 0.7 if t % 2 else None for t in order]][k % 3]
        if allowed is not None and C < 10:
            allowed = None
        with juice.decoder(pc, sum_external_params = given or None) as decoder:
            beam = decoder.beam(x, missing_mask = W._mask(x, seen), target_vars = order, width = width, branch = branch, allowed = allowed)
        assert beam.logp.shape[:2] == (batch, len(order))
        for b in range(batch):
            _check(beam, b, x[b:b + 1], order, width, branch, _asked(pc, seen, order, _own(given, b) if given else None), allowed)


@pytest.mark.parametrize("form, by", [("lowrank", "evidence"), ("rank_100", "evidence"), ("prior", "prior"), ("terms", "evidence"), ("terms", "prior")])
@pytest.mark.parametrize("H, E, C", [(64, 0, 40), (32, 32, 7), (16, 1024, 1024)])
@pytest.mark.parametrize("up", [False, True])
def test_children_whose_scores_lie_far_apart(form, by, H, E, C, up):
    """Sums whose best child scores up to 700 bits over the ones the evidence, or the prior, leaves: float64's answers along the rows."""
    if E and E == C and by == "evidence":
        by = "one"
    for gap in P._GAPS if by != "prior" else P._GAPS[:1] + P._GAPS[-1:]:
        pc, nodes, given, hot = P._far_apart(form, by, H, E, C, up, [gap], 1)
        if E and E == C:
            W._certain(pc, C)
        if by == "prior":
            for ns, ts in given.items():
                ts[-1][:, hot(ts[-1].size(1))] = -float("inf")
        x, down = torch.full((1, 5), min(1, C - 1), device = DEV), list(range(4, -1, -1)) if up else list(range(5))
        cold = torch.arange(C, device = DEV) % 7 != 0 if E and E == C else torch.arange(C, device = DEV) != 0
        for seen in ([], down[:2], [down[0], down[4]]):
            order = [t for t in down if t not in seen]

            def exact(t, y, before):
                every = {ns: tuple(u.expand(y.size(0), *u.shape[1:]) for u in us) for ns, us in given.items()}
                miss = W._mask(y, seen + order[:t]).expand(y.size(0), -1)
                return P._exact(pc, nodes, every, y, miss, H, E, C, up)(order[t])
            with juice.decoder(pc, sum_external_params = given) as decoder:
                beam = decoder.beam(x, missing_mask = W._mask(x, seen), target_vars = order, width = 12, branch = 4, allowed = cold if by != "prior" else None)
            _check(beam, 0, x, order, 12, 4, exact, cold if by != "prior" else None, tol = 1e-5 + 2e-7 * gap)


@pytest.mark.parametrize("E, C, certain", [(0, 6, False), (32, 6, False), (128, 128, True)])
@pytest.mark.parametrize("up", [False, True])
def test_probabilities_of_zero(E, C, certain, up):
    """Transitions, emissions and Categoricals with zeros, priors of -inf: rows of probability 0 come last, and only where there are no others."""
    V, H, gen, far = 5, 32, torch.Generator(device = DEV).manual_seed(8), 0
    pc, nodes = P._chain("prior", V, H, E, C, up)
    pc = P._with_zeros(pc, nodes, C)
    if certain:
        W._certain(pc, C)
    down = list(range(V - 1, -1, -1)) if up else list(range(V))
    for k in range(6):
        given = {ns: tuple(t if t.dim() == 2 else t[:1] for t in P._draw(ns, 1, gen)) for ns in nodes}
        for ts in given.values():
            ts[2][torch.rand(ts[2].shape, device = DEV, generator = gen) < 0.3] = -float("inf")
        x, seen = torch.randint(0, C, (1, V), device = DEV, generator = gen), down[:k % 3]
        if not math.isfinite(float(juice.queries.marginal(pc, data = x, missing_mask = W._mask(x, seen), sum_external_params = given)[0, 0])):
            continue
        order = [t for t in down if t not in seen]
        with juice.decoder(pc, sum_external_params = given) as decoder:
            beam = decoder.beam(x, missing_mask = W._mask(x, seen), target_vars = order, width = 32, branch = min(C, 8))
        far += _check(beam, 0, x, order, 32, min(C, 8), _asked(pc, seen, order, _own(given, 0)))
    assert far > 0 or C > 8


@pytest.mark.parametrize("structure", ["hmm", "hmm_untied", "hclt", "hclt_wide"])
def test_other_structures(structure):
    """Trees and tied chains, any variables in any order given any others, the rest left out."""
    torch.manual_seed(0)
    gen, C = np.random.default_rng(1), 6 if structure != "hclt_wide" else 200
    cat = dists.Categorical(num_cats = C)
    ns, V = {
        "hmm": lambda: (juice.structures.HMM(seq_length = 9, num_latents = 32, num_emits = C), 9),
        "hmm_untied": lambda: (juice.structures.GeneralizedHMM(seq_length = 9, num_latents = 8, homogeneous = False, input_dist = cat), 9),
        "hclt": lambda: (juice.structures.HCLT(torch.randint(0, C, (300, 14)).float(), num_latents = 16, input_dist = cat), 14),
        "hclt_wide": lambda: (juice.structures.HCLT(torch.randint(0, C, (300, 10)).float(), num_latents = 64, input_dist = cat), 10),
    }[structure]()
    if structure != "hmm":
        ns.init_parameters(perturbation = 2.0)
    pc = juice.compile(ns, verbose = False, precision = "fp32").to(DEV)
    for k in range(20):
        x, order = torch.randint(0, C, (2, V), device = DEV), gen.permutation(V).tolist()
        n = int(gen.integers(0, V - 1))
        seen, order = order[:n], order[n:n + int(gen.integers(2, V - n + 1))]
        width, branch = int(gen.integers(1, 33)), int(gen.integers(1, 9))
        with juice.decoder(pc) as decoder:
            W._as_of(decoder, x, seen, order[0], whole = k % 2 == 0)
            beam = decoder.beam(x, missing_mask = W._mask(x, seen), target_vars = order, width = width, branch = branch)
        for b in range(2):
            _check(beam, b, x[b:b + 1], order, width, branch, _asked(pc, seen, order))


def _made(form, V, E, batch, seed, gap = None, shift = 0.0):
    """A chain whose priors a function makes, of each beam its own: the circuit, the external parameters its session is given, the
    function, and the conditionals of beam b's rows, all their parameters given at once: every step's out of the value before it.
    `gap`: every sum's hot children score so many bits over the others (`_far_apart`), and the function's priors rule them out. `shift`:
    the function's priors, but not those of the conditionals, that many nats up or down, by the value taken."""
    gen = torch.Generator(device = DEV).manual_seed(seed)
    if gap is None:
        pc, nodes = P._chain(form, V, 64, E, E)
        tensors = P._params(nodes, 1)["sum_external_params"]
    else:
        pc, nodes, tensors, hot = P._far_apart(form, "prior", 64, E, E, False, [gap], 1)
        for ts in tensors.values():
            ts[-1][:, hot(ts[-1].size(1))] = -float("inf")
    W._certain(pc, E)
    emit = {t: ns for ns in nodes for t in ns.scope.to_list() if ns.chs[0].chs[0].is_input() and len(ns.scope.to_list()) == 1}
    into = {min(ns.scope.to_list()): ns for ns in nodes if ns not in emit.values()}
    table = 1.5 * torch.randn(batch, V, E + 1, E, device = DEV, generator = gen)
    matrix = 0.1 * torch.randn(E, 64, device = DEV, generator = gen)
    if gap is not None:                                          # (-1,000 nats, finite: the second output is a product with the first)
        table[..., hot(E)], table[..., 1] = -1000.0, 1.0
        matrix[hot(E)] = 0.0
        matrix[1, hot(64)] = -1000.0
    if shift:
        matrix[:] = 0.0                                          # (the second output is a product with the first)
    up = shift * (2.0 * (torch.arange(E + 1, device = DEV) % 2) - 1.0)
    function = StepFunction(FUNCTION, [table + up[:, None], matrix], [E, E, V, 4, 2], [4, 2],
                            {t: [(emit[t], 0, 0)] + ([(into[t], 1, 1)] if t in into and t else []) for t in range(V)})

    def conditional(b):
        def of(t, y, before):
            rows = y.size(0)
            every = {ns: tuple(u.expand(rows, *u.shape[1:]).contiguous() for u in us) for ns, us in tensors.items()}
            for s in range(t + 1):
                wide = table[b, s][y[:, s - 1] if s else torch.full((rows,), E, device = DEV)]
                every[emit[s]] = (*every[emit[s]][:-1], wide)
                if s in into and s:
                    every[into[s]] = (*every[into[s]][:-1], wide @ matrix)
            if gap is not None:
                return P._exact(pc, nodes, every, y, W._mask(y, list(range(t))).expand(rows, -1), 64, E, E, False)(t)
            return juice.queries.conditional(pc, data = y, missing_mask = W._mask(y, list(range(t))), target_vars = [t], sum_external_params = every)[:, 0]
        return of
    return pc, tensors, function, conditional


@pytest.mark.parametrize("form", ["prior", "terms"])
@pytest.mark.parametrize("E", [128, 1024])
def test_priors_made_by_a_function(form, E):
    """A step's emission and the transition into it with priors out of the value just taken, made in the launch by two stages of a model's
    own function: as if each call of a session of the rows had been handed them."""
    V, batch = 9, 3
    pc, tensors, function, conditional = _made(form, V, E, batch, 1)
    order, x = list(range(V)), torch.zeros(batch, V, dtype = torch.long, device = DEV)
    for width, branch in ((1, 1), (6, 3), (31, 4), (32, 8)):
        with juice.decoder(pc, sum_external_params = tensors) as decoder:
            beam = decoder.beam(x, missing_mask = W._mask(x, []), target_vars = order, width = width, branch = branch, step_function = function)
        for b in range(batch):
            _check(beam, b, x[b:b + 1], order, width, branch, conditional(b), tol = 4e-5)


def test_more_beams_than_a_launch_holds():
    """150 beams at fixed parameters (128 a launch), and 20 with a function, whose processors and their beams' have to be there together."""
    V, E, C, batch, gen = 6, 128, 128, 150, torch.Generator(device = DEV).manual_seed(2)
    pc, nodes = P._chain("prior", V, 32, E, C)
    W._certain(pc, C)
    given, order = W._rows(P._params(nodes, 1)["sum_external_params"], batch, gen), [1, 2, 4, 5]
    x = torch.randint(0, C, (batch, V), device = DEV, generator = gen)
    with juice.decoder(pc, sum_external_params = given) as decoder:
        beam = decoder.beam(x, missing_mask = W._mask(x, [0, 3]), target_vars = order, width = 6, branch = 3)
    for b in range(0, batch, 7):
        _check(beam, b, x[b:b + 1], order, 6, 3, _asked(pc, [0, 3], order, _own(given, b)))
    batch, order, x = 20, list(range(V)), torch.zeros(20, V, dtype = torch.long, device = DEV)
    pc, tensors, function, conditional = _made("prior", V, E, batch, 5)
    with juice.decoder(pc, sum_external_params = tensors) as decoder:
        beam = decoder.beam(x, missing_mask = W._mask(x, []), target_vars = order, width = 9, branch = 4, step_function = function)
    for b in range(batch):
        _check(beam, b, x[b:b + 1], order, 9, 4, conditional(b), tol = 4e-5)


@pytest.mark.parametrize("batch", [9, 150])
def test_rows_selected_on_the_way(batch):
    """A session whose samples continue rows of its last call: what was made before read through them, by a beam from there."""
    V, H, E, C, gen = 8, 32, 256, 256, torch.Generator(device = DEV).manual_seed(5)
    pc, nodes = P._chain("prior", V, H, E, C)
    W._certain(pc, C)
    given = W._rows(P._params(nodes, 1)["sum_external_params"], batch, gen)
    for first, then in (([0], [1]), ([0, 1], [2, 5]), ([6, 7], []), ([3], [0, 7])):
        x, pick = torch.randint(0, C, (batch, V), device = DEV, generator = gen), torch.randint(0, batch, (batch,), device = DEV, generator = gen)
        with juice.decoder(pc, sum_external_params = given) as decoder:
            for t in (V - 1, 0, 4):                              # (messages and normalizers of many groups, at the old rows)
                if t not in first:
                    decoder.conditional(x, missing_mask = W._mask(x, first), target_vars = [t])
            decoder.select(pick)
            x, seen = x[pick], sorted(first + then)
            order = [t for t in range(V) if t not in seen]
            beam = decoder.beam(x, missing_mask = W._mask(x, seen), target_vars = order, width = 7, branch = 3, changed_vars = then)
        own = {ns: tuple(t if t.dim() == 3 else t[pick] for t in ts) for ns, ts in given.items()}
        for b in range(0, batch, 4) if batch < 20 else (3, 127, 128, 149):
            _check(beam, b, x[b:b + 1], order, 7, 3, _asked(pc, seen, order, _own(own, b)))


def test_a_beam_leaves_the_session_its_evidence():
    """After a beam the session answers for the evidence it was given, and grows the same beam again; draws and beams in turn."""
    V, E, C, batch, gen = 8, 128, 128, 5, torch.Generator(device = DEV).manual_seed(4)
    pc, nodes = P._chain("prior", V, 32, E, C)
    W._certain(pc, C)
    given = W._rows(P._params(nodes, 1)["sum_external_params"], batch, gen)
    every, x = {ns: tuple(t.expand(batch, *t.shape[1:]).contiguous() for t in ts) for ns, ts in given.items()}, torch.randint(0, C, (batch, V), device = DEV, generator = gen)
    with juice.decoder(pc, sum_external_params = given) as decoder:
        for seen, targets in (([0, 1], [2, 3, 4]), ([], list(range(V))), ([5], [6, 7, 2])):
            miss = W._mask(x, seen)
            grown = [decoder.beam(x, missing_mask = miss, target_vars = targets, width = 5, branch = 2)]
            decoder.sample(x, missing_mask = miss)
            for t in [v for v in range(V) if v not in seen][:3]:
                got = decoder.conditional(x, missing_mask = miss, target_vars = [t], changed_vars = [])
                want = juice.queries.conditional(pc, data = x, missing_mask = miss, target_vars = [t], sum_external_params = every)
                assert torch.allclose(got, want, atol = 5e-6, rtol = 0.0), (seen, targets, t)
            grown.append(decoder.beam(x, missing_mask = miss, target_vars = targets, width = 5, branch = 2))
            for t, n in enumerate(grown[0].rows):
                assert torch.equal(grown[0].value[:, t, :n], grown[1].value[:, t, :n]) and torch.equal(grown[0].parent[:, t, :n], grown[1].parent[:, t, :n])
                assert float((grown[0].logp[:, t, :n] - grown[1].logp[:, t, :n]).abs().max()) < 1e-5
            for b in range(batch):
                _check(grown[1], b, x[b:b + 1], targets, 5, 2, _asked(pc, seen, targets, _own(given, b)))


def test_what_is_refused():
    """What the kernel does not take is an error that says so, and the session goes on."""
    V, C = 6, 128
    pc, nodes = P._chain("prior", V, 32, 128, C)
    W._certain(pc, C)
    given, x = P._params(nodes, 1), torch.randint(0, C, (2, V), device = DEV)
    given = {"sum_external_params": {ns: tuple(t if t.dim() == 3 else t.expand(2, -1).contiguous() for t in ts) for ns, ts in given["sum_external_params"].items()}}
    miss = W._mask(x, [0])
    with juice.decoder(pc, **given) as decoder:
        ask = lambda **k: decoder.beam(x, **{**dict(missing_mask = miss, target_vars = [1, 2], width = 4, branch = 2), **k})
        for kwargs in (dict(width = 33), dict(branch = 9), dict(target_vars = [0, 1]), dict(missing_mask = torch.stack([miss, W._mask(x, [])]))):
            with pytest.raises(NotImplementedError):
                ask(**kwargs)
        for kwargs in (dict(target_vars = [1, 1]), dict(target_vars = [V]), dict(allowed = [None])):
            with pytest.raises(ValueError):
                ask(**kwargs)
        _check(ask(), 1, x[1:], [1, 2], 4, 2, _asked(pc, [0], [1, 2], _own(given["sum_external_params"], 1)))
    pc, nodes = P._chain("lowrank", V, 32, 0, 7)                  # (the samples' own factors)
    with juice.decoder(pc, **P._params(nodes, 2)) as decoder, pytest.raises(NotImplementedError):
        decoder.beam(x % 7, missing_mask = miss, target_vars = [1, 2], width = 4, branch = 2)


@pytest.mark.parametrize("form", ["prior", "terms"])
@pytest.mark.parametrize("E", [128, 1024])
def test_priors_made_that_rule_out_the_best(form, E):
    """A function's priors that leave of every sum children 0 .. 700 bits under its best: float64's answers along the rows."""
    for gap in (0.0, 90.0, 125.0, 140.0, 175.0, 260.0, 700.0):
        pc, tensors, function, conditional = _made(form, 5, E, 2, 3, gap)
        x, order = torch.ones(2, 5, dtype = torch.long, device = DEV), list(range(5))
        with juice.decoder(pc, sum_external_params = tensors) as decoder:
            beam = decoder.beam(x, missing_mask = W._mask(x, []), target_vars = order, width = 12, branch = 4, step_function = function)
        for b in range(2):
            _check(beam, b, x[b:b + 1], order, 12, 4, conditional(b), tol = 4e-5 + 2e-7 * gap)


def test_priors_made_count_up_to_a_constant():
    """A function's priors 400 nats up in some rows and down in others: the same beam."""
    pc, tensors, function, conditional = _made("prior", 5, 1024, 1, 7, shift = 400.0)
    x, order = torch.zeros(1, 5, dtype = torch.long, device = DEV), list(range(5))
    with juice.decoder(pc, sum_external_params = tensors) as decoder:
        beam = decoder.beam(x, missing_mask = W._mask(x, []), target_vars = order, width = 31, branch = 4, step_function = function)
    _check(beam, 0, x, order, 31, 4, conditional(0), tol = 1e-4)


@pytest.mark.parametrize("form", ["plain", "prior", "terms"])
@pytest.mark.parametrize("E, C", [(48, 48), (208, 208), (0, 40)])
def test_fewer_values_allowed_than_offers(form, E, C):
    """One, two or no value allowed at some steps: what is missing is a row of -inf, of a value there is, and so is what continues it."""
    V, allow = 6, lambda *some: torch.isin(torch.arange(C, device = DEV), torch.tensor(some, dtype = torch.long, device = DEV))
    pc, nodes = P._chain(form, V, 32, E, C)
    if E:
        W._certain(pc, C)
    given, x, order = P._params(nodes, 1).get("sum_external_params"), torch.zeros(1, V, dtype = torch.long, device = DEV), list(range(V))
    for allowed in ([allow(3), None, allow(0, C - 1), None, allow(5), None], [None, allow(1, 2), allow(7), allow(), None, None]):
        with juice.decoder(pc, sum_external_params = given) as decoder:
            beam = decoder.beam(x, missing_mask = W._mask(x, []), target_vars = order, width = 20, branch = 8, allowed = allowed)
        far = _check(beam, 0, x, order, 20, 8, _asked(pc, [], order, _own(given, 0) if given else None), [torch.ones(C, dtype = torch.bool, device = DEV) if a is None else a for a in allowed])
        assert far > 0


def test_evidence_its_own_prior_rules_out():
    """An observed value whose prior is -inf: nothing goes on from it."""
    V, C = 5, 128
    pc, nodes = P._chain("prior", V, 32, C, C)
    W._certain(pc, C)
    given = P._params(nodes, 1)["sum_external_params"]
    emit = next(ns for ns in nodes if ns.scope.to_list() == [0] and ns.chs[0].chs[0].is_input())
    x = torch.full((1, V), 9, device = DEV)
    for ruled_out in (False, True):
        if ruled_out:
            given[emit] = (*given[emit][:-1], given[emit][-1].index_fill(1, x[0, :1], -float("inf")))
        with juice.decoder(pc, sum_external_params = given) as decoder:
            beam = decoder.beam(x, missing_mask = W._mask(x, [0]), target_vars = [1, 2, 3], width = 6, branch = 3)
        for t, n in enumerate(beam.rows):
            assert bool((torch.isinf(beam.logp[0, t, :n]) == ruled_out).all()), (ruled_out, t)

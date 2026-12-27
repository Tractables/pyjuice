"""
Many draws of a decoder session in one launch (`queries/decoder/walk.py`): the conditionals each variable was drawn from against
messages in float64 or the path kernels' answers along the same draws, and the draws against theirs from the same numbers -- forms of
the sums, sizes, directions, prompts, scores far apart, impossible evidence, other structures, parameters by row --; what the
session answers after it; lists longer than a launch holds; and `sample`'s frequencies.
"""

import importlib.util
import itertools
import math
import os
import random

import numpy as np
import pytest
import torch

import pyjuice as juice
import pyjuice.nodes.distributions as dists
from pyjuice.queries.decoder import session, walk

# (the path kernels' tests' circuits: loaded by path, its tests not collected again here)
_spec = importlib.util.spec_from_file_location(
    "_paths_test_helpers", os.path.join(os.path.dirname(os.path.abspath(__file__)), "paths_test.py"))
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)

pytestmark, DEV = P.pytestmark, P.DEV


def _certain(pc, C):
    """Every input node certain of a category, a group's nodes of 0, 1, ..: the kernels draw the node itself."""
    for layer in pc.input_layer_group:
        table = layer.params.data.view(-1, C)
        table.copy_(torch.eye(C, device = DEV).repeat(table.size(0) // C + 1, 1)[:table.size(0)])
    P._MADE.clear()
    return pc


def _mask(x, seen):
    miss = torch.ones(x.size(1), dtype = torch.bool, device = DEV)
    miss[list(seen)] = False
    return miss


def _walked(decoder, x, seen, order, rng):
    """`walk.draw` of the variables `order` given those `seen`, in as many launches as it takes -> the draws, every conditional."""
    paths, y, got = decoder._paths, x.clone(), []
    none = torch.zeros_like(x, dtype = torch.bool)
    while len(got) < len(order):
        some = walk.draw(paths, order[len(got):], y, none, rng[len(got):], keep = True)
        assert some, f"variable {order[len(got)]} is not served"
        got += some
    others = [v for v in range(x.size(1)) if v not in order]
    assert torch.equal(y[:, others], x[:, others])
    return y, got


def _as_of(decoder, x, seen, target, whole = True):
    """The session as of the evidence `seen`: a call for `target` having made what that takes -- or (not `whole`) for nothing observed,
    the evidence come after it, for the walk's first answer to take in."""
    if whole or not seen:
        decoder.conditional(x, missing_mask = _mask(x, seen), target_vars = [target])
    else:
        decoder.conditional(x, missing_mask = _mask(x, []), target_vars = [target])
        decoder._paths.observe(np.array(sorted(seen)), None)


def _one_by_one(decoder, y, order, rng):
    """The path kernels' conditionals of `order` along the draws y, and what they draw from the same numbers (None: otherwise)."""
    paths, none, out = decoder._paths, torch.zeros_like(y, dtype = torch.bool), []
    for t, n in zip(order, rng):
        probs, drawn = paths.conditional(t, y, none, rng = n)
        out.append((probs, drawn if paths._table(paths.shapes.target(t)) is None else None))
        paths.observe(np.array([t]), None)
    return out


def _numbers(order, seed = 0):
    gen = random.Random(seed)
    return [gen.getrandbits(62) for _ in order]


def _rows(given, batch, gen):
    """Parameters of one row as `batch` samples': the factors shared, the priors each its own."""
    return {ns: tuple(t if t.dim() == 3 else t.expand(batch, -1) + 0.5 * torch.randn(batch, t.size(1), device = DEV, generator = gen)
                      for t in ts) for ns, ts in given.items()}


@pytest.mark.parametrize("form", list(P.FORMS))
@pytest.mark.parametrize("H, E, C, certain", [(16, 0, 5, False), (64, 0, 300, False), (32, 16, 16, True), (64, 64, 64, True), (64, 512, 512, True), (16, 1024, 1024, True)])
@pytest.mark.parametrize("up", [False, True])
def test_the_path_kernels_answers_and_draws(form, H, E, C, certain, up):
    """The conditionals to rounding, the draws from the same numbers the same but where two tickets lie within that; then, the walk
    done with a part of the variables, the path kernels go on from what it left, and it from what they did."""
    V, gen = 7, torch.Generator(device = DEV).manual_seed(3)
    pc, nodes = P._chain(form, V, H, E, C, up)
    if certain:
        _certain(pc, C)
    for batch, seen in itertools.product((1, 3, 40), ([], [0], [2, 5])):
        given = _rows(P._params(nodes, 1)["sum_external_params"], batch, gen) if nodes else {}
        x = torch.randint(0, C, (batch, V), device = DEV, generator = gen)
        order = [t for t in (range(V - 1, -1, -1) if up else range(V)) if t not in seen]
        rng = _numbers(order, batch)
        with juice.decoder(pc, sum_external_params = given or None) as decoder:
            _as_of(decoder, x, seen, order[0], whole = batch == 40)
            y, got = _walked(decoder, x, seen, order, rng)
        with juice.decoder(pc, sum_external_params = given or None) as decoder:
            decoder.conditional(x, missing_mask = _mask(x, seen), target_vars = [order[0]])
            want = _one_by_one(decoder, y, order, rng)
        for t, g, (w, drawn) in zip(order, got, want):
            assert g.shape == w.shape and float((g - w).abs().max()) < 1.5e-5, (batch, seen, t)
            assert drawn is None or float((drawn == y[:, t]).float().mean()) > 0.97, (batch, seen, t)
        with juice.decoder(pc, sum_external_params = given or None) as decoder:
            decoder.conditional(x, missing_mask = _mask(x, seen), target_vars = [order[0]])
            z, first = _walked(decoder, x, seen, order[:2], rng[:2])
            z[:, order[2:]] = y[:, order[2:]]
            mixed = [p for p, _ in _one_by_one(decoder, z, order[2:3], rng[2:3])]
            z, last = _walked(decoder, z, seen, order[3:], rng[3:])
        if torch.equal(z, y):
            for t, g, w in zip(order, first + mixed + last, got):
                assert float((g - w).abs().max()) < 1.5e-5, (batch, seen, t)


@pytest.mark.parametrize("form, by", [("lowrank", "evidence"), ("rank_100", "evidence"), ("prior", "prior"), ("terms", "evidence"), ("terms", "prior")])
@pytest.mark.parametrize("H, E, C", [(64, 0, 40), (32, 32, 7), (64, 256, 256), (16, 1024, 1024)])
@pytest.mark.parametrize("up", [False, True])
def test_children_whose_scores_lie_far_apart(form, by, H, E, C, up):
    """Sums whose best child scores up to 700 bits over the ones the evidence, or the prior, leaves: float64's answers along the draws."""
    if E and E == C and by == "evidence":
        by = "one"
    gaps = P._GAPS if by != "prior" else P._GAPS[:1] + P._GAPS[-1:]
    for gap in gaps:
        batch = 3
        pc, nodes, given, hot = P._far_apart(form, by, H, E, C, up, [gap], batch)
        if E and E == C:
            _certain(pc, C)
        if by == "prior":
            for ns, ts in given.items():
                ts[-1][:, hot(ts[-1].size(1))] = -float("inf")
        x = torch.randint(1, C, (batch, 5), device = DEV)
        if E and E == C:
            x += (x % 7 == 0)                                    # (never a hot child's category)
            x.clamp_(max = C - 1)
            x[x % 7 == 0] = 1
        down = list(range(4, -1, -1)) if up else list(range(5))
        for seen in ([], down[:1], down[:3], [down[-1]], [down[0], down[4]], down[2:]):
            order = [t for t in down if t not in seen]
            with juice.decoder(pc, sum_external_params = given) as decoder:
                _as_of(decoder, x, seen, order[0], whole = False)
                y, got = _walked(decoder, x, seen, order, _numbers(order))
            every = {ns: tuple(t.expand(batch, *t.shape[1:]) if t.size(0) == 1 else t for t in ts) for ns, ts in given.items()}
            miss = _mask(x, seen).expand(batch, -1).clone()
            for t, g in zip(order, got):
                off = float((g.double() - P._exact(pc, nodes, every, y, miss, H, E, C, up)(t)).abs().max())
                assert off < 4e-6 + 5e-8 * gap, (gap, seen, t, off)
                miss[:, t] = False


@pytest.mark.parametrize("E, C, certain", [(0, 6, False), (32, 6, False), (128, 128, True)])
@pytest.mark.parametrize("up", [False, True])
def test_probabilities_of_zero(E, C, certain, up):
    """Transitions, emissions and Categoricals with zeros, priors of -inf: the queries' answers along the draws, which are never
    values of probability 0; and where a sample's evidence is impossible, zeros."""
    V, H, batch, gen = 5, 32, 12, torch.Generator(device = DEV).manual_seed(8)
    pc, nodes = P._chain("prior", V, H, E, C, up)
    pc = P._with_zeros(pc, nodes, C)
    if certain:
        _certain(pc, C)
    given = {ns: tuple(t if t.dim() == 2 else t[:1] for t in P._draw(ns, batch, gen)) for ns in nodes}
    for ts in given.values():
        ts[2][torch.rand(ts[2].shape, device = DEV, generator = gen) < 0.3] = -float("inf")
    x, dead, rows = torch.randint(0, C, (batch, V), device = DEV, generator = gen), 0, 0
    down = list(range(V - 1, -1, -1)) if up else list(range(V))
    every = {ns: tuple(t.expand(batch, *t.shape[1:]).contiguous() for t in ts) for ns, ts in given.items()}
    for seen in ([], down[:1], down[:2], down[3:]):
        order = [t for t in down if t not in seen]
        with juice.decoder(pc, sum_external_params = given) as decoder:
            _as_of(decoder, x, seen, order[0], whole = False)
            y, got = _walked(decoder, x, seen, order, _numbers(order))
        miss = _mask(x, seen).expand(batch, -1).clone()
        for t, g in zip(order, got):
            want = juice.queries.conditional(pc, data = y, missing_mask = miss, target_vars = [t], sum_external_params = every)[:, 0]
            alive = torch.isfinite(juice.queries.marginal(pc, data = y, missing_mask = miss, sum_external_params = every)[:, 0])
            assert torch.allclose(g[alive], want[alive], atol = 4e-6, rtol = 0.0), (seen, t, float((g - want)[alive].abs().max()))
            assert bool((g[~alive] == 0).all()) and bool((g.gather(1, y[:, t:t + 1])[alive] > 0).all())
            dead, rows = dead + int((~alive).sum()), rows + batch
            miss[:, t] = False
    assert 0 < dead < rows


@pytest.mark.parametrize("structure", ["hmm", "hmm_untied", "hclt", "hclt_wide"])
def test_other_structures(structure):
    """Trees and tied chains, any variables drawn in any order given any others, the rest left out: the queries' answers."""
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
    served = asked = 0
    for k in range(25):
        x, order = torch.randint(0, C, (4, V), device = DEV), gen.permutation(V).tolist()
        n = int(gen.integers(0, V - 1))
        seen, order = order[:n], order[n:n + int(gen.integers(2, V - n + 1))]
        with juice.decoder(pc) as decoder:
            _as_of(decoder, x, seen, order[0], whole = k % 2 == 0)
            y, none = x.clone(), torch.zeros_like(x, dtype = torch.bool)
            got = walk.draw(decoder._paths, order, y, none, _numbers(order, k), keep = True) or []
        served, asked = served + len(got), asked + len(order)
        miss = _mask(x, seen)
        for t, g in zip(order, got):
            want = juice.queries.conditional(pc, data = y, missing_mask = miss, target_vars = [t])[:, 0]
            assert float((g - want).abs().max()) < 5e-6, (k, seen, order, t, float((g - want).abs().max()))
            miss[t] = False
    assert served == asked, (served, asked)


def _kept(monkeypatch):
    """The conditionals `Decoder.sample`'s walks drew from, call after call."""
    real, got = walk.draw, []

    def draw(paths, order, x, miss, rng):
        some = real(paths, order, x, miss, rng, keep = True) or []
        got.extend(zip(order, some))
        return len(some)
    monkeypatch.setattr(walk, "draw", draw)
    return got


@pytest.mark.parametrize("E, C, certain", [(0, 30, False), (256, 256, True)])
def test_rows_selected_on_the_way(E, C, certain, monkeypatch):
    """A session whose samples continue rows of its last call -- the priors, the messages and the normalizers of before read through
    them --: the queries' answers for the rows' own parameters and evidence."""
    V, H, batch, gen = 8, 32, 9, torch.Generator(device = DEV).manual_seed(5)
    pc, nodes = P._chain("prior", V, H, E, C)
    if certain:
        _certain(pc, C)
    given, got = _rows(P._params(nodes, 1)["sum_external_params"], batch, gen), _kept(monkeypatch)
    for k, (first, then) in enumerate((([0], [1]), ([0, 1], [2, 5]), ([6, 7], []), ([3], [0, 7]))):
        x, pick = torch.randint(0, C, (batch, V), device = DEV, generator = gen), torch.randint(0, batch, (batch,), device = DEV, generator = gen)
        with juice.decoder(pc, sum_external_params = given) as decoder:
            for t in (V - 1, 0, 4):                              # (messages and normalizers of many groups, at the old rows)
                if t not in first:
                    decoder.conditional(x, missing_mask = _mask(x, first), target_vars = [t])
            decoder.select(pick)
            x = x[pick]
            seen = sorted(first + then)
            got.clear()
            y = decoder.sample(x, missing_mask = _mask(x, seen), changed_vars = then)
        own = {ns: tuple(t.expand(batch, *t.shape[1:]).contiguous() if t.dim() == 3 else t[pick] for t in ts) for ns, ts in given.items()}
        miss = _mask(x, seen)
        assert len(got) == V - len(seen) and torch.equal(y[:, seen], x[:, seen])
        for t, g in got:
            want = juice.queries.conditional(pc, data = y, missing_mask = miss, target_vars = [t], sum_external_params = own)[:, 0]
            assert float((g - want).abs().max()) < 1e-5, (k, t, float((g - want).abs().max()))
            miss[t] = False


def test_rows_of_a_tree_selected_on_the_way(monkeypatch):
    """... of a tree: insides beside a branch and outsides above it, made before the rows were selected."""
    V, C, batch = 15, 6, 9
    torch.manual_seed(1)
    x = torch.randint(0, C, (4000, V))
    for v in range(1, V):                                        # (a binary tree: v's value mostly its parent's)
        x[:, v] = torch.where(torch.rand(4000) < 0.8, x[:, (v - 1) // 2], x[:, v])
    ns = juice.structures.HCLT(x.float().to(DEV), num_latents = 16, input_dist = dists.Categorical(num_cats = C))
    ns.init_parameters(perturbation = 2.0)
    pc, got, gen = juice.compile(ns, verbose = False, precision = "fp32").to(DEV), _kept(monkeypatch), np.random.default_rng(3)
    for k in range(20):
        x, pick = torch.randint(0, C, (batch, V), device = DEV), torch.from_numpy(gen.integers(0, batch, batch)).to(DEV)
        order = gen.permutation(V).tolist()
        first, then = order[:int(gen.integers(1, 7))], order[7:7 + int(gen.integers(0, 3))]
        with juice.decoder(pc) as decoder:
            for t in order[10:]:
                decoder.conditional(x, missing_mask = _mask(x, first), target_vars = [t])
            decoder.select(pick)
            x, seen = x[pick], sorted(first + then)
            got.clear()
            y, miss = decoder.sample(x, missing_mask = _mask(x, seen), changed_vars = then), _mask(x, seen)
        assert len(got) == V - len(seen)
        for t, g in got:
            want = juice.queries.conditional(pc, data = y, missing_mask = miss, target_vars = [t])[:, 0]
            assert float((g - want).abs().max()) < 5e-6, (k, t, float((g - want).abs().max()))
            miss[t] = False


@pytest.mark.parametrize("E", [0, 32, 128])
def test_products_of_other_pairings(E):
    """Products that pair the latent's nodes with those of some variables out of order: these observed, what they leave beside a step
    read through the pairing. The queries' answers for the others."""
    V, H, C, other = 6, 32, 16 if not E else E, [1, 3, 4]
    torch.manual_seed(5)
    with juice.set_block_size(1):
        below = None
        for t in range(V - 1, -1, -1):
            leaf = P.inputs(t, num_node_blocks = E or H, dist = dists.Categorical(num_cats = C))
            emit = P.summate(P.multiply(leaf), num_node_blocks = H) if E else leaf
            pairs = [torch.randperm(H) if t in other else torch.arange(H)] + ([] if below is None else [torch.arange(H)])
            here = P.multiply(*([emit] if below is None else [emit, below]), edge_ids = torch.stack(pairs, 1), sparse_edges = True)
            below = P.summate(here, num_node_blocks = H) if t else None
        root = P.summate(here, num_node_blocks = 1)
    root.init_parameters(perturbation = 2.0)
    pc = juice.compile(root, verbose = False, precision = "fp32").to(DEV)
    if E:
        _certain(pc, C)
    gen = np.random.default_rng(1)
    for k in range(12):
        x, order = torch.randint(0, C, (3, V), device = DEV), gen.permutation([0, 2, 5]).tolist()
        n = k % 2
        seen, order = other + order[:n], order[n:]
        with juice.decoder(pc) as decoder:
            decoder.conditional(x, missing_mask = _mask(x, []), target_vars = [order[0]])
            decoder._paths.observe(np.array(sorted(seen), dtype = np.int64), None)
            y, got = _walked(decoder, x, seen, order, _numbers(order, k))
        miss = _mask(x, seen)
        for t, g in zip(order, got):
            want = juice.queries.conditional(pc, data = y, missing_mask = miss, target_vars = [t])[:, 0]
            assert float((g - want).abs().max()) < 5e-6, (k, seen, order, t)
            miss[t] = False


def test_a_latent_of_many_neighbours():
    """A star: ten branches of two variables under one latent, more insides beside a step than an answer keeps at hand."""
    V, H, C = 21, 16, 6
    torch.manual_seed(6)
    with juice.set_block_size(8):
        cat, branches = lambda: dists.Categorical(num_cats = C), []
        for k in range(10):
            leaf = P.summate(P.multiply(P.inputs(2 * k + 2, num_node_blocks = 2, dist = cat())), num_node_blocks = 2)
            branches.append(P.summate(P.multiply(P.inputs(2 * k + 1, num_node_blocks = 2, dist = cat()), leaf), num_node_blocks = 2))
        root = P.summate(P.multiply(P.inputs(0, num_node_blocks = 2, dist = cat()), *branches), num_node_blocks = 1, block_size = 1)
    root.init_parameters(perturbation = 2.0)
    pc, gen = juice.compile(root, verbose = False, precision = "fp32").to(DEV), np.random.default_rng(2)
    for k in range(12):
        x, order = torch.randint(0, C, (3, V), device = DEV), gen.permutation(V).tolist()
        n = [0, 18, 12, 5][k % 4]
        seen, order = order[:n], order[n:]
        with juice.decoder(pc) as decoder:
            decoder.conditional(x, missing_mask = _mask(x, []), target_vars = [order[0]])
            decoder._paths.observe(np.array(sorted(seen), dtype = np.int64), None)
            y, got = _walked(decoder, x, seen, order, _numbers(order, k))
        miss = _mask(x, seen)
        for t, g in zip(order, got):
            want = juice.queries.conditional(pc, data = y, missing_mask = miss, target_vars = [t])[:, 0]
            assert float((g - want).abs().max()) < 5e-6, (k, seen, order, t)
            miss[t] = False


def test_more_than_a_launch_holds(monkeypatch):
    """70 variables and 300 samples: launches of up to 32 and 128, the draws those of one launch a variable from the same numbers."""
    V, H, E, C, batch = 70, 32, 128, 128, 300
    pc, nodes = P._chain("prior", V, H, E, C)
    _certain(pc, C)
    given = _rows(P._params(nodes, 1)["sum_external_params"], batch, torch.Generator(device = DEV).manual_seed(2))
    monkeypatch.setattr(session, "_IN_TURN_SAMPLES", 1 << 20)     # (without the walk: one by one all the same)
    launches, real, out = [], walk.draw, []
    monkeypatch.setattr(walk, "draw", lambda *args, **kwargs: launches.append(real(*args, **kwargs)) or launches[-1])
    x = torch.randint(0, C, (batch, V), device = DEV)
    miss = _mask(x, [3, 4])
    with juice.decoder(pc, sum_external_params = given) as decoder:
        for on in (True, False):
            monkeypatch.setattr(walk, "ENABLED", on)
            random.seed(11)
            out.append(decoder.sample(x, missing_mask = miss))
    assert launches[:3] == [32, 32, 4] and torch.equal(out[0][:, [3, 4]], x[:, [3, 4]])
    assert float((out[0] == out[1]).all(1).float().mean()) > 0.99


@pytest.mark.parametrize("E, C, certain", [(0, 4, False), (16, 16, True)])
def test_a_draw_of_some_variables(E, C, certain, monkeypatch):
    """`sample(target_vars = [several])`: 400,000 draws of two variables with others missing, the pair's frequencies within 4.5
    standard errors of their probabilities given the evidence alone; every other variable as it was given."""
    V, batch, rounds = 6, 4000, 100
    pc, nodes = P._chain("prior", V, 16, E, C)
    if certain:
        _certain(pc, C)
    monkeypatch.setattr(walk, "SAMPLES", 1 << 20)
    drawn, real = [], walk.draw
    monkeypatch.setattr(walk, "draw", lambda *args, **kwargs: drawn.append(real(*args, **kwargs)) or drawn[-1])
    given = P._params(nodes, 1)["sum_external_params"]
    x = torch.randint(0, C, (1, V), device = DEV).repeat(batch, 1)
    miss, seen = _mask(x, [3]), torch.zeros(C * C, device = DEV)
    random.seed(5)
    with juice.decoder(pc, sum_external_params = given) as decoder:
        for _ in range(rounds):
            s = decoder.sample(x, missing_mask = miss, target_vars = [4, 1])
            assert torch.equal(s[:, [0, 2, 3, 5]], x[:, [0, 2, 3, 5]])
            seen += torch.bincount(s[:, 1] * C + s[:, 4], minlength = C * C)
    assert drawn == [2] * rounds
    pairs = torch.cartesian_prod(torch.arange(C, device = DEV), torch.arange(C, device = DEV))
    full = x[:1].repeat(C * C, 1)
    full[:, [1, 4]] = pairs
    every = {ns: tuple(t.expand(C * C, *t.shape[1:]).contiguous() for t in ts) for ns, ts in given.items()}
    p = torch.softmax(juice.queries.marginal(pc, data = full, missing_mask = _mask(x, [1, 3, 4]), sum_external_params = every)[:, 0].double(), 0)
    n = batch * rounds
    z = (seen.double() - n * p) / (n * p * (1 - p)).sqrt()
    assert float(z[n * p > 20].abs().max()) < 4.5, float(z[n * p > 20].abs().max())


def test_a_draw_leaves_the_session_its_evidence(monkeypatch):
    """After draws the session answers for the evidence it was given: what was computed with the values drawn is not read again."""
    V, E, C, batch = 8, 128, 128, 5
    pc, nodes = P._chain("prior", V, 32, E, C)
    _certain(pc, C)
    given = _rows(P._params(nodes, 1)["sum_external_params"], batch, torch.Generator(device = DEV).manual_seed(4))
    every = {ns: tuple(t.expand(batch, *t.shape[1:]).contiguous() for t in ts) for ns, ts in given.items()}
    drawn, real, x = [], walk.draw, torch.randint(0, C, (batch, V), device = DEV)
    monkeypatch.setattr(walk, "draw", lambda *args, **kwargs: drawn.append(real(*args, **kwargs)) or drawn[-1])
    with juice.decoder(pc, sum_external_params = given) as decoder:
        for seen, targets in (([0, 1], None), ([0, 1, 2], [3, 4]), ([], None), ([5], [6, 7, 2])):
            miss = _mask(x, seen)
            s = decoder.sample(x, missing_mask = miss, target_vars = targets)
            left = [v for v in range(V) if v in seen or (targets is not None and v not in targets)]
            assert torch.equal(s[:, left], x[:, left])
            for t in [v for v in range(V) if v not in seen][:3]:
                got = decoder.conditional(x, missing_mask = miss, target_vars = [t], changed_vars = [])
                want = juice.queries.conditional(pc, data = x, missing_mask = miss, target_vars = [t], sum_external_params = every)
                assert torch.allclose(got, want, atol = 5e-6, rtol = 0.0), (seen, targets, t)
    assert drawn == [6, 2, 8, 3]


def test_the_order_goes_branch_by_branch():
    """A tree's variables: each before those below it, a branch whole before the next, the largest last."""
    torch.manual_seed(2)
    pc = juice.compile(juice.structures.HCLT(torch.randint(0, 5, (200, 20)).float(), num_latents = 16, input_dist = dists.Categorical(num_cats = 5)),
                       verbose = False, precision = "fp32").to(DEV)
    x = torch.zeros(1, 20, dtype = torch.long, device = DEV)
    with juice.decoder(pc) as decoder:
        decoder.conditional(x, missing_mask = _mask(x, []), target_vars = [0])
        shapes, gen = decoder._paths.shapes, np.random.default_rng(0)
        under = {v: [] for v in range(20)}                       # the sums over each variable, the nearest first
        for v in range(20):
            g = shapes.target(v).g
            while (g := shapes.above(g)) is not None:
                under[v].append(g)
        for _ in range(20):
            wanted = gen.random(20) < 0.7
            order = shapes.order(wanted)
            assert sorted(order) == np.flatnonzero(wanted).tolist()
            for g in {g for v in order for g in under[v]}:
                at = [k for k, v in enumerate(order) if g in under[v]]
                assert at == list(range(at[0], at[-1] + 1))      # (what is under a sum: one after the other)


def test_the_samples_own_factors_are_drawn_one_by_one(monkeypatch):
    """Low-rank factors of a row a sample: not the walk's; `sample` draws all the same."""
    V, C, batch = 5, 7, 4
    pc, nodes = P._chain("lowrank", V, 32, 0, C)
    monkeypatch.setattr(session, "_IN_TURN_LAYERS", 0)
    drawn, real, count = [], walk.draw, P._served(monkeypatch)
    monkeypatch.setattr(walk, "draw", lambda *args, **kwargs: drawn.append(real(*args, **kwargs)) or drawn[-1])
    x = torch.randint(0, C, (batch, V), device = DEV)
    with juice.decoder(pc, **P._params(nodes, batch)) as decoder:
        s = decoder.sample(x, missing_mask = _mask(x, [2]))
    assert set(drawn) == {0} and count["served"] == V - 1 and torch.equal(s[:, 2], x[:, 2])
    assert math.isfinite(float(juice.queries.marginal(pc, data = s, **P._params(nodes, batch)).sum()))

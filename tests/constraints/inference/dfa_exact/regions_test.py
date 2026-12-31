"""
Any circuit's questions region by region (``queries/regions.py``, ``kernels/c/regions.cuh``): against exact float64 sums and the passes over the layers, for
trees of intervals of any shape, sessions of questions of any kind, values far apart or 0, and what the kernels leave to the passes.
"""

import pytest
import torch

import pyjuice as juice
import pyjuice.constraints as jc
import pyjuice.nodes.distributions as dists
from pyjuice.constraints.inference.dfa_exact.kernels.c import get_prefix_module
from pyjuice.constraints.inference.dfa_exact.queries import prefix, regions
from pyjuice.nodes import inputs, multiply, summate

from .conftest import opened
from .prefix_test import DEV, INF, close, random_automaton, strings
from .strong_check_test import Float64Reference
from .sweep_test import questions

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU")


# -------------------------------------------------------------------------------------------------
# Circuits
# -------------------------------------------------------------------------------------------------

def compiled(root, seed, perturbation = 3.0):
    torch.manual_seed(seed)
    root.init_parameters(perturbation = perturbation)
    return juice.compile(root, verbose = False, precision = "fp32").to(DEV)


def leaf(t, H, V, block):
    return inputs(t, num_node_blocks = H // block, dist = dists.Categorical(num_cats = V))


def halves(n, H, V, block = 4, seed = 0, over = True, sizes = None):
    """A binary tree: a sum over every interval, over the product of its halves' (``over``: over a variable's input too). ``sizes(i, j)``: an interval's latents (``H``)."""
    of = sizes or (lambda i, j: H)
    with juice.set_block_size(block):
        def node(i, j, N):
            if j == i + 1:
                x = leaf(i, N, V, block)
                return summate(multiply(x), num_node_blocks = N // block) if over else x
            m, K = (i + j) // 2, of(i, j)
            return summate(multiply(node(i, m, K), node(m, j, K)), num_node_blocks = N // block)
        m, K = n // 2, of(0, n)
        root = summate(multiply(node(0, m, K), node(m, n, K)), num_node_blocks = 1, block_size = 1)
    return compiled(root, seed)


def around(n, H, V, block = 4, seed = 0):
    """A tree of products of up to three: a variable in the middle of every interval, and the sums over what is left and right of it."""
    with juice.set_block_size(block):
        def node(i, j, top = False):
            m, parts = (i + j) // 2, []
            parts = ([node(i, m)] if m > i else []) + [leaf(m, H, V, block)] + ([node(m + 1, j)] if j > m + 1 else [])
            return summate(multiply(*parts), num_node_blocks = 1 if top else H // block, **(dict(block_size = 1) if top else {}))
        root = node(0, n, True)
    return compiled(root, seed)


def four(H, V, block = 4, seed = 0):
    """Products of four and of three children, listed out of order, that share what they fold."""
    with juice.set_block_size(block):
        x = [leaf(t, H, V, block) for t in range(6)]
        s = lambda *of: summate(multiply(*of), num_node_blocks = H // block)
        a, b = s(x[0], x[1]), s(x[3], x[4])
        root = summate(multiply(b, a, x[5], x[2]), multiply(x[2], a, s(x[4], x[3], x[5])), multiply(s(x[2], b), a, x[5]), num_node_blocks = 1, block_size = 1)
    return compiled(root, seed)


def pd(n, H, V, seed = 0, **options):
    torch.manual_seed(seed)
    return compiled(juice.structures.PD(data_shape = (n,), num_latents = H, split_intervals = 1, input_node_params = {"num_cats": V}, **options), seed)


def left_to_right(n, H, V, seed = 0):
    """A sum over every prefix, each over the last one's times the next variable: a chain the other way round."""
    with juice.set_block_size(4):
        pre = summate(multiply(leaf(0, H, V, 4)), num_node_blocks = H // 4)
        for t in range(1, n):
            here = multiply(pre, leaf(t, H, V, 4))
            pre = summate(here, num_node_blocks = H // 4) if t < n - 1 else summate(here, num_node_blocks = 1, block_size = 1)
    return compiled(pre, seed)


CIRCUITS = {
    "halves": lambda s: halves(8, 16, 30, seed = s),
    "halves of inputs": lambda s: halves(7, 32, 30, block = 8, seed = s, over = False),
    "sizes": lambda s: halves(9, 0, 30, seed = s, sizes = lambda i, j: [4, 24, 8, 12, 64][(3 * i + j) % 5]),
    "around": lambda s: around(9, 16, 30, seed = s),
    "four": lambda s: four(8, 30, seed = s),
    "intervals": lambda s: pd(7, 16, 30, seed = s),
    "many intervals": lambda s: pd(10, 8, 30, seed = s, block_size = 4),
    "shared products": lambda s: pd(6, 8, 30, seed = s, block_size = 2, structure_type = "prod_dominated", max_prod_block_conns = 2),
    "left to right": lambda s: left_to_right(7, 16, 30, seed = s),
    "two": lambda s: halves(2, 8, 30, seed = s),
    "wide": lambda s: halves(5, 256, 30, block = 32, seed = s),
}


def ask(d, ref, x, missing, targets, tol = 2e-5, few = None):
    """One question of a session against the reference: the rows, the log marginal, and those of ``few`` candidates."""
    if targets is None:
        close(d.marginal(x, missing), ref.inside(x.to(DEV), missing.to(DEV)).view(-1), tol)
        return
    total, all_rows = ref.conditionals(x.to(DEV), missing)
    want = all_rows[targets[missing].to(all_rows.device)]
    rows, logz = d.conditional(x, missing, targets = targets, return_log_marginal = True)
    of = targets.nonzero().tolist()
    each = total[[b for b, _ in of]]
    size = each.abs().clamp(max = 1e4)[:, None]
    close(rows, want, tol, size = size)
    close(logz, each if logz.numel() == len(of) else total, tol)
    if few is not None:
        some, V = d.conditional(x, missing, targets = targets, candidates = few), rows.size(1)
        pick = torch.stack([few.expand(x.size(0), few.size(-1))[b] if few.dim() < 3 else few[b, t] for b, t in of]).to(DEV).long()
        pick = torch.where((pick >= 0) & (pick < V), pick, -1)
        close(some, torch.where(pick < 0, -INF, want.gather(1, pick.clamp(min = 0))), tol, size = size)


# -------------------------------------------------------------------------------------------------
# The answers
# -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("circuit", list(CIRCUITS))
def test_random_questions(circuit, seed, monkeypatch):
    """Sessions of questions of every kind, the samples' evidence and targets their own."""
    monkeypatch.setattr(prefix, "SCORE_MOST", -1 if seed == 3 else 1 << 60)
    pc = CIRCUITS[circuit](seed)
    n, V = pc.num_vars, 30
    dfa = random_automaton(V, [5, 9, 12, 20][seed], [4, 9, 16, 30][seed], [17, 11, 12, 13][seed], dead = [0.3, 0.1, 0.4, 0.2][seed], initial = [0, 3, 0, 5][seed])
    ref, g = Float64Reference(pc, dfa, n), torch.Generator().manual_seed(seed)
    with jc.compile(dfa, pc).decoder(precision = "fp32") as d:
        for q, (x, missing, targets) in enumerate(questions(dfa, n, [1, 4, 7, 3][seed], 14, seed + 10)):
            few = torch.randint(-1, V + 3, [(11,), (x.size(0), 5), (x.size(0), n, 37)][q % 3], generator = g)
            ask(d, ref, x, missing, targets, few = few)
            assert not d._passes


@pytest.mark.parametrize("circuit", ["halves", "sizes", "around", "four", "intervals", "wide"])
@pytest.mark.parametrize("zeros, far", [(0.6, False), (0.9, False), (0.7, True)])
def test_exact_zeros(circuit, zeros, far):
    """Parameters and probabilities of tokens that are 0, most of them: what no way leads to is impossible, not improbable -- also beside numbers a hundred bits under the others (``far``)."""
    pc, g = CIRCUITS[circuit](5), torch.Generator(device = DEV).manual_seed(5)
    with torch.no_grad():
        for p, small in [(pc.params, 60.0)] + [(layer.params, 70.0) for layer in pc.input_layer_group]:
            p[torch.rand(p.shape, device = DEV, generator = g) < zeros] = 0.0
            p[torch.rand(p.shape, device = DEV, generator = g) < (0.3 if far else 0.0)] *= 2.0 ** -small
    dfa = random_automaton(30, 8, 6, 9, dead = 0.1)
    ref = Float64Reference(pc, dfa, pc.num_vars)
    with jc.compile(dfa, pc).decoder(precision = "fp32") as d:
        for x, missing, targets in questions(dfa, pc.num_vars, 4, 12, 11):
            ask(d, ref, x, missing, targets)
            assert not d._passes


@pytest.mark.parametrize("circuit", ["halves", "halves of inputs", "around", "four", "intervals", "wide"])
@pytest.mark.parametrize("gap", [40.0, 75.0, 100.0])
def test_kinds_far_apart(circuit, gap):
    """Nodes of two kinds, side by side, that never meet but at the root, those of odd numbers behind by ``gap`` bits a token: far under the numbers beside them, and all there is where a token comes that the
    others lack."""
    pc = CIRCUITS[circuit](3)
    with torch.no_grad():
        for ns in {ns.get_source_ns() for ns in pc.root_ns if ns.is_sum() and ns.num_nodes > 1}:
            a, b = ns._param_range
            child, node = (torch.arange(k, device = DEV) % 2 for k in (ns.ch_block_size, ns.block_size))
            pc.params[a:b].view(-1, ns.ch_block_size, ns.block_size).mul_(child[:, None] == node)
        for layer in pc.input_layer_group:
            for ns in layer.nodes:
                a, b = ns._param_range
                p = layer.params[a:b].view(-1, 30)
                p[1::2] *= 2.0 ** -gap
                p[::2, 7] = 0.0
    n, dfa = pc.num_vars, random_automaton(30, 6, 5, 2, dead = 0.0)
    ref, g = Float64Reference(pc, dfa, n), torch.Generator().manual_seed(0)
    x = torch.randint(0, 7, (5, n), generator = g)
    x[0, -1] = x[1, n // 2] = x[2, 0] = 7
    with jc.compile(dfa, pc).decoder(precision = "fp32") as d:
        for order in (range(n), torch.randperm(n, generator = g).tolist()):
            missing = torch.ones(5, n, dtype = torch.bool)
            for p in order:
                ask(d, ref, x, missing, missing.clone())
                assert not d._passes
                missing[:, p] = False
            ask(d, ref, x, missing, None)
            total = ref.inside(x.to(DEV), missing.to(DEV)).view(-1)
            assert float(total[:3].max()) < -gap / 1.5 and torch.isfinite(total[:3]).any()


@pytest.mark.parametrize("precision", ["bf16", "tf32", "fp32"])
@pytest.mark.parametrize("circuit", [lambda: pd(9, 32, 200), lambda: halves(12, 64, 200, block = 16), lambda: around(13, 32, 200, block = 8)])
def test_as_the_passes(circuit, precision, monkeypatch):
    """What the passes over the layers say, whichever answers."""
    pc = circuit()
    n, V = pc.num_vars, 200
    dfa = random_automaton(V, 20, 12, 3)
    cc, asked, out = jc.compile(dfa, pc), list(questions(dfa, n, 6, 16, 5)), []
    for on in (True, False):
        monkeypatch.setattr(regions, "ENABLED", on)
        with cc.decoder(precision = precision) as d:
            out.append([d.marginal(x, m) if t is None else d.conditional(x, m, targets = t, return_log_marginal = True) for x, m, t in asked])
            assert d._passes != on
    for a, b in zip(*out):
        for u, v in zip(*[(w,) if torch.is_tensor(w) else w for w in (a, b)]):
            assert torch.equal(torch.isfinite(u), torch.isfinite(v))
            on = torch.isfinite(u)
            assert float((u[on] - v[on]).abs().max()) < (1e-4 if precision == "fp32" else 6e-3)


def test_what_is_made_again():
    """A question asked again makes nothing, one whose evidence changed in one variable what stands inside the regions over it and beside the others, and what nothing is observed of, inside a region
    or beside it, is made once a session."""
    pc = halves(8, 16, 30)
    dfa = random_automaton(30, 6, 5, 2, dead = 0.0)
    ref, x = Float64Reference(pc, dfa, 8), strings(dfa, 1, 8, 3)
    with jc.compile(dfa, pc).decoder(precision = "fp32") as d:
        def asked(missing, targets):
            ask(d, ref, x, missing, targets)
            return d._sweep.sweep.levels
        none = torch.ones(1, 8, dtype = torch.bool)
        only = lambda t: (torch.arange(8) == t)[None]
        assert asked(none, only(0)) > 0
        assert asked(none, only(0)) == 0
        some = none.clone()
        some[0, 7] = False
        assert asked(some, only(0)) == 8                                # (inside x7, [7, 8), [6, 8), [4, 8), then beside [0, 4), [0, 2), [0, 1), x0)
        assert asked(some, only(0)) == 0
        assert asked(some, only(1)) == 4                                # (inside x0, [0, 1), which nothing took yet; beside [1, 2), x1)
        assert asked(some, only(0)) == asked(some, only(1)) == 0
        assert asked(none, only(0)) == 0                                # (what stands beside a region with nothing observed there is made once a session, too)
        assert asked(none, only(7)) == 6                                # (inside [0, 2), [0, 4), which nothing took yet; beside [4, 8), [6, 8), [7, 8), x7)
        assert asked(none, only(7)) == 0
        assert asked(some, only(4)) == 6                                # (inside x7, [7, 8), [6, 8), and beside [4, 8) at once; then beside [4, 6), [4, 5), x4)


def test_what_is_kept_of_a_sample():
    """The values of the pairs of columns it can be at: a few in a session that decodes, whatever the automaton, beside those with nothing observed, every sample's; of more pairs than there was room for they
    go elsewhere, and what is there goes along where that takes a larger block."""
    pc, dfa = halves(8, 16, 30), random_automaton(30, 40, 12, 3, dead = 0.0)
    ref, cc, taken = Float64Reference(pc, dfa, 8), jc.compile(dfa, pc), []
    x = strings(dfa, 40, 8, 1)
    for B in (1, 40):
        with cc.decoder(precision = "fp32") as d:
            for p in range(8):
                ask(d, ref, x[:B], (torch.arange(8) >= p)[None].expand(B, 8), (torch.arange(8) == p)[None].expand(B, 8))
                assert not d._passes
            taken.append(d._sweep.sweep.units[0])
    assert (taken[1] - taken[0]) / 39 < 15 * 2 * 40 ** 2 / 100           # (a hundredth of all pairs, 40 by 40 of a unit each, inside 15 regions and beside them)
    moved = left = False
    for seed in range(3):
        with cc.decoder(precision = "fp32") as d:
            last = (0, 0, 0)
            for x, missing, targets in questions(dfa, 8, 5, 25, seed, change = 0.1, others = False):
                ask(d, ref, x, missing, targets)
                now = d._sweep.sweep.units
                assert not d._passes and now[1] <= now[0] <= now[2]
                moved, left, last = moved or last[0] > 0 and now[2] > last[2], left or now[1] > 0, now
    assert moved and left


@pytest.mark.parametrize("circuit", ["halves", "intervals", "around"])
@pytest.mark.parametrize("states, classes", [(64, 6), (65, 3), (130, 5), (250, 4)])
def test_many_columns(circuit, states, classes):
    """Automata whose columns take several words of bits, of which few pairs are joined by the strings of a small region and all by a large one's."""
    pc = CIRCUITS[circuit](1)
    n, dfa = pc.num_vars, random_automaton(30, states, classes, states, dead = 0.05)
    ref, cc = Float64Reference(pc, dfa, n), jc.compile(dfa, pc)
    assert cc.backend.max_width > states * 3 // 4
    with cc.decoder(precision = "fp32") as d:
        for x, missing, targets in questions(dfa, n, 5, 8, states):
            ask(d, ref, x, missing, targets)
            assert not d._passes


def test_samples_alike():
    """Samples that observe and ask for the same variables are made together, a step's rows of several; one that differs in what it observes, asks for or had before goes its own way, and comes back."""
    pc, dfa, B, n = halves(8, 16, 30), random_automaton(30, 14, 6, 4, dead = 0.1), 20, 8
    ref, cc, x = Float64Reference(pc, dfa, n), jc.compile(dfa, pc), strings(dfa, 20, n, 4)
    order, y = [3, 6, 0, 5, 1, 7, 2, 4], strings(dfa, 20, n, 5)
    with cc.decoder(precision = "fp32") as d:
        def asked(x, missing, targets):
            ask(d, ref, x, missing, targets)
            assert not d._passes
            return d._sweep.sweep.made
        def one(p):
            return (torch.arange(n) == p)[None].expand(B, n)
        missing = torch.ones(B, n, dtype = torch.bool)
        for p in order[:4]:
            work, all_ = asked(x, missing.clone(), one(p))
            missing[:, p] = False
        assert all_ == work * B > 0                                     # (every one's together)
        x[7], own = y[7], missing.clone()                               # another string
        asked(x, own.clone(), one(1))
        own[3, 0], own[4, 1] = True, False                              # one variable fewer, and one more
        targets = one(7).clone()
        targets[9] = own[9]                                             # all of its variables
        work, all_ = asked(x, own.clone(), targets)
        assert work < all_ < work * B
        asked(x, missing.clone(), one(7))                               # as the others again
        assert asked(x, missing.clone(), one(7)) == [0, 0]
        for p in order[4:]:
            asked(x, missing.clone(), one(p))
            missing[:, p] = False


@pytest.mark.parametrize("make, S", [(lambda: halves(8, 8, 30, seed = 0), 60), (lambda: around(8, 8, 30, seed = 0), 30), (lambda: around(8, 8, 30, seed = 1), 60), (lambda: pd(7, 8, 30, seed = 1), 60)])
def test_evidence_that_changes_at_one_variable(make, S):
    """Another token, one more or one fewer, for every sample at one place: the columns on one side of a region are others then and those on the other are not, and what is kept of it holds for the columns it was made for alone. What a
    session that has kept nothing says."""
    pc, dfa, B, g = make(), random_automaton(30, S, 8, 0, dead = 0.5), 32, torch.Generator().manual_seed(0)
    n, rows, (cc, fresh) = pc.num_vars, torch.arange(B), [jc.compile(dfa, pc) for _ in range(2)]
    x, pool, missing = strings(dfa, B, n, 0), [strings(dfa, B, n, 100 * k) for k in range(1, 6)], torch.rand(B, n, generator = g) < 0.6
    with cc.decoder(precision = "fp32") as d:
        for q in range(40):
            t, how, new = torch.randint(0, n, (B,), generator = g), torch.randint(0, 3, (B,), generator = g), pool[int(torch.randint(0, 5, (), generator = g))]
            missing[rows, t] = torch.where(how == 0, ~missing[rows, t], False)
            x[rows[how > 0], t[how > 0]] = new[rows[how > 0], t[how > 0]]
            targets = torch.zeros_like(missing)
            for b in rows[missing.any(1)].tolist():
                left = missing[b].nonzero()[:, 0]
                targets[b, left[q % len(left)]] = True
            with fresh.decoder(precision = "fp32") as e:
                want = e.marginal(x, missing), e.conditional(x, missing, targets = targets)
                assert not e._passes
            close(d.marginal(x, missing), want[0].double())
            close(d.conditional(x, missing, targets = targets), want[1].double())
            assert not d._passes


@pytest.mark.parametrize("columns", [256, 0])
@pytest.mark.parametrize("make", [lambda: halves(8, 16, 30, seed = 1), lambda: pd(6, 8, 30, seed = 1)])
def test_another_number_of_samples(make, columns, monkeypatch):
    """The values with nothing observed stay where they are when the samples are more, or fewer, than before: none of them is made again, and what the samples' own are made of is right -- when the block grows, too, or was
    let go of but for them."""
    from pyjuice.constraints.inference.dfa_exact.queries import regions
    monkeypatch.setattr(regions, "COLUMNS", columns)
    pc = make()
    n = pc.num_vars
    dfa = random_automaton(30, 9, 9, 11, dead = 0.1)
    ref, cc = Float64Reference(pc, dfa, n), jc.compile(dfa, pc)
    none = torch.arange(n)[None] >= 0
    with cc.decoder(precision = "fp32") as d:
        ask(d, ref, strings(dfa, 1, n, 0), none, none)
        regions_made, x = d._sweep.sweep.made[0], strings(dfa, 40, n, 1)
        assert regions_made > n
        for k, B in enumerate((3, 1, 40, 2, 17, 17, 1)):
            miss = none.expand(B, n)
            ask(d, ref, x[:B], miss, miss)                              # (every variable of samples that observe nothing)
            assert d._sweep.sweep.made[0] == 0, (k, B)
            some = torch.rand(B, n, generator = torch.Generator().manual_seed(k)) < 0.6
            some[:, k % n] = True
            ask(d, ref, x[:B], some, some)
            if k % 3 == 2:
                d._sweep.rest()
            assert not d._passes


def test_many_samples():
    """More rows and targets than there are blocks for them."""
    pc = halves(6, 16, 30)
    dfa = random_automaton(30, 14, 12, 5, dead = 0.1)
    ref = Float64Reference(pc, dfa, 6)
    with jc.compile(dfa, pc).decoder(precision = "fp32") as d:
        for x, missing, targets in questions(dfa, 6, 120, 5, 3, others = False):
            ask(d, ref, x, missing, targets)
            assert not d._passes


def test_what_the_passes_answer(monkeypatch):
    """A question that takes more memory than the session may, or more work than the kernels are for, is the passes'; and either may answer the next one of a session."""
    pc = halves(6, 32, 30)
    dfa = random_automaton(30, 9, 8, 5, dead = 0.1)
    ref, asked = Float64Reference(pc, dfa, 6), list(questions(dfa, 6, 3, 10, 3))
    cc = jc.compile(dfa, pc)
    def session(by, turn = lambda k: None, **options):
        with opened(cc, precision = "fp32", **options) as d:
            for k, q in enumerate(asked):
                turn(k)
                ask(d, ref, *q)
                assert d._passes == by(k)
            return d
    with monkeypatch.context() as m:
        m.setattr(prefix, "SHARE", 1e-9)
        session(lambda k: True)
    most = []
    session(lambda k: False)
    with cc.decoder(precision = "fp32") as d:
        for q in asked:
            ask(d, ref, *q)
            most.append(d._sweep.sweep.work)
    for large in (max(most), 1):
        with monkeypatch.context() as m:
            m.setattr(regions, "LARGE", large)
            m.setattr(regions, "LARGE_WIDE", large)
            session(lambda k: large == 1)
    session(lambda k: k % 3 == 1, lambda k: monkeypatch.setattr(regions, "ENABLED", k % 3 != 1))


def test_parameters_that_change():
    """After ``reset`` a session's answers are of the parameters as they are."""
    pc = around(7, 16, 30)
    dfa = random_automaton(30, 9, 8, 3, dead = 0.1)
    cc, asked = jc.compile(dfa, pc), list(questions(dfa, 7, 2, 5, 6))
    with cc.decoder(precision = "fp32") as d:
        for k in range(2):
            ref = Float64Reference(pc, dfa, 7)
            for q in asked:
                ask(d, ref, *q)
                assert not d._passes
            with torch.no_grad():
                pc.params[torch.rand(pc.params.shape, device = DEV) < 0.5] *= 3.0
                for layer in pc.input_layer_group:
                    layer.params[torch.rand(layer.params.shape, device = DEV) < 0.5] *= 0.5
            d.reset()


def test_inputs_that_take_soft_evidence():
    """Without any they are no others than Categorical ones; under it the passes answer."""
    n, V, pcs = 5, 30, []
    for kind in (dists.Categorical, dists.SoftEvidenceCategorical):
        with juice.set_block_size(4):
            x = [inputs(t, num_node_blocks = 2, dist = kind(num_cats = V)) for t in range(n)]
            a, b = summate(multiply(x[0], x[1]), num_node_blocks = 2), summate(multiply(x[2], summate(multiply(x[3], x[4]), num_node_blocks = 2)), num_node_blocks = 2)
            root = summate(multiply(a, b), num_node_blocks = 1, block_size = 1)
        pcs.append(compiled(root, 3))
    dfa = random_automaton(V, 12, 9, 2, dead = 0.2)
    given, x = torch.randn(2, n, V, device = DEV), strings(dfa, 2, n, 1)
    with jc.compile(dfa, pcs[0]).decoder(precision = "fp32") as plain, jc.compile(dfa, pcs[1]).decoder(precision = "fp32") as d:
        for p in (0, 3, 1, 4, 2):
            missing = torch.arange(n)[None].expand(2, -1) >= p
            assert torch.allclose(d.conditional(x, missing).exp(), plain.conditional(x, missing).exp(), atol = 1e-5) and not d._passes
    with opened(jc.compile(dfa, pcs[1]), precision = "fp32", categorical_evidence_logp = given) as d:
        d.conditional(x, torch.ones(2, n, dtype = torch.bool))
        assert d._passes


def test_which_circuits(monkeypatch):
    """A tree of products of a node of every child; not a chain, latents that are no fours, or of a variable's inputs in two groups. An automaton of many columns has kernels of its own."""
    any_ = lambda pc, V = 30: jc.compile(jc.DFA.anything(V), pc).backend.regions
    assert get_prefix_module(circuits = True).ROOM == regions.ROOM
    assert any_(halves(4, 8, 30)) is not None and any_(pd(4, 8, 30)) is not None
    assert any_(juice.compile(juice.structures.HMM(seq_length = 5, num_latents = 8, num_emits = 30), verbose = False, precision = "fp32").to(DEV)) is None
    with juice.set_block_size(2):
        odd = summate(multiply(*[summate(multiply(leaf(t, 6, 30, 2)), num_node_blocks = 3) for t in range(3)]), num_node_blocks = 1, block_size = 1)
        two = summate(multiply(*[summate(multiply(leaf(t, 4, 30, 2)), num_node_blocks = 2) for t in (0, 1)]), multiply(*[leaf(t, 4, 30, 2) for t in (0, 1)]), num_node_blocks = 1, block_size = 1)
        x = [inputs(t, num_node_blocks = 2, dist = dists.SoftEvidenceCategorical(num_cats = 30)) for t in range(3)]
        soft = summate(multiply(summate(multiply(x[0], x[1]), num_node_blocks = 2), x[2]), num_node_blocks = 1, block_size = 1)
    for root in (odd, two):
        assert any_(compiled(root, 0)) is None
    assert any_(compiled(soft, 0)) is not None                          # (a plain one, without evidence)
    many = lambda: jc.compile(random_automaton(30, 40, 20, 1, dead = 0.0), halves(6, 8, 30)).backend.regions
    assert not many()._wide
    monkeypatch.setattr(regions, "COLUMNS", 8)
    assert many()._wide

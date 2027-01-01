"""
The slots' weights of a batch (``kernels/c/emit.cuh``): made by blocks of the device that go through many samples and variables one after another, and summed by class before anything of the automaton is known -- the answers by them
against sums over latents and states in float64, whatever the shapes; group by group, or all at once; what they take, and what is left to the kernels for few samples; sums far apart, a NaN, automata of too many columns for one block.
"""
import random

import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.kernels.c import get_chain_module
from pyjuice.constraints.inference.dfa_exact.queries import chain as chains
from pyjuice.parameterizations import LowRank, LowRankTerm

from . import chain_test
from .chain_test import DEV, Chain, assert_conditionals, assert_marginals, random_automaton, some_slots, told as all_or_a_part, truth             # noqa: F401 (all_or_a_part: a fixture)
from .conftest import opened
from .reached_test import compare
from .slots_test import told

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU")


@pytest.fixture(autouse = True)
def from_one_sample_on():
    """Sessions of any batch by these kernels, where they take its tensors."""
    was = get_chain_module().emit_from(1)
    yield
    get_chain_module().emit_from(was)


def picker(seed):
    g = torch.Generator().manual_seed(seed)
    return lambda xs: xs[int(torch.randint(len(xs), (), generator = g))]


def a_chain(H, n, K, terms, prior, seed, above = "prior", monkeypatch = None, tied = True):
    """``n`` variables under latents of ``H`` states, their sums over ``K`` slots of the ``terms`` (rank, columns: None: one a slot), all of them reading one table (``tied``)."""
    def form(kind, children, g):
        if kind != "batch":
            return of(kind, children, g)
        made = [LowRankTerm(r) if few is None else LowRankTerm(r, child_columns = [min(j, few - 1) for j in range(children)]) for r, few in terms]
        return LowRank(terms = tuple(made), child_log_prior = prior)
    of = chain_test.form
    with pytest.MonkeyPatch.context() as m:
        m.setattr(chain_test, "form", form)
        return Chain([H] * n, [True] * n, K, [above] * n, ["batch"] * n, seed = seed, tied = tied)


def by_them(d):
    """Whether the session's weights are made so."""
    return d._external.made.together


@pytest.mark.parametrize("seed", range(24))
def test_a_batch(seed, all_or_a_part):                                                                   # noqa: F811
    """Any shapes: slots that fill the blocks' tiles or not, terms with a column a slot or a few, in either place, priors or none; a sample's own slots, all samples' or the tokens."""
    g, pick = torch.Generator().manual_seed(seed), picker(seed)
    H, n, K, B, own = pick([4, 8, 32, 64]), pick([1, 2, 4]), pick([64, 100, 128, 260]), pick([1, 2, 5]), seed % 3
    if seed % 8 == 7:
        n, K, B = 2, 512, 2
    rank, few = pick([4, 8, 20, 32]), (pick([1, 3, 20, 32]), pick([1, 2, 65, 100, 128]))
    terms = pick([[(rank, None)], [few, (rank, None)], [few, (rank, None)], [(rank, None), few]])
    chain, V = a_chain(H, n, K, terms, pick([True, False]), seed, pick(["plain", "prior", "terms"])), K + (6 if own else 0)
    dfa = random_automaton(V, 150, 40, seed, dead = 0.05) if all_or_a_part == "all of it" and seed % 2 else random_automaton(V, pick([2, 9, 30]), pick([3, 40]), seed, dead = 0.2)
    ids, given = None if own == 0 else some_slots(chain, B if own == 2 else 1, V, seed), chain.tensors(B, seed)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **told(given, ids)) as d:
        for k in range(2):
            x = d.sample(torch.zeros(B, n, dtype = torch.long), torch.ones(B, n, dtype = torch.bool)).cpu()
            x = torch.where(x < 0, torch.randint(0, V, (B, n), generator = g), x)                       # (tokens that strings have, mostly)
            missing = torch.rand(B, n, generator = g) >= pick([0.0, 0.3, 0.8])
            if all_or_a_part == "all of it" and k == 0:
                missing = torch.arange(n)[None].expand(B, n) >= torch.randint(0, n + 1, (B, 1), generator = g)
            compare(d, chain, dfa, given, ids, x.to(DEV), missing.to(DEV), missing.to(DEV), V, [dfa.initial] * B, g)
            assert by_them(d)


@pytest.mark.parametrize("own", [True, False], ids = ["own", "shared"])
def test_group_by_group(own, all_or_a_part):                                                            # noqa: F811
    """As many samples at once as the device's cache holds: the same bits, however many that are."""
    B, n, K, V = 5, 3, 260, 300
    chain, module = a_chain(32, n, K, [(4, 20), (8, None)], True, 1), get_chain_module()
    dfa, ids, given, one = random_automaton(V, 12, 30, 2, dead = 0.1), some_slots(chain, B if own else 1, V, 2), chain.tensors(B, 2), torch.arange(n)
    cc, said = jc.compile(dfa, chain.pc), []
    kernels = cc.backend.chain.kernels
    a_sample = 4 * n * ((320 + 8) * 64 + 320 * 9)                                                       # (its weights and its factors)
    was = module.cache(kernels, 1)
    for bytes in (1, 2 * a_sample, 3 * a_sample, 1 << 40):
        module.cache(kernels, bytes)
        with opened(cc, precision = "fp32", **told(given, ids)) as d:
            random.seed(3)
            y = d.sample(torch.zeros(B, n, dtype = torch.long), torch.ones(B, n, dtype = torch.bool))
            assert by_them(d) and (y >= 0).all()
            said.append((y, d.marginal(y, one > 9), d.conditional(y, one > 0, targets = [1]), d.conditional(y, one != 1)))
    module.cache(kernels, was)
    for other in said[1:]:
        assert all(torch.equal(a, b) for a, b in zip(said[0], other))


@pytest.mark.parametrize("B, n, K, H", [(6, 4, 1000, 64), (20, 4, 1000, 32), (150, 2, 256, 16), (3, 40, 64, 8)], ids = ["a batch", "several items a block", "many samples", "more variables than a launch takes"])
def test_the_same_as_for_few_samples(B, n, K, H):
    """The weights, their sums over all slots, and the answers, as WEIGHTS and MASSES have them, to rounding."""
    V, module, got, missing = K + 100, get_chain_module(), [], torch.ones(B, n, dtype = torch.bool)
    chain = a_chain(H, n, K, [(32, 65), (32, None)], True, 4)
    dfa, ids, given = random_automaton(V, 9, 60, 4, dead = 0.1), some_slots(chain, B, V, 4), chain.tensors(B, 4, scale = 0.7)
    for start in (1, 1 << 30):
        was = module.emit_from(start)
        with opened(jc.compile(dfa, chain.pc), precision = "fp32", **told(given, ids)) as d:
            rows, whole = d.conditional(torch.zeros(B, n, dtype = torch.long), missing, targets = [0, n - 1], return_log_marginal = True)
            L, Z, part = (t.clone() for t in d._external.made.weighed()[:3])
            random.seed(1)
            got.append((rows, whole, L, Z, torch.logsumexp(part * 0.6931471805599453, 2)))
            assert by_them(d) == (start == 1)
        module.emit_from(was)
    for a, b in zip(*got):
        fin = torch.isfinite(a)
        assert torch.equal(torch.isinf(a), torch.isinf(b)) and fin.any() and torch.allclose(a[fin], b[fin], rtol = 3e-6, atol = 4e-5)


@pytest.mark.parametrize("what", ["these", "rank 6", "rank 36", "129 columns", "two terms with a column a slot", "tables apart", "some without tensors", "off by a number", "fewer samples than from where on", "one for all samples"])
def test_what_they_take(what):
    """... and what they leave to the kernels for few samples, whose answers are as right."""
    B, n, K = 3, 3, 200
    terms = {"rank 6": [(6, None)], "rank 36": [(36, None)], "129 columns": [(4, 129), (8, None)], "two terms with a column a slot": [(4, None), (8, None)]}.get(what, [(4, 20), (8, None)])
    chain = a_chain(8, n, K, terms, True, 6, tied = what != "tables apart")
    given = chain.tensors(1 if what == "one for all samples" else B, 6, which = (lambda k: k != 1) if what == "some without tensors" else (lambda k: True))
    if what == "off by a number":                                                                       # (tensors that do not begin where four numbers do)
        def off(t):
            room = torch.zeros(t.numel() + 1, device = DEV)
            room[1:] = t.flatten()
            return room[1:].view(t.shape)
        given = {ns: tuple(off(t) for t in ts) for ns, ts in given.items()}
    dfa, x, missing = random_automaton(K, 6, 9, 6, dead = 0.2), torch.zeros(B, n, dtype = torch.long, device = DEV), torch.ones(B, n, dtype = torch.bool, device = DEV)
    total, want = truth(chain, given, dfa, None, x, missing, missing, K)
    was = get_chain_module().emit_from(4 if what == "fewer samples than from where on" else 1)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = given) as d:
        assert_marginals(d.marginal(x, missing), total, n)
        assert_conditionals(d.conditional(x, missing), want, total.repeat_interleave(n))
        assert by_them(d) == (what in ("these", "one for all samples"))
    get_chain_module().emit_from(was)


@pytest.mark.parametrize("scale", [30.0, 80.0])
def test_sums_that_lie_far_apart(scale, all_or_a_part):                                                  # noqa: F811
    """Slots, classes and latents hundreds of nats apart: what single precision's exponentials do not hold is summed in logs. (As near as terms of such a size are to each other)"""
    B, n, K, V, one = 3, 3, 128, 134, torch.arange(3)
    chain = a_chain(16, n, K, [(4, 9), (4, None)], True, 8)
    dfa, ids, given = random_automaton(V, 8, 40, 8, dead = 0.2), some_slots(chain, B, V, 8), chain.tensors(B, 8, scale = scale ** 0.5)
    x = torch.zeros(B, n, dtype = torch.long)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **told(given, ids)) as d:
        for missing in (one >= 0, one > 0):
            x = torch.where(missing, x, d.sample(x, one >= 0).cpu()).clamp(min = 0)
            miss = missing.expand(B, n)
            total, want = truth(chain, given, dfa, ids, x.to(DEV), miss.to(DEV), miss.to(DEV), V)
            for got, exact in ((d.marginal(x, miss)[:, 0], total), (d.conditional(x, miss), torch.where(torch.isnan(want), -float("inf"), want))):
                fin = torch.isfinite(exact)
                assert torch.equal(torch.isfinite(got), fin) and ((got[fin].double() - exact[fin]).abs() <= 4e-6 * scale).all()
        assert by_them(d)


@pytest.mark.parametrize("start", [1, 1 << 30], ids = ["by them", "by the others"])
def test_parameters_of_nothing_and_next_to_nothing(start):
    """Slots whose parameters are 0 under every node, or less than the least normal number, or that under some: none of a weight, and a little of one."""
    B, n, K, g = 3, 2, 128, torch.Generator().manual_seed(11)
    chain = a_chain(16, n, K, [(4, 9), (8, None)], True, 11)
    table = next(ns for _, ns, _ in chain.levels if ns is not None).get_source_ns()
    first, last = table._param_range
    blocks, edges = chain.pc.params.data[first:last].view(-1, 4, 4), ((table._param_ids - first) // 16).tolist()                                 # [edges][slot of the block][node of the block]
    what = torch.rand(K, generator = g)
    for e, block in zip(edges, table.edge_ids[1].tolist()):
        for k in range(4):
            slot = 4 * block + k
            blocks[e, k] = 0.0 if what[slot] < 0.2 else 1e-41 if what[slot] < 0.4 else torch.where(torch.rand(4, device = DEV) < 0.5, 1e-41, blocks[e, k]) if what[slot] < 0.6 else blocks[e, k]
    assert 0 < float(chain.pc.params.data[first:last][chain.pc.params.data[first:last] > 0].min()) < 1.2e-38
    dfa, given = random_automaton(K, 6, 9, 11, dead = 0.1), chain.tensors(B, 11)
    x, missing = torch.zeros(B, n, dtype = torch.long, device = DEV), torch.ones(B, n, dtype = torch.bool, device = DEV)
    total, want = truth(chain, given, dfa, None, x, missing, missing, K)
    was = get_chain_module().emit_from(start)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = given) as d:
        assert_marginals(d.marginal(x, missing), total, n)
        assert_conditionals(d.conditional(x, missing), want, total.repeat_interleave(n))
        assert by_them(d) == (start == 1)
    get_chain_module().emit_from(was)
    fin = torch.isfinite(want)
    assert not fin[:, what.to(DEV) < 0.2].any() and (want[fin] < -80).any()


def test_a_session_that_is_reset(all_or_a_part):                                                        # noqa: F811
    """After an optimizer's step: all that was made of the parameters before is made again, the sums by class too."""
    B, n, K = 3, 3, 100
    chain = a_chain(16, n, K, [(4, 9), (4, None)], True, 12, "plain")
    dfa, given, x, missing = random_automaton(K, 7, 12, 12, dead = 0.2), chain.tensors(B, 12), torch.zeros(B, n, dtype = torch.long, device = DEV), torch.ones(B, n, dtype = torch.bool, device = DEV)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = given) as d:
        for step in range(3):
            total, want = truth(chain, given, dfa, None, x, missing, missing, K)
            assert_marginals(d.marginal(x, missing), total, n)
            assert_conditionals(d.conditional(x, missing), want, total.repeat_interleave(n))
            assert by_them(d)
            with torch.no_grad():
                chain.pc.params.mul_(torch.exp(torch.randn(chain.pc.params.shape, device = DEV, generator = torch.Generator(DEV).manual_seed(step))))
            d.reset()


def test_a_nan_stays_in_its_sample():
    """What one sample's tensors hold is none of another's business."""
    B, n, K = 4, 3, 256
    chain, x, missing = a_chain(32, n, K, [(8, None)], True, 9), torch.zeros(4, 3, dtype = torch.long), torch.ones(4, 3, dtype = torch.bool)
    dfa, given = random_automaton(K, 6, 9, 9, dead = 0.2), chain.tensors(B, 9)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = given) as d:
        good = d.marginal(x, missing)
        table = next(ns for _, ns, _ in chain.levels if ns is not None)
        given[table] = tuple(t.clone() for t in given[table])
        given[table][0][2, 5, 1] = float("nan")
        got = d.marginal(x, missing, sum_external_params = given)
        assert by_them(d) and torch.isnan(got[2]).all() and torch.equal(got[[0, 1, 3]], good[[0, 1, 3]])


@pytest.mark.parametrize("threads", [1, 2, 8])
def test_however_many_threads(threads):
    """The host finds the samples' parts of the automaton with a few threads, or alone: the same ones."""
    B, n, K, V = 40, 4, 64, 80
    chain = a_chain(8, n, K, [(4, None)], True, 10)
    dfa, ids, given = random_automaton(V, 40, 30, 10, dead = 0.2), some_slots(chain, B, V, 10), chain.tensors(B, 10)
    texts, was, said = [[int(v) for v in torch.randint(0, V, (b % 5,), generator = torch.Generator().manual_seed(b))] for b in range(B)], torch.get_num_threads(), []
    try:
        for many in (1, threads):
            torch.set_num_threads(many)
            with opened(jc.compile(dfa, chain.pc), precision = "fp32", **told(given, ids)) as d:
                said.append((d.marginal(history = texts), torch.tensor(d._external.made.part()[0]), torch.tensor(d._external.made.part()[1])))
    finally:
        torch.set_num_threads(was)
    assert all(torch.equal(a, b) for a, b in zip(*said)) and torch.isfinite(said[0][0]).any()

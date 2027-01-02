"""
The slots of a batch (``kernels/c/emit.cuh``): blocks of the device go through many samples and variables one after another and leave what the slots weigh together by class, a tile of them at a time, before anything of the automaton is
known -- the answers by the masses made of these against sums over latents and states in float64, whatever the shapes; the slots' own weights, which only questions about single tokens have made, at once or later; strings, whose slots are
drawn by the rows of sums; what the kernels take, and what is left to those for few samples; sums far apart, a NaN, automata of too many columns for one block.
"""
import random

import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.kernels.c import get_chain_module
from pyjuice.parameterizations import LowRank, LowRankTerm

from . import chain_test
from .chain_test import DEV, Chain, assert_conditionals, assert_marginals, random_automaton, some_slots, told as all_or_a_part, truth             # noqa: F401 (all_or_a_part: a fixture)
from .conftest import opened
from .reached_test import compare
from .sample_test import as_likely_as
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


def a_chain(H, n, K, terms, prior, seed, above = "prior", monkeypatch = None, tied = True, block = 4):
    """``n`` variables under latents of ``H`` states, their sums over ``K`` slots of the ``terms`` (rank, columns: None: one a slot), all of them reading one table (``tied``), in blocks of ``block`` nodes."""
    def form(kind, children, g):
        if kind != "batch":
            return of(kind, children, g)
        made = [LowRankTerm(r) if few is None else LowRankTerm(r, child_columns = [min(j, few - 1) for j in range(children)]) for r, few in terms]
        return LowRank(terms = tuple(made), child_log_prior = prior)
    of = chain_test.form
    with pytest.MonkeyPatch.context() as m:
        m.setattr(chain_test, "form", form)
        return Chain([H] * n, [True] * n, K, [above] * n, ["batch"] * n, seed = seed, tied = tied, block = block)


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
    dfa = random_automaton(V, 150, 40, seed, dead = 0.05) if all_or_a_part == "all of it" and seed % 2 else random_automaton(V, pick([2, 9, 30]), pick([3, 40, 200]), seed, dead = 0.2)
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


def test_blocks_that_go_through_many_samples():
    """More samples and variables than the device takes at once: a block makes the weights of several, one after the other, of the tensors of each. A sample says what it says in a session of its own, to the bit."""
    n, K, V, one = 6, 512, 530, torch.arange(6)
    B = 5 * torch.cuda.get_device_properties(DEV).multi_processor_count // (4 * n)                      # (four tiles of each, and no more than two blocks a multiprocessor)
    chain = a_chain(16, n, K, [(4, 20), (8, None)], True, 0)
    cc, ids, given = jc.compile(random_automaton(V, 9, 30, 0, dead = 0.1), chain.pc), some_slots(chain, B, V, 0), chain.tensors(B, 0)
    x = torch.randint(0, V, (B, n), generator = torch.Generator().manual_seed(0))
    questions = [lambda d, x: d.marginal(x, one.expand(x.shape) >= 0), lambda d, x: d.conditional(x, one != 1), lambda d, x: d.marginal(x, one > 2)]
    for order in (questions, questions[::-1], questions[1:]):                                           # (the sums by class first, the slots' own weights later; both at once)
        def said(x, given, ids):
            with opened(cc, precision = "fp32", **told(given, ids)) as d:
                out = [ask(d, x) for ask in order]
                assert by_them(d)
            return out
        each = [said(x[b:b + 1], {ns: tuple(t[b:b + 1] for t in ts) for ns, ts in given.items()}, ids[b:b + 1]) for b in range(B)]
        for got, alone in zip(said(x, given, ids), zip(*each)):
            assert torch.isfinite(got).any() and torch.equal(got, torch.cat(alone))


@pytest.mark.parametrize("start", [1, 1 << 30], ids = ["a batch", "few samples"])
@pytest.mark.parametrize("block", [1, 2, 8])
def test_tables_in_blocks_of_any_size(block, start):
    """A table whose blocks have one node, two or eight, as the kernels of a batch read it and as those of few samples do."""
    B, n, K, V, g = 3, 3, 136, 142, torch.Generator().manual_seed(block)
    chain = a_chain(16, n, K, [(4, 20), (8, None)], True, block, block = block)
    dfa, ids, given = random_automaton(V, 9, 30, block, dead = 0.1), some_slots(chain, B, V, block), chain.tensors(B, block)
    get_chain_module().emit_from(start)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **told(given, ids)) as d:
        for share in (0.0, 0.4, 0.8):
            x = d.sample(torch.zeros(B, n, dtype = torch.long), torch.ones(B, n, dtype = torch.bool)).cpu()
            missing = torch.rand(B, n, generator = g) >= share
            compare(d, chain, dfa, given, ids, x.to(DEV), missing.to(DEV), missing.to(DEV), V, [dfa.initial] * B, g)
        assert by_them(d) == (start == 1)


@pytest.mark.parametrize("own", [True, False], ids = ["own", "shared"])
def test_weights_that_come_later(own, all_or_a_part):                                                   # noqa: F811
    """The slots' own weights are made with a session's first question, if that needs them, or by a later one: not for marginals of nothing observed, for strings, or for the next token after a prefix, which is scored by the sums' tensors
    (where the slots lead to few columns). The same bits, and the same strings of a seed, whatever was asked before."""
    B, n, K, V = 5, 3, 260, 300
    chain = a_chain(32, n, K, [(4, 20), (8, None)], True, 1)
    dfa, ids, given, one = random_automaton(V, 12, 30, 2, dead = 0.1), some_slots(chain, B if own else 1, V, 2), chain.tensors(B, 2), torch.arange(n)
    cc, nothing, y = jc.compile(dfa, chain.pc), torch.zeros(B, n, dtype = torch.long), None
    def strings(d):
        random.seed(3)
        return d.sample(nothing, one >= 0)
    def more(d):
        random.seed(4)
        return d.sample(nothing, one >= 0, num_samples = 3)
    questions = {"strings": strings, "three a row": more, "whole": lambda d: d.marginal(nothing, one >= 0), "first": lambda d: d.conditional(nothing, one >= 0, targets = [0]), "text": lambda d: d.marginal(y, one > 9),
                 "next": lambda d: d.conditional(y, one > 0, targets = [1]), "between": lambda d: d.conditional(y, one != 1)}
    singles, said = {"between"} if all_or_a_part == "the part" else {"first", "next", "between"}, {}
    for order in (["strings", "whole", "three a row", "first", "strings", "text", "next", "between", "three a row"], ["first", "text", "whole", "strings", "between", "three a row", "next"], ["text", "three a row", "strings", "next", "whole"],
                  ["whole", "between", "strings", "first"]):
        with opened(cc, precision = "fp32", **told(given, ids)) as d:
            if y is None:
                y = strings(d).cpu()
                assert (y >= 0).all()
                d.reset()
            about = False
            for name in order:
                got = questions[name](d)
                about = about or name in singles
                assert by_them(d) and d._external.holds_all == about and (d._external.made.weighed()[0] is not None) == about, name
                assert torch.equal(said.setdefault(name, got), got), (name, order)


@pytest.mark.parametrize("seed", range(6))
def test_questions_in_any_order(seed, all_or_a_part):                                             # noqa: F811
    """A session asked about one variable's tokens after another's, the same ones again, several at once, given ones, marginals and strings in between, in any order: the exact values, before the slots' weights
    are there and after."""
    g, B, n, K, V = torch.Generator().manual_seed(seed), 5, 6, 200, 230
    chain = a_chain(16, n, K, [(4, 20), (8, None)], True, seed, ["plain", "terms"][seed % 2])
    dfa, ids, given = random_automaton(V, 12, 30, seed, dead = 0.05), some_slots(chain, B if seed % 3 else 1, V, seed), chain.tensors(B, seed)
    cc, one, about = jc.compile(dfa, chain.pc), torch.arange(n), False
    with opened(cc, precision = "fp32", **told(given, ids)) as d:
        y, t = d.sample().cpu(), 0
        assert by_them(d) and (y >= 0).all()
        for k in range(14):
            t = [t, min(t + 1, n - 1), int(torch.randint(0, n, (1,), generator = g))][int(torch.randint(0, 3, (1,), generator = g))]                # (the same one, the next one, any)
            missing, kind = (one >= t).expand(B, n), ("tokens", "tokens", "given ones", "several", "marginal", "strings")[int(torch.randint(0, 6, (1,), generator = g))]
            if kind == "marginal":
                got, want = d.marginal(y, missing)[:, 0], truth(chain, given, dfa, ids, y.to(DEV), missing.to(DEV), torch.zeros(B, n, dtype = torch.bool, device = DEV), V)[0]
                assert_marginals(got, want, n)
            elif kind == "strings":
                random.seed(k)
                got = d.sample(y, missing)
                assert torch.equal(got[:, :t].cpu(), y[:, :t]) and all(dfa.accepts(x) for x in got.tolist())
            else:
                asked = [t] if kind != "several" else sorted({t, n - 1})
                total, want = truth(chain, given, dfa, ids, y.to(DEV), missing.to(DEV), torch.isin(one, torch.tensor(asked)).expand(B, n).to(DEV), V)
                if kind == "given ones":
                    these = torch.randint(0, V, (B, n, 9), generator = g)
                    want = want.view(B, 1, V).gather(2, these[:, [t]].to(DEV)).view(B, 9)
                    got = d.conditional(y, missing, targets = asked, candidates = these)
                else:
                    got = d.conditional(y, missing, targets = asked)
                assert_conditionals(got, want, total.repeat_interleave(len(asked)))
            about = about or kind == "given ones" or kind in ("tokens", "several") and (all_or_a_part != "the part" or len(asked) > 1)
            assert by_them(d) and d._external.holds_all == about, (k, kind, t)


@pytest.mark.parametrize("own", [True, False], ids = ["own", "no slots"])
def test_texts_that_share_a_samples_weights(own, all_or_a_part):                                       # noqa: F811
    """Several texts under one sample's tensors: the next token behind each, wherever it is, and the marginals, against the exact values: what is kept of the sample is every text's."""
    g, B, n, K, V = torch.Generator().manual_seed(9), 4, 6, 200, 230 if own else 200
    chain = a_chain(16, n, K, [(4, 20), (8, None)], True, 9)
    dfa, ids, given, one = random_automaton(V, 12, 30, 9, dead = 0.05), some_slots(chain, 1, V, 9) if own else None, chain.tensors(1, 9), torch.arange(n)
    each = {ns: tuple(t.expand(B, *t.shape[1:]) for t in ts) for ns, ts in given.items()}
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **told(given, ids)) as d:
        y = torch.cat([d.sample().cpu() for _ in range(B)])
        for k in range(2 * n):
            ends = torch.full((B, 1), k) if k < n else torch.randint(0, n, (B, 1), generator = g)
            missing, asked = one >= ends, one == ends
            total, want = truth(chain, each, dfa, None if ids is None else ids.expand(B, -1, -1), y.to(DEV), missing.to(DEV), asked.to(DEV), V)
            assert_conditionals(d.conditional(y, missing, targets = asked), want, total)
            assert_marginals(d.marginal(y, missing)[:, 0], total, n)
        assert by_them(d) and d._external.holds_all == (all_or_a_part != "the part")


def test_strings_from_the_start_after_a_walk(all_or_a_part):                                           # noqa: F811
    """Strings whose first token is missing and whose second is given, after questions along other texts, of which the last went on from the one before: what is given counts as it does where nothing was asked before."""
    B, n, K, V = 5, 6, 200, 230
    chain = a_chain(16, n, K, [(4, 20), (8, None)], True, 9)
    dfa, ids, given, one = random_automaton(V, 12, 30, 9, dead = 0.05), some_slots(chain, B, V, 9), chain.tensors(B, 9), torch.arange(n)
    cc, out = jc.compile(dfa, chain.pc), []
    def strings(d, x, seed):
        random.seed(seed)
        return d.sample(x, one != 1).cpu()
    for asked_before in (True, False):
        with opened(cc, precision = "fp32", **told(given, ids)) as d:
            random.seed(1)
            y, z = d.sample().cpu(), d.sample().cpu()
            assert by_them(d) and (y[:, 1] != z[:, 1]).any()
            if asked_before:
                d.marginal(y, one > 3)
                d.marginal(y, one > 4)
                assert d._external.made.start > -1
            out.append(torch.stack([strings(d, z, seed) for seed in range(4)]))
            assert all(torch.equal(x[:, 1], z[:, 1]) and all(dfa.accepts(t) for t in x.tolist()) for x in out[-1])
    assert torch.equal(*out)


@pytest.mark.parametrize("start", [1, 1 << 30], ids = ["by rows", "by the weights"])
@pytest.mark.parametrize("texts", [None, [[3], [1, 2], [], [5], [7]]], ids = ["from the start", "after texts"])
def test_strings_that_are_begun_early(start, texts):
    """A call that gives the inputs and draws a string of every row has them drawn before it has read all of itself: those that the same seed gives a later call, and as many random numbers taken."""
    B, n, K, out = 5, 4, 300, []
    chain = a_chain(32, n, K, [(4, 20), (8, None)], True, 5)
    dfa, ids, given = random_automaton(K + 9, 7, 20, 5, dead = 0.1), some_slots(chain, B, K + 9, 5), chain.tensors(B, 5)
    cc, words, was = jc.compile(dfa, chain.pc), {} if texts is None else dict(history = texts), get_chain_module().emit_from(start)
    for first in ("sample", "marginal", "conditional", "sample twice") + (("as many",) if texts is None else ()):                    # (as many strings as samples: one under each, where there are no rows yet)
        with cc.decoder(precision = "fp32") as d:
            random.seed(9)
            if first == "sample":
                y = d.sample(**words, **told(given, ids))
            elif first == "sample twice":
                d.sample(**words, **told(given, ids))
                random.seed(9)
                y = d.sample()
            elif first == "as many":
                y = d.sample(num_samples = B, **words, **told(given, ids))
            else:
                getattr(d, first)(**words, **told(given, ids))
                y = d.sample()
            out.append((y, random.random()))
            assert by_them(d) == (start == 1)
    get_chain_module().emit_from(was)
    assert all(torch.equal(y, out[0][0]) and u == out[0][1] for y, u in out)


def test_tensors_that_are_read_again():
    """Who writes to the sums' tensors after a marginal is told so by the next question; not after one about single tokens: then the session has all that the others need, and what it says is of what they held."""
    B, n, K = 5, 3, 200
    chain, x, missing, one = a_chain(16, n, K, [(4, 9), (8, None)], True, 3), torch.zeros(B, n, dtype = torch.long), torch.ones(B, n, dtype = torch.bool), torch.arange(n)
    cc, given, said = jc.compile(random_automaton(K, 9, 30, 3, dead = 0.1), chain.pc), chain.tensors(B, 3), []
    def ask(d):
        random.seed(5)
        y = d.sample().cpu()
        return y, d.marginal(y.clamp(min = 0), one > 1), d.marginal(x, missing), d.conditional(y.clamp(min = 0), one > 0, targets = [1])
    for write in (False, True):
        mine = {ns: tuple(t.clone() for t in ts) for ns, ts in given.items()}
        with opened(cc, precision = "fp32") as d:
            d.conditional(x, missing, sum_external_params = mine)
            assert by_them(d) and d._external.holds_all
            d.marginal(x, missing)
            if write:
                for ts in mine.values():
                    for t in ts:
                        t.normal_()
            said.append(ask(d))
    assert all(torch.equal(a, b) for a, b in zip(*said))
    for question in (lambda d: d.sample(), lambda d: d.marginal(x, one > 0), lambda d: d.conditional(x, missing), lambda d: d.marginal()):
        mine = {ns: tuple(t.clone() for t in ts) for ns, ts in given.items()}
        with opened(cc, precision = "fp32") as d:
            d.marginal(sum_external_params = mine)
            assert by_them(d) and not d._external.holds_all
            question(d)
        with opened(cc, precision = "fp32") as d:
            d.marginal(sum_external_params = mine)
            next(iter(mine.values()))[1].mul_(0.5)
            with pytest.raises(RuntimeError, match = "written to in place"):
                question(d)
            d.marginal(sum_external_params = mine)                                                      # (given again: what they hold now)


@pytest.mark.parametrize("K, classes, states", [(100, 30, 6), (300, 4, 3), (700, 60, 9), (1000, 2, 2), (256, 200, 5), (1000, 150, 5)])              # (the last: more rows than a block asks for at once)
def test_strings_by_rows(K, classes, states):
    """Slots drawn by the rows of sums -- a tile and a class of it, then one of its slots -- as often as they should be, whatever else of their variable."""
    n, B, S, V = 2, 2, 2000, K + 9
    chain = a_chain(16, n, K, [(4, 20), (8, None)], True, K)
    dfa, ids, given = random_automaton(V, states, classes, K, dead = 0.3), some_slots(chain, B, V, K), chain.tensors(B, K, scale = 1.0)
    missing = torch.ones(B, n, dtype = torch.bool, device = DEV)
    _, want = truth(chain, given, dfa, ids, torch.zeros(B, n, dtype = torch.long, device = DEV), missing, missing, V)
    random.seed(K)
    many = lambda t: t.repeat_interleave(S, 0)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **told({ns: tuple(many(t) for t in ts) for ns, ts in given.items()}, many(ids))) as d:
        whole = torch.stack([d.sample() for _ in range(12)], dim = 1).cpu().view(B, 12 * S, n)          # (the states by UP)
        assert by_them(d) and not d._external.holds_all
        after = torch.cat([d.sample(x.reshape(B * S, n), torch.arange(n) >= 1).cpu().view(B, S, n) for x in whole.split(S, 1)[:6]], dim = 1)      # (by WALK: the second token after the first)
        assert not d._external.holds_all                                                                # (no single weights for these, either)
    assert (whole >= 0).all() and (after >= 0).all()
    for x in (whole, after):
        for b in range(B):
            for t in range(n):
                as_likely_as(torch.bincount(x[b, :, t], minlength = V).double(), want.view(B, n, V)[b, t].exp().cpu())
    # the pairs: which tokens may stand together is the automaton's to say
    first, state = dfa.token_class[whole[..., 0]], dfa.delta[dfa.initial]
    assert dfa.accept[dfa.delta[state[first], dfa.token_class[whole[..., 1]]]].all()


@pytest.mark.parametrize("B, n, K, H, apart", [(6, 4, 1000, 64, 0), (20, 4, 1000, 32, 0), (150, 2, 256, 16, 0), (3, 40, 64, 8, 0), (60, 4, 1000, 32, 1)],
                         ids = ["a batch", "several items a block", "many samples", "more variables than a launch takes", "every other sample in logs"])
def test_the_same_as_for_few_samples(B, n, K, H, apart):
    """The weights, their sums over all slots, the moves' masses and the answers, as of the weights that WEIGHTS makes, to rounding -- of a block's next items, too, once one has been made again in logs."""
    V, module, got, missing = K + 100, get_chain_module(), [], torch.ones(B, n, dtype = torch.bool)
    chain = a_chain(H, n, K, [(32, 65), (32, None)], True, 4)
    dfa, ids, given = random_automaton(V, 9, 60, 4, dead = 0.1), some_slots(chain, B, V, 4), chain.tensors(B, 4, scale = 0.7)
    if apart:
        given = {ns: tuple(torch.where((torch.arange(B, device = DEV) % 2 == 1).view(-1, *[1] * (t.dim() - 1)), 6.0 * t, t) for t in ts) for ns, ts in given.items()}
    for start in (1, 1 << 30):
        was = module.emit_from(start)
        with opened(jc.compile(dfa, chain.pc), precision = "fp32", **told(given, ids)) as d:
            rows, whole = d.conditional(torch.zeros(B, n, dtype = torch.long), missing, targets = [0, n - 1], return_log_marginal = True)
            L, Z, T = (t.clone() for t in d._external.made.weighed()[:3])
            T = [T[0, t, :int(a[d._external.made.columns])] for t, a in enumerate(d._external.made.weighed()[3].contiguous().view(torch.int16)[:n].cpu())] if d._external.made.columns >= 0 else [Z]
            got.append((rows, whole, L, Z, *T))
            assert by_them(d) == (start == 1)
        module.emit_from(was)
    for a, b in zip(*got):
        fin = torch.isfinite(a)
        assert torch.equal(torch.isinf(a), torch.isinf(b)) and fin.any() and torch.allclose(a[fin], b[fin], rtol = 3e-6, atol = 4e-4 if apart else 4e-5)       # (apart: of sums of a thousand)


@pytest.mark.parametrize("start", [1, 1 << 30], ids = ["by rows", "by the weights"])
@pytest.mark.parametrize("B", [2, 120], ids = ["few lists", "more lists than multiprocessors"])
def test_more_tokens_than_are_looked_at_at_a_time(B, start):
    """A vocabulary past 2^19 tokens: the answers, and a list that has one of the last ones twice is refused -- checked beside the others' work, or by the block that puts it in order."""
    V, n, K, g = 600_000, 2, 64, torch.Generator().manual_seed(14)
    chain, dfa = a_chain(8, n, K, [(4, None)], True, 14), random_automaton(V, 5, 7, 14, dead = 0.1)
    ids = torch.stack([torch.stack([torch.cat([torch.randperm(V - 1000, generator = g)[:K // 2], V - 1000 + torch.randperm(1000, generator = g)[:K // 2]]) for _ in range(n)]) for _ in range(B)]).to(DEV)
    given, x, missing = chain.tensors(B, 14), torch.zeros(B, n, dtype = torch.long, device = DEV), torch.ones(B, n, dtype = torch.bool, device = DEV)
    total, _ = truth(chain, given, dfa, ids, x, missing, torch.zeros_like(missing), V)
    was, cc = get_chain_module().emit_from(start), jc.compile(dfa, chain.pc)
    with opened(cc, precision = "fp32", **told(given, ids)) as d:
        assert_marginals(d.marginal(x, missing), total, n)
        y = d.sample().cpu()
        assert by_them(d) == (start == 1) and all(dfa.accepts(s) for s in y.tolist()) and (y >= 524288).any()
        assert all(bool((ids[b, t].cpu() == y[b, t]).any()) for b in range(B) for t in range(n))
        ids = ids.clone()
        ids[B - 1, 1, 3] = ids[B - 1, 1, K - 2]
        with pytest.raises(ValueError, match = "distinct tokens"):                                      # (so says who reads what these kernels leave)
            d.marginal(x, missing, **told(given, ids))
    get_chain_module().emit_from(was)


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


@pytest.mark.parametrize("B, scale", [(3, 30.0), (3, 80.0), (40, 80.0), (40, 400.0)])
def test_sums_that_lie_far_apart(B, scale, all_or_a_part):                                                  # noqa: F811
    """Slots, classes and latents hundreds of nats apart: what single precision's exponentials do not hold is summed in logs, an item at the end of a block's or among them. (As near as terms of such a size are to each other)"""
    n, K, V, one = 3, 200, 206, torch.arange(3)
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


@pytest.mark.parametrize("at", [0, 1], ids = ["at the start", "behind a missing one"])
def test_tokens_that_no_slot_has(at, all_or_a_part):                                                     # noqa: F811
    """A given token that a sample has no slot for, though it has some for others of its class: no string of that sample, whoever looks it up, and the others' as ever."""
    B, n, K, V = 4, 3, 100, 130
    chain = a_chain(16, n, K, [(4, 20), (8, None)], True, 10)
    dfa, ids, given, one = random_automaton(V, 6, 5, 10, dead = 0.0), some_slots(chain, B, V, 10), chain.tensors(B, 10), torch.arange(n)
    x, missing, here = torch.zeros(B, n, dtype = torch.long), (one != at).expand(B, n), ids[:, at].cpu()
    for b in range(B):
        kinds = set(dfa.token_class[here[b][here[b] >= 0]].tolist())
        x[b, at] = next(v for v in range(V) if int(dfa.token_class[v]) in kinds and bool((here[b] == v).any()) == (b != 2))
    total, want = truth(chain, given, dfa, ids, x.to(DEV), missing.to(DEV), missing.to(DEV), V)
    assert torch.isfinite(total).tolist() == [True, True, False, True]
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", **told(given, ids)) as d:
        for _ in range(2):                                                                              # (by itself; then among all the slots' weights, which the second question leaves)
            assert_marginals(d.marginal(x, missing), total, n)
            y = d.sample(x, missing).cpu()
            assert torch.equal(y[:, at], x[:, at]) and (y[2, one != at] == -1).all() and all(dfa.accepts(y[b].tolist()) for b in (0, 1, 3))
            assert_conditionals(d.conditional(x, missing), want, total.repeat_interleave(n - 1))
        assert by_them(d) and d._external.holds_all


@pytest.mark.parametrize("which, at", [(0, (2, 5, 1)), (1, (2, 1, 7))], ids = ["a node's", "a slot's"])
def test_a_nan_stays_in_its_sample(which, at):
    """What one sample's tensors hold is none of another's business; nor is it lost in its own, be it of one slot among many."""
    B, n, K = 4, 3, 256
    chain, x, missing = a_chain(32, n, K, [(8, None)], True, 9), torch.zeros(4, 3, dtype = torch.long), torch.ones(4, 3, dtype = torch.bool)
    dfa, given = random_automaton(K, 6, 9, 9, dead = 0.2), chain.tensors(B, 9)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = given) as d:
        good = d.marginal(x, missing)
        table = next(ns for _, ns, _ in chain.levels if ns is not None)
        given[table] = tuple(t.clone() for t in given[table])
        given[table][which][at] = float("nan")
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

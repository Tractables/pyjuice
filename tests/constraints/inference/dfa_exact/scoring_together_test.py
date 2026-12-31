"""
A conditional's row groups scored in one round (:class:`pyjuice.constraints.inference.dfa_exact.kernels.score.Together`), where the scope keeps their token tables: the bits of a round
each -- every kind of PC, every token, candidates, soft evidence dense and top-k, bf16 tables --, groups of different sizes against the reference, when it is done and when it is not, and
where the token tables are said to be.
"""
import pytest
import torch

import pyjuice as juice
import pyjuice.constraints as jc
import pyjuice.nodes.distributions as dists
from pyjuice.constraints.inference.dfa_exact.kernels import score as S
from pyjuice.constraints.inference.dfa_exact.kernels.score import score_places, score_tables
from pyjuice.constraints.inference.dfa_exact.queries import conditional as QC
from pyjuice.nodes import inputs, multiply, summate

from .conftest import opened

V, DEV = 3, torch.device("cuda:0")
#: kinds of PCs (conftest.py) whose positions read parameters of their own, one row group each
KINDS = {"hmm_untied": 6, "pd": 8, "pd_prod_dominated": 8, "pd_blockified": 8, "hand": 5, "hand_permuted": 5, "hand_unit": 4, "hand_left": 5, "hand_shared": 4, "hand_fold": 4,
         "hand_dead": 3, "walks": 6}
CONSTRAINTS = {"either": lambda: jc.DFA.contains([[2]], V) | jc.DFA.contains([[0, 0]], V), "avoids": lambda: jc.Not(jc.DFA.contains([[1, 1]], V))}


@pytest.fixture
def rounds(monkeypatch):
    """The scoring's launches of a query: how many row groups each round has (in order), once it ran."""
    out, own = [], QC.score_group

    def told(*args, together = None, **kwargs):
        out.append(1 if together is None else len(together.rows))
        return own(*args, together = together, **kwargs)
    monkeypatch.setattr(QC, "score_group", told)
    return out


def apart(monkeypatch):
    monkeypatch.setattr(QC, "fits_together", lambda blocks: False)


def evidence(n, B, vocab = V, seed = 0):
    """Random strings, some of them missing: every position is by some sample, the first sample's all."""
    g = torch.Generator().manual_seed(seed)
    missing = torch.rand(B, n, generator = g) < 0.6
    missing[0] = True
    return torch.randint(0, vocab, (B, n), generator = g), missing


def same(a, b):
    assert not torch.isnan(a).any() and torch.equal(a, b)


@pytest.mark.parametrize("B", [1, 3, 20])
@pytest.mark.parametrize("name", list(CONSTRAINTS))
@pytest.mark.parametrize("kind", list(KINDS))
def test_one_round_gives_the_bits_of_a_round_each(kind, name, B, build_pc, rounds, monkeypatch):
    """Every token, and candidates; with ``log p(e, C)``; some of the missing positions, and all of them."""
    n = KINDS[kind]
    cc = jc.compile(CONSTRAINTS[name](), build_pc(kind, n, V))
    data, missing = evidence(n, B)
    some = missing & (torch.arange(n) != 1)
    cand = torch.randint(-1, V + 1, (B, n, 19), generator = torch.Generator().manual_seed(1))

    def queries():
        with juice.fast_inference():
            return [x for tgt in (None, some) for c in (None, cand)
                    for x in cc.conditional(data, missing, targets = tgt, candidates = c, return_log_marginal = True, precision = "fp32")]
    together = queries()
    assert rounds == [n, n, n - 1, n - 1]
    apart(monkeypatch); rounds.clear()
    each = queries()
    assert rounds == [1] * (4 * n - 2)
    for a, b in zip(together, each):
        same(a, b)


@pytest.mark.parametrize("B", [1, 4])
@pytest.mark.parametrize("way", ["dense", "shared", "topk"])
@pytest.mark.parametrize("kind", ["hmm_untied", "pd", "hand_permuted", "hand_left", "walks"])
def test_soft_evidence_in_one_round(kind, way, B, build_pc, rounds, by_the_passes, monkeypatch):
    """A session's per-sample masses: a column's own weights, rows and tokens -- dense, one row for every sample, top-k --, every token and candidates."""
    n = KINDS[kind]
    cc = jc.compile(CONSTRAINTS["avoids"](), build_pc(kind, n, V, input_dist = dists.SoftEvidenceCategorical))
    data, missing = evidence(n, B)
    g = torch.Generator().manual_seed(2)
    if way == "topk":
        given = dict(categorical_evidence_logp = (torch.randn(B, n, 2, generator = g) * 2).to(DEV),
                     soft_evidence_cat_ids = torch.argsort(torch.rand(B, n, V, generator = g), dim = 2)[..., :2].to(DEV))
    else:
        given = dict(categorical_evidence_logp = (torch.randn(1 if way == "shared" else B, n, V, generator = g) * 2).to(DEV))
    cand = torch.randint(-1, V + 1, (B, n, 5), generator = g)

    def queries():
        with opened(cc, precision = "fp32", **given) as decoder:
            return [decoder.conditional(data, missing), decoder.conditional(data, missing, candidates = cand)]
    together = queries()
    assert rounds == [n, n]
    apart(monkeypatch); rounds.clear()
    each = queries()
    assert rounds == [1] * (2 * n)
    for a, b in zip(together, each):
        same(a, b)


@pytest.mark.parametrize("bf16", [False, True])
def test_enumerated_classes_and_bf16_tables(bf16, build_pc, rounds, monkeypatch):
    """A larger vocabulary, some tokens classes of their own (enumerated) and the others in few."""
    n, vocab = 8, 700
    words = [[5, 6], [7, 8, 9], [600, 5]]
    cc = jc.compile(jc.DFA.contains(words, vocab) & jc.Not(jc.DFA.contains([[12]], vocab)), build_pc("pd", n, vocab))
    assert cc.backend.token_classes.num_enumerated > 0 and cc.backend.token_classes.num_stored > 0
    data, missing = evidence(n, 5, vocab)

    def query():
        with juice.fast_inference(allow_bf16_params = bf16):
            return cc.conditional(data, missing, return_log_marginal = True)
    together = query()
    assert rounds == [n]
    apart(monkeypatch)
    for a, b in zip(together, query()):
        same(a, b)


@pytest.mark.parametrize("kind", ["pd", "hmm_untied", "hand_left"])
def test_weights_through_the_class_sets_in_one_round(kind, build_pc, rounds, monkeypatch):
    """The class weights' rows made from the pairs' class sets (kernels/score/set_weights.py) are read likewise."""
    from pyjuice.constraints.inference.dfa_exact.kernels.score import set_weights as SW
    from pyjuice.constraints.inference.dfa_exact.kernels.transitions import host as H
    monkeypatch.setattr(H, "HOST_ENTRIES", 0)                               # (tables on the device: the sets are theirs)
    monkeypatch.setattr(SW, "SET_WEIGHT_PAIRS_LEAST", 0)
    monkeypatch.setattr(SW, "SET_WEIGHTS", "force")
    taken, combine = [], QC.combine_set_weights
    monkeypatch.setattr(QC, "combine_set_weights", lambda *a: (taken.append(1), combine(*a))[1])
    n, vocab = KINDS[kind], 12
    delta = torch.randint(0, 3, (7, 5), generator = torch.Generator().manual_seed(0))                      # (few successors: a pair is led by several classes)
    delta[:, 0] = torch.arange(7).roll(1)
    cc = jc.compile(jc.DFA(vocab, torch.arange(vocab) % 5, delta, 0, [1, 2, 4]), build_pc(kind, n, vocab))
    data, missing = evidence(n, 3, vocab)

    def query():
        with juice.fast_inference():
            return cc.conditional(data, missing, return_log_marginal = True, precision = "fp32")
    together = query()
    assert rounds == [n] and taken == [1]
    apart(monkeypatch)
    each = query()
    assert len(rounds) == 1 + n and taken == [1, 1] and torch.isfinite(together[0]).any()
    for a, b in zip(together, each):
        same(a, b)


def uneven(latents, vocab, dist = dists.Categorical):
    """An HMM with ``latents[t]`` latent states at position ``t``."""
    n = len(latents)
    after, blocks = None, lambda k: dict(num_node_blocks = k // (k & -k), block_size = k & -k)              # (a block's nodes: a power of 2)
    for t in reversed(range(n)):
        x = inputs(t, dist = dist(num_cats = vocab), **blocks(latents[t]))
        after = summate(x if after is None else multiply(x, after), **blocks(latents[t - 1] if t > 0 else 1))
    torch.manual_seed(0)
    after.init_parameters(perturbation = 2.0)
    return juice.compile(after, verbose = False).to(DEV)


@pytest.mark.parametrize("soft", [False, True])
@pytest.mark.parametrize("latents", [(2, 40, 8, 5, 16), (300, 4, 64, 520, 1, 32)])
def test_groups_of_different_sizes(latents, soft, reference, rounds, monkeypatch):
    """Row groups of different numbers of rows, whole chunks of a dot or not, one program's or shared by several (the largest's): the reference's rows, and a round each's (whose larger
    groups are cut in more shares: up to rounding)."""
    n, vocab = len(latents), 50
    cc = jc.compile(jc.DFA.contains([[7, 31]], vocab) & jc.Not(jc.DFA.contains([[44]], vocab)), uneven(latents, vocab, dists.SoftEvidenceCategorical if soft else dists.Categorical))
    data, missing = evidence(n, 2, vocab)
    given = dict(categorical_evidence_logp = torch.randn(2, n, vocab, generator = torch.Generator().manual_seed(3)).to(DEV)) if soft else {}

    def query():
        with opened(cc, precision = "fp32", **given) as decoder:
            return decoder.conditional(data, missing)
    got = query()
    assert rounds == [n]
    want = reference.conditional(cc, data.to(DEV), missing.to(DEV), **(dict(inputs = given) if soft else {}))
    apart(monkeypatch)
    for other, tol in ((want, 2e-5), (query(), 5e-6)):
        assert torch.equal(torch.isneginf(got), torch.isneginf(other)) and not torch.isnan(got).any()
        fin = torch.isfinite(other)
        assert fin.any() and (got[fin] - other[fin]).abs().max() <= tol * other[fin].abs().clamp(min = 1).max()


def test_what_is_scored_together(build_pc, rounds):
    """Not outside a scope that keeps the token tables, one target position alone, positions tied to one group, or a group with most of the columns; the numbers it goes by."""
    n = KINDS["pd"]
    cc = jc.compile(CONSTRAINTS["either"](), build_pc("pd", n, V))
    data, missing = evidence(n, 2)
    cc.conditional(data, missing)
    assert rounds == [1] * n
    one = missing & (torch.arange(n) == 3)
    rounds.clear()
    with juice.fast_inference():
        cc.conditional(data, missing, targets = one)
        assert rounds == [1]
    tied = jc.compile(CONSTRAINTS["either"](), build_pc("hmm", 6, V))
    rounds.clear()
    with juice.fast_inference():
        tied.conditional(*evidence(6, 2))
        assert rounds == [1]
    assert S.fits_together([4, 4, 4]) and S.fits_together([1] * 100) and S.fits_together([40, 1])
    assert not S.fits_together([4]) and not S.fits_together([]) and not S.fits_together([1000] + [1] * 30)


def test_where_the_token_tables_are(build_pc):
    """The places point at every group's own table, those of a query's groups at least; a query with others adds theirs; they go with the tables."""
    n = KINDS["pd"]
    pc = build_pc("pd", n, V)
    cc = jc.compile(CONSTRAINTS["either"](), pc)
    data, missing = evidence(n, 2)
    state, score = cc.backend.state, score_tables(cc.backend.program())
    at = torch.arange(n)

    def check(positions):
        kept, table, places = state._token_places[torch.float32]
        assert kept == {int(score.group_of[t]) for t in positions}
        for t in positions:
            own = state._token_tables[(int(score.group_of[t]), torch.float32)]
            assert table.data_ptr() + 4 * int(places[t]) == own.data_ptr()
    with juice.fast_inference():
        first = cc.conditional(data, missing, targets = missing & (at < 3), precision = "fp32")
        check(range(3))
        before = state._token_places[torch.float32]
        cc.conditional(data, missing, targets = missing & (at < 2), precision = "fp32")
        assert state._token_places[torch.float32] is before                 # (they are there already)
        cc.conditional(data, missing, precision = "fp32")
        check(range(n))
        same(cc.conditional(data, missing, targets = missing & (at < 3), precision = "fp32"), first)
    assert not state._token_places and state._token_tables is None
    with torch.no_grad():                                                   # (other parameters, other tables)
        for layer in pc.input_layer_group:
            table = layer.params.view(-1, V)
            table[:] = torch.rand_like(table) + 0.1
            table /= table.sum(dim = 1, keepdim = True)
    want = cc.conditional(data, missing, precision = "fp32")
    with juice.fast_inference():
        same(cc.conditional(data, missing, precision = "fp32"), want)


def test_the_tables_by_position(build_pc):
    """:func:`score_places`: every position's rows of the class masses and input nodes, its row group's."""
    for kind in ("pd", "hand_permuted", "hmm", "walks"):
        cc = jc.compile(CONSTRAINTS["either"](), build_pc(kind, KINDS.get(kind, 6), V))
        prog = cc.backend.program()
        score, places = score_tables(prog), score_places(prog)
        assert score_places(prog) is places
        for t, g in enumerate(score.group_of):
            a = int(places.place[t]); b = a + len(score.rows[g])
            assert places.rows[a:b].tolist() == score.rows[g].tolist()
            assert places.nodes[a:b].tolist() == [max(int(u), 0) for u in score.nodes[g][t]]
        assert b == places.rows.numel() == places.nodes.numel()

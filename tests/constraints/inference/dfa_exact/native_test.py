"""Launches issued natively (``pyjuice.utils.launches``) are the ones their sites make: every query answers with the same bits as through the sites alone -- the first time its launches
are seen, when they are kept, and after, at other tensors --, whatever the circuit, the storage, the precision, the inputs and the order of the questions; and launch by launch what is
issued is what the site would launch there (:func:`as_their_sites`)."""

import contextlib

import pytest
import torch

import pyjuice.constraints as jc
import pyjuice.nodes.distributions as dists

if not torch.cuda.is_available():
    pytest.skip("launches are a GPU's", allow_module_level = True)

from pyjuice.constraints.inference.dfa_exact.compiled import program as P
from pyjuice.utils import launches

from .conftest import opened

if launches.core() is None:
    pytest.skip("the native launches do not build here", allow_module_level = True)

V = 12
KINDS = {"hmm": 6, "hmm_untied": 6, "hmm_block_sparse": 6, "left_linear": 6, "pd": 8, "pd_prod_dominated": 8, "pd_blockified": 8, "hand": 5, "hand_permuted": 5, "hand_unit": 4,
         "hand_left": 5, "hand_shared": 4}
CONSTRAINTS = {"narrow": lambda: jc.DFA.contains([[1, 2]], V), "wide": lambda: jc.DFA.contains([[1, 2], [5, 3], [7, 7, 9]], V) & ~jc.DFA.contains([[6, 6]], V)}


@contextlib.contextmanager
def natively(on: bool):
    kept, launches.ENABLED = launches.ENABLED, on
    try:
        yield
    finally:
        launches.ENABLED = kept


def questions(n: int, B: int, seed: int, rows: bool):
    """Sessions' calls, ``(new session, data, missing, targets)`` each: positions observed one at a time in some order, by every row or a few, some or all of the missing ones asked, a
    marginal in between (``targets`` "marginal"), and, ``rows``, the batch permuted, grown and shrunk."""
    g = torch.Generator().manual_seed(seed)
    for order in (torch.arange(n), torch.randperm(n, generator = g)):
        x, miss = torch.randint(0, V, (B, n), generator = g), torch.ones(B, n, dtype = torch.bool)
        for k, t in enumerate(order.tolist()):
            ask = miss.clone()
            if k % 3 == 1:
                ask &= torch.rand(miss.shape, generator = g) < 0.5
            elif k % 3 == 2:
                ask = torch.zeros_like(miss)
                ask[:, t] = miss[:, t]
            yield k == 0, x, miss.clone(), ask if ask.any() else miss.clone()
            if k % 4 == 1:
                yield False, x, miss.clone(), "marginal"
            seen = torch.ones(len(x), dtype = torch.bool) if k % 2 == 0 else torch.rand(len(x), generator = g) < 0.7
            miss[seen, t] = False
            if rows and k == n // 2:
                at = torch.randint(0, len(x), (len(x) + 2 if k % 2 else max(len(x) - 2, 1),), generator = g)
                x, miss = x[at], miss[at]


def answers(cc, calls, inputs: dict, **options) -> list:
    """What a decoder says to ``calls``, and the circuit itself to the last of each session."""
    out, stack = [], contextlib.ExitStack()
    with stack:
        decoder = None
        for new, x, miss, ask in calls:
            if new:
                stack.close()
                stack = contextlib.ExitStack()
                decoder = stack.enter_context(opened(cc, **inputs))
            if isinstance(ask, str):
                out.append(decoder.marginal(x, miss, **options))
            else:
                out += decoder.conditional(x, miss, targets = ask, return_log_marginal = True, **options)
        stack.close()
    return [t.clone() for t in out]


def as_their_sites(m) -> list:
    """From now on nothing is issued from what was kept: every site runs again, and what it launches must be what would have been issued in its place -- the compiled kernels, the grids,
    every byte of the arguments. (The same answers do not say so: a kernel compiled for tensors that lie otherwise can be right by luck.) Returns how many launches were compared, as they
    are."""
    compared, record, call = [0], launches.Sites.record, launches.Site.__call__

    def recorded(self, site, numbers, own, tables, given, make, count = None):
        at, failed = [0 if t is None else t.data_ptr() for t in own], self.refused.get(site, [0])[0]
        kept = self.engine.arguments(site, numbers, at, tables, given)
        record(self, site, numbers, own, tables, given, make, count)
        if kept is not None and self.refused.get(site, [0])[0] <= failed:        # (recorded again, that is)
            now = self.engine.arguments(site, numbers, at, tables, given)
            assert kept == now, (site, numbers, given)
            compared[0] += len(now)

    def none_kept(self, site, numbers, own, first, tables, given, base = 0):
        if self.version != launches.version:
            self.start_over()
        return first, first + int(site[first] < 0)                               # (to be recorded, whether it came before or not)

    def one(self, numbers, given, make, counted = False):
        if self.sites is None or self.sites.version != launches.version or not launches.available(launches.CUDA):
            call(self, numbers, given, make, counted)
        else:
            count = launches.Count(numbers[0]) if counted else None
            self.sites.record(0, numbers, (), [], given, lambda asked: make(*(() if not counted else (numbers[0],) if asked is None else (count,))), count)
    m.setattr(launches.Sites, "run", none_kept)
    m.setattr(launches.Sites, "record", recorded)
    m.setattr(launches.Site, "__call__", one)
    return compared


def check(cc, calls, monkeypatch, inputs = {}, native = 0.9, **options):
    """The answers to ``calls`` natively are the sites' own, twice over; the second time at least the share ``native`` of the passes' launches is issued so. And what is issued is what the
    sites would launch."""
    calls = list(calls)
    with natively(False):
        want = answers(cc, calls, inputs, **options)
        again = answers(cc, calls, inputs, **options)
    assert all(torch.equal(a, b) for a, b in zip(want, again)), "the sites' own answers change from run to run"
    ran, sites = [0, 0], launches.Sites
    run, record = sites.run, sites.record

    def counted_run(self, site, numbers, own, first, *rest):
        at, end = run(self, site, numbers, own, first, *rest)
        ran[0] += at - first
        ran[1] += end - at
        return at, end

    def counted_record(self, *args):
        ran[1] += 1
        record(self, *args)
    with natively(True), monkeypatch.context() as m:
        m.setattr(sites, "run", counted_run)
        m.setattr(sites, "record", counted_record)
        assert launches.available(cc.pc.device)
        for time in range(3):
            ran[:] = 0, 0
            got = answers(cc, calls, inputs, **options)
            for i, (a, b) in enumerate(zip(got, want)):
                assert torch.equal(a, b), (time, i, float((a - b).nan_to_num(0, 0, 0).abs().max()), int((torch.isinf(a) != torch.isinf(b)).sum()))
    refused = {k: v for kept in cc.backend.program().__dict__.get("native", {}).values() for k, v in kept.refused.items()}
    assert ran[0] >= native * (ran[0] + ran[1]), (ran, refused)
    with natively(True), monkeypatch.context() as m:
        compared = as_their_sites(m)
        answers(cc, calls, inputs, **options)
        assert compared[0] >= native * ran[0], (compared, ran)                    # (a launch at least a call)


@pytest.mark.parametrize("precision", ["fp32", "tf32", "bf16"])
@pytest.mark.parametrize("storage", ["auto", "dense", "compact"])
@pytest.mark.parametrize("kind", KINDS)
def test_natively_as_through_the_sites(kind, storage, precision, build_pc, by_the_passes, monkeypatch):
    n = KINDS[kind]
    cc = jc.compile(CONSTRAINTS["wide" if storage == "compact" else "narrow"](), build_pc(kind, n, V))
    check(cc, questions(n, 4, 0, rows = True), monkeypatch, precision = precision, storage = storage)


@pytest.mark.parametrize("storage", ["dense", "compact"])
@pytest.mark.parametrize("kind", ["hmm", "pd", "hand", "hand_left"])
def test_a_batch_of_one_and_a_large_one(kind, storage, build_pc, by_the_passes, monkeypatch):
    n = KINDS[kind]
    cc = jc.compile(CONSTRAINTS["wide"](), build_pc(kind, n, V))
    check(cc, [*questions(n, 1, 1, rows = False), *questions(n, 33, 2, rows = False)], monkeypatch, storage = storage)


@pytest.mark.parametrize("inputs", ["gates", "one gate set", "soft evidence", "candidates"])
@pytest.mark.parametrize("storage", ["dense", "compact"])
@pytest.mark.parametrize("kind", ["hmm", "pd", "hand"])
def test_a_sessions_own_inputs(kind, storage, inputs, build_pc, by_the_passes, monkeypatch):
    n, B = KINDS[kind], 3
    g = torch.Generator().manual_seed(5)
    if inputs in ("gates", "one gate set"):
        pc = build_pc(kind, n, V, gates = {})
        batch = B if inputs == "gates" else 1
        given = dict(sum_external_params = {ns: torch.randn(ns.parameterization.tensor_shapes(ns, batch)[0], generator = g).cuda() for ns in pc.external_params_nodes})
        assert given["sum_external_params"]
    else:
        pc = build_pc(kind, n, V, input_dist = dists.SoftEvidenceCategorical)
        given = dict(categorical_evidence_logp = torch.randn(B, n, V, generator = g).cuda())
        if inputs == "candidates":                                               # (few classes possible: every sample's lists its own)
            ids = torch.argsort(torch.rand(B, n, V, generator = g), dim = 2)[..., :5].cuda()
            given = dict(categorical_evidence_logp = torch.randn(B, n, 5, generator = g).cuda(), soft_evidence_cat_ids = ids)
    cc = jc.compile(CONSTRAINTS["wide"](), pc)
    calls = list(questions(n, B, 3, rows = False))
    if inputs == "candidates":                                                   # (observed: of the candidates, else nothing is possible)
        calls = [(new, torch.where(miss, x, ids[..., 0].cpu()), miss, ask) for new, x, miss, ask in calls]
    check(cc, calls, monkeypatch, given, storage = storage)


@pytest.mark.parametrize("transitions", ["grouped", "entries"])
@pytest.mark.parametrize("storage", ["dense", "compact"])
@pytest.mark.parametrize("B", [1, 3])                                      # (of one sample the values with nothing observed are its own, made by the sites of all others)
@pytest.mark.parametrize("kind", ["hmm", "pd", "hand", "hand_left"])
def test_nothing_observed_after_something(kind, B, storage, transitions, build_pc, by_the_passes, monkeypatch):
    """Where the evidence leaves few of the automaton's steps, a pass's sites ask how many (:class:`~.queries.backend.native.AskedLists`); with nothing observed there are no such lists to ask of. Both kinds of
    question, in turn, each with the bits of its own sites, as often as they come."""
    monkeypatch.setattr(P, "GROUP_MIN_RATIO", 0 if transitions == "grouped" else 1 << 30)
    monkeypatch.setattr(P, "ENTRY_LOOP_MAX_LIVE", 2 if transitions == "entries" else 0)
    n = KINDS[kind]
    cc = jc.compile(CONSTRAINTS["wide"](), build_pc(kind, n, V))
    assert cc.backend.grouped == (transitions == "grouped") and cc.backend.program().entry_loop == (transitions == "entries")
    x = cc.sample(num_samples = B).cpu()

    def ask(p):
        miss = (torch.arange(n) >= p).expand(B, n)
        return [t.clone() for t in (cc.marginal(x, miss, storage = storage), *cc.conditional(x, miss, storage = storage, return_log_marginal = True))]
    order = [n // 2, 1, 0, 0, n - 1, 0, n // 2, 0]                         # (something observed first: what a site asked then is what it is asked for)
    with natively(False):
        want = {p: ask(p) for p in set(order)}
    for _ in range(3):
        for p in order:
            for got, of in zip(ask(p), want[p]):
                assert torch.equal(got, of), (p, float((got - of).abs().nan_to_num().max()))

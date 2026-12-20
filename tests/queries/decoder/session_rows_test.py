"""
What a decoder session's calls may say beside the evidence: the row each sample continues (`Decoder.select`), external
parameters read by row (`external_params_rows`) or one row for all samples, which variables changed (`changed_vars`), one
variable to draw (`Decoder.sample(target_vars = ...)`) -- against the queries given every sample's own evidence and parameters
of the moment, each written out a row a sample. Both ways a call is answered: by the path kernels, and (switched off) by the
layers' passes, whose values and parameters are gathered where the others are read through the rows. Besides: calls mixed, what
a reset forgets, per-sample inputs of the input layers, and the refusals.
"""

import importlib.util
import os
import random

import pytest
import torch

import pyjuice as juice
from pyjuice.queries.decoder import paths, session

# (the session tests' circuits, the path tests' chains: loaded by path -- the suite's importlib mode puts no test directory on
# `sys.path` --, their tests not collected again here)


def _module(name):
    spec = importlib.util.spec_from_file_location(f"_{name}_helpers", os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S, P, T = _module("session_test"), _module("session_params_test"), _module("paths_test")

DEV = T.DEV
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU")


@pytest.fixture(params = ["paths", "layers"])
def route(request, monkeypatch):
    if request.param == "paths" and not T._kernels():
        pytest.skip("needs a GPU with dependent launches")
    monkeypatch.setattr(paths, "ENABLED", request.param == "paths")
    return request.param


def _served(decoder) -> bool:
    return decoder._paths is not None and any(plan for plan in decoder._paths.plans.values())


class _Twin:
    """Every sample's own evidence and parameters, written out: what the queries are given after the session's calls."""

    def __init__(self, pc, batch, V, now):
        self.pc, self.V, self.now, self.calls = pc, V, dict(now), []
        self.x = torch.zeros(batch, V, dtype = torch.long, device = DEV)
        self.miss = torch.ones(batch, V, dtype = torch.bool, device = DEV)

    def select(self, rows):
        self.x, self.miss = self.x[rows], self.miss[rows]
        self.now = {ns: tuple(t[rows] for t in ts) for ns, ts in self.now.items()}

    def give(self, given, rows = None):
        batch = self.x.size(0)
        for ns, ts in given.items():
            own = ns.parameterization.per_sample_slots(ns)
            self.now[ns] = tuple(t.expand(batch, *t.shape[1:]).contiguous() if t.size(0) == 1 else
                                 t if rows is None or slot in own else t[rows] for slot, t in enumerate(ts))

    def observe(self, v, values):
        self.x, self.miss = self.x.clone(), self.miss.clone()
        self.x[:, v], self.miss[:, v] = values, False

    def asked(self, query, answer, targets = None):
        self.calls.append((query, targets, self.x, self.miss, dict(self.now), answer))

    def check(self, atol = 5e-6, atol_marginal = 2e-4):
        for k, (query, targets, x, miss, now, got) in enumerate(self.calls):
            kw = dict(sum_external_params = now) if now else {}
            if query == "marginal":
                want = juice.queries.marginal(self.pc, data = x, missing_mask = miss, **kw)
            else:
                want = juice.queries.conditional(self.pc, data = x, missing_mask = miss, target_vars = targets, **kw)
            assert got.shape == want.shape
            off = float((got - want).detach().abs().max())
            assert off <= (atol_marginal if query == "marginal" else atol), (k, query, targets, off)


def _circuit(form, E = 64, up = False, V = 5):
    C = 6
    pc, nodes = T._chain(form, V, 32, E, C, up)
    return pc, nodes, V, C


# ----------------------------------------------------------------------------------- rows selected

@pytest.mark.parametrize("form", ["plain", "lowrank", "prior", "terms"])
@pytest.mark.parametrize("E", [0, 64, 128])
@pytest.mark.parametrize("up", [False, True])
def test_a_tree_of_continuations(form, E, up, route):
    """Grown depth by depth from one sample, the batch growing and shrinking, each sample continuing a row of the last call's:
    every conditional the query's of the sample's own history, and the marginals of the leaves."""
    pc, nodes, V, C = _circuit(form, E, up)
    gen = torch.Generator(device = DEV).manual_seed(3)
    now = {ns: T._draw(ns, 1, gen) for ns in nodes}
    twin = _Twin(pc, 1, V, now)
    order = list(range(V - 1, -1, -1)) if up else list(range(V))
    with juice.decoder(pc, **(dict(sum_external_params = now) if now else {})) as decoder:
        for k, (t, batch) in enumerate(zip(order, (4, 11, 3, 17, 6))):
            twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [t]), [t])
            rows = torch.randint(0, twin.x.size(0), (batch,), device = DEV, generator = gen)
            decoder.select(rows)
            twin.select(rows)
            twin.observe(t, torch.randint(0, C, (batch,), device = DEV, generator = gen))
            if k == 2:                                           # (selected twice between two calls, too)
                rows = torch.randint(0, batch, (8,), device = DEV, generator = gen)
                decoder.select(rows)
                twin.select(rows)
        twin.asked("marginal", decoder.marginal(twin.x, missing_mask = twin.miss))
        assert _served(decoder) == (route == "paths")
    twin.check()


@pytest.mark.parametrize("form", ["prior", "terms"])
@pytest.mark.parametrize("says", [False, True])
def test_each_step_its_parameters_and_the_rows_it_continues(form, says, route):
    """A tree whose every step brings the parameters of that step -- factors one row for all, a prior a sample --, the rows
    selected between; the calls saying what changed or not. Later, one set of factors a block of samples, read by row."""
    pc, nodes, V, C = _circuit(form, 128)
    into, emit = nodes[1::2][::-1], nodes[0::2][::-1]            # (`_chain`: emission, transition, ... from the last variable's)
    gen = torch.Generator(device = DEV).manual_seed(4)

    def step(t, batch, R):
        own = lambda ns: ns.parameterization.per_sample_slots(ns)
        return {ns: tuple(torch.randn((batch if slot in own(ns) else R,) + tuple(sh[1:]), device = DEV, generator = gen)
                          for slot, sh in enumerate(ns.parameterization.tensor_shapes(ns, 1)))
                for ns in ([into[t - 1]] if t > 0 else []) + [emit[t]]}

    for blocks in (1, 3):
        twin = _Twin(pc, blocks, V, {ns: tuple(torch.zeros(sh, device = DEV) for sh in ns.parameterization.tensor_shapes(ns, blocks))
                                     for ns in nodes})
        block = torch.arange(blocks, device = DEV)
        with juice.decoder(pc) as decoder:
            for t in range(V):
                batch = twin.x.size(0)
                given = step(t, batch, blocks)
                kw = dict(sum_external_params = given)
                if blocks > 1:
                    kw["external_params_rows"] = block
                if says:
                    kw["changed_vars"] = [t - 1] if t else []
                twin.give(given, block if blocks > 1 else None)
                twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [t], **kw), [t])
                rows = torch.randint(0, batch, (int(torch.randint(1, 12, (1,))),), device = DEV, generator = gen)
                decoder.select(rows)
                twin.select(rows)
                block = block[rows]
                twin.observe(t, torch.randint(0, C, (rows.numel(),), device = DEV, generator = gen))
        twin.check()


@pytest.mark.parametrize("kind", ["blockscale", "lowrank", "lowrank_mixture", "softevi", "softevi_topk", "hclt"])
def test_rows_selected_through_the_layers(kind):
    """What the path kernels do not take -- parameters the layers copy, per-sample evidence of the input layers, other
    structures: the rows of everything the session holds, gathered; marginals and conditionals of several targets."""
    pc, V, B, inputs, _ = S._model(kind)
    gen = torch.Generator(device = DEV).manual_seed(6)
    rng = __import__("numpy").random.default_rng(1)
    x = S._data(B, V, False, rng, inputs)
    miss = torch.ones(B, V, dtype = torch.bool, device = DEV)
    take = lambda v, rows: {k: take(t, rows) for k, t in v.items()} if isinstance(v, dict) else \
        tuple(t[rows] for t in v) if isinstance(v, tuple) else v[rows]
    calls = []
    with juice.decoder(pc, **inputs) as decoder:
        for t in range(V):
            for query, targets in (("conditional", [t]), ("marginal", None), ("conditional", list(range(t, V)))):
                got = decoder.marginal(x, missing_mask = miss) if query == "marginal" else \
                    decoder.conditional(x, missing_mask = miss, target_vars = targets)
                calls.append((query, targets, x, miss, inputs, got))
            rows = torch.randint(0, x.size(0), ((24, 16, 35, 20)[t % 4],), device = DEV, generator = gen)
            decoder.select(rows)
            x, miss, inputs = x[rows], miss[rows].clone(), {k: take(v, rows) for k, v in inputs.items()}
            miss[:, t] = False
    for query, targets, x, miss, kw, got in calls:
        if query == "marginal":
            want = juice.queries.marginal(pc, data = x, missing_mask = miss, **kw)
            assert torch.allclose(got, want, atol = 2e-3 if kind == "blockscale" else 2e-4, rtol = 1e-5)
        else:
            want = juice.queries.conditional(pc, data = x, missing_mask = miss, target_vars = targets, **kw)
            assert torch.allclose(got, want, atol = 1e-3 if kind == "blockscale" else 1e-4), (targets, float((got - want).abs().max()))


def test_evidence_compared_with_the_row_continued(route):
    """Calls that do not say what changed, after a selection: each sample's evidence is compared with that of the row it
    continues -- here it becomes, for every sample, what another row had."""
    pc, nodes, V, C = _circuit("lowrank", 0)
    gen = torch.Generator(device = DEV).manual_seed(3)
    now = {ns: T._draw(ns, 3, gen) for ns in nodes}
    twin = _Twin(pc, 3, V, now)
    with juice.decoder(pc, sum_external_params = now) as decoder:
        twin.observe(0, torch.tensor([1, 2, 3], device = DEV))
        twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [1]), [1])
        rows = torch.tensor([2, 1, 2, 1], device = DEV)
        decoder.select(rows)
        twin.select(rows)
        twin.observe(0, torch.ones(4, dtype = torch.long, device = DEV))         # (row 0's value, no sample's own)
        twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [1]), [1])
        twin.asked("marginal", decoder.marginal(twin.x, missing_mask = twin.miss))
    twin.check()


@pytest.mark.parametrize("E", [64, 128])
def test_one_value_changed_again_and_again(E, route):
    """One variable's value new at every call, rows selected between, the parameters of the sum over it those of the opening:
    what was made of them then is read through all the rows selected since, however often it was read on the way."""
    pc, nodes, V, C = _circuit("prior", E)
    gen, batch = torch.Generator(device = DEV).manual_seed(3), 5
    now = {ns: T._draw(ns, batch, gen) for ns in nodes}
    twin = _Twin(pc, batch, V, now)
    with juice.decoder(pc, sum_external_params = now) as decoder:
        twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [0]), [0])
        for k in range(4):
            rows = torch.randint(0, batch, (batch,), device = DEV, generator = gen)
            decoder.select(rows)
            twin.select(rows)
            twin.observe(0, torch.randint(0, C, (batch,), device = DEV, generator = gen))
            twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [1]), [1])
        twin.asked("marginal", decoder.marginal(twin.x, missing_mask = twin.miss))
    twin.check()


def test_a_group_then_one_of_its_nodes(route):
    """A registered group's parameters given by one call, those of one of its nodes by the next, then -- both calls answered by
    the path kernels -- a query of the layers': the later ones, where two entries name a node."""
    pc, nodes, V, C = _circuit("prior", 0)
    gen = torch.Generator(device = DEV).manual_seed(3)
    first, group, one = ({ns: T._draw(ns, 4, gen) for ns in nodes} for _ in range(3))
    name = f"all_{route}"
    if name not in pc.external_params_groups:
        pc.register_external_params_group(name, nodes)
    twin = _Twin(pc, 4, V, first)
    with juice.decoder(pc, sum_external_params = first) as decoder:
        twin.give(group)
        twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [1], sum_external_params = {
            name: tuple(torch.cat(slot, 1) for slot in zip(*(group[ns] for ns in nodes)))}), [1])
        for ns in nodes[::2]:
            twin.give({ns: one[ns]})
            twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [1],
                                                          sum_external_params = {ns: one[ns]}), [1])
        for v in range(V):
            twin.observe(v, torch.randint(0, C, (4,), device = DEV, generator = gen))
        twin.asked("marginal", decoder.marginal(twin.x))
    twin.check()


@pytest.mark.parametrize("form", ["prior", "terms"])
def test_a_tensor_written_to_is_refused_where_it_is_read(form):
    """The path kernels read the caller's tensors where they are: a call that would read one written to since it was given is
    refused -- one that does not read it answers with what it keeps --, and given again it is the new parameters."""
    if not T._kernels():
        pytest.skip("needs a GPU with dependent launches")
    pc, nodes, V, C = _circuit(form, 128)
    gen = torch.Generator(device = DEV).manual_seed(3)
    now = {ns: T._draw(ns, 4, gen) for ns in nodes}
    twin = _Twin(pc, 4, V, {ns: tuple(t.clone() for t in ts) for ns, ts in now.items()})
    emit, into = nodes[0::2][::-1], nodes[1::2][::-1]            # (by variable; into[t]: the sum into variable t + 1's latent)
    ask = lambda t, **kw: decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [t], **kw)
    with juice.decoder(pc, sum_external_params = now) as decoder:
        twin.asked("conditional", ask(0), [0])
        twin.observe(0, torch.tensor([1, 2, 3, 4], device = DEV))
        twin.asked("conditional", ask(1), [1])
        with torch.no_grad():
            now[emit[0]][0].mul_(-1.0)                           # (variable 0's emission: its insides are kept)
        twin.observe(1, torch.tensor([1, 2, 3, 4], device = DEV))
        twin.asked("conditional", ask(2), [2])
        with torch.no_grad():
            now[into[2]][-1].mul_(-1.0)                          # (the prior of the sum into variable 3's latent: the next step's)
        twin.observe(2, torch.tensor([1, 2, 3, 4], device = DEV))
        for _ in range(2):
            with pytest.raises(RuntimeError, match = "written to in place"):
                ask(3)
        both = {into[2]: now[into[2]], emit[0]: now[emit[0]]}
        twin.give({ns: tuple(t.clone() for t in ts) for ns, ts in both.items()})
        twin.asked("conditional", ask(3, sum_external_params = both), [3])
    twin.check()


def test_many_selections_without_a_reset(route, monkeypatch):
    """A session that goes on selecting rows keeps no more of their maps than it has values of different times, and answers right:
    values made long before, read through all of them."""
    monkeypatch.setattr(session, "_MAPS_MOST", 3)
    pc, nodes, V, C = _circuit("prior", 128)
    gen, batch = torch.Generator(device = DEV).manual_seed(3), 5
    now = {ns: T._draw(ns, batch, gen) for ns in nodes}
    twin = _Twin(pc, batch, V, now)
    with juice.decoder(pc, sum_external_params = now) as decoder:
        for k in range(40):
            if k % 9 == 4:                                       # (the last variables' values left alone for many selections)
                v = (k // 9) % 3
                twin.observe(v, torch.randint(0, C, (twin.x.size(0),), device = DEV, generator = gen))
            t = 3 + k % 2
            twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [t]), [t])
            rows = torch.randint(0, twin.x.size(0), (4 + k % 3,), device = DEV, generator = gen)
            decoder.select(rows)
            twin.select(rows)
            assert len(decoder._maps) <= 3 and len(decoder._since) <= 2 * V + 8
    twin.check()


@pytest.mark.parametrize("most", [0, 2, 256])
def test_a_reset_after_selections(most, route, monkeypatch):
    """`reset()` keeps the parameters, read through all the rows selected since they were given -- whether the session still has
    those one by one or composed --, and the selections after it."""
    monkeypatch.setattr(session, "_MAPS_MOST", most)
    pc, nodes, V, C = _circuit("prior", 0)
    gen, batch = torch.Generator(device = DEV).manual_seed(3), 5
    now = {ns: T._draw(ns, batch, gen) for ns in nodes}
    twin = _Twin(pc, batch, V, now)
    with juice.decoder(pc, sum_external_params = now) as decoder:
        for k in range(9):
            if k == 4:                                           # (some of them of another time)
                given = {nodes[1]: T._draw(nodes[1], twin.x.size(0), gen)}
                twin.give(given)
            kw = dict(sum_external_params = given) if k == 4 else {}
            twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [2], **kw), [2])
            rows = torch.randint(0, twin.x.size(0), (3 + k % 4,), device = DEV, generator = gen)
            decoder.select(rows)
            twin.select(rows)
            if k % 3 == 1:
                decoder.reset()
                twin.x, twin.miss = torch.zeros_like(twin.x), torch.ones_like(twin.miss)
                twin.observe(k % 2, torch.randint(0, C, (rows.numel(),), device = DEV, generator = gen))
        twin.asked("marginal", decoder.marginal(twin.x, missing_mask = twin.miss))
    twin.check()


def test_parameters_given_again_after_a_selection(route):
    """The same tensors given again once rows were selected are not the same parameters -- sample `b` reads row `b` again --;
    of one row, they are."""
    pc, nodes, V, C = _circuit("prior", 0)
    gen, batch = torch.Generator(device = DEV).manual_seed(3), 4
    now, rows = {ns: T._draw(ns, batch, gen) for ns in nodes}, torch.tensor([2, 2, 0, 1], device = DEV)
    twin = _Twin(pc, batch, V, now)
    with juice.decoder(pc, sum_external_params = now) as decoder:
        twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [0]), [0])
        twin.observe(0, torch.tensor([1, 2, 3, 4], device = DEV))
        twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [1]), [1])
        decoder.select(rows)
        twin.select(rows)
        twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [1]), [1])
        twin.give(now)
        twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [1],
                                                      sum_external_params = now), [1])
        one = {ns: tuple(t[:1].clone() for t in ts) for ns, ts in now.items()}
        for _ in range(2):
            twin.give(one)
            twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [2],
                                                          sum_external_params = one), [2])
            entry = decoder._given[nodes[0]]
            decoder.select(rows)
            twin.select(rows)
        twin.give(one)
        twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [2],
                                                      sum_external_params = one), [2])
        assert decoder._given[nodes[0]] is entry                 # (taken for what it has)
    twin.check()


def test_tensors_given_again_by_other_rows():
    """The very tensors of the last call given again, read by other rows, or by none: not the same parameters -- also where the
    layers copied them, and the session knows them by that they are the same (`blockscale`)."""
    for kind in ("blockscale", "lowrank"):
        pc, V, B, inputs, _ = S._model(kind)
        gen, ext = torch.Generator(device = DEV).manual_seed(6), inputs["sum_external_params"]
        x = torch.randint(0, 4, (B, V), device = DEV, generator = gen)
        miss = torch.ones(B, V, dtype = torch.bool, device = DEV)
        miss[:, 0] = False
        some, other = (torch.randint(0, B, (B,), device = DEV, generator = gen) for _ in range(2))
        answers = []
        with juice.decoder(pc) as decoder:
            for rows in (some, some, None, None, other, some, None):
                kw = {} if rows is None else dict(external_params_rows = rows)
                got = decoder.conditional(x, missing_mask = miss, target_vars = [1], sum_external_params = ext, **kw)
                answers.append((rows, got))
        for k, (rows, got) in enumerate(answers):
            mine = ext if rows is None else {
                ns: tuple(t if slot in ns.parameterization.per_sample_slots(ns) else t[rows] for slot, t in enumerate(session._tensors(v)))
                for ns, v in ext.items()}
            want = juice.queries.conditional(pc, data = x, missing_mask = miss, target_vars = [1], sum_external_params = mine)
            assert torch.allclose(got, want, atol = 1e-3 if kind == "blockscale" else 1e-4), (kind, k, float((got - want).abs().max()))


@pytest.mark.parametrize("E", [0, 128])
def test_one_sample_and_tensors_of_one_row(E, route):
    """A batch of one sample that reads row 2 of some of the tensors, another having one row for all: from the start, and after
    the batch was selected down to one."""
    pc, nodes, V, C = _circuit("prior", E)
    gen = torch.Generator(device = DEV).manual_seed(9)
    given = {ns: (A[:1].clone(), B, C0) for ns, (A, B, C0) in ((ns, T._draw(ns, 3, gen)) for ns in nodes)}
    for batch in (1, 4):
        twin = _Twin(pc, batch, V, {})
        rows = torch.tensor([2, 0, 1, 2][:batch], device = DEV)
        mine = {ns: (A, B, C0[:1].expand(batch, -1).contiguous()) for ns, (A, B, C0) in given.items()}
        twin.give(mine, rows)
        with juice.decoder(pc) as decoder:
            twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [1], sum_external_params = mine,
                                                          external_params_rows = rows), [1])
            one = torch.tensor([batch - 1], device = DEV)
            decoder.select(one)
            twin.select(one)
            twin.observe(1, torch.tensor([3], device = DEV))
            twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [2]), [2])
            twin.asked("marginal", decoder.marginal(twin.x, missing_mask = twin.miss))
        twin.check()


# ----------------------------------------------------------------------------------- what changed, by the caller's word

def test_calls_that_say_what_changed(route):
    """A session whose calls say what changed -- more than did, too --, mixed with calls that do not and compare: the queries'
    answers; and no call that says so reads the evidence back or keeps a copy of it."""
    pc, nodes, V, C = _circuit("lowrank", 64)
    gen, batch = torch.Generator(device = DEV).manual_seed(9), 5
    now = {ns: T._draw(ns, batch, gen) for ns in nodes}
    twin = _Twin(pc, batch, V, now)
    with juice.decoder(pc, sum_external_params = now) as decoder:
        changed = []
        for k, (v, t, how) in enumerate([(0, 1, "says"), (1, 2, "says"), (2, 3, "compares"), (0, 4, "says"), (3, 4, "more"),
                                         (3, 4, "compares"), (1, 4, "compares"), (2, 4, "says")]):
            twin.observe(v, torch.randint(0, C, (batch,), device = DEV, generator = gen))
            kw = {} if how == "compares" else dict(changed_vars = [v] if how == "says" else [v, 0, v])
            twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [t], **kw), [t])
            assert (decoder._previous is None) == (how != "compares")
            if k % 3 == 2:
                twin.asked("marginal", decoder.marginal(twin.x, missing_mask = twin.miss, changed_vars = []))
    twin.check()


def test_a_variable_that_goes_missing_again(route):
    """Evidence taken back: said by the caller, and found by comparing."""
    pc, nodes, V, C = _circuit("prior", 128)
    gen, batch = torch.Generator(device = DEV).manual_seed(9), 3
    now = {ns: T._draw(ns, batch, gen) for ns in nodes}
    twin = _Twin(pc, batch, V, now)
    with juice.decoder(pc, sum_external_params = now) as decoder:
        for says in (True, False):
            for v in range(4):
                twin.observe(v, torch.randint(0, C, (batch,), device = DEV, generator = gen))
            kw = dict(changed_vars = [0, 1, 2, 3]) if says else {}
            twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [4], **kw), [4])
            twin.miss = twin.miss.clone()
            twin.miss[:, 1:] = True
            kw = dict(changed_vars = [1, 2, 3]) if says else {}
            for t in (1, 3):
                twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [t], **kw), [t])
                kw = dict(changed_vars = []) if says else {}
    twin.check()


# ----------------------------------------------------------------------------------- draws

def test_a_variable_drawn_and_its_conditional(route):
    """`target_vars`: that variable drawn where missing, the others as given, the conditional `conditional`'s; several: all of
    them, the rest left; the draws those of `random`'s and torch's seeds."""
    pc, nodes, V, C = _circuit("prior", 64)
    gen, batch = torch.Generator(device = DEV).manual_seed(9), 6
    now = {ns: T._draw(ns, batch, gen) for ns in nodes}
    twin = _Twin(pc, batch, V, now)
    twin.observe(0, torch.randint(0, C, (batch,), device = DEV, generator = gen))
    partly = twin.miss.clone()
    partly[:3, 2] = False
    twin.x[:, 2] = 5

    def draws(decoder):
        random.seed(3)
        torch.manual_seed(3)
        return [decoder.sample(twin.x, missing_mask = twin.miss, target_vars = [1], return_conditional = True),
                decoder.sample(twin.x, missing_mask = twin.miss, target_vars = [1]),
                decoder.sample(twin.x, missing_mask = partly, target_vars = [2]),
                decoder.sample(twin.x, missing_mask = partly, target_vars = [1, 2])]

    with juice.decoder(pc, sum_external_params = now) as decoder:
        (a, probs), b, c, d = first = draws(decoder)
        twin.asked("conditional", probs, [1])
        twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [1]), [1])
        again = draws(decoder)
    assert torch.equal(again[0][0], a) and torch.equal(again[1], b)
    for s, free in ((a, [1]), (b, [1]), (c, [2]), (d, [1, 2])):
        rest = [v for v in range(V) if v not in free]
        assert torch.equal(s[:, rest], twin.x[:, rest]) and s.dtype == twin.x.dtype
    assert bool((c[:3, 2] == 5).all()) and bool((d[:3, 2] == 5).all())
    twin.check()


def test_draws_without_evidence(route):
    """`sample(num_samples = ...)` at any moment of a session -- before its first call, between its calls, after rows were selected,
    parameters changed, a reset --: the query's draws (its seeds') from the parameters each sample has then, and the calls after it
    answer as if it had not been."""
    pc, nodes, V, C = _circuit("prior", 64)
    gen, batch = torch.Generator(device = DEV).manual_seed(9), 6
    now = {ns: T._draw(ns, batch, gen) for ns in nodes}
    draws = []

    def seeded(draw, *args, **kw):
        random.seed(5)
        torch.manual_seed(5)
        return draw(*args, **kw)

    def drawn(twin, say = False):
        n = twin.x.size(0)
        draws.append((n, dict(twin.now), seeded(decoder.sample, **(dict(num_samples = n) if say or not twin.now else {}))))

    for evidence_between in (False, True):                       # (between the changes: calls answered by either way, or none)
        twin = _Twin(pc, batch, V, now)
        ask = lambda: twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [1]), [1])
        with juice.decoder(pc, sum_external_params = now) as decoder:
            drawn(twin)
            ask()
            drawn(twin)
            rows = torch.tensor([5, 0, 0], device = DEV)
            decoder.select(rows)
            twin.select(rows)
            drawn(twin, say = True)
            if evidence_between:
                twin.observe(0, torch.tensor([1, 2, 3], device = DEV))
                ask()
                twin.asked("marginal", decoder.marginal(twin.x, missing_mask = twin.miss))
            else:
                ask()
            given = {nodes[0]: T._draw(nodes[0], 3, gen)}
            twin.give(given)
            twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [2], sum_external_params = given), [2])
            decoder.reset()
            drawn(twin)
            ask()
            decoder.select(rows % 3)
            twin.select(rows % 3)
            decoder.reset()
            drawn(twin)
            decoder.reset(keep_external_params = False)
            twin.now = {}
            drawn(twin)
            ask()
            drawn(twin)
        twin.check()
    one = {ns: tuple(t[:1].clone() for t in ts) for ns, ts in now.items()}
    with juice.decoder(pc, sum_external_params = one) as decoder:        # (one row for all the samples drawn)
        draws.append((7, {ns: tuple(t.expand(7, *t.shape[1:]).contiguous() for t in ts) for ns, ts in one.items()},
                      seeded(decoder.sample, num_samples = 7)))
    some = {nodes[0]: now[nodes[0]]}                             # (one node of a layer's: the others' the circuit's own)
    layer = next(layer for lg in pc.inner_layer_groups for layer in lg if nodes[0] in layer.nodes)
    assert len(layer.nodes) > 1
    zeros = {ns: tuple(torch.zeros(sh, device = DEV) for sh in ns.parameterization.tensor_shapes(ns, batch)) for ns in layer.nodes}
    with juice.decoder(pc, sum_external_params = some) as decoder:
        for _ in range(2):
            draws.append((batch, {**zeros, **some}, seeded(decoder.sample)))
            decoder.conditional(torch.zeros(batch, V, dtype = torch.long, device = DEV), missing_mask = torch.ones(V, dtype = torch.bool, device = DEV),
                                target_vars = [1])
    with juice.decoder(pc, sum_external_params = some) as decoder:       # (a first call refused: they are the session's still)
        with pytest.raises(AssertionError, match = "takes tensors of shapes"):
            decoder.marginal(torch.zeros(batch + 1, V, dtype = torch.long, device = DEV))
        draws.append((batch, {**zeros, **some}, seeded(decoder.sample)))
    for k, (n, params, got) in enumerate(draws):
        want = seeded(juice.queries.sample, pc, num_samples = n, **(dict(sum_external_params = params) if params else {}))
        assert torch.equal(got, want), k


# ----------------------------------------------------------------------------------- restarts and refusals

def test_a_reset_that_forgets_the_parameters(route):
    """`reset(keep_external_params = False)`: the circuit's own parameters from there, at any batch size; `reset()` keeps them, the rows
    selected with them."""
    pc, nodes, V, C = _circuit("terms", 0)
    gen, batch = torch.Generator(device = DEV).manual_seed(9), 6
    now = {ns: T._draw(ns, batch, gen) for ns in nodes}
    rows = torch.tensor([5, 0, 0], device = DEV)
    twin = _Twin(pc, batch, V, now)
    with juice.decoder(pc, sum_external_params = now) as decoder:
        twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [0]), [0])
        decoder.select(rows)
        twin.select(rows)
        decoder.reset()
        twin.observe(0, torch.tensor([1, 2, 3], device = DEV))
        twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [1]), [1])
        with pytest.raises(ValueError, match = "another batch size"):
            decoder.conditional(twin.x[:2], missing_mask = twin.miss[:2], target_vars = [1])
        twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [1]), [1])
        decoder.reset(keep_external_params = False)
        twin.x, twin.miss, twin.now = twin.x[:2], twin.miss[:2], {}
        twin.asked("conditional", decoder.conditional(twin.x, missing_mask = twin.miss, target_vars = [1]), [1])
        twin.asked("marginal", decoder.marginal(twin.x, missing_mask = twin.miss))
    twin.check()


def test_what_is_refused(route):
    pc, nodes, V, C = _circuit("prior", 0)
    gen, batch = torch.Generator(device = DEV).manual_seed(9), 4
    now = {ns: T._draw(ns, batch, gen) for ns in nodes}
    x = torch.randint(0, C, (batch, V), device = DEV)
    miss = torch.ones(batch, V, dtype = torch.bool, device = DEV)
    ask = lambda decoder, **kw: decoder.conditional(x, missing_mask = miss, target_vars = [1], **kw)
    with juice.decoder(pc) as decoder:
        with pytest.raises(RuntimeError, match = "rows of the last call"):
            decoder.select(torch.tensor([0], device = DEV))
        want = ask(decoder, sum_external_params = now)
        for bad in ([0, 1], torch.tensor([0.0]), torch.tensor([[0]]), torch.tensor([], dtype = torch.long), torch.tensor([True])):
            with pytest.raises(TypeError, match = "1-D tensor of integers"):
                decoder.select(bad)
        for bad in (torch.tensor([0, 4]), torch.tensor([-1])):
            with pytest.raises(IndexError, match = "of a batch of 4"):
                decoder.select(bad)
        with pytest.raises(ValueError, match = "changed_vars"):                       # (the parameters given with it not taken)
            ask(decoder, changed_vars = [V], sum_external_params = {ns: tuple(-t for t in ts) for ns, ts in now.items()})
        for bad, error in ((torch.zeros(3, dtype = torch.long), TypeError), (torch.zeros(4), TypeError), (torch.tensor([0, 1, 2, 4]), IndexError)):
            with pytest.raises(error, match = "external_params_rows"):
                ask(decoder, sum_external_params = now, external_params_rows = bad)
        with pytest.raises(TypeError, match = "it gives none"):
            ask(decoder, external_params_rows = torch.arange(4, device = DEV))
        for shapes in (dict(missing_mask = miss[:1]), dict(missing_mask = miss[:, 1:]), dict(data = x[:, 1:], missing_mask = miss[:, 1:])):
            with pytest.raises(ValueError, match = "missing mask"):                   # (nothing compared: nothing else would notice)
                decoder.conditional(**{**dict(data = x), **shapes}, target_vars = [1], changed_vars = [])
        with pytest.raises(AssertionError, match = "takes tensors of shapes"):       # (two rows: neither one for all nor one a sample)
            ask(decoder, sum_external_params = {nodes[0]: tuple(t[:2] for t in now[nodes[0]])})
        with pytest.raises(TypeError, match = "one variable drawn"):
            decoder.sample(x, missing_mask = miss, return_conditional = True)
        with pytest.raises(TypeError, match = "given evidence"):
            decoder.sample(target_vars = [1])
        assert torch.allclose(ask(decoder), want, atol = 1e-7)                        # (nothing changed by any of them)
        rows = torch.tensor([3, 2, 1, 0], device = DEV)
        decoder.select(rows)
        rows.zero_()
        with pytest.raises(RuntimeError, match = "written to in place"):
            ask(decoder)


@pytest.mark.parametrize("what", ["select", "external_params_rows"])
def test_a_row_outside_on_the_device_is_an_error(what, route):
    """Rows on the device are checked there: a process that gives one outside the batch, or the external parameters, ends in
    an error instead of reading another sample's values."""
    import subprocess
    import sys
    code = f"""
import importlib.util, torch
import pyjuice as juice
from pyjuice.queries.decoder import paths
spec = importlib.util.spec_from_file_location("R", {os.path.abspath(__file__)!r}); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
paths.ENABLED = {route == "paths"}
pc, nodes, V, C = R._circuit("prior", 0)
x, miss = torch.zeros(4, V, dtype = torch.long, device = R.DEV), torch.ones(4, V, dtype = torch.bool, device = R.DEV)
now = {{ns: R.T._draw(ns, 4, torch.Generator(device = R.DEV)) for ns in nodes}}
last = int(__import__("sys").argv[1])
rows = torch.tensor([0, 1, 2, last], device = R.DEV)
with juice.decoder(pc, sum_external_params = now) as decoder:
    if {what == "select"}:
        decoder.conditional(x, missing_mask = miss, target_vars = [1])
        decoder.select(rows)
        decoder.conditional(x, missing_mask = miss, target_vars = [1])
    else:
        decoder.conditional(x, missing_mask = miss, target_vars = [1], sum_external_params = now, external_params_rows = rows)
    torch.cuda.synchronize()
print("answered")
"""
    for last, fine in ((3, True), (4, False), (-1, False)):
        ran = subprocess.run([sys.executable, "-c", code, str(last)], capture_output = True, text = True, timeout = 300)
        assert ("answered" in ran.stdout) == fine == (ran.returncode == 0), (last, ran.returncode, ran.stderr[-600:])
        assert fine or "device-side assert" in ran.stderr, ran.stderr[-600:]

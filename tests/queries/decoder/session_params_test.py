"""
Decoder sessions (`juice.decoder`) whose calls bring new external parameters, against the queries given every node
group's parameters of the moment. Circuits: the session tests' chains, their transitions under every external
parameterization a session serves (one node group a layer), and chains with an emission sum a variable -- every emission
in ONE layer, as in a circuit decoded token by token --, both the transitions and the emissions external; tied copies
that share one set of external tensors. Sequences: the session tests' (left to right, diffusion-like, random, the
targets in turn), a step changing the parameters of some node groups, drawn; given as the changed ones alone, all of
them at every call, whole registered groups, or the same tensors written to. Besides: a circuit decoded token by token,
each step's parameters given when it comes -- its conditionals the same whatever the later steps' parameters, and their
product the likelihood --; how many layers such a step runs; draws; a session's restarts, refusals and failed calls.
"""

import importlib.util
import os
import random

import numpy as np
import pytest
import torch

import pyjuice as juice
import pyjuice.nodes.distributions as dists
from pyjuice.layer import ParameterizedSumLayer
from pyjuice.nodes import inputs, multiply, summate
from pyjuice.parameterizations import BlockScale, LowRank, LowRankTerm
from pyjuice.queries.decoder import paths

# (the session tests' circuits, sequences and modes: loaded by path -- the suite's importlib mode puts no test directory
# on `sys.path` --, its tests not collected again here)
_spec = importlib.util.spec_from_file_location(
    "_session_test_helpers", os.path.join(os.path.dirname(os.path.abspath(__file__)), "session_test.py"))
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

restrict = S.restrict

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU")


@pytest.fixture(autouse = True)
def _by_the_layers(monkeypatch):
    """These tests are of the layers' passes: the path kernels, which would answer many of the calls (`paths_test.py`), off."""
    monkeypatch.setattr(paths, "ENABLED", False)


DEV, C = S.DEV, S.C
N, BS, B = 32, 16, 6                                                 # latents, their blocks, samples

# The parameterizations of the chains with an emission sum a variable, over 32 children in blocks of 16
SUMS = {
    "blockscale": lambda **kw: BlockScale(ch_block_size = BS, **kw),
    "lowrank": lambda **kw: LowRank(rank = 4, **kw),
    "prior": lambda **kw: LowRank(rank = 4, child_log_prior = True, **kw),
    "terms": lambda **kw: LowRank(terms = (LowRankTerm(4, child_columns = [min(j, 8) for j in range(N)]),
                                           LowRankTerm(4)), child_log_prior = True, **kw),
    "mixture": lambda **kw: LowRank(rank = 4, form = "sum_exp", **kw),
}


def _emission_chain(kind, V, tie_external = False, precision = "auto"):
    """`(pc, {t: the transition into step t}, {t: step t's emission})`: the latent chain z_0 .. z_{V - 1}, the root over
    z_0, an emission sum z_t -> 32 input nodes over variable t; the transitions tied, and the emissions -- with
    `tie_external`, their external tensors too."""
    torch.manual_seed(1)
    nb, kw = N // BS, dict(tie_external = True) if tie_external else {}
    with juice.set_block_size(BS):
        emit, into, below = {}, {}, None
        for t in range(V - 1, -1, -1):
            leaf = multiply(inputs(t, num_node_blocks = nb, dist = dists.Categorical(num_cats = C)))
            emit[t] = summate(leaf, num_node_blocks = nb, parameterization = SUMS[kind](**kw)) if t == V - 1 else \
                emit[V - 1].duplicate(leaf, tie_params = True)
            here = multiply(emit[t]) if below is None else multiply(emit[t], below)
            if t > 0:
                into[t] = below = summate(here, num_node_blocks = nb, parameterization = SUMS[kind](**kw)) \
                    if t == V - 1 else into[V - 1].duplicate(here, tie_params = True)
        root = summate(here, num_node_blocks = 1, block_size = 1)
    root.init_parameters(perturbation = 2.0)
    return juice.compile(root, verbose = False, precision = precision).to(DEV), into, emit


def _draw(ns, batch, gen):
    """External tensors of `ns`, drawn."""
    return tuple(torch.randn(shape, device = DEV, generator = gen) for shape in ns.parameterization.tensor_shapes(ns, batch))


CHAINS = ["chain_" + kind for kind in S.EXTERNAL]
EMISSIONS = ["emissions_" + kind for kind in SUMS]


def _circuit(kind):
    """`(pc, V, batch, the external nodes)`."""
    if kind.startswith("chain_"):
        pc, V, batch, ext, _ = S._model(kind[len("chain_"):])
        return pc, V, batch, list(ext["sum_external_params"])
    pc, into, emit = _emission_chain(kind[len("emissions_"):], 5)
    return pc, 5, B, list(into.values()) + list(emit.values())


def _params_by_step(pc, nodes, steps, batch, how, rng):
    """`[(what the step's call gives, every node's parameters at it)]` of a sequence: each step changes those of up to
    three nodes, drawn (a third of the steps: of none). `how` a call gives them: "changed" -- the changed nodes' alone --,
    "all" -- every node's at every call, the others' the same tensors --, "groups" -- a registered group whole, of which
    some node changed --; "written": as "changed", see `_play`."""
    gen = torch.Generator(device = DEV).manual_seed(5)
    now = {ns: _draw(ns, batch, gen) for ns in nodes}
    groups = {}
    if how == "groups":
        for ns in nodes:                                         # (one shape a group: the transitions', the emissions')
            groups.setdefault(tuple(ns.parameterization.tensor_shapes(ns, 1)) + (ns.scope.to_list() == [0],), []).append(ns)
        groups = {f"group {i}": members for i, members in enumerate(groups.values())}
        for name, members in groups.items():
            pc.register_external_params_group(name, members)
    cat = lambda name: tuple(torch.cat(slot, dim = 1) for slot in zip(*(now[ns] for ns in groups[name])))
    out = [({name: cat(name) for name in groups} if how == "groups" else dict(now), dict(now))]
    for _ in steps[1:]:
        n = int(rng.integers(1, 4)) if rng.random() < 0.67 else 0
        changed = [nodes[i] for i in rng.choice(len(nodes), size = min(n, len(nodes)), replace = False)]
        for ns in changed:
            now[ns] = _draw(ns, batch, gen)
        if how == "all":
            given = dict(now)
        elif how == "groups":
            given = {name: cat(name) for name, members in groups.items() if any(ns in members for ns in changed)}
        else:
            given = {ns: now[ns] for ns in changed}
        out.append((given or None, dict(now)))
    return out


def _ask(asked, query, x, miss, targets, **kw):
    """A query's answer from a session or (`asked` a circuit) from `juice.queries`."""
    if isinstance(asked, juice.TensorCircuit):
        if query == "marginal":
            return juice.queries.marginal(asked, data = x.clone(), missing_mask = miss, **kw).detach()
        return juice.queries.conditional(asked, data = x.clone(), missing_mask = miss, target_vars = targets, **kw)
    if query == "marginal":
        return asked.marginal(x, missing_mask = miss, **kw)
    return asked.conditional(x, missing_mask = miss, target_vars = targets, **kw)


def _close(query, got, want, early_stop, note):
    off = float((got - want).abs().max())
    if query == "marginal":
        assert torch.allclose(got, want, atol = 1e-4 if early_stop else 1e-5, rtol = 1e-5), (note, off)
    else:
        assert torch.allclose(got, want, atol = 1e-5 if early_stop else 1e-6, rtol = 0.0), (note, off)


def _play(pc, steps, params, early_stop, how, monkeypatch):
    """The session's answers to `steps`, its calls given `params`; and how many times it started. "written": the caller
    keeps one tensor a slot and writes the new values into it."""
    starts, reset = [], S.session.Planner.reset
    monkeypatch.setattr(S.session.Planner, "reset", lambda self: starts.append(1) or reset(self))
    mine = {ns: tuple(t.clone() for t in ts) for ns, ts in params[0][0].items()} if how == "written" else None
    out = []
    with juice.decoder(pc, early_stop = early_stop, sum_external_params = params[0][0] if mine is None else mine) as decoder:
        for i, ((x, miss, query, targets), (given, _)) in enumerate(zip(steps, params)):
            if mine is not None and given is not None:
                for ns, ts in given.items():
                    for t, new in zip(mine[ns], ts):
                        t.copy_(new)
                given = {ns: mine[ns] for ns in given}
            kw = {} if given is None or i == 0 else dict(sum_external_params = given)
            out.append(_ask(decoder, query, x, miss, targets, **kw))
    monkeypatch.undo()
    return out, len(starts)


# ----------------------------------------------------------------------------------- sequences of changes

@pytest.mark.parametrize("sequence", ["left_to_right", "diffusion", "random", "targets_in_turn"])
@pytest.mark.parametrize("kind", CHAINS + EMISSIONS)
@pytest.mark.parametrize("early_stop", [False, True])
@pytest.mark.parametrize("how", ["changed", "all", "groups", "written"])
def test_calls_that_change_parameters_answer_as_the_queries(kind, sequence, early_stop, how, monkeypatch):
    pc, V, batch, nodes = _circuit(kind)
    rng = np.random.default_rng(3)
    steps = S._steps(sequence, batch, V, False, {}, rng)
    params = _params_by_step(pc, nodes, steps, batch, how, rng)
    want = [_ask(pc, query, x, miss, targets, sum_external_params = full)
            for (x, miss, query, targets), (_, full) in zip(steps, params)]
    got, starts = _play(pc, steps, params, early_stop, how, monkeypatch)
    assert starts == 1
    for i, ((_, _, query, _), g, w) in enumerate(zip(steps, got, want)):
        _close(query, g, w, early_stop, i)


@pytest.mark.parametrize("kind", ["chain_lowrank_terms", "emissions_prior", "emissions_blockscale"])
@pytest.mark.parametrize("early_stop", [False, True])
def test_changes_under_group_runs_and_restricted_fills(kind, early_stop, restrict, monkeypatch):
    """The same with the session's other passes by parts of layers (the session tests' modes)."""
    pc, V, batch, nodes = _circuit(kind)
    rng = np.random.default_rng(4)
    for sequence in ("left_to_right", "random"):
        steps = S._steps(sequence, batch, V, False, {}, rng)
        params = _params_by_step(pc, nodes, steps, batch, "changed", rng)
        want = [_ask(pc, query, x, miss, targets, sum_external_params = full)
                for (x, miss, query, targets), (_, full) in zip(steps, params)]
        with juice.decoder(pc, early_stop = early_stop, sum_external_params = params[0][0]) as decoder:
            for i, ((x, miss, query, targets), (given, _), w) in enumerate(zip(steps, params, want)):
                _close(query, _ask(decoder, query, x, miss, targets, sum_external_params = given), w, early_stop, i)


@pytest.mark.parametrize("kind", ["blockscale", "lowrank", "prior"])
@pytest.mark.parametrize("early_stop", [False, True])
def test_copies_that_share_one_set_of_tensors(kind, early_stop):
    """With `tie_external` one entry serves every copy of a tied node, in as many layers: a change of it is one of all."""
    V = 5
    pc, into, emit = _emission_chain(kind, V, tie_external = True)
    owners = [into[V - 1], emit[V - 1]]
    assert all(ns.parameterization.storage_owner(ns) is owners[0] for ns in into.values())
    gen, rng = torch.Generator(device = DEV).manual_seed(5), np.random.default_rng(3)
    steps = S._steps("left_to_right", B, V, False, {}, rng) + S._steps("random", B, V, False, {}, rng)
    now = {ns: _draw(ns, B, gen) for ns in owners}
    params = [(dict(now), dict(now))]
    for i in range(1, len(steps)):
        given = None
        if i % 3:
            ns = owners[i % 2]
            now[ns] = _draw(ns, B, gen)
            given = {ns: now[ns]}
        params.append((given, dict(now)))
    want = [_ask(pc, query, x, miss, targets, sum_external_params = full)
            for (x, miss, query, targets), (_, full) in zip(steps, params)]
    with juice.decoder(pc, early_stop = early_stop) as decoder:
        for i, ((x, miss, query, targets), (given, _), w) in enumerate(zip(steps, params, want)):
            _close(query, _ask(decoder, query, x, miss, targets, sum_external_params = given), w, early_stop, i)


# ----------------------------------------------------------------------------------- decoding token by token

def _of_the_tokens(ns, x, t, scale = 1.0):
    """External tensors of `ns` made of each sample's tokens before step `t`: the same tokens, the same tensors."""
    rows = []
    for b in range(x.size(0)):
        seed = hash((t, ns.num_ch_nodes) + tuple(x[b, :t].tolist())) % (1 << 30)
        gen = torch.Generator().manual_seed(seed)
        rows.append([torch.randn(shape[1:], generator = gen) * scale for shape in ns.parameterization.tensor_shapes(ns, 1)])
    return tuple(torch.stack(slot).to(DEV) for slot in zip(*rows))


@pytest.mark.parametrize("kind", list(SUMS))
@pytest.mark.parametrize("early_stop", [False, True])
def test_decoding_with_parameters_made_of_the_tokens(kind, early_stop):
    """A session opened without external parameters, each step's transition and emission given theirs -- made of the
    tokens before it -- in the step's call, its token then drawn from the conditional. (1) Every conditional is the
    query's with the later steps' parameters anything at all: a normalized circuit sums to 1 below; (2) the product of
    the drawn tokens' conditionals is their likelihood under all the steps' parameters, one plain forward. At fp32, where
    the parameterization has it (BlockScale's backward has not): the default's rounded products sum to 1 to ~1e-3."""
    V = 6
    exact = kind != "blockscale"
    pc, into, emit = _emission_chain(kind, V, precision = "fp32" if exact else "auto")
    x = torch.zeros(B, V, dtype = torch.long, device = DEV)
    miss = torch.ones(B, V, dtype = torch.bool, device = DEV)
    gen, gen_later = torch.Generator(device = DEV).manual_seed(7), torch.Generator(device = DEV).manual_seed(8)
    params, calls = {}, []
    log_p = torch.zeros(B, dtype = torch.float64, device = DEV)
    with juice.decoder(pc, early_stop = early_stop) as decoder:
        for t in range(V):
            given = {ns: _of_the_tokens(ns, x, t) for ns in ([into[t]] if t > 0 else []) + [emit[t]]}
            params.update(given)
            probs = decoder.conditional(x, missing_mask = miss, target_vars = [t], sum_external_params = given)[:, 0]
            assert torch.allclose(probs.sum(dim = 1), torch.ones(B, device = DEV), atol = 1e-5)
            calls.append((x.clone(), miss.clone(), dict(params), probs))
            token = torch.multinomial(probs, 1, generator = gen)[:, 0]
            log_p += probs.gather(1, token[:, None])[:, 0].double().log()
            x, miss = x.clone(), miss.clone()
            x[:, t], miss[:, t] = token, False
        final = decoder.marginal(x)
    for t, (xt, mt, known, probs) in enumerate(calls):
        for scale in (0.0, 2.0):
            later = {ns: tuple(scale * p for p in _draw(ns, B, gen_later))
                     for ns in list(into.values()) + list(emit.values()) if ns not in known}
            want = juice.queries.conditional(pc, data = xt, missing_mask = mt, target_vars = [t],
                                             sum_external_params = {**known, **later})[:, 0]
            assert torch.allclose(probs, want, atol = 5e-6 if exact else 1e-3), (t, scale, float((probs - want).abs().max()))
    want = juice.queries.marginal(pc, data = x, sum_external_params = params).detach()
    assert torch.allclose(final, want, atol = 2e-5 if exact else 1e-3), float((final - want).abs().max())
    assert torch.allclose(log_p, want[:, 0].double(), atol = 5e-5 if exact else 5e-3), float((log_p - want[:, 0]).abs().max())


@pytest.mark.parametrize("kind", ["prior", "lowrank", "blockscale"])
def test_a_step_with_its_own_parameters_runs_a_few_layers(kind, monkeypatch):
    """Decoding token by token over 16 steps, past the first ones a call runs a constant number of sum layers -- the
    emissions' (one layer, whole), the step's transition, the one before it where its backward reads what its forward
    kept --, not one a step of the chain."""
    V = 16
    pc, into, emit = _emission_chain(kind, V)
    counts = {"forward": 0, "backward": 0}

    def count(name):
        fn = getattr(ParameterizedSumLayer, name)

        def run(self, *args, **kwargs):
            counts[name] += 1
            return fn(self, *args, **kwargs)
        monkeypatch.setattr(ParameterizedSumLayer, name, run)

    count("forward")
    count("backward")
    x = torch.randint(0, C, (B, V), device = DEV)
    gen, steps = torch.Generator(device = DEV).manual_seed(5), []
    with juice.decoder(pc) as decoder:
        for t in range(V):
            miss = torch.ones(B, V, dtype = torch.bool, device = DEV)
            miss[:, :t] = False
            before = dict(counts)
            given = {ns: _draw(ns, B, gen) for ns in ([into[t]] if t > 0 else []) + [emit[t]]}
            decoder.conditional(x, missing_mask = miss, target_vars = [t], sum_external_params = given)
            steps.append((counts["forward"] - before["forward"], counts["backward"] - before["backward"]))
    assert all(fw <= 3 and bw <= 3 for fw, bw in steps[2:]), steps
    assert steps[0][0] >= V - 1                                      # (the first call: the whole circuit)


@pytest.mark.parametrize("kind", list(SUMS))
def test_parameters_for_some_of_a_layer_after_plain_passes(kind):
    """A session without external parameters answers as the plain circuit; then one emission is given some: the others of
    its layer have zeros from that call on, every value the session holds made under them -- to the bit those of the
    queries given zeros, not the plain kernels' of the calls before."""
    V = 5
    pc, into, emit = _emission_chain(kind, V)
    gen = torch.Generator(device = DEV).manual_seed(5)
    x = torch.randint(0, C, (B, V), device = DEV, generator = gen)
    miss = torch.rand(B, V, device = DEV, generator = gen) < 0.4
    miss[:, 3] = True
    new = {emit[2]: _draw(emit[2], B, gen)}
    zeros = {ns: tuple(torch.zeros_like(t) for t in _draw(ns, B, gen)) for ns in emit.values() if ns is not emit[2]}
    with juice.decoder(pc, early_stop = False) as decoder:
        plain = [decoder.marginal(x, missing_mask = miss), decoder.conditional(x, missing_mask = miss, target_vars = [3])]
        got = [decoder.marginal(x, missing_mask = miss, sum_external_params = new),
               decoder.conditional(x, missing_mask = miss, target_vars = [3])]
    for kw, (m, c) in (({}, plain), (dict(sum_external_params = {**zeros, **new}), got)):
        assert torch.equal(m, _ask(pc, "marginal", x, miss, None, **kw))
        _close("conditional", c, _ask(pc, "conditional", x, miss, [3], **kw), False, kind)


def test_a_group_given_again_takes_back_the_node_given_others():
    """A registered group given a tensor, one of its nodes then others, the group again the very same tensor: that is a
    change -- the node has the group's again."""
    pc, V, batch, nodes = _circuit("chain_lowrank_prior")
    pc.register_external_params_group("all", nodes)
    gen = torch.Generator(device = DEV).manual_seed(5)
    x = torch.randint(0, C, (batch, V), device = DEV, generator = gen)
    miss = torch.ones(batch, V, dtype = torch.bool, device = DEV)
    now = {ns: _draw(ns, batch, gen) for ns in nodes}
    group = {"all": tuple(torch.cat(slot, dim = 1) for slot in zip(*(now[ns] for ns in nodes)))}
    one = {nodes[1]: _draw(nodes[1], batch, gen)}
    want = [_ask(pc, "conditional", x, miss, [2], sum_external_params = full) for full in (now, {**now, **one}, now)]
    with juice.decoder(pc, sum_external_params = group) as decoder:
        got = [decoder.conditional(x, missing_mask = miss, target_vars = [2], sum_external_params = given)
               for given in (group, one, group)]
    assert float((want[0] - want[1]).abs().max()) > 1e-2
    for i, (g, w) in enumerate(zip(got, want)):
        _close("conditional", g, w, True, i)


# ----------------------------------------------------------------------------------- draws, restarts, refusals

@pytest.mark.parametrize("kind", ["chain_lowrank", "chain_lowrank_prior", "emissions_blockscale", "emissions_terms"])
def test_draws_after_a_change(kind):
    """A draw given new parameters, conditional, and one without evidence after it: under the same seed, those of the
    sampler with every node's parameters of the moment."""
    pc, V, batch, nodes = _circuit(kind)
    gen = torch.Generator(device = DEV).manual_seed(5)
    x = torch.randint(0, C, (batch, V), device = DEV, generator = gen)
    miss = torch.ones(batch, V, dtype = torch.bool, device = DEV)
    miss[:, 1] = False
    now = {ns: _draw(ns, batch, gen) for ns in nodes}
    got = []
    with juice.decoder(pc, sum_external_params = dict(now)) as decoder:
        decoder.sample(x, missing_mask = miss)                       # (a process's first passes take random numbers too)
        for i in range(4):
            given = {ns: _draw(ns, batch, gen) for ns in nodes[i::4]}
            now.update(given)
            got.append((dict(now), S._seeded(lambda: decoder.sample(x, missing_mask = miss, sum_external_params = given), i),
                        S._seeded(lambda: decoder.sample(), 100 + i)))
    for i, (full, conditional, free) in enumerate(got):
        juice.queries.marginal(pc, data = x, missing_mask = miss, sum_external_params = full)
        want = S._seeded(lambda: juice.queries.sample(pc, conditional = True, sum_external_params = full), i)
        assert torch.equal(conditional, torch.where(miss, want, x.to(want.dtype))), i
        want = S._seeded(lambda: juice.queries.sample(pc, num_samples = batch, sum_external_params = full), 100 + i)
        assert torch.equal(free, want), i


@pytest.mark.parametrize("kind", ["chain_lowrank_terms", "emissions_blockscale"])
def test_a_restart_keeps_the_parameters(kind):
    """Another pass of the circuit between two calls -- under other parameters --, or `reset`: the session starts over
    with the parameters its calls gave it."""
    pc, V, batch, nodes = _circuit(kind)
    gen = torch.Generator(device = DEV).manual_seed(5)
    x = torch.randint(0, C, (batch, V), device = DEV, generator = gen)
    miss = torch.zeros(batch, V, dtype = torch.bool, device = DEV)
    miss[:, 2:] = True
    now = {ns: _draw(ns, batch, gen) for ns in nodes}
    change = {nodes[0]: _draw(nodes[0], batch, gen), nodes[-1]: _draw(nodes[-1], batch, gen)}
    other = {ns: _draw(ns, batch, gen) for ns in nodes}
    full = {**now, **change}
    want = [_ask(pc, "conditional", x, miss, [3], sum_external_params = full), _ask(pc, "marginal", x, miss, None, sum_external_params = full)]
    with juice.decoder(pc, sum_external_params = now) as decoder:
        decoder.marginal(x, missing_mask = miss)
        decoder.marginal(x, missing_mask = miss, sum_external_params = change)
        for between in (lambda: _ask(pc, "conditional", x, miss, [1], sum_external_params = other), decoder.reset):
            between()
            _close("conditional", decoder.conditional(x, missing_mask = miss, target_vars = [3]), want[0], True, 0)
            _close("marginal", decoder.marginal(x, missing_mask = miss), want[1], True, 1)


@pytest.mark.parametrize("kind", ["chain_lowrank", "emissions_prior", "emissions_blockscale"])
def test_a_batch_size_that_changes_takes_every_parameter_anew(kind):
    """The parameters of another batch size mean nothing to a call: it gives all of them, or is refused -- and the
    session goes on at the old size as if it had not been asked."""
    pc, V, half, nodes = _circuit(kind)
    batch = 2 * half
    gen = torch.Generator(device = DEV).manual_seed(5)
    x = torch.randint(0, C, (batch, V), device = DEV, generator = gen)
    miss = torch.zeros(batch, V, dtype = torch.bool, device = DEV)
    miss[:, 1:] = True
    now = {ns: _draw(ns, batch, gen) for ns in nodes}
    mine = {ns: tuple(t[:half].clone() for t in ts) for ns, ts in now.items()}
    want = _ask(pc, "conditional", x, miss, [2], sum_external_params = now)
    with juice.decoder(pc, sum_external_params = now) as decoder:
        _close("conditional", decoder.conditional(x, missing_mask = miss, target_vars = [2]), want, True, 0)
        for given in (None, {nodes[0]: mine[nodes[0]]}):
            with pytest.raises(ValueError, match = "another batch size"):
                decoder.conditional(x[:half], missing_mask = miss[:half], target_vars = [2], sum_external_params = given)
        _close("conditional", decoder.conditional(x, missing_mask = miss, target_vars = [2]), want, True, 1)
        got = decoder.conditional(x[:half], missing_mask = miss[:half], target_vars = [2], sum_external_params = mine)
        _close("conditional", got, want[:half], True, 2)


@pytest.mark.parametrize("kind", ["chain_lowrank", "chain_lowrank_prior", "emissions_terms"])
@pytest.mark.parametrize("as_group", [False, True])
def test_tensors_read_in_place_and_written_to_are_noticed(kind, as_group):
    """LowRank's layers read the caller's tensors where they are. Written to in place and not given again, the next call
    says so -- also where a later call gave one node of a group others --; given again, they are the new parameters."""
    pc, V, batch, nodes = _circuit(kind)
    gen = torch.Generator(device = DEV).manual_seed(5)
    x = torch.randint(0, C, (batch, V), device = DEV, generator = gen)
    miss = torch.ones(batch, V, dtype = torch.bool, device = DEV)
    same = [ns for ns in nodes if ns.parameterization.tensor_shapes(ns, 1) == nodes[0].parameterization.tensor_shapes(nodes[0], 1)]
    now = {ns: _draw(ns, batch, gen) for ns in nodes}
    given = dict(now)
    if as_group:
        pc.register_external_params_group("all", same)
        given = {ns: ts for ns, ts in now.items() if ns not in same}
        given["all"] = tuple(torch.cat(slot, dim = 1) for slot in zip(*(now[ns] for ns in same)))
    with juice.decoder(pc, sum_external_params = given) as decoder:
        decoder.conditional(x, missing_mask = miss, target_vars = [1])
        if as_group:
            now[same[0]] = _draw(same[0], batch, gen)
            decoder.conditional(x, missing_mask = miss, target_vars = [1], sum_external_params = {same[0]: now[same[0]]})
        key = "all" if as_group else same[-1]
        with torch.no_grad():
            given[key][0].mul_(-1.0)
        for call in (lambda: decoder.conditional(x, missing_mask = miss, target_vars = [1]),
                     lambda: decoder.sample(x, missing_mask = miss), lambda: decoder.sample()):
            with pytest.raises(RuntimeError, match = "written to in place"):
                call()
        got = decoder.conditional(x, missing_mask = miss, target_vars = [1], sum_external_params = {key: given[key]})
    if as_group:                                                     # (the group given again: all its nodes', the one changed too)
        sizes = [ns.num_nodes for ns in same]
        first = torch.split(given["all"][0], sizes, dim = 1)
        full = dict(now)
        others = [torch.split(t, [ns.parameterization.tensor_shapes(ns, 1)[i + 1][1] for ns in same], dim = 1)
                  for i, t in enumerate(given["all"][1:])]
        for i, ns in enumerate(same):
            full[ns] = (first[i],) + tuple(o[i] for o in others)
    else:
        full = now
    _close("conditional", got, _ask(pc, "conditional", x, miss, [1], sum_external_params = full), True, 0)


def test_tensors_copied_by_the_session_are_the_callers_to_write():
    """BlockScale's gates are copied when given: writing to the caller's tensor changes nothing until it is given again."""
    pc, V, batch, nodes = _circuit("chain_blockscale")
    gen = torch.Generator(device = DEV).manual_seed(5)
    x = torch.randint(0, C, (batch, V), device = DEV, generator = gen)
    miss = torch.ones(batch, V, dtype = torch.bool, device = DEV)
    now = {ns: _draw(ns, batch, gen) for ns in nodes}
    kept = {ns: tuple(t.clone() for t in ts) for ns, ts in now.items()}
    with juice.decoder(pc, sum_external_params = now) as decoder:
        first = decoder.conditional(x, missing_mask = miss, target_vars = [1])
        now[nodes[1]][0].mul_(-1.0)
        assert torch.allclose(decoder.conditional(x, missing_mask = miss, target_vars = [1]), first, atol = 1e-6)
        got = decoder.conditional(x, missing_mask = miss, target_vars = [1], sum_external_params = now)
    _close("conditional", first, _ask(pc, "conditional", x, miss, [1], sum_external_params = kept), True, 0)
    _close("conditional", got, _ask(pc, "conditional", x, miss, [1], sum_external_params = now), True, 1)


@pytest.mark.parametrize("kind", ["chain_lowrank", "emissions_blockscale"])
def test_a_refused_call_changes_nothing(kind):
    """A call whose parameters are refused -- a tensor of the wrong shape after good ones, a node given twice -- leaves the
    session as it was: the next answers with the parameters it had; and the call made right."""
    pc, V, batch, nodes = _circuit(kind)
    gen = torch.Generator(device = DEV).manual_seed(5)
    x = torch.randint(0, C, (batch, V), device = DEV, generator = gen)
    miss = torch.ones(batch, V, dtype = torch.bool, device = DEV)
    now = {ns: _draw(ns, batch, gen) for ns in nodes}
    new = {ns: _draw(ns, batch, gen) for ns in nodes[:3]}
    with juice.decoder(pc, sum_external_params = now) as decoder:
        decoder.conditional(x, missing_mask = miss, target_vars = [1])
        bad = dict(new)
        bad[nodes[2]] = tuple(t[:, :-1] for t in new[nodes[2]])
        with pytest.raises(AssertionError, match = "takes tensors of shapes"):
            decoder.conditional(x, missing_mask = miss, target_vars = [1], sum_external_params = bad)
        as_before = [decoder.conditional(x, missing_mask = miss, target_vars = [1]), decoder.marginal(x)]
        pc.register_external_params_group("one", nodes[:1])
        with pytest.raises((AssertionError, ValueError)):
            decoder.marginal(x, sum_external_params = {**new, "one": new[nodes[0]]})
        as_before.append(decoder.marginal(x))
        got = decoder.conditional(x, missing_mask = miss, target_vars = [1], sum_external_params = new)
    for query, mask, g in zip(("conditional", "marginal", "marginal"), (miss, None, None), as_before):
        _close(query, g, _ask(pc, query, x, mask, [1], sum_external_params = now), True, query)
    _close("conditional", got, _ask(pc, "conditional", x, miss, [1], sum_external_params = {**now, **new}), True, 0)
    # ... the parameters a session is opened with refused at its first call: at every call, never run without them
    with juice.decoder(pc, sum_external_params = {**now, **bad}) as decoder:
        for _ in range(2):
            with pytest.raises(AssertionError):
                decoder.conditional(x, missing_mask = miss, target_vars = [1])


@pytest.mark.parametrize("kind", ["chain_lowrank", "emissions_prior", "emissions_blockscale"])
def test_a_refused_call_of_another_batch_size_changes_nothing(kind):
    """Parameters given by a call, then a call of another batch size refused -- a tensor of the wrong shape; a node given
    twice --: the session answers with what its calls gave it, not with what it was opened with."""
    pc, V, half, nodes = _circuit(kind)
    batch = 2 * half
    gen = torch.Generator(device = DEV).manual_seed(5)
    x = torch.randint(0, C, (batch, V), device = DEV, generator = gen)
    miss = torch.zeros(batch, V, dtype = torch.bool, device = DEV)
    miss[:, 1:] = True
    first, then = ({ns: _draw(ns, batch, gen) for ns in nodes} for _ in range(2))
    mine = {ns: tuple(t[:half].clone() for t in ts) for ns, ts in then.items()}
    pc.register_external_params_group("one", nodes[:1])
    with juice.decoder(pc, sum_external_params = first) as decoder:
        got = [decoder.conditional(x, missing_mask = miss, target_vars = [2], sum_external_params = then)]
        for bad, error in (({**mine, nodes[-1]: tuple(t[:, :-1] for t in mine[nodes[-1]])}, AssertionError),
                           ({**mine, "one": mine[nodes[0]]}, ValueError)):
            with pytest.raises(error):
                decoder.conditional(x[:half], missing_mask = miss[:half], target_vars = [2], sum_external_params = bad)
            got.append(decoder.conditional(x, missing_mask = miss, target_vars = [2]))
    want = _ask(pc, "conditional", x, miss, [2], sum_external_params = then)
    for k, g in enumerate(got):
        _close("conditional", g, want, True, k)


@pytest.mark.parametrize("kind", ["chain_lowrank", "emissions_prior", "emissions_blockscale"])
def test_a_draw_after_a_refused_first_call(kind):
    """A first call refused -- of other samples than the external parameters the session was opened with have rows --, then a
    draw without evidence: from those parameters still, not from the circuit's own."""
    pc, V, batch, nodes = _circuit(kind)
    gen = torch.Generator(device = DEV).manual_seed(5)
    given = {ns: _draw(ns, batch, gen) for ns in nodes}

    def seeded(draw, *args, **kw):
        random.seed(3)
        torch.manual_seed(3)
        return draw(*args, num_samples = batch, **kw)

    with juice.decoder(pc, sum_external_params = given) as decoder:
        first = seeded(decoder.sample)
        with pytest.raises(AssertionError, match = "takes tensors of shapes"):
            decoder.marginal(torch.zeros(batch + 1, V, dtype = torch.long, device = DEV))
        then = seeded(decoder.sample)
    want = seeded(juice.queries.sample, pc, sum_external_params = given)
    assert torch.equal(first, want) and torch.equal(then, want)
    assert not torch.equal(want, seeded(juice.queries.sample, pc))


@pytest.mark.parametrize("H, rank, batch, dtype", [(32, 4, 8, torch.float32), (128, 16, 32, torch.bfloat16)])
def test_untied_mixture_sums(H, rank, batch, dtype):
    """Sums of LowRank's mixture form, none tied to another, in sessions whose calls change some of them: the backward goes
    through sums whose last forward ran under tensors staged before these, and takes nothing of this pass's for granted --
    neither at its end nor, at the larger size with the parameters stored in half precision, in its one-launch form."""
    V, block = 6, min(H, 128) if H > 32 else 16
    torch.manual_seed(0)
    nodes, below = [], None
    with juice.set_block_size(block):
        for t in range(V - 1, -1, -1):
            leaf = inputs(t, num_node_blocks = H // block, dist = dists.Categorical(num_cats = C))
            here = multiply(leaf) if below is None else multiply(leaf, below)
            if t > 0:
                below = summate(here, num_node_blocks = H // block, parameterization = LowRank(rank = rank, form = "sum_exp"))
                nodes.append(below)
        root = summate(here, num_node_blocks = 1, block_size = 1)
    root.init_parameters(perturbation = 2.0)
    pc = juice.compile(root, verbose = False).to(DEV)
    if dtype != torch.float32:
        pc.set_param_dtype(dtype)
    gen, rng = torch.Generator(device = DEV).manual_seed(0), np.random.default_rng(0)
    draw = lambda ns: tuple(0.5 * t for t in _draw(ns, batch, gen))
    for session in range(8):
        now, calls = {ns: draw(ns) for ns in nodes}, []
        x = torch.randint(0, C, (batch, V), device = DEV, generator = gen)
        with juice.decoder(pc, sum_external_params = dict(now)) as decoder:
            for _ in range(8):
                new = {ns: draw(ns) for ns in nodes if rng.random() < 0.3}
                now.update(new)
                t = int(rng.integers(V))
                miss = torch.from_numpy(np.broadcast_to(rng.random(V) < 0.5, (batch, V)).copy()).to(DEV)
                miss[:, t] = True
                calls.append((miss, t, dict(now), _ask(decoder, "conditional", x, miss, [t], sum_external_params = new or None)))
        for k, (miss, t, params, got) in enumerate(calls):
            _close("conditional", got, _ask(pc, "conditional", x, miss, [t], sum_external_params = params), True, (session, k))


def test_names_and_refusals(monkeypatch):
    """`external_params` is the same keyword; a node of no external parameterization, both names at once, parameters for a
    draw without evidence, and some of a layer's groups under a parameterization that has no neutral value are refused."""
    pc, V, batch, nodes = _circuit("emissions_prior")
    gen = torch.Generator(device = DEV).manual_seed(5)
    x = torch.randint(0, C, (batch, V), device = DEV, generator = gen)
    miss = torch.ones(batch, V, dtype = torch.bool, device = DEV)
    now = {ns: _draw(ns, batch, gen) for ns in nodes}
    new = {nodes[-1]: _draw(nodes[-1], batch, gen)}
    want = _ask(pc, "conditional", x, miss, [1], sum_external_params = {**now, **new})
    with juice.decoder(pc, external_params = now) as decoder:
        decoder.marginal(x, missing_mask = miss)
        _close("conditional", decoder.conditional(x, missing_mask = miss, target_vars = [1], external_params = new), want, True, 0)
        with pytest.raises(AssertionError, match = "not both"):
            decoder.marginal(x, missing_mask = miss, external_params = new, sum_external_params = new)
        with pytest.raises(AssertionError, match = "did not compile with"):
            decoder.marginal(x, missing_mask = miss, sum_external_params = {pc.root_ns: new[nodes[-1]]})
        with pytest.raises(TypeError, match = "without `data`"):
            decoder.sample(sum_external_params = new)
        _close("conditional", decoder.conditional(x, missing_mask = miss, target_vars = [1]), want, True, 1)
    monkeypatch.setattr(LowRank, "zeros_are_neutral", False)
    with juice.decoder(pc) as decoder:
        with pytest.raises(NotImplementedError, match = "give them all"):
            decoder.conditional(x, missing_mask = miss, target_vars = [1], sum_external_params = new)


@pytest.mark.parametrize("kind", list(SUMS))
def test_zeros_are_the_shared_parameters(kind):
    """What a session reads for the groups it was given none of (`zeros_are_neutral`): external tensors of zeros answer as
    the circuit without any."""
    pc, into, emit = _emission_chain(kind, 4)
    nodes = list(into.values()) + list(emit.values())
    assert all(ns.parameterization.zeros_are_neutral for ns in nodes)
    x = torch.randint(0, C, (B, 4), device = DEV)
    miss = torch.rand(B, 4, device = DEV) < 0.4
    zeros = {ns: tuple(torch.zeros(shape, device = DEV) for shape in ns.parameterization.tensor_shapes(ns, B)) for ns in nodes}
    got = juice.queries.marginal(pc, data = x, missing_mask = miss, sum_external_params = zeros)
    want = juice.queries.marginal(pc, data = x, missing_mask = miss)
    assert torch.allclose(got, want, atol = 2e-3), float((got - want).abs().max())       # (bf16 products on one side)

"""
The decoder's planner (:mod:`pyjuice.queries.decoder.plan`) against full evaluation. A float64 evaluator over the node
groups runs every plan literally: it recomputes only the groups the plan lists and reads every other value from its
cache -- and every value it reads must have been computed under the current evidence (on the group's scope for an
inside, outside it for an outside), checked against the evidence each value was computed under, not against the
planner's own bookkeeping. The answers, marginals and the conditionals of target variables, must equal a full
evaluation's. Sequences: left to right, diffusion-like (several positions per step, different per sample), and random
(values changed, observed, marginalized again), marginals and conditionals mixed; on an HMM, an HCLT, a PD, and a
hand-built circuit with a sum over inputs, a three-child product, a group shared by two products, and two
decompositions of the root's scope. The cuts of the variables changed since the root was last valid against the
circuit's induced trees, enumerated: each must contain exactly one of a cut's groups. And sequences whose steps also
change the parameters of some groups, drawn -- sums' weights and input groups' distributions --: every value read must
equal the full evaluation's under the current evidence and parameters, and the pass read only what a layer's last forward
kept under its groups' current parameters; the groups a change leaves valid, against the definition (a value computed
again is the same), so that no more is invalidated than has to be.
"""

import itertools

import numpy as np
import pytest
import torch

import pyjuice as juice
import pyjuice.nodes.distributions as dists
from pyjuice.nodes import inputs, multiply, summate
from pyjuice.queries.decoder.plan import INPUT, PROD, SUM, Planner, _pending_cut


NUM_CATS = 3


class Reference:
    """Float64 log-values of a circuit's node groups (Categorical inputs) under evidence ``x`` [B, V], ``miss`` [B, V]."""

    def __init__(self, structure):
        self.s = s = structure
        self.info = []
        for g, ns in enumerate(s.groups):
            ch = s.ch_idx[s.ch_ptr[g]:s.ch_ptr[g + 1]]
            if s.kind[g] == INPUT:
                P = ns.get_source_ns().get_params().view(ns.num_nodes, NUM_CATS).double().numpy()
                self.info.append((ns.scope.to_list()[0], np.log(P)))
            elif s.kind[g] == SUM:
                W = ns.get_source_ns().get_params(as_matrix = True).double().numpy()
                offsets = np.cumsum([0] + [s.num_nodes[c] for c in ch])
                self.info.append((np.log(W), ch, offsets))
            else:
                E, bs = ns.edge_ids.numpy(), ns.block_size
                maps = [(E[:, j][:, None] * bs + np.arange(bs)[None, :]).reshape(-1) if E.shape[0] == ns.num_node_blocks
                        else E[:, j] for j in range(len(ch))]
                self.info.append((maps, ch))
        self.scope_vars = [np.array(ns.scope.to_list()) for ns in s.groups]

    def inside(self, g, get, x, miss):
        """Group ``g``'s values from its children's (``get``)."""
        kind = self.s.kind[g]
        if kind == INPUT:
            v, logP = self.info[g]
            val = logP[:, x[:, v]]
            val[:, miss[:, v]] = 0.0
            return val
        if kind == SUM:
            logW, ch, _ = self.info[g]
            C = np.concatenate([get(c) for c in ch], axis = 0)
            return np.logaddexp.reduce(logW[:, :, None] + C[None, :, :], axis = 1)
        maps, ch = self.info[g]
        return sum(get(c)[m, :] for c, m in zip(ch, maps))

    def outside_from(self, g, p, out_p, get):
        """The contribution of parent ``p`` (its outsides ``out_p``) to group ``g``'s outsides."""
        if self.s.kind[p] == SUM:
            logW, ch, offsets = self.info[p]
            j = list(ch).index(g)
            cols = slice(offsets[j], offsets[j + 1])
            return np.logaddexp.reduce(out_p[:, None, :] + logW[:, cols, None], axis = 0)
        maps, ch = self.info[p]
        j = list(ch).index(g)
        contrib = out_p + sum(get(c)[m, :] for k, (c, m) in enumerate(zip(ch, maps)) if k != j)
        acc = np.full([self.s.num_nodes[g], out_p.shape[1]], -np.inf)
        np.logaddexp.at(acc, maps[j], contrib)
        return acc

    def full(self, x, miss):
        s = self.s
        IN = {}
        for g in range(len(s.groups)):
            IN[g] = self.inside(g, lambda c: IN[c], x, miss)
        OUT = {s.root: np.zeros_like(IN[s.root])}
        for g in range(len(s.groups) - 2, -1, -1):
            acc = np.full_like(IN[g], -np.inf)
            for p in s.par_idx[s.par_ptr[g]:s.par_ptr[g + 1]]:
                acc = np.logaddexp(acc, self.outside_from(g, p, OUT[p], lambda c: IN[c]))
            OUT[g] = acc
        return IN, OUT

    def conditional(self, target_vars, out):
        """[B, targets, NUM_CATS]: P(x_t = v | e) from the outsides ``out`` of the targets' input groups."""
        rows = []
        for t in target_vars:
            logits = None
            for g in self.s.input_groups([t]):
                _, logP = self.info[g]
                lg = np.logaddexp.reduce(out[g][:, :, None] + logP[:, None, :], axis = 0)
                logits = lg if logits is None else np.logaddexp(logits, lg)
            rows.append(np.exp(logits - np.logaddexp.reduce(logits, axis = 1, keepdims = True)))
        return np.stack(rows, axis = 1)


class Parameters:
    """The parameters of a :class:`Reference`'s sum and input groups, changed group by group."""

    def __init__(self, ref, rng):
        self.ref, self.rng = ref, rng
        self.groups = [g for g in range(len(ref.s.groups)) if ref.s.kind[g] != PROD]

    def change(self, groups):
        """New distributions, drawn, for ``groups``: a sum's weights, an input group's over the categories."""
        for g in groups:
            i = 0 if self.ref.s.kind[g] == SUM else 1
            old = self.ref.info[g][i]
            new = np.log(self.rng.dirichlet(np.ones(old.shape[1]), size = old.shape[0]))
            self.ref.info[g] = self.ref.info[g][:i] + (new,) + self.ref.info[g][i + 1:]


class CheckedSession:
    """Runs plans on a cache, every value read compared with the full evaluation's (``IN``, ``OUT``) of the current
    evidence and parameters -- random float64 numbers: a stale one differs --; ``forwards``: the parameter version each
    sum group's last forward ran under, which a pass through it has to find current."""

    def __init__(self, planner, ref):
        self.planner, self.ref, self.s = planner, ref, planner.structure
        self.kept_in, self.kept_out = {}, {}
        self.version = np.zeros(self.s.kind.size, dtype = np.int64)
        self.forwards = np.full(self.s.kind.size, -1, dtype = np.int64)

    def truth(self, IN, OUT):
        self.IN, self.OUT = IN, OUT

    def get_in(self, g, x, miss):
        if self.s.kind[g] == PROD:
            return self.ref.inside(g, lambda c: self.get_in(c, x, miss), x, miss)
        assert g in self.kept_in, f"read the inside of group {g}, never computed"
        np.testing.assert_allclose(self.kept_in[g], self.IN[g], rtol = 1e-9, atol = 1e-9, err_msg = f"a stale inside: {g}")
        return self.kept_in[g]

    def get_out(self, g):
        if g == self.s.root:
            return np.zeros_like(self.OUT[g])
        assert g in self.kept_out, f"read the outside of group {g}, never computed"
        np.testing.assert_allclose(self.kept_out[g], self.OUT[g], rtol = 1e-9, atol = 1e-9,
                                   err_msg = f"a stale outside: {g}")
        return self.kept_out[g]

    def run(self, plan, x, miss, targets = None):
        for g in plan.recompute:
            self.kept_in[g] = self.ref.inside(g, lambda c: self.get_in(c, x, miss), x, miss)
            self.forwards[g] = self.version[g]
        if targets is None:
            if plan.cut.size == 0:
                return self.get_in(self.s.root, x, miss)[0]
            return np.logaddexp.reduce([np.logaddexp.reduce(self.get_in(k, x, miss) + self.get_out(k), axis = 0)
                                        for k in plan.cut], axis = 0)
        out = {g: self.get_out(g) for g in plan.seeds}
        for g in itertools.chain(plan.seeds, plan.visited):
            if self.s.kind[g] == SUM:
                assert self.forwards[g] == self.version[g], f"a pass through group {g}, its last forward of other parameters"
        for g in plan.visited:
            acc = np.full([self.s.num_nodes[g], x.shape[0]], -np.inf)
            for p in self.s.par_idx[self.s.par_ptr[g]:self.s.par_ptr[g + 1]]:
                acc = np.logaddexp(acc, self.ref.outside_from(g, p, out[p], lambda c: self.get_in(c, x, miss)))
            out[g] = acc
            if self.s.kind[g] != PROD:
                self.kept_out[g] = acc
        return self.ref.conditional(targets, out)


class Session:
    """Runs plans on a cache, reading a cached value only where it was computed under the current evidence."""

    def __init__(self, planner, ref):
        self.planner, self.ref, self.s = planner, ref, planner.structure
        self.IN, self.OUT = {}, {}          # group -> (values, x, miss they were computed under)

    def _same(self, x0, m0, x, miss, vars):
        return np.array_equal(m0[:, vars], miss[:, vars]) and \
            np.array_equal(np.where(m0, -1, x0)[:, vars], np.where(miss, -1, x)[:, vars])

    def get_in(self, g, x, miss):
        if self.s.kind[g] == PROD:
            return self.ref.inside(g, lambda c: self.get_in(c, x, miss), x, miss)
        assert g in self.IN, f"read the inside of group {g}, never computed"
        val, x0, m0 = self.IN[g]
        assert self._same(x0, m0, x, miss, self.ref.scope_vars[g]), f"read a stale inside of group {g}"
        return val

    def get_out(self, g, x, miss):
        if g == self.s.root:
            return np.zeros([1, x.shape[0]])
        assert g in self.OUT, f"read the outside of group {g}, never computed"
        val, x0, m0 = self.OUT[g]
        outside = np.setdiff1d(np.arange(self.s.num_vars), self.ref.scope_vars[g])
        assert self._same(x0, m0, x, miss, outside), f"read a stale outside of group {g}"
        return val

    def recompute(self, plan, x, miss):
        assert np.all(np.diff(plan.recompute) > 0)
        for g in plan.recompute:
            assert self.s.kind[g] != PROD
            self.IN[g] = (self.ref.inside(g, lambda c: self.get_in(c, x, miss), x, miss), x.copy(), miss.copy())

    def marginal(self, plan, x, miss):
        self.recompute(plan, x, miss)
        if plan.cut.size == 0:
            return self.get_in(self.s.root, x, miss)[0]
        acc = np.full([x.shape[0]], -np.inf)
        for k in plan.cut:
            acc = np.logaddexp(acc, np.logaddexp.reduce(self.get_in(k, x, miss) + self.get_out(k, x, miss), axis = 0))
        return acc

    def conditional(self, plan, target_vars, x, miss, keeps_values = None):
        self.recompute(plan, x, miss)
        # A sum group whose backward reads its children's values from what its last forward kept: that forward -- its
        # inside's -- was one of this evidence
        if keeps_values is not None:
            for g in itertools.chain(plan.seeds, plan.visited):
                if self.s.kind[g] == SUM and keeps_values[g]:
                    self.get_in(g, x, miss)
        # What the flow executor reads besides: it divides by every visited group's inside, and a visited product's
        # value is the sum of all its children's
        for g in plan.visited:
            if self.s.kind[g] == PROD:
                for c in self.s.ch_idx[self.s.ch_ptr[g]:self.s.ch_ptr[g + 1]]:
                    self.get_in(c, x, miss)
            else:
                self.get_in(g, x, miss)
        out = {g: self.get_out(g, x, miss) for g in plan.seeds}
        assert np.all(np.diff(plan.visited) < 0)                   # parents first
        for g in plan.visited:
            acc = np.full([self.s.num_nodes[g], x.shape[0]], -np.inf)
            for p in self.s.par_idx[self.s.par_ptr[g]:self.s.par_ptr[g + 1]]:
                assert p in out, f"group {g}'s parent {p} has no outside in this pass"
                acc = np.logaddexp(acc, self.ref.outside_from(g, p, out[p], lambda c: self.get_in(c, x, miss)))
            out[g] = acc
            if self.s.kind[g] != PROD:
                self.OUT[g] = (acc, x.copy(), miss.copy())
        for g in plan.targets:
            assert g in out, f"target group {g} has no outside"
        return self.ref.conditional(target_vars, out)


def _changed(prev, x, miss):
    if prev is None:
        return np.arange(x.shape[1])
    x0, m0 = prev
    differ = (m0 != miss) | (~miss & (x0 != x))
    return np.flatnonzero(differ.any(axis = 0))


def _run(root, steps, keeps_values = None):
    """Run ``steps`` -- (x, miss, query, targets) -- through a planner and a session, each answer against full
    evaluation. Returns how many marginals took a cut. ``keeps_values``: the share of the sum groups, drawn, whose
    backward reads what their last forward kept of their children's values."""
    planner = Planner(root)
    if keeps_values is not None:
        keeps_values = np.random.default_rng(7).random(planner.structure.kind.size) < keeps_values
    ref = Reference(planner.structure)
    sess = Session(planner, ref)
    prev, cuts = None, 0
    for x, miss, query, targets in steps:
        planner.observe(_changed(prev, x, miss))
        prev = (x.copy(), miss.copy())
        IN, OUT = ref.full(x, miss)
        if query == "marginal":
            plan = planner.marginal()
            got = sess.marginal(plan, x, miss)
            np.testing.assert_allclose(got, IN[planner.structure.root][0], rtol = 1e-9, atol = 1e-9)
            cuts += plan.cut.size > 0
        else:
            plan = planner.conditional(targets, keeps_values = keeps_values)
            got = sess.conditional(plan, targets, x, miss, keeps_values)
            np.testing.assert_allclose(got, ref.conditional(targets, OUT), rtol = 1e-9, atol = 1e-12)
        planner.commit(plan)
    return cuts


def _circuit(kind):
    torch.manual_seed(0)
    if kind == "hmm":
        root = juice.structures.HMM(seq_length = 6, num_latents = 4, num_emits = NUM_CATS)
    elif kind == "hclt":
        x = torch.randint(0, NUM_CATS, (256, 7))
        root = juice.structures.HCLT(x.float(), num_latents = 4, input_dist = dists.Categorical(num_cats = NUM_CATS))
    elif kind == "pd":
        root = juice.structures.PD(data_shape = (4, 4), num_latents = 2, split_intervals = 2,
                                   input_dist = dists.Categorical(num_cats = NUM_CATS))
    else:
        i = [inputs(v, num_node_blocks = 1, block_size = 2, dist = dists.Categorical(num_cats = NUM_CATS)) for v in range(4)]
        s0 = summate(i[0], num_node_blocks = 1, block_size = 2)                        # a sum over inputs
        s12 = summate(multiply(i[1], i[2]), num_node_blocks = 1, block_size = 2)
        s23 = summate(multiply(i[2], i[3]), num_node_blocks = 1, block_size = 2)
        root = summate(multiply(s0, s12, i[3]), multiply(s0, i[1], s23),           # s0 shared; two decompositions
                       num_node_blocks = 1, block_size = 1)
    root.init_parameters(perturbation = 2.0)
    return root


def _num_vars(root):
    return len(root.scope.to_list())


def _left_to_right(V, rng, B = 3):
    x = rng.integers(0, NUM_CATS, (B, V))
    miss = np.ones((B, V), dtype = bool)
    steps = []
    for t in range(V):
        steps.append((x.copy(), miss.copy(), "conditional", [t]))
        steps.append((x.copy(), miss.copy(), "marginal", None))
        miss[:, t] = False
    steps.append((x.copy(), miss.copy(), "marginal", None))
    return steps


def _diffusion(V, rng, B = 3, k = 2):
    x = rng.integers(0, NUM_CATS, (B, V))
    miss = np.ones((B, V), dtype = bool)
    steps = []
    while miss.any():
        targets = np.flatnonzero(miss.all(axis = 0)).tolist()
        if targets:
            steps.append((x.copy(), miss.copy(), "conditional", targets))
        steps.append((x.copy(), miss.copy(), "marginal", None))
        for b in range(B):
            masked = np.flatnonzero(miss[b])
            miss[b, rng.choice(masked, size = min(k, masked.size), replace = False)] = False
    steps.append((x.copy(), miss.copy(), "marginal", None))
    return steps


def _random(V, rng, B = 3, n = 40):
    x = rng.integers(0, NUM_CATS, (B, V))
    miss = rng.random((B, V)) < 0.5
    steps = []
    for _ in range(n):
        for _ in range(rng.integers(0, 3)):
            v = rng.integers(0, V)
            op = rng.integers(0, 3)
            if op == 0:
                x[:, v] = rng.integers(0, NUM_CATS, B)
            elif op == 1:
                miss[rng.integers(0, B), v] = True
            else:
                miss[:, v] = False
        if rng.random() < 0.5:
            steps.append((x.copy(), miss.copy(), "marginal", None))
        else:
            targets = sorted(rng.choice(V, size = rng.integers(1, 3), replace = False).tolist())
            m = miss.copy()
            m[:, targets] = True
            x_t = x.copy()
            steps.append((x_t, m, "conditional", targets))
    return steps


@pytest.mark.parametrize("kind", ["hmm", "hclt", "pd", "hand"])
@pytest.mark.parametrize("sequence", ["left_to_right", "diffusion", "random"])
def test_plans_against_full_evaluation(kind, sequence):
    root = _circuit(kind)
    V = _num_vars(root)
    rng = np.random.default_rng(0)
    steps = dict(left_to_right = _left_to_right, diffusion = _diffusion, random = _random)[sequence](V, rng)
    cuts = _run(root, steps)
    if sequence == "left_to_right" and kind == "hmm":
        assert cuts > 0, "no marginal took a cut"


@pytest.mark.parametrize("kind", ["hmm", "hclt", "pd", "hand"])
@pytest.mark.parametrize("sequence", ["left_to_right", "diffusion", "random"])
@pytest.mark.parametrize("share", [0.5, 1.0])
def test_plans_where_a_backward_reads_what_the_forward_kept(kind, sequence, share):
    root = _circuit(kind)
    rng = np.random.default_rng(0)
    steps = dict(left_to_right = _left_to_right, diffusion = _diffusion, random = _random)[sequence](_num_vars(root), rng)
    _run(root, steps, keeps_values = share)


@pytest.mark.parametrize("kind", ["hmm", "hclt", "pd", "hand"])
@pytest.mark.parametrize("sequence", ["left_to_right", "diffusion", "random"])
@pytest.mark.parametrize("share", [0.0, 0.5])
@pytest.mark.parametrize("most", [1, 4])
def test_plans_where_parameters_change(kind, sequence, share, most):
    """Every step of a sequence changes the parameters of up to ``most`` groups, drawn (a third of the steps: of none);
    ``share`` of the sum groups keep their children's values from a forward (`keeps_values`)."""
    root = _circuit(kind)
    planner = Planner(root)
    s, rng = planner.structure, np.random.default_rng(11)
    ref = Reference(s)
    params, sess = Parameters(ref, rng), CheckedSession(planner, ref)
    keeps = np.random.default_rng(7).random(s.kind.size) < share
    steps = dict(left_to_right = _left_to_right, diffusion = _diffusion, random = _random)[sequence](_num_vars(root), rng)
    prev, changes, valid = None, 0, 0
    for x, miss, query, targets in steps:
        n = int(rng.integers(0, most + 1)) if rng.random() < 0.67 else 0
        groups = rng.choice(params.groups, size = min(n, len(params.groups)), replace = False)
        params.change(groups)
        sess.version[groups] += 1
        planner.observe(_changed(prev, x, miss))
        planner.observe_params(groups)
        changes += len(groups)
        prev = (x.copy(), miss.copy())
        IN, OUT = ref.full(x, miss)
        sess.truth(IN, OUT)
        for g in np.flatnonzero(planner.in_ok):                      # what is called valid is, read by this plan or not
            sess.get_in(int(g), x, miss)
        for g in np.flatnonzero(planner.out_ok):
            sess.get_out(int(g))
        valid += int(planner.in_ok.sum()) + int(planner.out_ok.sum()) - 1
        if query == "marginal":
            plan = planner.marginal()
            np.testing.assert_allclose(sess.run(plan, x, miss), IN[s.root][0], rtol = 1e-9, atol = 1e-9)
        else:
            plan = planner.conditional(targets, keeps_values = keeps)
            np.testing.assert_allclose(sess.run(plan, x, miss, targets), ref.conditional(targets, OUT), rtol = 1e-9,
                                       atol = 1e-12)
            for g in plan.seeds:
                if keeps[g] and s.kind[g] == SUM:
                    sess.get_in(int(g), x, miss)
        planner.commit(plan)
    assert changes > 0 and valid > 0


@pytest.mark.parametrize("kind", ["hmm", "hclt", "pd", "hand"])
def test_a_parameter_change_invalidates_no_more_than_it_changes(kind):
    """One group's parameters changed at a time, everything valid before: the insides that stay valid are those that did
    not change -- all of them --, and so are the outsides of the groups whose scope holds the group's (elsewhere a tree
    may or may not pass through both: those are given up)."""
    root = _circuit(kind)
    planner = Planner(root)
    s = planner.structure
    ref = Reference(s)
    params = Parameters(ref, np.random.default_rng(3))
    rng = np.random.default_rng(4)
    x, miss = rng.integers(0, NUM_CATS, (2, s.num_vars)), rng.random((2, s.num_vars)) < 0.3
    sums_and_inputs = np.array([g for g in range(s.kind.size) if s.kind[g] != PROD])
    for g in params.groups:
        IN0, OUT0 = ref.full(x, miss)
        params.change([g])
        IN1, OUT1 = ref.full(x, miss)
        planner.in_ok[sums_and_inputs], planner.out_ok[sums_and_inputs] = 1, 1
        planner.observe_params([g])
        for h in sums_and_inputs:
            same_in, same_out = np.allclose(IN0[h], IN1[h], rtol = 1e-12), np.allclose(OUT0[h], OUT1[h], rtol = 1e-12)
            assert same_in or not planner.in_ok[h], (g, h)
            assert same_out or not planner.out_ok[h], (g, h)
            if same_in:                                              # (below or beside it)
                assert planner.in_ok[h] or _is_above(s, h, g), (g, h)
            if _is_above(s, h, g):
                assert planner.out_ok[h], (g, h)


def _is_above(s, h, g):
    """Whether group ``h`` is ``g`` or an ancestor of it."""
    above, stack = {g}, [g]
    while stack:
        for p in s.par_idx[s.par_ptr[stack[-1]]:s.par_ptr[stack.pop() + 1]]:
            if p not in above:
                above.add(int(p))
                stack.append(int(p))
    return h in above


def test_left_to_right_with_each_steps_own_parameters():
    """An HMM decoded token by token, the transition into each step given new parameters when the step comes (made of the
    tokens before it): past the first steps a conditional recomputes a constant number of groups -- the newly observed
    variable's input group, the new transition -- and visits a constant number."""
    root = juice.structures.HMM(seq_length = 12, num_latents = 4, num_emits = NUM_CATS)
    root.init_parameters(perturbation = 2.0)
    planner = Planner(root)
    s = planner.structure
    ref = Reference(s)
    sess, params = CheckedSession(planner, ref), Parameters(ref, np.random.default_rng(5))
    V = s.num_vars
    x = np.random.default_rng(1).integers(0, NUM_CATS, (2, V))
    miss = np.ones((2, V), dtype = bool)
    # the sum group whose scope is the variables from t on: the transition into step t (t = 0: the root)
    into = {}
    for g in range(s.kind.size):
        if s.kind[g] == SUM:
            into[int(ref.scope_vars[g].min())] = g
    assert sorted(into) == list(range(V - 1)) or sorted(into) == list(range(V))
    prev, recomputed, visited = None, [], []
    for t in range(V):
        planner.observe(_changed(prev, x, miss))
        if t in into:
            params.change([into[t]])
            sess.version[into[t]] += 1
            planner.observe_params([into[t]])
        prev = (x.copy(), miss.copy())
        IN, OUT = ref.full(x, miss)
        sess.truth(IN, OUT)
        plan = planner.conditional([t])
        np.testing.assert_allclose(sess.run(plan, x, miss, [t]), ref.conditional([t], OUT), rtol = 1e-9, atol = 1e-12)
        planner.commit(plan)
        recomputed.append(plan.recompute.size)
        visited.append(plan.visited.size)
        miss[:, t] = False
    assert max(recomputed[2:]) <= 2 and max(visited[2:]) <= 4, (recomputed, visited)


def test_left_to_right_on_an_hmm_reuses():
    """Left to right on an HMM: after the first calls, a conditional recomputes only the newly observed variable's
    input group and visits a constant number of groups; a marginal right after it takes the cut at that input group
    (once recomputing up to the root costs more)."""
    root = juice.structures.HMM(seq_length = 12, num_latents = 4, num_emits = NUM_CATS)
    root.init_parameters(perturbation = 2.0)
    planner = Planner(root)
    s = planner.structure
    V = s.num_vars
    rng = np.random.default_rng(1)
    x = rng.integers(0, NUM_CATS, (2, V))
    miss = np.ones((2, V), dtype = bool)
    prev = None
    visited = []
    for t in range(V):
        planner.observe(_changed(prev, x, miss))
        prev = (x.copy(), miss.copy())
        plan = planner.conditional([t])
        if t >= 2:
            assert set(plan.recompute.tolist()) <= set(s.input_groups([t - 1]).tolist())
        visited.append(plan.visited.size)
        planner.commit(plan)
        miss[:, t] = False
        planner.observe(_changed(prev, x, miss))
        prev = (x.copy(), miss.copy())
        plan = planner.marginal()
        if t >= 2:                          # nearer the root, recomputing up to it costs no more than the cut
            assert plan.cut.size > 0 and set(plan.cut.tolist()) == set(s.input_groups([t]).tolist())
        planner.commit(plan)
    assert max(visited[2:]) <= 4, visited


def _induced_trees(structure, limit = 200000):
    """Every induced tree of the circuit at the level of groups (a sum picks one child group, a product all of them),
    as sets of groups -- a tree never holds two nodes of one group -- or None past ``limit``."""
    s = structure
    trees = []
    for g in range(len(s.groups)):
        ch = s.ch_idx[s.ch_ptr[g]:s.ch_ptr[g + 1]]
        if s.kind[g] == INPUT:
            t = [frozenset([g])]
        elif s.kind[g] == SUM:
            t = [tr | {g} for c in ch for tr in trees[c]]
        else:
            t = [frozenset().union(*combo) | {g} for combo in itertools.product(*[trees[c] for c in ch])]
        if len(t) > limit:
            return None
        trees.append(t)
    return trees[s.root]


@pytest.mark.parametrize("kind", ["hmm", "hclt", "pd", "hand"])
def test_pending_cuts_are_cuts(kind):
    """For every set of up to three variables (or 300 sets drawn), the lifted cut `_pending_cut` calls usable (all
    outsides valid) holds exactly one group of every induced tree."""
    root = _circuit(kind)
    s = Planner(root).structure
    trees = _induced_trees(s)
    assert trees is not None
    V = s.num_vars
    sets = [c for k in (1, 2, 3) for c in itertools.combinations(range(V), k)]
    if len(sets) > 300:
        rng = np.random.default_rng(2)
        sets = [sets[i] for i in rng.choice(len(sets), size = 300, replace = False)]
    out_ok = np.ones(s.kind.size, dtype = np.uint8)
    usable = 0
    for S in sets:
        cut, valid = _pending_cut(np.array(S, dtype = np.int64), s.kind, s.scope, s.ch_ptr, s.ch_idx, s.par_ptr,
                                  s.par_idx, out_ok)
        if valid:
            usable += 1
            members = set(np.flatnonzero(cut).tolist())
            for tr in trees:
                assert len(tr & members) == 1, (S, sorted(members), sorted(tr))
    assert usable > 0


def test_a_lift_that_is_no_cut_is_refused():
    """The hand-built circuit's variables 1 and 2: covered deepest by the product under s12 and by the root's second
    decomposition -- whose parent, the root, has the first decomposition (not among them) for a child too. The lift
    {s12, root} would count the first decomposition's trees twice."""
    root = _circuit("hand")
    s = Planner(root).structure
    cut, valid = _pending_cut(np.array([1, 2], dtype = np.int64), s.kind, s.scope, s.ch_ptr, s.ch_idx, s.par_ptr,
                              s.par_idx, np.ones(s.kind.size, dtype = np.uint8))
    assert not valid

"""
A chain of low-rank sums over ordinary inputs (an HMM whose transitions a session's tensors weigh) by the kernels of a gated one, every pair of latents under a gate of its own (``external_params/low_rank.py``,
``queries/prefix.py``): against exact float64 sums under the sums' own weights, in every form, tensors for all samples or their own, for some sums only; strings drawn; scores far apart; parameters that change.
"""

import pytest
import torch

import pyjuice.constraints as jc
from pyjuice.constraints.inference.dfa_exact.queries import prefix
from pyjuice.parameterizations import BlockScale, LowRank, LowRankTerm

from .conftest import opened
from .prefix_test import DEV, INF, Plain, random_automaton, strings
from .sweep_test import Truth, ask, questions

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason = "the kernels run on a GPU"), pytest.mark.usefixtures("gated_by")]
ONE_OFF = "kernels"                                                      # (`conftest.one_off`: calls outside of a session too)
FORMS = {
    "factors": lambda N: LowRank(rank = 3),
    "terms": lambda N: LowRank(terms = (LowRankTerm(1, child_columns = [min(j, 1) for j in range(N)]), LowRankTerm(2)), child_log_prior = True),
    "mixture": lambda N: LowRank(rank = 3, form = "sum_exp"),
}


def low_rank(sizes, V, block, form = "factors", levels = lambda t: True, **options):
    return Plain(sizes, V, block = block, gate = lambda t: FORMS[form](sizes[t]) if levels(t) else None, **options)


def tensors_of(chain, B, seed, spread = 1.5, some = lambda t: True):
    g = torch.Generator(device = DEV).manual_seed(seed)
    return {ns: tuple(spread * torch.randn(shape, device = DEV, generator = g) for shape in ns.parameterization.tensor_shapes(ns, B)) for t, ns in enumerate(chain.sums)
            if type(getattr(ns, "parameterization", None)) is LowRank and some(t)}


class Weighed(Truth):
    """The truth under tensors: a sum's own weights ``theta[i, j] exp(S_b[i, j])``, each node's adding up to 1, with ``S_b`` from what a low-rank form says it is."""

    def __init__(self, chain, dfa, tensors):
        super().__init__(chain, dfa)
        for t, ns in enumerate(chain.sums):
            if tensors and ns in tensors:
                par, own = ns.parameterization, [x.double() for x in tensors[ns]]
                if par.form == "sum_exp":
                    S = torch.logsumexp(own[0][:, :, :, None] + own[1][:, None], 2)
                else:
                    S = 0.0
                    for k, term in enumerate(par.terms or (None,)):
                        part = own[2 * k] @ own[2 * k + 1]
                        S = S + (part if term is None or term.child_columns is None else part[:, :, torch.as_tensor(term.child_columns, device = DEV)])
                if par.child_log_prior:
                    S = S + own[-1][:, None]
                w = self.W[t] + S
                self.W[t] = w - torch.logsumexp(w, 2, keepdim = True)


@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize("sizes, block, states", [([64] * 6, 8, 5), ([32] * 5, 32, 40), ([64, 32, 48, 64], 4, 20), ([128, 256, 100], 4, 20), ([16, 16], 4, 6)])
def test_random_questions(sizes, block, states, form, own):
    chain = low_rank(sizes, 30, block, form, tied = len(set(sizes)) == 1, seed = states)
    dfa, B = random_automaton(30, states, 9, 3, dead = 0.3), 4
    tensors = tensors_of(chain, B if own else 1, 2)
    truth, g = Weighed(chain, dfa, tensors), torch.Generator().manual_seed(0)
    cc = jc.compile(dfa, chain.pc)
    assert not cc.backend.translation.tables and cc.backend.prefixes is not None
    with opened(cc, precision = "fp32", sum_external_params = tensors) as d:
        for x, missing, targets in questions(dfa, chain.n, B, 9, states, others = not own):
            ask(d, truth, x, missing, targets, few = torch.randint(-1, 33, (x.size(0), chain.n, 7), generator = g))
            assert not d._passes


@pytest.mark.parametrize("H, block", [(512, 32), (1024, 64)])
def test_of_many_latents(H, block):
    chain = low_rank([H] * 4, 30, block, seed = 1)
    dfa, tensors = random_automaton(30, 14, 9, 3, dead = 0.3), tensors_of(chain, 2, 2)
    truth = Weighed(chain, dfa, tensors)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = tensors) as d:
        for q in questions(dfa, 4, 2, 5, 1, others = False):
            ask(d, truth, *q)


@pytest.mark.parametrize("apart", [20.0, 60.0, 300.0])
def test_scores_far_apart(apart):
    """Children that every node all but shuts, which alone have the token that comes: their weights are none in fp32."""
    n, V, B = 6, 12, 3
    chain = low_rank([64] * n, V, 16, tied = False, seed = 4, perturbation = 1.0)
    late = torch.arange(64, device = DEV) >= 56
    with torch.no_grad():
        for leaf in chain.leaves:
            layer = next(layer for layer in chain.pc.input_layer_group if leaf in layer.nodes)
            p = layer.params[slice(*leaf._param_range)].view(-1, V)
            p[late, 6:], p[~late, :6] = 0.0, 0.0
    tensors = tensors_of(chain, B, 1, spread = 0.5)
    for ns, (U, W) in tensors.items():
        U[:, :, 0], W[:, 0] = 1.0, -apart * late.float()
    dfa = random_automaton(V, 9, 6, 2, dead = 0.0)
    truth, x, at = Weighed(chain, dfa, tensors), torch.randint(0, 12, (B, n), generator = torch.Generator().manual_seed(0)), torch.arange(n)[None].expand(B, -1)
    x[0], x[1, ::2] = x[0] % 6, x[1, ::2] % 6                            # (all from the latents all but shut; some)
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = tensors) as d:
        for order in (range(n), torch.randperm(n, generator = torch.Generator().manual_seed(1)).tolist()):
            missing = torch.ones(B, n, dtype = torch.bool)
            for p in order:
                ask(d, truth, x, missing, missing.clone())
                assert not d._passes
                missing[:, p] = False
            ask(d, truth, x, missing, None)


def test_tensors_for_some_sums():
    """Low-rank sums that a session gives nothing have their parameters, added up to 1 or not; beside gated ones and plain ones."""
    kinds = [None, "low", "gated", "low", None, "low"]
    chain = Plain([64] * 6, 30, block = 16, tied = False, seed = 3, gate = lambda t: {None: None, "low": LowRank(rank = 2), "gated": BlockScale(block_size = 16, ch_block_size = 16)}[kinds[t]])
    with torch.no_grad():
        chain.pc.params *= 0.5 + torch.rand(chain.pc.params.shape, device = DEV, generator = torch.Generator(device = DEV).manual_seed(0))
    dfa = random_automaton(30, 20, 8, 3, dead = 0.1)
    cc = jc.compile(dfa, chain.pc)
    for some in (lambda t: True, lambda t: t == 3, None):
        tensors = {} if some is None else tensors_of(chain, 3, 2, some = some)
        truth = Weighed(chain, dfa, tensors)
        with opened(cc, precision = "fp32", **(dict(sum_external_params = tensors) if tensors else {})) as d:
            for q in questions(dfa, 6, 3, 8, 6, others = False):
                ask(d, truth, *q)
                assert not d._passes


def test_the_parameters_as_they_are():
    """Calls of their own and sessions, one after another, read the user's parameters as they are then; inside a scope, as they were."""
    import pyjuice as juice
    chain = low_rank([32] * 5, 20, 8, seed = 2)
    dfa, tensors, x = random_automaton(20, 14, 8, 3, dead = 0.1), tensors_of(chain, 2, 2), None
    cc, x, at = jc.compile(dfa, chain.pc), strings(dfa, 2, 5, 1), torch.arange(5)[None].expand(2, -1)
    for step in range(3):
        plain, truth = Weighed(chain, dfa, {}), Weighed(chain, dfa, tensors)
        for held in (False, True):
            with (juice.fast_inference() if held else torch.no_grad()):
                assert float((cc.marginal(x, at >= 3).view(-1).double() - plain(x, at >= 3, [])[0]).abs().max()) < 1e-4
                with opened(cc, precision = "fp32", sum_external_params = tensors) as d:
                    for p in range(5):
                        ask(d, truth, x, at >= p, at == p)
                with cc.decoder(precision = "fp32") as d:
                    ask(d, plain, x, at >= 2, at == 3)
        with torch.no_grad():
            chain.pc.params.mul_(torch.exp(torch.randn(chain.pc.params.shape, device = DEV, generator = torch.Generator(device = DEV).manual_seed(step))))
            chain.pc._normalize_parameters(chain.pc.params)


def test_strings_drawn():
    """As often as they are probable, under each row's own tensors."""
    chain, B, each = low_rank([16] * 4, 5, 4, seed = 3), 2, 20000
    dfa, tensors = random_automaton(5, 6, 4, 2, dead = 0.2), tensors_of(chain, 2, 5)
    truth, x, missing = Weighed(chain, dfa, tensors), strings(dfa, B, 4, 1), torch.tensor([[True] * 4, [False, True, True, True]])
    with opened(jc.compile(dfa, chain.pc), precision = "fp32", sum_external_params = tensors) as d:
        got = d.sample(x, missing, num_samples = each).view(B, each, 4).cpu()
        assert all(dfa.accepts(s.tolist()) for s in got[:, :50].reshape(-1, 4)) and bool((got[1, :, 0] == x[1, 0]).all())
        _, want = truth(x, missing, [1, 2, 3])
        for t in (1, 2, 3):
            for b in range(B):
                p = torch.bincount(got[b, :, t], minlength = 5).double() / each
                assert float((p - want[t][b].exp().cpu()).abs().max()) < 5 * 0.5 / each ** 0.5

"""
The examples in :meth:`ConstrainedCircuit.decoder`'s docstring, run as written: strings that go on from prompts told once,
and texts of many blocks; Hugging Face ``generate`` (a tiny random GPT-2; beam search reorders the rows) with the Ctrl-G
weighting, with and without candidates, and a masked-diffusion loop (a random denoiser). Every sequence they produce
satisfies the constraint, and is (the last three's) the one the same code produces with the circuit's own queries in place
of the decoders'. The per-sample inputs' example gives the PC's own marginal under the one-state constraint, and the slots'
the PC's own conditional.
"""
import contextlib
import inspect
import random
import textwrap
from types import SimpleNamespace

import pytest
import torch

import pyjuice as juice
import pyjuice.constraints as jc

from .blockscale_test import CHILD_GATES, NODE_GATES, make_gates
from .conftest import opened

V, N = 3, 6


#: the examples, in order
EXAMPLES = ("the loop", "what holds", "blocks of a text", "the processor", "its candidates", "masked diffusion", "per-sample inputs", "slots")


def example(name):
    """The docstring's code block (after a line ending in ``::``) of that name, dedented."""
    lines = inspect.cleandoc(jc.ConstrainedCircuit.decoder.__doc__).splitlines()
    depth = lambda line: len(line) - len(line.lstrip())
    blocks, i = [], 0
    while i < len(lines):
        if not lines[i].rstrip().endswith("::"):
            i += 1
            continue
        j = i + 1
        while not lines[j].strip():
            j += 1
        k = j
        while k < len(lines) and (not lines[k].strip() or depth(lines[k]) >= depth(lines[j])):
            k += 1
        blocks.append(textwrap.dedent("\n".join(lines[j:k])).strip("\n"))
        i = k
    assert len(blocks) == len(EXAMPLES)
    return blocks[EXAMPLES.index(name)]


class AtFp32:
    """The circuit with its decoders at ``precision = "fp32"`` (a conditional's default is "bf16"): a decoder's results
    are then the circuit's own fp32 ones to the bit."""

    def __init__(self, cc):
        self.cc = cc

    def __getattr__(self, name):
        return getattr(self.cc, name)

    def decoder(self, **options):
        return opened(self.cc, **{"precision": "fp32", **options})


@pytest.fixture(name = "cc")
def cc_fixture(build_pc):
    return jc.compile(jc.DFA.contains([[1, 2]], V), build_pc("hmm", N, V))


def test_the_loop(cc):
    data = torch.randint(0, V, (4, N), generator = torch.Generator().manual_seed(0))
    scope = dict(cc = AtFp32(cc), data = data, n = N)
    exec(example("the loop"), scope)
    with juice.fast_inference():
        want = cc.conditional(data[:, :N - 1], targets = [N - 1], precision = "fp32")
    torch.testing.assert_close(scope["logp"], want, atol = 2e-5, rtol = 0.0)


def test_what_holds(cc):
    prompts = torch.tensor([[1, -1, -1, 0, -1, -1], [-1] * 6, [-1, 2, 0, -1, -1, 1]])
    scope = dict(cc = cc, prompts = prompts)
    exec(example("what holds"), scope)
    for strings in (scope["x"][:, None], scope["y"]):
        assert strings.shape == (3, 1 if strings is not scope["y"] else 8, N)
        assert ((strings.cpu() == prompts[:, None]) | (prompts[:, None] < 0)).all()
        assert all(cc.constraint.accepts(row) for row in strings.flatten(0, 1).tolist())


def test_blocks_of_a_text(build_pc):
    """Every row at its own place of the constraint, its block's parameters its own, some of each block taken: whatever was drawn can still be ended."""
    n, B, rng = 4, 5, random.Random(0)
    pc, dfa = build_pc("hmm", n, V, gates = dict(child_gate = CHILD_GATES["fine"], node_gate = NODE_GATES["block"])), jc.DFA.contains([[0, 1, 2, 1], [2, 2, 0]], V)
    begun = []

    def network(texts):
        begun.append([list(t) for t in texts])
        g = torch.Generator().manual_seed(len(begun))
        return {ns: torch.randn(t.shape, generator = g).cuda() for ns, t in make_gates(pc, B).items()}
    scope = dict(jc = jc, pc = pc, dfa = dfa, V = V, texts = [[] for _ in range(B)], blocks = 6, network = network, accepted = lambda block: block[:rng.randrange(1, n + 1)])
    exec(example("blocks of a text"), scope)
    live, texts = dfa.live_states(), scope["texts"]
    assert len(begun) == 6 and len({len(t) for t in texts}) > 1 and all(live[dfa.run(t)] for t in texts)
    assert all(t[:len(was)] == was for before in begun for t, was in zip(texts, before))


@pytest.mark.parametrize("candidates", [False, True])
def test_generation_with_a_language_model(cc, candidates):
    transformers = pytest.importorskip("transformers")
    processor, top = example("the processor"), example("its candidates")
    if candidates:                                                  # the four lines from `c = ...` replaced
        body = textwrap.indent(top, " " * 8)
        start = processor.index("        c = self.decoder")
        end = processor.index("        return scores")
        processor = processor[:start] + body + "\n" + processor[end:]
    torch.manual_seed(0)
    config = transformers.GPT2Config(vocab_size = 70, n_positions = 32, n_embd = 16, n_layer = 1, n_head = 2,
                                     bos_token_id = 69, eos_token_id = 69, pad_token_id = 68)
    model = transformers.GPT2LMHeadModel(config).cuda().eval()       # the PC's 3 tokens and 67 more (EOS among them)
    prompt = torch.randint(0, 70, (2, 3), generator = torch.Generator().manual_seed(1)).cuda()
    scope = dict(torch = torch, jc = jc, cc = cc, pc = cc.pc, V = V, model = model, prompt = prompt)
    with torch.no_grad():
        exec(processor, scope)
        free = jc.compile(jc.DFA.anything(V), cc.pc)               # the circuits' own queries, no decoder
        plain = scope["ConstrainedProcessor"](cc, free, prompt.size(1))
        want = model.generate(prompt, max_new_tokens = cc.n, num_beams = 4, logits_processor = [plain])
    out = scope["out"]
    assert out.shape == (2, 3 + N) and torch.equal(out, want)
    assert all(cc.constraint.accepts(row) for row in out[:, 3:].tolist())


class Plain:
    """A circuit whose decoder answers with the circuit's own queries (inside a fast_inference scope)."""

    def __init__(self, cc):
        self.cc, self.n = cc, cc.n

    @contextlib.contextmanager
    def decoder(self, **defaults):
        with juice.fast_inference():
            yield SimpleNamespace(conditional = lambda *a, **k: self.cc.conditional(*a, **{**defaults, **k}))


def test_masked_diffusion(cc):
    diffusion = example("masked diffusion")
    B, MASK = 8, 7

    def run(circuit):
        g = torch.Generator(device = "cuda").manual_seed(0)
        denoiser = lambda x: torch.randn(x.size(0), x.size(1), V, generator = g, device = "cuda")
        scope = dict(torch = torch, cc = circuit, V = V, B = B, MASK = MASK, denoiser = denoiser)
        exec(diffusion, scope)
        return scope["x"]

    x = run(cc)
    assert torch.equal(x, run(Plain(cc)))
    assert not (x == MASK).any() and all(cc.constraint.accepts(row) for row in x.tolist())


def test_per_sample_inputs(build_pc):
    pc = build_pc("hmm", N, V, input_dist = juice.nodes.distributions.SoftEvidenceCategorical)
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, V, (4, N), generator = g).cuda()
    missing, t = (torch.rand(4, N, generator = g) < 0.5).cuda(), 2
    missing[:, t] = True
    E = torch.randn(4, N, V, generator = g).cuda()
    scope = dict(cc = jc.compile(jc.DFA.anything(V), pc), E = E, x = x, missing = missing, t = t)
    exec(example("per-sample inputs"), scope)
    want = pc(x, missing_mask = missing, categorical_evidence_logp = E)
    assert (scope["logp"] - want).abs().max() < 1e-5
    with_t, seen = x[None].repeat(V, 1, 1), missing.clone()
    with_t[:, :, t], seen[:, t] = torch.arange(V)[:, None], False
    joint = torch.cat([pc(y, missing_mask = seen, categorical_evidence_logp = E) for y in with_t], 1)
    assert (scope["logp_t"] - (joint - joint.logsumexp(1, keepdim = True))).abs().max() < 1e-3                             # (a conditional's default: bf16)


def test_slots_for_a_samples_candidates():
    """A latent for every position, its token a low-rank sum over four slots for tokens of a vocabulary of nine."""
    B, t, H, K, low = 3, 1, 4, 4, lambda: juice.parameterizations.LowRank(rank = 2)
    torch.manual_seed(0)
    with juice.set_block_size(4):
        slot = lambda v: juice.nodes.inputs(v, num_node_blocks = 1, dist = juice.nodes.distributions.Categorical(num_cats = K))
        leaves = [slot(0), slot(1)]
        emit = [juice.nodes.summate(juice.nodes.multiply(leaf), num_node_blocks = 1, parameterization = low()) for leaf in leaves]
        move = juice.nodes.summate(juice.nodes.multiply(emit[1]), num_node_blocks = 1, parameterization = low())
        root = juice.nodes.summate(juice.nodes.multiply(emit[0], move), num_node_blocks = 1, block_size = 1)
    root.init_parameters(perturbation = 2.0)
    for leaf in leaves:
        leaf.set_params(torch.eye(K), normalize = False)
    pc = juice.compile(root, verbose = False, precision = "fp32").to("cuda")
    given = {ns: (torch.randn(B, H, 2, device = "cuda"), torch.randn(B, 2, H, device = "cuda")) for ns in (*emit, move)}
    ids = torch.stack([torch.stack([torch.randperm(9)[:K] for _ in range(2)]) for _ in range(B)]).cuda()
    at = torch.randint(0, K, (B, 2), device = "cuda")
    x = ids.gather(2, at[:, :, None])[:, :, 0]
    scope = dict(cc = jc.compile(jc.DFA.anything(9), pc), given = given, ids = ids, x = x, t = t)
    exec(example("slots"), scope)
    joint = torch.stack([pc(torch.stack([at[:, 0], torch.full_like(at[:, 0], k)], 1), sum_external_params = given)[:, 0] for k in range(K)], 1)
    assert scope["logp"].shape == (B, K)
    assert (scope["logp"] - joint.log_softmax(dim = 1)).abs().max() < 1e-4

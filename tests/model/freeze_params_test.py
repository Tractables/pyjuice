"""`TensorCircuit.freeze_params` / `unfreeze_params` -- sum node groups whose parameters no update moves -- and
`get_node_params(as_matrix = True)`, a group's parameters as a dense table where the circuit keeps them.

A frozen group must stay bit for bit through every update path (`mini_batch_em` and the EM optimizers on it, the
conditional update of a gated group, the gradient optimizers' step and projection, a below-fp32 circuit's master copy),
and every other group must be updated as without the freeze (EM: a node's update reads its own flows alone -- equal up to
the order the backward's atomics sum the flows in, run to run)."""
import pytest
import torch

import pyjuice as juice
import pyjuice.nodes.distributions as dists
from pyjuice.nodes import inputs, multiply, summate
from pyjuice.parameterizations import BlockScale

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU")
NUM_CATS = 5
B = 96


def _build(seed = 0, gated = True):
    """6 variables: a sum group over x0 x1 and its TIED copy over x2 x3, a gated group (BlockScale, the conditional
    update; gated = False: a plain one) over x4 x5, a group with partial edges over their product, the root -> (root,
    {name: group})"""
    torch.manual_seed(seed)
    with juice.set_block_size(4):
        i = [inputs(v, num_node_blocks = 2, dist = dists.Categorical(num_cats = NUM_CATS)) for v in range(6)]
        a = summate(multiply(i[0], i[1]), num_node_blocks = 2)
        b = a.duplicate(multiply(i[2], i[3]), tie_params = True)
        g = summate(multiply(i[4], i[5]), num_node_blocks = 2,
                    parameterization = BlockScale(ch_block_size = 2, apply_z_correction = True) if gated else None)
        p = summate(multiply(a, b, g), num_node_blocks = 2, edge_ids = torch.tensor([[0, 1], [0, 1]]))
        root = summate(multiply(p), num_node_blocks = 1, block_size = 1)
    torch.manual_seed(seed)
    root.init_parameters(perturbation = 2.0)
    return root, dict(a = a, b = b, g = g, p = p, root = root, i0 = i[0])


def _circuit(dev, seed = 0, gated = True, **kw):
    root, groups = _build(seed, gated)
    pc = juice.compile(root, verbose = False, **kw).to(dev)
    return pc, groups


def _flows(pc, groups, dev, seed = 3):
    """a forward and a backward on fixed data (the gate's external parameters fixed too)"""
    torch.manual_seed(seed)
    x = torch.randint(0, NUM_CATS, [B, 6], device = dev)
    gate = torch.randn(groups["g"].parameterization.tensor_shapes(groups["g"], B)[0], device = dev) * 0.5
    ext = {groups["g"]: gate}
    pc(x, sum_external_params = ext)
    pc.backward(x, sum_external_params = ext, flows_memory = 0.0)
    return x, ext


def _ranges(pc, groups, names):
    return [tuple(groups[n].get_source_ns()._param_range if groups[n].is_tied() else groups[n]._param_range) for n in names]


def _owned(pc, exclude):
    """a mask over `params` of the sum groups' ranges outside `exclude`"""
    m = torch.zeros(pc.params.numel(), dtype = torch.bool, device = pc.params.device)
    for ns in pc.root_ns:
        if ns.is_sum() and not ns.is_tied() and tuple(ns._param_range) not in exclude:
            m[ns._param_range[0]:ns._param_range[1]] = True
    return m


@cuda_only
def test_get_node_params_as_matrix_matches_the_nodes():
    dev = torch.device("cuda:0")
    pc, groups = _circuit(dev)
    pc.update_parameters()
    for name in ("a", "g", "p", "root"):
        ns = groups[name]
        dense = pc.get_node_params(ns, as_matrix = True)
        assert dense.device == pc.params.device and dense.dtype == torch.float32
        assert torch.equal(dense.cpu(), ns.get_params(as_matrix = True)), name
        assert torch.equal(pc.get_node_params(ns).cpu(), ns.get_params()), name          # (the blocks: as before)
        assert torch.equal(pc.get_node_params(ns, clone = False).cpu(), ns.get_params()), name
    assert pc.get_node_params(groups["b"], as_matrix = True) is None                      # (a tied copy: as before)
    # (partial edges: the missing blocks zero)
    dense = pc.get_node_params(groups["p"], as_matrix = True)
    assert dense.shape == (8, 8) and float(dense[:4, 4:].abs().sum()) == 0.0 and float(dense[4:, :4].abs().sum()) == 0.0


@cuda_only
@pytest.mark.parametrize("opt", ["mini_batch_em", "anemone", "full_batch_em"])
@pytest.mark.parametrize("frozen_names", [("root", "b"), ("g", "p")])     # (b: the tied copy -- its source a frozen; g: gated)
def test_frozen_groups_stay_and_the_rest_update_as_without(opt, frozen_names):
    dev = torch.device("cuda:0")
    arms = {}
    for freeze in (False, True):
        pc, groups = _circuit(dev)
        if freeze:
            pc.freeze_params([groups[n] for n in frozen_names])
            owners = {"b": "a"}
            assert {id(ns) for ns in pc.frozen_params} == {id(groups[owners.get(n, n)]) for n in frozen_names}
        before = pc.params.detach().clone()
        make = dict(mini_batch_em = lambda: juice.optim.MiniBatchEM(pc, step_size = 0.5, pseudocount = 0.1),
                    anemone = lambda: juice.optim.Anemone(pc, step_size = 0.5, momentum = 0.9, pseudocount = 0.1),
                    full_batch_em = lambda: juice.optim.FullBatchEM(pc, pseudocount = 0.1))[opt]
        o = make()
        _flows(pc, groups, dev, seed = 3)
        o.step()
        one = pc.params.detach().clone()                     # (one step: the same flows in both arms)
        for step in range(1, 3):                             # (more steps: the frozen groups stay; the rest's flows differ
            _flows(pc, groups, dev, seed = 3 + step)         #  from the other arm's now -- the frozen values differ)
            o.step()
        arms[freeze] = (pc, groups, before, one, pc.params.detach().clone())
    pc, groups, before, one, after = arms[True]
    frozen = _ranges(pc, groups, frozen_names)
    for ps, pe in frozen:
        assert torch.equal(after[ps:pe], before[ps:pe]), (ps, pe)
    keep = _owned(pc, frozen)
    ref = arms[False][3]
    assert keep.any() and torch.allclose(one[keep], ref[keep], rtol = 1e-5, atol = 1e-7), \
        float((one[keep] - ref[keep]).abs().max())
    assert not torch.equal(one[keep], before[keep])                                       # (they did move)


@cuda_only
@pytest.mark.parametrize("opt", ["sgd", "adam"])
def test_frozen_groups_stay_under_the_gradient_optimizers(opt):
    dev = torch.device("cuda:0")
    pc, groups = _circuit(dev)
    pc.freeze_params([groups["p"], groups["b"]])
    before = pc.params.detach().clone()
    o = (juice.optim.SGD(pc, lr = 0.1) if opt == "sgd" else juice.optim.Adam(pc, lr = 0.05))
    for step in range(3):
        _flows(pc, groups, dev, seed = 3 + step)
        o.step()
    frozen = _ranges(pc, groups, ("p", "b"))
    for ps, pe in frozen:
        assert torch.equal(pc.params[ps:pe], before[ps:pe]), (opt, ps, pe)
    keep = _owned(pc, frozen)
    assert not torch.equal(pc.params[keep], before[keep])
    for name in ("root",):                                                               # (normalized after the projection)
        sums = pc.get_node_params(groups[name], as_matrix = True).sum(-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol = 1e-5), sums


@cuda_only
def test_frozen_groups_below_fp32_keep_their_stored_values():
    dev = torch.device("cuda:0")
    pc, groups = _circuit(dev, param_dtype = torch.bfloat16)
    pc.freeze_params(groups["p"])
    before = pc.params.detach().clone()
    o = juice.optim.Anemone(pc, step_size = 0.5, momentum = 0.9, pseudocount = 0.1)
    for step in range(2):
        _flows(pc, groups, dev, seed = 3 + step)
        o.step()
    ps, pe = groups["p"]._param_range
    assert torch.equal(pc.params[ps:pe], before[ps:pe])
    master = getattr(pc, "params_master", None)
    if master is not None:
        assert torch.equal(master[ps:pe], before[ps:pe].float())


@cuda_only
def test_unfreeze_lets_them_move_again():
    dev = torch.device("cuda:0")
    arms = {}
    for freeze in (False, True):
        pc, groups = _circuit(dev)
        if freeze:
            pc.freeze_params(groups["root"])
            pc.unfreeze_params([groups["root"]])
            assert pc.frozen_params == ()
        _flows(pc, groups, dev)
        pc.mini_batch_em(step_size = 0.5, pseudocount = 0.1)
        arms[freeze] = pc.params.detach().clone()
    assert torch.allclose(arms[True], arms[False], rtol = 1e-5, atol = 1e-7), float((arms[True] - arms[False]).abs().max())


@cuda_only
def test_freeze_params_refuses_what_it_cannot_freeze():
    dev = torch.device("cuda:0")
    pc, groups = _circuit(dev)
    with pytest.raises(NotImplementedError):
        pc.freeze_params(groups["i0"])
    with pytest.raises(ValueError):
        pc.freeze_params(groups["p"].chs[0])                                            # (a product group)
    _, other = _build(seed = 1)
    with pytest.raises(ValueError):
        pc.freeze_params(other["root"])                                                 # (another circuit's)
    with pytest.raises(TypeError):
        pc.freeze_params(["root"])
    assert pc.frozen_params == ()


def _pf_slots(pc, groups, names):
    """a mask over `param_flows` of the named groups' slots (a tied copy's: its source's)"""
    m = torch.zeros(pc.param_flows.numel(), dtype = torch.bool, device = pc.param_flows.device)
    for n in names:
        ns = groups[n].get_source_ns() if groups[n].is_tied() else groups[n]
        m[ns._param_flow_range[0]:ns._param_flow_range[1]] = True
    return m


@cuda_only
@pytest.mark.parametrize("graphs", [False, True])
@pytest.mark.parametrize("frozen_names, skipped", [(("root",), True), (("a",), True), (("p", "root"), True), (("g",), False)])
def test_frozen_plain_layers_compute_no_param_flows(frozen_names, skipped, graphs):
    """a plain sum layer whose node groups are all frozen writes no parameter flows (its slots stay zero); every other
    slot, the node and element flows as without the freeze -- at flows_memory 0 and 1, eager and with CUDA graphs; a
    parameterized layer (BlockScale) keeps its flows"""
    dev = torch.device("cuda:0")
    pcs = {}
    for name in ("plain", "frozen"):
        pc, groups = _circuit(dev)
        pc.cuda_graphs = graphs
        if name == "frozen":
            pc.freeze_params([groups[n] for n in frozen_names])
        pcs[name] = (pc, groups)
    pc_f, groups = pcs["frozen"]
    assert bool(pc_f._frozen_layers()) == skipped
    for rep in range(3):                                                 # (graphs: the second records, the third replays)
        res = {}
        for name, (pc, gr) in pcs.items():
            x, ext = _flows(pc, gr, dev)
            pc.backward(x, sum_external_params = ext, flows_memory = 1.0)     # (an accumulating pass after the storing one)
            res[name] = (pc.param_flows.clone(), pc.node_flows.clone(), pc.element_flows.clone())
        froz = _pf_slots(pc_f, groups, frozen_names)
        (pf0, nf0, ef0), (pf1, nf1, ef1) = res["plain"], res["frozen"]
        assert torch.allclose(nf1, nf0, rtol = 1e-5, atol = 1e-6) and torch.allclose(ef1, ef0, rtol = 1e-5, atol = 1e-6)
        assert torch.allclose(pf1[~froz], pf0[~froz], rtol = 1e-5, atol = 1e-7)
        assert bool((pf0[froz] != 0).any())                              # (there are flows to skip)
        if skipped:
            assert bool((pf1[froz] == 0).all()), (frozen_names, rep)
        else:
            assert torch.allclose(pf1[froz], pf0[froz], rtol = 1e-5, atol = 1e-7)
    # unfrozen again: the flows come back (a new plan and graph key)
    pc_f.unfreeze_params([groups[n] for n in frozen_names])
    assert not pc_f._frozen_layers()
    x, ext = _flows(pc_f, groups, dev)
    x0, ext0 = _flows(*pcs["plain"], dev)
    assert torch.allclose(pc_f.param_flows, pcs["plain"][0].param_flows, rtol = 1e-5, atol = 1e-7)


@cuda_only
def test_frozen_plain_layers_with_param_flows_mask():
    """the backward's `param_flows_mask` with frozen layers: the frozen slots zero, the others as without the freeze
    (the gated group plain here: BlockScale takes no mask)"""
    dev = torch.device("cuda:0")
    out = []
    for freeze in (False, True):
        pc, groups = _circuit(dev, gated = False)
        if freeze:
            pc.freeze_params([groups["root"], groups["p"]])
        torch.manual_seed(3)
        x = torch.randint(0, NUM_CATS, [B, 6], device = dev)
        mask = torch.arange(B, device = dev) % 3 != 0
        pc(x)
        pc.backward(x, flows_memory = 0.0, param_flows_mask = mask)
        out.append((pc.param_flows.clone(), _pf_slots(pc, groups, ("root", "p"))))
    (pf0, froz), (pf1, _) = out
    assert bool((pf1[froz] == 0).all()) and bool((pf0[froz] != 0).any())
    assert torch.allclose(pf1[~froz], pf0[~froz], rtol = 1e-5, atol = 1e-7)

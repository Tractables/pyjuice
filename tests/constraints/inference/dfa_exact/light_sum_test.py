"""The light sum kernel (``kernels/c/light_sum.cu``, :mod:`...kernels.sum.light`) against its definition in float64, over layouts of everything it takes: blocks of any power of two, edges
in any order with dummies among them, several regions of columns, external parameters of every sample or shared, compact lanes, pruned columns, index lists, values added to."""

import numpy as np
import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("a CUDA kernel", allow_module_level = True)

from pyjuice.constraints.inference.dfa_exact.kernels.sum import light

if light._module() is None:
    pytest.skip("the kernel does not build here", allow_module_level = True)

INF = float("inf")


def logsumexp(x: np.ndarray, axis: int) -> np.ndarray:
    top = x.max(axis = axis, keepdims = True)
    with np.errstate(invalid = "ignore", divide = "ignore"):
        out = np.log(np.exp(np.where(np.isinf(top), -INF, x - top)).sum(axis = axis)) + np.squeeze(top, axis)
    return np.where(np.isneginf(np.squeeze(top, axis)), -INF, out)


class Layout:
    """Regions of rows in one buffer: ``B`` samples of some slots each, or (``lanes``) a row's lanes of every sample one after the other, some samples without any; ``prune``: some of the
    columns live, in a lane order."""

    def __init__(self, rng, regions: int, B: int, lanes: bool, prune: bool, most: int = 6):
        self.B, self.lanes = 1 if lanes else B, lanes
        if lanes:
            count = rng.integers(0, most + 1, (regions, B))
            count[np.arange(regions), rng.integers(0, B, regions)] += 1
            self.coff = np.concatenate([np.zeros((regions, 1), dtype = np.int64), count.cumsum(1)], axis = 1)
            self.slots = self.coff[:, -1]
            self.sample = [np.repeat(np.arange(B), c) for c in count]
        else:
            self.coff, self.slots = np.zeros((1, 1), dtype = np.int64), rng.integers(1, most + 1, regions)
            self.sample = [np.repeat(np.arange(B), s) for s in self.slots]
        self.Bq = B
        self.cols = self.slots * self.B
        self.rows = 64 * rng.integers(7, 9, regions)                              # (room for every block of a test in one region)
        self.width = self.cols + rng.integers(0, 4, regions)
        self.first = 5 + np.concatenate([[0], np.cumsum(self.rows)[:-1]])
        gap = rng.integers(0, 9, regions)
        self.offset = np.cumsum(gap) + np.concatenate([[0], np.cumsum(self.rows * self.width)[:-1]])
        self.size = int(self.offset[-1] + self.rows[-1] * self.width[-1]) + 3
        self.live = [np.sort(rng.permutation(c)[:rng.integers(1, c + 1)]) if prune else np.arange(c) for c in self.cols]
        order = [np.concatenate([v, np.setdiff1d(np.arange(c), v)]) for v, c in zip(self.live, self.cols)]
        self.perm = np.concatenate(order)
        self.perm_first = np.concatenate([[0], np.cumsum(self.cols)[:-1]])
        self.prune = prune

    def tables(self) -> dict:
        return {k: tensor(v) for k, v in (("offset", self.offset), ("width", self.width), ("first", self.first), ("slots", self.slots))}

    def order(self):
        if not self.prune:
            return None
        import types
        return types.SimpleNamespace(perm = tensor(self.perm, np.int32), reg_first = tensor(self.perm_first), reg_live = tensor([len(v) for v in self.live]))

    def at(self, r: int, row: int) -> int:
        return int(self.offset[r] + (row - self.first[r]) * self.width[r])


def tensor(x, dtype = np.int64) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(np.asarray(x, dtype = dtype))).cuda()


def values(rng, size: int, spread: float) -> np.ndarray:
    x = (rng.standard_normal(size) * spread).astype(np.float32)
    x[rng.random(size) < 0.15] = -INF
    return x


def weights(rng, size: int) -> np.ndarray:
    w = rng.random(size).astype(np.float32)
    w[rng.random(size) < 0.2] = 0.0
    return w


class Gates:
    """Log-scales of ``cells`` cells and log normalizers of ``nodes`` node rows, of every sample or shared."""

    def __init__(self, rng, lay: Layout, cells: int, nodes: int, shared: bool):
        n = 1 if shared else lay.Bq
        self.shared, self.scales, self.lz = shared, rng.standard_normal((cells, n)).astype(np.float32), rng.standard_normal((n, nodes)).astype(np.float32)
        self.lay = lay

    def taken(self) -> tuple:
        """The part's gates (:func:`~...queries.backend.forward.part_gates`' keys the kernel reads), and the last eight of ``gate_launch``'s."""
        lay, stride = self.lay, 0 if self.shared else self.lz.shape[1]
        gated = dict(minor = tensor(self.scales, np.float32), mstride = 0 if self.shared else self.scales.shape[1], lanes = True if lay.lanes else None)
        steps = int(np.ceil(np.log2(lay.Bq + 1))) + 1
        at = tensor(np.arange(len(lay.slots)) if lay.lanes else [0])
        return gated, (None, stride, tensor(self.lz, np.float32), stride, tensor(lay.coff.reshape(-1)), at, lay.Bq, steps)

    def scale(self, cell, s):
        return self.scales[cell, 0 if self.shared else s].astype(np.float64)

    def log_z(self, node, s):
        return self.lz[0 if self.shared else s, node].astype(np.float64)


CASES = [dict(BS = BS, gates = gates, lanes = lanes, prune = prune, sel = sel, seed = 100 * i + j)
         for i, (BS, gates) in enumerate([(1, None), (4, None), (8, "samples"), (16, None), (16, "shared"), (32, "samples"), (64, None), (64, "samples")])
         for j, (lanes, prune, sel) in enumerate([(False, False, False), (False, True, True), (True, False, False), (True, False, True)])]


def close(got: np.ndarray, want: np.ndarray, wrote: np.ndarray, before: np.ndarray):
    assert np.array_equal(got[~wrote], before[~wrote]), "written past its rows and columns"
    g, w = got[wrote].astype(np.float64), want[wrote]
    assert np.array_equal(np.isneginf(g), np.isneginf(w))
    fin = np.isfinite(w)
    assert fin.any()
    assert np.abs(g - w)[fin].max() <= 4e-6 * (1 + np.abs(w[fin]).max()), float(np.abs(g - w)[fin].max())


@pytest.mark.parametrize("spread", [4.0, 70.0])
@pytest.mark.parametrize("case", CASES, ids = lambda c: "-".join(f"{k}={v}" for k, v in c.items() if k != "seed"))
def test_forward(case, spread):
    rng = np.random.default_rng(case["seed"])
    BS, B = case["BS"], 3
    lay = Layout(rng, 3, B, case["lanes"], case["prune"])
    regs = rng.integers(0, 3, 7)
    slot = {r: rng.permutation(lay.rows[r] // BS) for r in range(3)}
    taken = {r: 0 for r in range(3)}
    nids = []
    for r in regs:
        nids.append(int(lay.first[r] + BS * slot[r][taken[r]]))
        taken[r] += 1
    nids, E, elem_first, elems, NG = np.asarray(nids), int(rng.integers(1, 90)), 4, 50, max(min(BS, 8), BS // 2)
    ew = int(lay.cols.max()) + 2
    x, w = values(rng, elems * ew, spread), weights(rng, 5000)
    cids = rng.integers(0, elem_first + elems, (7, E))
    pids = np.where(cids >= elem_first, rng.integers(0, w.size - BS, (7, E)), 0)
    ck = rng.integers(1, 9, 7)
    cells = rng.integers(0, 40, (7, E)) * (cids >= elem_first)
    gates = None if case["gates"] is None else Gates(rng, lay, 40 + 8 * 9, int(lay.first[-1] + lay.rows[-1]), case["gates"] == "shared")
    before = rng.standard_normal(lay.size).astype(np.float32)
    out, sel = tensor(before, np.float32), np.sort(rng.permutation(7)[:4]) if case["sel"] else np.arange(7)
    gated = g = None
    if gates is not None:
        gated, last = gates.taken()
        gated.update(node_gate = NG)
        g = (tensor(cells, np.int32), None, tensor(ck, np.int32), *last)
    assert light.forward(out, tensor(x, np.float32), tensor(w, np.float32), tensor(nids), tensor(cids, np.int32), tensor(pids), tensor(regs), lay.tables(), elem_first, ew, lay.B, BS,
                         int(lay.cols[regs[sel]].max()), None if lay.order() is None else type("L", (), dict(lanes = lay.order()))(), tensor(sel, np.int32) if case["sel"] else None,
                         len(sel), gated, g)
    want, wrote = before.astype(np.float64), np.zeros(lay.size, dtype = bool)
    for b in sel:
        r = regs[b]
        for i in range(BS):
            a = lay.at(r, nids[b] + i)
            wrote[a:a + lay.cols[r]] = True
            want[a:a + lay.cols[r]] = -INF
            for c in lay.live[r]:
                s, real = lay.sample[r][c], cids[b] >= elem_first
                t = np.where(real, x[(np.maximum(cids[b], elem_first) - elem_first) * ew + c], -INF).astype(np.float64)
                with np.errstate(divide = "ignore"):
                    t = t + np.log(w[pids[b] + i].astype(np.float64))
                if gates is not None:
                    t = t + gates.scale(cells[b] + i // NG * ck[b], s)
                want[a + c] = logsumexp(t[None], 1)[0] - (gates.log_z(nids[b] + i, s) if gates is not None else 0.0)
    close(out.cpu().numpy(), want, wrote, before)


@pytest.mark.parametrize("spread", [4.0, 70.0])
@pytest.mark.parametrize("cbs", [1, 8, 40])
@pytest.mark.parametrize("case", CASES, ids = lambda c: "-".join(f"{k}={v}" for k, v in c.items() if k != "seed"))
def test_top_down(case, cbs, spread):
    rng = np.random.default_rng(case["seed"] + 7 * cbs)
    BS, B, CB = case["BS"], 3, 5
    lay = Layout(rng, 3, B, case["lanes"], case["prune"])
    column = int(rng.integers(0, 3))                                             # (a child block's columns are its parents': here one region's, of three rows of blocks)
    lay.rows[:] = 64
    lay.width[:], lay.cols[:], lay.slots[:] = lay.width[column], lay.cols[column], lay.slots[column]
    lay.live, lay.sample = [lay.live[column]] * 3, [lay.sample[column]] * 3
    if lay.lanes:
        lay.coff = np.repeat(lay.coff[column:column + 1], 3, axis = 0)
    order = np.concatenate([lay.live[0], np.setdiff1d(np.arange(lay.cols[0]), lay.live[0])])
    lay.perm, lay.perm_first = np.tile(order, 3), np.arange(3) * lay.cols[0]
    lay.first, lay.offset = 5 + 64 * np.arange(3), 2 + 64 * lay.width[0] * np.arange(3)
    lay.size = int(lay.offset[-1] + 64 * lay.width[0]) + 3
    cols = int(lay.cols[0])
    counts = rng.integers(1, 4, CB)
    ptr = np.concatenate([[0], np.cumsum(counts)])
    P = int(ptr[-1])
    par_reg = rng.integers(0, 3, P)
    par_nid = lay.first[par_reg] + BS * rng.integers(0, 64 // BS, P)
    y, w = values(rng, lay.size, spread), weights(rng, 9000)
    par_pid = rng.integers(0, w.size - cbs * BS, P)
    elem_first, ew = 4, cols + 2
    rows, adds = elem_first + cbs * rng.permutation(CB + 2)[:CB], rng.integers(0, 2, CB)
    before = np.where(rng.random((CB + 2) * cbs * ew) < 0.1, -INF, rng.standard_normal((CB + 2) * cbs * ew)).astype(np.float32)
    out, sel = tensor(before, np.float32), np.sort(rng.permutation(CB)[:3]) if case["sel"] else np.arange(CB)
    NG, gated, last = max(min(BS, 8), BS // 2), None, (None,) * 8
    grow, ck, gcbs = 6 * rng.integers(0, 5, P), rng.integers(6, 9, P), 8 * rng.integers(1, 3, P)
    lc = gcbs * rng.integers(0, 2, P)
    gates = None if case["gates"] is None else Gates(rng, lay, 200, int(lay.first[-1] + 64), case["gates"] == "shared")
    tables = dict(cb_row = tensor(rows), cb_reg = tensor(np.full(CB, -1)), cb_ivreg = tensor(np.full(CB, column)), cb_add = tensor(adds), par_ptr = tensor(ptr, np.int32),
                  par_nid = tensor(par_nid), par_reg = tensor(par_reg), par_pid = tensor(par_pid), max_parents = int(counts.max()))
    if gates is not None:
        gated, last = gates.taken()
        tables["gate"] = dict(node_gate = NG, uniform = {8: True}, row = tensor(grow), ck = tensor(ck), lc = tensor(lc), cbs = tensor(gcbs))
    nodes = tensor(y, np.float32)
    assert light.top_down(out, nodes, tensor(w, np.float32), tables, lay.tables(), elem_first, ew, lay.B, BS, cbs, cols, None if lay.order() is None else
                          type("L", (), dict(lanes = lay.order()))(), tensor(sel, np.int32) if case["sel"] else None, len(sel), gated, last)
    want, wrote = before.astype(np.float64), np.zeros(before.size, dtype = bool)
    for b in sel:
        for m in range(cbs):
            a = int((rows[b] - elem_first + m) * ew)
            wrote[a:a + cols] = True
            for c in range(cols):
                s, t = lay.sample[0][c], []
                for p in range(ptr[b], ptr[b + 1]) if c in lay.live[0] else ():
                    n = np.arange(BS)
                    v = y[[lay.at(par_reg[p], par_nid[p] + i) + c for i in n]].astype(np.float64)
                    with np.errstate(divide = "ignore"):
                        v = v + np.log(w[par_pid[p] + m * BS + n].astype(np.float64))
                    if gates is not None:
                        v = v + gates.scale(grow[p] + n // NG * ck[p] + (lc[p] + m) // gcbs[p], s) - gates.log_z(par_nid[p] + n, s)
                    t.append(v)
                v = logsumexp(np.concatenate(t)[None], 1)[0] if t else -INF
                want[a + c] = np.logaddexp(want[a + c], v) if adds[b] else v
    close(out.cpu().numpy(), want, wrote, before)


def test_the_bits_of_a_value_are_its_own():
    """Alone, or beside others -- another number of columns, of blocks, another tile -- a value has the same bits."""
    rng = np.random.default_rng(3)
    BS, E, W = 16, 100, 40
    x, w = tensor(values(rng, E * W, 5.0), np.float32), tensor(weights(rng, 4 * E * BS), np.float32)
    nids, cids, pids = 16 * np.arange(4), np.tile(np.arange(E), (4, 1)), np.arange(4)[:, None] * E * BS + np.arange(E)[None, :] * BS

    def run(cols: int, most: int, sel = None):
        out = torch.zeros(64 * W, device = "cuda")
        regions = dict(offset = tensor([0]), width = tensor([W]), first = tensor([0]), slots = tensor([cols]))
        assert light.forward(out, x, w, tensor(nids), tensor(cids), tensor(pids), tensor([0] * 4), regions, 0, W, 1, BS, most, None, None if sel is None else tensor(sel, np.int32),
                             4 if sel is None else len(sel), None, None)
        return out.view(64, W)
    whole = run(36, 36)
    assert light.tile(4, BS, E, 0, 36, False, False, False) == 16 and light.tile(4, BS, E, 0, 3, False, False, False) == 4
    assert torch.equal(run(3, 3)[:, :3], whole[:, :3]) and torch.equal(run(36, 36, [2])[32:48], whole[32:48])


def test_a_sum_far_below_its_columns_shift_is_not_lost():
    """The largest term under a weight of 0, the others hundreds below: the sum is made in logs."""
    x = np.full((3, 1), -300.0, dtype = np.float32)
    x[0] = 40.0
    w = np.asarray([[0.0, 0.5], [0.25, 0.25], [0.75, 0.25]], dtype = np.float32)      # (child, node)
    out = torch.zeros(2, device = "cuda")
    regions = dict(offset = tensor([0]), width = tensor([1]), first = tensor([0]), slots = tensor([1]))
    assert light.forward(out, tensor(x.reshape(-1), np.float32), tensor(w.reshape(-1), np.float32), tensor([0]), tensor([[0, 1, 2]]), tensor([[0, 2, 4]]), tensor([0]), regions, 0, 1, 1, 2,
                         1, None, None, 1, None, None)
    assert torch.allclose(out.cpu(), torch.tensor([-300.0, 40.0 + float(np.log(0.5))]))


@pytest.mark.parametrize("where", ["a weight", "a value", "every value"])
def test_what_is_no_number_is_seen(where):
    """A weight or a value that is no number shows in the sums it is part of, and in no other: a broken circuit does not pass for an impossible string."""
    x, w = np.zeros((40, 2), dtype = np.float32), np.ones((40, 8), dtype = np.float32)
    x[:, 1] = -INF
    if where == "a weight":
        w[37, 5] = np.nan
    else:
        x[7 if where == "a value" else slice(None), 0] = np.nan
    out = torch.zeros(16, device = "cuda")
    regions = dict(offset = tensor([0]), width = tensor([2]), first = tensor([0]), slots = tensor([2]))
    assert light.forward(out, tensor(x.reshape(-1), np.float32), tensor(w.reshape(-1), np.float32), tensor([0]), tensor([np.arange(40)]), tensor([8 * np.arange(40)]), tensor([0]), regions, 0,
                         2, 1, 8, 2, None, None, 1, None, None)
    got = out.view(8, 2).cpu()
    assert bool(torch.isneginf(got[:, 1]).all())
    assert torch.isnan(got[:, 0]).tolist() == ([k == 5 for k in range(8)] if where == "a weight" else [True] * 8)

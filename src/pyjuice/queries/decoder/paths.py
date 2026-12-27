"""
A decoder session's conditionals along paths of small sums (:class:`Paths`): what `Decoder.conditional` -- and a draw of one
variable -- takes wherever the sums its answer reads allow it, one target at a time, in three chained launches a few small
sums long instead of the layers' passes (~50 launches, and the host time they take).

**What an answer reads.** A conditional needs the outsides of the target's input nodes. An outside sums the trees through a
node without the part at and below it, so along the path from the root down to the target no group's inside is needed, only
its normalizers, and the insides of the groups BESIDE the path: the other children of its products. Of those

* a group below which nothing is observed has the value 1, whatever its parameters: the circuit is normalized (checked once
  a session, for the sums' shared parameters; per-sample ones are normalized where they are used), and a missing
  variable's input nodes are 1;
* an input group's values are read off the evidence;
* the others' are kept from call to call -- as the outsides of the groups along the path are --, and computed again, children
  first, where the evidence or the parameters below changed since.

The path begins at the nearest group above the target whose outsides are still those of the evidence (:mod:`.plan`'s rules of
what stays valid). So a left-to-right step computes the sum over the variable just observed, the two sums between it and the
target, and the target's own, however long the circuit.

**How.** The kernels (`parameterizations/lowrank/kernels/c/lowrank_path.cu`) take a sum of at most 64 nodes and 64 children as
one STEP -- down, its children's outsides from its nodes', or up, its nodes' insides from its children's --, a few steps a
launch, and a WIDE sum of up to 1,024 children that are all input nodes, spread over CTAs: one above the target, one stale. A
plan (:meth:`Paths._plan`) is the steps of an answer in order, packed into launches; it depends on what is valid, observed and
given alone, so a decode loop's are made once. Sums with per-sample parameters of the low-rank form
(`SumParameterization.low_rank_terms`: `LowRank`'s "exp_sum", with or without `terms` and `child_log_prior`) and plain sums are
taken alike; samples that share the factors' rows share the work they alone determine.

**Which calls.** One parent a group along the path; input nodes that are Categoricals under hard evidence; a target missing in
every sample; tensors of fp32 read where they lie, their ranks multiples of 4 (128 at most together). Everything else --
marginals, whole draws, several roots, soft evidence, wider sums -- is the layers' passes', and either way the answers agree to
float rounding. The values here are this class's own, in its own buffers: the passes' never read them, nor these the passes'.

**Rows of the session.** `Decoder.select` makes each sample continue a row of the batch as it was; nothing is copied for it.
Values, parameters and priors made before are read through the rows selected since (`Decoder._rows_since`).
"""

from __future__ import annotations

import weakref
from typing import Optional

import numpy as np
import torch

from pyjuice.layer.fused_children import element_children
from pyjuice.model.backend.normalize import normalization_error

from .. import distributions
from ..distributions import categorical
from ..distributions.common import layer_facts
from .plan import INPUT, PROD, SUM, _invalidate, _invalidate_params


#: The kernels serve where they can; off, the layers' passes
ENABLED = True

#: A step's nodes and children, a wide sum's children, the low-rank terms' ranks together: the kernels' most
SMALL, WIDE, RANK = 64, 1024, 128

#: How far from 1 a sum node's shared parameters may add up to for the circuit to count as normalized
NORMALIZED_WITHIN = 1e-5

#: The plans a session keeps (a decode loop has a few a step; evidence changing at random makes new ones for ever)
PLANS_MOST = 512


def _module():
    from pyjuice.parameterizations.lowrank.kernels.c import get_path_module
    return get_path_module()


class _Sum:
    """A sum group the kernels can take: `M` nodes over the `n` nodes of its one product group (`N`: rounded up to a multiple
    of 4); `kids` -- `[(group, at)]`, the children of those products: `at[j]` the group's node in product `j` --, `straight`:
    the groups among them whose node `j` is in product `j` alone; `terms` (None: taken without per-sample parameters only)."""
    __slots__ = ("M", "n", "N", "kids", "straight", "terms", "prior")


class _Target:
    """A target variable's input group `g`: its nodes' Categoricals consecutive rows of `cats` entries of the layer's
    parameters, from `first` on."""
    __slots__ = ("g", "layer", "first", "n", "cats")


_KEPT = weakref.WeakKeyDictionary()                  # a circuit's `_Shapes` (which do not refer to it), by device


class _Shapes:
    """A circuit's groups as the kernels take them: its structure alone, each group's made when first asked. Kept as long as
    the circuit, one a device."""

    def __init__(self, pc, s):
        self.pc, self.s, self.device = weakref.ref(pc), s, pc.params.device
        self.where = {}                              # a group's layer group (its index among the inner ones) and layer
        for k, lg in [(-1, pc.input_layer_group)] + list(enumerate(pc.inner_layer_groups)):
            for layer in lg:
                for ns in layer.nodes:
                    self.where[id(ns)] = (k, layer)
        # Rows for the messages of every sum group of at most `SMALL` nodes
        sizes = np.where((s.kind == SUM) & (s.num_nodes <= SMALL), s.num_nodes, 0)
        self.row = np.where(sizes > 0, np.cumsum(sizes) - sizes, -1).tolist()
        self.num_rows = int(sizes.sum())
        self._sums, self._leaves, self._targets, self._above = {}, {}, {}, {}
        self._children, self._on, self._orders = {}, {}, {}

    @staticmethod
    def of(pc, s) -> "_Shapes":
        kept = _KEPT.setdefault(pc, {})
        key = str(pc.params.device)
        got = kept.get(key)
        if got is None or got.s is not s:
            got = kept[key] = _Shapes(pc, s)
        return got

    def children(self, g) -> list:
        return self.s.ch_idx[self.s.ch_ptr[g]:self.s.ch_ptr[g + 1]].tolist()

    def above(self, g) -> Optional[int]:
        """The one sum group over the one product group that `g` is a child of, or None."""
        got = self._above.get(g, -1)
        if got == -1:
            s, got = self.s, None
            up = s.par_idx[s.par_ptr[g]:s.par_ptr[g + 1]]
            if up.size == 1 and s.kind[up[0]] == PROD:
                up = s.par_idx[s.par_ptr[up[0]]:s.par_ptr[up[0] + 1]]
                if up.size == 1 and s.kind[up[0]] == SUM:
                    got = int(up[0])
            self._above[g] = got
        return got

    def sum(self, g) -> Optional[_Sum]:
        """The sum group `g`'s :class:`_Sum`, or None where the kernels do not take it."""
        got = self._sums.get(g, -1)
        if got == -1:
            got = self._sums[g] = self._sum(g)
        return got

    def _sum(self, g) -> Optional[_Sum]:
        s, f = self.s, _Sum()
        prods = self.children(g)
        if s.num_nodes[g] > SMALL or len(prods) != 1 or s.kind[prods[0]] != PROD or s.num_nodes[prods[0]] > WIDE:
            return None
        p, ns = prods[0], s.groups[g]
        f.M, f.n = int(s.num_nodes[g]), int(s.num_nodes[p])
        f.N = -(-f.n // 4) * 4
        k, _ = self.where[id(s.groups[p])]
        if k not in self._children:
            table, first = element_children(self.pc())[k]
            self._children[k] = (table.cpu().numpy().astype(np.int64), first)
        table, first = self._children[k]
        a, b = s.groups[p]._output_ind_range
        rows = table[a - first:b - first]                        # [n, the most children]: node rows, 0 for none
        f.kids, f.straight = [], set()
        for c in self.children(p):
            lo, hi = s.groups[c]._output_ind_range
            mine = (rows >= lo) & (rows < hi)
            if not (mine.sum(axis = 1) == 1).all():
                return None
            at = (rows * mine).sum(axis = 1) - lo
            f.kids.append((c, at))
            if f.n == s.num_nodes[c] and (at == np.arange(f.n)).all():
                f.straight.add(c)
        if not ((rows > 0).sum(axis = 1) == len(f.kids)).all():
            return None
        if f.n > SMALL and not (len(f.kids) == 1 and s.kind[f.kids[0][0]] == INPUT):
            return None                                          # (a wide sum: over input nodes)
        f.terms, f.prior = (), False
        ext = getattr(ns, "parameterization", None)
        if ext is not None:
            form = ext.low_rank_terms(ns)
            if form is not None and len(form[0]) <= 2 and f.n % 4 == 0 and all(t.rank % 4 == 0 for t in form[0]) and \
                    sum(t.rank for t in form[0]) <= RANK:
                f.terms, f.prior = form
            else:
                f.terms = None
        return f

    def leaf(self, c):
        """`(variable, [nodes] each node's first parameter, the input layer)` of an input group of Categoricals, or None."""
        got = self._leaves.get(c, -1)
        if got == -1:
            ns, got = self.s.groups[c], None
            _, layer = self.where[id(ns)]
            if distributions.MODULES.get(layer.dist_signature) is categorical and layer.parameterization is None and \
                    layer.num_vars_per_node == 1 and not layer.post_fw_fns and layer.params.dtype == torch.float32:
                a = ns._output_ind_range[0] - layer._output_ind_range[0]
                got = (int(ns.scope.to_list()[0]), layer_facts(layer).s_pids[a:a + int(ns.num_nodes)], layer)
            self._leaves[c] = got
        return got

    def target(self, t) -> Optional[_Target]:
        """Variable `t`'s :class:`_Target`, or None: several input groups, or ones the read-out does not take."""
        got = self._targets.get(t, -1)
        if got == -1:
            got = self._targets[t] = self._target(t)
        return got

    def _target(self, t) -> Optional[_Target]:
        if not 0 <= t < self.s.num_vars:
            return None
        groups = self.s.input_groups([t])
        leaf = self.leaf(int(groups[0])) if groups.size == 1 else None
        if leaf is None:
            return None
        _, pids, layer = leaf
        cats, uniform = categorical._facts(layer)
        if not uniform or (pids.size > 1 and not (np.diff(pids) == cats).all()):
            return None
        f = _Target()
        f.g, f.layer, f.first, f.n, f.cats = int(groups[0]), layer, int(pids[0]), pids.size, cats
        return f

    def order(self, wanted: np.ndarray) -> Optional[list]:
        """The variables `wanted` marks in an order whose conditionals, each given those before, take few steps -- None where the
        kernels do not take one of them: down the tree of sums, branch by branch, a sum's own variables first and its branch of
        the most variables last. A branch done with is taken up once, the last one not at all."""
        key = wanted.tobytes()
        if key not in self._orders:
            if len(self._orders) >= PLANS_MOST:
                self._orders.clear()
            self._orders[key] = self._order(np.flatnonzero(wanted).tolist())
        return self._orders[key]

    def _order(self, wanted: list) -> Optional[list]:
        own, below, many, roots = {}, {}, {}, []                 # a sum group's variables; the sums below it; how many variables in all
        for t in wanted:
            target = self.target(t)
            if target is None:
                return None
            g = self.above(target.g)
            own.setdefault(g, []).append(t)
            while g is not None:
                if g in many:
                    many[g] += 1
                    g = self.above(g)
                    continue
                many[g], up = 1, self.above(g)
                (roots if up is None else below.setdefault(up, [])).append(g)
                g = up
        out, stack = own.get(None, []), sorted(roots, key = lambda g: -many[g])
        while stack:
            g = stack.pop()
            out += own.get(g, [])
            stack += sorted(below.get(g, []), key = lambda c: -many[c])
        return out

    def on_device(self, g, c) -> torch.Tensor:
        """What stands at the children of sum group `g` (`[N]`, zeros past the last): of an input group `c` each node's first
        parameter (int64), of a sum group its node (int32)."""
        got = self._on.get((g, c))
        if got is None:
            f = self._sums[g]
            at = next(at for k, at in f.kids if k == c)
            table = np.zeros([f.N], dtype = np.int64)
            table[:f.n] = self.leaf(c)[1][at] if self.s.kind[c] == INPUT else at
            got = torch.from_numpy(table if self.s.kind[c] == INPUT else table.astype(np.int32)).to(self.device)
            self._on[(g, c)] = got
        return got

    def nodes_on_device(self, g, c) -> torch.Tensor:
        """... the node of child group `c` at each of them, an input group's too (`[N]` int32)."""
        got = self._on.get((g, c, "nodes"))
        if got is None:
            f = self._sums[g]
            table = np.zeros([f.N], dtype = np.int32)
            table[:f.n] = next(at for k, at in f.kids if k == c)
            got = self._on[(g, c, "nodes")] = torch.from_numpy(table).to(self.device)
        return got


class _Run:
    """One chain of launches of a plan: the kernels' `path`, and what a call hands it and keeps of it, as groups -- `sums`: whose
    tensors it reads, in order (the wide sum above the target, the stale one, the steps'); `beside`: for every step the groups
    whose stored insides stand beside it (None: no such), `reads`: whether there is any; `start`: the one whose stored outsides it
    begins at (None: the root's); `ins`, `outs`: whose messages it stores; `above`, `stale`: the wide sums."""
    __slots__ = ("path", "sums", "beside", "reads", "start", "ins", "outs", "above", "stale")


class Paths:
    """The path kernels' side of a decoder session: which of its stored messages are the evidence's, the plans, the launches.
    The session (`Decoder`) keeps the evidence, the parameters given (`_Given`) and the rows selected, and tells this class
    of every call's changes, whichever way the call is answered."""

    @staticmethod
    def of(decoder) -> Optional["Paths"]:
        """The session's, or None where no call of it could be served: early stop off, several roots, per-sample inputs of the
        input layers, external parameters the layers would copy rather than read in place, no variable the read-out takes
        under sums the kernels take, sums whose shared parameters do not add up to 1 (a synchronization), no kernels."""
        pc = decoder.pc
        if not ENABLED or not decoder.early_stop or pc.num_root_nodes != 1 or not pc.params.is_cuda or \
                decoder._other_inputs() or not all(ns.parameterization.reads_in_place(ns) for ns in pc.external_params_nodes):
            return None
        shapes = _Shapes.of(pc, decoder._structure)
        some = any(shapes.target(t) is not None and shapes.above(shapes.target(t).g) is not None and
                   shapes.sum(shapes.above(shapes.target(t).g)) is not None for t in range(shapes.s.num_vars))
        if not some or _module() is None or not \
                normalization_error(pc._params_in_fp32(), pc.par_update_kwargs) <= NORMALIZED_WITHIN:
            return None
        return Paths(decoder, shapes)

    def __init__(self, decoder, shapes: _Shapes):
        self.decoder, self.shapes, self.s = decoder, shapes, shapes.s
        self.mod, self.device = _module(), shapes.device
        G = self.s.kind.size
        self.in_ok, self.out_ok, self.given = (np.zeros([G], dtype = np.uint8) for _ in range(3))
        self.empty = np.ones([G], dtype = bool)      # no variable of the group's is observed in any sample
        self.seen = np.zeros([self.s.num_vars], dtype = bool)        # ... the variables that are, in some
        self.params = {}                             # a group's tensors, and the `_Given` they came with
        self.at_in, self.at_out, self.at_z = {}, {}, {}              # when (`Decoder._time`) a group's values were made
        self.plans, self.kernel_sums, self.tables = {}, {}, {}
        self.none = torch.empty(0, dtype = torch.int64, device = self.device)
        self.no_cols = torch.empty(0, dtype = torch.int32, device = self.device)
        self.buffers, self.kept = None, []           # [rows, samples]: insides, outsides (log, up to a factor a sample), normalizers (log2)
        self.start(0)

    # ---------------------------------------------------------------------------------------------
    # What the session tells
    # ---------------------------------------------------------------------------------------------

    def start(self, batch_size: int) -> None:
        """As before the first call: nothing observed, nothing computed."""
        self.in_ok[:], self.out_ok[:], self.empty[:], self.seen = 0, 0, True, np.zeros([self.s.num_vars], dtype = bool)
        self.out_ok[self.s.root] = 1
        for made in (self.at_in, self.at_out, self.at_z):
            made.clear()
        self._room(batch_size)

    def _room(self, batch_size: int) -> None:
        """The buffers as wide as `batch_size` samples at least: grown, what they hold kept."""
        old = self.buffers
        if batch_size == 0 or (old is not None and old[0].size(1) >= batch_size):
            return
        wide = batch_size if old is None else max(batch_size, 2 * old[0].size(1))
        self.buffers = tuple(torch.zeros([max(self.shapes.num_rows, 1), wide], device = self.device) for _ in range(3))
        if old is not None:
            self.kept.append(old)                    # (a CUDA graph of earlier calls reads them where they are)
            for new, was in zip(self.buffers, old):
                new[:, :was.size(1)] = was

    def check_rows(self, rows: torch.Tensor, most: int) -> None:
        """Rows given on the device checked there, the host not waiting: each one of `most`, or an error at a later CUDA call
        (the layers' passes index by them, which checks as much)."""
        self.mod.check_rows(rows, most)

    def fits(self, ns, tensors, num_rows: int, batch_size: int) -> bool:
        """Whether the kernels read `tensors` as they are for the node group `ns`: its shapes -- a row a sample, `num_rows` where
        they are read by row, or one row for all --, fp32 on the circuit's device, laid out as they take them. False says
        nothing yet (a registered group's name, a sum they do not take): `_check_external_entries` does."""
        if isinstance(ns, str):
            return False
        g = self.decoder._group_of[id(ns)]
        f = self.shapes.sum(g)
        if f is None or f.terms is None:
            return False
        try:
            return self._kernel_sum(g, True).fits(tensors, num_rows, batch_size)
        except TypeError:                                        # (no tensors)
            return False

    def observe(self, changed: np.ndarray, seen: Optional[np.ndarray]) -> None:
        """The variables whose evidence changed in some sample since the last call; the ones observed in some now -- None: those
        before, and the changed ones may be."""
        s = self.s
        if changed.size > 0:
            _invalidate(changed, s.var_ptr, s.var_idx, s.scope, self.in_ok, self.out_ok, s.root)
        if seen is None:
            for v in changed.tolist():
                if not self.seen[v]:
                    self.seen[v] = True
                    self.empty[s.var_idx[s.var_ptr[v]:s.var_ptr[v + 1]]] = False
        elif (seen != self.seen).any():
            words = np.zeros([s.scope.shape[1]], dtype = np.uint64)
            for v in np.flatnonzero(seen):
                words[v >> 6] |= np.uint64(1) << np.uint64(v & 63)
            self.empty = ~((s.scope & words[None, :]) != 0).any(axis = 1)
            self.seen = seen.copy()

    def observe_params(self, entries: dict) -> None:
        """New external parameters: `{node group: (its tensors, the _Given they came with)}`."""
        s, index = self.s, self.decoder._group_of
        groups = np.array(sorted([index[id(ns)] for ns in entries]), dtype = np.int64)
        _invalidate_params(groups, s.par_ptr, s.par_idx, self.in_ok, self.out_ok, s.root)
        for ns, (tensors, entry) in entries.items():
            g = index[id(ns)]
            f = self.shapes.sum(g)
            # 1: taken by the kernels; 2: not, by this group's sum or as these tensors lie
            reads = f is not None and f.terms is not None and self._kernel_sum(g, True).reads(tensors)
            self.given[g] = 1 if reads else 2
            self.params[g] = (tensors, entry)
            self.at_z.pop(g, None)

    def times(self) -> set:
        """When what is stored was made (`Decoder._time`), of everything a later call may read."""
        return {at for ok, made in ((self.in_ok, self.at_in), (self.out_ok, self.at_out)) for g, at in made.items() if ok[g]} | \
            set(self.at_z.values())

    def forget_params(self) -> None:
        """No group has external parameters."""
        self.given[:] = 0
        self.params.clear()

    # ---------------------------------------------------------------------------------------------
    # Plans
    # ---------------------------------------------------------------------------------------------

    def _kernel_sum(self, g, external: bool):
        """Sum group `g` as the kernels hold it, with its low-rank terms or (no external parameters given) without: one for
        the tied copies of a sum."""
        got = self.kernel_sums.get((g, external))
        if got is not None:
            return got
        ns, f = self.s.groups[g], self.shapes.sum(g)
        src = ns.get_source_ns()
        key = (id(src), f.terms if external else None, f.prior and external)
        got = self.kernel_sums.get(key)
        if got is None:
            theta = self.tables.get(id(src))
            if theta is None:
                theta = torch.full([f.M, f.N], -float("inf"), device = self.device)
                theta[:, :f.n] = torch.log2(self.decoder.pc.get_node_params(src, as_matrix = True))
                self.tables[id(src)] = theta
            terms = [(t.rank, t.width(f.n), self.no_cols if t.child_columns is None else
                      t.columns_on(self.device, torch.int32)) for t in f.terms] if external else []
            got = self.kernel_sums[key] = self.mod.Sum(theta, f.n, terms, f.prior and external)
        self.kernel_sums[(g, external)] = got
        return got

    def _takes(self, g) -> bool:
        return self.given[g] != 2 and self.shapes.sum(g) is not None

    def _steps(self, t, beside: Optional[int] = None) -> Optional[list]:
        """The steps of variable `t`'s conditional in order -- `("up", g)`: the stale insides of `g`; `("down", g, c)`: the
        outsides of its products' child `c` --, or None where the kernels do not serve it; `beside`: how many factors may stand
        beside one (None: as the path kernels have it)."""
        s, shapes, target = self.s, self.shapes, self.shapes.target(t)
        most = self.mod.BESIDE if beside is None else beside
        if target is None or self.seen[t]:
            return None
        path, cur = [], target.g
        while True:                                              # from the target up to the nearest valid outsides
            g = shapes.above(cur)
            if g is None or not self._takes(g):
                return None
            f = shapes.sum(g)
            if cur not in f.straight or len(f.kids) > most + 1 or (f.n > SMALL and cur != target.g):
                return None
            path.append((g, cur))
            cur = g
            if self.out_ok[g]:                                   # (the root's always are)
                break
        steps, made = [], set()
        for g, cur in reversed(path):
            for c, _ in shapes.sum(g).kids:
                if c != cur and not self._insides(c, steps, made, most):
                    return None
            steps.append(("down", g, cur))
        return steps

    def _insides(self, c, steps, made, beside) -> bool:
        """The steps that make group `c`'s insides, and those of the groups below that are stale, children first, added to
        `steps` (`made`: the groups whose insides they make); False where the kernels do not take one of them, `beside` the most
        factors beside a step."""
        stack = [(c, False)]
        while stack:
            c, below = stack.pop()
            if below:
                steps.append(("up", c))
                continue
            if self.empty[c] or c in made:
                continue
            if self.s.kind[c] == INPUT:
                if self.shapes.leaf(c) is None:
                    return False
                continue
            if self.in_ok[c]:
                continue
            if not self._takes(c):
                return False
            f = self.shapes.sum(c)
            if len(f.kids) > beside:
                return False
            made.add(c)
            stack.append((c, True))
            stack.extend((k, False) for k, _ in f.kids)
        return True

    def _plan(self, t) -> Optional[list]:
        """Variable `t`'s conditional as the caches stand: its :class:`_Run`s, in order; None where it is not served."""
        key = (t, self.in_ok.tobytes(), self.out_ok.tobytes(), self.empty.tobytes(), self.given.tobytes())
        if key in self.plans:
            return self.plans[key]
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("A decoder session's call recorded in a CUDA graph has to have run before, as it is recorded: "
                               "the first call of its kind prepares tables, which a graph cannot hold.")
        steps = self._steps(t)
        plan = None if steps is None else self._pack(steps)
        if len(self.plans) >= PLANS_MOST:
            self.plans.clear()
        self.plans[key] = plan
        return plan

    def _pack(self, steps) -> list:
        """`steps` as few runs as hold them: a run's steps by the kernels' shared memory (`Path.holds`), at most one stale wide
        sum, the wide sum above the target in the last."""
        wide = lambda g: self.shapes.sum(g).n > SMALL
        runs, now, rank, stale = [], [], 0, False
        for step in steps:
            g, up = step[1], step[0] == "up"
            if wide(g) and not up:                               # (above the target: no step of PATH's)
                now.append(step)
                continue
            r = self._kernel_sum(g, bool(self.given[g])).rank
            small = sum(not wide(x[1]) for x in now)
            if (stale if wide(g) else small + 1 > self.mod.Path.holds(max(rank, r))):
                runs.append(now)
                now, rank, stale = [], 0, False
            now.append(step)
            if wide(g):
                stale = True
            else:
                rank = max(rank, r)
        runs.append(now)
        return [self._run_of(run, k == len(runs) - 1) for k, run in enumerate(runs)]

    def _run_of(self, steps, last: bool) -> _Run:
        shapes, s, mod = self.shapes, self.s, self.mod
        row, empty_i = shapes.row, self.no_cols
        wide = lambda g: shapes.sum(g).n > SMALL
        of = lambda g: self._kernel_sum(g, bool(self.given[g]))
        r = _Run()
        path = r.path = mod.Path()
        r.above = next((x[1] for x in steps if x[0] == "down" and wide(x[1])), None)
        r.stale = next((x[1] for x in steps if x[0] == "up" and wide(x[1])), None)
        small = [x for x in steps if not wide(x[1])]
        r.sums = ([] if r.above is None else [r.above]) + ([] if r.stale is None else [r.stale]) + [x[1] for x in small]
        r.ins = [x[1] for x in steps if x[0] == "up"]
        r.outs = [x[2] for x in small if x[0] == "down" and s.kind[x[2]] == SUM]
        r.beside, r.start = [], None
        down = next((x[1] for x in steps if x[0] == "down"), None)
        if down is not None and down != s.root:
            path.begin(row[down], shapes.sum(down).M)
            r.start = down
        if r.above is not None:
            path.above(of(r.above), row[r.above])
        here = {}
        if r.stale is not None:
            (c, _), = shapes.sum(r.stale).kids
            var, _, layer = shapes.leaf(c)
            path.stale(of(r.stale), shapes.on_device(r.stale, c), layer.params, var, row[r.stale])
            here[r.stale] = -1
        for k, step in enumerate(small):
            up, g = step[0] == "up", step[1]
            path.step(of(g), up, row[g] if up else (row[step[2]] if s.kind[step[2]] == SUM else -1))
            stored = []
            for c, _ in shapes.sum(g).kids:
                if self.empty[c] or (not up and c == step[2]):
                    continue
                at = shapes.on_device(g, c)
                if s.kind[c] == INPUT:
                    var, _, layer = shapes.leaf(c)
                    path.beside(mod.SEEN, at, 0, layer.params, var, 0)
                    stored.append(None)
                elif c in here:
                    path.beside(mod.HERE, at, 0, empty_i, 0, here[c])
                    stored.append(None)
                else:
                    path.beside(mod.STORED, at, row[c], empty_i, 0, 0)
                    stored.append(c)
            r.beside.append(stored + [None] * (mod.BESIDE - len(stored)))
            if up:
                here[g] = k
        r.reads = any(c is not None for stored in r.beside for c in stored)
        if last and r.above is None:
            path.end()
        return r

    # ---------------------------------------------------------------------------------------------
    # Calls
    # ---------------------------------------------------------------------------------------------

    def _table(self, target: _Target) -> Optional[torch.Tensor]:
        """The target's Categoricals `[nodes, categories]`, or None where node `j` is certain of category `j`: the conditional
        over the nodes is then the one over the categories."""
        key = ("table", id(target.layer), target.first, target.n)
        if key not in self.tables:
            table = target.layer.params.detach()[target.first:target.first + target.n * target.cats].view(target.n, target.cats)
            certain = target.n == target.cats and bool((table == torch.eye(target.n, device = self.device)).all())
            self.tables[key] = None if certain else table
        return self.tables[key]

    def conditional(self, t: int, x: torch.Tensor, miss: torch.Tensor, rng: Optional[int] = None):
        """Variable `t`'s conditional `[B, categories]`, each sample's given its evidence -- and, with `rng`, a draw of it `[B]`
        --, or None where the kernels do not serve it (the caches then as they were)."""
        target = self.shapes.target(t)
        plan = self._plan(t)
        if plan is None:
            return None
        table = self._table(target)
        dec, now, none = self.decoder, self.decoder._time, self.none
        if not x.is_contiguous():
            x = x.contiguous()
        if miss.dim() == 2 and miss.stride(1) != 1 and miss.size(1) > 1:
            miss = miss.contiguous()
        draw = -1 if rng is None or table is not None else rng
        since = lambda at: none if at == now else dec._rows_since(at)
        nm, no, nz = self.buffers
        for r in plan:
            tensors, maps, any_map = [], [], False
            for g in r.sums:
                given = self.params.get(g)
                if given is None:
                    maps += (none, none)
                    continue
                given[1].refuse_written()
                tensors += given[0]
                by_row, own = dec._rows_of(given[1])
                any_map = any_map or by_row is not None or own is not None
                maps += (none if by_row is None else by_row, none if own is None else own)
            if not any_map:
                maps = []
            beside = [none if c is None else since(self.at_in[c]) for stored in r.beside for c in stored] if r.reads else []
            kept = r.stale is not None and r.stale in self.at_z
            out = r.path.run(tensors, maps, none if r.start is None else since(self.at_out[r.start]), beside,
                             x, miss, nm, no, nz, kept, since(self.at_z[r.stale]) if kept else none, x.size(0), draw)
            for g in r.ins:
                self.in_ok[g] = 1
                self.at_in[g] = now
            for g in r.outs:
                self.out_ok[g] = 1
                self.at_out[g] = now
            if r.stale is not None and not kept:
                self.at_z[r.stale] = now
            if r.above is not None:
                self.at_z[r.above] = now
        probs = out[0]
        if table is not None:
            probs = torch.matmul(probs, table)
            probs = probs / (probs.sum(dim = 1, keepdim = True) + 1e-12)
        if rng is None:
            return probs
        if table is None:
            return probs, out[1].view(torch.int32)[0::2]         # (the low words: the nodes drawn)
        return probs, (probs / torch.empty_like(probs).exponential_()).argmax(dim = 1)

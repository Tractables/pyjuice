"""
Low-rank sums (:class:`pyjuice.parameterizations.LowRank`) under a constraint.

A low-rank sum weighs child ``j`` of node ``i`` in sample ``b`` by ``theta[i, j] exp(S_b[i, j]) / Z_b[i]``, the log-scale
``S_b`` made of the call's tensors (the factors' products, the children's prior). The backend computes no such sum itself:
a PC that has them is TRANSLATED when a constraint is compiled against it (:class:`Translation`) into a circuit of node
groups the backend serves, over the same variables and of the same value for every input:

* a low-rank sum becomes a gated one (:mod:`.block_scale`) with a gate of its own for every (node, child): its log gates
  are ``S_b``;
* but one over ONE variable's Categorical input nodes ``p_j`` whose values are SLOTS (:func:`slot_nodes`; below) is itself
  a distribution over these in every sample, ``q_b[i, v] = sum_j theta_b[i, j] p_j(v)``, and becomes input nodes that read
  it (:class:`~pyjuice.constraints.distributions.sample_categorical.SampleCategorical`). As a sum it would hold a column
  for every pair of automaton states its variable's token can join, for every one of its children besides;
* every other node group is copied, tied where it was.

The backend runs on the translated circuit; a PC without low-rank sums never comes here. The user's circuit keeps the
parameters: they are copied over by the first query that needs them, and kept inside a :func:`pyjuice.fast_inference`
scope (:meth:`Translation.refresh`). A decoder's ``sum_external_params`` name the user's node groups (or registered groups
of them) and hold what ``pc(x, ...)`` takes, from the call that gives them on; a node group given nothing has its own parameters.

**Candidates.** Where a variable's low-rank sums range over slots -- ``K`` input nodes certain of a value each --, the
token a slot stands for may be the sample's own: ``soft_evidence_cat_ids`` (int [batch or 1, variables, K], as a
``SoftEvidenceCategorical`` layer takes it: the ``i``-th of the variables read so in ascending order) lists them, distinct,
-1 for a slot that stands for no token. The constraint then reads tokens, whatever ``K`` is, and so do a query's ``data``,
``candidates`` and results; without it the slots are the tokens.
"""

from __future__ import annotations

import weakref
from collections import defaultdict
from copy import deepcopy
from typing import Dict, List, Optional

import torch

import pyjuice as juice
from pyjuice.nodes.distributions import Categorical
from pyjuice.nodes.input_nodes import InputNodes
from pyjuice.nodes.parameterized_sum_nodes import ParameterizedSumNodes
from pyjuice.parameterizations import BlockScale, LowRank
from pyjuice.utils.fast_inference import is_active, register_layer

from . import block_scale
from ....distributions.sample_categorical import SampleCategorical


#: the entries of log-scales made at once from a mixture's factors (``form = "sum_exp"``: every rank's kept apart)
MIXTURE_CHUNK = 1 << 26


def refusal(ns) -> Optional[str]:
    """Why a low-rank node group cannot be served under a constraint, or None."""
    if ns.parameterization.top_k is not None:
        return "sum nodes with LowRank external parameters over candidates (`top_k`)"
    return None


def _room_for_one(kept: dict, most: int = 16):
    """Of what follows from which node groups a session gives tensors to, only so many are kept."""
    if len(kept) >= most:
        kept.clear()


def is_low_rank(ns) -> bool:
    return ns.is_sum() and type(getattr(ns, "parameterization", None)) is LowRank


def _reads_values(ns) -> bool:
    """Whether a sum over one variable has Categorical input nodes, of one number of values, for children (each behind
    a product of its own; an edge block listed twice, whose weights add up, stays a sum)."""
    if len(ns.scope) != 1 or torch.unique(ns.edge_ids, dim = 1).size(1) != ns.edge_ids.size(1):
        return False
    leaves = [cs.chs[0] for cs in ns.chs if len(cs.chs) == 1]
    return len(leaves) == len(ns.chs) and all(leaf.is_input() and type(leaf.dist) is Categorical and
                                              getattr(leaf, "parameterization", None) is None for leaf in leaves) and \
        len({leaf.dist.num_cats for leaf in leaves}) == 1


def slot_nodes(structure) -> Dict:
    """The input node groups that only low-rank sums over one variable read (``ns -> number of values``): their values may
    be slots for a sample's candidates, so a constraint may range over another vocabulary. Not those with as many values as
    another input of the circuit has, which nothing makes slots: theirs are tokens too (an HMM's last variable, below its
    last transition) -- a table of their own in every sample would be as wide as the vocabulary."""
    kept = structure.__dict__.get("_slot_nodes")
    if kept is None:
        readers = defaultdict(list)
        for info in structure.nodes:
            for cs in info.ns.chs:
                readers[cs].append(info.ns)
        kept = {}
        for info in structure.nodes:
            if info.kind != "input" or type(info.ns.dist) is not Categorical:
                continue
            tops = [top for prod in readers[info.ns] for top in readers[prod]]
            if tops and all(is_low_rank(top) and _reads_values(top) for top in tops):
                kept[info.ns] = info.ns.dist.num_cats
        tokens = {getattr(info.ns.dist, "num_cats", None) for info in structure.nodes if info.kind == "input" and info.ns not in kept}
        kept = {ns: K for ns, K in kept.items() if K not in tokens}
        structure.__dict__["_slot_nodes"] = kept
    return kept


def translate(pc, structure) -> Optional["Translation"]:
    """The :class:`Translation` of a PC on its device, or None for one without low-rank sums: one for all of the PC's constraints
    (``structure``: :func:`~pyjuice.constraints.structure.analyze_structure`'s, which keeps it)."""
    return structure.kept("translation", pc.params.device, lambda: Translation(pc, structure) if any(is_low_rank(info.ns) for info in structure.nodes) else None)


class Translation:
    """
    A PC with low-rank sums as the backend runs it (see the module docstring), whatever the constraint.

    :ivar source: the user's circuit (which keeps the translation: held weakly here), and ``num_vars`` its variables
    :ivar pc: the translated one
    :ivar of: the user's node group -> its translated one (the ones the translation drops left out)
    :ivar gated: the low-rank sums that became gated ones (the user's node groups)
    :ivar tables: those that became input nodes, by the order of their nodes in :attr:`table_layer`
    :ivar table_layer: the translated circuit's input layer that holds them (None without)
    :ivar table_variables: the variables they are over, ascending
    :ivar num_values: the number of values they range over (their input nodes')
    """

    def __init__(self, pc, structure):
        self._source, self.num_vars = weakref.ref(pc), structure.num_vars
        self.of, sources, slots = {}, {}, slot_nodes(structure)
        by_slots = lambda ns: is_low_rank(ns) and _reads_values(ns) and all(cs.chs[0] in slots for cs in ns.chs)
        needed, stack = set(), [pc.root_ns]
        while stack:                                                # what the translated circuit is made of: everything
            ns = stack.pop()                                        # but what lies under a sum that becomes input nodes
            if ns in needed:
                continue
            needed.add(ns)
            if not by_slots(ns):
                stack.extend(ns.chs)
        order = [info.ns for info in structure.nodes if info.ns in needed]
        tables = [ns for ns in order if by_slots(ns)]
        values, read = {ns.chs[0].chs[0].dist.num_cats for ns in tables}, set(tables)
        if len(values) > 1:
            raise NotImplementedError(f"Low-rank sums over one variable that range over different numbers of values "
                                      f"({sorted(values)}) are not supported under a constraint.")
        self.num_values = values.pop() if values else 0
        for ns in order:
            self.of[ns] = self._node(ns, sources, ns in read)
        self.pc = juice.compile(self.of[pc.root_ns], verbose = False).to(pc.params.device)
        self.gated = [ns for ns in order if is_low_rank(ns) and ns not in read]
        self.table_layer = next((layer for layer in self.pc.input_layer_group
                                 if type(layer.dist) is SampleCategorical), None)
        self.tables = sorted(tables, key = lambda ns: self.of[ns]._output_ind_range[0])
        self.table_variables = sorted({ns.scope.to_list()[0] for ns in tables})
        self._low = {*self.gated, *tables}
        self._copies = self._parameter_copies(sources)
        self._theta = {}                                            # where sums' weights are (`_theta_index`)
        self._children, self.place = None, {}                       # ... and their children's values (`_child_rows`)
        self._fresh = False                                         # the parameters copied, and kept by an open scope
        self._log_theta, self._child_values = {}, None              # (kept with them)
        self._shapes, self._alike, self._runs = None, {}, {}        # what sessions share (`_as_given`, `_scales`, `Gates.gates`)

    @property
    def source(self):
        return self._source()

    # ---------------------------------------------------------------------------------------------
    # The circuit
    # ---------------------------------------------------------------------------------------------

    def _node(self, ns, sources: dict, table: bool):
        """The translated node group of ``ns`` (its children's made already). ``sources``: the owner of a set of
        parameters -> the translated node group that holds them (the first met of those tied); ``table``: whether it is one
        of :attr:`tables`."""
        chs = [self.of[cs] for cs in ns.chs if cs in self.of]
        if ns.is_prod():
            return ns.rebuild(ns.num_node_blocks, chs, ns.edge_ids.clone(), block_size = ns.block_size)
        if table:
            return InputNodes(ns.num_node_blocks, scope = ns.scope.to_list(), block_size = ns.block_size,
                              dist = SampleCategorical(self.num_values))
        if ns.is_input():
            new = ns.rebuild(ns.num_node_blocks, scope = ns.scope.to_list(), dist = deepcopy(ns.dist),
                             block_size = ns.block_size)
        elif is_low_rank(ns):
            new = ParameterizedSumNodes(ns.num_node_blocks, chs, ns.edge_ids.clone(), block_size = ns.block_size,
                                        parameterization = BlockScale(block_size = 1, ch_block_size = 1,
                                                                      tie_external = ns.parameterization.tie_external))
        else:
            new = ns.rebuild(ns.num_node_blocks, chs, ns.edge_ids.clone(), block_size = ns.block_size)
        owner = ns.get_source_ns()
        if owner in sources:
            new.set_source_ns(sources[owner])
        else:
            sources[owner] = new
        return new

    def _parameter_copies(self, sources: dict) -> List[tuple]:
        """``[(the user's parameters: a function giving the tensor, first, the translated tensor, first, length)]``,
        neighbours joined: every parameter range the translated circuit has, from where the user's circuit keeps it."""
        found = []
        for owner, new in sources.items():
            if owner.is_input():
                (src, a), (dst, c) = _input_params(self.source, owner), _input_params(self.pc, new)
                size = owner._param_range[1] - owner._param_range[0]
                assert new._param_range[1] - new._param_range[0] == size
            else:
                (a, b), (c, d) = owner._param_range, new._param_range
                src, dst, size = None, None, b - a
                assert d - c == size and torch.equal(owner._param_ids - a, new._param_ids - c), "another order of blocks"
            found.append((src, int(a), dst, int(c), int(size)))
        found.sort(key = lambda r: (id(r[0]), r[1]))
        joined = []
        for src, a, dst, c, size in found:
            if joined:
                last = joined[-1]
                if last[0] is src and last[2] is dst and last[1] + last[4] == a and last[3] + last[4] == c:
                    joined[-1] = (src, last[1], dst, last[3], last[4] + size)
                    continue
            joined.append((src, a, dst, c, size))
        return joined

    # ---------------------------------------------------------------------------------------------
    # The parameters
    # ---------------------------------------------------------------------------------------------

    def refresh(self):
        """The user's parameters as they are now into the translated circuit -- inside a
        :func:`pyjuice.fast_inference` scope, which fixes them, once."""
        if self._fresh:
            return
        with torch.no_grad():
            for src, a, dst, c, size in self._copies:
                (self.pc.params if dst is None else dst.params)[c:c + size] = \
                    (self.source.params if src is None else src.params)[a:a + size].to(torch.float32)
        self._log_theta, self._child_values = {}, None
        if is_active():
            self._fresh = True
            register_layer(self)

    def _release_fast_inference_params(self, poison: bool = False):
        self._fresh, self._log_theta, self._child_values = False, {}, None

    def log_theta(self, members: tuple) -> torch.Tensor:
        """``log theta`` of low-rank sums of one shape, [members, nodes, children] (or [1, nodes, children]: one table for
        all), as the user's circuit has them now."""
        self.refresh()
        kept = self._log_theta.get(members)
        if kept is None:
            if members not in self._theta:
                self._theta[members] = self._theta_index(members)
            index, group = self._theta[members]
            params = torch.nn.functional.pad(self.source.params.detach().float(), (0, 1))     # (the last: no edge)
            kept = torch.log(params[index].sum(0))
            self._log_theta[members] = kept = kept if group is None else kept[group]
        return kept

    def _theta_index(self, members: tuple) -> tuple:
        """``(index, group)``: the places in the user's parameters of every distinct table of weights (int64 [times,
        distinct, nodes, children], a weight the sum of its ``times`` places: as often as an edge block is listed; one past
        the last where there is no edge), and every member's table (None: there is one)."""
        owners, group, index = {}, [], []
        dev = self.source.params.device
        for ns in members:
            owner = ns.get_source_ns()
            if owner not in owners:
                owners[owner] = len(index)
                bs, cbs, ncb = owner.block_size, owner.ch_block_size, sum(cs.num_node_blocks for cs in owner.chs)
                nb, cb = owner.edge_ids[0].cpu(), owner.edge_ids[1].cpu()
                pair, seen = (nb * ncb + cb).tolist(), {}
                nth = torch.tensor([seen.setdefault(p, []).append(0) or len(seen[p]) - 1 for p in pair])
                at = torch.full([int(nth.max()) + 1, owner.num_node_blocks, ncb, bs, cbs], self.source.params.numel(), dtype = torch.long)
                first = owner._param_ids.cpu().long()                        # (a block: [children, nodes])
                block = torch.arange(cbs)[None, :] * bs + torch.arange(bs)[:, None]
                at[nth, nb, cb] = first[:, None, None] + block[None]
                index.append(at.permute(0, 1, 3, 2, 4).reshape(-1, owner.num_nodes, ncb * cbs))
            group.append(owners[owner])
        times = max(at.size(0) for at in index)
        index = [torch.cat([at, at.new_full((times - at.size(0), *at.shape[1:]), self.source.params.numel())]) for at in index]
        return torch.stack(index, 1).to(dev), None if len(index) == 1 else torch.tensor(group, device = dev)

    def child_values(self) -> list:
        """What the tables' children are, as the user's circuit has their parameters now: per distinct list of children
        (:attr:`place`: every table's), ``(slot, None)`` where every child is certain of a value, one child a value --
        ``slot`` int64 [K] the child of every value (None: child ``j`` is value ``j``'s) --, else ``(None, probs)``, their
        probabilities (float64 [children, K])."""
        self.refresh()
        if self._child_values is None:
            if self._children is None:
                self._children = self._child_rows()
            rows, layers = self._children
            table = torch.cat([layer.params.detach().float().view(-1, self.num_values) for layer in layers])
            probs, flags = [table[r] for r in rows], []
            for p in probs:
                one = p == 1.0
                if p.size(0) != self.num_values:
                    flags += [one.new_zeros(())] * 2
                    continue
                flags.append(((one.sum(0) == 1) & ((p > 0).sum(0) == 1)).all())            # (every value one child's alone)
                flags.append(torch.diagonal(one).all())
            flags = torch.stack(flags).view(-1, 2).tolist()                                 # (one wait for the device)
            self._child_values = [(None if same else (p == 1.0).to(torch.int8).argmax(0), None) if certain else (None, p.double())
                                  for p, (certain, same) in zip(probs, flags)]
        return self._child_values

    def _child_rows(self) -> tuple:
        """``(rows, layers)``: every distinct list of children's rows (int64 [children]) among the parameter tables of the
        user's input ``layers`` one after the other; :attr:`place` set."""
        layers, first = [], []
        for layer in self.source.input_layer_group:
            if type(layer.dist) is Categorical and layer.dist.num_cats == self.num_values:
                first.append(sum(l.params.numel() // self.num_values for l in layers))
                layers.append(layer)
        distinct, self.place = {}, {}
        for ns in self.tables:
            of = []
            for prod in ns.chs:
                leaf = prod.chs[0]
                k = next(k for k, layer in enumerate(layers) if leaf in layer.nodes)
                a = leaf._output_ind_range[0] - layers[k]._output_ind_range[0]
                mine = first[k] + layers[k].s_pids[a:a + leaf.num_nodes].cpu().long() // self.num_values
                e, bs = prod.edge_ids[:, 0].cpu().long(), prod.block_size
                node = (e[:, None] * leaf.block_size + torch.arange(bs)).reshape(-1) if prod.is_block_sparse() else e
                of.append(mine[node])
            self.place[ns] = distinct.setdefault(tuple(torch.cat(of).tolist()), len(distinct))
        dev = self.source.params.device
        return [torch.tensor(rows, device = dev) for rows in distinct], layers

    # ---------------------------------------------------------------------------------------------
    # A session's inputs
    # ---------------------------------------------------------------------------------------------

    def session_inputs(self, inputs: dict, vocab_size: int) -> dict:
        """A decoder's inputs (keyword -> value) as the translated circuit takes them: the gates of its gated sums, and the
        ``sample_tables`` of its :class:`SampleCategorical` nodes (:class:`TokenTables`)."""
        inputs, given, batch = dict(inputs), {}, 1
        if inputs.get("sum_external_params") is not None:
            given, batch = self._given(inputs.pop("sum_external_params"))
        plain = {self.of[ns]: t for ns, t in given.items() if ns not in self._low}
        scales = self._scales([ns for ns in self.gated if ns in given], given, batch)
        if scales:
            inputs["sum_external_params"] = Gates(self, plain, scales, batch)
        elif plain:
            inputs["sum_external_params"] = plain
        if self.tables:
            ids = inputs.pop("soft_evidence_cat_ids", None)
            scales = self._scales([ns for ns in self.tables if ns in given], given, batch)
            inputs["sample_tables"] = TokenTables(self, scales, batch if scales else 1, self._checked_ids(ids, vocab_size))
        return inputs

    def _as_given(self, value) -> Optional[tuple]:
        """:meth:`_given` of tensors that are all as they are to be already, for node groups that share none with another --
        most sessions': a look at each --, or None."""
        if self._shapes is None:
            nodes = list(self.source.external_params_nodes)
            alone = all(ns.parameterization.storage_owner(ns) is ns for ns in nodes)
            self._shapes = {ns: [tuple(shape[1:]) for shape in ns.parameterization.tensor_shapes(ns, 1)] for ns in nodes} if alone else {}
        given, batch, dev = {}, None, self.source.params.device
        for ns, tensors in value.items():
            shapes = self._shapes.get(ns)
            tensors = (tensors,) if type(tensors) is torch.Tensor else tensors
            if shapes is None or type(tensors) not in (tuple, list) or len(tensors) != len(shapes):
                return None
            for t, shape in zip(tensors, shapes):
                if type(t) is not torch.Tensor or t.dtype is not torch.float32 or t.device != dev:
                    return None
                size = tuple(t.shape)
                batch = size[0] if batch is None and size else batch
                if size != (batch, *shape):
                    return None
            given[ns] = tuple(tensors)
        return given, batch

    def _given(self, value) -> tuple:
        """``({the user's node group: its tensors}, their batch)`` of a session's ``sum_external_params``, checked: every
        tensor of the shape its parameterization declares, its batch the session's or 1."""
        if type(value) is dict and value and (given := self._as_given(value)) is not None:
            return given
        if not isinstance(value, dict) or len(value) == 0:
            raise ValueError(f"`sum_external_params` must be a non-empty dict of node groups (or registered groups of them) "
                             f"to their external tensors, got {type(value).__name__}.")
        tensors = lambda v: (v,) if torch.is_tensor(v) else tuple(v) if isinstance(v, (tuple, list)) else ()
        sizes = {int(t.size(0)) for v in value.values() for t in tensors(v) if torch.is_tensor(t) and t.dim() > 0}
        batch = max(sizes, default = 1)
        if not sizes <= {1, batch}:
            raise ValueError(f"The external tensors have different batch sizes: {sorted(sizes)}.")
        full = {k: tuple(t.expand(batch, *t.shape[1:]) if torch.is_tensor(t) and t.dim() > 0 and t.size(0) == 1 else t
                         for t in tensors(v)) for k, v in value.items()}
        from pyjuice.layer.parameterized_sum_layer import validate_external_tensors
        try:
            for key in full:
                if not isinstance(key, str) and key not in self.source.external_params_nodes:
                    raise AssertionError(f"`sum_external_params` names a node group with no external parameters in this "
                                         f"PC: {key}.")
            given = self.source._expand_external_params_groups(full, batch)
            given = {ns: validate_external_tensors(ns, ns.parameterization, t, batch, self.source.params.device,
                                                   require_contiguous = False) for ns, t in given.items()}
        except AssertionError as e:
            raise ValueError(str(e)) from None
        owners = {ns.parameterization.storage_owner(ns): t for ns, t in given.items()}     # (copies that share theirs)
        for ns in [*self.gated, *self.tables]:
            t = owners.get(ns.parameterization.storage_owner(ns))
            if t is not None:
                given[ns] = t
        return given, batch

    def _scales(self, nodes: list, given: dict, batch: int) -> list:
        """``[(node groups of one shape and form, their log-scales [members, batch, nodes, children])]``."""
        key = tuple(nodes)
        if key not in self._alike:
            alike = defaultdict(list)
            for ns in nodes:
                alike[(ns.parameterization.get_signature(), ns.num_nodes, ns.num_ch_nodes)].append(ns)
            _room_for_one(self._alike)
            self._alike[key] = [tuple(members) for members in alike.values()]
        return [(members, log_scale(members[0], [given[ns] for ns in members], batch)) for members in self._alike[key]]

    def _checked_ids(self, ids, vocab_size: int) -> Optional[torch.Tensor]:
        """The slots' tokens, int32 [batch or 1, table variables, slots] (None: the slots themselves)."""
        shape = f"[batch, {len(self.table_variables)}, {self.num_values}]"
        if ids is None:
            if vocab_size != self.num_values:
                raise ValueError(f"The constraint reads {vocab_size} tokens and the PC's low-rank sums range over "
                                 f"{self.num_values} slots: `soft_evidence_cat_ids` {shape} must say which tokens they are.")
            return None
        if not torch.is_tensor(ids) or ids.dim() != 3 or ids.is_floating_point() or ids.dtype == torch.bool or \
                tuple(ids.shape[1:]) != (len(self.table_variables), self.num_values) or ids.size(0) == 0:
            raise ValueError(f"`soft_evidence_cat_ids` must be an integer tensor {shape}: the token of every slot of the "
                             f"PC's low-rank sums over one variable, got "
                             f"{type(ids).__name__ if not torch.is_tensor(ids) else f'{ids.dtype} {list(ids.shape)}'}.")
        if ids.device != self.source.params.device:
            raise ValueError(f"`soft_evidence_cat_ids` is on {ids.device}, the circuit on {self.source.params.device}.")
        s = torch.sort(ids, dim = 2).values
        if bool((((s[..., 1:] == s[..., :-1]) & (s[..., 1:] >= 0)).any(dim = 2) | (s[..., -1] >= vocab_size)).any()):
            raise ValueError(f"`soft_evidence_cat_ids` must list distinct tokens below {vocab_size} for every sample and "
                             f"variable (-1 for a slot that stands for none).")
        return ids.to(torch.int32)


class Gates:
    """
    A session's low-rank scales as the gates of the translated circuit's sums, one per (node, child).

    :ivar nodes: the translated node groups whose gates they are
    """

    def __init__(self, translation: Translation, plain: dict, scales: list, batch: int):
        self.translation, self.plain, self.scales, self.batch = translation, plain, scales, batch
        self.nodes = {translation.of[ns] for members, _ in scales for ns in members}

    def gates(self, layout) -> block_scale.SessionGates:
        """With the other gated sums' (``layout``: the translated circuit's :class:`~.block_scale.Cells`)."""
        of, pc, known = self.translation.of, self.translation.pc, self.translation._runs
        owners, runs = {}, []
        if self.plain:
            given = block_scale.checked_gates(pc, self.plain, self.batch)
            owners.update((ns.parameterization.storage_owner(ns), t) for ns, t in given.items())
        for members, scale in self.scales:
            if members not in known:                                             # (whose, and which of them lie together: the first cell, the members)
                size, k, first, together = scale[0, 0].numel(), 0, {}, []
                for m, ns in enumerate(members):                                 # (copies that share theirs: once)
                    first.setdefault(of[ns].parameterization.storage_owner(of[ns]), m)
                base, own = [layout.base[owner] for owner in first], list(first.values())
                while k < len(base):                                             # neighbours together: one copy
                    e = k + 1
                    while e < len(base) and base[e] == base[k] + (e - k) * size and own[e] == own[k] + e - k:
                        e += 1
                    together.append((base[k], own[k], own[k] + e - k))
                    k = e
                _room_for_one(known)
                known[members] = dict.fromkeys(first), together
            whose, together = known[members]
            owners.update(whose)
            runs += [(cell, scale[a:b].transpose(0, 1).reshape(self.batch, -1)) for cell, a, b in together]
        gates = block_scale.session_gates(pc, layout, owners, self.batch, runs)
        gates.low_rank = self
        return gates

    def log_normalizers(self, out: torch.Tensor):
        """``log Z_b[i] = log sum_j theta[i, j] exp(S_b[i, j])`` of the nodes, into their columns of ``out`` [batch,
        nodes of the translated circuit] (a node of no weight: 0)."""
        tr = self.translation
        for members, scale in self.scales:
            z = torch.logsumexp(scale + tr.log_theta(members)[:, None], dim = 3)            # [members, batch, nodes]
            z = torch.where(z > float("-inf"), z, 0.0)
            at = [tr.of[ns]._output_ind_range[0] for ns in members]
            M = z.size(2)
            if at == [at[0] + k * (at[1] - at[0]) for k in range(len(at))] if len(at) > 1 else True:
                step = at[1] - at[0] if len(at) > 1 else M
                if step >= M:                                                                # (evenly apart: one copy)
                    out[:, at[0]:].as_strided((out.size(0), len(at), M), (out.stride(0), step, 1)).copy_(z.transpose(0, 1))
                    continue
            for m, a in enumerate(at):
                out[:, a:a + M] = z[m]


class TokenTables:
    """
    What the :class:`SampleCategorical` nodes of a translated circuit read in a session: every node's distribution over
    its ``K`` slots in every sample, and the slots' tokens.

    :ivar scales: ``[(tables, their log-scales [tables, batch, nodes, children])]`` of the ones given external tensors
    :ivar batch: the tables' batch size (1: every sample's)
    :ivar ids: None (the slots are the tokens), or int32 [batch or 1, table variables, K], -1 for a slot of no token
    """

    def __init__(self, translation: Translation, scales: list, batch: int, ids: Optional[torch.Tensor]):
        self.translation, self.scales, self.batch, self.ids = translation, scales, batch, ids

    def log_probs(self) -> torch.Tensor:
        """``log q_b[i, k]`` of every node ``i`` of the layer (in its order) and slot ``k``, fp32 [batch, nodes, K], from
        the parameters as they are now: normalized where a node has tensors, else whatever its parameters add up to, as
        everywhere in a circuit."""
        tr, parts = self.translation, []                                     # [(tables, log q [tables, batch, nodes, K])]
        given = {ns for members, _ in self.scales for ns in members}
        rest = defaultdict(list)
        for ns in tr.tables:
            if ns not in given:
                rest[(ns.num_nodes, ns.num_ch_nodes)].append(ns)
        for members, scale in [*self.scales, *((tuple(ns), None) for ns in rest.values())]:
            logw = tr.log_theta(members)[:, None]                            # [tables, 1, nodes, children]
            logw = logw if scale is None else torch.log_softmax(logw + scale, dim = 3)
            logw = torch.where(logw == logw, logw, float("-inf"))            # (a node with no child left: no token)
            children = tr.child_values()
            of = [children[tr.place[ns]] for ns in members]
            logw = logw.expand(len(members), self.batch, -1, -1)
            parts.append((members, _over_values(logw, of[0]) if all(c is of[0] for c in of) else
                          torch.stack([_over_values(logw[t], c) for t, c in enumerate(of)])))
        if len(parts) == 1 and list(parts[0][0]) == tr.tables:
            return parts[0][1].transpose(0, 1).reshape(self.batch, -1, tr.num_values)
        of = {ns: logq[k] for members, logq in parts for k, ns in enumerate(members)}
        return torch.cat([of[ns] for ns in tr.tables], dim = 1)


def _over_values(logw: torch.Tensor, children: tuple) -> torch.Tensor:
    """``log sum_j exp(logw[.., j]) p_j(v)`` for every value ``v`` (``children``: one of :meth:`Translation.child_values`):
    the weights themselves where child ``j`` is certain of value ``j``, re-ordered where they are certain of others, else
    summed in log."""
    slot, probs = children
    if probs is None:
        return logw if slot is None else logw.index_select(logw.dim() - 1, slot)
    top = logw.amax(dim = -1, keepdim = True)
    top = torch.where(top > float("-inf"), top, 0.0)
    return (torch.log(torch.matmul(torch.exp((logw - top).double()), probs)) + top).float()       # (weights 700 nats apart)


def log_scale(ns, tensors: list, batch: int) -> torch.Tensor:
    """The log-scale of node groups like ``ns`` from their external tensors (a tuple each): fp32 [groups, batch, nodes,
    children]."""
    par = ns.parameterization
    G, slots = len(tensors), list(zip(*tensors))
    stacked = lambda k: torch.stack([t.float() for t in slots[k]]).flatten(0, 1)                 # [groups x batch, ..]
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")                                # (fp32 products, not TF32)
    try:
        if par.form == "sum_exp":
            scale = _mixture(stacked(0), stacked(1))
        else:
            scale, terms = None, par.terms or (None,)
            for k, term in enumerate(terms):
                part = torch.bmm(stacked(2 * k), stacked(2 * k + 1))
                if term is not None and term.child_columns is not None:
                    part = part.index_select(2, term.columns_on(part.device))
                scale = part if scale is None else scale + part
    finally:
        torch.set_float32_matmul_precision(prev)
    if par.child_log_prior:
        scale = scale + stacked(len(slots) - 1)[:, None]
    return scale.view(G, batch, ns.num_nodes, ns.num_ch_nodes)


def _mixture(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """``log sum_r exp(A[b, i, r] + B[b, r, j])``, however far apart its terms."""
    (S, M, R), N = A.shape, B.size(2)
    rows = max(1, MIXTURE_CHUNK // (S * R * N))
    B = B.transpose(1, 2)[:, None]                                               # [b, 1, j, r]
    return torch.cat([torch.logsumexp(A[:, i:i + rows, None] + B, dim = 3) for i in range(0, M, rows)], dim = 1)


def _input_params(pc, ns) -> tuple:
    """``(the input layer that holds an input node group's parameters, their first place in the layer's)``."""
    for layer in pc.input_layer_group:
        if ns in layer.nodes:
            return layer, ns._param_range[0]
    raise KeyError("an input node group of no layer")

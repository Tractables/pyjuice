"""
Child masses, for :class:`~pyjuice.model.tensorcircuit.TensorCircuit` (:class:`_ChildMassMixin`, one of its bases).

A sum node with external parameters is normalized over its children: how much its tensors give them in all -- the node's
MASS -- is divided out of its value. Where the tensors score what is below (an HMM's emissions made by a network: high
scores, a state that explains the token), the mass says how good the node itself is, and belongs in the weights of the sum
nodes that choose between such nodes:

.. code-block:: text

    weight[i, j]  ~  theta[i, j] * exp(score[i, j] + C[j]) * mass[j],     mass[j] = sum_c exp(score of node j for its child c)

:func:`_ChildMassMixin.register_child_mass` says whose masses go into whose weights. From then on a call makes them of the
tensors it is given -- or takes their logs from the caller, `child_mass` -- and adds them to `C`, the prior over the
children that the upper nodes' parameterization takes a sample (`SumParameterization.child_prior_slot`), before any pass
reads it: forwards, backwards, queries and draws see one set of weights, and the EM statistics are theirs. A backward's
gradient with respect to that prior is the gradient with respect to the log masses; the lower nodes' backward carries it on
into their own tensors, with the gradient it makes for them anyway (`MassTerm`).
"""

from __future__ import annotations

import torch
import weakref
from typing import Optional, Tuple, Union

from pyjuice.nodes import CircuitNodes
from pyjuice.layer.parameterized_sum_layer import CHILD_MASS_KWARG, EXTERNAL_PARAMS_KWARG, EXTERNAL_PARAMS_ROWS_KWARG, \
    StagedExternalParams, tensor_version


class ChildMassLink:
    """What :func:`_ChildMassMixin.register_child_mass` noted: the keys of the ``target`` and the ``source``; ``entries``, for
    each slice of the two in order `(the nodes that read the target's, the nodes that read the source's)`; ``widths``, the
    children of the former -- the nodes of the latter -- an entry; ``slot``, the target's tensor the log masses are added to;
    ``level``, the highest of the source's layers (a link's source may be another's target: the lower link first);
    ``owners``, the storage of all those nodes, and ``overlaps``, other keys -> whether they name some of it."""
    __slots__ = ("target", "source", "entries", "widths", "slot", "level", "owners", "overlaps")


class MassedExternalParams(dict):
    """A call's external parameters, by node or group name, with the registered child masses in already
    (:func:`_ChildMassMixin._fold_child_mass`): staged as they are."""


class _Made:
    """The log masses and the prior with them in that a decoder session's call made of ``tensors`` (weakly kept, with their
    versions): the next call's where it gives the same ones, not written to since."""
    __slots__ = ("of", "mass", "folded")

    def __init__(self, tensors, mass: torch.Tensor, folded: torch.Tensor):
        self.of = [(weakref.ref(t), tensor_version(t)) for t in tensors]
        self.mass, self.folded = mass, folded

    def still(self, tensors) -> bool:
        return len(tensors) == len(self.of) and all(version is not None and kept() is t and tensor_version(t) == version
                                                    for (kept, version), t in zip(self.of, tensors))


class MassTerm:
    """
    The gradient through the masses of a source's node vector, for its backward to add to that of its tensors: a node's mass
    is `sum_c exp(score_c)`, so a unit of gradient with respect to its log is the children's shares of it, `exp(score_c - log
    mass)`, with respect to their scores. ``log_mass`` `[B, M]`: the log masses the forward used; ``added``: set by the
    parameterization that added it (once for the node vectors that read one slice).
    """
    __slots__ = ("log_mass", "prior_grads", "added")

    def __init__(self, log_mass: torch.Tensor, prior_grads: list):
        self.log_mass, self.prior_grads, self.added = log_mass, prior_grads, False

    def flows(self) -> torch.Tensor:
        """`[B, M]`: the gradient with respect to the log masses, which is that of the prior they were added to -- complete
        once the layers above ran. Where the backward folds the gradients into the rows of a map
        (`StagedExternalParams.fold`), each sample's is times its multiplier already."""
        first, *rest = self.prior_grads
        return first if not rest else torch.stack([first, *rest]).sum(dim = 0)


class _ChildMassMixin:
    """Child masses, for :class:`~pyjuice.model.tensorcircuit.TensorCircuit` (one of its bases)."""

    def register_child_mass(self, target: Union[str, CircuitNodes], source: Union[str, CircuitNodes]) -> None:
        """
        Weigh each child of `target`'s sum nodes by its mass under the external parameters of `source`'s, in every call from
        here on:

        .. code-block:: text

            weight[i, j]  ~  theta[i, j] * exp(score[i, j] + C[j]) * mass[j]
            mass[j] = sum_c exp(score of source node j for its child c)

        -- the scores what the source's external tensors give the exponent (its own prior over its children included),
        WITHOUT its stored parameters. Child `j` of a target node vector stands for node `j` of the source's (the factor of
        that child which `source` parameterizes); the i-th entry of a target group for the i-th of a source group:

        .. code-block:: python

            pc.register_external_params_group("transition", [t1, t2, ...])
            pc.register_external_params_group("emission", [e1, e2, ...])        # e1: the emissions of the states t1 chooses from
            pc.register_child_mass("transition", "emission")

            ll = pc(x, external_params = {"transition": (A1, B1, C1), "emission": (A2, B2, C2)})

        A call then gives both, by the names registered here. The masses are made of the call's tensors, or, where the caller
        has their logs already, taken from it: `child_mass = {"transition": log_mass}`, of the shape of the target's prior
        `C1`. Either way they are constants of the call's graph (a tensor that requires gradients is detached): the gradient
        through them comes back in the SOURCE's external tensors, added to their own by the backward that makes those.

        :note: the target's parameterization has to take a log prior over the children a sample
               (`SumParameterization.child_prior_slot`: `LowRank(child_log_prior = True)`), the source's to have masses
               (`SumParameterization.gives_node_mass`: `LowRank`'s "exp_sum" form).

        :note: every target node vector lies above the source's of its entry (its gradient is complete when the source's
               backward runs). A source may be the target of another registration: its masses then have its own children's in.

        :param target: the sum nodes whose children are weighed -- a node vector or a registered group's name
        :param source: the sum nodes whose masses these are -- likewise
        """
        for key in (target, source):
            if isinstance(key, str):
                assert key in self.external_params_groups, \
                    f"`register_child_mass`: no external-parameter group named '{key}' " \
                    f"(`pc.register_external_params_group('{key}', [...])`)."
            else:
                assert key in self.external_params_nodes, \
                    f"`register_child_mass`: {key} was not compiled with an external parameterization."
        assert target not in self.child_mass_links, \
            f"`register_child_mass`: the children of {target!r} have masses already, from " \
            f"{self.child_mass_links[target].source!r} (`unregister_child_mass`)."
        above, below = self._entry_nodes(target), self._entry_nodes(source)
        assert len(above) == len(below), \
            f"`register_child_mass`: the i-th entry of the target takes the masses of the i-th of the source, but " \
            f"{target!r} has {len(above)} and {source!r} {len(below)}."

        place = {id(layer): k for k, group in enumerate(self.inner_layer_groups) for layer in group}
        level = lambda ns: place[id(self.external_params_nodes[ns])]
        slots = set()
        for i, (up, down) in enumerate(zip(above, below)):
            for ns in up:
                slot = ns.parameterization.child_prior_slot(ns)
                assert slot is not None, \
                    f"`register_child_mass`: `{ns.parameterization.get_signature()}` takes no log prior over the children a " \
                    f"sample, which the masses are added to (`LowRank(child_log_prior = True)` does)."
                slots.add(slot)
            for ns in down:
                assert ns.parameterization.gives_node_mass(ns), \
                    f"`register_child_mass`: `{ns.parameterization.get_signature()}` has no node masses " \
                    f"(`LowRank`'s \"exp_sum\" form without `top_k`, on sum nodes, does)."
            assert up[0].num_ch_nodes == down[0].num_nodes, \
                f"`register_child_mass`, entry {i}: the target chooses between {up[0].num_ch_nodes} children, the source " \
                f"has {down[0].num_nodes} nodes; child j takes node j's mass."
            assert min(map(level, up)) > max(map(level, down)), \
                f"`register_child_mass`, entry {i}: a target node vector does not lie above its source's."
        assert len(slots) == 1, "`register_child_mass`: the target's node vectors take their log priors in different slots."

        link = ChildMassLink()
        link.target, link.source, link.entries, link.slot = target, source, list(zip(above, below)), slots.pop()
        link.widths = [down[0].num_nodes for down in below]
        link.level = max(level(ns) for down in below for ns in down)
        link.owners = frozenset(self._ext_ns_static(ns)[1] for nodes in (*above, *below) for ns in nodes)
        link.overlaps = {}
        targets = frozenset(self._ext_ns_static(ns)[1] for up in above for ns in up)
        for other in self.child_mass_links.values():
            assert targets.isdisjoint(self._ext_ns_static(ns)[1] for up, _ in other.entries for ns in up), \
                f"`register_child_mass`: {target!r} and {other.target!r} name some node vector both; its children's masses " \
                f"are of one source."
        # (in the order a call takes them: a source's own masses in before it is one)
        self.child_mass_links = {k.target: k for k in sorted([*self.child_mass_links.values(), link], key = lambda k: k.level)}

    def unregister_child_mass(self, target: Union[str, CircuitNodes]) -> None:
        """Undo :func:`register_child_mass`: `target`'s children are weighed by its own parameters alone again."""
        assert target in self.child_mass_links, f"The children of {target!r} have no masses registered."
        del self.child_mass_links[target]

    def _entry_nodes(self, key) -> list:
        """For each slice of a group's tensors, in order, the nodes that read it (a node's own tensors: one slice) -- those that
        share their storage with a node named included."""
        sharing = {}
        for ns in self.external_params_nodes:
            sharing.setdefault(self._ext_ns_static(ns)[1], []).append(ns)
        nodes = self.external_params_groups[key][0] if isinstance(key, str) else [key]
        of = (self._group_slices(key) if isinstance(key, str) else None) or range(len(nodes))
        entries = {}
        for ns, sl in zip(nodes, of):
            entries.setdefault(sl, []).extend(sharing[self._ext_ns_static(ns)[1]])
        return [tuple(entries[sl]) for sl in sorted(entries)]

    # ------------------------------------------------------------------ a call

    def _stage_call_params(self, kwargs: dict, batch_size: int, name: str = "external_params") -> None:
        """:func:`_stage_external_params` of what a caller gave a forward or an unconditional draw: the registered child masses
        put in first, and noted on the staged mapping for the backward (`child_masses`)."""
        child_mass, given, used = kwargs.pop(CHILD_MASS_KWARG, None), kwargs.get(EXTERNAL_PARAMS_KWARG), ()
        if (self.child_mass_links or child_mass) and not isinstance(given, (StagedExternalParams, MassedExternalParams)):
            assert given or not child_mass, f"`{CHILD_MASS_KWARG}` was given without external parameters."
            if given:
                kwargs[EXTERNAL_PARAMS_KWARG], used = self._fold_child_mass(given, child_mass, kwargs, batch_size)
        self._stage_external_params(kwargs, batch_size, name = name)
        if used:
            staged = kwargs[EXTERNAL_PARAMS_KWARG]
            staged.child_masses = used
            # (the caller's log masses are read again by the backward, as its tensors read in place are)
            staged.in_place_versions = [*getattr(staged, "in_place_versions", ()),
                                        *((mass, tensor_version(mass)) for _, mass in used)]

    def _fold_child_mass(self, given: dict, child_mass: Optional[dict], kwargs: dict, batch_size: int,
                         shared: bool = False, made: Optional[dict] = None) -> Tuple[dict, list]:
        """
        A call's external parameters `given` (by node or group name) with the registered child masses in: for each target
        given, its log prior replaced by a new fp32 tensor, the prior plus the log masses -- `child_mass`'s, else made here.
        Returns the new mapping and `[(link, log masses [B, children])]`. `kwargs`: where the call's map of rows is, if any.
        `shared`: a tensor may have one row, every sample's (a decoder session's, which has checked the entries and the map);
        `made`: what its last call made, target -> `_Made`, taken again where that was of the same tensors.
        """
        child_mass = child_mass or {}
        assert isinstance(child_mass, dict), f"`{CHILD_MASS_KWARG}`: a dict of targets to log masses, got {type(child_mass)}."
        for key in child_mass:
            assert key in self.child_mass_links and key in given, \
                f"`{CHILD_MASS_KWARG}` names {key!r}, " + \
                ("which the call gives no external parameters." if key in self.child_mass_links else
                 "whose children have no masses registered (`register_child_mass`).")
        used = []
        for link in self.child_mass_links.values():
            named = [key for key in (link.target, link.source) if key in given]
            others = [key for key in given if key not in named and self._names_linked(link, key)]
            if not named and not others:
                continue
            if others or len(named) < 2:
                raise ValueError(
                    f"The children of {link.target!r} are weighed by their masses under {link.source!r} "
                    f"(`register_child_mass`): a call that gives either external parameters gives both, by those names; "
                    f"got {[*named, *others]}.")
            if not shared:
                mapped = kwargs.get(EXTERNAL_PARAMS_ROWS_KWARG) is not None
                first = next(iter(given.values()))              # (the tensors' own batch under a map of rows)
                num = (first if torch.is_tensor(first) else first[0]).size(0) if mapped else batch_size
                self._check_external_entries({key: given[key] for key in named}, num,
                                             call_batch = batch_size if mapped else None)
            tensors = given[link.target]
            tensors = (tensors,) if torch.is_tensor(tensors) else tuple(tensors)
            prior, mass = tensors[link.slot], child_mass.get(link.target)
            if made is not None:
                source, rows = given[link.source], kwargs.get(EXTERNAL_PARAMS_ROWS_KWARG)
                of = (prior, *((source,) if torch.is_tensor(source) else source), *(() if rows is None else (rows,))) \
                    if mass is None else (prior, mass)
                hit = made.get(link.target)
                if hit is not None and hit.still(of):
                    given = {**given, link.target: (*tensors[:link.slot], hit.folded, *tensors[link.slot + 1:])}
                    used.append((link, hit.mass))
                    continue
            with torch.no_grad():
                if mass is None:
                    if not shared and mapped:                   # (the map checked before it is read)
                        self._external_rows_batch(given, kwargs, batch_size, False)
                    mass = self._log_masses(link, given[link.source], kwargs.get(EXTERNAL_PARAMS_ROWS_KWARG), batch_size,
                                            shared)
                else:
                    assert torch.is_tensor(mass) and mass.is_floating_point() and mass.device == prior.device and \
                        mass.dim() == 2 and mass.size(1) == prior.size(1) and \
                        (mass.size(0) == batch_size or (shared and mass.size(0) == 1)), \
                        f"`{CHILD_MASS_KWARG}` of {link.target!r}: its children's log masses, " \
                        f"[{batch_size}, {prior.size(1)}] on {prior.device}, got " \
                        f"{(tuple(mass.shape), mass.dtype, mass.device) if torch.is_tensor(mass) else type(mass)}."
                    mass = mass.detach().float()
                # (into a tensor of its own whatever the two's strides: the kernels read a prior's rows whole)
                folded = torch.empty(max(prior.size(0), mass.size(0)), prior.size(1), dtype = torch.float32,
                                     device = prior.device)
                torch.add(prior.float(), mass, out = folded)
            if made is not None:
                made[link.target] = _Made(of, mass, folded)
            given = {**given, link.target: (*tensors[:link.slot], folded, *tensors[link.slot + 1:])}
            used.append((link, mass))
        return MassedExternalParams(given), used

    def _names_linked(self, link: ChildMassLink, key) -> bool:
        """Whether `key` -- a node, or a registered group's name -- gives some node of `link` its tensors."""
        hit = link.overlaps.get(key)
        if hit is None:
            nodes = self.external_params_groups[key][0] if isinstance(key, str) else [key]
            hit = link.overlaps[key] = any(self._ext_ns_static(ns)[1] in link.owners for ns in nodes)
        return hit

    def _log_masses(self, link: ChildMassLink, tensors, rows: Optional[torch.Tensor], batch_size: int,
                    shared: bool) -> torch.Tensor:
        """`[B, children]`: the log masses of `link`'s source under its `tensors`, entry by entry. `shared`: a tensor may have
        one row, every sample's -- and where each has, so has the result."""
        tensors = (tensors,) if torch.is_tensor(tensors) else tuple(tensors)
        ns = link.entries[0][1][0]
        own = ns.parameterization.per_sample_slots(ns)
        num = 1 if shared and all(t.size(0) == 1 for t in tensors) else batch_size
        rows = rows if num == batch_size else None
        read = num if rows is None else max([t.size(0) for slot, t in enumerate(tensors) if slot not in own], default = 1)
        tensors = [t if t.size(0) > 1 else t.expand(num if slot in own else read, *t.shape[1:])
                   for slot, t in enumerate(tensors)]
        firsts = [down[0] for _, down in link.entries]
        if isinstance(link.source, str):                        # (an entry's slice of each tensor, along the group's axis)
            dim, shapes = self.external_params_groups[link.source][1], [ns.parameterization.tensor_shapes(ns, 1) for ns in firsts]
            split = [torch.split(t, [sh[slot][dim] for sh in shapes], dim = dim) for slot, t in enumerate(tensors)]
            slices = list(zip(*split))
        else:
            slices = [tuple(tensors)]
        return torch.cat([ns.parameterization.log_node_mass(self.external_params_nodes[ns], ns, ts, rows, num)
                          for ns, ts in zip(firsts, slices)], dim = 1)

    # ------------------------------------------------------------------ its backward

    def _hand_over_child_mass(self, grads: StagedExternalParams) -> None:
        """
        For a backward that makes gradients (`grads`: each node's destinations), what its sources add to theirs: noted on the
        mapping (`child_mass_terms`, node -> its `MassTerm`s), for the sources' parameterizations to add as their layers run
        -- by when the layers above, whose gradients with respect to the priors these are, have. A target whose gradients no
        one asked for gets destinations here, read by the term alone.
        """
        used = getattr(self._staged_external_params, "child_masses", None)
        if not used:
            return
        terms = {}
        for link, mass in used:
            at = 0
            for (up, down), width in zip(link.entries, link.widths):
                lo, at = at, at + width
                if all(grads.get(ns) is None for ns in down):
                    continue
                left = [ns for ns in up if grads.get(ns) is None]
                if left:
                    make = torch.empty_like if grads.fresh else torch.zeros_like
                    own = tuple(make(t, dtype = torch.float32) for t in self._staged_external_params[left[0]])
                    for ns in left:
                        grads[ns] = own
                dsts = {id(grads[ns]): ns for ns in up}         # (nodes that share a destination: once)
                priors = [ns.parameterization.from_storage(ns, grads[ns])[link.slot] for ns in dsts.values()]
                term = MassTerm(mass[:, lo:at], priors)
                for ns in down:
                    terms.setdefault(ns, []).append(term)
        grads.child_mass_terms = terms

    def _check_child_mass_added(self, grads: Optional[StagedExternalParams]) -> None:
        """At a backward's end: every term handed over was added (a pass that skipped one would leave its gradients short)."""
        for terms in (getattr(grads, "child_mass_terms", None) or {}).values():
            for term in terms:
                assert term.added, "`register_child_mass`: a source's backward left out the gradient through its masses."

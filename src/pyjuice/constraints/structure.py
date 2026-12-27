"""
PC-side structural analysis for constrained inference, independent of any constraint.

A constraint reads the PC's variables 0, ..., n-1 in index order. How expensive it is to combine a
constraint with a PC exactly depends on how each node's scope sits in that order:

* a scope that is one contiguous run ``[a, b]`` is summarised by how it moves the constraint's state
  from boundary ``a`` (before reading ``x_a``) to boundary ``b + 1``;
* a run that ends at ``n - 1`` (a SUFFIX) only needs its entry state, since its exit state must be
  accepting; one that starts at ``0`` (a PREFIX) only needs its exit state; the root (``[0, n-1]``)
  is a single value;
* a scope with several runs (FRAGMENTED) needs an entry and exit state for every run.

:func:`analyze_structure` computes this for every node group of a PC, together with a structural
signature (a hash of the node graph that ignores parameter values). It only reports facts about the PC; which
of them a backend cannot serve is the backend's to say (see :meth:`~.inference.base.Backend.refusals`).
"""

from __future__ import annotations

import hashlib
import weakref
from dataclasses import dataclass
from functools import cached_property
from typing import Dict, Tuple, Union

from pyjuice.nodes import CircuitNodes

from .language.base import _hash_into


#: Shapes of a node's scope in index order (see the module docstring).
SHAPES = ("whole", "suffix", "prefix", "interval", "fragmented")


@dataclass(frozen = True)
class NodeInfo:
    """Structural facts about one node group (a :class:`~pyjuice.nodes.CircuitNodes`)."""

    ns: CircuitNodes
    kind: str                                   # "input", "sum" or "prod"
    scope_runs: Tuple[Tuple[int, int], ...]     # maximal contiguous runs (a, b), inclusive, sorted
    shape: str                                  # one of SHAPES

    @property
    def num_runs(self) -> int:
        return len(self.scope_runs)


@dataclass(frozen = True)
class PCStructure:
    """
    The result of :func:`analyze_structure`.

    :ivar num_vars: number of PC variables ``n``
    :ivar signature: hex digest of the node graph's structure (node kinds, block sizes, scopes, edges,
        distribution signatures and metadata) -- equal for PCs that differ only in parameter values
    :ivar nodes: one :class:`NodeInfo` per node group, children before parents
    :ivar right_linear: every sum and product node's scope is a suffix (or the whole sequence), as in an
        HMM built position by position
    :ivar contiguous: every node's scope is a single contiguous run
    :ivar max_runs: the largest number of runs of any scope
    """

    num_vars: int
    nodes: Tuple[NodeInfo, ...]
    right_linear: bool
    contiguous: bool
    max_runs: int

    @cached_property
    def signature(self) -> str:
        return _signature([info.ns for info in self.nodes])

    @property
    def shape_counts(self) -> Dict[str, int]:
        """Number of sum and product node groups per scope shape (see :data:`SHAPES`)."""
        counts = {shape: 0 for shape in SHAPES}
        for info in self.nodes:
            if info.kind != "input":
                counts[info.shape] += 1
        return counts

    def kept(self, name: str, device, make):
        """What ``make()`` makes of the circuit alone, on a device: once, for all of its constraints. It lives as long as the circuit does, and must not hold it
        (:func:`analyze_structure`)."""
        kept = self.__dict__.setdefault("_kept", {}).setdefault(str(device), {})
        if name not in kept:
            kept[name] = make()
        return kept[name]

    def forget(self, device):
        """Let go of what is :meth:`kept` for a device the circuit has left (what still reads it has it)."""
        self.__dict__.get("_kept", {}).pop(str(device), None)

    def node(self, ns: CircuitNodes) -> NodeInfo:
        """The :class:`NodeInfo` of a node group."""
        for info in self.nodes:
            if info.ns is ns:
                return info
        raise KeyError("Node group is not part of this PC.")


_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def analyze_structure(pc) -> PCStructure:
    """
    Analyse a PC's structure for constrained inference.

    The result is cached per compiled PC (a compiled circuit's structure cannot change); a
    :class:`~pyjuice.nodes.CircuitNodes` root is analysed afresh every call.

    :param pc: a compiled :class:`~pyjuice.TensorCircuit`, or the root of an uncompiled circuit
    :type pc: Union[TensorCircuit, CircuitNodes]
    """
    if isinstance(pc, CircuitNodes):
        return _analyze(pc)
    cached = _CACHE.get(pc)
    if cached is None:
        cached = _analyze(pc.root_ns)
        _CACHE[pc] = cached
    return cached


def _analyze(root_ns: CircuitNodes) -> PCStructure:
    order = list(root_ns)                                       # children before parents
    scopes = {}                                                 # a scope's runs (many node groups share a scope)
    for ns in order:
        key = bytes(ns.scope.values)
        if key not in scopes:
            scopes[key] = _runs(ns.scope.to_list())
    num_vars = max(runs[-1][1] for runs in scopes.values()) + 1 if order else 0
    shapes = {key: _shape(runs, num_vars) for key, runs in scopes.items()}

    nodes = []
    for ns in order:
        kind = "input" if ns.is_input() else ("sum" if ns.is_sum() else "prod")
        key = bytes(ns.scope.values)
        nodes.append(NodeInfo(ns = ns, kind = kind, scope_runs = scopes[key], shape = shapes[key]))

    inner = [info for info in nodes if info.kind != "input"]
    return PCStructure(
        num_vars = num_vars,
        nodes = tuple(nodes),
        right_linear = all(info.shape in ("suffix", "whole") for info in inner),
        contiguous = all(info.num_runs == 1 for info in nodes),
        max_runs = max((info.num_runs for info in nodes), default = 0),
    )


def _runs(vars_):
    """Maximal contiguous runs of a set of variable ids, as sorted inclusive (a, b) pairs."""
    vs = sorted(vars_)
    runs, start, prev = [], vs[0], vs[0]
    for v in vs[1:]:
        if v != prev + 1:
            runs.append((start, prev))
            start = v
        prev = v
    runs.append((start, prev))
    return tuple(runs)


def _shape(runs, num_vars) -> str:
    if len(runs) > 1:
        return "fragmented"
    a, b = runs[0]
    if a == 0 and b == num_vars - 1:
        return "whole"
    if b == num_vars - 1:
        return "suffix"
    if a == 0:
        return "prefix"
    return "interval"


def _signature(order) -> str:
    """Hash of the node graph's structure. Parameter values and parameter tying are excluded: neither
    changes which computations the constrained backends perform."""
    ids = {ns: i for i, ns in enumerate(order)}
    h = hashlib.sha256()
    for ns in order:
        kind = "input" if ns.is_input() else ("sum" if ns.is_sum() else "prod")
        item = [kind, ns.num_node_blocks, ns.block_size, bytes(ns.scope.values).rstrip(b"\0")]
        if kind == "input":
            item += [ns.dist.get_signature(), ns.dist.get_metadata()]
        else:
            item += [[ids[cs] for cs in ns.chs], ns.edge_ids]
            ext = getattr(ns, "parameterization", None)
            item += [None if ext is None else ext.get_signature()]
        _hash_into(h, item)
    return h.hexdigest()

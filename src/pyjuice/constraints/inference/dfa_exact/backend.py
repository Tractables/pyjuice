"""
:class:`DFAExactBackend`: the ``dfa_exact`` backend as :func:`pyjuice.constraints.compile` sees it -- which pairs of a
constraint and a PC it serves, what it compiles from them, and its queries.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ... import distributions
from ...c import front
from . import external_params
from ...language.base import Constraint
from ...structure import PCStructure, _runs, analyze_structure
from ..base import Backend
from .compiled.circuit import circuit_rows
from .compiled.layout import BoundaryLayout, build_layout
from .compiled.program import circuit_of
from .compiled.tables import build_pc_tables, buffer_layout
from .queries import chain as chains
from .queries import prefix as prefixes
from .queries import regions
from .state import ExternalInputs, State


#: Token classes of up to this many tokens are ENUMERATED (:class:`~pyjuice.constraints.distributions.TokenClasses`):
#: no column in the class-mass tables, their token looked up instead wherever the class's mass is read -- when at
#: least :data:`ENUMERATE_MIN_FRACTION` of the automaton's classes qualify. In JSON / regex automata 90-95% of the
#: classes hold one token (a key, a literal) and the tables shrink by that much; keyword automata have a few, not
#: worth a token table.
ENUMERATE_MAX_TOKENS = 1
ENUMERATE_MIN_FRACTION = 0.5


class DFAExactBackend(Backend):
    """
    Exact queries under a constraint with a finite-state form (the ``automaton`` capability), on a PC whose node
    scopes are contiguous runs in variable order: the automaton's states become extra columns of the PC's node values
    (see the package docstring).

    Everything it holds besides the PC and :attr:`state` depends only on the constraint and the PC's STRUCTURE, never
    on parameter values or evidence. Building it releases the PC's activation buffers
    (:meth:`TensorCircuit.free_activation_buffers`; its parameter flows are kept): its queries run in buffers of
    their own (:class:`~.state.State`). The PC allocates them again on its next own pass.

    :ivar pc: the PC queries run on: the user's, or its translation
    :ivar translation: None, or how the user's PC, which has low-rank sums, became :attr:`pc`
        (:class:`~.external_params.low_rank.Translation`)
    :ivar constraint: the constraint
    :ivar structure: the PC's :class:`~pyjuice.constraints.structure.PCStructure`
    :ivar automaton: the constraint's automaton
    :ivar layout: the :class:`~.layout.BoundaryLayout` of the automaton over the PC's variables
    :ivar token_classes: the automaton's :class:`~pyjuice.constraints.distributions.TokenClasses`, on the PC's
        device, as the input distributions read them (its one-token classes enumerated when :data:`ENUMERATE_MAX_TOKENS`
        and :data:`ENUMERATE_MIN_FRACTION` say so)
    :ivar grouped: whether a missing token's transitions are grouped by successor (see
        :class:`~.kernels.transitions.TransitionTables`; decided by the :class:`~.compiled.program.Program`)
    :ivar columns_per_sample: the most slots any sum or product node's block takes per sample
        (see :func:`~.tables.build_pc_tables`)
    :ivar product_rows: per product layer, the rows and boundaries the lifted products read
    :ivar input_range: the ``node_mars`` rows of all input nodes
    :ivar root_rows: the ``node_mars`` rows of the root nodes
    :ivar sum_regions: ``(first_row, end_row, slots)`` of every sum node group's region in ``node_mars``
    :ivar element_regions: ``(first_row, end_row, slots)`` of every product layer group in ``element_mars``
    :ivar device: where the tables and :attr:`state` live
    :ivar state: the :class:`~.state.State` its queries run in
    """

    name = "dfa_exact"
    exact = True

    def __init__(self, pc, constraint: Constraint, structure: PCStructure, automaton, layout: BoundaryLayout,
                 token_classes: Optional[distributions.TokenClasses] = None, translation = None):
        self.pc = pc
        self.translation = translation
        self._chain = self._prefixes = self._regions = self._anywhere = self._reader = None                 # (see `chain`, `prefixes`, `regions`, `anywhere`, `reader`)
        self._no_inputs = None                      # what a query without inputs reads on a translated PC (see `no_inputs`)
        self.held = None                            # what an open scope keeps of its answers (:func:`~.queries.answers.held`)
        self.device = pc.params.device
        pc.free_activation_buffers()                # queries use buffers of their own
        self.constraint = constraint
        self.structure = structure
        self.automaton = automaton
        self.layout = layout
        if token_classes is None or token_classes.token_class.device != self.device:
            own = translation is not None and translation.tables           # (a token's weight is a node's own there: none enumerated)
            token_classes = distributions.TokenClasses.of(layout.token_class, automaton.num_classes, 0 if own else ENUMERATE_MAX_TOKENS, self.device, ENUMERATE_MIN_FRACTION)
        self.token_classes = token_classes
        rows = circuit_rows(structure, pc)          # (refuses a circuit whose node groups describe another by now)
        self.input_range, self.root_rows = rows.input_range, rows.root_rows
        self._tables = None                         # what the passes read of the circuit (see `tables`)
        self._program = None                        # the forward's tables (see `program`)
        self.state = State(self)

    # ---------------------------------------------------------------------------------------------
    # Compiling
    # ---------------------------------------------------------------------------------------------

    @classmethod
    def refusals(cls, constraint: Constraint, structure: PCStructure) -> List[str]:
        """Every reason this backend cannot serve the pair (empty if it can)."""
        reasons = []

        caps = constraint.capabilities()
        automaton = None
        if "automaton" in caps:
            automaton = constraint.automaton()
        else:
            reasons.append(f"the constraint ({type(constraint).__name__}) has no `automaton` capability, which "
                           f"exact lifting needs; it supports: {', '.join(sorted(caps))}")

        by_reason, vars_by_values, fragmented = _structure_refusals(structure)
        for why, group in by_reason.items():
            reasons.append(f"{_count(len(group), 'node group')} {'is' if len(group) == 1 else 'are'} not supported: "
                           f"{why}; e.g. over variables {_format_vars(group[0].scope.to_list())}")

        for (name, num_values), vs in sorted(vars_by_values.items()):
            if num_values != constraint.vocab_size:
                reasons.append(f"vocabulary mismatch: the constraint reads tokens 0..{constraint.vocab_size - 1} "
                               f"(vocab_size {constraint.vocab_size}), but the {name} input nodes over variables "
                               f"{_format_vars(vs)} range over {num_values} values")

        if fragmented:
            worst = max(fragmented, key = lambda info: info.num_runs)   # the first one with the most runs
            r = worst.num_runs
            msg = (f"the node group over variables {_format_runs(worst.scope_runs)} has {r} separate runs in "
                   f"variable order ({_count(len(fragmented), 'node group')} "
                   f"{'is' if len(fragmented) == 1 else 'are'} fragmented, with up to {r} runs). A constraint reads "
                   f"the PC's variables in index order 0..{structure.num_vars - 1}, and this version only supports "
                   f"PCs whose node scopes are contiguous in that order (e.g. HMMs, 1-D PD over a sequence). A node "
                   f"with r runs would need a state of size up to K^(2r)")
            if automaton is not None:
                K = automaton.num_states
                msg += (f"; with this constraint's K = {K} states and r = {r} that is {_format_big(K ** (2 * r))} "
                        f"per node")
            reasons.append(msg)

        return reasons

    @classmethod
    def build(cls, constraint: Constraint, pc, structure: PCStructure, report = None) -> "DFAExactBackend":
        automaton = constraint.automaton()
        translation = external_params.low_rank.translate(pc, structure)
        if translation is not None:
            pc, structure = translation.pc, analyze_structure(translation.pc)
        layout = build_layout(automaton, structure.num_vars, device = pc.device, report = report)
        if report is not None:
            report.stage("the PC's tables", 1)
        backend = cls(pc, constraint, structure, automaton, layout, translation = translation)
        if report is not None:
            report.advance()
        return backend

    def rebind(self, pc, structure: PCStructure) -> "DFAExactBackend":
        """The same constraint on another PC with the same structure: the automaton, its layout and token classes are
        reused; only the PC's rows are read again (nothing guarantees that two circuits number their nodes alike)."""
        translation = external_params.low_rank.translate(pc, structure)
        if translation is not None:
            pc, structure = translation.pc, analyze_structure(translation.pc)
        return DFAExactBackend(pc, self.constraint, structure, self.automaton, self.layout, token_classes = self.token_classes, translation = translation)

    def to(self, device) -> None:
        device = torch.device(device)
        self._chain = self._prefixes = self._regions = self._anywhere = self._no_inputs = self.held = None
        self.__dict__.pop("elsewhere", None)
        user = self.pc if self.translation is None else self.translation.source              # (which has moved already)
        if device != self.device:
            analyze_structure(user).forget(self.device)
        if self.translation is not None:
            self.translation = external_params.low_rank.translate(user, analyze_structure(user))
            self.pc, self.structure = self.translation.pc, analyze_structure(self.translation.pc)
        self._tables = None
        self.token_classes = self.token_classes.to(device)
        self.device = device
        self._program = None                        # the forward's tables built again there
        self.state = State(self)                    # and the buffers allocated again

    @property
    def tables(self) -> Dict[str, Any]:
        """What the passes over the layers read of the circuit under the constraint's layout (:func:`~.compiled.tables.build_pc_tables`): made when they first ask, and again on another device. A session
        whose kernels answer everything (:attr:`prefixes`, :attr:`regions`, :attr:`chain`) never does."""
        if self._tables is None:
            self._tables = build_pc_tables(self.structure, self.layout, self.pc)
        return self._tables

    columns_per_sample = property(lambda self: self.tables["columns_per_sample"])
    product_rows = property(lambda self: self.tables["product_rows"])
    sum_regions = property(lambda self: self.tables["sum_regions"])
    element_regions = property(lambda self: self.tables["element_regions"])

    def program(self):
        """The lifted forward's tables (:class:`~.program.Program`), built on the first query and kept until the
        backend moves."""
        if self._program is None:
            from .compiled.program import Program
            self._program = Program(self)
        return self._program

    def top_down_program(self):
        """The top-down pass's tables (:class:`~.top_down_program.TopDownProgram`), built on first use and kept with the
        forward's."""
        prog = self.program()
        if getattr(prog, "top_down", None) is None:
            from .compiled.top_down_program import top_down_program
            prog.top_down = top_down_program(self)
        return prog.top_down

    # ---------------------------------------------------------------------------------------------
    # Report
    # ---------------------------------------------------------------------------------------------

    @property
    def n(self) -> int:
        """Number of positions: the PC's number of variables."""
        return self.structure.num_vars

    @property
    def satisfiable(self) -> bool:
        """Whether any assignment of the PC's variables satisfies the constraint. If not, every query returns
        probability zero."""
        return self.layout.satisfiable

    @property
    def width_per_boundary(self) -> torch.Tensor:
        """[n+1] number of automaton states that can occur at each boundary (columns per boundary)."""
        return self.layout.width

    @property
    def max_width(self) -> int:
        """The largest number of columns at any boundary (0 if the constraint is unsatisfiable)."""
        return int(self.layout.width.max())

    @property
    def num_states(self) -> int:
        return self.automaton.num_states

    @property
    def num_classes(self) -> int:
        return self.automaton.num_classes

    @property
    def grouped(self) -> bool:
        return self.program().trans_grouped

    @property
    def bytes_per_sample(self) -> int:
        """
        Memory the lifted buffers need per sample, in fp32: every sum node group's block, the largest product layer
        group's blocks, and one log-probability per input row -- without the alignment padding and the class masses,
        which do not grow with the batch (:meth:`buffer_bytes` has the exact size).
        """
        sums = sum((end - first) * slots for first, end, slots in self.sum_regions)
        elements = max(((end - first) * slots for first, end, slots in self.element_regions), default = 0)
        return 4 * (sums + elements + self.input_range[1])

    def buffer_bytes(self, batch_size: int) -> int:
        """Bytes of the lifted buffers for a batch of ``batch_size`` and of the class masses (fp32, alignment
        included)."""
        layout = buffer_layout(self.input_range, self.sum_regions, self.element_regions, batch_size)
        return 4 * (layout["node_size"] + layout["element_size"]
                    + self.state.class_mass_rows()[1] * self.token_classes.num_stored)

    def info(self) -> Dict[str, Any]:
        return dict(satisfiable = self.satisfiable, num_states = self.num_states, num_classes = self.num_classes,
                    num_enumerated_classes = self.token_classes.num_enumerated,
                    max_width = self.max_width, width_per_boundary = self.width_per_boundary.tolist(),
                    columns_per_sample = self.columns_per_sample, bytes_per_sample = self.bytes_per_sample)

    def __repr__(self) -> str:
        return (f"{self.name}(num_states={self.num_states}, max_width={self.max_width}, "
                f"columns_per_sample={self.columns_per_sample}, satisfiable={self.satisfiable})")

    # ---------------------------------------------------------------------------------------------
    # Queries
    # ---------------------------------------------------------------------------------------------

    def external_inputs(self, inputs: Dict[str, Any]) -> ExternalInputs:
        """A decoder session's per-sample inputs (see :meth:`~pyjuice.constraints.ConstrainedCircuit.decoder`),
        checked against the PC by the input distributions that read them (their modules' ``check_inputs``), and the
        gates of its gated sum nodes (``sum_external_params``, see :mod:`.external_params`) -- or, of a chain of latents,
        the :class:`~.queries.chain.Session` whose kernels read them."""
        session = None if self.chain is None else self.chain.session(inputs)
        return self.general_inputs(inputs) if session is None else session

    def begun_inputs(self, inputs: Dict[str, Any], tokens: bool = True, observes: bool = True) -> ExternalInputs:
        session = None if self.chain is None else self.chain.begin(inputs, tokens, observes)
        return self.general_inputs(inputs) if session is None else session

    def settled_inputs(self, external: ExternalInputs, inputs: Dict[str, Any], states: Optional[np.ndarray], query: Optional[str] = None, evidence = None, nothing: bool = False, args: tuple = ()) -> ExternalInputs:
        return self.general_inputs(inputs) if isinstance(external, chains.Session) and not external.settle(states, query, evidence, nothing, args) else external

    def general_inputs(self, inputs: Dict[str, Any]) -> ExternalInputs:
        """:meth:`external_inputs` as the passes over the circuit's layers read them."""
        inputs = dict(inputs) if self.translation is None else \
            self.translation.session_inputs(inputs, self.token_classes.token_class.numel())
        gates = None
        if inputs.get("sum_external_params") is not None:
            given, cells = inputs.pop("sum_external_params"), circuit_of(self).attrs["gate_cells"]                            # (the circuit's own: no session waits for the passes' tables)
            gates = given.gates(cells) if isinstance(given, external_params.low_rank.Gates) else external_params.block_scale.session_inputs(self.pc, cells, given)
        batches, layers, read, frees = set(), [], set(), []
        variables = np.zeros(self.n, dtype = bool)
        for k, layer in enumerate(self.pc.input_layer_group):
            module = distributions.lookup(layer.dist)
            given = {key: inputs[key] for key in getattr(module, "KEYWORDS", ()) if key in inputs}
            batch = module.check_inputs(layer, given) if given else None
            if batch is not None:
                batches.add(batch)
                layers.append(k)
                read |= set(given)
                variables[layer.vids.view(-1).cpu().numpy()] = True
                if hasattr(module, "free_positions"):
                    frees.append(module.free_positions(layer, given, self.n))
        unread = [key for key in inputs if key not in read]
        if unread:
            raise ValueError(f"No input layer of the PC reads {', '.join(f'`{key}`' for key in unread)}.")
        if len(batches) > 1:
            raise ValueError(f"The per-sample inputs have different batch sizes: {sorted(batches)}.")
        evidence_batch = batches.pop() if batches else 1
        gate_batch = gates.batch if gates is not None else 1
        if evidence_batch > 1 and gate_batch > 1 and evidence_batch != gate_batch:
            raise ValueError(f"The soft evidence has a batch of {evidence_batch}, the gates of {gate_batch}: one of "
                             f"them must be 1 or both the same.")
        frees = [f for f in frees if f is not None]
        free = None if not frees else torch.stack(torch.broadcast_tensors(*frees)).any(dim = 0)
        observed = variables & (evidence_batch > 1)
        scopes = tuple(gates.scopes) if gate_batch > 1 else ()
        for a, b in scopes:
            observed[a:b] = True
        return ExternalInputs(inputs, max(evidence_batch, gate_batch), tuple(layers), variables, free = free,
                              free_host = None if free is None else free.cpu().numpy(), gates = gates,
                              observed = observed, scopes = scopes, evidence_batch = evidence_batch)

    @property
    def chain(self) -> Optional[chains.Chain]:
        """The circuit and the automaton as a chain of latents, whose queries take a few launches (:mod:`.queries.chain`), or
        None where they are none (found out once, and again on another device)."""
        if self.translation is None or not chains.ENABLED:
            return None
        if self._chain is None:
            self._chain = (chains.Chain.of(self),)
        return self._chain[0]

    @property
    def reader(self):
        """What reads texts with the automaton in one go (``Reader`` of the constraints' ``c/front.cpp``), or None: Python does."""
        if self._reader is None:
            native = front()
            self._reader = (None if native is None else native.Reader(*self.automaton._by_rows(), self.automaton._token_class),)
        return self._reader[0]

    @property
    def prefixes(self) -> Optional[prefixes.Chain]:
        """The circuit and the automaton as a plain chain, along whose prefixes a session decodes in a few launches
        (:mod:`.queries.prefix`), or None where they are none (found out once, and again on another device)."""
        if not prefixes.ENABLED:
            return None
        if self._prefixes is None:
            self._prefixes = (prefixes.Chain.of(self),)
        return self._prefixes[0]

    @property
    def regions(self) -> Optional[regions.Circuit]:
        """The circuit and the automaton as regions, whose values a session's questions make in a few launches (:mod:`.queries.regions`), or None where they are a plain chain
        (:attr:`prefixes`) or not for these kernels (found out once, and again on another device)."""
        if not (prefixes.ENABLED and regions.ENABLED) or self.layout.anywhere or self.prefixes is not None:
            return None
        if self._regions is None:
            self._regions = (regions.Circuit.of(self),)
        return self._regions[0]

    @property
    def anywhere(self) -> Optional["DFAExactBackend"]:
        """The same circuit under the strings that the automaton accepts from any of its states, where the kernels of a chain of latents answer its questions (:attr:`chain`, :attr:`prefixes`): they are told at which
        state each row begins, the one after its ``history``. Found out once, and again on another device; None: no such kernels, or too large an automaton (:mod:`.queries.elsewhere` answers then)."""
        if not chains.ENABLED or not prefixes.ENABLED:
            return None
        if self._anywhere is None:
            layout, there = build_layout(self.automaton, self.n, device = self.device, anywhere = True) if self.device.type == "cuda" and not self.layout.anywhere else None, None
            if layout is not None and layout.satisfiable:
                there = DFAExactBackend(self.pc, self.constraint, self.structure, self.automaton, layout, translation = self.translation)
                if there.chain is None and there.prefixes is None:
                    there = None
            self._anywhere = (there,)
        return self._anywhere[0]

    @property
    def by_passes(self) -> bool:
        """Whether :attr:`prefixes` and :attr:`regions` were found to be None: every query is the passes'."""
        return self._prefixes is not None and self._prefixes[0] is None and self._regions is not None and self._regions[0] is None

    def parameters(self) -> torch.Tensor:
        """The sums' parameters as they are now, for the kernels to read, those of the input nodes in place as well: of a translated PC the user's, copied there (inside a scope that fixes them, once)."""
        if self.translation is not None:
            self.translation.refresh()
        return self.pc.params

    def query_inputs(self, external: Optional[ExternalInputs]) -> Optional[ExternalInputs]:
        """What a query under a session's ``external`` inputs (or None) reads: those -- and on a translated PC the
        parameters the user's has now, with inputs of its own where the query has none (its low-rank sums'
        distributions under their own parameters)."""
        if self.translation is None or isinstance(external, chains.Session):
            return external
        if external is None and self.chain is not None and (session := self.chain.plain()) is not None:
            return session
        self.translation.refresh()
        return self.no_inputs() if external is None and self.translation.tables else external

    def no_inputs(self) -> ExternalInputs:
        """What a query without inputs reads on a translated PC that has tables of tokens: every table under the parameters alone."""
        if self._no_inputs is None:
            self._no_inputs = self.general_inputs({})
        return self._no_inputs

    def marginal(self, data: torch.Tensor, missing_mask: Optional[torch.Tensor] = None,
                 precision: str = "fp32", storage: str = "auto",
                 external: Optional[ExternalInputs] = None) -> torch.Tensor:
        """
        ``log p(C, e)`` for every sample (see :meth:`~pyjuice.constraints.ConstrainedCircuit.marginal`): by the kernels a decoder's session has for the circuit, made for this call (:func:`~.queries.answers.alone`: fp32,
        whatever the ``precision``), else by the passes over its layers.

        :param precision: "fp32" (the default; fp32-level accuracy), "tf32", or "bf16" -- the CUDA fused sums' and
            the dense sums' live-column products on bfloat16 operands, every other product as at "tf32" -- for the sum
            layers' matrix products
        :param storage: "auto" (the default), "dense" or "compact" (see :meth:`conditional`; a marginal keeps inside
            values only): one that is named is the passes'
        :param external: a decoder session's per-sample inputs (:meth:`external_inputs`)
        """
        from .queries.answers import alone
        from .queries.marginal import marginal
        out = alone(self, data, missing_mask, None, precision, storage) if external is None else None
        return marginal(self, data, missing_mask, precision = precision, storage = storage, external = external) if out is None else out[0][:, None]

    def conditional(self, data: torch.Tensor, missing_mask: Optional[torch.Tensor] = None,
                    targets: Optional[torch.Tensor] = None, return_log_marginal: bool = False,
                    candidates: Optional[torch.Tensor] = None, precision: str = "bf16", storage: str = "auto",
                    external: Optional[ExternalInputs] = None):
        """
        ``log p(x_t = v | e, C)`` for every target, of every token or of the ``candidates`` (see
        :meth:`~pyjuice.constraints.ConstrainedCircuit.conditional`); who answers: as :meth:`marginal`'s.

        :param precision: "bf16" (the default, unlike :meth:`marginal`'s: the conditionals as accurate as at "tf32",
            the bf16 error cancelling in their normalization), "fp32" (fp32-level accuracy) or "tf32" (see
            :meth:`marginal`) for the matrix products; the log marginals ``return_log_marginal`` gives are the
            query's own, at its precision (at bf16 up to ~1e-2 off: :meth:`marginal` for fp32-level ones); inside
            ``pyjuice.fast_inference(allow_bf16_params = True)`` the token probabilities are scored in bfloat16
        :param storage: "auto" (the default), "dense" or "compact": keep the per-sample values of every pair of
            automaton states, or under evidence only of each sample's live ones (far less memory when the evidence pins
            the automaton down, as a decoded prefix does; more where it joins few of them); "auto" picks the one whose
            buffers are smaller, per query. One that is named is the passes'
        :param external: a decoder session's per-sample inputs (:meth:`external_inputs`)
        """
        from .queries.answers import alone
        from .queries.conditional import conditional
        out = alone(self, data, missing_mask, missing_mask if targets is None else targets, precision, storage, candidates, return_log_marginal) if external is None and missing_mask is not None else None
        if out is not None:
            return (out[1], out[0]) if return_log_marginal else out[1]
        return conditional(self, data, missing_mask, targets, precision = precision,
                           return_log_marginal = return_log_marginal, candidates = candidates, storage = storage,
                           external = external)

    def sample(self, data: torch.Tensor, missing_mask: torch.Tensor, targets: Optional[torch.Tensor] = None, each: int = 1,
               mask_id: int = -1, precision: str = "bf16", storage: str = "auto") -> torch.Tensor:
        """
        ``each`` strings of every row of the evidence from ``p(x | e, C)`` (see
        :meth:`~pyjuice.constraints.ConstrainedCircuit.sample`), int64 [B * each, n]: of a plain chain by kernels of their own
        (:mod:`.queries.sample`), else one variable after the other from its conditional.

        :param precision: of these conditionals (see :meth:`conditional`); the kernels' numbers are fp32
        :param storage: as :meth:`conditional`'s
        """
        from .queries.sample import sample
        wanted = missing_mask if targets is None else missing_mask & targets.to(missing_mask.device)
        out = sample(self, data, missing_mask, wanted, each, mask_id, precision, storage)
        return super().sample(data, missing_mask, targets, each, mask_id, precision = precision, storage = storage) if out is None else out

    def decoder(self, cc, **options):
        """A decoding session over ``cc`` whose queries reuse what the previous one computed where the evidence did
        not change it (:class:`~.queries.decoder.DFAExactDecoder`)."""
        from .queries.decoder import DFAExactDecoder
        return DFAExactDecoder(cc, **{**self.decoder_defaults, **options})


def _structure_refusals(structure: PCStructure):
    """What :meth:`DFAExactBackend.refusals` reads of a circuit, kept with its structure: ``(by_reason, vars_by_values,
    fragmented)``, the node groups by the reason this backend cannot serve them, the input nodes' variables by
    ``(distribution, values)``, and the fragmented node groups."""
    kept = structure.__dict__.get("_dfa_exact_refusals")
    if kept is None:
        by_reason, vars_by_values = defaultdict(list), defaultdict(list)
        slots = external_params.low_rank.slot_nodes(structure)          # (values that may stand for any tokens)
        for info in structure.nodes:
            why = _unsupported_reason(info.ns, info.kind)
            if why is not None:
                by_reason[why].append(info.ns)
            module = distributions.lookup(info.ns.dist) if info.kind == "input" and info.ns not in slots else None
            if module is not None:
                key = (type(info.ns.dist).__name__, module.num_values(info.ns.dist))
                vars_by_values[key].extend(info.ns.scope.to_list())
        fragmented = [info for info in structure.nodes if info.shape == "fragmented"]
        kept = structure.__dict__["_dfa_exact_refusals"] = (by_reason, vars_by_values, fragmented)
    return kept


def _unsupported_reason(ns, kind: str) -> Optional[str]:
    """Why this backend cannot serve a node group (None if it can)."""
    if kind == "input":
        if len(ns.scope) > 1:
            return f"input nodes over {len(ns.scope)} variables (only single-variable input nodes are supported)"
        if distributions.lookup(ns.dist) is None:
            supported = ", ".join(t.__name__ for t in distributions.SUPPORTED)
            return f"input distribution {type(ns.dist).__name__} (supported: {supported})"
        return None
    ext = getattr(ns, "parameterization", None) if kind == "sum" else None
    if ext is not None:
        module = external_params.lookup(ext)
        if module is None:
            supported = ", ".join(t.__name__ for t in external_params.SUPPORTED)
            return f"sum nodes with {type(ext).__name__} external parameters (supported: {supported})"
        return module.refusal(ns)
    return None


def _count(k: int, noun: str) -> str:
    return f"{k} {noun}{'' if k == 1 else 's'}"


def _format_runs(runs: Sequence[Tuple[int, int]], max_runs: int = 8) -> str:
    parts = [str(a) if a == b else f"{a}..{b}" for a, b in runs[:max_runs]]
    if len(runs) > max_runs:
        parts.append("...")
    return "{" + ", ".join(parts) + "}"


def _format_vars(vs: Sequence[int]) -> str:
    return _format_runs(_runs(set(vs)))


def _format_big(x: int) -> str:
    return f"{x:,}" if x < 10 ** 9 else f"{float(x):.1e}"

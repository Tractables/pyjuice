"""
The interface every inference backend for constrained queries implements.

A backend serves some pairs of a constraint and a PC: :meth:`Backend.refusals` says why it cannot serve one (from
the constraint's capabilities and the PC's :class:`~pyjuice.constraints.structure.PCStructure` alone), and
:meth:`Backend.build` compiles one it can serve -- once, from the structure, so the result stays valid while the
PC's parameters change. A built backend answers the queries of the
:class:`~pyjuice.constraints.ConstrainedCircuit` that holds it; a query it does not serve raises
:class:`NotImplementedError`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Dict, List, Optional

import torch


class Backend(ABC):
    """
    An inference backend: what :func:`pyjuice.constraints.compile` built for one constraint and one PC.

    Options of a query that only some backends have (e.g. a numerical precision) are keyword arguments of its
    query methods, passed through by the :class:`~pyjuice.constraints.ConstrainedCircuit`. The circuit gives the
    queries their inputs in one form (see :mod:`pyjuice.constraints.evidence`): ``data`` [B, n] token ids and
    ``missing_mask`` [B, n] bool on ``data``'s device, ``targets`` None or a bool mask ([n] or [B, n]), and
    ``candidates`` None or [B, n, k] token ids (a view where shared; an id outside the vocabulary pads).
    """

    #: the constraint it serves (an instance's)
    constraint: Any
    #: the name ``pyjuice.constraints.compile(..., backend = name)`` selects it by
    name: ClassVar[str]
    #: whether its queries are exact (up to floating point)
    exact: ClassVar[bool]
    #: the options its decoders start from (:meth:`decoder`), under the caller's
    decoder_defaults: ClassVar[Dict[str, Any]] = {}

    @classmethod
    @abstractmethod
    def refusals(cls, constraint, structure) -> List[str]:
        """Every reason this backend cannot serve the constraint on a PC of this structure (empty if it can)."""

    @classmethod
    @abstractmethod
    def build(cls, constraint, pc, structure, report = None) -> "Backend":
        """Compile the pair (one :meth:`refusals` accepts) for queries; ``report``: None, or the compilation's
        progress to tell (:class:`~..compiler.Progress`)."""

    @abstractmethod
    def rebind(self, pc, structure) -> "Backend":
        """The same constraint on another PC whose structure equals this one's (parameters may differ)."""

    @abstractmethod
    def to(self, device) -> None:
        """Move everything compiled from the pair to ``device`` (the PC itself is moved by its circuit)."""

    def info(self) -> Dict[str, Any]:
        """A summary of what the backend compiled (merged into :meth:`ConstrainedCircuit.info`)."""
        return {}

    def marginal(self, data: torch.Tensor, missing_mask: torch.Tensor, **options) -> torch.Tensor:
        """``log p(C, e)`` for every sample (see :meth:`~pyjuice.constraints.ConstrainedCircuit.marginal`)."""
        raise NotImplementedError(f"The {self.name} backend does not serve `marginal`.")

    def conditional(self, data: torch.Tensor, missing_mask: torch.Tensor, targets: Optional[torch.Tensor] = None,
                    return_log_marginal: bool = False, candidates: Optional[torch.Tensor] = None, **options):
        """``log p(x_t = v | e, C)`` for every target, of every token or of the ``candidates`` (see
        :meth:`~pyjuice.constraints.ConstrainedCircuit.conditional`)."""
        raise NotImplementedError(f"The {self.name} backend does not serve `conditional`.")

    def sample(self, data: torch.Tensor, missing_mask: torch.Tensor, targets: Optional[torch.Tensor] = None, each: int = 1,
               mask_id: int = -1, **options) -> torch.Tensor:
        """
        Strings from ``p(x | e, C)`` (see :meth:`~pyjuice.constraints.ConstrainedCircuit.sample`): int64 [B * each, n],
        ``each`` of a row after another's, the missing variables that are targets drawn (None: all), the others
        ``mask_id``. This one draws them one after the other from the backend's conditionals.
        """
        from ..draws import in_turn
        wanted = missing_mask if targets is None else missing_mask & targets.to(missing_mask.device)
        return in_turn(lambda x, miss, asked: self.conditional(x, miss, asked, **options), data, missing_mask, wanted, each, mask_id, self.constraint.vocab_size)

    def external_inputs(self, inputs: Dict[str, Any]):
        """The per-sample inputs that a decoder's calls gave (``inputs``: keyword -> value, as ``pc(x, ...)`` takes them,
        see :meth:`~pyjuice.constraints.ConstrainedCircuit.decoder`), checked against the PC: what the backend's
        queries take as ``external``. Where the inputs leave positions free (marginalized under their weights whatever
        a query's data holds there, as a soft evidence's value mask does), it has ``free``: bool [batch or 1, n], which
        the decoder adds to every query's missing positions."""
        raise NotImplementedError(f"The {self.name} backend does not take per-sample inputs ({', '.join(inputs)}).")

    def begun_inputs(self, inputs: Dict[str, Any], tokens: bool = True, observes: bool = True):
        """:meth:`external_inputs`, whose work on the device is under way: what they are is certain once :meth:`settled_inputs` has returned them. A decoder reads the rest of its call between the two.
        ``tokens``: whether the call's query is about single tokens' probabilities; ``observes``: whether some may be observed."""
        return self.external_inputs(inputs)

    def settled_inputs(self, external, inputs: Dict[str, Any], states, query: Optional[str] = None, evidence = None, nothing: bool = False, args: tuple = ()):
        """What the queries take for ``external``, which :meth:`begun_inputs` has returned for ``inputs``: this, or another in its place. ``states``: of the automaton, where the rows' strings begin (int64, on the host; None: at its
        initial one), as the call's query is about to say too; ``query``: that one, the name of its method among those that a backend's decoder overrides (``"_marginal"``, ..; None: not known), with the ``evidence`` that it is given,
        ``(data, missing)`` (``nothing``: nothing is observed), and its ``args`` after that. It may be begun here; whatever is wrong with it, it says itself."""
        return external

    def decoder(self, cc, **options):
        """A decoding session over ``cc`` (see :meth:`~pyjuice.constraints.ConstrainedCircuit.decoder`): this one
        reuses nothing between queries; a backend that can returns its own
        :class:`~pyjuice.constraints.decoder.Decoder`."""
        from ..decoder import Decoder
        return Decoder(cc, **{**self.decoder_defaults, **options})

"""
The result of :func:`pyjuice.constraints.compile`: a PC under a constraint, ready for queries.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import torch

from .draws import request
from .inference.base import Backend
from .evidence import candidate_tensor, current_device, evidence, target_mask
from .language.base import Constraint
from .structure import PCStructure, analyze_structure


class ConstrainedCircuit:
    """
    A PC under a constraint: the PC, the constraint, the PC's structure, and the :class:`~.inference.base.Backend`
    compiled from the pair, which answers the queries -- its methods.

    Everything the backend compiled depends only on the constraint and the PC's STRUCTURE, never on parameter values
    or evidence, so it stays valid while the PC's parameters change (e.g. between training steps), whatever
    per-sample inputs its decoders' calls give (e.g. CoDD's soft evidence at every step), and wherever in a text its
    variables stand (their ``history``, see :meth:`decoder`).
    The PC itself is fixed: :attr:`pc` cannot be reassigned (:meth:`with_pc` puts the same constraint on another PC
    with the same structure), and it moves to another device together with the backend, through :meth:`to`. A PC
    moved on its own makes every query raise.

    Created by :func:`pyjuice.constraints.compile`; not meant to be constructed directly.

    :ivar pc: the PC queries run on
    :ivar constraint: the constraint
    :ivar structure: the PC's :class:`~pyjuice.constraints.structure.PCStructure`
    :ivar backend: the :class:`~.inference.base.Backend` that answers the queries (what it compiled, and its reports,
        are its own: e.g. ``cc.backend.num_states`` for the ``dfa_exact`` backend)
    :ivar compile_time_s: wall-clock seconds :func:`~pyjuice.constraints.compile` (or :meth:`with_pc`) took
    """

    def __init__(self, pc, constraint: Constraint, structure: PCStructure, backend: Backend, compile_time_s: float):
        self._pc = pc
        self._device = pc.params.device             # where the backend's tables live
        self.constraint = constraint
        self.structure = structure
        self.backend = backend
        self.compile_time_s = compile_time_s
        self._decoder = None                        # the open decoder (see `decoder`)

    @property
    def pc(self):
        """The PC queries run on (fixed; see the class docstring)."""
        return self._pc

    @property
    def n(self) -> int:
        """Number of positions: the PC's number of variables."""
        return self.structure.num_vars

    def _check_pc_unchanged(self):
        """Refuse a query on a PC that moved on its own (one attribute comparison per query)."""
        if self._pc.params.device != self._device:
            raise RuntimeError(f"The PC moved from {self._device} to {self._pc.params.device} on its own, but the "
                               f"constrained circuit's tables are still on {self._device}. Move both with "
                               f"`cc.to(device)`, or compile the constraint again.")

    def to(self, device) -> "ConstrainedCircuit":
        """
        Move the PC and everything compiled from the pair to ``device`` (in place, like
        :meth:`TensorCircuit.to`), and return this constrained circuit.

        :param device: an int ordinal, a string such as ``"cuda:1"`` or ``"cpu"``, or a ``torch.device``
        """
        self._pc.to(device)
        self._device = self._pc.params.device
        self.backend.to(self._device)
        return self

    def with_pc(self, pc) -> "ConstrainedCircuit":
        """
        The same constraint on another PC with the same structure (e.g. a drafter and a verifier, or a
        copy of the PC on another device). The structure analysis is checked by signature and reused, and the
        backend rebinds what it compiled from the constraint (see :meth:`~.inference.base.Backend.rebind`).

        :param pc: a compiled PC whose structure equals this one's (parameters may differ)
        :type pc: TensorCircuit
        """
        from .compiler import _check_pc
        from .errors import ConstraintCompileError

        t0 = time.perf_counter()
        _check_pc(pc)
        structure = analyze_structure(pc)
        if structure.signature != self.structure.signature:
            raise ConstraintCompileError("Cannot rebind the constrained circuit: the new PC's structure differs "
                                         "from the one the constraint was compiled against. Compile the "
                                         "constraint against the new PC with `pyjuice.constraints.compile` "
                                         "instead.")
        backend = self.backend.rebind(pc, structure)
        return ConstrainedCircuit(pc, self.constraint, structure, backend, compile_time_s = time.perf_counter() - t0)

    # ---------------------------------------------------------------------------------------------
    # Report
    # ---------------------------------------------------------------------------------------------

    def info(self) -> Dict[str, Any]:
        """A summary of the constrained circuit: its own entries, then the backend's (:meth:`Backend.info`)."""
        return dict(backend = self.backend.name, exact = self.backend.exact, n = self.n,
                    shape_counts = self.structure.shape_counts, compile_time_s = self.compile_time_s,
                    constraint = self.constraint.info(), **self.backend.info())

    def __repr__(self) -> str:
        return f"ConstrainedCircuit(n={self.n}, backend={self.backend!r})"

    # ---------------------------------------------------------------------------------------------
    # Queries
    # ---------------------------------------------------------------------------------------------

    def marginal(self, data: torch.Tensor, missing_mask: Optional[torch.Tensor] = None, *, mask_id: int = -1,
                 **options) -> torch.Tensor:
        """
        ``log p(C, e)`` for every sample: the log-probability that the PC generates a string that satisfies the
        constraint and agrees with the observed tokens.

        :param data: [B, n] token ids, or a prefix [B, L] (``L <= n``) whose later positions are missing; a token equal
            to ``mask_id`` is missing
        :type data: torch.Tensor

        :param missing_mask: None, [n] or [B, n]; True where a token is marginalized (as well as where ``data`` holds
            ``mask_id``)
        :type missing_mask: Optional[torch.Tensor]

        :param mask_id: the token id marking a missing position, never a real token (default -1)
        :type mask_id: int

        :param options: the backend's options (e.g. ``precision`` for ``dfa_exact``, see its ``marginal``)

        :returns: [B, number of root nodes], as :func:`pyjuice.queries.marginal`
        """
        self._check_pc_unchanged()
        data, missing = evidence(data, missing_mask, mask_id, self.n)
        with current_device(self._device):
            return self.backend.marginal(data, missing, **options)

    def conditional(self, data: torch.Tensor, missing_mask: Optional[torch.Tensor] = None,
                    targets: Optional[torch.Tensor] = None, return_log_marginal: bool = False, *, mask_id: int = -1,
                    candidates: Optional[torch.Tensor] = None, **options):
        """
        ``log p(x_t = v | e, C)``: the distribution of every target position's token given the observed tokens and the
        constraint, for every target (sample, position).

        :param data: [B, n] token ids, or a prefix [B, L] (``L <= n``) whose later positions are missing; a token equal
            to ``mask_id`` is missing
        :type data: torch.Tensor

        :param missing_mask: None, [n] or [B, n]; True where a token is marginalized (as well as where ``data`` holds
            ``mask_id``)
        :type missing_mask: Optional[torch.Tensor]

        :param targets: None (every missing position of every sample); a bool mask [n] or [B, n] of missing
            positions; or the positions themselves, [k] for every sample or [B, k] per sample (-1 pads)
        :type targets: Optional[torch.Tensor]

        :param return_log_marginal: also return ``log p(C, e)`` of every row's sample
        :type return_log_marginal: bool

        :param mask_id: the token id marking a missing position, never a real token (default -1)
        :type mask_id: int

        :param candidates: None (every token), or the tokens whose log-probabilities to return: [k] for every
            target, [B, k] for every target of sample ``b``, or [B, n, k] per sample and position; an id outside the
            vocabulary (-1) pads, and gets -inf. Exact, and cheaper than every token when ``k`` is small
        :type candidates: Optional[torch.Tensor]

        :param options: the backend's options (e.g. ``precision`` for ``dfa_exact``, see its ``conditional``)

        :returns: [number of targets, V] (or [number of targets, k] with ``candidates``), one row per target in the
            order ``dense[targets]`` lists them (sample by sample, positions in order), -inf rows where ``p(C, e) =
            0``; with ``return_log_marginal``, also [number of targets]
        """
        self._check_pc_unchanged()
        data, missing = evidence(data, missing_mask, mask_id, self.n)
        B = data.size(0)
        with current_device(self._device):
            return self.backend.conditional(data, missing, target_mask(targets, B, self.n),
                                            return_log_marginal = return_log_marginal,
                                            candidates = candidate_tensor(candidates, B, self.n), **options)

    def sample(self, data: Optional[torch.Tensor] = None, missing_mask: Optional[torch.Tensor] = None,
               targets: Optional[torch.Tensor] = None, *, num_samples: Optional[int] = None, mask_id: int = -1,
               **options) -> torch.Tensor:
        """
        Samples ``x ~ p(x | e, C)``: strings the PC generates, given that they satisfy the constraint and agree with the
        observed tokens::

            x = cc.sample(num_samples = 64)                             # no evidence, x ~ p(x | C): [64, n]
            x = cc.sample(data, missing_mask)                           # one for every row of the evidence: [B, n]
            x = cc.sample(prompts, num_samples = 16)                    # 16 for every row: [B, 16, n]
            x = cc.sample(prompts, targets = [t, t + 1])                # these two positions alone, drawn together

        Exact, up to floating point. The strings of a call are independent of each other; ``random.seed(s)`` (Python's
        ``random``) before it makes them again. The log-probability of a string ``x`` of a row is
        ``cc.marginal(x) - cc.marginal(data, missing_mask)``.

        Many strings are best asked for in one call, and many calls inside a :meth:`decoder`: what they draw from is made
        once.

        :param data: None (no evidence), [B, n] token ids, or a prefix [B, L] (``L <= n``) whose later positions are missing;
            a token equal to ``mask_id`` is missing
        :type data: Optional[torch.Tensor]

        :param missing_mask: None, [n] or [B, n]; True where a token is to be drawn, or summed over (as well as where
            ``data`` holds ``mask_id``)
        :type missing_mask: Optional[torch.Tensor]

        :param targets: None (every missing position is drawn), or the missing positions to draw, as :meth:`conditional`
            takes them: the others are summed over and hold ``mask_id`` in the answer, which some string that satisfies the
            constraint completes
        :type targets: Optional[torch.Tensor]

        :param num_samples: how many strings: in all without ``data``; with it, of every row (None: one)
        :type num_samples: Optional[int]

        :param mask_id: the token id marking a missing position, never a real token (default -1)
        :type mask_id: int

        :param options: the backend's options (e.g. ``precision`` for ``dfa_exact``, see its ``sample``)

        :returns: int64, on the PC's device: [num_samples, n] without ``data``, else [B, n], or [B, num_samples, n] where
            ``num_samples`` is given. Observed tokens are as they were. Where no string satisfies the constraint and agrees with
            a row's evidence (``p(C, e) = 0``), its missing positions hold ``mask_id``
        """
        self._check_pc_unchanged()
        data, missing_mask, each, shape = request(data, missing_mask, num_samples, mask_id, self.n)
        data, missing = evidence(data, missing_mask, mask_id, self.n)
        with current_device(self._device):
            out = self.backend.sample(data, missing, target_mask(targets, data.size(0), self.n), each, mask_id, **options)
        return out.to(self._device).view(shape)

    def decoder(self, **options):
        """
        A decoding session (:class:`~pyjuice.constraints.decoder.Decoder`), used as a context manager: inside it,
        ``decoder.marginal`` / ``decoder.conditional`` / ``decoder.sample`` answer as this circuit's queries do --
        same arguments, same results (to the bit at fp32-level precision; at an approximate one -- the ``dfa_exact``
        backend's "tf32" and "bf16", its conditionals' default -- within its error, the values a call reuses being
        rounded as the launches that computed them round) -- and a backend that can reuses between them what the
        evidence left unchanged::

            with cc.decoder() as decoder:
                for t in range(n):
                    logp = decoder.conditional(data[:, :t], targets = [t])

        Every call takes the whole evidence and computes its whole answer; the decoder compares the evidence with the
        previous call's. A call reuses work when every row continues a row of the previous call: it observes all that
        row observed, with the same tokens, and maybe more -- tokens appended, positions unmasked, beams reordered,
        duplicated or dropped, the batch size changed. A new row (a new prompt) or a token observed and then missing
        again makes the call compute everything, and so does another query on the circuit in between (allowed, inside
        the session or not) or another ``precision`` (the ``dfa_exact`` backend's marginals and conditionals default to
        different ones: a session mixing them reuses across them given a ``precision`` of its own). Each call compares
        its rows with the previous call's on the host (microseconds); when rows moved, it also copies the values it
        reuses to their rows' new places. The ``dfa_exact`` backend reuses values; a backend that cannot computes every
        call afresh.

        **What a call is told holds** until another call says otherwise: the evidence, the per-sample inputs, and
        ``history``, the text before the circuit's variables. So a call may leave out what has not changed, and a
        ``sample()`` goes on from the evidence of the call before it::

            with cc.decoder() as decoder:
                decoder.marginal(prompts)                       # log p(C, the prompts)
                x = decoder.sample()                            # strings that go on from the prompts
                y = decoder.sample(num_samples = 8)             # eight more for each

        Evidence is given whole: another call's replaces all of it. Where none was given, nothing is observed, and
        ``sample(num_samples = k)`` draws strings from ``p(x | C)``. A drawn token is evidence once a call gives it.

        **A text longer than the circuit.** Where the circuit's variables are a block of a text -- the next few tokens, drafted
        together --, ``history`` is the text before them: the constraint has read it when it comes to the block, which it
        starts anew, nothing of it observed. The same compiled circuit serves every block; every row's text may have a length
        of its own (a list of token sequences, or a tensor [B, L] in which ``mask_id`` is no token). The constraint holds for
        the text up to the block's end; where that need not be the text's end, let the automaton accept whatever it can still
        accept something after (its live states)::

            going_on = jc.DFA(V, dfa.token_class, dfa.delta, dfa.initial, dfa.live_states())
            cc = jc.compile(going_on, pc)
            with cc.decoder() as decoder:
                for _ in range(blocks):
                    given = network(texts)                                      # the parameters of the texts' next blocks
                    decoder.marginal(history = texts, sum_external_params = given)      # log p(C, nothing of the block yet)
                    draft = decoder.sample()                                    # a block for every text, given all of that
                    texts = [t + accepted(row) for t, row in zip(texts, draft.tolist())]

        The session is a :func:`pyjuice.fast_inference` scope: parameters must not change inside it, unless
        ``decoder.reset()`` follows (and no outer ``fast_inference`` scope is open) -- it forgets everything the
        session kept (reused values, the last call's evidence, what the scope kept), so the next call starts afresh.
        One decoder is open on a circuit at a time.

        **Generation with a language model** (Hugging Face ``generate``), weighted as Ctrl-G does: the LM's
        log-probabilities plus ``alpha * (log p(x_t = v | x_<t, C) - log p(x_t = v | x_<t))`` under the PC, the second
        term from the same PC under a constraint every string satisfies. The PC's positions are the generated tokens;
        ``generate`` hands the processor every row's tokens so far, beams already reordered, and the PC's vocabulary
        is the start of the LM's::

            from transformers import LogitsProcessor

            class ConstrainedProcessor(LogitsProcessor):
                def __init__(self, decoder, free, prompt_len, alpha = 1.0):
                    self.decoder, self.free, self.prompt_len, self.alpha = decoder, free, prompt_len, alpha

                def __call__(self, input_ids, scores):
                    x = input_ids[:, self.prompt_len:]                      # generated so far: positions 0 .. t-1
                    t = x.size(1)
                    c = self.decoder.conditional(x, targets = [t])          # log p(x_t = v | x_<t, C): [B, V]
                    u = self.free.conditional(x, targets = [t])             # log p(x_t = v | x_<t)
                    w = torch.where(torch.isneginf(c), c, c - u)            # -inf: v makes C impossible
                    w = torch.nn.functional.pad(w, (0, scores.size(1) - w.size(1)), value = -float("inf"))
                    return scores.log_softmax(dim = 1) + self.alpha * w

            free = jc.compile(jc.DFA.anything(V), pc)
            with cc.decoder() as decoder, free.decoder() as free_decoder:
                processor = ConstrainedProcessor(decoder, free_decoder, prompt.size(1))
                out = model.generate(prompt, max_new_tokens = cc.n, num_beams = 4, logits_processor = [processor])

        Dropping ``u`` (and ``free``) gives the plain product of the two models, at half the PC's cost. With
        ``candidates``, a query scores only the given tokens -- e.g. the LM's 64 likeliest (an id outside the PC's
        vocabulary gets -inf), in place of the four lines from ``c = ...``::

                    top = scores.topk(64, dim = 1).indices
                    c = self.decoder.conditional(x, targets = [t], candidates = top)        # [B, 64]
                    u = self.free.conditional(x, targets = [t], candidates = top)
                    w = torch.where(torch.isneginf(c), c, c - u)
                    w = torch.full_like(scores, -float("inf")).scatter(1, top, w)

        **Masked diffusion** (e.g. LLaDA): every step asks for every masked position at once; the rows come sample by
        sample, positions in order -- the order ``x == MASK`` selects them in::

            x = torch.full((B, cc.n), MASK, device = "cuda")
            with cc.decoder(mask_id = MASK) as decoder:
                for _ in range(cc.n):                                       # one position per step
                    masked = x == MASK
                    logp = torch.full((B, cc.n, V), -float("inf"), device = "cuda")
                    logp[masked] = decoder.conditional(x)                   # log p(x_i = v | the unmasked, C)
                    logp = logp + denoiser(x).log_softmax(dim = 2)
                    best, token = logp.max(dim = 2)
                    i = best.masked_fill(~masked, -float("inf")).argmax(dim = 1)   # the surest masked position
                    x[torch.arange(B), i] = token[torch.arange(B), i]

        Unmasking several positions in one step takes each from its own conditional, and together they may break the
        constraint; one position at a time (the next query is cheap) keeps every sample in it.

        **Per-sample inputs** -- the keyword arguments ``pc(x, ...)`` takes for the PC's layers: the soft evidence of
        ``SoftEvidenceCategorical`` input nodes (``categorical_evidence_logp``, with ``soft_evidence_cat_ids`` and
        ``soft_evidence_value_mask``) and the external tensors of ``BlockScale`` and ``LowRank`` sum nodes
        (``sum_external_params``) -- are given to any call, and every query from there on runs under them, as
        ``pc(x, ...)`` would::

            with cc.decoder() as decoder:
                logp = decoder.marginal(x, missing, categorical_evidence_logp = E)     # log p(C, x_observed) under E: [B or 1, n, V] log-weights
                logp_t = decoder.conditional(targets = [t])                            # log p(x_t = v | x_observed, C), under E still

        Of ``sum_external_params`` a call names the entries that change, all or some; the same tensors given again, not
        written to since, change nothing. Gates, and factors as a rule, are read when they are given. Soft evidence is read
        where it lies, and so may a batch's factors be by later calls (the weights they make would be most of what a session
        holds): keep them as they are until others are given. A session refuses to go on with one that was written to.
        Their batch is every query's (row ``b`` reads row ``b``) or 1 (every row reads the same). A token missing at a
        position with soft evidence takes the evidence's weights too: the constraint sees the same per-position
        distribution ``q(v) = p(v) w(v) / Z`` an observed token's value comes from; where a value mask is False, the
        position is marginalized under ``p(v) w(v)`` whatever ``x`` holds there (the library's ``log Z``).

        Low-rank sums over ONE variable's input nodes may range over slots for a sample's candidates (as the token codes
        of a Codpular HMM do) instead of tokens: ``soft_evidence_cat_ids`` [B or 1, variables, K] then says which token
        every slot stands for (-1: none, impossible under the constraint) -- the constraint, ``x``, ``candidates`` and
        the results are over tokens, however many slots the PC has::

            with cc.decoder() as decoder:                                                       # given[ns] = (A, B)
                logp = decoder.conditional(x[:, :t], targets = [t], candidates = ids,           # of x_t's K tokens
                                           sum_external_params = given, soft_evidence_cat_ids = ids)

        :param options: the session's settings: ``allow_param_copy``, ``allow_bf16_params`` and ``allow_cudagraph`` for the
            :func:`pyjuice.fast_inference` scope; any other keyword (e.g. ``mask_id``, ``precision``) is a default for every
            query, which a query's own keyword overrides. Each backend sets its own defaults.
        """
        self._check_pc_unchanged()
        return self.backend.decoder(self, **options)

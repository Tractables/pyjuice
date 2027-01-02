"""
Decoding sessions over a constrained circuit (:meth:`~pyjuice.constraints.ConstrainedCircuit.decoder`).

A :class:`Decoder` answers the circuit's queries -- ``marginal``, ``conditional``, ``sample``, with the same arguments
and the same results (at an approximate precision, within its error) -- inside a :func:`pyjuice.fast_inference` scope
it opens and closes::

    with cc.decoder() as decoder:
        for t in range(n):
            logp = decoder.conditional(data[:, :t], targets = [t])

A session REMEMBERS what its calls are told: the evidence, the circuit's per-sample inputs (:data:`EXTERNAL_INPUTS`) and the
text that comes before the circuit's variables (``history``) hold from the call that gives them on, until one gives others.
So a call may leave out what has not changed, and goes on from where the last one left the session::

    with cc.decoder() as decoder:                                   # a text that a circuit of n variables is about n tokens of
        while more:                                                 # at a time, each time under other parameters
            decoder.marginal(history = text, sum_external_params = given)
            block = decoder.sample()                                # given all of that
            text = torch.cat([text, block], dim = 1)

Every call computes its whole answer; nothing happens between calls. A backend's decoder may make a call cheaper by
reusing what its previous call computed where the evidence did not change -- :func:`match_rows` says, for every row
of a call, which row of the previous call it continues and what it newly observes. This class, every backend's by
default, reuses nothing. :meth:`Decoder.reset` forgets what a session kept: the next call starts afresh.
"""

from typing import Optional

import numpy as np
import torch
from numba import njit

from pyjuice.layer.parameterized_sum_layer import tensor_version, tensor_versions
from pyjuice.utils.fast_inference import fast_inference

from .c import front
from .draws import in_turn, number_of, request
from .evidence import candidate_tensor, current_device, evidence, nothing, target_mask, texts

#: the options of the :func:`pyjuice.fast_inference` scope a decoder opens; every other option is a query default
FAST_INFERENCE_OPTIONS = ("allow_param_copy", "allow_bf16_params", "allow_cudagraph")
#: the per-sample inputs that a decoder's calls take, as ``pc(x, ...)`` takes them (keyword arguments of the PC's
#: layers: sum layers' external parameters, input layers' soft evidence)
EXTERNAL_INPUTS = ("sum_external_params", "categorical_evidence_logp", "soft_evidence_cat_ids",
                   "soft_evidence_value_mask")

def match_rows(data: np.ndarray, missing: np.ndarray, previous_data: np.ndarray, previous_missing: np.ndarray):
    """
    For every row of a call's evidence (``data`` and ``missing``, [B, n], on the host), the row of the previous call's
    evidence ([B', n]) it continues -- one whose every observed position it still observes, with the same token -- and
    the positions it newly observes. A row continuing the previous row at its own index (left to right, any order, a
    sample's draws) costs ``O(n)``; any other, up to ``O(B' n)``.

    :returns: ``(parents, newly_observed)``: int64 [B], the previous row at the row's own index if it continues that
        one, else the first such previous row (-1: none -- a new row, or one that no longer observes a position it
        did), and bool [B, n] (all False on a row without a parent)
    """
    return _match_rows(np.ascontiguousarray(data, dtype = np.int64), np.ascontiguousarray(missing, dtype = bool),
                       np.ascontiguousarray(previous_data, dtype = np.int64),
                       np.ascontiguousarray(previous_missing, dtype = bool))


@njit(cache = True)
def _continues(data, missing, previous_data, previous_missing, b, p):
    for j in range(data.shape[1]):
        if not previous_missing[p, j] and (missing[b, j] or data[b, j] != previous_data[p, j]):
            return False
    return True


@njit(cache = True)
def _match_rows(data, missing, previous_data, previous_missing):
    B, n = data.shape
    Bp = previous_data.shape[0]
    parents = np.full(B, -1, dtype = np.int64)
    newly_observed = np.zeros((B, n), dtype = np.bool_)
    for b in range(B):
        if b < Bp and _continues(data, missing, previous_data, previous_missing, b, b):
            parents[b] = b
        else:
            for p in range(Bp):
                if _continues(data, missing, previous_data, previous_missing, b, p):
                    parents[b] = p
                    break
        p = parents[b]
        if p >= 0:
            for j in range(n):
                newly_observed[b, j] = previous_missing[p, j] and not missing[b, j]
    return parents, newly_observed


class Decoder:
    """
    A decoding session over a :class:`~pyjuice.constraints.ConstrainedCircuit`, made by
    :meth:`ConstrainedCircuit.decoder` and used as a context manager: its queries are the circuit's (same arguments,
    same results -- at an approximate precision, within its error), inside the :func:`pyjuice.fast_inference` scope it
    opens. Options given when it is made are defaults for every call, which a call's own keyword overrides. One decoder is open
    on a circuit at a time.

    What a call says holds until another one says otherwise (:meth:`_take`):

    * its EVIDENCE, ``data`` and ``missing_mask``, always the whole of it: a call without ``data`` is about the last one given --
      nothing observed where none was;
    * the per-sample INPUTS (:data:`EXTERNAL_INPUTS`): checked against the PC, and given to every call from there on as
      ``external`` (the backend's :meth:`~.inference.base.Backend.external_inputs`). Of ``sum_external_params`` the entries a call
      names change, the others stay. The same tensors again, not written to since, change nothing. A later call may read them where
      they are: until others are given, they are to stay as they are. Where torch can tell that one was written to, a call that would
      read it is refused;
    * ``history``, the text before the circuit's variables, which the constraint has read when it comes to them: the tokens
      [B, L] (``mask_id``: none), or a list of B texts of any lengths; a row for each of the evidence's, or one for all. It starts
      them over: nothing of them is observed until a call says so.

    A call whose evidence, inputs or history are refused leaves the session as it was. A backend's decoder reuses work between calls by overriding
    :meth:`_marginal`, :meth:`_conditional` and :meth:`_sample` (and setting :attr:`remembers`, to keep the last call's
    evidence for :meth:`_match_rows`); this one calls the backend's queries.
    """

    #: whether the decoder keeps its own copy of the last call's evidence (for :meth:`_match_rows`); a call's
    #: evidence then reaches its hooks on the host, where rows are matched, copied there once
    remembers = False

    def __init__(self, cc, **options):
        self.cc = cc
        told = [k for k in (*EXTERNAL_INPUTS, "history") if options.pop(k, None) is not None]
        if told:
            raise TypeError(f"{', '.join(f'`{k}`' for k in told)}: a decoder is opened with its settings alone; what its calls are about is "
                            f"given to a call, and holds from there on: `with cc.decoder() as decoder: decoder.marginal(..., {told[0]} = ...)`.")
        self._fast_inference = {k: options.pop(k) for k in FAST_INFERENCE_OPTIONS if k in options}
        self._defaults = options
        self._settings = {k: v for k, v in options.items() if k != "mask_id"}                                           # (the queries' own)
        self._scope = None                          # the open fast_inference scope
        self._used = False                          # a decoder is opened once
        self._previous = None                       # (data, missing) of the last call, when it remembers
        self._told = None                           # the evidence given last: (data, missing), canonical, never the caller's tensors
        self._inputs, self._seen = {}, {}           # the per-sample inputs given last, and their tensors, with their versions then (`_Noted`)
        self._watched = ()                          # ... the names of those that a later query may read where they lie (None: not yet known, `_note`)
        self._external = None                       # ... as the backend's queries take them
        self._read_again = False                    # ... whether the next call reads them anew (after a `reset`)
        self._place = cc.backend                    # the backend that answers (`_backend_for`)
        self._history = None                        # the text before the variables (`_Texts`)

    def __enter__(self) -> "Decoder":
        if self._used:
            raise RuntimeError("A decoder is opened once; make another with `cc.decoder()`.")
        if self.cc._decoder is not None:
            raise RuntimeError("This constrained circuit already has an open decoder; close it first.")
        self._used = True
        self._scope = self._open_scope()
        self.cc._decoder = self
        return self

    def __exit__(self, *exc) -> bool:
        try:
            self._scope.close()
        finally:
            self._scope, self._previous, self._told, self._history = None, None, None, None
            self.cc._decoder = None
        return False

    def reset(self, keep_external_params: bool = True) -> None:
        """
        Forget what the session kept between calls: the next call computes its whole answer, as the first call of a
        new decoder would. The values a backend's decoder reuses, the evidence and the ``history`` are dropped, and the
        session's :func:`pyjuice.fast_inference` scope is closed and opened
        again: what it kept -- parameter copies, input-independent values, token tables -- is computed again, from
        the parameters as they are now (a session inside another ``fast_inference`` scope: that scope keeps them
        until it exits). The decoder stays open.

        :param keep_external_params: whether the per-sample inputs stay the session's, all of them; False: it has none until a
            call gives some
        """
        if self._scope is None:
            raise RuntimeError("Use the decoder inside its `with` block: `with cc.decoder() as decoder: ...`.")
        if not keep_external_params and self._external is not None:
            self._inputs, self._seen, self._watched = {}, {}, ()
            self._change_inputs(None)
        self._forget()
        self._previous = self._told = self._history = None
        self._read_again = True
        try:
            self._scope.close()
        finally:
            self._scope = self._open_scope()

    def _open_scope(self) -> "_Scope":
        return _Scope(self._fast_inference)

    # ---------------------------------------------------------------------------------------------
    # Queries
    # ---------------------------------------------------------------------------------------------

    def marginal(self, data: Optional[torch.Tensor] = None, missing_mask: Optional[torch.Tensor] = None, *, history = None,
                 mask_id: Optional[int] = None, **options) -> torch.Tensor:
        """``log p(C, e)`` for every sample, as :meth:`ConstrainedCircuit.marginal` (``mask_id``: None for the
        decoder's default, -1 unless it was made with another): that the circuit generates a string which agrees with the
        observed tokens and, after the ``history``, satisfies the constraint. ``data``, ``history`` and the per-sample inputs among
        the ``options``: the session's from here on (see the class); without ``data``, of the evidence it has."""
        data, missing, options, _, out = self._take(data, missing_mask, history, mask_id, options, "_marginal")
        try:
            if out is None:
                with current_device(self.cc._device):
                    out = self._ask("_marginal", data, missing, **options)
        finally:
            self._note()
        self._remember(data, missing)
        return out

    def conditional(self, data: Optional[torch.Tensor] = None, missing_mask: Optional[torch.Tensor] = None,
                    targets: Optional[torch.Tensor] = None, return_log_marginal: bool = False, *, history = None,
                    mask_id: Optional[int] = None, candidates: Optional[torch.Tensor] = None, **options):
        """``log p(x_t = v | e, C)`` for every target, as :meth:`ConstrainedCircuit.conditional` (``mask_id``: None
        for the decoder's default, -1 unless it was made with another); what holds from here on: as :meth:`marginal`'s."""
        n = self.cc.n
        data, missing, options, asked, out = self._take(data, missing_mask, history, mask_id, options, "_conditional",
                                                        lambda B: (target_mask(targets, B, n), return_log_marginal, candidate_tensor(candidates, B, n)))
        try:
            if out is None:
                with current_device(self.cc._device):
                    out = self._ask("_conditional", data, missing, *asked, **options)
        finally:
            self._note()
        self._remember(data, missing)
        return out

    def sample(self, data: Optional[torch.Tensor] = None, missing_mask: Optional[torch.Tensor] = None,
               targets: Optional[torch.Tensor] = None, *, num_samples: Optional[int] = None, history = None,
               mask_id: Optional[int] = None, **options) -> torch.Tensor:
        """
        Samples ``x ~ p(x | e, C)``, as :meth:`ConstrainedCircuit.sample` (``mask_id``: None for the decoder's default, -1
        unless it was made with another). What the session knows of the evidence is used, and kept, as by its other queries;
        a drawn token is none of the evidence until a later call says so::

            with cc.decoder() as decoder:
                x = decoder.sample(prompts)                             # a whole string of every row
                more = decoder.sample(num_samples = 8)                  # eight more, given the same prompts
                block = decoder.sample(targets = range(p, p + 4))       # the next four tokens alone

        Without ``data`` the strings go on from the evidence the session has, and after its ``history``: one for every row of
        these, or ``num_samples``. Where it has neither, the call begins from nothing: ``num_samples`` strings in all, or one
        under each sample of the session's per-sample inputs. What holds from here on: as :meth:`marginal`'s.
        """
        begins = data is None and history is None and self._told is None and self._history is None
        mask_id = self._defaults.get("mask_id", -1) if mask_id is None else mask_id
        data, missing, options, _, out = self._take(data, missing_mask, history, mask_id, options, "_sample" if targets is None and num_samples is None else None, lambda B: (None, 1, mask_id))
        try:
            if out is not None:
                return out
            if begins:
                data, _, each, shape = request(None, None, num_samples, mask_id, self.cc.n, None if self._external is None else self._external.batch)
                missing = torch.ones(data.shape, dtype = torch.bool)
            else:
                each = number_of(num_samples)
                shape = (data.size(0), self.cc.n) if num_samples is None else (data.size(0), each, self.cc.n)
            with current_device(self.cc._device):
                out = self._ask("_sample", data, missing, target_mask(targets, data.size(0), self.cc.n), each, mask_id, **options)
        finally:
            self._note()
        return out if out.device == self.cc._device and out.shape == shape else out.to(self.cc._device).view(shape)

    # ---------------------------------------------------------------------------------------------
    # What a backend's decoder overrides
    # ---------------------------------------------------------------------------------------------

    def _marginal(self, data: torch.Tensor, missing: torch.Tensor, **options) -> torch.Tensor:
        """The marginal of the canonical evidence (see :mod:`pyjuice.constraints.evidence`)."""
        return self.cc.backend.marginal(data, missing, **options)

    def _conditional(self, data: torch.Tensor, missing: torch.Tensor, targets: Optional[torch.Tensor],
                     return_log_marginal: bool, candidates: Optional[torch.Tensor], **options):
        """The conditionals of the canonical evidence, targets and candidates (see
        :mod:`pyjuice.constraints.evidence`)."""
        return self.cc.backend.conditional(data, missing, targets, return_log_marginal = return_log_marginal,
                                           candidates = candidates, **options)

    def _sample(self, data: torch.Tensor, missing: torch.Tensor, targets: Optional[torch.Tensor], each: int,
                mask_id: int, **options) -> torch.Tensor:
        """Strings int64 [B * each, n] given the canonical evidence, as :meth:`~.inference.base.Backend.sample`'s: here one
        variable after the other, by the session's own conditionals."""
        wanted = missing if targets is None else missing & targets.to(missing.device)

        def ask(x, miss, asked):
            out = self._conditional(x, miss, asked, False, None, **options)
            self._remember(x.clone(), miss.clone())                     # (it goes on with these)
            return out
        inputs = 1 if self._external is None else self._external.batch
        return in_turn(ask, data, missing, wanted, each, mask_id, self.cc.constraint.vocab_size, rows_apart = inputs > 1)

    def _forget(self):
        """Drop what the decoder kept for its next call (:meth:`reset`): this one keeps nothing."""

    def _change_inputs(self, external):
        """The session's per-sample inputs are ``external`` from here on (None: it has none): nothing counts any more that was
        made under those before."""
        self._forget()
        self._external = external

    def _begun(self, query: str, data: torch.Tensor, args: tuple, options: dict):
        """The answer of a ``query`` about ``data`` with ``args`` and ``options``, if the backend has begun it with the session's inputs (:meth:`~.inference.base.Backend.settled_inputs`), or None: it is to be asked."""

    def _backend_for(self, history: bool):
        """The backend that answers the session's questions, and reads its per-sample inputs, after a ``history`` (False: without one)."""
        return self.cc.backend

    def _change_place(self, backend):
        """The session's questions are ``backend``'s from here on (:meth:`_backend_for`): another's than those before."""

    def _elsewhere(self, query: str, data: torch.Tensor, missing: torch.Tensor, *args, **options):
        """A query (the name of its method) whose rows go on from the automaton's states after :attr:`_history`, a row for each, or
        one for all."""
        raise NotImplementedError(f"The {self.cc.backend.name} backend does not take `history`.")

    def _match_rows(self, data: torch.Tensor, missing: torch.Tensor):
        """:func:`match_rows` of a call's evidence (on the host) against the last call's; None before the first
        call."""
        if self._previous is None:
            return None
        return match_rows(data.numpy(), missing.numpy(), *self._previous)

    # ---------------------------------------------------------------------------------------------

    def _take(self, data, missing_mask, history, mask_id: Optional[int], options: dict, query: Optional[str] = None, args = lambda B: ()) -> tuple:
        """
        ``(data, missing, options, args, out)`` of a call: the evidence it is about, canonical (:func:`~pyjuice.constraints.evidence.evidence`;
        on the host if the decoder remembers it), the ``options`` of its query, the decoder's among them, what this takes after the evidence, and its answer, if it was begun (:meth:`_begun`; else None). What it says is the
        session's from here on: all of it, once all of it is checked. ``query``: the name of its method, which a backend may begin with while it takes the per-sample inputs (None: it is not to); ``args(B)``: what it takes, for evidence of B rows.
        """
        if self._scope is None:
            raise RuntimeError("Use the decoder inside its `with` block: `with cc.decoder() as decoder: ...`.")
        self.cc._check_pc_unchanged()
        self._note()                                                    # (nothing to note but after a call that was interrupted)
        mask_id = self._defaults.get("mask_id", -1) if mask_id is None else mask_id
        given = {k: options.pop(k) for k in EXTERNAL_INPUTS if k in options} if options else {}
        if data is not None and history is None and not given and not self._read_again:                                                      # (another evidence and nothing else, as a rule)
            told = self._evidence(data, missing_mask, mask_id)
            B = told[0].size(0)
            if self._history is None or self._history.states.size in (1, B):                                                                # (else: what is wrong is said below)
                self._refuse_stale()
                missing = self._free(told[1], self._external)
                self._told = told
                return told[0], missing, self._options(options), args(B), None
        if data is None and missing_mask is not None:
            raise TypeError("`missing_mask` without `data`: a call gives the whole evidence, or none (the session's holds).")
        inputs = self._others_than_before(given) if given else None
        if inputs is None and self._read_again:                         # (after a `reset`: all of them are read again)
            self._refuse_written(self._seen)
        elif inputs is None:
            self._refuse_stale()
        place = self._backend_for(history is not None or self._history is not None)
        if place is not self._place and inputs is None and self._inputs:                                    # (another backend's: it reads the inputs in its own way)
            self._refuse_written(self._seen)
            inputs = self._inputs
        external = self._external if inputs is None else place.begun_inputs(inputs, query == "_conditional", data is not None or history is None and self._told is not None)                                     # (the device is at them while the rest is read)
        told = self._told if data is None and history is None else None if data is None else self._evidence(data, missing_mask, mask_id)
        begins = self._history if history is None else self._read(history, mask_id)
        texts1, samples = 1 if begins is None else begins.states.size, 1 if external is None else external.batch
        B = max(texts1, samples) if told is None else told[0].size(0)
        if texts1 not in (1, B) or told is None and samples not in (1, B):                                  # (inputs of another batch than the evidence's: the query says so)
            raise ValueError(f"`history` has {texts1} rows, " + (f"the evidence {B}" if told is not None else f"the per-sample inputs are of {samples} samples") + ": it must have as many, or one for all.")
        seen = None if inputs is None else {k: _Noted(v) if k in given and given[k] is not None else self._seen[k] for k, v in inputs.items()}
        about, asked, wrong = nothing(B, self.cc.n, mask_id) if told is None else told, None, None
        try:
            asked = args(B)
        except Exception as e:                                          # (what the query is given else is no matter of the session's: it has the rest from here on)
            wrong, query = e, None
        if inputs is not None:
            external = place.settled_inputs(external, inputs, None if begins is None else begins.states, query, about, told is None, asked)
        missing = about[1] if told is None else self._free(told[1], external)                                # (nothing is observed: nothing is marked twice)
        # it is the session's from here on
        if place is not self._place:
            self._previous = None
            self._change_place(place)
        if inputs is not None:
            self._change_inputs(external)
            self._previous, self._inputs, self._seen = None, inputs, seen
            self._watched = None                                        # (`_note` reads their versions, at the call's end)
        self._read_again = False
        self._told, self._history = told, begins
        if wrong is not None:
            self._note()
            raise wrong
        options = self._options(options)
        return about[0], missing, options, asked, None if inputs is None or query is None else self._begun(query, about[0], asked, options)

    def _options(self, options: dict) -> dict:
        """The options of a query: the call's, the decoder's, and its per-sample inputs."""
        options = {**self._settings, **options}
        if self._external is not None:
            options["external"] = self._external
        return options

    def _ask(self, query: str, data: torch.Tensor, missing: torch.Tensor, *args, **options):
        """The answer of a query of the decoder's (the name of its method), after the session's ``history``."""
        return getattr(self, query)(data, missing, *args, **options) if self._history is None else self._elsewhere(query, data, missing, *args, **options)

    def _evidence(self, data, missing_mask, mask_id: int) -> tuple:
        """The evidence of a call (:func:`~pyjuice.constraints.evidence.evidence`), on the host if the decoder remembers it, never
        the caller's tensors."""
        native = front() if self.remembers else None
        found = None if native is None else native.evidence(data, missing_mask, mask_id, self.cc.n)
        if found is not None:
            return found
        given = data if type(data) is torch.Tensor else torch.as_tensor(data)
        if self.remembers:
            given = given.cpu()
            missing_mask = None if missing_mask is None else (missing_mask if type(missing_mask) is torch.Tensor else torch.as_tensor(missing_mask)).cpu()
        data, missing = evidence(given, missing_mask, mask_id, self.cc.n)
        return data.clone() if data is given else data, missing

    @staticmethod
    def _free(missing: torch.Tensor, external) -> torch.Tensor:
        """The positions a query marginalizes: those ``missing``, and those that the per-sample inputs leave free (``free``,
        see :meth:`~.inference.base.Backend.external_inputs`), whatever ``data`` holds there."""
        free = getattr(external, "free", None)
        if free is None or free.size(0) not in (1, missing.size(0)):         # (a wrong batch: the query says so)
            return missing
        host = getattr(external, "free_host", None)
        free = torch.from_numpy(host) if host is not None and missing.device.type == "cpu" else free.to(missing.device)
        if (missing & free).any():
            raise ValueError("Positions marked missing are left free by the decoder's per-sample inputs too (a soft "
                             "evidence's `soft_evidence_value_mask` False there): a missing token contributes 1 "
                             "whatever its weights, as in `pc(x, missing_mask = ...)`, a free one the sum of its "
                             "weights -- mark each position one way.")
        return missing | free

    def _read(self, history, mask_id: int) -> "_Texts":
        """What :attr:`_history` is after a call gives ``history``: every row's text, and the automaton's state after it -- read on from
        the last one's where that is how it begins."""
        automaton, reader, was = getattr(self.cc.backend, "automaton", None), getattr(self.cc.backend, "reader", None), self._history
        if automaton is None:
            raise NotImplementedError(f"The {self.cc.backend.name} backend does not take `history`.")
        if reader is not None and type(history) is list:
            kept = reader.read(history, None if was is None or was.mask_id != mask_id else was.kept, mask_id)
            if kept is not None:
                return _Texts.of_kept(kept, mask_id)
        now = _Texts.of_lists(history, mask_id, was, automaton.initial) if isinstance(history, (list, tuple)) else None
        if now is None:
            now = _Texts.of(history, mask_id, was, automaton.initial)
        automaton._read(now.tokens, now.first, now.ptr[1:], now.states)
        return now

    def _others_than_before(self, given: dict) -> Optional[dict]:
        """All of the session's per-sample inputs with those that a call gives (of ``sum_external_params`` the entries it names), or
        None: it gives none, or what the session has: the same tensors, not written to since."""
        given = {k: v for k, v in given.items() if v is not None}
        if not self._seen:
            return given or None
        was, now = self._inputs.get("sum_external_params"), given.get("sum_external_params")
        if isinstance(now, dict) and not now:                           # (it names none: the backend says what is wrong)
            return given
        if all(k in self._seen and self._seen[k].again(v) for k, v in given.items()):
            return None
        if isinstance(was, dict) and isinstance(now, dict) and list(was) != list(now) and not was.keys() <= now.keys():                       # (in the same order, as a rule)
            self._refuse_written(["sum_external_params"], but = now)
            given["sum_external_params"] = {**was, **now}
        self._refuse_written([k for k in self._seen if k not in given])
        return {**self._inputs, **given}

    def _in_place(self) -> list:
        """The per-sample inputs whose tensors a query may read where they are, after the call that gave them: all but the sums', unless what the backend has made of these leaves some of it to a later question (``holds_all``
        of what its queries take)."""
        return [k for k in self._seen if k != "sum_external_params" or not getattr(self._external, "holds_all", True)]

    def _refuse_written(self, names, but = ()):
        """Raise where a tensor of the per-sample inputs ``names`` that the session goes on with (their entries, ``but`` some) was written to since it was given."""
        for name in names:
            if self._seen[name].written(but):
                raise RuntimeError(f"`{name}` was written to in place since the session was given it: it reads the tensors where they are, and what it keeps "
                                   f"was made with what they held. Give them again (`{name}` of a call), or give the session a copy.")

    def _refuse_stale(self):
        """:meth:`_refuse_written`, of what the query to come may read."""
        for name in self._watched:
            if self._seen[name].written():
                return self._refuse_written(self._in_place())           # (by now it may not read it any more)

    def _note(self):
        """Note the versions of the tensors that a call gave, once its query is launched: they are those of the call's beginning, and
        the device is at work meanwhile."""
        if self._watched is None:
            for noted in self._seen.values():
                noted.note()
            self._watched = self._in_place()

    def _remember(self, data: torch.Tensor, missing: torch.Tensor):
        """Keep the evidence of a call for the next one's rows: tensors of the session's own, which nobody writes to."""
        if self.remembers:
            self._previous = data.numpy(), missing.numpy()


class _Scope:
    """An open :func:`pyjuice.fast_inference` scope, until it is closed (once)."""
    __slots__ = ("_of",)

    def __init__(self, options: dict):
        of = fast_inference(**options)
        of.__enter__()
        self._of = of

    def close(self):
        of, self._of = self._of, None
        if of is not None:
            of.__exit__(None, None, None)


def _tensors(value) -> tuple:
    return value if type(value) is tuple else tuple(value) if isinstance(value, (tuple, list)) else (value,)


class _Noted:
    """A per-sample input as a call gave it (``value``), and the ``versions`` its tensors had then, entry by entry (None: one that has none to tell a write by);
    these are :meth:`note`'s, and none of its tensors was written to until then."""
    __slots__ = ("value", "entries", "versions")

    def __init__(self, value):
        self.value, self.entries, self.versions = dict(value) if isinstance(value, dict) else value, (), ()

    def note(self):
        """Read the versions, if they are not yet known."""
        if self.versions:
            return
        self.entries, native = tuple(self.value.values()) if isinstance(self.value, dict) else (self.value,), front()
        versions = None if native is None else native.note(self.entries)
        self.versions = tensor_versions(self.entries) if versions is None else versions

    def _notes(self, names = None, but = ()):
        """``(tensor, version)`` of the entries ``names`` (None: of all, ``but`` some)."""
        at, versions = 0, self.versions if isinstance(self.versions, (list, tuple)) else self.versions.list()
        for k, v in self.value.items() if isinstance(self.value, dict) else ((None, self.value),):
            ts = _tensors(v)
            if (names is None or k in names) and k not in but:
                yield from zip(ts, versions[at:at + len(ts)])
            at += len(ts)

    def again(self, value) -> bool:
        """Whether ``value`` is this, or of several entries some: the very tensors, whose versions tell that nothing was written to them since."""
        mine, parts = self.value, isinstance(value, dict)
        if parts != isinstance(mine, dict):
            return False
        for k, v in value.items() if parts else ((None, value),):
            if parts and k not in mine:
                return False
            given, had = _tensors(v), _tensors(mine[k] if parts else mine)
            if len(given) != len(had) or not all(t is u for t, u in zip(given, had)):
                return False
        return all(version is not None and tensor_version(t) == version for t, version in self._notes(value if parts else None))

    def written(self, but = ()) -> bool:
        """Whether one of its tensors (of all entries, ``but`` some) is known to have been written to since."""
        if not but:                                                     # (all of them in one call)
            if not self.versions:                                       # (not yet noted: no)
                return False
            native = front()
            same = None if native is None else native.unwritten(self.entries, self.versions)
            if same is not None:
                return not same
        return any(version is not None and tensor_version(t) != version for t, version in self._notes(but = but))


class _Texts:
    """The texts before a session's variables, a row each: the automaton's ``states`` after them (int64), and what the next call's are compared with -- ``rows``, copies of the lists they came as, or None
    and ``tokens``, all of them one after the other, row ``i``'s up to ``ptr[i + 1]``. Until they are read: row ``i`` from ``first[i]`` on, ``states`` the one it is at there.
    Or ``kept``, what ``Reader.read`` of ``c/front.cpp`` returned for lists that it could read."""
    __slots__ = ("_rows", "mask_id", "tokens", "ptr", "first", "states", "kept")

    def __init__(self, rows, mask_id: int, tokens: np.ndarray, ptr: np.ndarray, first: np.ndarray, states: np.ndarray):
        self._rows, self.mask_id, self.tokens, self.ptr, self.first, self.states, self.kept = rows, mask_id, tokens, ptr, first, states, None

    @staticmethod
    def of_kept(kept: tuple, mask_id: int) -> "_Texts":
        out = _Texts(None, mask_id, None, None, None, kept[2])
        out.kept = kept
        return out

    @property
    def rows(self) -> Optional[list]:
        if self._rows is None and self.kept is not None:
            self._rows = [row[:k] for row, k in zip(*self.kept[:2])]
        return self._rows

    @staticmethod
    def of(history, mask_id: int, was: Optional["_Texts"], initial: int) -> "_Texts":
        """Of any form (:func:`~pyjuice.constraints.evidence.texts`)."""
        tokens, ptr = texts(history, mask_id)
        states, first = np.full(ptr.size - 1, initial, dtype = np.int64), ptr[:-1].copy()
        if was is not None and was.rows is None and was.states.size == states.size:
            _same_texts(was.tokens, was.ptr, was.states, tokens, ptr, first, states)
        return _Texts(None, mask_id, tokens, ptr, first, states)

    @staticmethod
    def of_lists(history, mask_id: int, was: Optional["_Texts"], initial: int) -> Optional["_Texts"]:
        """Of lists that are nothing but tokens, else None. They are compared as lists: a text that goes on has the objects of the last one's, which costs a tenth of making an array of them."""
        if not history or not all(type(row) is list for row in history):
            return None
        had = was.rows if was is not None and was.rows is not None and was.mask_id == mask_id and len(was.rows) == len(history) else None
        states, new, ptr = [initial] * len(history), [], [0]
        for i, row in enumerate(history):
            if had is not None and row[:len(had[i])] == had[i]:
                new += row[len(had[i]):]
                states[i] = was.states[i]
            else:
                new += row
            ptr.append(len(new))
        tokens = np.array(new) if new else np.zeros(0, dtype = np.int64)
        if tokens.ndim != 1 or tokens.dtype.kind not in "iu" or (tokens == mask_id).any():
            return None
        ptr = np.array(ptr, dtype = np.int64)
        return _Texts([row[:] for row in history], mask_id, tokens.astype(np.int64, copy = False), ptr, ptr[:-1], np.array(states, dtype = np.int64))


@njit(cache = True)
def _same_texts(tokens0, ptr0, states0, tokens, ptr, first, states):
    """Where row ``i``'s text ``tokens[ptr[i] .. ptr[i + 1]]`` begins with all of the last one's: it is read on from there (``first[i]``), from the state after that (``states[i]``)."""
    for i in range(states.size):
        size = ptr0[i + 1] - ptr0[i]
        if size <= ptr[i + 1] - ptr[i] and np.array_equal(tokens0[ptr0[i]:ptr0[i + 1]], tokens[ptr[i]:ptr[i] + size]):
            first[i], states[i] = ptr[i] + size, states0[i]

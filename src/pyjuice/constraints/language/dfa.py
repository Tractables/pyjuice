"""
Deterministic finite automata over token classes.

A :class:`DFA` reads token ids. Most states treat most tokens identically, so transitions are stored
over TOKEN CLASSES rather than tokens:

* ``token_class[v]``  -- the class of token ``v`` (``int64[vocab_size]``, values in ``[0, C)``);
* ``delta[q, c]``     -- the successor of state ``q`` on any token of class ``c`` (``int64[K, C]``);
* ``initial``, ``accept[q]``.

Tokens share a class exactly when they lead to the same successor from every state (the constructor
merges identical columns of ``delta``), so the representation is as small as the automaton allows: a
keyword DFA has one class per keyword token plus "everything else". The DFA is complete: every
``(q, c)`` has a successor, with rejection represented by an explicit dead state.

The DFA has every optional capability of :class:`~pyjuice.constraints.language.base.Constraint`: an exact
:class:`DFAMatcher`, ``wmc`` and ``sample`` under factorised weights (a forward pass over positions),
and ``automaton`` (itself).

Two DFAs are ``==`` when their tables are identical. Use :meth:`DFA.minimize` (canonical: minimal,
with states and classes renumbered deterministically) or :meth:`DFA.equivalent` to compare languages.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import torch

from .backend.dfa import _class_order, _column_classes, bfs_order, hopcroft, product_bfs, reached_moves, renumbered, states_after
from .base import Constraint, Matcher, Tokens, _as_tokens


class DFA(Constraint):
    """
    A complete DFA over token classes.

    :param vocab_size: size of the token vocabulary
    :type vocab_size: int

    :param token_class: class of every token, size [vocab_size]
    :type token_class: Union[torch.Tensor, Sequence[int]]

    :param delta: successor of every (state, class), size [num_states, num_classes]
    :type delta: Union[torch.Tensor, Sequence[Sequence[int]]]

    :param initial: the initial state
    :type initial: int

    :param accept: accepting states, as a bool mask of size [num_states] or a collection of state ids
    :type accept: Union[torch.Tensor, Iterable[int]]
    """

    def __init__(self, vocab_size: int, token_class, delta, initial: int, accept):
        super().__init__(vocab_size)
        token_class = torch.as_tensor(token_class, dtype = torch.long).cpu()
        delta = torch.as_tensor(delta, dtype = torch.long).cpu()
        if token_class.shape != (vocab_size,):
            raise ValueError(f"`token_class` must have shape [{vocab_size}], got {tuple(token_class.shape)}.")
        if delta.dim() != 2 or delta.size(0) < 1:
            raise ValueError(f"`delta` must be [num_states, num_classes], got {tuple(delta.shape)}.")
        K, C = delta.shape
        order, table = _class_order(token_class.numpy(), C), delta.numpy()  # (no thread team for a look at each)
        if order < 0:
            raise ValueError(f"`token_class` values must lie in [0, {C}).")
        if table.min() < 0 or table.max() >= K:
            raise ValueError(f"`delta` successors must lie in [0, {K}) (the DFA must be complete).")
        if not 0 <= int(initial) < K:
            raise ValueError(f"`initial` must lie in [0, {K}), got {initial}.")
        if isinstance(accept, torch.Tensor) and accept.dtype == torch.bool:
            accept = accept.cpu()
            if accept.shape != (K,):
                raise ValueError(f"`accept` mask must have shape [{K}], got {tuple(accept.shape)}.")
        else:
            ids = torch.as_tensor(sorted(set(int(q) for q in accept)), dtype = torch.long)
            if ids.numel() > 0 and (ids.min() < 0 or ids.max() >= K):
                raise ValueError(f"Accepting state ids must lie in [0, {K}).")
            mask = torch.zeros(K, dtype = torch.bool)
            mask[ids] = True
            accept = mask

        self._token_class, self._table = _compress_classes(token_class, delta, order > 0)
        self._initial = int(initial)
        self._accept = accept.clone()
        self._live = None              # [K] bool: an accepting state is reachable
        self._accept_in = None         # list: _accept_in[r][q] = acceptance reachable in exactly r steps
        self._device_tables = {}

    @classmethod
    def _of_classes(cls, vocab_size: int, token_class: torch.Tensor, delta: torch.Tensor, initial: int,
                    accept: torch.Tensor) -> "DFA":
        """A DFA of tables the constructor would keep as they are: complete, its classes numbered by their smallest token,
        no two columns the same; the tables are its own. ``delta`` may be one to come (``dense`` makes it, first read; it knows its ``rows`` and
        ``classes``), a large token automaton's."""
        out = cls.__new__(cls)
        Constraint.__init__(out, vocab_size)
        out._token_class, out._table, out._initial, out._accept = token_class, delta, initial, accept
        out._live, out._accept_in, out._device_tables = None, None, {}
        return out

    def _from(self, state: int) -> "DFA":
        """The strings it accepts from ``state`` on: the same tables, not looked at again."""
        out = self._of_classes(self._vocab_size, self._token_class, self._table, state, self._accept)
        out._live, out._accept_in, out._device_tables = self._live, self._accept_in, self._device_tables
        return out

    @classmethod
    def _of_numbered_classes(cls, vocab_size: int, token_class: torch.Tensor, delta: torch.Tensor, initial: int,
                             accept: torch.Tensor) -> "DFA":
        """:meth:`_of_classes` of classes numbered by their smallest token, none of them empty, whose columns may repeat
        (a look at the vocabulary only if they do)."""
        table = delta.numpy()
        group, first = _column_classes(table)
        if first.size < table.shape[1]:
            token_class = torch.from_numpy(group[token_class.numpy()])
            delta = torch.from_numpy(np.ascontiguousarray(table[:, first]))
        return cls._of_classes(vocab_size, token_class, delta, initial, accept)

    # ---------------------------------------------------------------------------------------------
    # Tables
    # ---------------------------------------------------------------------------------------------

    @property
    def num_states(self) -> int:
        table = self._table
        return table.size(0) if isinstance(table, torch.Tensor) else table.rows

    @property
    def num_classes(self) -> int:
        table = self._table
        return table.size(1) if isinstance(table, torch.Tensor) else table.classes

    @property
    def initial(self) -> int:
        return self._initial

    @property
    def accept(self) -> torch.Tensor:
        return self._accept.clone()

    @property
    def token_class(self) -> torch.Tensor:
        return torch.from_numpy(self._token_class.numpy().copy())          # (nor one for a copy)

    @property
    def _delta(self) -> torch.Tensor:
        """The table, written now if it is still to come."""
        table = self._table
        if not isinstance(table, torch.Tensor):
            table = self._table = table.dense()
        return table

    @property
    def delta(self) -> torch.Tensor:
        return self._delta.clone()

    def class_sizes(self) -> torch.Tensor:
        """Number of tokens in every class, size [num_classes]."""
        return torch.bincount(self._token_class, minlength = self.num_classes)

    def to_dense(self) -> torch.Tensor:
        """The token-level transition table, size [num_states, vocab_size] (for tests and inspection)."""
        return self._delta[:, self._token_class]

    def live_states(self) -> torch.Tensor:
        """Bool mask [num_states] of states from which some accepting state is reachable."""
        if self._live is None:
            live = self._accept.clone()
            while True:
                nxt = live | live[self._delta].any(dim = 1)
                if torch.equal(nxt, live):
                    break
                live = nxt
            self._live = live
        return self._live

    def accept_within(self, r: int) -> torch.Tensor:
        """Bool mask [num_states]: an accepting state is reachable in EXACTLY ``r`` more tokens."""
        if self._accept_in is None:
            self._accept_in = [self._accept.clone()]
        while len(self._accept_in) <= r:
            self._accept_in.append(self._accept_in[-1][self._delta].any(dim = 1))
        return self._accept_in[r]

    def _tables_on(self, device):
        device = torch.device(device)
        if device not in self._device_tables:
            table = self._table
            if device.type == "cpu":
                table = self._delta
            elif isinstance(table, torch.Tensor):
                table = table.to(device, torch.int32)           # (what the kernels read)
            else:
                table = table.on_device(device)                 # (made there, in int32: the host's is written if something asks for it)
            self._device_tables[device] = (self._token_class.to(device), table, self._accept.to(device))
        return self._device_tables[device]

    def _by_rows(self) -> tuple:
        """What C++ steps through it by (``StateRows`` of ``c/states.h``), which reads it where it is: ``(tensors, K, pad, accept, classes, initial)``."""
        table = self._table
        parts = ([table.contiguous()], 0, 0) if isinstance(table, torch.Tensor) else table.by_rows()
        return *parts, self._accept.contiguous(), self.num_classes, self._initial

    def _reached(self, n: int, most: int) -> Optional[tuple]:
        """``(states, ptr, classes, to)``, NumPy (:func:`~.backend.dfa.reached_moves`): the states that a string of at most ``n`` tokens leads to, and their moves; None where that would be more than
        ``most`` of them."""
        table = self._table
        out = reached_moves(table.numpy(), self._accept.numpy(), self._initial, n, most) if isinstance(table, torch.Tensor) else table.reached(self._initial, n, most)
        return out if out[0].size else None

    # ---------------------------------------------------------------------------------------------
    # Running the automaton
    # ---------------------------------------------------------------------------------------------

    def step(self, state: int, token: int) -> int:
        """The successor of ``state`` on ``token``."""
        return int(self._delta[state, self._token_class[token]])

    def run(self, tokens: Tokens, state: Optional[int] = None) -> int:
        """The state reached from ``state`` (default: the initial state) after reading ``tokens``."""
        tokens, states = np.asarray(_as_tokens(tokens), dtype = np.int64), np.array([self._initial if state is None else int(state)], dtype = np.int64)
        self._read(tokens, np.zeros(1, dtype = np.int64), np.array([tokens.size], dtype = np.int64), states)
        return int(states[0])

    def _read(self, tokens: np.ndarray, first: np.ndarray, last: np.ndarray, states: np.ndarray):
        """Several texts among ``tokens`` (int64), text ``i`` from ``first[i]`` to ``last[i]``: in place of the state each begins at (``states``, int64) the one after it."""
        if states.size and not 0 <= states.min() <= states.max() < self.num_states:
            raise ValueError(f"States must lie in [0, {self.num_states}), got {states.min()} to {states.max()}.")
        table, token_class = self._table, self._token_class.numpy()
        bad = states_after(table.numpy(), token_class, tokens, first, last, states) if isinstance(table, torch.Tensor) else table.states_after(token_class, tokens, first, last, states)
        if bad >= 0:
            raise ValueError(f"Token id {tokens[bad]} is outside the vocabulary [0, {self._vocab_size}).")

    def accepts(self, tokens: Tokens) -> bool:
        return bool(self._accept[self.run(tokens)])

    # ---------------------------------------------------------------------------------------------
    # Capabilities
    # ---------------------------------------------------------------------------------------------

    def matcher(self) -> "DFAMatcher":
        return DFAMatcher(self)

    def automaton(self) -> "DFA":
        return self

    def _class_log_weights(self, log_weights: torch.Tensor) -> torch.Tensor:
        """log sum of exp(log_weights) over the tokens of every class: [B, n, V] -> [B, n, C]."""
        token_class, _, _ = self._tables_on(log_weights.device)
        B, n, V = log_weights.shape
        m = torch.amax(log_weights, dim = 2, keepdim = True)
        m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        w = torch.exp(log_weights - m).reshape(B * n, V)
        out = torch.zeros(B * n, self.num_classes, dtype = w.dtype, device = w.device)
        out.index_add_(1, token_class, w)
        return torch.log(out).reshape(B, n, self.num_classes) + m

    def _check_weights(self, log_weights: torch.Tensor):
        if log_weights.dim() != 3 or log_weights.size(2) != self.vocab_size:
            raise ValueError(f"`log_weights` must be [B, n, {self.vocab_size}], got {tuple(log_weights.shape)}.")

    def _backward_messages(self, lwc: torch.Tensor) -> List[torch.Tensor]:
        """beta[t][b, q] = log sum over completions x_t..x_{n-1} from state q of their weight,
        restricted to completions ending in an accepting state; beta[n] = log 1[q accepting]."""
        _, delta, accept = self._tables_on(lwc.device)
        delta = delta.long()
        B, n, C = lwc.shape
        beta = [None] * (n + 1)
        beta[n] = torch.where(accept, 0.0, float("-inf")).to(lwc.dtype)[None, :].expand(B, -1)
        for t in range(n - 1, -1, -1):
            # [B, K, C]: take class c from state q, then continue from delta[q, c]
            terms = lwc[:, t, None, :] + beta[t + 1][:, delta]
            beta[t] = torch.logsumexp(terms, dim = 2)
        return beta

    def wmc(self, log_weights: torch.Tensor) -> torch.Tensor:
        self._check_weights(log_weights)
        beta = self._backward_messages(self._class_log_weights(log_weights))
        return beta[0][:, self._initial]

    def sample(self, log_weights: torch.Tensor, num_samples: int,
               generator: Optional[torch.Generator] = None) -> torch.Tensor:
        self._check_weights(log_weights)
        token_class, delta, _ = self._tables_on(log_weights.device)
        B, n, V = log_weights.shape
        lwc = self._class_log_weights(log_weights)
        beta = self._backward_messages(lwc)
        if not torch.isfinite(beta[0][:, self._initial]).all():
            raise ValueError("No sequence of this length is accepted (the weighted model count is zero) "
                             "for at least one batch element.")
        S = num_samples
        rows = torch.arange(B, device = log_weights.device)[:, None].expand(B, S)
        q = torch.full((B, S), self._initial, dtype = torch.long, device = log_weights.device)
        out = torch.empty(B, S, n, dtype = torch.long, device = log_weights.device)
        for t in range(n):
            # class: p(c) ∝ exp(lwc[b, t, c] + beta[t+1][b, delta[q, c]])
            logits = lwc[rows, t] + beta[t + 1][rows[:, :, None], delta[q]]
            c = torch.multinomial(torch.softmax(logits.reshape(B * S, -1), dim = 1), 1,
                                  generator = generator).reshape(B, S)
            # token within the class: p(v | c) ∝ exp(log_weights[b, t, v]) over tokens of class c
            tl = log_weights[rows, t]
            tl = torch.where(token_class[None, None, :] == c[:, :, None], tl, float("-inf"))
            v = torch.multinomial(torch.softmax(tl.reshape(B * S, V), dim = 1), 1,
                                  generator = generator).reshape(B, S)
            out[:, :, t] = v
            q = delta[q, c]
        return out

    # ---------------------------------------------------------------------------------------------
    # Transformations
    # ---------------------------------------------------------------------------------------------

    def minimize(self) -> "DFA":
        """The minimal equivalent DFA, in canonical form: unreachable states removed, equivalent states
        merged (Hopcroft's algorithm), states numbered in BFS order from the initial state over
        classes, and classes numbered by their smallest token. Two DFAs accept the same language iff
        their minimized forms are ``==``."""
        delta = self._delta.numpy()
        reach = bfs_order(delta, self._initial)
        remap = np.full(self.num_states, -1, dtype = np.int64)
        remap[reach] = np.arange(reach.size)
        d = remap[delta[reach]]                                 # [R, C], all reachable by construction
        acc = self._accept.numpy()[reach]
        block, num_blocks = hopcroft(d, acc)
        rep = np.empty(num_blocks, dtype = np.int64)
        rep[block] = np.arange(reach.size)                      # any member represents its block
        merged = DFA._of_numbered_classes(self.vocab_size, self._token_class, torch.from_numpy(block[d[rep]]), int(block[0]),
                                          torch.from_numpy(acc[rep]))
        return merged._renumbered()

    def equivalent(self, other: "DFA") -> bool:
        """Whether two DFAs accept the same language."""
        return self.minimize() == other.minimize()

    def _renumbered(self) -> "DFA":
        """Canonical numbering: states in BFS order (classes visited in increasing order); the states left out, if any,
        tell no two columns apart that the others do not."""
        delta = self._delta.numpy()
        order = bfs_order(delta, self._initial)
        return DFA._of_classes(self.vocab_size, self._token_class, torch.from_numpy(renumbered(delta, order)), 0,
                               torch.from_numpy(self._accept.numpy()[order]))

    # ---------------------------------------------------------------------------------------------
    # Builders
    # ---------------------------------------------------------------------------------------------

    @classmethod
    def anything(cls, vocab_size: int) -> "DFA":
        """Every sequence (one accepting state)."""
        return cls(vocab_size, torch.zeros(vocab_size, dtype = torch.long), [[0]], 0, [0])

    @classmethod
    def nothing(cls, vocab_size: int) -> "DFA":
        """No sequence (one rejecting state)."""
        return cls(vocab_size, torch.zeros(vocab_size, dtype = torch.long), [[0]], 0, [])

    @classmethod
    def from_transitions(cls, vocab_size: int, transitions: Mapping[int, Mapping[int, int]],
                         initial: int, accept: Iterable[int]) -> "DFA":
        """
        From a PARTIAL token-level transition map ``{state: {token: next_state}}`` with arbitrary
        integer state ids (the shape outlines-core's ``Index.get_transitions()`` returns). Missing
        (state, token) pairs go to an added dead state.
        """
        states = set(transitions) | {initial} | set(int(a) for a in accept)
        for outs in transitions.values():
            states.update(int(s) for s in outs.values())
        ids = {s: i for i, s in enumerate(sorted(states))}
        K = len(ids) + 1                                        # + dead state
        dead = K - 1
        dense = np.full((K, vocab_size), dead, dtype = np.int64)
        for s, outs in transitions.items():
            if outs:
                toks = np.fromiter((int(t) for t in outs.keys()), dtype = np.int64, count = len(outs))
                nxt = np.fromiter((ids[int(n)] for n in outs.values()), dtype = np.int64, count = len(outs))
                if toks.min() < 0 or toks.max() >= vocab_size:
                    raise ValueError(f"Token ids must lie in [0, {vocab_size}).")
                dense[ids[s], toks] = nxt
        return cls.from_dense(vocab_size, dense, ids[initial], [ids[int(a)] for a in accept])

    @classmethod
    def from_dense(cls, vocab_size: int, dense, initial: int, accept) -> "DFA":
        """From a complete token-level table ``dense[q, v]`` of size [num_states, vocab_size]."""
        dense = torch.as_tensor(dense, dtype = torch.long)
        cols, token_class = torch.unique(dense, dim = 1, return_inverse = True)
        return cls(vocab_size, token_class, cols, initial, accept)

    @classmethod
    def contains(cls, patterns: Sequence[Sequence[int]], vocab_size: int) -> "DFA":
        """
        Sequences containing at least one of ``patterns`` (each a sequence of token ids) as a
        contiguous substring. This is the semantics of Ctrl-G's ``AhoCorasickBuilder`` (an Aho-Corasick
        automaton whose accepting states absorb).
        """
        patterns = [tuple(int(t) for t in p) for p in patterns]
        if not patterns or any(len(p) == 0 for p in patterns):
            raise ValueError("`patterns` must be a non-empty list of non-empty token sequences.")
        alphabet = sorted({t for p in patterns for t in p})
        if alphabet[0] < 0 or alphabet[-1] >= vocab_size:
            raise ValueError(f"Pattern tokens must lie in [0, {vocab_size}).")
        # trie
        goto: List[Dict[int, int]] = [{}]
        final = [False]
        for p in patterns:
            s = 0
            for t in p:
                if t not in goto[s]:
                    goto.append({}); final.append(False)
                    goto[s][t] = len(goto) - 1
                s = goto[s][t]
            final[s] = True
        # failure links and completed transitions (BFS); a node is final if any suffix is a pattern
        fail = [0] * len(goto)
        delta = [[0] * (len(alphabet) + 1) for _ in goto]       # last class = every other token
        queue = deque()
        for ci, t in enumerate(alphabet):
            if t in goto[0]:
                fail[goto[0][t]] = 0
                queue.append(goto[0][t])
                delta[0][ci] = goto[0][t]
        while queue:
            s = queue.popleft()
            final[s] = final[s] or final[fail[s]]
            for ci, t in enumerate(alphabet):
                if t in goto[s]:
                    c = goto[s][t]
                    fail[c] = delta[fail[s]][ci]
                    queue.append(c)
                    delta[s][ci] = c
                else:
                    delta[s][ci] = delta[fail[s]][ci]
        # accepting states absorb (once a pattern has occurred, the sequence is accepted)
        for s in range(len(goto)):
            if final[s]:
                delta[s] = [s] * (len(alphabet) + 1)
        # the classes numbered by their smallest token: every other token's after the alphabet's below its first
        first = next((i for i, t in enumerate(alphabet) if t != i), len(alphabet))
        tokens = np.asarray(alphabet, dtype = np.int64)
        table = np.asarray(delta, dtype = np.int64)
        accepting = torch.from_numpy(np.asarray(final, dtype = bool))
        if first == vocab_size:                                 # (no other token)
            token_class = torch.from_numpy(tokens.argsort())
            return cls._of_numbered_classes(vocab_size, token_class, torch.from_numpy(table[:, :-1]), 0, accepting).minimize()
        order = np.r_[np.arange(first), len(alphabet), np.arange(first, len(alphabet))]
        token_class = np.full(vocab_size, first, dtype = np.int64)
        token_class[tokens] = np.where(np.arange(tokens.size) < first, np.arange(tokens.size), np.arange(tokens.size) + 1)
        return cls._of_numbered_classes(vocab_size, torch.from_numpy(token_class), torch.from_numpy(table[:, order]), 0,
                                        accepting).minimize()

    # ---------------------------------------------------------------------------------------------
    # Identity
    # ---------------------------------------------------------------------------------------------

    def _fingerprint_payload(self):
        return (self._initial, self._accept, self._token_class, self._delta)

    def info(self):
        info = super().info()
        info.update(num_states = self.num_states, num_classes = self.num_classes)
        return info


class DFAMatcher(Matcher):
    """An exact matcher for a :class:`DFA`: the state is the DFA state after the consumed prefix."""

    def __init__(self, dfa: DFA, states: Optional[List[int]] = None):
        self._dfa = dfa
        self._states = [dfa.initial] if states is None else list(states)

    @property
    def state(self) -> int:
        return self._states[-1]

    @property
    def num_consumed(self) -> int:
        return len(self._states) - 1

    def allowed_next(self, remaining: Optional[int] = None) -> torch.Tensor:
        dfa = self._dfa
        nxt = dfa._delta[self.state]                            # [C]
        if remaining is None:
            ok = dfa.live_states()[nxt]
        else:
            if remaining < 1:
                return torch.zeros(dfa.vocab_size, dtype = torch.bool)
            ok = dfa.accept_within(remaining - 1)[nxt]
        return ok[dfa._token_class]

    def advance(self, token: int) -> bool:
        token = int(token)
        if not 0 <= token < self._dfa.vocab_size:
            raise ValueError(f"Token id {token} is outside the vocabulary [0, {self._dfa.vocab_size}).")
        nxt = self._dfa.step(self.state, token)
        if not bool(self._dfa.live_states()[nxt]):
            return False
        self._states.append(nxt)
        return True

    def is_accepting(self) -> bool:
        return bool(self._dfa._accept[self.state])

    def rollback(self, num_tokens: int = 1):
        if not 0 <= num_tokens <= self.num_consumed:
            raise ValueError(f"Cannot roll back {num_tokens} tokens; {self.num_consumed} consumed.")
        if num_tokens:
            del self._states[-num_tokens:]

    def clone(self) -> "DFAMatcher":
        return DFAMatcher(self._dfa, self._states)


# -------------------------------------------------------------------------------------------------
# Composition of DFAs
# -------------------------------------------------------------------------------------------------

def _joint_classes(dfas: Sequence[DFA]):
    """The coarsest common refinement of several DFAs' token classes. Returns ``token_class`` [V] for
    the joint classes and ``child_class`` [C_joint, k]: the class each joint class has in each DFA."""
    vocab = dfas[0].vocab_size
    if any(d.vocab_size != vocab for d in dfas):
        raise ValueError("Cannot combine DFAs over different vocabularies.")
    sizes = [d.num_classes for d in dfas]
    if float(np.prod(sizes, dtype = np.float64)) <= 2 ** 24:
        # mixed-radix key per token, then a counting pass: O(V + prod(C_i)), no sort over V (no thread team for a look)
        key = np.zeros(vocab, dtype = np.int64)
        for d, c in zip(dfas, sizes):
            key = key * c + d._token_class.numpy()
        present = np.bincount(key, minlength = int(np.prod(sizes))) > 0
        keys = np.flatnonzero(present)                                      # sorted joint keys
        remap = np.cumsum(present) - 1
        child_class = np.empty((keys.size, len(dfas)), dtype = np.int64)
        rest = keys.copy()
        for i in range(len(dfas) - 1, -1, -1):
            child_class[:, i] = rest % sizes[i]
            rest //= sizes[i]
        return torch.from_numpy(remap[key]), torch.from_numpy(child_class)
    stacked = torch.stack([d._token_class for d in dfas], dim = 1)          # [V, k]
    child_class, token_class = torch.unique(stacked, dim = 0, return_inverse = True)
    return token_class, child_class


#: a product's state tuples are numbers in mixed radix while the product of the state counts stays below 2 ** this
PRODUCT_KEY_BITS = 62


def product(dfas: Sequence[DFA], mode: str) -> DFA:
    """
    The product automaton of ``dfas`` over their joint token classes, built over reachable state
    tuples only, then minimised. ``mode`` is ``"and"`` (intersection: every DFA accepts) or ``"or"``
    (union: at least one accepts). Tuples too many for one int64 key: the DFAs are combined two at a time, each
    product minimised (the same minimal automaton).
    """
    if mode not in ("and", "or"):
        raise ValueError(f"`mode` must be 'and' or 'or', got {mode!r}.")
    Ks = np.array([d.num_states for d in dfas], dtype = np.int64)
    tuples = float(np.prod(Ks, dtype = np.float64))
    if len(dfas) > 2 and tuples >= 2.0 ** PRODUCT_KEY_BITS:
        out = dfas[0]
        for d in dfas[1:]:
            out = product([out, d], mode)
        return out
    if tuples >= 2.0 ** 63:
        raise ValueError(f"A product of DFAs of {Ks.tolist()} states is too large.")
    token_class, child_class = _joint_classes(dfas)
    flat = [d._delta.numpy().reshape(-1) for d in dfas]
    offsets = np.zeros(len(dfas) + 1, dtype = np.int64)
    offsets[1:] = np.cumsum([f.size for f in flat])
    rows, keys = product_bfs(np.concatenate(flat), offsets, Ks, child_class.numpy().astype(np.int64),
                             np.array([d.initial for d in dfas], dtype = np.int64))
    accept = np.full(keys.size, mode == "and")
    rest = keys.copy()
    for i in range(len(dfas) - 1, -1, -1):                                  # every component's state, from the key
        a = dfas[i]._accept.numpy()[rest % Ks[i]]
        accept = accept & a if mode == "and" else accept | a
        rest //= Ks[i]
    return DFA(dfas[0].vocab_size, token_class, torch.from_numpy(rows), 0, torch.from_numpy(accept)).minimize()


def complement(dfa: DFA) -> DFA:
    """Sequences the DFA rejects (a complete DFA: flip the accepting states)."""
    return DFA._of_classes(dfa.vocab_size, dfa._token_class, dfa._delta, dfa.initial, ~dfa._accept).minimize()


def concatenate(dfas: Sequence[DFA]) -> DFA:
    """
    Sequences ``u_1 + ... + u_k`` with ``u_i`` accepted by the i-th DFA, by subset construction (folded
    left). A state is (state of the left part, set of live states of the right part that some split
    point has reached).
    """
    out = dfas[0]
    for right in dfas[1:]:
        out = _concatenate_pair(out, right)
    return out


def _concatenate_pair(a: DFA, b: DFA) -> DFA:
    token_class, child_class = _joint_classes([a, b])
    da, db = a._delta.tolist(), b._delta.tolist()
    acc_a, acc_b = a._accept.tolist(), b._accept.tolist()
    live_b = b.live_states().tolist()
    cc = child_class.tolist()

    def enter(qa, bset):
        # every time the left part accepts, the right part may start
        return frozenset(bset | {b.initial}) if acc_a[qa] and live_b[b.initial] else frozenset(bset)

    start = (a.initial, enter(a.initial, set()))
    ids, order, queue = {start: 0}, [start], deque([start])
    rows = []
    while queue:
        qa, bset = queue.popleft()
        row = []
        for ca, cb in cc:
            na = da[qa][ca]
            nb = {db[s][cb] for s in bset}
            nb = {s for s in nb if live_b[s]}
            nxt = (na, enter(na, nb))
            if nxt not in ids:
                ids[nxt] = len(order); order.append(nxt); queue.append(nxt)
            row.append(ids[nxt])
        rows.append(row)
    accept = [i for i, (_, bset) in enumerate(order) if any(acc_b[s] for s in bset)]
    return DFA(a.vocab_size, token_class, rows, 0, accept).minimize()


def _compress_classes(token_class: torch.Tensor, delta: torch.Tensor, ordered: bool = False):
    """Merge classes with identical successor columns, drop classes no token belongs to, and number
    the remaining classes by their smallest token (a canonical form for a given transition table; ``ordered``: all have tokens, and are numbered so)."""
    tokens, table = token_class.numpy(), delta.numpy()
    if ordered:                                                              # (as they should be already, most often: copies)
        own = table.copy(order = "C")
        if _column_classes(own)[1].size == own.shape[1]:
            return torch.from_numpy(tokens.copy()), torch.from_numpy(own)
    used = np.flatnonzero(np.bincount(tokens, minlength = table.shape[1]))   # O(V), no sort
    sub = np.ascontiguousarray(table if used.size == table.shape[1] else table[:, used])
    group, first_col = _column_classes(sub)                                  # merge identical columns (one pass)
    # (every column its own group: `first_col` counts up from 0, and the table stays as it is; it is the caller's, so
    # one copy of it)
    cols = sub.copy() if first_col.size == sub.shape[1] else np.ascontiguousarray(sub[:, first_col])
    old_to_new = np.full(table.shape[1], -1, dtype = np.int64)
    old_to_new[used] = group
    tc = old_to_new[tokens]
    # number classes by first (smallest) token: a repeated index keeps the value assigned last
    C = cols.shape[1]
    first = np.full(C, tokens.size, dtype = np.int64)
    first[tc[::-1]] = np.arange(tokens.size - 1, -1, -1)
    order = np.argsort(first, kind = "stable")
    if np.array_equal(order, np.arange(C)):
        return torch.from_numpy(tc), torch.from_numpy(cols)
    rank = np.empty(C, dtype = np.int64)
    rank[order] = np.arange(C)
    return torch.from_numpy(rank[tc]), torch.from_numpy(np.ascontiguousarray(cols[:, order]))

"""
What a launch site launches, kept, and issued again without running the site.

A pass over a circuit spends its host time deciding: which tile, which grid, which of forty arguments. Those decisions are a function of little: the
site's own tables, which do not change, a few whole numbers -- how many steps it runs, the most lanes any has -- and of nothing else of the query. So a site
runs in Python as ever, and the second time it does under one combination of them what it launches is taken down (:class:`Recording`); from then on the launches
are issued by C++ (``c/launches.cpp``), the query's buffers put in where the site had the buffers of its day. A step costs the driver's launch call, about 2 us,
whether the query it belongs to has been asked before or not. (The second time: taking launches down costs as much again as running the site, and where sizes vary
widely most combinations never return.)

What keeps this right, everything else falling back on the site itself:

* the site RUNS while it is recorded, on the stream it always ran on: nothing is captured, replayed ahead of time or left undone;
* every address among the arguments is accounted for. It belongs to a tensor of the query's -- a SLOT, named by the caller, looked up again at every launch
  -- or to a table that never changes (:class:`Tables`: the caller says where those are reachable from), which the record then keeps alive. A launch reading any
  other memory is not kept;
* every number the site goes by is in the key: the step's own, and what the site asked of the query's layout, which it is given in the form of something that
  notes the questions (the caller's, see :meth:`Sites.record`). So is which slots are one tensor or none, every one's type and alignment (Triton compiles a kernel
  for either), and the shape of those whose shape matters;
* a site that measures (the tuner's), launches through anything the recording does not see, or touches the device by a PyTorch operation is not kept that time;
* a tunable of a module the sites read (:func:`watch`) set to something else starts over; a function of its replaced turns this off until it is back.

``PYJUICE_NATIVE_LAUNCHES=0`` turns it off; so does a CUDA graph being captured, a launch hook of Triton's, another Triton than 3.
"""

from __future__ import annotations

import os
import struct
import sys
import threading
import types
import warnings
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from pyjuice.utils import kernel_launcher

ENABLED = os.environ.get("PYJUICE_NATIVE_LAUNCHES", "1") != "0"

CUDA = torch.device("cuda")                                             # (the current one)

#: the launches of so many keys an :class:`Sites` keeps at most (about 2 KB each): it starts over then
MOST_KEPT = 1 << 14
#: a site that could not be recorded so many times in a row is not tried again
TRIES = 16

_core, _tried = None, False
_recording = threading.Lock()                                            # (one site is recorded at a time, whatever thread runs it: the others just run)


def core():
    """The C++ side, built and loaded on first use, or None where it cannot be (warns once)."""
    global _core, _tried
    if not _tried:
        _tried = True
        if torch.cuda.is_available() and kernel_launcher.records():
            from pyjuice.utils.cuda_ext import jit_load
            try:
                from pyjuice.utils.c import launch_bind
                _core = jit_load("pyjuice_launches", [os.path.join(os.path.dirname(os.path.abspath(__file__)), "c", "launches.cpp")], with_cuda = True, extra_cflags = ["-O3"],
                                 extra_ldflags = ["-lcuda"], verbose = False)
                if launch_bind() is not None:                            # (without it every launch of Triton's is made, and told of, in Python)
                    launch_bind().set_note(*_core.triton_address(_compiled, Count))
                else:
                    _core.triton_address(_compiled, Count)
            except Exception as e:
                warnings.warn(f"pyjuice's native launches failed to build ({type(e).__name__}: {e}); every launch goes through its site.", RuntimeWarning)
    return _core


def available(device: torch.device) -> bool:
    """Whether launches on ``device`` can be issued natively now: the C++ side is there, ``device`` is the current one, no CUDA graph is being captured and
    nobody listens to Triton's launches."""
    return ENABLED and core() is not None and device.type == "cuda" and device.index in (None, torch.cuda.current_device()) and not _replaced and \
        not kernel_launcher.hooked() and not torch.cuda.is_current_stream_capturing()


# ---------------------------------------------------------------------------------------------------------------- tunables

#: counts the changes of the watched modules (:func:`watch`)
version = 0
#: the functions, kernels and classes of theirs that are not their own at the moment: (module, name) -> their own
_replaced: Dict[Tuple[str, str], Any] = {}


class _Watched(types.ModuleType):
    """A module whose names count: setting one from outside moves :data:`version`, and while one that is no tunable (in upper case) is another's, launches go through their
    sites."""

    def __setattr__(self, name, value):
        global version
        if name not in self.__dict__:                                    # (a name nobody goes by yet: a submodule, as it is imported)
            super().__setattr__(name, value)
            return
        version += 1
        now, key = self.__dict__[name], (self.__name__, name)
        if key in _replaced:
            if value is _replaced[key]:
                del _replaced[key]
        elif value is not now and not name.lstrip("_").isupper():
            _replaced[key] = now
        super().__setattr__(name, value)


def watch(*names: str) -> None:
    """The modules ``names`` hold launch sites, or numbers they go by (tile sizes, thresholds, switches): what was kept under others is not used, and a site somebody
    replaced (to look at its calls, say) is run."""
    for name in names:
        module = sys.modules[name]
        if module.__class__ is types.ModuleType:
            module.__class__ = _Watched


# ---------------------------------------------------------------------------------------------------------------- tables that never change

class Tables:
    """
    The tensors that never change once made, by their storage: those reachable from ``roots()`` -- through dicts, lists, tuples and pyjuice's own objects, whose
    attributes named in ``changing`` are passed over. Looked up as launches are recorded, and gathered again when one is not found (tables are built as they are first
    needed) -- less and less often while that finds nothing: a large automaton's take tens of milliseconds.
    """

    def __init__(self, roots: Callable[[], Iterable[Any]], changing: Sequence[str] = ()):
        self._roots, self._changing, self._known = roots, frozenset(changing), {}
        self._wait, self._pass = 0, 0                                    # how many misses in a row go by without gathering, how many still do

    def holds(self, tensor: torch.Tensor) -> bool:
        at = tensor.untyped_storage()._cdata
        if at in self._known:
            return True
        if self._pass:
            self._pass -= 1
            return False
        self._known = self._gather()
        found = at in self._known
        self._wait = self._pass = 0 if found else min(2 * self._wait + 1, TRIES - 1)
        return found

    def _gather(self) -> Dict[int, torch.Tensor]:
        out, seen, todo = {}, set(), list(self._roots())
        while todo:
            x = todo.pop()
            if isinstance(x, torch.Tensor):
                if x.is_cuda:
                    out[x.untyped_storage()._cdata] = x
                continue
            if x is None or isinstance(x, (int, float, str, bytes, bool, np.ndarray, np.generic, types.FunctionType, types.ModuleType, type)) or id(x) in seen:
                continue
            seen.add(id(x))
            if isinstance(x, dict):
                todo.extend(x.values())
            elif isinstance(x, (list, tuple, set, frozenset)):
                todo.extend(x)
            elif type(x).__module__.startswith("pyjuice"):
                names = list(getattr(x, "__dict__", ())) + [s for c in type(x).__mro__ for s in getattr(c, "__slots__", ())]
                todo.extend(getattr(x, k, None) for k in names if k not in self._changing)
        return out


# ---------------------------------------------------------------------------------------------------------------- recording

class Recording:
    """A launch site being recorded (:meth:`Sites.record`): the C++ side takes its launches down as they are made -- Triton's told by the fast launcher, an extension's by
    its ``PJ_NOTE`` calls once :meth:`extension` said which tensors the site passes it."""

    __slots__ = ("thread", "launched", "count", "left")

    def __init__(self, count: Optional["Count"] = None):
        self.thread, self.launched, self.count, self.left = threading.get_ident(), 0, count, False   # (Triton's launches, as its own launcher says)

    def fail(self, why: str) -> None:
        core().fail(why)

    def leave(self) -> None:
        """The site says that what it launches here cannot be kept, by its nature: it is run as it is whenever its key comes, not recorded again. (What it went by up to here must be
        in its key, as ever.)"""
        self.left = True
        core().fail("left as it is")

    def triton(self, launcher, grid: tuple, args: tuple, kwargs: dict) -> None:
        """A launch of Triton's just made in Python (a kernel's first, or where the fast launcher has no C++ side)."""
        values, meta = launcher._gather(args, kwargs)
        kernel = launcher.cache.get(launcher._signature(values, torch.cuda.current_device(), meta))
        if kernel is None:
            self.fail("a launch of Triton's that went its own way")
        else:
            core().triton(kernel, grid, tuple(values))

    def extension(self, function: Callable, args: tuple):
        """A call of an extension's function that launches."""
        c, axes = core(), args[:function.axes]                            # (what it says of its launches' grids)
        c.call(args)
        if self.count is not None and not axes:                          # (it may go by its tensors' sizes too)
            self.count.pin()
        rest = tuple(_plain(a) for a in args[len(axes):])
        axes = tuple(a if type(a) is Count else _plain(a) for a in axes)
        try:
            out = function.function(*(int.__int__(a) for a in axes), *rest)
            if axes:
                c.grid_of_call(axes)
            return out
        finally:
            c.call(None)


def _compiled(kernel) -> tuple:
    """What the driver needs of a compiled kernel of Triton's: ``(why its launches cannot be kept, or "", function, threads, shared memory, whether it is a programmatic dependent,
    the kinds of its values)`` -- a letter each: "p" an address, "i" an integer, "f" a number, "c" a constant, which is no argument."""
    about, kinds = kernel.metadata, []
    if getattr(about, "num_ctas", 1) != 1 or about.launch_cooperative_grid or about.global_scratch_size or about.profile_scratch_size:
        return "a cooperative launch of Triton's, or one with scratch memory", 0, 0, 0, False, ""
    for kind in kernel.src.signature.values():
        if kind == "constexpr":
            kinds.append("c")
        elif isinstance(kind, str) and kind[0] == "*":
            kinds.append("p")
        elif isinstance(kind, str) and kind[0] in "iu" and kind[1:].isdigit():
            kinds.append("i")
        elif kind in ("fp32", "f32", "fp64"):
            kinds.append("f")
        else:
            return f"an argument of Triton's of kind {kind}", 0, 0, 0, False, ""
    return "", int(kernel.function), 32 * about.num_warps, int(about.shared), bool(about.launch_pdl), "".join(kinds)


def fill(t: torch.Tensor, value: float = 0) -> None:
    """``t`` (contiguous on the device, of 4-byte numbers -- or 0 of any -- in whole 4 bytes) set to ``value``: as ``t.fill_``, but a launch a recording takes down."""
    c, bytes_ = core(), t.nbytes
    if c is None or bytes_ % 4 or not t.is_contiguous() or (value != 0 and t.dtype not in (torch.float32, torch.int32)):
        t.fill_(value)
        return
    c.fill(t, 0 if value == 0 else struct.unpack("<I", struct.pack("<f" if t.dtype == torch.float32 else "<i", value))[0], bytes_ // 4)


def empty(tensors: Sequence[Tuple[torch.dtype, tuple]], device: torch.device) -> List[torch.Tensor]:
    """A tensor of each ``(type, sizes)``, not filled, on ``device``: of one allocation where that costs less than one each."""
    c = core()
    if c is None or device.type != "cuda":
        return [torch.empty(sizes, dtype = dtype, device = device) for dtype, sizes in tensors]
    key = tuple(tensors)
    pieces = _PIECES.get(key)
    if pieces is None:
        if len(_PIECES) >= 4096:
            _PIECES.clear()
        pieces = _PIECES[key] = c.Pieces([(dtype, list(sizes)) for dtype, sizes in tensors])
    return pieces.make(torch.cuda.current_device() if device.index is None else device.index)[:-1]


_PIECES: Dict[tuple, Any] = {}


def on_device(arrays: Sequence[np.ndarray], device: torch.device) -> List[torch.Tensor]:
    """Contiguous host arrays (int64, int32, int8, float32, bool) as tensors on ``device``, of one allocation in one copy, each 16 bytes into it (Triton compiles a kernel for that
    alignment)."""
    c = core()
    if c is not None and device.type == "cuda":
        return c.upload(list(arrays), torch.cuda.current_device() if device.index is None else device.index)[:-1]
    sizes = [-(-a.nbytes // 16) * 16 for a in arrays]
    whole = np.zeros(max(sum(sizes), 16), dtype = np.uint8)
    starts = np.cumsum([0] + sizes)
    for a, s in zip(arrays, starts):
        whole[s:s + a.nbytes] = np.ascontiguousarray(a).reshape(-1).view(np.uint8)
    up = torch.from_numpy(whole).to(device)
    return [up[s:s + a.nbytes].view(torch.from_numpy(np.empty(0, dtype = a.dtype)).dtype).view(a.shape) for a, s in zip(arrays, starts.tolist())]


def seen(module, *names: str, grids: Optional[Dict[str, int]] = None):
    """An extension's ``module`` with its functions ``names``, those that launch, seen by a recording; the module notes their launches (``launch_note.cuh``: it
    exports ``set_note``). ``grids``: those of them whose first so many arguments are the first axes of their launches' grids, nothing else of a launch going by them, nor by how many
    of something the site runs: they may be numbers kept for others (:class:`Count`)."""
    if module is None:
        return None
    out = types.SimpleNamespace(**{k: getattr(module, k) for k in dir(module) if not k.startswith("__")})
    if core() is not None:
        module.set_note(*core().note_address())

    class Of:                                                            # (a function with an attribute: an extension's own takes none)
        __slots__ = ("function", "axes")

        def __init__(self, function, axes):
            self.function, self.axes = function, axes

        def __call__(self, *args):
            r = kernel_launcher.RECORDING
            return self.function(*args) if r is None or r.thread != threading.get_ident() else r.extension(self, args)
    for name in names:
        setattr(out, name, Of(getattr(module, name), (grids or {}).get(name, 0)))
    return out


# ---------------------------------------------------------------------------------------------------------------- sites

class Sites:
    """
    Launch sites and what they launched, for every key they have run under: one of these per set of the caller's own flags.

    :param slots: the names of the tensors a run is given, in order -- the ones that change from query to query
    :param shaped: those of them whose shape a site goes by (a stride, a batch of one or of many); of the others it goes by their type and where they are alone
    :param scratch: those that are only as large as whoever asked last needed: a kept launch is used while they are as large as it had them
    :param tables: the :class:`Tables` of what never changes
    :param exact: those of the ``tables`` of a run (by number) whose entries count as they are, not rounded up
    """

    def __init__(self, slots: Sequence[str], shaped: Iterable[str], scratch: Iterable[str], tables: Tables, exact: Iterable[int] = ()):
        self.slots = tuple(slots)
        at = {name: i for i, name in enumerate(self.slots)}
        self.engine = core().Engine(len(self.slots), sorted(at[name] for name in shaped), [at[name] for name in scratch], tables.holds)
        self.exact = frozenset(exact)
        self.version = version
        self.refused: Dict[int, List] = {}                               # site -> [tries in a row that failed, why the last did]

    def run(self, site: np.ndarray, numbers: np.ndarray, own: np.ndarray, first: int, tables: list, given: tuple, base: int = 0) -> Tuple[int, int]:
        """The steps from ``first`` on, launched while their keys are known (``own``: the addresses of a step's own slots, 0 for none; with a ``base``, how many 4-byte entries past
        that address they are, -1 for none). ``(i, j)``: ``i`` the first whose key is not (how many there are: none); where ``j`` is ``i`` too its site is
        to be recorded (:meth:`record`), else the sites of the steps ``i`` .. ``j - 1`` are to be run and no more -- their keys' first time (see ``Engine::run``)."""
        if self.version != version:
            self.start_over()
        return self.engine.run(site, numbers, own, first, tables, given, base)

    def start_over(self) -> None:
        """Drop what was kept: under other tunables than now (:func:`watch`)."""
        self.engine.clear()
        self.refused.clear()
        self.version = version

    def record(self, site: int, numbers: Sequence[int], own: Sequence[Optional[torch.Tensor]], tables: list, given: tuple, make: Callable[[Optional[list]], None],
               count: Optional[Count] = None) -> None:
        """
        Run a site for a step and keep what it launches: ``make(asked)`` runs it, putting into ``asked`` (None: this is not being kept) what it read of the ``tables``: ``(table, entries,
        entries or None)`` each -- the most of the entries, or of the products of two of them -- by :func:`bounded` values, or the entries' own where the table is among the caller's
        ``exact`` ones; and, fourth, where the site was given it as a :class:`Count`, its :class:`Number`: then it is kept for every value of it that would have been decided the same.
        ``count``: None, or the first of the ``numbers`` as ``make`` is to see it, likewise.
        """
        failed = self.refused.get(site)
        if (failed is not None and failed[0] >= TRIES) or not _recording.acquire(blocking = False):
            make(None)
            return
        try:
            self._record(site, numbers, own, tables, given, make, count, failed)
        finally:
            _recording.release()

    def _record(self, site: int, numbers: Sequence[int], own: Sequence[Optional[torch.Tensor]], tables: list, given: tuple, make: Callable[[Optional[list]], None],
                count: Optional[Count], failed: Optional[list]) -> None:
        if len(self.engine) >= MOST_KEPT:
            self.engine.clear()
        asked: list = []
        launched, why, r = -1, "", Recording(count)
        self.engine.begin(given, own)
        kernel_launcher.RECORDING = r
        counter = kernel_launcher.count_launches(r)
        try:
            make(asked)
            launched = -2 if r.left else r.launched
        finally:
            counter.remove()
            kernel_launcher.RECORDING = None
            bounds = (numbers[0], numbers[0]) if count is None and len(numbers) else (0, 0) if count is None else tuple(count.bounds)
            conditions = [c for number in ([] if count is None else [count.of]) + [x[3] for x in asked if len(x) > 3] for c in number.conditions]
            why = self.engine.end(site, numbers, [(t, a, b, t in self.exact, *(number[0].bounds if number else (0, 0))) for t, a, b, *number in asked], tables, launched, *bounds,
                                  conditions)
        if why:
            self.refused[site] = [1 if failed is None else failed[0] + 1, why]
        elif failed is not None:
            del self.refused[site]


class Number:
    """What a launch site goes by that it does not know the use of: how many of something it runs (``place`` 0), or the ``place``-th size it asked for. ``value`` what it is this time,
    ``bounds`` the values that would have been decided the same so far -- and ``conditions`` on it and another number together: ``(u, w, k, v, at most)``, whether ``k u w <= v``, for
    ``u``, ``w`` as ``(place, a, b, c)`` (:class:`Product`)."""

    __slots__ = ("value", "bounds", "place", "conditions")

    def __init__(self, value: int, place: int = 0, least: int = 1):
        self.value, self.place, self.bounds, self.conditions = value, place, [least, 1 << 40], []

    def above(self, b: int) -> None:                                     # (it is `b` at least)
        self.bounds[0] = max(self.bounds[0], b)

    def below(self, b: int) -> None:                                     # (... at most)
        self.bounds[1] = min(self.bounds[1], b)


class Count(int):
    """
    A :class:`Number` as a launch site sees it while it is recorded -- or what the site made of it: ``a ceil(b x / c)`` of the number ``x``. A grid of so many programs along an axis is
    kept as that, and the launch for every ``x`` that would have been decided the same: a comparison narrows the number's ``bounds`` to the values on this side of it. Anything else done
    with it -- another operation, a kernel's argument, an extension's call that does not say what it does with it (:func:`seen`) -- pins it: the launch is kept for the ``x`` it comes
    out the same of (one, or all that fill as many tiles).
    """

    def __new__(cls, value: int, of: Optional[Number] = None, a: int = 1, b: int = 1, c: int = 1):
        x = int.__new__(cls, value)
        x.of, x.a, x.b, x.c = Number(value) if of is None else of, a, b, c
        return x

    @property
    def bounds(self) -> list:
        return self.of.bounds

    def pin(self) -> int:
        """The number itself, whatever is done with it."""
        value = int.__int__(self)
        self._above(value)
        self._below(value)
        return value

    def _made(self, a: int, b: int, c: int) -> "Count":
        return Count(a * -(-b * self.of.value // c), self.of, a, b, c)

    def __mul__(self, k):
        if type(k) is Count and k.of is not self.of:
            return Product(self, k)
        k = _plain(k)
        if type(k) is int and k > 0:
            return self._made(self.a, self.b * k, 1) if self.c == 1 else self._made(self.a * k, self.b, self.c)
        return self.pin() * k

    __rmul__ = __mul__

    def cdiv(self, k: int):
        """``ceil(self / k)`` (:func:`~pyjuice.utils.util.host_cdiv`)."""
        k = _plain(k)
        if type(k) is int and k > 0 and self.a % k == 0:
            return self._made(self.a // k, self.b, self.c)
        if type(k) is int and k > 0 and self.a == 1:
            return self._made(1, self.b, self.c * k)
        return -(-self.pin() // k)

    def next_power_of_2(self) -> "Power":
        """The smallest power of two at least it (:func:`~pyjuice.utils.util.host_next_power_of_2`)."""
        return Power(self)

    def _above(self, v: int) -> None:                                    # (it is `v` at least)
        q = -(-v // self.a)
        self.of.above(self.c * (q - 1) // self.b + 1)

    def _below(self, v: int) -> None:                                    # (... at most)
        self.of.below(self.c * (v // self.a) // self.b)


class Power(int):
    """The smallest power of two at least a number ``y`` of a launch site's (0 for 0), or what a power of two ``k`` goes into it: compared, it narrows ``y`` as far as that goes -- capped
    at 64, it says that ``y`` is over 32 and no more --; anything else is the same for the ``y`` between two powers of two."""

    def __new__(cls, y: Count, k: int = 1):
        value = int.__int__(y)
        x = int.__new__(cls, (1 << (value - 1).bit_length() if value > 0 else 0) // k)
        x.y, x.k = y, k
        return x

    def pin(self) -> int:
        value = int.__int__(self)
        self._above(value)
        self._below(value)
        return value

    def __floordiv__(self, k):
        return Power(self.y, self.k * k) if type(k) is int and k > 0 and k & (k - 1) == 0 else self.pin() // _plain(k)

    def _below(self, v: int) -> None:                                    # (the power itself at most (v + 1) k - 1)
        most = (v + 1) * self.k - 1
        self.y._below(1 << (most.bit_length() - 1) if most >= 1 else 0)

    def _above(self, v: int) -> None:                                    # (... at least v k)
        least = v * self.k
        if least >= 1:
            self.y._above((1 << (least - 1).bit_length()) // 2 + 1)


class Product(int):
    """Two numbers of a launch site's multiplied (:class:`Count`, and a plain ``k``): compared, it leaves the first a condition on both; anything else pins them."""

    def __new__(cls, u: Count, w: Count, k: int = 1):
        x = int.__new__(cls, int.__int__(u) * int.__int__(w) * k)
        x.u, x.w, x.k = u, w, k
        return x

    def pin(self) -> int:
        self.u.pin()
        self.w.pin()
        return int.__int__(self)

    def __mul__(self, k):
        k = _plain(k)
        return Product(self.u, self.w, self.k * k) if type(k) is int and k > 0 else self.pin() * k

    __rmul__ = __mul__

    def _holds(self, v: int, at_most: bool) -> None:
        self.u.of.conditions.append(((self.u.of.place, self.u.a, self.u.b, self.u.c), (self.w.of.place, self.w.a, self.w.b, self.w.c), self.k, v, at_most))

    def _below(self, v: int) -> None:
        self._holds(v, True)

    def _above(self, v: int) -> None:
        self._holds(v - 1, False)


_NOTING = (Count, Power, Product)


def _plain(x):
    """``x``, a number that notes its uses as the number it is."""
    return x.pin() if isinstance(x, _NOTING) else x


def _equal(self, b):
    b = _plain(b)
    value = int.__int__(self)
    if type(b) is not int:
        return self.pin() == b
    if value >= b:
        self._above(b if value == b else b + 1)
    if value <= b:
        self._below(b if value == b else b - 1)
    return value == b


def _compared(name: str, at_most: int):
    of = getattr(int, name)

    def operation(self, b):
        """Whether ``self <= b + at_most``, or not, noted."""
        b = _plain(b)
        if type(b) is not int:
            return of(self.pin(), b)
        value = int.__int__(self)
        if value <= b + at_most:
            self._below(b + at_most)
        else:
            self._above(b + at_most + 1)
        return of(value, b)
    operation.__name__ = name
    return operation


def _pinned(name: str):
    of = getattr(int, name)

    def operation(self, *args):
        return of(self.pin(), *(_plain(a) for a in args))
    operation.__name__ = name
    return operation


for _class in _NOTING:
    _class.__eq__, _class.__ne__ = _equal, lambda self, b: not self == b
    _class.__bool__, _class.__hash__ = lambda self: self != 0, lambda self: hash(self.pin())
    for _name, _at_most in (("__lt__", -1), ("__ge__", -1), ("__le__", 0), ("__gt__", 0)):
        setattr(_class, _name, _compared(_name, _at_most))
    for _name in dir(int):
        if callable(getattr(int, _name)) and _name not in _class.__dict__ and _name not in ("__class__", "__new__", "__init__", "__init_subclass__", "__subclasshook__", "__setattr__",
                                                                                           "__getattribute__", "__delattr__", "__dir__", "__doc__", "__getstate__", "__reduce__",
                                                                                           "__reduce_ex__", "__sizeof__", "__getnewargs__", "from_bytes"):
            setattr(_class, _name, _pinned(_name))


class Site:
    """
    A launch site on its own: ``site(numbers, given, make)`` launches what ``make()`` does -- natively where it was recorded under these ``numbers``, with the tensors ``given``
    (or None) in the places of theirs --, else by running it, recorded, or, where launches cannot be issued natively, by running it. ``numbers`` are all it goes by, besides
    which of ``given`` are one tensor or none, their types and the shapes of those ``shaped`` says (by place); everything else it launches at must be among ``tables`` (None:
    nothing is). ``counted``: the first of the ``numbers`` is how many of something the site runs, and ``make`` is given it -- as a :class:`Count` while it is recorded, so what it
    launches is kept for every value that would have been decided the same.
    """

    def __init__(self, places: int, tables: Optional[Tables] = None, shaped: Iterable[int] = ()):
        self._of = [str(i) for i in range(places)], [str(i) for i in shaped], Tables(lambda: ()) if tables is None else tables
        self.sites: Optional[Sites] = None                               # (made at its first call: what it is made of builds then)

    def __call__(self, numbers: tuple, given: tuple, make: Callable[..., None], counted: bool = False) -> None:
        count = numbers[:1] if counted else ()
        if not available(CUDA):
            make(*count)
            return
        s = self.sites
        if s is None:
            names, shaped, tables = self._of
            s = self.sites = Sites(names, shaped, (), tables)
        if s.version != version:
            s.start_over()
        known = s.engine.one(0, numbers, given)
        if known < 0:
            make(*count)
        elif known == 0:
            noting = Count(numbers[0]) if counted else None
            s.record(0, numbers, (), [], given, lambda asked: make(*(count if asked is None or not counted else (noting,))), noting)


def bounded(x: int) -> int:
    """``x`` rounded up to a multiple of 4, past 63 of 1/8 of the power of 2 below it: a bound on a launch's lanes that takes few values (a kernel looks up how many
    lanes a row really has: a launch over rows of several lengths has the longest's anyway)."""
    g = 4
    while g * 16 <= x:
        g *= 2
    return -(-x // g) * g

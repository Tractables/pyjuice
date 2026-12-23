"""``pyjuice.utils.launches``: a launch site's launches kept and issued again -- the same results at other tensors, and nothing kept that could go wrong."""

import sys
import threading
import types

import numpy as np
import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("launches are a GPU's", allow_module_level = True)

import triton.language as tl

from pyjuice.utils import kernel_launcher, launches
from pyjuice.utils.kernel_launcher import triton_jit
from pyjuice.utils.util import host_cdiv, host_next_power_of_2

DEV = torch.device("cuda", torch.cuda.current_device())

if launches.core() is None:
    pytest.skip("the native launches do not build here", allow_module_level = True)


@triton_jit
def _scaled_kernel(x, table, y, scale, n, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    m = i < n
    tl.store(y + i, tl.load(x + i, mask = m) * scale + tl.load(table + i, mask = m), mask = m)


SLOTS = ("x", "y", "z", "space")


class Fixed:
    """What a site's table that never changes hangs from."""

    def __init__(self, n):
        self.table = torch.arange(n, dtype = torch.float32, device = DEV)


Fixed.__module__ = "pyjuice.tests"                                       # (one of pyjuice's own objects, as `launches.Tables` walks)


@pytest.fixture
def fixed():
    return Fixed(4096)


def sites(fixed, shaped = (), scratch = (), exact = ()):
    return launches.Sites(SLOTS, shaped, scratch, launches.Tables(lambda: (fixed,)), exact)


def one(number = 0, own = 0):
    """A pass of one call, of site 0."""
    return np.zeros(1, dtype = np.int64), np.asarray([[number]], dtype = np.int64), np.asarray([[own]], dtype = np.int64)


def vectors(n = 4096, k = 3):
    return [torch.randn(n, device = DEV) for _ in range(k)]


def test_a_kept_launch_runs_at_other_tensors(fixed):
    """The launch recorded at one ``x`` and ``y`` is issued at others, bit for bit what its site computes there."""
    s = sites(fixed)
    ran = []

    def site(x, y):
        ran.append(1)
        _scaled_kernel[(16,)](x, fixed.table, y, 2.5, 4096, TILE = 256)
    x, y, _ = vectors()
    site_, numbers, own = one(3)
    assert s.run(site_, numbers, own, 0, [], (x, y, None, None)) == (0, 0)             # (nothing kept: the first call is the site's)
    s.record(0, [3], [None], [], (x, y, None, None), lambda asked: site(x, y))
    assert len(ran) == 1 and len(s.engine) == 1 and not s.refused
    assert torch.allclose(y, x * 2.5 + fixed.table)
    x2, y2, y3 = vectors()
    assert s.run(site_, numbers, own, 0, [], (x2, y2, None, None))[0] == 1           # (kept: issued)
    site(x2, y3)
    assert torch.equal(y2, y3) and len(ran) == 2
    assert s.run(*one(4), 0, [], (x2, y2, None, None))[0] != 1                       # (another number: not that launch)


def test_a_key_is_recorded_the_second_time_it_comes(fixed):
    """Recording costs as much again as running the site, and where sizes vary widely most never return: a site is recorded the first time ever, as what it reads is found out so, and
    for another key, or another count, once that comes again."""
    s = sites(fixed)
    x, y, _ = vectors()
    given = (x, y, None, None)

    def ask(*steps, first = 0):
        S = len(steps)
        return s.run(np.zeros(S, dtype = np.int64), np.asarray(steps, dtype = np.int64), np.zeros((S, 1), dtype = np.int64), first, [], given)

    def record(count, number):
        s.record(0, [count, number], [None], [], given, lambda asked: _scaled_kernel[(16,)](x, fixed.table, y, 1.0, 4096, TILE = 256))
    assert ask((1, 1)) == (0, 0)                                                 # (nothing is known of the site: to be recorded)
    record(1, 1)
    assert [ask((1, 1)), ask((1, 2)), ask((2, 1)), ask((1, 3))] == [(1, 1), (0, 1), (0, 1), (0, 1)]        # (issued; three to be run and no more)
    assert [ask((1, 2)), ask((2, 1))] == [(0, 0), (0, 0)]                        # (again: to be recorded)
    record(1, 2)
    record(2, 1)
    assert [ask((1, 2)), ask((2, 1)), ask((1, 3)), ask((1, 4))] == [(1, 1), (1, 1), (0, 0), (0, 1)]
    # the steps of a pass that are to be run without being recorded come together, up to one that is known, or that came before
    steps = ((1, 1), (1, 5), (1, 6), (1, 7), (1, 2), (1, 8), (1, 3), (1, 9))
    assert ask(*steps) == (1, 4) and ask(*steps, first = 4) == (5, 6) and ask(*steps, first = 6) == (6, 6) and ask(*steps, first = 7) == (7, 8)
    assert ask(*steps) == (1, 1) and ask(*steps, first = 8) == (8, 8)
    ran, alone = [], launches.Site(2, launches.Tables(lambda: (fixed,)))

    def make():
        ran.append(kernel_launcher.RECORDING is not None)
        _scaled_kernel[(16,)](x, fixed.table, y, 1.0, 4096, TILE = 256)
    for number in (5, 5, 6, 6, 6, 7, 5):
        y.zero_()
        alone((0, number), (x, y), make)
        assert torch.equal(y, x + fixed.table)
    assert ran == [True, False, True, False]                                     # (5 recorded; 6 run, then recorded; 7 run)


def test_a_slot_given_as_a_stretch(fixed):
    """An argument inside a slot's tensor moves with it."""
    s = sites(fixed)
    x, y, _ = vectors(8192)
    s.record(0, [0], [None], [], (x, y, None, None), lambda asked: _scaled_kernel[(4,)](x[1024:], fixed.table, y[2048:], 1.0, 1024, TILE = 256))
    assert not s.refused, s.refused
    x2, y2, _ = vectors(8192)
    want = y2.clone()
    want[2048:3072] = x2[1024:2048] + fixed.table[:1024]
    assert s.run(*one(), 0, [], (x2, y2, None, None))[0] == 1
    assert torch.equal(y2, want)


def test_a_step_brings_its_own_tensor(fixed):
    """An index list of the step's own (``own``), after the run's slots."""
    s = sites(fixed)
    x, y, mine = vectors()
    s.record(0, [0], [mine], [], (x, y, None, None), lambda asked: _scaled_kernel[(16,)](mine, fixed.table, y, 1.0, 4096, TILE = 256))
    other = torch.randn(4096, device = DEV)
    assert s.run(*one(own = other.data_ptr()), 0, [], (x, y, None, None))[0] == 1
    assert torch.equal(y, other + fixed.table)


@pytest.mark.parametrize("why", ["a tensor nobody named", "an operation of PyTorch's", "the standard launcher", "the tuner", "the site itself"])
def test_what_cannot_be_kept_is_run_and_not_kept(why, fixed):
    """A site that launches what the record would not have, or at a tensor nobody named, still does its work and is not kept."""
    s = sites(fixed)
    x, y, stranger = vectors()

    def site(asked):
        if why == "a tensor nobody named":
            _scaled_kernel[(16,)](stranger, fixed.table, y, 1.0, 4096, TILE = 256)
        elif why == "an operation of PyTorch's":
            _scaled_kernel[(16,)](x, fixed.table, y, 1.0, 4096, TILE = 256)
            y.add_(1.0)
        elif why == "the standard launcher":
            _scaled_kernel.jit_fn[(16,)](x, fixed.table, y, 1.0, 4096, TILE = 256)
        elif why == "the tuner":
            from pyjuice.layer.kernels import autotune
            autotune.best_of([(1, lambda: _scaled_kernel[(16,)](x, fixed.table, y, 1.0, 4096, TILE = 256))])
            _scaled_kernel[(16,)](x, fixed.table, y, 1.0, 4096, TILE = 256)
        else:
            _scaled_kernel[(16,)](x, fixed.table, y, 1.0, 4096, TILE = 256)
            kernel_launcher.RECORDING and kernel_launcher.RECORDING.fail("it goes by more than its numbers")
    s.record(0, [0], [None], [], (x, y, None, None), site)
    want = (stranger if why == "a tensor nobody named" else x) + fixed.table + (1.0 if why == "an operation of PyTorch's" else 0.0)
    assert torch.equal(y, want)
    assert len(s.engine) == 0 and 0 in s.refused, s.refused
    assert kernel_launcher.RECORDING is None
    for _ in range(launches.TRIES + 1):                                         # (tried a few times, then left alone; the site runs every time)
        y.zero_()
        s.record(0, [0], [None], [], (x, y, None, None), site)
        assert torch.equal(y, want)
    assert s.refused[0][0] == launches.TRIES


def test_a_site_that_raises_leaves_nothing_open(fixed):
    s = sites(fixed)
    x, y, _ = vectors()

    def site(asked):
        raise KeyError("no")
    with pytest.raises(KeyError):
        s.record(0, [0], [None], [], (x, y, None, None), site)
    assert kernel_launcher.RECORDING is None and len(s.engine) == 0
    s.record(0, [0], [None], [], (x, y, None, None), lambda asked: _scaled_kernel[(16,)](x, fixed.table, y, 1.0, 4096, TILE = 256))
    assert len(s.engine) == 1


def test_one_site_is_recorded_at_a_time(fixed):
    """A site run while another is recorded -- by it, or by another thread -- runs, and is not kept; nor are its launches taken for the other's."""
    s, other = sites(fixed), sites(fixed)
    x, y, z = vectors()
    launch = lambda out: _scaled_kernel[(16,)](x, fixed.table, out, 1.0, 4096, TILE = 256)
    ran = []

    def inner():
        other.record(0, [0], [None], [], (x, z, None, None), lambda asked: (ran.append(asked), launch(z)))

    def site(asked):
        launch(y)
        t = threading.Thread(target = inner)
        t.start()
        t.join()
    s.record(0, [0], [None], [], (x, y, None, None), site)
    assert ran == [None] and len(other.engine) == 0 and torch.equal(z, x + fixed.table)
    assert len(s.engine) == 0 or len(s.engine.arguments(0, [0], [0], [], (x, y, None, None))) == 1       # (the other thread's is not this one's)
    s.record(1, [0], [None], [], (x, y, None, None), lambda asked: (launch(y), inner()))
    assert ran == [None, None] and 1 in s.refused                                 # (its own launch at a tensor nobody named)
    inner()
    assert ran[2] is not None and len(other.engine) == 1


def test_nothing_is_issued_into_a_graph_being_captured(fixed):
    """While a CUDA graph is captured every launch is its site's own: what the graph then holds is what the sites launch."""
    x, y, _ = vectors()
    ran, alone = [], launches.Site(2, launches.Tables(lambda: (fixed,)))

    def make():
        ran.append(1)
        _scaled_kernel[(16,)](x, fixed.table, y, 1.0, 4096, TILE = 256)
    for _ in range(3):
        alone((0,), (x, y), make)
    assert len(ran) == 1 and launches.available(DEV)                              # (recorded, then issued)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert not launches.available(DEV)
        alone((0,), (x, y), make)
    assert len(ran) == 2 and launches.available(DEV)
    x.fill_(2.0)
    y.zero_()
    graph.replay()
    assert torch.equal(y, x + fixed.table)


def test_which_slots_are_one_tensor_is_in_the_key(fixed):
    """Recorded where ``x`` and ``z`` were one tensor, a launch does not say which of them it read: it is not used where they are two, or one is missing."""
    s = sites(fixed)
    x, y, z = vectors()
    s.record(0, [0], [None], [], (x, y, x, None), lambda asked: _scaled_kernel[(16,)](x, fixed.table, y, 1.0, 4096, TILE = 256))
    assert s.run(*one(), 0, [], (x, y, z, None))[0] != 1
    assert s.run(*one(), 0, [], (x, y, None, None))[0] != 1
    assert s.run(*one(), 0, [], (z, y, z, None))[0] == 1


def test_a_shape_that_counts_is_in_the_key(fixed):
    s = sites(fixed, shaped = ("x",))
    x, y, _ = vectors()
    s.record(0, [0], [None], [], (x, y, None, None), lambda asked: _scaled_kernel[(16,)](x, fixed.table, y, 1.0, 4096, TILE = 256))
    assert s.run(*one(), 0, [], (x.view(64, 64), y, None, None))[0] != 1
    assert s.run(*one(), 0, [], (x.view(torch.int32), y, None, None))[0] != 1
    assert s.run(*one(), 0, [], (x, y.view(64, 64), None, None))[0] == 1             # (`y`'s does not)


@pytest.mark.parametrize("what", ["where it starts", "its type"])
def test_a_tensors_type_and_alignment_are_in_the_key(what, fixed):
    """Triton compiles a kernel for every type, and for pointers at multiples of 16 bytes one of their own: what was kept of one is not issued where another belongs."""
    s = sites(fixed)
    x, y, _ = vectors(4098)
    plain, other = x[:4096], x[2:] if what == "where it starts" else torch.randint(-9, 9, (4096,), dtype = torch.int32, device = DEV)
    for k, given in enumerate((plain, other)):
        assert s.run(*one(), 0, [], (given, y, None, None))[0] != 1
        s.record(0, [0], [None], [], (given, y, None, None), lambda asked: _scaled_kernel[(16,)](given, fixed.table, y, 1.0, 4096, TILE = 256))
        assert len(s.engine) == k + 1 and not s.refused
    functions = [s.engine.arguments(0, [0], [0], [], (given, y, None, None))[0][0] for given in (plain, other)]
    assert functions[0] != functions[1]
    for given in (plain, other):                                                  # (both are there, each its own)
        y.zero_()
        assert s.run(*one(), 0, [], (given, y, None, None))[0] == 1
        assert torch.equal(y[:4096], given + fixed.table)


def test_an_index_list_out_of_line_is_not_kept(fixed):
    """A step's own lists start at multiples of 16 bytes: no key would say that one does not."""
    s = sites(fixed)
    x, y, mine = vectors(4100)
    x, y = x[:4096], y[:4096]
    for start, kept in ((1, 0), (4, 1)):
        s.record(0, [0], [mine[start:]], [], (x, y, None, None), lambda asked: _scaled_kernel[(16,)](mine[start:], fixed.table, y, 1.0, 4096, TILE = 256))
        assert len(s.engine) == kept and torch.equal(y, mine[start:start + 4096] + fixed.table)
        assert kept or "16 bytes" in s.refused[0][1]
    assert s.run(*one(own = mine[4:].data_ptr()), 0, [], (x, y, None, None))[0] == 1
    assert s.run(*one(own = mine[1:].data_ptr()), 0, [], (x, y, None, None))[0] != 1


def test_the_tables_are_walked_for_a_reason():
    """For a tensor nobody named every table is gone through -- tens of milliseconds where an automaton is large --: not where the recording has failed already, and less and less
    often where it was in vain; one made late is found all the same."""
    fixed, walked = Fixed(4096), []
    s = launches.Sites(SLOTS, (), (), launches.Tables(lambda: walked.append(1) or (fixed,)))
    x, y, stranger = vectors()

    def record(site, table, spoiled = False):
        def make(asked):
            if spoiled:
                y.zero_()
            _scaled_kernel[(16,)](x, table, y, 1.0, 4096, TILE = 256)
        s.record(site, [0], [None], [], (x, y, None, None), make)
        assert torch.equal(y, x + table)
        return site not in s.refused
    assert record(0, fixed.table) and len(walked) == 1
    assert not any(record(1 + k, stranger, spoiled = True) for k in range(10)) and len(walked) == 1
    assert not any(record(11 + k, stranger) for k in range(10)) and len(walked) == 4      # (the first, the third and the seventh)
    fixed.late = torch.ones(4096, device = DEV)
    assert any(record(30, fixed.late) for _ in range(launches.TRIES))
    assert record(31, fixed.late)


def test_scratch_that_shrank_is_not_written_past(fixed):
    s = sites(fixed, scratch = ("space",))
    x, _, _ = vectors()
    space = torch.empty(8192, device = DEV)
    s.record(0, [0], [None], [], (x, None, None, space), lambda asked: _scaled_kernel[(16,)](x, fixed.table, space[4096:8192], 1.0, 4096, TILE = 256))
    assert s.run(*one(), 0, [], (x, None, None, torch.empty(6000, device = DEV)))[0] != 1
    larger = torch.empty(9000, device = DEV)
    assert s.run(*one(), 0, [], (x, None, None, larger))[0] == 1
    assert torch.equal(larger[4096:8192], x + fixed.table)


def test_what_a_site_asked_of_the_tables_is_in_the_key(fixed):
    """The most of the entries a site asked for, in :func:`~pyjuice.utils.launches.bounded` steps; an exact table's as they are."""
    s = sites(fixed, exact = (1,))
    x, y, _ = vectors()
    given = (x, y, None, None)

    def sizes(a, b):
        return [np.asarray(a, dtype = np.int64), np.asarray(b, dtype = np.int64)]

    def site(asked):
        asked += [(0, [0, 2], None), (0, [1], [2]), (1, [1], None)]
        _scaled_kernel[(16,)](x, fixed.table, y, 1.0, 4096, TILE = 256)
    s.record(0, [0], [None], sizes([5, 9, 6], [0, 7]), given, site)
    assert s.run(*one(), 0, sizes([1, 9, 6], [3, 7]), given)[0] == 1                 # (the entry behind the most, and one not asked for)
    assert s.run(*one(), 0, sizes([5, 9, 7], [0, 7]), given)[0] != 1                 # (9 x 6 = 54 -> 56, 9 x 7 = 63 -> 64)
    assert s.run(*one(), 0, sizes([5, 9, 5], [0, 7]), given)[0] != 1                 # (45 -> 48)
    assert s.run(*one(), 0, sizes([5, 9, 6], [0, 8]), given)[0] != 1
    with pytest.raises(IndexError):
        s.run(*one(), 0, sizes([5, 9], [0, 7]), given)


def test_a_watched_module_starts_over_and_a_replaced_function_turns_it_off(fixed, monkeypatch):
    module = types.ModuleType("pyjuice_launches_test_watched")
    kernel = object()                                                           # (no function, and yet what a site launches)
    module.TILE, module.site, module.kernel = 16, len, kernel
    monkeypatch.setitem(sys.modules, module.__name__, module)
    launches.watch(module.__name__)
    s = sites(fixed)
    x, y, _ = vectors()

    def record():
        s.record(0, [0], [None], [], (x, y, None, None), lambda asked: _scaled_kernel[(16,)](x, fixed.table, y, 1.0, 4096, TILE = 256))
    record()
    assert s.run(*one(), 0, [], (x, y, None, None))[0] == 1
    with monkeypatch.context() as m:
        m.setattr(module, "TILE", 32)
        assert launches.available(DEV)
        assert s.run(*one(), 0, [], (x, y, None, None))[0] != 1
        record()
        assert s.run(*one(), 0, [], (x, y, None, None))[0] == 1
    assert s.run(*one(), 0, [], (x, y, None, None))[0] != 1
    with monkeypatch.context() as m:
        m.setattr(module, "site", max)
        assert not launches.available(DEV)
        m.setattr(module, "site", min)
        assert not launches.available(DEV)
    assert launches.available(DEV)
    with monkeypatch.context() as m:
        m.setattr(module, "kernel", object())
        assert not launches.available(DEV)
    assert launches.available(DEV) and module.kernel is kernel
    before = launches.version
    module.lately = types.ModuleType("lately")                                  # (a submodule imported when it is first needed)
    assert launches.available(DEV) and launches.version == before


def test_bounded_is_one_function():
    """Python's and C++'s, at and around every step: never below, never past the next power of 2, and few values an octave."""
    c = launches.core().bounded
    for x in [*range(0, 3000), *(2 ** k + d for k in range(11, 40) for d in (-1, 0, 1, 77))]:
        b = launches.bounded(x)
        assert b == c(x) and x <= b and (x == 0) == (b == 0)
        assert b <= max(4, x + max(3, x // 8)) and (x < 3 or b <= 1 << (x - 1).bit_length())
        assert launches.bounded(b) == b
    assert len({launches.bounded(x) for x in range(1025, 2049)}) == 8


def test_a_site_on_its_own(fixed):
    """:class:`~pyjuice.utils.launches.Site`: issued once it was recorded for its numbers; a fill is a launch of it."""
    site = launches.Site(2, launches.Tables(lambda: (fixed,)))
    ran = []

    def ask(scale, x, y):
        def make():
            ran.append(scale)
            launches.fill(y, 3.5)
            _scaled_kernel[(8,)](x, fixed.table, y, float(scale), 2048, TILE = 256)
        site((scale,), (x, y), make)
    for scale, times in ((2, 3), (4, 3), (2, 1)):
        for _ in range(times):
            x, y, want = vectors()
            ask(scale, x, y)
            want.fill_(3.5)
            _scaled_kernel[(8,)](x, fixed.table, want, float(scale), 2048, TILE = 256)
            assert torch.equal(y, want)
    assert ran == [2, 4, 4]                                                      # (4: run, then recorded)


def test_a_site_on_its_own_with_a_count(fixed):
    """``counted``: the site is given the first of its numbers, and what it launches kept for every value of it decided the same."""
    site = launches.Site(2, launches.Tables(lambda: (fixed,)))
    ran = []

    def ask(programs, scale, x, y):
        def make(count):
            ran.append((int.__int__(count), type(count) is launches.Count))      # (looked at without a use that counts)
            tile = 256 if count >= 4 else 128
            _scaled_kernel[(count,)](x, fixed.table, y, float(scale), 4096, TILE = tile)
        site((programs, scale), (x, y), make, counted = True)
    for programs, scale in ((8, 2), (5, 2), (16, 2), (4, 2), (3, 2), (2, 2), (1, 2), (7, 3), (6, 3), (9, 3)):
        x, y, want = vectors()
        ask(programs, scale, x, y)
        tile = 256 if programs >= 4 else 128
        _scaled_kernel[(programs,)](x, fixed.table, want, float(scale), 4096, TILE = tile)
        assert torch.equal(y[:programs * tile], want[:programs * tile]), (programs, scale)
    # 8: recorded for 4 and more; 3: no launch is kept for it yet, run, then 2 recorded for 3 and fewer; the other scale: run, then recorded
    assert ran == [(8, True), (3, False), (2, True), (7, False), (6, True)]


@pytest.mark.parametrize("dtype, value", [(torch.float32, -float("inf")), (torch.float32, 0.0), (torch.int32, -7), (torch.int64, 0), (torch.int8, 0), (torch.int64, 5), (torch.bfloat16, 1.0)])
def test_fill_is_a_fill(dtype, value):
    for n in (64, 6, 3):
        t = torch.ones(n + 8, dtype = dtype, device = DEV)
        want = t.clone()
        want[4:4 + n] = value
        launches.fill(t[4:4 + n], value)
        assert torch.equal(t, want)
    t = torch.ones(8, 8, dtype = dtype, device = DEV)
    launches.fill(t[:, 2:4], value)                                             # (a stretch that is not contiguous)
    assert (t[:, 2:4] == value).all() and (t[:, :2] == 1).all() and (t[:, 4:] == 1).all()


def test_pieces_are_of_one_allocation():
    c = launches.core()
    pieces = c.Pieces([(torch.int8, [3, 5]), (torch.float32, [7]), (torch.int64, [2, 1, 2]), (torch.float32, [0]), (torch.int32, [1])])
    *made, whole = pieces.make(DEV.index)
    assert [(t.dtype, list(t.shape)) for t in made] == [(torch.int8, [3, 5]), (torch.float32, [7]), (torch.int64, [2, 1, 2]), (torch.float32, [0]), (torch.int32, [1])]
    assert whole.nbytes == pieces.bytes == 16 + 32 + 32 + 0 + 16
    for i, t in enumerate(made):
        assert t.is_contiguous() and t.data_ptr() % 16 == 0 and t.untyped_storage()._cdata == whole.untyped_storage()._cdata
        t.fill_(i + 1)
    assert all((t == i + 1).all() for i, t in enumerate(made))                  # (none over another)
    del whole
    assert (made[1] == 2).all()                                                 # (each keeps the allocation)


def test_arrays_go_up_in_one_copy():
    rng = np.random.default_rng(0)
    arrays = [rng.integers(-9, 9, 7), rng.integers(-9, 9, (3, 5)).astype(np.int32), rng.random(4) < 0.5, np.zeros(0, dtype = np.int64), rng.random((2, 2)).astype(np.float32),
              rng.integers(-9, 9, 50000)]
    want = [a.copy() for a in arrays]
    *up, whole = launches.core().upload(arrays, DEV.index)
    for a in arrays:
        a[...] = 0                                                              # (the arrays are the caller's again)
    for t, w in zip(up, want):
        assert t.shape == w.shape and t.device == DEV and t.data_ptr() % 16 == 0
        assert (t.cpu().numpy() == w).all() and t.cpu().numpy().dtype == w.dtype
    with pytest.raises(ValueError):
        launches.core().upload([np.zeros(3, dtype = np.complex64)], DEV.index)
    with pytest.raises(ValueError):
        launches.core().upload([np.zeros((3, 3))[:, 1]], DEV.index)


def test_the_host_reads_what_the_stream_left():
    r = launches.core().Readback()
    with pytest.raises(RuntimeError):
        r.wait()
    for n in (5, 3000, 40):
        t = torch.arange(n, dtype = torch.int64, device = DEV)
        for _ in range(50):
            t += 1
        r.start(t)
        t.zero_()                                                               # (after the copy, in the stream's order)
        first = r.wait()
        assert (first == np.arange(n) + 50).all()
        r.start(t)
        assert (r.wait() == 0).all() and (first == np.arange(n) + 50).all()    # (what was read is a copy)


def test_a_count_notes_what_is_decided_by_it():
    """Comparisons narrow the counts a launch is right for, to those of the same answers; anything else done with the number is this count's alone."""
    C = launches.Count
    for n in range(1, 40):
        for k in (1, 3, 4):
            for b in range(0, 130, 7):
                for op in ("__lt__", "__le__", "__gt__", "__ge__"):
                    c = C(n)
                    x = c * k
                    answer = getattr(x, op)(b)
                    assert answer == getattr(n * k, op)(b)
                    low, high = c.bounds
                    assert low <= n <= high
                    same = [m for m in range(1, 200) if getattr(m * k, op)(b) == answer]
                    assert all(low <= m <= high for m in same) and (high > 199 or high == max(same)) and (low == 1 or low == min(same))
    c = C(5)
    assert min(c * 4, 7) == 7 and c.bounds == [2, 1 << 40]                     # (which of the two: by a comparison)
    assert max(1, c) == 5 and type(max(1, c)) is C and (3 * c * 2).b == 6
    for spoil in (lambda x: x + 1, lambda x: 1 + x, lambda x: x - 1, lambda x: x // 2, lambda x: 7 // x, lambda x: x % 2, lambda x: -x, lambda x: int(x), lambda x: hash(x), lambda x: {x: 1},
                  lambda x: x == 5, lambda x: x.bit_length(), lambda x: f"{x}", lambda x: x * 2.0, lambda x: x * 0, lambda x: x * x, lambda x: x ** 2,
                  lambda x: divmod(x, 2), lambda x: x < 5.5, lambda x: x & 3, lambda x: x << 1, lambda x: float(x), lambda x: abs(x), lambda x: x / 2):
        c = C(5)
        assert spoil(c * 1) == spoil(5)
        assert c.bounds == [5, 5]


def test_a_number_that_is_not_another():
    """``==`` and ``!=`` note which side of the other the number is; a number that is there at all, that it is not 0."""
    for spoken, bounds in ((lambda x: x != 4, [5, 1 << 40]), (lambda x: x == 9, [1, 8]), (lambda x: bool(x), [1, 1 << 40]), (lambda x: x == 5, [5, 5]), (lambda x: x * 2 == 9, [5, 1 << 40])):
        c = launches.Count(5)
        assert spoken(c) == spoken(5) and c.bounds == bounds
    none = launches.Count(0, launches.Number(0, 1, 0))
    assert not none and none == 0 and none.bounds == [0, 0]


def _decided(n, x, y, k: int) -> tuple:
    """What some launch site makes of a count ``n``, two sizes and a constant: tiles by capped powers of two, grids by ``host_cdiv``, how many tiles two sizes have together and how they
    are shared out, comparisons of any and of their products."""
    if x == 0 or not y:
        return ("none",)
    tile = min(256, max(16, host_next_power_of_2(x) // k))
    across, side = host_cdiv(x, tile), 32 if x >= 32 or y >= 32 else 16
    tiles, want = host_cdiv(x, side) * host_cdiv(y, side), 40
    split = 1 if tiles == 1 or n * k >= want else min(tiles, host_cdiv(want, n * k))
    group = host_cdiv(tiles, max(1, split))
    out = ("tiles", tile, side, split, group, host_cdiv(tiles, group))
    if n * (7 * across) <= 900 and n * k > 3:
        return out + ("a", n * k, across * 2)
    if n * (host_cdiv(x, 16) * 3) < 5000 or across > 9:
        return out + ("b", n, host_cdiv(across * 3, 3), min(64, host_next_power_of_2(y)))
    return out + ("c", host_cdiv(n * 4, 8), across)


def test_numbers_are_kept_for_what_is_decided_the_same():
    """For all values within the bounds a site leaves its numbers it decides as it did, and its grids are the formulas it left."""
    C, N = launches.Count, launches.Number
    rng, wide, held, off = np.random.default_rng(0), 0, 0, 0
    for _ in range(1500):
        k = int(rng.choice([1, 2, 4]))
        numbers = [N(int(rng.integers(1, 60)))] + [N(int(rng.choice([0, 1, rng.integers(1, 40), rng.integers(1, 4000)])), place, 0) for place in (1, 2)]
        values = tuple(x.value for x in numbers)
        got = _decided(*(C(x.value, x) for x in numbers), k)
        assert got == _decided(*values, k)
        forms = [(v.of.place, v.a, v.b, v.c) if type(v) is C else launches._plain(v) for v in got]
        bounds, conditions = [x.bounds for x in numbers], [c for x in numbers for c in x.conditions]
        assert all(low <= v <= high for v, (low, high) in zip(values, bounds))
        for _ in range(12):
            reach = [(low, min(high, 9000)) if rng.random() < 0.5 else (max(low, v // 3), min(high, 3 * v + 3)) for v, (low, high) in zip(values, bounds)]     # (anywhere, or near by)
            at = tuple(int(rng.integers(low, high + 1)) for low, high in reach)
            formula = lambda f: f[1] * -(-f[2] * at[f[0]] // f[3])
            if any((q * formula(u) * formula(w) <= v) != at_most for u, w, q, v, at_most in conditions):
                off += 1
                continue
            put_in = tuple(formula(f) if isinstance(f, tuple) else f for f in forms)
            assert put_in == _decided(*at, k), (got, at, bounds)
            held += 1
        wide += bounds[1][1] > bounds[1][0]
    assert wide > 1000 and held > 5000                                           # (most sizes stand for others)


def test_a_product_leaves_a_condition_on_both():
    """``k u w`` against a limit: what is left says for every two values whether they are on the same side -- and nothing of either alone."""
    C, N = launches.Count, launches.Number
    rng, other = np.random.default_rng(1), 0
    for _ in range(200):
        n, x = N(int(rng.integers(1, 40))), N(int(rng.integers(1, 900)), 1, 0)
        k, limit = int(rng.integers(1, 5)), int(rng.integers(1, 2500))
        decide = lambda n, x: n * (k * host_cdiv(x, 16)) <= limit
        side = decide(C(n.value, n), C(x.value, x))
        assert side == decide(n.value, x.value) and n.bounds == [1, 1 << 40] and x.bounds == [0, 1 << 40]
        (u, w, q, v, at_most), = n.conditions
        for _ in range(20):
            at = int(rng.integers(1, 80)), int(rng.integers(1, 1800))
            formula = lambda f: f[1] * -(-f[2] * at[f[0]] // f[3])
            assert ((q * formula(u) * formula(w) <= v) == at_most) == (decide(*at) == side)
            other += decide(*at) != side
    assert other > 300


def test_a_launch_is_kept_for_the_sizes_it_is_right_for(fixed):
    """A site that asks for a size of the query's and launches so many tiles for it: recorded at one, issued at every size that would have been tiled so, over as many programs as that
    one takes; a size it passes to the kernel is in the key."""
    s, ran = sites(fixed), []

    def ask(entries, x, y, passed: bool):
        tables = [np.asarray(entries, dtype = np.int64)]
        site_ = int(passed)

        def site(asked):
            size = launches.bounded(max(entries))
            if asked is not None:
                number = launches.Number(size, 1, 0)
                asked.append((0, [0, 1, 2], None, number))
                size = launches.Count(size, number)
            tile = min(256, max(64, host_next_power_of_2(size)))
            _scaled_kernel[(host_cdiv(size, tile),)](x, fixed.table, y, 3.0, size if passed else 4096, TILE = tile)
        if s.run(np.full(1, site_, dtype = np.int64), *one()[1:], 0, tables, (x, y, None, None))[0] != 1:
            ran.append(max(entries))
            s.record(site_, [0], [None], tables, (x, y, None, None), site)
        return launches.bounded(max(entries))
    for passed in (False, True):
        ran.clear()
        for entries in ((300, 7, 9), (5, 700, 600), (4000, 1, 1), (40, 60, 2), (1, 64, 3), (100, 90, 120), (257, 3, 3), (128, 65, 1), (300, 7, 9)):
            x, y, want = vectors()
            y.zero_(), want.zero_()
            size = ask(entries, x, y, passed)
            tile = min(256, max(64, host_next_power_of_2(size)))
            _scaled_kernel[(host_cdiv(size, tile),)](x, fixed.table, want, 3.0, size if passed else 4096, TILE = tile)
            assert torch.equal(y, want), entries
        assert ran == ([300, 700, 4000, 60, 64, 120, 257, 128] if passed else [300, 60, 120]), ran     # (three tiles; past 128 one for all)
    assert not s.refused


def test_a_launch_is_kept_for_the_counts_it_is_right_for(fixed):
    """A grid of so many programs for each: recorded at one count, issued at the others that would have been launched so; at a count decided otherwise the site runs."""
    s = sites(fixed)
    ran = []

    def ask(count, x, y):
        numbers = np.asarray([[count]], dtype = np.int64)
        step = (np.zeros(1, dtype = np.int64), numbers, np.zeros((1, 1), dtype = np.int64))
        if s.run(*step, 0, [], (x, y, None, None))[0] != 1:
            ran.append(count)
            c = launches.Count(count)

            def site(asked):
                n = c if asked is not None else count
                scale = 2.0 if n * 2 <= 12 else 5.0                             # (few of them another way)
                _scaled_kernel[(n * 2,)](x, fixed.table, y, scale, 4096, TILE = 128)
            s.record(0, [count], [None], [], (x, y, None, None), site, c)
    for count in (3, 1, 6, 7, 16, 9, 2, 6):
        x, y, want = vectors()
        y.zero_(), want.zero_()
        ask(count, x, y)
        _scaled_kernel[(count * 2,)](x, fixed.table, want, 2.0 if count <= 6 else 5.0, 4096, TILE = 128)
        assert torch.equal(y, want), count
    assert ran == [3, 7] and len(s.engine) == 2


def test_a_count_a_kernel_is_given_is_that_count_alone(fixed):
    s = sites(fixed)
    x, y, _ = vectors()
    for count in (4, 5, 4):
        numbers = (np.zeros(1, dtype = np.int64), np.asarray([[count]], dtype = np.int64), np.zeros((1, 1), dtype = np.int64))
        if s.run(*numbers, 0, [], (x, y, None, None))[0] != 1:
            c = launches.Count(count)
            s.record(0, [count], [None], [], (x, y, None, None), lambda asked: _scaled_kernel[(c,)](x, fixed.table, y, 1.0, c, TILE = 256), c)
            assert c.bounds == [count, count]
    assert len(s.engine) == 2 and not s.refused

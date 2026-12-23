// Launches kept by the site that made them and issued again without it (`pyjuice.utils.launches`, whose docstring says when that is right).
//
// RECORDING. While a site runs under `Engine.begin(..)` .. `Engine.end(..)`, every launch it makes is taken down: Triton's by `triton`, which its fast
// launcher calls (`launch_bind.cpp`: with the compiled kernel, the values it runs with and the tensors they were); an extension's by `note`, which its
// `PJ_NOTE` calls (`launch_note.cuh`), `call(..)` having said which tensors the site passes it; a fill by `fill`. An address among a launch's arguments
// is a tensor's that moves -- a SLOT of the run's, plus an offset -- or that of a table that never changes, which the record then holds. One that belongs to
// no tensor the site passed makes the recording fail, and so does any operation of PyTorch's but a view: nothing is guessed.
//
// RUNNING. An `Engine` holds sites. A site's launches are a function of whole numbers -- those of the step that asks for it, and what it read of the
// query's TABLES (the most of some entries: `Reading`) -- and of which slots are the same tensor and what shapes those are that say more than
// where they are. For every such key it has had, the launches the site made under it. `run(..)` goes through a query's steps: a key a step's
// site has had is launched, its slots' addresses put in; at the first one it has not had it stops and says so, for the site to run -- and be
// recorded, if the key has come before: recording takes about as long again as running the site, and under a wide automaton most keys never return.
#include <torch/extension.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/record_function.h>
#include <cuda.h>
#include <torch/csrc/Dtype.h>
#include <torch/csrc/autograd/python_variable.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

namespace py = pybind11;
using Ints = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

void check(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return;
    const char* name = nullptr;
    cuGetErrorName(r, &name);
    throw std::runtime_error(std::string("pyjuice launches: ") + what + ": " + (name ? name : "an unknown error"));
}

constexpr int64_t ALIGNED = 16;                                          // (Triton compiles a kernel for pointers at multiples of so many bytes)

struct Place { uint32_t at; int32_t slot; int64_t add; };                // 8 bytes at `at` of a launch's arguments: slot's address + add

// a grid's axis: so many programs as it had, or (`of`: 0 the step's count, k the k-th reading of its site) a ceil(b x / c) of that number x
struct Axis {
    int of = -1;
    int64_t a = 1, b = 1, c = 1;
    int64_t at(int64_t x) const { return a * ((b * x + c - 1) / c); }
};

struct Launch {
    CUfunction f = nullptr;                                              // none: a fill of `count` 4-byte numbers `value` (its one argument: where)
    unsigned value = 0;
    size_t count = 0;
    unsigned grid[3] = {1, 1, 1}, block[3] = {1, 1, 1}, shared = 0;
    Axis along[3];                                                       // where a grid's axis goes by a number of the step's
    bool dependent = false;                                              // may start before the launch ahead of it is done (its kernel waits)
    size_t size = 0;                                                     // bytes of arguments
    std::vector<int64_t> bytes;
    std::vector<Place> places;
    char* data() { return reinterpret_cast<char*>(bytes.data()); }
    const char* data() const { return reinterpret_cast<const char*>(bytes.data()); }
};

// where a kernel's arguments lie in the buffer the driver takes: (offset, size) each
const std::vector<std::pair<size_t, size_t>>& arguments(CUfunction f) {
    static std::unordered_map<CUfunction, std::vector<std::pair<size_t, size_t>>> known;
    auto it = known.find(f);
    if (it != known.end()) return it->second;
    std::vector<std::pair<size_t, size_t>> out;
    for (size_t i = 0;; i++) {
        size_t at = 0, size = 0;
        if (cuFuncGetParamInfo(f, i, &at, &size) != CUDA_SUCCESS) break;
        out.emplace_back(at, size);
    }
    return known.emplace(f, std::move(out)).first->second;
}

bool on_device(int64_t address) {
    CUmemorytype type;
    return address > 0xffffffffll && cuPointerGetAttribute(&type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, (CUdeviceptr)address) == CUDA_SUCCESS &&
           type == CU_MEMORYTYPE_DEVICE;
}

// ---------------------------------------------------------------------------------------------------------------- recording

struct Whose { int32_t slot; int64_t add; };                             // slot < 0: an address that stays

// what a compiled kernel of Triton's is to the driver, and the kinds of its arguments in the order it takes values ('p' an address, 'i' an integer, 'f' a number, 'c' none:
// a constant); empty `why`: its launches can be kept
struct Compiled { CUfunction f = nullptr; unsigned threads = 0, shared = 0; bool dependent = false; std::string kinds, why; py::object kernel; };

struct Recording {
    std::vector<Launch> launches;
    std::vector<std::tuple<int64_t, int64_t, int>> named;                // the slots' tensors: (address, bytes, slot)
    std::unordered_map<int64_t, int> starts;
    std::vector<bool> scratch;                                           // by slot
    std::unordered_map<int, int64_t> needs;                              // the bytes read or written of a scratch slot
    std::unordered_map<int64_t, Whose> passed;                           // the tensors of the extension's call underway, by address
    bool within = false;                                                 // (a call underway)
    size_t of_call = 0;                                                  // the first launch of it
    int64_t made = 0;                                                    // the launches of Triton's taken down
    const std::thread::id thread = std::this_thread::get_id();           // (another thread's launches are not the site's)
    std::string failed;
    void fail(const std::string& why) { if (failed.empty()) failed = why; }
};
std::unique_ptr<Recording> recording;
bool open = false;                                                       // whether there is one (what the extensions and the launcher look at)
py::object* holds = nullptr;                                             // (tensor) -> whether it is a table that never changes: the recording underway's
std::unordered_map<int64_t, py::object>* tables_known = nullptr;         // ... those it said yes to before, by address: alive here, so no other tensor is there

Recording& underway() {
    if (!recording) throw std::runtime_error("pyjuice launches: no recording is underway");
    return *recording;
}
void fail(const std::string& why) { underway().fail(why); }

// whose an address of a tensor's is (`object`: the tensor): false, and the recording fails, for a tensor nobody named
bool whose(Recording& r, int64_t at, int64_t bytes, const at::Tensor& t, PyObject* object, Whose& out) {
    const auto exact = r.starts.find(at);
    if (at != 0 && exact != r.starts.end()) out = {exact->second, 0};
    else {
        int64_t best = 0;
        out = {-1, 0};
        if (at != 0 && bytes > 0)                                        // a stretch of a slot's: of the smallest that holds it
            for (const auto& [start, size, slot] : r.named)
                if (start < at && at < start + size && (out.slot < 0 || size < best)) { best = size; out = {slot, at - start}; }
    }
    if (out.slot >= 0) {
        if (r.scratch[out.slot]) { int64_t& n = r.needs[out.slot]; n = std::max(n, out.add + bytes); }
        return true;
    }
    if (at == 0) return true;                                            // (nothing there)
    if (bytes == 0 || tables_known->count(at)) return true;
    {
        const bool fine = py::cast<bool>((*holds)(py::reinterpret_borrow<py::object>(object)));
        if (!fine) {
            std::string sizes;
            for (int64_t d : t.sizes()) sizes += (sizes.empty() ? "" : ", ") + std::to_string(d);
            r.fail("a launch reads a tensor nobody named: " + std::string(c10::toString(t.scalar_type())) + " [" + sizes + "]");
            return false;
        }
        tables_known->emplace(at, py::reinterpret_borrow<py::object>(object));
    }
    return true;
}

void note(void* function, const unsigned* grid, const unsigned* block, size_t shared, int dependent, int n, const size_t* sizes, const void* const* at) {
    if (!recording || recording->thread != std::this_thread::get_id() || !recording->failed.empty()) return;
    Recording& r = *recording;
    if (n < 0) { r.fail("a launch of an extension's that cannot be kept"); return; }
    if (!r.within) { r.fail("a launch of an extension's outside a call the recording was told of"); return; }
    Launch o;
    o.f = reinterpret_cast<CUfunction>(function);
    for (int d = 0; d < 3; d++) { o.grid[d] = grid[d]; o.block[d] = block[d]; }
    o.shared = (unsigned)shared;
    o.dependent = dependent != 0;
    const auto& args = arguments(o.f);
    if ((int)args.size() != n) { r.fail("a launch of " + std::to_string(n) + " arguments, by the driver " + std::to_string(args.size())); return; }
    for (const auto& [offset, size] : args) o.size = std::max(o.size, offset + size);
    o.bytes.assign((o.size + 7) / 8, 0);
    for (int i = 0; i < n; i++) {
        const auto [offset, size] = args[i];
        if (size != sizes[i]) { r.fail("an argument of " + std::to_string(sizes[i]) + " bytes, by the driver " + std::to_string(size)); return; }
        std::memcpy(o.data() + offset, at[i], size);
        if (offset % 8) continue;
        for (size_t k = 0; k + 8 <= size; k += 8) {                      // (addresses are 8 bytes, on 8)
            int64_t v;
            std::memcpy(&v, o.data() + offset + k, 8);
            const auto it = r.passed.find(v);
            if (it != r.passed.end()) { if (it->second.slot >= 0) o.places.push_back({(uint32_t)(offset + k), it->second.slot, it->second.add}); }
            else if (on_device(v)) { r.fail("an extension's launch reads memory of no tensor passed to it"); return; }
        }
    }
    r.launches.push_back(std::move(o));
}

// the arguments of an extension's call about to be made, for its tensors -- or None: it is over
void call(const py::object& args) {
    Recording& r = underway();
    r.passed.clear();
    r.within = !args.is_none();
    r.of_call = r.launches.size();
    if (!r.within || !r.failed.empty()) return;
    for (const py::handle a : py::cast<py::tuple>(args)) {
        if (!THPVariable_Check(a.ptr())) continue;
        const at::Tensor& t = THPVariable_Unpack(a.ptr());
        if (!t.is_cuda()) continue;
        const int64_t at = (int64_t)(uintptr_t)t.data_ptr();
        Whose w{-1, 0};
        if (!whose(r, at, (int64_t)t.nbytes(), t, a.ptr(), w)) return;
        if (at) r.passed.emplace(at, w);                                 // (one address of two names: one of them, the same under a key, see `Engine::pattern`)
    }
}

// a number of Python's that stands for others (`pyjuice.utils.launches.Count`), as an axis; any other: none. Used as anything but an axis of a grid, it is `pin`ned: what is launched
// is this number's alone
PyObject* counted = nullptr;                                             // the class
Axis axis_of(PyObject* x) {
    Axis out;
    if ((PyObject*)Py_TYPE(x) != counted) return out;
    const py::handle h(x);
    out = {py::cast<int>(h.attr("of").attr("place")), py::cast<int64_t>(h.attr("a")), py::cast<int64_t>(h.attr("b")), py::cast<int64_t>(h.attr("c"))};
    return out;
}
void pin(PyObject* x) {
    if (!PyLong_CheckExact(x) && PyLong_Check(x) && PyObject_HasAttrString(x, "pin")) py::handle(x).attr("pin")();
}

// the launches of the extension's call underway have these for the first axes of their grids
void grid_of_call(const py::sequence& axes) {
    Recording& r = underway();
    if (!r.failed.empty()) return;
    if (!r.within) { r.fail("a grid of no call"); return; }
    for (size_t i = r.of_call; i < r.launches.size(); i++)
        for (size_t d = 0; d < axes.size(); d++) {
            const py::object x = axes[d];
            Launch& o = r.launches[i];
            if (!o.f || d > 2 || PyLong_AsLongLong(x.ptr()) != (long long)o.grid[d]) { r.fail("an extension's launch over another grid than it was said to have"); return; }
            o.along[d] = axis_of(x.ptr());
        }
}

// A launch of Triton's just made: the compiled kernel, the grid, what it ran with and the values those came from (a tensor: its address and itself). `describe`d
// the first time a kernel is seen
py::object* describe = nullptr;
void take_down(Recording& r, PyObject* kernel, PyObject* grid, PyObject* const* values, PyObject* const* ran, Py_ssize_t n) {
    static std::unordered_map<PyObject*, Compiled> seen;
    auto it = seen.find(kernel);
    if (it == seen.end()) {
        Compiled c;
        c.kernel = py::reinterpret_borrow<py::object>(kernel);
        const py::tuple about = (*describe)(c.kernel);
        c.why = py::cast<std::string>(about[0]);
        c.f = reinterpret_cast<CUfunction>(py::cast<uintptr_t>(about[1]));
        c.threads = py::cast<unsigned>(about[2]);
        c.shared = py::cast<unsigned>(about[3]);
        c.dependent = py::cast<bool>(about[4]);
        c.kinds = py::cast<std::string>(about[5]);
        it = seen.emplace(kernel, std::move(c)).first;
    }
    const Compiled& c = it->second;
    if (!c.why.empty()) { r.fail(c.why); return; }
    if ((Py_ssize_t)c.kinds.size() != n) { r.fail("a Triton launch of " + std::to_string(n) + " values, compiled for " + std::to_string(c.kinds.size())); return; }
    Launch o;
    o.f = c.f;
    const Py_ssize_t axes = PyTuple_GET_SIZE(grid);
    for (Py_ssize_t d = 0; d < 3; d++) {
        o.grid[d] = d < axes ? (unsigned)PyLong_AsLong(PyTuple_GET_ITEM(grid, d)) : 1;
        if (d < axes) {
            o.along[d] = axis_of(PyTuple_GET_ITEM(grid, d));
            if (o.along[d].of < 0) pin(PyTuple_GET_ITEM(grid, d));
        }
    }
    if (PyErr_Occurred()) { PyErr_Clear(); r.fail("a Triton launch over a grid that is no numbers"); return; }
    if ((size_t)o.grid[0] * o.grid[1] * o.grid[2] == 0) return;          // (Triton launches nothing then)
    o.block[0] = c.threads;
    o.shared = c.shared;
    o.dependent = c.dependent;
    const auto& args = arguments(o.f);
    for (const auto& [offset, size] : args) o.size = std::max(o.size, offset + size);
    o.bytes.assign((o.size + 7) / 8, 0);
    size_t k = 0;                                                        // the driver's argument
    for (Py_ssize_t i = 0; i < n; i++) {
        if (!PyLong_CheckExact(ran[i])) pin(ran[i]);
        if (c.kinds[i] == 'c') continue;
        if (k >= args.size()) { r.fail("a Triton launch of more arguments than the driver's " + std::to_string(args.size())); return; }
        const auto [offset, size] = args[k++];
        if (c.kinds[i] == 'p') {
            if (size != 8 || offset % 8) { r.fail("an address of " + std::to_string(size) + " bytes"); return; }
            if (!THPVariable_Check(values[i])) { r.fail("an address given to Triton as no tensor"); return; }
            const at::Tensor& t = THPVariable_Unpack(values[i]);
            if (!t.is_cuda()) { r.fail("a tensor of the host's given to Triton"); return; }
            const int64_t at = (int64_t)(uintptr_t)t.data_ptr();
            Whose w{-1, 0};
            if (!whose(r, at, (int64_t)t.nbytes(), t, values[i], w)) return;
            std::memcpy(o.data() + offset, &at, 8);
            if (w.slot >= 0) o.places.push_back({(uint32_t)offset, w.slot, w.add});
        } else if (c.kinds[i] == 'i') {
            const long long v = PyLong_AsLongLong(ran[i]);
            if (PyErr_Occurred() || (size < 8 && (v >= (1ll << (8 * size)) || v < -(1ll << (8 * size - 1))))) { PyErr_Clear(); r.fail("an integer too large for its argument"); return; }
            std::memcpy(o.data() + offset, &v, std::min<size_t>(size, 8));   // (little endian)
        } else {
            const double v = PyFloat_AsDouble(ran[i]);
            if (PyErr_Occurred()) { PyErr_Clear(); r.fail("a number that is none"); return; }
            const float v4 = (float)v;
            if (size == 4) std::memcpy(o.data() + offset, &v4, 4);
            else if (size == 8) std::memcpy(o.data() + offset, &v, 8);
            else { r.fail("a number of " + std::to_string(size) + " bytes"); return; }
        }
    }
    bool fits = args.size() <= k + 2;                                    // (past its own, a kernel may take the addresses of scratch memory: it has none, null)
    for (; k < args.size(); k++) fits = fits && args[k].second == 8;
    if (!fits) { r.fail("a Triton launch of fewer arguments than the driver's " + std::to_string(args.size())); return; }
    r.launches.push_back(std::move(o));
}

void triton(PyObject* kernel, PyObject* grid, PyObject* const* values, PyObject* const* ran, Py_ssize_t n) {
    if (!recording || recording->thread != std::this_thread::get_id()) return;
    recording->made++;
    if (!recording->failed.empty()) return;                              // (nothing more to know: a tensor nobody named is looked for in every table there is)
    try {                                                                // (the launch is made: whatever goes wrong here is the record's alone)
        take_down(*recording, kernel, grid, values, ran, n);
    } catch (py::error_already_set& e) {
        recording->fail(e.what());
    } catch (const std::exception& e) {
        recording->fail(e.what());
    }
    if (PyErr_Occurred()) { PyErr_Clear(); recording->fail("an error taking a launch down"); }
}

// `count` 4-byte numbers `value` from a tensor's start on: made, and taken down if a recording is underway
void fill(const py::object& tensor, unsigned value, size_t count) {
    if (count == 0) return;
    const at::Tensor& t = THPVariable_Unpack(tensor.ptr());
    const int64_t at = (int64_t)(uintptr_t)t.data_ptr();
    check(cuMemsetD32Async((CUdeviceptr)at, value, count, at::cuda::getCurrentCUDAStream().stream()), "a fill");
    if (!recording || recording->thread != std::this_thread::get_id() || !recording->failed.empty()) return;
    Whose w{-1, 0};
    if (!whose(*recording, at, (int64_t)t.nbytes(), t, tensor.ptr(), w)) return;
    Launch o;
    o.value = value;
    o.count = count;
    o.size = 8;
    o.bytes = {at};
    if (w.slot >= 0) o.places.push_back({0, w.slot, w.add});
    recording->launches.push_back(std::move(o));
}

// every operation of PyTorch's while a site is recorded: a view is none; any other is work the record would not have
std::unique_ptr<at::ObserverContext> operation(const at::RecordFunction& fn) {
    static const std::unordered_set<std::string> views = {
        "aten::slice", "aten::select", "aten::view", "aten::reshape", "aten::_reshape_alias", "aten::as_strided", "aten::narrow", "aten::unsqueeze", "aten::squeeze", "aten::expand", "aten::t",
        "aten::transpose", "aten::permute", "aten::detach", "aten::detach_", "detach", "detach_", "aten::alias", "aten::unbind", "aten::split", "aten::view_as", "aten::flatten"};
    if (recording && views.count(fn.name()) == 0) recording->fail(std::string("an operation of PyTorch's: ") + fn.name());
    return nullptr;
}

// ---------------------------------------------------------------------------------------------------------------- running

struct Key {
    std::vector<int64_t> v;
    bool operator==(const Key& o) const { return v == o.v; }
};
struct KeyHash {
    size_t operator()(const Key& k) const {
        uint64_t h = 0x9e3779b97f4a7c15ull ^ k.v.size();
        for (int64_t x : k.v) { h ^= (uint64_t)x; h *= 0xff51afd7ed558ccdull; h ^= h >> 32; }
        return h;
    }
};

// the most of a table's entries `a`, or of the products of its entries `a` and `b`, rounded up as `bounded` does unless `exact`. `free`: the key does not have it, what is kept says for
// which values it is
struct Reading { int table; std::vector<int32_t> a, b; bool exact, free; };

// whether k u w <= v (`at_most`), or not, `u` and `w` as an axis goes by its number
struct Condition { Axis u, w; int64_t k, v; bool at_most; };

struct Kept {
    int64_t least = 0, most = 0;                                         // the counts (a step's first number) it is right for
    bool bare = false;                                                   // nothing: the site is to be run under this key, whenever it comes
    std::vector<std::pair<int64_t, int64_t>> within;                     // ... and the values of the free readings (the others': any)
    std::vector<Condition> conditions;                                   // ... and what holds of two of its numbers together
    std::vector<Launch> launches;
    std::vector<std::pair<int, int64_t>> needs;                          // the bytes it takes of a slot whose size no number of the key says
};
struct Shape {                                                           // the keys that read the same
    std::vector<Reading> readings;
    std::unordered_map<Key, std::vector<Kept>, KeyHash> kept;
    bool ranged = false;                                                 // whether something was kept for more than one count
};
struct Site { std::vector<Shape> shapes; };

// `x` rounded up to a multiple of 4, of 1/8 of the power of 2 below it past 32: a launch's most lanes, a bound its kernels take, in few values
inline int64_t bounded(int64_t x) {
    int64_t g = 4;
    while (g * 16 <= x) g *= 2;
    return (x + g - 1) / g * g;
}

int64_t read(const Reading& r, const std::vector<std::pair<const int64_t*, py::ssize_t>>& tables) {
    const auto [t, n] = tables.at(r.table);
    int64_t most = 0;
    if (r.b.empty()) { for (int32_t i : r.a) { if (i < 0 || i >= n) throw std::out_of_range("pyjuice launches: a reading past its table"); most = std::max(most, t[i]); } }
    else for (size_t k = 0; k < r.a.size(); k++) {
        if (r.a[k] < 0 || r.a[k] >= n || r.b[k] < 0 || r.b[k] >= n) throw std::out_of_range("pyjuice launches: a reading past its table");
        most = std::max(most, t[r.a[k]] * t[r.b[k]]);
    }
    return r.exact ? most : bounded(most);
}

class Engine {
  public:
    // `slots`: how many tensors a run is given; `shaped`: those whose shape and type a site may go by; `scratch`: those that are as large as whoever asked last needed;
    // `holds`: (tensor) -> whether it is a table that never changes
    Engine(int slots, std::vector<int> shaped, const std::vector<int>& scratch, py::object holds) : n(slots), shaped(std::move(shaped)), scratch(slots, false), holds_(std::move(holds)) {
        for (int i : scratch) this->scratch.at(i) = true;
    }

    size_t size() const { return count; }
    void clear() { sites.clear(); tables.clear(); once.clear(); count = 0; }

    // A site about to run for a step, given these slots (and the step's own): its launches taken down from here to `end`
    void begin(const py::sequence& given, const py::sequence& own) {
        if (recording) throw std::runtime_error("pyjuice launches: a recording is underway");
        take(given);
        auto r = std::make_unique<Recording>();
        const int m = (int)own.size();
        r->scratch = scratch;
        r->scratch.resize(n + m, false);
        for (int i = 0; i < n + m; i++) {
            const py::object o = i < n ? py::object(given[i]) : py::object(own[i - n]);
            if (o.is_none()) continue;
            const at::Tensor& t = THPVariable_Unpack(o.ptr());
            const int64_t at = (int64_t)(uintptr_t)t.data_ptr(), size = (int64_t)t.nbytes();
            if (at == 0 || size == 0) continue;
            if (i >= n && at % ALIGNED) r->fail("an index list that does not start at a multiple of 16 bytes");     // (no key says so)
            r->named.emplace_back(at, size, i);
            r->starts.emplace(at, i);
        }
        recording = std::move(r);
        holds = &holds_;
        tables_known = &tables;
        observer = at::addThreadLocalCallback(at::RecordFunctionCallback(&operation).scopes({at::RecordScope::FUNCTION}));
        open = true;
    }

    // The site is done: its launches kept for the step's numbers and what it read of the run's tables (`asked`: (table, entries, entries or None, exact, least, most) each,
    // the last two the values it would have gone by the same: one alone, or the reading is a free one), if they can
    // be; else why not. `launched`: how many Triton says it made; -1: the site raised, nothing is kept; -2: under this key it is to be run as it is from now on. `least` .. `most`: the
    // counts (the first number) they are right for
    std::string end(int64_t site, const std::vector<int64_t>& numbers, const py::list& asked, const std::vector<Ints>& given_tables, int64_t launched,
                    int64_t least, int64_t most, const py::list& conditions) {
        open = false;
        at::removeCallback(observer);
        holds = nullptr;
        tables_known = nullptr;
        auto r = std::move(recording);
        if (!r) throw std::runtime_error("pyjuice launches: no recording is underway");
        const bool bare = launched == -2;
        if (launched < 0 && !bare) return "it raised";
        if (!bare && r->made != launched) r->fail(std::to_string(launched) + " launches of Triton's, " + std::to_string(r->made) + " of them seen");
        if (!bare && !r->failed.empty()) return r->failed;
        if (bare) { r->launches.clear(); r->needs.clear(); }
        std::vector<Reading> readings;
        std::vector<std::pair<int64_t, int64_t>> within;
        for (const py::handle a : asked) {
            const py::tuple x = py::cast<py::tuple>(a);
            auto entries = [](const py::handle h) {
                std::vector<int32_t> out;
                if (!h.is_none()) { const Ints v = py::cast<Ints>(h); out.assign(v.data(), v.data() + v.size()); }
                return out;
            };
            within.emplace_back(py::cast<int64_t>(x[4]), py::cast<int64_t>(x[5]));        // (0, 0: it was asked for as it is)
            readings.push_back({py::cast<int>(x[0]), entries(x[1]), entries(x[2]), py::cast<bool>(x[3]), within.back().first < within.back().second});
        }
        std::vector<std::pair<const int64_t*, py::ssize_t>> t;
        for (const Ints& a : given_tables) t.emplace_back(a.data(), a.size());
        if (site >= (int64_t)sites.size()) sites.resize(site + 1);
        Shape* shape = nullptr;
        for (Shape& s : sites[site].shapes) if (same(s.readings, readings)) shape = &s;
        if (!shape) { sites[site].shapes.push_back({std::move(readings), {}}); shape = &sites[site].shapes.back(); }
        const int64_t c = numbers.empty() ? 0 : numbers[0];
        if (c < least || c > most) return "a count out of its own bounds";
        std::vector<Condition> hold;
        for (const py::handle h : conditions) {
            const auto [u, w, k, v, at_most] = py::cast<std::tuple<std::array<int64_t, 4>, std::array<int64_t, 4>, int64_t, int64_t, bool>>(h);
            hold.push_back({{(int)u[0], u[1], u[2], u[3]}, {(int)w[0], w[1], w[2], w[3]}, k, v, at_most});
        }
        std::vector<Kept>& at = shape->kept[key_of(*shape, numbers.data(), numbers.size(), t)];      // (and the readings' `values`)
        for (size_t i = 0; i < within.size(); i++)
            if (shape->readings[i].free && (values[i] < within[i].first || values[i] > within[i].second)) return "a size out of its own bounds";
        for (const Launch& o : r->launches)
            for (int d = 0; d < 3; d++) if (o.along[d].of >= 0 && o.along[d].at(number(o.along[d].of, c)) != (int64_t)o.grid[d]) return "a grid that is not its numbers'";
        Kept made{least, most, bare, std::move(within), std::move(hold), std::move(r->launches), {r->needs.begin(), r->needs.end()}};
        if (!covers(*shape, made, c)) return "numbers out of their own conditions";
        const size_t before = at.size();
        at.erase(std::remove_if(at.begin(), at.end(), [&](const Kept& k) { return covers(*shape, k, c); }), at.end());   // (it was there, but asked for more scratch)
        shape->ranged = shape->ranged || made.least < made.most;
        at.push_back(std::move(made));
        count += at.size() - before;
        return "";
    }

    // The steps from `first` on: `site` [S], `numbers` [S, k], `own` [S, m] the addresses of a step's own slots (numbered after the run's), launched
    // while their keys are known. Returns (i, j): `i` the first step whose key is not (S: none); its site is to be recorded if j = i, else the sites of the steps i .. j - 1 are to be run
    // and no more (`again`). `tables`: int64 arrays; `given`: a tensor or None a slot. With a `base`, `own` are 4-byte entries past it (-1: none) instead of addresses.
    std::pair<int64_t, int64_t> run(const Ints& site, const Ints& numbers, const Ints& own, int64_t first, const std::vector<Ints>& tables, const py::sequence& given, int64_t base) {
        const int64_t S = site.shape(0), k = numbers.shape(1), m = own.shape(1);
        take(given);
        std::vector<std::pair<const int64_t*, py::ssize_t>> t;
        for (const Ints& a : tables) t.emplace_back(a.data(), a.size());
        address.resize(n + m);
        CUstream stream = at::cuda::getCurrentCUDAStream().stream();
        auto its = [&](int64_t i, int64_t j) { const int64_t v = own.data()[i * m + j]; return base == 0 ? v : v < 0 ? 0 : base + 4 * v; };
        auto aligned = [&](int64_t i) {
            int64_t off = 0;
            for (int64_t j = 0; j < m; j++) off |= its(i, j);
            return off % ALIGNED == 0;
        };
        auto known = [&](int64_t i) { return aligned(i) ? find(site.data()[i], numbers.data() + i * k, k, t) : nullptr; };
        auto to_record = [&](int64_t i) { return aligned(i) && again(site.data()[i], numbers.data() + i * k, k, t); };
        for (int64_t i = first; i < S; i++) {
            const Kept* found = known(i);
            if (!found || found->bare) {
                if (!found && to_record(i)) return {i, i};
                int64_t j = i + 1;                                           // (the steps behind it that run in Python too)
                for (; j < S; j++) { const Kept* next = known(j); if (next ? !next->bare : to_record(j)) break; }
                return {i, j};
            }
            for (int64_t j = 0; j < m; j++) address[n + j] = its(i, j);
            for (const Launch& o : found->launches) issue(const_cast<Launch&>(o), numbers.data()[i * k], stream);
        }
        return {S, S};
    }

    // One call of a site on its own: launched (1), or not: its key is not known, and the site is to be recorded (0) or to be run and no more (-1)
    int one(int64_t site, const std::vector<int64_t>& numbers, const py::sequence& given) {
        take(given);
        static const std::vector<std::pair<const int64_t*, py::ssize_t>> none;
        const Kept* found = find(site, numbers.data(), numbers.size(), none);
        if (!found) return again(site, numbers.data(), numbers.size(), none) ? 0 : -1;
        if (found->bare) return -1;
        const CUstream stream = at::cuda::getCurrentCUDAStream().stream();
        for (const Launch& o : found->launches) issue(const_cast<Launch&>(o), numbers.empty() ? 0 : numbers[0], stream);
        return 1;
    }

    // the arguments a run would pass for a step, launch by launch: (function, grid, block, shared memory, dependent, bytes); None: its key is not known
    py::object arguments_of(int64_t site, const std::vector<int64_t>& numbers, const std::vector<int64_t>& own, const std::vector<Ints>& tables, const py::sequence& given) {
        take(given);
        std::vector<std::pair<const int64_t*, py::ssize_t>> t;
        for (const Ints& a : tables) t.emplace_back(a.data(), a.size());
        const Kept* found = find(site, numbers.data(), numbers.size(), t);
        if (!found || found->bare) return py::none();
        address.resize(n);
        address.insert(address.end(), own.begin(), own.end());
        py::list out;
        for (Launch o : found->launches) {
            put(o);
            for (int d = 0; d < 3; d++) if (o.along[d].of >= 0) o.grid[d] = (unsigned)o.along[d].at(number(o.along[d].of, numbers.empty() ? 0 : numbers[0]));
            out.append(py::make_tuple((int64_t)(uintptr_t)o.f, py::make_tuple(o.grid[0], o.grid[1], o.grid[2]), py::make_tuple(o.block[0], o.block[1], o.block[2]), o.shared, o.dependent,
                                      py::bytes(o.data(), o.size)));
        }
        return out;
    }

  private:
    static bool same(const std::vector<Reading>& x, const std::vector<Reading>& y) {
        if (x.size() != y.size()) return false;
        for (size_t i = 0; i < x.size(); i++) if (x[i].table != y[i].table || x[i].a != y[i].a || x[i].b != y[i].b || x[i].exact != y[i].exact || x[i].free != y[i].free) return false;
        return true;
    }

    // the slots' addresses and sizes, and `pattern`: the device, which of them are one address, which are none, every one's type and where in 16 bytes it starts (Triton compiles
    // a kernel for pointers at multiples of 16, and another for others), and the shapes of `shaped`
    void take(const py::sequence& given) {
        if ((int)given.size() != n) throw std::invalid_argument("pyjuice launches: a tensor or None a slot");
        address.resize(n);
        bytes.resize(n);
        uint64_t h = 0x51afd7ed558ccd11ull;
        auto mix = [&h](uint64_t x) { h ^= x; h *= 0xff51afd7ed558ccdull; h ^= h >> 32; };
        mix((uint64_t)c10::cuda::current_device());                      // (a kernel is a device's)
        PyObject* const seq = given.ptr();
        const bool tuple = PyTuple_CheckExact(seq);
        size_t s = 0;
        for (int i = 0; i < n; i++) {
            PyObject* const v = tuple ? PyTuple_GET_ITEM(seq, i) : PyList_GET_ITEM(seq, i);
            const bool here = v != Py_None;
            if (here && !THPVariable_Check(v)) throw std::invalid_argument("pyjuice launches: a tensor or None a slot");
            const at::Tensor* const x = here ? &THPVariable_Unpack(v) : nullptr;
            address[i] = here ? (int64_t)(uintptr_t)x->data_ptr() : 0;
            bytes[i] = here ? (int64_t)x->nbytes() : 0;
            int j = 0;
            while (j < i && address[j] != address[i]) j++;
            mix(address[i] == 0 ? ~0ull : (uint64_t)j << 16 | (uint64_t)x->scalar_type() << 4 | (uint64_t)(address[i] % 16));
            if (s < shaped.size() && shaped[s] == i) {
                s++;
                if (here) { mix((uint64_t)x->scalar_type() + 1); for (int64_t d : x->sizes()) mix((uint64_t)d + 7); mix((uint64_t)x->dim() + 3); }
            }
        }
        pattern = (int64_t)h;
    }

    int64_t number(int of, int64_t count) const { return of == 0 ? count : values.at(of - 1); }

    // whether what is kept is right for this count and the `values` of the site's readings
    bool covers(const Shape& s, const Kept& x, int64_t c) const {
        if (c < x.least || c > x.most) return false;
        for (size_t i = 0; i < s.readings.size(); i++) if (s.readings[i].free && (values[i] < x.within[i].first || values[i] > x.within[i].second)) return false;
        for (const Condition& q : x.conditions) if ((q.k * q.u.at(number(q.u.of, c)) * q.w.at(number(q.w.of, c)) <= q.v) != q.at_most) return false;
        return true;
    }

    // the key of a step's numbers under what a site reads; and, in `values`, what it reads there
    Key key_of(const Shape& s, const int64_t* numbers, size_t k, const std::vector<std::pair<const int64_t*, py::ssize_t>>& t) const {
        Key key;
        key.v.reserve(1 + k + s.readings.size());
        key.v.push_back(pattern);
        if (k) key.v.insert(key.v.end(), numbers + 1, numbers + k);      // (the count: by the bounds of what is kept)
        values.clear();
        for (const Reading& r : s.readings) {
            values.push_back(read(r, t));
            if (!r.free) key.v.push_back(values.back());
        }
        return key;
    }

    const Kept* find(int64_t site, const int64_t* numbers, size_t k, const std::vector<std::pair<const int64_t*, py::ssize_t>>& t) const {
        if (site < 0 || site >= (int64_t)sites.size()) return nullptr;
        for (const Shape& s : sites[site].shapes) {
            const auto it = s.kept.find(key_of(s, numbers, k, t));
            if (it == s.kept.end()) continue;
            const int64_t c = k ? numbers[0] : 0;
            for (const Kept& x : it->second) {
                if (!covers(s, x, c)) continue;
                for (const auto& [slot, need] : x.needs) if (bytes[slot] < need) return nullptr;
                return &x;
            }
        }
        return nullptr;
    }

    // Whether launches under a key that is not known are to be kept, should its site run now: the key came before (noted here), or nothing is known of the site yet (what it reads is
    // found out by recording it)
    bool again(int64_t site, const int64_t* numbers, size_t k, const std::vector<std::pair<const int64_t*, py::ssize_t>>& t) {
        if (site < 0) return false;
        if (site >= (int64_t)sites.size() || sites[site].shapes.empty()) return true;
        if (once.size() >= MOST_ONCE) once.clear();
        bool before = false;
        uint64_t which = (uint64_t)site << 20;
        for (const Shape& s : sites[site].shapes) {
            Key key = key_of(s, numbers, k, t);
            const auto kept = s.kept.find(key);                          // (what is kept under it -- or, nothing yet, under the others -- is each time for one count alone: then
            bool alone = kept != s.kept.end() || !s.ranged;               // this count of it)
            if (kept != s.kept.end()) for (const Kept& x : kept->second) alone = alone && x.least == x.most;
            for (const Reading& r : s.readings) alone = alone && !r.free;
            key.v.push_back(alone && k ? numbers[0] : 0);
            key.v.push_back((int64_t)++which);
            if (!once.insert(KeyHash()(key)).second) before = true;
        }
        return before;
    }

    void put(Launch& o) const {
        char* const p = o.data();
        for (const Place& q : o.places) {
            const int64_t a = address.at(q.slot);
            if (a == 0) throw std::runtime_error("pyjuice launches: a launch reads a slot without a tensor");
            const int64_t v = a + q.add;
            std::memcpy(p + q.at, &v, 8);
        }
    }
    void issue(Launch& o, int64_t steps, CUstream stream) const {
        put(o);
        for (int d = 0; d < 3; d++) if (o.along[d].of >= 0) o.grid[d] = (unsigned)o.along[d].at(number(o.along[d].of, steps));
        if (!o.f) { check(cuMemsetD32Async((CUdeviceptr)o.bytes[0], o.value, o.count, stream), "a fill"); return; }
        void* extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, o.data(), CU_LAUNCH_PARAM_BUFFER_SIZE, &o.size, CU_LAUNCH_PARAM_END};
        CUlaunchConfig c{};
        CUlaunchAttribute early{};
        c.gridDimX = o.grid[0]; c.gridDimY = o.grid[1]; c.gridDimZ = o.grid[2];
        c.blockDimX = o.block[0]; c.blockDimY = o.block[1]; c.blockDimZ = o.block[2];
        c.sharedMemBytes = o.shared;
        c.hStream = stream;
        if (o.dependent) {
            early.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
            early.value.programmaticStreamSerializationAllowed = 1;
            c.attrs = &early;
            c.numAttrs = 1;
        }
        check(cuLaunchKernelEx(&c, o.f, nullptr, extra), "a launch");
    }

    int n;
    std::vector<int> shaped;
    std::vector<bool> scratch;
    py::object holds_;
    std::unordered_map<int64_t, py::object> tables;                      // the tables the kept launches read, alive as long as they are
    at::CallbackHandle observer = 0;
    std::vector<Site> sites;
    static constexpr size_t MOST_ONCE = 1 << 16;
    std::unordered_set<uint64_t> once;                                   // the keys that came and were not kept (their hashes: at worst one is kept the first time)
    size_t count = 0;
    std::vector<int64_t> address, bytes;                                 // the run underway's
    mutable std::vector<int64_t> values;                                 // what the site last looked up reads
    int64_t pattern = 0;
};

// ---------------------------------------------------------------------------------------------------------------- tensors, a copy up, a copy down

at::Tensor stretch(const at::Tensor& base, int64_t byte, at::ScalarType type, at::IntArrayRef sizes) {
    at::Tensor out = at::detail::make_tensor<c10::TensorImpl>(c10::Storage(base.storage()), base.key_set(), c10::scalarTypeToTypeMeta(type));
    out.unsafeGetTensorImpl()->set_sizes_contiguous(sizes);
    out.unsafeGetTensorImpl()->set_storage_offset(byte / (int64_t)c10::elementSize(type));
    return out;
}

// several tensors of one allocation: `make` gives them, not filled
class Pieces {
  public:
    explicit Pieces(const std::vector<std::pair<py::object, std::vector<int64_t>>>& pieces) {
        for (const auto& [dtype, sizes] : pieces) {
            const at::ScalarType t = reinterpret_cast<THPDtype*>(dtype.ptr())->scalar_type;
            int64_t n = c10::elementSize(t);
            for (int64_t d : sizes) n *= d;
            all.push_back({t, sizes, total});
            total += (n + ALIGNED - 1) / ALIGNED * ALIGNED;
        }
    }
    std::vector<at::Tensor> make(int device) const {
        const at::Tensor base = at::empty({std::max(total, ALIGNED)}, at::TensorOptions().dtype(at::kChar).device(at::Device(at::kCUDA, (c10::DeviceIndex)device)));
        std::vector<at::Tensor> out;
        out.reserve(all.size() + 1);
        for (const Piece& p : all) out.push_back(stretch(base, p.at, p.type, p.sizes));
        out.push_back(base);
        return out;
    }
    int64_t bytes() const { return total; }
  private:
    struct Piece { at::ScalarType type; std::vector<int64_t> sizes; int64_t at; };
    std::vector<Piece> all;
    int64_t total = 0;
};

// host arrays on the device, in one copy: a tensor each, of its shape and type, and the whole. The arrays may change once this returns: the driver has staged them
std::vector<at::Tensor> upload(const std::vector<py::array>& arrays, int device) {
    static std::vector<int64_t> packed;                                  // (one at a time: the caller holds the GIL)
    std::vector<int64_t> at;
    int64_t total = 0;
    for (const py::array& a : arrays) { at.push_back(total); total += (a.nbytes() + ALIGNED - 1) / ALIGNED * ALIGNED; }
    if ((int64_t)packed.size() * 8 < total) packed.resize(total / 8 + 1);
    char* const p = reinterpret_cast<char*>(packed.data());
    for (size_t i = 0; i < arrays.size(); i++) {
        const py::array& a = arrays[i];
        if (!(a.flags() & py::array::c_style)) throw std::invalid_argument("pyjuice launches: an array to upload that is not contiguous");
        std::memcpy(p + at[i], a.data(), a.nbytes());
        std::memset(p + at[i] + a.nbytes(), 0, ((a.nbytes() + ALIGNED - 1) / ALIGNED * ALIGNED) - a.nbytes());
    }
    const at::Tensor base = at::empty({std::max(total, ALIGNED)}, at::TensorOptions().dtype(at::kChar).device(at::Device(at::kCUDA, (c10::DeviceIndex)device)));
    if (total) check(cuMemcpyHtoDAsync((CUdeviceptr)base.data_ptr(), p, total, at::cuda::getCurrentCUDAStream(device).stream()), "a copy to the device");
    std::vector<at::Tensor> out;
    for (size_t i = 0; i < arrays.size(); i++) {
        const py::array& a = arrays[i];
        const char kind = a.dtype().kind();
        const auto width = a.itemsize();
        at::ScalarType t;
        if (kind == 'i' && width == 8) t = at::kLong;
        else if (kind == 'i' && width == 4) t = at::kInt;
        else if (kind == 'f' && width == 4) t = at::kFloat;
        else if (kind == 'b') t = at::kBool;
        else if (kind == 'i' && width == 1) t = at::kChar;
        else throw std::invalid_argument("pyjuice launches: an array to upload of a type it does not know");
        out.push_back(stretch(base, at[i], t, std::vector<int64_t>(a.shape(), a.shape() + a.ndim())));
    }
    out.push_back(base);
    return out;
}

// int64 numbers of the device's the host waits for: copied into memory of its own behind what the stream has to do, read once they are there
class Readback {
  public:
    Readback() = default;
    Readback(const Readback&) = delete;
    Readback& operator=(const Readback&) = delete;
    ~Readback() { if (host) cuMemFreeHost(host); if (done) cuEventDestroy(done); }
    void start(const at::Tensor& from) {
        const CUstream stream = at::cuda::getCurrentCUDAStream().stream();   // (CUDA initialized, its context current: before the event is made)
        if (!done) check(cuEventCreate(&done, CU_EVENT_DISABLE_TIMING), "an event");
        const size_t n = from.nbytes();
        if (n > room) {
            if (underway) check(cuEventSynchronize(done), "a wait");
            if (host) cuMemFreeHost(host);
            host = nullptr;
            room = std::max<size_t>(n, 4096);
            check(cuMemAllocHost(&host, room), "host memory");
        }
        check(cuMemcpyDtoHAsync(host, (CUdeviceptr)from.data_ptr(), n, stream), "a copy to the host");
        check(cuEventRecord(done, stream), "an event");
        count = n / 8;
        underway = true;
    }
    py::array_t<int64_t> wait() {                                        // (a copy: the next `start` writes over the host's memory)
        if (!underway) throw std::runtime_error("pyjuice launches: nothing to wait for");
        { py::gil_scoped_release release; check(cuEventSynchronize(done), "a wait"); }
        return py::array_t<int64_t>(count, static_cast<const int64_t*>(host));
    }
  private:
    CUevent done = nullptr;
    void* host = nullptr;
    size_t room = 0, count = 0;
    bool underway = false;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fail", &fail, "the recording underway cannot be kept");
    m.def("call", &call, "the arguments of an extension's call about to be made, or None: it is over");
    m.def("grid_of_call", &grid_of_call, "the first axes of the grids of the launches of the extension's call underway");
    m.def("triton", [](const py::object& kernel, const py::tuple& grid, const py::tuple& values) {
        PyObject* const* const v = &PyTuple_GET_ITEM(values.ptr(), 0);
        triton(kernel.ptr(), grid.ptr(), v, v, PyTuple_GET_SIZE(values.ptr()));
    }, "a launch of Triton's just made from Python: the compiled kernel, the grid, its values");
    m.def("fill", &fill, "4-byte numbers set, and taken down if a recording is underway");
    m.def("note_address", []() { return std::make_pair((uintptr_t)&note, (uintptr_t)&open); }, "what an extension's `set_note` takes");
    m.def("triton_address", [](py::object about, py::object count) {
        if (!describe) { describe = new py::object(std::move(about)); counted = count.release().ptr(); }
        return std::make_pair((uintptr_t)&triton, (uintptr_t)&open);
    }, "what the fast launcher's `set_note` takes, given what says of a compiled kernel what the driver needs");
    m.def("upload", &upload, "host arrays on the device in one copy");
    m.def("bounded", &bounded, "a launch's most lanes, rounded up as readings are");
    py::class_<Pieces>(m, "Pieces").def(py::init<const std::vector<std::pair<py::object, std::vector<int64_t>>>&>()).def("make", &Pieces::make).def_property_readonly("bytes", &Pieces::bytes);
    py::class_<Readback>(m, "Readback").def(py::init<>()).def("start", &Readback::start).def("wait", &Readback::wait);
    py::class_<Engine>(m, "Engine").def(py::init<int, std::vector<int>, const std::vector<int>&, py::object>()).def("run", &Engine::run).def("one", &Engine::one).def("begin", &Engine::begin)
        .def("end", &Engine::end).def("arguments", &Engine::arguments_of).def("clear", &Engine::clear).def("__len__", &Engine::size);
}

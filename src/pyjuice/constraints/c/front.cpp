// What a call says, as every backend reads it, made on the host in one go: the evidence and the targets (`pyjuice.constraints.evidence`), the texts before the variables and the automaton's states after them
// (`pyjuice.constraints.decoder`). A question about one token takes a few launches; the numpy and torch calls that these took in Python were a third of its time.
//
// A function here takes the forms that most calls come in -- int64 tokens and bool masks on the host, lists of Python's numbers -- and returns None for any other form, and for whatever is wrong: Python then reads it, or
// says what is wrong. What it returns is what Python would have made, in tensors of its own.
#include <Python.h>
#include <torch/extension.h>
#include <torch/csrc/autograd/python_variable.h>
#include <pybind11/numpy.h>
#include "states.h"

namespace py = pybind11;

namespace {

// a tensor on the host of a type, neither a subclass's nor under a torch function mode of another meaning; else none
const at::Tensor* on_host(const py::handle& x, at::ScalarType type) {
    if (!THPVariable_CheckExact(x.ptr())) return nullptr;
    const at::Tensor& t = THPVariable_Unpack(x.ptr());
    return t.layout() == at::kStrided && t.device().is_cpu() && t.scalar_type() == type && !t.is_neg() ? &t : nullptr;
}
at::Tensor room(std::initializer_list<int64_t> shape, at::ScalarType type) { return at::empty(shape, at::TensorOptions(type)); }

// `evidence.evidence`: ([B, n] int64, padded with `mask_id`; [B, n] bool: which are missing), or none
py::object evidence(const py::handle& data, const py::handle& mask, int64_t mask_id, int64_t n) {
    const at::Tensor* const x = on_host(data, at::kLong); const at::Tensor* const m = mask.is_none() ? nullptr : on_host(mask, at::kBool);
    if (!x || (!mask.is_none() && !m) || x->dim() != 2 || x->size(1) > n) return py::none();
    const int64_t B = x->size(0), L = x->size(1);
    if (m && !(m->dim() == 1 && m->size(0) == n) && !(m->dim() == 2 && m->size(1) == n && (m->size(0) == 1 || m->size(0) == B))) return py::none();
    const at::Tensor out = room({B, n}, at::kLong), missing = room({B, n}, at::kBool);
    const int64_t* const from = x->const_data_ptr<int64_t>(); int64_t* to = out.data_ptr<int64_t>(); bool* miss = missing.data_ptr<bool>();
    const int64_t s0 = x->stride(0), s1 = x->stride(1); const bool* const marks = m ? m->const_data_ptr<bool>() : nullptr;
    const int64_t m1 = m ? m->stride(-1) : 0, m0 = m && m->dim() == 2 && m->size(0) > 1 ? m->stride(0) : 0;
    for (int64_t b = 0; b < B; b++, to += n, miss += n)
        for (int64_t t = 0; t < n; t++) { const int64_t v = t < L ? from[b * s0 + t * s1] : mask_id; to[t] = v; miss[t] = v == mask_id || (marks && marks[b * m0 + t * m1]); }
    return py::make_tuple(out, missing);
}

// The versions that tensors had (-1: of one that has none to tell a write by), as `tensor_versions` (`pyjuice.layer.parameterized_sum_layer`) has them in a list: a call may give a hundred
struct Versions { std::vector<int64_t> of; };
template <class F> bool each_tensor(const py::handle& entries, F take) {                                                                 // (false: something among them is no plain tensor)
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(entries.ptr()); i++) {
        PyObject* const e = PyTuple_GET_ITEM(entries.ptr(), i); const bool several = PyTuple_CheckExact(e) || PyList_CheckExact(e);
        for (Py_ssize_t j = 0, n = several ? PySequence_Fast_GET_SIZE(e) : 1; j < n; j++) {
            PyObject* const x = several ? PySequence_Fast_GET_ITEM(e, j) : e;
            if (!THPVariable_CheckExact(x) || !take(THPVariable_Unpack(x))) return false;
        }
    }
    return true;
}
int64_t version_of(const at::Tensor& t) { return t.is_inference() ? -1 : (int64_t)t.unsafeGetTensorImpl()->version_counter().current_version(); }
py::object note(const py::handle& entries) {
    if (!PyTuple_CheckExact(entries.ptr())) return py::none();
    Versions v; v.of.reserve(5 * PyTuple_GET_SIZE(entries.ptr()));
    return each_tensor(entries, [&](const at::Tensor& t) { v.of.push_back(version_of(t)); return true; }) ? py::cast(std::move(v)) : py::object(py::none());
}
// Whether none of the tensors of a tuple (an entry one, or a tuple or a list of them) was written to since they had these `versions`; none: something among them is no plain tensor, or they are not as many
py::object unwritten_since(const py::handle& entries, const Versions& v) {
    if (!PyTuple_CheckExact(entries.ptr())) return py::none();
    size_t k = 0; bool same = true;
    const bool good = each_tensor(entries, [&](const at::Tensor& t) { if (k >= v.of.size()) return false; const int64_t was = v.of[k++]; same = same && (was < 0 || version_of(t) == was); return true; });
    return good && k == v.of.size() ? py::object(py::bool_(same)) : py::object(py::none());
}
// Whether none of the tensors of a tuple (an entry one, or a tuple or a list of them) was written to since `tensor_versions` (`pyjuice.layer.parameterized_sum_layer`) gave their `versions`, a list (None: of one that has none to
// tell by); none: something among them is no plain tensor, or they are not as many
py::object unwritten(const py::handle& entries, const py::handle& versions) {
    if (!PyTuple_CheckExact(entries.ptr()) || !PyList_CheckExact(versions.ptr())) return py::none();
    const Py_ssize_t all = PyList_GET_SIZE(versions.ptr()); Py_ssize_t k = 0; bool same = true;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(entries.ptr()); i++) {
        PyObject* const e = PyTuple_GET_ITEM(entries.ptr(), i); const bool several = PyTuple_CheckExact(e) || PyList_CheckExact(e);
        for (Py_ssize_t j = 0; j < (several ? PySequence_Fast_GET_SIZE(e) : 1); j++) {
            PyObject* const x = several ? PySequence_Fast_GET_ITEM(e, j) : e;
            if (k >= all || !THPVariable_CheckExact(x)) return py::none();
            PyObject* const was = PyList_GET_ITEM(versions.ptr(), k++); const at::Tensor& t = THPVariable_Unpack(x);
            if (was != Py_None) same = same && !t.is_inference() && PyLong_AsLong(was) == (long)t.unsafeGetTensorImpl()->version_counter().current_version();
        }
    }
    return k == all ? py::object(py::bool_(same)) : py::object(py::none());
}

// the evidence of nothing, of B rows
py::tuple nothing(int64_t B, int64_t n, int64_t mask_id) {
    const at::Tensor out = room({B, n}, at::kLong), missing = room({B, n}, at::kBool);
    std::fill(out.data_ptr<int64_t>(), out.data_ptr<int64_t>() + B * n, mask_id); std::fill(missing.data_ptr<bool>(), missing.data_ptr<bool>() + B * n, true);
    return py::make_tuple(out, missing);
}

// `evidence.target_mask` of positions, the same ones for every row: a list, a tuple or a range of numbers, or a tensor [k]: [B, n] bool, or none
py::object targets(const py::handle& what, int64_t B, int64_t n) {
    std::vector<int64_t> at;
    if (PyList_CheckExact(what.ptr()) || PyTuple_CheckExact(what.ptr()) || PyRange_Check(what.ptr())) {
        const py::object some = PyRange_Check(what.ptr()) ? py::reinterpret_steal<py::object>(PySequence_List(what.ptr())) : py::reinterpret_borrow<py::object>(what);
        const Py_ssize_t k = PySequence_Fast_GET_SIZE(some.ptr()); PyObject** const items = PySequence_Fast_ITEMS(some.ptr());
        for (Py_ssize_t i = 0; i < k; i++) {
            if (!PyLong_CheckExact(items[i])) return py::none();
            int far = 0; const long long v = PyLong_AsLongLongAndOverflow(items[i], &far);
            if (far) return py::none();
            at.push_back(v);
        }
        if (!k) return py::none();                                       // (numpy makes an empty list one of floats: refused)
    } else {
        const at::Tensor* const x = on_host(what, at::kLong);
        if (!x || x->dim() != 1) return py::none();
        for (int64_t i = 0; i < x->size(0); i++) at.push_back(x->const_data_ptr<int64_t>()[i * x->stride(0)]);
    }
    const at::Tensor out = room({B, n}, at::kBool); bool* const to = out.data_ptr<bool>(); std::fill(to, to + B * n, false);
    for (const int64_t t : at) {
        if (t < -1 || t >= n) return py::none();
        if (t >= 0) for (int64_t b = 0; b < B; b++) to[b * n + t] = true;
    }
    return py::cast(out);
}

// Reads texts with an automaton
struct Reader {
    StateRows rows; const at::Tensor token_class; const int64_t V;
    Reader(std::vector<at::Tensor> parts, int64_t K, int64_t pad, at::Tensor accepted, int classes, int initial, at::Tensor token_class) : rows(std::move(parts), K, pad, std::move(accepted), classes, initial), token_class(std::move(token_class)), V(this->token_class.numel()) {
        TORCH_CHECK(this->token_class.device().is_cpu() && this->token_class.is_contiguous() && this->token_class.scalar_type() == at::kLong, "the tokens' classes: int64, on the host");
    }
    // A `history` of lists of numbers, none of them `mask_id`: (the lists, copies that nobody else has; how many of each one's items are its; the automaton's state after each: int64), or none. `had`: what this returned for the texts before,
    // or none; a text that begins with the one before in its row is read on from there, its copy with it
    py::object read(const py::handle& history, const py::handle& had, int64_t mask_id) const {
        if (!PyList_CheckExact(history.ptr())) return py::none();
        const Py_ssize_t B = PyList_GET_SIZE(history.ptr());
        PyObject *lists = nullptr, *many = nullptr; const int64_t* states0 = nullptr; py::array_t<int64_t> states1;
        if (!had.is_none()) {
            const py::tuple t = py::reinterpret_borrow<py::tuple>(had); lists = PyTuple_GET_ITEM(t.ptr(), 0); many = PyTuple_GET_ITEM(t.ptr(), 1); states1 = py::reinterpret_borrow<py::array_t<int64_t>>(PyTuple_GET_ITEM(t.ptr(), 2));
            if (PyList_GET_SIZE(lists) != B) lists = nullptr; else states0 = states1.data();
        }
        if (!B) return py::none();
        for (Py_ssize_t b = 0; b < B; b++) if (!PyList_CheckExact(PyList_GET_ITEM(history.ptr(), b))) return py::none();
        py::list copies(B), sizes(B); py::array_t<int64_t> states(B); int64_t* const to = states.mutable_data(); const int64_t* const cls = token_class.const_data_ptr<int64_t>();
        for (Py_ssize_t b = 0; b < B; b++) {
            PyObject* const text = PyList_GET_ITEM(history.ptr(), b); const Py_ssize_t L = PyList_GET_SIZE(text); Py_ssize_t from = 0; PyObject* copy = nullptr;
            if (lists) {
                PyObject* const before = PyList_GET_ITEM(lists, b); const Py_ssize_t k = PyLong_AsSsize_t(PyList_GET_ITEM(many, b));
                bool on = k <= L;
                for (Py_ssize_t i = 0; on && i < k; i++) {
                    PyObject *const x = PyList_GET_ITEM(text, i), *const y = PyList_GET_ITEM(before, i);
                    if (x == y) continue;
                    if (!PyLong_CheckExact(x)) return py::none();
                    const int same = PyObject_RichCompareBool(x, y, Py_EQ); if (same < 0) throw py::error_already_set();
                    on = same;
                }
                if (on) { from = k; if (PyList_GET_SIZE(before) == k) { copy = before; Py_INCREF(copy); } }                                  // (longer: a call that was refused has gone on with it)
            }
            int state = from ? (int)states0[b] : rows.initial;
            if (!copy && !(copy = PyList_GetSlice(text, 0, from))) throw py::error_already_set();
            PyList_SET_ITEM(copies.ptr(), b, copy);                      // (steals it)
            for (Py_ssize_t i = from; i < L; i++) {
                PyObject* const x = PyList_GET_ITEM(text, i); int far = 0;
                if (!PyLong_CheckExact(x)) return py::none();
                const long long v = PyLong_AsLongLongAndOverflow(x, &far);
                if (far || v == mask_id || v < 0 || v >= V) return py::none();
                state = rows.after(state, (int)cls[v]);
                if (PyList_Append(copy, x) < 0) throw py::error_already_set();
            }
            to[b] = state; PyList_SET_ITEM(sizes.ptr(), b, PyLong_FromSsize_t(L));
        }
        return py::make_tuple(copies, sizes, states);
    }
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("evidence", &evidence).def("nothing", &nothing).def("targets", &targets).def("unwritten", &unwritten_since).def("unwritten", &unwritten).def("note", &note);
    py::class_<Versions>(m, "Versions").def("list", [](const Versions& v) { py::list out; for (const int64_t x : v.of) out.append(x < 0 ? py::object(py::none()) : py::object(py::int_(x))); return out; });
    py::class_<Reader, std::shared_ptr<Reader>>(m, "Reader").def(py::init<std::vector<at::Tensor>, int64_t, int64_t, at::Tensor, int, int, at::Tensor>()).def("read", &Reader::read)
        .def("row", [](Reader& r, int state) {                           // (for tests: a state's row as it is written out, none where nothing is accepted from it; and class by class)
            const int* const x = r.rows.of(state); py::list each; for (int c = 0; c < r.rows.classes; c++) each.append(r.rows.after(state, c));
            return py::make_tuple(x ? py::object(py::cast(std::vector<int>(x, x + r.rows.classes))) : py::object(py::none()), each);
        });
}

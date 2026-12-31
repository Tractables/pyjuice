// An automaton as the host steps through it: `front.cpp`, to read texts, and the kernels of chains over a sample's slots (inference/dfa_exact/kernels/c/reached.cuh)
#pragma once
#include <torch/extension.h>
#include <algorithm>
#include <memory>
#include <vector>

namespace {

// An automaton's rows, every class's next state, as they are asked for: of a table on the host, or of one to come (`TableToCome` of language/backend/token_lift.py: the moves of its states, some of them chains of
// copies). A row that is asked for is written out, and stays until another takes its place
class StateRows {
    static constexpr int64_t ROOM = 1 << 22;                             // the entries that are kept
    std::vector<torch::Tensor> held;                                     // what the pointers point into
    const int64_t* table = nullptr;
    const int64_t *moves = nullptr, *row_at = nullptr, *row_len = nullptr, *places = nullptr; const int* order = nullptr; int64_t K = 0, pad = 0;                                    // (a move: its class << 32 | where to)
    struct { const int64_t *first, *u, *extra, *row_of, *row_at, *window_at; const int *cls, *g, *v, *window; int64_t runs; } copies{};
    std::unique_ptr<int[]> store; std::vector<int> whose; int last = 0;

    int target(int64_t t) const { return (int)places[t == K + 1 ? pad : t]; }
    // of a chain's copies the run r that a state is in; where the move e of a row of the copy k (from 1) leads
    int64_t run(int64_t q) const { return std::upper_bound(copies.first, copies.first + copies.runs + 1, q) - copies.first - 1; }
    int64_t on(int64_t r, int64_t k, int64_t e) const {
        const auto& o = copies; const int64_t to = k + o.g[e];
        return o.g[e] < 0 ? o.v[e] : to <= o.extra[r] ? o.first[r] + (to - 1) * o.u[r] + o.v[e] : o.window[o.window_at[r] + (to - o.extra[r]) * o.u[r] + o.v[e]];
    }
    // whether something may be accepted from s on: not where all of its moves lead back to it, a state that accepts nothing
    bool write(int s, int* row) const {
        if (table) {
            const int64_t* const x = table + (int64_t)s * classes; int64_t other = 0;
            for (int c = 0; c < classes; c++) { row[c] = (int)x[c]; other |= x[c] ^ s; }
            return other || accept[s];
        }
        std::fill(row, row + classes, (int)places[K]);
        const int64_t q = order[s];
        if (q <= K + 1) for (int64_t e = row_at[q], end = e + row_len[q]; e < end; e++) row[moves[e] >> 32] = target(moves[e] & 0xffffffffll);
        else {
            const auto& o = copies; const int64_t r = run(q), i = o.row_of[r] + (q - o.first[r]) % o.u[r];
            for (int64_t e = o.row_at[i]; e < o.row_at[i + 1]; e++) row[o.cls[e]] = target(on(r, (q - o.first[r]) / o.u[r] + 1, e));
        }
        return s != places[K];
    }
public:
    int states, classes, initial, gone = -1;                             // gone: a state that nothing is accepted from, once there is one
    const bool* accept;

    // `parts`: the table [states, classes]; or (moves, row_at, row_len, order, places, then of the copies first, u, extra, row_of, row_at, window_at, cls, g, v, window); `K`, `pad`: `TableToCome.parts`'
    StateRows(std::vector<torch::Tensor> parts, int64_t K, int64_t pad, torch::Tensor accepted, int classes, int initial) : held(std::move(parts)), K(K), pad(pad), states(accepted.numel()), classes(classes), initial(initial) {
        TORCH_CHECK((held.size() == 1 || held.size() == 15) && accepted.scalar_type() == torch::kBool, "an automaton's rows: its table, or its fifteen parts; which states accept");
        held.push_back(accepted);
        for (const auto& x : held) TORCH_CHECK(x.device().is_cpu() && x.is_contiguous(), "an automaton's rows: on the host");
        accept = accepted.const_data_ptr<bool>();
        if (held.size() == 2) { TORCH_CHECK(held[0].numel() == (int64_t)states * classes, "an automaton's table"); table = held[0].const_data_ptr<int64_t>(); }
        else {
            const auto i64 = [&](int k) { return held[k].const_data_ptr<int64_t>(); }; const auto i32 = [&](int k) { return held[k].const_data_ptr<int>(); };
            moves = i64(0); row_at = i64(1); row_len = i64(2); order = i32(3); places = i64(4);
            copies = {i64(5), i64(6), i64(7), i64(8), i64(9), i64(10), i32(11), i32(12), i32(13), i32(14), held[6].numel()};
            gone = (int)places[K];
        }
        int64_t many = 64;
        while (many < states && 2 * many * classes <= ROOM) many *= 2;
        store.reset(new int[many * classes]); whose.assign(many, -1); last = (int)many - 1;                                       // (not touched before a row is written)
    }
    // the state after a token of class c
    int after(int s, int c) const {
        if (table) return (int)table[(int64_t)s * classes + c];
        const int64_t q = order[s];
        if (q <= K + 1) { for (int64_t e = row_at[q], end = e + row_len[q]; e < end; e++) if (moves[e] >> 32 == c) return target(moves[e] & 0xffffffffll); return (int)places[K]; }
        const auto& o = copies; const int64_t r = run(q), i = o.row_of[r] + (q - o.first[r]) % o.u[r];
        for (int64_t e = o.row_at[i]; e < o.row_at[i + 1]; e++) if (o.cls[e] == c) return target(on(r, (q - o.first[r]) / o.u[r] + 1, e));
        return (int)places[K];
    }
    // state s's; none: nothing is accepted from there. Good until the next one is asked for
    const int* of(int s) {
        if (s == gone) return nullptr;
        const int at = s & last; int* const row = store.get() + (int64_t)at * classes;
        if (whose[at] != s) {
            whose[at] = -1;
            if (!write(s, row)) { gone = s; return nullptr; }
            whose[at] = s;
        }
        return row;
    }
};

}  // namespace

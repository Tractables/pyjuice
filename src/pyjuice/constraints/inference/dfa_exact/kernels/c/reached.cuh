// The part of an automaton that a sample's slots lead to (chain.cu): what the host makes before a session's first question, some microseconds a sample, for the automaton to be one of a few columns, whatever
// it has itself. From the classes among every variable's slots (CHECK sends them) and the state that a row's strings begin at:
//
//   on    the states that the slots' tokens lead to, a boundary after another
//   back  from the last boundary, where the accepted ones are one column: of a boundary's states, those that lead to no column of the next are none, and those that lead alike by every class of the slots one. A
//         string of the slots' tokens is then accepted from each of them or from none, whatever is observed (counters far from their end, say: hundreds of states that no string of the block tells apart)
//
// A class is known by its number among those of the variable's slots, in their order, as ORDER has them.
#pragma once
#include <torch/extension.h>
#include <algorithm>
#include <cstring>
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
        else {                                                           // (the copy k, from 1, of a run's states)
            const auto& o = copies; const int64_t r = std::upper_bound(o.first, o.first + o.runs + 1, q) - o.first - 1, k = (q - o.first[r]) / o.u[r] + 1, i = o.row_of[r] + q - o.first[r] - (k - 1) * o.u[r];
            for (int64_t e = o.row_at[i]; e < o.row_at[i + 1]; e++) {
                const int64_t to = k + o.g[e];
                row[o.cls[e]] = target(o.g[e] < 0 ? o.v[e] : to <= o.extra[r] ? o.first[r] + (to - 1) * o.u[r] + o.v[e] : o.window[o.window_at[r] + (to - o.extra[r]) * o.u[r] + o.v[e]]);
            }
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

// What a session's slots lead to. A SET is a sample's slots, or those of all; a LIST one variable's of a set
class Reached {
    using u8 = uint8_t; using u16 = uint16_t;
    static constexpr int NONE = 255, MOST = 254, LOOKS = 1 << 16;        // no column; the most states of a boundary on the way, and look-ups of a set: past them it is given up
    std::vector<int> begins, columns, at, bits_at;                       // the column that every row's strings begin at (-1: it has none); [sets][n + 1]; where a list's begin in `next`, in `bits`
    std::vector<u8> next; std::vector<uint64_t> bits;                    // a list's: [columns before it][its classes] where each leads; [columns before it] all of these, a bit each
    // of a set, on the way: its tables, where a variable's begin; the states of a boundary and of the next, how many they were; the places that find a state's number
    std::vector<u8> raw; std::vector<int> begun, counts, here, there, starts; struct Place { int state, turn, column; }; std::vector<Place> places; int turn = 0;

    // state s's number among `to`, new or not; NONE: there are too many
    int number(int s, std::vector<int>& to) {
        for (unsigned h = (unsigned)s * 2654435761u >> 22;; h = (h + 1) & 1023u) {
            Place& p = places[h];
            if (p.turn != turn) { if ((int)to.size() == MOST) return NONE; p = {s, turn, (int)to.size()}; to.push_back(s); return p.column; }
            if (p.state == s) return p.column;
        }
    }
    // A set's: its classes list by list (`ptr` [n + 1]), the states that its strings begin at (`starts`: then their columns). Whether there are no more than `most` columns at a boundary
    bool set(StateRows& rows, const u16* classes, const int* ptr, int most) {
        const size_t first = at.size(); int used = 0;
        counts.assign(n + 1, 1); begun.assign(n, 0); turn++; here.clear();
        for (int& s : starts) if ((s = number(s, here)) == NONE) return false;
        for (int t = 0; t < n; t++) {                                    // on
            const u16* const c = classes + ptr[t]; const int P = ptr[t + 1] - ptr[t], Q = here.size();
            if (used + (int64_t)P * Q > LOOKS) return false;
            counts[t] = Q; begun[t] = used; turn++; there.clear();
            for (int q = 0; q < Q; q++) {
                u8* const out = raw.data() + used + q * P; const int* const row = rows.of(here[q]); int last = -1, to = NONE;
                if (!row) { std::memset(out, NONE, P); continue; }
                for (int p = 0; p < P; p++) {
                    const int s = row[c[p]];
                    if (s != last) {                                     // (neighbours mostly lead alike)
                        last = s;
                        if (s == rows.gone) to = NONE;
                        else if (t + 1 == n) to = rows.accept[s] ? 0 : NONE;
                        else if ((to = number(s, there)) == NONE) return false;
                    }
                    out[p] = (u8)to;
                }
            }
            used += P * Q; std::swap(here, there);
        }
        u8 stays[256]; std::memset(stays, NONE, 256); stays[0] = 0;      // a column of the next boundary's number among those that stay
        at.resize(first + n); bits_at.resize(first + n); int after = 1;
        for (int t = n - 1; t >= 0; t--) {                               // back
            const int P = ptr[t + 1] - ptr[t], Q = counts[t]; u8* const table = raw.data() + begun[t]; u8 mine[256]; uint64_t sums[MOST], on[MOST]; int kept = 0, all = 0, taken = 0;
            std::memset(mine, NONE, 256);
            for (int q = 0; q < Q; q++) {
                const u8* const x = table + q * P; u8* const y = table + kept * P; uint64_t to = 0, sum = 1469598103934665603ull; int some = 0, p = 0;                           // (y: x's place, or one before it)
                for (int i = 0; i < P; i++) { const u8 k = stays[x[i]]; y[i] = k; const bool is = k != NONE; some += is; to |= (uint64_t)is << (k & 63); }
                if (!some) continue;
                for (; p < P; p += 8) { uint64_t v = 0; std::memcpy(&v, y + p, std::min(P - p, 8)); sum = (sum ^ v) * 0x9E3779B97F4A7C15ull; sum ^= sum >> 32; }
                int k = 0; while (k < kept && !(sums[k] == sum && !std::memcmp(table + k * P, y, P))) k++;
                if (k == kept) { sums[k] = sum; on[k] = to; kept++; all += __builtin_popcountll(to); taken += some; }
                mine[q] = (u8)k;
            }
            if (kept > most) return false;
            at[first + t] = next.size(); next.insert(next.end(), table, table + kept * P); bits_at[first + t] = bits.size(); bits.insert(bits.end(), on, on + kept);
            W = std::max({W, kept, after}); kinds = std::max(kinds, P); moves = std::max(moves, all); pairs = std::max(pairs, taken);
            counts[t] = after = kept; std::memcpy(stays, mine, 256);
        }
        for (int& s : starts) s = stays[s] == NONE ? -1 : stays[s];
        columns.insert(columns.end(), counts.begin(), counts.end());
        return true;
    }
public:
    int n = 0, W = 0, kinds = 0, moves = 0, pairs = 0;                   // the variables; the most of any list: columns before or after it; classes; moves, a column and one next to it that some class leads to; the classes of all of them

    // Of every set: `classes` list by list, the lists `ptr` [sets * n + 1]; the rows' strings begin at `states`, a row's in its set (`own`; or one for all), or all in the only one. Whether no boundary of any has more than
    // `most` columns, of 64
    bool find(StateRows& rows, const std::vector<u16>& classes, const std::vector<int>& ptr, int variables, const std::vector<int64_t>& states, bool own, int most) {
        n = variables; W = kinds = moves = pairs = 1; begins.clear(); columns.clear(); at.clear(); next.clear(); bits.clear(); bits_at.clear(); raw.resize(LOOKS);
        if (places.empty() || turn > (1 << 30)) { places.assign(1024, {0, 0, 0}); turn = 0; }
        for (int64_t k = 0, sets = (ptr.size() - 1) / n; k < sets; k++) {
            if (own) starts.assign(1, (int)states[states.size() > 1 ? k : 0]); else starts.assign(states.begin(), states.end());
            if (!set(rows, classes.data(), ptr.data() + k * n, std::min(most, 64))) return false;
            begins.insert(begins.end(), starts.begin(), starts.end());
        }
        return true;
    }
    std::pair<std::vector<int>, std::vector<int>> found() const { return {columns, begins}; }
    // the column that a row's strings begin at (-1: it has none); how many a boundary of a set has
    int begin(int64_t row) const { return begins[begins.size() > 1 ? row : 0]; }
    int many(int64_t set, int boundary) const { return columns[set * (n + 1) + boundary]; }
    // the column that the class `k` of the list's `P` leads to from column q (-1: from none, by none of its classes, or to none)
    int after(int64_t list, int P, int q, int k) const { if (q < 0 || k < 0) return -1; const int to = next[at[list] + (int64_t)q * P + k]; return to == NONE ? -1 : to; }
    // What the kernels are told of a list of `P` classes (chain.cu: `Shape`, of `W`, `moves`, `pairs`, `words` = W / 32): `row`; `told`; where the columns lead by class [W][kinds] (-1: nowhere)
    void tell(int64_t list, int P, int words, int* row, u16* told, int8_t* to) const {
        const int Q = many(list / n, list % n); const u8* const x = next.data() + at[list]; const uint64_t* const on = bits.data() + bits_at[list];
        u16* const first = reinterpret_cast<u16*>(row); u16* const move = first + W + 1; u16* const mp = told + 1; u16* const mc = mp + moves + 1; unsigned* const next_ones = reinterpret_cast<unsigned*>(row) + (W + 1 + moves + 1) / 2;
        int k = 0, c = 0; std::memset(to, NONE, (size_t)W * kinds); std::memset(next_ones, 0, sizeof(unsigned) * W * words);
        for (int q = 0; q < Q; q++) {
            const u8* const y = x + (size_t)q * P; std::memcpy(to + (size_t)q * kinds, y, P); first[q] = k;
            for (int w = 0; w < words; w++) next_ones[q * words + w] = (unsigned)(on[q] >> (32 * w));
            u16 place[64]; int many_of[64];
            if (!(on[q] & (on[q] - 1))) {                                // (one move: all of its classes)
                move[k] = q << 8 | __builtin_ctzll(on[q]); mp[k++] = c;
                for (int p = 0; p < P; p++) { mc[c] = p; c += y[p] != NONE; }
                continue;
            }
            for (uint64_t o = on[q]; o; o &= o - 1) many_of[__builtin_ctzll(o)] = 0;
            for (int p = 0; p < P; p++) if (y[p] != NONE) many_of[y[p]]++;
            for (uint64_t o = on[q]; o; o &= o - 1) { const int r = __builtin_ctzll(o); move[k] = q << 8 | r; mp[k++] = place[r] = c; c += many_of[r]; }
            for (int p = 0; p < P; p++) if (y[p] != NONE) mc[place[y[p]]++] = p;
        }
        for (int q = Q; q <= W; q++) first[q] = k;
        told[0] = k; mp[k] = c;
    }
};

}  // namespace

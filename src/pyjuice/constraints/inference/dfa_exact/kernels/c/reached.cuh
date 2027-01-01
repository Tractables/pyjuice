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
#include <vector>
#include "../../../../c/states.h"

namespace {

// What it is found with, from one session to the next: the automaton's rows; of a set, on the way, its tables and where a variable's begin; the states of a boundary and of the next, how many they were; the places that find a state's number
struct Finder {
    static constexpr int NONE = 255, MOST = 254, LOOKS = 1 << 16;        // no column; the most states of a boundary on the way, and look-ups of a set: past them it is given up
    std::shared_ptr<StateRows> rows; std::vector<uint8_t> raw = std::vector<uint8_t>(LOOKS); std::vector<int> begun, counts, here, there, starts; struct Place { int state, turn, column; }; std::vector<Place> places; int turn = 0;

    void begin() { if (places.empty() || turn > (1 << 30)) { places.assign(1024, {0, 0, 0}); turn = 0; } }
    // state s's number among `to`, new or not; NONE: there are too many
    int number(int s, std::vector<int>& to) {
        for (unsigned h = (unsigned)s * 2654435761u >> 22;; h = (h + 1) & 1023u) {
            Place& p = places[h];
            if (p.turn != turn) { if ((int)to.size() == MOST) return NONE; p = {s, turn, (int)to.size()}; to.push_back(s); return p.column; }
            if (p.state == s) return p.column;
        }
    }
};

// What a session's slots lead to. A SET is a sample's slots, or those of all; a LIST one variable's of a set
class Reached {
    using u8 = uint8_t; using u16 = uint16_t;
    static constexpr int NONE = Finder::NONE, MOST = Finder::MOST;
    std::vector<int> begins, columns, at, bits_at;                       // the column that every row's strings begin at (-1: it has none); [sets][n + 1]; where a list's begin in `next`, in `bits`
    std::vector<u8> next; std::vector<uint64_t> bits;                    // a list's: [columns before it][its classes] where each leads; [columns before it] all of these, a bit each
    std::vector<u16> classes; std::vector<int> ptr;                      // the classes among the lists' slots, in order, and where a list's begin

    // A set's: its lists `ptr` [n + 1], the states that its strings begin at (`f.starts`: then their columns). Whether there are no more than `most` columns at a boundary
    bool set(Finder& f, const int* ptr, int most) {
        const size_t first = at.size(); int used = 0; StateRows& rows = *f.rows; const u16* const classes = this->classes.data(); auto &raw = f.raw; auto &begun = f.begun, &counts = f.counts, &here = f.here, &there = f.there; int& turn = f.turn;
        counts.assign(n + 1, 1); begun.assign(n, 0); turn++; here.clear();
        for (int& s : f.starts) if ((s = f.number(s, here)) == NONE) return false;
        for (int t = 0; t < n; t++) {                                    // on
            const u16* const c = classes + ptr[t]; const int P = ptr[t + 1] - ptr[t], Q = here.size();
            if (used + (int64_t)P * Q > Finder::LOOKS) return false;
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
                        else if ((to = f.number(s, there)) == NONE) return false;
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
            W = std::max({W, kept, after}); moves = std::max(moves, all); pairs = std::max(pairs, taken);
            counts[t] = after = kept; std::memcpy(stays, mine, 256);
        }
        for (int& s : f.starts) s = stays[s] == NONE ? -1 : stays[s];
        columns.insert(columns.end(), counts.begin(), counts.end());
        return true;
    }
public:
    int n = 0, W = 0, kinds = 0, moves = 0, pairs = 0;                   // the variables; the most of any list: columns before or after it; classes; moves, a column and one next to it that some class leads to; the classes of all of them

    // The classes among the slots of so many sets' lists: CHECK's bits [lists][words], on the host
    void look(const unsigned* on, int64_t sets, int variables, int words) {
        n = variables; const int64_t lists = sets * n; int64_t all = 0; kinds = 1; ptr.resize(lists + 1); ptr[0] = 0;
        for (int64_t w = 0; w < lists * words; w++) all += __builtin_popcount(on[w]);
        classes.resize(all); u16* to = classes.data();
        for (int64_t k = 0; k < lists; k++, on += words) {
            for (int w = 0; w < words; w++) for (unsigned x = on[w]; x; x &= x - 1u) *to++ = (u16)(32 * w + __builtin_ctz(x));
            ptr[k + 1] = (int)(to - classes.data()); kinds = std::max(kinds, ptr[k + 1] - ptr[k]);
        }
    }
    // Of every set: the rows' strings begin at `states`, a row's in its set (`own`; or one for all), or all in the only one. Whether no boundary of any has more than `most` columns, of 64
    bool find(Finder& f, const std::vector<int64_t>& states, bool own, int most) {
        W = moves = pairs = 1; begins.clear(); columns.clear(); at.clear(); next.clear(); bits.clear(); bits_at.clear(); f.begin();
        for (int64_t k = 0, sets = (ptr.size() - 1) / n; k < sets; k++) {
            if (own) f.starts.assign(1, (int)states[states.size() > 1 ? k : 0]); else f.starts.assign(states.begin(), states.end());
            if (!set(f, ptr.data() + k * n, std::min(most, 64))) return false;
            begins.insert(begins.end(), f.starts.begin(), f.starts.end());
        }
        return true;
    }
    std::pair<std::vector<int>, std::vector<int>> found() const { return {columns, begins}; }
    // the column that a row's strings begin at (-1: it has none); how many a boundary of a set has
    int begin(int64_t row) const { return begins[begins.size() > 1 ? row : 0]; }
    int many(int64_t set, int boundary) const { return columns[set * (n + 1) + boundary]; }
    // a class's number among a list's (-1: none of its slots has it); the column that the class `k` of these leads to from column q (-1: from none, by none of them, or to none)
    int number(int64_t list, int c) const { const u16* const a = classes.data() + ptr[list]; const u16* const b = classes.data() + ptr[list + 1]; const u16* const at = std::lower_bound(a, b, c); return at != b && *at == c ? at - a : -1; }
    int after(int64_t list, int q, int k) const { if (q < 0 || k < 0) return -1; const int to = next[at[list] + (int64_t)q * (ptr[list + 1] - ptr[list]) + k]; return to == NONE ? -1 : to; }
    // What the kernels are told of a list (chain.cu: `Shape`, of `W`, `moves`, `pairs`, `words` = W / 32): `row`; `told`; where the columns lead by class [W][kinds] (-1: nowhere)
    void tell(int64_t list, int words, int* row, u16* told, int8_t* to) const {
        const int P = ptr[list + 1] - ptr[list], Q = many(list / n, list % n); const u8* const x = next.data() + at[list]; const uint64_t* const on = bits.data() + bits_at[list];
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

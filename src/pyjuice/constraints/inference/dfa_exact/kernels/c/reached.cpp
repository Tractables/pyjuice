// The search for the part of an automaton that a sample's slots lead to (reached.h), class by class, or 64 of them at a time: with the same outcome
#include "reached.h"
#include <algorithm>
#include <cstring>
#if defined(__x86_64__) && defined(__GNUC__) && (__GNUC__ >= 9 || defined(__clang__))
#include <immintrin.h>
#define VECTORS 1
#define V512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi,bmi2,popcnt")))
#endif

namespace pyjuice_reached {

using u8 = uint8_t; using u16 = uint16_t;

#ifdef VECTORS
static bool has_vectors() {
    static const bool has = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("avx512vbmi2") && __builtin_cpu_supports("bmi2") && __builtin_cpu_supports("popcnt");
    return has;
}
#else
static bool has_vectors() { return false; }
#endif
static bool allowed = true;
bool vectors(bool use) { const bool was = allowed && has_vectors(); allowed = use; return was; }

// -------------------------------------------------------------------------------------------------
// Class by class
// -------------------------------------------------------------------------------------------------

// (compiled for what the caller is)
static inline __attribute__((always_inline)) int look_through(const unsigned* on, int64_t lists, int words, std::vector<u16>& classes, std::vector<int>& ptr) {
    int64_t all = 0; int kinds = 1; ptr.resize(lists + 1); ptr[0] = 0;
    for (int64_t w = 0; w < lists * words; w++) all += __builtin_popcount(on[w]);
    classes.resize(all); u16* to = classes.data();
    for (int64_t k = 0; k < lists; k++, on += words) {
        for (int w = 0; w < words; w++) for (unsigned x = on[w]; x; x &= x - 1u) *to++ = (u16)(32 * w + __builtin_ctz(x));
        ptr[k + 1] = (int)(to - classes.data()); kinds = std::max(kinds, ptr[k + 1] - ptr[k]);
    }
    return kinds;
}
#ifdef VECTORS
V512 static int look_512(const unsigned* on, int64_t lists, int words, std::vector<u16>& classes, std::vector<int>& ptr) { return look_through(on, lists, words, classes, ptr); }
#endif
void Reached::look(const unsigned* on, int64_t sets, int variables, int words) {
    n = variables;
#ifdef VECTORS
    if (has_vectors()) { kinds = look_512(on, sets * n, words, classes, ptr); return; }
#endif
    kinds = look_through(on, sets * n, words, classes, ptr);
}

bool Reached::find(Finder& f, const std::vector<int64_t>& states, bool own, int most) {
    W = moves = pairs = 1; begins.clear(); columns.clear(); at.clear(); step.clear(); next.clear(); bits.clear(); bits_at.clear(); f.begin();
    const bool fast = allowed && has_vectors() && kinds <= 64 && !f.stamps.empty();
    for (int64_t k = 0, sets = (int64_t)(ptr.size() - 1) / n; k < sets; k++) {
        if (own) f.starts.assign(1, (int)states[states.size() > 1 ? k : 0]); else f.starts.assign(states.begin(), states.end());
        const int* const its = ptr.data() + k * n; const int limit = std::min(most, 64);
        if (!(fast ? set_512(f, its, limit) : set(f, its, limit))) return false;
        begins.insert(begins.end(), f.starts.begin(), f.starts.end());
    }
    return true;
}

int Reached::number(int64_t list, int c) const { const u16* const a = classes.data() + ptr[list]; const u16* const b = classes.data() + ptr[list + 1]; const u16* const it = std::lower_bound(a, b, c); return it != b && *it == c ? (int)(it - a) : -1; }

// A set's: its lists `ptr` [n + 1], the states that its strings begin at (`f.starts`: then their columns). Whether there are no more than `most` columns at a boundary
bool Reached::set(Finder& f, const int* ptr, int most) {
    const size_t first = at.size(); int used = 0; Rows& rows = *f.rows; const u16* const classes = this->classes.data(); auto &raw = f.raw; auto &begun = f.begun, &counts = f.counts, &here = f.here, &there = f.there; int& turn = f.turn;
    counts.assign(n + 1, 1); begun.assign(n, 0); turn++; here.clear();
    for (int& s : f.starts) if ((s = f.number(s, here)) == NONE) return false;
    for (int t = 0; t < n; t++) {                                        // on
        const u16* const c = classes + ptr[t]; const int P = ptr[t + 1] - ptr[t], Q = (int)here.size();
        if (used + (int64_t)P * Q > Finder::LOOKS) return false;
        counts[t] = Q; begun[t] = used; turn++; there.clear();
        for (int q = 0; q < Q; q++) {
            u8* const out = raw.data() + used + q * P; const int* const row = rows.of(here[q]); int last = -1, to = NONE;
            if (!row) { std::memset(out, NONE, P); continue; }
            const int gone = rows.gone();
            for (int p = 0; p < P; p++) {
                const int s = row[c[p]];
                if (s != last) {                                         // (neighbours mostly lead alike)
                    last = s;
                    if (s == gone) to = NONE;
                    else if (t + 1 == n) to = rows.accept[s] ? 0 : NONE;
                    else if ((to = f.number(s, there)) == NONE) return false;
                }
                out[p] = (u8)to;
            }
        }
        used += P * Q; std::swap(here, there);
    }
    u8 stays[256]; std::memset(stays, NONE, 256); stays[0] = 0;          // a column of the next boundary's number among those that stay
    at.resize(first + n); step.resize(first + n); bits_at.resize(first + n); int after = 1;
    for (int t = n - 1; t >= 0; t--) {                                   // back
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
        at[first + t] = (int)next.size(); step[first + t] = P; next.insert(next.end(), table, table + kept * P); bits_at[first + t] = (int)bits.size(); bits.insert(bits.end(), on, on + kept);
        W = std::max({W, kept, after}); moves = std::max(moves, all); pairs = std::max(pairs, taken);
        counts[t] = after = kept; std::memcpy(stays, mine, 256);
    }
    for (int& s : f.starts) s = stays[s] == NONE ? -1 : stays[s];
    columns.insert(columns.end(), counts.begin(), counts.end());
    return true;
}

void Reached::tell(int64_t list, int words, int* row, u16* told, int8_t* to) const {
#ifdef VECTORS
    if (step[list] == 64 && kinds <= 64 && allowed && has_vectors()) { tell_512(list, words, row, told, to); return; }
#endif
    const int P = ptr[list + 1] - ptr[list], S = step[list], Q = many(list / n, (int)(list % n)); const u8* const x = next.data() + at[list]; const uint64_t* const on = bits.data() + bits_at[list];
    u16* const first = reinterpret_cast<u16*>(row); u16* const move = first + W + 1; u16* const mp = told + 1; u16* const mc = mp + moves + 1; unsigned* const next_ones = reinterpret_cast<unsigned*>(row) + (W + 1 + moves + 1) / 2;
    int k = 0, c = 0; std::memset(to, NONE, (size_t)W * kinds); std::memset(next_ones, 0, sizeof(unsigned) * W * words);
    for (int q = 0; q < Q; q++) {
        const u8* const y = x + (size_t)q * S; std::memcpy(to + (size_t)q * kinds, y, P); first[q] = (u16)k;
        for (int w = 0; w < words; w++) next_ones[q * words + w] = (unsigned)(on[q] >> (32 * w));
        u16 place[64]; int many_of[64];
        if (!(on[q] & (on[q] - 1))) {                                    // (one move: all of its classes)
            move[k] = (u16)(q << 8 | __builtin_ctzll(on[q])); mp[k++] = (u16)c;
            for (int p = 0; p < P; p++) { mc[c] = (u16)p; c += y[p] != NONE; }
            continue;
        }
        for (uint64_t o = on[q]; o; o &= o - 1) many_of[__builtin_ctzll(o)] = 0;
        for (int p = 0; p < P; p++) if (y[p] != NONE) many_of[y[p]]++;
        for (uint64_t o = on[q]; o; o &= o - 1) { const int r = __builtin_ctzll(o); move[k] = (u16)(q << 8 | r); mp[k++] = place[r] = (u16)c; c += many_of[r]; }
        for (int p = 0; p < P; p++) if (y[p] != NONE) mc[place[y[p]]++] = (u16)p;
    }
    for (int q = Q; q <= W; q++) first[q] = (u16)k;
    told[0] = (u16)k; mp[k] = (u16)c;
}

// -------------------------------------------------------------------------------------------------
// 64 classes at a time: a column's row is one vector of bytes, NONE behind the list's last class
// -------------------------------------------------------------------------------------------------
#ifdef VECTORS

V512 bool Reached::set_512(Finder& f, const int* ptr, int most) {
    const size_t first = at.size(); int used = 0; int64_t looks = 0; Rows& rows = *f.rows; const u16* const classes = this->classes.data(); auto &begun = f.begun, &counts = f.counts, &here = f.here, &there = f.there; int& turn = f.turn;
    alignas(64) u16 leads[MOST][64]; const __m512i none = _mm512_set1_epi8((char)NONE);                                                  // (where a boundary's states lead by every class)
    counts.assign(n + 1, 1); begun.assign(n, 0); turn++; here.clear();
    for (int& s : f.starts) if ((s = f.stamped(s, here)) == NONE) return false;
    for (int t = 0; t < n; t++) {                                        // on
        const u16* const c = classes + ptr[t]; const int P = ptr[t + 1] - ptr[t], Q = (int)here.size(); bool dead[MOST];
        if ((looks += (int64_t)P * Q) > Finder::LOOKS) return false;
        if (f.lines.size() < (size_t)(used + Q)) f.lines.resize((size_t)2 * (used + Q) + 64);
        counts[t] = Q; begun[t] = used; turn++; there.clear();
        // all look-ups of the boundary first: what is written by twos is not read at once by 64s
        for (int q = 0; q < Q; q++) { const int* const row = rows.of(here[q]); dead[q] = !row; if (row) for (int p = 0; p < P; p++) leads[q][p] = (u16)row[c[p]]; }
        const int gone = rows.gone(); const __mmask64 in = P >= 64 ? ~0ull : (1ull << P) - 1;
        for (int q = 0; q < Q; q++) {
            u8* const out = f.lines[used + q].at;
            if (dead[q]) { _mm512_store_si512(out, none); continue; }
            __m256i half[2] = {_mm256_set1_epi8((char)NONE), _mm256_set1_epi8((char)NONE)};
            for (int k = 0; 32 * k < P; k++) {
                const __m512i v = _mm512_load_si512(leads[q] + 32 * k); __mmask32 left = (__mmask32)(in >> (32 * k));
                while (left) {                                           // (a state after another, of those that the classes lead to)
                    const int s = leads[q][32 * k + _tzcnt_u32(left)]; const __mmask32 same = _mm512_mask_cmpeq_epi16_mask(left, v, _mm512_set1_epi16((short)s)); int to = NONE;
                    if (s != gone) { if (t + 1 == n) to = rows.accept[s] ? 0 : NONE; else if ((to = f.stamped(s, there)) == NONE) return false; }
                    half[k] = _mm256_mask_mov_epi8(half[k], same, _mm256_set1_epi8((char)to)); left &= ~same;
                }
            }
            _mm512_store_si512(out, _mm512_inserti64x4(_mm512_castsi256_si512(half[0]), half[1], 1));
        }
        used += Q; std::swap(here, there);
    }
    alignas(64) u8 stays[256]; std::memset(stays, NONE, 256); stays[0] = 0;                                                              // a column of the next boundary's number among those that stay
    at.resize(first + n); step.resize(first + n, 64); bits_at.resize(first + n); int after = 1;
    for (int t = n - 1; t >= 0; t--) {                                   // back
        const int Q = counts[t]; Line* const table = f.lines.data() + begun[t]; alignas(64) u8 mine[256]; uint64_t on[MOST]; int kept = 0, all = 0, taken = 0; std::memset(mine, NONE, 256);
        const __m512i s0 = _mm512_load_si512(stays), s1 = _mm512_load_si512(stays + 64), s2 = _mm512_load_si512(stays + 128), s3 = _mm512_load_si512(stays + 192);
        for (int q = 0; q < Q; q++) {
            const __m512i x = _mm512_load_si512(table[q].at), y = _mm512_mask_blend_epi8(_mm512_movepi8_mask(x), _mm512_permutex2var_epi8(s0, x, s1), _mm512_permutex2var_epi8(s2, x, s3)); uint64_t left = _mm512_cmpneq_epi8_mask(y, none);
            if (!left) continue;
            int k = 0; while (k < kept && _mm512_cmpneq_epi8_mask(y, _mm512_load_si512(table[k].at))) k++;
            if (k == kept) {
                taken += (int)_mm_popcnt_u64(left); _mm512_store_si512(table[k].at, y); uint64_t to = 0;
                while (left) { const u8 v = table[k].at[_tzcnt_u64(left)]; to |= 1ull << (v & 63); left &= ~_mm512_cmpeq_epi8_mask(y, _mm512_set1_epi8((char)v)); }
                on[k] = to; kept++; all += (int)_mm_popcnt_u64(to);
            }
            mine[q] = (u8)k;
        }
        if (kept > most) return false;
        at[first + t] = (int)next.size(); next.insert(next.end(), table[0].at, table[0].at + (size_t)64 * kept); bits_at[first + t] = (int)bits.size(); bits.insert(bits.end(), on, on + kept);
        W = std::max({W, kept, after}); moves = std::max(moves, all); pairs = std::max(pairs, taken);
        counts[t] = after = kept; std::memcpy(stays, mine, 256);
    }
    for (int& s : f.starts) s = stays[s] == NONE ? -1 : stays[s];
    columns.insert(columns.end(), counts.begin(), counts.end());
    return true;
}

V512 void Reached::tell_512(int64_t list, int words, int* row, u16* told, int8_t* to) const {
    const int Q = many(list / n, (int)(list % n)); const u8* const x = next.data() + at[list]; const uint64_t* const on = bits.data() + bits_at[list];
    u16* const first = reinterpret_cast<u16*>(row); u16* const move = first + W + 1; u16* const mp = told + 1; u16* const mc = mp + moves + 1; unsigned* const next_ones = reinterpret_cast<unsigned*>(row) + (W + 1 + moves + 1) / 2;
    alignas(64) static const u8 UP_TO[64] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
    const __m512i numbers = _mm512_load_si512(UP_TO); const __mmask64 in = kinds >= 64 ? ~0ull : (1ull << kinds) - 1;
    int k = 0, c = 0; std::memset(next_ones, 0, sizeof(unsigned) * W * words);
    for (int q = 0; q < Q; q++) {
        const __m512i y = _mm512_loadu_si512(x + (size_t)64 * q); _mm512_mask_storeu_epi8(to + (size_t)q * kinds, in, y); first[q] = (u16)k;
        for (int w = 0; w < words; w++) next_ones[q * words + w] = (unsigned)(on[q] >> (32 * w));
        for (uint64_t o = on[q]; o; o &= o - 1) {                        // a move: the numbers of its classes, together
            const int r = (int)_tzcnt_u64(o); const __mmask64 its = _mm512_cmpeq_epi8_mask(y, _mm512_set1_epi8((char)r)); const int some = (int)_mm_popcnt_u64(its); const __mmask64 to_some = some >= 64 ? ~0ull : (1ull << some) - 1;
            move[k] = (u16)(q << 8 | r); mp[k++] = (u16)c; const __m512i z = _mm512_maskz_compress_epi8(its, numbers);
            _mm512_mask_storeu_epi16(mc + c, (__mmask32)to_some, _mm512_cvtepu8_epi16(_mm512_castsi512_si256(z)));
            if (some > 32) _mm512_mask_storeu_epi16(mc + c + 32, (__mmask32)(to_some >> 32), _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(z, 1)));
            c += some;
        }
    }
    if (Q < W) std::memset(to + (size_t)Q * kinds, NONE, (size_t)(W - Q) * kinds);
    for (int q = Q; q <= W; q++) first[q] = (u16)k;
    told[0] = (u16)k; mp[k] = (u16)c;
}
#else
bool Reached::set_512(Finder& f, const int* ptr, int most) { return set(f, ptr, most); }
void Reached::tell_512(int64_t, int, int*, u16*, int8_t*) const {}
#endif

}  // namespace pyjuice_reached

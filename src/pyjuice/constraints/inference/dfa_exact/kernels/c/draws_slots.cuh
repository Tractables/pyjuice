// DRAWING strings of a session's chain from p(string | evidence, constraint) (`chain.cu`, which this is a part of), as `draws.cuh` those of circuits that are every sample's.
//
//   WALK   a warp a string, from latent to latent: at level l, under state i and at the automaton's column q, first its state z, then a move of the automaton's, to a next column n by a set of classes
//
//            z ~ W[l][i][z] over[l][q][z]        (move, n) ~ T[move][z] below[l + 1][n][z]
//
//          -- two round trips to memory a level: SUFFIX has the sums `over` of the latter on its way to `below`, and leaves them where strings are drawn. What the weights of a choice add up to is known, then: below[l][q][i] and
//          over[l][q][z]. A thread has its own as parts of the whole, and one reduce decides (`racing.cuh`). It starts at the root, or, of a row whose first tokens are given, where PREFIX leaves it
//   SLOTS  a warp a string's variable: one of the slots of the move's classes, by their weights under the state (their sum: T's and Z's); its token
//
// Of many strings a row, SLOTS reads the slots' weights turned round:
//
//   TURN   a CTA 64 slots of a variable: L by state and slot, the slots in the order they are read in. (As it is, 32 bytes come for every 4)
//
// And of a batch's slots, whose weights nobody keeps (`emit.cuh`):
//
//   ROWS   in place of SLOTS: one of the rows of sums of the move's classes, a class in a tile; then one of its slots, whose weights under the state it makes from the sum's tensors, as EMIT does: a tile's, of the variable's eight
//
// Random numbers: by the call's key, the string, the level, the thread.
#pragma once
#include "racing.cuh"

namespace {

struct DrawArgs {
    ChainArgs c; const float* over; const float* own; const u16* book; const u16* told; const int* names;                                                    // `over` with nothing observed (F's), and under the rows' own evidence (below's)
    const int4* rows;                                                    // [rows]: the level a string starts at, the last one that something is wanted at (-1: nothing is, or no string goes on), the column there, the last level that something is observed at
    const int* what;                                                     // [rows][levels + 2]: the number of the class of a level's token among the slots'; -1: it is missing; -2: the level has no variable
    const int* x;                                                        // [rows][variables]: a token, -1: missing, -2: to be drawn
    int2* picked; long long* out;                                        // [strings][variables]: {the state | the variable's live move, or set, << 8 (-1: none), log2 of the move's mass there}; the strings
    unsigned long long key; long long mask; int strings, each, warps;    // what stands for a missing token; how many strings a row; warps a CTA
};
// What SLOTS is told: of `strings` strings, `each` a row, the variables from `first` on, `many`; picked as WALK's, or (risen) UP's, of all variables and without the moves' masses
struct Picks {
    Shape s; const float* L; const float* Z; const float* T; const u16* book; const u16* told; const int* names; const int* x; const int2* picked; long long* out;
    float* turned;                                                       // [lists, or tables][64][slots in the book's order]: TURN's, if any (`apart`: a row has its own)
    unsigned long long key; int E, sT, own, apart, strings, each, first, many, warps, risen;
    __device__ __forceinline__ long table(long b, int t) const { return (sT ? b * s.nv : 0) + t; }
    __device__ __forceinline__ long list(long b, int t) const { return (own ? b * s.nv : 0) + t; }
    __device__ __forceinline__ float mass(long b, int t, int move, int z) const { return __ldg(T + ((sT ? b * E : 0) + t * s.moves + move) * 64 + z); }
};

// (One path for every level, whatever it has: a warp alone waits for every branch. What a level does not have is asked for all the same, somewhere it may read, and left out. And what does not depend on the choice before is worked out while
// the loads that do are under way: the random numbers, the addresses of the level after)
template <bool WIDE> struct Walk : Racing<1, 2, 1> {
    static constexpr int MINE = WIDE ? 4 : 2;                            // words a thread, of moves: under few columns there are no more than columns, QW
    const DrawArgs& S; const ChainArgs& A; const int s; const long b;
    __device__ __forceinline__ Walk(const DrawArgs& S, int lane, int s) : Racing<1, 2, 1>(lane, nullptr, nullptr, nullptr), S(S), A(S.c), s(s), b(s / S.each) {}
    // the tokens as they are given
    __device__ __forceinline__ void as_given() const { const int n = A.s.nv; for (int k = lane; k < n; k += 32) { const int v = get(S.x + b * n + k); S.out[(long)s * n + k] = v >= 0 ? v : S.mask; } }
    __device__ __forceinline__ static float2 two_at(const float* p, int lane) { return __ldg(reinterpret_cast<const float2*>(p) + lane); }
    template <class X> __device__ __forceinline__ static X of(X x, unsigned best) { return __shfl_sync(FULL, x, best & 31); }
    template <class X> __device__ __forceinline__ static X pick(const X (&x)[MINE], int k) {
        if constexpr (MINE == 2) return k ? x[1] : x[0];
        else { const X p = k & 1 ? x[1] : x[0], q = k & 1 ? x[3] : x[2]; return k & 2 ? q : p; }
    }

    // What is read of a level: its variable, the first of its moves' masses, what the row has there; of a wide automaton, its first word among the marks and the first of its rows of F
    struct Raw { int var, move, what, word, first; };
    __device__ __forceinline__ Raw raw(int l) const {
        const Level* const v = A.lv + min(l, A.NL - 1); Raw r; r.var = get(&v->var); r.move = get(&v->move); r.what = get(S.what + b * (A.NL + 2) + l);
        r.word = !WIDE ? 0 : A.marks ? get(&v->word) : get(&v->row); r.first = WIDE && A.marks ? get(A.first(b, min(l, A.NL - 1))) : 0;
        return r;
    }
    // .. and where all that a step reads of it begins: the weights of its nodes, its moves' masses, the first moves of its columns and its moves, where tokens lead; the rows of `below` and `over`, and which columns have one (`Rows`; none: all)
    struct At { int var, what; const float* D; const float* T; const u16* list; const int* columns; const signed char* next; const float* below; const float* over; const int2* marks; };
    __device__ __forceinline__ At at(const Raw& r, int l, int seen) const {
        At a; const int var = max(r.var, 0); l = min(l, A.NL - 1);
        a.var = r.var; a.what = r.what; a.D = A.D + A.weights(b, l); a.T = A.T + ((A.sT ? b * A.E : 0) + r.move) * 64; a.list = reinterpret_cast<const u16*>(A.rows + A.list(b, var) * A.s.row()); a.marks = nullptr; a.columns = nullptr; a.next = nullptr;
        if constexpr (WIDE) {
            const long first = (A.marks ? (long)r.first : (A.sF ? b * A.marked : 0) + r.word) * 64;
            a.columns = A.columns + (long)var * (A.cols + 1); a.below = A.F + first; a.over = S.over + first; a.marks = A.marks ? A.mark(b, r.word) : nullptr;
        } else { const bool own = l <= seen; const long first = ((own || A.sF ? b * A.NL : 0) + l) * A.cols * 64; a.next = A.nxt + A.list(b, var) * A.s.W * A.kinds + max(r.what, 0); a.below = (own ? A.below : A.F) + first; a.over = (own ? S.own : S.over) + first; }
        return a;
    }
    // a column's number among those that have a row (-1: it has none)
    __device__ __forceinline__ static int row_of(const int2* marks, int q, int2 m) {
        if (!WIDE || !marks) return q;
        return (unsigned)m.x >> (q & 31) & 1u ? m.y + __popc((unsigned)m.x & ((1u << (q & 31)) - 1u)) : -1;
    }
    __device__ __forceinline__ int2 mark_of(const int2* marks, int q) const { return WIDE && marks ? get(marks + (q >> 5)) : make_int2(0, 0); }
    // where the moves of its variable from column q begin (the next column's: where they end), and a word of them: the next column, by which set of classes
    __device__ __forceinline__ int begin_of(const At& a, int q) const { if constexpr (WIDE) return get(a.columns + q); else return get(a.list + q); }
    __device__ __forceinline__ unsigned word_of(const At& a, int k) const { if constexpr (WIDE) return get(A.steps + k); else return get(a.list + A.s.W + 1 + k); }
    // the words a thread has of the moves first .. first + many (-- past them: the last one)
    struct Words { unsigned word[MINE]; };
    __device__ __forceinline__ Words words(const At& a, int first, int many) const {
        Words w;
#pragma unroll
        for (int k = 0; k < MINE; k++) w.word[k] = word_of(a, first + max(min(lane + 32 * k, many - 1), 0));
        return w;
    }
    // One of the things of all threads, of weight `sum` a thread: the last bits say which thread has it, the others how much the winner's weighs beside a waiting time
    __device__ __forceinline__ static unsigned race(float sum, float hurry, int lane) { return __reduce_max_sync(FULL, (__float_as_uint(hurry * sum) & ~31u) | lane); }
    __device__ __forceinline__ static bool sure(unsigned best) { return best - LEAST < MOST - LEAST; }

    // Under a wide automaton, of the moves of a thread's words: the numbers of their sets among the live ones (and the next set's: larger where it is one), where the moves of their next columns begin and end, and which rows these have
    struct Sets { int rank[MINE], other[MINE], begin[MINE], end[MINE]; int2 mark[MINE]; };
    __device__ __forceinline__ Sets look(const At& a, const At& next, const int2* marks, const Words& w) const {
        Sets m;
        if constexpr (WIDE) {
#pragma unroll
            for (int k = 0; k < MINE; k++) {
                const int set = w.word[k] & 0xffffu, to = w.word[k] >> 16; m.rank[k] = get(a.list + set); m.other[k] = get(a.list + set + 1); m.mark[k] = mark_of(marks, to); m.begin[k] = begin_of(next, to); m.end[k] = begin_of(next, to + 1);
            }
        }
        return m;
    }
    // One of the moves of a thread's words (of `many`; not `open`: thread 0's first, which is where the token leads, or the column itself), by what they and all that follows weigh under state z, of 2^all together: the race it has won, its
    // number, that weight in parts, the next column, its row, where its moves begin and end. marks: of the next columns (past the last level: none)
    struct Move { unsigned key; int number, to, begin, end, row; float mass, below; };
    __device__ __forceinline__ Move one_of(const At& a, const At& next, const int2* marks, const Words& ws, const Sets& m, int first, int many, bool open, int z, float all, bool under, unsigned r0, unsigned r1) {
        float g[MINE], w[MINE], c[MINE], sum = 0.f; int number[MINE], to[MINE], begin[MINE], end[MINE], at[MINE]; bool on[MINE];
        const float* const T = a.T + z; const float* const below = next.below + z;
        if constexpr (WIDE) fence();
#pragma unroll
        for (int k = 0; k < MINE; k++) {
            on[k] = lane + 32 * k < many;
            if constexpr (WIDE) { to[k] = ws.word[k] >> 16; number[k] = m.rank[k]; begin[k] = m.begin[k]; end[k] = m.end[k]; at[k] = row_of(marks, to[k], m.mark[k]); on[k] = on[k] && at[k] >= 0 && (m.other[k] > m.rank[k] || !open); at[k] = max(at[k], 0); }
            else { at[k] = to[k] = ws.word[k] & 255u; number[k] = first + max(min(lane + 32 * k, many - 1), 0); begin[k] = begin_of(next, to[k]); end[k] = begin_of(next, to[k] + 1); }
            g[k] = get(T + 64l * (open ? number[k] : 0)); w[k] = get(below + 64l * at[k]);
        }
        fence();
#pragma unroll
        for (int k = 0; k < MINE; k++) { w[k] = under ? w[k] : 0.f; const float x = open ? g[k] + w[k] - all : w[k] > NEG ? 0.f : NEG; c[k] = sum += ex2(on[k] ? x : NEG); }
        const float goal = uniform_of(r1) * sum; int k = goal >= c[0];
        if constexpr (MINE == 4) k += (goal >= c[1]) + (goal >= c[2]);
        Move y; y.key = race(sum, hurry_of(r0), lane); y.mass = of(pick(g, k), y.key); y.below = of(pick(w, k), y.key);
        if constexpr (WIDE) { y.number = of(pick(number, k), y.key); y.to = of(pick(to, k), y.key); y.begin = of(pick(begin, k), y.key); y.end = of(pick(end, k), y.key); y.row = of(pick(at, k), y.key); }
        else {
            const unsigned x = of(k | pick(to, k) << 2, y.key), e = of((unsigned)pick(begin, k) | (unsigned)pick(end, k) << 16, y.key);
            y.to = y.row = x >> 2; y.number = first + (int)(y.key & 31u) + 32 * (x & 3u); y.begin = e & 0xffffu; y.end = e >> 16;
        }
        return y;
    }

    // `picked` of every variable that is missing. Whether there is a string
    __device__ __forceinline__ bool run(int2* const picked) {
        const int4 row = get(S.rows + b);
        if (row.y < 0) return false;
        int l = row.x, q = row.z, i = 0; const int seen_at = row.w; const bool above = l > 0;
        At a = at(raw(l), l, seen_at); Raw soon = raw(l + 1); const int2 m0 = mark_of(a.marks, q); fence();
        // what all strings of the row weigh, and, unless they start under the root's one node, every state of the first level with all that is above it
        int here = row_of(a.marks, q, m0); if (here < 0) return false;   // (no string)
        float total; float2 o = make_float2(0.f, 0.f); int first = begin_of(a, q), many = begin_of(a, q + 1) - first;
        if (above) { total = get(A.total + b); o = two_at(A.out + (b * A.NL + l) * A.outs * 64, lane); } else total = get(a.below + 64l * here);
        if (total == NEG) return false;
#pragma unroll 1
        for (;; l++) {
            // what every next state weighs with all that follows; the state's weights; the column's first moves, or where a token leads
            const bool open = a.what == -1; if (!open) many = 1;
            const float2 x = two_at(a.over + 64l * here, lane), d = two_at(a.D + 64l * i, lane); Words w = words(a, first, many); int to = q;
            if constexpr (!WIDE) { const int c = get(a.next + (long)q * A.kinds); to = a.what >= 0 ? max(c, 0) : q; }              // (a wide automaton's evidence ends before)
            fence();
            const Raw later = raw(l + 2); const At next = at(soon, l + 1, seen_at); const bool under = l + 1 < A.NL; const int2* const marks = under ? next.marks : nullptr;
            const uint4 r = philox4(S.key, (unsigned)s, (unsigned)l << 8 | (unsigned)lane, 0u); const float hurry = hurry_of(r.x), uniform = uniform_of(r.y);
            w.word[0] = open ? w.word[0] : WIDE ? (unsigned)to << 16 : (unsigned)to;
            const Sets m = look(a, next, marks, w);
            // its state. (d: 2^UP2 as large, which holds what is not under 2^-182: where that may count for something, past 2^126 times as much, the logs do)
            const bool given = above && l == row.x;                      // (by what is above it, in place of a state's weights)
            const float e0 = ex2((given ? o.x : 0.f) + x.x - total), e1 = ex2((given ? o.y : 0.f) + x.y - total); float y0 = given ? e0 : d.x * e0 * 0x1p-56f, y1 = given ? e1 : d.y * e1 * 0x1p-56f;
            unsigned best = race(y0 + y1, hurry, lane);
            if (__builtin_expect(!sure(best), 0)) {
                const float* const W = A.W + A.weights(b, l) + 128l * lane + i;
                const float g0 = given ? o.x : get(W), g1 = given ? o.y : get(W + 64); y0 = ex2(g0 + x.x - total); y1 = ex2(g1 + x.y - total);
                best = race(y0 + y1, hurry, lane);
                if (!sure(best)) return false;
            }
            const bool second = uniform * (y0 + y1) >= y0; const int z = of(2 * lane + (int)second, best); const float all = of(second ? x.y : x.x, best);
            // and a move; there, what the state weighs with all that follows
            Move y = one_of(a, next, marks, w, m, first, many, open, z, all, under, r.z, r.w);
            if constexpr (WIDE) if (__builtin_expect(many > 32 * MINE, 0)) {
#pragma unroll 1
                for (int from = 32 * MINE, round = 1; from < many; from += 32 * MINE, round++) {
                    const Words w1 = words(a, first + from, many - from); fence();
                    const uint4 p = philox4(S.key, (unsigned)s, (unsigned)l << 8 | (unsigned)lane, (unsigned)round);
                    const Move y1 = one_of(a, next, marks, w1, look(a, next, marks, w1), first + from, many - from, true, z, all, under, p.x, p.y);
                    if (y1.key > y.key) y = y1;
                }
            }
            if (!sure(y.key)) return false;
            if (open && lane == 0) picked[a.var] = make_int2(z | y.number << 8, __float_as_int(y.mass));
            if (l == row.y) return true;
            i = z; q = y.to; total = y.below; here = y.row; first = y.begin; many = y.end - y.begin; a = next; soon = later;
        }
    }
};
// The classes of a move (sM: [33] of a warp, a bit a class)
__device__ __forceinline__ void classes_of(const Book& m, int e0, int e1, int lane, unsigned* sM) {
    sM[lane] = 0u; if (lane == 0) sM[32] = 0u;
    __syncwarp();
#pragma unroll 1
    for (int from = e0 + lane; from < e1; from += 32 * 4) {
        int c[4];
#pragma unroll
        for (int u = 0; u < 4; u++) c[u] = from + 32 * u < e1 ? __ldg(m.mc + from + 32 * u) : -1;
#pragma unroll
        for (int u = 0; u < 4; u++) if (c[u] >= 0) atomicOr(sM + (c[u] >> 5), 1u << (c[u] & 31));
    }
    __syncwarp();
}
__device__ __forceinline__ bool is_in(const unsigned* sM, unsigned c) { return sM[min(c, 1024u) >> 5] >> (c & 31u) & 1u; }
// One of the slots of string i's variable t, by what WALK has picked for it; its token. A lane has 32 of the slots as they lie by class, and looks up whether each one's class is the move's
template <bool TURNED> __device__ __forceinline__ void slot(const Picks& P, int i, int t, int2 got, int lane, unsigned* sM) {
    const Shape& s = P.s; const long b = i / P.each, list = P.list(b, t), at = P.table(b, t); constexpr int PAIRS = SLOTS / 64;
    const int z = got.x & 255, move = got.x >> 8; const Book m(P.book + list * s.book(), P.told + list * s.told(), s);
    unsigned kr[PAIRS], so[PAIRS];                                       // two slots' numbers a word
#pragma unroll
    for (int u = 0; u < PAIRS; u++) { const int k = lane + 32 * u; const bool on = 2 * k < s.K; kr[u] = on ? __ldg(reinterpret_cast<const unsigned*>(m.kr) + k) : ~0u; so[u] = on ? __ldg(reinterpret_cast<const unsigned*>(m.so) + k) : 0u; }
    const int e0 = __ldg(m.mp + move), e1 = __ldg(m.mp + move + 1); const float z1 = __ldg(P.Z + at * 64 + z), mass = P.risen ? P.mass(b, t, move, z) : __int_as_float(got.y);
    classes_of(m, e0, e1, lane, sM);
    const float* const L = TURNED ? P.turned + (((P.apart ? b * s.nv : 0) + t) * 64 + z) * s.K : P.L + at * s.K * 64 + z;
    float x[2 * PAIRS]; unsigned mine = 0u; static_assert(2 * PAIRS == 32);                                                                 // mine: the lane's slots that are the move's, a bit each
#pragma unroll
    for (int u = 0; u < 2 * PAIRS; u++) { const unsigned c = u & 1 ? kr[u >> 1] >> 16 : kr[u >> 1] & 0xffffu; const bool on = c != 0xffffu && is_in(sM, c); mine |= (unsigned)on << u; }
#pragma unroll
    for (int u = 0; u < 2 * PAIRS; u++) { const int k = u & 1 ? so[u >> 1] >> 16 : so[u >> 1] & 0xffffu; x[u] = mine >> u & 1u ? __ldg(TURNED ? L + 2 * (lane + 32 * (u >> 1)) + (u & 1) : L + 64l * k) : NEG; }
    const float all = mass + z1;                        // log2 of what the move's slots weigh together
    const uint4 r = philox4(P.key, (unsigned)i, (unsigned)t << 8 | (unsigned)lane, 0x80000000u); float total = 0.f;
#pragma unroll
    for (int u = 0; u < 2 * PAIRS; u++) x[u] = total += ex2(x[u] - all);
    const unsigned best = __reduce_max_sync(FULL, (__float_as_uint(hurry_of(r.y) * total) & ~31u) | lane);
    if (best < 32u || lane != (int)(best & 31u)) return;
    const float goal = uniform_of(r.x) * total; int u = 0;               // (less than all of it: one of the move's)
#pragma unroll
    for (int a = 0; a < 2 * PAIRS - 1; a++) u += goal >= x[a];
    P.out[(long)i * s.nv + t] = __ldg(P.names + (2 * list + 1) * s.K + 2 * (lane + 32 * (u >> 1)) + (u & 1));
}

template <bool WIDE> __global__ void __launch_bounds__(NT) ch_draw_kernel(const DrawArgs S) {                               // CTA: a warp a string
    const int s = S.warps * blockIdx.x + (threadIdx.x >> 5), n = S.c.s.nv, lane = threadIdx.x & 31;
    if (s >= S.strings) return;
    Walk<WIDE> d(S, lane, s); int2* const picked = S.picked + (long)s * n;
    const bool there = d.run(picked);                                    // (then what is wanted of the string is picked, all of it)
    if (!there) { __syncwarp(); for (int k = lane; k < n; k += 32) picked[k] = make_int2(-1, 0); }                             // (it is as given, whatever the first steps have led to)
    d.as_given();
    keep(d.seen);
}
__global__ void __launch_bounds__(NT) ch_turn_kernel(const Picks P) {                                                         // CTA (64 slots, variable, row)
    const Shape& s = P.s; const int tid = threadIdx.x, t = P.first + blockIdx.y, i0 = 4 * (tid & 15), p0 = 64 * blockIdx.x + 4 * (tid >> 4); const long b = blockIdx.z;
    const u16* const so = P.book + P.list(b, t) * s.book() + 2 + p0; const float* const L = P.L + P.table(b, t) * s.K * 64 + i0; float* const to = P.turned + (((P.apart ? b * s.nv : 0) + t) * 64 + i0) * s.K + p0;
    int k[4]; float4 x[4];
#pragma unroll
    for (int j = 0; j < 4; j++) k[j] = __ldg(so + j);
#pragma unroll
    for (int j = 0; j < 4; j++) x[j] = __ldg(reinterpret_cast<const float4*>(L + 64l * k[j]));
    *reinterpret_cast<float4*>(to) = make_float4(x[0].x, x[1].x, x[2].x, x[3].x); *reinterpret_cast<float4*>(to + s.K) = make_float4(x[0].y, x[1].y, x[2].y, x[3].y);
    *reinterpret_cast<float4*>(to + 2l * s.K) = make_float4(x[0].z, x[1].z, x[2].z, x[3].z); *reinterpret_cast<float4*>(to + 3l * s.K) = make_float4(x[0].w, x[1].w, x[2].w, x[3].w);
}
// what a warp of SLOTS, or ROWS, is at: a string's variable, and what is picked for it. Whether a token is wanted
__device__ __forceinline__ bool picks(const Picks& P, int& i, int& t, int2& got) {
    const int n = P.s.nv, w = threadIdx.x >> 5; const long k = (long)P.warps * blockIdx.x + w;
    if (k >= (long)P.strings * P.many) return false;
    i = k / P.many; t = P.first + k % P.many; got = __ldg(P.picked + (long)i * n + t);
    return got.x >= 0 && (P.risen || __ldg(P.x + (long)(i / P.each) * n + t) == -2);
}
template <bool TURNED> __global__ void __launch_bounds__(NT, 2) ch_draw_slots_kernel(const Picks P) {                        // CTA: a warp a (string, variable)
    __shared__ unsigned sM[NT / 32][33]; int i, t; int2 got;
    if (picks(P, i, t, got)) slot<TURNED>(P, i, t, got, threadIdx.x & 31, sM[threadIdx.x >> 5]);
}

// ROWS: rows [samples][variables][all][64] as EMIT leaves them; the sums of the variables from `from` on, in the form that it reads them in; ids: the slots' tokens (none: their numbers). Loads one behind the other, each asked
// for as soon as what it goes by is there: what is picked; what goes by the state, of all rows; the move's classes -- a row --; its tile's slots; their parameters and the first term's factors; the second's
struct RowPicks { Sum s[MOST_SUMS]; Picks p; const float* theta; const float* rows; const int* ids; int all, from; };
static_assert(sizeof(RowPicks) <= 4096);
__global__ void __launch_bounds__(NT, 1) ch_draw_rows_kernel(const RowPicks A) {                                              // CTA: a warp a (string, variable)
    __shared__ unsigned sM_[NT / 32][33]; unsigned* const sM = sM_[threadIdx.x >> 5]; const Picks& P = A.p; const Shape& s = P.s; const int lane = threadIdx.x & 31; int i, t; int2 got;
    if (!picks(P, i, t, got)) return;
    const long b = i / P.each, list = P.list(b, t), at = P.table(b, t), b1 = P.sT ? b : 0; const int z = got.x & 255, move = got.x >> 8; const Book m(P.book + list * s.book(), P.told + list * s.told(), s);
    const Sum& x = A.s[t - A.from]; const int R0 = x.R[0], R1 = x.R[1], N = x.N; constexpr int AHEAD = 12; const float* const rows = A.rows + at * A.all * 64 + z;
    float4 a[FACTOR / 4]; int c[AHEAD]; float y[AHEAD], a0[FACTOR];
#pragma unroll
    for (int r = 0; r < FACTOR / 4; r++) a[r] = 4 * r < R1 ? __ldg(reinterpret_cast<const float4*>(x.A[1] + b1 * x.sA[1] + (long)z * R1) + r) : all4(0.f);
    const int e0 = __ldg(m.mp + move), e1 = __ldg(m.mp + move + 1); const float z1 = __ldg(P.Z + at * 64 + z), mass = P.risen ? P.mass(b, t, move, z) : __int_as_float(got.y);
#pragma unroll
    for (int u = 0; u < AHEAD; u++) { const int k = lane + 32 * u; c[u] = k < A.all ? __ldg(m.cells + k) : 0xffff; y[u] = k < A.all ? __ldg(rows + 64l * k) : NEG; }
#pragma unroll
    for (int r = 0; r < FACTOR; r++) a0[r] = r < R0 ? __ldg(x.A[0] + b1 * x.sA[0] + (long)z * R0 + r) : 0.f;
    classes_of(m, e0, e1, lane, sM);
    // one of the lane's rows, as often as it is of all of them
    const float together = mass + z1; const uint4 r = philox4(P.key, (unsigned)i, (unsigned)t << 8 | (unsigned)lane, 0x80000000u); int cell = -1; float total = 0.f, weight = NEG;
#pragma unroll 1
    for (int from = lane, round = 0;;) {
        float upto[AHEAD], sum = 0.f;
#pragma unroll
        for (int u = 0; u < AHEAD; u++) { y[u] = c[u] != 0xffff && is_in(sM, c[u] >> IN_TILES) ? y[u] : NEG; upto[u] = sum += ex2(y[u] - together); }
        const uint4 q = round ? philox4(P.key, (unsigned)i, (unsigned)t << 8 | (unsigned)lane, 0x80000000u | (unsigned)round) : r; total += sum;
        if (sum > 0.f && (!round || uniform_of(q.z) * total < sum)) {
            const float goal = uniform_of(q.x) * sum; cell = c[0]; weight = y[0];
#pragma unroll
            for (int k = 1; k < AHEAD; k++) { const bool past = goal >= upto[k - 1]; cell = past ? c[k] : cell; weight = past ? y[k] : weight; }             // (no index that is known at run time alone)
        }
        from += 32 * AHEAD; round++; if (from - lane >= A.all) break;    // (more rows are rare)
#pragma unroll
        for (int u = 0; u < AHEAD; u++) { const int k = from + 32 * u; c[u] = k < A.all ? __ldg(m.cells + k) : 0xffff; y[u] = k < A.all ? __ldg(rows + 64l * k) : NEG; }
    }
    unsigned best = __reduce_max_sync(FULL, (__float_as_uint(hurry_of(r.y) * total) & ~31u) | lane);
    if (best < 32u) return;
    cell = __shfl_sync(FULL, cell, best & 31u); weight = __shfl_sync(FULL, weight, best & 31u);
    // the tile's slots, four a lane, and which of them have the row's class: what they weigh, where the weights are not kept with the bits that EMIT gives them -- a seed's strings are the same, whatever was asked before
    const int c0 = (cell & (TILES - 1)) * TILE + 4 * lane, kind = cell >> IN_TILES; const bool there = c0 < N; int k[4], token[4]; float l[4];
#pragma unroll
    for (int j = 0; j < 4; j++) { const int c = c0 + j; k[j] = c < s.K ? __ldg(m.ks + c) : -1; token[j] = !A.ids ? c : c < s.K ? __ldg(A.ids + list * s.K + c) : -1; }
    if (P.L) {
#pragma unroll
        for (int j = 0; j < 4; j++) l[j] = c0 + j < s.K ? __ldg(P.L + (at * s.K + c0 + j) * 64 + z) : NEG;
    } else {
        int g[4], col[4]; float q[4], f[FACTOR][4], w[4] = {0.f, 0.f, 0.f, 0.f};
        const float4 prior = x.C && there ? __ldg(reinterpret_cast<const float4*>(x.C + b1 * x.sC + c0)) : all4(0.f);
#pragma unroll
        for (int j = 0; j < 4; j++) { const int c = c0 + j; g[j] = c < N ? __ldg(x.first + (z >> x.lb) * x.blocks + (c >> x.lc)) : -1; col[j] = R0 && c < N ? __ldg(x.map[0] + c) : 0; }
#pragma unroll
        for (int j = 0; j < 4; j++) { const int c = c0 + j; q[j] = g[j] < 0 ? 0.f : __ldg(A.theta + g[j] + ((c & ((1 << x.lc) - 1)) << x.lb) + (z & ((1 << x.lb) - 1))); }
        {   // the first term: a column a slot, or one for all four
            const bool one = col[1] == col[0] && col[2] == col[0] && col[3] == col[0]; const float* const from = x.B[0] + b1 * x.sB[0];
#pragma unroll
            for (int r = 0; r < FACTOR; r++)
#pragma unroll
                for (int j = 0; j < 4; j++) f[r][j] = r < R0 && (!j || !one) ? __ldg(from + (long)r * x.W[0] + col[j]) : 0.f;
#pragma unroll
            for (int r = 0; r < FACTOR; r++)
#pragma unroll
                for (int j = 0; j < 4; j++) w[j] = fmaf(a0[r], f[r][j], w[j]);
#pragma unroll
            for (int j = 1; j < 4; j++) w[j] = one ? w[0] : w[j];
        }
        float4 v = make_float4(w[0], w[1], w[2], w[3]), e[FACTOR]; const float4* const B = reinterpret_cast<const float4*>(x.B[1] + b1 * x.sB[1] + c0);
#pragma unroll
        for (int r = 0; r < FACTOR; r++) e[r] = r < R1 && there ? __ldg(B + (long)r * (N / 4)) : all4(0.f);
#pragma unroll
        for (int r = 0; r < FACTOR; r++) { const float4& y = a[r >> 2]; const float g = (r & 3) == 0 ? y.x : (r & 3) == 1 ? y.y : (r & 3) == 2 ? y.z : y.w; if (r < R1) v = make_float4(fmaf(g, e[r].x, v.x), fmaf(g, e[r].y, v.y), fmaf(g, e[r].z, v.z), fmaf(g, e[r].w, v.w)); }
        const float u[4] = {v.x, v.y, v.z, v.w}, c[4] = {prior.x, prior.y, prior.z, prior.w};
#pragma unroll
        for (int j = 0; j < 4; j++) { const bool tiny = q[j] < 0x1p-126f; const float th = lg(tiny ? q[j] * 0x1p24f : q[j]) - (tiny ? 24.f : 0.f), y = fmaf(u[j] + c[j], LOG2E, th); l[j] = q[j] == 0.f ? NEG : y; }
    }
    float upto[4], sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) upto[j] = sum += k[j] == kind && l[j] != NEG ? ex2(l[j] - weight) : 0.f;
    best = __reduce_max_sync(FULL, (__float_as_uint(hurry_of(r.w) * sum) & ~31u) | lane);
    if (best < 32u || lane != (int)(best & 31u)) return;
    const float goal = uniform_of(r.z) * sum;
    P.out[(long)i * s.nv + t] = goal < upto[0] ? token[0] : goal < upto[1] ? token[1] : goal < upto[2] ? token[2] : token[3];
}

}  // namespace

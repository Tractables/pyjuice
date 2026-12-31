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
    float* turned; int apart;                                            // [lists, or tables][64][slots in the book's order]: TURN's, if any; whether a row has its own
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
// One of the slots of string i's variable t, by what WALK has picked for it; its token. sN, sB: [33], [32] of a warp
template <bool TURNED> __device__ __forceinline__ void slot(const DrawArgs& S, int i, int t, int2 got, int lane, int* sN, int* sB) {
    const ChainArgs& A = S.c; const Shape& s = A.s; const long b = i / S.each, list = A.list(b, t), at = A.table(b, t);
    const int z = got.x & 255, move = got.x >> 8; const Book m(S.book + list * s.book(), S.told + list * s.told(), s); const int e0 = __ldg(m.mp + move), e1 = __ldg(m.mp + move + 1);
    const float all = __int_as_float(got.y) + __ldg(A.Z + at * 64 + z);  // log2 of what the move's slots weigh together
    const float* const L = TURNED ? S.turned + (((S.apart ? b * s.nv : 0) + t) * 64 + z) * s.K : A.L + at * s.K * 64 + z; float total = 0.f, hurry = 0.f; int mine = -1;
#pragma unroll 1
    for (int from = e0, round = 0; from < e1; from += 32) {              // 32 of its classes: the slots before every one's, and where they begin in the book
        const bool on = from + lane < e1; const int c = on ? __ldg(m.mc + from + lane) : 0, p0 = __ldg(m.cr + c), p1 = __ldg(m.cr + c + 1); int before = on ? p1 - p0 : 0;
#pragma unroll
        for (int o = 1; o < 32; o *= 2) { const int y = __shfl_up_sync(FULL, before, o); before += lane >= o ? y : 0; }
        sN[lane + 1] = before; sB[lane] = p0; if (lane == 0) sN[0] = 0;
        const int many = __shfl_sync(FULL, before, 31);
        __syncwarp();
#pragma unroll 1
        for (int f = 0; f < many; f += 32 * 8, round++) {
            int p[8], so[8]; float x[8], sum = 0.f;
#pragma unroll
            for (int u = 0; u < 8; u++) {
                const int j = f + lane + 32 * u; int g = 0;
#pragma unroll
                for (int h = 16; h; h >>= 1) g += sN[g + h] <= j ? h : 0;                                                    // (whose class's slot number j is)
                p[u] = j < many ? sB[g] + j - sN[g] : -1; so[u] = TURNED ? max(p[u], 0) : __ldg(m.so + max(p[u], 0));
            }
#pragma unroll
            for (int u = 0; u < 8; u++) x[u] = __ldg(L + (TURNED ? 1l : 64l) * so[u]);
#pragma unroll
            for (int u = 0; u < 8; u++) x[u] = p[u] >= 0 ? x[u] : NEG;
            const uint4 r = philox4(S.key, (unsigned)i, (unsigned)t << 8 | (unsigned)lane, 0x80000000u | (unsigned)round); hurry = hurry_of(r.y);
#pragma unroll
            for (int u = 0; u < 8; u++) x[u] = sum += ex2(x[u] - all);
            total += sum;
            const float goal = uniform_of(r.x) * total;                  // (the last ones have it with `sum` of all so far)
            if (goal < sum) {
                int u = 0;
#pragma unroll
                for (int a = 0; a < 7; a++) u += goal >= x[a];
                mine = p[u];
            }
        }
        __syncwarp();
    }
    const unsigned best = __reduce_max_sync(FULL, (__float_as_uint(hurry * total) & ~31u) | lane);
    if (best < 32u) return;
    const int p = __shfl_sync(FULL, mine, best & 31);
    if (lane == 0) S.out[(long)i * s.nv + t] = __ldg(S.names + (2 * list + 1) * s.K + p);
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
struct SlotArgs { DrawArgs d; int first, many, warps; };                 // the variables from `first` on; warps a CTA
__global__ void __launch_bounds__(NT) ch_turn_kernel(const SlotArgs P) {                                                      // CTA (64 slots, variable, row)
    const DrawArgs& S = P.d; const ChainArgs& A = S.c; const Shape& s = A.s; const int tid = threadIdx.x, t = P.first + blockIdx.y, i0 = 4 * (tid & 15), p0 = 64 * blockIdx.x + 4 * (tid >> 4); const long b = blockIdx.z;
    const u16* const so = S.book + A.list(b, t) * s.book() + 2 + p0; const float* const L = A.L + A.table(b, t) * s.K * 64 + i0; float* const to = S.turned + (((S.apart ? b * s.nv : 0) + t) * 64 + i0) * s.K + p0;
    int k[4]; float4 x[4];
#pragma unroll
    for (int j = 0; j < 4; j++) k[j] = __ldg(so + j);
#pragma unroll
    for (int j = 0; j < 4; j++) x[j] = __ldg(reinterpret_cast<const float4*>(L + 64l * k[j]));
    *reinterpret_cast<float4*>(to) = make_float4(x[0].x, x[1].x, x[2].x, x[3].x); *reinterpret_cast<float4*>(to + s.K) = make_float4(x[0].y, x[1].y, x[2].y, x[3].y);
    *reinterpret_cast<float4*>(to + 2l * s.K) = make_float4(x[0].z, x[1].z, x[2].z, x[3].z); *reinterpret_cast<float4*>(to + 3l * s.K) = make_float4(x[0].w, x[1].w, x[2].w, x[3].w);
}
template <bool TURNED> __global__ void __launch_bounds__(NT, 2) ch_draw_slots_kernel(const SlotArgs P) {                    // CTA: a warp a (string, variable)
    __shared__ int sN[NT / 32][33], sB[NT / 32][32];
    const DrawArgs& S = P.d; const int n = S.c.s.nv, w = threadIdx.x >> 5; const long k = (long)P.warps * blockIdx.x + w;
    if (k >= (long)S.strings * P.many) return;
    const int i = k / P.many, t = P.first + k % P.many; const int2 got = __ldg(S.picked + (long)i * n + t);
    if (__ldg(S.x + (long)(i / S.each) * n + t) == -2 && got.x >= 0) slot<TURNED>(S, i, t, got, threadIdx.x & 31, sN[w], sB[w]);
}

}  // namespace

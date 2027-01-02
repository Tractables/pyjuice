// UP: SUFFIX with nothing observed, where the part of the automaton has WARPS columns at most at every boundary (chain.cu, which this is a part of) -- what decoding asks for with every block. below[l][q][i] of the levels hi
// down to lo, a CTA a sample, its warps two TEAMS of eight that have the levels in turns. A level is two steps, a barrier after each:
//
//   its team      a thread of warp g, for its nodes i = lane and lane + 32, the shares of its eight children u from 8 g on: sum_u U[u][i] V[q][u], of every column q
//   the other     a warp a column q of the level before: V[q][u] = sum_e T[e][u] y[to(e)][u] over its moves e, where y[q][i] are the eight shares together; a lane its children lane and lane + 32
//
// Whatever else there is to do is done beside these, by warps that would wait: the sums' logs, for `below`; how large the V of a level are; where the next moves are.
//
// A level's weights, 16 KB, are in the registers of its team, which asks for the next ones of its own once it is through with them. Hence the teams: loads from global memory share one of a warp's six trackers, so that to wait for
// some is to wait for all (RTX PRO 6000, CUDA 13: with two levels' weights, or the next moves' masses, on their way in every warp a level took 550 to 700 cycles more for each). The masses come by copies to shared memory, past the trackers: those of the first two levels before any weights, the others behind these.
//
// Numbers are plain ones, not logs, U and V 2^56 as large (`UP2`), a column's V relative to 2^z, z whole: no exponential, log or largest is on the way from one level to the next. They are made relative to the largest V of the
// level under them, which is known in time. Sums that may have lost something (under `SAFE`) are made again in logs, and what comes of them (`again`).
//
// From the first level on they say what all strings weigh together (`ChainArgs::total`, if it is wanted).
//
// And, where whole strings are drawn, one a sample: one warp then goes down the levels, at each the row of its node's weights and what its column weighs under every child (kept on the way up), a race between 64 children. The
// move there was drawn on the way up, one for every (column, child): the string comes by one of them, so that all of a level's go by the same random numbers.
#pragma once
#include <type_traits>
#include "racing.cuh"

namespace {

// many [sets][variables + 2 + levels]: the columns of every boundary; the one that the set's strings begin at (-1: it has none); by level the columns of those before it | the moves of those before it << 16. live, wide: the most
// moves, and columns, of a set's levels together. picked [samples][variables]: {child | the variable's live move << 8} (-1: there is no string), out: the strings, `mask` until SLOTS has drawn them; kept [samples][wide][64]: V by level (`inside`: in shared memory); or none
struct UpArgs { ChainArgs c; const int* many; float* kept; int2* picked; long long* out; unsigned long long key; long long mask; int live, wide, inside; };
constexpr int UPS = WARPS;                                               // columns of a table
constexpr float SAFE = 0x1p-32f;                                         // as `SURE`: V are products of three factors, sums over up to UPS moves
constexpr int WEAK = 255;                                                // in place of a move's number: to be drawn in logs
// In shared memory: by level a lane's random numbers [levels][32] {a race's, 2^-56 as large, and the moves', for its two children}; V [W][64]; the shares [W][8][32][2], of a lane's nodes; all moves' masses, logs [live + 1][64]
// (the last ones 0: of a level without a variable); of a level's columns {what to multiply their sums by, bits, and the z they have then} [2][UPS], the z of their V [2][UPS]; by level and column its moves {how many << 24 | the
// first one's masses, four next columns} [levels][UPS]; by level its columns | its nodes << 8, whether some sums of it were made in logs [levels + 1]; what the kernel is told: the levels, the live moves, `many`; V by level, where there is room [wide][64]; the moves drawn [wide][64]
struct Up { float4* R; float* K; float* V; float* H8; float* M; int2* Z; int* Z0; int2* J; int* H; int* F; Level* L; int* T; int* N; unsigned char* G; };
__host__ __device__ __forceinline__ int up_words(const Shape& s, int NL, bool draws, int live, int wide, bool inside) {
    return (draws ? 128 * NL + (inside ? 64 * wide : 0) : 0) + 576 * s.W + 64 * (live + 1) + 6 * UPS + 2 * NL * UPS + 2 * NL + 1 + LEVEL * NL + s.nv * s.row() + s.nv + 2 + NL + (draws ? 16 * wide : 0);
}
__device__ __forceinline__ Up up(float* raw, const Shape& s, int NL, bool draws, int live, int kept) {
    Up u;
    u.R = reinterpret_cast<float4*>(raw); u.K = raw + (draws ? 128 * NL : 0); u.V = u.K + (draws ? 64 * kept : 0); u.H8 = u.V + 64 * s.W; u.M = u.H8 + 512 * s.W; u.Z = reinterpret_cast<int2*>(u.M + 64 * (live + 1)); u.Z0 = reinterpret_cast<int*>(u.Z + 2 * UPS);
    u.J = reinterpret_cast<int2*>(u.Z0 + 2 * UPS); u.H = reinterpret_cast<int*>(u.J + NL * UPS); u.F = u.H + NL; u.L = reinterpret_cast<Level*>(u.F + NL + 1); u.T = reinterpret_cast<int*>(u.L + NL); u.N = u.T + s.nv * s.row();
    u.G = reinterpret_cast<unsigned char*>(u.N + s.nv + 2 + NL);
    return u;
}
// shared loads in the order that they are written in, one behind the other: left to itself the compiler waits for each in turn, to save registers
__device__ __forceinline__ float4 in_order(const float4* p) {
    float4 x; asm volatile("ld.volatile.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(x.x), "=f"(x.y), "=f"(x.z), "=f"(x.w) : "r"((unsigned)__cvta_generic_to_shared(p)) : "memory"); return x;
}

// a key that the compiler knows nothing of: what it works out from it ahead of a loop, for all who pass, stays where it is used (by few)
__device__ __forceinline__ unsigned long long rarely(unsigned long long key) { asm volatile("" : "+l"(key)); return key; }

// a sample's, by NM threads
template <bool DRAWS> __device__ __forceinline__ void up_sample(const UpArgs& P, const long b, float* const raw) {
    const ChainArgs& A = P.c;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, team = w >> 3, g = w & 7, W = A.s.W, NL = A.NL, nv = A.s.nv, hi = A.hi, lo = A.lo, rowed = A.s.row();
    const long mine0 = A.sF ? b * NL : 0;
    const Up s = up(raw, A.s, NL, DRAWS, P.live, P.inside ? P.wide : 0);
    // the weights of a level, of the thread's two nodes by its warp's eight children
    struct Weights { float4 a0, b0, a1, b1; };
    const float4* const first_weights = reinterpret_cast<const float4*>(A.U + A.weights(b, 0)) + 64 * g + lane; const long a_level = A.weights(0, 1) / 4;
    auto weights = [&](Weights& e, int l) { if (l >= lo) { const float4* const p = first_weights + l * a_level; e.a0 = __ldg(p); e.b0 = __ldg(p + 32); e.a1 = __ldg(p + 512); e.b1 = __ldg(p + 544); } };
    // what the kernel is told: asked for together, and alone
    const int from_rows = LEVEL * NL, from_many = from_rows + nv * rowed, all = from_many + nv + 2 + NL; const long set = A.own ? b : 0;
    const int* const lv = reinterpret_cast<const int*>(A.lv); const int* const rows = A.rows + set * nv * rowed - from_rows; const int* const many = P.many + set * (nv + 2 + NL) - from_many;
    auto told = [&](int k) { return k < all ? __ldg(k < from_rows ? lv + k : k < from_many ? rows + k : many + k) : 0; };
    const int t0 = told(tid), t1 = told(tid + NM);
    {
        int* const to = reinterpret_cast<int*>(s.L);
        if (tid < all) to[tid] = t0;
        if (tid + NM < all) to[tid + NM] = t1;
        for (int k = tid + 2 * NM; k < all; k += NM) to[k] = told(k);
    }
    for (int l = tid; l <= NL; l += NM) s.F[l] = 0;
    if (tid < 64) s.M[P.live * 64 + tid] = 0.f;
    __syncthreads();
    // where a variable's live moves are: the first of a column's, W + 1 further a move's next column. By level: its first column's place in `kept`, its first move's masses
    auto first_of = [&](int t) { return reinterpret_cast<const u16*>(s.T + t * rowed); };
    auto column_of = [&](int l) { return s.N[nv + 2 + l] & 0xffff; };
    auto move_of = [&](int l) { return (int)((unsigned)s.N[nv + 2 + l] >> 16); };
    // All masses, a warp a level, two moves at a time. Side by side: those of the first two levels, before any weights (the others behind them); the moves by level and column; what stands under the last level, 1, as shares
    auto masses = [&](int l) {
        if (s.L[l].var < 0) return;
        const float* const from = reinterpret_cast<const float*>(A.move(b, s.L[l].move)) + 4 * (lane & 15); float* const to = s.M + move_of(l) * 64 + 4 * (lane & 15);
#pragma unroll 1
        for (int k = lane >> 4, n = first_of(s.L[l].var)[W]; k < n; k += 2) send16(to + 64 * k, from + 64 * k);
    };
    const bool anew = hi + 1 == NL;
    if (w < 2) { if (hi - w >= lo) { masses(hi - w); all_sent(); } }
    else if (team) {
#pragma unroll 1
        for (int k = tid - 256; k < NL * UPS; k += 256) {
            const int l = k / UPS, q = k % UPS, t = s.L[l].var, n = s.N[s.L[l].at]; int2 j = make_int2(0, 0);
            if (q < n) {
                const u16* const first = first_of(max(t, 0)); const u16* const move = first + W + 1; const int k0 = first[q], k1 = first[q + 1]; unsigned to = 0u;
#pragma unroll
                for (int u = 0; u < 4; u++) to |= k0 + u < k1 ? (move[k0 + u] & 255u) << 8 * u : 0u;
                j = t < 0 ? make_int2(1 << 24 | P.live, q) : make_int2((k1 - k0) << 24 | (move_of(l) + k0), (int)to);
            }
            s.J[k] = j;
            if (q == 0) s.H[l] = n | s.L[l].up << 8;
        }
    } else if (anew) {
        const int n = s.N[s.L[hi].at + (s.L[hi].var >= 0)];
#pragma unroll 1
        for (int k = tid - 64; k < 512 * n; k += 192) s.H8[k] = 0x1p53f;
        if (tid - 64 < n) s.Z[((hi + 1) & 1) * UPS + tid - 64] = make_int2(127 << 23, 0);
    }
    Weights e; weights(e, hi - team);
    for (int l = hi - w - (w < 2 ? WARPS : 0); l >= lo; l -= WARPS) masses(l);                                                         // (they are there once the first weights have been used)
    __syncthreads();
    // the next column of a column's move k
    auto next_of = [&](int l, const int2& x, int k) { return k < 4 ? x.y >> 8 * k & 255 : first_of(s.L[l].var)[W + 1 + (x.x & 0xffffff) - move_of(l) + k] & 255; };
    auto stands = [&](int l) { return [&, l](int q, int i) { return l + 1 < NL ? fresh(A.below + ((mine0 + l + 1) * W + q) * 64 + i) : 0.f; }; };                                               // log2, under level l (as written by this CTA, or before)
    auto pick = [](float u, float c0, float c1, float c2, float c3) { const float goal = u * c3; return (goal >= c0) + (goal >= c1) + (goal >= c2); };                                       // (less than all of it: one that weighs something)

    // IN LOGS, what column q of level l weighs under the lane's children; with DRAWS the number of the move that is drawn there
    auto in_logs = [&](int l, int q, int2& number) {
        const int2 x = s.J[l * UPS + q]; const int many = x.x >> 24 & 127, at = x.x & 0xffffff; const auto y = stands(l); Acc2 a; a.clear(); number = make_int2(0, 0);
#pragma unroll 1
        for (int k = 0; k < many; k += 4) {
            float2 v[4], c[4], m = two(LOW, LOW), sum = two(0.f, 0.f);
#pragma unroll
            for (int u = 0; u < 4; u++) {
                v[u] = two(NEG, NEG);
                if (k + u < many) { const int to = next_of(l, x, k + u); const float* const t = s.M + (at + k + u) * 64 + lane; v[u] = two(t[0] + y(to, lane), t[32] + y(to, lane + 32)); }
                m = two(fmaxf(m.x, v[u].x), fmaxf(m.y, v[u].y));
            }
#pragma unroll
            for (int u = 0; u < 4; u++) c[u] = sum = two(sum.x + ex2(v[u].x - m.x), sum.y + ex2(v[u].y - m.y));
            a.x.add(Acc{m.x, sum.x}); a.y.add(Acc{m.y, sum.y});
            if constexpr (DRAWS) {
                if (!k) { const float4 r = s.R[32 * l + lane]; number = make_int2(pick(r.z, c[0].x, c[1].x, c[2].x, c[3].x), pick(r.w, c[0].y, c[1].y, c[2].y, c[3].y)); }
                else {                                                   // (one of these, as often as they are of all so far)
                    const uint4 r = philox4(rarely(P.key), (unsigned)b, (unsigned)l << 8 | (unsigned)lane, 0x50000000u | (unsigned)k);
                    if (uniform_of(r.x) * a.x.a < sum.x * ex2(m.x - a.x.m)) number.x = k + pick(uniform_of(r.y), c[0].x, c[1].x, c[2].x, c[3].x);
                    if (uniform_of(r.z) * a.y.a < sum.y * ex2(m.y - a.y.m)) number.y = k + pick(uniform_of(r.w), c[0].y, c[1].y, c[2].y, c[3].y);
                }
            }
        }
        return a;
    };
    float* const kept = P.kept + b * P.wide * 64 + lane;
    auto keep_v = [&](int at, const float2& v) { if (P.inside) { float* const to = s.K + 64 * at + lane; to[0] = v.x; to[32] = v.y; } else { float* const to = kept + 64l * at; to[0] = v.x; to[32] = v.y; } };                       // (of the column `at` of all levels')
    // V of column q of level l: 2^(56 - z) as large
    auto put = [&](int l, int q, const float2& v, int z) { float* const to = s.V + q * 64 + lane; to[0] = v.x; to[32] = v.y; if (!lane) s.Z0[(l & 1) * UPS + q] = z; };
    auto drawn = [&](int l, int q, const int2& number) { unsigned char* const to = s.G + (column_of(l) + q) * 64 + lane; to[0] = (unsigned char)number.x; to[32] = (unsigned char)number.y; };
    auto from_logs = [&](int l) {                                        // a level's, a warp a column
        const int q = w; if (q >= (s.H[l] & 255)) return;
        int2 number; const Acc2 a = in_logs(l, q, number); const float top = wmax(fmaxf(a.x.m, a.y.m)); const int z = top > 0.5f * LOW ? (int)ceilf(top) : 0; const float2 v = two(a.x.a * ex2(a.x.m - (float)z + UP2), a.y.a * ex2(a.y.m - (float)z + UP2));
        put(l, q, v, z); if constexpr (DRAWS) { drawn(l, q, number); }
    };
    // of the V of a warp's column, made by plain numbers: the sums over its first moves, one to four; all of them; which of the later ones is drawn (0: none). many: 0 once its move is drawn
    struct Parts { int many; float2 c[4], v; int2 late; } parts; parts.many = 0;

    // The sums of level l that may have lost something, +inf in `below`, again; and what the level before weighs by them
    auto again = [&](int l) {
        __syncthreads();
        const int n = s.H[l] & 255;
        if (w < n) { int2 none; const float2 v = in_logs(l, w, none).log(); float* const to = s.H8 + w * 64 + lane; to[0] = v.x; to[32] = v.y; }                                            // (in the place of the shares)
        __syncthreads();
        const float* const of = A.W + A.weights(b, l);
        for (int k = tid; k < 64 * n; k += NM) {
            float* const at = A.below + (mine0 + l) * W * 64 + k; if (fresh(at) != __builtin_inff()) continue;
            Acc r; r.clear();
            for (int u = 0; u < 64; u += 8) {
                float v[8];
#pragma unroll
                for (int j = 0; j < 8; j++) v[j] = __ldg(of + (u + j) * 64 + (k & 63)) + s.H8[(k & ~63) + u + j];
#pragma unroll
                for (int j = 0; j < 8; j++) r.add(v[j]);
            }
            *at = r.log();
        }
        __syncthreads();
        if (l > lo) { from_logs(l - 1); parts.many = 0; __syncthreads(); }                                                                   // (and the moves there)
    };

    // ---- a level's steps
    auto sums = [&](int q) {                                             // a column's, of the lane's nodes
        const float2* const part = reinterpret_cast<const float2*>(s.H8 + q * 512) + lane; float2 x[8];
#pragma unroll
        for (int u = 0; u < 8; u++) x[u] = part[32 * u];
        return two(((x[0].x + x[1].x) + (x[2].x + x[3].x)) + ((x[4].x + x[5].x) + (x[6].x + x[7].x)), ((x[0].y + x[1].y) + (x[2].y + x[3].y)) + ((x[4].y + x[5].y) + (x[6].y + x[7].y)));
    };
    // where the moves of a column are, and how many columns the level has: looked up ahead
    struct Ready { int n, many; int2 x; const float* m; } j; j.n = 0;
    auto find = [&](int l, int q) { j.x = s.J[l * UPS + q]; j.many = j.x.x >> 24 & 127; j.m = s.M + (j.x.x & 0xffffff) * 64 + lane; };
    auto prepare = [&](int l) { j.n = l >= lo ? s.H[l] & 255 : 0; j.many = 0; if (g < j.n) find(l, g); };
    auto draw_moves = [&](int l, int q) {
        if (parts.many < 2) return;
        const float4 r = s.R[32 * l + lane]; const auto& c = parts.c; const int x = pick(r.z, c[0].x, c[1].x, c[2].x, c[3].x), y = pick(r.w, c[0].y, c[1].y, c[2].y, c[3].y);
        drawn(l, q, make_int2(!(parts.v.x >= 0x1p-44f) ? WEAK : parts.late.x ? parts.late.x : x, !(parts.v.y >= 0x1p-44f) ? WEAK : parts.late.y ? parts.late.y : y));
    };
    auto columns = [&](int l) {                                          // V of a level, by the shares of the one under it
        const int2* const under = s.Z + ((l + 1) & 1) * UPS;
#pragma unroll 1
        for (int q = g; q < j.n; q += 8) {
            if (q > g) find(l, q);
            const int many = j.many; int z = 0; float2 v; float2 (&c)[4] = parts.c;
            if (many > 4) {
                z = under[j.x.y & 255].y;
#pragma unroll 1
                for (int k = 4; k < many; k++) z = max(z, under[next_of(l, j.x, k)].y);
            }
            // by so many moves at once: 2^(112 - z) as large, z the largest of their scales
            auto some = [&](auto how) {
                constexpr int M = decltype(how)::value; float2 y[M], t[M]; int2 by[M];
#pragma unroll
                for (int k = 0; k < M; k++) { const int to = j.x.y >> 8 * k & 255; by[k] = under[to]; t[k] = two(j.m[64 * k], j.m[64 * k + 32]); y[k] = sums(to); z = k || many > 4 ? max(z, by[k].y) : by[k].y; }
                v = two(0.f, 0.f);
#pragma unroll
                for (int k = 0; k < M; k++) {
                    const float f = __int_as_float(by[k].x), up = (float)(by[k].y - z) + UP2; const float2 a = two(y[k].x * f, y[k].y * f), e = two(ex2(t[k].x + up), ex2(t[k].y + up));
                    v = k ? two(fmaf(a.x, e.x, v.x), fmaf(a.y, e.y, v.y)) : two(a.x * e.x, a.y * e.y); if constexpr (DRAWS) { c[k] = v; }                                             // (fused or not as it says: the same bits with DRAWS)
                }
                if constexpr (DRAWS && M > 1) {
#pragma unroll
                    for (int k = M; k < 4; k++) c[k] = v;
                }
            };
            if (many == 1) some(std::integral_constant<int, 1>()); else if (many == 2) some(std::integral_constant<int, 2>()); else if (many == 3) some(std::integral_constant<int, 3>()); else some(std::integral_constant<int, 4>());
            if constexpr (DRAWS) { parts.late = make_int2(0, 0); }
            if (many > 4) {
#pragma unroll 1
                for (int k = 4; k < many; k++) {
                    const int to = next_of(l, j.x, k); const int2 by = under[to]; const float2 y = sums(to); const float f = __int_as_float(by.x), up = (float)(by.y - z) + UP2;
                    const float2 a = two(y.x * f, y.y * f), e = two(ex2(j.m[64 * k] + up), ex2(j.m[64 * k + 32] + up)), x = two(a.x * e.x, a.y * e.y); v = two(fmaf(a.x, e.x, v.x), fmaf(a.y, e.y, v.y));
                    if constexpr (DRAWS) {                               // (it, as often as it is of all so far)
                        const uint4 r = philox4(rarely(P.key), (unsigned)b, (unsigned)l << 8 | (unsigned)lane, 0x50000000u | (unsigned)k); if (uniform_of(r.x) * v.x < x.x) parts.late.x = k; if (uniform_of(r.z) * v.y < x.y) parts.late.y = k;
                    }
                }
            }
            put(l, q, two(v.x * 0x1p-56f, v.y * 0x1p-56f), z);
            if constexpr (DRAWS) { parts.many = many; parts.v = v; if (q + 8 < j.n) draw_moves(l, q); }                                // (of the last of the warp's columns: with its next step)
        }
    };
    auto scale = [&](int l) {                                            // how large a level's V are: what its sums are to be multiplied by, for 2^57 at most
        for (int q = (3 - g) & 7, n = s.H[l] & 255; q < n; q += 8) {
            const float* const v = s.V + q * 64 + lane; const float2 x = two(v[0], v[32]); if constexpr (DRAWS) { keep_v(column_of(l) + q, x); }
            const int z = s.Z0[(l & 1) * UPS + q], top = __reduce_max_sync(FULL, __float_as_int(fmaxf(x.x, x.y))) >> 23, by = min(max(254 - top, 1), 254);
            if (!lane) s.Z[(l & 1) * UPS + q] = make_int2(by << 23, z + 71 - by);
        }
    };
    auto product = [](const float4& x, const float4& y, const float4& a, const float4& b) { return fmaf(a.w, x.w, fmaf(a.z, x.z, fmaf(a.y, x.y, a.x * x.x))) + fmaf(b.w, y.w, fmaf(b.z, y.z, fmaf(b.y, y.y, b.x * y.x))); };
    auto shares = [&](int n) {
        const float4* from = reinterpret_cast<const float4*>(s.V) + 2 * g; float2* to = reinterpret_cast<float2*>(s.H8 + 64 * g) + lane;
#pragma unroll 1
        for (int q = 0; q + 1 < n; q += 2, from += 32, to += 512) {
            const float4 x0 = in_order(from), y0 = in_order(from + 1), x1 = in_order(from + 16), y1 = in_order(from + 17);
            to[0] = two(product(x0, y0, e.a0, e.b0), product(x0, y0, e.a1, e.b1)); to[256] = two(product(x1, y1, e.a0, e.b0), product(x1, y1, e.a1, e.b1));
        }
        if (n & 1) { const float4 x = in_order(from), y = in_order(from + 1); *to = two(product(x, y, e.a0, e.b0), product(x, y, e.a1, e.b1)); }
    };
    float2 own[2];                                                       // the sums of the team's level, of the warp's columns
    auto add_up = [&](int l) {
        const int n = s.H[l] & 255, nodes = s.H[l] >> 8; bool lost = false;
#pragma unroll
        for (int k = 0; k < 2; k++) { const int q = 7 - g + 8 * k; if (q < n) { own[k] = sums(q); lost = lost || (lane < nodes && !(own[k].x >= SAFE)) || (lane + 32 < nodes && !(own[k].y >= SAFE)); } }                       // (none at all, or a NaN)
        if (lost) s.F[l] = 1;
    };
    auto keep = [&](int l) {
        const int n = s.H[l] & 255, nodes = s.H[l] >> 8; const bool all = nodes == 64 && !s.F[l];
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const int q = 7 - g + 8 * k; if (q >= n) continue;
            const float z = (float)(s.Z0[(l & 1) * UPS + q] - 112); float* const to = A.below + ((mine0 + l) * W + q) * 64 + lane; float2 y = two(lg(own[k].x) + z, lg(own[k].y) + z);
            if (!all) y = two(lane >= nodes ? NEG : own[k].x >= SAFE ? y.x : __builtin_inff(), lane + 32 >= nodes ? NEG : own[k].y >= SAFE ? y.y : __builtin_inff());
            to[0] = y.x; to[32] = y.y;
        }
    };
    // the first level; beside it, and the second's first step, the random numbers: by warps that have no column there, mostly
    if (!anew) from_logs(hi);
    else if (!team) { prepare(hi); columns(hi); }
    auto numbers = [&](int l) { const uint4 r = philox4(P.key, (unsigned)b, (unsigned)l << 8 | (unsigned)lane, 0x40000000u); s.R[32 * l + lane] = make_float4(hurry_of(r.x) * 0x1p-56f, hurry_of(r.y) * 0x1p-56f, uniform_of(r.z), uniform_of(r.w)); };
    if constexpr (DRAWS) { if (w >= 4 && hi - w + 4 >= 0) numbers(hi - w + 4); }
    __syncthreads();
    if constexpr (DRAWS) {
        if (team) {
#pragma unroll 1
            for (int l = hi - 12 - g; l >= 0; l -= 8) numbers(l);
        }
    }
    if (team) { scale(hi); prepare(hi - 1); __syncthreads(); columns(hi - 1); __syncthreads(); }
#pragma unroll 1
    for (int l = hi - team;; l -= 2) {                                   // (the team's levels, the other team's between them; lo - 1: to the end of lo)
        const int lost = s.F[l + 1], n = l >= lo ? s.H[l] & 255 : 0;
        if (l >= lo) shares(n);
        if (l >= hi - 1) all_sent();
        if (__builtin_expect(lost, 0)) { again(l + 1); if (l >= lo) shares(n); }
        if (l < lo) break;
        __syncthreads();
        add_up(l); weights(e, l - 2);
        if constexpr (DRAWS) { if (g < n) draw_moves(l, g + (n - 1 - g & ~7)); }
        __syncthreads();
        const int lost1 = s.F[l];
        keep(l); if (l > lo) { scale(l - 1); prepare(l - 2); }
        if (__builtin_expect(lost1, 0)) { again(l); if (l > lo) scale(l - 1); }
        if (l == lo) break;
        __syncthreads();
        columns(l - 2);
        __syncthreads();
    }

    if (!DRAWS && !A.total) return;
    __syncthreads();
    if constexpr (DRAWS) { if (w == 1) { for (int t = lane; t < nv; t += 32) P.out[b * nv + t] = P.mask; } }
    if (w) return;
    int q = s.N[nv + 1], i = 0; const float all_strings = q >= 0 ? fresh(A.below + ((mine0 + lo) * W + q) * 64) : NEG;                         // (lo: the first level)
    if (A.total && !lane) { A.total[b] = all_strings; A.said[b] = all_strings * LN2; }
    if constexpr (DRAWS) {
        if (!(all_strings > NEG)) { for (int t = lane; t < nv; t += 32) P.picked[b * nv + t] = make_int2(-1, 0); return; }                // (a NaN: no string)
        const float* const D = A.D + A.weights(b, 0); const long rows_of = A.weights(0, 1); float* const row = s.V + lane;                        // (the row: in the place of V)
        auto send_row = [&](int l, int i) { if (lane < 16) send16(s.V + 4 * lane, D + l * rows_of + 64 * i + 4 * lane); };
        struct Here { int at, t, lost; float4 r; } h; auto here = [&](int l) { h.at = column_of(l); h.t = s.L[l].var; h.lost = s.F[l]; h.r = s.R[32 * l + lane]; };
        send_row(0, 0); here(0);
#pragma unroll 1
        for (int l = 0;; l++) {
            const Here v = h; const int at = v.at + q; const int2 x = s.J[l * UPS + q]; float v0, v1;
            if (P.inside) { v0 = s.K[64 * at + lane]; v1 = s.K[64 * at + lane + 32]; } else { v0 = fresh(kept + 64l * at); v1 = fresh(kept + 64l * at + 32); }
            if (l + 1 < NL) here(l + 1);
            all_sent(); __syncwarp(); float x0 = fresh(row) * v0, x1 = fresh(row + 32) * v1;
            if (__builtin_expect(v.lost, 0)) {                           // in logs, relative to all of it
                const float total = fresh(A.below + ((mine0 + l) * W + q) * 64 + i) - 50.f; const float* const of = A.W + A.weights(b, l) + 64 * lane + i; int2 none; const float2 y = in_logs(l, q, none).log();
                x0 = ex2(y.x + __ldg(of) - total); x1 = ex2(y.y + __ldg(of + 2048) - total);
            }
            i = __reduce_max_sync(FULL, max((__float_as_uint(x0 * v.r.x) & ~63u) | (unsigned)lane, (__float_as_uint(x1 * v.r.y) & ~63u) | (unsigned)(lane + 32))) & 63u;
            if (l + 1 < NL) { __syncwarp(); send_row(l + 1, i); }        // (asked for before its column is known)
            if (v.t >= 0) {
                const int many = x.x >> 24 & 127, first = x.x & 0xffffff; int k = many > 1 ? s.G[at * 64 + i] : 0;
                if (__builtin_expect(k == WEAK, 0)) {                    // a race in logs, a lane a move
                    const float y = lane < many ? s.M[(first + lane) * 64 + i] + stands(l)(next_of(l, x, lane), i) + lg(hurry_of(philox4(rarely(P.key), (unsigned)b, (unsigned)l << 8 | (unsigned)lane, 0x60000000u).x)) : NEG;
                    k = max(__ffs(__ballot_sync(FULL, y == wmax(y))) - 1, 0);
                }
                if (!lane) P.picked[b * nv + v.t] = make_int2(i | (first - move_of(l) + k) << 8, 0);
                q = next_of(l, x, k);
            }
            if (l + 1 == NL) break;
        }
    }
}

template <bool DRAWS> __global__ void __launch_bounds__(NM) ch_up_kernel(const UpArgs P) { extern __shared__ __align__(16) float raw[]; up_sample<DRAWS>(P, blockIdx.x, raw); }                             // CTA a sample

}  // namespace

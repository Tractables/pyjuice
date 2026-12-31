// Decoding along the prefixes of a PLAIN chain under a constraint (`..queries.prefix`): a circuit of sums one under the other, LEVEL l's
// over the products of variable l's Categorical input with the next level's nodes, as an HMM is, of any number of latents. What stands below a
// level with nothing observed is the same for every sample and every query, and the passes over the layers keep it (`prior_mars`). A sample that
// has a prefix and nothing after it then needs, for its next token,
//
//   ABOVE    a CTA a sample: what stands at a level's nodes, the outsides of the last level's children times their token's probabilities, as
//            logs and as exponentials relative to the largest; and log2 p(prefix, constraint)
//   ADVANCE  a CTA KIDS children x Q samples: the outsides of the level's children, those times its parameters. (Of many latents and samples
//            cuBLAS makes the sums, LOGS their logs)
//   COMBINE  a warp, or up to eight, a (sample, next column): the outsides times what stands below that column, as exponentials relative to
//            their largest
//   SCORE    a CTA TILE tokens of one class x Q samples: every token's probabilities times what its class's column gives, from a copy of the
//            level's by token; or STRAIGHT, from the parameters as they are, a lane a token x Q samples (which of the two, and when a copy is
//            made: `..queries.prefix`). Then EVEN, the rows less the logs of their own sums. (Where these are many, the layers' own scoring
//            kernel, on tensor cores, takes over from COMBINE's vectors: `..queries.prefix`)
//   PICK     a CTA TILE candidates of a sample: the same of them alone, less log2 p(prefix, constraint); after FEW, which makes that from the
//            tokens themselves for a sample that can go on by FEWEST at most. (p's rounding, from other tables, is not theirs: a token that
//            is the only one would be off 1)
//
// and any other question by a SWEEP (`sweep.cuh`), under an automaton of few columns.
//
// Outsides are log2. A child's sum over the latents and a token's are of exponentials 2^100 times as large, relative to their largest, and made
// again in logs where one is too small to be sure of (`logs.cuh`).
#include <torch/extension.h>
#include <pybind11/numpy.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <unordered_map>
#include <array>
#include <cstring>
#include <map>
#include <deque>
#include <optional>
#include "logs.cuh"
#include "automaton.cuh"

// This file is several modules (`..c.get_prefix_module`): a plain chain's; the sweeps under a session's gates, or its weights of the tokens (`evidence.cuh`); any circuit's (`regions.cuh`); a plain chain's sweeps under an automaton of many columns (`wide.cuh`);
// any circuit's under one (`regions_wide.cuh`); and any circuit's under gates
#ifndef PJ_GATED
#define PJ_GATED 0
#endif
#ifndef PJ_CIRCUITS
#define PJ_CIRCUITS 0
#endif
#ifndef PJ_WIDE
#define PJ_WIDE 0
#endif

namespace {

constexpr bool GATED = PJ_GATED;         // whether the sweeps take a session's gates (`sweep.cuh`; `regions.cuh`), so that the others cost nothing more
using u16 = unsigned short;
constexpr int NT = 256, WARPS = NT / 32;
constexpr int KIDS = WARPS;              // children a CTA of ADVANCE makes: a warp one
constexpr int TILE = 32;                 // tokens a CTA of SCORE scores
constexpr int FEWEST = 32;               // tokens a CTA of FEW does
constexpr int ROW = 8192;                // a row's numbers a CTA of EVEN makes
constexpr int EIGHT = 8;                 // samples a CTA of ADVANCE or SCORE takes at most
constexpr int AHEAD = 8;                 // fours of a matrix's row, or of so many tokens' (TOKENS), that a lane of theirs asks for at once: with large vectors few warps fit an SM, that wait for these
constexpr int TOKENS = 4;                // tokens a warp of SCORE scores at once
constexpr int ROOM = 1 << 14;            // floats of shared memory for their vectors: the most latents

// log2 of a parameter: any number from 0 on
__device__ __forceinline__ float logp(float q) { const bool tiny = q < 0x1p-126f; const float l = lg(tiny ? q * 0x1p24f : q) - (tiny ? 24.f : 0.f); return q == 0.f ? NEG : l; }
// what a term of log2 x adds to a sum relative to 2^m
__device__ __forceinline__ float amount(float x, float m) { return ex2(x - m + UP1); }
// the sums over the lanes of a warp of eight numbers: number lane / 4's, to that lane
__device__ __forceinline__ float eight_sums(float (&a)[8], int lane) {
    auto fold = [&](int n, int o) {                                      // the lanes with bit o take the upper n numbers, the others the lower ones
        const bool up = lane & o;
#pragma unroll
        for (int q = 0; q < 8; q++) if (q < n) { const float give = up ? a[q] : a[q + n], keep = up ? a[q + n] : a[q]; a[q] = keep + shx(give, o); }
    };
    fold(4, 16); fold(2, 8); fold(1, 4);
    a[0] += shx(a[0], 2); a[0] += shx(a[0], 1);
    return a[0];
}
__device__ __forceinline__ float dot4(float4 a, float4 b, float c) { return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, c)))); }

// The level's nodes i < M of samples [B]. before: the outsides of the last level's children [B][M], pid: where the distribution of each begins among
// `probs`; the token after them. below: what is below the level's nodes [M][width], natural logs (none: nothing is), at a sample's column (-1: none)
struct AboveArgs {
    const float* before; const float* probs; const long long* pid; const int* tokens; const float* below; const int* column;
    float* logs; float* vec; float* top; float* total; float* ln;        // [B][M], [B][M], [B]; [B] or none; the same in natural logs, or none
    int M, width, across; float unit;                                    // how far on the next latent's lies in `below`, the next column's; what makes them log2
};
__global__ void __launch_bounds__(NT) pf_above_kernel(const AboveArgs A) {                                      // CTA (sample)
    extern __shared__ __align__(16) float raw[];                         // the logs [M], the warps' [WARPS]
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, M = A.M;
    const long b = blockIdx.x;
    float* const sW = raw + M;
    const int x = __ldg(A.tokens + b), c = A.total ? __ldg(A.column + b) : -1;
    float m = LOW;
    Acc whole; whole.clear();
    for (int i0 = tid; i0 < M; i0 += 4 * NT) {
        float a[4], f[4], p[4]; long long at[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int i = i0 + u * NT; const bool on = i < M;
            a[u] = on ? __ldg(A.before + b * M + i) : NEG; at[u] = on ? __ldg(A.pid + i) : 0; f[u] = on && c >= 0 && A.below ? __ldg(A.below + (long)i * A.width + (long)c * A.across) : 0.f;
        }
#pragma unroll
        for (int u = 0; u < 4; u++) p[u] = i0 + u * NT < M ? __ldg(A.probs + at[u] + x) : 0.f;
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const float e = a[u] + logp(p[u]);
            if (i0 + u * NT < M) { raw[i0 + u * NT] = e; A.logs[b * M + i0 + u * NT] = e; }
            m = fmaxf(m, e); whole.add(e + f[u] * A.unit);
        }
    }
    m = wmax(m);
    if (lane == 0) sW[w] = m;
    __syncthreads();
    m = LOW;
#pragma unroll
    for (int k = 0; k < WARPS; k++) m = fmaxf(m, sW[k]);
    for (int i = tid; i < M; i += NT) A.vec[b * M + i] = amount(raw[i], m);
    if (tid == 0) A.top[b] = m;
    if (!A.total) return;
    const float r = c < 0 ? NEG : lanes_log(whole);
    __syncthreads();
    if (lane == 0) sW[w] = r;
    __syncthreads();
    if (w == 0) { Acc a; a.clear(); a.add(lane < WARPS ? sW[lane] : NEG); const float y = lanes_log(a); if (lane == 0) { A.total[b] = y; if (A.ln) A.ln[b] = y * LN2; } }
}

// The level's sum: first [node blocks][child blocks], where one's parameters begin (-1: no edge); a block's nodes 2^lb, children 2^lc, four at least
struct AdvanceArgs {
    const float* theta; const int* first; const float* logs; const float* vec; const float* top; const float* sums; float* after;                  // after [B][N]; sums: LOGS'
    int blocks, lb, lc, M, N, B, Q;
};
// log2 of child j's sum over the latents under sample b, from its terms' logs (a warp)
__device__ float in_logs(const AdvanceArgs& A, long b, int j, int lane) {
    const int cb = j >> A.lc, cj = (j & ((1 << A.lc) - 1)) << A.lb, bs = (1 << A.lb) - 1;
    Acc r; r.clear();
    for (int i0 = 4 * lane; i0 < A.M; i0 += 512) {
        float4 e[4], t[4]; int f[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int i = i0 + 128 * u; const bool on = i < A.M;
            f[u] = on ? __ldg(A.first + (long)(i >> A.lb) * A.blocks + cb) : -1; e[u] = on ? __ldg(reinterpret_cast<const float4*>(A.logs + b * A.M + i)) : all4(NEG);
        }
#pragma unroll
        for (int u = 0; u < 4; u++) t[u] = f[u] < 0 ? all4(0.f) : __ldg(reinterpret_cast<const float4*>(A.theta + f[u] + cj + ((i0 + 128 * u) & bs)));
#pragma unroll 1
        for (int u = 0; u < 4; u++) if (f[u] >= 0) { r.add(e[u].x + logp(t[u].x)); r.add(e[u].y + logp(t[u].y)); r.add(e[u].z + logp(t[u].z)); r.add(e[u].w + logp(t[u].w)); }
    }
    return lanes_log(r);
}
__host__ __device__ __forceinline__ int advance_words(int Q, int M, int lb) { return Q * M + 2 * (M >> lb); }
__global__ void __launch_bounds__(NT) pf_advance_kernel(const AdvanceArgs A) {                                  // CTA (Q samples, KIDS children): those of the same parameters together
    extern __shared__ __align__(16) float raw[];                         // the samples' vectors [Q][M], where the blocks of the CTA's children begin [2][node blocks]
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, M = A.M, j0 = KIDS * blockIdx.y, j = j0 + w, nb = M >> A.lb, bs = (1 << A.lb) - 1;
    const long q0 = (long)A.Q * blockIdx.x; const int nq = min((long)A.Q, A.B - q0);
    int* const sF = reinterpret_cast<int*>(raw + A.Q * M);
    float m[8];
#pragma unroll
    for (int q = 0; q < 8; q++) m[q] = q < nq ? __ldg(A.top + q0 + q) : LOW;
    for (int k = tid; k < 2 * nb; k += NT) { const int cb = (j0 >> A.lc) + (k >= nb); sF[k] = cb < A.blocks ? __ldg(A.first + (long)(k >= nb ? k - nb : k) * A.blocks + cb) : -1; }
    for (int k = tid; k < nq * (M / 4); k += 4 * NT) {
        float4 x[4];
#pragma unroll
        for (int u = 0; u < 4; u++) x[u] = k + u * NT < nq * (M / 4) ? __ldg(reinterpret_cast<const float4*>(A.vec + q0 * M) + k + u * NT) : all4(0.f);
#pragma unroll
        for (int u = 0; u < 4; u++) if (k + u * NT < nq * (M / 4)) reinterpret_cast<float4*>(raw)[k + u * NT] = x[u];
    }
    __syncthreads();
    if (j >= A.N) return;
    const int* const sB = sF + ((j >> A.lc) - (j0 >> A.lc)) * nb; const int cj = (j & ((1 << A.lc) - 1)) << A.lb;
    float a[8];
#pragma unroll
    for (int q = 0; q < 8; q++) a[q] = 0.f;
    for (int i0 = 4 * lane; i0 < M; i0 += 128 * AHEAD) {
        float4 t[AHEAD];
#pragma unroll
        for (int u = 0; u < AHEAD; u++) { const int i = i0 + 128 * u, f = i < M ? sB[i >> A.lb] : -1; t[u] = f < 0 ? all4(0.f) : __ldg(reinterpret_cast<const float4*>(A.theta + f + cj + (i & bs))); }
#pragma unroll
        for (int q = 0; q < 8; q++) {
            if (q >= nq) break;
#pragma unroll
            for (int u = 0; u < AHEAD; u++) if (i0 + 128 * u < M) a[q] = dot4(t[u], *reinterpret_cast<const float4*>(raw + q * M + i0 + 128 * u), a[q]);
        }
    }
    const float x = eight_sums(a, lane);                                 // (sample lane / 4's)
    float m0 = LOW;
#pragma unroll
    for (int q = 0; q < 8; q++) if (q == lane >> 2) m0 = m[q];
    const bool low = x < SURE1 && m0 > LOW;
    if (lane >> 2 < nq && !(lane & 3) && !low) A.after[(q0 + (lane >> 2)) * A.N + j] = x == 0.f ? NEG : lg(x) - UP1 + m0;
    for (unsigned on = __ballot_sync(FULL, low && !(lane & 3)); __builtin_expect(on != 0, 0); on &= on - 1) {                          // (too small to be sure of, or no term: in logs)
        const long b = q0 + ((__ffs(on) - 1) >> 2);
        const float y = in_logs(A, b, j, lane);
        if (lane == 0) A.after[b * A.N + j] = y;
    }
}
// the logs of the same sums, made by cuBLAS [B][N]
__global__ void __launch_bounds__(NT) pf_logs_kernel(const AdvanceArgs A) {                                     // CTA (NT children, sample)
    const int lane = threadIdx.x & 31, j = NT * blockIdx.x + threadIdx.x;
    const long b = blockIdx.y;
    const float m = __ldg(A.top + b), x = j < A.N ? __ldg(A.sums + b * A.N + j) : 1.f;
    float y = x == 0.f ? NEG : lg(x) - UP1 + m;
    for (unsigned on = __ballot_sync(FULL, x < SURE1 && m > LOW); __builtin_expect(on != 0, 0); on &= on - 1) {
        const int l = __ffs(on) - 1;
        const float z = in_logs(A, b, j - lane + l, lane);
        if (lane == l) y = z;
    }
    if (j < A.N) A.after[b * A.N + j] = y;
}
// the root's children [B][N]: its one node's parameters
struct RootArgs { const float* theta; const int* first; float* after; int lc, N, B; };
__global__ void __launch_bounds__(NT) pf_root_kernel(const RootArgs A) {                                       // CTA (sample)
    for (int j = threadIdx.x; j < A.N; j += NT) { const int f = __ldg(A.first + (j >> A.lc)); A.after[(long)blockIdx.x * A.N + j] = f < 0 ? NEG : logp(__ldg(A.theta + f + (j & ((1 << A.lc) - 1)))); }
}

// entry e: a sample and a column after its next token [entries][2]; per: the warps an entry takes, 1, 2, 4 or 8
struct CombineArgs { const float* after; const float* below; const int* entry; float* vec; float* logs; float* top; int N, width, entries, per, across; float unit; };                                    // vec, logs [entries][N], top [entries]
__global__ void __launch_bounds__(NT) pf_combine_kernel(const CombineArgs A) {                                  // CTA (WARPS / per entries)
    extern __shared__ __align__(16) float raw[];                         // the entries' logs [WARPS / per][N], the warps' largest [WARPS]
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, N = A.N, per = A.per, mine = w / per, k1 = 32 * (w - mine * per) + lane, step = 32 * per;
    const long e = (long)(WARPS / per) * blockIdx.x + mine;
    const bool on = e < A.entries;
    float* const sL = raw + mine * N; float* const sW = raw + (WARPS / per) * N;
    const int2 at = on ? __ldg(reinterpret_cast<const int2*>(A.entry) + e) : make_int2(0, 0);
    float m = LOW;
    for (int k0 = k1; k0 < (on ? N : 0); k0 += 8 * step) {
        float a[8], f[8];
#pragma unroll
        for (int u = 0; u < 8; u++) { const int k = k0 + u * step; a[u] = k < N ? __ldg(A.after + (long)at.x * N + k) : NEG; f[u] = k < N && A.below ? __ldg(A.below + (long)k * A.width + (long)at.y * A.across) : 0.f; }
#pragma unroll
        for (int u = 0; u < 8; u++) { const int k = k0 + u * step; const float v = a[u] + f[u] * A.unit; m = fmaxf(m, v); if (k < N) { sL[k] = v; A.logs[e * N + k] = v; } }
    }
    m = wmax(m);
    if (lane == 0) sW[w] = m;
    __syncthreads();
    if (!on) return;
    m = LOW;
    for (int k = 0; k < per; k++) m = fmaxf(m, sW[mine * per + k]);
    for (int k = k1; k < N; k += step) A.vec[e * N + k] = amount(sL[k], m);
    if (k1 == 0) A.top[e] = m;
}

// log2 of the sum over k < n of 2^x[by k] c[M k], in logs
__device__ __noinline__ float exact_sum(const float* x, int by, const float* c, int M, int n) {
    Acc e; e.clear();
    for (int k = 0; k < n; k += 8) {
        float a[8], t[8];
#pragma unroll
        for (int u = 0; u < 8; u++) { a[u] = k + u < n ? x[(long)(k + u) * by] : NEG; t[u] = k + u < n ? __ldg(c + (long)(k + u) * M) : 0.f; }
#pragma unroll
        for (int u = 0; u < 8; u++) e.add(a[u] + logp(t[u]));
    }
    return e.log();
}
// four of a table, bf16 or fp32
__device__ __forceinline__ float4 four_of(const u16* p) { const uint2 x = __ldg(reinterpret_cast<const uint2*>(p)); return make_float4(__uint_as_float(x.x << 16), __uint_as_float(x.x & 0xffff0000u), __uint_as_float(x.y << 16), __uint_as_float(x.y & 0xffff0000u)); }
__device__ __forceinline__ float4 four_of(const float* p) { return __ldg(reinterpret_cast<const float4*>(p)); }

// four latents' numbers of token v, from k on: of a table [V][N], or, `apart` > 0, of the parameters [N][V], a latent's `apart` floats from the next one's
template <class T> __device__ __forceinline__ float4 four_at(const T* table, long apart, int N, long v, int k) {
    if constexpr (std::is_same_v<T, float>) if (apart) { const float* const p = table + k * apart + v; return make_float4(__ldg(p), __ldg(p + apart), __ldg(p + 2 * apart), __ldg(p + 3 * apart)); }
    return four_of(table + v * N + k);
}

// Some rows, EIGHT at most, whose tokens are scored with the same numbers (`four_at`'s): from the `first` on; their entries' vectors [..][N], the logs, the largest of each
struct RowsOf { const void* table; long long apart; const float* vec; const float* logs; const float* top; int first, count, N, pad[3]; };
static_assert(sizeof(RowsOf) == 64);
__device__ __forceinline__ RowsOf told_rows(const RowsOf* of) {
    const int4* const h = reinterpret_cast<const int4*>(of); const int4 a = __ldg(h), b = __ldg(h + 1), c = __ldg(h + 2), d = __ldg(h + 3);
    auto pointer = [](int lo, int hi) { return (unsigned long long)(unsigned)lo | (unsigned long long)(unsigned)hi << 32; };
    return RowsOf{reinterpret_cast<const void*>(pointer(a.x, a.y)), (long long)pointer(a.z, a.w), reinterpret_cast<const float*>(pointer(b.x, b.y)), reinterpret_cast<const float*>(pointer(b.z, b.w)), reinterpret_cast<const float*>(pointer(c.x, c.y)), c.z, c.w, d.x, {}};
}
// of: what a CTA's rows are (PICK, FEW: one a row); tokens: in tiles of one class (their classes: tile_class), or the candidates [samples][step] of a query. map
// [states][classes]: the class's place among a state's next columns (-1: none); row [rows][2]: a row's state, its first entry among those of `RowsOf`. part
// [rows][tiles]: the sums of a tile's tokens; few [rows][FEWEST]: all the tokens that can come (-1: no more; the first -2: too many)
template <class T> struct ScoreArgs {
    const RowsOf* of; RowsOf one; const int* tokens; const long long* wide; const int* tile_class; const int* token_class; const short* map; const int* row;
    const float* total; float* out; float* part; const int* few; const int* place; const long long* from;    // place [rows]: which one of `out` a row is (none: in order); from: where its candidates begin (none: `step` apart)
    long step, stride; int V, C, KC, tiles, at_once, most, bare;         // one: all rows, where they are scored with the same numbers, `at_once` a CTA of SCORE; most: floats of its vectors; bare: whether the tokens weigh something
                                                                         // besides, by which a row's sum is 1 (`evidence.cuh`): not yet
    __device__ __forceinline__ long to(long b) const { return place ? __ldg(place + b) : b; }
};
// log2 of token v's numbers times entry e's vector, in logs
template <class T> __device__ float exact(const T* table, long apart, const float* logs, long v, long e, int N, int lane) {
    Acc r; r.clear();
    for (int k = 4 * lane; k < N; k += 128) {
        const float4 p = four_at(table, apart, N, v, k), l = __ldg(reinterpret_cast<const float4*>(logs + e * N + k));
        r.add(l.x + logp(p.x)); r.add(l.y + logp(p.y)); r.add(l.z + logp(p.z)); r.add(l.w + logp(p.w));
    }
    return lanes_log(r);
}
// MANY: of several numbers (else what they are is the launch's: read by every CTA, and kept in registers, it cost 23 us of 268 at 1,024 latents and 151,936 tokens). Three CTAs an SM: of many latents they wait for memory
template <class T, bool MANY> __global__ void __launch_bounds__(NT, 3) pf_score_kernel(const ScoreArgs<T> A) {   // CTA (`of`, tile): rows of the same tokens together
    extern __shared__ __align__(16) float raw[];                         // the samples' vectors [rows][N], the warps' sums [WARPS][EIGHT]
    const RowsOf O = [&] { if constexpr (MANY) return told_rows(A.of + blockIdx.x); else return A.one; }(); const T* const table = static_cast<const T*>(O.table);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, N = O.N, me = lane >> 2;
    float* const sS = raw + A.most;
    const int before = MANY ? 0 : A.at_once * blockIdx.x, nq = MANY ? O.count : min(A.at_once, O.count - before), c = __ldg(A.tile_class + blockIdx.y); const long q0 = O.first + before;
    const int4 mine = __ldg(reinterpret_cast<const int4*>(A.tokens) + (long)blockIdx.y * (TILE / 4) + w); const int v[4] = {mine.x, mine.y, mine.z, mine.w};               // (padding: -1, the last ones)
    // a lane's own sample's: its total, the entry its class leads to, the largest there
    const int2 r0 = me < nq ? __ldg(reinterpret_cast<const int2*>(A.row) + q0 + me) : make_int2(0, 0);
    const float total = me < nq ? __ldg(A.total + q0 + me) : NEG;
    const long to = me < nq ? A.to(q0 + me) : 0;
    const int d0 = me < nq ? __ldg(A.map + (long)r0.x * A.C + c) : -1;
    const int entry = d0 < 0 ? -1 : r0.y + d0;
    if (!__ballot_sync(FULL, entry >= 0)) {                              // (the class can come nowhere)
#pragma unroll
        for (int j = 0; j < 4; j++) if (v[j] >= 0 && me < nq && !(lane & 3)) A.out[to * A.V + v[j]] = NEG;
        if (tid < nq) A.part[(q0 + tid) * A.tiles + blockIdx.y] = 0.f;
        return;
    }
    const float m = entry < 0 ? NEG : __ldg(O.top + entry);
    for (int k0 = 32 * w; k0 < nq * (N / 4); k0 += NT) {                 // (a warp's lanes together: they ask each other)
        const int k = min(k0 + lane, nq * (N / 4) - 1), q = k / (N / 4), e = __shfl_sync(FULL, entry, 4 * q);
        const float4 x = e < 0 ? all4(0.f) : __ldg(reinterpret_cast<const float4*>(O.vec + (long)e * N) + k - q * (N / 4));
        if (k == k0 + lane) reinterpret_cast<float4*>(raw)[k] = x;
    }
    __syncthreads();
    constexpr int U = AHEAD / TOKENS; static_assert(TOKENS == 4 && TILE == 4 * WARPS);
    float a[TOKENS][8];
#pragma unroll
    for (int j = 0; j < TOKENS; j++)
#pragma unroll
        for (int q = 0; q < 8; q++) a[j][q] = 0.f;
    for (int k0 = 4 * lane; k0 < N; k0 += 128 * U) {
        float4 t[TOKENS][U];
#pragma unroll
        for (int j = 0; j < TOKENS; j++)
#pragma unroll
            for (int u = 0; u < U; u++) t[j][u] = v[j] >= 0 && k0 + 128 * u < N ? four_of(table + (long)v[j] * N + k0 + 128 * u) : all4(0.f);
#pragma unroll
        for (int q = 0; q < 8; q++) {
            if (q >= nq) break;
#pragma unroll
            for (int u = 0; u < U; u++) if (k0 + 128 * u < N) {
                const float4 x = *reinterpret_cast<const float4*>(raw + q * N + k0 + 128 * u);
#pragma unroll
                for (int j = 0; j < TOKENS; j++) a[j][q] = dot4(t[j][u], x, a[j][q]);
            }
        }
    }
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < TOKENS; j++) {
        if (v[j] < 0) break;
        const float x = eight_sums(a[j], lane);
        float y = x == 0.f ? NEG : lg(x) - UP1 + m;
        for (unsigned on = __ballot_sync(FULL, x < SURE1 && m > LOW && !(lane & 3)); __builtin_expect(on != 0, 0); on &= on - 1) {      // (too small to be sure of)
            const int q = __ffs(on) - 1;
            const float z = exact(table, 0, O.logs, v[j], __shfl_sync(FULL, entry, q), N, lane);
            if (lane == q) y = z;
        }
        const float d = y == NEG || total == NEG ? NEG : y - total;
        if (me < nq && !(lane & 3)) A.out[to * A.V + v[j]] = d * LN2;
        sum += ex2(d);
    }
    if (!(lane & 3)) sS[EIGHT * w + me] = sum;
    __syncthreads();
    if (tid < nq) {
        float all = 0.f;
#pragma unroll
        for (int k = 0; k < WARPS; k++) all += sS[EIGHT * k + tid];
        A.part[(q0 + tid) * A.tiles + blockIdx.y] = all;
    }
}
// ... straight from the parameters, the tokens as they come, NT a tile. Their numbers lie side by side for the lanes of a warp; the vectors are read as they are needed, by lanes of the same class the same
template <int Q> __global__ void __launch_bounds__(NT) pf_straight_kernel(const ScoreArgs<float> A) {            // CTA (`of`, tile)
    extern __shared__ float sS[];                                        // the warps' sums [WARPS][Q]
    const RowsOf O = told_rows(A.of + blockIdx.x); const float* const table = static_cast<const float*>(O.table);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, N = O.N, nq = O.count; const long v = (long)NT * blockIdx.y + tid, q0 = O.first;
    const int c = v < A.V ? __ldg(A.token_class + v) : -1;
    int entry[Q]; float a[Q]; bool any = false;
#pragma unroll
    for (int q = 0; q < Q; q++) {
        const int2 r = q < nq ? __ldg(reinterpret_cast<const int2*>(A.row) + q0 + q) : make_int2(0, 0);
        const int d = q < nq && c >= 0 ? __ldg(A.map + (long)r.x * A.C + c) : -1;
        entry[q] = d < 0 ? -1 : r.y + d; any |= d >= 0; a[q] = 0.f;
    }
    constexpr int U = 8;
    if (any) for (int k = 0; k < N; k += U) {
        float t[U];
#pragma unroll
        for (int u = 0; u < U; u++) t[u] = k + u < N ? __ldg(table + (k + u) * O.apart + v) : 0.f;
#pragma unroll
        for (int q = 0; q < Q; q++) if (entry[q] >= 0) {
            const float4* const x = reinterpret_cast<const float4*>(O.vec + (long)entry[q] * N + k);
#pragma unroll
            for (int u = 0; u < U; u += 4) if (k + u < N) a[q] = dot4(make_float4(t[u], t[u + 1], t[u + 2], t[u + 3]), __ldg(x + u / 4), a[q]);
        }
    }
#pragma unroll
    for (int q = 0; q < Q; q++) {
        float sum = 0.f;
        if (q < nq && v < A.V) {
            const float total = __ldg(A.total + q0 + q), m = entry[q] < 0 ? NEG : __ldg(O.top + entry[q]);
            float y = a[q] == 0.f ? NEG : lg(a[q]) - UP1 + m;
            if (__builtin_expect(a[q] < SURE1 && m > LOW, 0)) y = exact_sum(O.logs + (long)entry[q] * N, 1, table + v, (int)O.apart, N);                        // (too small to be sure of)
            const float d = y == NEG || total == NEG ? NEG : y - total;
            A.out[A.to(q0 + q) * A.V + v] = d * LN2;
            sum = ex2(d);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += shx(sum, o);
        if (lane == 0) sS[w * Q + q] = sum;
    }
    __syncthreads();
    if (tid < nq) {
        float all = 0.f;
#pragma unroll
        for (int k = 0; k < WARPS; k++) all += sS[k * Q + tid];
        A.part[(q0 + tid) * A.tiles + blockIdx.y] = all;
    }
}
// The rows' logs, less the log of a row's sum
struct EvenArgs { const float* part; float* out; const int* place; int V, tiles; };
__global__ void __launch_bounds__(NT) pf_even_kernel(const EvenArgs A) {                                       // CTA (ROW tokens, sample)
    extern __shared__ float sW[];                                        // [WARPS]
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, k0 = ROW * blockIdx.x, n = min(ROW, A.V - k0);
    const float* const part = A.part + (long)blockIdx.y * A.tiles; float* const out = A.out + (long)(A.place ? __ldg(A.place + blockIdx.y) : (int)blockIdx.y) * A.V + k0;
    float s = 0.f;
    for (int k = tid; k < A.tiles; k += 4 * NT) {
        float x[4];
#pragma unroll
        for (int u = 0; u < 4; u++) x[u] = k + u * NT < A.tiles ? __ldg(part + k + u * NT) : 0.f;
        s += (x[0] + x[1]) + (x[2] + x[3]);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) s += shx(s, o);
    if (lane == 0) sW[w] = s;
    __syncthreads();
    s = 0.f;
#pragma unroll
    for (int k = 0; k < WARPS; k++) s += sW[k];
    if (s == 0.f) return;                                                // (nothing can come)
    const float less = logf(s);
    for (int k = tid; k < n; k += 8 * NT) {
        float x[8];
#pragma unroll
        for (int u = 0; u < 8; u++) x[u] = k + u * NT < n ? out[k + u * NT] - less : 0.f;
#pragma unroll
        for (int u = 0; u < 8; u++) if (k + u * NT < n) out[k + u * NT] = x[u] > 0.f ? 0.f : x[u];
    }
}
// log2 of token v's numbers times entry e's vector, m its largest (a warp)
template <class T> __device__ __forceinline__ float score_of(const RowsOf& O, long v, long e, float m, int lane) {
    const int N = O.N; const T* const table = static_cast<const T*>(O.table);
    const float4* const x = reinterpret_cast<const float4*>(O.vec + e * N);
    float a = 0.f;
    for (int i0 = lane; i0 < N / 4; i0 += 128) {
        float4 t[4], z[4];
#pragma unroll
        for (int u = 0; u < 4; u++) { const bool on = i0 + 32 * u < N / 4; t[u] = on ? four_at(table, O.apart, N, v, 4 * (i0 + 32 * u)) : all4(0.f); z[u] = on ? __ldg(x + i0 + 32 * u) : all4(0.f); }
#pragma unroll
        for (int u = 0; u < 4; u++) a = dot4(t[u], z[u], a);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) a += shx(a, o);
    float y = a == 0.f ? NEG : lg(a) - UP1 + m;
    if (__builtin_expect(a < SURE1 && m > LOW, 0)) y = exact(table, O.apart, O.logs, v, e, N, lane);                                // (too small to be sure of)
    return y;
}
// out: log2 p(prefix, constraint) of every sample, of those with few tokens to come the sum over these
template <class T> __global__ void __launch_bounds__(NT) pf_few_kernel(const ScoreArgs<T> A) {                   // CTA (sample)
    extern __shared__ float sY[];                                        // the tokens' [FEWEST]
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const RowsOf O = told_rows(A.of + blockIdx.x); const long b = O.first;
    const int4 mine = __ldg(reinterpret_cast<const int4*>(A.few) + b * (FEWEST / 4) + w); const int2 r = __ldg(reinterpret_cast<const int2*>(A.row) + b);
    const int v[4] = {mine.x, mine.y, mine.z, mine.w};
#pragma unroll 1
    for (int j = 0; j < 4; j++) {
        const int d = v[j] < 0 ? -1 : __ldg(A.map + (long)r.x * A.C + __ldg(A.token_class + v[j]));
        const float y = d < 0 ? NEG : score_of<T>(O, v[j], r.y + d, __ldg(O.top + r.y + d), lane);
        if (lane == 0) sY[4 * w + j] = v[j] == -2 ? __ldg(A.total + b) : y;
    }
    __syncthreads();
    if (w) return;
    Acc a; a.clear(); a.add(sY[lane]);
    const float y = lanes_log(a);
    if (lane == 0) A.out[b] = y;
}
template <class T> __global__ void __launch_bounds__(NT) pf_pick_kernel(const ScoreArgs<T> A) {                  // CTA (TILE candidates, sample)
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, k0 = TILE * blockIdx.x + (TILE / WARPS) * w;
    const RowsOf O = told_rows(A.of + blockIdx.y); const long b = O.first;
    const int2 r = __ldg(reinterpret_cast<const int2*>(A.row) + b);
    const float total = __ldg(A.total + b);
    const long to = A.to(b), c0 = (A.from ? (long)__ldg(A.from + b) : b * A.step) + k0 * A.stride;
    long long v[4]; int d[4]; float m[4];                                // the warp's candidates, what their classes lead to
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = k0 + j >= A.KC ? -1 : A.wide ? __ldg(A.wide + c0 + j * A.stride) : __ldg(A.tokens + c0 + j * A.stride);
#pragma unroll
    for (int j = 0; j < 4; j++) d[j] = v[j] < 0 || v[j] >= A.V ? -1 : __ldg(A.token_class + v[j]);
#pragma unroll
    for (int j = 0; j < 4; j++) d[j] = d[j] < 0 ? -1 : __ldg(A.map + (long)r.x * A.C + d[j]);
#pragma unroll
    for (int j = 0; j < 4; j++) m[j] = d[j] < 0 ? NEG : __ldg(O.top + r.y + d[j]);
#pragma unroll 1
    for (int j = 0; j < 4; j++) {
        if (k0 + j >= A.KC) break;
        const float y = d[j] < 0 ? NEG : score_of<T>(O, v[j], r.y + d[j], m[j], lane), x = y == NEG || total == NEG ? NEG : (y - total) * LN2;
        if (lane == 0) A.out[to * A.KC + k0 + j] = x > 0.f && !A.bare ? 0.f : x;
    }
}

// -------------------------------------------------------------------------------------------------

bool has(const torch::Tensor& t) { return t.defined() && t.numel() > 0; }                          // (from Python, none: an empty one)
template <class T> const T* rd(const torch::Tensor& t) { return has(t) ? t.const_data_ptr<T>() : nullptr; }
template <class F, class A> void launch(F* k, int smem, dim3 grid, const A& args) {
    if (!grid.x || !grid.y) return;
    if (smem) TORCH_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "prefix: shared memory");
    k<<<grid, NT, smem, at::cuda::getCurrentCUDAStream()>>>(args);
    const cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "prefix: ", cudaGetErrorString(e));
}
// the samples that SCORE reads its table once for
int samples_at_once(int64_t rows, int N) { return std::max(1, std::min<int>(std::min<int64_t>(rows, EIGHT), ROOM / N)); }

// a level: its sum (first [node blocks][child blocks]), its children's distributions (pid: where each begins among its layer's parameters), the layer,
// the place of what is below its nodes among the regions kept; where the parameters of a sum of every pair of blocks begin, a node block's after another's
// (else -1); where the first child's distribution begins, how far on the next one's does (0: they do not lie evenly)
// GATED: where its gates begin among a session's, [nodes' gates][children's: `grid`], log2 of the nodes and of the children one is for
struct Level { torch::Tensor first, pid; int block, ch_block, M, N, layer, region; int64_t start, at, step; int64_t cell = -1; int grid = 0, lgn = 0, lgc = 0; };

// vec [B][M] times such a level's parameters [B][N], in fp32 as it is, by cuBLAS
torch::Tensor product_of(const torch::Tensor& theta, const Level& v, const torch::Tensor& vec) {
    torch::NoGradGuard no_grad; at::NoTF32Guard no_tf32; c10::impl::ExcludeDispatchKeyGuard no_autocast(c10::DispatchKey::AutocastCUDA);
    const int64_t B = vec.size(0), nb = v.first.size(0), cb = v.first.size(1), s = v.block, c = v.ch_block;
    const torch::Tensor w = theta.narrow(0, v.start, nb * cb * c * s).view({nb * cb, c, s});                // a block [children][nodes]
    if (nb * cb == 1) return at::linear(vec, w[0]);
    const torch::Tensor x = vec.view({B, nb, s}).transpose(0, 1).unsqueeze(1).expand({nb, cb, B, s}).reshape({nb * cb, B, s});           // a node block's, for every child block
    return at::bmm(x, w.transpose(1, 2)).view({nb, cb, B, c}).sum(0).transpose(0, 1).reshape({B, v.N});
}

struct Chain {
    std::vector<Level> levels;
    torch::Tensor token_class, tiles, tile_class;                        // on the device: int32
    std::vector<bool> stored;                                            // whether a class is one of the class masses' (else an enumerated one: of one token)
    torch::Tensor kinds; const int* kind; std::vector<int> token; Automaton automaton;         // on the host: a token's class, an enumerated class's token (-1: none); the automaton
    int n, V, C, tile_count;
};

// The numbers of level v's tokens (`four_at`): of a copy by token, `table`, or, where there is none, of the parameters themselves (`params`: its input layer's)
struct Numbers { const void* at; int64_t apart; bool half; };           // (half: bf16)
Numbers numbers_of(const torch::Tensor& table, const torch::Tensor& params, const Level& v) {
    if (has(table)) return {table.const_data_ptr(), 0, table.scalar_type() == torch::kBFloat16};
    TORCH_CHECK(v.step > 0, "a variable's distributions do not lie evenly: its tokens are scored from a table");
    return {rd<float>(params) + v.at, v.step, false};
}
// The scores of `rows` rows from the `first` on, of every token or, where there are some (KC > 0), of their candidates, that `count` of A.of tell, of one kind of numbers (straight: the parameters
// themselves): all of A is told but how the tokens are cut
template <class T> void score_all(ScoreArgs<T> A, const Chain& h, bool straight, int count, int first, int rows) {
    A.token_class = rd<int>(h.token_class); A.V = h.V; A.C = h.C;
    if (A.KC) {
        if (A.few) { ScoreArgs<T> F = A; F.out = A.part; launch(pf_few_kernel<T>, 4 * FEWEST, dim3(rows), F); A.total = A.part; }                 // (the totals of what is scored)
        launch(pf_pick_kernel<T>, 0, dim3((A.KC + TILE - 1) / TILE, rows), A);
        return;
    }
    if constexpr (std::is_same_v<T, float>) if (straight) {
        A.tiles = (h.V + NT - 1) / NT;
        if (rows == count) launch(pf_straight_kernel<1>, 4 * WARPS, dim3(count, A.tiles), A); else launch(pf_straight_kernel<EIGHT>, 4 * WARPS * EIGHT, dim3(count, A.tiles), A);
    }
    if (!straight) {
        A.tokens = rd<int>(h.tiles); A.tile_class = rd<int>(h.tile_class); A.tiles = h.tile_count;
        if (A.at_once) launch(pf_score_kernel<T, false>, 4 * (A.most + WARPS * EIGHT), dim3(count, A.tiles), A); else launch(pf_score_kernel<T, true>, 4 * (A.most + WARPS * EIGHT), dim3(count, A.tiles), A);
    }
    if (!A.bare) launch(pf_even_kernel, 4 * WARPS, dim3((h.V + ROW - 1) / ROW, rows), EvenArgs{A.part + (long)first * A.tiles, A.place ? A.out : A.out + (long)first * h.V, A.place ? A.place + first : nullptr, h.V, A.tiles});
}
// ... whatever these are: `tell` says the rest
template <class F> void score_rows(const Numbers& n, const Chain& h, int count, int first, int rows, F tell) {
    if (n.half) { ScoreArgs<u16> A{}; tell(A); score_all(A, h, false, count, first, rows); } else { ScoreArgs<float> A{}; tell(A); score_all(A, h, n.apart > 0, count, first, rows); }
}
// Rows, `count` from the `first` on, whose numbers and vectors are the same's: `at_once` a CTA, to `of`
void tell_rows(std::vector<RowsOf>& of, const Numbers& n, const float* vec, const float* logs, const float* top, int first, int count, int N, int at_once) {
    for (int r = 0; r < count; r += at_once) of.push_back({n.at, n.apart, vec, logs, top, first + r, std::min(at_once, count - r), N, {}});
}

// A batch's prefixes as far as they were advanced: the outsides of level `at`'s children, under the first `at` tokens
struct Walk {
    std::shared_ptr<const Chain> c;
    torch::Tensor theta; std::vector<torch::Tensor> probs;               // the session's parameters, those of the input layers
    torch::Tensor outside, total;                                        // (total: log2 p(the prefix that came last, constraint), where nothing came after it)
    std::vector<int64_t> held; std::vector<int> state, seen, words;      // the tokens [B][n], the automaton's state after the first `at`; (scratch: the columns seen, what the kernels are told)
    int64_t B = 0; int at = -1;

    void bind(torch::Tensor theta1, std::vector<torch::Tensor> probs1) { theta = std::move(theta1); probs = std::move(probs1); }
    void forget() { theta = outside = total = torch::Tensor(); probs.clear(); held.clear(); state.clear(); B = 0; at = -1; }

    // The rows of a call [B][n] among those of the last one, by their first `at` tokens: which each continues; none: false
    bool match(const int64_t* x, int64_t rows, std::vector<int64_t>& parent) const {
        const int n = c->n;
        bool same = rows == B;
        for (int64_t b = 0; same && b < rows; b++) same = std::equal(x + b * n, x + b * n + at, held.data() + b * n);
        if (same) { parent.clear(); return true; }
        std::unordered_multimap<uint64_t, int64_t> by;
        auto key = [&](const int64_t* r) { uint64_t h = 1469598103934665603ull; for (int t = 0; t < at; t++) h = (h ^ (uint64_t)r[t]) * 1099511628211ull; return h; };
        for (int64_t b = 0; b < B; b++) by.emplace(key(held.data() + b * n), b);
        parent.assign(rows, -1);
        for (int64_t b = 0; b < rows; b++) {
            const auto range = by.equal_range(key(x + b * n));
            for (auto i = range.first; i != range.second && parent[b] < 0; ++i) if (std::equal(x + b * n, x + b * n + at, held.data() + i->second * n)) parent[b] = i->second;
            if (parent[b] < 0) return false;
        }
        return true;
    }

    // Of rows [B][n] (int64) whose first p tokens are observed (p from 1 on) and nothing after: (log p(prefix, constraint) [B], natural, if `whole`, and if `score` the natural log
    // conditionals of the tokens at variable p [B][V], or of `cand` [B][variables][k] there; their probabilities: `numbers_of` `table` [V][N]). mars: what is kept below the
    // levels, a region's at `offset`, `width` floats a node. A level's product of more than `large` numbers is cuBLAS's, where its blocks allow it. Where
    // SCORE reads the table again and again, over `most` numbers after the first time: in place of the conditionals COMBINE's
    // vectors, natural logs [rows][N], and [2][B][classes] of int32: every sample's and class's row (-1: none), and the class it is told of by. For
    // `score_group`: that makes exponentials of a stored class's row in its place, and reads the enumerated ones' as logs, so these have rows of their own
    // p 0: `start` is log2 p(the constraint) [1]. `width` empty: what is kept is `far.cuh`'s, a row a column, log2, a level's at `offset` [levels]
    template <class X> using Host = pybind11::array_t<X, pybind11::array::c_style | pybind11::array::forcecast>;
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ask(const Host<int64_t>& data, int p, const torch::Tensor& mars, const Host<int64_t>& offset, const Host<int64_t>& width, bool score, const torch::Tensor& table,
                                                                torch::Tensor cand, double large, double most, bool whole, const torch::Tensor& start) {
        const Chain& h = *c; const bool rows_first = !width.size();
        // what is kept below level l's latents, whose number is `latents`
        auto under = [&](auto& A, int l, int latents) {
            if (rows_first) { A.below = rd<float>(mars) + offset.data()[l]; A.width = 1; A.across = latents; A.unit = 1.f; return; }
            const int r = h.levels[l].region; A.below = rd<float>(mars) + offset.data()[r]; A.width = width.data()[r]; A.across = 1; A.unit = LOG2E;
        };
        const int n = h.n, C = h.C;
        const int64_t rows = data.shape(0);
        std::vector<int64_t> tokens(data.data(), data.data() + rows * n);
        const int64_t* const x = tokens.data();
        for (int64_t b = 0; b < rows; b++) for (int t = 0; t < p; t++) {
            int64_t& v = tokens[b * n + t];
            if (v < -h.V || v >= h.V) throw pybind11::index_error("Token " + std::to_string(v) + " is not in the vocabulary of " + std::to_string(h.V) + " tokens.");
            v += v < 0 ? h.V : 0;                                        // (a negative one counts from the end, as an index does)
        }
        std::vector<int64_t> parent;
        const bool go_on = at >= 0 && (at < p || at == p && total.defined()) && match(x, rows, parent);
        c10::cuda::CUDAGuard guard(theta.device());
        const auto f = theta.options().dtype(torch::kFloat);
        std::vector<int> now(rows, h.automaton.start);
        if (go_on) {
            for (int64_t b = 0; b < rows; b++) now[b] = state[parent.empty() ? b : parent[b]];
            if (!parent.empty()) {
                const torch::Tensor of = torch::from_blob(parent.data(), {rows}, torch::kLong).to(theta.device());
                outside = outside.index_select(0, of);
                if (total.defined()) total = total.index_select(0, of);
            }
        }
        const int from = go_on ? at + 1 : 0, last = std::min(p, n - 1);  // the levels to advance over (p = n: the last level's children, then the whole string)
        const bool done = p == n;
        // what the kernels are told: every level's tokens, the samples' columns; their entries, their states and what their classes lead to
        const int steps = std::max(p - from + 1, 0);                     // (level l reads the tokens at l - 1)
        std::vector<int> column(rows);
        const int64_t head = (int64_t)steps * rows + rows;
        std::vector<int> entry, row, few; std::vector<short> map;        // (few: of a state, for candidates)
        bool any_few = false;
        std::vector<int> after(rows);                                    // the states kept: under the first `last` tokens
        for (int64_t b = 0; b < rows; b++) {
            after[b] = now[b];
            for (int t = go_on ? at : 0; t < p; t++) { now[b] = h.automaton.after(now[b], h.kind[x[b * n + t]]); if (t < last) after[b] = now[b]; }
            column[b] = h.automaton.column(p, now[b]);
        }
        if (score) {
            std::unordered_map<int, int> known; std::vector<std::vector<int>> next;                 // a state's place among the batch's, its next columns
            seen.resize(h.automaton.states, -1);                         // (a column's place among them; left as it was)
            for (int64_t b = 0; b < rows; b++) {
                auto [i, fresh] = known.emplace(now[b], (int)known.size());
                if (fresh) {
                    std::vector<int> cols;
                    map.resize(map.size() + C, -1);
                    short* const m = map.data() + map.size() - C;
                    int tokens[FEWEST], count = 0;                       // the tokens that can come, where each has a class of its own
                    if (column[b] >= 0) h.automaton.each(now[b], p + 1, [&](int k, int q) {
                        if (seen[q] < 0) { seen[q] = (int)cols.size(); cols.push_back(q); }
                        m[k] = (short)seen[q];
                        if (count >= 0) { if (h.stored[k] || count == FEWEST) count = -1; else tokens[count++] = h.token[k]; }
                    });
                    if (has(cand)) {
                        std::fill(tokens + std::max(count, 0), tokens + FEWEST, -1);
                        if (count < 0) tokens[0] = -2;
                        few.insert(few.end(), tokens, tokens + FEWEST); any_few |= count >= 0;
                    }
                    for (int q : cols) seen[q] = -1;
                    next.push_back(std::move(cols));
                }
                row.push_back(i->second); row.push_back((int)(entry.size() / 2));
                for (int to : next[i->second]) { entry.push_back((int)b); entry.push_back(to); }
            }
        }
        const int64_t a0 = any_few ? (head + 3) & ~3ll : head, a1 = (a0 + (any_few ? FEWEST * rows : 0) + 1) & ~1ll, a2 = a1 + (int64_t)row.size(), a3 = a2 + (int64_t)entry.size(), a4 = (a3 + ((int64_t)map.size() + 1) / 2 + 3) & ~3ll,
                      size = a4 + (score ? (int64_t)sizeof(RowsOf) / 4 * rows : 0);
        words.resize(size);
        int* const w = words.data();
        for (int k = 0; k < steps; k++) { const int t = from + k - 1; for (int64_t b = 0; b < rows; b++) w[k * rows + b] = t >= 0 ? (int)x[b * n + t] : 0; }
        std::copy(column.begin(), column.end(), w + steps * rows);
        if (any_few) for (int64_t b = 0; b < rows; b++) std::copy_n(few.data() + (size_t)row[2 * b] * FEWEST, FEWEST, w + a0 + b * FEWEST);
        std::copy(row.begin(), row.end(), w + a1); std::copy(entry.begin(), entry.end(), w + a2); std::copy(map.begin(), map.end(), reinterpret_cast<short*>(w + a3));
        // one block for that, in one copy (from ordinary memory: as it is at the call), and for all that the kernels leave one another
        int widest = 0;
        for (int l = std::max(from, 1); l <= p; l++) widest = std::max(widest, h.levels[l - 1].N);
        const int entries = entry.size() / 2, N = score ? h.levels[p].N : 0;
        int64_t used = 0;
        auto take = [&](int64_t numbers) { const int64_t at = used; used += (numbers + 63) & ~63ll; return at; };
        const int64_t b_ints = take(size), b_logs = take(rows * widest), b_vec = take(rows * widest), b_top = take(rows), b_mvec = take((int64_t)entries * N), b_mlogs = take((int64_t)entries * N), b_mtop = take(entries),
                      b_part = take(!score ? 0 : has(cand) ? rows : rows * h.tile_count);
        const torch::Tensor block = torch::empty({used}, f), ln = whole ? torch::empty({rows}, f) : torch::Tensor();
        float* const o = block.data_ptr<float>(); const int* const d = reinterpret_cast<const int*>(o + b_ints);
        // (which numbers the tokens are scored with; where these are read too often for SCORE, none)
        const int Q = !score || has(cand) ? 1 : samples_at_once(rows, N); const bool handed = score && !has(cand) && (double)h.V * N * ((rows + Q - 1) / Q - 1) > most;
        std::vector<RowsOf> of_rows; Numbers numbers{};
        if (score && !handed) { const Level& v = h.levels[p]; numbers = numbers_of(table, probs[v.layer], v); tell_rows(of_rows, numbers, o + b_mvec, o + b_mlogs, o + b_mtop, 0, rows, N, Q); std::memcpy(w + a4, of_rows.data(), sizeof(RowsOf) * of_rows.size()); }
        TORCH_CHECK(cudaMemcpyAsync(o + b_ints, w, 4 * size, cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream()) == cudaSuccess, "a walk's tables");
        auto advance = [&](int l, const int* at_token, const int* columns) {                         // over level l (n: the string is done, only its probability)
            const Level* const v = l < n ? &h.levels[l] : nullptr;
            const torch::Tensor next = v ? torch::empty({rows, v->N}, f) : torch::Tensor();
            if (!l) {
                launch(pf_root_kernel, 0, dim3(rows), RootArgs{rd<float>(theta), rd<int>(v->first), next.data_ptr<float>(), __builtin_ctz(v->ch_block), v->N, (int)rows});
                outside = next;
                return;
            }
            const Level& u = h.levels[l - 1];
            const int M = u.N;
            AboveArgs A{rd<float>(outside), rd<float>(probs[u.layer]), reinterpret_cast<const long long*>(rd<int64_t>(u.pid)), at_token, nullptr, columns, o + b_logs, o + b_vec, o + b_top, nullptr, nullptr, M, 1, 1, 1.f};
            if (columns) {
                total = torch::empty({rows}, f); A.total = total.data_ptr<float>(); A.ln = whole ? ln.data_ptr<float>() : nullptr;
                if (v) under(A, l, M);
            }
            launch(pf_above_kernel, 4 * (M + WARPS), dim3(rows), A);
            if (!v) return;
            AdvanceArgs D{rd<float>(theta), rd<int>(v->first), o + b_logs, o + b_vec, o + b_top, nullptr, next.data_ptr<float>(), (int)v->first.size(1),
                          __builtin_ctz(v->block), __builtin_ctz(v->ch_block), M, v->N, (int)rows, std::max(1, std::min<int>(std::min<int64_t>(rows, EIGHT), ROOM / M))};
            if (v->start >= 0 && (double)rows * M * v->N > large) {
                const torch::Tensor sums = product_of(theta, *v, block.narrow(0, b_vec, rows * M).view({rows, (int64_t)M}));
                D.sums = rd<float>(sums);
                launch(pf_logs_kernel, 0, dim3((v->N + NT - 1) / NT, rows), D);
            } else launch(pf_advance_kernel, 4 * advance_words(D.Q, M, D.lb), dim3((rows + D.Q - 1) / D.Q, (v->N + KIDS - 1) / KIDS), D);
            outside = next;
        };
        torch::Tensor q;
        const bool again = from > p;                                     // (the same prefix: its probability is there)
        for (int l = from; l <= p; l++) advance(l, d + (int64_t)(l - from) * rows, l == p ? d + (int64_t)steps * rows : nullptr);
        if (!p) { TORCH_CHECK(has(start), "a walk: p(the constraint)"); total = start.expand({rows}).contiguous(); }
        const torch::Tensor whole_ln = !whole ? torch::Tensor() : again || !p ? total.mul(LN2) : ln;
        held = std::move(tokens); state = std::move(after); B = rows; at = last;
        if (done) { total = torch::Tensor(); return {whole_ln, q, q}; }  // (the outsides kept are of the last level's children, their total not known)
        if (!score) return {whole_ln, q, q};
        const Level& v = h.levels[p];
        CombineArgs M{rd<float>(outside), nullptr, d + a2, o + b_mvec, o + b_mlogs, o + b_mtop, v.N, 0, entries, v.N <= 256 ? 1 : v.N <= 512 ? 2 : v.N <= 1024 ? 4 : 8, 1, 1.f};
        if (p + 1 < n) under(M, p + 1, v.N);
        const int each = WARPS / M.per;
        launch(pf_combine_kernel, 4 * (each * v.N + WARPS), dim3((entries + each - 1) / each), M);
        if (handed) {
            const torch::Tensor of = at::empty({2, rows, C}, at::TensorOptions(at::kInt).pinned_memory(true));
            int* const o1 = of.data_ptr<int>(); int* const own = o1 + rows * C;
            bool apart = false;
            for (int64_t b = 0; b < rows; b++) {
                const short* const m = map.data() + (size_t)row[2 * b] * C;
                std::vector<int> first(C, -1);                           // the first stored class that leads to a column
                for (int k = 0; k < C; k++) {
                    int& a = o1[b * C + k]; int& r = own[b * C + k];
                    a = r = -1;
                    if (m[k] < 0) continue;
                    if (h.stored[k]) { if (first[m[k]] < 0) first[m[k]] = k; a = row[2 * b + 1] + m[k]; r = first[m[k]]; }
                    else { a = entries + row[2 * b + 1] + m[k]; r = k; apart = true; }
                }
            }
            const torch::Tensor logs = entries ? block.narrow(0, b_mlogs, (int64_t)entries * N).mul(LN2).view({(int64_t)entries, (int64_t)N}) : torch::empty({1, (int64_t)N}, f);
            return {whole_ln, apart ? torch::cat({logs, logs}) : logs, of.to(theta.device(), torch::kInt, true)};
        }
        if (has(cand)) {
            if (cand.scalar_type() != torch::kInt && cand.scalar_type() != torch::kLong) cand = cand.to(torch::kInt);
            cand = cand.to(theta.device());
        }
        q = torch::empty({rows, has(cand) ? cand.size(2) : (int64_t)h.V}, f);
        score_rows(numbers, h, of_rows.size(), 0, rows, [&](auto& S) {
            S.of = reinterpret_cast<const RowsOf*>(d + a4); S.map = reinterpret_cast<const short*>(d + a3); S.row = d + a1; S.total = rd<float>(total); S.part = o + b_part; S.out = q.data_ptr<float>(); S.most = Q * N;
            S.one = of_rows[0]; S.one.count = rows; S.at_once = Q;
            if (!has(cand)) return;
            S.KC = cand.size(2); S.step = cand.stride(0); S.stride = cand.stride(2); S.few = any_few ? d + a0 : nullptr;
            if (cand.scalar_type() == torch::kLong) S.wide = reinterpret_cast<const long long*>(rd<int64_t>(cand)) + p * cand.stride(1); else S.tokens = rd<int>(cand) + p * cand.stride(1);
        });
        return {whole_ln, q, torch::Tensor()};
    }
};

}  // namespace
#define PJ_DRAWS (!PJ_CIRCUITS || !PJ_WIDE)                                // (whether a module draws strings: `draws.cuh`)
#define PJ_FREE (!PJ_CIRCUITS && !PJ_WIDE)                                 // (whether its sweeps are those that take `free.cuh`)
#include "rooms.cuh"
#include "sweep.cuh"
#if !PJ_CIRCUITS
#include "draws_chain.cuh"
#endif
#if PJ_GATED && !PJ_CIRCUITS
#include "evidence.cuh"
#endif
#if PJ_CIRCUITS
#include "regions.cuh"
#endif
#if PJ_WIDE
#include "wide.cuh"
#endif
#if PJ_WIDE && !PJ_CIRCUITS && !PJ_GATED
#include "far.cuh"
#endif
#if PJ_CIRCUITS && PJ_WIDE
#include "regions_wide.cuh"
#endif
#if PJ_CIRCUITS && !PJ_WIDE
#include "draws_net.cuh"
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    namespace py = pybind11;
    m.attr("ROOM") = (int)ROOM;
    using local = py::module_local;                                      // (the modules have classes of one name)
    py::class_<Level>(m, "Level", local()).def(py::init([](torch::Tensor first, torch::Tensor pid, int block, int ch_block, int M, int N, int layer, int region, int64_t start, int64_t at, int64_t step) {
        return Level{first, pid, block, ch_block, M, N, layer, region, start, at, step}; }))
        .def("gate", [](Level& v, int64_t cell, int grid, int nodes, int children) { v.cell = cell; v.grid = grid; v.lgn = __builtin_ctz(nodes); v.lgc = __builtin_ctz(children); });
    py::class_<Walk>(m, "Walk", local()).def("bind", &Walk::bind).def("ask", &Walk::ask).def("forget", &Walk::forget).def_readonly("at", &Walk::at)
        // what stands above the latents of variable `at`, log2 [rows][N], under the first `at` tokens of the last call's rows; the automaton's columns there (-1: none)
        .def_readonly("outside", &Walk::outside).def("columns", [](const Walk& w) { std::vector<int> q; for (int s : w.state) q.push_back(w.c->automaton.column(w.at, s)); return q; });
    py::class_<Chain, std::shared_ptr<Chain>>(m, "Chain", local())
        .def(py::init([](std::vector<Level> levels, torch::Tensor kinds, torch::Tensor token_class, torch::Tensor tiles, torch::Tensor tile_class, std::vector<torch::Tensor> automaton, torch::Tensor items) {
            for (const torch::Tensor& t : {kinds, token_class, tiles, tile_class, items}) TORCH_CHECK(t.scalar_type() == torch::kInt && t.is_contiguous() && t.dim() == 1, "a chain's tables: int32");
            TORCH_CHECK(kinds.device().is_cpu() && items.device().is_cpu() && token_class.device().is_cuda() && token_class.numel() == kinds.numel(), "a chain's tables: the tokens' classes, there and here");
            auto c = std::make_shared<Chain>();
            c->levels = std::move(levels); c->n = c->levels.size(); c->V = kinds.numel(); c->C = items.numel(); c->kinds = kinds; c->kind = kinds.const_data_ptr<int>();
            const int* const item = items.const_data_ptr<int>();
            for (int k = 0; k < c->C; k++) { c->stored.push_back(item[k] >= 0); c->token.push_back(item[k] >= 0 ? -1 : -1 - item[k]); }
            c->automaton = Automaton(automaton);
            c->token_class = token_class; c->tiles = tiles; c->tile_class = tile_class; c->tile_count = tile_class.numel();
            return c;
        }))
        .def("walk", [](std::shared_ptr<Chain> c) { Walk w; w.c = c; return w; })
        .def("sweep", [](std::shared_ptr<Chain> c, std::shared_ptr<Columns> a) { Sweep w; w.c = c; w.a = a; return w; });
    py::class_<Columns, std::shared_ptr<Columns>>(m, "Columns", local())
        .def(py::init<const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, torch::Device>());
    m.def("large_from", [](int64_t bytes) { std::swap(bytes, Rooms::LARGE); return bytes; });             // (what it was; for tests)
#if PJ_DRAWS
    m.def("records_of", [](int64_t bytes) { std::swap(bytes, Drawer::BYTES); return bytes; });            // (as that)
    m.def("tiles_from", [](double often) { std::swap(often, Drawer::OFTEN); return often; });
#if !PJ_CIRCUITS
    m.def("records_ahead", [](double bytes) { std::swap(bytes, ChainDrawer::AHEAD); return bytes; });
    m.def("quick_from", [](double times) { std::swap(times, ChainDrawer::QUICK_FROM); return times; });
#else
    m.def("quick_from", [](double times) { std::swap(times, NetDrawer::QUICK_FROM); return times; });
#endif
#endif
    m.attr("COLUMNS") = (int)COLUMNS; m.attr("INPUTS") = (int)INPUTS; m.attr("NORMS") = (int)NORMS;
#if !PJ_CIRCUITS
    m.def("free_by", [](int way) { std::swap(way, FREE_BY); return way; });                               // (what it was; for tests)
#endif
#if PJ_GATED && PJ_WIDE && !PJ_CIRCUITS
    m.def("ahead_by", [](int way) { std::swap(way, AHEAD_BY); return way; });                             // (what it was; for tests)
#endif
#if PJ_FREE
    m.def("free_steps_from", [](int columns) { std::swap(columns, FreeSteps::FROM); return columns; });   // (what it was; for tests)
#endif
    py::class_<Sweep>(m, "Sweep", local()).def("bind", &Sweep::bind).def("begin_at", &Sweep::begin_at).def("gate", &Sweep::gate).def("limit", &Sweep::limit).def("answer", &Sweep::answer).def_readwrite("once", &Sweep::once).def("forget", &Sweep::forget).def("rest", &Sweep::rest).def_readonly("launched", &Sweep::launched)
        .def_property_readonly("units", [](const Sweep& s) { return s.rooms.told(s.values); })          // (of the samples' values, rows: taken, of these nobody's any more, all there are)
#if !PJ_CIRCUITS && !PJ_WIDE
        .def("tokens", [](Sweep& s, const DrawnTables& t) { s.drawing().take(t, s); }).def("draw", &Sweep::draw).def("weigh", &Sweep::weigh)
#endif
#if PJ_GATED && !PJ_CIRCUITS && !PJ_WIDE
        .def("weigh_all", &Sweep::weigh_all).def("by_slots", &Sweep::by_slots)
#endif
        ;
#if PJ_CIRCUITS
#if PJ_WIDE
    using K = WideCircuit; using S = WideRegions; using T = Table;
#else
    using K = Circuit; using S = Regions; using T = Columns;
#endif
    py::class_<K, std::shared_ptr<K>>(m, "Circuit", local())
        .def(py::init([](const std::vector<std::tuple<int, int, int, int, int, torch::Tensor, int, int, int, int64_t, int64_t>>& regions, const std::vector<std::array<int, 5>>& terms, std::vector<int> width, int W, std::shared_ptr<const T> a, torch::Device dev) {
            std::vector<Net::Region> r; std::vector<Net::Term> t;
            for (const auto& [i, j, N, C, kind, first, block, ch_block, layer, at, step] : regions) r.push_back({i, j, N, C, kind, first, block, ch_block, layer, at, step});
            for (const auto& k : terms) t.push_back({k[0], k[1], k[2], k[3], k[4]});
            return std::make_shared<K>(std::move(r), std::move(t), std::move(width), W, *a, dev);
        }))
        .def_readonly("fits", &K::fits)
        .def("gate", [](K& k, int r, int64_t cell, int grid, int nodes, int children, torch::Tensor map) { k.gates.at(r) = {cell, grid, k.regions.at(r).N < 4 ? 2 : __builtin_ctz(nodes), __builtin_ctz(children), map}; })         // (of fewer than four nodes, the root: as of four)
        .def("session", [](std::shared_ptr<K> k, std::shared_ptr<Chain> c, std::shared_ptr<T> a) { S w; w.begin_with(k, c, a); return w; });
    py::class_<S>(m, "Regions", local()).def("bind", [](S& r, torch::Tensor a, std::vector<torch::Tensor> b, torch::Tensor c, std::vector<torch::Tensor> d, std::vector<int> e, double f, double g, double h) { r.bind(a, b, c, d, e, f, g, h); })
        .def("gate", [](S& r, torch::Tensor gates, std::vector<bool> on) { r.gate(std::move(gates), std::move(on)); })
#if !PJ_WIDE
        .def("tokens", [](S& r, const DrawnTables& t) { r.drawing().take(t, r); }).def("draw", &S::draw).def("weigh", &S::weigh)
#endif
        .def("answer", &S::answer).def_readwrite("once", &S::once).def("forget", &S::forget).def("rest", [](S& r) { r.rest(); })
        .def_readonly("levels", &S::levels).def_readonly("steps", &S::steps).def_readonly("work", &S::work).def_property_readonly("launched", [](const S& r) { return r.launched; })
        .def_property_readonly("made", [](const S& r) { return std::array<int64_t, 2>{std::count_if(r.works.begin(), r.works.end(), [](const WorkT& w) { return w.region >= 0; }), (int64_t)r.members.size()}; })                                                    // (what the last question made, and that times the samples it was made for)
        .def_property_readonly("units", [](const S& r) { return r.rooms.told(r.values); });             // (as Wide's)
#endif
#if PJ_WIDE
    m.attr("MANY") = (int)MANY;
    py::class_<Table, std::shared_ptr<Table>>(m, "Table", local())
        .def(py::init<const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, torch::Device>())
        .def("session", [](std::shared_ptr<Table> t, std::shared_ptr<Chain> c) { Wide w; w.c = c; w.a = t; w.t = t; return w; });
    py::class_<Wide>(m, "Wide", local()).def("begin_at", &Wide::begin_at).def("bind", [](Wide& w, torch::Tensor a, std::vector<torch::Tensor> b, torch::Tensor c, std::vector<torch::Tensor> d, std::vector<int> e, double f, double g, double h) { w.bind(a, b, c, d, e, f, g, h); })
        .def("answer", &Wide::answer).def_readwrite("once", &Wide::once).def("forget", &Wide::forget).def("rest", [](Wide& w) { w.rest(); }).def_readonly("levels", &Wide::levels).def_readonly("steps", &Wide::steps).def_readonly("work", &Wide::work).def_property_readonly("launched", [](const Wide& w) { return w.launched; })
        .def_readonly("sums_ahead", &Wide::sums_ahead)
        .def_property_readonly("free", [](const Wide& w) { return std::array<int64_t, 2>{w.blank.defined() ? w.blank.numel() : 0, w.blank_above.defined() ? w.blank_above.numel() : 0}; })       // (floats, with nothing observed: below the levels, and above)
        .def_property_readonly("units", [](const Wide& w) { return w.rooms.told(w.values); })           // (of 64 bytes: taken, of these nobody's any more, all there are)
#if !PJ_CIRCUITS
        .def("tokens", [](Wide& s, const DrawnTables& t) { s.drawing().take(t, s); }).def("draw", &Wide::draw).def("weigh", &Wide::weigh)
#if PJ_GATED
        .def("gate", [](Wide& s, torch::Tensor gates, std::vector<bool> on) { s.gate(std::move(gates), std::move(on)); }).def("weigh_all", &Wide::weigh_all).def("by_slots", &Wide::by_slots)
#endif
#endif
        ;
#endif
#if PJ_WIDE && !PJ_CIRCUITS && !PJ_GATED
    using T1 = const torch::Tensor&;
    py::class_<States, std::shared_ptr<States>>(m, "States", local()).def(py::init<T1, T1, T1, T1, T1, T1, T1, T1, torch::Device>())
        .def("session", [](std::shared_ptr<States> t, std::shared_ptr<Chain> c) { Far w; w.c = c; w.a = t; w.t = t; return w; });
    py::class_<Far>(m, "Far", local()).def("bind", [](Far& w, torch::Tensor a, std::vector<torch::Tensor> b, torch::Tensor c, std::vector<torch::Tensor> d, std::vector<int> e, double f, double g, double h) { w.bind(a, b, c, d, e, f, g, h); })
        .def("make", &Far::make).def("forget", &Far::forget).def_readonly("cut", &Far::cut_as)
        .def("tokens", [](Far& s, const DrawnTables& t) { s.drawing().take(t, s); }).def("draw", &Far::draw).def("weigh", &Far::weigh);
#endif
}

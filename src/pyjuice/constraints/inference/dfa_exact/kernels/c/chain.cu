// A constrained chain's queries (`..queries.chain`): latents of at most 64 states one after the other, a sum of at most 64
// children between two, an input beside each that a sample's low-rank sum makes over K slots (`..external_params.low_rank`), under
// an automaton at most QW states wide at a boundary. LEVEL l is one sum: its nodes are the latent above, its children the products
// of the latent below with the input of variable var[l] (none: -1). A value (latent z, column q) is that of the strings that take
// the automaton from column q; everything is a log2.
//
//   WEIGHTS  a CTA a level's sum of a sample: theta[i, j] e^(sum_t (A_t B_t)[i, j] + C[j]), normalized                 -> W
//   SLOTS    a CTA 64 slots of a variable of a sample: the same, not normalized (L), and the tile's sums a node
//   MASSES   a CTA some nodes of a variable of a sample: their sums over all slots (Z), the mass of the slots of every
//            token class, and of every MOVE of the automaton at the boundary -- a (column, next column), of several classes  -> T
//   SUFFIX   a CTA a sample, from the last level up: below[l][q][z], what the variables under level l's node z weigh -- with
//            nothing observed (once a session), or under a query's evidence
//   PREFIX   a CTA a sample, from the root down: the outsides of a level's children under the evidence above it, columns that
//            some string reaches alone (a decoded prefix: one), kept at the levels asked for; and log2 p(evidence, constraint)
//   SCORES   a CTA 128 slots of a target: sum_z outside(z, q) W(z, slot) below(z, next(q, the slot's class)) / p(..)
//
// Ranges. A string's tokens may be improbable by hundreds of bits, and so may a constraint's: every sum is relative to its own
// largest term. The products over latents (64 x 64 x columns) are made of exponentials relative to a column's largest first, and
// again in logs where one is so small that what fp32 lost would count.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

constexpr float NEG = -__builtin_inff();
constexpr float LOG2E = 1.4426950408889634f, LN2 = 0.6931471805599453f;
constexpr unsigned FULL = 0xffffffffu;
constexpr int NT = 256, NM = 512;        // threads: of a tile of weights or a target's slots; of a sample's messages
constexpr int PAD = 72;                  // a row of 64 floats in shared memory (8 more keep neighbouring rows out of one bank)
constexpr int QW = 96;                   // the most columns
constexpr int MOST_SUMS = 32;            // sums a launch: its parameters under 4 KB
constexpr int SMEM_MOST = 101376;        // a CTA's shared memory, bytes
constexpr float SURE = 0x1p-95f;         // a sum of terms at most 1 (its lost terms under 2^-120) that has all its digits

// sA, sB, sC: from one sample's tensor to the next's (0: every sample's); norm: 0 where the sum has none, its parameters its weights
struct Sum { const float* A[2]; const float* B[2]; const float* C; const int* map[2]; const int* at; int sA[2], sB[2], sC; short R[2], W[2], M, N, norm, pad; };

__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float shx(float v, int o) { return __shfl_xor_sync(FULL, v, o); }
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, shx(v, o));
    return v;
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += shx(v, o);
    return v;
}
// a running log2 sum: 2^m a, m its largest term so far (one exponential a term)
struct Acc {
    float m = NEG, a = 0.f;
    __device__ __forceinline__ void add(float x) {
        if (x == NEG) return;
        const float d = x - m;
        if (d > 0.f) { a = a * ex2(-d) + 1.f; m = x; } else a += ex2(d);
    }
    __device__ __forceinline__ float log() const { return m > NEG ? m + log2f(a) : a == 0.f ? NEG : a; }              // (a NaN among the terms: NaN)
};
// the same over the lanes of a warp whose numbers differ in the bits of `lanes` alone
__device__ __forceinline__ float lanes_log(Acc s, int lanes) {
    float m = s.m;
#pragma unroll
    for (int o = 16; o; o >>= 1) if (lanes & o) m = fmaxf(m, shx(m, o));
    float a = s.a == 0.f ? 0.f : s.a * ex2(s.m - m);
#pragma unroll
    for (int o = 16; o; o >>= 1) if (lanes & o) a += shx(a, o);
    return m > NEG ? m + log2f(a) : a == 0.f ? NEG : a;
}

// sX [j][PAD]: a tile of a sum's weights, its nodes i < 64 and children j0 + j: log2 of theta e^(..), NEG where there is none
__device__ __forceinline__ void weights_tile(const Sum& s, const float* theta, long b, int j0, int tid, float* sA, float* sB, float* sX) {
    for (int t = 0, r0 = 0; t < 2; r0 += s.R[t], t++) {
        const int R = s.R[t];
        if (!R) continue;
        const float* const a = s.A[t] + b * s.sA[t];
        const float* const d = s.B[t] + b * s.sB[t];
        for (int k = tid; k < s.M * R; k += NT) { const int i = k / R, r = k - i * R; sA[(r0 + r) * 64 + i] = __ldg(a + k); }
        for (int k = tid; k < 64 * R; k += NT) {
            const int r = k >> 6, j = j0 + (k & 63);
            if (j < s.N) sB[(r0 + r) * 64 + (k & 63)] = __ldg(d + r * s.W[t] + (s.map[t] ? __ldg(s.map[t] + j) : j));
        }
    }
    __syncthreads();
    const int i0 = 4 * (tid & 15), t0 = 4 * (tid >> 4);
    float v[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) v[j][i] = 0.f;
    for (int r = 0; r < s.R[0] + s.R[1]; r++) {
        const float4 a = *reinterpret_cast<const float4*>(sA + r * 64 + i0), d = *reinterpret_cast<const float4*>(sB + r * 64 + t0);
        const float dj[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            v[j][0] = fmaf(a.x, dj[j], v[j][0]); v[j][1] = fmaf(a.y, dj[j], v[j][1]); v[j][2] = fmaf(a.z, dj[j], v[j][2]); v[j][3] = fmaf(a.w, dj[j], v[j][3]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int c = j0 + t0 + j;
        const float p = s.C && c < s.N ? __ldg(s.C + b * s.sC + c) : 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int at = c < s.N && i0 + i < s.M ? __ldg(s.at + c * s.M + i0 + i) : -1;
            v[j][i] = at >= 0 ? (v[j][i] + p) * LOG2E + log2f(__ldg(theta + at)) : NEG;
        }
        *reinterpret_cast<float4*>(sX + (t0 + j) * PAD + i0) = make_float4(v[j][0], v[j][1], v[j][2], v[j][3]);
    }
    __syncthreads();
}
// log2 of the sum over sX's 64 children of node 8 (warp) + lane / 4, a lane a quarter of them (j = 4 k + lane % 4)
__device__ __forceinline__ float tile_sum(const float* sX, int i, int c) {
    Acc s;
#pragma unroll
    for (int k = 0; k < 16; k++) s.add(sX[(4 * k + c) * PAD + i]);
    return lanes_log(s, 3);
}

struct WeightArgs { Sum s[MOST_SUMS]; const float* theta; float* out; float* part; long level, slots; int K; };

__global__ void __launch_bounds__(NT) ch_weights_kernel(const WeightArgs A) {             // out [level][b][64][64]
    extern __shared__ __align__(16) float raw[];
    const Sum& s = A.s[blockIdx.x];
    const int tid = threadIdx.x, lane = tid & 31, i = 8 * (tid >> 5) + (lane >> 2), c = lane & 3, R = s.R[0] + s.R[1];
    float* const sX = raw; float* const sA = raw + 64 * PAD; float* const sB = sA + 64 * R;
    weights_tile(s, A.theta, blockIdx.y, 0, tid, sA, sB, sX);
    const float z = s.norm ? tile_sum(sX, i, c) : 0.f;
    float* const o = A.out + ((A.level + blockIdx.x) * gridDim.y + blockIdx.y) * 4096 + i * 64;
#pragma unroll
    for (int k = 0; k < 16; k++) { const float x = sX[(4 * k + c) * PAD + i]; o[4 * k + c] = x == NEG ? NEG : x - z; }
}

__global__ void __launch_bounds__(NT) ch_slots_kernel(const WeightArgs A) {               // out [b][var][K][64], part [b][var][K / 64][64]
    extern __shared__ __align__(16) float raw[];
    const Sum& s = A.s[blockIdx.y];
    const int tid = threadIdx.x, lane = tid & 31, i = 8 * (tid >> 5) + (lane >> 2), c = lane & 3, R = s.R[0] + s.R[1], j0 = 64 * blockIdx.x;
    float* const sX = raw; float* const sA = raw + 64 * PAD; float* const sB = sA + 64 * R;
    weights_tile(s, A.theta, blockIdx.z, j0, tid, sA, sB, sX);
    const long at = (long)blockIdx.z * A.slots + A.level + blockIdx.y;
    const float z = tile_sum(sX, i, c);
    if (c == 0) A.part[(at * (A.K / 64) + blockIdx.x) * 64 + i] = z;
    float* const o = A.out + (at * A.K + j0) * 64;
    for (int k = tid; k < 1024; k += NT) *reinterpret_cast<float4*>(o + 4 * k) = *reinterpret_cast<const float4*>(sX + (k >> 4) * PAD + 4 * (k & 15));
}

struct MassArgs {
    const float* L; const float* part; float* Z; float* T; const int* ids; const int* token_class; const int* eoff; const int* cptr; const int* clist;
    int K, nv, C, V, E, G, own;                                          // own: the slots' tokens are the sample's
};
__device__ __forceinline__ int ordered(float x) { const int i = __float_as_int(x); return i ^ (i >> 31 & 0x7fffffff); }          // (its own inverse)
__device__ __forceinline__ float unordered(int i) { return __int_as_float(i ^ (i >> 31 & 0x7fffffff)); }

// A class's mass from its slots in whatever order the threads come: its largest, then the terms relative to it, in fixed point
__global__ void __launch_bounds__(NT) ch_masses_kernel(const MassArgs A) {                // CTA (nodes / G, variable, b)
    extern __shared__ __align__(16) float raw[];
    const int tid = threadIdx.x, G = A.G, Q = G / 4, z0 = G * blockIdx.x, t = blockIdx.y;
    const long at = (long)blockIdx.z * A.nv + t;
    unsigned long long* const sS = reinterpret_cast<unsigned long long*>(raw);                               // [C][G]
    float* const sX = reinterpret_cast<float*>(sS + A.C * G); int* const sM = reinterpret_cast<int*>(sX + A.K * G); int* const sC = sM + A.C * G;
    float* const sZ = reinterpret_cast<float*>(sC + A.K);                                                    // [K][G], [C][G], [K], [G]
    if (tid < 4 * G) {                                                   // the nodes' sums over all slots, a thread a quarter of the tiles
        const int i = tid >> 2; Acc s;
        for (int k = tid & 3; k < A.K / 64; k += 4) s.add(__ldg(A.part + (at * (A.K / 64) + k) * 64 + z0 + i));
        sZ[G + 2 * tid] = s.m; sZ[G + 2 * tid + 1] = s.a;
    }
    for (int k = tid; k < A.C * G; k += NT) { sS[k] = 0ull; sM[k] = ordered(NEG); }
    for (int k = tid; k < A.K; k += NT) {
        const int v = A.ids ? __ldg(A.ids + ((A.own ? at : t) * A.K) + k) : k;
        sC[k] = v >= 0 && v < A.V ? __ldg(A.token_class + v) : -1;
    }
    __syncthreads();
    if (tid < G) {
        float m = NEG, a = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++) m = fmaxf(m, sZ[G + 2 * (4 * tid + k)]);
#pragma unroll
        for (int k = 0; k < 4; k++) { const float mk = sZ[G + 2 * (4 * tid + k)], ak = sZ[G + 2 * (4 * tid + k) + 1]; if (ak != 0.f) a += ak * ex2(mk - m); }
        A.Z[at * 64 + z0 + tid] = sZ[tid] = m > NEG ? m + log2f(a) : a;
    }
    for (int k = tid; k < A.K * Q; k += NT) {
        const int j = k / Q, q = k - j * Q, c = sC[j];
        const float4 v = __ldg(reinterpret_cast<const float4*>(A.L + (at * A.K + j) * 64 + z0) + q);
        *reinterpret_cast<float4*>(sX + 4 * k) = v;
        if (c < 0) continue;
        int* const m = sM + c * G + 4 * q;
        atomicMax(m, ordered(v.x)); atomicMax(m + 1, ordered(v.y)); atomicMax(m + 2, ordered(v.z)); atomicMax(m + 3, ordered(v.w));
    }
    __syncthreads();
    for (int k = tid; k < A.K * Q; k += NT) {
        const int j = k / Q, q = k - j * Q, c = sC[j];
        if (c < 0) continue;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float x = sX[4 * k + i], m = unordered(sM[c * G + 4 * q + i]);
            if (x > NEG) atomicAdd(sS + c * G + 4 * q + i, (unsigned long long)(ex2(x - m) * 0x1p40f));
        }
    }
    __syncthreads();
    float* const sF = reinterpret_cast<float*>(sM);                                                          // [C][G]: the classes' masses
    for (int k = tid; k < A.C * G; k += NT) {
        const float m = unordered(sM[k]);
        sF[k] = m == NEG ? NEG : m + log2f((float)sS[k]) - 40.f - sZ[k % G];
    }
    __syncthreads();
    const int e0 = A.eoff[t], ne = A.eoff[t + 1] - e0;
    for (int k = tid; k < ne * Q; k += NT) {
        const int e = e0 + k / Q, q = k % Q, c0 = A.cptr[e], c1 = A.cptr[e + 1];
        Acc s[4];
        for (int c = c0; c < c1; c++) {
            const float4 v = *reinterpret_cast<const float4*>(sF + A.clist[c] * G + 4 * q);
            s[0].add(v.x); s[1].add(v.y); s[2].add(v.z); s[3].add(v.w);
        }
        *reinterpret_cast<float4*>(A.T + ((long)blockIdx.z * A.E + e) * 64 + z0 + 4 * q) = make_float4(s[0].log(), s[1].log(), s[2].log(), s[3].log());
    }
}

struct Automaton {
    const int* width; const int* state; const int* delta; const int* column; const int* token_class;                 // [n + 1], [n + 1][W], [S][C], [n + 1][S], [V]
    const int* eoff; const int* fptr; const int* fsucc; const int* rptr; const int* rent; const int* rcol;          // a boundary's moves, by column and by next column
    const int* size;                                                                                                // [levels + 1]: a level's nodes, the last one's children
    int W, S, C, V;
    // the column a token of class c leads to from column q at boundary t (-1: none that can still be accepted)
    __device__ __forceinline__ int next(int t, int q, int c) const {
        const int s = __ldg(delta + (long)__ldg(state + t * W + q) * C + c);
        return __ldg(column + (long)(t + 1) * S + s);
    }
};
struct ChainArgs {
    Automaton a;
    const float* W; const float* L; const float* Z; const float* T; const float* F; const int* ids; const int* var; const int* bnd;   // F: below, with nothing observed
    float* below; float* out; float* total; int* head; const int* x; const int* first; const int* last; const int* want;
    int NL, K, nv, E, B, sW, sT, sF, sI, wq;                             // s..: 1 where a sample has its own (weights, tables, F, ids); wq: columns a level is stored with
};
// the slot that stands for token v at variable t (-1: none), alike in all threads
__device__ __forceinline__ int slot_of(const ChainArgs& A, long b, int t, int v, int tid, int* sFound) {
    if (!A.ids) return v < A.K ? v : -1;
    if (tid == 0) *sFound = -1;
    __syncthreads();
    const int* const ids = A.ids + ((A.sI ? b * A.nv : 0) + t) * A.K;
    for (int k = tid; k < A.K; k += NM) if (__ldg(ids + k) == v) *sFound = k;
    __syncthreads();
    const int k = *sFound;
    __syncthreads();
    return k;
}

// Y[c] = X[c] times a level's weights, for the columns c < nc: UP over the children, (sum_j W[i, j] X[c][j])_i, else over the
// nodes, of the first `size` of the others (the rest: none). sP: the weights' exponentials [the index summed][the other]; sE [the index
// summed][columns]
template <bool UP>
__device__ __forceinline__ void times_weights(const float* W, const float* sX, float* sY, int nc, int size, int tid, float* sP, float* sE, float* sM) {
    const int lane = tid & 31, w = tid >> 5;
    for (int k = tid; k < 2048; k += NM) {                               // (two of a row at a time)
        const float2 v = __ldg(reinterpret_cast<const float2*>(W) + k);
        const int i = k >> 5, j = 2 * (k & 31);
        if (UP) { sP[j * PAD + i] = ex2(v.x); sP[(j + 1) * PAD + i] = ex2(v.y); } else *reinterpret_cast<float2*>(sP + i * PAD + j) = make_float2(ex2(v.x), ex2(v.y));
    }
    for (int c = w; c < ((nc + 3) & ~3); c += NM / 32) {
        const float2 v = c < nc ? *reinterpret_cast<const float2*>(sX + c * 64 + 2 * lane) : make_float2(NEG, NEG);
        const float m = wmax(fmaxf(v.x, v.y)), s = m > NEG ? m : 0.f;
        if (lane == 0) sM[c] = m;
        sE[2 * lane * (QW + 8) + c] = ex2(v.x - s); sE[(2 * lane + 1) * (QW + 8) + c] = ex2(v.y - s);
    }
    __syncthreads();
    const int o = 4 * (lane & 15), h = 32 * (lane >> 4);
    for (int c4 = 4 * w; c4 < nc; c4 += 4 * (NM / 32)) {
        float v[4][4];
#pragma unroll
        for (int c = 0; c < 4; c++)
#pragma unroll
            for (int i = 0; i < 4; i++) v[c][i] = 0.f;
#pragma unroll 4
        for (int s = 0; s < 32; s++) {
            const float4 p = *reinterpret_cast<const float4*>(sP + (h + s) * PAD + o), e = *reinterpret_cast<const float4*>(sE + (h + s) * (QW + 8) + c4);
            const float ec[4] = {e.x, e.y, e.z, e.w};
#pragma unroll
            for (int c = 0; c < 4; c++) { v[c][0] = fmaf(p.x, ec[c], v[c][0]); v[c][1] = fmaf(p.y, ec[c], v[c][1]); v[c][2] = fmaf(p.z, ec[c], v[c][2]); v[c][3] = fmaf(p.w, ec[c], v[c][3]); }
        }
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const float m = sM[c4 + c];
            bool low = false;
#pragma unroll
            for (int i = 0; i < 4; i++) { v[c][i] += shx(v[c][i], 16); low = low || (v[c][i] < SURE && o + i < size); }
            if (c4 + c >= nc) continue;
            float4 y = make_float4(log2f(v[c][0]) + m, log2f(v[c][1]) + m, log2f(v[c][2]) + m, log2f(v[c][3]) + m);
            if (m == NEG) y = make_float4(NEG, NEG, NEG, NEG);
            else if (__builtin_expect(low, 0)) {                         // (too small to be sure of, or no term at all)
                float r[4];
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    Acc a;
#pragma unroll 1
                    for (int s = 0; s < 64; s++) a.add(__ldg(W + (UP ? (o + i) * 64 + s : s * 64 + o + i)) + sX[(c4 + c) * 64 + s]);
                    r[i] = a.log();
                }
                y = make_float4(r[0], r[1], r[2], r[3]);
            }
            if (lane < 16) *reinterpret_cast<float4*>(sY + (c4 + c) * 64 + o) = y;
        }
    }
    __syncthreads();
}
constexpr int TIMES_WORDS = 64 * PAD + 64 * (QW + 8) + QW + 8;

// below[l] [columns][64], from level `last` of a sample up to `first`: what stands under a level's nodes, its columns by the
// boundary's. Under what is below `last` nothing is observed (F, or where there is no more level: 1)
__global__ void __launch_bounds__(NM) ch_suffix_kernel(const ChainArgs A) {
    extern __shared__ __align__(16) float raw[];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const long b = blockIdx.x;
    float* const sP = raw; float* const sE = sP + 64 * PAD; float* const sM = sE + 64 * (QW + 8); float* const sX = sM + QW + 8; float* const sY = sX + QW * 64;
    int* const sF = reinterpret_cast<int*>(sY + QW * 64);
    const int hi = A.last ? A.last[b] : A.NL - 1, lo = A.first ? A.first[b] : 0;
    if (hi < lo) return;
    const long stored = (long)A.wq * 64;
    {                                                                    // under the last level
        const int nc = A.a.width[A.bnd[hi + 1]];
        const float* const f = hi + 1 < A.NL ? A.F + ((A.sF ? b * A.NL : 0) + hi + 1) * stored : nullptr;
        for (int k = tid; k < nc * 32; k += NM) reinterpret_cast<float2*>(sY)[k] = f ? __ldg(reinterpret_cast<const float2*>(f) + k) : make_float2(0.f, 0.f);
    }
    for (int l = hi; l >= lo; l--) {
        const int t = A.var[l], q0 = A.bnd[l], nc = A.a.width[q0];
        const int v = t >= 0 && A.x ? A.x[b * A.nv + t] : -1;
        const float* here = sY;                                          // (no input beside: the columns as they are)
        __syncthreads();
        if (t >= 0) {
            here = sX;
            int k = -1, c = 0;
            const float* e = nullptr; const float* z = nullptr;
            if (v >= 0) {
                k = slot_of(A, b, t, v, tid, sF);
                c = __ldg(A.a.token_class + v);
                e = A.L + (((A.sT ? b * A.nv : 0) + t) * A.K + max(k, 0)) * 64 + 2 * lane; z = A.Z + ((A.sT ? b * A.nv : 0) + t) * 64 + 2 * lane;
            }
            const float* const T = A.T + ((A.sT ? b * A.E : 0) + A.a.eoff[t]) * 64 + 2 * lane;
            const int* const fp = A.a.fptr + (long)t * (A.a.W + 1);
            for (int q = w; q < nc; q += NM / 32) {
                float2 y = make_float2(NEG, NEG);
                if (v >= 0) {
                    const int n = k >= 0 ? A.a.next(t, q, c) : -1;
                    if (n >= 0) { const float2 u = *reinterpret_cast<const float2*>(sY + n * 64 + 2 * lane); y.x = u.x + __ldg(e) - __ldg(z); y.y = u.y + __ldg(e + 1) - __ldg(z + 1); }
                } else {
                    Acc a0, a1;
                    const int m1 = __ldg(fp + q + 1);
#pragma unroll 4
                    for (int m = __ldg(fp + q); m < m1; m++) {
                        const float2 u = *reinterpret_cast<const float2*>(sY + __ldg(A.a.fsucc + A.a.eoff[t] + m) * 64 + 2 * lane), g = __ldg(reinterpret_cast<const float2*>(T + (long)m * 64));
                        a0.add(u.x + g.x); a1.add(u.y + g.y);
                    }
                    y.x = a0.log(); y.y = a1.log();
                }
                *reinterpret_cast<float2*>(sX + q * 64 + 2 * lane) = y;
            }
            __syncthreads();
        }
        times_weights<true>(A.W + ((long)l * A.sW * A.B + (A.sW ? b : l)) * 4096, here, here == sX ? sY : sX, nc, A.a.size[l], tid, sP, sE, sM);
        if (here == sY) {                                                // (keep them where the next level looks)
            for (int k = tid; k < nc * 32; k += NM) reinterpret_cast<float2*>(sY)[k] = reinterpret_cast<const float2*>(sX)[k];
            __syncthreads();
        }
        float* const o = A.below + (b * A.NL + l) * stored;
        for (int k = tid; k < nc * 32; k += NM) reinterpret_cast<float2*>(o)[k] = reinterpret_cast<const float2*>(sY)[k];
    }
}

// what stands below level l's children of sample b: under a query's evidence from its last observed level up, else with nothing observed
__device__ __forceinline__ const float* under(const ChainArgs& A, long b, int l, int seen) {
    if (l + 1 >= A.NL) return nullptr;
    const long stored = (long)A.wq * 64;
    return l + 1 <= seen ? A.below + (b * A.NL + l + 1) * stored : A.F + ((A.sF ? b * A.NL : 0) + l + 1) * stored;
}

// out[l] [columns][64], head[l] [1 + columns]: the outsides of level l's children, the columns some string reaches (their number,
// then which); total[b]. Up to level last[b]; stored at the levels `want` marks. first[b]: the last level with something observed
__global__ void __launch_bounds__(NM) ch_prefix_kernel(const ChainArgs A) {
    extern __shared__ __align__(16) float raw[];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const long b = blockIdx.x;
    float* const sP = raw; float* const sE = sP + 64 * PAD; float* const sM = sE + 64 * (QW + 8); float* const sX = sM + QW + 8; float* const sY = sX + QW * 64;
    int* const sQ = reinterpret_cast<int*>(sY + QW * 64); int* const sN = sQ + QW; int* const sAt = sN + QW; int* const sF = sAt + QW + 1;     // the columns; theirs next; a column's place
    const long stored = (long)A.wq * 64;
    if (tid < 64) sY[tid] = tid ? NEG : 0.f;                             // (the root, at the first boundary's one column)
    if (tid == 0) sQ[0] = 0;
    int nc = 1;
    for (int l = 0; l <= A.last[b]; l++) {
        __syncthreads();
        times_weights<false>(A.W + ((long)l * A.sW * A.B + (A.sW ? b : l)) * 4096, sY, sX, nc, A.a.size[l + 1], tid, sP, sE, sM);
        const int t = A.var[l], q0 = A.bnd[l], q1 = A.bnd[l + 1], v = t >= 0 ? A.x[b * A.nv + t] : -1;
        if (A.want && A.want[b * A.NL + l]) {
            float* const o = A.out + (b * A.NL + l) * stored; int* const h = A.head + (b * A.NL + l) * (A.wq + 1);
            for (int k = tid; k < nc * 32; k += NM) reinterpret_cast<float2*>(o)[k] = reinterpret_cast<const float2*>(sX)[k];
            if (tid < nc) h[1 + tid] = sQ[tid];
            if (tid == 0) h[0] = nc;
        }
        const int k = v >= 0 ? slot_of(A, b, t, v, tid, sF) : -1, c = v >= 0 ? __ldg(A.a.token_class + v) : 0;
        const float* const e = A.L + (((A.sT ? b * A.nv : 0) + max(t, 0)) * A.K + max(k, 0)) * 64 + 2 * lane;
        const float* const z = A.Z + ((A.sT ? b * A.nv : 0) + max(t, 0)) * 64 + 2 * lane;
        const float* const T = A.T + ((A.sT ? b * A.E : 0) + A.a.eoff[max(t, 0)]) * 64 + 2 * lane;
        if (v >= 0 && tid < nc) sN[tid] = k >= 0 ? A.a.next(t, sQ[tid], c) : -1;
        __syncthreads();
        if (l == A.last[b]) {                                            // p(evidence, constraint), here: the outsides times what is under them
            const float* const f = under(A, b, l, A.first[b]);
            auto below = [&](int q) { return f ? __ldg(reinterpret_cast<const float2*>(f + (long)q * 64 + 2 * lane)) : make_float2(0.f, 0.f); };
            Acc a;
            for (int i = w; i < nc; i += NM / 32) {
                const float2 x = *reinterpret_cast<const float2*>(sX + i * 64 + 2 * lane);
                if (t < 0) { const float2 u = below(sQ[i]); a.add(x.x + u.x); a.add(x.y + u.y); }
                else if (v >= 0) { if (sN[i] >= 0) { const float2 u = below(sN[i]); a.add(x.x + u.x + __ldg(e) - __ldg(z)); a.add(x.y + u.y + __ldg(e + 1) - __ldg(z + 1)); } }
                else {
                    const int* const fp = A.a.fptr + (long)t * (A.a.W + 1) + sQ[i];
                    const int m1 = __ldg(fp + 1);
#pragma unroll 4
                    for (int m = __ldg(fp); m < m1; m++) {
                        const float2 u = below(__ldg(A.a.fsucc + A.a.eoff[t] + m)), g = __ldg(reinterpret_cast<const float2*>(T + (long)m * 64));
                        a.add(x.x + u.x + g.x); a.add(x.y + u.y + g.y);
                    }
                }
            }
            const float s = lanes_log(a, 31);
            if (lane == 0) sM[w] = s;
            __syncthreads();
            if (tid == 0) { Acc all; for (int i = 0; i < NM / 32; i++) all.add(sM[i]); A.total[b] = all.log(); }
            return;
        }
        // the outsides of the next level's nodes, at the columns the next boundary's
        if (t < 0) {
            for (int j = tid; j < nc * 32; j += NM) reinterpret_cast<float2*>(sY)[j] = reinterpret_cast<const float2*>(sX)[j];
            continue;
        }
        const int n1 = A.a.width[q1];
        if (tid < A.a.width[q0]) sAt[tid] = -1;
        __syncthreads();
        if (tid < nc) sAt[sQ[tid]] = tid;
        __syncthreads();
        const int* const rp = A.a.rptr + (long)t * (A.a.W + 1);
        int found = 0;                                                   // does column `tid` of the next boundary come from one reached here?
        if (tid < n1) {
            if (v >= 0) { for (int i = 0; i < nc; i++) found |= sN[i] == tid; }
            else for (int m = __ldg(rp + tid); m < __ldg(rp + tid + 1); m++) found |= sAt[__ldg(A.a.rcol + A.a.eoff[t] + m)] >= 0;
            sM[tid] = found ? 1.f : 0.f;
        }
        __syncthreads();
        int place = 0, all = 0;
        for (int i = 0; i < n1; i++) { const int f = sM[i] > 0.f; all += f; if (i < tid) place += f; }
        __syncthreads();
        const int before = nc;
        // (the old columns stay in sQ's place in sAt / sN alone from here on)
        if (tid < n1 && found) sQ[place] = tid;
        __syncthreads();
        nc = all;
        for (int i = w; i < nc; i += NM / 32) {
            const int q = sQ[i];
            Acc a0, a1;
            if (v >= 0) {
                for (int j = 0; j < before; j++) if (sN[j] == q) { const float2 x = *reinterpret_cast<const float2*>(sX + j * 64 + 2 * lane); a0.add(x.x); a1.add(x.y); }
                const float2 y = make_float2(a0.log() + __ldg(e) - __ldg(z), a1.log() + __ldg(e + 1) - __ldg(z + 1));
                *reinterpret_cast<float2*>(sY + i * 64 + 2 * lane) = y;
            } else {
                const int m1 = __ldg(rp + q + 1);
                for (int m = __ldg(rp + q); m < m1; m++) {
                    const int j = sAt[__ldg(A.a.rcol + A.a.eoff[t] + m)];
                    if (j < 0) continue;
                    const float2 x = *reinterpret_cast<const float2*>(sX + j * 64 + 2 * lane), g = __ldg(reinterpret_cast<const float2*>(T + (long)__ldg(A.a.rent + A.a.eoff[t] + m) * 64));
                    a0.add(x.x + g.x); a1.add(x.y + g.y);
                }
                *reinterpret_cast<float2*>(sY + i * 64 + 2 * lane) = make_float2(a0.log(), a1.log());
            }
        }
        if (nc == 0) {                                                   // (no string: nothing is stored further down either)
            for (int m = l + 1; tid == 0 && m <= A.last[b]; m++) if (A.head) A.head[(b * A.NL + m) * (A.wq + 1)] = 0;
            if (tid == 0) A.total[b] = NEG;
            return;
        }
    }
}

// What a session relies on, counted into bad[0]: the slots' tokens of a (sample, variable) distinct (but for -1) and below V; bad[1]: input
// nodes `rows` (the slots, in order) each certain of the value that is its number
struct CheckArgs { const int* ids; const float* probs; const int* rows; int* bad; int K, V, N; };
__global__ void __launch_bounds__(NT) ch_check_kernel(const CheckArgs A) {
    int n = 0;
    if (A.ids) {
        const int* const ids = A.ids + (long)blockIdx.x * A.K;
        for (int k = threadIdx.x; k < A.K; k += NT) {
            const int v = __ldg(ids + k);
            n += v >= A.V;
            if (v >= 0) for (int j = k + 1; j < A.K; j++) n += __ldg(ids + j) == v;
        }
    } else {
        const int i = blockIdx.x;
        if (i < A.N) { const float* const p = A.probs + (long)A.rows[i] * A.N; for (int k = threadIdx.x; k < A.N; k += NT) n += __ldg(p + k) != (k == i ? 1.f : 0.f); }
    }
    if (n) atomicAdd(A.bad + (A.ids ? 0 : 1), 1);
}

struct ScoreArgs { ChainArgs c; const int* rows; float* q; const int* cand; int KC, V, tiles; };                               // rows [M][2]: the sample, the level

__global__ void __launch_bounds__(NT) ch_scores_kernel(const ScoreArgs S) {                                          // CTA tiles x target + 128 slots or candidates
    const ChainArgs& A = S.c;
    const long r = blockIdx.x / S.tiles, b = S.rows[2 * r];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, l = S.rows[2 * r + 1], t = A.var[l], j0 = 128 * (blockIdx.x % S.tiles);
    const long stored = (long)A.wq * 64, at = (A.sT ? b * A.nv : 0) + t;
    const int* const h = A.head + (b * A.NL + l) * (A.wq + 1);
    const float* const o = A.out + (b * A.NL + l) * stored + 2 * lane;
    const float* const f = under(A, b, l, A.first[b]);
    const int* const ids = A.ids ? A.ids + ((A.sI ? b * A.nv : 0) + t) * A.K : nullptr;
    const float total = A.total[b];
    const int nc = h[0];
    const float2 z = __ldg(reinterpret_cast<const float2*>(A.Z + at * 64) + lane);
    const float2 one = nc == 1 ? __ldg(reinterpret_cast<const float2*>(o)) : make_float2(0.f, 0.f);
    const int q0 = nc == 1 ? h[1] : 0;
    for (int j = j0 + w; j < min(S.KC, j0 + 128); j += NT / 32) {
        int k = j, v;                                                    // the slot, its token
        if (S.cand) {
            v = __ldg(S.cand + r * S.KC + j);
            if (!ids) k = v >= 0 && v < A.K ? v : -1;
            else if (!(k < A.K && __ldg(ids + k) == v)) {                // (not where the slots list it: looked for)
                k = -1;
                for (int i = lane; v >= 0 && i < A.K; i += 32) if (__ldg(ids + i) == v) k = i;
#pragma unroll
                for (int s = 16; s; s >>= 1) k = max(k, __shfl_xor_sync(FULL, k, s));
            }
            if (v < 0 || v >= S.V) k = -1;
        } else {
            v = ids ? __ldg(ids + k) : k;
            if (v < 0 || v >= S.V) k = -1;
        }
        float y = NEG;
        if (k >= 0 && total != NEG) {
            const int c = __ldg(A.a.token_class + v);
            const float2 x = __ldg(reinterpret_cast<const float2*>(A.L + (at * A.K + k) * 64) + lane);
            float2 u = make_float2(NEG, NEG);
            if (nc == 1) {
                const int n = A.a.next(t, q0, c);
                if (n >= 0) { u = f ? __ldg(reinterpret_cast<const float2*>(f + (long)n * 64) + lane) : make_float2(0.f, 0.f); u.x += one.x; u.y += one.y; }
            } else {
                Acc a0, a1;
                for (int i = 0; i < nc; i++) {
                    const int n = A.a.next(t, h[1 + i], c);
                    if (n < 0) continue;
                    const float2 g = f ? __ldg(reinterpret_cast<const float2*>(f + (long)n * 64) + lane) : make_float2(0.f, 0.f), p = __ldg(reinterpret_cast<const float2*>(o + (long)i * 64));
                    a0.add(g.x + p.x); a1.add(g.y + p.y);
                }
                u.x = a0.log(); u.y = a1.log();
            }
            u.x += x.x - z.x; u.y += x.y - z.y;
            const float m = wmax(fmaxf(u.x, u.y));
            if (m > NEG) y = m + log2f(wsum(ex2(u.x - m) + ex2(u.y - m))) - total;
            else if (total != total) y = total;
        }
        if (lane == 0) {
            if (S.cand) S.q[r * S.KC + j] = y * LN2;
            else if (k >= 0) S.q[r * S.V + v] = y * LN2;
        }
    }
}

// -------------------------------------------------------------------------------------------------

bool has(const torch::Tensor& t) { return t.defined() && t.numel() > 0; }                          // (from Python, none: an empty one)
template <class T> const T* rd(const torch::Tensor& t) { return has(t) ? t.const_data_ptr<T>() : nullptr; }
template <class F, class A> void launch(F* k, int smem, dim3 grid, int threads, const A& args) {
    if (!grid.x || !grid.y || !grid.z) return;
    if (smem) TORCH_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "chain: shared memory");
    k<<<grid, threads, smem, at::cuda::getCurrentCUDAStream()>>>(args);
    const cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "chain: ", cudaGetErrorString(e));
}

struct SumSpec { torch::Tensor at; std::vector<std::tuple<int, int, torch::Tensor>> terms; bool prior; int M, N; };         // a term: its rank, its B's columns, every child's (or none)

struct Chain {
    std::vector<SumSpec> levels, tables;
    torch::Tensor var, bnd, width, state, delta, column, token_class, eoff, fptr, fsucc, rptr, rent, rcol, cptr, clist, size;
    int NL, nv, W, S, C, V, K, E;
    // a session's
    torch::Tensor Wt, L, part, Z, T, F, ids;
    int B = 1, sW = 0, sT = 0, sF = 0, sI = 0;

    // a sum's tensors, or false where the kernels cannot read them in place
    bool sum(const SumSpec& s, const std::vector<torch::Tensor>& t, int batch, Sum& o) const {
        o = Sum{}; o.M = s.M; o.N = s.N; o.at = rd<int>(s.at);
        if (t.empty()) return true;
        if (t.size() != 2 * s.terms.size() + (s.prior ? 1 : 0)) return false;
        o.norm = 1;
        auto good = [&](const torch::Tensor& x, std::initializer_list<int64_t> shape, int& step) {                       // (a sample's together)
            if (x.scalar_type() != torch::kFloat || x.device() != s.at.device() || x.dim() != (int64_t)shape.size() + 1 || (x.size(0) != batch && x.size(0) != 1)) return false;
            int d = 1;
            for (auto n : shape) if (x.size(d++) != n) return false;
            int64_t want = 1;
            for (d = x.dim() - 1; d > 0; want *= x.size(d--)) if (x.size(d) != 1 && x.stride(d) != want) return false;
            const int64_t apart = x.size(0) > 1 ? x.stride(0) : 0;
            step = (int)apart;
            return apart >= 0 && apart < (1ll << 31);
        };
        for (size_t k = 0; k < s.terms.size(); k++) {
            const auto& [R, cols, map] = s.terms[k];
            if (!good(t[2 * k], {s.M, R}, o.sA[k]) || !good(t[2 * k + 1], {R, cols}, o.sB[k])) return false;
            o.A[k] = rd<float>(t[2 * k]); o.B[k] = rd<float>(t[2 * k + 1]); o.map[k] = rd<int>(map); o.R[k] = R; o.W[k] = cols;
        }
        if (s.prior) { if (!good(t.back(), {s.N}, o.sC)) return false; o.C = rd<float>(t.back()); }
        return true;
    }
    static bool own(const Sum& s) { return s.sA[0] || s.sA[1] || s.sB[0] || s.sB[1] || s.sC; }
    Automaton automaton() const {
        return {rd<int>(width), rd<int>(state), rd<int>(delta), rd<int>(column), rd<int>(token_class), rd<int>(eoff), rd<int>(fptr), rd<int>(fsucc), rd<int>(rptr), rd<int>(rent), rd<int>(rcol), rd<int>(size), W, S, C, V};
    }
    ChainArgs args(int batch) const {
        ChainArgs A{};
        A.a = automaton(); A.W = rd<float>(Wt); A.L = rd<float>(L); A.Z = rd<float>(Z); A.T = rd<float>(T); A.F = rd<float>(F); A.ids = rd<int>(ids);
        A.var = rd<int>(var); A.bnd = rd<int>(bnd); A.NL = NL; A.K = K; A.nv = nv; A.E = E; A.B = batch; A.sW = sW; A.sT = sT; A.sF = sF; A.sI = sI; A.wq = W;
        return A;
    }

    // whether the tensors are ones the kernels read in place
    bool takes(const std::vector<std::vector<torch::Tensor>>& up, const std::vector<std::vector<torch::Tensor>>& emit, int batch) const {
        Sum o;
        for (size_t k = 0; k < levels.size(); k++) if (!sum(levels[k], up[k], batch, o)) return false;
        for (size_t k = 0; k < tables.size(); k++) if (!sum(tables[k], emit[k], batch, o)) return false;
        return true;
    }

    // a session: the weights of every level's sum and the tables of every variable from the tensors given (none: the parameters
    // alone), and what stands below every level with nothing observed. False: not for these kernels
    bool begin(const torch::Tensor& theta, const std::vector<std::vector<torch::Tensor>>& up, const std::vector<std::vector<torch::Tensor>>& emit, int batch, const torch::Tensor& tokens) {
        std::vector<Sum> su(levels.size()), se(tables.size());
        bool ownW = false, ownT = has(tokens) && tokens.size(0) > 1; int rank = 0;
        for (size_t k = 0; k < su.size(); k++) { if (!sum(levels[k], up[k], batch, su[k])) return false; ownW |= own(su[k]); rank = std::max(rank, su[k].R[0] + su[k].R[1]); }
        for (size_t k = 0; k < se.size(); k++) { if (!sum(tables[k], emit[k], batch, se[k])) return false; ownT |= own(se[k]); rank = std::max(rank, se[k].R[0] + se[k].R[1]); }
        c10::cuda::CUDAGuard guard(theta.device());
        const auto f = theta.options().dtype(torch::kFloat);
        sW = ownW; sT = ownT; sF = sW || sT; ids = tokens; sI = has(tokens) && tokens.size(0) > 1; B = batch;
        const int BW = sW ? batch : 1, BT = sT ? (has(tokens) ? std::max<int>(batch, tokens.size(0)) : batch) : 1, BF = std::max(BW, BT);
        Wt = torch::empty({NL, BW, 64, 64}, f); L = torch::empty({BT, nv, K, 64}, f); part = torch::empty({BT, nv, K / 64, 64}, f);
        Z = torch::empty({BT, nv, 64}, f); T = torch::empty({BT, std::max(E, 1), 64}, f); F = torch::empty({BF, NL, W, 64}, f);
        const int smem = (64 * PAD + 128 * std::max(rank, 1)) * 4;
        WeightArgs a{}; a.theta = rd<float>(theta); a.K = K; a.slots = nv;
        for (int k = 0; k < NL; k += MOST_SUMS) {
            const int m = std::min(NL - k, MOST_SUMS);
            std::copy(su.begin() + k, su.begin() + k + m, a.s); a.level = k; a.out = Wt.data_ptr<float>();
            launch(ch_weights_kernel, smem, dim3(m, BW), NT, a);
        }
        for (int k = 0; k < nv; k += MOST_SUMS) {
            const int m = std::min(nv - k, MOST_SUMS);
            std::copy(se.begin() + k, se.begin() + k + m, a.s); a.level = k; a.out = L.data_ptr<float>(); a.part = part.data_ptr<float>();
            launch(ch_slots_kernel, smem, dim3(K / 64, m, BT), NT, a);
        }
        MassArgs m{rd<float>(L), rd<float>(part), Z.data_ptr<float>(), T.data_ptr<float>(), rd<int>(ids), rd<int>(token_class), rd<int>(eoff), rd<int>(cptr), rd<int>(clist), K, nv, C, V, std::max(E, 1), group(C, K), sI};
        launch(ch_masses_kernel, mass_bytes(C, K, m.G), dim3(64 / m.G, nv, BT), NT, m);
        ChainArgs A = args(BW > 1 ? batch : 1);
        A.below = F.data_ptr<float>(); A.F = A.below;
        launch(ch_suffix_kernel, (TIMES_WORDS + 2 * QW * 64 + 1) * 4, dim3(BF), NM, A);
        return true;
    }
    static int mass_bytes(int C, int K, int G) { return C * G * 12 + K * G * 4 + K * 4 + 9 * G * 4 + 16; }
    static int group(int C, int K) { for (int G : {16, 8, 4}) if (mass_bytes(C, K, G) <= SMEM_MOST) return G; return 0; }

    // a query. x int32 [batch, variables]: the tokens, -1 where missing; seen, last int32 [batch]: the last level with something
    // observed (-1: none), the last one the prefix goes to; first int32 [batch]: the first level whose `below` it needs under the
    // evidence (past `seen`: none); want int32 [batch, levels] and rows int32 [targets, 2]: the levels and (sample, level) asked for
    // (none: a marginal). -> (log2 p(evidence, constraint) [batch], or the targets' natural logs)
    torch::Tensor run(const torch::Tensor& x, const torch::Tensor& seen, const torch::Tensor& last, const torch::Tensor& first, bool observed_below, const torch::Tensor& want,
                      const torch::Tensor& rows, const torch::Tensor& candidates, torch::Tensor q) {
        const int batch = x.size(0);
        c10::cuda::CUDAGuard guard(Wt.device());
        const auto f = Wt.options();
        ChainArgs A = args(sW ? (int)Wt.size(1) : 1);
        torch::Tensor total = torch::empty({batch}, f), out, head, below;
        A.x = rd<int>(x); A.total = total.data_ptr<float>();
        if (observed_below) {
            below = torch::empty({batch, NL, W, 64}, f);
            ChainArgs U = A; U.below = below.data_ptr<float>(); U.first = rd<int>(first); U.last = rd<int>(seen);
            launch(ch_suffix_kernel, (TIMES_WORDS + 2 * QW * 64 + 1) * 4, dim3(batch), NM, U);
            A.below = U.below;
        }
        A.first = rd<int>(seen); A.last = rd<int>(last);
        if (has(rows)) {
            out = torch::empty({batch, NL, W, 64}, f); head = torch::empty({batch, NL, W + 1}, f.dtype(torch::kInt));
            A.out = out.data_ptr<float>(); A.head = head.data_ptr<int>(); A.want = rd<int>(want);
        }
        launch(ch_prefix_kernel, (TIMES_WORDS + 2 * QW * 64 + 3 * QW + 2) * 4, dim3(batch), NM, A);
        if (has(rows)) {
            ScoreArgs s{A, rd<int>(rows), q.data_ptr<float>(), rd<int>(candidates), has(candidates) ? (int)candidates.size(1) : K, (int)(has(candidates) ? V : q.size(1)), 0};
            s.tiles = (s.KC + 127) / 128;
            launch(ch_scores_kernel, 0, dim3(s.tiles * rows.size(0)), NT, s);
        }
        return total;
    }
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    namespace py = pybind11;
    m.attr("COLUMNS") = (int)QW; m.attr("SMALL") = 64; m.attr("RANK") = 128;
    m.def("group", &Chain::group);
    // -> [1 if a (sample, variable)'s tokens are not distinct tokens below V, 1 if a slot is not certain of its number] (either may be left out)
    m.def("check", [](const torch::Tensor& ids, int V, const torch::Tensor& probs, const torch::Tensor& rows) {
        const auto& some = has(ids) ? ids : probs;
        c10::cuda::CUDAGuard guard(some.device());
        torch::Tensor bad = torch::zeros({2}, some.options().dtype(torch::kInt));
        if (has(ids)) launch(ch_check_kernel, 0, dim3(ids.numel() / ids.size(2)), NT, CheckArgs{rd<int>(ids), nullptr, nullptr, bad.data_ptr<int>(), (int)ids.size(2), V, 0});
        if (has(probs)) launch(ch_check_kernel, 0, dim3(rows.numel()), NT, CheckArgs{nullptr, rd<float>(probs), rd<int>(rows), bad.data_ptr<int>(), 0, 0, (int)rows.numel()});
        bad = bad.cpu();
        return std::make_pair(bad[0].item<int>() != 0, bad[1].item<int>() != 0);
    });
    py::class_<SumSpec>(m, "Sum").def(py::init([](torch::Tensor at, std::vector<std::tuple<int, int, torch::Tensor>> terms, bool prior, int M, int N) { return SumSpec{at, terms, prior, M, N}; }));
    py::class_<Chain>(m, "Chain")
        .def(py::init([](std::vector<SumSpec> levels, std::vector<SumSpec> tables, std::vector<torch::Tensor> t, int K) {
            Chain c; c.levels = levels; c.tables = tables; c.NL = levels.size(); c.nv = tables.size(); c.K = K;
            c.var = t[0]; c.bnd = t[1]; c.width = t[2]; c.state = t[3]; c.delta = t[4]; c.column = t[5]; c.token_class = t[6]; c.eoff = t[7]; c.fptr = t[8]; c.fsucc = t[9]; c.rptr = t[10];
            c.rent = t[11]; c.rcol = t[12]; c.cptr = t[13]; c.clist = t[14]; c.size = t[15];
            c.W = c.state.size(1); c.S = c.delta.size(0); c.C = c.delta.size(1); c.V = c.token_class.numel(); c.E = c.fsucc.numel();
            return c;
        }))
        .def("begin", &Chain::begin).def("run", &Chain::run).def("takes", &Chain::takes).def("session", [](const Chain& c) { return c; })
        .def("held", [](Chain& c) { return std::vector<torch::Tensor>{c.Wt, c.L, c.Z, c.T, c.F}; })
        .def("drop", [](Chain& c) { c.Wt = c.L = c.part = c.Z = c.T = c.F = c.ids = torch::Tensor(); });
}

// A constrained chain's queries (`..queries.chain`): latents of at most 64 states one after the other, a sum of at most 64
// children between two, an input beside each that a sample's low-rank sum makes over K slots (`..external_params.low_rank`), under
// an automaton at most QW states wide at a boundary. LEVEL l is one sum: its nodes are the latent above, its children the products
// of the latent below with a variable's input (or alone). A value (latent z, column q) is that of the strings that take the
// automaton from column q; everything is a log2.
//
//   ORDER    a CTA a sample's variable: its slots by their token's class, whether the tokens are distinct ones of the vocabulary, and
//            the LIVE MOVES of the automaton there: a (column, next column) that some slot's class leads along, with those classes; a CTA
//            an input node: whether it is certain of its own number
//   WEIGHTS  a CTA 64 x 64 weights, theta[i, j] e^(sum_t (A_t B_t)[i, j] + C[j]): of a level's sum of a sample, normalized (W, and P
//            their exponentials), or of 64 slots of a variable of a sample (L), with their sum a node
//   MASSES   a CTA some nodes of a variable of a sample: their sums over all slots (Z), and every live move's mass (T)
//   SUFFIX   a CTA a sample, from a level up: below[l][q][z], what the variables under level l's node z weigh, of the columns q that the
//            evidence above leads to -- with nothing observed there (F: kept for the session), or under a query's evidence
//   PREFIX   a CTA a sample, from the root down: the outsides of a level's children under the evidence above it, of the columns that
//            some string reaches (along a decoded prefix: one), kept at the levels asked for; and log2 p(evidence, constraint)
//   SCORES   a CTA 64 slots of a target: sum_z outside(z, q) W(z, slot) below(z, next(q, the slot's class)) / p(..)
//
// Ranges. A string's tokens may be improbable by hundreds of bits, and so may a constraint's: every sum is relative to its own
// largest term. The products over latents and columns are made of exponentials relative to a column's largest first, and again in
// logs where one is so small that what fp32 lost would count.
//
// A small batch's kernels mostly wait: a load from L2 is 360 cycles away, and a CTA gets some 16 bytes a cycle (RTX PRO 6000). So a
// thread asks for all it can name before it looks at any of it, SUFFIX and PREFIX ask for a level's weights while they are at the ones
// before, neither touches a move or a column that no string of the sample's slots takes, and the small sums have no branches.
#include <torch/extension.h>
#include <pybind11/numpy.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

using u16 = unsigned short;
constexpr float NEG = -__builtin_inff();
constexpr float LOG2E = 1.4426950408889634f, LN2 = 0.6931471805599453f;
constexpr unsigned FULL = 0xffffffffu;
constexpr int NT = 256, NM = 512;        // threads: of a tile of weights, a variable's masses or a target's slots; of a sample's messages
constexpr int WARPS = NM / 32;
constexpr int PAD = 72;                  // a row of 64 floats in shared memory (8 more keep neighbouring rows out of one bank)
constexpr int QW = 80;                   // the most columns: what a CTA's 99 KB hold with any moves between them
constexpr int MOST_SUMS = 32;            // sums a launch: its parameters under 4 KB
constexpr int SLOTS = 1024;              // the most slots
constexpr int SC = 64;                   // slots a CTA scores
constexpr float UP2 = 56.f;              // products of exponentials: each factor 2^56 times as large, so that fp32 holds them down to 2^-182
constexpr float SURE = 0x1p-40f;         // a sum of such products (2^112 too large) with all its digits: what was lost is under 2^-24 of it

// A sum. first [node blocks][child blocks]: where its parameters' blocks begin (-1: no edge), a block's nodes 2^lb, children 2^lc; sA, sB,
// sC: from one sample's tensor to the next's (0: every sample's); norm: 0 where it has none, its parameters its weights; id: its level, or
// -1 - its variable; wide: A's rows can be read four ranks at a time
struct Sum { const float* A[2]; const float* B[2]; const float* C; const int* map[2]; const int* first; int sA[2], sB[2], sC, blocks; short R[2], W[2], M, N, norm, id, lb, lc, wide, pad; };
// A level: its variable (-1: none), the columns before and after it, its nodes and children, its first move and their number, the boundary
// before it; fed: the children that have a parent
struct Level { int var, nc, n1, up, down, move, moves, at; unsigned fed[2], pad[2]; };
constexpr int LEVEL = sizeof(Level) / 4;

__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// log2 of a positive normal number (or NaN), to an absolute 2^-22.6 as log2f's of numbers past 1, in fewer instructions
__device__ __forceinline__ float lg(float x) {
    const int i = __float_as_int(x), e = (i - 0x3f3504f3) >> 23;
    float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(__int_as_float(i - (e << 23))));
    return y + ((float)e + (x - x));
}
__device__ __forceinline__ float shx(float v, int o) { return __shfl_xor_sync(FULL, v, o); }
// floats as integers of the same order (its own inverse but for NaN, past them all), for the warp's one-instruction maximum
__device__ __forceinline__ int ordered(float x) { const int i = __float_as_int(x); return i ^ (i >> 31 & 0x7fffffff); }
__device__ __forceinline__ float wmax(float v) { const int i = __reduce_max_sync(FULL, ordered(v)); return __int_as_float(i ^ (i >> 31 & 0x7fffffff)); }
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += shx(v, o);
    return v;
}
__device__ __forceinline__ float2 two(float x, float y) { return make_float2(x, y); }
// a running log2 sum: 2^m a, m its largest term so far (LOW: none). A NaN among the terms: NaN
constexpr float LOW = -1e30f;
struct Acc {
    float m, a;
    __device__ __forceinline__ void clear() { m = LOW; a = 0.f; }
    __device__ __forceinline__ void add(float x) { const float d = x - m, s = ex2(-fabsf(d)); a = d > 0.f ? fmaf(a, s, 1.f) : a + s; m = fmaxf(m, x); }
    __device__ __forceinline__ void add(const Acc& o) { const float d = o.m - m, s = ex2(-fabsf(d)); a = d > 0.f ? fmaf(a, s, o.a) : fmaf(o.a, s, a); m = fmaxf(m, o.m); }
    __device__ __forceinline__ float log() const { const float y = m + lg(a); return a == 0.f ? NEG : y; }
};
struct Acc2 {                                                            // of two latents a lane
    Acc x, y;
    __device__ __forceinline__ void clear() { x.clear(); y.clear(); }
    __device__ __forceinline__ void add(float2 v) { x.add(v.x); y.add(v.y); }
    __device__ __forceinline__ float2 log() const { return two(x.log(), y.log()); }
};
// the same over the lanes of a warp whose numbers differ in the bits of `lanes` alone
__device__ __forceinline__ float lanes_log(Acc s, int lanes) {
    float m = s.m;
    if (lanes == 31) m = wmax(m);
    else {
#pragma unroll
        for (int o = 16; o; o >>= 1) if (lanes & o) m = fmaxf(m, shx(m, o));
    }
    float a = s.a * ex2(s.m - m);
#pragma unroll
    for (int o = 16; o; o >>= 1) if (lanes & o) a += shx(a, o);
    return Acc{m, a}.log();
}
// put(k, from(k)) for k = tid, tid + N, .. < n: eight asked for at a time
template <int N, class From, class Put> __device__ __forceinline__ void fetch(int n, int tid, From from, Put put) {
    for (int k = tid; k < n; k += 8 * N) {
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; u++) v[u] = k + u * N < n ? __ldg(from(k + u * N)) : 0.f;
#pragma unroll
        for (int u = 0; u < 8; u++) if (k + u * N < n) put(k + u * N, v[u]);
    }
}
template <int N> __device__ __forceinline__ void fetch_ints(int n, int tid, const int* from, int* to) {
    fetch<N>(n, tid, [&](int k) { return reinterpret_cast<const float*>(from) + k; }, [&](int k, float v) { to[k] = __float_as_int(v); });
}

// -------------------------------------------------------------------------------------------------

// A set of numbers in shared memory, 32 a word, and the members before each word
struct Marks {
    unsigned* word; int* before;
    __device__ __forceinline__ int rank(int k) const { return before[k >> 5] + __popc(word[k >> 5] & ((1u << (k & 31)) - 1u)); }
    __device__ __forceinline__ bool has(int k) const { return word[k >> 5] >> (k & 31) & 1u; }
    // of the numbers k < n with in(k), all threads together
    template <class In> __device__ __forceinline__ void make(int n, int tid, In in) const {
        const int lane = tid & 31, w = tid >> 5, words = (n >> 5) + 1;
        for (int j = w; j < words; j += WARPS) { const int k = 32 * j + lane; const unsigned m = __ballot_sync(FULL, k < n && in(k)); if (lane == 0) word[j] = m; }
        __syncthreads();
        for (int j = tid; j < words; j += NM) { int c = 0; for (int i = 0; i < j; i++) c += __popc(word[i]); before[j] = c; }
        __syncthreads();
    }
};

// Every list's slots by (class, token), those of no token last: so the slot, sc its token's class (-1: none), st its token. Its live moves,
// by column: rows [W + 1 + most] of 16 bits, first the number of the first one of every column (from the last column on: how many there
// are), then each one's column << 8 | next column; their classes: mp a move's first one, mc
struct OrderArgs {
    const int* ids; const int* token_class; const int* eoff; const int* cptr; const int* clist; const int* fmove; const int* fcol; const float* probs; const int* leaf;
    int* so; int* sc; int* st; u16* rows; int* mp; int* mc; int* bad;
    int K, V, C, W, N, nv, lists, moves, pairs, row;                     // moves, pairs: the most of a variable; row: 16-bit words of a row
};
__host__ __device__ __forceinline__ int order_words(int C, int moves, int pairs) { return 2 * SLOTS + C + (moves + 1) + pairs + 2 * (pairs / 32 + 2) + 2 * (moves / 32 + 2); }
__global__ void __launch_bounds__(NM) ch_order_kernel(const OrderArgs A) {
    extern __shared__ __align__(16) unsigned long long s[];               // class << 43 | token << 11 | slot
    const int tid = threadIdx.x;
    if ((int)blockIdx.x >= A.lists) {                                     // an input node: certain of its number?
        const int i = blockIdx.x - A.lists, me = i % A.N;
        const float* const p = A.probs + (long)A.leaf[i] * A.N;
        int off = 0;
        for (int k = tid; k < A.N; k += NM) off |= __ldg(p + k) != (k == me ? 1.f : 0.f);
        if (off) A.bad[1] = 1;
        return;
    }
    const int t = blockIdx.x % A.nv;
    const long list = blockIdx.x, at = list * A.K;
    constexpr unsigned long long none = 0x1fffffull << 43;
    int* const sH = reinterpret_cast<int*>(s + SLOTS); int* const sE = sH + A.C; int* const sP = sE + A.moves + 1;                       // [C] is it there; the moves' first pairs; the pairs' classes
    unsigned* const m0 = reinterpret_cast<unsigned*>(sP + A.pairs); unsigned* const m1 = m0 + 2 * (A.pairs / 32 + 2);
    const Marks pair{m0, reinterpret_cast<int*>(m0) + A.pairs / 32 + 2}, move{m1, reinterpret_cast<int*>(m1) + A.moves / 32 + 2};
    const int e0 = __ldg(A.eoff + 2 * t), c0 = __ldg(A.eoff + 2 * t + 1), ne = __ldg(A.eoff + 2 * t + 2) - e0, np = __ldg(A.eoff + 2 * t + 3) - c0;
    int off = 0;
    for (int k = tid; k < SLOTS; k += NM) {
        const int v = k >= A.K ? -1 : A.ids ? __ldg(A.ids + at + k) : k < A.V ? k : -1;
        off |= v >= A.V;
        s[k] = (v >= 0 && v < A.V ? (unsigned long long)__ldg(A.token_class + v) << 43 | (unsigned long long)v << 11 : none) | k;
    }
    fetch_ints<NM>(np, tid, A.clist + c0, sP);
    for (int k = tid; k <= ne; k += NM) sE[k] = __ldg(A.cptr + e0 + k) - c0;
    for (int k = tid; k < A.C; k += NM) sH[k] = 0;
    for (int size = 2; size <= SLOTS; size <<= 1)
        for (int step = size >> 1; step; step >>= 1) {
            __syncthreads();
            const int a = 2 * tid - (tid & (step - 1)), c = 2 * step == size ? (a | (size - 1)) - (a & (size - 1)) : a + step;
            const unsigned long long x = s[a], y = s[c];
            if (x > y) { s[a] = y; s[c] = x; }
        }
    __syncthreads();
    for (int k = tid; k < A.K; k += NM) {
        const unsigned long long x = s[k], last = k ? s[k - 1] : none;
        const bool some = x < none;
        off |= some && last >> 11 == x >> 11;
        A.so[at + k] = (int)(x & 0x7ff); A.sc[at + k] = some ? (int)(x >> 43) : -1; A.st[at + k] = some ? (int)(x >> 11 & 0xffffffffu) : -1;
        if (some && last >> 43 != x >> 43) sH[(int)(x >> 43)] = 1;
    }
    if (off) A.bad[0] = 1;
    __syncthreads();
    pair.make(np, tid, [&](int k) { return sH[sP[k]] != 0; });
    move.make(ne, tid, [&](int k) { return pair.rank(sE[k + 1]) > pair.rank(sE[k]); });
    int* const mp = A.mp + list * (A.moves + 1); int* const mc = A.mc + list * A.pairs; u16* const row = A.rows + list * A.row;
    for (int k = tid; k < np; k += NM) if (pair.has(k)) mc[pair.rank(k)] = sP[k];
    for (int k = tid; k < ne; k += NM) if (move.has(k)) { const int r = move.rank(k); mp[r] = pair.rank(sE[k]); row[A.W + 1 + r] = (u16)__ldg(A.fmove + e0 + k); }
    if (tid == 0) mp[move.rank(ne)] = pair.rank(np);
    for (int q = tid; q <= A.W; q += NM) row[q] = (u16)move.rank(__ldg(A.fcol + (long)t * (A.W + 1) + q));
}

// -------------------------------------------------------------------------------------------------

constexpr int RP = 68;                   // a rank's 64 floats in shared memory
// sX [j][PAD]: a tile of a sum's weights, its nodes i < 64 and children j0 + j: log2 of theta e^(..), NEG where there is none
__device__ __forceinline__ void weights_tile(const Sum& s, const float* theta, long b, int j0, int tid, float* sA, float* sB, float* sX) {
    const int lane = tid & 31, w = tid >> 5, i0 = 4 * (tid & 15), t0 = 4 * (tid >> 4), child = j0 + 32 * (w & 1) + lane;
    // A: a thread four ranks of four nodes (where its rows allow: else 32 ranks a warp, one at a time); B: eight ranks of a child
    auto factors = [&](int t, int r0, int c0) {                          // term t's ranks c0 .. c0 + 31, at r0 ..
        const float* const A = s.A[t] + b * s.sA[t] + c0; const float* const B = s.B[t] + b * s.sB[t] + (long)c0 * s.W[t];
        const int R = s.R[t] - c0, r4 = 4 * (lane & 7), col = child < s.N ? s.map[t] ? __ldg(s.map[t] + child) : child : -1;
        float4 a[2]; float x[8], y[8];
        if (s.wide) {
#pragma unroll
            for (int u = 0; u < 2; u++) { const int i = 4 * w + 32 * u + (lane >> 3); a[u] = r4 < R && i < s.M ? __ldg(reinterpret_cast<const float4*>(A + i * s.R[t] + r4)) : make_float4(0.f, 0.f, 0.f, 0.f); }
        } else {
#pragma unroll
            for (int u = 0; u < 8; u++) x[u] = lane < R && w + 8 * u < s.M ? __ldg(A + (w + 8 * u) * s.R[t] + lane) : 0.f;
        }
#pragma unroll
        for (int u = 0; u < 8; u++) { const int r = (w >> 1) + 4 * u; y[u] = r < R && col >= 0 ? __ldg(B + r * s.W[t] + col) : 0.f; }
        if (s.wide) {
#pragma unroll
            for (int u = 0; u < 2; u++) if (r4 < R) { float* const o = sA + (r0 + r4) * RP + 4 * w + 32 * u + (lane >> 3); o[0] = a[u].x; o[RP] = a[u].y; o[2 * RP] = a[u].z; o[3 * RP] = a[u].w; }
        } else {
#pragma unroll
            for (int u = 0; u < 8; u++) if (lane < R) sA[(r0 + lane) * RP + w + 8 * u] = x[u];
        }
#pragma unroll
        for (int u = 0; u < 8; u++) { const int r = (w >> 1) + 4 * u; if (r < R) sB[(r0 + r) * RP + 32 * (w & 1) + lane] = y[u]; }
    };
    // the tile's parameters, and its children's prior
    float p[4]; float4 th[4];
    const bool one = s.lb >= 2 && s.lc >= 2;                             // (a thread's four by four lie in one block)
    const int f = j0 + t0 < s.N && i0 < s.M ? __ldg(s.first + (i0 >> s.lb) * s.blocks + ((j0 + t0) >> s.lc)) : -1;
#pragma unroll
    for (int j = 0; j < 4; j++) p[j] = s.C && j0 + t0 + j < s.N ? __ldg(s.C + b * s.sC + j0 + t0 + j) : 0.f;
    for (int t = 0, r0 = 0; t < 2; r0 += s.R[t], t++) for (int c = 0; c < s.R[t]; c += 32) factors(t, r0 + c, c);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int c = j0 + t0 + j;
        th[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (one) {
            const float* const at = theta + f + ((c & ((1 << s.lc) - 1)) << s.lb) + (i0 & ((1 << s.lb) - 1));
            if (f < 0) {}
            else if (!(f & 3)) th[j] = __ldg(reinterpret_cast<const float4*>(at));
            else th[j] = make_float4(__ldg(at), __ldg(at + 1), __ldg(at + 2), __ldg(at + 3));
        } else {
            float y[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int g = c < s.N && i0 + i < s.M ? __ldg(s.first + ((i0 + i) >> s.lb) * s.blocks + (c >> s.lc)) : -1;
                y[i] = g < 0 ? 0.f : __ldg(theta + g + ((c & ((1 << s.lc) - 1)) << s.lb) + ((i0 + i) & ((1 << s.lb) - 1)));
            }
            th[j] = make_float4(y[0], y[1], y[2], y[3]);
        }
    }
    float v[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) v[j][i] = 0.f;
    __syncthreads();
#pragma unroll 4
    for (int r = 0; r < s.R[0] + s.R[1]; r++) {
        const float4 x = *reinterpret_cast<const float4*>(sA + r * RP + i0), y = *reinterpret_cast<const float4*>(sB + r * RP + t0);
        const float yj[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            v[j][0] = fmaf(x.x, yj[j], v[j][0]); v[j][1] = fmaf(x.y, yj[j], v[j][1]); v[j][2] = fmaf(x.z, yj[j], v[j][2]); v[j][3] = fmaf(x.w, yj[j], v[j][3]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float q[4] = {th[j].x, th[j].y, th[j].z, th[j].w};
        float x[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const bool tiny = q[i] < 0x1p-126f;                          // (a denormal, or none)
            const float y = (v[j][i] + p[j]) * LOG2E + (lg(tiny ? q[i] * 0x1p24f : q[i]) - (tiny ? 24.f : 0.f));
            x[i] = q[i] == 0.f ? NEG : y;
        }
        *reinterpret_cast<float4*>(sX + (t0 + j) * PAD + i0) = make_float4(x[0], x[1], x[2], x[3]);
    }
    __syncthreads();
}

// The tiles of `n` sums, the first `levels` of them levels': a tile a sample; then variables': K / 64 a sample
struct WeightArgs { Sum s[MOST_SUMS]; const float* theta; float* W; float* P; float* L; float* part; int K, nv, BW, BT, levels; };

// W, P [level][b][64][64]; L [b][variable][K][64], part [b][variable][K / 64][64]
__global__ void __launch_bounds__(NT) ch_weights_kernel(const WeightArgs A) {
    extern __shared__ __align__(16) float raw[];
    const int first = blockIdx.x, slots = first - A.levels * A.BW, tiles = A.K / 64;
    const int n = slots < 0 ? first / A.BW : A.levels + slots / (A.BT * tiles), x = slots < 0 ? first % A.BW : slots % (A.BT * tiles);
    const int b = slots < 0 ? x : x / tiles, tile = slots < 0 ? 0 : x % tiles;
    const Sum& s = A.s[n];
    const int tid = threadIdx.x, lane = tid & 31, i = 8 * (tid >> 5) + (lane >> 2), c = lane & 3, R = s.R[0] + s.R[1];
    float* const sX = raw; float* const sA = raw + 64 * PAD; float* const sB = sA + RP * R;
    weights_tile(s, A.theta, b, 64 * tile, tid, sA, sB, sX);
    // over the tile's children of node i, a lane a quarter of them: relative to the largest
    float y[16], m = NEG, a = 0.f;
#pragma unroll
    for (int k = 0; k < 16; k++) y[k] = sX[(4 * k + c) * PAD + i];
#pragma unroll
    for (int k = 0; k < 16; k++) m = fmaxf(m, y[k]);
    m = fmaxf(m, shx(m, 2)); m = fmaxf(m, shx(m, 1));
    m = m == NEG ? 0.f : m;
#pragma unroll
    for (int k = 0; k < 16; k++) a += ex2(y[k] - m);
    a += shx(a, 2); a += shx(a, 1);
    const float all = a == 0.f ? NEG : m + lg(a);
    if (s.id >= 0) {
        const float z = s.norm ? all : 0.f;
        const long at = ((long)s.id * A.BW + b) * 4096 + i * 64;
#pragma unroll
        for (int k = 0; k < 16; k++) { const float u = y[k] == NEG ? NEG : y[k] - z; A.W[at + 4 * k + c] = u; A.P[at + 4 * k + c] = ex2(u + UP2); }
        return;
    }
    const long at = (long)b * A.nv - 1 - s.id;
    if (c == 0) A.part[(at * tiles + tile) * 64 + i] = all;
    float* const o = A.L + (at * A.K + 64 * tile) * 64;
#pragma unroll
    for (int k = tid; k < tid + 4 * NT; k += NT) *reinterpret_cast<float4*>(o + 4 * k) = *reinterpret_cast<const float4*>(sX + (k >> 4) * PAD + 4 * (k & 15));
}

// -------------------------------------------------------------------------------------------------

struct MassArgs {
    const float* L; const float* part; float* Z; float* T; const int* so; const int* sc; const u16* rows; const int* mp; const int* mc; const int* eoff;
    int K, nv, W, E, G, own, moves, pairs, row, classes;                 // own: 1 where a sample has slots of its own; classes: C
};
struct alignas(16) Run { float m[4], a[4]; int c; };                     // some slots of one class (-1: none): their mass of four nodes
struct Mass4 {
    Acc s[4];
    __device__ __forceinline__ void clear() { s[0].clear(); s[1].clear(); s[2].clear(); s[3].clear(); }
    __device__ __forceinline__ void add(float4 v) { s[0].add(v.x); s[1].add(v.y); s[2].add(v.z); s[3].add(v.w); }
    __device__ __forceinline__ void add(const Run& o) {
        const float4 m = *reinterpret_cast<const float4*>(o.m), a = *reinterpret_cast<const float4*>(o.a);
        s[0].add(Acc{m.x, a.x}); s[1].add(Acc{m.y, a.y}); s[2].add(Acc{m.z, a.z}); s[3].add(Acc{m.w, a.w});
    }
    __device__ __forceinline__ void keep(Run& o, int c) const {
        *reinterpret_cast<float4*>(o.m) = make_float4(s[0].m, s[1].m, s[2].m, s[3].m); *reinterpret_cast<float4*>(o.a) = make_float4(s[0].a, s[1].a, s[2].a, s[3].a); o.c = c;
    }
    __device__ __forceinline__ float4 log() const { return make_float4(s[0].log(), s[1].log(), s[2].log(), s[3].log()); }
};
__host__ __device__ constexpr int stretches(int G) { return NT / (G / 4) < 64 ? NT / (G / 4) : 64; }

// The slots lie by class. A thread sums a stretch of them for four nodes, class by class: of its first and its last class there may be more
// in the stretches beside it (a stretch of one class: its first), the others are done. Then two neighbours at a time become one
__global__ void __launch_bounds__(NT) ch_masses_kernel(const MassArgs A) {                                      // CTA (G nodes, variable, b)
    extern __shared__ __align__(16) float raw[];
    const int tid = threadIdx.x, G = A.G, Q = G / 4, H = stretches(G), len = A.K / H, q = tid % Q, h = tid / Q, z0 = G * blockIdx.x, t = blockIdx.y;
    const long at = (long)blockIdx.z * A.nv + t, list = A.own ? at : t;
    int* const sO = reinterpret_cast<int*>(raw); int* const sC = sO + A.K; float* const sZ = reinterpret_cast<float*>(sC + A.K);        // [K], [K], [12 G]
    float* const sF = sZ + 12 * G; Run* const sR = reinterpret_cast<Run*>(sF + A.classes * G);                                          // [C][G], [H][2][Q]
    int* const sP = reinterpret_cast<int*>(sR + 2 * H * Q); int* const sL = sP + A.moves + 1;                                           // the live moves' first classes, their classes
    const int e0 = __ldg(A.eoff + 2 * t), n = __ldg(A.rows + list * A.row + A.W);
    if (tid < 4 * G) {                                                   // the nodes' sums over all slots, a thread a quarter of the tiles
        Acc s; s.clear();
        const float* const p = A.part + at * (A.K / 64) * 64 + z0 + (tid >> 2);
        fetch<4>(A.K / 64, tid & 3, [&](int k) { return p + k * 64; }, [&](int, float v) { s.add(v); });
        sZ[G + 2 * tid] = s.m; sZ[G + 2 * tid + 1] = s.a;
    }
    fetch_ints<NT>(A.K, tid, A.so + list * A.K, sO); fetch_ints<NT>(A.K, tid, A.sc + list * A.K, sC);
    fetch_ints<NT>(A.moves + 1, tid, A.mp + list * (A.moves + 1), sP); fetch_ints<NT>(A.pairs, tid, A.mc + list * A.pairs, sL);
    __syncthreads();
    if (tid < G) {
        Acc a; a.clear();
#pragma unroll
        for (int k = 0; k < 4; k++) a.add(Acc{sZ[G + 2 * (4 * tid + k)], sZ[G + 2 * (4 * tid + k) + 1]});
        const float z = a.log();
        A.Z[at * 64 + z0 + tid] = sZ[tid] = z == NEG ? 0.f : z;
    }
    auto done = [&](const Mass4& r, int c) { *reinterpret_cast<float4*>(sF + c * G + 4 * q) = r.log(); };
    Mass4 r;
    if (h < H) {
        Run* const out = sR + 2 * h * Q + q;
        const float4* const L = reinterpret_cast<const float4*>(A.L + at * A.K * 64 + z0) + q;
        int was = -1, runs = 0;
        r.clear(); out[0].c = out[Q].c = -1;
        for (int p = h * len; p < (h + 1) * len; p += 4) {
            int c[4]; float4 v[4];
#pragma unroll
            for (int u = 0; u < 4; u++) { c[u] = p + u < (h + 1) * len ? sC[p + u] : -1; v[u] = c[u] >= 0 ? __ldg(L + sO[p + u] * 16) : make_float4(NEG, NEG, NEG, NEG); }
#pragma unroll
            for (int u = 0; u < 4; u++) if (c[u] >= 0) {
                if (c[u] != was) {
                    if (was >= 0) { if (runs++) done(r, was); else r.keep(out[0], was); }
                    was = c[u]; r.clear();
                }
                r.add(v[u]);
            }
        }
        if (was >= 0) r.keep(out[runs ? Q : 0], was);
    }
    for (int d = 1; d < H; d *= 2) {
        __syncthreads();
        if (h >= H || h % (2 * d) || h + d >= H) continue;
        Run* const a = sR + 2 * h * Q + q; const Run* const c = sR + 2 * (h + d) * Q + q;                       // the left one's ends, the right one's
        const bool single = a[Q].c < 0, alone = c[Q].c < 0;                                                     // each of one class?
        if (c[0].c < 0) continue;
        Run* const end = single ? a : a + Q;
        if (end->c == c[0].c) {
            r.clear(); r.add(*end); r.add(c[0]);
            if (single || alone) r.keep(*end, end->c); else done(r, end->c);
            if (!alone) a[Q] = c[Q];
        } else {
            if (!single) { r.clear(); r.add(*end); done(r, end->c); }
            if (alone) a[Q] = c[0]; else { r.clear(); r.add(c[0]); done(r, c[0].c); a[Q] = c[Q]; }
        }
    }
    __syncthreads();
    if (h == 0) {
#pragma unroll
        for (int u = 0; u < 2; u++) { const Run& x = sR[u * Q + q]; if (x.c >= 0) { r.clear(); r.add(x); done(r, x.c); } }
    }
    __syncthreads();
    for (int k = tid; k < n * Q; k += NT) {
        const int e = k / Q, i = k % Q, p1 = sP[e + 1];
        const float4 z = *reinterpret_cast<const float4*>(sZ + 4 * i);
        r.clear();
        for (int c = sP[e]; c < p1; c += 4) {
            int m[4]; float4 v[4];
#pragma unroll
            for (int u = 0; u < 4; u++) m[u] = c + u < p1 ? sL[c + u] : -1;
#pragma unroll
            for (int u = 0; u < 4; u++) v[u] = m[u] >= 0 ? *reinterpret_cast<const float4*>(sF + m[u] * G + 4 * i) : make_float4(NEG, NEG, NEG, NEG);
#pragma unroll
            for (int u = 0; u < 4; u++) if (m[u] >= 0) r.add(v[u]);
        }
        const float4 y = r.log();
        *reinterpret_cast<float4*>(A.T + ((long)blockIdx.z * A.E + e0 + e) * 64 + z0 + 4 * i) = make_float4(y.x - z.x, y.y - z.y, y.z - z.z, y.w - z.w);
    }
}

// -------------------------------------------------------------------------------------------------

struct ChainArgs {
    const Level* lv; const signed char* nxt; const u16* rows;            // rows: a variable's live moves (ORDER's), [lists][row]
    const float* W; const float* P; const float* L; const float* Z; const float* T; const float* F; const int* ids; const int* ask;   // F: below, with nothing observed
    float* below; float* out; float* total; int* head;
    int NL, K, nv, C, E, B, Wc, QS, sW, sT, sF, own, words, row;         // sW, sT, sF, own: 1 where a sample has its own; Wc: columns a level is stored with
    int whole, lo, blank, near, parts;                                          // SUFFIX: from the last level to `lo` (else as the sample asks); under the record `blank` (-1: the sample's own); all rows at once in shared memory; parts: room for a product's sums in parts
    // the column a token of class c leads to from column q at variable t (-1: none that can still be accepted)
    __device__ __forceinline__ int next(int t, int q, int c) const { return __ldg(nxt + ((long)t * Wc + q) * C + c); }
    __device__ __forceinline__ long weights(long b, int l) const { return ((long)l * (sW ? B : 1) + (sW ? b : 0)) * 4096; }                 // in W and P
    __device__ __forceinline__ long table(long b, int t) const { return (sT ? b * nv : 0) + t; }
    __device__ __forceinline__ long list(long b, int t) const { return (own ? b * nv : 0) + t; }
    __device__ __forceinline__ const float2* move(long b, int e) const { return reinterpret_cast<const float2*>(T + ((sT ? b * E : 0) + e) * 64); }
    // what stands below level l's children of sample b: under a query's evidence from its last observed level up, else with nothing observed
    __device__ __forceinline__ const float2* under(long b, int l, int seen) const {
        if (l + 1 >= NL) return nullptr;
        return reinterpret_cast<const float2*>(l + 1 <= seen ? below + (b * NL + l + 1) * Wc * 64 : F + ((sF ? b * NL : 0) + l + 1) * Wc * 64);
    }
};
// What a query asks of a sample (`ask` [batch][words]): the last level with something observed (-1: none), the last one the prefix
// goes to (-1: nothing asked), the first whose `below` it needs under the evidence, the number of levels from the root on whose tokens
// are observed in a row (or that read none); then, by variable, the tokens (-1: missing) and their classes; the columns along the tokens
// in a row (-1: no string; -2: past them); the levels asked for
enum { SEEN, LAST, FROM, WALK, RECORD };

// [64][PAD], [QS][64] twice, [64][QS], [QS]; [QS + 1]; [levels]; [words]; [variables]; [QS] three times; SUFFIX: [levels + 1][4]; rows of
// live moves (one, or every variable's); [PARTS][64]: a product's sums in parts
constexpr int PARTS = 64;
struct Shared { float* P; float* X; float* Y; float* E; float* M; int* N; Level* L; int* R; int* K; int* Q; int* Q2; int* A; unsigned* S; int* V; float* G; };
__host__ __device__ __forceinline__ int message_words(int QS, int NL, int nv, int words) { return 64 * PAD + 3 * 64 * QS + QS + QS + 1 + LEVEL * NL + words + nv + 3 * QS + 4 * (NL + 1); }
__device__ __forceinline__ Shared shared(float* raw, const ChainArgs& A) {
    Shared s; int* i;
    s.P = raw; s.X = s.P + 64 * PAD; s.Y = s.X + 64 * A.QS; s.E = s.Y + 64 * A.QS; s.M = s.E + 64 * A.QS;                              // (X, Y, E on 16 bytes)
    i = reinterpret_cast<int*>(s.M + A.QS); s.N = i; i += A.QS + 1; s.L = reinterpret_cast<Level*>(i); i += LEVEL * A.NL; s.R = i; i += A.words; s.K = i; i += A.nv;
    s.Q = i; s.Q2 = i + A.QS; s.A = i + 2 * A.QS; i += 3 * A.QS; s.S = reinterpret_cast<unsigned*>(i); s.V = i + 4 * (A.NL + 1);
    s.G = raw + ((message_words(A.QS, A.NL, A.nv, A.words) + (A.near ? A.nv : 1) * (A.row / 2) + 3) & ~3);
    return s;
}
// the levels, and what is asked of a sample (`record`)
__device__ __forceinline__ void read_record(const ChainArgs& A, long record, int tid, const Shared& s) {
    fetch_ints<NM>(LEVEL * A.NL, tid, reinterpret_cast<const int*>(A.lv), reinterpret_cast<int*>(s.L));
    fetch_ints<NM>(A.words, tid, A.ask + record * A.words, s.R);
}
// the slots its tokens are at (-1: at none)
__device__ __forceinline__ void find_slots(const ChainArgs& A, long b, int tid, const Shared& s) {
    const int* const x = s.R + RECORD;
    for (int t = tid; t < A.nv; t += NM) s.K[t] = A.ids || x[t] >= A.K ? -1 : x[t];
    __syncthreads();
    if (!A.ids) return;
    const int4* const ids = reinterpret_cast<const int4*>(A.ids + A.list(b, 0) * A.K);                                                  // (four slots at a time)
    const int four = A.K / 4;
    for (int k0 = tid; k0 < A.nv * four; k0 += 8 * NM) {
        int4 u[8]; int v[8];
#pragma unroll
        for (int i = 0; i < 8; i++) { const int k = k0 + i * NM; v[i] = k < A.nv * four ? x[k / four] : -1; }
#pragma unroll
        for (int i = 0; i < 8; i++) u[i] = v[i] >= 0 ? __ldg(ids + k0 + i * NM) : make_int4(-1, -1, -1, -1);
#pragma unroll
        for (int i = 0; i < 8; i++) if (v[i] >= 0 && (u[i].x == v[i] || u[i].y == v[i] || u[i].z == v[i] || u[i].w == v[i]))
            s.K[(k0 + i * NM) / four] = 4 * ((k0 + i * NM) % four) + (u[i].x == v[i] ? 0 : u[i].y == v[i] ? 1 : u[i].z == v[i] ? 2 : 3);
    }
    __syncthreads();
}
// log2 of what variable t's token (at slot k, -1: none) weighs under every latent, for the lane's two
struct Token { float2 y, z; __device__ __forceinline__ float2 log() const { return two(y.x - z.x, y.y - z.y); } };
__device__ __forceinline__ Token token(const ChainArgs& A, long b, int t, int k, int lane) {
    const long at = A.table(b, t);
    return {k < 0 ? two(NEG, NEG) : __ldg(reinterpret_cast<const float2*>(A.L + (at * A.K + k) * 64) + lane), __ldg(reinterpret_cast<const float2*>(A.Z + at * 64) + lane)};
}

// a thread's eight of a level's weights' exponentials: P[i][j ..], i = 32 (w / 8) + lane, j = 8 (w % 8)
struct Eight { float4 a, b; };
__device__ __forceinline__ Eight eight(const ChainArgs& A, long b, int l, int w, int lane) {
    const float4* const p = reinterpret_cast<const float4*>(A.P + A.weights(b, l) + (32 * (w >> 3) + lane) * 64 + 8 * (w & 7));
    return {__ldg(p), __ldg(p + 1)};
}
// a column's values, relative to the largest: E [the index summed][columns], M
__device__ __forceinline__ void exponentials(const Shared& s, int QS, int c, int lane, float2 y) {
    const float m = wmax(fmaxf(y.x, y.y)), top = (m == NEG ? 0.f : m) - UP2;
    if (lane == 0) s.M[c] = m;
    s.E[2 * lane * QS + c] = ex2(y.x - top); s.E[(2 * lane + 1) * QS + c] = ex2(y.y - top);
}
// Y[place[c]] = X[c] times a level's weights, for the columns c < nc: UP over the children, (sum_j W[i, j] X[c][j])_i, else over the nodes
// (sum_i W[i, j] X[c][i])_j, of the others that have one (`fed`: a bit each). P: the weights' exponentials [the index summed][the other].
// `out` too, if any; no `place`: c itself. Four columns are a tile; as many warps as there are share out the index summed, if there is room
// for their sums (G)
template <bool UP>
__device__ __forceinline__ void product(const ChainArgs& A, const float* W, const Shared& s, const float* sX, float* sY, float* out, const int* place, int nc, const unsigned* fed, int tid) {
    const int lane = tid & 31, QS = A.QS, tiles = (nc + 3) >> 2;
    // the sums x of column c's nodes o .. o + 3, as logs
    auto finish = [&](int c, int o, float4 x) {
        const float m = s.M[c], z = m - 2.f * UP2;
        const unsigned some = m == NEG ? 0u : fed[o >> 5] >> (o & 31);
        const int q = place ? place[c] : c;
        float4 y = make_float4(lg(x.x) + z, lg(x.y) + z, lg(x.z) + z, lg(x.w) + z);
        y.x = some & 1u ? y.x : NEG; y.y = some & 2u ? y.y : NEG; y.z = some & 4u ? y.z : NEG; y.w = some & 8u ? y.w : NEG;
        const unsigned low = some & ((x.x < SURE) | (x.y < SURE) << 1 | (x.z < SURE) << 2 | (x.w < SURE) << 3);
        if (__builtin_expect(low != 0u, 0)) {                            // (too small to be sure of, or no term at all)
            float r[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                Acc a; a.clear();
                for (int k = 0; k < 64; k += 8) {
                    float u[8];
#pragma unroll
                    for (int j = 0; j < 8; j++) u[j] = __ldg(W + (UP ? (o + i) * 64 + k + j : (k + j) * 64 + o + i)) + sX[c * 64 + k + j];
#pragma unroll
                    for (int j = 0; j < 8; j++) a.add(u[j]);
                }
                r[i] = a.log();
            }
            y = make_float4(some & 1u ? r[0] : NEG, some & 2u ? r[1] : NEG, some & 4u ? r[2] : NEG, some & 8u ? r[3] : NEG);
        }
        *reinterpret_cast<float4*>(sY + q * 64 + o) = y;
        if (out) *reinterpret_cast<float4*>(out + (long)q * 64 + o) = y;
    };
    int lp = 0;
    while (A.parts && lp < 3 && tiles << (lp + 1) <= WARPS) lp++;
    const int o = 4 * (lane & 15), each = 32 >> lp;
    for (int i = tid >> 5; i < tiles << lp; i += WARPS) {
        const int c4 = 4 * (i >> lp), part = i & ((1 << lp) - 1), h = 32 * (lane >> 4) + each * part;
        float v[4][4];
#pragma unroll
        for (int c = 0; c < 4; c++)
#pragma unroll
            for (int j = 0; j < 4; j++) v[c][j] = 0.f;
        for (int k4 = 0; k4 < each; k4 += 4)
#pragma unroll
            for (int k = k4; k < k4 + 4; k++) {
                const float4 p = *reinterpret_cast<const float4*>(s.P + (h + k) * PAD + o), e = *reinterpret_cast<const float4*>(s.E + (h + k) * QS + c4);
                const float ec[4] = {e.x, e.y, e.z, e.w};
#pragma unroll
                for (int c = 0; c < 4; c++) { v[c][0] = fmaf(p.x, ec[c], v[c][0]); v[c][1] = fmaf(p.y, ec[c], v[c][1]); v[c][2] = fmaf(p.z, ec[c], v[c][2]); v[c][3] = fmaf(p.w, ec[c], v[c][3]); }
            }
        float u[4][4];
#pragma unroll
        for (int c = 0; c < 4; c++)
#pragma unroll
            for (int j = 0; j < 4; j++) u[c][j] = shx(v[c][j], 16);
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const float4 x = make_float4(v[c][0] + u[c][0], v[c][1] + u[c][1], v[c][2] + u[c][2], v[c][3] + u[c][3]);
            if (lane < 16 && c4 + c < nc) { if (lp) *reinterpret_cast<float4*>(s.G + ((c4 + c) << lp) * 64 + part * 64 + o) = x; else finish(c4 + c, o, x); }
        }
    }
    if (!lp) return;
    __syncthreads();
    for (int k = tid; k < 16 * nc; k += NM) {                            // a thread four nodes of a column
        const int c = k >> 4, at = 4 * (k & 15);
        const float4* const g = reinterpret_cast<const float4*>(s.G + (c << lp) * 64 + at);
        float4 x = g[0], y = g[16];
        x = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
        for (int p = 2; p < 1 << lp; p += 2) { const float4 a = g[16 * p], d = g[16 * p + 16]; x = make_float4(x.x + (a.x + d.x), x.y + (a.y + d.y), x.z + (a.z + d.z), x.w + (a.w + d.w)); }
        finish(c, at, x);
    }
}

// below[l] [columns][64] of the levels hi down to lo: what stands under a level's nodes, its columns by the boundary's, those that some
// string of the slots reaches under the evidence before it (the others: not written)
__global__ void __launch_bounds__(NM) ch_suffix_kernel(const ChainArgs A) {
    extern __shared__ __align__(16) float raw[];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, QS = A.QS;
    const long b = blockIdx.x, stored = (long)A.Wc * 64;
    const Shared s = shared(raw, A);
    read_record(A, A.blank >= 0 ? A.blank : b, tid, s);
    if (A.near) fetch_ints<NM>(A.nv * (A.row / 2), tid, reinterpret_cast<const int*>(A.rows + A.list(b, 0) * A.row), s.V);
    __syncthreads();
    const int hi = A.whole ? A.NL - 1 : s.R[SEEN], lo = A.whole ? max(A.lo, s.R[SEEN] + 1) : s.R[FROM];                                  // (whole: past the sample's own tokens)
    if (hi < lo) return;
    const int* const seen = s.R + RECORD; const int* const kind = seen + A.nv;
    if (!A.whole) find_slots(A, b, tid, s);
    // a variable's live moves: the first one of every column, each one's column << 8 | next column
    auto row = [&](int t) {
        if (A.near) return reinterpret_cast<const u16*>(s.V) + t * A.row;
        __syncthreads();
        fetch_ints<NM>(A.row / 2, tid, reinterpret_cast<const int*>(A.rows + A.list(b, t) * A.row), s.V);
        __syncthreads();
        return reinterpret_cast<const u16*>(s.V);
    };
    // the columns some string reaches, a set a boundary: S [levels + 1][3 words, their number]. Along the tokens observed in a row: one
    const int* const path = kind + A.nv;
    const int from = min(hi, s.R[WALK]), column = path[s.L[from].at];
    if (column < 0) return;
    if (tid < from) {
        const int q = path[s.L[tid].at];
#pragma unroll
        for (int j = 0; j < 3; j++) s.S[4 * tid + j] = q >> 5 == j ? 1u << (q & 31) : 0u;
        s.S[4 * tid + 3] = 1u;
    }
    if (w == 0) {                                                        // (one warp: 32 moves at a time)
        unsigned here[3];
#pragma unroll
        for (int j = 0; j < 3; j++) here[j] = column >> 5 == j ? 1u << (column & 31) : 0u;
        for (int l = from; ; l++) {
            if (lane < 4) s.S[4 * l + lane] = lane == 0 ? here[0] : lane == 1 ? here[1] : lane == 2 ? here[2] : __popc(here[0]) + __popc(here[1]) + __popc(here[2]);
            if (l > hi) break;
            const int t = s.L[l].var;
            if (t < 0) continue;
            unsigned then[3] = {0u, 0u, 0u};
            auto in = [&](int q) { return (q < 32 ? here[0] : q < 64 ? here[1] : here[2]) >> (q & 31) & 1u; };
            auto mark = [&](int n) {
#pragma unroll
                for (int j = 0; j < 3; j++) if (32 * j < A.Wc) then[j] |= __reduce_or_sync(FULL, n >= 0 && n >> 5 == j ? 1u << (n & 31) : 0u);
            };
            if (seen[t] >= 0) { for (int q = lane; q - lane < A.Wc; q += 32) mark(q < A.Wc && in(q) ? A.next(t, q, kind[t]) : -1); }
            else {
                const u16* const m = A.near ? reinterpret_cast<const u16*>(s.V) + t * A.row : A.rows + A.list(b, t) * A.row;
                const int n = m[A.Wc];
                for (int k = lane; k - lane < n; k += 32) { const int c = k < n ? m[A.Wc + 1 + k] : 0; mark(k < n && in(c >> 8) ? c & 255 : -1); }
            }
            here[0] = then[0]; here[1] = then[1]; here[2] = then[2];
        }
    }
    float2* const X = reinterpret_cast<float2*>(s.X); float2* const Y = reinterpret_cast<float2*>(s.Y);
    {                                                                    // under the last level
        const int n = s.L[hi].n1 * 32;
        const float2* const f = hi + 1 < A.NL ? reinterpret_cast<const float2*>(A.F + ((A.sF ? b * A.NL : 0) + hi + 1) * stored) : nullptr;
        for (int k = tid; k < n; k += 4 * NM) {
            float2 v[4];
#pragma unroll
            for (int u = 0; u < 4; u++) v[u] = f && k + u * NM < n ? __ldg(f + k + u * NM) : two(0.f, 0.f);
#pragma unroll
            for (int u = 0; u < 4; u++) if (k + u * NM < n) Y[k + u * NM] = v[u];
        }
    }
    Eight e = eight(A, b, hi, w, lane);
    __syncthreads();
    for (int l = hi; l >= lo; l--) {
        const Level v = s.L[l];
        const unsigned* const here = s.S + 4 * l;
        const int t = v.var, x = t >= 0 ? seen[t] : -1, n = here[3];
        const u16* const m = t >= 0 && x < 0 ? row(t) : nullptr;
        {
            const float p[8] = {e.a.x, e.a.y, e.a.z, e.a.w, e.b.x, e.b.y, e.b.z, e.b.w};
#pragma unroll
            for (int u = 0; u < 8; u++) s.P[(8 * (w & 7) + u) * PAD + 32 * (w >> 3) + lane] = p[u];
        }
        if (tid < A.Wc && here[tid >> 5] >> (tid & 31) & 1u) {
            int r = __popc(here[tid >> 5] & ((1u << (tid & 31)) - 1u));
            for (int i = 0; i < tid >> 5; i++) r += __popc(here[i]);
            s.Q[r] = tid;
        }
        if (l > lo) e = eight(A, b, l - 1, w, lane);
        __syncthreads();
        const float2 g = x >= 0 ? token(A, b, t, s.K[t], lane).log() : two(0.f, 0.f);
        const float2* const T = A.move(b, v.move) + lane;
        for (int i = w; i < ((n + 3) & ~3); i += WARPS) {                // the columns before the level's input
            float2 y = two(NEG, NEG);
            if (i < n) {
                const int q = s.Q[i];
                if (m) {
                    Acc2 a; a.clear();
                    const int m1 = m[q + 1];
                    for (int k = m[q]; k < m1; k += 4) {
                        int c[4]; float2 d[4];
#pragma unroll
                        for (int u = 0; u < 4; u++) { c[u] = k + u < m1 ? m[A.Wc + 1 + k + u] & 255 : -1; d[u] = c[u] >= 0 ? __ldg(T + (long)(k + u) * 32) : two(NEG, NEG); }
#pragma unroll
                        for (int u = 0; u < 4; u++) if (c[u] >= 0) { const float2 f = Y[c[u] * 32 + lane]; a.add(two(f.x + d[u].x, f.y + d[u].y)); }
                    }
                    y = a.log();
                } else {
                    const int c = t < 0 ? q : A.next(t, q, kind[t]);
                    if (c >= 0) { const float2 f = Y[c * 32 + lane]; y = two(f.x + g.x, f.y + g.y); }
                }
            }
            exponentials(s, QS, i, lane, y);
            X[i * 32 + lane] = y;
        }
        __syncthreads();
        const unsigned nodes[2] = {v.up < 32 ? (1u << v.up) - 1u : FULL, v.up < 33 ? 0u : v.up < 64 ? (1u << (v.up - 32)) - 1u : FULL};
        product<true>(A, A.W + A.weights(b, l), s, s.X, s.Y, A.below + (b * A.NL + l) * stored, s.Q, n, nodes, tid);
        __syncthreads();
    }
}

// out[l] [columns][64], head[l] [1 + columns]: the outsides of level l's children, the columns some string reaches (their number, then
// which), at the levels asked for; total[b]
__global__ void __launch_bounds__(NM) ch_prefix_kernel(const ChainArgs A) {
    extern __shared__ __align__(16) float raw[];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, QS = A.QS;
    const long b = blockIdx.x, stored = (long)A.Wc * 64;
    const Shared s = shared(raw, A);
    read_record(A, b, tid, s);
    __syncthreads();
    const int seen = s.R[SEEN], last = s.R[LAST];
    if (last < 0) return;
    find_slots(A, b, tid, s);
    const int* const observed = s.R + RECORD; const int* const kind = observed + A.nv; const int* const want = kind + 2 * A.nv + 1;
    float* sX = s.X; float* sY = s.Y; int* sQ = s.Q; int* sQ2 = s.Q2;
    auto nothing = [&](int l) {                                          // no string: nothing is stored from level l on
        if (tid == 0) { for (int m = l; A.head && m <= last; m++) A.head[(b * A.NL + m) * (A.Wc + 1)] = 0; A.total[b] = NEG; }
    };
    // a level's variable's live moves (SUFFIX's), if they matter
    const u16* const rows = reinterpret_cast<const u16*>(s.V);
    auto ask_row = [&](int l) { const int t = s.L[l].var; if (t >= 0 && observed[t] < 0) fetch_ints<NM>(A.row / 2, tid, reinterpret_cast<const int*>(A.rows + A.list(b, t) * A.row), s.V); };
    // Along the first tokens, observed in a row, there is one column, which the query knows. Its values are summed as exponentials relative to
    // the largest (sA, their logs sY), a warp half the nodes and eight children, the weights asked for two levels ahead: up to the outsides sX of
    // the first level past them
    const int level = min(last, s.R[WALK]), column = (kind + A.nv)[s.L[level].at];
    if (column < 0) { nothing(0); return; }
    ask_row(level);
    {
        float* const sA = s.E; float* const sH = s.E + 64; int* const sLow = s.N;                                                       // [64], [2][64], [1]
        struct Next { Eight e; Token g; };
        auto ask = [&](int l) {
            Next n{};
            if (l > level) return n;
            n.e = eight(A, b, l, w, lane);
            if (w == 0 && l < level && s.L[l].var >= 0) n.g = token(A, b, s.L[l].var, s.K[s.L[l].var], lane);
            return n;
        };
        if (tid < 64) { sY[tid] = tid ? NEG : 0.f; sA[tid] = tid ? 0.f : 0x1p56f; }                                                    // (the root)
        if (tid == 0) s.M[0] = 0.f;
        // level l by what was asked for two levels ago, in whose place the one two levels on is; whether there is a string
        auto step = [&](int l, Next& n) {
            const Level v = s.L[l];
            const float p[8] = {n.e.a.x, n.e.a.y, n.e.a.z, n.e.a.w, n.e.b.x, n.e.b.y, n.e.b.z, n.e.b.w};
            const float2 g = n.g.log();
            __syncthreads();
            const int half = w >> 3;
            const float a = sA[32 * half + lane], top = s.M[0];
            float u[8];
#pragma unroll
            for (int j = 0; j < 8; j++) u[j] = a * p[j];
            n = ask(l + 2);
            if (top == NEG) return false;
#pragma unroll
            for (int o = 16, m = 4; m; o >>= 1, m >>= 1) {               // (a lane keeps half of what it has, and adds its partner's)
                const bool high = lane & o;
                float yours[4];
#pragma unroll
                for (int j = 0; j < m; j++) yours[j] = shx(high ? u[j] : u[j + m], o);
#pragma unroll
                for (int j = 0; j < m; j++) u[j] = (high ? u[j + m] : u[j]) + yours[j];
            }
            u[0] += shx(u[0], 2); u[0] += shx(u[0], 1);
            if ((lane & 3) == 0) sH[half * 64 + 8 * (w & 7) + (lane >> 4 & 1) * 4 + (lane >> 3 & 1) * 2 + (lane >> 2 & 1)] = u[0];
            __syncthreads();
            auto on = [&](float2 x) {                                    // (warp 0) past the level's token, for the next one
                if (l == level) { reinterpret_cast<float2*>(sX)[lane] = x; return; }
                const float2 y = two(x.x + g.x, x.y + g.y);
                const float m = wmax(fmaxf(y.x, y.y)), z = (m == NEG ? 0.f : m) - UP2;
                reinterpret_cast<float2*>(sY)[lane] = y; reinterpret_cast<float2*>(sA)[lane] = two(ex2(y.x - z), ex2(y.y - z));
                if (lane == 0) s.M[0] = m;
            };
            if (w == 0) {
                const float2 h0 = reinterpret_cast<const float2*>(sH)[lane], h1 = reinterpret_cast<const float2*>(sH)[32 + lane];
                const unsigned fed = v.fed[lane >> 4] >> (2 * (lane & 15));
                const float x = h0.x + h1.x, y = h0.y + h1.y, z = top - 2.f * UP2, lx = lg(x) + z, ly = lg(y) + z;
                const bool low = __any_sync(FULL, (fed & 1u && x < SURE) || (fed & 2u && y < SURE));
                if (lane == 0) sLow[0] = low;
                if (!low) on(two(fed & 1u ? lx : NEG, fed & 2u ? ly : NEG));
            }
            __syncthreads();
            if (__builtin_expect(sLow[0], 0)) {                          // (one too small to be sure of: the level again, in logs)
                const float* const W = A.W + A.weights(b, l);
                float r[4];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    Acc c; c.clear();
                    c.add(sY[lane] + __ldg(W + lane * 64 + 4 * w + k)); c.add(sY[32 + lane] + __ldg(W + (32 + lane) * 64 + 4 * w + k));
                    r[k] = lanes_log(c, 31);
                }
                if (lane == 0) *reinterpret_cast<float4*>(sH + 4 * w) = make_float4(r[0], r[1], r[2], r[3]);
                __syncthreads();
                if (w == 0) on(reinterpret_cast<const float2*>(sH)[lane]);
            }
            return true;
        };
        Next q0 = ask(0), q1 = ask(1);
        for (int l = 0; l <= level; l += 2) {
            if (!step(l, q0)) { nothing(l); return; }
            if (l < level && !step(l + 1, q1)) { nothing(l + 1); return; }
        }
    }
    int nc = 1;
    if (tid == 0) sQ[0] = column;
    Eight e1{};
    if (level < last) e1 = eight(A, b, level + 1, w, lane);
    __syncthreads();
    for (int l = level; l <= last; l++) {
        const Level v = s.L[l];
        if (l > level) {                                                 // X = Y times the level's weights
            float* const p = s.P + (32 * (w >> 3) + lane) * PAD + 8 * (w & 7);
            *reinterpret_cast<float4*>(p) = e1.a; *reinterpret_cast<float4*>(p + 4) = e1.b;
            if (l < last) e1 = eight(A, b, l + 1, w, lane);
            ask_row(l);
            __syncthreads();
            for (int c = w; c < ((nc + 3) & ~3); c += WARPS) exponentials(s, QS, c, lane, c < nc ? reinterpret_cast<const float2*>(sY)[c * 32 + lane] : two(NEG, NEG));
            __syncthreads();
            product<false>(A, A.W + A.weights(b, l), s, sY, sX, nullptr, nullptr, nc, v.fed, tid);
            __syncthreads();
        }
        const float2* const X = reinterpret_cast<const float2*>(sX); float2* const Y = reinterpret_cast<float2*>(sY);
        if (A.out && want[l]) {
            float2* const o = reinterpret_cast<float2*>(A.out + (b * A.NL + l) * stored); int* const h = A.head + (b * A.NL + l) * (A.Wc + 1);
            for (int k = tid; k < nc * 32; k += NM) o[k] = X[k];
            if (tid < nc) h[1 + tid] = sQ[tid];
            if (tid == 0) h[0] = nc;
        }
        const int t = v.var, x = t >= 0 ? observed[t] : -1;
        const float2 here = x >= 0 ? token(A, b, t, s.K[t], lane).log() : two(0.f, 0.f);
        auto after = [&](int q) { return t < 0 ? q : A.next(t, q, kind[t]); };                                                          // the column past no token, or an observed one
        const float2* const T = A.move(b, v.move) + lane;
        if (l == last) {                                                 // p(evidence, constraint), here: the outsides times what is under them
            const float2* const f = A.under(b, l, seen);
            Acc a; a.clear();
            for (int i = nc == 1 ? 0 : w; i < nc; i += WARPS) {          // (one column: its moves over the warps)
                const float2 y = X[i * 32 + lane];
                if (t < 0 || x >= 0) {
                    const int n = nc == 1 && w ? -1 : after(sQ[i]);
                    if (n >= 0) { const float2 u = f ? __ldg(f + (long)n * 32 + lane) : two(0.f, 0.f); a.add(y.x + u.x + here.x); a.add(y.y + u.y + here.y); }
                    continue;
                }
                const int m1 = rows[sQ[i] + 1], step = nc == 1 ? WARPS : 1;
                for (int k = rows[sQ[i]] + (nc == 1 ? w : 0); k < m1; k += 4 * step) {
                    float2 g[4], u[4];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const bool on = k + j * step < m1;
                        const int n = on ? rows[A.Wc + 1 + k + j * step] & 255 : 0;
                        g[j] = on ? __ldg(T + (long)(k + j * step) * 32) : two(NEG, NEG); u[j] = on && f ? __ldg(f + (long)n * 32 + lane) : two(0.f, 0.f);
                    }
#pragma unroll
                    for (int j = 0; j < 4; j++) if (k + j * step < m1) { a.add(y.x + u[j].x + g[j].x); a.add(y.y + u[j].y + g[j].y); }
                }
            }
            const float r = lanes_log(a, 31);
            if (lane == 0) s.E[w] = r;
            __syncthreads();
            if (w == 0) {                                                // (a lane a warp's)
                Acc all; all.clear(); all.add(lane < WARPS ? s.E[lane] : NEG);
                const float y = lanes_log(all, 31);
                if (lane == 0) A.total[b] = y;
            }
            return;
        }
        // the outsides of the next level's nodes, at the columns the next boundary's
        if (t < 0) { float* const u = sX; sX = sY; sY = u; continue; }
        const int moves = x < 0 ? rows[A.Wc] : 0;
        if (tid < nc) s.N[tid] = x >= 0 ? after(sQ[tid]) : 0;            // an old column's next one, past the token
        if (tid < v.nc) s.A[tid] = -1;
        if (tid < v.n1) s.M[tid] = 0.f;
        __syncthreads();
        if (tid < nc) s.A[sQ[tid]] = tid;                                // a column's place among the old ones
        __syncthreads();
        if (x >= 0) { if (tid < nc && s.N[tid] >= 0) s.M[s.N[tid]] = 1.f; }
        else for (int k = tid; k < moves; k += NM) { const int c = rows[A.Wc + 1 + k]; if (s.A[c >> 8] >= 0) s.M[c & 255] = 1.f; }
        __syncthreads();
        int place = 0, all = 0;
        for (int i = 0; i < v.n1; i++) { const int f = s.M[i] > 0.f; all += f; if (i < tid) place += f; }
        if (tid < v.n1 && s.M[tid] > 0.f) sQ2[place] = tid;
        __syncthreads();
        for (int i = w; i < all; i += WARPS) {
            const int q = sQ2[i];
            Acc2 a; a.clear();
            if (x >= 0) { for (int j = 0; j < nc; j++) if (s.N[j] == q) a.add(X[j * 32 + lane]); }
            else for (int k0 = 0; k0 < moves; k0 += 32) {
                const int c = k0 + lane < moves ? rows[A.Wc + 1 + k0 + lane] : 0;
                for (unsigned on = __ballot_sync(FULL, k0 + lane < moves && (c & 255) == q && s.A[c >> 8] >= 0); on; on &= on - 1u) {
                    const int k = k0 + __ffs(on) - 1;
                    const float2 y = X[s.A[rows[A.Wc + 1 + k] >> 8] * 32 + lane], g = __ldg(T + (long)k * 32);
                    a.add(two(y.x + g.x, y.y + g.y));
                }
            }
            const float2 y = a.log();
            Y[i * 32 + lane] = two(y.x + here.x, y.y + here.y);
        }
        __syncthreads();                                                 // (the next level's moves take these ones' place)
        { int* const u = sQ; sQ = sQ2; sQ2 = u; }
        nc = all;
        if (nc == 0) { nothing(l + 1); return; }
    }
}

// -------------------------------------------------------------------------------------------------

// rows [targets][4]: the sample, the level, the variable, the last level with something observed. q [targets][V], or by candidate:
// cand (or wide, of 64 bits) + sample c[0] + variable c[1] + number c[2]
struct ScoreArgs { ChainArgs c; const int* so; const int* sc; const int* st; const int* token_class; const int* rows; float* q; const int* cand; const long long* wide; long step[3]; int KC, V, tiles, listed; };

__global__ void __launch_bounds__(NT) ch_scores_kernel(const ScoreArgs S) {                                      // CTA tiles x target + SC slots or candidates
    const ChainArgs& A = S.c;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    constexpr int EACH = SC / (NT / 32);                                 // slots a warp
    const long r = blockIdx.x / S.tiles;
    const int4 row = __ldg(reinterpret_cast<const int4*>(S.rows) + r);
    const long b = row.x; const int l = row.y, t = row.z;
    const long at = A.table(b, t), list = A.list(b, t) * A.K;
    const int* const h = A.head + (b * A.NL + l) * (A.Wc + 1); const float2* const o = reinterpret_cast<const float2*>(A.out + (b * A.NL + l) * A.Wc * 64) + lane;
    const float2* const f = A.under(b, l, row.w);
    const int* const so = S.so + list; const int* const sc = S.sc + list; const int* const st = S.st + list;
    // a lane a slot (four the same): by class, so that one's neighbours mostly lead to the same column
    const int p = SC * (blockIdx.x % S.tiles) + EACH * w + (lane & (EACH - 1));
    const bool on = p < A.K;
    const int nc = __ldg(h), q0 = __ldg(h + 1);
    const float total = __ldg(A.total + b);
    const float2 z = __ldg(reinterpret_cast<const float2*>(A.Z + at * 64) + lane), first = __ldg(o);                                       // (first: the outsides at the first column)
    int slot = on ? __ldg(so + p) : -1, cls = on ? __ldg(sc + p) : -1, token = on ? __ldg(st + p) : -1, to = S.listed ? slot : p;
    if (S.cand || S.wide) {
        long long v = -1;
        if (to >= 0 && to < S.KC) { const long k = b * S.step[0] + t * S.step[1] + to * S.step[2]; v = S.wide ? __ldg(S.wide + k) : __ldg(S.cand + k); } else to = -1;
        if (v < 0 || v >= S.V) cls = -1;
        else if (!S.listed || token != v || cls < 0) {                   // (not the slot's own token: looked for)
            token = (int)v; cls = __ldg(S.token_class + token);
            int lo = 0;
            for (int n = SLOTS / 2; n; n >>= 1) {                        // (the slots before it in the order)
                const int m = lo + n - 1;
                if (m < A.K) { const int c = __ldg(sc + m), u = __ldg(st + m); if (c >= 0 && (c < cls || (c == cls && u < token))) lo += n; }
            }
            if (lo < A.K && __ldg(sc + lo) == cls && __ldg(st + lo) == token) slot = __ldg(so + lo); else cls = -1;
        }
    } else to = cls >= 0 ? token : -1;
    const float* const L = A.L + at * A.K * 64;
    const int col = nc == 1 && cls >= 0 ? A.next(t, q0, cls) : -1;       // (the target's one column: where the slot's token leads)
    float2 d = two(NEG, NEG);                                            // the outsides times what is below, of the class at hand
    int was = -1;
#pragma unroll
    for (int j0 = 0; j0 < EACH; j0 += 4) {
        int c[4], k[4], n[4], where[4]; float2 x[4], u[4]; float m[4], a[4];
#pragma unroll
        for (int j = 0; j < 4; j++) { c[j] = __shfl_sync(FULL, cls, j0 + j); k[j] = __shfl_sync(FULL, slot, j0 + j); n[j] = __shfl_sync(FULL, col, j0 + j); where[j] = __shfl_sync(FULL, to, j0 + j); }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            x[j] = c[j] >= 0 ? __ldg(reinterpret_cast<const float2*>(L + (long)k[j] * 64) + lane) : two(NEG, NEG);
            u[j] = n[j] < 0 ? two(NEG, NEG) : f ? __ldg(f + (long)n[j] * 32 + lane) : two(0.f, 0.f);
        }
        if (nc > 1) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                if (c[j] >= 0 && c[j] != was) {
                    Acc2 r; r.clear();
                    was = c[j];
#pragma unroll 1
                    for (int i0 = 0; i0 < nc; i0 += 4) {
                        int q[4]; float2 y[4], e[4];
#pragma unroll
                        for (int i = 0; i < 4; i++) { q[i] = i0 + i < nc ? __ldg(h + 1 + i0 + i) : -1; y[i] = q[i] >= 0 ? __ldg(o + (long)(i0 + i) * 32) : two(NEG, NEG); }
#pragma unroll
                        for (int i = 0; i < 4; i++) if (q[i] >= 0) q[i] = A.next(t, q[i], was);
#pragma unroll
                        for (int i = 0; i < 4; i++) e[i] = q[i] < 0 ? two(NEG, NEG) : f ? __ldg(f + (long)q[i] * 32 + lane) : two(0.f, 0.f);
#pragma unroll
                        for (int i = 0; i < 4; i++) if (q[i] >= 0) r.add(two(y[i].x + e[i].x, y[i].y + e[i].y));
                    }
                    d = r.log();
                }
                u[j] = d;
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 g = nc == 1 ? first : two(0.f, 0.f);
            u[j] = two(u[j].x + g.x + x[j].x - z.x, u[j].y + g.y + x[j].y - z.y);
            m[j] = fmaxf(u[j].x, u[j].y);
        }
#pragma unroll
        for (int j = 0; j < 4; j++) { m[j] = wmax(m[j]); m[j] = m[j] == NEG ? 0.f : m[j]; }
#pragma unroll
        for (int j = 0; j < 4; j++) a[j] = ex2(u[j].x - m[j]) + ex2(u[j].y - m[j]);
#pragma unroll
        for (int i = 16; i; i >>= 1) {
            float y[4];
#pragma unroll
            for (int j = 0; j < 4; j++) y[j] = shx(a[j], i);
#pragma unroll
            for (int j = 0; j < 4; j++) a[j] += y[j];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float y = m[j] + lg(a[j]) - total;
            if (lane == 0 && where[j] >= 0) S.q[r * (S.cand || S.wide ? S.KC : S.V) + where[j]] = c[j] < 0 || total == NEG || a[j] == 0.f ? NEG : y * LN2;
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
int device_int(cudaDeviceAttr a) { int v = 0; cudaDeviceGetAttribute(&v, a, c10::cuda::current_device()); return v; }

// a sum: where its parameters' blocks begin and their size, its terms (a rank, its B's columns, every child's or none), its nodes and children, and
// which of the session's tensors are its (copies may share theirs)
struct Spec { torch::Tensor first; int block, ch_block; std::vector<std::tuple<int, int, torch::Tensor>> terms; bool prior; int M, N, place; };
using Tensors = std::vector<torch::Tensor>;

int column_stride(int W) { return ((W + 3) & ~3) + 4; }
int row_shorts(int W, int moves) { return (W + 1 + moves + 1) & ~1; }
int mass_bytes(int C, int K, int G, int moves, int pairs) { return 4 * (2 * K + 12 * G + C * G + moves + 1 + pairs) + (int)sizeof(Run) * 2 * stretches(G) * (G / 4); }
int record_words(int nv, int NL) { return RECORD + 3 * nv + 1 + NL; }

struct Session;
struct Chain : std::enable_shared_from_this<Chain> {
    std::vector<Spec> levels, tables;
    torch::Tensor lv, nxt, eoff, cptr, clist, fmove, fcol, token_class, leaf, flags;
    std::vector<int> level_of, var_of, kind;                             // on the host: a variable's level, a level's variable, a token's class
    std::vector<int8_t> after;                                           // nxt
    int NL, nv, W, C, V, K, given_K, E, places = 0, most, sms, moves, pairs;                                                                // moves, pairs: a variable's most, theirs with their classes

    // the nodes a CTA of MASSES takes: few where there is room for many of them, 0 where the device has no room for four
    static int group(int C, int K, int moves, int pairs, int most, bool few) { for (int G : {64, 32, 16, 8, 4}) if ((!few || G <= 16) && mass_bytes(C, K, G, moves, pairs) <= most) return G; return 0; }
    // whether the device's shared memory holds what the kernels need
    static bool fits(int W, int C, int K, int NL, int nv, int rank, int moves, int pairs) {
        const int most = device_int(cudaDevAttrMaxSharedMemoryPerBlockOptin);
        return W <= QW && K <= SLOTS && group(C, K, moves, pairs, most, false) && 4 * (message_words(column_stride(W), NL, nv, record_words(nv, NL)) + row_shorts(W, moves) / 2 + 4) <= most &&
            4 * (64 * PAD + 2 * RP * rank) <= most && 4 * order_words(C, moves, pairs) <= most;
    }

    // a sum's tensors, or false where the kernels cannot read them in place
    static bool sum(const Spec& s, const Tensors* t, int64_t batch, Sum& o) {
        o = Sum{}; o.M = s.M; o.N = s.N; o.first = rd<int>(s.first); o.blocks = s.first.size(1); o.lb = __builtin_ctz(s.block); o.lc = __builtin_ctz(s.ch_block);
        if (!t) return true;
        if (t->size() != 2 * s.terms.size() + (s.prior ? 1 : 0)) return false;
        o.norm = 1;
        auto good = [&](const torch::Tensor& x, std::initializer_list<int64_t> shape, int& step) {                       // (a sample's together)
            if (x.scalar_type() != torch::kFloat || x.device() != s.first.device() || x.dim() != (int64_t)shape.size() + 1 || (x.size(0) != batch && x.size(0) != 1)) return false;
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
            if (!good((*t)[2 * k], {s.M, R}, o.sA[k]) || !good((*t)[2 * k + 1], {R, cols}, o.sB[k])) return false;
            o.A[k] = rd<float>((*t)[2 * k]); o.B[k] = rd<float>((*t)[2 * k + 1]); o.map[k] = rd<int>(map); o.R[k] = R; o.W[k] = cols;
        }
        if (s.prior) { if (!good(t->back(), {s.N}, o.sC)) return false; o.C = rd<float>(t->back()); }
        o.wide = 1;
        for (int k = 0; k < 2; k++) o.wide = o.wide && !(o.R[k] & 3) && !(o.sA[k] & 3) && !(reinterpret_cast<uintptr_t>(o.A[k]) & 15);
        return true;
    }
    std::shared_ptr<Session> open(std::vector<std::pair<int, Tensors>> given, torch::Tensor tokens, const torch::Tensor& probs) const;
};

// A decoder's session: the tensors it was given; from them and the parameters, at its first query, the weights and the tables; and what
// stands under the levels with nothing observed, from the lowest level a query has asked about on
struct Session {
    std::shared_ptr<const Chain> c;
    std::vector<std::pair<int, Tensors>> given;
    std::vector<Sum> sums;
    torch::Tensor ids, so, sc, st, rows, mp, mc, Wt, Pt, L, part, Z, T, F;
    int64_t batch = 1;
    int BW = 1, BT = 1, BF = 1, low = 0;                                 // F is made from level `low` on ..
    std::vector<int> base;                                               // .. under these tokens (-1: missing) of every sample (none: of nothing)
    bool own = false, begun = false;

    ChainArgs args() const {
        ChainArgs A{};
        A.lv = reinterpret_cast<const Level*>(rd<int>(c->lv)); A.nxt = reinterpret_cast<const signed char*>(rd<int8_t>(c->nxt)); A.rows = reinterpret_cast<const u16*>(rd<int16_t>(rows));
        A.W = rd<float>(Wt); A.P = rd<float>(Pt); A.L = rd<float>(L); A.Z = rd<float>(Z); A.T = rd<float>(T); A.F = rd<float>(F); A.ids = rd<int>(ids);
        A.NL = c->NL; A.K = c->K; A.nv = c->nv; A.C = c->C; A.E = c->E; A.B = BW; A.Wc = c->W; A.QS = column_stride(c->W); A.sW = BW > 1; A.sT = BT > 1; A.sF = BF > 1; A.own = own;
        A.row = row_shorts(c->W, c->moves); A.blank = -1;
        return A;
    }
    int smem(const ChainArgs& A) const { return 4 * (message_words(A.QS, c->NL, c->nv, A.words) + A.row / 2); }
    // with all rows of live moves in shared memory where there is room, and room for products in parts
    template <class Kernel> void messages(Kernel* kernel, ChainArgs A, int samples, bool all) const {
        int bytes = smem(A) + 16;
        if (all && bytes + 2 * A.row * (c->nv - 1) <= c->most) { A.near = 1; bytes += 2 * A.row * (c->nv - 1); }
        if (bytes + 4 * PARTS * 64 <= c->most) { A.parts = 1; bytes += 4 * PARTS * 64; }
        launch(kernel, bytes, dim3(samples), NM, A);
    }

    void begin(const torch::Tensor& theta) {
        if (begun) return;
        const Chain& s = *c;
        const auto f = theta.options().dtype(torch::kFloat);
        auto apart = [](const Sum& x) { return x.sA[0] || x.sA[1] || x.sB[0] || x.sB[1] || x.sC; };
        int64_t bw = 1, bt = own ? ids.size(0) : 1;
        int rank = 1;
        for (const Sum& x : sums) { if (apart(x)) (x.id < 0 ? bt : bw) = batch; rank = std::max(rank, x.R[0] + x.R[1]); }
        BW = bw; BT = bt; BF = std::max(BW, BT);
        Wt = torch::empty({s.NL, BW, 64, 64}, f); Pt = torch::empty({s.NL, BW, 64, 64}, f); L = torch::empty({BT, s.nv, s.K, 64}, f); part = torch::empty({BT, s.nv, s.K / 64, 64}, f);
        Z = torch::empty({BT, s.nv, 64}, f); T = torch::empty({BT, s.E, 64}, f); F = torch::empty({BF, s.NL, s.W, 64}, f);
        WeightArgs a{}; a.theta = rd<float>(theta); a.W = Wt.data_ptr<float>(); a.P = Pt.data_ptr<float>(); a.L = L.data_ptr<float>(); a.part = part.data_ptr<float>(); a.K = s.K; a.nv = s.nv; a.BW = BW; a.BT = BT;
        for (size_t k = 0; k < sums.size(); k += MOST_SUMS) {
            const int n = std::min<size_t>(sums.size() - k, MOST_SUMS);
            std::copy(sums.begin() + k, sums.begin() + k + n, a.s);
            a.levels = std::min<int64_t>(std::max<int64_t>((int64_t)s.levels.size() - (int64_t)k, 0), n);
            const int64_t tiles = (int64_t)a.levels * BW + (int64_t)(n - a.levels) * BT * (s.K / 64);
            TORCH_CHECK(tiles < (1ll << 31), "chain: too many samples");
            launch(ch_weights_kernel, 4 * (64 * PAD + 2 * RP * rank), dim3(tiles), NT, a);
        }
        const int G = Chain::group(s.C, s.K, s.moves, s.pairs, s.most, (int64_t)BT * s.nv <= s.sms / 2);
        MassArgs m{rd<float>(L), rd<float>(part), Z.data_ptr<float>(), T.data_ptr<float>(), rd<int>(so), rd<int>(sc), reinterpret_cast<const u16*>(rd<int16_t>(rows)), rd<int>(mp), rd<int>(mc), rd<int>(s.eoff),
                   s.K, s.nv, s.W, s.E, G, own, s.moves, s.pairs, row_shorts(s.W, s.moves), s.C};
        launch(ch_masses_kernel, mass_bytes(s.C, s.K, G, s.moves, s.pairs), dim3(64 / G, s.nv, BT), NT, m);
        low = s.NL; begun = true;
    }
    // F from level `lo` on, for the batch whose records (`A.ask`) these are, their tokens `x` [batch][variables]: of the columns that strings with
    // the tokens it was made under reach. A query with more of them needs no other; one with others: made again, of all columns
    void reach(ChainArgs A, int lo, const std::vector<int>& x) {
        if (lo >= A.NL) return;
        bool enough = lo >= low && (base.empty() || base.size() == x.size());
        for (size_t i = 0; enough && i < base.size(); i++) enough = base[i] < 0 || base[i] == x[i];
        if (enough) return;
        const bool first = low == A.NL && (BF > 1 || (int64_t)x.size() == A.nv);
        if (first) { base = x; A.blank = -1; low = lo; } else { base.clear(); low = 1; }
        A.below = F.data_ptr<float>(); A.whole = 1; A.lo = low;
        messages(ch_suffix_kernel, A, BF, true);
    }

    // The evidence of a batch (tokens [batch][variables], which are missing, on the host) and the positions asked for (a marginal: none);
    // candidates [batch, variables, k] or none -> (log2 p(evidence, constraint) [batch], the targets' natural logs [targets, V or k], the
    // targets' samples [targets])
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> query(const torch::Tensor& theta, const pybind11::array_t<int64_t, pybind11::array::c_style | pybind11::array::forcecast>& data,
                                                                  const pybind11::array_t<bool, pybind11::array::c_style | pybind11::array::forcecast>& missing,
                                                                  const pybind11::array_t<bool, pybind11::array::c_style | pybind11::array::forcecast>& asked, torch::Tensor cand) {
        const Chain& s = *c;
        const int64_t B = data.shape(0), n = s.nv;
        const bool rows = asked.size() > 0;
        const int64_t* x = data.data(); const bool* miss = missing.data(); const bool* ask = rows ? asked.data() : nullptr;
        int64_t M = 0;
        if (rows) for (int64_t i = 0; i < B * n; i++) M += ask[i];
        const int words = record_words(n, rows ? s.NL : 0);
        const int64_t at = ((B + 1) * words + 3) & ~3ll;                 // (a record more: of nothing)
        torch::Tensor host = at::empty({at + 4 * M}, at::TensorOptions(at::kInt).pinned_memory(true));
        int* const all = host.data_ptr<int>(); int* row = all + at;
        std::vector<int> tokens(B * n);
        int need = s.NL;                                                 // the lowest level whose F is read
        bool below = false;                                              // something observed past a sample's first target?
        for (int64_t b = 0; b < B; b++, x += n, miss += n, ask += rows ? n : 0) {
            int* const r = all + b * words; int* const token = r + RECORD; int* const kind = token + n; int* const path = kind + n; int* const want = path + n + 1;
            int seen = -1, first = s.NL, last = -1, q = 0;
            if (rows) std::fill(want, want + s.NL, 0);
            path[0] = 0;
            for (int64_t t = 0; t < n; t++) {
                token[t] = -1; kind[t] = 0; path[t + 1] = -2;
                if (!miss[t]) {
                    const int64_t v = x[t] < 0 ? x[t] + s.V : x[t];      // (a negative one counts from the end, as an index does)
                    if (v < 0 || v >= s.V) throw pybind11::index_error("Token " + std::to_string(x[t]) + " is not in the vocabulary of " + std::to_string(s.V) + " tokens.");
                    token[t] = v; kind[t] = s.kind[v]; seen = s.level_of[t];
                    if (path[t] >= 0) path[t + 1] = q = s.after[(t * s.W + q) * s.C + kind[t]];
                }
                if (rows && ask[t]) {
                    const int l = s.level_of[t];
                    first = std::min(first, l); last = l; want[l] = 1;
                    row[0] = b; row[1] = l; row[2] = t; row += 4;
                }
            }
            if (!rows) first = last = std::max(seen, 0);
            for (int* i = row - 4; rows && i >= all + at && i[0] == b; i -= 4) i[3] = seen;
            r[SEEN] = seen; r[LAST] = last; r[FROM] = first + 1;
            int walk = 0;                                                // the levels along the first tokens
            for (; walk < s.NL; walk++) { const int v = s.var_of[walk]; if (v >= 0 && path[v + 1] < -1) break; }
            r[WALK] = std::min(walk, s.NL - 1);
            std::copy(token, token + n, tokens.data() + b * n);
            if (last < 0) continue;
            need = std::min(need, std::max(seen, first) + 1);
            below = below || seen > first;
        }
        std::fill(all + B * words, all + at, 0);
        all[B * words + SEEN] = -1; all[B * words + WALK] = std::min(s.level_of[0], s.NL - 1);
        std::fill(all + B * words + RECORD, all + B * words + RECORD + n, -1);
        std::fill(all + B * words + RECORD + 2 * n + 1, all + B * words + RECORD + 3 * n + 1, -2);
        c10::cuda::CUDAGuard guard(theta.device());
        const auto f = theta.options().dtype(torch::kFloat);
        const torch::Tensor dev = host.to(theta.device(), torch::kInt, true);
        begin(theta);
        ChainArgs A = args();
        A.ask = rd<int>(dev); A.words = words; A.blank = B;
        reach(A, need, tokens);
        A.blank = -1;
        torch::Tensor total = torch::empty({B}, f), under, out, head, q, which;
        if (below) {
            under = torch::empty({B, s.NL, s.W, 64}, f);
            A.below = under.data_ptr<float>();
            messages(ch_suffix_kernel, A, B, true);
        }
        A.total = total.data_ptr<float>();
        if (rows) {
            out = torch::empty({B, s.NL, s.W, 64}, f); head = torch::empty({B, s.NL, s.W + 1}, f.dtype(torch::kInt));
            A.out = out.data_ptr<float>(); A.head = head.data_ptr<int>();
        }
        messages(ch_prefix_kernel, A, B, false);
        if (!rows) return {total, q, which};
        ScoreArgs S{A, rd<int>(so), rd<int>(sc), rd<int>(st), rd<int>(s.token_class), rd<int>(dev) + at};
        S.V = s.V; S.listed = 1; S.KC = s.K;
        if (has(cand)) {
            if (cand.scalar_type() != torch::kInt && cand.scalar_type() != torch::kLong) cand = cand.to(torch::kInt);
            cand = cand.to(theta.device());
            S.cand = cand.scalar_type() == torch::kInt ? rd<int>(cand) : nullptr; S.wide = S.cand ? nullptr : reinterpret_cast<const long long*>(rd<int64_t>(cand));
            for (int d = 0; d < 3; d++) S.step[d] = cand.stride(d);
            S.KC = cand.size(2); S.listed = S.KC <= s.K && S.KC > s.K - 64;
            q = torch::empty({M, S.KC}, f);
        } else q = torch::full({M, s.V}, NEG, f);
        S.q = q.data_ptr<float>(); S.tiles = ((S.listed ? s.K : S.KC) + SC - 1) / SC;
        TORCH_CHECK(M * S.tiles < (1ll << 31), "chain: too many targets");
        launch(ch_scores_kernel, 0, dim3(M * S.tiles), NT, S);
        which = dev.narrow(0, at, 4 * M).view({M, 4}).select(1, 0);
        return {total, q, which};
    }
};

// A session on `given` (a place: its tensors) and the slots' tokens [1 or batch, variables, slots] (none: the slots are the tokens), or none
// where the kernels cannot read them: other shapes, types or layouts, tokens that are not distinct ones of the vocabulary, input nodes `probs`
// that are not certain of their own numbers
std::shared_ptr<Session> Chain::open(std::vector<std::pair<int, Tensors>> given, torch::Tensor tokens, const torch::Tensor& probs) const {
    auto s = std::make_shared<Session>();
    s->c = shared_from_this(); s->given = std::move(given);
    std::vector<const Tensors*> of(places, nullptr);
    for (const auto& [p, t] : s->given) {
        if (p < 0 || p >= places || of[p] || t.empty()) return nullptr;
        of[p] = &t;
        for (const auto& x : t) { if (x.dim() < 2) return nullptr; s->batch = std::max(s->batch, x.size(0)); }
    }
    s->sums.resize(levels.size() + tables.size());
    for (size_t k = 0; k < s->sums.size(); k++) {
        const bool level = k < levels.size();
        const Spec& spec = level ? levels[k] : tables[k - levels.size()];
        if (!sum(spec, of[spec.place], s->batch, s->sums[k])) return nullptr;
        s->sums[k].id = level ? (int)k : -1 - (int)(k - levels.size());
    }
    const auto dev = token_class.device();
    if (probs.scalar_type() != torch::kFloat || probs.device() != dev) return nullptr;
    c10::cuda::CUDAGuard guard(dev);
    if (has(tokens)) {
        if (tokens.dim() != 3 || tokens.size(1) != nv || tokens.size(2) != given_K || tokens.device() != dev || (tokens.scalar_type() != torch::kInt && tokens.scalar_type() != torch::kLong) ||
            (tokens.size(0) != 1 && tokens.size(0) != s->batch && s->batch != 1)) return nullptr;
        tokens = tokens.to(torch::kInt);
        s->ids = (K == given_K ? tokens : at::constant_pad_nd(tokens, {0, K - given_K}, -1)).contiguous();
        if (reinterpret_cast<uintptr_t>(s->ids.data_ptr<int>()) & 15) s->ids = s->ids.clone();                                                       // (read four at a time)
        s->own = tokens.size(0) > 1;
    } else if (V != given_K) return nullptr;
    const int64_t lists = (s->own ? s->ids.size(0) : 1) * nv;
    const auto i = token_class.options();
    s->so = torch::empty({lists, K}, i); s->sc = torch::empty({lists, K}, i); s->st = torch::empty({lists, K}, i);
    s->rows = torch::empty({lists, row_shorts(W, moves)}, i.dtype(torch::kShort)); s->mp = torch::empty({lists, moves + 1}, i); s->mc = torch::empty({lists, pairs}, i);
    volatile int* const bad = flags.data_ptr<int>();
    bad[0] = bad[1] = 0;
    OrderArgs a{rd<int>(s->ids), rd<int>(token_class), rd<int>(eoff), rd<int>(cptr), rd<int>(clist), rd<int>(fmove), rd<int>(fcol), rd<float>(probs), rd<int>(leaf),
                s->so.data_ptr<int>(), s->sc.data_ptr<int>(), s->st.data_ptr<int>(), reinterpret_cast<u16*>(s->rows.data_ptr<int16_t>()), s->mp.data_ptr<int>(), s->mc.data_ptr<int>(), flags.data_ptr<int>(),
                K, V, C, W, given_K, nv, (int)lists, moves, pairs, row_shorts(W, moves)};
    launch(ch_order_kernel, 4 * order_words(C, moves, pairs), dim3(lists + leaf.numel()), NM, a);
    TORCH_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream()) == cudaSuccess, "chain: ", cudaGetErrorString(cudaGetLastError()));
    return bad[0] || bad[1] ? nullptr : s;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    namespace py = pybind11;
    m.attr("COLUMNS") = (int)QW;
    m.def("fits", &Chain::fits);
    py::class_<Spec>(m, "Sum").def(py::init([](torch::Tensor first, int block, int ch_block, std::vector<std::tuple<int, int, torch::Tensor>> terms, bool prior, int M, int N, int place) { return Spec{first, block, ch_block, terms, prior, M, N, place}; }));
    py::class_<Session, std::shared_ptr<Session>>(m, "Session").def("query", &Session::query)
        .def("forget", [](Session& s) { s.begun = false; s.base.clear(); s.Wt = s.Pt = s.L = s.part = s.Z = s.T = s.F = torch::Tensor(); })
        .def_property_readonly("batch", [](const Session& s) { return std::max<int64_t>(s.batch, s.own ? s.ids.size(0) : 1); });
    py::class_<Chain, std::shared_ptr<Chain>>(m, "Chain")
        .def(py::init([](std::vector<Spec> levels, std::vector<Spec> tables, std::vector<torch::Tensor> t, int V, int K) {
            auto c = std::make_shared<Chain>();
            c->levels = std::move(levels); c->tables = std::move(tables); c->NL = c->levels.size(); c->nv = c->tables.size(); c->V = V; c->K = (K + 63) / 64 * 64; c->given_K = K;
            for (const auto* g : {&c->levels, &c->tables}) for (const Spec& s : *g) c->places = std::max(c->places, s.place + 1);
            torch::Tensor* const to[] = {&c->lv, &c->nxt, &c->eoff, &c->cptr, &c->clist, &c->fmove, &c->fcol, &c->token_class, &c->leaf};
            TORCH_CHECK(t.size() == std::size(to), "chain: its tables");
            const auto dev = c->levels[0].first.device();
            for (auto& x : t) x = x.contiguous();                                                                                                 // (they come from the host)
            for (size_t k = 0; k < t.size(); k++) *to[k] = t[k].to(dev);
            const Level* const lv = reinterpret_cast<const Level*>(t[0].data_ptr<int>()); const int* const o = t[2].data_ptr<int>();                // o [variables + 1][2]: the first move, the first of their classes
            for (int l = 0; l < c->NL; l++) { c->var_of.push_back(lv[l].var); if (lv[l].var >= 0) c->level_of.push_back(l); }
            c->kind.assign(t[7].data_ptr<int>(), t[7].data_ptr<int>() + t[7].numel());
            c->after.assign(t[1].data_ptr<int8_t>(), t[1].data_ptr<int8_t>() + t[1].numel());
            c->W = t[1].size(1); c->C = t[1].size(2); c->E = t[5].numel(); c->moves = c->pairs = 0;
            for (int v = 0; v < c->nv; v++) { c->moves = std::max(c->moves, o[2 * v + 2] - o[2 * v]); c->pairs = std::max(c->pairs, o[2 * v + 3] - o[2 * v + 1]); }
            c10::cuda::CUDAGuard guard(dev);
            c->most = device_int(cudaDevAttrMaxSharedMemoryPerBlockOptin); c->sms = device_int(cudaDevAttrMultiProcessorCount);
            c->flags = at::empty({2}, at::TensorOptions(at::kInt).pinned_memory(true));
            return c;
        }))
        .def("open", &Chain::open).def_readonly("vocab", &Chain::V);
}

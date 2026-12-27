// `LowRank`'s "exp_sum" form in a decoder session's conditionals (`queries/decoder/paths.py`): messages along a path of sums,
// each sum's effective parameters made where they are used and kept nowhere. Sample b, a node vector of M <= 64 nodes over N
// children:
//
//     P_b(j | i) = theta[i, j] e^(sum_t (A_t B_t)[i, j] + C_b[j]) / Z_b[i]
//
// A STEP takes one sum of at most 64 children, with `beside(j)` the product of insides standing at its child j:
//
//     down   outside(child j) = beside(j) x sum_i outside(i) P_b(j | i)          beside: the other children of j's product
//     up     inside(i)        = sum_j P_b(j | i) beside(j)                       beside: all of them
//
// An outside needs no inside of its own path, only the normalizers and what stands beside it. What stands beside is a group's
// insides -- stored by an earlier call, or made earlier in this launch -- or an input node's value, read off the evidence and
// the Categoricals' parameters. A sum of more children (up to 1,024, each an input node) is spread over CTAs of 64 children:
// W, the one above the target's input nodes, taken down, and F, one whose insides the evidence made stale, taken up.
//
//   PART   a CTA 64 children of a wide sum x up to 32 samples of one factor row: their partial sums of W's Z and of F's Z and
//          n = sum_j e^(..) value(j)                                                                          -> P (log2)
//   PATH   a CTA a sample: the steps' parameters (two sums at a time), the partial sums put together, the steps one after the
//          other, every group's message stored; then the target's conditional, or W's node weights log2 (outside / Z)  -> W
//   LAST   a CTA 64 children of W x up to 32 samples: the target's conditional sum_i W[i] e^(..)
//
// each launched under the tail of the one before (programmatic dependent launch): it reads and makes its factors' part at once
// and waits only for the few numbers the launch before hands it. PART and LAST are launched where there is a wide sum.
//
// A sample's evidence or prior may rule out all of a sum's children but some that score hundreds of bits under the others. Every
// sum is right however far apart its terms lie: it is first made of exponentials within fp32's range, and where what those may
// have lost would count, again from the logs -- a step's by `scatter8` in logs, a wide sum's by `far_part`, the conditional's by
// `far_last`.
//
// The products A B on the tensor cores from fp16 pieces (hi + 2^-11 lo, three MMAs a k16: ~2^-22 a factor), everything else
// fp32; logs base 2 inside, natural where stored. A message is stored up to a factor a sample -- an outside relative to its
// group's largest, an inside to the largest of what stands beside its sum --: a conditional is normalized, and evidence of a
// probability of e^-1000 leaves no rounding of that magnitude (an fp32 log of 1,000 is good to 6e-5 alone).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <map>
#include <memory>

// (what `assert` calls on the device: the headers declare it in debug builds alone)
extern "C" __device__ void __assertfail(const void* message, const void* file, unsigned line, const void* function, size_t char_size);

namespace {

#define NEG (-CUDART_INF_F)
constexpr float LOG2E = 1.4426950408889634f, LN2 = 0.6931471805599453f, LO_UP = 2048.f, LO_DOWN = 1.f / 2048.f;
// Exponentials under 2^-126 are 0 (`ex2`). PART's sums are of products of two factors, each relative to its own largest and that 2^HEAD:
// what they lose so is under 2^-74 in all; a step's terms are at most 1, their loss under 2^-120. A sum of SURE_PART, of SURE_STEP or more
// has all its digits then. LAST's factors have 2^HEAD_Q, and its sums are probabilities: where no node's best child times the best prior is
// over 2^FAR_Q (it may be over 1: they need not be the same child's), what is lost is under 2^-80
constexpr float HEAD = 47.f, SURE_PART = 0x1p-49f, SURE_STEP = 0x1p-95f, HEAD_Q = 24.f, FAR_Q = 64.f;
constexpr unsigned FULL = 0xffffffffu;
constexpr int NT = 256, TN = 64;        // the threads that make one tile, its nodes and children
constexpr int QM = 32, QW = QM / (NT / 32);      // the most samples a CTA of a wide sum, a warp of it
constexpr int ML = 4, NS = 3;           // the most steps a launch, the factors beside one
constexpr int BROW = TN / 2 + 4;        // a row of B' in words (64 fp16, and 8 that keep two rows out of one bank)
constexpr int SMEM_MOST = 101376;       // a CTA's shared memory, bytes (the least of the devices with these instructions)

struct Term { const float* A; const float* B; const int* map; long as, bs; int K, W; };
struct Sum { Term t[2]; const float* C; const float* LT; const long* rows; const long* crow; long cs; int M, N, n, K, mapped; };   // n: the children (N: rounded up to 4, no parameters past n); rows, crow: a sample's row of the factors, of C (null: its own)
struct Part { Sum s; const long* pid; const float* cat; int var, f, z, slot; };      // f: F (its children's values: cat[pid[j] + x]); z: its normalizers wanted
struct PartArgs { Part p[2]; const long* x; const bool* miss; float* P; long xs, ms; int B, Q, np; };
enum { STORED, SEEN, HERE };
struct Beside { const int* at; const long* map; const long* pid; const float* cat; int base, var, kind, from; };     // at[j]: the node of the group that stands at child j; from: the step of this launch that made it (-1: F)
struct Step { Sum s; Beside by[NS]; int nby, up, out; };                             // out: the first row its message is stored in (-1: not)
struct PathArgs {
    Step st[ML];
    const float* P; float* nm; float* no; float* nz; const long* x; const bool* miss; const long* orow; const long* zrow;
    float* W; float* q; unsigned long long* sel; unsigned long long rng; long BS, xs, ms;
    int nl, halves, np, npw, npf, zf, nf, zw, frow, fM, wrow, wM, start, M0, nq;      // start: the row of the outsides the path begins at (-1: the root's)
};
struct LastArgs { Sum s; const float* W; float* q; unsigned long long* sel; unsigned long long rng; int B, Q; };

__device__ __forceinline__ unsigned pack_h2(float lo, float hi) { const __half2 v = __floats2half2_rn(lo, hi); return *reinterpret_cast<const unsigned*>(&v); }
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void split_h2(float x0, float x1, unsigned& hi, unsigned& lo) {
    const __half2 h = __floats2half2_rn(x0, x1);
    const float2 hf = __half22float2(h);
    hi = *reinterpret_cast<const unsigned*>(&h);
    lo = pack_h2((x0 - hf.x) * LO_UP, (x1 - hf.y) * LO_UP);
}
__device__ __forceinline__ void mma_c(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1, const float (&c)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
__device__ __forceinline__ void mma_acc(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(unsigned (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(unsigned (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm2t(unsigned (&r)[2], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(a) : "memory");
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" :::); }
// 2^x, 0 under 2^-126 (`exp2f` without fast math makes the subnormal numbers too, in four instructions)
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// log2 (2^a + 2^b)
__device__ __forceinline__ float lse2(float a, float b) {
    const float h = fmaxf(a, b), l = fminf(a, b);
    return l > NEG ? h + log2f(1.f + exp2f(l - h)) : h;
}
__device__ __forceinline__ float4 ldg4(const float* p) { return __ldg(reinterpret_cast<const float4*>(p)); }
__device__ __forceinline__ float2 ldg2(const float* p) { return __ldg(reinterpret_cast<const float2*>(p)); }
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
// v[8] a lane reduced over the warp: the lanes whose bits 4, 3, 2 are e end with entry e's
template <bool LSE>
__device__ __forceinline__ float scatter8(float (&v)[8], int lane) {
    auto op = [](float a, float b) { return LSE ? lse2(a, b) : a + b; };
#pragma unroll
    for (int h = 4, o = 16; h >= 1; h >>= 1, o >>= 1) {
        const bool up = lane & o;
#pragma unroll
        for (int i = 0; i < h; i++) { const float send = up ? v[i] : v[i + h], keep = up ? v[i + h] : v[i]; v[i] = op(keep, shx(send, o)); }
    }
    v[0] = op(v[0], shx(v[0], 2));
    return op(v[0], shx(v[0], 1));
}

// ---- a draw from the conditional: the node of the largest log q + Gumbel -- its order and the node one 64-bit word, the largest of them kept
__device__ __forceinline__ uint4 philox(unsigned long long key, unsigned c0, unsigned c1) {
    unsigned k0 = (unsigned)key, k1 = (unsigned)(key >> 32), x0 = c0, x1 = c1, x2 = 0x9c1d3f27u, x3 = 0x5bd1e995u;
#pragma unroll
    for (int i = 0; i < 10; i++) {
        const unsigned h0 = __umulhi(0xD2511F53u, x0), l0 = 0xD2511F53u * x0, h1 = __umulhi(0xCD9E8D57u, x2), l1 = 0xCD9E8D57u * x2;
        x0 = h1 ^ x1 ^ k0; x1 = l1; x2 = h0 ^ x3 ^ k1; x3 = l0;
        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
    return make_uint4(x0, x1, x2, x3);
}
__device__ __forceinline__ float gumbel(unsigned u) {                     // -log(-log(U)), U in (0, 1): fine near both ends
    const float x = ((float)(u >> 8) + 0.5f) * 0x1p-24f;
    return -logf(x < 0.5f ? -logf(x) : -log1pf(-(((float)((~u) >> 8) + 0.5f) * 0x1p-24f)));
}
__device__ __forceinline__ unsigned order_of(float q, float g) {          // of q, by its log and the Gumbel g: 0 where it is 0
    const unsigned u = __float_as_uint(logf(q) + g);
    return q > 0.f ? (u & 0x80000000u ? ~u : u | 0x80000000u) : 0u;
}
__device__ __forceinline__ unsigned long long ticket(float q, unsigned long long rng, int b, int c) {
    if (!(q > 0.f)) return 0ull;
    return ((unsigned long long)order_of(q, gumbel(philox(rng, (unsigned)b, (unsigned)c).x)) << 32) | (unsigned)c;
}

// ---- a tile's factors by the rank padded to KP: A' = log2 e A [64][KP], B' [KP][64], a hi and a lo part each
template <int KP>
struct G {
    static constexpr int AROW = KP / 2 + 4, AH = 64 * AROW, BH = KP * BROW, WORDS = 2 * (AH + BH), NA = 16 * KP / NT, NB = KP * 16 / NT;
    static_assert(NA >= 1 && 16 * KP % NT == 0, "a padded rank: a multiple of 16");
};
// A sum's factors over the 64 children from j0 on. EVERY LOAD IS ISSUED AT ONCE: addresses kept inside the tensors, what lies past the sum's
// rank, nodes or children dropped where it is used (a load behind a bounds check of its own waits for the one before it)
template <int KP>
struct Fac {
    static constexpr int NA = G<KP>::NA, NB = G<KP>::NB;
    float4 a[NA], b[NB];
    int4 m0, m1;
    __device__ __forceinline__ void first(const Sum& s, long r, int j0, int tid) {        // A, the terms' child columns
        const int K0 = s.t[0].K, K1 = s.t[1].K, jc = min(j0 + 4 * (tid & 15), s.N - 4);
        if (s.K == 0) {
#pragma unroll
            for (int u = 0; u < NA; u++) a[u] = make_float4(0.f, 0.f, 0.f, 0.f);
            return;
        }
        const float *A0 = s.t[0].A + r * s.t[0].as, *A1 = s.t[1].A + r * s.t[1].as;
#pragma unroll
        for (int u = 0; u < NA; u++) {
            const int pc = tid + NT * u, i = pc / (KP / 4), k = 4 * (pc - i * (KP / 4)), ic = min(i, s.M - 1);
            const bool o = k >= K0 && s.K > K0;
            a[u] = ldg4(o ? A1 + ic * K1 + min(k - K0, K1 - 4) : A0 + ic * K0 + min(k, K0 - 4));
        }
        if (s.mapped) {
            m0 = m1 = make_int4(jc, jc + 1, jc + 2, jc + 3);
            if (s.t[0].map) m0 = __ldg(reinterpret_cast<const int4*>(s.t[0].map + jc));
            if (s.t[1].map) m1 = __ldg(reinterpret_cast<const int4*>(s.t[1].map + jc));
        }
    }
    __device__ __forceinline__ void second(const Sum& s, long r, int j0, int tid) {       // B
        const int K0 = s.t[0].K, K1 = s.t[1].K, jc = min(j0 + 4 * (tid & 15), s.N - 4);
        if (s.K == 0) {
#pragma unroll
            for (int u = 0; u < NB; u++) b[u] = make_float4(0.f, 0.f, 0.f, 0.f);
            return;
        }
        const float *B0 = s.t[0].B + r * s.t[0].bs, *B1 = s.t[1].B + r * s.t[1].bs;
        const float* q[NB];
#pragma unroll
        for (int u = 0; u < NB; u++) {
            const int k = (tid + NT * u) >> 4;
            const bool o = k >= K0 && s.K > K0;
            q[u] = o ? B1 + (long)min(k - K0, K1 - 1) * s.t[1].W : B0 + (long)min(k, K0 - 1) * s.t[0].W;
        }
        if (!s.mapped) {
#pragma unroll
            for (int u = 0; u < NB; u++) b[u] = ldg4(q[u] + jc);
        } else {
#pragma unroll
            for (int u = 0; u < NB; u++) {
                const int k = (tid + NT * u) >> 4;
                const bool o = k >= K0 && s.K > K0;
                const int4 m = o ? m1 : m0;
                b[u].x = __ldg(q[u] + m.x); b[u].y = __ldg(q[u] + m.y); b[u].z = __ldg(q[u] + m.z); b[u].w = __ldg(q[u] + m.w);
            }
        }
    }
};
template <int KP>
__device__ __forceinline__ void convert(const Sum& s, int j0, const float4 (&a)[G<KP>::NA], const float4 (&b)[G<KP>::NB], int tid, unsigned* sA, unsigned* sB) {
    using g = G<KP>;
#pragma unroll
    for (int u = 0; u < g::NA; u++) {
        const int pc = tid + NT * u, i = pc / (KP / 4), k = 4 * (pc - i * (KP / 4));
        const float f = i < s.M && k < s.K ? LOG2E : 0.f;
        uint2 h, l;
        split_h2(a[u].x * f, a[u].y * f, h.x, l.x); split_h2(a[u].z * f, a[u].w * f, h.y, l.y);
        *reinterpret_cast<uint2*>(sA + i * g::AROW + k / 2) = h;
        *reinterpret_cast<uint2*>(sA + g::AH + i * g::AROW + k / 2) = l;
    }
#pragma unroll
    for (int u = 0; u < g::NB; u++) {
        const int pc = tid + NT * u, k = pc >> 4, c = pc & 15;
        const float f = k < s.K && j0 + 4 * c < s.N ? 1.f : 0.f;
        uint2 h, l;
        split_h2(b[u].x * f, b[u].y * f, h.x, l.x); split_h2(b[u].z * f, b[u].w * f, h.y, l.y);
        *reinterpret_cast<uint2*>(sB + k * BROW + 2 * c) = h;
        *reinterpret_cast<uint2*>(sB + g::BH + k * BROW + 2 * c) = l;
    }
}
// log2 theta + A' B' of warp w's nodes 16 (w & 3) .. + 15, children 32 (w >> 2) .. + 31 of the 64: a lane rows g, g + 8 and, in each of
// four n-tiles of 8 children, columns 2 tq, 2 tq + 1 (g = lane >> 2, tq = lane & 3)
template <int KP>
__device__ __forceinline__ void logits_rows(float (&S)[4][4], const float (&lt)[4][4], const unsigned* sA, const unsigned* sB, int w, int lane) {
    using g = G<KP>;
    const int lr = lane & 7, lq = lane >> 3, ng = w & 3, h = w >> 2;
    const uint32_t oA = su(sA + (16 * ng + 8 * (lq & 1) + lr) * g::AROW + 4 * (lq >> 1));
    const uint32_t oB = su(sB + (8 * (lq & 1) + lr) * BROW + 16 * h + 4 * (lq >> 1));
    float T[4][4];
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
        for (int x = 0; x < 4; x++) T[n][x] = 0.f;
#pragma unroll
    for (int ks = 0; ks < KP / 16; ks++) {
        unsigned ah[4], al[4], bh[4], bl[4];
        ldsm4(ah, oA + 32 * ks); ldsm4(al, oA + g::AH * 4 + 32 * ks);
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            ldsm4t(bh, oB + 32 * hh + ks * 16 * BROW * 4); ldsm4t(bl, oB + g::BH * 4 + 32 * hh + ks * 16 * BROW * 4);
#pragma unroll
            for (int n = 0; n < 2; n++) {
                if (ks == 0) mma_c(S[2 * hh + n], ah, bh[2 * n], bh[2 * n + 1], lt[2 * hh + n]); else mma_acc(S[2 * hh + n], ah, bh[2 * n], bh[2 * n + 1]);
                mma_acc(T[2 * hh + n], ah, bl[2 * n], bl[2 * n + 1]);
                mma_acc(T[2 * hh + n], al, bh[2 * n], bh[2 * n + 1]);
            }
        }
    }
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
        for (int x = 0; x < 4; x++) S[n][x] = fmaf(T[n][x], LO_DOWN, S[n][x]);
}
// ... of all 64 nodes by warp w's children 8 w .. + 7: a lane, in each of four m-tiles of 16 nodes, rows 16 n + g, + 8 and columns 2 tq, 2 tq + 1
template <int KP>
__device__ __forceinline__ void logits_cols(float (&S)[4][4], const float (&lt)[4][4], const unsigned* sA, const unsigned* sB, int w, int lane) {
    using g = G<KP>;
    const int lr = lane & 7, lq = lane >> 3;
    const uint32_t oB = su(sB + (8 * (lq & 1) + lr) * BROW + 4 * w);
    float T[4][4];
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
        for (int x = 0; x < 4; x++) T[n][x] = 0.f;
#pragma unroll
    for (int ks = 0; ks < KP / 16; ks++) {
        unsigned bh[2], bl[2];
        ldsm2t(bh, oB + ks * 16 * BROW * 4); ldsm2t(bl, oB + g::BH * 4 + ks * 16 * BROW * 4);
#pragma unroll
        for (int n = 0; n < 4; n++) {
            const uint32_t oA = su(sA + (16 * n + 8 * (lq & 1) + lr) * g::AROW + 4 * (lq >> 1)) + 32 * ks;
            unsigned ah[4], al[4];
            ldsm4(ah, oA); ldsm4(al, oA + g::AH * 4);
            if (ks == 0) mma_c(S[n], ah, bh[0], bh[1], lt[n]); else mma_acc(S[n], ah, bh[0], bh[1]);
            mma_acc(T[n], ah, bl[0], bl[1]);
            mma_acc(T[n], al, bh[0], bh[1]);
        }
    }
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
        for (int x = 0; x < 4; x++) S[n][x] = fmaf(T[n][x], LO_DOWN, S[n][x]);
}
// log2 theta at the cells of `logits_rows`, or (COLS) of `logits_cols`: loaded, then what lies past the sum's nodes and children dropped
template <bool COLS>
struct Lt {
    float2 v[4][2];
    __device__ __forceinline__ void load(const Sum& s, int j0, int w, int lane) {
        const int i = (COLS ? 0 : 16 * (w & 3)) + (lane >> 2), c0 = j0 + (COLS ? 8 * w : 32 * (w >> 2)) + 2 * (lane & 3);
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int h = 0; h < 2; h++) v[n][h] = ldg2(s.LT + (long)min(i + (COLS ? 16 * n : 0) + 8 * h, s.M - 1) * s.N + min(c0 + (COLS ? 0 : 8 * n), s.N - 2));
    }
    __device__ __forceinline__ void put(float (&lt)[4][4], const Sum& s, int j0, int w, int lane) const {
        const int i = (COLS ? 0 : 16 * (w & 3)) + (lane >> 2), c0 = j0 + (COLS ? 8 * w : 32 * (w >> 2)) + 2 * (lane & 3);
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const bool ok = i + (COLS ? 16 * n : 0) + 8 * h < s.M && c0 + (COLS ? 0 : 8 * n) < s.N;
                lt[n][2 * h] = ok ? v[n][h].x : NEG; lt[n][2 * h + 1] = ok ? v[n][h].y : NEG;
            }
    }
};
// The thread's and the CTA's numbers for the code that hardly ever runs after a kernel's loops, read anew: by `asm`, values of their own to the
// compiler, which then keeps nothing of that code's in registers through the loops
struct Own {
    int tid, x, y, z;
    __device__ __forceinline__ Own() {
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid)); asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(x));
        asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(y)); asm volatile("mov.u32 %0, %%ctaid.z;" : "=r"(z));
    }
};

// PART's sums too small to be sure of, made again: a term's exponential its own, relative to the largest of them. By a warp, its nodes and
// children, for the groups of four samples in `bad` (bit 8 v + q / 4)
template <int KP>
__device__ __forceinline__ void far_part(const PartArgs& A, unsigned bad, const unsigned* sA, const unsigned* sB) {
    const Own own;
    const Part& p = A.p[own.z];
    const Sum& s = p.s;
    const int lane = own.tid & 31, w = own.tid >> 5, tq = lane & 3, j0 = own.x * TN, q0 = own.y * A.Q, nq = min(A.Q, A.B - q0);
    Lt<false> ltv;
    float lt[4][4], S[4][4];
    ltv.load(s, j0, w, lane);
    ltv.put(lt, s, j0, w, lane);
    logits_rows<KP>(S, lt, sA, sB, w, lane);
#pragma unroll 1
    for (int k = 0; k < 2 * nq; k++) {
        const int v = k >= nq, q = k - v * nq;
        if (!(bad >> (8 * v + q / 4) & 1)) continue;
        const long bb = q0 + q, x = v ? A.x[bb * A.xs + p.var] : 0;
        const bool seen = v && !A.miss[bb * A.ms + p.var];
        float t[4][4], m[2] = {NEG, NEG}, c[2] = {0.f, 0.f};
#pragma unroll
        for (int n = 0; n < 4; n++) {
            const int at = j0 + 32 * (w >> 2) + 8 * n + 2 * tq, j = min(at, s.N - 2);
            float2 y = make_float2(0.f, 0.f);
            if (s.C) y = ldg2(s.C + (s.crow ? s.crow[bb] : bb) * s.cs + j);
            y.x = at < s.n ? y.x * LOG2E : NEG; y.y = at + 1 < s.n ? y.y * LOG2E : NEG;
            if (seen) { y.x += log2f(__ldg(p.cat + p.pid[j] + x)); y.y += log2f(__ldg(p.cat + p.pid[j + 1] + x)); }
#pragma unroll
            for (int e = 0; e < 4; e++) { t[n][e] = S[n][e] + (e & 1 ? y.y : y.x); m[e >> 1] = fmaxf(m[e >> 1], t[n][e]); }
        }
#pragma unroll
        for (int e = 0; e < 2; e++) { m[e] = fmaxf(m[e], shx(m[e], 1)); m[e] = fmaxf(m[e], shx(m[e], 2)); }
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) if (m[e >> 1] > NEG) c[e >> 1] += ex2(t[n][e] - m[e >> 1]);
        float* const o = A.P + (((long)(p.slot + v) * A.B + bb) * A.np + 2 * own.x + (w >> 2)) * 64 + 16 * (w & 3) + (lane >> 2);
#pragma unroll
        for (int e = 0; e < 2; e++) {
            c[e] += shx(c[e], 1); c[e] += shx(c[e], 2);
            if (tq == 0) o[8 * e] = m[e] > NEG ? m[e] + log2f(c[e]) : NEG;
        }
    }
}

// P [slot][B][np][64] (log2): part 2 tile + h the children 64 tile + 32 h .. + 31 of a wide sum, a slot the sum of e^(logits + C) over
// them, or with the children's values (F's second)
template <int KP>
__global__ void __launch_bounds__(NT) lp_part_kernel(const PartArgs A) {
    pdl_trigger();                                                       // (PATH may start: it waits where it reads P)
    extern __shared__ __align__(128) unsigned raw[];
    using g_ = G<KP>;
    unsigned* const sA = raw; unsigned* const sB = sA + 2 * g_::AH;
    float* const sY = reinterpret_cast<float*>(sB + 2 * g_::BH);         // [Q][2][TN] (Q: four samples' room at least)
    float* const sM = sY + max(A.Q, 4) * 2 * TN;                         // [Q][2], the largest over the tile
    float* const sH = sM + max(A.Q, 4) * 2;                              // [Q][2][2], over either half
    unsigned char* const sL = reinterpret_cast<unsigned char*>(sH + max(A.Q, 4) * 4);        // [2][8][64], `low` of four samples
    const Part& p = A.p[blockIdx.z];
    const Sum& s = p.s;
    const int j0 = blockIdx.x * TN, q0 = blockIdx.y * A.Q, nq = min(A.Q, A.B - q0);
    if (j0 >= s.N) return;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, tq = lane & 3, ng = w & 3, h = w >> 2;
    const int part = 2 * (int)blockIdx.x + h, j = min(j0 + 2 * lane, s.N - 2);
    const bool in0 = j0 + 2 * lane < s.n, in1 = j0 + 2 * lane + 1 < s.n;
    const long r = s.rows ? s.rows[q0] : q0;
    Fac<KP> fac;
    Lt<false> ltv;
    // the samples' values, a warp up to QW of them (past the last: its again, dropped), a lane two children
    float2 c[QW], kv[QW];
    long xv[QW], pid[2] = {0, 0};
    bool ms[QW];
    if (p.f) { pid[0] = p.pid[j]; pid[1] = p.pid[j + 1]; }
#pragma unroll
    for (int u = 0; u < QW; u++) {
        const long bb = q0 + min(w + (NT / 32) * u, nq - 1);
        c[u] = make_float2(0.f, 0.f); xv[u] = 0; ms[u] = true;
        if (s.C) c[u] = ldg2(s.C + (s.crow ? s.crow[bb] : bb) * s.cs + j);
        if (p.f) { ms[u] = A.miss[bb * A.ms + p.var]; xv[u] = A.x[bb * A.xs + p.var]; }
    }
    auto values = [&]() {                                                // (F's children's, linear; 1 where the variable is missing)
#pragma unroll
        for (int u = 0; u < QW; u++) {
            kv[u] = make_float2(1.f, 1.f);
            if (p.f) { const long o = ms[u] ? 0 : xv[u]; kv[u].x = __ldg(p.cat + pid[0] + o); kv[u].y = __ldg(p.cat + pid[1] + o); }
        }
    };
    const bool early = p.f && !p.z && A.B > 8;                           // (F's n alone, many CTAs: a tile without a child alive known first)
    if (early) {
        values();
        bool any = false;
#pragma unroll
        for (int u = 0; u < QW; u++) any = any || (w + (NT / 32) * u < nq && ((in0 && (ms[u] || kv[u].x > 0.f)) || (in1 && (ms[u] || kv[u].y > 0.f))));
        if (!__syncthreads_or(any)) {
            if (tq == 0)
                for (int q = 0; q < nq; q++) {
                    float* o = A.P + (((long)(p.slot + 1) * A.B + q0 + q) * A.np + part) * 64 + 16 * ng + g;
                    o[0] = NEG; o[8] = NEG;
                }
            return;
        }
    }
    fac.first(s, r, j0, tid);
    ltv.load(s, j0, w, lane);
    if (!early) values();
    fac.second(s, r, j0, tid);
    float lt[4][4];
    ltv.put(lt, s, j0, w, lane);
    convert<KP>(s, j0, fac.a, fac.b, tid, sA, sB);
    float yy[QW][2][2], mm[QW][2];
#pragma unroll
    for (int u = 0; u < QW; u++) {
        const float a0 = in0 ? c[u].x * LOG2E : NEG, a1 = in1 ? c[u].y * LOG2E : NEG;
        yy[u][0][0] = a0; yy[u][0][1] = a1;
        yy[u][1][0] = ms[u] ? a0 : a0 + log2f(kv[u].x); yy[u][1][1] = ms[u] ? a1 : a1 + log2f(kv[u].y);
        mm[u][0] = fmaxf(a0, a1); mm[u][1] = fmaxf(yy[u][1][0], yy[u][1][1]);
    }
#pragma unroll
    for (int o = 8; o; o >>= 1)
#pragma unroll
        for (int u = 0; u < QW; u++) { mm[u][0] = fmaxf(mm[u][0], shx(mm[u][0], o)); mm[u][1] = fmaxf(mm[u][1], shx(mm[u][1], o)); }
    // a factor of a term: over 0 wherever there is one, however small
    auto part_of = [](float x, float e) { return x > NEG ? fmaxf(ex2(x + e), 0x1p-126f) : 0.f; };
#pragma unroll
    for (int u = 0; u < QW; u++) {
        const int q = w + (NT / 32) * u;
        if (q < nq)
#pragma unroll
            for (int v = 0; v < 2; v++) {
                const float mx = fmaxf(mm[u][v], shx(mm[u][v], 16)), e = mx > NEG ? HEAD - mx : 0.f;
                if (lane == 0) sM[q * 2 + v] = mx;
                if ((lane & 15) == 0) sH[(q * 2 + v) * 2 + (lane >> 4)] = mm[u][v];
                *reinterpret_cast<float2*>(sY + (q * 2 + v) * TN + 2 * lane) = make_float2(part_of(yy[u][v][0], e), part_of(yy[u][v][1], e));
            }
    }
    __syncthreads();
    float S[4][4];
    logits_rows<KP>(S, lt, sA, sB, w, lane);
    float m[2] = {NEG, NEG};
#pragma unroll
    for (int n = 0; n < 4; n++) { m[0] = fmaxf(m[0], fmaxf(S[n][0], S[n][1])); m[1] = fmaxf(m[1], fmaxf(S[n][2], S[n][3])); }
#pragma unroll
    for (int e = 0; e < 2; e++) { m[e] = fmaxf(m[e], shx(m[e], 1)); m[e] = fmaxf(m[e], shx(m[e], 2)); }
    const float h0 = HEAD - (m[0] > NEG ? m[0] : 0.f), h1 = HEAD - (m[1] > NEG ? m[1] : 0.f);
#pragma unroll
    for (int n = 0; n < 4; n++) { S[n][0] = part_of(S[n][0], h0); S[n][1] = part_of(S[n][1], h0); S[n][2] = part_of(S[n][2], h1); S[n][3] = part_of(S[n][3], h1); }
    const int v0 = p.z ? 0 : 1, nv = p.f ? 2 : 1;
    unsigned bad = 0;                                                    // the groups of four samples with a sum too small to be sure of (bit 8 v + q / 4)
    for (int v = v0; v < nv; v++)
#pragma unroll 1
        for (int q4 = 0; q4 < nq; q4 += 4) {                             // (four samples at a time: past the last, nothing stored)
            float c0[4], c1[4], mx[4];
            const float* y = sY + (q4 * 2 + v) * TN + 32 * h + 2 * tq;
#pragma unroll
            for (int u = 0; u < 4; u++) { c0[u] = c1[u] = 0.f; mx[u] = sM[(q4 + u) * 2 + v]; }
#pragma unroll
            for (int n = 0; n < 4; n++)
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    const float2 e = *reinterpret_cast<const float2*>(y + u * 2 * TN + 8 * n);
                    c0[u] = fmaf(S[n][0], e.x, fmaf(S[n][1], e.y, c0[u]));
                    c1[u] = fmaf(S[n][2], e.x, fmaf(S[n][3], e.y, c1[u]));
                }
#pragma unroll
            for (int o = 1; o <= 2; o <<= 1)
#pragma unroll
                for (int u = 0; u < 4; u++) { c0[u] += shx(c0[u], o); c1[u] += shx(c1[u], o); }
#pragma unroll
            for (int u = 0; u < 4; u++)
                if (tq == 0 && q4 + u < nq) {
                    float* o = A.P + (((long)(p.slot + v) * A.B + q0 + q4 + u) * A.np + part) * 64 + 16 * ng + g;
                    o[0] = c0[u] > 0.f ? log2f(c0[u]) + m[0] + mx[u] - 2.f * HEAD : NEG;
                    o[8] = c1[u] > 0.f ? log2f(c1[u]) + m[1] + mx[u] - 2.f * HEAD : NEG;
                }
            unsigned low = 0;                                            // sums too small to be sure of, where node and sample have children here
#pragma unroll
            for (int u = 0; u < 4; u++)
                if (q4 + u < nq && sH[((q4 + u) * 2 + v) * 2 + h] > NEG)
                    low |= ((c0[u] < SURE_PART && m[0] > NEG ? 1u : 0u) | (c1[u] < SURE_PART && m[1] > NEG ? 2u : 0u)) << (2 * u);
            if (__builtin_expect(__any_sync(FULL, low), 0)) {
                bad |= 1u << (8 * v + q4 / 4);
                if (tq == 0) sL[(8 * v + q4 / 4) * 64 + (tid >> 2)] = low;
            }
        }
    if (__builtin_expect(bad != 0, 0)) {
        unsigned far = 0;                                                // those where one of them has a term at all (one that has none is 0, and right)
#pragma unroll 1
        for (int k = 0; k < 16; k++) {
            if (!(bad >> k & 1)) continue;
            const float* y = sY + (8 * (k & 7) + (k >> 3)) * TN + 32 * h + 2 * tq;
            unsigned has = 0;
#pragma unroll
            for (int n = 0; n < 4; n++)
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    const float2 e = *reinterpret_cast<const float2*>(y + u * 2 * TN + 8 * n);
                    const float t0 = fmaxf(fminf(S[n][0], e.x), fminf(S[n][1], e.y)), t1 = fmaxf(fminf(S[n][2], e.x), fminf(S[n][3], e.y));
                    has |= ((t0 > 0.f ? 1u : 0u) | (t1 > 0.f ? 2u : 0u)) << (2 * u);
                }
            if (__any_sync(FULL, sL[k * 64 + (tid >> 2)] & has)) far |= 1u << k;
        }
        if (far) far_part<KP>(A, far, sA, sB);
    }
}

// PATH's shared memory past its factors, in words: F's insides [64], W's normalizers [64], the message down and the children's values of a
// step up, log2 relative to their largest [2][64], a pair of sums' row maxima and totals [2][2][2][64], a word a warp [8], F's normalizers
// as kept [64], what stands beside the steps [ML][64], the insides made here [ML][64], the node of such a group at each child
// [ML][NS][64]; then the parameters of the third step on [64][64] each (the first two's lie over their factors)
constexpr int PATH_WORDS = 64 * 4 + 512 + 8 + 64 + 2 * ML * 64 + ML * NS * 64;

template <int KP>
__global__ void __launch_bounds__(2 * NT, 1) lp_path_kernel(const PathArgs A) {
    pdl_trigger();
    extern __shared__ __align__(128) unsigned raw[];
    using g_ = G<KP>;
    const int half = threadIdx.x / NT, tid = threadIdx.x % NT, lane = tid & 31, w = tid >> 5, g = lane >> 2, tq = lane & 3, ng = w & 3, h = w >> 2, bb = blockIdx.x;
    unsigned* const sA = raw + half * g_::WORDS; unsigned* const sB = sA + 2 * g_::AH;                                   // (a half's own)
    float* const sIn = reinterpret_cast<float*>(raw + A.halves * g_::WORDS); float* const sZ = sIn + 64; float* const sLo = sZ + 64; float* const sV = sLo + 64;
    float* const sM_ = sV + 64; float* const sS_ = sM_ + 256; float* const sW = sS_ + 256; float* const sK = sW + 8; float* const sQ = sK + 64; float* const sUp = sQ + ML * 64;
    int* const sAt = reinterpret_cast<int*>(sUp + ML * 64); float* const sX = reinterpret_cast<float*>(sAt + ML * NS * 64);
    float* const sM = sM_ + 128 * half; float* const sS = sS_ + 128 * half;
    const long BS = A.BS;
    auto par = [&](int l) { return l < 2 ? reinterpret_cast<float*>(raw + l * g_::WORDS) : sX + (l - 2) * 4096; };       // step l's parameters, normalized: log2
    if (threadIdx.x == 64 && A.sel) A.sel[bb] = 0ull;                    // (the draws', made here or in LAST: both long after)
    if (threadIdx.x < 64) {                                              // (what is known of the factors beside the steps: read ahead)
        const int i = threadIdx.x;
        long at[ML][NS];
#pragma unroll
        for (int l = 0; l < ML; l++)
#pragma unroll
            for (int e = 0; e < NS; e++) {
                at[l][e] = -1;
                if (l < A.nl && e < A.st[l].nby && i < A.st[l].s.N) {
                    const Beside& f = A.st[l].by[e];
                    if (f.kind == STORED) at[l][e] = (long)(f.base + f.at[i]) * BS + (f.map ? f.map[bb] : (long)bb);
                    else if (f.kind == HERE) sAt[(l * NS + e) * 64 + i] = f.at[i];
                    else { const long o = f.pid[i] + A.x[bb * A.xs + f.var]; if (!A.miss[bb * A.ms + f.var]) at[l][e] = o; }
                }
            }
        const float zk = A.nf >= 0 && A.zf < 0 ? A.nz[(long)(A.frow + min(i, A.fM - 1)) * BS + (A.zrow ? A.zrow[bb] : (long)bb)] : 0.f;
        float q[ML];
#pragma unroll
        for (int l = 0; l < ML; l++) {
            q[l] = 0.f;
#pragma unroll
            for (int e = 0; e < NS; e++)
                if (at[l][e] >= 0) q[l] += A.st[l].by[e].kind == SEEN ? log2f(__ldg(A.st[l].by[e].cat + at[l][e])) : A.nm[at[l][e]] * LOG2E;
        }
#pragma unroll
        for (int l = 0; l < ML; l++) sQ[l * 64 + i] = q[l];
        sK[i] = zk;
    }
#pragma unroll 1
    for (int pr = (A.nl - 1) / 2; pr >= 0; pr--) {                       // ---- the steps' parameters (the first two's last)
        const int l = 2 * pr + half;
        const bool on = l < A.nl;
        Fac<KP> fac;
        Lt<false> ltv;
        float2 cv[4];
        float S[4][4], lt[4][4];
        if (on) {
            const Sum& s = A.st[l].s;
            const long r = s.rows ? s.rows[bb] : bb, cr = (s.crow ? s.crow[bb] : (long)bb) * s.cs;
            fac.first(s, r, 0, tid);
            ltv.load(s, 0, w, lane);
#pragma unroll
            for (int n = 0; n < 4; n++) {
                cv[n] = make_float2(0.f, 0.f);
                if (s.C) cv[n] = ldg2(s.C + cr + min(32 * h + 8 * n + 2 * tq, s.N - 2));
            }
            fac.second(s, r, 0, tid);
            ltv.put(lt, s, 0, w, lane);
#pragma unroll
            for (int n = 0; n < 4; n++) { lt[n][0] += cv[n].x * LOG2E; lt[n][1] += cv[n].y * LOG2E; lt[n][2] += cv[n].x * LOG2E; lt[n][3] += cv[n].y * LOG2E; }
        }
        __syncthreads();                                                 // (the pair before: its factors read)
        if (on) convert<KP>(A.st[l].s, 0, fac.a, fac.b, tid, sA, sB);
        __syncthreads();
        float m[2] = {NEG, NEG}, t[2] = {0.f, 0.f};
        if (on) {
            logits_rows<KP>(S, lt, sA, sB, w, lane);
#pragma unroll
            for (int n = 0; n < 4; n++) { m[0] = fmaxf(m[0], fmaxf(S[n][0], S[n][1])); m[1] = fmaxf(m[1], fmaxf(S[n][2], S[n][3])); }
#pragma unroll
            for (int e = 0; e < 2; e++) { m[e] = fmaxf(m[e], shx(m[e], 1)); m[e] = fmaxf(m[e], shx(m[e], 2)); }
#pragma unroll
            for (int n = 0; n < 4; n++)
#pragma unroll
                for (int x = 0; x < 4; x++) t[x >> 1] += m[x >> 1] > NEG ? ex2(S[n][x] - m[x >> 1]) : 0.f;
#pragma unroll
            for (int e = 0; e < 2; e++) {
                t[e] += shx(t[e], 1); t[e] += shx(t[e], 2);
                if (tq == 0) { sM[h * 64 + 16 * ng + g + 8 * e] = m[e]; sS[h * 64 + 16 * ng + g + 8 * e] = t[e]; }
            }
        }
        __syncthreads();
        if (on) {
            float* const P = par(l);
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int i = 16 * ng + g + 8 * e;
                const float m0 = sM[i], m1 = sM[64 + i], mm = fmaxf(m0, m1);
                float z = 0.f;
                if (m0 > NEG) z += sS[i] * ex2(m0 - mm);
                if (m1 > NEG) z += sS[64 + i] * ex2(m1 - mm);
                const float u = mm > NEG ? mm : 0.f, lz = mm > NEG ? log2f(z) : 0.f;       // (z from 1 to 64; two steps: S - u is exact where it counts)
#pragma unroll
                for (int n = 0; n < 4; n++) *reinterpret_cast<float2*>(P + i * 64 + 32 * h + 8 * n + 2 * tq) = make_float2((S[n][2 * e] - u) - lz, (S[n][2 * e + 1] - u) - lz);
            }
        }
    }
    const bool first = half == 0;                                        // (from here on the first eight warps work, the others keep the barriers)
    const int own = 8 * w + (lane >> 2);                                 // (64 values: one on each lane 4 e of those warps)
    const bool holds = first && (lane & 3) == 0;
    // ---- the wide sums' partial sums put together (PART's, waited for once): a warp eight nodes, a lane a part (np <= 32)
    bool have = false;
    auto parts = [&]() {
        if (have) return;
        have = true;
        pdl_wait();
        if (first) {
            float v[3][8];
            const int slot[3] = {A.zf, A.nf, A.zw}, many[3] = {A.npf, A.npf, A.npw};
#pragma unroll
            for (int k = 0; k < 3; k++) {
#pragma unroll
                for (int e = 0; e < 8; e++) v[k][e] = NEG;
                if (slot[k] >= 0 && lane < many[k]) {
                    const float* q = A.P + (((long)slot[k] * gridDim.x + bb) * A.np + lane) * 64 + 8 * w;
                    const float4 x = *reinterpret_cast<const float4*>(q), y = *reinterpret_cast<const float4*>(q + 4);
                    v[k][0] = x.x; v[k][1] = x.y; v[k][2] = x.z; v[k][3] = x.w; v[k][4] = y.x; v[k][5] = y.y; v[k][6] = y.z; v[k][7] = y.w;
                }
            }
            if (A.nf >= 0) {                                             // F: its normalizers of this call, or kept since its parameters came
                const float z = A.zf >= 0 ? scatter8<true>(v[0], lane) : holds && own < A.fM ? sK[own] : NEG;
                const float n = scatter8<true>(v[1], lane), u = n > NEG && z > NEG ? n - z : NEG;
                if (holds) {
                    sIn[own] = u;
                    if (own < A.fM) { A.nm[(long)(A.frow + own) * BS + bb] = u * LN2; if (A.zf >= 0) A.nz[(long)(A.frow + own) * BS + bb] = z; }
                }
            }
            if (A.zw >= 0) { const float z = scatter8<true>(v[2], lane); if (holds) { sZ[own] = z; if (own < A.wM) A.nz[(long)(A.wrow + own) * BS + bb] = z; } }
        }
        __syncthreads();
    };
    // ---- the steps. 64 logs (one a holder): their largest, returned; each relative to it into `to` (readable after the next barrier)
    auto level = [&](float v, float* to) {
        const float mw = wmax(holds ? v : NEG);
        if (first && lane == 0) sW[w] = mw;
        __syncthreads();
        float m = NEG;
#pragma unroll
        for (int e = 0; e < NT / 32; e++) m = fmaxf(m, sW[e]);
        if (holds) to[own] = m > NEG ? v - m : NEG;
        __syncthreads();
        return m;
    };
    // what stands beside step l at child `own`, a holder's
    auto beside = [&](int l) {
        float u = sQ[l * 64 + own];
#pragma unroll
        for (int e = 0; e < NS; e++)
            if (e < A.st[l].nby && A.st[l].by[e].kind == HERE) u += (A.st[l].by[e].from < 0 ? sIn : sUp + A.st[l].by[e].from * 64)[sAt[(l * NS + e) * 64 + own]];
        return u;
    };
    float lo = NEG;                                                      // the message down: log2 relative to its largest, all 64 in sLo
    bool down = false;
    auto begin = [&]() {
        if (down) return;
        down = true;
        if (holds && own < A.M0) lo = A.start >= 0 ? A.no[(long)(A.start + own) * BS + (A.orow ? A.orow[bb] : (long)bb)] * LOG2E : 0.f;
        const float m = level(lo, sLo);
        if (m > NEG) lo -= m;
    };
#pragma unroll 1
    for (int l = 0; l < A.nl; l++) {
        const Step& T = A.st[l];
        bool here = false;
#pragma unroll
        for (int e = 0; e < NS; e++) here = here || (e < T.nby && T.by[e].kind == HERE && T.by[e].from < 0);
        if (here) parts();
        const float* const P = par(l);
        if (T.up) level(holds && own < T.s.n ? beside(l) : NEG, sV); else begin();
        float c = NEG;                                                   // (a holder's sum, log2: of the step's node `own`, or child)
        if (first) {
            float v[8];
            // the warp's eight sums, nodes 8 w .. + 7 of a step up or children of one down: a lane two terms of each; sum i's, log2, to `add`
            auto terms = [&](auto add) {
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int j = 2 * lane + e;
                    if (T.up) {
                        const float x = sV[j];
#pragma unroll
                        for (int i = 0; i < 8; i++) add(i, x + P[(8 * w + i) * 64 + j]);
                    } else {
                        const float o = sLo[j];
                        const float4 x = *reinterpret_cast<const float4*>(P + j * 64 + 8 * w), y = *reinterpret_cast<const float4*>(P + j * 64 + 8 * w + 4);
                        add(0, o + x.x); add(1, o + x.y); add(2, o + x.z); add(3, o + x.w);
                        add(4, o + y.x); add(5, o + y.y); add(6, o + y.z); add(7, o + y.w);
                    }
                }
            };
#pragma unroll
            for (int i = 0; i < 8; i++) v[i] = 0.f;
            terms([&](int i, float t) { v[i] += ex2(t); });
            c = scatter8<false>(v, lane);
            bool far = __any_sync(FULL, holds && own < (T.up ? T.s.M : T.s.n) && c < SURE_STEP);
            if (__builtin_expect(far, 0)) {                              // (too small to be sure of; a sum of no term is 0 and right)
                unsigned some = 0;
                terms([&](int i, float t) { some |= (t > NEG ? 1u : 0u) << i; });
#pragma unroll
                for (int o = 16; o; o >>= 1) some |= __shfl_xor_sync(FULL, some, o);
                far = __any_sync(FULL, holds && c < SURE_STEP && (some >> (lane >> 2) & 1));
            }
            if (__builtin_expect(far, 0)) {
#pragma unroll
                for (int i = 0; i < 8; i++) v[i] = NEG;
                terms([&](int i, float t) { v[i] = lse2(v[i], t); });
                c = scatter8<true>(v, lane);
            } else c = log2f(c);
        }
        if (T.up) {
            if (holds) {
                sUp[l * 64 + own] = c;
                if (own < T.s.M) A.nm[(long)(T.out + own) * BS + bb] = c * LN2;
            }
            __syncthreads();
        } else {
            lo = holds && own < T.s.n && c > NEG ? c + beside(l) : NEG;
            const float m = level(lo, sLo);
            if (m > NEG) lo -= m;
            if (holds && own < T.s.n && T.out >= 0) A.no[(long)(T.out + own) * BS + bb] = lo * LN2;
        }
    }
    if (A.nf >= 0 || A.zw >= 0) parts();
    if (A.zw < 0 && !A.q) return;                                        // (a launch on the way)
    // ---- the target's conditional, or the weights of the sum above it
    begin();
    const float part = wsum(holds ? ex2(lo) : 0.f);
    if (first && lane == 0) sW[w] = part;
    __syncthreads();
    float total = 0.f;
#pragma unroll
    for (int e = 0; e < NT / 32; e++) total += sW[e];
    const float lt = total > 0.f ? log2f(total) : 0.f;
    if (!holds) return;
    if (A.zw >= 0) A.W[(long)bb * 64 + own] = own < A.wM && lo > NEG && sZ[own] > NEG ? lo - lt - sZ[own] : NEG;
    else if (own < A.nq) {
        const float v = lo > NEG ? exp2f(lo - lt) : 0.f;
        A.q[(long)bb * A.nq + own] = v;
        if (A.sel) { const unsigned long long k = ticket(v, A.rng, bb, own); if (k) atomicMax(A.sel + bb, k); }
    }
}

// The conditional of sample bb at the children c, c + 1, and what they draw
__device__ __forceinline__ void give(const LastArgs& A, int bb, int c, float v0, float v1) {
    const int n = A.s.n;
    float* const p = A.q + (long)bb * n + c;
    if (c < n) p[0] = v0;
    if (c + 1 < n) p[1] = v1;
    if (A.sel) {
        const unsigned long long k0 = c < n ? ticket(v0, A.rng, bb, c) : 0ull, k1 = c + 1 < n ? ticket(v1, A.rng, bb, c + 1) : 0ull;
        const unsigned long long k = k0 > k1 ? k0 : k1;
        if (k) atomicMax(A.sel + bb, k);
    }
}
// LAST's answers for the groups of four samples in `far` (bit q / 4), where a factor could be past fp32: each term's exponential its own --
// log2 of a term, a probability, is at most 0. By a warp, its children; W in `sW`
template <int KP>
__device__ __forceinline__ void far_last(const LastArgs& A, unsigned far, const unsigned* sA, const unsigned* sB, const float* sW) {
    const Own own;
    const Sum& s = A.s;
    const int lane = own.tid & 31, w = own.tid >> 5, g = lane >> 2, j0 = own.x * TN, q0 = own.y * A.Q, c = j0 + 8 * w + 2 * (lane & 3), j = min(c, s.N - 2);
    Lt<true> ltv;
    float lt[4][4], S[4][4];
    ltv.load(s, j0, w, lane);
    ltv.put(lt, s, j0, w, lane);
    logits_cols<KP>(S, lt, sA, sB, w, lane);
#pragma unroll 1
    for (int q = 0; q < min(A.Q, A.B - q0); q++) {
        if (!(far >> (q / 4) & 1)) continue;
        const long bb = q0 + q;
        float2 y = make_float2(0.f, 0.f);
        if (s.C) y = ldg2(s.C + (s.crow ? s.crow[bb] : bb) * s.cs + j);
        y.x = c < s.n ? y.x * LOG2E : NEG; y.y = c + 1 < s.n ? y.y * LOG2E : NEG;
        float v0 = 0.f, v1 = 0.f;
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const float o = sW[q * 64 + 16 * n + g + 8 * h];
                v0 += ex2(o + (S[n][2 * h] + y.x)); v1 += ex2(o + (S[n][2 * h + 1] + y.y));
            }
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) { v0 += shx(v0, o); v1 += shx(v1, o); }
        if (g == 0) give(A, bb, c, v0, v1);
    }
}

template <int KP>
__global__ void __launch_bounds__(NT) lp_last_kernel(const LastArgs A) {
    extern __shared__ __align__(128) unsigned raw[];
    using g_ = G<KP>;
    unsigned* const sA = raw; unsigned* const sB = sA + 2 * g_::AH;
    float* const sY = reinterpret_cast<float*>(sB + 2 * g_::BH); float* const sM = sY + max(A.Q, 4) * TN; float* const sW = sM + max(A.Q, 4);      // [Q][TN], [Q], [Q][64]
    const Sum& s = A.s;
    const int j0 = blockIdx.x * TN, q0 = blockIdx.y * A.Q, nq = min(A.Q, A.B - q0);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, tq = lane & 3;
    const long r = s.rows ? s.rows[q0] : q0;
    Fac<KP> fac;
    Lt<true> ltv;
    fac.first(s, r, j0, tid);
    float S[4][4], lt[4][4];                                             // m-tile n: the nodes 16 n + g, + 8; the children 8 w + 2 tq, + 1
    float2 cv[QW];
    const int c = j0 + 8 * w + 2 * tq, j = min(j0 + 2 * lane, s.N - 2);
    const bool in0 = j0 + 2 * lane < s.n, in1 = j0 + 2 * lane + 1 < s.n;
    ltv.load(s, j0, w, lane);
#pragma unroll
    for (int u = 0; u < QW; u++) {
        const long bb = q0 + min(w + (NT / 32) * u, nq - 1);
        cv[u] = make_float2(0.f, 0.f);
        if (s.C) cv[u] = ldg2(s.C + (s.crow ? s.crow[bb] : bb) * s.cs + j);
    }
    fac.second(s, r, j0, tid);
    ltv.put(lt, s, j0, w, lane);
    convert<KP>(s, j0, fac.a, fac.b, tid, sA, sB);
    float my[QW];
#pragma unroll
    for (int u = 0; u < QW; u++) { cv[u].x = in0 ? cv[u].x * LOG2E : NEG; cv[u].y = in1 ? cv[u].y * LOG2E : NEG; my[u] = fmaxf(cv[u].x, cv[u].y); }
#pragma unroll
    for (int o = 16; o; o >>= 1)
#pragma unroll
        for (int u = 0; u < QW; u++) my[u] = fmaxf(my[u], shx(my[u], o));
#pragma unroll
    for (int u = 0; u < QW; u++) {
        const int q = w + (NT / 32) * u;
        if (q < nq) {
            const float e = my[u] > NEG ? HEAD_Q - my[u] : 0.f;
            *reinterpret_cast<float2*>(sY + q * TN + 2 * lane) = make_float2(ex2(cv[u].x + e), ex2(cv[u].y + e));
            if (lane == 0) sM[q] = my[u];
        }
    }
    __syncthreads();
    logits_cols<KP>(S, lt, sA, sB, w, lane);
    float m[4][2];                                                       // (a node's largest over the warp's children)
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            float v = fmaxf(S[n][2 * h], S[n][2 * h + 1]);
            v = fmaxf(v, shx(v, 1)); v = fmaxf(v, shx(v, 2));
            m[n][h] = v;
            const float e = HEAD_Q - (v > NEG ? v : 0.f);
            S[n][2 * h] = ex2(S[n][2 * h] + e); S[n][2 * h + 1] = ex2(S[n][2 * h + 1] + e);
        }
    const float m0 = tq < 2 ? (tq ? m[1][0] : m[0][0]) : tq == 2 ? m[2][0] : m[3][0], m1 = tq < 2 ? (tq ? m[1][1] : m[0][1]) : tq == 2 ? m[2][1] : m[3][1];
    pdl_wait();
    float2 wv[QW];
#pragma unroll
    for (int u = 0; u < QW; u++) wv[u] = *reinterpret_cast<const float2*>(A.W + (long)(q0 + min(w + (NT / 32) * u, nq - 1)) * 64 + 2 * lane);
#pragma unroll
    for (int u = 0; u < QW; u++) { const int q = w + (NT / 32) * u; if (q < nq) *reinterpret_cast<float2*>(sW + q * 64 + 2 * lane) = wv[u]; }
    __syncthreads();
    unsigned far = 0;
#pragma unroll 1
    for (int q4 = 0; q4 < nq; q4 += 4) {                                 // (four samples at a time: past the last, nothing stored)
        float c0[4], c1[4], most = NEG;                                  // (over all nodes: a lane two of them)
#pragma unroll
        for (int u = 0; u < 4; u++)
            if (q4 + u < nq) { const float* const o = sW + (q4 + u) * 64 + 16 * tq + g; most = fmaxf(most, sM[q4 + u] + fmaxf(o[0] + m0, o[8] + m1)); }
        if (__builtin_expect(__any_sync(FULL, most > FAR_Q), 0)) { far |= 1u << (q4 / 4); continue; }       // (`far_last`'s)
#pragma unroll
        for (int u = 0; u < 4; u++) c0[u] = c1[u] = 0.f;
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    const float e = ex2(sW[(q4 + u) * 64 + 16 * n + g + 8 * h] + m[n][h] + sM[q4 + u] - 2.f * HEAD_Q);
                    c0[u] = fmaf(e, S[n][2 * h], c0[u]); c1[u] = fmaf(e, S[n][2 * h + 1], c1[u]);
                }
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1)
#pragma unroll
            for (int u = 0; u < 4; u++) { c0[u] += shx(c0[u], o); c1[u] += shx(c1[u], o); }
        if (g == 0)
#pragma unroll
            for (int u = 0; u < 4; u++)
                if (q4 + u < nq) {
                    const int bb = q0 + q4 + u;
                    const float2 e = *reinterpret_cast<const float2*>(sY + (q4 + u) * TN + 8 * w + 2 * tq);
                    give(A, bb, c, c0[u] * e.x, c1[u] * e.y);
                }
    }
    if (__builtin_expect(far, 0)) far_last<KP>(A, far, sA, sB, sW);
}

// Rows a session was given on the device, each of `most`: one outside ends the program -- reported at a later CUDA call, as torch's own
// indexing reports it -- where the kernels above would read another sample's values, or past the tensors
__global__ void lp_rows_kernel(const long* rows, long n, long most) {
    bool ok = true;
    for (long i = threadIdx.x + (long)blockDim.x * blockIdx.x; i < n; i += (long)blockDim.x * gridDim.x) ok = ok && rows[i] >= 0 && rows[i] < most;
    if (!ok) __assertfail("a row outside the batch, or the external parameters, it is of", "lowrank_path.cu", __LINE__, "lp_rows_kernel", 1);
}

// ================================================================================================================ host

int pad(int K) { return K <= 32 ? 32 : K <= 64 ? 64 : K <= 96 ? 96 : 128; }
int words(int KP) { return KP == 32 ? G<32>::WORDS : KP == 64 ? G<64>::WORDS : KP == 96 ? G<96>::WORDS : G<128>::WORDS; }

// How the kernels take a node vector of n children: log2 theta [M, N] (N: n rounded up to a multiple of 4, -inf past the last child), the
// low-rank terms (rank, columns of B, each child's column or an empty tensor), whether a prior over the children follows them
struct SumSpec {
    int M, N, n, nt = 0, K[2] = {0, 0}, W[2] = {0, 0};
    bool prior;
    torch::Tensor LT, map[2];
    SumSpec(torch::Tensor lt, int n_, std::vector<std::tuple<int, int, torch::Tensor>> terms, bool prior_) : M(lt.size(0)), N(lt.size(1)), n(n_), prior(prior_), LT(lt) {
        TORCH_CHECK(lt.is_cuda() && lt.scalar_type() == torch::kFloat32 && lt.is_contiguous() && M >= 1 && M <= 64 && N >= 4 && N % 4 == 0 && N <= 1024, "log2 theta: float32 [M <= 64, N <= 1,024], N a multiple of 4");
        TORCH_CHECK(n >= 1 && n <= N && N - n < 4 && (n == N || terms.empty()), "its children: N, or without low-rank terms up to 3 fewer");
        TORCH_CHECK(terms.size() <= 2 && (!prior || !terms.empty()), "two low-rank terms at most, a prior only with them");
        for (auto& [k, width, cols] : terms) {
            TORCH_CHECK(k >= 4 && k % 4 == 0, "a term's rank: a multiple of 4");
            K[nt] = k; W[nt] = width;
            if (cols.numel() > 0) {
                TORCH_CHECK(cols.is_cuda() && cols.scalar_type() == torch::kInt32 && cols.is_contiguous() && cols.numel() == N && (uintptr_t)cols.data_ptr() % 16 == 0, "a term's child columns: int32 [N]");
                map[nt] = cols;
            } else TORCH_CHECK(width == N, "a term's B: a column a child");
            nt++;
        }
        TORCH_CHECK(rank() <= 128, "a rank of 128 at most");
    }
    int rank() const { return K[0] + K[1]; }
    // what it was made of: another build of these kernels makes its own of them
    std::tuple<torch::Tensor, int, std::vector<std::tuple<int, int, torch::Tensor>>, bool> parts() const {
        std::vector<std::tuple<int, int, torch::Tensor>> terms;
        for (int t = 0; t < nt; t++) terms.emplace_back(K[t], W[t], map[t].defined() ? map[t] : torch::empty({0}, LT.options().dtype(torch::kInt32)));
        return {LT, n, terms, prior};
    }

    // whether a call's tensors (A0, B0, (A1, B1), (C)) lie as the kernels read them
    bool reads(const std::vector<torch::Tensor>& ts) const {
        if (ts.size() != 2 * (size_t)nt + prior) return false;
        for (size_t i = 0; i < ts.size(); i++) {
            const auto& t = ts[i];
            const bool c = i == 2 * (size_t)nt, b = i % 2 && !c;
            const int k = c ? 0 : i / 2, d = c ? 2 : 3;
            const long a = c ? 8 : b && map[k].defined() ? 4 : 16;       // (the pieces it is read in, bytes)
            if (!t.is_cuda() || t.scalar_type() != torch::kFloat32 || t.dim() != d || t.stride(d - 1) != 1) return false;
            if (d == 3 && t.stride(1) != t.size(2)) return false;
            if ((uintptr_t)t.data_ptr() % a || (t.size(0) > 1 && t.stride(0) * 4 % a)) return false;
        }
        return true;
    }
    // ... and are of its shapes: a row a sample, `rows` of those read by row, or one
    bool fits(const std::vector<torch::Tensor>& ts, long rows, long batch) const {
        if (!reads(ts)) return false;
        for (int t = 0; t < nt; t++) {
            const auto &A = ts[2 * t], &Bm = ts[2 * t + 1];
            if (A.size(1) != M || A.size(2) != K[t] || Bm.size(1) != K[t] || Bm.size(2) != W[t] || A.device() != LT.device() || Bm.device() != LT.device()) return false;
            if ((A.size(0) != rows && A.size(0) != 1) || (Bm.size(0) != rows && Bm.size(0) != 1)) return false;
        }
        if (prior) {
            const auto& C = ts[2 * nt];
            if (C.size(1) != n || (C.size(0) != batch && C.size(0) != 1) || C.device() != LT.device()) return false;
        }
        return true;
    }
};

struct BesideSpec { int kind, base, var, from; torch::Tensor at, cat; };
struct StepSpec { std::shared_ptr<SumSpec> s; bool up; int out; std::vector<BesideSpec> by; };

template <class A>
void launch(void (*fn)(const A), int bytes, dim3 grid, int threads, const A& args, cudaStream_t st, bool pdl) {
    static std::map<std::pair<int, void*>, int> most;                    // (a kernel's shared memory on a device: asked once a size)
    int dev;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    int& had = most[{dev, (void*)fn}];
    if (bytes > had) { C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)); had = bytes; }
    cudaLaunchConfig_t c = {};
    cudaLaunchAttribute at[1];
    c.gridDim = grid; c.blockDim = dim3(threads); c.dynamicSmemBytes = bytes; c.stream = st;
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = at; c.numAttrs = pdl ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&c, fn, args));
}
#define RUN(fn, KPV, extra, times, grid, threads, args, pdl) { \
        const int bytes_ = 4 * ((times) * words(KPV) + (extra)); \
        TORCH_CHECK(bytes_ <= SMEM_MOST, "a CTA's shared memory: ", bytes_); \
        launch(KPV == 32 ? fn<32> : KPV == 64 ? fn<64> : KPV == 96 ? fn<96> : fn<128>, bytes_, grid, threads, args, st, pdl); }

// One run of launches: up to ML steps, with F and W where there are such. Built once a plan, run every call.
struct Path {
    std::vector<StepSpec> st;
    std::shared_ptr<SumSpec> f, w;
    torch::Tensor f_pid, f_cat;
    int f_var = 0, f_out = 0, w_out = 0, from = -1, M0 = 1;
    bool ends = false;                                                   // (the last step's children: the target's input nodes)

    // the steps a launch holds at a rank
    static int holds(int rank) {
        const int kp = pad(rank);
        int n = 1;
        while (n < ML && 4 * (std::min(n + 1, 2) * words(kp) + PATH_WORDS + 4096 * std::max(n - 1, 0)) <= SMEM_MOST) n++;
        return n;
    }
    void begin(int row, int nodes) { from = row; M0 = nodes; }
    void step(std::shared_ptr<SumSpec> s, bool up, int out) {
        TORCH_CHECK(s->N <= 64 && (int)st.size() < ML, "a step: a sum of 64 children at most");
        st.push_back({s, up, out, {}});
    }
    void beside(int kind, torch::Tensor at, int base, torch::Tensor cat, int var, int made) {
        TORCH_CHECK(!st.empty() && (int)st.back().by.size() < NS && at.is_cuda() && at.is_contiguous() && at.numel() == st.back().s->N &&
                    at.scalar_type() == (kind == SEEN ? torch::kInt64 : torch::kInt32), "what stands beside a step: an entry a child");
        st.back().by.push_back({kind, base, var, made, at, cat});
    }
    void stale(std::shared_ptr<SumSpec> s, torch::Tensor pid, torch::Tensor cat, int var, int out) {
        TORCH_CHECK(!f && pid.is_cuda() && pid.scalar_type() == torch::kInt64 && pid.is_contiguous() && pid.numel() == s->N, "a wide sum's children's parameters: int64 [N]");
        f = s; f_pid = pid; f_cat = cat; f_var = var; f_out = out;
    }
    void above(std::shared_ptr<SumSpec> s, int out) { w = s; w_out = out; }
    void end() { ends = true; }

    // the samples a CTA of the wide sums takes where they read one row of the factors: as few as keep the CTAs within the SMs
    static int per(long tiles, long B) {
        const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        for (int q = 8; q < QM; q *= 2) if (tiles * ((B + q - 1) / q) <= sms) return q;
        return QM;
    }
    static const long* column(const torch::Tensor& m, long B) {
        if (m.numel() == 0) return nullptr;
        TORCH_CHECK(m.is_cuda() && m.scalar_type() == torch::kInt64 && m.numel() == B && m.is_contiguous(), "a map of rows: int64 [B]");
        return m.data_ptr<int64_t>();
    }
    // a sum's tensors of this call, from ts[at] on; maps: its samples' rows of the factors, of the prior
    static Sum fill(const SumSpec& sp, const std::vector<torch::Tensor>& ts, size_t& at, const std::vector<torch::Tensor>& maps, size_t& which, long B, bool& shared) {
        Sum s{};
        const long *rows = maps.empty() ? nullptr : column(maps[2 * which], B), *crow = maps.empty() ? nullptr : column(maps[2 * which + 1], B);
        which++;
        s.M = sp.M; s.N = sp.N; s.n = sp.n; s.K = sp.rank(); s.LT = sp.LT.data_ptr<float>();
        shared = true;
        auto row = [&](const torch::Tensor& t, const long* map) -> long {
            TORCH_CHECK(t.size(0) == 1 || map || t.size(0) == B, "a row a sample, one for all, or a map");
            return t.size(0) == 1 ? 0 : t.stride(0);
        };
        for (int t = 0; t < sp.nt; t++) {
            const auto &A = ts[at++], &Bm = ts[at++];
            TORCH_CHECK(A.size(1) == sp.M && A.size(2) == sp.K[t] && Bm.size(1) == sp.K[t] && Bm.size(2) == sp.W[t], "a term's tensors: [.., M, rank], [.., rank, columns]");
            s.t[t] = Term{A.data_ptr<float>(), Bm.data_ptr<float>(), sp.map[t].defined() ? sp.map[t].data_ptr<int>() : nullptr, row(A, rows), row(Bm, rows), sp.K[t], sp.W[t]};
            shared = shared && s.t[t].as == 0 && s.t[t].bs == 0;
        }
        if (sp.nt == 1) s.t[1] = s.t[0];
        s.mapped = sp.map[0].defined() || sp.map[1].defined();
        if (sp.prior) {
            const auto& C = ts[at++];
            TORCH_CHECK(C.size(1) == sp.N, "a prior: [.., N]");
            s.C = C.data_ptr<float>(); s.cs = row(C, crow);
        }
        s.rows = shared ? nullptr : rows;
        s.crow = s.cs != 0 ? crow : nullptr;
        return s;
    }

    // ts: W's tensors, F's, the steps'; maps: two a sum in that order (an empty one: the samples' own rows; none at all: of every sum); smaps: NS a
    // step, the columns the stored insides beside it are read from, or none at all; omap: ... the outsides it begins at; kept: F's normalizers are those stored (their columns: zmap)
    // -> the target's conditional over its input nodes [B, n]; with rng >= 0 a draw of it too: [B] int64, the node its low 32 bits
    std::vector<torch::Tensor> run(const std::vector<torch::Tensor>& ts, const std::vector<torch::Tensor>& maps, const torch::Tensor& omap, const std::vector<torch::Tensor>& smaps,
                                   const torch::Tensor& x, const torch::Tensor& miss, const torch::Tensor& nm, const torch::Tensor& no, const torch::Tensor& nz, bool kept, const torch::Tensor& zmap, long B, int64_t rng) {
        const long BS = nm.size(1);
        const c10::cuda::CUDAGuard guard(nm.device());
        const auto st_ = at::cuda::getCurrentCUDAStream();
        const cudaStream_t st = st_;
        TORCH_CHECK(nm.is_contiguous() && no.is_contiguous() && nz.is_contiguous() && no.size(1) == BS && nz.size(1) == BS && B >= 1 && B <= BS && nm.scalar_type() == torch::kFloat32, "the session's buffers: float32 [rows, samples]");
        TORCH_CHECK(x.is_cuda() && miss.is_cuda() && x.scalar_type() == torch::kInt64 && miss.scalar_type() == torch::kBool && x.dim() == 2 && miss.dim() == 2 && x.size(0) == B && miss.size(0) == B &&
                    (x.size(1) == 1 || (x.stride(1) == 1 && miss.stride(1) == 1)), "the evidence: int64 and bool [B, variables]");
        TORCH_CHECK((maps.empty() || maps.size() == 2 * (this->st.size() + (f != nullptr) + (w != nullptr))) && (smaps.empty() || smaps.size() == NS * this->st.size()), "two maps a sum, ", NS, " a step, or none");
        size_t at = 0, which = 0;
        bool sw = true, sf = true, dummy;
        Sum W{}, F{};
        if (w) W = fill(*w, ts, at, maps, which, B, sw);
        if (f) F = fill(*f, ts, at, maps, which, B, sf);
        const int npw = w ? 2 * ((w->N + TN - 1) / TN) : 0, npf = f ? 2 * ((f->N + TN - 1) / TN) : 0, np = std::max(std::max(npw, npf), 1);
        const auto o = nm.options();
        const bool last = w || ends;
        torch::Tensor P, Wt, q, sel;
        if (w) Wt = torch::empty({B, 64}, o);
        if (last) q = torch::empty({B, w ? w->n : this->st.back().s->n}, o);
        if (last && rng >= 0) sel = torch::empty({B}, o.dtype(torch::kInt64));
        auto* const draws = sel.defined() ? reinterpret_cast<unsigned long long*>(sel.data_ptr<int64_t>()) : nullptr;
        const unsigned long long key = (unsigned long long)rng * 0x9E3779B97F4A7C15ull + 1ull;
        if (w || f) {
            P = torch::empty({3, B, np, 64}, o);
            PartArgs A{};
            int nj = 0;
            if (w) { A.p[nj].s = W; A.p[nj].z = 1; A.p[nj].slot = 0; nj++; }
            if (f) { Part& p = A.p[nj++]; p.s = F; p.f = 1; p.z = !kept; p.slot = 1; p.var = f_var; p.cat = f_cat.data_ptr<float>(); p.pid = f_pid.data_ptr<int64_t>(); }
            A.x = x.data_ptr<int64_t>(); A.miss = miss.data_ptr<bool>(); A.xs = x.stride(0); A.ms = miss.stride(0);
            A.P = P.data_ptr<float>(); A.B = B; A.np = np;
            A.Q = sw && sf ? per(nj * (np + 1) / 2, B) : 1;
            const int kp = pad(std::max(w ? w->rank() : 0, f ? f->rank() : 0));
            const dim3 grid((np + 1) / 2, (B + A.Q - 1) / A.Q, nj);
            RUN(lp_part_kernel, kp, std::max(A.Q, 4) * (2 * TN + 6) + 16 * 16, 1, grid, NT, A, false)
        }
        {
            PathArgs A{};
            int kp = 32;
            const int nl = this->st.size();
            for (int i = 0; i < nl; i++) {
                const StepSpec& l = this->st[i];
                Step& T = A.st[i];
                T.s = fill(*l.s, ts, at, maps, which, B, dummy);
                T.nby = l.by.size(); T.up = l.up; T.out = l.out;
                for (int e = 0; e < T.nby; e++) {
                    const BesideSpec& b = l.by[e];
                    Beside& d = T.by[e];
                    d.kind = b.kind; d.base = b.base; d.var = b.var; d.from = b.from; d.map = smaps.empty() ? nullptr : column(smaps[NS * i + e], B);
                    if (b.kind == SEEN) { d.pid = b.at.data_ptr<int64_t>(); d.cat = b.cat.data_ptr<float>(); } else d.at = b.at.data_ptr<int>();
                }
                kp = std::max(kp, pad(l.s->rank()));
            }
            A.P = P.defined() ? P.data_ptr<float>() : nullptr; A.nm = nm.data_ptr<float>(); A.no = no.data_ptr<float>(); A.nz = nz.data_ptr<float>();
            A.x = x.data_ptr<int64_t>(); A.miss = miss.data_ptr<bool>(); A.xs = x.stride(0); A.ms = miss.stride(0); A.orow = column(omap, B); A.zrow = column(zmap, B);
            A.W = w ? Wt.data_ptr<float>() : nullptr; A.q = last && !w ? q.data_ptr<float>() : nullptr; A.sel = draws; A.rng = key;
            A.BS = BS; A.nl = nl; A.halves = std::min(nl, 2); A.np = np; A.npw = npw; A.npf = npf;
            A.zf = f && !kept ? 1 : -1; A.nf = f ? 2 : -1; A.zw = w ? 0 : -1;
            A.frow = f_out; A.fM = f ? f->M : 0; A.wrow = w_out; A.wM = w ? w->M : 0; A.start = from; A.M0 = M0; A.nq = last && !w ? this->st.back().s->n : 0;
            RUN(lp_path_kernel, kp, PATH_WORDS + 4096 * std::max(nl - 2, 0), A.halves, dim3((unsigned)B), 2 * NT, A, w || f)
        }
        if (w) {
            LastArgs A{};
            A.s = W; A.W = Wt.data_ptr<float>(); A.q = q.data_ptr<float>(); A.sel = draws; A.rng = key; A.B = B;
            A.Q = sw ? per((w->N + TN - 1) / TN, B) : 1;
            const dim3 grid((w->N + TN - 1) / TN, (B + A.Q - 1) / A.Q);
            RUN(lp_last_kernel, pad(w->rank()), std::max(A.Q, 4) * (TN + 1 + 64), 1, grid, NT, A, true)
        }
        TORCH_CHECK(at == ts.size(), "the call's tensors: as many as its sums take");
        if (!last) return {};
        if (rng >= 0) return {q, sel};
        return {q};
    }
};

#include "lowrank_walk.cuh"

void check_rows(const torch::Tensor& rows, int64_t most) {
    TORCH_CHECK(rows.is_cuda() && rows.scalar_type() == torch::kInt64 && rows.dim() == 1 && rows.is_contiguous(), "rows: int64 [B] on the device");
    const c10::cuda::CUDAGuard guard(rows.device());
    const long n = rows.numel();
    lp_rows_kernel<<<std::min<long>((n + 255) / 256, 64), 256, 0, at::cuda::getCurrentCUDAStream()>>>(rows.data_ptr<int64_t>(), n, most);
    C10_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("check_rows", &check_rows);
    py::class_<SumSpec, std::shared_ptr<SumSpec>>(m, "Sum").def(py::init<torch::Tensor, int, std::vector<std::tuple<int, int, torch::Tensor>>, bool>()).def("reads", &SumSpec::reads).def("fits", &SumSpec::fits).def("parts", &SumSpec::parts).def_property_readonly("rank", &SumSpec::rank);
    py::class_<Path>(m, "Path").def(py::init<>()).def_static("holds", &Path::holds).def("begin", &Path::begin).def("step", &Path::step).def("beside", &Path::beside)
        .def("stale", &Path::stale).def("above", &Path::above).def("end", &Path::end).def("run", &Path::run);
    py::class_<Walk>(m, "Walk").def(py::init<>()).def("sum", &Walk::sum).def("answer", &Walk::answer).def("seen", &Walk::seen).def("step", &Walk::step).def("read", &Walk::read).def("beside", &Walk::beside).def("above", &Walk::above)
        .def("cut", &Walk::cut).def_readonly("tiles", &Walk::tiles).def_readonly("steps", &Walk::steps).def_readonly("besides", &Walk::besides).def_readonly("reads", &Walk::reads).def("run", &Walk::run).def("beam", &Walk::beam);
    m.attr("ANSWERS") = WANS; m.attr("STEPS") = WSTEP; m.attr("SLOTS") = USLOT; m.attr("SUMS") = WSUM; m.attr("TILES") = WTILE; m.attr("BESIDES") = WBY; m.attr("READS") = WREAD; m.attr("BEAM_ROWS") = RB; m.attr("BEAM_OFFERS") = BOFF;
    m.attr("STORED") = (int)STORED; m.attr("SEEN") = (int)SEEN; m.attr("HERE") = (int)HERE; m.attr("BESIDE") = NS;
}

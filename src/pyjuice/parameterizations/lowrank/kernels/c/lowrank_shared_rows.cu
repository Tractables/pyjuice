// `LowRank`'s "exp_sum" form over SHARED ROWS (`shared_rows.py`): the samples of a block row read ONE row of the factors
// (`external_params_rows`), each with its own prior over the children (`child_log_prior`'s C), and the node vectors of a FAMILY
// (a group entry of several nodes: one slice of the tensors, one run of parameters theta) differ only in their
// children's values and their own flows. The scale of the fp16-ROUNDED factors, as `lowrank_exp_sum_h.cu` makes it:
//
//     L'[i, j] = log2 theta[i, j] + (A' B')[i, j]        A' = fl16(log2 e A_r), B' = fl16(B_r): one fp16 MMA a k16
//     Z_s[i] = sum_j 2^(L' + c'_s)        n_vs[i] = sum_j 2^(L' + c'_s + ch'_vs)        (c' = log2 e C_s; ch'_vs the
//                                                                                        member's child values, log2)
//     node value log(n / Z); log Z kept for the backward
//
// PREP (the samples' tables by their POSITION p in the rows' order -- a row's samples contiguous, read without the
// order): `sr_items_kernel` the work lists and the order's inverse; `sr_theta_kernel` LT [F][64][NP] = log2 theta (-inf
// where theta is 0, past M / N); `sr_em_kernel` U [F][3][B][NP] = c' + ch'_v (v = 0, 1) and c' (slot 2) -- the circuit's
// [rows, batch] turned through shared memory: contiguous children a sample -- and their maxima over the children MXU
// [F][3][B]; `sr_terms_kernel` the backward's node terms AL [F][B][65] float4 = (lu'_0, lu'_1, a2', rho_0) a node
// (lu'_v = log2 (f_v / (n_v Z)), a2' = log2 ((f_0 + f_1) / Z), rho_v = f_v / (f_0 + f_1)) and a header (sign, flags, the
// members' skip thresholds), RH [F][B][64] = rho_1, and each row's bound SCE [F][R] on its gradient (fp16 G in units of
// 2^E: |G| <= 1).
//
// DIRECT (no `sr_em_kernel`): where the children's values are read in place without a turn -- a SOURCE (a sample's row,
// each member's children a run in it: `vsrc[s vstride + vrows[cr_v] + j]`), or the circuit's rows of a layer of ONE chunk
// (`vsrc[vrows[cr_v + j] B + s]`: 64 children a sample) -- the forward reads C and the children's values itself, makes
// c' and U_v as `sr_em_kernel` does, bit for bit (each vector's largest value found first: a pass over the item's samples,
// or the one chunk's), and writes U and MXU for the backward as it goes: one read of the inputs instead of two.
//
// FORWARD (`sr_fw_kernel`): a CTA an ITEM (a row r, up to QF of its samples: its logits made once for them -- QF as the
// registers allow, a lane holding 6 QF of the sums) of a family, item-major; 16 warps, warp w the nodes 16 (w & 3)
// .. + 15 and the children 16 (w >> 2) .. + 15 of each 64-child chunk, warp q sample q's vectors. B_r and the vectors
// streamed through raw fp32 stages (cp.async; each thread converts the bytes it copied, then copies a later chunk's
// into them -- no barrier between a stage's landing, its conversion and its reuse; ONE barrier a chunk: the converted
// B' and the samples' factors double-buffered, chunk c + 1's made after chunk c's sums); the logits one MMA a k16 (log2
// theta its first C operand); each row's terms E = 2^(L' - m + HEAD) (m the warp's running max of the row) times each
// sample's factors y = 2^(c' - max c' + HEAD), u_v = 2^(U_v - max U_v + HEAD), summed on the CUDA cores in fp32; the
// four warps of a row's children combined at the end. The row's first item keeps A' and B' (fp16) for the backward.
// No exponential a sample, then -- and factors that flush to 0 where a sample's children (those its prior and its evidence
// leave it) all score far under the row's best: a sum too small to be sure of (SURE), if it has a term at all
// (`with_terms`), is made again by its terms' own exponentials (`far_sums`), and the vector's maximum in MXU set to -inf, for
// the backward to skip none of its children.
//
// BACKWARD (`sr_bw_kernel`; EFL: the children's flows wanted -- else neither made nor stored, dC alone from the sums over
// the nodes): a CTA a (chunk of BTN = 64 children, family, run of items), TWO CTAs an SM (8 warps each:
// while one stages an item's operands the other computes -- nothing double-buffered); warp w ALL 64 nodes of the
// children 8 w .. 8 w + 7 (four m-tiles, one n-tile): a sum over the nodes is the warp's own -- no shared-memory adds;
// F+ and W in registers over the run. An item's A', B' (the forward's copies; three terms: B raw into each warp's
// registers, split there) and its samples' node terms staged, a sample's children's values a sample ahead
// (registers); the logits, then each sample: q_v =
// 2^(L' + U_v + lu'_v) (a warp's children without member v's mass skipped), t = 2^(L' + c' + a2') -- an exponential
// each, exact --, G += sign (q_0 + q_1 - t), the statistics (a negative sample's phases exchanged), the element flows
// and dC (a reduce-scatter over the warp's lanes, stored). Then dA = G B'^T (the chunk's part added: red.v2), dB = ln 2
// A'^T G (the chunk's own: stored) from G split hi + 2^-11 lo (fp16 each, units of 2^-E: ~2^-22 of G, and 11 more bits
// of range -- an edge's flow difference is a probability: a lone fp16 G lost the small ones, the "others" column's sum).
//
// MASS (-DSR_MASS: a module of its own, the backward alone, with the gradients). A node's mass is what its scores give its
// children without theta, E[i] = sum_j 2^(L0 + c'), L0 = A' B'. Where the weights above the nodes have it
// (`TensorCircuit.register_child_mass`), a sample's gradient d_s[i] with respect to log E_s[i] is the children's shares of E
// in their scores': w_s[i, j] = d_s[i] 2^(L0[i, j] + c'_s[j]) / E_s[i], added to G and, summed over the nodes, to dC; the
// statistics take none of it. The samples of an item have one L0 -- w_s a matrix of the item times two vectors a sample:
//     w_s = P u_s v_s^T,   P = 2^(L0 - m_i),   u_s = d_s[i] 2^(m_i - (log2 E_s[i] - max c'_s)),   v_s = 2^(c'_s - max c'_s)
// (m_i = log2 E - max c' of the item's first sample: P about 1 at most) -- so that a pass of its own over the samples, ahead
// of the others', makes them with two multiply-adds an element and no exponential: H = sum_s u_s v_s^T, G starting from P H;
// P^T u_s, kept in the warp's own part of G's room until the sample's dC is stored. The children's c' lie there too, staged
// with the item's other operands: that pass is too short to hide a load. An item whose scores span more than these factors
// can (P past 2^64, u's exponent past +-32: such a u is written infinite) takes w's own exponentials instead (`mass_direct`,
// out of line: in line, though never run, it cost the kernel a twentieth of its time). `sr_terms_kernel` writes u in rho_1's
// place (rho_1 = 1 - rho_0; a lane's eight nodes together), max c'_s beside it, and past all of it the m_i, by the item's
// first position; the bound on G counts |d|.
//
// Layouts: the circuit's buffers [rows, batch]; theta block-major (`LowRank._geometry`'s grid); the factors by TERM
// (`LowRank`'s `terms`; one term: the pair (A, B)), up to NTERM, ranks K_t (the first K_0 ranks term 0's): A_t,r [M][K_t],
// B_t,r [K_t][W_t], child j's column map_t[j] (or j: W_t = N); C_s [N] (fp32, inner axes contiguous); the families' table
// int64 (`shared_rows.py`'s T_* fields).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <math_constants.h>

namespace {

#define NEG (-CUDART_INF_F)
constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2 = 0.6931471805599453f;
constexpr float HEAD = 47.f;                   // the forward's headroom bits a factor (2 x 47 + 10 < 128)
constexpr float SKIP2 = 433.f;                 // 300 nats in bits: a member's children this far under its largest U carry nothing
                                               // of a sum the forward was sure of
constexpr unsigned FULL = 0xffffffffu;
#ifdef SR_MASS
constexpr bool MASS = true;                    // the backward that carries the gradient through the nodes' masses too
#else
constexpr bool MASS = false;
#endif
constexpr float MASS_P = 18446744073709551616.f, MASS_U = 32.f;    // (MASS) the factors' reach: P <= 2^64, |log2 of u's scale|
constexpr int RHS = MASS ? 68 : 64;            // words a sample of RH: rho_1 (MASS: u, then max c' and 3 unused)

// the families' table (int64 a field: `shared_rows.py`): each term's fields (TF_N of them: its tensors and their row
// strides, its rank, its B's columns, its map -- 0: none --, its gradients' destinations), then the family's (MASS: and
// its samples' log masses and the gradients with respect to them, [B, M] each with a row stride -- 0: none)
enum : int { TF_A = 0, TF_AS, TF_B, TF_BS, TF_K, TF_W, TF_MAP, TF_GA, TF_GAS, TF_GB, TF_GBS, TF_N };
constexpr int NTERM = 2;                       // the terms a family may have
enum : int { T_TERM = 0, T_C = NTERM * TF_N, T_CS, T_P0, T_NV, T_NID0, T_NID1, T_CR0, T_CR1, T_GC, T_GCS, T_PF, T_DN0,
             T_DN1, T_END, T_LM = T_END, T_LMS, T_DM, T_DMS, T_END_MASS };
constexpr int F_STRIDE = MASS ? T_END_MASS : T_END;

constexpr int NW = 16, NT = NW * 32;           // a CTA's warps, threads (both kernels)
constexpr int FTN = 64, QF = 5;                // the forward's children a chunk, samples an item
constexpr int BTN = 64, QB = 10;               // the backward's children a CTA, samples an item
constexpr int NWB = 8, NTB = NWB * 32;         // the backward's warps, threads (two CTAs an SM)

// G's layout in shared memory (the backward): row r (a node) of 64 halves, its 16-byte piece c (8 children) stored at
// piece c ^ (r & 7) -- the eight rows an ldmatrix / stmatrix matrix reads or writes hit eight different pieces, every bank
// once, without padding the rows
__device__ __forceinline__ uint32_t g_at(uint32_t base, int r, int c) { return base + (r * 32 + 4 * (c ^ (r & 7))) * 4; }

// a float max through int atomics (the order of floats as ints: negatives' magnitudes flipped)
__device__ __forceinline__ int enc_max(float x) { const int i = __float_as_int(x); return i >= 0 ? i : i ^ 0x7fffffff; }
__device__ __forceinline__ float dec_max(int i) { return __int_as_float(i >= 0 ? i : i ^ 0x7fffffff); }
constexpr int ENC_NEG_INF = (int)(0xff800000u ^ 0x7fffffffu);

// The offset of theta[i, j] (and of its flow, its denominator) in the node vector's block-major run
__device__ __forceinline__ long grid_at(int i, int j, int Nb, int cbs, int bs) {
    const int lbs = __ffs(bs) - 1, lcbs = __ffs(cbs) - 1;                   // (block sizes are powers of two)
    return (((long)(i >> lbs) * Nb + (j >> lcbs)) << (lcbs + lbs)) + ((long)(j & (cbs - 1)) << lbs) + (i & (bs - 1));
}

__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&v);
}
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }

// fp16 m16n8k16 (fp32 accumulation): C given apart (the logits' log2 theta) or accumulated into D
__device__ __forceinline__ void mma_c(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1, const float (&c)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
__device__ __forceinline__ void mma_acc(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// ldmatrix / stmatrix (8 x 8 b16 matrices; lane i addresses row i % 8 of matrix i / 8)
__device__ __forceinline__ void ldsm4(unsigned (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(unsigned (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm2(unsigned (&r)[2], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm2t(unsigned (&r)[2], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(a) : "memory");
}
__device__ __forceinline__ void stsm4t(uint32_t p, unsigned a, unsigned b, unsigned c, unsigned d) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 ::"r"(p), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ void stsm4(uint32_t p, unsigned a, unsigned b, unsigned c, unsigned d) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                 ::"r"(p), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}

// cp.async: 16 (cg), 8 or 4 (ca) bytes, zeros past `bytes` of the source (none read at 0)
__device__ __forceinline__ void cp_async16(uint32_t sa, const void* g, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa), "l"(g), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_async8(uint32_t sa, const void* g, int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(sa), "l"(g), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_async4(uint32_t sa, const void* g, int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(sa), "l"(g), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

// global float adds (no result)
__device__ __forceinline__ void red_add(float* p, float a) {
    asm volatile("red.global.add.f32 [%0], %1;" ::"l"(p), "f"(a) : "memory");
}
__device__ __forceinline__ void red_add2(float* p, float a, float b) {
    asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(a), "f"(b) : "memory");
}

// a family's term t: its fields, and row r of its tensors (A_t,r [M][K], B_t,r [K][W]; null where absent)
__device__ __forceinline__ const long* term_of(const long* fb, int t) { return fb + T_TERM + t * TF_N; }
__device__ __forceinline__ const float* term_A(const long* tf, int r) {
    return reinterpret_cast<const float*>(tf[TF_A]) + (long)r * tf[TF_AS];
}
__device__ __forceinline__ const float* term_B(const long* tf, int r) {
    return reinterpret_cast<const float*>(tf[TF_B]) + (long)r * tf[TF_BS];
}
__device__ __forceinline__ float* term_gA(const long* tf, int r) {
    return tf[TF_GA] ? reinterpret_cast<float*>(tf[TF_GA]) + (long)r * tf[TF_GAS] : nullptr;
}
__device__ __forceinline__ float* term_gB(const long* tf, int r) {
    return tf[TF_GB] ? reinterpret_cast<float*>(tf[TF_GB]) + (long)r * tf[TF_GBS] : nullptr;
}

// ============================================================================================================== prep

// LT [F][64][NP]: log2 theta of each family's run (-inf where theta is 0, past M and N); and the forward's maxima (`mx`,
// n_init ints) set to -inf
__global__ void __launch_bounds__(256) sr_theta_kernel(const float* __restrict__ params, const long* __restrict__ tab,
                                                       float* __restrict__ LT, int* __restrict__ mx, long n_init, int M,
                                                       int N, int NP, int Nb, int cbs, int bs) {
    const int f = blockIdx.y;
    const long x = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (f == 0 && x < n_init) mx[x] = ENC_NEG_INF;
    if (x >= 64L * NP) return;
    const int i = (int)(x / NP), j = (int)(x - (long)i * NP);
    float v = NEG;
    if (i < M && j < N) {
        const float th = params[tab[(long)f * F_STRIDE + T_P0] + grid_at(i, j, Nb, cbs, bs)];
        v = th > 0.f ? log2f(th) : NEG;
    }
    LT[(long)f * 64 * NP + x] = v;
}

// U [F][3][B][NP] by position: slot v (a member) = log2 e (C_s[j] + its child value), slot 2 = log2 e C_s[j] (0 without
// C; -inf past N); MXU [F][3][B] their max over the children. A block a tile of 32 children x 32 samples of a (family,
// member), turned through shared memory (the circuit's rows read 32 samples a warp, U written 32 children a warp)
// (sstride > 0: the children's values from a SOURCE in samples' rows -- child j of sample s at emars[s sstride +
//  crow[cr + j]], `crow` then the members' children's offsets in a row: an input distribution's evidence read in place
//  of the circuit's rows, `Distribution.value_source` -- read along the children, no turn through shared memory)
__global__ void __launch_bounds__(256) sr_em_kernel(const float* __restrict__ emars, const long* __restrict__ tab,
                                                    const long* __restrict__ crow, const long* __restrict__ pos,
                                                    float* __restrict__ U, int* __restrict__ MXU, int B, int N, int NP,
                                                    long sstride) {
    __shared__ float tile[32][33];
    const int f = blockIdx.z >> 1, v = blockIdx.z & 1;
    const long* fb = tab + (long)f * F_STRIDE;
    if (v >= (int)fb[T_NV]) return;
    const long cr = fb[T_CR0 + v];
    const float* C = reinterpret_cast<const float*>(fb[T_C]);
    const long cs = fb[T_CS];
    const int j0 = blockIdx.x * 32, s0 = blockIdx.y * 32, tx = threadIdx.x, ty = threadIdx.y;
    if (sstride == 0) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int j = j0 + ty + 8 * k, s = s0 + tx;
            tile[ty + 8 * k][tx] = (j < N && s < B) ? emars[crow[cr + j] * (long)B + s] : NEG;
        }
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int s = s0 + ty + 8 * k, j = j0 + tx;
        if (s >= B) continue;                                    // (a warp's: one sample)
        const long ps = pos[s];
        const float c = j < N ? (C != nullptr ? C[(long)s * cs + j] * LOG2E : 0.f) : NEG;
        const float x = sstride == 0 ? tile[tx][ty + 8 * k] : (j < N ? emars[(long)s * sstride + crow[cr + j]] : NEG);
        const float u = j < N ? fmaf(x, LOG2E, c) : NEG;
        U[(((long)f * 3 + v) * B + ps) * NP + j] = u;
        if (v == 0) U[(((long)f * 3 + 2) * B + ps) * NP + j] = c;
        float mu = u, mc = c;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            mu = fmaxf(mu, __shfl_xor_sync(FULL, mu, o));
            mc = fmaxf(mc, __shfl_xor_sync(FULL, mc, o));
        }
        if (tx == 0) {
            atomicMax(MXU + ((long)f * 3 + v) * B + ps, enc_max(mu));
            if (v == 0) atomicMax(MXU + ((long)f * 3 + 2) * B + ps, enc_max(mc));
        }
    }
}

// The backward's node terms by position (log2; -inf where a flow is 0): AL [F][B][65] = (lu'_0, lu'_1, a2', rho_0) a
// node (64: past M none) and a header (the sample's gradient sign, its flags -- 1: its statistics wanted, 2: its sign
// negative --, the members' skip thresholds max U_v - SKIP2), RH [F][B][64] = rho_1; and SCE [F][R] = max over a row's
// samples and nodes of log2 (|sign| (f_0 + f_1)) (the fp16 G's scale). A block a tile of 32 nodes x 32 samples of a
// family, turned through shared memory
__global__ void __launch_bounds__(256) sr_terms_kernel(const float* __restrict__ nflows, const float* __restrict__ nmars,
                                                       const float* __restrict__ LZ, const long* __restrict__ tab,
                                                       const long* __restrict__ rows, const long* __restrict__ pos,
                                                       const float* __restrict__ gsign, const float* __restrict__ ssign,
                                                       const bool* __restrict__ pmask, const int* __restrict__ MXU,
                                                       float4* __restrict__ AL, float* __restrict__ RH,
                                                       int* __restrict__ SCE, int B, int M, int R,
                                                       const long* __restrict__ order, const long* __restrict__ rstart,
                                                       float* __restrict__ MI) {
    __shared__ float tf[2][32][33], tm[2][32][33];
    const int f = blockIdx.z;
    const long* fb = tab + (long)f * F_STRIDE;
    const int nv = (int)fb[T_NV];
    const int i0 = blockIdx.x * 32, s0 = blockIdx.y * 32, tx = threadIdx.x, ty = threadIdx.y;
#pragma unroll
    for (int v = 0; v < 2; v++)
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int i = i0 + ty + 8 * k, s = s0 + tx;
            const bool ok = v < nv && i < M && s < B;
            const long at = ok ? (fb[T_NID0 + v] + i) * (long)B + s : 0;
            tf[v][ty + 8 * k][tx] = ok ? nflows[at] : NEG;
            tm[v][ty + 8 * k][tx] = ok ? nmars[at] : NEG;
        }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int s = s0 + ty + 8 * k, i = i0 + tx;
        if (s >= B) continue;                                    // (a warp's: one sample)
        const float lz = i < M ? LZ[((long)f * B + s) * M + i] : NEG;
        float lu[2], lw[2];
#pragma unroll
        for (int v = 0; v < 2; v++) {
            const float lf = tf[v][tx][ty + 8 * k], ln = tm[v][tx][ty + 8 * k];
            const bool live = lf > NEG && lz > NEG;
            lu[v] = (live && ln > NEG) ? (lf - ln - lz) * LOG2E : NEG;
            lw[v] = live ? (lf - lz) * LOG2E : NEG;
        }
        const float mx = fmaxf(lw[0], lw[1]);
        const float a2 = mx > NEG ? mx + log2f(exp2f(lw[0] - mx) + exp2f(lw[1] - mx)) : NEG;
        const long ps = pos[s];
        AL[((long)f * B + ps) * 65 + i] = make_float4(lu[0], lu[1], a2, a2 > NEG ? exp2f(lw[0] - a2) : 0.f);
        float ld = NEG;                                          // (MASS) log2 |d|, d the gradient with respect to log E
        if constexpr (MASS) {
            const float* const lm = reinterpret_cast<const float*>(fb[T_LM]);
            const int at = 8 * (i & 7) + (i >> 3);               // (a lane of the backward: the nodes g + 8 h)
            float u = 0.f, m = 0.f;
            const long a = rstart[rows != nullptr ? rows[s] : s], p0 = a + (ps - a) / QB * QB;     // (its item's first)
            if (lm != nullptr && i < M) {
                const int* const mc = MXU + ((long)f * 3 + 2) * B;
                const float e0 = lm[order[p0] * fb[T_LMS] + i], es = lm[(long)s * fb[T_LMS] + i];
                const float d = reinterpret_cast<const float*>(fb[T_DM])[(long)s * fb[T_DMS] + i];
                if (e0 > NEG) m = e0 * LOG2E - dec_max(mc[p0]);
                if (d != 0.f && es > NEG) {
                    const float x = m - (es * LOG2E - dec_max(mc[ps]));
                    u = fabsf(x) <= MASS_U ? d * exp2f(x) : CUDART_INF_F;
                    ld = log2f(fabsf(d));
                }
            }
            RH[((long)f * B + ps) * RHS + at] = u;
            if (i == 0) RH[((long)f * B + ps) * RHS + 64] = dec_max(MXU[((long)f * 3 + 2) * B + ps]);
            if (ps == p0) MI[((long)f * B + ps) * 64 + at] = m;
        } else {
            RH[((long)f * B + ps) * RHS + i] = a2 > NEG ? exp2f(lw[1] - a2) : 0.f;
        }
        if (i == 0) {
            const int fl = (pmask == nullptr || pmask[s] ? 1 : 0) | (ssign != nullptr && ssign[s] < 0.f ? 2 : 0);
            AL[((long)f * B + ps) * 65 + 64] = make_float4(
                gsign != nullptr ? gsign[s] : 1.f, (float)fl, dec_max(MXU[((long)f * 3) * B + ps]) - SKIP2,
                nv > 1 ? dec_max(MXU[((long)f * 3 + 1) * B + ps]) - SKIP2 : CUDART_INF_F);
        }
        if (SCE != nullptr) {
            float l = (i < M && a2 > NEG) ? a2 + lz * LOG2E : NEG;        // log2 (f_0 + f_1)
            if constexpr (MASS) {                                // log2 (|sign| (f_0 + f_1) + |d|), a node
                const float gs = gsign != nullptr ? fabsf(gsign[s]) : 1.f;
                l = (l > NEG && gs > 0.f) ? l + log2f(gs) : NEG;
                const float hi = fmaxf(l, ld);
                l = hi > NEG ? hi + log2f(1.f + exp2f(fminf(l, ld) - hi)) : NEG;
            }
#pragma unroll
            for (int o = 16; o; o >>= 1) l = fmaxf(l, __shfl_xor_sync(FULL, l, o));
            if (tx == 0 && l > NEG) {
                const float gs = !MASS && gsign != nullptr ? fabsf(gsign[s]) : 1.f;
                if (gs > 0.f) atomicMax(SCE + (long)f * R + (rows != nullptr ? rows[s] : s), enc_max(l + log2f(gs)));
            }
        }
    }
}

// The work lists from the rows' sample ranges (`rstart`, the samples sorted by row): the forward's items (a row's
// samples in runs of qf; none for an empty row) and the backward's (runs of qb; an empty row one empty item) -- int4
// (row, first, end, the row's first item), row -1 past the last. One CTA (a scan over the rows)
__global__ void __launch_bounds__(1024) sr_items_kernel(const long* __restrict__ rstart, int R, int4* __restrict__ itf,
                                                        int nf_max, int qf, int4* __restrict__ itb, int nb_max, int qb,
                                                        const long* __restrict__ order, long* __restrict__ pos, int B) {
    __shared__ int sf[1024], sb[1024];
    __shared__ int basef, baseb;
    const int t = threadIdx.x;
    if (t == 0) basef = baseb = 0;
    __syncthreads();
    for (int r0 = 0; r0 < R; r0 += 1024) {
        const int r = r0 + t;
        int a = 0, cnt = 0;
        if (r < R) {
            a = (int)rstart[r];
            cnt = (int)rstart[r + 1] - a;
        }
        const int nfi = r < R ? (cnt + qf - 1) / qf : 0;
        const int nbi = r < R ? max(1, (cnt + qb - 1) / qb) : 0;
        sf[t] = nfi;
        sb[t] = nbi;
        __syncthreads();
        for (int o = 1; o < 1024; o <<= 1) {
            const int xf = t >= o ? sf[t - o] : 0, xb = t >= o ? sb[t - o] : 0;
            __syncthreads();
            sf[t] += xf;
            sb[t] += xb;
            __syncthreads();
        }
        const int of = basef + sf[t] - nfi, ob = baseb + sb[t] - nbi;
        for (int k = 0; k < nfi; k++)
            if (of + k < nf_max) itf[of + k] = make_int4(r, a + k * qf, min(a + (k + 1) * qf, a + cnt), k == 0);
        for (int k = 0; k < nbi; k++)
            if (ob + k < nb_max) itb[ob + k] = make_int4(r, a + k * qb, min(a + (k + 1) * qb, a + cnt), k == 0);
        __syncthreads();
        if (t == 1023) {
            basef += sf[1023];
            baseb += sb[1023];
        }
        __syncthreads();
    }
    for (int k = basef + t; k < nf_max; k += 1024) itf[k] = make_int4(-1, 0, 0, 0);
    for (int k = baseb + t; k < nb_max; k += 1024) itb[k] = make_int4(-1, 0, 0, 0);
    for (int p = t; p < B; p += 1024) pos[order[p]] = p;
}

// The backward's start: SCE set to -inf; each family's dA rows zeroed where the destinations are fresh (the chunks add
// their parts)
// SCE [F][R] = -inf; where `zero`, each term's dA row and the dB row of a term read through a map (both added into
// atomically) zeroed -- a CTA a (row, family)
__global__ void __launch_bounds__(256) sr_bw_init_kernel(const long* __restrict__ tab, int R, int M,
                                                         int* __restrict__ SCE, int zero) {
    const int r = blockIdx.x, f = blockIdx.y;
    if (threadIdx.x == 0) SCE[(long)f * R + r] = ENC_NEG_INF;
    if (!zero) return;
    const long* fb = tab + (long)f * F_STRIDE;
    for (int t = 0; t < NTERM; t++) {
        const long* tf = term_of(fb, t);
        const int kt = (int)tf[TF_K];
        if (kt == 0) continue;
        float* const gA = term_gA(tf, r);
        if (gA != nullptr)
            for (int e = threadIdx.x; e < M * kt; e += blockDim.x) gA[e] = 0.f;
        float* const gB = term_gB(tf, r);
        if (gB != nullptr && tf[TF_MAP] != 0)
            for (long e = threadIdx.x; e < (long)kt * tf[TF_W]; e += blockDim.x) gB[e] = 0.f;
    }
}

// ============================================================================================================== forward

// TERMS 1: the factors rounded to fp16 (the default precision); 3: each split hi + lo (lo = fl16(2^11 (x - hi)): no
// subnormals), the logits hi hi + 2^-11 (hi lo + lo hi) -- ~2^-22 a factor, fp32's ("fp32"), three MMAs a k16
template <int KP, int TERMS>
struct FwGeo {
    static_assert(KP == 32 || KP == 64, "ranks padded to 32 or 64");
    static_assert(TERMS == 1 || TERMS == 3, "one term or three");
    static constexpr int KS = KP / 16;                        // the MMAs' k-steps
    static constexpr int NS = TERMS == 3 ? 1 : 2;             // raw stages (the three terms' B' takes the second's room)
    static constexpr int TA = TERMS == 3 ? 2 : 1;             // fp16 parts a factor (hi, lo)
    static constexpr int AROW = KP / 2 + 4;                   // words a row of A' [64][KP + 8 halves]
    static constexpr int BROW = FTN / 2 + 4;                  // words a rank row of B' [KP][64 + 8 halves]
    static constexpr int RAW = KP * FTN;                      // floats a raw stage of B
    static constexpr int VRAW = QF * 3 * FTN;                 // floats a raw stage of the samples' vectors
    static constexpr int BH = KP * BROW;                      // words a part of a B' buffer
    static constexpr int AH = 64 * AROW;                      // words a part of A'
    static constexpr int YV = QF * 3 * FTN;                   // floats a buffer of the factors y, u
    static constexpr int WORDS = NS * RAW + NS * VRAW + 2 * TA * BH + TA * AH + 2 * YV;
    static constexpr int SCR = 4 * QF * 3 * 64 + 4 * 64 + 4 * QF;  // the epilogue's (over the raw stages, B')
    static_assert(SCR <= NS * (RAW + VRAW) + 2 * TA * BH, "the epilogue's scratch within the raw stages and B'");
    static_assert(WORDS * 4 <= 101376, "a CTA's shared memory");
};

constexpr float LO_UP = 2048.f, LO_DOWN = 1.f / 2048.f;      // the lo parts' scale (2^11)

// x = hi + 2^-11 lo, both fp16: a pair packed each
__device__ __forceinline__ void split_h2(float x0, float x1, unsigned& hi, unsigned& lo) {
    const __half2 h = __floats2half2_rn(x0, x1);
    const float2 hf = __half22float2(h);
    hi = *reinterpret_cast<const unsigned*>(&h);
    lo = pack_h2((x0 - hf.x) * LO_UP, (x1 - hf.y) * LO_UP);
}

// The place of a lane's children 2 lane, 2 lane + 1 of a chunk in a vector of the factors y, u: the children of each 16
// stored 2 t, 2 t + 1, 8 + 2 t, 9 + 2 t at 4 t .. 4 t + 3 -- the four a lane t of the sums reads (the MMAs' columns), one
// 16-byte read
__device__ __forceinline__ int y_at(int lane) { return 16 * (lane >> 3) + 4 * (lane & 3) + 2 * ((lane >> 2) & 1); }

// A sum of the forward (units of 2^(m + max c' - 2 HEAD)) from here on is right to fp32's rounding: what flushed to 0 on the
// way -- a factor under 2^-126, the sums so far where a maximum rose by more than 126 bits -- is under N 2^-30 in all; and the
// children SKIP2 under the vector's maximum are under 2^-340 of it
constexpr float SURE = 256.f;

// B of an item's row, a chunk of 64 children at a time, as the forward's two passes read it. `issue`: chunk c's raw copies into
// stage c % NS -- a thread 16-byte pieces pc = tid + NT u: rank pc / 16, children 4 (pc % 16) ..; zeros past K and N --, a rank
// its term's B row, its children's columns through the term's map where it has one. `ahead`: the thread's map entries of a chunk
// to come (the copies' addresses without a round trip to L2 in the issue). `convert`: the bytes the thread copied, into B' buffer
// c & 1 (fl16(B), or its hi and lo parts) -- where `keep`, one term's into BP too, for the backward
template <int KP, int TERMS, bool TT>
struct RowB {
    using Gm = FwGeo<KP, TERMS>;
    static constexpr int NPC = KP * 16 / NT;                             // (a thread's 16-byte pieces a chunk)
    const float *b0, *b1;                                                // the terms' rows, widths, maps
    long w0, w1;
    const int *map0 = nullptr, *map1 = nullptr;
    int K, K0, N, NP, nch, tid;
    float* raw;                                                          // [NS][KP][FTN]
    unsigned* bh;                                                        // [2][TA][KP][BROW]
    int4 mq[NPC];

    __device__ __forceinline__ RowB(const long* fb, int r, int K_, int N_, int NP_, int tid_, float* raw_, unsigned* bh_)
        : K(K_), K0(K_), N(N_), NP(NP_), nch(NP_ / FTN), tid(tid_), raw(raw_), bh(bh_) {
        const long* const tf0 = term_of(fb, 0);
        const long* const tf1 = term_of(fb, 1);
        if (TT) K0 = (int)tf0[TF_K];                                     // (term 0's ranks; past them, term 1's)
        b0 = term_B(tf0, r);
        b1 = TT && K0 < K ? term_B(tf1, r) : b0;
        w0 = TT ? tf0[TF_W] : N;
        w1 = TT && K0 < K ? tf1[TF_W] : 0;
        if (TT) map0 = reinterpret_cast<const int*>(tf0[TF_MAP]);
        if (TT && K0 < K) map1 = reinterpret_cast<const int*>(tf1[TF_MAP]);
    }
    __device__ __forceinline__ void ahead(int c) {
        if constexpr (TT) {
#pragma unroll
            for (int u = 0; u < NPC; u++) {
                const int pc = tid + NT * u, k = pc >> 4, j = c * FTN + 4 * (pc & 15);
                const int* const mp = k >= K0 ? map1 : map0;
                if (c < nch && k < K && mp != nullptr) mq[u] = *reinterpret_cast<const int4*>(mp + min(j, N - 4));
            }
        }
    }
    __device__ __forceinline__ void issue(int c) const {
        const uint32_t dst = smem_u32(raw + (c % Gm::NS) * Gm::RAW);
#pragma unroll
        for (int u = 0; u < NPC; u++) {
            const int pc = tid + NT * u, k = pc >> 4, c4 = pc & 15, j = c * FTN + 4 * c4;
            const uint32_t d = dst + (k * FTN + 4 * c4) * 4;
            const int jc = min(j, N - 4), nb = j < N ? 4 : 0;               // (N a multiple of 4)
            if (k >= K) {
                cp_async16(d, b0 + jc, 0);                                  // (zeros past the rank: nothing read)
            } else {
                const bool s = TT && k >= K0;
                const float* const b = s ? b1 + (k - K0) * w1 : b0 + k * w0;
                if (!TT || (s ? map1 : map0) == nullptr) {
                    cp_async16(d, b + jc, 4 * nb);
                } else {                                             // (a map's columns: plain loads -- a 4-byte copy
                    const int4 m = mq[u];                            //  costs the LSU a lane, a load a sector -- into
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);      //  the stage, converted by this thread)
                    if (nb) v = make_float4(__ldg(b + m.x), __ldg(b + m.y), __ldg(b + m.z), __ldg(b + m.w));
                    *reinterpret_cast<float4*>(raw + (c % Gm::NS) * Gm::RAW + k * FTN + 4 * c4) = v;
                }
            }
        }
    }
    __device__ __forceinline__ void convert(int c, bool keep, __half* BP, long blk) const {
        const float* const st = raw + (c % Gm::NS) * Gm::RAW;
        unsigned* const to = bh + (c & 1) * Gm::TA * Gm::BH;
#pragma unroll
        for (int u = 0; u < NPC; u++) {
            const int pc = tid + NT * u, k = pc >> 4, c4 = pc & 15;
            uint2 h = make_uint2(0u, 0u), l = make_uint2(0u, 0u);
            if (k < K) {
                const float4 v = *reinterpret_cast<const float4*>(st + k * FTN + 4 * c4);
                if constexpr (TERMS == 3) {
                    split_h2(v.x, v.y, h.x, l.x);
                    split_h2(v.z, v.w, h.y, l.y);
                } else {
                    h = make_uint2(pack_h2(v.x, v.y), pack_h2(v.z, v.w));
                }
            }
            *reinterpret_cast<uint2*>(to + k * Gm::BROW + 2 * c4) = h;
            if constexpr (TERMS == 3) *reinterpret_cast<uint2*>(to + Gm::BH + k * Gm::BROW + 2 * c4) = l;
            if (TERMS == 1 && keep) *reinterpret_cast<uint2*>(BP + (blk * KP + k) * NP + c * FTN + 4 * c4) = h;
        }
    }
};

// A warp's logits L' = log2 theta + A' B', its 16 nodes by its 16 children of a chunk: S [n-tile][rows g, g + 8 x children 2 tq,
// + 1]. A' from the registers `a` (one term) or read at `oA` (three: its hi and lo parts), B' at `ub`, log2 theta in `lt`
template <int KP, int TERMS>
__device__ __forceinline__ void logits(float (&S)[2][4], const unsigned (&a)[KP / 16][4], uint32_t oA, uint32_t ub,
                                       const float2 (&lt)[4]) {
    using Gm = FwGeo<KP, TERMS>;
    const float lc0[4] = {lt[0].x, lt[0].y, lt[1].x, lt[1].y};
    const float lc1[4] = {lt[2].x, lt[2].y, lt[3].x, lt[3].y};
    if constexpr (TERMS == 1) {
#pragma unroll
        for (int ks = 0; ks < Gm::KS; ks++) {
            unsigned bh[4];
            ldsm4t(bh, ub + ks * 16 * Gm::BROW * 4);
            if (ks == 0) {
                mma_c(S[0], a[0], bh[0], bh[1], lc0);
                mma_c(S[1], a[0], bh[2], bh[3], lc1);
            } else {
                mma_acc(S[0], a[ks], bh[0], bh[1]);
                mma_acc(S[1], a[ks], bh[2], bh[3]);
            }
        }
    } else {
        float T[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};        // the cross terms hi lo + lo hi (x 2^11)
#pragma unroll
        for (int ks = 0; ks < Gm::KS; ks++) {
            unsigned ah[4], al[4], bh[4], bl[4];
            ldsm4(ah, oA + 32 * ks);
            ldsm4(al, oA + Gm::AH * 4 + 32 * ks);
            ldsm4t(bh, ub + ks * 16 * Gm::BROW * 4);
            ldsm4t(bl, ub + Gm::BH * 4 + ks * 16 * Gm::BROW * 4);
            if (ks == 0) {
                mma_c(S[0], ah, bh[0], bh[1], lc0);
                mma_c(S[1], ah, bh[2], bh[3], lc1);
            } else {
                mma_acc(S[0], ah, bh[0], bh[1]);
                mma_acc(S[1], ah, bh[2], bh[3]);
            }
            mma_acc(T[0], ah, bl[0], bl[1]);
            mma_acc(T[1], ah, bl[2], bl[3]);
            mma_acc(T[0], al, bh[0], bh[1]);
            mma_acc(T[1], al, bh[2], bh[3]);
        }
#pragma unroll
        for (int nt = 0; nt < 2; nt++)
#pragma unroll
            for (int x = 0; x < 4; x++) S[nt][x] = fmaf(T[nt][x], LO_DOWN, S[nt][x]);
    }
}

// The arguments of the forward and the thread's numbers, for the code after its loop that hardly ever runs (`with_terms`,
// `far_sums`). Through `asm`, values of their own to the compiler: what that code and the loop have in common (a stride in 64
// bits, a row's start) it would keep in registers through the loop, which needs them all -- 25 instructions more a chunk, 2.5%
// of the pass
struct ColdArgs {
    const long* tab;
    const int4* items;
    const float *LT, *U;
    int B, K, N, NP, nf, cta, tid;

    static __device__ __forceinline__ int own(int x) {
        int y;
        asm volatile("mov.b32 %0, %1;" : "=r"(y) : "r"(x));
        return y;
    }
    template <typename T>
    static __device__ __forceinline__ T* own(T* x) {
        T* y;
        asm volatile("mov.b64 %0, %1;" : "=l"(y) : "l"(x));
        return y;
    }
    __device__ __forceinline__ ColdArgs(const long* tab_, const int4* items_, const float* LT_, const float* U_, int B_, int K_,
                                        int N_, int NP_, int nf_)
        : tab(own(tab_)), items(own(items_)), LT(own(LT_)), U(own(U_)), B(own(B_)), K(own(K_)), N(own(N_)), NP(own(NP_)), nf(own(nf_)) {
        asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(cta));
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
    }
};

// Of the sums that came out too small (`low`: the thread's sample tid / 64 and node tid % 64, a bit each of its vectors c', U_0,
// U_1), those with a term at all: a child with a theta over 0 that the vector has too. The others are -inf, and right -- many
// of them, where a table has zeros and a sample observes one child. By log2 theta and U alone, 2 NT children at a time: which
// vectors have a child, a bit each in shared memory (two children a word); then a node's children, by eight threads
__device__ __forceinline__ int with_terms(int low, const ColdArgs& p, float* smf) {
    static_assert(QF * 3 <= 16 && QF <= NT / 64, "a bit a vector in half a word, a thread a (sample, node)");
    constexpr int PT = 2 * NT / (NT / 64);                               // (a thread's share of a node's children)
    const int f = p.cta % p.nf, i = p.tid & 63, part = p.tid >> 6;
    const int4 it = p.items[p.cta / p.nf];
    const int nq = it.z - it.y, nv = (int)p.tab[(long)f * F_STRIDE + T_NV];
    unsigned* const has = reinterpret_cast<unsigned*>(smf);              // [NT]
    unsigned* const flag = has + NT;                                     // [NT / 64][64]
    const float* const lp = p.LT + ((long)f * 64 + i) * p.NP + part * PT;
    flag[p.tid] = low;
    __threadfence();                                                     // (U, where this block made it)
    unsigned want = 0, got = 0;                                          // the node's: bit 3 q + o
    for (int j0 = 0; j0 < p.NP; j0 += 2 * NT) {
        const float* const up = p.U + ((long)f * 3 * p.B + it.y) * p.NP + j0 + 2 * p.tid;
        unsigned h = 0;
        if (j0 + 2 * p.tid < p.NP) {
#pragma unroll
            for (int e = 0; e < QF * 3; e++) {
                if (e / 3 < nq && e % 3 <= nv) {
                    const float2 u = *reinterpret_cast<const float2*>(up + ((e % 3 == 0 ? 2 : e % 3 - 1) * (long)p.B + e / 3) * p.NP);
                    h |= (u.x > NEG ? 1u : 0u) << e | (u.y > NEG ? 1u : 0u) << (e + 16);
                }
            }
        }
        has[p.tid] = h;
        __syncthreads();
        if (j0 == 0)
#pragma unroll
            for (int q = 0; q < QF; q++) want |= flag[q * 64 + i] << (3 * q);
#pragma unroll 1
        for (int x = 0; x < PT && j0 + part * PT + x < p.NP; x += 4) {
            const uint2 c = *reinterpret_cast<const uint2*>(has + (part * PT + x) / 2);
            if ((c.x | c.x >> 16 | c.y | c.y >> 16) & want & ~got) {      // (a load where it may tell something: few)
                const float4 l = *reinterpret_cast<const float4*>(lp + j0 + x);
                got |= (l.x > NEG ? c.x : 0u) | (l.y > NEG ? c.x >> 16 : 0u) | (l.z > NEG ? c.y : 0u) | (l.w > NEG ? c.y >> 16 : 0u);
            }
        }
        __syncthreads();
    }
    flag[p.tid] = got;
    __syncthreads();
    got = 0;
#pragma unroll
    for (int y = 0; y < NT / 64; y++) got |= flag[y * 64 + i];
    return part < QF ? low & (int)(got >> (3 * part)) : 0;
}

// An item's sums over the children once more, each by its terms' own exponentials, 2^(L' + u_j) under the largest so far: the
// log2 of those of the thread's sample and node (tid / 64, tid % 64) with its vectors c', U_0, U_1 (meaningless past them). The
// pass again -- B streamed and the logits made as it makes them, A' where it left it in shared memory --, but with the vectors
// themselves, out of U, in the place of their factors. By the whole CTA.
// Inlined: a call's convention would take registers from the pass, which then spills (12% of it)
template <int KP, int TERMS, bool TT>
__device__ __forceinline__ float3 far_sums(int low, const ColdArgs& p, float* smf) {
    using Gm = FwGeo<KP, TERMS>;
    constexpr int KS = Gm::KS, NS = Gm::NS;
    float* const sVr = smf + NS * Gm::RAW;
    unsigned* const sBh = reinterpret_cast<unsigned*>(sVr + NS * Gm::VRAW);
    unsigned* const sAh = sBh + 2 * Gm::TA * Gm::BH;
    float* const sY = reinterpret_cast<float*>(sAh + Gm::TA * Gm::AH);
    const int B = p.B, NP = p.NP, tid = p.tid;
    const int w = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3, lr = lane & 7, lq = lane >> 3, ng = w & 3, qq = w >> 2;
    const int f = p.cta % p.nf, nch = NP / FTN;
    const int4 it = p.items[p.cta / p.nf];
    const int nq = it.z - it.y;
    const long* const fb = p.tab + (long)f * F_STRIDE;
    const int nv = (int)fb[T_NV];
    RowB<KP, TERMS, TT> Bs(fb, it.x, p.K, p.N, NP, tid, smf, sBh);
    const float* const up = p.U + ((long)f * 3 * B + it.y + w) * NP + 2 * lane;   // the warp's sample's U_0 (U_1, c': B NP on each)
    const float* const ltp = p.LT + ((long)f * 64 + 16 * ng + g) * NP + 16 * qq + 2 * tq;
    auto issue = [&](int c) {
        if (c < nch) {
            Bs.issue(c);
            if (w < nq) {
                const uint32_t d = smem_u32(sVr + (c % NS) * Gm::VRAW + (w * 3) * FTN + 2 * lane);
#pragma unroll
                for (int o = 0; o < 3; o++)
                    if (o <= nv) cp_async8(d + o * FTN * 4, up + (o == 0 ? 2 : o - 1) * (long)B * NP + c * FTN, 8);
            }
        }
        cp_commit();
        Bs.ahead(c + 1);
    };
    auto convert = [&](int c) {
        Bs.convert(c, false, nullptr, 0);
        if (w < nq) {
#pragma unroll
            for (int o = 0; o < 3; o++)
                *reinterpret_cast<float2*>(sY + (c & 1) * Gm::YV + (w * 3 + o) * FTN + y_at(lane)) =
                    *reinterpret_cast<const float2*>(sVr + (c % NS) * Gm::VRAW + (w * 3 + o) * FTN + 2 * lane);
        }
    };
    // the vectors with a sum to make at one of the warp's nodes: bit 3 q + o (c' with any of its sample's, whose value it divides; all
    // of them with c', whose values it changes)
    unsigned* const flag = reinterpret_cast<unsigned*>(smf);             // [QF][64]
    if (tid < QF * 64) flag[tid] = low & 1 ? (2 << nv) - 1 : low ? low | 1 : 0;
    __syncthreads();
    unsigned want = 0;
#pragma unroll
    for (int q = 0; q < QF; q++) want |= flag[q * 64 + 16 * ng + (lane & 15)] << (3 * q);
#pragma unroll
    for (int s_ = 8; s_; s_ >>= 1) want |= __shfl_xor_sync(FULL, want, s_);
    __syncthreads();
    float2 lt[4];
    auto load_lt = [&](int c) {
#pragma unroll
        for (int e = 0; e < 4; e++) lt[e] = *reinterpret_cast<const float2*>(ltp + c * FTN + 8 * (e >> 1) + 8 * (e & 1) * NP);
    };
    __threadfence();                                                     // (U, where this block made it)
    Bs.ahead(0);
#pragma unroll
    for (int c = 0; c < NS; c++) issue(c);
    cp_wait<NS - 1>();
    convert(0);
    load_lt(0);
    __syncthreads();
    const uint32_t oA = smem_u32(sAh) + ((16 * ng + 8 * (lq & 1) + lr) * Gm::AROW + 4 * (lq >> 1)) * 4;
    const uint32_t oB = smem_u32(sBh) + ((8 * (lq & 1) + lr) * Gm::BROW + 8 * qq + 4 * (lq >> 1)) * 4;
    float m[QF][3][2], z[QF][3][2];                                      // [sample][c', U_0, U_1][rows g, g + 8]
#pragma unroll
    for (int e = 0; e < QF * 6; e++) {
        m[e / 6][(e / 2) % 3][e & 1] = NEG;
        z[e / 6][(e / 2) % 3][e & 1] = 0.f;
    }
#pragma unroll 1
    for (int c = 0; c < nch; c++) {
        if (c > 0) __syncthreads();
        issue(c + NS);
        unsigned a[KS][4];
        if constexpr (TERMS == 1) {
#pragma unroll
            for (int ks = 0; ks < KS; ks++) ldsm4(a[ks], oA + 32 * ks);
        }
        float S[2][4];
        logits<KP, TERMS>(S, a, oA, oB + (c & 1) * Gm::TA * Gm::BH * 4, lt);
        if (c + 1 < nch) load_lt(c + 1);
        const float* const yb = sY + (c & 1) * Gm::YV + 16 * qq + 4 * tq;
#pragma unroll
        for (int e = 0; e < QF * 3; e++) {
            if (want >> e & 1) {
                const float4 y = *reinterpret_cast<const float4*>(yb + e * FTN);
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    float &mr = m[e / 3][e % 3][h], &zr = z[e / 3][e % 3][h];
                    const float v0 = S[0][2 * h] + y.x, v1 = S[0][2 * h + 1] + y.y, v2 = S[1][2 * h] + y.z, v3 = S[1][2 * h + 1] + y.w;
                    const float mx = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)), mr);
                    if (mx > NEG) zr = zr * exp2f(mr - mx) + exp2f(v0 - mx) + exp2f(v1 - mx) + exp2f(v2 - mx) + exp2f(v3 - mx);
                    mr = mx;
                }
            }
        }
        if (c + 1 < nch) {
            cp_wait<NS - 1>();
            convert(c + 1);
        }
    }
    cp_wait<0>();
    __syncthreads();
    // over the quads' lanes, then the four warps of a row's children: the maxima, the sums under them (`smf`: [4][QF][3][64])
    auto put = [&](const float (&x)[QF][3][2]) {
        if (tq == 0) {
#pragma unroll
            for (int e = 0; e < QF * 6; e++)
                smf[((qq * QF + e / 6) * 3 + (e / 2) % 3) * 64 + 16 * ng + g + 8 * (e & 1)] = x[e / 6][(e / 2) % 3][e & 1];
        }
        __syncthreads();
    };
    auto get = [&](float (&x)[4][3]) {
        if (tid < QF * 64) {
#pragma unroll
            for (int e = 0; e < 12; e++) x[e / 3][e % 3] = smf[(((e / 3) * QF + (tid >> 6)) * 3 + e % 3) * 64 + (tid & 63)];
        }
        __syncthreads();
    };
#pragma unroll
    for (int e = 0; e < QF * 6; e++) {
        float &mr = m[e / 6][(e / 2) % 3][e & 1], &zr = z[e / 6][(e / 2) % 3][e & 1];
        float mx = fmaxf(mr, __shfl_xor_sync(FULL, mr, 1));
        mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 2));
        zr = mr > NEG ? zr * exp2f(mr - mx) : 0.f;
        zr += __shfl_xor_sync(FULL, zr, 1);
        zr += __shfl_xor_sync(FULL, zr, 2);
        mr = mx;
    }
    float my[4][3], zy[4][3], l[3] = {NEG, NEG, NEG};
    put(m);
    get(my);
    put(z);
    get(zy);
    if (tid < QF * 64)
#pragma unroll
        for (int o = 0; o < 3; o++) {
            const float mx = fmaxf(fmaxf(my[0][o], my[1][o]), fmaxf(my[2][o], my[3][o]));
            if (mx > NEG)
                l[o] = mx + log2f(zy[0][o] * exp2f(my[0][o] - mx) + zy[1][o] * exp2f(my[1][o] - mx) + zy[2][o] * exp2f(my[2][o] - mx) +
                                  zy[3][o] * exp2f(my[3][o] - mx));
        }
    return make_float3(l[0], l[1], l[2]);
}

// TT: the family's factors in two terms or read through a map (`LowRank`'s `terms`); else one pair (A, B) -- the code
// of the pair alone (no term's registers). DIRECT: C and the children's values read in place (`vsrc`, `vrows`,
// `vstride`: a source's runs where `vstride` > 0, else the circuit's rows of a one-chunk layer); U and MXU written, as
// sr_em writes them, for the backward
template <int KP, int TERMS, bool TT, bool DIRECT>
__global__ void __launch_bounds__(NT, 1) sr_fw_kernel(
        const long* __restrict__ tab, const int4* __restrict__ items, const long* __restrict__ order,
        const float* __restrict__ LT, float* __restrict__ U, int* __restrict__ MXU,
        float* __restrict__ nmars, float* __restrict__ LZ, __half* __restrict__ AP, __half* __restrict__ BP, int B, int M,
        int N, int NP, int K, int nf, const float* __restrict__ vsrc, const long* __restrict__ vrows, long vstride) {
    using Gm = FwGeo<KP, TERMS>;
    constexpr int KS = Gm::KS, NS = Gm::NS;
    extern __shared__ __align__(128) float smf[];
    float* const sRaw = smf;                                             // [NS][KP][FTN]
    float* const sVr = sRaw + NS * Gm::RAW;                              // [NS][QF][3][FTN]
    unsigned* const sBh = reinterpret_cast<unsigned*>(sVr + NS * Gm::VRAW);     // [2][TA][KP][BROW]
    unsigned* const sAh = sBh + 2 * Gm::TA * Gm::BH;                     // [TA][64][AROW]
    float* const sY = reinterpret_cast<float*>(sAh + Gm::TA * Gm::AH);   // [2][QF][3][FTN] (children as `y_at` puts them)

    const int4 it = items[blockIdx.x / nf];                              // (item-major: an item's families together -- its
    if (it.x < 0) return;                                                //  samples' rows of a source read at once)
    const int f = blockIdx.x % nf, r = it.x, pa = it.y, nq = it.z - it.y;
    const bool keep = it.w & 1;                                          // (the row's first item keeps A' -- and one term's B')
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, tq = lane & 3, lr = lane & 7,
              lq = lane >> 3;
    const int ng = w & 3, qq = w >> 2;
    const long* fb = tab + (long)f * F_STRIDE;
    const long* const tf0 = term_of(fb, 0);
    const long* const tf1 = term_of(fb, 1);
    const int K0 = TT ? (int)tf0[TF_K] : K;                              // (term 0's ranks; past them, term 1's)
    RowB<KP, TERMS, TT> Bs(fb, r, K, N, NP, tid, sRaw, sBh);
    const int nv = (int)fb[T_NV];
    const long blk = (long)r * nf + f;
    const int nch = NP / FTN;
    // warp q < nq: sample q's vectors -- c' (o = 0) and its members' U_v (o = 1, 2) --, a lane the children 2 lane, + 1 of
    // a chunk. (DIRECT) the prior C (null: none), the sample, and each member's children: the start of their run in the
    // sample's row of the source (vstride > 0), or their place in vrows (the circuit's rows)
    const bool vw = w < nq;
    const float* const Cf = DIRECT ? reinterpret_cast<const float*>(fb[T_C]) : nullptr;
    const long csf = DIRECT ? fb[T_CS] : 0;
    long vs = 0, vb0 = 0, vb1 = 0;
    if constexpr (DIRECT) {
        if (vw) {
            vs = order[pa + w];
            vb0 = vstride > 0 ? vrows[fb[T_CR0]] : fb[T_CR0];
            vb1 = vstride > 0 ? vrows[fb[T_CR1]] : fb[T_CR1];
        }
    }

    // chunk c's raw copies into stage c % NS (a commit group, empty past the last chunk): B's, and warp q's sample-q vectors
    // (o = 0: c', U's slot 2; 1, 2: member o - 1's; DIRECT: C, the members' children's values -- raw, read in place), a lane two
    // children. Each thread converts the bytes it copied, then copies a later chunk's into them: no barrier between a stage's
    // landing and its conversion, nor between its conversion and its reuse
    auto issue = [&](int c) {
        if (c < nch) {
            const int j0 = c * FTN;
            Bs.issue(c);
            if (vw) {
                const uint32_t d = smem_u32(sVr + (c % NS) * Gm::VRAW + (w * 3) * FTN + 2 * lane);
                if constexpr (!DIRECT) {
#pragma unroll
                    for (int o = 0; o < 3; o++)
                        if (o == 0 || o - 1 < nv)
                            cp_async8(d + o * FTN * 4, U + ((long)(f * 3 + (o == 0 ? 2 : o - 1)) * B + pa + w) * NP + j0 + 2 * lane, 8);
                } else {
                    const int j = j0 + 2 * lane, jc = min(j, N - 2), nb = j < N ? 8 : 0;   // (zeros past N: not read)
                    if (Cf != nullptr) cp_async8(d, Cf + vs * csf + jc, nb);
#pragma unroll
                    for (int v = 0; v < 2; v++) {
                        if (v < nv) {
                            const long vb = v == 0 ? vb0 : vb1;
                            const uint32_t dv = d + (v + 1) * FTN * 4;
                            if (vstride > 0) {
                                cp_async8(dv, vsrc + vs * vstride + vb + jc, nb);
                            } else {                                     // (the circuit's rows: a child a row)
                                cp_async4(dv, vsrc + vrows[vb + jc] * (long)B + vs, nb / 2);
                                cp_async4(dv + 4, vsrc + vrows[vb + jc + 1] * (long)B + vs, nb / 2);
                            }
                        }
                    }
                }
            }
        }
        cp_commit();
        Bs.ahead(c + 1);                                                 // (issue's calls: consecutive chunks)
    };
    float mxw[3] = {NEG, NEG, NEG};                                      // (warp q: its vectors' largest values, the item's;
    if constexpr (!DIRECT) {                                             //  DIRECT: found below)
        if (vw) {
#pragma unroll
            for (int o = 0; o < 3; o++)
                if (o == 0 || o - 1 < nv) mxw[o] = dec_max(MXU[((long)f * 3 + (o == 0 ? 2 : o - 1)) * B + pa + w]);
        }
    }
    // chunk c's conversion (the bytes each thread copied): B' into buffer c & 1 (fl16(B), or its hi and lo parts; zeros
    // past K; the one term's kept for the backward by the row's first item), warp q's sample-q factors y = 2^(c' - max c'
    // + HEAD), u_v = 2^(U_v - max U_v + HEAD) (DIRECT: c' = log2 e C -- 0 without C --, U_v = log2 e x + c' made here, as
    // sr_em makes them, -inf past N, and written into U)
    auto convert = [&](int c) {
        const int j0 = c * FTN;
        Bs.convert(c, keep, BP, blk);
        if (vw) {
            const float* const st = sVr + (c % NS) * Gm::VRAW + (w * 3) * FTN + 2 * lane;
            float* const yd = sY + (c & 1) * Gm::YV + (w * 3) * FTN + y_at(lane);
            float2 cc = make_float2(0.f, 0.f);
            if constexpr (DIRECT) {
                if (Cf != nullptr) {
                    const float2 cr = *reinterpret_cast<const float2*>(st);
                    cc = make_float2(cr.x * LOG2E, cr.y * LOG2E);
                }
            }
#pragma unroll
            for (int o = 0; o < 3; o++) {
                if (o == 0 || o - 1 < nv) {
                    float2 x;
                    if constexpr (DIRECT) {
                        if (o == 0) {
                            x = cc;
                        } else {
                            const float2 xr = *reinterpret_cast<const float2*>(st + o * FTN);
                            x = make_float2(fmaf(xr.x, LOG2E, cc.x), fmaf(xr.y, LOG2E, cc.y));
                        }
                        if (j0 + 2 * lane >= N) x = make_float2(NEG, NEG);
                        if (nch == 1) {                                  // (one chunk: the vector's largest value here)
                            float m = fmaxf(x.x, x.y);
#pragma unroll
                            for (int s_ = 16; s_; s_ >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL, m, s_));
                            mxw[o] = m;
                            if (lane == 0) MXU[((long)f * 3 + (o == 0 ? 2 : o - 1)) * B + pa + w] = enc_max(m);
                        }
                        *reinterpret_cast<float2*>(U + ((long)(f * 3 + (o == 0 ? 2 : o - 1)) * B + pa + w) * NP + j0 + 2 * lane) = x;
                    } else {
                        x = *reinterpret_cast<const float2*>(st + o * FTN);
                    }
                    const float mx = mxw[o];
                    float2 y;
                    y.x = mx > NEG ? exp2f(x.x + (HEAD - mx)) : 0.f;
                    y.y = mx > NEG ? exp2f(x.y + (HEAD - mx)) : 0.f;
                    *reinterpret_cast<float2*>(yd + o * FTN) = y;
                }
            }
        }
    };

    Bs.ahead(0);
#pragma unroll
    for (int c = 0; c < NS; c++) issue(c);
    // A' = log2 e A_r [64][KP] (zeros past M, K) as fl16 (kept by the row's first item) or hi and lo, a thread pieces of
    // 4 ranks (a piece one term's: term 0's ranks a multiple of 4 where there is a term 1)
    for (int pc = tid; pc < 64 * KP / 4; pc += NT) {
        const int i = pc / (KP / 4), k = 4 * (pc - i * (KP / 4));
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        if (i < M && k < K) {
            const bool s = TT && k >= K0;
            const int kt = s ? K - K0 : K0, kl = s ? k - K0 : k;
            const float* a = term_A(s ? tf1 : tf0, r) + (long)i * kt + kl;
#pragma unroll
            for (int x = 0; x < 4; x++) v[x] = kl + x < kt ? a[x] * LOG2E : 0.f;
        }
        if constexpr (TERMS == 3) {
            uint2 h, l;
            split_h2(v[0], v[1], h.x, l.x);
            split_h2(v[2], v[3], h.y, l.y);
            *reinterpret_cast<uint2*>(sAh + i * Gm::AROW + k / 2) = h;
            *reinterpret_cast<uint2*>(sAh + Gm::AH + i * Gm::AROW + k / 2) = l;
            if (keep) {
                *reinterpret_cast<uint2*>(AP + ((blk * 2) * 64 + i) * KP + k) = h;
                *reinterpret_cast<uint2*>(AP + ((blk * 2 + 1) * 64 + i) * KP + k) = l;
            }
        } else {
            const uint2 h = make_uint2(pack_h2(v[0], v[1]), pack_h2(v[2], v[3]));
            *reinterpret_cast<uint2*>(sAh + i * Gm::AROW + k / 2) = h;
            if (keep) *reinterpret_cast<uint2*>(AP + (blk * 64 + i) * KP + k) = h;
        }
    }
    if constexpr (DIRECT) {
        if (nch > 1) {
            // (several chunks: a source's) each vector's largest value over its children, before the first conversion --
            // four samples a round, thread t sample 4 x + t / 128's child pairs 2 (t % 128) + 256 y: c' and both members'
            // U_v made as convert makes them, their maxima over the four warps of a sample in the factors' second buffer
            // (free until the loop's first barrier)
            float* const smx = sY + Gm::YV;                              // [QF][4][3]
#pragma unroll
            for (int q0 = 0; q0 < QF; q0 += 4) {
                const int q = q0 + (tid >> 7);
                if (q0 < nq) {
                    float mc = NEG, mu0 = NEG, mu1 = NEG;
                    if (q < nq) {
                        const long s = order[pa + q];
                        const float* const Cr = Cf != nullptr ? Cf + s * csf : nullptr;
                        const float* const X0 = vsrc + s * vstride + vrows[fb[T_CR0]];
                        const float* const X1 = vsrc + s * vstride + (nv > 1 ? vrows[fb[T_CR0 + 1]] : 0);
#pragma unroll 4
                        for (int j = 2 * (tid & 127); j < N; j += 256) {
                            float2 cc = make_float2(0.f, 0.f);
                            if (Cr != nullptr) {
                                const float2 cr = *reinterpret_cast<const float2*>(Cr + j);
                                cc = make_float2(cr.x * LOG2E, cr.y * LOG2E);
                            }
                            mc = fmaxf(mc, fmaxf(cc.x, cc.y));
                            const float2 x0 = *reinterpret_cast<const float2*>(X0 + j);
                            mu0 = fmaxf(mu0, fmaxf(fmaf(x0.x, LOG2E, cc.x), fmaf(x0.y, LOG2E, cc.y)));
                            if (nv > 1) {
                                const float2 x1 = *reinterpret_cast<const float2*>(X1 + j);
                                mu1 = fmaxf(mu1, fmaxf(fmaf(x1.x, LOG2E, cc.x), fmaf(x1.y, LOG2E, cc.y)));
                            }
                        }
                    }
#pragma unroll
                    for (int s_ = 16; s_; s_ >>= 1) {
                        mc = fmaxf(mc, __shfl_xor_sync(FULL, mc, s_));
                        mu0 = fmaxf(mu0, __shfl_xor_sync(FULL, mu0, s_));
                        mu1 = fmaxf(mu1, __shfl_xor_sync(FULL, mu1, s_));
                    }
                    if (lane == 0) {
                        smx[(4 * q0 + w) * 3] = mc;
                        smx[(4 * q0 + w) * 3 + 1] = mu0;
                        smx[(4 * q0 + w) * 3 + 2] = mu1;
                    }
                }
            }
            __syncthreads();
            if (vw) {
#pragma unroll
                for (int o = 0; o < 3; o++) {
                    if (o == 0 || o - 1 < nv) {
                        float m = NEG;
#pragma unroll
                        for (int x = 0; x < 4; x++) m = fmaxf(m, smx[(4 * w + x) * 3 + o]);
                        mxw[o] = m;
                        if (lane == 0) MXU[((long)f * 3 + (o == 0 ? 2 : o - 1)) * B + pa + w] = enc_max(m);
                    }
                }
            }
        }
    }
    cp_wait<NS - 1>();
    convert(0);
    __syncthreads();                                                     // (A', chunk 0's B' and factors)
    const uint32_t oA = smem_u32(sAh) + ((16 * ng + 8 * (lq & 1) + lr) * Gm::AROW + 4 * (lq >> 1)) * 4;     // + 32 ks
    unsigned a[KS][4];                                                   // (one term: the warp's A' fragments, held)
    if constexpr (TERMS == 1) {
#pragma unroll
        for (int ks = 0; ks < KS; ks++) ldsm4(a[ks], oA + 32 * ks);
    }

    float acc[QF][3][2];
#pragma unroll
    for (int q = 0; q < QF; q++)
#pragma unroll
        for (int o = 0; o < 3; o++) acc[q][o][0] = acc[q][o][1] = 0.f;
    float m0 = NEG, m1 = NEG;                                            // the running maxima of rows g, g + 8
    // log2 theta, the MMAs' C operand: rows g, g + 8 of n-tiles 0, 1 (loaded for the next chunk once its MMAs are done)
    const float* ltp = LT + ((long)f * 64 + 16 * ng + g) * NP + 16 * qq + 2 * tq;
    float2 ltn[4];
    auto load_lt = [&](int c) {
        const float* p = ltp + c * FTN;
        ltn[0] = *reinterpret_cast<const float2*>(p);
        ltn[1] = *reinterpret_cast<const float2*>(p + 8 * NP);
        ltn[2] = *reinterpret_cast<const float2*>(p + 8);
        ltn[3] = *reinterpret_cast<const float2*>(p + 8 * NP + 8);
    };
    load_lt(0);
    const uint32_t oB = ((8 * (lq & 1) + lr) * Gm::BROW + 8 * qq + 4 * (lq >> 1)) * 4;

    // chunk c: [barrier: its B' and factors made, chunk c - 1's read] chunk c + NS's copies into chunk c's stage (converted:
    // this thread's -- a map's plain loads wait here, not before a barrier), its logits and sums; then chunk c + 1's
    // conversion into the other buffers (its copies landed: this thread's)
#pragma unroll 1
    for (int c = 0; c < nch; c++) {
        if (c > 0) __syncthreads();
        issue(c + NS);
        float S[2][4];
        logits<KP, TERMS>(S, a, oA, smem_u32(sBh + (c & 1) * Gm::TA * Gm::BH) + oB, ltn);
        if (c + 1 < nch) load_lt(c + 1);
        // the rows' running maxima (over the warp's children: the quad's), the sums so far rescaled where they rise
        float c0 = fmaxf(fmaxf(S[0][0], S[0][1]), fmaxf(S[1][0], S[1][1]));
        float c1 = fmaxf(fmaxf(S[0][2], S[0][3]), fmaxf(S[1][2], S[1][3]));
        c0 = fmaxf(c0, __shfl_xor_sync(FULL, c0, 1));
        c1 = fmaxf(c1, __shfl_xor_sync(FULL, c1, 1));
        c0 = fmaxf(c0, __shfl_xor_sync(FULL, c0, 2));
        c1 = fmaxf(c1, __shfl_xor_sync(FULL, c1, 2));
        if (c0 > m0) {
            const float sc = exp2f(m0 - c0);
#pragma unroll
            for (int q = 0; q < QF; q++)
#pragma unroll
                for (int o = 0; o < 3; o++) acc[q][o][0] *= sc;
            m0 = c0;
        }
        if (c1 > m1) {
            const float sc = exp2f(m1 - c1);
#pragma unroll
            for (int q = 0; q < QF; q++)
#pragma unroll
                for (int o = 0; o < 3; o++) acc[q][o][1] *= sc;
            m1 = c1;
        }
        const float h0 = HEAD - (m0 > NEG ? m0 : 0.f), h1 = HEAD - (m1 > NEG ? m1 : 0.f);
        float E[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            E[nt][0] = exp2f(S[nt][0] + h0);
            E[nt][1] = exp2f(S[nt][1] + h0);
            E[nt][2] = exp2f(S[nt][2] + h1);
            E[nt][3] = exp2f(S[nt][3] + h1);
        }
        const float* yb = sY + (c & 1) * Gm::YV + 16 * qq + 4 * tq;    // (the lane's children 2 tq, + 1, 8 + 2 tq, + 1)
#pragma unroll
        for (int q = 0; q < QF; q++) {
            if (q < nq) {
#pragma unroll
                for (int o = 0; o < 3; o++) {
                    if (o == 0 || o - 1 < nv) {
                        const float4 y = *reinterpret_cast<const float4*>(yb + (q * 3 + o) * FTN);
                        acc[q][o][0] = fmaf(E[0][0], y.x, fmaf(E[0][1], y.y, fmaf(E[1][0], y.z,
                                       fmaf(E[1][1], y.w, acc[q][o][0]))));
                        acc[q][o][1] = fmaf(E[0][2], y.x, fmaf(E[0][3], y.y, fmaf(E[1][2], y.z,
                                       fmaf(E[1][3], y.w, acc[q][o][1]))));
                    }
                }
            }
        }
        if (c + 1 < nch) {
            cp_wait<NS - 1>();                                           // (chunk c + 1's copies: this thread's)
            convert(c + 1);
        }
    }

    // ---- the warps' sums over their children (the quads'), then over the four warps of a row's children
    if constexpr (!DIRECT) {
        if (vw) vs = order[pa + w];
    }
#pragma unroll
    for (int q = 0; q < QF; q++)
#pragma unroll
        for (int o = 0; o < 3; o++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                acc[q][o][h] += __shfl_xor_sync(FULL, acc[q][o][h], 1);
                acc[q][o][h] += __shfl_xor_sync(FULL, acc[q][o][h], 2);
            }
    cp_wait<0>();
    __syncthreads();                                                     // (the raw stages and B': the scratch)
    float* const scr = sRaw;                                             // [4 qq][QF][3][64 rows]
    float* const smx = scr + 4 * QF * 3 * 64;                            // [4 qq][64 rows]
    float4* const smq = reinterpret_cast<float4*>(smx + 4 * 64);         // [QF]: a sample's maxima of c', U_0, U_1; its place
    if (vw && lane == 0) smq[w] = make_float4(mxw[0], mxw[1], mxw[2], __int_as_float((int)vs));
    if (tq == 0) {
#pragma unroll
        for (int q = 0; q < QF; q++)
#pragma unroll
            for (int o = 0; o < 3; o++) {
                scr[((qq * QF + q) * 3 + o) * 64 + 16 * ng + g] = acc[q][o][0];
                scr[((qq * QF + q) * 3 + o) * 64 + 16 * ng + g + 8] = acc[q][o][1];
            }
        smx[qq * 64 + 16 * ng + g] = m0;
        smx[qq * 64 + 16 * ng + g + 8] = m1;
    }
    __syncthreads();
    static_assert(QF * 64 <= NT, "a thread for each (sample, node)");
    int low = 0;                                                         // the vectors of the thread's node whose sums are too
    if (tid < nq * 64) {                                                 //  small to be sure of (bit 0: c', Z's; v + 1: U_v)
        const int q = tid >> 6, i = tid & 63;
        const float4 mq = smq[q];
        const long s = __float_as_int(mq.w);
        float mm = NEG, tz = 0.f, t0 = 0.f, t1 = 0.f;
        if (i < M) {
#pragma unroll
            for (int y = 0; y < 4; y++) mm = fmaxf(mm, smx[y * 64 + i]);
            if (mm > NEG) {
#pragma unroll
                for (int y = 0; y < 4; y++) {
                    const float wt = exp2f(smx[y * 64 + i] - mm);
                    tz = fmaf(wt, scr[((y * QF + q) * 3 + 0) * 64 + i], tz);
                    t0 = fmaf(wt, scr[((y * QF + q) * 3 + 1) * 64 + i], t0);
                    t1 = fmaf(wt, scr[((y * QF + q) * 3 + 2) * 64 + i], t1);
                }
            }
            const float lz2 = tz > 0.f ? mm + mq.x - 2.f * HEAD + log2f(tz) : NEG;
            LZ[((long)f * B + s) * M + i] = lz2 * LN2;
            low = tz < SURE && mq.x > NEG ? 1 : 0;
#pragma unroll
            for (int v = 0; v < 2; v++) {
                if (v < nv) {
                    const float tv = v == 0 ? t0 : t1;
                    const float mxu = v == 0 ? mq.y : mq.z;
                    const float val = (tz > 0.f && tv > 0.f) ? (mxu - mq.x + log2f(tv) - log2f(tz)) * LN2 : NEG;
                    nmars[(fb[T_NID0 + v] + i) * (long)B + s] = val;
                    if (tv < SURE && mxu > NEG) low |= 2 << v;
                }
            }
            if (mm == NEG) low = 0;                                      // (no child at all)
        }
    }
    if (__builtin_expect(__syncthreads_or(low), 0)) {
        const ColdArgs args(tab, items, LT, U, B, K, N, NP, nf);
        low = with_terms(low, args, smf);
        if (!__syncthreads_or(low)) return;
        const float3 ln = far_sums<KP, TERMS, TT>(low, args, smf);
        if (low) {
            const long s = order[pa + (tid >> 6)];
            const int i = tid & 63;
            int* const mxs = MXU + (long)f * 3 * B + pa + (tid >> 6);
            if (low & 1) LZ[((long)f * B + s) * M + i] = ln.x * LN2;
#pragma unroll
            for (int v = 0; v < 2; v++) {
                const float l = v == 0 ? ln.y : ln.z;
                if (v < nv && (low & (1 | 2 << v)))
                    nmars[(fb[T_NID0 + v] + i) * (long)B + s] = ln.x > NEG && l > NEG ? (l - ln.x) * LN2 : NEG;
            }
            if (low & 2) mxs[0] = enc_max(NEG);                          // (children SKIP2 under a maximum may carry such a
            if (low & 4) mxs[B] = enc_max(NEG);                          //  sum: the backward skips none)
        }
    }
}

// ============================================================================================================== backward

// (-DSR_PROF: each warp's clock64 cycles a phase of the backward, summed over the warps into prof[8])
#ifdef SR_PROF
#define PROF_DECL                                                                                                     \
    __shared__ unsigned long long sprof[NWB][8];                                                                      \
    if (lane < 8) sprof[w][lane] = 0ull;                                                                              \
    __syncwarp();                                                                                                     \
    long long tp_ = clock64();
#define PROF_MARK(k)                                                                                                  \
    {                                                                                                                 \
        const long long t_ = clock64();                                                                               \
        if (lane == 0) sprof[w][k] += (unsigned long long)(t_ - tp_);                                                 \
        tp_ = t_;                                                                                                     \
    }
#define PROF_END                                                                                                      \
    {                                                                                                                 \
        PROF_MARK(7)                                                                                                  \
        __syncthreads();                                                                                              \
        if (prof != nullptr && tid < 8) {                                                                             \
            unsigned long long t = 0;                                                                                 \
            for (int x = 0; x < NWB; x++) t += sprof[x][tid];                                                         \
            atomicAdd(prof + tid, t);                                                                                 \
        }                                                                                                             \
    }
#else
#define PROF_DECL
#define PROF_MARK(k)
#define PROF_END
#endif

// TERMS 1: A' and B' the forward's fp16 copies; 3: A' hi / lo the forward's copies, each warp's B fragments read raw
// (fp32) into registers and split there, B's hi part stored for dA. G split hi + 2^-11 lo (fp16 each; its lo parts over
// the samples' node terms, free once the samples are done): dA = G_hi B'_hi + 2^-11 G_lo B'_hi, dB = A'_hi G_hi + 2^-11
// (A'_hi G_lo + A'_lo G_hi) (A'_lo: three terms). XA (three terms, the EXACT dA: `LowRank(grad_precision = "fp32")`): dB
// first, then B's lo part over A's (no longer read) and dA + 2^-11 G_hi B'_lo -- the factors' fp32 in both gradients
template <int KP, int TERMS>
struct BwGeo {
    static_assert(KP == 32 || KP == 64, "ranks padded to 32 or 64");
    static constexpr int KS = KP / 16;
    static constexpr int TA = TERMS == 3 ? 2 : 1;             // A' parts (hi, lo)
    static constexpr int AROW = KP / 2 + 4;                   // words a row of A' (64 nodes)
    static constexpr int BROW = BTN / 2 + 4;                  // words a row of B' (KP ranks)
    static constexpr int GROW = BTN / 2;                      // words a row of G (64 nodes): no padding, its 16-byte
                                                              //  pieces XOR-swizzled by the row (`g_at`)
    static constexpr int AH = 64 * AROW;
    static constexpr int BH = KP * BROW;
    static constexpr int GH = 64 * GROW;
    static constexpr int ALW = QB * 65 * 4;                   // words: an item's node terms and headers (float4 each)
    static constexpr int RHW = QB * RHS;                      // words: its rho_1 (MASS: u, max c')
    static constexpr int ORW = QB * 2;                        // words: its samples (int64)
    static constexpr int CRW = 2 * BTN;                       // words: the members' children's rows (int32)
    static constexpr int RDW = NWB;                           // words: (one chunk) the warps' parts of a row's bound
    static constexpr int MIW = MASS ? 64 : 0;                 // words: (MASS) an item's m_i
    static constexpr int WORDS = TA * AH + BH + GH + ALW + RHW + ORW + CRW + RDW + MIW;
    static_assert(WORDS * 4 + 1024 <= 102400 / 2, "two CTAs an SM");
    static_assert(GH <= ALW + RHW, "G's lo parts over the node terms' room");
    static_assert(TA == 1 || BH <= AH, "B's lo part over A's lo part (the exact dA)");
};

// (MASS) What a warp keeps in its own pieces of sG while the item's samples run -- its column of G's pieces: written by the warp
// alone, once its samples are done --: sample q's sum over the nodes of its w at the warp's child 2 tq + c, and its c' at the
// children 4 h .. 4 h + 3 of warp w. (Functions, not lambdas of the kernel: capturing its variables, those alone made the
// plain build's code another, 1.5% slower)
__device__ __forceinline__ float* own_row(float* sg, int r, int w) { return sg + 32 * r + 4 * (w ^ (r & 7)); }
__device__ __forceinline__ float* mass_at(float* sg, int w, int tq, int q, int c) { return own_row(sg, 2 * q + c, w) + tq; }
__device__ __forceinline__ float* cp_at(float* sg, int w, int q, int h) { return own_row(sg, 2 * QB + 2 * q + h, w); }

// (MASS) an item's w by their own exponentials, where the factors do not reach: a warp's L0 in, its sums over the samples out
// (`x`, element 4 mt + c), a sample's sums over the nodes to their place in sG (`mass_at`). Out of line: hardly ever run
__device__ __noinline__ void mass_direct(float* x, const float* lm, long lms, const float* dm, long dms, const long* sor, float* sg,
                                         const float* uc, long np, int nq, int M, int tid) {
    const int lane = tid & 31, w = tid >> 5, g = lane >> 2, tq = lane & 3;
    float G[16];
#pragma unroll
    for (int e = 0; e < 16; e++) G[e] = 0.f;
#pragma unroll 1
    for (int q = 0; q < nq; q++) {
        const float2 xc = *reinterpret_cast<const float2*>(uc + q * np);
        const float *const le = lm + sor[q] * lms, *const de = dm + sor[q] * dms;
        float a[2] = {0.f, 0.f};
#pragma unroll 1
        for (int h = 0; h < 8; h++) {
            const int i = 8 * h + g;
            const float e = i < M ? le[i] : NEG, d = e > NEG ? de[i] : 0.f, e2 = e > NEG ? e * LOG2E : 0.f;
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const float v = d * exp2f(x[2 * h + c] + (c ? xc.y : xc.x) - e2);
                G[2 * h + c] += v;
                a[c] += v;
            }
        }
        const bool h2 = g & 4;
        float t = (h2 ? a[1] : a[0]) + __shfl_xor_sync(FULL, h2 ? a[0] : a[1], 16);
        t += __shfl_xor_sync(FULL, t, 8);
        t += __shfl_xor_sync(FULL, t, 4);
        if ((g & 3) == 0) *mass_at(sg, w, tq, q, h2) = t;
    }
#pragma unroll
    for (int e = 0; e < 16; e++) x[e] = G[e];
}

template <int KP, int TERMS, bool GRADS, bool FLOWS, bool DENOM, bool TT, bool XA, bool EFL>
__global__ void __launch_bounds__(NTB, 2) sr_bw_kernel(
        const long* __restrict__ tab, const int4* __restrict__ items, int n_items, int run_len,
        const long* __restrict__ order, const float* __restrict__ LT, const float* __restrict__ U,
        const float4* __restrict__ AL, const float* __restrict__ RH, const int* __restrict__ SCE,
        const __half* __restrict__ AP, const __half* __restrict__ BP, const float* __restrict__ params,
        const long* __restrict__ crow, float* __restrict__ eflows, float* __restrict__ pflows,
        float* __restrict__ denom, int B, int M, int N, int NP, int K, int nf, int R, int Nb, int cbs, int bs,
        int init, unsigned long long* __restrict__ prof, int one, const float* __restrict__ nflows,
        const float* __restrict__ nmars, const float* __restrict__ LZ, const float* __restrict__ gsign,
        const float* __restrict__ ssign, const bool* __restrict__ pmask, const int* __restrict__ MXU) {
    using Gm = BwGeo<KP, TERMS>;
    static_assert(!XA || (TERMS == 3 && GRADS), "the exact dA: three terms, the gradients");
    static_assert(!MASS || GRADS, "the masses' gradient: with the others");
    if constexpr (MASS) one = 0;                                         // (its node terms sr_terms's)
    constexpr int KS = Gm::KS, TA = Gm::TA;
    extern __shared__ __align__(128) float smf[];
    unsigned* const sAh = reinterpret_cast<unsigned*>(smf);              // [TA][64][AROW]: A' (hi, lo)
    unsigned* const sBh = sAh + TA * Gm::AH;                             // [KP][BROW]: B' (hi)
    unsigned* const sG = sBh + Gm::BH;                                   // [64][GROW]: G (fp16, units of 2^-E; `g_at`)
    float* const sAL = reinterpret_cast<float*>(sG + Gm::GH);            // [QB][65] float4
    float* const sRH = sAL + Gm::ALW;                                    // [QB][RHS]
    long* const sOR = reinterpret_cast<long*>(sRH + Gm::RHW);            // [QB]
    int* const sCR = reinterpret_cast<int*>(sOR + QB);                   // [2][BTN]
    float* const sRD = reinterpret_cast<float*>(sCR + 2 * BTN);          // [NWB]
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, tq = lane & 3, lr = lane & 7,
              lq = lane >> 3;
    const int ng = w & 3, hh = w >> 2;                                   // (dA's pieces)
    const int f = blockIdx.y, j0 = blockIdx.x * BTN;
    // the run's items: a row's items all in one run (a later item adds into the dB the first stored) -- a run starts at
    // its first row's first item and ends past its last row's last
    int i_lo = blockIdx.z * run_len, i_hi = min(i_lo + run_len, n_items);
    while (i_lo < n_items && items[i_lo].x >= 0 && !(items[i_lo].w & 1)) i_lo++;
    while (i_hi < n_items && items[i_hi].x >= 0 && !(items[i_hi].w & 1)) i_hi++;
    if (i_lo >= i_hi) return;
    PROF_DECL
    const long* fb = tab + (long)f * F_STRIDE;
    const long* const tf0 = term_of(fb, 0);
    const long* const tf1 = term_of(fb, 1);
    const int K0 = TT ? (int)tf0[TF_K] : K;                              // (term 0's ranks; past them, term 1's)
    const int nv = (int)fb[T_NV];
    const bool hasC = fb[T_C] != 0;
    float* const gC = GRADS ? reinterpret_cast<float*>(fb[T_GC]) : nullptr;
    const long gcs = fb[T_GCS];
    const uint32_t uA = smem_u32(sAh), uB = smem_u32(sBh), uG = smem_u32(sG), uAL = smem_u32(sAL),
                   uRH = smem_u32(sRH), uOR = smem_u32(sOR);
    const int jw = j0 + 8 * w + 2 * tq;                                  // the lane's children jw, jw + 1
    const int jb = j0 + 8 * w + g;                                       // (three terms) its child of B
    const int* const map0 = TT ? reinterpret_cast<const int*>(tf0[TF_MAP]) : nullptr;
    const int* const map1 = TT && K0 < K ? reinterpret_cast<const int*>(tf1[TF_MAP]) : nullptr;
    int cb0 = jb, cb1 = jb;                                              // (three terms) child jb's column of each term's B
    if (TT && TERMS == 3 && jb < N) {
        if (map0 != nullptr) cb0 = map0[jb];
        if (map1 != nullptr) cb1 = map1[jb];
    }
    // (the dB epilogue) whether the warp's children all read one column of a term read through a map, and which: their
    // dB then summed over the warp before one atomic add a rank
    bool one0 = false, one1 = false;
    int oc0 = 0, oc1 = 0;
    if (TT && GRADS) {
        constexpr int MT = KP / 16;
        const int jd = j0 + 8 * ((w / MT) * MT), jl = jd + lane % (8 * MT);
        if (map0 != nullptr) {
            oc0 = jd < N ? map0[jd] : 0;
            one0 = __all_sync(FULL, jl >= N || map0[jl] == oc0);
        }
        if (map1 != nullptr) {
            oc1 = jd < N ? map1[jd] : 0;
            one1 = __all_sync(FULL, jl >= N || map1[jl] == oc1);
        }
    }
    if constexpr (EFL)
        for (int x = tid; x < 2 * BTN; x += NTB) {                       // the members' children's rows
            const int v = x / BTN, j = j0 + x - v * BTN;
            sCR[x] = (v < nv && j < N) ? (int)crow[fb[T_CR0 + v] + j] : 0;
        }
    // (three terms) the warp's B fragments raw, row r's: a rank's term's B at the child's column
    auto load_b = [&](int r_, float (&nb_)[KS][4]) {
        const float* const b0 = term_B(tf0, r_) + cb0;
        const float* const b1 = TT && K0 < K ? term_B(tf1, r_) + cb1 : b0;
        const long w0 = TT ? tf0[TF_W] : N, w1 = TT && K0 < K ? tf1[TF_W] : 0;
#pragma unroll
        for (int ks = 0; ks < KS; ks++)
#pragma unroll
            for (int x = 0; x < 4; x++) {
                const int k = 16 * ks + 2 * tq + (x & 1) + 8 * (x >> 1);
                // (the address chosen, then one load: a choice of loads compiles to a branch a load, serialized)
                const float* const p = (!TT || k < K0) ? b0 + k * w0 : b1 + (k - K0) * w1;
                nb_[ks][x] = (jb < N && k < K) ? __ldcs(p) : 0.f;           // (read once: evict first)
            }
    };

    // an item's staged operands: A' (TA parts) [64][KP], one term B' [KP][its BTN children] (the forward's fp16
    // copies), its samples' node terms, rho_1 and indices (position-ordered: contiguous)
    auto issue = [&](const int4 t) {
        const long blk = (long)t.x * nf + f;
        const int pa = t.y, nq = t.z - t.y;
        for (int pc = tid; pc < TA * 8 * KP; pc += NTB) {
            const int pt = pc / (8 * KP), q = pc - pt * 8 * KP, i = q / (KP / 8), k8 = q - i * (KP / 8);
            cp_async16(uA + (pt * Gm::AH + i * Gm::AROW + 4 * k8) * 4, AP + ((blk * TA + pt) * 64 + i) * KP + 8 * k8, 16);
        }
        if constexpr (TERMS == 1) {
            for (int pc = tid; pc < KP * (BTN / 8); pc += NTB) {
                const int k = pc / (BTN / 8), c8 = pc - k * (BTN / 8);
                cp_async16(uB + (k * Gm::BROW + 4 * c8) * 4, BP + (blk * KP + k) * NP + j0 + 8 * c8, 16);
            }
        }
        if (!one) {
            for (int pc = tid; pc < nq * 65; pc += NTB)
                cp_async16(uAL + 4 * pc * 4, AL + ((long)f * B + pa) * 65 + pc, 16);
            for (int pc = tid; pc < nq * (RHS / 4); pc += NTB)
                cp_async16(uRH + 4 * pc * 4, RH + ((long)f * B + pa) * RHS + 4 * pc, 16);
        }
        if (tid < nq) cp_async8(uOR + 2 * tid * 4, order + pa + tid, 8);
        if constexpr (MASS) {
            if (tid < 16)                                                // (m_i [64], a lane's eight together: past sRD)
                cp_async16(smem_u32(sRD + NWB + 4 * tid), RH + (long)nf * B * RHS + ((long)f * B + pa) * 64 + 4 * tid, 16);
            for (int pc = tid; pc < nq * 16; pc += NTB)
                cp_async16(smem_u32(cp_at(reinterpret_cast<float*>(sG), (pc & 15) >> 1, pc >> 4, pc & 1)),
                           U + ((long)(f * 3 + 2) * B + pa + (pc >> 4)) * NP + j0 + 4 * (pc & 15), 16);
        }
        cp_commit();
    };

    float lt[4][4];                                                      // the warp's log2 theta (the logits' C operand): the
#pragma unroll                                                           //  CTA's family and children for all its items
    for (int mt = 0; mt < 4; mt++) {
        const float* lp = LT + ((long)f * 64 + 16 * mt + g) * NP + jw;
        const float2 x0 = *reinterpret_cast<const float2*>(lp), x1 = *reinterpret_cast<const float2*>(lp + 8 * NP);
        lt[mt][0] = x0.x; lt[mt][1] = x0.y; lt[mt][2] = x1.x; lt[mt][3] = x1.y;
    }
    float Fp[16], W0[16], W1[16];                                        // element 4 mt + c
#pragma unroll
    for (int e = 0; e < 16; e++) Fp[e] = W0[e] = W1[e] = 0.f;
    // the lane's children's U rows (slot 2: c'; 0, 1: the members'), a sample p at + p NP
    const float* const Uc = U + ((long)(f * 3 + 2) * B) * NP + jw;
    const float* const U0 = U + ((long)(f * 3) * B) * NP + jw;
    const float* const U1 = U + ((long)(f * 3 + 1) * B) * NP + jw;
    int4 itn = items[i_lo];                                              // (the next item, read an item ahead)
    float sce = NEG;                                                     // (one chunk: the row's SCE, made at its first item)
#pragma unroll 1
    for (int ii = i_lo; ii < i_hi; ii++) {                              // (the run's chunk-CTAs in step: an item's shared
        const int4 it = itn;                                             //  operands read by all of them at once, from L2)
        if (ii + 1 < i_hi) itn = items[ii + 1];
        if (it.x < 0) continue;
        const int r = it.x, pa = it.y, pb = it.z;
        const bool first = it.w & 1;
        if (pa == pb) {                                                  // a row without samples: its dB zero (a term
            if (GRADS && first && init && one) {                         //  read through a map: zeroed whole first);
                for (int t = 0; t < NTERM; t++) {                        //  (one chunk) its dA too -- no sr_bw_init
                    const long* const tf = term_of(fb, t);
                    float* const gA = (int)tf[TF_K] > 0 ? term_gA(tf, r) : nullptr;
                    if (gA != nullptr)
                        for (int e = tid; e < M * (int)tf[TF_K]; e += NTB) gA[e] = 0.f;
                }
            }
            if (GRADS && first && init) {
                for (int x = tid; x < K * (BTN / 4); x += NTB) {
                    const int k = x / (BTN / 4), j = j0 + 4 * (x - k * (BTN / 4));
                    const bool s = TT && k >= K0;
                    const long* const tf = s ? tf1 : tf0;
                    float* const dBr = term_gB(tf, r);
                    if (j < N && dBr != nullptr && (!TT || tf[TF_MAP] == 0))
                        *reinterpret_cast<float4*>(dBr + (long)(s ? k - K0 : k) * N + j) = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
            continue;
        }
        issue(it);
        // loads whose latency the staging covers: (three terms) the warp's B fragments raw, the first sample's children's
        // values (registers, a sample ahead from here on). (Loaded an item ahead instead, they spill: their spill stores
        // wait for the loads)
        float nb[KS][4];
        if constexpr (TERMS == 3) load_b(r, nb);
        float2 nc = make_float2(0.f, 0.f);                               // (MASS: staged)
        if constexpr (!MASS) nc = __ldcs(reinterpret_cast<const float2*>(Uc + (long)pa * NP));
        float2 n0 = __ldcs(reinterpret_cast<const float2*>(U0 + (long)pa * NP));
        float2 n1 = nv > 1 ? __ldcs(reinterpret_cast<const float2*>(U1 + (long)pa * NP)) : make_float2(NEG, NEG);
        PROF_MARK(1)
        cp_wait<0>();
        __syncthreads();                                                 // [A] the item's staged operands
        PROF_MARK(0)
        if (one) {
            // ONE CHUNK (no sr_bw_init, no sr_terms): at a row's first item its bound -- the largest log2 (|sign| (f_0 +
            // f_1)) over its samples (all its items': one run) and nodes, G's scale --, and each item's samples' node
            // terms and headers into sAL / sRH: sr_terms's arithmetic, value for value
            auto terms_of = [&](long s_, int i, float& lz, float (&lu)[2], float (&lw)[2]) {
                lz = i < M ? LZ[((long)f * B + s_) * M + i] : NEG;
#pragma unroll
                for (int v = 0; v < 2; v++) {
                    const bool ok = v < nv && i < M;
                    const long at = ok ? (fb[T_NID0 + v] + i) * (long)B + s_ : 0;
                    const float lf = ok ? nflows[at] : NEG, ln = ok ? nmars[at] : NEG;
                    const bool live = lf > NEG && lz > NEG;
                    lu[v] = (live && ln > NEG) ? (lf - ln - lz) * LOG2E : NEG;
                    lw[v] = live ? (lf - lz) * LOG2E : NEG;
                }
            };
            auto a2_of = [](const float (&lw)[2]) {
                const float mx = fmaxf(lw[0], lw[1]);
                return mx > NEG ? mx + log2f(exp2f(lw[0] - mx) + exp2f(lw[1] - mx)) : NEG;
            };
            // a sample's bound term: log2 (|sign| (f_0 + f_1)) at node i (-inf: none)
            auto bound_of = [&](long s_, int i, float lz, float a2) {
                const float l = (i < M && a2 > NEG) ? a2 + lz * LOG2E : NEG;
                const float gs = gsign != nullptr ? fabsf(gsign[s_]) : 1.f;
                return (l > NEG && gs > 0.f) ? l + log2f(gs) : NEG;
            };
            int pe = pb;                                                 // (the row's last item: its run's)
            if (GRADS && first)
                for (int k = ii + 1; k < i_hi && items[k].x == r; k++) pe = items[k].z;
            float m = NEG;
            if (GRADS && first && pe > pb) {                             // (a row of several items: its bound first)
                for (int x = tid; x < (pe - pa) * 64; x += NTB) {
                    const long s_ = order[pa + (x >> 6)];
                    const int i = x & 63;
                    float lz, lu[2], lw[2];
                    terms_of(s_, i, lz, lu, lw);
                    m = fmaxf(m, bound_of(s_, i, lz, a2_of(lw)));
                }
            }
            for (int x = tid; x < (pb - pa) * 64; x += NTB) {
                const int q = x >> 6, i = x & 63;
                const long s_ = sOR[q];
                float lz, lu[2], lw[2];
                terms_of(s_, i, lz, lu, lw);
                const float a2 = a2_of(lw);
                if (GRADS && first && pe == pb) m = fmaxf(m, bound_of(s_, i, lz, a2));     // (a row of one item: here)
                reinterpret_cast<float4*>(sAL)[q * 65 + i] = make_float4(lu[0], lu[1], a2, a2 > NEG ? exp2f(lw[0] - a2) : 0.f);
                sRH[q * 64 + i] = a2 > NEG ? exp2f(lw[1] - a2) : 0.f;
                if (i == 0) {
                    const int fl = (pmask == nullptr || pmask[s_] ? 1 : 0) | (ssign != nullptr && ssign[s_] < 0.f ? 2 : 0);
                    reinterpret_cast<float4*>(sAL)[q * 65 + 64] = make_float4(
                        gsign != nullptr ? gsign[s_] : 1.f, (float)fl, dec_max(MXU[((long)f * 3) * B + pa + q]) - SKIP2,
                        nv > 1 ? dec_max(MXU[((long)f * 3 + 1) * B + pa + q]) - SKIP2 : CUDART_INF_F);
                }
            }
            if (GRADS && first) {                                        // (the row's bound over the CTA's warps: their
#pragma unroll                                                           //  parts in sRD, read before the next item's [A])
                for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL, m, o));
                if (lane == 0) sRD[w] = m;
            }
            __syncthreads();                                             // (the node terms, the warps' bounds)
            if (GRADS && first) {
                sce = NEG;
#pragma unroll
                for (int x = 0; x < NWB; x++) sce = fmaxf(sce, sRD[x]);
            }
        }
        unsigned bfh[KS][2], bfl[KS][2];                                 // (three terms) the warp's B fragments, hi / lo
        if constexpr (TERMS == 3) {
#pragma unroll
            for (int ks = 0; ks < KS; ks++) {
                split_h2(nb[ks][0], nb[ks][1], bfh[ks][0], bfl[ks][0]);
                split_h2(nb[ks][2], nb[ks][3], bfh[ks][1], bfl[ks][1]);
            }
#pragma unroll
            for (int ks = 0; ks < KS; ks += 2)                           // (B's hi part for dA: the warp's children)
                stsm4t(uB + ((16 * (ks + (lq >> 1)) + 8 * (lq & 1) + lr) * Gm::BROW + 4 * w) * 4, bfh[ks][0], bfh[ks][1],
                       bfh[ks + 1][0], bfh[ks + 1][1]);
        }
        const int nq = pb - pa;
        float gsc = 1.f, gun = 1.f;                                      // G in units of 2^E (|G| <= 1 by SCE's bound)
        if (GRADS) {
            const float e = one ? sce : dec_max(SCE[(long)f * R + r]);
            if (e > NEG) {                                               // (a row of vanishing flows: 2^-E within fp32)
                const float E = fmaxf(ceilf(e + 1.f + log2f((float)nq)), -120.f);
                gsc = exp2f(-E);
                gun = exp2f(E);
            }
        }
        const float4* const sal = reinterpret_cast<const float4*>(sAL);
        const float* const srh = sRH;

        // the logits of the warp's 64 nodes x 8 children (log2 theta the first C operand)
        float L[4][4];
        if constexpr (TERMS == 1) {
#pragma unroll
            for (int ks = 0; ks < KS; ks++) {
                unsigned bh[2];
                ldsm2t(bh, uB + ((16 * ks + 8 * (lq & 1) + lr) * Gm::BROW + 4 * w) * 4);
#pragma unroll
                for (int mt = 0; mt < 4; mt++) {
                    unsigned av[4];
                    ldsm4(av, uA + ((16 * mt + 8 * (lq & 1) + lr) * Gm::AROW + 8 * ks + 4 * (lq >> 1)) * 4);
                    if (ks == 0) {
                        if constexpr (MASS) {
                            const float z4[4] = {0.f, 0.f, 0.f, 0.f};
                            mma_c(L[mt], av, bh[0], bh[1], z4);
                        } else {
                            mma_c(L[mt], av, bh[0], bh[1], lt[mt]);
                        }
                    }
                    else mma_acc(L[mt], av, bh[0], bh[1]);
                }
            }
        } else {                                                         // 2^-11 (hi lo + lo hi) + log2 theta, then hi hi
#pragma unroll
            for (int mt = 0; mt < 4; mt++) {
                L[mt][0] = L[mt][1] = L[mt][2] = L[mt][3] = 0.f;
                const uint32_t o = ((16 * mt + 8 * (lq & 1) + lr) * Gm::AROW + 4 * (lq >> 1)) * 4;
#pragma unroll
                for (int ks = 0; ks < KS; ks++) {
                    unsigned ah[4], al[4];
                    ldsm4(ah, uA + o + 32 * ks);
                    ldsm4(al, uA + Gm::AH * 4 + o + 32 * ks);
                    mma_acc(L[mt], ah, bfl[ks][0], bfl[ks][1]);
                    mma_acc(L[mt], al, bfh[ks][0], bfh[ks][1]);
                }
#pragma unroll
                for (int x = 0; x < 4; x++) L[mt][x] = MASS ? L[mt][x] * LO_DOWN : fmaf(L[mt][x], LO_DOWN, lt[mt][x]);
#pragma unroll
                for (int ks = 0; ks < KS; ks++) {
                    unsigned ah[4];
                    ldsm4(ah, uA + o + 32 * ks);
                    mma_acc(L[mt], ah, bfh[ks][0], bfh[ks][1]);
                }
            }
        }
        float G[4][4];
        if constexpr (MASS) {
            // the masses' gradient over the item's samples (the head): L is L0 here, log2 theta added after
            const float* const lm = reinterpret_cast<const float*>(fb[T_LM]);
            float* const sg = reinterpret_cast<float*>(sG);
            float P[4][4];
#pragma unroll
            for (int mt = 0; mt < 4; mt++) G[mt][0] = G[mt][1] = G[mt][2] = G[mt][3] = 0.f;
            if (lm != nullptr) {
                // a sample's sums over the warp's 64 nodes: a reduce-scatter over g's high bit, two all-reduces
                auto keep = [&](int q, float x0, float x1) {
                    const bool h2 = g & 4;
                    float t = (h2 ? x1 : x0) + __shfl_xor_sync(FULL, h2 ? x0 : x1, 16);
                    t += __shfl_xor_sync(FULL, t, 8);
                    t += __shfl_xor_sync(FULL, t, 4);
                    if ((g & 3) == 0) *mass_at(sg, w, tq, q, h2) = t;
                };
                bool out = false;                                        // (past the factors' reach)
                {
                    const float4* const smi = reinterpret_cast<const float4*>(sRD + NWB) + 2 * g;
                    const float4 m0 = smi[0], m1 = smi[1];
                    const float m_[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
#pragma unroll
                    for (int mt = 0; mt < 4; mt++)
#pragma unroll
                        for (int c = 0; c < 4; c++) {
                            P[mt][c] = exp2f(L[mt][c] - m_[2 * mt + (c >> 1)]);
                            out |= !(P[mt][c] <= MASS_P);
                        }
                }
#pragma unroll 1
                for (int q = 0; q < pb - pa; q++) {
                    const float2 xc = reinterpret_cast<const float2*>(cp_at(sg, w, q, tq >> 1))[tq & 1];
                    const float mc = sRH[RHS * q + 64], va = exp2f(xc.x - mc), vb = exp2f(xc.y - mc);
                    const float4 u0 = reinterpret_cast<const float4*>(sRH)[(RHS / 4) * q + 2 * g],
                                 u1 = reinterpret_cast<const float4*>(sRH)[(RHS / 4) * q + 2 * g + 1];
                    const float u_[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
                    float a0 = 0.f, a1 = 0.f;
#pragma unroll
                    for (int h = 0; h < 8; h++) {
                        const int mt = h >> 1, c = 2 * (h & 1);
                        a0 = fmaf(P[mt][c], u_[h], a0);
                        a1 = fmaf(P[mt][c + 1], u_[h], a1);
                        G[mt][c] = fmaf(u_[h], va, G[mt][c]);
                        G[mt][c + 1] = fmaf(u_[h], vb, G[mt][c + 1]);
                    }
                    keep(q, va * a0, vb * a1);
                }
#pragma unroll
                for (int mt = 0; mt < 4; mt++)
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        G[mt][c] *= P[mt][c];
                        out |= !(fabsf(G[mt][c]) < CUDART_INF_F);
                    }
                if (__any_sync(FULL, out)) {                             // (w's own exponentials: any scores)
                    float x_[16];
#pragma unroll
                    for (int e = 0; e < 16; e++) x_[e] = L[e >> 2][e & 3];
                    mass_direct(x_, lm, fb[T_LMS], reinterpret_cast<const float*>(fb[T_DM]), fb[T_DMS], sOR, sg,
                                Uc + (long)pa * NP, NP, pb - pa, M, tid);
#pragma unroll
                    for (int e = 0; e < 16; e++) G[e >> 2][e & 3] = x_[e];
                }
                __syncwarp();                                            // (the sums kept: read by other lanes)
            }
#pragma unroll
            for (int mt = 0; mt < 4; mt++)
#pragma unroll
                for (int c = 0; c < 4; c++) L[mt][c] += lt[mt][c];
        } else {
#pragma unroll
            for (int mt = 0; mt < 4; mt++) G[mt][0] = G[mt][1] = G[mt][2] = G[mt][3] = 0.f;
        }
        PROF_MARK(2)
#pragma unroll 1
        for (int p = pa; p < pb; p++) {
            const int q = p - pa;
            const float2 xc = MASS ? reinterpret_cast<const float2*>(cp_at(reinterpret_cast<float*>(sG), w, q, tq >> 1))[tq & 1] : nc,
                         x0 = n0, x1 = n1;
            if (p + 1 < pb) {
                if constexpr (!MASS) nc = __ldcs(reinterpret_cast<const float2*>(Uc + (long)(p + 1) * NP));
                n0 = __ldcs(reinterpret_cast<const float2*>(U0 + (long)(p + 1) * NP));
                if (nv > 1) n1 = __ldcs(reinterpret_cast<const float2*>(U1 + (long)(p + 1) * NP));
            }
            const float4 hd = sal[q * 65 + 64];                          // (sign, flags, the members' skip thresholds)
            const float gs = hd.x;
            const int fl = (int)hd.y;
            bool live0, live1;                                           // (the warp's children carry member v's mass)
            {
                float m0 = fmaxf(x0.x, x0.y), m1 = fmaxf(x1.x, x1.y);
                m0 = fmaxf(m0, __shfl_xor_sync(FULL, m0, 1));
                m1 = fmaxf(m1, __shfl_xor_sync(FULL, m1, 1));
                m0 = fmaxf(m0, __shfl_xor_sync(FULL, m0, 2));
                m1 = fmaxf(m1, __shfl_xor_sync(FULL, m1, 2));
                live0 = m0 > hd.z;
                live1 = nv > 1 && m1 > hd.w;
            }
            float e0[2] = {0.f, 0.f}, e1[2] = {0.f, 0.f}, dd[2] = {0.f, 0.f};
#pragma unroll
            for (int mt = 0; mt < 4; mt++) {
                const float4 aa = sal[q * 65 + 16 * mt + g], ab = sal[q * 65 + 16 * mt + g + 8];
                float tt[4], qa[4], qb[4];
#pragma unroll
                for (int c = 0; c < 4; c++)
                    tt[c] = exp2f(L[mt][c] + ((c & 1) ? xc.y : xc.x) + ((c & 2) ? ab.z : aa.z));
                if (live0) {
#pragma unroll
                    for (int c = 0; c < 4; c++)
                        qa[c] = exp2f(L[mt][c] + ((c & 1) ? x0.y : x0.x) + ((c & 2) ? ab.x : aa.x));
                } else {
                    qa[0] = qa[1] = qa[2] = qa[3] = 0.f;
                }
                if (live1) {
#pragma unroll
                    for (int c = 0; c < 4; c++)
                        qb[c] = exp2f(L[mt][c] + ((c & 1) ? x1.y : x1.x) + ((c & 2) ? ab.y : aa.y));
                } else {
                    qb[0] = qb[1] = qb[2] = qb[3] = 0.f;
                }
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    if constexpr (EFL) {
                        e0[c & 1] += qa[c];
                        e1[c & 1] += qb[c];
                    }
                    if (GRADS) {
                        const float gg = qa[c] + qb[c] - tt[c];
                        G[mt][c] = fmaf(gs, gg, G[mt][c]);
                        dd[c & 1] += gg;
                    }
                }
                if (FLOWS && (fl & 1)) {                                 // (a negative sample's phases exchanged)
                    if (!(fl & 2)) {
                        float r0 = 0.f, r1 = 0.f;
                        if (DENOM) {
                            r0 = MASS ? 1.f - aa.w : srh[q * 64 + 16 * mt + g];
                            r1 = MASS ? 1.f - ab.w : srh[q * 64 + 16 * mt + g + 8];
                        }
#pragma unroll
                        for (int c = 0; c < 4; c++) {
                            const int e = 4 * mt + c;
                            Fp[e] += qa[c] + qb[c];
                            if (DENOM) {
                                W0[e] = fmaf(tt[c], (c & 2) ? ab.w : aa.w, W0[e]);
                                W1[e] = fmaf(tt[c], (c & 2) ? r1 : r0, W1[e]);
                            }
                        }
                    } else {
#pragma unroll
                        for (int c = 0; c < 4; c++) {
                            const int e = 4 * mt + c;
                            Fp[e] += tt[c];
                            if (DENOM) {
                                W0[e] += qa[c];
                                W1[e] += qb[c];
                            }
                        }
                    }
                }
            }
            // the sums over the 64 nodes (the warp's): a reduce-scatter over g's high bit, all-reduces over the others;
            // lanes g = 0 (v[0 .. 2]) and g = 4 (v[3 .. 5]) store: v = (e0, e1, dd) x the lane's two children
            if constexpr (!EFL) {                                        // (the children's flows read by no one: dC alone,
                if (GRADS && hasC && gC != nullptr) {                    //  lanes g < 4 child jw, g >= 4 child jw + 1)
                    const bool h2 = g & 4;
                    float u = (h2 ? dd[1] : dd[0]) + __shfl_xor_sync(FULL, h2 ? dd[0] : dd[1], 16);
                    u += __shfl_xor_sync(FULL, u, 8);
                    u += __shfl_xor_sync(FULL, u, 4);
                    const int j = jw + (h2 ? 1 : 0);
                    if ((g & 3) == 0 && j < N) {                         // (adding: a reduction, not a read -- one writer
                        float* const d = gC + sOR[q] * gcs + j;          //  an element; no wait for the old value)
                        if constexpr (MASS) {
                            const float* const m = mass_at(reinterpret_cast<float*>(sG), w, tq, q, h2);
                            const float x = gs * u + (fb[T_LM] != 0 ? *m : 0.f);
                            if (init) __stcs(d, x);
                            else red_add(d, x);
                        } else if (init) __stcs(d, gs * u);
                        else red_add(d, gs * u);
                    }
                }
            } else {
                const float v[6] = {e0[0], e0[1], e1[0], e1[1], dd[0], dd[1]};
                const bool h2 = g & 4;
                float u3[3];
#pragma unroll
                for (int m = 0; m < 3; m++) {
                    const float send = h2 ? v[m] : v[m + 3], kept = h2 ? v[m + 3] : v[m];
                    u3[m] = kept + __shfl_xor_sync(FULL, send, 16);
                }
#pragma unroll
                for (int m = 0; m < 3; m++) {
                    u3[m] += __shfl_xor_sync(FULL, u3[m], 8);
                    u3[m] += __shfl_xor_sync(FULL, u3[m], 4);
                }
                if ((g & 3) == 0) {
                    const long s = sOR[q];
#pragma unroll
                    for (int m = 0; m < 3; m++) {
                        const int idx = (h2 ? 3 : 0) + m, o = idx >> 1, j = jw + (idx & 1);
                        if (j < N) {
                            if (o < 2) {
                                if (o < nv)
                                    eflows[sCR[o * BTN + j - j0] * (long)B + s] = u3[m] > 0.f ? __logf(u3[m]) : NEG;
                            } else if (GRADS && hasC) {
                                if (gC != nullptr) {
                                    float* const d = gC + s * gcs + j;
                                    if constexpr (MASS) {
                                        const float* const at = mass_at(reinterpret_cast<float*>(sG), w, tq, q, idx & 1);
                                        const float x = gs * u3[m] + (fb[T_LM] != 0 ? *at : 0.f);
                                        if (init) *d = x;
                                        else red_add(d, x);
                                    } else if (init) *d = gs * u3[m];
                                    else red_add(d, gs * u3[m]);
                                }
                            }
                        }
                    }
                }
            }
        }
        PROF_MARK(3)
        if constexpr (MASS) __syncwarp();                                // (what the warp kept in its part of sG: read)
        unsigned glo[2][4];                                              // G's lo parts (stored after [B])
        if (GRADS) {                                                     // G = hi + 2^-11 lo (fp16 each, units of 2^-E): hi
#pragma unroll                                                           //  into sG
            for (int h = 0; h < 2; h++) {
                unsigned ghi[4];
                split_h2(G[2 * h][0] * gsc, G[2 * h][1] * gsc, ghi[0], glo[h][0]);
                split_h2(G[2 * h][2] * gsc, G[2 * h][3] * gsc, ghi[1], glo[h][1]);
                split_h2(G[2 * h + 1][0] * gsc, G[2 * h + 1][1] * gsc, ghi[2], glo[h][2]);
                split_h2(G[2 * h + 1][2] * gsc, G[2 * h + 1][3] * gsc, ghi[3], glo[h][3]);
                stsm4(g_at(uG, 16 * (2 * h + (lq >> 1)) + 8 * (lq & 1) + lr, w), ghi[0], ghi[1], ghi[2], ghi[3]);
            }
        }
        __syncthreads();                                                 // [B] the item's G hi (and B's hi part); every
        const uint32_t uGl = uAL;                                        //  warp done with the samples' node terms
        if (GRADS) {
#pragma unroll                                                           // G's lo parts over the node terms' room
            for (int h = 0; h < 2; h++)
                stsm4(g_at(uGl, 16 * (2 * h + (lq >> 1)) + 8 * (lq & 1) + lr, w), glo[h][0], glo[h][1], glo[h][2],
                      glo[h][3]);
            __syncthreads();                                             // [B'] G's lo parts
        }
        PROF_MARK(4)
        if (GRADS) {
            // dA = G B'^T over the chunk's 64 children: the warp's 16 nodes (ng) x KP / 2 ranks (hh), added into the row's
            constexpr int NTA = KP / 16;                                 // (rank n-tiles a warp)
            const int rb = hh * (KP / 2);
            const int rGa = 16 * ng + 8 * (lq & 1) + lr;                  // (the lane's row of G for its A fragments)
            const uint32_t uBl = uA + Gm::AH * 4;                        // (XA: B's lo part, over A's once dB is made)
            auto dA_all = [&]() {
                float da[NTA][4];
#pragma unroll
                for (int x = 0; x < NTA; x++) da[x][0] = da[x][1] = da[x][2] = da[x][3] = 0.f;
                auto dA_pass = [&](uint32_t gbase, uint32_t bbase) {
#pragma unroll
                    for (int kk = 0; kk < BTN / 16; kk++) {
                        unsigned ga[4];
                        ldsm4(ga, g_at(gbase, rGa, 2 * kk + (lq >> 1)));
#pragma unroll
                        for (int pp = 0; pp < NTA / 2; pp++) {
                            unsigned bt[4];
                            ldsm4(bt, bbase + ((rb + 16 * pp + 8 * (lq >> 1) + lr) * Gm::BROW + 4 * (lq & 1)) * 4 + 32 * kk);
                            mma_acc(da[2 * pp], ga, bt[0], bt[1]);
                            mma_acc(da[2 * pp + 1], ga, bt[2], bt[3]);
                        }
                    }
                };
                dA_pass(uGl, uB);                                        // (the lo parts: 2^-11 of them, first -- G's,
                if constexpr (XA) dA_pass(uG, uBl);                      //  and B's for the exact dA)
#pragma unroll
                for (int x = 0; x < NTA; x++)
#pragma unroll
                    for (int y = 0; y < 4; y++) da[x][y] *= LO_DOWN;
                dA_pass(uG, uB);
                float* const dAr0 = term_gA(tf0, r);
                float* const dAr1 = TT && K0 < K ? term_gA(tf1, r) : nullptr;
                const int rA = 16 * ng + g;
#pragma unroll
                for (int x = 0; x < NTA; x++) {
                    const int k = rb + 8 * x + 2 * tq;
                    const bool s = TT && k >= K0;                        // (a pair k, k + 1 one term's: K0 even where
                    const int kt = s ? K - K0 : K0, kl = s ? k - K0 : k; //  there is a term 1)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int i = rA + 8 * h;
                        if (i < M && k < K) {
                            float* const d = (s ? dAr1 : dAr0) + (long)i * kt + kl;
                            const float v0 = da[x][2 * h] * gun, v1 = da[x][2 * h + 1] * gun;
                            if (one && first && init) {                  // (one chunk: the row's first item its
                                d[0] = v0;                               //  first writer -- no sr_bw_init -- later
                                if (kl + 1 < kt) d[1] = v1;              //  items of the row add, in this CTA)
                            } else if ((kt & 1) == 0) red_add2(d, v0, v1);
                            else {
                                red_add(d, v0);
                                if (kl + 1 < kt) red_add(d + 1, v1);
                            }
                        }
                    }
                }
            };
            if constexpr (!XA) dA_all();
            PROF_MARK(5)
            // dB = ln 2 A'^T G over the 64 nodes: the warp's rank m-tile mt, its MT child n-tiles from nt0
            constexpr int MT = KP / 16;
            const int mt = w % MT, nt0 = (w / MT) * MT;
            float db[MT][4];
#pragma unroll
            for (int x = 0; x < MT; x++) db[x][0] = db[x][1] = db[x][2] = db[x][3] = 0.f;
            auto dB_pass = [&](uint32_t base, uint32_t gbase) {
#pragma unroll
                for (int kk = 0; kk < 4; kk++) {
                    unsigned aa[4];
                    ldsm4t(aa, base + ((16 * kk + 8 * (lq >> 1) + lr) * Gm::AROW + 8 * mt + 4 * (lq & 1)) * 4);
#pragma unroll
                    for (int pp = 0; pp < MT / 2; pp++) {
                        unsigned bb[4];
                        ldsm4t(bb, g_at(gbase, 16 * kk + 8 * (lq & 1) + lr, nt0 + 2 * pp + (lq >> 1)));
                        mma_acc(db[2 * pp], aa, bb[0], bb[1]);
                        mma_acc(db[2 * pp + 1], aa, bb[2], bb[3]);
                    }
                }
            };
            dB_pass(uA, uGl);                                            // (the lo parts: 2^-11 of them, first -- G's, and
            if constexpr (TERMS == 3) dB_pass(uA + Gm::AH * 4, uG);      //  A's at three terms)
#pragma unroll
            for (int x = 0; x < MT; x++)
#pragma unroll
                for (int y = 0; y < 4; y++) db[x][y] *= LO_DOWN;
            dB_pass(uA, uG);
            const float sc = LN2 * gun;
            float* const gBr0 = term_gB(tf0, r);                          // (each term's row: a rank's chosen, no branch)
            float* const gBr1 = TT && K0 < K ? term_gB(tf1, r) : gBr0;
            const long gw0 = TT ? tf0[TF_W] : N, gw1 = TT && K0 < K ? tf1[TF_W] : 0;
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int k = 16 * mt + g + 8 * h;
                const bool s = TT && k >= K0;
                float* const dBr = k < K ? (s ? gBr1 : gBr0) : nullptr;
                const int* const mp = s ? map1 : map0;
                const long kl = s ? k - K0 : k;
                const long wt = s ? gw1 : gw0;
                if constexpr (TT) {
                    // a term read through a map: its columns' sums added atomically -- the warp's children summed
                    // first where they all read one column (one0 / one1); a quad (lanes tq) holds a rank's children
                    const bool one = mp != nullptr && (s ? one1 : one0);
                    float acc = 0.f;
                    if (one) {
#pragma unroll
                        for (int x = 0; x < MT; x++)
                            if (j0 + 8 * (nt0 + x) + 2 * tq < N) acc += db[x][2 * h] + db[x][2 * h + 1];
                    }
                    acc += __shfl_xor_sync(FULL, acc, 1);
                    acc += __shfl_xor_sync(FULL, acc, 2);
                    if (one) {
                        if (tq == 0 && acc != 0.f && dBr != nullptr)
                            red_add(dBr + kl * wt + (s ? oc1 : oc0), acc * sc);
                        continue;
                    }
                }
                if (dBr == nullptr) continue;
#pragma unroll
                for (int x = 0; x < MT; x++) {
                    const int j = j0 + 8 * (nt0 + x) + 2 * tq;
                    if (j >= N) continue;
                    if (TT && mp != nullptr) {
                        float* const d = dBr + kl * wt;
                        red_add(d + mp[j], db[x][2 * h] * sc);
                        red_add(d + mp[j + 1], db[x][2 * h + 1] * sc);
                        continue;
                    }
                    float* const d = dBr + kl * N + j;
                    const float v0 = db[x][2 * h] * sc, v1 = db[x][2 * h + 1] * sc;
                    if (first && init) __stcs(reinterpret_cast<float2*>(d), make_float2(v0, v1));   // (written once)
                    else red_add2(d, v0, v1);                           // (added: one writer, no wait for the old value)
                }
            }
            if constexpr (XA) {                                          // the exact dA: B's lo part over A's
                __syncthreads();                                         // [D] dB made: A's lo part no longer read
                float nbx[KS][4];
                load_b(r, nbx);                                          // (the warp's B fragments again: L2's)
                unsigned bxh[KS][2], bxl[KS][2];
#pragma unroll
                for (int ks = 0; ks < KS; ks++) {
                    split_h2(nbx[ks][0], nbx[ks][1], bxh[ks][0], bxl[ks][0]);
                    split_h2(nbx[ks][2], nbx[ks][3], bxh[ks][1], bxl[ks][1]);
                }
#pragma unroll
                for (int ks = 0; ks < KS; ks += 2)                       // (B's layout, as its hi part's for dA)
                    stsm4t(uBl + ((16 * (ks + (lq >> 1)) + 8 * (lq & 1) + lr) * Gm::BROW + 4 * w) * 4, bxl[ks][0],
                           bxl[ks][1], bxl[ks + 1][0], bxl[ks + 1][1]);
                __syncthreads();                                         // [D'] B's lo part
                dA_all();
            }
        }
        PROF_MARK(6)
        __syncthreads();                                                 // [C] the item's operands read (the next's staging)
    }

    // the run's statistics: F+, W (divided by theta) into the circuit's buffers
    if (FLOWS) {
        const long p0 = fb[T_P0], pf0 = fb[T_PF], dn0 = fb[T_DN0], dn1 = fb[T_DN1];
#pragma unroll
        for (int e = 0; e < 16; e++) {
            const int mt = e >> 2, c = e & 3;
            const int i = 16 * mt + g + 8 * (c >> 1), j = jw + (c & 1);
            if (i < M && j < N) {
                const long o = grid_at(i, j, Nb, cbs, bs);
                if (Fp[e] != 0.f) red_add(pflows + pf0 + o, Fp[e]);
                if (DENOM) {
                    const float th = params[p0 + o];
                    if (th > 0.f) {
                        if (W0[e] != 0.f) red_add(denom + dn0 + o, W0[e] / th);
                        if (nv > 1 && W1[e] != 0.f) red_add(denom + dn1 + o, W1[e] / th);
                    }
                }
            }
        }
    }
    PROF_END
}

// ============================================================================================================== host

template <typename K_>
void smem_attr(K_ kern, int bytes) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
}

const long* tab_ptr(const torch::Tensor& tab) { return reinterpret_cast<const long*>(tab.data_ptr<int64_t>()); }

// the backward's launch arguments, and its launch: EFL = false (the children's flows not made) built only with the gradients
struct BwArgs {
    const long* tab; const int4* items; int n_items, run_len; const long* order; const float* LT; const float* U; const float4* AL;
    const float* RH; const int* SCE; const __half* AP; const __half* BP; const float* params; const long* crow; float* eflows;
    float* pflows; float* denom; int B, M, N, NP, K, nf, R, Nb, cbs, bs, init; unsigned long long* prof;
    int one; const float* nflows; const float* nmars; const float* LZ; const float* gsign; const float* ssign; const bool* pmask;
    const int* MXU;
};

template <int KP, int TERMS, bool GR, bool FL, bool DN, bool TT, bool XA, bool EFL>
void launch_bw_e(dim3 grid, cudaStream_t stream, const BwArgs& a) {
    static bool attr = false;
    if (!attr) {
        smem_attr(sr_bw_kernel<KP, TERMS, GR, FL, DN, TT, XA, EFL>, BwGeo<KP, TERMS>::WORDS * 4);
        C10_CUDA_CHECK(cudaFuncSetAttribute(sr_bw_kernel<KP, TERMS, GR, FL, DN, TT, XA, EFL>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        attr = true;
    }
    sr_bw_kernel<KP, TERMS, GR, FL, DN, TT, XA, EFL><<<grid, NTB, BwGeo<KP, TERMS>::WORDS * 4, stream>>>(
        a.tab, a.items, a.n_items, a.run_len, a.order, a.LT, a.U, a.AL, a.RH, a.SCE, a.AP, a.BP, a.params, a.crow, a.eflows,
        a.pflows, a.denom, a.B, a.M, a.N, a.NP, a.K, a.nf, a.R, a.Nb, a.cbs, a.bs, a.init, a.prof, a.one, a.nflows, a.nmars,
        a.LZ, a.gsign, a.ssign, a.pmask, a.MXU);
}

template <int KP, int TERMS, bool GR, bool FL, bool DN, bool TT, bool XA>
void launch_bw(bool efl, dim3 grid, cudaStream_t stream, const BwArgs& a) {
    if constexpr (GR) {
        if (!efl) {
            launch_bw_e<KP, TERMS, GR, FL, DN, TT, XA, false>(grid, stream, a);
            return;
        }
    }
    launch_bw_e<KP, TERMS, GR, FL, DN, TT, XA, true>(grid, stream, a);
}

}  // namespace

#ifndef SR_MASS                                    // (the work lists, the forward: the other module's)
// The work lists (`sr_items_kernel`): itf the forward's (runs of qf), itb the backward's (runs of qb)
void sr_items(torch::Tensor rstart, int64_t R, torch::Tensor itf, int64_t qf, torch::Tensor itb, int64_t qb,
              torch::Tensor order, torch::Tensor pos) {
    TORCH_CHECK(qf == QF && qb == QB, "the kernels' item sizes");
    const at::cuda::CUDAGuard guard(rstart.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    sr_items_kernel<<<1, 1024, 0, stream>>>(rstart.data_ptr<int64_t>(), (int)R, reinterpret_cast<int4*>(itf.data_ptr<int>()),
                                            (int)itf.size(0), (int)qf, reinterpret_cast<int4*>(itb.data_ptr<int>()),
                                            (int)itb.size(0), (int)qb, reinterpret_cast<const long*>(order.data_ptr<int64_t>()),
                                            reinterpret_cast<long*>(pos.data_ptr<int64_t>()), (int)order.size(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// The forward: LT, U and its maxima (MX: MXU [F][3][B], by position), then the items' node values (into nmars), log Z
// (LZ [F][B][M], by sample) and the fp16 copies AP [R][F][64][KP], BP [R][F][KP][NP] for the backward
void sr_forward(torch::Tensor tab, torch::Tensor items, torch::Tensor order, torch::Tensor pos, torch::Tensor params,
                torch::Tensor emars, torch::Tensor crow, torch::Tensor nmars, torch::Tensor LZ, torch::Tensor LT,
                torch::Tensor U, torch::Tensor MX, c10::optional<torch::Tensor> AP, c10::optional<torch::Tensor> BP,
                int64_t B, int64_t M, int64_t N, int64_t NP, int64_t K, int64_t nf, int64_t Nb, int64_t cbs, int64_t bs,
                int64_t KP, int64_t TERMS, bool TT, int64_t src_stride, bool direct) {
    TORCH_CHECK(src_stride >= 0, "the source's row stride");
    TORCH_CHECK(!direct || src_stride > 0 || NP == FTN, "the children's values read in place: a source's, or one chunk's");
    TORCH_CHECK(params.scalar_type() == torch::kFloat32 && emars.scalar_type() == torch::kFloat32 &&
                nmars.scalar_type() == torch::kFloat32, "float32 buffers and parameters");
    TORCH_CHECK(M >= 1 && M <= 64 && K >= 1 && K <= 64 && N % 4 == 0 && NP % BTN == 0, "the shared-rows kernels' shapes");
    TORCH_CHECK((KP == 32 && K <= 32) || (KP == 64 && K <= 64), "the rank padding");
    TORCH_CHECK(TERMS == 1 || (TERMS == 3 && K % 4 == 0), "the terms");
    const at::cuda::CUDAGuard guard(nmars.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    int* const MXU = MX.data_ptr<int>();
    const long n_init = nf * 3 * B, nth = std::max<long>(64 * NP, n_init);
    sr_theta_kernel<<<dim3((unsigned)((nth + 255) / 256), (unsigned)nf), 256, 0, stream>>>(
        params.data_ptr<float>(), tab_ptr(tab), LT.data_ptr<float>(), MXU, n_init, (int)M, (int)N, (int)NP, (int)Nb,
        (int)cbs, (int)bs);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (!direct) {                                                       // (DIRECT: the forward reads them in place)
        sr_em_kernel<<<dim3((unsigned)(NP / 32), (unsigned)((B + 31) / 32), (unsigned)(nf * 2)), dim3(32, 8), 0, stream>>>(
            emars.data_ptr<float>(), tab_ptr(tab), crow.data_ptr<int64_t>(),
            reinterpret_cast<const long*>(pos.data_ptr<int64_t>()), U.data_ptr<float>(), MXU, (int)B, (int)N, (int)NP,
            (long)src_stride);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    const dim3 grid((unsigned)(items.size(0) * nf));                     // (a CTA an (item, family), item-major)
    const auto* itp = reinterpret_cast<const int4*>(items.data_ptr<int>());
    auto* ap = AP.has_value() ? reinterpret_cast<__half*>(AP->data_ptr<at::Half>()) : nullptr;
    auto* bp = BP.has_value() ? reinterpret_cast<__half*>(BP->data_ptr<at::Half>()) : nullptr;
    TORCH_CHECK(ap != nullptr && (TERMS == 3 || bp != nullptr), "the forward's copies");
    float* const uptr = U.data_ptr<float>();
#define SR_FW_D(KPV, TV, TTV, DV)                                                                                     \
    {                                                                                                                 \
        static bool attr = false;                                                                                     \
        if (!attr) {                                                                                                  \
            smem_attr(sr_fw_kernel<KPV, TV, TTV, DV>, FwGeo<KPV, TV>::WORDS * 4);                                      \
            attr = true;                                                                                              \
        }                                                                                                             \
        sr_fw_kernel<KPV, TV, TTV, DV><<<grid, NT, FwGeo<KPV, TV>::WORDS * 4, stream>>>(                              \
            tab_ptr(tab), itp, order.data_ptr<int64_t>(), LT.data_ptr<float>(), uptr, MXU, nmars.data_ptr<float>(),  \
            LZ.data_ptr<float>(), ap, bp, (int)B, (int)M, (int)N, (int)NP, (int)K, (int)nf, emars.data_ptr<float>(),  \
            reinterpret_cast<const long*>(crow.data_ptr<int64_t>()), (long)src_stride);                               \
    }
#define SR_FW(KPV, TV, TTV) if (direct) SR_FW_D(KPV, TV, TTV, true) else SR_FW_D(KPV, TV, TTV, false)
#define SR_FW_T(KPV, TV) if (TT) SR_FW(KPV, TV, true) else SR_FW(KPV, TV, false)
    if (TERMS == 3) {
        if (KP == 64) SR_FW_T(64, 3) else SR_FW_T(32, 3)
    } else {
        if (KP == 64) SR_FW_T(64, 1) else SR_FW_T(32, 1)
    }
#undef SR_FW_T
#undef SR_FW
#undef SR_FW_D
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif

// The backward: SCE (and dA zeroed where `init`), the node terms, then the element flows (`eflows`; None: the children's
// flows read by no one -- not made; with the gradients only), the gradients (`grads`: the table's destinations) and the
// statistics (pflows, denom where given). MASS: the gradients always, those through the nodes' masses in; `rstart` [R + 1]
// each row's first position; RH [F][B][RHS + 64]
void sr_backward(torch::Tensor tab, torch::Tensor items, int64_t run_len, torch::Tensor order, torch::Tensor pos,
                 torch::Tensor params, torch::Tensor nflows, torch::Tensor nmars, torch::Tensor crow, torch::Tensor LZ,
                 torch::Tensor LT, torch::Tensor U, torch::Tensor MX, torch::Tensor AL, torch::Tensor RH, torch::Tensor SCE,
                 c10::optional<torch::Tensor> AP, c10::optional<torch::Tensor> BP, c10::optional<torch::Tensor> gsign,
                 c10::optional<torch::Tensor> ssign,
                 c10::optional<torch::Tensor> pmask, c10::optional<torch::Tensor> rows, c10::optional<torch::Tensor> eflows,
                 c10::optional<torch::Tensor> pflows, c10::optional<torch::Tensor> denom, bool grads, bool init,
                 int64_t B, int64_t M, int64_t N, int64_t NP, int64_t K, int64_t nf, int64_t R, int64_t Nb, int64_t cbs,
                 int64_t bs, int64_t KP, int64_t TERMS, bool TT, c10::optional<torch::Tensor> prof, bool XA, bool one,
                 c10::optional<torch::Tensor> rstart) {
    TORCH_CHECK(!one || (NP == BTN && !MASS), "the backward in one launch: a layer of one chunk of children, no masses");
    TORCH_CHECK(!MASS || (grads && rstart.has_value() && RH.numel() >= nf * B * (RHS + 64)), "the masses' gradient: with the others");
    const at::cuda::CUDAGuard guard(nflows.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int* const MXU = MX.data_ptr<int>();
    const float* gs = gsign.has_value() ? gsign->data_ptr<float>() : nullptr;
    const float* ss = ssign.has_value() ? ssign->data_ptr<float>() : nullptr;
    const bool* pm = pmask.has_value() ? pmask->data_ptr<bool>() : nullptr;
    const long* rw = rows.has_value() ? reinterpret_cast<const long*>(rows->data_ptr<int64_t>()) : nullptr;
    float* pf = pflows.has_value() ? pflows->data_ptr<float>() : nullptr;
    float* dn = denom.has_value() ? denom->data_ptr<float>() : nullptr;
    if (!one) {                                                          // (one chunk: the backward makes both itself)
        sr_bw_init_kernel<<<dim3((unsigned)R, (unsigned)nf), 256, 0, stream>>>(tab_ptr(tab), (int)R, (int)M,
                                                                              SCE.data_ptr<int>(), grads && init);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        sr_terms_kernel<<<dim3(2, (unsigned)((B + 31) / 32), (unsigned)nf), dim3(32, 8), 0, stream>>>(
            nflows.data_ptr<float>(), nmars.data_ptr<float>(), LZ.data_ptr<float>(), tab_ptr(tab), rw,
            reinterpret_cast<const long*>(pos.data_ptr<int64_t>()), gs, ss, pm, MXU,
            reinterpret_cast<float4*>(AL.data_ptr<float>()), RH.data_ptr<float>(), grads ? SCE.data_ptr<int>() : nullptr,
            (int)B, (int)M, (int)R, reinterpret_cast<const long*>(order.data_ptr<int64_t>()),
            MASS ? reinterpret_cast<const long*>(rstart->data_ptr<int64_t>()) : nullptr,
            MASS ? RH.data_ptr<float>() + nf * B * RHS : nullptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    const int n_items = (int)items.size(0);
    const dim3 grid((unsigned)(NP / BTN), (unsigned)nf, (unsigned)((n_items + run_len - 1) / run_len));
    const auto* itp = reinterpret_cast<const int4*>(items.data_ptr<int>());
    const auto* ap = AP.has_value() ? reinterpret_cast<const __half*>(AP->data_ptr<at::Half>()) : nullptr;
    const auto* bp = BP.has_value() ? reinterpret_cast<const __half*>(BP->data_ptr<at::Half>()) : nullptr;
    TORCH_CHECK(ap != nullptr && (TERMS == 3 || bp != nullptr), "the forward's copies");
    const bool flows = pf != nullptr, den = flows && dn != nullptr;
    unsigned long long* pr = prof.has_value() ? reinterpret_cast<unsigned long long*>(prof->data_ptr<int64_t>()) : nullptr;
    const bool efl = eflows.has_value();
    TORCH_CHECK(efl || grads, "the children's flows left out: with the gradients only");
    const BwArgs args{tab_ptr(tab), itp, n_items, (int)run_len, reinterpret_cast<const long*>(order.data_ptr<int64_t>()),
                      LT.data_ptr<float>(), U.data_ptr<float>(), reinterpret_cast<const float4*>(AL.data_ptr<float>()),
                      RH.data_ptr<float>(), SCE.data_ptr<int>(), ap, bp, params.data_ptr<float>(),
                      reinterpret_cast<const long*>(crow.data_ptr<int64_t>()), efl ? eflows->data_ptr<float>() : nullptr, pf, dn,
                      (int)B, (int)M, (int)N, (int)NP, (int)K, (int)nf, (int)R, (int)Nb, (int)cbs, (int)bs, init ? 1 : 0, pr,
                      one ? 1 : 0, nflows.data_ptr<float>(), nmars.data_ptr<float>(), LZ.data_ptr<float>(), gs, ss, pm, MXU};
#define SR_BW(KPV, TV, GR, FL, DN, XAV)                                                                               \
    if (TT) SR_BW_TT(KPV, TV, GR, FL, DN, true, XAV) else SR_BW_TT(KPV, TV, GR, FL, DN, false, XAV)
#define SR_BW_TT(KPV, TV, GR, FL, DN, TTV, XAV) launch_bw<KPV, TV, GR, FL, DN, TTV, XAV>(efl, grid, stream, args);
#define SR_BW_F(KPV, TV, GR, XAV)                                                                                     \
    if (den) SR_BW(KPV, TV, GR, true, true, XAV) else if (flows) SR_BW(KPV, TV, GR, true, false, XAV)                 \
    else SR_BW(KPV, TV, GR, false, false, XAV)
#ifdef SR_MASS
#define SR_BW_G(KPV, TV) SR_BW_F(KPV, TV, true, false)
#else
#define SR_BW_G(KPV, TV) \
    if (grads) SR_BW_F(KPV, TV, true, false) else SR_BW_F(KPV, TV, false, false)
#endif
    if (TERMS == 3 && grads && XA) {                                     // (the exact dA)
        if (KP == 64) SR_BW_F(64, 3, true, true) else SR_BW_F(32, 3, true, true)
    } else if (TERMS == 3) {
        if (KP == 64) SR_BW_G(64, 3) else SR_BW_G(32, 3)
    } else {
        if (KP == 64) SR_BW_G(64, 1) else SR_BW_G(32, 1)
    }
#undef SR_BW_G
#undef SR_BW_F
#undef SR_BW_TT
#undef SR_BW
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#ifndef SR_MASS
    m.def("sr_items", &sr_items, "the shared-rows kernels' work lists from the rows' sample ranges");
    m.def("sr_forward", &sr_forward, "the shared-rows forward: node values, log Z, the factors' fp16 copies",
          py::arg("tab"), py::arg("items"), py::arg("order"), py::arg("pos"), py::arg("params"), py::arg("emars"),
          py::arg("crow"), py::arg("nmars"), py::arg("LZ"), py::arg("LT"), py::arg("U"), py::arg("MX"), py::arg("AP"),
          py::arg("BP"), py::arg("B"), py::arg("M"), py::arg("N"), py::arg("NP"), py::arg("K"), py::arg("nf"),
          py::arg("Nb"), py::arg("cbs"), py::arg("bs"), py::arg("KP"), py::arg("TERMS"), py::arg("TT"),
          py::arg("src_stride") = 0, py::arg("direct") = false);
#endif
    m.def("sr_backward", &sr_backward, "the shared-rows backward: element flows, gradients, statistics",
          py::arg("tab"), py::arg("items"), py::arg("run_len"), py::arg("order"), py::arg("pos"), py::arg("params"),
          py::arg("nflows"), py::arg("nmars"), py::arg("crow"), py::arg("LZ"), py::arg("LT"), py::arg("U"), py::arg("MX"),
          py::arg("AL"), py::arg("RH"), py::arg("SCE"), py::arg("AP"), py::arg("BP"), py::arg("gsign"), py::arg("ssign"),
          py::arg("pmask"), py::arg("rows"), py::arg("eflows"), py::arg("pflows"), py::arg("denom"), py::arg("grads"),
          py::arg("init"), py::arg("B"), py::arg("M"), py::arg("N"), py::arg("NP"), py::arg("K"), py::arg("nf"),
          py::arg("R"), py::arg("Nb"), py::arg("cbs"), py::arg("bs"), py::arg("KP"), py::arg("TERMS"), py::arg("TT"),
          py::arg("prof") = py::none(), py::arg("XA") = false, py::arg("one") = false, py::arg("rstart") = py::none());
}

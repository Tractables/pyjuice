// The class weights of `input @ block` steps with one exit column and one step a destination, on compact values
// under evidence pruning (`kernels/score/class_weight_kernels.py`, `_class_weight_kernel`'s class walk), as CUDA kernels: destination
// (position t, column k) of sample b and class x gets, stored to (or log-added into) its row of `dfa_class_flow`,
//     log sum over the columns i at t where x leads to q, i live for the sample, of  exp(O_out[i, 0] + R[q, 0])
// -- the Triton kernel's terms in its order (the class's columns ascending) with its arithmetic
// (`prod._lse_step_one_exp`, `tl.log(acc * tl.exp(m - shift)) + shift`), so the weights are its own bit for bit.
//
// MEASURED (ncu, HMM-4096 x hard_0 B8, a 1.5 ms launch): the Triton kernel is bound by L2-to-SM sectors (77% of the
// L2's peak, 5 of every 32 bytes used): its lanes walk different class lists (a warp's list load touches 32 sectors) and
// gather O_out and R per destination from global memory, ~44 instructions a term. Here:
//   * `cw_prep_kernel` (a warp per (position, sample, class lane)): the lane's class list at t, its entries with i
//     live and a successor, packed (i | q << 16) and interleaved by 32 lanes -- a warp's entry is one 128-byte line;
//   * `cw_stage_kernel` (a CTA per (TN destinations of a node tile, sample)): the destinations' O_out over the columns
//     at t and R over the columns at t + 1 staged in shared memory once, destination-minor (`Os[i][d]`, `Rs[q][d]`: one
//     vector load serves the TN destinations), then the CTA's warps walk their class lanes' entries independently --
//     no barrier after the staging (a CTA-wide barrier between a class's entries is what made a thread-per-class kernel
//     wait for the CTA's longest list).
// Values kept once (the outputs' interval, a block operand's region) are staged by slot, the others by compact lane, as
// `_parent_lane` reads them.
//
// And the masses of sets of token classes, which a decoder's session reads of its input nodes (`kernels/score/set_masses.py`): the last part.

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <math_constants.h>

#include "tri_math.cuh"
#include "../../../../../utils/c/launch_note.cuh"

#define CW_TILE 16         // a node tile's rows (`common.NODE_TILE`)

namespace {

using namespace tri;

struct PrepArgs {
    const int* tlist;                            // [T]: the launch's positions
    WIdx cw_col;                                 // per position: its first target column
    const int* cw_count;                         // per column: its live classes ...
    const int* cw_cls;                           // ... in order [N, C]
    const int* cls_ptr;                          // [n, C + 1]
    const int* cls_col;
    const int* cls_succ;
    const int8_t* live;                          // [B, n + 1, W]
    unsigned* tab;                               // [T, B, lanes / 32, maxl, 32]
    int* cnt;                                    // [T, B, lanes]
    int B, n, W, C, lanes, maxl;
};

__global__ void __launch_bounds__(128) cw_prep_kernel(PrepArgs a) {
    // a warp per (position, sample, class lane): the lane's list 32 entries at a time, the kept ones placed in order by
    // a ballot's prefix count (a thread a lane walked its list one dependent load after another: 43 us a launch)
    const int ti = blockIdx.z, b = blockIdx.y, lid = threadIdx.x & 31;
    const int lane = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (lane >= a.lanes) return;
    const int t = a.tlist[ti];
    const long long tb = (long long)ti * a.B + b;
    const long long nb = a.cw_col[t] + b;
    int k = 0;
    if (lane < a.cw_count[nb]) {
        const int cls = a.cw_cls[nb * a.C + lane];
        const int* p = a.cls_ptr + (long long)t * (a.C + 1);
        const int e0 = p[cls], e1 = p[cls + 1];
        const int8_t* lv = a.live + ((long long)b * (a.n + 1) + t) * a.W;
        unsigned* out = a.tab + (tb * (a.lanes / 32) + lane / 32) * (long long)a.maxl * 32 + (lane & 31);
        for (int e = e0; e < e1; e += 32) {
            const int ee = e + lid;
            int i = 0, q = -1;
            if (ee < e1) { i = a.cls_col[ee]; q = a.cls_succ[ee]; }
            const bool keep = ee < e1 && q >= 0 && lv[i] != 0;          // (no term: -inf in the Triton kernel)
            const unsigned m = __ballot_sync(0xffffffffu, keep);
            if (keep) out[(long long)(k + __popc(m & ((1u << lid) - 1))) * 32] = (unsigned)i | ((unsigned)q << 16);
            k += __popc(m);
        }
    }
    if (lid == 0) a.cnt[tb * a.lanes + lane] = k;
}

struct StageArgs {
    float* cw;                                   // `dfa_class_flow`
    WIdx cw_col, cw_K, cw_off;
    const int* cw_count;
    const unsigned* tab;
    const int* cnt;
    const int* t2i;                              // [n + 1]: a position's index in the launch's list
    const float* element_flows;
    const float* temp_flows;
    const float* node_mars;
    const float* prior_mars;
    const float* temp;
    WIdx width, iv_of, iv_info, iv_table, once_iv;
    WIdx count, start;                           // the liveness lists
    const int* columns;
    const int* crank;                            // [B, n + 1, W]
    WIdx coff;                                   // [intervals, B + 1]
    const int* dests;                            // [D, 2]: position, column
    const int* tiles;                            // [tiles, 16]
    const int* ptr;                              // [D + 1]
    const int* parents;                          // [P, 7]
    WIdx reg_offset, reg_width, reg_first, prior_offset, prior_width, reg_prior;
    long long out_first, out_width, temp_width, tflow_width;
    int B, n, W, C, subs, lanes, maxl, s_kind, out_temp, out_full, s_full, mars, store, wt_max;
};

template <int TN> struct Vec;
template <> struct Vec<1> { using T = float; __device__ static float at(const T& v, int) { return v; } };
template <> struct Vec<2> { using T = float2; __device__ static float at(const T& v, int d) { return d ? v.y : v.x; } };
template <> struct Vec<4> {
    using T = float4;
    __device__ static float at(const T& v, int d) { return d == 0 ? v.x : d == 1 ? v.y : d == 2 ? v.z : v.w; }
};

template <int TN, int NT>
__global__ void __launch_bounds__(NT) cw_stage_kernel(StageArgs a) {
    extern __shared__ __align__(16) float smem[];
    __shared__ int s_k[TN], s_real[TN], s_own[TN];
    __shared__ const float* s_op[TN];
    __shared__ const float* s_rp[TN];
    using V = typename Vec<TN>::T;
    const int tid = threadIdx.x, n = a.n, B = a.B, W = a.W;
    const int tile = blockIdx.x / a.subs, sub = blockIdx.x - tile * a.subs, b = blockIdx.y;
    const int d0 = a.tiles[(long long)tile * CW_TILE];
    const int t = a.dests[(long long)d0 * 2];
    const int f0 = a.ptr[d0];
    const int t2 = a.parents[(long long)f0 * 7 + 5];                   // (one step a destination: the host checks)
    const int Wt1 = (int)a.width[t + 1];
    float* Os = smem;                                                   // [width at t][TN]
    float* Rs = smem + (long long)a.wt_max * TN;                        // [width at t + 1][TN]
    const long long kp = a.iv_of[(long long)t * (n + 1) + t2], kr = a.iv_of[(long long)(t + 1) * (n + 1) + t2];
    const bool once = a.once_iv[kp] != 0;                               // the outputs kept once: by slot
    const long long opos = a.out_full ? -1 : a.iv_info[kp * 3 + 1];
    const long long rpos = a.s_full ? -1 : a.iv_info[kr * 3 + 1];
    const long long RS = a.iv_info[kr * 3];
    const long long row_e = (long long)b * (n + 1) + t2;
    const long long ce = a.count[row_e];                                // the exit boundary's live columns ...
    const int rj0 = a.crank[row_e * W];                                 // ... and the exit column's rank
    const long long base_p = a.coff[kp * (B + 1) + b], base_r = a.coff[kr * (B + 1) + b];
    if (tid < TN) {
        const int d = a.tiles[(long long)tile * CW_TILE + sub * TN + tid];
        s_real[tid] = d >= 0;
        s_k[tid] = d >= 0 ? a.dests[(long long)d * 2 + 1] : 0;
        const long long p = (long long)(d >= 0 ? a.ptr[d] : f0);
        const long long orow = a.parents[p * 7];
        s_op[tid] = a.out_temp ? a.temp_flows + orow * a.tflow_width : a.element_flows + (orow - a.out_first) * a.out_width;
        const long long srow = a.parents[p * 7 + 3], reg = a.parents[p * 7 + 4];
        const float* rp;
        bool own;
        if (a.s_kind == 0) {                                            // a sum node's row: its region, or kept once
            const long long k = srow - a.reg_first[reg];
            const bool shared = a.reg_prior[reg] != 0;
            rp = shared ? a.prior_mars + a.prior_offset[reg] + k * a.prior_width[reg]
                        : a.node_mars + a.reg_offset[reg] + k * a.reg_width[reg];
            own = !shared;
        } else {                                                        // a scratch row
            rp = a.temp + srow * a.temp_width;
            own = srow >= 0;
        }
        if (!a.mars && own) rp += (long long)b * RS;                    // dense inside values: the sample's block
        s_rp[tid] = rp;
        s_own[tid] = own;
    }
    __syncthreads();
    // O_out[i, 0] over the sample's live columns at t (the walk reads no other), by slot or compact lane
    const long long row_t = (long long)b * (n + 1) + t;
    const int ct = (int)a.count[row_t];
    const long long st = a.start[row_t];
    for (int ri = tid; ri < ct; ri += NT) {
        const int i = a.columns[st + ri];
        const long long sl = a.out_full ? (long long)i : (opos < 0 ? (long long)i : a.iv_table[opos + i]);
        long long so = -1;
        if (sl >= 0) so = once ? sl : (rj0 >= 0 ? base_p + (long long)ri * ce + rj0 : -1);   // (ri: i's rank)
#pragma unroll
        for (int d = 0; d < TN; ++d) Os[(long long)i * TN + d] = (s_real[d] && so >= 0) ? s_op[d][so] : -CUDART_INF_F;
    }
    // R[q, 0] over every column at t + 1: the sample's own values by compact lane (-inf where q is dead), values kept
    // once by slot
    const int* rank_t1 = a.crank + (row_t + 1) * W;
    for (int q = tid; q < Wt1; q += NT) {
        const long long sl = a.s_full ? (long long)q : (rpos < 0 ? (long long)q : a.iv_table[rpos + q]);
        const int rq = rank_t1[q];
        const long long lane = (sl >= 0 && rq >= 0 && rj0 >= 0) ? base_r + (long long)rq * ce + rj0 : -1;
#pragma unroll
        for (int d = 0; d < TN; ++d) {
            const long long sr = sl < 0 ? -1 : (a.mars ? (s_own[d] ? lane : sl) : sl);
            Rs[(long long)q * TN + d] = (s_real[d] && sr >= 0) ? s_rp[d][sr] : -CUDART_INF_F;
        }
    }
    __syncthreads();
    // the walk: a thread a class lane at a time, its live entries from the table (a warp's 32 lanes: one line)
    const long long tb = (long long)a.t2i[t] * B + b;
    const long long nb = a.cw_col[t] + b;
    const int nlive = a.cw_count[nb];
    const unsigned* tab = a.tab + tb * (a.lanes / 32) * (long long)a.maxl * 32;
    const int* cnt = a.cnt + tb * a.lanes;
    const long long Kt = a.cw_K[t];
    float* cwrow0 = a.cw + a.cw_off[nb];
    for (int lane = tid; lane < nlive; lane += NT) {
        float mx[TN], acc[TN];
#pragma unroll
        for (int d = 0; d < TN; ++d) { mx[d] = -CUDART_INF_F; acc[d] = 0.0f; }
        const unsigned* tp = tab + (long long)(lane / 32) * a.maxl * 32 + (lane & 31);
        const int m = cnt[lane];
        int k = 0;
        for (; k + 4 <= m; k += 4) {                                    // four entries' loads in flight
            unsigned e[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) e[u] = __ldg(tp + (long long)(k + u) * 32);
            V ov[4], rv[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                ov[u] = reinterpret_cast<const V*>(Os)[e[u] & 0xffffu];
                rv[u] = reinterpret_cast<const V*>(Rs)[e[u] >> 16];
            }
#pragma unroll
            for (int u = 0; u < 4; ++u)
#pragma unroll
                for (int d = 0; d < TN; ++d) lse_one_exp(mx[d], acc[d], Vec<TN>::at(ov[u], d) + Vec<TN>::at(rv[u], d));
        }
        for (; k < m; ++k) {
            const unsigned e = __ldg(tp + (long long)k * 32);
            const V ov = reinterpret_cast<const V*>(Os)[e & 0xffffu], rv = reinterpret_cast<const V*>(Rs)[e >> 16];
#pragma unroll
            for (int d = 0; d < TN; ++d) lse_one_exp(mx[d], acc[d], Vec<TN>::at(ov, d) + Vec<TN>::at(rv, d));
        }
        float* row = cwrow0 + (long long)lane * Kt;
#pragma unroll
        for (int d = 0; d < TN; ++d) {
            if (!s_real[d]) continue;
            const float sh = mx[d] == -CUDART_INF_F ? 0.0f : mx[d];
            const float val = tri_log(__fmul_rn(acc[d], tri_exp(mx[d] - sh))) + sh;
            row[s_k[d]] = a.store ? val : log_add(row[s_k[d]], val);
        }
    }
}

// The dynamic shared memory a kernel may take on the current device: its opt-in limit less the kernel's static shared
// memory, the attribute set once per device and instantiation. Every launch asks this, however little it takes: the
// default limit, 48 KB, counts the static with the dynamic
template <int TN, int NT>
size_t stage_smem_limit() {
    static size_t most[64] = {0};
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    size_t& limit = most[dev % 64];
    if (limit == 0) {
        int optin = 0;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        cudaFuncAttributes fa;
        C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, cw_stage_kernel<TN, NT>));
        C10_CUDA_CHECK(cudaFuncSetAttribute(cw_stage_kernel<TN, NT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            optin - (int)fa.sharedSizeBytes));
        limit = (size_t)optin - fa.sharedSizeBytes;
    }
    return limit;
}

template <int TN, int NT>
void launch_stage(const StageArgs& a, dim3 grid, size_t smem, cudaStream_t stream) {
    TORCH_CHECK(smem <= (stage_smem_limit<TN, NT>()), "cw_class_cuda: the rows do not fit in shared memory");
    pj_note::launch(cw_stage_kernel<TN, NT>, grid, dim3(NT), smem, false, a);
    cw_stage_kernel<TN, NT><<<grid, NT, smem, stream>>>(a);
}

// -------------------------------------------------------------------------------------------------
// The masses of SETS of token classes (`kernels/score/set_masses.py`): log sum of p(v) over the tokens v of a set's classes, under every row of the input nodes' parameters, for all the variables of a
// circuit in two launches:
//   * `sm_tokens_kernel` (a CTA per (CHUNK: up to 512 tokens of one class, eight rows)): a class's probabilities summed, a warp a row -- for the classes alone that can come at the variables whose rows these
//     are, whose other tokens are not read;
//   * `sm_sets_kernel` (a CTA per (some rows, some sets)): the classes' sums, of their chunks, or the probability of the one token they have; then the sets', from shared memory.
// All sums are of probabilities 2^64 times as large, so that what is no normal number adds up too.

constexpr int SM_LAYERS = 16;                    // input layers whose parameters a launch is told itself; of more a table is
constexpr int SM_ROWS = 8;                       // rows of a CTA of TOKENS: a warp's one
constexpr int SM_TILE = 32, SM_TILES = 16;       // a chunk: so many tokens (of one class, -1 past the last), so many times

struct Layers {
    const float* params[SM_LAYERS]; const unsigned long long* more;
    __device__ __forceinline__ const float* operator[](int l) const { return more ? reinterpret_cast<const float*>(__ldg(more + l)) : params[l]; }
};
// chunks {its rows' first among `rows`, how many, its layer << 16 | its tiles, its first tile}; rows: where a row is among its layer's parameters; part [chunks][stride]; first: the first eight of the launch
struct SumTokensArgs { Layers params; const int4* chunks; const int* rows; const int* tokens; float* part; long long V; int stride, first; };
__device__ __forceinline__ float sm_up(float x) { float y; asm("mul.f32 %0, %1, 0f5F800000;" : "=f"(y) : "f"(x)); return y; }                      // (2^64: whatever the compiler's flags)

__global__ void __launch_bounds__(SM_ROWS * 32) sm_tokens_kernel(const SumTokensArgs A) {
    __shared__ int sT[SM_TILES * SM_TILE];
    const int tid = threadIdx.x, lane = tid & 31, r = SM_ROWS * (A.first + blockIdx.y) + (tid >> 5);
    const int4 c = __ldg(A.chunks + blockIdx.x); const int tiles = c.z & 0xffff; const bool on = r < c.y;
    const int row = on ? __ldg(A.rows + c.x + r) : 0;
    for (int i = tid; i < SM_TILE * tiles; i += SM_ROWS * 32) sT[i] = __ldg(A.tokens + (long long)SM_TILE * c.w + i);
    __syncthreads();
    if (!on) return;
    const float* const p = A.params[c.z >> 16] + row * A.V;
    float x[SM_TILES], s = 0.f;
#pragma unroll
    for (int i = 0; i < SM_TILES; i++) { const int v = i < tiles ? sT[SM_TILE * i + lane] : -1; x[i] = v >= 0 ? __ldg(p + v) : 0.f; }
#pragma unroll
    for (int i = 0; i < SM_TILES; i++) s += sm_up(x[i]);
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) A.part[(long long)blockIdx.x * A.stride + r] = s;
}

// groups {layer, its rows' first, how many, -}, a variable's rows each; chunk_first [groups][stored + 1]: a group's chunks by class. A class is one of `stored`, or, from these on, one of `alone` tokens. A
// set's classes [first[k] .. first[k + 1]) of `slots`; blocks: the first of the sets that a CTA makes, [CTAs + 1]. out [rows][sets], natural logs
struct SumSetsArgs {
    Layers params; const int4* groups; const int* rows; const int* chunk_first; const float* part; const int* token; const int* first; const int* slots; const int* blocks; float* out;
    long long V; int stride, stored, alone, at_once, sets, most_chunks, most_sets, pad;
};
__host__ __device__ constexpr long long sm_sets_bytes(long long at_once, long long classes, long long stored, long long chunks, long long sets, long long entries) {
    return 4 * at_once * (classes + chunks) + 4 * (stored + 1) + 4 * (sets + 1) + 2 * entries;
}
// log2 of a positive normal number less 64, to an absolute 2^-22.6 where that is near 0
__device__ __forceinline__ float sm_log2_less64(float x) {
    const int i = __float_as_int(x), e = (i - 0x3f3504f3) >> 23; float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(__int_as_float(i - (e << 23))));
    return y + (float)(e - 64);
}
__global__ void __launch_bounds__(256) sm_sets_kernel(const SumSetsArgs A) {     // CTA (`at_once` rows, group, some sets)
    extern __shared__ __align__(16) float raw[];                         // the classes' sums [classes][at_once], the chunks' [..][at_once]; where a class's chunks begin, and a set's classes; these
    const int tid = threadIdx.x, R = A.at_once, lr = __ffs(R) - 1, r = tid & (R - 1), classes = A.stored + A.alone;
    const int4 g = __ldg(A.groups + blockIdx.y); const int at = R * blockIdx.x + r, k0 = __ldg(A.blocks + blockIdx.z), k1 = __ldg(A.blocks + blockIdx.z + 1); const bool on = at < g.z;
    if (R * (int)blockIdx.x >= g.z) return;
    float* const sV = raw; float* const sP = sV + classes * R; int* const sC = reinterpret_cast<int*>(sP + A.most_chunks * R); int* const sF = sC + A.stored + 1; unsigned short* const sE = reinterpret_cast<unsigned short*>(sF + A.most_sets + 1);
    const int row = on ? __ldg(A.rows + g.y + at) : 0, e0 = __ldg(A.first + k0), e1 = __ldg(A.first + k1);
    for (int i = tid; i <= A.stored; i += 256) sC[i] = __ldg(A.chunk_first + (long long)blockIdx.y * (A.stored + 1) + i);
    for (int i = tid; i <= k1 - k0; i += 256) sF[i] = __ldg(A.first + k0 + i) - e0;
    for (int i = tid; i < e1 - e0; i += 256) sE[i] = (unsigned short)__ldg(A.slots + e0 + i);
    const float* const p = A.params[g.x] + row * A.V;
    for (int i = tid >> lr; i < A.alone; i += 8 * (256 >> lr)) {
        float x[8];
#pragma unroll
        for (int u = 0; u < 8; u++) { const int k = i + u * (256 >> lr); x[u] = on && k < A.alone ? __ldg(p + __ldg(A.token + k)) : 0.f; }
#pragma unroll
        for (int u = 0; u < 8; u++) { const int k = i + u * (256 >> lr); if (k < A.alone) sV[(A.stored + k) * R + r] = sm_up(x[u]); }
    }
    __syncthreads();
    const int c0 = sC[0], chunks = sC[A.stored] - c0;
    for (int i = tid >> lr; i < chunks; i += 8 * (256 >> lr)) {
        float x[8];
#pragma unroll
        for (int u = 0; u < 8; u++) { const int k = i + u * (256 >> lr); x[u] = on && k < chunks ? __ldg(A.part + (long long)(c0 + k) * A.stride + at) : 0.f; }
#pragma unroll
        for (int u = 0; u < 8; u++) { const int k = i + u * (256 >> lr); if (k < chunks) sP[k * R + r] = x[u]; }
    }
    __syncthreads();
    // the sum of so many numbers, eight at a time: x(i) is the i-th
    auto sum = [&](int many, auto x) {
        float s = 0.f;
        for (int i = 0; i < many; i += 8) {
            float y[8];
#pragma unroll
            for (int u = 0; u < 8; u++) y[u] = i + u < many ? x(i + u) : 0.f;
            s += ((y[0] + y[1]) + (y[2] + y[3])) + ((y[4] + y[5]) + (y[6] + y[7]));
        }
        return s;
    };
    for (int c = tid >> lr; c < A.stored; c += 256 >> lr) { const int i0 = sC[c] - c0; sV[c * R + r] = sum(sC[c + 1] - c0 - i0, [&](int i) { return sP[(i0 + i) * R + r]; }); }
    __syncthreads();
    if (!on) return;
    for (int k = tid >> lr; k < k1 - k0; k += 256 >> lr) {
        const int i0 = sF[k]; const float s = sum(sF[k + 1] - i0, [&](int i) { return sV[sE[i0 + i] * R + r]; });
        A.out[(long long)(g.y + at) * A.sets + k0 + k] = s > 0.f && s < CUDART_INF_F ? sm_log2_less64(s) * 0.6931471805599453f : s == 0.f ? -CUDART_INF_F : s;                     // (NaN: NaN)
    }
}

}  // namespace


// The shared memory a CTA of `tn` destinations takes for row widths `wt` (at t) and `wt1` (at t + 1)
int64_t cw_stage_smem(int64_t tn, int64_t wt, int64_t wt1) {
    return tn * (wt + wt1) * 4;
}

// One class-weight launch (`kernels/score/class_weight_kernels.py`, `_class_weight_cuda`): `tiles` (int32, 16 a node tile) in `subs` CTAs
// of `tn` (1, 2 or 4) destinations each, every sample, `threads` a CTA (128 or 256); `tlist` / `t2i` the launch's
// positions; `tab` / `cnt` the entry tables' work space ([T, B, lanes / 32, maxl, 32] / [T, B, lanes] int32; `lanes`
// a multiple of 32, at least any column's live classes, `maxl` at least any class list at the positions); `wt_max` /
// `wt1_max` the widest boundaries at t and t + 1; `s_kind` the block operand's kind (0: a sum node's row, else a
// scratch row), `mars` whether the inside values are compact too, `store` whether the weights are stored
void cw_class_cuda(torch::Tensor cw, torch::Tensor cw_col, torch::Tensor cw_K, torch::Tensor cw_count,
                   torch::Tensor cw_cls, torch::Tensor cw_off, torch::Tensor element_flows, torch::Tensor temp_flows,
                   torch::Tensor node_mars, torch::Tensor prior_mars, torch::Tensor temp, torch::Tensor width,
                   torch::Tensor iv_of, torch::Tensor iv_info, torch::Tensor iv_table, torch::Tensor once_iv,
                   torch::Tensor cls_ptr, torch::Tensor cls_col, torch::Tensor cls_succ, torch::Tensor live,
                   torch::Tensor count, torch::Tensor start, torch::Tensor columns, torch::Tensor crank,
                   torch::Tensor coff, torch::Tensor dests, torch::Tensor tiles, torch::Tensor ptr,
                   torch::Tensor parents, torch::Tensor reg_offset, torch::Tensor reg_width, torch::Tensor reg_first,
                   torch::Tensor prior_offset, torch::Tensor prior_width, torch::Tensor reg_prior,
                   torch::Tensor tlist, torch::Tensor t2i, torch::Tensor tab, torch::Tensor cnt, int64_t out_first,
                   int64_t out_width, int64_t temp_width, int64_t tflow_width, int64_t B, int64_t n, int64_t W,
                   int64_t C, int64_t lanes, int64_t maxl, int64_t wt_max, int64_t wt1_max, int64_t subs, int64_t tn,
                   int64_t threads, int64_t s_kind, bool out_temp, bool out_full, bool s_full, bool mars, bool store) {
    TORCH_CHECK(cw.scalar_type() == torch::kFloat32 && element_flows.scalar_type() == torch::kFloat32 &&
                temp_flows.scalar_type() == torch::kFloat32 && node_mars.scalar_type() == torch::kFloat32 &&
                prior_mars.scalar_type() == torch::kFloat32 && temp.scalar_type() == torch::kFloat32,
                "cw_class_cuda: fp32 values");
    TORCH_CHECK(live.scalar_type() == torch::kInt8, "cw_class_cuda: int8 live flags");
    TORCH_CHECK(tn == 1 || tn == 2 || tn == 4, "cw_class_cuda: 1, 2 or 4 destinations a CTA");
    TORCH_CHECK(threads == 128 || threads == 256, "cw_class_cuda: 128 or 256 threads a CTA");
    TORCH_CHECK(subs * tn <= CW_TILE && lanes % 32 == 0 && W < 65535, "cw_class_cuda: tiles, lanes, columns");
    TORCH_CHECK(tab.numel() >= tlist.numel() * B * lanes * maxl && cnt.numel() >= tlist.numel() * B * lanes,
                "cw_class_cuda: the entry tables' work space");
    const int64_t ntiles = tiles.numel() / CW_TILE;
    if (ntiles == 0 || B == 0 || tlist.numel() == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    PrepArgs p{i32(tlist, "tlist"), widx(cw_col), i32(cw_count, "cw_count"), i32(cw_cls, "cw_cls"),
               i32(cls_ptr, "cls_ptr"), i32(cls_col, "cls_col"), i32(cls_succ, "cls_succ"), live.data_ptr<int8_t>(),
               reinterpret_cast<unsigned*>(tab.data_ptr<int>()), cnt.data_ptr<int>(), (int)B, (int)n, (int)W,
               (int)C, (int)lanes, (int)maxl};
    PJ_NOTE(cw_prep_kernel, dim3((unsigned)((lanes + 3) / 4), (unsigned)B, (unsigned)tlist.numel()), dim3(128), 0, false, p);
    cw_prep_kernel<<<dim3((unsigned)((lanes + 3) / 4), (unsigned)B, (unsigned)tlist.numel()), 128, 0, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    StageArgs a;
    std::memset(&a, 0, sizeof a);                       // (its padding too: a recording looks for addresses in it, `launch_note.cuh`)
    a.cw = cw.data_ptr<float>();
    a.cw_col = widx(cw_col); a.cw_K = widx(cw_K); a.cw_off = widx(cw_off);
    a.cw_count = i32(cw_count, "cw_count");
    a.tab = reinterpret_cast<const unsigned*>(tab.data_ptr<int>()); a.cnt = cnt.data_ptr<int>();
    a.t2i = i32(t2i, "t2i");
    a.element_flows = element_flows.data_ptr<float>(); a.temp_flows = temp_flows.data_ptr<float>();
    a.node_mars = node_mars.data_ptr<float>(); a.prior_mars = prior_mars.data_ptr<float>();
    a.temp = temp.data_ptr<float>();
    a.width = widx(width); a.iv_of = widx(iv_of); a.iv_info = widx(iv_info); a.iv_table = widx(iv_table);
    a.once_iv = widx(once_iv);
    a.count = widx(count); a.start = widx(start); a.columns = i32(columns, "columns");
    a.crank = i32(crank, "crank"); a.coff = widx(coff);
    a.dests = i32(dests, "dests"); a.tiles = i32(tiles, "tiles"); a.ptr = i32(ptr, "ptr");
    a.parents = i32(parents, "parents");
    a.reg_offset = widx(reg_offset); a.reg_width = widx(reg_width); a.reg_first = widx(reg_first);
    a.prior_offset = widx(prior_offset); a.prior_width = widx(prior_width); a.reg_prior = widx(reg_prior);
    a.out_first = out_first; a.out_width = out_width; a.temp_width = temp_width; a.tflow_width = tflow_width;
    a.B = (int)B; a.n = (int)n; a.W = (int)W; a.C = (int)C; a.subs = (int)subs; a.lanes = (int)lanes;
    a.maxl = (int)maxl; a.s_kind = (int)s_kind; a.out_temp = out_temp; a.out_full = out_full; a.s_full = s_full;
    a.mars = mars; a.store = store; a.wt_max = (int)wt_max;
    const size_t smem = (size_t)cw_stage_smem(tn, wt_max, wt1_max);
    const dim3 grid((unsigned)(ntiles * subs), (unsigned)B);
#define CW_LAUNCH(TN_, NT_) launch_stage<TN_, NT_>(a, grid, smem, stream)
    if (threads == 256) {
        if (tn == 4) CW_LAUNCH(4, 256); else if (tn == 2) CW_LAUNCH(2, 256); else CW_LAUNCH(1, 256);
    } else {
        if (tn == 4) CW_LAUNCH(4, 128); else if (tn == 2) CW_LAUNCH(2, 128); else CW_LAUNCH(1, 128);
    }
#undef CW_LAUNCH
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// How many rows a CTA of SETS takes, as it has room for on this device (0: not for one)
int64_t set_masses_rows(int64_t classes, int64_t stored, int64_t most_chunks, int64_t most_sets, int64_t most_entries) {
    static int most[64] = {0};
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    if (!most[dev % 64]) C10_CUDA_CHECK(cudaDeviceGetAttribute(&most[dev % 64], cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    for (int64_t rows = SM_ROWS; rows; rows /= 2) if (sm_sets_bytes(rows, classes, stored, most_chunks, most_sets, most_entries) <= most[dev % 64]) return rows;
    return 0;
}
// TOKENS, for the rows from the `first`-th on (a multiple of eight), `count` of them, of every group of the `chunks` [..][4]: their sums into `part` [chunks][stride]. params: the input layers'; V: a row's
// tokens; the tables int32, on the device
//
// (sm_params: where these are, told the launch, or, of many layers, left in the table that is returned, for as long as that lives)
torch::Tensor sm_params(Layers& to, const std::vector<torch::Tensor>& params) {
    std::vector<const float*> at;
    for (const torch::Tensor& t : params) {
        TORCH_CHECK(t.scalar_type() == torch::kFloat32 && t.is_contiguous(), "set masses: fp32 parameters");
        at.push_back(t.const_data_ptr<float>());
    }
    if (at.size() <= SM_LAYERS) { std::copy(at.begin(), at.end(), to.params); return {}; }
    const torch::Tensor more = torch::empty({(int64_t)at.size()}, params[0].options().dtype(torch::kInt64));
    C10_CUDA_CHECK(cudaMemcpyAsync(more.data_ptr(), at.data(), sizeof(float*) * at.size(), cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream()));                         // (the source, ordinary memory, is read before the call returns)
    to.more = reinterpret_cast<const unsigned long long*>(more.const_data_ptr<int64_t>());
    return more;
}
void set_masses_tokens(const std::vector<torch::Tensor>& params, const torch::Tensor& chunks, const torch::Tensor& rows, const torch::Tensor& tokens, torch::Tensor part, int64_t V, int64_t first, int64_t count) {
    const int64_t C = chunks.numel() / 4;
    if (!C || !count) return;
    TORCH_CHECK(part.size(0) == C && part.is_contiguous() && first % SM_ROWS == 0, "set masses: the chunks' sums");
    SumTokensArgs a;
    std::memset(&a, 0, sizeof a);
    const torch::Tensor more = sm_params(a.params, params);
    a.chunks = reinterpret_cast<const int4*>(i32(chunks, "chunks")); a.rows = i32(rows, "rows"); a.tokens = i32(tokens, "tokens"); a.part = part.data_ptr<float>(); a.V = V; a.stride = (int)part.size(1); a.first = (int)(first / SM_ROWS);
    sm_tokens_kernel<<<dim3((unsigned)C, (unsigned)((count + SM_ROWS - 1) / SM_ROWS)), SM_ROWS * 32, 0, at::cuda::getCurrentCUDAStream()>>>(a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
// SETS, after TOKENS for all of some `groups` (with their `chunk_first`): their rows of `out` [rows][sets], natural logs. most_chunks, most_sets, most_entries: what a CTA has at most
void set_masses_sets(const std::vector<torch::Tensor>& params, const torch::Tensor& rows, const torch::Tensor& groups, const torch::Tensor& chunk_first, const torch::Tensor& token, const torch::Tensor& first,
                              const torch::Tensor& slots, const torch::Tensor& blocks, const torch::Tensor& part, torch::Tensor out, int64_t V, int64_t most_chunks, int64_t most_sets, int64_t most_entries) {
    const int64_t G = groups.numel() / 4, stored = chunk_first.numel() / G - 1, sets = first.numel() - 1, at_once = set_masses_rows(stored + token.numel(), stored, most_chunks, most_sets, most_entries),
                  bytes = sm_sets_bytes(at_once, stored + token.numel(), stored, most_chunks, most_sets, most_entries);
    TORCH_CHECK(at_once > 0, "set masses: a CTA has no room for the classes");
    TORCH_CHECK(out.dim() == 2 && out.size(0) == rows.numel() && out.size(1) == sets && out.is_contiguous(), "set masses: the table");
    if (!sets) return;
    SumSetsArgs a;
    std::memset(&a, 0, sizeof a);
    const torch::Tensor more = sm_params(a.params, params);
    a.groups = reinterpret_cast<const int4*>(i32(groups, "groups")); a.rows = i32(rows, "rows"); a.chunk_first = i32(chunk_first, "chunk_first"); a.part = part.const_data_ptr<float>(); a.token = token.numel() ? i32(token, "token") : nullptr;
    a.first = i32(first, "first"); a.slots = i32(slots, "slots"); a.blocks = i32(blocks, "blocks"); a.out = out.data_ptr<float>(); a.V = V; a.stride = (int)part.size(1);
    a.stored = (int)stored; a.alone = (int)token.numel(); a.at_once = (int)at_once; a.sets = (int)sets; a.most_chunks = (int)most_chunks; a.most_sets = (int)most_sets;
    C10_CUDA_CHECK(cudaFuncSetAttribute(sm_sets_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
    sm_sets_kernel<<<dim3((unsigned)((part.size(1) + at_once - 1) / at_once), (unsigned)G, (unsigned)(blocks.numel() - 1)), 256, (size_t)bytes, at::cuda::getCurrentCUDAStream()>>>(a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("set_note", &pj_note::set_note, "who sees the launches while a launch site is recorded (`pyjuice.utils.launches`)");
    m.def("cw_class_cuda", &cw_class_cuda, "a class-weight launch of input @ block steps on compact values, staged");
    m.def("cw_stage_smem", &cw_stage_smem, "the shared memory of a class-weight CTA");
    m.def("set_masses_tokens", &set_masses_tokens, "the sums of the classes' tokens, some at a time, under some rows of the input nodes' parameters");
    m.def("set_masses_sets", &set_masses_sets, "the masses of sets of token classes under every row, from these");
    m.def("set_masses_rows", &set_masses_rows, "how many rows a CTA of theirs takes at once (0: it has no room for one)");
}

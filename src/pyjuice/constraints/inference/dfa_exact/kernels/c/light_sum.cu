// A sum over few columns in one launch, both directions (`kernels/sum/light.py`):
//     forward:   out[n, c] = log sum_k w[n, k] exp(x[k, c] + s) (- log Z[n]),    the nodes of a block over their children;
//     top-down:  out[m, c] = log sum_n w[n, m] exp(y[n, c] - log Z[n] + s),      the children of a block over their parents,
// `s` the external parameters' log-scale of the term, the row and the column's sample (EXT).
//
// The kernels for many columns (`fused_sum.cu`, `dense_live_mma.cu`, cuBLAS) spend 4 to 16 us on a step whatever its size: a pre-pass, a ring of stages, a merge. Of a small batch
// under a constraint most steps have one live column to a few, and mostly wait: here a CTA takes 8 rows and TN columns through every term, in exact fp32, whatever the size of the
// blocks and the layout of the edges, and what it can read ahead -- its tables, the weights -- it reads while the launch before it runs.
//
// The bits of a value depend on its own terms alone, not on what is launched beside it: a term is in the partial sum of its place modulo 32, the 32 are added in one order. A sum too
// small for the exponentials of its column's shift (terms far below a child the node gives no weight) is made again in logs.

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <math_constants.h>
#include <cstring>
#include "../../../../../utils/c/launch_note.cuh"

#define ROWS 8                   // rows a CTA
#define THREADS 256
#define WARPS 8
#define SHARES 32                // partial sums of a value
#define AHEAD 32                 // weights a thread reads ahead of the launch before being done
#define GROUP 8                  // loads a thread has under way together: one at a time, each would wait for the last
#define TINY 1e-30f              // a sum (its column's largest exponential 1) below this is made again in logs

// Programmatic dependent launch (compute capability 9 on; elsewhere plain, and these do nothing). A launch waits for the one before it, and only then lets the next
// one start: so when it starts, everything before the launch before it is done, and all but that launch's own writing may be read before the wait
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// An index table of either width
struct Idx {
    const void* p;
    int wide, none;
    __device__ __forceinline__ long long operator[](long long i) const {
        return wide ? reinterpret_cast<const long long*>(p)[i] : (long long)reinterpret_cast<const int*>(p)[i];
    }
};

struct Args {
    float* out0;                       // forward: the sum rows' values; top-down: the element rows'
    float* out1;                       // top-down: an aliased sum's rows'
    const float* weights;
    const float* values;               // the terms': forward the element rows, top-down the sum rows
    // The row blocks (of RB rows: forward nodes, top-down children): the first row of each, its region (top-down: -1, element rows), the region whose columns it has, whether its
    // values are added to those there (top-down); the ones launched
    Idx rows, rreg, colreg, adds, sel;
    Idx reg_offset, reg_width, reg_first, reg_slots;
    Idx perm, reg_perm, reg_live;      // prune: the lane order
    long long elem_first, elem_width;
    // The terms of row block nb. Forward: E edges, k's child cids[nb E + k] (below `elem_first`: a dummy), its weights to the block's nodes from pids[nb E + k] on -- or (`run`)
    // the child t0 + k, its weights from pids[nb] + k BS on. Top-down: the BS nodes of every parent entry p in par_ptr[nb] .. par_ptr[nb + 1], from node par_nid[p] on, in region
    // par_reg[p], their weights to the block's child m from pids[p] + m BS on
    Idx cids, pids, par_ptr, par_nid, par_reg;
    long long t0;
    // EXT, the log-scales: cell c of sample s at c sstride + s. Forward: cells[nb E + k] an edge's for the block's first node, ck[nb] further on for every node gate (NG nodes).
    // Top-down: from cells[p] on, ck[p] for every node gate of the parent's, one for every gcbs[p] children, the block's first in place lc[p]
    const float* scales;
    long long sstride;
    const float* lz;                   // log Z by node row, lzstride per sample
    long long lzstride;
    Idx cells, ck, lc, gcbs;
    Idx coff, reg_ivk;                 // lanes: compact rows, every lane's sample by a binary search
    int Bq, steps, B, E, BS, RB, NG;
    int lanes, prune, indexed, run, none;
};

// the larger, or the one that is no number: a circuit that computes one is not to look like an impossible string
__device__ __forceinline__ float most_of(float a, float b) { return a != a || a > b ? a : b; }

__device__ __forceinline__ float log_add(float a, float b) {
    if (a != a || b != b) return a + b;
    const float hi = fmaxf(a, b), lo = fminf(a, b);
    return lo == -CUDART_INF_F ? hi : hi + log1pf(__expf(lo - hi));
}

template <bool TD, bool EXT, int TN>
__global__ void __launch_bounds__(THREADS) light_sum_kernel(Args a) {
    extern __shared__ long long smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, BS = a.BS, by = 31 - __clz(BS);   // (BS: a power of two)

    // the row block, its rows' place, its columns, its terms: every thread for itself
    const int tiles = (a.RB + ROWS - 1) / ROWS, r0 = blockIdx.x % tiles * ROWS;
    const long long i = blockIdx.x / tiles, nb = a.indexed ? a.sel[i] : i;
    const long long row = a.rows[nb], rr = a.rreg[nb], reg = a.colreg[nb];
    const long long p0 = TD ? a.par_ptr[nb] : a.run ? a.pids[nb] : 0;
    const int np = TD ? (int)(a.par_ptr[nb + 1] - p0) : 0, K = TD ? np * BS : a.E;
    const bool elem = TD && rr < 0;
    const long long ow = elem ? a.elem_width : a.reg_width[rr];
    float* const out = elem ? a.out0 + (row - a.elem_first) * ow : (TD ? a.out1 : a.out0) + a.reg_offset[rr] + (row - a.reg_first[rr]) * ow;
    const long long ncols = (long long)a.B * a.reg_slots[reg], num_live = a.prune ? a.reg_live[reg] : ncols;
    const long long col0 = (long long)blockIdx.y * TN;
    if (col0 >= ncols) return;

    const int entries = TD ? np : a.run ? 0 : K;                     // top-down a parent entry, forward an edge: what the tables have of each
    long long* C = smem;                                             // [TN] the columns (-1: none, or a dead one)
    long long* V = C + TN;                                           // [entries] where its values start (forward -1: a dummy child)
    long long* W = V + entries;                                      // [entries] its first weight
    long long* D = W + entries;                                      // top-down: [entries] its rows' width, and (EXT) its first node
    long long* N = D + (TD ? entries : 0);
    long long* G = N + (TD && EXT ? entries : 0);                    // EXT: [entries, or K] its first cell, top-down also the cells from a node gate to the next
    float* X = reinterpret_cast<float*>(G + (EXT ? TD ? 2 * entries : K : 0));   // [K][TN] the terms, then their exponentials
    float* M = X + K * TN;                                           // [WARPS][TN] maxima
    float* P = M + WARPS * TN;                                       // [WARPS][ROWS][TN] sums
    int* Sa = reinterpret_cast<int*>(P + WARPS * ROWS * TN);         // EXT: [TN] samples

    if (tid < TN) {                                                  // the columns and their samples
        const long long k = col0 + tid;
        const long long col = k < num_live ? (a.prune ? a.perm[a.reg_perm[reg] + k] : k) : -1;
        C[tid] = col;
        if (EXT) {
            int s = 0;
            if (col >= 0 && (a.sstride != 0 || a.lzstride != 0)) {
                if (a.lanes) {                                       // the last sample whose lanes start at or before it
                    const long long at = a.reg_ivk[reg] * (a.Bq + 1);
                    int lo = 0, hi = a.Bq;
                    for (int st = 0; st < a.steps; ++st) {
                        const int mid = (lo + hi + 1) / 2;
                        const bool go = a.coff[at + mid] <= col;
                        lo = go ? mid : lo;
                        hi = go ? hi : mid - 1;
                    }
                    s = lo;
                } else {
                    s = (int)(col / a.reg_slots[reg]);
                }
            }
            Sa[tid] = s;
        }
    }
    for (int e = tid; e < entries; e += THREADS) {
        if (TD) {
            const long long p = p0 + e, nid = a.par_nid[p], r = a.par_reg[p], width = a.reg_width[r];
            V[e] = a.reg_offset[r] + (nid - a.reg_first[r]) * width;
            W[e] = a.pids[p] + (long long)r0 * BS;
            D[e] = width;
            if (EXT) {
                N[e] = nid;
                G[e] = a.cells[p] + (a.lc[p] + r0) / a.gcbs[p];
                G[entries + e] = a.ck[p];
            }
        } else {
            const long long cid = a.cids[nb * a.E + e];
            V[e] = cid < a.elem_first ? -1 : (cid - a.elem_first) * a.elem_width;
            W[e] = a.pids[nb * a.E + e] + r0;
        }
    }
    if (EXT && !TD) {
        const long long gate = r0 / a.NG * a.ck[nb];
        for (int e = tid; e < K; e += THREADS) G[e] = a.cells[nb * a.E + e] + gate;
    }
    __syncthreads();

    const int r = tid % ROWS, sh = tid / ROWS;                       // the thread's row and partial sum
    const bool mine = r0 + r < a.RB;
    auto weight_of = [&](int k, int q) {                             // where term k's weight to row r0 + q is
        if (TD) return W[k >> by] + (long long)q * BS + (k & (BS - 1));
        return (a.run ? p0 + (long long)k * BS + r0 : W[k]) + q;
    };
    auto weight = [&](int k) { return a.weights[mine && k < K ? weight_of(k, r) : 0]; };   // (a load whatever the thread has: no branch around it)
    float ahead[AHEAD];
    #pragma unroll
    for (int j = 0; j < AHEAD; ++j) ahead[j] = weight(sh + j * SHARES);
    auto log_z = [&](int c, long long node) { return (long long)Sa[c] * a.lzstride + node; };
    auto term = [&](int k, int c) {                                  // x: read once the launch before is done
        const long long col = C[c];
        bool in = k < K && col >= 0;
        long long at = 0, cell = 0, z = 0;
        if (in) {
            if (TD) {
                const int e = k >> by, n = k & (BS - 1);
                at = V[e] + n * D[e];
                if (EXT) {
                    cell = G[e] + n / a.NG * G[entries + e];
                    z = log_z(c, N[e] + n);
                }
            } else {
                at = a.run ? (a.t0 + k - a.elem_first) * a.elem_width : V[k];
                in = at >= 0;
                if (EXT) cell = G[k];
            }
        }
        float x = a.values[in ? at + col : 0];
        if (EXT) {
            x += a.scales[in ? (a.sstride == 0 ? cell : cell * a.sstride + Sa[c]) : 0];
            if (TD) x -= a.lz[in ? z : 0];
        }
        return in ? x : -CUDART_INF_F;
    };

    pdl_wait();
    pdl_trigger();
    const int c0 = tid % TN;                                         // the thread's column of terms
    float top = -CUDART_INF_F;
    for (int j0 = tid; j0 < K * TN; j0 += GROUP * THREADS) {
        float x[GROUP];
        #pragma unroll
        for (int g = 0; g < GROUP; ++g) x[g] = term((j0 + g * THREADS) / TN, c0);
        #pragma unroll
        for (int g = 0; g < GROUP; ++g) {
            if (j0 + g * THREADS < K * TN) X[j0 + g * THREADS] = x[g];
            top = most_of(top, x[g]);
        }
    }
    for (int o = TN; o < 32; o <<= 1) top = most_of(top, __shfl_xor_sync(0xffffffffu, top, o));
    if (lane < TN) M[warp * TN + lane] = top;
    __syncthreads();
    auto shift = [&](int c) {
        float m = M[c];
        for (int q = 1; q < WARPS; ++q) m = most_of(m, M[q * TN + c]);
        return m;
    };
    const float m0 = shift(c0);
    for (int j = tid; j < K * TN; j += THREADS) X[j] = m0 == -CUDART_INF_F ? 0.f : expf(X[j] - m0);
    __syncthreads();

    float acc[TN];                                                   // the thread's partial sum of every column
    #pragma unroll
    for (int c = 0; c < TN; ++c) acc[c] = 0.f;
    auto add_up = [&](float w, int k) {
        const float* const e = X + k * TN;
        #pragma unroll
        for (int c = 0; c < TN; ++c) acc[c] = fmaf(w, e[c], acc[c]);
    };
    #pragma unroll
    for (int j = 0; j < AHEAD; ++j) {
        if (sh + j * SHARES >= K) break;
        add_up(ahead[j], sh + j * SHARES);
    }
    for (int k0 = sh + AHEAD * SHARES; k0 < K; k0 += GROUP * SHARES) {
        float w[GROUP];
        #pragma unroll
        for (int g = 0; g < GROUP; ++g) w[g] = weight(k0 + g * SHARES);
        #pragma unroll
        for (int g = 0; g < GROUP; ++g)
            if (k0 + g * SHARES < K) add_up(w[g], k0 + g * SHARES);
    }
    for (int o = ROWS; o < 32; o <<= 1)
        #pragma unroll
        for (int c = 0; c < TN; ++c) acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], o);
    if (lane < ROWS)
        #pragma unroll
        for (int c = 0; c < TN; ++c) P[(warp * ROWS + lane) * TN + c] = acc[c];
    __syncthreads();

    const bool add = TD && a.adds[nb] != 0;
    for (int j = tid; j < ROWS * TN; j += THREADS) {
        const int q = j / TN, c = j % TN;
        const long long k = col0 + c;
        if (k >= ncols || r0 + q >= a.RB) continue;
        const long long col = C[c] >= 0 ? C[c] : a.prune ? a.perm[a.reg_perm[reg] + k] : k;
        float v = -CUDART_INF_F;
        const float m = shift(c);
        if (m != -CUDART_INF_F) {
            float s = 0.f;
            for (int g = 0; g < WARPS; ++g) s += P[(g * ROWS + q) * TN + c];
            if (!(s <= TINY)) {                                      // (or no number)
                v = logf(s) + m;
            } else {                                                 // in logs, from the terms as they are
                auto one = [&](int n) { return logf(a.weights[weight_of(n, q)]) + term(n, c); };
                float big = -CUDART_INF_F, u = 0.f;
                for (int n = 0; n < K; ++n) big = fmaxf(big, one(n));
                if (big > -CUDART_INF_F) {
                    for (int n = 0; n < K; ++n) u += expf(one(n) - big);
                    v = logf(u) + big;
                }
            }
            if (EXT && !TD) v -= a.lz[log_z(c, row + r0 + q)];
        }
        float* const at = out + (r0 + q) * ow + col;
        if (add) {
            if (v != -CUDART_INF_F) *at = log_add(*at, v);
        } else {
            *at = v;
        }
    }
}

// a CTA's shared memory over at most `terms` terms, of `entries` parent entries at most (top-down)
static size_t smem_bytes(int64_t terms, int64_t entries, int64_t tn, bool td, bool ext, bool run) {
    const size_t e = td ? entries : run ? 0 : terms;
    return 8 * (tn + e * (td ? 3 : 2) + (ext ? td ? 3 * e : terms : 0)) + 4 * (terms * tn + WARPS * tn + WARPS * ROWS * tn + tn);
}

static Idx idx_of(const torch::Tensor& t) {
    TORCH_CHECK(t.scalar_type() == torch::kInt64 || t.scalar_type() == torch::kInt32, "index tables: int32 or int64");
    return Idx{t.data_ptr(), t.scalar_type() == torch::kInt64 ? 1 : 0, 0};
}

static int device_property(cudaDeviceAttr which) {
    int dev = 0, v = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&v, which, dev));
    return v;
}

template <bool TD, bool EXT, int TN>
static void launch(const Args& a, dim3 grid, size_t bytes, cudaStream_t stream) {
    void (*const kernel)(Args) = light_sum_kernel<TD, EXT, TN>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, device_property(cudaDevAttrMaxSharedMemoryPerBlockOptin)));
    static const bool pdl = device_property(cudaDevAttrComputeCapabilityMajor) >= 9;
    cudaLaunchConfig_t lc = {};
    lc.gridDim = grid; lc.blockDim = dim3(THREADS); lc.dynamicSmemBytes = bytes; lc.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at; lc.numAttrs = pdl ? 1 : 0;
    PJ_NOTE(kernel, grid, dim3(THREADS), bytes, pdl, a);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kernel, a));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// One launch: the tables as `kernels/sum/light.py` passes them. Its grid has so many programs on its first axis for every row block launched, and nothing else of it goes by their number
void light_sum(int64_t num_blocks, bool td, torch::Tensor out0, torch::Tensor out1, torch::Tensor weights, torch::Tensor values, torch::Tensor rows, torch::Tensor rreg,
               torch::Tensor colreg, torch::Tensor adds, torch::Tensor sel, torch::Tensor reg_offset, torch::Tensor reg_width, torch::Tensor reg_first, torch::Tensor reg_slots,
               torch::Tensor perm, torch::Tensor reg_perm, torch::Tensor reg_live, int64_t elem_first, int64_t elem_width, torch::Tensor cids, torch::Tensor pids, torch::Tensor par_ptr,
               torch::Tensor par_nid, torch::Tensor par_reg, int64_t t0, torch::Tensor scales, int64_t sstride, torch::Tensor lz, int64_t lzstride, torch::Tensor cells, torch::Tensor ck,
               torch::Tensor lc, torch::Tensor gcbs, torch::Tensor coff, torch::Tensor reg_ivk, int64_t Bq, int64_t steps, int64_t B, int64_t E, int64_t BS, int64_t RB, int64_t NG,
               int64_t terms, int64_t entries, int64_t max_cols, int64_t tn, bool ext, bool lanes, bool prune, bool indexed, bool run) {
    for (const torch::Tensor* t : {&out0, &out1, &weights, &values, &scales, &lz})
        TORCH_CHECK(t->is_cuda() && t->scalar_type() == torch::kFloat32, "light sum: fp32 values on the device");
    TORCH_CHECK(tn == 4 || tn == 16, "light sum: tiles of 4 or 16 columns");
    TORCH_CHECK(BS >= 1 && (BS & (BS - 1)) == 0 && RB >= 1 && NG >= 1 && terms >= 1, "light sum: sizes");
    Args a;
    std::memset(&a, 0, sizeof a);                       // (its padding too: a recording looks for addresses in it, `launch_note.cuh`)
    a.out0 = out0.data_ptr<float>(); a.out1 = out1.data_ptr<float>();
    a.weights = weights.data_ptr<float>(); a.values = values.data_ptr<float>();
    a.rows = idx_of(rows); a.rreg = idx_of(rreg); a.colreg = idx_of(colreg); a.adds = idx_of(adds); a.sel = idx_of(sel);
    a.reg_offset = idx_of(reg_offset); a.reg_width = idx_of(reg_width); a.reg_first = idx_of(reg_first); a.reg_slots = idx_of(reg_slots);
    a.perm = idx_of(perm); a.reg_perm = idx_of(reg_perm); a.reg_live = idx_of(reg_live);
    a.elem_first = elem_first; a.elem_width = elem_width;
    a.cids = idx_of(cids); a.pids = idx_of(pids); a.par_ptr = idx_of(par_ptr); a.par_nid = idx_of(par_nid); a.par_reg = idx_of(par_reg); a.t0 = t0;
    a.scales = scales.data_ptr<float>(); a.sstride = sstride;
    a.lz = lz.data_ptr<float>(); a.lzstride = lzstride;
    a.cells = idx_of(cells); a.ck = idx_of(ck); a.lc = idx_of(lc); a.gcbs = idx_of(gcbs);
    a.coff = idx_of(coff); a.reg_ivk = idx_of(reg_ivk);
    a.Bq = (int)Bq; a.steps = (int)steps; a.B = (int)B; a.E = (int)E; a.BS = (int)BS; a.RB = (int)RB; a.NG = (int)NG;
    a.lanes = lanes; a.prune = prune; a.indexed = indexed; a.run = run;
    const dim3 grid((unsigned)(num_blocks * ((RB + ROWS - 1) / ROWS)), (unsigned)((max_cols + tn - 1) / tn));
    if (grid.x == 0 || grid.y == 0) return;
    const size_t bytes = smem_bytes(terms, entries, tn, td, ext, run);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
#define DISPATCH(T, X) if (td == T && ext == X) return tn == 4 ? launch<T, X, 4>(a, grid, bytes, stream) : launch<T, X, 16>(a, grid, bytes, stream);
    DISPATCH(false, false) DISPATCH(false, true) DISPATCH(true, false) DISPATCH(true, true)
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("light_sum", &light_sum, "a sum over few columns, forward or top-down");
    m.def("smem", [](int64_t terms, int64_t entries, int64_t tn, bool td, bool ext, bool run) { return (int64_t)smem_bytes(terms, entries, tn, td, ext, run); }, "bytes of shared memory a CTA");
    m.def("smem_most", []() { return (int64_t)device_property(cudaDevAttrMaxSharedMemoryPerBlockOptin); }, "bytes a CTA may take on this device");
    m.def("set_note", &pj_note::set_note);
}

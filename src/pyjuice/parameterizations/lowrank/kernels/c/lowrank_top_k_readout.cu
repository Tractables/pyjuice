// pyjuice: the conditional's read-out of `LowRank(top_k)` soft-evidence leaves (`top_k_query_kernels.conditional`) from
// the kernels' forward state (`top_k_leaf_fused`) -- the Triton kernel's sums (`_tk_conditional_kernel`, which states
// them) split over the nodes:
//
//   tk_readout_part_kernel  a CTA a (target, sample, NODES of its nodes), a thread a candidate: its share of the
//                           candidate's probability over those nodes (a missing token a sum read: from the slots'
//                           posterior counts; else from the node flows, the tilt at the candidate's slot made here from
//                           the leaf's tensors A [Bx, M, re], Bt [Bx, re, S] -- `tk_tau_kernel`'s products in its order,
//                           the same bits: no tilt pass, no tau [targets, Bx, S, M] written and read again)
//   tk_readout_fin_kernel   a CTA a (target, sample): the shares summed in the nodes' order, normalized over the
//                           candidates, added at their tokens (`dense`: a token twice among them, its probabilities add)
//                           or stored at the candidates' places
//
// A launch takes a run of targets whose tensors share their strides, their addresses arguments (up to MAXG a launch:
// nothing uploaded, no synchronization). Every sum in a fixed order (no atomics but the dense output's adds).
// MEASURED (the Codpula head at 2 samples, 32 targets, RTX PRO 6000, warm L2): the Triton kernel 44 us + its tilt pass
// 16 (64 programs), these kernels 28 + 2 -- the flows' path's tilt dots ~15 of it (a thread a candidate, its slot's
// column in registers: ~16 warps an SM; tensor cores would take ~1/2 the kernel, ~1% of a conditional), each CTA's
// first loads dependent four deep (~3); against the Triton kernel 9e-8 (5.8e-7 of a probability); a conditional
// b 1 / 2 / 4 1.12 -> 1.02, 1.18 -> 1.11, 1.75 -> 1.68 ms.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

namespace {

constexpr float LOG2E = 1.4426950408889634f;
constexpr int NODES = 64;                  // nodes a CTA
constexpr int TR = 64;                     // ranks at most
constexpr int CMAX = 256;                  // candidates at most (a thread each)
constexpr int MAXG = 64;                   // targets a launch
constexpr int CSMAX = 72;                  // the counts' row stride at most (the sums' kernels' SA)
constexpr int SUB = 16;                    // nodes a table row's registers hold (read SUB ahead)

__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float4 lds4(const float* p) { return *reinterpret_cast<const float4*>(p); }

struct RoArgs {
    const float* A[MAXG]; const float* Bt[MAXG];             // a target's leaf's tensors (the tilt's)
    int t[MAXG], r[MAXG], cnt[MAXG];                         // its node vector, output row, whether its counts serve
    long sab, sam, sar, sbb, sbr, sbs;                       // their strides (the run's)
    const float* nf;                                         // the backward's log-space node flows [nodes, B]
    const float* lz; const float* lb;                        // [T, B, M] log2 Z_i, log2 of the bulk's tilted sum
    const float* tauK;                                       // [T, Bx, M] the tilt at the rest slot
    const float* tab;                                        // [ntab, nrows, M] log2 theta of a category's row
    const int* crow;                                         // [V] a category's row of the tables
    const int* ids; const float* lp;                         // [Bx or B, nvars, C] the candidates, their evidence
    const int* emap;                                         // [B] the row of tensors a sample reads (null: its own)
    const float* counts;                                     // [rows, M, CS] the slots' posterior, then the flow
    const int* wrow;                                         // [T, B] a masked sample's row of the counts (else -1)
    const int* nv_tab; const int* nv_lvid; const int* nv_row0;   // a node vector's table, variable, first node
    float* part;                                             // [targets B nsplit, C] the CTAs' shares
    float* out; long s_ob, s_or;                             // [B, rows, num_cats or C]
    int B, Bx, M, C, K, S, nrows, nvars, ev_mapped, x_mapped, CS, re, nsplit, dense;
};

__device__ __forceinline__ float4 ldg4(const float* p) { return __ldg(reinterpret_cast<const float4*>(p)); }
__device__ __forceinline__ float f4(const float4& v, int u) { return u == 0 ? v.x : u == 1 ? v.y : u == 2 ? v.z : v.w; }

// a CTA a (target g, sample b, nodes m0 .. m0 + NODES): blockIdx.x g B + b, blockIdx.y the split. What it reads is
// staged first, every thread at once -- the counts' rows or A's rows (contiguous runs, 16 B a load) into shared memory,
// each thread's candidate's table row SUB nodes ahead in registers --, the sums then from shared memory and registers
// (MEASURED, the Codpula head at 2 samples: the loads a node at a time, behind a branch -- a sum's latency a node --,
// 48 us; staged, ~1/4 of that)
__global__ void __launch_bounds__(CMAX) tk_readout_part_kernel(const RoArgs a) {
    __shared__ __align__(16) float sm[NODES * CSMAX];        // the counts' rows [NODES][CS], or A's [NODES][TR]
    __shared__ float s1[NODES], s2[NODES];                   // lb, tau(K) (the counts'), or log2 F - log2 Z
    const int gb = blockIdx.x, split = blockIdx.y, g = gb / a.B, b = gb % a.B, c = threadIdx.x;
    const int t = a.t[g], m0 = split * NODES;
    const int xr = a.x_mapped ? a.emap[b] : b;
    const int er = a.ev_mapped ? xr : b;
    const int wr = a.cnt[g] ? a.wrow[(long)t * a.B + b] : -1;
    const bool cm = c < a.C, rest = cm && c >= a.K;          // (rest: the rest slot's candidates)
    const long ev = ((long)er * a.nvars + a.nv_lvid[t]) * a.C;
    float lp2 = 0.f;
    const float* trow = a.tab;
    if (cm) {
        lp2 = a.lp[ev + c] * LOG2E;
        trow = a.tab + ((long)a.nv_tab[t] * a.nrows + a.crow[a.ids[ev + c]]) * a.M + m0;   // candidate c's table row
    }
    const long tmb = ((long)t * a.B + b) * a.M + m0;
    const bool row = wr >= 0 ? rest : cm;                    // (whether the thread reads its candidate's table row)
    float4 tq[SUB / 4];
#pragma unroll
    for (int u = 0; u < SUB / 4; ++u) tq[u] = row ? ldg4(trow + 4 * u) : make_float4(0.f, 0.f, 0.f, 0.f);
    float acc = 0.f;
    if (wr >= 0) {
        // a missing token a sum read: a slot of its own, sum_i post[i, c] f_i; the rest slot's candidates, sum_i
        // post[i, K] f_i 2^(tab + lp2 + tau_i(K) - lb_i)
        const float* cb = a.counts + ((long)wr * a.M + m0) * a.CS;
        for (int q = threadIdx.x; q < NODES * a.CS / 4; q += blockDim.x)
            reinterpret_cast<float4*>(sm)[q] = ldg4(cb + 4 * q);
        const float* tk = a.tauK + ((long)t * a.Bx + xr) * a.M + m0;
        for (int k = threadIdx.x; k < NODES; k += blockDim.x) { s1[k] = __ldg(a.lb + tmb + k); s2[k] = __ldg(tk + k); }
        __syncthreads();
        if (cm && c < a.K) {
#pragma unroll 16
            for (int k = 0; k < NODES; ++k) acc = fmaf(sm[k * a.CS + c], sm[k * a.CS + a.K + 1], acc);
        } else if (rest) {
#pragma unroll 1
            for (int s = 0; s < NODES / SUB; ++s) {
                float4 tn[SUB / 4];
#pragma unroll
                for (int u = 0; u < SUB / 4; ++u)
                    tn[u] = s + 1 < NODES / SUB ? ldg4(trow + SUB * (s + 1) + 4 * u) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int kk = 0; kk < SUB; ++kk) {
                    const int k = SUB * s + kk;
                    const float lbm = s1[k];
                    const float w = lbm > -INFINITY ? sm[k * a.CS + a.K] * sm[k * a.CS + a.K + 1] : 0.f;
                    const float x = (f4(tq[kk / 4], kk % 4) + lp2) + (s2[k] - lbm);
                    if (w > 0.f) acc = fmaf(ex2(x), w, acc);
                }
#pragma unroll
                for (int u = 0; u < SUB / 4; ++u) tq[u] = tn[u];
            }
        }
    } else {
        // elsewhere: sum_i 2^(tab + lp2 + tau_i(min(c, K)) + log2 F_i - lz_i), the tilt made here
        const float* A = a.A[g] + (long)xr * a.sab + (long)m0 * a.sam;
        if (a.sar == 1 && a.re == TR && a.sam % 4 == 0 && reinterpret_cast<uintptr_t>(A) % 16 == 0) {
            for (int q = threadIdx.x; q < NODES * TR / 4; q += blockDim.x)
                reinterpret_cast<float4*>(sm)[q] = ldg4(A + (long)(q / (TR / 4)) * a.sam + 4 * (q % (TR / 4)));
        } else {
            for (int q = threadIdx.x; q < NODES * TR; q += blockDim.x) {
                const int k = q / TR, r = q % TR;
                sm[q] = r < a.re ? __ldg(A + (long)k * a.sam + (long)r * a.sar) : 0.f;
            }
        }
        const float* nf = a.nf + ((long)a.nv_row0[t] + m0) * a.B + b;
        for (int k = threadIdx.x; k < NODES; k += blockDim.x)
            s1[k] = __ldg(nf + (long)k * a.B) * LOG2E - __ldg(a.lz + tmb + k);
        // candidate c's slot's column of log2 e Bt (`tk_tau_kernel`'s Bs row), zero past the ranks
        float bv[TR];
        const float* Bt = a.Bt[g] + (long)xr * a.sbb + (long)min(c, a.S - 1) * a.sbs;
#pragma unroll
        for (int r = 0; r < TR; ++r) bv[r] = cm && r < a.re ? LOG2E * __ldg(Bt + (long)r * a.sbr) : 0.f;
        __syncthreads();
        if (cm) {
#pragma unroll 1
            for (int s = 0; s < NODES / SUB; ++s) {
                float4 tn[SUB / 4];
#pragma unroll
                for (int u = 0; u < SUB / 4; ++u)
                    tn[u] = s + 1 < NODES / SUB ? ldg4(trow + SUB * (s + 1) + 4 * u) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int kk = 0; kk < SUB; ++kk) {
                    const int k = SUB * s + kk;
                    // tau: `tk_tau_kernel`'s sums -- a lane h of a pair the rank quads 2j + h in four chains, joined
                    // (x0 + x1) + (x2 + x3), the pair's halves added
                    float v[2];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float x0 = 0.f, x1 = 0.f, x2 = 0.f, x3 = 0.f;
#pragma unroll
                        for (int j = 0; j < TR / 8; ++j) {
                            const int q4 = 4 * (2 * j + h);
                            const float4 av = lds4(&sm[k * TR + q4]);
                            x0 = fmaf(av.x, bv[q4], x0); x1 = fmaf(av.y, bv[q4 + 1], x1);
                            x2 = fmaf(av.z, bv[q4 + 2], x2); x3 = fmaf(av.w, bv[q4 + 3], x3);
                        }
                        v[h] = (x0 + x1) + (x2 + x3);
                    }
                    acc += ex2(((f4(tq[kk / 4], kk % 4) + lp2) + (v[0] + v[1])) + s1[k]);
                }
#pragma unroll
                for (int u = 0; u < SUB / 4; ++u) tq[u] = tn[u];
            }
        }
    }
    if (cm) a.part[((long)gb * a.nsplit + split) * a.C + c] = acc;
}

// a CTA a (target g, sample b): the shares summed, normalized, written
__global__ void __launch_bounds__(CMAX) tk_readout_fin_kernel(const RoArgs a) {
    __shared__ float red[CMAX / 32];
    const int gb = blockIdx.x, g = gb / a.B, b = gb % a.B, c = threadIdx.x;
    const bool cm = c < a.C;
    float acc = 0.f;
    if (cm)
        for (int s = 0; s < a.nsplit; ++s) acc += a.part[((long)gb * a.nsplit + s) * a.C + c];
    float v = acc;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((c & 31) == 0) red[c >> 5] = v;
    __syncthreads();
    float tot = 0.f;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) tot += red[w];
    if (!cm) return;
    const float p = acc / fmaxf(tot, 1e-30f);
    const int t = a.t[g];
    const int xr = a.x_mapped ? a.emap[b] : b;
    const int er = a.ev_mapped ? xr : b;
    float* o = a.out + (long)b * a.s_ob + (long)a.r[g] * a.s_or;
    if (a.dense) atomicAdd(o + a.ids[((long)er * a.nvars + a.nv_lvid[t]) * a.C + c], p);
    else o[c] = p;
}

void check(const torch::Tensor& x, at::ScalarType dt, const char* name) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == dt, "top_k read-out: ", name,
                " must be a contiguous CUDA tensor of ", dt);
}

}  // namespace

// The read-out `[B, rows, num_cats]` (`dense`, the candidates' probabilities at their tokens) or `[B, rows, C]`, zeros
// but at the targets' rows -- the targets `(t, r, cnt)` (node vector, output row, whether the leaf's counts serve it:
// the sums wrote them) and their leaves' tilt tensors `A`, `Bt` -- from the forward state's tensors; None where these
// kernels cannot take them (the caller's Triton kernel then: another dtype, more than CMAX candidates, ranks past TR, a
// tilt made outside (tau), nodes not a multiple of NODES).
std::optional<torch::Tensor> top_k_readout(torch::Tensor nf, torch::Tensor lz, torch::Tensor lb, torch::Tensor tauK,
                                           torch::Tensor tab, torch::Tensor crow, torch::Tensor ids, torch::Tensor lp,
                                           torch::Tensor emap, torch::Tensor counts, torch::Tensor wrow,
                                           torch::Tensor nv_tab, torch::Tensor nv_lvid, torch::Tensor nv_row0,
                                           std::vector<int64_t> tg_t, std::vector<int64_t> tg_r,
                                           std::vector<int64_t> tg_cnt, std::vector<torch::Tensor> A,
                                           std::vector<torch::Tensor> Bt, int64_t K, int64_t S, int64_t num_rows,
                                           int64_t num_cats, bool dense) {
    const int G = (int)tg_t.size();
    TORCH_CHECK((int)tg_r.size() == G && (int)tg_cnt.size() == G && (int)A.size() == G && (int)Bt.size() == G,
                "top_k read-out: a target's every entry");
    const int64_t B = nf.size(1), M = lz.size(2), C = ids.size(2), Bx = tauK.size(1);
    if (G == 0 || C > CMAX || M % NODES != 0 || S > TR + 1 || K + 1 != S) return std::nullopt;
    const int64_t re = A[0].dim() == 3 ? A[0].size(2) : -1;
    if (re < 0 || re > TR) return std::nullopt;
    for (int g = 0; g < G; ++g) {
        const auto& x = A[g]; const auto& y = Bt[g];
        if (!(x.is_cuda() && y.is_cuda() && x.scalar_type() == at::kFloat && y.scalar_type() == at::kFloat &&
              x.dim() == 3 && y.dim() == 3 && x.size(0) == Bx && x.size(1) == M && x.size(2) == re &&
              y.size(0) == Bx && y.size(1) == re && y.size(2) == S))
            return std::nullopt;
    }
    const at::cuda::CUDAGuard guard(nf.device());
    check(nf, at::kFloat, "node flows"); check(lz, at::kFloat, "lz"); check(lb, at::kFloat, "lb");
    check(tauK, at::kFloat, "tauK"); check(tab, at::kFloat, "tab"); check(crow, at::kInt, "crow");
    check(ids, at::kInt, "ids"); check(lp, at::kFloat, "lp"); check(wrow, at::kInt, "wrow");
    check(nv_tab, at::kInt, "nv_tab"); check(nv_lvid, at::kInt, "nv_lvid"); check(nv_row0, at::kInt, "nv_row0");
    const bool have_cnt = counts.numel() > 0;
    if (have_cnt) {
        check(counts, at::kFloat, "counts");
        TORCH_CHECK(counts.dim() == 3 && counts.size(1) == M, "top_k read-out: counts [rows, M, CS]");
        if (counts.size(2) > CSMAX || counts.size(2) % 4 != 0 || reinterpret_cast<uintptr_t>(counts.data_ptr()) % 16 != 0)
            return std::nullopt;                             // (the staging's 16-B loads of the counts' rows)
    }
    if (reinterpret_cast<uintptr_t>(tab.data_ptr()) % 16 != 0) return std::nullopt;   // (the table rows' 16-B loads)
    const bool x_mapped = emap.numel() > 0;
    if (x_mapped) check(emap, at::kInt, "emap");
    TORCH_CHECK(lp.sizes() == ids.sizes() && tab.dim() == 3 && tab.size(2) == M && wrow.size(-1) == B &&
                (ids.size(0) == B || ids.size(0) == Bx), "top_k read-out: the state's shapes");
    const int nsplit = (int)(M / NODES);
    auto out = torch::zeros({B, num_rows, dense ? num_cats : C}, nf.options());
    auto part = torch::empty({(long)G * B * nsplit, C}, nf.options());
    RoArgs a{};
    a.nf = nf.data_ptr<float>(); a.lz = lz.data_ptr<float>(); a.lb = lb.data_ptr<float>();
    a.tauK = tauK.data_ptr<float>(); a.tab = tab.data_ptr<float>(); a.crow = crow.data_ptr<int>();
    a.ids = ids.data_ptr<int>(); a.lp = lp.data_ptr<float>(); a.emap = x_mapped ? emap.data_ptr<int>() : nullptr;
    a.counts = have_cnt ? counts.data_ptr<float>() : nullptr; a.wrow = wrow.data_ptr<int>();
    a.nv_tab = nv_tab.data_ptr<int>(); a.nv_lvid = nv_lvid.data_ptr<int>(); a.nv_row0 = nv_row0.data_ptr<int>();
    a.out = out.data_ptr<float>(); a.s_ob = out.stride(0); a.s_or = out.stride(1);
    a.B = (int)B; a.Bx = (int)Bx; a.M = (int)M; a.C = (int)C; a.K = (int)K; a.S = (int)S; a.nrows = (int)tab.size(1);
    a.nvars = (int)ids.size(1); a.ev_mapped = ids.size(0) != B; a.x_mapped = x_mapped;
    a.CS = have_cnt ? (int)counts.size(2) : 72; a.re = (int)re; a.nsplit = nsplit; a.dense = dense;
    const unsigned threads = (unsigned)((C + 31) / 32 * 32);
    auto stream = at::cuda::getCurrentCUDAStream();
    int k = 0;
    while (k < G) {                                          // (runs of targets whose tensors share their strides)
        int j = k + 1;
        while (j < G && j - k < MAXG && A[j].strides() == A[k].strides() && Bt[j].strides() == Bt[k].strides()) ++j;
        a.sab = A[k].stride(0); a.sam = A[k].stride(1); a.sar = A[k].stride(2);
        a.sbb = Bt[k].stride(0); a.sbr = Bt[k].stride(1); a.sbs = Bt[k].stride(2);
        for (int u = k; u < j; ++u) {
            TORCH_CHECK(tg_t[u] >= 0 && tg_t[u] < nv_tab.numel() && tg_r[u] >= 0 && tg_r[u] < num_rows,
                        "top_k read-out: a target's node vector and row");
            a.A[u - k] = A[u].data_ptr<float>(); a.Bt[u - k] = Bt[u].data_ptr<float>();
            a.t[u - k] = (int)tg_t[u]; a.r[u - k] = (int)tg_r[u]; a.cnt[u - k] = have_cnt && tg_cnt[u] != 0;
        }
        a.part = part.data_ptr<float>() + (long)k * B * nsplit * C;
        tk_readout_part_kernel<<<dim3((unsigned)((j - k) * B), (unsigned)nsplit), threads, 0, stream>>>(a);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        tk_readout_fin_kernel<<<(unsigned)((j - k) * B), threads, 0, stream>>>(a);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        k = j;
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("top_k_readout", &top_k_readout,
          "the conditional's read-out of LowRank(top_k) leaves from the forward state (None: not served)");
}

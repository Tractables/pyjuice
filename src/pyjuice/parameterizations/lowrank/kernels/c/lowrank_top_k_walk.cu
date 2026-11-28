// pyjuice: `juice.queries.sample`'s walk of a run of `LowRank(top_k)` levels (`lowrank/top_k_queries.py`, `walk`).
//
// A level: a sum layer of ONE node vector (M nodes over N children, the children elements of the product layer
// below) whose parameters read the token of the leaf beside it, and that product layer. ONE CTA a sample walks the
// levels top-down; at a level, the sample's node i (its frontier row's) draws
//
//     (s, j)  in proportion to  P(s | i) theta_b(j | i, s) [exp(c_j)]       theta_b(j | i, s) = W_ij E_sj / Z_is
//
// W_ij = theta[i, j] exp(A_i . B_j), E_sj = exp(G_sj), Z_is = sum_j W_ij E_sj; P(s | i) the leaf's probabilities of
// the sum's slots (its first K candidates one by one, the rest summed; an observed token's slot fixed); [exp(c_j)] the
// children's values where conditioning (a product's: its children's node_mars summed), U_is = sum_j W_ij E_sj
// exp(c_j) -- the slot's weight w_s U_is / Z_is --; then the leaf's candidate within the slot (the slot's own, else
// one of the rest by P(c | i); an observed token itself), into the leaf's record. The frontier row is cleared and the
// drawn product's children written into their rows, for the levels below (the same CTA: a barrier).
//
// A warp owns slots (lanes over the children: a slot's sums by shuffles alone); every draw a Gumbel-max over the
// counter-based uniforms of (seed, sample, level, draw, index). fp32 throughout.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>
#include <map>
#include <mutex>
#include <tuple>

namespace {

constexpr int NT = 512;                     // threads a CTA (a sample)
constexpr int NWARP = NT / 32;
constexpr int NI = 24;                      // the levels' integer table's row (see top_k_queries.walk)
constexpr float NEG = -INFINITY;

struct Level {
    long row, nid0, M, N, r, re, Kl, lvid, K;
    long sA0, sA1, sA2, sB0, sB1, sB2, sG0, sG1, sG2, sU0, sU1, sU2, sD0, sD1, sD2;
    const float* A; const float* Bm; const float* G; const float* U; const float* D; const float* lth;
    const float* lpar; const long* spid; const long* eid; const long* cn; const long* cr; const long* place;
    int* cand;
};

__device__ __forceinline__ uint64_t mix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// a Gumbel(0, 1) draw keyed by (seed, key, idx)
__device__ __forceinline__ float gumbel(uint64_t seed, uint64_t key, uint64_t idx) {
    const uint64_t z = mix64(seed ^ mix64(key * 0x100000001B3ull ^ mix64(idx)));
    const float u = ((float)(z >> 40) + 0.5f) * (1.0f / 16777216.0f);
    return -__logf(-__logf(u));
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// (value, index) with the larger value (the smaller index on a tie)
__device__ __forceinline__ void warp_argmax(float& v, int& k) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int k2 = __shfl_xor_sync(0xffffffffu, k, o);
        if (v2 > v || (v2 == v && k2 < k)) { v = v2; k = k2; }
    }
}

__device__ float block_max(float v, float* red) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    v = lane < NWARP ? red[lane] : NEG;
    return warp_max(v);
}

__device__ float block_sum(float v, float* red) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    v = lane < NWARP ? red[lane] : 0.f;
    return warp_sum(v);
}

__device__ int block_argmax(float v, int k, float* red, int* redk) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    warp_argmax(v, k);
    __syncthreads();
    if (lane == 0) { red[w] = v; redk[w] = k; }
    __syncthreads();
    v = lane < NWARP ? red[lane] : NEG;
    k = lane < NWARP ? redk[lane] : 0x7fffffff;
    warp_argmax(v, k);
    return k;
}

__device__ __forceinline__ float safe(float m) { return m == NEG ? 0.f : m; }

template <int CPT, int GPL = CPT * NT / 32>         // children a thread (N <= CPT * NT); a lane, a slot's
__global__ void __launch_bounds__(NT) tk_walk_kernel(
        const long* __restrict__ lvi, const long* __restrict__ lvp, int L, long* node_samples,
        const float* __restrict__ node_mars, int B, const long* __restrict__ ids, const float* __restrict__ lp,
        int ev_mapped, int nvars, int C, const long* __restrict__ emap, const int* __restrict__ seed_ptr,
        int cond, int has_place, int E_P, int maxN, int maxC) {
    extern __shared__ float sm[];
    float* w_s = sm;                                 // [maxN] exp(base - max)
    float* wv_s = w_s + maxN;                        // [maxN] w exp(c - max)
    float* lq_s = wv_s + maxN;                       // [maxC] log P(c | i)
    float* sc_s = lq_s + maxC;                       // [maxC + 1] the slots' log-weights, then their scores
    float* ab_s = sc_s + maxC + 1;                   // [128] A_i, then U_i
    float* red = ab_s + 256;                         // [NWARP]
    int* redk = reinterpret_cast<int*>(red + NWARP); // [NWARP]
    __shared__ Level lv;
    __shared__ long s_nid;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const long b = blockIdx.x;
    const long xr = emap != nullptr ? emap[b] : b;
    const long er = ev_mapped ? xr : b;
    const uint64_t seed = (uint64_t)(uint32_t)seed_ptr[0];

    for (int l = 0; l < L; ++l) {
        if (tid == 0) {
            const long* qi = lvi + (long)l * NI;
            const long* qp = lvp + (long)l * NI;
            lv.row = qi[0]; lv.nid0 = qi[1]; lv.M = qi[2]; lv.N = qi[3]; lv.r = qi[4]; lv.re = qi[5]; lv.Kl = qi[6];
            lv.lvid = qi[7]; lv.K = qi[8];
            lv.sA0 = qi[9]; lv.sA1 = qi[10]; lv.sA2 = qi[11]; lv.sB0 = qi[12]; lv.sB1 = qi[13]; lv.sB2 = qi[14];
            lv.sG0 = qi[15]; lv.sG1 = qi[16]; lv.sG2 = qi[17]; lv.sU0 = qi[18]; lv.sU1 = qi[19]; lv.sU2 = qi[20];
            lv.sD0 = qi[21]; lv.sD1 = qi[22]; lv.sD2 = qi[23];
            lv.A = reinterpret_cast<const float*>(qp[0]); lv.Bm = reinterpret_cast<const float*>(qp[1]);
            lv.G = reinterpret_cast<const float*>(qp[2]); lv.U = reinterpret_cast<const float*>(qp[3]);
            lv.D = reinterpret_cast<const float*>(qp[4]); lv.lth = reinterpret_cast<const float*>(qp[5]);
            lv.lpar = reinterpret_cast<const float*>(qp[6]); lv.spid = reinterpret_cast<const long*>(qp[7]);
            lv.eid = reinterpret_cast<const long*>(qp[8]); lv.cn = reinterpret_cast<const long*>(qp[9]);
            lv.cr = reinterpret_cast<const long*>(qp[10]); lv.place = reinterpret_cast<const long*>(qp[11]);
            lv.cand = reinterpret_cast<int*>(qp[12]);
            s_nid = node_samples[lv.row * B + b];
        }
        __syncthreads();
        const long nid = s_nid;
        const bool live = nid >= lv.nid0 && nid < lv.nid0 + lv.M;
        const long i = live ? nid - lv.nid0 : 0;
        const int N = (int)lv.N, K = (int)lv.K, Kl = (int)lv.Kl, re = (int)lv.re, r = (int)lv.r;
        const uint64_t key = ((uint64_t)b * (uint64_t)L + (uint64_t)l) * 4u;
        int jstar = 0, cstar = 0;
        if (live) {
            // ---- the leaf's candidates: log P(c | i), then the slots' log-weights
            if (tid < re) ab_s[128 + tid] = lv.U[xr * lv.sU0 + i * lv.sU1 + tid * lv.sU2];
            __syncthreads();
            const long ev = (er * nvars + lv.lvid) * (long)C;
            const long sp = lv.spid[i];
            float lg = NEG;
            for (int c = tid; c < maxC; c += NT) lq_s[c] = NEG;
            if (tid < C) {
                const long tok = ids[ev + tid];
                const float th = lv.lpar[sp + tok];
                const int slc = tid < Kl ? tid : Kl;
                const float* dp = lv.D + xr * lv.sD0 + slc * lv.sD2;
                float t8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                int k = 0;
                for (; k + 7 < re; k += 8) {                           // (eight loads in flight)
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) t8[u] = fmaf(ab_s[128 + k + u], dp[(k + u) * lv.sD1], t8[u]);
                }
                for (; k < re; ++k) t8[0] = fmaf(ab_s[128 + k], dp[k * lv.sD1], t8[0]);
                const float tau = ((t8[0] + t8[1]) + (t8[2] + t8[3])) + ((t8[4] + t8[5]) + (t8[6] + t8[7]));
                lg = th > 0.f ? __logf(th) + lp[ev + tid] + tau : NEG;
            }
            const float mz = block_max(lg, red);
            const float zs = block_sum(lg == NEG ? 0.f : __expf(lg - safe(mz)), red);
            const float lz = zs > 0.f ? __logf(zs) + safe(mz) : 0.f;
            const float lq = lg == NEG ? NEG : lg - lz;
            if (tid < C) lq_s[tid] = lq;
            const bool rest = tid < C && tid >= K;
            const float mr = block_max(rest ? lq : NEG, red);
            const float rs = block_sum(rest && lq != NEG ? __expf(lq - safe(mr)) : 0.f, red);
            const float lrest = rs > 0.f ? __logf(rs) + safe(mr) : NEG;
            long pl = -2;
            if (has_place) pl = lv.place[b];
            for (int s = tid; s <= K; s += NT) {
                float v = s < K ? (s < C ? lq_s[s] : NEG) : lrest;
                if (pl != -2) v = (s == (pl < 0 ? 0 : (pl > K ? K : pl))) ? 0.f : NEG;
                sc_s[s] = v;
            }

            // ---- the children: base_j = log theta[i, j] + A_i . B_j (and c_j, conditioning)
            if (tid < r) ab_s[tid] = lv.A[xr * lv.sA0 + i * lv.sA1 + tid * lv.sA2];
            __syncthreads();
            float base[CPT], cj[CPT];
            bool okj[CPT];
            #pragma unroll
            for (int q = 0; q < CPT; ++q) {
                const int j = tid + q * NT;
                okj[q] = j < N && lv.eid[j] >= 0;
                base[q] = okj[q] ? lv.lth[i * N + j] : NEG;
                cj[q] = 0.f;
            }
            const float* bp = lv.Bm + xr * lv.sB0;
            {
                // (every child of the thread, eight ranks at a time: 8 CPT loads in flight)
                float acc[CPT][8];
                #pragma unroll
                for (int q = 0; q < CPT; ++q) {
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) acc[q][u] = 0.f;
                }
                int k = 0;
                for (; k + 7 < r; k += 8) {
                    #pragma unroll
                    for (int q = 0; q < CPT; ++q) {
                        const int j = okj[q] ? tid + q * NT : 0;
                        const float* bj = bp + (long)j * lv.sB2;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) acc[q][u] = fmaf(ab_s[k + u], bj[(k + u) * lv.sB1], acc[q][u]);
                    }
                }
                for (; k < r; ++k) {
                    #pragma unroll
                    for (int q = 0; q < CPT; ++q) {
                        const int j = okj[q] ? tid + q * NT : 0;
                        acc[q][0] = fmaf(ab_s[k], bp[(long)j * lv.sB2 + k * lv.sB1], acc[q][0]);
                    }
                }
                #pragma unroll
                for (int q = 0; q < CPT; ++q)
                    if (okj[q]) base[q] += ((acc[q][0] + acc[q][1]) + (acc[q][2] + acc[q][3])) +
                                           ((acc[q][4] + acc[q][5]) + (acc[q][6] + acc[q][7]));
            }
            #pragma unroll
            for (int q = 0; q < CPT; ++q) {
                const int j = tid + q * NT;
                if (!okj[q]) continue;
                if (cond) {
                    float v = 0.f;
                    for (int e = 0; e < E_P; ++e) {
                        const long cnode = lv.cn[(long)j * E_P + e];
                        if (cnode > 0) v += node_mars[cnode * B + b];
                    }
                    cj[q] = v;
                }
            }
            if (cond) {
                // each slot's log U / Z: w = exp(base - max), wv = w exp(c - max) in shared memory, a warp a slot
                float mb = NEG, mc = NEG;
                #pragma unroll
                for (int q = 0; q < CPT; ++q) {
                    mb = fmaxf(mb, base[q]);
                    if (okj[q]) mc = fmaxf(mc, cj[q]);
                }
                mb = safe(block_max(mb, red));
                mc = safe(block_max(mc, red));
                #pragma unroll
                for (int q = 0; q < CPT; ++q) {
                    const int j = tid + q * NT;
                    if (j < maxN) {
                        const float w = okj[q] ? __expf(base[q] - mb) : 0.f;
                        w_s[j] = w;
                        wv_s[j] = okj[q] ? w * __expf(cj[q] - mc) : 0.f;
                    }
                }
                __syncthreads();
                const float* gp = lv.G + xr * lv.sG0;
                for (int s = warp; s <= K; s += NWARP) {
                    const float* gs = gp + s * lv.sG1;
                    float gv[GPL];                                     // (the row's loads all in flight at once)
                    #pragma unroll
                    for (int q = 0; q < GPL; ++q) {
                        const int j = lane + 32 * q;
                        gv[q] = j < N ? gs[(long)j * lv.sG2] : NEG;
                    }
                    float mg = NEG;
                    #pragma unroll
                    for (int q = 0; q < GPL; ++q) {
                        const int j = lane + 32 * q;
                        if (j < N && w_s[j] > 0.f) mg = fmaxf(mg, gv[q]);
                    }
                    mg = safe(warp_max(mg));
                    float z = 0.f, u = 0.f;
                    #pragma unroll
                    for (int q = 0; q < GPL; ++q) {
                        const int j = lane + 32 * q;
                        const float w = j < N ? w_s[j] : 0.f;
                        if (w > 0.f) {
                            const float e = __expf(gv[q] - mg);
                            z = fmaf(e, w, z);
                            u = fmaf(e, wv_s[j], u);
                        }
                    }
                    z = warp_sum(z);
                    u = warp_sum(u);
                    if (lane == 0) sc_s[s] = (z > 0.f && u > 0.f && sc_s[s] != NEG) ? sc_s[s] + __logf(u) - __logf(z) : NEG;
                }
                __syncthreads();
            }

            // ---- the slot, then the child given it, then the leaf's candidate within the slot
            float bv = NEG;
            int bk = 0x7fffffff;
            for (int s = tid; s <= K; s += NT) {
                const float v = sc_s[s] == NEG ? NEG : sc_s[s] + gumbel(seed, key, (uint64_t)s);
                if (v > bv || (v == bv && s < bk)) { bv = v; bk = s; }
            }
            int sstar = block_argmax(bv, bk, red, redk);
            if (sstar < 0 || sstar > K) sstar = 0;                           // (no slot with mass: none on a path)
            const float* gsel = lv.G + xr * lv.sG0 + (long)sstar * lv.sG1;
            bv = NEG; bk = 0x7fffffff;
            #pragma unroll
            for (int q = 0; q < CPT; ++q) {
                const int j = tid + q * NT;
                if (!okj[q]) continue;
                float z = base[q] + gsel[j * lv.sG2] + (cond ? cj[q] : 0.f);
                if (z != NEG) z += gumbel(seed, key + 1, (uint64_t)j);
                if (z > bv || (z == bv && j < bk)) { bv = z; bk = j; }
            }
            jstar = block_argmax(bv, bk, red, redk);
            if (jstar < 0 || jstar >= N) jstar = 0;
            if (pl != -2) {
                cstar = pl < 0 ? 0 : (int)pl;
            } else if (sstar < K) {
                cstar = sstar;
            } else {
                bv = NEG; bk = 0x7fffffff;
                for (int c = K + tid; c < C; c += NT) {
                    const float v = lq_s[c] == NEG ? NEG : lq_s[c] + gumbel(seed, key + 2, (uint64_t)c);
                    if (v > bv || (v == bv && c < bk)) { bv = v; bk = c; }
                }
                cstar = block_argmax(bv, bk, red, redk);
                if (cstar == 0x7fffffff) cstar = K;
            }
            if (tid == 0) lv.cand[b] = cstar;
        }
        // ---- the level's row cleared, the drawn product's children into their rows
        __syncthreads();
        if (tid == 0) node_samples[lv.row * B + b] = -1;
        __syncthreads();
        if (live && tid < E_P) {
            const long cnode = lv.cn[(long)jstar * E_P + tid], crow = lv.cr[(long)jstar * E_P + tid];
            if (cnode > 0 && crow >= 0) node_samples[crow * B + b] = cnode;
        }
        __syncthreads();
    }
}

#include "lowrank_top_k_walk_cluster.cuh"

// ---- the leaves' draws (`top_k_queries.sample_leaves`)

// the node vectors a sum read: a thread a (vector, sample), the candidate its sum's draw took (`cand` [T, B] int32,
// -1 none: the token left) into the sample's token; `tab` [Tr, 3] int64 a vector's (row of `cand`, variable, its
// evidence's variable); the evidence's row a sample's own or `erows`'
__global__ void tk_leaf_tokens_kernel(long* samples, const int* __restrict__ cand, const long* __restrict__ tab,
                                      int Tr, int B, const long* __restrict__ ids, int nvars, int C,
                                      const long* __restrict__ erows) {
    const long b = (long)blockIdx.x * blockDim.x + threadIdx.x, k = blockIdx.y;
    if (b >= B || k >= Tr) return;
    const long t = tab[3 * k], v = tab[3 * k + 1], lvid = tab[3 * k + 2];
    const int c = cand[t * B + b];
    if (c < 0) return;
    const long er = erows != nullptr ? erows[b] : b;
    samples[v * B + b] = ids[(er * nvars + lvid) * C + c];
}

// a node vector no sum reads: a CTA a sample whose node of it is selected (its flow, the largest of the vector's, past
// 0.5; the first on a tie) -- its candidate drawn as the node's P(c | i) (log theta[i, tok] + lp + U_i . D[:, min(c,
// Kl)], Gumbel-max), an observed token (`place` >= 0, conditioning) itself; its token into `samples` [vars, B]
__global__ void __launch_bounds__(NT) tk_leaf_draw_kernel(
        long* samples, long v, const float* __restrict__ nf, long row0, int M, int B, const float* __restrict__ lpar,
        const long* __restrict__ lspid, const long* __restrict__ ids, const float* __restrict__ lp, int ev_mapped,
        int nvars, long lvid, int C, const float* __restrict__ U, long su0, long su1, long su2,
        const float* __restrict__ D, long sd0, long sd1, long sd2, int re, int Kl, const long* __restrict__ emap,
        const long* __restrict__ place, uint32_t seed32) {
    __shared__ float red[NWARP];
    __shared__ int redk[NWARP];
    __shared__ float us[128];
    const int tid = threadIdx.x;
    const long b = blockIdx.x;
    float fv = NEG;
    int fk = 0x7fffffff;
    for (int m = tid; m < M; m += NT) {
        const float f = nf[(row0 + m) * B + b];
        if (f > fv || (f == fv && m < fk)) { fv = f; fk = m; }
    }
    const float fmax = block_max(fv, red);
    const int i = block_argmax(fv, fk, red, redk);
    if (!(fmax > 0.5f)) return;
    const long xr = emap != nullptr ? emap[b] : b, er = ev_mapped ? xr : b;
    if (tid < re) us[tid] = U[xr * su0 + (long)i * su1 + tid * su2];
    __syncthreads();
    const long ev = (er * nvars + lvid) * (long)C;
    float lg = NEG;
    if (tid < C) {
        const long tok = ids[ev + tid];
        const float th = lpar[lspid[i] + tok];
        const int slc = tid < Kl ? tid : Kl;
        float tau = 0.f;
        for (int k = 0; k < re; ++k) tau = fmaf(us[k], D[xr * sd0 + k * sd1 + slc * sd2], tau);
        if (th > 0.f) lg = __logf(th) + lp[ev + tid] + tau;
    }
    // (its own noise: keyed by the sample and the variable, past the walk's keys -- (b L + l) 4 + 0..2 -- at 3)
    const uint64_t seed = (uint64_t)seed32;
    const float g = lg == NEG ? NEG : lg + gumbel(seed, ((uint64_t)b * (uint64_t)(nvars + 1) + (uint64_t)v) * 4u + 3u,
                                                  (uint64_t)tid);
    int c = block_argmax(g, tid < C ? tid : 0x7fffffff, red, redk);
    if (c < 0 || c >= C) c = 0;
    if (tid == 0) {
        if (place != nullptr && place[b] >= 0) c = (int)place[b];
        samples[v * B + b] = ids[ev + c];
    }
}

}  // namespace

// The walk of `L` levels (`top_k_queries.walk`'s tables `lvi`, `lvp` [L, 24] int64: the levels' integers and
// addresses) for every sample of `node_samples` [rows, B] (int64, the frontier: read and written); `node_mars`
// [nodes, B] float32 (conditioning; else empty); the evidence `ids` (int64) and `lp` (float32) [rows of evidence,
// nvars, C] -- of the external tensors' rows where `ev_mapped`, through `emap` [B] (int64; empty: a sample its own
// row) --; `seed` [1] int32; `E_P` the product layers' widest fan-in, `maxN` / `maxC` the widest level's children and
// the candidates (with the slots: K + 1 <= maxC + 1).
void top_k_walk(torch::Tensor lvi, torch::Tensor lvp, int64_t L, torch::Tensor node_samples, torch::Tensor node_mars,
                torch::Tensor ids, torch::Tensor lp, torch::Tensor emap, int64_t ev_mapped, torch::Tensor seed,
                bool cond, bool has_place, int64_t E_P, int64_t maxN, int64_t maxC) {
    const c10::cuda::CUDAGuard guard(node_samples.device());
    TORCH_CHECK(lvi.is_cuda() && lvi.scalar_type() == at::kLong && lvi.size(1) == NI && lvp.sizes() == lvi.sizes(),
                "top_k walk: the levels' tables [L, 24] int64");
    TORCH_CHECK(node_samples.scalar_type() == at::kLong && node_samples.is_contiguous(), "top_k walk: node_samples");
    TORCH_CHECK(ids.scalar_type() == at::kLong && ids.is_contiguous() && lp.scalar_type() == at::kFloat &&
                lp.is_contiguous() && lp.sizes() == ids.sizes(), "top_k walk: ids int64, lp float32, [rows, nvars, C]");
    TORCH_CHECK(seed.scalar_type() == at::kInt && seed.numel() >= 1, "top_k walk: seed [1] int32");
    const int B = (int)node_samples.size(1), C = (int)ids.size(2);
    TORCH_CHECK(C <= NT && maxC >= C && maxN <= 4 * NT && E_P <= NT, "top_k walk: sizes (a candidate a thread)");
    if (cond) TORCH_CHECK(node_mars.scalar_type() == at::kFloat && node_mars.is_contiguous() &&
                          node_mars.size(1) == B, "top_k walk: node_mars [nodes, B] float32");
    if (emap.numel() > 0) TORCH_CHECK(emap.scalar_type() == at::kLong && emap.numel() == B, "top_k walk: emap [B]");
    const size_t smem = (size_t)(2 * maxN + 2 * maxC + 1 + 256 + 2 * NWARP) * sizeof(float);
    auto stream = at::cuda::getCurrentCUDAStream();
    const long* ep = emap.numel() > 0 ? emap.data_ptr<long>() : nullptr;
    const float* nm = cond ? node_mars.data_ptr<float>() : nullptr;
#define WALK(CPT)                                                                                                   \
    {                                                                                                               \
        if (smem > 48 * 1024) cudaFuncSetAttribute(tk_walk_kernel<CPT>, cudaFuncAttributeMaxDynamicSharedMemorySize, \
                                                   (int)smem);                                                      \
        tk_walk_kernel<CPT><<<B, NT, smem, stream>>>(lvi.data_ptr<long>(), lvp.data_ptr<long>(), (int)L,            \
            node_samples.data_ptr<long>(), nm, B, ids.data_ptr<long>(), lp.data_ptr<float>(), (int)ev_mapped,       \
            (int)ids.size(1), C, ep, seed.data_ptr<int>(), (int)cond, (int)has_place, (int)E_P, (int)maxN, (int)maxC); \
        C10_CUDA_KERNEL_LAUNCH_CHECK();                                                                             \
    }
    if (maxN <= NT) WALK(1)
    else if (maxN <= 2 * NT) WALK(2)
    else WALK(4)
#undef WALK
}

// `top_k_walk` by a cluster of CTAs a sample (`lowrank_top_k_walk_cluster.cuh`): ceil(maxN / 64) of them, a power of
// two up to 16, a CTA 64 children; `maxR`, `maxS`, `maxRe`, `maxDS` the levels' largest rank, slots (K + 1), leaf
// rank and leaf slots (Kl + 1) -- every level's B and G rows contiguous and 16-B aligned, its children a multiple of
// 4 (the caller's checks: `top_k_queries.walk`). Whether it launched (False: past its sizes or the device's shared
// memory, no cluster fits, or more than `max_waves` waves of them (0: any) -- the caller's to fall back).

bool top_k_walk_cluster(torch::Tensor lvi, torch::Tensor lvp, int64_t L, torch::Tensor node_samples,
                        torch::Tensor node_mars, torch::Tensor ids, torch::Tensor lp, torch::Tensor emap,
                        int64_t ev_mapped, torch::Tensor seed, bool cond, bool has_place, int64_t E_P, int64_t maxN,
                        int64_t maxC, int64_t maxR, int64_t maxS, int64_t maxRe, int64_t maxDS, int64_t max_waves) {
    const c10::cuda::CUDAGuard guard(node_samples.device());
    TORCH_CHECK(lvi.is_cuda() && lvi.scalar_type() == at::kLong && lvi.size(1) == NI && lvp.sizes() == lvi.sizes() &&
                lvi.is_contiguous() && lvp.is_contiguous() && lvi.data_ptr<long>() + L * NI == lvp.data_ptr<long>(),
                "top_k walk (cluster): the levels' tables [L, 24] int64, one tensor");
    TORCH_CHECK(node_samples.scalar_type() == at::kLong && node_samples.is_contiguous(), "top_k walk: node_samples");
    TORCH_CHECK(ids.scalar_type() == at::kLong && ids.is_contiguous() && lp.scalar_type() == at::kFloat &&
                lp.is_contiguous() && lp.sizes() == ids.sizes(), "top_k walk: ids int64, lp float32, [rows, nvars, C]");
    TORCH_CHECK(seed.scalar_type() == at::kInt && seed.numel() >= 1, "top_k walk: seed [1] int32");
    const int B = (int)node_samples.size(1), C = (int)ids.size(2);
    if (cond) TORCH_CHECK(node_mars.scalar_type() == at::kFloat && node_mars.is_contiguous() &&
                          node_mars.size(1) == B, "top_k walk: node_mars [nodes, B] float32");
    if (emap.numel() > 0) TORCH_CHECK(emap.scalar_type() == at::kLong && emap.numel() == B, "top_k walk: emap [B]");
    TORCH_CHECK(maxC >= C && maxS <= maxC + 1, "top_k walk (cluster): sizes");
    // (the leaf's warps: a candidate and a tilt rank a thread; the children's at least 8)
    const int NLW = (int)((std::max<int64_t>(C, maxRe) + 31) / 32), NCW = CW_NWARP - NLW;
    if (NLW > 8 || maxR > 128 || maxRe > 128 || maxS > 129 || E_P > 16 || E_P < 1 || maxN > CW_MAXCL * CW_SL ||
        reinterpret_cast<uintptr_t>(lvi.data_ptr()) % 16 != 0)          // (the table rows' 16-B copies)
        return false;
    int CL = 1;
    while (CL * CW_SL < maxN) CL *= 2;
    const CwDims dims{(int)maxR, (int)maxS, (int)maxRe, (int)maxDS, (int)maxC, (int)E_P, (int)L, CL};
    const size_t smem = (size_t)cw_layout(dims).total * sizeof(float);
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    auto kern = cond ? tk_walk_cluster_kernel<true> : tk_walk_cluster_kernel<false>;
    // (the clusters at once, found once a (device, kernel, size of shared memory, cluster); the kernel's largest
    // shared memory raised only, never lowered (a launch of more after one of less): driver calls each launch otherwise)
    static std::mutex mu;
    static std::map<std::tuple<int, bool, size_t, int>, int> fits_of;
    static std::map<std::pair<int, bool>, size_t> smem_set;
    const auto fkey = std::make_tuple(dev, cond, smem, CL);
    int fits = -1;
    {
        std::lock_guard<std::mutex> lock(mu);
        auto it = fits_of.find(fkey);
        if (it != fits_of.end()) fits = it->second;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(B * CL));
    cfg.blockDim = dim3(CW_NT);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = (unsigned)CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (fits < 0) {
        int most = 0;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        fits = 0;
        if ((long)smem <= most) {
            {
                std::lock_guard<std::mutex> lock(mu);
                size_t& set = smem_set[std::make_pair(dev, cond)];
                if (smem > set) {
                    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
                    set = smem;
                }
            }
            if (CL > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
            if (cudaOccupancyMaxActiveClusters(&fits, kern, &cfg) != cudaSuccess) {
                (void)cudaGetLastError();
                fits = 0;
            }
        }
        std::lock_guard<std::mutex> lock(mu);
        fits_of[fkey] = fits;
    }
    // (the clusters at once on the device; past some waves of them a CTA a sample is the faster walk:
    // `top_k_queries.WALK_CLUSTER_WAVES`)
    if (fits < 1) return false;
    if (max_waves > 0 && (B + fits - 1) / fits > max_waves) return false;
    const long* ep = emap.numel() > 0 ? emap.data_ptr<long>() : nullptr;
    const float* nm = cond ? node_mars.data_ptr<float>() : nullptr;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const long*)lvi.data_ptr<long>(), (const long*)lvp.data_ptr<long>(),
                                      (int)L, node_samples.data_ptr<long>(), nm, B, (const long*)ids.data_ptr<long>(),
                                      (const float*)lp.data_ptr<float>(), (int)ev_mapped, (int)ids.size(1), C, ep,
                                      (const int*)seed.data_ptr<int>(), (int)has_place, CL, NCW, dims));
    return true;
}

// The walk made from its levels' tensors and launched (`top_k_queries.walk`: the tables' integers and addresses read
// here, not one tensor at a time in Python -- MEASURED 0.28 ms a draw there, 31 levels). `stat` [L, 7] int64 (host):
// each level's frontier row, first node, nodes, children, the leaf's top_k, its variable, the sum's top_k; `sptr`
// [L, 8] int64 (host): its addresses of log theta, the leaf's parameters, its spid table, the children's element ids,
// their children, those children's rows, the forward's places (0: none), the candidates' record; `ext` [5 L]: its A,
// B, G, U, D. By the cluster walk where it serves and `cluster` (`max_waves`: `top_k_walk_cluster`'s), else a CTA a
// sample. Which walked: 2 the cluster
// walk, 1 a CTA a sample, 0 neither (sizes: the caller's Triton walk); -1 none, a tensor no float32 CUDA tensor of 3
// dimensions.
int64_t top_k_walk_go(torch::Tensor stat, torch::Tensor sptr, std::vector<torch::Tensor> ext, torch::Tensor node_samples,
                      torch::Tensor node_mars, torch::Tensor ids, torch::Tensor lp, torch::Tensor emap, int64_t ev_mapped,
                      torch::Tensor seed, bool cond, int64_t E_P, bool cluster, int64_t max_waves) {
    const int64_t L = stat.size(0);
    TORCH_CHECK(stat.device().is_cpu() && sptr.device().is_cpu() && stat.scalar_type() == at::kLong &&
                sptr.scalar_type() == at::kLong && stat.is_contiguous() && sptr.is_contiguous() && stat.size(1) == 7 &&
                sptr.size(0) == L && sptr.size(1) == 8 && (int64_t)ext.size() == 5 * L && L > 0,
                "top_k walk: the levels' tables");
    for (const auto& x : ext)
        if (x.scalar_type() != at::kFloat || !x.is_cuda() || x.dim() != 3) return -1;
    auto host = torch::empty({2 * L, NI}, torch::dtype(torch::kLong).pinned_memory(true));
    int64_t* h = host.data_ptr<int64_t>();
    std::memset(h, 0, sizeof(int64_t) * 2 * L * NI);
    const int64_t* st = stat.data_ptr<int64_t>();
    const int64_t* sp = sptr.data_ptr<int64_t>();
    // (the cluster walk's 16-B copies: every row of B and G contiguous and 16-B aligned, the children a multiple of 4)
    auto rows16 = [](const torch::Tensor& x) {
        return x.stride(2) == 1 && x.stride(1) % 4 == 0 && (x.stride(0) % 4 == 0 || x.size(0) == 1) &&
               reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0;
    };
    bool rows_ok = true;
    int64_t maxN = 0, maxR = 0, maxRe = 0, maxDS = 0, K = 0;
    for (int64_t l = 0; l < L; ++l) {
        const torch::Tensor* lv = ext.data() + 5 * l;            // A, B, G, U, D
        const int64_t* s = st + 7 * l;
        int64_t* qi = h + l * NI;
        int64_t* qp = h + (L + l) * NI;
        qi[0] = s[0]; qi[1] = s[1]; qi[2] = s[2]; qi[3] = s[3]; qi[4] = lv[0].size(2); qi[5] = lv[3].size(2);
        qi[6] = s[4]; qi[7] = s[5]; qi[8] = s[6];
        for (int k = 0; k < 5; ++k) {
            for (int d = 0; d < 3; ++d) qi[9 + 3 * k + d] = lv[k].stride(d);
            qp[k] = reinterpret_cast<int64_t>(lv[k].data_ptr());
        }
        for (int k = 0; k < 8; ++k) qp[5 + k] = sp[8 * l + k];
        rows_ok = rows_ok && rows16(lv[1]) && rows16(lv[2]) && s[3] % 4 == 0;
        maxN = std::max(maxN, s[3]); maxR = std::max(maxR, qi[4]); maxRe = std::max(maxRe, qi[5]);
        maxDS = std::max(maxDS, s[4] + 1); K = std::max(K, s[6]);
    }
    const int64_t C = ids.size(2);
    if (C > NT || maxN > 4 * NT || maxR > 128 || maxRe > 128) return 0;
    const c10::cuda::CUDAGuard guard(node_samples.device());
    auto tabs = torch::empty({2 * L, NI}, torch::dtype(torch::kLong).device(node_samples.device()));
    tabs.copy_(host, /*non_blocking=*/true);
    auto lvi = tabs.narrow(0, 0, L), lvp = tabs.narrow(0, L, L);
    const int64_t maxC = std::max<int64_t>(C, K + 1);
    if (cluster && rows_ok &&
        top_k_walk_cluster(lvi, lvp, L, node_samples, node_mars, ids, lp, emap, ev_mapped, seed, cond, cond, E_P,
                           maxN, maxC, maxR, K + 1, maxRe, maxDS, max_waves))
        return 2;
    top_k_walk(lvi, lvp, L, node_samples, node_mars, ids, lp, emap, ev_mapped, seed, cond, cond, E_P, maxN, maxC);
    return 1;
}

// The leaves of a `LowRank(top_k)` leaf layer a sum read (`top_k_queries.sample_leaves`): their tokens from the
// candidates its draw took. `samples` [vars, B] int64; `cand` [T, B] int32; `tab` [Tr, 3] int64 (device);
// `erows` [B] int64 the evidence's rows (empty: a sample's own).
void top_k_leaf_tokens(torch::Tensor samples, torch::Tensor cand, torch::Tensor tab, torch::Tensor ids,
                       torch::Tensor erows) {
    const c10::cuda::CUDAGuard guard(samples.device());
    TORCH_CHECK(samples.scalar_type() == at::kLong && samples.is_contiguous() && cand.scalar_type() == at::kInt &&
                cand.is_contiguous() && cand.size(1) == samples.size(1) && tab.scalar_type() == at::kLong &&
                tab.is_contiguous() && tab.size(1) == 3 && ids.scalar_type() == at::kLong && ids.is_contiguous(),
                "top_k leaf tokens: samples [vars, B] int64, cand [T, B] int32, tab [Tr, 3] int64, ids int64");
    const int B = (int)samples.size(1), Tr = (int)tab.size(0);
    if (Tr == 0 || B == 0) return;
    if (erows.numel() > 0) TORCH_CHECK(erows.scalar_type() == at::kLong && erows.numel() == B, "top_k leaf tokens: erows");
    const dim3 grid((B + 127) / 128, Tr);
    tk_leaf_tokens_kernel<<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        samples.data_ptr<long>(), cand.data_ptr<int>(), tab.data_ptr<long>(), Tr, B, ids.data_ptr<long>(),
        (int)ids.size(1), (int)ids.size(2), erows.numel() > 0 ? erows.data_ptr<long>() : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// A node vector of the leaf layer no sum reads (`top_k_queries.sample_leaves`): each selected sample's candidate drawn
// (`tk_leaf_draw_kernel`), its token into `samples`. False where its sizes do not serve (the caller's Triton draw).
bool top_k_leaf_draw(torch::Tensor samples, int64_t v, torch::Tensor node_flows, int64_t row0, int64_t M,
                     torch::Tensor lpar, torch::Tensor lspid, torch::Tensor ids, torch::Tensor lp, int64_t ev_mapped,
                     int64_t lvid, torch::Tensor U, torch::Tensor D, int64_t Kl, torch::Tensor emap, torch::Tensor place,
                     int64_t seed) {
    const c10::cuda::CUDAGuard guard(samples.device());
    const int B = (int)samples.size(1), C = (int)ids.size(2);
    if (C > NT || U.size(2) > 128 || samples.scalar_type() != at::kLong || !samples.is_contiguous() ||
        node_flows.scalar_type() != at::kFloat || !node_flows.is_contiguous() || node_flows.size(1) != B ||
        lpar.scalar_type() != at::kFloat || lspid.scalar_type() != at::kLong || ids.scalar_type() != at::kLong ||
        !ids.is_contiguous() || lp.scalar_type() != at::kFloat || !lp.is_contiguous() || lp.sizes() != ids.sizes() ||
        U.scalar_type() != at::kFloat || D.scalar_type() != at::kFloat || U.dim() != 3 || D.dim() != 3)
        return false;
    if (emap.numel() > 0) TORCH_CHECK(emap.scalar_type() == at::kLong && emap.numel() == B, "top_k leaf draw: emap");
    if (place.numel() > 0) TORCH_CHECK(place.scalar_type() == at::kLong && place.numel() == B, "top_k leaf draw: place");
    if (B == 0) return true;
    tk_leaf_draw_kernel<<<B, NT, 0, at::cuda::getCurrentCUDAStream()>>>(
        samples.data_ptr<long>(), v, node_flows.data_ptr<float>(), row0, (int)M, B, lpar.data_ptr<float>(),
        lspid.data_ptr<long>(), ids.data_ptr<long>(), lp.data_ptr<float>(), (int)ev_mapped, (int)ids.size(1), lvid, C,
        U.data_ptr<float>(), U.stride(0), U.stride(1), U.stride(2), D.data_ptr<float>(), D.stride(0), D.stride(1),
        D.stride(2), (int)U.size(2), (int)Kl, emap.numel() > 0 ? emap.data_ptr<long>() : nullptr,
        place.numel() > 0 ? place.data_ptr<long>() : nullptr, (uint32_t)seed);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

#ifdef WALK_PROF
torch::Tensor walk_prof() {
    auto t = torch::empty({64 * 16}, torch::dtype(torch::kLong));
    C10_CUDA_CHECK(cudaMemcpyFromSymbol(t.data_ptr<int64_t>(), g_walk_prof, 64 * 16 * sizeof(long long)));
    return t;
}
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("top_k_walk", &top_k_walk, "a run of LowRank(top_k) levels drawn top-down, a CTA a sample");
    m.def("top_k_walk_cluster", &top_k_walk_cluster, "the same walk, a cluster of CTAs a sample");
    m.def("top_k_walk_go", &top_k_walk_go, "the walk's tables made from its levels' tensors, the walk launched");
    m.def("top_k_leaf_tokens", &top_k_leaf_tokens, "a top_k leaf layer's read vectors' tokens from its candidates");
    m.def("top_k_leaf_draw", &top_k_leaf_draw, "a top_k leaf vector no sum reads: its selected samples' tokens drawn");
#ifdef WALK_PROF
    m.def("walk_prof", &walk_prof, "the profiling build's stamps");
#endif
}

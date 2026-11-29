// pyjuice: the CLUSTER walk (`top_k_walk_cluster`) -- `tk_walk_kernel`'s walk by a cluster of CTAs a sample, a level's
// operands that no draw decides copied in during the level before.
//
// `tk_walk_kernel`'s CTA walks a level as a chain of dependent loads -- its node's row read from the frontier in
// global memory, the whole of B (r x N) and G (S x N) for its node's children, the leaf's tilt and parameters, each a
// round trip --: MEASURED 46 us a level at 2 samples. Here a cluster of CL CTAs walks a sample (CL = ceil(N / 64), a
// power of two up to 16), CTA rank k the children [64 k, 64 k + 64), and a level's only global loads on its path are
// the ones its node decides: A_i, U_i, log theta[i, slice], the leaf's parameters at the candidates (two rounds: its
// table's row, then the entries). The rest -- the B and G slices, the leaf's tilt D, the children's tables and node
// values, the candidates' ids and evidence, the level's own table row, the draws' Gumbel noise -- is copied into shared
// memory (cp.async) or made during the level before, the one after that fetched into L2.
//
// A level, in a CTA: the CHILDREN's warps make base_j = log theta[i, j] + A_i . B_j and c_j (`tk_walk_kernel`'s adds)
// while the LEAF's make its candidates' log P(c | i) and the slots' log-weights (`tk_walk_kernel`'s adds and
// reductions: the same bits); then every thread, eight a slot: the slot's shares of Z, U over the slice and its best
// child (Gumbel-max of base + G_s + c: `tk_walk_kernel`'s keys and scores to the bit). Slot s is OWNED by CTA s % CL:
// every CTA writes its shares and best child of s into the owner's shared memory (one 16-B store a slot), and after a
// cluster barrier the owner adds them up -- the slot's log U / Z, its score, the cluster's best child given it (the
// larger, the smaller index on a tie) -- and writes its best slot (with that child) into every CTA's; after a second
// barrier every CTA has every owner's: the drawn slot (the largest score, the smaller slot on a tie:
// `tk_walk_kernel`'s block-wide argmax) and child, whose product's children it reads from the child's CTA, and moves
// its own copy of the frontier (the walk's rows); rank 0 writes the frontier and the leaf's candidate to global
// memory. The next level's copies and noise are issued by the warps the owners leave idle.
//
// The draws: `tk_walk_kernel`'s but where a slot's score ties another's to the last bits (the shares added up another
// way). fp32 throughout. Buffers a peer writes or reads are double (the shares, the owners' results) or triple (the
// children's tables, read in the level after their copy was issued) buffered: no CTA gets two levels ahead of another.

// (included inside `lowrank_top_k_walk.cu`'s unnamed namespace: `<cooperative_groups.h>` is that file's, at its top)
namespace cg = cooperative_groups;

#ifdef WALK_PROF
// (a profiling build's stamps: block 0's thread 0 at [l][0..8, 13..15], the leaf's first thread at [l][11..12],
// clock64; [63][0..1] the globaltimer at the kernel's ends)
__device__ long long g_walk_prof[64 * 16];
#define CW_STAMP(l, k, who) do { if (blockIdx.x == 0 && threadIdx.x == (who) && (l) < 63) g_walk_prof[(l) * 16 + (k)] = clock64(); } while (0)
#else
#define CW_STAMP(l, k, who) do {} while (0)
#endif


constexpr int CW_NT = 576;                  // threads a CTA (a slot's eight threads: 65 slots in one pass)
constexpr int CW_NWARP = CW_NT / 32;
constexpr int CW_SL = 64;                   // children a CTA
constexpr int CW_TS = 8;                    // threads a slot (its shares over the slice)
constexpr int CW_GST = CW_SL + 8;           // G's slice row stride (a warp's 4 slots x 8 threads in 32 banks)
constexpr int CW_MAXCL = 16;                // CTAs a cluster at most
constexpr int CW_OWNW = 5;                  // warps the owners' threads span at most (CL a slot, S <= 129)
constexpr int CW_LVW = 2 * NI;              // a level's table row: its integers, then its addresses

struct CwDims { int maxR, maxS, maxRe, maxDS, maxC, E_P, L, CL; };

// the shared memory's regions, in 4-B words, each 16-B aligned (`top_k_walk_cluster` sizes it alike)
struct CwLayout {
    int Bs, Gs, Ds, lvr, eid, cn, cr, ids, lp, place, nm, gmc, gms, cv, cg, inb, inbx, res, ow, a, u, lq, sc;
    int redC, redL, rows, fr, misc, SO, total;
};

__host__ __device__ inline int cw_r4(int n) { return (n + 3) & ~3; }

__host__ __device__ inline CwLayout cw_layout(const CwDims& d) {
    CwLayout y;
    int o = 0;
    y.SO = (d.maxS + d.CL - 1) / d.CL;          // (slots a CTA owns at most)
#define CW_TAKE(f, n) { y.f = o; o += cw_r4(n); }
    CW_TAKE(Bs, d.maxR * CW_SL)                 // [maxR][SL] B's slice
    CW_TAKE(Gs, d.maxS * CW_GST)                // [maxS][GST] G's slice
    CW_TAKE(Ds, d.maxRe * d.maxDS)              // [re][Kl + 1] the leaf's D
    CW_TAKE(lvr, 4 * CW_LVW * 2)                // [4][48] int64: the levels' table rows, a ring
    CW_TAKE(eid, 3 * CW_SL * 2)                 // [3][SL] int64 the slice's element ids
    CW_TAKE(cn, 3 * CW_SL * d.E_P * 2)          // [3][SL][E_P] int64 their products' children
    CW_TAKE(cr, 3 * CW_SL * d.E_P * 2)          //   and those children's rows
    CW_TAKE(ids, 2 * d.maxC * 2)                // [2][maxC] int64 the candidates' tokens
    CW_TAKE(lp, 2 * d.maxC)                     // [2][maxC] their evidence
    CW_TAKE(place, 2 * 2 * 2)                   // [2][2] int64 the forward's place of the leaf's token (padded)
    CW_TAKE(nm, 2 * d.E_P * CW_SL)              // [2][E_P][SL] the products' children's node values
    CW_TAKE(gmc, 2 * CW_SL)                     // [2][SL] the children's Gumbel noise (key + 1)
    CW_TAKE(gms, 2 * d.maxS)                    // [2][maxS] the slots' (key)
    CW_TAKE(cv, 4 * CW_SL)                      // [SL] float4 a child's (w = exp(base - mb), w exp(c - mc), base, c)
    CW_TAKE(cg, 2 * CW_SL)                      // [SL] float2 (its Gumbel, whether a child)
    CW_TAKE(inb, 2 * y.SO * d.CL * 4)           // [2][SO][CL] float4 the owned slots' (log Z, log U, best v, j) of
                                                //   every CTA
    CW_TAKE(inbx, 2 * d.CL)                     // [2][CL] every CTA's children's largest c
    CW_TAKE(res, 2 * d.CL * 4)                  // [2][CL] float4 every owner's best slot: (score, slot, child)
    CW_TAKE(ow, y.SO * 4)                       // [SO] float4 the owned slots' (score, slot, child)
    CW_TAKE(a, d.maxR)                          // A_i
    CW_TAKE(u, d.maxRe)                         // U_i
    CW_TAKE(lq, d.maxC)                         // log P(c | i)
    CW_TAKE(sc, d.maxS)                         // the slots' log-weights
    CW_TAKE(redC, 32) CW_TAKE(redL, 32)
    CW_TAKE(rows, d.L)                          // [L] int32 the levels' frontier rows
    CW_TAKE(fr, 2 * d.L)                        // [L] int64 the frontier at them (this sample's)
    CW_TAKE(misc, 4 * d.E_P)                    // [2 E_P] int64 the drawn child's product's children, rows
#undef CW_TAKE
    y.total = o;
    return y;
}

__device__ __forceinline__ unsigned cw_sa(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cw_cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(cw_sa(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cw_cp8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(cw_sa(dst)), "l"(src) : "memory");
}
// (4 bytes; zeros where !ok -- nothing read then)
__device__ __forceinline__ void cw_cp4(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(cw_sa(dst)), "l"(src), "r"(ok ? 4 : 0) : "memory");
}
__device__ __forceinline__ void cw_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cw_wait() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void cw_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void cw_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }

// aligned groups of n lanes (a power of two up to 16; the whole warp calls them): max, sum, (value, index) argmax
__device__ __forceinline__ float cw_gmax(float v, int n) {
    #pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        if (o < n) v = fmaxf(v, v2);
    }
    return v;
}
__device__ __forceinline__ float cw_gsum(float v, int n) {
    #pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        if (o < n) v += v2;
    }
    return v;
}
__device__ __forceinline__ void cw_gargmax(float& v, int& k, int n) {
    #pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int k2 = __shfl_xor_sync(0xffffffffu, k, o);
        if (o < n && (v2 > v || (v2 == v && k2 < k))) { v = v2; k = k2; }
    }
}

// grid (B CL), clusters of CL (`cudaLaunchAttributeClusterDimension`); warps [0, NCW) the children's, the rest
// (ceil(max(C, re) / 32)) the leaf's
template <bool COND>
__global__ void __launch_bounds__(CW_NT, 1) tk_walk_cluster_kernel(
        const long* __restrict__ lvi, const long* __restrict__ lvp, int L, long* node_samples,
        const float* __restrict__ node_mars, int B, int ev_mapped, int nvars, int C, const int* __restrict__ seed_ptr,
        int has_place, int CL, int NCW, CwDims dims) {
    extern __shared__ __align__(16) float sm[];
    // (the evidence's addresses: the tables' header row, after the levels' -- `walk_tables`)
    const long* hdr = lvp + (long)L * NI;
    const long* ids = reinterpret_cast<const long*>(hdr[0]);
    const float* lp = reinterpret_cast<const float*>(hdr[1]);
    const long* emap = reinterpret_cast<const long*>(hdr[2]);
    const CwLayout Y = cw_layout(dims);
    const int E_P = dims.E_P, maxC = dims.maxC, maxS = dims.maxS, SO = Y.SO;
    float* Bs = sm + Y.Bs;
    float* Gs = sm + Y.Gs;
    float* Ds = sm + Y.Ds;
    long* lvr = reinterpret_cast<long*>(sm + Y.lvr);
    long* eid_b = reinterpret_cast<long*>(sm + Y.eid);
    long* cn_b = reinterpret_cast<long*>(sm + Y.cn);
    long* cr_b = reinterpret_cast<long*>(sm + Y.cr);
    long* ids_b = reinterpret_cast<long*>(sm + Y.ids);
    float* lp_b = sm + Y.lp;
    long* place_b = reinterpret_cast<long*>(sm + Y.place);
    float* nm_b = sm + Y.nm;
    float* gmc = sm + Y.gmc;
    float* gms = sm + Y.gms;
    float4* cv4 = reinterpret_cast<float4*>(sm + Y.cv);
    float2* cg2 = reinterpret_cast<float2*>(sm + Y.cg);
    float4* inb4 = reinterpret_cast<float4*>(sm + Y.inb);
    float* inbx = sm + Y.inbx;
    float4* res4 = reinterpret_cast<float4*>(sm + Y.res);
    float4* ow4 = reinterpret_cast<float4*>(sm + Y.ow);
    float* a_s = sm + Y.a;
    float* u_s = sm + Y.u;
    float* lq_s = sm + Y.lq;
    float* sc_s = sm + Y.sc;
    float* redC = sm + Y.redC;
    float* redL = sm + Y.redL;
    int* rows_s = reinterpret_cast<int*>(sm + Y.rows);
    long* fr_s = reinterpret_cast<long*>(sm + Y.fr);
    long* pairs = reinterpret_cast<long*>(sm + Y.misc);

    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nC = NCW * 32, nL = CW_NT - nC, NLW = CW_NWARP - NCW;
    const bool isC = tid < nC;
    const int ct = tid, lt = tid - nC;
    // (the issuers of the next level's copies: the warps past the owners')
    const int it0 = CW_OWNW * 32, nit = CW_NT - it0, me_i = tid - it0;
    const long b = blockIdx.x / CL;
    const long xr = emap != nullptr ? emap[b] : b;
    const long er = ev_mapped ? xr : b;
    const uint64_t seed = (uint64_t)(uint32_t)seed_ptr[0];
    const int j0 = rank * CW_SL;
    auto lvq = [&](int l) { return lvr + (l & 3) * CW_LVW; };
    auto slice = [&](const long* q) { return max(0, min(CW_SL, (int)q[3] - j0)); };
    auto keyof = [&](int l) { return ((uint64_t)b * (uint64_t)L + (uint64_t)l) * 4u; };

    // ---- the copies, each by threads `me` of `nt`, a level's buffers by its parity
    auto issue_lv = [&](int l) {                 // a level's table row into the ring (16-B rows: `top_k_walk_cluster`)
        if (l < L && ct < 24)
            cw_cp16(lvr + (l & 3) * CW_LVW + 2 * ct, ct < 12 ? lvi + (long)l * NI + 2 * ct : lvp + (long)l * NI + 2 * (ct - 12));
    };
    auto issue_small = [&](int l, int me, int nt) {   // the slice's element ids, products' children, their rows
        if (l >= L) return;
        const long* q = lvq(l);
        const int sl = slice(q), bf = (l % 3) * CW_SL;
        const long* eid = reinterpret_cast<const long*>(q[NI + 8]);
        const long* cn = reinterpret_cast<const long*>(q[NI + 9]);
        const long* cr = reinterpret_cast<const long*>(q[NI + 10]);
        for (int k = me; k < sl * (1 + 2 * E_P); k += nt) {
            if (k < sl) cw_cp8(eid_b + bf + k, eid + j0 + k);
            else if (k < sl * (1 + E_P)) cw_cp8(cn_b + bf * E_P + (k - sl), cn + (long)j0 * E_P + (k - sl));
            else cw_cp8(cr_b + bf * E_P + (k - sl * (1 + E_P)), cr + (long)j0 * E_P + (k - sl * (1 + E_P)));
        }
    };
    // (D [re][Kl + 1] by 16-B copies where its rows are one aligned run, else a float a copy by its strides)
    auto d_fast = [&](const long* q) {
        const int DS = (int)q[6] + 1, n = (int)q[5] * DS;
        const float* dsrc = reinterpret_cast<const float*>(q[NI + 4]) + xr * q[21];
        return q[23] == 1 && q[22] == DS && n % 4 == 0 && (reinterpret_cast<uintptr_t>(dsrc) & 15) == 0;
    };
    auto issue_bulk = [&](int l, int me, int nt) {    // B's and G's slices (16-B rows: `top_k_queries.walk`), D
        if (l >= L) return;
        const long* q = lvq(l);
        const int q4 = slice(q) / 4, r = (int)q[4], S = (int)q[8] + 1, nbg = (r + S) * q4;
        const int DS = (int)q[6] + 1, nde = (int)q[5] * DS;
        const bool d16 = d_fast(q);
        const int nd = d16 ? nde / 4 : nde;
        const float* bsrc = reinterpret_cast<const float*>(q[NI + 1]) + xr * q[12] + j0;
        const float* gsrc = reinterpret_cast<const float*>(q[NI + 2]) + xr * q[15] + j0;
        const float* dsrc = reinterpret_cast<const float*>(q[NI + 4]) + xr * q[21];
        for (int k = me; k < nbg + nd; k += nt) {
            if (k >= nbg) {
                const int m = k - nbg;
                if (d16) cw_cp16(Ds + 4 * m, dsrc + 4 * m);
                else cw_cp4(Ds + m, dsrc + (m / DS) * q[22] + (m % DS) * q[23], true);
                continue;
            }
            const int rw = k / q4, c4 = k - rw * q4;
            if (rw < r) cw_cp16(Bs + rw * CW_SL + 4 * c4, bsrc + rw * q[13] + 4 * c4);
            else cw_cp16(Gs + (rw - r) * CW_GST + 4 * c4, gsrc + (rw - r) * q[16] + 4 * c4);
        }
    };
    auto issue_NM = [&](int l, int me, int nt) {      // the children's products' children's node values (the slice's
        if (!COND || l >= L) return;                  // tables copied, waited on, seen: the caller's)
        const int sl = slice(lvq(l)), bf = (l % 3) * CW_SL * E_P;
        for (int k = me; k < sl * E_P; k += nt) {
            const int jj = k / E_P, e = k - jj * E_P;
            const long cnode = cn_b[bf + k];
            cw_cp4(nm_b + ((l & 1) * E_P + e) * CW_SL + jj, node_mars + (cnode > 0 ? cnode * B + b : 0), cnode > 0);
        }
    };
    auto issue_leafsmall = [&](int l, int me, int nt) {   // the candidates' tokens, evidence, the place
        if (l >= L) return;
        const long* q = lvq(l);
        const long ev = (er * nvars + q[7]) * (long)C;
        const int bf = l & 1;
        for (int k = me; k < 2 * C + 1; k += nt) {
            if (k < C) cw_cp8(ids_b + bf * maxC + k, ids + ev + k);
            else if (k < 2 * C) cw_cp4(lp_b + bf * maxC + (k - C), lp + ev + (k - C), true);
            else if (has_place) cw_cp8(place_b + 2 * bf, reinterpret_cast<const long*>(q[NI + 11]) + b);
        }
    };
    auto make_gumbels = [&](int l, int me, int nt) {  // a level's draws' noise: its children's, its slots'
        if (l >= L) return;
        const long* q = lvq(l);
        const int sl = slice(q), S = (int)q[8] + 1;
        const uint64_t key = keyof(l);
        for (int k = me; k < sl + S; k += nt) {
            if (k < sl) gmc[(l & 1) * CW_SL + k] = gumbel(seed, key + 1, (uint64_t)(j0 + k));
            else gms[(l & 1) * maxS + (k - sl)] = gumbel(seed, key, (uint64_t)(k - sl));
        }
    };
    auto prefetch = [&](int l) {                 // a level's slices into L2 (the children's B, G; a share of D)
        if (l >= L) return;
        const long* q = lvq(l);
        const int lines = (slice(q) + 31) / 32;
        if (isC) {
            const int r = (int)q[4], S = (int)q[8] + 1;
            const float* bsrc = reinterpret_cast<const float*>(q[NI + 1]) + xr * q[12] + j0;
            const float* gsrc = reinterpret_cast<const float*>(q[NI + 2]) + xr * q[15] + j0;
            for (int k = ct; k < (r + S) * lines; k += nC) {
                const int rw = k / lines, ln = k - rw * lines;
                cw_l2(rw < r ? bsrc + rw * q[13] + 32 * ln : gsrc + (rw - r) * q[16] + 32 * ln);
            }
        } else if (d_fast(q)) {
            const int n = (int)(q[5] * (q[6] + 1) + 31) / 32;
            const float* dsrc = reinterpret_cast<const float*>(q[NI + 4]) + xr * q[21];
            for (int k = rank + CL * lt; k < n; k += CL * nL) cw_l2(dsrc + 32 * k);
        }
    };
    // the leaf role's reductions (its warps: `block_max` / `block_sum`'s, their partials in the same lanes)
    auto lmax = [&](float v) {
        v = warp_max(v);
        cw_bar(2, nL);
        if (lane == 0) redL[warp - NCW] = v;
        cw_bar(2, nL);
        return warp_max(lane < NLW ? redL[lane] : NEG);
    };
    auto lsum = [&](float v) {
        v = warp_sum(v);
        cw_bar(2, nL);
        if (lane == 0) redL[warp - NCW] = v;
        cw_bar(2, nL);
        return warp_sum(lane < NLW ? redL[lane] : 0.f);
    };

    // ---- the prologue: three levels' table rows, the frontier at the walk's rows, level 0's copies and noise
#ifdef WALK_PROF
    if (blockIdx.x == 0 && tid == 0) { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); g_walk_prof[63 * 16] = t; }
#endif
    if (isC) { issue_lv(0); issue_lv(1); issue_lv(2); }
    cw_commit(); cw_wait();
    for (int t = tid; t < L; t += CW_NT) {
        const long rw = lvi[(long)t * NI];
        rows_s[t] = (int)rw;
        fr_s[t] = node_samples[rw * B + b];
    }
    __syncthreads();
    if (isC) issue_small(0, ct, nC); else issue_leafsmall(0, lt, nL);
    issue_bulk(0, tid, CW_NT);
    make_gumbels(0, tid, CW_NT);
    cw_commit(); cw_wait();
    __syncthreads();
    issue_NM(0, tid, CW_NT);
    cw_commit();
    cluster.sync();                                       // (every CTA of the cluster running: then its peers write
                                                          // into its shared memory)

    for (int l = 0; l < L; ++l) {
        CW_STAMP(l, 0, 0);
        const long* q = lvq(l);
        const int par = l & 1, p3 = l % 3;
        const long row = q[0], nid0 = q[1], Mn = q[2];
        const int N = (int)q[3], r = (int)q[4], re = (int)q[5], Kl = (int)q[6], K = (int)q[8], S = K + 1;
        const int sl = slice(q);
        const long nid = fr_s[l];
        const bool live = nid >= nid0 && nid < nid0 + Mn;
        const long i = live ? nid - nid0 : 0;
        const uint64_t key = keyof(l);

        // ---- the drawn node's operands (loads in flight); the copies of the last level landed (every thread's,
        // seen at the barrier); the next levels' tables
        bool okj = false;
        float a_reg = 0.f, th = NEG, u_reg = 0.f;
        long sp = 0;
        if (isC) {
            okj = live && ct < sl && eid_b[p3 * CW_SL + ct] >= 0;
            if (live && ct < r) a_reg = reinterpret_cast<const float*>(q[NI + 0])[xr * q[9] + i * q[10] + ct * q[11]];
            if (okj) th = reinterpret_cast<const float*>(q[NI + 5])[i * N + j0 + ct];
        } else {
            if (live && lt < re) u_reg = reinterpret_cast<const float*>(q[NI + 3])[xr * q[18] + i * q[19] + lt * q[20]];
            if (live && lt < C) sp = reinterpret_cast<const long*>(q[NI + 7])[i];
        }
        cw_wait();
        if (isC) { issue_lv(l + 3); issue_small(l + 1, ct, nC); } else issue_leafsmall(l + 1, lt, nL);
        cw_commit();
        prefetch(l + 2);
        if (isC) { if (live && ct < r) a_s[ct] = a_reg; } else { if (live && lt < re) u_s[lt] = u_reg; }
        __syncthreads();
        CW_STAMP(l, 1, 0);

        if (isC) {
            // ---- children: base_j, c_j; the slice's shifts (its largest base, c); the children's values
            float base = NEG, cj = 0.f;
            if (okj) {
                base = th;
                float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                int k = 0;
                #pragma unroll 4
                for (; k + 7 < r; k += 8) {
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) acc[u] = fmaf(a_s[k + u], Bs[(k + u) * CW_SL + ct], acc[u]);
                }
                for (; k < r; ++k) acc[0] = fmaf(a_s[k], Bs[k * CW_SL + ct], acc[0]);
                base += ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
                if (COND) {
                    float v = 0.f;                        // (absent children's values copied as zeros: v + 0 = v)
                    for (int e = 0; e < E_P; ++e) v += nm_b[(par * E_P + e) * CW_SL + ct];
                    cj = v;
                }
            }
            CW_STAMP(l, 2, 0);
            {
                const float vb = warp_max(okj ? base : NEG), vc = warp_max(okj ? cj : NEG);
                if (lane == 0 && warp < CW_SL / 32) { redC[warp] = vb; redC[16 + warp] = vc; }
            }
            cw_wait();                                    // (the next level's tables: read after the barriers below)
            cw_bar(1, nC);
            float mbr = NEG, mcr = NEG;
            #pragma unroll
            for (int w = 0; w < CW_SL / 32; ++w) { mbr = fmaxf(mbr, redC[w]); mcr = fmaxf(mcr, redC[16 + w]); }
            const float mb = safe(mbr), mc = safe(mcr);
            if (live && ct < CW_SL) {
                const float w = okj ? __expf(base - mb) : 0.f;
                cv4[ct] = make_float4(w, (COND && okj) ? w * __expf(cj - mc) : 0.f, base, cj);
                cg2[ct] = make_float2(gmc[par * CW_SL + ct], okj ? 1.f : 0.f);
            }
            if (COND && live && ct < CL) cluster.map_shared_rank(inbx, ct)[par * CL + rank] = mcr;
            if (live && ct == 0) { redC[8] = mb; redC[9] = mc; }
        } else {
            // ---- leaf: the candidates' log P(c | i), the slots' log-weights (`tk_walk_kernel`'s, to the bit)
            CW_STAMP(l, 11, nC);
            const long pl = has_place ? place_b[2 * par] : -2;
            if (live && pl == -2) {
                float lg = NEG;
                if (lt < C) {
                    const float thp = reinterpret_cast<const float*>(q[NI + 6])[sp + ids_b[par * maxC + lt]];
                    const int slc = lt < Kl ? lt : Kl, DS = Kl + 1;
                    float t8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    int k = 0;
                    for (; k + 7 < re; k += 8) {
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) t8[u] = fmaf(u_s[k + u], Ds[(k + u) * DS + slc], t8[u]);
                    }
                    for (; k < re; ++k) t8[0] = fmaf(u_s[k], Ds[k * DS + slc], t8[0]);
                    const float tau = ((t8[0] + t8[1]) + (t8[2] + t8[3])) + ((t8[4] + t8[5]) + (t8[6] + t8[7]));
                    lg = thp > 0.f ? __logf(thp) + lp_b[par * maxC + lt] + tau : NEG;
                }
                const float mz = lmax(lg);
                const float zs = lsum(lg == NEG ? 0.f : __expf(lg - safe(mz)));
                const float lz = zs > 0.f ? __logf(zs) + safe(mz) : 0.f;
                const float lq = lg == NEG ? NEG : lg - lz;
                if (lt < C) lq_s[lt] = lq;
                const bool rest = lt < C && lt >= K;
                const float mr = lmax(rest ? lq : NEG);
                const float rs = lsum(rest && lq != NEG ? __expf(lq - safe(mr)) : 0.f);
                const float lrest = rs > 0.f ? __logf(rs) + safe(mr) : NEG;
                for (int s = lt; s <= K; s += nL) sc_s[s] = s < K ? (s < C ? lq_s[s] : NEG) : lrest;
            } else if (live) {
                for (int s = lt; s <= K; s += nL) sc_s[s] = (s == (pl < 0 ? 0 : (pl > K ? K : pl))) ? 0.f : NEG;
            }
            cw_wait();                                    // (the next level's tokens, evidence, place)
            CW_STAMP(l, 12, nC);
        }
        __syncthreads();                                  // (the children's values, the slots' log-weights)
        CW_STAMP(l, 3, 0);

        // ---- each slot's shares of Z = sum_j W E, U = sum_j W E exp(c) over the slice, at its shifts (log; mg the
        // slot's G max over the children of mass), and its best child given the slot: eight threads a slot, every
        // thread (passes the same for every warp: the shuffles warp-wide); into the slot's owner
        if (live) {
            const int q8 = tid & (CW_TS - 1);
            const float mb = redC[8], mc = redC[9];
            for (int s0 = 0; s0 < S; s0 += CW_NT / CW_TS) {
                const int s = s0 + tid / CW_TS;
                const bool vs = s < S;
                const float* gr = Gs + (vs ? s : 0) * CW_GST;
                // (every one of the SL children's values made, absent ones without mass and not children: the
                // loops branch-free, their loads all in flight)
                float gv[CW_SL / CW_TS];
                float mg = NEG;
                #pragma unroll
                for (int t = 0; t < CW_SL / CW_TS; ++t) {
                    const int jj = q8 + CW_TS * t;
                    gv[t] = gr[jj];
                    mg = cv4[jj].x > 0.f ? fmaxf(mg, gv[t]) : mg;
                }
                mg = cw_gmax(mg, CW_TS);
                CW_STAMP(l, 13, 0);
                float z = 0.f, u = 0.f, bv = NEG;
                int bk = 0x7fffffff;
                #pragma unroll
                for (int t = 0; t < CW_SL / CW_TS; ++t) {
                    const int jj = q8 + CW_TS * t;
                    const float4 c4 = cv4[jj];
                    const float2 c2 = cg2[jj];
                    if (COND) {                           // (a child of mass: mg its G's bound, e finite)
                        const float e = c4.x > 0.f ? __expf(gv[t] - mg) : 0.f;
                        z = fmaf(e, c4.x, z);
                        u = fmaf(e, c4.y, u);
                    }
                    // (a thread's children in increasing order: its first child taken, a later one if larger --
                    // `tk_walk_kernel`'s larger-or-smaller-index on a tie; v + its noise: NEG stays NEG)
                    const float v = (c4.z + gv[t] + (COND ? c4.w : 0.f)) + c2.x;
                    const bool take = c2.y != 0.f && (v > bv || bk == 0x7fffffff);
                    bv = take ? v : bv;
                    bk = take ? j0 + jj : bk;
                }
                if (COND) { z = cw_gsum(z, CW_TS); u = cw_gsum(u, CW_TS); }
                cw_gargmax(bv, bk, CW_TS);
                CW_STAMP(l, 14, 0);
                if (vs && q8 == 0) {
                    float4* dst = cluster.map_shared_rank(inb4, s % CL);
                    dst[(par * SO + s / CL) * CL + rank] = make_float4(
                        (COND && z > 0.f) ? __logf(z) + (mg + mb) : NEG,
                        (COND && u > 0.f) ? __logf(u) + ((mg + mb) + mc) : NEG, bv, __int_as_float(bk));
                }
            }
        }
        CW_STAMP(l, 4, 0);
        cluster.sync();                                   // (A: every owner's shares in)
        CW_STAMP(l, 5, 0);
        // ---- the owners: each owned slot's log U / Z (the cluster's shares, less the children's largest c:
        // `tk_walk_kernel`'s scores, at its shift mc, the same for all slots), score and best child; CL threads a
        // slot, in the first CW_OWNW warps. The rest: the next level's copies and noise
        const int n_own = rank < S ? (S - 1 - rank) / CL + 1 : 0;
        const int now = (SO * CL + 31) / 32;              // (warps the owners' threads span)
        if (live && warp < now) {
            const int g = tid / CL, k = tid % CL;
            const bool vs = g < n_own;
            const float4 e = vs ? inb4[(par * SO + g) * CL + k] : make_float4(NEG, NEG, NEG, __int_as_float(0x7fffffff));
            float bvv = e.z;
            int bkk = __float_as_int(e.w);
            cw_gargmax(bvv, bkk, CL);
            float sc = vs ? sc_s[rank + g * CL] : NEG;
            if (COND) {
                const float mzs = cw_gmax(e.x, CL), mus = cw_gmax(e.y, CL);
                const float mcg = safe(cw_gmax(inbx[par * CL + k], CL));
                const float zt = cw_gsum(e.x != NEG ? __expf(e.x - mzs) : 0.f, CL);
                const float ut = cw_gsum(e.y != NEG ? __expf(e.y - mus) : 0.f, CL);
                sc = (zt > 0.f && ut > 0.f && sc != NEG) ? sc + ((__logf(ut) + (mus - mcg)) - (__logf(zt) + mzs)) : NEG;
            }
            CW_STAMP(l, 15, 0);
            if (vs && k == 0) {
                const int s = rank + g * CL;
                ow4[g] = make_float4(sc == NEG ? NEG : sc + gms[par * maxS + s], __int_as_float(s), __int_as_float(bkk), 0.f);
            }
        }
        if (live && warp < now) cw_bar(6, now * 32);
        if (live && warp < now) {
            if (warp == 0) {
                // this owner's best slot (the larger score, the smaller slot on a tie) into every CTA's
                float v = NEG;
                int s = 0x7fffffff;
                for (int t = lane; t < n_own; t += 32) {
                    const float4 o = ow4[t];
                    const int so = __float_as_int(o.y);
                    if (o.x > v || (o.x == v && so < s)) { v = o.x; s = so; }
                }
                warp_argmax(v, s);
                const int jo = s != 0x7fffffff ? __float_as_int(ow4[(s - rank) / CL].z) : 0x7fffffff;
                if (lane < CL)
                    cluster.map_shared_rank(res4, lane)[par * CL + rank] = make_float4(v, __int_as_float(s), __int_as_float(jo), 0.f);
            }
        }
        CW_STAMP(l, 6, 0);
        // (B: every owner's best slot in. The issuers arrive before their copies -- nothing of theirs another CTA
        // reads --, the owners after their writes; all wait)
        if (warp >= CW_OWNW) {
            __cluster_barrier_arrive();
            issue_bulk(l + 1, me_i, nit);
            issue_NM(l + 1, me_i, nit);
            cw_commit();
            make_gumbels(l + 1, me_i, nit);
        } else {
            __cluster_barrier_arrive();
        }
        __cluster_barrier_wait();
        CW_STAMP(l, 7, 0);
        if (live) {
            // ---- the drawn slot and child (every warp alike), then warp 0: the child's product's children, the
            // frontier; rank 0's leaf threads: the leaf's candidate within the slot
            float v = NEG;
            int s = 0x7fffffff;
            if (lane < CL) { const float4 o = res4[par * CL + lane]; v = o.x; s = __float_as_int(o.y); }
            warp_argmax(v, s);
            const int sstar = (s < 0 || s > K) ? 0 : s;                       // (no slot with mass: none on a path)
            const int jo = __float_as_int(res4[par * CL + (sstar % CL)].z);
            const int js = (jo < 0 || jo >= N) ? 0 : jo;
            if (warp == 0) {
                const int owner = js / CW_SL, jj = js - owner * CW_SL;
                if (lane < 2 * E_P) {
                    const long* pc = cluster.map_shared_rank(lane < E_P ? cn_b : cr_b, owner);
                    pairs[lane] = pc[(p3 * CW_SL + jj) * E_P + (lane < E_P ? lane : lane - E_P)];
                }
                __syncwarp();
                // the frontier below: this level's row cleared, the drawn product's children into theirs
                for (int t = l + 1 + lane; t < L; t += 32) {
                    const int rw = rows_s[t];
                    long f = fr_s[t];
                    if (rw == row) f = -1;
                    for (int e = 0; e < E_P; ++e)
                        if (pairs[e] > 0 && pairs[E_P + e] >= 0 && rw == pairs[E_P + e]) f = pairs[e];
                    fr_s[t] = f;
                }
                if (rank == 0 && lane == 0) {
                    node_samples[row * B + b] = -1;
                    for (int e = 0; e < E_P; ++e)
                        if (pairs[e] > 0 && pairs[E_P + e] >= 0) node_samples[pairs[E_P + e] * B + b] = pairs[e];
                }
            }
            if (rank == 0 && warp == NCW) {               // (rank 0's first leaf warp: the leaf's candidate)
                const long pl = has_place ? place_b[2 * par] : -2;
                int cstar;
                if (pl != -2) {
                    cstar = pl < 0 ? 0 : (int)pl;
                } else if (sstar < K) {
                    cstar = sstar;
                } else {
                    float cv = NEG;
                    int ck = 0x7fffffff;
                    for (int c = K + lane; c < C; c += 32) {
                        const float vc = lq_s[c] == NEG ? NEG : lq_s[c] + gumbel(seed, key + 2, (uint64_t)c);
                        if (vc > cv || (vc == cv && c < ck)) { cv = vc; ck = c; }
                    }
                    warp_argmax(cv, ck);
                    cstar = ck == 0x7fffffff ? K : ck;
                }
                if (lane == 0) reinterpret_cast<int*>(q[NI + 12])[b] = cstar;
            }
        } else if (warp == 0) {
            for (int t = l + 1 + lane; t < L; t += 32)
                if (rows_s[t] == row) fr_s[t] = -1;
            if (rank == 0 && lane == 0) node_samples[row * B + b] = -1;
        }
        __syncthreads();
        CW_STAMP(l, 8, 0);
    }
    cluster.sync();                                       // (no CTA leaves while a peer may read its shared memory)
#ifdef WALK_PROF
    if (blockIdx.x == 0 && tid == 0) { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); g_walk_prof[63 * 16 + 1] = t; }
#endif
}

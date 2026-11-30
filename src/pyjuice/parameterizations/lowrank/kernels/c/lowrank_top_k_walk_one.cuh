// pyjuice: the ONE-ROUND cluster walk (`walk_tables`' kind 3) -- `tk_walk_cluster_kernel`'s walk
// (`lowrank_top_k_walk_cluster.cuh`: a cluster of CL CTAs a sample, CTA rank k the children [64 k, 64 k + 64), a
// level's operands that no draw decides copied in during the level before), its levels' draws made of ONE exchange
// between the cluster's CTAs instead of two.
//
// The two-round walk draws a level's slot from the cluster's sums: every CTA's shares of each slot's Z and U over its
// slice and its best child given the slot into the slot's owner (a cluster barrier), the owners' scores and best slots
// into every CTA (a second barrier), every CTA their argmax. MEASURED (the Codpula head, 2 samples, 7.5 us a level):
// the exchange 3.3 us of it (its two barriers 1.9), the shares 1.2-1.4.
//
// UNCONDITIONAL (here; the children's values not read: a slot's U its Z, its weight the leaf's alone), the slot is every
// CTA's own -- argmax_s log w_s + g_s, the same weights, noise and bits in every CTA, no sums -- and the exchange only its
// best child: each CTA's two drawing warps (a child a lane) their best (value, child) given the slot -- the two-round
// walk's values, base + G_s + g_j -- written into every CTA's shared memory by `st.async`, the bytes counted on the
// receiver's mbarrier; the receivers wait for the level's phase and take the largest (the smaller child on a tie). The
// draws are the two-round walk's to the bit.
//
// CONDITIONAL, a level whose leaf token is observed: its slot fixed, the same exchange of the best child (base + G_s +
// c + g_j: the two-round walk's draws to the bit). A level whose token is missing draws (s, j) in proportion to
// q_s W_ij E_sj exp(c_j) -- q_s = w_s / Z_s the slots' weights over their sums, the FORWARD's (`tk_lat_zh_kernel`'s q,
// fp32: the latency mode's stack, which keeps them; each slot's times exp(its G row's max), E16's shift, taken out
// here; one per-node reference in all of them, which no argmax sees) -- as pairs (slot, CTA) then a child: every CTA k
// its slots' shares of U over its slice, u_sk (the two-round walk's shares but Z's), and its best child given each slot
// (Gumbel-max of base + G_s + c + g_j); v_sk = log q_s + log u_sk + g_sk (noise of its own a (slot, CTA)); the CTA's
// largest v_sk, its slot and that slot's best child pushed; the receivers' largest (s, k) is drawn in proportion to
// q_s u_sk (Gumbel-max over the pairs), the child within it in proportion to W_ij E_sj exp(c_j) over the slice (its
// own noise, apart from the pairs'): together in proportion to the joint. The same distribution as the two-round
// walk's draws, not its draws (another noise; q's sums the forward's fp16 MMAs -- MEASURED, top_k 64, G of scale 1.5:
// log q within 0.01 of float64's, 0.002 the median node's spread over its slots).
//
// A level's results by its parity (two buffers, two mbarriers: a phase a level). EVERY level exchanges -- one that draws
// nothing (its node off the level's vector) pushes no child --, so no CTA gets two levels ahead of another: a level's
// push waits for every CTA's push of the level before, and a peer's buffers of a level (its results, its children's
// tables, read in the level after their copy was issued) are not written again until every CTA is past it. G's slice
// by the level's parity too (the drawing warps read it while the next level's is copied in).

constexpr int C1_DW = 2;                    // the drawing warps (the slice's 64 children, a lane each)
constexpr int C1_JB = 10;                   // a pushed draw's child bits: (slot << C1_JB) | child
static_assert(CW_MAXCL * CW_SL <= (1 << C1_JB), "the one-round walk: a child in C1_JB bits");
constexpr int C1_QT = 128;                  // the forward's q: its nodes a tile (`tk_lat_zh_kernel`'s TM; NW = 8 warps
constexpr int C1_QS8 = 8;                   //   of 16 rows), its slot tiles (NS8: top_k 64, the 65th slot in Q2)
static_assert(CW_NWARP % C1_DW == 0, "the one-round walk: the warps' bests shared out among the drawing warps");

// the shared memory's regions, in 4-B words, each 16-B aligned (`cluster_serves` sizes it alike)
struct Cw1Layout {
    int Bs, Gs, Ds, lvr, eid, cn, cr, ids, lp, place, nm, gmc, gms, gsk, cv, cg, xres, mbar, qrow, wres, a, u, lq, sc;
    int redC, redL, rows, fr, misc, total;
};

__host__ __device__ inline Cw1Layout cw1_layout(const CwDims& d) {
    Cw1Layout y;
    int o = 0;
#define C1_TAKE(f, n) { y.f = o; o += cw_r4(n); }
    C1_TAKE(Bs, d.maxR * CW_SL)                 // [maxR][SL] B's slice
    C1_TAKE(Gs, 2 * d.maxS * CW_GST)            // [2][maxS][GST] G's slice, a level's at its parity
    C1_TAKE(Ds, d.maxRe * d.maxDS)              // [re][Kl + 1] the leaf's D
    C1_TAKE(lvr, 4 * CW_LVW * 2)                // [4][48] int64: the levels' table rows, a ring
    C1_TAKE(eid, 3 * CW_SL * 2)                 // [3][SL] int64 the slice's element ids
    C1_TAKE(cn, 3 * CW_SL * d.E_P * 2)          // [3][SL][E_P] int64 their products' children
    C1_TAKE(cr, 3 * CW_SL * d.E_P * 2)          //   and those children's rows
    C1_TAKE(ids, 2 * d.maxC * 2)                // [2][maxC] int64 the candidates' tokens
    C1_TAKE(lp, 2 * d.maxC)                     // [2][maxC] their evidence
    C1_TAKE(place, 2 * 2 * 2)                   // [2][2] int64 the forward's place of the leaf's token (padded)
    C1_TAKE(nm, 2 * d.E_P * CW_SL)              // [2][E_P][SL] the products' children's node values
    C1_TAKE(gmc, 2 * CW_SL)                     // [2][SL] the children's Gumbel noise (key + 1)
    C1_TAKE(gms, 2 * d.maxS)                    // [2][maxS] the slots' (key)
    C1_TAKE(gsk, 2 * d.maxS)                    // [2][maxS] the (slot, this CTA) pairs' (conditional: key + 2)
    C1_TAKE(cv, 4 * CW_SL)                      // [SL] float4 a child's (w = exp(base - mb), w exp(c - mc), base, c)
    C1_TAKE(cg, 2 * CW_SL)                      // [SL] float2 (its Gumbel, whether a child)
    C1_TAKE(xres, 2 * d.CL * C1_DW * 2)         // [2][CL][DW] float2 every CTA's drawing warps' (value, child)
    C1_TAKE(mbar, 2 * 2)                        // [2] uint64 their mbarriers, a level's at its parity
    C1_TAKE(qrow, d.maxS)                       // log q of the drawn node's slots (conditional, missing token)
    C1_TAKE(wres, 4 * CW_NWARP)                 // [NWARP] float4 each warp's best slot of the slice (v, s, j)
    C1_TAKE(a, d.maxR)                          // A_i
    C1_TAKE(u, d.maxRe)                         // U_i
    C1_TAKE(lq, d.maxC)                         // log P(c | i)
    C1_TAKE(sc, d.maxS)                         // the slots' log-weights
    C1_TAKE(redC, 32) C1_TAKE(redL, 32)
    C1_TAKE(rows, d.L)                          // [L] int32 the levels' frontier rows
    C1_TAKE(fr, 2 * d.L)                        // [L] int64 the frontier at them (this sample's)
    C1_TAKE(misc, 4 * d.E_P)                    // [2 E_P] int64 the drawn child's product's children, rows
#undef C1_TAKE
    y.total = o;
    return y;
}

__device__ __forceinline__ unsigned c1_mapa(unsigned a, int rank) {
    unsigned r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
    return r;
}
// (8 bytes into a peer's shared memory, counted on its mbarrier: complete_tx, release at the cluster's scope)
__device__ __forceinline__ void c1_st_async2(unsigned raddr, float2 v, unsigned rmbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                 :: "r"(raddr), "f"(v.x), "f"(v.y), "r"(rmbar) : "memory");
}
__device__ __forceinline__ void c1_mb_init(uint64_t* m, int n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(cw_sa(m)), "r"(n) : "memory");
}
__device__ __forceinline__ void c1_mb_expect(uint64_t* m, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(cw_sa(m)), "r"(bytes) : "memory");
}
// (the phase of `parity` complete: its bytes landed, acquire at the cluster's scope)
__device__ __forceinline__ void c1_mb_wait(uint64_t* m, int parity) {
    asm volatile("{\n .reg .pred p;\n C1W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra C1W;\n}" :: "r"(cw_sa(m)), "r"(parity) : "memory");
}

// the slot an unconditional level draws: argmax_s log w_s + g_s, a slot without weight NEG (the larger, the smaller
// slot on a tie: the two-round walk's owners' and their argmax's rule) -- a warp's, its lanes over the slots
__device__ __forceinline__ int c1_slot(const float* sc, const float* gs, int S, int lane) {
    float v = NEG;
    int s = 0x7fffffff;
    for (int t = lane; t < S; t += 32) {
        const float w = sc[t];
        const float x = w == NEG ? NEG : w + gs[t];
        if (x > v || (x == v && t < s)) { v = x; s = t; }
    }
    warp_argmax(v, s);
    return (s < 0 || s >= S) ? 0 : s;                       // (no slot with mass: none on a path)
}

// grid (B CL), clusters of CL (`cudaLaunchAttributeClusterDimension`); warps [0, NCW) the children's, the rest
// (ceil(max(C, re) / 32)) the leaf's; warps [0, DW) draw, the rest issue the next level's copies
template <bool COND>
__global__ void __launch_bounds__(CW_NT, 1) tk_walk1_kernel(
        const long* __restrict__ lvi, const long* __restrict__ lvp, int L, long* node_samples,
        const float* __restrict__ node_mars, int B, int ev_mapped, int nvars, int C, const int* __restrict__ seed_ptr,
        int has_place, int CL, int NCW, CwDims dims) {
    extern __shared__ __align__(16) float sm[];
    // (the evidence's addresses: the tables' header row, after the levels' -- `walk_tables`)
    const long* hdr = lvp + (long)L * NI;
    const long* ids = reinterpret_cast<const long*>(hdr[0]);
    const float* lp = reinterpret_cast<const float*>(hdr[1]);
    const long* emap = reinterpret_cast<const long*>(hdr[2]);
    const Cw1Layout Y = cw1_layout(dims);
    const int E_P = dims.E_P, maxC = dims.maxC, maxS = dims.maxS;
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
    float* gsk = sm + Y.gsk;
    float4* cv4 = reinterpret_cast<float4*>(sm + Y.cv);
    float2* cg2 = reinterpret_cast<float2*>(sm + Y.cg);
    float2* xres = reinterpret_cast<float2*>(sm + Y.xres);
    uint64_t* mbar = reinterpret_cast<uint64_t*>(sm + Y.mbar);
    float* qrow = sm + Y.qrow;
    float4* wres = reinterpret_cast<float4*>(sm + Y.wres);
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
    // (the issuers of the next level's copies: the warps past the drawing ones)
    const int it0 = C1_DW * 32, nit = CW_NT - it0, me_i = tid - it0;
    const long b = blockIdx.x / CL;
    const long xr = emap != nullptr ? emap[b] : b;
    const long er = ev_mapped ? xr : b;
    const uint64_t seed = (uint64_t)(uint32_t)seed_ptr[0];
    const int j0 = rank * CW_SL;
    auto lvq = [&](int l) { return lvr + (l & 3) * CW_LVW; };
    auto slice = [&](const long* q) { return max(0, min(CW_SL, (int)q[3] - j0)); };
    auto keyof = [&](int l) { return ((uint64_t)b * (uint64_t)L + (uint64_t)l) * 4u; };

    // ---- the copies (`tk_walk_cluster_kernel`'s; G's slice at the level's parity), each by threads `me` of `nt`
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
        float* gdst = Gs + (l & 1) * maxS * CW_GST;
        for (int k = me; k < nbg + nd; k += nt) {
            if (k >= nbg) {
                const int m = k - nbg;
                if (d16) cw_cp16(Ds + 4 * m, dsrc + 4 * m);
                else cw_cp4(Ds + m, dsrc + (m / DS) * q[22] + (m % DS) * q[23], true);
                continue;
            }
            const int rw = k / q4, c4 = k - rw * q4;
            if (rw < r) cw_cp16(Bs + rw * CW_SL + 4 * c4, bsrc + rw * q[13] + 4 * c4);
            else cw_cp16(gdst + (rw - r) * CW_GST + 4 * c4, gsrc + (rw - r) * q[16] + 4 * c4);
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
    // (a level's draws' noise: its children's, its slots' -- and, conditioning, its (slot, CTA) pairs': key + 2, the
    // leaf's candidates' key, past their indices -- C <= 512 --; key + 3 the leaves' own draws', `tk_leaf_draw_kernel`)
    auto make_gumbels = [&](int l, int me, int nt) {
        if (l >= L) return;
        const long* q = lvq(l);
        const int sl = slice(q), S = (int)q[8] + 1;
        const uint64_t key = keyof(l);
        for (int k = me; k < sl + (COND ? 2 : 1) * S; k += nt) {
            if (k < sl) gmc[(l & 1) * CW_SL + k] = gumbel(seed, key + 1, (uint64_t)(j0 + k));
            else if (k < sl + S) gms[(l & 1) * maxS + (k - sl)] = gumbel(seed, key, (uint64_t)(k - sl));
            else gsk[(l & 1) * maxS + (k - sl - S)] =
                gumbel(seed, key + 2, 0x10000ull + (uint64_t)(k - sl - S) * CW_MAXCL + (uint64_t)rank);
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

    // ---- the prologue: three levels' table rows, the frontier at the walk's rows, level 0's copies and noise; the
    // results' mbarriers (made before the cluster's first barrier: a peer pushes onto them after it)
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
    if (tid == 0) {
        c1_mb_init(&mbar[0], 1);
        c1_mb_init(&mbar[1], 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster.sync();                                       // (every CTA of the cluster running, its mbarriers made:
                                                          // then its peers push into its shared memory)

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
        // seen at the barrier); the next levels' tables; the level's phase of its mbarrier: every CTA's drawing
        // warps' bytes
        // (conditioning, the leaf's token missing -- every CTA alike: the cluster's sample --: the forward's q of node
        // i, its 64 slots in `tk_lat_zh_kernel`'s threads' order -- warp block (sample, tile, warp), row g and half of it
        // --, slots 2t, 2t + 1 a float4's pair, the rest slot in Q2; loaded by 33 of the children's spare threads)
        const long plv = has_place ? place_b[2 * par] : -2;
        const bool joint = COND && live && plv == -2;
        bool okj = false;
        float a_reg = 0.f, th = NEG, u_reg = 0.f;
        float2 q_reg = make_float2(0.f, 0.f), sh_reg = make_float2(0.f, 0.f);
        long sp = 0;
        const int qt = ct - 4 * 32;                       // (warp 4's lanes and one more: no other load of theirs)
        if (isC) {
            okj = live && ct < sl && eid_b[p3 * CW_SL + ct] >= 0;
            if (live && ct < r) a_reg = reinterpret_cast<const float*>(q[NI + 0])[xr * q[9] + i * q[10] + ct * q[11]];
            if (okj) th = reinterpret_cast<const float*>(q[NI + 5])[i * N + j0 + ct];
            if (joint && qt >= 0 && qt <= 32) {
                const float* esh = reinterpret_cast<const float*>(q[NI + 15]) + xr * S;    // (E16's shifts, the slots')
                const long wb = ((long)b * (Mn / C1_QT) + i / C1_QT) * 8 + (i % C1_QT) / 16;
                const int g = (int)(i % 8), half = (int)((i % 16) / 8);
                if (qt < 32) {
                    const float4 v4 = reinterpret_cast<const float4*>(q[NI + 13])[(wb * C1_QS8 + qt / 4) * 32 + g * 4 + qt % 4];
                    q_reg = half ? make_float2(v4.z, v4.w) : make_float2(v4.x, v4.y);
                    sh_reg = make_float2(esh[2 * qt], esh[2 * qt + 1]);
                } else {
                    const float2 v2 = reinterpret_cast<const float2*>(q[NI + 14])[wb * 32 + g * 4];
                    q_reg.x = half ? v2.y : v2.x;
                    sh_reg.x = esh[2 * 32];
                }
            }
        } else {
            if (live && lt < re) u_reg = reinterpret_cast<const float*>(q[NI + 3])[xr * q[18] + i * q[19] + lt * q[20]];
            if (live && lt < C) sp = reinterpret_cast<const long*>(q[NI + 7])[i];
        }
        cw_wait();
        if (isC) { issue_lv(l + 3); issue_small(l + 1, ct, nC); } else issue_leafsmall(l + 1, lt, nL);
        cw_commit();
        prefetch(l + 2);
        if (isC) { if (live && ct < r) a_s[ct] = a_reg; } else { if (live && lt < re) u_s[lt] = u_reg; }
        if (joint && qt >= 0 && qt < 32) {
            qrow[2 * qt] = q_reg.x > 0.f ? __logf(q_reg.x) - sh_reg.x : NEG;
            qrow[2 * qt + 1] = q_reg.y > 0.f ? __logf(q_reg.y) - sh_reg.y : NEG;
        } else if (joint && qt == 32) {
            qrow[2 * 32] = q_reg.x > 0.f ? __logf(q_reg.x) - sh_reg.x : NEG;
        }
        if (tid == 0) c1_mb_expect(&mbar[par], CL * C1_DW * 8);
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
        CW_STAMP(l, 10, 0);
        __syncthreads();                                  // (the children's values, the slots' log-weights)
        CW_STAMP(l, 3, 0);
        CW_STAMP(l, 9, nC);

        // ---- the level's draw (where it draws: `live`), the CTA's best (slot, child) into every CTA -- unconditionally
        // the slot every CTA's own; conditioning, the token observed its slot, missing the CTA's best pair (slot, CTA)
        if (joint) {
            // every thread, eight a slot: the slot's share of U over the slice (log, at its shifts: mg its G's largest
            // over the children of mass) and its best child given the slot (the two-round walk's shares and values);
            // its pair's value v_sk = log q_s + log u_sk + g_sk; each warp's best slot (the larger, the smaller slot on a
            // tie) into `wres`
            const int q8 = tid & (CW_TS - 1);
            const float mb = redC[8], mc = redC[9];
            float wv = NEG;
            int ws = 0x7fffffff, wj = 0x7fffffff;
            for (int s0 = 0; s0 < S; s0 += CW_NT / CW_TS) {
                const int s = s0 + tid / CW_TS;
                const bool vs = s < S;
                const float* gr = Gs + (par * maxS + (vs ? s : 0)) * CW_GST;
                float gv[CW_SL / CW_TS];
                float mg = NEG;
                #pragma unroll
                for (int t = 0; t < CW_SL / CW_TS; ++t) {
                    const int jj = q8 + CW_TS * t;
                    gv[t] = gr[jj];
                    mg = cv4[jj].x > 0.f ? fmaxf(mg, gv[t]) : mg;
                }
                mg = cw_gmax(mg, CW_TS);
                float u = 0.f, bv = NEG;
                int bk = 0x7fffffff;
                #pragma unroll
                for (int t = 0; t < CW_SL / CW_TS; ++t) {
                    const int jj = q8 + CW_TS * t;
                    const float4 c4 = cv4[jj];
                    const float2 c2 = cg2[jj];
                    const float e = c4.x > 0.f ? __expf(gv[t] - mg) : 0.f;
                    u = fmaf(e, c4.y, u);
                    const float v = (c4.z + gv[t] + c4.w) + c2.x;
                    const bool take = c2.y != 0.f && (v > bv || bk == 0x7fffffff);
                    bv = take ? v : bv;
                    bk = take ? j0 + jj : bk;
                }
                u = cw_gsum(u, CW_TS);
                cw_gargmax(bv, bk, CW_TS);
                const float lqs = vs ? qrow[s] : NEG;
                const float vsk = (vs && u > 0.f && lqs != NEG && bk != 0x7fffffff)
                                  ? (lqs + (__logf(u) + ((mg + mb) + mc))) + gsk[par * maxS + s] : NEG;
                if (vs && (vsk > wv || (vsk == wv && s < ws))) { wv = vsk; ws = s; wj = bk; }
            }
            #pragma unroll
            for (int o = CW_TS; o < 32; o <<= 1) {        // (the warp's slot groups: lanes 0, 8, 16, 24 alike in each)
                const float v2 = __shfl_xor_sync(0xffffffffu, wv, o);
                const int s2 = __shfl_xor_sync(0xffffffffu, ws, o);
                const int j2 = __shfl_xor_sync(0xffffffffu, wj, o);
                if (v2 > wv || (v2 == wv && s2 < ws)) { wv = v2; ws = s2; wj = j2; }
            }
            if (lane == 0) wres[warp] = make_float4(wv, __int_as_float(ws), __int_as_float(wj), 0.f);
            __syncthreads();
            CW_STAMP(l, 5, 0);
        }
        if (warp >= C1_DW) {
            // ---- the issuers: the next level's copies and noise (G's slice at its parity: this level's still read)
            issue_bulk(l + 1, me_i, nit);
            issue_NM(l + 1, me_i, nit);
            cw_commit();
            make_gumbels(l + 1, me_i, nit);
        } else {
            // ---- the drawing warps: their best (value, (slot << JB) | child) into every CTA -- the pair's (half the
            // warps' bests each), else the slot's best child (the two-round walk's values: base + G_s [+ c] + its
            // noise, a child of the slice taken over one that is not)
            float v = NEG;
            int k = 0x7fffffff;
            if (joint) {
                if (lane < CW_NWARP / C1_DW) {
                    const float4 o = wres[warp * (CW_NWARP / C1_DW) + lane];
                    const int so = __float_as_int(o.y), jo = __float_as_int(o.z);
                    if (so != 0x7fffffff && jo != 0x7fffffff) { v = o.x; k = (so << C1_JB) | jo; }
                }
            } else if (live) {
                const int sstar = COND ? (plv < 0 ? 0 : (plv > K ? K : (int)plv))
                                       : c1_slot(sc_s, gms + par * maxS, S, lane);
                CW_STAMP(l, 5, 0);
                const int jj = tid;
                const float2 c2 = cg2[jj];
                if (c2.y != 0.f) {
                    v = (cv4[jj].z + Gs[(par * maxS + sstar) * CW_GST + jj] + (COND ? cv4[jj].w : 0.f)) + c2.x;
                    k = (sstar << C1_JB) | (j0 + jj);
                }
            }
            warp_argmax(v, k);
            CW_STAMP(l, 6, 0);
            if (lane < CL)
                c1_st_async2(c1_mapa(cw_sa(xres + (par * CL + rank) * C1_DW + warp), lane),
                             make_float2(v, __int_as_float(k)), c1_mapa(cw_sa(mbar + par), lane));
        }
        CW_STAMP(l, 4, 0);
        // (the drawn (slot, child): the largest of every CTA's drawing warps' pushes -- the smaller (slot, child) on a
        // tie --, after the level's phase; none with mass: slot 0, child 0 -- none on a path)
        auto drawn = [&](int& ss, int& js) {
            c1_mb_wait(&mbar[par], (l >> 1) & 1);
            float v = NEG;
            int k = 0x7fffffff;
            if (lane < CL * C1_DW) { const float2 o = xres[par * CL * C1_DW + lane]; v = o.x; k = __float_as_int(o.y); }
            warp_argmax(v, k);
            const int sx = k >> C1_JB, jx = k & ((1 << C1_JB) - 1);
            ss = (k == 0x7fffffff || sx > K) ? 0 : sx;
            js = (k == 0x7fffffff || jx >= N) ? 0 : jx;
        };
        if (warp == 0) {
            if (live) {
                // ---- the drawn child's product's children (the child's CTA's tables), the frontier; rank 0 the
                // frontier's rows in memory
                int ss, js;
                drawn(ss, js);
                CW_STAMP(l, 7, 0);
                const int owner = js / CW_SL, jo = js - owner * CW_SL;
                if (lane < 2 * E_P) {
                    const long* pc = cluster.map_shared_rank(lane < E_P ? cn_b : cr_b, owner);
                    pairs[lane] = pc[(p3 * CW_SL + jo) * E_P + (lane < E_P ? lane : lane - E_P)];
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
            } else {
                c1_mb_wait(&mbar[par], (l >> 1) & 1);
                CW_STAMP(l, 7, 0);
                for (int t = l + 1 + lane; t < L; t += 32)
                    if (rows_s[t] == row) fr_s[t] = -1;
                if (rank == 0 && lane == 0) node_samples[row * B + b] = -1;
            }
        }
        if (live && rank == 0 && warp == NCW) {           // (rank 0's first leaf warp: the leaf's candidate within the
            int sstar = 0;                                //  drawn slot)
            if (joint) {
                int js;
                drawn(sstar, js);
            } else if (!COND) {
                sstar = c1_slot(sc_s, gms + par * maxS, S, lane);
            }
            const long pl = plv;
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
        __syncthreads();
        CW_STAMP(l, 8, 0);
    }
    cluster.sync();                                       // (no CTA leaves while a peer may read its shared memory)
#ifdef WALK_PROF
    if (blockIdx.x == 0 && tid == 0) { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); g_walk_prof[63 * 16 + 1] = t; }
#endif
}

// pyjuice: the LATENCY mode of a stack's forward (`TopKStackPlan`, `lowrank/top_k_stack.py`): the small batches'.
//
// A sum position's value is, for a node i and a sample b (its row of tensors e),
//
//     v_i = log sum_s q_is U_is (masked: q_is = w_is / Z_is, every slot)    v_i = log U_i / Z_i (observed: its slot)
//
//     Z_is = sum_j W_ij E_sj      U_is = sum_j W_ij E_sj exp(c_j)           W_ij = theta_ij exp(A_i . B_j)
//
// Z (and W's reference, the rows' largest logits) reads the tensors alone, U the children's values c_j too: the
// chain. The throughput mode (`tk_sk_kernel`) makes both a position at once, its tiles' 16 chunks shared out among a
// few CTAs that fold their partials in turn -- ~26 us a position at 2 samples, latency all of it. Here:
//
// * OFF the chain, one launch for every position (`tk_lat_zh_kernel`, after the leaf's forward: an observed sample's
//   slot is its token's place): each (position, sample, tile)'s Z, its 16 chunks in one pass -- masked: every slot, by
//   the fp16 MMAs of W and E the throughput mode takes (E16, W times 2^W_OFF at a reference raised as the chunks come,
//   the throughput mode's lazy rule: `exp_tile`), the rest slot by fp32 sums, and EACH CHUNK'S REFERENCE kept (R), so
//   that the chain's W of a chunk is made of the same fp16 operands to the bit -- U and Z alike rounded (MEASURED,
//   every token masked, each likelihood 1: Z's W at another reference than U's, the log-likelihoods' error 5e-5
//   against 1e-6); observed: its slot by fp32 sums (W at a lazy reference: fp32 sums alike either way) -- and the
//   reference (h, log2) the sums end at. What the chain reads of it, in the chain step's threads' order (a warp's
//   lanes side by side: whole lines a load) -- the slots' weights over their sums q = exp(logw) / Z (masked: every
//   slot; observed: 1 / Z) and A's fp16 fragments. MEASURED (the Codpula head, b 2: a position 12.0 us -> 6.4, with
//   the shares' sum one round of loads and the trigger at the start): read where they are kept -- Z and logw after
//   the wait in 32-byte runs (half the L2's rate), A's fp32 rows before it by each of the 16 chunks -- those loads
//   were most of a position.
// * ON the chain, one launch a position (`tk_lat_step_kernel`, PDL: the launch after it may start at once, its wait
//   this whole grid's), a CTA a (chunk of 64 children, tile of 128 nodes, sample): before the wait for the position
//   below, W of its chunk (the logits' MMAs) at the chunk's reference (masked: R; observed: h), its q, its children's
//   places; after it, its children's values (shifted by their largest in the chunk: no position-wide maximum),
//   W exp(c) -- masked: in fp16 into the slots' MMAs, as the throughput mode makes U --, and at once its share of the
//   value's sum, R_i = sum_s q_is U_is (Z complete: off the chain; U at the chunk's reference, times 2^(R - h)) -- one
//   float a node. The tile's last CTA (a count) adds its 16 shares (their shifts to the largest, in the chunks'
//   order: no atomics on values) into the values.
//
// The same operands and roundings as the throughput mode's (the fp16 factors, W and W exp(c) as fp16 MMA operands for
// the masked slots, fp32 sums elsewhere); the sums reassociated (U a chunk at a time, each chunk's children shifted by
// its own largest; exp(logw) U / Z as q U). Every sample's own work items (a sample a CTA: no tile shared by the
// samples reading a row).

// a position's slot sums off the chain: each reader's operands (`TopKStackPlan`)
struct LatZh {
    const float* A; long sA; const __half* BP; const __half* E16; const uint2* LTh; const float* logw;
    float* h;                          // [B, M] the sums' reference (log2)
    float* R;                          // [B, N / TN, M] masked: each chunk's W's reference (log2)
    // (the chain step's operands in its threads' order, a warp's 32 lanes side by side -- whole lines a load: per (sample,
    // tile, warp) block wb) the slots' weights over their sums q_s = exp(logw_s) / Z_s (0 where Z_s is), float4 [wb][sn]
    // [lane] = q of (row g: slots 8 sn + 2t, +1; row g + 8: the same); the rest slot's (masked) or the sample's slot's
    // 1 / Z (observed), float2 [wb][lane] = (row g, row g + 8); A's fp16 fragments, uint4 [wb][ks][lane]
    float4* Q4; float2* Q2; uint4* AF;
    int r, M, N, S, t;                 // t: its leaf's place among the layer's (`wrow`, `slot32` rows)
};

// (masked or observed, a sample's: its row of the slot weights, -1 where observed; its slot where observed)
__device__ __forceinline__ void lat_kind(const int* wrow, const int* slot32, int t, int B, int b, int& wr, int& sl) {
    wr = wrow[(long)t * B + b];
    sl = wr >= 0 ? 0 : slot32[(long)t * B + b];
}

// the stage's segments: the B chunk [KP][BROW] fp16, then E16's rows -- every slot's (masked) or the sample's own slot's
// (observed, row 0) -- of the chunk's 64 children
template <int KP>
__device__ __forceinline__ void lat_load(unsigned bs, const __half* BP, const __half* E16, int e, int S, int N, int j0,
                                         bool masked, int sl, int tid) {
    constexpr int NB = KP * (TN / 8);
    const int nseg = NB + (masked ? (8 * NS8 + 1) : 1) * (TN / 8);
    for (int q = tid; q < nseg; q += NW * 32) {
        if (q < NB) {
            const int k = q / (TN / 8), s = q % (TN / 8);
            cp16(bs + (k * BROW + s * 8) * 2, BP + ((long)e * KP + k) * N + j0 + s * 8);
        } else {
            const int qq = q - NB, row = qq / (TN / 8), s = qq % (TN / 8);
            cp16(bs + KP * BROW * 2 + (row * BROW + s * 8) * 2,
                 E16 + ((long)e * S + (masked ? row : sl)) * N + j0 + s * 8);
        }
    }
    cp_commit();
}

// grid (M / TM tiles, B samples, readers): a CTA a tile of a sample's position, its 16 chunks in turn
template <int NK>
__global__ void __launch_bounds__(NW * 32) tk_lat_zh_kernel(const LatZh* __restrict__ readers,
                                                            const int* __restrict__ wrow, const int* __restrict__ slot32,
                                                            const int* __restrict__ emap, int B) {
    extern __shared__ __align__(128) unsigned char smem[];
    using G = MaskedGeo<NK>;
    constexpr int KP = G::KP;
    const LatZh a = readers[blockIdx.z];
    const int x = blockIdx.x, b = blockIdx.y;
    const int e = emap != nullptr ? emap[b] : b;
    int wr, sl;
    lat_kind(wrow, slot32, a.t, B, b, wr, sl);
    const bool masked = wr >= 0;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int N = a.N, nchunks = N / TN;
    const int node0 = x * TM + warp * 16 + g, node1 = node0 + 8;

    unsigned af[NK][4];
    a_frags<NK>(af, a.A + (long)e * a.sA + (long)node0 * a.r, a.r, t);
    const long wb = ((long)b * (a.M / TM) + x) * NW + warp;
    #pragma unroll
    for (int ks = 0; ks < NK; ++ks) a.AF[(wb * NK + ks) * 32 + lane] = make_uint4(af[ks][0], af[ks][1], af[ks][2], af[ks][3]);
    const uint2* ltp = a.LTh + ((long)(x * NW + warp) * nchunks * 8) * 32 + lane;
    uint2 lt[8];
    const unsigned hoff = (((lane & 7) + ((lane >> 4) << 3)) * BROW + ((lane >> 3) & 1) * 8) * 2;

    float m0 = NEG, m1 = NEG, zr0 = 0.f, zr1 = 0.f;
    float* const rk = a.R + (long)b * nchunks * a.M + node0;    // (masked: chunk jc's reference of node0 at jc * M)
    lat_load<KP>(smem_u32(smem), a.BP, a.E16, e, a.S, N, 0, masked, sl, tid);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) lt[nt] = __ldg(ltp + nt * 32);
    float Zc[NS8][4];
    #pragma unroll
    for (int sn = 0; sn < NS8; ++sn)
        #pragma unroll
        for (int k = 0; k < 4; ++k) Zc[sn][k] = 0.f;
    for (int jc = 0; jc < nchunks; ++jc) {
        const int st = jc & 1;
        const bool more = jc + 1 < nchunks;
        cp_wait<0>();
        __syncthreads();                     // (this chunk's stage complete; the other free: every warp past the last)
        if (more)
            lat_load<KP>(smem_u32(smem + (st ^ 1) * G::STAGE), a.BP, a.E16, e, a.S, N, (jc + 1) * TN, masked, sl, tid);
        const unsigned char* p = smem + st * G::STAGE;
        const __half* Hs = reinterpret_cast<const __half*>(p + G::B_BYTES);
        float Sx[8][4];
        logits<NK>(Sx, af, reinterpret_cast<const __half*>(p), lt, lane);
        if (more) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) lt[nt] = __ldg(ltp + ((jc + 1) * 8 + nt) * 32);
        }
        if (masked) {
            // (W at a reference raised as the chunks come -- the throughput mode's rule: below 2^(W_OFF + W_LAZY),
            // fp16's range -- the sums so far moved with it; the chunk's reference kept: the chain step's W the same)
            exp_tile(Sx, m0, m1, [&](float a0, float a1) {
                #pragma unroll
                for (int sn = 0; sn < NS8; ++sn) {
                    Zc[sn][0] *= a0; Zc[sn][1] *= a0; Zc[sn][2] *= a1; Zc[sn][3] *= a1;
                }
                zr0 *= a0; zr1 *= a1;
            }, W_OFF, W_LAZY);
            if (t == 0) {
                rk[(long)jc * a.M] = m0;
                rk[(long)jc * a.M + 8] = m1;
            }
            const __half* Rs = Hs + 8 * NS8 * BROW;
            const unsigned hb = smem_u32(Hs) + hoff;
            #pragma unroll
            for (int ks = 0; ks < TN / 16; ++ks) {
                const float (&w0)[4] = Sx[2 * ks], (&w1)[4] = Sx[2 * ks + 1];
                const unsigned az[4] = {sat_h2(w0[0], w0[1]), sat_h2(w0[2], w0[3]), sat_h2(w1[0], w1[1]),
                                        sat_h2(w1[2], w1[3])};
                #pragma unroll
                for (int q = 0; q < NS8 / 2; ++q) {
                    unsigned bf[4];
                    ldsm4(bf, hb + (q * 16 * BROW + ks * 16) * 2);
                    mma_f16(Zc[2 * q], az, bf[0], bf[1]);
                    mma_f16(Zc[2 * q + 1], az, bf[2], bf[3]);
                }
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int nt = 2 * ks + hh;
                    const float2 rr = __half22float2(*reinterpret_cast<const __half2*>(Rs + nt * 8 + 2 * t));
                    zr0 += Sx[nt][0] * rr.x + Sx[nt][1] * rr.y;
                    zr1 += Sx[nt][2] * rr.x + Sx[nt][3] * rr.y;
                }
            }
        } else {
            exp_tile(Sx, m0, m1, [&](float a0, float a1) { zr0 *= a0; zr1 *= a1; });     // (fp32: lazy 8, no offset)
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const float2 rr = __half22float2(*reinterpret_cast<const __half2*>(Hs + nt * 8 + 2 * t));
                zr0 += Sx[nt][0] * rr.x + Sx[nt][1] * rr.y;
                zr1 += Sx[nt][2] * rr.x + Sx[nt][3] * rr.y;
            }
        }
    }
    zr0 = quad_sum(zr0); zr1 = quad_sum(zr1);
    // (fast math: a sum below 2^-126 is 0 -- q at most 2^126, logw <= 0)
    if (masked) {
        const float* lw0 = a.logw + ((long)wr * a.M + node0) * SP;
        const float* lw1 = lw0 + 8L * SP;
        #pragma unroll
        for (int sn = 0; sn < NS8; ++sn) {
            const float2 wa = __ldg(reinterpret_cast<const float2*>(lw0 + sn * 8 + 2 * t));
            const float2 wc = __ldg(reinterpret_cast<const float2*>(lw1 + sn * 8 + 2 * t));
            a.Q4[(wb * NS8 + sn) * 32 + lane] = make_float4(
                Zc[sn][0] > 0.f ? __expf(wa.x) / Zc[sn][0] : 0.f, Zc[sn][1] > 0.f ? __expf(wa.y) / Zc[sn][1] : 0.f,
                Zc[sn][2] > 0.f ? __expf(wc.x) / Zc[sn][2] : 0.f, Zc[sn][3] > 0.f ? __expf(wc.y) / Zc[sn][3] : 0.f);
        }
        a.Q2[wb * 32 + lane] = make_float2(zr0 > 0.f ? __expf(__ldg(lw0 + 8 * NS8)) / zr0 : 0.f,
                                           zr1 > 0.f ? __expf(__ldg(lw1 + 8 * NS8)) / zr1 : 0.f);
    } else {
        a.Q2[wb * 32 + lane] = make_float2(zr0 > 0.f ? 1.f / zr0 : 0.f, zr1 > 0.f ? 1.f / zr1 : 0.f);
    }
    if (t == 0) {
        a.h[(long)b * a.M + node0] = m0; a.h[(long)b * a.M + node1] = m1;
    }
}

#ifdef LAT_PROF
// (a profiling build's stamps, globaltimer ns, per position t: [t][0..4] CTA (0,0,0)'s start, pre-wait done, wait
// returned, its share computed, its count added; [t][5..6] tile 0's last CTA (sample 0): its reduction's start and end;
// [t][7] the earliest wait return over the step's CTAs (atomicMin), [t][8] the latest finish (atomicMax))
__device__ unsigned long long g_lat_prof[64 * 16];
__device__ __forceinline__ unsigned long long lat_now() {
    unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
#define LAT_STAMP(t, k, cond) do { if ((cond) && (t) < 64) g_lat_prof[(t) * 16 + (k)] = lat_now(); } while (0)
#else
#define LAT_STAMP(t, k, cond) do {} while (0)
#endif

// a position's chain step: its reader's operands (`TopKStackPlan::forward`)
struct LatStep {
    const __half* BP; const __half* E16; const uint2* LTh;
    const float* h; const float* R;
    const float4* Q4; const float2* Q2; const uint4* AF;      // (`LatZh`'s: the threads' order)
    ChildValues cv; const bool* has;   // the children's values (element values at eid, or their products': pairs)
    float* out; long nid0, ostride;    // the node values (the circuit's buffer)
    float* cvals;                      // (where a query's backward follows) the children's values kept, [B, N] (log;
                                       // -inf where no edge reaches): what the element values were when it ran
    int r, M, N, S, t;
    const int* wrow; const int* slot32; const int* emap; int B;
    float* part; float* pmax; int* cnt;    // the tiles' shares [B, tiles, chunks, TM], their shifts, their counts
};

// grid (N / TN chunks, M / TM tiles, B samples)
template <int NK>
__global__ void __launch_bounds__(NW * 32, 2) tk_lat_step_kernel(const LatStep a) {
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ int s_last;
    using G = MaskedGeo<NK>;
    constexpr int KP = G::KP;
    const int c = blockIdx.x, x = blockIdx.y, b = blockIdx.z;
    const int nchunks = gridDim.x, tiles = gridDim.y;
    const int e = a.emap != nullptr ? a.emap[b] : b;
    int wr, sl;
    lat_kind(a.wrow, a.slot32, a.t, a.B, b, wr, sl);
    const bool masked = wr >= 0;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int N = a.N, j0 = c * TN;
    const int node0 = x * TM + warp * 16 + g, node1 = node0 + 8;
    const long wb = ((long)b * tiles + x) * NW + warp;                    // (the warp's block of `LatZh`'s outputs)
    const bool first = c == 0 && x == 0 && b == 0 && tid == 0;
    LAT_STAMP(a.t, 0, first);
#ifdef LAT_PROF
    if (tid == 0 && a.t < 64) atomicMax(g_lat_prof + a.t * 16 + 9, lat_now());          // (the latest start)
#endif

    // ---- before the wait: what the tensors alone make (no launch of the chain writes any of it)
    // (the next position's launch may start at once -- its CTAs' own chain-free part beside this one's; its wait still
    // this whole grid's)
    cudaTriggerProgrammaticLaunchCompletion();
    lat_load<KP>(smem_u32(smem), a.BP, a.E16, e, a.S, N, j0, masked, sl, tid);
    unsigned af[NK][4];
    #pragma unroll
    for (int ks = 0; ks < NK; ++ks) {
        const uint4 v = __ldg(a.AF + (wb * NK + ks) * 32 + lane);
        af[ks][0] = v.x; af[ks][1] = v.y; af[ks][2] = v.z; af[ks][3] = v.w;
    }
    const uint2* ltp = a.LTh + ((long)(x * NW + warp) * nchunks * 8 + c * 8) * 32 + lane;
    uint2 lt[8];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) lt[nt] = __ldg(ltp + nt * 32);
    // (the sums' reference: Z's; W's of this chunk -- masked: the chunk's own, observed: the same)
    const float hm0 = a.h[(long)b * a.M + node0], hm1 = a.h[(long)b * a.M + node1];
    float cr0 = hm0, cr1 = hm1;
    if (masked) {
        const float* rk = a.R + ((long)b * nchunks + c) * a.M + node0;
        cr0 = __ldg(rk); cr1 = __ldg(rk + 8);
    }
    // (the chunk's children: a lane two of them, every warp all 64 -- where their values are, the plan's)
    const int ja = j0 + 2 * lane;
    const bool in0 = a.has == nullptr || a.has[ja], in1 = a.has == nullptr || a.has[ja + 1];
    const int2 rf0 = a.cv.ref(ja), rf1 = a.cv.ref(ja + 1);
    cp_wait<0>();
    __syncthreads();
    float Sx[8][4];
    logits<NK>(Sx, af, reinterpret_cast<const __half*>(smem), lt, lane);
    {                                                                        // W at the reference the sums made it at
        const float off = masked ? W_OFF : 0.f;
        const float h0 = (cr0 == NEG ? 0.f : cr0) - off, h1 = (cr1 == NEG ? 0.f : cr1) - off;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            Sx[nt][0] = exp2f(Sx[nt][0] - h0); Sx[nt][1] = exp2f(Sx[nt][1] - h0);
            Sx[nt][2] = exp2f(Sx[nt][2] - h1); Sx[nt][3] = exp2f(Sx[nt][3] - h1);
        }
    }
    // (the slots' weights over their sums, off the chain: the thread's own, side by side with its warp's)
    float4 q4[NS8];
    if (masked) {
        #pragma unroll
        for (int sn = 0; sn < NS8; ++sn) q4[sn] = __ldg(a.Q4 + (wb * NS8 + sn) * 32 + lane);
    }
    const float2 q2 = __ldg(a.Q2 + wb * 32 + lane);
    LAT_STAMP(a.t, 1, first);
#ifdef LAT_PROF
    if (tid == 0 && a.t < 64) atomicMax(g_lat_prof + a.t * 16 + 10, lat_now());         // (the latest pre-wait end)
#endif
    cudaGridDependencySynchronize();
    LAT_STAMP(a.t, 2, first);
#ifdef LAT_PROF
    if (tid == 0 && a.t < 64) atomicMin(g_lat_prof + a.t * 16 + 7, lat_now());
    if (tid == 0 && a.t < 64) atomicMax(g_lat_prof + a.t * 16 + 11, lat_now());         // (the latest wait return)
#endif

    // ---- after it: the chunk's children's values (their largest each warp's own; kept by tile 0's first warp where a
    // query's backward follows)
    const float v0 = in0 ? a.cv.at(rf0, b) : NEG;
    const float v1 = in1 ? a.cv.at(rf1, b) : NEG;
    if (a.cvals != nullptr && x == 0 && warp == 0)
        *reinterpret_cast<float2*>(a.cvals + (long)b * N + ja) = make_float2(v0, v1);
    const float mc = warp_max(fmaxf(v0, v1));
    const float shv = mc == NEG ? 0.f : mc;
    const float e0 = __expf(v0 - shv), e1 = __expf(v1 - shv);
    float2 ev[8];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        ev[nt].x = __shfl_sync(0xffffffffu, e0, nt * 4 + t);
        ev[nt].y = __shfl_sync(0xffffffffu, e1, nt * 4 + t);
    }
    const __half* Hs = reinterpret_cast<const __half*>(smem + G::B_BYTES);
    float R0, R1;
    if (masked) {
        // W exp(c): fp16 operands of the slots' MMAs (the throughput mode's), the rest slot's sum in fp32
        const __half* Rs = Hs + 8 * NS8 * BROW;
        const unsigned hb = smem_u32(Hs) + (((lane & 7) + ((lane >> 4) << 3)) * BROW + ((lane >> 3) & 1) * 8) * 2;
        unsigned au[TN / 16][4];
        float ur0 = 0.f, ur1 = 0.f;
        #pragma unroll
        for (int ks = 0; ks < TN / 16; ++ks) {
            float u[2][4];
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const float2 ec = ev[2 * ks + hh];
                u[hh][0] = Sx[2 * ks + hh][0] * ec.x; u[hh][1] = Sx[2 * ks + hh][1] * ec.y;
                u[hh][2] = Sx[2 * ks + hh][2] * ec.x; u[hh][3] = Sx[2 * ks + hh][3] * ec.y;
            }
            au[ks][0] = sat_h2(u[0][0], u[0][1]); au[ks][1] = sat_h2(u[0][2], u[0][3]);
            au[ks][2] = sat_h2(u[1][0], u[1][1]); au[ks][3] = sat_h2(u[1][2], u[1][3]);
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int nt = 2 * ks + hh;
                const float2 rr = __half22float2(*reinterpret_cast<const __half2*>(Rs + nt * 8 + 2 * t));
                ur0 += u[hh][0] * rr.x + u[hh][1] * rr.y;
                ur1 += u[hh][2] * rr.x + u[hh][3] * rr.y;
            }
        }
        // R = sum_s q_s U_s over the thread's slots (16 at a time: each U complete, then weighed), then the quad's and
        // the rest slot's
        float p0 = 0.f, p1 = 0.f;
        #pragma unroll
        for (int q = 0; q < NS8 / 2; ++q) {
            float U0[4] = {0.f, 0.f, 0.f, 0.f}, U1[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int ks = 0; ks < TN / 16; ++ks) {
                unsigned bf[4];
                ldsm4(bf, hb + (q * 16 * BROW + ks * 16) * 2);
                mma_f16(U0, au[ks], bf[0], bf[1]);
                mma_f16(U1, au[ks], bf[2], bf[3]);
            }
            const float4 qa = q4[2 * q], qb = q4[2 * q + 1];
            p0 += qa.x * U0[0]; p0 += qa.y * U0[1]; p1 += qa.z * U0[2]; p1 += qa.w * U0[3];
            p0 += qb.x * U1[0]; p0 += qb.y * U1[1]; p1 += qb.z * U1[2]; p1 += qb.w * U1[3];
        }
        R0 = quad_sum(p0); R1 = quad_sum(p1);
        ur0 = quad_sum(ur0); ur1 = quad_sum(ur1);
        R0 += q2.x * ur0; R1 += q2.y * ur1;
        // (U at the chunk's reference, Z at the sums' last: the share times 2^(cr - h), at most 1)
        R0 *= cr0 == NEG ? 0.f : exp2f(cr0 - hm0);
        R1 *= cr1 == NEG ? 0.f : exp2f(cr1 - hm1);
    } else {
        float u0 = 0.f, u1 = 0.f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const float2 rr = __half22float2(*reinterpret_cast<const __half2*>(Hs + nt * 8 + 2 * t));
            const float er0 = ev[nt].x * rr.x, er1 = ev[nt].y * rr.y;
            u0 += Sx[nt][0] * er0 + Sx[nt][1] * er1;
            u1 += Sx[nt][2] * er0 + Sx[nt][3] * er1;
        }
        u0 = quad_sum(u0); u1 = quad_sum(u1);
        R0 = u0 * q2.x; R1 = u1 * q2.y;
    }
    // the chunk's share, then the tile's last chunk adds the 16 (in the chunks' order) into the values
    LAT_STAMP(a.t, 3, first);
#ifdef LAT_PROF
    if (tid == 0 && a.t < 64) atomicMax(g_lat_prof + a.t * 16 + 12, lat_now());         // (the latest share)
#endif
    const long tb = (long)b * tiles + x;
    float* const share = a.part + tb * nchunks * TM;
    if (t == 0) {
        share[c * TM + node0 - x * TM] = R0;
        share[c * TM + node1 - x * TM] = R1;
    }
    if (tid == 0) a.pmax[tb * nchunks + c] = mc;
    __syncthreads();                         // (every share stored; one thread's fence then releases them all)
    if (tid == 0) {
        __threadfence();
        s_last = atomicAdd(a.cnt + tb, 1) == nchunks - 1;
    }
    __syncthreads();
    LAT_STAMP(a.t, 4, first);
#ifdef LAT_PROF
    if (!s_last && tid == 0 && a.t < 64) atomicMax(g_lat_prof + a.t * 16 + 8, lat_now());
    if (tid == 0 && a.t < 64) atomicMax(g_lat_prof + a.t * 16 + 13, lat_now());         // (the latest count)
#endif
    if (!s_last) return;
    LAT_STAMP(a.t, 5, x == 0 && b == 0 && tid == 0);
#ifdef LAT_PROF
    if (tid == 0 && a.t < 64) atomicMax(g_lat_prof + a.t * 16 + 14, lat_now());         // (the latest reduction start)
#endif
    __threadfence();
    if (tid < TM) {
        // (16 chunks' shifts and shares a round of loads, all in flight; the shares over their largest shift, in the
        // chunks' order)
        constexpr int RB = 16;
        const float* pm = a.pmax + tb * nchunks;
        float M = NEG, R = 0.f;
        for (int k0 = 0; k0 < nchunks; k0 += RB) {
            float pk[RB], sk[RB];
            #pragma unroll
            for (int q = 0; q < RB; ++q) {
                const bool in = k0 + q < nchunks;
                pk[q] = in ? __ldcg(pm + k0 + q) : NEG;
                sk[q] = in ? __ldcg(share + (k0 + q) * TM + tid) : 0.f;
            }
            float Mb = M;
            #pragma unroll
            for (int q = 0; q < RB; ++q) Mb = fmaxf(Mb, pk[q]);
            if (Mb != NEG) {
                R = M == NEG ? 0.f : R * __expf(M - Mb);
                #pragma unroll
                for (int q = 0; q < RB; ++q)
                    if (pk[q] != NEG) R += __expf(pk[q] - Mb) * sk[q];
                M = Mb;
            }
        }
        a.out[(a.nid0 + (long)x * TM + tid) * a.ostride + b] = (R > 0.f && M != NEG) ? M + __logf(R) : NEG;
    }
    if (tid == 0) a.cnt[tb] = 0;                                             // (for the next position's)
    LAT_STAMP(a.t, 6, x == 0 && b == 0 && tid == 0);
#ifdef LAT_PROF
    if (tid == 0 && a.t < 64) atomicMax(g_lat_prof + a.t * 16 + 8, lat_now());
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// A query's BACKWARD in the latency mode (a backward that asks for the node flows alone, in log space: no stash kept by
// the forward). For a node i, a sample b, its flow f_i (log), its value v_i, a child j's value c_j:
//
//     flow to child j = c_j + log sum_i exp(f_i - v_i) K_ij       K_ij = sum_s w_is W_ij E_sj / Z_is = W_ij F_ij
//
//     F_ij = sum_s q_is E_sj (masked: every slot; observed: its slot, q = 1 / Z)
//
// K reads the tensors and the forward's q alone: made before the wait (`tk_lat_bw_kernel`, a CTA a (chunk of 64
// children, tile of 128 nodes, sample) as the forward's step: W of the chunk at the forward's references, F by TF32
// MMAs of q split hi + lo -- fp32-exact -- and E16 as it lies, exact in TF32), the node flows the chain: after it, the
// tile's rows scaled by their largest, its share of the 64 children's sums, the chunk's last CTA (a count) adding the 8
// tiles' (their shifts to the largest, in the tiles' order) into the children's flows -- the products' children's node
// flows, or the element flows (stored, or added in log space). A masked sample's node flows into its leaf's counts
// (exp(f) after the slots' posterior, where the node has mass). The slots' posterior itself -- pi_is = q_is U_is /
// sum_s q_is U_is, U the forward's sums with the children's values -- off the chain, one launch for every reader after
// the forward (`tk_lat_u_kernel`: the slot sums' pass with the children's values in the logits). The children's values
// both read are the ones each forward step kept (`LatStep::cvals`): element values are another layer's by then.

// the slots' posterior of a reader's masked samples (`TopKStackPlan::posteriors`): its slot sums' operands, its
// children's values as its forward read them, its leaf's counts
struct LatU {
    LatZh z;
    const float* cvals;                // [B, N] the children's values its forward kept (`LatStep::cvals`)
    float* counts;                     // [R, M, SA] (a masked sample's row: its wrow)
};

// grid (M / TM tiles, B samples, readers): a CTA a tile of a masked sample's position, its 16 chunks in turn
template <int NK>
__global__ void __launch_bounds__(NW * 32) tk_lat_u_kernel(const LatU* __restrict__ readers,
                                                           const int* __restrict__ wrow, const int* __restrict__ slot32,
                                                           const int* __restrict__ emap, int B) {
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ float s_c[2][TN];                       // (a stage's children's values, log2)
    using G = MaskedGeo<NK>;
    constexpr int KP = G::KP;
    const LatU u = readers[blockIdx.z];
    const LatZh& a = u.z;
    const int x = blockIdx.x, b = blockIdx.y;
    int wr, sl;
    lat_kind(wrow, slot32, a.t, B, b, wr, sl);
    if (wr < 0) return;                                // (observed: no slot to take)
    const int e = emap != nullptr ? emap[b] : b;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int N = a.N, nchunks = N / TN;
    const int node0 = x * TM + warp * 16 + g;

    unsigned af[NK][4];
    const long wb = ((long)b * (a.M / TM) + x) * NW + warp;
    #pragma unroll
    for (int ks = 0; ks < NK; ++ks) {
        const uint4 v = __ldg(a.AF + (wb * NK + ks) * 32 + lane);
        af[ks][0] = v.x; af[ks][1] = v.y; af[ks][2] = v.z; af[ks][3] = v.w;
    }
    const uint2* ltp = a.LTh + ((long)(x * NW + warp) * nchunks * 8) * 32 + lane;
    uint2 lt[8];
    const unsigned hoff = (((lane & 7) + ((lane >> 4) << 3)) * BROW + ((lane >> 3) & 1) * 8) * 2;
    // (a chunk's children's values, log2: -inf where no edge reaches it)
    const auto child = [&](int jc) -> float { return __ldg(u.cvals + (long)b * N + jc * TN + tid) * LOG2E; };

    float m0 = NEG, m1 = NEG, ur0 = 0.f, ur1 = 0.f;
    lat_load<KP>(smem_u32(smem), a.BP, a.E16, e, a.S, N, 0, true, 0, tid);
    if (tid < TN) s_c[0][tid] = child(0);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) lt[nt] = __ldg(ltp + nt * 32);
    float Uc[NS8][4];
    #pragma unroll
    for (int sn = 0; sn < NS8; ++sn)
        #pragma unroll
        for (int k = 0; k < 4; ++k) Uc[sn][k] = 0.f;
    for (int jc = 0; jc < nchunks; ++jc) {
        const int st = jc & 1;
        const bool more = jc + 1 < nchunks;
        cp_wait<0>();
        __syncthreads();                     // (this chunk's stage and values complete; the other free)
        if (more) {
            lat_load<KP>(smem_u32(smem + (st ^ 1) * G::STAGE), a.BP, a.E16, e, a.S, N, (jc + 1) * TN, true, 0, tid);
            if (tid < TN) s_c[st ^ 1][tid] = child(jc + 1);
        }
        const unsigned char* p = smem + st * G::STAGE;
        const __half* Hs = reinterpret_cast<const __half*>(p + G::B_BYTES);
        float Sx[8][4];
        logits<NK>(Sx, af, reinterpret_cast<const __half*>(p), lt, lane);
        if (more) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) lt[nt] = __ldg(ltp + ((jc + 1) * 8 + nt) * 32);
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {                                     // (W exp(c): the children's values in)
            const float c0 = s_c[st][nt * 8 + 2 * t], c1 = s_c[st][nt * 8 + 2 * t + 1];
            Sx[nt][0] += c0; Sx[nt][1] += c1; Sx[nt][2] += c0; Sx[nt][3] += c1;
        }
        // (W exp(c) at a reference raised as the chunks come: the slot sums' rule, the sums so far moved with it)
        exp_tile(Sx, m0, m1, [&](float a0, float a1) {
            #pragma unroll
            for (int sn = 0; sn < NS8; ++sn) {
                Uc[sn][0] *= a0; Uc[sn][1] *= a0; Uc[sn][2] *= a1; Uc[sn][3] *= a1;
            }
            ur0 *= a0; ur1 *= a1;
        }, W_OFF, W_LAZY);
        const __half* Rs = Hs + 8 * NS8 * BROW;
        const unsigned hb = smem_u32(Hs) + hoff;
        #pragma unroll
        for (int ks = 0; ks < TN / 16; ++ks) {
            const float (&w0)[4] = Sx[2 * ks], (&w1)[4] = Sx[2 * ks + 1];
            const unsigned az[4] = {sat_h2(w0[0], w0[1]), sat_h2(w0[2], w0[3]), sat_h2(w1[0], w1[1]),
                                    sat_h2(w1[2], w1[3])};
            #pragma unroll
            for (int q = 0; q < NS8 / 2; ++q) {
                unsigned bf[4];
                ldsm4(bf, hb + (q * 16 * BROW + ks * 16) * 2);
                mma_f16(Uc[2 * q], az, bf[0], bf[1]);
                mma_f16(Uc[2 * q + 1], az, bf[2], bf[3]);
            }
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int nt = 2 * ks + hh;
                const float2 rr = __half22float2(*reinterpret_cast<const __half2*>(Rs + nt * 8 + 2 * t));
                ur0 += Sx[nt][0] * rr.x + Sx[nt][1] * rr.y;
                ur1 += Sx[nt][2] * rr.x + Sx[nt][3] * rr.y;
            }
        }
    }
    // pi = q U / sum_s q U: the thread's slots, the quad's sums, the rest slot's
    ur0 = quad_sum(ur0); ur1 = quad_sum(ur1);
    float4 q4[NS8];
    #pragma unroll
    for (int sn = 0; sn < NS8; ++sn) q4[sn] = __ldg(a.Q4 + (wb * NS8 + sn) * 32 + lane);
    const float2 q2 = __ldg(a.Q2 + wb * 32 + lane);
    float p0 = 0.f, p1 = 0.f;
    #pragma unroll
    for (int sn = 0; sn < NS8; ++sn) {
        Uc[sn][0] *= q4[sn].x; Uc[sn][1] *= q4[sn].y; Uc[sn][2] *= q4[sn].z; Uc[sn][3] *= q4[sn].w;
        p0 += Uc[sn][0] + Uc[sn][1];
        p1 += Uc[sn][2] + Uc[sn][3];
    }
    const float wr0 = q2.x * ur0, wr1 = q2.y * ur1;
    const float R0 = quad_sum(p0) + wr0, R1 = quad_sum(p1) + wr1;
    const float c0 = R0 > 0.f ? 1.f / R0 : 0.f, c1 = R1 > 0.f ? 1.f / R1 : 0.f;
    float* const k0 = u.counts + ((long)wr * a.M + node0) * SA;
    float* const k1 = k0 + 8L * SA;
    #pragma unroll
    for (int sn = 0; sn < NS8; ++sn) {
        *reinterpret_cast<float2*>(k0 + sn * 8 + 2 * t) = make_float2(Uc[sn][0] * c0, Uc[sn][1] * c0);
        *reinterpret_cast<float2*>(k1 + sn * 8 + 2 * t) = make_float2(Uc[sn][2] * c1, Uc[sn][3] * c1);
    }
    if (t == 0) { k0[8 * NS8] = wr0 * c0; k1[8 * NS8] = wr1 * c1; }
}

// a reader's backward step (`TopKStackPlan::backward`): its forward step's operands, the forward's values and the
// chain's node flows, the children's flows' destinations
struct LatBw {
    const __half* BP; const __half* E16; const uint2* LTh;
    const float* h; const float* R; const float4* Q4; const float2* Q2; const uint4* AF;
    ChildValues cv; const bool* has;   // (where the children's flows go: their products' children's rows, or their own)
    const float* cvals;                // [B, N] the children's values its forward kept (`LatStep::cvals`)
    const float* nm; long nid0, nld;   // the node values (the forward's): its nodes' rows from nid0
    const float* nf; long fld;         // the node flows (log): its nodes' rows from nid0 (the chain's)
    float* out; long old;              // the children's flows: with `pairs` the node flows (the products' children's
    bool pairs, store;                 // rows), else the element flows -- stored, or added (log space)
    float* counts;                     // [R, M, SA] its leaf's counts (a masked sample's row: its wrow)
    int r, M, N, S, t;
    const int* wrow; const int* slot32; const int* emap; int B;
    float* part; float* pmax; int* cnt;    // the chunks' shares [B, chunks, tiles, TN], their shifts, their counts
};

// grid (N / TN chunks, M / TM tiles, B samples)
template <int NK>
__global__ void __launch_bounds__(NW * 32, 2) tk_lat_bw_kernel(const LatBw a) {
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ float s_m[NW];
    __shared__ float s_part[NW][TN];
    __shared__ int s_last;
    using G = MaskedGeo<NK>;
    constexpr int KP = G::KP;
    const int c = blockIdx.x, x = blockIdx.y, b = blockIdx.z;
    const int nchunks = gridDim.x, tiles = gridDim.y;
    // (the next position's launch may start at once; its wait is this whole grid's)
    cudaTriggerProgrammaticLaunchCompletion();
    const int e = a.emap != nullptr ? a.emap[b] : b;
    int wr, sl;
    lat_kind(a.wrow, a.slot32, a.t, a.B, b, wr, sl);
    const bool masked = wr >= 0;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int N = a.N, j0 = c * TN;
    const int node0 = x * TM + warp * 16 + g, node1 = node0 + 8;
    const long wb = ((long)b * tiles + x) * NW + warp;

    // ---- before the wait: K of the chunk (the tensors and the forward's alone)
    lat_load<KP>(smem_u32(smem), a.BP, a.E16, e, a.S, N, j0, masked, sl, tid);
    unsigned af[NK][4];
    #pragma unroll
    for (int ks = 0; ks < NK; ++ks) {
        const uint4 v = __ldg(a.AF + (wb * NK + ks) * 32 + lane);
        af[ks][0] = v.x; af[ks][1] = v.y; af[ks][2] = v.z; af[ks][3] = v.w;
    }
    const uint2* ltp = a.LTh + ((long)(x * NW + warp) * nchunks * 8 + c * 8) * 32 + lane;
    uint2 lt[8];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) lt[nt] = __ldg(ltp + nt * 32);
    const float hm0 = a.h[(long)b * a.M + node0], hm1 = a.h[(long)b * a.M + node1];
    float cr0 = hm0, cr1 = hm1;
    if (masked) {
        const float* rk = a.R + ((long)b * nchunks + c) * a.M + node0;
        cr0 = __ldg(rk); cr1 = __ldg(rk + 8);
    }
    // (the rows' values; the children's -- a lane two of them -- and their destinations: the forward's, the plan's)
    const float v0 = a.nm[(a.nid0 + node0) * a.nld + b], v1 = a.nm[(a.nid0 + node1) * a.nld + b];
    const int ja = j0 + 2 * lane;
    const bool in0 = a.has == nullptr || a.has[ja], in1 = a.has == nullptr || a.has[ja + 1];
    const int2 rf0 = a.cv.ref(ja), rf1 = a.cv.ref(ja + 1);
    const float2 cvv = __ldg(reinterpret_cast<const float2*>(a.cvals + (long)b * N + ja));
    const float cv0 = cvv.x, cv1 = cvv.y;
    float4 q4[NS8];
    if (masked) {
        #pragma unroll
        for (int sn = 0; sn < NS8; ++sn) q4[sn] = __ldg(a.Q4 + (wb * NS8 + sn) * 32 + lane);
    }
    const float2 q2 = __ldg(a.Q2 + wb * 32 + lane);
    cp_wait<0>();
    __syncthreads();
    const __half* Hs = reinterpret_cast<const __half*>(smem + G::B_BYTES);
    // F = sum_s q_s E_s at the thread's (rows g, g + 8; children 8 nt + 2t, + 1): masked, the 64 slots by TF32 MMAs --
    // the k-steps' columns t, t + 4 the slots 8 sn + 2t, + 1 (A: q's lane order as it lies; B: E16's rows), q split hi +
    // lo (the small terms first), E16 exact in TF32 -- and the rest slot by fp32 sums; observed, its slot's row
    float F[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) F[nt][0] = F[nt][1] = F[nt][2] = F[nt][3] = 0.f;
    if (masked) {
        #pragma unroll
        for (int sn = 0; sn < NS8; ++sn) {
            const float qa[4] = {q4[sn].x, q4[sn].z, q4[sn].y, q4[sn].w};    // (rows g, g + 8 at k t; then at t + 4)
            unsigned hi[4], lo[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float h_ = __uint_as_float(to_tf32(qa[k]) & 0xffffe000u);
                hi[k] = __float_as_uint(h_);
                lo[k] = to_tf32(qa[k] - h_);
            }
            const __half* e0 = Hs + (sn * 8 + 2 * t) * BROW + g;
            const __half* e1 = e0 + BROW;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const unsigned b0 = __float_as_uint(__half2float(e0[nt * 8])), b1 = __float_as_uint(__half2float(e1[nt * 8]));
                mma_tf32(F[nt], lo[0], lo[1], lo[2], lo[3], b0, b1);
                mma_tf32(F[nt], hi[0], hi[1], hi[2], hi[3], b0, b1);
            }
        }
        const __half* Rs = Hs + 8 * NS8 * BROW;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const float2 rr = __half22float2(*reinterpret_cast<const __half2*>(Rs + nt * 8 + 2 * t));
            F[nt][0] += q2.x * rr.x; F[nt][1] += q2.x * rr.y; F[nt][2] += q2.y * rr.x; F[nt][3] += q2.y * rr.y;
        }
    } else {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const float2 rr = __half22float2(*reinterpret_cast<const __half2*>(Hs + nt * 8 + 2 * t));
            F[nt][0] = q2.x * rr.x; F[nt][1] = q2.x * rr.y; F[nt][2] = q2.y * rr.x; F[nt][3] = q2.y * rr.y;
        }
    }
    float Sx[8][4];
    logits<NK>(Sx, af, reinterpret_cast<const __half*>(smem), lt, lane);
    {                                                                        // K = W F, W at the forward's reference
        const float off = masked ? W_OFF : 0.f;
        const float h0 = (cr0 == NEG ? 0.f : cr0) - off, h1 = (cr1 == NEG ? 0.f : cr1) - off;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            Sx[nt][0] = exp2f(Sx[nt][0] - h0) * F[nt][0]; Sx[nt][1] = exp2f(Sx[nt][1] - h0) * F[nt][1];
            Sx[nt][2] = exp2f(Sx[nt][2] - h1) * F[nt][2]; Sx[nt][3] = exp2f(Sx[nt][3] - h1) * F[nt][3];
        }
    }
    // (the rows' shift: W at the chunk's reference cr, the sums' at h -- 2^(cr - h), at most 1)
    const float sh0 = masked ? (cr0 == NEG ? NEG : (cr0 - hm0) * (1.f / LOG2E)) : 0.f;
    const float sh1 = masked ? (cr1 == NEG ? NEG : (cr1 - hm1) * (1.f / LOG2E)) : 0.f;
    cudaGridDependencySynchronize();

    // ---- after it: the rows' flows over their values, by their largest in the tile
    const float f0 = a.nf[(a.nid0 + node0) * a.fld + b], f1 = a.nf[(a.nid0 + node1) * a.fld + b];
    const float g0 = (f0 == NEG || v0 == NEG || sh0 == NEG) ? NEG : f0 - v0 + sh0;
    const float g1 = (f1 == NEG || v1 == NEG || sh1 == NEG) ? NEG : f1 - v1 + sh1;
    if (c == 0 && masked && t == 0) {                                        // (the leaf's counts: the node's flow)
        float* k0 = a.counts + ((long)wr * a.M + node0) * SA + 8 * NS8 + 1;
        k0[0] = v0 != NEG ? __expf(f0) : 0.f;
        k0[8L * SA] = v1 != NEG ? __expf(f1) : 0.f;
    }
    {
        const float wm = warp_max(fmaxf(g0, g1));
        if (lane == 0) s_m[warp] = wm;
    }
    __syncthreads();
    float mx = NEG;
    #pragma unroll
    for (int w = 0; w < NW; ++w) mx = fmaxf(mx, s_m[w]);
    const float e0 = mx == NEG || g0 == NEG ? 0.f : __expf(g0 - mx), e1 = mx == NEG || g1 == NEG ? 0.f : __expf(g1 - mx);
    float s[16];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        s[2 * nt] = Sx[nt][0] * e0 + Sx[nt][2] * e1;
        s[2 * nt + 1] = Sx[nt][1] * e0 + Sx[nt][3] * e1;
    }
    #pragma unroll
    for (int d = 4; d < 32; d <<= 1)
        #pragma unroll
        for (int k = 0; k < 16; ++k) s[k] += __shfl_xor_sync(0xffffffffu, s[k], d);
    if (g == 0) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_part[warp][nt * 8 + 2 * t] = s[2 * nt];
            s_part[warp][nt * 8 + 2 * t + 1] = s[2 * nt + 1];
        }
    }
    __syncthreads();
    // the tile's share (its warps' sums in their order) and its shift, then the chunk's last tile adds the 8
    const long cb = (long)b * nchunks + c;
    float* const share = a.part + cb * tiles * TN;
    if (tid < TN) {
        float v = 0.f;
        #pragma unroll
        for (int w = 0; w < NW; ++w) v += s_part[w][tid];
        share[x * TN + tid] = v;
    }
    if (tid == 0) a.pmax[cb * tiles + x] = mx;
    __syncthreads();                         // (every share stored; one thread's fence then releases them all)
    if (tid == 0) {
        __threadfence();
        s_last = atomicAdd(a.cnt + cb, 1) == tiles - 1;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (warp == 0) {
        constexpr int RB = 16;               // (the tiles' shifts and shares a round of loads, all in flight)
        const float* pm = a.pmax + cb * tiles;
        float M = NEG, S0 = 0.f, S1 = 0.f;
        for (int k0 = 0; k0 < tiles; k0 += RB) {
            float pk[RB], sa[RB], sb[RB];
            #pragma unroll
            for (int q = 0; q < RB; ++q) {
                const bool in = k0 + q < tiles;
                pk[q] = in ? __ldcg(pm + k0 + q) : NEG;
                const float2 v = in ? __ldcg(reinterpret_cast<const float2*>(share + (k0 + q) * TN + 2 * lane))
                                    : make_float2(0.f, 0.f);
                sa[q] = v.x; sb[q] = v.y;
            }
            float Mb = M;
            #pragma unroll
            for (int q = 0; q < RB; ++q) Mb = fmaxf(Mb, pk[q]);
            if (Mb != NEG) {
                const float r = M == NEG ? 0.f : __expf(M - Mb);
                S0 *= r; S1 *= r;
                #pragma unroll
                for (int q = 0; q < RB; ++q)
                    if (pk[q] != NEG) { const float w = __expf(pk[q] - Mb); S0 += w * sa[q]; S1 += w * sb[q]; }
                M = Mb;
            }
        }
        // (the children's flows, log: a lane its two -- where an edge reaches them)
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const bool in = k ? in1 : in0;
            if (!in) continue;
            const float S = k ? S1 : S0, cj = k ? cv1 : cv0;
            const float y = (S > 0.f && M != NEG && cj != NEG) ? cj + M + __logf(S) : NEG;
            const int2 r = k ? rf1 : rf0;
            if (a.pairs) {
                a.out[(long)r.x * a.old + b] = y;
                a.out[(long)r.y * a.old + b] = y;
            } else {
                float* p = a.out + (long)r.x * a.old + b;
                if (a.store) {
                    *p = y;
                } else {
                    const float x0 = *p, m = fmaxf(x0, y);
                    *p = m == NEG ? m : m + log1pf(__expf(-fabsf(x0 - y)));
                }
            }
        }
    }
    if (tid == 0) a.cnt[cb] = 0;                                             // (for the next position's)
}

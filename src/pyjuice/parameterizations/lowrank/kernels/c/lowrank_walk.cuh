// MANY ANSWERS OF A DECODER SESSION IN ONE LAUNCH (`queries/decoder/walk.py`): variables drawn one after the other, each from its
// conditional given those before. The same sums as PART, PATH and LAST make for one answer, but in one cooperative launch that goes
// through the answers in a loop. Included by `lowrank_path.cu`, whose notation and helpers these are.
//
//   TABLES   all that does not hang on what is drawn, over the whole GPU at once. A CTA a tile of 64 nodes and 64 children: a sum's scores
//            S = log2 theta + A' B' (the samples share the factors; a prior C is each one's own); a small sum's log-probabilities N, every
//            sample's; a wide sum's scores as factors T, relative to a node's largest M, and the parts P of its normalizers. And a CTA a tile
//            of an answer's children: the samples' priors as factors Y, relative to their largest, each beside the Gumbel it is drawn with
//   NORMS    the normalizers' parts put together                                                                           -> Z
//   WALK     a CLUSTER of K CTAs up to 32 samples. A CTA has two parts to play: OWNER of a sample or more -- of few samples in a cluster each
//            has several owners, who all do the same --, and TILE k of the wide sums, for all of the cluster's samples. An answer:
//              owner   what its samples drew last, the best of the tiles' tickets; that variable's wide sum read at one child, its scores
//                      there the insides; the steps down and up; the weights W = log2 (outside / Z) of the sum above the target
//              tile    the conditional sum_i W[i] e^(..) at its children, and every sample's best ticket among them
//
// A wide sum's children are the categories of its variable (each input node certain of its own) -- or the categories themselves
// under the input nodes, whose table of log-probabilities then is the wide sum.
//
// What a CTA hands the others stays in its own shared memory, and they come and read it: the cluster's barrier then has that memory
// alone to wait for, not the stores to global memory on their way (`meet`). No value goes by global memory from CTA to CTA: a sample's owners
// all store its messages, the same numbers, and read back what they stored themselves.
//
// The loop's time is what one warp waits for, one thing after the other -- MEASURED (RTX PRO 6000), cycles: a load from L2 360, from another CTA's shared
// memory 200 - 300, a shuffle 32, a barrier 45, a shared load 35. So: loads go out together, from addresses that are always good (zeros where there is
// nothing to read) and none behind another's result; a warp's all go to one CTA; a description is read in one go; what is rare is out of line; and what
// can be known before the loop is made before it. The next answer's tables, 37 KB a CTA, come by the bulk copies: 18 KB take 1,050 cycles, and a
// small load beside them its 360 still -- by loads of the CTA's own it waits behind theirs, 700 and more (`cp.async.bulk` into shared::cta: into
// shared::cluster it is the slower one on this chip).
//
// A step's sum is made of terms of at most 1 and, too small to be sure of (`SURE_STEP`), again relative to its largest (`far_rows`); the wide
// sums' are PART's and LAST's: products of factors, and again from the logs where that may have lost what counts (`SURE_PART`, `FAR_Q`).
namespace cg = cooperative_groups;

constexpr int NTW = 512, NWW = NTW / 32, QC = 32, WANS = 32, WSTEP = 96, WSUM = 96, WTILE = 640, WBY = 288, WREAD = 32, KMOST = 16;       // a CTA's threads, warps; a cluster's samples; the most answers, steps, sums, tiles, factors beside the steps, sums read by steps; CTAs of a cluster
constexpr int QWW = QC / NWW, USLOT = 6, OWN = 8, YROW = 2 * TN + 4;      // samples a warp; the insides an answer keeps at hand; the most samples a CTA owns; a tile's numbers in Y: a factor and a Gumbel a child, then the largest
constexpr int ROW = TN + 8, NREC = 64 * ROW, TREC = NREC + 64;            // a table's row, its banks a quarter on from the last one's; a table of log-probabilities; one of factors, then what each node's are relative to
constexpr long BMOST = 128;                                                // the most samples a launch

// a step: `outs` values made from `ins`; N [samples or 1][64 made][ROW: 64 from]: log-probabilities; `out`: where the session keeps the message; next: the answer's next step with a table (-1: none);
// slot: of the insides at hand; by, nby: what stands beside it, from `by` on in the launch's list. how: UP; AGAIN: no table, the sums of the step down before this one; IN: the insides of the variable drawn last stand beside it, child for child; MORE: what `by` lists; READ: no step but the
// insides of a wide sum read at one child, number `by` of the launch's list -- where an answer has more than one such
enum { UP = 1, AGAIN = 2, IN = 4, MORE = 8, READ = 16 };
struct WRead { const float *S, *C, *Z; long cs; const long* crow; int var, from; };                    // (as an answer's own: `OwnHead`)
struct WStep { int outs, ins, how, slot; const float* N; long ns; float* out; int next, by, nby, pad; };
// the wide sum above the target: its tiles, children; Y [K][samples][YROW]; where its conditional goes (none: not asked for)
struct TileHead { int tile, tiles, n, var; const float* Y; float* q; };
// the variable's wide sum that is read at one child: whether there is one (2: not of the variable drawn last), its nodes; its scores, the priors and their stride; where the session keeps the insides. The steps; the nodes of the outsides they begin with; how many of them have a table
struct OwnHead { int seen, M, s0, end; const float *S, *C; long cs; float* in; const float* from; const long* crow; float* q; int M0, tables; };
struct WAnswer {
    TileHead t; OwnHead o;
    const float *Zf, *Zw, *N; long ns;                                     // the normalizers [samples][64] of the one read, of the one above the target; the first step's table
    int drawn, from_var, from_at, pad; const long* orow;                   // (seen 2) the answer its variable was drawn by, -1: observed; the answer that made `from` (BEAM's; -1: the session has it), the rows of it
    const float* Cw; long csw; const long* croww;                          // the priors of the sum above the target
};
struct Program { WAnswer a[WANS]; WStep st[WSTEP]; };
struct WalkArgs {
    Program p;
    Beside by[WBY]; WRead read[WREAD];                                    // (what stands beside the steps but the variable drawn last's insides, the other sums read: out of line)
    const float *S, *T; long* x; const bool* miss;                         // (the session's own from the launch's first sample on; a map's columns are the batch's: `b0` off them)
    long BS, xs, ms, b0; int na, B, R, lk, lg;                             // R: a cluster's samples; 2^lk CTAs; a sample's owners: every 2^lg-th
};
static_assert(sizeof(Program) % 8 == 0 && sizeof(WalkArgs) <= 32764, "fetched 8 bytes a thread; what a launch may be given");
// Tile t: sum of[t]'s, its children 64 tile[t] ..; down, up: where the log-probabilities of a sum of steps go, a row a child or a row a node (-1: none), the samples'
// own or all theirs; `z`: a wide sum's among those with normalizers (-1: none); `scores`: whether it is a wide one. Then K tiles an answer: `wide` the sum, `rng` its numbers
struct Tables {
    Sum s[WSUM]; unsigned long long rng[WANS]; int down[WSUM], up[WSUM]; short z[WSUM]; unsigned char of[WTILE], tile[WTILE], scores[WSUM], wide[WANS];
    float *S, *T, *P, *Y, *N, *F, *R, *U; long b0; int tiles, K, B, Q, np;  // BEAM's (else none): the steps' tables as probabilities too; the scores [tile][child][node] too; T's factors so [tile][child][ROW] (of a sum whose `scores` is 2)
};
constexpr int ZMOST = 2 * WANS + WREAD;
struct Norms { const float* P; float *Z, *nz; const long* map[ZMOST]; int row[ZMOST], M[ZMOST], tiles[ZMOST]; long BS, b0; int B, np; };          // tiles: 0: kept by the session, their columns `map`

// ---- a tile's sums over its children, of up to 32 samples from q0 on (PART's), by 256 threads: S its scores as `logits_rows` leaves them, y [samples][64] the children's factors, my their largest
__device__ __forceinline__ float part_of(float x, float e) { return x > NEG ? fmaxf(ex2(x + e), 0x1p-126f) : 0.f; }          // a factor of a term: over 0 wherever there is one, however small
__device__ __forceinline__ void tile_sums(const float (&S)[4][4], const float* C, long cs, const long* crow, int n, int k, float* P, int np, int q0, int nq, const float (*y)[TN], const float* my) {
    const int lane = threadIdx.x & 31, w = (threadIdx.x >> 5) & 7, g = lane >> 2, tq = lane & 3, ng = w & 3, h = w >> 2;
    float m[2] = {NEG, NEG}, T[4][4];
#pragma unroll
    for (int v = 0; v < 4; v++) { m[0] = fmaxf(m[0], fmaxf(S[v][0], S[v][1])); m[1] = fmaxf(m[1], fmaxf(S[v][2], S[v][3])); }
#pragma unroll
    for (int e = 0; e < 2; e++) { m[e] = fmaxf(m[e], shx(m[e], 1)); m[e] = fmaxf(m[e], shx(m[e], 2)); }
    const float h0 = HEAD - (m[0] > NEG ? m[0] : 0.f), h1 = HEAD - (m[1] > NEG ? m[1] : 0.f);
#pragma unroll
    for (int v = 0; v < 4; v++) { T[v][0] = part_of(S[v][0], h0); T[v][1] = part_of(S[v][1], h0); T[v][2] = part_of(S[v][2], h1); T[v][3] = part_of(S[v][3], h1); }
    auto out = [&](int q) { return P + ((long)(q0 + q) * np + 2 * k + h) * 64 + 16 * ng + g; };
    unsigned far = 0;                                                     // the fours of samples with a sum too small to be sure of
#pragma unroll 1
    for (int q4 = 0; q4 < nq; q4 += 4) {
        float c0[4], c1[4], seen0 = 0.f, seen1 = 0.f;                     // (seen: whether any term is there at all)
        const float* const e4 = &y[q4][32 * h + 2 * tq];
#pragma unroll
        for (int u = 0; u < 4; u++) c0[u] = c1[u] = 0.f;
#pragma unroll
        for (int v = 0; v < 4; v++)
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const float2 e = *reinterpret_cast<const float2*>(e4 + u * TN + 8 * v);
                c0[u] = fmaf(T[v][0], e.x, fmaf(T[v][1], e.y, c0[u]));
                c1[u] = fmaf(T[v][2], e.x, fmaf(T[v][3], e.y, c1[u]));
                seen0 = fmaxf(seen0, fmaxf(fminf(T[v][0], e.x), fminf(T[v][1], e.y)));
                seen1 = fmaxf(seen1, fmaxf(fminf(T[v][2], e.x), fminf(T[v][3], e.y)));
            }
#pragma unroll
        for (int o = 1; o <= 2; o <<= 1) {
#pragma unroll
            for (int u = 0; u < 4; u++) { c0[u] += shx(c0[u], o); c1[u] += shx(c1[u], o); }
            seen0 = fmaxf(seen0, shx(seen0, o)); seen1 = fmaxf(seen1, shx(seen1, o));
        }
        bool low = false;
#pragma unroll
        for (int u = 0; u < 4; u++)
            if (q4 + u < nq) {
                low = low || (c0[u] < SURE_PART && seen0 > 0.f) || (c1[u] < SURE_PART && seen1 > 0.f);
                if (tq == 0) {
                    float* const o = out(q4 + u);
                    const float mx = my[q4 + u] - 2.f * HEAD;
                    o[0] = c0[u] > 0.f ? log2f(c0[u]) + m[0] + mx : NEG;
                    o[8] = c1[u] > 0.f ? log2f(c1[u]) + m[1] + mx : NEG;
                }
            }
        if (__builtin_expect(__any_sync(FULL, low), 0)) far |= 1u << (q4 / 4);
    }
    if (__builtin_expect(far == 0, 1)) return;
#pragma unroll 1
    for (int q = 0; q < nq; q++) {                                        // made again: a term's exponential its own, relative to the largest of them
        if (!(far >> (q / 4) & 1)) continue;
        const float* const c0 = C ? C + (crow ? crow[q0 + q] : (long)(q0 + q)) * cs : nullptr;
        float t[4][4], mm[2] = {NEG, NEG}, c[2] = {0.f, 0.f};
#pragma unroll
        for (int v = 0; v < 4; v++) {
            const int at = 64 * k + 32 * h + 8 * v + 2 * tq;
            const float y0 = at < n ? (C ? c0[at] * LOG2E : 0.f) : NEG, y1 = at + 1 < n ? (C ? c0[at + 1] * LOG2E : 0.f) : NEG;
#pragma unroll
            for (int e = 0; e < 4; e++) { t[v][e] = S[v][e] + (e & 1 ? y1 : y0); mm[e >> 1] = fmaxf(mm[e >> 1], t[v][e]); }
        }
#pragma unroll
        for (int e = 0; e < 2; e++) { mm[e] = fmaxf(mm[e], shx(mm[e], 1)); mm[e] = fmaxf(mm[e], shx(mm[e], 2)); }
#pragma unroll
        for (int v = 0; v < 4; v++)
#pragma unroll
            for (int e = 0; e < 4; e++) if (mm[e >> 1] > NEG) c[e >> 1] += ex2(t[v][e] - mm[e >> 1]);
        float* const o = out(q);
#pragma unroll
        for (int e = 0; e < 2; e++) {
            c[e] += shx(c[e], 1); c[e] += shx(c[e], 2);
            if (tq == 0) o[8 * e] = mm[e] > NEG ? mm[e] + log2f(c[e]) : NEG;
        }
    }
}

template <int KP>
__global__ void __launch_bounds__(NT) lw_tables_kernel(const __grid_constant__ Tables A) {
    extern __shared__ __align__(128) unsigned raw[];
    using g_ = G<KP>;
    pdl_trigger();
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, tq = lane & 3, ng = w & 3, h = w >> 2;
    const int q0 = blockIdx.y * A.Q, nq = min(A.Q, A.B - q0), own = (int)blockIdx.x - A.tiles;                  // own: past the sums', the answers'
    const int u = own < 0 ? A.of[blockIdx.x] : A.wide[own / A.K], k = own < 0 ? A.tile[blockIdx.x] : own % A.K, j0 = k * TN, j = j0 + 2 * lane;
    const Sum& s = A.s[u];
    if (j0 >= s.N) return;
    const bool small = own < 0 && (A.down[u] >= 0 || A.up[u] >= 0) && (blockIdx.y == 0 || (s.C && s.cs)), sums = own < 0 && A.z[u] >= 0, first = own < 0 && blockIdx.y == 0;
    if (own < 0 && !first && !small && !sums) return;
    // the samples' priors, a warp four samples, a lane two children: log2, -inf past the last
    float2 c[QW];
#pragma unroll
    for (int v = 0; v < QW; v++) {
        const long b = q0 + min(w + (NT / 32) * v, nq - 1);
        c[v] = make_float2(0.f, 0.f);
        if (s.C) c[v] = ldg2(s.C + (s.crow ? s.crow[b] : b) * s.cs + min(j, s.N - 2));
    }
    auto prior = [&](int v) { return make_float2(j < s.n ? c[v].x * LOG2E : NEG, j + 1 < s.n ? c[v].y * LOG2E : NEG); };
    if (own >= 0) {                                                       // ---- an answer's children: their factors, and what each is drawn with
        const int ans = own / A.K;
#pragma unroll 1
        for (int v = 0; v < QW; v++) {
            const int q = w + (NT / 32) * v;
            if (q >= nq) break;
            const float2 l = prior(v);
            const float m = wmax(fmaxf(l.x, l.y)), e = m > NEG ? HEAD_Q - m : 0.f;
            const unsigned b = (unsigned)(A.b0 + q0 + q);
            float* const y = A.Y + (((long)ans * A.K + k) * A.B + q0 + q) * YROW;
            *reinterpret_cast<float4*>(y + 4 * lane) = make_float4(ex2(l.x + e), gumbel(philox(A.rng[ans], b, j).x), ex2(l.y + e), gumbel(philox(A.rng[ans], b, j + 1).x));
            if (lane == 0) *reinterpret_cast<float4*>(y + 2 * TN) = make_float4(m, 0.f, 0.f, 0.f);
        }
        return;
    }
    unsigned* const sA = raw; unsigned* const sB = sA + 2 * g_::AH;
    const long r = s.rows ? s.rows[0] : 0, at = (long)blockIdx.x * 4096 + (16 * ng + g) * 64 + 32 * h + 2 * tq;
    Fac<KP> fac;
    Lt<false> ltv;
    float lt[4][4], S[4][4];
    fac.first(s, r, j0, tid);
    ltv.load(s, j0, w, lane);
    fac.second(s, r, j0, tid);
    ltv.put(lt, s, j0, w, lane);
    convert<KP>(s, j0, fac.a, fac.b, tid, sA, sB);
    __syncthreads();
    logits_rows<KP>(S, lt, sA, sB, w, lane);
    __syncthreads();
    // (over the factors, done with: a node's two halves of 32 children are two warps')
    float* const sH = reinterpret_cast<float*>(raw); float (*const sC)[TN] = reinterpret_cast<float (*)[TN]>(sH + 256); float (*const sY)[TN] = sC + QM; float* const sM = sH + 256 + 2 * QM * TN;
    if (first && A.scores[u]) {                                           // ---- a wide sum's scores, and as factors
        float m[2] = {NEG, NEG};
#pragma unroll
        for (int n = 0; n < 4; n++) { m[0] = fmaxf(m[0], fmaxf(S[n][0], S[n][1])); m[1] = fmaxf(m[1], fmaxf(S[n][2], S[n][3])); }
#pragma unroll
        for (int e = 0; e < 2; e++) { m[e] = fmaxf(m[e], shx(m[e], 1)); m[e] = fmaxf(m[e], shx(m[e], 2)); if (tq == 0) sH[64 * h + 16 * ng + g + 8 * e] = m[e]; }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int i = 16 * ng + g + 8 * e;
            const float mm = fmaxf(sH[i], sH[64 + i]), o = HEAD_Q - (mm > NEG ? mm : 0.f);
            float* const T = A.T + (long)blockIdx.x * TREC;
            if (tq == 0 && h == 0) T[NREC + i] = mm;
#pragma unroll
            for (int n = 0; n < 4; n++) {
                *reinterpret_cast<float2*>(A.S + at + 512 * e + 8 * n) = make_float2(S[n][2 * e], S[n][2 * e + 1]);
                *reinterpret_cast<float2*>(T + i * ROW + 32 * h + 8 * n + 2 * tq) = make_float2(ex2(S[n][2 * e] + o), ex2(S[n][2 * e + 1] + o));
                if (A.R) { float* const R = A.R + (long)blockIdx.x * 4096 + (32 * h + 8 * n + 2 * tq) * 64 + i; R[0] = S[n][2 * e]; R[64] = S[n][2 * e + 1]; }
                if (A.scores[u] == 2) { float* const U = A.U + (long)blockIdx.x * NREC + (32 * h + 8 * n + 2 * tq) * ROW + i; U[0] = ex2(S[n][2 * e] + o); U[ROW] = ex2(S[n][2 * e + 1] + o); }
            }
        }
        __syncthreads();
    }
    if (small) {                                                          // ---- a small sum's log-probabilities
#pragma unroll
        for (int v = 0; v < QW; v++) if (w + (NT / 32) * v < nq) *reinterpret_cast<float2*>(&sC[w + (NT / 32) * v][2 * lane]) = prior(v);
        __syncthreads();
#pragma unroll 1
        for (int b = 0; b < (s.C && s.cs ? nq : 1); b++) {
            float m[2] = {NEG, NEG}, z[2] = {0.f, 0.f}, t[4][4];
#pragma unroll
            for (int n = 0; n < 4; n++) {
                const float2 y = *reinterpret_cast<const float2*>(&sC[b][32 * h + 8 * n + 2 * tq]);
#pragma unroll
                for (int e = 0; e < 4; e++) { t[n][e] = S[n][e] + (e & 1 ? y.y : y.x); m[e >> 1] = fmaxf(m[e >> 1], t[n][e]); }
            }
#pragma unroll
            for (int e = 0; e < 2; e++) { m[e] = fmaxf(m[e], shx(m[e], 1)); m[e] = fmaxf(m[e], shx(m[e], 2)); if (tq == 0) sH[64 * h + 16 * ng + g + 8 * e] = m[e]; }
            __syncthreads();
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int i = 16 * ng + g + 8 * e;
                m[e] = fmaxf(sH[i], sH[64 + i]);
#pragma unroll
                for (int n = 0; n < 4; n++) if (m[e] > NEG) z[e] += ex2(t[n][2 * e] - m[e]) + ex2(t[n][2 * e + 1] - m[e]);
                z[e] += shx(z[e], 1); z[e] += shx(z[e], 2);
                if (tq == 0) sH[128 + 64 * h + i] = z[e];
            }
            __syncthreads();
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int i = 16 * ng + g + 8 * e;
                const float mm = m[e] > NEG ? m[e] : 0.f, l = m[e] > NEG ? log2f(sH[128 + i] + sH[192 + i]) : 0.f;           // (two steps: S - m is exact where it counts)
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const float2 v = make_float2(t[n][2 * e] - mm - l, t[n][2 * e + 1] - mm - l);
                    const int c = 32 * h + 8 * n + 2 * tq;
                    const long up = ((long)A.up[u] + q0 + b) * NREC + i * ROW + c, down = ((long)A.down[u] + q0 + b) * NREC + c * ROW + i;
                    if (A.up[u] >= 0) *reinterpret_cast<float2*>(A.N + up) = v;
                    if (A.down[u] >= 0) { A.N[down] = v.x; A.N[down + ROW] = v.y; }
                    if (A.F) {
                        const float2 f = make_float2(ex2(v.x), ex2(v.y));
                        if (A.up[u] >= 0) *reinterpret_cast<float2*>(A.F + up) = f;
                        if (A.down[u] >= 0) { A.F[down] = f.x; A.F[down + ROW] = f.y; }
                    }
                }
            }
            __syncthreads();
        }
    }
    if (!sums) return;
#pragma unroll
    for (int v = 0; v < QW; v++) {                                        // ---- the parts of a wide sum's normalizers
        const int q = w + (NT / 32) * v;
        const float2 l = prior(v);
        const float m = wmax(fmaxf(l.x, l.y)), e = m > NEG ? HEAD - m : 0.f;
        if (q >= nq) continue;
        *reinterpret_cast<float2*>(&sY[q][2 * lane]) = make_float2(part_of(l.x, e), part_of(l.y, e));
        if (lane == 0) sM[q] = m;
    }
    __syncthreads();
    tile_sums(S, s.C, s.cs, s.crow, s.n, k, A.P + (long)A.z[u] * A.B * A.np * 64, A.np, q0, nq, sY, sM);
}
constexpr int TABLE_WORDS = 256 + 2 * QM * TN + QM;                        // what a tile needs past its factors, in their place

// the parts of the normalizers put together: a CTA four samples of a sum, a warp eight nodes of each, a lane a part (np <= 32); or those the session keeps, brought together
__global__ void __launch_bounds__(NT) lw_norms_kernel(const __grid_constant__ Norms A) {
    const int z = blockIdx.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5, i = 8 * w + (lane >> 2), n = 2 * A.tiles[z];
    pdl_trigger();
    pdl_wait();
    if (!n) {
        for (int e = threadIdx.x >> 6; e < 4; e += 4) {
            const long b = 4 * blockIdx.x + e;
            const int k = threadIdx.x & 63;
            if (b < A.B) A.Z[((long)z * A.B + b) * 64 + k] = k < A.M[z] ? A.nz[(long)(A.row[z] + k) * A.BS + (A.map[z] ? A.map[z][b] - A.b0 : b)] : NEG;
        }
        return;
    }
    float v[4][8];
#pragma unroll
    for (int e = 0; e < 4; e++) {
        const float* const p = A.P + (((long)z * A.B + min(4 * (int)blockIdx.x + e, A.B - 1)) * A.np + lane) * 64 + 8 * w;
        const float4 x = lane < n ? *reinterpret_cast<const float4*>(p) : make_float4(NEG, NEG, NEG, NEG), y = lane < n ? *reinterpret_cast<const float4*>(p + 4) : make_float4(NEG, NEG, NEG, NEG);
        v[e][0] = x.x; v[e][1] = x.y; v[e][2] = x.z; v[e][3] = x.w; v[e][4] = y.x; v[e][5] = y.y; v[e][6] = y.z; v[e][7] = y.w;
    }
#pragma unroll 1
    for (int e = 0; e < 4; e++) {
        const long b = 4 * blockIdx.x + e;
        const float o = e == 0 ? scatter8<true>(v[0], lane) : e == 1 ? scatter8<true>(v[1], lane) : e == 2 ? scatter8<true>(v[2], lane) : scatter8<true>(v[3], lane);
        if ((lane & 3) == 0 && b < A.B) { A.Z[((long)z * A.B + b) * 64 + i] = o; if (i < A.M[z]) A.nz[(long)(A.row[z] + i) * A.BS + b] = o; }
    }
}

// ---- WALK. The cluster's barrier, its two halves: what lies between them waits for nobody. A CTA gives the others nothing but what it has
// left in its own shared memory (they read it there), so its release is for that memory alone
__device__ __forceinline__ void meet() {
#if __CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 7)
    asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#else
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void met() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
template <class T_> __device__ __forceinline__ T_ theirs(const T_* p, int rank) { return *cg::cluster_group::map_shared_rank(const_cast<T_*>(p), rank); }         // *p in another CTA's shared memory
__device__ __forceinline__ float vol(const float* p) { return *const_cast<const volatile float*>(p); }                 // (may have been written in this launch, by this CTA)
__device__ __forceinline__ void vol(float* p, float v) { *const_cast<volatile float*>(p) = v; }
__device__ __forceinline__ float2 ld2(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ __forceinline__ void st2(float* p, float2 v) { *reinterpret_cast<float2*>(p) = v; }

struct __align__(16) WalkSm {
    float T[64][ROW], M[64];                                              // the tile's factors, what a node's are relative to
    float y[QC][YROW];                                                    // the samples' factors of the tile's children, each with its Gumbel, then their largest
    float N[64][ROW];                                                     // a step's log-probabilities
    unsigned long long mb[2];                                             // the copies' barriers: T and y's, N's
    Program p;
    float e[64][QC + 4];                                                  // the samples' weights over the tile's factors
    uint2 tk[2][QC][8];                                                   // a sample's best tickets, order and child: the tile's warps' -- of an answer and of the one before, which other CTAs may be reading still
    float w[OWN][64], u[OWN][64]; int got[WANS][OWN];                     // of the samples this CTA owns: W; the sums of the last step down; what they have drawn
    float in[64], v[64], up[USLOT][64];                                   // a sample's vectors: the insides of the variable drawn last, what a step is made from, the insides made on the way
    const WalkArgs* args;                                                 // where the launch's arguments are, for what is out of line. (Handed on as `&A` ptxas 13.1 takes that for an address on the stack: illegal reads)
};
static_assert(sizeof(WalkSm) <= SMEM_MOST, "a CTA's shared memory");
__device__ __forceinline__ void bulk_expect(unsigned long long* mb, int bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su(mb)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void bulk(void* to, const void* from, int bytes, unsigned long long* mb) {
#if __CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 7)
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(su(to)), "l"(from), "r"(bytes), "r"(su(mb)) : "memory");
#else
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(su(to)), "l"(from), "r"(bytes), "r"(su(mb)) : "memory");
#endif
}
__device__ __forceinline__ void bulk_here(unsigned long long* mb, int phase) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}" ::"r"(su(mb)), "r"(phase & 1) : "memory");
}
// The tables of the owner's steps, one after the other in the same place: asked for by one thread, once everybody is done with the one before
struct Steps {
    int asked, seen;
    template <class Sm> __device__ __forceinline__ void ask(const float* N, Sm& s) {
        if (threadIdx.x == 0) { if (seen < asked) bulk_here(&s.mb[1], asked - 1); bulk_expect(&s.mb[1], NREC * 4); bulk(s.N, N, NREC * 4, &s.mb[1]); }
        asked++;
    }
    template <class Sm> __device__ __forceinline__ void here(Sm& s) { bulk_here(&s.mb[1], asked - 1); seen = asked; }
};
// answer a's tile, into the places of the one before
__device__ __forceinline__ void tile_ask(const WalkArgs& A, const WAnswer& a, int k, int q0, int nq, WalkSm& s) {
    if (threadIdx.x) return;
    const TileHead t = a.t;
    bulk_expect(&s.mb[0], TREC * 4 + nq * YROW * 4);
    bulk(s.T, A.T + (long)(t.tile + min(k, t.tiles - 1)) * TREC, TREC * 4, &s.mb[0]);
    bulk(s.y, t.Y + ((long)k * A.B + q0) * YROW, nq * YROW * 4, &s.mb[0]);
}

// a vector of 64 logs, a lane of the first warp two of them, relative to their largest
__device__ __forceinline__ float2 level(float2 v) {
    const float m = wmax(fmaxf(v.x, v.y)), o = m > NEG ? m : 0.f;
    return make_float2(v.x - o, v.y - o);
}
// ---- what is rare, out of line
// log2 of a step's sums, a warp four of them, a lane its warp's (lane / 8)-th, made relative to their largest terms
__device__ __noinline__ float far_rows(const float* p, float2 v) {
    float to = NEG;
#pragma unroll 1
    for (int r = 0; r < 4; r++) {
        const float2 l = ld2(p + r * ROW);
        const float t0 = l.x + v.x, t1 = l.y + v.y, m = wmax(fmaxf(t0, t1)), o = m > NEG ? m : 0.f, u = o + log2f(wsum(ex2(t0 - o) + ex2(t1 - o)));
        if ((threadIdx.x & 31) >> 3 == r) to = u;
    }
    return to;
}
// what the variable of the wide sum that is read has taken, where it is not the one drawn last
__device__ __noinline__ long seen_of(const WalkArgs* A, const WAnswer* a, const WalkSm* s, long b, int i) { return a->drawn >= 0 ? (long)s->got[a->drawn][i] : A->x[b * A->xs + a->from_var]; }
// log2 of the sum of a message (0 of one that is all 0: the evidence impossible)
__device__ __noinline__ float total_of(float2 lo) { const float u = wsum(ex2(lo.x) + ex2(lo.y)); return u > 0.f ? log2f(u) : 0.f; }
// the message an answer begins with, kept by the session
__device__ __noinline__ float2 start_of(const WalkArgs* A, const WAnswer* a, long b) {
    const int j = 2 * (threadIdx.x & 31);
    const float* const o = a->o.from + (a->orow ? a->orow[b] - A->b0 : b);
    return make_float2(j < a->o.M0 ? vol(o + j * A->BS) * LOG2E : NEG, j + 1 < a->o.M0 ? vol(o + (j + 1) * A->BS) * LOG2E : NEG);
}
// what stands beside a step at the lane's two children
__device__ __noinline__ float2 beside_of(const WalkArgs* A, int l, const WalkSm* s, long b, int i) {
    const int j = 2 * (threadIdx.x & 31);
    const long BS = A->BS;
    float2 u = make_float2(0.f, 0.f);
    const WStep& T = s->p.st[l];
    if (j >= (T.how & UP ? T.ins : T.outs)) return u;
#pragma unroll 1
    for (int e = 0; e < T.nby; e++) {
        const Beside& f = A->by[T.by + e];
        if (f.kind == SEEN) {
            const long x = f.from >= 0 ? (long)s->got[f.from][i] : A->x[b * A->xs + f.var];
            u.x += log2f(__ldg(f.cat + __ldg(f.pid + j) + x)); u.y += log2f(__ldg(f.cat + __ldg(f.pid + j + 1) + x));
            continue;
        }
        const int2 at = f.at ? __ldg(reinterpret_cast<const int2*>(f.at + j)) : make_int2(j, j + 1);
        if (f.kind == HERE) { const float* const p = f.from < 0 ? s->in : s->up[f.from]; u.x += p[at.x]; u.y += p[at.y]; }
        else { const float* const p = f.cat + (f.map ? f.map[b] - A->b0 : b); u.x += vol(p + at.x * BS) * LOG2E; u.y += vol(p + at.y * BS) * LOG2E; }
    }
    return u;
}
// the insides of wide sum number e of the launch's list, over its normalizers: the column of the value its variable has taken
__device__ __noinline__ float2 read_of(const WalkArgs* A, int e, const WalkSm* s, long b, int i) {
    const int j = 2 * (threadIdx.x & 31);
    const WRead& f = A->read[e];
    const long x = f.from >= 0 ? (long)s->got[f.from][i] : A->x[b * A->xs + f.var];
    const float *const p = f.S + (x >> 6) * 4096 + j * 64 + (x & 63), *const c = f.C + (f.crow ? f.crow[b] : b) * f.cs + x, *const q = f.Z + b * 64 + j;
    const float v0 = __ldg(p), v1 = __ldg(p + 64), v2 = __ldg(c) * LOG2E;
    const float2 z = ldg2(q);
    return make_float2(z.x > NEG ? v0 + v2 - z.x : NEG, z.y > NEG ? v1 + v2 - z.y : NEG);
}
// ---- a sample's steps, from the variable drawn last (x1: by the answer before) to the weights of the wide sum above the target: the i-th this CTA owns
__device__ __forceinline__ void walk_steps(const WalkArgs& A, const WAnswer& a, long b, int i, int x1, WalkSm& s, Steps& n, float2 z, float2 fz) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, j = 2 * lane;
    const bool one = w == 0;
    const long BS = A.BS;
    const OwnHead o = a.o;
    auto keep = [&](float* to, float2 v, int many) {                      // (the session's rows of a message)
        to += b + j * BS;
        if (j < many) vol(to, v.x * LN2);
        if (j + 1 < many) vol(to + BS, v.y * LN2);
    };
    float2 lo, in = make_float2(0.f, 0.f);
    if (one) {
        lo = make_float2(j < o.M0 ? 0.f : NEG, j + 1 < o.M0 ? 0.f : NEG);
        if (__builtin_expect(o.from != nullptr, 0)) lo = start_of(s.args, &a, b);
        if (o.seen) {                                                     // the insides of the variable's wide sum: one child's column, over the normalizers
            const long x = __builtin_expect(o.seen == 2, 0) ? seen_of(s.args, &a, &s, b, i) : (long)x1, row = __builtin_expect(o.crow != nullptr, 0) ? o.crow[b] : b;
            const float *const p = o.S + (x >> 6) * 4096 + j * 64 + (x & 63), *const c = o.C + row * o.cs + x;
            const float v0 = __ldg(p), v1 = __ldg(p + 64), v2 = __ldg(c) * LOG2E;
            in = make_float2(fz.x > NEG ? v0 + v2 - fz.x : NEG, fz.y > NEG ? v1 + v2 - fz.y : NEG);
            st2(&s.in[j], in);
            if (o.in) keep(o.in, in, o.M);
        }
    }
#pragma unroll 1
    for (int l = o.s0; l < o.end; l++) {
        const WStep T = s.p.st[l];
        const int how = T.how;
        const bool up = how & UP;
        if (__builtin_expect(how & READ, 0)) {
            if (one) { const float2 u = read_of(s.args, T.by, &s, b, i); st2(&s.up[T.slot][j], u); if (T.out) keep(T.out, u, T.outs); }
            continue;
        }
        float2 by = make_float2(0.f, 0.f);
        if (how & IN) by = in;
        if (__builtin_expect(how & MORE, 0)) {
            __syncthreads();
            if (one) { const float2 v = beside_of(s.args, l, &s, b, i); by.x += v.x; by.y += v.y; }
        }
        if (!(how & AGAIN)) {                                             // ---- the step's sums: a warp four of them, a lane two terms of each
            if (one) st2(&s.v[j], up ? level(make_float2(j < T.ins ? by.x : NEG, j + 1 < T.ins ? by.y : NEG)) : lo);      // (relative to their largest: a message is stored up to a factor)
            n.here(s);
            __syncthreads();
            const float2 v = ld2(&s.v[j]);
            float2 p[4];
            float c[4];
#pragma unroll
            for (int r = 0; r < 4; r++) p[r] = ld2(&s.N[4 * w + r][j]);
#pragma unroll
            for (int r = 0; r < 4; r++) c[r] = ex2(p[r].x + v.x) + ex2(p[r].y + v.y);
            const bool h = lane & 16, g = lane & 8;
            const float a0 = (h ? c[2] : c[0]) + shx(h ? c[0] : c[2], 16), a1 = (h ? c[3] : c[1]) + shx(h ? c[1] : c[3], 16);
            float u = (g ? a1 : a0) + shx(g ? a0 : a1, 8);
#pragma unroll
            for (int e = 4; e; e >>= 1) u += shx(u, e);
            const int r = 4 * w + (lane >> 3);
            const float t = __builtin_expect(__any_sync(FULL, u < SURE_STEP && r < T.outs), 0) ? far_rows(&s.N[4 * w][j], v) : log2f(u);
            if ((lane & 7) == 0) { if (up) s.up[T.slot][r] = t; else s.u[i][r] = t; }
            __syncthreads();
            if (__builtin_expect(T.next >= 0, 0)) n.ask(s.p.st[T.next].N + b * s.p.st[T.next].ns, s);             // (the answer's next table)
        }
        if (one) {
            const float2 u = up ? ld2(&s.up[T.slot][j]) : ld2(&s.u[i][j]);
            if (!up) lo = how & (IN | MORE) ? level(make_float2(u.x + by.x, u.y + by.y)) : u;                              // (the sums over a message whose largest is 1, of probabilities, need no levelling)
            if (T.out) keep(T.out, up ? u : lo, T.outs);
        }
    }
    if (one) {                                                            // W: the message over the normalizers (and its sum, where the conditional is asked for)
        if (__builtin_expect(o.q != nullptr, 0)) { const float t = total_of(lo); lo.x -= t; lo.y -= t; }
        st2(&s.w[i][j], make_float2(z.x > NEG ? lo.x - z.x : NEG, z.y > NEG ? lo.y - z.y : NEG));
    }
}

// the answer of a tile where a factor could be past fp32: each term's exponential its own; log2 of a term is at most 0
__device__ __noinline__ void far_tile(const WalkArgs* A, const WAnswer* a, int k, int q0, int nq, WalkSm* s, int odd) {
    const int r = threadIdx.x >> 5, lane = threadIdx.x & 31, w = r & 7, g = lane >> 2, tq = lane & 3, c = 64 * k + 8 * w + 2 * tq, G = 1 << A->lg, n = a->t.n;
    const float* const S = A->S + (long)(a->t.tile + k) * 4096 + 8 * w + 2 * tq;
#pragma unroll 1
    for (int q = r >> 3; q < nq; q += 2) {
        const float* const C = a->Cw ? a->Cw + (a->croww ? a->croww[q0 + q] : (long)(q0 + q)) * a->csw : nullptr;
        const float y0 = c < n ? (C ? C[c] * LOG2E : 0.f) : NEG, y1 = c + 1 < n ? (C ? C[c + 1] * LOG2E : 0.f) : NEG;
        float d0 = 0.f, d1 = 0.f;
#pragma unroll 1
        for (int i = g; i < 64; i += 8) { const float2 v = ldg2(S + i * 64); const float o = theirs(&s->w[q >> A->lg][i], (k & ~(G - 1)) + (q & (G - 1))); d0 += ex2(o + (v.x + y0)); d1 += ex2(o + (v.y + y1)); }
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) { d0 += shx(d0, o); d1 += shx(d1, o); }
        const float v = g & 1 ? d1 : d0;
        unsigned o = 0;
        if (g < 2 && c + g < n) {
            if (a->t.q) a->t.q[(long)(q0 + q) * n + c + g] = v;
            o = order_of(v, s->y[q][2 * (8 * w + 2 * tq + g) + 1]);
        }
        unsigned m = o;
#pragma unroll
        for (int e = 16; e; e >>= 1) m = max(m, __shfl_xor_sync(FULL, m, e));
        if (o == m && (o || lane == 0)) s->tk[odd][q][w] = make_uint2(o, o ? c + g : 0);
    }
}
// ---- the target's conditional at this tile's children, and every sample's best ticket among them: a half of the CTA every other four samples
__device__ __forceinline__ void walk_answer(const WalkArgs& A, const WAnswer& a, int k, int q0, int nq, WalkSm& s, int odd) {
    const int r = threadIdx.x >> 5, lane = threadIdx.x & 31, half = r >> 3, w = r & 7, g = lane >> 2, tq = lane & 3, G = 1 << A.lg, n = a.t.n;
    float* const out = a.t.q;
    bool far = false;
    if (r < nq) {
        float2 o[QWW];
#pragma unroll
        for (int u = 0; u < QWW; u++)                                     // the samples' weights from the nearest of their owners, each read once in a CTA
            if (r + NWW * u < nq) o[u] = theirs(reinterpret_cast<const float2*>(&s.w[(r + NWW * u) >> A.lg][2 * lane]), (k & ~(G - 1)) + ((r + NWW * u) & (G - 1)));
        const float2 m = ld2(&s.M[2 * lane]);
#pragma unroll
        for (int u = 0; u < QWW; u++) {                                   // ... over this tile's factors
            const int q = r + NWW * u;
            if (q >= nq) continue;
            const float my = s.y[q][2 * TN], e0 = o[u].x + m.x + my, e1 = o[u].y + m.y + my;
            far = far || fmaxf(e0, e1) > FAR_Q;
            s.e[2 * lane][q] = ex2(e0 - 2.f * HEAD_Q); s.e[2 * lane + 1][q] = ex2(e1 - 2.f * HEAD_Q);
        }
    }
    if (__builtin_expect(__syncthreads_or(far), 0)) { far_tile(s.args, &a, k, q0, nq, &s, odd); return; }
#pragma unroll 1
    for (int q4 = 4 * half; q4 < nq; q4 += 8) {
        float c[8];                                                       // (sample u's at the lane's two children: 2 u, 2 u + 1)
        float4 e[8];
        float2 t[8];
#pragma unroll
        for (int v = 0; v < 8; v++) { e[v] = *reinterpret_cast<const float4*>(&s.e[8 * v + g][q4]); t[v] = ld2(&s.T[8 * v + g][8 * w + 2 * tq]); }
#pragma unroll
        for (int v = 0; v < 8; v++) c[v] = 0.f;
#pragma unroll
        for (int v = 0; v < 8; v++) {
            c[0] = fmaf(e[v].x, t[v].x, c[0]); c[1] = fmaf(e[v].x, t[v].y, c[1]); c[2] = fmaf(e[v].y, t[v].x, c[2]); c[3] = fmaf(e[v].y, t[v].y, c[3]);
            c[4] = fmaf(e[v].z, t[v].x, c[4]); c[5] = fmaf(e[v].z, t[v].y, c[5]); c[6] = fmaf(e[v].w, t[v].x, c[6]); c[7] = fmaf(e[v].w, t[v].y, c[7]);
        }
        // the lanes g apart hold parts of the same eight sums: each ends with one of them whole, number g -- of sample g / 2 at child j --, and draws for it
        const int q = q4 + (g >> 1), j = 8 * w + 2 * tq + (g & 1), at = 64 * k + j;
        const float2 y = ld2(&s.y[min(q, QC - 1)][2 * j]);
#pragma unroll
        for (int h = 4, o = 16; h; h >>= 1, o >>= 1) {
            const bool up = lane & o;
#pragma unroll
            for (int v = 0; v < h; v++) { const float mine = up ? c[v + h] : c[v], other = up ? c[v] : c[v + h]; c[v] = mine + shx(other, o); }
        }
        const float v = c[0] * y.x;
        const unsigned o = q < nq && at < n ? order_of(v, y.y) : 0u;
        if (__builtin_expect(out != nullptr, 0)) { if (q < nq && at < n) out[(long)(q0 + q) * n + at] = v; }
        unsigned best = o;
#pragma unroll
        for (int e_ = 4; e_; e_ >>= 1) best = max(best, __shfl_xor_sync(FULL, best, e_));
        if (o == best && (o || (lane & 7) == 0) && q < nq) s.tk[odd][q][w] = make_uint2(o, o ? at : 0);
    }
}
// what a sample drew, the first warp's: the best of the tiles' warps', a tile's eight at a time
__device__ __forceinline__ int walk_drawn(int q, int K, const WalkSm& s, int odd) {
    const int lane = threadIdx.x & 31;
    uint2 t[KMOST];
#pragma unroll
    for (int e = 0; e < KMOST; e++) { t[e] = make_uint2(0, 0); if (e < K) t[e] = theirs(&s.tk[odd][q][lane & 7], e); }
#pragma unroll
    for (int h = KMOST / 2; h; h >>= 1)
#pragma unroll
        for (int e = 0; e < h; e++) if (t[e + h].x > t[e].x) t[e] = t[e + h];
    unsigned best = t[0].x;
#pragma unroll
    for (int e = 4; e; e >>= 1) best = max(best, __shfl_xor_sync(FULL, best, e));
    return (int)__shfl_sync(FULL, t[0].y, 31 - __clz(__ballot_sync(FULL, t[0].x == best)));
}

__global__ void __launch_bounds__(NTW, 1) lw_walk_kernel(const __grid_constant__ WalkArgs A) {
    extern __shared__ __align__(128) unsigned raw[];
    WalkSm& s = *reinterpret_cast<WalkSm*>(raw);
    const int K = 1 << A.lk, G = 1 << A.lg, k = blockIdx.x & (K - 1), q0 = (int)(blockIdx.x >> A.lk) * A.R, nq = min(A.R, A.B - q0), na = A.na;      // (a cluster: K consecutive CTAs)
    const int mine = k & (G - 1), j = 2 * (threadIdx.x & 31);             // the first sample it owns, if there are so many
    const long b1 = min(q0 + mine, A.B - 1);
    const bool one = threadIdx.x < 32, apart = G > 1;
    Steps n = {0, 0};
    float2 z = make_float2(0.f, 0.f), fz = z;                             // the normalizers of the sum above the target, of the one that is read: of the sample at hand
    auto norms = [&](const WAnswer& a, long b) { const float *const p = a.Zw + b * 64 + j, *const q = a.Zf + b * 64 + j; z = ldg2(p); fz = ldg2(q); };
    if (threadIdx.x < 2) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(su(&s.mb[threadIdx.x])) : "memory");
    for (int i = threadIdx.x; i < (int)sizeof(Program) / 8; i += NTW) reinterpret_cast<long*>(&s.p)[i] = reinterpret_cast<const long*>(&A.p)[i];
    if (threadIdx.x == 0) s.args = &A;
    pdl_wait();
    __syncthreads();
    tile_ask(A, s.p.a[0], k, q0, nq, s);
    n.ask(s.p.a[0].N + b1 * s.p.a[0].ns, s);
    if (one) norms(s.p.a[0], b1);
    meet(); met();
#pragma unroll 1
    for (int ans = 0;; ans++) {
        const WAnswer& a = s.p.a[ans];
#pragma unroll 1
        for (int q = mine, i = 0; q < nq; q += G, i++) {                  // ---- owner
            const long b = q0 + q;
            int x1 = 0;
            if (ans && one) {
                x1 = walk_drawn(q, K, s, ~ans & 1);
                if (threadIdx.x == 0) { s.got[ans - 1][i] = x1; if (k < G) A.x[b * A.xs + s.p.a[ans - 1].t.var] = x1; }
            }
            if (ans == na) continue;
            if (__builtin_expect(i > 0, 0)) { __syncthreads(); n.ask(a.N + b * a.ns, s); if (one) norms(a, b); }      // (a sample more: its own first table and normalizers)
            walk_steps(A, a, b, i, x1, s, n, z, fz);
        }
        if (ans == na) break;
        if (apart) meet(); else __syncthreads();
        if (ans + 1 < na) { n.ask(s.p.a[ans + 1].N + b1 * s.p.a[ans + 1].ns, s); if (one) norms(s.p.a[ans + 1], b1); }
        if (apart) met();
        bulk_here(&s.mb[0], ans);
        if (k < a.t.tiles) walk_answer(A, a, k, q0, nq, s, ans & 1);      // ---- tile
        else if (one) for (int q = 0; q < nq; q++) s.tk[ans & 1][q][threadIdx.x & 7] = make_uint2(0, 0);
        __syncthreads();                                                  // (the tables are done with)
        meet();
        if (ans + 1 < na) tile_ask(A, s.p.a[ans + 1], k, q0, nq, s);
        met();
    }
    meet(); met();                                                        // (nobody leaves while its shared memory is read)
}

#include "lowrank_beam.cuh"

// ---- host: a list of answers, built once a plan, run every call
struct Walk {
    struct OneStep { int sum, up, out, slot; bool again; int var; bool z, made; std::vector<BesideSpec> by; };                 // (var: of a sum read, -1: a step)
    struct One { int var = 0, start = -1, start_at = -1, M0 = 1, seen = -1, seen_var = 0, seen_row = -1, wide = -1, row = -1; bool seen_z = false, seen_made = false, z = false; std::vector<OneStep> st; };
    // a sum whose prior the model makes on the way (BEAM's): by the answer `at`, its function's output `out`, [rows, n], after stage `stage`
    struct Prior { int at = -1, out = 0, stage = 0, n = 0; float* g = nullptr; };
    // what a call's sums come to; then a launch's part of it: samples b0 .. b0 + B, its tables in `m`
    struct Called {
        std::vector<Sum> all, sm;
        std::vector<int> z, kept;                                         // the normalizers' places in Z: those made here, by sum; those the session keeps, by the answer that reads them, then by the `read`
        std::vector<bool> ups, downs, wide;
        std::vector<Prior> priors;
        int rank = 0, np = 2, lk = 0, nz = 0, K = 1;
        bool beam = false;                                                // (BEAM's: the steps' tables as probabilities, the scores a child at a time)
        long BB = 0, b0 = 0, B = 0, aN = 0, aF = 0, aR = 0, aU = 0, aZ = 0, aY = 0;
        torch::Tensor room;
        float* m = nullptr; const float* none = nullptr;
        std::unique_ptr<Tables> T = std::make_unique<Tables>();
        const long* column(const torch::Tensor& map) const { const long* p = Path::column(map, BB); return p ? p + b0 : nullptr; }
    };
    std::vector<std::shared_ptr<SumSpec>> sums;
    std::vector<int> first;                                               // a sum's first tile
    torch::Tensor zeros;                                                  // (what is read where there is nothing to read)
    std::vector<One> an;
    int tiles = 0, steps = 0, besides = 0, reads = 0;

    static int tiles_of(const SumSpec& s) { return (s.N + TN - 1) / TN; }
    int sum(std::shared_ptr<SumSpec> s) {
        TORCH_CHECK((int)sums.size() < WSUM && tiles + tiles_of(*s) <= WTILE, "a walk's sums");
        sums.push_back(s); first.push_back(tiles); tiles += tiles_of(*s);
        return (int)sums.size() - 1;
    }
    // start: the session's row of the outsides it begins with (-1: the root's); start_at: the answer of this launch that makes them (-1: the session has them)
    void answer(int var, int start, int M0, int start_at) { TORCH_CHECK((int)an.size() < WANS, "a walk's answers"); One a; a.var = var; a.start = start; a.M0 = M0; a.start_at = start_at; an.push_back(a); }
    // z: whether the sum has normalizers; made: here, where the session has none yet
    void seen(int sum_, int var, int row, bool z, bool made) { One& a = an.back(); a.seen = sum_; a.seen_var = var; a.seen_row = row; a.seen_z = z; a.seen_made = made; }
    // again: from the same message as the step down before it, whichever answer's; slot: where a step up leaves its insides at hand
    void step(int sum_, bool up, int out, bool again, int slot) {
        TORCH_CHECK(++steps <= WSTEP && sums.at(sum_)->N <= 64 && slot >= 0 && slot < USLOT && !(up && again), "a walk's steps");
        an.back().st.push_back({sum_, up, out, slot, again, -1, false, false, {}});
    }
    // a wide sum besides the one `seen`: its insides at its variable's value left in `slot`
    void read(int sum_, int var, int out, bool z, bool made, int slot) {
        TORCH_CHECK(++steps <= WSTEP && ++reads <= WREAD && slot >= 0 && slot < USLOT, "a walk's sums read");
        an.back().st.push_back({sum_, 1, out, slot, false, var, z, made, {}});
    }
    // at: the group's node at each child (int32; empty: the child's own number), or the input nodes' first parameters; made: of a group whose insides this answer has made: their slot (-1: the variable's drawn last)
    void beside(int kind, torch::Tensor at, int base, torch::Tensor cat, int var, int made) {
        auto& t = an.back().st.back();
        TORCH_CHECK(++besides <= WBY && at.is_cuda() && (at.numel() == sums[t.sum]->N || (kind != SEEN && at.numel() == 0)) && at.scalar_type() == (kind == SEEN ? torch::kInt64 : torch::kInt32), "what stands beside a step: an entry a child");
        t.by.push_back({kind, base, var, made, at, cat});
    }
    void above(int sum_, int row, bool z) { an.back().wide = sum_; an.back().row = row; an.back().z = z; }
    // the first n answers alone
    void cut(int n) { an.resize(n); steps = besides = reads = 0; for (auto& a : an) for (auto& t : a.st) { steps++; reads += t.var >= 0; besides += (int)t.by.size(); } }
    // the answer before `i` that variable `var` was drawn by, or -1
    int drawn(int var, int i) const { for (int k = i - 1; k >= 0; k--) if (an[k].var == var) return k; return -1; }

    // ts: the sums' tensors in their order; maps: two a sum (Path::run's), or none; which of them the model makes the priors of
    Called open(const std::vector<torch::Tensor>& ts, const std::vector<torch::Tensor>& maps, std::vector<Prior> priors, long BB, int least, const torch::TensorOptions& o) {
        Called c;
        const int na = (int)an.size(), ns = (int)sums.size();
        TORCH_CHECK(na >= 1 && (maps.empty() || (int)maps.size() == 2 * ns), "two maps a sum");
        c.BB = BB; c.all.resize(ns); c.z.assign(ns, -1); c.kept.assign(na + reads, -1); c.ups.assign(ns, false); c.downs.assign(ns, false); c.wide.assign(ns, false);
        priors.resize(ns); c.priors = std::move(priors); c.lk = least;
        size_t at = 0, which = 0;
        for (int i = 0; i < ns; i++) {
            bool shared;
            c.all[i] = Path::fill(*sums[i], ts, at, maps, which, BB, shared);
            TORCH_CHECK(shared || BB == 1, "a walk's samples share the factors");
            if (c.priors[i].at >= 0) { c.all[i].C = nullptr; c.all[i].crow = nullptr; c.all[i].cs = 0; }
            c.rank = std::max(c.rank, sums[i]->rank());
        }
        TORCH_CHECK(at == ts.size(), "the call's tensors: as many as its sums take");
        auto normal = [&](int u) { c.np = std::max(c.np, 2 * tiles_of(*sums[u])); if (c.z[u] < 0) c.z[u] = c.nz++; };
        for (auto& a : an) {
            while ((1 << c.lk) < tiles_of(*sums.at(a.wide))) c.lk++;
            c.wide[a.wide] = true;
            if (a.seen >= 0) c.wide[a.seen] = true;
            if (a.z) normal(a.wide);
            if (a.seen_made) normal(a.seen);
            for (auto& u : a.st) {
                if (u.var < 0) { if (!u.again) (u.up ? c.ups : c.downs)[u.sum] = true; continue; }
                c.wide[u.sum] = true;
                if (u.made) normal(u.sum);
            }
        }
        for (int i = 0; i < na; i++) if (an[i].seen >= 0 && an[i].seen_z && c.z[an[i].seen] < 0) c.kept[i] = c.nz++;
        { int e = na; for (auto& a : an) for (auto& u : a.st) if (u.var >= 0) { if (u.z && c.z[u.sum] < 0) c.kept[e] = c.nz++; e++; } }
        c.K = 1 << c.lk;
        TORCH_CHECK(c.K <= KMOST && c.nz <= ZMOST, "a cluster's tiles, the sums with normalizers");
        for (int i = 0, t = 0; i < ns; i++) for (int j = 0; j < tiles_of(*sums[i]); j++, t++) { c.T->of[t] = (unsigned char)i; c.T->tile[t] = (unsigned char)j; }
        if (!zeros.defined() || zeros.numel() < std::max(BMOST * 64, 1024l)) zeros = torch::zeros({std::max(BMOST * 64, 1024l)}, o);
        c.none = zeros.data_ptr<float>();
        return c;
    }
    // TABLES and NORMS for samples b0 .. b0 + B; zmaps: a column map an answer for the normalizers of the sum it reads (empty: the samples' own), then one a `read`
    void tables(Called& c, long b0, long B, const std::vector<torch::Tensor>& zmaps, const torch::Tensor& nz, const std::vector<int64_t>& rng, cudaStream_t st) {
        const int na = (int)an.size(), ns = (int)sums.size(), K = c.K;
        TORCH_CHECK((int)rng.size() == na && (int)zmaps.size() == na + reads, "a number an answer, a map a sum read");
        Tables& T = *c.T;
        c.b0 = b0; c.B = B; c.sm = c.all;
        for (auto& s : c.sm) if (s.C && s.cs) { if (s.crow) s.crow += b0; else s.C += b0 * s.cs; }
        // ---- the tables' room: one piece of memory, the same for every launch of the call
        long slots = 0, len = 0;
        for (int i = 0; i < ns; i++) for (int up = 0; up < 2; up++) { const bool on = up ? c.ups[i] : c.downs[i]; (up ? T.up : T.down)[i] = on ? (int)slots : -1; if (on) slots += c.sm[i].C && c.sm[i].cs ? B : 1; }
        auto take = [&](long n) { const long p = len; len += (n + 31) / 32 * 32; return p; };
        const long aS = take(tiles * 4096l), aT = take(tiles * (long)TREC), aP = take(c.nz * B * c.np * 64);
        c.aN = take(slots * NREC); c.aF = c.beam ? take(slots * NREC) : c.aN; c.aR = c.beam ? take(tiles * 4096l) : aS; c.aU = c.beam ? take(tiles * (long)NREC) : 0; c.aZ = take(c.nz * B * 64); c.aY = take(na * B * K * YROW);
        if (!c.room.defined() || c.room.numel() < len) c.room = torch::empty({len}, zeros.options());
        float* const m = c.m = c.room.data_ptr<float>();
        for (int i = 0; i < ns; i++) { T.s[i] = c.sm[i]; T.z[i] = (short)c.z[i]; T.scores[i] = !c.wide[i] ? 0 : c.priors[i].at >= 0 ? 2 : 1; }
        for (int i = 0; i < na; i++) { T.wide[i] = (unsigned char)an[i].wide; T.rng[i] = (unsigned long long)rng[i] * 0x9E3779B97F4A7C15ull + 1ull; }
        T.S = m + aS; T.T = m + aT; T.N = m + c.aN; T.P = m + aP; T.F = c.beam ? m + c.aF : nullptr; T.R = c.beam ? m + c.aR : nullptr; T.U = c.beam ? m + c.aU : nullptr; T.Y = m + c.aY; T.b0 = b0; T.tiles = tiles; T.K = K; T.B = (int)B; T.np = c.np;
        T.Q = Path::per(tiles + na * K, B);
        const int kp = pad(c.rank);
        const dim3 grid(tiles + na * K, (unsigned)((B + T.Q - 1) / T.Q));
        RUN(lw_tables_kernel, kp, std::max(TABLE_WORDS - words(kp), 0), 1, grid, NT, T, false)
        if (!c.nz) return;
        Norms N{};
        N.P = m + aP; N.Z = m + c.aZ; N.nz = nz.data_ptr<float>() + b0; N.BS = nz.size(1); N.b0 = b0; N.B = (int)B; N.np = c.np;
        auto made = [&](int sum_, int row) { const int e = c.z[sum_]; N.row[e] = row; N.M[e] = c.sm[sum_].M; N.tiles[e] = tiles_of(*sums[sum_]); N.map[e] = nullptr; };
        auto had = [&](int e, int sum_, int row, const torch::Tensor& map) { if (e >= 0) { N.row[e] = row; N.M[e] = c.sm[sum_].M; N.tiles[e] = 0; N.map[e] = c.column(map); } };
        for (int i = 0, at_read = na; i < na; i++) {
            const One& a = an[i];
            if (a.z) made(a.wide, a.row);
            if (a.seen_made) made(a.seen, a.seen_row);
            if (a.seen >= 0) had(c.kept[i], a.seen, a.seen_row, zmaps[i]);
            for (auto& u : a.st) if (u.var >= 0) { if (u.made) made(u.sum, u.out); had(c.kept[at_read], u.sum, u.out, zmaps[at_read]); at_read++; }
        }
        launch(lw_norms_kernel, 0, dim3((unsigned)((B + 3) / 4), c.nz), NT, N, st, true);
    }
    // the answers as the kernels read them; omaps: a column map an answer for the outsides it starts from; smaps: one a factor beside a step, or none; q: where an answer's conditional goes (empty: nowhere);
    // nm, no: the session's messages. own_in, own_out: BEAM's own, `cols` columns (none: the session's are written): what the launch makes goes there, and is read there
    void program(const Called& c, WalkArgs& A, const std::vector<torch::Tensor>& omaps, const std::vector<torch::Tensor>& smaps, const std::vector<torch::Tensor>& q, const torch::Tensor& x, const torch::Tensor& miss,
                 const torch::Tensor& nm, const torch::Tensor& no, float* own_in, float* own_out, long cols) const {
        const int na = (int)an.size();
        const long b0 = c.b0, B = c.B;
        const Tables& T = *c.T;
        const float* const R = c.m + c.aR;                                // (the scores a sum's insides are read off: BEAM's a child at a time, WALK's a node at a time)
        TORCH_CHECK((int)omaps.size() == na && (smaps.empty() || (int)smaps.size() == besides), "a map an answer, a factor beside a step");
        A.S = T.S; A.T = T.T; A.BS = nm.size(1);
        A.x = x.data_ptr<int64_t>() + b0 * x.stride(0); A.xs = x.stride(0); A.miss = miss.data_ptr<bool>() + b0 * miss.stride(0); A.ms = miss.stride(0); A.b0 = b0;
        A.na = na; A.B = (int)B; A.lk = c.lk;
        float *const had_in = nm.data_ptr<float>() + b0, *const had_out = no.data_ptr<float>() + b0, *const in_ = own_in ? own_in : had_in, *const out_ = own_out ? own_out : had_out;
        const long BS = own_in ? cols : A.BS;
        int l = 0, nb = 0, listed = 0, nr = 0;
        for (int i = 0; i < na; i++) {
            const One& a = an[i];
            WAnswer& d = A.p.a[i];
            const Sum& w = c.sm[a.wide];
            d = WAnswer{};
            d.t = TileHead{first[a.wide], tiles_of(*sums[a.wide]), w.n, a.var, c.m + c.aY + i * B * c.K * YROW, q.empty() ? nullptr : q[i].data_ptr<float>() + b0 * w.n};
            d.Cw = w.C; d.csw = w.cs; d.croww = w.crow; d.Zw = a.z ? c.m + c.aZ + c.z[a.wide] * B * 64 : c.none; d.Zf = d.o.C = c.none; d.o.S = d.N = c.m; d.o.q = d.t.q;
            if (a.seen >= 0) {
                const Sum& f = c.sm[a.seen];
                const int e = a.seen_z ? (c.z[a.seen] >= 0 ? c.z[a.seen] : c.kept[i]) : -1;
                d.drawn = drawn(a.seen_var, i); d.from_var = a.seen_var; d.o.seen = i && d.drawn == i - 1 ? 1 : 2; d.o.M = f.M; d.o.S = R + first[a.seen] * 4096l;
                if (f.C) { d.o.C = f.C; d.o.cs = f.cs; d.o.crow = f.crow; }
                if (e >= 0) d.Zf = c.m + c.aZ + e * B * 64;
                if (a.seen_row >= 0) d.o.in = in_ + a.seen_row * BS;
            }
            d.from_at = own_in ? a.start_at : -1;
            d.o.s0 = l; d.o.end = l + (int)a.st.size(); d.o.M0 = a.M0; d.o.tables = 0; d.orow = c.column(omaps[i]);
            d.o.from = a.start < 0 ? nullptr : d.from_at >= 0 ? out_ + a.start * BS : had_out + a.start * A.BS;
            int last = -1;
            for (auto& t : a.st) {
                WStep& u = A.p.st[l];
                const Sum& s = c.sm[t.sum];
                if (t.var >= 0) {
                    const int e = c.z[t.sum] >= 0 ? c.z[t.sum] : c.kept[na + nr];
                    A.read[nr] = WRead{R + first[t.sum] * 4096l, s.C ? s.C : c.none, e >= 0 ? c.m + c.aZ + e * B * 64 : c.none, s.C ? s.cs : 0, s.C ? s.crow : nullptr, t.var, drawn(t.var, i)};
                    u = WStep{};
                    u.outs = s.M; u.how = READ; u.slot = t.slot; u.by = nr++; u.next = -1; u.out = t.out >= 0 ? in_ + t.out * BS : nullptr;
                    l++;
                    continue;
                }
                u.outs = t.up ? s.M : s.n; u.ins = t.up ? s.n : s.M; u.how = (t.up ? UP : 0) | (t.again ? AGAIN : 0); u.next = -1; u.slot = t.slot; u.by = listed; u.nby = u.pad = 0;
                u.N = t.again ? nullptr : c.m + (own_in ? c.aF : c.aN) + (long)(t.up ? T.up : T.down)[t.sum] * NREC; u.ns = s.C && s.cs ? NREC : 0;
                u.out = t.out >= 0 ? (t.up ? in_ : out_) + t.out * BS : nullptr;
                if (!t.again) { d.o.tables++; if (last < 0) { d.N = u.N; d.ns = u.ns; } else A.p.st[last].next = l; last = l; }
                for (const BesideSpec& b : t.by) {
                    const long* const map = smaps.empty() ? nullptr : c.column(smaps[nb]);
                    nb++;
                    if (b.kind == HERE && b.from < 0 && b.at.numel() == 0 && !(u.how & IN)) { u.how |= IN; continue; }
                    Beside& y = A.by[listed++];
                    y = Beside{};
                    y.kind = b.kind; y.var = b.var; y.from = b.kind == SEEN ? drawn(b.var, i) : b.from; y.map = map;
                    if (b.kind == SEEN) { y.pid = b.at.data_ptr<int64_t>(); y.cat = b.cat.data_ptr<float>(); }
                    else { y.at = b.at.numel() ? b.at.data_ptr<int>() : nullptr; if (b.kind == STORED) y.cat = own_in && b.from >= 0 ? in_ + b.base * BS : had_in + b.base * A.BS; }
                    u.how |= MORE; u.nby++;
                }
                l++;
            }
        }
    }
    static void evidence(const torch::Tensor& x, const torch::Tensor& miss, const torch::Tensor& nm, const torch::Tensor& no, const torch::Tensor& nz, long BB) {
        TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kInt64 && x.dim() == 2 && x.size(0) == BB && (x.size(1) == 1 || x.stride(1) == 1) && miss.is_cuda() && miss.scalar_type() == torch::kBool && miss.dim() == 2 && miss.size(0) == BB &&
                    (miss.size(1) == 1 || miss.stride(1) == 1), "the evidence: int64 and bool [B, variables]");
        TORCH_CHECK(nm.is_contiguous() && no.is_contiguous() && nz.is_contiguous() && nm.dim() == 2 && no.size(1) == nm.size(1) && nz.size(1) == nm.size(1) && BB >= 1 && BB <= nm.size(1) && nm.scalar_type() == torch::kFloat32, "the session's buffers: float32 [rows, samples]");
    }
    // a launch of clusters of K CTAs under the tail of the one before it; whole: all its CTAs at once, or none (they wait for each other)
    template <class A> static void clusters(void (*fn)(const A), const A& args, int K, int many, int threads, int bytes, cudaStream_t st, bool whole) {
        static std::map<std::pair<int, void*>, bool> ready;               // (a kernel's on a device: asked once)
        int dev;
        C10_CUDA_CHECK(cudaGetDevice(&dev));
        bool& had = ready[{dev, (void*)fn}];
        if (!had) { C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)); C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1)); had = true; }
        cudaLaunchConfig_t c = {};
        cudaLaunchAttribute la[3];
        c.gridDim = dim3((unsigned)(many * K)); c.blockDim = dim3(threads); c.dynamicSmemBytes = bytes; c.stream = st;
        la[0].id = cudaLaunchAttributeClusterDimension; la[0].val.clusterDim.x = K; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1;
        la[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; la[1].val.programmaticStreamSerializationAllowed = 1;
        la[2].id = cudaLaunchAttributeCooperative; la[2].val.cooperative = 1;
        c.attrs = la; c.numAttrs = whole ? 3 : 2;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&c, fn, args));
    }

    // how many clusters of K CTAs of `fn` a device holds at once
    template <class A> static int held(void (*fn)(const A), int K, int threads, int bytes) {
        static std::map<std::tuple<int, void*, int>, int> known;
        int dev;
        C10_CUDA_CHECK(cudaGetDevice(&dev));
        const auto at = known.emplace(std::make_tuple(dev, (void*)fn, K), 0);
        if (at.second) {
            cudaLaunchConfig_t c = {};
            cudaLaunchAttribute la[1];
            C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
            C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
            c.gridDim = dim3(K); c.blockDim = dim3(threads); c.dynamicSmemBytes = bytes;
            la[0].id = cudaLaunchAttributeClusterDimension; la[0].val.clusterDim.x = K; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1;
            c.attrs = la; c.numAttrs = 1;
            C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&at.first->second, fn, &c));
        }
        return at.first->second;
    }

    // ts, maps: `open`'s; omaps, smaps: `program`'s; zmaps, rng: `tables`' -> the draws, in x; the answers' conditionals [B, n] where `keep`
    std::vector<torch::Tensor> run(const std::vector<torch::Tensor>& ts, const std::vector<torch::Tensor>& maps, const std::vector<torch::Tensor>& omaps, const std::vector<torch::Tensor>& smaps,
                                   const std::vector<torch::Tensor>& zmaps, const torch::Tensor& x, const torch::Tensor& miss, const torch::Tensor& nm, const torch::Tensor& no, const torch::Tensor& nz,
                                   long BB, const std::vector<int64_t>& rng, bool keep) {
        const c10::cuda::CUDAGuard guard(nm.device());
        const auto st_ = at::cuda::getCurrentCUDAStream();
        const cudaStream_t st = st_;
        evidence(x, miss, nm, no, nz, BB);
        Called c = open(ts, maps, {}, BB, 0, nm.options());
        const int K = c.K, sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        std::vector<torch::Tensor> q;
        if (keep) for (auto& a : an) q.push_back(torch::empty({BB, sums[a.wide]->n}, nm.options()));
        auto A = std::make_unique<WalkArgs>();
        for (long b0 = 0; b0 < BB; b0 += BMOST) {
            const long B = std::min(BMOST, BB - b0);
            tables(c, b0, B, zmaps, nz, rng, st);
            program(c, *A, omaps, smaps, q, x, miss, nm, no, nullptr, nullptr, 0);
            int R = 1, lg = 0;                                            // (as few samples a cluster as keep the CTAs within the SMs)
            while (R < std::min(QC, OWN * K) && (B + R - 1) / R * K > sms) R *= 2;
            while ((1 << lg) < R && lg < c.lk) lg++;
            A->R = R; A->lg = lg;
            clusters(lw_walk_kernel, *A, K, (int)((B + R - 1) / R), NTW, (int)sizeof(WalkSm), st, false);
        }
        return q;
    }

    // ---- BEAM. The likeliest continuations of `beams` rows of evidence, `keep[t]` rows kept at step t, each row offering its best offers[t]; allowed: which children may be taken, [n] bool a step (empty: all);
    // priors: (sum, step, output 0 or 1, stage) of those the model's function makes; ctas: of its stages; tensors, numbers: what it is given -> [steps, beams, RB]: the rows' log-probabilities, the row each continues, the
    // value it takes
    std::vector<torch::Tensor> beam(const std::vector<torch::Tensor>& ts, const std::vector<torch::Tensor>& maps, const std::vector<torch::Tensor>& omaps, const std::vector<torch::Tensor>& smaps, const std::vector<torch::Tensor>& zmaps,
                                    const torch::Tensor& x, const torch::Tensor& miss, const torch::Tensor& nm, const torch::Tensor& no, const torch::Tensor& nz, long beams, const std::vector<int>& keep, const std::vector<int>& offers,
                                    const std::vector<torch::Tensor>& allowed, const std::vector<std::tuple<int, int, int, int>>& priors, const std::vector<int>& ctas, const std::vector<torch::Tensor>& tensors,
                                    const std::vector<double>& numbers) {
        const c10::cuda::CUDAGuard guard(nm.device());
        const auto st_ = at::cuda::getCurrentCUDAStream();
        const cudaStream_t st = st_;
        const int na = (int)an.size();
        evidence(x, miss, nm, no, nz, beams);
        TORCH_CHECK((int)keep.size() == na && (int)offers.size() == na && (int)allowed.size() == na && (int)ctas.size() <= BSTAGE && (int)tensors.size() <= BTENSOR && (int)numbers.size() <= BNUMBER, "a number a step; what a function is given");
        std::vector<Prior> made(sums.size());
        int width[WANS][2] = {}, each = 0;
        for (auto& [u, at, out, stage] : priors) {
            const int n = sums.at(u)->n;
            TORCH_CHECK(at >= 0 && at < na && out >= 0 && out < 2 && stage >= 0 && stage < (int)ctas.size() && n % 4 == 0 && sums[u]->prior, "a prior made: by which step, output, stage; of a sum with a prior");
            TORCH_CHECK(width[at][out] == 0 || width[at][out] == n, "an output is of one width");
            made[u] = Prior{at, out, stage, n, nullptr};
            width[at][out] = n;
        }
        for (int n : ctas) { TORCH_CHECK(n >= 1, "a stage's CTAs"); each += n; }
        Called c = open(ts, maps, made, beams, LEASTB, nm.options());
        c.beam = true;
        // (a function's CTAs and those of its beam wait for each other: all of a launch have to be there at once)
        auto takes = [&](long B) { return B + (each * B + c.K - 1) / c.K; };                                               // (clusters, of B beams)
        long most = BMOST;
        if (each) {
            const int all = held(lw_beam_kernel, c.K, NT, (int)sizeof(BeamSm));
            most = 0;
            while (most < BMOST && takes(most + 1) <= all) most++;
            TORCH_CHECK(most >= 1, "a beam and its function are ", takes(1), " clusters of ", c.K, " CTAs that have to run at once, the device holds ", all);
        }
        const auto ints = nm.options().dtype(torch::kInt32);
        const auto logp = torch::empty({na, beams, RB}, nm.options()), parent = torch::empty({na, beams, RB}, ints), value = torch::empty({na, beams, RB}, ints);
        long len = 0;
        for (auto& w : width) len += w[0] + w[1];
        const long room = std::min(most, beams), cols = room * RB;
        const auto outputs = torch::empty({len * cols}, nm.options()), own = torch::empty({2, nm.size(0), cols}, nm.options()), between = torch::empty({room * 2 * (long)(sizeof(Between) / 4)}, nm.options());
        for (long b0 = 0; b0 < beams; b0 += most) {
            const long B = std::min(most, beams - b0);
            auto A = std::make_unique<BeamArgs>();                        // (all zeros)
            tables(c, b0, B, zmaps, nz, std::vector<int64_t>(na, 0), st);
            const auto counts = torch::zeros({B * na * (1 + 2 * BSTAGE)}, ints);
            float* out = outputs.data_ptr<float>();
            for (int i = 0; i < na; i++) for (int e = 0; e < 2; e++) { A->width[i][e] = width[i][e]; if (width[i][e]) { A->made[i][e] = out; out += cols * width[i][e]; } }
            auto prior = [&](int sum_) { Prior g = sum_ >= 0 ? c.priors[sum_] : Prior{}; if (g.at >= 0) g.g = A->made[g.at][g.out]; return g; };
            A->in = own.data_ptr<float>(); A->out = A->in + nm.size(0) * cols;
            program(c, A->w, omaps, smaps, {}, x, miss, nm, no, A->in, A->out, B * RB);
            int rows = 1, l = 0;
            for (int i = 0; i < na; i++) {
                const One& a = an[i];
                const Prior w = prior(a.wide), f = prior(a.seen);
                const auto& ok = allowed[i];
                TORCH_CHECK(offers[i] >= 1 && offers[i] <= std::min(BOFF, sums[a.wide]->n) && keep[i] >= 1 && keep[i] <= std::min(RB, rows * offers[i]) && (ok.numel() == 0 || (ok.is_cuda() && ok.is_contiguous() && ok.scalar_type() == torch::kBool && ok.numel() == sums[a.wide]->n)), "a step's rows, offers and children");
                TORCH_CHECK((w.at < 0 || (w.at == i && !a.z)) && (f.at < 0 || (f.at == i - 1 && !a.seen_z)), "a prior made: of the step's own wide sum, and read by the next step alone");
                A->l[i] = BLevel{rows, keep[i], offers[i], w.stage, ok.numel() ? ok.data_ptr<bool>() : nullptr, w.g, f.g, w.n, f.n, f.at, 0};
                for (auto& t : a.st) {
                    const Prior g = prior(t.sum);
                    TORCH_CHECK(g.at < 0 || (t.var < 0 && !t.up && g.at <= i), "a prior made: of a sum gone down through");
                    A->g[l++] = t.var < 0 && !t.again ? BPrior{g.g, g.n, g.at, g.stage, 0} : BPrior{};
                }
                rows = keep[i];
            }
            A->logp = logp.data_ptr<float>() + b0 * RB; A->parent = parent.data_ptr<int>() + b0 * RB; A->value = value.data_ptr<int>() + b0 * RB; A->go = counts.data_ptr<int>(); A->ready = A->go + B * na; A->done = A->ready + B * na * BSTAGE;
            A->x = reinterpret_cast<Between*>(between.data_ptr<float>()); A->logs = c.aN - c.aF; A->U = c.m + c.aU; A->beams = (int)B; A->all = (int)beams; A->stages = (int)ctas.size();
            for (size_t e = 0; e < ctas.size(); e++) A->ctas[e] = ctas[e];
            for (size_t e = 0; e < tensors.size(); e++) { TORCH_CHECK(tensors[e].is_cuda() && tensors[e].is_contiguous(), "a function's tensors: on the device, contiguous"); A->given.tensor[e] = tensors[e].data_ptr(); }
            for (size_t e = 0; e < numbers.size(); e++) A->given.number[e] = (float)numbers[e];
            clusters(lw_beam_kernel, *A, c.K, (int)takes(B), NT, (int)sizeof(BeamSm), st, each > 0);
        }
        return {logp, parent, value};
    }
};

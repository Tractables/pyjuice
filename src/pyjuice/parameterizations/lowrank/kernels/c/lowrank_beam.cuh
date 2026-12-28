// THE LIKELIEST CONTINUATIONS (`queries/decoder/beam.py`): variables given values one after the other, not one value a sample but, at every step, the
// likeliest continuations of all the rows kept so far -- a row's own best `offers` values, of all rows' offers the best `keep`. One launch goes through the
// steps, as WALK does through its answers (`lowrank_walk.cuh`, whose tables, programs and helpers these are). Included by it.
//
//   BEAM     a CLUSTER of K CTAs a beam, of up to 32 rows a step. A CTA is OWNER of the rows k, k + K, .. and TILE k of the wide sums. A step:
//              tile    the rows' priors over its children as factors; if the model makes them, its part of the rows' normalizers                      -> part
//              owner   its rows side by side, a warp a row: what a row continues -- the row and the value --, that variable's insides read off its wide sum, the
//                      steps down and up from where the row continued was; the normalizers' parts put together                                       -> w, as WALK's
//              tile    the rows' conditionals at its children; of every row its best `offers`                                                         -> top
//              all     of every row the best of all tiles', then the best of all rows' (every CTA for itself, the same): the rows of the next step
//            What one CTA leaves to the others (`Between`) goes through global memory, the cluster's barrier in between.
//   GIVE     further CTAs of the same launch: the model's own function (`StepFunction`), in stages one after the other: the priors of a step's sums out of the
//            values its rows have just taken. The two sides wait for each other on counts in global memory: `go`, a step's rows are chosen; `ready`, a
//            stage's CTAs have written their part of the priors; `done`, they have done all.
//
// MEASURED (RTX PRO 6000): a CTA's shared memory gives its registers 128 bytes a cycle, whatever the lanes share: a product's rows and columns a lane, 2 x 4, so
// that three words are read for four of its terms. Cycles until 8 KB of 16 CTAs lie in each of them: read from their shared memory 4,300 - 5,700, pushed there 7,800 and more; by global memory
// 2,300, 1,000 of them the barrier with the writes before it. A word from cluster to cluster and back by counts there: 2,900 - 3,200. 15 steps of 31 rows over 1,024 children: 117 us, a launch a step 2 ms.
constexpr int RB = 32, OWNB = 4, LEASTB = 3, BOFF = 8, BSTAGE = 3, BTENSOR = 32, BNUMBER = 16;           // the most rows a step, a CTA owns (2^LEASTB CTAs at least), offers a row; stages, tensors, numbers of the model's function
constexpr float SURE_VALUE = 0x1p-56f;                                    // what an answer's factors lose is under 2^-80 in all: a value from here on has all its digits
constexpr float SURE_ROWS = 0x1p-72f;                                     // a tile's part of a normalizer: products of two factors up to 2^24 that are 0 under 2^-126, all its digits from here on

// a step: its rows and those it keeps, a row's offers; which children may be chosen (none: all); the priors the model makes of the wide sum above the target, of the
// one read at a child (none: given before the launch) -- [beams x RB][n] --, and the step that one was made at; which stage makes the first
struct BLevel { int rows, keep, offers, stage; const bool* allowed; const float *wide, *seen; int wide_n, seen_n, seen_when, pad; };
// ... of the sum a step goes through
struct BPrior { const float* g; int n, when, stage, pad; };
// what the model's function is given: tensors and numbers of its own
struct StepGiven { const void* tensor[BTENSOR]; float number[BNUMBER]; };
// what a step's CTAs leave to each other, and its owners to the next step's: the parts of the rows' normalizers; the rows' weights, normalizers and sums of the last step down; the tiles' best: their values, their
// numbers in the tile four a word.
// A beam has two, for the steps in turn: nobody writes over what may be read still
struct Between { float part[RB][KMOST][64], w[RB][64], z[RB][64], u[RB][64], top[KMOST][BOFF][RB]; unsigned kid[KMOST][BOFF / 4][RB]; };
struct BeamArgs {
    WalkArgs w;
    BLevel l[WANS]; BPrior g[WSTEP];
    float* logp; int *parent, *value;                                     // [steps][the call's beams][RB], from this launch's first beam on
    Between* x;                                                           // [beams][2]
    int *go, *ready, *done;                                               // [beams][steps]; [beams][steps][BSTAGE] each
    const float* U;                                                       // the factors of the sums whose priors are made, a child at a time (`Tables`)
    float *in, *out;                                                      // the messages the launch makes, a column a row: [the session's rows][beams x RB]
    long logs;                                                            // from a step's table of probabilities to that of their logs
    int beams, all, stages, ctas[BSTAGE];                                 // this launch's beams, the call's
    float* made[WANS][2]; int width[WANS][2];                             // the function's outputs of a step, [beams x RB][width]
    StepGiven given;
};
static_assert(sizeof(BeamArgs) <= 32764, "what a launch may be given");

struct __align__(16) BeamSm {
    float T[64][ROW], M[64];                                              // (as WalkSm's)
    float N[64][ROW];                                                     // a step's probabilities [made][from]
    unsigned long long mb[2];
    Program p; BLevel l[WANS]; BPrior g[WSTEP];
    __align__(16) float y[64][RB + 4], my[RB + 4];                        // the rows' factors of the tile's children; their largest
    float e[64][RB + 4];                                                  // the rows' weights over the tile's factors; before them, room for parts of sums; from `y` on, once these are done with, for lists
    float part[64][RB];                                                   // the rows' conditionals at the tile's children
    __align__(16) float Y[YROW];                                          // ... given before the launch, all rows' (as WalkSm's y)
    __align__(16) float in[OWNB][64], v[OWNB][64], x[OWNB][64], u[OWNB][64], up[USLOT][OWNB][64];          // of the rows this CTA owns: the insides of the variable of the step before; what a step is made from, its log2 and itself; the sums of the last step down; the insides made on the way
    __align__(16) long long offer[BOFF][RB]; int child[BOFF][RB];         // the rows' best, in order: what they come to and their number; the children
    float logp[RB]; short val[WANS][RB]; unsigned char par[WANS][RB];     // the rows: their log-probabilities; what each has taken at every step, and the row it continued
    const BeamArgs* args;                                                 // (as WalkSm's)
};
static_assert(sizeof(BeamSm) <= SMEM_MOST, "a CTA's shared memory");

// ---- between CTAs of different clusters: by global memory. A count waited for by one thread, and told once all this CTA has written is there to be seen
#if __CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 7)
__device__ __forceinline__ void until(const int* p, int n) {
    if (threadIdx.x == 0) { int v; do asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); while (v < n); asm volatile("fence.acquire.gpu;" ::: "memory"); }
    __syncthreads();
}
__device__ __forceinline__ void tell(int* p) {
    __syncthreads();
    if (threadIdx.x == 0) { asm volatile("fence.release.gpu;" ::: "memory"); atomicAdd(p, 1); }
}
#else
__device__ __forceinline__ void until(const int* p, int n) {
    if (threadIdx.x == 0) { int v; do asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); while (v < n); }
    __syncthreads();
}
__device__ __forceinline__ void tell(int* p) {
    __syncthreads();
    if (threadIdx.x == 0) { __threadfence(); atomicAdd(p, 1); }
}
#endif
__device__ __forceinline__ float2 rd2(const float* p) { float2 v; asm volatile("ld.relaxed.gpu.global.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ float rd1(const float* p) { float v; asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void wr4(float* p, float4 v) { asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory"); }
__device__ __forceinline__ void wr2(float* p, float2 v) { asm volatile("st.relaxed.gpu.global.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(v.x), "f"(v.y) : "memory"); }
// ---- within one: `leave`, then `met`: what this CTA has written before the one, global memory too, the others see after the other
__device__ __forceinline__ void leave() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
// ... where the CTA has work to go on with: the last warp alone waits for what all have written to be there
__device__ __forceinline__ void leave_aside() {
#if __CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 7)
    __syncthreads();
    if (threadIdx.x >> 5 == NT / 32 - 1) asm volatile("fence.release.cluster;" ::: "memory");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#else
    leave();
#endif
}

__device__ __forceinline__ float lg2(float x) { float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }             // (to 2^-22; -inf of 0)
__device__ __forceinline__ float2 max2(float2 a, float2 b) { return make_float2(fmaxf(a.x, b.x), fmaxf(a.y, b.y)); }
__device__ __forceinline__ float4 ld4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ void st4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }

// the row of step `when` that row w of step t comes from
__device__ __forceinline__ int row_at(const BeamSm& s, int t, int w, int when) {
    while (t > when) w = s.par[--t][w];
    return w;
}
// what variable `var` has taken in row w of step t: at step `from`, or (-1) as it was observed
__device__ __forceinline__ long value_at(const WalkArgs& A, const BeamSm& s, int t, int w, int b, int from, int var) { return from < 0 ? A.x[b * A.xs + var] : (long)s.val[from][row_at(s, t, w, from + 1)]; }

// ---- what is rare, out of line
// the tile's parts of the normalizers made from the logs, relative to their largest terms: a warp eight nodes
__device__ __noinline__ void far_parts(const BeamArgs* B, const TileHead* a, const BLevel* l, int b, int k, Between* x) {
    const int r = threadIdx.x >> 5, lane = threadIdx.x & 31, j = 2 * lane, c = 64 * k + j;
    const float* const S = B->w.S + (long)(a->tile + k) * 4096 + 8 * r * 64 + j;
#pragma unroll 1
    for (int row = 0; row < l->rows; row++) {
        const float2 g = rd2(l->wide + (long)(b * RB + row) * l->wide_n + min(c, a->n - 2));
        const float g0 = c < a->n ? g.x * LOG2E : NEG, g1 = c + 1 < a->n ? g.y * LOG2E : NEG;
#pragma unroll 1
        for (int i = 0; i < 8; i++) {
            const float2 v = ldg2(S + i * 64);
            const float t0 = v.x + g0, t1 = v.y + g1, m = wmax(fmaxf(t0, t1)), o = m > NEG ? m : 0.f, u = o + log2f(wsum(ex2(t0 - o) + ex2(t1 - o)));
            if (lane == 0) vol(&x->part[row][k][8 * r + i], u);
        }
    }
}
// log2 of a table's sums over its made values (their prior the row's `v`), at the lane's two nodes, from the logs `L`
__device__ __noinline__ float2 far_cols(const float* L, const float* prior) {
    const int j = 2 * (threadIdx.x & 31);
    float2 m = make_float2(NEG, NEG), u = make_float2(0.f, 0.f);
#pragma unroll 1
    for (int i = 0; i < 64; i++) { const float2 p = ldg2(L + i * ROW + j); m.x = fmaxf(m.x, p.x + prior[i]); m.y = fmaxf(m.y, p.y + prior[i]); }
    const float2 o = make_float2(m.x > NEG ? m.x : 0.f, m.y > NEG ? m.y : 0.f);
#pragma unroll 1
    for (int i = 0; i < 64; i++) { const float2 p = ldg2(L + i * ROW + j); u.x += ex2(p.x + prior[i] - o.x); u.y += ex2(p.y + prior[i] - o.y); }
    return make_float2(m.x > NEG ? m.x + log2f(u.x) : NEG, m.y > NEG ? m.y + log2f(u.y) : NEG);
}
// log2 of a step's sums from the logs `L`, all rows', where `beam_sums` leaves them
__device__ __noinline__ void far_sums(const float* L, const float* v, float* to, int nr) {
    const int lane = threadIdx.x & 31, tq = lane & 3, q = 8 * (threadIdx.x >> 5) + (lane >> 2);
#pragma unroll 1
    for (int i = 0; i < nr; i++, v += 64, to += 64) {
        float m = NEG, u = 0.f;
#pragma unroll 1
        for (int c = tq; c < 64; c += 4) m = fmaxf(m, __ldg(L + q * ROW + c) + v[c]);
        m = fmaxf(m, shx(m, 1)); m = fmaxf(m, shx(m, 2));
        const float o = m > NEG ? m : 0.f;
#pragma unroll 1
        for (int c = tq; c < 64; c += 4) u += ex2(__ldg(L + q * ROW + c) + v[c] - o);
        u += shx(u, 1); u += shx(u, 2);
        if (tq == 0) to[q] = o + log2f(u);
    }
    __syncthreads();
}
__device__ __noinline__ float2 beam_start(const BeamArgs* B, const WAnswer* a, const BeamSm* s, int t, int w, int b) {
    const int j = 2 * (threadIdx.x & 31);
    const float* o; long bs;
    if (a->from_at >= 0) { o = a->o.from + b * RB + row_at(*s, t, w, a->from_at); bs = (long)B->beams * RB; }
    else { o = a->o.from + (a->orow ? a->orow[b] - B->w.b0 : (long)b); bs = B->w.BS; }
    return make_float2(j < a->o.M0 ? vol(o + j * bs) * LOG2E : NEG, j + 1 < a->o.M0 ? vol(o + (j + 1) * bs) * LOG2E : NEG);
}
// what stands beside step l at the lane's two children, in the i-th row this CTA owns
__device__ __noinline__ float2 beam_beside(const BeamArgs* B, int l, const BeamSm* s, int t, int w, int b, int i) {
    const WalkArgs* const A = &B->w;
    const WStep& T = s->p.st[l];
    const int j = 2 * (threadIdx.x & 31);
    float2 u = make_float2(0.f, 0.f);
    if (j >= (T.how & UP ? T.ins : T.outs)) return u;
#pragma unroll 1
    for (int e = 0; e < T.nby; e++) {
        const Beside& f = A->by[T.by + e];
        if (f.kind == SEEN) {
            const long x = value_at(*A, *s, t, w, b, f.from, f.var);
            u.x += log2f(__ldg(f.cat + __ldg(f.pid + j) + x)); u.y += log2f(__ldg(f.cat + __ldg(f.pid + j + 1) + x));
            continue;
        }
        const int2 at = f.at ? __ldg(reinterpret_cast<const int2*>(f.at + j)) : make_int2(j, j + 1);
        if (f.kind == HERE) { const float* const p = f.from < 0 ? s->in[i] : s->up[f.from][i]; u.x += p[at.x]; u.y += p[at.y]; continue; }
        const float* p; long bs;                                          // (kept: by a step of this launch, or before it)
        if (f.from >= 0) { p = f.cat + b * RB + row_at(*s, t, w, f.from); bs = (long)B->beams * RB; }
        else { p = f.cat + (f.map ? f.map[b] - A->b0 : (long)b); bs = A->BS; }
        u.x += vol(p + at.x * bs) * LOG2E; u.y += vol(p + at.y * bs) * LOG2E;
    }
    return u;
}
__device__ __noinline__ float2 beam_read(const BeamArgs* B, int e, const BeamSm* s, int t, int w, int b) {
    const int j = 2 * (threadIdx.x & 31);
    const WRead& f = B->w.read[e];
    const long x = value_at(B->w, *s, t, w, b, f.from, f.var);
    const float2 p = ldg2(f.S + x * 64 + j), z = ldg2(f.Z + b * 64 + j);
    const float c = __ldg(f.C + (f.crow ? f.crow[b] : (long)b) * f.cs + x) * LOG2E;
    return make_float2(z.x > NEG ? p.x + c - z.x : NEG, z.y > NEG ? p.y + c - z.y : NEG);
}
// the conditionals of rows `row`, row + 1 at the children c .. c + 3 of tile k where a factor could be past fp32: each term's exponential its own
__device__ __noinline__ void far_beam(const BeamArgs* B, const WAnswer* a, const BLevel* l, const Between* x, int b, int k, int row, int c, float2* v) {
    const int n = a->t.n;
    const float* const S = B->w.S + (long)(a->t.tile + k) * 4096 + c;
    float y[4][2];
#pragma unroll 1
    for (int q = 0; q < 2; q++) {
        const float* const C = l->wide ? l->wide + (long)(b * RB + min(row + q, l->rows - 1)) * l->wide_n : a->Cw ? a->Cw + (a->croww ? a->croww[b] : (long)b) * a->csw : nullptr;
#pragma unroll 1
        for (int e = 0; e < 4; e++) y[e][q] = 64 * k + c + e < n ? (C ? rd1(C + 64 * k + c + e) * LOG2E : 0.f) : NEG;
    }
#pragma unroll 1
    for (int e = 0; e < 4; e++) {
        float d0 = 0.f, d1 = 0.f;
#pragma unroll 1
        for (int i = 0; i < 64; i++) { const float p = __ldg(S + i * 64 + e); d0 += ex2(vol(&x->w[row][i]) + (p + y[e][0])); d1 += ex2(vol(&x->w[row + 1][i]) + (p + y[e][1])); }
        v[e] = make_float2(d0, d1);
    }
}

// rows r2, r2 + 1 of f times columns c4 .. c4 + 3 of table (both by their 64 rows; W rows of f there are), added up into c: every thread of the CTA two of the 32 rows and four of the 64 columns
constexpr int FROW = RB + 4;                                              // a row of factors of the rows', its banks apart
__device__ __forceinline__ void product(const float (*table)[ROW], const float (*f)[FROW], int W, int r2, int c4, float2 (&c)[4]) {
#pragma unroll
    for (int v = 0; v < 4; v++) c[v] = make_float2(0.f, 0.f);
    if (r2 >= W) return;
    float4 t[8];
    float2 e[8];
    auto ask = [&](int i) {
#pragma unroll
        for (int v = 0; v < 8; v++) { t[v] = ld4(&table[i + v][c4]); e[v] = ld2(&f[i + v][r2]); }
    };
    ask(0);
#pragma unroll 1
    for (int i = 8; i <= 64; i += 8) {                                    // (eight rows' numbers on their way while those of the eight before are worked on)
        float4 u[8];
        float2 g[8];
#pragma unroll
        for (int v = 0; v < 8; v++) { u[v] = t[v]; g[v] = e[v]; }
        if (i < 64) ask(i);
#pragma unroll
        for (int v = 0; v < 8; v++) {
            c[0].x = fmaf(u[v].x, g[v].x, c[0].x); c[1].x = fmaf(u[v].y, g[v].x, c[1].x); c[2].x = fmaf(u[v].z, g[v].x, c[2].x); c[3].x = fmaf(u[v].w, g[v].x, c[3].x);
            c[0].y = fmaf(u[v].x, g[v].y, c[0].y); c[1].y = fmaf(u[v].y, g[v].y, c[1].y); c[2].y = fmaf(u[v].z, g[v].y, c[2].y); c[3].y = fmaf(u[v].w, g[v].y, c[3].y);
        }
    }
}
// a thread's part of it
struct Share { int r2, c4; };
__device__ __forceinline__ Share share() { const int p = threadIdx.x >> 5, lane = threadIdx.x & 31; return {8 * (p & 3) + 2 * (lane & 3), 32 * (p >> 2) + 4 * (lane >> 2)}; }

// ---- tile: the rows' priors over its children that the model makes, as factors, and its part of the normalizers. The tile's factors a child at a time come in the steps' tables' place, which are asked for once they are done with
__device__ __forceinline__ void beam_priors(const BeamArgs& B, const TileHead& a, const BLevel& l, int b, int k, Between& x, BeamSm& s, Steps& n) {
    const int r4 = 4 * (threadIdx.x >> 5), lane = threadIdx.x & 31, j = 64 * k + 2 * lane, W = l.rows, many = a.n;
    float2 c[4];
    float m[4], v[4][2];
#pragma unroll
    for (int u = 0; u < 4; u++) { c[u] = make_float2(0.f, 0.f); if (r4 + u < W) c[u] = rd2(l.wide + (long)(b * RB + r4 + u) * l.wide_n + min(j, many - 2)); }
#pragma unroll
    for (int u = 0; u < 4; u++) { v[u][0] = r4 + u < W && j < many ? c[u].x * LOG2E : NEG; v[u][1] = r4 + u < W && j + 1 < many ? c[u].y * LOG2E : NEG; m[u] = fmaxf(v[u][0], v[u][1]); }
#pragma unroll
    for (int o = 16; o; o >>= 1)
#pragma unroll
        for (int u = 0; u < 4; u++) m[u] = fmaxf(m[u], shx(m[u], o));
    float4 y0, y1;
#pragma unroll
    for (int u = 0; u < 4; u++) { const float o = m[u] > NEG ? HEAD_Q - m[u] : 0.f; (&y0.x)[u] = ex2(v[u][0] + o); (&y1.x)[u] = ex2(v[u][1] + o); if (lane == u) s.my[r4 + u] = m[u]; }
    st4(&s.y[2 * lane][r4], y0); st4(&s.y[2 * lane + 1][r4], y1);
    n.here(s);
    __syncthreads();
    const Share p = share();
    float2 d[4];
    product(s.N, s.y, W, p.r2, p.c4, d);
    const float4 M = ld4(&s.M[p.c4]);
    const float2 my = ld2(&s.my[p.r2]);
    bool far = false;
#pragma unroll
    for (int u = 0; u < 2; u++) {
        const float mu = u ? my.y : my.x;
        float4 q;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float o = u ? d[i].y : d[i].x, mi = (&M.x)[i];
            far = far || (o < SURE_ROWS && mi > NEG && mu > NEG && p.r2 + u < W);
            (&q.x)[i] = o > 0.f ? lg2(o) + mi + mu - 2.f * HEAD_Q : NEG;
        }
        if (p.r2 + u < W) wr4(&x.part[p.r2 + u][k][p.c4], q);
    }
    if (__builtin_expect(__syncthreads_or(far), 0)) far_parts(s.args, &a, &l, b, k, &x);
}
// ---- owner: the sums of a step for its nr rows, x times the table at hand: a warp eight of the 64 values made, a lane every fourth quarter of one's terms
__device__ __forceinline__ void beam_sums(const float* L, int outs, int nr, float* to, BeamSm& s) {
    const int lane = threadIdx.x & 31, tq = lane & 3, q = 8 * (threadIdx.x >> 5) + (lane >> 2);
    float4 p[4];
    bool far = false;
#pragma unroll
    for (int v = 0; v < 4; v++) p[v] = ld4(&s.N[q][16 * v + 4 * tq]);
#pragma unroll 1
    for (int i = 0; i < nr; i++) {
        float d = 0.f;
#pragma unroll
        for (int v = 0; v < 4; v++) { const float4 x = ld4(&s.x[i][16 * v + 4 * tq]); d = fmaf(p[v].x, x.x, fmaf(p[v].y, x.y, fmaf(p[v].z, x.z, fmaf(p[v].w, x.w, d)))); }
        d += shx(d, 1); d += shx(d, 2);
        far = far || (d < SURE_STEP && q < outs);
        if (tq == 0) to[64 * i + q] = lg2(d);
    }
    if (__builtin_expect(__syncthreads_or(far), 0)) far_sums(L, s.v[0], to, nr);
}
// ... over the values made: a warp eight of them, what they come to at every node -> room [rows][8][64]
__device__ __forceinline__ void beam_over(int nr, BeamSm& s) {
    const int r = threadIdx.x >> 5, j = 2 * (threadIdx.x & 31);
    float2 p[8];
#pragma unroll
    for (int q = 0; q < 8; q++) p[q] = ld2(&s.N[8 * r + q][j]);
#pragma unroll 1
    for (int i = 0; i < nr; i++) {
        const float4 a = ld4(&s.x[i][8 * r]), c = ld4(&s.x[i][8 * r + 4]);
        const float f[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
        float2 u = make_float2(0.f, 0.f);
#pragma unroll
        for (int q = 0; q < 8; q++) { u.x = fmaf(p[q].x, f[q], u.x); u.y = fmaf(p[q].y, f[q], u.y); }
        st2(&s.e[0][0] + (8 * i + r) * 64 + j, u);
    }
}
static_assert(sizeof(BeamSm::e) >= OWNB * 8 * 64 * 4, "the room for them");
// ---- owner: its rows' steps, from the rows they continue to the weights of the wide sum above the target (`walk_steps`'), a warp a row; all warps the steps' sums
__device__ __forceinline__ void beam_steps(const BeamArgs& B, const WAnswer& a, const BLevel& l, int t, int b, int k, int lk, int nr, Between& x, const Between& had, BeamSm& s, Steps& n) {
    const int lane = threadIdx.x & 31, i = threadIdx.x >> 5, j = 2 * lane, w = k + (i << lk);
    const bool one = i < nr;
    const OwnHead o = a.o;
    const WalkArgs& A = B.w;
    const long col = (long)b * RB + w, cols = (long)B.beams * RB;
    auto keep = [&](float* to, float2 v, int many) {
        to += col + j * cols;
        if (j < many) vol(to, v.x * LN2);
        if (j + 1 < many) vol(to + cols, v.y * LN2);
    };
    float2 lo, in = make_float2(0.f, 0.f), zw = in, was = in;             // was: the row continued's sums of the last step down
    if (one) {
        const int pw = t ? (int)s.par[t - 1][w] : 0;
        lo = make_float2(j < o.M0 ? 0.f : NEG, j + 1 < o.M0 ? 0.f : NEG);
        if (!l.wide) zw = ldg2(a.Zw + b * 64 + j);
        if (t) was = rd2(&had.u[pw][j]);
        if (__builtin_expect(o.from != nullptr, 0)) lo = beam_start(s.args, &a, &s, t, w, b);
        if (o.seen) {                                                     // the insides of the variable's wide sum: one child's column, over the normalizers
            const long c = __builtin_expect(o.seen == 2, 0) ? value_at(A, s, t, w, b, a.drawn, a.from_var) : (long)s.val[t - 1][w];
            const float2 p = ldg2(o.S + c * 64 + j), z = l.seen ? rd2(&had.z[pw][j]) : ldg2(a.Zf + b * 64 + j);
            const float g = (l.seen ? rd1(l.seen + (b * RB + row_at(s, t, w, l.seen_when)) * (long)l.seen_n + c) : __ldg(o.C + (o.crow ? o.crow[b] : (long)b) * o.cs + c)) * LOG2E;
            in = make_float2(z.x > NEG ? p.x + g - z.x : NEG, z.y > NEG ? p.y + g - z.y : NEG);
            st2(&s.in[i][j], in);
            if (o.in) keep(o.in, in, o.M);
        }
    }
    bool mine = false;                                                    // (whether the sums of the last step down are this step's)
    auto from = [&](float2 v) { st2(&s.v[i][j], v); st2(&s.x[i][j], make_float2(ex2(v.x), ex2(v.y))); };
#pragma unroll 1
    for (int e = o.s0; e < o.end; e++) {
        const WStep T = s.p.st[e];
        const int how = T.how;
        const bool up = how & UP;
        if (__builtin_expect(how & READ, 0)) {
            if (one) { const float2 u = beam_read(s.args, T.by, &s, t, w, b); st2(&s.up[T.slot][i][j], u); if (T.out) keep(T.out, u, T.outs); }
            continue;
        }
        float2 by = make_float2(0.f, 0.f), u = make_float2(NEG, NEG);
        if (how & IN) by = in;
        if (__builtin_expect(how & MORE, 0)) {
            __syncthreads();
            if (one) { const float2 v = beam_beside(s.args, e, &s, t, w, b, i); by.x += v.x; by.y += v.y; }
        }
        if (how & AGAIN) { if (one) u = mine ? ld2(&s.u[i][j]) : was; }
        else {                                                            // ---- the step's sums
            const BPrior g = s.g[e];
            const float* const L = T.N + (long)b * T.ns + B.logs;
            float2 pr = make_float2(0.f, 0.f), v = lo;
            if (one && up) v = level(make_float2(j < T.ins ? by.x : NEG, j + 1 < T.ins ? by.y : NEG));
            if (g.g && one) {                                             // a prior of the row's own over what is made: a node's probabilities times it, over their sum
                const float2 c = rd2(g.g + (b * RB + row_at(s, t, w, g.when)) * (long)g.n + min(j, g.n - 2));
                pr = level(make_float2(j < g.n ? c.x * LOG2E : NEG, j + 1 < g.n ? c.y * LOG2E : NEG));
            }
            if (one) from(g.g ? pr : v);
            n.here(s);
            __syncthreads();
            if (g.g) {
                beam_over(nr, s);
                __syncthreads();
                if (one) {
                    const float* const room = &s.e[0][0] + 8 * i * 64 + j;
                    float2 c = make_float2(0.f, 0.f);
#pragma unroll
                    for (int q = 0; q < 8; q++) { const float2 p = ld2(room + q * 64); c.x += p.x; c.y += p.y; }
                    float2 z = make_float2(log2f(c.x), log2f(c.y));
                    if (__builtin_expect(__any_sync(FULL, (c.x < SURE_STEP && v.x > NEG) || (c.y < SURE_STEP && v.y > NEG)), 0)) z = far_cols(L, s.v[i]);
                    from(level(make_float2(z.x > NEG ? v.x - z.x : NEG, z.y > NEG ? v.y - z.y : NEG)));
                }
                __syncthreads();
            }
            float* const to = up ? s.up[T.slot][0] : s.u[0];
            beam_sums(L, T.outs, nr, to, s);
            if (__builtin_expect(T.next >= 0, 0)) n.ask(s.p.st[T.next].N + (long)b * s.p.st[T.next].ns, s);
            if (one) {
                u = ld2(to + 64 * i + j);
                if (g.g) { u.x += pr.x; u.y += pr.y; st2(to + 64 * i + j, u); }
            }
        }
        if (one) {
            if (!up) lo = level(make_float2(u.x + by.x, u.y + by.y));
            if (T.out) keep(T.out, up ? u : lo, T.outs);
        }
        if (!up && !(how & AGAIN)) mine = true;
    }
    if (l.wide) {                                                         // the normalizers' parts put together
        met();
        if (one) {
            float2 p[KMOST];
#pragma unroll
            for (int e = 0; e < KMOST; e++) { p[e] = make_float2(NEG, NEG); if (e < a.t.tiles) p[e] = rd2(&x.part[w][e][j]); }
            float2 m = p[0], c = make_float2(0.f, 0.f);
#pragma unroll
            for (int e = 1; e < KMOST; e++) m = max2(m, p[e]);
            const float o0 = m.x > NEG ? m.x : 0.f, o1 = m.y > NEG ? m.y : 0.f;
#pragma unroll
            for (int e = 0; e < KMOST; e++) { c.x += ex2(p[e].x - o0); c.y += ex2(p[e].y - o1); }
            zw = make_float2(o0 + log2f(c.x), o1 + log2f(c.y));
            wr2(&x.z[w][j], zw);
        }
    }
    if (one) {                                                            // the message over its sum and the normalizers
        const float c = total_of(lo);
        wr2(&x.w[w][j], make_float2(zw.x > NEG ? lo.x - c - zw.x : NEG, zw.y > NEG ? lo.y - c - zw.y : NEG));
        wr2(&x.u[w][j], mine ? ld2(&s.u[i][j]) : was);                    // (no step down: the row continued's go on)
    }
}

// ---- lists: an entry is a value's bits above (floats from 0 on, and -1, in the order of their bits) and the complement of its number below: the larger value first, of equal ones the lower number
typedef long long key;
__device__ __forceinline__ key key_of(int bits, int number) { return (key)((unsigned long long)(unsigned)bits << 32 | (unsigned)~number); }
__device__ __forceinline__ int bits_of(key a) { return (int)(a >> 32); }
__device__ __forceinline__ int number_of(key a) { return ~(int)(unsigned)a; }
__device__ __forceinline__ void fall(key& a, key& b) { const bool turn = a < b; const key x = turn ? b : a, y = turn ? a : b; a = x; b = y; }
__device__ __forceinline__ void fall4(key* a) { fall(a[0], a[1]); fall(a[2], a[3]); fall(a[0], a[2]); fall(a[1], a[3]); fall(a[1], a[2]); }
template <int M> __device__ __forceinline__ void settle(key* a) {         // (a list that rises, then falls, or a part of such a ring: in order)
#pragma unroll
    for (int h = M / 2; h; h >>= 1)
#pragma unroll
        for (int i = 0; i < M; i++) if (!(i & h)) fall(a[i], a[i + h]);
}
// the M largest of two lists in order, in order, in a's place
template <int M> __device__ __forceinline__ void join(key* a, const key* b) {
#pragma unroll
    for (int i = 0; i < M; i++) a[i] = a[i] < b[M - 1 - i] ? b[M - 1 - i] : a[i];
    settle<M>(a);
}
// a list a lane of every warp -> the M largest of the eight warps' in the first one's
template <int M> __device__ __forceinline__ void join_all(key* a, key (*room)[M][32]) {
    const int p = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int h = 1, at = 0; h < 8; at = (at + 4 / h) % 6, h *= 2) {       // (four lists, then two, then one in the place of the first four: read by then)
        const bool in = (p & (h - 1)) == 0;
        if (in && (p & h))
#pragma unroll
            for (int i = 0; i < M; i++) room[at + p / (2 * h)][i][lane] = a[i];
        __syncthreads();
        if (in && !(p & h)) {
            key b[M];
#pragma unroll
            for (int i = 0; i < M; i++) b[i] = room[at + p / (2 * h)][i][lane];
            join<M>(a, b);
        }
    }
}
static_assert(offsetof(BeamSm, part) - offsetof(BeamSm, y) >= 6 * BOFF * 32 * 8, "the room for the lists");

// ---- tile: the rows' weights over its factors: a warp four rows, a lane two nodes; whether one could be past fp32
__device__ __forceinline__ bool beam_weights(const BLevel& l, const Between& x, BeamSm& s) {
    const int r4 = 4 * (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const float2 m = ld2(&s.M[2 * lane]);
    float2 v[4];
    float4 e0, e1;
    bool far = false;
#pragma unroll
    for (int u = 0; u < 4; u++) { v[u] = make_float2(NEG, NEG); if (r4 + u < l.rows) v[u] = rd2(&x.w[r4 + u][2 * lane]); }
#pragma unroll
    for (int u = 0; u < 4; u++) {
        const float my = l.wide ? s.my[r4 + u] : s.Y[2 * TN], p = v[u].x + m.x + my, q = v[u].y + m.y + my;
        far = far || fmaxf(p, q) > FAR_Q;
        (&e0.x)[u] = ex2(p - 2.f * HEAD_Q); (&e1.x)[u] = ex2(q - 2.f * HEAD_Q);
    }
    st4(&s.e[2 * lane][r4], e0); st4(&s.e[2 * lane + 1][r4], e1);
    return __syncthreads_or(far);
}
// ... their conditionals at its children -> part
__device__ __forceinline__ void beam_answer(const BeamArgs& B, const WAnswer& a, const BLevel& l, int b, int k, bool far, const Between& x, BeamSm& s) {
    const int W = l.rows, n = a.t.n;
    const Share q = share();
    bool ok[4];
#pragma unroll
    for (int v = 0; v < 4; v++) { const int c = 64 * k + q.c4 + v; ok[v] = c < n; if (l.allowed && c < n) ok[v] = __ldg(reinterpret_cast<const unsigned char*>(l.allowed) + c); }
    float2 c[4];
    if (__builtin_expect(far, 0)) {
#pragma unroll
        for (int v = 0; v < 4; v++) c[v] = make_float2(0.f, 0.f);
        if (q.r2 < W) far_beam(s.args, &a, &l, &x, b, k, q.r2, q.c4, c);
    } else {
        product(s.T, s.e, W, q.r2, q.c4, c);
#pragma unroll
        for (int v = 0; v < 4; v++) {
            float2 y;
            if (l.wide) y = ld2(&s.y[q.c4 + v][q.r2]); else y.x = y.y = s.Y[2 * (q.c4 + v)];
            c[v].x *= y.x; c[v].y *= y.y;
        }
    }
#pragma unroll
    for (int v = 0; v < 4; v++) st2(&s.part[q.c4 + v][q.r2], ok[v] ? c[v] : make_float2(-1.f, -1.f));
    __syncthreads();
}
// ... of every row the best of them, a lane a row, a warp eight children to begin with
template <int M> __device__ __forceinline__ void beam_tops(const BLevel& l, int k, Between& x, BeamSm& s) {
    const int p = threadIdx.x >> 5, lane = threadIdx.x & 31;
    key q[8];
#pragma unroll
    for (int v = 0; v < 8; v++) q[v] = key_of(__float_as_int(s.part[8 * p + v][lane]), 8 * p + v);
    fall4(q); fall4(q + 4);
    if (M == 4) join<4>(q, q + 4);
    else {
#pragma unroll
        for (int i = 0; i < 4; i++) fall(q[i], q[7 - i]);
        settle<4>(q); settle<4>(q + 4);
    }
    join_all<M>(q, reinterpret_cast<key (*)[M][32]>(&s.y[0][0]));
    if (p || lane >= l.rows) return;
#pragma unroll
    for (int i = 0; i < M; i++) if (i < l.offers) vol(&x.top[k][i][lane], __int_as_float(bits_of(q[i])));
#pragma unroll
    for (int i = 0; i < M; i += 4) { const unsigned v = number_of(q[i]) | number_of(q[i + 1]) << 8 | number_of(q[i + 2]) << 16 | number_of(q[i + 3]) << 24; *const_cast<volatile unsigned*>(&x.kid[k][i / 4][lane]) = v; }
}
// ---- every CTA: of every row the best of all tiles', then of all rows' the best: the rows of the next step, the likeliest first. `sure`: whether the values have all their digits, however small; else, where one that is kept
// may not, nothing is done, and it says so: the step's answer has to be made again, from the logs
template <int M> __device__ __forceinline__ bool beam_keep(const WAnswer& a, const BLevel& l, int t, bool sure, const Between& x, BeamSm& s) {
    const int p = threadIdx.x >> 5, lane = threadIdx.x & 31, m = l.offers, W = l.rows;
    key q[2][M];
    float v[2][M];
    unsigned kid[2][M / 4];
#pragma unroll
    for (int e = 0; e < 2; e++) {                                         // (a warp two tiles')
        const int k = 2 * p + e;
        const bool on = k < a.t.tiles && lane < W;
#pragma unroll
        for (int i = 0; i < M; i++) { v[e][i] = -1.f; if (on && i < m) v[e][i] = vol(&x.top[k][i][lane]); }
#pragma unroll
        for (int i = 0; i < M / 4; i++) { kid[e][i] = 0; if (on) kid[e][i] = *const_cast<const volatile unsigned*>(&x.kid[k][i][lane]); }
    }
#pragma unroll
    for (int e = 0; e < 2; e++)
#pragma unroll
        for (int i = 0; i < M; i++) q[e][i] = key_of(__float_as_int(v[e][i]), 64 * (2 * p + e) + (int)(kid[e][i / 4] >> 8 * (i & 3) & 63u));
    join<M>(q[0], q[1]);
    join_all<M>(q[0], reinterpret_cast<key (*)[M][32]>(&s.y[0][0]));
    if (p == 0)                                                           // (their values now the continuations' log-probabilities. Rounded above 1: no continuation likelier than what it continues; -inf: of probability 0, not allowed, or no such one)
#pragma unroll
        for (int i = 0; i < M; i++) {
            const float o = __int_as_float(bits_of(q[0][i])), u = o > 0.f && lane < W && i < m ? s.logp[lane] + logf(fminf(o, 1.f)) : NEG;
            const int c = __float_as_int(u);
            s.offer[i][lane] = key_of(c ^ (c >> 31 & 0x7fffffff), lane * m + i); s.child[i][lane] = number_of(q[0][i]) | (o >= 0.f && o < SURE_VALUE ? 1 << 30 : 0);          // (where there is none, one not allowed: the lowest come first, and there are as many children as offers)
        }
    __syncthreads();
    bool low = false;
    int n = RB * BOFF, c = 0, o = 0;
    if (p < m && lane < W) {                                              // an offer's place: the number of those before it
        const key me = s.offer[p][lane];
        c = s.child[p][lane]; o = bits_of(me);
        int n0 = 0, n1 = 0, n2 = 0, n3 = 0;
#pragma unroll 1
        for (int i = 0; i < m; i++) {
            long2 u[16];
#pragma unroll
            for (int e = 0; e < 16; e++) u[e] = *reinterpret_cast<const long2*>(&s.offer[i][2 * e]);
#pragma unroll
            for (int e = 0; e < 16; e += 2) { n0 += u[e].x > me; n1 += u[e].y > me; n2 += u[e + 1].x > me; n3 += u[e + 1].y > me; }
        }
        n = n0 + n1 + n2 + n3;
        low = !sure && n < l.keep && c >> 30;
    }
    if (__builtin_expect(__syncthreads_or(low), 0)) return false;
    if (n < l.keep) { s.logp[n] = __int_as_float(o ^ (o >> 31 & 0x7fffffff)); s.par[t][n] = (unsigned char)lane; s.val[t][n] = (short)(c & 0xffff); }
    __syncthreads();
    return true;
}

// ---- GIVE's: a struct of the model's in a header of its own, compiled in here. Stage after stage, step by step, each by as many CTAs of 256 threads as it was given, for one beam:
//   ahead    what a CTA -- number `at` of its stage's -- can do before beam b's rows of the step are known. The first stage's comes when the step before is over in all of them: what they have written then, and may write
//            over in this one, is there
//   run      the rest. `values` [rows]: what the rows have just taken (none at step 0); to[0], to[1]: the step's outputs, [rows][n] each (null: not asked for at this step), log-priors up to a constant a row. A stage's begins
//            when all CTAs of the one before are done; `ready()`, by all threads at once: this CTA's part of the outputs is written, whoever waits for them can go on, while it does what a later stage needs (else said for it at
//            the end)
// Both by all threads, over shared memory of the CTA's own that nobody else writes; `Held`: a thread's registers from one to the other. Reads of `values`, of outputs and of what other CTAs have written: volatile, or relaxed
struct StepReady { int* count; bool said; __device__ __forceinline__ void operator()() { if (!said) tell(count); said = true; } };
#ifdef STEP_FUNCTION
#include STEP_FUNCTION
#else
struct StepFunction {                                                     // (none)
    struct Held {};
    __device__ static void ahead(const StepGiven& given, int stage, int at, int b, int step, int rows, unsigned char* shared, Held&) {}
    __device__ static void run(const StepGiven& given, int stage, int at, int b, int step, int rows, const int* values, float* const* to, unsigned char* shared, Held&, StepReady& ready) {}
};
#endif

__global__ void __launch_bounds__(NT, 1) lw_beam_kernel(const __grid_constant__ BeamArgs B) {
    extern __shared__ __align__(128) unsigned raw[];
    const WalkArgs& A = B.w;
    const int lk = A.lk, K = 1 << lk, k = blockIdx.x & (K - 1), na = A.na;
    if ((int)(blockIdx.x >> lk) >= B.beams) {                             // ---- GIVE: the model's function
        int at = blockIdx.x - (B.beams << lk), each = 0, stage = 0;
#pragma unroll 1
        for (int e = 0; e < B.stages; e++) each += B.ctas[e];
        if (each == 0 || at >= each * B.beams) return;
        const int b = at / each;
        at -= b * each;
        while (at >= B.ctas[stage]) at -= B.ctas[stage++];
        typename StepFunction::Held held;
        pdl_wait();
#pragma unroll 1
        for (int t = 0; t < na; t++) {
            const int W = B.l[t].rows;
            __syncthreads();
            if (t && stage == 0) until(B.done + (b * na + t - 1) * BSTAGE + B.stages - 1, B.ctas[B.stages - 1]);
            StepFunction::ahead(B.given, stage, at, (int)A.b0 + b, t, W, reinterpret_cast<unsigned char*>(raw), held);
            if (stage) until(B.done + (b * na + t) * BSTAGE + stage - 1, B.ctas[stage - 1]); else if (t) until(B.go + b * na + t, 1);
            float* const to[2] = {B.made[t][0] ? B.made[t][0] + (long)b * RB * B.width[t][0] : nullptr, B.made[t][1] ? B.made[t][1] + (long)b * RB * B.width[t][1] : nullptr};
            StepReady ready = {B.ready + (b * na + t) * BSTAGE + stage, false};
            StepFunction::run(B.given, stage, at, (int)A.b0 + b, t, W, t ? B.value + ((t - 1) * B.all + b) * RB : nullptr, to, reinterpret_cast<unsigned char*>(raw), held, ready);
            ready();
            tell(B.done + (b * na + t) * BSTAGE + stage);
        }
        return;
    }
    BeamSm& s = *reinterpret_cast<BeamSm*>(raw);
    const int b = blockIdx.x >> lk;
    Steps n = {0, 0};
    if (threadIdx.x < 2) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(su(&s.mb[threadIdx.x])) : "memory");
    for (int i = threadIdx.x; i < (int)sizeof(Program) / 8; i += NT) reinterpret_cast<long*>(&s.p)[i] = reinterpret_cast<const long*>(&A.p)[i];
    for (int i = threadIdx.x; i < (int)sizeof(s.l) / 8; i += NT) reinterpret_cast<long*>(s.l)[i] = reinterpret_cast<const long*>(B.l)[i];
    for (int i = threadIdx.x; i < (int)sizeof(s.g) / 8; i += NT) reinterpret_cast<long*>(s.g)[i] = reinterpret_cast<const long*>(B.g)[i];
    if (threadIdx.x < RB) s.logp[threadIdx.x] = 0.f;
    if (threadIdx.x == 0) s.args = &B;
    pdl_wait();
    __syncthreads();
    auto ask = [&](int t) {                                               // (step t's tile)
        if (threadIdx.x) return;
        const TileHead h = s.p.a[t].t;
        bulk_expect(&s.mb[0], TREC * 4 + YROW * 4);
        bulk(s.T, A.T + (long)(h.tile + min(k, h.tiles - 1)) * TREC, TREC * 4, &s.mb[0]);
        bulk(s.Y, h.Y + ((long)k * B.beams + b) * YROW, YROW * 4, &s.mb[0]);
    };
    auto first = [&](int t) { const WAnswer& a = s.p.a[t]; n.ask(s.l[t].wide ? B.U + (long)(a.t.tile + min(k, a.t.tiles - 1)) * NREC : a.N + (long)b * a.ns, s); };         // (what comes first into the steps' tables' place)
    ask(0);
    first(0);
#pragma unroll 1
    for (int t = 0; t < na; t++) {
        const WAnswer& a = s.p.a[t];
        const BLevel l = s.l[t];
        const int* const ready = B.ready + (b * na + t) * BSTAGE;
        const int nr = l.rows > k ? ((l.rows - 1 - k) >> lk) + 1 : 0;     // (the rows this CTA owns)
        Between &x = B.x[2 * b + (t & 1)], &had = B.x[2 * b + (~t & 1)];
        bulk_here(&s.mb[0], t);
        if (l.wide) {
            until(ready + l.stage, B.ctas[l.stage]);
            if (k < a.t.tiles) beam_priors(B, a.t, l, b, k, x, s, n); else __syncthreads();
            n.ask(a.N + (long)b * a.ns, s);
            leave_aside();
        } else __syncthreads();
        if (nr)
#pragma unroll 1
            for (int e = a.o.s0; e < a.o.end; e++) if (s.g[e].g && s.g[e].when == t) until(ready + s.g[e].stage, B.ctas[s.g[e].stage]);
        beam_steps(B, a, l, t, b, k, lk, nr, x, had, s, n);
        leave(); met();
        const bool on = k < a.t.tiles, far = on && beam_weights(l, x, s);
        if (t + 1 < na) first(t + 1);                                     // (the copies while there is work to do: they and small loads share what a processor gets of L2)
        if (on) beam_answer(B, a, l, b, k, far, x, s);
        if (t + 1 < na) ask(t + 1);
#pragma unroll 1
        for (bool sure = false;; sure = true) {
            if (on) { if (l.offers <= 4) beam_tops<4>(l, k, x, s); else beam_tops<8>(l, k, x, s); }
            leave(); met();
            if (__builtin_expect(l.offers <= 4 ? beam_keep<4>(a, l, t, sure, x, s) : beam_keep<8>(a, l, t, sure, x, s), 1)) break;
            leave(); met();                                               // (nobody reads the values any more. All decide alike)
            if (on) beam_answer(B, a, l, b, k, true, x, s);
        }
        if (k == 0) {
            const int i = threadIdx.x;
            if (i < l.keep) { const long at = (long)(t * B.all + b) * RB + i; B.logp[at] = s.logp[i]; B.parent[at] = s.par[t][i]; B.value[at] = s.val[t][i]; }
            if (B.stages && t + 1 < na) tell(B.go + b * na + t + 1);
        }
    }
}

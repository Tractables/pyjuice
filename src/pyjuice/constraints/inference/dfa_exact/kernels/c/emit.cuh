// The slots of a batch (chain.cu, which this is a part of), in place of WEIGHTS' tiles of them, where there are many (sample, variable)s whose sums over the slots share one table of parameters:
//
//   first_term  a block a (sample, variable), beside WEIGHTS' of the levels: of a term whose children share a few columns, as each does under every node
//   log_tile    beside these: the logs of the table's numbers, once a session
//   EMIT        a block TILE slots of many of them, one after another: what they weigh together under every node, class by class. A row of sums a class that is there, which MASSES puts together with the other tiles' -- the weights
//               themselves, 64 times as much, stay in the block, unless they are asked for (L)
//
// An item, TILE slots of a (sample, variable), is two halves:
//
//   the products  a thread four nodes by eight slots: log theta + the first term + sum_r A[node][r] B[r][slot] + C[slot]
//   the sums      exponentials, relative to the largest of a warp's eight nodes, take the factors' place in shared memory. A lane adds up eight places of the slots as they lie by class (ORDER's record of the tile) for four nodes:
//                 what is between two others is a row's sum; what a stretch begins with, `first runs`, belongs to the row that the stretch before ends with, and is added where that one begins
//
// Sums that may have lost something (under SURE1) are rare: the block makes the item again then, in logs.
//
//   RATE        (`rate.cuh`) the slots' weights again, of a question's targets, and what they come to: so they are kept for nobody
//   SEEN        a block a token that a question observes: what it weighs under every state, as EMIT would have it -- with the same bits -- of slots whose weights nobody keeps
//
// What it costs (RTX PRO 6000; 32 ranks): shared memory hands out 128 bytes a cycle, the products' factors take 3,800 cycles of it an item, all else some 1,000. So two blocks a multiprocessor: while one adds up, or waits for an item's
// factors, the other multiplies -- hence no more shared memory than half of what blocks that run together have (48 KB each), and 128 registers a thread.
#pragma once

namespace {

constexpr int FACTOR = 32, NE = 256;                                     // the most ranks of the term with a column a slot; its threads
constexpr int FIRST_COLUMNS = 128;                                       // the most columns of the term before it
// P [sample][variable][column][64], `cols` of them (0: there is no such term); rows [sample][variable][all][64], log2, where the records say; L [sample][variable][K][64]; most: the most rows of a tile; step: how many items on a
// block's next one is; b0: the first item's sample; own: 1 where a sample has slots of its own
struct EmitArgs { Sum s[MOST_SUMS]; const float* logs; const float* P; float* L; float* rows; const u16* records; int K, nv, vars, items, step, cols, tiles, b0, own, most, all; };
enum { SUMS, BOTH, ALONE };                                              // what it leaves: the sums by class; the weights too; these alone
__device__ __forceinline__ void copy16(void* to, const void* from) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(to)), "l"(from)); }
#define COMMIT_GROUP() asm volatile("cp.async.commit_group;\n" ::)
#define WAIT_GROUPS(n) asm volatile("cp.async.wait_group %0;\n" ::"n"(n))

__host__ __device__ __forceinline__ constexpr int first_words() { return FACTOR * 64 + FACTOR * FIRST_COLUMNS; }
__device__ __forceinline__ void first_term(const Sum& s, long b, int nv, int W, float* P, float* raw) {                                      // (NT threads)
    const int tid = threadIdx.x, i0 = 4 * (tid & 15), c0 = 8 * (tid >> 4), R = s.R[0], M = s.M;
    float* const sA = raw; float* const sB = raw + FACTOR * 64;          // [rank][node], [rank][column]
    const float* const a = s.A[0] + b * s.sA[0]; const float* const c = s.B[0] + b * s.sB[0];
    {
        constexpr int EACH = FACTOR * 64 / NT, MORE = FACTOR * FIRST_COLUMNS / NT; float x[EACH], y[MORE];
#pragma unroll
        for (int u = 0; u < EACH; u++) { const int k = tid + u * NT, r = k >> 6, i = k & 63; x[u] = r < R && i < M ? __ldg(a + i * R + r) : 0.f; }
#pragma unroll
        for (int u = 0; u < MORE; u++) { const int k = tid + u * NT, r = k / FIRST_COLUMNS, j = k % FIRST_COLUMNS; y[u] = r < R && j < W ? __ldg(c + r * W + j) : 0.f; }
#pragma unroll
        for (int u = 0; u < EACH; u++) sA[tid + u * NT] = x[u];
#pragma unroll
        for (int u = 0; u < MORE; u++) sB[tid + u * NT] = y[u];
    }
    __syncthreads();
    if (c0 >= W) return;
    float4 v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = all4(0.f);
#pragma unroll 4
    for (int r = 0; r < FACTOR; r++) {
        const float4 x = *reinterpret_cast<const float4*>(sA + r * 64 + i0), y0 = *reinterpret_cast<const float4*>(sB + r * FIRST_COLUMNS + c0), y1 = *reinterpret_cast<const float4*>(sB + r * FIRST_COLUMNS + c0 + 4);
        const float y[8] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w};
#pragma unroll
        for (int j = 0; j < 8; j++) v[j] = make_float4(fmaf(x.x, y[j], v[j].x), fmaf(x.y, y[j], v[j].y), fmaf(x.z, y[j], v[j].z), fmaf(x.w, y[j], v[j].w));
    }
    float* const to = P + ((b * nv - 1 - s.id) * W + c0) * 64 + i0;
#pragma unroll
    for (int j = 0; j < 8; j++) if (c0 + j < W) *reinterpret_cast<float4*>(to + 64 * j) = v[j];
}

// shared memory: an item's factors, A [node][rank], B [rank][slot], the prior [slot]; then in their place the exponentials [8 warps][2 x 4 nodes][slot], a row two places longer than it need be: what a warp reads at a time lies in
// many banks. The record; the first runs' sums [8][2][16 stretches]; the rows' [8][2][most]; whether an item has to be made again
constexpr int STRIDE = TILE + 2, PLACE = 16 * STRIDE * 4, FACTORS = 64 * FACTOR + FACTOR * TILE + TILE;
static_assert(FACTORS <= PLACE && SHEET % 8 == 0);
__host__ __device__ __forceinline__ constexpr int emit_words(int most) { return PLACE + SHEET / 2 + 8 * 2 * 16 * 4 + most * 64 + 4; }
constexpr int TOGETHER = 48 << 10;                                       // bytes of shared memory a block, for two of them to run side by side
template <class F> __device__ __forceinline__ float4 each_of(const float4& x, F f) { return make_float4(f(x.x), f(x.y), f(x.z), f(x.w)); }
// all of them are there before any is used: else the compiler waits for one or two at a time, to save registers
__device__ __forceinline__ void hold(float4& x) { asm volatile("" : "+f"(x.x), "+f"(x.y), "+f"(x.z), "+f"(x.w)); }

// A tile's products, of EMIT's items and of RATE's (`rate.cuh`): by NE threads, four nodes from n0 on by eight slots each (`slot`, after its first one c0). In shared memory an item's factors, at `raw` [FACTORS]: A [node][rank], B [rank][slot], the prior [slot].
// A warp has eight nodes and all slots of the tile, as EMIT's sums by class need it; or (BY_SLOTS) 16 slots and all nodes, which are whole lines of whatever lies by slot, and A by four ranks and a node's place among four [32][16][4]: what the warp reads at a time
template <bool BY_SLOTS> struct Products {
    float* const raw; const int tid, lane, w, half, h, n0, c0, M, N, R;
    __device__ __forceinline__ Products(const Sum& s, float* raw, int tid, int tile) : raw(raw), tid(tid), lane(tid & 31), w(tid >> 5), half(lane >> 4), h(lane & 15), n0(BY_SLOTS ? 4 * h : 8 * w + 4 * half), c0(tile * TILE), M(s.M), N(s.N), R(s.R[1]) {}
    __device__ __forceinline__ int slot(int j) const { return BY_SLOTS ? 16 * w + 8 * half + j : 4 * h + (j & 3) + 16 * (j & 4); }        // of the thread's eight
    // the factors of sample b, on their way
    __device__ __forceinline__ void ask(const float* A, const float* B, const float* C) const {
#pragma unroll
        for (int u = 0; u < FACTOR * TILE / 4 / NE; u++) { const int k = tid + u * NE, r = k / (TILE / 4), q = 4 * (k % (TILE / 4)); if (r < R && c0 + q < N) copy16(raw + 64 * FACTOR + 4 * k, B + (long)r * N + c0 + q); }
#pragma unroll
        for (int u = 0; u < 64 * FACTOR / 4 / NE; u++) {
            const int k = tid + u * NE;
            if constexpr (BY_SLOTS) { const int i = k / (FACTOR / 4), r = k % (FACTOR / 4); if (i < M && 4 * r < R) copy16(raw + 4 * ((4 * r + (i & 3)) * 16 + (i >> 2)), A + i * R + 4 * r); } else if (k < M * (R / 4)) copy16(raw + 4 * k, A + 4 * k);
        }
        if (tid < TILE / 4 && C && c0 + 4 * tid < N) copy16(raw + 64 * FACTOR + FACTOR * TILE + 4 * tid, C + c0 + 4 * tid);
    }
    // the thread's own logs of the table [slot][node], the same ones for every item; its slots' columns of the first term
    __device__ __forceinline__ void numbers(const float* logs, float4 (&th)[8]) const {
#pragma unroll
        for (int j = 0; j < 8; j++) th[j] = __ldg(reinterpret_cast<const float4*>(logs + (long)(c0 + slot(j)) * 64 + n0));
    }
    __device__ __forceinline__ void columns(const Sum& s, int (&col)[8]) const {
#pragma unroll
        for (int j = 0; j < 8; j++) col[j] = s.R[0] && c0 + slot(j) < N ? __ldg(s.map[0] + c0 + slot(j)) : 0;
    }
    __device__ __forceinline__ void multiply(float4 (&v)[8]) const {
        const float4* const sA = reinterpret_cast<const float4*>(BY_SLOTS ? raw + 4 * h : raw + n0 * R); const float4* const sB = reinterpret_cast<const float4*>(raw + 64 * FACTOR) + (BY_SLOTS ? 4 * w + 2 * half : h);
#pragma unroll 1
        for (int r = 0; r < R; r += 4) {
            float4 a[4];
#pragma unroll
            for (int i = 0; i < 4; i++) a[i] = BY_SLOTS ? sA[(r + i) * 16] : *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(sA) + i * R + r);
#pragma unroll
            for (int q = 0; q < 4; q += 2) {
                float4 b[2][2];
#pragma unroll
                for (int p = 0; p < 2; p++) { b[p][0] = sB[(r + q + p) * (TILE / 4)]; b[p][1] = sB[(r + q + p) * (TILE / 4) + (BY_SLOTS ? 1 : 16)]; }
#pragma unroll
                for (int p = 0; p < 2; p++) {
                    const auto of = [&](const float4& x) { return q + p == 0 ? x.x : q + p == 1 ? x.y : q + p == 2 ? x.z : x.w; };
                    const float g0 = of(a[0]), g1 = of(a[1]), g2 = of(a[2]), g3 = of(a[3]), e[8] = {b[p][0].x, b[p][0].y, b[p][0].z, b[p][0].w, b[p][1].x, b[p][1].y, b[p][1].z, b[p][1].w};
#pragma unroll
                    for (int j = 0; j < 8; j++) v[j] = make_float4(fmaf(g0, e[j], v[j].x), fmaf(g1, e[j], v[j].y), fmaf(g2, e[j], v[j].z), fmaf(g3, e[j], v[j].w));
                }
            }
        }
    }
    // the slots' weights, of the products and the logs; prior: whether there is one
    static __device__ __forceinline__ float4 weight(const float4& v, float c, const float4& t) { const auto of = [&](float v, float t) { const float y = fmaf(v + c, LOG2E, t); return t == NEG ? NEG : y; }; return make_float4(of(v.x, t.x), of(v.y, t.y), of(v.z, t.z), of(v.w, t.w)); }
    __device__ __forceinline__ void weigh(float4 (&v)[8], const float4 (&th)[8], bool prior) const {
        const float4* const sC = reinterpret_cast<const float4*>(raw + 64 * FACTOR + FACTOR * TILE) + (BY_SLOTS ? 4 * w + 2 * half : h); const float4 x = sC[0], y = sC[BY_SLOTS ? 1 : 16]; const float c[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
#pragma unroll
        for (int j = 0; j < 8; j++) v[j] = weight(v[j], prior ? c[j] : 0.f, th[j]);
    }
};

// The logs of a table's numbers that all of a batch's slots share, log2 [tiles of TILE slots][64] (NEG: there is none): a block TILE slots, NE threads
__device__ __forceinline__ void log_tile(const Sum& s, const float* theta, int tile, float* to) {
    const Products<true> p(s, nullptr, threadIdx.x, tile); const int N = s.N, M = s.M, n0 = p.n0; int g[8]; float4 q[8];
    const auto block = [&](int c, int i) { return c < N && i < M ? __ldg(s.first + (i >> s.lb) * s.blocks + (c >> s.lc)) : -1; };
    const auto at = [&](int g, int c, int i) { return theta + g + ((c & ((1 << s.lc) - 1)) << s.lb) + (i & ((1 << s.lb) - 1)); };
#pragma unroll
    for (int j = 0; j < 8; j++) g[j] = block(p.c0 + p.slot(j), n0);
    if (quads_of(s, theta)) {
#pragma unroll
        for (int j = 0; j < 8; j++) q[j] = g[j] < 0 ? all4(0.f) : __ldg(reinterpret_cast<const float4*>(at(g[j], p.c0 + p.slot(j), n0)));
    } else {
#pragma unroll
        for (int j = 0; j < 8; j++) { const int c = p.c0 + p.slot(j); const auto one = [&](int i) { const int g = block(c, n0 + i); return g < 0 ? 0.f : __ldg(at(g, c, n0 + i)); }; q[j] = make_float4(one(0), one(1), one(2), one(3)); }
    }
#pragma unroll
    for (int j = 0; j < 8; j++)
        *reinterpret_cast<float4*>(to + (long)(p.c0 + p.slot(j)) * 64 + n0) = each_of(q[j], [](float y) { const bool tiny = y < 0x1p-126f; const float l = lg(tiny ? y * 0x1p24f : y) - (tiny ? 24.f : 0.f); return y == 0.f ? NEG : l; });            // (tiny: a denormal)
}

template <int WHAT> __global__ void __launch_bounds__(NE, 2) ch_emit_kernel(const EmitArgs A) {
    extern __shared__ __align__(16) float raw[];
    const int tile = blockIdx.x % A.tiles, it0 = blockIdx.x / A.tiles; const Products<false> p(A.s[0], raw, threadIdx.x, tile);                // (one shape for all of its variables)
    const int tid = p.tid, lane = p.lane, w = p.w, half = p.half, h = p.h, n0 = p.n0, c0 = p.c0, R = p.R; const auto slot = [&](int j) { return p.slot(j); };
    const auto stored = [](int o) { return ((o & 3) + 4 * (o >> 6)) * 16 + (o >> 2 & 15); };                                          // (slot(j) at 16 j + h: a warp writes whole lines)
    unsigned char* const record = reinterpret_cast<unsigned char*>(raw + PLACE); const u16* const told = reinterpret_cast<const u16*>(record); const unsigned char* const ends = record + 2 * (HEAD + 2 * TILE);
    float4* const sX = reinterpret_cast<float4*>(raw) + STRIDE * (2 * w + half);
    float4* const sR = reinterpret_cast<float4*>(raw + PLACE + SHEET / 2) + 16 * (2 * w + half); float4* const sD = reinterpret_cast<float4*>(raw + PLACE + SHEET / 2 + 8 * 2 * 16 * 4) + A.most * (2 * w + half);
    int* const again = reinterpret_cast<int*>(raw + PLACE + SHEET / 2 + 8 * 2 * 16 * 4 + A.most * 64);

    struct Item { const float* a; const float* b; const float* c; long table, list; };
    auto item = [&](int it) {
        const int n = it % A.vars, b = A.b0 + it / A.vars; const Sum& s = A.s[n]; const int t = -1 - s.id; Item x;
        x.a = s.A[1] + (long)b * s.sA[1]; x.b = s.B[1] + (long)b * s.sB[1]; x.c = s.C ? s.C + (long)b * s.sC : nullptr; x.table = (long)b * A.nv + t; x.list = A.own ? x.table : t; return x;
    };
    auto ask = [&](const Item& x) {
        p.ask(x.a, x.b, x.c);
        if (WHAT != ALONE && tid >= TILE / 4 && tid < TILE / 4 + SHEET / 8) copy16(record + 16 * (tid - TILE / 4), A.records + (x.list * A.tiles + tile) * SHEET + 8 * (tid - TILE / 4));
    };
    float4 th[8], v[8]; int col[8]; p.columns(A.s[0], col);              // (before the factors, as an item's first terms are: whatever is asked for next comes behind these)
    auto first = [&](const Item& x, int j) { return A.cols ? __ldg(reinterpret_cast<const float4*>(A.P + (x.table * A.cols + col[j]) * 64 + n0)) : all4(0.f); };
    auto firsts = [&](const Item& x) {
#pragma unroll
        for (int j = 0; j < 8; j++) v[j] = first(x, j);
    };
    int it = it0; Item now = item(it);
    firsts(now); ask(now);
    COMMIT_GROUP();
    if (WHAT != ALONE && tid == 0) *again = 0;
    p.numbers(A.logs, th);
    auto row_at = [&](const Item& x, int row) { return reinterpret_cast<float4*>(A.rows + (x.table * A.all + told[HEAD + TILE + row]) * 64 + n0); };

    // an item whose sums have lost something: in logs
    auto in_logs = [&](const Item& x) {
        const bool prior = x.c != nullptr; float4 y[8];                  // (no index that is known at run time alone: the arrays would be in memory, here and in the loop)
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float4 v = first(x, j); const float* const b = raw + 64 * FACTOR + slot(j); const float* const sA = raw + n0 * R;
#pragma unroll 1
            for (int r = 0; r < R; r++) { const float e = b[r * TILE]; v = make_float4(fmaf(sA[r], e, v.x), fmaf(sA[R + r], e, v.y), fmaf(sA[2 * R + r], e, v.z), fmaf(sA[3 * R + r], e, v.w)); }
            y[j] = p.weight(v, prior ? raw[64 * FACTOR + FACTOR * TILE + slot(j)] : 0.f, th[j]);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 8; j++) sX[16 * j + h] = y[j];
        __syncwarp();
#pragma unroll 1
        for (int row = h; row < told[0]; row += 16) {
            Acc a[4]; a[0].clear(); a[1].clear(); a[2].clear(); a[3].clear();
#pragma unroll 1
            for (int p = row ? ends[row - 1] : 0; p < ends[row]; p++) { const float4 y = sX[stored(told[HEAD + p] & 127)]; a[0].add(y.x); a[1].add(y.y); a[2].add(y.z); a[3].add(y.w); }
            *row_at(x, row) = make_float4(a[0].log(), a[1].log(), a[2].log(), a[3].log());
        }
    };

#pragma unroll 1
    for (;;) {
        const bool on = it < A.items;
        WAIT_GROUPS(0);
        __syncthreads();
        if constexpr (WHAT != ALONE) {
            if (__builtin_expect(*again, 0)) {                           // the item before: its factors once more, then this one's
                const Item last = item(it - A.step);
                __syncthreads();
                ask(last);
                COMMIT_GROUP(); WAIT_GROUPS(0);
                if (tid == 0) *again = 0;
                __syncthreads();
                in_logs(last);
                __syncthreads();
                if (on) { firsts(now); ask(now); }
                COMMIT_GROUP(); WAIT_GROUPS(0);
                __syncthreads();
            }
        }
        if (!on) break;
        p.multiply(v);
        p.weigh(v, th, now.c != nullptr);
        if constexpr (WHAT != SUMS) {
            float4* const to = reinterpret_cast<float4*>(A.L + (now.table * A.K + c0) * 64 + n0);
#pragma unroll
            for (int j = 0; j < 8; j++) if (c0 + slot(j) < A.K) to[16l * slot(j)] = v[j];
        }
        __syncthreads();                                                 // (the factors are read)
        const Item here = now;
        it += A.step;
        if constexpr (WHAT == ALONE) { if (it < A.items) { now = item(it); firsts(now); ask(now); } COMMIT_GROUP(); continue; }
        // relative to the warp's largest, 2^100 times as large: nothing where a slot has no weight, else at least the least normal number. (A NaN stays one, and is the largest)
        float m = NEG;
        {
            bool odd = false;
#pragma unroll
            for (int j = 0; j < 8; j++) { const float x = fmaxf(v[j].x, v[j].y), y = fmaxf(v[j].z, v[j].w), sum = (v[j].x + v[j].y) + (v[j].z + v[j].w); m = fmaxf(m, fmaxf(x, y)); odd = odd || sum != sum; }
            m = wmax(odd ? __builtin_nanf("") : m);
        }
        m = m == NEG ? 0.f : m;
        const float z = UP1 - m;
#pragma unroll
        for (int j = 0; j < 8; j++) v[j] = each_of(v[j], [&](float y) { const float x = fmaxf(y + z, -126.f); return y == NEG ? NEG : x; });
#pragma unroll
        for (int j = 0; j < 8; j++) hold(v[j]);
#pragma unroll
        for (int j = 0; j < 8; j++) v[j] = each_of(v[j], [](float y) { return ex2(y); });
#pragma unroll
        for (int j = 0; j < 8; j++) hold(v[j]);
#pragma unroll
        for (int j = 0; j < 8; j++) sX[16 * j + h] = v[j];
        // the lane's eight places, for its four nodes: the runs of a row
        const int2 top = *reinterpret_cast<const int2*>(told); const int d = top.x & 0xffff, n = top.x >> 16; const float4 w4 = reinterpret_cast<const float4*>(told + HEAD)[h];
        const unsigned word[4] = {__float_as_uint(w4.x), __float_as_uint(w4.y), __float_as_uint(w4.z), __float_as_uint(w4.w)}; const int before = h && 8 * h < n ? told[HEAD + 8 * h - 1] >> 8 : -1;
        __syncwarp();
        float4 a = all4(0.f); const int row0 = 8 * h < n ? (int)(word[0] >> 8 & 255u) : -1; int row = row0, runs = 0;
        {
            int r[8]; float4 x[8];
#pragma unroll
            for (int k = 0; k < 8; k++) { const unsigned o = k & 1 ? word[k >> 1] >> 16 : word[k >> 1] & 0xffffu; r[k] = 8 * h + k < n ? (int)(o >> 8) : 255; x[k] = sX[stored(o & 127)]; }
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const bool there = r[k] != 255, other = there && r[k] != row; const float stay = other ? 0.f : 1.f, one = there ? 1.f : 0.f;
                if (other) { float4* const to = runs ? sD + row : sR + h; *to = a; }
                runs += other; row = other ? r[k] : row;
                a = make_float4(fmaf(a.x, stay, x[k].x * one), fmaf(a.y, stay, x[k].y * one), fmaf(a.z, stay, x[k].z * one), fmaf(a.w, stay, x[k].w * one));
            }
        }
        if (!runs) sR[h] = a;
        const int behind = row >= 0 ? (ends[row] - 1 >> 3) - h : 0;       // (in so many more stretches the last one goes on)
        __syncwarp();
        {
            const bool began = before == row0, mine = row >= 0 && (runs || !began);                                                  // (whether its first row began in the stretch before; its last one is put together here)
            if (runs && !began) sD[row0] = sR[h];
#pragma unroll
            for (int u = 1; u < 16; u++) { const float4 x = mine && u <= behind ? sR[h + u] : all4(0.f); a = add4(a, x); }
            if (mine) sD[row] = a;
        }
        float4* to[3];
#pragma unroll
        for (int u = 0; u < 3; u++) to[u] = h + 16 * u < d ? row_at(here, h + 16 * u) : nullptr;
        const int more = d > 48 ? d : 0;                                 // (as many rows as that are rare: out with them before the record goes)
        bool low = false; const float back = m - UP1;
        auto out = [&](float4* to, const float4& x) {
            *to = each_of(x, [&](float x) { const float y = lg(x) + back; return x == 0.f ? NEG : y; });
            const auto lost = [](float x) { return x > 0.f && x < SURE1; }; low = low || lost(x.x) || lost(x.y) || lost(x.z) || lost(x.w);
        };
        __syncwarp();
#pragma unroll 1
        for (int row = h + 48; row < more; row += 16) out(row_at(here, row), sD[row]);
        __syncthreads();                                                 // (the exponentials are read, and the record: the next item's factors take their place)
        if (it < A.items) { now = item(it); firsts(now); ask(now); }
        COMMIT_GROUP();
#pragma unroll
        for (int u = 0; u < 3; u++) if (h + 16 * u < d) out(to[u], sD[h + 16 * u]);
        if (low) *again = 1;
    }
}

// What a batch's slots share: the logs of the table; the first terms, of `cols` columns (none: 0); the slots' tokens (none: their numbers); the sum of some variable. And what a variable's has of its own, in words
struct Slots { const float* logs; const float* P; const int* ids; int cols; Sum of; };
struct Own {
    const float* A[2]; const float* B[2]; const float* C; int sA[2], sB[2], sC, pad;
    __host__ static Own of(const Sum& s) { return {{s.A[0], s.A[1]}, {s.B[0], s.B[1]}, s.C, {s.sA[0], s.sA[1]}, {s.sB[0], s.sB[1]}, s.sC, 0}; }
    __device__ __forceinline__ Sum with(Sum s) const { s.A[0] = A[0]; s.A[1] = A[1]; s.B[0] = B[0]; s.B[1] = B[1]; s.C = C; s.sA[0] = sA[0]; s.sA[1] = sA[1]; s.sB[0] = sB[0]; s.sB[1] = sB[1]; s.sC = sC; return s; }
};
constexpr int OWN = sizeof(Own) / 4; static_assert(OWN == 16);

// What the token of a sample's variable weighs under state i < 64, log2, as EMIT has it, with the same bits; slot: where it is among the slots (-1: nowhere, then NEG). By TEAM threads, i of them: 64, or 256, which ask for the slots and the factors' rows together, in whole
// lines. x: the variable's sum; list: of its slots; `on`: whether there is such a variable, and token (-1: it has none): only what is done with the slots waits for it; P: the first terms of the variable [cols][64], where they are kept. In shared memory the team's `room`
// [room_words]; the block has to pass `sync` with it twice. Two trips to the device's memory: with the slots go their columns, so that whoever has the token can say what the others then ask for. The first one is asked for apart: what else the caller wants comes behind it
struct Weighed1 { float y; int slot; };
constexpr int room_words(int team) { return 2 * FACTOR + 2 * (team / 32) + (team > 64 ? 64 * FACTOR : 0); }
template <int TEAM> struct Token1 {
    static constexpr int QUADS = SLOTS / 4 / TEAM, TEAMS = TEAM / 32; static_assert(TEAM == 64 || TEAM == 256);
    int4 v[QUADS], m[QUADS]; float4 a[FACTOR / 4];
    __device__ __forceinline__ void ask(const Sum& x, const int* ids, int K, long b, long list, int i, bool on, float* room) {
#pragma unroll
        for (int u = 0; u < QUADS; u++) { const int q = i + TEAM * u; v[u] = !on || 4 * q >= K ? make_int4(-2, -2, -2, -2) : ids ? __ldg(reinterpret_cast<const int4*>(ids + list * K) + q) : make_int4(4 * q, 4 * q + 1, 4 * q + 2, 4 * q + 3); }
#pragma unroll
        for (int u = 0; u < QUADS; u++) { const int q = i + TEAM * u; m[u] = on && x.R[0] && 4 * q < x.N ? __ldg(reinterpret_cast<const int4*>(x.map[0]) + q) : make_int4(-1, -1, -1, -1); }
        const float* const A = x.A[1] + b * x.sA[1]; const int R = x.R[1];
        if constexpr (TEAM > 64) {
            float* const rows = room + 2 * FACTOR + 2 * TEAMS;           // ([64][R]: as they lie)
#pragma unroll
            for (int u = 0; u < 64 * FACTOR / 4 / TEAM; u++) { const int q = i + TEAM * u; if (on && q < x.M * (R / 4)) send16(rows + 4 * q, A + 4 * q); }
        } else {
#pragma unroll
            for (int r = 0; r < FACTOR / 4; r++) a[r] = on && i < x.M && 4 * r < R ? __ldg(reinterpret_cast<const float4*>(A + i * R) + r) : all4(0.f);
        }
    }
    template <class Sync> __device__ __forceinline__ Weighed1 weigh(const Sum& x, const float* logs, const float* P, long b, int token, int i, bool on, float* room, Sync sync) {
        const int R0 = x.R[0], R1 = x.R[1], lane = i & 31; int* const said = reinterpret_cast<int*>(room) + 2 * FACTOR; const auto part = [](const int4& x, int j) { return j == 0 ? x.x : j == 1 ? x.y : j == 2 ? x.z : x.w; };
        {
            int k = -1, col = 0;
#pragma unroll
            for (int u = 0; u < QUADS; u++) { const int j = v[u].x == token ? 0 : v[u].y == token ? 1 : v[u].z == token ? 2 : v[u].w == token ? 3 : -1; if (on && token >= 0 && j >= 0) { k = 4 * (i + TEAM * u) + j; col = part(m[u], j); } }
            const unsigned has = __ballot_sync(FULL, k >= 0); const int from = has ? __ffs(has) - 1 : 0; k = __shfl_sync(FULL, k, from); col = __shfl_sync(FULL, col, from);
            if (!lane) { said[2 * (i >> 5)] = k; said[2 * (i >> 5) + 1] = col; }
        }
        if constexpr (TEAM > 64) all_sent();
        sync();
        int k = -1, col = 0;
#pragma unroll
        for (int u = 0; u < TEAMS; u++) { const int2 y = reinterpret_cast<const int2*>(said)[u]; if (y.x >= 0) { k = y.x; col = y.y; } }
        const bool some = on && k >= 0 && k < x.N, there = some && i < 64 && i < x.M, first = there && R0 && !P; float4 a0[FACTOR / 4];
        float w = there && R0 && P ? __ldg(P + col * 64 + i) : 0.f; const float y = there ? __ldg(logs + (long)k * 64 + i) : NEG, c = there && x.C ? __ldg(x.C + b * x.sC + k) : 0.f;
        if (i < FACTOR) { room[FACTOR + i] = some && i < R1 ? __ldg(x.B[1] + b * x.sB[1] + (long)i * x.N + k) : 0.f; room[i] = some && R0 && !P && i < R0 ? __ldg(x.B[0] + b * x.sB[0] + (long)i * x.W[0] + col) : 0.f; }
        const float* const A0 = x.A[0] + b * x.sA[0] + i * R0;
#pragma unroll
        for (int r = 0; r < FACTOR / 4; r++) {
            const auto one = [&](int j) { return 4 * r + j < R0 ? __ldg(A0 + 4 * r + j) : 0.f; };
            a0[r] = !first || 4 * r >= R0 ? all4(0.f) : x.wide ? __ldg(reinterpret_cast<const float4*>(A0) + r) : make_float4(one(0), one(1), one(2), one(3));
        }
        sync();
        if (!there) return {NEG, k};
        if constexpr (TEAM > 64) {
            const float* const row = room + 2 * FACTOR + 2 * TEAMS + i * R1;
#pragma unroll
            for (int r = 0; r < FACTOR / 4; r++) a[r] = 4 * r < R1 ? *reinterpret_cast<const float4*>(row + 4 * r) : all4(0.f);
        }
        const auto along = [&](const float4 (&a)[FACTOR / 4], const float* sB, int R) {                                                          // (in the order that `first_term` and EMIT have)
#pragma unroll
            for (int r = 0; r < FACTOR / 4; r++) { const float4 f = reinterpret_cast<const float4*>(sB)[r]; w = 4 * r < R ? fmaf(a[r].x, f.x, w) : w; w = 4 * r + 1 < R ? fmaf(a[r].y, f.y, w) : w; w = 4 * r + 2 < R ? fmaf(a[r].z, f.z, w) : w; w = 4 * r + 3 < R ? fmaf(a[r].w, f.w, w) : w; }
        };
        if (first) along(a0, room, R0);
        along(a, room + FACTOR, R1);
        return {y == NEG ? NEG : fmaf(w + c, LOG2E, y), k};
    }
};
// of [entries]: {sample * variables + variable, token}, the variables from `from` on, which `s` are of; to [samples][variables][64], log2; slot [samples][variables]: -1: none of them has it
struct SeenArgs { Sum s[MOST_SUMS]; const float* logs; const float* P; const int* ids; const int2* of; float* to; int* slot; int K, nv, own, apart, from, cols; };
__global__ void __launch_bounds__(64) ch_seen_kernel(const SeenArgs A) {                                                       // CTA an entry: a thread a state
    __shared__ __align__(16) float room[room_words(64)];
    const int i = threadIdx.x; const int2 e = __ldg(A.of + blockIdx.x); const int t = e.x % A.nv; const long b = e.x / A.nv;
    Token1<64> q; q.ask(A.s[t - A.from], A.ids, A.K, b, A.own ? e.x : t, i, true, room);
    const Weighed1 y = q.weigh(A.s[t - A.from], A.logs, A.P ? A.P + (long)(A.apart ? e.x : t) * A.cols * 64 : nullptr, b, e.y, i, true, room, [] { __syncthreads(); });
    if (i == 0) A.slot[e.x] = y.slot;
    A.to[(long)e.x * 64 + i] = y.y;
}

}  // namespace

// The slots' weights of a batch (chain.cu, which this is a part of), in place of WEIGHTS where there are many (sample, variable)s whose sums over the slots share one table of parameters:
//
//   first_term  a block a (sample, variable), beside WEIGHTS' of the levels: of a term whose children share a few columns, as each does under every node
//   EMIT        a block TILE slots of many of them, one after another: their weights (L), and every node's sum over 64 of them (`part`). While it is at one the factors of the next are there, and those of the one after it on their
//               way. Beside its blocks, ORDER's: they mostly wait for one another
//
// They need nothing of the automaton, and neither do the slots' sums by class (MASSES): the device is at them while the host finds out what the slots lead to. A batch goes through both group by group, as many samples at once as have their
// weights and factors in L2 together.
//
// What it costs (RTX PRO 6000; 32 ranks, 1,024 slots, 15 variables; cycles of an item of 128 slots): the products 4,300, all but 300 of them shared memory's to hand out the factors; the logs, and memory with the factors and the weights,
// 3,000; the sums 1,100. (WEIGHTS: a tile of 64 slots has the factors and the parameters for itself, four times what EMIT reads.)
#pragma once

namespace {

constexpr int TILE = 128, FACTOR = 32, NE = 512;                         // slots of a CTA; the most ranks of the term with a column a slot; its threads
constexpr int FIRST_COLUMNS = 128;                                       // the most columns of the term before it
// P [sample][variable][column][64], `cols` of them (0: there is no such term); step: how many items on a block's next one is; b0: the first item's sample; the blocks after `tiles` x `step`: ORDER's
struct EmitArgs { Sum s[MOST_SUMS]; const float* theta; const float* P; float* L; float* part; OrderArgs order; int K, nv, vars, items, step, cols, tiles, b0; };
__device__ __forceinline__ void copy16(float* to, const float* from) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(to)), "l"(from)); }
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

constexpr int FACTORS = 64 * FACTOR + FACTOR * TILE + TILE;              // of an item: A [node][rank], B [rank][slot], the prior [slot]
__host__ __device__ __forceinline__ constexpr int emit_words() { return 2 * FACTORS; }
__global__ void __launch_bounds__(NE) ch_emit_kernel(const EmitArgs A) {
    extern __shared__ __align__(16) float raw[];
    static_assert(NE == NM);
    if ((int)blockIdx.x >= A.tiles * A.step) { order_list<NE>(A.order, blockIdx.x - A.tiles * A.step, raw); return; }
    // a thread four nodes, from n0 on, by four slots, from j0 on; the two halves of a warp have neighbouring nodes, so that together they write whole sectors, and each has 64 slots of its nodes: half a tile
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, tile = blockIdx.x % A.tiles, it0 = blockIdx.x / A.tiles, half = w >> 3, n0 = 8 * (w & 7) + 4 * (lane >> 4), j0 = 64 * half + 4 * (lane & 15), c0 = tile * TILE;
    const Sum& s0 = A.s[0]; const int M = s0.M, N = s0.N, R = s0.R[1];   // (one shape for all of its variables)
    // An item: its variable and sample. Two of them have room for their factors: one, and the next one from when those of the one before it are read
    struct Item { int n, b; const float* a; const float* b1; const float* c; long table; };
    auto item = [&](int n, int b) {
        const Sum& s = A.s[n]; const int t = -1 - s.id; Item x; x.n = n; x.b = b;
        x.a = s.A[1] + (long)b * s.sA[1]; x.b1 = s.B[1] + (long)b * s.sB[1] + c0; x.c = s.C ? s.C + (long)b * s.sC + c0 : nullptr; x.table = (long)b * A.nv + t; return x;
    };
    const int over = A.step / A.vars, on = A.step % A.vars;
    auto after = [&](const Item& x) { const int n = x.n + on, more = n >= A.vars; return item(more ? n - A.vars : n, x.b + over + more); };
    auto ask = [&](const Item& x, int at) {
        float* const o = raw + at * FACTORS;
#pragma unroll
        for (int u = 0; u < FACTOR * TILE / 4 / NE; u++) { const int k = tid + u * NE, r = k / (TILE / 4), q = 4 * (k % (TILE / 4)); if (r < R && c0 + q < N) copy16(o + 64 * FACTOR + 4 * k, x.b1 + (long)r * N + q); }
        if (tid < M * (R / 4)) copy16(o + 4 * tid, x.a + 4 * tid);
        if (tid < TILE / 4 && x.c && c0 + 4 * tid < N) copy16(o + 64 * FACTOR + FACTOR * TILE + 4 * tid, x.c + 4 * tid);
    };
    const bool two_of = it0 + A.step < A.items;
    Item x = item(it0 % A.vars, A.b0 + it0 / A.vars), y1 = two_of ? after(x) : x; int at = 0;
    ask(x, 0);
    COMMIT_GROUP();
    if (two_of) ask(y1, 1);
    COMMIT_GROUP();
    // the logs of the thread's own numbers of the table, the same ones for every item
    int col[4]; float th[4][4];
    {
        int g[4][4]; float q[4][4]; const auto child = [&](int j) { return c0 + j0 + j; };
#pragma unroll
        for (int j = 0; j < 4; j++) {
#pragma unroll
            for (int i = 0; i < 4; i++) g[j][i] = child(j) < N && n0 + i < M ? (i && s0.lb >= 2 ? g[j][0] : __ldg(s0.first + ((n0 + i) >> s0.lb) * s0.blocks + (child(j) >> s0.lc))) : -1;
            col[j] = A.cols && child(j) < N ? __ldg(s0.map[0] + child(j)) : 0;
        }
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int i = 0; i < 4; i++) q[j][i] = g[j][i] < 0 ? 0.f : __ldg(A.theta + g[j][i] + ((child(j) & ((1 << s0.lc) - 1)) << s0.lb) + ((n0 + i) & ((1 << s0.lb) - 1)));
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int i = 0; i < 4; i++) { const float y = q[j][i]; const bool tiny = y < 0x1p-126f; th[j][i] = y == 0.f ? NEG : lg(tiny ? y * 0x1p24f : y) - (tiny ? 24.f : 0.f); }                                       // (tiny: a denormal)
    }
    for (int it = it0; it < A.items; it += A.step, at ^= 1) {
        const Item now = x; const bool more = it + 2 * A.step < A.items;
        x = y1; if (more) y1 = after(y1);
        float v[4][4]; float4 f[4];                                      // (the first term, made before: it comes while the others are multiplied)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            f[j] = A.cols ? __ldg(reinterpret_cast<const float4*>(A.P + (now.table * A.cols + col[j]) * 64 + n0)) : all4(0.f);
#pragma unroll
            for (int i = 0; i < 4; i++) v[i][j] = 0.f;
        }
        WAIT_GROUPS(1);
        __syncthreads();
        const float* const sA = raw + at * FACTORS + n0 * R; const float* const sB = raw + at * FACTORS + 64 * FACTOR + j0; const float* const sC = raw + at * FACTORS + 64 * FACTOR + FACTOR * TILE;
#pragma unroll 2
        for (int r = 0; r < R; r += 4) {
            float4 a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; i++) a[i] = *reinterpret_cast<const float4*>(sA + i * R + r);
#pragma unroll
            for (int q = 0; q < 4; q++) b[q] = *reinterpret_cast<const float4*>(sB + (r + q) * TILE);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float g[4] = {a[i].x, a[i].y, a[i].z, a[i].w};
#pragma unroll
                for (int q = 0; q < 4; q++) { v[i][0] = fmaf(g[q], b[q].x, v[i][0]); v[i][1] = fmaf(g[q], b[q].y, v[i][1]); v[i][2] = fmaf(g[q], b[q].z, v[i][2]); v[i][3] = fmaf(g[q], b[q].w, v[i][3]); }
            }
        }
        const float4 c4 = *reinterpret_cast<const float4*>(sC + j0);
        __syncthreads();                                                 // (its factors are read)
        if (more) ask(y1, at);
        COMMIT_GROUP();
        {
            const bool prior = now.c != nullptr; const float c[4] = {c4.x, c4.y, c4.z, c4.w};
            float4* const to = reinterpret_cast<float4*>(A.L + (now.table * A.K + c0 + j0) * 64 + n0);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float first[4] = {f[j].x, f[j].y, f[j].z, f[j].w};
#pragma unroll
                for (int i = 0; i < 4; i++) { const float y = (first[i] + (prior ? v[i][j] + c[j] : v[i][j])) * LOG2E + th[j][i]; v[i][j] = th[j][i] == NEG ? NEG : y; }
                if (c0 + j0 + j < A.K) to[16 * j] = make_float4(v[0][j], v[1][j], v[2][j], v[3][j]);
            }
        }
        // over the 64 slots of a half: relative to a node's largest
        float m[4], a[4];
#pragma unroll
        for (int i = 0; i < 4; i++) m[i] = fmaxf(fmaxf(v[i][0], v[i][1]), fmaxf(v[i][2], v[i][3]));
#pragma unroll
        for (int o = 8; o; o >>= 1)
#pragma unroll
            for (int i = 0; i < 4; i++) m[i] = fmaxf(m[i], shx(m[i], o));
#pragma unroll
        for (int i = 0; i < 4; i++) { m[i] = m[i] == NEG ? 0.f : m[i]; a[i] = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) a[i] += ex2(v[i][j] - m[i]); }
        const int node = lane & 3; const float largest = node == 0 ? m[0] : node == 1 ? m[1] : node == 2 ? m[2] : m[3];
        // (four sums over sixteen lanes: a lane keeps two and has another's of these, then one; then it is one lane's of four)
        const bool q = lane & 2, h = lane & 1; const float a0 = (q ? a[2] : a[0]) + shx(q ? a[0] : a[2], 2), a1 = (q ? a[3] : a[1]) + shx(q ? a[1] : a[3], 2);
        float sum = (h ? a1 : a0) + shx(h ? a0 : a1, 1); sum += shx(sum, 4); sum += shx(sum, 8);
        const int tile64 = 2 * tile + half;
        if ((lane & 15) < 4 && tile64 < A.K / 64) A.part[(now.table * (A.K / 64) + tile64) * 64 + n0 + node] = sum == 0.f ? NEG : lg(sum) + largest;
    }
}

}  // namespace

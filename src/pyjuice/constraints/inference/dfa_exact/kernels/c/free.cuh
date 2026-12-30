// Levels of a plain chain with nothing observed, in a launch of their own before a question's steps, for the sweeps of few columns (`sweep.cuh`) and of many (`wide.cuh`): by TILES of the sums' parameters, or by
// STEPS, whichever are said to take less (`plan_free`); the sweeps of many columns without gates, by tiles or among their own steps (`FREE_FROM`). A part of prefix.cu.
#pragma once
#include "steps.cuh"

namespace {

constexpr int FREE_FROM = 384;           // the latents from which on the sweeps of many columns without gates have them made by tiles (`pf_free_kernel`), not among their steps. MEASURED, 63 levels under automata of
                                         // 112, 405 and 745 columns, us: 256 latents 485, 586, 1,043 against 358, 486, 850; 384 latents 534, 682, 1,285 against 555, 882, 1,526; 1,024 957, 1,608, 4,442 against 1,937, 3,235, 7,440
static int FREE_BY = 0;                  // (for tests, of `plan_free`: 1: by tiles, 2: by steps, whatever these take)

// LEVELS WITH NOTHING OBSERVED, one after another: what a session's first question needs of a text that nobody has begun, all of it. Such a level is made at every column of its boundary, a product of
// [columns][inputs] and the sum's parameters [inputs][outputs]; of many latents the steps above, which read the parameters anew for every four columns, wait for these. Here every CTA keeps a TILE of them
// in shared memory, one of `a` parts of the inputs times one of `b` parts of the outputs, for as many levels as share them (a chain whose sums are tied: all), and multiplies it with the inputs of one of
// `g` parts of the columns. A level takes two turns, after each of which all wait for all:
//
//   MOVE   a CTA some latents: what the products of the level before add up to there, as logs, where these go; then the next sum's inputs, for every column the terms of the automaton's steps into it
//   SUM    a CTA its tile: eight columns and eight outputs a thread
//
// A column's inputs are 2^UP1 times as large as relative to a bound of the largest: the most that the columns it leads to can have, times the most of the sets. What a sum may have lost so is made again in logs.
//
// GATED: a tile is weighed by a sample's gates as it is read, and less its nodes' norms, which makes the sum's parameters distributions again: a level is no other than without gates, but for what of them is no normal number
// then. Of samples that have gates, and so values, of their own several are made at once, each by CTAs of its own.
struct FreeT {
    const float* matrix; const float* masses; const float* from; float* to; const int* first; const int* edges; const int* order;      // as `WayT`'s, but `edges`: those of the level alone; its columns, those of the most steps first
    int inputs, outputs, there, here;    // of the sum; the columns it starts from, and its own
    int steps, base, flags;              // the automaton's between, the first one's number; whether its parameters are others than the level's before, whether its masses are, << 1, which of `peaks` these' are, << 2
    int from_row, to_row, pad;           // how far on the next column's values begin, there and here
};
static_assert(sizeof(FreeT) == 96);
// GATED: a level's gates, of the first sample: `Walker::Step`'s (none: it has none); how far on the next node gate's are, log2 of the nodes and of the children that one is for; whether its sum's inputs are the nodes
struct FreeGates { const float* open; const float* norm; int grid, lgn, lgc, down; };
static_assert(sizeof(FreeGates) == 32);
// ... how far on the next sample's values are, its gates, its norms, the masses of its variables' sets (0: these are all samples')
struct FreeApart { long long values = 0, gates = 0, norms = 0, masses = 0; };
// a sample's of these
__device__ __forceinline__ FreeGates gates_of(const FreeGates* gates, long b, const FreeApart& apart) {
    FreeGates g; const int4* const p = reinterpret_cast<const int4*>(gates); reinterpret_cast<int4*>(&g)[0] = __ldg(p); reinterpret_cast<int4*>(&g)[1] = __ldg(p + 1);
    if (g.open) { g.open += b * apart.gates; g.norm += b * apart.norms; }
    return g;
}
// The gates of four outputs from o on, for input `at`, less the norms of the nodes among these
__device__ __forceinline__ float4 gates4(const FreeGates& g, int at, int o) {
    float4 y, z;
    if (g.down) {
        const float* const row = g.open + (long)(at >> g.lgn) * g.grid; z = all4(__ldg(g.norm + at));
        y = g.lgc >= 2 ? all4(__ldg(row + (o >> g.lgc))) : make_float4(__ldg(row + (o >> g.lgc)), __ldg(row + ((o + 1) >> g.lgc)), __ldg(row + ((o + 2) >> g.lgc)), __ldg(row + ((o + 3) >> g.lgc)));
    } else {
        auto gate = [&](int j) { return __ldg(g.open + (long)((o + j) >> g.lgn) * g.grid + (at >> g.lgc)); }; z = ask4(g.norm + o);
        y = g.lgn >= 2 ? all4(gate(0)) : make_float4(gate(0), gate(1), gate(2), gate(3));
    }
    return make_float4(y.x - z.x, y.y - z.y, y.z - z.z, y.w - z.w);
}
// Parameters x times 2^y (in two halves: of a node all of whose open children are improbable this is a large factor); `tiny`: one of them is there, and no normal number any more
__device__ __forceinline__ float4 weighed4(float4 x, float4 y, int& tiny) {
    const float c[4] = {x.x, x.y, x.z, x.w}, u[4] = {y.x, y.y, y.z, y.w}; float t[4];
#pragma unroll
    for (int j = 0; j < 4; j++) { const float half = ex2(0.5f * u[j]); t[j] = c[j] * half * half; if (__builtin_expect(t[j] < 0x1p-126f, 0)) if (c[j] > 0.f && u[j] > NEG) tiny = ~0; }
    return make_float4(t[0], t[1], t[2], t[3]);
}
// x: a level's inputs, y: parts of its products [a], both by J latents: [K / J][W][J], whose columns are in the level's `order`: what a CTA reads or writes lies in long runs (32 bytes at a time the L2 gives
// half of what it can). tops: the largest of a column's parts [2, in turns][a][W], as bits; lost: whether a column has an input less than KEPT [2][W]; peaks: the largest mass of a set [2][sets], given: the
// largest value of a column that the first level starts from [W], both `ordered`
struct FreeArgs {
    const FreeT* levels; float* x; float* y; int* tops; int* lost; int* peaks; int* given;
    int count, a, b, g, I, O, J, K, W, sets, most, keeps, G, fours;      // I, O: the inputs and outputs of a tile; J: the latents of a MOVE; K: the most latents; W: a multiple of eight; most: the most steps of a level; keeps: whether a CTA has room for the masses all the time; fours: of a tile's inputs that its threads multiply between two waits, even
    // GATED: by level its gates; whether a parameter times one was no normal number [levels]; how far on the next sample's are, and what its CTAs (G) tell one another; the first sample
    const FreeGates* gates; int* tiny; FreeApart apart; long long block_apart; int first, pad;
};
constexpr int FREE_PARTS = 16;           // the most of `a`
constexpr int SHARED_PARTS = 16;         // the most threads that share the inputs of a tile
// A CTA's shared memory, floats: its tile, the bounds of the columns of a level and of the one before, their order, the masses if there is room; then what MOVE reads, or SUM's inputs, some at a time, and
// then its threads' parts of the products
struct FreeRoom {
    int bounds, order, masses, first, steps, peaks, values, tops, rows, inputs, all;
    __host__ __device__ FreeRoom(int I, int O, int J, int W, int sets, int most, int keeps, int fours) {
        const int w4 = (W + 4) & ~3, s4 = (sets + 3) & ~3;
        bounds = I * O; order = bounds + 2 * w4; masses = order + 2 * w4; first = masses + sets * J; steps = first + w4; peaks = steps + ((most + 3) & ~3); values = peaks + s4; tops = values + W * J;
        rows = keeps ? first : masses; inputs = rows + w4; const int move = tops + w4, parts = inputs + 4 * 4 * (NT + 1), sum = inputs + 2 * fours * 36 * (NT / (O >> 3)); all = move > sum ? move : sum; all = all > parts ? all : parts;
    }
};
__device__ __forceinline__ void copy4(float* to, const float* from) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((unsigned)__cvta_generic_to_shared(to)), "l"(from)); }
// log2 of output o of a level's sum for its column q, in logs, all of it read anew (GATED: under the gates of sample b)
__device__ __noinline__ float exact_level(const FreeT* level, const FreeGates* gates, long b, FreeApart apart, int q, int o) {
    FreeT v = *level; FreeGates g{};
    if constexpr (GATED) { v.from += b * apart.values; v.masses += b * apart.masses; g = gates_of(gates, b, apart); }
    const int e0 = v.first[q] - v.base, e1 = v.first[q + 1] - v.base; Acc all; all.clear();
    for (int k = 0; k < v.inputs; k += 4) {
        Acc4 s; s.clear();
        for (int e = e0; e < e1; e += 4) {
            float4 p[4]; int x[4];
#pragma unroll
            for (int n = 0; n < 4; n++) x[n] = e + n < e1 ? v.edges[e + n] : -1;
#pragma unroll
            for (int n = 0; n < 4; n++) p[n] = e + n < e1 ? add4(load4(v.from + (long)((unsigned)x[n] >> 16) * v.from_row + k), load4(v.masses + (long)(x[n] & 0xffff) * v.inputs + k)) : all4(NEG);
            s.add(p);
        }
        const float4 y = s.log(); const float* const c = v.matrix + (long)k * v.outputs + o; const float z[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float w = z[j] + logp(c[(long)j * v.outputs]);
            if (GATED && g.open) w += g.down ? g.open[(long)((k + j) >> g.lgn) * g.grid + (o >> g.lgc)] - g.norm[k + j] : g.open[(long)(o >> g.lgn) * g.grid + ((k + j) >> g.lgc)] - g.norm[o];
            all.add(w);
        }
    }
    return all.log();
}

struct Free {
    const FreeArgs& A; const int tid, me, jq, lj, w4, k0, pg, pb, pa, across; const bool moves, sums; const long b;                      // jq: fours of a MOVE's latents, 2^lj; k0: the first of them; pa, pb, pg: a SUM's parts; across: the MOVEs; b: the sample
    float* const sT; float* const sH; int* const sO; float* const sS; int* const sF; int* const sE; float* const sQ; float* const sB; float* const sN; int* const sM; float* const sX;
    __device__ __forceinline__ Free(const FreeArgs& A, float* raw, const FreeRoom& at, int tid, int me, long b)
        : A(A), tid(tid), me(me), jq(A.J >> 2), lj(lg2(A.J >> 2)), w4((A.W + 4) & ~3), k0(A.J * me), pg(me / (A.a * A.b)), pb(me % A.b), pa(me / A.b % A.a), across((A.K + A.J - 1) / A.J), moves(A.J * me < A.K), sums(me < A.a * A.b * A.g), b(b),
          sT(raw), sH(raw + at.bounds), sO(reinterpret_cast<int*>(raw + at.order)), sS(raw + at.masses), sF(reinterpret_cast<int*>(raw + at.first)), sE(reinterpret_cast<int*>(raw + at.steps)), sQ(raw + at.peaks),
          sB(raw + at.values), sN(raw + at.tops), sM(reinterpret_cast<int*>(raw + at.rows)), sX(raw + at.inputs) {}
    __device__ __forceinline__ FreeT level(int i) const {
        FreeT v; const int4* const p = reinterpret_cast<const int4*>(A.levels + i); int4* const to = reinterpret_cast<int4*>(&v);
#pragma unroll
        for (int k = 0; k < 6; k++) to[k] = __ldg(p + k);
        if constexpr (GATED) { v.from += b * A.apart.values; v.to += b * A.apart.values; v.masses += b * A.apart.masses; }
        return v;
    }
    __device__ __forceinline__ void clear(int* at, int n, int to) const { for (long e = (long)me * NT + tid; e < n; e += (long)A.G * NT) at[e] = to; }
    __device__ __forceinline__ int* peaks_of(const FreeT& v) const { return A.peaks + (v.flags >> 2) * A.sets; }
    // its tile of level i's parameters, of eight outputs the first four before the others': what the lanes of a warp read at once lies side by side
    __device__ __forceinline__ void tile(const FreeT& v, int i) const {
        const int oq = A.O >> 2, n = A.I * oq, i0 = pa * A.I, o0 = pb * A.O; int tiny = 0; FreeGates g{};
        if constexpr (GATED) g = gates_of(A.gates + i, b, A.apart);
        if (sums) for (int u = tid; u < n; u += 4 * NT) {
            float4 x[4], y[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int at = u + j * NT, k = at / oq, o = o0 + 4 * (at - k * oq); const bool on = at < n && i0 + k < v.inputs && o < v.outputs; x[j] = on ? ask4(v.matrix + (long)(i0 + k) * v.outputs + o) : all4(0.f);
                if (GATED && g.open) y[j] = on ? gates4(g, i0 + k, o) : all4(0.f);
            }
            if (GATED && g.open) {
#pragma unroll
                for (int j = 0; j < 4; j++) x[j] = weighed4(x[j], y[j], tiny); }
#pragma unroll
            for (int j = 0; j < 4; j++) { const int at = u + j * NT, k = at / oq, q = at - k * oq; if (at < n) store4(sT + 4 * (k * oq + (q & 1) * (oq >> 1) + (q >> 1)), x[j]); }
        }
        if (GATED && tiny) A.tiny[i] = 1;
    }
    // the automaton's steps of level i, and the masses under its latents (of others than before, or where there is no room to keep them), all asked for at once; of others than before the largest, for all
    __device__ __forceinline__ void tables(const FreeT& v, int i) const {
        if (!moves) return;
        const int units = v.flags & 2 || !A.keeps ? A.sets << lj : 0, most = max(max(v.here + 1, v.steps), units); int* const order = sO + (i & 1) * w4;
        for (int u = tid; u < most; u += 4 * NT) {
            int f[4], o[4], e[4]; float4 x[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int at = u + j * NT, k = k0 + 4 * (at & (jq - 1));
                f[j] = at <= v.here ? __ldg(v.first + at) - v.base : 0; o[j] = at < v.here ? __ldg(v.order + at) : 0; e[j] = at < v.steps ? __ldg(v.edges + at) : 0;
                x[j] = at < units && k < v.inputs ? ask4(v.masses + (long)(at >> lj) * v.inputs + k) : all4(NEG);
            }
#pragma unroll
            for (int j = 0; j < 4; j++) { const int at = u + j * NT; if (at <= v.here) sF[at] = f[j]; if (at < v.here) order[at] = o[j]; if (at < v.steps) sE[at] = e[j]; if (at < units) store4(sS + 4 * at, x[j]); }
        }
        __syncthreads();
        if (v.flags & 2) for (int k = tid; k < A.sets; k += NT) {
            float m = LOW;
            for (int j = 0; j < jq; j++) m = fmaxf(m, max4(load4(sS + 4 * ((k << lj) + j))));
            atomicMax(peaks_of(v) + k, ordered(m));
        }
    }
    // What the i-th level v starts from, at its latents: values that are there (i = 0), or level u's, which its products' parts add up to, and where they go. And the bounds of all these columns, and of the
    // sets (v's: none after the last level)
    __device__ __forceinline__ void take(const FreeT& u, const FreeT& v, int i) const {
        if (!moves) return;
        const int rows = i ? u.here : u.there, width = i ? u.outputs : u.inputs, was = (i + 1) & 1, units = k0 < width ? rows << lj : 0; const int* const order = sO + was * w4; const float* const bound = sH + was * w4;
        const int parts = i ? min(A.a, (u.inputs + A.I - 1) / A.I) : 1;                                                                       // (a sum of fewer inputs than another has fewer)
        const int tiny = GATED && i ? A.tiny[i - 1] : 0; int t[2][FREE_PARTS], less[2], peak[2]; const int* const tops = A.tops + was * A.a * A.W;                                             // (asked for with the first of the values; less: whether a column has lost terms)
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int c = tid + j * NT; peak[j] = i < A.count && c < A.sets ? peaks_of(v)[c] : 0; less[j] = i && c < rows ? A.lost[was * A.W + c] : 0;
#pragma unroll
            for (int p = 0; p < FREE_PARTS; p++) t[j][p] = c < rows ? i ? p < A.a ? tops[p * A.W + c] : 0 : p ? 0 : A.given[c] : 0;
        }
        for (int x = tid; x < units; x += NT) {
            const int c = x >> lj, k = k0 + 4 * (x & (jq - 1)), q = i ? order[c] : c, lost = i ? A.lost[was * A.W + c] | tiny : 0; float4 z[FREE_PARTS];
#pragma unroll
            for (int p = 0; p < FREE_PARTS; p++) z[p] = p >= parts || k >= width ? all4(0.f) : load4(i ? A.y + (((long)p * across + me) * A.W + c) * A.J + (k - k0) : u.from + (long)q * u.from_row + k);
            if (i) {
#pragma unroll
                for (int n = FREE_PARTS >> 1; n; n >>= 1) {
#pragma unroll
                    for (int p = 0; p < n; p++) z[p] = add4(z[p], z[p + n]);
                }
                float r[4] = {z[0].x, z[0].y, z[0].z, z[0].w}; unsigned small = 0;
#pragma unroll
                for (int n = 0; n < 4; n++) { if (r[n] < SURE2 && lost) small |= 1u << n; r[n] = r[n] == 0.f ? NEG : lg(r[n]) - UP1 + bound[c]; }
                for (; __builtin_expect(small != 0 && k < width, 0); small &= small - 1) {                                                  // (too small to be sure of beside inputs that lost digits)
                    const int n = __ffs(small) - 1; const float e = exact_level(A.levels + i - 1, A.gates + (GATED ? i - 1 : 0), b, A.apart, q, k + n);
#pragma unroll
                    for (int h = 0; h < 4; h++) if (h == n) r[h] = e;
                }
                z[0] = make_float4(r[0], r[1], r[2], r[3]);
                if (k < width) store4(u.to + (long)q * u.to_row + k, z[0]);
            }
            store4(sB + 4 * ((q << lj) + (x & (jq - 1))), z[0]);
        }
        // (the most that a column's values can be, for the next inputs' bounds: what the parts of its sums are, and, where terms were lost, what these can have been, 2^14 of them, each under 2^100 2^-126)
        auto top = [&](const int (&t)[FREE_PARTS], int less, int c) {
            if (!i) return fmaxf(LOW, unordered(t[0]));
            float y = less | tiny ? 0x1p-11f : 0.f;
#pragma unroll
            for (int p = 0; p < FREE_PARTS; p++) y += __int_as_float(t[p]);
            return y > 0.f ? lg(y) - UP1 + bound[c] : LOW;
        };
#pragma unroll
        for (int j = 0; j < 2; j++) { const int c = tid + j * NT; if (c < rows) sN[i ? order[c] : c] = top(t[j], less[j], c); if (i < A.count && c < A.sets) sQ[c] = unordered(peak[j]); }
        for (int c = tid + 2 * NT; c < rows; c += NT) {
            int t1[FREE_PARTS]; const int less1 = i ? A.lost[was * A.W + c] : 0;
#pragma unroll
            for (int p = 0; p < FREE_PARTS; p++) t1[p] = i ? p < A.a ? tops[p * A.W + c] : 0 : p ? 0 : A.given[c];
            sN[i ? order[c] : c] = top(t1, less1, c);
        }
        if (i < A.count) for (int c = tid + 2 * NT; c < A.sets; c += NT) sQ[c] = unordered(peaks_of(v)[c]);
    }
    // The inputs of level i's sum, at its latents: columns of about as many steps side by side
    __device__ __forceinline__ void move(const FreeT& v, int i) const {
        const int now = i & 1; float* const bound = sH + now * w4; const int* const order = sO + now * w4;
        if (moves) {
            __syncthreads();
            for (int c = tid; c < v.here; c += NT) {
                const int q = order[c], e1 = sF[q + 1]; float m = LOW;
                for (int e = sF[q]; e < e1; e += 4) {
                    int z[4]; float y[4];
#pragma unroll
                    for (int n = 0; n < 4; n++) z[n] = sE[e + n < e1 ? e + n : e];
#pragma unroll
                    for (int n = 0; n < 4; n++) y[n] = sN[(unsigned)z[n] >> 16] + sQ[z[n] & 0xffff];
                    m = fmaxf(fmaxf(m, fmaxf(y[0], y[1])), fmaxf(y[2], y[3]));
                }
                bound[c] = m;
            }
            __syncthreads();
            for (int x = tid; k0 < v.inputs && x < v.here << lj; x += NT) {
                const int c = x >> lj, q = order[c], j = x & (jq - 1), e1 = sF[q + 1]; const float up = UP1 - bound[c]; float4 y = all4(0.f), best = all4(NEG);
                for (int e = sF[q]; e < e1; e += 4) {
                    int z[4]; float4 b[4], s[4];
#pragma unroll
                    for (int n = 0; n < 4; n++) z[n] = e + n < e1 ? sE[e + n] : 0;
#pragma unroll
                    for (int n = 0; n < 4; n++) { b[n] = e + n < e1 ? load4(sB + 4 * ((((unsigned)z[n] >> 16) << lj) + j)) : all4(NEG); s[n] = load4(sS + 4 * (((z[n] & 0xffff) << lj) + j)); }
#pragma unroll
                    for (int n = 0; n < 4; n++) {
                        const float4 p = add4(b[n], s[n]);
                        best = make_float4(fmaxf(best.x, p.x), fmaxf(best.y, p.y), fmaxf(best.z, p.z), fmaxf(best.w, p.w));
                        y.x += ex2(p.x + up); y.y += ex2(p.y + up); y.z += ex2(p.z + up); y.w += ex2(p.w + up);
                    }
                }
                store4(A.x + ((long)me * A.W + c) * A.J + 4 * j, y);
                if (__builtin_expect(less(best, y), 0)) A.lost[now * A.W + c] = 1;
            }
        }
        clear(A.tops + now * A.a * A.W, A.a * A.W, 0);
    }
    // Its tile's part of the products of level i, for its part of the columns: eight of them and eight outputs a thread, over some of the inputs. These come some at a time for every part of them, the next
    // ones while the last are multiplied
    __device__ __forceinline__ void sum(const FreeT& v, int i) const {
        const int each = ((v.here + A.g - 1) / A.g + 7) & ~7, r0 = pg * each, rows = min(each, v.here - r0), i0 = pa * A.I, o0 = pb * A.O, oe = A.O >> 3, most = NT / oe * 8, lJ = lj + 2;
        if (sums && rows > 0 && i0 < v.inputs && o0 < v.outputs) for (int s0 = 0; s0 < rows; s0 += most) {
            const int here = min(most, rows - s0), re = (here + 7) >> 3, cells = re * oe, eights = (min(A.I, v.inputs - i0) + 7) >> 3, parts = min(min(SHARED_PARTS, eights), NT / cells), share = (eights + parts - 1) / parts * 2, turns = (share + A.fours - 1) / A.fours;
            const int p = tid / cells, c = tid - p * cells, rc = c / oe, oc = c - rc * oe, units = 8 * A.fours * re, size = parts * A.fours * re * 36; const bool on = p < parts;
            float acc[8][8];
#pragma unroll
            for (int r = 0; r < 8; r++) {
#pragma unroll
                for (int o = 0; o < 8; o++) acc[r][o] = 0.f;
            }
            // the b-th fours of every part, [parts][these][re][nine columns' fours]: side by side in other banks
            auto ask = [&](int b) {
                float* const to = sX + (b & 1) * size;
                if (b < turns) for (int u = tid; u < parts * units; u += NT) {
                    const int part = u / units, z = u - part * units, y = z / (16 * re), x = z - y * 16 * re, h = 2 * y + (jq > 1 ? x & 1 : x >= 8 * re), r = jq > 1 ? x >> 1 : x - (h & 1) * 8 * re, f = b * A.fours + h, k = i0 + 4 * (part * share + f);
                    if (f < share && k < min(i0 + A.I, v.inputs)) copy4(to + ((A.fours * part + h) * re + (r >> 3)) * 36 + 4 * (r & 7), A.x + ((long)(k >> lJ) * A.W + r0 + s0 + r) * A.J + (k & (A.J - 1)));
                }
            };
            ask(0);
            for (int b = 0; b < turns; b++) {
                asm volatile("cp.async.wait_all;");
                __syncthreads();
                ask(b + 1);                                              // (where the ones before the last were, which nobody reads any more)
                if (on) for (int h = 0; h < A.fours; h++) {
                    const int f = b * A.fours + h, k0 = 4 * (p * share + f);
                    if (f >= share || k0 >= A.I || i0 + k0 >= v.inputs) break;
                    const float* const from = sX + (b & 1) * size + ((A.fours * p + h) * re + rc) * 36; const float* const with = sT + k0 * A.O + 4 * oc; float4 x[8], t[4][2];
#pragma unroll
                    for (int r = 0; r < 8; r++) x[r] = load4(from + 4 * r);
#pragma unroll
                    for (int k = 0; k < 4; k++) { t[k][0] = load4(with + k * A.O); t[k][1] = load4(with + k * A.O + 4 * oe); }
#pragma unroll
                    for (int k = 0; k < 4; k++) {
#pragma unroll
                        for (int r = 0; r < 8; r++) {
                            const float z = k == 0 ? x[r].x : k == 1 ? x[r].y : k == 2 ? x[r].z : x[r].w;
#pragma unroll
                            for (int o = 0; o < 2; o++) { acc[r][4 * o] = fmaf(t[k][o].x, z, acc[r][4 * o]); acc[r][4 * o + 1] = fmaf(t[k][o].y, z, acc[r][4 * o + 1]); acc[r][4 * o + 2] = fmaf(t[k][o].z, z, acc[r][4 * o + 2]); acc[r][4 * o + 3] = fmaf(t[k][o].w, z, acc[r][4 * o + 3]); }
                        }
                    }
                }
            }
            __syncthreads();
            for (int r = tid; r < 8 * re; r += NT) sM[r] = 0;
            // the threads' parts together, two columns' at a time [four fours][threads + 1], by all of them, in the order they lie in
#pragma unroll
            for (int h = 0; h < 8; h += 2) {
#pragma unroll
                for (int n = 0; n < 4; n++) { const float* const z = acc[h + (n >> 1)] + 4 * (n & 1); if (on) store4(sX + (n * (NT + 1) + tid) * 4, make_float4(z[0], z[1], z[2], z[3])); }
                __syncthreads();
                for (int u = tid; u < 4 * cells; u += NT) {              // (a unit: eight outputs, eight columns, which two of these, and which four of those)
                    const int o1 = u / (4 * re), z = u - o1 * 4 * re, r1 = z >> 2, n = z & 3, row = 8 * r1 + h + (n >> 1), o = o0 + 8 * o1 + 4 * (n & 1); const float* const from = sX + (n * (NT + 1) + r1 * oe + o1) * 4; float4 y = all4(0.f);
                    for (int q = 0; q < parts; q += 4) {
#pragma unroll
                        for (int j = 0; j < 4; j++) if (q + j < parts) y = add4(y, load4(from + 4 * (q + j) * cells));
                    }
                    if (r0 + s0 + row >= v.here || o >= v.outputs) continue;
                    store4(A.y + (((long)pa * across + (o >> lJ)) * A.W + r0 + s0 + row) * A.J + (o & (A.J - 1)), y);
                    atomicMax(sM + row, __float_as_int(max4(y)));
                }
                __syncthreads();
            }
            for (int r = tid; r < here; r += NT) atomicMax(A.tops + ((i & 1) * A.a + pa) * A.W + r0 + s0 + r, sM[r]);
            __syncthreads();
        }
        clear(A.lost + ((i + 1) & 1) * A.W, A.W, 0);
    }
};

// what the CTAs of the b-th sample tell one another
__device__ __forceinline__ FreeArgs of_sample(FreeArgs A, int b) { const long long d = b * A.block_apart; A.x += d; A.y += d; A.tops += d; A.lost += d; A.peaks += d; A.given += d; A.tiny += d; return A; }
__global__ void __launch_bounds__(NT) pf_free_kernel(const FreeArgs all) {
    extern __shared__ __align__(16) float raw[];
    auto grid = cooperative_groups::this_grid();
#if PJ_GATED
    const int one = blockIdx.x / all.G; const FreeArgs A = of_sample(all, one);
#else
    const int one = 0; const FreeArgs& A = all;
#endif
    const Free s(A, raw, FreeRoom(A.I, A.O, A.J, A.W, A.sets, A.most, A.keeps, A.fours), threadIdx.x, blockIdx.x - one * A.G, A.first + one);
    s.clear(A.lost, 2 * A.W, 0); s.clear(A.peaks, 2 * A.sets, ordered(LOW)); s.clear(A.given, A.W, ordered(LOW));
    if constexpr (GATED) s.clear(A.tiny, A.count, 0);
    grid.sync();
    FreeT v = s.level(0), u = v;
    s.tile(v, 0); s.tables(v, 0);
    if (s.moves) for (int x = s.tid; x < v.there << s.lj; x += NT) { const int k = s.k0 + 4 * (x & (s.jq - 1)); if (k < v.inputs) atomicMax(A.given + (x >> s.lj), ordered(max4(load4(v.from + (long)(x >> s.lj) * v.from_row + k)))); }
    grid.sync();
    for (int i = 0;; i++) {
        s.take(u, v, i);
        if (i == A.count) return;
        s.move(v, i);
        u = v;
        if (i + 1 < A.count) { v = s.level(i + 1); if (v.flags & 2) s.clear(s.peaks_of(v), A.sets, ordered(LOW)); }                       // (which nobody reads any more)
        grid.sync();
        s.sum(u, i);
        if (i + 1 < A.count) { if (v.flags & 1) s.tile(v, i + 1); s.tables(v, i + 1); }
        grid.sync();
    }
}

constexpr double READ = 0.5;             // clocks that a number of a tile takes to be read and weighed, by all threads
// How levels are cut: the parts of a tile's sides and of the columns, as `FreeArgs`; G 0: a CTA has no room for them; time: what they take, clocks
struct FreeCut { int a = 0, b = 0, g = 0, I = 0, O = 0, J = 0, keeps = 0, fours = 0, G = 0, smem = 0; double time = 1e300; };
// ... by the CTAs of so many SMs; weighed: every level's tiles are read anew
inline FreeCut cut_free(const std::vector<FreeT>& levels, int W, int sets, int most, int sms, bool weighed) {
    const void* const kernel = reinterpret_cast<const void*>(pf_free_kernel); int N = 4, M = 4, J = 4; FreeCut best;
    for (const FreeT& v : levels) { N = std::max(N, v.inputs); M = std::max(M, v.outputs); }
    const int K = std::max(N, M);
    while (sms && (K + J - 1) / J > sms) J *= 2;
    const int step = std::max(J, 8); const size_t each = (levels.size() + 15) / 16;                                                            // (sixteen of the levels tell enough)
    for (int a : {1, 2, 3, 4, 5, 6, 8, 10, 12, FREE_PARTS}) for (int g : {1, 2, 3, 4, 6, 8, 11, 16, 23}) {
        if (g * a > sms) break;
        const int b0 = sms / (a * g), O = ((M + b0 - 1) / b0 + step - 1) / step * step, b = (M + O - 1) / O, I = ((N + a - 1) / a + 7) & ~7;
        if (O > 8 * NT) continue;
        for (auto [keeps, fours] : {std::pair{1, 4}, {0, 4}, {1, 2}, {0, 2}}) {
            const int smem = whole_kb(4 * FreeRoom(I, O, J, W, sets, most, keeps, fours).all);
            if (!room_for(kernel, smem).first) continue;
            // What the levels take, clocks: every one, and what reads its values, by part; a pass of its columns, whose inputs come in turns, by threads that share them. FITTED to 900 cuts of 63 levels
            // (256, 512 and 1,024 latents, automata of 112, 405 and 745 columns; RTX PRO 6000): what it takes for the best is within 6% of that
            double time = 0;
            for (size_t l = 0; l < levels.size(); l += each) {
                const FreeT& v = levels[l]; const int rows = ((v.here + g - 1) / g + 7) >> 3, oe = O >> 3, once = NT / oe;
                time += 12900 + (keeps ? 0 : 350) + 960. * a * v.there * (J >> 2) / NT + (weighed ? READ * I * O : 0.);
                for (int r = 0; r < rows; r += once) {
                    const int re = std::min(once, rows - r), cells = re * oe, parts = std::min({SHARED_PARTS, I / 8, NT / cells}), share = (I / 8 + parts - 1) / parts * 2;
                    time += 244 * parts + 459 * ((share + fours - 1) / fours) + 1222. * share * cells * parts / NT + 4.75 * re * I;
                }
            }
            if (time < best.time) best = {a, b, g, I, O, J, keeps, fours, std::max(a * b * g, (K + J - 1) / J), smem, time};
            break;
        }
    }
    return best;
}
// `FreeT::order` of n variables, whose columns' first steps are `first` [n][W + 1]
template <class T> std::vector<int> most_steps_first(const T* first, int n, int W) {
    std::vector<int> all((int64_t)n * W), begin;
    for (int t = 0; t < n; t++) {
        const T* const a = first + (int64_t)t * (W + 1); int* const to = all.data() + (int64_t)t * W; int most = 0;
        if (t && std::equal(a, a + W + 1, a - (W + 1))) { std::copy(to - W, to, to); continue; }
        for (int q = 0; q < W; q++) most = std::max(most, (int)(a[q + 1] - a[q]));
        begin.assign(most + 2, 0);
        for (int q = 0; q < W; q++) begin[most - (a[q + 1] - a[q]) + 1]++;
        for (size_t k = 1; k < begin.size(); k++) begin[k] += begin[k - 1];
        for (int q = 0; q < W; q++) to[begin[most - (a[q + 1] - a[q])]++] = q;
    }
    return all;
}
// Levels one after another, each from the one before, and how they are cut; GATED: of some samples, so many of them at once
struct FreeRun {
    std::vector<FreeT> levels; std::vector<FreeGates> gates; FreeCut cut; int sets = 0, W = 8, K = 4, most = 1; int64_t samples = 1, at_once = 1; double work = 0, time = 0;      // (time: what they take, roughly, thousand cycles)
    // whether a CTA has room for their tiles. What they start from, where they go and the tables may be told later
    bool plan(std::vector<FreeT> all, int sets1, std::vector<FreeGates> gates1 = {}, int64_t samples1 = 1) {
        levels = std::move(all); sets = sets1; gates = std::move(gates1); samples = samples1;
        for (const FreeT& v : levels) { W = std::max(W, (std::max(v.there, v.here) + 7) & ~7); K = std::max({K, v.inputs, v.outputs}); most = std::max(most, v.steps); work += (double)samples * v.here * v.inputs * v.outputs; }
        const int sms = room_for(reinterpret_cast<const void*>(pf_free_kernel), 1024).second; double least = 1e300;
        for (int64_t s = std::min<int64_t>(samples, sms); s; s /= 2) {                                                                              // (the CTAs shared by so many samples at once)
            const FreeCut one = cut_free(levels, W, sets, most, sms / (int)s, !gates.empty()); const double takes = one.time * ((samples + s - 1) / s);
            if (one.G && takes < least) { least = takes; cut = one; at_once = s; }
        }
        time = least / 1000 * ((levels.size() + 15) / 16) + (gates.empty() ? 0. : 3.75) * levels.size();                                        // (under gates a level takes so much more)
        return cut.G > 0;
    }
    enum { LEVELS, GATES, X, Y, TOPS, LOST, PEAKS, GIVEN, TINY, PARTS_OF };
    // the floats of what is told, and of what the CTAs of a sample tell one another, where each of these begins, as in `FreeArgs`
    int64_t size(int64_t (&at)[PARTS_OF], int64_t& apart) const {
        const int64_t across = (K + cut.J - 1) / cut.J, L = levels.size(), each[PARTS_OF] = {(int64_t)sizeof(FreeT) / 4 * L, (int64_t)sizeof(FreeGates) / 4 * (int64_t)gates.size(), across * W * cut.J, cut.a * across * W * cut.J, 2ll * cut.a * W, 2ll * W,
                                                                                        2ll * sets, W, GATED ? L : 0};
        int64_t used = 0;
        for (int i = 0; i < PARTS_OF; i++) { at[i] = used; used += (each[i] + 63) & ~63ll; }
        apart = used - at[X];
        return at[X] + at_once * apart;
    }
    int64_t size() const { int64_t at[PARTS_OF], apart; return size(at, apart); }
    void launch(at::TensorOptions f32, FreeApart far = {}) {
        for (size_t i = 0; i < levels.size(); i++) {
            FreeT& v = levels[i]; const FreeT* const u = i ? &levels[i - 1] : nullptr;
            const bool other = !u || u->matrix != v.matrix || u->inputs != v.inputs || u->outputs != v.outputs || !gates.empty() && gates[i - 1].open != gates[i].open, fresh = !u || u->masses != v.masses || u->inputs != v.inputs;
            v.flags = other | fresh << 1 | (u ? u->flags >> 2 ^ (int)fresh : 0) << 2;
        }
        const auto stream = at::cuda::getCurrentCUDAStream(); int64_t at[PARTS_OF], apart; const torch::Tensor block = torch::empty({size(at, apart)}, f32); float* const o = block.data_ptr<float>(); auto ints = [&](int i) { return reinterpret_cast<int*>(o + at[i]); };
        TORCH_CHECK(cudaMemcpyAsync(o + at[LEVELS], levels.data(), sizeof(FreeT) * levels.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "a chain's levels with nothing observed");
        if (!gates.empty()) TORCH_CHECK(cudaMemcpyAsync(o + at[GATES], gates.data(), sizeof(FreeGates) * gates.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "... their gates");
        FreeArgs A{reinterpret_cast<const FreeT*>(o + at[LEVELS]), o + at[X], o + at[Y], ints(TOPS), ints(LOST), ints(PEAKS), ints(GIVEN), (int)levels.size(), cut.a, cut.b, cut.g, cut.I, cut.O, cut.J, K, W, sets, most, cut.keeps, cut.G, cut.fours,
                   reinterpret_cast<const FreeGates*>(o + at[GATES]), ints(TINY), far, apart, 0, 0};
        for (; A.first < samples; A.first += (int)at_once) {
            void* args[] = {&A};
            const cudaError_t e = cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(pf_free_kernel), dim3(cut.G * std::min(at_once, samples - A.first)), dim3(NT), args, cut.smem, stream);
            TORCH_CHECK(e == cudaSuccess, "levels with nothing observed: ", cudaGetErrorString(e));
        }
    }
    std::array<int, 6> launched() const { return {-cut.a, cut.b, cut.g, (int)levels.size(), cut.G, cut.O}; }
};

// Steps under a sample's gates (GATED): a CTA has the parameters of its outputs in shared memory, times these, less the nodes' norms: a step is no other than without gates, but for what of them is no normal number then
template <class Own> struct WeighedSteps : Steps<Own> {
    using Base = Steps<Own>; using Base::tid; using Base::outs; using Base::out0; using Base::n_inputs; using Base::n_outputs; using Base::cols; using Base::matrix; using Base::sT; using Base::sZ; using Base::input;
    FreeGates g; int tiny; const float* theta;                           // those of its sum and its sample (open none: it has none); bits, by row: whether a parameter was lost; the sum's own parameters
    __device__ __forceinline__ WeighedSteps(const StepArgs& T, char*& p, int tid) : Base(T, p, tid) { tiny = 0; }
    // the sum's parameters, by gates of sample b (`gates`: of the first; none: by none)
    __device__ __forceinline__ void parameters(const FreeGates* gates, long b, const FreeApart& apart) {
        tiny = 0; g.open = nullptr; theta = matrix;
        if constexpr (GATED) if (gates) g = gates_of(gates, b, apart);
        if (!GATED || !g.open) { this->copy_parameters(); return; }
        const int each = NT / outs, o1 = 4 * (tid % outs), o = out0 + o1, k0 = tid / outs;
        for (int k = k0; k0 < each && k < n_inputs; k += 4 * each) {
            float4 x[4], y[4];
#pragma unroll
            for (int i = 0; i < 4; i++) { const int at = k + i * each; const bool on = at < n_inputs; x[i] = on ? ask4(matrix + (long)at * n_outputs + o) : all4(0.f); y[i] = on ? gates4(g, at, o) : all4(0.f); }
#pragma unroll
            for (int i = 0; i < 4; i++) { const int at = k + i * each; if (at < n_inputs) store4(sT + at * cols + o1, weighed4(x[i], y[i], tiny)); }
        }
    }
    template <bool FINE> __device__ __forceinline__ void products(int parts) const { if (Own::AHEAD && !this->T.kept) this->template sums<false>(parts); else this->template sums<true>(parts); }
    __device__ __forceinline__ float4 besides(int, int) const { return all4(0.f); }
    // four inputs from 4 q on in logs, less their norms if they are the nodes; then an output from all of these
    __device__ __forceinline__ float4 less_norms(float4 x, int q) const { if (!GATED || !g.open || !g.down) return x; const float4 z = ask4(g.norm + 4 * q); return make_float4(x.x - z.x, x.y - z.y, x.z - z.z, x.w - z.w); }
    __device__ __forceinline__ float exact(int r, int o1) const {
        const int o = out0 + o1; const float* const c = theta + o;
        if (!g.open) return exact_sum(input(r, 0), 4, c, n_outputs, n_inputs);
        if (g.down) return exact_sum(input(r, 0), 4, c, n_outputs, n_inputs, g.open + (o >> g.lgc), g.grid, g.lgn);
        return exact_sum(input(r, 0), 4, c, n_outputs, n_inputs, g.open + (long)(o >> g.lgn) * g.grid, 1, g.lgc) - __ldg(g.norm + o);
    }
};

#if !PJ_WIDE || PJ_GATED
// LEVELS WITH NOTHING OBSERVED, by the steps of `steps.cuh`, each some columns of a level and some outputs of its sum, of a sample: GATED, those of several at once, each under gates, and with values, of its own
// by level: how its values follow, its gates; the steps before it [levels + 1]
struct FreeStepArgs : StepArgs { const FreeT* ways; const FreeGates* gates; const int* first; FreeApart apart; };

struct FreeStep : WeighedSteps<FreeStep> {
    static constexpr bool WEIGHED = false, SCALED = GATED, AHEAD = false;
    const FreeStepArgs& A; int* sC; FreeT v; float* to;                  // the rows' edges; its level; where the level's values go
    static int own(int rows, int inputs, int outputs, int edges) { return Steps::bytes(rows, inputs, outputs, edges, true) + 4 * rows + 16; }
    __device__ __forceinline__ FreeStep(const FreeStepArgs& A, char* p, int tid) : WeighedSteps(A, p, tid), A(A), sC(reinterpret_cast<int*>(p)) { sV = reinterpret_cast<float*>(p + ((4 * A.rows + 15) & ~15)); level = 0; }

    __device__ __forceinline__ int2 edges_of(int r, int) const { return make_int2(0, sC[r]); }
    __device__ __forceinline__ float4 inputs(int r, int q, int part, float& m, int& some) const { return gather(r, q, part, m, some); }
    __device__ __forceinline__ float4 logs_of(int r, int q) const { return less_norms(in_logs(r, q), q); }
    __device__ __forceinline__ float* row_at(int r) const { return to + (long)sQ[r].y * v.to_row; }

    // What step k says, and all that it takes before the values: while the steps before are being made. How many steps the level before has
    __device__ __forceinline__ int fetch(int k) {
        while (k >= __ldg(A.first + level + 1)) level++;
        { const int4* const p = reinterpret_cast<const int4*>(A.ways + level); int4* const w = reinterpret_cast<int4*>(&v);
#pragma unroll
        for (int i = 0; i < 6; i++) w[i] = __ldg(p + i); }
        const int tiles = (v.here + A.rows - 1) >> lt, each = tiles * ((v.outputs + A.outputs - 1) / A.outputs), at = k - __ldg(A.first + level); const long b = at / each;
        const int piece = at - (int)b * each, column = piece / tiles, row0 = (piece - column * tiles) << lt;
        rows = min(A.rows, v.here - row0); shape(v.inputs, v.outputs, column * A.outputs, v.matrix);
        from_a = reinterpret_cast<const float4*>(v.from + b * A.apart.values); from_z = reinterpret_cast<const float4*>(v.masses + b * A.apart.masses); to = v.to + b * A.apart.values;
        if (tid < A.rows) {
            const int q = tid < rows ? row0 + tid : 0, e = __ldg(v.first + q);
            sQ[tid] = make_int2(e - v.base, row0 + tid); sC[tid] = tid < rows ? __ldg(v.first + q + 1) - e : 0; sM[tid] = ordered(LOW);
        }
        parameters(A.gates + (GATED ? level : 0), b, A.apart);
        __syncthreads();
        int most = 0;
#pragma unroll 4
        for (int r = 0; r < A.rows; r++) most = max(most, sC[r]);
        for (int j = tid; j < most << lt; j += NT) {
            const int r = j & (A.rows - 1), x = j >> lt;
            if (x >= sC[r]) continue;
            const int e = __ldg(v.edges + sQ[r].x + x);
            sE[r * A.edges + x] = make_int2((int)((long)((unsigned)e >> 16) * v.from_row >> 2), (int)((long)(e & 0xffff) * v.inputs >> 2));
        }
        share(most);
        __syncthreads();
        return level ? __ldg(A.first + level) - __ldg(A.first + level - 1) : 0;
    }
};

__global__ void __launch_bounds__(NT, 2) pf_free_steps_kernel(const FreeStepArgs A) {                          // CTA: steps in turn
    extern __shared__ __align__(16) float raw[];
    FreeStep s(A, reinterpret_cast<char*>(raw), threadIdx.x);
    for (int k = blockIdx.x; k < A.count; k += A.G) { const int before = s.fetch(k); s.wait(s.level, before); s.run(); s.tell_done(); }
}

// Levels one after another, each from the one before, of some samples
struct FreeSteps {
    std::vector<FreeT> levels; std::vector<FreeGates> gates; std::vector<int> first; Cut cut; int64_t samples = 1;
    // edges: the most steps of the automaton from a column. false: a CTA has no room for any part of a level
    bool plan(std::vector<FreeT> all, std::vector<FreeGates> gates1, int edges, int64_t samples1) {
        levels = std::move(all); gates = std::move(gates1); samples = samples1; int widest = 4;
        for (const FreeT& v : levels) widest = std::max({widest, v.inputs, v.outputs});
        cut.begin(widest, true); cut.edges = edges;
        for (const FreeT& v : levels) { cut.add_sum(v.inputs, v.outputs, v.here, samples); cut.level(); }
        const void* const kernel = reinterpret_cast<const void*>(pf_free_steps_kernel);
        if (!cut.divide([&](int smem) { return room_for(kernel, smem); }, [&](int rows, int outs, bool) { return whole_kb(FreeStep::own(rows, cut.inputs, outs, cut.edges)); }, 1)) return false;
        first.assign(1, 0);
        for (const FreeT& v : levels) first.push_back(first.back() + (int)samples * cut.steps_of(v.here, v.outputs));
        return true;
    }
    void launch(at::TensorOptions f32, FreeApart far) const {
        const int L = levels.size(); const int64_t size[4] = {(int64_t)sizeof(FreeT) / 4 * L, (int64_t)sizeof(FreeGates) / 4 * (int64_t)gates.size(), L + 1, L}; int64_t at[5] = {0};      // (the last: how many of a level's steps are done, 0)
        for (int i = 0; i < 4; i++) at[i + 1] = at[i] + ((size[i] + 3) & ~3ll);
        std::vector<int> told(at[4], 0); const void* const from[3] = {levels.data(), gates.data(), first.data()};
        for (int i = 0; i < 3; i++) if (size[i]) std::memcpy(told.data() + at[i], from[i], 4 * size[i]);
        const auto stream = at::cuda::getCurrentCUDAStream(); const torch::Tensor block = torch::empty({at[4]}, f32); int* const o = reinterpret_cast<int*>(block.data_ptr<float>());
        TORCH_CHECK(cudaMemcpyAsync(o, told.data(), 4 * at[4], cudaMemcpyHostToDevice, stream) == cudaSuccess, "a chain's levels with nothing observed");
        FreeStepArgs A{{nullptr, o + at[3], first[L], L, first[L] - first[L - 1], cut.tile, cut.inputs, cut.outputs, cut.edges, 1, (int)cut.G}, reinterpret_cast<const FreeT*>(o), reinterpret_cast<const FreeGates*>(o + at[1]), o + at[2], far};
        void* args[] = {&A};
        const cudaError_t e = cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(pf_free_steps_kernel), dim3(cut.G), dim3(NT), args, cut.smem, stream);
        TORCH_CHECK(e == cudaSuccess, "levels with nothing observed: ", cudaGetErrorString(e));
    }
    std::array<int, 6> launched() const { return {-STEPS, cut.tile, cut.outputs, (int)levels.size(), (int)cut.G, (int)samples}; }
    static constexpr int STEPS = 100;                                    // (past `FREE_PARTS`: which of the two it was)
    static inline int FROM = 12;                                         // of latents that a team of one CTA takes, the columns of a level from which on they are made so, not by that. MEASURED, 32 variables, 64 latents, the first question of a session, us: 8 columns 170 by a team,
                                                                         // 232 so; 16 columns 298, 231; 64 columns 1,005, 243. Of more latents any: 256 latents, 8 columns 320, 262, 64 columns 1,089, 372
};
// Levels by tiles or by steps, whichever are said to take less (`FreeRun::time`, `Cut::time`); the other is empty then. false: a CTA has no room for either. MEASURED, 32 variables, 64 to 512 latents under gates, 1 to 16 samples, automata
// of 105 to 745 columns, 140 questions: the one chosen is 0.5% slower than the faster, 15% at most (by steps up to 383 latents, by tiles of more: 6 times as slow at most)
inline bool plan_free(FreeRun& tiles, FreeSteps& steps, std::vector<FreeT> all, int sets, std::vector<FreeGates> gates, int edges, int64_t samples) {
    const size_t L = all.size(); const double least = (gates.empty() ? 12.9 : 16.65) * L;                                                       // (a level by tiles takes so much at least: where steps take less, none are cut)
    const bool can = (FREE_BY != 1 || L < 2) && steps.plan(all, gates, edges, samples);
    if (L > 1 && FREE_BY != 2 && !(can && steps.cut.time < least) && tiles.plan(std::move(all), sets, std::move(gates), samples) && !(can && steps.cut.time <= tiles.time)) { steps = FreeSteps{}; return true; }
    tiles = FreeRun{};
    if (!can) steps = FreeSteps{};
    return can;
}
#endif

}  // namespace

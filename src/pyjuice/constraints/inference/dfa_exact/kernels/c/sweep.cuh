// Any question about a plain chain (prefix.cu, which this is a part of): what is missing, what is observed and what is asked for may be any of the variables,
// others for every sample. It needs, at every column of the automaton that some string of a sample's evidence reaches and can still be accepted from,
//
//   above[l][q][j]   what stands above the latent j of variable l: the strings of the variables before it that lead the automaton to column q
//   below[l][q][i]   what stands below the latent i of variable l - 1: those of variable l on, from column q
//
// A level's follow from the next one's in a STEP: a MOVE across the variable between, by its token or by the masses of the class sets the automaton's steps take,
// and a SUM over the latents. Most of a query's values are the last one's still: above up to the first variable whose evidence changed, below from the last such
// one on; and with nothing observed from a variable on they are every sample's and every query's (`free`).
//
//   MATRIX   once a session: a sum's parameters by [what is summed][what for], where the circuit does not keep them so
//   SETS     once a session: the masses of the sets of classes under the latents
//   SWEEP    one launch for the rest, mostly. A TEAM of CTAs makes the steps of a few samples in one direction, a CTA J of the latents, at all their columns: a MOVE
//            stays within a CTA, and a team waits for itself once a step (`grid.sync`, 0.7 us, where a launch of its own is 5) -- a team of one CTA (SOLO) never.
//            Then, of every variable asked for, the vectors its tokens' probabilities are multiplied with, one for every WAY in which classes lead the automaton
//            on, and p(evidence, constraint). A way is a SIGN, the classes that lead on alike from every column; or, where the automaton has many of these, it is
//            all that lead on alike from the sample's columns to its next ones
//
// and then the scores, as along prefixes. Everything is log2.
//
// GATED (a module of its own): a sum's parameters are weighed by a session's gates, one for every block of its nodes and of its children, every sample's own or all samples',
// and each node's add up to 1 then (`...external_params.block_scale`). NORMS makes what they add up to, once a session, and the gates relative to the largest of their node's,
// which counts for nothing. A step's sums take these as factors, relative to the largest of an output's; the nodes' norms are taken off where a step has the nodes: its sums (up),
// or its inputs (down). Under gates of its own nothing is another sample's too: a team walks for one, and every sample has a `free` of its own (`free.cuh`). The same module takes a session's soft evidence (`evidence.cuh`)
#pragma once
#include <cooperative_groups.h>

namespace {

constexpr int WORDS = 4, COLUMNS = 64 * WORDS;                           // the most columns of a boundary
constexpr int ALONE = 64;                // the most latents, and rows, of a team of one CTA
constexpr int INPUTS = 1 << 14;          // floats of the inputs' exponentials that a CTA has at once, at most: [latents][rows]
constexpr int WIDE = 128;                // the most latents of the answers a CTA makes: four a lane
constexpr int SHARE = 16;                // ways that a CTA makes, where a target has many and the device CTAs for them: a warp two
constexpr int PROGRAM = 4096;            // ints of a team's program from which on another launch goes on
constexpr int RECORD = GATED ? 24 : 16;  // ints of a step in it
constexpr int NORMED = 256, NORMS = 16;  // nodes a CTA of NORMS does; what it leaves behind a level's norms: the least parameter of every such tile
constexpr int PARTS_FROM = 256;          // the latents from which on their parameters are first added up by gate, once for all levels of a table
constexpr int HEAD = GATED ? 24 : 20;    // ints of a target before its columns
constexpr bool EVIDENCE = GATED && !PJ_CIRCUITS;                         // whether the tokens may weigh something besides (`evidence.cuh`)
constexpr int SIGNS = 2 * WARPS;         // of an automaton of more signs a target is told its own ways ..
constexpr int TELLING = 1 << 14;         // .. where a question's columns times signs are so many at most (some 20 us of the host's)

// told: a team's program {its steps, the rows of the values its first step starts from, these values (none: they are all 0)}; the steps' records {inputs, outputs, rows,
// weights}, {the sum's matrix, the level's values, which it makes}, {the probabilities of the tokens under the first latent, the sets' masses}, {how far on the next latent's
// are, its tables: weights, rows, edges}, GATED {its gates (none: they are all 1), its nodes' norms}, {how far on the next output's gate is, the next input's, log2 of the latents of an output's
// gate | an input's << 8 | whether the outputs are the nodes << 16}; the tables, first of the places of the rows it starts from. A weight: a set of classes, or -1 - a token; a row: its place among the
// level's, its first edge | their number << 16; an edge: the row at the other end, of the step before | its weight << 16
// asked: a target's {columns above, columns below, latents, the token there (-1: missing)}, {what stands above, below (none: all 0)}, {the signs' masses, or the token's
// probabilities; how far on the next latent's is, the token's sign}, {its first vector's float, its first entry (-1: p(evidence, constraint) alone), the variable}, {its row of `ln`, its ways,
// the edges between its columns (0: the total is the ways'), whether its ways are its own (else the signs)}, the columns, then a sign of every way of its own, and the edges: the column above, the one
// below << 8, the set of classes << 16. GATED, last of all before these: {what its vectors come less, by latent, log2 (none: nothing)}
struct SweepArgs {
    const int* told; int* tops; float* moved; const int* asked; const short* jump;       // what a team's CTAs tell one another of a step's inputs, in turns: a row's largest, `ordered` [3][teams][R]; their logs [2][teams][R / 4][K][4]
    float* logs; float* vec; float* top; int* peak; float* part; float* total; float* ln; // the vectors, their exponentials, their largest (peak: `ordered`, while several CTAs find it); [targets][blocks]; p(evidence, constraint) by target, and by row, in natural logs (or none)
    int K, W, T, teams, seg, steps, R, Q, weights, signs, targets, wide, share, across, blocks, aseg, entries, G, gates;                    // R: the most rows of a step; Q: those of the exponentials; weights: the most of a step (0: a move asks for them itself); wide, share: latents and ways of the answers a CTA makes; blocks: CTAs a target, `across` for its latents
    const float* values = nullptr; int D = 0;                            // PAIRS (`Answer_`): `StepArgs::values`; `RegionArgs::D`
};
__device__ __forceinline__ float4 load4(const float* p) { return *reinterpret_cast<const float4*>(p); }                  // (what the launch itself writes: never by __ldg)
__device__ __forceinline__ void store4(float* p, float4 x) { *reinterpret_cast<float4*>(p) = x; }
__device__ __forceinline__ float4 ask4(const float* p) { return __ldg(reinterpret_cast<const float4*>(p)); }
template <class T> __device__ __forceinline__ T* address(int lo, int hi) { return reinterpret_cast<T*>((unsigned long long)(unsigned)lo | (unsigned long long)(unsigned)hi << 32); }
__device__ __forceinline__ float unordered(int i) { return __int_as_float(i ^ (i >> 31 & 0x7fffffff)); }
__device__ __forceinline__ float max4(float4 a) { return fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)); }
__device__ __forceinline__ float4 logp4(float4 a) { return make_float4(logp(a.x), logp(a.y), logp(a.z), logp(a.w)); }
// An input's exponential from here on, times any normal parameter, is a normal number: a row's sums, all of whose inputs' are, or none (0), have lost nothing, and a sum of 0 has no term
constexpr float KEPT = 0x1p24f;
// A sum from here on is sure whatever of its terms were no normal numbers before they were made 2^100 times as large: each less than 2^100 2^-126 (GATED: a parameter times a gate; `steps.cuh`)
constexpr float SURE2 = 0x1p12f;
__device__ __forceinline__ float amount0(float x, float m) { return m <= LOW ? 0.f : amount(x, m); }
__device__ __forceinline__ float4 amount4(float4 a, float m) { return make_float4(amount0(a.x, m), amount0(a.y, m), amount0(a.z, m), amount0(a.w, m)); }
// whether one of the numbers a, not -inf, has an exponential e less than KEPT
__device__ __forceinline__ bool less(float4 a, float4 e) { return a.x > NEG && e.x < KEPT || a.y > NEG && e.y < KEPT || a.z > NEG && e.z < KEPT || a.w > NEG && e.w < KEPT; }
__device__ __forceinline__ float min4(float4 a) { return fminf(fminf(a.x, a.y), fminf(a.z, a.w)); }
// four numbers of a latent `stride` apart, for four latents
__device__ __forceinline__ float4 across4(const float* p, int stride) { const float x = __ldg(p), y = __ldg(p + stride), z = __ldg(p + 2 * (long)stride), w = __ldg(p + 3 * (long)stride); return make_float4(x, y, z, w); }
// n ints (a multiple of four), a CTA's to its shared memory
__device__ __forceinline__ void fetch(const int* from, int n, int tid, int* to) {
    for (int k = tid; k < n >> 2; k += 4 * NT) {
        int4 x[4];
#pragma unroll
        for (int u = 0; u < 4; u++) x[u] = k + u * NT < n >> 2 ? __ldg(reinterpret_cast<const int4*>(from) + k + u * NT) : make_int4(0, 0, 0, 0);
#pragma unroll
        for (int u = 0; u < 4; u++) if (k + u * NT < n >> 2) reinterpret_cast<int4*>(to)[k + u * NT] = x[u];
    }
}
// four rows' sums for four latents (a: a row's after another's) over the F lanes that differ in the bits from `shift` on, whose number among them is p: that one has the 4 / F rows from row 4 / F p on then
template <int F> __device__ __forceinline__ void fold(float (&a)[16], int p, int shift) {
#pragma unroll
    for (int d = F >> 1, m = 8; d; d >>= 1, m >>= 1) {
        const bool up = p & d;
#pragma unroll
        for (int i = 0; i < m; i++) { const float give = up ? a[i] : a[i + m], keep = up ? a[i + m] : a[i]; a[i] = keep + shx(give, d << shift); }
    }
}
// `exact_sum` of 2^x[by k] c[M k] times the gate of k, by the 2^li `si` apart
__device__ __noinline__ float exact_sum(const float* x, int by, const float* c, int M, int n, const float* gate, int si, int li) {
    Acc e; e.clear();
    for (int k = 0; k < n; k += 8) {
        float a[8], t[8], g[8];
#pragma unroll
        for (int u = 0; u < 8; u++) { const bool on = k + u < n; a[u] = on ? x[(long)(k + u) * by] : NEG; t[u] = on ? __ldg(c + (long)(k + u) * M) : 0.f; g[u] = on && gate ? __ldg(gate + (long)((k + u) >> li) * si) : 0.f; }
#pragma unroll
        for (int u = 0; u < 8; u++) e.add(a[u] + logp(t[u]) + g[u]);
    }
    return e.log();
}
// four terms at once to four running sums
__device__ __forceinline__ void add_four(Acc& s, float a, float b, float c, float d) {
    const float m = fmaxf(s.m, fmaxf(fmaxf(a, b), fmaxf(c, d)));
    s.a = fmaf(s.a, ex2(s.m - m), (ex2(a - m) + ex2(b - m)) + (ex2(c - m) + ex2(d - m))); s.m = m;
}

struct Acc4 {
    Acc x, y, z, w;
    __device__ __forceinline__ void clear() { x.clear(); y.clear(); z.clear(); w.clear(); }
    __device__ __forceinline__ void add(const float4 (&a)[4]) { add_four(x, a[0].x, a[1].x, a[2].x, a[3].x); add_four(y, a[0].y, a[1].y, a[2].y, a[3].y); add_four(z, a[0].z, a[1].z, a[2].z, a[3].z); add_four(w, a[0].w, a[1].w, a[2].w, a[3].w); }
    __device__ __forceinline__ float4 log() const { return make_float4(x.log(), y.log(), z.log(), w.log()); }
};

// A CTA of a team, latents k0 .. k0 + J its own; a SOLO is all of its team
template <bool SOLO, int J> struct Walker {
    static constexpr int quads = J / 4, across = J == 64 ? 4 : J == 32 ? 3 : 2, F = 32 / quads;        // fours of its latents, 2^across; the lanes of a warp for each
    static constexpr int FOLD = F < 4 ? F : 4, PARTS = WARPS * F / FOLD, ROWS4 = 4;                    // the parts of a sum that meet in shared memory; fours of rows at a time, at most
    const SweepArgs& A;
    const int tid, lane, w, team, block, k0;
    float* sE; float* sX; float* sO; float* sW; float* sV; float* sM; int* sL; int* sP; float* sF; float* sG; int* sT;
    // the inputs' exponentials [Q / 4][K][4]; a SOLO's logs [R][J]; the logs of the last step's sums [R][J]; the weights of the next moves [weights][J]; parts of sums [PARTS][4 ROWS4][J]; the rows' largest inputs [R];
    // whether a row has an input less than KEPT (a SOLO's [R]; else a bit a group of rows at once, by the warps that saw it [WARPS]); the program; GATED: the gates of its outputs relative to the largest
    // of each [inputs' gates][its outputs' gates], log2 of these largest [J], whether a gate's product with a parameter is less than a normal number (by the warps that saw one [WARPS])

    static constexpr int own(int R, int weights) { return ((SOLO ? 2 : 1) * R + weights + PARTS * 4 * ROWS4) * J + R + (SOLO ? R : WARPS); }          // floats of these, but for sE and sP
    __device__ Walker(const SweepArgs& A, float* raw, int tid, int team, int block) : A(A), tid(tid), lane(tid & 31), w(tid >> 5), team(team), block(block), k0(block * J) {
        sE = raw; sX = sE + A.K * A.Q; sO = SOLO ? sX + A.R * J : sX; sW = sO + A.R * J; sV = sW + A.weights * J; sM = sV + PARTS * 4 * ROWS4 * J; sL = reinterpret_cast<int*>(sM + A.R); sP = sL + (SOLO ? A.R : WARPS);
        if constexpr (GATED) { sF = reinterpret_cast<float*>(sP + A.seg); sG = sF + A.gates; sT = reinterpret_cast<int*>(sG + J); }
    }
    struct Step { int N, M, rows, weights; const float* matrix; float* to; const float* probs; const float* masses; int stride; const int* weight; const int2* row; const int* edge; const float* gate; const float* norm; int so, si, lo, li; bool up; };
    __device__ __forceinline__ Step step(int s) const {
        const int4* const h = reinterpret_cast<const int4*>(sP + 4 + RECORD * s); const int* const tables = sP + 4 + RECORD * sP[0];
        const int4 a = h[0], b = h[1], c = h[2], d = h[3];
        Step x{a.x, a.y, a.z, a.w, address<const float>(b.x, b.y), address<float>(b.z, b.w), address<const float>(c.x, c.y), address<const float>(c.z, c.w), d.x, tables + d.y, reinterpret_cast<const int2*>(tables + d.z), tables + d.w};
        if constexpr (GATED) { const int4 g = h[4], o = h[5]; x.gate = address<const float>(g.x, g.y); x.norm = address<const float>(g.z, g.w); x.so = o.x; x.si = o.y; x.lo = o.z & 255; x.li = o.z >> 8 & 255; x.up = o.z >> 16; }
        return x;
    }
    __device__ __forceinline__ float* moved(int s) const { return A.moved + (long)((s & 1) * A.teams + team) * A.R * A.K; }
    __device__ __forceinline__ int* tops(int s) const { return A.tops + (s % 3 * A.teams + team) * A.R; }

    // the values the first step starts from: of N latents, where a level has fewer than K
    __device__ __forceinline__ void begin(int N) {
        const float* const from = address<const float>(sP[2], sP[3]); const int* const places = sP + 4 + RECORD * sP[0]; const int n = sP[1] << across;
        for (int i = tid; i < n; i += 4 * NT) {
            float4 x[4];
#pragma unroll
            for (int u = 0; u < 4; u++) { const int j = i + u * NT, k = k0 + 4 * (j & (quads - 1)); x[u] = j < n && from && k < N ? load4(from + (long)places[j >> across] * A.K + k) : all4(0.f); }
#pragma unroll
            for (int u = 0; u < 4; u++) if (i + u * NT < n) store4(sO + 4 * (i + u * NT), x[u]);
        }
    }

    // What a step's moves weigh with, by fours (i: of [weights][J]): asked for long before it is kept
    __device__ __forceinline__ float4 weight(const Step& d, int i) const {
        const int k = k0 + 4 * (i & (quads - 1));
        if (i >> across >= d.weights || k >= d.N) return all4(0.f);
        const int z = d.weight[i >> across]; const bool set = z >= 0; // (the same loads for both: the registers of one that is on its way are not to be moved)
        return across4(set ? d.masses + (long)z * d.N + k : d.probs - 1 - z + (long)k * d.stride, set ? 1 : d.stride);
    }
    __device__ __forceinline__ void keep(const Step& d, float4 x0, float4 x1) {
        for (int i = tid, n = 0; A.weights && i >> across < d.weights; i += NT, n++) {
            const float4 y = n == 0 ? x0 : n == 1 ? x1 : weight(d, i);
            store4(sW + 4 * i, d.weight[i >> across] >= 0 ? y : logp4(y));
        }
    }

    // GATED: the gates between a step's inputs and its own latents, as factors, a warp an output's. What of a parameter times one is no normal number is made again in logs (`sums`)
    __device__ __forceinline__ void gates(const Step& d) {
        const int own = max(1, J >> d.lo), in = (d.N + (1 << d.li) - 1) >> d.li;
        float least = 0.f;                                               // (the least parameter there is: of its own nodes, or of all)
        if (d.norm) { if (d.up) least = fminf(least, __ldg(d.norm + A.K + k0 / NORMED)); else for (int t = 0; t < d.N; t += NORMED) least = fminf(least, __ldg(d.norm + A.K + t / NORMED)); }
        int tiny = 0;
        for (int g = w; g < own; g += WARPS) {
            const int o = (k0 >> d.lo) + g; const bool on = d.gate && ((long)o << d.lo) < d.M;
            auto ask = [&](int i) { return on ? __ldg(d.gate + (long)o * d.so + (long)i * d.si) : 0.f; };
            float m = 0.f;                                               // (the nodes': relative to their largest as they are)
            if (!d.up) {
                m = LOW;
                for (int i = lane; i < in; i += 32) m = fmaxf(m, ask(i));
                m = wmax(m);
            }
            for (int i = lane; i < in; i += 32) {
                const float x = ask(i), y = x - m; const bool none = x <= NEG;
                sF[i * own + g] = none ? 0.f : ex2(y);
                tiny |= !none && y < -125.9f - least;
            }
            if (lane == 0) sG[g] = m;
        }
        tiny = __reduce_or_sync(FULL, tiny);
        if (lane == 0) sT[w] = tiny;
    }
    // the parameters of its own latents o .. o + 3 for input k, times these
    __device__ __forceinline__ float4 weighed(const Step& d, float4 t, int k, int o) const {
        const float* const f = sF + (k >> d.li) * max(1, J >> d.lo); const float a = f[o >> d.lo];
        if (d.lo >= 2) return make_float4(t.x * a, t.y * a, t.z * a, t.w * a);
        return make_float4(t.x * a, t.y * f[(o + 1) >> d.lo], t.z * f[(o + 2) >> d.lo], t.w * f[(o + 3) >> d.lo]);
    }

    // The inputs of step s's sum, those of its own latents: over the edges into a row, the values at their other ends times what the variable between weighs
    __device__ __forceinline__ void move(const Step& d, int s) {
        const int n = ((d.rows + 3) & ~3) << across;                     // (to whole fours of rows)
        float* const to = SOLO ? nullptr : moved(s); int* const top = SOLO ? nullptr : tops(s);
        for (int i = tid; i < n; i += NT) {
            const int r = i >> across, k = 4 * (i & (quads - 1));
            float4 y = all4(NEG);
            if (r < d.rows && k0 + k < d.N) {
                const int e = d.row[r].y, many = (unsigned)e >> 16; const int* const g = d.edge + (e & 0xffff);
                const float* const o = sO + k; const float* const p = sW + k;
                auto weigh = [&](unsigned w) {
                    if (__builtin_expect(A.weights, 1)) return load4(p + w * J);
                    const float4 y = weight(d, (w << across) + (k >> 2));
                    return d.weight[w] >= 0 ? y : logp4(y);
                };
                if (many == 1) y = add4(load4(o + (g[0] & 0xffff) * J), weigh((unsigned)g[0] >> 16));
                else {
                    Acc4 v; v.clear();
                    for (int j = 0; j < many; j += 4) {
                        float4 a[4], b[4];
#pragma unroll
                        for (int u = 0; u < 4; u++) { const int z = g[j + u < many ? j + u : j]; a[u] = load4(o + (z & 0xffff) * J); b[u] = weigh((unsigned)z >> 16); }
#pragma unroll
                        for (int u = 0; u < 4; u++) a[u] = j + u < many ? add4(a[u], b[u]) : all4(NEG);
                        v.add(a);
                    }
                    y = v.log();
                }
                if constexpr (GATED) if (!d.up && d.norm) { const float4 z = ask4(d.norm + k0 + k); y = make_float4(y.x - z.x, y.y - z.y, y.z - z.z, y.w - z.w); }
            }
            const int h = __reduce_max_sync(((1u << quads) - 1) << (lane & ~(quads - 1)), ordered(max4(y)));                                          // (over a row's lanes, at most half a warp)
            const bool one = !(lane & (quads - 1)) && r < d.rows;
            const int at = 4 * ((r >> 2) * A.K + k0 + k) + (r & 3);
            if constexpr (SOLO) {
                const float m = fmaxf(unordered(h), LOW);
                const float4 z = amount4(y, m);
                if (one) { sM[r] = m; sL[r] = 0; }
                __syncwarp();                                            // (a row's lanes are of one warp)
                if (__builtin_expect(min4(z) < KEPT, 0)) if (r < d.rows && less(y, z)) sL[r] = 1;
                store4(sX + r * J + k, y);
                if (k < A.K) { sE[at] = z.x; sE[at + 4] = z.y; sE[at + 8] = z.z; sE[at + 12] = z.w; }
            } else {
                if (one) atomicMax(top + r, h);
                if (k0 + k < A.K) { to[at] = y.x; to[at + 4] = y.y; to[at + 8] = y.z; to[at + 12] = y.w; }
            }
        }
    }

    // The exponentials of fours of rows from r0 on, `groups` of them, of step s's inputs, which the team's CTAs moved
    __device__ __forceinline__ void gather(int s, int r0, int groups) {
        const float* const from = moved(s) + (long)r0 * A.K; const int* const top = tops(s) + r0;
        const int each = (A.K + 4 * NT - 1) / (4 * NT), n = groups * each;               // (a group's inputs, by 4 NT)
        float4 x[4][4]; int4 h[4]; int g[4], k[4];                       // (sixteen loads at once: all there are, of INPUTS numbers)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const bool on = i < n;
            g[i] = each == 1 ? i : i / each; k[i] = on ? 4 * NT * (i - g[i] * each) + tid : A.K;
            h[i] = on ? *reinterpret_cast<const int4*>(top + 4 * g[i]) : make_int4(0, 0, 0, 0);
#pragma unroll
            for (int u = 0; u < 4; u++) x[i][u] = k[i] + u * NT < A.K ? load4(from + 4 * (g[i] * A.K + k[i] + u * NT)) : all4(NEG);
        }
        int lost = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            if (i >= n) break;
            const float4 m = make_float4(fmaxf(unordered(h[i].x), LOW), fmaxf(unordered(h[i].y), LOW), fmaxf(unordered(h[i].z), LOW), fmaxf(unordered(h[i].w), LOW));
            if (tid == 0) store4(sM + r0 + 4 * g[i], m);
            float4 z[4];
#pragma unroll
            for (int u = 0; u < 4; u++) z[u] = make_float4(amount0(x[i][u].x, m.x), amount0(x[i][u].y, m.y), amount0(x[i][u].z, m.z), amount0(x[i][u].w, m.w));
#pragma unroll
            for (int u = 0; u < 4; u++) if (k[i] + u * NT < A.K) store4(sE + 4 * (g[i] * A.K + k[i] + u * NT), z[u]);
            if (__builtin_expect(fminf(fminf(min4(z[0]), min4(z[1])), fminf(min4(z[2]), min4(z[3]))) < KEPT, 0)) for (int u = 0; u < 4; u++) if (less(x[i][u], z[u])) lost |= 1 << g[i];
        }
        lost = __reduce_or_sync(FULL, lost);
        if (lane == 0) sL[w] = lost;
    }

    // The sums over the inputs, for its own latents and fours of rows, `groups` of them, whose exponentials begin at `e`. A thread makes four latents' over some of the inputs; a warp reads whole lines of
    // the matrix, once for all rows
    __device__ __forceinline__ void products(const Step& d, const float* e, int groups) {
        constexpr int parts = WARPS * F, U = SOLO ? ALONE / parts : 16;  // U: inputs of a thread at once
        const int q = lane & (quads - 1), p = lane >> across, first = p + F * w, part = w + WARPS * (p / FOLD), row = 4 / FOLD * (p & (FOLD - 1));
        const float* const matrix = d.matrix + k0 + 4 * q; const bool mine = k0 + 4 * q < d.M;
        for (int k = first, i0 = 0; i0 < d.N; k += U * parts, i0 += U * parts) {
            float4 t[U];
#pragma unroll
            for (int u = 0; u < U; u++) t[u] = mine && k + u * parts < d.N ? ask4(matrix + (k + u * parts) * d.M) : all4(0.f);
            if constexpr (GATED) if (mine) {
#pragma unroll
                for (int u = 0; u < U; u++) if (k + u * parts < d.N) t[u] = weighed(d, t[u], k + u * parts, 4 * q);
            }
            for (int g = 0; g < groups; g++) {
                float v[16]; float4 x[U];
#pragma unroll
                for (int u = 0; u < U; u++) x[u] = k + u * parts < d.N ? load4(e + 4 * (g * A.K + k + u * parts)) : all4(0.f);
#pragma unroll
                for (int i = 0; i < 16; i++) v[i] = 0.f;
#pragma unroll
                for (int u = 0; u < U; u++) {
                    const float r[4] = {x[u].x, x[u].y, x[u].z, x[u].w};
#pragma unroll
                    for (int i = 0; i < 4; i++) { v[4 * i] = fmaf(t[u].x, r[i], v[4 * i]); v[4 * i + 1] = fmaf(t[u].y, r[i], v[4 * i + 1]); v[4 * i + 2] = fmaf(t[u].z, r[i], v[4 * i + 2]); v[4 * i + 3] = fmaf(t[u].w, r[i], v[4 * i + 3]); }
                }
                fold<FOLD>(v, p & (FOLD - 1), across);
#pragma unroll
                for (int i = 0; i < 4 / FOLD; i++) {
                    float* const to = sV + ((part * ROWS4 + g) * 4 + row + i) * J + 4 * q; const float4 y = make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
                    store4(to, !SOLO && i0 ? add4(load4(to), y) : y);
                }
            }
        }
    }
    // ... and the parts together, as logs
    __device__ __forceinline__ void sums(const Step& d, int s, int r0, int nq) {
        for (int i = tid; i < nq << across; i += NT) {
            const int r = i >> across, k = 4 * (i & (quads - 1)), at = k0 + k, row = r0 + r;
            if (at >= d.M) continue;
            float4 x[PARTS];
#pragma unroll
            for (int p = 0; p < PARTS; p++) x[p] = load4(sV + (p * 4 * ROWS4 + r) * J + k);
#pragma unroll
            for (int n = PARTS >> 1; n; n >>= 1) {
#pragma unroll
                for (int p = 0; p < n; p++) x[p] = add4(x[p], x[p + n]);
            }
            const float m = sM[row];
            bool lost;
            if constexpr (SOLO) lost = sL[row];
            else { const int4 a = reinterpret_cast<const int4*>(sL)[0], b = reinterpret_cast<const int4*>(sL)[1]; lost = (a.x | a.y | a.z | a.w | b.x | b.y | b.z | b.w) >> (r >> 2) & 1; }
            float y[4] = {x[0].x, x[0].y, x[0].z, x[0].w}, up[4] = {0.f, 0.f, 0.f, 0.f}; unsigned small = 0;       // (too small to be sure of: in logs)
            bool tiny = false;
            if constexpr (GATED) {
                const int4 a = reinterpret_cast<const int4*>(sT)[0], b = reinterpret_cast<const int4*>(sT)[1]; tiny = (a.x | a.y | a.z | a.w | b.x | b.y | b.z | b.w) && m > LOW;
#pragma unroll
                for (int j = 0; j < 4; j++) up[j] = sG[(k + j) >> d.lo];
            }
#pragma unroll
            for (int j = 0; j < 4; j++) { if (y[j] < SURE1 && lost || GATED && tiny && y[j] < SURE2) small |= 1u << j; y[j] = m <= LOW || y[j] == 0.f ? NEG : lg(y[j]) - UP1 + m; if constexpr (GATED) y[j] += up[j]; }
            for (; __builtin_expect(small != 0, 0); small &= small - 1) {
                const int j = __ffs(small) - 1;
                const float* const from = SOLO ? sX + row * J : moved(s) + (long)4 * A.K * (row >> 2) + (row & 3);
                float z;
                if constexpr (GATED) z = exact_sum(from, SOLO ? 1 : 4, d.matrix + at + j, d.M, d.N, d.gate ? d.gate + (long)((at + j) >> d.lo) * d.so : nullptr, d.si, d.li);
                else z = exact_sum(from, SOLO ? 1 : 4, d.matrix + at + j, d.M, d.N);
#pragma unroll
                for (int i = 0; i < 4; i++) if (i == j) y[i] = z;
            }
            if constexpr (GATED) if (d.up && d.norm) { const float4 z = ask4(d.norm + at); y[0] -= z.x; y[1] -= z.y; y[2] -= z.z; y[3] -= z.w; }
            const float4 z = make_float4(y[0], y[1], y[2], y[3]);
            store4(sO + row * J + k, z);
            store4(d.to + (long)d.row[row].x * A.K + at, z);
        }
    }

    // Its steps; the grid waits for all of its CTAs before every one, where a team has several
    template <class Grid> __device__ __forceinline__ void walk(Grid& grid) {
        const int steps = sP[0];
        Step d = step(0);
        float4 x0 = weight(d, tid), x1 = weight(d, tid + NT);
        begin(d.N);
        keep(d, x0, x1);
        if constexpr (GATED) gates(d);
        __syncthreads();
        move(d, 0);
        for (int i = 0;; i++) {
            if constexpr (SOLO) __syncthreads();
            else { grid.sync(); if (block == 0 && tid < A.R) tops(i + 2)[tid] = ordered(LOW); }
            const bool more = i + 1 < steps;
            const Step next = more ? step(i + 1) : d;
            if (more && A.weights) { x0 = weight(next, tid); x1 = weight(next, tid + NT); }
            for (int r = 0; r < d.rows; r += SOLO ? 4 * ROWS4 : A.Q) {
                const int nq = min(SOLO ? 4 * ROWS4 : A.Q, d.rows - r); const float* const e = SOLO ? sE + r * A.K : sE;
                if constexpr (!SOLO) { gather(i, r, (nq + 3) >> 2); __syncthreads(); }
                products(d, e, (nq + 3) >> 2);
                if (r == 0 && more) keep(next, x0, x1);
                __syncthreads();
                sums(d, i, r, nq);
                __syncthreads();
            }
            if (!more) return;
            d = next;
            if constexpr (GATED) gates(d);
            move(d, i + 1);
        }
    }
};

// how many columns are in both and before column q (each: bits, 64 columns a word)
__device__ __forceinline__ int places(const unsigned long long* some, const unsigned long long* those, int q) {
    int k = 0; const int z = q >> 6;
#pragma unroll
    for (int i = 0; i < 4; i++) if (i <= z) k += __popcll(some[i] & those[i] & (i < z ? ~0ull : (1ull << (q & 63)) - 1));
    return k;
}
// What a CTA tells of target r's latents k0 .. k0 + A.wide, for its ways g0 .. g0 + A.share: their vectors, and what they are of p(evidence, constraint). PAIRS (`regions.cuh`): what stands beside them is
// told of joined pairs of columns, a row each: {the block, `RegionArgs::blocks`}, {the bits of those that every column above is joined to}
template <bool PAIRS> struct Answer_ {
    const SweepArgs& A; const int r, part, tid, lane, w, k0, k, g0;
    float* sW; int* sP; float* sA; float* sB; short* sJ; short* sR;      // the warps' shares; what is told; the rows above and below [..][wide]; where a sign leads a column above [signs][na]; a column's row below (-1: none) [W]
    unsigned long long *sN, *sD; int* sH;                                // PAIRS: the columns that one above is joined to [na][D]; those below its rows are of [D]; the rows before its own [na]. sJ: then the row
    int na, nb, N, token, n, ways1, edges, edge0, edge1, each; const int* own; const int* edge; const float* masses; const float* above; const float* below; long to; int entry; float4 t0, t1, less; // (less: GATED)

    __device__ __forceinline__ float4 mass(const float* weigh, int stride, int g) const { return k >= n || g >= ways1 || edges ? all4(0.f) : token >= 0 ? across4(weigh + (long)(k0 + k) * stride, stride) : ask4(weigh + (long)g * N + k0 + k); }

    // ... which needs nothing of what the walks make
    __device__ __forceinline__ Answer_(const SweepArgs& A, float* raw, int r, int part, int tid) : A(A), r(r), part(part), tid(tid), lane(tid & 31), w(tid >> 5), k0(part % A.across * A.wide), k(4 * (tid & 31)), g0(part / A.across * A.share) {
        sW = raw; sP = reinterpret_cast<int*>(raw + WARPS);
        fetch(A.asked + (long)r * A.aseg, A.aseg, tid, sP);
        __syncthreads();
        const int4* const h = reinterpret_cast<const int4*>(sP);
        const int4 a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
        na = a.x; nb = a.y; N = a.z; token = a.w; n = min(A.wide, N - k0); ways1 = min(e.y, g0 + A.share); edges = e.z;
        const int turn = part / A.across, turns = A.blocks / A.across;
        edge0 = (long)edges * turn / turns; edge1 = (long)edges * (turn + 1) / turns;
        above = PAIRS ? nullptr : address<const float>(b.x, b.y) + k0; below = !PAIRS && b.z | b.w ? address<const float>(b.z, b.w) + k0 : nullptr; each = (N + 3) & ~3;
        to = (long)((unsigned long long)(unsigned)d.x | (unsigned long long)(unsigned)d.y << 32) + k0 + k; entry = d.z;
        const int* const ca = sP + HEAD; const int* const cb = ca + na;
        own = e.w ? cb + nb : nullptr; edge = cb + nb + (e.w ? e.y : 0); masses = address<const float>(c.x, c.y);
        if constexpr (GATED) { const int4 f = h[5]; const float* const l = address<const float>(f.x, f.y); less = l && k < n ? ask4(l + k0 + k) : all4(0.f); }
        sA = raw + WARPS + A.aseg; sB = sA + na * A.wide; sJ = reinterpret_cast<short*>(sB + nb * A.wide);
        if constexpr (PAIRS) {
            const unsigned long long* const block = address<const unsigned long long>(b.x, b.y); const unsigned long long* const next = address<const unsigned long long>(b.z, b.w); const int D = A.D;
            sN = reinterpret_cast<unsigned long long*>(raw + (WARPS + A.aseg + 1 & ~1)); sD = sN + na * D; sH = reinterpret_cast<int*>(sD + D); sJ = reinterpret_cast<short*>(sH + na);
            for (int i = tid; i < na * D; i += NT) sN[i] = __ldg(next + (long)ca[i / D] * D + i % D);
            if (tid < D) sD[tid] = block[1 + tid];
            for (int j = tid; j < na; j += NT) sH[j] = reinterpret_cast<const unsigned short*>(block + 1 + D)[ca[j]];
            above = A.values + (long long)block[0] + k0;
        }
        sR = sJ + (ways1 - min(ways1, g0)) * na;
        t0 = mass(address<const float>(c.x, c.y), c.z, g0 + w); t1 = mass(address<const float>(c.x, c.y), c.z, g0 + w + WARPS);      // (a warp a way)
        const short* const jump = A.jump + (long)d.w * A.signs * A.W + (token >= 0 ? (long)c.w * A.W : 0);
        for (int g = g0 + w; g < ways1; g += WARPS) for (int j = lane; j < na; j += 32) sJ[(g - g0) * na + j] = __ldg(jump + (long)(own ? own[g] : g) * A.W + (ca[j] & 0xffff));
        for (int q = tid; q < A.W; q += NT) sR[q] = -1;
        __syncthreads();
        if (tid < nb) sR[cb[tid] & 0xffff] = tid;
        if constexpr (PAIRS) {
            __syncthreads();
            for (int i = tid; i < (ways1 - min(ways1, g0)) * na; i += NT) { const int q = sJ[i]; sJ[i] = q < 0 || sR[q] < 0 ? -1 : (short)row(i % na, q); }
        }
    }
    // PAIRS: the row of column j above and column q below
    __device__ __forceinline__ int row(int j, int q) const { return sH[j] + places(sN + j * A.D, sD, q); }
    __device__ __forceinline__ float4 pair(int row) const { return load4(above + (long)(row & 0xffff) * each + k); }
    __device__ __forceinline__ void make() {
        if (n <= 0) return;
        const int quads = A.wide >> 2, lq = __ffs(quads) - 1, rows = na + nb; const int* const ca = sP + HEAD; const int* const cb = ca + na;
        if constexpr (!PAIRS) for (int i = tid; i < rows << lq; i += 4 * NT) {
            float4 x[4];
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const int j = (i + u * NT) >> lq, q = 4 * ((i + u * NT) & (quads - 1));
                x[u] = j >= rows || q >= n ? all4(NEG) : j < na ? load4(above + (long)((unsigned)ca[j] >> 16) * A.K + q) : below ? load4(below + (long)((unsigned)ca[j] >> 16) * A.K + q) : all4(0.f);
            }
#pragma unroll
            for (int u = 0; u < 4; u++) if (i + u * NT < rows << lq) store4(sA + 4 * (i + u * NT), x[u]);
        }
        __syncthreads();
        Acc all; all.clear();
        for (int j = edge0 + w; j < edge1; j += WARPS) if (k < n) {      // (a warp an edge)
            const int e = edge[j]; const float4 x = add4(ask4(masses + (long)((unsigned)e >> 16) * N + k0 + k), PAIRS ? pair(row(e & 255, cb[e >> 8 & 255])) : add4(load4(sA + (e & 255) * A.wide + k), load4(sB + (e >> 8 & 255) * A.wide + k)));
            all.add(x.x); all.add(x.y); all.add(x.z); all.add(x.w);
        }
        for (int g = g0 + w, i = 0; g < ways1; g += WARPS, i++) {
            Acc4 v; v.clear();
            if (k < n) for (int j = 0; j < na; j += 4) {
                float4 x[4]; int o[4], q[4];
#pragma unroll
                for (int u = 0; u < 4; u++) { q[u] = j + u < na ? sJ[(g - g0) * na + j + u] : -1; o[u] = PAIRS || q[u] < 0 ? q[u] : sR[q[u]]; }
#pragma unroll
                for (int u = 0; u < 4; u++) x[u] = o[u] == -1 ? all4(NEG) : PAIRS ? pair(o[u]) : add4(load4(sA + (j + u) * A.wide + k), load4(sB + o[u] * A.wide + k));
                v.add(x);
            }
            float4 y = k < n ? v.log() : all4(NEG);
            if (!edges) {
                const float4 z = add4(y, token >= 0 ? logp4(t0) : i ? t1 : t0);      // (SIGNS at most; or none of them leads on)
                all.add(z.x); all.add(z.y); all.add(z.z); all.add(z.w);
            }
            if (entry < 0) continue;
            if constexpr (GATED) y = make_float4(y.x - less.x, y.y - less.y, y.z - less.z, y.w - less.w);
            const float top = wmax(fmaxf(max4(y), LOW));
            if (k < n) store4(A.logs + to + (long)g * N, y);
            if (A.across == 1) {
                if (k < n) store4(A.vec + to + (long)g * N, amount4(y, top));
                if (lane == 0) A.top[entry + g] = top;
            } else if (lane == 0) atomicMax(A.peak + entry + g, ordered(top));
        }
        const float x = lanes_log(all);
        if (lane == 0) sW[w] = x;
        __syncthreads();
        if (w) return;
        Acc s; s.clear(); s.add(lane < WARPS ? sW[lane] : NEG);
        const float y = lanes_log(s);
        if (lane == 0) { if (A.blocks == 1) { A.total[r] = y; if (A.ln) A.ln[sP[16]] = y * LN2; } else A.part[(long)r * A.blocks + part] = y; }
    }
};
// ... and where they were several: the vectors' exponentials, where their latents were shared, and the sum of what they were
__device__ __forceinline__ void close(const SweepArgs& A, int r, int part, int tid) {
    const int lane = tid & 31, w = tid >> 5, k0 = part % A.across * A.wide, k = 4 * lane, g0 = part / A.across * A.share;
    const int4* const h = reinterpret_cast<const int4*>(A.asked + (long)r * A.aseg);
    const int4 a = __ldg(h), d = __ldg(h + 3), e = __ldg(h + 4);
    const int N = a.z, n = min(A.wide, N - k0);
    if (n > 0 && d.z >= 0 && A.across > 1) {
        const long at = (long)((unsigned long long)(unsigned)d.x | (unsigned long long)(unsigned)d.y << 32) + k0 + k;
        for (int g = g0 + w; g < min(e.y, g0 + A.share); g += WARPS) {
            const float4 x = k < n ? load4(A.logs + at + (long)g * N) : all4(NEG);
            const float top = unordered(*const_cast<const volatile int*>(A.peak + d.z + g));
            if (k < n) store4(A.vec + at + (long)g * N, amount4(x, top));
            if (k0 + lane == 0) A.top[d.z + g] = top;
        }
    }
    if (part || w) return;
    Acc s; s.clear();
    for (int i = lane; i < A.blocks; i += 32) if (i % A.across * A.wide < N) s.add(*const_cast<const volatile float*>(A.part + (long)r * A.blocks + i));
    const float y = lanes_log(s);
    if (lane == 0) { A.total[r] = y; if (A.ln) A.ln[e.x] = y * LN2; }
}

template <bool SOLO, int J> __global__ void __launch_bounds__(NT) pf_sweep_kernel(const SweepArgs A) {         // CTA: a team's, then of the targets, which all take turns with
    extern __shared__ __align__(16) float raw[];
    auto grid = cooperative_groups::this_grid();
    const int tid = threadIdx.x, me = blockIdx.x;
    if (A.across > 1) for (long e = (long)me * NT + tid; e < A.entries; e += (long)A.G * NT) A.peak[e] = ordered(LOW);
    int waits = SOLO ? 0 : A.steps;                                      // (the grid's, which every CTA takes part in)
    for (int c = me; c < A.teams * A.T; c += A.G) {                      // (of teams of one there may be more than CTAs)
        Walker<SOLO, J> s(A, raw, tid, c / A.T, c % A.T);
        fetch(A.told + (long)s.team * A.seg, A.seg, tid, s.sP);
        __syncthreads();
        s.walk(grid);
        if constexpr (!SOLO) { waits -= s.sP[0]; break; }
        __syncthreads();
    }
    for (; waits > 0; waits--) grid.sync();
    if (!A.targets) return;
    __syncthreads();
    bool wait = A.teams || A.blocks > 1;
    const int turn = me - A.teams * A.T % A.G, mine = turn < 0 ? turn + A.G : turn;                                // (those that walk after the others, which are ready before them)
    for (int k = mine; wait || k < A.targets * A.blocks; k += A.G) {
        if (k >= A.targets * A.blocks) { grid.sync(); break; }
        Answer_<false> a(A, raw, k / A.blocks, k % A.blocks, tid);
        if (wait) grid.sync(); else __syncthreads();
        wait = false;
        a.make();
        __syncthreads();
    }
    if (A.blocks == 1) return;
    grid.sync();
    for (int k = mine; k < A.targets * A.blocks; k += A.G) close(A, k / A.blocks, k % A.blocks, tid);
}

// A sum's parameters as a matrix [children][nodes] (`up`), or [nodes][children], or their logs; 0 where there is no edge
struct MatrixArgs {
    const float* theta; const int* first; float* out; int blocks, lb, lc, M, N; bool up, logs;
    dim3 grid() const { return dim3(((up ? M : N) + NT - 1) / NT, ((up ? N : M) + 7) / 8); }
};
constexpr int TOGETHER = 32;             // tables that a launch makes, at most: it is told each of them itself
template <class A, int T> struct Several { A of[T]; };
template <int T> __global__ void __launch_bounds__(NT) pf_matrix_kernel(const __grid_constant__ Several<MatrixArgs, T> S) {                // CTA (NT of the second, eight of the first, table)
    const MatrixArgs& A = S.of[blockIdx.z];
    const int in = A.up ? A.N : A.M, out = A.up ? A.M : A.N, o = NT * blockIdx.x + threadIdx.x;
    if (o >= out) return;
    for (int k = 8 * blockIdx.y; k < min(in, 8 * (int)blockIdx.y + 8); k++) {
        const int i = A.up ? o : k, j = A.up ? k : o, f = __ldg(A.first + (long)(i >> A.lb) * A.blocks + (j >> A.lc));
        const float x = f < 0 ? 0.f : __ldg(A.theta + f + ((long)(j & ((1 << A.lc) - 1)) << A.lb) + (i & ((1 << A.lb) - 1)));
        A.out[(long)k * out + o] = A.logs ? logp(x) : x;
    }
}

// GATED, of many latents: what a node's parameters add up to by gate of its children, [gates][M], whatever the gates are; and the least of every tile of nodes, log2 [gates][tiles]: of a table, for all sums that have it
struct PartsArgs { const int* first; const float* theta; float* out; float* least; int blocks, lb, lc, M, N, lgc, tiles; };
__global__ void __launch_bounds__(NT) pf_parts_kernel(const PartsArgs A) {                                     // CTA (NORMED nodes, a gate)
    __shared__ float sL[WARPS]; static_assert(NT == NORMED);
    const int tid = threadIdx.x, i = NORMED * blockIdx.x + tid, g = blockIdx.y; float least = __builtin_inff(), s = 0.f;
    if (i < A.M) for (int j = g << A.lgc; j < min(g + 1 << A.lgc, A.N); j += 8) {
        float q[8];
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int k = j + u, f = k < A.N ? __ldg(A.first + (long)(i >> A.lb) * A.blocks + (k >> A.lc)) : -1;
            q[u] = f < 0 ? 0.f : __ldg(A.theta + f + ((long)(k & ((1 << A.lc) - 1)) << A.lb) + (i & ((1 << A.lb) - 1)));
        }
#pragma unroll
        for (int u = 0; u < 8; u++) { s += q[u]; if (q[u] > 0.f) least = fminf(least, q[u]); }
    }
    if (i < A.M) A.out[(long)g * A.M + i] = s;
    const float x = -wmax(-least);
    if ((tid & 31) == 0) sL[tid >> 5] = x;
    __syncthreads();
    if (tid >= 32) return;
    const float z = -wmax(tid < WARPS ? -sL[tid] : NEG);
    if (tid == 0) A.least[(long)g * A.tiles + blockIdx.x] = logp(z);
}

// GATED: a level's sum and its gates [nodes' gates][children's] of a sample, as the host tells them (first: the addresses of its blocks' parameters; on: whether it has any; parts, least: PARTS', or none)
struct NormLevel { const int* first; long long cell; const float* parts; const float* least; int M, N, lb, lc, blocks, grid, lgn, lgc, on, pad; };
struct NormArgs { const NormLevel* levels; const float* theta; const float* gates; float* open; float* norm; float* root; long long cells; int K, stride; };
// Of level l's sum under sample b's gates: these relative to the largest of their node's, log2 (`open`, as the gates lie); what a node's parameters times those add up to, log2 [b][l][K] (0 of a node
// that has none), then the least parameter of every tile of nodes, log2; of the root's sum what each child is worth [b][K]
__global__ void __launch_bounds__(NT) pf_norms_kernel(const NormArgs A) {                                      // CTA (NORMED nodes, level, sample)
    extern __shared__ __align__(16) float raw[];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, l = blockIdx.y; const NormLevel v = A.levels[l];
    if (l ? (int)blockIdx.x * NORMED >= v.M || !v.on : blockIdx.x > 0) return;
    const long at = (long)blockIdx.z * A.cells + v.cell; const float* const gate = v.on ? A.gates + at : nullptr;
    auto parameter = [&](int i, int j) {
        const int f = __ldg(v.first + (long)(i >> v.lb) * v.blocks + (j >> v.lc));
        return f < 0 ? 0.f : __ldg(A.theta + f + ((long)(j & ((1 << v.lc) - 1)) << v.lb) + (i & ((1 << v.lb) - 1)));
    };
    auto relative = [&](float x, float m) { return m == NEG ? NEG : (x - m) * LOG2E; };
    // the largest gate of a node
    auto largest = [&](const float* row, int first, int step) {
        float m = NEG;
        for (int g = first; g < v.grid; g += 8 * step) {
            float x[8];
#pragma unroll
            for (int u = 0; u < 8; u++) x[u] = g + u * step < v.grid ? __ldg(row + g + u * step) : NEG;
#pragma unroll
            for (int u = 0; u < 8; u++) m = fmaxf(m, x[u]);
        }
        return m;
    };
    static_assert(NT == NORMED);
    if (!l) {
        const float m = gate ? wmax(largest(gate, tid, NT)) : 0.f;
        if (lane == 0) raw[w] = m;
        __syncthreads();
        const float all = wmax(lane < WARPS ? raw[lane] : NEG);
        __syncthreads();
        Acc a; a.clear();
        for (int j = tid; j < v.N; j += NT) a.add(raw[WARPS + j] = logp(parameter(0, j)) + (gate ? relative(__ldg(gate + (j >> v.lgc)), all) : 0.f));
        const float x = lanes_log(a);
        if (lane == 0) raw[w] = x;
        __syncthreads();
        a.clear(); a.add(lane < WARPS ? raw[lane] : NEG);
        const float whole = lanes_log(a), z = v.on && whole > NEG ? whole : 0.f;
        for (int j = tid; j < v.N; j += NT) A.root[(long)blockIdx.z * A.K + j] = raw[WARPS + j] - z;
        return;
    }
    const int i = NORMED * blockIdx.x + tid, size = min(1 << v.lgn, NORMED), node = i >> v.lgn; const bool mine = i < v.M; const float* const row = gate + (long)node * v.grid;
    const float m = mine ? largest(row, 0, 1) : NEG;
    if (mine && node << v.lgn >= NORMED * (int)blockIdx.x) for (int g = i & (size - 1); g < v.grid; g += size) A.open[at + (long)node * v.grid + g] = relative(__ldg(row + g), m);              // (its nodes' together)
    Acc a; a.clear(); float least = __builtin_inff();
    if (v.parts && mine) for (int g = 0; g < v.grid; g += 8) {           // (a gate's parameters together)
        float x[8], q[8];
#pragma unroll
        for (int u = 0; u < 8; u++) { const bool on = g + u < v.grid; q[u] = on ? __ldg(v.parts + (long)(g + u) * v.M + i) : 0.f; x[u] = on ? relative(__ldg(row + g + u), m) : NEG; }
#pragma unroll
        for (int u = 0; u < 8; u++) a.add(logp(q[u]) + x[u]);
    }
    if (!v.parts && mine) for (int j = 0; j < v.N; j += 8) {
        float x[8], q[8];
#pragma unroll
        for (int u = 0; u < 8; u++) { const bool on = j + u < v.N; q[u] = on ? parameter(i, j + u) : 0.f; x[u] = on ? relative(__ldg(row + ((j + u) >> v.lgc)), m) : NEG; }
#pragma unroll
        for (int u = 0; u < 8; u++) { a.add(logp(q[u]) + x[u]); if (q[u] > 0.f) least = fminf(least, q[u]); }
    }
    float* const to = A.norm + ((long)blockIdx.z * A.stride) + (long)l * (A.K + NORMS);
    const float y = a.log();
    if (mine) to[i] = y > NEG ? y : 0.f;
    if (v.parts) {
        const int tiles = (v.M + NORMED - 1) / NORMED; float z = __builtin_inff();
        for (int g = tid; tid < 32 && g < v.grid; g += 32) z = fminf(z, __ldg(v.least + (long)g * tiles + blockIdx.x));
        z = -wmax(-z);
        if (tid == 0) to[A.K + blockIdx.x] = z;
        return;
    }
    const float x = -wmax(-least);
    if (lane == 0) raw[w] = x;
    __syncthreads();
    if (w) return;
    const float z = -wmax(lane < WARPS ? -raw[lane] : NEG);
    if (lane == 0) to[A.K + blockIdx.x] = logp(z);
}

// The masses of sets k of classes under the latents: `items` [ptr[k] .. ptr[k + 1]) its classes, a column of the class masses, natural logs, or -1 - an only token
struct SetsArgs {
    const float* table; const long long* rows; const int* ptr; const int* items; const float* probs; float* out; long long pid, step; int N, columns, sets;
    dim3 grid() const { return dim3((N + NT - 1) / NT, sets); }
};
template <int T> __global__ void __launch_bounds__(NT) pf_sets_kernel(const __grid_constant__ Several<SetsArgs, T> S) {                    // CTA (NT latents, set, table)
    const SetsArgs& A = S.of[blockIdx.z];
    const int j = NT * blockIdx.x + threadIdx.x, k = blockIdx.y;
    if (j >= A.N) return;
    const long long row = __ldg(A.rows + j) * A.columns, at = A.pid + j * A.step;
    const int e0 = __ldg(A.ptr + k), e1 = __ldg(A.ptr + k + 1);
    Acc a; a.clear();
    for (int e = e0; e < e1; e += 8) {
        int x[8]; float v[8];
#pragma unroll
        for (int u = 0; u < 8; u++) x[u] = e + u < e1 ? __ldg(A.items + e + u) : 0;
#pragma unroll
        for (int u = 0; u < 8; u++) v[u] = e + u < e1 ? x[u] >= 0 ? __ldg(A.table + row + x[u]) : __ldg(A.probs + at - 1 - x[u]) : 0.f;
#pragma unroll
        for (int u = 0; u < 8; u++) if (e + u < e1) a.add(x[u] >= 0 ? v[u] * LOG2E : logp(v[u]));
    }
    A.out[(long)k * A.N + j] = a.log();
}

// -------------------------------------------------------------------------------------------------

using Mask = std::array<uint64_t, WORDS>;                                // a set of columns
inline bool holds(const Mask& m, int q) { return m[q >> 6] >> (q & 63) & 1; }
inline void put(Mask& m, int q) { m[q >> 6] |= 1ull << (q & 63); }
inline int count(const Mask& m) { int k = 0; for (uint64_t x : m) k += __builtin_popcountll(x); return k; }
inline int before(const Mask& m, int q) { int k = __builtin_popcountll(m[q >> 6] & ((1ull << (q & 63)) - 1)); for (int i = 0; i < q >> 6; i++) k += __builtin_popcountll(m[i]); return k; }
inline bool within(const Mask& a, const Mask& b) { for (int k = 0; k < WORDS; k++) if (a[k] & ~b[k]) return false; return true; }
inline bool meet(const Mask& a, const Mask& b) { for (int k = 0; k < WORDS; k++) if (a[k] & b[k]) return true; return false; }
template <class F> inline void each(const Mask& m, F f) { for (int k = 0; k < WORDS; k++) for (uint64_t x = m[k]; x; x &= x - 1) f(64 * k + __builtin_ctzll(x)); }
inline void tell(int* to, const void* p) { const auto x = reinterpret_cast<uint64_t>(p); to[0] = (int)(uint32_t)x; to[1] = (int)(uint32_t)(x >> 32); }

// Tables on their way to the device, in one copy the host does not wait for (its source, ordinary memory, is read before the call returns): each `add` names a tensor and what it is to hold, which stays
// until `send`, 16 bytes into the copy
struct Parcel {
    std::vector<std::pair<torch::Tensor*, torch::Tensor>> parts;
    void add(torch::Tensor& to, const torch::Tensor& from) { parts.emplace_back(&to, from.contiguous()); }
    template <class T> void add(torch::Tensor& to, std::vector<T>& from) {
        static_assert(sizeof(T) == 4 || sizeof(T) == 2); parts.emplace_back(&to, torch::from_blob(from.data(), {(int64_t)from.size()}, sizeof(T) == 4 ? torch::kInt : torch::kShort));
    }
    void send(torch::Device dev) {
        int64_t size = 0; std::vector<int64_t> at;
        for (const auto& [to, from] : parts) { at.push_back(size); size += ((int64_t)from.nbytes() + 15) & ~15ll; }
        const torch::Tensor host = torch::empty({size}, torch::kByte);
        for (size_t i = 0; i < parts.size(); i++) if (parts[i].second.nbytes()) std::memcpy(host.data_ptr<uint8_t>() + at[i], parts[i].second.const_data_ptr(), parts[i].second.nbytes());
        const torch::Tensor there = host.to(dev, torch::kByte, true);
        for (size_t i = 0; i < parts.size(); i++) *parts[i].first = there.narrow(0, at[i], parts[i].second.nbytes()).view(parts[i].second.scalar_type());
        parts.clear();
    }
};

constexpr size_t PATHS = 1 << 12;        // columns of which a session remembers what they lead to, before it forgets them all
// An automaton of few columns, by the columns of its boundaries (`..queries.prefix.by_columns`)
struct Columns {
    int n, W, C, signs, sets;
    std::vector<int64_t> at, back;                                       // the first step of every column of boundary t, and the first into every one of t + 1 [n][W + 1]; a variable may share those of the one before
    std::vector<int> out, in;                                            // those: the other column << 16 | the set of classes that takes it
    std::vector<Mask> every, onward, after;                              // the columns of a boundary, and those that some string is accepted from [n + 1]; the next ones of a column [n][W]
    std::vector<short> jump; std::vector<int> sign, set_ptr, set_items;  // the next column by a sign [n][signs][W] (-1: none); a class's sign [C]; the classes of the sets, then of the signs, as SETS reads them
    torch::Tensor d_jump, d_sign, d_ptr, d_items;                        // on the device
    mutable torch::Tensor d_first, d_steps, d_order; mutable std::vector<int> longest;      // ... and the steps as `FreeT` has them: `at`, `out` and `most_steps_first`; the most of a column, by variable (made when first asked for)
    int columns(int t) const { int k = 0; each(every[t], [&](int q) { k = q + 1; }); return k; }                                // how many a boundary has
    const short* leads(int t, int k) const { return jump.data() + ((int64_t)t * signs + sign[k]) * W; }
    Columns() = default;                                                 // (one that says it otherwise: `wide.cuh`)

    // columns int64 [n][W + 1], steps int32, jump int16 [n][signs][W], sign int16 [C], ptr int32 [sets + signs + 1], items int32; on the host
    Columns(const torch::Tensor& columns, const torch::Tensor& steps, const torch::Tensor& jumps, const torch::Tensor& signs_of, const torch::Tensor& ptr, const torch::Tensor& items, torch::Device dev)
        : n(columns.size(0)), W(columns.size(1) - 1), C(signs_of.numel()), signs(jumps.size(1)), sets(ptr.numel() - 1 - signs) {
        auto copy = [](auto& to, const torch::Tensor& t) { using T = typename std::decay_t<decltype(to)>::value_type; to.assign(t.data_ptr<T>(), t.data_ptr<T>() + t.numel()); };
        copy(at, columns); copy(out, steps); copy(jump, jumps); copy(set_ptr, ptr); copy(set_items, items);
        const short* const g = signs_of.data_ptr<short>(); sign.assign(g, g + C);
        every.assign(n + 1, Mask{}); after.assign((int64_t)n * W, Mask{});
        back.assign((int64_t)n * (W + 1), 0); in.resize(out.size());
        for (int q = 0; q < W; q++) if (n && at[q + 1] > at[q]) put(every[0], q);                    // (of strings from one state: its column)
        std::vector<int64_t> size(W + 1);
        int64_t from = 0;
        for (int t = 0; t < n; t++) {
            std::fill(size.begin(), size.end(), 0);
            const int64_t* const a = at.data() + (int64_t)t * (W + 1); int64_t* const b = back.data() + (int64_t)t * (W + 1);
            if (t && a[0] == a[-(W + 1)] && a[W] == a[-1]) {             // (the steps of the variable before: `..queries.automaton.column_steps`)
                std::copy(b - (W + 1), b, b); std::copy(&after[(int64_t)(t - 1) * W], &after[(int64_t)t * W], &after[(int64_t)t * W]); every[t + 1] = every[t];
                continue;
            }
            for (int q = 0; q < W; q++) for (int64_t e = a[q]; e < a[q + 1]; e++) { const int to = out[e] >> 16; put(after[(int64_t)t * W + q], to); put(every[t + 1], to); size[to]++; }
            b[0] = from;
            for (int q = 0; q < W; q++) b[q + 1] = b[q] + size[q];
            std::copy(b, b + W + 1, size.begin());
            for (int q = 0; q < W; q++) for (int64_t e = a[q]; e < a[q + 1]; e++) in[size[out[e] >> 16]++] = q << 16 | (out[e] & 0xffff);
            from = b[W];
        }
        onward = every;
        for (int t = n - 1; t >= 0; t--) each(every[t], [&](int q) { if (!meet(after[(int64_t)t * W + q], onward[t + 1])) onward[t][q >> 6] &= ~(1ull << (q & 63)); });
        Parcel p; p.add(d_jump, jumps.reshape(-1)); p.add(d_sign, signs_of); p.add(d_ptr, ptr); p.add(d_items, items); p.send(dev);
    }
};

struct Drawer; struct Evidence;                                          // (`draws.cuh`; `evidence.cuh`)
#if PJ_DRAWS
void have_rows(Drawer& d, const std::vector<int>& groups);              // what it goes by to the tokens of some groups of variables, there from here on
bool has_rows(const Drawer& d);                                          // ... whether it has that of all
#endif
// A session's questions of any kind: what stands above and below the latents under the last one's evidence
struct Sweep {
    std::shared_ptr<const Chain> c; std::shared_ptr<const Columns> a;
    torch::Tensor values, free, root;                                    // values: the samples' (`Rooms`), here those above and below, rows of K; free: with nothing observed [1, or, GATED, samples of gates of their own][n W + 1][K]
    Rooms rooms;                                                         // where they lie [above, below][n][B]
    // What the kernels read that is made from the parameters: a layer's distributions from one on, of so many latents: their sets' masses; a sum's parameters, up or down. Where a table is anybody may ask; what it holds is
    // there from when a question said that it reads it (`have`, `matrix`), all that are missing then made in a launch (`lay`)
    struct Table1 { torch::Tensor at; bool there = false; int asked = 0; };
    std::map<std::array<int64_t, 3>, Table1> sets; std::map<std::pair<const int*, bool>, Table1> matrices;
    std::vector<std::pair<Table1*, MatrixArgs>> to_lay; int asking = 0, missing = -1;                       // (missing: how many tables of sets are not there; -1: not counted yet)
    std::vector<int64_t> held; std::vector<Mask> over, under;            // the tokens [B][n] (-1: missing) the values are of; the columns they are there for [B][n + 1]
    int64_t B = 0; int high = 0, low = 0, freed = 0;                     // above: up to level `high`; below: from `low` on, as far as something is observed; free: from `freed` on
    bool once = false;                                                   // whether nobody asks again: nothing is noted of what an answer leaves
    // of the last question's samples `seen` [B][n]: the columns that their first tokens lead to, up to boundary `reached`, and those of them that lead on by all that is observed (none past it) [B][n + 1]
    std::vector<int64_t> seen; std::vector<Mask> ahead, live; int reached = 0;
    std::unordered_map<int, int> path_of; std::vector<Mask> paths;       // what a column of a boundary, `path_of` its number, leads to with nothing observed after it [some][n + 1]
    std::vector<int> words;                                              // what the last question's kernels were told
    std::vector<std::array<int, 6>> launched;                            // its launches: a CTA's latents (0: the whole team's), rows at once, whether it keeps the weights; the teams, the CTAs, those of a target
    // the session's: the parameters, those of the input layers, the class masses, natural logs; by group of variables (`group`) their latents' rows of these; the most numbers a level's sum may
    // multiply, the bytes a question's values may take, and what `Walk::ask` says of `most`
    torch::Tensor theta; std::vector<torch::Tensor> probs; torch::Tensor masses; std::vector<torch::Tensor> rows_of; std::vector<int> group; double large = 0, most = 0, room = 0;
    // GATED: the gates [samples, or 1: all theirs][cells], natural logs; the levels that have some; NORMS' [samples][cells] and [samples][n][K + NORMS] (the root's go to `root` [samples][K])
    torch::Tensor gates, open, norm; std::vector<bool> on;
    void gate(torch::Tensor gates1, std::vector<bool> on1) { gates = std::move(gates1); on = std::move(on1); }
    void bind(torch::Tensor theta1, std::vector<torch::Tensor> probs1, torch::Tensor masses1, std::vector<torch::Tensor> rows1, std::vector<int> group1, double large1, double most1, double room1) {
        theta = std::move(theta1); probs = std::move(probs1); masses = std::move(masses1); rows_of = std::move(rows1); group = std::move(group1); large = large1; most = most1; room = room1;
    }
    void limit(double large1, double room1) { large = large1; room = room1; }
    std::shared_ptr<Drawer> drawer;                                      // what it keeps to draw strings with
    // Of one row whose tokens are weighed, and what it observes, as a circuit with nothing observed (`weighed.cuh`): `told` its variables' sets' masses, each from told_at[t] on. After `bind`, by which a variable is a group of its own; norm: log Z by
    // row of the masses (none: 0); logw: log w [rows][tokens], or of the tokens `ids`, a variable's row of these (-1: none); alone: the only tokens' [rows][..]; given: the classes and the tokens observed (-1: missing), their log w [n], and by
    // variable whether over Z; lists: ptr, slots, the only tokens, the tiles of tokens, every stored class's {first, how many}, every token's stored class: int32, on the device
    torch::Tensor told; std::vector<int64_t> told_at; int64_t told_apart = 0;                                                                // (.. how far on the next row's are, where there are several's: EVIDENCE)
    void weigh(const torch::Tensor& norm, const torch::Tensor& logw, const torch::Tensor& ids, const std::vector<int64_t>& row, const torch::Tensor& alone, const std::vector<int>& given, const std::vector<int>& tokens,
               const torch::Tensor& given_w, const std::vector<bool>& over, const std::vector<torch::Tensor>& lists);
    // EVIDENCE: a session's weights of its tokens, after `bind` (`masses`: the classes' under them). norm: log Z by row of the masses; row_of [rows of weights, or 1: all rows'][latents]: the variables' latents' rows of these, less: their log Z, log2;
    // logw [..][width], ids as there; weights [rows][n]: which row of these (-1: none); alone [..][only tokens]; over: by variable whether an observed token's is over Z; lists: as there
    void weigh_all(const torch::Tensor& norm, const torch::Tensor& row_of, const torch::Tensor& less, const torch::Tensor& logw, const torch::Tensor& ids, const std::vector<int64_t>& weights, const torch::Tensor& alone, const std::vector<bool>& over,
                   const std::vector<torch::Tensor>& lists);
    std::shared_ptr<Evidence> evidence;
    // ... or, of a session whose tokens at a variable are slots of a sample's own, what these are, and its sums' weights in place of gates (`slots.cuh`)
    void by_slots(const std::vector<torch::Tensor>& of_sums, const torch::Tensor& masses1, const std::vector<torch::Tensor>& of_slots, int K); bool of_slots() const;
    torch::Tensor slot_rows(const std::vector<std::pair<int64_t, int>>& targets, const float* logs, const int* row, const short* map, const float* total, const int* place, const long long* from, const torch::Tensor& cand);
    int64_t weighed_rows() const; int64_t weighed() const { if constexpr (EVIDENCE) return weighed_rows(); return 1; } bool names_tokens() const; void room_for_given(int64_t rows, int64_t K); void give(const std::vector<int64_t>& x); const float* given_at(int t, int64_t b) const; const float* less_at(int t, int64_t b) const;
    int64_t names_from(int t, int64_t b) const; const torch::Tensor& names() const;
    void draw_by_weight(Drawer& d) const;
    torch::Tensor by_weight(torch::Tensor out, const std::vector<std::pair<int64_t, int>>& targets, const int* place, const long long* from, const torch::Tensor& cand, bool spread);
    void forget() { drawer.reset(); evidence.reset(); told_apart = 0; told = torch::Tensor(); values = free = root = torch::Tensor(); rooms.clear(0); theta = masses = gates = open = norm = torch::Tensor(); probs.clear(); rows_of.clear(); sets.clear(); matrices.clear(); to_lay.clear(); missing = -1; held.clear(); seen.clear(); B = 0; }

    // the samples' values go: what follows from the parameters alone stays
    void rest() { values = torch::Tensor(); rooms.clear(0); B = 0; held.clear(); seen.clear(); }
    // Of an automaton whose strings may begin at any state: at which column of the first boundary every row's do (-1: none is accepted), or one for all (none: at column 0). What stands above the latents is of that
    std::vector<int> first_column;
    int first_of(int64_t b) const { return first_column.empty() ? 0 : first_column[first_column.size() > 1 ? b : 0]; }
    void begin_at(std::vector<int> columns) { if (columns == first_column) return; first_column = std::move(columns); seen.clear(); high = 0; }
    // Of samples [B][n] (int64), which of their variables are missing, and which are asked for (bool; undefined: only p(evidence, constraint)); on the host: (p(evidence, constraint) by sample,
    // or by row, natural logs, if `whole`; natural log conditionals of the tokens of every variable asked for [rows][V], a sample's after another's, or of `cand` [B][n][k] there; what
    // `Walk::ask` says comes in place of them), or none, where it is too large, or asks for what is observed. tokens: the tokens' probabilities by group [V][N]
    using Answer = std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>;
    std::optional<Answer> answer(const torch::Tensor& data, const torch::Tensor& missing, const torch::Tensor& asked, const std::vector<torch::Tensor>& tokens, torch::Tensor cand, bool whole);
    // Strings [rows * each][n] (int64, on the device), `each` of a row of the evidence: its variables that are missing and `wanted` (bool [rows][n], on the host) drawn together from p(. | what it observes, constraint), the others
    // summed over and `mask`; a row that no string goes on from: as it is given. key: of the random numbers. None: as `answer`
    std::optional<torch::Tensor> draw(const torch::Tensor& data, const torch::Tensor& missing, const torch::Tensor& wanted, int64_t each, uint64_t key, int64_t mask);
    Drawer& drawing();

    at::TensorOptions f32() const { return theta.options().dtype(torch::kFloat); }
    MatrixArgs matrix_args(int l, bool up, bool logs, float* out) const {
        const Level& v = c->levels[l];
        return {rd<float>(theta), rd<int>(v.first), out, (int)v.first.size(1), __builtin_ctz(v.block), __builtin_ctz(v.ch_block), v.M, v.N, up, logs};
    }
    // what the root's children are worth, log2 [N], to `out`
    void root_to(float* out) const { const Level& v = c->levels[0]; launch(pf_matrix_kernel<1>, 0, dim3((v.N + NT - 1) / NT, 1), Several<MatrixArgs, 1>{{matrix_args(0, false, true, out)}}); }
    // `all` tables of a kind, on the grids they are made on: TOGETHER a launch
    template <class A, class One, class Many> static void launch_all(One one, Many many, const std::vector<A>& all) {
        for (size_t i = 0; i < all.size(); i += TOGETHER) {
            if (all.size() - i == 1) { launch(one, 0, all[i].grid(), Several<A, 1>{{all[i]}}); return; }
            Several<A, TOGETHER> s{}; dim3 g(1, 1, (unsigned)std::min<size_t>(all.size() - i, TOGETHER));
            for (size_t k = 0; k < g.z; k++) { s.of[k] = all[i + k]; const dim3 x = all[i + k].grid(); g.x = std::max(g.x, x.x); g.y = std::max(g.y, x.y); }
            launch(many, 0, g, s);
        }
    }
    // level l's parameters by [what is summed][what for]: where they are; `read`: a launch to come reads them (`lay` before it)
    const float* matrix(int l, bool up, bool read = true) {
        const Level& v = c->levels[l];
        if (up && v.first.numel() == 1) return rd<float>(theta) + v.start;                           // (as they are)
        Table1& m = matrices[{rd<int>(v.first), up}];
        if (!m.at.defined()) m.at = torch::empty({(int64_t)(up ? v.N : v.M), (int64_t)(up ? v.M : v.N)}, f32());
        if (read && !m.there && !m.asked) { m.asked = 1; to_lay.push_back({&m, matrix_args(l, up, false, m.at.data_ptr<float>())}); }
        return rd<float>(m.at);
    }
    static constexpr double AHEAD = 1 << 22;                             // numbers of matrices that are made at once, those nobody asked for yet among them: the next questions will (some 5 us)
    void lay() {
        if (to_lay.empty()) return;
        double many = 0; bool ways[2] = {false, false};
        for (const auto& [m, args] : to_lay) { many += (double)args.M * args.N; ways[args.up] = true; }
        for (int l = 1; l < c->n; l++) for (bool up : {false, true}) {
            const double more = (double)c->levels[l].M * c->levels[l].N;
            if (ways[up] && many + more <= AHEAD) { const size_t had = to_lay.size(); matrix(l, up); if (to_lay.size() > had) many += more; }
        }
        std::vector<MatrixArgs> all;
        for (const auto& [m, args] : to_lay) all.push_back(args);
        launch_all(pf_matrix_kernel<1>, pf_matrix_kernel<TOGETHER>, all);
        for (const auto& [m, args] : to_lay) m->there = true;
        to_lay.clear();
    }
    // GATED: `open`, `norm` and `root`
    void norms(int K) {
        if (norm.defined()) return;                                      // (told: `by_slots`)
        const Chain& h = *c; const int n = h.n; const int64_t B = gates.size(0), stride = (int64_t)n * (K + NORMS); int most = 1;
        std::vector<NormLevel> told(n); std::map<std::pair<const int*, int>, std::pair<torch::Tensor, torch::Tensor>> parts;                    // (by table, and the children of a gate)
        for (int l = 0; l < n; l++) {
            const Level& v = h.levels[l];
            told[l] = {rd<int>(v.first), v.cell, nullptr, nullptr, v.M, v.N, __builtin_ctz(v.block), __builtin_ctz(v.ch_block), (int)v.first.size(1), v.grid, v.lgn, v.lgc, on[l], 0};
            if (!l || !on[l]) continue;
            most = std::max(most, v.M);
            if (v.N < PARTS_FROM || v.lgc < 3) continue;
            auto& [sum, least] = parts[{told[l].first, v.lgc}];
            if (!sum.defined()) {
                const int tiles = (v.M + NORMED - 1) / NORMED; sum = torch::empty({(int64_t)v.grid, (int64_t)v.M}, f32()); least = torch::empty({(int64_t)v.grid, (int64_t)tiles}, f32());
                launch(pf_parts_kernel, 0, dim3(tiles, v.grid), PartsArgs{told[l].first, rd<float>(theta), sum.data_ptr<float>(), least.data_ptr<float>(), told[l].blocks, told[l].lb, told[l].lc, v.M, v.N, v.lgc, tiles});
            }
            told[l].parts = rd<float>(sum); told[l].least = rd<float>(least);
        }
        const int64_t head = (sizeof(NormLevel) * n + 255) / 256 * 64;
        const torch::Tensor levels = torch::empty({head}, f32());
        TORCH_CHECK(cudaMemcpyAsync(levels.data_ptr<float>(), told.data(), sizeof(NormLevel) * n, cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream()) == cudaSuccess, "a sweep's gates");
        open = torch::empty_like(gates); norm = torch::empty({B, stride}, f32()); root = torch::empty({B, (int64_t)K}, f32());
        launch(pf_norms_kernel, 4 * (WARPS + K), dim3((most + NORMED - 1) / NORMED, n, B), NormArgs{reinterpret_cast<const NormLevel*>(levels.data_ptr<float>()), rd<float>(theta), rd<float>(gates), open.data_ptr<float>(), norm.data_ptr<float>(),
                                                                                                    root.data_ptr<float>(), (long long)gates.size(1), K, (int)stride});
    }
    Table1& sets_of(int t) {
        const Level& v = c->levels[t]; Table1& m = sets[{v.layer, v.at, v.N}];
        if (!m.at.defined()) m.at = torch::empty({(int64_t)a->sets + a->signs, (int64_t)v.N}, f32());
        return m;
    }
    // the masses of the class sets, and of the signs, under the latents of variable t [sets + signs][N]: where they are, whoever reads them says so (`have`; their latents' rows of `masses` are there then)
    const float* masses_of(int t, int64_t b = 0) { return told.defined() ? rd<float>(told) + b * told_apart + told_at[t] : rd<float>(sets_of(t).at); }
    // ... those of the variables `ts`, and what else the launches to come read: there from here on
    void have(const std::vector<int>& ts) {
        lay();
        if (told.defined()) return;
        std::vector<Table1*> tables; std::vector<SetsArgs> all; const int now = ++asking;
        if (missing < 0) { for (int t = 0; t < c->n; t++) sets_of(t); missing = sets.size(); }
        for (int t : ts) {
            if (!missing) break;
            Table1& m = sets_of(t); const Level& v = c->levels[t];
            if (m.there || m.asked == now) continue;
            m.asked = now; tables.push_back(&m);
            all.push_back({rd<float>(masses), reinterpret_cast<const long long*>(rd<int64_t>(rows_of[group[t]])), rd<int>(a->d_ptr), rd<int>(a->d_items), rd<float>(probs[v.layer]), m.at.data_ptr<float>(), v.at, v.step, v.N, (int)masses.size(1),
                           a->sets + a->signs});
        }
        launch_all(pf_sets_kernel<1>, pf_sets_kernel<TOGETHER>, all);
        for (Table1* m : tables) m->there = true;
        missing -= tables.size();
#if PJ_DRAWS
        if (drawer) { std::vector<int> groups; for (int t : ts) groups.push_back(group[t]); have_rows(*drawer, groups); }
#endif
    }
    // ... what question q reads: nothing that is not there, most often
    template <class Q> void have(const Q& q) {
        if constexpr (EVIDENCE) if (evidence) give(q.x);
        bool all = told.defined() || !missing;
#if PJ_DRAWS
        all = all && (told.defined() || !drawer || has_rows(*drawer));
#endif
        if (all) lay(); else have(q.lacking());
    }
};

using SweepKernel = void (*)(SweepArgs);
#if PJ_CIRCUITS || PJ_WIDE
SweepKernel sweep_kernel(bool, int) { return nullptr; }                  // (none of these)
#else
SweepKernel sweep_kernel(bool solo, int J) { return solo ? pf_sweep_kernel<true, ALONE> : J == 16 ? pf_sweep_kernel<false, 16> : J == 32 ? pf_sweep_kernel<false, 32> : pf_sweep_kernel<false, 64>; }
#endif
int own_of(bool solo, int J, int R, int weights) { return solo ? Walker<true, ALONE>::own(R, weights) : J == 16 ? Walker<false, 16>::own(R, weights) : J == 32 ? Walker<false, 32>::own(R, weights) : Walker<false, 64>::own(R, weights); }
// the most CTAs of so much shared memory that run together (0: more than a CTA can have, or a device that does not run them so), the device's SMs
std::pair<int, int> room_for(const void* kernel, int smem) {
    static std::map<std::tuple<int, const void*, int>, std::pair<int, int>> known;
    int device = 0; cudaGetDevice(&device);
    auto [i, fresh] = known.emplace(std::tuple<int, const void*, int>{device, kernel, smem}, std::pair<int, int>{});
    if (fresh) {
        int each = 0, sms = 0, most = 0, together = 0;
        cudaDeviceGetAttribute(&together, cudaDevAttrCooperativeLaunch, device); cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device); cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
        if (together && smem <= most) {
            TORCH_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, most) == cudaSuccess, "a sweep's shared memory");
            TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&each, kernel, NT, smem) == cudaSuccess, "how many CTAs of a sweep fit");
        }
        i->second = {each * sms, sms};
    }
    return i->second;
}
int whole_kb(int bytes) { return (bytes + 1023) & ~1023; }
#if PJ_FREE
}  // namespace
#include "free.cuh"
namespace {
#endif

// One question of a session, from what it says to the kernels' launches
struct Question {
    Sweep& s; const Chain& h; const Columns& f; const int n, W; int K = 4;           // K: the most latents beside a variable
    int64_t B = 0, level = 0, level1 = 0;                                // the samples; the floats of a level's values, of one sample's
    std::vector<int64_t> x; std::vector<char> lacks;                     // their tokens [B][n], -1: missing; by variable whether some sample does not observe it
    std::vector<Mask> live;                                              // the columns that some string of a sample's evidence reaches and can still be accepted from [B][n + 1]
    int end = 0;                                                         // past the last variable any sample observes
    bool fits = false; int high = 0, low = 0, freed = 0;                 // what is there still: above up to level `high`, below from `low` on, free from `freed` on
    struct Target { int64_t b; int t, row; };                            // a sample, a variable, the row of the answer
    std::map<int, std::vector<Target>> targets; int R = 0, first = 0, last = 0;                      // by the group of their tokens' probabilities; how many, the first variable of them and the last
    const bool by_gates, by_weights, apart; const int64_t own;           // GATED: whether every sample has gates of its own; or weights of its tokens (EVIDENCE); one of these; the samples of which `free` is made: all of these, or one that stands for all
    int bottom = 0, need = 0;                                            // below is read from level `bottom` on, free from `need`
    float *above_at = nullptr, *below_at = nullptr, *free_at = nullptr;
    const float* root_of(int64_t b) const { return rd<float>(s.root) + (by_gates ? b * K : 0); }
    int64_t free_size() const { return n * level1 + K; }                 // (and what is below the last variable, 1, a row)
    float* free_of(int64_t b, int l) const { return free_at + (apart ? b * free_size() : 0) + l * level1; }

    Question(Sweep& s) : s(s), h(*s.c), f(*s.a), n(s.c->n), W(s.a->W), by_gates(GATED && s.gates.defined() && s.gates.size(0) > 1), by_weights(s.told_apart > 0), apart(by_gates || by_weights), own(by_gates ? s.gates.size(0) : by_weights ? s.weighed() : 1) { for (const Level& v : h.levels) K = std::max(K, v.N); }
    int64_t boundary(int l, int64_t b) const { return b * (n + 1) + l; }     // where `live`, `Sweep::over`, .. have it, of sample b
    Mask& at(int l, int64_t b) { return live[boundary(l, b)]; }
    // what a circuit of another shape (`regions.cuh`), or an automaton of many columns (`wide.cuh`), says of itself
    virtual ~Question() = default;
    virtual std::pair<int, int> room(bool solo, int J, int smem) const { return room_for(reinterpret_cast<const void*>(sweep_kernel(solo, J)), smem); }
    virtual bool all_columns() const { return false; }                   // whether it reads what is live at every boundary
    // what stands beside the target variable l of sample b, as a target is told it
    virtual void beside(std::array<int, HEAD>& d, int64_t b, int l) {
        tell(&d[4], l ? above_at + (int64_t)s.rooms.of[place_of(0, l, b)].at * K : root_of(b)); tell(&d[6], l + 1 == n ? nullptr : l + 1 < end ? below_at + (int64_t)s.rooms.of[place_of(1, l + 1, b)].at * K : free_of(b, l + 1));
    }

    // ---- what it says; false: it asks for nothing, or for what is observed
    bool read(const torch::Tensor& data, const torch::Tensor& missing, const torch::Tensor& asked) {
        B = data.size(0);
        auto host = [&](const torch::Tensor& t, at::ScalarType type) { TORCH_CHECK(t.device().is_cpu() && t.dim() == 2 && t.size(0) == B && t.size(1) == n, "a sweep's evidence"); return t.to(type).contiguous(); };
        const torch::Tensor data1 = host(data, torch::kLong), missing1 = host(missing, torch::kBool), asked1 = has(asked) ? host(asked, torch::kBool) : torch::Tensor();
        const int64_t* const tokens = data1.const_data_ptr<int64_t>(); const bool* const open = missing1.const_data_ptr<bool>();
        first = n; last = -1;
        if (has(asked)) {
            const bool* const asks = asked1.const_data_ptr<bool>();
            for (int64_t b = 0; b < B; b++) for (int t = 0; t < n; t++) if (asks[b * n + t]) {
                if (!open[b * n + t]) return false;
                targets[s.group[t]].push_back({b, t, R++}); first = std::min(first, t); last = std::max(last, t);
            }
            if (!R) return false;
        }
        x.resize(B * n); lacks.assign(n, 0);
        for (int64_t b = 0, k = 0; b < B; b++) for (int t = 0; t < n; t++, k++) {
            if (open[k]) { x[k] = -1; lacks[t] = 1; continue; }
            const int64_t v = tokens[k];
            if (v < -h.V || v >= h.V) throw pybind11::index_error("Token " + std::to_string(v) + " is not in the vocabulary of " + std::to_string(h.V) + " tokens.");
            x[k] = v < 0 ? v + h.V : v;                                  // (a negative one counts from the end, as an index does)
        }
        return true;
    }
    // the variables that some sample does not observe: what a step crosses by its class sets is one of these
    std::vector<int> lacking() const {
        std::vector<int> ts;
        for (int t = 0; t < n; t++) if (lacks[t]) ts.push_back(t);
        return ts;
    }
    const Mask* path_from(int t, const Mask& at) {
        int q = 0; each(at, [&](int k) { q = k; });
        const auto [i, fresh] = s.path_of.try_emplace(t * W + q, (int)s.path_of.size()); const size_t row = (size_t)i->second * (n + 1);
        if (fresh) {
            s.paths.resize(row + n + 1, Mask{}); Mask* const p = &s.paths[row]; p[t] = at;
            for (int l = t; l < n; l++) each(p[l], [&](int k) { const Mask& m = f.after[(int64_t)l * W + k]; for (int z = 0; z < WORDS; z++) p[l + 1][z] |= m[z]; });
        }
        return &s.paths[row];
    }
    // From the left what a sample's first tokens lead to, as far as is read; then from the right those of it that lead on. As they were for the last question where nothing before changed, and nothing behind
    void reach() {
        for (int64_t b = 0; b < B; b++) for (int t = n; t > end; t--) if (x[b * n + t - 1] >= 0) end = t;
        const int far = R && !all_columns() ? std::max(last + 1, end) : n; const bool same = s.seen.size() == x.size();
        if (!same) { s.ahead.assign((n + 1) * B, Mask{}); s.live.assign((n + 1) * B, Mask{}); s.reached = 0; }
        if (s.path_of.size() >= PATHS) { s.path_of.clear(); s.paths.clear(); }
        for (int64_t b = 0; b < B; b++) {
            const int64_t* const y = x.data() + b * n; const int64_t* const z = same ? s.seen.data() + b * n : nullptr;
            Mask* const ahead = &s.ahead[boundary(0, b)]; Mask* const live = &s.live[boundary(0, b)];
            const int kept = z ? std::min<int>(std::mismatch(y, y + n, z).first - y, s.reached) : -1;                               // (up to this boundary it leads to the same)
            int open = n, other = n; while (open > 0 && y[open - 1] < 0) open--;                                                    // (nothing is observed from here on; nothing changed)
            if (z) while (other > 0 && y[other - 1] == z[other - 1]) other--;
            if (!z) { ahead[0] = Mask{}; if (const int k = s.first_of(b); k >= 0) put(ahead[0], k); }
            int to_here = far;                                           // (past this boundary all is as it was)
            for (int t = std::max(kept, 0); t < far; t++) {
                if (B > 1 && t >= open && t + 1 < far && count(ahead[t]) == 1) { const Mask* const path = path_from(t, ahead[t]); std::copy(path + t + 1, path + far + 1, ahead + t + 1); break; }
                Mask to{};
                if (y[t] >= 0) { const short* const j = f.leads(t, h.kind[y[t]]); each(ahead[t], [&](int q) { if (j[q] >= 0) put(to, j[q]); }); }
                else each(ahead[t], [&](int q) { const Mask& m = f.after[(int64_t)t * W + q]; for (int k = 0; k < WORDS; k++) to[k] |= m[k]; });
                if (z && t >= other && far <= s.reached && to == ahead[t + 1]) { to_here = t + 1; break; }
                ahead[t + 1] = to;
            }
            for (int t = s.reached; t > far; t--) live[t] = Mask{};
            const int from = std::min(open, far);
            for (int t = from; t <= to_here; t++) for (int k = 0; k < WORDS; k++) live[t][k] = ahead[t][k] & f.onward[t][k];
            for (int t = std::min(from, to_here) - 1; t >= 0; t--) {
                const Mask& to = live[t + 1]; Mask m{};
                if (y[t] >= 0) { const short* const j = f.leads(t, h.kind[y[t]]); each(ahead[t], [&](int q) { if (j[q] >= 0 && holds(to, j[q])) put(m, q); }); }
                else each(ahead[t], [&](int q) { if (meet(f.after[(int64_t)t * W + q], to)) put(m, q); });
                if (t <= kept && m == live[t]) break;                    // (and so are those before)
                live[t] = m;
            }
        }
        s.seen = x; s.reached = far; live = s.live;
    }
    // ---- the values of the evidence that did not change, at the columns that are asked for now; then what is to be made
    void reuse() {
        fits = B == s.B && s.values.defined() && !s.rooms.worn(); high = fits ? s.high : 0; low = fits ? s.low : end; freed = s.free.defined() ? s.freed : n;
        if (fits) {
            int one = n, other = -1;                                     // the first variable that changed, and the last
            for (int64_t b = 0; b < B; b++) for (int t = 0; t < n; t++) if (x[b * n + t] != s.held[b * n + t]) { one = std::min(one, t); other = std::max(other, t); }
            high = std::min(high, one); low = std::max(low, other + 1);
            for (int l = 1; l <= high; l++) for (int64_t b = 0; b < B; b++) if (!within(at(l, b), s.over[boundary(l, b)])) { high = l - 1; break; }
            for (int l = std::min(end, n) - 1; l >= low; l--) for (int64_t b = 0; b < B; b++) if (!within(at(l, b), s.under[boundary(l, b)])) { low = l + 1; break; }
            low = std::min(low, end);
        }
        if (!R) {                                                        // (p(evidence, constraint) alone: across the variable that takes the fewest steps)
            int best = 1 << 30;
            for (int l = 0; l < n; l++) {
                const int steps = std::max(l - high, std::max(freed - std::max(end, l + 1), 0) + std::max(low - (l + 1), 0));
                if (steps < best) { best = steps; first = last = l; }
            }
        }
        bottom = first + 1; need = std::max(end, bottom); level1 = (int64_t)W * K; level = B * level1;
    }
    bool small_enough() {
        lay_out();
        double size = 4. * K * s.rooms.taken + 4. * own * free_size();
        std::map<const int*, double> sums;
        for (int l = 1; l < n; l++) sums[rd<int>(h.levels[l].first)] = 8. * h.levels[l].M * h.levels[l].N;
        for (const auto& [k, bytes] : sums) size += bytes;
        for (const auto& [g, ts] : targets) size += 8. * ts.size() * f.signs * h.levels[ts[0].t].N;                               // (at most)
        if (size > s.room || 4 * K > INPUTS) return false;
        const auto ok = [&](int l, bool alone) {
            int64_t rows = 0;
            if (alone) rows = own * count(f.every[l]); else for (int64_t b = 0; b < B; b++) rows += count(at(l, b));
            return (double)rows * h.levels[l].M * h.levels[l].N <= s.large;
        };
        for (int l = high + 1; l <= last; l++) if (!ok(l, false)) return false;
        for (int l = bottom; l < low; l++) if (!ok(l, false)) return false;
        for (int l = need; l < freed; l++) if (!ok(l, true)) return false;
        return true;
    }
    // Where the values of level l of sample b lie, above (0) or below (1): the first of its rows, those of the columns it was made for, in order (`Sweep::over`, `under`, or, of what is made here, `live`)
    int64_t rows_kept = 0;                                               // (of the last question's)
    int64_t place_of(int way, int l, int64_t b) const { return ((int64_t)way * n + l) * B + b; }
    const Mask& made_for(int way, int l, int64_t b) { const bool here = way ? l < low && l >= bottom : l > high && l <= last; return here ? at(l, b) : (way ? s.under : s.over)[boundary(l, b)]; }
    int row_of(int way, int l, int64_t b, int q) { return s.rooms.of[place_of(way, l, b)].at + before(made_for(way, l, b), q); }
    void lay_out() {
        if (!fits) s.rooms.clear(2 * n * B, K);
        rows_kept = s.rooms.taken; s.B = 0;                              // (what is kept counts again when this question is answered)
        auto take = [&](int way, int l) { for (int64_t b = 0; b < B; b++) s.rooms.take(place_of(way, l, b), count(at(l, b))); };
        for (int l = high + 1; l <= last; l++) take(0, l);
        for (int l = low - 1; l >= bottom; l--) take(1, l);
    }
    void allocate() {
        s.rooms.grow(s.values, rows_kept, std::min<int64_t>(4 * n * B, 1 << 16), s.f32());
        if (!s.free.defined()) {
            s.free = torch::empty({own, (int64_t)n * W + 1, (int64_t)K}, s.f32()); s.freed = n;
            TORCH_CHECK(cudaMemset2DAsync(s.free.data_ptr<float>() + n * level1, 4 * free_size(), 0, 4 * K, own, at::cuda::getCurrentCUDAStream()) == cudaSuccess, "a sweep's end");
        }
        if (!s.root.defined()) { if (GATED && s.gates.defined()) s.norms(K); else { s.root = torch::empty({(int64_t)h.levels[0].N}, s.f32()); s.root_to(s.root.data_ptr<float>()); } }
        if constexpr (EVIDENCE) if (s.evidence) s.room_for_given(B, K);
        above_at = below_at = s.values.data_ptr<float>(); free_at = s.free.data_ptr<float>();
    }

    // ---- the steps
    // some samples' in one direction, as the CTAs of a team are told them (`SweepArgs::told`); in a launch after those of lower ranks
    struct Team {
        int rank = 0, first = 0, rows = 0, weights = 0; std::array<int, 3> gates{}; const float* from = nullptr;                 // first: the rows of the values it starts from; the most of a step (gates: by a CTA's latents, 16, 32 or 64)
        std::vector<int> records, tables;
        int steps() const { return records.size() / RECORD; }
        int size() const { return 4 + records.size() + tables.size(); }
        void write(int* to) const { to[0] = steps(); to[1] = first; tell(to + 2, from); std::copy(tables.begin(), tables.end(), std::copy(records.begin(), records.end(), to + 4)); }
    };
    std::vector<Team> teams;
    std::vector<int> slot, weights, lines, edges;                        // a set's place among a step's weights (-1: none); a step's tables

    // what a step's weights are of, across variable t, for the samples with sample b (-1: with nothing observed)
    const float* between(int t, int64_t b) {
        if constexpr (EVIDENCE) if (s.evidence && b >= 0) return x[b * n + t] >= 0 ? s.given_at(t, b) : s.masses_of(t, b);
        return s.masses_of(t);
    }
    // Those of samples `of` (none: with nothing observed) from level l0 to l1, down or up, which start from the values `from` of the level before; the last one's rank
    int walk(int rank, const std::vector<int64_t>& of, bool down, int l0, int l1, const float* from, bool by_sample) {
        const bool alone = of.empty(); const size_t samples = alone ? 1 : of.size();
        float* const values = alone ? free_at : down ? above_at : below_at; const int64_t each_level = alone ? level1 : level;
        auto here = [&](int l, size_t i) -> const Mask& { return alone ? f.every[l] : at(l, of[i]); };
        std::vector<int> prev(samples), now(samples);                    // the samples' first rows of a step
        Team m;
        auto open = [&](int other, const float* start) {                 // (a program that starts from boundary `other`)
            m = Team{}; m.rank = rank; m.from = start;
            for (size_t i = 0; i < samples; i++) { prev[i] = m.first; each(here(other, i), [&](int q) { m.tables.push_back(by_sample ? row_of(!down, other, of[i], q) : down && !other ? 0 : q); m.first++; }); }       // (the root's: one row)
            m.rows = m.first;
        };
        open(down ? l0 - 1 : l0 + 1, from);
        for (int l = l0; down ? l <= l1 : l >= l1; l += down ? 1 : -1) {
            const int t = down ? l - 1 : l, other = down ? l - 1 : l + 1; const Level& v = h.levels[l]; const Level& u = h.levels[t];
            auto make = [&] {                                            // the step's rows, a sample's columns after another's
                edges.clear(); weights.clear(); lines.clear();
                for (size_t i = 0; i < samples; i++) {
                    const int64_t b = alone ? 0 : of[i], y = alone ? -1 : x[b * n + t];
                    const Mask& there = here(other, i);
                    const short* const j = y >= 0 ? f.leads(t, h.kind[y]) : nullptr;
                    const int own = weights.size();
                    if (j) weights.push_back(s.evidence ? 0 : -1 - (int)y);         // (EVIDENCE: a set, the only one there: a team walks for one row then)
                    now[i] = lines.size() / 2;
                    each(here(l, i), [&](int q) {
                        const int e0 = edges.size();
                        auto edge = [&](int q1, int set) {
                            int w = own;
                            if (!j) { if (slot[set] < 0) { slot[set] = weights.size(); weights.push_back(set); } w = slot[set]; }
                            edges.push_back((prev[i] + before(there, q1)) | w << 16);
                        };
                        if (down && j) each(there, [&](int q1) { if (j[q1] == q) edge(q1, 0); });
                        else if (j) { if (j[q] >= 0 && holds(there, j[q])) edge(j[q], 0); }
                        else {
                            const std::vector<int64_t>& starts = down ? f.back : f.at; const std::vector<int>& steps = down ? f.in : f.out; const int64_t k = (int64_t)t * (W + 1) + q;
                            for (int64_t e = starts[k]; e < starts[k + 1]; e++) if (holds(there, steps[e] >> 16)) edge(steps[e] >> 16, steps[e] & 0xffff);
                        }
                        lines.push_back(alone ? q : row_of(!down, l, b, q)); lines.push_back(e0 | ((int)edges.size() - e0) << 16);
                    });
                }
                for (int z : weights) if (z >= 0) slot[z] = -1;
            };
            make();
            if (m.steps() && m.size() + (int)(weights.size() + lines.size() + edges.size()) + RECORD + 4 > PROGRAM) {        // (another launch goes on, from the values of the last step)
                teams.push_back(std::move(m));
                rank++; by_sample = !alone;
                open(other, alone ? values + other * each_level : values);
                make();
            }
            m.tables.resize((m.tables.size() + 1) & ~size_t(1));         // (a row is two ints)
            const int rows = lines.size() / 2, a_rows = m.tables.size(), a_weights = a_rows + lines.size(), a_edges = a_weights + weights.size();
            int r[RECORD] = {down ? v.M : v.N, down ? v.N : v.M, rows, (int)weights.size()};
            tell(r + 4, s.matrix(l, !down)); tell(r + 6, alone ? values + l * each_level : values); tell(r + 8, rd<float>(s.probs[u.layer]) + u.at); tell(r + 10, between(t, alone ? -1 : of[0]));
            r[12] = (int)u.step; r[13] = a_weights; r[14] = a_rows; r[15] = a_edges;
            if constexpr (GATED) {
                const bool on = s.gates.defined() && s.on[l]; const int64_t b = by_gates ? of[0] : 0; const int lo = !on ? 16 : down ? v.lgc : v.lgn, li = !on ? 16 : down ? v.lgn : v.lgc;
                tell(r + 16, on ? rd<float>(s.open) + b * s.open.size(1) + v.cell : nullptr); tell(r + 18, on ? rd<float>(s.norm) + b * s.norm.size(1) + (int64_t)l * (K + NORMS) : nullptr);
                r[20] = down ? 1 : v.grid; r[21] = down ? v.grid : 1; r[22] = lo | li << 8 | (down ? 0 : 1 << 16);
                for (int j = 0; j < 3; j++) m.gates[j] = std::max(m.gates[j], std::max(1, (16 << j) >> lo) * ((r[0] + (1 << li) - 1) >> li));
            }
            for (const std::vector<int>* t : {&lines, &weights, &edges}) m.tables.insert(m.tables.end(), t->begin(), t->end());
            m.records.insert(m.records.end(), r, r + RECORD); m.rows = std::max(m.rows, rows); m.weights = std::max<int>(m.weights, weights.size());
            std::swap(prev, now);
        }
        teams.push_back(std::move(m));
        return rank;
    }
    int at_once() const { int k = 16; while (k > 4 && K * k > INPUTS) k /= 2; return k; }            // rows whose inputs a CTA has room for
    // the samples, by the teams that walk levels l0 .. l1: of many latents as many as a CTA takes at once, of few one, unless there are more samples than CTAs for them
    std::vector<std::vector<int64_t>> by_team(int l0, int l1) {
        std::vector<std::vector<int64_t>> g; int used = 1 << 30; const int most = apart || s.evidence ? 0 : K > ALONE ? at_once() : B > 64 ? 16 : 0;
        for (int64_t b = 0; b < B; b++) {
            int k = 0;
            for (int l = l0; l <= l1; l++) k = std::max(k, count(at(l, b)));
            if (used + k > most) { g.emplace_back(); used = 0; }
            g.back().push_back(b); used += k;
        }
        return g;
    }
#if PJ_FREE
    // What is free: before the steps, in a launch of its own -- of many latents by tiles; else by other steps, but for few columns, which a team here takes at once
    FreeRun tiles; FreeSteps runs;
    void the_automaton() const {
        if (f.d_first.defined()) return;
        std::vector<int> first(f.at.begin(), f.at.end()), steps(f.out), order = most_steps_first(f.at.data(), n, W);
        f.longest.assign(n, 0);
        for (int t = 0; t < n; t++) for (int q = 0; q < W; q++) f.longest[t] = std::max(f.longest[t], first[(int64_t)t * (W + 1) + q + 1] - first[(int64_t)t * (W + 1) + q]);
        Parcel p; p.add(f.d_first, first); p.add(f.d_steps, steps); p.add(f.d_order, order); p.send(s.theta.device());
    }
    bool ahead() {
        int most = 0;
        for (int l = freed - 1; l >= need; l--) most = std::max(most, f.columns(l));
        if (!apart && (freed - need < 2 || K <= ALONE && most < FreeSteps::FROM)) return false;
        the_automaton();
        std::vector<FreeT> all; std::vector<FreeGates> gates; int longest = 1;
        for (int l = freed - 1; l >= need; l--) {
            const Level& v = h.levels[l]; const int64_t row = (int64_t)l * (W + 1), base = f.at[row];
            all.push_back({s.matrix(l, true), s.masses_of(l), free_of(0, l + 1), free_of(0, l), rd<int>(f.d_first) + row, rd<int>(f.d_steps) + base, rd<int>(f.d_order) + (int64_t)l * W, v.N, v.M, f.columns(l + 1), f.columns(l), (int)(f.at[row + W] - base), (int)base, 0, K, K, 0});
            longest = std::max(longest, f.longest[l]);
            if constexpr (GATED) { if (s.gates.defined() && s.on[l]) gates.push_back({rd<float>(s.open) + v.cell, rd<float>(s.norm) + (int64_t)l * (K + NORMS), v.grid, v.lgn, v.lgc, 0}); else gates.push_back({}); }                            // (up: its sums are the nodes')
        }
        return plan_free(tiles, runs, std::move(all), f.sets, std::move(gates), longest, own);
    }
    void free_first() {
        const FreeApart far{free_size(), by_gates ? s.open.size(1) : 0, by_gates ? s.norm.size(1) : 0, s.told_apart};
        if (!tiles.levels.empty()) { tiles.launch(s.f32(), far); s.launched.push_back(tiles.launched()); }
        if (!runs.levels.empty()) { runs.launch(s.f32(), far); s.launched.push_back(runs.launched()); }
    }
#else
    bool ahead() { return false; }
    void free_first() {}
#endif
    bool stuck = false;                                                  // whether something of it is not to be made here
    void walks() {
        slot.assign(f.sets, -1);
        int rank = 0;
        if (high < last) for (const auto& of : by_team(high + 1, last)) walk(0, of, true, high + 1, last, high ? above_at : root_of(of[0]), high > 0);
        if (need < freed && !ahead()) { if (apart) stuck = true; else rank = walk(0, {}, false, freed - 1, need, freed < n ? free_at + freed * level1 : nullptr, false) + 1; }
        if (bottom < low) for (const auto& of : by_team(bottom, low - 1)) walk(rank, of, false, low - 1, bottom, low == n ? nullptr : low == end ? free_of(of[0], low) : below_at, low < end);
        std::stable_sort(teams.begin(), teams.end(), [](const Team& p, const Team& q) { return p.rank < q.rank; });
    }

    // ---- the targets, as their CTAs are told them (`SweepArgs::asked`), by group; without any, every sample's p(evidence, constraint)
    struct Group { int64_t entry, to; int first, count, N; };            // where their vectors' largest numbers begin, their vectors, their targets
    std::vector<std::pair<int, Group>> groups;
    std::vector<int> place; int64_t entries = 0, floats = 0;             // the rows of the answer, in the groups' order; the vectors, their numbers
    std::vector<std::array<int, HEAD>> heads; std::vector<std::vector<int>> columns; int most_columns = 0, most_told = 0, most_ways = 1;    // the columns above and below, and what follows; the most of a target
    std::vector<int> first_entry, map_of; std::vector<short> maps;       // a target's first vector among its group's; the map from the classes to its ways (-1: nowhere): one of these [..][C], where they are not the signs' own
    std::vector<int> way_of, spot; int64_t telling = 0;                  // (scratch: a sign's way; a way's, by the hash of what it leads to); the steps taken to tell ways apart
    int wide = WIDE, share = 1 << 20, across = 1, blocks = 1, aseg = 0;
    virtual bool by_way() const { return f.signs > SIGNS; }
    virtual int asks() const { return heads.size(); }                    // how many targets there are; and what their CTAs are told
    virtual void asks_write(int* to) const { for (size_t r = 0; r < heads.size(); r++) std::copy(columns[r].begin(), columns[r].end(), std::copy(heads[r].begin(), heads[r].end(), to + (int64_t)r * aseg)); }

    // The distinct ways in which the signs lead from the columns `above` of boundary t to those `below`, a sign of each to `q`: how many. A sign's to way_of (-1: nowhere)
    int ways_of(int t, const int* above, int na, const Mask& below, std::vector<int>& q) {
        const int S = f.signs, start = q.size(); const short* const jump = f.jump.data() + (int64_t)t * S * W;
        way_of.assign(S, -1);
        auto leads = [&](int g, int i) { const int to = jump[(int64_t)g * W + above[i]]; return to >= 0 && holds(below, to) ? to : -1; };
        int size = 64;
        while (size < 2 * S) size *= 2;
        spot.assign(size, -1);
        for (int g = 0; g < S; g++) {
            uint64_t key = 1469598103934665603ull; bool any = false;
            for (int i = 0; i < na; i++) { const int to = leads(g, i); any |= to >= 0; key = (key ^ (uint64_t)(to + 1)) * 1099511628211ull; }
            if (!any) continue;
            key ^= key >> 29;
            for (int at = key & (size - 1);; at = (at + 1) & (size - 1)) {
                if (spot[at] < 0) { spot[at] = way_of[g] = q.size() - start; q.push_back(g); break; }
                const int other = q[start + spot[at]]; bool same = true;
                for (int i = 0; same && i < na; i++) same = leads(g, i) == leads(other, i);
                if (same) { way_of[g] = spot[at]; break; }
            }
        }
        return q.size() - start;
    }
    // how many vectors it needs
    int target(int64_t b, int l, int64_t entry, int64_t to, int row) {
        const Level& v = h.levels[l]; const int64_t y = x[b * n + l];
        std::vector<int> q;
        each(at(l, b), [&](int k) { q.push_back(k); });
        const int na = q.size();
        each(at(l + 1, b), [&](int k) { q.push_back(k); });
        std::array<int, HEAD> d{na, (int)q.size() - na, v.N, (int)y};
        beside(d, b, l);
        if (y >= 0) { tell(&d[8], rd<float>(s.probs[v.layer]) + v.at + y); d[10] = (int)v.step; d[11] = f.sign[h.kind[y]]; } else tell(&d[8], s.masses_of(l, b) + (int64_t)f.sets * v.N);
        int ways = y >= 0 ? 1 : f.signs, edges = 0; const int nc = q.size();
        if constexpr (EVIDENCE) if (s.evidence) {                        // (an observed token: a way of its own, by its sign)
            if (y >= 0) { d[3] = -1; d[19] = 1; tell(&d[8], s.given_at(l, b)); q.push_back(f.sign[h.kind[y]]); } else if (entry >= 0) tell(&d[20], s.less_at(l, b));
        }
        if (y < 0 && by_way()) {
            if (maps.empty()) { maps.resize(h.C); for (int k = 0; k < h.C; k++) maps[k] = (short)f.sign[k]; }              // (the first of the maps: the signs')
            int map = 0;
            tell(&d[8], s.masses_of(l, b));                              // (the total: the edges')
            const std::vector<int> above(q.begin(), q.begin() + na);
            if (entry >= 0 && telling + (int64_t)na * f.signs <= TELLING) {
                telling += (int64_t)na * f.signs; d[19] = 1;
                ways = ways_of(l, above.data(), na, at(l + 1, b), q);
                const size_t m = maps.size(); map = m / h.C;
                maps.resize(m + h.C);
                for (int k = 0; k < h.C; k++) maps[m + k] = (short)way_of[f.sign[k]];
            } else if (entry < 0) ways = 0;                              // (p(evidence, constraint) alone)
            for (int i = 0; i < na; i++) for (int64_t e = f.at[(int64_t)l * (W + 1) + above[i]]; e < f.at[(int64_t)l * (W + 1) + above[i] + 1]; e++)
                if (holds(at(l + 1, b), f.out[e] >> 16)) { q.push_back(i | before(at(l + 1, b), f.out[e] >> 16) << 8 | (f.out[e] & 0xffff) << 16); edges++; }
            if (!edges) q.push_back(0);
            if (entry >= 0) map_of.push_back(map);
        } else if (entry >= 0) map_of.push_back(0);
        if (!all_columns()) for (int i = 0; i < nc; i++) {                // (the root's one row; with nothing observed a row is one of every column)
            const int c0 = q[i], l1 = i < na ? l : l + 1;
            q[i] = c0 | (i < na ? l ? before(made_for(0, l1, b), c0) : 0 : l1 < end ? before(made_for(1, l1, b), c0) : c0) << 16;
        }
        tell(&d[12], reinterpret_cast<const void*>(to)); d[14] = (int)entry; d[15] = l; d[16] = row; d[17] = ways; d[18] = edges;
        most_columns = std::max(most_columns, nc); most_told = std::max<int>(most_told, q.size()); most_ways = std::max(most_ways, ways);
        heads.push_back(d); columns.push_back(std::move(q));
        return ways;
    }
    virtual int beside_bytes(int wide) const { return 4 * most_columns * wide; }                  // (for what stands beside a target)
    // the shared memory of a CTA that makes `share` of a target's ways, of `wide` latents
    int answers(int wide, int share) const {
        int tables = 0;
        for (const auto& d : heads) tables = std::max(tables, 2 * (std::min(d[17], share) * d[0] + W));
        return whole_kb(4 * (WARPS + aseg) + beside_bytes(wide) + tables);
    }
    void ask() {
        if (!R) for (int64_t b = 0; b < B; b++) target(b, first, -1, 0, (int)b);
        for (auto& [g, ts] : targets) {
            const Group now{entries, floats, (int)place.size(), (int)ts.size(), h.levels[ts[0].t].N};
            for (const Target& o : ts) {
                const int ways = target(o.b, o.t, entries, floats, o.row);
                first_entry.push_back(entries - now.entry); entries += ways; floats += (int64_t)ways * now.N; place.push_back(o.row);
            }
            groups.push_back({g, now});
        }
        aseg = (HEAD + most_told + 3) & ~3;
        const int least = std::min(most_ways, SHARE), sms = room(true, ALONE, 1024).second;
        while (wide > 32 && (wide / 2 >= K || !room(true, ALONE, answers(wide, least)).first)) wide /= 2;                  // (many columns, fewer latents a CTA)
        across = (K + wide - 1) / wide;
        // of many ways some a CTA: as many as leaves an SM for each of them, or as it has room for
        auto shares = [&] { return (most_ways + share - 1) / share; };
        for (share = least; share < most_ways && (int64_t)heads.size() * across * shares() > sms && room(true, ALONE, answers(wide, 2 * share)).first;) share *= 2;
        blocks = across * shares();
    }

    // ---- the launches: some teams of a rank each, the last one with the targets; false: a CTA has no room for them
    struct Part { size_t from, to; int J, T, seg, steps, R, Q, weights, smem, G; bool solo; int64_t told, tops; int gates; };
    std::vector<Part> parts;
    bool divide() {
        if (stuck) return false;
        const int all = heads.size() * blocks;
        for (size_t i = 0; i < teams.size() || parts.empty();) {
            size_t j = i; int seg = 0, steps = 0, rows = 4, weights = 1; std::array<int, 3> gates{};
            for (; j < teams.size() && teams[j].rank == teams[i].rank; j++) {
                const Team& m = teams[j];
                seg = std::max(seg, (m.size() + 3) & ~3); steps = std::max(steps, m.steps()); rows = std::max(rows, (m.rows + 3) & ~3); weights = std::max(weights, m.weights);
                for (int k = 0; k < 3; k++) gates[k] = std::max(gates[k], (m.gates[k] + 3) & ~3);
            }
            auto plan = [&](bool solo, int J, int at_once, bool kept) {
                Part p{i, j, J, solo ? 1 : (K + J - 1) / J, seg, steps, rows, solo ? rows : std::min(at_once, rows), kept ? weights : 0, 0, 0, solo, 0, 0, gates[J / 32]};
                p.smem = whole_kb(std::max(i < teams.size() ? 4 * (K * p.Q + own_of(solo, J, rows, p.weights) + seg + (GATED ? p.gates + J + WARPS : 0)) : 0, answers(wide, share)));
                return p;
            };
            Part p{}; int fit = 0, sms = 0;                              // (alone, if a CTA can take it; else the fewest latents each for which every CTA has an SM)
            if (K <= ALONE && rows <= ALONE) { p = plan(true, ALONE, 0, true); std::tie(fit, sms) = room(true, ALONE, p.smem); }
            for (int k = 0; !fit && k < 6; k++) for (int J : {64, 32, 16}) {                         // (short of memory: fewer rows at once; the weights where they lie)
                const Part o = plan(false, J, std::max(4, at_once() >> k % 3), k < 3); const auto [f1, s1] = room(false, J, o.smem);
                if (f1 && (!fit || (int)(j - i) * o.T <= s1)) { p = o; fit = f1; sms = s1; }
            }
            if (!fit) return false;
            if (!p.solo) p.to = std::min(p.to, i + std::max(1, fit / p.T));
            const bool final = p.to >= teams.size(); const int walkers = (int)(p.to - i) * p.T;
            p.G = std::max(std::min({walkers + (final ? all : 0), sms, fit}), p.solo ? 1 : walkers);
            if (p.G > fit) return false;
            parts.push_back(p);
            i = p.to;
            if (final) break;
        }
        return true;
    }

    // ---- all of it in one copy, with what the scores are told; one block for that and for all that the kernels leave one another (`pair`: the vectors, logs and exponentials, which another's kernel is handed; else in the block)
    torch::Tensor block, pair, ln, cand; bool spread = false; int64_t a_few = 0, a_row = 0, a_place = 0, a_from = 0, a_maps = 0, a_of = 0; bool in_order = true, any_few = false, handed = false; int* told = nullptr; float *total = nullptr, *logs = nullptr, *vec = nullptr, *top = nullptr, *sums = nullptr;
    // the tokens that can come at every target, where each has a class of its own and they are FEWEST at most (else -2)
    virtual std::vector<int> few() {
        std::vector<int> out;
        for (auto& [g, ts] : targets) for (const Target& o : ts) {
            int may[FEWEST], many = 0;
            each(at(o.t, o.b), [&](int q) {
                for (int64_t e = f.at[(int64_t)o.t * (W + 1) + q]; e < f.at[(int64_t)o.t * (W + 1) + q + 1] && many >= 0; e++) if (holds(at(o.t + 1, o.b), f.out[e] >> 16)) {
                    const int k = f.out[e] & 0xffff;
                    for (int i = f.set_ptr[k]; i < f.set_ptr[k + 1] && many >= 0; i++) {
                        const int v = -1 - f.set_items[i];
                        if (v < 0) { many = -1; break; }
                        if (std::find(may, may + many, v) != may + many) continue;
                        if (many == FEWEST) many = -1; else may[many++] = v;
                    }
                }
            });
            std::fill(may + std::max(many, 0), may + FEWEST, -1);
            if (many < 0) may[0] = -2;
            out.insert(out.end(), may, may + FEWEST); any_few |= many >= 0;
        }
        return out;
    }
    void launches(torch::Tensor candidates, bool whole, const std::vector<torch::Tensor>& tokens) {
        for (int r = 0; r < R; r++) in_order = in_order && place[r] == r;
        std::vector<int> only; std::vector<int64_t> from;                // where a row's candidates begin
        if constexpr (EVIDENCE) if (R && s.evidence && !has(candidates) && s.names_tokens()) {                                   // (the tokens that the weights name are all there are)
            cand = s.names().unsqueeze(0); spread = true;
            for (const auto& [g, ts] : targets) for (const Target& o : ts) from.push_back(s.names_from(o.t, o.b));
        }
        if (R && has(candidates)) {
            cand = candidates.scalar_type() == torch::kInt || candidates.scalar_type() == torch::kLong ? candidates : candidates.to(torch::kInt);
            cand = cand.to(s.theta.device());
            if (!s.evidence) only = few();                               // (.. their sum: where tokens weigh nothing besides)
            for (const auto& [g, ts] : targets) for (const Target& o : ts) from.push_back(o.b * cand.stride(0) + o.t * cand.stride(1));
        }
        const int count_of = asks(), sums_of = totals();
        int64_t hold = 0, ints = walks_told(hold);
        const int64_t a_asked = ints;
        a_few = a_asked + (int64_t)count_of * aseg; a_row = a_few + (any_few ? (int64_t)only.size() : 0); a_place = a_row + 2 * R; a_from = (a_place + R + 1) & ~1ll; a_maps = a_from + 2 * (int64_t)from.size();
        // which rows are scored together, with which numbers (one group's read too often for SCORE: none)
        auto at_once = [&](const Group& now) { return has(cand) ? 1 : samples_at_once(now.count, now.N); };
        int64_t rows_of = 0; bool slots = false;
        if constexpr (EVIDENCE) slots = s.of_slots();                    // (no table says what their tokens weigh: `slot_rows`)
        if (!slots) for (const auto& [g, now] : groups) { const int Q = at_once(now); rows_of += (now.count + Q - 1) / Q; handed = !has(cand) && groups.size() == 1 && (double)h.V * now.N * ((now.count + Q - 1) / Q - 1) > s.most; }
        a_of = (a_maps + ((int64_t)maps.size() + 1) / 2 + 3) & ~3ll;
        ints = a_of + (handed ? 0 : (int64_t)sizeof(RowsOf) / 4 * rows_of);
        s.words.resize(ints);
        int* const w = s.words.data();
        walks_write(w);
        asks_write(w + a_asked);
        if (any_few) std::copy(only.begin(), only.end(), w + a_few);
        for (int r = 0; r < R; r++) { w[a_row + 2 * r] = map_of[r]; w[a_row + 2 * r + 1] = first_entry[r]; }
        std::copy(place.begin(), place.end(), w + a_place);
        std::memcpy(w + a_from, from.data(), 8 * from.size()); std::memcpy(w + a_maps, maps.data(), 2 * maps.size());

        int64_t used = 0;
        auto take = [&](int64_t size) { const int64_t at = used; used += (size + 63) & ~63ll; return at; };
        const int64_t b_ints = take(ints), b_total = take(sums_of), b_logs = take(handed ? 0 : floats), b_vec = take(handed ? 0 : floats), b_top = take(entries), b_part = take(blocks > 1 ? (int64_t)count_of * blocks + entries : 0), b_moved = take(hold),
                      b_sums = take(has(cand) ? R : (int64_t)R * h.tile_count);
        block = torch::empty({used}, s.f32()); pair = handed ? torch::empty({2 * ((floats + 63) & ~63ll)}, s.f32()) : torch::Tensor(); ln = whole ? torch::empty({(int64_t)sums_of}, s.f32()) : torch::Tensor();
        float* const o = block.data_ptr<float>();
        told = reinterpret_cast<int*>(o + b_ints); total = o + b_total; logs = o + b_logs; vec = o + b_vec; top = o + b_top; sums = o + b_sums;
        if (handed) { logs = pair.data_ptr<float>(); vec = logs + pair.numel() / 2; }
        float* const part = o + b_part;
        std::vector<RowsOf> all;
        if (!handed && !slots) for (const auto& [g, now] : groups) {
            const Level& v = h.levels[targets[g][0].t]; const Numbers n = numbers_of(tokens[g], s.probs[v.layer], v); const int Q = at_once(now);            // (the group's variables are of one)
            if (batches.empty() || (batches.back().of.apart > 0) != (n.apart > 0) || batches.back().of.half != n.half) batches.push_back({n, (int64_t)all.size(), 0, now.first, 0, 0, {}, -1});
            Batch& b = batches.back(); const int had = all.size();
            tell_rows(all, n, vec + now.to, logs + now.to, top + now.entry, now.first, now.count, now.N, Q); b.count += (int)all.size() - had; b.rows += now.count; b.most = std::max(b.most, Q * now.N);
            b.at_once = b.at_once < 0 ? Q : 0; b.one = all[had]; b.one.count = now.count;
        }
        std::memcpy(w + a_of, all.data(), sizeof(RowsOf) * all.size());
        const auto stream = at::cuda::getCurrentCUDAStream();
        TORCH_CHECK(cudaMemcpyAsync(told, w, 4 * ints, cudaMemcpyHostToDevice, stream) == cudaSuccess, "a sweep's tables");         // (from ordinary memory: as it is at the call)
        s.launched.clear(); free_first();
        walks_launch(SweepArgs{told, told, o + b_moved, told + a_asked, rd<short>(f.d_jump), logs, vec, top, reinterpret_cast<int*>(part + (int64_t)count_of * blocks), part, total, whole ? ln.data_ptr<float>() : nullptr,
                               K, W, 0, 0, 0, 0, 0, 0, 0, f.signs, count_of, wide, share, across, blocks, aseg, (int)entries, 0, 0});
    }
    // what the walks tell the kernels, first of all: how many ints; the most floats they leave one another
    virtual int64_t walks_told(int64_t& hold) {
        int64_t ints = 0;
        for (Part& p : parts) { p.told = ints; ints += (int64_t)(p.to - p.from) * p.seg; }
        for (Part& p : parts) if (!p.solo) { p.tops = ints; ints += 3ll * (p.to - p.from) * p.R; hold = std::max<int64_t>(hold, 2ll * (p.to - p.from) * K * p.R); }
        return ints;
    }
    virtual void walks_write(int* w) {
        const int none = [] { const float y = LOW; int i; std::memcpy(&i, &y, 4); return i ^ (i >> 31 & 0x7fffffff); }();             // `ordered` (LOW)
        for (const Part& p : parts) {
            for (size_t k = p.from; k < p.to; k++) teams[k].write(w + p.told + (int64_t)(k - p.from) * p.seg);
            if (!p.solo) std::fill_n(w + p.tops, 3ll * (p.to - p.from) * p.R, none);
        }
    }
    // their launches, the last one's the targets' too (`S`: as told; its walks' own to be filled in)
    virtual void walks_launch(SweepArgs S) {
        const int* const told = S.told; int* const tops = S.tops; const int targets = S.targets, entries = S.entries;
        for (const Part& p : parts) {
            const bool final = p.to >= teams.size();
            s.launched.push_back({p.solo ? 0 : p.J, p.Q, p.weights > 0, (int)(p.to - p.from), p.G, final ? blocks : 0});
            S.told = told + p.told; S.tops = tops + p.tops; S.T = p.T; S.teams = p.to - p.from; S.seg = p.seg; S.steps = p.steps; S.R = p.R; S.Q = p.Q; S.weights = p.weights; S.G = p.G; S.gates = p.gates;
            S.targets = final ? targets : 0; S.entries = final ? entries : 0;
            void* args[] = {&S};
            const cudaError_t e = cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(sweep_kernel(p.solo, p.J)), dim3(p.G), dim3(NT), args, p.smem, at::cuda::getCurrentCUDAStream());
            TORCH_CHECK(e == cudaSuccess, "a sweep's launch: ", cudaGetErrorString(e));
        }
    }
    virtual int totals() const { return asks(); }                        // how many sums there are to tell
    // the walks alone, of a question without targets of its own
    void walk_only() {
        s.launched.clear(); free_first();
        if (teams.empty()) return;
        int64_t hold = 0; const int64_t ints = walks_told(hold), head = (ints + 63) & ~63ll;
        s.words.resize(ints); walks_write(s.words.data());
        block = torch::empty({head + hold}, s.f32()); told = reinterpret_cast<int*>(block.data_ptr<float>());
        TORCH_CHECK(cudaMemcpyAsync(told, s.words.data(), 4 * ints, cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream()) == cudaSuccess, "a sweep's tables");
        walks_launch(SweepArgs{told, told, block.data_ptr<float>() + head, told, rd<short>(f.d_jump), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, K, W, 0, 0, 0, 0, 0, 0, 0, f.signs, 0, wide, share, across, blocks, aseg, 0, 0, 0});
    }
    void keep() {
        if (!fits) { s.over.assign((n + 1) * B, Mask{}); s.under.assign((n + 1) * B, Mask{}); }
        for (int64_t b = 0; b < B; b++) {
            if (high < last) std::copy_n(&at(high + 1, b), last - high, &s.over[boundary(high + 1, b)]);
            if (bottom < low) std::copy_n(&at(bottom, b), low - bottom, &s.under[boundary(bottom, b)]);
        }
        s.held = std::move(x); s.B = B; s.high = std::max(high, last); s.low = std::min(low, bottom); s.freed = std::min(freed, need);
    }

    // ---- the scores
    struct Batch { Numbers of; int64_t from; int count, first, rows, most; RowsOf one; int at_once; };                    // rows of one kind of numbers: how many `RowsOf` tell them, from which on; the first, how many; as `ScoreArgs`' (at_once 0: they are of several groups)
    std::vector<Batch> batches;
    // the vectors, natural logs, and which of them a class of a row has (-1: none), for another's scoring kernel; a class of one token is its own
    Sweep::Answer vectors(const Group& now) {
        const int C = h.C;
        const torch::Tensor of = at::empty({2, (int64_t)R, (int64_t)C}, at::TensorOptions(at::kInt).pinned_memory(true));
        int* const w = of.data_ptr<int>();
        bool alone = false;
        for (int64_t r = 0; r < R; r++) {
            std::vector<int> first((r + 1 < R ? first_entry[r + 1] : (int)entries) - first_entry[r], -1);                    // the first stored class of a way
            for (int k = 0; k < C; k++) {
                const int way = by_way() ? maps[(int64_t)map_of[r] * C + k] : f.sign[k];
                int &a = w[r * C + k], &own = w[(R + r) * C + k];
                a = own = -1;
                if (way < 0) continue;
                if (h.stored[k]) { if (first[way] < 0) first[way] = k; a = first_entry[r] + way; own = first[way]; }
                else { a = (int)entries + first_entry[r] + way; own = k; alone = true; }
            }
        }
        if (!entries) return {ln, torch::full({1, (int64_t)now.N}, NEG, s.f32()), of.to(s.theta.device(), torch::kInt, true)};
        // (the exponentials nobody reads any more: the vectors again in their place, or let go of)
        const torch::Tensor first = pair.narrow(0, 0, floats), v = alone ? first.mul_(LN2) : first.mul(LN2);
        if (alone) pair.narrow(0, floats, floats).copy_(v);
        return {ln, (alone ? pair.narrow(0, 0, 2 * floats) : v).view({alone ? 2 * entries : entries, (int64_t)now.N}), of.to(s.theta.device(), torch::kInt, true)};
    }
    Sweep::Answer score() {
        if (!R) return {ln, {}, {}};
        if (handed) return vectors(groups[0].second);
        if constexpr (EVIDENCE) if (s.of_slots()) {
            std::vector<std::pair<int64_t, int>> of;
            for (const auto& [g, ts] : targets) for (const Target& o : ts) of.push_back({o.b, o.t});
            return {ln, s.slot_rows(of, logs, told + a_row, by_way() ? reinterpret_cast<const short*>(told + a_maps) : rd<short>(f.d_sign), total, in_order ? nullptr : told + a_place, reinterpret_cast<const long long*>(told + a_from), cand), {}};
        }
        const torch::Tensor out = torch::empty({(int64_t)R, has(cand) ? cand.size(2) : (int64_t)h.V}, s.f32());
        for (const Batch& b : batches) score_rows(b.of, h, b.count, b.first, b.rows, [&](auto& P) {
            P.of = reinterpret_cast<const RowsOf*>(told + a_of) + b.from; P.map = by_way() ? reinterpret_cast<const short*>(told + a_maps) : rd<short>(f.d_sign); P.row = told + a_row; P.place = in_order ? nullptr : told + a_place;
            P.total = total; P.part = sums; P.out = out.data_ptr<float>(); P.most = b.most; P.one = b.one; P.at_once = b.at_once; P.bare = s.evidence ? 1 : 0;
            if (!has(cand)) return;
            P.KC = cand.size(2); P.stride = cand.stride(2); P.from = reinterpret_cast<const long long*>(told + a_from); P.few = any_few ? told + a_few : nullptr;
            if (cand.scalar_type() == torch::kLong) P.wide = reinterpret_cast<const long long*>(rd<int64_t>(cand)); else P.tokens = rd<int>(cand);
        });
        if constexpr (EVIDENCE) if (s.evidence) {
            std::vector<std::pair<int64_t, int>> of;
            for (const auto& [g, ts] : targets) for (const Target& o : ts) of.push_back({o.b, o.t});
            return {ln, s.by_weight(out, of, in_order ? nullptr : told + a_place, reinterpret_cast<const long long*>(told + a_from), cand, spread), {}};
        }
        return {ln, out, {}};
    }
};

std::optional<Sweep::Answer> Sweep::answer(const torch::Tensor& data, const torch::Tensor& missing, const torch::Tensor& asked, const std::vector<torch::Tensor>& tokens, torch::Tensor cand, bool whole) {
    Question q(*this);
    if (!q.read(data, missing, asked)) return std::nullopt;
    q.reach(); q.reuse();
    if (!q.small_enough()) return std::nullopt;
    c10::cuda::CUDAGuard guard(theta.device());
    q.allocate(); q.walks(); q.ask();
    if (!q.divide()) return std::nullopt;
    have(q);
    q.launches(std::move(cand), whole, tokens);
    if (once) B = 0; else q.keep();
    return q.score();
}

}  // namespace

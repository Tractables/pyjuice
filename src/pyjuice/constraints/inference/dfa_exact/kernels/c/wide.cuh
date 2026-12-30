// Any question about a plain chain under an automaton of MANY columns (prefix.cu, which this is a part of, in a module of its own: WIDE), what `sweep.cuh` is where there are few: the same two tables
//
//   above[l][q][j]   what stands above the latent j of variable l: the strings of the variables before it that lead the automaton to column q
//   below[l][q][i]   what stands below the latent i of variable l - 1: those of variable l on, from column q
//
// but a level's are made by many CTAs, each some columns' (`steps.cuh`), and what the automaton does lies on the device: its steps by the column they lead to and by the one they come from, and its class
// sets by the signs in them. The host tells which columns a sample can be at where they are few (LIST), and else that all are made; what does not count is -inf there by itself. With nothing observed before a
// variable, or from one on, they are every sample's, and kept for the session: every column's (of many latents a kernel of its own makes them: `pf_free_kernel`). A sample's own are packed, those of the columns it can be at alone, one after the other: decoding, a sample is
// at one column behind its last token, or at a few, of hundreds.
//
// A target is told in three steps more: its variable's steps of the automaton are cut into PARTS, some of one class set each; what stands beside each part, for every latent, then the sum of the parts a
// SIGN is in (the classes that lead on alike), and the sum of all, p(evidence, constraint). Or, where few steps of the automaton lead on from where the sample is, the host tells the WAYS in which classes
// take them, and which each is, and a way's vector is made of these at once. Everything is log2.
#pragma once
#include "steps.cuh"

namespace {

constexpr int LIST = 64;                 // columns that are told one by one, at most
constexpr int PART = 32;                 // steps of the automaton of one part, at most
constexpr int MANY = 4096;               // the most columns of a boundary
constexpr int TOLD = 28;                 // ints of a target
constexpr int FEW_WAYS = 1 << 12;        // steps of the automaton times signs that take them which the host sorts by way, for a question's targets (some 10 us)
constexpr int FREE_FROM = 384;           // the latents from which on levels with nothing observed are made by tiles of the parameters (`pf_free_kernel`), not by steps. MEASURED, 63 levels under automata of
                                         // 112, 405 and 745 columns, us: 256 latents 485, 586, 1,043 against 358, 486, 850; 384 latents 534, 682, 1,285 against 555, 882, 1,526; 1,024 957, 1,608, 4,442 against 1,937, 3,235, 7,440

// How a level's values follow, up: what stands below level l, from level l + 1, across variable l; or down: what stands above it, from level l - 1, across variable l - 1
struct WayT {
    const float* matrix; const float* masses; const float* probs; long long step;           // the sum's parameters [inputs][outputs]; of the variable between: the masses of its sets, log2 [sets][inputs]; its distributions, the next latent's `step` on
    long long from, to;                  // where the values it starts from begin among a sample's, and its own
    const int* first; const int* edges;  // the automaton's steps across the variable: a column's first; {the column at the other end << 16 | the class set}
    int inputs, outputs, pad[2];
};
static_assert(sizeof(WayT) == 80);
// What is made at once, as it is told: some columns of a level (way: its number among `ways`); where its values go, and those it starts from are (UNIT floats a unit, among the samples'; -1: those with nothing
// observed); a token there and its sign (-1: missing), its level | how many steps the level before has; its first step; its columns and those at the other end (where a list of them begins, its count first;
// -1: all), and whether those at the other end are all there is, a row each, in order (else there is one for every column). way < 0: a target's (`to` its number): `Phase`
struct WideT { int way, to, from, rows, token, sign, level, before, first, mine, other, packed; };
static_assert(sizeof(WideT) == 48);
constexpr int FIRST = 1 << 15;           // set in a list's column: it is the first of its 32
// Some columns, bits; and which of them, in order, a column is: by its word how many come before that
struct Places {
    unsigned* bits; unsigned char* before;
    static constexpr int BYTES = MANY / 8 + MANY / 32;
    __device__ __forceinline__ explicit Places(char* p) : bits(reinterpret_cast<unsigned*>(p)), before(reinterpret_cast<unsigned char*>(p + MANY / 8)) {}
    __device__ __forceinline__ bool has(int q) const { return bits[q >> 5] >> (q & 31) & 1; }
    __device__ __forceinline__ int of(int q) const { return before[q >> 5] + __popc(bits[q >> 5] & ((1u << (q & 31)) - 1)); }
    // those of a list, whose lanes write theirs once the bits are 0
    __device__ __forceinline__ void put(const unsigned short* list, int tid) const {
        if (tid >= LIST || tid >= __ldg(list)) return;
        const int e = __ldg(list + 1 + tid), q = e & (FIRST - 1); atomicOr(bits + (q >> 5), 1u << (q & 31));
        if (e & FIRST) before[q >> 5] = (unsigned char)tid;
    }
};
enum Phase { PARTS = -1, SIGNS_OF = -2, CLOSE = -3, WAYS_OF = -4 };

// free: the values with nothing observed. member: which signs a class set has [sets][words]. parts {class set, its first step, how many}, whose steps are {column | the
// next one << 16}; by variable and sign the parts it is in, among the variable's. own: the targets' own ways, where the steps of each begin [ways + 1], and these, as a part's; and their own parts, as
// those, but that each has its first step among `own`
struct WideArgs : StepArgs {
    const WideT* works; const int* work; const WayT* ways; const unsigned short* lists; float* free;
    const unsigned* member; const int4* parts; const int* part_steps; const int* sign_first; const int* sign_parts; const int* own; int words;
};
// a target's ints: {the first float of what stands above it, below it}, {what its classes weigh, or its token}, {how far on the next latent's token probability is, the token (-1: missing), its sign, the
// latents}, {its variable's first part, or -1 - where its own begin, how many, its columns, the next ones}, {where its parts' vectors go, its signs'}, {its first entry (-1: p(evidence, constraint) alone), the row of `ln`, its signs' first,
// how many vectors it has, its ways among `own` (-1: a vector a sign)}, {whether what stands above it, below it, is of its columns alone, packed}. The steps of its own parts and ways are {row above | row below << 16}
struct AskedT { long long above, below, weight; int stride, token, sign, N, part0, parts, mine, other; long long scratch, to; int entry, row, signs0, vectors, own, packed[2], pad[3]; };
static_assert(sizeof(AskedT) == 4 * TOLD);

struct WideStep : Steps<WideStep> {
    static constexpr bool WEIGHED = true;
    const WideArgs& A; int* sC; const Places there; WideT h; int piece; float* to;                // the rows' edges; the columns at the other end that count; where the values go, those of all rows
    static int own(int rows, int inputs, int outputs, int edges, bool kept) { return Steps::bytes(rows, inputs, outputs, edges, kept) + 4 * rows + Places::BYTES + 32; }
    __device__ WideStep(const WideArgs& A, char* p, int tid) : Steps(A, p, tid), A(A), sC(reinterpret_cast<int*>(p)), there(p + 4 * A.rows) { sV = reinterpret_cast<float*>(p + ((4 * A.rows + Places::BYTES + 15) & ~15)); }

    __device__ __forceinline__ int2 edges_of(int r, int) const { return make_int2(0, sC[r]); }
    __device__ __forceinline__ float4 inputs(int r, int q, int part, float& m, int& some) const { return gather(r, q, part, m, some); }
    __device__ __forceinline__ float4 logs_of(int r, int q) const { return in_logs(r, q); }
    __device__ __forceinline__ float* row_at(int r) const { return to + (long)sQ[r].y * n_outputs; }
    __device__ __forceinline__ float* values(int at, long long free) const { return at < 0 ? A.free + free : A.values + (long)at * UNIT; }

    // which it is; then what it says, and all that it takes before the values: while the steps before are being made
    __device__ __forceinline__ void head(int k) {
        const int4* const p = reinterpret_cast<const int4*>(A.works + __ldg(A.work + k)); const int4 a = __ldg(p), b = __ldg(p + 1), c = __ldg(p + 2);
        h = WideT{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w}; level = h.level; piece = k - h.first;
    }
    __device__ __forceinline__ void fetch() {
        WayT v; { const int4* const p = reinterpret_cast<const int4*>(A.ways + h.way); int4* const to = reinterpret_cast<int4*>(&v);
#pragma unroll
        for (int i = 0; i < 5; i++) to[i] = __ldg(p + i); }
        const int tiles = (h.rows + A.rows - 1) >> lt, column = piece < tiles ? 0 : piece / tiles, row0 = (piece - column * tiles) << lt;
        rows = min(A.rows, h.rows - row0); shape(v.inputs, v.outputs, column * A.outputs, v.matrix);
        from_a = reinterpret_cast<const float4*>(values(h.from, v.from)); from_z = reinterpret_cast<const float4*>(v.masses); to = values(h.to, v.to); weighed = h.token >= 0;
        if (tid < A.rows) {
            const int q = tid >= rows ? 0 : h.mine < 0 ? row0 + tid : __ldg(A.lists + h.mine + 1 + row0 + tid) & (FIRST - 1), e = __ldg(v.first + q);
            sQ[tid] = make_int2(e, row0 + tid); sC[tid] = tid < rows ? __ldg(v.first + q + 1) - e : 0; sM[tid] = ordered(LOW);
        }
        if (h.other >= 0 && tid < MANY / 32) there.bits[tid] = 0;
        if (weighed) for (int k = 4 * tid; k < v.inputs; k += 4 * NT) store4(sZ + k, logp4(across4(v.probs + h.token + k * v.step, (int)v.step)));
        copy_parameters();
        __syncthreads();
        if (h.other >= 0) there.put(A.lists + h.other, tid);
        int most = 0;
#pragma unroll 4
        for (int r = 0; r < A.rows; r++) most = max(most, sC[r]);
        __syncthreads();
        for (int j = tid; j < most << lt; j += NT) {
            const int r = j & (A.rows - 1), x = j >> lt;
            if (x >= sC[r]) continue;
            const int e = __ldg(v.edges + sQ[r].x + x), q = (unsigned)e >> 16, set = e & 0xffff;
            const bool on = (h.other < 0 || there.has(q)) && (h.token < 0 || __ldg(A.member + (long)set * A.words + (h.sign >> 5)) >> (h.sign & 31) & 1);
            sE[r * A.edges + x] = on ? make_int2((int)((long)(h.packed ? there.of(q) : q) * v.inputs >> 2), h.token < 0 ? (int)((long)set * v.inputs >> 2) : NONE) : make_int2(NONE, NONE);
        }
        share(most);
        __syncthreads();
    }
};

// A target's steps, each a warp's parts or signs, for some latents
struct WideAsked {
    const WideArgs& A; const SweepArgs& Q; const int tid, lane, w; AskedT a; const Places above, below; float* const sW; int* const sP;     // (its columns, and the next ones; the steps of the warps' parts that count)
    int r, k0, k, turn, first, many, set; bool on;
    static constexpr int own() { return 2 * Places::BYTES + 4 * WARPS + 4 * PART * WARPS + 64; }
    __device__ WideAsked(const WideArgs& A, const SweepArgs& Q, char* raw, int tid) : A(A), Q(Q), tid(tid), lane(tid & 31), w(tid >> 5), above(raw), below(raw + Places::BYTES), sW(reinterpret_cast<float*>(raw + 2 * Places::BYTES)), sP(reinterpret_cast<int*>(sW + WARPS)) {}
    __device__ __forceinline__ void fetch(int target, int phase, int piece) {
        r = target; const int4* const p = reinterpret_cast<const int4*>(Q.asked + (long)r * TOLD); int4* const to = reinterpret_cast<int4*>(&a);
#pragma unroll
        for (int i = 0; i < TOLD / 4; i++) to[i] = __ldg(p + i);
        k0 = piece % Q.across * WIDE; turn = piece / Q.across; k = k0 + 4 * lane; first = many = set = 0; on = false;
        if (phase == PARTS && a.part0 < 0) {
            const int i = WARPS * turn + w; const int* const p = A.own - 1 - a.part0 + 3 * i;
            if (i < a.parts) { set = __ldg(p); first = __ldg(p + 1); many = __ldg(p + 2); on = true; }
        } else if (phase == PARTS) {
            if (tid < MANY / 32) { above.bits[tid] = a.mine < 0 ? ~0u : 0u; below.bits[tid] = a.other < 0 ? ~0u : 0u; }
            __syncthreads();
            if (a.mine >= 0) above.put(A.lists + a.mine, tid);
            if (a.other >= 0) below.put(A.lists + a.other, tid);
            const int i = WARPS * turn + w;
            if (i < a.parts) {
                const int4 x = __ldg(A.parts + a.part0 + i); set = x.x; first = x.y; many = x.z;
                on = a.token < 0 || __ldg(A.member + (long)set * A.words + (a.sign >> 5)) >> (a.sign & 31) & 1;
            }
        } else if (phase == SIGNS_OF) {
            const int g = WARPS * turn + w;
            if (g < a.vectors) { first = __ldg(A.sign_first + a.signs0 + g); many = __ldg(A.sign_first + a.signs0 + g + 1) - first; on = true; }
        } else if (phase == WAYS_OF) {
            const int g = WARPS * turn + w;
            if (g < a.vectors) { const int e0 = __ldg(A.own + a.own + g); first = a.own + a.vectors + 1 + e0; many = __ldg(A.own + a.own + g + 1) - e0; on = true; }
        }
        __syncthreads();
    }
    // a part's steps, all the automaton takes across the variable by its class set: those between columns that count, by the rows of these, one after the other
    __device__ __forceinline__ void steps_that_count() {
        static_assert(PART <= 32);
        if (!on) return;
        const int e = lane < many ? __ldg(A.part_steps + first + lane) : 0; int q = e & 0xffff, q1 = (unsigned)e >> 16;
        const bool is = lane < many && above.has(q) && below.has(q1); const unsigned live = __ballot_sync(FULL, is);
        if (is) {
            if (a.packed[0]) q = above.of(q);
            if (a.packed[1]) q1 = below.of(q1);
            sP[PART * w + __popc(live & ((1u << lane) - 1))] = q | q1 << 16;
        }
        many = __popc(live);
        __syncwarp();
    }
    // what stands beside `many` steps of the automaton from `steps` on ({row above | row below << 16}; HERE: in shared memory), for the lane's latents
    template <bool HERE> __device__ __forceinline__ float4 beside(const int* steps) const {
        const bool mine = on && k < a.N; Acc4 v; v.clear();
        const float* const x0 = reinterpret_cast<const float*>(a.above) + k; const float* const y0 = reinterpret_cast<const float*>(a.below) + k;
        for (int j = 0; mine && j < many; j += 8) {
            int e[8]; float4 x[8], y[8];
#pragma unroll
            for (int u = 0; u < 8; u++) e[u] = j + u < many ? HERE ? steps[j + u] : __ldg(steps + j + u) : -1;
#pragma unroll
            for (int u = 0; u < 8; u++) { const bool is = j + u < many; x[u] = is ? load4(x0 + (long)(e[u] & 0xffff) * a.N) : all4(NEG); y[u] = is ? load4(y0 + (long)((unsigned)e[u] >> 16) * a.N) : all4(0.f); }
#pragma unroll
            for (int h = 0; h < 8; h += 4) { const float4 z[4] = {add4(x[h], y[h]), add4(x[h + 1], y[h + 1]), add4(x[h + 2], y[h + 2]), add4(x[h + 3], y[h + 3])}; v.add(z); }
        }
        return mine ? v.log() : all4(NEG);
    }
    // of the parts, their vectors; and what they are of p(evidence, constraint)
    __device__ __forceinline__ void parts(int piece) {
        if (a.part0 >= 0) steps_that_count();
        const bool mine = on && k < a.N; const float4 y = a.part0 < 0 ? beside<false>(A.own + first) : beside<true>(sP + PART * w); Acc all; all.clear();
        if (k < a.N) {
            if (a.entry >= 0 && a.own < 0 && WARPS * turn + w < a.parts) store4(Q.moved + a.scratch + (long)(WARPS * turn + w) * a.N + k, y);
            const float* const weight = reinterpret_cast<const float*>(a.weight);
            const float4 z = !mine ? y : add4(y, a.token < 0 ? ask4(weight + (long)set * a.N + k) : logp4(across4(weight + (long)k * a.stride, a.stride)));
            all.add(z.x); all.add(z.y); all.add(z.z); all.add(z.w);
        }
        const float x = lanes_log(all);
        if (lane == 0) sW[w] = x;
        __syncthreads();
        if (w) return;
        Acc s; s.clear(); s.add(lane < WARPS ? sW[lane] : NEG);
        const float z = lanes_log(s);
        if (lane == 0) Q.part[(long)r * Q.blocks + piece] = z;
    }
    // the signs' vectors, from their parts'
    __device__ __forceinline__ void signs() const {
        if (!on) return;
        const int g = WARPS * turn + w; Acc4 v; v.clear();
        const float* const from = Q.moved + a.scratch + k;
        for (int j = 0; k < a.N && j < many; j += 8) {
            int p[8]; float4 x[8];
#pragma unroll
            for (int u = 0; u < 8; u++) p[u] = j + u < many ? __ldg(A.sign_parts + first + j + u) : -1;
#pragma unroll
            for (int u = 0; u < 8; u++) x[u] = p[u] >= 0 ? load4(from + (long)p[u] * a.N) : all4(NEG);
#pragma unroll
            for (int h = 0; h < 8; h += 4) { const float4 z[4] = {x[h], x[h + 1], x[h + 2], x[h + 3]}; v.add(z); }
        }
        keep(g, k < a.N ? v.log() : all4(NEG));
    }
    __device__ __forceinline__ void ways() const { if (on) keep(WARPS * turn + w, beside<false>(A.own + first)); }
    // vector g
    __device__ __forceinline__ void keep(int g, float4 y) const {
        const float top = wmax(fmaxf(max4(y), LOW)); const long at = a.to + (long)g * a.N + k;
        if (k < a.N) store4(Q.logs + at, y);
        if (Q.across > 1) { if (lane == 0) atomicMax(Q.peak + a.entry + g, ordered(top)); return; }
        if (k < a.N) store4(Q.vec + at, amount4(y, top));
        if (lane == 0) Q.top[a.entry + g] = top;
    }
    // the sum of what the parts are (its first piece), and, where the latents were shared, the vectors as exponentials
    __device__ __forceinline__ void close(int piece) const {
        if (!piece && !w) {
            Acc s; s.clear();
            for (int i = lane, n = (a.parts + WARPS - 1) / WARPS * Q.across; i < n; i += 32) s.add(*const_cast<const volatile float*>(Q.part + (long)r * Q.blocks + i));
            const float y = lanes_log(s);
            if (lane == 0) { Q.total[r] = y; if (Q.ln) Q.ln[a.row] = y * LN2; }
        }
        const int g = WARPS * turn + w;
        if (Q.across == 1 || a.entry < 0 || g >= a.vectors) return;
        const float top = fmaxf(unordered(*const_cast<const volatile int*>(Q.peak + a.entry + g)), LOW); const long at = a.to + (long)g * a.N + k;
        if (k < a.N) store4(Q.vec + at, amount4(load4(Q.logs + at), top));
        if (k0 + lane == 0) Q.top[a.entry + g] = top;
    }
};

__global__ void __launch_bounds__(NT, 2) pf_wide_kernel(const WideArgs A, const SweepArgs Q) {                 // CTA: steps in turn
    extern __shared__ __align__(16) float raw[];
    const int tid = threadIdx.x;
    WideStep s(A, reinterpret_cast<char*>(raw), tid); WideAsked t(A, Q, reinterpret_cast<char*>(raw), tid);
    for (int k = blockIdx.x; k < A.count; k += A.G) {
        s.head(k);
        if (s.h.way >= 0) { s.fetch(); s.wait(s.h.level, s.h.before); s.run(); }
        else {
            t.fetch(s.h.to, s.h.way, s.piece); s.wait(s.h.level, s.h.before);
            if (s.h.way == PARTS) t.parts(s.piece); else if (s.h.way == SIGNS_OF) t.signs(); else if (s.h.way == WAYS_OF) t.ways(); else t.close(s.piece);
        }
        s.tell_done();
    }
}

// -------------------------------------------------------------------------------------------------
// LEVELS WITH NOTHING OBSERVED, one after another: what a session's first question needs of a text that nobody has begun, all of it. Such a level is made at every column of its boundary, a product of
// [columns][inputs] and the sum's parameters [inputs][outputs]; of many latents the steps above, which read the parameters anew for every four columns, wait for these. Here every CTA keeps a TILE of them
// in shared memory, one of `a` parts of the inputs times one of `b` parts of the outputs, for as many levels as share them (a chain whose sums are tied: all), and multiplies it with the inputs of one of
// `g` parts of the columns. A level takes two turns, after each of which all wait for all:
//
//   MOVE   a CTA some latents: what the products of the level before add up to there, as logs, where these go; then the next sum's inputs, for every column the terms of the automaton's steps into it
//   SUM    a CTA its tile: eight columns and eight outputs a thread
//
// A column's inputs are 2^UP1 times as large as relative to a bound of the largest: the most that the columns it leads to can have, times the most of the sets. What a sum may have lost so is made again in logs.
struct FreeT {
    const float* matrix; const float* masses; const float* from; float* to; const int* first; const int* edges; const int* order;      // as `WayT`'s, but `edges`: those of the level alone; its columns, those of the most steps first
    int inputs, outputs, there, here;    // of the sum; the columns it starts from, and its own
    int steps, base, flags;              // the automaton's between, the first one's number; whether its parameters are others than the level's before, whether its masses are, << 1, which of `peaks` these' are, << 2
    int from_row, to_row, pad;           // how far on the next column's values begin, there and here
};
static_assert(sizeof(FreeT) == 96);
// x: a level's inputs, y: parts of its products [a], both by J latents: [K / J][W][J], whose columns are in the level's `order`: what a CTA reads or writes lies in long runs (32 bytes at a time the L2 gives
// half of what it can). tops: the largest of a column's parts [2, in turns][a][W], as bits; lost: whether a column has an input less than KEPT [2][W]; peaks: the largest mass of a set [2][sets], given: the
// largest value of a column that the first level starts from [W], both `ordered`
struct FreeArgs {
    const FreeT* levels; float* x; float* y; int* tops; int* lost; int* peaks; int* given;
    int count, a, b, g, I, O, J, K, W, sets, most, keeps, G, fours;      // I, O: the inputs and outputs of a tile; J: the latents of a MOVE; K: the most latents; W: a multiple of eight; most: the most steps of a level; keeps: whether a CTA has room for the masses all the time; fours: of a tile's inputs that its threads multiply between two waits, even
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
// log2 of output o of a level's sum for its column q, in logs, all of it read anew
__device__ __noinline__ float exact_level(const FreeT* level, int q, int o) {
    const FreeT v = *level; const int e0 = v.first[q] - v.base, e1 = v.first[q + 1] - v.base; Acc all; all.clear();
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
        const float4 y = s.log(); const float* const c = v.matrix + (long)k * v.outputs + o;
        all.add(y.x + logp(c[0])); all.add(y.y + logp(c[v.outputs])); all.add(y.z + logp(c[2l * v.outputs])); all.add(y.w + logp(c[3l * v.outputs]));
    }
    return all.log();
}

struct Free {
    const FreeArgs& A; const int tid, me, jq, lj, w4, k0, pg, pb, pa, across; const bool moves, sums;                                    // jq: fours of a MOVE's latents, 2^lj; k0: the first of them; pa, pb, pg: a SUM's parts; across: the MOVEs
    float* const sT; float* const sH; int* const sO; float* const sS; int* const sF; int* const sE; float* const sQ; float* const sB; float* const sN; int* const sM; float* const sX;
    __device__ __forceinline__ Free(const FreeArgs& A, float* raw, const FreeRoom& at, int tid, int me)
        : A(A), tid(tid), me(me), jq(A.J >> 2), lj(lg2(A.J >> 2)), w4((A.W + 4) & ~3), k0(A.J * me), pg(me / (A.a * A.b)), pb(me % A.b), pa(me / A.b % A.a), across((A.K + A.J - 1) / A.J), moves(A.J * me < A.K), sums(me < A.a * A.b * A.g),
          sT(raw), sH(raw + at.bounds), sO(reinterpret_cast<int*>(raw + at.order)), sS(raw + at.masses), sF(reinterpret_cast<int*>(raw + at.first)), sE(reinterpret_cast<int*>(raw + at.steps)), sQ(raw + at.peaks),
          sB(raw + at.values), sN(raw + at.tops), sM(reinterpret_cast<int*>(raw + at.rows)), sX(raw + at.inputs) {}
    __device__ __forceinline__ FreeT level(int i) const {
        FreeT v; const int4* const p = reinterpret_cast<const int4*>(A.levels + i); int4* const to = reinterpret_cast<int4*>(&v);
#pragma unroll
        for (int k = 0; k < 6; k++) to[k] = __ldg(p + k);
        return v;
    }
    __device__ __forceinline__ void clear(int* at, int n, int to) const { for (long e = (long)me * NT + tid; e < n; e += (long)A.G * NT) at[e] = to; }
    __device__ __forceinline__ int* peaks_of(const FreeT& v) const { return A.peaks + (v.flags >> 2) * A.sets; }
    // its tile of a level's parameters, of eight outputs the first four before the others': what the lanes of a warp read at once lies side by side
    __device__ __forceinline__ void tile(const FreeT& v) const {
        const int oq = A.O >> 2, n = A.I * oq, i0 = pa * A.I, o0 = pb * A.O;
        if (sums) for (int u = tid; u < n; u += 4 * NT) {
            float4 x[4];
#pragma unroll
            for (int j = 0; j < 4; j++) { const int at = u + j * NT, k = at / oq, o = o0 + 4 * (at - k * oq); x[j] = at < n && i0 + k < v.inputs && o < v.outputs ? ask4(v.matrix + (long)(i0 + k) * v.outputs + o) : all4(0.f); }
#pragma unroll
            for (int j = 0; j < 4; j++) { const int at = u + j * NT, k = at / oq, q = at - k * oq; if (at < n) store4(sT + 4 * (k * oq + (q & 1) * (oq >> 1) + (q >> 1)), x[j]); }
        }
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
        int t[2][FREE_PARTS], peak[2]; const int* const tops = A.tops + was * A.a * A.W;                                                       // (asked for with the first of the values)
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int c = tid + j * NT; peak[j] = i < A.count && c < A.sets ? peaks_of(v)[c] : 0;
#pragma unroll
            for (int p = 0; p < FREE_PARTS; p++) t[j][p] = c < rows ? i ? p < A.a ? tops[p * A.W + c] : 0 : p ? 0 : A.given[c] : 0;
        }
        for (int x = tid; x < units; x += NT) {
            const int c = x >> lj, k = k0 + 4 * (x & (jq - 1)), q = i ? order[c] : c, lost = i ? A.lost[was * A.W + c] : 0; float4 z[FREE_PARTS];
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
                    const int n = __ffs(small) - 1; const float e = exact_level(A.levels + i - 1, q, k + n);
#pragma unroll
                    for (int h = 0; h < 4; h++) if (h == n) r[h] = e;
                }
                z[0] = make_float4(r[0], r[1], r[2], r[3]);
                if (k < width) store4(u.to + (long)q * u.to_row + k, z[0]);
            }
            store4(sB + 4 * ((q << lj) + (x & (jq - 1))), z[0]);
        }
        auto top = [&](const int (&t)[FREE_PARTS], int c) {
            if (!i) return fmaxf(LOW, unordered(t[0]));
            float y = 0.f;
#pragma unroll
            for (int p = 0; p < FREE_PARTS; p++) y += __int_as_float(t[p]);
            return y > 0.f ? lg(y) - UP1 + bound[c] : LOW;
        };
#pragma unroll
        for (int j = 0; j < 2; j++) { const int c = tid + j * NT; if (c < rows) sN[i ? order[c] : c] = top(t[j], c); if (i < A.count && c < A.sets) sQ[c] = unordered(peak[j]); }
        for (int c = tid + 2 * NT; c < rows; c += NT) {
            int t1[FREE_PARTS];
#pragma unroll
            for (int p = 0; p < FREE_PARTS; p++) t1[p] = i ? p < A.a ? tops[p * A.W + c] : 0 : p ? 0 : A.given[c];
            sN[i ? order[c] : c] = top(t1, c);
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

__global__ void __launch_bounds__(NT) pf_free_kernel(const FreeArgs A) {
    extern __shared__ __align__(16) float raw[];
    auto grid = cooperative_groups::this_grid();
    const Free s(A, raw, FreeRoom(A.I, A.O, A.J, A.W, A.sets, A.most, A.keeps, A.fours), threadIdx.x, blockIdx.x);
    s.clear(A.lost, 2 * A.W, 0); s.clear(A.peaks, 2 * A.sets, ordered(LOW)); s.clear(A.given, A.W, ordered(LOW));
    grid.sync();
    FreeT v = s.level(0), u = v;
    s.tile(v); s.tables(v, 0);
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
        if (i + 1 < A.count) { if (v.flags & 1) s.tile(v); s.tables(v, i + 1); }
        grid.sync();
    }
}

// How levels are cut: the parts of a tile's sides and of the columns, as `FreeArgs`; G 0: a CTA has no room for them
struct FreeCut { int a = 0, b = 0, g = 0, I = 0, O = 0, J = 0, keeps = 0, fours = 0, G = 0, smem = 0; };
inline FreeCut cut_free(const std::vector<FreeT>& levels, int W, int sets, int most) {
    const void* const kernel = reinterpret_cast<const void*>(pf_free_kernel); const int sms = room_for(kernel, 1024).second; int N = 4, M = 4, J = 4; FreeCut best; double least = 1e300;
    for (const FreeT& v : levels) { N = std::max(N, v.inputs); M = std::max(M, v.outputs); }
    const int K = std::max(N, M);
    while ((K + J - 1) / J > sms) J *= 2;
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
                time += 12900 + (keeps ? 0 : 350) + 960. * a * v.there * (J >> 2) / NT;
                for (int r = 0; r < rows; r += once) {
                    const int re = std::min(once, rows - r), cells = re * oe, parts = std::min({SHARED_PARTS, I / 8, NT / cells}), share = (I / 8 + parts - 1) / parts * 2;
                    time += 244 * parts + 459 * ((share + fours - 1) / fours) + 1222. * share * cells * parts / NT + 4.75 * re * I;
                }
            }
            if (time < least) { least = time; best = {a, b, g, I, O, J, keeps, fours, std::max(a * b * g, (K + J - 1) / J), smem}; }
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
// Levels one after another, each from the one before, and how they are cut
struct FreeRun {
    std::vector<FreeT> levels; FreeCut cut; int sets = 0, W = 8, K = 4, most = 1; double work = 0;
    // whether they are made so: some, of many latents, for whose tiles a CTA has room. What they start from, where they go and the tables may be told later
    bool plan(std::vector<FreeT> all, int sets1) {
        levels = std::move(all); sets = sets1;
        for (const FreeT& v : levels) { W = std::max(W, (std::max(v.there, v.here) + 7) & ~7); K = std::max({K, v.inputs, v.outputs}); most = std::max(most, v.steps); work += (double)v.here * v.inputs * v.outputs; }
        if (K < FREE_FROM || levels.size() < 2) return false;
        cut = cut_free(levels, W, sets, most);
        return cut.G > 0;
    }
    int64_t size(int64_t* at = nullptr) const {                          // the floats of what the CTAs tell one another, where each of these begins: the levels, then as in `FreeArgs`
        const int64_t across = (K + cut.J - 1) / cut.J, each[7] = {(int64_t)(sizeof(FreeT) * levels.size() / 4), across * W * cut.J, cut.a * across * W * cut.J, 2ll * cut.a * W, 2ll * W, 2ll * sets, W};
        int64_t used = 0;
        for (int i = 0; i < 7; i++) { if (at) at[i] = used; used += (each[i] + 63) & ~63ll; }
        return used;
    }
    void launch(at::TensorOptions f32) {
        for (size_t i = 0; i < levels.size(); i++) {
            FreeT& v = levels[i]; const FreeT* const u = i ? &levels[i - 1] : nullptr;
            const bool other = !u || u->matrix != v.matrix || u->inputs != v.inputs || u->outputs != v.outputs, fresh = !u || u->masses != v.masses || u->inputs != v.inputs;
            v.flags = other | fresh << 1 | (u ? u->flags >> 2 ^ (int)fresh : 0) << 2;
        }
        const auto stream = at::cuda::getCurrentCUDAStream(); int64_t at[7]; const torch::Tensor block = torch::empty({size(at)}, f32); float* const o = block.data_ptr<float>(); auto ints = [&](int i) { return reinterpret_cast<int*>(o + at[i]); };
        TORCH_CHECK(cudaMemcpyAsync(o + at[0], levels.data(), sizeof(FreeT) * levels.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "a chain's levels with nothing observed");
        FreeArgs A{reinterpret_cast<const FreeT*>(o + at[0]), o + at[1], o + at[2], ints(3), ints(4), ints(5), ints(6), (int)levels.size(), cut.a, cut.b, cut.g, cut.I, cut.O, cut.J, K, W, sets, most, cut.keeps, cut.G, cut.fours};
        void* args[] = {&A};
        const cudaError_t e = cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(pf_free_kernel), dim3(cut.G), dim3(NT), args, cut.smem, stream);
        TORCH_CHECK(e == cudaSuccess, "levels with nothing observed: ", cudaGetErrorString(e));
    }
    std::array<int, 6> launched() const { return {-cut.a, cut.b, cut.g, (int)levels.size(), cut.G, cut.O}; }
};

// -------------------------------------------------------------------------------------------------

// Some columns of a boundary, in order; size < 0: it may be any of them
struct Few {
    int size = -1; const uint16_t* at = nullptr;                         // (somebody else's: a place's of `Fews`, until that is told another)
    const uint16_t* begin() const { return at; }
    const uint16_t* end() const { return at + std::max(size, 0); }
    bool operator==(const Few& o) const { return size == o.size && std::equal(begin(), end(), o.begin()); }
    static Few none() { return {0, nullptr}; }
    static Few first() { static const uint16_t zero = 0; return {1, &zero}; }                                                    // (the only column of a boundary at the ends)
};
inline bool within(const Few& a, const Few& b) { return b.size < 0 || a.size >= 0 && std::includes(b.begin(), b.end(), a.begin(), a.end()); }
// ... of many places: a column alone stands where its place does, more in a list that the place has from then on
struct Fews {
    struct Place { int16_t size = -1; uint16_t one = 0; int list = -1; };
    std::vector<Place> of; std::deque<std::array<uint16_t, LIST>> lists;
    void assign(int64_t places) { of.assign(places, Place{}); lists.clear(); }
    Few operator[](int64_t i) const { const Place& p = of[i]; return {p.size, p.size > 1 ? lists[p.list].data() : &p.one}; }
    void put(int64_t i, const Few& q) {
        Place& p = of[i]; p.size = q.size;
        if (q.size == 1) p.one = q.at[0];
        else if (q.size > 1) { if (p.list < 0) { p.list = lists.size(); lists.emplace_back(); } std::copy(q.begin(), q.end(), lists[p.list].begin()); }
    }
};

// An automaton by the columns of its boundaries, however many (`..queries.wide.tables_of`)
struct Table : Columns {
    int S, words, most_parts = 0; std::vector<int> width, state, place, after;           // the columns of a boundary [n + 1]; the state at a column [n][W]; a state's column [n + 1][S] (-1: none); its next state by a sign [signs][S]
    std::vector<int> first[2], edges[2], most[2];                        // the steps across a variable by the column they lead from (0), or to (1): a column's first [n][W + 1], {the column at the other end << 16 | the class set}; the most of a column
    std::vector<uint32_t> member; std::vector<std::vector<int>> signs_of;                              // the signs of a class set [sets][words], bits; one by one
    std::vector<int> part0, parts, signs0;                               // a variable's first part, how many it has; where its signs' lists begin
    torch::Tensor d_first[2], d_edges[2], d_member, d_parts, d_part_steps, d_sign_first, d_sign_parts;

    // width int32 [n + 1], columns int64 [n][W + 1], steps int32, state int32 [n][W], place int32 [n + 1][S], after int32 [signs][S], sign int16 [C], ptr int32 [sets + signs + 1], items int32, member bool [sets][signs]; on the host
    Table(const torch::Tensor& width1, const torch::Tensor& columns, const torch::Tensor& steps, const torch::Tensor& state1, const torch::Tensor& place1, const torch::Tensor& after1, const torch::Tensor& sign1, const torch::Tensor& ptr,
          const torch::Tensor& items, const torch::Tensor& has, torch::Device dev) : S(after1.size(1)) {
        auto copy = [](auto& to, const torch::Tensor& t) { using T = typename std::decay_t<decltype(to)>::value_type; to.assign(t.const_data_ptr<T>(), t.const_data_ptr<T>() + t.numel()); };
        n = columns.size(0); W = columns.size(1) - 1; C = sign1.numel(); signs = after1.size(0); sets = has.size(0); words = (signs + 31) / 32;
        copy(width, width1); copy(state, state1); copy(place, place1); copy(after, after1); copy(edges[0], steps); copy(set_ptr, ptr); copy(set_items, items);
        const short* const g = sign1.const_data_ptr<short>(); sign.assign(g, g + C);
        const int64_t* const c = columns.const_data_ptr<int64_t>(); first[0].assign(c, c + columns.numel());
        first[1].assign((int64_t)n * (W + 1), 0); edges[1].resize(edges[0].size()); most[0].assign(n, 0); most[1].assign(n, 0);
        const bool* const m = has.const_data_ptr<bool>(); member.assign((int64_t)sets * words, 0); signs_of.resize(sets); auto& of = signs_of;
        for (int k = 0; k < sets; k++) for (int i = 0; i < signs; i++) if (m[(int64_t)k * signs + i]) { member[(int64_t)k * words + (i >> 5)] |= 1u << (i & 31); of[k].push_back(i); }
        std::vector<int> size(W + 1), by(sets + 1), many(signs + 1), all_parts, part_steps, sign_first, sign_parts; std::vector<std::array<int, 2>> own;
        for (int t = 0; t < n; t++) {
            const int* const a = &first[0][(int64_t)t * (W + 1)]; int* const b = &first[1][(int64_t)t * (W + 1)]; const int e0 = a[0], e1 = a[W];
            if (t && e0 == a[-(W + 1)] && e1 == a[-1]) {
                std::copy(b - (W + 1), b, b); for (int k : {0, 1}) most[k][t] = most[k][t - 1];
                part0.push_back(part0.back()); parts.push_back(parts.back()); signs0.push_back(signs0.back());
                continue;
            }
            std::fill(size.begin(), size.end(), 0);
            for (int e = e0; e < e1; e++) size[edges[0][e] >> 16]++;
            b[0] = e0;
            for (int q = 0; q < W; q++) { b[q + 1] = b[q] + size[q]; most[1][t] = std::max(most[1][t], size[q]); most[0][t] = std::max(most[0][t], a[q + 1] - a[q]); size[q] = b[q]; }
            for (int q = 0; q < W; q++) for (int e = a[q]; e < a[q + 1]; e++) edges[1][size[edges[0][e] >> 16]++] = q << 16 | (edges[0][e] & 0xffff);
            if (t) {                                                     // (as the last variable's: most are; those may be its own steps: `..queries.automaton.column_steps`)
                const int* const z = a - (W + 1); bool same = e0 != z[0] && e1 - e0 == a[0] - z[0] && std::equal(edges[0].begin() + e0, edges[0].begin() + e1, edges[0].begin() + z[0]);
                for (int q = 0; same && q <= W; q++) same = a[q] - e0 == z[q] - z[0];
                if (same) { part0.push_back(part0.back()); parts.push_back(parts.back()); signs0.push_back(signs0.back()); continue; }
            }
            // its steps by the set, PART of one at most a part's; then every sign's parts
            const int p0 = all_parts.size() / 4, s0 = part_steps.size();
            std::fill(by.begin(), by.end(), 0);
            for (int e = e0; e < e1; e++) by[(edges[0][e] & 0xffff) + 1]++;
            for (int k = 0; k < sets; k++) by[k + 1] += by[k];
            part_steps.resize(s0 + e1 - e0); own.clear();
            for (int k = 0; k < sets; k++) for (int i = by[k]; i < by[k + 1]; i += PART) { all_parts.insert(all_parts.end(), {k, s0 + i, std::min(PART, by[k + 1] - i), 0}); own.push_back({(int)own.size(), k}); }
            for (int q = 0; q < W; q++) for (int e = a[q]; e < a[q + 1]; e++) part_steps[s0 + by[edges[0][e] & 0xffff]++] = q | (edges[0][e] >> 16) << 16;
            part0.push_back(p0); parts.push_back(own.size()); signs0.push_back(sign_first.size()); most_parts = std::max(most_parts, parts.back());
            std::fill(many.begin(), many.end(), 0);
            for (const auto& [p, k] : own) for (int i : of[k]) many[i + 1]++;
            const int z0 = sign_parts.size();
            for (int i = 0; i < signs; i++) many[i + 1] += many[i];
            for (int i = 0; i <= signs; i++) sign_first.push_back(z0 + many[i]);
            sign_parts.resize(z0 + many[signs]);
            for (const auto& [p, k] : own) for (int i : of[k]) sign_parts[z0 + many[i]++] = p;
        }
        Parcel p;
        for (int k : {0, 1}) { p.add(d_first[k], first[k]); p.add(d_edges[k], edges[k]); }
        p.add(d_member, member); p.add(d_parts, all_parts); p.add(d_part_steps, part_steps); p.add(d_sign_first, sign_first); p.add(d_sign_parts, sign_parts); p.add(d_sign, sign1); p.add(d_ptr, ptr); p.add(d_items, items);
        p.send(dev);
    }
    int next(int t, int sign, int q) const { return place[(int64_t)(t + 1) * S + after[(int64_t)sign * S + state[(int64_t)t * W + q]]]; }
    mutable torch::Tensor d_order[2];                                    // (made when first asked for)
    const int* order(int down) const {
        if (!d_order[down].defined()) { std::vector<int> all = most_steps_first(first[down].data(), n, W); Parcel p; p.add(d_order[down], all); p.send(d_first[down].device()); }
        return rd<int>(d_order[down]);
    }
};

// A session's questions of any kind
struct Wide : Sweep {
    std::shared_ptr<const Table> t;
    torch::Tensor blank, blank_above, ways;                              // the values with nothing observed: below every level [size], and above [size_above], which decoding from left to right never asks for:
                                                                         // made room for when a question does; `WideArgs::ways`
    std::vector<int64_t> above_at, below_at; int64_t size = 0, size_above = 0;                         // where a level's values begin among those with nothing observed, floats from the first of `blank` on
    // (`values`, `rooms`: the last question's samples' [ways][B], a row a column)
    Fews front, live, over, under; std::vector<int> far;                 // the columns a sample's strings can be at, by what is before a boundary, and by all that is observed, as far as boundary `far` (past it: any; `live` as far as something is observed, up to variable `last`: after it, the same) [B][n + 1]; those the values are there for [B][n + 1]
    std::vector<int> last; Fews tails; std::vector<int> tail_end; std::unordered_map<int64_t, int> tail_of;                      // what a column of a boundary, `tail_of` its number, leads to with nothing observed after it [some][n + 1], as far as boundary `tail_end`
    std::vector<int> highs, lows; int blank_high = 0, blank_low = 0;     // above: up to level `high` of a sample, below: from `low` on; with nothing observed
    std::vector<WayT> told;                                              // (`ways`, on the host)
    int levels = 0, steps = 0; double work = 0;                          // the last question's, for tests
    void forget() { Sweep::forget(); blank = blank_above = ways = torch::Tensor(); size = 0; }
    std::optional<Answer> answer(const torch::Tensor& data, const torch::Tensor& missing, const torch::Tensor& asked, const std::vector<torch::Tensor>& tokens, torch::Tensor cand, bool whole);
    std::optional<torch::Tensor> draw(const torch::Tensor& data, const torch::Tensor& missing, const torch::Tensor& wanted, int64_t each, uint64_t key, int64_t mask);              // (as `Sweep::draw`)

    void places() {
        const int n = c->n; above_at.assign(n + 1, 0); below_at.assign(n + 1, 0); size = 0;
        auto take = [&](int64_t rows, int each) { const int64_t at = size; size += (rows * each + 15) & ~15ll; return at; };
        above_at[0] = take(t->width[0], c->levels[0].N);
        for (int l = 1; l <= n; l++) below_at[l] = take(t->width[l], c->levels[l - 1].N);
        const int64_t first = size;
        for (int l = 1; l < n; l++) above_at[l] = take(t->width[l], c->levels[l].N) - first;             // (from the first of `blank_above` on, until there is one)
        size_above = size - first; size = first;
    }
    // how every level's values follow, as this session has the parameters
    void tell_ways() {
        const Chain& h = *c; const int n = h.n; std::vector<WayT> w(2 * n, WayT{}); const auto stream = at::cuda::getCurrentCUDAStream();
        for (int l = 1; l < n; l++) for (int down : {0, 1}) {
            const int v = down ? l - 1 : l; const Level &x = h.levels[l], &u = h.levels[v];
            w[down * n + l] = {matrix(l, !down, false), masses_of(v), rd<float>(probs[u.layer]) + u.at, u.step, down ? above_at[l - 1] : below_at[l + 1], down ? above_at[l] : below_at[l],
                               rd<int>(t->d_first[down]) + (int64_t)v * (t->W + 1), rd<int>(t->d_edges[down]), u.N, down ? x.N : x.M, {0, 0}};
        }
        ways = torch::empty({(int64_t)(sizeof(WayT) * w.size() / 8)}, theta.options().dtype(torch::kLong));
        TORCH_CHECK(cudaMemcpyAsync(ways.data_ptr<int64_t>(), w.data(), sizeof(WayT) * w.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "a chain's levels");
        told = std::move(w);
    }
    // room for what stands above the levels with nothing observed
    void begin_above() {
        blank_above = torch::empty({size_above}, f32()); const int64_t from = blank_above.const_data_ptr<float>() - blank.const_data_ptr<float>();
        for (int l = 1; l < c->n; l++) above_at[l] += from;
        tell_ways();
    }
    // ... for the rest; and what does not follow: the root's children, and what is below the last variable
    void begin() {
        const Chain& h = *c; const int n = h.n; const auto stream = at::cuda::getCurrentCUDAStream();
        tell_ways();
        blank = torch::empty({size}, f32());
        float* const to = blank.data_ptr<float>();
        root_to(to + above_at[0]);
        TORCH_CHECK(cudaMemsetAsync(to + below_at[n], 0, 4 * h.levels[n - 1].N, stream) == cudaSuccess, "a chain's end");
    }
    // Levels with nothing observed, `ways` one after another, as `pf_free_kernel` is told them, but for where things are
    std::vector<FreeT> free_levels(const std::vector<int>& order) const {
        const Chain& h = *c; const int n = h.n, W1 = t->W + 1; std::vector<FreeT> out;
        for (int way : order) {
            const int l = way % n, down = way >= n, v = down ? l - 1 : l; const int* const a = &t->first[down][(int64_t)v * W1]; const Level& x = h.levels[l]; const int in = down ? x.M : x.N, to = down ? x.N : x.M;
            out.push_back({nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, in, to, t->width[down ? v : l + 1], t->width[l], a[t->W] - a[0], a[0], 0, in, to, 0});
        }
        return out;
    }
    void make_free(const std::vector<int>& order, FreeRun& r) {
        float* const all = blank.data_ptr<float>(); const int down = order[0] >= c->n; const int* const by = t->order(down);
        for (size_t i = 0; i < order.size(); i++) {
            FreeT& v = r.levels[i]; const WayT& x = told[order[i]]; const int64_t at = x.first - rd<int>(t->d_first[down]);
            v.matrix = x.matrix; v.masses = x.masses; v.from = all + x.from; v.to = all + x.to; v.first = x.first; v.edges = x.edges + v.base; v.order = by + at / (t->W + 1) * t->W;
        }
        r.launch(f32());
    }
};

struct WideQuestion : Question {
    Wide& w; const Table& t; bool bare = false;                          // (bare: only what stands beside its targets is made)
    WideQuestion(Wide& w) : Question(w), w(w), t(*w.t) {}

    // ---- the columns a sample can be at
    std::vector<int> mark; int stamp = 0; std::array<uint16_t, LIST> to1;                                                       // (scratch: which columns were put; the last ones found)
    // those that some of boundary t1's lead to by a sign (-1: any), or that lead to some of boundary t1 + 1's; as long as no others are looked for
    Few image(int t1, const Few& from, int sign, bool ahead) {
        if (from.size < 0 && sign < 0) return Few{};
        int many = 0;
        if (sign >= 0 && ahead && from.size == 1) { const int to = t.next(t1, sign, from.at[0]); to1[0] = to; return {to >= 0, to1.data()}; }
        stamp++;
        auto put = [&](int q) { if (mark[q] == stamp) return true; if (many == LIST) return false; mark[q] = stamp; to1[many++] = q; return true; };
        auto all = [&] {
            const int64_t base = (int64_t)t1 * (W + 1); const std::vector<int>& first = t.first[!ahead]; const std::vector<int>& edges = t.edges[!ahead];
            if (sign >= 0 && (ahead || from.size < 0)) {
                for (int i = 0, k = from.size < 0 ? t.width[t1] : from.size; i < k; i++) { const int q = from.size < 0 ? i : from.at[i], to = t.next(t1, sign, q); if (to >= 0 && !put(ahead ? to : q)) return false; }
                return true;
            }
            for (int i = 0; i < from.size; i++) for (int e = first[base + from.at[i]]; e < first[base + from.at[i] + 1]; e++) {
                if (sign >= 0 && !(t.member[(int64_t)(edges[e] & 0xffff) * t.words + (sign >> 5)] >> (sign & 31) & 1)) continue;
                if (!put(edges[e] >> 16)) return false;
            }
            return true;
        };
        if (!all()) return Few{};                                        // (many: any)
        std::sort(to1.begin(), to1.begin() + many);
        return {many, to1.data()};
    }
    // Those of boundary t1's `of`, all that what is observed before leads to, that lead on by a sign (-1: any) to some of `next`, such ones of the boundary after it
    Few leading(int t1, const Few& of, int sign, const Few& next) {
        if (!next.size) return Few::none();
        if (of.size < 0) return image(t1, next, sign, false);
        if (sign < 0 ? next.size < 0 : of.size == 1) return of;          // (every column leads on; or its next one is all that there can be)
        int many = 0; stamp++;
        for (int q : next) mark[q] = stamp;
        auto good = [&](int to) { return next.size < 0 || mark[to] == stamp; };
        for (int q : of) {
            bool leads = false;
            if (sign >= 0) { const int to = t.next(t1, sign, q); leads = to >= 0 && good(to); }
            else { const int* const first = &t.first[0][(int64_t)t1 * (W + 1) + q]; for (int e = first[0]; e < first[1] && !leads; e++) leads = good(t.edges[0][e] >> 16); }
            if (leads) to1[many++] = q;
        }
        return {many, to1.data()};
    }
    // the number of what column q of boundary t1 leads to with nothing observed after it, there as far as boundary `end`
    int tail_from(int t1, int q, int end) {
        const auto [i, fresh] = w.tail_of.try_emplace((int64_t)t1 * W + q, (int)w.tail_of.size()); const int row = i->second; const int64_t at = (int64_t)row * (n + 1);
        if (fresh) { const uint16_t q1 = q; w.tails.of.resize(at + n + 1); w.tails.put(at + t1, {1, &q1}); w.tail_end.push_back(t1); }
        for (int& l = w.tail_end[row]; l < end; l++) w.tails.put(at + l + 1, image(l, w.tails[at + l], -1, true));
        return row;
    }
    Few live_at(int l, int64_t b) const { return l > far[b] ? Few{} : (l > seen1[b] ? w.front : w.live)[boundary(l, b)]; }
    std::vector<int> one, other, seen0, seen1, far;                      // by sample: the first variable that changed (n: none), the last (-1); the first that is observed (n), the last (-1); the last boundary whose columns are read:
                                                                         // past what is asked for, and what is observed
    int sign_of(int64_t b, int t1) const { const int64_t y = x[b * n + t1]; return y < 0 ? -1 : f.sign[h.kind[y]]; }
    void find() {
        const bool same = w.seen.size() == x.size(); mark.assign(W, 0);
        if (!same) { w.front.assign((n + 1) * B); w.live.assign((n + 1) * B); w.far.assign(B, 0); w.last.assign(B, -1); }
        if (w.tail_of.size() >= PATHS) { w.tail_of.clear(); w.tails.assign(0); w.tail_end.clear(); }
        far.assign(B, R ? 0 : n);
        for (const auto& [g, ts] : targets) for (const Target& o : ts) far[o.b] = std::max(far[o.b], o.t + 1);
        fits = B == w.B && !w.rooms.worn(); one.assign(B, n); other.assign(B, -1); seen0.assign(B, n); seen1.assign(B, -1);
        for (int64_t b = 0; b < B; b++) {
            const int64_t* const y = x.data() + b * n; const int64_t* const z = same ? w.seen.data() + b * n : nullptr; const int64_t at = boundary(0, b);
            int a = 0, c = n - 1;
            if (z) { a = std::mismatch(y, y + n, z).first - y; while (c >= 0 && y[c] == z[c]) c--; }
            for (int l = 0; l < n; l++) if (y[l] >= 0) { seen0[b] = std::min(seen0[b], l); seen1[b] = l; }
            far[b] = std::max(far[b], seen1[b] + 1);
            // from the left: up to boundary `kept` it is what it was, and again where it comes to be behind the last change
            const int had = w.far[b], kept = z ? std::min(a, had) : -1; int there = std::max(kept, 0), changed = z ? c : n;
            if (!z) w.front.put(at, Few::first());
            while (there < far[b]) {
                if (const Few of = w.front[at + there]; there > seen1[b] && of.size == 1 && (B > 1 || there + 1 < far[b])) {                                        // (nothing is observed from here on)
                    const int64_t tail = (int64_t)tail_from(there, of.at[0], far[b]) * (n + 1);
                    for (int l = there + 1; l <= far[b]; l++) w.front.put(at + l, w.tails[tail + l]);
                    there = changed = far[b]; break;
                }
                const Few to = image(there, w.front[at + there], sign_of(b, there), true);
                if (there >= c && there < had && to == w.front[at + there + 1]) { there = had; continue; }
                w.front.put(at + ++there, to); changed = std::max(changed, there);
            }
            w.far[b] = there;
            // from the right, of these, those that lead on by what is observed: as before from where neither it nor what is before it changed
            for (int l = there != had || seen1[b] != w.last[b] ? seen1[b] : std::min(changed, seen1[b]); l >= 0; l--) {
                const Few to = leading(l, w.front[at + l], sign_of(b, l), (l == seen1[b] ? w.front : w.live)[at + l + 1]);
                if (l <= std::min(kept, w.last[b]) && to == w.live[at + l]) break;
                w.live.put(at + l, to);
            }
            w.last[b] = seen1[b];
            if (fits) { const int64_t* const k = w.held.data() + b * n; one[b] = std::mismatch(y, y + n, k).first - y; int e = n - 1; while (e >= 0 && y[e] == k[e]) e--; other[b] = e; } else one[b] = 0;
        }
        w.seen = x;
    }

    // ---- what is to be made, and after which level
    Rooms rooms;                                                         // (as `Wide` has them once this question is answered)
    struct Step { WideT t; int64_t b; };                                 // (b: the sample; -1: none)
    struct Side { int list, packed; };                                   // the columns of some values that count, a list (-1: all); whether a row is one of these, in order (else one of every column)
    std::vector<Step> made; std::vector<WideT> works; std::vector<int> from_level; std::vector<int> lists_at; std::vector<uint16_t> lists;       // (lists_at [n + 1][B]: where a list begins; -1: all; -2: not told yet)
    std::vector<Target> asks1; std::vector<int> ready; std::vector<std::array<char, 2>> own; std::vector<std::array<Side, 2>> sides;               // the targets in the groups' order; after which level a target's two sides are there; whether these are the sample's own; their columns
    std::vector<int> highs, lows; int blank_high = 0, blank_low = 0, levels = 0;                                                   // (what is there after it)
    // Levels with nothing observed that `pf_free_kernel` makes before the steps: down, then up
    std::vector<std::pair<std::vector<int>, FreeRun>> runs;
    bool by_tiles(std::vector<int> order) {
        FreeRun r;
        if (K < FREE_FROM || !r.plan(w.free_levels(order), t.sets)) return false;
        runs.push_back({std::move(order), std::move(r)});
        return true;
    }
    int list(const Few& q) { const int at = lists.size(); lists.push_back(q.size); for (int i = 0; i < q.size; i++) lists.push_back(q.at[i] | (!i || q.at[i - 1] >> 5 != q.at[i] >> 5 ? FIRST : 0)); return at; }
    int list_of(int l, int64_t b) {
        int& at = lists_at[l * B + b];
        if (at == -2) { const Few q = live_at(l, b); at = q.size >= 0 ? list(q) : -1; }
        return at;
    }
    // Which columns of some values count, and whether these are packed: with nothing observed (all are there), as a sample's are made here, and as they were kept (of the columns they were made of, of which
    // some may not count any more: nothing comes of these)
    Side side_of(int l, int64_t b, bool mine) { const int at = list_of(l, b); return {at, mine && at >= 0}; }
    Side side_kept(int way1, int64_t b) {
        const Few q = (way1 >= n ? w.over : w.under)[boundary(way1 % n, b)];
        if (q.size < 0) return {list_of(way1 % n, b), 0};
        if (q == live_at(way1 % n, b)) return {list_of(way1 % n, b), 1};
        return {list(q), 1};
    }
    int width_of(int way1) const { const Level& v = h.levels[way1 % n]; return way1 >= n ? v.N : v.M; }                             // (the latents a level's values are of)
    int take(int way1, int64_t b, int rows) { const int64_t i = (int64_t)way1 * B + b; return rooms.take(i, Rooms::units(rows, width_of(way1))); }
    void add(int way, int64_t b, int to, int from, int rows, int token, int sign, int level, int mine, Side other1) { made.push_back({{way, to, from, rows, token, sign, level, 0, 0, mine, other1.list, other1.packed}, b}); levels = std::max(levels, level); }
    void plan() {
        lists_at.assign((n + 1) * B, -2); std::vector<int> lo(B, n), hi(B, -1);
        if (fits) rooms = w.rooms; else rooms.clear((int64_t)2 * n * B);
        for (auto& [g, ts] : targets) for (const Target& o : ts) { asks1.push_back(o); lo[o.b] = std::min(lo[o.b], o.t); hi[o.b] = std::max(hi[o.b], o.t); }
        highs.resize(B); lows.resize(B); std::vector<int> start_high(B), start_low(B); int want_high = 0, want_low = n;
        for (int64_t b = 0; b < B; b++) {
            int high = fits ? std::min(w.highs[b], one[b]) : 0, low = fits ? std::max(w.lows[b], other[b] + 1) : n;
            for (int l = seen0[b] + 1; l <= std::min(high, far[b]); l++) if (!within(live_at(l, b), w.over[boundary(l, b)])) { high = l - 1; break; }
            for (int l = std::min(seen1[b], n - 1); l >= low; l--) if (!within(live_at(l, b), w.under[boundary(l, b)])) { low = l + 1; break; }
            const int from_high = std::max(high, seen0[b]), from_low = std::min(low, seen1[b] + 1);                             // (with nothing observed before, or after: every sample's; these are there as far as a sample's own begin)
            if (!R) {                                                    // (p(evidence, constraint) alone: across the variable that takes the fewest steps)
                int best = 1 << 30;
                for (int l = 0; l < n; l++) {
                    const int above = l <= seen0[b] ? std::max(l - w.blank_high, 0) : l - std::min(l, from_high), below = l + 1 > seen1[b] ? std::max(w.blank_low - l - 1, 0) : from_low - std::min(from_low, l + 1);
                    if (std::max(above, below) < best) { best = std::max(above, below); lo[b] = hi[b] = l; }
                }
                asks1.push_back({b, lo[b], (int)b});
            }
            highs[b] = high; lows[b] = low;
            if (hi[b] < 0) continue;
            if (hi[b] > seen0[b]) { if (from_high == seen0[b]) want_high = std::max(want_high, from_high); } else want_high = std::max(want_high, hi[b]);
            if (lo[b] + 1 <= seen1[b]) { if (from_low == seen1[b] + 1) want_low = std::min(want_low, from_low); } else want_low = std::min(want_low, lo[b] + 1);
            start_high[b] = from_high; start_low[b] = from_low; if (hi[b] > seen0[b]) highs[b] = std::max(high, hi[b]); if (lo[b] + 1 <= seen1[b]) lows[b] = std::min(low, lo[b] + 1);
        }
        // with nothing observed; then the samples', from theirs or their own
        blank_high = std::max(w.blank_high, want_high); blank_low = std::min(w.blank_low, want_low); int had_high = w.blank_high, had_low = w.blank_low;
        { std::vector<int> order; for (int l = had_high + 1; l <= blank_high; l++) order.push_back(n + l); if (by_tiles(std::move(order))) had_high = blank_high; }
        { std::vector<int> order; for (int l = had_low - 1; l >= blank_low; l--) order.push_back(l); if (by_tiles(std::move(order))) had_low = blank_low; }
        auto when_high = [&](int l) { return std::max(l - had_high, 0); }; auto when_low = [&](int l) { return std::max(had_low - l, 0); };
        for (int l = had_high + 1; l <= blank_high; l++) add(n + l, -1, -1, -1, t.width[l], -1, 0, when_high(l), -1, {-1, 0});
        for (int l = had_low - 1; l >= blank_low; l--) add(l, -1, -1, -1, t.width[l], -1, 0, when_low(l), -1, {-1, 0});
        auto rows = [&](int l, int64_t b) { const int k = live_at(l, b).size; return k < 0 ? t.width[l] : k; };
        for (int64_t b = 0; b < B; b++) if (hi[b] >= 0) {
            const int s0 = start_high[b], s1 = start_low[b], w0 = s0 == seen0[b] ? when_high(s0) : 0, w1 = s1 == seen1[b] + 1 ? when_low(s1) : 0;
            // a level from the one before: the sample's own, kept or made here, or with nothing observed
            auto make = [&](int way1, int way0, int l0, bool mine, bool kept, int variable, int level) {
                const int at = mine ? rooms.of[(int64_t)way0 * B + b].at : -1; const Side of = mine && kept ? side_kept(way0, b) : side_of(l0, b, mine); const int l = way1 % n, many = rows(l, b);
                add(way1, b, take(way1, b, many), at, many, x[b * n + variable], sign_of(b, variable), level, list_of(l, b), of);
            };
            for (int l = s0 + 1; l <= hi[b]; l++) make(n + l, n + l - 1, l - 1, l - 1 > seen0[b], l == s0 + 1, l - 1, w0 + l - s0);
            for (int l = s1 - 1; l > lo[b]; l--) make(l, l + 1, l + 1, l + 1 <= seen1[b], l == s1 - 1, l, w1 + s1 - l);
        }
        for (const Target& o : asks1) {
            const int l = o.t, s0 = start_high[o.b], s1 = start_low[o.b]; const bool above = l > seen0[o.b], below = l + 1 <= seen1[o.b];
            sides.push_back({above && l <= s0 ? side_kept(n + l, o.b) : side_of(l, o.b, above), below && l + 1 >= s1 ? side_kept(l + 1, o.b) : side_of(l + 1, o.b, below)});
            const int a = !above ? when_high(l) : l > s0 ? (s0 == seen0[o.b] ? when_high(s0) : 0) + l - s0 : 0, z = !below ? when_low(l + 1) : l + 1 < s1 ? (s1 == seen1[o.b] + 1 ? when_low(s1) : 0) + s1 - l - 1 : 0;
            ready.push_back(std::max(a, z)); own.push_back({above, below});
        }
    }

    // ---- how it is cut
    Cut cut; int count_of = 0, ending = 0, steps = 0, parts_most = 0, latents = 4; double work = 0; int64_t scratch = 0;
    std::pair<int, int> room(bool, int, int smem) const override { return room_for(reinterpret_cast<const void*>(pf_wide_kernel), smem); }
    static int eights(int k) { return (k + WARPS - 1) / WARPS; }
    std::vector<int> vectors, own_at, own1, parts0, parts1;              // by target: how many vectors, its ways among `own1` (`WideArgs::own`; -1: a vector a sign); its first part, as it is told, how many
    std::vector<int> way, last_of, next_of, first_of; int64_t sorting = 0;                                                         // (scratch: a sign's way; by way the last step it took, and what it became then, its first sign's number)
    // The row of a column of one side of a target
    int row_of(const Side& of, int q) const {
        if (!of.packed) return q;
        const uint16_t* const at = lists.data() + of.list + 1; return std::lower_bound(at, at + at[-1], q, [](int e, int q1) { return (e & (FIRST - 1)) < q1; }) - at;
    }
    // The ways of a target, where few steps lead on: signs that take the same ones are of one
    void ways_of(const Target& o, const std::array<Side, 2>& of) {
        const Few from = live_at(o.t, o.b), to = live_at(o.t + 1, o.b); const int64_t base = (int64_t)o.t * (W + 1); vectors.push_back(f.signs); own_at.push_back(-1); map_of.push_back(0); parts0.push_back(t.part0[o.t]); parts1.push_back(t.parts[o.t]);
        if (from.size < 0) return;
        std::vector<std::array<int, 3>> takes; int64_t many = 0;         // {the step, as a part's; its class set; its number: at the end several sets lead on alike}
        for (int i = 0; i < from.size; i++) for (int e = t.first[0][base + from.at[i]]; e < t.first[0][base + from.at[i] + 1]; e++) {
            const int q = t.edges[0][e] >> 16, set = t.edges[0][e] & 0xffff;
            if (to.size >= 0 && !std::binary_search(to.begin(), to.end(), (uint16_t)q)) continue;
            const int step = row_of(of[0], from.at[i]) | row_of(of[1], q) << 16;
            if ((many += t.signs_of[set].size()) + sorting > FEW_WAYS) return;
            takes.push_back({step, set, takes.empty() ? 0 : takes.back()[2] + (takes.back()[0] != step)});
        }
        sorting += many; way.assign(f.signs, 0); last_of.assign(1, -1); next_of.assign(1, 0);
        for (const auto& [step, set, j] : takes) for (int g : t.signs_of[set]) {                                                    // (those of a way that take it are of one of their own from here on; way 0: they took none)
            const int a = way[g];
            if (last_of[a] != j) { last_of[a] = j; next_of[a] = last_of.size(); last_of.push_back(-1); next_of.push_back(0); }
            way[g] = next_of[a];
        }
        // the ways that are left, numbered by their first signs; the steps of each
        std::vector<int> number(last_of.size(), -1); int left = 0; first_of.assign(f.signs, -1);
        for (int g = 0; g < f.signs; g++) if (way[g] && number[way[g]] < 0) first_of[g] = number[way[g]] = left++;
        const int at = own1.size(); own1.resize(at + left + 1, 0);
        for (const auto& [step, set, j] : takes) for (int g : t.signs_of[set]) if (first_of[g] >= 0) own1[at + first_of[g] + 1]++;
        for (int i = 0; i < left; i++) own1[at + i + 1] += own1[at + i];
        const int steps1 = at + left + 1; own1.resize(steps1 + own1[at + left]); std::vector<int> next1(own1.begin() + at, own1.begin() + at + left);
        for (const auto& [step, set, j] : takes) for (int g : t.signs_of[set]) if (first_of[g] >= 0) own1[steps1 + next1[first_of[g]]++] = step;
        if (maps.empty()) { maps.resize(h.C); for (int k = 0; k < h.C; k++) maps[k] = (short)f.sign[k]; }                      // (the first of the maps: the signs')
        const size_t m = maps.size(); maps.resize(m + h.C); map_of.back() = m / h.C; vectors.back() = left; own_at.back() = at;
        // its parts: the steps by their sets
        std::sort(takes.begin(), takes.end(), [](const auto& a, const auto& b) { return a[1] != b[1] ? a[1] < b[1] : a[0] < b[0]; });
        std::vector<std::array<int, 3>> own2; const int steps2 = own1.size();
        for (size_t j = 0; j < takes.size(); j++) { if (own2.empty() || own2.back()[0] != takes[j][1] || own2.back()[2] == PART) own2.push_back({takes[j][1], steps2 + (int)j, 0}); own2.back()[2]++; own1.push_back(takes[j][0]); }
        parts0.back() = -1 - (int)own1.size(); parts1.back() = own2.size();
        for (const auto& p : own2) own1.insert(own1.end(), p.begin(), p.end());
        for (int k = 0; k < h.C; k++) maps[m + k] = way[f.sign[k]] ? (short)number[way[f.sign[k]]] : -1;
    }
    int pieces(int phase, int r) const { return phase == PARTS ? across * eights(R ? parts1[r] : t.parts[asks1[r].t]) : phase != CLOSE || across > 1 && R ? std::max<int>(phase == CLOSE, across * eights(vectors[r])) : 1; }
    // by level; false: it is too much
    bool measure() {
        for (size_t r = 0; r < asks1.size() && !bare; r++) { const Target& o = asks1[r]; latents = std::max(latents, h.levels[o.t].N); if (R) ways_of(o, sides[r]); parts_most = std::max(parts_most, R ? parts1.back() : t.parts[o.t]); }
        for (size_t r = 0; r < vectors.size(); r++) if (own_at[r] < 0) scratch += (int64_t)t.parts[asks1[r].t] * h.levels[asks1[r].t].N;
        across = (latents + WIDE - 1) / WIDE; wide = WIDE; blocks = std::max(2, across * eights(parts_most));                              // (.. so that there is room for what they leave of p(evidence, constraint))
        for (size_t r = 0; r < asks1.size() && !bare; r++) {
            const bool signs = R && own_at[r] < 0;                       // (from its parts' vectors)
            add(PARTS, -1, r, 0, 0, 0, 0, ready[r] + 1, 0, {});
            if (R) add(signs ? SIGNS_OF : WAYS_OF, -1, r, 0, 0, 0, 0, ready[r] + (signs ? 2 : 1), 0, {});
            add(CLOSE, -1, r, 0, 0, 0, 0, ready[r] + (signs ? 3 : 2), 0, {});
        }
        from_level.assign(levels + 1, 0);
        for (const Step& m : made) from_level[m.t.level]++;
        for (int l = 0; l < levels; l++) from_level[l + 1] += from_level[l];
        works.resize(made.size()); std::vector<int> place1 = from_level;
        for (const Step& m : made) works[place1[m.t.level - 1]++] = m.t;
        cut.begin(K);
        for (int l = 0; l < levels; l++) {
            for (int i = from_level[l]; i < from_level[l + 1]; i++) {
                const WideT& m = works[i];
                if (m.way < 0) { cut.add_steps(pieces(m.way, m.to)); continue; }
                const Level& v = h.levels[m.way % n]; const bool down = m.way >= n; const int in = down ? v.M : v.N, out = down ? v.N : v.M;
                cut.add_sum(in, out, m.rows); cut.edges = std::max(cut.edges, down ? t.most[1][m.way - n - 1] : t.most[0][m.way]); work += (double)m.rows * in * out;
            }
            cut.level();
        }
        double bytes = 4. * (w.size + (blank_high ? w.size_above : 0)) + 4. * UNIT * rooms.taken + 4. * scratch;
        for (const auto& [order, r] : runs) { bytes += 4. * r.size(); work += r.work; }
        for (size_t r = 0; r < vectors.size(); r++) bytes += 8. * vectors[r] * h.levels[asks1[r].t].N;
        return bytes <= s.room && work <= s.large;
    }
    bool divide_steps() {
        auto bytes = [&](int rows, int outs, bool kept) { return whole_kb(std::max(WideStep::own(rows, cut.inputs, outs, cut.edges, kept), WideAsked::own())); };
        if (!cut.divide([&](int smem) { return room(false, 0, smem); }, bytes, 1)) return false;
        size_t k = 0;
        for (int l = 0; l < levels; l++) {
            const int begun = steps; const int before1 = ending, level1 = count_of;
            for (int i = from_level[l]; i < from_level[l + 1]; i++) {
                WideT m = works[i]; const Level& v = h.levels[m.way < 0 ? 0 : m.way % n];
                const int many = m.way < 0 ? pieces(m.way, m.to) : cut.steps_of(m.rows, m.way >= n ? v.N : v.M);
                if (!many) continue;
                m.level = level1; m.before = before1; m.first = steps; steps += many; works[k++] = m;
            }
            if (steps > begun) { ending = steps - begun; count_of++; }    // (a level of no rows is none: what follows waits for the one before)
        }
        works.resize(k);
        return true;
    }
    void allocate_wide() {
        if (!w.blank.defined()) w.begin();
        if (blank_high && !w.blank_above.defined() && w.size_above) w.begin_above();
        std::vector<char> goes(2 * n, 0);                                // (the sums it goes along, up and down)
        for (const Step& m : made) if (m.t.way >= 0) goes[m.t.way] = 1;
        for (const auto& [order, r] : runs) for (int way : order) goes[way] = 1;
        for (int way = 0; way < 2 * n; way++) if (goes[way]) w.matrix(way % n, way < n);
        w.have(*this);
        w.B = 0;                                                         // (what is kept counts again when this question is answered)
        int64_t first = 0;                                               // (at first four rows a level)
        for (int l = 0; l < n; l++) first += Rooms::units(4, width_of(l));
        rooms.grow(w.values, fits ? w.rooms.taken : 0, std::min<int64_t>(first * B, (int64_t)(s.room / (8. * UNIT))), s.f32());
        for (auto& [order, r] : runs) w.make_free(order, r);
    }

    // ---- the targets
    std::vector<AskedT> told1; int asks() const override { return told1.size(); }
    void asks_write(int* to) const override { std::memcpy(to, told1.data(), sizeof(AskedT) * told1.size()); }
    bool by_way() const override { return !maps.empty(); }
    std::vector<int> few() override { return {}; }
    void ask_wide() {
        const float* const all = w.blank.const_data_ptr<float>(); const float* const mine = w.values.const_data_ptr<float>(); int64_t used = 0; size_t r = 0;
        auto tell1 = [&](const Target& o, int64_t entry, int64_t to) {
            const Level& v = h.levels[o.t]; const int64_t y = x[o.b * n + o.t]; AskedT a{};
            auto values = [&](int k, int way1, int64_t free) { return (long long)(own[r][k] ? mine + (int64_t)rooms.of[(int64_t)way1 * B + o.b].at * UNIT : all + free); };
            a.above = values(0, n + o.t, w.above_at[o.t]); a.below = values(1, o.t + 1, w.below_at[o.t + 1]); a.packed[0] = sides[r][0].packed; a.packed[1] = sides[r][1].packed;
            a.weight = (long long)(y >= 0 ? rd<float>(s.probs[v.layer]) + v.at + y : s.masses_of(o.t)); a.stride = v.step; a.token = y; a.sign = y >= 0 ? f.sign[h.kind[y]] : 0; a.N = v.N;
            a.part0 = R ? parts0[r] : t.part0[o.t]; a.parts = R ? parts1[r] : t.parts[o.t]; a.mine = sides[r][0].list; a.other = sides[r][1].list; a.scratch = used; a.to = to; a.entry = entry; a.row = o.row; a.signs0 = t.signs0[o.t]; a.vectors = R ? vectors[r] : 0; a.own = R ? own_at[r] : -1;
            if (R && a.own < 0) used += (int64_t)a.parts * v.N;
            told1.push_back(a); r++;
        };
        if (!R) for (const Target& o : asks1) tell1(o, -1, 0);
        for (auto& [g, ts] : targets) {
            const Group now{entries, floats, (int)place.size(), (int)ts.size(), h.levels[ts[0].t].N};
            for (const Target& o : ts) { const int many = vectors[r]; tell1(o, entries, floats); first_entry.push_back(entries - now.entry); entries += many; floats += (int64_t)many * now.N; place.push_back(o.row); }
            groups.push_back({g, now});
        }
        aseg = TOLD;
    }

    // ---- its launch
    int64_t a_work = 0, a_done = 0, a_own = 0, a_lists = 0;
    int64_t walks_told(int64_t& hold) override {
        hold = scratch; a_work = (int64_t)works.size() * sizeof(WideT) / 4; a_done = a_work + steps; a_own = a_done + count_of; a_lists = a_own + own1.size();
        return (a_lists + ((int64_t)lists.size() + 1) / 2 + 3) & ~3ll;
    }
    void walks_write(int* to) override {
        std::memcpy(to, works.data(), sizeof(WideT) * works.size());
        for (size_t k = 0; k < works.size(); k++) std::fill(to + a_work + works[k].first, to + a_work + (k + 1 < works.size() ? works[k + 1].first : steps), (int)k);
        std::fill_n(to + a_done, count_of, 0); std::memcpy(to + a_own, own1.data(), 4 * own1.size()); std::memcpy(to + a_lists, lists.data(), 2 * lists.size());
    }
    void walks_launch(SweepArgs S) override {
        const int* const told2 = S.told; const auto stream = at::cuda::getCurrentCUDAStream();
        w.levels = count_of; w.steps = steps; w.work = work;
        for (const auto& [order, r] : runs) s.launched.push_back(r.launched());
        s.launched.push_back({0, cut.tile, cut.kept, count_of, (int)cut.G, blocks});
        if (across > 1 && entries) TORCH_CHECK(cudaMemsetAsync(S.peak, 0x80, 4 * entries, stream) == cudaSuccess, "a chain's vectors");              // (as `ordered` numbers: less than any)
        S.G = cut.G;
        WideArgs A{{w.values.data_ptr<float>(), const_cast<int*>(told2) + a_done, steps, count_of, ending, cut.tile, cut.inputs, cut.outputs, cut.edges, cut.kept, (int)cut.G},
                   reinterpret_cast<const WideT*>(told2), told2 + a_work, reinterpret_cast<const WayT*>(w.ways.const_data_ptr()), reinterpret_cast<const unsigned short*>(told2 + a_lists), w.blank.data_ptr<float>(),
                   reinterpret_cast<const unsigned*>(rd<int>(t.d_member)), reinterpret_cast<const int4*>(rd<int>(t.d_parts)), rd<int>(t.d_part_steps), rd<int>(t.d_sign_first), rd<int>(t.d_sign_parts), told2 + a_own, t.words};
        void* args[] = {&A, &S};
        const cudaError_t e = cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(pf_wide_kernel), dim3(cut.G), dim3(NT), args, cut.smem, stream);
        TORCH_CHECK(e == cudaSuccess, "a wide sweep's launch: ", cudaGetErrorString(e));
    }
    void keep_wide() {
        if (!fits) { w.over.assign((n + 1) * B); w.under.assign((n + 1) * B); }
        for (const Step& m : made) if (m.b >= 0) (m.t.way >= n ? w.over : w.under).put(boundary(m.t.way % n, m.b), live_at(m.t.way % n, m.b));
        w.rooms = std::move(rooms);
        w.highs = highs; w.lows = lows; w.blank_high = blank_high; w.blank_low = blank_low; w.held = std::move(x); w.B = B;
    }
};

#if !PJ_CIRCUITS
std::optional<torch::Tensor> Wide::draw(const torch::Tensor& data, const torch::Tensor& missing, const torch::Tensor& wanted, int64_t each, uint64_t key, int64_t mask) {
    const int n = c->n; const int64_t B = data.size(0); const Chain& h = *c; const Table& f = *t;
    const DrawnRows r(missing, wanted, B, n);
    WideQuestion q(*this); q.bare = true;
    const DrawKernels kernels = draw_kernels<COLUMNS_MANY>(q.K);
    if (!kernels.walk || !q.read(data, missing, r.asked)) return std::nullopt;
    c10::cuda::CUDAGuard guard(theta.device());
    if (!size) places();
    if (!blank.defined()) { blank_high = 0; blank_low = n; }
    q.find(); q.plan();
    if (!q.measure() || !q.divide_steps()) return std::nullopt;
    q.allocate_wide();
    if (q.steps) {
        int64_t hold = 0; const int64_t ints = q.walks_told(hold);
        words.resize(ints); q.walks_write(words.data());
        q.block = torch::empty({ints}, f32()); int* const there = reinterpret_cast<int*>(q.block.data_ptr<float>());
        TORCH_CHECK(cudaMemcpyAsync(there, words.data(), 4 * ints, cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream()) == cudaSuccess, "a sweep's tables");
        launched.clear(); SweepArgs S{}; S.told = there; S.K = q.K; S.W = f.W; S.blocks = q.blocks;
        q.walks_launch(S);
    }
    ChainDrawer& d = chain_drawer(*this);
    TORCH_CHECK(d.tokens.ptr, "a draw: the tokens of the automaton's classes");
    if (!d.pool.defined()) {
        std::vector<int> base(1, 0); std::vector<int64_t> ways;
        for (int l = 0; l < n; l++) { base.push_back(base.back() + f.width[l]); ways.push_back(f.first[0][(int64_t)l * (f.W + 1) + f.W] - f.first[0][(int64_t)l * (f.W + 1)]); }
        d.begin(std::move(base), std::move(ways), kernels.bytes, theta.options());
    }
    std::vector<DrawLevel> levels(n + 1, DrawLevel{}); std::vector<DrawMore> more(n, DrawMore{}); std::vector<DrawRow> rows(B); std::vector<DrawOwn> own; std::vector<uint16_t> lists; const std::vector<int> x = r.told(q.x);
    const float* const all = blank.const_data_ptr<float>();
    for (int l = r.least; l < n; l++) {
        const Level& v = h.levels[l];
        levels[l] = {l > r.least ? matrix(l, false) : nullptr, v.N, d.base[l]};
        more[l] = {masses_of(l), l + 1 < n ? all + below_at[l + 1] : nullptr, rd<float>(probs[v.layer]) + v.at, v.step, l * (f.W + 1), 0, v.N, l + 1 == n};
    }
    const std::vector<int> seen1 = q.seen1; std::vector<int> column(B, -1), row(B, 0);
    { size_t k = 0; for (const Question::Target& o : q.asks1) { const Few at = q.live_at(o.t, o.b); if (at.size > 0) { column[o.b] = at.at[0]; row[o.b] = q.row_of(q.sides[k][0], at.at[0]); } k++; } }
    q.keep_wide();
    for (int64_t b = 0; b < B; b++) if (r.to[b] >= 0 && seen1[b] > r.from[b]) {                             // (evidence behind it: what is below is its own up to there)
        own.resize(B * n);
        for (int l = r.from[b]; l <= seen1[b]; l++) {
            DrawOwn& o = own[b * n + l]; const int y = x[b * n + l];
            o.token = std::max(y, -1); o.sign = y >= 0 ? f.sign[h.kind[y]] : 0; o.at = -1;
            if (l + 1 > seen1[b]) continue;
            const Few there = under[b * (n + 1) + l + 1];
            o.at = (int64_t)rooms.of[(int64_t)(l + 1) * B + b].at * UNIT; o.there[0] = lists.size(); o.there[1] = (unsigned long long)(long long)there.size;
            for (int i = 0; i < there.size; i++) lists.push_back(there.at[i]);
        }
    }
    const float* const mine = values.defined() ? values.const_data_ptr<float>() : nullptr;
    for (int64_t b = 0; b < B; b++) {
        const int l = r.from[b];
        rows[b] = {nullptr, l, r.to[b], r.to[b] < 0 ? -1 : column[b], std::max(seen1[b] + 1, 0), 0};
        if (rows[b].column >= 0) rows[b].start = l ? mine + (int64_t)rooms.of[(int64_t)(n + l) * B + b].at * UNIT + (int64_t)row[b] * h.levels[l].N : all + above_at[0];
    }
    lay();
    DrawArgs A{}; A.first = rd<int>(f.d_first[0]); A.edges = rd<int>(f.d_edges[0]); A.member = reinterpret_cast<const unsigned*>(rd<int>(f.d_member)); A.words = f.words; A.values = mine; A.key = key; A.mask = mask; A.each = (int)each; A.signs = f.signs; A.W = f.W;
    return d.draw(kernels, A, h, levels, more, rows, own, x, group, f32(), lists);
}
#endif

std::optional<Sweep::Answer> Wide::answer(const torch::Tensor& data, const torch::Tensor& missing, const torch::Tensor& asked, const std::vector<torch::Tensor>& tokens, torch::Tensor cand, bool whole) {
    WideQuestion q(*this);
    if (!q.read(data, missing, asked)) return std::nullopt;
    c10::cuda::CUDAGuard guard(theta.device());
    if (!size) places();
    if (!blank.defined()) { blank_high = 0; blank_low = c->n; }
    q.find(); q.plan();
    if (!q.measure() || !q.divide_steps()) return std::nullopt;
    q.allocate_wide(); q.ask_wide();
    q.launches(std::move(cand), whole, tokens);
    if (once) B = 0; else q.keep_wide();
    return q.score();
}

}  // namespace

// Any question about ANY circuit in one launch (prefix.cu, which this is a part of, in a module of its own: CIRCUITS), what `sweep.cuh` is for a chain. The circuit is a set of REGIONS, the groups of
// nodes that have values: an input's (a LEAF), a sum's, or what is left of a product of more than two children when two are taken together (a FOLD); each over the variables between two boundaries.
// Of every one, for the pairs of the automaton's columns at the two that some string between leads from one to the other (JOINED: of a schema's automaton few of all):
//
//   in[r][a][c][n]    what its node n makes of the strings between that lead the automaton from column a to column c
//   out[r][a][c][n]   what stands beside those: the strings before and after, from the first column to an accepted one. Of a sum's region, what they are worth to its children, one after another
//
// Both follow in the STEPS of `steps.cuh`, a region's each, for some samples: MEET, for the pairs of columns (rows) and the inputs of a sum, the terms over the columns between two operands that both are
// joined to; and a SUM over the inputs. Up, a region's inputs are the products of its children; down, its nodes, beside the other operands of the products it is in. Of a leaf the masses of the class
// sets, or its token, stand for the first; of a leaf and a fold the second is not needed.
//
//   MATRICES  once a session: every sum's parameters by [what is summed][what for], both ways, in one launch
//   REGIONS   one cooperative launch for the rest, level by level, what follows from the levels before. Then the vectors of the targets and p(evidence, constraint), as after a sweep, from their leaves' `out`
//
// GATED (a module of its own): a sum's parameters are weighed by a session's gates, one for every block of its nodes and of its children, every sample's own or all samples', and each node's add up to 1 then
// (`...external_params.block_scale`). GATES makes what they add up to, once a session, and the gates relative to the largest of their node's, which counts for nothing. A step's sums take these as factors, a
// row its sample's, relative to the largest of an output's; the nodes' norms are taken off where a step has the nodes: its outputs (up), or its inputs (down).
//
// The circuit's own tables stay on the device: a question tells the columns its samples can be at, and what is to be made, by level, and where to: the CTAs note this for the questions to come. Those of
// regions with nothing observed, inside or beside them, are every sample's, and kept: for all joined pairs. A sample's own are for those of them it can be at: a row each, in order. (GATED: what gates of its
// own have weighed is a sample's own, whatever is observed.)
#pragma once
#include "steps.cuh"

namespace {

using Word = unsigned long long;         // 64 columns, bits
enum Kind { LEAF, SUM, FOLD };
struct RegionT {                         // a region as the kernel reads it
    int i, j, N, C, kind, up0, ups, down0, downs, var;                   // its boundaries, its nodes, a sum's children; its terms, the products it is in; a leaf's variable
    int first, next;                     // the columns of its first boundary, how many; where the bits begin of those at the second that each is joined to (`RegionArgs::bits`)
    const float* up; const float* down;  // a sum's parameters: [children][nodes], [nodes][children], the nodes to a multiple of four
    const float* sets; const float* probs; long long step;               // a leaf's: the masses of the class sets, log2; its distributions, the next node's `step` on
    long long pad;
};
struct Source {                          // two operands and what they are met for
    int ra, rb, mid, k0, K;              // the operands' regions (rb < 0: there is only one); the boundary between (-1: none); the first input it gives, how many
    int wa, wb, skip;                    // the floats of a row of theirs; the first of a's inputs among its row's
    int of;                              // bits, a's two, then b's: whether the column it shares with the row is the row's second; whether it is the operand's second, so that its first is the one between
    int sa, sb, na, nb;                  // where the bits begin of the columns that an operand joins to the one it shares with the row, by that; its region's `next`
    int pad[3];
};
static_assert(sizeof(RegionT) == 96 && sizeof(Source) == 64);
// GATED: a sum's gates (on: it has some). Among a sample's floats: where they begin, relative to the largest of their node's, log2 [nodes' gates][grid] (NEG: shut, or of no edge); the largest of those of
// every gate of its children, `ordered` [grid] (less than LOW: none is open); its nodes' norms, log2 [nodes] (-LOW: of a node that has nothing). log2 of the nodes, and of the children, that one is for
struct GateT { int open, most, norm, grid, lgn, lgc, on, pad; };
static_assert(sizeof(GateT) == 32);

// What is made of a region, down or up, for some samples, as it is told: how many rows, those of one after those of another; past the last of these MEMBERS; its terms, or the products it is in, among the
// sources; its level, how many steps the level before has: these are done first; its first step -- each is some rows, and, of a sum, some outputs
struct WorkT { int region, rows, end, source, sources, level, before, first; };          // (region << 1 | down)
// A sample of it (`B`: the one with nothing observed): the rows before its own, how many these are; where its room begins, units; a leaf's token (-1: missing) and its sign
struct MemberT { int region, b, offset, rows, at, token, sign, pad; };
static_assert(sizeof(WorkT) == 32 && sizeof(MemberT) == 32);
// A room holds the two columns of every row, `first | second << 8`, then their values, from a unit on
__host__ __device__ constexpr int pair_units(int rows) { return (rows + 2 * UNIT - 1) / (2 * UNIT); }

// told: the work, level by level, of whose steps [count] each says which it is of and the first member it has rows of (`members`: `all` of them); `live` [B + 1][n + 1][D] bits: the columns a sample can be
// at; `nothing` [B][2][words] bits: the regions with nothing observed, then those with nothing beside them. sources_most, slots: the most sources, and members, of a step
// blocks [1 + B][2: inside, beside][regions][stride] (`place_among`): of a sample's own values, from question to question, {where they lie, floats; the columns at the second boundary they are for [D]; by column at the
// first, the rows before its, 16 bits each}
// Where a sample's values are told of among those of B: behind those with nothing observed (sample B's), which stay where they are whatever the number of samples
__host__ __device__ __forceinline__ long place_among(long b, long B) { return b == B ? 0 : b + 1; }
struct RegionArgs : StepArgs {
    const RegionT* regions; const Source* sources; const Word* bits; const WorkT* works; const MemberT* members; const int2* step; const Word* live; const unsigned* nothing; Word* blocks;
    const int* set_first; const int* sets; const short* jump;            // a variable's steps, by their first column, then the next one: where a column's begin [n][W + 1], the set of classes of each; as SweepArgs'
    int all, R, B, n, W, D, stride, words, signs, sources_most, slots, root;
    const GateT* gate; const float* gates; long long apart; int factors; // GATED: by region; the samples', and how far on the next one's are (0: they are all samples'); the most gates of a step, its inputs' times its outputs' (0: no room for them)
    // the block that a sample reads
    __device__ __forceinline__ Word* block(int r, int beside, int b, const unsigned* none) const { return blocks + ((2l * place_among(b == B || none[beside * words + (r >> 5)] >> (r & 31) & 1 ? B : b, B) + beside) * R + r) * stride; }
    __device__ __forceinline__ const unsigned short* before(const Word* block) const { return reinterpret_cast<const unsigned short*>(block + 1 + D); }
};

// A step of a circuit's, however it finds its rows and what each has of its operands (`Own`: `RegionStep`, or `regions_wide.cuh`'s, whose `A` tells it of the gates and which has the sample of a row, `sample`,
// and a leaf's values, `leaf`)
template <class Own> struct RegionSteps : Steps<Own> {
    using Base = Steps<Own>; using Base::T; using Base::tid; using Base::lt; using Base::sQ; using Base::sV; using Base::P; using Base::rows; using Base::quads; using Base::outs; using Base::cols; using Base::out0;
    using Base::n_inputs; using Base::n_outputs; using Base::matrix; using Base::gather; using Base::in_logs; using Base::less_of; using Base::input; using Base::own; using Base::lane; using Base::w; using Base::level;
    using Base::from_a; using Base::from_z; using Base::sM; using Base::sL; using Base::shape; using Base::copy_parameters;
    static constexpr bool WEIGHED = false, SCALED = GATED;
    RegionT* sR; Source* sS; int* sF; unsigned char* sO; unsigned char* sI;
    // the step's region, its sources; a row's first edge of each source [rows][sources + 1], an edge a source's operands and a column between; which member a row is of; the source of every four inputs
    WorkT s; bool sum, down; int S, from1;                               // (from1: its first member among all)
    // GATED: whether its parameters have gates; these as factors [fours of rows][of inputs][of the step's outputs][4 rows], if there is room, and `besides` [rows][outputs]; the gates of its inputs, of its
    // outputs, the first of these, log2 of the inputs and of the outputs that one is for; `tiny`
    float *sG, *sH; GateT gate; bool gated; int gi, go, o0, li, lo, tiny;

    static int common(int rows, int inputs, int outputs, int sources, int edges, bool kept, int factors) {                          // bytes, five of them to be made whole sixteens
        return Base::bytes(rows, inputs, outputs, edges, kept) + (GATED ? 4 * rows * (factors + outputs) + 32 : 0) + sizeof(RegionT) + sources * sizeof(Source) + rows * (4 * (sources + 1) + 1) + inputs / 4 + 5 * 16;
    }
    __device__ __forceinline__ RegionSteps(const StepArgs& T, char*& p, int tid) : Base(T, p, tid) {}
    // What step k is: its work, its region and the sources, its members (`mine`: as many as a step has at most), {the first of its rows among the work's, the cut that its outputs are}
    template <class M> __device__ __forceinline__ int2 begin(int k, const M* members, M* mine) {
        const auto& A = own().A; const int2 told = __ldg(A.step + k); from1 = told.y;
        for (int i = tid; i < (int)sizeof(M) / 4 * A.slots; i += NT) reinterpret_cast<int*>(mine)[i] = __ldg(reinterpret_cast<const int*>(members + from1) + i);                // (past the last there are as many more, of nothing)
        { const int4* const h = reinterpret_cast<const int4*>(A.works + told.x); const int4 a = __ldg(h), b = __ldg(h + 1); s = WorkT{a.x >> 1, a.y, a.z, a.w, b.x, b.y, b.z, b.w}; down = a.x & 1; level = b.y; }
        const int piece = k - s.first, tiles = (s.rows + T.rows - 1) >> lt, column = piece < tiles ? 0 : piece / tiles, row0 = (piece - column * tiles) << lt, words = sizeof(Source) / 4;
        rows = min(T.rows, s.rows - row0); S = s.sources;
        if (tid < (int)sizeof(RegionT) / 4) reinterpret_cast<int*>(sR)[tid] = __ldg(reinterpret_cast<const int*>(A.regions + s.region) + tid);
        for (int i = tid; i < S * words; i += NT) reinterpret_cast<int*>(sS)[i] = __ldg(reinterpret_cast<const int*>(A.sources + s.source) + i);
        if constexpr (SCALED) { const int4* const h = reinterpret_cast<const int4*>(A.gate + s.region); const int4 a = __ldg(h), b = __ldg(h + 1); gate = GateT{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}; tiny = 0; }
        from_a = from_z = reinterpret_cast<const float4*>(T.values);
        return make_int2(row0, column);
    }
    // ... the shape of its sum, its parameters
    __device__ __forceinline__ void shapes(int column) {
        sum = sR->kind == SUM;
        shape(((down || !sum ? sR->N : sR->C) + 3) & ~3, ((down ? sR->C : sR->N) + 3) & ~3, column * T.outputs, down ? sR->down : sR->up);
        if (tid < T.rows) sM[tid] = ordered(LOW);
        if (sum) copy_parameters();
        if constexpr (SCALED) {
            gated = sum && gate.on; li = down ? gate.lgn : gate.lgc; lo = down ? gate.lgc : gate.lgn;
            gi = ((n_inputs - 1) >> li) + 1; o0 = out0 >> lo; go = ((cols - 1) >> lo) + 1;                         // (its first output is a gate's first, or all of its are one's)
        }
    }
    // From how many edges a row has of each source (`sF`) to where they begin; how many terms an input has at most. And which source an input is of
    __device__ __forceinline__ int edges_begin() const {
        const int F = own().A.sources_most + 1;
        if (w == 0) {
            int most = 0;
            if (tid < rows) {
                int e = 0; int* const f = sF + tid * F;
                for (int i = 0; i < S; i += 4) {
                    int many[4];
#pragma unroll
                    for (int u = 0; u < 4; u++) many[u] = i + u < S ? f[i + u] : 0;
#pragma unroll
                    for (int u = 0; u < 4; u++) if (i + u < S) { f[i + u] = e; e += many[u]; most = max(most, many[u]); }
                }
                f[S] = e;
                if (down || !sum) most = e;
            }
            most = __reduce_max_sync(FULL, most);
            if (lane == 0) sL[0] = most;
        }
        if (!down && sum) for (int i = 0; i < S; i++) for (int q = (sS[i].k0 >> 2) + ((tid - (sS[i].k0 >> 2)) & (NT - 1)); q < (sS[i].k0 + sS[i].K) >> 2; q += NT) sI[q] = i;
        __syncthreads();
        return sL[0];
    }
    __device__ __forceinline__ float* row_at(int r) const { return T.values + 4l * sQ[r].y; }
    __device__ __forceinline__ int2 edges_of(int r, int q) const { const int* const f = sF + r * (own().A.sources_most + 1); if (down || !sum) return make_int2(0, f[S]); const int one = sI[q]; return make_int2(f[one], f[one + 1]); }
    __device__ __forceinline__ float4 inputs(int r, int q, int part, float& m, int& some) const {
        if constexpr (SCALED) if (gated && down) {                       // (less its nodes' norms)
            const float4 z = ask4(gates_of(r) + gate.norm + 4 * q), x = met(r, q, part, m, some); const float up = -min4(z);
            m += up;
            return make_float4(x.x * ex2(-z.x - up), x.y * ex2(-z.y - up), x.z * ex2(-z.z - up), x.w * ex2(-z.w - up));
        }
        return met(r, q, part, m, some);
    }
    __device__ __forceinline__ float4 met(int r, int q, int part, float& m, int& some) const {
        if (S) return gather(r, q, part, m, some);
        m = 0.f; some = 1; return make_float4(0x1p100f, 0.f, 0.f, 0.f);  // (the outside of the root, which is one node)
    }
    __device__ __forceinline__ float4 logs_of(int r, int q) const {
        const float4 x = S ? in_logs(r, q) : make_float4(0.f, NEG, NEG, NEG);
        if constexpr (SCALED) if (gated && down) return less4(x, ask4(gates_of(r) + gate.norm + 4 * q));
        return x;
    }

    // ---- GATED
    static __device__ __forceinline__ float4 less4(float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
    // the gates of row r's sample
    __device__ __forceinline__ const float* gates_of(int r) const { return own().A.gates + own().A.apart * own().sample(r); }
    // the gate of its inputs `k`, its outputs `o`
    __device__ __forceinline__ const float* open_at(const float* mine, int k, int o) const { return mine + gate.open + (down ? (long)k * gate.grid + o : (long)o * gate.grid + k); }
    // Every row's gates of the step, relative to the largest of an output's, as factors: from how small a one on its product with a number of KEPT, and a parameter, may be none? less than 2^-24. And what
    // counts besides: that largest one (down), less the nodes' norms (up: the largest of a node's is 1)
    __device__ __forceinline__ void take_gates() {
        if (!own().A.factors) tiny = ~0;
        for (int i = tid; own().A.factors && i < (gi * go) << lt; i += NT) {
            const int r = i & (T.rows - 1), e = i >> lt, k = e / go, o = e - k * go; float x = NEG;
            if (r < rows) { const float* const mine = gates_of(r); x = __ldg(open_at(mine, k, o0 + o)) - (down ? unordered(__ldg(reinterpret_cast<const int*>(mine + gate.most + o0 + o))) : 0.f); }
            if (x < -24.f && x > NEG) tiny |= 1 << r;
            sG[4 * (((r >> 2) * gi + k) * go + o) + (r & 3)] = ex2(x);
        }
        for (int i = tid; i < outs << lt; i += NT) {
            const int r = i & (T.rows - 1), q = i >> lt;
            if (r >= rows) continue;
            const float* const mine = gates_of(r); float4 y;
            if (down) { auto of = [&](int j) { return unordered(__ldg(reinterpret_cast<const int*>(mine + gate.most + ((out0 + 4 * q + j) >> lo)))); }; y = make_float4(of(0), of(1), of(2), of(3)); }
            else y = less4(all4(0.f), ask4(mine + gate.norm + out0 + 4 * q));
            store4(sH + r * cols + 4 * q, y);
        }
    }
    // those of four rows, for input k and output o; and from the device, where there was no room
    __device__ __forceinline__ float4 factors(int g, int k, int o) const { return load4(sG + 4 * ((g * gi + (k >> li)) * go + (o >> lo))); }
    __device__ __forceinline__ float4 asked(int g, int k, int o) const {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) { const int r = 4 * g + j; v[j] = r < rows ? ex2(__ldg(open_at(gates_of(r), k >> li, (out0 + o) >> lo)) - (down ? sH[r * cols + o] : 0.f)) : 0.f; }
        return make_float4(v[0], v[1], v[2], v[3]);
    }
    __device__ __forceinline__ float4 besides(int r, int q) const { return gated ? load4(sH + r * cols + 4 * q) : all4(0.f); }
    // (FINE: of gates finer than a thread's four outputs too, and of those there is no room for)
    template <bool FINE> __device__ __forceinline__ void products(int parts) const {
        if (!gated) { if (T.kept) this->template sums<true>(parts); else this->template sums<false>(parts); return; }
        if constexpr (FINE) {
            if (!own().A.factors) { if (T.kept) this->template sums<true, ASKED>(parts); else this->template sums<false, ASKED>(parts); return; }
            if (lo < 2) { if (T.kept) this->template sums<true, EACH>(parts); else this->template sums<false, EACH>(parts); return; }
        }
        if (T.kept) this->template sums<true, ONE>(parts); else this->template sums<false, ONE>(parts);
    }
    // output o of row r, from its inputs' logs
    __device__ __forceinline__ float exact(int r, int o) const {
        const float* const c = matrix + out0 + o;
        if (!gated) return exact_sum(input(r, 0), 4, c, n_outputs, n_inputs);
        const float* const mine = gates_of(r); const float* const open = mine + gate.open;
        if (down) return exact_sum(input(r, 0), 4, c, n_outputs, n_inputs, open + ((out0 + o) >> lo), gate.grid, li);
        return exact_sum(input(r, 0), 4, c, n_outputs, n_inputs, open + (long)((out0 + o) >> lo) * gate.grid, 1, li) - __ldg(mine + gate.norm + out0 + o);
    }
    // a leaf's values, and a fold's: their terms alone
    __device__ __forceinline__ void terms() const {
        const int lp = lg2(P), part = tid & (P - 1), u = tid >> lp, r = u & (T.rows - 1), more = NT >> lp >> lt;
        if (r < rows) for (int q = u >> lt; q < quads; q += more) {
            float4 y;
            if (!S) y = own().leaf(r, 4 * q);
            else {
                float m; int some; const float4 x = gather(r, q, part, m, some); const float up = m - UP1;
                if (__builtin_expect(!part && less_of(x, some) != 0, 0)) y = in_logs(r, q);
                else y = make_float4(some & 1 ? lg(x.x) + up : NEG, some & 2 ? lg(x.y) + up : NEG, some & 4 ? lg(x.z) + up : NEG, some & 8 ? lg(x.w) + up : NEG);
            }
            if (!part) store4(row_at(r) + 4 * q, y);
        }
    }
};

#if !PJ_WIDE
struct RegionStep : RegionSteps<RegionStep> {
    const RegionArgs& A; MemberT* sM1; unsigned* sN; Word* sB; Word* sW; int* sK; Word* sA;
    // the step's members; each one's `nothing` [slots][2][words], and of its operands where they lie and the second columns they are for [slots][sources][2][1 + D]. Of a row and a source the columns between,
    // and those an operand joins to a first column of the row's [rows][sources][3][D], the rows before this one's [..][2]. What a row's first column is joined to [rows][D] (a leaf's)

    static int own(int rows, int inputs, int outputs, int sources, int slots, int edges, int D, int words, bool kept, int factors) {             // bytes
        return common(rows, inputs, outputs, sources, edges, kept, factors) + slots * (sizeof(MemberT) + 8 * words + 16 * sources * (1 + D)) + rows * (sources * (24 * D + 8) + 8 * D) + 6 * 16;
    }
    __device__ RegionStep(const RegionArgs& A, char* p, int tid) : RegionSteps(A, p, tid), A(A) {
        auto take = [&](int bytes) { char* const at = p; p += (bytes + 15) & ~15; return at; };
        const int S1 = A.sources_most;
        sR = reinterpret_cast<RegionT*>(take(sizeof(RegionT))); sS = reinterpret_cast<Source*>(take(S1 * sizeof(Source))); sM1 = reinterpret_cast<MemberT*>(take(A.slots * sizeof(MemberT))); sN = reinterpret_cast<unsigned*>(take(8 * A.slots * A.words));
        sB = reinterpret_cast<Word*>(take(16 * A.slots * S1 * (1 + A.D))); sF = reinterpret_cast<int*>(take(4 * A.rows * (S1 + 1))); sW = reinterpret_cast<Word*>(take(24 * A.rows * S1 * A.D)); sK = reinterpret_cast<int*>(take(8 * A.rows * S1));
        sA = reinterpret_cast<Word*>(take(8 * A.rows * A.D)); sO = reinterpret_cast<unsigned char*>(take(A.rows)); sI = reinterpret_cast<unsigned char*>(take(A.inputs / 4));
        sG = reinterpret_cast<float*>(take(GATED ? 4 * A.rows * A.factors : 0)); sH = reinterpret_cast<float*>(take(GATED ? 4 * A.rows * A.outputs : 0)); sV = reinterpret_cast<float*>(p);
    }
    __device__ __forceinline__ int sample(int r) const { return sM1[sO[r]].b; }

    // The blocks of all that this question makes, before any step asks: the CTAs note some of them each, a few at a time, a lane a first column; and wait for the others
    __device__ __forceinline__ void place(int me) const {
        int wide = 1;                                                    // the warps of one
        while (32 * wide < A.W) wide *= 2;
        const int at_once = WARPS / wide, c = tid & (32 * wide - 1);
        for (long k0 = me; k0 < A.all; k0 += (long)A.G * at_once) {
            const long k = k0 + (long)(w / wide) * A.G; const bool on = k < A.all;
            const int4* const h = reinterpret_cast<const int4*>(A.members + k); const int4 a = on ? __ldg(h) : make_int4(0, 0, 0, 0); const int room = on ? __ldg(h + 1).x : 0;
            const RegionT* const g = A.regions + (a.x >> 1); const int2 ends = __ldg(reinterpret_cast<const int2*>(&g->i)), of = __ldg(reinterpret_cast<const int2*>(&g->first));
            const Word* const first = A.live + ((long)a.y * (A.n + 1) + ends.x) * A.D; const Word* const last = A.live + ((long)a.y * (A.n + 1) + ends.y) * A.D; const Word* const next = A.bits + of.y + (long)c * A.D;
            const bool mine = on && c < of.x && __ldg(first + (c >> 6)) >> (c & 63) & 1; int rows1 = 0; Word second = 0, some[4];
#pragma unroll
            for (int z = 0; z < 4; z++) { some[z] = 0; if (z < A.D) { const Word there = __ldg(last + z); if (mine) some[z] = __ldg(next + z) & there; rows1 += __popcll(some[z]); if (c == 1 + z) second = there; } }
            int sum1 = rows1;
#pragma unroll
            for (int o = 1; o < 32; o *= 2) { const int y = __shfl_up_sync(FULL, sum1, o); if (lane >= o) sum1 += y; }
            if (lane == 31) sL[w] = sum1;
            __syncthreads();
            sum1 -= rows1;
            for (int i = w & ~(wide - 1); i < w; i++) sum1 += sL[i];
            Word* const to = A.blocks + ((2l * place_among(a.y, A.B) + (a.x & 1)) * A.R + (a.x >> 1)) * A.stride; unsigned short* const pairs = reinterpret_cast<unsigned short*>(A.values + (long)room * UNIT);
            if (on && c < of.x) reinterpret_cast<unsigned short*>(to + 1 + A.D)[c] = (unsigned short)sum1;
            if (on && c <= A.D) to[c] = c ? second : (Word)(room + pair_units(a.w)) * UNIT;
            for (int z = 0; z < A.D; z++) for (Word x = some[z]; x; x &= x - 1) pairs[sum1++] = (unsigned short)(c | (64 * z + __ffsll(x) - 1) << 8);
            __syncthreads();
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) { int* const all = A.done + A.levels; atomicAdd(all, 1); while (*const_cast<const volatile int*>(all) < A.G); }
        __threadfence();
        __syncthreads();
    }

    __device__ __forceinline__ const unsigned* none_of(int slot) const { return sN + 2 * A.words * slot; }
    // What step k says, and all that it takes before the values: while the steps before are being made
    __device__ __forceinline__ void fetch(int k) {
        const int D = A.D, each = 1 + D, F = A.sources_most + 1; const int2 cut = begin(k, A.members, sM1); const int row0 = cut.x;
        __syncthreads();
        shapes(cut.y);
        for (int i = tid; i < 2 * A.words * A.slots; i += NT) { const int u = i / (2 * A.words), b = from1 + u < s.end ? sM1[u].b : A.B; sN[i] = b < A.B ? __ldg(A.nothing + 2l * b * A.words + i - u * 2 * A.words) : 0u; }
        if (tid < rows) {                                                // (row k: whose it is, then its columns)
            const int at = row0 + tid; int u = 0;
            for (int i = 1; i < A.slots; i += 4) {
                int offset[4];
#pragma unroll
                for (int j = 0; j < 4; j++) offset[j] = i + j < A.slots && from1 + i + j < s.end ? sM1[i + j].offset : 1 << 30;
#pragma unroll
                for (int j = 0; j < 4; j++) if (offset[j] <= at) u = i + j;
            }
            const MemberT& m = sM1[u]; const int mine = at - m.offset, x = reinterpret_cast<const unsigned short*>(A.values + (long)m.at * UNIT)[mine];
            sQ[tid] = make_int2(x & 255 | x >> 8 << 16, (int)(((long)(m.at + pair_units(m.rows)) * UNIT + (long)mine * (sum ? n_outputs : n_inputs)) >> 2)); sO[tid] = u;
            if (!S && !down) {
#pragma unroll
                for (int z = 0; z < 4; z++) if (z < D) sA[tid * D + z] = __ldg(A.bits + sR->next + (long)(x & 255) * D + z);
            }
        }
        __syncthreads();
        if constexpr (SCALED) if (gated) take_gates();
        for (int x = tid; x < A.slots * 2 * S * each; x += NT) {
            const int o = x / each, u = o / (2 * S), i = o - u * 2 * S; const Source& c = sS[i >> 1]; const int r = i & 1 ? c.rb : c.ra;
            sB[(u * 2 * A.sources_most + i) * each + x - o * each] = r < 0 || from1 + u >= s.end ? 0 : A.block(r, !(i & 1) && down, sM1[u].b, none_of(u))[x - o * each];
        }
        for (int x = tid; x < S << lt; x += NT) if ((x & (A.rows - 1)) < rows) {
            const int r = x & (A.rows - 1), i = x >> lt, u = sO[r], b1 = sM1[u].b; const Source& c = sS[i]; Word* const some = sW + 3 * D * x; int many = c.mid < 0;
            const int p = c.of & 1 ? sQ[r].x >> 16 : sQ[r].x & 0xffff, q = c.of & 4 ? sQ[r].x >> 16 : sQ[r].x & 0xffff;                  // the columns that the operands share with the row
            const unsigned short* const ha = c.of & 2 ? nullptr : A.before(A.block(c.ra, down, b1, none_of(u))); const unsigned short* const hb = c.rb < 0 || c.of & 8 ? nullptr : A.before(A.block(c.rb, 0, b1, none_of(u)));
            const Word* const between = A.live + ((long)b1 * (A.n + 1) + max(c.mid, 0)) * D;
#pragma unroll
            for (int z = 0; z < 4; z++) if (z < D) {
                const Word a = __ldg(A.bits + c.sa + (long)p * D + z), b = c.rb < 0 ? 0 : __ldg(A.bits + c.sb + (long)q * D + z), both = c.mid < 0 ? 0 : a & b & __ldg(between + z);
                some[z] = both; some[D + z] = a; some[2 * D + z] = b; many += __popcll(both);
            }
            sK[2 * x] = ha ? ha[p] : 0; sK[2 * x + 1] = hb ? hb[q] : 0;
            sF[r * F + i] = many;
        }
        __syncthreads();
        const int parts = 8 * D, most = edges_begin();                   // (a lane eight of the columns between, for a row and a source)
        for (int x = tid; x < (S << lt) * parts; x += NT) {
            const int t = x / parts, r = t & (A.rows - 1), i = t >> lt, part = x - t * parts, z = part >> 3, shift = 8 * (part & 7);
            if (r >= rows) continue;
            const int slot = sO[r]; const Source& c = sS[i]; const Word* const some = sW + 3 * D * t; const Word* const a = sB + 2 * (slot * A.sources_most + i) * each; const Word* const b = a + each; int2* const e = sE + r * A.edges;
            const long long a0 = (long long)a[0] + (down ? c.skip : -c.k0), b0 = (long long)b[0] - (down ? 0 : c.k0); int at = sF[r * F + i];
            const int shared_a = c.of & 1 ? sQ[r].x >> 16 : sQ[r].x & 0xffff, shared_b = c.of & 4 ? sQ[r].x >> 16 : sQ[r].x & 0xffff;
            if (c.mid < 0) { if (part == 0) e[at] = make_int2((int)((a0 + (long)(sK[2 * t] + places(some + D, a + 1, sQ[r].x >> 16)) * c.wa) >> 2), NONE); continue; }
            unsigned left = some[z] >> shift & 0xff;
            if (!left) continue;
#pragma unroll
            for (int y = 0; y < 4; y++) if (y <= z) at += __popcll(some[y] & (y < z ? ~0ull : (1ull << shift) - 1));
            const unsigned short* const u = c.of & 2 ? A.before(A.block(c.ra, down, sM1[slot].b, none_of(slot))) : nullptr; const unsigned short* const v = c.of & 8 ? A.before(A.block(c.rb, 0, sM1[slot].b, none_of(slot))) : nullptr;
            while (left) {
                int m[4], ha[4], hb[4]; Word wa[4][4], wb[4][4];
#pragma unroll
                for (int y = 0; y < 4; y++) { m[y] = left ? 8 * part + __ffs(left) - 1 : -1; left &= left - 1; }
#pragma unroll
                for (int y = 0; y < 4; y++) {
                    ha[y] = u && m[y] >= 0 ? u[m[y]] : 0; hb[y] = v && m[y] >= 0 ? v[m[y]] : 0;
#pragma unroll
                    for (int j = 0; j < 4; j++) { wa[y][j] = u && m[y] >= 0 && j < D ? __ldg(A.bits + c.na + (long)m[y] * D + j) : 0; wb[y][j] = v && m[y] >= 0 && j < D ? __ldg(A.bits + c.nb + (long)m[y] * D + j) : 0; }
                }
#pragma unroll
                for (int y = 0; y < 4; y++) if (m[y] >= 0) {
                    const int ra = u ? ha[y] + places(wa[y], a + 1, shared_a) : sK[2 * t] + places(some + D, a + 1, m[y]), rb = v ? hb[y] + places(wb[y], b + 1, shared_b) : sK[2 * t + 1] + places(some + 2 * D, b + 1, m[y]);
                    e[at++] = make_int2((int)((a0 + (long)ra * c.wa) >> 2), (int)((b0 + (long)rb * c.wb) >> 2));
                }
            }
        }
        share(most);
        __syncthreads();
    }

    // the value of a leaf's four nodes from k on for row r, before the evidence beside it
    __device__ __forceinline__ float4 leaf(int r, int k) const {
        const int x = sQ[r].x & 0xffff, y = sQ[r].x >> 16; const MemberT& m = sM1[sO[r]];
        if (m.token >= 0) {
            if (__ldg(A.jump + ((long)sR->var * A.signs + m.sign) * A.W + x) != y) return all4(NEG);
            const float* const p = sR->probs + m.token + k * sR->step;
            return logp4(across4(p, (int)sR->step));
        }
        const int set = __ldg(A.sets + __ldg(A.set_first + (long)sR->var * (A.W + 1) + x) + places(sA + r * A.D, sA + r * A.D, y));
        return ask4(sR->sets + (long)set * n_inputs + k);
    }
};

// CTA: steps in turn, then of the targets. While the CTAs of one level make it, those of the next already fetch what theirs say. (FINE: a kernel of its own, which needs more registers than there are)
template <bool FINE> __global__ void __launch_bounds__(NT, 2) pf_regions_kernel(const RegionArgs A, const SweepArgs Q) {
    extern __shared__ __align__(16) float raw[];
    auto grid = cooperative_groups::this_grid();
    const int tid = threadIdx.x, me = blockIdx.x;
    if (Q.across > 1) for (long e = (long)me * NT + tid; e < Q.entries; e += (long)A.G * NT) Q.peak[e] = ordered(LOW);
    RegionStep s(A, reinterpret_cast<char*>(raw), tid);
    s.place(me);
    for (int k = me; k < A.count; k += A.G) {
        s.fetch(k); s.wait(s.level, s.s.before);
        if (s.sum) s.run<FINE>(); else s.terms();
        s.tell_done();
    }
    if (Q.across > 1) grid.sync();                                       // (the largest numbers are cleared first)
    __syncthreads();
    int c = me; const int all = Q.targets * Q.blocks;
    if (c < all) {                                                       // (what the first target says, while the last steps are being made)
        Answer_<true> a(Q, raw, c / Q.blocks, c % Q.blocks, tid);
        s.wait(A.levels, A.last);
        a.make();
        __syncthreads();
        c += A.G;
    } else s.wait(A.levels, A.last);
    if (A.root >= 0 && !tid) for (int b = me; b < A.B; b += A.G) {       // (p(evidence, constraint): what the root makes of all)
        const float x = *const_cast<const volatile float*>(A.values + (long long)A.block(A.root, 0, b, A.nothing + 2l * b * A.words)[0]);
        Q.total[b] = x; if (Q.ln) Q.ln[b] = x * LN2;
    }
    for (; c < all; c += A.G) {
        Answer_<true> a(Q, raw, c / Q.blocks, c % Q.blocks, tid);
        __syncthreads();
        a.make();
        __syncthreads();
    }
    if (!Q.targets || Q.blocks == 1) return;
    grid.sync();
    for (int k = me; k < all; k += A.G) close(Q, k / Q.blocks, k % Q.blocks, tid);
}
#endif
// Every sum's parameters as matrices [children][nodes] (`up`) and [nodes][children]: 0 where there is no edge, both sides to a multiple of four
struct MatrixT { const int* first; float* out; int blocks, lb, lc, M, N, up, pad[2]; };                         // (its nodes, its children)
struct MatricesArgs { const MatrixT* of; const int2* tiles; const float* theta; };
__global__ void __launch_bounds__(NT) pf_matrices_kernel(const MatricesArgs A) {                               // CTA (tile {matrix, NT of the second | eight of the first << 16})
    const int2 t = __ldg(A.tiles + blockIdx.x); const MatrixT m = A.of[t.x];
    const int in = (m.up ? m.N : m.M) + 3 & ~3, out = (m.up ? m.M : m.N) + 3 & ~3, o = NT * (t.y & 0xffff) + threadIdx.x, from = 8 * (t.y >> 16);
    if (o >= out) return;
    for (int k = from; k < min(in, from + 8); k++) {
        const int i = m.up ? o : k, j = m.up ? k : o; float x = 0.f;
        if (i < m.M && j < m.N) { const int f = __ldg(m.first + (long)(i >> m.lb) * m.blocks + (j >> m.lc)); if (f >= 0) x = __ldg(A.theta + f + ((long)(j & ((1 << m.lc) - 1)) << m.lb) + (i & ((1 << m.lb) - 1))); }
        m.out[(long)k * out + o] = x;
    }
}

#if PJ_GATED
// A sum and its gates, as the host tells them: where its blocks' parameters begin [node blocks][child blocks] (-1: no edge), its matrix `up`; its cells among a sample's [nodes' gates][theirs], the one of
// these that a gate of its children is (none: in order); where what `GateT` says goes (own: its `grid`)
struct GateOf { const int* first; const float* up; const int* map; long long cell; int open, most, norm, blocks, lb, lc, N, C, theirs, own, lgn, lgc; };
struct GatesArgs { const GateOf* of; const int2* tiles; const float* gates; float* out; long long cells, apart; };                       // (out: 0x80 bytes at first)
constexpr int GATED_NODES = 64, GATED_PARTS = 4 * NT / GATED_NODES;      // the nodes a CTA of GATES does, a lane four of them; the parts of the children, whose sums meet
// Of a sum under a sample's gates: these relative to the largest of their node's, log2, the largest of those of every gate of its children, and what a node's parameters times them add up to, log2 (`GateT`)
__global__ void __launch_bounds__(NT) pf_gates_kernel(const GatesArgs A) {                                     // CTA (tile {sum, GATED_NODES of its nodes}, sample)
    __shared__ int best[GATED_NODES]; __shared__ float4 sums[GATED_PARTS][GATED_NODES / 4][2]; extern __shared__ int peak[];             // (of a node's gates; of a child's [own])
    const int2 t = __ldg(A.tiles + blockIdx.x); const GateOf g = A.of[t.x];
    const int tid = threadIdx.x, N = (g.N + 3) & ~3, n0 = GATED_NODES * t.y, nodes = min(GATED_NODES, N - n0), g0 = n0 >> g.lgn, rows = ((nodes - 1) >> g.lgn) + 1;           // (the gates of its nodes)
    const float* const from = A.gates + (long)blockIdx.y * A.cells + g.cell; float* const to = A.out + (long)blockIdx.y * A.apart;
    auto cell = [&](int row, int j) { return __ldg(from + (long)row * g.theirs + (g.map ? __ldg(g.map + j) : j)); };
    auto open = [&](int row, int j) {                                    // (of an edge)
        const int i = row << g.lgn, k = j << g.lgc;
        return i < g.N && __ldg(g.first + (long)(i >> g.lb) * g.blocks + (k >> g.lc)) >= 0 ? cell(row, j) : NEG;
    };
    if (tid < GATED_NODES) best[tid] = ordered(NEG);
    for (int j = tid; j < g.own; j += NT) peak[j] = ordered(NEG);
    __syncthreads();
    for (int e = tid; e < rows * g.own; e += NT) { const float x = open(g0 + e % rows, e / rows); if (x > NEG) atomicMax(best + e % rows, ordered(x)); }
    __syncthreads();
    for (int e = tid; e < rows * g.own; e += NT) {
        const int row = g0 + e % rows, j = e / rows; const float x = open(row, j), y = x > NEG ? (x - unordered(best[row - g0])) * LOG2E : NEG;
        to[g.open + (long)row * g.own + j] = y;                          // (several CTAs the same, of one gate for more nodes than theirs)
        if (y > NEG) atomicMax(peak + j, ordered(y));
    }
    const int q = tid & (GATED_NODES / 4 - 1), p = tid / (GATED_NODES / 4); Acc4 v; v.clear();
    if (4 * q < nodes) for (int k = p; k < g.C; k += 4 * GATED_PARTS) {
        float4 a[4], x[4];
        auto relative = [&](int i, int j) { const int row = (n0 + i) >> g.lgn; const float m = unordered(best[row - g0]); return m > NEG ? (cell(row, j) - m) * LOG2E : NEG; };
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int c = k + u * GATED_PARTS, j = c >> g.lgc; const bool on = c < g.C;
            a[u] = on ? ask4(g.up + (long)c * N + n0 + 4 * q) : all4(0.f);
            x[u] = !on ? all4(NEG) : g.lgn > 1 ? all4(relative(4 * q, j)) : make_float4(relative(4 * q, j), relative(4 * q + 1, j), relative(4 * q + 2, j), relative(4 * q + 3, j));
        }
#pragma unroll
        for (int u = 0; u < 4; u++) a[u] = add4(logp4(a[u]), x[u]);
        v.add(a);
    }
    sums[p][q][0] = make_float4(v.x.m, v.y.m, v.z.m, v.w.m); sums[p][q][1] = make_float4(v.x.a, v.y.a, v.z.a, v.w.a);
    __syncthreads();
    for (int j = tid; j < g.own; j += NT) if (peak[j] > ordered(NEG)) atomicMax(reinterpret_cast<int*>(to + g.most) + j, peak[j]);
    if (tid >= nodes) return;
    Acc s; s.clear();
#pragma unroll 4
    for (int i = 0; i < GATED_PARTS; i++) s.add(Acc{reinterpret_cast<const float*>(sums[i][tid >> 2])[tid & 3], reinterpret_cast<const float*>(sums[i][tid >> 2])[4 + (tid & 3)]});
    const float y = s.log();
    to[g.norm + n0 + tid] = y > NEG ? y : -LOW;
}
#endif

// -------------------------------------------------------------------------------------------------

int fours(int n) { return (n + 3) & ~3; }

// How many pairs of a sample's columns, `first` at one boundary by `last` at another, are joined: bits [first][D]
inline int joined(const Word* bits, const Mask& first, const Mask& last, int D) {
    int k = 0;
    if (D == 1) each(first, [&](int q) { k += __builtin_popcountll(bits[q] & last[0]); });
    else if (D == 2) each(first, [&](int q) { k += __builtin_popcountll(bits[2 * q] & last[0]) + __builtin_popcountll(bits[2 * q + 1] & last[1]); });
    else each(first, [&](int q) { for (int z = 0; z < D; z++) k += __builtin_popcountll(bits[q * D + z] & last[z]); });
    return k;
}

// A circuit's regions, children before their parents (`..queries.regions`), and what the kernels read of them that no question changes, but for the columns of the automaton
struct Net {
    struct Region { int i, j, N, C, kind; torch::Tensor first; int block, ch_block, layer; int64_t at, step; };         // (a sum's: where its blocks' parameters begin [node blocks][its children's], as Level's; a leaf's: its distributions, as Level's)
    struct Term { int of, left, right, k0, K; };                         // of what (a sum, or a fold) it is one, its operands (right: -1, none), the first of the children it gives and how many
    std::vector<Region> regions; std::vector<Term> terms; std::vector<int> width; int W, n, root; bool fits = true;       // (width: the columns of a boundary; fits: whether the kernels take it)
    std::vector<int> up0, down0, leaf, term;                             // the first of a region's terms among the sources; of the products it is in; a variable's leaf; the first of a region's terms
    std::vector<std::array<int, 2>> beside;                              // by source: the regions it reads -- up: inside both; down: outside the first, inside the second
    std::vector<Source> sources; std::vector<RegionT> told; int most_nodes = 4, most_children = 4;
    struct Sides { std::array<int, 2> first, last; }; std::vector<Sides> sides;                                              // by source, of both operands: what their columns are, 0 the row's first, 1 its second, 2 the one between
    // GATED: a sum's gates: where they begin among a sample's cells (-1: none), how many of its children's a node's has, log2 of the nodes and of the children of one; which of these one of its children's is (none: in order)
    struct Gate { int64_t cell = -1; int grid = 0, lgn = 0, lgc = 0; torch::Tensor map; }; std::vector<Gate> gates;
    int width_of(int r, int beside) const { return fours(beside && told[r].kind == SUM ? told[r].C : told[r].N); }                 // (the floats of a row of its values)

    Net(std::vector<Region> regions1, std::vector<Term> terms1, std::vector<int> width1, int W) : regions(std::move(regions1)), terms(std::move(terms1)), width(std::move(width1)), W(W), n(width.size() - 1), root(regions.size() - 1) {
        const int R = regions.size();
        told.resize(R); leaf.assign(n, -1); gates.resize(R); term.assign(R, -1);
        for (int r = 0; r < R; r++) {
            const Region& g = regions[r]; RegionT& t = told[r];
            t = RegionT{}; t.i = g.i; t.j = g.j; t.N = g.N; t.C = g.C; t.kind = g.kind; t.var = g.i; t.first = width[g.i];
            if (g.kind == LEAF) leaf[g.i] = r;
            most_nodes = std::max(most_nodes, fours(g.N)); if (g.kind == SUM) most_children = std::max(most_children, fours(g.C));
        }
        std::vector<std::vector<int>> of(R), in(R);
        for (int k = 0; k < (int)terms.size(); k++) { const Term& t = terms[k]; of[t.of].push_back(k); in[t.left].push_back(k); if (t.right >= 0) in[t.right].push_back(k); }
        for (int r = 0; r < R; r++) if (!of[r].empty()) term[r] = of[r][0];
        // the bits of `Source::of`: whether the column that an operand shares with the row is the row's second; whether it is its own second
        auto add = [&](Source c, Sides x) {
            c.of = 0;
            for (int k : {0, 1}) if (k == 0 || c.rb >= 0) c.of |= (x.first[k] == 2 ? (x.last[k] == 1) | 2 : x.first[k] == 1) << 2 * k;
            sources.push_back(c); sides.push_back(x); beside.push_back({c.ra, c.rb});
        };
        for (int r = 0; r < R; r++) {
            up0.push_back(sources.size()); told[r].up0 = sources.size(); told[r].ups = of[r].size();
            for (int k : of[r]) {
                const Term& t = terms[k]; Source c{}; c.k0 = t.k0; c.K = t.K; c.ra = t.left; c.rb = t.right; c.wa = width_of(t.left, 0); c.mid = -1;
                if (t.right >= 0) { c.mid = told[t.left].j; c.wb = width_of(t.right, 0); }
                add(c, {{0, 2}, {t.right >= 0 ? 2 : 1, 1}});
            }
        }
        up0.push_back(sources.size());
        for (int r = 0; r < R; r++) {
            down0.push_back(sources.size()); told[r].down0 = sources.size(); told[r].downs = in[r].size();
            for (int k : in[r]) {
                const Term& t = terms[k]; const RegionT& p = told[t.of]; Source c{}; c.K = told[r].N; c.ra = t.of; c.rb = -1; c.wa = width_of(t.of, 1); c.skip = p.kind == SUM ? t.k0 : 0; c.mid = -1;
                if (t.right < 0) { add(c, {{0, 0}, {1, 0}}); continue; }
                const bool left = t.left == r;                           // (the other operand after it, or before)
                c.rb = left ? t.right : t.left; c.wb = width_of(c.rb, 0); c.mid = left ? p.j : p.i;
                add(c, left ? Sides{{0, 1}, {2, 2}} : Sides{{2, 2}, {1, 0}});
            }
        }
        down0.push_back(sources.size());
    }
};

#if !PJ_WIDE
// ... and an automaton of few
struct Circuit : Net {
    int D;                                                               // the words of a boundary's columns
    std::vector<Word> bits; std::vector<int> pairs, most;                // `RegionArgs::bits`; by region, the joined pairs of its boundaries' columns; by source, the most edges of a row, at most
    int stride() const { return (1 + D + (2 * W + 7) / 8 + 1) & ~1; }    // (`RegionArgs::stride`)
    torch::Tensor d_sources, d_bits, d_set_first, d_sets;

    Circuit(std::vector<Region> regions1, std::vector<Term> terms1, std::vector<int> width1, int W, const Columns& a, torch::Device dev) : Net(std::move(regions1), std::move(terms1), std::move(width1), W), D((W + 63) / 64) {
        const int R = regions.size();
        // which columns some string between two boundaries joins, by the first and by the second: of a variable the automaton's steps, of a region those of two that it is made of
        struct Span { int next, back, pairs, row, column; };             // (where the bits begin; how many, the most of a first column, and of a second)
        std::map<std::pair<int, int>, Span> spans; std::vector<const Span*> span(R);
        for (int r = 0; r < R; r++) {
            const Region& g = regions[r]; const auto [at, fresh] = spans.emplace(std::pair<int, int>{g.i, g.j}, Span{}); Span& s = at->second; span[r] = &s;
            if (fresh) {
                const int A = width[g.i], C = width[g.j];
                s = Span{(int)bits.size(), (int)bits.size() + A * D, 0, 0, 0};
                bits.resize(bits.size() + (size_t)(A + C) * D, 0);
                Word* const next = bits.data() + s.next; Word* const back = bits.data() + s.back;
                if (g.kind == LEAF) for (int q = 0; q < A; q++) std::copy_n(a.after[(int64_t)g.i * W + q].begin(), D, next + q * D);
                else {
                    const Term& t = terms[term[r]]; const Word* const u = bits.data() + span[t.left]->next; const Word* const v = bits.data() + span[t.right]->next; const int M = width[told[t.left].j];              // (one that is alone is over the same variables: not new)
                    for (int q = 0; q < A; q++) for (int m = 0; m < M; m++) if (u[q * D + (m >> 6)] >> (m & 63) & 1) for (int z = 0; z < D; z++) next[q * D + z] |= v[m * D + z];
                }
                std::vector<int> column(C, 0);
                for (int q = 0; q < A; q++) {
                    int row = 0;
                    for (int z = 0; z < D; z++) for (Word x = next[q * D + z]; x; x &= x - 1) { const int c = 64 * z + __builtin_ctzll(x); back[c * D + (q >> 6)] |= 1ull << (q & 63); column[c]++; row++; }
                    s.pairs += row; s.row = std::max(s.row, row);
                }
                for (int k : column) s.column = std::max(s.column, k);
            }
            told[r].next = s.next; pairs.push_back(s.pairs);
        }
        // where the bits begin that an operand joins to the column it shares with the row, how many at most
        for (size_t k = 0; k < sources.size(); k++) {
            Source& c = sources[k]; std::array<int, 2> many{1, 1};
            for (int x : {0, 1}) if (const int r = x ? c.rb : c.ra; r >= 0) {
                const bool second = sides[k].first[x] == 2;
                (x ? c.sb : c.sa) = second ? span[r]->back : span[r]->next; (x ? c.nb : c.na) = told[r].next; many[x] = second ? span[r]->column : span[r]->row;
            }
            most.push_back(c.rb < 0 ? 1 : std::min({many[0], many[1], width[c.mid]}));
        }
        // a variable's steps, by their first column, then the next one, as those are joined
        std::vector<int> set_first((size_t)n * (W + 1)), sets(a.out.size()); std::vector<std::pair<int, int>> steps;
        for (int t = 0; t < n; t++) for (int q = 0; q <= W; q++) {
            const int64_t* const at = a.at.data() + (int64_t)t * (W + 1); set_first[t * (W + 1) + q] = (int)at[q];
            if (q == W || t && at[0] == at[-(W + 1)] && at[W] == at[-1]) continue;                                       // (the variable before's: `Columns`)
            steps.clear();
            for (int64_t e = at[q]; e < at[q + 1]; e++) steps.push_back({a.out[e] >> 16, a.out[e] & 0xffff});
            std::sort(steps.begin(), steps.end());
            for (size_t e = 0; e < steps.size(); e++) sets[at[q] + e] = steps[e].second;
        }
        Parcel p;
        p.add(d_sources, torch::from_blob(sources.data(), {(int64_t)(sources.size() * sizeof(Source) / 8)}, torch::kLong)); p.add(d_bits, torch::from_blob(bits.data(), {(int64_t)bits.size()}, torch::kLong));
        p.add(d_set_first, set_first); p.add(d_sets, sets); p.send(dev);
    }
};

#endif

// What a question makes, inside a region or beside it, in which level, for which samples (`NetQuestion::kin_from`)
struct Made { int region, down, level, kin; };

// A session's questions about a circuit, and the values under the last one's evidence, whichever columns those of a sample are for
struct NetSession : Sweep {
    std::shared_ptr<const Net> net;
    torch::Tensor matrices, d_regions;                                   // the sums'; the circuit's `RegionT` with where this session's lie
    std::vector<const float*> by_node;                                   // by region, a sum's parameters [nodes][children, to a multiple of four] on the device
    // (`values`: `StepArgs::values`; `rooms`: where they lie [samples + 1][inside, beside][regions], the first those with nothing observed: a row a pair of columns)
    std::vector<char> has, has_blank;                                    // whether the values are there, of a sample [samples][inside, beside][regions], and with nothing observed
    std::vector<char> says, wanted; std::vector<int> counted; std::vector<Made> found, made; std::vector<WorkT> works; std::vector<int2> step;             // (scratch)
    // GATED: the samples' gates and norms [samples, or 1: all theirs][floats of one]; by region the sums' (`GateT`), here and on the device, and whether what stands inside, or beside, is a sample's own whatever is observed
    torch::Tensor weights, d_gates; std::vector<GateT> gated; std::vector<char> own_in, own_out;
    int levels = 0, steps = 0; double work = 0;                          // the last question's, for tests
    void forget_net() { Sweep::forget(); matrices = d_regions = weights = d_gates = torch::Tensor(); has_blank.clear(); }
    // (those with nothing observed lie in one block with the samples': made again where that is much larger than they need)
    void rest() {
        B = 0; held.clear(); seen.clear(); has.clear();
        if (has_blank.empty() || !values.defined()) { values = torch::Tensor(); rooms.clear(0); return; }
        rooms.keep(has_blank, has_blank.size());
        if (values.numel() <= 2 * UNIT * rooms.taken + (1 << 20)) return;
        const torch::Tensor old = values; const int64_t size = UNIT * std::max<int64_t>(rooms.taken, 1); values = torch::empty({size}, f32());
        TORCH_CHECK(cudaMemcpyAsync(values.data_ptr<float>(), old.const_data_ptr<float>(), 4 * size, cudaMemcpyDeviceToDevice, at::cuda::getCurrentCUDAStream()) == cudaSuccess, "a session's values");
    }

    // The sums' parameters both ways, and the regions as this session has them
    void begin() {
        const auto stream = at::cuda::getCurrentCUDAStream();
        std::vector<MatrixT> made; std::vector<int2> tiles; std::map<std::tuple<const int*, int, int>, int> number; std::vector<int> of(net->regions.size(), -1); std::vector<int64_t> at; int64_t size = 0;
        for (size_t r = 0; r < net->regions.size(); r++) {
            const Net::Region& g = net->regions[r];
            if (g.kind != SUM) continue;
            auto [i, fresh] = number.emplace(std::tuple<const int*, int, int>{rd<int>(g.first), g.N, g.C}, (int)made.size());
            of[r] = i->second;
            if (!fresh) continue;
            for (int up : {1, 0}) {
                const int m = made.size(), ins = fours(up ? g.C : g.N), outs = fours(up ? g.N : g.C);
                made.push_back({rd<int>(g.first), nullptr, (int)g.first.size(1), __builtin_ctz(g.block), __builtin_ctz(g.ch_block), g.N, g.C, up, {0, 0}});
                at.push_back(size); size += ((int64_t)ins * outs + 15) & ~15ll;
                for (int x = 0; x * NT < outs; x++) for (int y = 0; y * 8 < ins; y++) tiles.push_back({m, x | y << 16});
            }
        }
        matrices = torch::empty({size}, f32());
        for (size_t m = 0; m < made.size(); m++) made[m].out = matrices.data_ptr<float>() + at[m];
        by_node.clear();
        std::vector<RegionT> all = net->told;
        for (size_t r = 0; r < all.size(); r++) {
            const Net::Region& g = net->regions[r]; RegionT& t = all[r];
            if (g.kind == SUM) { t.up = made[of[r]].out; t.down = made[of[r] + 1].out; }
            if (g.kind == LEAF) { t.sets = masses_of(g.i); t.probs = rd<float>(probs[g.layer]) + g.at; t.step = g.step; }
            by_node.push_back(all[r].down);
        }
        const int64_t b0 = sizeof(RegionT) * all.size(), b1 = b0 + sizeof(MatrixT) * made.size(), b2 = b1 + sizeof(int2) * tiles.size();
        std::vector<char> w(b2);
        std::memcpy(w.data(), all.data(), b0); std::memcpy(w.data() + b0, made.data(), b1 - b0); std::memcpy(w.data() + b1, tiles.data(), b2 - b1);
        d_regions = torch::empty({(b2 + 63) / 64 * 8}, theta.options().dtype(torch::kLong)); char* const d = reinterpret_cast<char*>(d_regions.data_ptr<int64_t>());
        TORCH_CHECK(cudaMemcpyAsync(d, w.data(), b2, cudaMemcpyHostToDevice, stream) == cudaSuccess, "a circuit's regions");
        launch(pf_matrices_kernel, 0, dim3(tiles.size()), MatricesArgs{reinterpret_cast<const MatrixT*>(d + b0), reinterpret_cast<const int2*>(d + b1), rd<float>(theta)});
#if PJ_GATED
        if (gates.defined()) weigh(all);
#endif
    }
    // room for what the device is told of the values, `each` longs a place: that of those with nothing observed goes along where there is too little
    void told_of(torch::Tensor& of, int64_t each, int64_t samples) {
        const int64_t R = net->regions.size(), size = 2 * R * (samples + 1) * each;
        if (of.defined() && of.numel() >= size) return;
        const torch::Tensor old = of; of = torch::empty({size}, theta.options().dtype(torch::kLong));
        if (old.defined() && std::count(has_blank.begin(), has_blank.end(), 1))
            TORCH_CHECK(cudaMemcpyAsync(of.data_ptr<int64_t>(), old.const_data_ptr<int64_t>(), 16 * R * each, cudaMemcpyDeviceToDevice, at::cuda::getCurrentCUDAStream()) == cudaSuccess, "a session's values");
    }
    // whose gates count: of every region's sum
    void whose() {
        const int R = net->regions.size(); own_in.assign(R, 0); own_out.assign(R, 0); gated.assign(R, GateT{});
        if (!gates.defined()) return;
        for (int r = 0; r < R; r++) if (on[r]) { const Net::Gate& a = net->gates[r]; gated[r] = GateT{0, 0, 0, net->regions[r].C >> a.lgc, a.lgn, a.lgc, 1, 0}; }
        if (gates.size(0) == 1) return;                                  // (all samples')
        auto some = [&](int from, int to, const std::vector<char>& first) { for (int i = from; i < to; i++) if (first[net->beside[i][0]] || net->beside[i][1] >= 0 && own_in[net->beside[i][1]]) return true; return false; };
        for (int r = 0; r < R; r++) own_in[r] = on[r] || some(net->up0[r], net->up0[r + 1], own_in);
        for (int r = R - 1; r >= 0; r--) own_out[r] = on[r] || some(net->down0[r], net->down0[r + 1], own_out);
    }
#if PJ_GATED
    // `weights`, those of sums of the same parameters and cells once
    void weigh(const std::vector<RegionT>& told) {
        const int R = told.size(); std::vector<GateOf> sums; std::vector<int2> tiles; std::map<std::tuple<const int*, int64_t, const int*, int, int>, int> known; int64_t size = 0; int grid = 0;
        for (int r = 0; r < R; r++) if (gated[r].on) {
            const Net::Region& g = net->regions[r]; const Net::Gate& a = net->gates[r]; GateT& t = gated[r]; const int N = fours(g.N);
            const auto [i, fresh] = known.emplace(std::tuple<const int*, int64_t, const int*, int, int>{rd<int>(g.first), a.cell, rd<int>(a.map), g.N, g.C}, r);
            if (!fresh) { t = gated[i->second]; continue; }
            t.open = size; t.most = t.open + fours(((N - 1 >> a.lgn) + 1) * t.grid); t.norm = t.most + fours(t.grid); size = (int64_t)t.norm + N; grid = std::max(grid, t.grid);
            TORCH_CHECK(size < 1ll << 30, "a circuit's gates: more than a session's kernels number");
            for (int x = 0; x * GATED_NODES < N; x++) tiles.push_back({(int)sums.size(), x});
            sums.push_back({rd<int>(g.first), told[r].up, rd<int>(a.map), a.cell, t.open, t.most, t.norm, (int)g.first.size(1), __builtin_ctz(g.block), __builtin_ctz(g.ch_block), g.N, g.C, a.grid, t.grid, a.lgn, a.lgc});
        }
        const int64_t b0 = sizeof(GateT) * R, b1 = b0 + sizeof(GateOf) * sums.size(), b2 = b1 + sizeof(int2) * tiles.size(), samples = gates.size(0); size = (size + 15) & ~15ll;
        std::vector<char> w(b2);
        std::memcpy(w.data(), gated.data(), b0); std::memcpy(w.data() + b0, sums.data(), b1 - b0); std::memcpy(w.data() + b1, tiles.data(), b2 - b1);
        d_gates = torch::empty({(b2 + 63) / 64 * 8}, theta.options().dtype(torch::kLong)); char* const d = reinterpret_cast<char*>(d_gates.data_ptr<int64_t>());
        const auto stream = at::cuda::getCurrentCUDAStream(); weights = torch::empty({samples, size}, f32());
        TORCH_CHECK(cudaMemcpyAsync(d, w.data(), b2, cudaMemcpyHostToDevice, stream) == cudaSuccess && (!size || cudaMemsetAsync(weights.data_ptr<float>(), 0x80, 4 * samples * size, stream) == cudaSuccess), "a circuit's gates");
        launch(pf_gates_kernel, 4 * grid, dim3(tiles.size(), samples), GatesArgs{reinterpret_cast<const GateOf*>(d + b0), reinterpret_cast<const int2*>(d + b1), rd<float>(gates), weights.data_ptr<float>(), (long long)gates.size(1), (long long)size});
    }
#endif
};

// A question about a circuit: what is to be made, and how that is cut; which columns a sample can be at, what rows it has of these, and the launch are others'
struct NetQuestion : Question {
    NetSession& t; const Net& net; const int R0;                         // R0: the regions
    NetQuestion(NetSession& t) : Question(t), t(t), net(*t.net), R0(t.net->regions.size()) {}
    virtual const void* kernel() const = 0;
    std::pair<int, int> room(bool, int, int smem) const override { return room_for(kernel(), smem); }
    // the samples that no string goes with: at no columns but one at the ends; whether the kept values' samples can be at others now, to `says` [B][len] from boundary 0's on, `at` a sample's; whether the values
    // kept of a region are for all columns that sample b can be at now; that nothing is kept
    virtual void settle() = 0; virtual void others(char* says, int len) const = 0; virtual bool holds_for(int r, int beside, int64_t b) const = 0; virtual void renew() = 0;
    // a CTA's bytes for so many rows and outputs at once
    virtual int bytes_of(int rows, int outs, bool kept) const = 0;
    // of a work that is no region's (`region` < 0), how many steps
    virtual int pieces_of(const WorkT&) const { return 0; }
    // ---- where a sample's values lie (`B`: those with nothing observed). `Regions` has them anew from here on: what it keeps counts again when this question is answered
    int64_t used = 0;                                                    // the units of what it has kept
    int64_t room_of(int r, int beside, int64_t b) const { return (2 * b + beside) * R0 + r; }                // among the samples'
    int64_t place_of_room(int r, int beside, int64_t b) const { return (2 * place_among(b, B) + beside) * R0 + r; }                        // ... and those with nothing observed (`Rooms`, and what the device is told of it)

    // (a draw: which variables of its rows are to be drawn [B][n]; then what stands inside the regions they are in, and inside their operands, is wanted, and no more)
    const bool* drawn = nullptr;

    // ---- what is to be made, by level: what follows from the levels before
    std::vector<Made>& made = t.made; std::vector<int> from;             // (a level's from `from` on [levels + 1])
    std::vector<unsigned> nothing; int words = 0;                        // bits [B][2][words]: the regions with nothing observed, those with nothing beside them
    // Samples are KIN that observe and ask for the same variables, of which the same are others than they were, and have the same values still: they make the same. The first sample of each kin, whose
    // the samples are, one kin's after another's; `kins`, one past them: the sample with nothing observed
    std::vector<int> kin_from, kin_list; int kins = 0;

    void plan() {
        const int R1 = R0, len = 2 * n + 1; const bool worn = t.rooms.worn(); fits = B == t.B && !worn;
        if (!t.d_regions.defined()) t.whose();
        const char* const own_in = t.own_in.data(); const char* const own_out = t.own_out.data();
        if (worn || t.has_blank.empty()) { t.has_blank.assign(2 * R1, 0); t.rooms.clear(2 * R1 * (B + 1)); }                                  // (one block for all: all anew)
        if (!fits) { t.rooms.keep(t.has_blank, 2 * R1 * (B + 1)); t.has.assign(2 * R1 * B, 0); renew(); }                                    // (.. or another number of samples: those with nothing observed stay)
        used = t.rooms.taken; t.B = 0;
        settle();                                                        // (an impossible string: -inf, by what it is made of)
        // what a sample says of every variable, bits: 1 it is observed, 2 it is other than it was, 4 it is asked for; then of every boundary: whether it can be at columns where it could not
        std::vector<char>& says = t.says; says.assign(B * len, 0);
        for (int64_t b = 0; b < B; b++) {
            const int64_t* const y = x.data() + b * n; const int64_t* const z = fits ? s.held.data() + b * n : nullptr; char* const a = says.data() + b * len;
            for (int l = 0; l < n; l++) a[l] = (y[l] >= 0) | (z && y[l] != z[l]) << 1;
        }
        if (fits) others(says.data() + n, len);
        for (const auto& [g, ts] : targets) for (const Target& o : ts) says[o.b * len + o.t] |= 4;
        if (drawn) for (int64_t b = 0; b < B; b++) for (int l = 0; l < n; l++) if (drawn[b * n + l] && x[b * n + l] < 0) says[b * len + l] |= 8;
        std::vector<int> first, kin(B);
        for (int64_t b = 0; b < B; b++) {
            const char* const a = says.data() + b * len; int k = first.size();
            if (!std::memchr(a + n, 1, n + 1)) for (int j = k - 1; j >= 0 && j >= (int)first.size() - 8; j--)            // (among the last few)
                if (!std::memcmp(a, says.data() + (int64_t)first[j] * len, len) && !std::memcmp(&t.has[2 * R1 * b], &t.has[(int64_t)2 * R1 * first[j]], 2 * R1)) { k = j; break; }
            if (k == (int)first.size()) first.push_back(b);
            kin[b] = k;
        }
        kins = first.size(); kin_from.assign(kins + 1, 0); kin_list.resize(B);
        for (int k : kin) kin_from[k + 1]++;
        for (int k = 0; k < kins; k++) kin_from[k + 1] += kin_from[k];
        { std::vector<int> to(kin_from.begin(), kin_from.end() - 1); for (int64_t b = 0; b < B; b++) kin_list[to[kin[b]]++] = (int)b; }
        words = (R1 + 31) / 32; nothing.assign(2 * B * words, 0);
        // (scratch: what is to be made inside and beside every region [kins][regions], and with nothing observed; what a kin wants of these, or some do)
        std::vector<char>& w = t.wanted; w.assign((2 * kins + 6) * R1, 0); char* const makes_in = w.data(); char* const makes_out = makes_in + kins * R1; char* const blank_in = makes_out + kins * R1; char* const blank_out = blank_in + R1;
        char* const wants_in = blank_out + R1; char* const wants_out = wants_in + R1; char* const wants_blank_in = wants_out + R1; char* const wants_blank_out = wants_blank_in + R1;
        std::vector<int>& i = t.counted; i.assign(4 * R1 + 3 * (n + 1), 0); int* const when = i.data(); int* const when_out = when + R1; int* const when_blank_in = when_out + R1; int* const when_blank_out = when_blank_in + R1;
        int* const seen = when_blank_out + R1; int* const changed = seen + n + 1; int* const drawn_to = changed + n + 1;
        const int* const u0 = net.up0.data(); const int* const d0 = net.down0.data(); const std::array<int, 2>* const by = net.beside.data(); const RegionT* const told = net.told.data();
        // what region r's outside takes, its parents' and what is beside it in them; what its inside does, its children's
        auto take_out = [&](int r, char* out, char* in) { for (int k = d0[r]; k < d0[r + 1]; k++) { out[by[k][0]] = 1; if (by[k][1] >= 0) in[by[k][1]] = 1; } };
        auto take_in = [&](int r, char* in) { for (int k = u0[r]; k < u0[r + 1]; k++) { in[by[k][0]] = 1; if (by[k][1] >= 0) in[by[k][1]] = 1; } };
        for (int k = 0; k < kins; k++) {
            const int64_t b = first[k]; const char* const a = says.data() + b * len; char* const has_in = &t.has[2 * R1 * b]; char* const has_out = has_in + R1; bool grew = false;
            for (int l = 0; l < n; l++) { seen[l + 1] = seen[l] + (a[l] & 1); changed[l + 1] = changed[l] + (a[l] >> 1 & 1); drawn_to[l + 1] = drawn_to[l] + (a[l] >> 3 & 1); }
            for (int l = 0; l <= n; l++) grew |= a[n + l];
            // what the evidence that changed takes away, and columns that were not there
            if (changed[n]) for (int r = 0; r < R1; r++) { const int within1 = changed[told[r].j] - changed[told[r].i]; if (within1) has_in[r] = 0; if (changed[n] - within1) has_out[r] = 0; }
            if (grew) for (int r = 0; r < R1; r++) if (a[n + told[r].i] | a[n + told[r].j]) { if (has_in[r] && !holds_for(r, 0, b)) has_in[r] = 0; if (has_out[r] && !holds_for(r, 1, b)) has_out[r] = 0; }
            std::memset(wants_in, 0, 2 * R1);
            for (int l = 0; l < n; l++) if (a[l] & 4) wants_out[net.leaf[l]] = 1;
            if (!R) wants_in[net.root] = 1;
            if (drawn) for (int r = 0; r < R1; r++) if (drawn_to[told[r].j] > drawn_to[told[r].i]) { wants_in[r] = 1; take_in(r, wants_in); }
            char* const make_in = makes_in + k * R1; char* const make_out = makes_out + k * R1; unsigned* const none_in = nothing.data() + 2 * b * words; unsigned* const none_out = none_in + words;
            for (int r = 0; r < R1; r++) {                               // (from the leaves up)
                const RegionT& g = told[r]; const int within1 = seen[g.j] - seen[g.i]; const bool none = within1 == seen[n] && !own_out[r];
                if (!within1 && !own_in[r]) none_in[r >> 5] |= 1u << (r & 31);
                if (none) none_out[r >> 5] |= 1u << (r & 31);
                if (!wants_out[r]) continue;
                if (none) { wants_blank_out[r] = 1; continue; }
                if (has_out[r]) continue;
                make_out[r] = 1; take_out(r, wants_out, wants_in);
            }
            for (int r = R1 - 1; r >= 0; r--) if (wants_in[r]) {
                if (none_in[r >> 5] >> (r & 31) & 1) { wants_blank_in[r] = 1; continue; }
                if (has_in[r]) continue;
                make_in[r] = 1; take_in(r, wants_in);
            }
            for (int j = kin_from[k] + 1; j < kin_from[k + 1]; j++) { std::memcpy(&t.has[(int64_t)2 * R1 * kin_list[j]], has_in, 2 * R1); std::memcpy(nothing.data() + (int64_t)2 * words * kin_list[j], none_in, 8 * words); }
        }
        const char *const has_in = t.has_blank.data(), *const has_out = has_in + R1;
        for (int r = 0; r < R1; r++) if (wants_blank_out[r] && !has_out[r]) { blank_out[r] = 1; take_out(r, wants_blank_out, wants_blank_in); }
        for (int r = R1 - 1; r >= 0; r--) if (wants_blank_in[r] && !has_in[r]) { blank_in[r] = 1; take_in(r, wants_blank_in); }
        // when: after which level it is there (0: it is)
        std::vector<Made>& all = t.found; all.clear(); int levels = 0;
        auto add = [&](int r, int down, int kin1, int level) { all.push_back({r, down, level, kin1}); levels = std::max(levels, level); return level; };
        auto in_after = [&](int r, const int* in) { int m = 0; for (int k = u0[r]; k < u0[r + 1]; k++) { m = std::max(m, in[by[k][0]]); if (by[k][1] >= 0) m = std::max(m, in[by[k][1]]); } return m + 1; };
        auto out_after = [&](int r, const int* out, const int* in) { int m = 0; for (int k = d0[r]; k < d0[r + 1]; k++) { m = std::max(m, out[by[k][0]]); if (by[k][1] >= 0) m = std::max(m, in[by[k][1]]); } return m + 1; };
        for (int r = 0; r < R1; r++) if (blank_in[r]) when_blank_in[r] = add(r, 0, kins, in_after(r, when_blank_in));
        for (int r = R1 - 1; r >= 0; r--) if (blank_out[r]) when_blank_out[r] = add(r, 1, kins, out_after(r, when_blank_out, when_blank_in));
        for (int k = 0; k < kins; k++) {
            const char* const make_in = makes_in + k * R1; const char* const make_out = makes_out + k * R1; const unsigned* const none_in = nothing.data() + (int64_t)2 * first[k] * words; const unsigned* const none_out = none_in + words;
            for (int r = 0; r < R1; r++) when[r] = none_in[r >> 5] >> (r & 31) & 1 ? when_blank_in[r] : make_in[r] ? add(r, 0, k, in_after(r, when)) : 0;
            for (int r = R1 - 1; r >= 0; r--) when_out[r] = none_out[r >> 5] >> (r & 31) & 1 ? when_blank_out[r] : make_out[r] ? add(r, 1, k, out_after(r, when_out, when)) : 0;
        }
        from.assign(levels + 1, 0);
        for (const Made& m : all) from[m.level]++;
        for (int l = 0; l < levels; l++) from[l + 1] += from[l];
        made.resize(all.size());
        std::vector<int>& place = t.counted; place.assign(from.begin(), from.end());
        for (const Made& m : all) made[place[m.level - 1]++] = m;
    }

    // ---- how it is cut: into steps by level, some rows of a region's, some outputs of a sum's
    Cut cut; std::vector<WorkT>& works = t.works; std::vector<int2>& step = t.step; std::vector<int> work_from;               // (a level's work from `work_from` on)
    int steps = 0, count_of = 0, ending = 0, levels_of = 0, sources_most = 1, slots = 1, most_members = 1; double work = 0;                        // (levels_of: the levels that regions are made in)
    // GATED: the most gates of a step, its inputs' times its outputs': of a sum of a few outputs, which a step makes all; of the others by log2 of the outputs that one is for, those of the inputs. weigh: whether
    // there is room for them; fine: whether some are for fewer than four outputs
    int gates_few = 0; std::array<int, 16> gates_in{}; bool weigh = true, fine = false;
    int factors(int outs) const { int k = gates_few; for (int l = 0; l < (int)gates_in.size(); l++) k = std::max(k, gates_in[l] * ((outs - 1 >> l) + 1)); return weigh ? k : 0; }
    void add_gates(int ins, int out, int lo) { fine |= lo < 2; if (out <= 16) gates_few = std::max(gates_few, ins * ((out - 1 >> lo) + 1)); else gates_in[lo] = std::max(gates_in[lo], ins); }
    bool divide() {
        for (;; weigh = false) {
            if (cut.divide([&](int smem) { return room(false, 0, smem); }, [&](int rows, int outs, bool kept) { return whole_kb(bytes_of(rows, outs, kept)); }, (int64_t)heads.size() * blocks)) return true;
            if (!factors(1)) return false;                               // (else without a CTA's own copy of the gates)
        }
    }
    // (members: whose rows they are, `offset` a work's before a sample's)
    template <class M> void write_steps(const std::vector<M>& members) {
        step.clear();
        for (size_t l = 0, k = 0; l + 1 < work_from.size(); l++) {
            const int first = steps;
            for (; k < (size_t)work_from[l + 1]; k++) {
                WorkT& v = works[k]; v.level = count_of; v.before = ending; v.first = steps;
                if (v.region < 0) { const int many = pieces_of(v); step.insert(step.end(), many, {(int)k, 0}); steps += many; continue; }
                const RegionT& r = net.told[v.region >> 1]; const int tiles = (v.rows + cut.tile - 1) / cut.tile, many = cut.steps_of(v.rows, r.kind == SUM ? fours(v.region & 1 ? r.C : r.N) : 1);
                int m = k ? works[k - 1].end : 0;
                for (int i = 0; i < tiles; i++) {                        // (the member that the first of so many rows is of, and the last one's)
                    while (m + 1 < v.end && members[m + 1].offset <= i * cut.tile) m++;
                    int last = m;
                    while (last + 1 < v.end && members[last + 1].offset < (i + 1) * cut.tile) last++;
                    step.push_back({(int)k, m}); slots = std::max(slots, last - m + 1); m = last;
                }
                for (int i = tiles; i < many; i++) step.push_back(step[step.size() - tiles]);                              // (.. and again for other outputs)
                steps += many;
            }
            if (steps > first) { ending = steps - first; count_of++; if (works[k - 1].region >= 0) levels_of = count_of; }            // (a level of no rows is none: what follows waits for the one before)
        }
    }
    void begin_values() { if (!t.d_regions.defined()) t.begin(); t.rooms.grow(t.values, used, 0, s.f32()); }
    void keep_net() {
        for (const Made& m : made) {
            if (m.kin == kins) { t.has_blank[m.down * R0 + m.region] = 1; continue; }
            for (int j = kin_from[m.kin]; j < kin_from[m.kin + 1]; j++) t.has[room_of(m.region, m.down, kin_list[j])] = 1;
        }
        s.held = std::move(x); s.B = B; t.levels = levels_of; t.steps = steps; t.work = work;
    }
};

#if !PJ_WIDE
// ---- under an automaton of few columns

struct Regions : NetSession {
    std::shared_ptr<const Circuit> k; torch::Tensor blocks;              // (`RegionArgs::blocks`)
    std::vector<uint64_t> made_for; std::vector<Mask> was; std::vector<MemberT> members;                                    // the columns at both boundaries a sample's values are for [..][2][D]; what `Question::live` was; (scratch)
    void begin_with(std::shared_ptr<const Circuit> k1, std::shared_ptr<const Chain> c1, std::shared_ptr<const Columns> a1) { net = k = k1; c = c1; a = a1; }
    void forget() { forget_net(); blocks = torch::Tensor(); }
    std::optional<Answer> answer(const torch::Tensor& data, const torch::Tensor& missing, const torch::Tensor& asked, const std::vector<torch::Tensor>& tokens, torch::Tensor cand, bool whole);
    std::optional<torch::Tensor> draw(const torch::Tensor& data, const torch::Tensor& missing, const torch::Tensor& wanted, int64_t each, uint64_t key, int64_t mask);              // (as a chain's, `Sweep::draw`)
};

struct RegionsQuestion : NetQuestion {
    Regions& t; const Circuit& c; std::vector<MemberT>& members = t.members;
    RegionsQuestion(Regions& t) : NetQuestion(t), t(t), c(*t.k) {}

    using Kernel = void (*)(RegionArgs, SweepArgs);
    const void* kernel() const override {
        Kernel k = pf_regions_kernel<false>;
#if PJ_GATED
        if (fine || !weigh) k = pf_regions_kernel<true>;
#endif
        return reinterpret_cast<const void*>(k);
    }
    bool all_columns() const override { return true; }
    // ---- which columns
    const Mask& columns(int t1, int64_t b) const { return b == B ? f.every[t1] : live[boundary(t1, b)]; }      // (every one, for the sample with nothing observed)
    uint64_t* made_for(int r, int beside, int64_t b) const { return t.made_for.data() + room_of(r, beside, b) * 2 * c.D; }
    void renew() override { t.made_for.resize(4 * (int64_t)R0 * B * c.D); }
    void settle() override { for (int64_t b = 0; b < B; b++) if (!count(at(0, b)) || !count(at(n, b))) for (int l = 0; l <= n; l++) { at(l, b) = Mask{}; if (l == 0 || l == n) put(at(l, b), 0); } }
    void others(char* says, int len) const override { for (int64_t b = 0; b < B; b++) for (int l = 0; l <= n; l++) says[b * len + l] = !within(live[boundary(l, b)], t.was[boundary(l, b)]); }
    bool holds_for(int r, int beside, int64_t b) const override {
        const RegionT& g = c.told[r]; const uint64_t* const q = made_for(r, beside, b);
        for (int z = 0; z < c.D; z++) if (live[boundary(g.i, b)][z] & ~q[z] || live[boundary(g.j, b)][z] & ~q[c.D + z]) return false;
        return true;
    }
    void beside(std::array<int, HEAD>& d, int64_t b, int l) override {
        const int r = c.leaf[l];
        tell(&d[4], t.blocks.data_ptr<int64_t>() + place_of_room(r, 1, nothing[(2 * b + 1) * words + (r >> 5)] >> (r & 31) & 1 ? B : b) * c.stride()); tell(&d[6], rd<int64_t>(c.d_bits) + c.told[r].next);
    }
    int beside_bytes(int) const override { return most_columns * (8 * c.D + 4) + 8 * c.D + 8; }
    int totals() const override { return R ? heads.size() : B; }

    // ---- how many rows; false: it is too much
    bool measure() {
        std::vector<int> widest(n + 1, 1);                               // (the most columns that a sample can be at)
        for (int l = 0; l <= n; l++) for (int64_t b = 0; b < B; b++) widest[l] = std::max(widest[l], count(at(l, b)));
        cut.begin(std::max(net.most_nodes, net.most_children)); works.clear(); members.clear(); work_from.assign(1, 0);
        for (size_t l = 0; l + 1 < from.size(); l++) {
            for (int i = from[l]; i < from[l + 1]; i++) {
                const Made& m = made[i]; const RegionT& r = net.told[m.region]; const bool blank = m.kin == kins; const int of = m.down ? r.downs : r.ups, source = m.down ? r.down0 : r.up0, width = c.width_of(m.region, m.down), begin = members.size();
                int rows = 0;
                for (int j = blank ? 0 : kin_from[m.kin]; j < (blank ? 1 : kin_from[m.kin + 1]); j++) {
                    const int64_t b = blank ? B : kin_list[j]; const int q = blank ? c.pairs[m.region] : joined(c.bits.data() + r.next, at(r.i, b), at(r.j, b), c.D);
                    if (q >= (1 << 16) - 1) return false;
                    if (!q) continue;                                    // (none: an impossible string's)
                    const int64_t y = r.kind == LEAF && !m.down && !blank ? x[b * n + r.var] : -1;
                    members.push_back({m.region << 1 | m.down, (int)b, rows, q, t.rooms.take(place_of_room(m.region, m.down, b), Rooms::units(q, width) + pair_units(q)), (int)y, y >= 0 ? f.sign[h.kind[y]] : 0, 0});
                    rows += q;
                }
                if (!rows) continue;
                int edges = 0;
                for (int k = source; k < source + of; k++) edges += c.sources[k].mid < 0 ? 1 : std::min(c.most[k], blank ? c.width[c.sources[k].mid] : widest[c.sources[k].mid]);
                if (r.kind == SUM) { const int in = fours(m.down ? r.N : r.C), out = fours(m.down ? r.C : r.N); cut.add_sum(in, out, rows); work += (double)rows * in * out; } else cut.add(rows, 1);
                if (const GateT& g = t.gated[m.region]; g.on) { if (m.down) add_gates((fours(r.N) - 1 >> g.lgn) + 1, r.C, g.lgc); else add_gates(g.grid, fours(r.N), g.lgn); }
                sources_most = std::max(sources_most, of); cut.edges = std::max(cut.edges, edges); most_members = std::max(most_members, (int)members.size() - begin);                // (edges: at most)
                works.push_back({m.region << 1 | m.down, rows, (int)members.size(), source, of, 0, 0, 0});
            }
            cut.level(); work_from.push_back(works.size());
        }
        return true;
    }
    int bytes_of(int rows, int outs, bool kept) const override {
        return std::max(works.empty() ? 0 : RegionStep::own(rows, cut.inputs, outs, sources_most, std::min(rows, most_members), cut.edges, c.D, words, kept, factors(outs)), R ? answers(wide, share) : 0);
    }
    bool small_enough() {
        double size = 4. * UNIT * t.rooms.taken + 16. * R0 * (B + 1) * c.stride();
        for (const auto& [g, ts] : targets) size += 8. * ts.size() * f.signs * h.levels[ts[0].t].N;
        return size <= s.room && work <= s.large;
    }
    void allocate() {
        begin_values();
        t.told_of(t.blocks, c.stride(), B);
    }

    int64_t a_work = 0, a_step = 0, a_done = 0, a_nothing = 0, a_live = 0;
    int64_t walks_told(int64_t&) override {                              // (the members first, and room for as many as a step reads past the last; `done`: every level's, and how many CTAs have said where theirs lie)
        a_work = ((int64_t)members.size() + slots) * sizeof(MemberT) / 4; a_step = a_work + (int64_t)works.size() * sizeof(WorkT) / 4; a_done = a_step + 2 * (int64_t)step.size(); a_nothing = a_done + count_of + 1;
        a_live = (a_nothing + (int64_t)nothing.size() + 1) & ~1ll;
        return (a_live + 2 * (B + 1) * (n + 1) * c.D + 3) & ~3ll;
    }
    void walks_write(int* w) override {
        std::memcpy(w, members.data(), sizeof(MemberT) * members.size()); std::memcpy(w + a_work, works.data(), sizeof(WorkT) * works.size()); std::memcpy(w + a_step, step.data(), sizeof(int2) * step.size());
        std::fill_n(w + a_done, count_of + 1, 0); std::memcpy(w + a_nothing, nothing.data(), 4 * nothing.size());
        uint64_t* const bits = reinterpret_cast<uint64_t*>(w + a_live);
        for (int64_t b = 0; b <= B; b++) for (int l = 0; l <= n; l++) std::copy_n(columns(l, b).begin(), c.D, bits + (b * (n + 1) + l) * c.D);
    }
    void walks_launch(SweepArgs S) override {
        const int* const w = S.told;
        s.launched.push_back({0, cut.tile, cut.kept, count_of, (int)cut.G, blocks});
        S.G = cut.G; S.values = t.values.data_ptr<float>(); S.D = c.D;
        RegionArgs A{{t.values.data_ptr<float>(), const_cast<int*>(w) + a_done, steps, count_of, ending, cut.tile, cut.inputs, cut.outputs, cut.edges, cut.kept, (int)cut.G},
                     reinterpret_cast<const RegionT*>(t.d_regions.const_data_ptr()), reinterpret_cast<const Source*>(c.d_sources.const_data_ptr()), reinterpret_cast<const Word*>(c.d_bits.const_data_ptr()),
                     reinterpret_cast<const WorkT*>(w + a_work), reinterpret_cast<const MemberT*>(w), reinterpret_cast<const int2*>(w + a_step), reinterpret_cast<const Word*>(w + a_live), reinterpret_cast<const unsigned*>(w + a_nothing), reinterpret_cast<Word*>(t.blocks.data_ptr<int64_t>()),
                     rd<int>(c.d_set_first), rd<int>(c.d_sets), rd<short>(f.d_jump), (int)members.size(), R0, (int)B, n, W, c.D, c.stride(), words, f.signs, sources_most, slots, R || drawn ? -1 : net.root,
                     reinterpret_cast<const GateT*>(rd<int64_t>(t.d_gates)), rd<float>(t.weights), apart ? (long long)t.weights.size(1) : 0, factors(cut.outputs)};
        void* args[] = {&A, &S};
        const cudaError_t e = cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel()), dim3(cut.G), dim3(NT), args, cut.smem, at::cuda::getCurrentCUDAStream());
        TORCH_CHECK(e == cudaSuccess, "a circuit's launch: ", cudaGetErrorString(e));
    }
    void keep_regions() {
        for (const Made& m : made) if (m.kin < kins) for (int j = kin_from[m.kin]; j < kin_from[m.kin + 1]; j++) {
            const RegionT& g = net.told[m.region]; const int64_t b = kin_list[j]; uint64_t* const q = made_for(m.region, m.down, b);
            std::copy_n(at(g.i, b).begin(), c.D, q); std::copy_n(at(g.j, b).begin(), c.D, q + c.D);
        }
        t.was = std::move(live); keep_net();
    }
};

std::optional<Sweep::Answer> Regions::answer(const torch::Tensor& data, const torch::Tensor& missing, const torch::Tensor& asked, const std::vector<torch::Tensor>& tokens, torch::Tensor cand, bool whole) {
    RegionsQuestion q(*this);
    if (!q.read(data, missing, asked)) return std::nullopt;
    q.reach(); q.plan();
    c10::cuda::CUDAGuard guard(theta.device());
    if (!q.measure() || !q.small_enough()) return std::nullopt;
    q.allocate();
    if (q.R) q.ask();
    if (!q.divide()) return std::nullopt;
    have(q);
    q.write_steps(q.members);
    q.launches(std::move(cand), whole, tokens);
    if (once) B = 0; else q.keep_regions();
    return q.score();
}
#endif

}  // namespace

// Any question about ANY circuit in one launch (prefix.cu, which this is a part of, in a module of its own: CIRCUITS), what `sweep.cuh` is for a chain. The circuit is a set of REGIONS, the groups of
// nodes that have values: an input's (a LEAF), a sum's, or what is left of a product of more than two children when two are taken together (a FOLD); each over the variables between two boundaries.
// Of every one, for every pair of the automaton's columns at the two:
//
//   in[r][a][c][n]    what its node n makes of the strings between that lead the automaton from column a to column c
//   out[r][a][c][n]   what stands beside those: the strings before and after, from the first column to an accepted one. Of a sum's region, what they are worth to its children, one after another
//
// Both follow in the STEPS of `steps.cuh`, a region's and a sample's each: MEET, for the pairs of columns (rows) and the inputs of a sum, the terms over the columns between two operands; and a SUM over the
// inputs. Up, a region's inputs are the products of its children; down, its nodes, beside the other operands of the products it is in. Of a leaf the masses of the class sets, or its token, stand
// for the first; of a leaf and a fold the second is not needed.
//
//   MATRICES  once a session: every sum's parameters by [what is summed][what for], both ways, in one launch
//   REGIONS   one cooperative launch for the rest, level by level, what follows from the levels before. Then the vectors of the targets and p(evidence, constraint), as after a sweep, from their leaves' `out`
//
// The circuit's own tables stay on the device: a question tells the columns its samples can be at, and what is to be made, by level, and where to: the CTAs note this for the questions to come. Those of regions with nothing
// observed, inside or beside them, are every sample's, and kept: for all pairs of columns. A sample's own are for the pairs it can be at alone: a row each, in order.
#pragma once
#include "steps.cuh"

namespace {

enum Kind { LEAF, SUM, FOLD };
struct RegionT {                         // a region as the kernel reads it
    int i, j, N, C, kind, up0, ups, down0, downs, var, even, pad;        // its boundaries, its nodes, a sum's children; its terms, the products it is in; a leaf's variable; the inputs of a term where all have as many (else 0)
    const float* up; const float* down;  // a sum's parameters: [children][nodes], [nodes][children], the nodes to a multiple of four
    const float* sets; const float* probs; long long step;               // a leaf's: the masses of the class sets, log2; its distributions, the next node's `step` on
    long long pad1;
};
struct Source {                          // two operands and what they are met for
    int ra, rb, mid, k0, K;              // the operands' regions (rb < 0: there is only one); the boundary between (-1: none); the first input it gives, how many
    int wa, wb, first;                   // the floats of a row of theirs; the first of a's inputs among its row's
    int of, pad[3];                      // which columns a row of theirs is of, four bits each, a's two, then b's: 0 the region's own at its first boundary, 1 at its second, 2 the one between
};
// Where some values lie, floats, and of which columns, bits: a row a pair of these, in order, one at the region's first boundary by one at its second
struct BlockT { long long at; unsigned long long first, second; };
static_assert(sizeof(RegionT) == 96 && sizeof(Source) == 48 && sizeof(BlockT) == 24);

// What is made of a region, down or up, for a sample (`B`: the one with nothing observed), as it is told: how many rows, the pairs of its columns, those before it by those after; a leaf's token (-1:
// missing) and its sign; its level, how many steps the level before has: these are done first; its first step -- each is some rows, and, of a sum, some outputs; where the values go, units
struct WorkT { int region, b, rows, token, sign, before, first, at; };   // (region << 1 | down; sign | level << 16)
static_assert(sizeof(WorkT) == 32);

// told: the work [all], level by level, whose each step is [count]; `live` [B + 1][n + 1] bits: the columns a sample can be at; `columns` [B + 1][n + 1][W + 1], bytes: how many, these; `nothing`
// [B][2][words] bits: the regions with nothing observed, then those with nothing beside them. `blocks` [B + 1][2: inside, beside][regions]: where a sample's own values lie, from question to question. sources_most: the most of a step
struct RegionArgs : StepArgs {
    const RegionT* regions; const Source* sources; const WorkT* works; const int* work; const unsigned long long* live; const unsigned char* columns; const unsigned* nothing; BlockT* blocks;
    const short* set_of; const short* jump;                              // [n][W][W] the set of classes between two columns (-1: none); as SweepArgs'
    int all, R, B, n, W, words, signs, sources_most, root;
    // where the values lie that a sample reads
    __device__ __forceinline__ const BlockT* block(int r, int beside, int b, const unsigned* none) const { return blocks + (2l * (b == B || none[beside * words + (r >> 5)] >> (r & 31) & 1 ? B : b) + beside) * R + r; }
};

struct RegionStep : Steps<RegionStep> {
    static constexpr bool WEIGHED = false;
    const RegionArgs& A; RegionT* sR; Source* sS; BlockT* sB; int* sF; unsigned char* sC; unsigned* sN; unsigned char* sI;
    // the step's region, its sources and where their two operands lie, the first edge of each [sources + 1], an edge a source's operands and a column between; the sample's `columns` and `nothing`; the source of every four inputs
    WorkT s; bool sum, down; int S, held = -1;

    static int own(int rows, int inputs, int outputs, int sources, int edges, int n, int W, int words, bool kept) {                 // bytes
        return Steps::bytes(rows, inputs, outputs, edges, kept) + sizeof(RegionT) + sources * (sizeof(Source) + 2 * sizeof(BlockT)) + 4 * (sources + 1) + (n + 1) * (W + 1) + 3 + 8 * words + inputs / 4 + 7 * 16;
    }
    __device__ RegionStep(const RegionArgs& A, char* p, int tid) : Steps(A, p, tid), A(A) {
        auto take = [&](int bytes) { char* const at = p; p += (bytes + 15) & ~15; return at; };
        sR = reinterpret_cast<RegionT*>(take(sizeof(RegionT))); sS = reinterpret_cast<Source*>(take(A.sources_most * sizeof(Source))); sB = reinterpret_cast<BlockT*>(take(2 * A.sources_most * sizeof(BlockT)));
        sF = reinterpret_cast<int*>(take(4 * (A.sources_most + 1))); sC = reinterpret_cast<unsigned char*>(take((A.n + 1) * (A.W + 1) + 3)); sN = reinterpret_cast<unsigned*>(take(8 * A.words)); sI = reinterpret_cast<unsigned char*>(take(A.inputs / 4)); sV = reinterpret_cast<float*>(p);
    }
    __device__ __forceinline__ const unsigned char* columns(int t) const { return sC + t * (A.W + 1); }
    __device__ __forceinline__ int2 edges_of(int, int q) const { if (down || !sum) return make_int2(0, sF[S]); const int one = sI[q]; return make_int2(sF[one], sF[one + 1]); }
    __device__ __forceinline__ float4 inputs(int r, int q, int part, float& m, int& some) const {
        if (S) return gather(r, q, part, m, some);
        m = 0.f; some = 1; return make_float4(0x1p100f, 0.f, 0.f, 0.f);  // (the outside of the root, which is one node)
    }
    __device__ __forceinline__ float4 logs_of(int r, int q) const { return S ? in_logs(r, q) : make_float4(0.f, NEG, NEG, NEG); }

    // Where all that this question makes will lie, before any step asks: the CTAs note some of it each, and wait for the others
    __device__ __forceinline__ void place(int me) const {
        for (long k = me + (long)tid * A.G; k < A.all; k += (long)A.G * NT) {
            const int4* const h = reinterpret_cast<const int4*>(A.works + k); const int4 a = __ldg(h), b = __ldg(h + 1); const int r = a.x >> 1;
            const int2 ends = __ldg(reinterpret_cast<const int2*>(A.regions + r)); const unsigned long long* const of = A.live + (long)a.y * (A.n + 1);
            A.blocks[(2l * a.y + (a.x & 1)) * A.R + r] = BlockT{(long long)b.w * UNIT, __ldg(of + ends.x), __ldg(of + ends.y)};
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) { int* const all = A.done + A.levels; atomicAdd(all, 1); while (*const_cast<const volatile int*>(all) < A.G); }
        __threadfence();
        __syncthreads();
    }

    // What step k says, and all that it takes before the values: while the steps before are being made
    __device__ __forceinline__ void fetch(int k) {
        { const int4* const h = reinterpret_cast<const int4*>(A.works + __ldg(A.work + k)); const int4 a = __ldg(h), b = __ldg(h + 1); s = WorkT{a.x >> 1, a.y, a.z, a.w, b.x & 0xffff, b.y, b.z, b.w}; down = a.x & 1; level = (unsigned)b.x >> 16; }
        const int piece = k - s.first, tiles = (s.rows + A.rows - 1) >> lt, column = piece < tiles ? 0 : piece / tiles, row0 = (piece - column * tiles) << lt;
        rows = min(A.rows, s.rows - row0);
        const int* const from = reinterpret_cast<const int*>(A.regions + s.region);
        if (tid < (int)sizeof(RegionT) / 4) reinterpret_cast<int*>(sR)[tid] = __ldg(from + tid);
        if (held != s.b) {                                               // (the sample's: often the last step's)
            const int size = (A.n + 1) * (A.W + 1);
            const unsigned char* const of = A.columns + (long)s.b * size;
            for (int i = tid; i < size; i += NT) sC[i] = __ldg(of + i);
            for (int i = tid; i < 2 * A.words; i += NT) sN[i] = s.b < A.B ? __ldg(A.nothing + 2l * s.b * A.words + i) : 0u;
            held = s.b;
        }
        from_a = from_z = reinterpret_cast<const float4*>(A.values); to = A.values + (long)s.at * UNIT;
        __syncthreads();
        const int first = down ? sR->down0 : sR->up0, words = sizeof(Source) / 4;
        S = down ? sR->downs : sR->ups; sum = sR->kind == SUM;
        const int* const of = reinterpret_cast<const int*>(A.sources + first);
        for (int i = tid; i < S * words; i += NT) reinterpret_cast<int*>(sS)[i] = __ldg(of + i);
        shape(((down || !sum ? sR->N : sR->C) + 3) & ~3, ((down ? sR->C : sR->N) + 3) & ~3, column * A.outputs, down ? sR->down : sR->up);
        if (tid < A.rows) {
            const unsigned char *x = columns(sR->i), *y = columns(sR->j); const int at = row0 + tid, ny = max((int)y[0], 1);
            if (tid < rows) sQ[tid] = make_int2(x[1 + at / ny] | y[1 + at % ny] << 16, at);
            sM[tid] = ordered(LOW);
        }
        __syncthreads();
        for (int x = tid; x < 6 * S; x += NT) {                          // (a number of a block's each)
            const Source& c = sS[x / 6]; const int o = x % 6, r = o < 3 ? c.ra : c.rb;
            reinterpret_cast<long long*>(sB)[x] = r < 0 ? 0 : reinterpret_cast<const long long*>(A.block(r, o < 3 && down, s.b, sN))[o % 3];
        }
        if (sum) copy_parameters();
        __syncthreads();
        int most = 0;                                                    // (the most terms of an input)
        for (int i = 0, e = 0; i <= S; i++) {                            // (every lane the same sums)
            if (tid == i % NT) sF[i] = e;
            if (i == S) break;
            const Source& c = sS[i]; const BlockT &u = sB[2 * i], &v = sB[2 * i + 1]; const int count = c.mid < 0 ? 1 : columns(c.mid)[0], nu = __popcll(u.second), nv = __popcll(v.second);
            const long long a = u.at + (down ? c.first : -c.k0), z = v.at - (down ? 0 : c.k0);
            auto place = [](unsigned long long of, int q) { return __popcll(of & ((1ull << q) - 1)); };
            for (int j = tid; j < count << lt; j += NT) {
                const int r = j & (A.rows - 1), x = j >> lt, m = c.mid < 0 ? 0 : columns(c.mid)[1 + x];
                if (r >= rows) continue;
                const int p = sQ[r].x & 0xffff, q = sQ[r].x >> 16;
                auto column1 = [&](int which) { return which == 0 ? p : which == 1 ? q : m; };
                const int at = place(u.first, column1(c.of & 15)) * nu + place(u.second, column1(c.of >> 4 & 15)), at1 = place(v.first, column1(c.of >> 8 & 15)) * nv + place(v.second, column1(c.of >> 12));
                sE[r * A.edges + e + x] = make_int2((int)((a + (long)at * c.wa) >> 2), c.rb < 0 ? NONE : (int)((z + (long)at1 * c.wb) >> 2));
            }
            e += count; most = down || !sum ? e : max(most, count);
            if (!down && sum) for (int q = (c.k0 >> 2) + ((tid - (c.k0 >> 2)) & (NT - 1)); q < (c.k0 + c.K) >> 2; q += NT) sI[q] = i;
        }
        share(most);
        __syncthreads();
    }

    // the value of a leaf's four nodes from k on for a row, before the evidence beside it
    __device__ __forceinline__ float4 leaf(int x, int y, int k) const {
        if (s.token >= 0) {
            if (__ldg(A.jump + ((long)sR->var * A.signs + s.sign) * A.W + x) != y) return all4(NEG);
            const float* const p = sR->probs + s.token + k * sR->step;
            return logp4(across4(p, (int)sR->step));
        }
        const int set = __ldg(A.set_of + ((long)sR->var * A.W + x) * A.W + y);
        return set < 0 ? all4(NEG) : ask4(sR->sets + (long)set * n_inputs + k);
    }
    // a leaf's values, and a fold's: their terms alone
    __device__ __forceinline__ void terms() const {
        const int lp = lg2(P), part = tid & (P - 1), u = tid >> lp, r = u & (A.rows - 1), more = NT >> lp >> lt;
        if (r < rows) for (int q = u >> lt; q < quads; q += more) {
            float4 y;
            if (!S) y = leaf(sQ[r].x & 0xffff, sQ[r].x >> 16, 4 * q);
            else {
                float m; int some; const float4 x = gather(r, q, part, m, some); const float up = m - UP1;
                if (__builtin_expect(!part && less_of(x, some) != 0, 0)) y = in_logs(r, q);
                else y = make_float4(some & 1 ? lg(x.x) + up : NEG, some & 2 ? lg(x.y) + up : NEG, some & 4 ? lg(x.z) + up : NEG, some & 8 ? lg(x.w) + up : NEG);
            }
            if (!part) store4(to + (long)sQ[r].y * n_inputs + 4 * q, y);
        }
    }
};

// CTA: steps in turn, then of the targets. While the CTAs of one level make it, those of the next already fetch what theirs say
__global__ void __launch_bounds__(NT, 2) pf_regions_kernel(const RegionArgs A, const SweepArgs Q) {
    extern __shared__ __align__(16) float raw[];
    auto grid = cooperative_groups::this_grid();
    const int tid = threadIdx.x, me = blockIdx.x;
    if (Q.across > 1) for (long e = (long)me * NT + tid; e < Q.entries; e += (long)A.G * NT) Q.peak[e] = ordered(LOW);
    RegionStep s(A, reinterpret_cast<char*>(raw), tid);
    s.place(me);
    for (int k = me; k < A.count; k += A.G) {
        s.fetch(k); s.wait(s.level, s.s.before);
        if (s.sum) s.run(); else s.terms();
        s.tell_done();
    }
    if (Q.across > 1) grid.sync();                                       // (the largest numbers are cleared first)
    __syncthreads();
    s.wait(A.levels, A.last);
    if (A.root >= 0 && !tid) for (int b = me; b < A.B; b += A.G) {       // (p(evidence, constraint): what the root makes of all)
        const float x = *const_cast<const volatile float*>(A.values + A.block(A.root, 0, b, A.nothing + 2l * b * A.words)->at);
        Q.total[b] = x; if (Q.ln) Q.ln[b] = x * LN2;
    }
    if (!Q.targets) return;
    for (int c = me; c < Q.targets * Q.blocks; c += A.G) {
        Answer_<true> a(Q, raw, c / Q.blocks, c % Q.blocks, tid);
        __syncthreads();
        a.make();
        __syncthreads();
    }
    if (Q.blocks == 1) return;
    grid.sync();
    for (int c = me; c < Q.targets * Q.blocks; c += A.G) close(Q, c / Q.blocks, c % Q.blocks, tid);
}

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

// -------------------------------------------------------------------------------------------------

int fours(int n) { return (n + 3) & ~3; }

// A circuit's regions, children before their parents (`..queries.regions`), and what the kernel reads of them that no question changes
struct Circuit {
    struct Region { int i, j, N, C, kind; torch::Tensor first; int block, ch_block, layer; int64_t at, step; };         // (a sum's: where its blocks' parameters begin [node blocks][its children's], as Level's; a leaf's: its distributions, as Level's)
    struct Term { int of, left, right, k0, K; };                         // of what (a sum, or a fold) it is one, its operands (right: -1, none), the first of the children it gives and how many
    std::vector<Region> regions; std::vector<Term> terms; std::vector<int> width; int W, n, root;
    std::vector<int> up0, down0, leaf;                                   // the first of a region's terms among the sources; of the products it is in; a variable's leaf
    std::vector<std::array<int, 2>> beside;                              // by source: the regions it reads -- up: inside both; down: outside the first, inside the second
    std::vector<Source> sources; std::vector<RegionT> told; int most_nodes = 4, most_children = 4;
    int width_of(int r, int beside) const { return fours(beside && told[r].kind == SUM ? told[r].C : told[r].N); }                 // (the floats of a row of its values)
    torch::Tensor d_sources, d_sets;

    Circuit(std::vector<Region> regions1, std::vector<Term> terms1, std::vector<int> width1, int W, const Columns& a, torch::Device dev) : regions(std::move(regions1)), terms(std::move(terms1)), width(std::move(width1)), W(W), n(a.n), root(regions.size() - 1) {
        const int R = regions.size();
        told.resize(R); leaf.assign(n, -1);
        for (int r = 0; r < R; r++) {
            const Region& g = regions[r]; RegionT& t = told[r];
            t = RegionT{}; t.i = g.i; t.j = g.j; t.N = g.N; t.C = g.C; t.kind = g.kind; t.var = g.i;
            if (g.kind == LEAF) leaf[g.i] = r;
            most_nodes = std::max(most_nodes, fours(g.N)); if (g.kind == SUM) most_children = std::max(most_children, fours(g.C));
        }
        std::vector<std::vector<int>> of(R), in(R);
        for (int k = 0; k < (int)terms.size(); k++) { const Term& t = terms[k]; of[t.of].push_back(k); in[t.left].push_back(k); if (t.right >= 0) in[t.right].push_back(k); }
        auto columns = [](int a0, int a1, int b0, int b1) { return a0 | a1 << 4 | b0 << 8 | b1 << 12; };
        for (int r = 0; r < R; r++) {
            up0.push_back(sources.size()); told[r].up0 = sources.size(); told[r].ups = of[r].size(); told[r].even = of[r].empty() ? 0 : terms[of[r][0]].K;
            for (int k : of[r]) {
                const Term& t = terms[k]; Source c{}; c.k0 = t.k0; c.K = t.K; c.ra = t.left; c.rb = t.right; c.wa = width_of(t.left, 0); c.mid = -1; c.of = columns(0, 1, 0, 0);
                if (t.K != told[r].even || t.k0 % t.K) told[r].even = 0;
                if (t.right >= 0) { c.mid = told[t.left].j; c.wb = width_of(t.right, 0); c.of = columns(0, 2, 2, 1); }
                sources.push_back(c); beside.push_back({t.left, t.right});
            }
        }
        up0.push_back(sources.size());
        for (int r = 0; r < R; r++) {
            down0.push_back(sources.size()); told[r].down0 = sources.size(); told[r].downs = in[r].size();
            for (int k : in[r]) {
                const Term& t = terms[k]; const RegionT& p = told[t.of]; Source c{}; c.K = told[r].N; c.ra = t.of; c.rb = -1; c.wa = width_of(t.of, 1); c.first = p.kind == SUM ? t.k0 : 0; c.mid = -1; c.of = columns(0, 1, 0, 0);
                if (t.right >= 0) {                                      // (the other operand after it, or before)
                    const bool left = t.left == r; c.rb = left ? t.right : t.left; c.wb = width_of(c.rb, 0); c.mid = left ? p.j : p.i; c.of = left ? columns(0, 2, 1, 2) : columns(2, 1, 2, 0);
                }
                sources.push_back(c); beside.push_back({t.of, c.rb});
            }
        }
        down0.push_back(sources.size());
        const torch::Tensor h = torch::from_blob(sources.data(), {(int64_t)(sources.size() * sizeof(Source) / 8)}, torch::kLong);
        torch::Tensor sets = torch::full({(int64_t)n, (int64_t)W, (int64_t)W}, -1, torch::kShort); short* const m = sets.data_ptr<short>();
        for (int t = 0; t < n; t++) for (int q = 0; q < W; q++) for (int64_t e = a.at[(int64_t)t * (W + 1) + q]; e < a.at[(int64_t)t * (W + 1) + q + 1]; e++) m[((int64_t)t * W + q) * W + (a.out[e] >> 16)] = (short)(a.out[e] & 0xffff);
        Parcel p; p.add(d_sources, h); p.add(d_sets, sets.reshape(-1)); p.send(dev);
    }
};

// What a question has made, inside a region or beside it, for a sample, and in which level
struct Made { int region, down; int64_t b; int level; };

// A session's questions about it, and the values under the last one's evidence
struct Regions : Sweep {
    std::shared_ptr<const Circuit> k;
    torch::Tensor values, matrices, d_regions;                           // `RegionArgs::values`; the sums'; the circuit's `RegionT` with where this session's lie
    Rooms rooms; torch::Tensor blocks; std::vector<BlockT> leaves;       // where they lie [samples + 1][inside, beside][regions], the last those with nothing observed: a row a pair of columns; `RegionArgs::blocks`; of these, those beside the leaves [samples + 1][n]
    std::vector<Mask> in_for, out_for; std::vector<char> has_in, has_out, has_blank;          // the columns [regions][samples][2] the values are there for, whether any are; has_blank: with nothing observed [in, out][regions]
    std::vector<char> wanted; std::vector<int> counted; std::vector<Made> found, made; std::vector<WorkT> works;                                 // (scratch)
    int levels = 0, steps = 0; double work = 0;                          // the last question's, for tests
    void forget() { Sweep::forget(); values = matrices = d_regions = blocks = torch::Tensor(); has_blank.clear(); rooms.clear(0); }
    std::optional<Answer> answer(const torch::Tensor& data, const torch::Tensor& missing, const torch::Tensor& asked, const std::vector<torch::Tensor>& tokens, torch::Tensor cand, bool whole);

    // The sums' parameters both ways, and the regions as this session has them
    void begin() {
        const auto stream = at::cuda::getCurrentCUDAStream();
        std::vector<MatrixT> made; std::vector<int2> tiles; std::map<std::tuple<const int*, int, int>, int> number; std::vector<int> of(k->regions.size(), -1); std::vector<int64_t> at; int64_t size = 0;
        for (size_t r = 0; r < k->regions.size(); r++) {
            const Circuit::Region& g = k->regions[r];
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
        std::vector<RegionT> all = k->told;
        for (size_t r = 0; r < all.size(); r++) {
            const Circuit::Region& g = k->regions[r]; RegionT& t = all[r];
            if (g.kind == SUM) { t.up = made[of[r]].out; t.down = made[of[r] + 1].out; }
            if (g.kind == LEAF) { t.sets = masses_of(g.i); t.probs = rd<float>(probs[g.layer]) + g.at; t.step = g.step; }
        }
        const int64_t b0 = sizeof(RegionT) * all.size(), b1 = b0 + sizeof(MatrixT) * made.size(), b2 = b1 + sizeof(int2) * tiles.size();
        std::vector<char> w(b2);
        std::memcpy(w.data(), all.data(), b0); std::memcpy(w.data() + b0, made.data(), b1 - b0); std::memcpy(w.data() + b1, tiles.data(), b2 - b1);
        d_regions = torch::empty({(b2 + 63) / 64 * 8}, theta.options().dtype(torch::kLong)); char* const d = reinterpret_cast<char*>(d_regions.data_ptr<int64_t>());
        TORCH_CHECK(cudaMemcpyAsync(d, w.data(), b2, cudaMemcpyHostToDevice, stream) == cudaSuccess, "a circuit's regions");
        launch(pf_matrices_kernel, 0, dim3(tiles.size()), MatricesArgs{reinterpret_cast<const MatrixT*>(d + b0), reinterpret_cast<const int2*>(d + b1), rd<float>(theta)});
    }
};

struct RegionsQuestion : Question {
    Regions& t; const Circuit& c; const int R0;                          // R0: the regions
    RegionsQuestion(Regions& t) : Question(t), t(t), c(*t.k), R0(t.k->regions.size()) {}

    std::pair<int, int> room(bool, int, int smem) const override { return room_for(reinterpret_cast<const void*>(pf_regions_kernel), smem); }
    bool all_columns() const override { return true; }
    // ---- where a sample's values lie (`B`: those with nothing observed). `Regions` has them anew from here on: what it keeps counts again when this question is answered
    int64_t used = 0;                                                    // the units of what it has kept
    int64_t room_of(int r, int beside, int64_t b) const { return (2 * b + beside) * R0 + r; }
    const BlockT& beside_leaf(int l, int64_t b) const { const int r = c.leaf[l]; return t.leaves[(nothing[(2 * b + 1) * words + (r >> 5)] >> (r & 31) & 1 ? B : b) * n + l]; }
    void beside(std::array<int, HEAD>& d, int64_t b, int l) override {
        const BlockT& at = beside_leaf(l, b);
        tell(&d[4], t.values.data_ptr<float>() + at.at); d[6] = __builtin_popcountll(at.second); d[7] = fours(c.told[c.leaf[l]].N);
    }
    void tell_columns(std::vector<int>& q, int above, int all, int64_t b, int l) const override {
        const BlockT& at = beside_leaf(l, b);
        for (int i = 0; i < all; i++) q[i] |= __builtin_popcountll((i < above ? at.first : at.second) & ((1ull << q[i]) - 1)) << 16;
    }
    int totals() const override { return R ? heads.size() : B; }

    // ---- what is to be made, by level: what follows from the levels before
    std::vector<Made>& made = t.made; std::vector<int> from;             // (a level's from `from` on [levels + 1])
    std::vector<unsigned> nothing; int words = 0;                        // bits [B][2][words]: the regions with nothing observed, those with nothing beside them
    const Mask& columns(int t1, int64_t b) const { return b == B ? f.every[t1] : live[t1 * B + b]; }      // (every one, for the sample with nothing observed)
    bool holds_for(const std::vector<Mask>& m, int r, int64_t b) { const RegionT& g = c.told[r]; const Mask* const q = &m[(r * B + b) * 2]; return within(at(g.i, b), q[0]) && within(at(g.j, b), q[1]); }

    void plan() {
        const int R1 = R0; fits = B == t.B && !t.rooms.worn();
        if (!fits || t.has_blank.empty()) t.has_blank.assign(2 * R1, 0); // (one block for all: another number of samples, all anew)
        if (!fits) { t.rooms.clear(2 * R1 * (B + 1)); t.leaves.assign((B + 1) * n, BlockT{}); }
        used = t.rooms.taken; t.B = 0;
        for (int64_t b = 0; b < B; b++) if (!count(at(0, b)) || !count(at(n, b))) for (int l = 0; l <= n; l++) { at(l, b) = Mask{}; if (l == 0 || l == n) put(at(l, b), 0); }                 // (an impossible string: -inf, by what it is made of)
        words = (R1 + 31) / 32; nothing.assign(2 * B * words, 0);
        // (scratch: what is to be made inside and beside every region [B][regions], and with nothing observed; what a sample wants of these, or some do; whose variables are asked for, by sample)
        std::vector<char>& w = t.wanted; w.assign((2 * B + 6) * R1, 0); char* const makes_in = w.data(); char* const makes_out = makes_in + B * R1; char* const blank_in = makes_out + B * R1; char* const blank_out = blank_in + R1;
        char* const wants_in = blank_out + R1; char* const wants_out = wants_in + R1; char* const wants_blank_in = wants_out + R1; char* const wants_blank_out = wants_blank_in + R1;
        std::vector<int>& i = t.counted; i.assign(4 * R1 + 2 * (n + 1), 0); int* const when = i.data(); int* const when_out = when + R1; int* const when_blank_in = when_out + R1; int* const when_blank_out = when_blank_in + R1;
        int* const seen = when_blank_out + R1; int* const changed = seen + n + 1;
        const int* const u0 = c.up0.data(); const int* const d0 = c.down0.data(); const std::array<int, 2>* const by = c.beside.data(); const RegionT* const told = c.told.data();
        std::vector<std::pair<int64_t, int>> asked; asked.reserve(R);
        for (const auto& [g, ts] : targets) for (const Target& o : ts) asked.push_back({o.b, o.t});
        if (targets.size() > 1) std::sort(asked.begin(), asked.end());
        // what region r's outside takes, its parents' and what is beside it in them; what its inside does, its children's
        auto take_out = [&](int r, char* out, char* in) { for (int k = d0[r]; k < d0[r + 1]; k++) { out[by[k][0]] = 1; if (by[k][1] >= 0) in[by[k][1]] = 1; } };
        auto take_in = [&](int r, char* in) { for (int k = u0[r]; k < u0[r + 1]; k++) { in[by[k][0]] = 1; if (by[k][1] >= 0) in[by[k][1]] = 1; } };
        size_t next = 0;
        for (int64_t b = 0; b < B; b++) {
            const int64_t* const y = x.data() + b * n; const int64_t* const z = fits ? s.held.data() + b * n : nullptr;
            for (int l = 0; l < n; l++) { seen[l + 1] = seen[l] + (y[l] >= 0); changed[l + 1] = changed[l] + (z && y[l] != z[l]); }
            std::memset(wants_in, 0, 2 * R1);
            for (; next < asked.size() && asked[next].first == b; next++) wants_out[c.leaf[asked[next].second]] = 1;
            if (!R) wants_in[c.root] = 1;
            char* const make_in = makes_in + b * R1; char* const make_out = makes_out + b * R1; unsigned* const none_in = nothing.data() + 2 * b * words; unsigned* const none_out = none_in + words;
            for (int r = 0; r < R1; r++) {                               // (from the leaves up)
                const RegionT& g = told[r]; const int within1 = seen[g.j] - seen[g.i];
                if (!within1) none_in[r >> 5] |= 1u << (r & 31);
                if (within1 == seen[n]) none_out[r >> 5] |= 1u << (r & 31);
                if (!wants_out[r]) continue;
                if (within1 == seen[n]) { wants_blank_out[r] = 1; continue; }
                if (fits && t.has_out[r * B + b] && changed[n] == changed[g.j] - changed[g.i] && holds_for(t.out_for, r, b)) continue;
                make_out[r] = 1; take_out(r, wants_out, wants_in);
            }
            for (int r = R1 - 1; r >= 0; r--) if (wants_in[r]) {
                const RegionT& g = told[r];
                if (seen[g.j] == seen[g.i]) { wants_blank_in[r] = 1; continue; }
                if (fits && t.has_in[r * B + b] && changed[g.j] == changed[g.i] && holds_for(t.in_for, r, b)) continue;
                make_in[r] = 1; take_in(r, wants_in);
            }
        }
        const char *const has_in = t.has_blank.data(), *const has_out = has_in + R1;
        for (int r = 0; r < R1; r++) if (wants_blank_out[r] && !has_out[r]) { blank_out[r] = 1; take_out(r, wants_blank_out, wants_blank_in); }
        for (int r = R1 - 1; r >= 0; r--) if (wants_blank_in[r] && !has_in[r]) { blank_in[r] = 1; take_in(r, wants_blank_in); }
        // when: after which level it is there (0: it is)
        std::vector<Made>& all = t.found; all.clear(); int levels = 0;
        auto add = [&](int r, int down, int64_t b, int level) { all.push_back({r, down, b, level}); levels = std::max(levels, level); return level; };
        auto in_after = [&](int r, const int* in) { int m = 0; for (int k = u0[r]; k < u0[r + 1]; k++) { m = std::max(m, in[by[k][0]]); if (by[k][1] >= 0) m = std::max(m, in[by[k][1]]); } return m + 1; };
        auto out_after = [&](int r, const int* out, const int* in) { int m = 0; for (int k = d0[r]; k < d0[r + 1]; k++) { m = std::max(m, out[by[k][0]]); if (by[k][1] >= 0) m = std::max(m, in[by[k][1]]); } return m + 1; };
        for (int r = 0; r < R1; r++) if (blank_in[r]) when_blank_in[r] = add(r, 0, B, in_after(r, when_blank_in));
        for (int r = R1 - 1; r >= 0; r--) if (blank_out[r]) when_blank_out[r] = add(r, 1, B, out_after(r, when_blank_out, when_blank_in));
        for (int64_t b = 0; b < B; b++) {
            const char* const make_in = makes_in + b * R1; const char* const make_out = makes_out + b * R1; const unsigned* const none_in = nothing.data() + 2 * b * words; const unsigned* const none_out = none_in + words;
            for (int r = 0; r < R1; r++) when[r] = none_in[r >> 5] >> (r & 31) & 1 ? when_blank_in[r] : make_in[r] ? add(r, 0, b, in_after(r, when)) : 0;
            for (int r = R1 - 1; r >= 0; r--) when_out[r] = none_out[r >> 5] >> (r & 31) & 1 ? when_blank_out[r] : make_out[r] ? add(r, 1, b, out_after(r, when_out, when)) : 0;
        }
        from.assign(levels + 1, 0);
        for (const Made& m : all) from[m.level]++;
        for (int l = 0; l < levels; l++) from[l + 1] += from[l];
        made.resize(all.size());
        std::vector<int>& place = t.counted; place.assign(from.begin(), from.end());
        for (const Made& m : all) made[place[m.level - 1]++] = m;
    }

    // ---- how it is cut: into steps by level, some rows of a region's, some outputs of a sum's
    Cut cut; std::vector<WorkT>& works = t.works; int steps = 0, count_of = 0, ending = 0, sources_most = 1; double work = 0;
    std::vector<int> many;                                               // the columns of a boundary [B + 1][n + 1]
    int64_t rows_of(const Made& m) const { const RegionT& r = c.told[m.region]; const int* const q = &many[m.b * (n + 1)]; return (int64_t)q[r.i] * q[r.j]; }
    // false: it is too much
    bool measure() {
        many.resize((B + 1) * (n + 1)); std::vector<int> widest(B + 1, 1);
        for (int64_t b = 0; b <= B; b++) for (int l = 0; l <= n; l++) widest[b] = std::max(widest[b], many[b * (n + 1) + l] = count(columns(l, b)));
        cut.begin(std::max(c.most_nodes, c.most_children));
        for (size_t l = 0; l + 1 < from.size(); l++) {
            for (int i = from[l]; i < from[l + 1]; i++) {
                const Made& m = made[i]; const RegionT& r = c.told[m.region]; const int64_t q = rows_of(m); const int of = m.down ? r.downs : r.ups;
                if (r.kind == SUM) { const int in = fours(m.down ? r.N : r.C), out = fours(m.down ? r.C : r.N); cut.add_sum(in, out, q); work += (double)q * in * out; } else cut.add(q, 1);
                sources_most = std::max(sources_most, of); cut.edges = std::max(cut.edges, of * widest[m.b]);                 // (at most)
                if (q >= 1 << 16 || of > 255) return false;
                const int at = t.rooms.take(room_of(m.region, m.down, m.b), q, c.width_of(m.region, m.down));
                if (m.down && r.kind == LEAF) t.leaves[m.b * n + r.var] = {(long long)at * UNIT, columns(r.i, m.b)[0], columns(r.j, m.b)[0]};
            }
            cut.level();
        }
        return true;
    }
    bool divide() {
        auto bytes = [&](int rows, int outs, bool kept) { return whole_kb(std::max(made.empty() ? 0 : RegionStep::own(rows, cut.inputs, outs, sources_most, cut.edges, n, W, words, kept), R ? answers(wide, share) : 0)); };
        return cut.divide([&](int smem) { return room(false, 0, smem); }, bytes, (int64_t)heads.size() * blocks);
    }
    void write_steps() {
        works.clear();
        for (size_t l = 0; l + 1 < from.size(); l++) {
            const int first = steps;
            for (int i = from[l]; i < from[l + 1]; i++) {
                const Made& m = made[i]; const RegionT& r = c.told[m.region]; const int rows = rows_of(m); const int64_t y = r.kind == LEAF && !m.down && m.b < B ? x[m.b * n + r.var] : -1;
                if (!rows) continue;
                works.push_back({m.region << 1 | m.down, (int)m.b, rows, (int)y, (y >= 0 ? f.sign[h.kind[y]] : 0) | (int)((unsigned)count_of << 16), ending, steps, t.rooms.of[room_of(m.region, m.down, m.b)].at});
                steps += cut.steps_of(rows, r.kind == SUM ? fours(m.down ? r.C : r.N) : 1);
            }
            if (steps > first) { ending = steps - first; count_of++; }   // (a level of no rows is none: what follows waits for the one before)
        }
    }

    bool small_enough() {
        double size = 4. * UNIT * t.rooms.taken;
        for (const auto& [g, ts] : targets) size += 8. * ts.size() * f.signs * h.levels[ts[0].t].N;
        return size <= s.room && work <= s.large;
    }
    void allocate() {
        if (!t.d_regions.defined()) t.begin();
        t.rooms.grow(t.values, used, 0, s.f32());
        const int64_t size = 2 * R0 * (B + 1) * sizeof(BlockT) / 8;
        if (!t.blocks.defined() || t.blocks.numel() < size) t.blocks = torch::empty({size}, s.theta.options().dtype(torch::kLong));            // (too few only where nothing is kept)
    }

    int64_t a_work = 0, a_done = 0, a_nothing = 0, a_live = 0, a_columns = 0;
    int64_t walks_told(int64_t&) override {                              // (`done`: every level's, and how many CTAs have said where theirs lie)
        a_work = (int64_t)works.size() * sizeof(WorkT) / 4; a_done = a_work + steps; a_nothing = a_done + count_of + 1; a_live = (a_nothing + (int64_t)nothing.size() + 1) & ~1ll; a_columns = a_live + 2 * (B + 1) * (n + 1);
        return (a_columns + ((int64_t)(B + 1) * (n + 1) * (W + 1) + 3) / 4 + 3) & ~3ll;
    }
    void walks_write(int* w) override {
        std::memcpy(w, works.data(), sizeof(WorkT) * works.size());
        for (size_t k = 0; k < works.size(); k++) std::fill(w + a_work + works[k].first, w + a_work + (k + 1 < works.size() ? works[k + 1].first : steps), (int)k);
        std::fill_n(w + a_done, count_of + 1, 0); std::memcpy(w + a_nothing, nothing.data(), 4 * nothing.size());
        unsigned long long* const bits = reinterpret_cast<unsigned long long*>(w + a_live);
        for (int64_t b = 0; b <= B; b++) for (int l = 0; l <= n; l++) bits[b * (n + 1) + l] = columns(l, b)[0];
        unsigned char* p = reinterpret_cast<unsigned char*>(w + a_columns);
        for (int64_t b = 0; b <= B; b++) for (int l = 0; l <= n; l++, p += W + 1) { int k = 0; each(columns(l, b), [&](int q) { p[++k] = (unsigned char)q; }); p[0] = (unsigned char)k; }
    }
    void walks_launch(SweepArgs S) override {
        const int* const w = S.told;
        t.levels = count_of; t.steps = steps; t.work = work;
        s.launched.push_back({0, cut.tile, cut.kept, count_of, (int)cut.G, blocks});
        S.G = cut.G;
        RegionArgs A{{t.values.data_ptr<float>(), const_cast<int*>(w) + a_done, steps, count_of, ending, cut.tile, cut.inputs, cut.outputs, cut.edges, cut.kept, (int)cut.G},
                     reinterpret_cast<const RegionT*>(t.d_regions.const_data_ptr()), reinterpret_cast<const Source*>(c.d_sources.const_data_ptr()), reinterpret_cast<const WorkT*>(w), w + a_work, reinterpret_cast<const unsigned long long*>(w + a_live), reinterpret_cast<const unsigned char*>(w + a_columns),
                     reinterpret_cast<const unsigned*>(w + a_nothing), reinterpret_cast<BlockT*>(t.blocks.data_ptr<int64_t>()), rd<short>(c.d_sets), rd<short>(f.d_jump), (int)works.size(), R0, (int)B, n, W, words, f.signs, sources_most, R ? -1 : c.root};
        void* args[] = {&A, &S};
        const cudaError_t e = cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(pf_regions_kernel), dim3(cut.G), dim3(NT), args, cut.smem, at::cuda::getCurrentCUDAStream());
        TORCH_CHECK(e == cudaSuccess, "a circuit's launch: ", cudaGetErrorString(e));
    }
    void keep_regions() {
        if (!fits) { t.has_in.assign(R0 * B, 0); t.has_out.assign(R0 * B, 0); t.in_for.assign(2 * R0 * B, Mask{}); t.out_for.assign(2 * R0 * B, Mask{}); }
        else for (int64_t b = 0; b < B; b++) {                            // (what the evidence that changed takes away)
            std::vector<int> changed(n + 1, 0);
            for (int l = 0; l < n; l++) changed[l + 1] = changed[l] + (x[b * n + l] != s.held[b * n + l]);
            if (changed[n]) for (int r = 0; r < R0; r++) { const RegionT& g = c.told[r]; const int within1 = changed[g.j] - changed[g.i]; if (within1) t.has_in[r * B + b] = 0; if (changed[n] - within1) t.has_out[r * B + b] = 0; }
        }
        for (const Made& m : made) {
            const RegionT& g = c.told[m.region];
            if (m.b == B) { t.has_blank[m.down * R0 + m.region] = 1; continue; }
            const int64_t at1 = m.region * B + m.b; (m.down ? t.has_out : t.has_in)[at1] = 1;
            Mask* const q = &(m.down ? t.out_for : t.in_for)[2 * at1]; q[0] = at(g.i, m.b); q[1] = at(g.j, m.b);
        }
        s.held = std::move(x); s.B = B;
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
    q.write_steps();
    q.launches(std::move(cand), whole); q.keep_regions();
    return q.score(tokens);
}

}  // namespace

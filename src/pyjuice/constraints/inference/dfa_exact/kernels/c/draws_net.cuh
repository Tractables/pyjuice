// DRAWING strings of any circuit from p(string | evidence, constraint), once what stands inside its regions is there (`regions.cuh`, which this is a part of), by the pieces of `draws.cuh`.
//
// A sample goes from the root to the inputs. Of a region r whose node i it has, and the automaton's columns a and c at the two boundaries, it takes an input j of the sum and, between the two operands of the
// product that this one is, a column m:
//
//   theta[r][i][j]  in[left][a][m][k]  in[right][m][c][k]         (j the k-th of the inputs that this product gives)
//
// -- of the parameters one row, whatever the nodes; and each operand has its node, k, and its columns then. All that come to (r, a, c) read the same of the other two factors: the first one there leaves a RECORD
// of them, a row of numbers by input for each of the likeliest terms (a product, a column between) and one for all others together, as a chain's (`draws.cuh`). Where something is observed inside a region its
// values are the samples' own: a step makes its numbers itself.
//
//   NET    a CTA a sample. The regions that are to be gone through are in a queue: a warp takes some at once, whose records come together, and puts there what they lead to -- of a circuit as deep as its
//          variables' log2 a few steps one after another. (Of more inputs than a warp takes, all warps one region.) What the records do not tell waits until that is done: SLOW, a function of its own, a warp a
//          region
//   QUICK  the first of these, of more samples than there are SMs: a warp a sample, which has a queue of its own. NET goes on with what it leaves
//
// A leaf that is come to tells its node and the set of classes between its columns; TOKENS does the rest.
#pragma once
#include "draws.cuh"

namespace {

// A region as a walk reads it: its sum's parameters by node (none: a FOLD, whose node is its input); its inputs; its terms among the sources; where the bits begin of the second columns that a first one is joined to
// (`RegionT`); its boundaries; what it is; a leaf's variable; GATED: `GateT`'s
struct NetPlace { const float* theta; int C, first, many, next; short i, j, kind, var; int open, grid; short lgn, lgc; int on; };
static_assert(sizeof(NetPlace) == 48);
// blank, wants [rows][words] bits: the regions with nothing observed inside; those with something to be drawn inside. live [rows][n + 1][D]: the columns that a row can be at; x: as `DrawArgs::x`
struct NetArgs {
    const NetPlace* places; const Source* sources; const Word* bits; const Word* blocks; const float* values; const int* set_first; const int* sets; const unsigned* blank; const unsigned* wants; const Word* live; const int* x;
    char* pool; int* picked; long long* out; const float* gates; long long apart; unsigned long long key; long long mask;
    long long* left;                                                     // [samples][1 + R]: how many regions QUICK leaves of a sample, these (none: from the root)
    int n, R, B, W, D, stride, words, samples, each, record, shift, root;                                                   // stride: `RegionArgs::stride`; record: a record's bytes; shift: of its number, hashed
};
struct NetTask { int r, node, a, c; };
constexpr long long NOBODY = -1;                                         // (a place of the queue that has no task yet)
__device__ __forceinline__ long long packed(int r, int node, int a, int c) { return (long long)(unsigned)(a | c << 16) << 32 | (unsigned)(r | node << 16); }
__device__ __forceinline__ NetTask task_of(long long y) { return NetTask{(int)(y & 0xffff), (int)(y >> 16 & 0xffff), (int)(y >> 32 & 0xffff), (int)(y >> 48 & 0xffff)}; }
// A sample's regions to go through, in shared memory: those that were found [R], how many, how many of these are taken, how many are not done with; those that wait [R], how many; that no string goes on from one
struct NetQueue { long long* task; long long* later; int head, tail, alive, left, lost; };

// A term by its operands: {the first region | the second << 16 (NO_REGION: there is none), the column between | the first of its inputs << 16}
constexpr int NO_REGION = 0xffff;

template <int P, int F, int T> struct NetWalk : Racing<P, F, T> {
    using Base = Racing<P, F, T>; using Base::ME; using Base::ROWS; using Base::ALL; using Base::ROW; using Base::ATONCE; using Base::AHEAD; using Base::me; using Base::lane; using Base::fence; using Base::latent; using Base::row;
    using Base::most_of; using Base::win; using Base::choose; using Base::get; using Base::agreed;
    const NetArgs& A; const NetPlace* const sP; const unsigned* const sN; const unsigned* const sW; const int s, b;                       // (the places, its row's `blank` and `wants`: in shared memory)
    __device__ __forceinline__ NetWalk(const NetArgs& A, const NetPlace* sP, const unsigned* sN, const unsigned* sW, int tid, int s, unsigned (*sT)[8], int2 (*sC)[8], float (*sM)[8]) : Base(tid, sT, sC, sM), A(A), sP(sP), sN(sN), sW(sW), s(s), b(s / A.each) {}
    __device__ __forceinline__ uint4 random(int r, int kind) const { return philox4(A.key, (unsigned)s, (unsigned)r << 8 | (unsigned)me, (unsigned)kind); }
    __device__ __forceinline__ bool blank(int r) const { return sN[r >> 5] >> (r & 31) & 1u; }
    __device__ __forceinline__ const Word* block(int r) const { return A.blocks + (2l * (blank(r) ? A.B : b) * A.R + r) * A.stride; }

    // ---- the columns between two operands
    __device__ __forceinline__ static int rank(const Word (&x)[WORDS], int m) {                                              // (how many are before bit m)
        int k = 0;
#pragma unroll
        for (int z = 0; z < WORDS; z++) k += z < m >> 6 ? __popcll(x[z]) : z == m >> 6 ? __popcll(x[z] & ((1ull << (m & 63)) - 1ull)) : 0;
        return k;
    }
    __device__ __forceinline__ static int select(const Word (&x)[WORDS], int e) {                                            // (the e-th one)
        int at = 0; Word y = 0;
#pragma unroll
        for (int z = 0; z < WORDS; z++) { const int k = __popcll(x[z]); const bool here = e >= 0 && e < k; y = here ? x[z] : y; at = here ? 64 * z : at; if (here) break; e -= k; }
#pragma unroll
        for (int h = 32; h; h >>= 1) { const int j = __popcll(y & ((1ull << h) - 1ull)); const bool up = e >= j; e -= up ? j : 0; at += up ? h : 0; y = up ? y >> h : y; }
        return at;
    }
    // Product `source` of a region at columns a and c: `many` columns between, `mid`, to which a is joined in the first operand and from which c is in the second (of one alone: c itself). of: all that a is joined to
    // there, among those it has values for, `row` rows of it before a's; there: the second columns that the second operand has values for, before: by its first column, the rows before that one's
    struct Meet { int of_term, k0, K, wa, wb, nb, many, row; Word of[WORDS], mid[WORDS], there[WORDS]; const float *at_a, *at_b; const unsigned short* before; };
    __device__ __forceinline__ Meet meet(int source, int a, int c, bool own) {
        Source S; Meet M;
#pragma unroll
        for (int i = 0; i < 4; i++) reinterpret_cast<int4*>(&S)[i] = get(reinterpret_cast<const int4*>(A.sources + source) + i);
        fence();
        const bool two = S.rb >= 0; const Word* const ha = block(S.ra); const Word* const hb = block(two ? S.rb : S.ra); Word next[WORDS], there[WORDS], back[WORDS], live[WORDS];
        const long long at_a = get(reinterpret_cast<const long long*>(ha)), at_b = get(reinterpret_cast<const long long*>(hb)); const int row = get(reinterpret_cast<const unsigned short*>(ha + 1 + A.D) + a);
#pragma unroll
        for (int z = 0; z < WORDS; z++) {
            const bool in = z < A.D; const int y = in ? z : 0;
            next[z] = in ? get(A.bits + S.sa + a * A.D + y) : 0; there[z] = get(ha + 1 + y); M.there[z] = in ? get(hb + 1 + y) : 0;
            back[z] = two ? get(A.bits + S.sb + c * A.D + y) : c >> 6 == z ? 1ull << (c & 63) : 0; live[z] = own && two ? get(A.live + ((long)b * (A.n + 1) + S.mid) * A.D + y) : ~0ull;
        }
        fence();
        M.of_term = S.ra | (two ? S.rb : NO_REGION) << 16; M.k0 = S.k0; M.K = S.K; M.wa = S.wa; M.wb = S.wb; M.nb = S.nb; M.many = 0; M.row = row;
#pragma unroll
        for (int z = 0; z < WORDS; z++) { M.of[z] = next[z] & there[z]; M.mid[z] = M.of[z] & back[z] & live[z]; M.many += __popcll(M.mid[z]); }
        M.at_a = A.values + at_a; M.at_b = two ? A.values + at_b : nullptr; M.before = reinterpret_cast<const unsigned short*>(hb + 1 + A.D);
        return M;
    }
    // terms e of it (-1: none): the columns between (-1: none), the rows of the operands' values
    __device__ __forceinline__ void terms(const Meet& M, int c, const int (&e)[AHEAD], int (&m)[AHEAD], int2 (&rows)[AHEAD]) {
        Word y[AHEAD][WORDS]; int before[AHEAD];
#pragma unroll
        for (int i = 0; i < AHEAD; i++) {
            const int at = select(M.mid, max(e[i], 0)); m[i] = e[i] < 0 ? -1 : at; before[i] = M.at_b ? get(M.before + at) : 0;
#pragma unroll
            for (int z = 0; z < WORDS; z++) y[i][z] = M.at_b && z <= c >> 6 ? get(A.bits + M.nb + at * A.D + z) : 0;
            rows[i].x = M.row + rank(M.of, at);
        }
        fence();
#pragma unroll
        for (int i = 0; i < AHEAD; i++) {
#pragma unroll
            for (int z = 0; z < WORDS; z++) y[i][z] &= M.there[z];
            rows[i].y = before[i] + rank(y[i], c);
        }
    }
    // the thread's inputs of a row of K numbers, those of the sum's from k0 on (past them: some others); whether its k-th is one of these
    __device__ __forceinline__ bool of(int k, int k0, int K) const { const int x = latent(k) - k0; return x >= 0 && x < K; }
    __device__ __forceinline__ void part(const float* p, int k0, int K, float (&x)[F]) const {
        if constexpr (F == 2) { const float2 a = *reinterpret_cast<const float2*>(p + (of(0, k0, K) ? 2 * me - k0 : 0)); x[0] = a.x; x[1] = a.y; }
        else {
#pragma unroll
            for (int q = 0; q < F / 4; q++) { const float4 a = *reinterpret_cast<const float4*>(p + (of(4 * q, k0, K) ? 4 * (me + ME * q) - k0 : 0)); x[4 * q] = a.x; x[4 * q + 1] = a.y; x[4 * q + 2] = a.z; x[4 * q + 3] = a.w; }
        }
    }

    // The numbers of region R at columns a and c, relative to the largest, each times 2^lt: a row for each of its T likeliest terms `top`, one for the others; false: it has none
    __device__ __forceinline__ bool make(const NetPlace& R, int a, int c, bool own, const float (&lt)[F], float (&m)[ROWS][F], int2 (&top)[T]) {
        float best[T], scale; this->nothing(best, scale, m, top);
#pragma unroll 1
        for (int source = R.first; source < R.first + R.many; source++) {
            const Meet M = meet(source, a, c, own);
#pragma unroll 1
            for (int from = 0; from < M.many; from += 32 * AHEAD) {
                int e[AHEAD], mid[AHEAD]; int2 rows[AHEAD];
#pragma unroll
                for (int i = 0; i < AHEAD; i++) { const int k = from + lane + 32 * i; e[i] = k < M.many ? k : -1; }
                terms(M, c, e, mid, rows);
#pragma unroll 1
                for (int i = 0; i < min(32 * AHEAD, M.many - from); i += ATONCE) {
                    int g = mid[0]; int2 h = rows[0], to[ATONCE]; float x[ATONCE], y[ATONCE][F], z[ATONCE][F];
#pragma unroll
                    for (int u = 1; u < AHEAD; u++) { const bool on = i >> 5 == u; g = on ? mid[u] : g; h.x = on ? rows[u].x : h.x; h.y = on ? rows[u].y : h.y; }
#pragma unroll
                    for (int u = 0; u < ATONCE; u++) {
                        const int o = (i + u) & 31, m1 = __shfl_sync(FULL, g, o), ra = __shfl_sync(FULL, h.x, o), rb = __shfl_sync(FULL, h.y, o);
                        to[u] = make_int2(m1 < 0 ? -1 : M.of_term, m1 | M.k0 << 16);
                        part(M.at_a + (long)(m1 < 0 ? M.row : ra) * M.wa, M.k0, M.K, y[u]);
                        if (M.at_b) part(M.at_b + (long)(m1 < 0 ? 0 : rb) * M.wb, M.k0, M.K, z[u]); else {
#pragma unroll
                            for (int k = 0; k < F; k++) z[u][k] = 0.f; }
                    }
                    fence();
#pragma unroll
                    for (int u = 0; u < ATONCE; u++) {
#pragma unroll
                        for (int k = 0; k < F; k++) y[u][k] = to[u].x == -1 || !of(k, M.k0, M.K) ? NEG : y[u][k] + z[u][k] + lt[k]; }
                    this->add(y, to, best, scale, m, top);
                }
            }
        }
        return scale > NEG;
    }
    // One of the terms of input j that are none of `top` ({-1, ..}: there is none)
    __device__ __forceinline__ int2 other(const NetPlace& R, const NetTask& t, bool own, int j, const int2 (&top)[T]) {
        int source = R.first;
#pragma unroll 1
        for (int from = 0; R.many > 1 && from < R.many; from += 32) {    // (whose input it is)
            const int k = from + lane; const Source* const S = A.sources + R.first + (k < R.many ? k : 0); const int k0 = get(&S->k0), K = get(&S->K), one = __reduce_max_sync(FULL, k < R.many && j >= k0 && j < k0 + K ? k : -1);
            if (one >= 0) { source += one; break; }
        }
        const Meet M = meet(source, t.a, t.c, own); float best = NEG; int2 to = make_int2(-1, 0);
#pragma unroll 1
        for (int from = 0, round = 1; from < M.many; from += ME * AHEAD, round++) {
            int e[AHEAD], mid[AHEAD]; int2 rows[AHEAD], one = make_int2(-1, 0); float y[AHEAD], z[AHEAD], key = NEG;
#pragma unroll
            for (int i = 0; i < AHEAD; i++) { const int k = from + me + ME * i; e[i] = k < M.many ? k : -1; }
            terms(M, t.c, e, mid, rows);
#pragma unroll
            for (int i = 0; i < AHEAD; i++) {
#pragma unroll
                for (int r = 0; r < T; r++) mid[i] = top[r].x == M.of_term && top[r].y == (mid[i] | M.k0 << 16) ? -1 : mid[i];
                y[i] = *(M.at_a + (long)(mid[i] < 0 ? M.row : rows[i].x) * M.wa + j - M.k0); z[i] = M.at_b ? *(M.at_b + (long)(mid[i] < 0 ? 0 : rows[i].y) * M.wb + j - M.k0) : 0.f;
            }
            fence();
            const uint4 u = random(t.r, round); const unsigned some[AHEAD] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int i = 0; i < AHEAD; i++) { const float k = mid[i] < 0 ? NEG : y[i] + z[i] + lg(hurry_of(some[i])); one = k > key ? make_int2(M.of_term, mid[i] | M.k0 << 16) : one; key = fmaxf(key, k); }
            const float most = most_of(key);
            if (!(most > best)) continue;
            best = most; win(ex2(key - most), one, to);
        }
        return to;
    }

    // ---- records: {the region, its columns}, then the likeliest terms, each with the sets of classes of its operands that are leaves, then the rows
    __device__ __forceinline__ char* record(int2 g) const { return A.pool + (size_t)(((unsigned)g.x * 0x9E3779B1u ^ (unsigned)g.y * 0x85EBCA77u) * 0xC2B2AE3Du >> A.shift) * A.record; }
    __device__ __forceinline__ bool claim(int2 g) const { return me == 0 && atomicCAS(reinterpret_cast<unsigned long long*>(record(g)), ~0ull, (unsigned long long)(unsigned)g.y << 32 | (unsigned)g.x) == ~0ull; }
    __device__ __forceinline__ void write(int2 g, const NetTask& t, const float (&m)[ROWS][F], const int2 (&top)[T]) {
        char* const rec = record(g); int sets[T];
#pragma unroll
        for (int r = 0; r < T; r++) sets[r] = top[r].x == -2 ? 0 : sets_of(top[r], t.a, t.c);
        this->rows_to(rec, m);
#pragma unroll
        for (int r = 0; r < T; r++) if (me == 0) reinterpret_cast<int4*>(rec)[1 + r] = make_int4(top[r].x, top[r].y, sets[r], 0);
    }
    // the parameters of a node by the thread's inputs (GATED: times what its gates let through)
    __device__ __forceinline__ void parameters(const NetPlace& R, int node, float (&t)[F]) const {
        row(R.theta + (long)node * ((R.C + 3) & ~3), R.C, t);
#if PJ_GATED
        if (R.on) {
            const float* const g = A.gates + A.apart * b + R.open + (long)(node >> R.lgn) * R.grid;
#pragma unroll
            for (int k = 0; k < F; k++) t[k] *= ex2(get(g + (min(latent(k), R.C - 1) >> R.lgc)));
        }
#endif
    }
    // How the step goes, by what is recorded: TOP_STEP, by input j to the term `to` with its `sets`; OTHER_STEP, by one of j's terms that are none of `top`; NO_STEP: that does not tell
    __device__ __forceinline__ int by_record(const NetPlace& R, int2 g, const NetTask& t, float (&p)[F], int& j, int2& to, int& sets, int2 (&top)[T]) {
        const char* const rec = record(g); float m[ROWS][F]; int2 got; int told[T];
        parameters(R, t.node, p);
#pragma unroll
        for (int r = 0; r < ROWS; r++) row(reinterpret_cast<const float*>(rec + HEAD_OF + r * ROW), ALL, m[r]);
        const int2 h = *reinterpret_cast<const int2*>(rec);
#pragma unroll
        for (int r = 0; r < T; r++) { top[r] = reinterpret_cast<const int2*>(rec)[2 + 2 * r]; told[r] = reinterpret_cast<const int*>(rec)[6 + 4 * r]; }
        fence();
        const uint4 u = random(t.r, 0); const float hurry = hurry_of(u.x), v = uniform_of(u.y);
        fence();
        bool whole = h.x == g.x & h.y == g.y;                            // (whether it is all there: as a chain's)
#pragma unroll
        for (int r = 0; r < T; r++) whole &= top[r].x != -1 & top[r].y != -1 & told[r] != -1;
        const unsigned best = choose(p, m, whole ? hurry : __int_as_float(0x7fffffff), v, got);
        if (__builtin_expect(best - LEAST >= MOST - LEAST, 0)) return NO_STEP;
        j = got.x; to = top[0]; sets = told[0];
#pragma unroll
        for (int r = 1; r < T; r++) { const bool on = got.y == r; to.x = on ? top[r].x : to.x; to.y = on ? top[r].y : to.y; sets = on ? told[r] : sets; }
        return got.y == T ? OTHER_STEP : TOP_STEP;
    }
    // ... made here, and left there; NO_STEP: nothing goes on from there
    __device__ __forceinline__ int by_hand(const NetPlace& R, int2 g, const NetTask& t, bool own, const float (&p)[F], int& j, int2& to, int2 (&top)[T]) {
        const bool mine = !own && claim(g); float m[ROWS][F], lt[F], with[F]; int2 got; const uint4 u = random(t.r, 0); const float hurry = hurry_of(u.x), v = uniform_of(u.y);
#pragma unroll
        for (int k = 0; k < F; k++) { lt[k] = 0.f; with[k] = p[k]; }
#pragma unroll 1
        for (bool logs = false;; logs = true) {
            if (!make(R, t.a, t.c, own, lt, m, top)) return NO_STEP;
            if (!own && !logs && agreed(mine)) write(g, t, m, top);
            const unsigned best = choose(with, m, hurry, v, got);
            if (logs ? best - 32u < MOST - 32u : best - LEAST < MOST - LEAST) break;
            if (logs) return NO_STEP;
#pragma unroll
            for (int k = 0; k < F; k++) { lt[k] = logp(p[k]); with[k] = 1.f; }                                              // (too small beside this node's parameters: with these, in logs)
        }
        j = got.x;
        return this->pick(got.y, top, to);
    }

    // ---- a leaf's set of classes between columns a and c: number so many of its variable's steps from a; those of a term's operands (0: of none)
    __device__ __forceinline__ int set_of(const NetPlace& L, int a, int c) {
        int k = get(A.set_first + (long)L.var * (A.W + 1) + a); Word y[WORDS];
#pragma unroll
        for (int z = 0; z < WORDS; z++) y[z] = z < A.D ? get(A.bits + L.next + a * A.D + z) : 0;
        fence();
        return get(A.sets + k + rank(y, c));
    }
    __device__ __forceinline__ int sets_of(int2 to, int a, int c) {
        const int ra = to.x & 0xffff, rb = (unsigned)to.x >> 16, m = to.y & 0xffff; const NetPlace L = sP[ra], R = sP[rb == NO_REGION ? ra : rb];
        const int x = L.kind == LEAF ? set_of(L, a, m) : 0, y = rb != NO_REGION && R.kind == LEAF ? set_of(R, m, c) : 0;
        return x | y << 16;
    }

    // ---- what a step leads to: an operand with its node and columns. A region still to go to: its task; NOBODY: nothing in it is wanted, or it is a leaf, which is told. (By one thread)
    __device__ __forceinline__ long long go(int r, int node, int a, int c, int set) const {
        const int at = r == NO_REGION ? A.root : r; const bool on = r != NO_REGION && sW[at >> 5] >> (at & 31) & 1u, leaf = sP[at].kind == LEAF;
        if (on && leaf) A.picked[(long)s * A.n + sP[at].var] = node | (int)((unsigned)set << 16);
        return on && !leaf ? packed(r, node, a, c) : NOBODY;
    }
    __device__ __forceinline__ void lead(int2 to, int sets, const NetTask& t, int j, long long (&next)[2]) const {
        const int m = to.y & 0xffff, k = j - ((unsigned)to.y >> 16);
        next[0] = go(to.x & 0xffff, k, t.a, m, sets & 0xffff); next[1] = go((unsigned)to.x >> 16, k, m, t.c, (unsigned)sets >> 16);
    }
    // ---- the queue. The next regions, up to `most` one after another from `from` on, as soon as there are some; 0: all is done with
    __device__ __forceinline__ int take(NetQueue& Q, int most, int& from) const {
        int c = 0, h = 0;
        if (me == 0) {
            volatile int &head = Q.head, &tail = Q.tail, &alive = Q.alive;
#pragma unroll 1
            for (;;) {
                h = head; const int e = tail;
                if (h < e) { c = min(most, e - h); if (atomicCAS(&Q.head, h, h + c) == h) break; c = 0; } else if (alive <= 0) break;
            }
        }
        from = __shfl_sync(FULL, h, 0);
        return __shfl_sync(FULL, c, 0);
    }
    __device__ __forceinline__ static long long read(const NetQueue& Q, int k) { return const_cast<const volatile long long*>(Q.task)[k]; }
    // `done` regions led to `next`, two a lane. (By the lanes of a warp)
    __device__ __forceinline__ void put(NetQueue& Q, const long long (&next)[2], int done) const {
        int many = 0; const int2 at = places(next, many); int k = 0;
        if (lane == 0 && many > done) atomicAdd(&Q.alive, many - done);                                                    // (counted before anybody sees them)
        if (many) {
            if (lane == 0) k = atomicAdd(&Q.tail, many);
            k = __shfl_sync(FULL, k, 0); volatile long long* const to = Q.task + k;
            if (next[0] != NOBODY) to[at.x] = next[0];
            if (next[1] != NOBODY) to[at.y] = next[1];
        }
        if (lane == 0 && many < done) atomicAdd(&Q.alive, many - done);
    }
    // where a lane's two go among all of a warp's, `many`
    __device__ __forceinline__ int2 places(const long long (&next)[2], int& many) const {
        const unsigned b0 = __ballot_sync(FULL, next[0] != NOBODY), b1 = __ballot_sync(FULL, next[1] != NOBODY), before = (1u << lane) - 1u;
        many = __popc(b0) + __popc(b1); return make_int2(__popc(b0 & before), __popc(b0) + __popc(b1 & before));
    }

    // ---- by the records: c regions y at once, of up to G. Their records come together; the choices are made side by side; a lane leads on from one of them each, y1, to `next`, unless that `waits`: its record does not tell
    template <int G> __device__ __forceinline__ void told(const long long (&y)[G], int c, long long& y1, long long (&next)[2], bool& waits) {
        float p[G][F], m[G][ROWS][F]; int4 h[G]; bool whole[G];
        // (a record tells of a sum with nothing observed inside: of others the reads are of what is there anyway. Of its head a lane reads one of the likeliest terms, or whose it is)
#pragma unroll
        for (int g = 0; g < G; g++) {
            const NetTask t = task_of(y[g]); const NetPlace& R = sP[t.r]; const int2 of = make_int2(t.r, t.a | t.c << 16); const char* const rec = record(of); const bool sum = R.kind == SUM;
            if (sum) parameters(R, t.node, p[g]); else {
#pragma unroll
                for (int k = 0; k < F; k++) p[g][k] = 0.f; }
#pragma unroll
            for (int r = 0; r < ROWS; r++) row(reinterpret_cast<const float*>(rec + HEAD_OF + r * ROW), ALL, m[g][r]);
            h[g] = reinterpret_cast<const int4*>(rec)[me < T ? 1 + me : 0]; whole[g] = g < c & sum & blank(t.r);
        }
        fence();
        int got[G]; unsigned best[G];                                    // the input | which term it is of << 16; `win`'s
#pragma unroll
        for (int g = 0; g < G; g++) {
            const NetTask t = task_of(y[g]); const uint4 u = random(t.r, 0);
            whole[g] &= me < T ? h[g].x != -1 & h[g].y != -1 & h[g].z != -1 : h[g].x == t.r & h[g].y == (t.a | t.c << 16);
            int item; const float sum = this->mine(p[g], m[g], uniform_of(u.y), item);
            got[g] = latent(item % F) | item / F << 16; best[g] = __float_as_uint((whole[g] ? hurry_of(u.x) : __int_as_float(0x7fffffff)) * sum) & ~31u | lane;
        }
#pragma unroll
        for (int g = 0; g < G; g++) best[g] = __reduce_max_sync(FULL, best[g]);
#pragma unroll
        for (int g = 0; g < G; g++) got[g] = __shfl_sync(FULL, got[g], best[g] & 31);
#pragma unroll
        for (int g = 0; g < G; g++) { const int r = got[g] >> 16; h[g].x = __shfl_sync(FULL, h[g].x, r); h[g].y = __shfl_sync(FULL, h[g].y, r); h[g].z = __shfl_sync(FULL, h[g].z, r); }
        y1 = y[0]; int got1 = got[0]; int4 h1 = h[0]; bool good = best[0] - LEAST < MOST - LEAST;
#pragma unroll
        for (int g = 1; g < G; g++) if (lane == g) { y1 = y[g]; got1 = got[g]; h1 = h[g]; good = best[g] - LEAST < MOST - LEAST; }
        next[0] = next[1] = NOBODY; waits = lane < c && !(good && got1 >> 16 != T);
        if (lane < c && !waits) lead(make_int2(h1.x, h1.y), h1.z, task_of(y1), got1 & 0xffff, next);
    }
    // ... by all warps of a CTA, from one queue
    template <int G> __device__ __forceinline__ void quick(NetQueue& Q) {
#pragma unroll 1
        for (;;) {
            int from = 0; const int c = take(Q, G, from);
            if (!c) return;
            long long y[G], y1, next[2]; bool there, waits;
            do { there = true;
#pragma unroll
                for (int g = 0; g < G; g++) { y[g] = read(Q, from + (g < c ? g : 0)); there &= y[g] != NOBODY; }
            } while (!__all_sync(FULL, there));
            told(y, c, y1, next, waits);
            if (const unsigned b = __ballot_sync(FULL, waits)) {
                int k = lane == 0 ? atomicAdd(&Q.left, __popc(b)) : 0; k = __shfl_sync(FULL, k, 0);
                if (waits) Q.later[k + __popc(b & ((1u << lane) - 1u))] = y1;
            }
            put(Q, next, c);
        }
    }
    // ... by one warp, whose queue is `task` [R] in shared memory, `tail` regions so far; what waits goes to `left` {how many, these}
    template <int G> __device__ __forceinline__ void quick(long long* task, int tail, long long* left) {
        int later = 0;
#pragma unroll 1
        for (int head = 0; head < tail;) {
            const int c = min(G, tail - head); long long y[G], y1, next[2]; bool waits;
            __syncwarp();
#pragma unroll
            for (int g = 0; g < G; g++) y[g] = task[head + (g < c ? g : 0)];
            head += c;
            told(y, c, y1, next, waits);
            if (const unsigned b = __ballot_sync(FULL, waits)) { if (waits) left[1 + later + __popc(b & ((1u << lane) - 1u))] = y1; later += __popc(b); }
            int many = 0; const int2 at = places(next, many);
            if (next[0] != NOBODY) task[tail + at.x] = next[0];
            if (next[1] != NOBODY) task[tail + at.y] = next[1];
            tail += many;
        }
        if (lane == 0) left[0] = later;
    }
    // ---- any region; false: nothing goes on from there
    __device__ __forceinline__ bool step(const NetTask& t, long long (&next)[2]) {
        const NetPlace R = sP[t.r]; const int2 g = make_int2(t.r, t.a | t.c << 16); const bool own = !blank(t.r); int j = t.node, how = OTHER_STEP, sets = -1; int2 to = make_int2(-1, 0), top[T];
#pragma unroll
        for (int r = 0; r < T; r++) top[r] = make_int2(-2, 0);
        if (R.kind == SUM) {
            float p[F]; how = NO_STEP;
            if (own) parameters(R, t.node, p); else how = by_record(R, g, t, p, j, to, sets, top);
            if (how == NO_STEP) { how = by_hand(R, g, t, own, p, j, to, top); sets = -1; if (how == NO_STEP) return false; }
        }
        if (how == OTHER_STEP) { to = other(R, t, own, j, top); sets = -1; if (to.x == -1) return false; }
        if (sets == -1) sets = sets_of(to, t.a, t.c);
        if (me == 0) lead(to, sets, t, j, next);
        return true;
    }
    // the string as it is given, by so many threads
    template <int MANY> __device__ __forceinline__ void given(int k) const {
        for (; k < A.n; k += MANY) { const int v = get(A.x + (long)b * A.n + k); A.out[(long)s * A.n + k] = v >= 0 ? v : A.mask; A.picked[(long)s * A.n + k] = (int)NOTHING; }
    }
    // The first one: the root, which is one node, at the column strings begin at and the accepted one that this one ends at (NOBODY: there is no string, or nothing is wanted)
    __device__ __forceinline__ long long start() {
        if (!(sW[A.root >> 5] >> (A.root & 31) & 1u)) return NOBODY;
        const NetPlace R = sP[A.root]; const Word* const h = block(A.root); const Word* const l = A.live + (long)b * (A.n + 1) * A.D; Word y[WORDS]; int a = 0, before = 0;
#pragma unroll
        for (int z = 0; z < WORDS; z++) y[z] = z < A.D ? get(l + z) : 0;
        fence();
        a = select(y, 0);
        const long long at = get(reinterpret_cast<const long long*>(h)); before = get(reinterpret_cast<const unsigned short*>(h + 1 + A.D) + a);
#pragma unroll
        for (int z = 0; z < WORDS; z++) y[z] = z < A.D ? get(A.bits + R.next + a * A.D + z) & get(h + 1 + z) : 0;
        fence();
        int many = 0; float best = NEG; int2 to = make_int2(-1, 0);
#pragma unroll
        for (int z = 0; z < WORDS; z++) many += __popcll(y[z]);
#pragma unroll 1
        for (int from = 0, round = 0; from < many; from += ME, round++) {
            const int e = from + me; const float v = e < many ? *(A.values + at + 4l * (before + e)) : NEG, key = e < many ? v + lg(hurry_of(random(A.R, round).x)) : NEG, most = most_of(key);
            if (!(most > best)) continue;
            best = most; win(ex2(key - most), make_int2(e < many ? select(y, e) : -1, 0), to);
        }
        return to.x < 0 ? NOBODY : packed(A.root, 0, a, to.x);
    }
};

// What waits for it, one region after another; `turn` as it was. (A: a copy in shared memory, as `slow_step`'s of a chain)
template <int P, int F, int T> __device__ __noinline__ void slow_walk(const NetArgs& A, const NetPlace* sP, const unsigned* sN, const unsigned* sW, NetQueue& Q, int tid, int s, unsigned (*sT)[8], int2 (*sC)[8], float (*sM)[8], int turn) {
    NetWalk<P, F, T> d(A, sP, sN, sW, tid, s, sT, sC, sM); d.turn = turn;
    if constexpr (P == 1) {
#pragma unroll 1
        for (;;) {
            int from = 0; long long next[2] = {NOBODY, NOBODY}, y;
            if (!d.take(Q, 1, from)) break;
            do y = d.read(Q, from); while (!__all_sync(FULL, y != NOBODY));
            if (!d.step(task_of(y), next) && d.me == 0) Q.lost = 1;
            d.put(Q, next, 1);
        }
    } else {                                                             // (all warps a region: the last one that was found)
#pragma unroll 1
        for (;;) {
            __syncthreads();
            int k = Q.tail - 1; long long next[2] = {NOBODY, NOBODY};
            if (k < 0) break;
            const bool on = d.step(task_of(Q.task[k]), next);
            __syncthreads();
            if (tid == 0) { for (long long y : next) if (y != NOBODY) Q.task[k++] = y; if (!on) { Q.lost = 1; k = 0; } Q.tail = k; }
        }
    }
    if (d.seen == 1u) reinterpret_cast<volatile unsigned*>(sT)[0] = 1u;  // (somebody reads it)
}

// Shared memory: the places [R]; the queue's tasks [R], those that wait [R]; the row's `blank` and `wants` [words] each; the arguments
constexpr int net_bytes(int R, int words) { return (int)(sizeof(NetPlace) + 16) * R + 8 * ((words + 1) & ~1) + sizeof(NetArgs) + 32; }
template <int P, int F, int T> __global__ void __launch_bounds__(NT) pf_net_kernel(const NetArgs A) {                       // CTA: a sample
    extern __shared__ __align__(16) float raw[];
    __shared__ __align__(16) unsigned sT[2][8]; __shared__ int2 sC[2][8]; __shared__ __align__(16) float sM[2 * Racing<P, F, T>::ATONCE][8]; __shared__ NetQueue Q;
    const int tid = threadIdx.x, s = blockIdx.x, words = (A.words + 1) & ~1; const long long* const left = A.left ? A.left + (long)s * (A.R + 1) : nullptr; int many = 0;
    if (left && !(many = (int)__ldg(left))) return;                      // (QUICK left nothing)
    NetPlace* const sP = reinterpret_cast<NetPlace*>(raw); long long* const sQ = reinterpret_cast<long long*>(sP + A.R); long long* const sL = sQ + A.R; unsigned* const sN = reinterpret_cast<unsigned*>(sL + A.R); unsigned* const sW = sN + words;
    NetArgs* const copy = reinterpret_cast<NetArgs*>((reinterpret_cast<unsigned long long>(sW + words) + 15) & ~15ull);
    NetWalk<P, F, T> d(A, sP, sN, sW, tid, s, sT, sC, sM);
    for (int k = tid; k < 3 * A.R; k += NT) reinterpret_cast<int4*>(sP)[k] = __ldg(reinterpret_cast<const int4*>(A.places) + k);
    for (int k = tid; k < A.words; k += NT) { sN[k] = __ldg(A.blank + (long)d.b * A.words + k); sW[k] = __ldg(A.wants + (long)d.b * A.words + k); }
    for (int k = tid; k < A.R; k += NT) sQ[k] = k < many ? __ldg(left + 1 + k) : NOBODY;
    if (tid == 0) { *copy = A; Q.task = sQ; Q.later = sL; Q.head = Q.left = Q.lost = 0; Q.tail = Q.alive = many; }
    if (!left) d.template given<NT>(tid);
    __syncthreads();
    if (!left) {
        if (P == 8 || tid < 32) {
            const long long y = d.start();
            if (tid == 0 && y != NOBODY) { sQ[0] = y; Q.tail = Q.alive = 1; }
        }
        __syncthreads();
        if constexpr (P == 1) d.template quick<F == 2 ? 4 : F == 4 ? 2 : 1>(Q);
        else {
#pragma unroll 1
            for (;;) {                                                   // (all warps a region: the last one that was found)
                __syncthreads();
                int k = Q.tail - 1, j = 0, sets = 0, how = NO_STEP; long long next[2] = {NOBODY, NOBODY}; int2 to = make_int2(0, 0), top[T];
                if (k < 0) break;
                const long long y = sQ[k]; const NetTask t = task_of(y); const NetPlace R = sP[t.r]; float p[F];
                if (R.kind == SUM && d.blank(t.r)) how = d.by_record(R, make_int2(t.r, t.a | t.c << 16), t, p, j, to, sets, top);
                __syncthreads();
                if (tid == 0) { if (how == TOP_STEP) d.lead(to, sets, t, j, next); else sL[Q.left++] = y; for (long long x : next) if (x != NOBODY) sQ[k++] = x; Q.tail = k; }
            }
        }
        __syncthreads();
        many = Q.left;
        for (int k = tid; k < A.R; k += NT) sQ[k] = k < many ? sL[k] : NOBODY;
        __syncthreads();
        if (tid == 0) { Q.head = 0; Q.tail = Q.alive = many; }
        __syncthreads();
    }
    if (many) {
        slow_walk<P, F, T>(*copy, sP, sN, sW, Q, tid, s, sT, sC, sM, d.turn);
        __syncthreads();
        if (Q.lost) for (int k = tid; k < A.n; k += NT) A.picked[(long)s * A.n + k] = (int)NOTHING;                         // (no string: as it is given)
    }
    if (d.seen == 1u) reinterpret_cast<volatile unsigned*>(sT)[0] = 1u;  // (somebody reads it)
}
// (its places; every warp's queue, `blank` and `wants`)
constexpr int quick_bytes(int R, int words) { return (int)sizeof(NetPlace) * R + 8 * WARPS * (R + ((words + 1) & ~1)); }
template <int F, int T> __global__ void __launch_bounds__(NT) pf_net_quick_kernel(const NetArgs A) {                        // CTA: a warp a sample
    extern __shared__ __align__(16) float raw[];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, s = WARPS * blockIdx.x + w, words = (A.words + 1) & ~1;
    NetPlace* const sP = reinterpret_cast<NetPlace*>(raw); long long* const task = reinterpret_cast<long long*>(sP + A.R) + w * A.R; unsigned* const sN = reinterpret_cast<unsigned*>(reinterpret_cast<long long*>(sP + A.R) + WARPS * A.R) + 2 * w * words; unsigned* const sW = sN + words;
    for (int k = tid; k < 3 * A.R; k += NT) reinterpret_cast<int4*>(sP)[k] = __ldg(reinterpret_cast<const int4*>(A.places) + k);
    __syncthreads();
    if (s >= A.samples) return;
    NetWalk<1, F, T> d(A, sP, sN, sW, tid, s, nullptr, nullptr, nullptr);
    for (int k = lane; k < A.words; k += 32) { sN[k] = __ldg(A.blank + (long)d.b * A.words + k); sW[k] = __ldg(A.wants + (long)d.b * A.words + k); }
    d.template given<32>(lane);
    __syncwarp();
    const long long y = d.start();
    if (lane == 0) task[0] = y;
    d.template quick<F == 2 ? 8 : F == 4 ? 4 : 2>(task, y != NOBODY, A.left + (long)s * (A.R + 1));
    if (d.seen == 1u) reinterpret_cast<volatile unsigned*>(sN)[0] = 1u;  // (somebody reads it)
}

// -------------------------------------------------------------------------------------------------

constexpr int PLACES = 1024, QUICK_ROOM = 90 << 10;                      // the most regions of a circuit: their places are in shared memory; the bytes of it that QUICK's CTAs may take
struct NetKernels { void (*walk)(NetArgs) = nullptr; void (*quick)(NetArgs) = nullptr; int bytes = 0; };
// NET and QUICK for sums of so many inputs at most (none: more than they take), and a record's bytes
inline NetKernels net_kernels(int K) {
    auto of = [](auto walk, void (*quick)(NetArgs), int rows, int most) { return NetKernels{walk, quick, (HEAD_OF + 4 * rows * most + 127) & ~127}; };
    if (K <= 64) return of(pf_net_kernel<1, 2, 3>, pf_net_quick_kernel<2, 3>, 4, 64);
    if (K <= 128) return of(pf_net_kernel<1, 4, 3>, pf_net_quick_kernel<4, 3>, 4, 128);
    if (K <= 256) return of(pf_net_kernel<1, 8, 3>, pf_net_quick_kernel<8, 3>, 4, 256);
    if (K <= 1024) return of(pf_net_kernel<8, 4, 1>, nullptr, 2, 1024);
    if (K <= 2048) return of(pf_net_kernel<8, 8, 1>, nullptr, 2, 2048);
    if (K <= 4096) return of(pf_net_kernel<8, 16, 1>, nullptr, 2, 4096);
    return {};
}
struct NetDrawer : Drawer {
    torch::Tensor places;                                                // (`NetArgs::places`)
    static inline double QUICK_FROM = 1.;                                // QUICK: for more samples than so many times the SMs
};
Drawer& Sweep::drawing() { if (!drawer) drawer = std::make_shared<NetDrawer>(); return *drawer; }

std::optional<torch::Tensor> Regions::draw(const torch::Tensor& data, const torch::Tensor& missing, const torch::Tensor& wanted, int64_t each, uint64_t key, int64_t mask) {
    const int n = c->n, R0 = net->regions.size(), D = k->D; const int64_t B = data.size(0); const Chain& h = *c; int most = 4;
    for (const Net::Region& g : net->regions) if (g.kind == SUM) most = std::max(most, g.C);
    const NetKernels kernels = net_kernels(most); const DrawnRows r(missing, wanted, B, n);
    RegionsQuestion q(*this); q.drawn = r.wants;
    if (!kernels.walk || R0 > PLACES || !q.read(data, missing, torch::Tensor())) return std::nullopt;
    q.reach(); q.plan();
    c10::cuda::CUDAGuard guard(theta.device());
    if (!q.measure() || !q.small_enough()) return std::nullopt;
    q.allocate();
    if (!q.works.empty()) {
        if (!q.divide()) return std::nullopt;
        q.write_steps(q.members);
        int64_t hold = 0; const int64_t ints = q.walks_told(hold);
        words.resize(ints); q.walks_write(words.data());
        q.block = torch::empty({ints}, f32()); int* const there = reinterpret_cast<int*>(q.block.data_ptr<float>());
        TORCH_CHECK(cudaMemcpyAsync(there, words.data(), 4 * ints, cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream()) == cudaSuccess, "a circuit's tables");
        launched.clear(); SweepArgs S{}; S.told = there; S.K = q.K; S.W = q.W; S.blocks = q.blocks;
        q.walks_launch(S);
    }
    NetDrawer& d = static_cast<NetDrawer&>(drawing()); const auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(d.tokens.ptr, "a draw: the tokens of the automaton's classes");
    if (!d.pool.defined()) {
        std::vector<NetPlace> all(R0); double pairs = 0;
        for (int i = 0; i < R0; i++) {
            const RegionT& g = net->told[i]; NetPlace& p = all[i];
            p = {by_node[i], g.kind == SUM ? g.C : g.N, g.up0, g.ups, g.next, (short)g.i, (short)g.j, (short)g.kind, (short)g.var, 0, 0, 0, 0, 0};
            if (g.kind == SUM) pairs += k->pairs[i];
#if PJ_GATED
            const GateT& a = gated[i]; p.open = a.open; p.grid = a.grid; p.lgn = a.lgn; p.lgc = a.lgc; p.on = a.on;
#endif
        }
        d.places = torch::empty({(int64_t)(sizeof(NetPlace) * R0)}, theta.options().dtype(torch::kByte));
        TORCH_CHECK(cudaMemcpyAsync(d.places.data_ptr(), all.data(), sizeof(NetPlace) * R0, cudaMemcpyHostToDevice, stream) == cudaSuccess, "a circuit's places");
        int bits = 4; while (1 << bits < 2 * pairs && (int64_t)kernels.bytes << (bits + 1) <= Drawer::BYTES) bits++;                                        // (two places a pair of columns that is joined, or fewer)
        d.stride = kernels.bytes; d.shift = 32 - bits; d.pool = torch::empty({(int64_t)kernels.bytes << bits}, theta.options().dtype(torch::kByte)); d.clear(0, 1ll << bits);
    }
    const int64_t samples = B * each; const bool quick = kernels.quick && samples > NetDrawer::QUICK_FROM * at::cuda::getDeviceProperties(theta.device().index())->multiProcessorCount && quick_bytes(R0, q.words) <= QUICK_ROOM; const int W1 = q.words; int first1 = n, last1 = -1; const std::vector<int> x = r.told(q.x);
    std::vector<DrawMore> more(n, DrawMore{}); std::vector<unsigned> wants(B * W1, 0), blank(B * W1, 0); std::vector<int> to(n + 1, 0);
    for (int64_t b = 0; b < B; b++) {
        for (int l = 0; l < n; l++) { const bool on = x[b * n + l] == -2; to[l + 1] = to[l] + on; if (on) { first1 = std::min(first1, l); last1 = std::max(last1, l); } }
        for (int i = 0; i < R0; i++) if (to[net->told[i].j] > to[net->told[i].i]) wants[b * W1 + (i >> 5)] |= 1u << (i & 31);
        std::copy_n(q.nothing.data() + 2 * b * W1, W1, blank.data() + b * W1);
    }
    for (int l = first1; l <= last1; l++) { const Level& v = h.levels[l]; more[l].probs = rd<float>(probs[v.layer]) + v.at; more[l].step = v.step; d.tell(more[l], group[l]); }
    const torch::Tensor out = torch::empty({samples, (int64_t)n}, f32().dtype(torch::kLong));
    int64_t used = 0;
    auto take = [&](int64_t bytes) { const int64_t at = used; used += (bytes + 63) & ~63ll; return at; };
    const int64_t a_more = take(sizeof(DrawMore) * n), a_blank = take(4 * B * W1), a_wants = take(4 * B * W1), a_live = take(8 * B * (n + 1) * D), a_x = take(4 * B * n), told = used, a_picked = take(4 * samples * n), a_left = take(quick ? 8 * samples * (R0 + 1) : 0);
    words.resize(told / 4); char* const w = reinterpret_cast<char*>(words.data());
    std::memcpy(w + a_more, more.data(), sizeof(DrawMore) * n); std::memcpy(w + a_blank, blank.data(), 4 * B * W1); std::memcpy(w + a_wants, wants.data(), 4 * B * W1); std::memcpy(w + a_x, x.data(), 4 * B * n);
    for (int64_t b = 0; b < B; b++) for (int l = 0; l <= n; l++) std::copy_n(q.columns(l, b).begin(), D, reinterpret_cast<uint64_t*>(w + a_live) + (b * (n + 1) + l) * D);
    const torch::Tensor block = torch::empty({used}, f32().dtype(torch::kByte)); char* const at = static_cast<char*>(block.data_ptr());
    TORCH_CHECK(cudaMemcpyAsync(at, w, told, cudaMemcpyHostToDevice, stream) == cudaSuccess, "a draw's tables");
    int* const picked = reinterpret_cast<int*>(at + a_picked); long long* const strings = reinterpret_cast<long long*>(out.data_ptr<int64_t>());
    NetArgs A{static_cast<const NetPlace*>(d.places.const_data_ptr()), reinterpret_cast<const Source*>(k->d_sources.const_data_ptr()), reinterpret_cast<const Word*>(k->d_bits.const_data_ptr()), reinterpret_cast<const Word*>(blocks.const_data_ptr()),
                   values.const_data_ptr<float>(), rd<int>(k->d_set_first), rd<int>(k->d_sets), reinterpret_cast<const unsigned*>(at + a_blank), reinterpret_cast<const unsigned*>(at + a_wants), reinterpret_cast<const Word*>(at + a_live),
                   reinterpret_cast<const int*>(at + a_x), static_cast<char*>(d.pool.data_ptr()), picked, strings, rd<float>(weights), q.apart ? (long long)weights.size(1) : 0, key, mask, nullptr,
                   n, R0, (int)B, q.W, D, k->stride(), W1, (int)samples, (int)each, d.stride, d.shift, net->root};
    if (quick) { A.left = reinterpret_cast<long long*>(at + a_left); launch(kernels.quick, quick_bytes(R0, W1), dim3((samples + WARPS - 1) / WARPS), A); }
    launch(kernels.walk, net_bytes(R0, W1), dim3(samples), A);
    const int many = std::max(last1 - first1 + 1, 0);
    if (many) d.choose(samples * many, TokenArgs{{}, nullptr, reinterpret_cast<const DrawMore*>(at + a_more), reinterpret_cast<const int*>(at + a_x), picked, strings, key, n, (int)samples, (int)each, first1, many}, f32());
    q.keep_regions();
    return out;
}

}  // namespace

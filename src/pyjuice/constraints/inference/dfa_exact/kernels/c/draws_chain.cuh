// DRAWING strings of a plain chain (`draws.cuh`): the walk.
//
// A sample goes from its first missing variable to the right. At variable l it is at latent i of the variable before and at column q of the automaton; its latent j, and the next column c with the set
// of classes that leads there, come with
//
//   theta[l][i][j]  mass[set][j]  below[l + 1][c][j]
//
// -- of the sum's parameters one row, whatever the latents. All that come to a column read the same of the other two, so the first one there leaves a RECORD of them: a row of numbers by latent for each of
// its likeliest edges, and one for all others together. By it a step is one round trip to memory, and one more where the others have it.
//
//   RECORDS  those of all columns of some levels at once, a warp (a CTA) each, where a call comes to several levels that have none yet and the columns are few enough: a walk that makes its own waits for one
//           after the other
//   QUICK    WALK as far as the records tell the steps, of more samples than are under way at once by the kernel that makes steps too: that one's registers are so many that an SM has room for one CTA of it. It
//           goes on where QUICK left a sample
//   WALK    a warp a sample (a CTA, of more latents than one can have): from latent to latent. A thread has some latents; the sums of what they weigh, each over a waiting time of its own, race for the
//           sample, then the winner's own numbers for its latent and its edge. The records are written once, a word at a time, over NOTHING: what a step reads of one that is still being written is some
//           of these, and it makes its numbers itself
//
// Where something of a sample's own stands behind the variable (evidence after it), or its token is given, a step makes its numbers itself too.
//
// GATED: the sum's row is weighed by the sample's gates as it is read. A record has none of them in it, but what stands below: under gates of their own every row of the evidence has records of its own.
#pragma once
#include "draws.cuh"

namespace {

// A level, or its variable, as every step reads it: the sum's parameters [nodes][N]; the number of its first column among those of all levels. GATED: the first row's gates of the sum, relative to the largest of their node's, log2 [nodes'
// gates][grid] (none: it has none), log2 of the nodes, and of the children, that one is for
#if PJ_GATED
struct DrawLevel { const float* theta; int N, base; const float* open; int grid; short lgn, lgc; };
#else
struct DrawLevel { const float* theta; int N, base; };
#endif
constexpr int LEVEL = sizeof(DrawLevel) / 16;                            // (int4 of it)
// A row of the evidence: log2 of what stands above its first missing variable's latents; this one, the last one wanted; its column (-1: no string goes on); before which variable its steps are its own
struct DrawRow { const float* start; int from, to, column, own; long long pad; };
// ... at one of these: its token (-1: missing) and that one's sign; what is below the next level: the columns it is there for, the first float of these, one after another (-1: with nothing observed)
// (COLUMNS_MANY: where their list begins among `lists`, and how many they are, -1: every one)
struct DrawOwn { long long at; unsigned long long there[WORDS]; int token, sign; };
static_assert(sizeof(DrawLevel) == (GATED ? 32 : 16) && sizeof(DrawRow) == 32 && sizeof(DrawOwn) == 48);

struct DrawArgs {
    const DrawLevel* levels; const DrawMore* more; const DrawRow* rows; const DrawOwn* own; const int* x;                 // x [rows][n]: a token, -1: missing, -2: to be drawn
    char* pool; int* picked; long long* out;                              // the records; [samples][n]: the latent | the set << 16 (NOTHING: none); the strings [samples][n]
    int4* stops;                                                          // where QUICK left each {its next variable, the column there, the latent before (-1: that is the first one)} (none: from the start)
    const int* first; const int* edges; const int* next; const unsigned short* sets; const int2* marks; const int* list; const short* jump; const unsigned* member; const unsigned short* lists; const float* values;
    unsigned long long key; long long mask;                              // what stands for a missing token
    int n, samples, each, stride, shift, signs, W, words;                // each: samples a row; shift: of a column's number, hashed (0: it is its record's); words: of a class set's signs, bits (COLUMNS_MANY)
    long long gates_apart, below_apart; int columns, K;                  // GATED: how far on the next row's gates are, and what is below, floats; the columns of all levels (each 0: they are all rows')
    long long mass_apart; const float* given;                            // EVIDENCE: .. and the masses of its variables' sets; what observed tokens weigh, log2 [..][K] (`DrawOwn::token` says which of these)
};

// An automaton by the columns of its boundaries, few (`sweep.cuh`) or many (`wide.cuh`), or by its states (`far.cuh`)
enum Moves { FEW_COLUMNS, COLUMNS_MANY, STATES };
// P: the warps of a sample, 1 or 8; F: floats of a row a thread; T: a record's likeliest edges; BY: what the automaton is told by (`Moves`)
template <int T> struct Told { int latent; int2 at, top[T]; };             // of a step: its latent (-1: not known yet), the column's steps {the first, how many}, the likeliest of these
template <int P, int F, int T, int BY> struct Drawing;
// The step from column q of level l that its record does not tell all of, whose sum's row is at `theta` (none: the first one, what stands above it): {the column it leads to (-1: no string goes on), its latent, `turn`}. A function
// of its own: what it needs is not kept from the steps that the records tell. (A: a copy in shared memory. The address of a kernel's own argument, handed on, ptxas 13.1 takes for one on the stack: illegal reads)
template <int P, int F, int T, int BY> __device__ __noinline__ int3 slow_step(const DrawArgs& A, const DrawLevel* sL, int tid, int s, unsigned (*sT)[8], int2 (*sC)[8], float (*sM)[8], int l, int q, const float* theta, Told<T> x, int turn);
template <int P, int F, int T, int BY> struct Drawing : Racing<P, F, T> {
    using Base = Racing<P, F, T>; using Base::ME; using Base::ROWS; using Base::ALL; using Base::ROW; using Base::ATONCE; using Base::AHEAD; using Base::me; using Base::lane; using Base::w; using Base::turn; using Base::fence;
    using Base::latent; using Base::in; using Base::row; using Base::most_of; using Base::most_of_ints; using Base::win; using Base::choose; using Base::pick; using Base::agreed; using Base::get; using Base::sT; using Base::sC; using Base::sM;
    const DrawArgs& A; const DrawLevel* const sL; const int s;
    __device__ __forceinline__ Drawing(const DrawArgs& A, const DrawLevel* sL, int tid, int s, unsigned (*sT)[8], int2 (*sC)[8], float (*sM)[8]) : Base(tid, sT, sC, sM), A(A), sL(sL), s(s) {}
    __device__ __forceinline__ uint4 random(int l, int kind) const { return philox4(A.key, (unsigned)s, (unsigned)l << 8 | (unsigned)me, (unsigned)kind); }
    // (the thread that wrote NOTHING there: a place's writes are in order then)
    __device__ __forceinline__ void tell(int l, int j, int set) const { if (me == (l & (ME - 1))) A.picked[(long)s * A.n + l] = j | (int)((unsigned)set << 16); }

    // GATED: the row of the evidence that the sample is of; log2 of the gates by which it reads the sum's row at `theta`, of the thread's latents
    __device__ __forceinline__ int own_of() const { return GATED ? s / A.each : 0; }
    __device__ __forceinline__ void gates(const DrawLevel& L, const float* theta, float (&g)[F]) const {
#if PJ_GATED
        const float* const mine = L.open + own_of() * A.gates_apart + (long)((int)((theta - L.theta) / L.N) >> L.lgn) * L.grid;
#pragma unroll
        for (int k = 0; k < F; k++) g[k] = L.open ? get(mine + ((in(k, L.N) ? latent(k) : 0) >> L.lgc)) : 0.f;
#endif
    }

    // ---- by a record
    // that of column q of a level
    __device__ __forceinline__ unsigned number(const DrawLevel& L, int q) const { return L.base + q + (GATED ? own_of() * A.columns : 0); }
    __device__ __forceinline__ char* record(unsigned g) const { return A.pool + (size_t)(A.shift ? g * 0x9E3779B1u >> A.shift : g) * A.stride; }
    // How the step from column q of level l goes, whose sum's row for the sample's latent is at `theta` (GIVEN: t, already): TOP_STEP, to {next column, set} `to`, its latent got.x; OTHER_STEP, by one of the steps `at` {the
    // first, how many} that are none of `top`; NO_STEP: some of the record is not there, or its numbers are too small beside this latent's
    template <bool GIVEN> __device__ __forceinline__ int by_record(const DrawLevel& L, int l, const float* theta, float (&t)[F], int q, int2& to, Told<T>& x) {
        const unsigned g = number(L, q); const char* const rec = record(g); float m[ROWS][F], open[F]; int2 got; int2 (&top)[T] = x.top; x.latent = -1;
        if (!GIVEN) { row(theta, L.N, t); if constexpr (GATED) gates(L, theta, open); }
#pragma unroll
        for (int r = 0; r < ROWS; r++) row(reinterpret_cast<const float*>(rec + HEAD_OF + r * ROW), ALL, m[r]);
        const int2 h = *reinterpret_cast<const int2*>(rec);
#pragma unroll
        for (int r = 0; r < T; r++) top[r] = reinterpret_cast<const int2*>(rec)[1 + r];
        fence();
        const uint4 u = random(l, 0); const float hurry = hurry_of(u.x), v = uniform_of(u.y);
        fence();
        if constexpr (GATED && !GIVEN) {
#pragma unroll
            for (int k = 0; k < F; k++) t[k] *= ex2(open[k]); }
        // (Whether it is all there the threads must find together: another sample may be writing it, and what one of them reads another does not yet. What is not there makes the largest of their numbers NaN)
        bool whole = h.x == (int)g & h.y != -1;
#pragma unroll
        for (int r = 0; r < T; r++) whole &= top[r].x != -1;
        const unsigned best = choose(t, m, whole ? hurry : __int_as_float(0x7fffffff), v, got);
        if (__builtin_expect(best - LEAST >= MOST - LEAST, 0)) return NO_STEP;
        x.latent = got.x; x.at = make_int2(h.y, (unsigned)top[0].y >> 16);
        return pick(got.y, top, to);
    }

    // ---- by the automaton
    __device__ __forceinline__ DrawMore more(int l) const {
        DrawMore M; const int4* const p = reinterpret_cast<const int4*>(sL + A.n + 1) + MORE * l;          // (`tables`)
#pragma unroll
        for (int i = 0; i < MORE; i++) reinterpret_cast<int4*>(&M)[i] = p[i];
        return M;
    }
    // the steps of column q: {the first, how many}
    __device__ __forceinline__ int2 steps(const DrawMore& M, int q) const {
        const int* const p = A.first + (BY == STATES ? get(A.list + M.first + q) : M.first + q); const int a = get(p), b = get(p + 1);
        return make_int2(a, b - a);
    }
    // steps e (-1: none): {the row of its next column below the next level (-1: none that counts), its set}, each word of all in one round trip
    __device__ __forceinline__ void edges(const DrawMore& M, const int (&e)[AHEAD], const DrawOwn* o, int2 (&to)[AHEAD]) {
        int x[AHEAD];
        if constexpr (BY == STATES) {
            int2 m[AHEAD];
#pragma unroll
            for (int a = 0; a < AHEAD; a++) { x[a] = get(A.next + max(e[a], 0)); to[a].y = get(A.sets + max(e[a], 0)); }
            fence();
#pragma unroll
            for (int a = 0; a < AHEAD; a++) m[a] = get(A.marks + M.marks + (x[a] >> 5));
            fence();
#pragma unroll
            for (int a = 0; a < AHEAD; a++) { const unsigned bit = x[a] & 31; to[a].x = (unsigned)m[a].x >> bit & 1u ? M.last ? 0 : m[a].y + __popc((unsigned)m[a].x & ((1u << bit) - 1u)) : -1; }
        } else {
#pragma unroll
            for (int a = 0; a < AHEAD; a++) x[a] = get(A.edges + max(e[a], 0));
            fence();
#pragma unroll
            for (int a = 0; a < AHEAD; a++) to[a] = make_int2(x[a] >> 16, x[a] & 0xffff);
        }
#pragma unroll
        for (int a = 0; a < AHEAD; a++) { if (o && o->at >= 0) to[a].x = own_row(*o, to[a].x); if (e[a] < 0) to[a].x = -1; }
    }
    // ... of its own: the row of column `to` among those that are there
    __device__ __forceinline__ int own_row(const DrawOwn& o, int to) const {
        if constexpr (BY == COLUMNS_MANY) {
            const int many = (int)o.there[1]; if (many < 0 || to < 0) return to;
            const unsigned short* const list = A.lists + o.there[0]; int lo = 0;
            for (int left = many; left > 0;) { const int half = left >> 1; if (get(list + lo + half) < to) { lo += half + 1; left -= half + 1; } else left = half; }
            return lo < many && get(list + lo) == to ? lo : -1;
        }
        if (to < 0) return -1;
        int before = 0;
#pragma unroll
        for (int k = 0; k < WORDS; k++) before += k < to >> 6 ? __popcll(o.there[k]) : k == to >> 6 ? __popcll(o.there[k] & ((1ull << (to & 63)) - 1ull)) : 0;
        return o.there[to >> 6] >> (to & 63) & 1ull ? before : -1;
    }
    // ... and the column of a row (another's rows are its columns)
    __device__ __forceinline__ int own_column(const DrawOwn& o, int row) const {
        if constexpr (BY == COLUMNS_MANY) return (int)o.there[1] < 0 ? row : get(A.lists + o.there[0] + row);
        for (int k = 0, before = 0; k < WORDS; k++) {
            unsigned long long x = o.there[k]; const int many = __popcll(x);
            if (row < before + many) { for (int i = before; i < row; i++) x &= x - 1; return 64 * k + __ffsll((long long)x) - 1; }
            before += many;
        }
        return 0;
    }
    // the column that a given token leads to from column q (-1: none)
    __device__ __forceinline__ int led(const DrawMore& M, const DrawOwn& o, int l, int q) {
        if constexpr (BY == COLUMNS_MANY) {                              // (that of the one step whose set has its sign)
            const int2 at = steps(M, q); int to = -1;
            for (int e = me; e - me < at.y; e += ME) {
                const int x = e < at.y ? get(A.edges + at.x + e) : 0; const bool here = e < at.y && get(A.member + (long)(x & 0xffff) * A.words + (o.sign >> 5)) >> (o.sign & 31) & 1u;
                to = max(to, here ? x >> 16 : -1);
            }
            return most_of_ints(to);
        } else return get(A.jump + ((long)l * A.signs + o.sign) * A.W + q);
    }
    // what is below the next level, a column after another; none: 0 everywhere
    __device__ __forceinline__ const float* mass(const DrawMore& M) const { return GATED ? M.mass + own_of() * A.mass_apart : M.mass; }
    __device__ __forceinline__ const float* below(const DrawMore& M, const DrawOwn* o) const { return o && o->at >= 0 ? A.values + o->at : GATED && M.below ? M.below + own_of() * A.below_apart : M.below; }

    // log2 of what steps `to` weigh with each of the thread's latents, times 2^lt (`o` has a token: the one step by its own probability, in place of its set's)
    __device__ __forceinline__ void weigh(const DrawLevel& L, const DrawMore& M, const int2 (&to)[ATONCE], const DrawOwn* o, const float (&lt)[F], float (&y)[ATONCE][F]) {
        const float* const b = below(M, o); const bool given = o && o->token >= 0; float z[ATONCE][F]; bool some = false;
#pragma unroll
        for (int c = 0; c < ATONCE; c++) some |= to[c].x >= 0;
        if (some) {                                                      // (one that does not count reads the first row, which is there as another one's or before it)
            if (given) {
#pragma unroll
                for (int c = 0; c < ATONCE; c++) {
#pragma unroll
                    for (int k = 0; k < F; k++) y[c][k] = c ? 0.f : GATED && A.given ? get(A.given + (long)o->token * A.K + (in(k, L.N) ? latent(k) : 0)) : get(M.probs + (in(k, L.N) ? latent(k) : 0) * M.step + o->token); }
            } else {
#pragma unroll
                for (int c = 0; c < ATONCE; c++) row(mass(M) + (long)to[c].y * L.N, L.N, y[c]); }
            if (b) {
#pragma unroll
                for (int c = 0; c < ATONCE; c++) row(b + (long)max(to[c].x, 0) * M.stride, L.N, z[c]);
            } else {
#pragma unroll
                for (int c = 0; c < ATONCE; c++) {
#pragma unroll
                    for (int k = 0; k < F; k++) z[c][k] = 0.f; } }
            fence();
        }
#pragma unroll
        for (int c = 0; c < ATONCE; c++) {
#pragma unroll
            for (int k = 0; k < F; k++) y[c][k] = to[c].x < 0 || !in(k, L.N) ? NEG : (given && !(GATED && A.given) ? logp(y[c][k]) : y[c][k]) + z[c][k] + lt[k]; }
    }

    // One of the steps that are none of `top`, by latent j's own numbers: {next row, set}
    __device__ __forceinline__ int2 other(int l, int j, int first, int many, const int2 (&top)[T], const DrawOwn* o) {
        const DrawMore M = more(l); const int N = sL[l].N; const float* const b = below(M, o); float best = NEG; int2 to = make_int2(-1, 0);
#pragma unroll 1
        for (int from = 0, round = 1; from < many; from += ME * AHEAD, round++) {
            int e[AHEAD]; int2 x[AHEAD], one = make_int2(-1, 0); float y[AHEAD], z[AHEAD], key = NEG;
#pragma unroll
            for (int a = 0; a < AHEAD; a++) { const int k = from + me + ME * a; e[a] = k < many ? first + k : -1; }
            edges(M, e, o, x);
#pragma unroll
            for (int a = 0; a < AHEAD; a++) {
#pragma unroll
                for (int r = 0; r < T; r++) x[a].x = x[a].x == top[r].x && x[a].y == (top[r].y & 0xffff) ? -1 : x[a].x;               // (past the last variable several lead to one column)
                y[a] = get(mass(M) + (long)x[a].y * N + j); z[a] = b ? *(b + (long)max(x[a].x, 0) * M.stride + j) : 0.f;
            }
            fence();
            const uint4 u = random(l, round); const unsigned some[AHEAD] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int a = 0; a < AHEAD; a++) {                            // (the largest log less that of its waiting time)
                const float k = x[a].x < 0 ? NEG : y[a] + z[a] + lg(hurry_of(some[a]));
                one = k > key ? x[a] : one; key = fmaxf(key, k);
            }
            const float most = most_of(key);
            if (!(most > best)) continue;
            best = most; win(ex2(key - most), one, to);
        }
        return to;
    }

    // The numbers of column q of level l, relative to the largest: a row for each of its T likeliest steps, one for the others, each times 2^lt; false: it has none. Steps come in any order: what is there of those
    // before is made smaller when a larger one comes
    __device__ __forceinline__ bool make(const DrawLevel& L, const DrawMore& M, int2 at, const float (&lt)[F], float (&m)[ROWS][F], int2 (&top)[T], const DrawOwn* o) {
        const bool given = o && o->token >= 0; float best[T], scale; this->nothing(best, scale, m, top);
#pragma unroll 1
        for (int from = 0; from < at.y; from += 32 * AHEAD) {
            int e[AHEAD]; int2 ahead[AHEAD];
#pragma unroll
            for (int a = 0; a < AHEAD; a++) { const int k = from + lane + 32 * a; e[a] = k < at.y ? at.x + k : -1; }
            if (given) {                                                 // (one step: where the token leads)
#pragma unroll
                for (int a = 0; a < AHEAD; a++) ahead[a] = make_int2(a == 0 && lane == 0 ? at.x : -1, 0);
            } else edges(M, e, o, ahead);
#pragma unroll 1
            for (int i = 0; i < min(32 * AHEAD, at.y - from); i += ATONCE) {
                int2 mine = ahead[0], to[ATONCE]; float y[ATONCE][F];
#pragma unroll
                for (int a = 1; a < AHEAD; a++) { mine.x = i >> 5 == a ? ahead[a].x : mine.x; mine.y = i >> 5 == a ? ahead[a].y : mine.y; }
#pragma unroll
                for (int c = 0; c < ATONCE; c++) to[c] = make_int2(__shfl_sync(FULL, mine.x, (i + c) & 31), __shfl_sync(FULL, mine.y, (i + c) & 31));
                weigh(L, M, to, o, lt, y);
                this->add(y, to, best, scale, m, top);
            }
        }
        return scale > NEG;
    }

    // column g's record: whether it is this sample's to write (thread 0 knows; nobody else has begun it, nor another column's in its place)
    __device__ __forceinline__ bool claim(unsigned g) const { return me == 0 && atomicCAS(reinterpret_cast<int*>(record(g)), -1, (int)g) == -1; }
    // ... all but its number
    __device__ __forceinline__ void write(unsigned g, int2 at, const float (&m)[ROWS][F], const int2 (&top)[T]) const {
        char* const rec = record(g);
        this->rows_to(rec, m);
        if (me == 0) {
            reinterpret_cast<int*>(rec)[1] = at.x;
#pragma unroll
            for (int r = 0; r < T; r++) reinterpret_cast<int2*>(rec)[1 + r] = make_int2(top[r].x, top[r].y | (r ? 0 : at.y << 16));
        }
    }
    // RECORDS: that of column q of level l (every column has a place of its own there, and whoever writes it writes the same)
    __device__ __forceinline__ void write_all(int l, int q) {
        const DrawLevel L = sL[l]; const DrawMore M = more(l); const int2 at = steps(M, q); const int g = number(L, q); float m[ROWS][F], lt[F]; int2 top[T];
#pragma unroll
        for (int k = 0; k < F; k++) lt[k] = 0.f;
        const bool some = make(L, M, at, lt, m, top, nullptr);
        if (some) write(g, at, m, top);
        // (Nothing has cleared it, and where nothing goes on both words say so: a sample can come there all the same, no string being possible. It claims the first and writes no other, and the next one is not to take what lies there for a record)
        if (me == 0) *reinterpret_cast<int2*>(record(g)) = some ? make_int2(g, at.x) : make_int2((int)NOTHING, (int)NOTHING);
    }

    // ... made here (o: what is the sample's own, if something is; to: a row of what is below); NO_STEP: nothing goes on from there
    __device__ __forceinline__ int by_hand(const DrawLevel& L, int l, const float* theta, bool given, float (&t)[F], const float (&start)[F], int q, bool owns, int b, DrawOwn& own, const DrawOwn*& o, int2& got, int2& to, int2& at, int2 (&top)[T]) {
        const DrawMore M = more(l); const unsigned g = number(L, q); const bool mine = !owns && claim(g);                       // (known when it is made)
        if (owns) {
            const int4* const p = reinterpret_cast<const int4*>(A.own + (long)b * A.n + l);
#pragma unroll
            for (int i = 0; i < 3; i++) reinterpret_cast<int4*>(&own)[i] = get(p + i);
            o = &own;
        }
        if (o && o->token >= 0) {                                        // (one step: where the token leads)
            const int c = led(M, *o, l, q);
            at = make_int2(c < 0 ? -1 : o->at >= 0 ? own_row(*o, c) : c, 1);
        } else at = steps(M, q);
        float open[F];
        if (!given) { row(theta, L.N, t); if constexpr (GATED) gates(L, theta, open); }
        float m[ROWS][F], lt[F], with[F]; const uint4 u = random(l, 0); const float hurry = hurry_of(u.x), v = uniform_of(u.y);
#pragma unroll
        for (int k = 0; k < F; k++) { lt[k] = 0.f; with[k] = GATED && !given ? t[k] * ex2(open[k]) : t[k]; }
#pragma unroll 1
        for (bool logs = false;; logs = true) {
            if (!make(L, M, at, lt, m, top, o)) return NO_STEP;
            if (!o && !logs && agreed(mine)) write(g, at, m, top);
            const unsigned best = choose(with, m, hurry, v, got);
            if (logs ? best - 32u < MOST - 32u : best - LEAST < MOST - LEAST) break;
            if (logs) return NO_STEP;
#pragma unroll
            for (int k = 0; k < F; k++) { lt[k] = given ? start[k] : GATED ? logp(t[k]) + open[k] : logp(t[k]); with[k] = 1.f; }              // (too small beside this latent's parameters: with these, in logs)
        }
        return pick(got.y, top, to);
    }

    // the first step's: what stands above the variable, 2^start of it relative to the largest; false: nothing does
    __device__ __forceinline__ bool above(const DrawRow& R, int N, float (&start)[F], float (&t)[F]) {
        float x = NEG;
        row(R.start, N, start);
#pragma unroll
        for (int k = 0; k < F; k++) { start[k] = in(k, N) ? start[k] : NEG; x = fmaxf(x, start[k]); }
        x = most_of(x);
#pragma unroll
        for (int k = 0; k < F; k++) { start[k] -= x; t[k] = ex2(start[k]); }
        return x > NEG;
    }
    __device__ __forceinline__ DrawRow evidence() const {
        DrawRow R; const int4* const p = reinterpret_cast<const int4*>(A.rows + s / A.each); const int4 x = get(p), y = get(p + 1);
        reinterpret_cast<int4*>(&R)[0] = x; reinterpret_cast<int4*>(&R)[1] = y; return R;
    }

    template <bool QUICK> __device__ __forceinline__ void run(const DrawArgs& copy, int tid) {
        const DrawRow R = evidence(); int l = R.from, q = R.column, how = NO_STEP; float t[F]; const float* theta = nullptr; int2 to; Told<T> x; x.latent = -1;
        if (!QUICK && A.stops) {
            const int4 z = get(A.stops + s); l = z.x; q = z.y;
            if (l > R.to) return;
            if (z.z >= 0) theta = sL[l].theta + (long)z.z * sL[l].N;
        } else {                                                         // the string as it is given
            const int* const given = A.x + (long)(s / A.each) * A.n; bool some = R.column >= 0 && R.from <= R.to;
            for (int k = me; k < A.n; k += ME) { const int v = get(given + k); A.out[(long)s * A.n + k] = v >= 0 ? v : A.mask; A.picked[(long)s * A.n + k] = (int)NOTHING; }
            if (some) { float start[F]; some = above(R, sL[l].N, start, t); }
            if (!some) { stop<QUICK>(R.to + 1, 0, 0); return; }
            if (l >= R.own) how = by_record<true>(sL[l], l, nullptr, t, q, to, x);
        }
#pragma unroll 1
        for (;;) {
            if (QUICK && how == OTHER_STEP) { to = other(l, x.latent, x.at.x, x.at.y, x.top, nullptr); how = to.x < 0 ? NO_STEP : TOP_STEP; }
            int j = x.latent;
            if (how == TOP_STEP) { tell(l, j, to.y & 0xffff); q = to.x; }
            else if constexpr (QUICK) { stop<QUICK>(l, q, theta ? (int)((theta - sL[l].theta) / sL[l].N) : -1); return; }
            else {
                const int3 got = slow_step<P, F, T, BY>(copy, sL, tid, s, sT, sC, sM, l, q, theta, x, turn);
                q = got.x; j = got.y; turn = got.z;
                if (q < 0) break;
            }
            if (++l > R.to) { stop<QUICK>(l, 0, 0); return; }
            DrawLevel L = sL[l]; theta = L.theta + (long)j * L.N; how = NO_STEP; x.latent = -1;
            if (l < R.own) continue;
#pragma unroll 1
            for (;;) {
                const DrawLevel N = sL[l + 1];
                how = by_record<false>(L, l, theta, t, q, to, x);
                if (how != TOP_STEP || l == R.to) break;
                tell(l, x.latent, to.y & 0xffff); q = to.x; l++; L = N; theta = N.theta + (long)x.latent * N.N;
            }
        }
        for (int k = me; k < A.n; k += ME) A.picked[(long)s * A.n + k] = (int)NOTHING;                                          // (no string: as it is given)
    }
    template <bool QUICK> __device__ __forceinline__ void stop(int l, int q, int j) const { if (QUICK && me == 0) A.stops[s] = make_int4(l, q, j, 0); }
};

template <int P, int F, int T, int BY> __device__ __noinline__ int3 slow_step(const DrawArgs& A, const DrawLevel* sL, int tid, int s, unsigned (*sT)[8], int2 (*sC)[8], float (*sM)[8], int l, int q, const float* theta, Told<T> x, int turn) {
    Drawing<P, F, T, BY> d(A, sL, tid, s, sT, sC, sM); d.turn = turn;
    DrawOwn own; const DrawOwn* o = nullptr; int how = OTHER_STEP; int2 to = make_int2(-1, 0);
    if (x.latent < 0) {
        const DrawRow R = d.evidence(); const DrawLevel L = sL[l]; float t[F], start[F]; int2 got = make_int2(-1, 0);
        if (!theta) d.above(R, L.N, start, t);
        how = d.by_hand(L, l, theta, !theta, t, start, q, l < R.own, s / A.each, own, o, got, to, x.at, x.top); x.latent = got.x;
    }
    if (how == OTHER_STEP) to = d.other(l, x.latent, x.at.x, x.at.y, x.top, o);
    if (how == NO_STEP) to.x = -1;
    if (to.x >= 0 && (!o || o->token < 0)) d.tell(l, x.latent, to.y & 0xffff);
    if (to.x >= 0 && o && o->at >= 0) to.x = d.own_column(*o, to.x);
    keep(d.seen);
    return make_int3(to.x, x.latent, d.turn);
}

// the levels [n + 1], then what is MORE of each [n], then the arguments
constexpr int tables_bytes(int n) { return 16 * (LEVEL * (n + 1) + MORE * n) + sizeof(DrawArgs); }
__device__ __forceinline__ DrawArgs* arguments(const DrawArgs& A, DrawLevel* sL) { return reinterpret_cast<DrawArgs*>(reinterpret_cast<int4*>(sL + A.n + 1) + MORE * A.n); }
__device__ __forceinline__ void tables(const DrawArgs& A, DrawLevel* sL, int tid) {
    int4* const to = reinterpret_cast<int4*>(sL); const int levels = LEVEL * (A.n + 1);
    if (tid == 0) *arguments(A, sL) = A;
    for (int k = tid; k < levels + MORE * A.n; k += NT) { const int i = k - levels, l = i / MORE; to[k] = i < 0 ? __ldg(reinterpret_cast<const int4*>(A.levels) + k) : __ldg(reinterpret_cast<const int4*>(A.more + l) + (i - MORE * l)); }
    __syncthreads();
}

// (P 8: a CTA a sample, of whom this many of QUICK's are on an SM at once)
template <int P, int F, int T, int BY, bool QUICK> __global__ void __launch_bounds__(NT, !QUICK || P == 1 ? 1 : F == 4 ? 4 : F == 8 ? 3 : 2) pf_draw_kernel(const DrawArgs A) {            // CTA: a sample, or a warp one
    extern __shared__ __align__(16) DrawLevel sL[];
    __shared__ __align__(16) unsigned sT[2][8]; __shared__ int2 sC[2][8]; __shared__ __align__(16) float sM[2 * Drawing<P, F, T, BY>::ATONCE][8];
    const int tid = threadIdx.x, s = P == 1 ? WARPS * (int)blockIdx.x + (tid >> 5) : blockIdx.x;
    tables(A, sL, tid);
    if (s >= A.samples) return;
    Drawing<P, F, T, BY> d(A, sL, tid, s, sT, sC, sM);
    d.template run<QUICK>(*arguments(A, sL), tid);
    keep(d.seen);
}

struct RecordsArgs { DrawArgs A; int first, columns, copies; };          // copies: GATED: the rows of the evidence that have records of their own
template <int P, int F, int T, int BY> __global__ void __launch_bounds__(NT) pf_records_kernel(const RecordsArgs R) {      // CTA: a column of those from `first` on, or a warp one
    extern __shared__ __align__(16) DrawLevel sL[];
    __shared__ __align__(16) unsigned sT[2][8]; __shared__ int2 sC[2][8]; __shared__ __align__(16) float sM[2 * Drawing<P, F, T, BY>::ATONCE][8];
    const int tid = threadIdx.x, k = P == 1 ? WARPS * (int)blockIdx.x + (tid >> 5) : blockIdx.x; int l = 0;
    tables(R.A, sL, tid);
    const int b = k / R.columns, g = R.first + k - b * R.columns;
    if (b >= R.copies) return;
#pragma unroll 1
    for (int left = R.A.n; left > 1;) { const int half = left >> 1; const bool on = sL[l + half].base <= g; l += on ? half : 0; left = on ? left - half : half; }                // (the last level that begins there or before)
    Drawing<P, F, T, BY> d(R.A, sL, tid, b * R.A.each, sT, sC, sM);
    d.write_all(l, g - sL[l].base);
    keep(d.seen);
}

struct DrawKernels { void (*walk)(DrawArgs) = nullptr; void (*quick)(DrawArgs) = nullptr; void (*all)(RecordsArgs) = nullptr; int bytes = 0; };          // WALK, QUICK, RECORDS; a record's bytes
// Those for so many latents, the most of a variable (none: more than they take)
template <int BY> DrawKernels draw_kernels(int K) {
    auto of = [](auto walk, auto quick, auto all, int rows, int most) { return DrawKernels{walk, quick, all, (HEAD_OF + 4 * rows * most + 127) & ~127}; };
    if (K <= 64) return of(pf_draw_kernel<1, 2, 3, BY, false>, pf_draw_kernel<1, 2, 3, BY, true>, pf_records_kernel<1, 2, 3, BY>, 4, 64);
    if (K <= 128) return of(pf_draw_kernel<1, 4, 3, BY, false>, pf_draw_kernel<1, 4, 3, BY, true>, pf_records_kernel<1, 4, 3, BY>, 4, 128);
    if (K <= 256) return of(pf_draw_kernel<1, 8, 3, BY, false>, pf_draw_kernel<1, 8, 3, BY, true>, pf_records_kernel<1, 8, 3, BY>, 4, 256);
    if (K <= 1024) return of(pf_draw_kernel<8, 4, 1, BY, false>, pf_draw_kernel<8, 4, 1, BY, true>, pf_records_kernel<8, 4, 1, BY>, 2, 1024);
    if (K <= 2048) return of(pf_draw_kernel<8, 8, 1, BY, false>, pf_draw_kernel<8, 8, 1, BY, true>, pf_records_kernel<8, 8, 1, BY>, 2, 2048);
    if (K <= 4096) return of(pf_draw_kernel<8, 16, 1, BY, false>, pf_draw_kernel<8, 16, 1, BY, true>, pf_records_kernel<8, 16, 1, BY>, 2, 4096);
    return {};
}

// What a chain's session draws with besides
struct ChainDrawer : Drawer {
    std::vector<int> base; std::vector<int64_t> ways; int64_t copies = 1;  // the number of every level's first column [n + 1]; how many steps a level's columns have [n]; of how many rows each has records of its own (1: they are all rows')
    enum { UNTOLD, CLEARED, ALL }; std::vector<char> there;               // what a level's records hold: anything, nothing or what some sample left, those of every column
    torch::Tensor first, edges;                                           // an automaton's steps by its columns, if they are not on the device already
    static inline double AHEAD = 1 << 23;                                 // RECORDS: what it may read by level, at most (0.35 us a MB, and it saves the first sample there 4 to 6 us)
    static inline double QUICK_FROM = 1.;                                 // QUICK: for more samples than so many times those that a CTA of the other an SM holds
    // room for the records of the columns numbered by `base`, whose levels have so many `ways` on, none of them there: a place for each, if that is twice BYTES at most
    void begin(std::vector<int> base1, std::vector<int64_t> ways1, int bytes, const at::TensorOptions& options, int64_t copies1 = 1) {
        base = std::move(base1); ways = std::move(ways1); copies = copies1;
        const int64_t columns = copies * base.back(); stride = bytes; int64_t slots = columns; shift = 0;
        if (columns * bytes > 2 * BYTES) { int k = 2; while ((int64_t)bytes << (k + 1) <= BYTES) k++; slots = 1ll << k; shift = 32 - k; }
        pool = torch::empty({slots * bytes}, options.dtype(torch::kByte)); there.assign(ways.size(), shift ? CLEARED : UNTOLD);
        if (shift) clear(0, slots);
    }
    // Strings [rows * A.each][n] by what A tells of the automaton: of the rows `rows`, their variables x [rows][n] (`DrawArgs::x`), own [rows][n] (or none)
    torch::Tensor draw(const DrawKernels& kernels, DrawArgs A, const Chain& h, const std::vector<DrawLevel>& levels, std::vector<DrawMore>& more, const std::vector<DrawRow>& rows, const std::vector<DrawOwn>& own, const std::vector<int>& x,
                       const std::vector<int>& group, const at::TensorOptions& f32, const std::vector<uint16_t>& lists = {}) {
        const int n = h.n; const int64_t B = rows.size(); int first1 = n, last1 = -1;                                         // (the variables that some row wants)
        for (int64_t b = 0; b < B; b++) for (int l = 0; l < n; l++) if (x[b * n + l] == -2) { first1 = std::min(first1, l); last1 = std::max(last1, l); }
        for (int l = first1; l <= last1; l++) tell(more[l], group[l]);
        const int64_t samples = B * A.each; int K = 0; for (const DrawLevel& v : levels) K = std::max(K, v.N);
        const bool quick = samples > QUICK_FROM * (K <= 256 ? WARPS : 1) * at::cuda::getDeviceProperties(f32.device().index())->multiProcessorCount;                // (more than a CTA an SM)
        const torch::Tensor out = torch::empty({samples, (int64_t)n}, f32.dtype(torch::kLong));
        int64_t used = 0;
        auto take = [&](int64_t bytes) { const int64_t at = used; used += (bytes + 63) & ~63ll; return at; };
        const int64_t a_levels = take(sizeof(DrawLevel) * levels.size()), a_more = take(sizeof(DrawMore) * more.size()), a_rows = take(sizeof(DrawRow) * B), a_own = take(sizeof(DrawOwn) * own.size()), a_x = take(4 * x.size()),
                      a_lists = take(2 * lists.size()), told = used, a_picked = take(4 * samples * n), a_stops = take(quick ? 16 * samples : 0);
        words.resize(told / 4); char* const w = reinterpret_cast<char*>(words.data());
        std::memcpy(w + a_levels, levels.data(), sizeof(DrawLevel) * levels.size()); std::memcpy(w + a_more, more.data(), sizeof(DrawMore) * more.size()); std::memcpy(w + a_rows, rows.data(), sizeof(DrawRow) * B);
        std::memcpy(w + a_own, own.data(), sizeof(DrawOwn) * own.size()); std::memcpy(w + a_x, x.data(), 4 * x.size()); std::memcpy(w + a_lists, lists.data(), 2 * lists.size());
        const torch::Tensor block = torch::empty({used}, f32.dtype(torch::kByte)); char* const d = static_cast<char*>(block.data_ptr());
        TORCH_CHECK(cudaMemcpyAsync(d, w, told, cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream()) == cudaSuccess, "a draw's tables");
        A.levels = reinterpret_cast<const DrawLevel*>(d + a_levels); A.more = reinterpret_cast<const DrawMore*>(d + a_more); A.rows = reinterpret_cast<const DrawRow*>(d + a_rows); A.own = own.empty() ? nullptr : reinterpret_cast<const DrawOwn*>(d + a_own);
        A.lists = reinterpret_cast<const unsigned short*>(d + a_lists); A.x = reinterpret_cast<const int*>(d + a_x); A.pool = static_cast<char*>(pool.data_ptr()); A.picked = reinterpret_cast<int*>(d + a_picked); A.out = reinterpret_cast<long long*>(out.data_ptr<int64_t>());
        A.n = n; A.samples = samples; A.stride = stride; A.shift = shift;
        auto grid = [&](int64_t many) { return dim3(K <= 256 ? (many + WARPS - 1) / WARPS : many); };
        // the levels that some sample goes across by records: all of theirs, if they are several and few enough; else nothing yet
        int low = n, high = -1, fresh = 0; double read = 0.;
        for (const DrawRow& r : rows) if (r.column >= 0 && r.from <= r.to) { low = std::min(low, std::max(r.from, r.own)); high = std::max(high, r.to); }
        while (low <= high && there[low] == ALL) low++;
        while (low <= high && there[high] == ALL) high--;
        for (int l = low; l <= high; l++) if (there[l] != ALL) { fresh++; read += 8. * copies * ways[l] * levels[l].N; }
        if (!shift && fresh > 2 && read <= AHEAD * fresh) {
            launch(kernels.all, tables_bytes(n), grid(copies * (base[high + 1] - base[low])), RecordsArgs{A, base[low], base[high + 1] - base[low], (int)copies});
            std::fill(there.begin() + low, there.begin() + high + 1, (char)ALL);
        }
        for (int l = low, l1; l <= high; l = l1) {
            for (l1 = l + 1; l1 <= high && there[l1] == there[l]; l1++) {}
            if (there[l] == UNTOLD) { clear(base[l], base[l1] - base[l], copies, base.back()); std::fill(there.begin() + l, there.begin() + l1, (char)CLEARED); }
        }
        if (quick) { A.stops = reinterpret_cast<int4*>(d + a_stops); launch(kernels.quick, tables_bytes(n), grid(samples), A); }
        launch(kernels.walk, tables_bytes(n), grid(samples), A);
        const int many = std::max(last1 - first1 + 1, 0);
        if (many) choose(samples * many, TokenArgs{{}, nullptr, A.more, A.x, A.picked, A.out, A.key, n, (int)samples, A.each, first1, many}, f32);
        return out;
    }
};
Drawer& Sweep::drawing() { if (!drawer) drawer = std::make_shared<ChainDrawer>(); return *drawer; }
ChainDrawer& chain_drawer(Sweep& s) { return static_cast<ChainDrawer&>(s.drawing()); }

#if !PJ_WIDE
std::optional<torch::Tensor> Sweep::draw(const torch::Tensor& data, const torch::Tensor& missing, const torch::Tensor& wanted, int64_t each, uint64_t key, int64_t mask) {
    const int n = c->n; const int64_t B = data.size(0); const Columns& f = *a; const Chain& h = *c;
    const DrawnRows r(missing, wanted, B, n); const auto& [from, to, least] = std::tie(r.from, r.to, r.least);
    Question q(*this);
    const DrawKernels kernels = draw_kernels<FEW_COLUMNS>(q.K);
    if (!kernels.walk || !q.read(data, missing, r.asked)) return std::nullopt;
    q.reach(); q.reuse();
    if (!q.small_enough()) return std::nullopt;
    c10::cuda::CUDAGuard guard(theta.device());
    q.allocate(); q.walks();
    if (!q.divide()) return std::nullopt;
    ChainDrawer& d = chain_drawer(*this); const int K = q.K, W = q.W;
    if constexpr (EVIDENCE) if (evidence) draw_by_weight(d);
    TORCH_CHECK(d.tokens.ptr, "a draw: the tokens of the automaton's classes");
    if (!d.pool.defined()) {
        std::vector<int> base; std::vector<int64_t> ways;
        for (int l = 0; l < n; l++) { base.push_back(l * W); ways.push_back(f.at[(int64_t)l * (W + 1) + W] - f.at[(int64_t)l * (W + 1)]); }
        base.push_back(n * W); d.begin(std::move(base), std::move(ways), kernels.bytes, theta.options(), q.own);
        std::vector<int> first(f.at.begin(), f.at.end()), steps(f.out); Parcel p; p.add(d.first, first); p.add(d.edges, steps); p.send(theta.device());
    }
    std::vector<DrawLevel> levels(n + 1, DrawLevel{}); std::vector<DrawMore> more(n, DrawMore{}); std::vector<DrawRow> rows(B); std::vector<DrawOwn> own;
    for (int l = least; l < n; l++) {
        const Level& v = h.levels[l];
        levels[l] = {l > least ? matrix(l, false) : nullptr, v.N, d.base[l]};
        more[l] = {masses_of(l), l + 1 < n ? q.free_of(0, l + 1) : nullptr, rd<float>(probs[v.layer]) + v.at, v.step, l * (W + 1), 0, K, l + 1 == n};
#if PJ_GATED
        if (l > least && gates.defined() && on[l]) { levels[l].open = rd<float>(open) + v.cell; levels[l].grid = v.grid; levels[l].lgn = v.lgn; levels[l].lgc = v.lgc; }
#endif
    }
    have(q);
    q.walk_only();
    if (q.end > least) {                                                 // (what is below then, as far as something is observed, is a sample's own)
        own.resize(B * n);
        for (int64_t b = 0; b < B; b++) for (int l = std::max(from[b], least); l < std::min(q.end, n); l++) {
            DrawOwn& o = own[b * n + l]; const int64_t y = q.x[b * n + l];
            o.token = y >= 0 && evidence ? (int)(b * n + l) : (int)y; o.sign = y >= 0 ? f.sign[h.kind[y]] : 0; o.at = -1;
            if (l + 1 < q.end && to[b] >= 0) { o.at = (int64_t)rooms.of[q.place_of(1, l + 1, b)].at * K; const Mask& m = q.made_for(1, l + 1, b); for (int k = 0; k < WORDS; k++) o.there[k] = m[k]; }
        }
    }
    for (int64_t b = 0; b < B; b++) {
        rows[b] = {nullptr, from[b], to[b], -1, q.end, 0};
        if (to[b] < 0) continue;
        const int l = from[b]; int column = -1;
        ::each(q.at(l, b), [&](int k) { column = k; });
        rows[b].column = column;
        if (column >= 0) rows[b].start = l ? q.above_at + (int64_t)q.row_of(0, l, b, column) * K : q.root_of(b);
    }
    DrawArgs A{}; A.first = rd<int>(d.first); A.edges = rd<int>(d.edges); A.jump = rd<short>(f.d_jump); A.values = q.below_at; A.key = key; A.mask = mask; A.each = (int)each; A.signs = f.signs; A.W = W;
    if (q.apart) { A.gates_apart = q.by_gates ? open.size(1) : 0; A.below_apart = q.free_size(); A.columns = n * W; A.mass_apart = told_apart; }
    if constexpr (EVIDENCE) if (evidence) { A.given = given_at(0, 0); A.K = K; }
    const torch::Tensor out = d.draw(kernels, A, h, levels, more, rows, own, r.told(q.x), group, f32());
    q.keep();
    return out;
}
#endif

}  // namespace

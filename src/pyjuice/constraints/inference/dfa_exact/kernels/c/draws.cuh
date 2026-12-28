// DRAWING strings of a plain chain from p(string | evidence, constraint), once what stands below its latents is there (prefix.cu, which this is a part of).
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
//   TOKENS  a warp a sample and variable, by the latent and the set of classes: a class of the set, some 512 of its tokens (as `class_weights.cu` summed them), one of these
//
// Where something of a sample's own stands behind the variable (evidence after it), or its token is given, a step makes its numbers itself too. Random numbers: Philox, by the sample, the variable, the thread.
#pragma once

namespace {

constexpr unsigned NOTHING = ~0u;        // a record's words, before it is written: as a float NaN
constexpr int HEAD_OF = 64;              // bytes of a record before its rows: {its column's number, the first of its steps}, {next row, set | how many steps << 16 (of the first)} of its likeliest edges

// A level, or its variable, as every step reads it: the sum's parameters [nodes][N]; the number of its first column among those of all levels
struct DrawLevel { const float* theta; int N, base; };
// ... and the rest: the masses of the sets of classes under its latents, log2 [sets][N]; what is below the next level with nothing observed, log2, a column's `stride` floats after another's (none: past the
// last variable, 0); its latents' distributions, `step` apart; where its columns' steps begin (BY STATE: these states, the next boundary's marks); whether it is the last; its group's
// classes and its first latent's row (`DrawTokens`)
constexpr int MORE = 3;                  // (int4 of it: all but what TOKENS reads)
struct DrawMore { const float* mass; const float* below; const float* probs; long long step; int first, marks, stride, last; const int4* classes; int row, pad; };
// A row of the evidence: log2 of what stands above its first missing variable's latents; this one, the last one wanted; its column (-1: no string goes on); before which variable its steps are its own
struct DrawRow { const float* start; int from, to, column, own; long long pad; };
// ... at one of these: its token (-1: missing) and that one's sign; what is below the next level: the columns it is there for, the first float of these, one after another (-1: with nothing observed)
// (COLUMNS_MANY: where their list begins among `lists`, and how many they are, -1: every one)
struct DrawOwn { long long at; unsigned long long there[WORDS]; int token, sign; };
static_assert(sizeof(DrawLevel) == 16 && sizeof(DrawMore) == 64 && sizeof(DrawRow) == 32 && sizeof(DrawOwn) == 48);

struct DrawArgs {
    const DrawLevel* levels; const DrawMore* more; const DrawRow* rows; const DrawOwn* own; const int* x;                 // x [rows][n]: a token, -1: missing, -2: to be drawn
    char* pool; int* picked; long long* out;                              // the records; [samples][n]: the latent | the set << 16 (NOTHING: none); the strings [samples][n]
    int4* stops;                                                          // where QUICK left each {its next variable, the column there, the latent before (-1: that is the first one)} (none: from the start)
    const int* first; const int* edges; const int* next; const unsigned short* sets; const int2* marks; const int* list; const short* jump; const unsigned* member; const unsigned short* lists; const float* values;
    unsigned long long key; long long mask;                              // what stands for a missing token
    int n, samples, each, stride, shift, signs, W, words;                // each: samples a row; shift: of a column's number, hashed (0: it is its record's); words: of a class set's signs, bits (COLUMNS_MANY)
};

// ---- random numbers
__device__ __forceinline__ uint4 philox4(unsigned long long key, unsigned c0, unsigned c1, unsigned c2) {
    unsigned k0 = (unsigned)key, k1 = (unsigned)(key >> 32), x0 = c0, x1 = c1, x2 = 0x9c1d3f27u ^ c2, x3 = 0x5bd1e995u;
#pragma unroll
    for (int i = 0; i < 10; i++) {
        const unsigned h0 = __umulhi(0xD2511F53u, x0), l0 = 0xD2511F53u * x0, h1 = __umulhi(0xCD9E8D57u, x2), l1 = 0xCD9E8D57u * x2;
        x0 = h1 ^ x1 ^ k0; x1 = l1; x2 = h0 ^ x3 ^ k1; x3 = l0; k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
    return make_uint4(x0, x1, x2, x3);
}
__device__ __forceinline__ float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// one over a waiting time, -log2(1 - u), u = (k + 1/2) 2^-32: the short ones, that win, with all their digits; none is longer than 24 (a u that is rounded to 1 would be for ever)
__device__ __forceinline__ float hurry_of(unsigned k) {
    const float u = fminf(((float)k + 0.5f) * 0x1p-32f, 1.f - 0x1p-24f), a = u * (1.f + u * (0.5f + u * (0.33333333f + u * 0.25f))) * LOG2E; float b;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(b) : "f"(1.f - u));
    return rcp(u < 0x1p-7f ? a : -b);
}
__device__ __forceinline__ float uniform_of(unsigned k) { return ((float)(k >> 9) + 0.5f) * 0x1p-23f; }                    // (under 1 - 2^-24: a sum's part, never all of it)

// A winner's x lies between these, as bits, where its sums have lost nothing: more than infinity is NaN
constexpr unsigned LEAST = 0x32000000u, MOST = 0x7f800000u;              // 2^-27: some thread's sum is 2^-60 then at least (a waiting time is under 2^5, and none is under 2^-33)

// An automaton by the columns of its boundaries, few (`sweep.cuh`) or many (`wide.cuh`), or by its states (`far.cuh`)
enum Moves { FEW_COLUMNS, COLUMNS_MANY, STATES };
enum { NO_STEP, TOP_STEP, OTHER_STEP };                                  // (`Drawing::by_record`)
// P: the warps of a sample, 1 or 8; F: floats of a row a thread; T: a record's likeliest edges; BY: what the automaton is told by (`Moves`)
template <int T> struct Told { int latent; int2 at, top[T]; };             // of a step: its latent (-1: not known yet), the column's steps {the first, how many}, the likeliest of these
template <int P, int F, int T, int BY> struct Drawing;
// The step from column q of level l that its record does not tell all of, whose sum's row is at `theta` (none: the first one, what stands above it): {the column it leads to (-1: no string goes on), its latent, `turn`}. A function
// of its own: what it needs is not kept from the steps that the records tell. (A: a copy in shared memory. The address of a kernel's own argument, handed on, ptxas 13.1 takes for one on the stack: illegal reads)
template <int P, int F, int T, int BY> __device__ __noinline__ int3 slow_step(const DrawArgs& A, const DrawLevel* sL, int tid, int s, unsigned (*sT)[8], int2 (*sC)[8], float (*sM)[8], int l, int q, const float* theta, Told<T> x, int turn);
template <int P, int F, int T, int BY> struct Drawing {
    static constexpr int ME = 32 * P, ROWS = T + 1, ALL = ME * F, ROW = 4 * ALL;          // the threads of a sample; the most latents, a row's bytes of them
    static constexpr int ATONCE = F == 2 ? 8 : F == 4 ? 4 : 2, AHEAD = 4;                     // of a column's steps: whose rows are in flight at once; whose words, by a thread
    const DrawArgs& A; const DrawLevel* const sL; const int me, lane, w, s; unsigned (*const sT)[8]; int2 (*const sC)[8]; float (*const sM)[8]; int turn = 0; unsigned seen = 0;
    __device__ __forceinline__ Drawing(const DrawArgs& A, const DrawLevel* sL, int tid, int s, unsigned (*sT)[8], int2 (*sC)[8], float (*sM)[8]) : A(A), sL(sL), me(P == 1 ? tid & 31 : tid), lane(tid & 31), w(tid >> 5), s(s), sT(sT), sC(sC), sM(sM) {}

    // Nothing is moved across it, neither a load to behind the first use of another nor a use to before the last load, as long as somebody reads `seen`: a step's loads then make one round trip
    __device__ __forceinline__ void fence() { unsigned c; asm volatile("mov.u32 %0, %%clock;" : "=r"(c)); seen ^= c; }
    __device__ __forceinline__ uint4 random(int l, int kind) const { return philox4(A.key, (unsigned)s, (unsigned)l << 8 | (unsigned)me, (unsigned)kind); }
    // a thread's latent k; whether its q-th four, or its two, is one of N; a row's floats of these (past N: some others)
    __device__ __forceinline__ int latent(int k) const { return F == 2 ? 2 * me + k : 4 * (me + ME * (k >> 2)) + (k & 3); }
    __device__ __forceinline__ bool in(int k, int N) const { return latent(k) < N; }
    __device__ __forceinline__ void row(const float* p, int N, float (&x)[F]) const {
        if constexpr (F == 2) { const float2 a = *reinterpret_cast<const float2*>(p + (2 * me < N ? 2 * me : 0)); x[0] = a.x; x[1] = a.y; }
        else {
#pragma unroll
            for (int q = 0; q < F / 4; q++) { const int k = 4 * (me + ME * q); const float4 a = *reinterpret_cast<const float4*>(p + (k < N ? k : 0)); x[4 * q] = a.x; x[4 * q + 1] = a.y; x[4 * q + 2] = a.z; x[4 * q + 3] = a.w; }
        }
    }
    // the largest of all threads' numbers, of several each
    template <int MANY> __device__ __forceinline__ void most_of(float (&x)[MANY]) {
#pragma unroll
        for (int c = 0; c < MANY; c++) x[c] = wmax(x[c]);
        if constexpr (P > 1) {
            turn ^= 1;
#pragma unroll
            for (int c = 0; c < MANY; c++) if (lane == 0) sM[ATONCE * turn + c][w] = x[c];
            __syncthreads();
#pragma unroll
            for (int c = 0; c < MANY; c++) {
                const float4 p = *reinterpret_cast<const float4*>(sM[ATONCE * turn + c]), q = *reinterpret_cast<const float4*>(sM[ATONCE * turn + c] + 4);
                x[c] = fmaxf(fmaxf(fmaxf(p.x, p.y), fmaxf(p.z, p.w)), fmaxf(fmaxf(q.x, q.y), fmaxf(q.z, q.w)));
            }
        }
    }
    __device__ __forceinline__ float most_of(float x) { float a[1] = {x}; most_of(a); return a[0]; }
    __device__ __forceinline__ int most_of_ints(int x) { return (int)most_of((float)x); }                                   // (under 2^24)
    // The thread of the largest x, none negative, tells the others `tell`. The last bits of x give way to who that is. Its bits (NaN: past MOST)
    __device__ __forceinline__ unsigned win(float x, int2 tell, int2& told) {
        const unsigned mine = (__float_as_uint(x) & ~31u) | lane, best = __reduce_max_sync(FULL, mine);
        if constexpr (P == 1) { told = make_int2(__shfl_sync(FULL, tell.x, best & 31), __shfl_sync(FULL, tell.y, best & 31)); return best; }
        else {
            turn ^= 1;
            if (mine == best) { sT[turn][w] = best | 7; sC[turn][w] = tell; }
            __syncthreads();
            const uint4 p = *reinterpret_cast<const uint4*>(sT[turn]), q = *reinterpret_cast<const uint4*>(sT[turn] + 4);
            const unsigned k = max(max(max(p.x ^ 7, p.y ^ 6), max(p.z ^ 5, p.w ^ 4)), max(max(q.x ^ 3, q.y ^ 2), max(q.z ^ 1, q.w)));
            told = sC[turn][k & 7];
            return k;
        }
    }
    // One of all threads' numbers t[k] m[r][k], as they weigh: {its latent, r}
    __device__ __forceinline__ unsigned choose(const float (&t)[F], const float (&m)[ROWS][F], float hurry, float v, int2& got) {
        float c[ROWS * F], sum = 0.f;
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
#pragma unroll
            for (int k = 0; k < F; k++) c[r * F + k] = sum += t[k] * m[r][k]; }
        const float goal = v * sum; int item = 0;                        // (less than the sum: some number that is not 0 goes past it)
#pragma unroll
        for (int k = 0; k < ROWS * F - 1; k++) item += goal >= c[k];
        return win(hurry * sum, make_int2(latent(item % F), item / F), got);
    }
    // (the thread that wrote NOTHING there: a place's writes are in order then)
    __device__ __forceinline__ void tell(int l, int j, int set) const { if (me == (l & (ME - 1))) A.picked[(long)s * A.n + l] = j | (int)((unsigned)set << 16); }

    // ---- by a record
    __device__ __forceinline__ char* record(unsigned g) const { return A.pool + (size_t)(A.shift ? g * 0x9E3779B1u >> A.shift : g) * A.stride; }
    // How the step from column q of level l goes, whose sum's row for the sample's latent is at `theta` (GIVEN: t, already): TOP_STEP, to {next column, set} `to`, its latent got.x; OTHER_STEP, by one of the steps `at` {the
    // first, how many} that are none of `top`; NO_STEP: some of the record is not there, or its numbers are too small beside this latent's
    template <bool GIVEN> __device__ __forceinline__ int by_record(const DrawLevel& L, int l, const float* theta, float (&t)[F], int q, int2& to, Told<T>& x) {
        const unsigned g = L.base + q; const char* const rec = record(g); float m[ROWS][F]; int2 got; int2 (&top)[T] = x.top; x.latent = -1;
        if (!GIVEN) row(theta, L.N, t);
#pragma unroll
        for (int r = 0; r < ROWS; r++) row(reinterpret_cast<const float*>(rec + HEAD_OF + r * ROW), ALL, m[r]);
        const int2 h = *reinterpret_cast<const int2*>(rec);
#pragma unroll
        for (int r = 0; r < T; r++) top[r] = reinterpret_cast<const int2*>(rec)[1 + r];
        fence();
        const uint4 u = random(l, 0); const float hurry = hurry_of(u.x), v = uniform_of(u.y);
        fence();
        // (Whether it is all there the threads must find together: another sample may be writing it, and what one of them reads another does not yet. What is not there makes the largest of their numbers NaN)
        bool whole = h.x == (int)g & h.y != -1;
#pragma unroll
        for (int r = 0; r < T; r++) whole &= top[r].x != -1;
        const unsigned best = choose(t, m, whole ? hurry : __int_as_float(0x7fffffff), v, got);
        if (__builtin_expect(best - LEAST >= MOST - LEAST, 0)) return NO_STEP;
        x.latent = got.x; x.at = make_int2(h.y, (unsigned)top[0].y >> 16);
        return pick(got.y, top, to);
    }
    __device__ __forceinline__ int pick(int r, const int2 (&top)[T], int2& to) const {
        to = top[0];
#pragma unroll
        for (int k = 1; k < T; k++) { to.x = r == k ? top[k].x : to.x; to.y = r == k ? top[k].y : to.y; }
        return r == T ? OTHER_STEP : TOP_STEP;
    }

    // ---- by the automaton
    template <class X> __device__ __forceinline__ static X get(const X* p) { return __ldg(p); }
    template <class X> __device__ __forceinline__ static void swap(X& a, X& b) { const X c = a; a = b; b = c; }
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
    __device__ __forceinline__ const float* below(const DrawMore& M, const DrawOwn* o) const { return o && o->at >= 0 ? A.values + o->at : M.below; }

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
                    for (int k = 0; k < F; k++) y[c][k] = c == 0 ? get(M.probs + (in(k, L.N) ? latent(k) : 0) * M.step + o->token) : 0.f; }
            } else {
#pragma unroll
                for (int c = 0; c < ATONCE; c++) row(M.mass + (long)to[c].y * L.N, L.N, y[c]); }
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
            for (int k = 0; k < F; k++) y[c][k] = to[c].x < 0 || !in(k, L.N) ? NEG : (given ? logp(y[c][k]) : y[c][k]) + z[c][k] + lt[k]; }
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
                y[a] = get(M.mass + (long)x[a].y * N + j); z[a] = b ? *(b + (long)max(x[a].x, 0) * M.stride + j) : 0.f;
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
        const bool given = o && o->token >= 0; float best[T], scale = NEG;
#pragma unroll
        for (int r = 0; r < T; r++) { best[r] = NEG; top[r] = make_int2(-2, 0); }
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
#pragma unroll
            for (int k = 0; k < F; k++) m[r][k] = 0.f; }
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
                int2 mine = ahead[0], to[ATONCE]; float x[ATONCE], y[ATONCE][F];
#pragma unroll
                for (int a = 1; a < AHEAD; a++) { mine.x = i >> 5 == a ? ahead[a].x : mine.x; mine.y = i >> 5 == a ? ahead[a].y : mine.y; }
#pragma unroll
                for (int c = 0; c < ATONCE; c++) to[c] = make_int2(__shfl_sync(FULL, mine.x, (i + c) & 31), __shfl_sync(FULL, mine.y, (i + c) & 31));
                weigh(L, M, to, o, lt, y);
#pragma unroll
                for (int c = 0; c < ATONCE; c++) { x[c] = NEG;
#pragma unroll
                    for (int k = 0; k < F; k++) x[c] = fmaxf(x[c], y[c][k]); }
                most_of(x);
                float most = scale;
#pragma unroll
                for (int c = 0; c < ATONCE; c++) most = fmaxf(most, x[c]);
                if (most > scale) {
                    const float less = ex2(scale - most); scale = most;
#pragma unroll
                    for (int r = 0; r < ROWS; r++) {
#pragma unroll
                        for (int k = 0; k < F; k++) m[r][k] *= less; }
                }
#pragma unroll
                for (int c = 0; c < ATONCE; c++) {
                    if (!(x[c] > NEG)) continue;
#pragma unroll
                    for (int k = 0; k < F; k++) y[c][k] = ex2(y[c][k] - scale);
#pragma unroll
                    for (int r = 0; r < T; r++) if (x[c] > best[r]) { swap(x[c], best[r]); swap(to[c], top[r]);
#pragma unroll
                        for (int k = 0; k < F; k++) swap(y[c][k], m[r][k]); }
#pragma unroll
                    for (int k = 0; k < F; k++) m[T][k] += y[c][k];
                }
            }
        }
        return scale > NEG;
    }

    // column g's record: whether it is this sample's to write (thread 0 knows; nobody else has begun it, nor another column's in its place)
    __device__ __forceinline__ bool claim(unsigned g) const { return me == 0 && atomicCAS(reinterpret_cast<int*>(record(g)), -1, (int)g) == -1; }
    __device__ __forceinline__ bool agreed(bool mine) {                  // (what thread 0 knows)
        if constexpr (P == 1) return __shfl_sync(FULL, (int)mine, 0);
        else { turn ^= 1; if (me == 0) sC[turn][0].x = mine; __syncthreads(); return sC[turn][0].x; }
    }
    // ... all but its number
    __device__ __forceinline__ void write(unsigned g, int2 at, const float (&m)[ROWS][F], const int2 (&top)[T]) const {
        char* const rec = record(g);
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            float* const p = reinterpret_cast<float*>(rec + HEAD_OF + r * ROW);
            if constexpr (F == 2) *reinterpret_cast<float2*>(p + 2 * me) = make_float2(m[r][0], m[r][1]);
            else {
#pragma unroll
                for (int q = 0; q < F / 4; q++) *reinterpret_cast<float4*>(p + 4 * (me + ME * q)) = make_float4(m[r][4 * q], m[r][4 * q + 1], m[r][4 * q + 2], m[r][4 * q + 3]); }
        }
        if (me == 0) {
            reinterpret_cast<int*>(rec)[1] = at.x;
#pragma unroll
            for (int r = 0; r < T; r++) reinterpret_cast<int2*>(rec)[1 + r] = make_int2(top[r].x, top[r].y | (r ? 0 : at.y << 16));
        }
    }
    // RECORDS: that of column g of all, on level l (every column has a place of its own there, and whoever writes it writes the same)
    __device__ __forceinline__ void write_all(int g, int l) {
        const DrawLevel L = sL[l]; const DrawMore M = more(l); const int2 at = steps(M, g - L.base); float m[ROWS][F], lt[F]; int2 top[T];
#pragma unroll
        for (int k = 0; k < F; k++) lt[k] = 0.f;
        const bool some = make(L, M, at, lt, m, top, nullptr);
        if (some) write(g, at, m, top);
        if (me == 0) *reinterpret_cast<int*>(record(g)) = some ? g : (int)NOTHING;                                              // (nothing else has cleared it)
    }

    // ... made here (o: what is the sample's own, if something is; to: a row of what is below); NO_STEP: nothing goes on from there
    __device__ __forceinline__ int by_hand(const DrawLevel& L, int l, const float* theta, bool given, float (&t)[F], const float (&start)[F], int q, bool owns, int b, DrawOwn& own, const DrawOwn*& o, int2& got, int2& to, int2& at, int2 (&top)[T]) {
        const DrawMore M = more(l); const unsigned g = L.base + q; const bool mine = !owns && claim(g);                         // (known when it is made)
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
        if (!given) row(theta, L.N, t);
        float m[ROWS][F], lt[F], with[F]; const uint4 u = random(l, 0); const float hurry = hurry_of(u.x), v = uniform_of(u.y);
#pragma unroll
        for (int k = 0; k < F; k++) { lt[k] = 0.f; with[k] = t[k]; }
#pragma unroll 1
        for (bool logs = false;; logs = true) {
            if (!make(L, M, at, lt, m, top, o)) return NO_STEP;
            if (!o && !logs && agreed(mine)) write(g, at, m, top);
            const unsigned best = choose(with, m, hurry, v, got);
            if (logs ? best - 32u < MOST - 32u : best - LEAST < MOST - LEAST) break;
            if (logs) return NO_STEP;
#pragma unroll
            for (int k = 0; k < F; k++) { lt[k] = given ? start[k] : logp(t[k]); with[k] = 1.f; }                             // (too small beside this latent's parameters: with these, in logs)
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
    if (d.seen == 1u) reinterpret_cast<volatile unsigned*>(sT)[0] = 1u;  // (somebody reads it)
    return make_int3(to.x, x.latent, d.turn);
}

// the levels [n + 1], then what is MORE of each [n], then the arguments
__device__ __forceinline__ DrawArgs* arguments(const DrawArgs& A, DrawLevel* sL) { return reinterpret_cast<DrawArgs*>(sL + (MORE + 1) * A.n + 1); }
__device__ __forceinline__ void tables(const DrawArgs& A, DrawLevel* sL, int tid) {
    int4* const to = reinterpret_cast<int4*>(sL);
    if (tid == 0) *arguments(A, sL) = A;
    for (int k = tid; k < (MORE + 1) * A.n + 1; k += NT) { const int i = k - (A.n + 1), l = i / MORE; to[k] = i < 0 ? __ldg(reinterpret_cast<const int4*>(A.levels) + k) : __ldg(reinterpret_cast<const int4*>(A.more + l) + (i - MORE * l)); }
    __syncthreads();
}
constexpr int tables_bytes(int n) { return 16 * ((MORE + 1) * n + 1) + sizeof(DrawArgs); }

// (P 8: a CTA a sample, of whom this many of QUICK's are on an SM at once)
template <int P, int F, int T, int BY, bool QUICK> __global__ void __launch_bounds__(NT, !QUICK || P == 1 ? 1 : F == 4 ? 4 : F == 8 ? 3 : 2) pf_draw_kernel(const DrawArgs A) {            // CTA: a sample, or a warp one
    extern __shared__ __align__(16) DrawLevel sL[];
    __shared__ __align__(16) unsigned sT[2][8]; __shared__ int2 sC[2][8]; __shared__ __align__(16) float sM[2 * Drawing<P, F, T, BY>::ATONCE][8];
    const int tid = threadIdx.x, s = P == 1 ? WARPS * (int)blockIdx.x + (tid >> 5) : blockIdx.x;
    tables(A, sL, tid);
    if (s >= A.samples) return;
    Drawing<P, F, T, BY> d(A, sL, tid, s, sT, sC, sM);
    d.template run<QUICK>(*arguments(A, sL), tid);
    if (d.seen == 1u) reinterpret_cast<volatile unsigned*>(sL)[0] = 1u;  // (somebody reads it)
}

struct RecordsArgs { DrawArgs A; int first, columns; };
template <int P, int F, int T, int BY> __global__ void __launch_bounds__(NT) pf_records_kernel(const RecordsArgs R) {      // CTA: a column of those from `first` on, or a warp one
    extern __shared__ __align__(16) DrawLevel sL[];
    __shared__ __align__(16) unsigned sT[2][8]; __shared__ int2 sC[2][8]; __shared__ __align__(16) float sM[2 * Drawing<P, F, T, BY>::ATONCE][8];
    const int tid = threadIdx.x, k = P == 1 ? WARPS * (int)blockIdx.x + (tid >> 5) : blockIdx.x; int l = 0;
    tables(R.A, sL, tid);
    if (k >= R.columns) return;
    const int g = R.first + k;
#pragma unroll 1
    for (int left = R.A.n; left > 1;) { const int half = left >> 1; const bool on = sL[l + half].base <= g; l += on ? half : 0; left = on ? left - half : half; }                // (the last level that begins there or before)
    Drawing<P, F, T, BY> d(R.A, sL, tid, 0, sT, sC, sM);
    d.write_all(g, l);
    if (d.seen == 1u) reinterpret_cast<volatile unsigned*>(sL)[0] = 1u;
}

// -------------------------------------------------------------------------------------------------

// How a draw goes from a set of classes to a token (`..kernels.score.set_masses`): a set's classes, slots [ptr[k] .. ptr[k + 1]): one of the `stored`, of many tokens, or, from there on, one of the only tokens `alone`. Under a
// latent of a group of variables the ROW of its numbers, `width` of them, 2^64 times as large: what each of these classes weighs; from `sums` on, each CHUNK of 16 tiles, of 32 tokens, of the group's classes; from `supers` on, 16
// chunks of a class that has more than 32. A class of many tokens: {its first chunk among the group's, its first super, its first tile among `tiles` (-1: no token), how many tiles}. TILES: `by_tile` [rows][across], the sum of
// each tile too
struct DrawTokens { const int* ptr; const int* slots; const int* alone; const int* tiles; const float* by_tile; int stored, sums, supers, width, across; };
constexpr int CHUNK = 16;
__device__ __forceinline__ float up64(float x) { float y; asm("mul.f32 %0, %1, 0f5F800000;" : "=f"(y) : "f"(x)); return y; }              // (numbers under 2^-126 too, whatever the compiler's flags)

// ROWS, once a session: groups {its latents' distributions, `step` apart; its first row of the masses (natural logs [rows][columns]), how many; its first chunk of `part` [chunks][latents], how many; its first super}, supers {the
// first chunk among the group's, how many}
struct RowsGroup { const float* probs; long long step; int start, many, chunk0, chunks, super0, supers; };
struct RowsArgs { const RowsGroup* groups; const int2* supers; const int* alone; const float* masses; const float* part; float* out; long long columns; int stored, only, most, sums, first, width; };
__global__ void __launch_bounds__(NT) pf_rows_kernel(const RowsArgs A) {                                       // CTA (latent, group)
    const RowsGroup g = A.groups[blockIdx.y]; const int j = blockIdx.x;
    if (j >= g.many) return;
    float* const out = A.out + (long long)(g.start + j) * A.width; const float* const mass = A.masses + (g.start + j) * A.columns; const float* const probs = g.probs + j * g.step; const float* const part = A.part + (long long)g.chunk0 * A.most + j;
    for (int i = threadIdx.x; i < A.width; i += NT) {
        const int c = i - A.sums, u = i - A.first; float x = 0.f;
        if (i < A.stored) x = ex2(__ldg(mass + i) * LOG2E + 64.f);
        else if (c < 0) x = i - A.stored < A.only ? up64(__ldg(probs + __ldg(A.alone + i - A.stored))) : 0.f;
        else if (u < 0) x = c < g.chunks ? __ldg(part + (long long)c * A.most) : 0.f;
        else if (u < g.supers) { const int2 v = __ldg(A.supers + g.super0 + u); for (int k = 0; k < v.y; k++) x += __ldg(part + (long long)(v.x + k) * A.most); }
        out[i] = x;
    }
}
// TILES, once a session that draws many: the sum of every tile, a warp 16 of them under a latent
struct TilesArgs { const RowsGroup* groups; const int* tiles; float* out; int count, across; };
__global__ void __launch_bounds__(NT) pf_tiles_kernel(const TilesArgs A) {                                     // CTA (16 tiles, eight latents, group)
    __shared__ int sT[32 * CHUNK];
    const int tid = threadIdx.x, lane = tid & 31, first = CHUNK * blockIdx.x; const RowsGroup g = A.groups[blockIdx.z]; const int j = WARPS * blockIdx.y + (tid >> 5);
    for (int i = tid; i < 32 * CHUNK; i += NT) sT[i] = first + (i >> 5) < A.count ? __ldg(A.tiles + 32ll * first + i) : -1;
    __syncthreads();
    if (j >= g.many) return;
    const float* const probs = g.probs + j * g.step; float x[CHUNK];
#pragma unroll
    for (int i = 0; i < CHUNK; i++) { const int v = sT[32 * i + lane]; x[i] = v >= 0 ? __ldg(probs + v) : 0.f; }
#pragma unroll
    for (int i = 0; i < CHUNK; i++) x[i] = up64(x[i]);
#pragma unroll
    for (int many = CHUNK / 2, o = 16; many; many >>= 1, o >>= 1) {      // (the lanes with bit o take the upper half of what is left, the others the lower one)
        const bool up = lane & o;
#pragma unroll
        for (int i = 0; i < many; i++) { const float give = up ? x[i] : x[i + many], keep = up ? x[i + many] : x[i]; x[i] = keep + shx(give, o); }
    }
    x[0] += shx(x[0], 1);
    if (!(lane & 1) && first + (lane >> 1) < A.count) A.out[(long long)(g.start + j) * A.across + first + (lane >> 1)] = x[0];
}

// TOKENS: variables from `first` on, `many` of them, of which a row wants some
struct TokenArgs { DrawTokens t; const float* weights; const DrawMore* more; const int* x; const int* picked; long long* out; unsigned long long key; int n, samples, each, first, many; };
// A warp: one of `many` things as they weigh
struct Picking {
    unsigned long long key; unsigned s, at; int lane; unsigned seen = 0;
    __device__ __forceinline__ void fence() { unsigned c; asm volatile("mov.u32 %0, %%clock;" : "=r"(c)); seen ^= c; }                                 // (as `Drawing::fence`)
    // SOME a lane at once: ask(i, y) loads what y[u] tells the weight of thing i[u] by, weigh(y, x) the weights (past the last thing: the first's again, which do not count); -1: none weighs anything. What y told of it: `told`
    template <int SOME, class Ask, class Weigh> __device__ __forceinline__ int one_of(int many, unsigned kind, int& told, Ask ask, Weigh weigh) {
        float total = 0.f, hurry = 0.f; int mine = -1, mine1 = 0;
        for (int from = 0, round = 0; from < many; from += 32 * SOME, round++) {
            int i[SOME], y[SOME]; float x[SOME], sum = 0.f; bool on[SOME];
#pragma unroll
            for (int u = 0; u < SOME; u++) { const int k = from + lane + 32 * u; on[u] = k < many; i[u] = on[u] ? k : 0; }
            ask(i, y);
            fence();
            const uint4 r = philox4(key, s, at, 0x80000000u | kind << 16 | (unsigned)round); const float u1 = uniform_of(r.x); hurry = hurry_of(r.y);
            fence();
            weigh(y, x);
            fence();
#pragma unroll
            for (int u = 0; u < SOME; u++) x[u] = sum += on[u] ? x[u] : 0.f;
            total += sum;
            const float goal = u1 * total;                               // (the last ones have it with `sum` of all so far)
            if (goal < sum) {
                int u = 0;
#pragma unroll
                for (int a = 0; a < SOME - 1; a++) u += goal >= x[a];
                mine = i[u]; mine1 = y[u];
            }
        }
        const unsigned best = __reduce_max_sync(FULL, (__float_as_uint(hurry * total) & ~31u) | lane);
        told = __shfl_sync(FULL, mine1, best & 31);
        return best < 32u ? -1 : __shfl_sync(FULL, mine, best & 31);
    }
    // ... of numbers that lie one after another
    template <int SOME> __device__ __forceinline__ int one_of(const float* p, int many, unsigned kind) {
        int none;
        return one_of<SOME>(many, kind, none, [&](const int (&i)[SOME], int (&y)[SOME]) {
#pragma unroll
                for (int u = 0; u < SOME; u++) y[u] = __float_as_int(__ldg(p + i[u]));
            }, [&](const int (&y)[SOME], float (&x)[SOME]) {
#pragma unroll
                for (int u = 0; u < SOME; u++) x[u] = __int_as_float(y[u]);
            });
    }
};
template <bool TILES> __global__ void __launch_bounds__(NT, TILES ? 8 : 4) pf_tokens_kernel(const TokenArgs A) {                    // CTA: a warp a (sample, variable). (So many an SM: they wait for memory, and what they have in flight is registers)
    constexpr int SOME = TILES ? 4 : 8, LAST = TILES ? 1 : 8;
    const int lane = threadIdx.x & 31; const long long k = (long long)WARPS * blockIdx.x + (threadIdx.x >> 5);
    if (k >= (long long)A.samples * A.many) return;
    const int s = k / A.many, l = A.first + k % A.many; const DrawTokens& t = A.t; Picking P{A.key, (unsigned)s, (unsigned)l << 8 | (unsigned)lane, lane};
    const unsigned got = __ldg(reinterpret_cast<const unsigned*>(A.picked) + (long long)s * A.n + l); const int wants = __ldg(A.x + (long long)(s / A.each) * A.n + l);
    const DrawMore* const more = A.more + l; const float* const probs0 = reinterpret_cast<const float*>(__ldg(reinterpret_cast<const long long*>(&more->probs))); const long long step = __ldg(&more->step);
    const int row0 = __ldg(&more->row); const int4* const classes = reinterpret_cast<const int4*>(__ldg(reinterpret_cast<const long long*>(&more->classes)));
    P.fence();
    if (wants != -2 || got == NOTHING) return;
    const int j = got & 0xffff, a0 = __ldg(t.ptr + (got >> 16)), a1 = __ldg(t.ptr + (got >> 16) + 1); const float* const row = A.weights + (long long)(row0 + j) * t.width; const float* const probs = probs0 + j * step;
    int slot, token;
    if (P.one_of<SOME>(a1 - a0, 0, slot, [&](const int (&i)[SOME], int (&y)[SOME]) {
#pragma unroll
            for (int u = 0; u < SOME; u++) y[u] = __ldg(t.slots + a0 + i[u]);
        }, [&](const int (&y)[SOME], float (&x)[SOME]) {
#pragma unroll
            for (int u = 0; u < SOME; u++) x[u] = __ldg(row + y[u]);
        }) < 0) return;
    if (slot >= t.stored) token = __ldg(t.alone + slot - t.stored);
    else {                                                               // of a class of many: a super, a chunk, a tile of its tokens, then one of these
        const int4 c = __ldg(classes + slot); int chunks = (c.w + CHUNK - 1) / CHUNK, chunk = 0, tile = c.z, tiles = c.w;
        if (chunks > 32) {
            const int super = P.one_of<2>(row + t.supers + c.y, (chunks + CHUNK - 1) / CHUNK, 1);
            if (super < 0) return;
            chunk = CHUNK * super; chunks = min(CHUNK, chunks - chunk);
        }
        if (chunks > 1) { const int one = P.one_of<1>(row + t.sums + c.x + chunk, chunks, 2); if (one < 0) return; chunk += one; }
        tile += CHUNK * chunk; tiles = min(CHUNK, c.w - CHUNK * chunk);
        if constexpr (TILES) {
            if (tiles > 1) { const int one = P.one_of<1>(t.by_tile + (long long)(row0 + j) * t.across + tile, tiles, 3); if (one < 0) return; tile += one; }
            tiles = 1;
        }
        const int* const ids = t.tiles + 32ll * tile;
        if (P.one_of<LAST>(32 * tiles, 4, token, [&](const int (&i)[LAST], int (&y)[LAST]) {
#pragma unroll
                for (int u = 0; u < LAST; u++) y[u] = __ldg(ids + i[u]);
            }, [&](const int (&y)[LAST], float (&x)[LAST]) {
#pragma unroll
                for (int u = 0; u < LAST; u++) x[u] = __ldg(probs + max(y[u], 0));
#pragma unroll
                for (int u = 0; u < LAST; u++) x[u] = y[u] >= 0 ? up64(x[u]) : 0.f;
            }) < 0) return;
    }
    if (lane == 0) A.out[(long long)s * A.n + l] = token;
    if (P.seen == 1u) A.out[(long long)s * A.n + l] = token;             // (somebody reads it)
}

// -------------------------------------------------------------------------------------------------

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

// ptr, slots, alone, tiles, classes [groups][stored][4], int32: as `DrawTokens` has them; supers int32 [..][2] {the first chunk among the group's, how many}; by group {its first chunk of `part`, how many, its first super, how many}; part, fp32
// [chunks][latents]; starts: a group's first row of the masses
using DrawnTables = std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, std::vector<std::array<int64_t, 4>>, torch::Tensor, std::vector<int64_t>>;
// What a session keeps to draw with
struct Drawer {
    torch::Tensor pool; int stride = 0, shift = 0; std::vector<int> base;                         // the records, hashed or one a column; the number of every level's first column [n + 1]
    enum { UNTOLD, CLEARED, ALL }; std::vector<char> there; std::vector<int64_t> ways;          // what a level's records hold: anything, nothing or what some sample left, those of every column; how many steps these have [n]
    torch::Tensor first, edges;                                           // an automaton's steps by its columns, if they are not on the device already
    DrawTokens tokens{}; std::vector<torch::Tensor> keep; std::vector<int64_t> starts; torch::Tensor weights, classes, groups, by_tile;       // (keep: what `tokens` points at)
    static inline double QUICK_FROM = 1.;                                 // QUICK: for more samples than so many times those that a CTA of the other an SM holds
    int most = 0, count = 0; double drawn = 0., all = 0.;                 // the most latents of a group, the groups; the tokens drawn so far, the numbers that TILES reads
    static inline int64_t BYTES = 1 << 25;                                // of the records, hashed; twice as many where every column then has its own
    static inline double AHEAD = 1 << 23;                                 // RECORDS: what it may read by level, at most (0.35 us a MB, and it saves the first sample there 4 to 6 us)
    static inline double OFTEN = 2e-3; static constexpr int64_t LARGE = 1 << 26;            // TILES is made once so many tokens were drawn, by the numbers it reads (1.4 to 3 ps each; of many tokens at once it saves each 0.9 ns); the most
                                                                                            // bytes it may take
    std::vector<int> words;
    // what it goes from a set to a token by, under a session's parameters
    void take(const DrawnTables& t, const Sweep& s) {
        const auto& [ptr, slots, alone, tiles, classes1, supers, by_group, part, starts1] = t; const Chain& h = *s.c; const int64_t G = by_group.size(), only = alone.numel(), stored = G ? classes1.numel() / (4 * G) : 0;
        for (const torch::Tensor& x : {ptr, slots, alone, tiles, classes1, supers}) TORCH_CHECK(x.scalar_type() == torch::kInt && x.is_contiguous() && x.device().is_cuda(), "a draw's tables of tokens: int32");
        TORCH_CHECK(part.scalar_type() == torch::kFloat && part.dim() == 2 && part.is_contiguous() && s.masses.dim() == 2 && s.masses.is_contiguous() && (int64_t)starts1.size() == G, "a draw's tables of tokens: the masses");
        c10::cuda::CUDAGuard guard(s.theta.device());
        int64_t chunks = 0, wide = 0, rows = 0; std::vector<RowsGroup> of(G);
        for (int l = 0; l < h.n; l++) {
            const Level& v = h.levels[l]; const int g = s.group[l]; const auto& [c0, c1, u0, u1] = by_group[g];
            of[g] = {rd<float>(s.probs[v.layer]) + v.at, v.step, (int)starts1[g], v.N, (int)c0, (int)c1, (int)u0, (int)u1};
            chunks = std::max(chunks, c1); wide = std::max(wide, u1); most = std::max(most, v.N); rows = std::max<int64_t>(rows, starts1[g] + v.N);
        }
        const int64_t sums = (stored + only + 7) & ~7ll, first1 = (sums + chunks + 7) & ~7ll, width = (first1 + wide + 7) & ~7ll;
        weights = torch::empty({rows, width}, s.f32()); classes = classes1; starts = starts1; count = G; all = (double)rows * tiles.numel();
        groups = torch::empty({(int64_t)(sizeof(RowsGroup) * G)}, s.f32().dtype(torch::kByte));
        TORCH_CHECK(cudaMemcpyAsync(groups.data_ptr(), of.data(), sizeof(RowsGroup) * G, cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream()) == cudaSuccess, "a draw's groups");
        launch(pf_rows_kernel, 0, dim3(most, G), RowsArgs{static_cast<const RowsGroup*>(groups.data_ptr()), reinterpret_cast<const int2*>(rd<int>(supers)), rd<int>(alone), rd<float>(s.masses), rd<float>(part), weights.data_ptr<float>(),
                                                          (long long)s.masses.size(1), (int)stored, (int)only, (int)part.size(1), (int)sums, (int)first1, (int)width});
        tokens = {rd<int>(ptr), rd<int>(slots), rd<int>(alone), rd<int>(tiles), nullptr, (int)stored, (int)sums, (int)first1, (int)width, (int)(tiles.numel() / 32)};
        keep = {ptr, slots, alone, tiles};
    }
    // of variable l: its group's classes, its first latent's row
    void tell(DrawMore& m, int g) const { m.classes = reinterpret_cast<const int4*>(rd<int>(classes)) + (int64_t)g * tokens.stored; m.row = (int)starts[g]; }
    // the tokens of `warps` (sample, variable)s; the sum of every tile, once so many were drawn that it pays
    void choose(int64_t warps, TokenArgs A, const at::TensorOptions& f32) {
        drawn += (double)warps;
        if (!by_tile.defined() && tokens.across && drawn > OFTEN * all && 4 * weights.size(0) * (int64_t)tokens.across <= LARGE) {
            by_tile = torch::empty({weights.size(0), (int64_t)tokens.across}, f32);
            launch(pf_tiles_kernel, 0, dim3((tokens.across + CHUNK - 1) / CHUNK, (most + WARPS - 1) / WARPS, count), TilesArgs{static_cast<const RowsGroup*>(groups.data_ptr()), tokens.tiles, by_tile.data_ptr<float>(), tokens.across, tokens.across});
            tokens.by_tile = rd<float>(by_tile);
        }
        A.t = tokens; A.weights = rd<float>(weights);
        const dim3 grid((warps + WARPS - 1) / WARPS);
        if (tokens.by_tile) launch(pf_tokens_kernel<true>, 0, grid, A); else launch(pf_tokens_kernel<false>, 0, grid, A);
    }

    // room for the records of the columns numbered by `base`, whose levels have so many `ways` on, none of them there
    void begin(std::vector<int> base1, std::vector<int64_t> ways1, int bytes, const at::TensorOptions& options) {
        base = std::move(base1); ways = std::move(ways1);
        const int64_t columns = base.back(); stride = bytes; int64_t slots = columns; shift = 0;
        if (columns * bytes > 2 * BYTES) { int k = 2; while ((int64_t)bytes << (k + 1) <= BYTES) k++; slots = 1ll << k; shift = 32 - k; }
        pool = torch::empty({slots * bytes}, options.dtype(torch::kByte)); there.assign(ways.size(), shift ? CLEARED : UNTOLD);
        if (shift) clear(0, slots);
    }
    void clear(int64_t first, int64_t slots) const { TORCH_CHECK(cudaMemsetAsync(static_cast<char*>(pool.data_ptr()) + first * stride, 0xff, slots * stride, at::cuda::getCurrentCUDAStream()) == cudaSuccess, "a session's records"); }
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
        for (int l = low; l <= high; l++) if (there[l] != ALL) { fresh++; read += 8. * ways[l] * levels[l].N; }
        if (!shift && fresh > 2 && read <= AHEAD * fresh) {
            launch(kernels.all, tables_bytes(n), grid(base[high + 1] - base[low]), RecordsArgs{A, base[low], base[high + 1] - base[low]});
            std::fill(there.begin() + low, there.begin() + high + 1, (char)ALL);
        }
        for (int l = low, l1; l <= high; l = l1) {
            for (l1 = l + 1; l1 <= high && there[l1] == there[l]; l1++) {}
            if (there[l] == UNTOLD) { clear(base[l], base[l1] - base[l]); std::fill(there.begin() + l, there.begin() + l1, (char)CLEARED); }
        }
        if (quick) { A.stops = reinterpret_cast<int4*>(d + a_stops); launch(kernels.quick, tables_bytes(n), grid(samples), A); }
        launch(kernels.walk, tables_bytes(n), grid(samples), A);
        const int many = std::max(last1 - first1 + 1, 0);
        if (many) choose(samples * many, TokenArgs{{}, nullptr, A.more, A.x, A.picked, A.out, A.key, n, (int)samples, A.each, first1, many}, f32);
        return out;
    }
};

Drawer& Sweep::drawing() { if (!drawer) drawer = std::make_shared<Drawer>(); return *drawer; }

// The rows of a draw [B][n]: their first missing variable and the last wanted one (-1: none); `asked`: of every such row, the first, which stands behind given ones alone: at one column; `x`, as `DrawArgs` has it, given the tokens
struct DrawnRows {
    int64_t B; int n, least; std::vector<int> from, to; torch::Tensor asked; const bool* lacks; const bool* wants;
    DrawnRows(const torch::Tensor& missing, const torch::Tensor& wanted, int64_t B, int n) : B(B), n(n), least(n), from(B, n), to(B, -1), asked(torch::zeros({B, (int64_t)n}, torch::kBool)) {
        for (const torch::Tensor& t : {missing, wanted}) TORCH_CHECK(t.device().is_cpu() && t.scalar_type() == torch::kBool && t.is_contiguous() && t.dim() == 2 && t.size(0) == B && t.size(1) == n, "a draw's rows");
        lacks = missing.const_data_ptr<bool>(); wants = wanted.const_data_ptr<bool>(); bool* const asks = asked.data_ptr<bool>();
        for (int64_t b = 0; b < B; b++) {
            for (int t = 0; t < n; t++) if (lacks[b * n + t]) { from[b] = std::min(from[b], t); if (wants[b * n + t]) to[b] = t; }
            if (to[b] >= 0) { asks[b * n + from[b]] = true; least = std::min(least, from[b]); }
        }
    }
    std::vector<int> told(const std::vector<int64_t>& tokens) const {
        std::vector<int> x(B * n);
        for (int64_t k = 0; k < B * n; k++) x[k] = tokens[k] >= 0 ? (int)tokens[k] : wants[k] ? -2 : -1;
        return x;
    }
};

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
    Drawer& d = drawing(); const int K = q.K, W = q.W;
    TORCH_CHECK(d.tokens.ptr, "a draw: the tokens of the automaton's classes");
    if (!d.pool.defined()) {
        std::vector<int> base; std::vector<int64_t> ways;
        for (int l = 0; l < n; l++) { base.push_back(l * W); ways.push_back(f.at[(int64_t)l * (W + 1) + W] - f.at[(int64_t)l * (W + 1)]); }
        base.push_back(n * W); d.begin(std::move(base), std::move(ways), kernels.bytes, theta.options());
        std::vector<int> first(f.at.begin(), f.at.end()), steps(f.out); Parcel p; p.add(d.first, first); p.add(d.edges, steps); p.send(theta.device());
    }
    std::vector<DrawLevel> levels(n + 1, DrawLevel{}); std::vector<DrawMore> more(n, DrawMore{}); std::vector<DrawRow> rows(B); std::vector<DrawOwn> own;
    for (int l = least; l < n; l++) {
        const Level& v = h.levels[l];
        levels[l] = {l > least ? matrix(l, false) : nullptr, v.N, d.base[l]};
        more[l] = {masses_of(l), l + 1 < n ? q.free_at + (l + 1) * q.level1 : nullptr, rd<float>(probs[v.layer]) + v.at, v.step, l * (W + 1), 0, K, l + 1 == n};
    }
    q.walk_only();
    if (q.end > least) {                                                 // (what is below then, as far as something is observed, is a sample's own)
        own.resize(B * n);
        for (int64_t b = 0; b < B; b++) for (int l = std::max(from[b], least); l < std::min(q.end, n); l++) {
            DrawOwn& o = own[b * n + l]; const int64_t y = q.x[b * n + l];
            o.token = (int)y; o.sign = y >= 0 ? f.sign[h.kind[y]] : 0; o.at = -1;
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
    const torch::Tensor out = d.draw(kernels, A, h, levels, more, rows, own, r.told(q.x), group, f32());
    q.keep();
    return out;
}
#endif

}  // namespace

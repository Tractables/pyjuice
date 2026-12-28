// How a sample chooses one of many things as they weigh, by its threads together. Each sums the weights of its own and takes one of them by a uniform number; the sums, each over a waiting time of its own (exponential),
// race: the largest wins, and its thread tells the others what it has taken. One reduce, whatever the things. Random numbers: Philox, by the call's key, the sample, the place, the thread.
#pragma once
#include "logs.cuh"

namespace {

constexpr unsigned NOTHING = ~0u;        // a record's words, before it is written: as a float NaN
constexpr int HEAD_OF = 64;              // bytes of a record before its rows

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
// 2^64 x
__device__ __forceinline__ float up64(float x) { float y; asm("mul.f32 %0, %1, 0f5F800000;" : "=f"(y) : "f"(x)); return y; }              // (numbers under 2^-126 too, whatever the compiler's flags)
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

// Reads a Racing's `seen`, which keeps its loads together: into a word that nobody else looks at. (It is 1 once in some 30,000 times, clocks being alike: no word in use would do.)
__device__ __forceinline__ void keep(unsigned seen) { __shared__ unsigned nobody; if (seen == 1u) *const_cast<volatile unsigned*>(&nobody) = seen; }

// How a step goes: a record does not tell; to one of its likeliest terms; to one of the others
enum { NO_STEP, TOP_STEP, OTHER_STEP };
// The threads of a sample as they choose one of many things by what they weigh. P: its warps, 1 or 8; F: floats of a row a thread; T: a record's likeliest terms
template <int P, int F, int T> struct Racing {
    static constexpr int ME = 32 * P, ROWS = T + 1, ALL = ME * F, ROW = 4 * ALL;          // the threads of a sample; the most latents, a row's bytes of them
    static constexpr int ATONCE = F == 2 ? 8 : F == 4 ? 4 : 2, AHEAD = 4;                     // of a column's steps: whose rows are in flight at once; whose words, by a thread
    const int me, lane, w; unsigned (*const sT)[8]; int2 (*const sC)[8]; float (*const sM)[8]; int turn = 0; unsigned seen = 0;
    __device__ __forceinline__ Racing(int tid, unsigned (*sT)[8], int2 (*sC)[8], float (*sM)[8]) : me(P == 1 ? tid & 31 : tid), lane(tid & 31), w(tid >> 5), sT(sT), sC(sC), sM(sM) {}
    template <class X> __device__ __forceinline__ static X get(const X* p) { return __ldg(p); }

    // Nothing is moved across it, neither a load to behind the first use of another nor a use to before the last load, as long as somebody reads `seen` (`keep`): a step's loads then make one round trip
    __device__ __forceinline__ void fence() { unsigned c; asm volatile("mov.u32 %0, %%clock;" : "=r"(c)); seen ^= c; }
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
    // The sum of a thread's numbers t[k] m[r][k], and one of these as they weigh, k + F r (v: uniform)
    __device__ __forceinline__ static float mine(const float (&t)[F], const float (&m)[ROWS][F], float v, int& item) {
        float c[ROWS * F], sum = 0.f;
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
#pragma unroll
            for (int k = 0; k < F; k++) c[r * F + k] = sum += t[k] * m[r][k]; }
        const float goal = v * sum; item = 0;                            // (less than the sum: some number that is not 0 goes past it)
#pragma unroll
        for (int k = 0; k < ROWS * F - 1; k++) item += goal >= c[k];
        return sum;
    }
    // One of all threads' numbers: {its latent, r}
    __device__ __forceinline__ unsigned choose(const float (&t)[F], const float (&m)[ROWS][F], float hurry, float v, int2& got) {
        int item; const float sum = mine(t, m, v, item);
        return win(hurry * sum, make_int2(latent(item % F), item / F), got);
    }
    __device__ __forceinline__ int pick(int r, const int2 (&top)[T], int2& to) const {
        to = top[0];
#pragma unroll
        for (int k = 1; k < T; k++) { to.x = r == k ? top[k].x : to.x; to.y = r == k ? top[k].y : to.y; }
        return r == T ? OTHER_STEP : TOP_STEP;
    }
    __device__ __forceinline__ bool agreed(bool mine) {                  // (what thread 0 knows)
        if constexpr (P == 1) return __shfl_sync(FULL, (int)mine, 0);
        else { turn ^= 1; if (me == 0) sC[turn][0].x = mine; __syncthreads(); return sC[turn][0].x; }
    }
    // ---- what a record's rows are made of: numbers by latent of one term after another, log2 (NEG: none), relative to the largest of all, 2^scale -- a row for each of the T terms of the largest numbers (`best`, by size), one for the
    // others together. They come in any order: what is there is made smaller when a larger one comes
    __device__ __forceinline__ static void nothing(float (&best)[T], float& scale, float (&m)[ROWS][F], int2 (&top)[T]) {
        scale = NEG;
#pragma unroll
        for (int r = 0; r < T; r++) { best[r] = NEG; top[r] = make_int2(-2, 0); }
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
#pragma unroll
            for (int k = 0; k < F; k++) m[r][k] = 0.f; }
    }
    __device__ __forceinline__ void add(float (&y)[ATONCE][F], int2 (&to)[ATONCE], float (&best)[T], float& scale, float (&m)[ROWS][F], int2 (&top)[T]) {
        float x[ATONCE], most = scale;
#pragma unroll
        for (int c = 0; c < ATONCE; c++) { x[c] = NEG;
#pragma unroll
            for (int k = 0; k < F; k++) x[c] = fmaxf(x[c], y[c][k]); }
        most_of(x);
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
    template <class X> __device__ __forceinline__ static void swap(X& a, X& b) { const X c = a; a = b; b = c; }
    // the rows of a record that begins at `rec`
    __device__ __forceinline__ void rows_to(char* rec, const float (&m)[ROWS][F]) const {
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            float* const p = reinterpret_cast<float*>(rec + HEAD_OF + r * ROW);
            if constexpr (F == 2) *reinterpret_cast<float2*>(p + 2 * me) = make_float2(m[r][0], m[r][1]);
            else {
#pragma unroll
                for (int q = 0; q < F / 4; q++) *reinterpret_cast<float4*>(p + 4 * (me + ME * q)) = make_float4(m[r][4 * q], m[r][4 * q + 1], m[r][4 * q + 2], m[r][4 * q + 3]); }
        }
    }
};

}  // namespace

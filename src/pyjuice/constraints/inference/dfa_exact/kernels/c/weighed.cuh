// WEIGHED TOKENS ("soft evidence"; prefix.cu, which this is a part of). Besides what its input nodes say, every token weighs a number of a row's own at a variable, w(v): under a latent it is q(v) = p(v) w(v) / Z. Such a row is a circuit of its
// own; and with what it observes told alike -- an observed variable has the one token --, one with nothing observed. So all that is new of it are the masses of the automaton's sets of classes, a variable's its own; by these the sweeps and the
// walks go as in every other circuit (`Sweep::masses_of`). And at the end the tokens:
//
//   WEIGHED SETS    once a row: every list of classes under every latent, from the classes' masses, which the passes make under weights too
//   WEIGHED TOKENS  a CTA a string's variable: a class of its set; of a class of many tokens one of these, as p(v) w(v): of all the class has, or, where some tokens alone have a weight, of these
#pragma once
#include "racing.cuh"

namespace {

struct WeighedVar {
    const float* probs; long long step;                                  // its latents' distributions p, `step` apart
    const long long* rows;                                               // [N]: their rows of the classes' masses, and of `norm`
    const float* logw; const int* ids;                                   // log w [width]: of the first tokens, or of `ids`; none: every token weighs 1
    const float* alone; const float* given_w;                            // log w of the only tokens, of the one that the row observes (none: 0)
    float* out;                                                          // [lists][N]: the sets' masses, log2
    int N, width, given, token, over, pad;                               // given: the class, as the lists have it, of the token that the row observes (-1: it is missing), and that one; over: whether it is over Z
};
struct WeighedArgs {
    const WeighedVar* vars; const float* mass; const float* norm;        // the classes' masses [rows][columns], over Z already, and log Z [rows] (none: 0), natural logs
    const int* ptr; const int* slots; const int* alone;                  // the lists, the only tokens (`DrawTokens`)
    const int* tiles; const int2* classes; const int* kind;              // the tokens by class, 32 a tile (-1: none); a stored class's {first tile, how many}; a token's stored class (-1: an only token)
    const int* x; const int* picked; long long* out; unsigned long long key;                                       // as `TokenArgs` has them
    long long columns; int lists, stored, n, strings, each, first, many, rows;                                     // rows: of how many rows of the evidence `vars` tells one after another (0: of all rows alike)
};

constexpr int LISTED = 16;               // (list, latent)s a thread
__global__ void __launch_bounds__(NT) pf_weighed_sets_kernel(const WeighedArgs A) {                            // CTA (NT LISTED (list, latent)s, variable)
    const WeighedVar v = A.vars[blockIdx.y]; const int all = A.lists * v.N, end = min(all, NT * LISTED * ((int)blockIdx.x + 1));
    for (int i = NT * LISTED * blockIdx.x + threadIdx.x; i < end; i += NT) {
        const int k = i / v.N, j = i - k * v.N, e0 = __ldg(A.ptr + k), e1 = __ldg(A.ptr + k + 1); const long long row = __ldg(v.rows + j); const float* const probs = v.probs + j * v.step;
        const float z = A.norm ? __ldg(A.norm + row) : 0.f;
        if (v.given >= 0) {
            bool has = false;
            for (int e = e0; e < e1 && !has; e++) has = __ldg(A.slots + e) == v.given;
            v.out[i] = has ? logp(__ldg(probs + v.token)) + ((v.given_w ? __ldg(v.given_w) : 0.f) - (v.over ? z : 0.f)) * LOG2E : NEG;
            continue;
        }
        Acc a; a.clear();
        for (int e = e0; e < e1; e += 8) {
            int x[8]; float y[8], w[8];
#pragma unroll
            for (int u = 0; u < 8; u++) x[u] = e + u < e1 ? __ldg(A.slots + e + u) : -1;
#pragma unroll
            for (int u = 0; u < 8; u++) {
                const bool one = x[u] >= A.stored; w[u] = one && v.alone ? __ldg(v.alone + x[u] - A.stored) : 0.f;
                y[u] = x[u] < 0 ? 0.f : one ? __ldg(probs + __ldg(A.alone + x[u] - A.stored)) : __ldg(A.mass + row * A.columns + x[u]);
            }
#pragma unroll
            for (int u = 0; u < 8; u++) if (x[u] >= 0) a.add(x[u] < A.stored ? y[u] * LOG2E : logp(y[u]) + (w[u] - z) * LOG2E);
        }
        v.out[i] = a.log();
    }
}

// One of `many` things by all threads of a CTA, SOME each at once: weigh(r, x) says what a thread's things of round r weigh, those numbered `thing(r, u)`, all things together about 1 (no warp-wide operation). A thread keeps its sums in shared
// memory, after every so many rounds; they race by the last ones; the winner goes back to where its own pass a uniform part of it. -1: none weighs anything
constexpr int KEPT_SUMS = 32, SOME_OF = 16;
__device__ __forceinline__ int thing(int r, int u) { return threadIdx.x + NT * (SOME_OF * r + u); }
template <class Weigh> __device__ __forceinline__ int one_of_all(int many, const WeighedArgs& A, int s, int l, unsigned kind, float (*sums)[NT], unsigned* best, int* found, Weigh& weigh) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, rounds = (many + NT * SOME_OF - 1) / (NT * SOME_OF), every = (rounds + KEPT_SUMS - 1) / KEPT_SUMS; float total = 0.f, x[SOME_OF];
    if (tid == 0) *found = -1;
    for (int r = 0; r < rounds; r++) {
        weigh(r, x);
#pragma unroll
        for (int u = 0; u < SOME_OF; u++) total += x[u];
        if ((r + 1) % every == 0 || r + 1 == rounds) sums[r / every][tid] = total;
    }
    const uint4 p = philox4(A.key, (unsigned)s, (unsigned)l << 8 | (unsigned)tid, 0x80000000u | kind << 16); const float hurry = hurry_of(p.x), uniform = uniform_of(p.y);
    const unsigned mine = __reduce_max_sync(FULL, (__float_as_uint(hurry * total) & ~31u) | lane);
    if (lane == 0) best[w] = mine;
    __syncthreads();
    int first = 0;
    for (int k = 1; k < WARPS; k++) first = best[k] > best[first] ? k : first;
    if (w == first && lane == (int)(best[first] & 31u) && best[first] >= 32u) {
        const float goal = uniform * total; int g = 0, got = -1; const int last = (rounds - 1) / every;
        while (g < last && !(sums[g][tid] > goal)) g++;
        float c = g ? sums[g - 1][tid] : 0.f;
        for (int r = g * every; r < rounds && got < 0; r++) {            // (the same sums again)
            weigh(r, x);
            for (int u = 0; u < SOME_OF && got < 0; u++) { c += x[u]; if (c > goal) got = thing(r, u); }
        }
        *found = got;
    }
    __syncthreads();
    return *found;
}
// p(v) w(v) as a part of 2^all: p, however small, times 2^64, and the rest, which is under 2^86 wherever p is something
__device__ __forceinline__ float part_of(float p, float logw, float all) { return up64(p) * ex2(fminf(logw * LOG2E - all - 64.f, 100.f)); }

__global__ void __launch_bounds__(NT) pf_weighed_tokens_kernel(const WeighedArgs A) {                          // CTA: a (string, variable)
    __shared__ float sS[KEPT_SUMS][NT]; __shared__ unsigned sB[WARPS]; __shared__ int sF[2];
    const long long k = blockIdx.x; const int s = k / A.many, l = A.first + k % A.many;
    if (s >= A.strings) return;
    const unsigned got = __ldg(reinterpret_cast<const unsigned*>(A.picked) + (long long)s * A.n + l); const int wants = __ldg(A.x + (long long)(s / A.each) * A.n + l);
    if (wants != -2 || got == NOTHING) return;
    const WeighedVar v = A.vars[(A.rows ? (long long)(s / A.each) * A.n : 0) + l]; const int j = got & 0xffff, a0 = __ldg(A.ptr + (got >> 16)), a1 = __ldg(A.ptr + (got >> 16) + 1); const long long row = __ldg(v.rows + j); const float* const probs = v.probs + j * v.step;
    const float* const mass = A.mass + row * A.columns; const float all = __ldg(v.out + (long long)(got >> 16) * v.N + j), z = (A.norm ? __ldg(A.norm + row) : 0.f) * LOG2E;
    auto by_class = [&](int r, float (&x)[SOME_OF]) {
        int c[SOME_OF]; float p[SOME_OF], w[SOME_OF];
#pragma unroll
        for (int u = 0; u < SOME_OF; u++) { const int i = thing(r, u); c[u] = i < a1 - a0 ? __ldg(A.slots + a0 + i) : -1; }
#pragma unroll
        for (int u = 0; u < SOME_OF; u++) {
            const bool one = c[u] >= A.stored; w[u] = one && v.alone ? __ldg(v.alone + c[u] - A.stored) : 0.f;
            p[u] = c[u] < 0 ? 0.f : one ? __ldg(probs + __ldg(A.alone + c[u] - A.stored)) : __ldg(mass + c[u]);
        }
#pragma unroll
        for (int u = 0; u < SOME_OF; u++) x[u] = c[u] < 0 ? 0.f : c[u] >= A.stored ? part_of(p[u], w[u], all + z) : ex2(p[u] * LOG2E - all);
    };
    const int slot = one_of_all(a1 - a0, A, s, l, 0u, sS, sB, sF, by_class);
    if (slot < 0) return;
    const int c = __ldg(A.slots + a0 + slot); int token;
    if (c >= A.stored) token = __ldg(A.alone + c - A.stored);
    else {
        const float whole = __ldg(mass + c) * LOG2E + z;                 // (over Z the class weighs 2^its mass)
        if (v.ids) {                                                     // those that have a weight, of the class
            auto by_id = [&](int r, float (&x)[SOME_OF]) {
                int id[SOME_OF], of[SOME_OF]; float p[SOME_OF], w[SOME_OF];
#pragma unroll
                for (int u = 0; u < SOME_OF; u++) { const int i = thing(r, u); id[u] = i < v.width ? __ldg(v.ids + i) : -1; w[u] = i < v.width ? __ldg(v.logw + i) : NEG; }
#pragma unroll
                for (int u = 0; u < SOME_OF; u++) { const int y = max(id[u], 0); of[u] = __ldg(A.kind + y); p[u] = __ldg(probs + y); }
#pragma unroll
                for (int u = 0; u < SOME_OF; u++) x[u] = id[u] >= 0 && of[u] == c ? part_of(p[u], w[u], whole) : 0.f;
            };
            const int i = one_of_all(v.width, A, s, l, 1u, sS, sB, sF + 1, by_id);
            if (i < 0) return;
            token = __ldg(v.ids + i);
        } else {                                                         // the class's tokens, those of the next round asked for beside this one's weights
            const int2 of = __ldg(A.classes + c); const int* const tiles = A.tiles + 32ll * of.x; const int many = 32 * of.y; int have = -1, next[SOME_OF];
            auto ask = [&](int r) {
#pragma unroll
                for (int u = 0; u < SOME_OF; u++) { const int i = thing(r, u); next[u] = i < many ? __ldg(tiles + i) : -1; }
                have = r;
            };
            auto by_tile = [&](int r, float (&x)[SOME_OF]) {
                if (have != r) ask(r);
                int id[SOME_OF]; float p[SOME_OF], w[SOME_OF];
#pragma unroll
                for (int u = 0; u < SOME_OF; u++) id[u] = next[u];
                ask(r + 1);
#pragma unroll
                for (int u = 0; u < SOME_OF; u++) { const int y = max(id[u], 0); p[u] = __ldg(probs + y); w[u] = !v.logw ? 0.f : __ldg(v.logw + min(y, v.width - 1)); }
#pragma unroll
                for (int u = 0; u < SOME_OF; u++) x[u] = id[u] >= 0 && (!v.logw || id[u] < v.width) ? part_of(p[u], w[u], whole) : 0.f;
            };
            const int i = one_of_all(many, A, s, l, 1u, sS, sB, sF + 1, by_tile);
            if (i < 0) return;
            token = __ldg(tiles + i);
        }
    }
    if (threadIdx.x == 0) A.out[(long long)s * A.n + l] = token;
}

// What a drawer keeps of the row (`Sweep::weigh`)
struct Weighed { WeighedArgs a{}; std::vector<torch::Tensor> keep; };

}  // namespace

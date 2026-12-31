// SLOTS in a session's questions (`evidence.cuh`, which this is a part of; prefix.cu, GATED). The tokens that a variable of a sample can have are K slots', each as likely under a latent as that sample says: what a
// Codpular HMM emits. No parameters say what a token weighs then, so a session is told all of it (`Session::for_sweeps` of chain.cu): the masses of the sets and signs, a variable's its own, as under other evidence, and the
// slots' weights, by which
//
//   GIVEN SLOTS  what a token that a row observes weighs under the latents: that of its slot (none has it: nothing)
//   SLOT ROWS    a CTA some slots of a target: of the vectors, as the sweep leaves them, that of the way the slot's token leads, times what the slot weighs, by p(evidence, constraint); then to where a row of all tokens has
//                the token, or, of candidates, for each the slot that has it, most often the one that lies where it does
//
// Its sums between latents are a sample's own as well: they are told as gates of parameters that are all 1 (`open`, `norm`: as NORMS leaves them).
#pragma once
#include "table.cuh"

namespace {

// The slots of a row's variable: their weights [K][N], what these add up to [N], log2, their tokens [K] (none: the slots are the tokens) and the table to find a token's slot by; a token of the row's, and where what it weighs goes [N]
struct SlotOf { const float* weigh; const float* sum; const int* ids; const int* tokens; const unsigned short* spots; float* out; int token, pad[3]; };
static_assert(sizeof(SlotOf) == 64);
struct GivenSlotsArgs { const SlotOf* of; int K, N; };
// a token's slot (-1: none has it)
__device__ __forceinline__ int slot_in(const SlotOf& v, int K, int token) { return token < 0 ? -1 : v.ids ? slot_of(v.tokens, v.spots, token) : token < K ? token : -1; }
__global__ void __launch_bounds__(NT) pf_given_slots_kernel(const GivenSlotsArgs A) {                          // CTA (NT latents, given token)
    const SlotOf v = A.of[blockIdx.y]; const int j = NT * blockIdx.x + threadIdx.x;
    if (j >= A.N) return;
    const int k = slot_in(v, A.K, v.token);
    v.out[j] = k < 0 ? NEG : __ldg(v.weigh + (long)k * A.N + j) - __ldg(v.sum + j);
}

constexpr int SOME_SLOTS = 64;
// of: by target its variable's slots; logs: the vectors [..][N], log2; row [targets][2]: its map from the classes to its vectors, its first one; map [maps][C] (-1: none), kind [V]: a token's class; total [targets]: p(evidence,
// constraint), log2; out [targets][KC], natural logs, each target's at `place` (none: in order); the candidates: a target's `from` there on, `stride` apart (none: out is of all tokens, KC = V, -inf but where a slot has one)
struct SlotRowsArgs {
    const SlotOf* of; const float* logs; const int* row; const short* map; const int* kind; const float* total; float* out; const int* place; const long long* from; const int* tokens; const long long* wide; long long stride;
    int K, N, C, V, KC, pad;
};
__global__ void __launch_bounds__(NT) pf_slot_rows_kernel(const SlotRowsArgs A) {                              // CTA (SOME_SLOTS slots, or candidates, target)
    __shared__ int sT[SOME_SLOTS], sK[SOME_SLOTS], sE[SOME_SLOTS]; __shared__ float sM[NT], sA[NT];                                 // the tokens (-1: none), their slots and vectors (-1: none)
    const int tid = threadIdx.x, u = tid & (SOME_SLOTS - 1), q = tid / SOME_SLOTS, r = blockIdx.y, k = SOME_SLOTS * blockIdx.x + u, rows = NT / SOME_SLOTS; const SlotOf v = A.of[r]; const bool all = !A.tokens && !A.wide;
    if (!q) {
        int token = -1, slot = -1;
        if (all && k < A.K) { token = v.ids ? __ldg(v.ids + k) : k < A.V ? k : -1; slot = token < 0 ? -1 : k; }
        if (!all && k < A.KC) {
            const long long at = __ldg(A.from + r) + k * A.stride, x = A.wide ? __ldg(A.wide + at) : (long long)__ldg(A.tokens + at);
            token = x >= 0 && x < A.V ? (int)x : -1;
            slot = token >= 0 && v.ids && k < A.K && __ldg(v.ids + k) == token ? k : slot_in(v, A.K, token);
        }
        const int2 at = __ldg(reinterpret_cast<const int2*>(A.row) + r); const int way = slot < 0 ? -1 : (int)__ldg(A.map + (long)at.x * A.C + __ldg(A.kind + token));
        sT[u] = token; sK[u] = slot; sE[u] = way < 0 ? -1 : at.y + way;
    }
    __syncthreads();
    Acc a; a.clear();
    if (const int e = sE[u]; e >= 0) {                                   // (each of `rows` threads some of the latents)
        const float* const x = A.logs + (long)e * A.N; const float* const y = v.weigh + (long)sK[u] * A.N;
        for (int j = q; j < A.N; j += 8 * rows) {
            float l[8], w[8], z[8];
#pragma unroll
            for (int i = 0; i < 8; i++) { const int c = j + i * rows; const bool on = c < A.N; l[i] = on ? __ldg(x + c) : NEG; w[i] = on ? __ldg(y + c) : NEG; z[i] = on ? __ldg(v.sum + c) : 0.f; }
#pragma unroll
            for (int i = 0; i < 8; i++) a.add(l[i] + w[i] - z[i]);
        }
    }
    sM[tid] = a.m; sA[tid] = a.a;
    __syncthreads();
    if (q || (all ? sT[u] < 0 : k >= A.KC)) return;
#pragma unroll
    for (int i = 1; i < rows; i++) a.add(Acc{sM[i * SOME_SLOTS + u], sA[i * SOME_SLOTS + u]});
    const float whole = __ldg(A.total + r), x = a.log();
    A.out[(long)(A.place ? __ldg(A.place + r) : r) * A.KC + (all ? sT[u] : k)] = x == NEG || whole == NEG ? NEG : fminf((x - whole) * LN2, 0.f);
}

}  // namespace

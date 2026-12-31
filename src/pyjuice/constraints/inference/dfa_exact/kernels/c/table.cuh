// A table to find by a token the slot that stands for it, of a list of at most half as many as it has places: a token (-1: an empty place) is at hashed(it), or as soon after as there was room; its slot
// beside it. The first places come once more behind the last. `ch_order_kernel` of chain.cu makes it, for each list
#pragma once

namespace {

constexpr int HASH = 2048, WINDOW = 8;   // its places, those looked at at a time
__device__ __forceinline__ unsigned hashed(int token) { return (unsigned)token * 2654435761u >> 21; }
// a token's slot in a list's table (-1: none has it)
__device__ __forceinline__ int slot_of(const int* tokens, const unsigned short* spots, int token) {
    for (unsigned h = hashed(token);; h = (h + WINDOW) & (HASH - 1)) {
        int t[WINDOW], s[WINDOW], found = -2;
#pragma unroll
        for (int i = 0; i < WINDOW; i++) { t[i] = __ldg(tokens + h + i); s[i] = __ldg(spots + h + i); }
#pragma unroll
        for (int i = WINDOW - 1; i >= 0; i--) found = t[i] == token ? s[i] : t[i] < 0 ? -1 : found;
        if (found > -2) return found;
    }
}

}  // namespace

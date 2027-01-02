// RATE: what decoding asks of a batch whose slots' weights nobody keeps (chain.cu, which this is a part of): targets that are each its row's first missing token, where all strings come to one column, which the host knows. An item is TILE slots
// of a target. A block makes their weights under every node, as EMIT does (`Products`), with the same bits; adds what a string has weighed until it is there, the outsides that PREFIX leaves, and what stands below the column that the slot's
// class leads to, of F; and adds these up over the nodes in the order that SCORES has: the answers that these give of kept weights, to the bit.
//
// In shared memory (`rate_words`): the factors, and what is the same for all slots that lead to a column [W][64].
//
// As some blocks of QUESTION (HERE) a tile asks for nothing that others make until it has multiplied its factors: then it waits for PREFIX's notes, and for F. And it asks for the few things that say where others are before it asks for the 80 KB of
// these, factors, table and first terms: whatever a multiprocessor asks for next comes after them (the two look-ups of a thread behind its factors took 2,900 cycles, and 500 before them).
#pragma once

namespace {

__host__ __device__ __forceinline__ constexpr int rate_words(int W) { return FACTORS + 64 * W; }
// book: of `Book`, `sheet` a list, its slots' classes from `sorted` on; q [targets][width]: by slot, or by token (`tokens`)
struct Rates { const u16* book; float* q; int tiles, sheet, sorted, width, tokens; };
struct Notes { const long long* notes; const int* done; int ups, turn; };                                                               // (`Asked`'s)

// By NE threads, tile `tile` of the targets `it`, `it` + step, .. < items. target(k): {the sample, the level | its column + 1 << 16 (0: no string comes there), the variable, its number}; own(k): what the variable from + k has of its own
template <bool HERE, class Target, class Owns> __device__ __forceinline__ void rate_block(const ChainArgs& c, const Slots& S, const Rates& A, const Target& target, const Owns& own, const int from, float* const raw, const int tid, const int tile, int it, const int step, const int items,
                                                                                          const Notes& others = {}) {
    const auto sync = [] { if constexpr (HERE) { const int k = 1 + threadIdx.x / NE; asm volatile("bar.sync %0, %1;" :: "r"(k), "n"(NE) : "memory"); } else __syncthreads(); };
    const Products<true> p(S.of, raw, tid, tile); const int lane = p.lane, h = p.h, n0 = p.n0, c0 = p.c0, W = c.s.W, K = c.s.K; float4* const sG = reinterpret_cast<float4*>(raw + FACTORS);
    // the factors of sample b at variable t; whether the slots have a prior
    const auto factors = [&](int t, long b) {
        const Own s = own(t - from); p.ask(s.A[1] + b * s.sA[1], s.B[1] + b * s.sB[1], s.C ? s.C + b * s.sC : nullptr); return s.C != nullptr;
    };
    int4 y = target(it); bool prior = false, asked = false; int col[8]; p.columns(S.of, col);
#pragma unroll 1
    for (;;) {
        // what does not go by others' work. to: the columns that the thread's slots lead to, a byte each (255: none)
        float4 th[8], v[8]; unsigned to[2] = {0u, 0u};
        {
            const long list = c.list(y.x, y.z), first = c.table(y.x, y.z) * S.cols; const int column = (y.y >> 16 & 0xff) - 1; const u16* const m = A.book + list * A.sheet; const int P = __ldg(m); unsigned k[4]; int n[8];
#pragma unroll
            for (int u = 0; u < 4; u++) k[u] = c0 + p.slot(2 * u) < K ? __ldg(reinterpret_cast<const unsigned*>(m + A.sorted + c0 + p.slot(2 * u))) : ~0u;
            if (!asked) { prior = factors(y.z, y.x); COMMIT_GROUP(); }
#pragma unroll
            for (int j = 0; j < 8; j++) { const int of = k[j >> 1] >> 16 * (j & 1) & 0xffff; n[j] = of < P && column >= 0 ? __ldg(c.nxt + (list * W + column) * c.kinds + of) : -1; }
            p.numbers(S.logs, th);
#pragma unroll
            for (int j = 0; j < 8; j++) v[j] = S.cols ? __ldg(reinterpret_cast<const float4*>(S.P + (first + col[j]) * 64 + n0)) : all4(0.f);
#pragma unroll
            for (int j = 0; j < 8; j++) to[j >> 2] |= (unsigned)(n[j] & 255) << 8 * (j & 3);
        }
        WAIT_GROUPS(0);
        sync();
        p.multiply(v);
        // what stands at the thread's first place of sG: asked for where nobody has to make it yet, then the weights
        const long b = y.x; const int l = y.y & 0xffff, u0 = tid < 16 * W ? tid : 0; const float* const F = l + 1 < c.NL ? c.F + ((c.sF ? b * c.NL : 0) + l + 1) * c.cols * 64 : nullptr;
        const float* const outs = HERE ? nullptr : c.out + (b * c.NL + l) * c.outs * 64; const long long* const notes = others.notes + b * (NOTE / 2); const After under{HERE && others.ups ? others.done + (others.ups > 1 ? b : 0) : nullptr, others.turn};
        Word note[4]; float4 f, g = all4(0.f); const bool now = !HERE || !under.word;
        if constexpr (HERE) {
#pragma unroll
            for (int i = 0; i < 4; i++) note[i] = look(notes + 32 * (i & 1) + 2 * (u0 & 15) + (i >> 1));                                // (as `find` has them)
        } else f = __ldg(reinterpret_cast<const float4*>(outs) + (u0 & 15));
        if (F && now) g = got<HERE>(reinterpret_cast<const float4*>(F) + u0);
        const float4 z = __ldg(reinterpret_cast<const float4*>(c.Z + c.table(b, y.z) * 64 + n0));
        p.weigh(v, th, prior);
        if (tid < 16 * W) {
            if constexpr (HERE) { f = make_float4(note[0].when(others.turn), note[1].when(others.turn), note[2].when(others.turn), note[3].when(others.turn)); if (F && !now) { wait(under); g = got<true>(reinterpret_cast<const float4*>(F) + u0); } }
            sG[u0] = add4(g, f);
#pragma unroll 1
            for (int u = tid + NE; u < 16 * W; u += NE) sG[u] = add4(F ? got<HERE>(reinterpret_cast<const float4*>(F) + u) : all4(0.f), f);                                                                                 // (the same four nodes, of another column)
        }
        sync();                                                          // (the factors are read, and the table is there)
        const int number = y.w; const long list = c.list(b, y.z);
        it += step; const bool more = it < items; if (more) { y = target(it); prior = factors(y.z, y.x); asked = true; }
        COMMIT_GROUP();
        // a slot's terms, relative to the largest, added up as SCORES adds them: two nodes', then those 32, 16, .. further on
        float m[8]; float2 x[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int q = to[j >> 2] >> 8 * (j & 3) & 255; const float4 g = q != 255 ? sG[16 * q + h] : all4(NEG), y = add4(g, v[j]); v[j] = make_float4(y.x - z.x, y.y - z.y, y.z - z.z, y.w - z.w);
            m[j] = fmaxf(fmaxf(v[j].x, v[j].y), fmaxf(v[j].z, v[j].w));
        }
        // over the 16 lanes that have a slot's nodes among them: at every step a lane hands on what it has of half of its slots, and is left with one; of the largest, which all need, they then tell one another the same way back
        const bool s3 = h & 8, s2 = h & 4, s1 = h & 2; float m4[4], m2[2], m1; float2 x4[4], x2[2], x1;
#pragma unroll
        for (int j = 0; j < 4; j++) m4[j] = fmaxf(s3 ? m[4 + j] : m[j], shx(s3 ? m[j] : m[4 + j], 8));
#pragma unroll
        for (int j = 0; j < 2; j++) m2[j] = fmaxf(s2 ? m4[2 + j] : m4[j], shx(s2 ? m4[j] : m4[2 + j], 4));
        m1 = fmaxf(s1 ? m2[1] : m2[0], shx(s1 ? m2[0] : m2[1], 2)); m1 = fmaxf(m1, shx(m1, 1)); m1 = m1 == NEG ? 0.f : m1;
        { const float y = shx(m1, 2); m2[0] = s1 ? y : m1; m2[1] = s1 ? m1 : y; }
#pragma unroll
        for (int j = 0; j < 2; j++) { const float y = shx(m2[j], 4); m4[j] = s2 ? y : m2[j]; m4[2 + j] = s2 ? m2[j] : y; }
#pragma unroll
        for (int j = 0; j < 4; j++) { const float y = shx(m4[j], 8); m[j] = s3 ? y : m4[j]; m[4 + j] = s3 ? m4[j] : y; }
#pragma unroll
        for (int j = 0; j < 8; j++) x[j] = two(ex2(v[j].x - m[j]) + ex2(v[j].y - m[j]), ex2(v[j].z - m[j]) + ex2(v[j].w - m[j]));
#pragma unroll
        for (int j = 0; j < 4; j++) { const float2 on = s3 ? x[4 + j] : x[j], off = s3 ? x[j] : x[4 + j]; x4[j] = two(on.x + shx(off.x, 8), on.y + shx(off.y, 8)); }
#pragma unroll
        for (int j = 0; j < 2; j++) { const float2 on = s2 ? x4[2 + j] : x4[j], off = s2 ? x4[j] : x4[2 + j]; x2[j] = two(on.x + shx(off.x, 4), on.y + shx(off.y, 4)); }
        { const float2 on = s1 ? x2[1] : x2[0], off = s1 ? x2[0] : x2[1]; x1 = two(on.x + shx(off.x, 2), on.y + shx(off.y, 2)); x1 = two(x1.x + shx(x1.x, 1), x1.y + shx(x1.y, 1)); }
        const int k = c0 + p.slot((s3 ? 4 : 0) + (s2 ? 2 : 0) + s1);
        if (!(h & 1) && k < K) {
            const float total = HERE ? find_total(notes, lane, others.turn) : __ldg(c.total + b), a = x1.x + x1.y, y = m1 + lg(a) - total, out = total == NEG || a == 0.f ? NEG : y > 0.f ? 0.f : y * LN2;                             // (a token that is the only one: rounding)
            const int place = A.tokens && S.ids ? __ldg(S.ids + list * K + k) : k; if (place >= 0 && place < A.width) A.q[(long)number * A.width + place] = out;
        }
        if (!more) return;
    }
}

// .. in a launch of its own, after PREFIX's: a block every `step`-th target. told, or brought: the targets [items], what the variables from `from` on have of their own
constexpr int RATED = (4096 - (int)sizeof(ChainArgs) - (int)sizeof(Slots) - (int)sizeof(Rates) - 32) / 4;
struct RateArgs { ChainArgs c; Slots s; Rates r; const int* brought; int from, items, step; alignas(16) int told[RATED]; };
static_assert(sizeof(RateArgs) <= 4096);
__global__ void __launch_bounds__(NE, 2) ch_rate_kernel(const RateArgs A) {
    extern __shared__ __align__(16) float raw[];
    rate_block<false>(A.c, A.s, A.r, [&](int k) { return words_of<int4>(A.brought, A.told, 4 * k); }, [&](int k) { return words_of<Own>(A.brought, A.told, 4 * A.items + k * OWN); }, A.from, raw, threadIdx.x, blockIdx.x % A.r.tiles, blockIdx.x / A.r.tiles, A.step, A.items);
}

}  // namespace

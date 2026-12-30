// Any question about ANY circuit under an automaton of MANY columns (prefix.cu, which this is a part of, in a module of its own: CIRCUITS and WIDE): what `regions.cuh` makes where there are few, of the same
// regions, by the same steps. But of the pairs of columns at its two boundaries a region joins thousands, up to a million, and a sample can be at a handful of them.
//
// The host follows a sample's columns where they are few (`Few`), as a chain's (`wide.cuh`), else it may be at any. A sample's values of a region have a row each for the pairs, whichever are fewest, of
//
//   ALL       all that the region joins, by their first column, then the second (those with nothing observed, every sample's: always)
//   FIRSTS    of these, a few first columns'
//   SECONDS   ... a few second columns', by this one, then the first
//   GRID      every one of a few first columns with every one of a few second ones, joined or not
//
// A HEAD on the device keeps which, and of what columns, for the questions to come. What a region joins lies there as bits, both ways, and how many are before every word of them: a row is found by its columns.
//
// The targets are told as a chain's: their variable's steps of the automaton in PARTS, some of one class set each, then the signs' vectors, the sums of the parts they are in; or, where few steps lead on from where
// a sample is, by WAYS, which the host sorts. What stands beside a step is a row of its leaf's `out`: the column it leads from and the one it leads to.
#pragma once
#include "regions.cuh"
#include "wide.cuh"

namespace {

enum Order { ALL, FIRSTS, SECONDS, GRID };
// The pairs of columns that regions between two boundaries join: where the bits begin of the second columns that every first one is joined to [firsts][words], of the first ones that every second one is
// [seconds][back_words] (`RegionsWideArgs::bits`; `ranks` as these); where among `firsts` how many rows are before every first column's, and every second one's, in the order of these; how many columns
struct SpanT { int next, back, first, last, firsts, seconds, words, back_words; };
// Where the values of a region lie, floats, and what their rows are of: `firsts` columns, then from the next multiple of eight on `seconds`; the rows before those of each (but of a GRID)
struct HeadT { long long at; int order, firsts, seconds, pad[3]; unsigned short list[LIST]; int base[LIST]; };
// A sample of a region that is made, as `MemberT`; the order of its rows, of how many columns, and where these begin in `lists`, the rows before those of each in `bases` (of a GRID: the second ones, in `lists`)
struct PlaceT { int region, b, offset, rows, at, token, sign, order, firsts, seconds, list, base; };
static_assert(sizeof(SpanT) == 32 && sizeof(HeadT) == 416 && sizeof(PlaceT) == 48);
// a target's ints: {what its class sets weigh, log2}, {where its parts' vectors go, its signs'}, {its variable's leaf, the sample, the latents}, {its variable's first part, or -1 - where its own begin, how many}, {its first entry, the row
// of `ln`, its signs' first, how many vectors it has, its ways among `own` (-1: a vector a sign)}
struct TargetT { long long weight, scratch, to; int leaf, b, N, part0, parts, entry, row, signs0, vectors, own, pad[4]; };
static_assert(sizeof(TargetT) == 80);
__host__ __device__ constexpr int eights(int n) { return (n + 7) & ~7; }
// (a room begins with its rows' columns, `first | second << 16`)
__host__ __device__ constexpr int wide_pair_units(int rows) { return (rows + UNIT - 1) / UNIT; }

// live [B + 1][n + 1]: where the list begins among `lists` of the columns that a sample can be at, how many they are first (-1: any). piece: what `place` notes, a warp each {member, the first of 32 of what its rows are in the
// order of}. heads [1 + B][2: inside, beside][regions] (`place_among`). member: which signs a class set has [sets][member_words]; parts .. own: `WideArgs`', but that `own`'s steps are rows
struct RegionsWideArgs : StepArgs {
    const RegionT* regions; const Source* sources; const SpanT* spans; const Word* bits; const unsigned short* ranks; const int* firsts; const WorkT* works; const PlaceT* members; const int2* step; const int2* piece;
    const unsigned* nothing; HeadT* heads; const int* live; const unsigned short* lists; const int* bases;
    const int* set_first; const int* sets; const unsigned* member; const int4* parts; const int* part_steps; const int* sign_first; const int* sign_parts; const int* own;
    int pieces, R, B, n, W, D, words, member_words, sources_most, slots, root;
    const GateT* gate; const float* gates; long long apart; int factors; // GATED: `RegionArgs`'
    // the values that a sample reads
    __device__ __forceinline__ const HeadT* head(int r, int beside, int b) const {
        const bool every = b == B || __ldg(nothing + (2l * b + beside) * words + (r >> 5)) >> (r & 31) & 1;
        return heads + (2l * place_among(every ? B : b, B) + beside) * R + r;
    }
};

// which of n columns in order q is (-1: none of them); they lie from a multiple of eight on
__device__ __forceinline__ int index_of(const unsigned short* list, int n, int q) {
    for (int i = 0; i < n; i += 8) {
        const int4 x = *reinterpret_cast<const int4*>(list + i); const int two[4] = {x.x, x.y, x.z, x.w}; int at = -1;
#pragma unroll
        for (int j = 0; j < 4; j++) { if ((two[j] & 0xffff) == q && i + 2 * j < n) at = i + 2 * j; if ((int)((unsigned)two[j] >> 16) == q && i + 2 * j + 1 < n) at = i + 2 * j + 1; }
        if (at >= 0) return at;
    }
    return -1;
}
// values, as a step holds what their head says
struct Held {
    const HeadT* head; long long at; int order, firsts, seconds, pad;
    __device__ __forceinline__ void take(const HeadT* h) { head = h; const int4 a = *reinterpret_cast<const int4*>(h); at = (long long)address<const char>(a.x, a.y); order = a.z; firsts = a.w; seconds = h->seconds; }
    // the row of columns a and c, which are of the span's (-1: there is none: the region does not join them, or it is of others)
    __device__ __forceinline__ int row(const RegionsWideArgs& A, const SpanT& g, int a, int c) const {
        if (order == GRID) { const int i = index_of(head->list, firsts, a), j = index_of(head->list + eights(firsts), seconds, c); return i < 0 || j < 0 ? -1 : i * seconds + j; }
        const bool second = order == SECONDS; const int x = second ? c : a, y = second ? a : c; int before = order == ALL ? 0 : index_of(head->list, second ? seconds : firsts, x);
        if (before < 0) return -1;
        before = order == ALL ? __ldg(A.firsts + g.first + x) : head->base[before];
        const long word = (second ? g.back + (long)x * g.back_words : g.next + (long)x * g.words) + (y >> 6); const Word some = __ldg(A.bits + word); const int rank = __ldg(A.ranks + word);
        return some >> (y & 63) & 1 ? before + rank + __popcll(some & ((1ull << (y & 63)) - 1)) : -1;
    }
};

struct WideRegionStep : RegionSteps<WideRegionStep> {
    const RegionsWideArgs& A; PlaceT* sM1; SpanT* sC; Held* sB; int2* sL2; Word* sW; unsigned short* sJ; int* sK;
    // the step's members; the columns of its sources' operands [sources][2]; the values of these that each member reads [slots][sources][2]; the columns that it can be at between them {where they begin in `lists`,
    // how many (-1: any)} [slots][sources]; of a row and a source the columns between that both operands are joined to [rows][sources][D], how many before every word. A leaf's class set by row (-1: none takes it on)

    static int own(int rows, int inputs, int outputs, int sources, int slots, int edges, int D, bool kept, int factors) {           // bytes
        return common(rows, inputs, outputs, sources, edges, kept, factors) + slots * (sizeof(PlaceT) + sources * (2 * sizeof(Held) + 8)) + sources * 2 * sizeof(SpanT) + rows * (sources * 10 * D + 4) + 7 * 16;
    }
    __device__ WideRegionStep(const RegionsWideArgs& A, char* p, int tid) : RegionSteps(A, p, tid), A(A) {
        auto take = [&](int bytes) { char* const at = p; p += (bytes + 15) & ~15; return at; };
        const int S1 = A.sources_most;
        sR = reinterpret_cast<RegionT*>(take(sizeof(RegionT))); sS = reinterpret_cast<Source*>(take(S1 * sizeof(Source))); sF = reinterpret_cast<int*>(take(4 * A.rows * (S1 + 1)));
        sO = reinterpret_cast<unsigned char*>(take(A.rows)); sI = reinterpret_cast<unsigned char*>(take(A.inputs / 4));
        sG = reinterpret_cast<float*>(take(GATED ? 4 * A.rows * A.factors : 0)); sH = reinterpret_cast<float*>(take(GATED ? 4 * A.rows * A.outputs : 0));
        sM1 = reinterpret_cast<PlaceT*>(take(A.slots * sizeof(PlaceT))); sC = reinterpret_cast<SpanT*>(take(2 * S1 * sizeof(SpanT))); sB = reinterpret_cast<Held*>(take(2 * A.slots * S1 * sizeof(Held))); sL2 = reinterpret_cast<int2*>(take(8 * A.slots * S1));
        sW = reinterpret_cast<Word*>(take(8 * A.rows * S1 * A.D)); sJ = reinterpret_cast<unsigned short*>(take(2 * A.rows * S1 * A.D)); sK = reinterpret_cast<int*>(take(4 * A.rows)); sV = reinterpret_cast<float*>(p);
    }
    __device__ __forceinline__ int sample(int r) const { return sM1[sO[r]].b; }

    // The heads of all that this question makes, and its rows' columns, before any step asks: a warp a piece, a lane one of what the rows are in the order of; and the CTAs wait for one another
    __device__ __forceinline__ void place(int me) const {
        for (long k = (long)me * WARPS + w; k < A.pieces; k += (long)A.G * WARPS) {
            const int2 p = __ldg(A.piece + k); const int4* const h = reinterpret_cast<const int4*>(A.members + p.x); const int4 a = __ldg(h), b = __ldg(h + 1), c = __ldg(h + 2);
            const PlaceT m{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w}; const int4* const g4 = reinterpret_cast<const int4*>(A.spans + (m.region >> 1)); const int4 g0 = __ldg(g4), g1 = __ldg(g4 + 1);
            const SpanT g{g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w}; HeadT* const to = A.heads + (2l * place_among(m.b, A.B) + (m.region & 1)) * A.R + (m.region >> 1); int* const pairs = reinterpret_cast<int*>(A.values + (long)m.at * UNIT);
            if (!p.y) {
                const long long at = (long long)(m.at + wide_pair_units(m.rows)) * UNIT;
                if (lane == 0) { to->at = at; to->order = m.order; to->firsts = m.firsts; to->seconds = m.seconds; }
                const int one = m.order == SECONDS ? m.seconds : m.order == ALL ? 0 : m.firsts;
                for (int i = lane; i < one; i += 32) { to->list[i] = __ldg(A.lists + m.list + i); if (m.order != GRID) to->base[i] = __ldg(A.bases + m.base + i); }
                for (int i = lane; m.order == GRID && i < m.seconds; i += 32) to->list[eights(m.firsts) + i] = __ldg(A.lists + m.base + i);
            }
            const int j = p.y + lane;
            if (m.order == GRID) { if (j < m.rows) pairs[j] = __ldg(A.lists + m.list + j / m.seconds) | __ldg(A.lists + m.base + j % m.seconds) << 16; continue; }
            const bool second = m.order == SECONDS;
            if (j >= (second ? m.seconds : m.order == ALL ? g.firsts : m.firsts)) continue;
            const int x = m.order == ALL ? j : __ldg(A.lists + m.list + j), many = second ? g.back_words : g.words; int row = m.order == ALL ? __ldg(A.firsts + g.first + j) : __ldg(A.bases + m.base + j);
            const Word* const from = A.bits + (second ? g.back : g.next) + (long)x * many;
            for (int z = 0; z < many; z += 4) {
                Word some[4];
#pragma unroll
                for (int i = 0; i < 4; i++) some[i] = z + i < many ? __ldg(from + z + i) : 0;
#pragma unroll 1
                for (int i = 0; i < 4; i++) for (Word y = some[i]; y; y &= y - 1) { const int q = 64 * (z + i) + __ffsll(y) - 1; pairs[row++] = second ? q | x << 16 : x | q << 16; }
            }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) { int* const all = A.done + A.levels; atomicAdd(all, 1); while (*const_cast<const volatile int*>(all) < A.G); }
        __threadfence();
        __syncthreads();
    }

    // What step k says, and all that it takes before the values: while the steps before are being made
    __device__ __forceinline__ void fetch(int k) {
        const int D = A.D, F = A.sources_most + 1; const int2 cut = begin(k, A.members, sM1); const int row0 = cut.x;
        __syncthreads();
        shapes(cut.y);
        if (tid < rows) {                                                // (row k: whose it is, then its columns)
            const int at = row0 + tid; int u = 0;
            for (int i = 1; i < A.slots; i++) if (from1 + i < s.end && sM1[i].offset <= at) u = i;
            const PlaceT& m = sM1[u]; const int mine = at - m.offset;
            sQ[tid] = make_int2(reinterpret_cast<const int*>(A.values + (long)m.at * UNIT)[mine], (int)(((long)(m.at + wide_pair_units(m.rows)) * UNIT + (long)mine * (sum ? n_outputs : n_inputs)) >> 2)); sO[tid] = u;
        }
        for (int i = tid; i < 16 * S; i += NT) { const Source& c = sS[i >> 4]; const int r = i & 8 ? c.rb : c.ra; reinterpret_cast<int*>(sC)[i] = r < 0 ? 0 : __ldg(reinterpret_cast<const int*>(A.spans + r) + (i & 7)); }
        for (int x = tid; x < A.slots * S; x += NT) {
            const int u = x / S, i = x - u * S; const Source& c = sS[i]; int2 list = make_int2(0, -1);
            if (from1 + u < s.end) {
                const int b = sM1[u].b, from = c.mid < 0 ? -1 : __ldg(A.live + (long)b * (A.n + 1) + c.mid);
                if (from >= 0) list = make_int2(from + 1, __ldg(A.lists + from));
                sB[2 * (u * A.sources_most + i)].take(A.head(c.ra, down, b));
                if (c.rb >= 0) sB[2 * (u * A.sources_most + i) + 1].take(A.head(c.rb, 0, b));
            }
            sL2[u * A.sources_most + i] = list;
        }
        for (int x = tid; x < (S << lt) * D; x += NT) sW[x] = 0;
        __syncthreads();
        if constexpr (SCALED) if (gated) take_gates();
        // the bits of the columns that an operand joins to the one it shares with row r
        auto joined = [&](int r, int i, int second) {
            const Source& c = sS[i]; const SpanT& g = sC[2 * i + second]; const int of = c.of >> 2 * second, p = of & 1 ? (unsigned)sQ[r].x >> 16 : sQ[r].x & 0xffff;
            return A.bits + (of & 2 ? g.back + (long)p * g.back_words : g.next + (long)p * g.words);
        };
        for (int x = tid; x < (S << lt) * D; x += NT) {                  // (the columns between: any)
            const int t = x / D, z = x - t * D, r = t & (A.rows - 1), i = t >> lt;
            if (r >= rows || sS[i].mid < 0 || sL2[sO[r] * A.sources_most + i].y >= 0 || z >= (sS[i].of & 2 ? sC[2 * i].back_words : sC[2 * i].words)) continue;
            sW[x] = __ldg(joined(r, i, 0) + z) & __ldg(joined(r, i, 1) + z);
        }
        for (int x = tid; x < (S << lt) * LIST; x += NT) {               // (.. a few)
            const int t = x / LIST, e = x - t * LIST, r = t & (A.rows - 1), i = t >> lt;
            if (r >= rows) continue;
            const int2 list = sL2[sO[r] * A.sources_most + i];
            if (e >= list.y) continue;
            const int m = __ldg(A.lists + list.x + e);
            if (__ldg(joined(r, i, 0) + (m >> 6)) & __ldg(joined(r, i, 1) + (m >> 6)) & 1ull << (m & 63)) atomicOr(sW + t * D + (m >> 6), 1ull << (m & 63));
        }
        if (!S && !down && tid < rows) {                                 // (a leaf's: the class set that leads from the one column to the other, if the sample's token is one of its)
            const PlaceT& m = sM1[sO[tid]]; const int a = sQ[tid].x & 0xffff, c = (unsigned)sQ[tid].x >> 16; const int4* const h = reinterpret_cast<const int4*>(A.spans + s.region); const int next = __ldg(h).x, many = __ldg(h + 1).z;
            const long word = next + (long)a * many + (c >> 6); const Word some = __ldg(A.bits + word); int set = -1;
            if (some >> (c & 63) & 1) set = __ldg(A.sets + __ldg(A.set_first + (long)sR->var * (A.W + 1) + a) + __ldg(A.ranks + word) + __popcll(some & ((1ull << (c & 63)) - 1)));
            if (set >= 0 && m.token >= 0 && !(__ldg(A.member + (long)set * A.member_words + (m.sign >> 5)) >> (m.sign & 31) & 1)) set = -1;
            sK[tid] = set;
        }
        __syncthreads();
        for (int x = tid; x < S << lt; x += NT) if ((x & (A.rows - 1)) < rows) {
            const int r = x & (A.rows - 1), i = x >> lt; int many = sS[i].mid < 0;
            for (int z = 0; z < D; z++) { sJ[x * D + z] = (unsigned short)many; many += __popcll(sW[x * D + z]); }
            sF[r * F + i] = many;
        }
        __syncthreads();
        const int most = edges_begin();
        const int parts = 8 * D;                                         // (a lane eight of the columns between, for a row and a source)
        for (int x = tid; x < (S << lt) * parts; x += NT) {
            const int t = x / parts, r = t & (A.rows - 1), i = t >> lt, part = x - t * parts, z = part >> 3, shift = 8 * (part & 7);
            if (r >= rows) continue;
            const Source& c = sS[i]; const Held& a = sB[2 * (sO[r] * A.sources_most + i)]; const Held& b = (&a)[1]; const int first = sQ[r].x & 0xffff, second = (unsigned)sQ[r].x >> 16; int2* const e = sE + r * A.edges;
            int at = sF[r * F + i]; const long long a0 = a.at + (down ? c.skip : -c.k0), b0 = b.at - (down ? 0 : c.k0);
            if (c.mid < 0) { if (part == 0) { const int y = a.row(A, sC[2 * i], first, second); e[at] = make_int2(y < 0 ? NONE : (int)((a0 + (long)y * c.wa) >> 2), NONE); } continue; }
            const Word some = sW[t * D + z]; unsigned left = some >> shift & 0xff;
            if (!left) continue;
            at += sJ[t * D + z] + __popcll(some & ((1ull << shift) - 1));
            const int shared_a = c.of & 1 ? second : first, shared_b = c.of & 4 ? second : first;
            for (; left; left &= left - 1) {
                const int m = 8 * part + __ffs(left) - 1, ya = c.of & 2 ? a.row(A, sC[2 * i], m, shared_a) : a.row(A, sC[2 * i], shared_a, m), yb = c.of & 8 ? b.row(A, sC[2 * i + 1], m, shared_b) : b.row(A, sC[2 * i + 1], shared_b, m);
                e[at++] = ya < 0 || yb < 0 ? make_int2(NONE, NONE) : make_int2((int)((a0 + (long)ya * c.wa) >> 2), (int)((b0 + (long)yb * c.wb) >> 2));
            }
        }
        share(most);
        __syncthreads();
    }

    // the value of a leaf's four nodes from k on for row r, before the evidence beside it
    __device__ __forceinline__ float4 leaf(int r, int k) const {
        const int set = sK[r], token = sM1[sO[r]].token;
        if (set < 0) return all4(NEG);
        return token >= 0 ? logp4(across4(sR->probs + token + k * sR->step, (int)sR->step)) : ask4(sR->sets + (long)set * n_inputs + k);
    }
};

// A target's steps, each a warp's parts or signs, for some latents (`WideAsked`, but that a step of the automaton is a row)
struct RegionsAsked {
    const RegionsWideArgs& A; const SweepArgs& Q; const int tid, lane, w; TargetT a; float* const sW; int* const sP;                 // (the warps' shares; the rows of their parts)
    int r, k0, k, turn, first, many, set; bool on; const float* values;
    static constexpr int own() { return 4 * WARPS + 4 * PART * WARPS + 64; }
    __device__ RegionsAsked(const RegionsWideArgs& A, const SweepArgs& Q, char* raw, int tid) : A(A), Q(Q), tid(tid), lane(tid & 31), w(tid >> 5), sW(reinterpret_cast<float*>(raw)), sP(reinterpret_cast<int*>(raw) + WARPS) {}
    __device__ __forceinline__ void fetch(int target, int phase, int piece) {
        r = target; const int4* const p = reinterpret_cast<const int4*>(Q.asked + (long)r * (sizeof(TargetT) / 4)); int4* const to = reinterpret_cast<int4*>(&a);
#pragma unroll
        for (int i = 0; i < (int)sizeof(TargetT) / 16; i++) to[i] = __ldg(p + i);
        k0 = piece % Q.across * WIDE; turn = piece / Q.across; k = k0 + 4 * lane; first = many = set = 0; on = false;
        const int i = WARPS * turn + w; Held h; h.take(A.head(a.leaf, 1, a.b)); values = A.values + h.at;
        if (phase == PARTS) {
            if (i >= a.parts) return;
            on = true;
            if (a.part0 < 0) { const int* const p = A.own - 1 - a.part0 + 3 * i; set = __ldg(p); first = __ldg(p + 1); many = __ldg(p + 2); return; }
            const int4 x = __ldg(A.parts + a.part0 + i); set = x.x; first = x.y; many = x.z;
            const int4* const g4 = reinterpret_cast<const int4*>(A.spans + a.leaf); const int4 g0 = __ldg(g4), g1 = __ldg(g4 + 1); const SpanT g{g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
            const int e = lane < many ? __ldg(A.part_steps + first + lane) : 0, row = lane < many ? h.row(A, g, e & 0xffff, (unsigned)e >> 16) : -1; const unsigned live = __ballot_sync(FULL, row >= 0);
            if (row >= 0) sP[PART * w + __popc(live & ((1u << lane) - 1))] = row;
            many = __popc(live);                                         // (`wait`'s barrier comes before these are read)
        } else if (phase == SIGNS_OF) {
            if (i < a.vectors) { first = __ldg(A.sign_first + a.signs0 + i); many = __ldg(A.sign_first + a.signs0 + i + 1) - first; on = true; }
        } else if (phase == WAYS_OF) {
            if (i < a.vectors) { const int e0 = __ldg(A.own + a.own + i); first = a.own + a.vectors + 1 + e0; many = __ldg(A.own + a.own + i + 1) - e0; on = true; }
        }
    }
    // the sum of `many` vectors [..][N] of those from `x` on, for the lane's latents: `which` of them (HERE: in shared memory)
    template <bool HERE> __device__ __forceinline__ float4 sum(const float* x, const int* which) const {
        const bool mine = on && k < a.N; Acc4 v; v.clear();
        for (int j = 0; mine && j < many; j += 8) {
            int p[8]; float4 y[8];
#pragma unroll
            for (int u = 0; u < 8; u++) p[u] = j + u < many ? HERE ? which[j + u] : __ldg(which + j + u) : -1;
#pragma unroll
            for (int u = 0; u < 8; u++) y[u] = p[u] >= 0 ? load4(x + (long)p[u] * a.N + k) : all4(NEG);
#pragma unroll
            for (int h = 0; h < 8; h += 4) { const float4 z[4] = {y[h], y[h + 1], y[h + 2], y[h + 3]}; v.add(z); }
        }
        return mine ? v.log() : all4(NEG);
    }
    // of the parts, their vectors; and what they are of p(evidence, constraint)
    __device__ __forceinline__ void parts(int piece) {
        const float4 y = a.part0 < 0 ? sum<false>(values, A.own + first) : sum<true>(values, sP + PART * w); Acc all; all.clear();
        if (on && k < a.N) {
            if (a.own < 0) store4(Q.moved + a.scratch + (long)(WARPS * turn + w) * a.N + k, y);
            const float4 z = add4(y, ask4(reinterpret_cast<const float*>(a.weight) + (long)set * a.N + k)); all.add(z.x); all.add(z.y); all.add(z.z); all.add(z.w);
        }
        const float x = lanes_log(all);
        if (lane == 0) sW[w] = x;
        __syncthreads();
        if (w) return;
        Acc s; s.clear(); s.add(lane < WARPS ? sW[lane] : NEG);
        const float z = lanes_log(s);
        if (lane == 0) Q.part[(long)r * Q.blocks + piece] = z;
    }
    // vector `turn` w's: of a sign, its parts'; of a way, its steps'
    __device__ __forceinline__ void vector(int phase) const {
        if (!on) return;
        const float4 y = phase == SIGNS_OF ? sum<false>(Q.moved + a.scratch, A.sign_parts + first) : sum<false>(values, A.own + first);
        const int g = WARPS * turn + w; const float top = wmax(fmaxf(max4(y), LOW)); const long at = a.to + (long)g * a.N + k;
        if (k < a.N) store4(Q.logs + at, y);
        if (Q.across > 1) { if (lane == 0) atomicMax(Q.peak + a.entry + g, ordered(top)); return; }
        if (k < a.N) store4(Q.vec + at, amount4(y, top));
        if (lane == 0) Q.top[a.entry + g] = top;
    }
    // the sum of what the parts are (its first piece), and, where the latents were shared, the vectors as exponentials
    __device__ __forceinline__ void close(int piece) const {
        if (!piece && !w) {
            Acc s; s.clear();
            for (int i = lane, n = (a.parts + WARPS - 1) / WARPS * Q.across; i < n; i += 32) s.add(*const_cast<const volatile float*>(Q.part + (long)r * Q.blocks + i));
            const float y = lanes_log(s);
            if (lane == 0) { Q.total[r] = y; if (Q.ln) Q.ln[a.row] = y * LN2; }
        }
        const int g = WARPS * turn + w;
        if (Q.across == 1 || g >= a.vectors) return;
        const float top = fmaxf(unordered(*const_cast<const volatile int*>(Q.peak + a.entry + g)), LOW); const long at = a.to + (long)g * a.N + k;
        if (k < a.N) store4(Q.vec + at, amount4(load4(Q.logs + at), top));
        if (k0 + lane == 0) Q.top[a.entry + g] = top;
    }
};

template <bool FINE> __global__ void __launch_bounds__(NT, 2) pf_regions_wide_kernel(const RegionsWideArgs A, const SweepArgs Q) {                            // CTA: steps in turn, a region's or a target's
    extern __shared__ __align__(16) float raw[];
    const int tid = threadIdx.x, me = blockIdx.x;
    WideRegionStep s(A, reinterpret_cast<char*>(raw), tid); RegionsAsked t(A, Q, reinterpret_cast<char*>(raw), tid);
    s.place(me);
    for (int k = me; k < A.count; k += A.G) {
        const int4* const h = reinterpret_cast<const int4*>(A.works + __ldg(A.step + k).x); const int4 a = __ldg(h), b = __ldg(h + 1);     // (a target's: its phase, its number)
        if (a.x >= 0) { s.fetch(k); s.wait(s.level, s.s.before); if (s.sum) s.run<FINE>(); else s.terms(); }
        else {
            const int piece = k - b.w; s.level = b.y; t.fetch(a.y, a.x, piece); s.wait(b.y, b.z);
            if (a.x == PARTS) t.parts(piece); else if (a.x == CLOSE) t.close(piece); else t.vector(a.x);
        }
        s.tell_done();
    }
    if (A.root < 0) return;
    s.wait(A.levels, A.last);                                            // (p(evidence, constraint): what the root makes of all)
    if (!tid) for (int b = me; b < A.B; b += A.G) { const float x = *const_cast<const volatile float*>(A.values + A.head(A.root, 0, b)->at); Q.total[b] = x; if (Q.ln) Q.ln[b] = x * LN2; }
}

// -------------------------------------------------------------------------------------------------

// A circuit's regions, and an automaton of many columns
struct WideCircuit : Net {
    struct Span : SpanT { int64_t pairs; int most, back_most; };         // (how many it joins, the most of a first column, of a second)
    std::vector<Span> spans; std::vector<int> span;                      // the distinct ones; a region's
    std::vector<Word> bits; std::vector<unsigned short> ranks; std::vector<int> firsts, most;                                // `RegionsWideArgs`'; by source, the most edges of a row
    torch::Tensor d_sources, d_spans, d_bits, d_ranks, d_firsts, d_sets;
    static constexpr int64_t WORDS_MOST = 1 << 26, PAIRS_MOST = 1 << 25; // (512 MB of bits)
    const Span& of(int r) const { return spans[span[r]]; }
    // The most edges that a row of a region has of all its sources, at most: by its first column, how many an operand joins to it, of every source the one's that shares it; or by its second (once found, kept)
    mutable std::vector<int> found;
    int edges_of(int r, int down) const {
        if (found.empty()) found.assign(2 * regions.size(), -1);
        int& most1 = found[2 * r + down];
        if (most1 >= 0) return most1;
        const RegionT& g = told[r]; std::array<std::vector<int>, 2> sum{std::vector<int>(width[g.i], 0), std::vector<int>(width[g.j], 0)};
        for (int k = down ? down0[r] : up0[r], end = down ? down0[r + 1] : up0[r + 1]; k < end; k++) {
            const Source& c = sources[k];
            if (c.mid < 0) { for (auto& s : sum) for (int& x : s) x++; continue; }
            for (int x : {0, 1}) {                                       // (either operand shares one of the row's columns)
                const Span& s = of(x ? c.rb : c.ra); const bool second = sides[k].first[x] == 2; const int* const at = firsts.data() + (second ? s.last : s.first); std::vector<int>& to = sum[c.of >> 2 * x & 1];
                for (size_t q = 0; q < to.size(); q++) to[q] += at[q + 1] - at[q];
            }
        }
        return most1 = std::min(*std::max_element(sum[0].begin(), sum[0].end()), *std::max_element(sum[1].begin(), sum[1].end()));
    }
    int D() const { return (W + 63) / 64; }
    // Whether a CTA has room for the largest step that any question can need, of four rows and as few outputs as a step ever makes: a region's with nothing observed. Else a question in the middle of a session would
    // be others' to answer, who begin it all anew and hold their own values beside these
    bool steps_fit(torch::Device dev) const {
        c10::cuda::CUDAGuard guard(dev); Cut cut; cut.begin(std::max(most_nodes, most_children)); int in = 4, out = 4, many = 1, longest = 1;
        auto range = [&](int r, int down) { return down ? std::array<int, 2>{down0[r], down0[r + 1]} : std::array<int, 2>{up0[r], up0[r + 1]}; };
        auto edges = [&](int r, int down) { int e = 0; const auto [k0, k1] = range(r, down); for (int k = k0; k < k1; k++) e += sources[k].mid < 0 ? 1 : std::min(most[k], width[sources[k].mid]); return e; };                          // (at most)
        for (int r = 0; r < (int)told.size(); r++) for (int down : {0, 1}) {
            const RegionT& g = told[r]; const auto [k0, k1] = range(r, down); many = std::max(many, k1 - k0); longest = std::max(longest, edges(r, down));
            if (g.kind == SUM) { in = std::max(in, fours(down ? g.N : g.C)); out = std::max(out, fours(down ? g.C : g.N)); }
        }
        using Kernel = void (*)(RegionsWideArgs, SweepArgs); const Kernel kernel = pf_regions_wide_kernel<false>; out = std::min(out, 1 << cut.splits.back());
        auto fit = [&](int e) { return room_for(reinterpret_cast<const void*>(kernel), whole_kb(WideRegionStep::own(4, in, out, many, 4, e, D(), false, 0))).first > 0; };
        if (fit(longest)) return true;
        for (int r = 0; r < (int)told.size(); r++) for (int down : {0, 1}) if (!fit(edges(r, down)) && !fit(edges_of(r, down))) return false;
        return true;
    }

    WideCircuit(std::vector<Region> regions1, std::vector<Term> terms1, std::vector<int> width1, int W, const Table& a, torch::Device dev) : Net(std::move(regions1), std::move(terms1), std::move(width1), W) {
        const int R = regions.size(); int64_t all = 0; span.assign(R, -1);
        // regions between the same boundaries join the same; so do those of two that do, and variables of the same steps
        std::map<std::array<int, 2>, int> between; std::map<std::array<int, 4>, int> made; std::vector<int> count;
        for (int r = 0; r < R; r++) {
            const Region& g = regions[r]; const auto [at, fresh] = between.emplace(std::array<int, 2>{g.i, g.j}, (int)spans.size());
            if (!fresh) { span[r] = at->second; continue; }
            const int A = width[g.i], C = width[g.j]; const int* const steps = a.first[0].data() + (int64_t)g.i * (this->W + 1); const Term* const t = g.kind == LEAF ? nullptr : &terms[term[r]];
            const auto [same, other] = made.emplace(t ? std::array<int, 4>{span[t->left], span[t->right], -1, -1} : std::array<int, 4>{steps[0], steps[this->W], A, C}, (int)spans.size());
            if (!other) { span[r] = at->second = same->second; continue; }
            Span s{}; s.firsts = A; s.seconds = C; s.words = (C + 63) >> 6; s.back_words = (A + 63) >> 6; s.next = bits.size(); s.back = s.next + A * s.words; s.first = firsts.size(); s.last = s.first + A + 1;
            if ((int64_t)bits.size() + (int64_t)A * s.words + (int64_t)C * s.back_words > WORDS_MOST) { fits = false; return; }
            bits.resize(bits.size() + (size_t)A * s.words + (size_t)C * s.back_words, 0); ranks.resize(bits.size(), 0); firsts.resize(firsts.size() + A + C + 2, 0);
            Word* const next = bits.data() + s.next; Word* const back = bits.data() + s.back;
            if (!t) for (int q = 0; q < A; q++) for (int e = steps[q]; e < steps[q + 1]; e++) { const int c = a.edges[0][e] >> 16; next[(int64_t)q * s.words + (c >> 6)] |= 1ull << (c & 63); }
            else {
                const Span& u = spans[span[t->left]]; const Span& v = spans[span[t->right]];
                for (int q = 0; q < A; q++) for (int z = 0; z < u.words; z++) for (Word x = bits[u.next + (int64_t)q * u.words + z]; x; x &= x - 1) {
                    const Word* const from = bits.data() + v.next + (64ll * z + __builtin_ctzll(x)) * v.words; Word* const to = next + (int64_t)q * s.words;
                    for (int y = 0; y < s.words; y++) to[y] |= from[y];
                }
            }
            count.assign(C, 0); int* const first = firsts.data() + s.first; int* const last = firsts.data() + s.last;
            for (int q = 0; q < A; q++) {
                int row = 0;
                for (int z = 0; z < s.words; z++) {
                    ranks[s.next + (int64_t)q * s.words + z] = row;
                    for (Word x = next[(int64_t)q * s.words + z]; x; x &= x - 1) { const int c = 64 * z + __builtin_ctzll(x); back[(int64_t)c * s.back_words + (q >> 6)] |= 1ull << (q & 63); count[c]++; row++; }
                }
                first[q + 1] = first[q] + row; s.most = std::max(s.most, row);
            }
            for (int c = 0; c < C; c++) {
                int row = 0;
                for (int z = 0; z < s.back_words; z++) { ranks[s.back + (int64_t)c * s.back_words + z] = row; row += __builtin_popcountll(back[(int64_t)c * s.back_words + z]); }
                last[c + 1] = last[c] + count[c]; s.back_most = std::max(s.back_most, count[c]);
            }
            s.pairs = first[A]; span[r] = spans.size(); spans.push_back(s);
            if ((all += s.pairs) > PAIRS_MOST) { fits = false; return; }
        }
        for (size_t k = 0; k < sources.size(); k++) {
            const Source& c = sources[k]; std::array<int, 2> many{1, 1};
            for (int x : {0, 1}) if (const int r = x ? c.rb : c.ra; r >= 0) many[x] = sides[k].first[x] == 2 ? of(r).back_most : of(r).most;
            most.push_back(c.rb < 0 ? 1 : std::min({many[0], many[1], width[c.mid]}));
        }
        if (!steps_fit(dev)) { fits = false; return; }
        // a variable's class sets, by the first column of their steps, then the next one, as those are joined
        std::vector<int> sets(a.edges[0].size()); std::vector<std::pair<int, int>> steps;
        for (int t = 0; t < n; t++) {
            const int* const at = a.first[0].data() + (int64_t)t * (this->W + 1);
            if (t && at[0] == at[-(this->W + 1)] && at[this->W] == at[-1]) continue;                                         // (the variable before's)
            for (int q = 0; q < this->W; q++) {
                steps.clear();
                for (int e = at[q]; e < at[q + 1]; e++) steps.push_back({a.edges[0][e] >> 16, a.edges[0][e] & 0xffff});
                std::sort(steps.begin(), steps.end());
                for (size_t e = 0; e < steps.size(); e++) sets[at[q] + e] = steps[e].second;
            }
        }
        std::vector<SpanT> told1; for (int r = 0; r < R; r++) told1.push_back(of(r));
        auto longs = [](const void* p, size_t bytes) { return torch::from_blob(const_cast<void*>(p), {(int64_t)(bytes / 8)}, torch::kLong); };
        Parcel p; p.add(d_sources, longs(sources.data(), sources.size() * sizeof(Source))); p.add(d_spans, longs(told1.data(), told1.size() * sizeof(SpanT))); p.add(d_bits, longs(bits.data(), bits.size() * 8));
        p.add(d_ranks, torch::from_blob(ranks.data(), {(int64_t)ranks.size()}, torch::kShort)); p.add(d_firsts, firsts); p.add(d_sets, sets); p.send(dev);
    }
};

struct WideRegions : NetSession {
    std::shared_ptr<const WideCircuit> k; std::shared_ptr<const Table> table; Wide lists;                                    // lists: what a chain's session keeps of the columns that samples can be at (`WideQuestion::find`)
    torch::Tensor heads; struct Kept { Few first, second; int order; }; Fews firsts, seconds, was; std::vector<int> orders;     // (`RegionsWideArgs::heads`); for which columns a sample's values hold, in which order their rows are [samples][2][regions]; what these could be at [samples][n + 1]
    Kept kept(int64_t i) const { return {firsts[i], seconds[i], orders[i]}; }
    void keep(int64_t i, const Kept& k) { firsts.put(i, k.first); seconds.put(i, k.second); orders[i] = k.order; }
    std::vector<PlaceT> members;                                         // (scratch)
    int refused = -1;                                                    // how many variables were observed when what is needed of the regions with nothing observed was too much, or there was no memory (-1: it is not): others answer until an eighth of all are more, or fewer are, another string's
    void begin_with(std::shared_ptr<const WideCircuit> k1, std::shared_ptr<const Chain> c1, std::shared_ptr<const Table> a1) { net = k = k1; c = lists.c = c1; a = lists.a = lists.t = table = a1; }
    void forget() { forget_net(); heads = torch::Tensor(); lists.seen.clear(); refused = -1; }
    // what it holds on the device, all of it to be made anew (not what it reads: the parameters, the masses, the gates)
    void drop() { values = matrices = d_regions = weights = d_gates = heads = torch::Tensor(); has_blank.clear(); rooms.clear(0); B = 0; }
    std::optional<Answer> answer(const torch::Tensor& data, const torch::Tensor& missing, const torch::Tensor& asked, const std::vector<torch::Tensor>& tokens, torch::Tensor cand, bool whole);
};

struct WideRegionsQuestion : NetQuestion {
    WideRegions& t; const WideCircuit& c; const Table& table; WideQuestion q; std::vector<PlaceT>& members = t.members;     // q: which columns, and the targets' ways, as a chain's question finds them
    WideRegionsQuestion(WideRegions& t) : NetQuestion(t), t(t), c(*t.k), table(*t.table), q(t.lists) {}
    using Kernel = void (*)(RegionsWideArgs, SweepArgs);
    const void* kernel() const override {
        Kernel k = pf_regions_wide_kernel<false>;
#if PJ_GATED
        if (fine || !weigh) k = pf_regions_wide_kernel<true>;
#endif
        return reinterpret_cast<const void*>(k);
    }

    // ---- which columns
    std::vector<char> dead;                                              // by sample: whether no string goes with it
    Few columns(int l, int64_t b) const { return b == B ? Few{} : !dead[b] ? q.live_at(l, b) : l == 0 || l == n ? Few::first() : Few::none(); }
    void find() { q.x = x; q.B = B; q.R = R; q.targets = targets; q.find(); }
    void renew() override { const int64_t k = 2 * (int64_t)R0 * B; t.firsts.assign(k); t.seconds.assign(k); t.orders.assign(k, 0); }
    void settle() override { dead.resize(B); for (int64_t b = 0; b < B; b++) dead[b] = !q.live_at(0, b).size; }                      // (where it ends, nothing leads there from the first boundary on)
    void others(char* says, int len) const override { for (int64_t b = 0; b < B; b++) for (int l = 0; l <= n; l++) says[b * len + l] = !within(columns(l, b), t.was[boundary(l, b)]); }
    bool holds_for(int r, int beside, int64_t b) const override { const RegionT& g = net.told[r]; const WideRegions::Kept k = t.kept(room_of(r, beside, b)); return within(columns(g.i, b), k.first) && within(columns(g.j, b), k.second); }

    // ---- what of it is of regions with nothing observed: multiply-adds, units, the most edges of a row. It is not for these kernels: none
    double blank_work = 0; int64_t blank_units = 0; int blank_edges = 0;
    int observed() const { int k = 0; for (int64_t b = 0; b < B; b++) k = std::max(k, (int)std::count_if(x.begin() + b * n, x.begin() + (b + 1) * n, [](int64_t y) { return y >= 0; })); return k; }
    bool patient() const { const int k = t.refused < 0 ? 0 : observed(); return t.refused >= 0 && k >= t.refused && k < t.refused + std::max(1, n / 8); }
    std::nullopt_t none(bool cut_of = false) { t.refused = blank_work > s.large || 4. * UNIT * blank_units > s.room || cut_of && blank_edges && blank_edges == cut.edges ? observed() : -1; t.drop(); return std::nullopt; }                  // (others answer, and need the memory)

    // ---- how many rows, in which order; false: it is too much
    std::vector<int> live, bases; std::vector<unsigned short> lists; std::vector<int2> piece;                                // (as they are told)
    int list_of(int l, int64_t b) {
        int& at = live[b * (n + 1) + l];
        if (at == -2) { const Few f1 = columns(l, b); at = f1.size < 0 ? -1 : (int)lists.size(); if (at >= 0) { lists.push_back(f1.size); lists.insert(lists.end(), f1.begin(), f1.end()); } }
        return at;
    }
    // region r's of sample b: how many rows, the order, and what those of a few columns are told
    PlaceT place_of(int r, int down, int64_t b, WideRegions::Kept& as) {
        const RegionT& g = net.told[r]; const WideCircuit::Span& s = c.of(r); const Few first = columns(g.i, b), second = columns(g.j, b); const int* const f1 = c.firsts.data() + s.first; const int* const f2 = c.firsts.data() + s.last;
        PlaceT m{}; int64_t rows = s.pairs, by_first = INT64_MAX, by_second = INT64_MAX;
        if (first.size >= 0) { by_first = 0; for (int i = 0; i < first.size; i++) by_first += f1[first.at[i] + 1] - f1[first.at[i]]; }
        if (second.size >= 0) { by_second = 0; for (int i = 0; i < second.size; i++) by_second += f2[second.at[i] + 1] - f2[second.at[i]]; }
        m.order = ALL;
        if (by_first < rows) { rows = by_first; m.order = FIRSTS; }
        if (by_second < rows) { rows = by_second; m.order = SECONDS; }
        if (first.size >= 0 && second.size >= 0 && (int64_t)first.size * second.size < rows && eights(first.size) + second.size <= LIST) { rows = (int64_t)first.size * second.size; m.order = GRID; }
        // (they hold for these columns: a row of another has what comes by the columns between that the sample can be at now alone. Of ALL, whose every row is of these, for any; none, an impossible string's, for these)
        m.rows = (int)std::min<int64_t>(rows, 1 << 30); as = {first, second, m.order};
        if (rows && m.order == ALL) as.first = as.second = Few{};
        if (!rows || m.order == ALL) return m;
        const bool by = m.order != SECONDS; const Few& of = by ? first : second; const int* const count = by ? f1 : f2;
        m.firsts = by ? first.size : 0; m.seconds = m.order == FIRSTS ? 0 : second.size; m.list = list_of(by ? g.i : g.j, b) + 1;
        if (m.order == GRID) { m.base = list_of(g.j, b) + 1; return m; }
        m.base = bases.size();
        for (int i = 0, k = 0; i < of.size; i++) { bases.push_back(k); k += count[of.at[i] + 1] - count[of.at[i]]; }
        return m;
    }
    bool measure() {
        live.assign((B + 1) * (n + 1), -2); std::vector<int> widest(n + 1, 0); cut.begin(std::max(net.most_nodes, net.most_children)); works.clear(); members.clear(); work_from.assign(1, 0);
        for (int l = 0; l <= n; l++) for (int64_t b = 0; b < B; b++) { const int k = columns(l, b).size; widest[l] = std::max(widest[l], k < 0 ? net.width[l] : k); }
        for (size_t l = 0; l + 1 < from.size(); l++) {
            for (int i = from[l]; i < from[l + 1]; i++) {
                const Made& m = made[i]; const RegionT& r = net.told[m.region]; const bool blank = m.kin == kins; const int of = m.down ? r.downs : r.ups, source = m.down ? r.down0 : r.up0, width = net.width_of(m.region, m.down), begin = members.size();
                int64_t rows = 0;
                for (int j = blank ? 0 : kin_from[m.kin]; j < (blank ? 1 : kin_from[m.kin + 1]); j++) {
                    const int64_t b = blank ? B : kin_list[j]; WideRegions::Kept as; PlaceT p = place_of(m.region, m.down, b, as);
                    if (!blank) t.keep(room_of(m.region, m.down, b), as);
                    if (rows + p.rows >= 1 << 30) return false;
                    if (!p.rows) continue;                               // (none: an impossible string's)
                    const int64_t y = r.kind == LEAF && !m.down && !blank ? x[b * n + r.var] : -1;
                    p.region = m.region << 1 | m.down; p.b = b; p.offset = rows; p.at = t.rooms.take(place_of_room(m.region, m.down, b), Rooms::units(p.rows, width) + wide_pair_units(p.rows)); p.token = y; p.sign = y >= 0 ? f.sign[h.kind[y]] : 0; if (blank) blank_units += Rooms::units(p.rows, width) + wide_pair_units(p.rows);
                    for (int e = 0, k = p.order == ALL ? c.of(m.region).firsts : p.order == GRID ? p.rows : p.order == FIRSTS ? p.firsts : p.seconds; e < k; e += 32) piece.push_back({(int)members.size(), e});
                    members.push_back(p); rows += p.rows;
                }
                if (!rows) continue;
                int edges = 0;
                for (int k = source; k < source + of; k++) if (const int mid = net.sources[k].mid; mid < 0) edges++; else { edges += std::min(c.most[k], blank ? net.width[mid] : widest[mid]); if (!blank) for (int j = kin_from[m.kin]; j < kin_from[m.kin + 1]; j++) list_of(mid, kin_list[j]); }
                if (of > 1 && edges > 256) edges = std::min(edges, c.edges_of(m.region, m.down));
                if (blank) blank_edges = std::max(blank_edges, edges);
                if (r.kind == SUM) { const int in = fours(m.down ? r.N : r.C), out = fours(m.down ? r.C : r.N); cut.add_sum(in, out, rows); work += (double)rows * in * out; if (blank) blank_work += (double)rows * in * out; } else cut.add(rows, 1);
                if (const GateT& g = t.gated[m.region]; g.on) { if (m.down) add_gates((fours(r.N) - 1 >> g.lgn) + 1, r.C, g.lgc); else add_gates(g.grid, fours(r.N), g.lgn); }
                sources_most = std::max(sources_most, of); cut.edges = std::max(cut.edges, edges); most_members = std::max(most_members, (int)members.size() - begin);
                works.push_back({m.region << 1 | m.down, (int)rows, (int)members.size(), source, of, 0, 0, 0});
            }
            cut.level(); work_from.push_back(works.size());
        }
        for (int& at : live) if (at == -2) at = -1;                      // (nobody asks)
        if (R) targets_of();
        return true;
    }
    int bytes_of(int rows, int outs, bool kept) const override { return std::max(works.empty() ? 0 : WideRegionStep::own(rows, cut.inputs, outs, sources_most, std::min(rows, most_members), cut.edges, c.D(), kept, factors(outs)), RegionsAsked::own()); }

    // ---- the targets, after all regions' levels
    std::vector<TargetT> told1; std::vector<Target> asks1; int64_t scratch = 0; int asks() const override { return told1.size(); }
    void asks_write(int* to) const override { std::memcpy(to, told1.data(), sizeof(TargetT) * told1.size()); }
    bool by_way() const override { return !maps.empty(); }
    std::vector<int> few() override { return {}; }
    int totals() const override { return R ? told1.size() : B; }
    static int warps(int k) { return (k + WARPS - 1) / WARPS; }
    int pieces_of(const WorkT& v) const override {
        if (v.region >= 0) return 0;
        const TargetT& a = told1[v.rows]; return v.region == PARTS ? across * warps(a.parts) : v.region != CLOSE || across > 1 ? std::max<int>(v.region == CLOSE, across * warps(a.vectors)) : 1;
    }
    // the row of columns a and c1 among the values that stand beside a variable's leaf, as the kernel finds it
    int row_of(const WideRegions::Kept& k, const WideCircuit::Span& s, const std::vector<int>& before, int a, int c1) const {
        auto at = [](const Few& f1, int q1) { return (int)(std::lower_bound(f1.begin(), f1.end(), q1) - f1.begin()); };
        if (k.order == GRID) return at(k.first, a) * k.second.size + at(k.second, c1);
        const bool second = k.order == SECONDS; const int x1 = second ? c1 : a, y = second ? a : c1; const int64_t word = (second ? s.back + (int64_t)x1 * s.back_words : s.next + (int64_t)x1 * s.words) + (y >> 6);
        return (k.order == ALL ? c.firsts[s.first + a] : before[at(second ? k.second : k.first, x1)]) + c.ranks[word] + __builtin_popcountll(c.bits[word] & ((1ull << (y & 63)) - 1));
    }
    void targets_of() {
        int most = 1, latents = 4; std::vector<int> before;
        for (auto& [g, ts] : targets) for (const Target& o : ts) asks1.push_back(o);
        for (size_t r = 0; r < asks1.size(); r++) {
            const Target& o = asks1[r]; q.ways_of(o, {WideQuestion::Side{-1, 0}, WideQuestion::Side{-1, 0}}); latents = std::max(latents, h.levels[o.t].N); most = std::max(most, q.parts1[r]);
            const int leaf = net.leaf[o.t], from = q.own_at[r];
            if (from < 0) { scratch += (int64_t)q.parts1[r] * h.levels[o.t].N; continue; }
            // its own steps, columns as they are found: to rows
            const bool every = nothing[(2 * o.b + 1) * words + (leaf >> 5)] >> (leaf & 31) & 1; const WideRegions::Kept k = every ? WideRegions::Kept{Few{}, Few{}, ALL} : t.kept(room_of(leaf, 1, o.b)); const WideCircuit::Span& s = c.of(leaf);
            const Few& of = k.order == SECONDS ? k.second : k.first; const int* const count = c.firsts.data() + (k.order == SECONDS ? s.last : s.first); before.assign(1, 0);
            if (k.order == FIRSTS || k.order == SECONDS) for (int i = 0; i < of.size; i++) before.push_back(before.back() + count[of.at[i] + 1] - count[of.at[i]]);
            for (int i = from + q.vectors[r] + 1, end = -1 - q.parts0[r]; i < end; i++) q.own1[i] = row_of(k, s, before, q.own1[i] & 0xffff, (unsigned)q.own1[i] >> 16);
        }
        maps = std::move(q.maps); map_of = std::move(q.map_of);
        across = (latents + WIDE - 1) / WIDE; wide = WIDE; blocks = std::max(2, across * warps(most));                                   // (.. so that there is room for what they leave of p(evidence, constraint))
        int64_t used1 = 0; size_t r = 0;
        for (auto& [g, ts] : targets) {
            const Group now{entries, floats, (int)place.size(), (int)ts.size(), h.levels[ts[0].t].N};
            for (const Target& o : ts) {
                TargetT a{}; const int N = h.levels[o.t].N, many = q.vectors[r];
                a.weight = (long long)s.masses_of(o.t); a.scratch = used1; a.to = floats; a.leaf = net.leaf[o.t]; a.b = o.b; a.N = N; a.part0 = q.parts0[r]; a.parts = q.parts1[r]; a.entry = entries; a.row = o.row; a.signs0 = table.signs0[o.t]; a.vectors = many; a.own = q.own_at[r];
                if (a.own < 0) used1 += (int64_t)a.parts * N;
                told1.push_back(a); first_entry.push_back(entries - now.entry); entries += many; floats += (int64_t)many * now.N; place.push_back(o.row); r++;
            }
            groups.push_back({g, now});
        }
        aseg = sizeof(TargetT) / 4;
        for (int l = 0; l < 3; l++) {                                    // (their parts, and the ways' vectors; the signs'; what is left)
            for (int i = 0; i < (int)told1.size(); i++) {
                const bool signs = told1[i].own < 0; auto add = [&](int phase) { works.push_back({phase, i, (int)members.size(), 0, 0, 0, 0, 0}); cut.add_steps(pieces_of(works.back())); };
                if (l == 0) { add(PARTS); if (!signs) add(WAYS_OF); } else if (l == 1) add(signs ? SIGNS_OF : CLOSE); else if (signs) add(CLOSE);
            }
            cut.level(); work_from.push_back(works.size());
        }
    }

    bool small_enough() {
        double size = 4. * UNIT * t.rooms.taken + 2. * sizeof(HeadT) * R0 * (B + 1) + 4. * scratch + 8. * floats;
        return size <= s.room && work <= s.large;
    }
    void allocate() {
        begin_values();
        t.told_of(t.heads, sizeof(HeadT) / 8, B);
    }

    // ---- its launch
    int64_t a_work = 0, a_step = 0, a_piece = 0, a_done = 0, a_nothing = 0, a_live = 0, a_bases = 0, a_own = 0, a_lists = 0;
    int64_t walks_told(int64_t& hold) override {                         // (the members first, and room for as many as a step reads past the last)
        hold = scratch; a_work = ((int64_t)members.size() + slots) * sizeof(PlaceT) / 4; a_step = a_work + (int64_t)works.size() * sizeof(WorkT) / 4; a_piece = a_step + 2 * (int64_t)step.size(); a_done = a_piece + 2 * (int64_t)piece.size();
        a_nothing = a_done + count_of + 1; a_live = a_nothing + nothing.size(); a_bases = a_live + live.size(); a_own = a_bases + bases.size(); a_lists = a_own + q.own1.size();
        return (a_lists + ((int64_t)lists.size() + 1) / 2 + 3) & ~3ll;
    }
    void walks_write(int* w) override {
        std::memcpy(w, members.data(), sizeof(PlaceT) * members.size()); std::memcpy(w + a_work, works.data(), sizeof(WorkT) * works.size()); std::memcpy(w + a_step, step.data(), sizeof(int2) * step.size()); std::memcpy(w + a_piece, piece.data(), sizeof(int2) * piece.size());
        std::fill_n(w + a_done, count_of + 1, 0); std::memcpy(w + a_nothing, nothing.data(), 4 * nothing.size()); std::memcpy(w + a_live, live.data(), 4 * live.size()); std::memcpy(w + a_bases, bases.data(), 4 * bases.size());
        std::memcpy(w + a_own, q.own1.data(), 4 * q.own1.size()); std::memcpy(w + a_lists, lists.data(), 2 * lists.size());
    }
    void walks_launch(SweepArgs S) override {
        const int* const w = S.told; const auto stream = at::cuda::getCurrentCUDAStream();
        s.launched.push_back({0, cut.tile, cut.kept, count_of, (int)cut.G, blocks});
        if (across > 1 && entries) TORCH_CHECK(cudaMemsetAsync(S.peak, 0x80, 4 * entries, stream) == cudaSuccess, "a circuit's vectors");                    // (as `ordered` numbers: less than any)
        S.G = cut.G;
        RegionsWideArgs A{{t.values.data_ptr<float>(), const_cast<int*>(w) + a_done, steps, count_of, ending, cut.tile, cut.inputs, cut.outputs, cut.edges, cut.kept, (int)cut.G},
                          reinterpret_cast<const RegionT*>(t.d_regions.const_data_ptr()), reinterpret_cast<const Source*>(c.d_sources.const_data_ptr()), reinterpret_cast<const SpanT*>(c.d_spans.const_data_ptr()),
                          reinterpret_cast<const Word*>(c.d_bits.const_data_ptr()), reinterpret_cast<const unsigned short*>(c.d_ranks.const_data_ptr()), rd<int>(c.d_firsts), reinterpret_cast<const WorkT*>(w + a_work), reinterpret_cast<const PlaceT*>(w),
                          reinterpret_cast<const int2*>(w + a_step), reinterpret_cast<const int2*>(w + a_piece), reinterpret_cast<const unsigned*>(w + a_nothing), reinterpret_cast<HeadT*>(t.heads.data_ptr<int64_t>()), w + a_live,
                          reinterpret_cast<const unsigned short*>(w + a_lists), w + a_bases, rd<int>(table.d_first[0]), rd<int>(c.d_sets), reinterpret_cast<const unsigned*>(rd<int>(table.d_member)), reinterpret_cast<const int4*>(rd<int>(table.d_parts)),
                          rd<int>(table.d_part_steps), rd<int>(table.d_sign_first), rd<int>(table.d_sign_parts), w + a_own, (int)piece.size(), R0, (int)B, n, W, c.D(), words, table.words, sources_most, slots, R ? -1 : net.root,
                          reinterpret_cast<const GateT*>(rd<int64_t>(t.d_gates)), rd<float>(t.weights), apart ? (long long)t.weights.size(1) : 0, factors(cut.outputs)};
        void* args[] = {&A, &S};
        const cudaError_t e = cudaLaunchCooperativeKernel(kernel(), dim3(cut.G), dim3(NT), args, cut.smem, stream);
        TORCH_CHECK(e == cudaSuccess, "a circuit's launch: ", cudaGetErrorString(e));
    }
    void keep_wide() {
        if ((int64_t)t.was.of.size() != (n + 1) * B) t.was.assign((n + 1) * B);
        for (int64_t b = 0; b < B; b++) for (int l = 0; l <= n; l++) t.was.put(boundary(l, b), columns(l, b));
        keep_net();
    }
};

std::optional<Sweep::Answer> WideRegions::answer(const torch::Tensor& data, const torch::Tensor& missing, const torch::Tensor& asked, const std::vector<torch::Tensor>& tokens, torch::Tensor cand, bool whole) {
    WideRegionsQuestion q(*this);
    if (!q.read(data, missing, asked) || q.patient()) return std::nullopt;
    c10::cuda::CUDAGuard guard(theta.device());
    q.find(); q.plan();
    if (!q.measure() || !q.small_enough()) return q.none();
    const int observed = q.observed();
    have(q);
    try {
        q.allocate();
        if (!q.divide()) return q.none(true);
        q.write_steps(q.members);
        refused = -1; q.launches(std::move(cand), whole, tokens);
        if (once) B = 0; else q.keep_wide();
        return q.score();
    } catch (const c10::OutOfMemoryError&) { drop(); refused = observed; return std::nullopt; }                               // (others hold what there is, a session's passes before it: these go on)
}

}  // namespace

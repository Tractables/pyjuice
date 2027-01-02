// QUESTION: a question of few samples in one launch (chain.cu, which this is a part of): the blocks of UP, where something is still to be made of what stands under the levels; of PREFIX; of SEEN, where nobody keeps what the observed tokens
// weigh; of SCORES or RATE, a tile or two a block. A kernel that has to follow another begins 2 to 3 us after that has ended, and then asks for what it could have asked for meanwhile; a small batch's take 3 to 12 us each. Here a block
// does all that does not go by others' work, waits for the word that says that this is there (`After`), and goes on: PREFIX walks along the first tokens beside UP, and needs F at its end; SCORES have their slots and these's weights, and
// RATE, of a batch whose slots' weights nobody keeps (`rate.cuh`), has multiplied their factors, when PREFIX is through.
//
// PREFIX weighs a token or two itself, which is all that the next token of a text has behind it: others would not have told it sooner. Of more, each block of SEEN's has some.
//
// The launch is a cooperative one: every block is on the device at once, or it fails -- so nobody waits for a block that waits for a place. (As many blocks as the device has multiprocessors: PREFIX and UP fill one each. SCORES have a tile a
// block where there is room for so many, though four would fit one: a tile reads 16 KB of its slots' weights, and a multiprocessor gets 16 to 30 bytes a cycle.)
//
// What the host tells of the question, some hundred words, is among the launch's arguments (`told`): there is no copy before it. Of more samples than there is room for the records are where a copy has brought them, and of many more all of it.
#pragma once

namespace {

constexpr int ROUNDS = 3;                // so many tiles at most, one after another, in a place of RATE's: else its own launch is as quick
// How many blocks there are of each sort (each: 0: it is no question of one launch): SEEN's, of `some` of the observed tokens; the tiles', of `each`. RATE's tiles may be more than there is room for at a time: then a place of theirs has one number of every `lanes`-th
// target's, up to `first`, and the blocks that are through with work of their own have the others, `own` of them at a time
struct Plan {
    int ups = 0, tiles = 0, entries = 0, seers = 0, each = 0, some = 1, lanes = 0, first = 0, blocks = 0;
    // .. for so many blocks at most; of: RATE's tiles of a target (0: SCORES'); places: how many tiles fit a block
    static Plan make(int64_t ups, int64_t rows, int64_t tiles, int64_t entries, int of, int places, int most) {
        static_assert(NE == NT);
        if (!places || ups + rows + (of ? 0 : (tiles + places - 1) / places) + (entries + NM / 64 - 1) / (NM / 64) > most) return {};
        for (int each = 1; each <= places; each *= 2) for (int some = 1; some <= (entries ? NM / 64 : 1); some *= 2) {
            Plan p{(int)ups, (int)tiles, (int)entries, (int)((entries + some - 1) / some), each, some}; const int64_t with = ups + rows + p.seers;
            if (with + (tiles + each - 1) / each > most) continue;
            p.blocks = (int)(with + (tiles + each - 1) / each); p.lanes = p.first = of ? (int)tiles / of : 0; return p;
        }
        for (int some = NM / 64; of && some; some /= 2) {                // (tokens last: they are waited for, but so are the tiles)
            Plan p{(int)ups, (int)tiles, (int)entries, (int)((entries + some - 1) / some), places, some}; const int64_t with = ups + rows + p.seers, targets = tiles / of;
            if (with >= most) break;
            p.lanes = (int)((most - with) * places / of); if (!p.lanes) break;
            const int64_t own = with * places / of, rounds = std::max<int64_t>(1, (targets - own + p.lanes - 1) / p.lanes); if (rounds > ROUNDS) break;
            p.first = (int)std::min(targets, rounds * p.lanes); p.blocks = (int)(with + ((int64_t)p.lanes * of + places - 1) / places); return p;
        }
        return {};
    }
};
// done [ups + rows]: the words that the samples of UP say they are through by, and PREFIX's, for SCORES that go by more than its notes: each `turn`. notes [rows][NOTE]: PREFIX's; seen [tokens][SAID]: SEEN's. What the host tells: the samples' records, and `rest`,
// which begins with the targets' rows (`ScoreArgs::rows`): then, from `owns` on, what the sums of the variables from PREFIX's `from` on have of their own, and from `entries` on what SEEN has to weigh. All of it in `told`, or `brought`; or (apart) the records alone brought, the rest told
struct Asked { UpArgs up; Plan plan; Slots slots; int* done; const int* brought; long long* notes; long long* seen; int turn, rows, at, apart, owns, entries, upto; };
constexpr int TOLD = (4096 - (int)sizeof(ScoreArgs) - (int)sizeof(Asked) - 16) / 4, TOLD1 = (4096 - (int)sizeof(ChainArgs) - (int)sizeof(Rates) - (int)sizeof(Asked) - 16) / 4;
struct QuestionArgs { ScoreArgs s; Asked q; alignas(16) int told[TOLD]; };
struct RatedArgs { ChainArgs c; Rates r; Asked q; alignas(16) int told[TOLD1]; };
static_assert(sizeof(QuestionArgs) <= 4096 && sizeof(RatedArgs) <= 4096);

// (s, or r: whose the tiles are. What is told among the arguments is read as the constants that they are, in no time, a word after the other: by its address it would be memory like any other, 800 cycles away)
template <class Args> __device__ __forceinline__ void question_block(const Args& K, const ChainArgs& A, const ScoreArgs* const s, const Rates* const r, float* const raw) {
    const Asked& Q = K.q; const Plan& p = Q.plan; const int tid = threadIdx.x, ups = p.ups, ups_seers = ups + p.seers; int x = blockIdx.x;
    const int* const more = Q.brought && !Q.apart ? Q.brought + Q.at : nullptr; const int at = Q.apart ? 0 : Q.at;                                                                                     // (where the rest is)
    const auto target = [&](int k) { return words_of<int4>(more, K.told, (more ? 0 : at) + 4 * k); }; const auto own = [&](int k) { return words_of<Own>(more, K.told, (more ? 0 : at) + Q.owns + k * OWN); };
    const auto done = [&](int k) { __syncthreads(); if (!tid) { __threadfence(); *const_cast<volatile int*>(Q.done + k) = Q.turn; } };
    const bool first = x < ups_seers + Q.rows;                           // a block with work of its own first: of UP's, SEEN's, PREFIX's
    if (x < ups) { up_sample<false>(Q.up, x, raw); done(x); }
    else if (x < ups_seers) {
        if (tid >= 64 * p.some) { __syncthreads(); __syncthreads(); } else {
            const int k = (x - ups) * p.some + tid / 64, i = tid & 63; const bool on = k < p.entries; const int2 e = on ? words_of<int2>(more, K.told, (more ? 0 : at) + Q.entries + 2 * k) : make_int2(0, 0); const int n = A.s.nv, t = e.x % n; const long b = e.x / n;
            const Sum mine = own(on ? t - A.from : 0).with(Q.slots.of); float* const room = raw + room_words(64) * (tid / 64); Token1<64> y1; y1.ask(mine, Q.slots.ids, A.s.K, b, A.list(b, t), i, on, room);
            const Weighed1 y = y1.weigh(mine, Q.slots.logs, Q.slots.P ? Q.slots.P + A.table(b, t) * Q.slots.cols * 64 : nullptr, b, e.y, i, on, room, [] { __syncthreads(); });
            if (on) { long long* const to = Q.seen + (long)k * SAID; leave(to + i, y.y, Q.turn); if (!i) leave(to + SAID - 1, __int_as_float(y.slot), Q.turn); }
        }
    } else if (first) {
        const int b = x - ups_seers; const auto record = [&](int k) { return Q.brought ? __ldg(Q.brought + b * A.words + k) : K.told[b * A.words + k]; };
        prefix_sample<false>(A, b, raw, Beside<decltype(record), decltype(own)>{record, own, {ups ? Q.done + (ups > 1 ? b : 0) : nullptr, Q.turn}, Q.notes + b * (long)(NOTE / 2), Q.seen, Q.slots, Q.upto, !Q.brought}); if (s) done(ups + b);
    }
    if (first && (s || p.first * r->tiles >= p.tiles)) return;
    const int place = (first ? x < ups ? x + p.seers : x < ups_seers ? x - ups : x : x - ups_seers - Q.rows) * p.each + tid / NT; if (tid >= p.each * NT) return;                                     // (SEEN's are the first to be free)
    if (s) { if (place < p.tiles) scores_tile<false, true>(*s, place, tid % NT, target(place / s->tiles), {{ups ? Q.done : nullptr, Q.turn}, {Q.done + ups, Q.turn}, Q.notes, ups}); return; }
    const int lane = place / r->tiles, many = p.tiles / r->tiles, item = first ? p.first + lane : lane; if ((!first && lane >= p.lanes) || item >= (first ? many : p.first)) return;
    if (first) __syncthreads();                                          // (its shared memory is theirs)
    rate_block<true>(A, Q.slots, *r, target, own, A.from, raw + rate_words(A.s.W) * (tid / NE), tid % NE, place % r->tiles, item, first ? many : p.lanes, first ? many : p.first, {Q.notes, Q.done, ups, Q.turn});
}
__global__ void __launch_bounds__(NM) ch_question_kernel(const QuestionArgs Q) { extern __shared__ __align__(16) float raw[]; question_block(Q, Q.s.c, &Q.s, nullptr, raw); }
__global__ void __launch_bounds__(NM) ch_rated_kernel(const RatedArgs Q) { extern __shared__ __align__(16) float raw[]; question_block(Q, Q.c, nullptr, &Q.r, raw); }

}  // namespace

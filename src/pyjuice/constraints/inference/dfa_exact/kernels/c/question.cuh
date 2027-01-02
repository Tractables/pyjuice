// QUESTION: a question of few samples in one launch (chain.cu, which this is a part of): the blocks of UP, where something is still to be made of what stands under the levels; of PREFIX; of SCORES, several tiles a block. A kernel that
// has to follow another begins 2 to 3 us after that has ended, and then asks for what it could have asked for meanwhile; a small batch's take 3 to 12 us each. Here a block does all that does not go by others' work, waits for the word
// that says that this is there (`After`), and goes on: PREFIX walks along the first tokens beside UP, and needs F at its end; SCORES have their slots and these's weights when PREFIX is through.
//
// The launch is a cooperative one: every block is on the device at once, or it fails -- so nobody waits for a block that waits for a place. (As many blocks as the device has multiprocessors: PREFIX and UP fill one each. SCORES have a tile a
// block where there is room for so many, though four would fit one: a tile reads 16 KB of its slots' weights, and a multiprocessor gets 16 to 30 bytes a cycle.)
//
// What the host tells of the question, some hundred words, is among the launch's arguments (`told`, as PREFIX and SCORES find it behind `ChainArgs::ask` and `ScoreArgs::rows`): there is no copy before it. Of more samples than there is
// room for there it is where a copy has brought it.
#pragma once

namespace {

constexpr int TOLD = (4096 - (int)sizeof(ScoreArgs) - (int)sizeof(UpArgs) - 80) / 4;
// done [ups + rows]: the words that the samples of UP and of PREFIX say they are through by, each `turn`. rows: the samples of the question; tiles: SCORES' of all targets, `each` a block; first: where the targets' rows begin in `told`, or (if any)
// `brought`. notes [rows][NOTE]: PREFIX's for SCORES
struct QuestionArgs { ScoreArgs s; UpArgs up; int* done; const int* brought; long long* notes; int turn, ups, rows, tiles, each, first; alignas(16) int told[TOLD]; };
static_assert(sizeof(QuestionArgs) <= 4096);
// how many of its tiles a block has, for so many blocks at most (0: too many for them); and how many blocks there are
int question_blocks(int ups, int rows, int tiles, int each) { return ups + rows + (tiles + each - 1) / each; }
int question_tiles(int ups, int rows, int tiles, int most) { for (int each = 1; each <= NM / NT; each *= 2) if (question_blocks(ups, rows, tiles, each) <= most) return each; return 0; }

__global__ void __launch_bounds__(NM) ch_question_kernel(const __grid_constant__ QuestionArgs Q) {
    extern __shared__ __align__(16) float raw[];
    const int tid = threadIdx.x; int x = blockIdx.x; const int* const told = Q.brought ? Q.brought : Q.told;
    const auto done = [&](int k) { __syncthreads(); if (!tid) { __threadfence(); *const_cast<volatile int*>(Q.done + k) = Q.turn; } };
    if (x < Q.ups) { up_sample<false>(Q.up, x, raw); done(x); return; }
    if ((x -= Q.ups) < Q.rows) { prefix_sample<false, true>(Q.s.c, x, raw, {told, {Q.ups ? Q.done + (Q.ups > 1 ? x : 0) : nullptr, Q.turn}, Q.notes + x * (long)(NOTE / 2)}); done(Q.ups + x); return; }
    x = (x - Q.rows) * Q.each + tid / NT;
    if (tid < Q.each * NT && x < Q.tiles) scores_tile<false, true>(Q.s, x, tid % NT, reinterpret_cast<const int4*>(told + Q.first), {{Q.ups ? Q.done : nullptr, Q.turn}, {Q.done + Q.ups, Q.turn}, Q.notes, Q.ups});
}

}  // namespace

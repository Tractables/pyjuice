// A constrained chain's queries (`..queries.chain`): latents of at most 64 states one after the other, a sum of at most 64
// children between two, an input beside each that a sample's low-rank sum makes over K slots (`..external_params.low_rank`), under
// an automaton. LEVEL l is one sum: its nodes are the latent above, its children the products of the latent below with a variable's
// input (or alone). A value (latent z, column q) is that of the strings that take the automaton from column q; everything is a log2.
//
//   CHECK    a CTA a sample's variable: whether its slots' tokens are distinct ones of the vocabulary, and which classes they have; a CTA
//            NODES input nodes: whether each is certain of its own number. What a session is refused for, and what the host finds out by what the
//            slots lead to: it waits for this, and for nothing after it
//   ORDER    a CTA a sample's variable: its slots by their token's class; for EMIT, those of every tile of them too
//   LISTS    both of a list by one CTA, where there are more lists than multiprocessors: a warp tells the host while the others go on
//   TABLE    a CTA a sample's variable: a table to find a token's slot, once a question looks one up
//   WEIGHTS  a CTA 64 x 64 weights, theta[i, j] e^(sum_t (A_t B_t)[i, j] + C[j]): of a level's sum of a sample, normalized (W; their
//            exponentials by child, U, and by node, D), or of 64 slots of a variable of a sample (L), with their sum a node
//   EMIT     of a batch, in place of WEIGHTS' slots: what these weigh together by class, a tile of them at a time, and only where a question is about single ones their weights (`emit.cuh`)
//   SEEN     of a batch whose slots' weights nobody keeps, what a token that a question observes weighs under every state
//   BEGIN    the blocks of CHECK, ORDER, TABLE and WEIGHTS in one launch, as soon as a call's inputs are known: none needs what another makes. The host reads the rest of the call meanwhile, and waits for CHECK's words alone
//   MASSES   a CTA some nodes of a variable of a sample: their sums over all slots (Z), and every live move's mass (T), by them: of the slots' weights, or of the rows of sums that EMIT leaves
//   PLAIN    a CTA a sample, of a variable whose sum has no tensors: its parameters are its weights, whatever they add up to (Z: 0)
//   SUFFIX   a CTA a sample, from a level up: below[l][q][z], what the variables under level l's node z weigh, of the columns q that the
//            evidence above leads to -- with nothing observed there (F: kept for the session), or under a query's evidence
//   UP       SUFFIX with nothing observed where no boundary has more than WARPS columns, as few as most slots lead to (`up.cuh`); and, of strings that are wanted whole, one a sample, the states and moves, in place of WALK
//   PREFIX   a CTA a sample, from the root down: the outsides of a level's children under the evidence above it, of the columns that
//            some string reaches (along a decoded prefix: one), kept at the levels asked for; and log2 p(evidence, constraint)
//   SCORES   a CTA 64 slots of a target: sum_z outside(z, q) W(z, slot) below(z, next(q, the slot's class)) / p(..)
//   RATE     the same of a batch whose slots' weights nobody keeps, where a target is its row's first missing token: by 128 slots, whose weights it makes itself (`rate.cuh`)
//   QUESTION UP, SEEN, PREFIX and SCORES, or RATE, of a question of few samples in one launch, whose blocks wait for one another (`question.cuh`)
//
// The call that gives a session its tensors says what it is about to ask, and the host begins on that as soon as it can (`Session::expect`, ..): while the call comes to it, the device is at it.
//
// What they are told of the automaton is the part that a sample's slots lead to from the state its strings begin at, which the host finds in
// some microseconds a sample (`reached.h`): a variable's LIVE MOVES, each a (column, next column) that some slot's class leads along, with
// those classes. These are few, whatever the automaton is like; columns that the same strings of the slots follow are one.
//
// So where no boundary of the part has more than QW columns. Else the kernels are told of all of the automaton (a WIDE one: `Chain::widen`).
// That has more columns than a CTA has room for, and more moves than a sample's could be listed; but most of them share their classes with
// others, and the host numbers the distinct SETS of classes. MASSES is then told of the sets in place of the moves, by
//
//   MOVES    a CTA a sample's variable: the live ones (a slot's class is in it), with those classes
//
// and
//
//   REACH    which columns a sample's slots lead to from where its first tokens end, one cooperative launch, a boundary after another: a CTA a
//            sample numbers and lists its columns there, then all CTAs share the columns' moves, 32 a warp, whose live ones mark those of the
//            next. The host waits for how many they are: F has a row for each, and no other (28 thousand, of 227 at 15 boundaries).
//            Not where the columns are few: F has them all
//   WIDE     makes F: a launch a level, from the last one up, a CTA WARPS of its columns, over the automaton's moves of each
//   PREFIX, SCORES  only what decoding asks, one column: of a sample that has a prefix and nothing after it, its first missing token
//
// The questions that no decoding asks under a wide automaton -- something observed, or asked for, behind a missing token -- are answered by the sweeps along other HMMs (`prefix.cu`, `slots.cuh`), told of the session's sums and
// slots what these kernels know of them (`Session::for_sweeps`):
//
//   OPEN     a CTA a variable of a sample: the weights of the sum that it hangs under, by node and child, relative to the node's largest; of the first one the root's
//   and, by MOVES and MASSES again, what the slots weigh of the classes that lead on alike, beside the sets'
//
// Strings are drawn (`draws_slots.cuh`) from the root, or from where PREFIX leaves a sample at its first missing token, by what SUFFIX and WIDE then leave of their sums besides F: those over the moves of a column alone (`over`):
//
//   WALK     a warp a string: a level's state, then a move under it
//   SLOTS    a warp a string's variable: a slot of the move's classes, and its token. Of a batch ROWS: one of EMIT's rows, then a slot of its tile
//
// Ranges. A string's tokens may be improbable by hundreds of bits, and so may a constraint's: every sum is relative to its own
// largest term. The large ones (over latents and columns; over slots) add exponentials relative to a column's largest, or to a
// node's sum, and are made again in logs where one is so small that what fp32 lost would count.
//
// A small batch's kernels mostly wait: a load from L2 is 360 cycles away, a CTA gets some 16 to 30 bytes a cycle (more in whole lines), a
// barrier is 45 cycles, a warp's sum by shuffles 160 (RTX PRO 6000). So a thread asks for all it can name before it looks at any of it,
// SUFFIX and PREFIX ask for a level's weights while they are at the ones before, neither touches a move or a column that no string of
// the sample's slots takes, and the small sums have no branches.
#include <torch/extension.h>
#include <torch/csrc/autograd/python_variable.h>
#include <pybind11/numpy.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <atomic>
#include "logs.cuh"
#include "automaton.cuh"
#include "../../../../c/states.h"
#include "reached.h"
#include "table.cuh"

namespace {

using u16 = unsigned short;
using pyjuice_reached::Finder; using pyjuice_reached::Reached;
// The automaton's rows, for the search
struct RowsOf : pyjuice_reached::Rows {
    const std::shared_ptr<StateRows> rows;
    explicit RowsOf(std::shared_ptr<StateRows> of) : rows(std::move(of)) { accept = rows->accept; states = rows->states; }
    const int* of(int state) override { return rows->of(state); }
    int gone() const override { return rows->gone; }
};
constexpr int NT = 256, NM = 512;        // threads: of a tile of weights, a variable's masses or a target's slots; of a sample's messages
constexpr int WARPS = NM / 32;
constexpr int PAD = 72;                  // a row of 64 floats in shared memory (8 more keep neighbouring rows out of one bank)
constexpr int QW = 64;                   // the most columns
constexpr int MOST_SUMS = 32;            // sums a launch: its parameters under 4 KB
constexpr int SLOTS = 1024;              // the most slots
constexpr int SC = 64;                   // slots a CTA scores
constexpr float UP2 = 56.f;              // products of exponentials: each factor 2^56 times as large, so that fp32 holds them down to 2^-182
constexpr float SURE = 0x1p-40f;         // a sum of such products (2^112 too large) with all its digits: what was lost is under 2^-24 of it

// A sum. first [node blocks][child blocks]: where its parameters' blocks begin (-1: no edge), a block's nodes 2^lb, children 2^lc; sA, sB,
// sC: from one sample's tensor to the next's (0: every sample's); norm: 0 where it has none, its parameters its weights; id: its level, or
// -1 - its variable; wide: A's rows can be read four ranks at a time; quads: its parameters four nodes at a time, where the circuit's lie that evenly (`quads_of`)
struct Sum { const float* A[2]; const float* B[2]; const float* C; const int* map[2]; const int* first; int sA[2], sB[2], sC, blocks; short R[2], W[2], M, N, norm, id, lb, lc, wide, quads; };
__device__ __forceinline__ bool quads_of(const Sum& s, const float* theta) { return s.quads && !(reinterpret_cast<unsigned long>(theta) & 15); }
// A level: its variable (-1: none), the columns before and after it, its nodes and children, its first move and their number, the boundary
// before it; fed: the children that have a parent; of a wide automaton, that boundary's first word among a sample's marks, and the level's first row where F has one for every column
struct Level { int var, nc, n1, up, down, move, moves, at; unsigned fed[2]; int word, row; };
constexpr int LEVEL = sizeof(Level) / 4;

// the same of two latents a lane; four terms at a time
struct Acc2 {
    Acc x, y;
    __device__ __forceinline__ void clear() { x.clear(); y.clear(); }
    __device__ __forceinline__ void add(const float2 (&v)[4]) {
        Acc p, q; p.a = q.a = 0.f;
        p.m = fmaxf(fmaxf(v[0].x, v[1].x), fmaxf(fmaxf(v[2].x, v[3].x), LOW)); q.m = fmaxf(fmaxf(v[0].y, v[1].y), fmaxf(fmaxf(v[2].y, v[3].y), LOW));
#pragma unroll
        for (int i = 0; i < 4; i++) { p.a += ex2(v[i].x - p.m); q.a += ex2(v[i].y - q.m); }
        x.add(p); y.add(q);
    }
    __device__ __forceinline__ float2 log() const { return two(x.log(), y.log()); }
};
// put(k, *from(k)) for k = tid, tid + N, .. < n: eight asked for at a time
template <int N, class From, class Put> __device__ __forceinline__ void fetch(int n, int tid, From from, Put put) {
    for (int k = tid; k < n; k += 8 * N) {
        int v[8];
#pragma unroll
        for (int u = 0; u < 8; u++) v[u] = k + u * N < n ? __ldg(from(k + u * N)) : 0;
#pragma unroll
        for (int u = 0; u < 8; u++) if (k + u * N < n) put(k + u * N, v[u]);
    }
}

// -------------------------------------------------------------------------------------------------

// A set of numbers in shared memory, 32 a word; the members before every word, in its 1,024 numbers, and before those
struct Marks {
    unsigned* word; int* before; int* base;
    static constexpr int words(int n) { return 2 * (n / 32 + 2) + n / 1024 + 2; }
    __device__ __forceinline__ Marks(int* at, int n) : word(reinterpret_cast<unsigned*>(at)), before(at + n / 32 + 2), base(at + 2 * (n / 32 + 2)) {}
    __device__ __forceinline__ int rank(int k) const { return base[k >> 10] + before[k >> 5] + __popc(word[k >> 5] & ((1u << (k & 31)) - 1u)); }
    __device__ __forceinline__ bool has(int k) const { return word[k >> 5] >> (k & 31) & 1u; }
    // of the numbers k < n with in(k), all threads of P warps together
    template <int P = WARPS, class In> __device__ __forceinline__ void make(int n, int tid, In in) const {
        const int lane = tid & 31, all = (n >> 5) + 1;
        for (int j = tid >> 5; j < all; j += P) { const int k = 32 * j + lane; const unsigned m = __ballot_sync(FULL, k < n && in(k)); if (lane == 0) word[j] = m; }
        __syncthreads();
        count<P>(n, tid);
    }
    // .. whose words are there. sync: a barrier of all P warps
    template <int P = WARPS> __device__ __forceinline__ void count(int n, int tid) const { count<P>(n, tid, []() { __syncthreads(); }); }
    template <int P, class Sync> __device__ __forceinline__ void count(int n, int tid, Sync sync) const {
        const int lane = tid & 31, all = (n >> 5) + 1, bases = (n >> 10) + 1;
        for (int g = tid >> 5; g < bases; g += P) {                      // (a lane a word)
            const int j = 32 * g + lane, mine = j < all ? __popc(word[j]) : 0, c = up_to(mine, lane);
            if (j < all) before[j] = c - mine;
            if (lane == 31 && g + 1 < bases) base[g + 1] = c;
        }
        if (tid == 0) base[0] = 0;
        sync();
        if (bases > 2) {
            if (tid == 0) for (int g = 2; g < bases; g++) base[g] += base[g - 1];
            sync();
        }
    }
    // the sum of the numbers of a warp's lanes up to one's own
    __device__ __forceinline__ static int up_to(int c, int lane) {
#pragma unroll
        for (int o = 1; o < 32; o *= 2) { const int y = __shfl_up_sync(FULL, c, o); c += lane >= o ? y : 0; }
        return c;
    }
};

// What is known of a list of slots, a variable's or a sample's variable's. By ORDER, and TABLE, of its slots alone:
//   book  of 16 bits: P, its classes; its slots by class (as they came within one), those of no token last [K]; the number of every one's class among the P (P: none) [K]; where every class begins, then where the last
//         ends [most + 1]; then, by slot, the number of its class [K]
//   names the class and the token of every slot, in the book's order (-1: none) [2][K]
//   spots, tokens  the table: a token (-1: an empty place) is at hashed(it) or as soon after as there was room; its slot
//   tiles  for EMIT: a record of every TILE slots -- 16 bits each: how many rows it has, one a class that is there (and one for the slots of none), and how many slots; its slots by row, number | row << 8 [TILE]; of every row, where
//         its sums go: the list's rows by class, a class's by tile [TILE]; and, a byte each, which of the slots it ends before [TILE]. In the book: where every class's rows begin, those of none the last [most + 2]; of every row, class << 3 | tile, then 2^16 - 1 [K]
// and of the LIVE MOVES of the automaton there -- a column and one next to it that some slot's class leads to --, told by the host (`reached.h`), or of a wide automaton by MOVES:
//   told  of 16 bits: n, how many; every one's first class [moves + 1]; those classes' numbers [pairs]
//   row   of 16 bits: the first live move of every column (from the last column on: how many there are) [W + 1]; every live move, column << 8 | next column [moves]; then of 32: every column's next ones, a bit each
//         [W][W / 32] (by MOVES the first of these alone, of the sets of classes in place of the columns: a set is live where the next one's number is larger)
struct Shape {                                                           // of these, and of the automaton's
    int K, V, C, W, nv, moves, pairs;                                    // moves, pairs: the most of a variable
    int bits;                                                            // words of a column's next ones (0: sets)
    __host__ __device__ int most() const { return K < C ? K : C; }
    __host__ __device__ int sorted() const { return (2 + 2 * K + most() + 1 + 1) & ~1; }
    __host__ __device__ int book() const { return sorted() + 2 * K + (most() + 3 & ~1); }                                      // (K: of 64s)
    __host__ __device__ int told() const { return (1 + moves + 1 + pairs + 1 + 1) & ~1; }
    __host__ __device__ int packed() const { return (W + 1 + (bits ? moves : 0) + 1) / 2; }
    __host__ __device__ int row() const { return packed() + W * bits; }                                                      // (in words)
};
struct Book {
    const u16* so; const u16* kr; const u16* cr; const u16* ks; const u16* rows; const u16* cells; const u16* mp; const u16* mc; int P, n;
    __device__ __forceinline__ Book(const u16* m, const u16* told, const Shape& s) : so(m + 2), kr(so + s.K), cr(kr + s.K), ks(m + s.sorted()), rows(ks + s.K), cells(rows + (s.most() + 3 & ~1)), mp(told + 1), mc(mp + s.moves + 1), P(m[0]), n(told[0]) {}
};
constexpr int TILE = 128, TILES = SLOTS / TILE, IN_TILES = 3, HEAD = 8, SHEET = HEAD + 2 * TILE + TILE / 2;                                  // (of 16 bits)
constexpr int RANGE = 1 << 19;           // tokens CHECK looks at at a time, a bit each
__host__ __device__ __forceinline__ int check_quads(int V) { return ((V < RANGE ? V : RANGE) + 127) / 128; }
// 16 bytes, or 4, on their way to shared memory, past the trackers; until all of a thread's are there, and all else that it has asked for before (hence not behind weights that are not needed yet)
__device__ __forceinline__ void send16(const float* to, const float* from) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((unsigned)__cvta_generic_to_shared(to)), "l"(from) : "memory"); }
__device__ __forceinline__ void send4(const int* to, const int* from) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"((unsigned)__cvta_generic_to_shared(to)), "l"(from) : "memory"); }
__device__ __forceinline__ void all_sent() { asm volatile("cp.async.wait_all;" ::: "memory"); }
// What blocks of one launch wait for (`question.cuh`): a word in the device's memory, which holds `turn` once others have written what it stands for (none: that was there before the launch). That is then read past what a cache may hold
struct After { const int* word; int turn; };
__device__ __forceinline__ void wait(const After& x) { if (x.word) { while (*const_cast<const volatile int*>(x.word) != x.turn) {} __threadfence(); } }
// What the host tells a launch, words from k on, a T's: among its arguments, or (brought) where a copy has brought it. One question for all of them
template <class T, int N> __device__ __forceinline__ T words_of(const int* brought, const int (&told)[N], int k) {
    int w[sizeof(T) / 4]; T x;
    if (brought) {
#pragma unroll
        for (int j = 0; j < (int)sizeof(T) / 4; j++) w[j] = __ldg(brought + k + j);
    } else {
#pragma unroll
        for (int j = 0; j < (int)sizeof(T) / 4; j++) w[j] = told[k + j];
    }
    memcpy(&x, w, sizeof(T)); return x;
}
template <bool HERE, class T> __device__ __forceinline__ T got(const T* p) { if constexpr (HERE) return *p; else return __ldg(p); }
// .. or for what the words themselves say, 32 bits beside the turn: then nobody needs a fence, nor to read anything behind it. A lane's three are what PREFIX has for the scores of a sample's one target: its outsides at two latents, as
// soon as the walk is there, and the total, which takes it a microsecond more and them nothing until their last step
__device__ __forceinline__ void leave(long long* at, float v, int turn) { *const_cast<volatile long long*>(at) = (long long)(unsigned)__float_as_int(v) | (long long)turn << 32; }
__device__ __forceinline__ void leave(long long* notes, int lane, float2 first, int turn) { leave(notes + lane, first.x, turn); leave(notes + 32 + lane, first.y, turn); }
__device__ __forceinline__ void leave_total(long long* notes, int lane, float total, int turn) { leave(notes + 64 + lane, total, turn); }
// (asked for once; then, as soon as it is needed, until it is there)
struct Word { const volatile long long* at; long long x; __device__ __forceinline__ float when(int turn) { while ((int)(x >> 32) != turn) x = *at; return __int_as_float((int)x); } };
__device__ __forceinline__ Word look(const long long* at) { const volatile long long* const p = at; return {p, *p}; }
__device__ __forceinline__ float2 find(const long long* notes, int lane, int turn) { Word x = look(notes + lane), y = look(notes + 32 + lane); return two(x.when(turn), y.when(turn)); }
__device__ __forceinline__ float find_total(const long long* notes, int lane, int turn) { return look(notes + 64 + lane).when(turn); }
constexpr int NOTE = 2 * 96;             // words of 32 bits, a sample's

// The lanes of a warp that have the same number as one's own; whether it is the first of them, and how many there are before it. (Of a word that only this warp writes to, or else by one lane for all of them: 32 that come to the
// same word with an atomic each take turns)
struct Alike { unsigned all; bool first; int before; };
__device__ __forceinline__ Alike alike(int x, int lane) { const unsigned m = __match_any_sync(FULL, x), b = m & ((1u << lane) - 1u); return {m, !b, __popc(b)}; }

// What CHECK has to say to the host, in words of 64 bits. The last 16 of each are the turn that it is of (`Said`: another one at every launch), so the host sees of every word by itself that it is there: a flag that says it of others
// needs a fence before it and one behind, as far as the host's memory, which take 5 us, however small the launch (RTX PRO 6000). By list: how many classes its slots have | how many rows EMIT leaves of it, one a class (or none) and tile,
// << 16 (`counts`: else 0; K of more classes than there is room to count them by) | BAD: a token comes twice, or is none of the vocabulary; then the classes, in order, three a word. By NODES input nodes, of `leaves` in all, a word: BAD:
// one of them is not certain of its own number
constexpr int A_WORD = 48; constexpr unsigned long long BAD = 1ull << 32, WORD = (1ull << A_WORD) - 1ull;
__host__ __device__ __forceinline__ int list_words(int C) { return 1 + ((C < SLOTS ? C : SLOTS) + 2) / 3; }                              // (the most of a list)
// where a list's k-th word is: the first 16 of all lists one list after another, as many as most have, and behind them the others. (What the device has written is in no cache of the host's: 100 ns a line, one after the other. So these lie close together,
// and the host asks for the ones of the next lists ahead)
__host__ __device__ __forceinline__ long list_word(int C, long lists, long list, int k) { const int all = list_words(C), near = all < 16 ? all : 16; return k < near ? list * near + k : lists * near + list * (all - near) + k - near; }
struct CheckArgs { const int* ids; const float* probs; const int* leaf; const int* token_class; unsigned long long* said; unsigned long long turn; int counts, K, V, N, lists, C, nodes, leaves; };
constexpr int NODES = 8;                 // as many input nodes a block: beside others' blocks there is room for few at a time
// Every slot's token (-1: none) and class, N threads; whether some token is past the vocabulary, or comes twice (`bits`: of check_quads(V) quads)
template <int EACH> struct Slots1 { int v[EACH], c[EACH]; };
template <int N> __device__ __forceinline__ Slots1<SLOTS / N> slots_of(const int* ids, const int* token_class, long list, int K, int V) {
    constexpr int EACH = SLOTS / N; const int tid = threadIdx.x; Slots1<EACH> x;
#pragma unroll
    for (int u = 0; u < EACH; u++) { const int k = tid + u * N; x.v[u] = k >= K ? -1 : ids ? __ldg(ids + list * K + k) : k < V ? k : -1; }
#pragma unroll
    for (int u = 0; u < EACH; u++) x.c[u] = x.v[u] >= 0 && x.v[u] < V ? __ldg(token_class + x.v[u]) : -1;
    return x;
}
template <int N, class Sync> __device__ __forceinline__ bool twice(const Slots1<SLOTS / N>& x, int V, unsigned* bits, Sync sync) {
    const int tid = threadIdx.x; int off = 0;
    for (int from = 0; from < V; from += RANGE) {
        for (int k = tid; k < check_quads(V); k += N) reinterpret_cast<int4*>(bits)[k] = make_int4(0, 0, 0, 0);
        sync();
#pragma unroll
        for (int u = 0; u < SLOTS / N; u++) {
            const int v = x.v[u], y = v - from; off |= v >= V;
            if (v < 0 || y < 0 || y >= RANGE || v >= V) continue;
            const unsigned bit = 1u << (y & 31); off |= (atomicOr(bits + (y >> 5), bit) & bit) != 0;
        }
        sync();
    }
    return off;
}
// the classes, a bit each, in words that are 0
template <int EACH> __device__ __forceinline__ void mark(const Slots1<EACH>& x, unsigned* word) {
#pragma unroll
    for (int u = 0; u < EACH; u++) { const int c = x.c[u]; if (alike(c, threadIdx.x & 31).first && c >= 0) atomicOr(word + (c >> 5), 1u << (c & 31)); }
}
// .. and these by tile, in `room` words that are anyone's: how many there are, in `all`, which is 0 (K: of too many classes)
template <int N, class Sync> __device__ __forceinline__ void count_rows(const Slots1<SLOTS / N>& x, int K, int C, unsigned* bits, int room, int* all, Sync sync) {
    const int tid = threadIdx.x, lane = tid & 31, words = (C + 1) * TILES / 32 + 1; const bool fits = words <= room;
    for (int k = tid; k < words && fits; k += N) bits[k] = 0u;
    sync();
#pragma unroll
    for (int u = 0; u < SLOTS / N; u++) {
        const int k = tid + u * N, at = k < K ? (x.c[u] < 0 ? C : x.c[u]) * TILES + k / TILE : -1;
        if (alike(at, lane).first && at >= 0 && fits) atomicOr(bits + (at >> 5), 1u << (at & 31));
    }
    sync();
    int mine = 0;
    for (int k = tid; k < words && fits; k += N) mine += __popc(bits[k]);
    mine = __reduce_add_sync(FULL, mine);
    if (lane == 0) atomicAdd(all, fits ? mine : tid ? 0 : K);
}
// by a warp: a list's classes, `kinds` a bit each, and more of it (some: room for them, u16 [SLOTS])
__device__ __forceinline__ void say(const CheckArgs& A, long list, const unsigned* kinds, int rows, bool bad, u16* some) {
    const int lane = threadIdx.x & 31, words = (A.C + 31) / 32; int all = 0; const auto to = [&](int k) { return A.said + list_word(A.C, A.lists, list, k); };
#pragma unroll 1
    for (int from = lane; from < words + lane; from += 32) {             // (a lane a word of the bits)
        unsigned on = from < words ? kinds[from] : 0u; const int mine = __popc(on), upto = Marks::up_to(mine, lane); int at = all + upto - mine;
        for (; on; on &= on - 1u) some[at++] = (u16)(32 * from + __ffs(on) - 1);
        all += __shfl_sync(FULL, upto, 31);
    }
    __syncwarp();
    if (lane == 0) *to(0) = (unsigned)(all | rows << 16) | (bad ? BAD : 0ull) | A.turn << A_WORD;
#pragma unroll 1
    for (int k = lane; 3 * k < all; k += 32) {
        const auto one = [&](int i) { return i < all ? (unsigned long long)some[i] : 0ull; };
        *to(1 + k) = one(3 * k) | one(3 * k + 1) << 16 | one(3 * k + 2) << 32 | A.turn << A_WORD;
    }
}
__device__ __forceinline__ void check_nodes(const CheckArgs& A, int i) {                                                                            // (NT threads)
    const int tid = threadIdx.x; int off = 0, at[NODES]; float p[NODES][SLOTS / NT]; if (tid >= NT) return;
#pragma unroll
    for (int u = 0; u < NODES; u++) at[u] = i * NODES + u < A.leaves ? __ldg(A.leaf + i * NODES + u) : -1;
#pragma unroll
    for (int u = 0; u < NODES; u++)
#pragma unroll
        for (int j = 0; j < SLOTS / NT; j++) { const int k = tid + j * NT; p[u][j] = at[u] >= 0 && k < A.N ? __ldg(A.probs + (long)at[u] * A.N + k) : 0.f; }
#pragma unroll
    for (int u = 0; u < NODES; u++) {
        const int me = (i * NODES + u) % A.N;
#pragma unroll
        for (int j = 0; j < SLOTS / NT; j++) { const int k = tid + j * NT; off |= at[u] >= 0 && k < A.N && p[u][j] != (k == me ? 1.f : 0.f); }
    }
    off = __syncthreads_or(off);
    if (!tid) A.said[(long)A.lists * list_words(A.C) + i] = (off ? BAD : 0ull) | A.turn << A_WORD;
}
__device__ __forceinline__ void check_list(const CheckArgs& A, int list, float* raw) {                                                              // (NT threads)
    const int tid = threadIdx.x, words = (A.C + 31) / 32; const auto x = slots_of<NT>(A.ids, A.token_class, list, A.K, A.V); unsigned* const word = reinterpret_cast<unsigned*>(raw);
    int* const more = reinterpret_cast<int*>(word) + 4 * check_quads(A.V); if (!tid) more[0] = more[1] = 0;                                 // (the rows; whether it is bad)
    if (twice<NT>(x, A.V, word, []() { __syncthreads(); })) more[1] = 1;
    if (A.counts) { count_rows<NT>(x, A.K, A.C, word, 4 * check_quads(A.V), more, []() { __syncthreads(); }); __syncthreads(); }
    for (int k = tid; k < words; k += NT) word[k] = 0u;                  // (no more classes than tokens)
    __syncthreads();
    mark(x, word);
    __syncthreads();
    if (tid < 32) say(A, list, word, more[0], more[1], reinterpret_cast<u16*>(more + 4));
}
__global__ void __launch_bounds__(NT) ch_check_kernel(const CheckArgs A) { extern __shared__ __align__(16) float raw[]; const int x = blockIdx.x; if (x < A.lists) check_list(A, x, raw); else check_nodes(A, x - A.lists); }

struct OrderArgs {
    Shape s;
    const int* ids; const int* token_class; u16* book; int* names; u16* tiles;                                                       // (tiles: none where EMIT does not read them)
};
constexpr int FEW_KINDS = 64;            // the classes of a list, with that of no token, up to which its slots are put in order by a mask each
// (one room: for the masks that few classes are put in order by, or for the radix's second list and its bits; then, behind that list, for what the tiles are told by)
constexpr int CELLS = TILES * (SLOTS + 1);
__host__ __device__ constexpr int order_room() { const int a = 2 * 32 * FEW_KINDS + FEW_KINDS, b = SLOTS + 2 * Marks::words(CELLS) + 2 * 32 * TILES + SLOTS + 1; return a > b ? a : b; }
__host__ __device__ __forceinline__ int order_words(const Shape& s, bool checks) { const int room = SLOTS + order_room(), bits = checks ? 4 * check_quads(s.V) : 0; return 2 * SLOTS + 4 + Marks::words(s.C) + (room > bits ? room : bits) + 3 + (checks ? SLOTS / 2 : 0); }
// (N threads, each of EACH slots; and, where it checks the list too, a warp more that tells the host while the others go on: they have a barrier of their own then)
template <int N, bool CHECKS = false> __device__ __forceinline__ void order_list(const OrderArgs& A, long list, float* raw, const CheckArgs* C = nullptr) {
    constexpr int EACH = SLOTS / N, P32 = N / 32;
    const int tid = threadIdx.x, lane = tid & 31;
    const Shape& s = A.s;
    const int K = s.K;
    int* i = reinterpret_cast<int*>(raw);
    auto room = [&](int n) { int* const at = i; i += n; return at; };
    const auto sync = []() { if constexpr (CHECKS) asm volatile("bar.sync 1, %0;" :: "n"(N) : "memory"); else __syncthreads(); };
    int* const rows = room(4); const Marks kinds(room(Marks::words(s.C) + 3 & ~3), s.C); int* const sT = room(SLOTS); int* const sC = room(SLOTS);                                   // the classes that there are; every slot's token, class
    int* src = room(SLOTS); int* const some = room(order_room()); int* dst = some;                                                         // class number << 16 | slot, twice
    unsigned* const sM = reinterpret_cast<unsigned*>(some); int* const sB = some + 32 * FEW_KINDS; int* const sA = sB + 32 * FEW_KINDS;                                       // a class's slots, a bit each; how many come before a word of these; a class's first place
    const Marks bits(some + SLOTS, SLOTS);
    if (CHECKS && tid >= N) {                                            // (once the classes are marked)
        __syncthreads();
        say(*C, list, kinds.word, rows[0], rows[1], reinterpret_cast<u16*>(reinterpret_cast<int*>(raw) + order_words(s, true) - SLOTS / 2));
        return;
    }
    auto x = slots_of<N>(A.ids, A.token_class, list, K, s.V); int* const v = x.v; const int* const c = x.c;
    for (int k = tid; k <= s.C >> 5; k += N) kinds.word[k] = 0u;
    if (!tid) rows[0] = rows[1] = 0;                                     // (how many rows; whether the list is bad)
    if constexpr (CHECKS) { if (twice<N>(x, s.V, reinterpret_cast<unsigned*>(src), sync)) rows[1] = 1; }
#pragma unroll
    for (int u = 0; u < EACH; u++) { v[u] = v[u] >= 0 && v[u] < s.V ? v[u] : -1; sT[tid + u * N] = v[u]; sC[tid + u * N] = c[u]; }
    sync();
    mark(x, kinds.word);
    if constexpr (CHECKS) { if (C->counts) count_rows<N>(x, K, s.C, reinterpret_cast<unsigned*>(src), SLOTS + order_room(), rows, sync); }
    __syncthreads();                                                     // (of all: the warp that tells the host begins)
    for (int k = tid; k < 32 * FEW_KINDS; k += N) sM[k] = 0u;
    // the slots by class, each class's as they come
    kinds.count<P32>(s.C, tid, sync);
    const int P = kinds.rank(s.C); int r[EACH];
#pragma unroll
    for (int u = 0; u < EACH; u++) r[u] = c[u] >= 0 ? kinds.rank(c[u]) : P;
    if (P < FEW_KINDS) {                                                 // a slot's place: after those of the classes before its own, and of its own those before it
        int before[EACH];
#pragma unroll
        for (int u = 0; u < EACH; u++) { const Alike a = alike(r[u], lane); before[u] = a.before; if (a.first) sM[32 * r[u] + (tid + u * N >> 5)] = a.all; }                     // (the warp's own word)
        sync();
        for (int g = tid >> 5; g <= P; g += P32) { const int mine = __popc(sM[32 * g + lane]), n = Marks::up_to(mine, lane); sB[32 * g + lane] = n - mine; if (lane == 31) sA[g] = n; }
        sync();
        if (tid < 32) {
            const int mine = lane <= P ? sA[lane] : 0, n = Marks::up_to(mine, lane), all = __shfl_sync(FULL, n, 31), more = lane + 32 <= P ? sA[lane + 32] : 0, n1 = Marks::up_to(more, lane);
            __syncwarp();
            if (lane <= P) sA[lane] = n - mine;
            if (lane + 32 <= P) sA[lane + 32] = all + n1 - more;
        }
        sync();
#pragma unroll
        for (int u = 0; u < EACH; u++) { const int k = tid + u * N; src[sA[r[u]] + sB[32 * r[u] + (k >> 5)] + before[u]] = r[u] << 16 | k; }
    } else {                                                             // by the bits of their class's number, one at a time, each keeping the order of the last
#pragma unroll
        for (int u = 0; u < EACH; u++) src[tid + u * N] = r[u] << 16 | (tid + u * N);
#pragma unroll 1
        for (int bit = 0; P >> bit; bit++) {
            sync();
            for (int j = tid >> 5; j <= SLOTS >> 5; j += P32) { const int k = 32 * j + lane; const unsigned m = __ballot_sync(FULL, k < SLOTS && !(src[k] >> (16 + bit) & 1)); if (lane == 0) bits.word[j] = m; }
            sync();
            bits.count<P32>(SLOTS, tid, sync);
            const int zeros = bits.rank(SLOTS);
#pragma unroll
            for (int u = 0; u < EACH; u++) { const int k = tid + u * N, x = src[k], before = bits.rank(k); dst[x >> (16 + bit) & 1 ? zeros + k - before : before] = x; }
            int* const y = src; src = dst; dst = y;
        }
    }
    sync();
    u16* const book = A.book + list * s.book(); const Book out(book, book, s);
#pragma unroll
    for (int u = 0; u < EACH; u++) {
        const int p = tid + u * N, x = src[p], r = x >> 16, slot = x & 0xffff, last = p ? src[p - 1] >> 16 : -1;
        if (p < K) {
            const_cast<u16*>(out.so)[p] = (u16)slot; const_cast<u16*>(out.kr)[p] = (u16)r; const_cast<u16*>(out.ks)[slot] = (u16)r;
            A.names[(2 * list) * K + p] = r < P ? sC[slot] : -1; A.names[(2 * list + 1) * K + p] = r < P ? sT[slot] : -1;
        }
        if (r != last) const_cast<u16*>(out.cr)[r] = (u16)p;             // (a class begins here, or the slots of none do)
    }
    if (tid == 0 && src[SLOTS - 1] >> 16 < P) const_cast<u16*>(out.cr)[P] = SLOTS;
    if (tid == 0) book[0] = (u16)P;
    if (!A.tiles) return;
    // for EMIT: which classes a tile has, by class and by tile; the places of its slots, by word; where every class ends
    const int kinds1 = P + 1, tiles = (K + TILE - 1) / TILE, all = TILES * kinds1;
    const Marks cells(some + SLOTS, CELLS), local(some + SLOTS + Marks::words(CELLS), CELLS);
    unsigned* const sW = reinterpret_cast<unsigned*>(some + SLOTS + 2 * Marks::words(CELLS)); int* const sP = reinterpret_cast<int*>(sW) + 32 * TILES; int* const sE = sP + 32 * TILES;
    for (int k = tid; k <= all >> 5; k += N) cells.word[k] = local.word[k] = 0u;
    for (int k = tid; k < 32 * TILES; k += N) sW[k] = 0u;
    sync();
    auto set = [](unsigned* word, int k) { atomicOr(word + (k >> 5), 1u << (k & 31)); };
#pragma unroll
    for (int u = 0; u < EACH; u++) {
        const int p = tid + u * N, x = p < K ? src[p] : -1, r = x >> 16, t = x < 0 ? TILES : (x & 0xffff) / TILE;                                                                                          // (behind K: there is no slot)
        const Alike a = alike(t, lane), b = alike(x < 0 ? -1 : TILES * r + t, lane);
        if (x < 0) continue;
        if (a.first) sW[32 * t + (p >> 5)] = a.all;
        if (b.first) { set(cells.word, TILES * r + t); set(local.word, kinds1 * t + r); }
        if (p + 1 == K || src[p + 1] >> 16 != r) sE[r] = p + 1;
    }
    sync();
    cells.count<P32>(all, tid, sync); local.count<P32>(all, tid, sync);
    static_assert(P32 >= TILES);
    if (const int t = tid >> 5; t < TILES) { const int mine = __popc(sW[32 * t + lane]); sP[32 * t + lane] = Marks::up_to(mine, lane) - mine; }
    sync();
    auto upto = [&](int t, int p) { const int w = min(p >> 5, 31); return sP[32 * t + w] + __popc(sW[32 * t + w] & (p < SLOTS ? (1u << (p & 31)) - 1u : ~0u)); };                                     // the tile's slots among the first p
    u16* const records = A.tiles + list * tiles * SHEET;
#pragma unroll
    for (int u = 0; u < EACH; u++) {
        const int p = tid + u * N, x = src[p], r = x >> 16, slot = x & 0xffff, t = slot / TILE; if (p >= K) continue;
        u16* const to = records + t * SHEET; const int row = local.rank(kinds1 * t + r) - local.rank(kinds1 * t), place = cells.rank(TILES * r + t); static_assert(1 << IN_TILES == TILES);
        const_cast<u16*>(out.cells)[place] = (u16)(r << IN_TILES | t);
        to[HEAD + upto(t, p)] = (u16)(slot % TILE | row << 8); to[HEAD + TILE + row] = (u16)place; reinterpret_cast<unsigned char*>(to + HEAD + 2 * TILE)[row] = (unsigned char)upto(t, sE[r]);
    }
    if (tid < tiles) { u16* const to = records + tid * SHEET; to[0] = (u16)(local.rank(kinds1 * (tid + 1)) - local.rank(kinds1 * tid)); to[1] = (u16)min(TILE, K - tid * TILE); }
    for (int r = tid; r <= kinds1; r += N) const_cast<u16*>(out.rows)[r] = (u16)cells.rank(TILES * r);
    for (int k = tid, rows = cells.rank(all); k < K; k += N) if (k >= rows) const_cast<u16*>(out.cells)[k] = 0xffffu;                                 // (no row)
}
__global__ void __launch_bounds__(NM) ch_order_kernel(const OrderArgs A) { extern __shared__ __align__(16) float raw[]; order_list<NM>(A, blockIdx.x, raw); }
// LISTS: both of a list, a block; then the input nodes
struct ListArgs { OrderArgs o; CheckArgs c; };
__global__ void __launch_bounds__(NT + 32) ch_lists_kernel(const ListArgs A) { extern __shared__ __align__(16) float raw[]; const int x = blockIdx.x; if (x < A.c.lists) order_list<NT, true>(A.o, x, raw, &A.c); else check_nodes(A.c, x - A.c.lists); }

// TABLE: a token has the first place from its own on that is empty as it comes
struct TableArgs { const int* ids; int* tokens; u16* spots; int K, V; };
__host__ __device__ constexpr int table_words() { return HASH + HASH / 2; }
__device__ __forceinline__ void table_list(const TableArgs& A, long list, float* raw) {                                                             // (NT threads)
    int* const sN = reinterpret_cast<int*>(raw); u16* const sS = reinterpret_cast<u16*>(sN + HASH); constexpr int EACH = SLOTS / NT; const int tid = threadIdx.x; int v[EACH]; unsigned h[EACH]; bool left[EACH], more = false;
#pragma unroll
    for (int u = 0; u < EACH; u++) { const int k = tid + u * NT; v[u] = k >= A.K ? -1 : A.ids ? __ldg(A.ids + list * A.K + k) : k < A.V ? k : -1; }
    for (int k = tid; k < HASH; k += NT) sN[k] = -1;
    __syncthreads();
#pragma unroll
    for (int u = 0; u < EACH; u++) { left[u] = v[u] >= 0 && v[u] < A.V; h[u] = hashed(v[u]); more = more || left[u]; }
    while (more) {
        int was[EACH]; more = false;
#pragma unroll
        for (int u = 0; u < EACH; u++) was[u] = left[u] ? atomicCAS(sN + h[u], -1, v[u]) : 0;
#pragma unroll
        for (int u = 0; u < EACH; u++) if (left[u]) { if (was[u] == -1) { sS[h[u]] = (u16)(tid + u * NT); left[u] = false; } else { h[u] = (h[u] + 1) & (HASH - 1); more = true; } }
    }
    __syncthreads();
    for (int k = tid; k < HASH + WINDOW; k += NT) { A.tokens[list * (HASH + WINDOW) + k] = sN[k & (HASH - 1)]; A.spots[list * (HASH + WINDOW) + k] = sS[k & (HASH - 1)]; }
}
__global__ void __launch_bounds__(NT) ch_table_kernel(const TableArgs A) { extern __shared__ __align__(16) float raw[]; table_list(A, blockIdx.x, raw); }                                  // CTA a list

// The live moves of a wide automaton's sets of classes, or of other lists of classes: with a class that is among the slots'. eoff [variables + 1][2]: a variable's first list, the first of their classes; cptr: where a list's begin; every:
// whether those with none of the slots' are told too, as of none
struct MovesArgs { Shape s; const int* eoff; const int* cptr; const int* clist; const u16* book; const int* names; u16* told; int* rows; int every; };
__host__ __device__ __forceinline__ int moves_words(const Shape& s) { return s.C + (s.pairs + 1) / 2 + s.moves + 1 + Marks::words(s.pairs) + Marks::words(s.moves); }
__global__ void __launch_bounds__(NM) ch_moves_kernel(const MovesArgs A) {                                                    // CTA a list
    extern __shared__ __align__(16) float raw[];
    const int tid = threadIdx.x;
    const Shape& s = A.s;
    const int K = s.K, t = blockIdx.x % s.nv; const long list = blockIdx.x;
    int* i = reinterpret_cast<int*>(raw);
    auto room = [&](int n) { int* const at = i; i += n; return at; };
    int* const sH = room(s.C); u16* const sP = reinterpret_cast<u16*>(room((s.pairs + 1) / 2)); int* const sE = room(s.moves + 1);      // a class's number, from 1 (0: it is none of the slots'); the lists' classes (under 2^16: sH has room for all), where a list's begin
    const Marks pair(room(Marks::words(s.pairs)), s.pairs), move(room(Marks::words(s.moves)), s.moves);
    const int2 o0 = __ldg(reinterpret_cast<const int2*>(A.eoff) + t), o1 = __ldg(reinterpret_cast<const int2*>(A.eoff) + t + 1);
    int c[2], r[2];
#pragma unroll
    for (int u = 0; u < 2; u++) { const int p = tid + u * NM; c[u] = p < K ? __ldg(A.names + 2 * list * K + p) : -1; r[u] = p < K ? __ldg(A.book + list * s.book() + 2 + K + p) : 0; }
    const int e0 = o0.x, c0 = o0.y, ne = o1.x - e0, np = o1.y - c0;
    {
        const int* const cp = A.cptr + e0 - np;
        fetch<NM>(np + ne + 1, tid, [&](int k) { return k < np ? A.clist + c0 + k : cp + k; }, [&](int k, int x) { if (k < np) sP[k] = (u16)x; else sE[k - np] = x - c0; });
    }
    for (int k = tid; k < s.C; k += NM) sH[k] = 0;
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 2; u++) if (c[u] >= 0) sH[c[u]] = r[u] + 1;
    __syncthreads();
    pair.make(np, tid, [&](int k) { return sH[sP[k]] != 0; });
    move.make(ne, tid, [&](int k) { return A.every || pair.rank(sE[k + 1]) > pair.rank(sE[k]); });
    const int n = move.rank(ne);
    u16* const told = A.told + list * s.told(); const Book out(A.book + list * s.book(), told, s); u16* const first = reinterpret_cast<u16*>(A.rows + list * s.row());
    for (int k = tid; k < np; k += NM) if (pair.has(k)) const_cast<u16*>(out.mc)[pair.rank(k)] = (u16)(sH[sP[k]] - 1);
    for (int k = tid; k < ne; k += NM) if (move.has(k)) const_cast<u16*>(out.mp)[move.rank(k)] = (u16)pair.rank(sE[k]);
    for (int q = tid; q <= s.W; q += NM) first[q] = (u16)move.rank(q);
    if (tid == 0) { const_cast<u16*>(out.mp)[n] = (u16)pair.rank(np); told[0] = (u16)n; }
}

// -------------------------------------------------------------------------------------------------

}  // namespace
#include "emit.cuh"
namespace {

constexpr int RP = 68;                   // a rank's 64 floats in shared memory
// y, and sX [j][PAD], in the place of the factors: a tile of a sum's weights, its nodes i < 64 and children j0 + j (y: the thread's four by four): log2 of theta e^(..), NEG
// where there is none
__device__ __forceinline__ void weights_tile(const Sum& s, const float* theta, long b, int j0, int tid, float* sA, float* sB, float* sX, float4 (&out)[4]) {
    const int lane = tid & 31, w = tid >> 5, i0 = 4 * (tid & 15), t0 = 4 * (tid >> 4), child = j0 + 32 * (w & 1) + lane, r4 = 4 * (lane & 7);
    const bool one = s.lb >= 2 && s.lc >= 2, quads = quads_of(s, theta); // (the thread's four by four lie in one block)
    // 32 ranks of a term from c on: A, a thread four ranks of two nodes (where its rows allow: else one rank of eight nodes), B, eight ranks of a child
    float4 a[2][2]; float x[2][8], y[2][8]; int col[2];
    auto ask_a = [&](int t, int c) {
        const float* const A = s.A[t] + b * s.sA[t] + c;
        if (s.wide) {
#pragma unroll
            for (int u = 0; u < 2; u++) { const int i = 4 * w + 32 * u + (lane >> 3); a[t][u] = c + r4 < s.R[t] && i < s.M ? __ldg(reinterpret_cast<const float4*>(A + i * s.R[t] + r4)) : all4(0.f); }
        } else {
#pragma unroll
            for (int u = 0; u < 8; u++) x[t][u] = c + lane < s.R[t] && w + 8 * u < s.M ? __ldg(A + (w + 8 * u) * s.R[t] + lane) : 0.f;
        }
    };
    auto ask_b = [&](int t, int c) {
        const float* const B = s.B[t] + b * s.sB[t] + (long)c * s.W[t];
#pragma unroll
        for (int u = 0; u < 8; u++) { const int r = (w >> 1) + 4 * u; y[t][u] = c + r < s.R[t] && col[t] >= 0 ? __ldg(B + r * s.W[t] + col[t]) : 0.f; }
    };
    auto keep = [&](int t, int r0, int c) {
        if (s.wide) {
#pragma unroll
            for (int u = 0; u < 2; u++) if (c + r4 < s.R[t]) { float* const o = sA + (r0 + c + r4) * RP + 4 * w + 32 * u + (lane >> 3); o[0] = a[t][u].x; o[RP] = a[t][u].y; o[2 * RP] = a[t][u].z; o[3 * RP] = a[t][u].w; }
        } else {
#pragma unroll
            for (int u = 0; u < 8; u++) if (c + lane < s.R[t]) sA[(r0 + c + lane) * RP + w + 8 * u] = x[t][u];
        }
#pragma unroll
        for (int u = 0; u < 8; u++) { const int r = c + (w >> 1) + 4 * u; if (r < s.R[t]) sB[(r0 + r) * RP + 32 * (w & 1) + lane] = y[t][u]; }
    };
#pragma unroll
    for (int t = 0; t < 2; t++) { ask_a(t, 0); col[t] = !s.R[t] || child >= s.N ? -1 : s.map[t] ? __ldg(s.map[t] + child) : child; }
    const int f = j0 + t0 < s.N && i0 < s.M ? __ldg(s.first + (i0 >> s.lb) * s.blocks + ((j0 + t0) >> s.lc)) : -1;
    float p[4], th[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++) p[j] = s.C && j0 + t0 + j < s.N ? __ldg(s.C + b * s.sC + j0 + t0 + j) : 0.f;
    if (s.map[0]) { ask_b(1, 0); ask_b(0, 0); } else { ask_b(0, 0); ask_b(1, 0); }                                                      // (first the term that need not wait for its columns)
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int c = j0 + t0 + j;
        if (one) {
            const float* const at = theta + f + ((c & ((1 << s.lc) - 1)) << s.lb) + (i0 & ((1 << s.lb) - 1));
            if (quads) { const float4 q = f >= 0 ? __ldg(reinterpret_cast<const float4*>(at)) : all4(0.f); th[j][0] = q.x; th[j][1] = q.y; th[j][2] = q.z; th[j][3] = q.w; continue; }
#pragma unroll
            for (int i = 0; i < 4; i++) th[j][i] = f >= 0 ? __ldg(at + i) : 0.f;
        } else {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int g = c < s.N && i0 + i < s.M ? __ldg(s.first + ((i0 + i) >> s.lb) * s.blocks + (c >> s.lc)) : -1;
                th[j][i] = g < 0 ? 0.f : __ldg(theta + g + ((c & ((1 << s.lc) - 1)) << s.lb) + ((i0 + i) & ((1 << s.lb) - 1)));
            }
        }
    }
    keep(0, 0, 0); keep(1, s.R[0], 0);
#pragma unroll
    for (int t = 0; t < 2; t++) for (int c = 32; c < s.R[t]; c += 32) { ask_a(t, c); ask_b(t, c); keep(t, t ? s.R[0] : 0, c); }                 // (more ranks: 32 at a time)
    float v[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) v[j][i] = 0.f;
    __syncthreads();
#pragma unroll 4
    for (int r = 0; r < s.R[0] + s.R[1]; r++) {
        const float4 g = *reinterpret_cast<const float4*>(sA + r * RP + i0), h = *reinterpret_cast<const float4*>(sB + r * RP + t0);
        const float hj[4] = {h.x, h.y, h.z, h.w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            v[j][0] = fmaf(g.x, hj[j], v[j][0]); v[j][1] = fmaf(g.y, hj[j], v[j][1]); v[j][2] = fmaf(g.z, hj[j], v[j][2]); v[j][3] = fmaf(g.w, hj[j], v[j][3]);
        }
    }
    __syncthreads();                                                     // (the factors are read)
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float z[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float q = th[j][i];
            const bool tiny = q < 0x1p-126f;                             // (a denormal, or none)
            const float l = (v[j][i] + p[j]) * LOG2E + (lg(tiny ? q * 0x1p24f : q) - (tiny ? 24.f : 0.f));
            z[i] = q == 0.f ? NEG : l;
        }
        out[j] = make_float4(z[0], z[1], z[2], z[3]);
        *reinterpret_cast<float4*>(sX + (t0 + j) * PAD + i0) = out[j];
    }
    __syncthreads();
}

// The `tiles` of sums, the first `levels` of them levels': a tile a sample; then variables': K / 64 a sample. Or, for EMIT, after the levels' the first terms of variables' (P: `first_term`), a block a sample
// (before these `logged` blocks of the logs of the table that variables share, `of` one of them: `log_tile`)
struct WeightArgs { Sum s[MOST_SUMS]; Sum of; float* logs; int logged; const float* theta; float* W; float* U; float* D; float* L; float* part; float* P; int K, nv, BW, BT, levels, tiles, cols; };

// W [level][b][child][node], D [level][b][node][child], U [level][b][node / 32][child / 4][node % 32][child % 4] (`eight_up`); L [b][variable][K][64], part [b][variable][K / 64][64]
__device__ __forceinline__ void weights_item(const WeightArgs& A, int item, float* raw) {                                                            // (NT threads)
    if (item >= A.tiles && (item -= A.logged) < A.tiles) { log_tile(A.of, A.theta, item + A.logged - A.tiles, A.logs); return; }
    if (item >= A.tiles) { const int x = item - A.tiles; first_term(A.s[A.levels + x / A.BT], x % A.BT, A.nv, A.cols, A.P, raw); return; }
    const int first = item, slots = first - A.levels * A.BW, tiles = A.K / 64;
    const int n = slots < 0 ? first / A.BW : A.levels + slots / (A.BT * tiles), x = slots < 0 ? first % A.BW : slots % (A.BT * tiles);
    const int b = slots < 0 ? x : x / tiles, tile = slots < 0 ? 0 : x % tiles;
    const Sum& s = A.s[n];
    const int tid = threadIdx.x, lane = tid & 31, i = 8 * (tid >> 5) + (lane >> 2), c = lane & 3, i0 = 4 * (tid & 15), t0 = 4 * (tid >> 4), R = s.R[0] + s.R[1];
    float* const sX = raw; float* const sA = raw; float* const sB = sA + RP * R; float* const sZ = raw + max(64 * PAD, 2 * RP * R);
    float4 mine[4];
    weights_tile(s, A.theta, b, 64 * tile, tid, sA, sB, sX, mine);
    if (s.id < 0) {                                                      // (the slots' weights are done)
        float* const o = A.L + (((long)b * A.nv - 1 - s.id) * A.K + 64 * tile + t0) * 64 + i0;
#pragma unroll
        for (int j = 0; j < 4; j++) *reinterpret_cast<float4*>(o + 64 * j) = mine[j];
    }
    // over the tile's children of node i, a lane a quarter of them: relative to the largest
    float y[16], m = NEG, a = 0.f;
#pragma unroll
    for (int k = 0; k < 16; k++) y[k] = sX[(4 * k + c) * PAD + i];
#pragma unroll
    for (int k = 0; k < 16; k++) m = fmaxf(m, y[k]);
    m = fmaxf(m, shx(m, 2)); m = fmaxf(m, shx(m, 1));
    m = m == NEG ? 0.f : m;
#pragma unroll
    for (int k = 0; k < 16; k++) a += ex2(y[k] - m);
    a += shx(a, 2); a += shx(a, 1);
    const float all = a == 0.f ? NEG : m + lg(a);
    if (s.id < 0) { if (c == 0) A.part[((long)b * A.nv - 1 - s.id) * tiles * 64 + tile * 64 + i] = all; return; }
    if (c == 0) sZ[i] = s.norm && all != NEG ? all : 0.f;
    __syncthreads();
    const float4 z = *reinterpret_cast<const float4*>(sZ + i0);
    const long at = ((long)s.id * A.BW + b) * 4096;
    float4 e[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float4 u = make_float4(mine[j].x - z.x, mine[j].y - z.y, mine[j].z - z.z, mine[j].w - z.w);
        e[j] = make_float4(ex2(u.x + UP2), ex2(u.y + UP2), ex2(u.z + UP2), ex2(u.w + UP2));
        *reinterpret_cast<float4*>(A.W + at + (t0 + j) * 64 + i0) = u;
    }
    float4* const d = reinterpret_cast<float4*>(A.D + at + i0 * 64 + t0);
    float4* const up = reinterpret_cast<float4*>(A.U + at) + 512 * (i0 >> 5) + 8 * t0 + (i0 & 31);
    d[0] = up[0] = make_float4(e[0].x, e[1].x, e[2].x, e[3].x); d[16] = up[1] = make_float4(e[0].y, e[1].y, e[2].y, e[3].y);
    d[32] = up[2] = make_float4(e[0].z, e[1].z, e[2].z, e[3].z); d[48] = up[3] = make_float4(e[0].w, e[1].w, e[2].w, e[3].w);
}
__global__ void __launch_bounds__(NT) ch_weights_kernel(const WeightArgs A) { extern __shared__ __align__(16) float raw[]; weights_item(A, blockIdx.x, raw); }

// BEGIN: the blocks of CHECK, ORDER and TABLE, as many of them as are wanted, and of WEIGHTS in one launch, beside one another: none needs what another makes. CHECK's are the first: the host waits for these
struct BeginArgs { WeightArgs w; CheckArgs c; OrderArgs o; TableArgs t; int lists, nodes, orders, tables; };
static_assert(sizeof(BeginArgs) <= 4096);
__global__ void __launch_bounds__(NT) ch_begin_kernel(const BeginArgs A) {
    extern __shared__ __align__(16) float raw[];
    int x = blockIdx.x;
    if (x < A.lists) { check_list(A.c, x, raw); return; }
    if ((x -= A.lists) < A.nodes) { check_nodes(A.c, x); return; }
    if ((x -= A.nodes) < A.orders) { order_list<NT>(A.o, x, raw); return; }
    if ((x -= A.orders) < A.tables) { table_list(A.t, x, raw); return; }
    weights_item(A.w, x - A.tables, raw);
}

// -------------------------------------------------------------------------------------------------

// eoff: where a variable's moves begin (none: after as many as a variable has at most of each before it); own: 1 where a sample has slots of its own; kinds: the most classes of a list. The classes' sums are made of the slots' weights, or
// of the rows that EMIT leaves of every tile: [sample][variable][all][64]
struct MassArgs { Shape s; const float* L; const float* part; float* Z; float* T; const u16* book; const u16* told; const int* eoff; const float* rows; int E, G, own, all, kinds; };
__host__ __device__ constexpr int stretches(int G) { return NT / (G / 4) < 64 ? NT / (G / 4) : 64; }
// what a slot of log2 weight x adds to a node of log2 sum z, 2^100 times as large: nothing if it has none, else at least the least normal number
__device__ __forceinline__ float amount(float x, float z) { const float y = ex2(x - z + UP1); return x == NEG ? 0.f : y < 0x1p-126f ? 0x1p-126f : y; }
__device__ __forceinline__ float4 amount(float4 x, float4 z) { return make_float4(amount(x.x, z.x), amount(x.y, z.y), amount(x.z, z.z), amount(x.w, z.w)); }

// By slots: they lie by class. A thread sums a stretch of them for four nodes, class by class: of its first and its last class there may be more in
// the stretches beside it (sB; a stretch of one class: its first), the others are done (sF). Then every class puts its pieces together. Of rows: a thread a class for four nodes, its at most TILES of them in logs (sB); what these
// add up to is the nodes' sums, and relative to them the classes' (sF). Last every live move adds up its classes
__global__ void __launch_bounds__(NT) ch_masses_kernel(const MassArgs A) {                                      // CTA (G nodes, variable, b)
    extern __shared__ __align__(16) float raw[];
    const Shape& s = A.s;
    const int tid = threadIdx.x, G = A.G, Q = G / 4, lq = __ffs(Q) - 1, H = stretches(G), len = s.K / H, q = tid & (Q - 1), h = tid >> lq, z0 = G * blockIdx.x, t = blockIdx.y;
    const long b = blockIdx.z, at = b * s.nv + t, list = A.own ? at : t; const bool slots = !A.rows;
    float4* const sB = reinterpret_cast<float4*>(raw); float4* const sF = sB + (slots ? 2 * H : A.kinds + 1) * Q;                       // [H][2][Q], or [classes, and none][Q]; [kinds][Q]
    float* const sZ = reinterpret_cast<float*>(sF + A.kinds * Q); int* const sI = reinterpret_cast<int*>(sZ + 12 * G);                 // [12 G], the book
    const int e0 = A.eoff ? __ldg(A.eoff + 2 * t) : t * s.moves;
    float part[4]; const int tiles = s.K / 64;                           // the nodes' sums over all slots, a thread a quarter of the tiles
#pragma unroll
    for (int u = 0; u < 4; u++) { const int k = (tid & 3) + 4 * u; part[u] = slots && tid < 4 * G && k < tiles ? __ldg(A.part + (at * tiles + k) * 64 + z0 + (tid >> 2)) : NEG; }
    const int* const book = reinterpret_cast<const int*>(A.book + list * s.book()); const int own = s.sorted() / 2, more = s.told() / 2; const int* const told = reinterpret_cast<const int*>(A.told + list * s.told()) - own;
    const int* const rows = book + (s.sorted() + s.K) / 2 - own - more; const int all = own + more + (slots ? 0 : (s.most() + 3) / 2);                                                     // (then where the classes' rows begin)
    fetch<NT>(all, tid, [&](int k) { return (k < own ? book : k < own + more ? told : rows) + k; }, [&](int k, int v) { sI[k] = v; });
    if (slots && tid < 4 * G) { Acc a; a.clear(); a.add(part[0]); a.add(part[1]); a.add(part[2]); a.add(part[3]); sZ[G + 2 * tid] = a.m; sZ[G + 2 * tid + 1] = a.a; }
    __syncthreads();
    const Book m(reinterpret_cast<const u16*>(sI), reinterpret_cast<const u16*>(sI + own), s);
    const int P = m.P, n = m.n, end = m.cr[P];
    // what a node's parts add up to, four threads each: its sum
    auto total = [&]() {
        __syncthreads();
        if (tid < G) {
            Acc a; a.clear();
#pragma unroll
            for (int k = 0; k < 4; k++) a.add(Acc{sZ[G + 2 * (4 * tid + k)], sZ[G + 2 * (4 * tid + k) + 1]});
            const float z = a.log();
            A.Z[at * 64 + z0 + tid] = sZ[tid] = z == NEG ? 0.f : z;
        }
        __syncthreads();
    };
    if (!slots) {
        const u16* const first = reinterpret_cast<const u16*>(sI + own + more); const float4* const from = reinterpret_cast<const float4*>(A.rows + at * A.all * 64 + z0);
        for (int k = tid; k < (P + 1) * Q; k += NT) {
            const int c = k >> lq, i = k & (Q - 1), r0 = first[c], r1 = first[c + 1]; float4 v[TILES]; Acc a[4];
#pragma unroll
            for (int u = 0; u < TILES; u++) v[u] = r0 + u < r1 ? __ldg(from + (r0 + u) * 16 + i) : all4(NEG);
#pragma unroll
            for (int j = 0; j < 4; j++) a[j].clear();
#pragma unroll
            for (int u = 0; u < TILES; u++) { a[0].add(v[u].x); a[1].add(v[u].y); a[2].add(v[u].z); a[3].add(v[u].w); }
            sB[k] = make_float4(a[0].log(), a[1].log(), a[2].log(), a[3].log());
        }
        __syncthreads();
        if (tid < 4 * G) {                                               // (a node's classes: a quarter of them a thread)
            const int i = tid >> 2; const float* const x = reinterpret_cast<const float*>(sB) + i; Acc a; a.clear();
            for (int c = tid & 3; c <= P; c += 16) {
                float v[4];
#pragma unroll
                for (int u = 0; u < 4; u++) v[u] = c + 4 * u <= P ? x[(c + 4 * u) * G] : NEG;
#pragma unroll
                for (int u = 0; u < 4; u++) a.add(v[u]);
            }
            sZ[G + 2 * tid] = a.m; sZ[G + 2 * tid + 1] = a.a;
        }
        total();
        for (int k = tid; k < P * Q; k += NT) {
            const float4 z = *reinterpret_cast<const float4*>(sZ + 4 * (k & (Q - 1))), x = sB[k], y = make_float4(x.x - z.x, x.y - z.y, x.z - z.z, x.w - z.w);
            sB[k] = y; sF[k] = amount(y, all4(0.f));
        }
    } else {
        total();
        const float4* const L = reinterpret_cast<const float4*>(A.L + at * s.K * 64 + z0);
        if (h < H) {
            const float4 z = *reinterpret_cast<const float4*>(sZ + 4 * q);
            const int p0 = h * len, p1 = min(p0 + len, end);
            float4 a = all4(0.f);
            int was = p0 < p1 ? m.kr[p0] : -1, runs = 0;
            for (int p = p0; p < p1; p += 8) {
                int r[8]; float4 v[8];
#pragma unroll
                for (int u = 0; u < 8; u++) { const bool on = p + u < p1; r[u] = on ? m.kr[p + u] : -1; v[u] = on ? __ldg(L + (int)m.so[p + u] * 16 + q) : all4(NEG); }
#pragma unroll
                for (int u = 0; u < 8; u++) v[u] = amount(v[u], z);
#pragma unroll
                for (int u = 0; u < 8; u++) if (r[u] >= 0) {
                    if (r[u] != was) { *(runs++ ? sF + was * Q + q : sB + 2 * h * Q + q) = a; was = r[u]; a = all4(0.f); }
                    a = add4(a, v[u]);
                }
            }
            if (was >= 0) sB[(2 * h + (runs ? 1 : 0)) * Q + q] = a;
        }
        __syncthreads();
        for (int k = tid; k < P * Q; k += NT) {
            const int c = k >> lq, i = k & (Q - 1), h0 = m.cr[c] / len, h1 = (m.cr[c + 1] - 1) / len;
            const bool begins = m.kr[h0 * len] == c, ends = m.kr[min((h0 + 1) * len, end) - 1] == c;
            if (!begins && !ends) continue;                              // (between two others in one stretch)
            float4 a = sB[(2 * h0 + (begins ? 0 : 1)) * Q + i];
            for (int j = h0 + 1; j <= h1; j += 4) {
                float4 v[4];
#pragma unroll
                for (int u = 0; u < 4; u++) v[u] = j + u <= h1 ? sB[2 * (j + u) * Q + i] : all4(0.f);
                a = add4(a, add4(add4(v[0], v[1]), add4(v[2], v[3])));
            }
            sF[c * Q + i] = a;
        }
    }
    __syncthreads();
    for (int k = tid; k < n * Q; k += NT) {
        const int e = k >> lq, i = k & (Q - 1), c0 = m.mp[e], c1 = m.mp[e + 1];
        float4 a = all4(0.f);
        for (int c = c0; c < c1; c += 8) {
            int r[8]; float4 v[8];
#pragma unroll
            for (int u = 0; u < 8; u++) r[u] = c + u < c1 ? m.mc[c + u] : -1;
#pragma unroll
            for (int u = 0; u < 8; u++) v[u] = r[u] >= 0 ? sF[r[u] * Q + i] : all4(0.f);
            a = add4(a, add4(add4(add4(v[0], v[1]), add4(v[2], v[3])), add4(add4(v[4], v[5]), add4(v[6], v[7]))));
        }
        const float x[4] = {a.x, a.y, a.z, a.w};
        float y[4]; bool low = false;
#pragma unroll
        for (int j = 0; j < 4; j++) { const float l = lg(x[j]) - UP1; y[j] = x[j] == 0.f ? NEG : l; low = low || (x[j] > 0.f && x[j] < SURE1); }
        if (__builtin_expect(low, 0)) {                                  // (too small to be sure of: in logs, class by class, or slot by slot)
            const float4 z = *reinterpret_cast<const float4*>(sZ + 4 * i), none = all4(NEG); const float4* const L = reinterpret_cast<const float4*>(A.L + at * s.K * 64 + z0);
            Acc r[4];
#pragma unroll
            for (int j = 0; j < 4; j++) r[j].clear();
            auto add = [&](const float4& v) { r[0].add(v.x); r[1].add(v.y); r[2].add(v.z); r[3].add(v.w); };
            for (int c = c0; c < c1; c++) {
                if (!slots) { add(sB[m.mc[c] * Q + i]); continue; }
                for (int p = m.cr[m.mc[c]], p1 = m.cr[m.mc[c] + 1]; p < p1; p += 4) {
                    float4 v[4];
#pragma unroll
                    for (int u = 0; u < 4; u++) v[u] = p + u < p1 ? __ldg(L + (int)m.so[p + u] * 16 + i) : none;
#pragma unroll
                    for (int u = 0; u < 4; u++) add(v[u]);
                }
            }
            const float4 less = slots ? z : all4(0.f);
            y[0] = r[0].log() - less.x; y[1] = r[1].log() - less.y; y[2] = r[2].log() - less.z; y[3] = r[3].log() - less.w;
        }
        *reinterpret_cast<float4*>(A.T + (b * A.E + e0 + e) * 64 + z0 + 4 * i) = make_float4(y[0], y[1], y[2], y[3]);
    }
}

// level [variables][2]: the sum that a variable hangs under, and one above it that has none (-1: there is no such one), which is multiplied in; open [b][variable][node][child], norm [b][variable][stride]: what a node's come
// less, then the least of parameters that are all 1; root [b][child]: the first variable's, whose sum has one node
struct OpenArgs { const float* W; const int2* level; float* open; float* norm; float* root; int BW, nv, stride; };
__global__ void __launch_bounds__(NT) ch_open_kernel(const OpenArgs A) {                                         // CTA (variable, b)
    __shared__ float sX[4096], sB[4096], sM[4][64], sA[4][64];           // by child, then by node, as W lies
    const int tid = threadIdx.x, t = blockIdx.x, b = blockIdx.y, i = tid & 63, q = tid >> 6; const int2 at = __ldg(A.level + t);
    const float* const W = A.W + ((long)at.x * A.BW + b) * 4096; const float* const over = at.y < 0 ? nullptr : A.W + ((long)at.y * A.BW + b) * 4096;
    if (!t) {                                                            // (child i, a quarter of what is between it and the root)
        float x[16], y[16];
#pragma unroll
        for (int u = 0; u < 16; u++) { const int k = 4 * u + q; x[u] = over || !k ? __ldg(W + 64 * i + k) : NEG; y[u] = over ? __ldg(over + 64 * k) : 0.f; }
        Acc a; a.clear();
#pragma unroll
        for (int u = 0; u < 16; u++) a.add(x[u] + y[u]);
        sM[q][i] = a.m; sA[q][i] = a.a;
        __syncthreads();
        if (q) return;
#pragma unroll
        for (int k = 1; k < 4; k++) a.add(Acc{sM[k][i], sA[k][i]});
        A.root[(long)b * 64 + i] = a.log();
        return;
    }
    auto read = [&](float* to, const float* from) {
        float4 x[4];
#pragma unroll
        for (int u = 0; u < 4; u++) x[u] = __ldg(reinterpret_cast<const float4*>(from) + tid + u * NT);
#pragma unroll
        for (int u = 0; u < 4; u++) { float* const o = to + 4 * (tid + u * NT); o[0] = x[u].x; o[1] = x[u].y; o[2] = x[u].z; o[3] = x[u].w; }
    };
    read(sX, W);
    if (over) read(sB, over);
    __syncthreads();
    if (over) {                                                          // (child k >> 6 of node k & 63, by what is between them)
        float y[16];
        for (int u = 0; u < 16; u++) {
            const int k = tid + u * NT; Acc a; a.clear();
            for (int j = 0; j < 64; j++) a.add(sX[(k & ~63) + j] + sB[64 * j + (k & 63)]);
            y[u] = a.log();
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 16; u++) sX[tid + u * NT] = y[u];
        __syncthreads();
    }
    float m = NEG;
#pragma unroll
    for (int u = 0; u < 16; u++) m = fmaxf(m, sX[64 * (4 * u + q) + i]);
    sM[q][i] = m;
    __syncthreads();
    m = fmaxf(fmaxf(sM[0][i], sM[1][i]), fmaxf(sM[2][i], sM[3][i]));
    float* const open = A.open + (((long)b * A.nv + t) * 64 + i) * 64; float* const norm = A.norm + ((long)b * A.nv + t) * A.stride;
#pragma unroll
    for (int u = 0; u < 16; u++) { const float x = sX[64 * (4 * u + q) + i]; open[4 * u + q] = x == NEG ? NEG : x - m; }
    if (tid < 64) norm[i] = m == NEG ? 0.f : -m;
    else if (tid < A.stride) norm[tid] = 0.f;
}

struct PlainArgs { float* Z; float* T; const int* eoff; int E, nv, t, moves; };                                                     // (eoff, moves: as MASSES')
__global__ void __launch_bounds__(NT) ch_plain_kernel(const PlainArgs A) {
    const int tid = threadIdx.x, lane = tid & 63;
    float* const Z = A.Z + ((long)blockIdx.x * A.nv + A.t) * 64;
    const float z = Z[lane];
    for (int e = (A.eoff ? A.eoff[2 * A.t] : A.t * A.moves) + (tid >> 6), e1 = A.eoff ? A.eoff[2 * A.t + 2] : (A.t + 1) * A.moves; e < e1; e += NT / 64) A.T[((long)blockIdx.x * A.E + e) * 64 + lane] += z;      // (dead moves': whatever)
    __syncthreads();
    if (tid < 64) Z[tid] = 0.f;
}

// -------------------------------------------------------------------------------------------------

struct ChainArgs {
    Shape s;
    const Level* lv; const signed char* nxt; const int* rows; const int* tokens; const u16* spots;                                      // nxt [lists][W][kinds]: where a column leads by the number of a class (-1: nowhere)
    const float* seen; const int* slot;                                  // what the observed tokens weigh [samples][variables][64], and their slots [samples][variables], by SEEN: in place of L, and of the table (none: by these)
    const float* W; const float* U; const float* D; const float* L; const float* Z; const float* T; const float* F; const int* ask;     // F: below, with nothing observed
    float* below; float* out; float* total; float* said; int* head;      // total: log2, for the scores; said: the natural log of the same (none: not wanted)
    const unsigned* begins;                                              // SUFFIX, with nothing observed: the columns of the first boundary that strings begin at, bits [samples of F][2]
    float* over;                                                         // SUFFIX: over[l][q][z], beside below[l]: the sum over column q's moves at level l under its child z, log2 (none: nobody draws)
    int NL, E, B, QS, sW, sT, sF, own, words;                            // sW, sT, sF, own: 1 where a sample has its own; QS: columns of a table in shared memory
    int cols, outs;                                                      // columns of a boundary: of F, of below; that `out` has room for
    const int* columns; const unsigned* steps;                           // a wide automaton's: a boundary's columns' first moves [variables][cols + 1]; the moves, next column << 16 | set
    const int2* marks; const int* firsts; int marked;                    // the columns a sample's slots lead to: {32 columns' bits, how many come before} [own][marked]; their levels' first rows in F [samples][levels + 1]. Or none: F has a row for every column, `marked` a sample
    const float* kept; float* keep; int start;                           // PREFIX: the outsides [samples][64] at the level `start`, which the walk along the first tokens goes on from (-1: from the root; whose: `PARENT`); where it leaves those at its end (none: nowhere)
    int from;                                                            // PREFIX: the first variable whose token the walk reads
    int whole, hi, lo, blank, parts, kinds;                              // SUFFIX: whole: with nothing observed (`blank`: the record that says so), F from level `hi` to `lo`; else as the sample asks. parts: room for a product's sums in parts
    // the column that a token of a list's class number k (-1: of none) leads to from column q before it (-1: none that a string of the slots goes on from)
    __device__ __forceinline__ int next(long list, int q, int k) const { return k < 0 ? -1 : __ldg(nxt + (list * s.W + q) * kinds + k); }
    __device__ __forceinline__ long weights(long b, int l) const { return ((long)l * (sW ? B : 1) + (sW ? b : 0)) * 4096; }               // in W, U and D
    __device__ __forceinline__ long table(long b, int t) const { return (sT ? b * s.nv : 0) + t; }
    __device__ __forceinline__ long list(long b, int t) const { return (own ? b * s.nv : 0) + t; }
    __device__ __forceinline__ const float2* move(long b, int e) const { return reinterpret_cast<const float2*>(T + ((sT ? b * E : 0) + e) * 64); }
    // what stands below level l's children of sample b: under a query's evidence from its last observed level up, else with nothing observed
    __device__ __forceinline__ const float2* under(long b, int l, int seen) const {
        if (l + 1 >= NL) return nullptr;
        return reinterpret_cast<const float2*>(l + 1 <= seen ? below + (b * NL + l + 1) * cols * 64 : F + ((sF ? b * NL : 0) + l + 1) * cols * 64);
    }
    __device__ __forceinline__ const int* first(long b, int l) const { return firsts + (sF ? b * (NL + 1) : 0) + l; }
    __device__ __forceinline__ const int2* mark(long b, int word) const { return marks + (own ? b * marked : 0) + word; }
};
// The rows of a level's F by column, under a wide automaton (`place`: `Level::word`, or where F has all of them `Level::row`)
enum { MARKED = 0, EVERY = 1, EITHER = 2 };
template <int MODE = EITHER> struct Rows {
    const float2* F; const int2* marks; const bool every;
    __device__ __forceinline__ Rows(const ChainArgs& A, long b, int l, int place) : F(reinterpret_cast<const float2*>(A.F) + (MODE == EVERY || (MODE == EITHER && !A.marks) ? (A.sF ? b * A.marked : 0) + place : (long)__ldg(A.first(b, l))) * 32),
        marks(MODE == EVERY ? nullptr : A.mark(b, place)), every(MODE == EVERY || (MODE == EITHER && !A.marks)) {}
    // four columns' (-1: none), the lane's two latents: -inf where no slot leads to one
    __device__ __forceinline__ void read(const int (&n)[4], int lane, float2 (&y)[4]) const {
        if (every) {
#pragma unroll
            for (int j = 0; j < 4; j++) y[j] = n[j] >= 0 ? __ldg(F + (long)n[j] * 32 + lane) : two(NEG, NEG);
            return;
        }
        int2 m[4];
#pragma unroll
        for (int j = 0; j < 4; j++) m[j] = n[j] >= 0 ? __ldg(marks + (n[j] >> 5)) : make_int2(0, 0);
#pragma unroll
        for (int j = 0; j < 4; j++) y[j] = (unsigned)m[j].x >> (n[j] & 31) & 1u ? __ldg(F + (long)(m[j].y + __popc(m[j].x & ((1u << (n[j] & 31)) - 1u))) * 32 + lane) : two(NEG, NEG);
    }
};
// What a query asks of a sample (`ask` [batch][words]): the last level with something observed (-1: none), the last one the prefix
// goes to (-1: nothing asked), the first whose `below` it needs under the evidence, the number of levels from the root on whose tokens
// are observed in a row (or that read none); then, by variable, the tokens (-1: missing) and the numbers of their classes among the slots' (-1: none of them; a wide automaton's: the classes); the columns along the tokens
// in a row (-1: no string; -2: past them); the levels asked for. PARENT: the sample of the question before whose first tokens these go on from (`ChainArgs::kept`). TOKENS, the first of what SEEN weighs for its walk in the same launch: of its tokens, which are of one variable after another
enum { SEEN, LAST, FROM, WALK, PARENT, TOKENS, RECORD };

constexpr int PARTS = 64;
// Of SUFFIX and PREFIX: a level's weights' exponentials [64][PAD]; two tables of columns [QS][64], logs; one of exponentials [64][QS], every
// column's largest [QS]; a product's sums in parts [PARTS][64]; then what they are told, in one load: the levels, the sample's record and every
// variable's live moves; the slots of its tokens [variables]; and lists of columns: a level's, how many [levels] and which [levels][W], or four [QS]
struct Shared { float* P; float* X; float* Y; float* E; float* M; float* G; Level* L; int* R; int* V; int* K; int* N; unsigned char* Q; int* A[4]; };
// (the exponentials, the sums in parts and the largest; before, in their place, what the first tokens weigh [variables][64]: PREFIX)
__host__ __device__ __forceinline__ int sums_words(const Shape& s, int QS, bool parts) { const int a = 64 * QS + QS + (parts ? PARTS * 64 : 0), b = 64 * s.nv; return a > b ? a : b; }
__host__ __device__ __forceinline__ int message_words(const Shape& s, int QS, int NL, int words, bool parts, bool wide = false) {
    const int lists = wide ? 0 : NL + (NL * s.W + 3) / 4, four = 4 * QS;
    return 64 * PAD + 2 * 64 * QS + sums_words(s, QS, parts) + LEVEL * NL + words + (wide ? 0 : s.nv * s.row()) + s.nv + (lists > four ? lists : four);
}
template <bool WIDE = false> __device__ __forceinline__ Shared shared(float* raw, const ChainArgs& A) {
    Shared s;
    s.P = raw; s.X = s.P + 64 * PAD; s.Y = s.X + 64 * A.QS; s.E = s.Y + 64 * A.QS; s.G = s.E + 64 * A.QS; s.M = s.G + (A.parts ? PARTS * 64 : 0);
    s.L = reinterpret_cast<Level*>(s.E + sums_words(A.s, A.QS, A.parts)); s.R = reinterpret_cast<int*>(s.L + A.NL); s.V = s.R + A.words; s.K = s.V + (WIDE ? 0 : A.s.nv * A.s.row()); s.N = s.K + A.s.nv;
    s.Q = reinterpret_cast<unsigned char*>(s.N + A.NL); for (int i = 0; i < 4; i++) s.A[i] = s.N + i * A.QS;
    return s;
}
template <bool WIDE = false> __device__ __forceinline__ void listen(const ChainArgs& A, long b, long record, int tid, const Shared& s) {
    const int a = LEVEL * A.NL, c = a + A.words, n = c + (WIDE ? 0 : A.s.nv * A.s.row());
    const int* const lv = reinterpret_cast<const int*>(A.lv); const int* const ask = A.ask + record * A.words - a; const int* const rows = A.rows + A.list(b, 0) * A.s.row() - c;
    int* const to = reinterpret_cast<int*>(s.L);
    fetch<NM>(n, tid, [&](int k) { return k < a ? lv + k : k < c ? ask + k : rows + k; }, [&](int k, int v) { to[k] = v; });
}
// .. where the sample's record is among the launch's arguments (`told`): the others are on their way, until `all_sent`
template <class Told> __device__ __forceinline__ void listen_ahead(const ChainArgs& A, long b, const Told& told, int tid, const Shared& s) {
    const int a = LEVEL * A.NL, c = a + A.words, n = c + A.s.nv * A.s.row();
    const int* const lv = reinterpret_cast<const int*>(A.lv); const int* const rows = A.rows + A.list(b, 0) * A.s.row() - c; int* const to = reinterpret_cast<int*>(s.L);
#pragma unroll 1
    for (int k = tid; k < n; k += NM) { if (k < a) send4(to + k, lv + k); else if (k < c) to[k] = told(k - a); else send4(to + k, rows + k); }
}
// the slot that a sample's token of variable t is at (-1: at none, or there is no token)
__device__ __forceinline__ int find_slot(const ChainArgs& A, long b, int t, int token) {
    if (token < 0) return -1;
    const long at = A.list(b, t) * (HASH + WINDOW); return A.slot ? __ldg(A.slot + b * A.s.nv + t) : A.tokens ? slot_of(A.tokens + at, A.spots + at, token) : -1;
}
// a variable's live moves, in shared memory: the first of a column's, a move's next column; every column's next ones
struct Moves {
    const u16* first; const u16* move; const unsigned* next; int words;
    __device__ __forceinline__ Moves(const Shared& s, const Shape& p, int t) : first(reinterpret_cast<const u16*>(s.V + t * p.row())), move(first + p.W + 1), next(reinterpret_cast<const unsigned*>(s.V + t * p.row() + p.packed())), words((p.W + 31) / 32) {}
};
// log2 of what variable t's token (at slot k, -1: none) weighs under every latent, for the lane's two
struct Token { float2 y, z; __device__ __forceinline__ float2 log() const { return two(y.x - z.x, y.y - z.y); } };
__device__ __forceinline__ Token token(const ChainArgs& A, long b, int t, int k, int lane) {
    const long at = A.table(b, t);
    return {k < 0 ? two(NEG, NEG) : __ldg(reinterpret_cast<const float2*>(A.seen ? A.seen + (b * A.s.nv + t) * 64 : A.L + (at * A.s.K + k) * 64) + lane), __ldg(reinterpret_cast<const float2*>(A.Z + at * 64) + lane)};
}
// a thread's eight of a 64 x 64 table: four of row tid / 16 and four of the one 32 on (whole lines: what L2 is quickest with)
struct Eight { float4 a, b; };
// .. of U: eight children's, from 8 (tid / 32 % 8) on, to the node 32 (tid / 256) + tid % 32; and these in their places of P [child][PAD]
__device__ __forceinline__ Eight eight_up(const float* U, int tid) { const float4* const p = reinterpret_cast<const float4*>(U) + 64 * (tid >> 5) + (tid & 31); return {__ldg(p), __ldg(p + 32)}; }
__device__ __forceinline__ void put_up(float* P, const Eight& e, int tid) {
    float* const p = P + 8 * (tid >> 5 & 7) * PAD + 32 * (tid >> 8) + (tid & 31);
    p[0] = e.a.x; p[PAD] = e.a.y; p[2 * PAD] = e.a.z; p[3 * PAD] = e.a.w; p[4 * PAD] = e.b.x; p[5 * PAD] = e.b.y; p[6 * PAD] = e.b.z; p[7 * PAD] = e.b.w;
}
__device__ __forceinline__ Eight eight(const float* table, int tid) { const float4* const p = reinterpret_cast<const float4*>(table) + tid; return {__ldg(p), __ldg(p + NM)}; }

// Y[place[c]] = X[c] times a level's weights, for the columns c < nc: UP over the children (sum_j W[j, i] X[c][j])_i, else over the nodes
// (sum_i W[j, i] X[c][i])_j, of the others that have one (`fed`: a bit each); from the exponentials P [the index summed][the other] and E [the
// index summed][columns], and the columns' largest M. `out` too, if any; no `place`: c itself. Four columns are a tile; warps share out the index
// summed where there are more than tiles, if there is room for their sums (G)
template <bool UP>
__device__ __forceinline__ void product(const ChainArgs& A, const float* W, const Shared& s, const float* sX, float* sY, float* out, const unsigned char* place, int nc, const unsigned* fed, int tid) {
    const int lane = tid & 31, QS = A.QS, tiles = (nc + 3) >> 2;
    // the sums x of column c's nodes o .. o + 3, as logs
    auto finish = [&](int c, int o, float4 x) {
        const float m = s.M[c], z = m - 2.f * UP2;
        const bool empty = m <= LOW && !(x.x + x.y + x.z + x.w != 0.f);        // (a NaN is something)
        const unsigned some = empty ? 0u : fed[o >> 5] >> (o & 31);
        const int q = place ? place[c] : c;
        float4 y = make_float4(lg(x.x) + z, lg(x.y) + z, lg(x.z) + z, lg(x.w) + z);
        y.x = some & 1u ? y.x : NEG; y.y = some & 2u ? y.y : NEG; y.z = some & 4u ? y.z : NEG; y.w = some & 8u ? y.w : NEG;
        const unsigned low = some & ((x.x < SURE) | (x.y < SURE) << 1 | (x.z < SURE) << 2 | (x.w < SURE) << 3);
        if (__builtin_expect(low != 0u, 0)) {                            // (too small to be sure of, or no term at all)
            float r[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                Acc a; a.clear();
                for (int k = 0; k < 64; k += 8) {
                    float u[8];
#pragma unroll
                    for (int j = 0; j < 8; j++) u[j] = __ldg(W + (UP ? (k + j) * 64 + o + i : (o + i) * 64 + k + j)) + sX[c * 64 + k + j];
#pragma unroll
                    for (int j = 0; j < 8; j++) a.add(u[j]);
                }
                r[i] = a.log();
            }
            y = make_float4(some & 1u ? r[0] : NEG, some & 2u ? r[1] : NEG, some & 4u ? r[2] : NEG, some & 8u ? r[3] : NEG);
        }
        *reinterpret_cast<float4*>(sY + q * 64 + o) = y;
        if (out) *reinterpret_cast<float4*>(out + (long)q * 64 + o) = y;
    };
    int lp = 0;
    while (A.parts && lp < 2 && tiles << (lp + 1) <= WARPS) lp++;
    const int o = 4 * (lane & 15), each = 32 >> lp;
    for (int i = tid >> 5; i < tiles << lp; i += WARPS) {
        const int c4 = 4 * (i >> lp), part = i & ((1 << lp) - 1), h = 32 * (lane >> 4) + each * part;
        float v[4][4];
#pragma unroll
        for (int c = 0; c < 4; c++)
#pragma unroll
            for (int j = 0; j < 4; j++) v[c][j] = 0.f;
        for (int k4 = 0; k4 < each; k4 += 4)
#pragma unroll
            for (int k = k4; k < k4 + 4; k++) {
                const float4 p = *reinterpret_cast<const float4*>(s.P + (h + k) * PAD + o), e = *reinterpret_cast<const float4*>(s.E + (h + k) * QS + c4);
                const float ec[4] = {e.x, e.y, e.z, e.w};
#pragma unroll
                for (int c = 0; c < 4; c++) { v[c][0] = fmaf(p.x, ec[c], v[c][0]); v[c][1] = fmaf(p.y, ec[c], v[c][1]); v[c][2] = fmaf(p.z, ec[c], v[c][2]); v[c][3] = fmaf(p.w, ec[c], v[c][3]); }
            }
        float u[4][4];
#pragma unroll
        for (int c = 0; c < 4; c++)
#pragma unroll
            for (int j = 0; j < 4; j++) u[c][j] = shx(v[c][j], 16);
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const float4 x = make_float4(v[c][0] + u[c][0], v[c][1] + u[c][1], v[c][2] + u[c][2], v[c][3] + u[c][3]);
            if (lane < 16 && c4 + c < nc) { if (lp) *reinterpret_cast<float4*>(s.G + ((c4 + c) << lp) * 64 + part * 64 + o) = x; else finish(c4 + c, o, x); }
        }
    }
    if (!lp) return;
    __syncthreads();
    for (int k = tid; k < 16 * nc; k += NM) {                            // a thread four nodes of a column
        const int c = k >> 4, at = 4 * (k & 15);
        const float4* const g = reinterpret_cast<const float4*>(s.G + (c << lp) * 64 + at);
        float4 x = add4(g[0], g[16]);
        if (lp == 2) x = add4(x, add4(g[32], g[48]));
        finish(c, at, x);
    }
}

// below[l] [columns][64] of the levels hi down to lo: what stands under a level's nodes, its columns by the boundary's, those that some
// string of the slots reaches under the evidence before it (the others: not written)
__global__ void __launch_bounds__(NM) ch_suffix_kernel(const ChainArgs A) {
    extern __shared__ __align__(16) float raw[];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, QS = A.QS, W = A.s.W, NL = A.NL;
    const long b = blockIdx.x, stored = (long)W * 64;
    const Shared s = shared(raw, A);
    Eight e = A.whole ? eight_up(A.U + A.weights(b, A.hi), tid) : Eight{};
    listen(A, b, A.whole ? A.blank : b, tid, s);
    __syncthreads();
    const int hi = A.whole ? A.hi : s.R[SEEN], lo = A.whole ? A.lo : s.R[FROM];
    if (hi < lo) return;
    const int* const seen = s.R + RECORD; const int* const kind = seen + A.s.nv; const int* const path = kind + A.s.nv;
    if (!A.whole) { e = eight_up(A.U + A.weights(b, hi), tid); for (int t = tid; t < A.s.nv; t += NM) s.K[t] = find_slot(A, b, t, s.R[RECORD + t]); }
    // the columns some string reaches, a level's in order. Along the tokens observed in a row: one
    const bool several = A.whole;                                        // (from wherever its samples' strings begin)
    const int from = several ? 0 : min(hi, s.R[WALK]), column = several ? 0 : path[s.L[from].at];
    if (column < 0) return;
    if (tid < from) { s.Q[tid * W] = (unsigned char)path[s.L[tid].at]; s.N[tid] = 1; }
    float2* const X = reinterpret_cast<float2*>(s.X); float2* const Y = reinterpret_cast<float2*>(s.Y);
    {                                                                    // under the last level
        const int n = s.L[hi].n1 * 32;
        const float2* const f = hi + 1 < NL ? reinterpret_cast<const float2*>(A.F + ((A.sF ? b * NL : 0) + hi + 1) * stored) : nullptr;
        for (int k = tid; k < n; k += 4 * NM) {
            float2 v[4];
#pragma unroll
            for (int u = 0; u < 4; u++) v[u] = f && k + u * NM < n ? __ldg(f + k + u * NM) : two(0.f, 0.f);
#pragma unroll
            for (int u = 0; u < 4; u++) if (k + u * NM < n) Y[k + u * NM] = v[u];
        }
    }
    if (w == 0) {                                                        // (one warp, a lane a column: a level's columns' next ones together)
        unsigned here0 = column < 32 ? 1u << column : 0u, here1 = column < 32 ? 0u : 1u << (column - 32);
        if (several) { const unsigned* const at = A.begins + (A.sF ? 2 * b : 0); here0 = __ldg(at); here1 = __ldg(at + 1); }
        const unsigned under = (1u << lane) - 1u;
        for (int l = from; ; l++) {
            unsigned char* const Q = s.Q + l * W;
            const int n0 = __popc(here0);
            if (here0 >> lane & 1u) Q[__popc(here0 & under)] = (unsigned char)lane;
            if (here1 >> lane & 1u) Q[n0 + __popc(here1 & under)] = (unsigned char)(32 + lane);
            if (lane == 0) s.N[l] = n0 + __popc(here1);
            if (l == hi) break;
            const int t = s.L[l].var;
            if (t < 0) continue;
            const bool on0 = here0 >> lane & 1u, on1 = here1 >> lane & 1u;
            if (seen[t] >= 0) {
                const long list = A.list(b, t); const int a = on0 ? A.next(list, lane, kind[t]) : -1, c = on1 ? A.next(list, 32 + lane, kind[t]) : -1;
                here0 = __reduce_or_sync(FULL, (a >= 0 && a < 32 ? 1u << a : 0u) | (c >= 0 && c < 32 ? 1u << c : 0u));
                here1 = __reduce_or_sync(FULL, (a >= 32 ? 1u << (a - 32) : 0u) | (c >= 32 ? 1u << (c - 32) : 0u));
            } else {
                const unsigned* const next = Moves(s, A.s, t).next;
                if (W <= 32) here0 = __reduce_or_sync(FULL, on0 ? next[lane] : 0u);
                else {
                    const unsigned x0 = (on0 ? next[2 * lane] : 0u) | (on1 ? next[64 + 2 * lane] : 0u), x1 = (on0 ? next[2 * lane + 1] : 0u) | (on1 ? next[64 + 2 * lane + 1] : 0u);
                    here0 = __reduce_or_sync(FULL, x0); here1 = __reduce_or_sync(FULL, x1);
                }
            }
        }
    }
    __syncthreads();
    // the first moves of this warp's first column at a level, asked for while it is at the one before
    struct Ahead { float2 g[4]; };
    auto ahead = [&](int l) {
        Ahead r;
        const int t = l < lo || w >= s.N[max(l, 0)] ? -1 : s.L[l].var;
        const u16* const first = Moves(s, A.s, max(t, 0)).first;
        const int q = t < 0 ? 0 : s.Q[l * W + w], k = first[q], n = t < 0 || seen[t] >= 0 ? 0 : first[q + 1] - k;
        const float2* const T = A.move(b, s.L[max(l, 0)].move + k) + lane;
#pragma unroll
        for (int u = 0; u < 4; u++) r.g[u] = u < n ? __ldg(T + u * 32) : two(NEG, NEG);
        return r;
    };
    Ahead g = ahead(hi);
    for (int l = hi; l >= lo; l--) {
        const Level v = s.L[l];
        const int t = v.var, x = t >= 0 ? seen[t] : -1, n = s.N[l];
        const unsigned char* const Q = s.Q + l * W;
        const Moves m(s, A.s, max(t, 0));
        {
            put_up(s.P, e, tid);
        }
        if (l > lo) e = eight_up(A.U + A.weights(b, l - 1), tid);
        __syncthreads();
        const float2 here = x >= 0 ? token(A, b, t, s.K[t], lane).log() : two(0.f, 0.f);
        const float2* const T = A.move(b, v.move) + lane;
        for (int i = w; i < ((n + 3) & ~3); i += WARPS) {                // the columns before the level's input
            Acc2 a; a.clear();
            if (i < n) {
                const int q = Q[i];
                if (t >= 0 && x < 0) {
                    const int k0 = m.first[q], k1 = m.first[q + 1];
                    for (int k = k0; k < k1; k += 4) {
                        float2 y[4];
                        if (i == w && k == k0) {
#pragma unroll
                            for (int u = 0; u < 4; u++) y[u] = g.g[u];
                        } else {
#pragma unroll
                            for (int u = 0; u < 4; u++) y[u] = k + u < k1 ? __ldg(T + (long)(k + u) * 32) : two(NEG, NEG);
                        }
#pragma unroll
                        for (int u = 0; u < 4; u++) { const float2 f = k + u < k1 ? Y[(m.move[k + u] & 255) * 32 + lane] : two(NEG, NEG); y[u] = two(y[u].x + f.x, y[u].y + f.y); }
                        a.add(y);
                    }
                } else {
                    const int c = t < 0 ? q : s.K[t] < 0 ? -1 : A.next(A.list(b, t), q, kind[t]);                                                    // (a token without a slot leads to no column)
                    const float2 f = c >= 0 ? Y[c * 32 + lane] : two(NEG, NEG);
                    a.x.add(f.x + here.x); a.y.add(f.y + here.y);
                }
            }
            // relative to the column's largest
            const float top = wmax(fmaxf(a.x.m, a.y.m)), z = top - UP2;
            if (lane == 0) s.M[i] = top;
            s.E[2 * lane * QS + i] = a.x.a * ex2(a.x.m - z); s.E[(2 * lane + 1) * QS + i] = a.y.a * ex2(a.y.m - z);
            const float2 x2 = a.log(); X[i * 32 + lane] = x2;
            if (A.over && i < n) reinterpret_cast<float2*>(A.over + (b * NL + l) * stored)[Q[i] * 32 + lane] = x2;
        }
        g = ahead(l - 1);
        __syncthreads();
        const unsigned nodes[2] = {v.up < 32 ? (1u << v.up) - 1u : FULL, v.up < 33 ? 0u : v.up < 64 ? (1u << (v.up - 32)) - 1u : FULL};
        product<true>(A, A.W + A.weights(b, l), s, s.X, s.Y, A.below + (b * NL + l) * stored, Q, n, nodes, tid);
        __syncthreads();
    }
}

// Under a wide automaton, the columns that a sample's slots lead to: their marks at every boundary (`ChainArgs::marks`), from the first ones on (seeds: a word among all of them and a bit; -1: none), a list of
// them, and how many they are, for the host [sets][boundaries]. sets: of slots, every sample's own or one of all; bounds: a boundary's {first word, columns}; from: the first one with a seed. Of a boundary at a
// time: moves {how many moves its columns before have, where its own begin less that} [sets][columns], begins [sets][room]: the column that has every 32nd one, totals [sets]: how many there are
struct ReachArgs {
    Shape s; int2* marks; u16* lists; int* counts; const int* rows; const int* columns; const unsigned* steps; const int2* bounds; const int2* seeds;
    int2* moves; int* begins; int* totals; int marked, cols, sets, from, starts, room;
};
constexpr int PLACES = 2048;             // the most words of a boundary
__host__ __device__ __forceinline__ int reach_words(int sets) { const int a = 2 * PLACES + PLACES / 2 + 2 * (PLACES / 32 + 2) + 66; return a > sets + 1 ? a : sets + 1; }
// what other CTAs of the launch have written
template <class T> __device__ __forceinline__ T fresh(const T* p) { return *reinterpret_cast<const volatile T*>(p); }
__device__ __forceinline__ int2 fresh(const int2* p) { const long long v = *reinterpret_cast<const volatile long long*>(p); return make_int2((int)v, (int)(v >> 32)); }
// how many the lanes before have, and all of them
__device__ __forceinline__ int before(int own, int lane, int& all) {
    int end = own;
#pragma unroll
    for (int o = 1; o < 32; o *= 2) { const int y = __shfl_up_sync(FULL, end, o); end += lane >= o ? y : 0; }
    all = __shfl_sync(FULL, end, 31);
    return end - own;
}
__global__ void __launch_bounds__(NM) ch_reach_kernel(const ReachArgs A) {
    extern __shared__ __align__(16) float raw[];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, G = gridDim.x, me = blockIdx.x, nv = A.s.nv;
    // a boundary's words, how many columns come before each in its 32, and before those; the words with some, how many of these come before each 32; the moves of 64 of them
    unsigned* const sW = reinterpret_cast<unsigned*>(raw); int* const sB = reinterpret_cast<int*>(raw) + PLACES; int* const sG = sB + PLACES; int* const sH = sG + PLACES / 32 + 2; int* const sT = sH + PLACES / 32 + 2; u16* const sL = reinterpret_cast<u16*>(sT + 66);
    int* const sS = reinterpret_cast<int*>(raw);                         // then: the sets' first pieces
    auto grid = cooperative_groups::this_grid();
    for (long k = (long)me * NM + tid; k < (long)A.sets * A.marked; k += (long)G * NM) A.marks[k] = make_int2(0, 0);
    grid.sync();
    for (int k = me * NM + tid; k < A.starts; k += G * NM) { const int2 x = __ldg(A.seeds + k); if (x.x >= 0) atomicOr(&A.marks[x.x].x, 1 << x.y); }
    grid.sync();
    for (int t = 0; t <= nv; t++) {
        const int2 here = __ldg(A.bounds + t);
        const int words = (here.y + 31) / 32;
        const bool on = t >= A.from && t + 1 < nv;                       // (something there, and a boundary of many columns after it)
        for (int set = me; set < A.sets; set += G) {
            int2* const marks = A.marks + (long)set * A.marked + here.x; u16* const list = A.lists + ((long)set * A.marked + here.x) * 32;
            for (int g = w; 32 * g < words; g += WARPS) {                // (a lane a word)
                const int k = 32 * g + lane;
                const unsigned v = k >= words ? 0u : t == nv ? 1u : (unsigned)fresh(&marks[k].x);          // (what is accepted: one column)
                int all, some;
                const int b = before(__popc(v), lane, all);
                before(v != 0u, lane, some);
                if (k < words) { sW[k] = v; sB[k] = b; }
                if (lane == 31) { sG[g + 1] = all; sH[g + 1] = some; }
            }
            __syncthreads();
            if (tid == 0) { sG[0] = sH[0] = 0; for (int g = 1; 32 * (g - 1) < words; g++) { sG[g] += sG[g - 1]; sH[g] += sH[g - 1]; } }
            __syncthreads();
            const int columns = sG[(words + 31) / 32], full = sH[(words + 31) / 32];
            if (tid == 0) A.counts[set * (nv + 1) + t] = columns;
            for (int k = tid; k < words; k += NM) if (sW[k]) marks[k] = make_int2((int)sW[k], sG[k >> 5] + sB[k]);
            for (int g = w; on && 32 * g < words; g += WARPS) { const int k = 32 * g + lane; const unsigned v = __ballot_sync(FULL, k < words && sW[k]); if (v >> lane & 1u) sL[sH[g] + __popc(v & ((1u << lane) - 1u))] = (u16)k; }
            for (int k = w; k < words; k += WARPS) if (sW[k] >> lane & 1u) list[sG[k >> 5] + sB[k] + __popc(sW[k] & ((1u << lane) - 1u))] = (u16)(32 * k + lane);
            __syncthreads();
            if (!on) continue;
            int done = 0;
            const int* const first = A.columns + (long)t * (A.cols + 1) + lane;
            for (int r = 0; r < full; r += 64) {                         // the moves before every column's: 64 words, a warp four, a lane a column
                int from[4], own[4], b[4], k[4];
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    const int i = r + w + WARPS * u;
                    k[u] = i < full ? sL[i] : -1;
                    const bool mine = k[u] >= 0 && sW[k[u]] >> lane & 1u;
                    from[u] = mine ? __ldg(first + 32 * k[u]) : 0; own[u] = mine ? __ldg(first + 32 * k[u] + 1) : 0;
                }
#pragma unroll
                for (int u = 0; u < 4; u++) { int all; own[u] -= from[u]; b[u] = before(own[u], lane, all); if (lane == 0) sT[w + WARPS * u] = all; }
                __syncthreads();
                if (w == 0) {
                    int x, y;
                    const int b0 = before(sT[lane], lane, x), b1 = before(sT[32 + lane], lane, y);
                    __syncwarp();
                    sT[lane] = done + b0; sT[32 + lane] = done + x + b1;
                    if (lane == 0) sT[64] = done + x + y;
                }
                __syncthreads();
#pragma unroll
                for (int u = 0; u < 4; u++) if (k[u] >= 0 && sW[k[u]] >> lane & 1u) {
                    const int a = sT[w + WARPS * u] + b[u], q = sG[k[u] >> 5] + sB[k[u]] + __popc(sW[k[u]] & ((1u << lane) - 1u));
                    A.moves[(long)set * A.cols + q] = make_int2(a, from[u] - a);
                    for (int c = (a + 31) >> 5; 32 * c < a + own[u]; c++) A.begins[(long)set * A.room + c] = q;
                }
                done = sT[64];
                __syncthreads();
            }
            if (tid == 0) A.totals[set] = done;
            if (tid < 32 && columns + tid < A.cols) A.moves[(long)set * A.cols + columns + tid] = make_int2(0x7fffffff, 0);        // (none begins after the last one's)
        }
        if (!on) continue;
        grid.sync();
        // every 32 moves of the sets, one set's after another's: whose each is by where their columns' begin (each has one at least)
        if (tid == 0) { sS[0] = 0; for (int k = 0; k < A.sets; k++) sS[k + 1] = sS[k] + ((fresh(A.totals + k) + 31) >> 5); }
        __syncthreads();
        const int pieces = sS[A.sets], next = __ldg(&A.bounds[t + 1].x);
        for (int p = me * WARPS + w; p < pieces; p += 4 * G * WARPS) {
            int set[4], at[4]; int2 x[4]; unsigned m[4];
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const int c = p + u * G * WARPS;
                set[u] = -1;
                if (c >= pieces) continue;
                int lo = 0;
                for (int hi = A.sets; hi - lo > 1;) { const int mid = (lo + hi) / 2; if (sS[mid] <= c) lo = mid; else hi = mid; }
                set[u] = lo; at[u] = c - sS[lo];
            }
#pragma unroll
            for (int u = 0; u < 4; u++) if (set[u] >= 0) { const int q = fresh(A.begins + (long)set[u] * A.room + at[u]) + lane; x[u] = q < A.cols ? fresh(A.moves + (long)set[u] * A.cols + q) : make_int2(0x7fffffff, 0); }
#pragma unroll
            for (int u = 0; u < 4; u++) {
                m[u] = FULL;
                if (set[u] < 0) continue;
                const int mine = 32 * at[u] + lane;
                int c = 0;
#pragma unroll
                for (int o = 16; o; o /= 2) if (__shfl_sync(FULL, x[u].x, c + o) <= mine) c += o;
                const int k = __shfl_sync(FULL, x[u].y, c) + mine;
                if (mine < fresh(A.totals + set[u])) m[u] = __ldg(A.steps + k); else set[u] = -1;
            }
            int live[4];
#pragma unroll
            for (int u = 0; u < 4; u++) {
                live[u] = 0;
                if (set[u] >= 0) { const u16* const rank = reinterpret_cast<const u16*>(A.rows + ((long)set[u] * nv + t) * A.s.row()) + (m[u] & 0xffffu); live[u] = __ldg(rank + 1) > __ldg(rank); }
            }
#pragma unroll
            for (int u = 0; u < 4; u++) if (live[u]) {
                int* const word = &A.marks[(long)set[u] * A.marked + next + (m[u] >> 21)].x; const int bit = 1 << (m[u] >> 16 & 31);
                if (!(fresh(word) & bit)) atomicOr(word, bit);           // (thousands of columns lead to the same few)
            }
        }
        grid.sync();
    }
}

// F[l] of WARPS of a level's columns, a warp each: over a column's live moves, the mass of the move's set times what is below its next
// column; then up through the level's weights
struct WideArgs { ChainArgs c; float* F; float* over; const u16* lists; int l, t, up, under, place, next, n; };      // the level, its variable and nodes; whether something is below it; its place (`Rows`) and the next one's; its columns, where F has them all
__host__ __device__ __forceinline__ int wide_words(int QS, int sets) { return 64 * PAD + 3 * 64 * QS + QS + PARTS * 64 + (sets + 2) / 2; }
template <bool ALL> __global__ void __launch_bounds__(NM) ch_wide_kernel(const WideArgs V) {                                        // CTA (WARPS columns, b)
    extern __shared__ __align__(16) float raw[];
    const ChainArgs& A = V.c;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, QS = A.QS, l = V.l, t = V.t, c0 = WARPS * blockIdx.x;
    const long b = blockIdx.y;
    const int row0 = ALL ? (int)(A.sF ? b * A.marked : 0) + V.place : __ldg(A.first(b, l)), n = ALL ? V.n : __ldg(A.first(b, l) + 1) - row0;            // the level's rows: from which on, how many
    if (c0 >= n) return;                                                 // (another sample has more)
    Shared s;
    s.P = raw; s.X = s.P + 64 * PAD; s.Y = s.X + 64 * QS; s.E = s.Y + 64 * QS; s.G = s.E + 64 * QS; s.M = s.G + PARTS * 64;
    u16* const rank = reinterpret_cast<u16*>(s.M + QS);                  // a set's number among the live ones (it is one where the next set's is larger)
    // asked for together: the level's weights, the sets' numbers, where the column's moves begin and end
    const Eight e = eight_up(A.U + A.weights(b, l), tid);
    const bool moves = c0 + w < n && t >= 0;
    const int* const mine = A.columns + (long)max(t, 0) * (A.cols + 1) + (!moves ? 0 : !ALL ? (int)__ldg(V.lists + ((A.own ? b * A.marked : 0) + V.place) * 32 + c0 + w) : c0 + w);
    const int k0 = moves ? __ldg(mine) : 0, k1 = moves ? __ldg(mine + 1) : 0;
    if (t >= 0) {
        const int* const from = A.rows + A.list(b, t) * A.s.row();
        fetch<NM>((A.s.W + 2) / 2, tid, [&](int k) { return from + k; }, [&](int k, int v) { reinterpret_cast<int*>(rank)[k] = v; });
    }
    {
        put_up(s.P, e, tid);
    }
    __syncthreads();
    const float2* const T = A.move(b, max(t, 0) * A.s.W) + lane; const Rows<ALL ? EVERY : MARKED> Y(A, b, l + 1, V.next);
    Acc2 a; a.clear();
    if (c0 + w < n && t < 0) { const float2 y = V.under ? __ldg(Y.F + (long)(c0 + w) * 32 + lane) : two(0.f, 0.f); a.x.add(y.x); a.y.add(y.y); }        // (no token between: the same columns)
    for (int k = k0; k < k1; k += 32) {                                  // 32 moves, a lane one; the live among them, four at a time
        const unsigned m = k + lane < k1 ? __ldg(A.steps + k + lane) : 0u;
        const int r = rank[m & 0xffffu];
        const unsigned step = (m & 0xffff0000u) | r;
        for (unsigned on = __ballot_sync(FULL, k + lane < k1 && rank[(m & 0xffffu) + 1] > r); on;) {
            int j[4], next[4]; float2 g[4], y[4] = {two(0.f, 0.f), two(0.f, 0.f), two(0.f, 0.f), two(0.f, 0.f)};
#pragma unroll
            for (int u = 0; u < 4; u++) { j[u] = __ffs(on) - 1; on &= on - 1u; }
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const unsigned v = __shfl_sync(FULL, step, j[u] & 31);
                g[u] = j[u] >= 0 ? __ldg(T + (long)(v & 0xffffu) * 32) : two(NEG, NEG);
                next[u] = j[u] >= 0 ? (int)(v >> 16) : -1;
            }
            if (V.under) Y.read(next, lane, y);
#pragma unroll
            for (int u = 0; u < 4; u++) g[u] = two(g[u].x + y[u].x, g[u].y + y[u].y);
            a.add(g);
        }
    }
    const float top = wmax(fmaxf(a.x.m, a.y.m)), z = top - UP2;          // relative to the column's largest
    if (lane == 0) s.M[w] = top;
    s.E[2 * lane * QS + w] = a.x.a * ex2(a.x.m - z); s.E[(2 * lane + 1) * QS + w] = a.y.a * ex2(a.y.m - z);
    const float2 x2 = a.log(); reinterpret_cast<float2*>(s.X)[w * 32 + lane] = x2;
    if (V.over && c0 + w < n) reinterpret_cast<float2*>(V.over)[(long)(row0 + c0 + w) * 32 + lane] = x2;
    __syncthreads();
    const unsigned nodes[2] = {V.up < 32 ? (1u << V.up) - 1u : FULL, V.up < 33 ? 0u : V.up < 64 ? (1u << (V.up - 32)) - 1u : FULL};
    product<true>(A, A.W + A.weights(b, l), s, s.X, s.Y, V.F + (long)(row0 + c0) * 64, nullptr, min(WARPS, n - c0), nodes, tid);
}

// out[l] [columns][64], head[l] [1 + columns]: the outsides of level l's children, the columns some string reaches (their number, then
// which), at the levels asked for; total[b]
// (HERE: as some blocks of a launch: told(k): a word of the sample's record; `under`: who makes F; notes: where it leaves the sample's (`leave`), where its first tokens go to its last level. What the tokens of its walk weigh, of slots whose weights nobody keeps: seen: what
// SEEN's blocks leave, words of a turn as the notes are: under every latent, and the slot [tokens][SAID]; or (none) it weighs them itself, those of the variables from `from` to `upto`, OWN_TOKENS at most, by `slots` and own(k), what the k-th of these has of its own)
struct Alone { static constexpr bool HERE = false; };
template <class Told, class Owns> struct Beside { static constexpr bool HERE = true; Told told; Owns own; After under; long long* notes; const long long* seen; const Slots& slots; int upto; bool at_hand; };
constexpr int SAID = 65, OWN_TOKENS = 2;
template <bool WIDE, class Others = Alone> __device__ __forceinline__ void prefix_sample(const ChainArgs& A, const long b, float* const raw, const Others& beside = {}) {                       // (NM threads)
    constexpr bool HERE = Others::HERE;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, QS = A.QS, NL = A.NL;
    // the tokens that it weighs itself, half of the threads each: what says where their weights are comes before anything else
    Token1<256> token1; Sum sum1; float z1 = 0.f; const int half = w >> 3, i1 = tid & 255, t1 = A.from + half; bool itself = false, on1 = false;
    if constexpr (HERE) {
        itself = A.from < beside.upto; on1 = t1 < beside.upto;
        if (itself) { sum1 = beside.own(on1 ? half : 0).with(beside.slots.of); token1.ask(sum1, beside.slots.ids, A.s.K, b, A.list(b, t1), i1, on1, raw + room_words(256) * half); z1 = on1 && i1 < 64 ? __ldg(A.Z + A.table(b, t1) * 64 + i1) : 0.f; }
    }
    const long stored = (long)A.outs * 64;
    const Shared s = shared<WIDE>(raw, A);
    // The walk along the first tokens, observed in a row, has one column, which the query knows. Its values are summed as exponentials relative to the largest (sE, their logs sY), up to the outsides sX of the first level past them. Two
    // TEAMS of eight warps have the levels in turns, as UP's: the weights of one's next level, 16 KB, are on their way while the other sums by its own (a warp that waits for some of its loads waits for all). A level is two steps, a
    // barrier after each: its team, a thread the sums over four nodes for four children; then a warp of the other: the sums of these, and what the level's token weighs. The tokens' weights sT are asked for at once, ahead
    const int start = A.start, nv = A.s.nv, team = w >> 3, g = w & 7;    // (start: no later than where the sample's own walk ends)
    struct Mine { float4 a, b, c, d; } mine{};                           // of the team's next level: the nodes from 8 g + 4 (lane / 16) on, their children from 4 (lane % 16) on
    const float4* const first_weights = reinterpret_cast<const float4*>(A.D + A.weights(b, 0)) + 16 * (8 * g + 4 * (lane >> 4)) + (lane & 15); const long a_level = A.weights(0, 1) / 4;
    auto weights = [&](int l) { const float4* const p = first_weights + l * a_level; mine.a = __ldg(p); mine.b = __ldg(p + 16); mine.c = __ldg(p + 32); mine.d = __ldg(p + 48); };
    const auto record = [&](int k) { if constexpr (HERE) return beside.told(k); else return s.R[k]; }; float2* const sT = reinterpret_cast<float2*>(s.E);                                      // (a lane's latents are 2 lane and 2 lane + 1)
    if constexpr (HERE) listen_ahead(A, b, record, tid, s);              // (short lists before long ones: whatever is asked for next comes behind)
    int parent = 0, asked = 0, ends = NL - 1;
    if constexpr (HERE) { parent = record(PARENT); asked = record(LAST); if (beside.at_hand) ends = min(asked, record(WALK)); }                     // (at hand: no memory: then it knows how far it goes)
    if (start + 1 + team <= ends) weights(start + 1 + team);
    if constexpr (!HERE) { listen<WIDE>(A, b, b, tid, s); __syncthreads(); parent = record(PARENT); asked = record(LAST); }
    const float2 before = start >= 0 && w == WARPS - 1 && asked >= 0 ? __ldg(reinterpret_cast<const float2*>(A.kept) + (long)parent * 32 + lane) : two(0.f, 0.f);
    if constexpr (HERE) {
        if (itself) {
            const Slots& of = beside.slots; const int x = on1 ? record(RECORD + t1) : -1; const Weighed1 y = token1.weigh(sum1, of.logs, of.P ? of.P + A.table(b, t1) * of.cols * 64 : nullptr, b, x, i1, on1, raw + room_words(256) * half, [] { __syncthreads(); });
            if (on1 && i1 < 64) { reinterpret_cast<float*>(sT)[t1 * 64 + i1] = x >= 0 ? y.y - z1 : 0.f; if (!i1) s.K[t1] = y.slot; }
        }
    }
    if (!itself) {
#pragma unroll 1
        for (int t = A.from + w; t < nv; t += WARPS) {                   // (a warp a token; those that the walk has behind it: none needs them)
            const int x = record(RECORD + t); int k; float2 y; bool left = false; if constexpr (HERE) left = x >= 0 && beside.seen;
            if (left) {
                if constexpr (HERE) {
                    const long long* const from = beside.seen + (long)(record(TOKENS) + t - A.from) * SAID; Word p = look(from + 2 * lane), q = look(from + 2 * lane + 1), slot = look(from + SAID - 1); const float2 z = __ldg(reinterpret_cast<const float2*>(A.Z + A.table(b, t) * 64) + lane);
                    y = two(p.when(beside.under.turn) - z.x, q.when(beside.under.turn) - z.y); k = __float_as_int(slot.when(beside.under.turn));
                }
            } else { k = find_slot(A, b, t, x); y = x >= 0 ? token(A, b, t, k, lane).log() : two(0.f, 0.f); }
            if (!lane) s.K[t] = k;
            sT[t * 32 + lane] = y;
        }
    }
    if constexpr (HERE) all_sent();
    __syncthreads();
    const int seen = s.R[SEEN], last = s.R[LAST];
    if (last < 0) return;
    const int* const observed = s.R + RECORD; const int* const kind = observed + nv; const int* const want = kind + 2 * nv + 1;
    auto done = [&](float x) { A.total[b] = x; if (A.said) A.said[b] = x * LN2; };
    auto nothing = [&](int l) {                                          // no string: nothing is stored from level l on
        if (tid == 0) { for (int m = l; A.head && m <= last; m++) A.head[(b * NL + m) * (A.outs + 1)] = 0; done(NEG); }
        if (A.keep && tid < 64) A.keep[b * 64 + tid] = NEG;
        if constexpr (HERE) { if (w == 0) { leave(beside.notes, lane, two(NEG, NEG), beside.under.turn); leave_total(beside.notes, lane, NEG, beside.under.turn); } }
    };
    float* sX = s.X; float* sY = s.Y; int* sQ = s.A[0]; int* sQ2 = s.A[1]; int* const sA = s.A[2]; int* const sN = s.A[3]; float* const sF = s.M;
    const int level = min(last, s.R[WALK]), column = (kind + nv)[s.L[level].at];
    if (column < 0) { nothing(0); return; }
    // Where the first tokens go to the last level, as all that decoding asks does, p(evidence, constraint) is over the moves of the one column there, or past its token: these's masses, and what is below, are asked for ahead of the walk, a warp four of them: mostly
    // one has them all. (To shared memory, which the walk leaves free: in registers they would be in its way)
    struct Ending { int t, k0, k1; const float* masses; const float* below; };
    const auto ending = [&] {
        const Level v = s.L[level]; const Moves m(s, A.s, max(v.var, 0)); const bool some = v.var >= 0 && observed[v.var] < 0;
        return Ending{v.var, some ? m.first[column] : 0, some ? m.first[column + 1] : 0, reinterpret_cast<const float*>(A.move(b, v.move)), reinterpret_cast<const float*>(A.under(b, level, seen))};
    };
    constexpr int AHEAD_OF = 4; float* const sAhead = s.P + 1024 + 512 * w; static_assert(1024 + 512 * AHEAD_OF <= 64 * PAD);                                                                                     // (of so many warps) [2][4][64]
    bool made = true; if constexpr (HERE) made = !beside.under.word;     // (F is there, for all that the walk waits for)
    {
        float* const sH = s.P; float* const sE = s.P + 64 * 8; float* const sTop = sE + 64; int* const sLow = reinterpret_cast<int*>(sE + 65);      // [8][64], [64], [1], [1]
        // (a warp) the outsides x of level l, past its token, for the next one; the last one's as they are
        auto past = [&](int l, float2 x) {
            if (l == level) { reinterpret_cast<float2*>(sX)[lane] = x; return; }
            const int t = s.L[l].var; const float2 v = t < 0 ? two(0.f, 0.f) : sT[t * 32 + lane], y = two(x.x + v.x, x.y + v.y);
            const float m = wmax(fmaxf(y.x, y.y)), z = (m == NEG ? 0.f : m) - UP2;
            reinterpret_cast<float2*>(sY)[lane] = y; reinterpret_cast<float2*>(sE)[lane] = two(ex2(y.x - z), ex2(y.y - z));
            if (lane == 0) sTop[0] = m;
        };
        if (start >= 0 && w == WARPS - 1) past(start, before);           // (the last warp, which has the fewest of a column's moves)
        if (!WIDE && level == last && w < AHEAD_OF) {
            const Ending x = ending(); const Moves m(s, A.s, max(x.t, 0)); const int k = x.k0 + 4 * w, q = 4 * (lane & 15);
            if (k < x.k1)
#pragma unroll
                for (int j = 0; j < 4; j++)
                    if (k + j < x.k1) { if (lane < 16) send16(sAhead + 64 * j + q, x.masses + 64l * (k + j) + q); else if (x.below && made) send16(sAhead + 64 * (4 + j) + q, x.below + 64l * (m.move[k + j] & 255) + q); }
        }
        if (start < 0 && tid < 64) { sY[tid] = tid ? NEG : 0.f; sE[tid] = tid ? 0.f : 0x1p56f; if (tid == 0) sTop[0] = 0.f; }                            // (the root)
        __syncthreads();
#pragma unroll 1
        for (int l = start + 1; l <= level; l++) {
            const int turn = (l - start - 1) & 1; const float top = sTop[0];
            if (team == turn) {
                const float4 x = reinterpret_cast<const float4*>(sE)[2 * g + (lane >> 4)];
                const auto sum = [&](float p, float q, float r, float s) { const float y = fmaf(x.w, s, fmaf(x.z, r, fmaf(x.y, q, x.x * p))); return y + shx(y, 16); };
                const float4 y = make_float4(sum(mine.a.x, mine.b.x, mine.c.x, mine.d.x), sum(mine.a.y, mine.b.y, mine.c.y, mine.d.y), sum(mine.a.z, mine.b.z, mine.c.z, mine.d.z), sum(mine.a.w, mine.b.w, mine.c.w, mine.d.w));
                if (lane < 16) reinterpret_cast<float4*>(sH)[16 * g + lane] = y;
                if (l + 2 <= level) weights(l + 2);
            }
            __syncthreads();
            if (top == NEG) { nothing(l); return; }                      // (there is no string)
            if (w == 8 * (1 - turn)) {
                float2 h[8];
#pragma unroll
                for (int i = 0; i < 8; i++) h[i] = reinterpret_cast<const float2*>(sH)[32 * i + lane];
#pragma unroll
                for (int d = 4; d; d >>= 1)
#pragma unroll
                    for (int i = 0; i < d; i++) h[i] = two(h[i].x + h[i + d].x, h[i].y + h[i + d].y);
                const unsigned fed = s.L[l].fed[lane >> 4] >> 2 * (lane & 15); const bool on0 = fed & 1u, on1 = fed & 2u;
                const float z = top - 2.f * UP2, lx = lg(h[0].x) + z, ly = lg(h[0].y) + z;
                const bool low = __any_sync(FULL, (on0 && h[0].x < SURE) || (on1 && h[0].y < SURE));
                if (lane == 0) sLow[0] = low;
                if (!low) past(l, two(on0 ? lx : NEG, on1 ? ly : NEG));
            }
            __syncthreads();
            if (__builtin_expect(sLow[0], 0)) {                          // (one too small to be sure of: the level again, in logs)
                const float* const W = A.W + A.weights(b, l);
                float r[4];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    Acc c; c.clear();
                    c.add(sY[lane] + __ldg(W + (4 * w + k) * 64 + lane)); c.add(sY[32 + lane] + __ldg(W + (4 * w + k) * 64 + 32 + lane));
                    r[k] = lanes_log(c);
                }
                if (lane == 0) *reinterpret_cast<float4*>(sH + 4 * w) = make_float4(r[0], r[1], r[2], r[3]);
                __syncthreads();
                if (w == 0) past(l, reinterpret_cast<const float2*>(sH)[lane]);
                __syncthreads();
            }
        }
        if constexpr (HERE) { if (w == 0 && level == last) leave(beside.notes, lane, reinterpret_cast<const float2*>(sX)[lane], beside.under.turn); }
        if (A.keep && tid < 64) A.keep[b * 64 + tid] = sX[tid];
    }
    const int own = s.L[level].var; const float2 mine1 = own >= 0 ? sT[own * 32 + lane] : two(0.f, 0.f);                                     // (what the last level's own token weighs, if it has one)
    if (!WIDE && level == last) {
        const float2 y = reinterpret_cast<const float2*>(sX)[lane]; const Ending v = ending(); const int t = v.t, x = t >= 0 ? observed[t] : -1; const Moves m(s, A.s, max(t, 0));
        if constexpr (HERE) wait(beside.under);
        if (A.out && want[level]) {
            if (w == 0) reinterpret_cast<float2*>(A.out + (b * NL + level) * stored)[lane] = y;
            if (tid == 0) { int* const h = A.head + (b * NL + level) * (A.outs + 1); h[0] = 1; h[1] = column; }
        }
        if (w && v.k0 + 4 * w >= v.k1 && v.k1 - v.k0 <= 4) return;       // (nothing of it is this warp's, and nobody waits for the others)
        Acc2 a; a.clear(); all_sent(); __syncwarp();
        if (!w && (t < 0 || x >= 0)) {
            const int n = t < 0 ? column : s.K[t] < 0 ? -1 : A.next(A.list(b, t), column, kind[t]); const float2 u = n < 0 ? two(NEG, NEG) : v.below ? got<HERE>(reinterpret_cast<const float2*>(v.below) + (long)n * 32 + lane) : two(0.f, 0.f), here = x >= 0 ? mine1 : two(0.f, 0.f);
            a.x.add(y.x + u.x + here.x); a.y.add(y.y + u.y + here.y);
        }
#pragma unroll 1
        for (int k = v.k0 + 4 * w, ahead = w < AHEAD_OF; k < v.k1; k += 4 * WARPS, ahead = 0) {
            float2 g[4], u[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int e = k + j; const bool on = e < v.k1;
                g[j] = !on ? two(NEG, NEG) : ahead ? reinterpret_cast<const float2*>(sAhead)[32 * j + lane] : __ldg(reinterpret_cast<const float2*>(v.masses) + (long)e * 32 + lane);
                u[j] = !on || !v.below ? two(0.f, 0.f) : ahead && made ? reinterpret_cast<const float2*>(sAhead)[32 * (4 + j) + lane] : got<HERE>(reinterpret_cast<const float2*>(v.below) + (long)(m.move[e] & 255) * 32 + lane);
            }
#pragma unroll
            for (int j = 0; j < 4; j++) g[j] = two(y.x + u[j].x + g[j].x, y.y + u[j].y + g[j].y);
            a.add(g);
        }
        a.x.add(a.y);
        float r = lanes_log(a.x);
        if (v.k1 - v.k0 > 4) {                                           // (of several warps: a lane a warp's)
            if (lane == 0) sF[w] = r;
            __syncthreads();
            if (w) return;
            Acc all; all.clear(); all.add(lane < WARPS ? sF[lane] : NEG); r = lanes_log(all);
        }
        if constexpr (HERE) leave_total(beside.notes, lane, r, beside.under.turn);
        if (lane == 0) done(r);
        return;
    }
    if constexpr (WIDE) {                                                // the level is the last: what is asked of it, and p(evidence, constraint) over the column's moves
        const Level v = s.L[level];
        const int t = v.var, x = t >= 0 ? observed[t] : -1;
        const float2 y = reinterpret_cast<const float2*>(sX)[lane], here = x >= 0 ? mine1 : two(0.f, 0.f);
        const float2* const T = A.move(b, v.move) + lane;
        const bool under = level + 1 < NL; const Rows<> f(A, b, level + 1, !under ? 0 : A.marks ? s.L[level + 1].word : s.L[level + 1].row);
        if (A.out && want[level]) {
            if (w == 0) reinterpret_cast<float2*>(A.out + (b * NL + level) * stored)[lane] = y;
            if (tid == 0) { int* const h = A.head + (b * NL + level) * (A.outs + 1); h[0] = 1; h[1] = column; }
        }
        Acc2 a; a.clear();
        if (t < 0 || x >= 0) {
            const int n = w ? -1 : t < 0 ? column : (kind + A.s.nv)[v.at + 1];
            float2 u[4] = {two(0.f, 0.f)};
            if (under) f.read({n, -1, -1, -1}, lane, u);
            a.x.add(n < 0 ? NEG : y.x + u[0].x + here.x); a.y.add(n < 0 ? NEG : y.y + u[0].y + here.y);
        } else {
            const int* const mine = A.columns + (long)t * (A.cols + 1) + column;
            const u16* const rank = reinterpret_cast<const u16*>(A.rows + A.list(b, t) * A.s.row());
            for (int k = __ldg(mine) + w, k1 = __ldg(mine + 1); k < k1; k += 4 * WARPS) {
                unsigned m[4]; int r[4], r1[4]; float2 g[4], u[4] = {two(0.f, 0.f), two(0.f, 0.f), two(0.f, 0.f), two(0.f, 0.f)};
#pragma unroll
                for (int j = 0; j < 4; j++) m[j] = k + j * WARPS < k1 ? __ldg(A.steps + k + j * WARPS) : FULL;
#pragma unroll
                for (int j = 0; j < 4; j++) { const bool on = m[j] != FULL; r[j] = on ? __ldg(rank + (m[j] & 0xffffu)) : 0; r1[j] = on ? __ldg(rank + (m[j] & 0xffffu) + 1) : 0; }
#pragma unroll
                for (int j = 0; j < 4; j++) { g[j] = r1[j] > r[j] ? __ldg(T + (long)r[j] * 32) : two(NEG, NEG); r[j] = r1[j] > r[j] ? (int)(m[j] >> 16) : -1; }
                if (under) f.read({r[0], r[1], r[2], r[3]}, lane, u);
#pragma unroll
                for (int j = 0; j < 4; j++) g[j] = two(y.x + u[j].x + g[j].x, y.y + u[j].y + g[j].y);
                a.add(g);
            }
        }
        a.x.add(a.y);
        const float r = lanes_log(a.x);
        if (lane == 0) sF[w] = r;
        __syncthreads();
        if (w == 0) {
            Acc all; all.clear(); all.add(lane < WARPS ? sF[lane] : NEG);
            const float v1 = lanes_log(all);
            if (lane == 0) done(v1);
        }
        return;
    }
    int nc = 1;
    if (tid == 0) sQ[0] = column;
    Eight e{};
    if (level < last) e = eight(A.D + A.weights(b, level + 1), tid);
    __syncthreads();
    for (int l = level; l <= last; l++) {
        const Level v = s.L[l];
        if (l > level) {                                                 // X = Y times the level's weights
            float4* const p = reinterpret_cast<float4*>(s.P + (tid >> 4) * PAD + 4 * (tid & 15));
            p[0] = e.a; p[8 * PAD] = e.b;
            if (l < last) e = eight(A.D + A.weights(b, l + 1), tid);
            __syncthreads();
            for (int c = w; c < ((nc + 3) & ~3); c += WARPS) {
                const float2 y = c < nc ? reinterpret_cast<const float2*>(sY)[c * 32 + lane] : two(NEG, NEG);
                const float m = wmax(fmaxf(y.x, y.y)), z = (m == NEG ? 0.f : m) - UP2;
                if (lane == 0) s.M[c] = m;
                s.E[2 * lane * QS + c] = ex2(y.x - z); s.E[(2 * lane + 1) * QS + c] = ex2(y.y - z);
            }
            __syncthreads();
            product<false>(A, A.W + A.weights(b, l), s, sY, sX, nullptr, nullptr, nc, v.fed, tid);
            __syncthreads();
        }
        const float2* const X = reinterpret_cast<const float2*>(sX); float2* const Y = reinterpret_cast<float2*>(sY);
        if (A.out && want[l]) {
            float2* const o = reinterpret_cast<float2*>(A.out + (b * NL + l) * stored); int* const h = A.head + (b * NL + l) * (A.outs + 1);
            for (int k = tid; k < nc * 32; k += NM) o[k] = X[k];
            if (tid < nc) h[1 + tid] = sQ[tid];
            if (tid == 0) h[0] = nc;
        }
        const int t = v.var, x = t >= 0 ? observed[t] : -1;
        const float2 here = x < 0 ? two(0.f, 0.f) : l == level ? mine1 : token(A, b, t, s.K[t], lane).log();
        const Moves m(s, A.s, max(t, 0));
        auto after = [&](int q) { return t < 0 ? q : s.K[t] < 0 ? -1 : A.next(A.list(b, t), q, kind[t]); };                                      // the column past no token, or an observed one (without a slot: none, and what F says of it was not written)
        const float2* const T = A.move(b, v.move) + lane;
        if (l == last) {                                                 // p(evidence, constraint), here: the outsides times what is under them
            const float2* const f = A.under(b, l, seen); if constexpr (HERE) wait(beside.under);
            Acc2 a; a.clear();
            for (int i = nc == 1 ? 0 : w; i < nc; i += WARPS) {          // (one column: its moves over the warps)
                const float2 y = X[i * 32 + lane];
                const int q = sQ[i], step = nc == 1 ? WARPS : 1, k1 = t < 0 || x >= 0 ? 0 : m.first[q + 1];
                if (t < 0 || x >= 0) {
                    const int n = nc == 1 && w ? -1 : after(q);
                    const float2 u = n < 0 ? two(NEG, NEG) : f ? got<HERE>(f + (long)n * 32 + lane) : two(0.f, 0.f);
                    a.x.add(y.x + u.x + here.x); a.y.add(y.y + u.y + here.y);
                }
                for (int k = k1 ? m.first[q] + (nc == 1 ? w : 0) : 0; k < k1; k += 4 * step) {
                    float2 g[4], u[4];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int e = k + j * step; const bool on = e < k1;
                        const int n = on ? m.move[e] & 255 : 0;
                        g[j] = on ? __ldg(T + (long)e * 32) : two(NEG, NEG); u[j] = on && f ? got<HERE>(f + (long)n * 32 + lane) : two(0.f, 0.f);
                    }
#pragma unroll
                    for (int j = 0; j < 4; j++) g[j] = two(y.x + u[j].x + g[j].x, y.y + u[j].y + g[j].y);
                    a.add(g);
                }
            }
            a.x.add(a.y);
            const float r = lanes_log(a.x);
            if (lane == 0) sF[w] = r;
            __syncthreads();
            if (w == 0) {                                                // (a lane a warp's)
                Acc all; all.clear(); all.add(lane < WARPS ? sF[lane] : NEG);
                const float y = lanes_log(all);
                if constexpr (HERE) leave_total(beside.notes, lane, y, beside.under.turn);
                if (lane == 0) done(y);
            }
            return;
        }
        // the outsides of the next level's nodes, at the columns the next boundary's
        if (t < 0) { float* const u = sX; sX = sY; sY = u; continue; }
        const int moves = x < 0 ? m.first[A.s.W] : 0;
        if (tid < v.nc) sA[tid] = -1;
        if (tid < v.n1) sF[tid] = 0.f;
        __syncthreads();
        if (tid < nc) { sA[sQ[tid]] = tid; sN[tid] = x >= 0 ? after(sQ[tid]) : -1; }                                                     // (a column's place among the old ones; its next one, past the token)
        __syncthreads();
        if (tid < nc && sN[tid] >= 0) sF[sN[tid]] = 1.f;
        for (int k = tid; k < moves; k += NM) if (sA[m.move[k] >> 8] >= 0) sF[m.move[k] & 255] = 1.f;
        __syncthreads();
        int place = 0, all = 0;
        for (int i = 0; i < v.n1; i++) { const int f = sF[i] > 0.f; all += f; if (i < tid) place += f; }
        if (tid < v.n1 && sF[tid] > 0.f) sQ2[place] = tid;
        __syncthreads();
        for (int i = w; i < all; i += WARPS) {
            const int q = sQ2[i];
            Acc2 a; a.clear();
            for (int j = 0; j < nc; j++) if (sN[j] == q) { const float2 y = X[j * 32 + lane]; a.x.add(y.x); a.y.add(y.y); }
            for (int k0 = 0; k0 < moves; k0 += 32) {
                const int c = k0 + lane < moves ? m.move[k0 + lane] : 0;
                for (unsigned on = __ballot_sync(FULL, k0 + lane < moves && (c & 255) == q && sA[c >> 8] >= 0); on; on &= on - 1u) {
                    const int k = k0 + __ffs(on) - 1;
                    const float2 y = X[sA[m.move[k] >> 8] * 32 + lane], g = __ldg(T + (long)k * 32);
                    a.x.add(y.x + g.x); a.y.add(y.y + g.y);
                }
            }
            const float2 y = a.log();
            Y[i * 32 + lane] = two(y.x + here.x, y.y + here.y);
        }
        { int* const u = sQ; sQ = sQ2; sQ2 = u; }
        nc = all;
        if (nc == 0) { nothing(l + 1); return; }
    }
}

template <bool WIDE> __global__ void __launch_bounds__(NM) ch_prefix_kernel(const ChainArgs A) { extern __shared__ __align__(16) float raw[]; prefix_sample<WIDE>(A, blockIdx.x, raw); }

// -------------------------------------------------------------------------------------------------

// rows [targets][4]: the sample; the level | its column + 1 << 16, where there is one and the host knows it (0: else) | NOTED, where that is the last level that PREFIX goes to: its `Note` has what is needed; the variable; the last level
// with something observed. q [targets][V], or by candidate:
// cand (or wide, of 64 bits) + sample step[0] + variable step[1] + number step[2]
// next [targets][classes]: under a wide automaton, the column after the target by its token's class (-1: none)
// (a slot's class: its number among the list's; a wide automaton's: the class)
struct ScoreArgs { ChainArgs c; const u16* book; const int* names; const int* token_class; const int* rows; const int* next; float* q; const int* cand; const long long* wide; long step[3]; int KC, tiles, listed; };

constexpr int NOTED = 1 << 30;
// SC slots or candidates of a target, `x` of `tiles` a target's one after the other, by NT threads (row: the target's; HERE: as some blocks of a launch: who makes F, and the outsides, by sample; their notes)
struct Behind { After under, above; const long long* notes; int unders; };
template <bool WIDE, bool HERE = false> __device__ __forceinline__ void scores_tile(const ScoreArgs& S, const long x, const int tid, const int4 row, const Behind& here = {}) {
    const ChainArgs& A = S.c; const Shape& s = A.s;
    const int lane = tid & 31, w = tid >> 5;
    constexpr int EACH = SC / (NT / 32);                                 // slots a warp
    const long r = x / S.tiles;
    const long b = row.x; const int l = row.y & 0xffff, near = (row.y >> 16 & 0xff) - 1, t = row.z;                                            // (near: its one column)
    const long at = A.table(b, t), list = A.list(b, t);
    const int* const h = A.head + (b * A.NL + l) * (A.outs + 1); const float2* const o = reinterpret_cast<const float2*>(A.out + (b * A.NL + l) * A.outs * 64) + lane;
    const float2* const f = WIDE ? nullptr : A.under(b, l, row.w); const bool under = WIDE ? row.w >= 0 : f != nullptr; const Rows<> F(A, b, WIDE && under ? l + 1 : l, WIDE && under ? row.w : 0);      // (row.w: the last level with something observed; WIDE: the next level's place)
    // a lane a slot (four the same): by class, so that one's neighbours mostly lead to the same column
    const int p = SC * (int)(x % S.tiles) + EACH * w + (lane & (EACH - 1));
    const bool on = p < s.K, given = S.cand || S.wide;
    const float2 z = __ldg(reinterpret_cast<const float2*>(A.Z + at * 64) + lane);
    int slot = on ? __ldg(S.book + list * s.book() + 2 + p) : -1, cls = !on ? -1 : WIDE ? __ldg(S.names + 2 * list * s.K + p) : (int)__ldg(S.book + list * s.book() + 2 + s.K + p), token = on ? __ldg(S.names + (2 * list + 1) * s.K + p) : -1;
    if (!WIDE) cls = token < 0 ? -1 : cls;
    int to = S.listed ? slot : p;
    if (given) {
        long long v = -1;
        if (to >= 0 && to < S.KC) { const long k = b * S.step[0] + t * S.step[1] + to * S.step[2]; v = S.wide ? __ldg(S.wide + k) : __ldg(S.cand + k); } else to = -1;
        if (v < 0 || v >= s.V) cls = -1;
        else if (!S.listed || token != v) {                              // (not the slot's own token: looked for)
            const long place = list * (HASH + WINDOW);
            slot = slot_of(A.tokens + place, A.spots + place, (int)v);
            cls = slot < 0 ? -1 : WIDE ? __ldg(S.token_class + v) : (int)__ldg(S.book + list * s.book() + s.sorted() + slot);
        }
    } else to = cls >= 0 ? token : -1;
    // the column that the slot's class leads to from a target's one; then the warp's slots: what each weighs under the lane's two states. All that does not go by what other blocks may be at is asked for before it is waited for, the little before the much
    const int ahead = !WIDE && near >= 0 && cls >= 0 ? A.next(list, near, cls) : -1;
    const float2* const L = reinterpret_cast<const float2*>(A.L + at * s.K * 64) + lane;
    int c[EACH], where[EACH], n[EACH]; float2 g[EACH], u[EACH];
#pragma unroll
    for (int j = 0; j < EACH; j++) { c[j] = __shfl_sync(FULL, cls, j); const int k = __shfl_sync(FULL, slot, j); where[j] = __shfl_sync(FULL, to, j); g[j] = c[j] >= 0 ? __ldg(L + (long)k * 32) : two(NEG, NEG); }
    // where the slot's token leads, of a target of one column, and what is below; the outsides there, and the total
    const auto below = [&](int col) {
#pragma unroll
        for (int j = 0; j < EACH; j++) n[j] = __shfl_sync(FULL, col, j);
#pragma unroll
        for (int j = 0; j < EACH; j++) u[j] = n[j] < 0 ? two(NEG, NEG) : f ? got<HERE>(f + (long)n[j] * 32 + lane) : two(0.f, 0.f);
    };
    int nc = 1; float total; float2 first;
    if (!WIDE && near >= 0) {
        if constexpr (HERE) { if (f && here.under.word) wait({here.under.word + (here.unders > 1 ? b : 0), here.under.turn}); }
        below(ahead);
        if (HERE && row.y & NOTED) { first = find(here.notes + b * (NOTE / 2), lane, here.above.turn); total = 0.f; }
        else { if constexpr (HERE) wait({here.above.word + b, here.above.turn}); total = got<HERE>(A.total + b); first = got<HERE>(o); }
    } else {
        if constexpr (HERE) wait({here.above.word + b, here.above.turn});
        nc = got<HERE>(h); total = got<HERE>(A.total + b); first = got<HERE>(o); const int q0 = got<HERE>(h + 1);                               // (first: the outsides at the first column)
        const int col = nc == 1 && cls >= 0 ? (WIDE ? __ldg(S.next + r * s.C + cls) : A.next(list, q0, cls)) : -1;
        if (!WIDE) below(col);
        else {
#pragma unroll
            for (int j = 0; j < EACH; j++) n[j] = __shfl_sync(FULL, col, j);
        }
    }
    // the outsides times what is below, of every slot's class
    if (WIDE && under) {
#pragma unroll
        for (int j0 = 0; j0 < EACH; j0 += 4) { const int q[4] = {n[j0], n[j0 + 1], n[j0 + 2], n[j0 + 3]}; float2 y[4]; F.read(q, lane, y); for (int j = 0; j < 4; j++) u[j0 + j] = y[j]; }
    } else if (WIDE) {
#pragma unroll
        for (int j = 0; j < EACH; j++) u[j] = n[j] < 0 ? two(NEG, NEG) : two(0.f, 0.f);
    }
    if (!WIDE && nc > 1) {
        float2 d = two(NEG, NEG); int was = -1;                          // of the class at hand. (Unrolled: an index known at run time alone puts the arrays on the stack, for the other way too)
#pragma unroll
        for (int j = 0; j < EACH; j++) {
            if (c[j] >= 0 && c[j] != was) {
                Acc2 r; r.clear();
                was = c[j];
#pragma unroll 1
                for (int i0 = 0; i0 < nc; i0 += 4) {
                    int q[4]; float2 y[4];
#pragma unroll
                    for (int i = 0; i < 4; i++) { q[i] = i0 + i < nc ? got<HERE>(h + 1 + i0 + i) : -1; y[i] = q[i] >= 0 ? got<HERE>(o + (long)(i0 + i) * 32) : two(NEG, NEG); }
#pragma unroll
                    for (int i = 0; i < 4; i++) if (q[i] >= 0) q[i] = A.next(list, q[i], was);
#pragma unroll
                    for (int i = 0; i < 4; i++) { const float2 e = q[i] < 0 ? two(NEG, NEG) : f ? got<HERE>(f + (long)q[i] * 32 + lane) : two(0.f, 0.f); y[i] = two(y[i].x + e.x, y[i].y + e.y); }
                    r.add(y);
                }
                d = r.log();
            }
            u[j] = d;
        }
    }
    const float2 above1 = nc == 1 ? first : two(0.f, 0.f); float top[EACH], all[EACH];
#pragma unroll
    for (int j0 = 0; j0 < EACH; j0 += 4) {
        float m[4], a[4];
#pragma unroll
        for (int j = 0; j < 4; j++) { float2& y = u[j0 + j]; const float2 v = g[j0 + j]; y = two(y.x + above1.x + v.x - z.x, y.y + above1.y + v.y - z.y); }
#pragma unroll
        for (int j = 0; j < 4; j++) { m[j] = wmax(fmaxf(u[j0 + j].x, u[j0 + j].y)); m[j] = m[j] == NEG ? 0.f : m[j]; }
#pragma unroll
        for (int j = 0; j < 4; j++) a[j] = ex2(u[j0 + j].x - m[j]) + ex2(u[j0 + j].y - m[j]);
#pragma unroll
        for (int i = 16; i; i >>= 1) {
            float y[4];
#pragma unroll
            for (int j = 0; j < 4; j++) y[j] = shx(a[j], i);
#pragma unroll
            for (int j = 0; j < 4; j++) a[j] += y[j];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) { top[j0 + j] = m[j]; all[j0 + j] = a[j]; }
    }
    if (!WIDE && HERE && near >= 0 && row.y & NOTED) total = find_total(here.notes + b * (NOTE / 2), lane, here.above.turn);
#pragma unroll
    for (int j = 0; j < EACH; j++) {
        const float y = top[j] + lg(all[j]) - total;
        if (lane == 0 && where[j] >= 0) S.q[r * (given ? S.KC : s.V) + where[j]] = c[j] < 0 || total == NEG || all[j] == 0.f ? NEG : y > 0.f ? 0.f : y * LN2;                                                   // (a token that is the only one: rounding)
    }
}
template <bool WIDE> __global__ void __launch_bounds__(NT) ch_scores_kernel(const ScoreArgs S) { scores_tile<WIDE>(S, blockIdx.x, threadIdx.x, __ldg(reinterpret_cast<const int4*>(S.rows) + blockIdx.x / S.tiles)); }                                      // CTA tiles x target + SC slots or candidates

}  // namespace
#include "draws_slots.cuh"
#include "up.cuh"
#include "rate.cuh"
#include "question.cuh"
namespace {

// -------------------------------------------------------------------------------------------------

bool has(const torch::Tensor& t) { return t.defined() && t.numel() > 0; }                          // (from Python, none: an empty one)
template <class T> const T* rd(const torch::Tensor& t) { return has(t) ? t.const_data_ptr<T>() : nullptr; }
// as much dynamic shared memory for a kernel as it has needed yet, on the device: said once, and again when it is more
void allow(const void* k, int smem) {
    struct Said { const void* k; int device, smem; }; static thread_local std::vector<Said> said; const int device = c10::cuda::current_device(); Said* had = nullptr;
    for (Said& x : said) if (x.k == k && x.device == device) { if (x.smem >= smem) return; had = &x; break; }
    TORCH_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "chain: shared memory");
    if (had) had->smem = smem; else said.push_back({k, device, smem});
}
template <class F, class A> void launch(F* k, int smem, dim3 grid, int threads, const A& args) {
    if (!grid.x || !grid.y || !grid.z) return;
    if (smem > 49152) allow(reinterpret_cast<const void*>(k), smem);     // (up to 48 KB any may have)
    k<<<grid, threads, smem, at::cuda::getCurrentCUDAStream()>>>(args);
    const cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "chain: ", cudaGetErrorString(e));
}
// .. of blocks that wait for one another: all of them are there at once
template <class F, class A> void launch_at_once(F* k, int smem, int blocks, int threads, const A& args) {
    allow(reinterpret_cast<const void*>(k), smem); void* at[] = {const_cast<A*>(&args)};
    const cudaError_t e = cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(k), dim3(blocks), dim3(threads), at, smem, at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(e == cudaSuccess, "chain: ", cudaGetErrorString(e));
}
int device_int(cudaDeviceAttr a) { int v = 0; cudaDeviceGetAttribute(&v, a, c10::cuda::current_device()); return v; }

// a sum: where its parameters' blocks begin (quads: at multiples of four, and have as many nodes) and their size, its terms (a rank, its B's columns, every child's or none), its nodes and children, and
// which of the session's tensors are its (copies may share theirs)
struct Spec { torch::Tensor first; bool quads; int block, ch_block; std::vector<std::tuple<int, int, torch::Tensor>> terms; bool prior; int M, N, place; };
// what a session is given: the tensors of all sums, one after the other; by entry whose they are (`Spec::place`), its first one and how many
struct Given { struct Entry { int place, first, many; }; std::vector<torch::Tensor> all; std::vector<Entry> of; };

int check_bytes(int V) { return 16 * check_quads(V) + 16 + 2 * SLOTS; }
int column_stride(int W) { return std::max(16, ((W + 3) & ~3) + 4); }
int mass_bytes(const Shape& s, int G, int kinds) { return 16 * (std::max(2 * stretches(G), kinds + 1) + kinds) * (G / 4) + 4 * 12 * G + 2 * (s.sorted() + s.told() + s.most() + 4); }                       // kinds: the most classes of a list's slots
// `n` ints of the host's to the device, as they are at the call
void send(int* to, const int* from, int64_t n) { TORCH_CHECK(cudaMemcpyAsync(to, from, 4 * n, cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream()) == cudaSuccess, "chain: what the kernels are told"); }
// tables one after the other in one piece of memory
struct Piece {
    torch::Tensor all; int64_t used = 0;
    static int64_t whole(int64_t n) { return (n + 63) & ~63ll; }
    void make(int64_t n, const at::TensorOptions& o) { all = torch::empty({n}, o); used = 0; }
    template <class T> T* begin() const { return all.defined() ? reinterpret_cast<T*>(all.data_ptr<int>()) : nullptr; }
    template <class T> T* take(int64_t n) { T* const at = reinterpret_cast<T*>(all.data_ptr<int>() + used); used += whole(sizeof(T) == 2 ? (n + 1) / 2 : n); return at; }
};
int weight_bytes(int rank) { return 4 * (std::max(64 * PAD, 2 * RP * rank) + 64); }
int record_words(int nv, int NL) { return RECORD + 3 * nv + 1 + NL; }
// Under a wide automaton F has a row for every column where it would have so many, and so many more a sample with slots of its own: REACH, some 60 us and 3 a sample, would take longer than their rows do, 1.3 ns
// each (RTX PRO 6000; JSON schemas over 151,936 tokens, 15 variables: 250 to 2,194 columns, 1 and 16 samples)
int FEW_ROWS = 46000, FEW_EACH = 2300;
int UP_FROM = WARPS; bool UP_INSIDE = true;                              // up to how many columns UP makes F; whether it may keep what it draws by in shared memory (tests: none, not)
int EMIT_FROM = 5;                       // from how many samples with weights of their own on EMIT makes the slots'
double APART = 1.;                       // from how many lists a multiprocessor on a launch of their own checks them and puts them in order
int QUESTION = 1 << 30;                  // up to how many blocks a question's are one launch (and no more than the device has multiprocessors)
int64_t TURN = 32;                       // from how many strings a row on the slots' weights are turned round for them: 64 states of 8 bytes, read and written, where a string saves 28

// Lists of classes, the same ones for every variable, whose masses are asked for in place of the automaton's sets': as MOVES and MASSES are told of these
struct Lists { Shape s; int count = 0; torch::Tensor eoff, cptr, clist; };

// What the kernels are told of all of an automaton of many columns: for the sessions whose slots lead to more of them than a block of the device takes
struct Wide {
    Shape s; int E = 0, cols = 0, pieces = 1;                            // of its sets of classes, all variables' together; the most columns of a boundary; the most 32s of moves of one
    torch::Tensor lv, eoff, cptr, clist, columns, steps, bounds;         // bounds: {a boundary's first word, its columns}
    Automaton automaton;
    std::vector<int> word, columns_at, row;                              // a boundary's first word among a sample's marks (then: how many in all), its columns; a level's first row where F has one for every column (then: how many in all)
};

// The host's memory that CHECK writes its words to, and the turn that they are of: 1 to 2^16 - 1, all of them 0 before
struct Said {
    torch::Tensor words; uint64_t turn = 0; int64_t many = 0;
    // room for so many words, and another turn
    void next(int64_t n) {
        const bool room = has(words) && words.numel() >= n;
        if (!room) words = at::empty({n}, at::TensorOptions(at::kLong).pinned_memory(true));
        if (!room || turn == (1u << 64 - A_WORD) - 1u) { std::fill_n(words.data_ptr<int64_t>(), words.numel(), 0); turn = 0; }
        turn++; many = n;
    }
};

// The device's words that a launch's blocks tell one another by (`After`), one turn a launch, all of them 0 before; of a stream, whose launches come one after the other
struct Turns {
    torch::Tensor words; int turn = 0; cudaStream_t of = nullptr;
    int* next(int64_t n, const torch::TensorOptions& o) {
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        if (!has(words) || words.numel() < n || of != stream || turn == INT_MAX) { words = torch::zeros({n}, o.dtype(torch::kInt)); turn = 0; of = stream; }
        turn++; return words.data_ptr<int>();
    }
};

struct Session;
struct Chain : std::enable_shared_from_this<Chain> {
    std::vector<Spec> levels, tables;
    torch::Tensor token_class, leaf; mutable Said said; mutable Turns turns;             // (what CHECK writes to, from one session to the next; what QUESTION's blocks wait for)
    cudaEvent_t counted = nullptr;                                       // (REACH's: what it has counted is there)
    ~Chain() { if (counted) cudaEventDestroy(counted); }
    std::vector<Level> lv;                                               // of the circuit alone
    std::vector<int> level_of, var_of, at_, kind;                        // on the host: a variable's level, a level's variable and boundary, a token's class
    std::shared_ptr<StateRows> rows; mutable Finder finder; std::unique_ptr<Wide> wide;                   // the automaton's rows; what a part of it is found with; its tables, once a session needs them
    Shape s;                                                             // of the slots alone
    int NL, given_K, places = 0, most, sms;
    mutable bool few_before = true;                                      // whether the last session's slots led to few columns
    mutable bool followed = true;                                        // whether the last question of what all strings weigh, by a session's first call, had a draw of a string of every row behind it, by the key foretold

    void wait() const {
        cudaError_t e;
        {
            pybind11::gil_scoped_release free;                           // (the device may be busy with other work first)
            while ((e = cudaEventQuery(counted)) == cudaErrorNotReady) {}
        }
        TORCH_CHECK(e == cudaSuccess, "chain: ", cudaGetErrorString(e));
    }
    // CHECK's words, each as soon as it is there; or an error of the device's
    struct Ears {
        const volatile uint64_t* const at; const uint64_t turn; std::optional<pybind11::gil_scoped_release> free;                              // (once there is something to wait for: the device may be busy with other work first)
        explicit Ears(const Said& s) : at(reinterpret_cast<const uint64_t*>(s.words.const_data_ptr<int64_t>())), turn(s.turn) {}
        uint64_t word(int64_t k) {
            uint64_t x = at[k];
            if (__builtin_expect(x >> A_WORD != turn, 0)) {
                if (!free) free.emplace();
                cudaError_t e = cudaErrorNotReady;
                for (int64_t looks = 1; x >> A_WORD != turn && e == cudaErrorNotReady; looks++) { if (!(looks & 1023)) e = cudaStreamQuery(at::cuda::getCurrentCUDAStream()); x = at[k]; }                // (through with everything, or with an error)
                TORCH_CHECK(x >> A_WORD == turn, "chain: ", cudaGetErrorString(e));
            }
            return x & WORD;
        }
        void done() { const cudaError_t e = cudaStreamSynchronize(at::cuda::getCurrentCUDAStream()); TORCH_CHECK(e == cudaSuccess, "chain: ", cudaGetErrorString(e)); }                                          // until nobody writes any more
    };
    // the nodes a CTA of MASSES takes: few where there is room for many of them, 0 where the device has no room for four
    static int group(const Shape& s, int most, bool few, int kinds) { for (int G : {64, 32, 16, 8, 4}) if ((!few || G <= 16) && mass_bytes(s, G, kinds) <= most) return G; return 0; }
    // whether the device's shared memory holds what the kernels need: of a circuit, whatever its slots lead to; of an automaton's part of few columns; of a wide one's sets
    static bool fits(int K, int V, int C, int nv, int NL, int rank) {
        const int most = device_int(cudaDevAttrMaxSharedMemoryPerBlockOptin); const Shape s{K, V, C, 0, nv, 0, 0, 0};
        return K <= SLOTS && C < 65536 && weight_bytes(rank) <= most && 4 * std::max(emit_words(TILE), first_words()) <= most && 4 * order_words(s, true) <= most && few_fit({K, V, C, 1, nv, 1, 1, 1}, NL, most);
    }
    static bool few_fit(const Shape& s, int NL, int most) { return s.moves < 65535 && s.pairs < 65535 && group(s, most, false, s.most()) && 4 * message_words(s, column_stride(s.W), NL, record_words(s.nv, NL), false) <= most; }
    static bool sets_fit(const Shape& s, int NL, int most) {
        return s.moves < 65535 && s.pairs < 65535 && group(s, most, false, s.most()) && 4 * moves_words(s) <= most && 4 * wide_words(column_stride(WARPS), s.W) <= most &&
            4 * message_words(s, column_stride(1), NL, record_words(s.nv, NL), false, true) <= most;
    }

    // a sum's tensors, or false where the kernels cannot read them in place
    static bool sum(const Spec& s, const torch::Tensor* t, size_t many, int64_t batch, Sum& o) {
        o = Sum{}; o.M = s.M; o.N = s.N; o.first = rd<int>(s.first); o.blocks = s.first.size(1); o.lb = __builtin_ctz(s.block); o.lc = __builtin_ctz(s.ch_block); o.quads = s.quads;
        if (!t) return true;
        if (many != 2 * s.terms.size() + (s.prior ? 1 : 0)) return false;
        o.norm = 1;
        const int device = s.first.get_device();
        auto good = [&](const torch::Tensor& x, std::initializer_list<int64_t> shape, int& step) {                       // (a sample's together)
            const auto size = x.sizes(), stride = x.strides();
            if (x.scalar_type() != torch::kFloat || !x.is_cuda() || x.get_device() != device || size.size() != shape.size() + 1 || (size[0] != batch && size[0] != 1)) return false;
            int d = 1;
            for (auto n : shape) if (size[d++] != n) return false;
            int64_t want = 1;
            for (d = size.size() - 1; d > 0; want *= size[d--]) if (size[d] != 1 && stride[d] != want) return false;
            const int64_t apart = size[0] > 1 ? stride[0] : 0;
            step = (int)apart;
            return apart >= 0 && apart < (1ll << 31);
        };
        for (size_t k = 0; k < s.terms.size(); k++) {
            const auto& [R, cols, map] = s.terms[k];
            if (!good(t[2 * k], {s.M, R}, o.sA[k]) || !good(t[2 * k + 1], {R, cols}, o.sB[k])) return false;
            o.A[k] = rd<float>(t[2 * k]); o.B[k] = rd<float>(t[2 * k + 1]); o.map[k] = rd<int>(map); o.R[k] = R; o.W[k] = cols;
        }
        if (s.prior) { if (!good(t[many - 1], {s.N}, o.sC)) return false; o.C = rd<float>(t[many - 1]); }
        o.wide = 1;
        for (int k = 0; k < 2; k++) o.wide = o.wide && !(o.R[k] & 3) && !(o.sA[k] & 3) && !(reinterpret_cast<uintptr_t>(o.A[k]) & 15);
        return true;
    }
    std::shared_ptr<Session> open(Given given, torch::Tensor tokens, const torch::Tensor& probs, const torch::Tensor& theta, bool known, bool singles, bool observes) const;

    // From here on the kernels have all of the automaton (`..queries.chain._wide_moves`); false: no room for it
    bool widen(torch::Tensor levels1, torch::Tensor eoff, torch::Tensor cptr, torch::Tensor clist, std::vector<torch::Tensor> of) {
        TORCH_CHECK(of.size() == 6, "chain: a wide automaton's tables");
        auto o = std::make_unique<Wide>(); const auto dev = token_class.device(); const int* const e = eoff.const_data_ptr<int>(); int sets = 0, pairs = 0;                          // e [variables + 1][2]: the first set, the first of their classes
        for (int v = 0; v < s.nv; v++) { sets = std::max(sets, e[2 * v + 2] - e[2 * v]); pairs = std::max(pairs, e[2 * v + 3] - e[2 * v + 1]); }
        o->s = Shape{s.K, s.V, s.C, sets, s.nv, sets, pairs, 0}; o->E = e[2 * s.nv]; o->cols = of[0].size(1) - 1;
        if (!sets_fit(o->s, NL, most) || o->cols > 65535) return false;
        levels1 = levels1.contiguous().clone(); Level* const l1 = reinterpret_cast<Level*>(levels1.data_ptr<int>());
        torch::Tensor bounds = torch::ones({s.nv + 1, 2}, torch::kInt); int* const b = bounds.data_ptr<int>();                      // the boundaries' words, one after the other; the last one's, after the variables, of one column
        for (int l = 0; l < NL; l++) if (l1[l].at < s.nv) b[2 * l1[l].at + 1] = l1[l].nc;
        o->word.push_back(0);
        for (int v = 0; v <= s.nv; v++) { b[2 * v] = o->word.back(); o->columns_at.push_back(b[2 * v + 1]); o->word.push_back(o->word.back() + (b[2 * v + 1] + 31) / 32); }
        for (int l = 0; l < NL; l++) { l1[l].word = o->word[l1[l].at]; l1[l].row = l ? l1[l - 1].row + o->columns_at[l1[l - 1].at] : 0; o->row.push_back(l1[l].row); }
        o->row.push_back(o->row.back() + o->columns_at[l1[NL - 1].at]);
        const torch::Tensor first = of[0].to(torch::kLong).contiguous();
        const int64_t* const f = first.const_data_ptr<int64_t>(); const int64_t each = first.size(1);
        for (int64_t v = 0; v < first.size(0); v++) o->pieces = std::max<int64_t>(o->pieces, (f[(v + 1) * each - 1] - f[v * each] + 31) / 32);
        const auto there = [&](const torch::Tensor& x) { return x.contiguous().to(dev, torch::kInt, true); };
        o->lv = there(levels1); o->eoff = there(eoff); o->cptr = there(cptr); o->clist = there(clist); o->columns = there(of[0]); o->steps = there(of[1]); o->bounds = there(bounds);
        o->automaton = Automaton({of.begin() + 2, of.end()});
        wide = std::move(o);
        return true;
    }

    // `open`, of the tensors of a dictionary: node group -> its tensors, a tuple or a list of them, whose places `place` has (node group -> number); Python's NotImplemented where it has not one of them, or they come in another form
    pybind11::object open_from(const pybind11::dict& given, const pybind11::dict& place, const torch::Tensor& tokens, const torch::Tensor& probs, const torch::Tensor& theta, bool known, bool singles, bool observes) const {
        Given found; found.of.reserve(PyDict_Size(given.ptr())); found.all.reserve(5 * found.of.capacity());
        PyObject *key, *value; Py_ssize_t at = 0; const auto other = [] { return pybind11::reinterpret_borrow<pybind11::object>(Py_NotImplemented); };
        while (PyDict_Next(given.ptr(), &at, &key, &value)) {
            PyObject* const p = PyDict_GetItemWithError(place.ptr(), key);
            if (!p) { if (PyErr_Occurred()) throw pybind11::error_already_set(); return other(); }
            if (!PyTuple_Check(value) && !PyList_Check(value)) return other();
            const Py_ssize_t k = PySequence_Fast_GET_SIZE(value); PyObject** const items = PySequence_Fast_ITEMS(value);
            found.of.push_back({(int)PyLong_AsLong(p), (int)found.all.size(), (int)k});
            for (Py_ssize_t i = 0; i < k; i++) { if (!THPVariable_Check(items[i])) return other(); found.all.push_back(THPVariable_Unpack(items[i])); }
        }
        return pybind11::cast(open(std::move(found), tokens, probs, theta, known, singles, observes));                                                            // (not yet `settle`d)
    }

    // What `Session::for_sweeps` is told of the lists `ptr` [lists + 1], `classes` (int32, on the host), or none: no such sweeps for the circuit (two sums in a row that no variable hangs under), or no room for so many
    std::shared_ptr<Lists> lists(const torch::Tensor& ptr, const torch::Tensor& classes) const {
        for (int t = 0, l = -1; t < s.nv; l = level_of[t++]) if (level_of[t] > l + 2 || (!t && levels[0].M != 1)) return nullptr;
        TORCH_CHECK(ptr.scalar_type() == torch::kInt && classes.scalar_type() == torch::kInt && ptr.is_contiguous() && classes.is_contiguous() && ptr.device().is_cpu() && classes.device().is_cpu(), "chain: lists of classes: int32, on the host");
        auto o = std::make_shared<Lists>(); const int n = s.nv, count = o->count = ptr.numel() - 1, pairs = classes.numel(); const int* const p = ptr.const_data_ptr<int>();
        o->s = Shape{s.K, s.V, s.C, count, n, count, pairs, 0};
        if (count >= 65535 || pairs >= 65535 || 4 * moves_words(o->s) > most || !group(o->s, most, false, o->s.most())) return nullptr;
        torch::Tensor eoff1 = torch::empty({2 * (int64_t)(n + 1)}, torch::kInt), cptr1 = torch::empty({(int64_t)n * count + 1}, torch::kInt);
        int* const e = eoff1.data_ptr<int>(); int* const c = cptr1.data_ptr<int>();
        for (int t = 0; t <= n; t++) { e[2 * t] = t * count; e[2 * t + 1] = t * pairs; }
        for (int t = 0; t < n; t++) for (int k = 0; k < count; k++) c[(int64_t)t * count + k] = t * pairs + p[k];
        c[(int64_t)n * count] = n * pairs;
        const auto dev = token_class.device();
        o->eoff = eoff1.to(dev); o->cptr = cptr1.to(dev); o->clist = classes.repeat({(int64_t)n}).to(dev);
        return o;
    }
};

// A decoder's session: the tensors it was given, and what ORDER finds out about its slots; from the parameters, the sums' weights. Then what its questions read of the automaton, by where its rows' strings begin -- the part that its slots
// lead to (`Reached`), or all of a wide one's tables --, with the moves' masses; and what stands under the levels with nothing observed, from the lowest level that a question has asked about on
struct Session {
    std::shared_ptr<const Chain> c;
    Given given;
    std::vector<Sum> sums;
    torch::Tensor ids, given_ids; Piece found, made;                     // the slots' tokens, and as they were given; what ORDER writes; what the parameters make
    u16* book; int* names; int* tokens = nullptr; u16* spots = nullptr; Piece looked_up; bool looked = false;                                // (tokens, spots: TABLE's, once a question looks a token up: then it is launched)
    float *W, *U, *D, *L, *part, *Z;
    // A batch's slots, by EMIT: their sums as it reads them (none: it does not); what `first_term` and ORDER leave for it, until it has gone through them; the rows of sums that it leaves, which the moves' masses are made of and slots
    // drawn by; the weights themselves, once single ones are asked for. Whether ORDER is launched, and with the records
    std::vector<Sum> items; Piece before, logs, records, sums_of, single; bool ordered = false, recorded = false;
    int64_t batch = 1, lists = 1;
    int BW = 1, BT = 1, BF = 1; bool own = false, begun = false;
    std::vector<int64_t> begins;                                         // where every row's strings begin (one: all rows'): the automaton's states
    std::vector<int> at_columns, at_states;                              // .. in the tables of a wide automaton that they may begin anywhere of: the column of the first boundary (-1: none is accepted), the state among the live ones (none: its only one)
    std::vector<int> words_;                                             // what the last batch's kernels were told

    template <class X> using Host = pybind11::array_t<X, pybind11::array::c_style | pybind11::array::forcecast>;
    Reached part_of; int asked_of = -1; bool few = false;                // what the slots lead to: found for so many columns a boundary at most (-1: not yet, from there), and whether there are no more
    enum { NOTHING, FEW, SETS }; int holds = NOTHING;                      // what the kernels have of the automaton: nothing, that part, or a wide one's sets of classes
    Shape s; int E = 0; Piece tables; const Level* lv = nullptr; const int* many = nullptr; int live = 0, wide = 0; bool inside = false; const int* rows = nullptr; const u16* moves = nullptr; const signed char* next = nullptr; const unsigned* ones = nullptr;     // ones: `ChainArgs::begins`
    float *T = nullptr, *F = nullptr; int low = 0;                        // F is made from level `low` on
    float *over = nullptr, *by = nullptr; int lowest = 0;                // what several strings a row are drawn by, once they are: F and, beside every row of it, the sums over its column's moves alone (`over`). Where UP makes F for the questions it
                                                                         // is another (`by`, from level `lowest` on), SUFFIX's: what a session answers, and which strings a seed gives, is the same whatever it was asked before
    // of a wide automaton
    Piece above, beneath, places; int2* marks = nullptr; u16* columns = nullptr; int* firsts = nullptr; std::vector<int> most;        // `over`, once strings are drawn; F, a row a column that the slots lead to; those, by boundary; the most of a level's
    bool every = false, marked = false; int64_t held = 0;                // or F has a row for every column: few; how many it has
    std::vector<int> base;                                               // F is made under these tokens (-1: missing) of every sample (none: of nothing)
    // the walk along the first tokens of the last question's rows: the tokens [rows][variables], the level that it ended at (-1: there was none), whose outsides the kernels left in one of two places
    std::vector<int> walked, ends; torch::Tensor outsides[2]; int side = 0, start = -1, blocks = 0;                                        // (start: the level that the last one went on from; blocks: of its one launch, 0: its kernels came apart)

    // What the call that gave the inputs is about to ask (`expect`, `expect_total`, `expect_strings`), under way before it comes to that: an answer, with the tensors that the question is made of; strings, by which key, with what
    // for a missing token, and of which evidence (none: nothing is observed); the log of what all strings weigh together, and the key by which a draw of them all is thought to come next
    // log p(evidence, constraint) [batch]; the targets' logs [targets, V or k]; what the kernels were told (`rows`: the targets, their samples first), or those samples on the host; whether every sample has one target
    struct Answer {
        torch::Tensor said, q, told; int64_t rows = 0, M = 0; bool one_each = false; std::vector<int> samples;
        // the samples' logs, a target's each
        torch::Tensor totals() const { return one_each ? said : said.index_select(0, which()); }
        // the targets' samples [targets]
        torch::Tensor which() const { return told.defined() ? told.narrow(0, rows, 4 * M).view({M, 4}).select(1, 0) : samples.empty() ? torch::Tensor() : torch::tensor(samples, torch::kInt).to(q.device()); }
    };
    struct Early { torch::Tensor data, missing, asked, cand; Answer answer; } early;
    struct Draw { uint64_t key; int64_t mask; bool operator==(const Draw& x) const { return key == x.key && mask == x.mask; } };
    struct Strung { torch::Tensor out, data, missing; Draw by; } strung;
    torch::Tensor nought; std::optional<Draw> foretold;
    Said say; bool settled = true;                                       // what CHECK writes to, until it has (then the chain's again)
    ~Session() { if (!settled) try { Chain::Ears(say).done(); } catch (...) {} }                                     // (the device may write to it still)
    // Whether the kernels can go by the slots' tokens and the input nodes: waits for what CHECK says. If so, the part of the automaton that the slots lead to from `states` is found -- of so many columns at most --, and its moves' masses are
    // made: what any question needs, launched while the call goes on. singles: whether the call asks for single slots' weights (`holds_all`)
    bool settle(const torch::Tensor& theta, const Host<int64_t>& states, int limit, bool singles) {
        if (!settled) {
            const int C = c->s.C; bool good = true; rows1 = 0; part_of.listen(lists, c->s.nv);
            {
                Chain::Ears ears(say); const int near = std::min(list_words(C), 16);
                for (int64_t list = 0; list < lists; list++) {
                    __builtin_prefetch(const_cast<const uint64_t*>(ears.at) + (list + 8) * near); __builtin_prefetch(const_cast<const uint64_t*>(ears.at) + (list + 8) * near + 8);
                    const uint64_t x = ears.word(list * near); const int many = x & 0xffff; good = good && !(x & BAD); rows1 = std::max(rows1, (int)(x >> 16 & 0xffff));
                    uint16_t* const to = part_of.hear(many); for (int k = 0; 3 * k < many; k++) { const uint64_t y = ears.word(1 + k < near ? list * near + 1 + k : list_word(C, lists, list, 1 + k)); to[3 * k] = y; to[3 * k + 1] = y >> 16; to[3 * k + 2] = y >> 32; }
                }
                for (int64_t k = lists * list_words(C); k < say.many; k++) good = good && !(ears.word(k) & BAD);
            }
            settled = true; c->said = std::exchange(say, {});
            if (!good) return false;
            try { if (begun) emit(theta, singles); } catch (const c10::OutOfMemoryError&) { forget(); }                                                                         // (the first question makes them, or says so)
        }
        begin_at(states);
        try { if (c->few_before = is_few(limit); few) { c10::cuda::CUDAGuard guard(theta.device()); tell_part(theta); } } catch (const c10::OutOfMemoryError&) { forget(); }
        return true;
    }
    // whether the question that `settle` is told of will be RATE's, as far as one can know: the slots lead to few columns, if the last session's did
    bool soon_rated(const torch::Tensor& missing, const torch::Tensor& asked, const std::optional<torch::Tensor>& cand) const {
        const int64_t B = missing.size(0);
        return c->few_before && on_host(missing, at::kBool, B) && on_host(asked, at::kBool, B) && may_rate(B, missing.const_data_ptr<bool>(), asked.const_data_ptr<bool>(), cand ? *cand : torch::Tensor());
    }
    // After `settle`, where the slots lead to few columns: the question of `ask` with these tensors is next. Whatever there is to say against it, it says itself
    void expect(const torch::Tensor& theta, const torch::Tensor& data, const torch::Tensor& missing, const std::optional<torch::Tensor>& asked, const std::optional<torch::Tensor>& cand) {
        if (!few) return;
        try {
            Answer a; const torch::Tensor none;
            if (answers(theta, data, missing, asked, cand, a)) early = {data, missing, asked ? *asked : none, cand ? *cand : none, a};
        } catch (...) { forget(); }
    }
    // .. a string of every row of this evidence (none: nothing is observed), all that is missing, by this key
    void expect_strings(const torch::Tensor& theta, const torch::Tensor& data, const torch::Tensor& missing, bool nothing, uint64_t key, int64_t mask) {
        if (!few) return;
        try {
            const int64_t B = data.size(0); const Draw by{key, mask}; torch::Tensor out;
            if (nothing) { if (rise(theta, B, by, nullptr, out)) strung = {out, torch::Tensor(), torch::Tensor(), by}; return; }
            if (!on_host(data, at::kLong, B) || !on_host(missing, at::kBool, B)) return;
            const bool* const miss = missing.const_data_ptr<bool>();
            if (std::any_of(miss, miss + B * c->s.nv, [](bool x) { return x; })) strung = {draw(theta, B, data.const_data_ptr<int64_t>(), miss, miss, 1, key, mask), data, missing, by};
        } catch (...) { forget(); }
    }
    // .. what all strings of every row weigh together (data: nothing but what stands for a missing token). With that come those that a draw by this key gives, if the last time such a one was next (`Chain::followed`): the key is
    // thought to be the one that the next draw is by
    void expect_total(const torch::Tensor& theta, const torch::Tensor& data, uint64_t key) {
        const int64_t B = data.size(0); const bool draws = c->followed; c->followed = false; foretold = Draw{key, data.const_data_ptr<int64_t>()[0]};
        if (!few) return;
        try {
            torch::Tensor out, total;
            if (!(draws && rise(theta, B, foretold, &total, out)) && !rise(theta, B, std::nullopt, &total, out)) return;
            nought = total; if (has(out)) strung = {out, torch::Tensor(), torch::Tensor(), *foretold};
        } catch (...) { forget(); }
    }
    void unexpect() { early = {}; strung = {}; nought = torch::Tensor(); }
    // What the call that `settle` was told of asks for, if it was begun, as its query returns it (`wanted`: a conditional's log marginals too): a marginal's [rows, 1], a conditional's, or strings; else none
    pybind11::object begun_answer(const std::string& next, bool wanted) {
        if (next == "total" && nought.defined()) return pybind11::cast(std::exchange(nought, torch::Tensor()).select(0, 1).unsqueeze(1));
        if (next == "strings" && has(strung.out)) return pybind11::cast(std::exchange(strung, {}).out);
        if (next != "ask" || !early.data.defined()) return pybind11::none();
        const Early had = std::exchange(early, {}); const Answer& a = had.answer;
        if (!had.asked.defined()) return pybind11::cast(a.said.unsqueeze(1));
        return wanted ? pybind11::object(pybind11::make_tuple(a.q, a.totals())) : pybind11::cast(a.q);
    }
    // whether a tensor is one of evidence on the host as `front.cpp` makes it: [B][variables]
    bool on_host(const torch::Tensor& x, at::ScalarType type, int64_t B) const { return x.device().is_cpu() && x.scalar_type() == type && x.dim() == 2 && x.size(0) == B && x.size(1) == c->s.nv && x.is_contiguous(); }

    // Whether the slots lead to no more than `limit` columns at any boundary from where the rows' strings begin; found by the host alone
    bool is_few(int limit) {
        if (asked_of == limit) return few;
        const Shape& k = c->s; asked_of = limit;
        if (holds == FEW) holds = NOTHING;
        return few = limit > 0 && part_of.find(c->finder, begins, own, limit) && Chain::few_fit(part_shape(), c->NL, c->most);
    }
    Shape part_shape() const { const Shape& k = c->s; return {k.K, k.V, k.C, part_of.W, k.nv, part_of.moves, part_of.pairs, (part_of.W + 31) / 32}; }
    // a token's class's number among a list's slots' (-1: none of them has it)
    int number(int64_t list, int64_t token) const { return part_of.number(list, c->kind[token]); }

    ChainArgs args() const {
        ChainArgs A{};
        A.s = s; A.lv = lv; A.nxt = next; A.rows = rows; A.tokens = looked ? tokens : nullptr; A.spots = spots; A.W = W; A.U = U; A.D = D; A.L = L; A.Z = Z; A.T = T; A.F = F; A.begins = ones; A.kinds = part_of.kinds;
        A.cols = few ? s.W : c->wide->cols; A.outs = few ? s.W : 1;
        if (!few) { const Wide& w = *c->wide; A.columns = rd<int>(w.columns); A.steps = reinterpret_cast<const unsigned*>(rd<int>(w.steps)); A.marks = every ? nullptr : marks; A.firsts = firsts; A.marked = every ? w.row.back() : w.word.back(); }
        A.NL = c->NL; A.E = E; A.B = BW; A.QS = column_stride(A.outs); A.sW = BW > 1; A.sT = BT > 1; A.sF = BF > 1; A.own = own;
        return A;
    }
    // with room for products in parts where there is some
    template <class Kernel> void messages(Kernel* kernel, ChainArgs A, int64_t samples) const {
        A.parts = few && 4 * message_words(A.s, A.QS, A.NL, A.words, true) <= c->most;
        launch(kernel, 4 * message_words(A.s, A.QS, A.NL, A.words, A.parts, !few), dim3(samples), NM, A);
    }

    void begin_at(const Host<int64_t>& states) { if (states.size() != (int64_t)begins.size() || !std::equal(begins.begin(), begins.end(), states.data())) { begins.assign(states.data(), states.data() + states.size()); asked_of = -1; ends.clear(); unexpect(); } }
    void begin_in(std::vector<int> columns1, std::vector<int> states1) {
        if (columns1 == at_columns && states1 == at_states) return;
        at_columns = std::move(columns1); at_states = std::move(states1);
        if (holds == SETS && !every) unmark();                             // (F is of the columns that strings lead to from where they began)
    }
    void unmark() { base.clear(); marked = false; low = c->NL; }
    // The level (-1: the root) that the walks along the first tokens of all rows can go on from: where those of the last question's rows ended, whose tokens before it they begin with -- each its own's; of weights that are every
    // sample's any row's whose strings begin at the same state (one that no string goes on from has left nothing) --, and there (`PARENT`) whose. x: the rows' tokens [B][variables]; `all`: their records
    int go_on(const std::vector<int>& x, int* all, int words, int64_t B) const {
        const int64_t n = c->s.nv, had = ends.size(); const int* const level = c->level_of.data();
        if (!had) return -1;
        const int at = ends[0]; int t1 = 0; while (t1 < n && level[t1] < at) t1++;                                                       // (t1: how many tokens are read before the level)
        if (at < 0 || !t1) return -1;
        for (int64_t b = 0; b < B; b++) {
            int* const r = all + b * words; const int end = std::min(r[LAST], r[WALK]);
            const auto from = [&](int64_t p) { return ends[p] == at && (begins.size() <= 1 || begins[p] == begins[b]) && std::equal(x.begin() + b * n, x.begin() + b * n + t1, walked.begin() + p * n); };
            if (r[LAST] < 0) { r[PARENT] = (int)std::min(b, had - 1); continue; }                                                       // (nothing is asked of it)
            if (end < at) return -1;
            int64_t p = b < had && from(b) ? b : -1;
            for (int64_t k = 0; p < 0 && BF == 1 && k < had; k++) if (from(k)) p = k;
            if (p < 0) return -1;
            r[PARENT] = (int)p;
        }
        return at;
    }
    int column_of(int64_t b) const { return few ? part_of.begin(b) : at_columns.empty() ? 0 : at_columns[at_columns.size() > 1 ? b : 0]; }

    static bool apart(const Sum& x) { return x.sA[0] || x.sA[1] || x.sB[0] || x.sB[1] || x.sC; }
    // how many samples have weights of their own: of the levels, of the slots, of either (or slots)
    void count() {
        BW = 1; BT = own ? lists / c->s.nv : 1;
        for (const Sum& x : sums) if (apart(x)) (x.id < 0 ? BT : BW) = batch;
        BF = std::max(BW, BT);
        if (BT >= EMIT_FROM) items = one_table();
    }
    // The slots' sums as EMIT reads them, the term with a column a slot last: where all of them read the parameters of one table, that term has no more ranks than there is room for, and lies in whole quarters of a line, and any other's
    // columns are few. Else none
    std::vector<Sum> one_table() const {
        std::vector<Sum> out; const auto whole = [](const void* p) { return !(reinterpret_cast<uintptr_t>(p) & 15); };
        for (const Sum& x : sums) {
            if (x.id >= 0) continue;
            Sum e = x;
            if (e.R[0] && !e.map[0]) {                                   // (the first term is the one: in the last place)
                if (e.R[1] && !e.map[1]) return {};
                std::swap(e.A[0], e.A[1]); std::swap(e.B[0], e.B[1]); std::swap(e.map[0], e.map[1]); std::swap(e.sA[0], e.sA[1]); std::swap(e.sB[0], e.sB[1]); std::swap(e.R[0], e.R[1]); std::swap(e.W[0], e.W[1]);
            }
            const Sum& a = out.empty() ? e : out[0];
            if (e.map[1] || e.R[0] > FACTOR || (e.R[0] && e.W[0] > FIRST_COLUMNS) || e.R[1] > FACTOR || e.R[1] & 3 || e.N & 3 || e.M & 3 || e.sA[1] & 3 || e.sB[1] & 3 || e.sC & 3 || !whole(e.A[1]) || !whole(e.B[1]) || !whole(e.C)) return {};
            if (e.first != a.first || e.lb != a.lb || e.lc != a.lc || e.M != a.M || e.N != a.N || e.R[0] != a.R[0] || e.R[1] != a.R[1] || e.W[0] != a.W[0] || e.map[0] != a.map[0]) return {};
            out.push_back(e);
        }
        return out;
    }
    // The sums' weights, from the parameters as they are. Of a batch's slots, which EMIT goes through once the host knows how many classes there are at most (`Reached::kinds`), what they weigh together by class: their own are 15 times
    // as much, and only a token that is observed, or whose probability is asked for, needs one. Those that the strings' slots are drawn by are made again, a state's alone (`ch_pick_kernel`)
    void begin(const torch::Tensor& theta, bool singles = false) { weigh(theta); emit(theta, singles); }
    bool holds_all() const { return items.empty() || single.all.defined(); }                                                                   // whether the session has done with the sums' tensors
    // Whether the targets `ask` of a batch's question (bool [B][variables]) are RATE's to answer, by the sums' tensors, where the slots lead to few columns: each is its row's first missing one, nothing is observed behind it, and the
    // candidates, if any, are the slots' tokens as the session was given them: what decoding asks. For others the slots' weights are kept, all of them
    bool may_rate(int64_t B, const bool* miss, const bool* ask, const torch::Tensor& cand) const {
        if (holds_all()) return false;
        if (has(cand)) {
            const torch::Tensor& x = given_ids;
            if (!has(x) || cand.dim() != 3 || cand.data_ptr() != x.data_ptr() || cand.scalar_type() != x.scalar_type() || cand.size(2) != x.size(2) || cand.stride(2) != x.stride(2) || cand.stride(1) != x.stride(1) ||
                (B > 1 && cand.stride(0) != (own ? x.stride(0) : 0))) return false;
        }
        for (int64_t b = 0, n = c->s.nv; b < B; b++, miss += n, ask += n) { int64_t t = 0; while (t < n && !miss[t]) t++; if (t < n && ask[t] && !std::all_of(miss + t, miss + n, [](bool x) { return x; })) return false; for (int64_t k = 0; k < n; k++) if (ask[k] && k != t) return false; }
        return true;
    }
    Slots slots() const { const float* const P = before.begin<float>(); return {logs.begin<float>(), P, rd<int>(ids), P ? items[0].W[0] : 0, items[0]}; }
    // what RATE is told of a question. q: by slot (width: how many), or by token
    Rates rates(float* q, int64_t width, bool tokens1) const { return {book, q, tiles(), c->s.book(), c->s.sorted(), (int)width, tokens1}; }
    // its answers in a launch of its own, where A's walk has been; rows [M][4]: the targets' (`rate_block`)
    void rate(const torch::Tensor& theta, const ChainArgs& A, const int* rows, int64_t M, float* q, int64_t width, bool tokens1) const {
        const Chain& h = *c; int from = h.s.nv, to = 0; for (int64_t k = 0; k < M; k++) { from = std::min(from, rows[4 * k + 2]); to = std::max(to, rows[4 * k + 2] + 1); }
        RateArgs R; R.c = A; R.s = slots(); R.r = rates(q, width, tokens1); R.from = from; R.items = (int)M; R.brought = nullptr; const int64_t size = 4 * M + (to - from) * (int64_t)OWN; std::vector<int> more; torch::Tensor there; int* told = R.told;
        if (size > RATED) { more.resize(size); told = more.data(); }
        std::copy(rows, rows + 4 * M, told); for (int t = from; t < to; t++) { const Own y = Own::of(items[t]); std::memcpy(told + 4 * M + (t - from) * OWN, &y, sizeof(y)); }
        if (size > RATED) { there = torch::empty({size}, theta.options().dtype(torch::kInt)); send(there.data_ptr<int>(), told, size); R.brought = rd<int>(there); }
        const int smem = 4 * rate_words(s.W), blocks = smem <= TOGETHER ? 2 * h.sms : h.sms; R.step = (int)std::min<int64_t>(M, std::max(1, blocks / R.r.tiles));
        launch(ch_rate_kernel, smem, dim3(R.r.tiles * R.step), NE, R);
    }
    // The slots' first terms, which EMIT leaves for RATE: gone after the first question, in the stream's order, until one is RATE's
    bool rates_some = false;
    void through() { if (!rates_some) before = Piece(); }
    void first_terms(const torch::Tensor& theta) { if (!before.all.defined()) if (const int cols = first_columns(theta)) weights(theta, items, 0, cols); }
    void weigh(const torch::Tensor& theta, const CheckArgs* check = nullptr, bool looks = false) {                                            // (check: with these blocks of CHECK's beside them; looks: and TABLE's)
        if (begun) return;
        const Shape& s = c->s;
        c10::cuda::CUDAGuard guard(theta.device());
        const int64_t w = (int64_t)c->NL * BW * 4096, l = items.empty() ? (int64_t)BT * s.nv * s.K * 64 : 0, z = (int64_t)BT * s.nv * 64;
        made.make(3 * w + l + l / 64 + z, theta.options().dtype(torch::kInt));
        W = made.take<float>(w); U = made.take<float>(w); D = made.take<float>(w); Z = made.take<float>(z); L = l ? made.take<float>(l) : nullptr; part = l ? made.take<float>(l / 64) : nullptr;
        if (items.empty()) weights(theta, sums, c->levels.size(), 0, check, looks);
        else {
            std::vector<Sum> all(sums.begin(), sums.begin() + c->levels.size()); const int cols = first_columns(theta);
            if (cols) all.insert(all.end(), items.begin(), items.end());
            weights(theta, all, c->levels.size(), cols, check, looks);
        }
        begun = true;
    }
    // room for the slots' first terms: their columns (none: there is no such term)
    int first_columns(const torch::Tensor& theta) { const int cols = items[0].R[0] ? items[0].W[0] : 0; if (cols) before.make((int64_t)BT * c->s.nv * cols * 64, theta.options().dtype(torch::kInt)); return cols; }
    // what is known of the slots alone
    OrderArgs order_args(bool all) { if (all) { records.make(lists * tiles() * SHEET / 2, c->token_class.options()); recorded = true; } return {c->s, rd<int>(ids), rd<int>(c->token_class), book, names, all ? records.begin<u16>() : nullptr}; }
    void order(bool all) { if (!ordered || (all && !recorded)) launch(ch_order_kernel, 4 * order_words(c->s, false), dim3(lists), NM, order_args(all)); ordered = true; }                                // (all: the records for EMIT too)
    static int64_t table_room(int64_t lists) { const int64_t h = lists * (HASH + WINDOW); return Piece::whole(h) + Piece::whole((h + 1) / 2); }
    void place_table(Piece& p) { const int64_t h = lists * (HASH + WINDOW); tokens = p.take<int>(h); spots = p.take<u16>(h); }
    TableArgs table_args() {
        if (!tokens) { looked_up.make(table_room(lists), c->token_class.options()); place_table(looked_up); }
        looked = true;
        return {rd<int>(ids), tokens, spots, c->s.K, c->s.V};
    }
    void table() { if (!looked) launch(ch_table_kernel, 4 * table_words(), dim3(lists), NT, table_args()); }
    int tiles() const { return (c->s.K + TILE - 1) / TILE; }
    int rows1 = 0; int most_rows() const { return rows1; }               // the most rows of a list that EMIT leaves: one a tile and class (or none) that is there
    // the weights of `all`: of `levels` levels' sums, then of the slots', or (`cols` columns) the first terms of these
    void weights(const torch::Tensor& theta, const std::vector<Sum>& all, size_t levels, int cols = 0, const CheckArgs* check = nullptr, bool looks = false) {
        const Shape& s = c->s; int rank = 1;
        for (size_t k = 0; k < (cols ? levels : all.size()); k++) rank = std::max(rank, all[k].R[0] + all[k].R[1]);                              // (of those that are made here: room for more keeps blocks from running side by side)
        WeightArgs a{}; a.theta = rd<float>(theta); a.W = W; a.U = U; a.D = D; a.L = L; a.part = part; a.P = before.begin<float>();
        a.K = s.K; a.nv = s.nv; a.BW = BW; a.BT = BT; a.cols = cols;
        if (!items.empty() && !logs.all.defined()) { logs.make((int64_t)tiles() * TILE * 64, theta.options().dtype(torch::kInt)); a.of = items[0]; a.logs = logs.begin<float>(); a.logged = tiles(); }
        for (size_t k = 0; k < all.size(); k += MOST_SUMS) {
            const int n = std::min<size_t>(all.size() - k, MOST_SUMS);
            std::copy(all.begin() + k, all.begin() + k + n, a.s);
            a.levels = std::min<int64_t>(std::max<int64_t>((int64_t)levels - (int64_t)k, 0), n);
            const int64_t slots = (int64_t)(n - a.levels) * BT, tiles = (int64_t)a.levels * BW + (cols ? 0 : slots * (s.K / 64)), blocks = tiles + a.logged + (cols ? slots : 0);
            TORCH_CHECK(blocks < (1ll << 31), "chain: too many samples");
            a.tiles = (int)tiles;
            const int room = cols ? std::max(weight_bytes(rank), 4 * first_words()) : weight_bytes(rank);
            if (check && !k) {                                           // (of more lists than the device has multiprocessors: what is done of them in a launch before it, each by one block)
                const bool first = check->lists > APART * c->sms, all = !items.empty(); const int lists = check->lists;
                if (first) { launch(ch_lists_kernel, 4 * order_words(s, true), dim3(lists + check->nodes), NT + 32, ListArgs{order_args(all), *check}); ordered = true; }
                const bool orders = !ordered && 4 * order_words(s, false) <= std::max(room, TOGETHER); looks = looks && !looked;
                const BeginArgs b{a, *check, orders ? order_args(all) : OrderArgs{}, looks ? table_args() : TableArgs{}, first ? 0 : lists, first ? 0 : check->nodes, orders ? lists : 0, looks ? lists : 0}; ordered = ordered || orders;
                launch(ch_begin_kernel, std::max({room, first ? 0 : check_bytes(s.V), orders ? 4 * order_words(s, false) : 0, looks ? 4 * table_words() : 0}), dim3(b.lists + b.nodes + b.orders + b.tables + blocks), NT, b);
            } else launch(ch_weights_kernel, room, dim3(blocks), NT, a);
            a.logged = 0;
        }
    }
    // A batch's slots (emit.cuh): their sums by class, unless they are made; `singles`: and, unless they are there, the weights themselves, which may be asked for later than the sums
    void emit(const torch::Tensor& theta, bool singles) {
        const bool sums = !sums_of.all.defined(); singles = singles && !holds_all();
        if (items.empty() || (!sums && !singles)) return;
        const Shape& s = c->s; EmitArgs e{}; e.K = s.K; e.nv = s.nv; e.tiles = tiles(); e.own = own; e.most = std::min(part_of.kinds + 1, TILE); e.all = most_rows();
        c10::cuda::CUDAGuard guard(theta.device()); const auto i32 = theta.options().dtype(torch::kInt);
        if (sums) { order(true); sums_of.make((int64_t)BT * s.nv * e.all * 64, i32); }
        if (singles) { single.make((int64_t)BT * s.nv * s.K * 64, i32); L = single.begin<float>(); }
        first_terms(theta);
        e.logs = logs.begin<float>(); e.P = before.begin<float>(); e.cols = e.P ? items[0].W[0] : 0; e.L = L; e.rows = sums_of.begin<float>(); e.records = records.begin<u16>();
        const int smem = 4 * emit_words(sums ? e.most : 0), blocks = smem <= TOGETHER ? 2 * c->sms : c->sms; auto* const kernel = !sums ? ch_emit_kernel<ALONE> : singles ? ch_emit_kernel<BOTH> : ch_emit_kernel<SUMS>;
        for (size_t k = 0; k < items.size(); k += MOST_SUMS) {
            e.vars = std::min<size_t>(items.size() - k, MOST_SUMS); std::copy(items.begin() + k, items.begin() + k + e.vars, e.s); e.items = e.vars * BT;
            e.step = std::min(e.items, std::max(1, blocks / e.tiles));   // (a block goes through every so many items)
            launch(kernel, smem, dim3(e.tiles * e.step), NE, e);
        }
        if (holds_all()) before = Piece();                               // (gone in the stream's order; else RATE has use for it)
        if (sums) { records = Piece(); recorded = false; }
    }
    // what the slots weigh of every move, or list of classes, that `told` says: T1 [samples][E1][64]; and together: Z
    void masses(const Shape& s, const u16* told, const torch::Tensor& eoff, int E1, float* T1) const {
        const int kinds = part_of.kinds, G = Chain::group(s, c->most, (int64_t)BT * s.nv <= c->sms / 2, kinds);
        launch(ch_masses_kernel, mass_bytes(s, G, kinds), dim3(64 / G, s.nv, BT), NT, MassArgs{s, L, part, Z, T1, book, told, rd<int>(eoff), sums_of.begin<float>(), E1, G, own, most_rows(), kinds});
        for (const Sum& x : sums) if (x.id < 0 && !x.norm) launch(ch_plain_kernel, 0, dim3(BT), NT, PlainArgs{Z, T1, rd<int>(eoff), E1, s.nv, -1 - x.id, s.moves});
    }
    // From here on the kernels have the part of the automaton that the slots lead to, and its moves' masses
    void tell_part(const torch::Tensor& theta) {
        begin(theta);
        if (holds == FEW) return;
        const Chain& h = *c; const Reached& r = part_of; const int NL = h.NL; const int64_t sets = lists / h.s.nv;
        holds = NOTHING; tables = beneath = above = Piece(); over = by = nullptr;                                                                     // (what was there goes first)
        s = part_shape(); E = s.nv * s.moves;
        const int64_t sizes[] = {LEVEL * NL, 2 * BF, lists * s.row(), lists * s.told() / 2, (lists * s.W * r.kinds + 3) / 4, sets * (h.s.nv + 2 + NL)}, under = (int64_t)BF * NL * s.W * 64;
        constexpr int PIECES = sizeof(sizes) / sizeof(sizes[0]); int64_t at[PIECES + 1] = {0}; for (int k = 0; k < PIECES; k++) at[k + 1] = at[k] + Piece::whole(sizes[k]);
        const int64_t say = at[PIECES]; const bool much = 4 * say > 65536;    // (much of it: from memory that the device reads itself, else the call may wait for all that the device has to do before)
        tables.make(say + Piece::whole((int64_t)BT * E * 64) + Piece::whole(under), theta.options().dtype(torch::kInt));
        const torch::Tensor pinned = much ? at::empty({say}, at::TensorOptions(at::kInt).pinned_memory(true)) : torch::Tensor();
        if (!much && (int64_t)words_.size() < say) words_.resize(say);
        int* const from = much ? pinned.data_ptr<int>() : words_.data(); int* const to = tables.take<int>(say);
        Level* const v = reinterpret_cast<Level*>(from); std::copy(h.lv.begin(), h.lv.end(), v);
        for (int l = 0; l < NL; l++) {
            v[l].move = std::max(v[l].var, 0) * s.moves; v[l].moves = s.moves;
            for (int64_t k = 0; k < sets; k++) { v[l].nc = std::max(v[l].nc, r.many(k, v[l].at)); v[l].n1 = std::max(v[l].n1, r.many(k, v[l].at + (v[l].var >= 0))); }
        }
        for (int64_t b = 0; b < BF; b++) { const int q = r.many(own ? b : 0, 0); const uint64_t on = q == 64 ? ~0ull : (1ull << q) - 1ull; from[at[1] + 2 * b] = (int)on; from[at[1] + 2 * b + 1] = (int)(on >> 32); }
        for (int64_t k = 0; k < lists; k++) r.tell(k, s.bits, from + at[2] + k * s.row(), reinterpret_cast<u16*>(from + at[3]) + k * s.told(), reinterpret_cast<int8_t*>(from + at[4]) + k * s.W * r.kinds);
        live = wide = 1;
        for (int64_t k = 0; k < sets; k++) {
            int* const m = from + at[5] + k * (h.s.nv + 2 + NL); int columns1 = 0, moves1 = 0;
            for (int t = 0; t <= h.s.nv; t++) m[t] = r.many(k, t);
            m[h.s.nv + 1] = own || begins.size() <= 1 ? r.begin(k) : -1;
            for (int l = 0; l < NL; l++) { m[h.s.nv + 2 + l] = columns1 | moves1 << 16; columns1 += m[v[l].at]; if (v[l].var >= 0) moves1 += reinterpret_cast<const u16*>(from + at[3])[(k * h.s.nv + v[l].var) * s.told()]; }
            wide = std::max(wide, columns1); live = std::max(live, moves1);
        }
        if (much) tables.all.narrow(0, 0, say).copy_(pinned, true); else send(to, from, say);
        lv = reinterpret_cast<const Level*>(to); ones = reinterpret_cast<const unsigned*>(to + at[1]); rows = to + at[2]; moves = reinterpret_cast<const u16*>(to + at[3]); next = reinterpret_cast<const signed char*>(to + at[4]); many = to + at[5];
        T = tables.take<float>((int64_t)BT * E * 64); F = tables.take<float>(under);
        masses(s, moves, torch::Tensor(), E, T);
        holds = FEW; low = NL;
    }
    // .. or all of a wide one: which of its sets of classes the slots have, and these's masses; which columns they lead every sample to from where its first tokens end (`mark`)
    void tell_sets(const torch::Tensor& theta, const std::vector<int>& x, std::vector<int2>& starts, const int2* seeds) {
        const Wide& w = *c->wide; const bool again = holds != SETS;
        if (again) {
            holds = NOTHING; tables = beneath = above = Piece(); over = by = nullptr; unmark();
            s = w.s; E = w.E; lv = reinterpret_cast<const Level*>(rd<int>(w.lv)); next = nullptr; ones = nullptr;
            every = (int64_t)BF * w.row.back() <= FEW_ROWS + (int64_t)FEW_EACH * (lists / s.nv) || 4ll * reach_words((int)(lists / s.nv)) > c->most;
            const int64_t r = lists * s.row(), m = lists * s.told(), t = (int64_t)BT * E * 64, under = every ? (int64_t)BF * w.row.back() * 64 : 0;
            tables.make(Piece::whole(r) + Piece::whole((m + 1) / 2) + Piece::whole(t) + Piece::whole(under), theta.options().dtype(torch::kInt));
            int* const rows1 = tables.take<int>(r); u16* const moves1 = tables.take<u16>(m); rows = rows1; moves = moves1; T = tables.take<float>(t); F = tables.take<float>(under);
            launch(ch_moves_kernel, 4 * moves_words(s), dim3(lists), NM, MovesArgs{s, rd<int>(w.eoff), rd<int>(w.cptr), rd<int>(w.clist), book, names, moves1, rows1, 0});
        }
        mark(x, starts, seeds);
        begin(theta);
        if (again) masses(s, moves, w.eoff, E, T);
        number_rows(theta);                                              // (the device makes the weights and the masses while the host waits for the columns' number)
        holds = SETS;
    }
    // What the sweeps of `prefix.cu` go by (`Sweep::by_slots`): of the sums' weights [samples][variables][64][64], what a node's come less [samples][variables][stride], the root's [samples][64]; what the slots weigh of the
    // `lists` under every latent [samples][variables][lists][64]; then of every slot and of all [samples][variables][slots][64], [samples][variables][64], log2; the slots' tokens (none: the slots are the tokens), and the table
    // to find a token's slot by (`slot_of`: the tokens, their slots)
    std::vector<torch::Tensor> for_sweeps(const torch::Tensor& theta, const Lists& of, int stride) {
        const Chain& h = *c; const Shape& s = of.s; const int64_t n = s.nv, E = n * of.count;
        c10::cuda::CUDAGuard guard(theta.device());
        begin(theta, true); table();
        std::vector<int> level;
        for (int t = 0, l = -1; t < n; l = h.level_of[t++]) { level.push_back(h.level_of[t]); level.push_back(h.level_of[t] > l + 1 ? l + 1 : -1); }
        const auto f = theta.options().dtype(torch::kFloat); const auto i32 = theta.options().dtype(torch::kInt);
        const torch::Tensor open = torch::empty({BW, n * 4096}, f), norm = torch::empty({BW, n * stride}, f), root = torch::empty({BW, 64}, f), weighed = torch::empty({BT, E * 64}, f), there = torch::empty({2 * n}, i32);
        send(there.data_ptr<int>(), level.data(), 2 * n);
        launch(ch_open_kernel, 0, dim3(n, BW), NT, OpenArgs{W, reinterpret_cast<const int2*>(rd<int>(there)), open.data_ptr<float>(), norm.data_ptr<float>(), root.data_ptr<float>(), BW, (int)n, stride});
        Piece work;                                                      // (of these launches alone: gone as this returns, in the stream's order)
        work.make(Piece::whole((lists * s.told() + 1) / 2) + Piece::whole(lists * s.row()), i32);
        u16* const moves1 = work.take<u16>(lists * s.told()); int* const rows1 = work.take<int>(lists * s.row());
        launch(ch_moves_kernel, 4 * moves_words(s), dim3(lists), NM, MovesArgs{s, rd<int>(of.eoff), rd<int>(of.cptr), rd<int>(of.clist), book, names, moves1, rows1, 1});
        masses(s, moves1, of.eoff, (int)E, weighed.data_ptr<float>());
        const auto part_at = [&](const torch::Tensor& all, const void* at, int64_t ints) { return all.narrow(0, reinterpret_cast<const int*>(at) - all.const_data_ptr<int>(), ints); };
        const int64_t hashed1 = lists * (HASH + WINDOW); const torch::Tensor& looked1 = looked_up.all.defined() ? looked_up.all : found.all;
        return {open, norm, root, weighed, part_at(items.empty() ? made.all : single.all, L, BT * n * s.K * 64).view(torch::kFloat), part_at(made.all, Z, BT * n * 64).view(torch::kFloat), ids, part_at(looked1, tokens, hashed1), part_at(looked1, spots, (hashed1 + 1) / 2)};
    }
    void forget() { begun = false; ends.clear(); unexpect(); holds = NOTHING; unmark(); made = tables = beneath = above = before = logs = records = sums_of = single = Piece(); recorded = false; over = by = F = L = nullptr; }

    // whether what is made serves a batch of these tokens [batch][variables]: they go on from those it was made after
    bool serves(const std::vector<int>& x) const {
        bool all = base.empty() || base.size() == x.size();
        for (size_t i = 0; all && i < base.size(); i++) all = base[i] < 0 || base[i] == x[i];
        return all;
    }
    // Under a wide automaton, which columns its slots lead every sample to, unless what is made serves: from where its first tokens end, `starts` [batch] ({boundary, column}, none: -1) on the host and room for as
    // many on the device; the second time from the first column of all, whatever comes later
    torch::Tensor reached;
    void mark(const std::vector<int>& x, std::vector<int2>& starts, const int2* seeds) {
        if (marked && serves(x)) return;
        const Chain& h = *c; const Wide& wide = *h.wide;
        const int sets = lists / s.nv, words = wide.word.back();
        if (every) {                                                     // (once: they serve whatever comes)
            marked = true; low = h.NL; held = (int64_t)BF * wide.row.back();
            most.assign(h.NL, 0);
            for (int l = 0; l < h.NL; l++) most[l] = wide.row[l + 1] - wide.row[l];
            return;
        }
        if (!places.all.defined()) {
            places.make(Piece::whole(2ll * sets * words) + Piece::whole(16ll * sets * words), h.token_class.options());
            marks = reinterpret_cast<int2*>(places.take<int>(2ll * sets * words)); columns = places.take<u16>(32ll * sets * words);
        }
        int from = s.nv - 1;
        if (marked) { for (size_t b = 0; b < starts.size(); b++) starts[b] = make_int2(0, column_of(b)); base.clear(); } else base = x;
        for (size_t b = 0; b < starts.size(); b++) {
            const int t = starts[b].x, q = starts[b].y;
            if (t < 0 || t >= s.nv || q < 0) { starts[b] = make_int2(-1, 0); continue; }         // (at the end there is one column)
            from = std::min(from, t); starts[b] = make_int2((own ? (int)b : 0) * words + wide.word[t] + (q >> 5), q & 31);
        }
        const auto stream = at::cuda::getCurrentCUDAStream();
        send(reinterpret_cast<int*>(const_cast<int2*>(seeds)), reinterpret_cast<const int*>(starts.data()), 2 * starts.size());          // (where the samples stand)
        reached = at::empty({sets * (s.nv + 1)}, at::TensorOptions(at::kInt).pinned_memory(true));
        ReachArgs a{s, marks, columns, reached.data_ptr<int>(), rows, rd<int>(wide.columns), reinterpret_cast<const unsigned*>(rd<int>(wide.steps)), reinterpret_cast<const int2*>(rd<int>(wide.bounds)), seeds, nullptr, nullptr, nullptr, words, wide.cols, sets, from, (int)starts.size(), 0};
        Piece work;                                                      // (of the launch alone)
        work.make(Piece::whole(2ll * sets * wide.cols) + Piece::whole((int64_t)sets * wide.pieces) + Piece::whole(sets), h.token_class.options());
        a.moves = reinterpret_cast<int2*>(work.take<int>(2ll * sets * wide.cols)); a.begins = work.take<int>((int64_t)sets * wide.pieces); a.totals = work.take<int>(sets); a.room = wide.pieces;
        launch_at_once(ch_reach_kernel, 4 * reach_words(sets), h.sms, NM, a);
        TORCH_CHECK(cudaEventRecord(h.counted, stream) == cudaSuccess, "chain: an event");
        marked = true; low = h.NL;
    }
    // room for a row each of them has at a level: how many they are the host waits for
    void number_rows(const torch::Tensor& theta) {
        if (!reached.defined()) return;
        const Chain& h = *c;
        const int n = s.nv + 1;
        std::vector<int> first(BF * (h.NL + 1));
        h.wait();
        const int* const found = reached.data_ptr<int>();
        int64_t rows = 0;
        most.assign(h.NL, 0);
        for (int b = 0; b < BF; b++) for (int l = 0; l <= h.NL; l++) {
            first[b * (h.NL + 1) + l] = (int)rows;
            if (l == h.NL) break;
            const int columns = found[(own ? b : 0) * n + h.at_[l]];
            most[l] = std::max(most[l], columns); rows += columns;
        }
        reached = torch::Tensor(); held = rows; above = Piece(); over = by = nullptr;
        TORCH_CHECK(rows < (1ll << 31), "chain: too many columns");
        beneath = Piece();                                               // (what was there goes first)
        beneath.make(Piece::whole(first.size()) + rows * 64, theta.options().dtype(torch::kInt));
        firsts = beneath.take<int>(first.size()); F = beneath.take<float>(rows * 64);
        send(firsts, first.data(), first.size());
    }
    // room for `over`, once strings are drawn by it: F is made again then, and `over` with it from then on, or beside it another
    void draws(const torch::Tensor& theta) {
        if (over) return;
        const bool apart = few && rises(false);
        const int64_t rows = few ? (int64_t)BF * c->NL * s.W : every ? (int64_t)BF * c->wide->row.back() : held;
        above.make((apart ? 2 : 1) * Piece::whole(rows * 64), theta.options().dtype(torch::kInt)); over = above.take<float>(rows * 64);
        if (apart) { by = above.take<float>(rows * 64); lowest = c->NL; } else low = c->NL;
    }
    int place(int l) const { return every ? c->wide->row[l] : c->wide->word[c->at_[l]]; }
    // whether UP makes F in place of SUFFIX: a warp a column; `strings`: and draws on the way
    bool rises(bool strings) {
        const auto fits = [&](bool all) { return 4 * up_words(s, c->NL, strings, live, wide, all) <= c->most; };
        inside = strings && UP_INSIDE && fits(true); return few && s.W <= UP_FROM && live < 32768 && fits(inside);
    }
    // F from level `lo` on, on from where it is made; of `strings`, that beside `over`. `told` goes by it
    // (up: in place of a launch of UP alone: what it is told, `live` of it if there is something to make)
    void reach(ChainArgs& told, int lo, bool strings, UpArgs* up = nullptr) {
        const bool apart = strings && by; int& low = apart ? lowest : this->low; told.F = apart ? by : F;
        if (lo >= low) return;
        ChainArgs A = told;
        if (few) {                                                       // (`A.blank`: the record of nothing)
            A.below = apart ? by : F; A.over = by && !apart ? nullptr : over; A.whole = 1; A.hi = low - 1; A.lo = low = lo;
            if (!A.over && rises(false)) {
                const UpArgs a{A, many, nullptr, nullptr, nullptr, 0, 0, live, wide, 0};
                if (up) *up = a; else launch(ch_up_kernel<false>, 4 * up_words(s, c->NL, false, live, wide, false), dim3(BF), NM, a);
            } else messages(ch_suffix_kernel, A, BF);
            return;
        }
        A.QS = column_stride(WARPS); A.parts = 1;                        // (every column of a boundary, a level a launch)
        for (; low > lo; low--) {
            const int l = low - 1; const bool under = l + 1 < c->NL;
            const WideArgs V{A, F, over, columns, l, c->var_of[l], c->levels[l].M, under, place(l), under ? place(l + 1) : 0, most[l]};
            launch(every ? ch_wide_kernel<true> : ch_wide_kernel<false>, 4 * wide_words(A.QS, s.W), dim3((most[l] + WARPS - 1) / WARPS, BF), NM, V);
        }
    }

    // The evidence of a batch (tokens [batch][variables], which are missing, on the host) and the positions asked for (a marginal: none);
    // candidates [batch, variables, k] or none -> (log2 p(evidence, constraint) [batch], the targets' natural logs [targets, V or k], the
    // targets' samples [targets])
    // Strings [batch * each][variables] (`Session::draw`), a row a sample: from the root, or from the target of the sample, its first missing position; to the last level that something is wanted at (`DrawArgs::rows`: here the first two); which
    // variables `x` (`DrawArgs::x`)
    struct Strings { std::vector<int4> rows; std::vector<int> x; int64_t each; uint64_t key; int64_t mask; int first, many; torch::Tensor out; };
    Answer query(const torch::Tensor& theta, const Host<int64_t>& data, const Host<bool>& missing, const Host<bool>& asked, torch::Tensor cand) { return query(theta, data.shape(0), data.data(), missing.data(), asked.size() ? asked.data() : nullptr, cand, nullptr); }
    // (ask: none for a marginal, or strings from the root alone)
    Answer query(const torch::Tensor& theta, const int64_t B, const int64_t* x, const bool* miss, const bool* ask, torch::Tensor cand, Strings* strings) {
        const Chain& h = *c; const int V = h.s.V, C = h.s.C;
        const int64_t n = h.s.nv; const int NL = h.NL;
        TORCH_CHECK(asked_of >= 0 && (few || h.wide), "chain: a question that is not its kernels'");
        c10::cuda::CUDAGuard guard(theta.device());
        const bool some = ask != nullptr;
        int64_t M = 0;
        for (int64_t i = 0; some && i < B * n; i++) M += ask[i];
        const int words = record_words(n, some ? NL : 0);
        const int64_t at = ((B + 1) * words + 3) & ~3ll;                 // (a record more: of nothing)
        const int64_t size = at + 4 * M + (few ? 0 : M * C);
        TORCH_CHECK((begins.size() <= 1 || (int64_t)begins.size() == B) && (at_columns.size() <= 1 || (int64_t)at_columns.size() == B), "chain: where the rows' strings begin");
        const bool rated = M && !strings && few && may_rate(B, miss, ask, cand);
        begin(theta, M && !strings && !rated);                           // (the tokens that are asked for, by their slots' own weights)
        if (rated) { first_terms(theta); rates_some = true; }
        struct Done { Session& s; ~Done() { s.through(); } } done{*this};
        int64_t observed = 0; for (int64_t i = 0; i < B * n; i++) observed += !miss[i];
        const bool looks = observed && !L; if ((observed && !looks) || (has(cand) && !rated)) table();                                                     // (.. and what is observed, if they are there: else by PREFIX itself, or by SEEN, token by token)
        if (few) tell_part(theta);                                       // (which has said what it had to by the time `words_` is written again)
        const int64_t room = ((size + 1) & ~1ll) + (looks ? 2 * observed : 0) + (looks || rated ? n * OWN : 0);                                              // (then where the samples stand, or their slots' first columns)
        words_.resize(room);
        int* const all = words_.data(); int* row = all + at;
        int* next = all + at + 4 * M;                                    // (wide: the column after a target by its token's class)
        std::vector<int> seen_tokens(B * n);
        std::vector<int2> starts(few ? 0 : B);                        // where a sample's first tokens end: the boundary, the column
        int need = NL;                                                   // the lowest level whose F is read
        bool below = false, along = true;                                // something observed past a sample's first target? All that is observed along its first tokens?
        int64_t upto = 0, ends1 = 0;                                     // past the last variable observed; or asked for
        for (int64_t b = 0; b < B; b++, x += n, miss += n, ask += some ? n : 0) {
            int* const r = all + b * words; int* const token = r + RECORD; int* const kind = token + n; int* const path = kind + n; int* const want = path + n + 1;
            int seen = -1, first = NL, last = -1, q = column_of(b), walk = 0, state = few ? 0 : at_states.empty() ? h.wide->automaton.start : at_states[at_states.size() > 1 ? b : 0];
            if (some) std::fill(want, want + NL, 0);
            path[0] = q;
            for (int64_t t = 0; t < n; t++) {
                token[t] = -1; kind[t] = 0; path[t + 1] = -2;
                if (!miss[t]) {
                    const int64_t v = x[t] < 0 ? x[t] + V : x[t];        // (a negative one counts from the end, as an index does)
                    if (v < 0 || v >= V) throw pybind11::index_error("Token " + std::to_string(x[t]) + " is not in the vocabulary of " + std::to_string(V) + " tokens.");
                    const int64_t list = (own ? b * n : 0) + t;
                    token[t] = v; kind[t] = few ? number(list, v) : h.kind[v]; seen = h.level_of[t]; upto = std::max(upto, t + 1);
                    if (path[t] >= 0) {
                        if (few) path[t + 1] = q = part_of.after(list, q, kind[t]);
                        else { state = h.wide->automaton.after(state, kind[t]); path[t + 1] = h.wide->automaton.column(t + 1, state); }
                    }
                }
                if (some && ask[t]) {
                    const int l = h.level_of[t];
                    first = std::min(first, l); last = l; want[l] = 1; ends1 = std::max(ends1, t + 1);
                    row[0] = b; row[1] = few && path[t] >= 0 ? l | (path[t] + 1) << 16 : l; row[2] = t; row += 4;
                    if (!few) {                                          // (its one column's)
                        std::fill(next, next + C, -1);
                        h.wide->automaton.each(state, t + 1, [&](int c, int q) { next[c] = q; });
                        next += C;
                    }
                }
            }
            if (!some) first = last = std::max(seen, 0);
            if (!few) { int t = 0; while (t < n && !miss[t]) t++; starts[b] = make_int2(t, path[t]); }
            for (int* i = row - 4; some && i >= all + at && i[0] == b; i -= 4) { i[3] = rated ? (int)((i - all - at) / 4) : seen; if (i[1] >> 16 && (i[1] & 0xffff) == last) i[1] |= NOTED; }
            while (walk < NL - 1 && (h.var_of[walk] < 0 || path[h.var_of[walk] + 1] >= -1)) walk++;                                                    // (the levels along the first tokens)
            int from = last < 0 ? NL + 1 : first + 1;                    // the first level whose `below`, or `over`, it reads
            if (strings) {
                int4& w = strings->rows[b];
                w.w = seen; w.z = path[h.at_[w.x]];
                if (w.z < 0) w.y = -1;                                   // (no string goes on)
                from = w.y < 0 ? NL + 1 : w.x;
            }
            r[SEEN] = seen; r[LAST] = last; r[FROM] = from; r[WALK] = walk; r[PARENT] = r[TOKENS] = 0;
            std::copy(token, token + n, seen_tokens.data() + b * n);
            if (from > NL) continue;
            need = std::min(need, std::max(seen + 1, from));
            below = below || seen >= from; along = along && seen <= walk;
        }
        int* const blank = all + B * words;
        std::fill(blank, all + at, 0);
        blank[SEEN] = -1; blank[WALK] = h.level_of[0];
        std::fill(blank + RECORD, blank + RECORD + n, -1); std::fill(blank + RECORD + 2 * n + 1, blank + RECORD + 3 * n + 1, -2);
        const auto f = theta.options().dtype(torch::kFloat);
        // what SCORES are told of the candidates
        ScoreArgs S{}; S.listed = 1; S.KC = h.s.K; const bool scored = some && !strings;
        if (scored && has(cand)) {
            if (cand.scalar_type() != torch::kInt && cand.scalar_type() != torch::kLong) cand = cand.to(torch::kInt);
            cand = cand.to(theta.device());
            S.cand = cand.scalar_type() == torch::kInt ? rd<int>(cand) : nullptr; S.wide = S.cand ? nullptr : reinterpret_cast<const long long*>(rd<int64_t>(cand));
            for (int d = 0; d < 3; d++) S.step[d] = cand.stride(d);
            S.KC = cand.size(2); S.listed = S.KC <= h.s.K && S.KC > h.s.K - 64;
        }
        S.tiles = rated ? this->tiles() : ((S.listed ? h.s.K : S.KC) + SC - 1) / SC;
        TORCH_CHECK(!scored || M * S.tiles < (1ll << 31), "chain: too many targets");
        // all of a question of few samples in one launch? With UP's blocks, if F is not there yet from the level that is read, and is UP's to make
        const bool more = few && need < low, up_s = more && (by || !over) && rises(false); const int64_t tiles = scored ? M * S.tiles : 0, ups = up_s ? BF : 0;
        // What the tokens weigh that PREFIX alone reads is for blocks of SEEN's beside it, where there is room, or of a few for itself; else for a launch of SEEN's before it
        const bool walks = !strings || M, makes = looks && walks && !below && along; if (walks) start = go_on(seen_tokens, all, words, B);
        const int read0 = walks ? start : -1, from1 = walks ? (int)(std::lower_bound(h.level_of.begin(), h.level_of.end(), start) - h.level_of.begin()) : 0;                                                                // (from where the walk goes on; its first variable)
        const auto fresh = [&](int64_t b, int64_t t) { return seen_tokens[b * n + t] >= 0 && h.level_of[t] >= read0; };
        const int64_t span = upto - from1; int64_t some1 = 0; if (makes) for (int64_t b = 0; b < B; b++) { int* const r = all + b * words; r[TOKENS] = (int)some1; for (int64_t t = from1; t < upto; t++) some1 += fresh(b, t); }
        Plan plan; const int room_for = std::min(QUESTION, h.sms), places = rated ? std::min(NM / NE, h.most / (4 * rate_words(s.W))) : NM / NT;
        const auto as_one = [&](int64_t tiles1) {                        // (or UP alone before it, where there is no room for both)
            if (few && !strings && !below) for (const int64_t ups1 : {ups, (int64_t)0}) for (const int64_t entries1 : {span > OWN_TOKENS ? some1 : (int64_t)0, (int64_t)0}) if (!plan.each) plan = Plan::make(ups1, B, tiles1, entries1, rated && tiles1 ? S.tiles : 0, rated && !tiles1 ? 1 : places, room_for);
        };
        if (!rated || !looks || makes) as_one(tiles);
        if (rated) as_one(0);                                            // (then RATE is after it)
        const bool one = plan.each, tiled = rated && one && plan.tiles, itself = makes && one && !plan.entries && span <= OWN_TOKENS, before1 = looks && !itself && !plan.entries; blocks = plan.blocks;
        // Behind the targets: what the sums that these need, or RATE's tiles, have of their own, from PREFIX's first variable on; and what is observed, {where, token}, for SEEN -- its launches take so many variables each
        const int64_t owns_at = (size + 1) & ~1ll, owns = std::max<int64_t>(0, std::max(itself || plan.entries ? upto : 0, tiled ? ends1 : 0) - from1), entries_at = owns_at + owns * OWN; std::vector<int64_t> ends_of;
        for (int64_t k = 0; k < owns; k++) { const Own y = Own::of(items[from1 + k]); std::memcpy(all + owns_at + k * OWN, &y, sizeof(y)); }
        int2* const entries = reinterpret_cast<int2*>(all + entries_at); int2* entry = entries;
        if (plan.entries || before1) for (int64_t from = plan.entries ? from1 : 0, each = plan.entries ? n : MOST_SUMS; from < n; from += each) {
            for (int64_t b = 0; b < B; b++) for (int64_t t = from; t < std::min(from + each, n); t++) if (fresh(b, t)) *entry++ = make_int2((int)(b * n + t), seen_tokens[b * n + t]);
            ends_of.push_back(entry - entries);
        }
        const int64_t sent = entry > entries ? entries_at + 2 * (entry - entries) : owns ? entries_at : size, hold = tiled ? TOLD1 : TOLD;
        const bool there = !one || before1 || (more && !up_s), apart = one && (there || sent > hold) && sent - at <= hold;                   // (there: whether others read it than that launch; apart: this has the records brought, the rest told)
        const torch::Tensor dev = one && !there && sent <= hold ? torch::Tensor() : torch::empty({room + (few ? 0 : 2 * std::max<int64_t>(B, lists / n))}, theta.options().dtype(torch::kInt));
        if (!few) {
            tell_sets(theta, seen_tokens, starts, reinterpret_cast<const int2*>(rd<int>(dev) + room));
            for (int64_t k = 0; k < M; k++) { int* const i = all + at + 4 * k; i[3] = i[1] + 1 < NL ? place(i[1] + 1) : -1; }           // (where F has what is under a target)
        }
        if (strings) draws(theta);
        if (has(dev)) send(dev.data_ptr<int>(), all, apart && !before1 ? at : sent);
        ChainArgs A = args(); Piece weighed;                             // (of the query alone)
        float* seen1 = nullptr; int* slot1 = nullptr;
        if (before1) { weighed.make(Piece::whole(B * n * 64) + Piece::whole(B * n), theta.options().dtype(torch::kInt)); A.seen = seen1 = weighed.take<float>(B * n * 64); A.slot = slot1 = weighed.take<int>(B * n); }
        for (size_t k = 0; before1 && k < ends_of.size(); k++) {
            const int64_t first = k ? ends_of[k - 1] : 0; if (ends_of[k] == first) continue;
            SeenArgs g{}; g.logs = logs.begin<float>(); g.P = before.begin<float>(); g.cols = g.P ? items[0].W[0] : 0; g.ids = rd<int>(ids); g.to = seen1; g.slot = slot1; g.K = h.s.K; g.nv = (int)n; g.own = own; g.apart = BT > 1; g.from = (int)k * MOST_SUMS;
            std::copy(items.begin() + g.from, items.begin() + std::min<size_t>(g.from + MOST_SUMS, items.size()), g.s); g.of = reinterpret_cast<const int2*>(rd<int>(dev) + entries_at) + first;
            launch(ch_seen_kernel, 0, dim3(ends_of[k] - first), 64, g);
        }
        A.ask = rd<int>(dev); A.words = words; A.blank = B; UpArgs up{};
        reach(A, need, strings, plan.ups ? &up : nullptr);                                                                                 // (SUFFIX reads the records there)
        torch::Tensor total = torch::empty({2, B}, f), q; const torch::Tensor said = total.select(0, 1);
        const int64_t columns = B * NL * A.outs * 64, heads = B * NL * (A.outs + 1);
        Piece work;                                                      // (of the query alone: freed as it returns, in the stream's order)
        if (below || (some && !tiled)) work.make((below ? strings ? 2 * columns : columns : 0) + (some ? columns + Piece::whole(heads) : 0), f.dtype(torch::kInt));
        if (below) { A.below = work.take<float>(columns); A.over = strings ? work.take<float>(columns) : nullptr; messages(ch_suffix_kernel, A, B); }
        A.total = total.data_ptr<float>(); A.said = A.total + B;
        if (some && !tiled) { A.out = work.take<float>(columns); A.head = work.take<int>(heads); }
        if (walks) {                                                     // (strings all from the root need none)
            torch::Tensor& to = outsides[side ^ 1];
            if (!has(to) || to.size(0) < B) to = torch::empty({B, 64}, f);
            A.start = start; A.from = from1; A.kept = start < 0 ? nullptr : rd<float>(outsides[side]); A.keep = to.data_ptr<float>(); side ^= 1;
            if (!one) messages(few ? ch_prefix_kernel<false> : ch_prefix_kernel<true>, A, B);
            ends.resize(B); for (int64_t b = 0; b < B; b++) { const int* const r = all + b * words; ends[b] = r[LAST] < 0 ? -1 : std::min(r[LAST], r[WALK]); }
            walked = std::move(seen_tokens);
        }
        if (strings) walk(A, *strings, theta);
        if (strings || (!some && !one)) return {said};
        S.c = A; S.book = book; S.names = names; S.token_class = rd<int>(h.token_class);
        if (scored) { q = S.cand || S.wide ? torch::empty({M, S.KC}, f) : torch::full({M, V}, NEG, f); S.q = q.data_ptr<float>(); }
        const int64_t width = has(cand) ? S.KC : V;
        if (!one) {
            if (rated) { rate(theta, A, all + at, M, S.q, width, !has(cand)); return {said, q, dev, at, M}; }
            S.rows = rd<int>(dev) + at; S.next = S.rows + 4 * M;
            launch(few ? ch_scores_kernel<false> : ch_scores_kernel<true>, 0, dim3(tiles), NT, S);
            return {said, q, dev, at, M};
        }
        const bool parts = 4 * message_words(A.s, A.QS, NL, words, true) <= h.most; const int room1 = std::max(plan.ups ? up_words(s, NL, false, live, wide, false) : 0, message_words(A.s, A.QS, NL, words, parts));
        const int64_t notes = (int64_t)(2 + NOTE) * h.sms; int* const word = h.turns.next(notes + 2ll * SAID * plan.entries, theta.options());
        const Asked asked1{up, plan, items.empty() ? Slots{} : slots(), word, rd<int>(dev), reinterpret_cast<long long*>(word + 2 * h.sms), plan.entries ? reinterpret_cast<long long*>(word + notes) : nullptr, h.turns.turn, (int)B, (int)at, apart, (int)(owns_at - at), (int)(entries_at - at), itself ? (int)upto : 0};
        const auto go = [&](auto* kernel, auto& Q, ChainArgs& c1, int words1) {
            c1.parts = parts; Q.q = asked1; if (apart || !has(dev)) std::copy(all + (apart ? at : 0), all + sent, Q.told);
            launch_at_once(kernel, 4 * words1, blocks, NM, Q);
        };
        if (tiled) { RatedArgs Q; Q.c = A; Q.r = rates(S.q, width, !has(cand)); go(ch_rated_kernel, Q, Q.c, std::max(room1, plan.each * rate_words(s.W))); } else { QuestionArgs Q; Q.s = S; go(ch_question_kernel, Q, Q.s.c, room1); }
        if (rated && !tiled) rate(theta, A, all + at, M, S.q, width, !has(cand));
        Answer a{said, q}; for (int64_t k = 0; k < M; k++) a.samples.push_back(all[at + 4 * k]);
        return a;
    }
    // A question of tensors on the host as `front.cpp` makes them, tokens int64, what is missing and (none: a marginal) what is asked for bool, [rows][variables] each: (the log of p(evidence, constraint) of every row [rows, 1], or if it is
    // `wanted` of every target; the targets' rows); or none: the slots lead to more than `limit` columns, nothing is asked for, or something that is not missing, or it comes in another form
    pybind11::object ask(const torch::Tensor& theta, const torch::Tensor& data, const torch::Tensor& missing, const std::optional<torch::Tensor>& asked, const std::optional<torch::Tensor>& cand, bool wanted, int limit) {
        if (!is_few(limit)) return pybind11::none();
        early = {}; nought = torch::Tensor(); Answer a;                 // (what was begun and not taken)
        if (!answers(theta, data, missing, asked, cand, a)) return pybind11::none();
        if (!asked) return pybind11::make_tuple(a.said.unsqueeze(1), pybind11::none());
        return pybind11::make_tuple(!wanted ? pybind11::none() : pybind11::cast(a.totals()), a.q);
    }
    static bool of_nothing(const torch::Tensor& missing) { const bool* const miss = missing.const_data_ptr<bool>(); return std::all_of(miss, miss + missing.numel(), [](bool x) { return x; }); }
    // .. where the slots lead to few columns; false: it is none for `query`
    bool answers(const torch::Tensor& theta, const torch::Tensor& data, const torch::Tensor& missing, const std::optional<torch::Tensor>& asked, const std::optional<torch::Tensor>& cand, Answer& a) {
        const int64_t n = c->s.nv, B = data.dim() == 2 ? data.size(0) : 0; int64_t M = 0; bool one_each = true;
        if (!B || !on_host(data, at::kLong, B) || !on_host(missing, at::kBool, B) || (asked && !on_host(*asked, at::kBool, B)) || (cand && !cand->numel())) return false;
        const bool* const miss = missing.const_data_ptr<bool>(); const bool* const want = asked ? asked->const_data_ptr<bool>() : nullptr;
        for (int64_t b = 0; want && b < B; b++) { int k = 0; for (int64_t t = 0; t < n; t++) { if (want[b * n + t] && !miss[b * n + t]) return false; k += want[b * n + t]; } M += k; one_each = one_each && k == 1; }
        if (want && !M) return false;
        a = query(theta, B, data.const_data_ptr<int64_t>(), miss, want, cand ? *cand : torch::Tensor(), nullptr); a.one_each = one_each;
        return true;
    }
    // the slots that `p` says: a batch's by the rows of sums, else by the weights, as they lie or turned round
    void draw_slots(Picks& p, const torch::Tensor& theta) const {
        const Chain& h = *c; const int64_t warps = (int64_t)p.strings * p.many; if (!warps) return;
        p.warps = (int)std::clamp<int64_t>((warps + h.sms - 1) / h.sms, 1, NT / 32); const dim3 grid((warps + p.warps - 1) / p.warps); const int threads = 32 * p.warps;
        if (p.turned || items.empty()) { launch(p.turned ? ch_draw_slots_kernel<true> : ch_draw_slots_kernel<false>, 0, grid, threads, p); return; }
        RowPicks r{}; r.p = p; r.logs = logs.begin<float>(); r.rows = sums_of.begin<float>(); r.ids = rd<int>(ids); r.all = most_rows();
        for (int from = p.first, end = p.first + p.many; from < end; from += MOST_SUMS) {
            r.from = from; r.p.first = from; r.p.many = std::min(end - from, MOST_SUMS); std::copy(items.begin() + from, items.begin() + from + r.p.many, r.s);
            const int64_t warps = (int64_t)p.strings * r.p.many; launch(ch_draw_rows_kernel, 0, dim3((warps + p.warps - 1) / p.warps), threads, r);
        }
    }
    void walk(ChainArgs A, Strings& w, const torch::Tensor& theta) {
        const Chain& h = *c; const int NL = h.NL; const int64_t B = w.rows.size(), n = h.s.nv, strings = B * w.each, ints = 4 * B + B * (NL + 2) + B * n, at = (ints + 1) & ~1ll;
        std::vector<int> all(ints, -2); std::memcpy(all.data(), w.rows.data(), sizeof(int4) * B); int* const what = all.data() + 4 * B;
        for (int64_t b = 0; b < B; b++) for (int64_t t = 0; t < n; t++) { const int v = w.x[b * n + t]; what[b * (NL + 2) + h.level_of[t]] = v < 0 ? -1 : few ? std::max(number((own ? b * n : 0) + t, v), 0) : h.kind[v]; }                     // (a token that no slot has: no string goes on)
        std::copy(w.x.begin(), w.x.end(), what + B * (NL + 2));
        const int64_t K = h.s.K, sets = own || BT > 1 ? B : 1;           // the rows whose slots, or their weights, are their own
        const bool turn = strings >= TURN * sets && w.many; const auto options = theta.options();
        if (turn) { emit(theta, true); A.L = L; }
        const int64_t picks = (at + 2 * strings * n + 3) & ~3ll;
        const torch::Tensor block = torch::empty({picks + (turn ? sets * n * 64 * K : 0)}, options.dtype(torch::kInt)); int* const d = block.data_ptr<int>();
        TORCH_CHECK(cudaMemcpyAsync(d, all.data(), 4 * ints, cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream()) == cudaSuccess, "chain: a draw's rows");             // (from ordinary memory: as it is at the call)
        w.out = torch::empty({strings, n}, options.dtype(torch::kLong));
        auto spread = [&](int64_t warps) { return (int)std::clamp<int64_t>((warps + h.sms - 1) / h.sms, 1, NT / 32); };        // warps a CTA: as few as there is room for (what one core loads takes turns)
        const DrawArgs a{A, over, A.over, book, moves, names, reinterpret_cast<const int4*>(d), d + 4 * B, d + 4 * B + B * (NL + 2), reinterpret_cast<int2*>(d + at), reinterpret_cast<long long*>(w.out.data_ptr<int64_t>()), w.key, w.mask,
                         (int)strings, (int)w.each, spread(strings)};
        Picks p{A.s, L, Z, T, book, moves, names, a.x, a.picked, a.out, turn ? reinterpret_cast<float*>(d + picks) : nullptr, w.key, E, A.sT, own, sets > 1, (int)strings, (int)w.each, w.first, w.many, 0, 0};
        if (turn) launch(ch_turn_kernel, 0, dim3(K / 64, w.many, sets), NT, p);
        launch(few ? ch_draw_kernel<false> : ch_draw_kernel<true>, 0, dim3((strings + a.warps - 1) / a.warps), 32 * a.warps, a);
        draw_slots(p, theta);
    }
    // `each` strings of every row of the evidence [rows * each][variables]: its missing variables that are `wanted` drawn together given what it observes and the constraint, the others summed over and `mask`; a row that no string goes on
    // from is as it was given. Under a wide automaton rows whose first missing position has nothing observed behind it
    torch::Tensor draw(const torch::Tensor& theta, const Host<int64_t>& data, const Host<bool>& missing, const Host<bool>& wanted, int64_t each, uint64_t key, int64_t mask) { return draw(theta, data.shape(0), data.data(), missing.data(), wanted.data(), each, key, mask); }
    // .. of tensors on the host as `ask`'s; or none, as there, or where nothing is wanted
    pybind11::object strings(const torch::Tensor& theta, const torch::Tensor& data, const torch::Tensor& missing, const std::optional<torch::Tensor>& wanted, int64_t each, uint64_t key, int64_t mask, int limit) {
        const int64_t n = c->s.nv, B = data.dim() == 2 ? data.size(0) : 0; const Draw by{key, mask}; const std::optional<Draw> next = std::exchange(foretold, std::nullopt); const Strung had = std::exchange(strung, {});
        if (!B || !each || !on_host(data, at::kLong, B) || !on_host(missing, at::kBool, B) || (wanted && !on_host(*wanted, at::kBool, B)) || !is_few(limit)) return pybind11::none();
        const bool* const miss = missing.const_data_ptr<bool>(); const bool* const want = wanted ? wanted->const_data_ptr<bool>() : miss; bool any = false;
        if (each == 1 && (!wanted || wanted->is_same(missing))) {        // (perhaps what was begun)
            const bool nothing = of_nothing(missing); if (nothing && next && *next == by) c->followed = true;
            if (has(had.out) && had.by == by && had.out.size(0) == B && (had.data.defined() ? had.data.is_same(data) && had.missing.is_same(missing) : nothing)) return pybind11::cast(had.out);
        }
        for (int64_t i = 0; i < B * n; i++) any = any || (miss[i] && want[i]);
        return any ? pybind11::cast(draw(theta, B, data.const_data_ptr<int64_t>(), miss, want, each, key, mask)) : pybind11::none();
    }
    // F from its first level on, as UP makes it; with it, if they are wanted, what all strings of a sample weigh together (`total` [2][samples]: log2, and the natural log), and a string of every sample, all of it drawn `by` a key
    // (`out`). False: it is not UP's to make, or the samples are not the rows
    bool rise(const torch::Tensor& theta, int64_t B, const std::optional<Draw>& by, torch::Tensor* total, torch::Tensor& out) {
        if (!few || BF != B || (!own && begins.size() > 1)) return false;                                                                    // (rows that share the slots and begin at states of their own)
        c10::cuda::CUDAGuard guard(theta.device());
        tell_part(theta);
        if (!rises(by.has_value())) return false;
        through();
        const Chain& h = *c; const int64_t n = h.s.nv; low = 0;
        ChainArgs A = args(); A.below = F; A.whole = 1; A.hi = h.NL - 1; A.lo = 0;
        if (total) { *total = torch::empty({2, B}, theta.options().dtype(torch::kFloat)); A.total = total->data_ptr<float>(); A.said = A.total + B; }
        if (!by) { launch(ch_up_kernel<false>, 4 * up_words(s, h.NL, false, live, wide, false), dim3(B), NM, UpArgs{A, many, nullptr, nullptr, nullptr, 0, 0, live, wide, 0}); return true; }
        const int64_t kept = Piece::whole(2 * B * n); const torch::Tensor picked = torch::empty({kept + (inside ? 0 : B * wide * 64)}, theta.options().dtype(torch::kInt)); out = torch::empty({B, n}, theta.options().dtype(torch::kLong));
        int2* const at = reinterpret_cast<int2*>(const_cast<int*>(rd<int>(picked))); long long* const to = reinterpret_cast<long long*>(out.data_ptr<int64_t>());
        launch(ch_up_kernel<true>, 4 * up_words(s, h.NL, true, live, wide, inside), dim3(B), NM, UpArgs{A, many, reinterpret_cast<float*>(at) + kept, at, to, by->key, by->mask, live, wide, inside});
        Picks p{A.s, L, Z, T, book, moves, names, nullptr, at, to, nullptr, by->key, E, A.sT, own, 0, (int)B, 1, 0, (int)n, 0, 1};
        draw_slots(p, theta);
        return true;
    }
    torch::Tensor draw(const torch::Tensor& theta, const int64_t B, const int64_t* const x, const bool* const miss, const bool* const wants, int64_t each, uint64_t key, int64_t mask) {
        const int64_t n = c->s.nv;
        if (each == 1 && BF == B && std::all_of(miss, miss + B * n, [](bool x) { return x; }) && std::all_of(wants, wants + B * n, [](bool x) { return x; })) {
            torch::Tensor out; if (rise(theta, B, Draw{key, mask}, nullptr, out)) return out;
        }
        Strings w{std::vector<int4>(B, make_int4(0, -1, 0, -1)), std::vector<int>(B * n), each, key, mask, (int)n, 0, {}}; std::vector<uint8_t> asked(B * n, 0); bool* const ask = reinterpret_cast<bool*>(asked.data()); int last = -1;
        for (int64_t b = 0; b < B; b++) {
            int first = -1, end = -1;
            for (int64_t t = 0; t < n; t++) {
                const int64_t v = x[b * n + t]; const bool on = miss[b * n + t] && wants[b * n + t];
                w.x[b * n + t] = miss[b * n + t] ? on ? -2 : -1 : (int)(v < 0 ? v + c->s.V : v);
                if (miss[b * n + t] && first < 0) first = t;
                if (on) { end = t; w.first = std::min(w.first, (int)t); last = std::max(last, (int)t); }
            }
            if (end < 0) continue;
            ask[b * n + first] = first > 0; w.rows[b] = make_int4(first ? c->level_of[first] : 0, c->level_of[end], 0, -1);                    // (its first tokens are given, or it starts at the root)
        }
        w.many = std::max(last - w.first + 1, 0);
        query(theta, B, x, miss, ask, torch::Tensor(), &w);
        return w.out;
    }
};

// A session on `given` (a place: its tensors) and the slots' tokens [1 or batch, variables, slots] (none: the slots are the tokens), or none
// where the kernels cannot read them: other shapes, types or layouts, tokens that are not distinct ones of the vocabulary, input nodes `probs`
// that are not certain of their own numbers
std::shared_ptr<Session> Chain::open(Given given, torch::Tensor tokens, const torch::Tensor& probs, const torch::Tensor& theta, bool known, bool singles, bool observes) const {
    auto o = std::make_shared<Session>();
    o->c = shared_from_this(); o->given = std::move(given);
    std::vector<const Given::Entry*> of(places, nullptr);
    for (const Given::Entry& e : o->given.of) { if (e.place < 0 || e.place >= places || of[e.place] || !e.many) return nullptr; of[e.place] = &e; }
    for (const auto& x : o->given.all) { if (x.dim() < 2) return nullptr; o->batch = std::max(o->batch, x.size(0)); }
    o->sums.resize(levels.size() + tables.size());
    for (size_t k = 0; k < o->sums.size(); k++) {
        const bool level = k < levels.size();
        const Spec& spec = level ? levels[k] : tables[k - levels.size()];
        const Given::Entry* const e = of[spec.place];
        if (!sum(spec, e ? o->given.all.data() + e->first : nullptr, e ? e->many : 0, o->batch, o->sums[k])) return nullptr;
        o->sums[k].id = level ? (int)k : -1 - (int)(k - levels.size());
    }
    const auto dev = token_class.device();
    if (probs.scalar_type() != torch::kFloat || probs.device() != dev) return nullptr;
    c10::cuda::CUDAGuard guard(dev);
    if (has(tokens)) {
        if (tokens.dim() != 3 || tokens.size(1) != s.nv || tokens.size(2) != given_K || tokens.device() != dev || (tokens.scalar_type() != torch::kInt && tokens.scalar_type() != torch::kLong) ||
            (tokens.size(0) != 1 && tokens.size(0) != o->batch && o->batch != 1)) return nullptr;
        o->given_ids = tokens; tokens = tokens.to(torch::kInt);
        o->ids = (s.K == given_K ? tokens : at::constant_pad_nd(tokens, {0, s.K - given_K}, -1)).contiguous();
        o->own = tokens.size(0) > 1; o->lists = tokens.size(0) * s.nv;
    } else { if (s.V != given_K) return nullptr; o->lists = s.nv; }
    o->count(); o->low = NL; o->begins.assign(1, rows->initial);
    const int64_t n = o->lists;
    const bool looks = o->items.empty() && (singles || observes);        // (whether it looks tokens up, now or soon)
    o->found.make(Piece::whole((n * s.book() + 1) / 2) + Piece::whole(n * 2 * s.K) + (looks ? Session::table_room(n) : 0), token_class.options());
    o->book = o->found.take<u16>(n * s.book()); o->names = o->found.take<int>(n * 2 * s.K); if (looks) o->place_table(o->found);
    const int64_t nodes = known ? 0 : (leaf.numel() + NODES - 1) / NODES;
    o->say = std::exchange(said, {}); o->say.next(n * list_words(s.C) + nodes);                                                    // (another session, until this one is settled, has its own)
    const CheckArgs a{rd<int>(o->ids), rd<float>(probs), rd<int>(leaf), rd<int>(token_class), reinterpret_cast<unsigned long long*>(o->say.words.data_ptr<int64_t>()), o->say.turn, !o->items.empty(), s.K, s.V, given_K, (int)n, s.C,
                      (int)nodes, (int)leaf.numel()};
    bool room = true;
    try { o->weigh(theta, &a, looks); } catch (const c10::OutOfMemoryError&) { o->forget(); room = false; }                                      // (the first question makes them, or says so)
    if (!room) launch(ch_check_kernel, check_bytes(s.V), dim3(n + nodes), NT, a);
    o->settled = false;
    o->order(room && !o->items.empty());
    return o;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    namespace py = pybind11;
    m.attr("COLUMNS") = (int)QW;
    m.def("fits", &Chain::fits);
    m.def("few", [](int rows, int each) { const auto was = std::make_pair(FEW_ROWS, FEW_EACH); FEW_ROWS = rows; FEW_EACH = each; return was; });         // (for the tests: fewer, or more)
    m.def("up_inside", [](bool may) { const bool was = UP_INSIDE; UP_INSIDE = may; return was; });
    m.def("up_to", [](int columns) { const int was = UP_FROM; UP_FROM = std::min(columns, WARPS); return was; });
    m.def("vectors", &pyjuice_reached::vectors);                             // (whether the host searches by vectors; from here on)
    m.def("emit_from", [](int samples) { const int was = EMIT_FROM; EMIT_FROM = samples; return was; });
    m.def("question_to", [](int blocks) { const int was = QUESTION; QUESTION = blocks; return was; });
    m.def("turn_from", [](int64_t strings) { const int64_t was = TURN; TURN = strings; return was; });
    py::class_<Spec>(m, "Sum").def(py::init([](torch::Tensor first, bool quads, int block, int ch_block, std::vector<std::tuple<int, int, torch::Tensor>> terms, bool prior, int M, int N, int place) { return Spec{first, quads, block, ch_block, terms, prior, M, N, place}; }));
    py::class_<StateRows, std::shared_ptr<StateRows>>(m, "StateRows").def(py::init<std::vector<torch::Tensor>, int64_t, int64_t, torch::Tensor, int, int>());
    py::class_<Session, std::shared_ptr<Session>>(m, "Session").def("begin", &Session::begin).def("begin_at", &Session::begin_at).def("begin_in", &Session::begin_in).def("is_few", &Session::is_few)
        // next: what comes after it ("": not known), a question of `ask`'s, strings of `strings`' or what all strings weigh together, each with what it takes
        .def("settle", [](Session& s, const torch::Tensor& theta, const Session::Host<int64_t>& states, int limit, bool singles, const std::string& next, const torch::Tensor& data, const torch::Tensor& missing,
                          const std::optional<torch::Tensor>& asked, const std::optional<torch::Tensor>& cand, bool nothing, uint64_t key, int64_t mask) {
            if (!s.settle(theta, states, limit, singles && !(next == "ask" && asked && s.soon_rated(missing, *asked, cand)))) return false;
            if (next == "ask") s.expect(theta, data, missing, asked, cand); else if (next == "strings") s.expect_strings(theta, data, missing, nothing, key, mask); else if (next == "total") s.expect_total(theta, data, key);
            return true;
        })
        .def("query", [](Session& s, const torch::Tensor& theta, const Session::Host<int64_t>& data, const Session::Host<bool>& missing, const Session::Host<bool>& asked, torch::Tensor cand) { const auto a = s.query(theta, data, missing, asked, cand); return std::make_tuple(a.said, a.q, a.which()); })
        .def("begun_answer", &Session::begun_answer).def("ask", &Session::ask).def("strings", &Session::strings)
        .def("draw", [](Session& s, const torch::Tensor& theta, const Session::Host<int64_t>& data, const Session::Host<bool>& missing, const Session::Host<bool>& wanted, int64_t each, uint64_t key, int64_t mask) { return s.draw(theta, data, missing, wanted, each, key, mask); }).def("forget", &Session::forget).def("for_sweeps", &Session::for_sweeps)
        // what was begun, and not yet asked for: an answer, strings, what all strings weigh together
        .def_property_readonly("begun", [](const Session& s) { return std::map<std::string, bool>{{"answer", has(s.early.data)}, {"strings", has(s.strung.out)}, {"total", s.nought.defined()}}; })
        .def_readonly("blocks", &Session::blocks)                        // (of the last question's launch, if it was one; 0: else)
        .def_readonly("start", &Session::start)                          // (the level that the last question's walk along its first tokens went on from; -1: from the root)
        // of the slots: their weights [samples][variables][slots][64] (None: no question has asked for single ones), their sums [samples][variables][64], the live moves' masses [samples][moves][64], and the lists' rows
        .def("weighed", [](const Session& o) {
            const auto part = [](const Piece& p, const void* at, int64_t n) { return p.all.narrow(0, reinterpret_cast<const int*>(at) - p.all.const_data_ptr<int>(), n); }; const int64_t n = (int64_t)o.BT * o.c->s.nv, K = o.c->s.K;
            return std::vector<torch::Tensor>{o.L ? part(o.items.empty() ? o.made : o.single, o.L, n * K * 64).view(torch::kFloat).view({o.BT, o.c->s.nv, K, 64}) : torch::Tensor(), part(o.made, o.Z, n * 64).view(torch::kFloat).view({o.BT, o.c->s.nv, 64}),
                part(o.tables, o.T, (int64_t)o.BT * o.E * 64).view(torch::kFloat).view({o.BT, o.c->s.nv, o.s.moves, 64}), part(o.tables, o.rows, o.lists * o.s.row()).view({o.lists, o.s.row()})};
        })
        .def_property_readonly("rises", [](Session& s) { return s.rises(true); })                                                     // (whether UP makes F, and draws a string a sample on the way)
        .def_property_readonly("together", [](const Session& s) { return !s.items.empty(); })                                            // (whether EMIT goes through the slots)
        .def_property_readonly("holds_all", &Session::holds_all)         // (whether it has done with the sums' tensors: else a later question may read them again)
        .def_readonly("rows", &Session::held)                            // (of what stands below the columns of a wide automaton)
        // of the part of the automaton that the slots lead to: the most columns of a boundary (-1: too many); how many each has, a sample's boundaries together, and every row's first one (-1: none)
        .def_property_readonly("columns", [](const Session& s) { return s.few ? s.part_of.W : -1; }).def("part", [](const Session& s) { return s.part_of.found(); })
        .def_property_readonly("batch", [](const Session& s) { return std::max<int64_t>(s.batch, s.own ? s.lists / s.c->s.nv : 1); });
    py::class_<Lists, std::shared_ptr<Lists>>(m, "Lists").def_readonly("count", &Lists::count);
    py::class_<Chain, std::shared_ptr<Chain>>(m, "Chain")
        .def(py::init([](std::vector<Spec> levels, std::vector<Spec> tables, torch::Tensor lv, torch::Tensor leaf, torch::Tensor kind, std::shared_ptr<StateRows> rows, torch::Tensor token_class, int K) {
            auto c = std::make_shared<Chain>();
            c->levels = std::move(levels); c->tables = std::move(tables); c->NL = c->levels.size(); c->given_K = K; c->rows = std::move(rows); c->finder.rows = std::make_shared<RowsOf>(c->rows);
            const int V = token_class.numel(); c->s = Shape{(K + 63) / 64 * 64, V, c->rows->classes, 0, (int)c->tables.size(), 0, 0, 0};
            for (const auto* g : {&c->levels, &c->tables}) for (const Spec& x : *g) c->places = std::max(c->places, x.place + 1);
            const auto dev = c->levels[0].first.device();
            TORCH_CHECK(token_class.device() == dev && token_class.scalar_type() == torch::kInt && token_class.is_contiguous() && kind.numel() == V && kind.scalar_type() == torch::kInt && kind.device().is_cpu(), "chain: the tokens' classes");
            lv = lv.contiguous(); kind = kind.contiguous();
            TORCH_CHECK(lv.numel() == (int64_t)LEVEL * c->NL && lv.scalar_type() == torch::kInt && lv.device().is_cpu(), "chain: its levels");
            c->lv.resize(c->NL); std::memcpy(c->lv.data(), lv.const_data_ptr<int>(), sizeof(Level) * c->NL);
            for (int l = 0; l < c->NL; l++) { c->var_of.push_back(c->lv[l].var); c->at_.push_back(c->lv[l].at); if (c->lv[l].var >= 0) c->level_of.push_back(l); }
            c->token_class = token_class; c->leaf = leaf.contiguous().to(dev, torch::kInt); c->kind.assign(kind.const_data_ptr<int>(), kind.const_data_ptr<int>() + V);
            c10::cuda::CUDAGuard guard(dev);
            c->most = device_int(cudaDevAttrMaxSharedMemoryPerBlockOptin); c->sms = device_int(cudaDevAttrMultiProcessorCount);
            TORCH_CHECK(cudaEventCreateWithFlags(&c->counted, cudaEventDisableTiming) == cudaSuccess, "chain: an event");
            return c;
        }))
        .def("open", [](const Chain& c, const std::vector<std::pair<int, std::vector<torch::Tensor>>>& given, torch::Tensor tokens, const torch::Tensor& probs, const torch::Tensor& theta, bool known, bool singles, bool observes) {
            Given g; for (const auto& [p, t] : given) { g.of.push_back({p, (int)g.all.size(), (int)t.size()}); g.all.insert(g.all.end(), t.begin(), t.end()); }
            return c.open(std::move(g), std::move(tokens), probs, theta, known, singles, observes);
        }).def("open_from", &Chain::open_from).def("lists", &Chain::lists).def("widen", &Chain::widen)
        .def_readwrite("followed", &Chain::followed).def_property("turn", [](const Chain& c) { return c.said.turn; }, [](Chain& c, uint64_t turn) { c.said.turn = turn; })                // (for the tests)
        .def_property("launches", [](const Chain& c) { return c.turns.turn; }, [](Chain& c, int turn) { c.turns.turn = turn; })
        .def_property_readonly("vocab", [](const Chain& c) { return c.s.V; });
}

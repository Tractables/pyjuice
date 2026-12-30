// DRAWING strings from p(string | evidence, constraint), once what stands below, or inside, is there (prefix.cu, which this is a part of). A sample goes through the sums of a circuit, from each to the ones below it: of every sum
// it has the node, and with it the automaton's columns; it takes a child, and the columns that lie between. Of a plain chain: `draws_chain.cuh`; of any other circuit: `draws_net.cuh`.
//
// Of a sum's parameters it reads the row of its node, whatever the nodes. What else a step weighs all samples at the same columns read alike: the first one there leaves a RECORD, a row of numbers by child for each of the likeliest
// terms and one for all others together. By it a step is one round trip to memory. The choices: `racing.cuh`.
//
// Both leave, of every variable of a sample, its input node and the set of the automaton's classes that its token is of. Here is what then finds the tokens, by the same for all circuits:
//
//   TOKENS  a warp a sample and variable: a class of the set; of a class of many tokens a super of 8,192, a chunk of 512 of them (as `class_weights.cu` summed them), a tile of 32, once these have sums too; one token
#pragma once
#include "racing.cuh"
#include "weighed.cuh"

namespace {

// A variable, or the level of a chain above it: the masses of the sets of classes under its latents, log2 [sets][N]; what is below the next level with nothing observed, log2, a column's `stride` floats after another's (none: past the
// last variable, 0); its latents' distributions, `step` apart; where its columns' steps begin (BY STATE: these states, the next boundary's marks); whether it is the last; its group's
// classes and its first latent's row (`DrawTokens`)
constexpr int MORE = 3;                  // (int4 of it: all but what TOKENS reads)
struct DrawMore { const float* mass; const float* below; const float* probs; long long step; int first, marks, stride, last; const int4* classes; int row, pad; };
static_assert(sizeof(DrawMore) == 64);

// -------------------------------------------------------------------------------------------------

// How a draw goes from a set of classes to a token (`..kernels.score.set_masses`): a set's classes, slots [ptr[k] .. ptr[k + 1]): one of the `stored`, of many tokens, or, from there on, one of the only tokens `alone`. Under a
// latent of a group of variables the ROW of its numbers, `width` of them, 2^64 times as large: what each of these classes weighs; from `sums` on, each CHUNK of 16 tiles, of 32 tokens, of the group's classes; from `supers` on, 16
// chunks of a class that has more than 32. A class of many tokens: {its first chunk among the group's, its first super, its first tile among `tiles` (-1: no token), how many tiles}. TILES: `by_tile` [rows][across], the sum of
// each tile too
struct DrawTokens { const int* ptr; const int* slots; const int* alone; const int* tiles; const float* by_tile; int stored, sums, supers, width, across; };
constexpr int CHUNK = 16;

// ROWS, once a session, of a group of variables when a string lacks one of these: groups {its latents' distributions, `step` apart; its first row of the masses (natural logs [rows][columns]), how many; its first chunk of `part` [chunks][latents], how many; its first super}, supers {the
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
    keep(P.seen);
}

// -------------------------------------------------------------------------------------------------

// ptr, slots, alone, tiles, classes [groups][stored][4], int32: as `DrawTokens` has them; supers int32 [..][2] {the first chunk among the group's, how many}; by group {its first chunk of `part`, how many, its first super, how many}; part, fp32
// [chunks][latents]; starts: a group's first row of the masses
using DrawnTables = std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, std::vector<std::array<int64_t, 4>>, torch::Tensor, std::vector<int64_t>>;
// What a session keeps to draw with
struct Drawer {
    torch::Tensor pool; int stride = 0, shift = 0;                        // the records, hashed (to 32 - shift bits) or each in a place of its own
    static inline int64_t BYTES = 1 << 25;                                // what they may take, hashed
    DrawTokens tokens{}; std::vector<torch::Tensor> keep; std::vector<int64_t> starts; torch::Tensor weights, classes, groups, by_tile;       // (keep: what `tokens` points at)
    int most = 0, count = 0; double drawn = 0., all = 0.;                 // the most latents of a group, the groups; the tokens drawn so far, the numbers that TILES reads
    static inline double OFTEN = 2e-3; static constexpr int64_t LARGE = 1 << 26;            // TILES is made once so many tokens were drawn, by the numbers it reads (1.4 to 3 ps each; of many tokens at once it saves each 0.9 ns); the most
                                                                                            // bytes it may take
    std::vector<int> words;
    RowsArgs rows{}; std::vector<char> there; int lacks = 0;              // what the ROWS are made of; by group of variables, whether its are there, and how many are not
    std::unique_ptr<Weighed> weighed;                                     // of a row whose tokens are weighed: in place of all that
    // (`times`, each `apart` slots after the one before)
    void clear(int64_t first, int64_t slots, int64_t times = 1, int64_t apart = 0) const {
        char* const at = static_cast<char*>(pool.data_ptr()) + first * stride; const auto stream = at::cuda::getCurrentCUDAStream();
        TORCH_CHECK((times == 1 ? cudaMemsetAsync(at, 0xff, slots * stride, stream) : cudaMemset2DAsync(at, apart * stride, 0xff, slots * stride, times, stream)) == cudaSuccess, "a session's records");
    }
    // what it goes from a set to a token by, under a session's parameters
    void take(const DrawnTables& t, const Sweep& s) {
        const auto& [ptr, slots, alone, tiles, classes1, supers, by_group, part, starts1] = t; const Chain& h = *s.c; const int64_t G = by_group.size(), only = alone.numel(), stored = G ? classes1.numel() / (4 * G) : 0;
        for (const torch::Tensor& x : {ptr, slots, alone, tiles, classes1, supers}) TORCH_CHECK(x.scalar_type() == torch::kInt && x.is_contiguous() && x.device().is_cuda(), "a draw's tables of tokens: int32");
        TORCH_CHECK(part.scalar_type() == torch::kFloat && part.dim() == 2 && part.is_contiguous() && s.masses.dim() == 2 && s.masses.is_contiguous() && (int64_t)starts1.size() == G, "a draw's tables of tokens: the masses");
        c10::cuda::CUDAGuard guard(s.theta.device());
        int64_t chunks = 0, wide = 0, latents = 0; std::vector<RowsGroup> of(G);
        for (int l = 0; l < h.n; l++) {
            const Level& v = h.levels[l]; const int g = s.group[l]; const auto& [c0, c1, u0, u1] = by_group[g];
            of[g] = {rd<float>(s.probs[v.layer]) + v.at, v.step, (int)starts1[g], v.N, (int)c0, (int)c1, (int)u0, (int)u1};
            chunks = std::max(chunks, c1); wide = std::max(wide, u1); most = std::max(most, v.N); latents = std::max<int64_t>(latents, starts1[g] + v.N);
        }
        const int64_t sums = (stored + only + 7) & ~7ll, first1 = (sums + chunks + 7) & ~7ll, width = (first1 + wide + 7) & ~7ll;
        weights = torch::empty({latents, width}, s.f32()); classes = classes1; starts = starts1; count = G; all = (double)latents * tiles.numel();
        groups = torch::empty({(int64_t)(sizeof(RowsGroup) * G)}, s.f32().dtype(torch::kByte));
        TORCH_CHECK(cudaMemcpyAsync(groups.data_ptr(), of.data(), sizeof(RowsGroup) * G, cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream()) == cudaSuccess, "a draw's groups");
        rows = {static_cast<const RowsGroup*>(groups.data_ptr()), reinterpret_cast<const int2*>(rd<int>(supers)), rd<int>(alone), rd<float>(s.masses), rd<float>(part), weights.data_ptr<float>(),
                (long long)s.masses.size(1), (int)stored, (int)only, (int)part.size(1), (int)sums, (int)first1, (int)width};
        there.assign(G, 0); lacks = G;
        tokens = {rd<int>(ptr), rd<int>(slots), rd<int>(alone), rd<int>(tiles), nullptr, (int)stored, (int)sums, (int)first1, (int)width, (int)(tiles.numel() / 32)};
        keep = {ptr, slots, alone, tiles, supers, s.masses, part};
    }
    // the ROWS of some groups of variables, there from here on: what they are made of is
    void have(std::vector<int> some) {
        std::sort(some.begin(), some.end()); some.erase(std::unique(some.begin(), some.end()), some.end());
        some.erase(std::remove_if(some.begin(), some.end(), [&](int g) { return there.at(g); }), some.end());
        for (size_t i = 0, j; i < some.size(); i = j) {
            for (j = i + 1; j < some.size() && some[j] == some[j - 1] + 1;) j++;
            RowsArgs a = rows; a.groups += some[i];
            launch(pf_rows_kernel, 0, dim3(most, (unsigned)(j - i)), a);
        }
        for (int g : some) { there[g] = 1; lacks--; }
    }
    // of variable l: its group's classes, its first latent's row
    void tell(DrawMore& m, int g) const { if (weighed) return; m.classes = reinterpret_cast<const int4*>(rd<int>(classes)) + (int64_t)g * tokens.stored; m.row = (int)starts[g]; }
    // the tokens of `warps` (sample, variable)s; the sum of every tile, once so many were drawn that it pays
    void choose(int64_t warps, TokenArgs A, const at::TensorOptions& f32) {
        if (weighed) {
            WeighedArgs a = weighed->a; a.x = A.x; a.picked = A.picked; a.out = A.out; a.key = A.key; a.n = A.n; a.strings = A.samples; a.each = A.each; a.first = A.first; a.many = A.many;
            launch(pf_weighed_tokens_kernel, 0, dim3(warps), a);
            return;
        }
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
};

void have_rows(Drawer& d, const std::vector<int>& groups) { if (!d.weighed) d.have(groups); }
bool has_rows(const Drawer& d) { return d.weighed || !d.lacks; }

void Sweep::weigh(const torch::Tensor& norm, const torch::Tensor& logw, const torch::Tensor& ids, const std::vector<int64_t>& row, const torch::Tensor& alone, const std::vector<int>& given, const std::vector<int>& tokens,
                  const torch::Tensor& given_w, const std::vector<bool>& over, const std::vector<torch::Tensor>& lists) {
    const int n = c->n, count = a->sets + a->signs; auto w = std::make_unique<Weighed>(); WeighedArgs& A = w->a; std::vector<WeighedVar> vars(n); const int64_t width = has(logw) ? logw.size(1) : 0;
    TORCH_CHECK(lists.size() == 6 && (int)row.size() == n && (int)given.size() == n && (int)tokens.size() == n && (int)over.size() == n && (int)group.size() == n, "weighed tokens: what is told of them");
    for (const torch::Tensor& x : lists) TORCH_CHECK(x.scalar_type() == torch::kInt && x.is_contiguous() && x.device().is_cuda(), "weighed tokens: the lists: int32");
    for (const torch::Tensor& x : {masses, norm, logw, alone, given_w}) TORCH_CHECK(!has(x) || (x.scalar_type() == torch::kFloat && x.is_contiguous() && x.device().is_cuda()), "weighed tokens: the weights: fp32");
    TORCH_CHECK(lists[0].numel() == count + 1 && (!has(ids) || (ids.scalar_type() == torch::kInt && ids.is_contiguous() && ids.sizes() == logw.sizes())), "weighed tokens: the automaton's lists, or the weights' tokens");
    c10::cuda::CUDAGuard guard(theta.device());
    int64_t used = 0, most = 0; told_at.resize(n);
    for (int t = 0; t < n; t++) { told_at[t] = used; const int64_t each = (int64_t)count * c->levels[t].N; used += (each + 31) & ~31ll; most = std::max(most, each); }
    TORCH_CHECK(most < (1ll << 31), "weighed tokens: too many sets");
    told = torch::empty({used}, f32());
    for (int t = 0; t < n; t++) {
        const Level& l = c->levels[t]; WeighedVar& v = vars[t]; const int64_t r = row[t];
        v = {rd<float>(probs[l.layer]) + l.at, l.step, reinterpret_cast<const long long*>(rd<int64_t>(rows_of[group[t]])), r < 0 ? nullptr : rd<float>(logw) + r * width, r < 0 || !has(ids) ? nullptr : rd<int>(ids) + r * width,
             r < 0 || !has(alone) ? nullptr : rd<float>(alone) + r * alone.size(1), r < 0 || !has(given_w) ? nullptr : rd<float>(given_w) + t, told.data_ptr<float>() + told_at[t], l.N, (int)width, given[t], tokens[t], over[t], 0};
        TORCH_CHECK(rows_of[group[t]].numel() == l.N, "weighed tokens: a variable's rows");
    }
    const torch::Tensor there = torch::empty({(int64_t)(sizeof(WeighedVar) * n)}, f32().dtype(torch::kByte));
    TORCH_CHECK(cudaMemcpyAsync(there.data_ptr(), vars.data(), sizeof(WeighedVar) * n, cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream()) == cudaSuccess, "weighed tokens: the variables");
    A.vars = static_cast<const WeighedVar*>(there.const_data_ptr()); A.mass = rd<float>(masses); A.norm = rd<float>(norm); A.ptr = rd<int>(lists[0]); A.slots = rd<int>(lists[1]); A.alone = rd<int>(lists[2]); A.tiles = rd<int>(lists[3]);
    A.classes = reinterpret_cast<const int2*>(rd<int>(lists[4])); A.kind = rd<int>(lists[5]); A.columns = masses.size(1); A.lists = count; A.stored = (int)(lists[4].numel() / 2); A.n = n;
    launch(pf_weighed_sets_kernel, 0, dim3((unsigned)((most + NT * LISTED - 1) / (NT * LISTED)), n), A);
    w->keep = {there, norm, logw, ids, alone, given_w}; w->keep.insert(w->keep.end(), lists.begin(), lists.end());
    Drawer& d = drawing(); d.tokens.ptr = A.ptr; d.weighed = std::move(w);
}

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

}  // namespace

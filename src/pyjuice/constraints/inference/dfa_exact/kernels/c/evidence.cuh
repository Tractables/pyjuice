// SOFT EVIDENCE in a session's questions (prefix.cu, which this is a part of; GATED, beside gates or none). Besides what its input nodes say, every token weighs a number at a variable, w(v), of all rows or of a row's own: under a
// latent it is q(v) = p(v) w(v) / Z. The steps are those of every other session (`sweep.cuh`); told otherwise is what the variables between weigh, and how a target's tokens are scored:
//
//   WEIGHED SETS  once a session: the masses of the sets and of the signs, a variable's its own, of every row that has weights of its own (`weighed.cuh`). What is below with nothing observed is that row's own then too
//   GIVEN         when a row observes another token there: what it weighs under the latents, as if it were a set
//   ROWS, PICKS   a target's vectors come less log Z (`Answer_`) and are scored as ever; then every token by its weight, and a row's sum is 1 again. Of weights that name their tokens these alone are scored, and SPREAD
#pragma once
#include "weighed.cuh"

namespace {

// A row's token at a variable: its latents' distributions, `step` apart, and their rows of `norm`; log w, by token or in the order of `ids`, which ascend (none: every token weighs 1); where its [N] go, log2; whether it is over Z
struct GivenT { const float* probs; long long step; const long long* rows; const float* logw; const int* ids; float* out; int token, width, N, over; };
static_assert(sizeof(GivenT) == 64);
struct GivenArgs { const GivenT* of; const float* norm; };
// log w of token v (NEG: it has none)
__device__ __forceinline__ float weight_of(const float* logw, const int* ids, int width, int v) {
    if (!logw) return 0.f;
    if (!ids) return v < width ? __ldg(logw + v) : NEG;
    int lo = 0;
    for (int left = width; left > 0;) { const int half = left >> 1; if (__ldg(ids + lo + half) < v) { lo += half + 1; left -= half + 1; } else left = half; }
    return lo < width && __ldg(ids + lo) == v ? __ldg(logw + lo) : NEG;
}
__global__ void __launch_bounds__(NT) pf_given_kernel(const GivenArgs A) {                                     // CTA (NT latents, given token)
    const GivenT v = A.of[blockIdx.y]; const int j = NT * blockIdx.x + threadIdx.x;
    if (j >= v.N) return;
    v.out[j] = logp(__ldg(v.probs + v.token + j * v.step)) + (weight_of(v.logw, v.ids, v.width, v.token) - (v.over ? __ldg(A.norm + __ldg(v.rows + j)) : 0.f)) * LOG2E;
}

// The weights that a row of the answer is under (logw none: every token weighs 1)
struct WeightsOf { const float* logw; const int* ids; int width, pad[3]; };
static_assert(sizeof(WeightsOf) == 32);
// ROWS: natural logs of all tokens, more by theirs; the sums of what CHUNKS of them are, for EVEN
struct WeighRowsArgs { const WeightsOf* of; float* out; float* part; const int* place; int V, chunks; };
__global__ void __launch_bounds__(NT) pf_weigh_rows_kernel(const WeighRowsArgs A) {                            // CTA (ROW tokens, row)
    __shared__ float sW[WARPS];
    const int tid = threadIdx.x, lane = tid & 31, k0 = ROW * blockIdx.x, n = min(ROW, A.V - k0); const WeightsOf w = A.of[blockIdx.y];
    float* const out = A.out + (long)(A.place ? __ldg(A.place + blockIdx.y) : (int)blockIdx.y) * A.V + k0; float s = 0.f;
    for (int k = tid; k < n; k += 8 * NT) {
        float x[8], y[8];
#pragma unroll
        for (int u = 0; u < 8; u++) { const int i = k + u * NT; x[u] = i < n ? out[i] : NEG; y[u] = i < n && w.logw ? k0 + i < w.width ? __ldg(w.logw + k0 + i) : NEG : 0.f; }
#pragma unroll
        for (int u = 0; u < 8; u++) { const float z = x[u] == NEG ? NEG : x[u] + y[u]; s += ex2(z * LOG2E); if (k + u * NT < n) out[k + u * NT] = z; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) s += shx(s, o);
    if (lane == 0) sW[tid >> 5] = s;
    __syncthreads();
    if (tid) return;
    s = 0.f;
#pragma unroll
    for (int k = 0; k < WARPS; k++) s += sW[k];
    A.part[(long)blockIdx.y * A.chunks + blockIdx.x] = s;
}
// PICKS: of candidates [rows][KC], each by its token's; SPREAD (`to`): where they are the weights' own tokens, less the log of a row's sum, to where a row of all tokens has them
struct WeighPicksArgs { const WeightsOf* of; const int* tokens; const long long* wide; const long long* from; float* out; float* to; const int* place; long long stride; int KC, V; };
__global__ void __launch_bounds__(NT) pf_weigh_picks_kernel(const WeighPicksArgs A) {                          // CTA (row)
    __shared__ float sW[WARPS];
    const int tid = threadIdx.x, lane = tid & 31; const WeightsOf w = A.of[blockIdx.x]; const long row = A.place ? __ldg(A.place + blockIdx.x) : (int)blockIdx.x; const long long c0 = __ldg(A.from + blockIdx.x);
    float* const out = A.out + row * A.KC; float s = 0.f;
    auto token = [&](int k) { return A.wide ? __ldg(A.wide + c0 + k * A.stride) : (long long)__ldg(A.tokens + c0 + k * A.stride); };
    for (int k = tid; k < A.KC; k += NT) {
        const float x = out[k]; float y = NEG;
        if (x > NEG) y = x + (A.to ? __ldg(w.logw + k) : weight_of(w.logw, w.ids, w.width, (int)token(k)));
        if (A.to) s += ex2(y * LOG2E); else y = fminf(y, 0.f);
        out[k] = y;
    }
    if (!A.to) return;
#pragma unroll
    for (int o = 16; o; o >>= 1) s += shx(s, o);
    if (lane == 0) sW[tid >> 5] = s;
    __syncthreads();
    s = 0.f;
#pragma unroll
    for (int k = 0; k < WARPS; k++) s += sW[k];
    const float less = s > 0.f ? logf(s) : 0.f;
    for (int k = tid; k < A.KC; k += NT) { const long long v = token(k); if (v >= 0 && v < A.V) A.to[row * A.V + v] = fminf(out[k] - less, 0.f); }
}

// -------------------------------------------------------------------------------------------------

// What a session keeps of its weights: `rows` rows of the evidence have some of their own, or 1: all have the same
struct Evidence {
    int64_t rows = 1, latents = 0, width = 0; torch::Tensor norm, row_of, less, logw, ids; std::vector<int64_t> at, weights; std::vector<bool> over; WeighedArgs sets{}; std::vector<torch::Tensor> keep;
    // log Z by row of the masses, natural logs; every latent's row of these [rows][latents], and its log Z, log2; log w [..][width], and the tokens; a variable's first latent among all; by row and variable the row of its weights
    // (-1: none); by variable whether an observed token's is over Z; what WEIGHED SETS were told, and WEIGHED TOKENS are; what that points at
    torch::Tensor given; std::vector<int64_t> tokens; int64_t K = 0;     // GIVEN: [rows of the evidence][n][K], and the tokens that it is there of (-1: none)
    WeightsOf of(int64_t b, int t) const { const int64_t r = weights[(rows > 1 ? b : 0) * at.size() + t]; return {r < 0 ? nullptr : rd<float>(logw) + r * width, r < 0 || !has(ids) ? nullptr : rd<int>(ids) + r * width, (int)width, {}}; }
};

void Sweep::weigh_all(const torch::Tensor& norm, const torch::Tensor& row_of, const torch::Tensor& less, const torch::Tensor& logw, const torch::Tensor& ids, const std::vector<int64_t>& weights, const torch::Tensor& alone,
                      const std::vector<bool>& over, const std::vector<torch::Tensor>& lists) {
    const int n = c->n, count = a->sets + a->signs; auto e = std::make_shared<Evidence>(); const int64_t S = row_of.size(0);
    TORCH_CHECK(lists.size() == 6 && (int64_t)weights.size() == S * n && (int)over.size() == n && lists[0].numel() == count + 1, "a session's weights: what is told of them");
    for (const torch::Tensor& x : lists) TORCH_CHECK(x.scalar_type() == torch::kInt && x.is_contiguous() && x.device().is_cuda(), "a session's weights: the lists: int32");
    for (const torch::Tensor& x : {masses, norm, less, logw, alone}) TORCH_CHECK(!has(x) || (x.scalar_type() == torch::kFloat && x.is_contiguous() && x.device().is_cuda()), "a session's weights: fp32");
    TORCH_CHECK(row_of.scalar_type() == torch::kLong && row_of.is_contiguous() && less.sizes() == row_of.sizes() && (!has(ids) || (ids.scalar_type() == torch::kInt && ids.is_contiguous() && ids.sizes() == logw.sizes())), "a session's weights: the rows, or the tokens");
    c10::cuda::CUDAGuard guard(theta.device());
    e->rows = S; e->norm = norm; e->row_of = row_of; e->less = less; e->logw = logw; e->ids = ids; e->weights = weights; e->over = over; e->width = logw.size(1); e->keep = lists; e->keep.push_back(alone);
    int64_t used = 0, most = 0; told_at.resize(n);
    for (int t = 0; t < n; t++) { const int64_t N = c->levels[t].N, each = count * N; e->at.push_back(e->latents); e->latents += N; told_at[t] = used; used += (each + 31) & ~31ll; most = std::max(most, each); }
    TORCH_CHECK(most < (1ll << 31) && e->latents == row_of.size(1), "a session's weights: too many sets, or other latents");
    told = torch::empty({S * used}, f32()); told_apart = S > 1 ? used : 0;
    std::vector<WeighedVar> vars(S * n);
    for (int64_t b = 0; b < S; b++) for (int t = 0; t < n; t++) {
        const Level& l = c->levels[t]; const int64_t r = weights[b * n + t]; const WeightsOf w = e->of(b, t);
        vars[b * n + t] = {rd<float>(probs[l.layer]) + l.at, l.step, reinterpret_cast<const long long*>(rd<int64_t>(row_of)) + b * e->latents + e->at[t], w.logw, w.ids, r < 0 || !has(alone) ? nullptr : rd<float>(alone) + r * alone.size(1), nullptr,
                           told.data_ptr<float>() + b * used + told_at[t], l.N, (int)e->width, -1, -1, 1, 0};
    }
    const torch::Tensor there = torch::empty({(int64_t)(sizeof(WeighedVar) * vars.size())}, f32().dtype(torch::kByte));
    TORCH_CHECK(cudaMemcpyAsync(there.data_ptr(), vars.data(), sizeof(WeighedVar) * vars.size(), cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream()) == cudaSuccess, "a session's weights: the variables");
    WeighedArgs A{}; A.vars = static_cast<const WeighedVar*>(there.const_data_ptr()); A.mass = rd<float>(masses); A.norm = rd<float>(norm); A.ptr = rd<int>(lists[0]); A.slots = rd<int>(lists[1]); A.alone = rd<int>(lists[2]);
    A.columns = masses.size(1); A.lists = count; A.stored = (int)(lists[4].numel() / 2); A.n = n; A.rows = S > 1 ? (int)S : 0; A.tiles = rd<int>(lists[3]); A.classes = reinterpret_cast<const int2*>(rd<int>(lists[4])); A.kind = rd<int>(lists[5]);
    e->sets = A; e->keep.push_back(there);
    for (int64_t from = 0; from < (int64_t)vars.size(); from += 65535) {
        WeighedArgs some = A; some.vars += from;
        launch(pf_weighed_sets_kernel, 0, dim3((unsigned)((most + NT * LISTED - 1) / (NT * LISTED)), (unsigned)std::min<int64_t>(65535, vars.size() - from)), some);
    }
    evidence = std::move(e);
}
// a drawer goes from a set to a token as they weigh
void Sweep::draw_by_weight(Drawer& d) const { if (d.weighed) return; d.weighed = std::make_unique<Weighed>(); d.weighed->a = evidence->sets; d.tokens.ptr = evidence->sets.ptr; }
int64_t Sweep::weighed_rows() const { return evidence ? evidence->rows : 0; }
bool Sweep::names_tokens() const { return evidence && has(evidence->ids); }
void Sweep::room_for_given(int64_t rows, int64_t K) {
    Evidence& e = *evidence; const int64_t all = rows * c->n;
    if ((int64_t)e.tokens.size() == all && e.K == K) return;
    e.K = K; e.tokens.assign(all, -1); e.given = torch::empty({all, K}, f32());
}
const float* Sweep::given_at(int t, int64_t b) const { return rd<float>(evidence->given) + (b * c->n + t) * evidence->K; }
const float* Sweep::less_at(int t, int64_t b) const { return rd<float>(evidence->less) + (evidence->rows > 1 ? b : 0) * evidence->latents + evidence->at[t]; }
// what the tokens x [rows][n] (-1: missing) weigh, there from here on
void Sweep::give(const std::vector<int64_t>& x) {
    Evidence& e = *evidence; const int n = c->n; std::vector<GivenT> of; int most = 0;
    for (int64_t k = 0; k < (int64_t)x.size(); k++) {
        if (x[k] < 0 || e.tokens[k] == x[k]) continue;
        const int64_t b = k / n; const int t = k % n; const Level& l = c->levels[t]; const WeightsOf w = e.of(b, t); e.tokens[k] = x[k]; most = std::max(most, l.N);
        of.push_back({rd<float>(probs[l.layer]) + l.at, l.step, reinterpret_cast<const long long*>(rd<int64_t>(e.row_of)) + (e.rows > 1 ? b : 0) * e.latents + e.at[t], w.logw, w.ids, const_cast<float*>(given_at(t, b)), (int)x[k], w.width, l.N, e.over[t]});
    }
    if (of.empty()) return;
    const torch::Tensor there = torch::empty({(int64_t)(sizeof(GivenT) * of.size())}, f32().dtype(torch::kByte));
    TORCH_CHECK(cudaMemcpyAsync(there.data_ptr(), of.data(), sizeof(GivenT) * of.size(), cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream()) == cudaSuccess, "a row's tokens");
    for (size_t from = 0; from < of.size(); from += 65535)
        launch(pf_given_kernel, 0, dim3((most + NT - 1) / NT, (unsigned)std::min<size_t>(65535, of.size() - from)), GivenArgs{static_cast<const GivenT*>(there.const_data_ptr()) + from, rd<float>(e.norm)});
}
// where the tokens begin that a row's weights at a variable name, among all of these [..][width]
int64_t Sweep::names_from(int t, int64_t b) const { const int64_t r = evidence->weights[(evidence->rows > 1 ? b : 0) * c->n + t]; TORCH_CHECK(r >= 0, "a target's weights: it has none"); return r * evidence->width; }
const torch::Tensor& Sweep::names() const { return evidence->ids; }
// The rows `out` of targets (sample, variable) [in the order they were scored, each to `place` (none: in that order)], by their tokens' weights: of all tokens [rows][V]; of candidates `cand`, the r-th row's `from` there, [rows][KC]; or, `spread`, these were
// the tokens that the weights name, and the answer is of all
torch::Tensor Sweep::by_weight(torch::Tensor out, const std::vector<std::pair<int64_t, int>>& targets, const int* place, const long long* from, const torch::Tensor& cand, bool spread) {
    const int64_t R = targets.size(), V = c->V; std::vector<WeightsOf> of;
    for (const auto& [b, t] : targets) of.push_back(evidence->of(b, t));
    const torch::Tensor there = torch::empty({(int64_t)(sizeof(WeightsOf) * R)}, f32().dtype(torch::kByte));
    TORCH_CHECK(cudaMemcpyAsync(there.data_ptr(), of.data(), sizeof(WeightsOf) * R, cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream()) == cudaSuccess, "the targets' weights");
    const WeightsOf* const w = static_cast<const WeightsOf*>(there.const_data_ptr());
    if (!has(cand)) {
        const int chunks = (V + ROW - 1) / ROW; const torch::Tensor part = torch::empty({R, (int64_t)chunks}, f32());
        launch(pf_weigh_rows_kernel, 0, dim3(chunks, R), WeighRowsArgs{w, out.data_ptr<float>(), part.data_ptr<float>(), place, (int)V, chunks});
        launch(pf_even_kernel, 4 * WARPS, dim3(chunks, R), EvenArgs{rd<float>(part), out.data_ptr<float>(), place, (int)V, chunks});
        return out;
    }
    const torch::Tensor all = spread ? torch::full({R, V}, NEG, f32()) : torch::Tensor(); const bool wide = cand.scalar_type() == torch::kLong;
    launch(pf_weigh_picks_kernel, 0, dim3(R), WeighPicksArgs{w, wide ? nullptr : rd<int>(cand), wide ? reinterpret_cast<const long long*>(rd<int64_t>(cand)) : nullptr, from, out.data_ptr<float>(), spread ? all.data_ptr<float>() : nullptr, place,
                                                             (long long)cand.stride(cand.dim() - 1), (int)out.size(1), (int)V});
    return spread ? all : out;
}

}  // namespace

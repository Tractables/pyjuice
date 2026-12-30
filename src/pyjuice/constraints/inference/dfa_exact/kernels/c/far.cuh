// What stands below every latent of a plain chain with nothing observed, under an automaton of ANY number of columns (prefix.cu, which this is a part of, in the module of many: WIDE): all that a session keeps that
// decodes from left to right (`Walk`). Its first question makes it, a level after another from the last one up, by one cooperative launch, the steps `steps.cuh`'s:
//
//   below[l][q][i]   the strings of variable l on, from column q, under the latent i of level l - 1; log2. A row a column
//
// The automaton is told by its states, whose moves are the same at every boundary, not by the columns of every boundary (`wide.cuh`): of 184 thousand states over 64 positions 3.7 million steps, not 106 million. A
// column is a state that a string can be in at a boundary, and the columns of every boundary keep one order of the states: numbered in it, a state's column is how many before it are there too (`marks`).
#pragma once
#include "steps.cuh"

namespace {

// A level: how its rows follow from those of the next one, across its variable: the sum's parameters [inputs][outputs], the masses of the sets, log2 [sets][inputs]; the rows it starts from, and its own; its rows'
// states; of the next boundary, {32 states' bits, how many before are there}. Its rows, its first step, the next level's; how many steps the level made before has; whether it is the last variable's, after which there is one row
struct FarT { const float* matrix; const float* masses; const float* from; float* to; const int* states; const int2* marks; int inputs, outputs, rows, first, end, before; long long last; };
static_assert(sizeof(FarT) == 80);
// first [states + 1]: a state's first step; its next states, and the sets of classes that lead there
struct FarArgs : StepArgs { const FarT* told; const int* first; const int* next; const unsigned short* sets; };

struct FarStep : Steps<FarStep> {
    static constexpr bool WEIGHED = false;
    const FarArgs& A; int* sC; FarT h; int piece;                        // the rows' edges
    static int own(int rows, int inputs, int outputs, int edges, bool kept) { return Steps::bytes(rows, inputs, outputs, edges, kept) + 4 * rows + 32; }
    __device__ FarStep(const FarArgs& A, char* p, int tid) : Steps(A, p, tid), A(A), sC(reinterpret_cast<int*>(p)) { sV = reinterpret_cast<float*>(p + ((4 * A.rows + 15) & ~15)); level = -1; h.end = 0; }

    __device__ __forceinline__ int2 edges_of(int r, int) const { return make_int2(0, sC[r]); }
    __device__ __forceinline__ float4 inputs(int r, int q, int part, float& m, int& some) const { return gather(r, q, part, m, some); }
    __device__ __forceinline__ float4 logs_of(int r, int q) const { return in_logs(r, q); }
    __device__ __forceinline__ float* row_at(int r) const { return h.to + (long)sQ[r].y * n_outputs; }

    __device__ __forceinline__ void fetch(int k) {
        while (k >= h.end) {                                             // (a CTA's steps are in order: so are their levels)
            const int4* const p = reinterpret_cast<const int4*>(A.told + ++level); int4* const to = reinterpret_cast<int4*>(&h);
#pragma unroll
            for (int i = 0; i < 5; i++) to[i] = __ldg(p + i);
        }
        piece = k - h.first;
        const int tiles = (h.rows + A.rows - 1) >> lt, column = piece / tiles, row0 = (piece - column * tiles) << lt;
        rows = min(A.rows, h.rows - row0); shape(h.inputs, h.outputs, column * A.outputs, h.matrix);
        from_a = reinterpret_cast<const float4*>(h.from); from_z = reinterpret_cast<const float4*>(h.masses);
        if (tid < A.rows) {
            const int s = tid < rows ? __ldg(h.states + row0 + tid) : 0, e = __ldg(A.first + s);
            sQ[tid] = make_int2(e, row0 + tid); sC[tid] = tid < rows ? __ldg(A.first + s + 1) - e : 0; sM[tid] = ordered(LOW);
        }
        copy_parameters();
        __syncthreads();
        int most = 0;
#pragma unroll 4
        for (int r = 0; r < A.rows; r++) most = max(most, sC[r]);
        for (int j = tid; j < most << lt; j += NT) {
            const int r = j & (A.rows - 1), x = j >> lt;
            if (x >= sC[r]) continue;
            const int s = __ldg(A.next + sQ[r].x + x), set = __ldg(A.sets + sQ[r].x + x), bit = s & 31; const int2 m = __ldg(h.marks + (s >> 5));
            const int q = h.last ? 0 : m.y + __popc(m.x & ((1u << bit) - 1u));
            sE[r * A.edges + x] = (unsigned)m.x >> bit & 1u ? make_int2((int)((long)q * h.inputs >> 2), (int)((long)set * h.inputs >> 2)) : make_int2(NONE, NONE);
        }
        share(most);
        __syncthreads();
    }
};

__global__ void __launch_bounds__(NT, 2) pf_far_kernel(const FarArgs A) {                                       // CTA: steps in turn
    extern __shared__ __align__(16) float raw[];
    FarStep s(A, reinterpret_cast<char*>(raw), threadIdx.x);
    for (int k = blockIdx.x; k < A.count; k += A.G) { s.fetch(k); s.wait(s.level, s.h.before); s.run(); s.tell_done(); }
}

// log2 p(the constraint): over the first column's steps and the root's children, from what is below these; a CTA
struct FarRootArgs { const float* root; const float* masses; const float* from; const int2* marks; const int* first; const int* next; const unsigned short* sets; float* out; int state, N, one; };
__global__ void __launch_bounds__(NT) pf_far_root_kernel(const FarRootArgs A) {
    __shared__ float sW[WARPS];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, e0 = __ldg(A.first + A.state), e1 = __ldg(A.first + A.state + 1); Acc a; a.clear();
    for (int e = e0; e < e1; e++) {
        const int s = __ldg(A.next + e), set = __ldg(A.sets + e), bit = s & 31; const int2 m = __ldg(A.marks + (s >> 5));
        if (!((unsigned)m.x >> bit & 1u)) continue;
        const float* const from = A.from + (A.one ? 0 : (long)(m.y + __popc(m.x & ((1u << bit) - 1u))) * A.N);
        for (int k = tid; k < A.N; k += NT) a.add(__ldg(A.root + k) + __ldg(A.masses + (long)set * A.N + k) + from[k]);
    }
    const float x = lanes_log(a);
    if (lane == 0) sW[w] = x;
    __syncthreads();
    if (w) return;
    Acc s; s.clear(); s.add(lane < WARPS ? sW[lane] : NEG);
    const float y = lanes_log(s);
    if (lane == 0) A.out[0] = y;
}

// -------------------------------------------------------------------------------------------------

// An automaton by its states (`..queries.far.tables_of`)
struct States : Columns {
    int S, words, most, first_state; std::vector<int> width; std::vector<int64_t> list_at;                          // the live states, words of their marks; the most steps of one; the columns of a boundary [n + 1], where its list begins
    torch::Tensor d_first, d_next, d_set, d_marks, d_list;
    // width int32 [n + 1]; first int32 [S + 1], next int32, set int16: the states' steps; marks int32 [n + 1][words][2]; list int32 [columns before the variables, all]: the columns' states; ptr int32 [sets + 1], items int32: the sets'
    // classes; on the host
    States(const torch::Tensor& width1, const torch::Tensor& first, const torch::Tensor& next, const torch::Tensor& set, const torch::Tensor& marks, const torch::Tensor& list, const torch::Tensor& ptr, const torch::Tensor& items, torch::Device dev) {
        n = width1.numel() - 1; C = signs = 0; sets = ptr.numel() - 1; S = first.numel() - 1; words = marks.size(1); most = 1;
        width.assign(width1.const_data_ptr<int>(), width1.const_data_ptr<int>() + n + 1); W = *std::max_element(width.begin(), width.end() - 1);
        const int* const f = first.const_data_ptr<int>(); for (int s = 0; s < S; s++) most = std::max(most, f[s + 1] - f[s]);
        list_at.assign(1, 0); for (int t = 0; t < n; t++) list_at.push_back(list_at.back() + width[t]);
        TORCH_CHECK(list.numel() == list_at.back() && width[0] == 1, "an automaton's columns"); first_state = list.const_data_ptr<int>()[0];
        Parcel p; p.add(d_first, first); p.add(d_next, next); p.add(d_set, set); p.add(d_marks, marks.reshape(-1)); p.add(d_list, list); p.add(d_ptr, ptr); p.add(d_items, items); p.send(dev);
    }
    const int2* marks_of(int t) const { return reinterpret_cast<const int2*>(rd<int>(d_marks)) + (int64_t)t * words; }
};

struct Far : Sweep {
    std::shared_ptr<const States> t; std::array<int64_t, 3> cut_as{0, 0, 0};                            // (of the last launch, for tests: a step's rows and outputs, the CTAs)
    torch::Tensor draw(const torch::Tensor& data, const torch::Tensor& missing, const torch::Tensor& wanted, int64_t each, uint64_t key, int64_t mask, const torch::Tensor& starts, const std::vector<int>& columns, const torch::Tensor& values1,
                       const std::vector<int64_t>& at);
    // What is below the levels `low` .. n - 1 (`low` 1: and p(the constraint), at the end): {the values, where a level's begin [n]}; or none: they take more than `room` bytes, or a CTA has no room for a step
    std::optional<std::pair<torch::Tensor, std::vector<int64_t>>> make(int low) {
        const Chain& h = *c; const int n = h.n; std::vector<int64_t> at(n, 0); int64_t size = 0; int K = 4;
        for (const Level& v : h.levels) K = std::max(K, v.N);
        for (int l = low; l < n; l++) { at[l] = size; size += ((int64_t)t->width[l] * h.levels[l].M + 15) & ~15ll; }
        const int64_t end = size, whole = end + K; size = whole + 16;    // (past the last level: nothing more, 0; then p(the constraint))
        if (4. * size > room) return std::nullopt;
        c10::cuda::CUDAGuard guard(theta.device());
        Cut cut; cut.begin(K); cut.edges = t->most;
        for (int l = n - 1; l >= low; l--) { cut.add_sum(h.levels[l].N, h.levels[l].M, t->width[l]); cut.level(); }
        const bool some = low < n;
        if (some && !cut.divide([&](int smem) { return room_for(reinterpret_cast<const void*>(pf_far_kernel), smem); }, [&](int rows, int outs, bool kept) { return whole_kb(FarStep::own(rows, cut.inputs, outs, cut.edges, kept)); }, 1)) return std::nullopt;
        const torch::Tensor values = torch::empty({size}, f32()); float* const all = values.data_ptr<float>(); const auto stream = at::cuda::getCurrentCUDAStream();
        TORCH_CHECK(cudaMemsetAsync(all + end, 0, 4 * (size - end), stream) == cudaSuccess, "a chain's end");
        std::vector<FarT> told; int64_t steps = 0, before = 0;
        for (int l = n - 1; l >= low; l--) {
            const Level& v = h.levels[l]; const int64_t many = cut.steps_of(t->width[l], v.M);
            told.push_back({matrix(l, true), masses_of(l), l + 1 < n ? all + at[l + 1] : all + end, all + at[l], rd<int>(t->d_list) + t->list_at[l], t->marks_of(l + 1), v.N, v.M, t->width[l], (int)steps, (int)(steps + many), (int)before, l + 1 == n});
            steps += many; before = many;
        }
        if (steps >= (1ll << 30)) return std::nullopt;
        std::vector<int> crossed; for (int l = low <= 1 ? 0 : low; l < n; l++) crossed.push_back(l);
        have(crossed);
        if (some) {
            const int64_t head = (sizeof(FarT) * told.size() + 255) / 256 * 64; const torch::Tensor block = torch::empty({head + (int64_t)told.size()}, theta.options().dtype(torch::kInt)); int* const o = block.data_ptr<int>();
            TORCH_CHECK(cudaMemcpyAsync(o, told.data(), sizeof(FarT) * told.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess && cudaMemsetAsync(o + head, 0, 4 * told.size(), stream) == cudaSuccess, "a chain's levels");
            FarArgs A{{nullptr, o + head, (int)steps, (int)told.size(), (int)before, cut.tile, cut.inputs, cut.outputs, cut.edges, cut.kept, (int)cut.G}, reinterpret_cast<const FarT*>(o), rd<int>(t->d_first), rd<int>(t->d_next),
                      reinterpret_cast<const unsigned short*>(rd<int16_t>(t->d_set))};
            void* args[] = {&A};
            const cudaError_t e = cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(pf_far_kernel), dim3(cut.G), dim3(NT), args, cut.smem, stream);
            TORCH_CHECK(e == cudaSuccess, "what stands below a chain's levels: ", cudaGetErrorString(e));
            cut_as = {cut.tile, cut.outputs, cut.G};
        }
        if (low <= 1) {                                                  // (strings begin at the first boundary's one column)
            const Level& v = h.levels[0]; const torch::Tensor root = torch::empty({(int64_t)v.N}, f32()); root_to(root.data_ptr<float>());
            launch(pf_far_root_kernel, 0, dim3(1), FarRootArgs{rd<float>(root), masses_of(0), n > 1 ? all + at[1] : all + end, t->marks_of(1), rd<int>(t->d_first), rd<int>(t->d_next), reinterpret_cast<const unsigned short*>(rd<int16_t>(t->d_set)),
                                                               all + whole, t->first_state, v.N, n == 1});
        }
        return std::make_pair(values, at);
    }
};

#if !PJ_CIRCUITS
// As `Sweep::draw`, of rows that observe nothing behind their first missing variable: what stands above that, log2 [rows][latents], and the row of its column (-1: none) are `starts` and `columns`; `values`, `at`: `make`'s,
// from the level behind the first of these variables on
torch::Tensor Far::draw(const torch::Tensor& data, const torch::Tensor& missing, const torch::Tensor& wanted, int64_t each, uint64_t key, int64_t mask, const torch::Tensor& starts, const std::vector<int>& columns, const torch::Tensor& values1,
                        const std::vector<int64_t>& at) {
    const int n = c->n; const int64_t B = data.size(0); const Chain& h = *c; const States& f = *t; int K = 4;
    for (const Level& v : h.levels) K = std::max(K, v.N);
    const DrawnRows r(missing, wanted, B, n); const DrawKernels kernels = draw_kernels<STATES>(K);
    TORCH_CHECK(kernels.walk && (int64_t)columns.size() == B && starts.dim() == 2 && starts.size(0) == B && starts.is_contiguous(), "a draw's starts");
    c10::cuda::CUDAGuard guard(theta.device());
    ChainDrawer& d = chain_drawer(*this);
    TORCH_CHECK(d.tokens.ptr, "a draw: the tokens of the automaton's classes");
    if (!d.pool.defined()) {                                             // (how many steps the states of a level have: about as many as all)
        std::vector<int64_t> ways; for (int l = 0; l < n; l++) ways.push_back((double)f.width[l] * f.d_next.numel() / f.S);
        d.begin(std::vector<int>(f.list_at.begin(), f.list_at.end()), std::move(ways), kernels.bytes, theta.options());
    }
    std::vector<DrawLevel> levels(n + 1, DrawLevel{}); std::vector<DrawMore> more(n, DrawMore{}); std::vector<DrawRow> rows(B); const float* const all = values1.const_data_ptr<float>(); const int64_t* const tokens = data.const_data_ptr<int64_t>();
    TORCH_CHECK(data.device().is_cpu() && data.scalar_type() == torch::kLong && data.is_contiguous(), "a draw's rows");
    for (int l = r.least; l < n; l++) {
        const Level& v = h.levels[l];
        levels[l] = {l > r.least ? matrix(l, false) : nullptr, v.N, d.base[l]};
        more[l] = {masses_of(l), l + 1 < n ? all + at[l + 1] : nullptr, rd<float>(probs[v.layer]) + v.at, v.step, (int)f.list_at[l], (l + 1) * f.words, v.N, l + 1 == n};
    }
    std::vector<int> crossed; for (int l = r.least; l < n; l++) crossed.push_back(l);
    have(crossed);
    std::vector<int64_t> x(B * n);
    for (int64_t k = 0; k < B * n; k++) x[k] = r.lacks[k] ? -1 : tokens[k] < 0 ? tokens[k] + h.V : tokens[k];
    for (int64_t b = 0; b < B; b++) rows[b] = {starts.const_data_ptr<float>() + b * starts.size(1), r.from[b], r.to[b], r.to[b] < 0 ? -1 : columns[b], 0, 0};
    DrawArgs A{}; A.first = rd<int>(f.d_first); A.next = rd<int>(f.d_next); A.sets = reinterpret_cast<const unsigned short*>(rd<int16_t>(f.d_set)); A.marks = f.marks_of(0); A.list = rd<int>(f.d_list); A.key = key; A.mask = mask; A.each = (int)each;
    return d.draw(kernels, A, h, levels, more, rows, {}, r.told(x), group, f32());
}
#endif

}  // namespace

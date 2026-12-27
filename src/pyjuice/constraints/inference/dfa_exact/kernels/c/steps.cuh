// The STEP that a circuit's questions are made of, whose values follow level by level in one cooperative launch (`regions.cuh`, any circuit; `wide.cuh`, a chain under an automaton of many columns): MEET,
// for some rows and all the inputs of a sum, the terms over the automaton's edges between two operands; and the SUM over the inputs, for some outputs. All values are log2.
//
// The CTAs take the steps in turn, step k CTA k mod G, over all levels: while those of one level make it, those of the next already fetch what theirs say, and a step waits until the level before is done.
// Their kernels are bound to run two CTAs an SM: to 128 registers a thread.
#pragma once

namespace {

constexpr int PARAMETERS = 1 << 16;      // bytes of a sum's parameters that a CTA keeps, if it can have so few
constexpr int MEETS = 8;                 // terms of a sum that a lane asks for at once
constexpr int NONE = 1 << 31;            // no operand

// values: what the steps read and make. done: how many steps of a level are, 0 at first. The steps, their levels, how many the last one has; rows (4, 8 or 16), inputs, outputs, edges of a row: the most of a
// step; kept: whether a CTA has room for the parameters between; the CTAs
struct StepArgs { float* values; int* done; int count, levels, last, rows, inputs, outputs, edges, kept, G; };

__device__ __forceinline__ int lg2(int x) { return __ffs(x) - 1; }     // (of a power of two)
// how many lanes share the inputs of a sum's output (outs: fours of a step's): few inputs each cost less than many parts to add
__host__ __device__ constexpr int most_parts(int inputs, int outs) { int p = 1; while (p < 32 && 2 * p * outs <= NT && 8 * p <= inputs) p *= 2; return p; }
// ... and how many the terms of four inputs, of so many each, where there are so many such fours in all
__host__ __device__ constexpr int most_lanes(int terms, int units) { int p = 1; while (p < 8 && MEETS / 2 * p < terms && 2 * p * units <= NT) p *= 2; return p; }
// Four inputs of a sum, log2, each relative to its own largest term: over the edges e0 .. e1 (`Steps::sE`), whose operands are at `a` and `z`
__device__ __noinline__ float4 terms_log(const float4* a, const float4* z, const int2* edge, int e0, int e1) {
    Acc4 s; s.clear();
    for (int e = e0; e < e1; e += 4) {
        float4 p[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int2 of = e + i < e1 ? edge[e + i] : make_int2(NONE, NONE); p[i] = all4(NEG);
            if (of.x != NONE) { p[i] = load4(reinterpret_cast<const float*>(a + of.x)); if (of.y != NONE) p[i] = add4(p[i], load4(reinterpret_cast<const float*>(z + of.y))); }
        }
        s.add(p);
    }
    return s.log();
}

// what a step's parameters are times (`Steps::sums`): nothing; a row's factor for an input and four outputs; one for each of these; that, from the device
enum Factors { PLAIN, ONE, EACH, ASKED };
// A CTA's step. `Own` says what it is: its rows, and where they go (`row_at`), its edges, its parameters (`fetch`), which edges an input has (`edges_of`). SCALED: also factors of the parameters, a row's
// own, each for some inputs and outputs, 1 the largest of an output's (`factors`, `asked`); what counts besides in its sums, log2 (`besides`: LOW at most where nothing comes to an output); and rows some factor
// of which is so small that its products may be none (`tiny`, bits)
template <class Own> struct Steps {
    static constexpr bool SCALED = false;
    const StepArgs& T; const int tid, lane, w, lt;                       // lt: log2 of the rows
    int2* sE; int2* sQ; float* sX; float* sU; float* sV; int* sM; int* sL; float* sT; float* sZ;
    // the edges [rows][edges]: where the two operands' rows would have the step's first four inputs, in fours from `from_a` and `from_z` on (the first NONE: there is no such edge; the second: it has one
    // operand); the rows {the step's own, where among the values}. The inputs [rows / 4][inputs][4], 2^UP1 times as large: four of a row relative to the largest term of these, whose log2 is `sU`
    // [rows][inputs / 4]; then to the row's largest input, whose log2 is `sM` (`ordered`); whether a row lost one (by the warps that saw it). Parts of the sums [rows][parts][outputs]; the parameters
    // [inputs][outputs], if there is room; WEIGHED: what counts besides in the terms of an input that have one operand, log2 [inputs]
    int rows, level, out0, n_inputs, n_outputs, cols, quads, outs, P; bool weighed = false; const float4* from_a; const float4* from_z; const float* matrix;                // n_outputs: all of the sum's; cols: the step's own

    __device__ __forceinline__ const Own& own() const { return static_cast<const Own&>(*this); }
    static int bytes(int rows, int inputs, int outputs, int edges, bool kept) {
        const int parts = std::min(std::max(4 * NT, outputs), std::min(32, std::max(1, inputs / 4)) * outputs);                      // (the most outputs times parts of a step)
        return 8 * rows * edges + 8 * rows + 4 * (rows * inputs + rows * inputs / 4 + rows * parts + rows + WARPS + (kept ? inputs * outputs : 0) + (Own::WEIGHED ? inputs : 0)) + 128;
    }
    // (raw: from where on its shared memory is; p: past what `Own` takes)
    __device__ Steps(const StepArgs& T, char*& p, int tid) : T(T), tid(tid), lane(tid & 31), w(tid >> 5), lt(lg2(T.rows)) {
        auto take = [&](int bytes) { char* const at = p; p += (bytes + 15) & ~15; return at; };
        sE = reinterpret_cast<int2*>(take(8 * T.rows * T.edges)); sQ = reinterpret_cast<int2*>(take(8 * T.rows));
        sX = reinterpret_cast<float*>(take(4 * T.rows * T.inputs)); sU = reinterpret_cast<float*>(take(T.rows * T.inputs));
        sM = reinterpret_cast<int*>(take(4 * T.rows)); sL = reinterpret_cast<int*>(take(4 * WARPS)); sZ = reinterpret_cast<float*>(take(Own::WEIGHED ? 4 * T.inputs : 0));
        sT = reinterpret_cast<float*>(take(T.kept ? 4 * T.inputs * T.outputs : 0)); sV = reinterpret_cast<float*>(p);
    }
    // the sum's shape, and its own copy of the parameters, if there is room
    __device__ __forceinline__ void shape(int inputs, int outputs, int out, const float* parameters) { n_inputs = inputs; n_outputs = outputs; out0 = out; matrix = parameters; quads = inputs >> 2; cols = min(T.outputs, outputs - out); outs = cols >> 2; }
    __device__ __forceinline__ void copy_parameters() const {
        if (!T.kept) return;
        const int each = NT / outs, o = tid % outs, k0 = tid / outs;
        for (int k = k0; k0 < each && k < n_inputs; k += 8 * each) {
            float4 x[8];
#pragma unroll
            for (int i = 0; i < 8; i++) x[i] = k + i * each < n_inputs ? ask4(matrix + (long)(k + i * each) * n_outputs + out0 + 4 * o) : all4(0.f);
#pragma unroll
            for (int i = 0; i < 8; i++) if (k + i * each < n_inputs) store4(sT + (k + i * each) * cols + 4 * o, x[i]);
        }
    }
    // lanes side by side share the terms of four inputs, of which one has `most` at most
    __device__ __forceinline__ void share(int most) { P = most_lanes(most, quads << lt); }

    // the steps it follows from are done
    __device__ __forceinline__ void wait(int level, int before) const {
        if (level > 0 && tid == 0) while (*const_cast<const volatile int*>(T.done + level - 1) < before);
        __threadfence();
        __syncthreads();
    }
    // ... and it is
    __device__ __forceinline__ void tell_done() const {
        __threadfence();
        __syncthreads();
        if (tid == 0) atomicAdd(T.done + level, 1);
    }

    // Fours q of row r's inputs: the terms over its edges, 2^UP1 times as large relative to the largest of the four's, whose log2 is m (LOW: there is none); some: bits, which have a term. P lanes side by
    // side do it together, `part` its number among them
    __device__ __forceinline__ float4 gather(int r, int q, int part, float& m, int& some) const {
        const int2 range = own().edges_of(r, q); const float4* const a = from_a + q; const float4* const b = from_z + q; const int2* const edge = sE + r * T.edges;
        float4 x = all4(0.f), best = all4(NEG), besides = all4(0.f); m = LOW;
        if constexpr (Own::WEIGHED) if (weighed) besides = load4(sZ + 4 * q);
        for (int e = range.x + part; e < range.y; e += MEETS * P) {
            float4 p[MEETS], z[MEETS];
#pragma unroll
            for (int i = 0; i < MEETS; i++) {
                const int at = e + i * P; const int2 of = at < range.y ? edge[at] : make_int2(NONE, NONE);
                p[i] = of.x != NONE ? load4(reinterpret_cast<const float*>(a + of.x)) : all4(NEG); z[i] = of.y != NONE ? load4(reinterpret_cast<const float*>(b + of.y)) : besides;
            }
#pragma unroll
            for (int h = 0; h < MEETS; h += 4) {
                if (h && e + h * P >= range.y) break;
#pragma unroll
                for (int i = h; i < h + 4; i++) { p[i] = add4(p[i], z[i]); best = make_float4(fmaxf(best.x, p[i].x), fmaxf(best.y, p[i].y), fmaxf(best.z, p[i].z), fmaxf(best.w, p[i].w)); }
                const float top = fmaxf(LOW, max4(best)), f = ex2(m - top);
                x = make_float4(x.x * f, x.y * f, x.z * f, x.w * f); m = top;
#pragma unroll
                for (int i = h; i < h + 4; i++) { x.x += ex2(p[i].x - m); x.y += ex2(p[i].y - m); x.z += ex2(p[i].z - m); x.w += ex2(p[i].w - m); }
            }
        }
        some = (best.x > NEG) | (best.y > NEG) << 1 | (best.z > NEG) << 2 | (best.w > NEG) << 3;
        float f = 0x1p100f; static_assert(UP1 == 100.f);
        if (P > 1) {
            const unsigned mine = ((1u << P) - 1) << (lane & ~(P - 1));  // (which alone come here)
            const float top = unordered(__reduce_max_sync(mine, ordered(m)));
            some = __reduce_or_sync(mine, some); f *= ex2(m - top); m = top;
        }
        x = make_float4(x.x * f, x.y * f, x.z * f, x.w * f);
        for (int d = 1; d < P; d *= 2) { const unsigned mine = ((1u << P) - 1) << (lane & ~(P - 1)); x.x += __shfl_xor_sync(mine, x.x, d); x.y += __shfl_xor_sync(mine, x.y, d); x.z += __shfl_xor_sync(mine, x.z, d); x.w += __shfl_xor_sync(mine, x.w, d); }
        return x;
    }
    // of these, bits: which have a term, and are less than KEPT
    __device__ __forceinline__ int less_of(float4 x, int some) const { return some & ((x.x < KEPT) | (x.y < KEPT) << 1 | (x.z < KEPT) << 2 | (x.w < KEPT) << 3); }
    // ... in logs, each relative to its own largest term
    __device__ __forceinline__ float4 in_logs(int r, int q) const {
        const int2 range = own().edges_of(r, q); float4 x = terms_log(from_a + q, from_z + q, sE + r * T.edges, range.x, range.y);
        if constexpr (Own::WEIGHED) if (weighed) x = add4(x, load4(sZ + 4 * q));
        return x;
    }

    __device__ __forceinline__ float* input(int r, int k) const { return sX + 4 * ((r >> 2) * n_inputs + k) + (r & 3); }
    // The step. A unit: a row and four inputs, or four outputs. All its units' rows are of whole fours (more than there are: nothing). (FINE: SCALED's `products`)
    template <bool FINE = false> __device__ __forceinline__ void run() {
        const int lp = lg2(P), part = tid & (P - 1), u = tid >> lp, r = u & (T.rows - 1), more = NT >> lp >> lt; const bool here = r < rows;      // (.. and the next unit of its row `more` fours on)
        float top = LOW; int lost = 0;
        if constexpr (Own::SCALED) lost = own().tiny;
        for (int q = u >> lt; q < quads; q += more) {
            float m = LOW; int some = 0; float4 x = all4(0.f);
            if (here) x = own().inputs(r, q, part, m, some);
            if (part) continue;
            float* const e = input(r, 4 * q); e[0] = x.x; e[4] = x.y; e[8] = x.z; e[12] = x.w; sU[r * quads + q] = m;
            if (m > LOW) top = fmaxf(top, m + (lg(max4(x)) - UP1));
            if (__builtin_expect(less_of(x, some) != 0, 0)) lost |= 1 << r;
        }
        if (!part && top > LOW) atomicMax(sM + r, ordered(top));
        __syncthreads();
        // the inputs relative to their row's largest
        const float m = unordered(sM[r]);
        for (int q = part ? quads : u >> lt; q < quads; q += more) {
            float* const e = input(r, 4 * q); const float4 x = make_float4(e[0], e[4], e[8], e[12]); const float f = ex2(sU[r * quads + q] - m); const float4 z = make_float4(x.x * f, x.y * f, x.z * f, x.w * f);
            e[0] = z.x; e[4] = z.y; e[8] = z.z; e[12] = z.w;
            if (__builtin_expect(min4(z) < KEPT, 0)) if (less_of(z, (x.x > 0.f) | (x.y > 0.f) << 1 | (x.z > 0.f) << 2 | (x.w > 0.f) << 3)) lost |= 1 << r;
        }
        lost = __reduce_or_sync(FULL, lost);
        if (lane == 0) sL[w] = lost;
        __syncthreads();
        const int parts = most_parts(n_inputs, outs);
        if constexpr (Own::SCALED) own().template products<FINE>(parts); else if (T.kept) sums<true>(parts); else sums<false>(parts);
        __syncthreads();
        // the parts together, as logs, to where they go
        const int r1 = tid & (T.rows - 1); int any = 0;
#pragma unroll
        for (int i = 0; i < WARPS; i++) any |= sL[i];
        const float m1 = unordered(sM[r1]); any = any >> r1 & 1; bool again = false;
        for (int q = tid >> lt; r1 < rows && q < outs; q += NT >> lt) {
            float4 x = all4(0.f); const float* const from = sV + r1 * parts * cols + 4 * q;
            for (int i = 0; i < parts; i += 8) {
                float4 v[8];
#pragma unroll
                for (int j = 0; j < 8; j++) v[j] = i + j < parts ? load4(from + (i + j) * cols) : all4(0.f);
#pragma unroll
                for (int j = 0; j < 8; j++) x = add4(x, v[j]);
            }
            auto log = [&](float y) { return y == 0.f ? NEG : lg(y) - UP1 + m1; };
            if constexpr (Own::SCALED) {
                const float4 z = own().besides(r1, q);
                if (__builtin_expect(any && (x.x < SURE2 && z.x > LOW || x.y < SURE2 && z.y > LOW || x.z < SURE2 && z.z > LOW || x.w < SURE2 && z.w > LOW), 0)) again = true;
                store4(own().row_at(r1) + out0 + 4 * q, add4(make_float4(log(x.x), log(x.y), log(x.z), log(x.w)), z));
                continue;
            }
            if (__builtin_expect(any && min4(x) < SURE2, 0)) again = true;                                              // (what an input lost: terms less than 2^UP1 2^-126 each)
            store4(own().row_at(r1) + out0 + 4 * q, make_float4(log(x.x), log(x.y), log(x.z), log(x.w)));
        }
        if (__builtin_expect(__syncthreads_or(again), 0)) exactly();
    }
    // the sums over the inputs, a thread four outputs' of four rows over some of these: of K, from the CTA's own copy of the parameters
    template <bool K, Factors F = PLAIN> __device__ __forceinline__ void sums(int parts) const {
        constexpr int U = K ? 4 : 8; const int groups = (rows + 3) >> 2, o = tid % outs, p = tid / outs & (parts - 1);
        int turns = 1; while (2 * turns * parts * outs <= NT && turns < groups) turns *= 2;                                         // (.. and of some fours of rows)
        const int g0 = tid / (outs * parts), stride = parts * (K ? cols : n_outputs); const bool on = g0 < turns;
        for (int q = o; on && q < outs; q += outs > NT ? NT : outs) for (int g = g0; g < groups; g += turns) {
            float v[16];
#pragma unroll
            for (int i = 0; i < 16; i++) v[i] = 0.f;
            const float* const c0 = K ? sT + p * cols + 4 * q : matrix + (long)p * n_outputs + out0 + 4 * q; const float* const x0 = sX + 4 * (g * n_inputs + p);
            for (int k = p, h = 0; k < n_inputs; k += U * parts, h += U) {
                float4 c[U];
#pragma unroll
                for (int i = 0; i < U; i++) c[i] = k + i * parts >= n_inputs ? all4(0.f) : K ? load4(c0 + (h + i) * stride) : ask4(c0 + (long)(h + i) * stride);
#pragma unroll
                for (int f = 0; f < U; f += 4) {
                    float4 x[4];
#pragma unroll
                    for (int i = 0; i < 4; i++) x[i] = k + (f + i) * parts < n_inputs ? load4(x0 + 4 * (h + f + i) * parts) : all4(0.f);
                    if constexpr (F != PLAIN) {
                        constexpr int E = F == ONE ? 1 : 4; float4 y[4][E];                                                           // (the four rows' factors)
#pragma unroll
                        for (int i = 0; i < 4; i++)
#pragma unroll
                            for (int e = 0; e < E; e++) { const int at = k + (f + i) * parts; y[i][e] = at >= n_inputs ? all4(0.f) : F == ASKED ? own().asked(g, at, 4 * q + e) : own().factors(g, at, 4 * q + e); }
#pragma unroll
                        for (int i = 0; i < 4; i++) {
                            const float t[4] = {c[f + i].x, c[f + i].y, c[f + i].z, c[f + i].w};
#pragma unroll
                            for (int e = 0; e < 4; e++) {
                                const float4& w = y[i][e % E];
                                v[e] = fmaf(t[e], x[i].x * w.x, v[e]); v[4 + e] = fmaf(t[e], x[i].y * w.y, v[4 + e]); v[8 + e] = fmaf(t[e], x[i].z * w.z, v[8 + e]); v[12 + e] = fmaf(t[e], x[i].w * w.w, v[12 + e]);
                            }
                        }
                        continue;
                    }
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const float z[4] = {x[i].x, x[i].y, x[i].z, x[i].w};
#pragma unroll
                        for (int j = 0; j < 4; j++) { v[4 * j] = fmaf(c[f + i].x, z[j], v[4 * j]); v[4 * j + 1] = fmaf(c[f + i].y, z[j], v[4 * j + 1]); v[4 * j + 2] = fmaf(c[f + i].z, z[j], v[4 * j + 2]); v[4 * j + 3] = fmaf(c[f + i].w, z[j], v[4 * j + 3]); }
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 4; j++) store4(sV + ((4 * g + j) * parts + p) * cols + 4 * q, make_float4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]));
        }
    }
    // The step in logs, where a sum was too small to be sure of beside inputs that lost digits
    __device__ __forceinline__ void exactly() const {
        const int r = tid & (T.rows - 1);
        for (int q = tid >> lt; r < rows && q < quads; q += NT >> lt) { const float4 x = own().logs_of(r, q); float* const e = input(r, 4 * q); e[0] = x.x; e[4] = x.y; e[8] = x.z; e[12] = x.w; }
        __syncthreads();
        for (int q = tid >> lt; r < rows && q < outs; q += NT >> lt) {
            float y[4];
#pragma unroll
            for (int j = 0; j < 4; j++) if constexpr (Own::SCALED) y[j] = own().exact(r, 4 * q + j); else y[j] = exact_sum(input(r, 0), 4, matrix + out0 + 4 * q + j, n_outputs, n_inputs);
            store4(own().row_at(r) + out0 + 4 * q, make_float4(y[0], y[1], y[2], y[3]));
        }
    }
};

// Where a session's values lie, in one block: every kind of them (a level's, or a region's, of a sample) has a room of so many units of UNIT floats. Made again of no more they go where they were, as all do
// while evidence is only added; of more, behind all others. taken: the units so far; waste: those of these that nobody has any more
constexpr int UNIT = 16;
struct Rooms {
    struct Room { int at = -1, size = 0; };
    std::vector<Room> of; int64_t taken = 0, waste = 0;
    static int64_t units(int64_t rows, int width) { return (rows * width + UNIT - 1) / UNIT; }
    void clear(size_t many) { of.assign(many, Room{}); taken = waste = 0; }
    bool worn() const { return waste > taken / 2; }                      // (better to begin anew)
    int take(int64_t i, int64_t size) {
        Room& r = of[i];
        if (r.size < size) { waste += r.size; r = {(int)taken, (int)size}; taken += size; }
        return r.at;
    }
    // the block, with room for all: twice as large at least where it was too small, `first` units at first; `used` of the old one's go along
    void grow(torch::Tensor& values, int64_t used, int64_t first, const at::TensorOptions& options) const {
        const int64_t had = values.defined() ? values.numel() / UNIT : 0;
        if (taken <= had && had) return;
        const torch::Tensor old = std::move(values); values = torch::empty({UNIT * std::max({taken, 2 * had, first, (int64_t)1})}, options);
        if (used) TORCH_CHECK(cudaMemcpyAsync(values.data_ptr<float>(), old.const_data_ptr<float>(), 4 * UNIT * used, cudaMemcpyDeviceToDevice, at::cuda::getCurrentCUDAStream()) == cudaSuccess, "a session's values");
    }
};

// How the steps of a question are cut: what they are at most, then what a CTA makes at once
struct Cut {
    static constexpr int TILES = 3;                                      // rows at once: 4, 8 or 16
    int inputs = 4, outputs = 4, edges = 1;                              // the most of a sum, of a row
    std::vector<int> splits; int levels = 0;                             // log2 of how many outputs a step may make at most, from all on; the levels
    std::vector<std::array<int64_t, TILES>> most, all, now;              // for each of those, and so many rows, the most steps of a level; all levels'; this level's so far
    int tile = 4, fit = 0, smem = 0; bool kept = false; int64_t G = 1;

    // widest: the most nodes there are
    void begin(int widest) {
        int k = 6;
        while (1 << k < widest) k++;
        splits = {k}; while (k > 6 || k > 4 && 4ll * widest << k > PARAMETERS) splits.push_back(--k);
        most.assign(splits.size(), {1, 1, 1}); all.assign(splits.size(), {0, 0, 0}); now = all;
    }
    // some rows of a sum of so many outputs (1: what is none)
    void add(int64_t rows, int out) { for (size_t k = 0; k < splits.size(); k++) for (int t = 0; t < TILES; t++) now[k][t] += ((rows + (4 << t) - 1) >> (2 + t)) * ((out + (1 << splits[k]) - 1) >> splits[k]); }
    void add_sum(int in, int out, int64_t rows) { inputs = std::max(inputs, in); outputs = std::max(outputs, out); add(rows, out); }
    void add_steps(int64_t steps) { for (auto& n : now) for (int64_t& x : n) x += steps; }
    void level() { levels++; for (size_t k = 0; k < splits.size(); k++) for (int t = 0; t < TILES; t++) { most[k][t] = std::max(most[k][t], now[k][t]); all[k][t] += now[k][t]; now[k][t] = 0; } }

    // room(bytes) -> {the CTAs of so much shared memory that run together, the SMs}; bytes(rows, outputs, kept): a CTA's; least: the fewest CTAs wanted. false: there is no room for one
    template <class Room, class Bytes> bool divide(Room room, Bytes bytes, int64_t least) {
        auto outs = [&](size_t k) { return std::min(1 << splits[k], outputs); };
        double best = 1e300; size_t of = 0; int turn = 0;
        for (size_t k = 0; k < splits.size(); k++) for (int t = 0; t < TILES; t++) {
            const int rows = 4 << t, out = outs(k), parts = most_parts(inputs, out / 4); const auto [f1, sms] = room(bytes(rows, out, false));
            if (!f1) break;
            // What it takes, roughly, thousand cycles: a level as long as a step at least, or as its steps take turns. A step: what every one does, its terms, the parameters' ways from the device, the products
            // (fitted to every such cut of fifteen questions on an sm_120, chains' and trees', of 64 to 1,024 latents and 1 to 16 samples: the one chosen was 6% slower than the best at most)
            const int lanes = most_lanes(edges, rows * inputs / 4); const double steps = all[k][t], beside = std::max(1., std::min<double>(steps / std::max(levels, 1), f1) / sms);
            const double time = std::max<double>(levels, steps / f1) * (8 + std::ceil(rows * inputs / (4. * NT)) * (1 + std::ceil(edges / (double)(MEETS * lanes))) + 0.3 * std::ceil(inputs / (8. * parts)) + rows * inputs / 1000. * out / NT * beside);
            if (time < best) { best = time; of = k; turn = t; fit = f1; }
        }
        if (!fit) return false;
        const int64_t wants = std::max<int64_t>(3 * most[of][turn], least);                  // (the next levels' CTAs beside a level's)
        tile = 4 << turn; outputs = outs(of); smem = bytes(tile, outputs, false);
        const int f1 = room(bytes(tile, outputs, true)).first;
        if (f1 >= std::min<int64_t>(fit, wants)) { kept = true; fit = f1; smem = bytes(tile, outputs, true); }
        G = std::max<int64_t>(1, std::min<int64_t>(fit, wants));
        return true;
    }
    int steps_of(int64_t rows, int outs) const { return (rows + tile - 1) / tile * ((outs + outputs - 1) / outputs); }
};

}  // namespace

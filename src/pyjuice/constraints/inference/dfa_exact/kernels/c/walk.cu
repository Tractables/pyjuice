// The `input @ block` top-down step on compact values (`kernels/prod_top_down/input_block.py`, `_input_block_top_down_kernel`):
// the right operand R over [t + 1, t2) of a launch's children,
//     O_R[q, j] = log sum over the parents, and over the entries (i, class) leading to q at boundary t, of
//                 mass + O_out[i, j],
// a sample's terms those of its live columns i (a dead one's parent lane holds nothing).
//
// Two kernels per launch:
//   `ibtd_terms_kernel`, a CTA per (boundary t of the launch, sample, live column q at t + 1), its warps a segment of
//   the list each (counted, then written at the warps' before it, 32 entries at a time):
//   the entries of q's predecessor list that the sample sums -- i live at t, and the observed class if the sample
//   observes t, else (under a session's per-sample inputs, `classes`) a class the sample allows there: a ruled-out
//   class's mass is -inf, its term adds nothing --, in the list's order, as (i's place among the sample's live
//   columns, class) packed in 32 bits (the class in the low `xb`, as few as the classes need) at q's own place in a
//   copy of the list per sample (`terms`), and
//   their number (`cnt`); every program of the main kernel would otherwise
//   walk the whole list, mostly dead entries under evidence. The last CTA of a (boundary, sample) then orders its live
//   columns by their terms, most first (`perm`): a warp's lanes sum about as many (a column of many predecessors next
//   to columns of few kept 3 of 4 threads waiting, without evidence) -- unless the sample's lanes are few --, and where
//   its token is missing lists the codes its terms read, ascending (`codes`, `ncodes`), every term's code then its
//   rank there: every CTA of the main kernel (a node tile's children) at the boundary reads the same terms;
//   `ibtd_kernel`, a CTA per (node tile's children, sample) -- or per 8 samples, a warp each, when a sample's lanes are
//   few --: stages the children's parents' lanes of the sample and the parents' class masses (or an observed token's
//   log-probability) in shared memory, children minor -- a missing token's of the listed codes alone, by rank (the
//   others are never read) --,
//   then a thread per (lane, G children) sums the lane's terms for
//   each of them -- in the Triton kernel's order and with its arithmetic (`tri_exp`, `tri_log`), so the values are the
//   same bit for bit whichever thread sums them -- and writes it, or log-adds it to the value there (`add`). Parents
//   whose values the query keeps once are read by slot, every entry of the list (`once`), as the Triton kernel does.

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <math_constants.h>

#include "tri_math.cuh"
#include "../../../../../utils/c/launch_note.cuh"

#define WTILE 16           // a node tile's rows (`common.NODE_TILE`)
#define WIPT 2             // items per thread at once when the sums run over several parents
#define TW 256             // `ibtd_terms_kernel`: threads, a live column per CTA
#define SORT_BINS 256      // live columns ordered by min(terms, 255)
#define TU 8               // `ibtd_terms_kernel`: a warp's chunks of 32 entries read at once

namespace {

using namespace tri;

// A class's CODE at a boundary (`kernels/transitions/forms.py`, EnumeratedTokens): a stored class's column of the class-mass
// table, or -1 - e for the e-th enumerated token live at the boundary (its mass its token's own probability). The
// staged masses of a child run over the Cs stored columns, then the boundary's enumerated tokens: code x sits at
// `x >= 0 ? x : Cs + (-1 - x)`, which is what a packed term carries.
__device__ __forceinline__ int code_index(int x, int Cs) {
    return x >= 0 ? x : Cs + (-1 - x);
}

struct TermArgs {
    const int* tlist;      // [T]: the launch's boundaries t
    WIdx ecum;             // [T + 1]: the entries of the boundaries before, of one sample's copy
    const int* pred_ptr;   // [n, W + 1]
    const int* pred_col;
    const int* pred_x;     // every entry's class code
    const int* code;       // [n, C]: every class's code at every boundary
    WIdx obs;              // [B, n]: observed classes, -1 where missing
    const int* ccount;     // [B * (n + 1)]
    WIdx cstart;
    const int* ccolumns;
    const int* crank;      // [B, n + 1, W]
    int* terms;
    int* cnt;              // [T, B, W]: by live column's place
    int* perm;             // [T, B, W]: the live columns' places, most terms first (none: not ordered)
    int* done;             // [T, B]: CTAs done (0 between launches)
    int* codes;            // [T, B, mw]: where a sample's token is missing, the codes its terms read, ascending
    int* ncodes;           // [T, B]: ... their number
    int B, n, W, C, Cs, xb, mw, none;   // xb: a term's mass-index bits; mw: the codes (`none`: 0, where there would be padding)
    const int* pred_class;     // every entry's class (`classes`)
    const signed char* allowed;   // [Be, n, C]: the classes a sample allows where its token is missing (`classes`)
    long long a_stride;        // a sample's flags apart (0: one set for every sample)
    int classes, nothing;
};

__global__ void __launch_bounds__(TW) ibtd_terms_kernel(TermArgs a) {
    __shared__ int bins[SORT_BINS];
    __shared__ int last;
    __shared__ int wkept[TW / 32];                                        // every warp's kept entries
    const int ti = blockIdx.z, b = blockIdx.y, n = a.n, W = a.W;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int t = a.tlist[ti];
    const long long row_q = (long long)b * (n + 1) + t + 1, sb = (long long)ti * a.B + b;
    const int cq = a.ccount[row_q];
    const int rq = blockIdx.x;                                            // a CTA per live column
    const int oc = (int)a.obs[(long long)b * n + t];
    const int* pp = a.pred_ptr + (long long)t * (W + 1);
    const long long E = a.ecum[ti + 1] - a.ecum[ti];
    int* tb = a.terms + a.ecum[ti] * a.B + (long long)b * E - pp[0];     // a list's terms at its first entry's place
    if (rq < cq) {
        const int q = a.ccolumns[a.cstart[row_q] + rq];
        const int e0 = pp[q], e1 = pp[q + 1];
        int* out = tb + e0;
        const int code_oc = oc >= 0 ? a.code[(long long)t * a.C + oc] : -1;   // the observed class's code
        const int* rank = a.crank + ((long long)b * (n + 1) + t) * W;
        const signed char* allowed = a.classes ? a.allowed + (long long)b * a.a_stride + (long long)t * a.C : nullptr;
        // the warps' segments of the list, whole chunks of 32 entries each, in order
        const int seg = ((e1 - e0 + 31) / 32 + TW / 32 - 1) / (TW / 32) * 32;
        const int s0 = min(e1, e0 + warp * seg), s1 = min(e1, s0 + seg);
        auto term = [&](int e, bool& ok, int& pk) {                       // entry e: kept, and its packed term
            ok = false;
            pk = 0;
            if (e < s1) {
                const int x = a.pred_x[e], ri = rank[a.pred_col[e]];
                const bool cls = oc >= 0 || allowed == nullptr || allowed[a.pred_class[e]] != 0;
                ok = (oc < 0 || x == code_oc) && ri >= 0 && cls;
                pk = (int)(((unsigned)ri << a.xb) | (unsigned)code_index(x, a.Cs));
            }
        };
        int kept = 0;                                                     // pass 1: the warp's kept entries
        for (int base = s0; base < s1; base += 32 * TU) {                 // (TU chunks' reads in flight at once)
            bool ok[TU];
            int pk[TU];
#pragma unroll
            for (int u = 0; u < TU; ++u) term(base + u * 32 + lane, ok[u], pk[u]);
#pragma unroll
            for (int u = 0; u < TU; ++u) kept += __popc(__ballot_sync(0xffffffffu, ok[u]));
        }
        if (lane == 0) wkept[warp] = kept;
        __syncthreads();
        int at = 0, total = 0;                                            // the warps' before it, and every one's
#pragma unroll
        for (int w = 0; w < TW / 32; ++w) {
            at += w < warp ? wkept[w] : 0;
            total += wkept[w];
        }
        for (int base = s0; base < s1; base += 32 * TU) {                 // pass 2: written in the list's order
            bool ok[TU];
            int pk[TU];
#pragma unroll
            for (int u = 0; u < TU; ++u) term(base + u * 32 + lane, ok[u], pk[u]);
#pragma unroll
            for (int u = 0; u < TU; ++u) {
                const unsigned m = __ballot_sync(0xffffffffu, ok[u]);
                if (ok[u]) out[at + __popc(m & ((1u << lane) - 1u))] = pk[u];
                at += __popc(m);
            }
        }
        if (tid == 0) a.cnt[sb * W + rq] = total;
    }
    // the last CTA of the (boundary, sample): its live columns by their terms, most first, and a missing token's codes
    if (a.perm == nullptr && oc >= 0) return;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(a.done + sb, 1) == (int)gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid == 0) a.done[sb] = 0;
    const int* cnt = a.cnt + sb * W;
    if (oc < 0) {
        extern __shared__ unsigned used[];                                // [NW]: the codes read; [NW + 1]: the
        const int NW = (a.mw + 31) / 32, xmask = (1 << a.xb) - 1;        // marked codes before a word
        int* wpre = reinterpret_cast<int*>(used + NW);
        const int* cols = a.ccolumns + a.cstart[row_q];
        for (int w = tid; w < NW; w += TW) used[w] = 0u;
        __syncthreads();
        for (int r = warp; r < cq; r += TW / 32) {                        // a warp a live column's terms
            const int* ent = tb + pp[cols[r]];
            const int m = __ldcg(cnt + r);
            for (int s = lane; s < m; s += 32) {
                const int x = __ldcg(ent + s) & xmask;
                atomicOr(used + (x >> 5), 1u << (x & 31));
            }
        }
        __syncthreads();
        if (warp == 0) {                                                  // the words' prefix of marked codes
            int run = 0;
            for (int w0 = 0; w0 < NW; w0 += 32) {
                const int w = w0 + lane, c = w < NW ? __popc(used[w]) : 0;
                int incl = c;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int y = __shfl_up_sync(0xffffffffu, incl, off);
                    if (lane >= off) incl += y;
                }
                if (w < NW) wpre[w] = run + incl - c;
                run += __shfl_sync(0xffffffffu, incl, 31);
            }
            if (lane == 0) wpre[NW] = run;
        }
        __syncthreads();
        int* codes = a.codes + sb * a.mw;
        for (int w = tid; w < NW; w += TW) {                              // the list, ascending
            unsigned m = used[w];
            for (int at = wpre[w]; m != 0u; ++at, m &= m - 1u) codes[at] = w * 32 + __ffs(m) - 1;
        }
        if (tid == 0) a.ncodes[sb] = wpre[NW];
        for (int r = warp; r < cq; r += TW / 32) {                        // every term's code its rank there
            int* ent = tb + pp[cols[r]];
            const int m = __ldcg(cnt + r);
            for (int s = lane; s < m; s += 32) {
                const int pk = __ldcg(ent + s), x = pk & xmask;
                ent[s] = (pk & ~xmask) | (wpre[x >> 5] + __popc(used[x >> 5] & ((1u << (x & 31)) - 1u)));
            }
        }
    }
    if (a.perm == nullptr) return;
    for (int i = tid; i < SORT_BINS; i += TW) bins[i] = 0;
    __syncthreads();
    for (int r = tid; r < cq; r += TW) atomicAdd(&bins[SORT_BINS - 1 - min(__ldcg(cnt + r), SORT_BINS - 1)], 1);
    __syncthreads();
    if (warp == 0) {                                                      // the bins' firsts: an exclusive scan
        int v[SORT_BINS / 32], sum = 0;
#pragma unroll
        for (int k = 0; k < SORT_BINS / 32; ++k) { v[k] = bins[lane * (SORT_BINS / 32) + k]; sum += v[k]; }
        int incl = sum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, incl, off);
            if (lane >= off) incl += y;
        }
        int run = incl - sum;
#pragma unroll
        for (int k = 0; k < SORT_BINS / 32; ++k) { bins[lane * (SORT_BINS / 32) + k] = run; run += v[k]; }
    }
    __syncthreads();
    int* perm = a.perm + sb * W;
    for (int r = tid; r < cq; r += TW)
        perm[atomicAdd(&bins[SORT_BINS - 1 - min(__ldcg(cnt + r), SORT_BINS - 1)], 1)] = r;
}

struct IbArgs {
    const float* element_flows;
    float* temp_flows;
    float* node_flows;
    const float* node_mars;
    const float* class_mars;
    WIdx obs;
    const int* mass_row;
    const int* mass_stride;
    const int* pred_ptr;
    const int* pred_col;
    const int* pred_x;     // every entry's class code
    const int* code;       // [n, C]: every class's code at every boundary
    const int* tok_ptr;    // [n + 1]: the enumerated tokens live at boundary t are tok_ptr[t] .. tok_ptr[t + 1]
    const int* eidx;       // ... their columns of eprobs
    const float* eprobs;   // [parameter rows, num_enum]: every enumerated token's probability under every row
    const int* prow;       // [rows of class_mars]: every row's parameter row
    const float* lognorm;  // [rows of class_mars]: every row's log Z (per-sample masses)
    const float* enum_logw;   // [B or 1, enumerated tokens + 1]: every enumerated token's log weight per sample
    const int* width;
    const int* iv_of;
    WIdx iv_info;
    const int* iv_table;
    const int* once_iv;
    WIdx coff;
    const int* ccount;
    WIdx cstart;
    const int* ccolumns;
    const int* children;   // [children, 4]: row, region, add, -
    const int* tiles;      // [tiles * 16]
    const int* ptr;
    const int* parents;    // [parents, 7]: out row, input node, t, child row, child region, t2, -
    WIdx reg_offset, reg_width, reg_first;
    const int* t2i;        // [n]: a boundary's place in the launch's (`ibtd_terms_kernel`)
    WIdx ecum;
    const int* terms;
    const int* cnt;
    const int* perm;
    const int* codes;      // [T, B, mw]: a missing token's codes its terms read, by rank (`ibtd_terms_kernel`)
    const int* ncodes;
    long long out_first, out_width, temp_width;
    long long team_floats;   // a team's shared memory (floats, a multiple of 4)
    int B, n, W, C, Cs, mw, num_enum, logw_stride, input_start, subs, tn, lp_ld, xb;   // mw: staged masses a child
    int sample, logw, c_kind, out_temp, c_full, out_full;
    int ms;                  // the codes a unit's staged masses take (the main kernel's: its terms' alone, by rank)
    int* defer;              // [2 + 2 x units]: the units deferred, the deferred kernel's CTAs done, then (CTA, sample)s
};

template <int G>
__device__ __forceinline__ void load_g(const float* p, float* v) {       // G consecutive floats (16 B aligned at 4)
    if constexpr (G == 4) {
        const float4 f = *reinterpret_cast<const float4*>(p);
        v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
    } else {
#pragma unroll
        for (int c = 0; c < G; ++c) v[c] = p[c];
    }
}

#define WTEAMS 8           // samples a CTA of warp teams takes (256 threads)

// A CTA's static shared memory (`WARPS`: a team's own per sample)
template <bool WARPS>
struct IbShared {
    int c[WTILE];                              // the CTA's children (-1: none)
    long long dst[WTILE];                      // where a child's row starts (`node_flows` / `temp_flows`)
    long long op[WARPS ? WTEAMS : 1][WTILE];   // where its parent's row starts (a team's parent r)
    long long mrow[WARPS ? WTEAMS : 1][WTILE]; // its parent's class masses (the team's sample's)
    long long erow[WARPS ? WTEAMS : 1][WTILE]; // ... its enumerated tokens' probabilities (`eprobs`), a missing token's
    float elz[WARPS ? WTEAMS : 1][WTILE];      // ... and their log Z (per-sample inputs)
};

// One unit: the children of CTA `bx` (TN of a node tile) for sample `b`, by a team of `nt` threads (`tid` its own) --
// a thread per (lane, G of the children) item. A missing token's terms read the masses of the codes of the sample's
// list (`a.codes`), staged by rank. `COMPACT` (the main kernel's): `a.ms` of them at most -- a unit reading more, or a
// kept-once parent's every entry (by slot: every code staged by its index), is DEFERRED (`a.defer`), for
// `ibtd_deferred_kernel`. Both sum a unit's terms in the same order with the same arithmetic.
template <int G, bool WARPS, bool COMPACT>
__device__ __forceinline__ void ibtd_unit(const IbArgs& a, const int bx, const int b, const int team, const int tid,
                                          const int nt, float* sm, IbShared<WARPS>& sh) {
    int* s_c = sh.c;
    long long* s_dst = sh.dst;
    const int n = a.n, B = a.B, W = a.W, Cs = a.Cs, MW = a.mw, TN = a.tn;
    const int tile = bx / a.subs, sub = bx - tile * a.subs;
    const int c0 = a.tiles[(long long)tile * WTILE];                   // the tile's first: its interval, parents, add
    const int f0 = a.ptr[c0], R = a.ptr[c0 + 1] - f0;
    const int t = a.parents[(long long)f0 * 7 + 2], t2 = a.parents[(long long)f0 * 7 + 5];
    const int add = a.children[(long long)c0 * 4 + 2];
    const int kc = a.iv_of[(t + 1) * (n + 1) + t2], kp = a.iv_of[t * (n + 1) + t2];
    if (threadIdx.x < TN) {
        const int c = a.tiles[(long long)tile * WTILE + sub * TN + threadIdx.x];
        s_c[threadIdx.x] = c;
        if (c >= 0) {
            const long long row = a.children[(long long)c * 4], reg = a.children[(long long)c * 4 + 1];
            s_dst[threadIdx.x] = a.c_kind == 0 ? a.reg_offset[reg] + (row - a.reg_first[reg]) * a.reg_width[reg]
                                               : row * a.temp_width;
        }
    }
    __syncthreads();                                                      // (the last barrier of the whole CTA)
    if (b >= B) return;
    const long long lane0 = a.coff[(long long)kc * (B + 1) + b];
    const long long lc = a.coff[(long long)kc * (B + 1) + b + 1] - lane0;   // the sample's lanes of a child's row
    if (lc <= 0) return;
    const long long base_p = a.coff[(long long)kp * (B + 1) + b];
    const long long row_t = (long long)b * (n + 1) + t, row_e = (long long)b * (n + 1) + t2;
    const int ci = a.ccount[row_t], ce = a.ccount[row_e];
    const long long st_t = a.cstart[row_t], st_q = a.cstart[row_t + 1], st_j = a.cstart[row_e];
    const int lp = ci * ce;
    const int X = t2 == n ? 1 : a.width[t2];
    const long long cpos = a.c_full ? -1 : a.iv_info[(long long)kc * 3 + 1];
    const long long opos = a.out_full ? -1 : a.iv_info[(long long)kp * 3 + 1];
    const bool once = a.once_iv[kp] != 0;
    const int oc = (int)a.obs[(long long)b * n + t];
    const int* pp = a.pred_ptr + (long long)t * (W + 1);
    const int ti = a.t2i[t];
    const long long sb = (long long)ti * B + b;
    const int* terms = a.terms + a.ecum[ti] * B + (long long)b * (a.ecum[ti + 1] - a.ecum[ti]) - pp[0];
    const int* cnt = a.cnt + sb * W;
    const int* perm = a.perm != nullptr ? a.perm + sb * W : nullptr;
    const float* src = a.out_temp ? a.temp_flows : a.element_flows;
    float* O = sm + (long long)team * a.team_floats;                     // [lp_ld][TN]: the parents' lanes
    float* M = O + (long long)a.lp_ld * TN;                               // [MW][TN]: their masses, by rank
    float* own = M + (long long)(COMPACT ? a.ms : MW) * TN;               // [TN]: an observed token's log-prob
    long long* op_ = sh.op[team];
    long long* mrow = sh.mrow[team];
    long long* erow = sh.erow[team];
    float* elz = sh.elz[team];
    const int tk = a.tok_ptr[t], ecount = a.tok_ptr[t + 1] - tk;          // the boundary's enumerated tokens
    const int code_oc = oc >= 0 ? a.code[(long long)t * a.C + oc] : -1;
    auto sync = [&]() {
        if constexpr (WARPS) __syncwarp();
        else __syncthreads();
    };
    auto defer = [&]() {                                                  // (COMPACT) for the deferred kernel
        if (tid == 0) {
            const int at = atomicAdd(a.defer, 1);
            a.defer[2 + 2 * at] = bx;
            a.defer[3 + 2 * at] = b;
        }
    };
    if (COMPACT && oc < 0 && once) {                                      // every entry: every code it reads
        defer();
        return;
    }

    // a missing token's terms read the codes of the sample's list alone (by rank), but a kept-once block's every entry
    const int* codes = a.codes + sb * MW;
    const int nu = oc < 0 && !once ? a.ncodes[sb] : 0;
    if (COMPACT && nu > a.ms) {                                           // more codes than its staging takes
        defer();
        return;
    }

    // code x's mass for child k at the staged parent (`_entry_mass`'s arithmetic, in its order)
    auto mass_of = [&](int k, int x) -> float {
        float v = -CUDART_INF_F;
        if (s_c[k] >= 0) {
            if (x < Cs) {
                v = a.class_mars[mrow[k] * Cs + x];
            } else if (x - Cs < ecount) {
                const int ei = x - Cs;
                v = tri_log(a.eprobs[erow[k] + a.eidx[tk + ei]]);
                if (a.logw) v = v + a.enum_logw[(long long)b * a.logw_stride + tk + ei] - elz[k];
            }
        }
        return v;
    };

    // the children's parents r: their rows, masses and lanes of the sample in shared memory (-inf for no child)
    auto stage = [&](int r) {
        if (tid < TN) {
            const int c = s_c[tid];
            own[tid] = -CUDART_INF_F;
            if (c >= 0) {
                const long long p = (long long)a.ptr[c] + r;
                const long long row = a.parents[p * 7], u = a.parents[p * 7 + 1];
                op_[tid] = a.out_temp ? row * a.temp_width : (row - a.out_first) * a.out_width;
                const long long k = u - a.input_start;
                const long long mr = (long long)a.mass_row[k] + (a.sample ? (long long)b * a.mass_stride[k] : 0);
                mrow[tid] = mr;
                if (oc >= 0) own[tid] = a.node_mars[u * B + b];
                else if (ecount > 0) {                                    // (its enumerated tokens' masses)
                    erow[tid] = (long long)a.prow[mr] * a.num_enum;
                    if (a.logw) elz[tid] = a.lognorm[mr];
                }
            }
        }
        sync();
        if (!once)
            for (int e = tid; e < TN * lp; e += nt) {
                const int k = e / lp, l = e - k * lp;
                O[(long long)l * TN + k] = s_c[k] >= 0 ? src[op_[k] + base_p + l] : -CUDART_INF_F;
            }
        if (oc < 0 && !once)
            for (int e = tid; e < TN * nu; e += nt) {                    // the list's codes, by rank
                const int k = e / nu, i = e - k * nu;
                M[i * TN + k] = mass_of(k, codes[i]);
            }
        else if (!COMPACT && oc < 0)
            for (int e = tid; e < TN * MW; e += nt) {                    // every code by its index (a kept-once
                const int k = e / MW, x = e - k * MW;                     // block's entries): stored columns, then
                M[x * TN + k] = mass_of(k, x);                            // enumerated tokens
            }
        sync();
    };

    // item e: its lane (the sample's live columns at t + 1 in `perm`'s order, then the exit's) and children
    const int NG = TN / G;
    auto item = [&](long long e, int& l, int& q, int& j, int& k0) {
        const int g = (int)(e % NG);
        const long long rest = e / NG;
        const int rj = (int)(rest % ce), rq = perm != nullptr ? perm[rest / ce] : (int)(rest / ce);
        l = rq * ce + rj;
        q = a.ccolumns[st_q + rq];
        j = a.ccolumns[st_j + rj];
        k0 = g * G;
    };

    // an item's terms of parent r (the staged one), for each of its G children
    auto accumulate = [&](long long e, float* mx, float* acc) {
        int l, q, j, k0;
        item(e, l, q, j, k0);
        const int rq = l / ce, rj = l - rq * ce;
        if (cpos >= 0 && a.iv_table[cpos + (long long)q * X + j] < 0) return;     // a hole: -inf
        float ov[G], mv[G];
        if (oc >= 0) load_g<G>(own + k0, mv);
        if (!once) {
            const float* ob = O + (long long)rj * TN + k0;
            const int* ent = terms + pp[q];
            const int m = cnt[rq];
            const int xmask = (1 << a.xb) - 1;
            for (int s = 0; s < m; ++s) {
                const int pk = ent[s], ri = (int)((unsigned)pk >> a.xb), x = pk & xmask;
                if (opos >= 0 && a.iv_table[opos + (long long)a.ccolumns[st_t + ri] * X + j] < 0) continue;
                load_g<G>(ob + (long long)ri * ce * TN, ov);
                if (oc < 0) load_g<G>(M + x * TN + k0, mv);               // (x: the code's rank)
#pragma unroll
                for (int c = 0; c < G; ++c) lse_one_exp(mx[c], acc[c], mv[c] + ov[c]);
            }
        } else {                                                          // the one block kept once, by slot
            for (int s = pp[q]; s < pp[q + 1]; ++s) {
                const int i = a.pred_col[s], x = a.pred_x[s];
                if (oc >= 0 && x != code_oc) continue;
                long long sl = (long long)i * X + j;
                if (opos >= 0) sl = a.iv_table[opos + sl];
                if (sl < 0) continue;
                if (oc < 0) load_g<G>(M + code_index(x, Cs) * TN + k0, mv);
#pragma unroll
                for (int c = 0; c < G; ++c)
                    if (s_c[k0 + c] >= 0) lse_one_exp(mx[c], acc[c], mv[c] + src[op_[k0 + c] + sl]);
            }
        }
    };

    auto store = [&](long long e, const float* mx, const float* acc) {                // (a hole: no term, -inf)
        int l, q, j, k0;
        item(e, l, q, j, k0);
#pragma unroll
        for (int c = 0; c < G; ++c) {
            if (s_c[k0 + c] < 0) continue;
            float val = tri_log(acc[c]) + (mx[c] == -CUDART_INF_F ? 0.0f : mx[c]);
            float* dst = (a.c_kind == 0 ? a.node_flows : a.temp_flows) + s_dst[k0 + c] + lane0 + l;
            if (add) val = log_add(*dst, val);
            *dst = val;
        }
    };

    const long long items = lc * NG;
    if (R == 1) {
        stage(0);
        for (long long e = tid; e < items; e += nt) {
            float mx[G], acc[G];
#pragma unroll
            for (int c = 0; c < G; ++c) { mx[c] = -CUDART_INF_F; acc[c] = 0.0f; }
            accumulate(e, mx, acc);
            store(e, mx, acc);
        }
        return;
    }
    for (long long e0 = 0; e0 < items; e0 += (long long)nt * WIPT) {
        float mx[WIPT][G], acc[WIPT][G];
#pragma unroll
        for (int s = 0; s < WIPT; ++s)
#pragma unroll
            for (int c = 0; c < G; ++c) { mx[s][c] = -CUDART_INF_F; acc[s][c] = 0.0f; }
        for (int r = 0; r < R; ++r) {
            sync();                                                       // (the previous parent's values read)
            stage(r);
#pragma unroll
            for (int s = 0; s < WIPT; ++s) {
                const long long e = e0 + (long long)s * nt + tid;
                if (e < items) accumulate(e, mx[s], acc[s]);
            }
        }
#pragma unroll
        for (int s = 0; s < WIPT; ++s) {
            const long long e = e0 + (long long)s * nt + tid;
            if (e < items) store(e, mx[s], acc[s]);
        }
    }
}

// A CTA per (TN children of a node tile, sample), or with `WARPS` per (TN children, 8 samples), a warp each (a sample's
// lanes few: one CTA each would leave most threads idle): the units with the codes of their masses staged alone
template <int G, bool WARPS>
__global__ void __launch_bounds__(256) ibtd_kernel(IbArgs a) {
    extern __shared__ float sm[];
    __shared__ IbShared<WARPS> sh;
    const int team = WARPS ? threadIdx.x >> 5 : 0;                        // a team sums one sample
    const int tid = WARPS ? threadIdx.x & 31 : threadIdx.x, nt = WARPS ? 32 : blockDim.x;
    const int b = WARPS ? blockIdx.y * (blockDim.x >> 5) + team : blockIdx.y;
    ibtd_unit<G, WARPS, true>(a, blockIdx.x, b, team, tid, nt, sm, sh);
}

// The units `ibtd_kernel` deferred, every code of their masses staged: CTAs over the list (a CTA a unit at a time);
// the last CTA done leaves the list's count zero for the next launch
template <int G>
__global__ void __launch_bounds__(256) ibtd_deferred_kernel(IbArgs a) {
    extern __shared__ float sm[];
    __shared__ IbShared<false> sh;
    const int count = a.defer[0];
    if (count == 0) return;                                               // (the list and its counter left zero)
    for (int u = blockIdx.x; u < count; u += gridDim.x) {
        __syncthreads();                                                  // (the previous unit's shared memory read)
        ibtd_unit<G, false, false>(a, a.defer[2 + 2 * u], a.defer[3 + 2 * u], 0, threadIdx.x, blockDim.x, sm, sh);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(a.defer + 1, 1) == (int)gridDim.x - 1) {           // every CTA has read the count
            a.defer[0] = 0;
            a.defer[1] = 0;
        }
    }
}

}  // namespace

// Shared memory of a CTA of `tn` children: their parents' lanes (`lp_ld` each), masses (`mw`: the stored columns and a
// boundary's most enumerated tokens) and observed log-probabilities (`prod_top_down._input_block_cuda` sizes the CTAs
// by the same rule)
static int64_t ibtd_smem(int64_t tn, int64_t lp_ld, int64_t mw) {
    return (4 * tn * (lp_ld + mw + 1) + 15) / 16 * 16;
}

// ... of `ibtd_kernel`'s, the masses of `ms` codes a child
static int64_t ibtd_smem_compact(int64_t tn, int64_t lp_ld, int64_t ms) {
    return (4 * tn * (lp_ld + ms + 1) + 15) / 16 * 16;
}

// The current device's SMs (kept per device)
static int num_sms() {
    static int sms[64] = {0};
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    if (sms[dev % 64] == 0) C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms[dev % 64], cudaDevAttrMultiProcessorCount, dev));
    return sms[dev % 64];
}

// The most dynamic shared memory a CTA of kernel `f` may take on the current device (its opt-in less the kernel's
// static), the attribute set once per device and kernel (`most`, zeros at first). Every launch asks this, however little
// it takes: the default limit, 48 KB, counts the STATIC with the dynamic, so `IbShared<true>`'s 3776 B leave a warp team
// 45376 B, under the 45 KB `_input_block_cuda` allows it
template <typename F>
static int64_t kernel_allowed(int64_t* most, F f) {
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    int64_t& kept = most[dev % 64];
    if (kept == 0) {
        int optin = 0;
        cudaFuncAttributes fa;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, (const void*)f));
        const int dyn = optin - (int)fa.sharedSizeBytes;
        C10_CUDA_CHECK(cudaFuncSetAttribute((const void*)f, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn));
        kept = (int64_t)dyn;
    }
    return kept;
}

template <int G>
static int64_t ibtd_deferred_allowed() {
    static int64_t most[64] = {0};
    return kernel_allowed(most, ibtd_deferred_kernel<G>);
}

// ... of `ibtd_kernel<G, WARPS>`
template <int G, bool WARPS>
static int64_t ibtd_allowed() {
    static int64_t most[64] = {0};
    return kernel_allowed(most, ibtd_kernel<G, WARPS>);
}

// ... of `ibtd_terms_kernel`
static int64_t ibtd_terms_allowed() {
    static int64_t most[64] = {0};
    return kernel_allowed(most, ibtd_terms_kernel);
}

// The most dynamic shared memory of a CTA of one child with every code staged (a deferred unit's):
// `_input_block_cuda`'s limit for the CTAs of parent rows too wide for 45 KB
int64_t ibtd_smem_max() {
    return ibtd_deferred_allowed<1>();
}

// One launch: `tiles` (int32, 16 per node tile) with `subs` CTAs of `tn` children per tile (`threads` each), every
// sample (`warps`: 8 a CTA, a warp each); `tlist` / `t2i` / `ecum` the launch's boundaries (see TermArgs), `terms` /
// `cnt` / `perm` / `done` / `codes` / `ncodes` the work space (B x ecum[T], T x B x W, T x B x W, T x B, T x B x mw,
// T x B int32; `done` zero), `sort`: the
// live columns summed in `perm`'s order (or in their own); `cq_max` a sample's most live columns at t + 1 over them,
// `lp_ld` at least a sample's lanes of a parent's row; `ms` the codes a unit's staged masses take in `ibtd_kernel`'s
// CTAs, `defer` the deferred units' list (int32, at least 2 + 2 x units; its first two zero, and left zero),
// `defer_ctas` the deferred kernel's CTAs (0: as many as the device holds at once; at most one a unit)
void ibtd_cuda(torch::Tensor element_flows, torch::Tensor temp_flows, torch::Tensor node_flows,
               torch::Tensor node_mars, torch::Tensor obs_class, torch::Tensor class_mars, torch::Tensor mass_row,
               torch::Tensor mass_stride, torch::Tensor pred_ptr, torch::Tensor pred_col, torch::Tensor pred_x,
               torch::Tensor width, torch::Tensor iv_of, torch::Tensor iv_info, torch::Tensor iv_table,
               torch::Tensor once_iv, torch::Tensor coff, torch::Tensor ccount, torch::Tensor cstart,
               torch::Tensor ccolumns, torch::Tensor crank, torch::Tensor children, torch::Tensor tiles,
               torch::Tensor ptr, torch::Tensor parents, torch::Tensor reg_offset, torch::Tensor reg_width,
               torch::Tensor reg_first, torch::Tensor tlist, torch::Tensor t2i, torch::Tensor ecum,
               torch::Tensor terms, torch::Tensor cnt, torch::Tensor perm, torch::Tensor done, torch::Tensor codes,
               torch::Tensor ncodes, int64_t out_first, int64_t out_width, int64_t temp_width, int64_t B, int64_t n,
               int64_t W, int64_t C,
               int64_t input_start, int64_t subs, int64_t tn, int64_t threads, bool warps, bool sort,
               int64_t lp_ld, int64_t cq_max, bool sample, int64_t c_kind, bool out_temp, bool c_full,
               bool out_full, torch::Tensor code, torch::Tensor tok_ptr, torch::Tensor eidx, torch::Tensor eprobs,
               torch::Tensor prow, torch::Tensor lognorm, torch::Tensor enum_logw, int64_t Cs, int64_t mw,
               int64_t num_enum, int64_t logw_stride, bool logw, torch::Tensor pred_class, torch::Tensor allowed,
               int64_t a_stride, bool classes, int64_t ms, torch::Tensor defer, int64_t defer_ctas) {
    TORCH_CHECK(node_flows.scalar_type() == torch::kFloat32 && element_flows.scalar_type() == torch::kFloat32 &&
                temp_flows.scalar_type() == torch::kFloat32 && node_mars.scalar_type() == torch::kFloat32 &&
                class_mars.scalar_type() == torch::kFloat32 && eprobs.scalar_type() == torch::kFloat32 &&
                lognorm.scalar_type() == torch::kFloat32 && enum_logw.scalar_type() == torch::kFloat32,
                "ibtd_cuda: fp32 values");
    TORCH_CHECK(tn >= 1 && tn <= WTILE && subs * tn <= WTILE && (tn < 4 || tn % 4 == 0),
                "ibtd_cuda: 1, 2 or a multiple of 4 children a CTA, at most 16 a tile");
    TORCH_CHECK(threads == 128 || threads == 256, "ibtd_cuda: 128 or 256 threads");
    TORCH_CHECK(!warps || threads / 32 <= WTEAMS, "ibtd_cuda: at most 8 warp teams");
    TORCH_CHECK(mw >= Cs && mw >= 1, "ibtd_cuda: the staged masses hold every stored column");
    TORCH_CHECK(!classes || allowed.scalar_type() == torch::kInt8, "ibtd_cuda: int8 class flags");
    int xb = 1;                                                     // a term's mass-index bits, its place the rest
    while ((1LL << xb) < mw) ++xb;
    TORCH_CHECK(xb < 32 && W < (1LL << (32 - xb)), "ibtd_cuda: a term packs (place, mass index) in 32 bits");
    const int64_t ntiles = tiles.numel() / WTILE;
    const int T = (int)tlist.numel();
    if (ntiles == 0 || B == 0 || T == 0 || cq_max == 0) return;
    TORCH_CHECK(ms >= 1 && ms <= mw, "ibtd_cuda: 1 to mw codes a unit's staged masses");
    TORCH_CHECK(defer.scalar_type() == torch::kInt32 && defer.is_contiguous() &&
                defer.numel() >= 2 + 2 * ntiles * subs * B, "ibtd_cuda: int32 room for every unit deferred");
    auto stream = at::cuda::getCurrentCUDAStream();
    TermArgs ta{i32(tlist, "tlist"), widx(ecum), i32(pred_ptr, "pred_ptr"), i32(pred_col, "pred_col"),
                i32(pred_x, "pred_x"), i32(code, "code"), widx(obs_class), i32(ccount, "ccount"), widx(cstart),
                i32(ccolumns, "ccolumns"), i32(crank, "crank"), terms.data_ptr<int>(), cnt.data_ptr<int>(),
                sort ? perm.data_ptr<int>() : nullptr, done.data_ptr<int>(), codes.data_ptr<int>(),
                ncodes.data_ptr<int>(), (int)B, (int)n, (int)W, (int)C, (int)Cs, xb, (int)mw, 0,
                classes ? i32(pred_class, "pred_class") : nullptr,
                classes ? (const signed char*)allowed.data_ptr<int8_t>() : nullptr, (long long)a_stride,
                classes ? 1 : 0, 0};
    const size_t tsmem = 4 * (2 * ((mw + 31) / 32) + 1);                 // (its last CTAs' marked codes)
    TORCH_CHECK((int64_t)tsmem <= ibtd_terms_allowed(), "ibtd_cuda: ", mw, " codes, more than the term lists' CTAs mark");
    PJ_NOTE(ibtd_terms_kernel, dim3((unsigned)cq_max, (unsigned)B, (unsigned)T), dim3(TW), tsmem, false, ta);
    ibtd_terms_kernel<<<dim3((unsigned)cq_max, (unsigned)B, (unsigned)T), TW, tsmem, stream>>>(ta);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    IbArgs a;
    std::memset(&a, 0, sizeof a);                       // (its padding too: a recording looks for addresses in it, `launch_note.cuh`)
    a.element_flows = element_flows.data_ptr<float>();
    a.temp_flows = temp_flows.data_ptr<float>();
    a.node_flows = node_flows.data_ptr<float>();
    a.node_mars = node_mars.data_ptr<float>();
    a.class_mars = class_mars.data_ptr<float>();
    a.obs = widx(obs_class);
    a.mass_row = i32(mass_row, "mass_row");
    a.mass_stride = i32(mass_stride, "mass_stride");
    a.pred_ptr = i32(pred_ptr, "pred_ptr");
    a.pred_col = i32(pred_col, "pred_col");
    a.pred_x = i32(pred_x, "pred_x");
    a.code = i32(code, "code");
    a.tok_ptr = i32(tok_ptr, "tok_ptr");
    a.eidx = i32(eidx, "eidx");
    a.eprobs = eprobs.data_ptr<float>();
    a.prow = i32(prow, "prow");
    a.lognorm = lognorm.data_ptr<float>();
    a.enum_logw = enum_logw.data_ptr<float>();
    a.width = i32(width, "width");
    a.iv_of = i32(iv_of, "iv_of");
    a.iv_info = widx(iv_info);
    a.iv_table = i32(iv_table, "iv_table");
    a.once_iv = i32(once_iv, "once_iv");
    a.coff = widx(coff);
    a.ccount = i32(ccount, "ccount");
    a.cstart = widx(cstart);
    a.ccolumns = i32(ccolumns, "ccolumns");
    a.children = i32(children, "children");
    a.tiles = i32(tiles, "tiles");
    a.ptr = i32(ptr, "ptr");
    a.parents = i32(parents, "parents");
    a.reg_offset = widx(reg_offset);
    a.reg_width = widx(reg_width);
    a.reg_first = widx(reg_first);
    a.t2i = i32(t2i, "t2i");
    a.ecum = widx(ecum);
    a.terms = terms.data_ptr<int>();
    a.cnt = cnt.data_ptr<int>();
    a.perm = sort ? perm.data_ptr<int>() : nullptr;
    a.codes = codes.data_ptr<int>();
    a.ncodes = ncodes.data_ptr<int>();
    a.out_first = out_first;
    a.out_width = out_width;
    a.temp_width = temp_width;
    a.B = (int)B;
    a.n = (int)n;
    a.W = (int)W;
    a.C = (int)C;
    a.Cs = (int)Cs;
    a.mw = (int)mw;
    a.num_enum = (int)num_enum;
    a.logw_stride = (int)logw_stride;
    a.input_start = (int)input_start;
    a.subs = (int)subs;
    a.tn = (int)tn;
    a.lp_ld = (int)lp_ld;
    a.xb = xb;
    a.sample = sample;
    a.logw = logw;
    a.c_kind = (int)c_kind;
    a.out_temp = out_temp;
    a.c_full = c_full;
    a.out_full = out_full;
    a.ms = (int)ms;
    a.defer = defer.data_ptr<int>();
    a.team_floats = ibtd_smem_compact(tn, lp_ld, ms) / 4;
    const int64_t smem = 4 * a.team_floats * (warps ? threads / 32 : 1);
    const int64_t smem_full = ibtd_smem(tn, lp_ld, mw);
    const int64_t units = ntiles * subs * B;
    const dim3 grid((unsigned)(ntiles * subs), (unsigned)(warps ? (B + threads / 32 - 1) / (threads / 32) : B));
    // the units, then the ones they deferred (CTAs as many as the device holds at once, at most one a unit)
#define IBTD_LAUNCH(GG, WW) \
    do { \
        TORCH_CHECK(smem <= (ibtd_allowed<GG, WW>()), "ibtd_cuda: ", smem, \
                    " bytes of dynamic shared memory, more than the device takes"); \
        pj_note::launch(ibtd_kernel<GG, WW>, grid, dim3((unsigned)threads), (size_t)smem, false, a); \
        ibtd_kernel<GG, WW><<<grid, (unsigned)threads, (size_t)smem, stream>>>(a); \
    } while (0)
#define IBTD_DEFERRED(GG) \
    do { \
        TORCH_CHECK(smem_full <= ibtd_deferred_allowed<GG>(), "ibtd_cuda: ", smem_full, \
                    " bytes of dynamic shared memory, more than the device takes"); \
        int per_sm = 0; \
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, ibtd_deferred_kernel<GG>, (int)threads, \
                                                                     (size_t)smem_full)); \
        const int64_t most = defer_ctas > 0 ? defer_ctas : std::max(per_sm, 1) * (int64_t)num_sms(); \
        const int64_t ctas = std::min<int64_t>(units, most); \
        pj_note::launch(ibtd_deferred_kernel<GG>, dim3((unsigned)ctas), dim3((unsigned)threads), (size_t)smem_full, false, a); \
        ibtd_deferred_kernel<GG><<<(unsigned)ctas, (unsigned)threads, (size_t)smem_full, stream>>>(a); \
    } while (0)
    if (warps) {
        if (tn % 4 == 0) IBTD_LAUNCH(4, true);
        else if (tn == 2) IBTD_LAUNCH(2, true);
        else IBTD_LAUNCH(1, true);
    } else {
        if (tn % 4 == 0) IBTD_LAUNCH(4, false);
        else if (tn == 2) IBTD_LAUNCH(2, false);
        else IBTD_LAUNCH(1, false);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (tn % 4 == 0) IBTD_DEFERRED(4);
    else if (tn == 2) IBTD_DEFERRED(2);
    else IBTD_DEFERRED(1);
#undef IBTD_LAUNCH
#undef IBTD_DEFERRED
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

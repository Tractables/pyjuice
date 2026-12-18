// LatentSoftEvidence's kernels (`latent_softevi.py`). FORWARD: node_mars[off + i, b] = E[b, lvid(i), nid(i) / g] for the
// layer's nodes i -- the evidence [B, V, L] turned into the circuit's [nodes, batch] rows. A CTA a tile of 64 nodes x 64
// samples through shared memory: read along the nodes (a warp 32 nodes of one sample: one 128-byte line where their
// latent ids are consecutive), written along the samples (a warp 32 samples of one node). The Triton kernels they replace
// put their lanes along the batch: each lane's 4-byte access a whole evidence row apart. BACKWARD (the evidence's
// gradient asked): grad[b, lvid(i), nid(i) / g] = the node's linear flow -- the same tiles the other way round; g > 1: a
// group's nodes added (atomically: the buffer zeroed by the caller).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

constexpr int TN = 64, TB = 64, NT = 256;   // a tile's nodes, samples; a CTA's threads

__global__ void __launch_bounds__(NT) lsevi_fw_kernel(const float* __restrict__ E, float* __restrict__ nm,
                                                      const long* __restrict__ vids, const long* __restrict__ vmap,
                                                      const long* __restrict__ nids, long off, int n, int B, long row,
                                                      long EL, int g) {
    __shared__ float t[TN][TB + 1];
    __shared__ long src[TN];                                             // (a node's entry in a sample's row; -1: none)
    const int i0 = blockIdx.x * TN, b0 = blockIdx.y * TB, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    if (tid < TN) {
        const int i = i0 + tid;
        src[tid] = i < n ? vmap[vids[i]] * EL + nids[i] / g : -1;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < TB / (NT / 32); r++) {                           // warp w: samples w, w + 8, ..; lanes the nodes
        const int bb = w + (NT / 32) * r, b = b0 + bb;
#pragma unroll
        for (int h = 0; h < TN / 32; h++) {
            const int ii = 32 * h + lane;
            const long s = src[ii];
            t[ii][bb] = (b < B && s >= 0) ? __ldg(E + (long)b * row + s) : 0.f;
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < TN / (NT / 32); r++) {                           // warp w: nodes w, w + 8, ..; lanes the samples
        const int ii = w + (NT / 32) * r, i = i0 + ii;
        if (i >= n) continue;
#pragma unroll
        for (int h = 0; h < TB / 32; h++) {
            const int bb = 32 * h + lane, b = b0 + bb;
            if (b < B) nm[(off + i) * (long)B + b] = t[ii][bb];
        }
    }
}

// (LOG: the flows stored as their logs; ADD: a slot shared by a group's nodes)
template <bool LOG, bool ADD>
__global__ void __launch_bounds__(NT) lsevi_bw_kernel(const float* __restrict__ nf, float* __restrict__ G,
                                                      const long* __restrict__ vids, const long* __restrict__ vmap,
                                                      const long* __restrict__ nids, long off, int n, int B, long row,
                                                      long EL, int g) {
    __shared__ float t[TN][TB + 1];
    __shared__ long dst[TN];                                             // (a node's entry in a sample's row; -1: none)
    const int i0 = blockIdx.x * TN, b0 = blockIdx.y * TB, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    if (tid < TN) {
        const int i = i0 + tid;
        dst[tid] = i < n ? vmap[vids[i]] * EL + nids[i] / g : -1;
    }
#pragma unroll
    for (int r = 0; r < TN / (NT / 32); r++) {                           // warp w: nodes w, w + 8, ..; lanes the samples
        const int ii = w + (NT / 32) * r, i = i0 + ii;
#pragma unroll
        for (int h = 0; h < TB / 32; h++) {
            const int bb = 32 * h + lane, b = b0 + bb;
            float v = 0.f;
            if (i < n && b < B) {
                v = __ldg(nf + (off + i) * (long)B + b);
                if (LOG) v = expf(v);
            }
            t[ii][bb] = v;
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < TB / (NT / 32); r++) {                           // warp w: samples w, w + 8, ..; lanes the nodes
        const int bb = w + (NT / 32) * r, b = b0 + bb;
        if (b >= B) continue;
#pragma unroll
        for (int h = 0; h < TN / 32; h++) {
            const int ii = 32 * h + lane;
            const long d = dst[ii];
            if (d >= 0) {
                float* const p = G + (long)b * row + d;
                if (ADD) atomicAdd(p, t[ii][bb]);
                else *p = t[ii][bb];
            }
        }
    }
}

}  // namespace

// E [B, V, L] float32 contiguous; node_mars [nodes, B] float32 contiguous; vids (the layer's, one variable a node),
// var_idmapping, nids int64; rows off .. off + n - 1 of node_mars written, every sample
void lsevi_forward(torch::Tensor E, torch::Tensor node_mars, torch::Tensor vids, torch::Tensor vmap, torch::Tensor nids,
                   int64_t off, int64_t n, int64_t g) {
    TORCH_CHECK(E.is_cuda() && E.scalar_type() == torch::kFloat32 && E.is_contiguous() && E.dim() == 3, "E");
    TORCH_CHECK(node_mars.is_cuda() && node_mars.scalar_type() == torch::kFloat32 && node_mars.is_contiguous(), "node_mars");
    TORCH_CHECK(vids.scalar_type() == torch::kInt64 && vmap.scalar_type() == torch::kInt64 &&
                nids.scalar_type() == torch::kInt64 && vids.is_contiguous() && nids.is_contiguous(), "the tables");
    TORCH_CHECK(vids.numel() == nids.numel() && nids.numel() >= n, "one variable a node");
    const c10::cuda::CUDAGuard guard(E.device());
    const int B = (int)node_mars.size(1);
    if (n == 0 || B == 0) return;
    TORCH_CHECK(E.size(0) == B, "E's batch");
    const dim3 grid((unsigned)((n + TN - 1) / TN), (unsigned)((B + TB - 1) / TB));
    lsevi_fw_kernel<<<grid, NT, 0, at::cuda::getCurrentCUDAStream()>>>(
        E.data_ptr<float>(), node_mars.data_ptr<float>(), vids.data_ptr<int64_t>(), vmap.data_ptr<int64_t>(),
        nids.data_ptr<int64_t>(), (long)off, (int)n, B, (long)(E.size(1) * E.size(2)), (long)E.size(2), (int)g);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// node_flows [nodes, B] float32 contiguous (logs where `logspace`); G [B, V, L] float32 contiguous (zeroed where g > 1)
void lsevi_backward(torch::Tensor node_flows, torch::Tensor G, torch::Tensor vids, torch::Tensor vmap, torch::Tensor nids,
                    int64_t off, int64_t n, int64_t g, bool logspace) {
    TORCH_CHECK(G.is_cuda() && G.scalar_type() == torch::kFloat32 && G.is_contiguous() && G.dim() == 3, "G");
    TORCH_CHECK(node_flows.is_cuda() && node_flows.scalar_type() == torch::kFloat32 && node_flows.is_contiguous(),
                "node_flows");
    TORCH_CHECK(vids.scalar_type() == torch::kInt64 && vmap.scalar_type() == torch::kInt64 &&
                nids.scalar_type() == torch::kInt64 && vids.is_contiguous() && nids.is_contiguous(), "the tables");
    TORCH_CHECK(vids.numel() == nids.numel() && nids.numel() >= n, "one variable a node");
    const c10::cuda::CUDAGuard guard(G.device());
    const int B = (int)node_flows.size(1);
    if (n == 0 || B == 0) return;
    TORCH_CHECK(G.size(0) == B, "G's batch");
    const dim3 grid((unsigned)((n + TN - 1) / TN), (unsigned)((B + TB - 1) / TB));
    auto go = [&](auto k) {
        k<<<grid, NT, 0, at::cuda::getCurrentCUDAStream()>>>(
            node_flows.data_ptr<float>(), G.data_ptr<float>(), vids.data_ptr<int64_t>(), vmap.data_ptr<int64_t>(),
            nids.data_ptr<int64_t>(), (long)off, (int)n, B, (long)(G.size(1) * G.size(2)), (long)G.size(2), (int)g);
    };
    if (logspace) {
        if (g > 1) go(lsevi_bw_kernel<true, true>); else go(lsevi_bw_kernel<true, false>);
    } else {
        if (g > 1) go(lsevi_bw_kernel<false, true>); else go(lsevi_bw_kernel<false, false>);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("lsevi_forward", &lsevi_forward, "LatentSoftEvidence forward: the evidence's tiled transpose into node_mars");
    m.def("lsevi_backward", &lsevi_backward, "LatentSoftEvidence backward: node flows' tiled transpose into the evidence's gradient");
}

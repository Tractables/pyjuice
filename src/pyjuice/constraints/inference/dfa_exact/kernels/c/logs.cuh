// Sums of numbers kept as their log2, whatever their size: what the kernels of a chain's queries share (chain.cu, prefix.cu).
//
// A string's tokens may be improbable by hundreds of bits, and so may a constraint's: every sum is relative to its own largest term. A large
// one adds exponentials in fp32, and is made again in logs where it is so small that what fp32 lost would count.
#pragma once

namespace {

constexpr float NEG = -__builtin_inff();
constexpr float LOG2E = 1.4426950408889634f, LN2 = 0.6931471805599453f;
constexpr unsigned FULL = 0xffffffffu;
// sums of exponentials relative to a largest, 2^100 times as large, none under 2^-126: with all its digits from 2^-90 on (what was lost is
// under 2^-24 of it, of thousands of terms)
constexpr float UP1 = 100.f, SURE1 = 0x1p-90f;

__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// log2 of a positive normal number (or NaN), to an absolute 2^-22.6 as log2f's of numbers past 1, in fewer instructions
__device__ __forceinline__ float lg(float x) {
    const int i = __float_as_int(x), e = (i - 0x3f3504f3) >> 23;
    float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(__int_as_float(i - (e << 23))));
    return y + ((float)e + (x - x));
}
__device__ __forceinline__ float shx(float v, int o) { return __shfl_xor_sync(FULL, v, o); }
// floats as integers of the same order (its own inverse but for NaN, past them all), for the warp's one-instruction maximum
__device__ __forceinline__ int ordered(float x) { const int i = __float_as_int(x); return i ^ (i >> 31 & 0x7fffffff); }
__device__ __forceinline__ float wmax(float v) { const int i = __reduce_max_sync(FULL, ordered(v)); return __int_as_float(i ^ (i >> 31 & 0x7fffffff)); }
__device__ __forceinline__ float2 two(float x, float y) { return make_float2(x, y); }
__device__ __forceinline__ float4 all4(float x) { return make_float4(x, x, x, x); }
__device__ __forceinline__ float4 add4(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
// a running log2 sum: 2^m a, m its largest term so far (LOW: none). A NaN among the terms: NaN
constexpr float LOW = -1e30f;
struct Acc {
    float m, a;
    __device__ __forceinline__ void clear() { m = LOW; a = 0.f; }
    __device__ __forceinline__ void add(float x) { const float d = x - m, s = ex2(-fabsf(d)); a = d > 0.f ? fmaf(a, s, 1.f) : a + s; m = fmaxf(m, x); }
    __device__ __forceinline__ void add(const Acc& o) { const float d = o.m - m, s = ex2(-fabsf(d)); a = d > 0.f ? fmaf(a, s, o.a) : fmaf(o.a, s, a); m = fmaxf(m, o.m); }
    __device__ __forceinline__ float log() const { const float y = m + lg(a); return a == 0.f ? NEG : y; }
};
// the sum over the lanes of a warp
__device__ __forceinline__ float lanes_log(Acc s) {
    const float m = wmax(s.m);
    float a = s.a * ex2(s.m - m);
#pragma unroll
    for (int o = 16; o; o >>= 1) a += shx(a, o);
    return Acc{m, a}.log();
}

}  // namespace

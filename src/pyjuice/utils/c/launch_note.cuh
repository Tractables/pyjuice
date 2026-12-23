// How an extension's launches are seen by `pyjuice.utils.launches` while a launch site is recorded: `PJ_NOTE(kernel, grid, block, shared memory,
// dependent, arguments..)` ahead of a launch says what it launches, `PJ_NOTE_UNSEEN()` ahead of one that cannot be kept (a cooperative one) that it is
// made. Nothing of a launch changes, and with no recording underway the cost is a branch. The extension exports `set_note`. Every 8 bytes of a
// structure among the arguments are looked at for an address: it must hold no padding nobody wrote (which may hold a stale one: the launch would
// not be kept).
#pragma once

#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <tuple>

namespace pj_note {

// (function, grid [3], block [3], shared memory, a programmatic dependent, how many arguments (-1: a launch that cannot be kept), their sizes, where they are)
using Note = void (*)(void*, const unsigned*, const unsigned*, size_t, int, int, const size_t*, const void* const*);
inline Note note = nullptr;
inline const bool* underway = nullptr;                                   // whether a recording is

template <class... P, class... A>
void launch(void (*kernel)(P...), dim3 grid, dim3 block, size_t shared, bool dependent, const A&... a) {
    if (underway == nullptr || !*underway) return;
    cudaFunction_t f;
    C10_CUDA_CHECK(cudaGetFuncBySymbol(&f, reinterpret_cast<const void*>(kernel)));
    const unsigned g[3] = {grid.x, grid.y, grid.z}, b[3] = {block.x, block.y, block.z};
    const std::tuple<P...> as(static_cast<P>(a)...);                     // (as the kernel takes them)
    std::apply([&](const P&... p) {
        const size_t sizes[] = {sizeof(P)...};
        const void* const at[] = {static_cast<const void*>(&p)...};
        note(f, g, b, shared, dependent ? 1 : 0, static_cast<int>(sizeof...(P)), sizes, at);
    }, as);
}

inline void unseen() {
    if (underway != nullptr && *underway) note(nullptr, nullptr, nullptr, 0, 0, -1, nullptr, nullptr);
}

inline void set_note(uintptr_t f, uintptr_t recording) {
    note = reinterpret_cast<Note>(f);
    underway = reinterpret_cast<const bool*>(recording);
}

}  // namespace pj_note

#define PJ_NOTE(kernel, grid, block, shared, dependent, ...) pj_note::launch(kernel, grid, block, shared, dependent, __VA_ARGS__)
#define PJ_NOTE_UNSEEN() pj_note::unseen()

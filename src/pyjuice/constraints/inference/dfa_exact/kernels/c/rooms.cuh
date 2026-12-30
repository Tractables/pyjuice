// Where a session's values lie, on the host (prefix.cu, which this is a part of): what every kind of sweep keeps from question to question.
#pragma once

namespace {

// One block: every kind of them (a level's, or a region's, of a sample) has a room of so many units of `unit` floats. Made again of no more they go where they were, as all do while evidence is only added; of
// more, behind all others. taken: the units so far; waste: those of these that nobody has any more; needed: those that the values of every kind fill, as they were made last
constexpr int UNIT = 16;
struct Rooms {
    static inline int64_t LARGE = 1 << 26;                               // bytes of a block that is no longer doubled, but grows by an eighth; of more, only half of them needed, all is made anew too, in a smaller one
    struct Room { int at = -1, size = 0, need = 0; };
    std::vector<Room> of; int64_t taken = 0, waste = 0, needed = 0; int unit = UNIT;
    static int64_t units(int64_t rows, int width) { return (rows * width + UNIT - 1) / UNIT; }
    void clear(size_t many, int unit1 = UNIT) { of.assign(many, Room{}); taken = waste = needed = 0; unit = unit1; }
    bool worn() const { return waste > taken / 2 || taken * unit * 4 > LARGE && needed < taken / 2; }                  // (better to begin anew)
    // of the first rooms those that `stays` says stay where they are, the others go, and all after them; of `many` from here on
    void keep(const std::vector<char>& stays, size_t many) {
        of.resize(std::max(many, stays.size())); taken = needed = 0; int64_t all = 0;
        for (size_t i = 0; i < of.size(); i++) {
            if (i >= stays.size() || !stays[i]) { of[i] = Room{}; continue; }
            taken = std::max<int64_t>(taken, of[i].at + of[i].size); all += of[i].size; needed += of[i].need;
        }
        waste = taken - all;
    }
    int take(int64_t i, int64_t size) {
        Room& r = of[i];
        if (r.size < size) { waste += r.size; needed -= r.need; r = {(int)taken, (int)size, 0}; taken += size; }
        needed += size - r.need; r.need = (int)size;
        return r.at;
    }
    // the block, with room for all, and for more where it was too small: `first` units at first; `used` of the old one's go along (none: it goes first)
    void grow(torch::Tensor& values, int64_t used, int64_t first, const at::TensorOptions& options) const {
        const int64_t had = values.defined() ? values.numel() / unit : 0, large = LARGE / (4 * unit), least = std::max({taken, first, (int64_t)1});
        const bool small = taken > had || !had, loose = !used && had > large && had > 2 * least;
        if (!small && !loose) return;
        const int64_t size = loose ? least + std::min(least, large) : std::max(least, had + std::max(std::min(had, large), had / 8));
        torch::Tensor old = std::move(values);
        if (!used) old = torch::Tensor();
        values = torch::empty({unit * size}, options);
        if (used) TORCH_CHECK(cudaMemcpyAsync(values.data_ptr<float>(), old.const_data_ptr<float>(), 4 * unit * used, cudaMemcpyDeviceToDevice, at::cuda::getCurrentCUDAStream()) == cudaSuccess, "a session's values");
    }
    std::array<int64_t, 3> told(const torch::Tensor& values) const { return {taken, waste, values.defined() ? values.numel() / unit : 0}; }                 // (for tests)
};

}  // namespace

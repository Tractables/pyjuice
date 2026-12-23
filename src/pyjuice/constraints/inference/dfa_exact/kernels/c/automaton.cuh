// An automaton as the host steps through it for a chain's queries (`..queries.chain.live_moves`; chain.cu, prefix.cu): the states from which a
// string can still be accepted, each one's moves by token class. A large automaton's states have thousands of classes, most of which lead
// nowhere: the moves are kept, not the table.
#pragma once
#include <torch/extension.h>
#include <algorithm>
#include <vector>

namespace {

struct Automaton {
    std::vector<int64_t> first;                                          // a state's first move [states + 1]
    std::vector<int> classes, to, place;                                 // a move's class, in order, and next state; a state's column at a boundary [boundaries][states] (-1: none)
    int states = 0, start = 0;                                           // the last state is the dead one, which has no moves; `start`: where strings begin

    Automaton() = default;
    // [states + 1] int64, [moves], [moves], [boundaries][states] int32, on the host
    explicit Automaton(const std::vector<torch::Tensor>& t) {
        TORCH_CHECK(t.size() == 4, "an automaton: four tables");
        const torch::Tensor f = t[0].to(torch::kLong).contiguous();
        first.assign(f.data_ptr<int64_t>(), f.data_ptr<int64_t>() + f.numel());
        for (int i = 0; i < 3; i++) {
            const torch::Tensor x = t[i + 1].to(torch::kInt).contiguous();
            (i == 0 ? classes : i == 1 ? to : place).assign(x.data_ptr<int>(), x.data_ptr<int>() + x.numel());
        }
        states = (int)first.size() - 1;
        start = std::find(place.begin(), place.begin() + states, 0) - place.begin();
    }
    // the state after a token of class k
    int after(int s, int k) const {
        const int* const c = classes.data(); const int* const end = c + first[s + 1]; const int* const i = std::lower_bound(c + first[s], end, k);
        return i != end && *i == k ? to[i - c] : states - 1;
    }
    int column(int64_t boundary, int s) const { return place[boundary * states + s]; }
    // f(class, column) of every move of s to a state that has a column at the boundary
    template <class F> void each(int s, int64_t boundary, F f) const {
        const int* const at = place.data() + boundary * states;
        for (int64_t e = first[s]; e < first[s + 1]; e++) { const int q = at[to[e]]; if (q >= 0) f(classes[e], q); }
    }
};

}  // namespace

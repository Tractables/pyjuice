// The part of an automaton that a sample's slots lead to (chain.cu): what the host makes before a session's first question, some microseconds a sample, for the automaton to be one of a few columns, whatever
// it has itself. From the classes among every variable's slots (CHECK sends them) and the state that a row's strings begin at:
//
//   on    the states that the slots' tokens lead to, a boundary after another
//   back  from the last boundary, where the accepted ones are one column: of a boundary's states, those that lead to no column of the next are none, and those that lead alike by every class of the slots one. A
//         string of the slots' tokens is then accepted from each of them or from none, whatever is observed (counters far from their end, say: hundreds of states that no string of the block tells apart)
//
// A class is known by its number among those of the variable's slots, in their order, as ORDER has them.
//
// In C++ for the host's compiler alone (`reached.cpp`), which knows its vectors: where a list has up to 64 classes, as they do as a rule, and the processor AVX-512 with the instructions for bytes, a row is one of them, and the two ways
// take a third to half of the time (an EPYC 9555; 463 states, 27 classes a list, 90 rows on the way: 1.9 us a sample, 4.1 class by class)
#pragma once
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace pyjuice_reached {

// An automaton's rows, as they are asked for
struct Rows {
    const bool* accept = nullptr; int states = 0;
    virtual ~Rows() = default;
    virtual const int* of(int state) = 0;                                // every class's next state; none: nothing is accepted from there. Good until the next one is asked for
    virtual int gone() const = 0;                                        // a state that nothing is accepted from, once one is known (-1: not yet)
};
struct alignas(64) Line { uint8_t at[64]; };

// What it is found with, from one session to the next: the automaton's rows; of a set, on the way, its tables and where a variable's begin; the states of a boundary and of the next, how many they were; the numbers of a boundary's states:
// by the places of a table, or of an automaton of few states by the state itself
struct Finder {
    static constexpr int NONE = 255, MOST = 254, LOOKS = 1 << 16;        // no column; the most states of a boundary on the way, and look-ups of a set: past them it is given up
    std::shared_ptr<Rows> rows; std::vector<uint8_t> raw; std::vector<Line> lines; std::vector<int> begun, counts, here, there, starts; struct Place { int state, turn, column; }; std::vector<Place> places; std::vector<uint32_t> stamps; int turn = 0;

    void begin() { if (places.empty() || turn > (1 << 22)) { raw.resize(LOOKS); places.assign(1024, {0, 0, 0}); stamps.assign(rows->states < 65535 ? rows->states : 0, 0u); turn = 0; } }
    // state s's number among `to`, new or not; NONE: there are too many
    int number(int s, std::vector<int>& to) {
        for (unsigned h = (unsigned)s * 2654435761u >> 22;; h = (h + 1) & 1023u) {
            Place& p = places[h];
            if (p.turn != turn) { if ((int)to.size() == MOST) return NONE; p = {s, turn, (int)to.size()}; to.push_back(s); return p.column; }
            if (p.state == s) return p.column;
        }
    }
    int stamped(int s, std::vector<int>& to) {
        uint32_t& x = stamps[s];
        if (x >> 8 == (uint32_t)turn) return x & 255u;
        if ((int)to.size() == MOST) return NONE;
        x = (uint32_t)turn << 8 | (uint32_t)to.size(); to.push_back(s); return x & 255u;
    }
};

// What a session's slots lead to. A SET is a sample's slots, or those of all; a LIST one variable's of a set
class Reached {
    static constexpr int NONE = Finder::NONE, MOST = Finder::MOST;
    std::vector<int> begins, columns, at, step, bits_at;                 // the column that every row's strings begin at (-1: it has none); [sets][n + 1]; where a list's begin in `next`, and how far apart a column's are; in `bits`
    std::vector<uint8_t> next; std::vector<uint64_t> bits;               // a list's: [columns before it][its classes] where each leads; [columns before it] all of these, a bit each
    std::vector<uint16_t> classes; std::vector<int> ptr;                 // the classes among the lists' slots, in order, and where a list's begin
    bool set(Finder& f, const int* ptr, int most); bool set_512(Finder& f, const int* ptr, int most);
    void tell_512(int64_t list, int words, int* row, uint16_t* told, int8_t* to) const;
public:
    int n = 0, W = 0, kinds = 0, moves = 0, pairs = 0;                   // the variables; the most of any list: columns before or after it; classes; moves, a column and one next to it that some class leads to; the classes of all of them

    // The classes among the slots of the lists of sets of so many `variables`: `listen`, then a list after the other `hear`, which says where its `many` classes go, in order (and two more that are none)
    void listen(int64_t lists, int variables) { n = variables; kinds = 1; ptr.assign(1, 0); ptr.reserve(lists + 1); }
    uint16_t* hear(int many) {
        const size_t told = ptr.back(); if (classes.size() < told + many + 2) classes.resize(2 * (told + many + 512));                       // (more than there are: `ptr` says how many)
        kinds = many > kinds ? many : kinds; ptr.push_back((int)told + many); return classes.data() + told;
    }
    // Of every set: the rows' strings begin at `states`, a row's in its set (`own`; or one for all), or all in the only one. Whether no boundary of any has more than `most` columns, of 64
    bool find(Finder& f, const std::vector<int64_t>& states, bool own, int most);
    std::pair<std::vector<int>, std::vector<int>> found() const { return {columns, begins}; }
    // the column that a row's strings begin at (-1: it has none); how many a boundary of a set has
    int begin(int64_t row) const { return begins[begins.size() > 1 ? row : 0]; }
    int many(int64_t set, int boundary) const { return columns[set * (n + 1) + boundary]; }
    // a class's number among a list's (-1: none of its slots has it); the column that the class `k` of these leads to from column q (-1: from none, by none of them, or to none)
    int number(int64_t list, int c) const;
    int after(int64_t list, int q, int k) const { if (q < 0 || k < 0) return -1; const int to = next[at[list] + (int64_t)q * step[list] + k]; return to == NONE ? -1 : to; }
    // What the kernels are told of a list (chain.cu: `Shape`, of `W`, `moves`, `pairs`, `words` = W / 32): `row`; `told`; where the columns lead by class [W][kinds] (-1: nowhere)
    void tell(int64_t list, int words, int* row, uint16_t* told, int8_t* to) const;
};

// Whether vectors are used, and from here on are if they may be (tests: not)
bool vectors(bool use);

}  // namespace pyjuice_reached

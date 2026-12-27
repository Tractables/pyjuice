// A StepFunction for the tests (`lowrank_beam.cuh`). Output 0, the log-prior of a step's wide sum: a row of a table, by the value the row has just taken. Output 1, that of a small sum: output 0
// times a matrix, by a second stage, out of what the first one has written.
//   tensors: 0 [beams][steps][values + 1][n], the last row at step 0; 1 [n][64].  numbers: n, values, steps, the stages' CTAs
struct StepFunction {
    struct Held { int one; };
    __device__ static void ahead(const StepGiven& g, int stage, int at, int b, int step, int rows, unsigned char* shared, Held& h) { h.one = 1 + step; }
    __device__ static void run(const StepGiven& g, int stage, int at, int b, int step, int rows, const int* values, float* const* to, unsigned char* shared, Held& h, StepReady& ready) {
        const int n = (int)g.number[0], last = (int)g.number[1], steps = (int)g.number[2], ctas = (int)g.number[3 + stage], tid = threadIdx.x;
        if (!to[stage] || h.one != 1 + step) return;
        if (stage == 0) {
            const float* const T = reinterpret_cast<const float*>(g.tensor[0]) + ((long)b * steps + step) * (last + 1) * n;
            for (long i = at * 256l + tid; i < (long)rows * n; i += ctas * 256l) {
                const int row = i / n;
                to[0][i] = T[(long)(values ? *const_cast<const volatile int*>(values + row) : last) * n + i % n];
            }
        } else {
            const float* const M = reinterpret_cast<const float*>(g.tensor[1]);
            for (int i = at * 256 + tid; i < rows * 64; i += ctas * 256) {
                float u = 0.f;
                for (int c = 0; c < n; c++) u += const_cast<const volatile float*>(to[0])[(long)(i / 64) * n + c] * M[c * 64 + i % 64];
                to[1][i] = u;
            }
        }
    }
};

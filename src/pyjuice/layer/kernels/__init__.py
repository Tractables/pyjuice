"""Triton kernels for the circuit layers, split by computation phase and sparsity pattern."""

import triton
import triton.language as tl

from pyjuice.utils.kernel_launcher import triton_jit


_BROADCAST_SUM_NOTE = """
Never write a small matmul as `tl.sum(X[:,:,None] * Y[None,:,:], axis = 1)` with fp32 operands.

Triton (3.7) pattern-matches exactly that spelling -- operand order and reduction axis -- and rewrites
it into a tensor-core `tl.dot`. For fp32 operands that is wrong twice over, MEASURED with X: [M, K],
Y: [K, N], M and N >= 16:
  * K in {1, 2, 4}: the result is multiplied by 8 / K (8x, 4x, 2x). The MMA's reduction is 8 wide and
    the short dimension is padded by REPEATING it. In pyjuice this gave a log-likelihood off by ln 2
    per sum layer with fewer than 8 children per block and by ln 2 per variable for a soft-evidence
    leaf with fewer than 8 categories (both at batch >= 16), and it would have doubled the block-sparse
    parameter flows at batch 4.
  * K >= 8: a TF32 dot, which truncates the operands -- a ~6e-4 LOW bias per product that compounds
    through the layers (see `_round_to_tf32`).
These are exactly the small-tile fallback branches of kernels whose large-tile branch is a `tl.dot`,
i.e. code written to be exact fp32.

The equivalent `tl.sum(tl.trans(X)[:,:,None] * Y[:,None,:], axis = 0)` is not matched and stays in fp32
FMAs; it measured exact at every shape and costs nothing measurable. (Reducing over axis 2, swapping the
operands, or a three-operand product are not matched either -- but use the axis-0 form, so there is one
spelling to recognise.) bf16 operands are fine: the rewrite is then a bf16 dot, exact for bf16 inputs;
the one such site is marked `# broadcast-sum ok: bf16`.

`tests/misc/broadcast_sum_rewrite_test.py` forbids the spelling in the source tree and re-checks, against
the installed Triton, that the axis-0 form is still exact -- so an upgrade that starts matching it too
fails loudly instead of silently.
"""

# The forbidden spelling, on one line, as the guard test searches for it.
_BROADCAST_SUM_FORBIDDEN = r"tl\.sum\(.*\[\s*:\s*,\s*:\s*,\s*None\s*\]\s*\*.*\[\s*None\s*,\s*:\s*,\s*:\s*\].*axis\s*=\s*1\s*\)"


@triton.jit
def _round_to_tf32(x):
    # Round-to-nearest onto the TF32 grid (10 mantissa bits), for the operands of an fp32 `tl.dot`.
    #
    # A TF32 `tl.dot` hands fp32 registers to the tensor core, which ignores the low 13 mantissa bits,
    # i.e. TRUNCATES every operand toward zero. For the all-positive operands of the sum layers that is
    # a BIAS of ~6e-4 low per product, not noise -- and since a layer's output is the next layer's
    # input, it compounds with depth (an HMM lost ~2% of its flow by layer 32). Rounding first leaves the
    # truncation nothing to drop: same tensor-core speed, zero-mean error.
    #
    # Every fp32 dot in a chain needs it, not just some: a forward that truncates while the backward
    # does not makes the flows come out HIGH by the forward's bias (the two used to cancel by accident).
    #
    # The bit trick rounds the magnitude (sign-agnostic). Infinities pass through unchanged; a finite
    # value within half a TF32 ulp of FLT_MAX rounds up to inf -- far outside anything stored here.
    b = x.to(tl.uint32, bitcast = True)
    return ((b + 0x1000) & 0xFFFFE000).to(tl.float32, bitcast = True)


# The sum kernels share one maximum per column across a tile's rows and sum exp(x - max): a row whose weighted children
# all sit more than 87 nats below it would sum to 0 in fp32. So the terms are scaled by exactly 2^92 (`_scaled_exp`). A
# power of two changes no mantissa -- a row within ~80 nats of its column's maximum is summed with the same bits as
# unscaled -- and a term whose exp would underflow is formed at that scale directly, exp(x + 92 ln 2), which keeps rows
# down to ~151 nats. `_scaled_log` takes the 2^92 back out exactly before the log. A row's sum stays below FLT_MAX while
# its weights in the tile add up to less than 2^36.
_SCALE_LN = tl.constexpr(63.76954061151497)            # 92 ln 2
_SCALE_UP = tl.constexpr(4.951760157141521e+27)        # 2^92
_SCALE_DOWN = tl.constexpr(2.0194839173657902e-28)     # 2^-92
_SCALE_TINY = tl.constexpr(5.820766091346741e-11)      # 2^-34: a sum at least this, times 2^-92, is a normal float


@triton.jit
def _scaled_exp(x):
    # exp(x) * 2^92 for x <= 0 (-inf: 0): exp(x) times the power of two where exp(x) is a normal float, else exp(x + 92 ln 2)
    lo = x <= -80.0
    return tl.exp(tl.where(lo, x + _SCALE_LN, x)) * tl.where(lo, 1.0, _SCALE_UP)


@triton.jit
def _scaled_log(s):
    # log(s * 2^-92) for a sum of `_scaled_exp` terms: the power of two taken out exactly where that leaves a normal float
    big = s >= _SCALE_TINY
    return tl.log(s * tl.where(big, _SCALE_DOWN, 1.0)) - tl.where(big, 0.0, _SCALE_LN)


@triton.jit
def _logaddexp(a, b):
    # log(exp(a) + exp(b)) with no floor: a -inf side (a tile with no mass in a row, a node of probability 0) changes
    # nothing. A NaN on either side gives NaN.
    hi = tl.maximum(a, b, propagate_nan = tl.PropagateNan.ALL)
    lo = tl.minimum(a, b, propagate_nan = tl.PropagateNan.ALL)
    return tl.where(lo == -float("inf"), hi, hi + tl.log(1.0 + tl.exp(lo - hi)))

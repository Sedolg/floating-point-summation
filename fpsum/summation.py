"""Three ways to add up a list of bfloat16 numbers.

Every intermediate result is rounded to bfloat16, as if the whole computation
ran on hardware whose only floating-point type is bfloat16. The inputs must
already be bfloat16 values (round them with ``round_bf16_array`` first), so
that the only error being measured is the error of the summation itself.
"""

from __future__ import annotations

import numpy as np

from .bf16 import is_bf16, round_bf16, round_bf16_array


def _as_bf16_array(xs) -> np.ndarray:
    a = np.asarray(xs, dtype=np.float64).ravel()
    if not is_bf16(a):
        raise ValueError("inputs must already be bfloat16 values; "
                         "round them with round_bf16_array() first")
    return a


def sequential_sum(xs) -> float:
    """Add the numbers one at a time, left to right (recursive summation).

    s <- bf16(s + x) for each x. The worst-case relative error grows like
    (N - 1) * u, where u = 2**-8 is bfloat16's unit roundoff.
    """
    s = 0.0
    for x in _as_bf16_array(xs).tolist():
        s = round_bf16(s + x)
    return s


def pairwise_sum(xs) -> float:
    """Add neighbouring pairs, then pairs of those sums, and so on (tree summation).

    Level by level: [a, b, c, d, ...] -> [a+b, c+d, ...], rounding every
    sum to bfloat16, until one number is left. A level with an odd count is
    padded with an exact 0. For N a power of two this is exactly the balanced
    binary tree of depth log2(N).

    Each input passes through only about log2(N) additions, so the
    worst-case relative error grows like log2(N) * u instead of N * u.
    """
    a = _as_bf16_array(xs)
    if a.size == 0:
        return 0.0
    while a.size > 1:
        if a.size % 2:
            a = np.append(a, 0.0)
        a = round_bf16_array(a[0::2] + a[1::2])
    return float(a[0])


def kahan_sum(xs) -> float:
    """Kahan (compensated) summation, with every operation in bfloat16.

    c holds the rounding error lost by the last addition (with a minus sign)
    and is fed back into the next one:

        y = x - c          # correct the next input by the error so far
        t = s + y          # big + small: low bits of y are lost here...
        c = (t - s) - y    # ...and recovered here: (what was added) - y
        s = t

    The worst-case relative error is about 2u + N u**2. In float64 the
    N u**2 term never matters; in bfloat16 (u = 2**-8) it catches up once
    N is around 1/u**2 = 2**16.
    """
    s = 0.0
    c = 0.0
    for x in _as_bf16_array(xs).tolist():
        y = round_bf16(x - c)
        t = round_bf16(s + y)
        c = round_bf16(round_bf16(t - s) - y)
        s = t
    return s


METHODS = {
    "sequential": sequential_sum,
    "pairwise": pairwise_sum,
    "kahan": kahan_sum,
}

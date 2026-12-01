"""Round float64 values to the nearest bfloat16 value.

bfloat16 is the top half of an IEEE float32: 1 sign bit, 8 exponent bits and
7 stored fraction bits. With the implicit leading 1 that gives 8 significant
bits, so between any two consecutive powers of two there are exactly
2**7 = 128 evenly spaced bfloat16 numbers.

The rounding here is written out by hand instead of bit-twiddling so that it
reads like the definition:

    1. find the spacing (ulp) of bfloat16 numbers near x,
    2. snap x to the nearest multiple of that spacing, ties to even,
    3. overflow to +/-inf past the largest finite value.

Values are returned as ordinary Python floats / float64 arrays. Every
bfloat16 value is exactly representable in float64, so nothing is lost by
storing them that way.

Doing an addition in float64 and then rounding the result once with these
functions gives exactly the correctly rounded bfloat16 sum: float64 has far
more than twice bfloat16's precision, so the intermediate rounding to float64
can never change the final bfloat16 result. ``tests/test_bf16.py`` checks this
against exact rational arithmetic.
"""

from __future__ import annotations

import math

import numpy as np

FRACTION_BITS = 7                  # stored fraction bits
PRECISION = FRACTION_BITS + 1      # significant bits, counting the implicit 1
EMIN = -126                        # exponent of the smallest normal number
EMAX = 127                         # exponent of the largest finite number

EPS = 2.0 ** -FRACTION_BITS        # gap between 1 and the next bfloat16: 2**-7
UNIT_ROUNDOFF = EPS / 2            # max relative error of one rounding: 2**-8
MAX = (2 - EPS) * 2.0 ** EMAX      # largest finite bfloat16, ~3.39e38
MIN_NORMAL = 2.0 ** EMIN
MIN_SUBNORMAL = 2.0 ** (EMIN - FRACTION_BITS)  # 2**-133


def round_bf16(x: float) -> float:
    """Round one Python float to the nearest bfloat16 (ties to even)."""
    if x == 0.0 or not math.isfinite(x):
        return x
    _, e = math.frexp(x)                       # |x| is in [2**(e-1), 2**e)
    q = max(e - 1, EMIN) - FRACTION_BITS       # bfloat16 spacing near x is 2**q
    # x / 2**q is exact; round() on a float is round-half-to-even.
    r = math.ldexp(round(math.ldexp(x, -q)), q)
    if abs(r) > MAX:
        return math.copysign(math.inf, x)
    return math.copysign(r, x)                 # keep the sign of a rounded-to-zero x


def round_bf16_array(x) -> np.ndarray:
    """Round every element of an array to the nearest bfloat16 (ties to even)."""
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        _, e = np.frexp(x)
        q = np.maximum(e - 1, EMIN) - FRACTION_BITS
        r = np.ldexp(np.round(np.ldexp(x, -q)), q)  # np.round is half-to-even
        r = np.where(np.abs(r) > MAX, np.copysign(np.inf, x), r)
    return np.where(np.isfinite(x), r, x)


def is_bf16(x) -> bool:
    """True if every element of x is already exactly a bfloat16 value."""
    x = np.asarray(x, dtype=np.float64)
    return bool(np.array_equal(round_bf16_array(x), x, equal_nan=True))


def ulp(x: float) -> float:
    """Spacing between bfloat16 numbers at x (for x that is itself bfloat16)."""
    if x == 0.0:
        return MIN_SUBNORMAL
    _, e = math.frexp(x)
    return math.ldexp(1.0, max(e - 1, EMIN) - FRACTION_BITS)

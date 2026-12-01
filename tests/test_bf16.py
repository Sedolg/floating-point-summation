"""Check the hand-written bfloat16 rounding against two independent references:

* exact rational arithmetic (fractions.Fraction), and
* the ml_dtypes package (the bfloat16 type used by JAX).
"""

import math
from fractions import Fraction

import ml_dtypes
import numpy as np
import pytest

from fpsum.bf16 import (EMIN, EPS, FRACTION_BITS, MAX, MIN_SUBNORMAL,
                        UNIT_ROUNDOFF, is_bf16, round_bf16, round_bf16_array,
                        ulp)


def exact_round_bf16(q: Fraction) -> float:
    """Reference: round an exact rational to bfloat16 (ties to even)."""
    if q == 0:
        return 0.0
    a = abs(q)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:          # make 2**e <= |q| < 2**(e+1)
        e -= 1
    spacing = Fraction(2) ** (max(e, EMIN) - FRACTION_BITS)
    r = round(q / spacing) * spacing  # Fraction.__round__ is half-to-even
    if abs(r) > Fraction(MAX):
        return math.copysign(math.inf, q)
    return float(r)


def all_finite_bf16() -> np.ndarray:
    """Every finite bfloat16 value, as float64, sorted."""
    bits = np.arange(2**16, dtype=np.uint16)
    with np.errstate(invalid="ignore"):   # NaN bit patterns
        vals = bits.view(ml_dtypes.bfloat16).astype(np.float64)
    return np.unique(vals[np.isfinite(vals)])


def ml_round(x) -> np.ndarray:
    with np.errstate(over="ignore"):      # values past MAX become inf, as intended
        return np.asarray(x, dtype=np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def test_constants():
    assert EPS == 2.0 ** -7
    assert UNIT_ROUNDOFF == 2.0 ** -8
    assert MAX == float(ml_dtypes.finfo(ml_dtypes.bfloat16).max)
    assert EPS == float(ml_dtypes.finfo(ml_dtypes.bfloat16).eps)
    assert MIN_SUBNORMAL == float(ml_dtypes.finfo(ml_dtypes.bfloat16).smallest_subnormal)


def test_every_bf16_value_is_a_fixed_point():
    v = all_finite_bf16()
    assert np.array_equal(round_bf16_array(v), v)
    assert all(round_bf16(x) == x for x in v.tolist())


def test_ties_and_near_ties_match_ml_dtypes():
    """Midpoints between neighbours are where rounding mode matters most."""
    v = all_finite_bf16()
    mid = (v[:-1] + v[1:]) / 2           # exact in float64
    above = np.nextafter(mid, np.inf)
    below = np.nextafter(mid, -np.inf)
    for x in (mid, above, below):
        assert np.array_equal(round_bf16_array(x), ml_round(x))


def test_random_float64_matches_ml_dtypes_and_exact_reference():
    rng = np.random.default_rng(0)
    x = np.concatenate([
        rng.standard_normal(200_000) * 10.0 ** rng.integers(-40, 39, 200_000),
        rng.uniform(-1e3, 1e3, 100_000),
    ])
    ours = round_bf16_array(x)
    assert np.array_equal(ours, ml_round(x))
    sample = x[:3000].tolist()
    assert [round_bf16(t) for t in sample] == [exact_round_bf16(Fraction(t)) for t in sample]


@pytest.mark.parametrize("x, expected", [
    (257.0, 256.0),                       # tie -> even (256 = 1.0000000b x 2^8)
    (259.0, 260.0),                       # tie -> even (260 = 1.0000010b x 2^8)
    (1 + 2**-8, 1.0),                     # tie at 1 -> even
    (1 + 2**-8 + 2**-30, 1 + 2**-7),      # just above the tie: no double rounding
    (MAX * (1 + 2**-9), MAX),             # below the overflow threshold
    ((2 - 2**-8) * 2.0**127, math.inf),   # the overflow tie rounds to inf
    (-1e39, -math.inf),
    (MIN_SUBNORMAL / 2, 0.0),             # tie between 0 and the smallest subnormal
    (MIN_SUBNORMAL * 0.75, MIN_SUBNORMAL),
])
def test_specific_cases(x, expected):
    assert round_bf16(x) == expected
    assert round_bf16_array([x])[0] == expected


def test_special_values():
    assert math.isnan(round_bf16(math.nan))
    assert round_bf16(math.inf) == math.inf
    assert math.copysign(1.0, round_bf16(-0.0)) == -1.0
    assert math.copysign(1.0, round_bf16(-1e-45)) == -1.0  # rounds to -0.0
    r = round_bf16_array([math.nan, math.inf, -math.inf, -0.0])
    assert math.isnan(r[0]) and r[1] == math.inf and r[2] == -math.inf
    assert math.copysign(1.0, r[3]) == -1.0


def test_float64_add_then_round_is_correctly_rounded_bf16_add():
    """The summation code computes bf16(a + b) as round_bf16(a + b in float64).

    Check that this equals rounding the *exact* sum, including operands of
    very different sizes, where the float64 sum itself is inexact.
    """
    rng = np.random.default_rng(1)
    n = 20_000
    a = round_bf16_array(rng.standard_normal(n) * 2.0 ** rng.integers(-60, 60, n))
    b = round_bf16_array(rng.standard_normal(n) * 2.0 ** rng.integers(-60, 60, n))
    for x, y in zip(a.tolist(), b.tolist()):
        assert round_bf16(x + y) == exact_round_bf16(Fraction(x) + Fraction(y))
        assert round_bf16(x - y) == exact_round_bf16(Fraction(x) - Fraction(y))


def test_ulp_and_is_bf16():
    assert ulp(1.0) == 2.0 ** -7
    assert ulp(128.0) == 1.0
    assert ulp(256.0) == 2.0
    assert ulp(65536.0) == 512.0
    assert is_bf16([1.0, 256.0, 258.0])
    assert not is_bf16([257.0])

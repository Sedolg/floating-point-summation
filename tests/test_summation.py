import math

import ml_dtypes
import numpy as np
import pytest

from fpsum import kahan_sum, pairwise_sum, round_bf16_array, sequential_sum


def test_sequential_ones_gets_stuck_at_256():
    assert sequential_sum(np.ones(256)) == 256.0
    assert sequential_sum(np.ones(257)) == 256.0
    assert sequential_sum(np.ones(1024)) == 256.0


def test_pairwise_ones_is_exact_for_powers_of_two():
    assert pairwise_sum(np.ones(1024)) == 1024.0
    for k in range(4, 21):
        assert pairwise_sum(np.ones(2**k)) == 2.0**k


def test_pairwise_exactness_is_special_to_powers_of_two():
    # 257 ones: the last addition is 256 + 1, which is the same tie as above.
    assert pairwise_sum(np.ones(257)) == 256.0


def test_kahan_ones_is_exact_up_to_2_16_then_stuck():
    assert kahan_sum(np.ones(1024)) == 1024.0
    assert kahan_sum(np.ones(2**16)) == 2.0**16
    assert kahan_sum(np.ones(2**17)) == 2.0**16


def test_kahan_tracks_the_lost_low_bits():
    # After 256 + 1 (lost to a tie), c holds -1, so the next +1 becomes +2.
    assert kahan_sum(np.ones(258)) == 258.0
    assert sequential_sum(np.ones(258)) == 256.0


def test_sequential_matches_ml_dtypes_arithmetic():
    """ml_dtypes' own bfloat16 '+' should give the same running sum."""
    rng = np.random.default_rng(0)
    xs = round_bf16_array(rng.standard_normal(2000))
    s = ml_dtypes.bfloat16(0)
    for x in xs.astype(ml_dtypes.bfloat16):
        s = s + x
    assert float(s) == sequential_sum(xs)


def test_small_inputs():
    for f in (sequential_sum, pairwise_sum, kahan_sum):
        assert f([]) == 0.0
        assert f([3.0]) == 3.0
        assert f([1.0, 2.0, 3.0]) == 6.0


def test_rejects_non_bf16_inputs():
    for f in (sequential_sum, pairwise_sum, kahan_sum):
        with pytest.raises(ValueError):
            f([0.1])


def test_all_methods_close_on_random_data():
    rng = np.random.default_rng(0)
    xs = round_bf16_array(rng.random(4096))
    exact = math.fsum(xs)
    assert abs(pairwise_sum(xs) - exact) / exact < 0.01
    assert abs(kahan_sum(xs) - exact) / exact < 0.01
    # Sequential has already stalled at 256 (true sum is about 2048).
    assert sequential_sum(xs) == 256.0

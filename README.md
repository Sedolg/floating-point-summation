# floating-point-summation

Adding up numbers in **bfloat16** three ways: one at a time, in pairs, and with
Kahan compensation. The order of the additions changes the answer by up to
99.98%.

Add 1.0 to itself 1,024 times in bfloat16 and, depending on how you group the additions, you get:

| method | 1,024 ones | 1,048,576 ones |
|---|---:|---:|
| sequential (left to right) | **256** | **256** |
| pairwise (tree) | 1,024 | 1,048,576 |
| Kahan (compensated) | 1,024 | **65,536** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/ones_dark.png">
  <img alt="Relative error vs N for summing N ones in bfloat16. Sequential is exact up to 256, then the error climbs toward 100%. Pairwise is exact at every N. Kahan is exact up to 65,536, then the error climbs toward 100%." src="figures/ones_light.png">
</picture>

Everything is simulated in Python: each value is stored as a float64, but every
intermediate result is rounded to the nearest bfloat16, as if the hardware had
no other floating-point type. The rounding function is written out by hand in
[`fpsum/bf16.py`](fpsum/bf16.py) and checked against
[`ml_dtypes`](https://github.com/jax-ml/ml_dtypes) and against exact rational
arithmetic.

## bfloat16 in one paragraph

A bfloat16 is the top 16 bits of a float32: 1 sign bit, 8 exponent bits, and
**7 fraction bits**. Counting the implicit leading 1, that is **8 significant
bits**. It has the same range as float32 (up to about 3.4 × 10³⁸) but much less
precision. Between any two consecutive powers of two there are exactly
2⁷ = 128 bfloat16 values, evenly spaced, so the gap between neighbours doubles
at every power of two:

| range | gap between neighbouring bfloat16 values |
|---|---:|
| [1, 2) | 2⁻⁷ = 0.0078125 |
| [128, 256) | 1 |
| [256, 512) | 2 |
| [512, 1024) | 4 |
| [65,536, 131,072) | 512 |

Results are rounded to the nearest representable value. When a result lands
exactly halfway between two values (a tie), it goes to the one whose last
fraction bit is 0 (**round half to even**). One rounding can change a value by
at most half a gap, a relative error of at most u = 2⁻⁸ ≈ 0.39% (the *unit
roundoff*). For comparison, float32 has u = 2⁻²⁴ and float64 has u = 2⁻⁵³.

## Why adding 1.0 one at a time gets stuck at 256

Sequential summation is `s = round(s + x)` for each `x`, starting from 0.

Below 256 the gap between bfloat16 values is 1 or less, so every integer is
representable and `s + 1` is exact: 1, 2, 3, …, 255, 256.

At 256 the gap becomes 2. The representable neighbours are 256 and 258, and the
exact result 257 is **exactly halfway between them**. In binary:

```
256 = 1.0000000 × 2⁸   ← last fraction bit 0 (even)
257 = 1.00000001 × 2⁸  ← needs 8 fraction bits; bfloat16 has 7
258 = 1.0000001 × 2⁸   ← last fraction bit 1 (odd)
```

The tie goes to the even neighbour, 256. So `256 + 1 = 256`, and the next step
does exactly the same computation, `256 + 1`, with the same result. **The sum
never moves again.** Adding 1,024 ones gives 256 (75% error). Adding a million
gives 256 (99.98% error).

The general rule: adding `x` to `s` does nothing once `x` is at most half the
gap at `s`. With 8 significant bits, that happens once `s` is about 2⁸ times
larger than `x`. The running sum doesn't drift away from the true value
gradually. It *stagnates*: past a certain size, each new input is rounded away
entirely. Random inputs behave the same way. With values from [0, 1), every
input is at most 1, at most half of the gap of 2 above 256, so the sequential
sum stops at exactly 256 in every one of the 220 random trials with N ≥ 2¹⁰.

## Why pairwise summation gives exactly 1,024

Pairwise (tree) summation adds neighbours, then pairs of those sums, and so on.
For 8 ones:

```
1   1   1   1   1   1   1   1
 \ /     \ /     \ /     \ /
  2       2       2       2
   \     /         \     /
      4               4
        \           /
              8
```

With 1,024 ones the tree has ten levels:

| level | additions | each addition | exact? |
|---:|---:|---|---|
| 1 | 512 | 1 + 1 = 2 | yes |
| 2 | 256 | 2 + 2 = 4 | yes |
| 3 | 128 | 4 + 4 = 8 | yes |
| … | … | … | … |
| 9 | 2 | 256 + 256 = 512 | yes |
| 10 | 1 | 512 + 512 = **1,024** | yes |

Every addition is of the form `x + x = 2x`. Doubling a binary floating-point
number only adds one to its exponent and leaves the significand alone, so it is
always exact (short of overflow). Every intermediate value is a power of two,
which bfloat16 represents exactly. That is ten levels with no rounding at all,
and the answer is exactly 1,024. The same holds for every N = 2ᵏ, up to 2²⁰ and
beyond.

The exactness is special to this input. With 257 ones, the last addition is
256 + 1, the same tie as before, and pairwise also returns 256. Pairwise wins in
general for a different reason:

* **Each input passes through only ⌈log₂ N⌉ additions**, not up to N − 1. The
  textbook worst-case error bounds (Higham, ch. 4) are about
  (N − 1)·u·Σ|xᵢ| for sequential and ⌈log₂ N⌉·u·Σ|xᵢ| for pairwise. For
  N = 2²⁰ in bfloat16, the sequential bound is useless (over 4,000 times the
  sum) and the pairwise bound is 20u ≈ 7.8%.
* **The two operands of each addition are about the same size**, so neither is
  tiny next to the other and nothing gets rounded away. The stagnation that
  stops the sequential sum can't happen.

In practice it does much better than the bound. On random data, pairwise came
within one bfloat16 step of the correctly rounded answer in all 340 trials
(below).

## Kahan summation, and why it also gets stuck, at 65,536

Kahan's algorithm keeps a second number, `c`, holding the rounding error of the
previous addition, and feeds it into the next one:

```python
y = x - c          # correct the next input by the error so far
t = s + y          # big + small: the low bits of y are lost here...
c = (t - s) - y    # ...and recovered here (with a minus sign)
s = t
```

Here every operation is rounded to bfloat16, `c` included. Run it on ones:

| s before | y = 1 − c | s + y (rounded) | c after |
|---:|---:|---:|---:|
| 256 | 1 | 257 → **256** (tie) | −1 |
| 256 | 2 | 258 (exact) | 0 |
| 258 | 1 | 259 → **260** (tie) | +1 |
| 260 | 0 | 260 | 0 |

The `+1` that sequential summation throws away is held in `c` and added back
one step later. In effect, the pair (s, c) carries about twice the precision of
bfloat16, roughly 16 bits, so the stall moves from 2⁸ to 2¹⁶.

**Why exactly 65,536.** At s = 2¹⁶ the gap between bfloat16 values is 512, so
the correction `y` has to exceed 256 to move `s` (exactly 256 is a tie, which
rounds back to the even neighbour 65,536). Each lost `+1` makes `c` one more
negative, so `y = 1 − c` grows: 2, 3, …, 256. Then `y = 1 − (−256) = 257`. But
`y` is a bfloat16 too, and near 256 the gap is 2, so 257 rounds to 256. **It's
the same tie that stopped the sequential sum, one level down.** `y` can never
exceed 256, and `s` stays at 65,536 forever. The program ends with s = 65,536
and c = −256.

This matches the textbook bound for Kahan summation, an error of about
(2u + N·u²)·Σ|xᵢ|. In float64, the N·u² term is negligible for any N you could
ever run. In bfloat16, u² = 2⁻¹⁶, so it takes over once N is around 2¹⁶.

## Random data

The same experiment with N values drawn uniformly from [0, 1), rounded to
bfloat16, 20 random trials per N. The exact reference is `math.fsum` of the
inputs. The gray line is the **exact sum rounded once to bfloat16**: the answer
itself has to be a bfloat16, so no method that returns one can do better.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/uniform_dark.png">
  <img alt="Median relative error vs N for summing N uniform random values in bfloat16. Sequential rises to 50% at N = 1,024 and nearly 100% after. Pairwise stays near 0.1% throughout. Kahan matches the best possible answer until N = 2^17, then jumps to 50% and higher." src="figures/uniform_light.png">
</picture>

Median relative error:

| N | sequential | pairwise | Kahan | exact sum rounded to bfloat16 |
|---:|---:|---:|---:|---:|
| 2<sup>4</sup> | 0.23% | 0.14% | 0.13% | 0.13% |
| 2<sup>8</sup> | 1.5% | 0.13% | 0.11% | 0.11% |
| 2<sup>10</sup> | 49.9% | 0.19% | 0.15% | 0.15% |
| 2<sup>12</sup> | 87.5% | 0.14% | 0.11% | 0.11% |
| 2<sup>16</sup> | 99.2% | 0.13% | 0.083% | 0.083% |
| 2<sup>17</sup> | 99.6% | 0.083% | 0.069% | 0.069% |
| 2<sup>18</sup> | 99.8% | 0.12% | 50.0% | 0.12% |
| 2<sup>20</sup> | 99.95% | 0.052% | 87.5% | 0.052% |

* **Sequential** stops at 256 as soon as the true sum (about N/2) passes it, and
  the error then heads to 100%.
* **Pairwise** is within one bfloat16 step of the correctly rounded answer in
  all 340 trials, and exactly equal to it in 243.
* **Kahan** returns the correctly rounded answer in 270 of the 280 trials with
  N ≤ 2¹⁷ (the other 10 are one step off). From N = 2¹⁸ on, every trial stops
  at exactly 65,536, the same plateau as with ones.

Both plateaus depend only on the inputs being at most 1, which is why the ones
and the random inputs stall at the same two values.

## How the simulation works

* **Rounding** ([`fpsum/bf16.py`](fpsum/bf16.py)). Find the gap between
  bfloat16 values near `x` (from `frexp`, with the subnormal range clamped),
  divide by it, round half to even, and multiply back. All three steps are exact
  in float64. Values past the largest finite bfloat16 become ±inf.
  The tests compare it with `ml_dtypes` on every bfloat16 value, every midpoint
  between neighbours, the float64s just above and below each midpoint, and 300k
  random float64s. They also compare it with exact `Fraction` arithmetic.
  It rounds from float64 directly. Going through float32 first would round
  twice and sometimes get the wrong answer: 1 + 2⁻⁸ + 2⁻³⁰ should round up to
  1 + 2⁻⁷, but float32 first turns it into the tie 1 + 2⁻⁸, which then rounds
  down to 1.
* **Arithmetic.** `bf16(a + b)` is computed as `round_bf16(a + b)`, with the
  addition in float64. That gives the correctly rounded bfloat16 sum. Either
  float64 holds a + b exactly, or the operands' exponents are so far apart that
  the smaller one is far below half a bfloat16 gap of the larger. A test
  confirms it on 20,000 random pairs with exponents from 2⁻⁶⁰ to 2⁶⁰, against
  exact rational arithmetic.
* **Pairwise** is computed level by level and vectorised: `a[0::2] + a[1::2]`,
  rounded, until one value is left. A level with an odd count is padded with an
  exact 0. For N = 2ᵏ this is the balanced binary tree.
* **Sequential and Kahan** are plain Python loops, written exactly as the
  algorithms read.

## Run it

```bash
pip install -r requirements.txt
python -m pytest            # 25 tests, about a second
python run_experiment.py    # N = 2^4 … 2^20, about a minute; writes results/*.csv
python make_plots.py        # writes figures/*.png (light and dark)
```

```
fpsum/
  bf16.py           rounding to bfloat16
  summation.py      sequential_sum, pairwise_sum, kahan_sum
run_experiment.py   the N sweep → results/ones.csv, results/uniform.csv
make_plots.py       results → figures/
tests/              rounding checked against ml_dtypes and exact arithmetic;
                    the 256 / 1,024 / 65,536 results as tests
```

## Further reading

* N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed.
  (SIAM, 2002), chapter 4, "Summation". The error bounds quoted above.
* W. Kahan, "Further remarks on reducing truncation errors",
  *Communications of the ACM* 8(1), 1965. The compensated summation algorithm.
* D. Goldberg, "What every computer scientist should know about floating-point
  arithmetic", *ACM Computing Surveys* 23(1), 1991.
* P. Blanchard, N. J. Higham, T. Mary, "A class of fast and accurate summation
  algorithms", *SIAM J. Sci. Comput.* 42(3), 2020. Blocked summation, with
  low-precision formats in mind.

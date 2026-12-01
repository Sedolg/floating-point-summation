"""Sum N numbers in bfloat16 three ways, for N = 2**4 ... 2**20, and record the error.

Two inputs:

* ``ones``    - N copies of 1.0. The exact sum is N, so every error is easy to
                explain by hand.
* ``uniform`` - N values drawn uniformly from [0, 1) and rounded to bfloat16.
                Repeated over several random trials.

The exact reference sum is ``math.fsum`` of the (already bfloat16) inputs, which
is correctly rounded to float64: its own error (~1e-16 relative) is invisible
next to bfloat16's (~4e-3). ``floor_rel_error`` is the error of that exact sum
rounded once to bfloat16 - the best any method returning a bfloat16 can do.

Writes results/ones.csv and results/uniform.csv. Then run ``make_plots.py``.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np

from fpsum import METHODS, round_bf16, round_bf16_array

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
EXPONENTS = range(4, 21)  # N = 2**4 ... 2**20
SEED = 20261201


def run_ones() -> list[dict]:
    rows = []
    for k in EXPONENTS:
        n = 2**k
        xs = np.ones(n)
        for name, f in METHODS.items():
            s = f(xs)
            rows.append(dict(log2_n=k, n=n, method=name, computed=s, exact=float(n),
                             abs_error=abs(s - n), rel_error=abs(s - n) / n))
    return rows


def run_uniform(trials: int) -> list[dict]:
    rows = []
    for k in EXPONENTS:
        n = 2**k
        for t in range(trials):
            rng = np.random.default_rng([SEED, k, t])
            xs = round_bf16_array(rng.random(n))
            exact = math.fsum(xs.tolist())
            # The best any bfloat16 result can do: the exact sum, rounded once.
            floor = abs(round_bf16(exact) - exact) / exact
            for name, f in METHODS.items():
                s = f(xs)
                rows.append(dict(log2_n=k, n=n, trial=t, method=name, computed=s,
                                 exact=exact, abs_error=abs(s - exact),
                                 rel_error=abs(s - exact) / exact,
                                 floor_rel_error=floor))
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})


def print_ones_table(rows: list[dict]) -> None:
    by = {(r["n"], r["method"]): r["computed"] for r in rows}
    print("\nAll ones (exact sum = N)")
    print(f"{'N':>12} {'sequential':>12} {'pairwise':>12} {'kahan':>12}")
    for k in EXPONENTS:
        n = 2**k
        print(f"{n:>12,} " + " ".join(f"{by[(n, m)]:>12,.0f}" for m in METHODS))


def print_uniform_table(rows: list[dict]) -> None:
    print("\nUniform [0, 1): median relative error over trials")
    print(f"{'N':>12} {'sequential':>12} {'pairwise':>12} {'kahan':>12} {'floor':>12}")
    for k in EXPONENTS:
        n = 2**k
        med = [np.median([r["rel_error"] for r in rows if r["n"] == n and r["method"] == m])
               for m in METHODS]
        med.append(np.median([r["floor_rel_error"] for r in rows
                              if r["n"] == n and r["method"] == "sequential"]))
        print(f"{n:>12,} " + " ".join(f"{v:>12.2e}" for v in med))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trials", type=int, default=20,
                    help="random trials per N for the uniform experiment (default 20)")
    args = ap.parse_args()

    t0 = time.time()
    ones = run_ones()
    write_csv(RESULTS / "ones.csv", ones)
    print_ones_table(ones)

    uniform = run_uniform(args.trials)
    write_csv(RESULTS / "uniform.csv", uniform)
    print_uniform_table(uniform)
    print(f"\nwrote {RESULTS / 'ones.csv'} and {RESULTS / 'uniform.csv'} "
          f"in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

"""Plot error vs N from results/*.csv into figures/ (a light and a dark version of each)."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

METHODS = ["sequential", "pairwise", "kahan"]
LABELS = {"sequential": "Sequential", "pairwise": "Pairwise (tree)",
          "kahan": "Kahan (compensated)"}
MARKERS = {"sequential": "o", "pairwise": "s", "kahan": "^"}

# Categorical slots 1-3 of the reference palette (validated light and dark,
# all-pairs), plus chart chrome tokens.
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7",
                  axis="#c2c2c2", muted="#c9c9c9",
                  series={"sequential": "#257de0", "pairwise": "#f47230", "kahan": "#00b894"}),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030",
                 axis="#474747", muted="#4a4a4a",
                 series={"sequential": "#338ced", "pairwise": "#e76624", "kahan": "#00a888"}),
}


def read_csv(name: str) -> list[dict]:
    with (RESULTS / name).open() as fh:
        return list(csv.DictReader(fh))


def style_axes(ax, t: dict) -> None:
    ax.set_facecolor(t["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])
    ax.tick_params(colors=t["ink2"], labelsize=9, length=0, pad=6)
    ax.tick_params(axis="x", which="minor", length=0)
    ax.grid(axis="y", color=t["grid"], linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)


def log2_xaxis(ax, t: dict) -> None:
    ax.set_xlim(3.4, 20.6)
    ax.xaxis.set_major_locator(FixedLocator([4, 8, 12, 16, 20]))
    ax.xaxis.set_minor_locator(FixedLocator(range(4, 21)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: rf"$2^{{{int(v)}}}$"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("N (number of values summed)", color=t["ink2"], fontsize=9, labelpad=6)


def plot_line(ax, x, y, method, t, zorder=3):
    ax.plot(x, y, color=t["series"][method], linewidth=2, marker=MARKERS[method],
            markersize=5.5, markeredgecolor=t["surface"], markeredgewidth=0.9,
            solid_joinstyle="round", solid_capstyle="round", zorder=zorder,
            label=LABELS[method], clip_on=False)


def note(ax, x, y, text, t, **kw):
    kw.setdefault("color", t["ink"])
    ax.text(x, y, text, fontsize=8.6, linespacing=1.35, **kw)


def plot_ones(theme: str) -> Path:
    t = THEMES[theme]
    rows = read_csv("ones.csv")
    data = defaultdict(dict)
    for r in rows:
        data[r["method"]][int(r["log2_n"])] = float(r["rel_error"])
    ks = sorted(data["sequential"])

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), sharey=True, facecolor=t["surface"])
    order = ["sequential", "pairwise", "kahan"]
    notes = {
        "sequential": (10.0, 0.12, r"stuck at 256 from N = $2^{8}$:"
                                   "\n256 + 1 is a tie, and the\ntie rounds back to 256"),
        "pairwise": (10.0, 0.12, "exact at every N:\n1+1, 2+2, 4+4, … ,\n"
                                 "512+512 are all exact"),
        "kahan": (9.8, 0.12, r"exact up to N = $2^{16}$,"
                             "\nthen stuck at 65,536:\nthe correction term\nruns out of bits"),
    }
    for ax, m in zip(axes, order):
        style_axes(ax, t)
        log2_xaxis(ax, t)
        for other in METHODS:
            if other != m:
                ax.plot(ks, [data[other][k] for k in ks], color=t["muted"], linewidth=1.4,
                        zorder=2, solid_capstyle="round", clip_on=False)
        plot_line(ax, ks, [data[m][k] for k in ks], m, t)
        ax.set_title(LABELS[m], loc="left", color=t["ink"], fontsize=11, fontweight="bold",
                     pad=8)
        x, y, s = notes[m]
        note(ax, x, y, s, t, va="bottom")
    axes[0].set_ylim(-0.03, 1.03)
    axes[0].yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0].set_ylabel("relative error  |computed − N| / N", color=t["ink2"], fontsize=9)

    fig.text(0.012, 0.975, "Adding N copies of 1.0 in bfloat16", color=t["ink"],
             fontsize=13, fontweight="bold", va="top")
    fig.text(0.012, 0.905, "Each panel highlights one method; the other two are drawn in gray.",
             color=t["ink2"], fontsize=9.5, va="top")
    fig.subplots_adjust(left=0.065, right=0.99, top=0.74, bottom=0.17, wspace=0.08)
    out = FIGURES / f"ones_{theme}.png"
    fig.savefig(out, dpi=200, facecolor=t["surface"])
    plt.close(fig)
    return out


def plot_uniform(theme: str) -> Path:
    t = THEMES[theme]
    rows = read_csv("uniform.csv")
    errs = defaultdict(lambda: defaultdict(list))
    floor = defaultdict(list)
    for r in rows:
        k = int(r["log2_n"])
        errs[r["method"]][k].append(float(r["rel_error"]))
        if r["method"] == "sequential":
            floor[k].append(float(r["floor_rel_error"]))
    ks = sorted(floor)
    trials = len(floor[ks[0]])

    fig, ax = plt.subplots(figsize=(8.6, 5.0), facecolor=t["surface"])
    style_axes(ax, t)
    log2_xaxis(ax, t)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1.6)
    ax.yaxis.set_major_locator(FixedLocator([1e-4, 1e-3, 1e-2, 1e-1, 1]))
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _: {1e-4: "0.01%", 1e-3: "0.1%", 1e-2: "1%", 1e-1: "10%", 1: "100%"}.get(v, "")))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="y", which="minor", length=0)

    ax.plot(ks, [np.median(floor[k]) for k in ks], color=t["muted"], linewidth=4,
            solid_capstyle="round", zorder=2, label="Exact sum rounded once to bfloat16")
    for m in METHODS:
        plot_line(ax, ks, [np.median(errs[m][k]) for k in ks], m, t)

    note(ax, 10.3, 0.33, "sequential stops at 256", t, va="center")
    note(ax, 16.8, 0.12, "Kahan stops\nat 65,536", t, va="center", ha="right")
    note(ax, 8.6, 4.2e-4, "Kahan sits on the gray line until it stalls; pairwise is\n"
                          "always within one bfloat16 step of the best possible answer",
         t, va="center", color=t["ink2"])

    ax.set_ylabel("relative error  |computed − exact| / exact", color=t["ink2"], fontsize=9)
    leg = ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=t["ink"],
                    handlelength=2.2, borderaxespad=0.2)
    for line in leg.get_lines():
        line.set_clip_on(True)

    fig.text(0.012, 0.975, "Adding N random values from [0, 1) in bfloat16", color=t["ink"],
             fontsize=13, fontweight="bold", va="top")
    fig.text(0.012, 0.925, f"Median relative error over {trials} random trials per N. "
             "Gray: the exact sum rounded once, the best any bfloat16 result can do.",
             color=t["ink2"], fontsize=9.5, va="top")
    fig.subplots_adjust(left=0.1, right=0.98, top=0.85, bottom=0.12)
    out = FIGURES / f"uniform_{theme}.png"
    fig.savefig(out, dpi=200, facecolor=t["surface"])
    plt.close(fig)
    return out


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    for theme in THEMES:
        print(plot_ones(theme))
        print(plot_uniform(theme))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Subquadratic token mixers against dense attention in the discrete setting, by resolution (fig:efficiency-mixers).

Two panels: every operator eager (dense on PyTorch's default fused dispatch, i.e. FlashAttention), and every operator
under torch.compile. In each panel, per mixer, the throughput improvement over dense (solid, filled markers) and the
peak memory saved against dense (dashed, hollow markers), both oriented so that above zero means the mixer beats dense.
Each point is the mean over batch sizes 8-512 where both models ran (as in efficiency_delta_by_resolution).

    python -m assets.plotting.plot_efficiency_mixers_by_resolution [--mixers ssog linear sepconvmm] [--results DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from assets.plotting.efficiency_sources import KERNELS, csv_for
from assets.plotting.plot_ablation_horizontal import configure_style
from assets.plotting.plot_efficiency_delta_by_resolution import (BATCHES, DEFAULT_OUTPUT, MARKER_STYLE, RESOLUTIONS,
                                                                 load, pct, style_axis)

MIXERS = {  # name: (label, colour, marker); Okabe-Ito palette
    "ssog": ("SSoG", "#0072B2", "o"),
    "linear": ("Linear attention", "#009E73", "s"),
    "sepconvmm": ("Separable conv", "#CC79A7", "D"),
}
MODES = {"eager": ("dense_default", "Eager"), "compile": ("dense_compile", "Compiled")}


def deltas(mixer, mode, results=KERNELS, resolutions=RESOLUTIONS):
    """Mean over batch sizes of the throughput gain and memory saving of the mixer over dense, per resolution."""
    throughput, memory = load({("vit", "dense"): csv_for("vit", MODES[mode][0], results),
                               ("vit", mixer): csv_for("vit", f"{mixer}_{mode}", results)})
    thr, mem = {}, {}
    for res in resolutions:
        t, m = [], []
        for b in BATCHES:
            keys = (("vit", "dense", res, b), ("vit", mixer, res, b))
            if all(k in throughput for k in keys):
                t.append(pct(throughput[keys[0]], throughput[keys[1]]))
                m.append(-pct(memory[keys[0]], memory[keys[1]]))
        if t:
            thr[res], mem[res] = sum(t) / len(t), sum(m) / len(m)
    return thr, mem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mixers", nargs="+", default=["ssog", "linear"], choices=list(MIXERS))
    parser.add_argument("--results", type=Path, default=KERNELS, help="benchmark folders, see efficiency_sources")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.3), sharey=True)
    for ax, mode in zip(axes, MODES):
        curves = {mixer: deltas(mixer, mode, args.results) for mixer in args.mixers}
        resolutions = sorted({r for thr, _ in curves.values() for r in thr})
        xs = style_axis(ax, resolutions, f"{MODES[mode][1]} (discrete, vs. dense)")
        for mixer, (thr, mem) in curves.items():
            label, colour, marker = MIXERS[mixer]
            ax.plot(xs, [thr.get(r) for r in resolutions], color=colour, marker=marker, linestyle="-",
                    label=f"{label}: throughput", **MARKER_STYLE)
            ax.plot(xs, [mem.get(r) for r in resolutions], color=colour, marker=marker, linestyle="--",
                    markerfacecolor="white", markersize=3.8, markeredgecolor=colour, markeredgewidth=0.9, zorder=3,
                    label=f"{label}: memory saved")
            print(mode, mixer, "throughput %:", {r: round(v, 1) for r, v in thr.items()},
                  "memory saved %:", {r: round(v, 1) for r, v in mem.items()})
    axes[0].set_ylabel("Improvement over dense (%)")
    axes[0].legend(loc="upper left", fontsize=6.5, frameon=False, handlelength=3.4, borderaxespad=0.2)
    fig.tight_layout()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = "efficiency_mixers_by_resolution" + ("" if args.mixers == ["ssog", "linear"] else "_" + "_".join(args.mixers))
    for suffix in ("pdf", "png"):
        fig.savefig(args.output_dir / f"{stem}.{suffix}")
    print(f"Wrote {stem}.pdf / .png")


if __name__ == "__main__":
    main()

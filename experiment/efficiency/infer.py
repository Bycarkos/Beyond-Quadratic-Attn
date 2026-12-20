"""fig:efficiency-pareto (visual abstract), fig:delta-improvement-stress-test and
fig:efficiency-dual-axis-grid-all-batches, written to this folder.

Runs dense (default fused kernel and compiled) and SSoG (eager and compiled) for the three settings, and the
Tiny/Small/Base/Large sweep at 1024 px and batch 8 (experiment/efficiency/benchmark.py), then the plots of
assets/plotting. Prints the numbers the text quotes from them: mean improvement over batch sizes (the figure) and at
each operator's best batch size, next to the same aggregation of the paper's CSVs. Nothing to train; needs a GPU.

    python -m experiment.efficiency.infer                                        # full grid, about 8 GPU-hours
    python -m experiment.efficiency.infer --resolutions 224 768 1024 --batch-sizes 8 256
    python -m experiment.efficiency.infer --skip-benchmark --results experiments/SSOG/efficiency/kernels
"""

import argparse
import copy
import subprocess
import sys
from pathlib import Path

from assets.plotting.efficiency_sources import KERNELS, sizes_csv
from assets.plotting.plot_efficiency_delta_by_resolution import FLOPS_CSV
from assets.plotting.plot_efficiency_results import FAMILY_MODELS, load_rows
from experiment.efficiency.benchmark import (ROOT, SETTINGS, add_arguments, best_throughput, collect, fmt, load,
                                             mean_delta, run_sizes)

FOLDER = Path(__file__).resolve().parent
VARIANTS = ("dense_default", "dense_compile", "ssog_eager", "ssog_compile")
PAPER_PEAK_1024 = {"odevit": 30.8, "vit": 19.8, "bvit": 35.0}  # fused vs eager, best batch size of each, %


def summary(data, resolutions, batches):
    """{(setting, resolution): (mean fused, mean compiled, peak fused, peak compiled)} throughput gains of SSoG, %."""
    out = {}
    for s in SETTINGS:
        for res in resolutions:
            values = []
            for dense, ssog in (("dense_default", "ssog_eager"), ("dense_compile", "ssog_compile")):
                values.append(mean_delta(data[s, dense], data[s, ssog], "images_per_second", res, batches)[0])
            for dense, ssog in (("dense_default", "ssog_eager"), ("dense_compile", "ssog_compile")):
                d, o = best_throughput(data[s, dense], res, batches)[0], best_throughput(data[s, ssog], res, batches)[0]
                values.append((o - d) / d * 100 if d and o else None)
            out[s, res] = values
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_arguments(parser)
    parser.add_argument("--flops", type=Path, default=FLOPS_CSV, help="count_flops.py output (FLOPs panel)")
    args = parser.parse_args()
    pairs = [(s, v) for s in SETTINGS for v in VARIANTS]
    data = collect(pairs, args)
    sizes = copy.copy(args)
    sizes.resolutions, sizes.batch_sizes = [1024], [8]
    if not args.skip_benchmark:
        run_sizes(sizes)

    ours = summary(data, args.resolutions, args.batch_sizes)
    paper = summary({pair: load(*pair, KERNELS) for pair in pairs}, args.resolutions, args.batch_sizes)
    print("SSoG throughput gain over dense, %: mean over batch sizes (fused, compiled) and at the best batch size "
          "(fused, compiled); ours / paper CSVs on this grid")
    for (s, res), values in ours.items():
        print(f"  {SETTINGS[s]:>10} {res:>5}: " + "  ".join(
            f"{fmt(v)} / {fmt(p)}" for v, p in zip(values, paper[s, res])))
    print("  paper text, best batch size at 1024 (fused):", PAPER_PEAK_1024)

    ours_sizes = {r["model"]: r for r in load_rows(sizes_csv(args.results)) if r["batch_size"] == 8
                  and r["resolution"] == 1024}
    paper_sizes = {r["model"]: r for r in load_rows(sizes_csv(KERNELS)) if r["batch_size"] == 8
                   and r["resolution"] == 1024}
    print("Size sweep at 1024 px, batch 8: parameters (M), images/s ours / paper CSV")
    for family, by_operator in FAMILY_MODELS.items():
        for operator, names in by_operator.items():
            print(f"  {family:>7} {operator:>5}: " + "  ".join(
                f"{n.split('_')[1]} {ours_sizes[n]['parameters'] / 1e6:.1f}M "
                f"{fmt(ours_sizes[n]['images_per_second'], 1, False)}/"
                f"{fmt(paper_sizes[n]['images_per_second'], 1, False)}" for n in names if n in ours_sizes))

    for module, extra in (
            ("plot_efficiency_delta_by_resolution", ["--results", args.results, "--flops", args.flops]),
            ("plot_efficiency_dual_axis_grid", ["--results", args.results, "--batches", *args.batch_sizes]),
            ("plot_visual_abstract", ["--sizes", sizes_csv(args.results)])):
        subprocess.run([sys.executable, "-m", f"assets.plotting.{module}", *map(str, extra), "--output-dir",
                        str(FOLDER)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()

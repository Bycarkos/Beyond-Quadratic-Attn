"""Shared runner of the efficiency experiments (tab:kernel-fairness, tab:mixers and the efficiency figures).

Each (setting, variant) runs assets/benchmarking/benchmark_efficiency_resolution.py in its own process, with both
continuous models keeping only the final Euler state, into ``<results>/<setting>_<variant>/resolution_scaling.csv``
(the layout of assets/plotting/efficiency_sources.py). The paper's runs (one A40) are in
experiments/SSOG/efficiency/kernels; ``--skip-benchmark --results experiments/SSOG/efficiency/kernels`` recomputes
the paper's numbers from them.
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

from assets.plotting.efficiency_sources import KERNELS, csv_for, sizes_csv

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/SSOG/efficiency/kernels"
RESOLUTIONS = [224, 384, 512, 640, 768, 1024]
BATCHES = [8, 32, 64, 128, 256, 512]
SETTINGS = {"odevit": "Continuous", "vit": "Discrete", "bvit": "Looped"}
VARIANTS = {  # variant: (mixer, extra arguments of the benchmark)
    "dense_default": ("dense", []),
    "dense_math": ("dense", ["--attention-backend", "math"]),
    "dense_compile": ("dense", ["--compile"]),
    "ssog_eager": ("ssog", []),
    "ssog_compile": ("ssog", ["--compile"]),
    "linear_eager": ("linear", []),
    "linear_compile": ("linear", ["--compile"]),
    "sepconvmm_eager": ("sepconvmm", []),
    "sepconvmm_compile": ("sepconvmm", ["--compile"]),
}
SIZE_MODELS = [f"{family}_{size}_{mixer}" if family != "vit" or mixer == "ssog" else f"vit_{size}"
               for family in SETTINGS for size in ("tiny", "small", "base", "large") for mixer in ("dense", "ssog")]


def add_arguments(parser, resolutions=RESOLUTIONS, batches=BATCHES):
    parser.add_argument("--resolutions", type=int, nargs="+", default=resolutions)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=batches)
    parser.add_argument("--results", type=Path, default=RESULTS, help="folder of the benchmark CSVs")
    parser.add_argument("--skip-benchmark", action="store_true",
                        help="only aggregate the CSVs already in --results (e.g. experiments/SSOG/efficiency/kernels)")


def benchmark(config: str, output_dir: Path, resolutions, batch_sizes, *extra):
    subprocess.run([sys.executable, "-m", "assets.benchmarking.benchmark_efficiency_resolution", "--config", config,
                    "--final-state-rollout", "--output-dir", str(output_dir),
                    "--resolutions", *map(str, resolutions), "--batch-sizes", *map(str, batch_sizes), *extra],
                   cwd=ROOT, check=True)


def run(setting: str, variant: str, args):
    mixer, extra = VARIANTS[variant]
    benchmark(f"configs/benchmarks/efficiency_{setting}_{mixer}_isolated.yaml",
              csv_for(setting, variant, args.results).parent, args.resolutions, args.batch_sizes, *extra)


def run_sizes(args, models=SIZE_MODELS):
    """The Tiny/Small/Base/Large sweep of the visual abstract, one process per model, merged into one CSV."""
    rows = []
    for model in models:
        output_dir = sizes_csv(args.results).parent / model
        benchmark("configs/benchmarks/efficiency_transformer_sizes.yaml", output_dir, args.resolutions,
                  args.batch_sizes, "--models", model)
        with open(output_dir / "resolution_scaling.csv") as handle:
            rows += list(csv.DictReader(handle))
    with open(sizes_csv(args.results), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({k for row in rows for k in row}))
        writer.writeheader()
        writer.writerows(rows)


def collect(pairs, args) -> dict:
    """Run (unless --skip-benchmark) and load every (setting, variant): {(setting, variant): {(res, batch): row}}."""
    if not args.skip_benchmark:
        for setting, variant in pairs:
            run(setting, variant, args)
    return {pair: load(*pair, args.results) for pair in pairs}


def load(setting: str, variant: str, results=KERNELS) -> dict:
    """{(resolution, batch size): row} of one run; rows that ran out of memory have status "oom"."""
    with open(csv_for(setting, variant, results)) as handle:
        return {(int(float(r["resolution"])), int(float(r["batch_size"]))): r for r in csv.DictReader(handle)}


def ok(rows: dict, resolution: int, batch: int):
    row = rows.get((resolution, batch))
    return row if row is not None and row["status"] == "ok" else None


def mean_delta(reference: dict, other: dict, field: str, resolution: int, batch_sizes, sign=1.0):
    """Mean over batch sizes of the relative difference (%) of other against reference, and the number of batch
    sizes where both ran."""
    values = [sign * (float(o[field]) - float(r[field])) / float(r[field]) * 100 for b in batch_sizes
              if (r := ok(reference, resolution, b)) and (o := ok(other, resolution, b))]
    return (sum(values) / len(values) if values else None), len(values)


def best_throughput(rows: dict, resolution: int, batch_sizes):
    """Images/s at the best batch size, and that batch size."""
    return max(((float(r["images_per_second"]), b) for b in batch_sizes if (r := ok(rows, resolution, b))),
               default=(None, None))


def fmt(value, digits=1, sign=True):
    return "--" if value is None else f"{value:{'+' if sign else ''}.{digits}f}"

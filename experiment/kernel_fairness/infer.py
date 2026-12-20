"""tab:kernel-fairness and the per-token memory constants of the paragraph below it.

Per setting and resolution, means over batch sizes where both models ran (``n`` < number of batch sizes: some ran out
of memory, the dagger of the paper):
  Fused    : throughput of eager SSoG against dense on its default fused kernel (FlashAttention), %
  Compiled : throughput, both operators under torch.compile, %
  Unfused  : throughput of eager SSoG against dense forced to the unfused math kernel, %
  Mem.     : peak memory saved by eager SSoG against the fused dense model, %
Per-token constant: peak allocated bytes / (batch x tokens x 2D), i.e. in FP16 vectors of width D, at 768 px and
batch 256. Also the compile time per input shape (median first call) and the logit equivalence of all variants
(assets/benchmarking/check_attention_backends.py). Nothing to train; needs a GPU. Next to each number: the same
aggregation of the paper's CSVs on the same grid, then the paper's value (full grid).

    python -m experiment.kernel_fairness.infer                                       # full grid, about 11 GPU-hours
    python -m experiment.kernel_fairness.infer --resolutions 224 768 1024 --batch-sizes 8 256
    python -m experiment.kernel_fairness.infer --skip-benchmark --results experiments/SSOG/efficiency/kernels
"""

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

from assets.plotting.efficiency_sources import KERNELS
from experiment.efficiency.benchmark import (ROOT, SETTINGS, add_arguments, collect, fmt, load, mean_delta, ok)

D = 768
VARIANTS = ("dense_default", "dense_math", "dense_compile", "ssog_eager", "ssog_compile")
PAPER = {  # setting: {resolution: (fused, compiled, unfused, memory saved)}
    "odevit": {224: (-0.2, -3.8, 54.7, -15.6), 384: (17.6, 6.1, 160.7, -18.6), 512: (22.4, 12.4, 264.4, -19.5),
               640: (26.5, 18.0, 395.7, -20.0), 768: (34.4, 25.7, 558.6, -20.2), 1024: (48.8, 51.2, 1010.4, -20.5)},
    "vit": {224: (-17.9, 0.3, 38.3, 9.9), 384: (0.8, 8.9, 151.3, 7.9), 512: (7.8, 15.1, 262.2, 7.1),
            640: (13.0, 20.7, 401.8, 6.5), 768: (19.8, 28.0, 574.5, 6.2), 1024: (39.0, 53.0, 1048.7, 5.9)},
    "bvit": {224: (0.1, -9.5, 60.8, -13.6), 384: (7.6, -5.7, 166.9, -16.6), 512: (12.9, 1.0, 276.6, -17.3),
             640: (14.6, 2.9, 412.6, -17.8), 768: (20.3, 11.2, 577.5, -18.1), 1024: (35.5, 31.4, 1036.0, -18.3)},
}
PER_TOKEN_AT = (768, 256)
PAPER_PER_TOKEN = {("bvit", "dense_default"): 16.1, ("bvit", "ssog_eager"): 19.0, ("odevit", "dense_default"): 19.1,
                   ("odevit", "ssog_eager"): 23.1, ("vit", "dense_default"): 20.4, ("vit", "ssog_eager"): 19.3,
                   ("odevit", "dense_compile"): 18.1, ("odevit", "ssog_compile"): 17.1,
                   ("vit", "dense_compile"): 13.4, ("bvit", "dense_compile"): 13.1}
COLUMNS = ("fused", "compiled", "unfused", "memory")


def table(data, resolutions, batches):
    """{(setting, resolution, column): (mean, n)} of the four columns."""
    cells = {}
    for s in SETTINGS:
        d = {v: data[s, v] for v in VARIANTS}
        for res in resolutions:
            cells[s, res, "fused"] = mean_delta(d["dense_default"], d["ssog_eager"], "images_per_second", res, batches)
            cells[s, res, "compiled"] = mean_delta(d["dense_compile"], d["ssog_compile"], "images_per_second", res,
                                                   batches)
            cells[s, res, "unfused"] = mean_delta(d["dense_math"], d["ssog_eager"], "images_per_second", res, batches)
            cells[s, res, "memory"] = mean_delta(d["dense_default"], d["ssog_eager"], "peak_allocated_mib", res,
                                                 batches, sign=-1.0)
    return cells


def per_token(rows):
    row = ok(rows, *PER_TOKEN_AT)
    if row is None:
        return None
    return float(row["peak_allocated_mib"]) * 2**20 / (int(row["batch_size"]) * int(row["tokens"]) * 2 * D)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_arguments(parser)
    args = parser.parse_args()
    pairs = [(s, v) for s in SETTINGS for v in VARIANTS]
    data = collect(pairs, args)
    paper_data = {pair: load(*pair, KERNELS) for pair in pairs}
    resolutions, batches = args.resolutions, args.batch_sizes
    ours, theirs = table(data, resolutions, batches), table(paper_data, resolutions, batches)

    rows = []
    print(f"batch sizes {batches}; each cell: ours (n) / paper CSVs on this grid / paper table")
    for s, label in SETTINGS.items():
        print(f"\n{label}")
        print(f"{'res':>5} " + " ".join(f"{c:>26}" for c in COLUMNS))
        for res in resolutions:
            texts = []
            for i, column in enumerate(COLUMNS):
                (value, n), (paper_csv, _) = ours[s, res, column], theirs[s, res, column]
                paper = PAPER[s].get(res, (None,) * 4)[i]
                texts.append(f"{fmt(value)} ({n}) / {fmt(paper_csv)} / {fmt(paper)}")
                rows.append(dict(setting=s, resolution=res, column=column, value=value, batch_sizes=n,
                                 paper_csv_same_grid=paper_csv, paper=paper))
            print(f"{res:>5} " + " ".join(f"{t:>26}" for t in texts))

    print(f"\nPeak memory per token at {PER_TOKEN_AT[0]} px, batch {PER_TOKEN_AT[1]}, in FP16 vectors of width D "
          f"(ours / paper CSVs / paper text)")
    for (s, v), paper in PAPER_PER_TOKEN.items():
        value, paper_csv = per_token(data[s, v]), per_token(paper_data[s, v])
        print(f"  {SETTINGS[s]:>10} {v:>14}: {fmt(value, sign=False)} / {fmt(paper_csv, sign=False)} / {paper}")
        rows.append(dict(setting=s, resolution=PER_TOKEN_AT[0], column=f"per_token_{v}", value=value,
                         batch_sizes=PER_TOKEN_AT[1], paper_csv_same_grid=paper_csv, paper=paper))

    print("\nCompile time per input shape (median first call, s; paper: 8-16 dense, 14-21 SSoG)")
    for s in SETTINGS:
        times = {v: [float(r["first_call_s"]) for r in data[s, v].values() if r["status"] == "ok"]
                 for v in ("dense_compile", "ssog_compile")}
        print(f"  {SETTINGS[s]:>10}: " + ", ".join(f"{v} {statistics.median(t):.1f}" for v, t in times.items() if t))
    print("Unfused kernel, first batch size out of memory per resolution:",
          {s: {res: next((b for b in batches if data[s, "dense_math"].get((res, b), {}).get("status") == "oom"), None)
               for res in resolutions} for s in SETTINGS})

    if not args.skip_benchmark:
        output = args.results / "equivalence.json"
        subprocess.run([sys.executable, "-m", "assets.benchmarking.check_attention_backends", "--output",
                        str(output)], cwd=ROOT, check=True)
        checks = [c for model in json.loads(output.read_text()).values() if isinstance(model, dict)
                  for c in model.values() if isinstance(c, dict) and "max_abs_diff" in c]
        print(f"Equivalence (paper: at most 3e-3, every top-1 agrees): max |logit diff| "
              f"{max(c['max_abs_diff'] for c in checks):.2e}, min top-1 agreement "
              f"{min(c['top1_agreement'] for c in checks):.3f}")

    path = Path(__file__).parent / "results.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

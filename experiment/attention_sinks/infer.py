"""tab:attention-sinks: attention-sink diagnostics of the trained models on 512 validation images
(assets/analysis/analyze_attention_sinks.py), next to the paper values.

    python -m experiment.attention_sinks.infer [--num-images 512] [--only "Discrete/imagenet/MHA" ...]

Writes per_layer.csv and results.csv in this folder.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import torch

from assets.analysis import analyze_attention_sinks as sinks

FOLDER = Path(__file__).parent
# sink score (mean, worst layer, rollout), same key (%), CLS (%; None: no class token), high-norm (%)
COLUMNS = (("sink_mean", 1), ("sink_max_layer", 1), ("rollout_sink", 1), ("consistency_max", 100),
           ("cls_mass", 100), ("high_norm_frac", 100))
PAPER = {
    "Continuous/cifar100/MHA": (11.3, 22.9, 1.7, 6, 0.3, 0.0),
    "Continuous/cifar100/SSoG": (2.2, 2.2, 1.3, 100, None, 0.2),
    "Discrete/cifar100/MHA": (3.8, 8.1, 5.0, 49, 0.9, 0.0),
    "Discrete/cifar100/SSoG": (2.6, 3.3, 1.5, 100, None, 0.3),
    "Discrete/cifar100/SSoG steered": (3.3, 5.3, 1.7, 60, None, 0.7),
    "Looped/cifar100/MHA": (2.8, 3.5, 2.8, 64, 1.0, 0.1),
    "Looped/cifar100/SSoG": (2.0, 2.0, 1.4, 100, None, 2.6),
    "Looped/cifar100/SSoG steered": (2.3, 2.9, 1.6, 44, None, 0.1),
    "Discrete/imagenet/MHA": (20.6, 40.6, 41.4, 91, 8.1, 3.5),
    "Discrete/imagenet/SSoG": (2.0, 2.5, 1.1, 100, None, 29.0),
}


def write(name, rows):
    with open(FOLDER / name, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Evaluate tab:attention-sinks.")
    parser.add_argument("--num-images", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--only", nargs="*", choices=list(PAPER), help="subset of the rows")
    args = parser.parse_args()
    torch.backends.mha.set_fastpath_enabled(False)
    layers, results = [], []
    for setting, dataset, operator, config, family, checkpoint in sinks.MODELS:
        tag = f"{setting}/{dataset}/{operator}"
        if args.only and tag not in args.only:
            continue
        cfg = sinks.load_config(config, family, checkpoint)
        loader = (sinks.imagenet_loader(args.num_images, args.batch_size) if dataset == "imagenet"
                  else sinks.cifar_loader(cfg, args.num_images, args.batch_size))
        rows, summary = sinks.analyse(setting, dataset, operator, cfg, loader, "cuda")
        layers += rows
        row = dict(setting=setting, dataset=dataset, operator=operator, acc1=round(summary["acc_1"], 2))
        for (key, scale), paper in zip(COLUMNS, PAPER[tag]):
            value = summary[key] * scale
            row[key] = "-" if math.isnan(value) else round(value, 1)
            row[f"paper_{key}"] = "-" if paper is None else paper
        results.append(row)
        print(f"{tag:32s} " + "  ".join(f"{k}={row[k]} (paper {row[f'paper_{k}']})" for k, _ in COLUMNS), flush=True)
    write("per_layer.csv", layers)
    write("results.csv", results)
    print(f"wrote {FOLDER / 'results.csv'}")


if __name__ == "__main__":
    main()

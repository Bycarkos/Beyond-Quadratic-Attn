"""tab:patch-size-robustness: the best checkpoints of the six D=768 CIFAR-100 models (trained in
experiment/width_scaling) re-evaluated at patch 16, 14 and 8 with eval_patch_size.py."""

import csv
from pathlib import Path

import eval_patch_size
from experiment.common import load_config

FOLDER = Path(__file__).parent
MODELS = ["dense_continuous", "continuous", "dense_discrete", "discrete", "dense_looped", "looped"]
PAPER = {  # (model, geometry): Acc@1 at patch 16, 14, 8
    ("dense_continuous", "token"): (69.43, 70.23, 58.05),
    ("continuous", "token"): (74.20, 74.85, 57.44),
    ("continuous", "image"): (74.20, 74.30, 64.39),
    ("dense_discrete", "token"): (75.09, 74.91, 56.92),
    ("discrete", "token"): (79.02, 79.34, 63.49),
    ("discrete", "image"): (79.02, 79.48, 72.09),
    ("dense_looped", "token"): (72.30, 72.21, 52.24),
    ("looped", "token"): (80.30, 80.98, 73.56),
    ("looped", "image"): (80.30, 80.12, 73.59),
}

if __name__ == "__main__":
    for model in MODELS:
        eval_patch_size.main(load_config(f"evaluation/patch_size/cifar100/{model}.yaml",
                                         [f"evaluation.output_dir={FOLDER}"]))
    for model in MODELS:
        rows = list(csv.DictReader(open(FOLDER / f"{model}.csv")))
        for (name, geometry), paper in PAPER.items():
            if name != model:
                continue
            acc = {int(r["patch_size"]): float(r["acc_1"]) for r in rows if r["geometry"] == geometry}
            acc.setdefault(16, next(float(r["acc_1"]) for r in rows if r["patch_size"] == "16"))
            print(f"{model:17s} {geometry:5s} " + "  ".join(
                f"p{p}={acc[p]:.2f} (paper {v:.2f})" for p, v in zip((16, 14, 8), paper)))

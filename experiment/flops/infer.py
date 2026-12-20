"""tab:flops: forward GFLOPs per image of the whole model and of the attention modules, MHA against SSoG, D = 768,
12 block applications (assets/benchmarking/count_flops.py). The paper lists the discrete setting; the continuous and
looped counts agree to within 0.3 GFLOPs and are printed too. Nothing to train; a GPU only makes it faster.

    python -m experiment.flops.infer
"""

import csv
from pathlib import Path

import torch

from assets.benchmarking.count_flops import count_all

PAPER = {  # resolution: whole model (MHA, SSoG, reduction %), attention (MHA, SSoG, reduction %)
    224: (35.1, 28.4, 19.2, 12.6, 6.0, 52.6), 384: (111.0, 84.3, 24.0, 44.9, 18.4, 59.1),
    512: (214.1, 151.1, 29.4, 96.8, 33.9, 65.0), 640: (368.3, 237.9, 35.4, 185.1, 54.9, 70.4),
    768: (590.1, 345.3, 41.5, 326.4, 81.7, 75.0), 1024: (1319.6, 623.6, 52.7, 850.8, 154.9, 81.8),
}


def reduction(dense, ssog):
    return (dense - ssog) / dense * 100


def main():
    rows = count_all(list(PAPER), device="cuda" if torch.cuda.is_available() else "cpu")
    path = Path(__file__).parent / "flops.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = {(r["family"], r["mixer"], r["resolution"]): (r["total_gflops"], r["attention_gflops"]) for r in rows}
    print(f"{'res':>5} {'family':>7} | {'MHA':>7} {'SSoG':>7} {'red%':>5} | {'MHA att':>7} {'SSoG att':>8} {'red%':>5}"
          f" | paper {'MHA':>7} {'SSoG':>7} {'red%':>5} {'MHA att':>7} {'SSoG att':>8} {'red%':>5}")
    for resolution, paper_row in PAPER.items():
        for family in ("vit", "odevit", "bvit"):
            (dm, da), (sm, sa) = counts[family, "dense", resolution], counts[family, "ssog", resolution]
            paper = " | paper {:7.1f} {:7.1f} {:5.1f} {:7.1f} {:8.1f} {:5.1f}".format(*paper_row) if family == "vit" else ""
            print(f"{resolution:>5} {family:>7} | {dm:7.1f} {sm:7.1f} {reduction(dm, sm):5.1f} | {da:7.1f} {sa:8.1f} "
                  f"{reduction(da, sa):5.1f}{paper}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

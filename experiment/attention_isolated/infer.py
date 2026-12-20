"""tab:appendix-attention-isolated: peak allocated memory (MiB) of the attention operator alone, fixed SSoG against
the fused nn.MultiheadAttention, D = 768, H = 12, batch 8, FP16 (assets/benchmarking/benchmark_attention_isolated.py).
Nothing to train; needs a GPU.

    python -m experiment.attention_isolated.infer
"""

import csv
from pathlib import Path

import torch

from assets.benchmarking.benchmark_attention_isolated import run

PAPER = {  # resolution: (SSoG MiB, dense MiB, ratio)
    224: (47.6, 29.2, 1.63), 384: (113.0, 56.0, 2.02), 512: (184.5, 88.3, 2.09),
    640: (281.3, 128.1, 2.20), 768: (395.8, 181.4, 2.18), 1024: (689.0, 304.3, 2.26),
}


def main():
    rows = run(list(PAPER))
    print(f"GPU: {torch.cuda.get_device_name(0)}, PyTorch {torch.__version__}")
    print(f"{'res':>5} {'N':>5} | {'SSoG':>7} {'dense':>7} {'ratio':>6} | paper {'SSoG':>7} {'dense':>7} {'ratio':>6}")
    for row in rows:
        ssog, dense, ratio = PAPER[row["resolution"]]
        row.update(paper_ssog_mib=ssog, paper_dense_mib=dense, paper_ratio=ratio)
        print(f"{row['resolution']:>5} {row['tokens']:>5} | {row['ssog_mib']:7.1f} {row['dense_mib']:7.1f} "
              f"{row['ratio']:6.2f} |       {ssog:7.1f} {dense:7.1f} {ratio:6.2f}")
    path = Path(__file__).parent / "results.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

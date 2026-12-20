"""Model names and CSV loader shared by the efficiency figures (assets/plotting/plot_visual_abstract.py) and
experiment/efficiency/infer.py."""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "experiments/SSOG/figures/efficiency"

FAMILY_LABELS = {"odevit": "ODEViT", "vit": "ViT", "bvit": "bViT"}
OPERATOR_MARKERS = {"dense": "o", "ssog": "^"}
# Dense and SSoG model names per family: tiny, small, base, large.
FAMILY_MODELS = {
    "odevit": {
        "dense": ["odevit_tiny_dense", "odevit_small_dense", "odevit_base_dense",
                 "odevit_large_dense"],
        "ssog": ["odevit_tiny_ssog", "odevit_small_ssog", "odevit_base_ssog",
                "odevit_large_ssog"],
    },
    "vit": {
        "dense": ["vit_tiny", "vit_small", "vit_base", "vit_large"],
        "ssog": ["vit_tiny_ssog", "vit_small_ssog", "vit_base_ssog", "vit_large_ssog"],
    },
    "bvit": {
        "dense": ["bvit_tiny_dense", "bvit_small_dense", "bvit_base_dense",
                 "bvit_large_dense"],
        "ssog": ["bvit_tiny_ssog", "bvit_small_ssog", "bvit_base_ssog", "bvit_large_ssog"],
    },
}


def load_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows = [row for row in rows if row.get("status") == "ok"]
    if not rows:
        raise ValueError(f"No successful benchmark rows found in {path}")
    for row in rows:
        for key in (
            "batch_size",
            "images_per_second",
            "latency_mean_ms",
            "parameters",
            "peak_allocated_mib",
            "resolution",
        ):
            row[key] = float(row[key])
        if row.get("profiler_gflops_per_image"):
            row["profiler_gflops_per_image"] = float(row["profiler_gflops_per_image"])
    return rows

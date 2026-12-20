"""Benchmark CSVs behind the efficiency figures and tables.

One folder per setting and variant, ``<results>/<setting>_<variant>/resolution_scaling.csv``, written by
assets/benchmarking/benchmark_efficiency_resolution.py (one A40, FP16 autocast, 10 warm-up + 50 measured iterations,
each model in its own process, both continuous models keeping only the final Euler state). The paper's runs are in
experiments/SSOG/efficiency/kernels; experiment/efficiency/benchmark.py writes new ones in the same layout. Variants:

  dense_default : dense attention, PyTorch's default SDPA dispatch (FlashAttention on the A40)
  dense_math    : dense attention forced to the unfused math kernel
  dense_compile : dense attention under torch.compile
  <mixer>_eager, <mixer>_compile : SSoG (ssog) or another token mixer (linear, sepconvmm; discrete only)
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KERNELS = ROOT / "experiments/SSOG/efficiency/kernels"
SETTINGS = ("odevit", "vit", "bvit")


def csv_for(setting: str, variant: str, root=KERNELS) -> Path:
    return Path(root) / f"{setting}_{variant}" / "resolution_scaling.csv"


def default_csvs(root=KERNELS) -> dict:
    """Dense on its default fused kernel against eager SSoG, as in the paper's main comparison."""
    return {**{(s, "dense"): csv_for(s, "dense_default", root) for s in SETTINGS},
            **{(s, "ssog"): csv_for(s, "ssog_eager", root) for s in SETTINGS}}


def compiled_csvs(root=KERNELS) -> dict:
    """Both operators under torch.compile."""
    return {**{(s, "dense"): csv_for(s, "dense_compile", root) for s in SETTINGS},
            **{(s, "ssog"): csv_for(s, "ssog_compile", root) for s in SETTINGS}}


def sizes_csv(root=KERNELS) -> Path:
    """Tiny/Small/Base/Large sweep of the visual abstract, one row per model, resolution and batch size."""
    return Path(root) / "sizes" / "resolution_scaling.csv"

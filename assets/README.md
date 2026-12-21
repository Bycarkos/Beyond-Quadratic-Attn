# assets

Benchmarks, analyses and figures used by the `experiment/` folders, and the interactive supplementary page.
Nothing in here trains a model: training lives in the `main_*.py` entry points at the repository root.

```
assets/
  analysis/        post-hoc analysis of trained checkpoints (attention sinks)
  benchmarking/    throughput, memory and FLOP measurements
  plotting/        paper figures (PDF + PNG)
  readme/          figures of the top-level README
  visualizations/  qualitative visualizations and the interactive supplementary page
```

Each folder has its own README listing every script, how to run it, what it
needs and what it produces.

## How to run anything in here

Run from the **repository root**, as a module:

```bash
cd /path/to/this/repository
python -m assets.plotting.plot_width_scaling
python -m assets.benchmarking.count_flops
```

The folders are Python packages, so the scripts can import each other and the
rest of the code (`models`, `eval_patch_size`, ...). Running a file directly
(`python assets/plotting/plot_width_scaling.py`) fails with an import error.

Use the environment the models were trained with (PyTorch, Lightning, Hydra,
matplotlib, scienceplots, torchdiffeq, datasets).

## What needs what

| Folder | Hardware | Reads | Writes |
|---|---|---|---|
| `analysis/` | GPU recommended (CPU works, slowly) | checkpoints, validation images | `results/attention_sinks/` |
| `benchmarking/` | GPU (except `count_flops.py`, CPU) | `configs/benchmarks/*.yaml` | `results/efficiency/` |
| `plotting/` | CPU | result CSVs | `results/figures/efficiency/` |
| `visualizations/` | CPU or GPU | checkpoints, results | `results/supplementary/`, `artifacts/` |

Paths inside the scripts are relative to the repository root. Checkpoints are
located through the training configs (`modeling.checkpoint_path`) or through
the evaluation configs in `configs/classification/evaluation/`.

## Launchers

`experiment/` runs these scripts for the paper (see `experiment/README.md`). Any of them also runs under Slurm through
the generic launcher, for example `sbatch scripts/experiment/run.sh -m assets.benchmarking.count_flops`. The
supplementary visualizations have their own launchers in `scripts/visualization/`.

## A note on benchmark data

The efficiency numbers of the paper come from benchmarks that measure each model alone in its own process
(`configs/benchmarks/efficiency_*_isolated.yaml`), stored in `results/efficiency/kernels/`. Measuring
several models in one process contaminates memory and throughput readings.

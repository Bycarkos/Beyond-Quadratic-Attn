# SSoG: Separable Sum-of-Gaussians attention

Code for SSoG, a vision-transformer token mixer that replaces dense
query–key attention with a small, learned **mixture of separable Gaussian
kernels over token offsets**. Each head has R Gaussian atoms with a centre μ,
an anisotropic width σ and a weight λ; the kernel is applied as two 1-D
filtering passes (rows, then columns), so no N × N attention matrix is formed.
With **content steering**, each patch predicts bounded shifts of μ, rescalings
of σ and reweightings of λ from its own features.

SSoG is evaluated in three architecture settings, each against a matched
dense multi-head-attention baseline:

| Setting | SSoG model | Dense baseline |
|---|---|---|
| Continuous depth (neural ODE) | `SSOG_ViT` (`models/SSOGViT.py`) | ODE-ViT (`models/ODEViT.py`) |
| Discrete (12 independent blocks) | `DiscreteSSOG_ViT` (`models/DiscreteSSOGViT.py`) | ViT (`models/MatchedViT.py`) |
| Looped (one block applied 12 times) | `DiscreteSSOG_ViT` with `recurrent: true` | bViT (`models/MatchedViT.py`) |

## Repository layout

```
main_classification_*.py   training entry points (one per model family)
main_segmentation_*.py     fine-tuning on ADE20K and document layout
experiment/                one folder per table/figure of the paper: train.py and infer.py
eval_patch_size.py         evaluation at unseen patch sizes
models/ trainers/ dataset/ model, Lightning trainers, data collation
configs/classification/    Hydra configs for every experiment (see below)
configs/benchmarks/        efficiency benchmark configs
scripts/                   Slurm launchers (scripts/common.sh is shared setup)
assets/                    benchmarks, analyses, figures, supplementary page
experiments/SSOG/          result files behind the paper's figures and tables
```

`experiment/README.md` maps every table and figure of the paper to the commands
that train its cells and recompute its numbers. `Reproducibility.md` covers the
shared setup, the supplementary material and the configs that continue an interrupted run.
`assets/README.md` and the README in each `assets/` subfolder document every
script there.

## Installation

```bash
conda create -n ssog python=3.12 && conda activate ssog
pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu132   # match your CUDA
pip install -r requirements.txt
```

## Data

- **CIFAR-100** is read with `torchvision` from `~/cifar` (`data.dataset.dataset_path`).
  Configs set `download: false`, so download it once:
  `python -c "from torchvision.datasets import CIFAR100; CIFAR100('~/cifar', download=True)"`
- **ImageNet-1k** is read with Hugging Face `datasets` (`ILSVRC/imagenet-1k`,
  cache in `~/imagenet-1k`). Accept the dataset terms on the Hugging Face Hub
  and log in (`huggingface-cli login`) before the first run.

Images are resized to 224 × 224 and split into 16 × 16 patches (14 × 14 tokens).
Checkpoints are written to `~/checkpoints/<project>/<group>/<run name>`.

## Training

Every experiment is one config file. Pass it to the entry point of its model
family:

| Model family | Entry point | Configs |
|---|---|---|
| Continuous SSoG | `main_classification_ssog.py` | `ssog/cifar100/`, `ssog/imagenet/`, `ssog/augmentation/`, `ssog/cifar100_transfer/*.yaml` |
| Discrete and looped SSoG | `main_classification_discrete_ssog.py` | `ssog/discrete/`, `ssog/looped_ssog/`, `ssog/cifar100_transfer/{discrete,looped}/` |
| Dense ODE-ViT | `main_classification_odevit_baseline.py` | `ssog/baselines/*/dense_odevit_*` |
| Dense ViT (CIFAR-100) | `main_classification_dense_vit_baseline.py` | `ssog/baselines/cifar100/dense_vit_*` |
| Dense ViT-B/16 (ImageNet) | `main_classification_vit_baseline.py` | `ssog/baselines/imagenet/vit_b16*` |
| Dense bViT | `main_classification_bvit_baseline.py` | `ssog/baselines/*/bvit_*` |

Config paths are relative to `configs/classification/`.

**Without Slurm**

```bash
python main_classification_ssog.py -c ssog/cifar100/fixed_r4_nfe12.yaml
python main_classification_discrete_ssog.py -c ssog/looped_ssog/cifar100/fixed_dim768_h12_r4_depth12.yaml
```

**With Slurm**, submit from the repository root. `scripts/experiment/run.sh` runs its arguments through `srun`
with the active environment's Python and asks for one GPU; the ImageNet-1k configs train on four
(`setup.hardware.devices: 4`), so request four tasks for them:

```bash
sbatch scripts/experiment/run.sh main_classification_ssog.py -c ssog/cifar100/fixed_r4_nfe12.yaml
sbatch --gres=gpu:4 --ntasks-per-node=4 --cpus-per-task=8 --mem=80G scripts/experiment/run.sh \
    main_classification_discrete_ssog.py -c ssog/discrete/imagenet/fixed_dim768_h12_r4_depth12.yaml
```

**Key config fields** (`modeling.inputs`): `dim`, `num_heads`, `num_atoms` (R),
`lookat` (content steering on/off), `max_offset` (steering bound for μ),
`sigma_floor`, and `num_eval_steps` (continuous: ODE steps + 1) or `depth`
(discrete and looped). `legacy_layout: true` builds the layout of the runs
trained with CenterNorm (continuous SSoG on CIFAR-100 and ImageNet, and the
discrete D = 384/576/768, R = 4, depth-12 CIFAR-100 runs): CenterNorm and
spectral initialization (continuous); CenterNorm, ELU MLPs and a
LayerNorm + Linear head (discrete). The configs of those runs set it.

**Logging:** configs log to Weights & Biases (`log_wandb: true`). Run
`wandb login`, or set `WANDB_MODE=offline` (or `disabled`) to train without an
account.

## Evaluation, efficiency and figures

Every table and figure has a folder in `experiment/` (see `experiment/README.md`), for example:

```bash
python -m experiment.patch_size.infer                    # accuracy at patch sizes 16, 14 and 8
python -m experiment.attention_sinks.infer               # attention-sink diagnostics
python -m experiment.efficiency.infer                    # throughput and peak memory, one model per process
python -m experiment.efficiency.infer --skip-benchmark   # the same figures from the shipped measurements
```

Benchmark each model in its own process (the `configs/benchmarks/*_isolated.yaml` configs): measuring several
models in one process contaminates memory and throughput readings.

| Result files | Produced by |
|---|---|
| `experiments/SSOG/efficiency/kernels/` | `experiment/efficiency/benchmark.py`, `experiment/mixers/infer.py` |
| `experiments/SSOG/efficiency/flops/` | `assets/benchmarking/count_flops.py` |
| `experiments/SSOG/patch_size_eval/cifar100/`, `experiments/SSOG/attention_sinks/` | `eval_patch_size.py`, `assets/analysis/analyze_attention_sinks.py`; read by the supplementary page |
| `experiments/SSOG/imagenet_results_2026-09-21.json` | collected ImageNet runs |

The interactive supplementary page (`python -m assets.visualizations.build_supplementary`) needs the trained
checkpoints; see `Reproducibility.md`.

## License

Apache License 2.0, see `LICENSE`.

# Beyond Quadratic Attention: Separable Gaussian Operators for ODE Vision Transformers

**Carlos Boned Riera, David Romero Sanchez, Oriol Ramos Terrades** · ICLR 2027

[Project page](https://bycarkos.github.io/papers/ssog/) ·
[arXiv](https://arxiv.org/abs/2611.08236) ·
[PDF](https://arxiv.org/pdf/2611.08236) ·
[Attention Explorer](https://bycarkos.github.io/papers/ssog/explorer.html)

<p align="center"><img src="https://bycarkos.github.io/assets/img/ssog.jpg" width="720" alt="SSoG overview"></p>

> **TL;DR.** Instead of comparing every patch with every other patch, each head looks through *a few learned
> Gaussians*: cheaper, no N × N matrix, and a continuous-depth ViT that is provably well posed.

SSoG (separable sum of Gaussians) replaces dense self-attention with a learned mixture of axis-factorized Gaussian
kernels over token offsets, making the per-layer cost subquadratic in the number of tokens. With fixed kernels it is
globally Lipschitz, so its continuous-depth (neural ODE) variant has a unique solution over the whole integration
interval, a guarantee dense attention lacks in general. This repository holds the models, training code, configs
and measured results of the paper, and one folder per table and figure that recomputes it.

## How SSoG works

Dense attention scores every pair of patches, so its cost grows with N². SSoG never scores pairs: it mixes along
rows and columns with R Gaussian atoms per head.

**One axis.** An atom is a Gaussian over the offset $\delta = q - s$ between a query $q$ and a source $s$, with a
learned center $\mu$ (where to look), spread $\sigma$ (how far) and temperature $\tau$:

$$a(\delta) = \operatorname{softmax}_s\Big(\tfrac{1}{\tau}\Big[-\log\sigma - \frac{(\delta-\mu)^2}{2\sigma^2}\Big]\Big)$$

**Two axes.** The 2-D window is a Gaussian on each axis, multiplied together. Each axis has its own center and
spread, so a window can be wide horizontally and narrow vertically.

**A head** mixes R atoms with weights $\lambda_r$ that sum to 1, $K = \sum_{r=1}^{R} \lambda_r\, a^{(y)}_r \otimes a^{(x)}_r$.
Two to four atoms per head are enough: an 8-atom head effectively uses only about 3.4 of them.

<p align="center"><img src="assets/readme/ssog_teaser.svg" width="760" alt="Dense attention scores the query against every patch; SSoG mixes a few Gaussian windows placed at learned offsets"></p>

*In one picture. Left: dense attention scores the query (blue) against every patch. Right: SSoG mixes a few
Gaussian windows placed at learned offsets μ (orange) from the query.*

<p align="center"><img src="assets/readme/ssog_mixture.svg" width="740" alt="Three Gaussian atoms weighted by lambda add up to the head's kernel"></p>

*A toy head with R = 3: each atom is one Gaussian window, and their weights λ add up to the head's kernel.*

**Separable.** The kernel is applied as two thin passes over the values $V$ on the patch grid, one along columns and
one along rows, and the N × N matrix is never formed:

$$Z = \sum_r \lambda_r\, A_{r,y}\, V\, A_{r,x}^{\top}$$

**Steered variant.** Each patch can nudge its own Gaussians within a bounded radius:
$\mu(x_q) = \mu + \alpha_\mu M \tanh(W_\mu x_q)$, so the center moves at most $\alpha_\mu M$ cells; $\sigma$ and
$\lambda$ are rescaled in the same bounded way. Full steering helps the discrete and looped models; steering center
and width together hurts the continuous-depth one.

**Why it matters for ODE depth.** In dense attention the weights come from content, $q \cdot k$, which is unbounded:
the operator is not globally Lipschitz, and tokens compete for weight (attention sinks). In fixed SSoG the weights
depend only on offsets, so the token mixer is a fixed linear map. It is globally Lipschitz, and by the
Picard–Lindelöf theorem the continuous-depth model has a unique solution on all of $t \in [0, 1]$.

## Results

SSoG is evaluated in three architecture settings, each against a dense multi-head-attention baseline with the same
depth, width and training recipe:

| Setting | SSoG model | Dense baseline |
|---|---|---|
| Continuous depth (neural ODE) | `SSOG_ViT` ([models/SSOGViT.py](models/SSOGViT.py)) | ODE-ViT ([models/ODEViT.py](models/ODEViT.py)) |
| Discrete (12 independent blocks) | `DiscreteSSOG_ViT` ([models/DiscreteSSOGViT.py](models/DiscreteSSOGViT.py)) | ViT ([models/MatchedViT.py](models/MatchedViT.py)) |
| Looped (one block applied 12 times) | `DiscreteSSOG_ViT` with `recurrent: true` | bViT ([models/MatchedViT.py](models/MatchedViT.py)) |

**CIFAR-100, 224 × 224, D = 768** (best-validation top-1, from `python -m experiment.width_scaling.infer`):

| Setting | Dense: params / top-1 | SSoG: params / top-1 | Gain |
|---|---|---|---|
| Continuous depth | 11.4M / 69.43 | 10.3M / 74.20 | +4.8 |
| Discrete | 85.9M / 75.09 | 71.6M / 79.02 | +3.9 |
| Looped | 7.9M / 72.30 | 6.7M / 80.29 | +8.0 |

Across widths D = 384, 576 and 768, SSoG gains 2.4–4.8 points in the discrete and continuous settings and 5.0–8.0
in the looped one, with 10–17% fewer parameters. On ImageNet-1k the margins narrow and SSoG is on par with dense
attention (discrete 77.99 against 76.60, looped 73.37 against 73.72).

**Efficiency.** Measured on one A40 at 1024 × 1024, against dense baselines running FlashAttention, SSoG reaches
20–35% higher peak throughput in all three settings, and 25–30% when both operators are compiled; the gap widens
with resolution. Its forward pass needs 53% fewer FLOPs at that size, and its peak memory stays within about 20% of
the fused kernel.

**Beyond classification.** The same backbones fine-tune for semantic segmentation on ADE20K and for document layout
(DocLayNet, Beyond Words); see the `segmentation` and `documents` folders below.

**Explore.** The [SSoG Attention Explorer](https://bycarkos.github.io/papers/ssog/explorer.html) shows the learned
Gaussian kernels on real CIFAR-100 and ImageNet validation images: click any patch to see where it attends, step
through depth, compare fixed and steered kernels, and browse the efficiency, patch-size, width-scaling, ablation and
attention-sink results. It is a single self-contained page that runs offline in the browser, and
`assets/visualizations/build_supplementary.py` rebuilds it.

## Installation

```bash
git clone https://github.com/Bycarkos/Beyond-Quadratic-Attn.git && cd Beyond-Quadratic-Attn
conda create -n ssog python=3.12 && conda activate ssog
pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu132   # match your CUDA
pip install -r requirements.txt
```

## Data

- **CIFAR-100** is read with `torchvision` from `~/cifar` (`data.dataset.dataset_path`). Configs set
  `download: false`, so download it once:
  `python -c "from torchvision.datasets import CIFAR100; CIFAR100('~/cifar', download=True)"`
- **ImageNet-1k** is read with Hugging Face `datasets` (`ILSVRC/imagenet-1k`, cache in `~/imagenet-1k`). Accept
  the dataset terms on the Hugging Face Hub and log in (`huggingface-cli login`) before the first run.
- **ADE20K, DocLayNet and Beyond Words** are only needed for the segmentation and document-layout folders; their
  paths are set in `configs/classification/segmentation/`.

Images are resized to 224 × 224 and split into 16 × 16 patches (14 × 14 tokens). Checkpoints are written to
`~/checkpoints/<project>/<group>/<run name>`, and every evaluation reads them from there. Runs log to Weights &
Biases (`log_wandb: true`): run `wandb login`, or set `WANDB_MODE=offline` (or `disabled`).

## Reproducing the paper

Every table and figure has a folder in [experiment/](experiment/). `train.py` trains one cell of the table;
`infer.py` loads the best-validation checkpoint of each cell, recomputes its numbers, prints them next to the
values in the paper and writes `results.csv` in the folder. The cells, their configs and the paper values are
listed in each folder's `cells.yaml`. Run from the repository root:

```bash
python -m experiment.width_scaling.train --help                 # list the cells of a table
python -m experiment.width_scaling.train discrete_ssog_768      # train one cell [hydra overrides]
python -m experiment.width_scaling.infer                        # evaluate every cell
python -m experiment.width_scaling.infer discrete_ssog_768 discrete_mha_768   # or some of them
```

| Paper | Folder | Train | Infer |
|---|---|---|---|
| SSoG vs dense across widths (table and figure) | `width_scaling` | ✓ | ✓ |
| ImageNet-1k accuracy | `imagenet_accuracy` | ✓ | ✓ |
| ImageNet-1k widths | `imagenet_width` | ✓ | ✓ |
| Steering attribution | `steering_attribution` | ✓ | ✓ |
| Steering vs ODE steps | `steering` | ✓ | ✓ |
| Steering initialization, offset bound | `steering_init`, `steering_offset` | ✓ | ✓ |
| σ floor | `sigma_floor` | ✓ | ✓ |
| SSoG capacity (heads, atoms, depth) and the ablation figure | `ssog_capacity` | ✓ | ✓ |
| Dense-attention capacity | `mha_capacity` | ✓ | ✓ |
| Robustness to patch size | `patch_size` | models of `width_scaling` | ✓ |
| Augmentation | `augmentation` | ✓ | ✓ |
| ImageNet → CIFAR-100 transfer | `transfer` | ✓ | ✓ |
| Token mixers (linear attention, separable convolution) | `mixers` | ✓ | ✓ |
| ADE20K segmentation | `segmentation` | ✓ | ✓ |
| Document layout (DocLayNet, Beyond Words) | `documents` | ✓ | ✓ |
| Attention sinks | `attention_sinks` | | ✓ |
| Lipschitz probes | `lipschitz_probes` | | ✓ |
| Early exit | `early_exit` | exit heads | ✓ |
| FLOPs | `flops` | | FLOP count |
| Operator memory, kernel fairness | `attention_isolated`, `kernel_fairness` | | benchmark |
| Efficiency figures (Pareto, improvement by resolution, all batch sizes) | `efficiency` | | benchmark |

[experiment/README.md](experiment/README.md) gives the paper label of each table. Benchmarks run on one A40 in
FP16. `--skip-benchmark` rebuilds their tables and figures from the measurements shipped in
[results/efficiency/kernels/](results/efficiency/kernels/), without a GPU:

```bash
python -m experiment.efficiency.infer --skip-benchmark
python -m experiment.kernel_fairness.infer --skip-benchmark
python -m experiment.mixers.infer --skip-benchmark --skip-accuracy   # cost only, no checkpoints needed
```

Benchmark each model in its own process (the `configs/benchmarks/*_isolated.yaml` configs, as `efficiency` does):
measuring several models in one process contaminates memory and throughput readings.

A few training configs continue an interrupted run of the paper; [Reproducibility.md](Reproducibility.md) lists
them and the override for a fresh run.

### With Slurm

[scripts/experiment/run.sh](scripts/experiment/run.sh) runs any entry point through `srun` with the active
environment's Python and asks for one GPU. Submit from the repository root and set the partition and GPU type on
the command line:

```bash
sbatch -p <partition> scripts/experiment/run.sh -m experiment.steering.train continuous_fixed_12
sbatch -p <partition> scripts/experiment/run.sh -m experiment.steering.infer
```

The ImageNet-1k configs train on four GPUs (`setup.hardware.devices: 4`), so request four tasks for them:

```bash
sbatch -p <partition> --gres=gpu:4 --ntasks-per-node=4 --cpus-per-task=8 --mem=80G \
    scripts/experiment/run.sh -m experiment.imagenet_accuracy.train discrete_ssog
```

## Training a single config

Every run is one Hydra config under `configs/classification/`. To train one outside the `experiment/` tables,
pass it to the entry point of its model family:

| Model family | Entry point | Configs |
|---|---|---|
| Continuous SSoG | `main_classification_ssog.py` | `ssog/cifar100/`, `ssog/imagenet/`, `ssog/augmentation/`, `ssog/cifar100_transfer/*.yaml` |
| Discrete and looped SSoG | `main_classification_discrete_ssog.py` | `ssog/discrete/`, `ssog/looped_ssog/`, `ssog/cifar100_transfer/{discrete,looped}/` |
| Dense ODE-ViT | `main_classification_odevit_baseline.py` | `ssog/baselines/*/dense_odevit_*` |
| Dense ViT (CIFAR-100) | `main_classification_dense_vit_baseline.py` | `ssog/baselines/cifar100/dense_vit_*` |
| Dense ViT-B/16 (ImageNet) | `main_classification_vit_baseline.py` | `ssog/baselines/imagenet/vit_b16*` |
| Dense bViT | `main_classification_bvit_baseline.py` | `ssog/baselines/*/bvit_*` |
| Segmentation, document layout | `main_segmentation_ade20k.py`, `main_segmentation_documents.py` | `segmentation/` |

```bash
python main_classification_ssog.py -c ssog/cifar100/fixed_r4_nfe12.yaml
python main_classification_discrete_ssog.py -c ssog/looped_ssog/cifar100/fixed_dim768_h12_r4_depth12.yaml
sbatch -p <partition> scripts/experiment/run.sh main_classification_ssog.py -c ssog/cifar100/fixed_r4_nfe12.yaml
```

**Key config fields** (`modeling.inputs`): `dim`, `num_heads`, `num_atoms` (R), `lookat` (content steering on or
off), `max_offset` (steering bound for μ), `sigma_floor`, and `num_eval_steps` (continuous: ODE steps + 1) or
`depth` (discrete and looped). `legacy_layout: true` builds the layout of the runs trained with CenterNorm
(continuous SSoG on CIFAR-100 and ImageNet, and the discrete D = 384/576/768, R = 4, depth-12 CIFAR-100 runs):
CenterNorm and spectral initialization (continuous); CenterNorm, ELU MLPs and a LayerNorm + Linear head
(discrete). The configs of those runs set it.

## Repository layout

```
main_classification_*.py   training entry points (one per model family)
main_segmentation_*.py     fine-tuning on ADE20K and document layout
experiment/                one folder per table/figure of the paper: train.py, infer.py, cells.yaml
eval_patch_size.py         evaluation at unseen patch sizes
models/ trainers/ dataset/ models, Lightning trainers, data loading
configs/classification/    Hydra configs for every run
configs/benchmarks/        efficiency benchmark configs
scripts/                   Slurm launchers (scripts/common.sh is shared setup)
assets/                    benchmarks, analyses, figures, supplementary page
results/                   measurements shipped with the paper
```

| Result files | Produced by |
|---|---|
| `results/efficiency/kernels/` | `experiment/efficiency/benchmark.py`, `experiment/mixers/infer.py` |
| `results/efficiency/flops/` | `assets/benchmarking/count_flops.py` |
| `results/patch_size_eval/cifar100/`, `results/attention_sinks/` | `eval_patch_size.py`, `assets/analysis/analyze_attention_sinks.py`; read by the explorer page |
| `results/imagenet_results_2026-09-21.json` | collected ImageNet runs |

[Reproducibility.md](Reproducibility.md) covers the shared setup, the explorer page and the resumed runs;
[assets/README.md](assets/README.md) and the README in each `assets/` subfolder document every script there.

## Citation

```bibtex
@inproceedings{boned2027ssog,
  title     = {Beyond Quadratic Attention: Separable Gaussian Operators for ODE Vision Transformers},
  author    = {Boned Riera, Carlos and Romero Sanchez, David and Ramos Terrades, Oriol},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

Apache License 2.0, see [LICENSE](LICENSE).

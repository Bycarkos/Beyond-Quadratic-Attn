# Reproducing the paper

`experiment/README.md` maps every table and figure of the paper to the commands that train its cells and
recompute its numbers. This file covers the setup shared by all of them, the supplementary material, and the
configs that continue an interrupted run. See `README.md` for the repository layout.

All commands run from the repository root. Config paths are relative to `configs/classification/`.

## Setup

```bash
conda create -n ssog python=3.12 && conda activate ssog
pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu132   # match your CUDA
pip install -r requirements.txt

# CIFAR-100 (configs read it from ~/cifar with download: false)
python -c "from torchvision.datasets import CIFAR100; CIFAR100('~/cifar', download=True)"

# ImageNet-1k (Hugging Face ILSVRC/imagenet-1k, cached in ~/imagenet-1k): accept the terms on the Hub, then
huggingface-cli login

# Weights & Biases: log in, or run without an account
wandb login            # or: export WANDB_MODE=offline
```

**How runs are set up**

- **One config per experiment.** Each YAML composes shared Hydra blocks (data,
  augmentation, optimizer, model) through `defaults:` and overrides only what the
  experiment changes.
- **Launchers.** `scripts/experiment/run.sh` runs any `experiment/` entry point under Slurm; it sources
  `scripts/common.sh` and checks that PyTorch sees the allocated GPU. Partitions and GPU types are not
  fixed: pass them on the command line (`sbatch -p <partition> --gres=gpu:<type>:1 ...`).
- **Without Slurm**, run the entry point directly, for example `python -m experiment.steering.train`,
  or train one config with its main script, for example
  `python main_classification_ssog.py -c ssog/cifar100/fixed_r4_nfe12.yaml`.
- **Determinism.** Lightning runs with `seed_everything(seed)` and
  `deterministic=True`. The seed is set in `setup.experiment.seed`: 42 unless the
  config name says otherwise.
- **Outputs.** Checkpoints go to `~/checkpoints/<project>/<group>/<run name>`.
  Later steps (transfer, evaluation, analyses, qualitative figures) read
  checkpoints from those paths. If you train elsewhere, edit the
  `checkpoint` / `pretrained_checkpoint_path` fields they name.
- **Resumed runs.** A few configs continue an interrupted run of the paper and
  do not start from scratch as shipped. The last section says what to change in each.

## Supplementary material

The interactive page is a single offline HTML file, `experiments/SSOG/supplementary/ssog_explorer.html`. It
needs the trained checkpoints.

```bash
python -m assets.visualizations.build_supplementary
```

Other visualizations (attention across ODE steps, embeddings) take a model config and a checkpoint:

```bash
sbatch scripts/visualization/visualize_ssog_nfe.sh <model config> <checkpoint> [output dir]
sbatch scripts/visualization/visualize_ssog_embeddings.sh <model config> <checkpoint> [output dir]
```

## Resumed runs and configs that do not start from scratch

These configs continue interrupted runs of the paper. As shipped, they expect that run's checkpoint or W&B id. To train one from scratch, make the change in the last column. The W&B ids point at the authors' project and will not exist in yours.

| Config | Why | For a fresh run |
|---|---|---|
| `ssog/baselines/cifar100/dense_odevit_dim768_h12_nfe12.yaml` | resumes `last.ckpt` of an interrupted run | set `setup.experiment.recover_from_checkpoint: false` |
| `ssog/baselines/imagenet/vit_b16_resume_e31_lr2e4.yaml` | continuation stage of an earlier run | run after the previous stage; keep as is |
| `ssog/baselines/imagenet/vit_b16_resume_raw_lr2e4.yaml` | continuation stage of an earlier run | run after the previous stage; keep as is |
| `ssog/cifar100/fixed_r2_nfe12.yaml` | reattaches to W&B run `0vuhh1a3` (`resume: must`) | delete `setup.wandb.id` and `setup.wandb.resume`; set `recover_from_checkpoint: false` |
| `ssog/cifar100/fixed_r4_nfe16.yaml` | reattaches to W&B run `zodmg0b9` (`resume: must`) | delete `setup.wandb.id` and `setup.wandb.resume`; set `recover_from_checkpoint: false` |
| `ssog/cifar100/fixed_r4_nfe6.yaml` | reattaches to W&B run `l1621fgl` (`resume: must`) | delete `setup.wandb.id` and `setup.wandb.resume`; set `recover_from_checkpoint: false` |
| `ssog/cifar100/steered_r4_nfe12.yaml` | reattaches to W&B run `0qw2xu39` (`resume: must`) | delete `setup.wandb.id` and `setup.wandb.resume`; set `recover_from_checkpoint: false` |
| `ssog/imagenet/fixed_r4_nfe12_resume.yaml` | reattaches to W&B run `ofnpnpbt` (`resume: allow`) | delete `setup.wandb.id` and `setup.wandb.resume`; set `recover_from_checkpoint: false` |
| `ssog/looped_ssog/imagenet/fixed_dim768_h12_r4_depth12.yaml` | resumes `last-v2.ckpt` of an interrupted run | set `setup.experiment.recover_from_checkpoint: false` |

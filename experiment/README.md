# Experiments of the paper

One folder per table (or figure-only result) of the paper. `train.py` trains one cell; `infer.py` recomputes the
cells from the trained checkpoints (or runs the benchmark) and prints them next to the paper values, writing
`results.csv` in the folder. Run from the repository root:

```bash
python -m experiment.steering.train continuous_fixed_12          # one cell, [hydra overrides]
python -m experiment.steering.infer                              # all cells, or a list of cells
sbatch scripts/experiment/run.sh -m experiment.steering.infer    # the same through Slurm
```

Classification folders list their cells in `cells.yaml` (config, model family, paper value) and share
`experiment/common.py`: infer loads the best-validation checkpoint (`val/acc_1`) of each run from
`~/checkpoints/<project>/<group>/<run name>` and evaluates it on the validation split monitored during training
(CIFAR-100: the test split; ImageNet-1k: the validation split). A few training configs continue interrupted runs;
`Reproducibility.md` (last section) lists them and the override for a fresh run.

| Paper | Folder | train | infer |
|---|---|---|---|
| tab:ssog-steering | `steering_attribution` | ✓ | ✓ |
| tab:ssog-imagenet-accuracy | `imagenet_accuracy` | ✓ | ✓ |
| tab:appendix-attention-isolated | `attention_isolated` | | benchmark |
| tab:flops | `flops` | | FLOP count |
| tab:kernel-fairness | `kernel_fairness` | | benchmark |
| tab:attention-sinks | `attention_sinks` | | ✓ |
| tab:appendix-sigma-floor | `sigma_floor` | ✓ | ✓ |
| tab:steering | `steering` | ✓ | ✓ |
| tab:appendix-init | `steering_init` | ✓ | ✓ |
| tab:appendix-offset | `steering_offset` | ✓ | ✓ |
| tab:ssog-vs-dense-width, fig:ssog-vs-dense-width | `width_scaling` | ✓ | ✓ |
| tab:ssog-capacity, fig:horizontal-ablations | `ssog_capacity` | ✓ | ✓ |
| tab:mha-capacity | `mha_capacity` | ✓ | ✓ |
| tab:patch-size-robustness | `patch_size` | models of `width_scaling` | ✓ |
| tab:appendix-imagenet | `imagenet_width` | ✓ | ✓ |
| tab:appendix-augmentation-scratch | `augmentation` | ✓ | ✓ |
| tab:appendix-transfer | `transfer` | ✓ | ✓ |
| tab:mixers, fig:efficiency-mixers | `mixers` | ✓ | ✓ |
| tab:segmentation | `segmentation` | ✓ | ✓ |
| tab:documents | `documents` | ✓ | ✓ |
| tab:lipschitz-probes (both) | `lipschitz_probes` | | ✓ |
| fig:early-exit | `early_exit` | exit heads | ✓ |
| fig:efficiency-pareto, fig:delta-improvement-stress-test, fig:efficiency-dual-axis-grid-all-batches | `efficiency` | | benchmark |

Benchmarks run on one A40 in FP16; `--skip-benchmark` rebuilds their tables and figures from the shipped results in
`experiments/SSOG/efficiency/kernels/`. Cells without a run are noted at the top of their `cells.yaml`.

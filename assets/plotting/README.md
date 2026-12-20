# assets/plotting

Paper figures. Every script writes a PDF (for LaTeX) and a PNG (for quick
viewing) and runs on CPU in seconds. Run from the repository root:

```bash
python -m assets.plotting.<script>
```

All figures share one style defined in `plot_ablation_horizontal.py`
(`configure_style`): serif type, black axes, a light horizontal grid,
Okabe–Ito colours (SSoG blue `#0072B2`, dense attention vermillion `#D55E00`,
looped setting green `#009E73`). Change the style there and every figure that
imports it follows.

Output folder: `experiments/SSOG/figures/efficiency/`.

## Efficiency

| Script | Output | Data |
|---|---|---|
| `plot_efficiency_delta_by_resolution.py` | `efficiency_delta_by_resolution` | `efficiency/kernels/` + `efficiency/flops/flops.csv` |
| `plot_efficiency_dual_axis.py` | `efficiency_dual_axis_all_families_batch{8,32,...}` | `efficiency/kernels/` |
| `plot_efficiency_dual_axis_grid.py` | `efficiency_dual_axis_grid_all_batches` | same (via `plot_efficiency_dual_axis`) |
| `plot_efficiency_mixers_by_resolution.py` | `efficiency_mixers_by_resolution` | `efficiency/kernels/` (discrete mixers) |

`efficiency_sources.py` names the benchmark CSV of each setting and kernel variant; `plot_efficiency_results.py`
holds the model names and the CSV loader shared with `experiment/efficiency/infer.py`.

- **`plot_efficiency_delta_by_resolution.py`**: improvement of SSoG over dense
  attention (%) per resolution, one panel per setting: measured throughput and
  memory saved, plus a fourth panel with FLOPs saved (identical for all
  settings). Above zero is better for SSoG.
- **`plot_efficiency_dual_axis.py`** takes `--csv`, `--output-dir` and
  `--batches` and draws throughput and memory on two axes.
- `experiment/efficiency/infer.py` and `experiment/mixers/infer.py` run these scripts on their results.

## Accuracy and ablations

| Script | Output | What it shows |
|---|---|---|
| `plot_width_scaling.py` | `width_scaling` | CIFAR-100 Acc@1 vs parameters for D = 384/576/768, SSoG vs dense, per setting, with the D = 768 gain |
| `plot_ablation_horizontal.py` | `ablation_horizontal` | Acc@1 when heads, atoms or depth change, one line per setting |
| `plot_accuracy_radar.py` | `accuracy_radar_families` | CIFAR-100 Acc@1 per setting, SSoG vs dense |
| `plot_visual_abstract.py` | `visual_abstract` | architecture-scaling scatter next to the accuracy radar |

These scripts hold their accuracy numbers in a data block at the top of the
file (copied from the paper's tables). Update that block when a result changes.
`plot_visual_abstract.py` also reads the model-size sweep in `efficiency/kernels/sizes/`.

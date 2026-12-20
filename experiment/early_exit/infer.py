"""fig:early-exit: confidence-threshold sweep of the exit heads (train.py) on the frozen CIFAR-100 backbones.

An image leaves at the first exit whose top softmax probability reaches tau (FP16), else at the model's own classifier.
Its cost is that of the embedding and readout, of the blocks (block applications, Euler steps) it ran and of the exit
heads it evaluated: GFLOPs per image from FlopCounterMode, latency on the GPU (FP16, batch 128, eager), each split into
the repeated unit (full- against half-depth run) and the rest.

    python -m experiment.early_exit.infer [<cell> ...] [--heads ~/checkpoints/SSOG-Paper/early_exit] [--plot-only]

Writes exits.csv, cost.csv, sweep.csv, early_exit_accuracy_vs_gflops.{pdf,png} and results.csv (numbers of the text
against the paper) in this folder.
"""

from __future__ import annotations

import argparse
import csv
import time
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from assets.plotting.plot_ablation_horizontal import configure_style
from experiment.common import load_table
from experiment.early_exit.train import EXITS, FOLDER, HEADS, backbone, data, exit_heads, features, forward

TAUS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99, 1.01)
SETTINGS = (("discrete", "Discrete"), ("looped", "Looped"), ("continuous", "Continuous-depth"))
MODELS = {"dense": ("Dense + exits", "#D55E00", "s"), "fixed": ("SSoG + exits", "#0072B2", "o")}
PAPER = {  # (item, setting, model): value
    ("FLOPs saved at < 0.2-point loss (%)", "discrete", "dense"): 21,
    ("FLOPs saved at < 0.2-point loss (%)", "discrete", "fixed"): 9,
    ("FLOPs saved at < 0.2-point loss (%)", "looped", "dense"): 18,
    ("FLOPs saved at < 0.2-point loss (%)", "looped", "fixed"): 21,
    ("FLOPs saved at < 0.2-point loss (%)", "continuous", "dense"): 9,
    ("FLOPs saved at < 0.2-point loss (%)", "continuous", "fixed"): 9,
    ("exit after block 10, top-1 (%)", "discrete", "dense"): 75.2,
    ("exit after block 10, top-1 (%)", "discrete", "fixed"): 67.1,
    ("fewer FLOPs than the full dense model at its top-1 (%)", "discrete", "fixed"): 37,
    ("fewer FLOPs than the full dense model at its top-1 (%)", "looped", "fixed"): 53,
    ("fewer FLOPs than the full dense model at its top-1 (%)", "continuous", "fixed"): 42,
    ("full model FP16 top-1 (paper: FP32)", "discrete", "dense"): 75.09,
    ("full model FP16 top-1 (paper: FP32)", "discrete", "fixed"): 79.02,
    ("full model FP16 top-1 (paper: FP32)", "looped", "dense"): 72.30,
    ("full model FP16 top-1 (paper: FP32)", "looped", "fixed"): 80.30,
    ("full model FP16 top-1 (paper: FP32)", "continuous", "dense"): 69.43,
    ("full model FP16 top-1 (paper: FP32)", "continuous", "fixed"): 74.20,
}


@torch.no_grad()
def exit_probs(heads, feats, final_logits):
    """Softmax of every exit, the final classifier last: [n_exits + 1, N, C]."""
    return torch.stack([F.softmax(h(feats[k].float()), -1) for k, h in enumerate(heads)]
                       + [F.softmax(final_logits, -1)])


@contextmanager
def truncated(model, family, k):
    """Run the model with k blocks / block applications / Euler steps instead of its full depth."""
    if family in ("continuous", "dense_continuous"):
        yield dict(t_grid=torch.linspace(0.0, 1.0, k + 1, device="cuda"))
        return
    if family == "discrete":
        owner, name, value = model, "blocks", nn.ModuleList(list(model.blocks)[:k])
    elif family == "dense_discrete":
        owner, name, value = model.vit.encoder, "layers", model.vit.encoder.layers[:k]
    else:
        owner, name, value = model, "depth" if family == "looped" else "num_steps", k
    saved = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield {}
    finally:
        setattr(owner, name, saved)


def measure_cost(model, family, cfg, depth):
    """Per-image GFLOPs and ms of one unit (block / vector-field step) and of the rest, at training resolution.

    The unit cost is the difference between the model run at full depth and at half depth, divided by the number of
    units removed; the rest (embedding, readout, fixed-kernel precomputation) is what remains at full depth."""
    size = int(cfg.modeling.inputs.img_size)
    x = torch.randn(128, 3, size, size, device="cuda")
    half = depth // 2

    def gflops(k):
        with truncated(model, family, k) as kw:
            counter = FlopCounterMode(display=False)
            with counter, torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                forward(model, family, x[:1], **kw)
        return counter.get_total_flops() / 1e9

    def ms(k, reps=20):
        with truncated(model, family, k) as kw, torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for _ in range(5):
                forward(model, family, x, **kw)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(reps):
                forward(model, family, x, **kw)
            torch.cuda.synchronize()
        return (time.perf_counter() - start) / reps / 128 * 1000.0

    total_f, half_f = gflops(depth), gflops(half)
    total_t, half_t = ms(depth), ms(half)
    unit_f, unit_t = (total_f - half_f) / (depth - half), (total_t - half_t) / (depth - half)
    assert unit_f > 0 and total_f - depth * unit_f > -1e-6, (total_f, half_f)
    return dict(total_gflops=total_f, block_gflops=unit_f, rest_gflops=total_f - depth * unit_f,
                total_ms=total_t, block_ms=unit_t, rest_ms=max(total_t - depth * unit_t, 0.0))


def sweep(setting, model_name, probs, labels, cost, depth, head_gflops):
    """Accuracy of every exit, and accuracy and cost of the early-exit model at every threshold."""
    conf, pred = probs.max(-1)
    correct = pred == labels
    layers = list(EXITS) + [depth]
    exits = [dict(setting=setting, model=model_name, exit_block=layer,
                  acc1=round(correct[k].float().mean().item() * 100, 2)) for k, layer in enumerate(layers)]
    rows = []
    for tau in TAUS:
        confident = conf[:-1] >= tau
        confident = torch.cat([confident, torch.ones_like(confident[:1])])
        first = confident.float().argmax(0)
        taken = correct.gather(0, first[None])[0]
        blocks_run = torch.tensor(layers, device=first.device)[first].float()
        heads_run = torch.clamp(first + 1, max=len(EXITS)).float()
        gflops = cost["rest_gflops"] + blocks_run * cost["block_gflops"] + heads_run * head_gflops
        ms = cost["rest_ms"] + blocks_run * cost["block_ms"]
        rows.append(dict(setting=setting, model=model_name, tau=tau,
                         acc1=round(taken.float().mean().item() * 100, 2),
                         mean_blocks=round(blocks_run.mean().item(), 3), gflops=round(gflops.mean().item(), 3),
                         gflops_saved_pct=round(100 * (1 - gflops.mean().item() / cost["total_gflops"]), 1),
                         est_ms=round(ms.mean().item(), 4),
                         exit_share=" ".join(f"{(first == k).float().mean().item():.3f}" for k in range(len(layers)))))
        print(rows[-1], flush=True)
    return exits, rows


def read(name):
    path = FOLDER / f"{name}.csv"
    return list(csv.DictReader(open(path))) if path.is_file() else []


def write(name, rows):
    if rows:
        with open(FOLDER / f"{name}.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def plot(rows):
    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.3))
    for ax, (setting, title) in zip(axes, SETTINGS):
        for model_name, (label, colour, marker) in MODELS.items():
            pts = sorted((float(r["gflops"]), float(r["acc1"]), float(r["tau"])) for r in rows
                         if (r["setting"], r["model"]) == (setting, model_name))
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=colour, marker=marker, markersize=3.2,
                    linewidth=1.2, label=label, zorder=3)
            full = next(p for p in pts if p[2] > 1.0)
            ax.plot(full[0], full[1], marker=marker, markersize=6.5, markerfacecolor="white", markeredgecolor=colour,
                    markeredgewidth=1.1, linestyle="none", zorder=4)
        ax.set_title(title)
        ax.set_xlabel("GFLOPs per image")
        ax.grid(True, color="#ececec", linewidth=0.5)
    axes[0].set_ylabel("Top-1 (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="o", markersize=6.5, markerfacecolor="white", markeredgecolor="#777777",
                              markeredgewidth=1.1, linestyle="none"))
    labels.append("No exit (full model)")
    axes[0].legend(handles, labels, loc="lower right", fontsize=7, frameon=False, handlelength=2.2)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(FOLDER / f"early_exit_accuracy_vs_gflops.{suffix}", dpi=300)


def summarize(rows, exits):
    """Numbers of the text: FLOPs saved at an accuracy loss below 0.2 points (largest saving over the thresholds), the
    accuracy of the exit after block 10, and the FLOPs of the cheapest SSoG threshold that reaches the full dense model."""
    curves = {}
    for r in rows:
        curves.setdefault((r["setting"], r["model"]), []).append((float(r["tau"]), float(r["acc1"]),
                                                                   float(r["gflops"]), float(r["gflops_saved_pct"])))
    computed = {}
    for (setting, model_name), curve in curves.items():
        full = next(p for p in curve if p[0] > 1.0)
        computed[("FLOPs saved at < 0.2-point loss (%)", setting, model_name)] = max(
            p[3] for p in curve if round(full[1] - p[1], 2) < 0.2)
        computed[("full model FP16 top-1 (paper: FP32)", setting, model_name)] = full[1]
        dense = curves.get((setting, "dense"))
        if model_name != "dense" and dense:
            dense_full = next(p for p in dense if p[0] > 1.0)
            cheapest = min((p[2] for p in curve if p[1] >= dense_full[1]), default=None)
            if cheapest is not None:
                computed[("fewer FLOPs than the full dense model at its top-1 (%)", setting, model_name)] = (
                    100 * (1 - cheapest / dense_full[2]))
    for r in exits:
        if int(r["exit_block"]) == 10:
            computed[("exit after block 10, top-1 (%)", r["setting"], r["model"])] = float(r["acc1"])
    results = [dict(item=k[0], setting=k[1], model=k[2], computed=round(v, 2), paper=PAPER.get(k, ""))
               for k, v in sorted(computed.items())]
    write("results", results)
    for r in results:
        print(f"{r['item']:56s} {r['setting']:10s} {r['model']:6s} {r['computed']:7.2f}  paper {r['paper']}")
    print(f"wrote {FOLDER / 'results.csv'}")


def main():
    table = load_table(FOLDER)
    parser = argparse.ArgumentParser(description=f"Threshold sweep of {table['table']}.")
    parser.add_argument("cells", nargs="*", default=list(table["cells"]))
    parser.add_argument("--heads", type=Path, default=HEADS, help="folder of the trained heads")
    parser.add_argument("--plot-only", action="store_true", help="only redraw the figure and results.csv")
    args = parser.parse_args()
    for name in [] if args.plot_only else args.cells:
        cell = table["cells"][name]
        setting, model_name = name.split("_")
        model, cfg, epoch = backbone(cell)
        feats, logits, labels, depth = features(model, cell["family"], data(cfg, train=False))
        assert depth > max(EXITS), depth
        heads = exit_heads(feats.shape[-1], logits.shape[-1])
        heads.load_state_dict(torch.load(args.heads.expanduser() / f"{name}.pt", map_location="cuda")["heads"])
        cost = measure_cost(model, cell["family"], cfg, depth)
        print(f"{name} (epoch {epoch}): cost {({k: round(v, 4) for k, v in cost.items()})}", flush=True)
        head_gflops = 2 * feats.shape[-1] * (feats.shape[-1] + logits.shape[-1]) / 1e9
        exits, rows = sweep(setting, model_name, exit_probs(heads.eval(), feats, logits), labels, cost, depth,
                            head_gflops)
        cost = [dict(setting=setting, model=model_name, config=cell["config"], epoch=epoch,
                     **{k: round(v, 5) for k, v in cost.items()})]
        for output, new in (("exits", exits), ("sweep", rows), ("cost", cost)):  # replace this cell's rows
            write(output, [r for r in read(output) if (r["setting"], r["model"]) != (setting, model_name)] + new)
        del model, heads, feats
        torch.cuda.empty_cache()
    plot(read("sweep"))
    summarize(read("sweep"), read("exits"))


if __name__ == "__main__":
    main()

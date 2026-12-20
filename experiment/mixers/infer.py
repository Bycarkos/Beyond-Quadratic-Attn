"""tab:mixers and fig:efficiency-mixers: token mixers in the discrete setting (CIFAR-100, D = 768, H = 12, depth 12,
200 epochs).

  Top-1          : best-validation checkpoint of each cell (experiment/common.py helpers)
  Params, GFLOPs : the mixer alone, per layer and image (assets/benchmarking/benchmark_mixers_isolated.py, 196 patch
                   tokens at 224 px), for both implementations of the separable convolution (sepconv: cuDNN depthwise
                   convolutions, sepconvmm: Toeplitz matrix products)
  Img/s          : whole model at the best batch size, eager at 224 and 1024 px and compiled at 1024 px; the separable
                   convolution is timed as sepconvmm (experiment/efficiency/benchmark.py)
and the figure (improvement over dense by resolution, eager and compiled) in this folder.

    python -m experiment.mixers.infer
    python -m experiment.mixers.infer --resolutions 224 768 1024 --batch-sizes 8 256
    python -m experiment.mixers.infer --skip-accuracy --skip-benchmark --results experiments/SSOG/efficiency/kernels
"""

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

import torch

from eval_patch_size import MODEL_CLASSES
from experiment.common import best_checkpoint, evaluate, load_config, load_table, validation_loader
from experiment.efficiency.benchmark import ROOT, add_arguments, best_throughput, collect, fmt

FOLDER = Path(__file__).resolve().parent
PAPER = {  # cell: (top-1, params/layer (M), GFLOPs 224, GFLOPs 1024, img/s 224, img/s 1024, img/s 1024 compiled)
    "dense": (71.21, 2.36, 1.04, 70.9, 1353, 48, 58),
    "linear": (77.66, 2.36, 0.96, 20.1, 1179, 56, 84),
    "sepconv": (81.06, 1.22, 0.48, 10.5, 1563, 71, 102),
    "ssog": (81.05, 1.18, 0.50, 12.9, 1108, 57, 74),
}
PAPER_COLUMNS = ("acc1", "params_m", "gflops_224", "gflops_1024", "ips_224", "ips_1024", "ips_1024_compiled")
TIMED = {"dense": "dense", "linear": "linear", "sepconv": "sepconvmm", "ssog": "ssog"}
# The paper's mixer runs were trained with a Hugging Face ViT implementation of the same discrete block; its
# checkpoints map one to one onto DiscreteSSOG_ViT.
HF_KEYS = (
    (r"^vit\.embeddings\.patch_embeddings\.projection\.", "patch_embeddings.patch_embed.proj."),
    (r"^vit\.embeddings\.position_embeddings$", "patch_embeddings.pos_embed"),
    (r"^vit\.encoder\.layer\.(\d+)\.layernorm_before\.", r"blocks.\1.norm_attn."),
    (r"^vit\.encoder\.layer\.(\d+)\.layernorm_after\.", r"blocks.\1.norm_mlp."),
    (r"^vit\.encoder\.layer\.(\d+)\.attention\.ssog\.", r"blocks.\1.attn."),
    (r"^vit\.encoder\.layer\.(\d+)\.mlp\.", r"blocks.\1.mlp."),
    (r"^vit\.layernorm\.", "final_norm."),
)


def from_hf_layout(state: dict) -> dict:
    if not any(k.startswith("vit.embeddings.") for k in state):
        return state
    out = {}
    for key, value in state.items():
        for pattern, replacement in HF_KEYS:
            key = re.sub(pattern, replacement, key)
        out[key] = value
    return out


def accuracy(name: str, cell: dict) -> dict:
    cfg = load_config(cell["config"])
    model = MODEL_CLASSES[cell["family"]](**cfg.modeling.inputs)
    path = Path(cell["checkpoint"]).expanduser() if "checkpoint" in cell else best_checkpoint(cfg)
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(from_hf_layout({k.removeprefix("model."): v for k, v in state["state_dict"].items()}))
    result = evaluate(model.eval(), validation_loader(cfg))
    print(f"{name}: epoch {state.get('epoch')}, {result}", flush=True)
    return dict(epoch=state.get("epoch"), **result)


def variant(name: str, compiled: bool) -> str:
    """Benchmark variant of a cell: dense on its default kernel, the other mixers eager, or compiled."""
    mixer = TIMED[name]
    return f"{mixer}_{'compile' if compiled else 'default' if mixer == 'dense' else 'eager'}"


def operators(args) -> dict:
    """{mixer: row} of the operator benchmark at 224 and 1024 px (batch 64 for the latency)."""
    path = args.results / "mixer_operators.csv"
    if not args.skip_benchmark:
        subprocess.run([sys.executable, "-m", "assets.benchmarking.benchmark_mixers_isolated", "--output", str(path),
                        "--batch-sizes", "64"], cwd=ROOT, check=True)
    with open(path) as handle:
        return {(r["mixer"], int(r["resolution"])): r for r in csv.DictReader(handle)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--skip-accuracy", action="store_true", help="cost only (no checkpoints needed)")
    add_arguments(parser)
    args = parser.parse_args()
    cells = load_table(FOLDER)["cells"]
    acc = {} if args.skip_accuracy else {name: accuracy(name, cell) for name, cell in cells.items()}

    ops = operators(args)
    runs = collect([("vit", variant(name, compiled)) for name in cells for compiled in (False, True)], args)

    rows = []
    print(f"\n{'mixer':>8} | {'top-1':>6} {'params/layer':>12} {'GFLOPs 224/1024':>16} {'img/s 224/1024/1024c':>21} "
          f"| paper")
    for name in cells:
        eager, compiled = runs["vit", variant(name, False)], runs["vit", variant(name, True)]
        row = dict(cell=name, acc1=acc.get(name, {}).get("acc1"), epoch=acc.get(name, {}).get("epoch"),
                   params_m=int(ops[name, 224]["params"]) / 1e6,
                   gflops_224=float(ops[name, 224]["gflops_per_image"]),
                   gflops_1024=float(ops[name, 1024]["gflops_per_image"]),
                   ips_224=best_throughput(eager, 224, args.batch_sizes)[0],
                   ips_1024=best_throughput(eager, 1024, args.batch_sizes)[0],
                   ips_1024_compiled=best_throughput(compiled, 1024, args.batch_sizes)[0])
        row.update({f"paper_{k}": v for k, v in zip(PAPER_COLUMNS, PAPER[name])})
        rows.append(row)
        print(f"{name:>8} | {fmt(row['acc1'], 2, False):>6} {row['params_m']:11.2f}M "
              f"{row['gflops_224']:7.2f} / {row['gflops_1024']:5.1f} "
              f"{fmt(row['ips_224'], 0, False):>7} / {fmt(row['ips_1024'], 0, False)} / "
              f"{fmt(row['ips_1024_compiled'], 0, False)} | {PAPER[name]}")
    conv, toeplitz = ops["sepconv", 224], ops["sepconvmm", 224]
    print(f"separable convolution GFLOPs 224/1024: cuDNN {float(conv['gflops_per_image']):.2f} / "
          f"{float(ops['sepconv', 1024]['gflops_per_image']):.2f}, Toeplitz {float(toeplitz['gflops_per_image']):.2f} / "
          f"{float(ops['sepconvmm', 1024]['gflops_per_image']):.2f}; operator latency at 1024 px, batch 64: cuDNN "
          f"{ops['sepconv', 1024]['latency_ms_b64']} ms, Toeplitz {ops['sepconvmm', 1024]['latency_ms_b64']} ms")

    with open(FOLDER / "results.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    subprocess.run([sys.executable, "-m", "assets.plotting.plot_efficiency_mixers_by_resolution", "--results",
                    str(args.results), "--output-dir", str(FOLDER)], cwd=ROOT, check=True)
    print(f"wrote {FOLDER / 'results.csv'}")


if __name__ == "__main__":
    main()

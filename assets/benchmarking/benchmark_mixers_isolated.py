"""Operator-level cost of the token mixers of tab:mixers.

Each mixer is built alone at D = 768, H = 12 and fed the same [B, N, D] patch tokens (N = G^2, no CLS token, as in the
discrete SSoG layout) at the six benchmark resolutions:

  dense     : nn.MultiheadAttention(need_weights=False), PyTorch's default dispatch (FlashAttention on the A40)
  ssog      : fixed SSOGAttention, R = 4
  linear    : linear attention, elu + 1 features (models/token_mixers.py)
  sepconv   : depthwise separable convolution, rows then columns, filters of length 2G - 1 (cuDNN)
  sepconvmm : the same function as two products with Toeplitz matrices

FP16 autocast with FP32 parameters and torch.inference_mode, as in the full-model benchmark. Per operator and
resolution: parameters, forward FLOPs per image (FlopCounterMode, 2 per multiply-add, element-wise ops not counted;
dense through the math backend, as in count_flops.py), and per batch size the peak memory the forward call adds on top
of its input and weights (MiB) and the latency (10 warm-up + 50 measured calls).

    python -m assets.benchmarking.benchmark_mixers_isolated
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from models.SSOGViT import SSOGAttention
from models.token_mixers import TOKEN_MIXERS

DIM, HEADS, PATCH = 768, 12, 16
RESOLUTIONS = (224, 384, 512, 640, 768, 1024)
MIXERS = ("dense", "ssog", "linear", "sepconv", "sepconvmm")
OUTPUT = Path("experiments/SSOG/efficiency/kernels/mixer_operators.csv")


class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        self.mha = nn.MultiheadAttention(DIM, HEADS, batch_first=True)

    def forward(self, x):
        return self.mha(x, x, x, need_weights=False)[0]


def build(mixer: str, grid: int) -> nn.Module:
    if mixer == "dense":
        return Dense()
    if mixer == "ssog":
        return SSOGAttention(dim=DIM, num_heads=HEADS, grid_h=grid, grid_w=grid, num_atoms=4, lookat=False,
                             sigma_floor=0.25, has_cls_token=False, capture_attention=False)
    return TOKEN_MIXERS[mixer](dim=DIM, num_heads=HEADS, grid_h=grid, grid_w=grid)


def call(module, x):
    out = module(x)
    return out[0] if isinstance(out, tuple) else out


def measure(module, x, warmup=10, iters=50):
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(warmup):
            call(module, x)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        call(module, x)
        torch.cuda.synchronize()
        added = (torch.cuda.max_memory_allocated() - base) / 2**20
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            call(module, x)
        end.record()
        torch.cuda.synchronize()
    return added, start.elapsed_time(end) / iters


def flops_per_image(module, grid):
    x = torch.randn(1, grid * grid, DIM, device="cuda")
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        if isinstance(module, Dense):  # the fast path bypasses the counter: call the reference path
            torch.nn.functional.multi_head_attention_forward(
                x.transpose(0, 1), x.transpose(0, 1), x.transpose(0, 1), DIM, HEADS,
                module.mha.in_proj_weight, module.mha.in_proj_bias, None, None, False, 0.0,
                module.mha.out_proj.weight, module.mha.out_proj.bias, training=False, need_weights=False)
        else:
            call(module, x)
    return counter.get_total_flops()


def run(resolutions=RESOLUTIONS, mixers=MIXERS, batch_sizes=(8, 64)) -> list[dict]:
    rows = []
    for resolution in resolutions:
        grid = resolution // PATCH
        for mixer in mixers:
            torch.manual_seed(0)
            module = build(mixer, grid).cuda().eval()
            row = dict(mixer=mixer, resolution=resolution, tokens=grid * grid,
                       params=sum(p.numel() for p in module.parameters()),
                       gflops_per_image=flops_per_image(module, grid) / 1e9)
            for batch in batch_sizes:
                x = torch.randn(batch, grid * grid, DIM, device="cuda")
                try:
                    added, ms = measure(module, x)
                    row[f"added_mib_b{batch}"], row[f"latency_ms_b{batch}"] = round(added, 1), round(ms, 3)
                except torch.cuda.OutOfMemoryError:
                    row[f"added_mib_b{batch}"] = row[f"latency_ms_b{batch}"] = "oom"
                del x
                torch.cuda.empty_cache()
            rows.append(row)
            print(row, flush=True)
            del module
            torch.cuda.empty_cache()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[8, 64])
    args = parser.parse_args()
    rows = run(batch_sizes=args.batch_sizes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

"""Equivalence check for the kernel-fairness benchmark (tab:kernel-fairness).

Every benchmark variant must compute the same function. For each setting (continuous, discrete, looped) at D = 768 and
224 px, one model per mixer is built with fixed random weights, and its logits on 64 random images are compared:

  dense: PyTorch's default SDPA dispatch vs. forced math, flash and memory-efficient backends, and torch.compile
  ssog : eager vs. torch.compile
  both continuous models: the stock rollout (odeint, all 13 states kept) vs. the final-state Euler loop

All under FP16 autocast, as in the benchmark. The reference is the default dispatch, stock rollout, eager; reported are
the max absolute logit difference and the top-1 agreement, plus the attention kernels each dense variant ran.

    python -m assets.benchmarking.check_attention_backends
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

import assets.benchmarking.benchmark_efficiency_resolution as bench

CONFIG = "configs/benchmarks/efficiency_odevit_ssog_isolated.yaml"
SETTINGS = ("odevit", "vit", "bvit")
OUTPUT = Path("experiments/SSOG/efficiency/kernels/equivalence.json")


def logits(model, name, images, backend="default"):
    bench._ATTENTION_BACKEND = backend
    with torch.inference_mode(), bench.autocast_context("fp16"):
        out = bench.forward(model, name, images).float()
    bench._ATTENTION_BACKEND = "default"
    return out


def compare(reference, other):
    return {"max_abs_diff": float((reference - other).abs().max()),
            "reference_max_abs": float(reference.abs().max()),
            "top1_agreement": float((reference.argmax(-1) == other.argmax(-1)).float().mean())}


def build(name, cfg, final_state, seed=0):
    cfg = OmegaConf.create(OmegaConf.to_container(cfg))
    cfg.model.final_state_rollout = final_state
    torch.manual_seed(seed)
    model = bench.build_model(name, 224, cfg).eval().cuda()
    # torchvision ViTs start with a zero classifier head, which would make every logit 0.
    with torch.no_grad():
        for pname, p in model.named_parameters():
            if "head" in pname and not p.any():
                p.normal_(std=0.02)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    cfg = OmegaConf.load(CONFIG)
    torch.manual_seed(1)
    images = torch.randn(64, 3, 224, 224, device="cuda")
    results = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "images": 64, "resolution": 224,
               "weights": "random, seed 0 (identical across the variants of a model)"}

    for setting in SETTINGS:
        for mixer in ("dense", "ssog"):
            name = f"{setting}_base_{mixer}"
            model = build(name, cfg, final_state=False)
            ref = logits(model, name, images)
            entry = {}
            if mixer == "dense":
                for backend in ("math", "flash", "efficient"):
                    try:
                        entry[f"backend_{backend}"] = compare(ref, logits(model, name, images, backend))
                    except RuntimeError as error:
                        entry[f"backend_{backend}"] = {"error": str(error)[:300]}
                for backend in ("default", "math", "flash"):
                    bench._ATTENTION_BACKEND = backend
                    try:
                        entry[f"kernels_{backend}"] = bench.attention_kernels(model, name, images[:8], "fp16")
                    except RuntimeError as error:
                        entry[f"kernels_{backend}"] = ["error", str(error)[:300]]
                    bench._ATTENTION_BACKEND = "default"
            if setting == "odevit":
                final = build(name, cfg, final_state=True)
                final.load_state_dict(model.state_dict())
                entry["final_state_rollout"] = compare(ref, logits(final, name, images))
                del final
            compiled = torch.compile(model, dynamic=False)
            entry["compiled"] = compare(ref, logits(compiled, name, images))
            torch._dynamo.reset()
            results[name] = entry
            print(name, json.dumps(entry), flush=True)
            del model, compiled
            torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

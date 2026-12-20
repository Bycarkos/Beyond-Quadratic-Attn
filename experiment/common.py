"""Train and evaluate the cells of one paper table.

Each folder of experiment/ is one table (or figure) of the paper and lists its cells in cells.yaml:

    table: tab:steering
    columns: [acc1, acc3, acc5]
    cells:
      continuous_fixed_6:
        family: continuous
        config: ssog/cifar100/fixed_r4_nfe6.yaml
        paper: {acc1: 70.34, acc3: 85.66, acc5: 90.35}

``family`` selects the training entry point and the model class; ``entry`` overrides the entry point and ``train``
lists the configs of a run that was trained in several stages (resumed with other settings). Columns are
the metrics of ``evaluate`` (acc1, acc3, acc5, loss), ``epoch`` (best-validation epoch), ``params`` (millions) and
the SSoG geometry logged during training (``sigma_min``, ``mu_abs_mean``, ``effective_atoms``, ...).

    python -m experiment.<table>.train <cell> [hydra overrides]
    python -m experiment.<table>.infer [cells]
"""

from __future__ import annotations

import argparse
import csv
import importlib
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from hydra import compose, initialize_config_dir
from torch.utils.data import DataLoader

from dataset.collator import Collator
from eval_patch_size import MODEL_CLASSES
from main_classification_scratch import load_datasets, validation_transform
from models.SSOGViT import SSOGAttention
from trainers.loss_trainer_ssog_classification import ssog_statistics

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs/classification"
ENTRY_POINTS = {
    "continuous": "main_classification_ssog",
    "discrete": "main_classification_discrete_ssog",
    "looped": "main_classification_discrete_ssog",
    "dense_continuous": "main_classification_odevit_baseline",
    "dense_discrete": "main_classification_dense_vit_baseline",
    "dense_looped": "main_classification_bvit_baseline",
}

torch.set_float32_matmul_precision("medium")


def load_table(folder: Path) -> dict:
    return yaml.safe_load((folder / "cells.yaml").read_text())


def load_config(config: str, overrides=()):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIGS)):
        return compose(config_name=config, overrides=list(overrides))


def best_checkpoint(cfg) -> Path:
    """best_model_path of the ModelCheckpoint (monitor val/acc_1) in the newest last*.ckpt of the run."""
    folder = Path(str(cfg.modeling.checkpoint_path)).expanduser()
    for last in sorted(folder.glob("last*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True):
        callbacks = torch.load(last, map_location="cpu", weights_only=False, mmap=True)["callbacks"]
        best = next(v["best_model_path"] for k, v in callbacks.items() if "ModelCheckpoint" in k)
        if best and Path(best).is_file():
            return Path(best)
    raise FileNotFoundError(f"no best checkpoint recorded under {folder}")


def load_model(cell: dict, cfg):
    model = MODEL_CLASSES[cell["family"]](**cfg.modeling.inputs)
    path = Path(cell["checkpoint"]).expanduser() if "checkpoint" in cell else best_checkpoint(cfg)
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict({k.removeprefix("model."): v for k, v in state["state_dict"].items()}, strict=True)
    return model.eval(), state.get("epoch")


def validation_loader(cfg) -> DataLoader:
    collator = Collator(processor=None, use_processor=False, transform=validation_transform(cfg), train=False)
    return DataLoader(load_datasets(cfg)[1], **cfg.data.collator.val,
                      collate_fn=collator.classification_collate_fn)


@torch.no_grad()
def evaluate(model, loader, device="cuda") -> dict:
    model.to(device)
    hits, loss, total = torch.zeros(3), 0.0, 0
    for batch in loader:
        x = batch["pixel_values"]["pixel_values"].to(device, non_blocking=True)
        y = batch["labels"].to(device, non_blocking=True)
        logits = model(x).logits.float()
        loss += F.cross_entropy(logits, y, reduction="sum").item()
        top5 = logits.topk(5, dim=-1).indices
        hits += torch.stack([(top5[:, :k] == y[:, None]).any(-1).sum() for k in (1, 3, 5)]).cpu()
        total += y.numel()
    acc1, acc3, acc5 = (100 * hits / total).tolist()
    return dict(acc1=acc1, acc3=acc3, acc5=acc5, loss=loss / total)


def geometry(model) -> dict:
    attention = next((m for m in model.modules() if isinstance(m, SSOGAttention)), None)
    return {} if attention is None else {k: float(v) for k, v in ssog_statistics(attention).items()}


def train():
    folder = Path(importlib.import_module("__main__").__file__).parent
    parser = argparse.ArgumentParser(description=f"Train one cell of {load_table(folder)['table']}.")
    parser.add_argument("cell", choices=sorted(load_table(folder)["cells"]))
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. data.dataset.dataset_path=~/cifar")
    args = parser.parse_args()
    cell = load_table(folder)["cells"][args.cell]
    entry = importlib.import_module(cell.get("entry", ENTRY_POINTS[cell["family"]]))
    for config in cell.get("train", [cell["config"]]):
        entry.main(load_config(config, args.overrides))


def infer():
    folder = Path(importlib.import_module("__main__").__file__).parent
    table = load_table(folder)
    parser = argparse.ArgumentParser(description=f"Evaluate the cells of {table['table']}.")
    parser.add_argument("cells", nargs="*", default=sorted(table["cells"]))
    args = parser.parse_args()
    columns = table["columns"]
    rows = []
    for name in args.cells:
        cell = table["cells"][name]
        cfg = load_config(cell["config"])
        model, epoch = load_model(cell, cfg)
        row = dict(cell=name, epoch=epoch, params=sum(p.numel() for p in model.parameters()) / 1e6)
        row.update(geometry(model))
        if {"acc1", "acc3", "acc5", "loss"} & set(columns):
            row.update(evaluate(model, validation_loader(cfg)))
        row.update({f"paper_{k}": v for k, v in cell.get("paper", {}).items()})
        rows.append(row)
        print("  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    fields = ["cell"] + columns + [f"paper_{c}" for c in columns]
    with open(folder / "results.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {folder / 'results.csv'}")

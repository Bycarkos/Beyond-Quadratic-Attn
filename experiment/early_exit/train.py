"""fig:early-exit, training: exit heads on the frozen CIFAR-100 backbones (a simplified second stage of LGViT).

One head (LayerNorm, Linear(D, D), GELU, Linear(D, classes)) per exit after blocks 2, 4, 6, 8 and 10, or after as many
block applications (looped) or Euler steps (continuous-depth), on the pooled tokens: the class token where the model
has one (dense models, continuous SSoG), else the mean of the patch tokens. The final exit is the model's own
classifier. Features are cached once in FP16 from the training images and their horizontal flips (test-time
preprocessing); 30 epochs of AdamW (lr 1e-3, weight decay 0.05, cosine), loss 0.5 cross-entropy + 0.5 KL to the
model's own classifier.

    python -m experiment.early_exit.train <cell> [<cell> ...] [--heads ~/checkpoints/SSOG-Paper/early_exit]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset.collator import Collator
from experiment.common import load_config, load_model, load_table
from main_classification_scratch import load_datasets, validation_transform

FOLDER = Path(__file__).parent
HEADS = Path("~/checkpoints/SSOG-Paper/early_exit")
EXITS = (2, 4, 6, 8, 10)


def backbone(cell):
    cfg = load_config(cell["config"])
    model, epoch = load_model(cell, cfg)
    for module in model.modules():
        if hasattr(module, "capture_attention"):
            module.capture_attention = False
    return model.cuda(), cfg, epoch


def data(cfg, train: bool, flip: bool = False):
    transform = validation_transform(cfg)
    if flip:
        transform.transforms.insert(1, transforms.RandomHorizontalFlip(p=1.0))
    collator = Collator(processor=None, use_processor=False, transform=transform, train=False)
    return DataLoader(load_datasets(cfg)[0 if train else 1], batch_size=128, shuffle=False, num_workers=4,
                      pin_memory=True, collate_fn=collator.classification_collate_fn)


def forward(model, family, images, **kwargs):
    if family in ("continuous", "dense_continuous"):
        kwargs.update(regularize=False, output_attentions=False)
    return model(images, **kwargs)


def pool(tokens, model, family):
    has_cls = family.startswith("dense") or (family == "continuous" and model.has_cls_token)
    return tokens[:, 0] if has_cls else tokens.mean(dim=1)


@torch.no_grad()
def features(model, family, loader):
    """Pooled tokens after each exit block / step [n_exits, N, D] (FP16), final logits [N, C], labels [N], depth."""
    feats, logits, labels = [], [], []
    for batch in loader:
        x = batch["pixel_values"]["pixel_values"].cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = forward(model, family, x, output_hidden_states=True)
        states = out.hidden_states
        feats.append(torch.stack([pool(states[i], model, family) for i in EXITS]).half())
        logits.append(out.logits.float())
        labels.append(batch["labels"].cuda())
    return torch.cat(feats, 1), torch.cat(logits), torch.cat(labels), len(states) - 1


def exit_heads(dim, classes):
    return nn.ModuleList(nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, classes))
                         for _ in EXITS).cuda()


def train_heads(train_feats, train_logits, train_labels, dim, classes, epochs=30, batch=512):
    heads = exit_heads(dim, classes)
    opt = torch.optim.AdamW(heads.parameters(), lr=1e-3, weight_decay=0.05)
    n = train_labels.numel()
    steps = epochs * math.ceil(n / batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))
    soft = F.softmax(train_logits, -1)
    for epoch in range(epochs):
        perm = torch.randperm(n, device="cuda")
        total = 0.0
        for j in range(0, n, batch):
            idx = perm[j:j + batch]
            loss = 0.0
            for k, head in enumerate(heads):
                z = head(train_feats[k, idx].float())
                loss = loss + 0.5 * F.cross_entropy(z, train_labels[idx]) + 0.5 * F.kl_div(
                    F.log_softmax(z, -1), soft[idx], reduction="batchmean")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * idx.numel()
        if (epoch + 1) % 10 == 0:
            print(f"  epoch {epoch + 1}: loss {total / n / len(EXITS):.4f}", flush=True)
    return heads.eval()


def main():
    table = load_table(FOLDER)
    parser = argparse.ArgumentParser(description=f"Train the exit heads of {table['table']}.")
    parser.add_argument("cells", nargs="+", choices=list(table["cells"]))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--heads", type=Path, default=HEADS, help="folder of the trained heads")
    args = parser.parse_args()
    for name in args.cells:
        torch.manual_seed(args.seed)
        cell = table["cells"][name]
        model, cfg, epoch = backbone(cell)
        train = [features(model, cell["family"], data(cfg, True, flip)) for flip in (False, True)]
        feats = torch.cat([t[0] for t in train], 1)
        logits, labels = (torch.cat([t[i] for t in train]) for i in (1, 2))
        print(f"{name}: {cell['config']} (epoch {epoch}), {labels.numel()} training features", flush=True)
        heads = train_heads(feats, logits, labels, feats.shape[-1], logits.shape[-1], epochs=args.epochs)
        path = args.heads.expanduser() / f"{name}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(heads=heads.state_dict(), exits=EXITS, config=cell["config"], backbone_epoch=epoch), path)
        print(f"wrote {path}", flush=True)
        del model, feats
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

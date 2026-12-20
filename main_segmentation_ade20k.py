"""ADE20K semantic segmentation with the discrete ImageNet-1k backbones: a linear head (BatchNorm and a 1x1
convolution) on the final normalized patch tokens, the [CLS] token dropped.

    python main_segmentation_ade20k.py -c segmentation/ade20k/finetune_dense.yaml [hydra overrides]

segmentation.frozen: true trains the head only (frozen probe), false the backbone as well (FP16 with gradient
scaling and clipping). Saves the head (and the fine-tuned backbone) to modeling.checkpoint_path/<name>.pt and
reports single-scale mIoU and pixel accuracy on the 2,000 validation images: each image is resized to the input
size and the logits are upsampled bilinearly to its original size.
"""

import argparse
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from hydra import compose, initialize
from torch.utils.data import DataLoader

from dataset.ade20k import ADE20K, IGNORE
from models.dense_prediction import TokenGridBackbone, build_backbone, linear_head
from models.SSOGViT import SSOGAttention

torch.set_float32_matmul_precision("medium")


def build(cfg):
    """(backbone, feature map [B, D, G, G] under FP16 autocast, head) on the GPU."""
    inputs = cfg.modeling.inputs
    backbone = build_backbone(cfg).cuda()
    features = TokenGridBackbone(backbone, int(inputs.patch_size), int(inputs.dim), autocast="fp16", norm=False)
    return backbone, features, linear_head(int(inputs.dim), int(cfg.data.dataset.num_classes)).cuda()


def checkpoint_file(cfg) -> Path:
    return Path(str(cfg.modeling.checkpoint_path)).expanduser() / f"{cfg.modeling.checkpoint_name}.pt"


def steering_scale(model) -> float | None:
    """Mean softplus of the steering gates (mu, sigma and lambda scales of every layer)."""
    gates = [F.softplus(getattr(m, f"raw_{name}_scale")).item() for m in model.modules()
             if isinstance(m, SSOGAttention) and m.lookat for name in ("mu_delta", "sigma_delta", "lambda_gate")]
    return sum(gates) / len(gates) if gates else None


@torch.no_grad()
def evaluate(cfg, features, head) -> dict:
    features.eval()
    head.eval()
    data = ADE20K(cfg.data.dataset.dataset_path, "validation", int(cfg.modeling.inputs.img_size), train=False)
    classes = int(cfg.data.dataset.num_classes)
    confusion = torch.zeros(classes, classes, dtype=torch.long, device="cuda")
    for image, label in DataLoader(data, batch_size=1, num_workers=cfg.data.num_workers):
        label = label[0].cuda()
        logits = F.interpolate(head(features(image.cuda())), size=label.shape, mode="bilinear", align_corners=False)
        valid = label != IGNORE
        confusion += torch.bincount(label[valid] * classes + logits.argmax(1)[0][valid],
                                    minlength=classes ** 2).view(classes, classes)
    tp = confusion.diag().float()
    union = confusion.sum(0).float() + confusion.sum(1).float() - tp
    present = union > 0
    return dict(miou=float((tp[present] / union[present]).mean() * 100),
                pixel_acc=float(tp.sum() / confusion.sum() * 100))


def main(cfg):
    seg = cfg.segmentation
    torch.manual_seed(int(seg.seed))
    random.seed(int(seg.seed))
    backbone, features, head = build(cfg)
    if seg.frozen:
        backbone.eval().requires_grad_(False)
        groups = [dict(params=head.parameters(), lr=float(seg.head_lr), weight_decay=float(seg.head_weight_decay))]
    else:
        groups = [dict(params=backbone.parameters(), lr=float(seg.backbone_lr),
                       weight_decay=float(seg.backbone_weight_decay)),
                  dict(params=head.parameters(), lr=float(seg.head_lr), weight_decay=float(seg.head_weight_decay))]
    optimizer = torch.optim.AdamW(groups)
    iterations, warmup = int(seg.iterations), int(seg.warmup)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (
        1 + math.cos(math.pi * min(1.0, s / iterations))))
    scaler = torch.amp.GradScaler("cuda", enabled=not seg.frozen)
    data = ADE20K(cfg.data.dataset.dataset_path, "training", int(cfg.modeling.inputs.img_size), train=True,
                  crop_scale=cfg.data.crop_scale)
    loader = DataLoader(data, batch_size=int(seg.batch_size), shuffle=True, num_workers=cfg.data.num_workers,
                        pin_memory=True, drop_last=True, persistent_workers=True)
    parameters = [p for group in optimizer.param_groups for p in group["params"]]

    step, micro, start = 0, 0, time.time()
    head.train()
    optimizer.zero_grad(set_to_none=True)
    while step < iterations:
        for images, labels in loader:
            images, labels = images.cuda(non_blocking=True), labels.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=not seg.frozen):
                logits = F.interpolate(head(features(images)), size=labels.shape[-2:], mode="bilinear",
                                       align_corners=False)
                loss = F.cross_entropy(logits.float(), labels, ignore_index=IGNORE) / int(seg.accumulation)
            scaler.scale(loss).backward()
            micro += 1
            if micro % int(seg.accumulation):
                continue
            if seg.gradient_clip_val:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, float(seg.gradient_clip_val))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1
            if step % 500 == 0:
                print(f"step {step} loss {loss.item() * int(seg.accumulation):.4f} ({time.time() - start:.0f}s) "
                      f"steering {steering_scale(backbone)}", flush=True)
            if step >= iterations:
                break

    path = checkpoint_file(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"head": head.state_dict()} if seg.frozen else {"model": backbone.state_dict(), "head": head.state_dict()},
               path)
    result = dict(**evaluate(cfg, features, head), steering=steering_scale(backbone),
                  train_seconds=round(time.time() - start))
    print(f"saved {path}\n{result}", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config_file", required=True, help="Config under configs/classification/segmentation/ade20k.")
    parser.add_argument("overrides", nargs="*", help="Optional Hydra overrides.")
    args = parser.parse_args()
    with initialize(version_base=None, config_path="configs/classification"):
        main(compose(config_name=args.config_file, overrides=args.overrides))

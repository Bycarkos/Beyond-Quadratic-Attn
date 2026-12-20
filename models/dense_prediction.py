"""Dense prediction on top of the ImageNet-1k classification backbones.

``build_backbone`` returns any model of ``eval_patch_size.MODEL_CLASSES``
(chosen by ``modeling.family``) at the input size of the config, initialized
from its ImageNet-1k checkpoint and without its classification head.
``TokenGridBackbone`` turns its final patch tokens into a [B, D, H/p, W/p]
map (prefix tokens dropped). Two heads use it:

* ``SegmentationModel`` (document layout): a ViTDet simple feature pyramid
  (strides 4-32) and a Panoptic-FPN-style semantic head; only the backbone
  runs under autocast, the neck and the head in fp32.
* ``linear_head`` (ADE20K): BatchNorm and a 1x1 convolution on the map.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_patch_size import MODEL_CLASSES, rescale_geometry, resize_pos_embed
from models.SSOGViT import SSOGAttention

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HEAD_KEYS = ("classifier.", "vit.heads.")
POS_KEYS = ("patch_embeddings.pos_embed", "vit.encoder.pos_embedding")
STEERING = ("mu_delta", "sigma_delta", "lambda_gate")
AUTOCAST = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}


def load_backbone_state(model: nn.Module, state: dict):
    """Strict load, except the classification head (dropped) and, for a model with content steering, the
    steering parameters a fixed-SSoG checkpoint does not have (they keep their zero / gate initialization)."""
    state = {k.removeprefix("model."): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict({k: v for k, v in state.items() if not k.startswith(HEAD_KEYS)},
                                                strict=False)
    missing = [k for k in missing if not any(s in k for s in STEERING)]
    if missing or unexpected:
        raise RuntimeError(f"backbone mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}")


def build_backbone(cfg) -> nn.Module:
    """modeling.family at modeling.inputs.img_size, from setup.experiment.pretrained_checkpoint_path: position
    embeddings interpolated bicubically to the new grid, SSoG Gaussians in token units (``modeling.geometry:
    image`` rescales them to cover the pretraining image fraction), steering gates (raw value
    ``modeling.steer_gate_init``) set after loading, so a steered model starts as the fixed one."""
    inputs = dict(cfg.modeling.inputs)
    model = MODEL_CLASSES[cfg.modeling.family](**inputs)
    if hasattr(model, "classifier"):
        model.classifier = nn.Identity()
    else:
        model.vit.heads = nn.Identity()
    path = Path(str(cfg.setup.experiment.pretrained_checkpoint_path)).expanduser()
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    pos_key = next(k for k in state if k.removeprefix("model.").startswith(POS_KEYS))
    old_grid, grid = math.isqrt(state[pos_key].shape[1]), inputs["img_size"] // inputs["patch_size"]
    state[pos_key] = resize_pos_embed(state[pos_key], old_grid, grid)
    load_backbone_state(model, state)
    if cfg.modeling.get("geometry", "token") == "image":
        rescale_geometry(model, grid / old_grid)
    gate = cfg.modeling.get("steer_gate_init")
    if gate is not None:
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, SSOGAttention) and module.lookat:
                    for name in ("raw_mu_delta_scale", "raw_sigma_delta_scale", "raw_lambda_gate_scale"):
                        getattr(module, name).fill_(float(gate))
    return model


class TokenGridBackbone(nn.Module):
    """Final patch tokens of a classification model as a [B, D, H/p, W/p] map, optionally layer-normalized."""

    def __init__(self, model: nn.Module, patch_size: int, dim: int, autocast: str = "bf16", norm: bool = True):
        super().__init__()
        self.model, self.patch_size, self.dim = model, patch_size, dim
        self.norm = nn.LayerNorm(dim, eps=1e-6) if norm else nn.Identity()
        self.autocast_dtype = AUTOCAST[autocast]

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        enabled = self.autocast_dtype is not None and pixel_values.is_cuda
        with torch.autocast("cuda", dtype=self.autocast_dtype or torch.bfloat16, enabled=enabled):
            tokens = self.model(pixel_values=pixel_values, output_attentions=False).last_hidden_state.float()
        b, n, d = tokens.shape
        grid = pixel_values.shape[-1] // self.patch_size
        tokens = self.norm(tokens[:, n - grid * grid:])
        return tokens.transpose(1, 2).reshape(b, d, grid, grid)


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class SimpleFeaturePyramid(nn.Module):
    """ViTDet simple feature pyramid: deconvolutions to strides p/4 and p/2, the map at p, max-pooling to 2p."""

    def __init__(self, backbone: TokenGridBackbone, out_channels: int = 256):
        super().__init__()
        self.backbone, self.out_channels = backbone, out_channels
        d = backbone.dim
        self.scales = nn.ModuleList([
            nn.Sequential(nn.ConvTranspose2d(d, d // 2, 2, 2), LayerNorm2d(d // 2), nn.GELU(),
                          nn.ConvTranspose2d(d // 2, d // 4, 2, 2)),
            nn.ConvTranspose2d(d, d // 2, 2, 2),
            nn.Identity(),
            nn.MaxPool2d(2, 2),
        ])
        self.outputs = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c, out_channels, 1, bias=False), LayerNorm2d(out_channels),
                          nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False), LayerNorm2d(out_channels))
            for c in (d // 4, d // 2, d, d)
        ])

    def forward(self, pixel_values: torch.Tensor) -> list:
        x = self.backbone(pixel_values)
        return [out(scale(x)) for scale, out in zip(self.scales, self.outputs)]


class SegmentationModel(nn.Module):
    """Each pyramid level goes through a 3x3 conv block and is upsampled to stride 4; the sum is classified into
    num_classes + 1 labels (0 = background) and upsampled to the input. Inputs are images in [0, 1]."""

    def __init__(self, pyramid: SimpleFeaturePyramid, num_classes: int, head_channels: int = 128):
        super().__init__()
        self.pyramid = pyramid
        c = pyramid.out_channels
        self.lateral = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c, head_channels, 3, padding=1, bias=False), nn.GroupNorm(32, head_channels),
                          nn.ReLU(inplace=True))
            for _ in range(4)
        ])
        self.classifier = nn.Conv2d(head_channels, num_classes + 1, 1)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.pyramid((images - self.mean) / self.std)
        target = features[0].shape[-2:]
        fused = 0
        for block, feature in zip(self.lateral, features):
            y = block(feature)
            if y.shape[-2:] != target:
                y = F.interpolate(y, size=target, mode="bilinear", align_corners=False)
            fused = fused + y
        logits = self.classifier(fused)
        return F.interpolate(logits, size=images.shape[-2:], mode="bilinear", align_corners=False)


def build_segmentation_model(cfg) -> SegmentationModel:
    inputs = cfg.modeling.inputs
    backbone = TokenGridBackbone(build_backbone(cfg), int(inputs.patch_size), int(inputs.dim),
                                 autocast=cfg.modeling.backbone_autocast)
    pyramid = SimpleFeaturePyramid(backbone, out_channels=int(cfg.segmentation.neck_channels))
    return SegmentationModel(pyramid, int(cfg.data.dataset.num_classes), int(cfg.segmentation.head_channels))


def linear_head(dim: int, num_classes: int) -> nn.Sequential:
    return nn.Sequential(nn.BatchNorm2d(dim), nn.Conv2d(dim, num_classes, 1))

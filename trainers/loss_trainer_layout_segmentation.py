"""Lightning module for document layout segmentation: pixel-wise cross-entropy over background and the
layout classes; validation reports mIoU (background included), foreground mIoU, pixel accuracy and
per-class IoU over the whole split."""

from __future__ import annotations

import lightning as L
import torch
import torch.nn.functional as F


class SegmentationEvaluator:
    """Confusion matrix over num_labels labels; IoU averaged over the labels present in the ground truth."""

    def __init__(self, num_labels: int):
        self.num_labels = num_labels
        self.reset()

    def reset(self):
        self.confusion = torch.zeros(self.num_labels, self.num_labels, dtype=torch.int64)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, masks: torch.Tensor):
        pred, true = logits.argmax(1).flatten().cpu(), masks.flatten().cpu()
        self.confusion += torch.bincount(true * self.num_labels + pred,
                                         minlength=self.num_labels ** 2).view(self.num_labels, self.num_labels)

    def compute(self) -> dict:
        conf = self.confusion.double()
        tp = conf.diag()
        union = conf.sum(0) + conf.sum(1) - tp
        present = conf.sum(1) > 0
        iou = torch.where(union > 0, tp / union.clamp_min(1), torch.zeros_like(tp))
        result = {"mIoU": float(iou[present].mean()), "mIoU_fg": float(iou[1:][present[1:]].mean()),
                  "pixel_acc": float(tp.sum() / conf.sum().clamp_min(1))}
        result.update({f"IoU/{c}": float(iou[c]) for c in range(self.num_labels) if present[c]})
        return {k: 100 * v for k, v in result.items()}


class LayoutSegmentationTrainer(L.LightningModule):
    def __init__(self, model, optimizer, scheduler, class_names):
        super().__init__()
        self.model, self.optimizer, self.scheduler = model, optimizer, scheduler
        self.labels = ["background", *class_names]
        self.evaluator = SegmentationEvaluator(len(self.labels))

    def configure_optimizers(self):
        return {"optimizer": self.optimizer,
                "lr_scheduler": {"scheduler": self.scheduler, "interval": "step", "frequency": 1, "name": "learning_rate"}}

    def on_fit_start(self):
        if self.trainer.world_size > 1:
            raise RuntimeError("The segmentation evaluator is not distributed: train on one GPU.")

    def training_step(self, batch, batch_idx):
        images, masks = batch
        loss = F.cross_entropy(self.model(images), masks)
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=len(images))
        return loss

    def on_validation_epoch_start(self):
        self.evaluator.reset()

    def validation_step(self, batch, batch_idx):
        images, masks = batch
        logits = self.model(images)
        self.log("val/loss", F.cross_entropy(logits, masks), on_epoch=True, batch_size=len(images))
        self.evaluator.update(logits, masks)

    def on_validation_epoch_end(self):
        for key, value in self.evaluator.compute().items():
            if key.startswith("IoU/"):
                key = "IoU/" + self.labels[int(key[4:])]
            self.log(f"val/{key}", value, prog_bar=key == "mIoU")

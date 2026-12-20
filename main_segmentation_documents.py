"""Layout segmentation of document pages (DocLayNet v1.2, Beyond Words) with the ImageNet-1k backbones.

    python main_segmentation_documents.py -c segmentation/doclaynet/discrete_ssog.yaml [hydra overrides]

The backbone (modeling.family) starts from its ImageNet-1k checkpoint and is fine-tuned with a ViTDet simple
feature pyramid and a semantic head (models/dense_prediction.py). One GPU; the checkpoint of the best
validation epoch (val/mIoU) is kept as best-<epoch>-<name>.ckpt, plus last.ckpt.
"""

import argparse
import math
import warnings

import torch
import wandb
from hydra import compose, initialize
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint, ModelSummary
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from dataset.documents import CLASSES, collate, load_pages
from main_classification_scratch import get_warmup_scheduler, resolve_resume_checkpoint
from models.dense_prediction import build_segmentation_model
from trainers.loss_trainer_layout_segmentation import LayoutSegmentationTrainer

torch.set_float32_matmul_precision("medium")
warnings.filterwarnings("ignore", message=".*does not have many workers.*")
NO_DECAY = ("pos_embed", "pos_embedding", "cls_token", "class_token")


def build_optimizer(model, optimizer_cfg):
    """AdamW without weight decay on 1-D parameters, position embeddings and class tokens."""
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (no_decay if parameter.ndim < 2 or name.endswith(NO_DECAY) else decay).append(parameter)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": float(optimizer_cfg.weight_decay)}, {"params": no_decay, "weight_decay": 0.0}],
        lr=float(optimizer_cfg.lr), betas=tuple(optimizer_cfg.betas), eps=float(optimizer_cfg.eps))


def main(cfg):
    experiment = cfg.setup.experiment
    seed_everything(int(experiment.seed), workers=True)
    size = int(cfg.modeling.inputs.img_size)
    train_loader = DataLoader(load_pages(cfg.data.dataset, "train", size), collate_fn=collate, **cfg.data.collator.train)
    val_loader = DataLoader(load_pages(cfg.data.dataset, "val", size), collate_fn=collate, **cfg.data.collator.val)

    model = build_segmentation_model(cfg)
    optimizer = build_optimizer(model, cfg.setup.optimizer)
    accumulation = int(experiment.accumulation_steps)
    steps_per_epoch = math.ceil(len(train_loader) / accumulation)
    sched = cfg.setup.scheduler
    scheduler = get_warmup_scheduler(
        optimizer,
        num_warmup_steps=int(round(float(sched.warmup_epochs) * steps_per_epoch)),
        num_training_steps=int(experiment.epochs) * steps_per_epoch,
        scheduler_type=sched.type,
        min_lr=sched.min_lr,
        warmup_start_factor=float(sched.warmup_start_factor),
    )
    module = LayoutSegmentationTrainer(model, optimizer, scheduler, CLASSES[cfg.data.dataset.name])

    logger = False
    if cfg.log_wandb:
        logger = WandbLogger(**cfg.setup.wandb, settings=wandb.Settings(code_dir="./"),
                             config=OmegaConf.to_container(cfg, resolve=True))
    name = cfg.modeling.checkpoint_name
    callbacks = [
        ModelSummary(max_depth=2),
        ModelCheckpoint(monitor="val/mIoU", mode="max", save_top_k=1, save_last=True, filename=f"best-{{epoch:03d}}-{name}",
                        dirpath=cfg.modeling.checkpoint_path, auto_insert_metric_name=False),
    ]
    if logger:
        callbacks.append(LearningRateMonitor(logging_interval="step"))

    trainer = Trainer(
        accelerator="auto",
        devices=1,
        precision=cfg.setup.hardware.precision,
        max_epochs=int(experiment.epochs),
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=int(experiment.log_every),
        accumulate_grad_batches=accumulation,
        gradient_clip_val=float(experiment.gradient_clip_val),
        gradient_clip_algorithm="norm",
        limit_train_batches=experiment.get("limit_train_batches"),
        limit_val_batches=experiment.get("limit_val_batches"),
    )
    resume = resolve_resume_checkpoint(cfg)
    trainer.fit(module, train_loader, val_loader, ckpt_path=resume, weights_only=False if resume else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config_file", required=True, help="Config under configs/classification/segmentation.")
    parser.add_argument("overrides", nargs="*", help="Optional Hydra overrides.")
    args = parser.parse_args()
    with initialize(version_base=None, config_path="configs/classification"):
        main(compose(config_name=args.config_file, overrides=args.overrides))

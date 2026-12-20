"""tab:documents: mIoU of the best-validation checkpoint of each cell, on the DocLayNet validation split and on the
Beyond Words test pages (its official validation split). Writes results.csv in this folder.

    python -m experiment.documents.infer [cells]
"""

import argparse
import csv
import re
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset.documents import BEYOND_WORDS, collate, load_pages
from experiment.common import best_checkpoint, load_config, load_table
from models.dense_prediction import build_segmentation_model
from trainers.loss_trainer_layout_segmentation import SegmentationEvaluator

FOLDER = Path(__file__).parent
BACKBONE = "pyramid.backbone.model."
HF_NAMES = {"embeddings.patch_embeddings.projection.": "conv_proj.", "embeddings.position_embeddings": "encoder.pos_embedding",
            "embeddings.cls_token": "class_token", "layernorm.": "encoder.ln."}
HF_SSOG = {"embeddings.patch_embeddings.projection.": "patch_embeddings.patch_embed.proj.",
           "embeddings.position_embeddings": "patch_embeddings.pos_embed", "layernorm.": "final_norm."}


def from_hf_vit(state: dict) -> dict:
    """The fine-tuned checkpoints of the paper hold the backbone under the key names of a Hugging Face port of the
    same models (identical operators); map them to the release models and drop the unused ImageNet classifier."""
    ssog = any(".attention.ssog." in k for k in state)
    out, qkv = {}, {}
    for key, value in state.items():
        if not key.startswith(BACKBONE):
            out[key] = value
            continue
        k = key[len(BACKBONE):]
        if k.startswith(("classifier.", "vit.heads.")):
            continue
        if not k.startswith("vit."):
            out[key] = value
            continue
        k = k[4:]
        layer = re.match(r"encoder\.layer\.(\d+)\.(.*)", k)
        if layer and ssog:
            i, rest = layer.groups()
            rest = (rest.replace("layernorm_before.", "norm_attn.").replace("layernorm_after.", "norm_mlp.")
                    .replace("attention.ssog.", "attn."))
            out[f"{BACKBONE}blocks.{i}.{rest}"] = value
        elif layer:
            i, rest = layer.groups()
            prefix = f"{BACKBONE}vit.encoder.layers.encoder_layer_{i}."
            projection = re.match(r"attention\.([qkv])_proj\.(weight|bias)", rest)
            if projection:
                qkv.setdefault((prefix, projection[2]), {})[projection[1]] = value
                continue
            rest = (rest.replace("attention.o_proj.", "self_attention.out_proj.").replace("layernorm_before.", "ln_1.")
                    .replace("layernorm_after.", "ln_2.").replace("mlp.fc1.", "mlp.0.").replace("mlp.fc2.", "mlp.3."))
            out[prefix + rest] = value
        else:
            names = HF_SSOG if ssog else HF_NAMES
            old = next(n for n in names if k.startswith(n))
            out[BACKBONE + ("" if ssog else "vit.") + names[old] + k[len(old):]] = value
    for (prefix, kind), parts in qkv.items():
        out[f"{prefix}self_attention.in_proj_{kind}"] = torch.cat([parts["q"], parts["k"], parts["v"]])
    return out


def checkpoint(cfg) -> Path:
    best = sorted(Path(str(cfg.modeling.checkpoint_path)).expanduser().glob("best-*.ckpt"))
    return best[-1] if best else best_checkpoint(cfg)


@torch.no_grad()
def evaluate(cfg) -> float:
    model = build_segmentation_model(cfg)
    state = torch.load(checkpoint(cfg), map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict(from_hf_vit({k.removeprefix("model."): v for k, v in state.items()}), strict=True)
    model.cuda().eval()
    split = "test" if cfg.data.dataset.name == BEYOND_WORDS else "val"
    loader = DataLoader(load_pages(cfg.data.dataset, split, int(cfg.modeling.inputs.img_size)), collate_fn=collate,
                        **cfg.data.collator.val)
    evaluator = SegmentationEvaluator(int(cfg.data.dataset.num_classes) + 1)
    for images, masks in loader:
        evaluator.update(model(images.cuda(non_blocking=True)), masks)
    return evaluator.compute()["mIoU"]


if __name__ == "__main__":
    cells = load_table(FOLDER)["cells"]
    parser = argparse.ArgumentParser()
    parser.add_argument("cells", nargs="*", default=list(cells))
    args = parser.parse_args()
    rows = []
    for name in args.cells:
        rows.append(dict(cell=name, miou=evaluate(load_config(cells[name]["config"])), paper_miou=cells[name]["paper"]["miou"]))
        print(f"{name:40s} mIoU {rows[-1]['miou']:.1f} (paper {rows[-1]['paper_miou']})", flush=True)
    with open(FOLDER / "results.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

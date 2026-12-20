"""Document pages for layout segmentation: DocLayNet v1.2 and Beyond Words.

Both datasets come with boxes only, so the target is a semantic class map
rasterized from them: every pixel takes the class of the smallest box that
covers it (0 = background). Pages are resized to img_size x img_size, so the
patch grid of the backbone is fixed.

* DocLayNet v1.2 (docling-project/DocLayNet-v1.2, 11 classes): square
  1025 x 1025 renders, resized; splits train / val (validation) / test.
* Beyond Words (biglam/loc_beyond_words, 7 classes): historical newspaper
  pages, resized to a long side of img_size and pasted at the top-left of a
  white page (no distortion). The release has train and validation only:
  ``val`` is a fixed 15% of the official train split (seed 0) for checkpoint
  selection, ``train`` the other 85%, and ``test`` the official validation split.
"""

from __future__ import annotations

import os
import random

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

DOCLAYNET = "docling-project/DocLayNet-v1.2"
BEYOND_WORDS = "biglam/loc_beyond_words"
CLASSES = {
    DOCLAYNET: ("Caption", "Footnote", "Formula", "List-item", "Page-footer", "Page-header",
                "Picture", "Section-header", "Table", "Text", "Title"),
    BEYOND_WORDS: ("Photograph", "Illustration", "Map", "Comics/Cartoon", "Editorial Cartoon", "Headline",
                   "Advertisement"),
}


def rasterize_boxes(boxes: torch.Tensor, labels: torch.Tensor, size: int) -> torch.Tensor:
    """[size, size] class map: boxes painted largest first, so each pixel keeps the smallest box covering it."""
    mask = torch.zeros(size, size, dtype=torch.int64)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    for i in torch.argsort(areas, descending=True).tolist():
        x0, y0, x1, y1 = (int(round(v)) for v in boxes[i].tolist())
        mask[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)] = labels[i]
    return mask


class LayoutPages(Dataset):
    """Items are (image [3, S, S] in [0, 1], class map [S, S]); boxes under 1 px on a side are dropped."""

    def __init__(self, name: str, hf_split, img_size: int):
        self.name, self.data, self.size = name, hf_split, int(img_size)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        image = item["image"]
        image = (image if isinstance(image, Image.Image) else Image.fromarray(image)).convert("RGB")
        width, height = image.size
        size = self.size
        if self.name == BEYOND_WORDS:
            scale = size / max(width, height)
            new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
            boxes = torch.tensor([o["bbox"] for o in item["objects"]], dtype=torch.float32).reshape(-1, 4)
            labels = torch.tensor([o["category_id"] + 1 for o in item["objects"]], dtype=torch.int64)
        else:
            new_w = new_h = size
            boxes = torch.tensor(item["bboxes"], dtype=torch.float32).reshape(-1, 4)
            labels = torch.tensor(item["category_id"], dtype=torch.int64).reshape(-1)
        page = TF.to_tensor(TF.resize(image, [new_h, new_w], interpolation=TF.InterpolationMode.BICUBIC,
                                      antialias=True)).clamp_(0, 1)
        canvas = torch.ones(3, size, size)
        canvas[:, :new_h, :new_w] = page

        boxes[:, 2:] += boxes[:, :2]  # xywh -> xyxy
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, width) * (new_w / width)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, height) * (new_h / height)
        keep = ((boxes[:, 2] - boxes[:, 0]) >= 1) & ((boxes[:, 3] - boxes[:, 1]) >= 1)
        return canvas, rasterize_boxes(boxes[keep], labels[keep], size)


def load_pages(data_cfg, split: str, img_size: int) -> LayoutPages:
    """split: train | val | test of data_cfg.name (DocLayNet or Beyond Words)."""
    from datasets import load_dataset

    name, cache = data_cfg.name, os.path.expanduser(data_cfg.dataset_path)
    if name == DOCLAYNET:
        hf_split = {"train": "train", "val": "validation", "test": "test"}[split]
        data = load_dataset(name, cache_dir=cache, split=hf_split).select_columns(["image", "bboxes", "category_id"])
    elif name == BEYOND_WORDS:
        data = load_dataset(name, cache_dir=cache, split="validation" if split == "test" else "train")
        if split != "test":
            order = list(range(len(data)))
            random.Random(0).shuffle(order)
            n_val = int(round(0.15 * len(order)))
            data = data.select(sorted(order[:n_val] if split == "val" else order[n_val:]))
        data = data.select_columns(["image", "width", "height", "objects"])
    else:
        raise ValueError(f"unknown document dataset {name!r}")
    if int(data_cfg.num_classes) != len(CLASSES[name]):
        raise ValueError(f"data.dataset.num_classes={data_cfg.num_classes}, but {name} has {len(CLASSES[name])}")
    return LayoutPages(name, data, img_size)


def collate(batch):
    images, masks = zip(*batch)
    return torch.stack(images), torch.stack(masks)

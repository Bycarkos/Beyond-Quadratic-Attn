"""ADE20K (ADEChallengeData2016) for semantic segmentation over its 150 classes.

Training items are random resized crops (scale crop_scale, ratio 3/4-4/3) with horizontal flips, resized to
size x size; evaluation items are whole images resized to size x size, with the label map at the original
resolution. Labels are 0..149; label 0 of the release ("other") becomes IGNORE.
"""

from __future__ import annotations

import glob
import os
import random

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import RandomResizedCrop
from torchvision.transforms import functional as TF

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
IGNORE = 255


def to_label(mask: Image.Image) -> torch.Tensor:
    label = TF.pil_to_tensor(mask)[0].long() - 1
    label[label < 0] = IGNORE
    return label


class ADE20K(Dataset):
    def __init__(self, root: str, split: str, size: int, train: bool, crop_scale=(0.3, 1.0)):
        self.images = sorted(glob.glob(os.path.join(os.path.expanduser(root), "images", split, "*.jpg")))
        if not self.images:
            raise FileNotFoundError(f"no ADE20K images under {root}/images/{split}")
        self.size, self.train, self.crop_scale = size, train, tuple(crop_scale)

    def __len__(self):
        return len(self.images)

    def label_path(self, index: int) -> str:
        return self.images[index].replace("/images/", "/annotations/").replace(".jpg", ".png")

    def __getitem__(self, index):
        image = Image.open(self.images[index]).convert("RGB")
        mask = Image.open(self.label_path(index))
        size = [self.size, self.size]
        if self.train:
            top, left, h, w = RandomResizedCrop.get_params(image, scale=self.crop_scale, ratio=(3 / 4, 4 / 3))
            image = TF.resized_crop(image, top, left, h, w, size, TF.InterpolationMode.BILINEAR)
            mask = TF.resized_crop(mask, top, left, h, w, size, TF.InterpolationMode.NEAREST)
            if random.random() < 0.5:
                image, mask = TF.hflip(image), TF.hflip(mask)
        else:
            image = TF.resize(image, size, TF.InterpolationMode.BILINEAR)
        return TF.normalize(TF.to_tensor(image), MEAN, STD), to_label(mask)

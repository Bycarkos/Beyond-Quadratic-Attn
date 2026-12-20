"""tab:segmentation: single-scale mIoU and pixel accuracy on the 2,000 ADE20K validation images of each cell whose
weights exist (modeling.checkpoint_path/<checkpoint_name>.pt, or the cell's checkpoint). Writes results.csv.

    python -m experiment.segmentation.infer [cells]
"""

import argparse
import csv
from pathlib import Path

import torch

from experiment.common import load_config, load_table
from main_segmentation_ade20k import build, checkpoint_file, evaluate

FOLDER = Path(__file__).parent

if __name__ == "__main__":
    cells = load_table(FOLDER)["cells"]
    parser = argparse.ArgumentParser()
    parser.add_argument("cells", nargs="*", default=list(cells))
    args = parser.parse_args()
    rows = []
    for name in args.cells:
        cell, cfg = cells[name], load_config(cells[name]["config"])
        path = Path(cell["checkpoint"]).expanduser() if "checkpoint" in cell else checkpoint_file(cfg)
        if not path.is_file():
            print(f"{name:28s} no weights at {path}: python -m experiment.segmentation.train {name}", flush=True)
            continue
        backbone, features, head = build(cfg)
        state = torch.load(path, map_location="cpu", weights_only=False)
        if "model" in state:
            backbone.load_state_dict({k: v for k, v in state["model"].items()
                                      if not k.startswith(("classifier.", "vit.heads."))}, strict=True)
        head.load_state_dict(state["head"], strict=True)
        backbone.eval(), head.eval()
        result = evaluate(cfg, features, head)
        rows.append(dict(cell=name, **result, **{f"paper_{k}": v for k, v in cell["paper"].items()}))
        print(f"{name:28s} mIoU {result['miou']:.1f} (paper {cell['paper']['miou']})  "
              f"pixel acc {result['pixel_acc']:.1f} (paper {cell['paper']['pixel_acc']})", flush=True)
    with open(FOLDER / "results.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

"""Train one cell of tab:documents: python -m experiment.documents.train <cell> [hydra overrides]"""

import argparse
from pathlib import Path

from experiment.common import load_config, load_table
from main_segmentation_documents import main

if __name__ == "__main__":
    cells = load_table(Path(__file__).parent)["cells"]
    parser = argparse.ArgumentParser()
    parser.add_argument("cell", choices=sorted(cells))
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    main(load_config(cells[args.cell]["config"], args.overrides))

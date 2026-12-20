"""Train one cell of tab:mixers (CIFAR-100, D = 768, H = 12, depth 12, 200 epochs).

    python -m experiment.mixers.train {dense,linear,sepconv,ssog} [hydra overrides]
"""

from experiment.common import train

if __name__ == "__main__":
    train()

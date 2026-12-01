"""Figuras de exemplo para o relatório:
  - exemplos_classes.png: dois exemplos de cada dígito (conjunto de treino)
  - exemplos_erros.png: 16 erros do melhor modelo no teste (classe real -> prevista)

Uso: python src/exemplos.py   (rodar depois do train.py)
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from torchvision import datasets

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS = Path(__file__).resolve().parent.parent / "results"
FIG = RESULTS / "figs"


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    train = datasets.SVHN(DATA_DIR, split="train", download=True)
    test = datasets.SVHN(DATA_DIR, split="test", download=True)
    img = lambda ds, i: np.transpose(ds.data[i], (1, 2, 0))   # (3, 32, 32) -> (32, 32, 3) para exibir

    # Dois exemplos de cada dígito, sorteados (sem escolher a dedo)
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(2, 10, figsize=(12, 2.9))
    for c in range(10):
        idx = rng.choice(np.where(train.labels == c)[0], 2, replace=False)
        for r in range(2):
            axs[r, c].imshow(img(train, idx[r]), interpolation="nearest")
            axs[r, c].axis("off")
        axs[0, c].set_title(str(c), fontsize=11)
    fig.suptitle("SVHN: dois exemplos de cada dígito (32x32 pixels, ampliados sem suavização)", fontsize=10)
    fig.savefig(FIG / "exemplos_classes.png", dpi=160, bbox_inches="tight"); plt.close(fig)

    # Erros do melhor modelo (pela acurácia de validação)
    runs = json.loads((RESULTS / "runs.json").read_text())
    best = max(runs, key=lambda n: runs[n]["val_acc"])
    with np.load(RESULTS / "preds_teste.npz") as f:
        pred, y = f[best], f["y_true"]
    erros = np.where(pred != y)[0]
    escolhidos = rng.choice(erros, 16, replace=False)
    fig, axs = plt.subplots(2, 8, figsize=(12, 3.6))
    for ax, i in zip(axs.flat, escolhidos):
        ax.imshow(img(test, i), interpolation="nearest")
        ax.set_title(f"real {y[i]} → prev. {pred[i]}", fontsize=8)
        ax.axis("off")
    fig.suptitle(f"Exemplos de erros de {best} no teste (sorteados)", fontsize=10)
    fig.savefig(FIG / "exemplos_erros.png", dpi=160, bbox_inches="tight"); plt.close(fig)
    print("Figuras salvas em results/figs: exemplos_classes.png e exemplos_erros.png")


if __name__ == "__main__":
    main()
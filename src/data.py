"""SVHN (Street View House Numbers): carregamento, normalização e divisão treino / validação / teste.

Imagens coloridas 32x32 de dígitos de números de casas (Google Street View), 10 classes (0 a 9).
Do treino oficial (73 257 imagens), 10% de cada classe vão para validação.
O teste oficial (26 032 imagens) só é usado na avaliação final.
"""

from pathlib import Path

import numpy as np
import torch
from torchvision import datasets

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CLASSES = [str(d) for d in range(10)]
SEED = 2026
IN_CHANNELS, SIZE = 3, 32


def _to_tensor(ds):
    x = torch.from_numpy(ds.data).float().div(255)   # (N, 3, 32, 32), já no formato canais-primeiro
    y = torch.from_numpy(np.asarray(ds.labels)).long()
    return x, y


def load_splits():
    x, y = _to_tensor(datasets.SVHN(DATA_DIR, split="train", download=True))
    x_te, y_te = _to_tensor(datasets.SVHN(DATA_DIR, split="test", download=True))

    # Validação estratificada: 10% de cada classe (as classes do SVHN não têm o mesmo tamanho)
    rng = np.random.default_rng(SEED)
    val_idx = []
    for c in range(10):
        idx = np.where(y.numpy() == c)[0]
        val_idx.append(rng.choice(idx, len(idx) // 10, replace=False))
    val_idx = np.concatenate(val_idx)
    mask = np.ones(len(y), dtype=bool)
    mask[val_idx] = False

    # Normalização por canal (R, G, B) com média e desvio padrão do treino
    mean = x[mask].mean(dim=(0, 2, 3), keepdim=True)
    std = x[mask].std(dim=(0, 2, 3), keepdim=True)
    norm = lambda t: (t - mean) / std
    return (norm(x[mask]), y[mask]), (norm(x[val_idx]), y[val_idx]), (norm(x_te), y_te)

"""Treina todas as configurações (SVHN) de models.CONFIGS e salva histórico e previsões no teste.

Cada modelo: Adam, lotes de 128, até MAX_EPOCHS épocas com parada antecipada pela
acurácia de validação (os pesos da melhor época são mantidos).

Uso: python src/train.py
(Se for interrompido, rodar de novo continua dos modelos que faltam.)
"""

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from data import load_splits
from models import CONFIGS, build, count_params

RESULTS = Path(__file__).resolve().parent.parent / "results"
MAX_EPOCHS, PATIENCE, BATCH, SEED = 15, 4, 128, 0

# Usa GPU (NVIDIA ou Apple Silicon) se houver; senão, CPU
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


@torch.no_grad()
def evaluate(model, x, y, bs=2000):
    model.eval()
    loss, preds = 0.0, []
    for i in range(0, len(x), bs):
        xb, yb = x[i:i + bs].to(DEVICE), y[i:i + bs].to(DEVICE)
        out = model(xb)
        loss += nn.functional.cross_entropy(out, yb, reduction="sum").item()
        preds.append(out.argmax(1).cpu())
    preds = torch.cat(preds)
    return loss / len(x), (preds == y).float().mean().item(), preds


def train(name, data):
    torch.manual_seed(SEED)
    (xtr, ytr), (xva, yva), _ = data
    model, lr, kind = build(name)
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    best, best_state, bad = -1, None, 0
    t0 = time.time()
    print(f"--- {name} ({count_params(model)} parâmetros)", flush=True)
    for ep in range(MAX_EPOCHS):
        model.train()
        perm = torch.randperm(len(xtr))
        tot, correct = 0.0, 0
        for i in range(0, len(xtr), BATCH):
            idx = perm[i:i + BATCH]
            xb, yb = xtr[idx].to(DEVICE), ytr[idx].to(DEVICE)
            out = model(xb)
            loss = nn.functional.cross_entropy(out, yb)   # entropia cruzada
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
            correct += (out.argmax(1) == yb).sum().item()
        vl, va, _ = evaluate(model, xva, yva)
        hist["train_loss"].append(tot / len(xtr)); hist["train_acc"].append(correct / len(xtr))
        hist["val_loss"].append(vl); hist["val_acc"].append(va)
        print(f"  {name} ép {ep + 1:2d}: treino {correct / len(xtr):.4f} | val {va:.4f}", flush=True)
        # PARADA ANTECIPADA pela acurácia de validação
        if va > best:
            best, best_state, bad = va, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model = model.cpu()
    return model, kind, lr, hist, time.time() - t0


def main():
    RESULTS.mkdir(exist_ok=True)
    print(f"Dispositivo: {DEVICE}", flush=True)
    data = load_splits()
    xte, yte = data[2]
    runs_path = RESULTS / "runs.json"
    runs = json.loads(runs_path.read_text()) if runs_path.exists() else {}
    preds = {}
    if (RESULTS / "preds_teste.npz").exists():
        with np.load(RESULTS / "preds_teste.npz") as f:   # fecha o arquivo (necessário no Windows)
            preds = {k: f[k] for k in f.files if k != "y_true"}

    for name in CONFIGS:
        if name in runs:
            print(f"{name}: já treinado, pulando", flush=True)
            continue
        model, kind, lr, hist, secs = train(name, data)
        _, test_acc, p = evaluate(model, xte, yte)
        runs[name] = {"tipo": kind, "lr": lr, "params": count_params(model), "epocas": len(hist["val_acc"]),
                      "melhor_epoca": int(np.argmax(hist["val_acc"])) + 1, "val_acc": max(hist["val_acc"]),
                      "test_acc": test_acc, "segundos": secs, "hist": hist}
        preds[name] = p.numpy()
        torch.save(model.state_dict(), RESULTS / f"{name}.pt")
        np.savez(RESULTS / "preds_teste.npz", **preds, y_true=yte.numpy())
        runs_path.write_text(json.dumps(runs, indent=2))
        print(f"==> {name}: val {runs[name]['val_acc']:.4f} teste {test_acc:.4f} "
              f"({runs[name]['params']} parâmetros, {secs:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
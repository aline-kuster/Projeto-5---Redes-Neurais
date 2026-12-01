"""Tabelas e figuras: ranking dos modelos, curvas, matrizes de confusão do top-2,
diferença entre os dois melhores (por classe + teste de McNemar) e CNN x MLP.

Uso: python src/analyze.py
"""

import json
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import CLASSES

RESULTS = Path(__file__).resolve().parent.parent / "results"
FIG = RESULTS / "figs"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 160, "savefig.bbox": "tight"})


def mcnemar_exato(b, c):
    """p-valor bilateral do teste exato de McNemar (binomial com p = 0,5)."""
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def confusion(y, p):
    cm = np.zeros((10, 10), dtype=int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    return cm


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    runs = json.loads((RESULTS / "runs.json").read_text())
    with np.load(RESULTS / "preds_teste.npz") as f:
        P = {k: f[k] for k in f.files}
    faltando = [n for n in runs if n not in P]
    if faltando:
        # Recalcula as previsões no teste a partir dos modelos salvos (.pt)
        import torch
        from data import load_splits
        from models import build
        _, _, (xte, yte) = load_splits()
        for n in faltando:
            model, _, _ = build(n)
            model.load_state_dict(torch.load(RESULTS / f"{n}.pt", map_location="cpu"))
            model.eval()
            with torch.no_grad():
                P[n] = torch.cat([model(xte[i:i + 2000]).argmax(1) for i in range(0, len(xte), 2000)]).numpy()
            print(f"previsões recalculadas: {n}")
        P["y_true"] = yte.numpy()
        np.savez(RESULTS / "preds_teste.npz", **P)
    y = P["y_true"]
    order = sorted(runs, key=lambda n: -runs[n]["val_acc"])
    out = {"ranking": [{"modelo": n, **{k: v for k, v in runs[n].items() if k != "hist"}} for n in order]}

    # ---------- Curvas de aprendizado (acurácia de validação) ----------
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    cores = plt.get_cmap("tab20").colors
    for i, n in enumerate(order):
        h = runs[n]["hist"]
        ls = "--" if runs[n]["tipo"] == "MLP" else "-"
        ep = np.arange(1, len(h["val_acc"]) + 1)
        axs[0].plot(ep, h["val_acc"], ls, color=cores[i], label=n)
        axs[1].plot(ep, h["val_loss"], ls, color=cores[i], label=n)
    axs[0].set(xlabel="Época", ylabel="Acurácia de validação", title="Acurácia de validação por época")
    axs[1].set(xlabel="Época", ylabel="Perda de validação", title="Perda de validação por época")
    axs[1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.savefig(FIG / "curvas_validacao.png"); plt.close(fig)

    # Curva treino x validação dos dois melhores
    top2 = [n for n in order if runs[n]["tipo"] == "CNN"][:2]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for ax, n in zip(axs, top2):
        h = runs[n]["hist"]; ep = np.arange(1, len(h["val_acc"]) + 1)
        ax.plot(ep, h["train_acc"], label="treino"); ax.plot(ep, h["val_acc"], label="validação")
        ax.axvline(runs[n]["melhor_epoca"], ls=":", c="gray", label=f"melhor época ({runs[n]['melhor_epoca']})")
        ax.set(title=n, xlabel="Época", ylabel="Acurácia"); ax.legend(frameon=False)
    fig.savefig(FIG / "curvas_top2.png"); plt.close(fig)

    # ---------- Matrizes de confusão do top-2 ----------
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.4))
    cms = {}
    for ax, n in zip(axs, top2):
        cm = confusion(y, P[n]); cms[n] = cm
        frac = cm / cm.sum(1, keepdims=True)
        ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
        for i in range(10):
            for j in range(10):
                if cm[i, j] >= 20 or i == j:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                            color="white" if frac[i, j] > 0.6 else "black")
        ax.set_xticks(range(10), CLASSES, rotation=60, fontsize=8); ax.set_yticks(range(10), CLASSES, fontsize=8)
        ax.set(xlabel="Classe prevista", ylabel="Classe real",
               title=f"{n}: acurácia de teste {100 * runs[n]['test_acc']:.2f}%")
        ax.spines[:].set_visible(True)
    fig.tight_layout(); fig.savefig(FIG / "confusao_top2.png"); plt.close(fig)

    # ---------- Diferença entre os dois melhores ----------
    a, b = top2
    ca, cb = P[a] == y, P[b] == y
    so_a, so_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
    por_classe = {CLASSES[c]: [float(ca[y == c].mean()), float(cb[y == c].mean())] for c in range(10)}
    out["top2"] = {"modelos": top2, "ambos_acertam": int((ca & cb).sum()), "ambos_erram": int((~ca & ~cb).sum()),
                   "so_" + a: so_a, "so_" + b: so_b, "p_mcnemar": mcnemar_exato(so_a, so_b),
                   "acc_por_classe": por_classe}
    fig, ax = plt.subplots(figsize=(9, 3.4))
    xs = np.arange(10)
    ax.bar(xs - 0.2, [v[0] * 100 for v in por_classe.values()], 0.4, label=a)
    ax.bar(xs + 0.2, [v[1] * 100 for v in por_classe.values()], 0.4, label=b)
    ax.set_xticks(xs, CLASSES, fontsize=8); ax.set_ylim(60, 100)
    ax.set(ylabel="Acurácia (%)", title="Acurácia por classe dos dois melhores modelos (teste)")
    ax.legend(frameon=False, ncol=2)
    fig.savefig(FIG / "por_classe_top2.png"); plt.close(fig)

    # ---------- CNN x MLP ----------
    best_mlp = [n for n in order if runs[n]["tipo"] == "MLP"][0]
    cm_mlp = confusion(y, P[best_mlp])
    out["cnn_x_mlp"] = {"cnn": a, "mlp": best_mlp,
                        "cnn_acc": runs[a]["test_acc"], "mlp_acc": runs[best_mlp]["test_acc"],
                        "cnn_params": runs[a]["params"], "mlp_params": runs[best_mlp]["params"],
                        "mlp_acc_por_classe": {CLASSES[c]: float(cm_mlp[c, c] / cm_mlp[c].sum()) for c in range(10)}}
    fig, ax = plt.subplots(figsize=(7, 4))
    for n in order:
        r = runs[n]; cor = "#4c72b0" if r["tipo"] == "CNN" else "#dd8452"
        ax.scatter(r["params"], 100 * r["test_acc"], color=cor, s=40)
        ax.annotate(n, (r["params"], 100 * r["test_acc"]), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.scatter([], [], color="#4c72b0", label="CNN"); ax.scatter([], [], color="#dd8452", label="MLP")
    ax.set_xscale("log")
    ax.set(xlabel="Número de parâmetros (escala log)", ylabel="Acurácia de teste (%)",
           title="Acurácia x número de parâmetros")
    ax.legend(frameon=False)
    fig.savefig(FIG / "cnn_x_mlp.png"); plt.close(fig)

    (RESULTS / "analise.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    for r in out["ranking"]:
        print(f"{r['modelo']:20s} {r['tipo']} {r['params']:>8d}  val {100 * r['val_acc']:.2f}  teste {100 * r['test_acc']:.2f}"
              f"  ép {r['melhor_epoca']}/{r['epocas']}  {r['segundos']:.0f}s")
    print(json.dumps({k: v for k, v in out["top2"].items() if k != "acc_por_classe"}, ensure_ascii=False))
    print(json.dumps(out["cnn_x_mlp"], ensure_ascii=False))


if __name__ == "__main__":
    main()
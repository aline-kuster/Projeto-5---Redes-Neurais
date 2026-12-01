# Projeto 5 — CNN no SVHN (imagens coloridas)

Autora: Aline Breda Kuster

Compara 9 redes convolucionais (profundidade, largura, filtro, BatchNorm/dropout e taxa de aprendizado)
e 2 MLPs no SVHN (Street View House Numbers): fotos coloridas 32x32 de dígitos de números de casas.
Os modelos são escolhidos pela acurácia de validação.

## Estrutura

```
src/
  data.py      # baixa o SVHN, normaliza por canal e separa treino / validação (10%) / teste
  models.py    # CNN, MLP e as 11 configurações avaliadas
  train.py     # treina todas as configurações (Adam, lote 128, até 15 épocas, parada antecipada)
  analyze.py   # ranking, curvas, matrizes de confusão do top-2, teste de McNemar e CNN x MLP
results/       # criado ao rodar: runs.json, analise.json, preds_teste.npz, *.pt, figs/
```

## Como rodar

```bash
pip install torch torchvision numpy scipy matplotlib
python src/train.py      # baixa os dados (~180 MB) e treina; cerca de 1 h em CPU, bem menos com GPU
python src/analyze.py
```

Se o treino for interrompido, é só rodar `python src/train.py` de novo: ele pula os modelos já treinados.

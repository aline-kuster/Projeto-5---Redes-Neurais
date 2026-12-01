"""Redes avaliadas: CNNs com topologias diferentes e MLPs."""

import torch.nn as nn

from data import IN_CHANNELS, SIZE


# CNN: blocos [convolução -> (BatchNorm) -> ReLU -> max pooling 2x2], depois camada densa e saída
class CNN(nn.Module):
    def __init__(self, convs=(32, 64), kernel=3, dense=128, batchnorm=False, dropout=0.0):
        super().__init__()
        layers, c_in, size = [], IN_CHANNELS, SIZE
        for c_out in convs:
            layers.append(nn.Conv2d(c_in, c_out, kernel, padding=kernel // 2))
            if batchnorm:
                layers.append(nn.BatchNorm2d(c_out))
            layers += [nn.ReLU(), nn.MaxPool2d(2)]
            c_in, size = c_out, size // 2          # cada pooling divide a imagem por 2
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c_in * size * size, dense), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(dense, 10),                   # 10 classes
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# MLP: a imagem é achatada (3 x 32 x 32 = 3072 valores) e passa por camadas densas
class MLP(nn.Module):
    def __init__(self, hidden=(256,), dropout=0.0):
        super().__init__()
        layers, d_in = [nn.Flatten()], IN_CHANNELS * SIZE * SIZE
        for h in hidden:
            layers += [nn.Linear(d_in, h), nn.ReLU(), nn.Dropout(dropout)]
            d_in = h
        layers.append(nn.Linear(d_in, 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# CONFIGURAÇÕES AVALIADAS (nome: tipo, argumentos da rede, taxa de aprendizado)
CONFIGS = {
    "cnn_1conv":          ("CNN", dict(convs=(32,)), 1e-3),
    "cnn_2conv":          ("CNN", dict(convs=(32, 64)), 1e-3),
    "cnn_3conv":          ("CNN", dict(convs=(32, 64, 128)), 1e-3),
    "cnn_2conv_larga":    ("CNN", dict(convs=(64, 128)), 1e-3),
    "cnn_2conv_k5":       ("CNN", dict(convs=(32, 64), kernel=5), 1e-3),
    "cnn_2conv_bn_drop":  ("CNN", dict(convs=(32, 64), batchnorm=True, dropout=0.3), 1e-3),
    "cnn_3conv_bn_drop":  ("CNN", dict(convs=(32, 64, 128), batchnorm=True, dropout=0.3), 1e-3),
    "cnn_2conv_lr_alta":  ("CNN", dict(convs=(32, 64)), 1e-2),
    "cnn_2conv_lr_baixa": ("CNN", dict(convs=(32, 64)), 1e-4),
    "mlp_1x256":          ("MLP", dict(hidden=(256,)), 1e-3),
    "mlp_2x512_drop":     ("MLP", dict(hidden=(512, 256), dropout=0.2), 1e-3),
}


def build(name):
    kind, kwargs, lr = CONFIGS[name]
    return (CNN if kind == "CNN" else MLP)(**kwargs), lr, kind


def count_params(model):
    return sum(p.numel() for p in model.parameters())

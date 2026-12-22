"""Plain ReLU networks as nn.Sequential, and their conversion to dense layers for the verifiers."""
from __future__ import annotations

import torch
import torch.nn as nn


def cnn(width=16):
    return nn.Sequential(nn.Conv2d(1, width, 4, 2, 1), nn.ReLU(), nn.Conv2d(width, width * 2, 4, 2, 1), nn.ReLU(),
                         nn.Conv2d(width * 2, width * 2, 3, 1, 1), nn.ReLU(), nn.Flatten(), nn.Linear(width * 32, 100),
                         nn.ReLU(), nn.Linear(100, 10))


def mlp(sizes=(64, 32, 32, 10)):
    L = [nn.Flatten()]
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        L += [nn.Linear(a, b)] + ([nn.ReLU()] if i < len(sizes) - 2 else [])
    return nn.Sequential(*L)


@torch.no_grad()
def dense(net, shape, dtype=torch.float64):
    """[(W, b), ...] with a ReLU between consecutive entries: f(x) = W_L relu(... relu(W_1 x + b_1)) + b_L.
    Any affine layer (convolutions included) becomes a matrix by pushing the identity through it."""
    dev = next(net.parameters()).device
    out, group = [], []

    def flush(shape):
        n = int(torch.tensor(shape).prod())
        f = nn.Sequential(*group)
        z = f(torch.zeros(1, *shape, device=dev))
        W = f(torch.eye(n, device=dev).view(n, *shape)) - z
        out.append((W.flatten(1).T.to(dtype), z.flatten().to(dtype)))
        group.clear()
        return tuple(z.shape[1:])

    for m in net:
        if isinstance(m, nn.ReLU):
            shape = flush(shape)
        else:
            group.append(m)
    flush(shape)
    return out

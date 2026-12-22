"""Synthetic digit images: ten stroke glyphs with random affine warps, thickness, contrast and pixel noise, in [0, 1]."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_C = [(0.5 + 0.28 * math.cos(t), 0.5 + 0.38 * math.sin(t)) for t in [i * math.pi / 5 for i in range(11)]]
GLYPHS = [
    [_C],
    [[(0.35, 0.28), (0.52, 0.12), (0.52, 0.88)]],
    [[(0.25, 0.3), (0.4, 0.13), (0.65, 0.17), (0.72, 0.36), (0.25, 0.87), (0.76, 0.87)]],
    [[(0.26, 0.14), (0.72, 0.14), (0.46, 0.44), (0.72, 0.62), (0.6, 0.86), (0.25, 0.82)]],
    [[(0.62, 0.88), (0.62, 0.12), (0.22, 0.62), (0.8, 0.62)]],
    [[(0.72, 0.13), (0.3, 0.13), (0.28, 0.45), (0.62, 0.45), (0.73, 0.65), (0.6, 0.86), (0.25, 0.85)]],
    [[(0.66, 0.13), (0.35, 0.4), (0.28, 0.7), (0.48, 0.88), (0.7, 0.72), (0.58, 0.52), (0.32, 0.58)]],
    [[(0.24, 0.13), (0.76, 0.13), (0.42, 0.88)]],
    [[(0.5, 0.48), (0.3, 0.3), (0.5, 0.12), (0.7, 0.3), (0.5, 0.48), (0.27, 0.68), (0.5, 0.88), (0.73, 0.68), (0.5, 0.48)]],
    [[(0.7, 0.4), (0.45, 0.48), (0.3, 0.3), (0.5, 0.12), (0.7, 0.28), (0.68, 0.6), (0.5, 0.88)]],
]


def _segments():
    segs = [[(*a, *b) for line in g for a, b in zip(line[:-1], line[1:])] for g in GLYPHS]
    m = max(map(len, segs))
    return torch.tensor([s + [s[-1]] * (m - len(s)) for s in segs])                     # 10, m, 4


def make(n, seed=0, size=16, noise=0.08, device="cpu"):
    """Returns images (n, 1, size, size) and labels. Rendered as distance to the nearest stroke."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 10, (n,), generator=g)
    s = _segments()[y] - 0.5                                                             # n, m, 4

    def u(lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(n, *shape, generator=g)

    th, sh, sx, sy = u(-0.25, 0.25), u(-0.2, 0.2), u(0.75, 1.05), u(0.75, 1.05)
    A = torch.stack([torch.stack([sx * th.cos(), -sy * th.sin() + sh], -1), torch.stack([sx * th.sin(), sy * th.cos()], -1)], -2)
    off = u(-0.08, 0.08, 1, 2) + 0.5
    p, q = s[..., :2] @ A.transpose(1, 2) + off, s[..., 2:] @ A.transpose(1, 2) + off
    c = (torch.arange(size) + 0.5) / size
    grid = torch.stack(torch.meshgrid(c, c, indexing="xy"), -1).view(1, -1, 1, 2)
    d = (q - p)[:, None]
    t = (((grid - p[:, None]) * d).sum(-1) / d.pow(2).sum(-1).clamp(min=1e-9)).clamp(0, 1)
    dist = (grid - p[:, None] - t[..., None] * d).norm(dim=-1).min(-1).values
    x = torch.sigmoid((u(0.045, 0.075, 1) - dist) * 60) * u(0.7, 1.0, 1)
    x = (x + noise * torch.randn(x.shape, generator=g)).clamp(0, 1)
    return x.view(n, 1, size, size).to(device), y.to(device)


def shrink(x):
    """16x16 -> 8x8, for the small networks that can be verified exactly."""
    return F.avg_pool2d(x, 2)

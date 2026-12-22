"""Training: standard, Gaussian noise, FGSM, PGD, TRADES and certified (interval-bound) training."""
from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attacks import fgsm, margin, pgd, project

METHODS = ["standard", "FGSM", "PGD", "TRADES", "IBP"]


def ibp_logits(net, x, y, eps):
    """Worst-case logits from interval propagation, differentiable, for nn.Sequential of affine layers and ReLUs."""
    lo, hi = (x - eps).clamp(min=0), (x + eps).clamp(max=1)
    layers = list(net)
    for m in layers[:-1]:
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            c, r = (lo + hi) / 2, (hi - lo) / 2
            W = m.weight.abs()
            r = F.linear(r, W) if isinstance(m, nn.Linear) else F.conv2d(r, W, None, m.stride, m.padding)
            c = m(c)
            lo, hi = c - r, c + r
        else:
            lo, hi = m(lo), m(hi)
    W, b = layers[-1].weight, layers[-1].bias
    D = W[None] - W[y][:, None]                                              # rows z_j - z_y, elided through the last layer
    c, r = (lo + hi) / 2, (hi - lo) / 2
    return torch.einsum("bjh,bh->bj", D, c) + torch.einsum("bjh,bh->bj", D.abs(), r) + b[None] - b[y][:, None]


def trades_point(net, x, eps, steps):
    with torch.no_grad():
        p = net(x).softmax(1)
    z = project(x + 0.001 * torch.randn_like(x), x, eps, "linf")
    for _ in range(steps):
        z.requires_grad_()
        g, = torch.autograd.grad(F.kl_div(net(z).log_softmax(1), p, reduction="sum"), z)
        z = project(z.detach() + 2.5 * eps / steps * g.sign(), x, eps, "linf")
    return z.detach()


def fit(method, net, X, Y, eps, steps=3000, batch=256, lr=2e-3, seed=0, sigma=0.0, inner=7, beta=6.0, probe=None, log=None):
    """`probe` = (x, y): records accuracy under FGSM and PGD during training."""
    torch.manual_seed(seed)
    g = torch.Generator(device=X.device).manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    curve, t0 = [], time.time()
    for t in range(steps):
        for gr in opt.param_groups:
            gr["lr"] = lr * min(1.0, (t + 1) / 100, 4 * (steps - t) / steps)
        i = torch.randint(0, len(X), (batch,), generator=g, device=X.device)
        x, y = X[i], Y[i]
        ramp = min(1.0, max(0.0, (t / steps - 0.05) / 0.45))
        if method == "standard":
            loss = F.cross_entropy(net(x), y)
        elif method == "noise":
            loss = F.cross_entropy(net(x + sigma * torch.randn_like(x)), y)
        elif method == "FGSM":
            loss = F.cross_entropy(net(fgsm(net, x, y, eps)), y)
        elif method == "PGD":
            loss = F.cross_entropy(net(pgd(net, x, y, eps, inner, track=False)), y)
        elif method == "TRADES":
            z = trades_point(net, x, eps, inner)
            p = net(x)
            loss = F.cross_entropy(p, y) + beta * F.kl_div(net(z).log_softmax(1), p.softmax(1), reduction="batchmean")
        elif method == "IBP":
            loss = (1 - ramp / 2) * F.cross_entropy(net(x), y) + ramp / 2 * F.cross_entropy(ibp_logits(net, x, y, ramp * eps), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        if probe and (t + 1) % max(1, steps // 40) == 0:
            curve.append(dict(step=t + 1, fgsm=accuracy(net, fgsm(net, *probe, eps), probe[1]),
                              pgd=accuracy(net, pgd(net, *probe, eps, 20, loss=margin), probe[1])))
    if log:
        log(f"    {method}: {time.time() - t0:.0f}s")
    return curve


@torch.no_grad()
def accuracy(net, x, y):
    return float((net(x).argmax(1) == y).double().mean())

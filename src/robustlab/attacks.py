"""White-box attacks inside an L-infinity or L2 ball intersected with [0, 1]. An attack only ever gives an UPPER bound
on robust accuracy: a failed attack proves nothing."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def ce(z, y):
    return F.cross_entropy(z, y, reduction="none")


def margin(z, y):
    """max_{j != y} z_j - z_y: positive exactly when the input is misclassified; does not saturate like softmax."""
    o = F.one_hot(y, z.shape[1]).bool()
    return z.masked_fill(o, -float("inf")).max(1).values - z[o]


def project(x, x0, eps, norm):
    d = x - x0
    if norm == "linf":
        d = d.clamp(-eps, eps)
    else:
        n = d.flatten(1).norm(dim=1).clamp(min=1e-12)
        d = d * (eps / n).clamp(max=1).view(-1, 1, 1, 1)
    return (x0 + d).clamp(0, 1)


def fgsm(net, x, y, eps, start=False):
    x1 = project(x + (2 * torch.rand_like(x) - 1) * eps, x, eps, "linf") if start else x
    x1 = x1.detach().requires_grad_()
    g, = torch.autograd.grad(ce(net(x1), y).sum(), x1)
    return project(x1.detach() + (1.25 if start else 1.0) * eps * g.sign(), x, eps, "linf")


def pgd(net, x, y, eps, steps=20, step=None, loss=ce, restarts=1, norm="linf", track=True):
    """Projected gradient ascent; keeps, per example, the iterate with the largest margin over all steps and restarts.
    track=False returns the last iterate instead (used inside training, where the bookkeeping would only cost time)."""
    step = step or 2.5 * eps / steps
    if track:
        best, bm = x.clone(), margin(net(x), y).detach()
    for r in range(restarts):
        if norm == "linf":
            z = x + (2 * torch.rand_like(x) - 1) * eps
        else:
            d = torch.randn_like(x)
            z = x + eps * d / d.flatten(1).norm(dim=1).view(-1, 1, 1, 1) * torch.rand(len(x), 1, 1, 1, device=x.device)
        z = project(z, x, eps, norm)
        for t in range(steps + 1):
            z.requires_grad_()
            if t == steps and not track:
                return z.detach()
            out = net(z)
            if track:
                with torch.no_grad():
                    m = margin(out, y)
                    up = m > bm
                    best, bm = torch.where(up.view(-1, 1, 1, 1), z, best), torch.where(up, m, bm)
            if t == steps:
                break
            g, = torch.autograd.grad(loss(out, y).sum(), z)
            if norm == "linf":
                g = g.sign()
            else:
                g = g / g.flatten(1).norm(dim=1).clamp(min=1e-12).view(-1, 1, 1, 1)
            z = project(z.detach() + step * g, x, eps, norm)
    return best.detach()


def strongest(net, x, y, eps, norm="linf", steps=50, restarts=3):
    """Correct-under-attack mask against the union of cross-entropy and margin PGD."""
    ok = torch.ones(len(x), dtype=torch.bool, device=x.device)
    for loss in (ce, margin):
        a = pgd(net, x, y, eps, steps, loss=loss, restarts=restarts, norm=norm)
        with torch.no_grad():
            ok &= net(a).argmax(1) == y
    return ok

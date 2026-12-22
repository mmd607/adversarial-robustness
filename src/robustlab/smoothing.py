"""Randomized smoothing (Cohen et al. 2019): g(x) = most likely class of f(x + N(0, sigma^2 I)) is provably constant
within L2 radius sigma * Phi^-1(pA), for any f. pA is replaced by a Clopper-Pearson lower confidence bound."""
from __future__ import annotations

import torch
from scipy.stats import beta, norm


@torch.no_grad()
def counts(net, x, sigma, n, k=10, batch=5000):
    c = torch.zeros(k, dtype=torch.long, device=x.device)
    while n > 0:
        b = min(n, batch)
        c += torch.bincount(net(x[None] + sigma * torch.randn(b, *x.shape, device=x.device)).argmax(1), minlength=k)
        n -= b
    return c


def lower_bound(k, n, alpha):
    return 0.0 if k == 0 else float(beta.ppf(alpha, k, n - k + 1))


def certify(net, x, sigma, n0=100, n=10_000, alpha=0.001, k=10):
    """(class, radius); class -1 means abstain. The class is chosen on separate samples, so the bound is valid."""
    a = int(counts(net, x, sigma, n0, k).argmax())
    p = lower_bound(int(counts(net, x, sigma, n, k)[a]), n, alpha)
    return (a, float(sigma * norm.ppf(p))) if p > 0.5 else (-1, 0.0)

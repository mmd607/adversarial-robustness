"""The benchmark behind the README.

    train      five training methods on a CNN, 3 seeds: strongest attack above, certificates below, over eps
    exact      small networks verified exactly: how far is each bound, and each attack, from the truth?
    masking    a "defence" that only breaks the gradient: which attacks notice?
    smoothing  randomized smoothing certificates in L2
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import torch

from . import smoothing, verify
from .attacks import ce, fgsm, margin, pgd, strongest
from .data import make, shrink
from .models import cnn, dense, mlp
from .train import METHODS, accuracy, fit

STAGES = ["train", "exact", "masking", "smoothing"]
EPS, EPS_SMALL = 0.2, 0.05


def _new(make_net, dev, seed):
    torch.manual_seed(seed)
    return make_net().to(dev)


def _mean(v):
    return float(v.double().mean())


def stage_train(dev, quick, log):
    X, Y = make(20_000, 0, device=dev)
    x, y = make(200 if quick else 1000, 1, device=dev)
    grid = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
    out = dict(eps=EPS, grid=grid, runs=[])
    for seed in range(1 if quick else 3):
        for m in METHODS:
            net = _new(cnn, dev, seed)
            t = time.time()
            curve = fit(m, net, X, Y, EPS, steps=100 if quick else 2500, seed=seed, probe=(x[:500], y[:500]))
            sec = time.time() - t
            L = dense(net, (1, 16, 16), torch.float32)
            low = [(verify.ibp(L, x, y, e), verify.crown(L, x, y, e)) for e in grid]           # the same images for both
            assert all((c >= i - 1e-4 * i.abs().clamp(min=1)).all() for i, c in low), "CROWN looser than IBP beyond float32 rounding"
            r = dict(method=m, seed=seed, seconds=sec, curve=curve, clean=accuracy(net, x, y),
                     fgsm=accuracy(net, fgsm(net, x, y, EPS), y),
                     attack=[_mean(strongest(net, x, y, e, steps=10 if quick else 50)) if e else accuracy(net, x, y) for e in grid],
                     ibp=[_mean(i > 0) for i, _ in low], crown=[_mean(c > 0) for _, c in low])
            assert all(c <= a + 1e-9 for c, a in zip(r["crown"], r["attack"])), "a certificate cannot beat an attack"
            out["runs"].append(r)
            i = grid.index(EPS)
            log(f"  seed {seed} {m:9s} clean {r['clean']:.3f}  FGSM {r['fgsm']:.3f}  strongest attack {r['attack'][i]:.3f}  "
                f"CROWN {r['crown'][i]:.3f}  IBP {r['ibp'][i]:.3f}  ({sec:.0f}s)")
    return out


def _exact(job):
    L, x, y, eps, limit = job
    torch.set_num_threads(1)
    t = time.time()
    return (*verify.exact(L, x, y, eps, limit), time.time() - t)


def stage_exact(dev, quick, log):
    X, Y = make(20_000, 0, device=dev)
    n = 6 if quick else 100
    x, y = make(1000, 1, device=dev)
    X, x = shrink(X), shrink(x)
    out = dict(eps=EPS_SMALL, runs=[])
    with ProcessPoolExecutor(4) as pool:
        for m in ("standard", "PGD", "IBP"):
            net = _new(mlp, dev, 0)
            fit(m, net, X, Y, EPS_SMALL, steps=100 if quick else 2500)
            xs, ys = x[:n], y[:n]
            L = [(W.cpu(), b.cpu()) for W, b in dense(net, (1, 8, 8))]
            xc, yc = xs.cpu(), ys.cpu()
            ex = list(pool.map(_exact, [(L, xc[i:i + 1], yc[i:i + 1], EPS_SMALL, 2.0 if quick else 60.0) for i in range(n)]))
            up = {}
            with torch.no_grad():
                up["clean"] = (-margin(net(xs), ys)).tolist()
            for name, a in (("FGSM", fgsm(net, xs, ys, EPS_SMALL)), ("PGD", pgd(net, xs, ys, EPS_SMALL, 50, loss=margin, restarts=5))):
                with torch.no_grad():
                    up[name] = (-margin(net(a), ys)).tolist()
            r = dict(method=m, ibp=verify.ibp(L, xc, yc, EPS_SMALL).tolist(), crown=verify.crown(L, xc, yc, EPS_SMALL).tolist(),
                     exact=[e[0] for e in ex], solved=[e[1] for e in ex], undecided=[e[2] for e in ex], seconds=[e[3] for e in ex], **up)
            out["runs"].append(r)
            acc = {k: sum(v > 0 for v in r[k]) / n for k in ("clean", "FGSM", "PGD", "exact", "crown", "ibp")}
            bad = sum(not (a <= b + 1e-6 <= c + 1e-4 <= d + 1e-3) for a, b, c, d in zip(r["ibp"], r["crown"], r["exact"], r["PGD"]))
            log(f"  {m:9s} " + "  ".join(f"{k} {v:.2f}" for k, v in acc.items()) + f"  solved {sum(r['solved'])}/{n}  "
                f"ordering violations {bad}  undecided {sum(r['undecided']) / n:.1f}  {sum(r['seconds']) / n:.1f}s each")
    return out


class Scaled(torch.nn.Module):
    """Multiplies the logits: identical predictions, but softmax saturates and the cross-entropy gradient underflows."""

    def __init__(self, net, k):
        super().__init__()
        self.net, self.k = net, k

    def forward(self, x):
        return self.net(x) * self.k


def stage_masking(dev, quick, log):
    X, Y = make(20_000, 0, device=dev)
    x, y = make(200 if quick else 1000, 1, device=dev)
    eps, rows = 0.1, []
    for seed in range(1 if quick else 3):
        net = _new(cnn, dev, seed)
        fit("standard", net, X, Y, 0.0, steps=100 if quick else 2500, seed=seed)
        for k in (1, 10, 100, 1000):
            f = Scaled(net, k)
            x0 = x.clone().requires_grad_()
            g, = torch.autograd.grad(ce(f(x0), y).sum(), x0)
            rows.append(dict(seed=seed, k=k, clean=accuracy(f, x, y), fgsm=accuracy(f, fgsm(f, x, y, eps), y),
                             pgd_ce=accuracy(f, pgd(f, x, y, eps, 50, loss=ce), y),
                             pgd_margin=accuracy(f, pgd(f, x, y, eps, 50, loss=margin), y),
                             zero_grad=_mean(g.flatten(1).abs().max(1).values == 0)))
            log("  " + str({a: round(b, 3) for a, b in rows[-1].items()}))
    return dict(eps=eps, rows=rows)


def stage_smoothing(dev, quick, log):
    X, Y = make(20_000, 0, device=dev)
    n = 20 if quick else 300
    x, y = make(n, 1, device=dev)
    out = dict(n=n, samples=500 if quick else 10_000, alpha=0.001, runs=[], radii=[0.25 * i for i in range(9)])
    for s in (0.25, 0.5, 1.0):
        net = _new(cnn, dev, 0)
        fit("noise", net, X, Y, 0.0, steps=100 if quick else 2500, sigma=s)
        c = [smoothing.certify(net, x[i], s, n=out["samples"]) for i in range(n)]
        r = [rad if a == int(b) else -1.0 for (a, rad), b in zip(c, y)]
        out["runs"].append(dict(sigma=s, radius=r, abstain=sum(a < 0 for a, _ in c) / n))
        log(f"  sigma {s}: smoothed accuracy {sum(v >= 0 for v in r) / n:.3f}  certified at 0.5/1.0: "
            f"{sum(v >= .5 for v in r) / n:.3f} / {sum(v >= 1 for v in r) / n:.3f}  abstain {out['runs'][-1]['abstain']:.3f}")
    net = _new(cnn, dev, 0)
    fit("standard", net, X, Y, 0.0, steps=100 if quick else 2500)
    out["undefended"] = [_mean(strongest(net, x, y, r, "l2")) if r else accuracy(net, x, y) for r in out["radii"]]
    log("  undefended under L2 attack: " + str([round(v, 3) for v in out["undefended"]]))
    return out


def run(only=None, quick=False, log=print):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = dict(seconds={}, config=dict(device=dev, quick=quick))
    for s in only or STAGES:
        t = time.time()
        log(f"== {s}")
        res[s] = globals()[f"stage_{s}"](dev, quick, log)
        res["seconds"][s] = time.time() - t
        log(f"   {res['seconds'][s]:.0f}s")
    return res
